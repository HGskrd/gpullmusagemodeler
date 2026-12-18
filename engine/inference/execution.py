"""Engine inference execution."""

from __future__ import annotations

import math
from dataclasses import dataclass

from data import (
    GPU,
    Model,
    normalize_precision,
)
from data.asr_artifacts import (
    JAIS_AWQ,
    JAIS_FP8,
    NEMO_GUIDE,
    NEMO_IQ4,
    TRANSCRIBE,
    nemo_memory_hint,
)


def gpu_supports_mxfp4(g: GPU) -> bool:
    return g.fp4 is not None and g.fp4 > 0 and g.vendor in {"nv", "amd"}


def gpu_supports_nvfp4(g: GPU) -> bool:
    return g.fp4 is not None and g.fp4 > 0 and g.vendor == "nv"


def gpu_flops(g: GPU, prec: str) -> float:
    prec = normalize_precision(prec)
    if prec == "bf16":
        return g.bf16
    if prec == "fp8":
        return g.fp8
    if prec == "mxfp4" and gpu_supports_mxfp4(g):
        assert g.fp4 is not None
        return g.fp4
    if prec == "nvfp4" and gpu_supports_nvfp4(g):
        assert g.fp4 is not None
        return g.fp4

    # Non-native FP4 paths still benefit from compressed weight traffic, but the
    # matmul path usually pays dequant/packing overhead and cannot claim FP4 peak.
    fallback = g.fp8 if g.fp8 > 0 else g.bf16
    return fallback * (0.75 if prec == "mxfp4" else 0.65)


@dataclass(frozen=True)
class ExecutionResolution:
    path: str
    status: str
    note: str
    runtime: str = "generic"
    runtime_version: str = ""
    recipe_source: str = ""


def _decision_execution(g: GPU, m: Model, prec: str) -> ExecutionResolution | None:
    """Resolve released decision loaders before generic FP4 fallbacks, including imports."""
    profile = m.quantization_profile(prec)
    if m.key == "mapika-decider-35b-a3b" and prec == "mxfp4" and not profile:
        return ExecutionResolution(
            "unsupported",
            "unsupported",
            "No compressed MXFP4 decision loader is documented for Mapika 35B. "
            "Choose the published ModelOpt NVFP4 checkpoint on Blackwell or BF16.",
        )
    if not profile or prec == "bf16":
        return None
    source = (
        f"https://huggingface.co/{profile.source_repo}/blob/{profile.source_revision}/README.md"
    )
    runtime = m.serving_runtime
    backend = m.execution_backend

    def reject(note: str) -> ExecutionResolution:
        return ExecutionResolution(
            "unsupported", "unsupported", note, runtime, m.runtime_version, source
        )

    if m.key == "mapika-decider-35b-a3b":
        if (
            not gpu_supports_nvfp4(g)
            or backend == "w4a16"
            or runtime not in {"generic", "vllm", "trtllm", "sglang"}
        ):
            return reject(
                "Mapika NVFP4 requires a Blackwell GPU and a ModelOpt loader in vLLM, "
                "TensorRT-LLM or SGLang. No W4A16 fallback is documented."
            )
        return ExecutionResolution(
            "native",
            "estimated",
            profile.notes,
            "vllm" if runtime == "generic" else runtime,
            m.runtime_version,
            source,
        )

    # d3q and vLLM Semantic Router are specialized loaders. The ordinary vLLM
    # selector does not install Semantic Router or its decision readout.
    if runtime != "generic":
        return reject(
            "Choose Unspecified for d3q.load_d3 or vLLM Semantic Router. "
            "The selected standalone serving runtime has no documented d3 loader."
        )
    if prec == "nvfp4":
        # https://developer.nvidia.com/cuda/gpus (2026-12-18). Thor is CC 11.0.
        if not gpu_supports_nvfp4(g) or g.key == "JETSON_AGX_THOR" or backend == "w4a16":
            return reject(
                "d3 NVFP4 needs Blackwell FP4 cores (compute capability 10.x or 12.x) "
                "and d3q or vLLM Semantic Router. Choose W4A16-GPTQ for BF16 math."
            )
        path = "native"
        note = "Blackwell FP4 with block-scaled PyTorch scaled_mm. AutoModel alone expands to about 52 GB."
    elif prec == "fp8":
        # Pre-Ada NVIDIA profiles use BF16 throughput as their FP8 fallback.
        native = (g.vendor == "nv" and g.fp8 > g.bf16) or g.key in {
            "MI300X",
            "MI325X",
            "MI350X",
            "MI355X",
            "TINYBOX_RED_MI300X",
        }
        if not native or backend == "w4a16":
            return reject(
                "d3 FP8 requires native FP8 on NVIDIA CC 8.9+ or AMD Instinct MI300/350 series."
            )
        path = "fp8"
        note = "Dynamic per-token FP8 requires matching kernels."
    else:
        if backend == "native" or g.vendor not in {"nv", "amd"}:
            return reject("d3 W4A16 requires a CUDA or ROCm INT4 loader with BF16 math.")
        path = "w4a16"
        note = "INT4 weights unpack to BF16 for each product. Unpacking overhead is uncalibrated."
    return ExecutionResolution(
        path,
        "estimated",
        f"Requires d3q.load_d3 or vLLM Semantic Router. {note} {profile.runtime_evidence}",
        "vLLM Semantic Router",
        m.runtime_version,
        source,
    )


# Runtime evidence reviewed 2026-12-18, independently of the checkpoint pin.
_EMBED_NVFP4_CARD = (
    "https://huggingface.co/nvidia/Nemotron-3-Embed-1B-NVFP4/blob/"
    "14da0654050f2f01f2b8f93ac580e3972cf9d83a/README.md"
)


def _embed_version_note(m: Model) -> str:
    version = m.runtime_version.strip().removeprefix("v")
    if m.serving_runtime == "vllm" and version:
        if version.split(".")[:2] in (["0", "23"], ["0", "24"]):
            return (
                "NVIDIA reports known issues with this vLLM version. Use the tested 0.25.0 package."
            )
        if version == "0.25.0":
            return "NVIDIA tested vLLM 0.25.0 with this NVFP4 checkpoint."
        if version == "0.22.1":
            return "NVIDIA tested the upstream vLLM 0.22.1 container. Its recommended package is 0.25.0."
        if version == "26.06-py3":
            return "NVIDIA tested its vLLM 26.06-py3 container with this checkpoint."
        return "NVIDIA has not validated this vLLM version. Its recommended package is 0.25.0."
    return "NVIDIA tested vLLM 0.25.0 and reports known issues with 0.23.x and 0.24.x."


def resolve_execution(g: GPU, m: Model, prec: str) -> ExecutionResolution:
    backend = m.execution_backend

    def result(path: str, status: str, note: str, source: str = "") -> ExecutionResolution:
        if (
            m.key == "nvidia-nemotron-3-embed-1b"
            and prec == "nvfp4"
            and m.quantization_profile(prec)
        ):
            note += " " + _embed_version_note(m)
            source = _EMBED_NVFP4_CARD
        return ExecutionResolution(path, status, note, m.serving_runtime, m.runtime_version, source)

    if local := m.local_recipe:
        if (
            not local.supports_device(g)
            or prec != local.profile.precision_key
            or backend != "auto"
            or m.serving_runtime not in {"generic", local.runtime.lower()}
            or (m.runtime_version and m.runtime_version != local.version)
            or m.cache_precision not in {"auto", "legacy", local.profile.kv_cache_format.lower()}
            or (m.linear_attention_layer_count and m.recurrent_precision not in {"auto", "fp32"})
        ):
            return result(
                "unsupported",
                "unsupported",
                f"Requires Auto execution, the artifact's {local.runtime} runtime and "
                f"{local.profile.kv_cache_format} KV cache. {local.description}",
                local.source,
            )
        return ExecutionResolution(
            local.profile.label,
            "estimated",
            local.description,
            local.runtime,
            local.version,
            local.source,
        )

    if recipe := m.spark_recipe:
        if issue := g.link_issue(recipe.tp, 1):
            return result("unsupported", "unsupported", issue, recipe.source)
        if recipe.direct_pair and g.spark_fabric == "switch":
            return result(
                "unsupported",
                "unsupported",
                "This recipe requires a direct dual-rail pair.",
                recipe.source,
            )
        if g.inter_node_bw < recipe.min_link_gbps * 1e9 / 8:
            return result(
                "unsupported",
                "unsupported",
                f"This recipe requires a {recipe.min_link_gbps} Gb/s link.",
                recipe.source,
            )
        if (
            g.key != "DGX_SPARK"
            or g.node_size != 1
            or backend not in {"auto", "legacy"}
            or m.serving_runtime != "generic"
            or m.runtime_version
            or m.recurrent_precision not in {"auto", "legacy"}
            or prec != recipe.profile.precision_key
            or m.cache_precision not in {"auto", "legacy", recipe.cache_precision}
        ):
            return result(
                "unsupported",
                "unsupported",
                f"This {recipe.format_label} recipe requires {recipe.tp} × DGX Spark per replica, one GPU "
                f"per machine, the default patched {recipe.runtime} runtime with no version "
                "override, Auto execution and the artifact cache and state.",
                recipe.source,
            )
        return ExecutionResolution(
            recipe.format_label,
            "recipe",
            f"{recipe.runtime} TP{recipe.tp}. Compute uses a conservative BF16 proxy. "
            f"{recipe.draft} speedup is excluded. {recipe.requirements}",
            recipe.runtime,
            m.runtime_version,
            recipe.source,
        )

    profile = m.quantization_profile(prec)
    if profile and profile.format_scheme.encoding == "TERNARY PTQ1_0":
        requirement = (
            "PTQ1_0 requires the PrismML llama.cpp fork on CUDA or Metal with Auto execution."
        )
        if (
            g.vendor not in {"nv", "apple"}
            or m.serving_runtime != "generic"
            or backend not in {"auto", "legacy"}
        ):
            return result("unsupported", "unsupported", requirement, profile.runtime_evidence)
        return ExecutionResolution(
            "PTQ1_0",
            "estimated",
            requirement + " Custom ternary kernels use a BF16 compute proxy.",
            "PrismML llama.cpp",
            m.runtime_version,
            profile.runtime_evidence,
        )
    if profile and profile.format_scheme.encoding == "MLX 2-bit g128":
        requirement = (
            "MLX 2-bit requires Apple Silicon, Auto execution and the bundled signed Hadamard "
            "loader with MLX-VLM ==0.6.3, MLX 0.32.0, mlx-lm 0.31.3 and Transformers 5.5.0."
        )
        if (
            g.vendor != "apple"
            or backend not in {"auto", "legacy"}
            or m.serving_runtime not in {"generic", "mlx"}
            or m.runtime_version not in {"", "0.6.3"}
        ):
            return result("unsupported", "unsupported", requirement, profile.runtime_evidence)
        return ExecutionResolution(
            "MLX 2-bit",
            "estimated",
            requirement + " Group-128 language weights, FP16 vision and a BF16 compute proxy.",
            "mlx",
            m.runtime_version,
            profile.runtime_evidence,
        )

    if m.key in {"mapika-decider-35b-a3b", "d3"} and backend != "expanded":
        if decision := _decision_execution(g, m, prec):
            return decision
    if (
        profile
        and m.key in {"inkling-asr", "inkling-small-asr"}
        and profile.precision_key == "nvfp4"
        and backend != "expanded"
    ):
        if (
            m.serving_runtime not in {"generic", "sglang", "vllm"}
            or not gpu_supports_nvfp4(g)
            or backend == "w4a16"
        ):
            return result(
                "unsupported",
                "unsupported",
                "This Inkling audio profile assumes native NVFP4 and an audio-capable vLLM or SGLang build. "
                "No compressed fallback is verified for audio.",
            )
        return result(
            "native",
            "estimated",
            "Use an audio-capable vLLM or SGLang build with NVFP4 support. "
            "Confirm audio kernels and peak memory on this topology.",
        )
    if profile and m.key == TRANSCRIBE and prec == "nvfp4":
        source = (
            f"https://huggingface.co/{profile.source_repo}/blob/{profile.source_revision}/README.md"
        )
        if (
            not gpu_supports_nvfp4(g)
            or backend not in {"auto", "native", "legacy"}
            or m.serving_runtime not in {"generic", "vllm"}
        ):
            return result(
                "unsupported",
                "unsupported",
                "NVIDIA's ModelOpt NVFP4 release requires Blackwell and a compatible native runtime. "
                "For older CUDA GPUs see NeMo-Speech.cpp IQ4_NL + F16 encoder.",
                source,
            )
        return result("native", "estimated", profile.notes, source)
    if profile is NEMO_IQ4:
        if (
            g.vendor != "nv"
            or backend not in {"legacy", "auto", "w4a16"}
            or m.serving_runtime != "generic"
            or m.cache_precision == "fp8"
            or m.recurrent_precision == "bf16"
        ):
            return result(
                "unsupported",
                "unsupported",
                "NeMo-Speech.cpp requires a single CUDA GPU, generic runtime, Auto or W4A16, "
                "16-bit KV and FP32 recurrent state for this recipe.",
                NEMO_GUIDE,
            )
        return ExecutionResolution(
            "w4a16",
            "estimated",
            nemo_memory_hint(g.mem / 1e9),
            "NeMo-Speech.cpp",
            m.runtime_version,
            NEMO_GUIDE,
        )
    if (profile is JAIS_AWQ or profile is JAIS_FP8) and backend != "expanded":
        if (
            g.vendor != "nv"
            or m.serving_runtime not in {"generic", "vllm"}
            or (profile is JAIS_AWQ and backend == "native")
            or (profile is JAIS_FP8 and backend == "w4a16")
        ):
            return result(
                "unsupported",
                "unsupported",
                "Use the IFM vLLM plugin on CUDA with Auto execution or model BF16 expansion.",
            )
        return result("w4a16" if profile is JAIS_AWQ else "fp8", "estimated", profile.notes)
    if backend == "legacy":
        return result(
            "legacy", "legacy", "Imported precision and calculation assumptions preserved."
        )
    if backend == "expanded":
        return result(
            "expanded",
            "estimated",
            "BF16-expanded weights; loading workspace is additional and unmeasured.",
        )
    if profile and profile.format_scheme.encoding == "MLX affine INT4":
        if backend == "native":
            return result(
                "unsupported",
                "unsupported",
                "MLX affine INT4 is weight-only storage, not native FP4 arithmetic.",
            )
        if g.vendor != "apple" or m.serving_runtime not in {"generic", "mlx"}:
            return result(
                "unsupported",
                "unsupported",
                "This artifact requires MLX-VLM >=0.7.11 on Apple Silicon.",
            )
        if m.serving_runtime == "mlx" and m.runtime_version:
            try:
                version = tuple(int(part) for part in m.runtime_version.split(".")[:3])
            except ValueError:
                return result(
                    "unsupported", "unsupported", "Specify a numeric MLX-VLM version >=0.7.11."
                )
            if version < (0, 7, 11):
                return result(
                    "unsupported", "unsupported", "This artifact requires MLX-VLM >=0.7.11."
                )
        return result(
            "w4a16",
            "estimated",
            "MLX affine INT4 storage with BF16 compute proxy; MLX-VLM >=0.7.11 required.",
        )
    if (
        profile
        and (
            profile.container == "gguf"
            or profile.format_scheme.encoding not in {"E2M1", "BF16", "E4M3"}
        )
        and profile.compute_precision_shares == {"bf16": 1.0}
        and prec in {"mxfp4", "nvfp4"}
    ):
        if backend == "native":
            return result(
                "unsupported",
                "unsupported",
                "Integer weight-only storage cannot use native FP4 arithmetic.",
            )
        if profile.container != "gguf" and g.vendor not in {"nv", "amd"}:
            return result(
                "unsupported",
                "unsupported",
                "No compressed integer serving recipe is cataloged for this platform.",
            )
        return result(
            "w4a16",
            "estimated",
            f"{profile.format_scheme.encoding} compressed storage with BF16 compute proxy; "
            "this artifact does not claim native MXFP4 matmul.",
        )
    if prec not in {"mxfp4", "nvfp4"}:
        if backend == "w4a16":
            return result(
                "unsupported", "unsupported", "W4A16 requires a four-bit weight artifact."
            )
        return result(
            prec,
            "estimated",
            (
                "Published weight format. Kernel and throughput require runtime calibration."
                if profile and profile.source_kind == "exact"
                else "Estimated weight conversion. Checkpoint availability and runtime support are unverified."
            ),
        )
    native = gpu_supports_nvfp4(g) if prec == "nvfp4" else gpu_supports_mxfp4(g)
    if m.hybrid_moe and g.key == "DGX_SPARK" and prec == "mxfp4":
        # The reference fork targets SM90/100/103. The GB10 community port
        # uses Humming with BF16 activations and fallback GDP/sparse kernels.
        return result(
            "unsupported" if backend == "native" else "w4a16",
            "unsupported" if backend == "native" else "estimated",
            "GB10 requires a patched runtime. The Nano community port uses Humming "
            "with BF16 activations. Native FP4 and Flash throughput are unverified.",
            "https://github.com/benjaminpetit/nemochonk-gb10",
        )
    # NVIDIA's published Lightning recipe uses Marlin W4A16 on GB10, even though
    # the hardware has FP4 capability. Storage and the selected kernel are separate.
    spark_recipe = (
        m.key == "nemotron35-lightning" and g.key == "DGX_SPARK" and m.serving_runtime == "vllm"
    )
    if backend == "native" and not native:
        return result(
            "unsupported", "unsupported", "Selected GPU has no native support for this FP4 format."
        )
    if backend == "w4a16" or (backend == "auto" and (not native or spark_recipe)):
        if g.vendor not in {"nv", "amd"}:
            return result(
                "unsupported",
                "unsupported",
                "No compressed W4A16 serving path is cataloged for this platform; choose BF16 expansion.",
            )
        published = (
            m.key == "nemotron35-lightning"
            and m.serving_runtime == "vllm"
            and g.key
            in {
                "DGX_SPARK",
                "H100",
                "H200",
                "A100",
            }
        )
        return result(
            "w4a16",
            "recipe" if published else "estimated",
            "Compressed weights, BF16 matmul; no FP4 peak claimed. "
            + (
                "NVIDIA vLLM 0.27.1 Lightning recipe (reviewed 2026-10-17); selected version and throughput remain unverified."
                if published
                else "Kernel availability and dequantization overhead are uncalibrated; capacity estimate only."
            ),
            "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
            if published
            else "",
        )
    return result(
        "native",
        "estimated",
        "Native FP4 hardware capability; matching runtime kernel and measured utilization are still required.",
    )


def model_gpu_flops(g: GPU, m: Model, prec: str, phase: str = "decode") -> float:
    execution = resolve_execution(g, m, prec)
    if execution.status == "unsupported":
        return 0.0
    if execution.path == "expanded":
        return g.bf16
    profile = m.quantization_profile(prec)
    shares = m.compute_shares(prec, phase)
    if profile is None or not shares:
        return g.bf16 if execution.path == "w4a16" else gpu_flops(g, prec)

    denom = 0.0
    for profile_prec, share in shares.items():
        share = max(float(share), 0.0)
        if share <= 0:
            continue
        rate = (
            g.bf16
            if execution.path == "w4a16" and profile_prec in {"mxfp4", "nvfp4"}
            else gpu_flops(g, profile_prec)
        )
        denom += share / max(rate, 1e-9)
    return (1.0 / denom) if denom > 0 else gpu_flops(g, prec)


def operator_compute_seconds(
    g: GPU, m: Model, prec: str, linear_flops: float, attention_flops: float, phase: str = "decode"
) -> float:
    rate = model_gpu_flops(g, m, prec, phase)
    if rate <= 0:
        return math.inf
    if m.execution_backend == "legacy":
        return (linear_flops + attention_flops) / rate
    # Attention/recurrent operators cannot inherit FP4 GEMM peaks from expert weights.
    return linear_flops / rate + attention_flops / max(g.bf16, 1e-9)
