"""Engine inference execution."""

from __future__ import annotations

import math
from dataclasses import dataclass

from data import (
    GPU,
    Model,
    normalize_precision,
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


def resolve_execution(g: GPU, m: Model, prec: str) -> ExecutionResolution:
    backend = m.execution_backend

    def result(path: str, status: str, note: str, source: str = "") -> ExecutionResolution:
        return ExecutionResolution(path, status, note, m.serving_runtime, m.runtime_version, source)

    if recipe := m.tensorfold:
        if (
            g.key != "DGX_SPARK"
            or g.node_size != 1
            or backend not in {"auto", "legacy"}
            or m.serving_runtime != "generic"
            or prec != recipe.profile.precision_key
            or m.cache_precision not in {"auto", "legacy", recipe.cache_precision}
        ):
            return result(
                "unsupported",
                "unsupported",
                "This EXL3 recipe requires paired DGX Sparks, one GPU per machine, "
                "the default TensorFold runtime, Auto execution and the artifact cache.",
                recipe.source,
            )
        return ExecutionResolution(
            "EXL3",
            "recipe",
            "TensorFold TP2 with NVMe-backed Engram. Compute uses a conservative BF16 proxy.",
            "TensorFold",
            m.runtime_version,
            recipe.source,
        )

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
    profile = m.quantization_profile(prec)
    if profile and profile.format_scheme.encoding.startswith("MLX"):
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
            "Published weight format; kernel and throughput require runtime calibration.",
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
