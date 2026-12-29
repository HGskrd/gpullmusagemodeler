"""Domain assignments."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Optional

from data import (
    GPU,
    GPUS,
    MODELS,
    Model,
    artifact_precision,
    configured_model,
    normalize_precision,
    saved_artifact_id,
    validate_runtime,
    validate_settings,
)
from data.hardware import SPARK_FABRICS

_POOL_GPU_CACHE_MAXSIZE = 256
_POOL_GPU_CACHE: OrderedDict[tuple[str, int, float, str], tuple[GPU, GPU]] = OrderedDict()
_POOL_GPU_CACHE_LOCK = threading.Lock()


def pool_gpu(
    gpu_type: str, gpus_per_machine: int = 0, network_gbps: float = 0.0, spark_fabric: str = "auto"
) -> GPU:
    """Catalog GPU with a bounded LRU of effective machine/network overrides."""
    base = GPUS[gpu_type]
    if not math.isfinite(network_gbps):
        raise ValueError("Network speed must be finite.")
    size = int(gpus_per_machine) if gpus_per_machine > 0 else base.node_size
    if spark_fabric not in SPARK_FABRICS or (gpu_type != "DGX_SPARK" and spark_fabric != "auto"):
        raise ValueError("Invalid DGX Spark network topology.")
    if gpu_type == "DGX_SPARK":
        size = 1
    if size == base.node_size and network_gbps <= 0 and spark_fabric == "auto":
        return base
    # The NIC shares the host link, so scale-out cannot beat peer bandwidth.
    bandwidth = (
        min(network_gbps * 1e9 / 8, max(base.scale_up_collective_bw, base.inter_node_bw))
        if network_gbps > 0
        else base.inter_node_bw
    )
    # Increasing GPUs per machine never creates a wider NVLink/fabric bridge than
    # the card's physical scale-up domain; cross-bridge traffic falls back to PCIe.
    domain = base.scale_up_domain
    if domain == 0 and base.scale_up_p2p_bw_bidir > 128e9 and size > base.node_size:
        domain = base.node_size
    key = (gpu_type, size, bandwidth, spark_fabric)
    with _POOL_GPU_CACHE_LOCK:
        cached = _POOL_GPU_CACHE.get(key)
        # Catalog replacements must not reuse a derived GPU from the old entry.
        if cached is None or cached[0] is not base:
            cached = (
                base,
                replace(
                    base,
                    node_size=size,
                    inter_node_bw=bandwidth,
                    spark_fabric=spark_fabric,
                    scale_up_domain=domain,
                ),
            )
            _POOL_GPU_CACHE[key] = cached
        _POOL_GPU_CACHE.move_to_end(key)
        if len(_POOL_GPU_CACHE) > _POOL_GPU_CACHE_MAXSIZE:
            _POOL_GPU_CACHE.popitem(last=False)
        return cached[1]


@dataclass
class GpuPool:
    uid: int
    gpu_type: str
    count: int
    cost_per_gpu_hour: float = 0.0
    country: str = "FR"
    # Zero uses the pool's automatic machine size or the catalog network speed.
    gpus_per_machine: int = 0
    network_gbps_per_gpu: float = 0.0
    spark_fabric: str = "auto"

    def __post_init__(self):
        if self.spark_fabric not in SPARK_FABRICS or (
            self.gpu_type != "DGX_SPARK" and self.spark_fabric != "auto"
        ):
            raise ValueError("Invalid DGX Spark network topology.")
        if self.gpu_type == "DGX_SPARK":
            # Migrate legacy virtual multi-GPU nodes and aliases of the link cap.
            self.gpus_per_machine = 0
            self.network_gbps_per_gpu = min(200.0, self.network_gbps_per_gpu)

    @property
    def default_machine_size(self) -> int:
        return min(GPUS[self.gpu_type].node_size, max(1, self.count))

    @property
    def gpu(self) -> GPU:
        size = self.gpus_per_machine if self.gpus_per_machine > 0 else self.default_machine_size
        return pool_gpu(self.gpu_type, size, self.network_gbps_per_gpu, self.spark_fabric)

    @property
    def machine_size(self) -> int:
        return self.gpu.node_size

    @property
    def machine_count(self) -> int:
        return max(1, math.ceil(self.count / max(self.machine_size, 1)))

    @property
    def cost_per_gpu_day(self) -> float:
        return self.cost_per_gpu_hour * 24.0

    @property
    def pool_cost_day(self) -> float:
        return self.cost_per_gpu_day * self.count


@dataclass
class ModelAssignment:
    uid: int
    model_key: str
    gpu_uid: int
    gpu_count: int
    tp: int
    dp: int
    prec: str
    pp: int = 1
    prefill_tp: int = 0
    prefill_pp: int = 0
    prefill_dp: int = 0
    # Speculative decoding: "off" disables it; spec_k == 0 is Auto. Auto is a
    # persisted user choice whose effective k is optimized for the deployment's
    # declared probe concurrency; it must not be rewritten to a profile default.
    spec_method: str = "off"
    spec_k: int = 0
    artifact_id: str = ""
    execution_backend: str = "legacy"
    kv_precision: str = "legacy"
    recurrent_precision: str = "legacy"
    serving_runtime: str = "generic"
    runtime_version: str = ""

    def __post_init__(self):
        self.prec = normalize_precision(self.prec)
        model = MODELS[self.model_key]
        self.artifact_id = saved_artifact_id(model, self.prec, self.artifact_id)
        if artifact_precision(model, self.artifact_id) != self.prec:
            raise ValueError("Artifact precision does not match assignment precision.")
        validate_settings(self.execution_backend, self.kv_precision, self.recurrent_precision)
        validate_runtime(self.serving_runtime, self.runtime_version)
        if not self.prefill_tp:
            self.prefill_tp = self.tp
        if not self.prefill_pp:
            self.prefill_pp = self.pp
        if not self.prefill_dp:
            self.prefill_dp = self.dp

    @property
    def model(self) -> Model:
        return configured_model(
            self.model_key,
            self.artifact_id,
            self.execution_backend,
            self.kv_precision,
            self.recurrent_precision,
            self.serving_runtime,
            self.runtime_version,
        )

    @property
    def gpu_spec(self) -> Optional[GPU]:
        return None


def normalize_assignment_spec(am: ModelAssignment) -> None:
    model = MODELS.get(am.model_key)
    profile = model.spec_profile(am.spec_method) if model else None
    am.spec_method = profile.method if profile else "off"
    try:
        am.spec_k = min(max(int(getattr(am, "spec_k", 0)), 0), 32)
    except (TypeError, ValueError):
        am.spec_k = 0
    if am.spec_method == "off":
        am.spec_k = 0
    elif am.spec_k > 0 and profile:
        supported_ks = profile.supported_ks
        if supported_ks and am.spec_k not in supported_ks:
            # Imported scenarios may predate per-profile depth bounds.
            # Preserve the method but migrate the stale manual value to
            # Auto instead of silently snapping to a nearby depth.
            am.spec_k = 0
