"""Engine inference constants."""

from __future__ import annotations

# Wall-clock accelerator draw as a fraction of published board TDP during saturated
# inference. The 0.6–0.8 anchor comes primarily from vLLM measurements on H100/MI300
# and is a transparent starting point, not a portable runtime/hardware guarantee.
GPU_POWER_UTILIZATION = 0.70
LATENT_UNLOCK_STEEPNESS = 4.0
MARGINAL_RECOMMENDATION_LIMIT = 5

DATA_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]  # Fixed to match BATCH_SIZES
EMBEDDING_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
USER_EXP_SWEEP = [
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
]
REALTIME_USER_SWEEP = [
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
]
MAX_REALTIME_USERS = 262_144
UNBOUNDED_BATCH = 1_000_000_000
LONG_CTX_DCP_SEQ = 32768
BATCH_AXIS_HEADROOM = 0.12
PROCESSING_PARETO_COLORS = ["#3266ad", "#1D9E75", "#BA7517", "#7F77DD", "#D85A30", "#A32D2D"]
NIGHT_HOURS = frozenset({22, 23, 0, 1, 2, 3, 4, 5})

# Speculative decoding has a real control-plane cost even when draft weights are
# tiny: launch the draft/verify work, schedule the block, and synchronize the
# rejection sampler.  These are deliberately small, fixed closed-form terms
# (microseconds per speculative cycle), not a claim to simulate a specific
# runtime.  Keeping them explicit prevents MTP from being treated as free.
SPEC_DRAFT_LAUNCH_OVERHEAD_S = 3e-6
SPEC_SCHEDULER_OVERHEAD_S = 4e-6
SPEC_REJECTION_SYNC_OVERHEAD_S = 3e-6
SPEC_AUTO_K_PROBE_CONCURRENCY = 32
SPEC_MIN_BENEFICIAL_SPEEDUP = 1.01
