"""GPU types, hardware catalog, researched TCO, and picker cards."""

import math
from dataclasses import dataclass, replace

from .specs import VENDOR_LABELS
from .tinybox import TINYBOX_GPU_CONFIGS

# NVIDIA DGX Spark User Guide, ConnectX-7 Networking, reviewed 2026-12-18
# https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html
# Two 200 Gb/s ports. Use one directional link per ring hop or switch uplink.
# Rails on a peer link do not imply twice the port rate.
SPARK_FABRICS = {
    "auto": "Direct pairs + switch",
    "pairs": "Direct pairs only",
    "ring": "Direct pairs + rings",
    "switch": "Switch only",
}


@dataclass
class GPU:
    key: str
    name: str
    vendor: str  # 'nv', 'amd', 'intel', or 'apple'
    mem: float  # bytes
    bw: float  # bytes/s, published peak memory bandwidth shown in the UI
    bf16: float  # FLOP/s
    fp8: float  # FLOP/s
    scale_up_p2p_bw_bidir: (
        float  # bytes/s, per-GPU aggregate bidirectional peer BW for node_size topology
    )
    node_size: int = 8
    planner_bw: float | None = (
        None  # bytes/s, optional sustained bandwidth proxy used by planner math
    )
    fp4: float | None = None  # FLOP/s for native dense FP4/MXFP4/NVFP4 tensor paths, when available
    tdp_watts: float = 0.0  # published board TDP — used with a utilization factor for CO2 math
    min_count: int = 1  # minimum pool size when this profile is only sold as a system/rack
    count_multiple: int = 1  # pool sizes snap to this multiple for system/rack-only profiles
    default_tco_per_gpu_hour: float = (
        0.0  # researched owned-hardware TCO, USD per committed GPU-hour
    )

    system_memory_gb: float | None = None
    price_note: str = "Planning estimate; replace with your hardware quote."
    # bytes/s per GPU between machines (scale-out NIC); 25 GB/s = 200 Gb/s per GPU.
    inter_node_bw: float = 25e9
    # One physical CPU/GPU memory pool per SoC. The GPU-visible limit can
    # be smaller than the installed RAM (e.g. Ryzen AI Max).
    unified_memory: bool = False
    spark_fabric: str = "auto"
    # Max GPUs sharing scale_up_p2p_bw_bidir (e.g. 4-way NVLink bridge on H200 NVL PCIe).
    # Zero means the entire machine (node_size) shares the scale-up fabric.
    scale_up_domain: int = 0
    # One-way per-GPU intra-machine bandwidth between scale-up islands (e.g. PCIe Gen5 = 64 GB/s).
    intra_node_fallback_bw: float = 0.0

    def link_issue(self, tp: int, pp: int) -> str:
        if self.key != "DGX_SPARK":
            return ""
        if self.node_size != 1:
            return "Each DGX Spark is one machine with one GB10."
        if self.spark_fabric == "pairs" and tp * pp > 2:
            return "Direct pairs connect at most two Sparks per replica."
        if self.spark_fabric == "ring" and tp > 1 and pp > 1:
            return "Mixed tensor and pipeline groups require a switch in this planner."
        return ""

    def fabric_label(self, width: int) -> str:
        if width <= 1:
            return "Standalone"
        if width == 2 and self.spark_fabric != "switch":
            return "Direct pair"
        return "Switchless ring" if self.spark_fabric == "ring" else "RoCE switch"

    @property
    def mem_gb(self) -> float:
        return self.mem / 1e9

    @property
    def bw_tbs(self) -> float:
        return self.bw / 1e12

    @property
    def vendor_label(self) -> str:
        return VENDOR_LABELS.get(self.vendor, self.vendor.title())

    @property
    def effective_bw(self) -> float:
        return self.planner_bw if self.planner_bw is not None else self.bw

    @property
    def scale_up_collective_bw(self) -> float:
        """One-direction per-GPU bandwidth used by the ring collective model."""
        return self.scale_up_p2p_bw_bidir / 2

    @property
    def effective_scale_up_domain(self) -> int:
        """Physical scale-up domain size within one machine (NVLink/fabric island)."""
        if self.scale_up_domain > 0:
            return min(self.scale_up_domain, max(self.node_size, 1))
        return max(self.node_size, 1)

    @property
    def intra_node_bridge_bw(self) -> float:
        """One-direction per-GPU bandwidth between scale-up islands inside one server."""
        return self.intra_node_fallback_bw or min(self.scale_up_collective_bw, 64e9)

    def tp_collective_bw(self, tp: int) -> float:
        """One-direction per-GPU collective bandwidth for a tensor-parallel group."""
        if tp <= self.effective_scale_up_domain:
            return self.scale_up_collective_bw
        if tp <= self.node_size:
            return self.intra_node_bridge_bw
        return self.inter_node_bw


@dataclass(frozen=True)
class GPUPlannerOption:
    label: str
    gpu_key: str


@dataclass(frozen=True)
class GPUCard:
    name: str
    vendor: str
    architecture: str
    vram: str
    use_case: str
    planner_options: tuple[GPUPlannerOption, ...] = ()
    note: str | None = None


RTX_SPARK_REVIEWED_AT = "2026-11-25"
ASUS_GR1X_SPEC = "https://www.asus.com/displays-desktops/mini-pcs/proart-mini-pc-series/proart-gr1x-mini-pc/techspec/"
ASUS_GR1X_BUY = "https://www.bestbuy.com/product/asus-proart-gr1x-agent-computer-nvidia-rtx-spark-n1x-20-core-2026-64gb-memory-1tb-storage-windows-11-home-black/JJGHGSF5H2/sku/6692907"
MSI_EDGEMESA_BUY = "https://www.newegg.com/p/N82E16883151932"
MI450X_SPEC = "https://www.amd.com/en/products/accelerators/instinct/mi400/mi450x.html"
DGX_RUBIN_NVL8_SPEC = "https://www.nvidia.com/en-us/data-center/dgx-rubin-nvl8/"
AMD_MI400_AVAILABILITY = (
    "https://newsroom.amd.com/documents/2026/11/84f4476b-f064-4f0f-957c-fe484853e178.pdf"
)

RADEON_GPU_SPECS_CAPTURED_AT = "2026-08-19"
RADEON_GPU_SPEC_SOURCES = {
    "RadeonRX9070XT": "https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html",
    "RadeonRX7900XT": "https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html",
    "RadeonRX7900XTX": "https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html",
    "RadeonAIProR9700": "https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html",
}


GPUS: dict[str, GPU] = {
    # Normalized to per-GPU aggregate bidirectional peer-to-peer bandwidth for each local topology.
    # AMD values use aggregate peer-to-peer bandwidth rather than raw per-link or total-transport IF figures.
    # Public NVIDIA product pages often quote sparse tensor throughput; use dense rates for planner math.
    # Ampere GPUs without native FP8 use BF16/FP16 tensor throughput for the FP8 planner path.
    "A100": GPU("A100", "A100 80GB SXM", "nv", 80e9, 2.039e12, 312e12, 312e12, 600e9, 8),
    "A100_40": GPU("A100_40", "A100 40GB PCIe", "nv", 40e9, 1.555e12, 312e12, 312e12, 64e9, 8),
    "A10": GPU("A10", "A10 24GB PCIe", "nv", 24e9, 600e9, 125e12, 125e12, 64e9, 8),
    "H100": GPU("H100", "H100 80GB SXM", "nv", 80e9, 3.35e12, 989e12, 1979e12, 900e9, 8),
    "H200": GPU("H200", "H200 141GB SXM", "nv", 141e9, 4.8e12, 989e12, 1979e12, 900e9, 8),
    "L40S": GPU("L40S", "L40S 48GB", "nv", 48e9, 864e9, 362.05e12, 733e12, 64e9, 8),
    "L4": GPU("L4", "L4 24GB", "nv", 24e9, 300e9, 121e12, 242.5e12, 64e9, 8),
    "RTXPRO6000_BSE": GPU(
        "RTXPRO6000_BSE",
        "RTX PRO 6000 Blackwell Server Edition 96GB",
        "nv",
        96e9,
        1.597e12,
        500000000000000.0,
        1000000000000000.0,
        128e9,
        8,
    ),
    "RTXPRO6000_BW_WS": GPU(
        "RTXPRO6000_BW_WS",
        "RTX PRO 6000 Blackwell Workstation 96GB",
        "nv",
        96e9,
        1.792e12,
        503800000000000.0,
        1007600000000000.0,
        128e9,
        4,
    ),
    "RTXPRO5000_BW_72": GPU(
        "RTXPRO5000_BW_72",
        "RTX PRO 5000 Blackwell 72GB",
        "nv",
        72e9,
        1.344e12,
        267750000000000.0,
        535500000000000.0,
        128e9,
        4,
    ),
    "RTX6000_ADA": GPU(
        "RTX6000_ADA",
        "RTX 6000 Ada Generation 48GB",
        "nv",
        48e9,
        960e9,
        364.25e12,
        728.5e12,
        64e9,
        4,
    ),
    "RTX5090": GPU(
        "RTX5090",
        "GeForce RTX 5090 32GB",
        "nv",
        32e9,
        1.792e12,
        209500000000000.0,
        419000000000000.0,
        128e9,
        1,
    ),
    "RTX4090": GPU(
        "RTX4090",
        "GeForce RTX 4090 24GB",
        "nv",
        24e9,
        1.008e12,
        165150000000000.0,
        330300000000000.0,
        64e9,
        1,
    ),
    "RTX3090": GPU(
        "RTX3090",
        "GeForce RTX 3090 24GB",
        "nv",
        24e9,
        936e9,
        71150000000000.0,
        71150000000000.0,
        64e9,
        1,
    ),
    # N1X desktop compute uses the existing GB10 dense roofline proxy.
    "RTX_SPARK_ASUS_GR1X_64": GPU(
        "RTX_SPARK_ASUS_GR1X_64",
        "ASUS ProArt GR1X N1X 64GB",
        "nv",
        64e9,
        300e9,
        125e12,
        250e12,
        0.0,
        1,
        system_memory_gb=64,
        inter_node_bw=1.25e9,
        price_note="US retail 64GB/1TB configuration at $4,499.99, reviewed 2026-11-25. Energy uses the published 140 W TDP as a proxy for wall power.",
    ),
    "RTX_SPARK_MSI_EDGEMESA_128": GPU(
        "RTX_SPARK_MSI_EDGEMESA_128",
        "MSI EdgeMesa N AI+ N1X 128GB",
        "nv",
        128e9,
        273e9,
        125e12,
        250e12,
        0.0,
        1,
        system_memory_gb=128,
        inter_node_bw=1.25e9,
        price_note="US retail X-005US 128GB/4TB configuration at $7,499, reviewed 2026-11-25. The 240 W adapter rating is an upper-bound TCO power proxy.",
    ),
    "DGX_SPARK": GPU(
        "DGX_SPARK", "DGX Spark GB10 128GB", "nv", 128e9, 273e9, 125e12, 250e12, 25e9, 1
    ),
    "GB200": GPU(
        "GB200",
        "GB200 NVL72 Grace Blackwell 186GB/GPU",
        "nv",
        186e9,
        8e12,
        2.5e15,
        5e15,
        3.6e12,
        72,
        min_count=72,
        count_multiple=72,
    ),
    "B200": GPU(
        "B200",
        "B200 180GB HGX/DGX",
        "nv",
        180e9,
        8e12,
        2.25e15,
        4.5e15,
        1.8e12,
        8,
        min_count=8,
        count_multiple=8,
    ),
    "B300": GPU(
        "B300",
        "B300 Blackwell Ultra 288GB HGX/DGX",
        "nv",
        288e9,
        8e12,
        2.5e15,
        5e15,
        1.8e12,
        8,
        min_count=8,
        count_multiple=8,
    ),
    "GB300": GPU(
        "GB300",
        "GB300 NVL72 Blackwell Ultra 288GB/GPU",
        "nv",
        288e9,
        8e12,
        2.5e15,
        5e15,
        3.6e12,
        72,
        min_count=72,
        count_multiple=72,
    ),
    "DGX_STATION_GB300": GPU(
        "DGX_STATION_GB300",
        "DGX Station GB300 Blackwell Ultra 252GB",
        "nv",
        252e9,
        7.1e12,
        2.5e15,
        5e15,
        100e9,
        2,
        system_memory_gb=496,
    ),
    # NVIDIA reference specs for one GPU in the rack-only 72-GPU NVLink 6 domain.
    "RUBIN_NVL72": GPU(
        "RUBIN_NVL72",
        "Vera Rubin NVL72 288GB/GPU (rack reference)",
        "nv",
        288e9,
        19.2e12,
        4e15,
        17.5e15,
        3e12,
        72,
        min_count=72,
        count_multiple=72,
    ),
    # NVIDIA DGX Rubin NVL8, reviewed 2026-12-29 against the live product spec table
    # (2 TB HBM4, 130 TB/s, 270 PF dense NVFP4, 130 PF dense FP8, 24 TB/s NVLink 6,
    # 8x 800 Gb/s ConnectX-9, ~24 kW system power) and Oct 2026 Vera Rubin Datasheet
    # (32 PF dense FP16/BF16 for 8x Rubin NVL8). System totals are divided by 8 GPUs.
    "DGX_RUBIN_NVL8": GPU(
        "DGX_RUBIN_NVL8",
        "DGX Rubin NVL8 250GB/GPU",
        "nv",
        250e9,
        16.25e12,
        4e15,
        16.25e15,
        3e12,
        node_size=8,
        min_count=8,
        count_multiple=8,
        inter_node_bw=100e9,
    ),
    "A40": GPU(
        "A40",
        "A40 48GB",
        "nv",
        48e9,
        696e9,
        149.7e12,
        149.7e12,
        112.5e9,
        2,
        scale_up_domain=2,
        intra_node_fallback_bw=32e9,
    ),
    "A30": GPU(
        "A30",
        "A30 24GB",
        "nv",
        24e9,
        933e9,
        165e12,
        165e12,
        200e9,
        2,
        scale_up_domain=2,
        intra_node_fallback_bw=32e9,
    ),
    "A6000": GPU(
        "A6000",
        "RTX A6000 48GB",
        "nv",
        48e9,
        768e9,
        154.85e12,
        154.85e12,
        112.5e9,
        2,
        scale_up_domain=2,
        intra_node_fallback_bw=32e9,
    ),
    "A4000": GPU("A4000", "RTX A4000 16GB", "nv", 16e9, 448e9, 76.7e12, 76.7e12, 64e9, 1),
    "A2000_MOBILE": GPU(
        "A2000_MOBILE", "RTX A2000 Laptop GPU 8GB", "nv", 8e9, 192e9, 37.5e12, 37.5e12, 64e9, 1
    ),
    "T4": GPU("T4", "T4 16GB", "nv", 16e9, 320e9, 65e12, 65e12, 32e9, 8),
    "V100": GPU("V100", "V100 32GB SXM2", "nv", 32e9, 900e9, 125e12, 125e12, 300e9, 8),
    "JETSON_AGX_THOR": GPU(
        "JETSON_AGX_THOR", "Jetson AGX Thor 128GB", "nv", 128e9, 273e9, 258.75e12, 517.5e12, 25e9, 1
    ),
    "MI250X": GPU("MI250X", "MI250X 128GB", "amd", 128e9, 3.2e12, 383e12, 383e12, 800e9, 8),
    "MI300X": GPU("MI300X", "MI300X 192GB", "amd", 192e9, 5.3e12, 1307e12, 2615e12, 896e9, 8),
    "MI325X": GPU("MI325X", "MI325X 256GB", "amd", 256e9, 6e12, 1307e12, 2615e12, 896e9, 8),
    "MI350X": GPU("MI350X", "MI350X 288GB", "amd", 288e9, 8e12, 2010e12, 4020e12, 1075.2e9, 8),
    "MI355X": GPU("MI355X", "MI355X 288GB", "amd", 288e9, 8e12, 2512e12, 5037e12, 1075.2e9, 8),
    # AMD now identifies the Helios accelerator as MI455X.  Keep MI400 below as
    # a hidden compatibility key so previously saved planner states still load.
    "MI455X": GPU(
        "MI455X", "Instinct MI455X 432GB", "amd", 432e9, 23.3e12, 5e15, 20.1e15, 3.6e12, 72
    ),
    "HELIOS_MI455X": GPU(
        "HELIOS_MI455X",
        "AMD Helios (72× MI455X) 432GB/GPU",
        "amd",
        432e9,
        23.3e12,
        5e15,
        20.1e15,
        3.6e12,
        72,
        min_count=72,
        count_multiple=72,
    ),
    "HELIOS_MI450X": GPU(
        "HELIOS_MI450X",
        "AMD Helios (72× MI450X) 288GB/GPU",
        "amd",
        288e9,
        23.3e12,
        5e15,
        20.1e15,
        3.6e12,
        72,
        min_count=72,
        count_multiple=72,
        inter_node_bw=300e9,  # 600 GB/s aggregate bidirectional per accelerator
    ),
    "MI400": GPU(
        "MI400",
        "MI400 Series compatibility profile (MI455X) 432GB",
        "amd",
        432e9,
        23.3e12,
        5e15,
        20.1e15,
        3.6e12,
        72,
    ),
    "RadeonProW7900": GPU(
        "RadeonProW7900", "Radeon PRO W7900 48GB", "amd", 48e9, 864e9, 123e12, 123e12, 64e9, 1
    ),
    # Radeon desktop/workstation cards have no dedicated scale-up fabric in the planner.
    # Their BF16/FP8 fields use AMD's dense matrix peaks where native, and fall back to
    # dense FP16 matrix throughput on RDNA 3, which has no native FP8 path.
    "RadeonRX9070XT": GPU(
        "RadeonRX9070XT", "Radeon RX 9070 XT 16GB", "amd", 16e9, 640e9, 195e12, 389e12, 128e9, 1
    ),
    "RadeonRX7900XT": GPU(
        "RadeonRX7900XT", "Radeon RX 7900 XT 20GB", "amd", 20e9, 800e9, 103e12, 103e12, 64e9, 1
    ),
    "RadeonRX7900XTX": GPU(
        "RadeonRX7900XTX", "Radeon RX 7900 XTX 24GB", "amd", 24e9, 960e9, 123e12, 123e12, 64e9, 1
    ),
    "RadeonAIProR9700": GPU(
        "RadeonAIProR9700",
        "Radeon AI PRO R9700 32GB",
        "amd",
        32e9,
        640e9,
        191e12,
        383e12,
        128e9,
        1,
    ),
    # Tenstorrent publishes BLOCKFP8, rather than IEEE FP8, peak performance.
    # BF16 is a conservative half-rate planner proxy until a native BF16 peak is published.
    "TT_BLACKHOLE_P100A": GPU(
        "TT_BLACKHOLE_P100A",
        "Tenstorrent Blackhole p100a 28GB",
        "tenstorrent",
        28e9,
        448e9,
        332e12,
        664e12,
        64e9,
        1,
    ),
    "TT_BLACKHOLE_P150": GPU(
        "TT_BLACKHOLE_P150",
        "Tenstorrent Blackhole p150 32GB",
        "tenstorrent",
        32e9,
        512e9,
        332e12,
        664e12,
        800e9,
        8,
    ),
    # QuietBox 2, reviewed 2026-12-22. Use the p150 compute proxy per Blackhole
    # chip and one 800 Gb/s peer path in each direction across the two cards.
    "TT_QUIETBOX_2": GPU(
        "TT_QUIETBOX_2",
        "Tenstorrent QuietBox 2 (4×) 32GB/ASIC",
        "tenstorrent",
        32e9,
        512e9,
        332e12,
        664e12,
        200e9,
        node_size=4,
        min_count=4,
        count_multiple=4,
        inter_node_bw=0.125e9 / 4,  # Shared Gigabit LAN
        price_note="$9,999 per four-chip workstation. Power uses the 1,100 W combined card limit.",
    ),
    "TT_GALAXY_BLACKHOLE": GPU(
        "TT_GALAXY_BLACKHOLE",
        "Tenstorrent Galaxy Blackhole (32×) 32GB/ASIC",
        "tenstorrent",
        32e9,
        512e9,
        359.375e12,
        718.75e12,
        1e12,
        32,
        min_count=32,
        count_multiple=32,
    ),
    "FURIOSA_RNGD": GPU(
        "FURIOSA_RNGD", "FuriosaAI RNGD 48GB", "furiosa", 48e9, 1.5e12, 256e12, 512e12, 64e9, 1
    ),
    # Intel does not publish dense BF16/FP8 peak figures for these public pages, so the planner
    # uses transparent proxy rooflines derived from the nearest available official disclosures.
    "Gaudi2": GPU("Gaudi2", "Gaudi 2 96GB", "intel", 96e9, 2.45e12, 432e12, 865e12, 300e9, 8),
    "Gaudi3": GPU("Gaudi3", "Gaudi 3 128GB", "intel", 128e9, 3.7e12, 1.3e15, 2.6e15, 900e9, 4),
    "CrescentIsland": GPU(
        "CrescentIsland",
        "Intel D-series / D270 up to 480GB (sampling)",
        "intel",
        480e9,
        1.5e12,
        183.5e12,
        367e12,
        128e9,
        8,
    ),
    "ArcProB70": GPU(
        "ArcProB70", "Arc Pro B70 32GB", "intel", 32e9, 608e9, 183.5e12, 367e12, 128e9, 8
    ),
    "ArcProB60": GPU(
        "ArcProB60", "Arc Pro B60 24GB", "intel", 24e9, 456e9, 98.5e12, 197e12, 64e9, 8
    ),
    "ArcProB50": GPU("ArcProB50", "Arc Pro B50 16GB", "intel", 16e9, 224e9, 85e12, 170e12, 64e9, 8),
    # Apple publishes peak unified-memory bandwidth and GPU-core counts, but not dense BF16/FP8
    # tensor rooflines or sustained inference bandwidth. We therefore keep Apple's peak bandwidth
    # for display, while planner_bw + BF16/FP8 proxies are calibrated conservatively against
    # whatcani.run Apple-device decode/prefill scaling across MLX/GGUF runs.
    "MAC_MINI_M4_PRO": GPU(
        "MAC_MINI_M4_PRO",
        "Mac mini M4 Pro 64GB",
        "apple",
        64e9,
        273e9,
        16e12,
        16e12,
        50e9,
        1,
        273e9,
    ),
    "MAC_STUDIO_M4_MAX": GPU(
        "MAC_STUDIO_M4_MAX",
        "Mac Studio M4 Max 128GB",
        "apple",
        128e9,
        546e9,
        26e12,
        26e12,
        50e9,
        1,
        410e9,
    ),
    "MAC_STUDIO_M3_ULTRA": GPU(
        "MAC_STUDIO_M3_ULTRA",
        "Mac Studio M3 Ultra 512GB",
        "apple",
        512e9,
        819e9,
        48e12,
        48e12,
        50e9,
        1,
        560e9,
    ),
    "MAC_STUDIO_M5_MAX": GPU(
        "MAC_STUDIO_M5_MAX",
        "Mac Studio M5 Max 128GB",
        "apple",
        128e9,
        614e9,
        30e12,
        30e12,
        50e9,
        1,
        461e9,
    ),
    "MAC_STUDIO_M5_ULTRA": GPU(
        "MAC_STUDIO_M5_ULTRA",
        "Mac Studio M5 Ultra 512GB",
        "apple",
        512e9,
        1.2e12,
        60e12,
        60e12,
        50e9,
        1,
        900e9,
    ),
}

# Purchasable variants added 2026-10-17. Primary sources and proxy notes live
# beside the chooser metadata in hardware_picker.py and docs/hardware-catalog.md.
GPUS.update(
    {
        "A100_80_PCIE": GPU(
            "A100_80_PCIE",
            "A100 80GB PCIe",
            "nv",
            80e9,
            1.935e12,
            312e12,
            312e12,
            64e9,
            1,
            tdp_watts=300,
        ),
        "A100_40_SXM": GPU(
            "A100_40_SXM",
            "A100 40GB SXM",
            "nv",
            40e9,
            1.555e12,
            312e12,
            312e12,
            600e9,
            8,
            tdp_watts=400,
        ),
        "H100_PCIE": GPU(
            "H100_PCIE",
            "H100 80GB PCIe",
            "nv",
            80e9,
            2e12,
            756e12,
            1513e12,
            128e9,
            1,
            tdp_watts=350,
        ),
        "H100_NVL": GPU(
            "H100_NVL",
            "H100 NVL 94GB PCIe",
            "nv",
            94e9,
            3.9e12,
            835.5e12,
            1670.5e12,
            600e9,
            2,
            tdp_watts=400,
            scale_up_domain=2,
            intra_node_fallback_bw=64e9,
        ),
        "H200_NVL": GPU(
            "H200_NVL",
            "H200 NVL 141GB PCIe",
            "nv",
            141e9,
            4.8e12,
            835.5e12,
            1670.5e12,
            900e9,
            4,
            tdp_watts=600,
            scale_up_domain=4,
            intra_node_fallback_bw=64e9,
        ),
        "RTX3060_12": GPU(
            "RTX3060_12",
            "GeForce RTX 3060 12GB",
            "nv",
            12e9,
            360e9,
            25500000000000.0,
            25500000000000.0,
            32e9,
            1,
            tdp_watts=170,
        ),
        "RTX4060TI_16": GPU(
            "RTX4060TI_16",
            "GeForce RTX 4060 Ti 16GB",
            "nv",
            16e9,
            288e9,
            44125000000000.0,
            88250000000000.0,
            32e9,
            1,
            tdp_watts=165,
        ),
        "RTX5060TI_16": GPU(
            "RTX5060TI_16",
            "GeForce RTX 5060 Ti 16GB",
            "nv",
            16e9,
            448e9,
            47437500000000.0,
            94875000000000.0,
            64e9,
            1,
            fp4=379500000000000.0,
            tdp_watts=180,
        ),
        "RYZEN_AI_MAX_395_128": GPU(
            "RYZEN_AI_MAX_395_128",
            "Ryzen AI Max+ 395 128GB system (96GB GPU budget)",
            "amd",
            96e9,
            256e9,
            29.7e12,
            29.7e12,
            10e9,
            1,
            planner_bw=200e9,
            tdp_watts=120,
            system_memory_gb=128,
        ),
    }
)
# Memory tiers retain the same GPU bin and bandwidth. Never reuse an entry key.
for _key, _parent, _name, _mem in (
    ("MAC_STUDIO_M5_MAX_64", "MAC_STUDIO_M5_MAX", "Mac Studio M5 Max 64GB", 64e9),
    ("MAC_STUDIO_M5_ULTRA_256", "MAC_STUDIO_M5_ULTRA", "Mac Studio M5 Ultra 256GB", 256e9),
    ("MAC_STUDIO_M4_MAX_64", "MAC_STUDIO_M4_MAX", "Mac Studio M4 Max 64GB", 64e9),
    ("MAC_STUDIO_M3_ULTRA_256", "MAC_STUDIO_M3_ULTRA", "Mac Studio M3 Ultra 256GB", 256e9),
    ("MAC_MINI_M4_PRO_48", "MAC_MINI_M4_PRO", "Mac mini M4 Pro 48GB", 48e9),
):
    GPUS[_key] = replace(GPUS[_parent], key=_key, name=_name, mem=_mem)

GPU_FP4_FLOPS = {
    # Native dense FP4 tensor paths. Sparse marketing figures are intentionally not used.
    "RTXPRO6000_BSE": 2000000000000000.0,
    "RTXPRO6000_BW_WS": 2015200000000000.0,
    "RTXPRO5000_BW_72": 1071000000000000.0,
    "RTX5090": 1676000000000000.0,
    "DGX_SPARK": 500e12,
    "RTX_SPARK_ASUS_GR1X_64": 500e12,
    "RTX_SPARK_MSI_EDGEMESA_128": 500e12,
    "GB200": 10e15,
    "B200": 9e15,
    "B300": 15e15,
    "GB300": 15e15,
    "DGX_STATION_GB300": 15e15,
    "DGX_RUBIN_NVL8": 33.75e15,
    "JETSON_AGX_THOR": 1035e12,
    "MI350X": 9.2e15,
    "MI355X": 10.1e15,
    "MI455X": 40.3e15,
    "HELIOS_MI455X": 40.3e15,
    "HELIOS_MI450X": 40.3e15,
    "MI400": 40.3e15,
}
# Published inference headline retained for display/provenance only. NVIDIA
# footnotes these values as sparse, so they must not enter dense rooflines.
GPU_INFERENCE_FP4_FLOPS = {"RUBIN_NVL72": 50e15, "DGX_RUBIN_NVL8": 50e15}
for _k, _fp4 in GPU_FP4_FLOPS.items():
    if _k in GPUS:
        GPUS[_k].fp4 = float(_fp4)

# Published board TDPs (watts). Used with a utilization factor to estimate per-task energy.
# Sources: vendor product pages; Mac figures use whole-system measured peak.
GPU_TDP_WATTS = {
    "A100": 400,
    "A100_40": 250,
    "A10": 150,
    "H100": 700,
    "H200": 700,
    "L40S": 350,
    "L4": 72,
    "RTXPRO6000_BSE": 600,
    "RTXPRO6000_BW_WS": 600,
    "RTXPRO5000_BW_72": 300,
    "RTX6000_ADA": 300,
    "RTX5090": 575,
    "RTX4090": 450,
    "RTX3090": 350,
    "DGX_SPARK": 140,
    "RTX_SPARK_ASUS_GR1X_64": 140,
    "GB200": 1200,
    "B200": 1000,
    "B300": 1400,
    "GB300": 1400,
    "DGX_STATION_GB300": 1600,
    # Whole-system ~24 kW published power divided across 8 GPUs.
    "DGX_RUBIN_NVL8": 3000,
    "A40": 300,
    "A30": 165,
    "A6000": 300,
    "A4000": 140,
    "A2000_MOBILE": 95,
    "T4": 70,
    "V100": 300,
    "JETSON_AGX_THOR": 130,
    "MI250X": 560,
    "MI300X": 750,
    "MI325X": 1000,
    "MI350X": 1000,
    "MI355X": 1400,
    "MI455X": 1500,
    "HELIOS_MI455X": 1500,
    "MI400": 1500,
    "RadeonProW7900": 295,
    "RadeonRX9070XT": 304,
    "RadeonRX7900XT": 315,
    "RadeonRX7900XTX": 355,
    "RadeonAIProR9700": 300,
    "TT_BLACKHOLE_P100A": 300,
    "TT_BLACKHOLE_P150": 300,
    "TT_QUIETBOX_2": 275,
    "TT_GALAXY_BLACKHOLE": 350,
    "FURIOSA_RNGD": 180,
    "Gaudi2": 600,
    "Gaudi3": 900,
    "CrescentIsland": 350,
    "ArcProB70": 230,
    "ArcProB60": 200,
    "ArcProB50": 70,
    "MAC_MINI_M4_PRO": 140,
    "MAC_STUDIO_M4_MAX": 270,
    "MAC_STUDIO_M3_ULTRA": 480,
    # Apple does not publish whole-system peak draw for these configurations.
    "MAC_STUDIO_M5_MAX": 0,
    "MAC_STUDIO_M5_ULTRA": 0,
    "MAC_STUDIO_M4_MAX_64": 270,
    "MAC_STUDIO_M3_ULTRA_256": 480,
    "MAC_MINI_M4_PRO_48": 140,
}
for _k, _w in GPU_TDP_WATTS.items():
    if _k in GPUS:
        GPUS[_k].tdp_watts = float(_w)


# Owned-hardware TCO defaults.  Acquisition prices are USD per GPU (or per
# accelerator inside a complete system) researched from current vendor, retailer,
# and market-tracker listings.  Board-only prices receive a 15% host/network/power
# infrastructure allocation; complete systems and racks already include it.
# Amortization is deliberately conservative at four years: hyperscalers use longer
# schedules, while AI-native operators commonly use four-to-five-year cycles.
GPU_TCO_PRICING_CAPTURED_AT = "2026-07-21"
GPU_TCO_USEFUL_LIFE_HOURS = 4 * 365 * 24
GPU_TCO_BOARD_INFRA_UPLIFT = 1.15
GPU_TCO_FACILITY_OPS_UPLIFT = 1.10
GPU_TCO_AVG_POWER_UTILIZATION = 0.80
GPU_TCO_PUE = 1.50
GPU_TCO_ELECTRICITY_USD_PER_KWH = 0.20

GPU_TCO_PRICE_USD: dict[str, float] = {
    # NVIDIA datacenter: current new/refurbished market or reported system pricing.
    "A100": 15_000.0,
    "A100_40": 8_000.0,
    "A10": 2_500.0,
    "H100": 32_000.0,
    "H200": 38_000.0,
    "L40S": 8_600.0,
    "L4": 2_800.0,
    "GB200": 3_100_000.0 / 72.0,
    "B200": 45_000.0,
    "B300": 50_000.0,  # proxy: GB300 rack premium over GB200
    "GB300": 3_900_000.0 / 72.0,
    "DGX_STATION_GB300": 110_000.0,  # channel-reported midpoint; no public list price
    "RUBIN_NVL72": 7_800_000.0 / 72.0,  # Morgan Stanley owned-rack estimate
    "DGX_RUBIN_NVL8": 0.0,  # enterprise quote required
    "A40": 4_500.0,
    "A30": 4_600.0,
    "T4": 542.0,  # current used-market typical price, not launch MSRP
    "V100": 699.0,  # current used-market typical price, not launch MSRP
    # NVIDIA workstation, desktop, and edge.
    "RTXPRO6000_BSE": 13_250.0,  # proxy from official workstation-edition marketplace price
    "RTXPRO6000_BW_WS": 13_250.0,
    "RTXPRO5000_BW_72": 8_700.0,
    "RTX6000_ADA": 7_237.0,
    "RTX5090": 3_766.0,
    "RTX4090": 2_264.0,
    "RTX3090": 1_144.0,
    "DGX_SPARK": 3_999.0,
    "RTX_SPARK_ASUS_GR1X_64": 4_499.99,
    "RTX_SPARK_MSI_EDGEMESA_128": 7_499.0,
    "A6000": 3_500.0,
    "A4000": 900.0,
    "A2000_MOBILE": 600.0,  # proxy: no standalone mobile-GPU price
    "JETSON_AGX_THOR": 3_499.0,
    # AMD.  MI455X uses the reported Helios rack midpoint divided by 72 GPUs.
    "MI250X": 1_732.0,  # current refurbished OAM market; EOL part
    "MI300X": 12_500.0,
    "MI325X": 15_000.0,  # proxy from reported MI300X premium
    "MI350X": 25_000.0,
    "MI355X": 27_500.0,  # proxy: liquid-cooled MI350X variant
    "MI455X": 5_250_000.0 / 72.0,
    "HELIOS_MI455X": 5_250_000.0 / 72.0,
    "HELIOS_MI450X": 0.0,  # quote required
    "MI400": 5_250_000.0 / 72.0,
    "RadeonProW7900": 3_999.0,
    "RadeonRX9070XT": 599.0,  # official launch SEP; board-partner pricing varies
    "RadeonRX7900XT": 899.0,  # official launch SEP; current used/new pricing varies
    "RadeonRX7900XTX": 999.0,  # official launch SEP; current used/new pricing varies
    "RadeonAIProR9700": 1_299.0,
    # Specialist accelerators, Intel, and Apple.
    "TT_BLACKHOLE_P100A": 999.0,
    "TT_BLACKHOLE_P150": 1_399.0,
    "TT_QUIETBOX_2": 9_999.0 / 4,
    "TT_GALAXY_BLACKHOLE": 160_000.0 / 32.0,  # official list, captured 2026-11-11
    "FURIOSA_RNGD": 7_000.0,  # proxy: no public card price; L40S-class
    "Gaudi2": 65_000.0 / 8.0,
    "Gaudi3": 125_000.0 / 8.0,
    "CrescentIsland": 8_500.0,  # proxy: preview card, RTX PRO 6000 class
    "ArcProB70": 949.0,
    "ArcProB60": 599.0,
    "ArcProB50": 299.0,
    "MAC_MINI_M4_PRO": 2_199.0,
    "MAC_STUDIO_M4_MAX": 3_499.0,
    "MAC_STUDIO_M3_ULTRA": 9_499.0,
    # No configuration-matched quote: do not use the launch starting prices.
    "MAC_STUDIO_M5_MAX": 0.0,
    "MAC_STUDIO_M5_ULTRA": 0.0,
    "A100_80_PCIE": 0.0,
    "A100_40_SXM": 0.0,
    "H100_PCIE": 0.0,
    "H100_NVL": 0.0,
    "H200_NVL": 0.0,
    "RTX3060_12": 0.0,
    "RTX4060TI_16": 0.0,
    "RTX5060TI_16": 0.0,
    "RYZEN_AI_MAX_395_128": 0.0,
    "MAC_STUDIO_M5_MAX_64": 0.0,
    "MAC_STUDIO_M5_ULTRA_256": 0.0,
    "MAC_STUDIO_M4_MAX_64": 0.0,
    "MAC_STUDIO_M3_ULTRA_256": 0.0,
    "MAC_MINI_M4_PRO_48": 0.0,
}

GPU_TCO_COMPLETE_SYSTEMS = frozenset(
    {
        "DGX_SPARK",
        "RTX_SPARK_ASUS_GR1X_64",
        "RTX_SPARK_MSI_EDGEMESA_128",
        "HELIOS_MI450X",
        "GB200",
        "GB300",
        "DGX_STATION_GB300",
        "RUBIN_NVL72",
        "DGX_RUBIN_NVL8",
        "JETSON_AGX_THOR",
        "MI455X",
        "HELIOS_MI455X",
        "MI400",
        "TT_QUIETBOX_2",
        "TT_GALAXY_BLACKHOLE",
        "MAC_MINI_M4_PRO",
        "MAC_STUDIO_M4_MAX",
        "MAC_STUDIO_M3_ULTRA",
        "MAC_STUDIO_M5_MAX",
        "MAC_STUDIO_M5_ULTRA",
    }
)

# Rubin board power is intentionally unpublished in the performance catalog.  The
# TCO default still needs an energy term, so use a conservative 2 kW per-GPU rack
# proxy without turning that estimate into a published TDP claim.
GPU_TCO_POWER_WATTS_OVERRIDE = {
    "RUBIN_NVL72": 2_000.0,
    "RTX_SPARK_MSI_EDGEMESA_128": 240.0,
}

QUIETBOX_2_BUY = "https://tenstorrent.com/hardware/tt-quietbox"

GPU_TCO_PRICE_SOURCES = {
    "Tenstorrent QuietBox 2": QUIETBOX_2_BUY,
    "NVIDIA current market": "https://gpupoet.com/gpu/price-compare",
    "NVIDIA datacenter pricing guide": "https://intuitionlabs.ai/articles/nvidia-ai-gpu-pricing-guide",
    "NVIDIA Blackwell rack pricing": "https://www.spheron.network/blog/gb300-nvl72-vs-gb200-nvl72-pricing-availability-2026/",
    "NVIDIA Rubin rack estimate": "https://www.tomshardware.com/tech-industry/artificial-intelligence/nvidias-memory-costs-soar-485-percent-latest-ai-systems-now-cost-usd7-8-million-to-build-memory-now-comprises-25-percent-of-the-total-cost-rubin-gpus-a-mere-usd50-000-apiece",
    "NVIDIA DGX Station channel pricing": "https://www.servethehome.com/nvidia-dgx-station-systems-available-at-last-gb300-gb200-workstations-for-your-desktop/",
    "NVIDIA RTX PRO official marketplace": "https://marketplace.nvidia.com/en-us/enterprise/laptops-workstations/nvidia-rtx-pro-6000-blackwell-workstation-edition/",
    "ASUS ProArt GR1X 64GB US retail": ASUS_GR1X_BUY,
    "MSI EdgeMesa X-005US 128GB US retail": MSI_EDGEMESA_BUY,
    "NVIDIA DGX Spark official marketplace": "https://marketplace.nvidia.com/en-us/enterprise/personal-ai-supercomputers/dgx-spark/",
    "NVIDIA Jetson Thor official marketplace": "https://marketplace.nvidia.com/en-us/enterprise/robotics-edge/jetson-thor-developer-kit/",
    "AMD MI250X current refurbished market": "https://harddiskdirect.com/p41933-001-1722798.html",
    "AMD Helios estimate": "https://www.trendforce.com/news/2026/07/21/news-amds-first-rack-scale-ai-system-helios-challenges-nvidia-with-hbm4-memory-edge-but-reportedly-comes-at-a-higher-price/",
    "AMD MI300X estimate": "https://www.tomshardware.com/tech-industry/artificial-intelligence/nvidias-h100-ai-gpus-cost-up-to-four-times-more-than-amds-competing-mi300x-amds-chips-cost-dollar10-to-dollar15k-apiece-nvidias-h100-has-peaked-beyond-dollar40000",
    "AMD MI350X reported price": "https://www.investors.com/news/technology/amd-stock-ai-chip-price-increase-nvidia/",
    "AMD MI325X pricing context": "https://deploybase.ai/articles/amd-mi325x-price",
    "AMD Radeon PRO W7900 launch pricing": "https://www.amd.com/en/products/graphics/workstations/radeon-pro/w7900.html",
    "AMD Radeon RX 9070 XT launch SEP": "https://ir.amd.com/news-events/press-releases/detail/1238/amd-unveils-next-generation-amd-rdna-4-architecture-with-the-launch-of-amd-radeon-rx-9000-series-graphics-cards",
    "AMD Radeon RX 7900 XT/XTX launch SEP": "https://ir.amd.com/news-events/press-releases/detail/1099/amd-unveils-worlds-most-advanced-gaming-graphics-cards-built-on-groundbreaking-amd-rdna-3-architecture-with-chiplet-design",
    "AMD Radeon AI PRO R9700 MSRP": "https://www.techpowerup.com/342203/amd-radeon-ai-pro-r9700-gpu-arrives-october-27-at-usd-1-299-for-retail",
    "Tenstorrent official card pricing": "https://tenstorrent.com/en/hardware/cards",
    "Tenstorrent Galaxy official pricing": "https://tenstorrent.com/en/hardware/galaxy",
    "FuriosaAI RNGD availability": "https://furiosa.ai/blog/rngd-enters-mass-production-the-high-performance-ai-accelerator-for-any-data-center",
    "Intel Gaudi official UBB pricing": "https://www.servethehome.com/intel-gaudi-2-8x-oam-ubb-65k-gaudi-3-125k-and-includes-networking/",
    "Intel Crescent Island preview": "https://newsroom.intel.com/artificial-intelligence/intel-to-expand-ai-accelerator-portfolio-with-new-gpu",
    "Intel Arc Pro B50 MSRP": "https://www.tomshardware.com/pc-components/gpus/intel-launches-usd299-arc-pro-b50-with-16gb-of-memory-project-battlematrix-workstations-with-24gb-arc-pro-b60-gpus",
    "Intel Arc Pro B60 retail pricing": "https://videocardz.com/newz/intel-arc-pro-b60-24gb-professional-gpu-listed-at-599-in-stock-and-shipping",
    "Intel Arc Pro B70 launch pricing": "https://www.phoronix.com/news/Intel-Arc-Pro-B70-Announced",
    "Apple official Mac pricing": "https://www.apple.com/shop/buy-mac",
    "Electricity price assumption": "https://ec.europa.eu/eurostat/en/web/products-eurostat-news/w/ddn-20260508-2",
    "PUE assumption context": "https://datacenter.uptimeinstitute.com/rs/711-RIA-145/images/2025.Annual.Survey.Report.pdf?version=0",
    "Useful-life assumption context": "https://siliconangle.com/2025/11/22/resetting-gpu-depreciation-ai-factories-bend-dont-break-useful-life-assumptions/",
}


def _researched_gpu_tco_per_hour(gpu_key: str) -> float:
    price = GPU_TCO_PRICE_USD[gpu_key]
    if price <= 0:
        return 0.0  # An unknown acquisition quote is not an energy-only TCO.
    allocated_capex = (
        price if gpu_key in GPU_TCO_COMPLETE_SYSTEMS else price * GPU_TCO_BOARD_INFRA_UPLIFT
    )
    amortized = allocated_capex / GPU_TCO_USEFUL_LIFE_HOURS * GPU_TCO_FACILITY_OPS_UPLIFT
    power_watts = GPU_TCO_POWER_WATTS_OVERRIDE.get(gpu_key, GPUS[gpu_key].tdp_watts)
    energy = (
        power_watts
        / 1000.0
        * GPU_TCO_AVG_POWER_UTILIZATION
        * GPU_TCO_PUE
        * GPU_TCO_ELECTRICITY_USD_PER_KWH
    )
    return round(amortized + energy, 2)


# Complete tinybox configurations retain physical GPUs and system purchase units.
# Do not collapse their VRAM/bandwidth into one fictional accelerator.
for _key, _config in TINYBOX_GPU_CONFIGS.items():
    _base = GPUS[_config.base_gpu]
    _power_ratio = min(1.0, _config.board_watts / _base.tdp_watts)
    _pcie_bidir = (64e9 if _config.platform == "G4" else 128e9) * 0.5
    GPUS[_key] = replace(
        _base,
        key=_key,
        name=f"{_base.name} · {_config.name}",
        node_size=_config.count,
        min_count=_config.count,
        count_multiple=_config.count,
        bf16=_base.bf16 * _power_ratio,
        fp8=_base.fp8 * _power_ratio,
        tdp_watts=float(_config.board_watts),
        scale_up_p2p_bw_bidir=_pcie_bidir / (2 if _config.count == 14 else 1),
        inter_node_bw=(0.125e9 if _config.platform == "G4" else 1.25e9) / _config.count,
        system_memory_gb=float(_config.memory),
        price_note=_config.details,
    )
    GPU_TCO_PRICE_USD[_key] = _config.price / _config.count
    GPU_TCO_POWER_WATTS_OVERRIDE[_key] = int(_config.power) / _config.count
GPU_TCO_COMPLETE_SYSTEMS = GPU_TCO_COMPLETE_SYSTEMS | TINYBOX_GPU_CONFIGS.keys()

GPU_TCO_DEFAULTS: dict[str, float] = {_key: _researched_gpu_tco_per_hour(_key) for _key in GPUS}
for _key, _tco in GPU_TCO_DEFAULTS.items():
    GPUS[_key].default_tco_per_gpu_hour = _tco


# Announced/preview catalog entries must keep their uncertainty reviewable.
# Kimi K3 is now an open-weight release with a pinned config and technical report.
PREVIEW_ASSUMPTIONS_CAPTURED_AT = "2026-09-21"
PREVIEW_ASSUMPTIONS: dict[str, dict[str, object]] = {
    "gpu:RUBIN_NVL72": {
        "status": "available now via OCI and AWS; owned-rack quote pending",
        "captured_at": "2026-12-09",
        "source": "https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/",
        "availability_source": "https://aws.amazon.com/about-aws/whats-new/2026/12/amazon-ec2-p7-verarubin-rubin-available/",
        "rental_source": "https://aws.amazon.com/ec2/capacityblocks/pricing/",
        "assumptions": (
            "NVIDIA publishes 288 GB HBM4, 19.2 TB/s memory bandwidth, 4 PF dense BF16, 17.5 PF FP8, and 3 TB/s bidirectional NVLink per GPU; performance remains a roofline, not a benchmark",
            "NVIDIA labels 50 PF NVFP4 inference as sparse and 35 PF NVFP4 training as dense",
            "rack-only pool sizes are constrained to multiples of 72",
            "AWS Dec 1 GA: 72-GPU Virginia Capacity Block $2,082.96/rack-hour; the separate 8-GPU Oregon P7-Rubin has 2,016 GB HBM4 and costs $206.67/instance-hour; neither figure is an acquisition price",
            "board power is omitted until NVIDIA publishes a per-GPU figure",
        ),
    },
    "gpu:MI455X": {
        "status": "launched 2026-07-23; AMD reported volume shipments in 2H 2026",
        "captured_at": "2026-11-25",
        "availability_source": AMD_MI400_AVAILABILITY,
        "source": "https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html",
        "assumptions": (
            "AMD publishes 432 GB HBM4, 23.3 TB/s, 5.0 PF dense BF16, 20.1 PF FP8, 40.3 PF MXFP4, and 3.6 TB/s bidirectional scale-up per GPU",
            "MI455X is the named accelerator in AMD's 72-GPU Helios reference design",
            "1.5 kW remains a planner power proxy because AMD does not publish accelerator TBP",
        ),
    },
    "gpu:HELIOS_MI455X": {
        "status": "AMD reference design; early Helios racks online in 2H 2026",
        "captured_at": "2026-11-25",
        "availability_source": AMD_MI400_AVAILABILITY,
        "source": "https://www.amd.com/en/products/rackscale-solutions/helios.html",
        "assumptions": (
            "the selectable system represents the complete 72-GPU Helios rack with Venice CPUs and Vulcano networking",
            "AMD publishes 432 GB HBM4, 23.3 TB/s, 5.0 PF dense BF16, 20.1 PF FP8, 40.3 PF MXFP4, and 3.6 TB/s bidirectional scale-up per GPU",
            "AMD publishes 31 TB HBM4, 2.9 EF FP4, 1.4 EF FP8, 260 TB/s scale-up, and 43 TB/s scale-out at rack level; 1.5 kW/GPU remains a planner proxy",
        ),
    },
    "gpu:HELIOS_MI450X": {
        "status": "announced 2026-11-12; 72-GPU Helios rack reference, quote required",
        "captured_at": "2026-11-25",
        "source": MI450X_SPEC,
        "assumptions": (
            "Per GPU: 288 GB HBM4, 23.3 TB/s memory bandwidth, 5 PF dense BF16, 20.1 PF FP8, and 40.3 PF MXFP4",
            "3.6 TB/s bidirectional scale-up and 600 GB/s bidirectional scale-out per accelerator",
            "Rack power and configuration-specific acquisition cost are unverified",
        ),
    },
    "gpu:TT_GALAXY_BLACKHOLE": {
        "captured_at": "2026-11-11",
        "status": "commercial 32-ASIC, 6U air-cooled server",
        "source": "https://tenstorrent.com/hardware/galaxy",
        "assumptions": (
            "BLOCKFP8 peak is used for the planner FP8 path; it is not an IEEE FP8 equivalence claim",
            "BF16 uses a conservative half-rate proxy because Tenstorrent does not publish a BF16 peak",
            "per-ASIC fabric is derived from the published ten 400GbE links per ASIC",
        ),
    },
    "gpu:MI400": {
        "status": "legacy compatibility key for the MI455X Helios profile",
        "source": "https://www.amd.com/en/products/rackscale-solutions/helios.html",
        "assumptions": (
            "existing saved plans using MI400 retain the MI455X hardware assumptions",
            "AMD publishes 432 GB HBM4, 23.3 TB/s, 5.0 PF dense BF16, 20.1 PF FP8, 40.3 PF MXFP4, and 3.6 TB/s bidirectional scale-up per GPU",
            "1.5 kW remains a planner power proxy rather than a published MI455X TBP",
        ),
    },
    "gpu:CrescentIsland": {
        "status": "Intel D-series / D270; customer sampling underway, purchasable configuration unverified",
        "captured_at": "2026-12-09",
        "source": "https://www.intc.com/news-events/press-releases/detail/1783/intel-accelerates-open-infrastructure-for-the-agentic-ai-era",
        "availability_source": "https://www.intel.com/content/www/us/en/newsroom/news/data-center/why-intel-gpu-d270-belongs-in-the-hpc-conversation.html",
        "assumptions": (
            "Intel's November 16 report distinguishes its 160 GB LPDDR5X card from partner configurations up to 480 GB; the 160 GiB pre-production benchmark used PCIe Gen5 x16 and a 350 W cap",
            "October 12 release publishes 1.5 TB/s and 1.3 PF FP8; dense/sparse semantics are unresolved, so compute rooflines remain conservative proxies",
            "scale-up topology and acquisition price remain proxies; up to 480 GB is configuration-dependent",
        ),
    },
    "gpu:MAC_STUDIO_M5_MAX": {
        "status": "announced; availability begins 2026-09-22",
        "source": "https://www.apple.com/newsroom/2026/08/apple-introduces-new-mac-studio-with-m5-max-and-m5-ultra/",
        "assumptions": (
            "128 GB, 614 GB/s, and 40 GPU cores are public",
            "dense BF16 throughput and 461 GB/s sustained planner bandwidth are explicit proxies",
            "the $2,499 starting price is not a price for the max-memory configuration",
        ),
    },
    "gpu:MAC_STUDIO_M5_ULTRA": {
        "status": "shipping; 512 GB configuration requires 36-core CPU / 80-core GPU SKU, exact BTO quote unverified",
        "captured_at": "2026-12-06",
        "source": "https://www.apple.com/mac-studio/specs/",
        "assumptions": (
            "512 GB, 1.2 TB/s, and 80 GPU cores are public",
            "dense BF16 throughput and 900 GB/s sustained planner bandwidth are explicit proxies",
            "the 512 GB option requires the 36-core CPU / 80-core GPU SKU starting at $6,799 ($5,499 is the 30-core/64-core SKU ineligible for 512 GB); exact 512 GB BTO quote is not retrievable from static Apple Store HTML",
        ),
    },
    "model:inkling-small-preview": {
        "status": "released; legacy preview key retained for saved-scenario compatibility",
        "source": "https://huggingface.co/thinkingmachines/Inkling-Small/blob/main/config.json",
        "assumptions": (
            "the visible model uses the released 42-layer, 35-local/7-global configuration",
            "the internal inkling-small-preview key remains stable for imported scenarios",
        ),
    },
    "model:hy4-preview": {
        "status": "preview open checkpoint; architecture and serving contract may change",
        "source": "https://huggingface.co/tencent/Hy4-preview",
        "assumptions": (
            "770B total and 49B active parameters exclude the bundled one-layer MTP module",
            "the official FP8 checkpoint is modeled at the published backbone size until exact tensor headers are pinned",
            "iHC four-stream activation traffic and MTP speedup remain unmodeled pending runtime measurements",
        ),
    },
    "cloud:deepseek-v4-pro": {
        "status": "preview API entry; lifecycle and final API identity may change",
        "source": "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731",
        "assumptions": (
            "the final Flash card still identifies V4 Pro as Preview",
            "catalog pricing is retained until DeepSeek publishes a dated hosted-API mapping",
        ),
    },
    "cloud:gemini-pro": {
        "status": "Gemini 3.1 Pro preview; production lifecycle may change with short notice",
        "source": "https://ai.google.dev/gemini-api/docs/models",
        "assumptions": (
            "planner uses standard pricing for prompts at or below 200k tokens",
            "requests above 200k use the explicit long-context input, cached-input, and output rates",
        ),
    },
}
for _preview in PREVIEW_ASSUMPTIONS.values():
    _preview.setdefault("captured_at", PREVIEW_ASSUMPTIONS_CAPTURED_AT)


MAX_GPU_POOLS = 64
MAX_GPUS_PER_POOL = 100_000


def normalize_gpu_count(gpu_type: str, count: int, allow_zero: bool = False) -> int:
    """Snap pool sizes to purchase units, rejecting counts beyond the shared limit."""
    try:
        normalized = int(count)
    except (TypeError, ValueError, OverflowError):
        normalized = 0
    if normalized > MAX_GPUS_PER_POOL:
        raise ValueError(f"A GPU pool may contain at most {MAX_GPUS_PER_POOL} GPUs.")
    if allow_zero and normalized <= 0:
        return 0

    gpu = GPUS.get(gpu_type)
    if gpu is None:
        return max(normalized, 0)

    normalized = max(normalized, max(int(gpu.min_count), 1))
    multiple = max(int(gpu.count_multiple), 1)
    if multiple > 1:
        normalized = math.ceil(normalized / multiple) * multiple
    if normalized > MAX_GPUS_PER_POOL:
        raise ValueError(f"Rounded pool size exceeds {MAX_GPUS_PER_POOL} GPUs.")
    return normalized


GPU_CARDS: list[GPUCard] = [
    # ── NVIDIA: flagship Blackwell → Hopper → Ampere datacenter → Ada → professional → desktop ──
    GPUCard(
        "Vera Rubin NVL72",
        "NVIDIA",
        "Rubin",
        "72-GPU rack: 288 GB HBM4/GPU",
        "Rack-scale inference and training; generally available via OCI and AWS",
        (GPUPlannerOption("72-GPU rack reference", "RUBIN_NVL72"),),
        "AWS Capacity Blocks are rental rates. The owned-rack price remains an estimate. NVIDIA labels the 50 PF NVFP4 inference headline as sparse. Pool sizes snap to multiples of 72.",
    ),
    GPUCard(
        "DGX Rubin NVL8",
        "NVIDIA",
        "Rubin",
        "8-GPU system: 2 TB HBM4 total · 250 GB / GPU",
        "Turnkey 2RU liquid-cooled 8-GPU enterprise system with dual Xeon 6776P and 8× 800 Gb/s ConnectX-9",
        (GPUPlannerOption("Add 8-GPU System", "DGX_RUBIN_NVL8"),),
        "Complete 8-GPU system: 2 TB HBM4 (250 GB/GPU), 130 TB/s (16.25 TB/s/GPU), 270 PF dense NVFP4, 130 PF dense FP8, 32 PF dense BF16 (datasheet), 24 TB/s NVLink 6, and ~24 kW whole-system power (3 kW/GPU proxy). The 400 PF NVFP4 inference figure is sparse and excluded from dense rooflines. Pool sizes snap to multiples of 8.",
    ),
    GPUCard(
        "GB300 NVL72",
        "NVIDIA",
        "Blackwell Ultra",
        "72-GPU rack: 288 GB HBM3e/GPU",
        "Rack-scale AI reasoning, training, and high-density inference",
        (GPUPlannerOption("Add 72-GPU Rack", "GB300"),),
        "Rack-only profile: models one Blackwell Ultra GPU inside the 72-GPU GB300 NVL72 domain. Pool sizes snap to multiples of 72; CPU LPDDR5X memory is not counted as GPU memory.",
    ),
    GPUCard(
        "DGX Station GB300",
        "NVIDIA",
        "Blackwell Ultra",
        "252 GB HBM3e + 496 GB LPDDR5X",
        "Deskside AI development, local fine-tuning, and large-model inference",
        (GPUPlannerOption("Add Station", "DGX_STATION_GB300"),),
        "System-only GB300 desktop superchip profile. GPU weights and KV use 252 GB HBM. Host tables use separate CPU memory.",
    ),
    GPUCard(
        "GB200 NVL72",
        "NVIDIA",
        "Blackwell",
        "72-GPU rack: 186 GB HBM3e/GPU",
        "AI supercomputing, large-model training",
        (GPUPlannerOption("Add 72-GPU Rack", "GB200"),),
        "Rack-only profile: models one Blackwell GPU inside the 72-GPU GB200 NVL72 domain. Pool sizes snap to multiples of 72.",
    ),
    GPUCard(
        "B300 / Blackwell Ultra",
        "NVIDIA",
        "Blackwell Ultra",
        "8-GPU system: 288 GB HBM3e/GPU",
        "HGX/DGX Blackwell Ultra systems and GB300 rack components",
        (GPUPlannerOption("Add 8-GPU System", "B300"),),
        "System-only profile for HGX/DGX B300 class servers. Pool sizes snap to multiples of 8; use GB300 NVL72 for the rack-scale Grace Blackwell Ultra domain.",
    ),
    GPUCard(
        "B200",
        "NVIDIA",
        "Blackwell",
        "8-GPU system: 180 GB HBM3e/GPU",
        "AI training/inference, scaling beyond Hopper",
        (GPUPlannerOption("Add 8-GPU System", "B200"),),
        "System-only profile for HGX/DGX B200 class servers. Pool sizes snap to multiples of 8.",
    ),
    GPUCard(
        "H200 SXM",
        "NVIDIA",
        "Hopper",
        "141 GB HBM3e",
        "Large-scale LLM inference, HPC, memory-bound workloads",
        (GPUPlannerOption("Add", "H200"),),
        "Planner uses the calibrated H200 141 GB SXM profile.",
    ),
    GPUCard(
        "H100 SXM",
        "NVIDIA",
        "Hopper",
        "80 GB HBM3",
        "AI training & inference, general-purpose accelerator",
        (GPUPlannerOption("Add", "H100"),),
        "Planner uses the calibrated H100 80 GB SXM profile.",
    ),
    GPUCard(
        "A100 80GB SXM",
        "NVIDIA",
        "Ampere",
        "80 GB HBM2e",
        "Training, inference, ML workloads (still widely available)",
        (GPUPlannerOption("Add", "A100"),),
        "Calibrated A100 80 GB SXM planner profile.",
    ),
    GPUCard(
        "A100 40GB PCIe",
        "NVIDIA",
        "Ampere",
        "40 GB HBM2e",
        "Lower-cost Ampere option, PCIe slot-in",
        (GPUPlannerOption("Add", "A100_40"),),
        "Calibrated A100 40 GB PCIe planner profile.",
    ),
    GPUCard(
        "V100 32GB SXM2",
        "NVIDIA",
        "Volta",
        "32 GB HBM2",
        "Legacy NVLink-connected training and budget inference nodes",
        (GPUPlannerOption("Add", "V100"),),
        "Uses NVIDIA's 32GB SXM2 tensor and NVLink profile; FP8 planner path falls back to FP16 tensor throughput.",
    ),
    GPUCard(
        "A40",
        "NVIDIA",
        "Ampere",
        "48 GB GDDR6 ECC",
        "Data center visual compute, vGPU, and large-memory inference",
        (GPUPlannerOption("Add", "A40"),),
        "Uses NVIDIA's dense BF16/FP16 tensor peak with the 48GB GDDR6 and 2-way NVLink profile.",
    ),
    GPUCard(
        "A30",
        "NVIDIA",
        "Ampere",
        "24 GB HBM2",
        "Mainstream data center training/inference with MIG and NVLink",
        (GPUPlannerOption("Add", "A30"),),
        "Uses NVIDIA's dense BF16/FP16 tensor peak; FP8 planner path falls back to Ampere tensor throughput.",
    ),
    GPUCard(
        "A10",
        "NVIDIA",
        "Ampere",
        "24 GB GDDR6",
        "Mainstream enterprise inference, vGPU, graphics, and video workloads",
        (GPUPlannerOption("Add", "A10"),),
        "Uses NVIDIA's dense BF16/FP16 tensor peak with the 24GB GDDR6 and PCIe Gen4 profile.",
    ),
    GPUCard(
        "L40S",
        "NVIDIA",
        "Ada Lovelace",
        "48 GB GDDR6",
        "Mixed AI/graphics, rendering, video, digital twins",
        (GPUPlannerOption("Add", "L40S"),),
        "Uses the public NVIDIA L40S dense tensor and memory specs.",
    ),
    GPUCard(
        "L4",
        "NVIDIA",
        "Ada Lovelace",
        "24 GB GDDR6",
        "Video transcoding, light inference, virtual desktops",
        (GPUPlannerOption("Add", "L4"),),
        "Uses the public NVIDIA L4 dense tensor and memory specs.",
    ),
    GPUCard(
        "T4",
        "NVIDIA",
        "Turing",
        "16 GB GDDR6",
        "Low-power legacy cloud inference and video workloads",
        (GPUPlannerOption("Add", "T4"),),
        "Uses NVIDIA's FP16 tensor peak as the planner proxy; BF16/FP8 are not native on Turing.",
    ),
    GPUCard(
        "RTX PRO 6000 Blackwell Server Edition",
        "NVIDIA",
        "Blackwell",
        "96 GB GDDR7",
        "Graphics-intensive AI, virtual workstations (GCP)",
        (GPUPlannerOption("Add", "RTXPRO6000_BSE"),),
        "Planner uses the NVIDIA Server Edition memory and tensor figures; modeled as an 8-GPU PCIe server topology.",
    ),
    GPUCard(
        "RTX PRO 6000 Blackwell Workstation Edition",
        "NVIDIA",
        "Blackwell",
        "96 GB GDDR7 ECC",
        "High-end local AI, rendering, and workstation model serving",
        (GPUPlannerOption("Add", "RTXPRO6000_BW_WS"),),
        "Uses the workstation 96GB/1.792TB/s profile with Blackwell FP4 tensor support; modeled as a 4-GPU PCIe workstation topology.",
    ),
    GPUCard(
        "RTX PRO 5000 Blackwell 72GB",
        "NVIDIA",
        "Blackwell",
        "72 GB GDDR7 ECC",
        "Large local inference and agentic AI workstations below RTX PRO 6000",
        (GPUPlannerOption("Add", "RTXPRO5000_BW_72"),),
        "Uses the 72GB RTX PRO 5000 memory profile and published Blackwell AI throughput ratio.",
    ),
    GPUCard(
        "RTX 6000 Ada Generation",
        "NVIDIA",
        "Ada Lovelace",
        "48 GB GDDR6 ECC",
        "Professional workstation AI, rendering, simulation, and visualization",
        (GPUPlannerOption("Add", "RTX6000_ADA"),),
        "Uses the dense half of NVIDIA's effective sparse FP8 tensor figure and the public 960GB/s memory spec.",
    ),
    GPUCard(
        "GeForce RTX 5090",
        "NVIDIA",
        "Blackwell",
        "32 GB GDDR7",
        "Prosumer/local AI inference, experimentation, and high-end desktop workloads",
        (GPUPlannerOption("Add", "RTX5090"),),
        "Uses the 32GB/1.792TB/s Founders Edition memory profile and Blackwell FP4 AI throughput ratio; modeled as a single-GPU desktop card.",
    ),
    GPUCard(
        "GeForce RTX 4090",
        "NVIDIA",
        "Ada Lovelace",
        "24 GB GDDR6X",
        "Common local inference/development baseline",
        (GPUPlannerOption("Add", "RTX4090"),),
        "Uses the 24GB/1.008TB/s Founders Edition memory profile and dense Ada tensor proxy.",
    ),
    GPUCard(
        "GeForce RTX 3090",
        "NVIDIA",
        "Ampere",
        "24 GB GDDR6X",
        "Common local inference/development baseline with broad used-market availability",
        (GPUPlannerOption("Add", "RTX3090"),),
        "Uses the 24GB/936GB/s Founders Edition memory profile; FP8 planner path falls back to the Ampere FP16 tensor proxy.",
    ),
    GPUCard(
        "RTX A6000",
        "NVIDIA",
        "Ampere",
        "48 GB GDDR6 ECC",
        "Workstation inference and development, with 2-way NVLink",
        (GPUPlannerOption("Add", "A6000"),),
        "Planner uses the dense half of NVIDIA's sparse tensor figure and the 2-way NVLink bandwidth.",
    ),
    GPUCard(
        "RTX A4000",
        "NVIDIA",
        "Ampere",
        "16 GB GDDR6",
        "Entry workstation GPU for lightweight inference and development",
        (GPUPlannerOption("Add", "A4000"),),
    ),
    GPUCard(
        "RTX A2000 Laptop GPU",
        "NVIDIA",
        "Ampere",
        "up to 8 GB GDDR6",
        "Mobile workstation GPU for lightweight local inference and development",
        (GPUPlannerOption("Add", "A2000_MOBILE"),),
        "Planner uses the top-bin 8GB/192GB/s/95W mobile profile and dense half of the published tensor peak; OEM configs also include 4GB and lower-TGP variants.",
    ),
    GPUCard(
        "DGX Spark",
        "NVIDIA",
        "Grace Blackwell",
        "128 GB LPDDR5x unified memory",
        "Desktop AI supercomputer for local prototyping, inference, and fine-tuning",
        (GPUPlannerOption("Add", "DGX_SPARK"),),
        "Planner uses the GB10 128GB/273GB/s profile. Dense BF16/FP8 rooflines are derived from NVIDIA's published sparse FP4 figure.",
    ),
    GPUCard(
        "ASUS ProArt GR1X",
        "NVIDIA",
        "RTX Spark N1X desktop",
        "64 GB LPDDR5X shared · 300 GB/s",
        "US retail Windows 11 Arm mini PC, 1 TB SSD",
        (GPUPlannerOption("Add", "RTX_SPARK_ASUS_GR1X_64"),),
        "Shared CPU/GPU memory. Peak bandwidth and 140 W TDP from ASUS. Dense compute uses the GB10 roofline proxy.",
    ),
    GPUCard(
        "MSI EdgeMesa N AI+",
        "NVIDIA",
        "RTX Spark N1X desktop",
        "128 GB LPDDR5X shared · 273 GB/s",
        "US retail Windows 11 Arm mini PC, X-005US, 4 TB SSD",
        (GPUPlannerOption("Add", "RTX_SPARK_MSI_EDGEMESA_128"),),
        "Shared CPU/GPU memory. Listed peak bandwidth and 240 W power adapter. Dense compute uses the GB10 roofline proxy.",
    ),
    # ── AMD: newest generation first ────────────────────────────────────────
    GPUCard(
        "AMD Helios (72× MI455X + Venice)",
        "AMD",
        "CDNA 5 rackscale reference design (preliminary)",
        "31 TB HBM4 total · 432 GB / GPU",
        "72-GPU ORW rack with EPYC Venice, UALink and Pensando Vulcano networking; AMD has reported early customer deployments",
        (GPUPlannerOption("Add Preview", "HELIOS_MI455X"),),
        "System-only profile: 2.9 EF FP4, 1.4 EF FP8, 260 TB/s scale-up, and 43 TB/s scale-out. The count is constrained to one or more 72-GPU racks.",
    ),
    GPUCard(
        "Instinct MI455X",
        "AMD",
        "CDNA 5",
        "432 GB HBM4, 23.3 TB/s",
        "AMD has reported volume shipments for Helios deployments",
        (GPUPlannerOption("Add", "MI455X"),),
        "AMD publishes dense BF16, FP8, MXFP4, memory, bandwidth, and scale-up specifications. Power remains a planner proxy; the MI400 key is retained only for saved-plan compatibility.",
    ),
    GPUCard(
        "AMD Helios (72× MI450X)",
        "AMD",
        "CDNA 5 rackscale reference design",
        "20.736 TB HBM4 total · 288 GB / GPU",
        "Quote-only 72-GPU Helios configuration",
        (GPUPlannerOption("Add rack reference", "HELIOS_MI450X"),),
        "Announced November 12, 2026. Count is constrained to whole racks. Power and acquisition quote remain unverified.",
    ),
    GPUCard(
        "MI355X",
        "AMD",
        "CDNA 4",
        "288 GB HBM3e, 8 TB/s",
        "Higher FP8/FP4 throughput variant of MI350X",
        (GPUPlannerOption("Add", "MI355X"),),
        "Calibrated MI355X planner profile.",
    ),
    GPUCard(
        "MI350X",
        "AMD",
        "CDNA 4",
        "288 GB HBM3e, 8 TB/s",
        "Generative AI & HPC, FP4/FP6 support (June 2025)",
        (GPUPlannerOption("Add", "MI350X"),),
        "Calibrated MI350X planner profile.",
    ),
    GPUCard(
        "MI325X",
        "AMD",
        "CDNA 3",
        "256 GB HBM3e, 6 TB/s",
        "Extra capacity for LLM serving",
        (GPUPlannerOption("Add", "MI325X"),),
    ),
    GPUCard(
        "MI300X",
        "AMD",
        "CDNA 3",
        "192 GB HBM3, 5.3 TB/s",
        "H100 competitor, large model serving",
        (GPUPlannerOption("Add", "MI300X"),),
    ),
    GPUCard(
        "MI250X",
        "AMD",
        "CDNA 2",
        "128 GB HBM2e / module (2 × 64 GB GCDs)",
        "General-purpose HPC and AI inference",
        (GPUPlannerOption("Add", "MI250X"),),
        "Planner models the full MI250X accelerator at 128GB; the 64GB figure commonly refers to one GCD.",
    ),
    GPUCard(
        "Radeon AI PRO R9700",
        "AMD",
        "RDNA 4",
        "32 GB GDDR6",
        "Affordable local AI workstation and multi-GPU inference builds",
        (GPUPlannerOption("Add", "RadeonAIProR9700"),),
        "Uses AMD's public 32GB/640GB/s profile and dense 191 TFLOPS FP16 / 383 TFLOPS FP8 matrix peaks as planner proxies; no dedicated scale-up fabric is modeled.",
    ),
    GPUCard(
        "Radeon RX 9070 XT",
        "AMD",
        "RDNA 4",
        "16 GB GDDR6",
        "Current-generation consumer desktop inference and AI experimentation",
        (GPUPlannerOption("Add", "RadeonRX9070XT"),),
        "Single-GPU desktop profile using AMD's 16GB/640GB/s reference specification and dense 195 TFLOPS FP16 / 389 TFLOPS FP8 matrix peaks; no dedicated scale-up fabric is modeled.",
    ),
    GPUCard(
        "Radeon PRO W7900",
        "AMD",
        "RDNA 3",
        "48 GB GDDR6",
        "Large-memory workstation graphics, visualization, and local inference",
        (GPUPlannerOption("Add", "RadeonProW7900"),),
        "Uses AMD's public 48GB profile and FP16 matrix throughput as the planner proxy.",
    ),
    GPUCard(
        "Radeon RX 7900 XTX",
        "AMD",
        "RDNA 3",
        "24 GB GDDR6",
        "High-end consumer desktop inference and local model development",
        (GPUPlannerOption("Add", "RadeonRX7900XTX"),),
        "Single-GPU desktop profile using AMD's 24GB/960GB/s reference specification. The FP8 planner path falls back to the 123 TFLOPS dense FP16 matrix peak because RDNA 3 has no native FP8 path.",
    ),
    GPUCard(
        "Radeon RX 7900 XT",
        "AMD",
        "RDNA 3",
        "20 GB GDDR6",
        "Consumer desktop inference and local model development",
        (GPUPlannerOption("Add", "RadeonRX7900XT"),),
        "Single-GPU desktop profile using AMD's 20GB/800GB/s reference specification. The FP8 planner path falls back to the 103 TFLOPS dense FP16 matrix peak because RDNA 3 has no native FP8 path.",
    ),
    GPUCard(
        "MI440X",
        "AMD",
        "MI400 series (announced)",
        "8-GPU enterprise system; memory specification pending",
        "Enterprise AI training, fine-tuning, and inference",
        (),
        "Reference-only: AMD has announced the compact 8-GPU system but has not published planner-grade memory, bandwidth, precision-throughput, or power specifications.",
    ),
    # ── Specialist inference accelerators ──────────────────────────────────
    GPUCard(
        "Tenstorrent QuietBox 2",
        "Tenstorrent",
        "Blackhole Tensix",
        "4 ASICs · 128 GB GDDR6 · 2,048 GB/s",
        "Liquid-cooled workstation with two p300c cards",
        (GPUPlannerOption("Add", "TT_QUIETBOX_2"),),
        "Quantity rounds up to four-chip systems. Each chip has 32 GB and 512 GB/s. "
        "Models one 800 Gb/s peer path per chip per direction and uses p150 compute estimates.",
    ),
    GPUCard(
        "Tenstorrent Galaxy Blackhole",
        "Tenstorrent",
        "Blackhole Tensix",
        "32 ASICs · 1 TB GDDR6 · 16 TB/s",
        "6U air-cooled server for scalable LLM inference and training",
        (GPUPlannerOption("Add", "TT_GALAXY_BLACKHOLE"),),
        "32-ASIC system profile constrained to full Galaxy servers. Uses published 23 PFLOPS BLOCKFP8 system throughput; BF16 is a conservative proxy.",
    ),
    GPUCard(
        "Tenstorrent Blackhole p150",
        "Tenstorrent",
        "Blackhole Tensix",
        "32 GB GDDR6 · 512 GB/s",
        "Single- or multi-card workstation/server inference",
        (GPUPlannerOption("Add", "TT_BLACKHOLE_P150"),),
        "300W card with four 800Gbps passive QSFP-DD ports for direct Blackhole connections. Published peak is BLOCKFP8; BF16 is a conservative proxy.",
    ),
    GPUCard(
        "Tenstorrent Blackhole p100a",
        "Tenstorrent",
        "Blackhole Tensix",
        "28 GB GDDR6 · 448 GB/s",
        "Single-card workstation evaluation and local inference",
        (GPUPlannerOption("Add", "TT_BLACKHOLE_P100A"),),
        "300W actively cooled PCIe Gen5 card. It lacks the p150's direct QSFP-DD fabric.",
    ),
    GPUCard(
        "FuriosaAI RNGD",
        "FuriosaAI",
        "Tensor Contraction Processor",
        "48 GB HBM3 · 1.5 TB/s",
        "Efficient LLM and multimodal inference; commercially deployed PCIe accelerator",
        (GPUPlannerOption("Add", "FURIOSA_RNGD"),),
        "PCIe Gen5 x16, passive dual-slot 180W card. No native FP4 peak is claimed; all listed tensor rooflines are vendor-published.",
    ),
    GPUCard(
        "VSORA Jotunn 8",
        "VSORA",
        "Data-center inference accelerator (announced)",
        "Memory and throughput specifications pending",
        "LLM inference accelerator",
        (),
        "Reference-only: VSORA identifies Jotunn 8 as a data-center inference chip but does not publish the memory, bandwidth, precision, power, or host-interface figures required by this planner.",
    ),
    # ── Intel ────────────────────────────────────────────────────────────────
    GPUCard(
        "Gaudi 3",
        "Intel",
        "Gaudi",
        "128 GB HBM2e / accelerator",
        "Scalable enterprise/cloud inference, up to 64 accelerators per rack",
        (GPUPlannerOption("Add", "Gaudi3"),),
        "Uses Intel's public 128GB/3.7TB/s Gaudi 3 card specs with a provisional BF16/FP8 roofline.",
    ),
    GPUCard(
        "Gaudi 2",
        "Intel",
        "Gaudi",
        "96 GB HBM2e",
        "Prior-generation AI training/inference accelerator with Ethernet scale-out",
        (GPUPlannerOption("Add", "Gaudi2"),),
        "Uses Intel's 96GB/2.45TB/s Gaudi 2 profile and published BF16/FP8 matrix throughput.",
    ),
    GPUCard(
        "GPU Crescent Island",
        "Intel",
        "Xe3P",
        "up to 480 GB LPDDR5X · 350 W",
        "Inference and tokens-as-a-service; 32 Xe cores / 256 XMX engines",
        (GPUPlannerOption("Add Preview", "CrescentIsland"),),
        "Intel now publishes capacity, power, and engine counts. The 1TB/s bandwidth, BF16/FP8 rooflines, scale-up topology, and price remain explicit planner proxies.",
    ),
    GPUCard(
        "Arc Pro B70",
        "Intel",
        "Xe2",
        "32 GB GDDR6",
        "High-memory local AI workstation GPU",
        (GPUPlannerOption("Add", "ArcProB70"),),
        "Uses public Intel 32GB/608GB/s specs; BF16/FP8 planner rooflines are inferred from Intel's published INT8 XMX throughput.",
    ),
    GPUCard(
        "Arc Pro B60",
        "Intel",
        "Xe2",
        "24 GB",
        "Edge-cloud/multi-GPU server, up to 8× for 150B param models",
        (GPUPlannerOption("Add", "ArcProB60"),),
        "Uses public Intel memory specs; BF16/FP8 planner rooflines are inferred from Intel's published INT8 XMX throughput.",
    ),
    GPUCard(
        "Arc Pro B50",
        "Intel",
        "Xe2",
        "16 GB",
        "Lighter edge inference option",
        (GPUPlannerOption("Add", "ArcProB50"),),
        "Uses public Intel memory specs; BF16/FP8 planner rooflines are inferred from Intel's published INT8 XMX throughput.",
    ),
    # ── Apple: most memory first ─────────────────────────────────────────────
    GPUCard(
        "Mac Studio M5 Ultra",
        "Apple",
        "Apple silicon",
        "up to 512 GB unified memory · 1.2 TB/s",
        "Largest-memory current Apple desktop for local large-model inference",
        (GPUPlannerOption("Add 512GB", "MAC_STUDIO_M5_ULTRA"),),
        "Apple publishes the 80-core GPU, memory, and peak bandwidth. Compute, sustained planner bandwidth, power, and max-memory price remain explicit proxies; 512GB ships late October 2026.",
    ),
    GPUCard(
        "Mac Studio M5 Max",
        "Apple",
        "Apple silicon",
        "up to 128 GB unified memory · 614 GB/s",
        "Single-box local serving and ML workstation",
        (GPUPlannerOption("Add 128GB", "MAC_STUDIO_M5_MAX"),),
        "Apple publishes the 40-core GPU, memory, and peak bandwidth. Compute, sustained planner bandwidth, power, and max-memory price remain explicit proxies; availability begins September 22, 2026.",
    ),
    GPUCard(
        "Mac Studio M3 Ultra",
        "Apple",
        "Apple silicon",
        "up to 512 GB unified memory",
        "Largest-memory Apple desktop for local large-model serving and experimentation",
        (GPUPlannerOption("Add 512GB", "MAC_STUDIO_M3_ULTRA"),),
        "Planner uses the 80-core GPU / 512GB Mac Studio M3 Ultra top bin. Peak bandwidth comes from Apple specs; planner math is conservatively scaled from whatcani.run's benchmarked 60-core M3 Ultra runs.",
    ),
    GPUCard(
        "Mac Studio M4 Max",
        "Apple",
        "Apple silicon",
        "up to 128 GB unified memory",
        "Single-box model serving, creative/ML workstation, local team node",
        (GPUPlannerOption("Add 128GB", "MAC_STUDIO_M4_MAX"),),
        "Planner uses the 40-core GPU / 128GB Mac Studio M4 Max config. Peak bandwidth comes from Apple specs; planner math uses a lower sustained-bandwidth proxy to match observed M4 Pro to M4 Max scaling on whatcani.run.",
    ),
    GPUCard(
        "Mac mini M4 Pro",
        "Apple",
        "Apple silicon",
        "up to 64 GB unified memory",
        "Local inference, eval runners, compact dev/prototyping box",
        (GPUPlannerOption("Add 64GB", "MAC_MINI_M4_PRO"),),
        "Planner uses the top-bin 64GB Mac mini M4 Pro profile. Peak bandwidth comes from Apple specs; compute and sustained-bandwidth math are conservative proxies cross-checked against whatcani.run.",
    ),
    # ── Edge / Embedded ──────────────────────────────────────────────────────
    GPUCard(
        "Jetson AGX Thor Developer Kit",
        "Edge / Embedded",
        "Blackwell",
        "128 GB LPDDR5X",
        "Robotics and edge AI in a 40-130 W power envelope",
        (GPUPlannerOption("Add", "JETSON_AGX_THOR"),),
        "Kept outside the main NVIDIA accelerator list. Dense BF16/FP8 rooflines are derived from NVIDIA's published sparse FP4 figure.",
    ),
]


for _key, _architecture in (
    ("A100_80_PCIE", "Ampere"),
    ("A100_40_SXM", "Ampere"),
    ("H100_PCIE", "Hopper"),
    ("H100_NVL", "Hopper"),
    ("H200_NVL", "Hopper"),
    ("RTX3060_12", "Ampere"),
    ("RTX4060TI_16", "Ada Lovelace"),
    ("RTX5060TI_16", "Blackwell"),
    ("RYZEN_AI_MAX_395_128", "RDNA 3.5 · Radeon 8060S"),
    ("MAC_STUDIO_M5_MAX_64", "Apple silicon"),
    ("MAC_STUDIO_M5_ULTRA_256", "Apple silicon"),
    ("MAC_STUDIO_M4_MAX_64", "Apple silicon"),
    ("MAC_STUDIO_M3_ULTRA_256", "Apple silicon"),
    ("MAC_MINI_M4_PRO_48", "Apple silicon"),
):
    _gpu = GPUS[_key]
    GPU_CARDS.append(
        GPUCard(
            _gpu.name,
            _gpu.vendor_label,
            _architecture,
            f"{_gpu.mem_gb:g} GB",
            "Owned-hardware inference planning",
            (GPUPlannerOption("Select configuration", _key),),
        )
    )

for _key, _config in TINYBOX_GPU_CONFIGS.items():
    _gpu = GPUS[_key]
    GPU_CARDS.append(
        GPUCard(
            _gpu.name,
            "Tinygrad",
            ("CDNA 3" if _config.base_gpu == "MI300X" else "RDNA 4") + " · " + _config.platform,
            f"{_gpu.mem_gb:g} GB/GPU · {_gpu.mem_gb * _config.count:g} GB total",
            "Complete tinybox system",
            (GPUPlannerOption("Add system", _key),),
            _config.details,
        )
    )

# Quote confidence and unified-memory capacity are independent of pool size.
for _gpu in GPUS.values():
    if _gpu.vendor == "apple" or _gpu.key in {
        "DGX_SPARK",
        "JETSON_AGX_THOR",
        "RTX_SPARK_ASUS_GR1X_64",
        "RTX_SPARK_MSI_EDGEMESA_128",
        "RYZEN_AI_MAX_395_128",
    }:
        _gpu.unified_memory = True
        if _gpu.system_memory_gb is None:
            _gpu.system_memory_gb = _gpu.mem_gb
    if GPU_TCO_PRICE_USD[_gpu.key] <= 0:
        _gpu.price_note = (
            "Quote required for this configuration. Cost is excluded until you enter TCO."
        )
