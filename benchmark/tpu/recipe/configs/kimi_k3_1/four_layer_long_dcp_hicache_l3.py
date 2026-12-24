"""four_layer_long_dcp.py (1M-token contexts, DCP over the host's eight ranks) with the L3 recipe's tiers.

The host tier and file storage of four_layer_hicache_l3.py at the DCP recipe's
sizes: each rank's host tier holds its stripe of every cached 1024-token page and
its own KDA state, and the files keep the stripe under the rank's DCP shard and
the state under its TP rank, so a restarted 1M-context server reads a prefix back.

    SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/path/to/l3 \\
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/four_layer_long_dcp_hicache_l3.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer_hicache_l3 import (
    CONFIG as HICACHE_L3,
)
from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer_long_dcp import (
    CONFIG as LONG_DCP,
)

# What four_layer_kv_offload.py and four_layer_hicache_l3.py add to four_layer.py,
# less their context and pool sizes.
TIER_SERVER_ARGS = (
    "enable_hierarchical_cache",
    "hicache_io_backend",
    "hicache_mem_layout",
    "hicache_ratio",
    "hicache_write_policy",
    "hybrid_cache_checkpoints_level",
    "mamba_track_interval",
    "hicache_storage_backend",
    "hicache_storage_prefetch_policy",
    "enable_metrics",
)

CONFIG = deepcopy(LONG_DCP)
CONFIG["server_args"].update(
    {k: HICACHE_L3["server_args"][k] for k in TIER_SERVER_ARGS}
)
