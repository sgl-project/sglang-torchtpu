"""four_layer_hicache_l3.py with decode context parallelism over the host's eight ranks.

four_layer_long_dcp.py's DCP on the L3 recipe: each rank keeps one eighth of every
request's MLA pages and DSA index keys (its 128-token stripe of each 1024-token
page), its host tier holds that stripe and its own KDA state, and the file
storage keys the stripe by the rank's DCP shard and the state by its TP rank.

    SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/path/to/l3 \\
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/four_layer_hicache_l3_dcp.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer_hicache_l3 import (
    CONFIG as HICACHE_L3,
)
from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer_long_dcp import (
    CONFIG as LONG_DCP,
)

DCP_SERVER_ARGS = ("dcp_size", "dcp_comm_backend")
DCP_RUNTIME_ENV = (
    "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT",
    "SGLANG_TPU_DCP_SHARDED_INDEX",
)

CONFIG = deepcopy(HICACHE_L3)
CONFIG["server_args"].update({k: LONG_DCP["server_args"][k] for k in DCP_SERVER_ARGS})
CONFIG["runtime_env"].update({k: LONG_DCP["runtime_env"][k] for k in DCP_RUNTIME_ENV})
