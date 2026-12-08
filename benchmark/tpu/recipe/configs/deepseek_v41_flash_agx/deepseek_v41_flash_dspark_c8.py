"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 8: LAYOUT 2 (TP8 attention / attn_dp 1 / EP4 local MoE).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c8.py

Layout 2 sized for 8 live requests (deepseek_v41_flash_layout2_c8) with the c4 runtime env
(LAYOUT2_ENV from deepseek_v41_flash_dspark_c4). The DP8 c8 recipe is
deepseek_v41_flash_dspark_c8_dp8.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c4 import (
    LAYOUT2_ENV,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_c8 import (
    CONFIG as _LAYOUT2_C8,
)

CONFIG = deepcopy(_LAYOUT2_C8)
CONFIG["runtime_env"].update(LAYOUT2_ENV)
