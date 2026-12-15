"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 32: LAYOUT 2 (TP8 attention / attn_dp 1 / EP4 local MoE).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c32.py

Layout 2 sized for c32 (deepseek_v41_flash_layout2_c32) with the c4 runtime env (LAYOUT2_ENV from
deepseek_v41_flash_dspark_c4) and the layout-2 env above c8 (deepseek_v41_flash_layout2_wide_env: the c4-only keys,
the c4 host cuts and the r11x set, with the rows each one serves). The DP8 c32 recipe is
deepseek_v41_flash_dspark_c32_dp8.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c4 import (
    LAYOUT2_ENV,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_c32 import (
    CONFIG as _LAYOUT2_C32,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_wide_env import (
    V2_LOGIC_ENV,
    WIDE_ENV,
)

CONFIG = deepcopy(_LAYOUT2_C32)
CONFIG["runtime_env"].update(LAYOUT2_ENV)
CONFIG["runtime_env"].update(WIDE_ENV)
CONFIG["runtime_env"].update(V2_LOGIC_ENV)
