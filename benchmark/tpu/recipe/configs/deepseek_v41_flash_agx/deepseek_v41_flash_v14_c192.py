"""DeepSeek-V4.1-Flash + DSpark for AgentX at c192: the c256 recipe unchanged.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_v14_c192.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_v14_c256 import (
    CONFIG as _C256,
)

CONFIG = deepcopy(_C256)
