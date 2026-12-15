"""DeepSeek-V4.1-Flash + DSpark for AgentX at c32 with FP8 Engram tables in HBM.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_fp8e_c32.py

deepseek_v41_flash_dspark_c32_dp8.py (DP8) with the FP8 Engram variant
(deepseek_v41_flash_fp8_engram.apply_fp8_engram); mem_fraction_static as shipped
(0.83).
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c32_dp8 import (
    CONFIG as _C32,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8_engram import (
    apply_fp8_engram,
)

CONFIG = apply_fp8_engram(_C32)
