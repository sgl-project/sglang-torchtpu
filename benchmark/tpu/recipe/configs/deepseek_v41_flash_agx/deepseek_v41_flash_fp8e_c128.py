"""DeepSeek-V4.1-Flash + DSpark for AgentX at c128 with FP8 Engram tables in HBM.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_fp8e_c128.py

deepseek_v41_flash_dspark_c128.py (which already sets ENGRAM_HBM=all, SC_GATHER,
SPREAD_PAD and prefill_max_requests 4) with the FP8 Engram variant
(deepseek_v41_flash_fp8_engram.apply_fp8_engram) and mem_fraction_static 0.849.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c128 import (
    CONFIG as _C128,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8_engram import (
    apply_fp8_engram,
)

MEM_FRACTION_STATIC = 0.849

CONFIG = apply_fp8_engram(_C128, mem_fraction_static=MEM_FRACTION_STATIC)
