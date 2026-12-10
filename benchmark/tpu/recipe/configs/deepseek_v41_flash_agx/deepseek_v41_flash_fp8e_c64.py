"""DeepSeek-V4.1-Flash + DSpark for AgentX at c64 with FP8 Engram tables in HBM.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_fp8e_c64.py

deepseek_v41_flash_dspark_c64.py with the FP8 Engram variant
(deepseek_v41_flash_fp8_engram.apply_fp8_engram) and mem_fraction_static 0.858 (raised
from 0.83 to restore KV capacity after the FP8 tables; sized from the c64 boot's
allocator numbers).
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c64 import (
    CONFIG as _C64,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8_engram import (
    apply_fp8_engram,
)

CONFIG = apply_fp8_engram(_C64, mem_fraction_static=0.858)
