"""DeepSeek-V4.1-Flash + DSpark c256, FP8 Engram mixed placement at mem_fraction_static 0.83, no split.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_fp8_engram_mixed_083_c256.py

The baseline of deepseek_v41_flash_dspark_fp8_engram_split_c256.py: the same
HBM cap and Engram placement, one compiled target forward.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (
    deepseek_v41_flash_dspark_fp8_engram_mixed_c256 as _mixed,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_fp8_engram_split_c256 import (
    build,
)

CONFIG = build(_mixed.CONFIG, split=False)
