"""AgentX c32: the served recipe (deepseek_v41_flash_v14_c32) with the DSpark draft on its default
precision paths (deepseek_v41_flash_draft_default_common).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_draft_default_c32.py
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_draft_default_common import (
    DP8_DRAFT_DEFAULT_ENV,
    with_default_draft,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_v14_c32 import (
    CONFIG as _BASE,
)

BASE_RECIPE = "deepseek_v41_flash_v14_c32"
CONFIG = with_default_draft(_BASE, DP8_DRAFT_DEFAULT_ENV)
