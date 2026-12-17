"""AgentX c16: the served recipe (deepseek_v41_flash_agx_v3_c16) with the DSpark draft on its default
precision paths (deepseek_v41_flash_draft_default_common).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_draft_default_c16.py
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_c16 import (
    CONFIG as _BASE,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_c16 import (
    KIT_SETTINGS,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_draft_default_common import (
    LAYOUT2_DRAFT_DEFAULT_ENV,
    with_default_draft,
)

# The served point's kit settings (CPU pin, duration) carry over.
__all__ = ["CONFIG", "KIT_SETTINGS"]
BASE_RECIPE = "deepseek_v41_flash_agx_v3_c16"
CONFIG = with_default_draft(_BASE, LAYOUT2_DRAFT_DEFAULT_ENV)
