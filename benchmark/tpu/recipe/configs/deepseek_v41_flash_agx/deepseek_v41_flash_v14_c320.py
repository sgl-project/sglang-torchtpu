"""DeepSeek-V4.1-Flash + DSpark for AgentX at c320: the c256 recipe with a lower
prefill/decode interleave band (PDI_LIVE_HIGH / LOW 16 / 12).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_v14_c320.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_v14_c256 import (
    CONFIG as _C256,
)

CONFIG = deepcopy(_C256)
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HIGH"] = "16"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_LOW"] = "12"
