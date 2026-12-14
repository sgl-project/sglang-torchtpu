"""DeepSeek-V4.1-Flash + DSpark for AgentX at c352: the c256 recipe with a lower
prefill/decode interleave band (PDI_LIVE_HIGH / LOW 12 / 8).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_v14_c352.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_v14_c256 import (
    CONFIG as _C256,
)

CONFIG = deepcopy(_C256)
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HIGH"] = "12"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_LOW"] = "8"
