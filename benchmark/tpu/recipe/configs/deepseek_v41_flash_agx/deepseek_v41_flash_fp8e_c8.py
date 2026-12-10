"""DeepSeek-V4.1-Flash + DSpark for AgentX at c8 (layout 2) with FP8 Engram tables in HBM.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_fp8e_c8.py

deepseek_v41_flash_dspark_c8.py (layout 2, TP8, attention DP 1) with the FP8 Engram
variant (deepseek_v41_flash_fp8_engram.apply_fp8_engram); mem_fraction_static as
shipped (0.83). The layout-2 recipe leaves prefill_max_requests unset, which
DECODER_TAIL_CAP refuses, so this sets 4; at c8 (max_running_requests 8) it can bind.

Layout 2 also needs ENGRAM_HBM_SC_GATHER and ENGRAM_HBM_SPREAD_PAD to keep the FP8
words packed; without them the unpacked words do not fit at compile time.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c8 import (
    CONFIG as _C8,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8_engram import (
    apply_fp8_engram,
)

# Packed FP8 words on layout 2 (see above).
LAYOUT2_FP8_ENV = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD": "1",
}

CONFIG = apply_fp8_engram(_C8, prefill_max_requests=4)
CONFIG["runtime_env"].update(LAYOUT2_FP8_ENV)
