"""DeepSeek-V4.1-Flash + DSpark for AgentX at c1 (layout 2) with FP8 Engram tables in HBM.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_fp8e_c1.py

deepseek_v41_flash_dspark_c1.py (layout 2, TP8, one request) with the FP8 Engram
variant (deepseek_v41_flash_fp8_engram.apply_fp8_engram) and the layout-2 keys that
keep the FP8 words packed. The c1 recipe leaves prefill_max_requests unset, which
DECODER_TAIL_CAP refuses; this sets 1, which max_running_requests 1 already implies.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c1 import (
    CONFIG as _C1,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8_engram import (
    LAYOUT2_FP8_ENV,
    apply_fp8_engram,
)

CONFIG = apply_fp8_engram(_C1, prefill_max_requests=1)
CONFIG["runtime_env"].update(LAYOUT2_FP8_ENV)
