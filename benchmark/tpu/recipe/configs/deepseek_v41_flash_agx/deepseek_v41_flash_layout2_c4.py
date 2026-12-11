"""Layout-2 (TP8 / dp 1 / EP4) recipe at concurrency 4 (base of the c4 production recipe).

The layout-2 base plus the decode-protecting prefill interval: prefill_decode_interval 16 with
prefill_decode_interval_min_bs 1. No min_bs 8: at layout 2's <= 4 live requests it would disable the interval.
SGLANG_TPU_DSV41_ATTN_SINK_COLUMN stays unset at TP8. Base of the c4 production recipe deepseek_v41_flash_dspark_c4,
which adds the runtime env.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_base import (
    CONFIG as _LAYOUT2,
)

CONFIG = deepcopy(_LAYOUT2)
CONFIG["server_args"].update(
    {"prefill_decode_interval": 16, "prefill_decode_interval_min_bs": 1}
)
