"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 8 on DP8 (one tpu7x-8 host; the previous c8 recipe).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c8_dp8.py

The DP8 c16 recipe (deepseek_v41_flash_dspark_c16_dp8: shared universal env, c16's first exact additions, its server args
and libtpu flags) plus the exact keys shared with c4, without its expert
layout. c8 at about one request per rank sits between c4 and c16.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c16_dp8 import (
    _C16_HEAD_MEMORY_KEYS,
    _C16_SMALL_BATCH_KEYS,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c16_dp8 import (
    CONFIG as _C16,
)

CONFIG = deepcopy(_C16)

# c16's visit-balanced expert layout is not used here; c8 keeps the default
# layout.
CONFIG["runtime_env"].pop("SGLANG_TPU_DSV41_FUSED_EP_LAYOUT")
CONFIG["runtime_env"].pop("SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING")

# Exact keys shared with the c4 recipe.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAIR_TABLES_V2": "1",
        "SGLANG_TPU_DSV41_ACCEPT_IN_WRITER": "1",
        "SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE": "1",
        "SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN": "1",
    }
)
# c16's later additions (two are lossy) are not part of this recipe.
for _key in (*_C16_SMALL_BATCH_KEYS, *_C16_HEAD_MEMORY_KEYS):
    CONFIG["runtime_env"].pop(_key, None)
# c8_dp8 keeps FCFS prefill: drop c16's SPF / SRPT prefill order.
for _key in ("prefill_max_requests", "shortest_prefill_aging_factor"):
    CONFIG["server_args"].pop(_key)
for _key in (
    "SGLANG_PREFILL_SPF",
    "SGLANG_TPU_SRPT_PREFILL",
    "SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE",
    "SGLANG_TPU_SRPT_PREFILL_AGED_KEY_TAU_S",
    "SGLANG_TPU_SRPT_PREFILL_AGE_GUARD_S",
):
    CONFIG["runtime_env"].pop(_key)
