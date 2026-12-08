"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 40 (one tpu7x-8 host). Off-grid point.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c40.py

The c32 recipe (with the shared universal env already applied) with
max_running_requests 256 (32 per rank, as at c64), so c40's busier ranks never
queue on the running cap. The c32 compile buckets [1..64] already cover 32 per
rank. Not covered by the universal-env test.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c32 import (
    CONFIG as _C32,
)

CONFIG = deepcopy(_C32)
CONFIG["server_args"]["max_running_requests"] = 256
# c40 inherits the full c32 config; the keys the c32 recipe drops (see there) stay dropped through the c32 import.
# c40 keeps FCFS prefill: drop c32's SPF / SRPT prefill order and its coupled keys.
for _key in ("prefill_max_requests", "shortest_prefill_aging_factor"):
    CONFIG["server_args"].pop(_key)
for _key in (
    "SGLANG_PREFILL_SPF",
    "SGLANG_TPU_SPF_HOLDBACK_FIX",
    "SGLANG_TPU_CALC_PRIORITY_HELD_MATCH",
    "SGLANG_TPU_SPF_ADMISSION_RESERVE",
    "SGLANG_TPU_SRPT_PREFILL",
    "SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE",
    "SGLANG_TPU_SRPT_PREFILL_AGED_KEY_TAU_S",
    "SGLANG_TPU_SRPT_PREFILL_AGE_GUARD_S",
):
    CONFIG["runtime_env"].pop(_key)
