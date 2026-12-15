"""Layout-2 (TP8 / dp 1 / EP4) recipe at concurrency 32 (base of the layout-2 c32 production recipe).

The layout-2 base sized for AgentX c32 on one TP8 group. On DP8 c32 (Perf Lab T-146, 1800 s) up to 4 requests decoded
in 61% of steps, up to 6 in 82%, 8 in 93%, 10 in 99% and 14 at most, with 23 in flight at most. max_running_requests
32 never binds; decode buckets 1, 2, 4 run the layout-2 verify megakernel (6 / 12 / 24 rows), 6 and 8 the expert loop
(<= 64 rows), 12 and above the push op; 16 and 32 are multiples of 8 so their 96+ row mHC seams stay on the shifted
kernel (multiples of 16 rows). torch-compile batch size up to 32.
chunked_prefill_size / max_prefill_tokens 2048 as at c4 / c8 (51.0 ms per 2048-row chunk on r11, Perf Lab B-148:
~40K new tokens/s per replica). c32 asked ~9.9K new tokens/s on DP8 (T-146), ~25% of the replica, and up to ~37% more
when the replicated pool trims the c32 working set (p50 7.3M, max 8.8M tokens against ~10.0-10.8M). At ~5-6 ms
decode cycles prefill keeps up with an interval of at most ~18, so prefill_decode_interval 12 + min_bs 1. No runtime
env here: deepseek_v41_flash_dspark_c32 adds it.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_base import (
    CONFIG as _LAYOUT2,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_wide_env import (
    V2_LOGIC_ENV,
)

CONFIG = deepcopy(_LAYOUT2)
CONFIG["runtime_env"].update(V2_LOGIC_ENV)
CONFIG["server_args"].update(
    {
        "max_running_requests": 32,
        "tpu_compile_bs": [1, 2, 4, 6, 8, 12, 16, 32],
        "prefill_decode_interval": 12,
        "prefill_decode_interval_min_bs": 1,
        "torch_compile_max_bs": 32,
    }
)
