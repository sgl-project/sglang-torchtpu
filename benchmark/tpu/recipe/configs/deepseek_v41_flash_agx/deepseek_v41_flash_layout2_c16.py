"""Layout-2 (TP8 / dp 1 / EP4) recipe at concurrency 16 (base of the layout-2 c16 production recipe).

The layout-2 base sized for AgentX c16 on one TP8 group. A c16 client keeps few requests live: on DP8 c16 (Perf Lab
T-141, 1800 s) 1 / 2 / 3 / 4 requests decoded in 47 / 28 / 14 / 6% of steps, at most 6 in 99% and 9 at most, with
10 in flight at most. max_running_requests 16 never binds; decode buckets 1, 2, 4 (6 / 12 / 24 verify rows, the
layout-2 verify megakernel's rows) cover 95% of steps, 6 and 8 the next 5%, 16 the rest; torch-compile batch size up
to 16. No bucket of 3: no lab case or served boot has run the megakernel at 18 rows.
chunked_prefill_size / max_prefill_tokens 2048 as at c4 / c8 (the layout's only served prefill bucket; a 2048-row
chunk on a ~127K cached prefix took 51.0 ms on r11, Perf Lab B-148). c16 asked ~5.1K new tokens/s (T-141), ~13% of
the replica, so prefill_decode_interval 32 + min_bs 1 (the c4 trials' value) keeps prefill ahead. KV: max_total_tokens
stays 25165824 (HBM caps the replicated pool at ~10.0-10.8M tokens); c16's working set (live requests plus sessions
reused later) peaked at 5.7M. No runtime env here: deepseek_v41_flash_dspark_c16 adds it.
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
        "max_running_requests": 16,
        "tpu_compile_bs": [1, 2, 4, 6, 8, 16],
        "prefill_decode_interval": 32,
        "prefill_decode_interval_min_bs": 1,
        "torch_compile_max_bs": 16,
    }
)
