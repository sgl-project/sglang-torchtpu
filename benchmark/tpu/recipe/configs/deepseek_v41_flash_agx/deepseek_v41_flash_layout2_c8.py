"""Layout-2 (TP8 / dp 1 / EP4) recipe at concurrency 8 (base of the c8 production recipe).

The layout-2 base (context 1M, MXFP4 Engram, LIBTPU union, LOCAL_EXPERT_LIVE_ROWS) sized for 8 live requests on one TP8 group:
max_running_requests 8 and decode buckets up to 8 (every live count up to 4 keeps its own bucket, as at c4), torch-compile
batch size up to 8. KV: max_total_tokens stays 25165824 (the pool is capped by HBM after the Engram tables).
chunked_prefill_size / max_prefill_tokens 2048 and prefill_decode_interval 16 + min_bs 1, as at c4. No runtime env
here: deepseek_v41_flash_dspark_c8 adds the c4 runtime env on top.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_base import (
    CONFIG as _LAYOUT2,
)

CONFIG = deepcopy(_LAYOUT2)
CONFIG["server_args"].update(
    {
        "max_running_requests": 8,
        "tpu_compile_bs": [1, 2, 4, 8],
        # Decode-protecting prefill interval, as in the layout-2 c4 recipe.
        "prefill_decode_interval": 16,
        "prefill_decode_interval_min_bs": 1,
        "torch_compile_max_bs": 8,
    }
)
