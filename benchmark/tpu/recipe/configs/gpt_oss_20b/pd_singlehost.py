"""GPT-OSS-20B Raiden P/D, one tpu7x host (tp8/ep8) per engine, with hybrid
sliding-window memory (the window layers move on Raiden's second engine).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/gpt_oss_20b/pd_singlehost.py:PREFILL_CONFIG
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/gpt_oss_20b/pd_singlehost.py:DECODE_CONFIG

GPT_PD_PREFILL_DP=1 / GPT_PD_DECODE_DP=1 give that engine attention DP8.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.base import (
    PD_SINGLEHOST_GROUP,
    pd_singlehost_role_configs,
)
from benchmark.tpu.recipe.configs.gpt_oss_20b.server import CONFIG

_SERVER = deepcopy(CONFIG)
_SERVER["server_args"].update(
    {
        "model_path": "/weights/gpt-oss-20b",
        "served_model_name": "openai/gpt-oss-20b",
        # Eight kv-heads leave a TP8 rank one, half an fp8 pack.
        "kv_cache_dtype": "bfloat16",
        "context_length": 10240,
        # 64 requests of 8k in + 1k out on a TP8 decode.
        "max_total_tokens": 655360,
        "disable_radix_cache": True,
        "sampling_backend": "pytorch",
        "skip_server_warmup": True,
        "enable_metrics": True,
    }
)

_ATTN_DP = {"dp_size": 8, "enable_dp_attention": True, "enable_dp_lm_head": True}

GROUP = deepcopy(PD_SINGLEHOST_GROUP)
PREFILL_CONFIG, DECODE_CONFIG = pd_singlehost_role_configs(_SERVER)
if os.environ.get("GPT_PD_PREFILL_DP", "0") == "1":
    PREFILL_CONFIG["server_args"].update(_ATTN_DP)
if os.environ.get("GPT_PD_DECODE_DP", "0") == "1":
    DECODE_CONFIG["server_args"].update(_ATTN_DP)
