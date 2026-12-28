"""Qwen3-30B-A3B-FP8 Raiden P/D, one tpu7x host (tp8/ep8) per engine.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/qwen3_30b_a3b_fp8/pd_singlehost.py:PREFILL_CONFIG
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/qwen3_30b_a3b_fp8/pd_singlehost.py:DECODE_CONFIG

QWEN3_PD_PREFILL_DP=1 gives the prefill attention DP8 (QWEN3_PD_PREFILL_DP_SIZE=2
makes it DP2 x attention TP4); QWEN3_PD_DECODE_DP=1 gives the decode attention
DP8. QWEN3_PD_CONTEXT_LENGTH raises the context on both engines.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.base import (
    PD_SINGLEHOST_GROUP,
    pd_singlehost_role_configs,
)
from benchmark.tpu.recipe.configs.qwen3_coder_30b_a3b_fp8 import CONFIG

_SERVER = deepcopy(CONFIG)
_SERVER["server_args"].update(
    {
        "model_path": "/weights/Qwen3-30B-A3B-FP8",
        "served_model_name": "Qwen/Qwen3-30B-A3B-FP8",
        # Four kv-heads leave each TP8 rank one; an fp8 page packs two heads
        # per 32-bit word, which a per-head transfer cannot split.
        "kv_cache_dtype": "bfloat16",
        # 64 requests of 8k in + 1k out at 24.6 KB/token/rank (TP8, bf16).
        "max_total_tokens": 655360,
        "context_length": int(os.environ.get("QWEN3_PD_CONTEXT_LENGTH", "10240")),
        # An attention-DP decode rank holds all four heads of its requests.
        "mem_fraction_static": 0.6,
        "sampling_backend": "pytorch",
        "skip_server_warmup": True,
        "enable_metrics": True,
    }
)
# Full host mirrors, so legacy push resharding (which refuses staging layers)
# serves the same configuration.
_SERVER["runtime_env"]["SGLANG_TPU_RAIDEN_STAGING_LAYERS"] = "0"

_ATTN_DP = {"dp_size": 8, "enable_dp_attention": True, "enable_dp_lm_head": True}

GROUP = deepcopy(PD_SINGLEHOST_GROUP)
PREFILL_CONFIG, DECODE_CONFIG = pd_singlehost_role_configs(_SERVER)
if os.environ.get("QWEN3_PD_PREFILL_DP", "0") == "1":
    PREFILL_CONFIG["server_args"].update(
        _ATTN_DP, dp_size=int(os.environ.get("QWEN3_PD_PREFILL_DP_SIZE", "8"))
    )
if os.environ.get("QWEN3_PD_DECODE_DP", "0") == "1":
    DECODE_CONFIG["server_args"].update(_ATTN_DP)
