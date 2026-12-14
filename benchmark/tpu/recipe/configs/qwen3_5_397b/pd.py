"""Qwen3.5-397B-A17B-FP8 Raiden P/D: one tpu7x host (tp8) per engine.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/qwen3_5_397b/pd.py:PREFILL_CONFIG   # prefill host
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/qwen3_5_397b/pd.py:DECODE_CONFIG    # decode host

and front them with the P/D router (``sglang_router.launch_router
--pd-disaggregation --mini-lb``). The decode runs attention TP8, or attention
DP8 with QWEN35_PD_DECODE_DP=1 on both engines. A request moves its
full-attention KV pages and its GDN state rows.

At equal attention TP Raiden pulls each request's pages; with
SGLANG_RAIDEN_PIPELINE_TRANSFER=1 on both engines, and always for the
attention-DP decode, the reshard controller moves them instead: every prefill
rank sends its kv-heads and its share of each state row to the decode ranks
that hold them.

The KV cache is bf16: the model's two kv-heads leave each of the eight prefill
ranks one, and an fp8 page packs two heads into each 32-bit word, which the
controller cannot split.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.base import (
    PD_SINGLEHOST_GROUP,
    pd_singlehost_role_configs,
)
from benchmark.tpu.recipe.configs.qwen3_5_397b.server import CONFIG

_SERVER = deepcopy(CONFIG)
_args = _SERVER["server_args"]
_args.update(
    {
        "kv_cache_dtype": "bfloat16",
        # The same bytes per core as server.py's 1.31M fp8 tokens.
        "max_total_tokens": 655360,
        # The sampler every TPU P/D gate pins; greedy picks the argmax either way.
        "sampling_backend": "pytorch",
        # A disaggregated engine's warmup request needs its peer and the router.
        "skip_server_warmup": True,
    }
)

DECODE_DP = os.environ.get("QWEN35_PD_DECODE_DP", "0") == "1"
_ATTN_DP = {"dp_size": 8, "enable_dp_attention": True, "enable_dp_lm_head": True}

GROUP = deepcopy(PD_SINGLEHOST_GROUP)
PREFILL_CONFIG, DECODE_CONFIG = pd_singlehost_role_configs(_SERVER)
if DECODE_DP:
    DECODE_CONFIG["server_args"].update(_ATTN_DP)
    # TPU decoder compilation of the multimodal wrapper refuses DP attention.
    DECODE_CONFIG["server_args"]["enable_torch_compile"] = False
    # Attention TP differs, so the request moves as a pool transfer.
    for _role in (PREFILL_CONFIG, DECODE_CONFIG):
        _role["runtime_env"]["SGLANG_RAIDEN_PIPELINE_TRANSFER"] = "1"
        # Send each finished prefill chunk's pages while the next one computes.
        _role["runtime_env"]["SGLANG_RAIDEN_PIPELINE_EARLY_PARTS"] = "1"
