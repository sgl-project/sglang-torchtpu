"""GLM-5.3-Flash AgentX P/D, P: PP8 -> D: TP8 on a split cache + raw ring + decode radix cache."""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_5_3_flash import pd_pp8_tp8_split
from benchmark.tpu.recipe.configs.glm_5_3_flash.agentx import (
    CONTEXT_LENGTH,
    PROFILES,
    config_for,
)

CONCURRENCY = int(os.environ.get("AGENTX_PROFILE") or 32)
DECODE_RADIX = os.environ.get("DECODE_RADIX_CACHE", "1").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

GROUP = deepcopy(pd_pp8_tp8_split.GROUP)
PREFILL_CONFIG = deepcopy(pd_pp8_tp8_split.PREFILL_CONFIG)
DECODE_CONFIG = deepcopy(pd_pp8_tp8_split.DECODE_CONFIG)

_profile_key = CONCURRENCY if CONCURRENCY in PROFILES else max(k for k in PROFILES if k <= CONCURRENCY)
_agentx = config_for(_profile_key)
_args, _env = _agentx["server_args"], _agentx["runtime_env"]

_decode_running = max(_args["max_running_requests"], min(CONCURRENCY, 64))
if _decode_running <= 20:
    _compile_bs = list(range(1, _decode_running + 1))
else:
    _tail = [b for b in range(24, _decode_running + 1, 4)]
    if not _tail or _tail[-1] != _decode_running:
        _tail.append(_decode_running)
    _compile_bs = [*range(1, 21), *_tail]

DECODE_CONFIG["server_args"].update(
    {
        key: _args[key]
        for key in (
            "context_length",
            "tpu_compile_tokens",
            "chunked_prefill_size",
            "max_prefill_tokens",
            "tpu_compile_tracer",
            "speculative_num_steps",
            "speculative_num_draft_tokens",
            "scheduler_recv_interval",
            "enable_metrics",
            "enable_request_time_stats_logging",
        )
    }
)
DECODE_CONFIG["server_args"].update(
    {
        "max_running_requests": _decode_running,
        "torch_compile_max_bs": _decode_running,
        "tpu_compile_bs": _compile_bs,
        "mamba_track_interval": CONTEXT_LENGTH,
        "max_mamba_cache_size": max(512, _decode_running * 8),
    }
)
_split_env = pd_pp8_tp8_split.DECODE_CONFIG["runtime_env"]
_layout = (
    "LIBTPU_INIT_ARGS",
    "SGLANG_TPU_DSA_MLA_KV_SHARDS",
    "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT",
    "SGLANG_TPU_DSA_INDEX_KV_SHARD",
    "SGLANG_TPU_DSA_KV_SHARD_RAGGED_BLOCK",
)
DECODE_CONFIG["runtime_env"].update(
    {
        key: value
        for key, value in _env.items()
        if key not in (*_layout, "SGLANG_TPU_HICACHE_STATE_RATIO")
    }
)
assert all(DECODE_CONFIG["runtime_env"][key] == _split_env[key] for key in _layout)

if DECODE_RADIX:
    DECODE_CONFIG["server_args"].pop("disable_radix_cache", None)
    DECODE_CONFIG["server_args"].update(
        {
            "mamba_radix_cache_strategy": "extra_buffer",
            "disaggregation_decode_enable_radix_cache": True,
            "enable_cache_report": True,
        }
    )
    DECODE_CONFIG["runtime_env"]["SGLANG_PD_DECODE_KV_ONLY_CHECKPOINT"] = "1"

PREFILL_CONFIG["server_args"]["context_length"] = CONTEXT_LENGTH
PREFILL_CONFIG["server_args"].update(
    {
        "hybrid_cache_checkpoints_level": 3,
        "mamba_track_interval": CONTEXT_LENGTH,
        "max_mamba_cache_size": 1600,
    }
)
# Buffered point-to-point PP hand-off (PR #1901, credit: chenjincheng@).
PREFILL_CONFIG["runtime_env"]["SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF"] = "1"
# Deeper PP micro-batch pipeline under buffered hand-off (PR #2680 / #1932, credit: chenjincheng@).
PREFILL_CONFIG["server_args"]["pp_async_batch_depth"] = 4
