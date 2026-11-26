"""GLM-5.3-Flash AgentX P/D, symmetric P: TP8 -> D: TP8 on 8-way split MLA +
index-key split + DSA raw ring + Decode Prefix Caching.

Both Prefill and Decode run TP8/EP1 at 1M context with:
  - 8-way split MLA latent cache (`SGLANG_TPU_DSA_MLA_KV_SHARDS=8`)
  - 8-way split DSA index-key cache (`SGLANG_TPU_DSA_INDEX_KV_SHARD=1`) + `SPARSE_CORE_FIX`
  - Per-request-slot DSA raw-row ring (`SGLANG_TPU_DSA_KPOOL_RAW_RING=1`), shrinking
    paged KV to 864 B/tok/rank (~40M-45M HBM KV tokens per 4-chip host!)
  - All feature-branch TP8 prefill & decode kernels (`moe_ring`, `prequant_dispatch`,
    `owned_rows`, `token_split`, `bf16_merge`, `fused_mhc_scattered`,
    `router_topk_prefill`, `ragged_block=128`, `direct` compile tracer)
  - Prefill: RadixCache + `hybrid_cache_checkpoints_level=3` + `mamba_track_interval=1048576`
  - Decode: dedicated pure-decode batching + `mamba_track_interval=1048576` + optional
    Decode Prefix Caching (`SGLANG_PD_DECODE_KV_ONLY_CHECKPOINT=1` +
    `disaggregation_decode_enable_radix_cache=True`) so only uncached suffix pages,
    1 KDA state row, and 1 open-pool raw-ring page cross Raiden per turn.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_5_3_flash import pd
from benchmark.tpu.recipe.configs.glm_5_3_flash.agentx import (
    CONTEXT_LENGTH,
    GOLDEN_AL,
    SPARSE_CORE_FIX,
)

CONCURRENCY = int(os.environ.get("AGENTX_PROFILE") or 32)
DECODE_RADIX = os.environ.get("DECODE_RADIX_CACHE", "1").lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def _decode_compile_bs(max_running: int) -> list[int]:
    if max_running <= 20:
        return list(range(1, max_running + 1))
    tail = [b for b in range(24, max_running + 1, 4)]
    if not tail or tail[-1] != max_running:
        tail.append(max_running)
    return [*range(1, 21), *tail]


def _default_decode_running(conc: int) -> int:
    if conc <= 2:
        return 2
    return min(conc, 64)


def _default_mtp_schedule(conc: int) -> str | int:
    if conc <= 8:
        return "1:7,2:3"
    return 3


GROUP = deepcopy(pd.GROUP)
PREFILL_CONFIG, DECODE_CONFIG = pd.roles()

_COMMON_ARGS = {
    "served_model_name": "zai-org/GLM-5.3-Flash",
    "reasoning_parser": "glm45",
    "tool_call_parser": "glm47",
    "context_length": CONTEXT_LENGTH,
    "chunked_prefill_size": 4096,
    "max_prefill_tokens": 4096,
    "tpu_compile_tokens": [1024, 2048, 3072, 4096],
    "tpu_compile_tracer": "direct",
    "mamba_track_interval": CONTEXT_LENGTH,
    "scheduler_recv_interval": 8,
    "enable_metrics": True,
    "enable_request_time_stats_logging": True,
    "weight_loader_prefetch_checkpoints": True,
    "weight_loader_drop_cache_after_load": True,
    "sampling_backend": "pytorch",
    "skip_server_warmup": True,
}

_COMMON_ENV = {
    "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
    "SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S": "2400",
    "SGLANG_TPU_GLM_FLASH_MEGAKERNEL": "0",
    "SGLANG_TPU_GLM_FLASH_MEGAKERNEL_MAX_LEN": str(CONTEXT_LENGTH),
    "SGLANG_TPU_GLM_FLASH_MEGAKERNEL_MAX_ROWS": "64",
    "SGLANG_TPU_GLM_FLASH_PAGE_TABLE_HBM": "1",
    "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": "1",
    "SGLANG_TPU_DSA_KPOOL_RAW_RING": "1",
    "SGLANG_TPU_ENABLE_MOE_RING_KERNEL": "1",
    "SGLANG_TPU_ENABLE_MOE_PREQUANT_DISPATCH": "1",
    "SGLANG_TPU_DSA_OWNED_ROWS_KERNEL": "1",
    "SGLANG_TPU_FUSED_MHC_INPUT_SCATTERED": "1",
    "SGLANG_TPU_ROUTER_TOPK_KERNEL_PREFILL": "1",
    "SGLANG_TPU_DSA_MLA_KV_SHARDS": "8",
    "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT": "1",
    "SGLANG_TPU_DSA_MLA_KV_SHARD_BF16_MERGE": "1",
    "SGLANG_TPU_DSA_INDEX_KV_SHARD": "1",
    "SGLANG_TPU_DSA_KV_SHARD_RAGGED_BLOCK": "128",
}

for _cfg in (PREFILL_CONFIG, DECODE_CONFIG):
    _cfg["server_args"].update(_COMMON_ARGS)
    _cfg["runtime_env"].update(_COMMON_ENV)
    _cfg["runtime_env"]["LIBTPU_INIT_ARGS"] += SPARSE_CORE_FIX

# --- Prefill specifics ---
_prefill_running = max(8, min(CONCURRENCY, 32))
PREFILL_CONFIG["server_args"].pop("disable_radix_cache", None)
PREFILL_CONFIG["server_args"].update(
    {
        "max_running_requests": _prefill_running,
        "torch_compile_max_bs": _prefill_running,
        "tpu_compile_bs": [1, 2, 4, 8, _prefill_running]
        if _prefill_running > 8
        else list(range(1, _prefill_running + 1)),
        "mamba_radix_cache_strategy": "extra_buffer",
        "hybrid_cache_checkpoints_level": 3,
        "max_mamba_cache_size": 1600,
        "enable_cache_report": True,
        # Prefill produces only the first token + draft hidden seed (steps=1 suffices,
        # matched by decode's MTP schedule). Keep spec steps aligned with decode below.
    }
)

# --- Decode specifics ---
_decode_running = _default_decode_running(CONCURRENCY)
_schedule = _default_mtp_schedule(CONCURRENCY)
if isinstance(_schedule, str):
    _tiers = sorted({int(t.split(":")[1]) for t in _schedule.split(",")})
    _steps = _tiers[-1]
    DECODE_CONFIG["runtime_env"]["SGLANG_TPU_SPEC_STEPS_BY_RUNNING"] = _schedule
    DECODE_CONFIG["runtime_env"]["SGLANG_TPU_SPEC_SIMULATE_ACC_LEN_BY_STEPS"] = (
        ",".join(f"{k}:{GOLDEN_AL[k]:.2f}" for k in _tiers)
    )
else:
    _steps = int(_schedule)

for _cfg in (PREFILL_CONFIG, DECODE_CONFIG):
    _cfg["server_args"]["speculative_num_steps"] = _steps
    _cfg["server_args"]["speculative_num_draft_tokens"] = _steps + 1
    _cfg["runtime_env"].update(
        {
            "SGLANG_SIMULATE_ACC_LEN": str(GOLDEN_AL[_steps]),
            "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
            "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
        }
    )

DECODE_CONFIG["server_args"].update(
    {
        "max_running_requests": _decode_running,
        "torch_compile_max_bs": _decode_running,
        "tpu_compile_bs": _decode_compile_bs(_decode_running),
        "max_mamba_cache_size": max(512, _decode_running * 8),
        "disaggregation_decode_retraction_backup": "none",
    }
)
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
