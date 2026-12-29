"""Muse Spark AgentX P/D with PP8 prefill + TP8 megakernel decode + DRAM offload + DFlash2.

Prefill runs PP=8, TP=1, EP=1 (SGLANG_TPU_MUSE_PP_PREFILL=1) over FP8
SEQ_ALONG_LANE target KV and BF16 fused windowed DFlash2 draft KV, with
write-through Raiden HiCache, session-aware radix caching (X-Correlation-ID),
and prefill-to-decode DRAM offload
(SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1).

Decode runs TP=8, EP=1, PP=1 with the Muse TP decode megakernel
(SGLANG_TPU_MUSE_MEGAKERNEL=1), DFlash2 Pallas TPU megakernel
(SGLANG_TPU_DFLASH2_MEGAKERNEL=1), Raiden pipeline transfer
(SGLANG_RAIDEN_PIPELINE_TRANSFER=1), and opaque PP-stage backing-store host
pools (SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE=8, matching Prefill's
SGLANG_PP_LAYER_PARTITION="7,8,8,8,8,8,8,7"). Rank r of Decode backs stage
PP_r of Prefill (and rank 7 backs PP7's PoolName.DRAFT_SWA sidecar).
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.muse_spark.server import CONFIG as TP8_CONFIG
from benchmark.tpu.recipe.configs.muse_spark.server_pp8 import CONFIG as PP8_CONFIG
from benchmark.tpu.recipe.configs.muse_spark.windowed_draft import (
    default_dir as default_windowed_draft_dir,
)

GROUP = {
    "hosts": 1 + int(os.environ.get("NUM_DECODE_HOSTS", "1")),
    "prefill_engines": 1,
    "decode_engines": int(os.environ.get("NUM_DECODE_HOSTS", "1")),
}

MODEL_PATH = os.environ.get(
    "MUSE_SPARK_MODEL", "/models/meta-models/Muse-Spark-Open-816B-A42B-NVFP4"
)
DRAFT_MODEL = os.environ.get("MUSE_SPARK_DRAFT_MODEL", default_windowed_draft_dir())
CHUNK = int(os.environ.get("PREFILL_CHUNK", "8192"))
VERIFY_WIDTH = int(os.environ.get("DFLASH_VERIFY_WIDTH", "4"))
_CTX_ENV = os.environ.get("CONTEXT_LENGTH", "")
CONTEXT_LENGTH = int(_CTX_ENV) if _CTX_ENV else None
DECODE_MAX_RUNNING = int(os.environ.get("DECODE_MAX_RUNNING", "12"))
SWA_FULL_TOKENS_RATIO = float(os.environ.get("SWA_FULL_TOKENS_RATIO", "0.0625"))
PREFILL_MEM_FRACTION = float(os.environ.get("PREFILL_MEM_FRACTION", "0.94"))
PREFILL_SWA_FULL_TOKENS_RATIO = float(
    os.environ.get("PREFILL_SWA_FULL_TOKENS_RATIO", "0.04")
)
# Async micro-batch depth for PP8 buffered hand-off (pp_loop_size = 8 + depth).
# Keep default at 1 until live A/B validates depth=3/4 against P0 HBM pressure
# and Raiden staging slots; when raised above 1, PREFILL_CONFIG pairs it with
# SGLANG_TPU_PP_BUFFERED_SEND_DEPTH >= depth so PP7 early_close never stalls.
PREFILL_PP_ASYNC_BATCH_DEPTH = int(os.environ.get("PREFILL_PP_ASYNC_BATCH_DEPTH", "1"))
_PREFILL_BUFFERED_MAX_RECEIVES = int(
    os.environ.get("SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES", "7")
)
if not 1 <= PREFILL_PP_ASYNC_BATCH_DEPTH <= _PREFILL_BUFFERED_MAX_RECEIVES:
    raise ValueError(
        f"PREFILL_PP_ASYNC_BATCH_DEPTH={PREFILL_PP_ASYNC_BATCH_DEPTH} must be "
        f"within [1, {_PREFILL_BUFFERED_MAX_RECEIVES}] (hardware receive-flag cap)"
    )
# Cap live posted receives on PP7 (lm_head + DFlash2 draft weights/KV/programs,
# ~9.5 GiB tighter than PP1..PP6 and no outgoing send-queue backpressure when
# pure chunks skip output comm) to 2 by default while keeping MAX_RECEIVES=7
# as the KV reservation floor: bounds PP7 dynamic landing+_from_wire HBM to
# <= 2 * 2 * 0.875 = 3.50 GiB without shrinking P0's 3.72M Full KV tokens.
_PREFILL_BUFFERED_LIVE_RECEIVES_ENV = os.environ.get(
    "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES", ""
)
if _PREFILL_BUFFERED_LIVE_RECEIVES_ENV:
    _live_val = int(_PREFILL_BUFFERED_LIVE_RECEIVES_ENV)
    if not 1 <= _live_val <= _PREFILL_BUFFERED_MAX_RECEIVES:
        raise ValueError(
            f"SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES={_live_val} must be "
            f"within [1, {_PREFILL_BUFFERED_MAX_RECEIVES}]"
        )
_PREFILL_BUFFERED_LAST_STAGE_LIVE_RECEIVES_ENV = os.environ.get(
    "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES", ""
)
PREFILL_BUFFERED_LAST_STAGE_LIVE_RECEIVES = (
    int(_PREFILL_BUFFERED_LAST_STAGE_LIVE_RECEIVES_ENV)
    if _PREFILL_BUFFERED_LAST_STAGE_LIVE_RECEIVES_ENV
    else min(2, _PREFILL_BUFFERED_MAX_RECEIVES)
)
if not 1 <= PREFILL_BUFFERED_LAST_STAGE_LIVE_RECEIVES <= _PREFILL_BUFFERED_MAX_RECEIVES:
    raise ValueError(
        "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES="
        f"{PREFILL_BUFFERED_LAST_STAGE_LIVE_RECEIVES} must be within "
        f"[1, {_PREFILL_BUFFERED_MAX_RECEIVES}]"
    )
# Prefill cuts long closing transfers into bounded page parts; Decode only pulls
# 1 part at a time (MAX_INFLIGHT_PULLS=1). Role-specific Decode staging sizing
# (40 GiB / 128 blocks -> 30 slots x (128 MiB Full + 31.5 MiB SWA) = 37.38 GiB)
# preserves all 30 staging slots while reclaiming ~90.6 GiB of Decode host RAM.
PREFILL_MAX_TRANSFER_PAGES = int(
    os.environ.get("SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES", "64")
)
DECODE_RAIDEN_HOST_POOL_GB = int(
    os.environ.get(
        "DECODE_RAIDEN_HOST_POOL_GB",
        os.environ.get("RAIDEN_HOST_POOL_GB", "40"),
    )
)
DECODE_RAIDEN_MAX_BLOCKS = int(
    os.environ.get(
        "DECODE_RAIDEN_MAX_BLOCKS",
        os.environ.get("RAIDEN_MAX_BLOCKS", "128"),
    )
)
if (
    PREFILL_MAX_TRANSFER_PAGES > 0
    and DECODE_RAIDEN_MAX_BLOCKS < PREFILL_MAX_TRANSFER_PAGES
):
    raise ValueError(
        f"DECODE_RAIDEN_MAX_BLOCKS={DECODE_RAIDEN_MAX_BLOCKS} must be >= "
        f"SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES={PREFILL_MAX_TRANSFER_PAGES}"
    )
# Default PP8 prefill host HiCache to 80 GiB with PREFILL_HICACHE_SWA_FRACTION=0.17:
# gives ~1.11M SWA host tokens and ~16.2M Full host tokens while keeping P0
# cgroup peak safely below 900 GiB.
# Set PREFILL_HICACHE_GB="" to fall back to ratio-based sizing.
# Decode keeps its own DECODE_HICACHE_SWA_FRACTION=0.32 at 100 GiB (~1.04M SWA
# host tokens and ~16.6M Full host tokens per Decode host) so dormant sessions
# stay resident for DRAM recall without pinning Decode's SWA pool at 99%+.
# Setting legacy HICACHE_SWA_FRACTION overrides both when role-specific vars are unset.
PREFILL_HICACHE_RATIO = float(os.environ.get("PREFILL_HICACHE_RATIO", "4.6"))
_PREFILL_GB_ENV = os.environ.get("PREFILL_HICACHE_GB", "80")
PREFILL_HICACHE_GB = int(_PREFILL_GB_ENV) if _PREFILL_GB_ENV else None
DECODE_HICACHE_GB = int(os.environ.get("DECODE_HICACHE_GB", "100"))
_LEGACY_HICACHE_SWA_FRACTION = os.environ.get("HICACHE_SWA_FRACTION")
PREFILL_HICACHE_SWA_FRACTION = float(
    os.environ.get(
        "PREFILL_HICACHE_SWA_FRACTION",
        _LEGACY_HICACHE_SWA_FRACTION or "0.17",
    )
)
DECODE_HICACHE_SWA_FRACTION = float(
    os.environ.get(
        "DECODE_HICACHE_SWA_FRACTION",
        _LEGACY_HICACHE_SWA_FRACTION or "0.32",
    )
)
# Default PP8 layer partition to balanced "7,8,8,8,8,8,8,7" paired with
# SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS=1, dropping ~7.70 GiB of unused
# draft submodules on PP7 to remove the 9-layer PP6 bottleneck while gaining
# ~+1.50 GiB min-stage KV HBM. Propagated via _COMMON_ENVS so P0/D1/D2 mirrored
# DRAM offload cuts always stay identical.
PP_LAYER_PARTITION = (
    os.environ.get("PREFILL_PP_LAYER_PARTITION")
    or os.environ.get("SGLANG_PP_LAYER_PARTITION")
    or "7,8,8,8,8,8,8,7"
)


def _merge_libtpu_flags(existing: str, extra: tuple[str, ...]) -> str:
    """Append ``extra`` flags while replacing any prior setting of the same key."""
    extra_keys = {flag.split("=", 1)[0] for flag in extra}
    kept = [
        flag for flag in existing.split() if flag.split("=", 1)[0] not in extra_keys
    ]
    return " ".join(kept + list(extra))


_SHARED_LIBTPU_EXTRA_FLAGS = (
    "--xla_tpu_dvfs_p_state=7",
    "--xla_tpu_buffer_assignment_enable_fast_merge_fallback=false",
)

if CHUNK % 1024:
    raise ValueError(f"PREFILL_CHUNK={CHUNK}: the PP stage program tiles rows by 1024")

_COMMON_ARGS = {
    "model_path": MODEL_PATH,
    "served_model_name": os.environ.get(
        "SERVED_MODEL_NAME", "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"
    ),
    "host": "0.0.0.0",
    "context_length": CONTEXT_LENGTH,
    "attention_backend": "pallas_tpu_rpa_batched",
    "page_size": 256,
    "kv_cache_dtype": "fp8_e4m3",
    "speculative_algorithm": "DFLASH",
    "speculative_draft_model_path": DRAFT_MODEL,
    "speculative_num_draft_tokens": VERIFY_WIDTH,
    "speculative_draft_attention_backend": "pallas_tpu_rpa_v3",
    "speculative_draft_kv_cache_dtype": "bfloat16",
    "disaggregation_transfer_backend": "raiden",
    "enable_hierarchical_cache": True,
    "hicache_io_backend": "raiden",
    "hicache_mem_layout": "page_first_fused",
    "hicache_write_policy": "write_through",
    "enable_cache_report": True,
    "enable_metrics": True,
    "skip_server_warmup": True,
    "sampling_backend": "pytorch",
    "dist_timeout": 3600,
    "disable_radix_cache": False,
    "weight_loader_drop_cache_after_load": True,
    "gc_threshold": [50000, 100, 100],
}

_COMMON_ENVS = {
    "FORCE_SINGLE_HOST": None,
    "ENABLE_COMPILE_CACHE": "0",
    "LB_PORT": os.environ.get("LB_PORT", "8000"),
    "HEALTH_TIMEOUT": os.environ.get("WAIT_SECS", "3600"),
    "SGLANG_RAIDEN_KV_PORT": os.environ.get("SGLANG_RAIDEN_KV_PORT", "31000"),
    "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1",
    "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
    "SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "1",
    "SGLANG_PP_LAYER_PARTITION": PP_LAYER_PARTITION,
    "SGLANG_HICACHE_QUIET_SYNC_EVERY": "50",
    # context_length=None keeps Muse Spark's 1M native context, while Raiden's
    # fallback SGLANG_RAIDEN_MAX_MODEL_LEN=8192 sizes PP8 prefill's staging
    # arena to only 1,024 pages (262K tokens). 512 blocks under a 128 GiB host
    # pool gives 12,800 staging pages on prefill and 9,728 on decode so 1M
    # prompts transfer without arena exhaustion.
    "SGLANG_RAIDEN_HOST_POOL_GB": os.environ.get("RAIDEN_HOST_POOL_GB", "128"),
    "SGLANG_RAIDEN_MAX_BLOCKS": os.environ.get("RAIDEN_MAX_BLOCKS", "512"),
    "SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S": os.environ.get(
        "SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S", "180"
    ),
    "TPU_PREMAPPED_BUFFER_SIZE": "4294967296",
    "SGLANG_TIMEOUT_KEEP_ALIVE": os.environ.get("SGLANG_TIMEOUT_KEEP_ALIVE", "900"),
    "SGLANG_SPEC_TP_SYNC": "rng",
    "SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM": os.environ.get(
        "SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM", "1"
    ),
    "SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT": os.environ.get(
        "SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT", "8"
    ),
    "SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM": os.environ.get(
        "SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM", "8"
    ),
    # Raise default bootstrap & waiting ceilings to 900s as insurance against
    # bursty long-context waves while two-lane prealloc prevents Tier-0 lockout.
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": os.environ.get(
        "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT", "900"
    ),
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": os.environ.get(
        "SGLANG_DISAGGREGATION_WAITING_TIMEOUT", "900"
    ),
    # Optional opt-in MiniLB policy & KV-weighted load-balancing knobs forwarded
    # into the rank-0 router child environment when explicitly set.
    **{
        _lb_key: os.environ[_lb_key]
        for _lb_key in (
            "MINI_LB_POLICY",
            "SGLANG_MINI_LB_DECODE_SESSION_AFFINITY",
            "SGLANG_MINI_LB_DECODE_LOAD_METRIC",
            "SGLANG_MINI_LB_DECODE_SPILL_MULTIPLIER",
            "SGLANG_MINI_LB_DECODE_SPILL_MIN_LOAD",
            "SGLANG_MINI_LB_DECODE_SPILL_MIN_DELTA",
            "SGLANG_MINI_LB_DECODE_KEEP_PIN_ON_SPILL",
            "SGLANG_MINI_LB_DECODE_MAX_WAITING",
            "SGLANG_MINI_LB_DECODE_REQ_TOKEN_WEIGHT",
            "SGLANG_MINI_LB_DECODE_AWAITING_WEIGHT",
            "SGLANG_MINI_LB_LOAD_POLL_INTERVAL_SECS",
            "SGLANG_MINI_LB_DISABLE_GUARDRAILS",
        )
        if os.environ.get(_lb_key)
    },
}

_PREFILL_SCHEDULE_POLICY = os.environ.get("PREFILL_SCHEDULE_POLICY", "fcfs")
if _PREFILL_SCHEDULE_POLICY == "shortest-prefill-first":
    _PREFILL_SCHED_ARGS = {
        "schedule_policy": "shortest-prefill-first",
        "prefill_chunk_share_min_tokens": 0,
        "shortest_prefill_aging_factor": float(
            os.environ.get("PREFILL_SHORTEST_AGING_FACTOR", "0.5")
        ),
    }
else:
    _PREFILL_SCHED_ARGS = {
        "schedule_policy": _PREFILL_SCHEDULE_POLICY,
        "prefill_chunk_share_min_tokens": int(
            os.environ.get("PREFILL_CHUNK_SHARE_MIN_TOKENS", "4096")
        ),
    }

PREFILL_CONFIG = deepcopy(PP8_CONFIG)
PREFILL_CONFIG["server_args"].update(
    **_COMMON_ARGS,
    port=int(os.environ.get("PREFILL_PORT", "30000")),
    disaggregation_mode="prefill",
    disaggregation_bootstrap_port=int(os.environ.get("BOOTSTRAP_PORT", "8998")),
    chunked_prefill_size=CHUNK,
    max_prefill_tokens=CHUNK,
    tpu_compile_tokens=sorted({1024, 2048, 4096, CHUNK}),
    max_running_requests=int(
        os.environ.get("PREFILL_MAX_RUNNING", "32" if CHUNK >= 8192 else "64")
    ),
    # Default pp_max_micro_batch_size is max_running_requests // pp_size (4),
    # which caps each microbatch to 1 chunked + 3 short requests and leaves
    # most of the 8192-token chunk unused during HoL-sharing passes.
    pp_max_micro_batch_size=int(os.environ.get("PREFILL_PP_MAX_MICRO_BS", "16")),
    pp_async_batch_depth=PREFILL_PP_ASYNC_BATCH_DEPTH,
    **_PREFILL_SCHED_ARGS,
    mem_fraction_static=PREFILL_MEM_FRACTION,
    swa_full_tokens_ratio=PREFILL_SWA_FULL_TOKENS_RATIO,
    hicache_ratio=PREFILL_HICACHE_RATIO,
    **(
        dict(
            hicache_size=PREFILL_HICACHE_GB,
            hicache_swa_fraction=PREFILL_HICACHE_SWA_FRACTION,
        )
        if PREFILL_HICACHE_GB is not None
        else {}
    ),
    enable_session_radix_cache=True,
    session_id_header="X-Correlation-ID",
    session_leaf_at_prompt_end=True,
    session_coverage_host_only=True,
    session_release_evicted_leaf=True,
)
PREFILL_CONFIG["runtime_env"].update(
    {
        **_COMMON_ENVS,
        "SGLANG_TPU_MUSE_PP_PREFILL": "1",
        "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF": os.environ.get(
            "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF", "1"
        ),
        "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES": str(
            PREFILL_BUFFERED_LAST_STAGE_LIVE_RECEIVES
        ),
        **(
            {
                "SGLANG_TPU_PP_BUFFERED_SEND_DEPTH": str(
                    min(PREFILL_PP_ASYNC_BATCH_DEPTH, _PREFILL_BUFFERED_MAX_RECEIVES)
                )
            }
            if PREFILL_PP_ASYNC_BATCH_DEPTH > 1
            and not os.environ.get("SGLANG_TPU_PP_BUFFERED_SEND_DEPTH")
            else {}
        ),
        "SGLANG_OPT_SWA_EVICT_STALE_WINDOWS_FIRST": os.environ.get(
            "SGLANG_OPT_SWA_EVICT_STALE_WINDOWS_FIRST", "1"
        ),
        # Cut long closing transfers into 64-page (16k-token, 512 MiB) slices
        # alongside Decode's synchronous serialized WSPT scheduler (1 worker,
        # 1 inflight pull, PULL_PUMP_MS=0): bounds per-burst H2D DMA size to
        # preserve flat Decode copy_done_sync while giving 1-part warm rooms
        # 2x finer interleaving granularity between cold slices.
        "SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES": str(PREFILL_MAX_TRANSFER_PAGES),
        "SGLANG_TPU_DRAM_OFFLOAD_PUSH_FULL_FREE_TOKENS": os.environ.get(
            "SGLANG_TPU_DRAM_OFFLOAD_PUSH_FULL_FREE_TOKENS", "524288"
        ),
        # Dynamic PP chunks pace high-context steps to ~220ms across 7 compile
        # buckets [1024, 2048, 3072, 4096, 5120, 6144, 8192] (skipping 7168),
        # eliminating 450-824ms bkt=8192 PP drain bubbles and ns=1 HoL stalls.
        "SGLANG_TPU_PP_DYNAMIC_CHUNKS": os.environ.get(
            "SGLANG_TPU_PP_DYNAMIC_CHUNKS", "1"
        ),
        "SGLANG_TPU_PP_CHUNK_TARGET_MS": os.environ.get(
            "SGLANG_TPU_PP_CHUNK_TARGET_MS", "220"
        ),
        "SGLANG_TPU_PP_CHUNK_SPREAD": os.environ.get(
            "SGLANG_TPU_PP_CHUNK_SPREAD", "1.0"
        ),
        "SGLANG_TPU_PP_SKIP_BUCKETS": os.environ.get(
            "SGLANG_TPU_PP_SKIP_BUCKETS", "7168"
        ),
        "SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE": os.environ.get(
            "RAIDEN_PIPELINE_EARLY_CLOSE", "1"
        ),
        "SGLANG_TPU_PREFILL_EARLY_STREAM_HEADERS": os.environ.get(
            "PREFILL_EARLY_STREAM_HEADERS", "1"
        ),
        "SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS": os.environ.get(
            "PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS",
            os.environ.get("SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS", "1"),
        ),
        "SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK": os.environ.get(
            "HICACHE_LOOKAHEAD_LOAD_BACK", "1"
        ),
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS": os.environ.get(
            "HICACHE_LOOKAHEAD_MAX_CHUNKS",
            os.environ.get("SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS", "1"),
        ),
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS": os.environ.get(
            "HICACHE_LOOKAHEAD_MAX_HOST_TOKENS",
            os.environ.get("SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS", "0"),
        ),
        "SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION": os.environ.get(
            "HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION", "0.0"
        ),
        # Default 0 (disabled): v12.12 showed capping host_hit with shared-chunk
        # break triggers 30-41s solo cold-chunk HOL lockouts.
        "SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS": os.environ.get(
            "PREFILL_MAX_BATCH_HOST_HIT_TOKENS",
            os.environ.get("SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS", "0"),
        ),
        # Opt-in deterministic waiting_queue HOL admission bypass (0 = off so
        # Raiden WSPT pull pump can be A/B validated independently; set to 4 to
        # let small fitting warm turns bypass a memory-blocked cold head).
        "SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS": os.environ.get(
            "PREFILL_HOL_BYPASS_MAX_SKIPS",
            os.environ.get("SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS", "0"),
        ),
        "SGLANG_TPU_PREFILL_HOL_BYPASS_HEAD_RATIO": os.environ.get(
            "PREFILL_HOL_BYPASS_HEAD_RATIO",
            os.environ.get("SGLANG_TPU_PREFILL_HOL_BYPASS_HEAD_RATIO", "0.25"),
        ),
        "SGLANG_TPU_PREFILL_HOL_BYPASS_SCAN_LIMIT": os.environ.get(
            "PREFILL_HOL_BYPASS_SCAN_LIMIT",
            os.environ.get("SGLANG_TPU_PREFILL_HOL_BYPASS_SCAN_LIMIT", "16"),
        ),
        "SGLANG_TPU_PP_RPA_GLOBAL_BKV": os.environ.get("PP_RPA_GLOBAL_BKV", "1024"),
        "SGLANG_TPU_PP_RPA_STREAMS_FUSED": os.environ.get(
            "SGLANG_TPU_PP_RPA_STREAMS_FUSED",
            os.environ.get("PP_RPA_STREAMS_FUSED", "0"),
        ),
        "SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM": os.environ.get(
            "SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM", "1"
        ),
        "SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE": os.environ.get(
            "CHUNK_INSERT_STRIDE", "16384"
        ),
        "SGLANG_TPU_RPA_EXP2_SOFTMAX": "1",
        "SGLANG_TPU_RPA_ONES_V": "1",
        "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
        "SGLANG_TPU_RPA_TRANSPOSED": "1",
    }
)
for _opt_prefill_env in (
    "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF",
    "SGLANG_TPU_PP_BUFFERED_SEND_DEPTH",
    "SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES",
    "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES",
    "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES",
    "SGLANG_TPU_PP_BUFFERED_EMPTY_SLOT_PACE_MS",
    "SGLANG_TPU_DRAM_OFFLOAD_PUSH_FULL_FREE_TOKENS",
    "SGLANG_TPU_DRAM_OFFLOAD_PUSH_SWA_FREE_WINDOWS",
    "SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT",
    "SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES",
    "SGLANG_TPU_PP_CHUNK_TARGET_MS",
    "SGLANG_TPU_PP_CHUNK_SPREAD",
    "SGLANG_TPU_PP_CHUNK_SLACK",
    "SGLANG_TPU_PP_SKIP_BUCKETS",
    "SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK",
    "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS",
    "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS",
    "SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION",
    "SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS",
    "SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS",
    "SGLANG_TPU_PREFILL_HOL_BYPASS_HEAD_RATIO",
    "SGLANG_TPU_PREFILL_HOL_BYPASS_SCAN_LIMIT",
):
    if os.environ.get(_opt_prefill_env):
        PREFILL_CONFIG["runtime_env"][_opt_prefill_env] = os.environ[_opt_prefill_env]
# Offload the expert-sorted lhs gather to SparseCore under the first w13 gemm,
# and keep DVFS pinned at P7 with fast-merge fallback off across both roles.
_prefill_env = PREFILL_CONFIG["runtime_env"]
_prefill_env["LIBTPU_INIT_ARGS"] = _merge_libtpu_flags(
    _prefill_env["LIBTPU_INIT_ARGS"],
    _SHARED_LIBTPU_EXTRA_FLAGS + ("--xla_tpu_offload_gather_to_sparsecore=true",),
)

_DECODE_MIN_BS = max(1, int(os.environ.get("DECODE_MIN_BS", "1")))
_DECODE_BS = sorted(
    {
        b
        for b in (
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            20,
            24,
            32,
            48,
            64,
        )
        if _DECODE_MIN_BS <= b <= DECODE_MAX_RUNNING
    }
    | {DECODE_MAX_RUNNING}
)
DECODE_CONFIG = deepcopy(TP8_CONFIG)
DECODE_CONFIG["server_args"].update(
    **_COMMON_ARGS,
    port=int(os.environ.get("DECODE_PORT", "30000")),
    disaggregation_mode="decode",
    disaggregation_decode_enable_radix_cache=True,
    session_id_header="X-Correlation-ID",
    hicache_size=DECODE_HICACHE_GB,
    hicache_swa_fraction=DECODE_HICACHE_SWA_FRACTION,
    max_running_requests=DECODE_MAX_RUNNING,
    torch_compile_max_bs=DECODE_MAX_RUNNING,
    tpu_compile_bs=_DECODE_BS,
    mem_fraction_static=float(os.environ.get("DECODE_MEM_FRACTION", "0.90")),
    swa_full_tokens_ratio=SWA_FULL_TOKENS_RATIO,
    scheduler_recv_interval=int(os.environ.get("DECODE_RECV_INTERVAL", "4")),
    disaggregation_decode_polling_interval=int(
        os.environ.get("DECODE_POLLING_INTERVAL", "4")
    ),
)
DECODE_CONFIG["runtime_env"].update(
    {
        **_COMMON_ENVS,
        "SGLANG_RAIDEN_HOST_POOL_GB": str(DECODE_RAIDEN_HOST_POOL_GB),
        "SGLANG_RAIDEN_MAX_BLOCKS": str(DECODE_RAIDEN_MAX_BLOCKS),
        "SGLANG_RAIDEN_PIPELINE_TRANSFER": "1",
        "SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE": "8",
        # Keep Raiden H2D pulls strictly serialized (1 worker, 1 inflight pull)
        # and synchronously WSPT-scheduled on PIPELINE_READY + Decode's 4-step
        # poll tick (PULL_PUMP_MS=0): avoids 500 Hz Chip-0 polling and continuous
        # DMA duty-cycle contention while interleaving 1-part warm rooms between
        # 64-page cold slices with page-scaled anti-starvation aging.
        "SGLANG_RAIDEN_PIPELINE_COORD_WORKERS": os.environ.get(
            "RAIDEN_PIPELINE_COORD_WORKERS",
            os.environ.get("SGLANG_RAIDEN_PIPELINE_COORD_WORKERS", "1"),
        ),
        "SGLANG_RAIDEN_PIPELINE_MAX_INFLIGHT_PULLS": os.environ.get(
            "SGLANG_RAIDEN_PIPELINE_MAX_INFLIGHT_PULLS", "1"
        ),
        "SGLANG_RAIDEN_PIPELINE_PULL_SCHEDULE": os.environ.get(
            "SGLANG_RAIDEN_PIPELINE_PULL_SCHEDULE", "wspt"
        ),
        "SGLANG_RAIDEN_PIPELINE_PULL_PUMP_MS": os.environ.get(
            "SGLANG_RAIDEN_PIPELINE_PULL_PUMP_MS", "0"
        ),
        "SGLANG_RAIDEN_PIPELINE_PULL_RPC_EQUIV_PAGES": os.environ.get(
            "SGLANG_RAIDEN_PIPELINE_PULL_RPC_EQUIV_PAGES", "64"
        ),
        "SGLANG_RAIDEN_PIPELINE_PULL_AGING_FACTOR": os.environ.get(
            "SGLANG_RAIDEN_PIPELINE_PULL_AGING_FACTOR", "4.0"
        ),
        "SGLANG_RAIDEN_PIPELINE_PULL_MIN_AGING_WAIT_S": os.environ.get(
            "SGLANG_RAIDEN_PIPELINE_PULL_MIN_AGING_WAIT_S", "1.5"
        ),
        "SGLANG_TPU_DRAM_OFFLOAD_DECODE_LANDING_CADENCE": os.environ.get(
            "SGLANG_TPU_DRAM_OFFLOAD_DECODE_LANDING_CADENCE", "64"
        ),
        # Two-lane 3-tier prealloc & admission pacing defaults: Lane C holds up
        # to 16 in-flight requests (6 DRAM-warm, 2 true-cold, hard_ratio=0.72 at
        # ratio=0.60), while 4 reserved Tier-0 bypass slots keep HBM-warm / short
        # turns flowing whenever Decode full_usage < 0.90 without flooding P0
        # handshakes or pinning Decode HBM at 86-89%.
        "SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP": os.environ.get(
            "SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP", "2"
        ),
        "SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ": os.environ.get(
            "SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ", "2000000"
        ),
        "SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC": os.environ.get(
            "SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC", "16"
        ),
        "SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS": os.environ.get(
            "SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS", "4"
        ),
        "SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST": os.environ.get(
            "SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST", "1"
        ),
        "SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC": os.environ.get(
            "SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC", "2"
        ),
        "SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC": os.environ.get(
            "SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC", "6"
        ),
        "SGLANG_TPU_DECODE_MAX_PREALLOC_PER_STEP": os.environ.get(
            "SGLANG_TPU_DECODE_MAX_PREALLOC_PER_STEP", "2"
        ),
        # Default 0 (disabled): v12.12 showed capping/staggering preallocs
        # inflated move_preallocated/move_transferred on D2 while settle_offers
        # phase-stagger already runs unconditionally in dram_offload_hooks.
        "SGLANG_TPU_DECODE_MAX_HEAVY_PREALLOC_PER_STEP": os.environ.get(
            "SGLANG_TPU_DECODE_MAX_HEAVY_PREALLOC_PER_STEP", "0"
        ),
        "SGLANG_TPU_DECODE_STAGGER_PREALLOC": os.environ.get(
            "SGLANG_TPU_DECODE_STAGGER_PREALLOC", "0"
        ),
        "SGLANG_TPU_DECODE_MAX_PREALLOC_HBM_RATIO": os.environ.get(
            "SGLANG_TPU_DECODE_MAX_PREALLOC_HBM_RATIO", "0.60"
        ),
        "SGLANG_TPU_DECODE_PREALLOC_MAX_FULL_USAGE": os.environ.get(
            "SGLANG_TPU_DECODE_PREALLOC_MAX_FULL_USAGE", "0.85"
        ),
        "SGLANG_TPU_DECODE_STALL_LOG_MS": os.environ.get(
            "SGLANG_TPU_DECODE_STALL_LOG_MS", "50"
        ),
        "SGLANG_DISAGGREGATION_POLL_CHECK_COUNT": os.environ.get(
            "DISAGGREGATION_POLL_CHECK_COUNT", "0"
        ),
        "SGLANG_INIT_NEW_TOKEN_RATIO": "1.0",
        "SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR": "1.0",
        "SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION": os.environ.get(
            "CLIP_MAX_NEW_TOKENS_ESTIMATION", "8"
        ),
        "SGLANG_SET_CPU_AFFINITY": os.environ.get("SGLANG_SET_CPU_AFFINITY", "1"),
        "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": os.environ.get(
            "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING", "1"
        ),
        "SGLANG_TPU_ALLOC_DECODE_FAST_PATH": os.environ.get(
            "SGLANG_TPU_ALLOC_DECODE_FAST_PATH", "1"
        ),
        "SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER": os.environ.get(
            "SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER", "1"
        ),
        "SGLANG_TPU_SPLIT_EXEC_DIRECT_CALL": os.environ.get(
            "SGLANG_TPU_SPLIT_EXEC_DIRECT_CALL", "1"
        ),
        "SGLANG_TPU_DYNAMO_PARAMS_AS_GRAPH_ATTRS": os.environ.get(
            "SGLANG_TPU_DYNAMO_PARAMS_AS_GRAPH_ATTRS", "2"
        ),
        "SGLANG_TPU_MUSE_MEGAKERNEL": "1",
        "SGLANG_TPU_MUSE_MK_OPT": "1",
        "SGLANG_TPU_MUSE_MK_QBLOCK": os.environ.get("MUSE_MK_QBLOCK", "256"),
        "SGLANG_TPU_MUSE_MK_EXPERT_GROUP": os.environ.get("MUSE_MK_EXPERT_GROUP", "15"),
        "SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS": "512",
        "SGLANG_TPU_MK_SAL_FP8_DOT": os.environ.get("MUSE_MK_SAL_FP8_DOT", "2"),
        "SGLANG_TPU_MK_FOLD_ATTN_SCALE": "1",
        "SGLANG_TPU_MUSE_MK_ATTN_COL_MASK": "1",
        "SGLANG_TPU_MUSE_MK_MAX_ROWS": str(max(256, DECODE_MAX_RUNNING * VERIFY_WIDTH)),
        "SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER": "1",
        "SGLANG_TPU_DECODE_SKIP_GUARD_EVAL": "1",
        "SGLANG_TPU_ALLOW_SPEC_RECOMPILE": "0",
        "SGLANG_TPU_DFLASH2_MEGAKERNEL": "1",
        "SGLANG_TPU_DFLASH2_MK_WEIGHT_DTYPE": os.environ.get(
            "DFLASH2_MK_WEIGHT_DTYPE", "fp8"
        ),
        "SGLANG_TPU_DFLASH2_MK_TARGET_LM_DTYPE": os.environ.get(
            "DFLASH2_MK_TARGET_LM_DTYPE", "fp8"
        ),
    }
)
for _opt_env in (
    "SGLANG_TPU_DECODE_STALL_LOG_MS",
    "SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP",
    "SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ",
    "SGLANG_TPU_DECODE_SIGMA_SEQ_BACKFILL_SKIPS",
    "SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC",
    "SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS",
    "SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST",
    "SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC",
    "SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC",
    "SGLANG_TPU_DECODE_MAX_PREALLOC_PER_STEP",
    "SGLANG_TPU_DECODE_MAX_HEAVY_PREALLOC_PER_STEP",
    "SGLANG_TPU_DECODE_STAGGER_PREALLOC",
    "SGLANG_TPU_DECODE_DEFER_PREALLOC",
    "SGLANG_TPU_DECODE_MAX_PREALLOC_HBM_RATIO",
    "SGLANG_TPU_DECODE_PREALLOC_MAX_FULL_USAGE",
    "SGLANG_RAIDEN_PIPELINE_MAX_INFLIGHT_PULLS",
    "SGLANG_RAIDEN_PIPELINE_PULL_SCHEDULE",
    "SGLANG_RAIDEN_PIPELINE_PULL_PUMP_MS",
    "SGLANG_RAIDEN_PIPELINE_PULL_RPC_EQUIV_PAGES",
    "SGLANG_RAIDEN_PIPELINE_PULL_AGING_FACTOR",
    "SGLANG_RAIDEN_PIPELINE_PULL_MIN_AGING_WAIT_S",
    "SGLANG_TPU_DECODE_OFFER_UNPIN_CADENCE",
    "SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT",
    "SGLANG_TPU_DRAM_OFFLOAD_DECODE_LANDING_CADENCE",
    "SGLANG_SCHEDULER_MAX_RECV_PER_POLL",
    "SGLANG_OPT_SCHEDULER_SHM_SYNC",
    "SGLANG_SET_CPU_AFFINITY",
    "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING",
    "SGLANG_TPU_MUSE_MK_DEV_TILED_VY2_BUDGET_MIB",
    "SGLANG_TPU_MUSE_MK_DEV_PAIR_AG_RELAY",
    "SGLANG_TPU_MUSE_MK_SWA_WINDOW_TABLE",
    "SGLANG_TPU_MUSE_MK_DEV_ATTN_FP8_QK",
):
    if os.environ.get(_opt_env):
        DECODE_CONFIG["runtime_env"][_opt_env] = os.environ[_opt_env]
_decode_env = DECODE_CONFIG["runtime_env"]
_decode_env["LIBTPU_INIT_ARGS"] = _merge_libtpu_flags(
    _decode_env["LIBTPU_INIT_ARGS"],
    _SHARED_LIBTPU_EXTRA_FLAGS,
)
if os.environ.get("SGLANG_SIMULATE_ACC_LEN"):
    DECODE_CONFIG["runtime_env"]["SGLANG_SIMULATE_ACC_LEN"] = os.environ[
        "SGLANG_SIMULATE_ACC_LEN"
    ]
    DECODE_CONFIG["runtime_env"]["SGLANG_SIMULATE_ACC_METHOD"] = os.environ.get(
        "SGLANG_SIMULATE_ACC_METHOD", "match-expected"
    )
    DECODE_CONFIG["runtime_env"]["SGLANG_SIMULATE_ACC_TOKEN_MODE"] = os.environ.get(
        "SGLANG_SIMULATE_ACC_TOKEN_MODE", "real-draft-token"
    )
