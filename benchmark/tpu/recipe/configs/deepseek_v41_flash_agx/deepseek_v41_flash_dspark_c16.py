"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 16 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c16.py

deepseek_v41_flash_dspark_agentx.py (128 running requests, 16 per rank) with
compile batch sizes from 1 and 2048-token prefill chunks per rank.

Why: at c16 a rank holds ~2 requests on average, so the inherited [8, 16, 32,
64] buckets padded most verify/draft steps to bs 8. KV capacity is unchanged;
boot compiles the extra buckets.

Chunked prefill 2048 tokens per rank (16384 global, max_prefill_tokens to match;
the 2048 token bucket is already compiled): fewer prefill steps per prompt,
which shortens TTFT.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    CONFIG as _AGENTX,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = deepcopy(_AGENTX)
CONFIG["server_args"].update(
    {
        "tpu_compile_bs": [1, 2, 4, 8, 16, 32, 64],
        "chunked_prefill_size": 16384,
        "max_prefill_tokens": 16384,
        # 48 decode rounds after each prefill step (the DSpark base runs 4): the
        # slowest users' decode is interrupted less often, at the cost of TTFT.
        "prefill_decode_interval": 48,
    }
)
# libtpu flags (as at c4/c256): XLA sorts on SparseCore,
# async all-to-all, no deduplicated calls. Replaces the inherited string: the
# flags are part of the compile-cache key.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
)

# Fused EP push dispatch (K512 push build, K512 dispatch_ahead 25)
# with push's in-kernel remote DMAs allowed.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
)
# Latency-hiding scheduler (same flag as the c256 recipe).
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
# K32Z experts (the checkpoint's FP4 codes and per-32 scales, lossless) on the
# K512 push path; overrides the AgentX base's K512.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_EXPERT_FORMAT"] = "k32z"

# Host-path keys (per-c, not universal; see the universal file): scheduler
# ingress under DP attention as a control-broadcast handshake through shared memory
# + one-poll idle drain check; direct_compile launches through torch_tpu's pre-bound
# runner (same executable and outputs).
CONFIG["runtime_env"]["SGLANG_TPU_INGRESS_SHM"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER"] = "1"

# Shared env set (deepseek_v41_flash_dspark_universal.py), with two keys excepted below.
# The shared set includes the Rust TreeCore with REQUIRED=1 and the extension path in
# the TPU image: on an older image this recipe fails at startup unless the .so is staged
# in the payload and _EXTENSION overridden to /payload/<file>.
_C16_PUBLISH_REASON = (
    "not used at this concurrency, together with the other SWA publication key"
)
# Visit-balanced fused-EP expert layout (c128's packaged JSON, gate routing): 40 MoE layers
# placed on ep ranks 0-7. c4, c32 and c128 run their own placements.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_c128_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"

apply_universal(
    CONFIG,
    name="c16",
    except_={
        "SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL": _C16_PUBLISH_REASON,
        "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": _C16_PUBLISH_REASON,
        "SGLANG_TPU_SPEC_IDLE_INPUT_CACHE": "the idle-step input cache is not used at this concurrency",
    },
)

# Prefill order: shortest-prefill-first with aging 1.0 and up to 4 new requests
# per prefill step; each rank's waiting prompts and its chunked prompt are ranked
# by uncached tokens left (SRPT), so a short prompt runs before a long chunked
# prefill on the same rank, which keeps its KV and resumes. A displaced chunked
# prompt returns in the same pass when no launched step carries it (auto
# release); the key ages with a 30 s time constant, and a prompt waiting over
# 120 s is no longer displaced. SRPT refuses SGLANG_DP_ATTN_WORK_CAP, which c16
# does not set. Set after apply_universal, so the SPF-coupled keys stay off: c16
# runs this set as measured (under SRPT the SPF hold-back is bypassed anyway).
CONFIG["server_args"]["prefill_max_requests"] = 4
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 1.0
CONFIG["runtime_env"]["SGLANG_PREFILL_SPF"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE"] = "auto"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_AGED_KEY_TAU_S"] = "30"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_AGE_GUARD_S"] = "120"

# Combined c16 set (c16 only): device kernels, absmax reuse, router tile, small host changes
# + the launch-prep cut / extend stage and sample cuts +
# native launch path (MLP-sync caches, compiled tail, slot table, compiled device rows,
# compiled Engram stage) + KV handback lean / direct prefix cache + skip dead DP uploads /
# draft emits verify tokens / Engram stage in verify.
CONFIG["runtime_env"].update(
    {
        "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE": "1",
        "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS": "1",
        "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN": "1",
        "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP": "1",
        "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
        "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
        "SGLANG_TPU_DSV41_CSA2_PADDING_DMA": "1",
        "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM": "1",
        "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE": "1",
        "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
        "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS": "1",
        "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "1",
        "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "1",
        "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT": "1",
        "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
        "SGLANG_TPU_DSV41_HOST_PAD_PREP": "1",
        "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT": "1",
        "SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS": "1",
        "SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE": "1",
        "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": "1",
        "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE": "1",
        "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE": "1",
        "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
        "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
    }
)

# Exact keys from c32. EAGER_INT32_INPUTS needs RELAY_PAD. SWA_PUBLISH_PLAN, PUBLISH_CLAMP_PREFILL and SWA_SC_PACK
# stay off at c16.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_MLP_SYNC_PYINTS": "1",
        "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": "1",
        "SGLANG_TPU_DSV41_PACKED_RESULT_D2H": "1",
        "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": "1",
        "SGLANG_TPU_DSV41_RELAY_PAD": "1",
        "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
        "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
        "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT": "1",
        "SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD": "1",
        "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT": "1",
        "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD": "1",
        "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "33",
        "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER": "1",
        "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
        "SGLANG_TPU_RAW_CHUNK_BILLING": "1",
    }
)
# Exact keys from c4 / c32.
for _key in (
    "SGLANG_TPU_DSV41_FREEZE_ENV_READS",
    "SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL",
    "SGLANG_TPU_DSV41_EMBED_ROWS",
    "SGLANG_TPU_DSV41_EMBED_ROWS_CHECK",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD",
    "SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR",
):
    CONFIG["runtime_env"][_key] = "1"
# Relay at step start, cached DP device counts, flat qb_rope pair, o-proj wo_b chunks, push w1 trim and SparseCore top-k
# row groups.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_RELAY_AT_STEP_START": "1",
        "SGLANG_TPU_DP_DEVICE_COUNTS_CACHE": "1",
        "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT": "1",
        "SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS": "4",
        "SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM": "1",
        "SGLANG_TPU_SCTOPK_ROW_GROUPS": "16",
    }
)
# Exact keys shared with c4.
for _key in ("SGLANG_TPU_DSV41_ACCEPT_IN_WRITER",):
    CONFIG["runtime_env"][_key] = "1"
# Small-batch push schedule up to 16 rows + combine SMEM budget + FP8 vocab head + FP8 Markov head + Engram column
# parallel + draft fused o-proj.
_C16_SMALL_BATCH_KEYS = {
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG": "16",
    "SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET": "589824",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": "1",
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
    "SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
}
CONFIG["runtime_env"].update(_C16_SMALL_BATCH_KEYS)
# Residual alias + Markov row all-gather + drop the bf16 vocab head copy. SYNC_DRAFT_TAIL_D2H is left out: it is inert
# without a KV free fence (no HiCache / PD).
_C16_HEAD_MEMORY_KEYS = {
    "SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS": "1",
    "SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16": "1",
}
CONFIG["runtime_env"].update(_C16_HEAD_MEMORY_KEYS)
