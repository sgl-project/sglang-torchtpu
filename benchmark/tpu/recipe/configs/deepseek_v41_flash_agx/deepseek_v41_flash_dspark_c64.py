"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 64 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c64.py

deepseek_v41_flash_dspark_agentx.py with max_running_requests 256 (32 per rank).

Why 32 per rank: session-affinity routing pins each conversation and its
subagents to one rank, so ranks are uneven. At c64 (8 per rank on average) the
busiest rank can exceed the base cap of 16, so the base would queue sessions on
the busy ranks.

Capacity, computed (the boot log checks it on hardware):
- KV pool: ~20.2M tokens per rank at mem_fraction_static 0.83 and 16 requests
  per rank. The request-scaled SWA
  windows, draft ring and state come out of the same budget, ~320 MiB more per
  rank at 32 requests, so the pool shrinks by a few percent. 32 requests x
  ~140k average context is 4.5M (22%).
- Compile buckets: tpu_compile_bs [1, 2, 4, 8, 16, 32, 64] (per-c line below)
  covers 32 per rank; the small buckets are the ones c4/c16/c32 already run.
- HBM: the bs 64 programs are compiled at the base cap too, so 32 per rank adds
  only the request-scaled buffers above.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    with_max_running_requests,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = with_max_running_requests(256)
# 8 decode rounds after each prefill step (the DSpark base runs 4), and at most one
# new request per prefill step; raised to 32 rounds: the slowest users' decode is
# interrupted less often, at the cost of TTFT.
CONFIG["server_args"]["prefill_decode_interval"] = 32
# TTFT: shortest-prefill-first (SPF) with aging 1.0, up to 4 new requests and
# 16384-token chunks per prefill step.
# SPF also turns on the SPF-coupled hold-back fix (universal).
CONFIG["server_args"]["prefill_max_requests"] = 4
CONFIG["server_args"]["chunked_prefill_size"] = 16384
CONFIG["server_args"]["max_prefill_tokens"] = 16384
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 1.0
CONFIG["runtime_env"]["SGLANG_PREFILL_SPF"] = "1"
# libtpu flags (as at c4/c16/c256): XLA sorts on
# SparseCore, async all-to-all, no deduplicated calls. Replaces the inherited
# string: the flags are part of the compile-cache key.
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
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
# K32Z experts (the checkpoint's FP4 codes and per-32 scales, lossless) on the
# K512 push path; overrides the AgentX base's K512.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_EXPERT_FORMAT"] = "k32z"
# Latency-hiding scheduler (same flag as the c256 recipe).
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)

# Shared env set (deepseek_v41_flash_dspark_universal.py); c64 runs all of it except
# EAGER_MODE. Needs the Rust TreeCore extension in the image (or a staged .so +
# /payload override).
# Decode buckets from 1 (per-c; c4/c16/c32 run the same list): lightly loaded ranks
# stop padding verify rows up to bs 8. MHC_SIX_ROWS / QB_ROPE_SMALL_ROWS engage only
# with these buckets.
CONFIG["server_args"]["tpu_compile_bs"] = [1, 2, 4, 8, 16, 32, 64]
# Visit-balanced fused-EP expert layout (c128's packaged JSON, gate routing): 40 MoE layers
# placed on ep ranks 0-7.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_c128_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"

apply_universal(
    CONFIG,
    name="c64",
    except_={
        "SGLANG_TPU_SPEC_IDLE_INPUT_CACHE": "the idle-step input cache is not used at this concurrency",
        "SGLANG_TPU_EAGER_MODE": (
            "c64 keeps the eager host ops unfused (and so runs neither LAUNCH_PREP_CUT nor"
            " HOST_PAD_PREP, which need DEFER_AND_FUSE)"
        ),
    },
)
# c64 additions, step 1: universal keys the other per-c recipes already run, CSA2 live rows, TILE8, Markov
# step-major, admission reserve, and the Engram spread pad.
for _key in (
    "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE",
    "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS",
    "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP",
    "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE",
    "SGLANG_TPU_DSV41_CSA2_PADDING_DMA",
    "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS",
    "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE",
    "SGLANG_TPU_SPEC_HOST_INPUT_MEMO",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE",
    "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT",
    "SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8",
    "SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD",
    "SGLANG_TPU_SPF_ADMISSION_RESERVE",
):
    CONFIG["runtime_env"][_key] = "1"
# c64 additions, step 2: host-path keys, relay pad (no mixed chunk here), and o-proj pair rows 96. All bitwise.
# EAGER_MODE=DEFER_AND_FUSE stays off, and with it LAUNCH_PREP_CUT / HOST_PAD_PREP, which need it.
for _key in (
    "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE",
    "SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER",
    "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN",
    "SGLANG_TPU_INGRESS_SHM",
    "SGLANG_TPU_DSV41_MLP_SYNC_PYINTS",
    "SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL",
    "SGLANG_TPU_DSV41_FREEZE_ENV_READS",
    "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK",
    "SGLANG_TPU_DSV41_STEP_START_ROWS",
    "SGLANG_TPU_DSV41_PACKED_RESULT_D2H",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED",
    "SGLANG_TPU_DSV41_RELAY_PAD",
    "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY",
    "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS",
):
    CONFIG["runtime_env"][_key] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS"] = "96"
# c64 additions, step 3: held priority-pass matches, FP8 vocab + Markov heads (BF16 head dropped), in-batch prefix
# trim, and fused qb_rope at the 48-row bucket (not bitwise).
# (Held priority-pass matches: in the universal SPF-coupled set.)
for _key in (
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16",
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD",
    "SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_48",
):
    CONFIG["runtime_env"][_key] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_INBATCH_PREFIX_TRIM"] = "2"
# c64 additions, step 4: c128's exact device keys and its scheduling route. Device keys are bitwise or
# same-selection; mixed chunk and raw chunk billing stay off, so RELAY_PAD and EAGER_INT32_INPUTS stay on.
for _key in (
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM",
    "SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM",
    "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS",
    "SGLANG_TPU_DSV41_IDX_EVEN_ROWS",
    "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER",
    "SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER",
):
    CONFIG["runtime_env"][_key] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SCTOPK_ROW_GROUPS"] = "16"
# SRPT prefill (two-pass release, aged key 30 s, hard age guard 120 s), as c128.
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE"] = "two_pass"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_AGED_KEY_TAU_S"] = "30"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_AGE_GUARD_S"] = "120"
# pdi keyed on the global live decoder count: 44 decode-only rounds at >= 20 live, else 26, hysteresis 3 (pdi 32 stays
# the static fallback).
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_THRESHOLD"] = "20"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HIGH"] = "44"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_LOW"] = "26"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HYSTERESIS"] = "3"
# c64 additions, step 5: exact keys shared with c4 + parallel prompt encoding (host tokenizer workers).
for _key in (
    "SGLANG_TPU_DSV41_ACCEPT_IN_WRITER",
    "SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE",
):
    CONFIG["runtime_env"][_key] = "1"
CONFIG["runtime_env"]["TOKENIZERS_PARALLELISM"] = "true"
CONFIG["runtime_env"]["RAYON_NUM_THREADS"] = "8"
CONFIG["server_args"]["scheduler_recv_interval"] = 8
CONFIG["server_args"]["tokenizer_worker_num"] = 4
# c64 additions, step 6: c32's exact small-bucket keys + c128/c256 host keys + the combine SMEM budget. All exact
# relative to step 5. Groups (for bisecting): host | qb_rope | SC-pack (+ CSA2 exact rows) | other device | SMEM budget.
for _key in (
    # host
    "SGLANG_TPU_DP_DEVICE_COUNTS_CACHE",
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE",
    "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE",
    "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE",
    "SGLANG_TPU_DSV41_RELAY_AT_STEP_START",
    # qb_rope chip-pair family
    "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD",
    "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE",
    # SWA SparseCore pack trio + exact-row CSA2 gather
    "SGLANG_TPU_DSV41_SWA_SC_PACK",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED",
    "SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN",
    "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS",
    # other device
    "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS",
    "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER",
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS",
    "SGLANG_TPU_DSV41_EMBED_ROWS",
    "SGLANG_TPU_DSV41_EMBED_ROWS_CHECK",
    "SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD",
):
    CONFIG["runtime_env"][_key] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS"] = "4"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS"] = "33"
# Combine SMEM budget: the 2048-token combine with folded scales (514.5 KB of SMEM) stays on the primary _fs_add
# build, ~40 KB under the SMEM limit.
CONFIG["runtime_env"]["SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET"] = "589824"
# c64 additions, step 7: c16's small-batch push schedule + draft fused o-proj (c64 already runs the combine SMEM
# budget and both FP8 heads) plus two small exact changes. Every c64 decode step is <= 64 rows per rank, so the
# small-batch schedule covers the small decode pushes; the draft o-proj runs every step (chip pair when ranks run the
# same rows). DRAFT_FUSED_OPROJ is not bitwise (wo_a per-channel FP8).
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG": "16",
        "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
        "SGLANG_TPU_RAW_CHUNK_BILLING": "1",
        "SGLANG_TPU_SYNC_DRAFT_TAIL_D2H": "1",
    }
)
