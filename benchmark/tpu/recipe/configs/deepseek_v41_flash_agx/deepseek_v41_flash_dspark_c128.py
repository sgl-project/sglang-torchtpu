"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 128 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c128.py

deepseek_v41_flash_dspark_agentx.py with max_running_requests 384 (48 per rank).

Why 48 per rank: session-affinity routing makes ranks uneven, and the busiest
rank can carry well above the average of 16 per rank at c128; the base cap of 16
would queue sessions on it.

Capacity, computed (the boot log checks it on hardware):
- KV pool: ~20.2M tokens per rank at mem_fraction_static 0.83 and 16 requests
  per rank. The request-scaled SWA
  windows, draft ring and state come out of the same budget, ~640 MiB more per
  rank at 48 requests, so the pool shrinks by a few percent. 48 requests x
  ~140k average context is 6.7M (33%).
- Compile buckets: tpu_compile_bs [8, 16, 32, 64] covers 48 per rank; no new
  compile shapes.
- HBM: the bs 64 programs are compiled at the base cap too, so 48 per rank adds
  only the request-scaled buffers above.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    with_max_running_requests,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = with_max_running_requests(384)
# 12 decode rounds after each prefill step (the DSpark base runs 4): the slowest users'
# decode is interrupted less often, at the cost of TTFT.
CONFIG["server_args"]["prefill_decode_interval"] = 12
# Visit-balanced fused-EP expert layout (packaged JSON, gate routing).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_c128_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"
# The mHC + q/kv epilogue (MHC_QA_EPILOGUE) on seams of <= 96 rows (128-row seams take the shifted mHC kernel).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_MHC_GBLITE_MAX_ROWS"] = "96"
# libtpu flags (as at c4/c16/c32/c64/c256): XLA sorts on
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

# c128 config: the c256 env lines + fused-EP live rows + the MXFP4 Engram json override +
# mixed chunked prefill. The env lines and the json override are the shared env set
# (deepseek_v41_flash_dspark_universal.py), except the keys below. Needs the Rust
# TreeCore extension in the image (or a staged .so + /payload override).
# QB_ROPE_SMALL_ROWS and MHC_SIX_ROWS run but do not engage at c128 (no 6-24-row seams).
# SPF before the shared set so its SPF-coupled keys follow (universal SPF_COUPLED_RUNTIME_ENV).
CONFIG["runtime_env"]["SGLANG_PREFILL_SPF"] = "1"
apply_universal(
    CONFIG,
    name="c128",
    except_={
        "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": ("not used at this concurrency"),
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": (
            "inert at c128: the 16,32 pad buckets sit below every c128 decode t_local"
        ),
        "SGLANG_TPU_EAGER_MODE": (
            "c128 keeps the eager ops unfused and runs SGLANG_TPU_DSV41_FUSED_ID_CLAMP for the id clamp instead"
        ),
    },
)
# Mixed chunked prefill (set after the shared set to keep the server argv order).
CONFIG["server_args"]["enable_mixed_chunk"] = True
# c128 additions, step 1: universal keys the other per-c recipes already run, the c256 recipe's device items, the
# SPF trio with admission reserve, raw chunk billing, and the Engram spread pad.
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
    "SGLANG_TPU_DSV41_IDX_EVEN_ROWS",
    "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT",
    "SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8",
    "SGLANG_TPU_RAW_CHUNK_BILLING",
    "SGLANG_TPU_SPF_HOLDBACK_FIX",
    "SGLANG_TPU_SPF_ADMISSION_RESERVE",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD",
):
    CONFIG["runtime_env"][_key] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS"] = "96"
CONFIG["runtime_env"]["SGLANG_TPU_SCTOPK_ROW_GROUPS"] = "16"
CONFIG["server_args"]["prefill_max_requests"] = 4
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 1.0
# c128 additions, step 2: host-path keys that run under mixed chunk, Markov step-major and the decode VMEM
# seam; PUSH_SPLIT_EXCHANGE and SHIFTED_MHC_MIN_ROWS leave the universal exception list above. All bitwise or
# placement-only.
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
    "SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR",
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM",
):
    CONFIG["runtime_env"][_key] = "1"
# c128 additions, step 3: FP8 vocab + Markov heads (BF16 head dropped, which frees HBM for the KV pool; lossy),
# Markov live rows, and in-batch prefix trim.
for _key in (
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16",
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD",
    "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS",
):
    CONFIG["runtime_env"][_key] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_INBATCH_PREFIX_TRIM"] = "2"
# c128 additions, step 4: held priority-pass matches (SPF passes reuse the held match instead of re-walking the
# waiting prompts in the Rust tree core) and fused qb_rope at the 48-row bucket (not bitwise).
# (Held priority-pass matches: in the universal SPF-coupled set.)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_48"] = "1"
# c128 additions, step 5: shortest-remaining-first prefill (SRPT, two_pass release, age guard 120 s) +
# prefill-decode interval keyed on the global live decoder count (PDI_LIVE threshold 38; high / low below) +
# fused-EP W1 trim + scheduler_recv_interval 8.
for _key in (
    "SGLANG_TPU_SRPT_PREFILL",
    "SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM",
):
    CONFIG["runtime_env"][_key] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE"] = "two_pass"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_AGE_GUARD_S"] = "120"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_THRESHOLD"] = "38"
# PDI_LIVE high 20, low 12: more decode-only rounds per prefill step, trading TTFT for interactivity.
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HIGH"] = "20"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_LOW"] = "12"
CONFIG["server_args"]["scheduler_recv_interval"] = 8
# Aged SRPT key (tau 30 s), prefill-decode-interval hysteresis 3, multi-tokenizer workers with parallel prompt encode.
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_AGED_KEY_TAU_S"] = "30"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HYSTERESIS"] = "3"
CONFIG["runtime_env"]["RAYON_NUM_THREADS"] = "8"
CONFIG["runtime_env"]["TOKENIZERS_PARALLELISM"] = "true"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE"] = "1"
CONFIG["server_args"]["tokenizer_worker_num"] = 4
# Exact Markov FP8 pre-gather + all_gather row exchange (engages at per-rank decode buckets >= 16).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER"] = "1"

# Host keys + compiled keys. Not ROUTER_1024_ROW_TILE, not QB_ROPE_CHIP_SPLIT.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DP_DEVICE_COUNTS_CACHE": "1",
        "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
        "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
        "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
        "SGLANG_TPU_DSV41_EMBED_ROWS": "1",
        "SGLANG_TPU_DSV41_EMBED_ROWS_CHECK": "1",
        "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": "1",
        "SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS": "4",
        "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD": "1",
        "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": "1",
        "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE": "1",
        "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE": "1",
        "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER": "1",
        "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
        "SGLANG_TPU_SYNC_DRAFT_TAIL_D2H": "1",
    }
)
# Exact keys shared with c4. ACCEPT_IN_WRITER needs PACKED_RESULT_D2H (set above). c256 keeps these off.
for _key in (
    "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS",
    "SGLANG_TPU_DSV41_ACCEPT_IN_WRITER",
    "SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE",
    "SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN",
):
    CONFIG["runtime_env"][_key] = "1"
# Small-batch push schedule + draft fused o-proj (same values as c64). SMALL_RUNG builds the 16-row schedule for the
# push_tokens 40 / 48 decode programs (bs <= 8); larger buckets keep the default ladder. DRAFT_FUSED_OPROJ is lossy
# (wo_a per-channel FP8).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG"] = "16"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ"] = "1"
# Fresh [bs] relay rows for the FutureMap stores (mixed chunk runs without RELAY_PAD): avoids the serving-time
# index_copy_as_strided compiles.
CONFIG["runtime_env"]["SGLANG_TPU_SPEC_FRESH_RELAY_ROWS"] = "1"
