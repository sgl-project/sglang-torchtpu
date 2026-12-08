"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 4 on DP8 (one tpu7x-8 host; the previous c4 recipe).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c4_dp8.py

deepseek_v41_flash_dspark_agentx.py (128 running requests, 16 per rank) with
three low-concurrency settings:

- prefill_decode_interval 64 (min_bs 0): under attention DP any rank's extend arms the interval on every rank, so
  chunks wait 64 decode rounds while any rank decodes.
- tpu_compile_bs from 1 (inherited [8, 16, 32, 64]): a rank holds at most ~2
  requests at c4, so every verify/draft step padded to bs 8 (48 rows per rank).
- chunked prefill 2048 tokens per rank (16384 global, max_prefill_tokens to
  match; the 2048 token bucket is already compiled).

Shared compile owners from a trace-cost profile
(sglang_tpu/compilation/cost_profiles/dsv41_flash_c4.json, built with
`python -m sglang_tpu.compilation.shared_compile_cost` from c4 startup logs): the
heavy 2048-token forwards are spread, and graphs sharing kernel shapes stay on one
rank. A missing or stale profile falls back to round-robin.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    CONFIG as _AGENTX,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = deepcopy(_AGENTX)
CONFIG["runtime_env"]["SGLANG_TPU_SHARED_COMPILE_COST_PROFILE"] = "dsv41_flash_c4.json"
CONFIG["server_args"].update(
    {
        # prefill_decode_interval 64: part of the combined c4 set below.
        "prefill_decode_interval": 64,
        "tpu_compile_bs": [1, 2, 4, 8, 16, 32, 64],
        "chunked_prefill_size": 16384,
        "max_prefill_tokens": 16384,
    }
)
# libtpu flags: XLA sorts on SparseCore (the indexer's
# candidate sorts run async beside TensorCore work), async all-to-all, and no
# deduplicated calls (no per-layer code reloads). Replaces the inherited string:
# the flags are part of the compile-cache key.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
    # Push dispatch's in-kernel remote DMAs (below).
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
)
# Fused EP push dispatch (K512 push build: decode combine, pair kernels, one-hot scale
# slab; K512 dispatch_ahead 25).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
# libtpu latency-hiding scheduler (as in the c256 recipe); changes compile caches.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)

# Host-path keys (per-c, not universal; see the universal file): scheduler
# ingress under DP attention as a control-broadcast handshake through shared memory
# + one-poll idle drain check; direct_compile launches through torch_tpu's pre-bound
# runner (same executable and outputs).
CONFIG["runtime_env"]["SGLANG_TPU_INGRESS_SHM"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER"] = "1"

# Shared env set (deepseek_v41_flash_dspark_universal.py), minus what c4 does not run.
# The shared set includes the Rust TreeCore with REQUIRED=1 and the extension path in
# the TPU image: on an older image this recipe fails at startup unless the .so is staged
# in the payload and _EXTENSION overridden to /payload/<file>.
apply_universal(
    CONFIG,
    name="c4",
    except_={
        "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": (
            "c4 gathers the Engram HBM rows through XLA's SparseCore gather offload instead"
            " (the libtpu flag change below)"
        ),
    },
)

# Combined c4 set, with prefill_decode_interval 64 (above). Each switch is default-off
# and exact unless noted; c4 only.
_C4_SET = {
    # device kernels and small host changes
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
    "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
    "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
    "SGLANG_TPU_DSV41_CSA2_PADDING_DMA": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS": "1",
    "SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP": "1",
    "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE": "1",
    "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
    "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS": "1",
    "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
    # host launch path
    "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT": "1",
    "SGLANG_TPU_DSV41_HOST_PAD_PREP": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "1",
    "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": "1",
    "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT": "1",  # changes sampling numerics
    "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN": "1",
    "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE": "1",
    # host trims after the launch path
    "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": "1",
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "1",
    # c4 additions, step 8 (FP8 vocab head and Engram column parallel change numerics; the drafter changes are
    # lossless).
    "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": "1",
    "SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL": "1",
    "SGLANG_TPU_DSV41_MLP_SYNC_PYINTS": "1",
    "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": "1",
    # c4 additions, step 9: BAKE_SMALL_CONSTANTS is target-only.
    "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
    "SGLANG_TPU_DSV41_PACKED_RESULT_D2H": "1",
    "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "33",
    # c4 additions, step 10: RELAY_PAD needs VERIFY_INPUT_PACK.
    "SGLANG_TPU_DSV41_RELAY_PAD": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
    # c4 additions, step 12 (all bitwise / exact): EAGER_INT32_INPUTS needs RELAY_PAD (above); SWA_SC_PACK
    # needs SWA_PUBLISH_PLAN.
    "SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK": "1",
    "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER": "1",
    "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
    # c4 additions, step 13 (all exact): QB_ROPE_PAIR_FUSED needs QB_ROPE_CHIP_SPLIT + QB_ROPE_RESIDENT_HEAD
    # (above); EMBED_ROWS_CHECK is a one-time load check (no serving cost).
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED": "1",
    "SGLANG_TPU_DSV41_EMBED_ROWS": "1",
    "SGLANG_TPU_DSV41_EMBED_ROWS_CHECK": "1",
    # c4 additions, step 14: MARKOV_FP8_HEAD needs VOCAB_PARALLEL_FP8 (above); DRAFT_QB_ROPE needs
    # QB_ROPE_CHIP_SPLIT + QB_ROPE_PAIR_FUSED (above). All exact except the FP8 draft head.
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
    "SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD": "1",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE": "1",
    # SparseCore gather offload (c4 only): Engram HBM gather through XLA's
    # SparseCore offload instead of the explicit SC gather. The explicit gather
    # (SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER, default off) is a universal exception
    # above, so it stays unset here.
}
CONFIG["runtime_env"].update(_C4_SET)
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = CONFIG["runtime_env"][
    "LIBTPU_INIT_ARGS"
].replace("--xla_tpu_offload_gather_to_sparsecore=false ", "")
# c4 additions, step 16: relay at step start, DP device-count cache, draft KV SWA plan, rolled SWA SC pack,
# env-read freeze and compiled-op fast call. STEP_START_ROW_FIELDS is added below.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_RELAY_AT_STEP_START": "1",
        "SGLANG_TPU_DP_DEVICE_COUNTS_CACHE": "1",
        "SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN": "1",
        "SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED": "1",
        "SGLANG_TPU_DSV41_FREEZE_ENV_READS": "1",
        "SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL": "1",
    }
)
# Bitwise kernel changes: flat qb-rope chip-pair kernel at decode row buckets and per-chunk o-proj wo_b waits.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS"] = "4"
# Small exact items: step-start row fields with the warmup hardening (block_spec_worker precompile).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS"] = "1"
# Bitwise: push pair tables v2. Pairs on lanes, counts and lookups as sublane sums (no
# serial cross-lane vadd chain); acts only where the decode pair kernel serves (t_local x topk <= 128: c4's
# 16-row bucket) at ep % 8 == 0.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAIR_TABLES_V2"] = "1"
# Bitwise: the accept runs inside the compiled draft-KV writer program (one program and one host compiled-op
# call less per busy cycle; needs PACKED_RESULT_D2H and SPEC_SIM_ACCEPT_COMPILED, both on here).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_ACCEPT_IN_WRITER"] = "1"
# Exact: Engram glue fuse (identity columns, range operand, load-time product buffer; the dequant fusion
# stays off) and Markov tail lean (plain gather, lean pick; one all_to_all less per draft step).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN"] = "1"
