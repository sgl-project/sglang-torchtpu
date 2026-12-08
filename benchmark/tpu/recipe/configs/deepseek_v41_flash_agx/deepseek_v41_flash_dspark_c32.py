"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 32 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c32.py

Same as deepseek_v41_flash_dspark_agentx.py: 128 running requests (16 per rank).
With session-affinity routing a c32 rank holds a few requests at a time, so 16 per
rank does not queue.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    CONFIG as _AGENTX,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = deepcopy(_AGENTX)
# 24 decode rounds after each prefill step (the DSpark base runs 4; raised to 28 below):
# the slowest users' decode is interrupted less often, at the cost of TTFT.
CONFIG["server_args"]["prefill_decode_interval"] = 24
# Visit-balanced fused-EP expert layout (packaged JSON, gate routing).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_c32_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"
# libtpu flags (as at c4/c16/c64/c256): XLA sorts on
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

# c32 server and libtpu settings: the flags below, the shared compile cost profile, compile
# batch sizes from 1 and prefill_decode_interval 28. Values are literal (no import of the c4
# recipe), so later c4 recipe lines do not reach c32.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false"
    " --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)
CONFIG["runtime_env"]["SGLANG_TPU_SHARED_COMPILE_COST_PROFILE"] = "dsv41_flash_c4.json"
CONFIG["server_args"]["tpu_compile_bs"] = [1, 2, 4, 8, 16, 32, 64]
CONFIG["server_args"]["prefill_decode_interval"] = 28

# Prefill order: shortest-prefill-first with aging 1.0 and up to 4 new requests
# per prefill step, ranked by remaining uncached work (SRPT: two-pass release,
# aged key 30 s, hard age guard 120 s), as c64. Set before apply_universal so the
# SPF-coupled keys follow. Under SRPT the SPF hold-back and admission reserve are
# bypassed.
CONFIG["server_args"]["prefill_max_requests"] = 4
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 1.0
CONFIG["runtime_env"]["SGLANG_PREFILL_SPF"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SPF_ADMISSION_RESERVE"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE"] = "two_pass"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_AGED_KEY_TAU_S"] = "30"
CONFIG["runtime_env"]["SGLANG_TPU_SRPT_PREFILL_AGE_GUARD_S"] = "120"

# Shared env set (deepseek_v41_flash_dspark_universal.py); c32 runs all of it.
# The shared set includes the Rust TreeCore with REQUIRED=1 and the extension path in
# the TPU image: on an older image this recipe fails at startup unless the .so is staged
# in the payload and _EXTENSION overridden to /payload/<file>.
apply_universal(
    CONFIG,
    name="c32",
    except_={
        "SGLANG_TPU_SPEC_IDLE_INPUT_CACHE": "the idle-step input cache is not used at this concurrency",
    },
)

# c32 additions, step 1: the c4 recipe's keys, as literal values, that c32 lacked (device ports + host items).
# Left out: INGRESS_SHM and DIRECT_COMPILE_USE_FAST_RUNNER (added in step 2) and c4's LIBTPU SparseCore-offload
# change.
_C32_C4_PORTS = {
    "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE": "1",
    "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP": "1",
    "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
    "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
    "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
    "SGLANG_TPU_DSV41_CSA2_PADDING_DMA": "1",
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM": "1",
    "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE": "1",
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
    "SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL": "1",
    "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "1",
    "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT": "1",
    "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "33",
    "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
    "SGLANG_TPU_DSV41_HOST_PAD_PREP": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE": "1",
    "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT": "1",
    "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": "1",
    "SGLANG_TPU_DSV41_MLP_SYNC_PYINTS": "1",
    "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_PACKED_RESULT_D2H": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD": "1",
    "SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE": "1",
    "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": "1",
    # Host page-table hit check, exact; removes two device gathers per cycle.
    "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE": "1",
    "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
    "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
    # From c4: host-path keys (relay pad, step-start rows op, host input memo) + branch-free consumer layers.
    "SGLANG_TPU_DSV41_RELAY_PAD": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
}
CONFIG["runtime_env"].update(_C32_C4_PORTS)

# c32 additions, step 2:
# - c4 device items (all bitwise / exact). EAGER_INT32_INPUTS needs RELAY_PAD and greedy drafts; SWA_SC_PACK
#   needs SWA_PUBLISH_PLAN. c32 has both.
# - CSA2 SC gather skips dead query rows (bitwise).
# - Raw chunk billing for prefill admission (from c256).
# - Host path: shm ingress + the pre-bound direct_compile runner (the c4 host-path lines, bitwise).
_C32_DEVICE_AND_HOST_PATH = {
    "SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK": "1",
    "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER": "1",
    "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
    "SGLANG_TPU_RAW_CHUNK_BILLING": "1",
    "SGLANG_TPU_INGRESS_SHM": "1",
    "SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER": "1",
}
CONFIG["runtime_env"].update(_C32_DEVICE_AND_HOST_PATH)

# c32 additions, step 3:
# - exact: per-row rope table, Engram HBM spread pad (idle ranks' pad rows no longer serialize the SC gather),
#   Markov step-major draft layout (needs DSPARK_MARKOV_SHARD, on above);
# - lossy, its own group: FP8 Markov draft head (needs VOCAB_PARALLEL_FP8, on above).
_C32_ENGRAM_AND_MARKOV = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD": "1",
    "SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR": "1",
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
}
CONFIG["runtime_env"].update(_C32_ENGRAM_AND_MARKOV)

# c32 additions, step 4: the remaining exact c4-only keys: in-graph
# embedding rows (+ check); fused qb_rope pair + draft qb_rope; lean tail metadata. All exact.
_C32_EMBED_AND_QB_ROPE = {
    "SGLANG_TPU_DSV41_EMBED_ROWS": "1",
    "SGLANG_TPU_DSV41_EMBED_ROWS_CHECK": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED": "1",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE": "1",
}
CONFIG["runtime_env"].update(_C32_EMBED_AND_QB_ROPE)

# c32 additions, step 5: c4 items c32 lacks (relay at step start, DP device-count cache, draft KV SWA plan, rolled
# SWA SC pack), two bitwise c4 kernel changes (flat qb-rope chip-pair kernel, per-chunk o-proj wo_b waits) and
# c64's exact push-MoE w1 trim. c64's pdi-by-live is not carried.
_C32_RELAY_AND_KERNEL_KEYS = {
    "SGLANG_TPU_DSV41_RELAY_AT_STEP_START": "1",
    "SGLANG_TPU_DP_DEVICE_COUNTS_CACHE": "1",
    "SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT": "1",
    "SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS": "4",
    "SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM": "1",
}
CONFIG["runtime_env"].update(_C32_RELAY_AND_KERNEL_KEYS)
# The exact keys the other recipes share with c4 stay off at c32 even if they enter the universal set. c40
# inherits this through the c32 import.
for _key in (
    "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAIR_TABLES_V2",
    "SGLANG_TPU_DSV41_ACCEPT_IN_WRITER",
    "SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE",
    "SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN",
):
    CONFIG["runtime_env"].pop(_key, None)

# c32 additions, step 6: the small-batch push schedule for decode steps up to 16 rows (c32's per-rank 12/24-row
# steps pad to 16/32 rows), mHC residual alias onto the incoming buffer at decode shapes (c32 runs
# DECODE_VMEM_SEAM), the Markov row gather as one all_gather, and dropping the unused BF16 vocab slice (both FP8
# heads are on at c32). All bitwise; DROP_BF16 only grows the KV pool.
_C32_SMALL_BATCH_KEYS = {
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG": "16",
    "SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS": "1",
    "SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16": "1",
}
CONFIG["runtime_env"].update(_C32_SMALL_BATCH_KEYS)
