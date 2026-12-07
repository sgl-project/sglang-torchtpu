"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 128 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c128.py

deepseek_v41_flash_dspark_agentx.py with max_running_requests 384 (48 per rank).

Why 48 per rank: session-affinity routing makes ranks uneven. At c32 the
busiest rank peaked at 2.75x the average (11 vs 4; canonical c32
j-3e6d0e27-2566-49c7-aca4). At c128 (16 per rank on average) that is ~44; the
base cap of 16 would queue two thirds of the sessions.

Capacity, computed (the boot log and smoke run check it on hardware):
- KV pool: ~20.2M tokens per rank at mem_fraction_static 0.83 and 16 requests
  per rank (canonical c32 j-3e6d0e27-2566-49c7-aca4). The request-scaled SWA
  windows, draft ring and state come out of the same budget, ~640 MiB more per
  rank at 48 requests, so the pool shrinks by a few percent. 48 requests x
  ~140k average context is 6.7M (33%).
- Compile buckets: tpu_compile_bs [8, 16, 32, 64] covers 48 per rank; no new
  compile shapes.
- HBM: 14.7 GB was free after precompile at 16 per rank, with the bs 64
  programs compiled. Headroom at 48 per rank is not measured yet.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    with_max_running_requests,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = with_max_running_requests(384)
# 8 decode rounds after each prefill step (the DSpark base runs 4). AgentX
# canonical c128 on the fused candidate, only this differs
# (j-6c97db0e-00b8-4152-8d93 vs j-9579cdc2-605b-4821-8906): p90 interactivity
# 37.1 -> 50.6, paired p90 ratio 1.546 (95% CI 1.530-1.560; arm export partial
# after evictions), tok/s/chip 95,566 -> 89,073 (-6.8%).
# Raised to 12 by the product rule (tok/s x p90 interactivity): AgentX c128
# real-draft canonical, pdi 12 (j-99bf5b62-c34e-4eb3-a4cb) vs 8
# (j-e728fd7a-11ff-4707-a2a4): paired p90 ratio 1.222 (95% CI 1.210-1.234),
# tok/s/chip 88,537 -> 75,271; product 1.039.
CONFIG["server_args"]["prefill_decode_interval"] = 12
# Visit-balanced fused-EP expert layout (packaged JSON, gate routing). AgentX c128
# real-draft canonical, only this differs (j-2b7c9cdf vs j-e728fd7a-11ff-4707-a2a4):
# paired p90 interactivity ratio 1.021 (95% CI 1.011-1.031), tok/s/chip
# 88,537 -> 90,390.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_agentx_c128_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"
# G-B-lite on seams of <= 96 rows (128-row seams take the shifted mHC kernel).
# AgentX c128, 96 (j-978d61e1-84dc-4a88-aa99) vs 192 (j-ee9b3ff5-d135-4a6b-8191):
# paired p90 interactivity ratio 1.006 (95% CI 1.001-1.012), tok/s/chip +0.9%.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_MHC_GBLITE_MAX_ROWS"] = "96"
# libtpu flags (as at c4/c16/c32/c64/c256): XLA sorts on
# SparseCore, async all-to-all, no deduplicated calls. Replaces the inherited
# string: the flags are part of the compile-cache key. AgentX c128, same-slot pair, only this differs
# (j-f454de18-0aa3-4a67-937e vs control j-9b48ad62-9603-4d43-be65): paired p90
# interactivity ratio 1.019 (95% CI 1.016-1.022), median 1.029 (1.027-1.031),
# tok/s/chip 61,092 -> 61,955; product 1.033. No SparseCore halt.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
)

# Fused EP push dispatch (K512 push build, K512 dispatch_ahead 25)
# with the all-gather plan kernel off and push's in-kernel remote DMAs allowed.
# Adopted at every c: same-slot A/B at c4 (no loss: p90 0.995 n.s., median +2.2%) and c256 (merged tip
# 9e490d50b8, j-3838320f-fb7d-4db8-a5c0 vs j-0afca8ae-f063-4e6a-8ff2: p90
# interactivity 1.044 [1.040, 1.047], tok/s +0.8%, product ~1.052); in-between c by
# mechanism (device: t48 ~neutral, t96-512 0.81-0.96x all-gather time). GSM8K 0.903.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
CONFIG["runtime_env"]["SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL"] = "0"

# Tuned c128 stack (c128 tune "mixed" arm, adopted): the c256 stack
# env lines + fused-EP live rows + the MXFP4 Engram json override + Stage A mixed chunk.
# AgentX c128 on tree 84845868df, j-5ef38e04-2b08-4ed3-9640: 143,315 tok/s/chip,
# p90 interactivity 139.5, product 19.99M (x1.735 vs the previous recipe, j-798958cc 11.52M;
# vs stack arm j-23d8972c: paired p90 1.025 [1.023, 1.027]). GSM8K-1319 0.913 (j-6d4e1672;
# McNemar vs the previous stack p=0.649).
# The env lines and the json override are the shared env set
# (deepseek_v41_flash_dspark_universal.py): the adopted arm ran all of it except
# the keys below, plus SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS (adopted later by
# mechanism; see the universal file). The adopted arm also ran the radix match
# memo/reuse lines, which are no longer set (c128 is FCFS; they reused 0 there:
# tree_match_reuse reused=0 rewalked=4096).
# Rust TreeCore (universal) is measured at c128: c128 tune same-pod FAST pair
# j-bdb1a04e-b7ca-4c26-9322 (arm b = Rust): product x1.119, RustTpuTreeCore 8/8. Needs the
# Rust image sha256:b87b62723ca6b9c4c18f8b65f5c9c1990fbcc29ad4c28125447d09d1835a9196 (or a
# staged .so + /payload override).
_ARM = "not in the c128 tune's adopted arm (j-5ef38e04-2b08-4ed3-9640)"
# Shared-set bundle pair (c128 tune j-368df7d0, same-pod FAST, order b a, tree 787fac4386):
# B = A + the 9 then-excepted keys (all but EAGER_MODE): paired p90 interactivity 0.986
# [0.984, 0.988], median 1.006 [1.003, 1.008], tok/s 1.000, 0 serving compiles; B is
# slower at 40-55 decoding, where the p90 tail lives. A bundle cannot split keys, so only
# the keys shown not to engage at c128 now run:
# - ENGRAM_BATCH_INT64: host Engram read, inert under ENGRAM_HBM_DEVICE_HISTORY;
# - QB_ROPE_SMALL_ROWS: no engagement line in either arm (6/12-row buckets not served);
# - MHC_SIX_ROWS: arm B logs only used=False (rows 40..1024; c128 serves no 6-24-row seam).
# The rest stay excepted until measured on their own.
_PAIR = "bundle j-368df7d0 p90 0.986 [0.984, 0.988] at 40-55 decoding; attribution not resolved"
apply_universal(
    CONFIG,
    name="c128",
    except_={
        "SGLANG_TPU_DP_COUNT_CACHE": _PAIR,
        "SGLANG_TPU_SPEC_IDLE_INPUT_CACHE": _PAIR,
        "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS": _PAIR,
        "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": _PAIR,
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": _PAIR,
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SPLIT_EXCHANGE": _PAIR,
        "SGLANG_TPU_EAGER_MODE": (
            f"isolated A/B at c4/c16 only (also on in the c32 tune measured arm); {_ARM} (it runs FUSED_ID_CLAMP instead);"
            " needs measurement at c128 (DEFER audit: c256 first)"
        ),
    },
)
# Stage A mixed chunk (set after the shared set to keep the server argv order).
CONFIG["server_args"]["enable_mixed_chunk"] = True



# Combined c32 set at c128, minus the 5 keys that refuse to start with mixed chunk
# (Stage A) on: RELAY_PAD, LAUNCH_PREP_CUT and HOST_PAD_PREP are refused by the
# guards in sglang_tpu/models/deepseek_v41/compile_policy.py, and EXTEND_SAMPLE_CUT /
# EXTEND_STAGE_CUT need the latter two (44 of the 49 keys of _C32_SET1; none is a
# universal key). AgentX canonical c128, only this differs, same image (v11 + the AgentX
# runner): j-dd565528-e710-4dea-9f15 and repeat j-0a3ec17b-e798-42bd-9485 vs control
# j-0e5306b3-ff42-46e8-b74d: tok/s/chip 155,540 -> 162,185 / 162,928, p90 interactivity
# 171.5 -> 187.5 / 187.6, product x1.140 / x1.146; TTFT p90 21.2 -> 17.4 / 17.2 s.
# GSM8K-200 with real acceptance on this set (j-8adbb647-306f-47ae-a361): 0.980.
_C128_SET = {
    "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE": "1",
    "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP": "1",
    "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
    "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
    "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
    "SGLANG_TPU_DSV41_CSA2_PADDING_DMA": "1",
    "SGLANG_TPU_DSV41_CSA2_SHARED_ROPE_ROWS": "1",
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM": "1",
    "SGLANG_TPU_DSV41_DEVICE_ROWS_COMPILED": "1",
    "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE": "1",
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
    "SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL": "1",
    "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "33",
    "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE": "1",
    "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": "1",
    "SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE": "1",
    "SGLANG_TPU_DSV41_MHC_QA_OVERLAP": "1",
    "SGLANG_TPU_DSV41_MLP_SYNC_PYINTS": "1",
    "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_PACKED_RESULT_D2H": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD": "1",
    "SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE": "1",
    "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": "1",
    "SGLANG_TPU_DSV41_SLOT_TABLE_CACHE": "1",
    "SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK": "1",
    "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE": "1",
    "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
    "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE_CONSUMERS": "1",
    "SGLANG_TPU_DSV41_STAGEB_MEMO": "1",
}
CONFIG["runtime_env"].update(_C128_SET)
