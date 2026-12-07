"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 4 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c4.py

deepseek_v41_flash_dspark_agentx.py (128 running requests, 16 per rank) with
three low-concurrency settings, measured together:

- prefill_decode_interval_min_bs 8: under attention DP, the 4-round decode
  interval after any rank's extend made every rank skip prefill (~4 x 51 ms per
  1024-token chunk at c4). Ranks with fewer than 8 running requests now admit
  prefill every round; the interval still applies at high load.
- tpu_compile_bs from 1 (inherited [8, 16, 32, 64]): a rank holds at most ~2
  requests at c4, so every verify/draft step padded to bs 8 (48 rows per rank).
  GSM8K-1319 with bs 1 compiled and used: 0.912 (parallel 8) / 0.906 (parallel
  128), no NaN (j-516f79b6-4fb7-4e75-9ba1).
- chunked prefill 2048 tokens per rank (16384 global, max_prefill_tokens to
  match; the 2048 token bucket is already compiled).

Shared compile owners from a trace-cost profile
(sglang_tpu/compilation/cost_profiles/dsv41_flash_agentx_c4.json, built with
`python -m sglang_tpu.compilation.shared_compile_cost` from the c4 startup logs of
j-fecb900b and j-066b785d): the heavy 2048-token forwards are spread, and graphs
sharing kernel shapes stay on one rank (a repeat traced in ~13% of the first).
Startup 1223 -> 1011 s, slowest rank's tracing 734 -> 438 s, serving unchanged
(j-ee92835e boot 1 vs j-fecb900b). A missing or stale profile falls back to
round-robin.

AgentX canonical c4 on the fused-EP tree, only these settings vs the default
recipe (j-20e8c9d3-e157-40e8-9a18 vs j-a9903e34-edd8-494f-b8dc): 5,107 -> 5,600
tok/s/chip, p90 interactivity 89.1 -> 104.4, TTFT p90 1,457 -> 1,171 ms, TPOT
p50 9.39 -> 7.84 ms; paired per-request interactivity 1.207 (95% CI
1.195-1.215), TTFT 0.882 (0.864-0.893).
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    CONFIG as _AGENTX,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = deepcopy(_AGENTX)
CONFIG["runtime_env"]["SGLANG_TPU_SHARED_COMPILE_COST_PROFILE"] = (
    "dsv41_flash_agentx_c4.json"
)
CONFIG["server_args"].update(
    {
        # prefill_decode_interval 64: part of the combined c4 set below (measured
        # together with it, c4 pairs #3/#4; the pdi-only split is c4 pair #5).
        "prefill_decode_interval": 64,
        "tpu_compile_bs": [1, 2, 4, 8, 16, 32, 64],
        "chunked_prefill_size": 16384,
        "max_prefill_tokens": 16384,
    }
)
# libtpu flags: XLA sorts on SparseCore (the indexer's
# candidate sorts run async beside TensorCore work), async all-to-all, and no
# deduplicated calls (no per-layer code reloads). Replaces the inherited string:
# the flags are part of the compile-cache key. AgentX c4, only this differs
# (j-9c4698b0-8b70-4490-a9c2 vs j-19dc4fd2-12df-481a-b85c): paired p90
# interactivity ratio 1.103 (95% CI 1.046-1.135), median 1.076 (1.068-1.082),
# tok/s/chip 6,581 -> 6,729; product 1.128. No SparseCore halt.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
    # Push dispatch's in-kernel remote DMAs (below).
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
)
# fused_moe_v2 plan kernel for the EP dispatch plan: engages at t_local <= 42
# (c4 verify buckets: 6/12/24), self-gates above. AgentX c4, only this differs
# (j-9ebcf26c-8e0b-407e-ae77 vs j-624728b3-4914-4b44-b24d): median per-request
# interactivity ratio 1.0145 (95% CI 1.0107-1.0178), p90 1.012 (n.s.), median
# TTFT 0.977. Superseded at c4 by push dispatch (below), which turns it off.
# Fused EP push dispatch (K512 push build: decode combine,
# pair kernels, one-hot scale slab; K512 dispatch_ahead 25) with the all-gather
# plan kernel off, as measured. AgentX c4, only this differs (same tree,
# j-1109e6fc-7260-4e8e-8500 vs j-975364bf-bf27-4719-b80d): p90 interactivity
# ratio 0.995 (n.s.), median 1.0225 (95% CI 1.018-1.026): neutral to slightly
# positive (the run's +6.1% tok/s/chip was client completion order, not serving
# speed: matched latency 0.997). GSM8K 0.910 vs base 0.904 (McNemar p=0.39). No
# SparseCore halt.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
CONFIG["runtime_env"]["SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL"] = "0"
# K32Z experts on that push path (K512's push build; only the expert FFN
# differs): the checkpoint's FP4 codes and per-32 scales, lossless (MoE output
# rel-L2 to an f32 reference on the checkpoint weights 0.054 vs K512's 0.127),
# routed weights 9.15% smaller per rank (KV pool 11.37M -> 13.66M tokens).
# AgentX FAST c4 with both KV pools pinned to 11,337,728 tokens, only this
# differs (one 1200 s window): paired median per-request interactivity 1.0064
# [0.9983, 1.0119], paired p90 1.0117 [0.9866, 1.0489]. Decode cycle, 3
# captures each: -3.0% (c1), +1.4% / -1.0% (c4, equal 64k contexts / skewed;
# within the capture spread). Prefill TTFT (2K / 8K / 32K tokens) within 0.7%.
# GSM8K-1319 real acceptance: 0.9704 vs 0.9651 (McNemar p = 0.167).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_EXPERT_FORMAT"] = "k32z"
# libtpu latency-hiding scheduler (round 6; c256 already has it);
# changes compile caches.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)

# Round 7 host cuts (per-c, not universal; see the universal file): scheduler
# ingress under DP attention as a control-broadcast handshake through shared memory
# + one-poll idle drain check; direct_compile launches through torch_tpu's pre-bound
# runner (same executable and outputs; TPU bitwise parity j-0349340e).
CONFIG["runtime_env"]["SGLANG_TPU_INGRESS_SHM"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER"] = "1"

# Shared env set (deepseek_v41_flash_dspark_universal.py), minus what c4 does not run.
# The shared set includes the Rust TreeCore with REQUIRED=1 and the extension path in
# the TPU image sha256:b87b62723ca6b9c4c18f8b65f5c9c1990fbcc29ad4c28125447d09d1835a9196
# (or later): on an older image this recipe fails at startup unless the .so is staged
# in the payload and _EXTENSION overridden to /payload/<file>.
# c4 runs the whole shared set (shared-set pair j-acc2df73-78a8-48e5-8a09, same pod,
# canonical: B = A + ENGRAM_PACK_THREADS, FUSED_ID_CLAMP, FUSED_DP_COUNTS,
# PUBLISH_CLAMP_PREFILL, SWA_PUBLISH_PLAN, RAGGED_GATHER_REDUCE_TC_MAX_BYTES: paired p90
# 1.021 [0.987, 1.057] n.s., median 1.005 [1.001, 1.010], ITL -0.008 ms/tok, busy-rank
# host cycle 10.01 -> 9.96 ms). Caveat: unpaired tok/s 8,513 -> 8,190 (-3.8%) follows the
# completed-request count in the replay window (651 -> 629, -3.4%), not per-request speed;
# re-check if the next canonical c4 point shows tok/s down > 3% vs that arm A.
apply_universal(
    CONFIG,
    name="c4",
    except_={
        "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": (
            "c4 runs the SparseCore gather offload instead (set to 0 in the c4 set"
            " below; c4 pair #4 j-a2b8a906-050a-4452-b1a9: matched decode -3.3%,"
            " no TensorCore contention); not for c16+"
        ),
    },
)

# Combined c4 set,
# measured together with prefill_decode_interval 64 (above). Each switch is default-off
# and exact unless noted; c4 only.
#  - c4 pair #3 (j-44a70257-e1ae-446a-82c4, same pod, FAST): tok/s/chip 6,592 -> 7,220,
#    p90 interactivity 307.9 -> 361.1; paired p90 1.171 [1.119, 1.322], median 1.189
#    [1.173, 1.202]; matched decode -17.8%; p90 TTFT 0.6 -> 1.7 s (pdi 64). The host
#    items and pdi 64 are not separated by this pair.
#  - c4 pair #4 (j-a2b8a906-050a-4452-b1a9): lane a replicated #3 (live1 cycle 8.26 vs
#    8.32 ms, p90 361.1 vs 361.1); + EXTEND_STAGE_CUT, KV_HANDBACK_LEAN,
#    DIRECT_PREFIX_CACHE and the SparseCore gather offload: product 1.026, matched
#    decode -3.3%, no TensorCore contention (dots x1.001).
#  - GSM8K-1319 with real acceptance on this set (j-aa56cba0-d30c-4ffa-8559): 0.916,
#    accepted length 3.532 (reference 0.918 / 3.537).
_C4_SET = {
    # device kernels and host riders
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
    "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
    "SGLANG_TPU_DSV41_CSA2_SHARED_ROPE_ROWS": "1",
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
    "SGLANG_TPU_DSV41_SLOT_TABLE_CACHE": "1",
    "SGLANG_TPU_DSV41_DEVICE_ROWS_COMPILED": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "1",
    "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": "1",
    "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT": "1",  # numerics: covered by the GSM8K above
    "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN": "1",
    "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE": "1",
    # host trims after the launch path (c4 pair #6, j-a6733774-52a8-4572-bd19: live1
    # cycle 8.29 -> 7.90 ms, paired p90 1.022 [1.009, 1.045], median 1.040, matched
    # decode -6.7%; GSM8K-1319 j-84b408e4-84b2-4d44-adb7: identical answers, AL 3.532)
    "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": "1",
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "1",
    # c4 combined set (single canonical arm j-d6450166-409a-4d9e-8541 vs published v10 c4
    # baseline j-97c16237-444c-46fb-b282, same tree/image): tok/s/chip 8,459 -> 9,117,
    # p90 interactivity 389.3 -> 408.6, paired p90 1.045 [1.034, 1.063], median 1.049,
    # matched decode -5.3% (matched composite 1.052, raw 1.131); 0 new post-ready
    # specializations. GSM8K-1319 real acceptance (j-743d7b95-5ef2-48cb-98f5): 0.907,
    # accepted length 3.539 (FP8 head / Engram cols numerics; drafter changes are lossless).
    "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_MHC_QA_OVERLAP": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": "1",
    "SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL": "1",
    "SGLANG_TPU_DSV41_MLP_SYNC_PYINTS": "1",
    "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": "1",
    # c4 set #9 (single canonical arm j-c6744d0b-b561-4d06-9f58 vs set #8 arm
    # j-d6450166-409a-4d9e-8541, same image): p90 interactivity 408.6 -> 432.9, paired
    # p90 1.060 [1.043, 1.074], median 1.048, matched composite 1.059 (raw 1.043; tok/s
    # 9,117 -> 8,971 from window composition), live1 cycle 7.40 -> 7.13 ms; no new
    # post-ready compile family. GSM8K-1319 real acceptance (j-1ef0fb2c): 0.907, identical
    # answers. BAKE_SMALL_CONSTANTS is target-only and needs MARKOV_DROP_UNUSED_W1_SLICE.
    "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
    "SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE": "1",
    "SGLANG_TPU_DSV41_PACKED_RESULT_D2H": "1",
    "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "33",
    # c4 set #10 (single canonical arm j-1dbc35fe-4fc4-45d9-a365, attempt 1, vs set #9
    # arm j-c6744d0b-b561-4d06-9f58, same image): p90 interactivity 432.9 -> 442.0, paired
    # p90 1.020 [1.005, 1.033], median 1.042, matched composite 1.018 (raw 1.034); live1
    # cycle 7.13 -> 6.82 ms; post-ready compiles 33 -> 8. GSM8K-1319 real acceptance
    # (j-b3d993b7-44ee-4ad2-b01b): 0.907, identical answers. RELAY_PAD needs
    # VERIFY_INPUT_PACK; STAGEB_MEMO needs SLOT_TABLE_CACHE.
    "SGLANG_TPU_DSV41_RELAY_PAD": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE_CONSUMERS": "1",
    "SGLANG_TPU_DSV41_STAGEB_MEMO": "1",
    # c4 set #12 (single canonical arm j-66c8e769-faca-4749-b4b2 vs set #10 arm
    # j-1dbc35fe-4fc4-45d9-a365, same image): p90 interactivity 442.0 -> 457.5, paired
    # p90 1.0375 [1.022, 1.053], matched composite 1.039 (raw 1.037); 1-live cycle
    # 7.16 -> 6.86 ms; post-ready compiles unchanged (8). All items bitwise / exact.
    # EAGER_INT32_INPUTS needs RELAY_PAD (above); SWA_SC_PACK needs SWA_PUBLISH_PLAN.
    "SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK": "1",
    "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER": "1",
    "SGLANG_TPU_DSV41_PLAN_FLAT_SEG": "1",
    "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
    # SparseCore gather offload (c4 only): Engram HBM gather through XLA's
    # SparseCore offload instead of the explicit SC gather. The explicit gather
    # (SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER, default off) is a universal exception
    # above, so it stays unset here.
}
CONFIG["runtime_env"].update(_C4_SET)
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = CONFIG["runtime_env"][
    "LIBTPU_INIT_ARGS"
].replace("--xla_tpu_offload_gather_to_sparsecore=false ", "")
