"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 32 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c32.py

Same as deepseek_v41_flash_dspark_agentx.py: 128 running requests (16 per rank).
At c32 the busiest rank peaked at 11 running requests (4 per rank on average;
canonical c32 j-3e6d0e27-2566-49c7-aca4, session-affinity routing), so 16 per
rank did not queue there. c8 and c32 are the validated canonical settings.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    CONFIG as _AGENTX,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = deepcopy(_AGENTX)
# 16 decode rounds after each prefill step (the DSpark base runs 4): the slowest
# users' decode is interrupted less often. AgentX c32 FAST, same tree and image,
# only this differs (j-015ef2f5-8ed0-450d-b4e8 vs j-f301a224-21e0-4757-931f):
# p90 interactivity 71.4 -> 100.5, paired p90 ratio 1.412 (95% CI 1.392-1.433),
# tok/s/chip 39,925 -> 38,630 (-3%), p90 TTFT 3.0 -> 11.3 s. Beats pdi 8 (1.217)
# and 12 (1.314); prefill_max_requests 1 on top costs 2% p90. Policy: tok/s and
# p90 interactivity decide, TTFT is reported only.
# Raised to 24 by the product rule (tok/s x p90 interactivity): AgentX c32
# real-draft canonical, pdi 24 (j-7f72b75c-8733-4b81-8f7e) vs 16
# (j-710d46e2-33b8-4120-bce4): paired p90 ratio 1.055 (95% CI 1.042-1.065),
# tok/s/chip 39,070 -> 38,592; product 1.042 (pdi 32: 0.986).
CONFIG["server_args"]["prefill_decode_interval"] = 24
# fused_moe_v2 plan kernel: engages at t_local 48 (c32 verify bucket bs 8 x 6),
# self-gates at 96+. AgentX c32 fixed-mode, only this differs
# (j-c8fe8f33-7cf7-48a9-8e18 vs j-504b50ab-836c-4544-acf1): paired p90
# interactivity ratio 1.031 (95% CI 1.019-1.045), tok/s/chip +3.1%.
# (plan kernel: superseded by push dispatch below, which turns it off)
# Visit-balanced fused-EP expert layout (packaged JSON, gate routing). AgentX c32
# real-draft canonical, only this differs (j-7cdeb834 vs j-710d46e2-33b8-4120-bce4):
# paired p90 interactivity ratio 0.999 (95% CI 0.985-1.009), tok/s/chip
# 39,070 -> 40,025; product 1.023.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_agentx_c32_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"
# libtpu flags (as at c4/c16/c64/c256): XLA sorts on
# SparseCore, async all-to-all, no deduplicated calls. Replaces the inherited
# string: the flags are part of the compile-cache key. AgentX c32,
# only this differs (j-c9da90d4-cbad-45f5-a048 vs control
# j-a7b9ccd3-9646-4235-8891, created 81 min apart): paired p90 interactivity
# ratio 1.066 (95% CI 1.061-1.071), median 1.073 (1.070-1.076), tok/s/chip
# 22,934 -> 23,352; product 1.085. No SparseCore halt.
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

# Integrated-stack tune for c32 (c32 tune): stack cf7a56d45b + prefill_decode_interval 28
# (6c619d153d). Measured arm j-8c58e85e-6bc7-40c1-8a93: 13.16M product, p90 interactivity 235.4,
# 55,916 tok/s/chip, p90 TTFT 7.0 s (base j-845d6524 7.37M; stack j-04c27538 12.66M).
# GSM8K-1319 0.912 (j-3b522b46, on pdi32; pdi changes scheduling only).
# Values are PINNED to the measured arm's resolved config (no live import of the c4 recipe), so
# later c4 recipe lines (e.g. v7 SGLANG_TPU_INGRESS_SHM / DIRECT_COMPILE_USE_FAST_RUNNER, untested at
# c32) do NOT reach c32.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false"
    " --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)
CONFIG["runtime_env"]["SGLANG_TPU_SHARED_COMPILE_COST_PROFILE"] = (
    "dsv41_flash_agentx_c4.json"
)
CONFIG["server_args"]["tpu_compile_bs"] = [1, 2, 4, 8, 16, 32, 64]
CONFIG["server_args"]["prefill_decode_interval"] = 28

# Shared env set (deepseek_v41_flash_dspark_universal.py): the c32 tune measured arm
# ran all of it except the keys below; the Rust TreeCore lines are measured at c32
# (same-pod pair j-0129ab08-2a3a-45c8-84f6: x1.068).
# The shared set includes the Rust TreeCore with REQUIRED=1 and the extension path in
# the TPU image sha256:b87b62723ca6b9c4c18f8b65f5c9c1990fbcc29ad4c28125447d09d1835a9196
# (or later): on an older image this recipe fails at startup unless the .so is staged
# in the payload and _EXTENSION overridden to /payload/<file>.
# c32 runs the whole shared set: shared-set pair j-c50f4dd4 (c32 tune, same pod, FAST):
# B = A + ENGRAM_PACK_THREADS, FUSED_ID_CLAMP, FUSED_DP_COUNTS,
# RAGGED_GATHER_REDUCE_TC_MAX_BYTES: product 1.022, paired p90 1.008 [1.003, 1.017], median
# 1.005 [0.997, 1.010]; all 4 inert at c32 (FUSED_ID_CLAMP / FUSED_DP_COUNTS used=False
# why=no_defer, PACK_THREADS on the DEVICE_HISTORY path, RAGGED_TC not hit); 0 serving compiles.
apply_universal(CONFIG, name="c32")

# c32 set #1: the c4 recipe's
# set items, as literal values, that c32 lacked at f3d1ea14dd. Device ports + host items for the
# host-late T6 steps. Left out: INGRESS_SHM and DIRECT_COMPILE_USE_FAST_RUNNER (neutral at c32,
# j-06dacc35) and c4's LIBTPU SparseCore-offload change.
_C32_SET1 = {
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
    "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT": "1",
    "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "33",
    "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
    "SGLANG_TPU_DSV41_HOST_PAD_PREP": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE": "1",
    "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT": "1",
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
    # Host page-table hit check, exact; removes a ~35 us gather x2 per cycle.
    "SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK": "1",
    "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE": "1",
    "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
    "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
    # c4 set #10 (folded 573dc50a1f; c4 matched x1.018, paired p90 x1.020, GSM8K identical): host cuts for
    # c32's host-late T6 steps (relay pad, step-start rows op, Stage B memo) + branch-free consumer layers.
    "SGLANG_TPU_DSV41_RELAY_PAD": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE_CONSUMERS": "1",
    "SGLANG_TPU_DSV41_STAGEB_MEMO": "1",
}
CONFIG["runtime_env"].update(_C32_SET1)
