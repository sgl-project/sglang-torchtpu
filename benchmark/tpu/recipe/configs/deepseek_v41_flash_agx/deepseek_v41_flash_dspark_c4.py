"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 4: LAYOUT 2 (TP8 attention / attn_dp 1 / EP4 local MoE).

Layout 2 = deepseek_v41_flash_layout2_c4 (layout-2 base + prefill_decode_interval 16 / min_bs 1) plus the runtime
env below. Scope: c4 and c8 (deepseek_v41_flash_dspark_c8 runs LAYOUT2_ENV, without the three c4-only keys, on the
layout-2 c8 base); c16 stays DP8. The DP8 c4 recipe is deepseek_v41_flash_dspark_c4_dp8.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_c4 import (
    CONFIG as _LAYOUT2_C4,
)

CONFIG = deepcopy(_LAYOUT2_C4)
# The layout-2 runtime env plus the expert placement and RoPE keys added below. The c8 recipe runs the same env.
LAYOUT2_ENV: dict = {
    "LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4",
    "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE": "1",
    "SGLANG_OPT_PREFIX_MATCH_NO_COPY": "1",
    "SGLANG_OPT_RADIX_INSERT_KEY_OFFSET": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP": "1",
    "SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER": "1",
    "SGLANG_TPU_DSV41_ATTN_SINK_ROW": "1",
    "SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL": "1",
    "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
    "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
    "SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS": "1",
    "SGLANG_TPU_DSV41_CSA2_PADDING_DMA": "1",
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM": "1",
    "SGLANG_TPU_DSV41_DEVICE_RING_TABLE": "1",
    "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE": "1",
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
    "SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN": "1",
    "SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD": "1",
    "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD": "1",
    "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "all",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS": "65536",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "1",
    "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": "1",
    "SGLANG_TPU_DSV41_FREEZE_ENV_READS": "1",
    "SGLANG_TPU_DSV41_HOST_PAD_PREP": "1",
    "SGLANG_TPU_DSV41_IDX_BLOCK_COMPACT": "1",
    "SGLANG_TPU_DSV41_IDX_MAXIMA": "1",
    "SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT": "1",
    "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE": "1",
    "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT": "1",
    "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": "1",
    "SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS": "1",
    "SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR": "1",
    "SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN": "1",
    "SGLANG_TPU_DSV41_MHC_QA_EPILOGUE": "1",
    "SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS": "1",
    "SGLANG_TPU_DSV41_MHC_SIX_ROWS": "1",
    "SGLANG_TPU_DSV41_PACKED_RESULT_D2H": "1",
    "SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL": "1",
    "SGLANG_TPU_DSV41_QA_KV_ROPE": "1",
    "SGLANG_TPU_DSV41_RELAY_AT_STEP_START": "1",
    "SGLANG_TPU_DSV41_RELAY_PAD": "1",
    "SGLANG_TPU_DSV41_ROUTER_TOPK_384": "1",
    "SGLANG_TPU_DSV41_RUST_TREE_CORE": "1",
    "SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED": "1",
    "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
    "SGLANG_TPU_DSV41_SWA_PAGE_MOVES": "1",
    "SGLANG_TPU_DSV41_SWA_PLAN_TRIM": "1",
    "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED": "1",
    "SGLANG_TPU_DSV41_TAIL_AT_SOURCE": "1",
    "SGLANG_TPU_DSV41_TP8_WO_A_FP8": "1",
    "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": "1",
    "SGLANG_TPU_EAGER_MODE": "DEFER_AND_FUSE",
    "SGLANG_TPU_INGRESS_SHM": "1",
    "SGLANG_TPU_MAMBAISH_CONFIG_CACHE": "1",
    "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER": "1",
    "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
    "SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS": "1",
    "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
    "SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED": "1",
}
# Static EP4 expert placement (co-visit layout, gate routing) + ROPE_VMEM_SIZED (RoPE Pallas VMEM limits sized to their
# blocks).
LAYOUT2_ENV.update(
    {
        "SGLANG_TPU_DSV41_FUSED_EP_LAYOUT": "dsv41_flash_ep4_c4_covisit.json",
        "SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING": "gate",
        "SGLANG_TPU_DSV4_ROPE_VMEM_SIZED": "1",
    }
)
CONFIG["runtime_env"].update(LAYOUT2_ENV)
# c4 only: BAKE_SMALL_CONSTANTS per rank on the TP8 layout + ACCEPT_IN_WRITER under TP8 (per-step rank check) + Engram
# TP8 column split (rank as data). Not bitwise (the split).
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
        "SGLANG_TPU_DSV41_ACCEPT_IN_WRITER": "1",
        "SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT": "1",
    }
)
# Host-side cuts (lean forward isolation, lean verify window, lean batch copy) plus the top-k router choice; all bitwise
# (router ids, including forced ties, are unchanged).
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_LEAN_FORWARD_ISOLATION": "1",
        "SGLANG_TPU_DSV41_LEAN_VERIFY_WINDOW": "1",
        "SGLANG_TPU_LEAN_BATCH_COPY": "1",
        "SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE": "1",
    }
)
