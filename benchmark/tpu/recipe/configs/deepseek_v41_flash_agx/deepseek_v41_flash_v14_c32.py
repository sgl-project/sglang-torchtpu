"""DeepSeek-V4.1-Flash + DSpark for AgentX at c32: FP8 Engram + the v14 c-agnostic keys.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_v14_c32.py

deepseek_v41_flash_fp8e_c32.py plus these groups (each a dict below, so a run can
drop one):
- V14_C32_DEVICE_ENV: device keys whose outputs are bitwise those of the base (Q-B /
  o-proj pairs and masks, push MoE tables, mHC and SWA kernels, Engram windows);
- V14_C32_PREFILL_ENV: prefill-path keys that change numerics (Engram prefill gate,
  exact mHC post, chunk cut grid, BF16-rounded mHC collapse);
- V14_C32_HOST_ENV: host-only extend metadata, slot-table and admission keys
  (outputs unchanged);
- V14_C32_DRAFT_FP8_ENV: FP8 draft vocab projection and FP8 draft wo_a;
- V14_C32_HOST_BASE_ENV: host keys of the c64 base.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8e_c32 import (
    CONFIG as _FP8E_C32,
)

V14_C32_DEVICE_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS": "80",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS": "1",
    "SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "49",
    "SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR": "1",
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM": "1",
    "SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS": "1",
    "SGLANG_TPU_DSV41_SHARED_ROPE_ROWS": "1",
    "SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS": "1",
    "SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER": "1",
    "SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW": "1",
    "SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER": "1",
    "SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT": "1",
    "SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT": "1",
    "SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT": "1",
    "SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND": "1",
    "SGLANG_TPU_DSV41_MHC_SIX_ROWS_40": "1",
    "SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK": "1",
}

V14_C32_PREFILL_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT": "1",
    "SGLANG_TPU_DSV41_MHC_EXACT_POST": "1",
    "SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS": "1024",
    "SGLANG_TPU_CHUNK_GRID": "128",
    "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16": "1",
}

V14_C32_HOST_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": "1",
    "SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": "1",
    "SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN": "1",
    "SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR": "1",
    "SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE": "1",
    "SGLANG_TPU_DSV41_EXTEND_HOST_ROWS": "1",
    "SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA": "1",
    "SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE": "1",
    "SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES": "1",
    "SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES": "1",
    "SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS": "1",
    "SGLANG_TPU_EARLY_ADMIT_PREMATCH": "1",
}

V14_C32_DRAFT_FP8_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
}

V14_C32_HOST_BASE_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL": "1",
    "SGLANG_TPU_DSV41_FREEZE_ENV_READS": "1",
}

CONFIG = deepcopy(_FP8E_C32)
CONFIG["runtime_env"].update(V14_C32_DEVICE_ENV)
CONFIG["runtime_env"].update(V14_C32_PREFILL_ENV)
CONFIG["runtime_env"].update(V14_C32_HOST_ENV)
CONFIG["runtime_env"].update(V14_C32_DRAFT_FP8_ENV)
CONFIG["runtime_env"].update(V14_C32_HOST_BASE_ENV)
