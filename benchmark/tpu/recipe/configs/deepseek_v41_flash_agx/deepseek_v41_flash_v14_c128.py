"""DeepSeek-V4.1-Flash + DSpark for AgentX at c128: FP8 Engram + the c128 feature set.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_v14_c128.py

deepseek_v41_flash_fp8e_c128.py plus these groups (each a dict below, so a run can
drop one):
- V14_C128_ENV: device and host keys for the c128 operating point (SWA publish
  plan and SparseCore pack, router, o-proj and push MoE options, mHC and Engram
  kernels, CSA2 options, slot-table mirrors, cost-aware PDI, cold-prompt placement);
- V14_C128_EXTEND_META_ENV: host-only extend metadata caches (outputs unchanged);
- V14_C128_SPEC_ENV: the relay pad on the mixed-chunk server (bitwise);
- V14_C128_DRAFT_QB_ENV: the Q-B chip pair on draft forwards only (bitwise);
- V14_C128_EARLY_ADMIT_ENV: early-admission prefix matches;
- V14_DRAFT_FP8_ENV: FP8 draft vocab projection and FP8 draft wo_a.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8e_c128 import (
    CONFIG as _FP8E_C128,
)

V14_C128_ENV: dict[str, str] = {
    # SWA publish plan and its SparseCore pack chain (bitwise).
    "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED": "1",
    # Extend-sized SWA publishes on the SparseCore too (bitwise).
    "SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND": "1",
    "SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN": "1",
    # Single 1024-row router tile on T1024 extends (bitwise).
    "SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE": "1",
    # In-kernel o-proj row mask (bitwise).
    "SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL": "1",
    # Engram prefill gate on forwards of >= 1024 rows (not bitwise: rounding-level).
    "SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE": "1",
    # Fused-EP push without HBM staging up to the 48-row decode bucket (bitwise;
    # 64+ rows stay staged).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "49",
    # 352-row fused o-proj tiles on extends (bitwise).
    "SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352": "1",
    # Ep-major push transport tables (bitwise).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR": "1",
    # Decode combine in VMEM at the 48 / 64-row decode buckets (bitwise with the
    # one-pass combine; other buckets keep it).
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM": "1",
    # Prefix affinity for requests without a routed DP rank (a client sending no
    # session header); routed requests are unchanged.
    "SGLANG_TPU_DP_PROMPT_BACKLOG_UNROUTED": "1",
    # The 2048-row (16384-token chunk) combine fits the scale mirror in scalar
    # prefetch at this SMEM budget (bitwise either way).
    "SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET": "589824",
    # Owned per-layer outputs from the compiled verify stage (no eager unbind views).
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER": "1",
    # Engram extend-stage hash from shifted slices + a cumsum instead of T x n index
    # gathers (bitwise; relies on the default associative-scan emitter override).
    "SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS": "1",
    # RoPE cos / sin rows computed once per forward and shared by the attention,
    # qb_rope, CSA2 and qa-chain epilogue sites (bitwise; the epilogue share needs
    # QA_KV_ROPE).
    "SGLANG_TPU_DSV41_SHARED_ROPE_ROWS": "1",
    # Exact VPU kernel for the mHC post at the declined posts (T >= 96: before Engram
    # layers and the final layer). Not bitwise end to end (next-layer mix_stats).
    "SGLANG_TPU_DSV41_MHC_EXACT_POST": "1",
    # Exact post only on extends of >= 1024 rows (fewer engagements only, bitwise).
    "SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS": "1024",
    # The native MLP-sync cache also serves MIXED verify batches (host-only, exact:
    # drops three uncached H2D uploads per verifying rank; needs the scalar cache).
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED": "1",
    # Slot-table mirrors + one page-start revalidation per spec step (host-only,
    # outputs unchanged).
    "SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": "1",
    "SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": "1",
    # mHC flat collapse with BF16-rounded products: bitwise vs the view combine.
    "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16": "1",
    # Padded wide pairs at the T144 push bucket: integer per-pair tables built in the
    # wide-path kernels (bitwise).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAD": "144",
    # t_local 96: the VMEM staging combine also applies the fold in its epilogue,
    # rounded as the served (no excess precision) program does: bitwise vs served.
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD": "1",
    # csa2 SWA records: current blocks by one-hot select from the gathered window
    # rows (integer-exact).
    "SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS": "1",
    # Folded encoder-SWA replay row gather inside the compiled draft-KV writer (same
    # rows, bitwise draft KV).
    "SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER": "1",
    # softmax(logits / t) + the exponential-race draw as one compiled op (bitwise
    # token ids with excess precision off).
    "SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW": "1",
    # CSA2 SWA-only body: tile row maxima with keys on sublanes (bitwise).
    "SGLANG_TPU_DSV41_CSA2_SWA_TILE_MAX": "1",
    # SWA publish at the fused sort-pack buckets (T96/T144) takes the planned
    # SparseCore pack (bitwise).
    "SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS": "1",
    # Chunk cuts on a 128-token grid (page-ceiled). Not bitwise: prefill split
    # numerics change.
    "SGLANG_TPU_CHUNK_GRID": "128",
    # Engram prefill gate returns the kernel 2-D rows (no [T,4,D] relayout). Not
    # bitwise at extends below 4096 rows.
    "SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT": "1",
    # Push MoE pad rows without 48: padding T48 would drop the
    # COMBINE_DECODE_VMEM path and pad the 40-row draft forward to 48.
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": "16,32",
    # mHC flat views (bitwise): tail gather on the flat residual and flat-slice
    # stream mean (no 3-D relayout copies).
    "SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT": "1",
    "SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT": "1",
    # Cost-aware PDI: LOW interval by the synced prompt-rank count of the last two
    # extend passes.
    "SGLANG_TPU_PDI_COST_AWARE": "1",
    # MIXED_RELAY_AT_STEP_START and EXTEND_SLOT_MIRROR are not set here.
    # Extend-metadata memos on top of IDLE_EXTEND_METADATA (exact).
    "SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES": "1",
    "SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES": "1",
    # Draft-lean slot table (needs MIRROR + MEMO, both on here) and the indexer
    # publish mask applied in its consumer (bitwise).
    "SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN": "1",
    "SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER": "1",
    # FP8 vocab head: one 3-D dot per row group (no vocab-major copy at the
    # reshape; bitwise).
    "SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT": "1",
    # Engram-aware mHC seam at L1/L14 (full form: no head/tail split), on decode
    # and extends up to the default MAX_ROWS 4352. Not bitwise.
    "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM": "1",
    # SWA page copy through VMEM in 16-page blocks (bitwise).
    "SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM": "1",
    # gather_page_ids chunk loop bounded by each 64-token block's largest logical
    # page (bitwise).
    "SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED": "1",
    # Cold-prompt placement across DP ranks (host routing).
    "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_LIVE": "8",
    "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_PENDING_CAP": "-1",
    "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_QUEUE_GUARD": "1",
    "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_SLACK_TOKENS": "256",
    # Dense-indexer K tiles skip pages past every row (up to 384 rows), and the
    # o-proj chip pair pads rows in-kernel.
    "SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES": "1",
    "SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES_MAX_ROWS": "384",
    "SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD": "1",
}

# Host-only extend metadata (bitwise); a separate group so a run can drop it.
V14_C128_EXTEND_META_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE": "1",
    "SGLANG_TPU_DSV41_EXTEND_HOST_ROWS": "1",
    "SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA": "1",
    "SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE": "1",
}

# Spec path on the mixed-chunk server (bitwise): the relay pad with int32 inputs
# and the relay at step start. With the relay pad FRESH_RELAY_ROWS is ignored. The
# in-verify Engram stage is not set at c128.
V14_C128_SPEC_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_RELAY_PAD": "1",
    "SGLANG_TPU_DSV41_RELAY_PAD_MIXED": "1",
    "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
    "SGLANG_TPU_DSV41_RELAY_AT_STEP_START": "1",
}

# Draft-only Q-B chip pair at the draft's 40 / 80-row forwards (bitwise); target
# layers keep the per-rank op and resident head.
V14_C128_DRAFT_QB_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT": "1",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE": "1",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_DRAFT_ONLY": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS": "80",
}

CONFIG = deepcopy(_FP8E_C128)
CONFIG["runtime_env"].update(V14_C128_ENV)
CONFIG["runtime_env"].update(V14_C128_EXTEND_META_ENV)
CONFIG["runtime_env"].update(V14_C128_SPEC_ENV)
CONFIG["runtime_env"].update(V14_C128_DRAFT_QB_ENV)

# Early admission (host-only, outputs unchanged): admission prefix walks primed in
# the result wait and reused when the held-match contract holds. Needs
# CALC_PRIORITY_HELD_MATCH and PREFIX_MATCH_NO_COPY (universal base).
V14_C128_EARLY_ADMIT_ENV: dict[str, str] = {
    "SGLANG_TPU_EARLY_ADMIT_PREMATCH": "1",
}
CONFIG["runtime_env"].update(V14_C128_EARLY_ADMIT_ENV)

# Prefill/decode interleave band 24 / 14 with a 16384-token prefill chunk (2048 rows
# per attention-DP rank).
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HIGH"] = "24"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_LOW"] = "14"
CONFIG["server_args"]["chunked_prefill_size"] = 16384
CONFIG["server_args"]["max_prefill_tokens"] = 16384

# FP8 draft vocab projection and FP8 draft wo_a (not bitwise vs the BF16 draft).
V14_DRAFT_FP8_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
}
CONFIG["runtime_env"].update(V14_DRAFT_FP8_ENV)

# mHC six-row seams also serve the 40-row DSpark draft seams unpadded.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_MHC_SIX_ROWS_40"] = "1"

# The chip-pair o-proj op takes the in-kernel row mask too.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK"] = "1"
