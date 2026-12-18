"""DeepSeek-V4.1-Flash + DSpark for AgentX at c64: FP8 Engram + the c64 feature set.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_v14_c64.py

deepseek_v41_flash_fp8e_c64.py plus these groups (each a dict below, so a run can
drop one):
- V14_C64_ENV: device and host keys for the c64 operating point (fused Q-B chip
  pair, o-proj and push MoE options, mHC and Engram kernels, SparseCore SWA pack,
  slot-table mirrors, cold-prompt placement);
- V14_C64_EXTEND_META_ENV: host-only extend metadata caches (outputs unchanged);
- V14_C64_HOST_CUTS_ENV: extend host cuts (outputs unchanged);
- V14_C64_PDI_ENV: the live-count prefill-decode interleave band;
- V14_C64_MIXED_ENV: the relay pad on mixed prefill + decode steps;
- V14_C64_POST_LAYOUT_ENV: the c64 visit-balanced expert layout;
- V14_C64_EARLY_ADMIT_ENV: early-admission prefix matches;
- V14_DRAFT_FP8_ENV: FP8 draft vocab projection and FP8 draft wo_a.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8e_c64 import (
    CONFIG as _FP8E_C64,
)

V14_C64_ENV: dict[str, str] = {
    # Fused Q-B chip pair up to 80 rows per core with the wide draft rows, so the
    # 40-row draft forward pairs too (bitwise; needs QB_ROPE_CHIP_SPLIT +
    # PAIR_FUSED + PAIR_FLAT from the base).
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS": "80",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS": "1",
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
    # Step-start row fields: the two standalone row-field programs per cycle merge
    # into the step-start op (exact).
    "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
    # Engram extend-stage hash from shifted slices + a cumsum instead of T x n index
    # gathers (bitwise; relies on the default associative-scan emitter override).
    "SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS": "1",
    # Extends join FUSED_ID_CLAMP at warmup-recorded buckets (exact; declines
    # process-wide under DEFER_AND_FUSE).
    "SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND": "1",
    # RoPE cos / sin rows computed once per forward and shared by the attention,
    # qb_rope, CSA2 and qa-chain epilogue sites (bitwise; the epilogue share needs
    # QA_KV_ROPE).
    "SGLANG_TPU_DSV41_SHARED_ROPE_ROWS": "1",
    # The native MLP-sync cache also serves MIXED verify batches (host-only, exact:
    # drops three uncached H2D uploads per verifying rank; needs the scalar cache).
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED": "1",
    # mHC flat collapse with BF16-rounded products: bitwise vs the view combine.
    "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16": "1",
    # Padded wide pairs at the T144 push bucket: integer per-pair tables built in the
    # wide-path kernels (bitwise).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAD": "144",
    # Slot-table mirrors + revalidation memo + the extend forward's own build from
    # per-slot mirrors (host-only, outputs unchanged).
    "SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": "1",
    "SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": "1",
    "SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR": "1",
    # MIXED verify half merges the held relay into its step-start op (exact; needs
    # RELAY_AT_STEP_START from the base; idle-verify ranks keep the eager land).
    "SGLANG_TPU_DSV41_MIXED_RELAY_AT_STEP_START": "1",
    # csa2 SWA records: current blocks by one-hot select from the gathered window
    # rows (integer-exact).
    "SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS": "1",
    # Folded encoder-SWA replay row gather inside the compiled draft-KV writer (same
    # rows, bitwise draft KV).
    "SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER": "1",
    # softmax(logits / t) + the exponential-race draw as one compiled op (bitwise
    # token ids with excess precision off).
    "SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW": "1",
    # Chunk cuts on a 128-token grid (page-ceiled). Not bitwise: prefill split
    # numerics change.
    "SGLANG_TPU_CHUNK_GRID": "128",
    # Engram prefill gate returns the kernel 2-D rows (no [T,4,D] relayout). Not
    # bitwise at extends below 4096 rows.
    "SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT": "1",
    # Per-layer Engram staging in place of the in-verify staging.
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "0",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER": "1",
    # Exact mHC post on extends of >= 1024 rows (not bitwise end to end).
    "SGLANG_TPU_DSV41_MHC_EXACT_POST": "1",
    "SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS": "1024",
    # Indexer block visibility as block maxima into the SparseCore top-k (bitwise).
    "SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER": "1",
    # Draft-lean slot table (needs MIRROR + MEMO, both on here).
    "SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN": "1",
    # mHC flat views (bitwise): tail gather on the flat residual and flat-slice
    # stream mean (no 3-D relayout copies).
    "SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT": "1",
    "SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT": "1",
    # FP8 vocab head as one 3-D dot per row group, and SWA page copy through VMEM
    # (both bitwise).
    "SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT": "1",
    "SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM": "1",
    # SparseCore SWA pack for extend-sized publishes and the decode buckets.
    "SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS": "1",
    # Cold-prompt placement across DP ranks (host routing).
    "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_LIVE": "4",
    "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_PENDING_CAP": "-1",
    "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_QUEUE_GUARD": "1",
    "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_SLACK_TOKENS": "256",
}

# Host-only extend metadata (bitwise): per-slot page-row cache, NumPy row builders,
# the zero-row extend memo, the one-step fill-id slice and the idle-peer memos.
V14_C64_EXTEND_META_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE": "1",
    "SGLANG_TPU_DSV41_EXTEND_HOST_ROWS": "1",
    "SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA": "1",
    "SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE": "1",
    "SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES": "1",
    "SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES": "1",
}

# Extend host cuts (exact; same RNG stream): skip mid-prompt sampling work and
# share the forward's positions with the draft-KV write.
V14_C64_HOST_CUTS_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP": "1",
    "SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS": "1",
}

# Scheduling only (outputs unchanged): the live-count prefill-decode interleave
# enters at 17 live decoders with a 28 / 48 band.
V14_C64_PDI_ENV: dict[str, str] = {
    "SGLANG_TPU_PDI_LIVE_THRESHOLD": "17",
    "SGLANG_TPU_PDI_LIVE_HIGH": "48",
    "SGLANG_TPU_PDI_LIVE_LOW": "28",
}

CONFIG = deepcopy(_FP8E_C64)
CONFIG["runtime_env"].update(V14_C64_ENV)
CONFIG["runtime_env"].update(V14_C64_EXTEND_META_ENV)
CONFIG["runtime_env"].update(V14_C64_HOST_CUTS_ENV)
CONFIG["runtime_env"].update(V14_C64_PDI_ENV)

# Mixed prefill + decode steps with the relay pad (the recipe already sets
# RELAY_PAD, EAGER_INT32_INPUTS and RELAY_AT_STEP_START): RELAY_PAD_MIXED lifts the
# relay pad's mixed-chunk refusal. Each step is exact; batch composition changes.
V14_C64_MIXED_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_RELAY_PAD_MIXED": "1",
}
CONFIG["runtime_env"].update(V14_C64_MIXED_ENV)

# The c64 visit-balanced expert layout, in logical expert ids (placement only,
# routing unchanged; LAYOUT_ROUTING stays "gate").
V14_C64_POST_LAYOUT_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_FUSED_EP_LAYOUT": "dsv41_flash_dp8_c64_visit.json",
}
CONFIG["runtime_env"].update(V14_C64_POST_LAYOUT_ENV)
CONFIG["server_args"]["enable_mixed_chunk"] = True

# Early admission (host-only, outputs unchanged): admission prefix matches held
# from the previous calc_priority pass and revalidated in O(1) (identity stamps),
# so the admission walk is reused instead of repeated. Needs
# CALC_PRIORITY_HELD_MATCH and PREFIX_MATCH_NO_COPY (both on in the base).
V14_C64_EARLY_ADMIT_ENV: dict[str, str] = {
    "SGLANG_TPU_EARLY_ADMIT_PREMATCH": "1",
}
CONFIG["runtime_env"].update(V14_C64_EARLY_ADMIT_ENV)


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

# HBM headroom for program loads after the server is ready: 0.848 instead of the
# FP8 Engram c64 base's 0.858.
CONFIG["server_args"]["mem_fraction_static"] = 0.848
