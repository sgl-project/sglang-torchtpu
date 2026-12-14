"""DeepSeek-V4.1-Flash + DSpark for AgentX at c256: FP8 Engram + the c256 feature set.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_v14_c256.py

deepseek_v41_flash_fp8e_c256.py plus these groups (each a dict below, so a run can
drop one):
- V14_C256_ENV: device and host keys for the c256 operating point (CSA2 and
  indexer options, the 144-row bucket's fused paths, int32 spec inputs, o-proj
  and push MoE options, mHC and Engram kernels, the verify tail + draft-KV writer
  program, slot-table mirrors, the attention work cap and PDI band);
- V14_C256_SWA_SC_ENV: SparseCore SWA pack for extend-sized publishes (bitwise);
- V14_C256_EXTEND_META_ENV: host-only extend metadata caches (outputs unchanged);
- V14_DRAFT_FP8_ENV: FP8 draft vocab projection and FP8 draft wo_a.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8e_c256 import (
    CONFIG as _FP8E_C256,
)

V14_C256_ENV: dict[str, str] = {
    # CSA2 exact-rows gather under the recipe's CSA2_MAX_RESIDENT_ROWS (bitwise).
    "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
    # The 144-row bucket's fused FP8 K write and main records, and its fused SWA
    # sort + pack (bitwise).
    "SGLANG_TPU_DSV41_B24_FUSED_PATHS": "1",
    "SGLANG_TPU_DSV41_SWA_PACK_144": "1",
    # Fused qb_rope on the 4096-row extend chunk (bitwise).
    "SGLANG_TPU_DSV41_QB_ROPE_ROWS_4096": "1",
    # Step-start row fields (exact).
    "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
    # int32 spec inputs with an int32 FutureMap (this recipe has no relay pad).
    "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
    "SGLANG_TPU_DSV41_INT32_FUTURE_MAP": "1",
    # No early mHC gate prep on >= 2048-row calls (bitwise).
    "SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE": "1",
    # The indexer's block visibility mask applied in its consumer (bitwise).
    "SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER": "1",
    # Dense-indexer K tiles that skip pages past every row (bitwise).
    "SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES": "1",
    # Prefix affinity for requests without a routed DP rank; routed requests (as
    # behind the session-affinity proxy) are unchanged.
    "SGLANG_TPU_DP_PROMPT_BACKLOG_UNROUTED": "1",
    # Owned per-layer outputs from the compiled verify stage (no eager unbind views).
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER": "1",
    # Ep-major push transport tables, stored ep-major by the table kernels.
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR": "1",
    # Engram extend-stage hash from shifted slices + a cumsum instead of T x n index
    # gathers (bitwise; relies on the default associative-scan emitter override).
    "SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS": "1",
    # mHC boundary + qa chain as one wide token tile at the 144 / 192-row decode
    # buckets (otherwise the generic FP8 path; not bitwise vs it: epilogue
    # numerics differ).
    "SGLANG_TPU_DSV41_MHC_QA_WIDE_ROWS": "144,192",
    # RoPE cos / sin rows computed once per forward and shared by the attention,
    # qb_rope, CSA2 and qa-chain epilogue sites (bitwise; the epilogue share needs
    # QA_KV_ROPE).
    "SGLANG_TPU_DSV41_SHARED_ROPE_ROWS": "1",
    # Exact VPU kernel for the mHC post at the declined posts (T >= 96: before Engram
    # layers and the final layer). Not bitwise end to end (next-layer mix_stats).
    "SGLANG_TPU_DSV41_MHC_EXACT_POST": "1",
    # Exact post only on extends of >= 1024 rows (fewer engagements only, bitwise).
    "SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS": "1024",
    # o-proj chip pair up to 144 rows per core (base 96): the T144 bucket pairs too
    # (bitwise vs the unpaired kernel; 56 MiB scoped VMEM above 112 rows).
    "SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS": "144",
    # The native MLP-sync cache also serves MIXED verify batches (host-only, exact:
    # drops three uncached H2D uploads per verifying rank; needs the scalar cache).
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED": "1",
    # Push without HBM staging at the t40 (draft) / t48 (target) buckets only
    # (bitwise; t >= 80 stays staged).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "49",
    # Slot-table mirrors + one page-start revalidation per spec step (host-only,
    # outputs unchanged).
    "SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": "1",
    "SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": "1",
    # Draft slot-table misses: one starts read, shared takes, ring upload reuse
    # (host-only).
    "SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN": "1",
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
    # csa2 SWA window blocks: one 128-aligned DMA per request row instead of the
    # per-element HBM gather (bitwise).
    "SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS": "1",
    # CSA2 SWA-only body: tile row maxima with keys on sublanes (bitwise).
    "SGLANG_TPU_DSV41_CSA2_SWA_TILE_MAX": "1",
    # SWA publish at the fused sort-pack buckets (T96/T144) takes the planned
    # SparseCore pack (bitwise).
    "SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS": "1",
    # Engram prefill gate returns the kernel 2-D rows, viewed in torch (no [T,4,D]
    # relayout); engages only at T4096 here, where it is bitwise.
    "SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT": "1",
    # Verify tail + DSpark draft-KV writer as one program (DP-shared decision). An
    # accept-path fusion: under simulated acceptance its engagement may differ
    # from real serving.
    "SGLANG_TPU_DSV41_WRITER_IN_TAIL": "1",
    # Chunk cuts on a 128-token grid (page-ceiled). Not bitwise: prefill split
    # numerics change.
    "SGLANG_TPU_CHUNK_GRID": "128",
    # Fused output projection: wo_b output windows in y's dead columns -> 384-row
    # extend tiles where they save a tile; bitwise vs 352.
    "SGLANG_TPU_DSV41_OPROJ_TILE_384": "1",
    # Chunked decode combine (T144): unrouted rows' slots read distinct rows instead
    # of one shared row (bitwise).
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_SPREAD": "1",
    # Engram-aware mHC seam at L0->L1 / L13->L14. Not bitwise.
    "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM": "1",
    # Engram seam on extends up to 4352 rows, carried-form zero y, and SWA page copy
    # through VMEM.
    "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_MAX_ROWS": "4352",
    "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y": "1",
    "SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM": "1",
    # Wide main records, the bounded gather_page_ids from 385 rows, and the one-bank
    # sorted FP8 index cache.
    "SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE": "1",
    "SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED_MIN_ROWS": "385",
    "SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK": "1",
    # Attention work cap 2.4e9 and the PDI live band LOW / HIGH 18 / 24.
    "SGLANG_DP_ATTN_WORK_CAP": "2400000000",
    "SGLANG_TPU_PDI_LIVE_LOW": "18",
    "SGLANG_TPU_PDI_LIVE_HIGH": "24",
    # FP8 vocab head 3-D dot, qb_rope in-VMEM row pad, and bounded gather_page_ids
    # (all exact).
    "SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_VMEM_ROW_PAD": "1",
    "SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED": "1",
    # Push MoE pad rows incl. 48: the one-pass decode combine skips unrouted rows at
    # T48 (bitwise).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": "16,32,48",
    # The mHC flat views (MHC_TAIL_GATHER_FLAT / MHC_STREAM_MEAN_FLAT) are not set
    # here.
}

# SparseCore SWA pack for extend-sized planned publishes (<= 4096 rows) with the
# rolled body (bitwise); SWA_SC_PACK / SWA_SC_PACK_ROLLED are its prerequisites
# (decode buckets in the fused swa_pack set keep that path).
V14_C256_SWA_SC_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_SWA_SC_PACK": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND": "1",
}

# Host-only extend metadata (bitwise): per-slot page-row cache, NumPy row builders,
# the zero-row extend memo and the one-step fill-id slice. No idle-peer memos (every
# c256 rank extends).
V14_C256_EXTEND_META_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE": "1",
    "SGLANG_TPU_DSV41_EXTEND_HOST_ROWS": "1",
    "SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA": "1",
    "SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE": "1",
}

CONFIG = deepcopy(_FP8E_C256)
CONFIG["runtime_env"].update(V14_C256_ENV)
CONFIG["runtime_env"].update(V14_C256_SWA_SC_ENV)
CONFIG["runtime_env"].update(V14_C256_EXTEND_META_ENV)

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
