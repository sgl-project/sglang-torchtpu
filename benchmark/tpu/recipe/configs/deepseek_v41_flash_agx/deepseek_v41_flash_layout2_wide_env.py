"""DeepSeek-V4.1-Flash layout 2 above c8: the runtime env the layout-2 c16 / c32 recipes add to LAYOUT2_ENV.

Values are literal (no import of the c4 recipe's later lines), in three groups:
- the c4 recipe's keys that deepseek_v41_flash_dspark_c8 leaves out: BAKE_SMALL_CONSTANTS, ACCEPT_IN_WRITER and the
  Engram TP8 column split (not bitwise; decode forwards of <= 64 rows split the wkv, larger ones keep the replicated
  wkv), plus its host cuts (LEAN_VERIFY_WINDOW acts on one-request windows only);
- the c4 r11x trial set (Perf Lab T-362 / T-368 on b4-mk2-cov-r11 / r11-notes), diagnostics off;
- L2_VERIFY_MK_EXPECT=none, which the decode buckets above 4 requests need (below).

Rows (6 verify rows per request). Engaged at every bucket: BAKE_SMALL_CONSTANTS, ACCEPT_IN_WRITER,
SIM_ACCEPT_ON_DEVICE, ENGRAM_HBM_TP8_DEDUP, HEAD_TOP1_LOCAL_ROWS, MARKOV_REPLICATED_ROWS, the step-start / memo /
launch host cuts. Up to 64 rows (bucket <= 10): ENGRAM_TP8_SPLIT, DECODE_VMEM_SEAM, MHC_RESIDUAL_ALIAS and the
expert loop (LOCAL_EXPERT_LOOP_MAX_ROWS; the push op above). Only at 6 / 12 / 18 / 24 rows: L2_VERIFY_MK
(l2_mk_program.VERIFY_ROWS), MHC_SIX_ROWS, MAIN_RECORDS_SMALL_FUSED (1-4 requests); at <= 24 rows: IDX_MAIN_Q_FENCE,
IDX_SCORER_V382; at <= 6 rows: IDX_FUSED_TOPK_MAX_ROWS=6. Each of these keeps its unfused path above its rows
(logged used=False), except that the megakernel's expected-engagement check fails the boot after warmup when an
expected segment stays unfused in any verify rows bucket (l2_verify_mk.check_engagement): with buckets of 6+
requests (36+ rows) it must be "none". Shifted mHC seams of 96+ rows must be multiples of 16 rows, so buckets of 16+
requests are multiples of 8.
"""

WIDE_ENV: dict = {
    # The c4 recipe's own keys (c4 only up to c8).
    "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
    "SGLANG_TPU_DSV41_ACCEPT_IN_WRITER": "1",
    "SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT": "1",
    # The c4 recipe's host cuts and top-k router choice (bitwise).
    "SGLANG_TPU_LEAN_FORWARD_ISOLATION": "1",
    "SGLANG_TPU_DSV41_LEAN_VERIFY_WINDOW": "1",
    "SGLANG_TPU_LEAN_BATCH_COPY": "1",
    "SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE": "1",
    # Diagnostics off (the layout-2 base turns them on).
    "SGLANG_TPU_CHECK_RECOMPILATION": "0",
    "SGLANG_TPU_CHECK_RECOMPILATION_SITES": "0",
    # The r11x set.
    "SGLANG_TPU_DSV41_DRAFT_CONTEXT_PP_FAST": "1",
    "SGLANG_TPU_DSV41_DRAFT_FB_MEMO": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "all",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_DEDUP": "1",
    "SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS": "1",
    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS": "6",
    "SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE": "1",
    "SGLANG_TPU_DSV41_IDX_SCORER_V382": "1",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK": "segment",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT": "0",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX": "split",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS": (
        "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,mk_dedup_vec=1,mk_combine1=1,"
        "mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,mk_stage_par=1"
    ),
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS_BY_LAYERS": (
        "3:mk_layer_loop=0,mk_rec_bufs=6,mk_combine1=1,mk_dedup_vec=1,mk_router_dots=1,mk_shared_after_dedup=1,"
        "mk_entry_prefetch=0,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,mk_stage_par=1;"
        "4:mk_layer_loop=0,mk_rec_bufs=12,mk_combine1=1,mk_dedup_vec=1,mk_router_dots=1,mk_shared_after_dedup=1,"
        "mk_entry_prefetch=0,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,mk_stage_par=1"
    ),
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS": "2-7,8-13,14-19,20-23,24-27,28-31,32-35,36-39",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER": "pallas_rmw_once",
    "SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST": "1",
    "SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED": "1",
    "SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS": "1",
    "SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE": "1",
    "SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO": "1",
    "SGLANG_TPU_DSV41_STEP_START_IN_DRAFT": "1",
    "SGLANG_TPU_DSV41_VERIFY_FB_MEMO": "1",
    "SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE": "1",
    "SGLANG_TPU_DSV41_VERIFY_WINDOW_NUMPY_STAGE": "1",
    # Buckets above 4 requests leave every segment unfused at their rows by design.
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT": "none",
}

# The logic these recipes ran on their own tree, which the merged tree keeps behind
# switches (each off by default): per-forward main-KV gather groups, the CSA2 sink in
# the packed SMEM operand, the gathered scorer's paired row store and the two-shot
# all-reduce's per-peer readiness, the dense scorer's live-page bound only with
# page skipping, one tail-table index-page replacement.
V2_LOGIC_ENV: dict = {
    "SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD": "1",
    "SGLANG_TPU_DSV41_CSA2_SINK_IN_SMEM": "1",
    "SGLANG_TPU_DSV41_SPARSE_LOGITS_PAIRED_STORE": "1",
    "SGLANG_TPU_TWOSHOT_PER_PEER_READY": "1",
    "SGLANG_TPU_DSV41_DENSE_LIVE_PAGES_ONLY_WITH_SKIP": "1",
    "SGLANG_TPU_DSV41_TAIL_TABLES_ONE_REPLACE": "1",
}
