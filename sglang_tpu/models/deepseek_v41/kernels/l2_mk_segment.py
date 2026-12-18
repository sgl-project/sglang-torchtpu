"""DeepSeek-V4.1-Flash Layout-2 decode / verify megakernel: one segment of plain layers in ONE pallas_call per device.

Rungs 1 and 2 of the CAM-2 ladder (planner report A-333 §3-5). A segment is the run of plain (non-index) layers between
two index layers: [3-7], [9-13], [15-19] (ratio-2 consumers) or [21-23], [25-27], [29-31], [33-35], [37-39] (ratio-1
consumers). Rung 1 is a segment of one layer, rung 2 a segment of 3 or 5. Every layer of the segment runs, per device
(rank r of the TP8 ("model",) mesh; chip = r // 2 = EP rank, chip-mate r ^ 1 = the moe-TP2 partner):

  K-9   MoE->attention mHC seam (shifted_post_pre_rms + _pre_gates) with the wqkv_a W8A8 + q/kv RMSNorm + kv RoPE epilogue
  qb    TP8 wq_b (FP8 per-row activations, the 8 local heads) + RoPE on each head's last 64 lanes
  csa2  attention over the layer's SWA window (pool pages, read only) and the main KV records the preceding index layer
        selected and gathered (query-local packed FP8 [T, 512, 128] + f32 scales + counts), sink, inverse RoPE
  1a    wo_a (TP8) -> wo_b (row-parallel) -> column-streamed reduce-scatter + all-gather folded into the K-10
        attention->MoE seam (+ gates, value RMSNorm)                                         [rung 1a, l2_mk_rung1a.py]
  1b    router (sqrtsoftplus, choice top-6) -> TP8 shared expert + the local EP4 expert loop (MXFP4 slab ring)
        -> owner-block reduce-scatter during the loop + pair-route all-gather -> y           [rung 1b, l2_mk_rung1b.py]

The mHC seams are shifted (K-9 of layer l folds layer l-1's MoE output y into the residual), so the state that crosses a
segment boundary is (y, residual, post, comb, pre): the preceding index layer's MoE output and the gates its K-10
produced. The segment returns the same state after its last layer, plus the new SWA KV row of every layer for a separate
local pool writer (the call reads the pools and aliases nothing: XLA copies any operand a remote-DMA kernel aliases,
F-0134). Collective id 21 (19 = rung 1a, 20 = rung 1b; none in use elsewhere at c0573d5a94 / main 18c0e66d2d).

Around an index layer (its selection and SparseCore record gather run in XLA between two calls) a call may enter at its
first layer's attention (enter="attention": q and kv are inputs) and may end with the next layer's K-9 seam and qa
epilogue (exit "index_pre": that layer's input, residual, gates, q_lora and kv are outputs, as the serving boundary into
it returns them). Neither changes a layer's arithmetic.

Inside the call:
  * One entry barrier: signal the 7 peers at entry, wait just before the first remote write (layer 0's first wo_b
    partial, after K-9, qb and attention), so arrival skew hides under a whole layer's local work. With mk_k9_derep
    the first remote write is layer 0's K-9 qy gather, and the wait moves there. Later layers need no
    barrier: a rank reaches layer l+1's first send only after every rank finished layer l's last receive (each layer's
    all-gathers depend on every rank's partials), so no pad is overwritten early.
  * Layers run in a traced loop (`mk_layer_loop`, default on): the code is one layer body whatever L is (F-0008 IMEM
    overlay). Per-layer weights stay separate HBM operands; DMA sources are picked per layer by pl.when.
  * Every large weight but the mix weights overlays the 3-slot expert ring (u32 views) by phase:
        slot 0: wqkv_a K-half 0 -> wo_a              -> experts      B-part: router weight
        slot 1: wqkv_a K-half 1 -> wo_b              -> experts      B-part: router weight (rest)
        slot 2: wq_b            -> shared w13        -> experts      B-part: shared w2
    and the K-9 / K-10 mix weights share one 5 MiB buffer. The shared w13 rows are 576 u32 lanes: lanes 0-511 go to
    slot 2 and the last 64 to a 0.6 MiB buffer, as Mosaic refuses a DMA slice of a ring slot not 128-lane aligned. The
    first column
    (K-9 / qb / router / shared w2 weights) of layer l+1 is issued right after layer l's expert loop, under its y
    all-gather (`mk_prefetch`, rung 2's cross-layer prefetch; layer 0 and mk_prefetch=0 issue it at layer start, in
    the order it is consumed); the second column as soon as the first is consumed, so it lands under K-9 / qb /
    attention.
  * Attention is csa2's math on the high-level MXU API: one Mosaic kernel cannot mix csa2's low-level MXU ops with the
    jnp.dot the rest of the layer uses (F-0183). Per request: the 4-page SWA window (masked to the causal window, this
    step's kv rows overlaid from VMEM with `swa_overlay`), one [48, 512] x [256, 512]^T QK; per row the packed FP8 records
    are unpacked exactly as csa2 does, QK and PV against them, the sink-softmax in exp2 with csa2's bf16 roundings, the
    SWA PV per request, inverse RoPE on the last 128 lanes.
  * 1a and 1b are the drafted rungs' protocols (collective semaphores per kind, f32 fixed-order sums, every rank's
    outputs bit-identical, tail flush of every y block, F-0236). The y-independent half of each seam
    (rmix_j = sum_i comb[i, j] * residual_i) runs under a DMA wait: K-10's under the wo_b reduce-scatter round, the next
    layer's K-9's under the first expert slabs.

Numerics vs the unfused chain: f32 association only (split-K dots, the residual update on the VPU, the all-reduces' sum
order, attention's QK/PV as single dots), plus bf16(fp8) x fp8 dots where XLA's fp8 x fp8 linears round on TPU
(F-0135). Not bit-exact: GSM8K gate before serving (F-0115, F-0159).
"""

from __future__ import annotations

import functools
import math
from typing import Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.pallas_hbm_pin import with_hbm_pins

COLLECTIVE_ID = 21
WORLD = 8  # TP8 over the 8 TensorCores of one tpu7x 2x2x1 host
CHIPS = WORLD // 2
HIDDEN = 5120
MULT = 4  # mHC streams
WIDTH = MULT * HIDDEN
MIXES = MULT * (MULT + 2)
HEADS_LOCAL = 8
HEAD_DIM = 512
KA = HEADS_LOCAL * HEAD_DIM  # wo_a's K per rank
O_RANK = 1024
CHUNK = HIDDEN // WORLD  # 640 reduce-scatter columns per owner
Q_RANK = 1280
KV_DIM = 512
QA_N = Q_RANK + KV_DIM
EXPERTS = 384
N_LOCAL = 96
TOPK = 6
QB = 512
INTER_HALF = 1152
INTER_PAD = 1536
SHARED_LOCAL = 2304 // WORLD
FP8_MAX = 448.0
ROUTED_SCALE = 1.5
RENORM_EPS = 1e-20
SWIGLU_LIMIT = 10.0
HC_POST_MULT = 2.0
LANE = 128
SH13_MAIN = 2 * SHARED_LOCAL // LANE * LANE  # 512: the 128-lane-aligned part of a shared w13 row in ring slot 2
# Shared w13 column counts the kernel takes: as stored (576), or zero-padded to whole lane tiles at load (640)
SH13_FORMS = (2 * SHARED_LOCAL, -(-2 * SHARED_LOCAL // LANE) * LANE)
CH = HIDDEN // LANE  # 40 lane chunks per hidden row: a y owner block is [Rc * 40, 128] f32 (row-packed)
NORM_COLS = 256  # the production seam's collapse_columns
QA_CHUNK = 256  # qa_chain.CHUNK_N
N_QA = QA_N // QA_CHUNK
MIX_CHUNKS = 16  # mix weight [20480, 128] bf16 = u32 [10240, 128] -> 16 x [640, 128]
GATE_CHUNKS = 20  # router weight [5120, 384] bf16 (Perf Lab form) = u32 [2560, 384] -> 20 x [128, 384]
GATE_PER_B = 13  # router chunks per ring B-part ([144, 5120] u32)
GATE_T_PIECES = 3  # router weight [384, 5120] bf16 (serving's nn.Linear form) = u32 [192, 5120] -> 3 x [64, 5120]
ENTER_MODES = ("pending_y", "residual", "attention")
_ENTER_SUFFIX = {"pending_y": "", "residual": "_res", "attention": "_att"}  # of the kernel's name
# "index_pre": after its last layer the call runs the next (index) layer's K-9 seam and qa epilogue and stops
EXIT_MODES = ("pending_y", "index_pre")
EXIT_BIG = ("attn_mix", "qa_w")  # the exit layer's streamed weights (its small ones: the slab's row L)
ENGRAM_INS = ("eg_kv", "eg_w")  # exit_engram: the exit layer's Engram kv rows and gate weight (VMEM)
ENGRAM_MAX_ROWS = 12  # eg_kv's VMEM (16 rows x 50 KiB) fits the 12 MiB headroom there; 18 / 24 rows (32) do not
MAX_ROWS = 32  # base-program regime: residual, pads and expert outputs live in VMEM
ROWS_PER_REQUEST = 6  # DSpark verify: 5 drafts + 1; one CSA2 tile per request
MAX_SELECTED = 512
SWA_PAGE = 64
SWA_PAGES = 4  # csa2 window: 4 pages = 256 keys from the window's aligned start
SWA_KEYS = SWA_PAGE * SWA_PAGES
SWA_WINDOW = 128
MIN_SLOTS = 3  # expert ring slots (production's d3); max(3, expert_loop_depth)
REC_BUFS = 3  # gathered-record rows in flight (256 KiB each); v8: the mk_rec_bufs default
VMEM_CAP = 62 << 20  # the scoped limit the kernel asks for at most
LOG2E = math.log2(math.e)

# Per-layer weights `segment_call` reads from each entry of `layers` (the Perf Lab pack's names, local shards).
LAYER_WEIGHTS = (
    "attn_mix",  # [20480, 128] bf16  K-9 mix weight (shifted_post_pre_rms.pack_mix_weight of hc_attn_fn)
    "attn_scale",  # [3] f32
    "attn_base",  # [24] f32
    "attn_norm",  # [5120] bf16       attention input RMSNorm
    "qa_w",  # [5120, 1792] fp8     wqkv_a (replicated), [K, N]
    "qa_s",  # [1792] f32
    "q_norm",  # [1280] bf16
    "kv_norm",  # [512] bf16
    "wq_b",  # [1280, 4096] fp8     this rank's 8 heads (column-parallel)
    "wq_b_s",  # [4096] f32
    "sink",  # [1, 8] f32           attention sink row (SGLANG_TPU_DSV41_ATTN_SINK_ROW)
    "swa",  # [pages, 64, 512] bf16 this layer's SWA pool, READ ONLY (the writer publishes `kv` after the call)
    "wo_a",  # [4096, 1024] fp8     this rank's o-group
    "wo_a_s",  # [1024] f32
    "wo_b",  # [1024, 5120] fp8     row-parallel shard
    "wo_b_s",  # [5120] f32
    "ffn_mix",  # [20480, 128] bf16  K-10 mix weight
    "ffn_scale",  # [3] f32
    "ffn_base",  # [24] f32
    "ffn_norm",  # [5120] bf16
    "gate_w",  # [5120, 384] bf16    router
    "gate_bias",  # [384] f32
    "sh_w13",  # [5120, 576] fp8     TP8 shared expert, [gate_r | up_r]; or zero-padded [5120, 640] (SH13_FORMS)
    "sh_s13",  # [576] f32
    "sh_w2",  # [288, 5120] fp8
    "sh_s2",  # [5120] f32
)
# Streamed from HBM by the kernel (one operand per layer each); the rest go into one small f32 slab per layer.
_BIG = ("attn_mix", "qa_w", "wq_b", "swa", "wo_a", "wo_b", "ffn_mix", "gate_w", "sh_w13", "sh_w2")
_SMALL = (
    ("qa_s", QA_N), ("q_norm", Q_RANK), ("kv_norm", KV_DIM), ("wq_b_s", KA), ("sink", HEADS_LOCAL), ("wo_a_s", O_RANK),
    ("wo_b_s", HIDDEN), ("attn_scale", 3), ("attn_base", MIXES), ("attn_norm", HIDDEN), ("ffn_scale", 3),
    ("ffn_base", MIXES), ("ffn_norm", HIDDEN), ("gate_bias", EXPERTS), ("sh_s13", 2 * SHARED_LOCAL), ("sh_s2", HIDDEN),
)  # fmt: skip
# Routed-expert tables (local_expert_loop / fused_moe_v2 MXFP4 layout), this device's EP shard.
EXPERT_TABLES = ("w1", "w2", "s1", "s2")
DEFAULT_CFG = dict(expert_loop_depth=3, mk_prefetch=2, mk_layer_loop=1, mk_strided=1, mk_vmem_mib=None, mk_ar_prefetch=0,
                   mk_k9_derep=0, mk_rec_bufs=REC_BUFS, mk_entry_prefetch=0, mk_combine1=0, mk_shared_after_dedup=0,
                   mk_router_dots=0, mk_dedup_vec=0, mk_gates_late=0, mk_att_pipe=0, mk_no_bounds=0,
                   mk_stage_par=0, mk_trow_in=0, mk_replicas=0, mk_rep_probe=0, mk_slab_split=0,
                   mk_att_entry_order=0, mk_ar1_topo=0, mk_c1_bf16=0,
                   mk_trow_out=0, mk_drop_shw13t=0, mk_hide_cmeta=0, mk_hoist_cs=0,
                   mk_att_vreg_opt=0, mk_att_flat_u32=0, mk_att_stack_96r=0, mk_exit_engram=0)  # fmt: skip
# mk_replicas (Perf Lab K-25 pack v20 mk_replicas / mk_rep_plan, OPT-82 V-455): replicated expert slots over the 4 EP
# ranks, R = slots / 4 per rank. EP rank h's R flexible experts of each layer (local slots listed per layer in REP_FLEX)
# also sit on EP rank h + 1, in its replica slots N_LOCAL + k (REPLICA_TABLES: the primaries' forms, [L * R, ...]).
REP_SLOTS = (0, 16, 32)
REPLICA_TABLES = ("rw1", "rw2", "rs1", "rs2")
# [L * CHIPS * R] i32 SMEM: EP rank h's k-th flexible local slot of call layer l at (l * CHIPS + h) * R + k.
REP_FLEX = "rflex"
SHARED_SLOT = 2  # ring slot whose A / B parts hold the shared w13 / w2 at the MoE start (mk_shared_after_dedup)
DEDUP_BIG = 4096.0  # mk_dedup_vec: "no pick" position (every real position is < 8 * 3 * 6 + 6)
WOB_AR_SLOT = 3  # mk_ar_prefetch 2: the 4th ring slot (expert_loop_depth 4) takes the next layer's wo_b at the MoE AR
# mk_k9_derep 1: wqkv_a column chunk c (QA_CHUNK lanes, c < N_QA = 7) is streamed and multiplied by rank c only, into
# lanes 0..QA_CHUNK of ring slots 0 / 1 (its two K halves, QA_PIECES row pieces each); rank 7 owns no chunk
QA_PIECES = 4
QA_PIECE_ROWS = 640 // QA_PIECES  # u32 rows of a K-half piece (4 FP8 rows per u32 row)
# mk_l01 (K-25 v24 OPT-101 V-534; SGLANG_TPU_DSV41_L2_VERIFY_MK_L01): layers 0 + 1 of the forward as one call. Layer 0
# enters from the embedding rows (y_in; no residual stage-in): its K-9 folds them into all 4 streams (hc_broadcast)
# and, as serving's combine with no pre yet, normalizes stream 0. Both layers run ratio-0 attention (SWA window only,
# no record DMA or main QK / PV; this step's kv rows overlaid from VMEM). Layer 1's K-9 applies its Engram gate between
# the y fold and the collapse (engram_tp8_split.split_gate_local in-kernel): the lookup's packed MXFP4 rows (egr, [g,
# 896] i32: the [T, 816] pack padded to whole tiles with zero words / rows) are decoded at entry into fp8_linear's
# per-row FP8 codes (egx, K' order below); the rank's wkv split slice (egk, [5 * 6144, 640] fp8: chunk c = kv block c's
# 640 columns, rows in K' order, laid out at load) streams through EG_BUFS VMEM buffers into the GEMV (mk_l01_eg_at 0:
# in layer 1's K-9; 1: in layer 0's o-proj, under its reduce-scatter round); the rank's key partials and value slice
# are all-gathered (in-kernel remote DMA) and every rank finishes the gate for whole rows (partials summed in rank
# order). The collapse uses the incoming pre (HcState.with_residual keeps pre across the Engram write).
# K' order: decoded slab j (nibble j for MXFP4, byte j for FP8, of every payload word) at lanes
# [payload * j, payload * (j + 1)), lane raw_words * c + w = value slabs * w + j of hash column c,
# i.e. K' = payload * j + raw_words * c + w <- K = 256 c + slabs * w + j.
# mk_l01 = 1: MXFP4 (32 payload words/col, 8 slabs, 816 words/row -> [g, 896] i32).
# mk_l01 = 2: FP8 e4m3fn (64 payload words/col, 4 slabs, 1584 words/row -> [g, 1664] i32).
EG_COLS = 24  # hash columns (n-gram 2..4 x 8 heads)
EG_DIM = 256
EG_BLOCK = 32  # MXFP4 / FP8 scale block
EG_RAW_WORDS = EG_DIM // 8  # 32 MXFP4 payload words per column (8 E2M1 codes each)
EG_RAW_WORDS_FP8 = EG_DIM // 4  # 64 FP8 payload words per column (4 E4M3FN bytes each)
EG_SCALE_WORDS = EG_DIM // EG_BLOCK // 4  # 2 words of 4 E8M0 scale bytes per column
EG_PAYLOAD = EG_COLS * EG_RAW_WORDS  # 768
EG_PAYLOAD_FP8 = EG_COLS * EG_RAW_WORDS_FP8  # 1536
EG_ROW_WORDS = EG_COLS * (EG_RAW_WORDS + EG_SCALE_WORDS)  # 816
EG_ROW_WORDS_FP8 = EG_COLS * (EG_RAW_WORDS_FP8 + EG_SCALE_WORDS)  # 1584
EG_SW = EG_COLS * EG_SCALE_WORDS  # 48
EG_SLABS = 8  # E2M1 codes per payload word
EG_SLABS_FP8 = 4  # E4M3FN bytes per payload word
EG_K = EG_COLS * EG_DIM  # 6144
EG_PART = HIDDEN // WORLD  # 640: this rank's slice of each kv block
EG_CHUNKS = MULT + 1  # kv = [key stream 0..3 | value], one GEMV chunk per block
EG_N = EG_CHUNKS * EG_PART  # 3200
EG_BUFS = 2  # wkv chunk buffers ([1536, 640] u32 = 3.75 MiB each)
EG_KP = 768  # K rows per GEMV dot piece
L01_MODES = (0, 1, 2)  # 0 off, 1 MXFP4 packed rows, 2 FP8 packed rows
L01_EG_AT = (0, 1)
L01_INS = ("egr", "egw", "egs", "egk")  # mk_l01 / mk_exit_engram Engram operands (egk in HBM, the rest VMEM)
# Piece-streamed wkv double buffer for mk_exit_engram (L14 in L8-13 exit): 4 quarters of 384 u32 rows
# (= 2 * EG_KP = 1536 fp8 rows, 960 KiB each; 2 * 960 KiB = 1.875 MiB vs 7.50 MiB), keeping L=6 rec_bufs=12
# stage_par=1 comfortably below VMEM_CAP with bit-identical dot summation order to V-607.
EG_EXIT_QUARTERS = 4
EG_EXIT_QROWS = (EG_K // 4) // EG_EXIT_QUARTERS  # 384 u32 rows


def _small_layout():
    """{name: (lane offset, length)} in the per-layer f32 slab, every entry 128-lane aligned; total lanes."""
    out, off = {}, 0
    for name, n in _SMALL:
        out[name] = (off, n)
        off += -(-n // LANE) * LANE
    return out, off


SMALL_LAYOUT, SMALL_LANES = _small_layout()


class SegmentOut(NamedTuple):
    # exit="index_pre": y is the exit layer's normed attention input x and (residual, post, comb, pre) its K-9's
    # residual and attention gates, as the serving boundary into that layer returns them
    y: jax.Array  # [T, 5120] bf16   the last layer's MoE output (after its all-reduce), pending for the next K-9
    residual: jax.Array  # [T, 20480] bf16
    post: jax.Array  # [T, 4] f32
    comb: jax.Array  # [T, 4, 4] f32
    pre: jax.Array  # [T, 4] f32
    kv: jax.Array  # [L, T, 512] bf16  each layer's new SWA row (kv_norm + RoPE), for the local pool writer
    capture: jax.Array | None = None  # [T, n * 5120] bf16  DSpark stream mean of capture_layers[k] at lanes k * 5120
    exit_q_lora: jax.Array | None = None  # [T, 1280] bf16  exit="index_pre": the exit layer's normed q_lora
    exit_kv: jax.Array | None = None  # [T, 512] bf16  and its kv (kv_norm + RoPE; its SWA row, not written here)


def rows_supported(rows: int) -> bool:
    """Verify buckets of whole 6-row requests up to the base-program row cap: 6 / 12 / 18 / 24 / 30."""
    return 0 < rows <= MAX_ROWS and rows % ROWS_PER_REQUEST == 0


def dims(rows: int, n_layers: int, swa_cols: int, depth: int = 3, sh13_cols: int = SH13_FORMS[0],
         rec_bufs: int = REC_BUFS) -> dict:  # fmt: skip
    """t rows; tp expert-loop rows (8-aligned, LOOP_ROW_ALIGN); g seam / attention rows (16-aligned: bf16 tiles);
    rc rows per y owner block; nt CSA2 tiles (= requests); sh13 the shared w13 operand's columns (SH13_FORMS); rec
    record-row buffers (mk_rec_bufs, at most t: rows beyond the step's never use one)."""
    tp = -(-rows // 8) * 8
    g = -(-rows // 16) * 16
    return dict(t=rows, tp=tp, g=g, rc=tp // WORLD, blk=(tp // WORLD) * CH, nt=rows // ROWS_PER_REQUEST,
                L=n_layers, C=swa_cols, slots=max(MIN_SLOTS, depth), sh13=sh13_cols,
                rec=min(int(rec_bufs), rows))  # fmt: skip


def _scalar_layout(d) -> dict:
    """Offsets in the packed per-step SMEM i32 operand: positions [t], starts [nt + 1], swa_meta [nt * (2 + C)],
    counts [t], live rows [1]. (Layer kinds are a separate scalar-prefetch operand: per call, not per step.)"""
    t, nt, c = d["t"], d["nt"], d["C"]
    pos, st = 0, t
    meta = st + nt + 1
    cnt = meta + nt * (2 + c)
    live = cnt + t
    return dict(pos=pos, st=st, meta=meta, cnt=cnt, live=live, size=live + 1)


def _ring_dims():
    from sglang_tpu.moe.pallas.fused_moe_v2.host import PACK4, fp4_scale_rows
    from sglang_tpu.moe.pallas.fused_moe_v2.kernel import FP4_OUTPUT_CHUNK

    ring_half = -(-INTER_HALF // FP4_OUTPUT_CHUNK) * FP4_OUTPUT_CHUNK
    return dict(
        ring_half=ring_half,  # 1280: a slot's A-part is [640, 2560] u32
        k_rows=HIDDEN // PACK4,  # 640 u32 rows of a w1 slab
        w2_rows=INTER_HALF // PACK4,  # 144: a slot's B-part is [144, 5120] u32
        s1_rows=fp4_scale_rows(HIDDEN, QB, padded=True),
        s2_rows=fp4_scale_rows(INTER_PAD, QB, padded=True),
        nb1=HIDDEN // QB,
        nb2=-(-INTER_HALF // QB),
    )


def _stage_slots(d) -> int:
    """rstage slots: 2 (the ring), or with mk_stage_par one per staged stream (y + MULT residual streams) less the
    buffers borrowed for staging, which are idle at entry (before layer 0's o-proj / router) and at exit: xg (exactly
    [t, HIDDEN] bf16 when not flat_u32; its all-gather sends and arrivals are waited inside each layer) and, when
    tp == t, xs. Borrowing keeps r24 at one extra slot (build_call keeps the ring where even that takes the 12 MiB
    headroom)."""
    if not d.get("stage_par"):
        return 2
    return MULT + 1 - (0 if d.get("flat_u32") else 1) - (1 if d["tp"] == d["t"] else 0)


def _scratch(d):
    """[(name, scratch spec)] in call order (budget: vmem_budget)."""
    rd = _ring_dims()
    t, tp, g, blk = d["t"], d["tp"], d["g"], d["blk"]
    f32, bf16, i32, u32 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint32
    V, S, D = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    return [
        # ---- state carried across layers
        ("res", V((g, WIDTH), bf16)),  # the residual, rows >= t zero
        ("gl", V((MIXES, LANE), f32)),  # gates, tokens on lanes: post 0-3, comb[i, j] 4 + 4i + j, pre 20-23
        ("ynat", V((g, HIDDEN), f32)),  # y (bf16 values), rows >= t zero
        ("rmix", V((MULT, g, HIDDEN), f32)),  # sum_i comb[i, j] * residual_i of the next seam
        ("val", V((g, HIDDEN), bf16)),  # collapsed, normed seam value: attention input (K-9) / MoE input (K-10)
        # entry / exit DMA staging of y and the residual streams (exact t rows); mk_stage_par: one buffer per stream,
        # the last ones borrowed from xg / xs (_stage_slots)
        ("rstage", V((_stage_slots(d), t, HIDDEN), bf16)),
        ("mh", V((MIXES, LANE), f32)),
        ("sqh", V((1, LANE), f32)),
        # ---- K-9 epilogue, qb, attention
        ("qy", V((g, QA_N), bf16)),
        ("qlr", V((g, Q_RANK), bf16)),
        ("kvr", V((g, KV_DIM), bf16)),
        # RoPE'd q, then in place the attention output: row 8t + h, as HEAD_DIM / 128 lane blocks (Mosaic's strided
        # sublane stores / loads need a 128-lane base memref)
        ("q3", V((HEAD_DIM // LANE, g * HEADS_LOCAL, LANE), f32)),
        ("swin", V((2, SWA_PAGES, SWA_PAGE, HEAD_DIM), bf16)),  # SWA window per tile, 2 banks
        ("rec", V((d["rec"], MAX_SELECTED, LANE), i32)),  # one row's gathered records per buffer (mk_rec_bufs)
        ("dec", V((MAX_SELECTED, HEAD_DIM), jnp.float8_e4m3fn)),  # the row's records unpacked (keys x dims)
        # ---- 1a (o-proj reduce-scatter / all-gather + K-10)
    ] + ([  # mk_att_flat_u32: pack [t, 640] bf16 as contiguous [5t // 2, 128] u32 for AR #1 remote DMAs
        ("part_g", V((g // 2, CHUNK), u32)),
        ("send_t", V((WORLD, (CHUNK // LANE) * (t // 2), LANE), u32)),
        ("rs_pad", V((WORLD, (CHUNK // LANE) * (t // 2), LANE), u32)),
        ("xg", V((WORLD, (CHUNK // LANE) * (t // 2), LANE), u32)),
        ("xpad", V((g // 2, CHUNK), u32)),
    ] if d.get("flat_u32") else [
        ("part_g", V((g, CHUNK), bf16)),
        ("send_t", V((WORLD, t, CHUNK), bf16)),
        ("rs_pad", V((WORLD, t, CHUNK), bf16)),
        ("xg", V((t, HIDDEN), bf16)),
        ("xpad", V((g, CHUNK), bf16)),
    ]) + [
        ("rsq_s", V((WORLD, g, LANE), f32)),
        ("vsq_s", V((WORLD, g, LANE), f32)),
        ("proj_s", V((WORLD, g, LANE), f32)),
        # ---- 1b (router, experts, y owner blocks)
        ("xs", V((tp, HIDDEN), bf16)),
        ("sc_v", V((tp, EXPERTS), f32)),
        ("ch_v", V((tp, EXPERTS), f32)),
        ("wk_v", V((tp, TOPK), f32)),
        ("ik_v", V((tp, TOPK), i32)),
    ] + ([] if d.get("drop_shw13t") and d.get("dedup_vec") else [
        ("ids_v", V((tp, LANE), i32)),
        ("wts_v", V((tp, LANE), f32)),
        ("ids_s", S((tp, LANE), i32)),
        ("wts_s", S((tp, LANE), f32)),
    ]) + [
        ("own", S((WORLD,), i32)),
        ("blk_end", S((WORLD,), i32)),
    ] + ([] if d.get("drop_shw13t") and d.get("dedup_vec") else [
        ("seen", S((N_LOCAL,), i32)),
        ("lid", S((N_LOCAL,), i32)),
        ("wmat", S((N_LOCAL * tp,), f32)),
        ("cnt", S((1,), i32)),
    ]) + [
        ("w1r", V((d["slots"], rd["k_rows"], 2 * rd["ring_half"]), u32)),
        ("w2r", V((d["slots"], rd["w2_rows"], HIDDEN), u32)),
        ("s1r", V((d["slots"], rd["s1_rows"], 2 * rd["ring_half"]), f32)),
        ("s2r", V((d["slots"], rd["s2_rows"], HIDDEN), f32)),
        ("mixb", V((WIDTH // 2 // MIX_CHUNKS, MIX_CHUNKS * LANE), u32)),  # K-9 then K-10 mix weight, 16 x [640, 128]
    ] + ([] if d.get("drop_shw13t") and d["sh13"] == SH13_FORMS[1] else [
        # TP8 shared-expert w13 K halves (u32 [640, 576] each): lanes 0-511 go to ring slot 2, the rest of the stored row
        # here, because a 576-lane DMA slice of the 128-lane-tiled ring is not tile-aligned (Mosaic refuses it)
        ("shw13t", V((2, HIDDEN // 2 // 4, d["sh13"] - SH13_MAIN), u32)),
    ]) + [
        ("acc", V((tp, HIDDEN), f32)),
        ("sh_o", V((tp, HIDDEN), f32)),
    ] + ([  # mk_combine1: the 1-level combine's buffers instead of the 2-level route's (stA .. cown)
        ("c1_st", V((WORLD - 1, blk, LANE), bf16 if d.get("c1_bf16") else f32)),  # partial of close-order block j
        ("c1_rx", V((WORLD, blk, LANE), bf16 if d.get("c1_bf16") else f32)),  # owner's block from every rank (slot me: own)
    ] if d.get("combine1") else [
        ("stA", V((4, blk, LANE), f32)),
        ("rxA", V((CHIPS, blk, LANE), f32)),
        ("stB", V((3, blk, LANE), f32)),
        ("rxB", V((CHIPS, blk, LANE), f32)),
        ("cown", V((blk, LANE), f32)),
    ]) + [
        ("agb", V((WORLD, blk, LANE), bf16)),
        ("yst", V((tp * CH, LANE), f32)),
        # ---- DMA semaphores: one per (kind, chunk); every one is waited before its buffer is reused
        ("sem_st", D((MULT + 1 if d.get("stage_par") else 2,))),  # entry / exit staging
        ("sem_qa", D((2, N_QA))),  # wqkv_a K-halves
        ("sem_mix", D((MIX_CHUNKS,))),  # K-9 then K-10 mix weight (mixb)
        ("sem_wqb", D((2,))),
        ("sem_gate", D((GATE_CHUNKS,))),
        ("sem_sh", D((3,))),  # shared w2, w13 halves
        ("sem_woa", D((KA // QB,))),
        ("sem_wob", D((WORLD,))),
        ("sem_pg", D((2, SWA_PAGES))),
        ("sem_rec", D((d["rec"],))),
        ("rsem", D((d["slots"], 4))),  # expert slabs
        ("lsem", D((2,))),  # router ids / weights VMEM -> SMEM
        ("rs_send", D((WORLD,))),
        ("rs_recv", D((WORLD,))),
        ("ag_send", D((WORLD,))),
        ("ag_recv", D((WORLD,))),
    ] + ([  # mk_combine1
        ("c1_ss", D((WORLD - 1,))),  # reduce-scatter sends by close position j
        ("c1_rs", D((WORLD,))),  # reduce-scatter arrivals by sender rank
        ("c1_sg", D((WORLD,))),  # all-gather sends by peer offset k (0 unused)
        ("c1_rg", D((WORLD,))),  # all-gather arrivals by owner rank
    ] if d.get("combine1") else [
        ("sA", D((4,))),
        ("rA", D((CHIPS,))),
        ("sB", D((3,))),
        ("rB", D((CHIPS,))),
        ("sC", D((4,))),
        ("rC", D((WORLD,))),
        ("sF", D((3,))),
    ]) + ([  # mk_k9_derep: the qy chunk all-gather (only then, so the knob off keeps v6's program)
        ("qa_send", D((WORLD,))),  # by peer offset k (0 unused)
        ("qa_recv", D((N_QA,))),  # by chunk (= owner rank)
    ] if d.get("derep") else []) + ([  # mk_dedup_vec (only then, so the knob off keeps v10's program)
        ("dv_meta", V((2 if d.get("hide_cmeta") else 8, LANE), i32)),  # row 0: lid; row 1: blk_end (lane 7 = n_u); row 2 (8-row): n_u
        ("dv_meta_s", S((2 if d.get("hide_cmeta") else 8, LANE), i32)),
        ("dv_w", V((tp, LANE), f32)),  # routed weight of (row, local expert on lanes)
    ] if d.get("dedup_vec") else []) + ([  # mk_gates_late bit 1: K-9's mix projection, gated in the o-proj RS round
        ("k9p_s", V((g, LANE), f32)),  # K-9's proj
        ("k9sq_s", V((g, 1), f32)),  # K-9's sum of squared residual
    ] if int(d.get("gates_late", 0)) & 1 else []) + ([  # mk_att_pipe / mk_att_vreg_opt: second decode buffer
        ("dec2", V((MAX_SELECTED, HEAD_DIM), jnp.float8_e4m3fn)),  # odd rows' records unpacked (even rows: dec)
    ] if d.get("att_pipe") or d.get("att_vreg_opt") else []) + ([  # mk_hoist_cs: step-constant cos/sin lanes
        ("cs_lanes", V((2, g, LANE), f32)),
    ] if d.get("hoist_cs") else []) + ([  # mk_l01 / mk_exit_engram (only then, so the knob off keeps the program)
        ("egx", V((g, EG_K), bf16)),  # the Engram rows' FP8 codes (as bf16, K' order), rows >= t zero
        ("egxs", V((g, LANE), f32)),  # their per-row scale (every lane)
        ("egkv", V((g, EG_N), bf16)),  # this rank's kv slice [key 0..3 | value], 640 columns each
        ("egwb", V((EG_BUFS, EG_EXIT_QROWS if d.get("exit_eg") else EG_K // 4, EG_PART), u32)),
        ("egv", V((g, HIDDEN), bf16)),  # every rank's value slice (rank r at columns 640 r ..)
        ("egp", V((WORLD, g, LANE), f32)),  # every rank's key partials (lanes 0-3 sum key^2, 4-7 sum h w key)
        ("sem_egw", D((EG_BUFS,))),
        ("eg_send", D((WORLD,))),  # value slice all-gather by peer offset k (0 unused)
        ("eg_recv", D((WORLD,))),
        ("egp_send", D((WORLD,))),  # partials all-gather
        ("egp_recv", D((WORLD,))),
    ] if d.get("l01") or d.get("exit_eg") else [])


def _padded_bytes(shape, itemsize) -> int:
    """sglang_tpu.kernels.vmem_limit.padded_bytes: (sublane, 128-lane) tiles."""
    shape = tuple(int(x) for x in shape) or (1,)
    lanes = -(-shape[-1] // 128) * 128
    sub = 8 * max(1, 4 // itemsize)
    rows = -(-(shape[-2] if len(shape) > 1 else 1) // sub) * sub
    lead = math.prod(shape[:-2]) if len(shape) > 2 else 1
    return lead * rows * lanes * itemsize


def _io_vmem(d, enter="pending_y", exit_mode="pending_y") -> dict:
    """VMEM-resident operands (inputs and outputs Pallas places in VMEM)."""
    t, g, n_layers = d["t"], d["g"], d["L"]
    out_r = t if d.get("trow_out") else g
    gl_c = t if d.get("trow_out") else LANE
    exit_pre = exit_mode == "index_pre"
    first = {
        "pending_y": {},
        "residual": {"qlr_in": _padded_bytes((g, Q_RANK), 2), "kv_in": _padded_bytes((g, KV_DIM), 2)},
        "attention": {"q_in": _padded_bytes((g * HEADS_LOCAL, HEAD_DIM), 2), "kv_in": _padded_bytes((g, KV_DIM), 2)},
    }[enter]
    last = {"qlr_out": _padded_bytes((out_r, Q_RANK), 2), "kvx_out": _padded_bytes((out_r, KV_DIM), 2)} if exit_pre else {}
    if d.get("engram"):
        last.update(eg_kv=_padded_bytes((g, (MULT + 1) * HIDDEN), 2), eg_w=_padded_bytes((MULT, HIDDEN), 4))
    eg_mode = int(d.get("l01") or d.get("exit_eg") or 0)
    if eg_mode:  # mk_l01 / mk_exit_engram: Engram rows, gate weight and wkv column scales (VMEM operands)
        eg_payload = EG_PAYLOAD_FP8 if eg_mode == 2 else EG_PAYLOAD
        last.update(egr=_padded_bytes((g, eg_payload + LANE), 4), egw=_padded_bytes((MULT, HIDDEN), 4),
                    egs=_padded_bytes((1, EG_N), 4))  # fmt: skip
    return {**first, **last,
        "gin": _padded_bytes((MIXES, t), 4), "cos_sin": _padded_bytes((g, 64), 4),
        "inv_rope": _padded_bytes((g, 2, LANE), 4), "mscale": _padded_bytes((g, MAX_SELECTED), 4),
        "rbias": _padded_bytes((t, EXPERTS), 4), "slab": _padded_bytes((n_layers + exit_pre, SMALL_LANES), 4),
        "gl_out": _padded_bytes((MIXES, gl_c), 4), "kv_out": n_layers * _padded_bytes((out_r, KV_DIM), 2),
    }  # fmt: skip


def vmem_budget(rows: int, n_layers: int = 1, swa_cols: int = 4, enter: str = "pending_y", depth: int = 3,
                rec_bufs: int = REC_BUFS, combine1: int = 0, dedup_vec: int = 0,
                sh13_cols: int = SH13_FORMS[0], exit_mode: str = "pending_y", gates_late: int = 0,
                att_pipe: int = 0, stage_par: int = 0, engram: int = 0, l01: int = 0, c1_bf16: int = 0,
                trow_out: int = 0, drop_shw13t: int = 0, hide_cmeta: int = 0, hoist_cs: int = 0,
                att_vreg_opt: int = 0, flat_u32: int = 0, exit_eg: int = 0) -> dict:  # fmt: skip
    """Declared VMEM per device (tile-padded scratch + VMEM operands), SMEM bytes, and the scoped limit asked."""
    d = dims(rows, n_layers, swa_cols, depth, sh13_cols, rec_bufs)
    if l01:
        d["l01"] = int(l01)
    if exit_eg:
        d["exit_eg"] = int(exit_eg)
    if combine1:
        d["combine1"] = 1
    if c1_bf16:
        d["c1_bf16"] = 1
    if dedup_vec:
        d["dedup_vec"] = 1
    if gates_late:
        d["gates_late"] = int(gates_late)
    if att_pipe:
        d["att_pipe"] = 1
    if att_vreg_opt:
        d["att_vreg_opt"] = 1
    if flat_u32:
        d["flat_u32"] = 1
    if stage_par:
        d["stage_par"] = 1
    if engram:
        d["engram"] = 1
    if trow_out:
        d["trow_out"] = 1
    if drop_shw13t:
        d["drop_shw13t"] = 1
    if hide_cmeta:
        d["hide_cmeta"] = 1
    if hoist_cs:
        d["hoist_cs"] = 1
    scratch, smem = {}, 0
    for name, spec_ in _scratch(d):
        space = str(spec_.memory_space)
        if space == "vmem":
            scratch[name] = _padded_bytes(spec_.shape, jnp.dtype(spec_.dtype).itemsize)
        elif space == "smem":
            smem += math.prod(spec_.shape) * 4
    io = _io_vmem(d, enter, exit_mode)
    declared = sum(scratch.values()) + sum(io.values())
    smem += (_scalar_layout(d)["size"] + d["L"] + 1) * 4
    ring = sum(v for k, v in scratch.items() if k in ("w1r", "w2r", "s1r", "s2r", "mixb"))
    limit = min(declared + (12 << 20), VMEM_CAP)
    return dict(declared=declared, ring=ring, scratch=scratch, io=io, smem=smem, limit=limit)


def _when(cond, fn):
    """pl.when for traced conditions; a static Python bool runs or drops fn at trace time."""
    if isinstance(cond, bool):
        if cond:
            fn()
    else:
        pl.when(cond)(fn)


def _not(cond):
    return (not cond) if isinstance(cond, bool) else jnp.logical_not(cond)


def _or(a, b):
    return (a or b) if isinstance(a, bool) and isinstance(b, bool) else jnp.logical_or(a, b)


def _bf16r(v):
    return v.astype(jnp.bfloat16).astype(jnp.float32)


class _SlotRows:
    """mk_slab_split: w2's block scales [nb2, HIDDEN] of ring slot `slot` read lazily, one [1, n] load per
    [b:b+1, n0:n1] slice expert_ffn_blockscale takes, so no s2 row is read before the down dots' wait."""

    def __init__(self, ref, slot, nb2):
        self.ref, self.slot, self.shape = ref, slot, (nb2, HIDDEN)

    def __getitem__(self, idx):
        rows, cols = idx
        return self.ref[self.slot, pl.ds(rows.start, rows.stop - rows.start), pl.ds(cols.start, cols.stop - cols.start)]


def _owner(me, j):
    """Owner rank of y block position j in rank `me`'s close order (rung 1b)."""
    chip, core = me // 2, me % 2
    if j < 3:
        return 2 * ((chip + j + 1) % CHIPS) + (1 - core)
    if j == 3:
        return me + 1 - 2 * core
    if j < 7:
        return 2 * ((chip + j - 3) % CHIPS) + core
    return me


def dedup_vectors(local, ok, wsel, own_v, rc, *, compact=False):
    """mk_dedup_vec: the rung-1b dedup scan's result, computed on vectors. local / ok / wsel [tp, TOPK]: each row's picks
    as local expert ids, whether they route here, their weights; own_v: the 8 owner ranks in close order (_owner);
    rc: rows per y block. The scan visits blocks in close order, rows, then picks, and numbers each local expert at its
    first pick. Returns (w [tp, 128] f32: row r's weight of local expert e on lane e, 0 + the pick's weight as the scan's
    wmat; meta [8, 128] i32: row 0 lane n = the n-th expert numbered (lid), row 1 lane j = experts numbered after block
    j (blk_end), row 2 = how many (n_u)). Integer-valued f32 throughout (positions < 8 * 3 * 6 + 6): exact."""
    f32, i32 = jnp.float32, jnp.int32
    tp = local.shape[0]
    # a pick's position in the scan: (close position j of its row's y block, row in the block, k)
    rows_c = jax.lax.broadcasted_iota(i32, (tp, 1), 0)
    base = jnp.zeros((tp, 1), i32)
    for o in range(WORLD):
        jo = jnp.int32(0)
        for j in range(WORLD):
            jo = jnp.where(own_v[j] == o, jnp.int32(j), jo)
        in_blk = (rows_c >= o * rc) & (rows_c < (o + 1) * rc)
        base = jnp.where(in_blk, jo * (rc * TOPK) + (rows_c - o * rc) * TOPK, base)
    base = base.astype(f32)
    k6 = jax.lax.broadcasted_iota(i32, (tp, TOPK), 1)
    idf = jnp.where(ok, local, -1).astype(f32)
    wf = jnp.where(ok, wsel, 0.0)
    lane_e = jax.lax.broadcasted_iota(i32, (tp, LANE), 1).astype(f32)
    first = jnp.full((tp, LANE), DEDUP_BIG, f32)
    w = jnp.zeros((tp, LANE), f32)
    for k in range(TOPK):
        idk = jnp.sum(jnp.where(k6 == k, idf, 0.0), axis=1, keepdims=True)  # [tp, 1]: pick k's expert or -1
        wk = jnp.sum(jnp.where(k6 == k, wf, 0.0), axis=1, keepdims=True)
        hit = lane_e == idk
        first = jnp.minimum(first, jnp.where(hit, base + float(k), DEDUP_BIG))
        w = w + jnp.where(hit, wk, 0.0)  # the scan's wmat: 0 + the pick's weight, in k order
    first_row = jnp.min(first, axis=0, keepdims=True)  # [1, 128] each expert's first pick (BIG: none)
    first_col = first_row.T  # [128, 1]
    # the scan numbers experts by first pick: rank = picked experts first picked earlier
    rank_col = jnp.sum(jnp.where(first_row < first_col, 1.0, 0.0), axis=1, keepdims=True)
    rank_col = jnp.where(first_col < DEDUP_BIG, rank_col, -1.0)
    sq_e = jax.lax.broadcasted_iota(i32, (LANE, LANE), 0).astype(f32)
    sq_n = jax.lax.broadcasted_iota(i32, (LANE, LANE), 1).astype(f32)
    lid_row = jnp.sum(jnp.where(rank_col == sq_n, sq_e, 0.0), axis=0, keepdims=True)  # [1, 128] lid[n]
    ends = (jax.lax.broadcasted_iota(i32, (1, LANE), 1).astype(f32) + 1.0) * float(rc * TOPK)
    be_row = jnp.sum(jnp.where(first_col < ends, 1.0, 0.0), axis=0, keepdims=True)  # blk_end[j], lane j
    if compact:
        # mk_hide_cmeta: 2-row form (row 0 = lid, row 1 = blk_end; lane WORLD-1 = n_u).
        sub2 = jax.lax.broadcasted_iota(i32, (2, LANE), 0)
        meta = jnp.where(sub2 == 0, lid_row, be_row).astype(i32)
        return w, meta
    n_u_row = jnp.sum(jnp.where(first_row < DEDUP_BIG, 1.0, 0.0), axis=1, keepdims=True)  # [1, 1]
    sub8 = jax.lax.broadcasted_iota(i32, (8, LANE), 0)
    meta = jnp.where(sub8 == 0, lid_row, jnp.where(sub8 == 1, be_row, n_u_row)).astype(i32)
    return w, meta


def replica_plan(ids, live, chip, r, flex):
    """mk_replicas: one layer's replica plan on vectors (the pack's replica_plan, K-25 v20), then each pick's slot on
    this EP rank. ids [tp, TOPK] i32 the router's global expert ids; live [tp, TOPK] bool the pick's row routes; chip
    this rank's EP rank (traced i32); r flexible experts per EP rank; flex(h, k) EP rank h's k-th flexible local slot
    (an i32 scalar, h static or traced), whose copy is EP rank h + 1's slot N_LOCAL + k.
      hit [1, 384]: experts any live pick names; own[h] / mov[h]: hit experts / hit flexible experts of EP rank h;
      two sweeps h = 0..3 of move[h] = min(max(own[h] + move[h-1] - own[h+1] + move[h+1], 0) >> 1, mov[h]) (h - 1
      already updated in the sweep: A-1233's K3 plan); rank h's first move[h] hit flexible experts in k order are
      computed by h + 1.
    Returns local [tp, TOPK] i32: the primary slot (0..95, unless moved out), a replica slot N_LOCAL + k (EP rank
    h - 1's flexible expert k, moved in) or -1. Integer-valued f32 counts (< 384): exact."""
    f32, i32 = jnp.float32, jnp.int32
    tp = ids.shape[0]
    k6 = jax.lax.broadcasted_iota(i32, (tp, TOPK), 1)
    idf = jnp.where(live, ids, -1).astype(f32)
    lane_e = jax.lax.broadcasted_iota(i32, (tp, EXPERTS), 1).astype(f32)
    hitm = jnp.zeros((tp, EXPERTS), f32)
    for k in range(TOPK):
        idk = jnp.sum(jnp.where(k6 == k, idf, 0.0), axis=1, keepdims=True)  # [tp, 1]: pick k's expert or -1
        hitm = jnp.maximum(hitm, jnp.where(lane_e == idk, 1.0, 0.0))
    hit = jnp.max(hitm, axis=0, keepdims=True)  # [1, 384]
    lane1 = jax.lax.broadcasted_iota(i32, (1, EXPERTS), 1)
    flexm = jnp.zeros((1, EXPERTS), jnp.bool_)
    for h in range(CHIPS):
        for k in range(r):
            flexm = flexm | (lane1 == h * N_LOCAL + flex(h, k))

    def lsum(mask):
        return jnp.sum(jnp.where(mask, hit, 0.0), axis=1, keepdims=True)  # [1, 1]

    in_rank = [(lane1 >= h * N_LOCAL) & (lane1 < (h + 1) * N_LOCAL) for h in range(CHIPS)]
    own = [lsum(in_rank[h]) for h in range(CHIPS)]
    mov = [lsum(in_rank[h] & flexm) for h in range(CHIPS)]
    move = [jnp.zeros((1, 1), f32)] * CHIPS
    for _ in range(2):
        for h in range(CHIPS):
            nxt, prv = (h + 1) % CHIPS, (h - 1) % CHIPS
            gap = own[h] + move[prv] - (own[nxt] - move[nxt])
            half = jnp.floor(jnp.where(gap > 0.0, gap, 0.0) * 0.5)
            move[h] = jnp.where(half < mov[h], half, mov[h])
    prev = jax.lax.rem(chip + (CHIPS - 1), CHIPS)

    def of(vals, h_t):  # vals[h_t] for a traced EP rank (scalar 0 / 1 weights, no vector select on a scalar mask)
        return sum((jnp.where(h_t == h, 1.0, 0.0) * vals[h] for h in range(CHIPS)), jnp.zeros((1, 1), f32))

    q_me, q_pv = of(move, chip), of(move, prev)
    base_me, base_pv = chip * N_LOCAL, prev * N_LOCAL
    fl_me, fl_pv = [flex(chip, k) for k in range(r)], [flex(prev, k) for k in range(r)]
    out_bits, in_bits = [], []
    b_me = b_pv = jnp.zeros((1, 1), f32)
    for k in range(r):  # in k order: the first move[h] hit flexible experts move
        h_me, h_pv = lsum(lane1 == base_me + fl_me[k]), lsum(lane1 == base_pv + fl_pv[k])
        out_bits.append(jnp.where(b_me < q_me, h_me, 0.0))
        in_bits.append(jnp.where(b_pv < q_pv, h_pv, 0.0))
        b_me, b_pv = b_me + h_me, b_pv + h_pv
    loc_me, loc_pv = ids - base_me, ids - base_pv
    gone = jnp.zeros((tp, TOPK), f32)
    came = jnp.zeros((tp, TOPK), f32)
    slot_in = jnp.zeros((tp, TOPK), f32)
    for k in range(r):
        gone = gone + jnp.where(loc_me == fl_me[k], out_bits[k], 0.0)
        is_k = loc_pv == fl_pv[k]
        came = came + jnp.where(is_k, in_bits[k], 0.0)
        slot_in = slot_in + jnp.where(is_k, float(N_LOCAL + k), 0.0)
    local = jnp.where((loc_me >= 0) & (loc_me < N_LOCAL) & (gone < 0.5), loc_me, -1)
    local = jnp.where(came > 0.5, slot_in.astype(i32), local)
    return jnp.where(live, local, -1)


_TAPS = {  # debug outputs (the last layer's intermediates), CPU checks only: name -> (shape fn of dims, dtype)
    "qlr": (lambda d: (d["g"], Q_RANK), jnp.bfloat16),
    "q3": (lambda d: (d["g"] * HEADS_LOCAL, HEAD_DIM), jnp.float32),
    "o3": (lambda d: (d["g"] * HEADS_LOCAL, HEAD_DIM), jnp.float32),
    "x": (lambda d: (d["g"], HIDDEN), jnp.bfloat16),
    "res_k10": (lambda d: (d["g"], WIDTH), jnp.bfloat16),
}


def interleave_replica_tables(experts, rep_tables, n_layers: int = 1):
    """Merge primary (w1, w2, s1, s2) [L * 96, ...] and replica (rw1, rw2, rs1, rs2) [L * R, ...] per layer
    into (96 + R) interleaved tables [L * (96 + R), ...] once at load time (mk_att_stack_96r)."""
    out = []
    for pri, rep in zip(experts, rep_tables, strict=True):
        pri_l = pri.reshape(n_layers, pri.shape[0] // n_layers, *pri.shape[1:])
        rep_l = rep.reshape(n_layers, rep.shape[0] // n_layers, *rep.shape[1:])
        merged = jnp.concatenate([pri_l, rep_l], axis=1)
        out.append(merged.reshape(n_layers * merged.shape[1], *pri.shape[1:]))
    return tuple(out)


def _names(n_layers: int, taps=(), enter="pending_y", n_capture=0, exit_mode="pending_y", exit_engram=False,
           reps=False, l01=False, stack_96r=False, exit_eg=False):  # fmt: skip
    """(inputs after the two scalar-prefetch operands, outputs, which inputs / outputs live in HBM). The exit layer's
    weights are layer index L's (n_layers): ``attn_mix{L}``, ``qa_w{L}``; exit_engram adds ENGRAM_INS (VMEM); reps
    (mk_replicas) adds the replica tables (HBM, omitted when stack_96r interleaves them into w1/w2/s1/s2) and REP_FLEX
    (SMEM); l01 (mk_l01) or exit_eg (mk_exit_engram) then L01_INS (egk in HBM)."""
    first = {"pending_y": ["y_in"], "residual": ["qlr_in", "kv_in"], "attention": ["q_in", "kv_in"]}[enter]
    exit_pre = exit_mode == "index_pre"
    ins = first + ["res_in", "gin", "cos_sin", "inv_rope", "words", "mscale", "rbias", "slab"]
    ins += [f"{name}{li}" for li in range(n_layers) for name in _BIG]
    exit_big = [f"{name}{n_layers}" for name in EXIT_BIG] if exit_pre else []
    ins += exit_big + list(EXPERT_TABLES) + (list(ENGRAM_INS) if exit_engram else [])
    ins += ([REP_FLEX] if stack_96r else [*REPLICA_TABLES, REP_FLEX]) if reps else []
    ins += list(L01_INS) if (l01 or exit_eg) else []
    outs = ["y_out", "res_out", "gl_out", "kv_out"] + [f"tap_{n}" for n in taps] + (["capture"] if n_capture else [])
    outs += ["qlr_out", "kvx_out"] if exit_pre else []
    hbm = {"y_in", "res_in", "words", "y_out", "res_out", "capture", *EXPERT_TABLES, *exit_big}
    hbm |= {f"{name}{li}" for li in range(n_layers) for name in _BIG}
    hbm |= set(REPLICA_TABLES) if (reps and not stack_96r) else set()
    hbm |= {"egk"} if (l01 or exit_eg) else set()
    return ins, outs, hbm


def _make_kernel(d, *, cfg, eps, sm_scale, swa_overlay, have_counts, expert_stride, gate_t, enter, slab_offset=0,
                 taps=(), capture_layers=(), exit_mode="pending_y"):  # fmt: skip
    from sglang_tpu.dsv4.rope import _cos_sin_lanes, _rotate_gptj
    from sglang_tpu.kernels.router_topk import _topk_kernel
    from sglang_tpu.models.deepseek_v41.fused_ep import ACT_FN
    from sglang_tpu.models.deepseek_v41.kernels.qa_chain import _finish, _quantize, _rms_norm
    from sglang_tpu.moe.pallas.fused_moe_v2.host import FP4, FP8, PACK4
    from sglang_tpu.moe.pallas.fused_moe_v2.kernel import expert_ffn_blockscale, rowquant_fp8

    rd = _ring_dims()
    t, tp, g, rc, blk, nt, n_layers, n_cols = (d[k] for k in ("t", "tp", "g", "rc", "blk", "nt", "L", "C"))
    depth = int(cfg["expert_loop_depth"])
    prefetch_mode = int(cfg["mk_prefetch"])
    prefetch = prefetch_mode > 0
    # mk_ar_prefetch (v6): 1 the next layer's attention DMAs (SWA pages of its first two tiles, the first REC_BUFS record
    # rows) are issued with its first weight column after the expert loop, before the MoE all-reduce waits, instead of at
    # the layer's start; 2 also its wo_b, into ring slot WOB_AR_SLOT (wo_a + wo_b do not fit one ring slot: 9 MiB vs
    # 6.25 + 2.8 MiB in two shapes). Only the DMA issue points move: the numerics are those of mk_ar_prefetch 0.
    ar_prefetch = int(cfg.get("mk_ar_prefetch", 0) or 0)
    if ar_prefetch not in (0, 1, 2):
        raise ValueError(f"mk_ar_prefetch {ar_prefetch}: one of 0, 1, 2")
    if ar_prefetch and prefetch_mode != 2:
        raise ValueError("mk_ar_prefetch needs mk_prefetch 2 (the issue point after the expert loop)")
    if ar_prefetch == 2 and d["slots"] <= WOB_AR_SLOT:
        raise ValueError("mk_ar_prefetch 2 needs expert_loop_depth 4 (a 4th ring slot for the next layer's wo_b)")
    # mk_k9_derep (v7): 1 rank c < N_QA streams and multiplies only wqkv_a's column chunk c (1/7 of the 9.18 MB) and
    # all-gathers its bf16 qy chunk to the 7 peers in K-9 (in-kernel remote DMA, collective id 21); the gather is waited
    # after the K-9 mix projection and gates. Each chunk is the same dot on the same per-row FP8 input as with the knob
    # off (val is bit-identical on every rank), so qy, and every output, should be bit-identical to mk_k9_derep 0.
    derep = int(cfg.get("mk_k9_derep", 0) or 0)
    if derep not in (0, 1):
        raise ValueError(f"mk_k9_derep {derep}: 0 or 1")
    if bool(derep) != bool(d.get("derep")):
        raise ValueError("mk_k9_derep: dims() must carry derep (build_call sets it) for the gather's semaphores")
    barrier_in_k9 = bool(derep) and enter == "pending_y"  # the gather is then the call's first remote write
    # mk_rec_bufs (v8): gathered-record rows in flight (256 KiB VMEM each, at most t). Attention issues the first
    # rec_bufs rows at its start (or, mk_ar_prefetch, after the previous expert loop) and each later row when its
    # buffer frees, mid-attention behind the next column's weights; rec_bufs >= t puts every row in flight at once.
    # Only the DMA buffers and issue points change: the numerics are those of mk_rec_bufs 3.
    rec_bufs = d["rec"]
    if rec_bufs != min(int(cfg.get("mk_rec_bufs", REC_BUFS)), t):
        raise ValueError("mk_rec_bufs: dims() must carry it (build_call sets it) for the record buffers")
    # mk_entry_prefetch (v9): 1 layer 0's first ring column (its K-9 / qb / router / shared-w2 weights, or with a residual
    # entry the entered order) is issued at kernel entry, right after the barrier signals, instead of at layer 0's start
    # behind the residual stage-in and layer 0's rmix. Only the issue point moves: the numerics are those of 0.
    entry_prefetch = int(cfg.get("mk_entry_prefetch", 0) or 0)
    if entry_prefetch not in (0, 1):
        raise ValueError(f"mk_entry_prefetch {entry_prefetch}: 0 or 1")
    # mk_combine1 (v10): 1 the MoE combine is 1-level: each rank sends its partial of y block o straight to owner o
    # (7 sends, as each block closes in the expert loop), the owner sums the 8 partials and sends its y block straight
    # to the 7 peers: 2 dependent hops instead of the 2-level route's 4 (A d2d -> B ICI -> C ICI -> F d2d). The owner
    # adds each chip's pair first and the chips in a fixed order, as the 2-level route does (pair sums commute), and the
    # dedup / close order is unchanged, so y should be bit-identical to 0. The sends' completions are waited where their
    # buffers are next written (the next layer's first close; the last layer's at exit), not at the layer end.
    combine1 = int(cfg.get("mk_combine1", 0) or 0)
    if combine1 not in (0, 1):
        raise ValueError(f"mk_combine1 {combine1}: 0 or 1")
    if bool(combine1) != bool(d.get("combine1")):
        raise ValueError("mk_combine1: dims() must carry combine1 (build_call sets it) for the combine's buffers")
    # mk_c1_bf16: 1 keeps c1_st and c1_rx in bf16 (pack() already rounds each partial to bf16 via _bf16r), halving
    # MoE RS VMEM and ICI payload bytes while widening to f32 on the owner sum for bit-identical rounding to 0.
    c1_bf16 = int(cfg.get("mk_c1_bf16", 0) or 0)
    if c1_bf16 not in (0, 1) or (c1_bf16 and not combine1):
        raise ValueError(f"mk_c1_bf16 {c1_bf16}: 0, or 1 with mk_combine1 1")
    if bool(c1_bf16) != bool(d.get("c1_bf16")):
        raise ValueError("mk_c1_bf16: dims() must carry c1_bf16 (build_call sets it) for the combine's buffers")
    # mk_shared_after_dedup (v11): 1 the TP8 shared expert runs after the dedup scan, under the first slabs' DMAs (A-552's
    # shlate probe: -1.17 / -0.76 us per layer at r6 / r12), instead of before the router. Its w13 / w2 sit in ring slot
    # SHARED_SLOT, so the scan issues slabs 0 .. SHARED_SLOT-1 on pick and slabs SHARED_SLOT .. depth-1 wait for the
    # shared expert. Same dots on the same xs: outputs should be bit-identical to 0.
    shared_late = int(cfg.get("mk_shared_after_dedup", 0) or 0)
    if shared_late not in (0, 1):
        raise ValueError(f"mk_shared_after_dedup {shared_late}: 0 or 1")
    early_slabs = min(depth, SHARED_SLOT) if shared_late else depth  # slabs issued as soon as their expert is known
    # mk_router_dots (v11): 1 every router weight chunk is waited first and the router's dots then run back to back
    # (independent MXU pushes the scheduler can overlap, no DMA-wait barrier between two dots), instead of one wait per
    # dot. Same dots, same f32 sum order: logits, and every output, should be bit-identical to 0.
    router_dots = int(cfg.get("mk_router_dots", 0) or 0)
    if router_dots not in (0, 1):
        raise ValueError(f"mk_router_dots {router_dots}: 0 or 1")
    # mk_dedup_vec (v11): 1 the expert dedup runs on the VPU (each local expert's first pick position in close order,
    # its rank among the picked experts, blk_end and the routed weights as [rows, experts] vectors), one VMEM -> SMEM copy
    # of the result, then slabs 0 .. depth-1 are issued at once, instead of the scalar scan over every pick that issues a
    # slab at its expert's first pick. The unique-expert order, blk_end and the weights are those of the scan: outputs
    # should be bit-identical to 0.
    dedup_vec = int(cfg.get("mk_dedup_vec", 0) or 0)
    if dedup_vec not in (0, 1):
        raise ValueError(f"mk_dedup_vec {dedup_vec}: 0 or 1")
    if bool(dedup_vec) != bool(d.get("dedup_vec")):
        raise ValueError("mk_dedup_vec: dims() must carry dedup_vec (build_call sets it) for its buffers")
    # mk_gates_late (K-25 V-325): bit 1 K-9's write_gates runs in oproj after the last wo_b send (under the RS round,
    # before its first reader, compute_rmix there), from proj / sq_res stored by K-9; a layer that runs no K-9 (an
    # entered call's layer 0) skips it. Bit 2 K-10's rsq / proj chunk sums and write_gates run in moe, right before the
    # next K-9's compute_rmix (under the first slab DMAs), on every layer. Same function on the same f32 values, gl
    # written before its first reader: outputs should be bit-identical to 0.
    gates_late = int(cfg.get("mk_gates_late", 0) or 0)
    if gates_late not in (0, 1, 2, 3):
        raise ValueError(f"mk_gates_late {gates_late}: a bitmask 0..3 (1 K-9, 2 K-10)")
    if gates_late != int(d.get("gates_late", 0)):
        raise ValueError("mk_gates_late: dims() must carry gates_late (build_call sets it) for its buffers")
    gl_k9, gl_k10 = bool(gates_late & 1), bool(gates_late & 2)
    # mk_att_pipe (K-25 V-327): 1 attention's rows unpack their records into two decode buffers (dec for even rows of a
    # tile, dec2 for odd), so row i+1's unpack and QK need not wait for row i's PV dot (write-after-read on one buffer),
    # and with rec_bufs >= t (every record row issued at the attention start) the tile's record waits are hoisted to the
    # tile start, so no DMA wait sits between rows. Same per-row ops on the same data: bit-identical to 0.
    att_pipe = int(cfg.get("mk_att_pipe", 0) or 0)
    if att_pipe not in (0, 1):
        raise ValueError(f"mk_att_pipe {att_pipe}: 0 or 1")
    if bool(att_pipe) != bool(d.get("att_pipe")):
        raise ValueError("mk_att_pipe: dims() must carry att_pipe (build_call sets it) for the second decode buffer")
    rec_hoist = bool(att_pipe) and rec_bufs >= t  # every row's record DMA is in flight from the attention start
    # mk_stage_par (K-25 V-323): 1 each staged stream (y and the 4 residual streams) has its own staging buffer: the
    # entry starts every stage-in copy at once, right after the barrier signals and ahead of mk_entry_prefetch's
    # column, and the exit starts each write-back right after its convert, all waited at the end; 0 the 2-slot ring
    # (start 0, 1; wait, convert, start i + 2). The extra buffers are rstage slots plus the idle xg and (tp == t) xs,
    # so r24 adds one [t, HIDDEN] bf16 slot (build_call keeps the ring where that slot would take the 12 MiB VMEM
    # headroom). Only the DMA buffers and issue order change: bit-identical to 0.
    stage_par = int(cfg.get("mk_stage_par", 0) or 0)
    if stage_par not in (0, 1):
        raise ValueError(f"mk_stage_par {stage_par}: 0 or 1")
    if bool(stage_par) != bool(d.get("stage_par")):
        raise ValueError("mk_stage_par: dims() must carry stage_par (build_call sets it) for the staging buffers")
    # mk_trow_in (SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS): 1 the entry rows (q_in / qlr_in / kv_in) come in at T rows
    # and mscale as [T * 4, 128] (row r's 512 scales at rows 4r..4r+3, the gather's flat order), so XLA runs no pad
    # per call; the kernel zeroes the padding rows itself. Same values in every scratch row: bit-identical to 0.
    trow = int(cfg.get("mk_trow_in", 0) or 0)
    if trow not in (0, 1):
        raise ValueError(f"mk_trow_in {trow}: 0 or 1")
    # mk_replicas (REP_SLOTS; K-25 v20 OPT-82 V-455): per layer replica_plan picks, for every hit flexible expert, the
    # copy that computes it, then the dedup, the expert loop and the combine run unchanged on local slots 0..N_LOCAL+R-1
    # (dedup lanes 128); a replica slot's slab is DMA'd from the replica tables. A moved expert's term lands in another
    # rank's f32 sum and bf16 partial (pack), so y differs from 0 at the combine's bf16 rounding. mk_rep_probe 1: the
    # plan is computed and every pick kept on its primary copy (a runtime select never taken): bit-identical to 0.
    reps = int(cfg.get("mk_replicas", 0) or 0)
    if reps not in REP_SLOTS:
        raise ValueError(f"mk_replicas {reps}: one of {REP_SLOTS}")
    rep_r = reps // CHIPS
    rep_probe = int(cfg.get("mk_rep_probe", 0) or 0)
    if rep_probe not in (0, 1):
        raise ValueError(f"mk_rep_probe {rep_probe}: 0 or 1")
    if reps and not dedup_vec:
        raise ValueError("mk_replicas needs mk_dedup_vec 1 (the vector dedup takes slots N_LOCAL.. on its 128 lanes)")
    if bool(reps) != bool(d.get("reps")):
        raise ValueError("mk_replicas: dims() must carry reps (build_call sets it) for its operands")
    # mk_slab_split (K-25 V-490): 1 splits each expert slab's DMAs into part 0 (w1 gate/up + s1) and part 1 (w2 + s2),
    # issuing every early slab's part 0 ahead of any part 1, waiting part 0 before gate/up dots and part 1 right before
    # down dots (expert_ffn_blockscale's before_w2 hook). Same FFN ops in the same order: bit-identical to 0.
    slab_split = int(cfg.get("mk_slab_split", 0) or 0)
    if slab_split not in (0, 1) or (slab_split and not dedup_vec):
        raise ValueError(f"mk_slab_split {slab_split}: 0, or 1 with mk_dedup_vec 1")
    # mk_att_entry_order: 1 on enter="attention" issues Layer-0 attention DMAs and stage_in ahead of entered_order(0)'s
    # 23 MiB weight stream (removing the Layer-0 DMA head-of-line block), and when stage_par is active (and layer 0 is
    # not captured) defers stage_in waits to oproj(0) right before compute_rmix(). Bit-identical to 0.
    att_entry_order = int(cfg.get("mk_att_entry_order", 0) or 0)
    if att_entry_order not in (0, 1):
        raise ValueError(f"mk_att_entry_order {att_entry_order}: 0 or 1")
    # mk_ar1_topo: 1 orders AR #1 (oproj RS+AG) by tpu7x 2x2x1 hop distance under get_pallas_mesh ring chip order
    # (chip ^ 2 diagonal = d in {4,5}, chip ^ 1 / ^ 3 adjacent = {2,3,6,7}, chip mate = 1, own = 0): RS sends
    # diag -> adj -> mate -> own (into the same rs_pad[(dst - me) % 8] slot for bit-identical f32 sum order), AG sends
    # diag -> adj -> mate and waits own -> mate -> adj -> diag, and defers rs/ag wait_send() to the next layer's oproj
    # (and after the last layer before exit). Bit-identical to 0.
    ar1_topo = int(cfg.get("mk_ar1_topo", 0) or 0)
    if ar1_topo not in (0, 1):
        raise ValueError(f"mk_ar1_topo {ar1_topo}: 0 or 1")
    layer_loop =bool(int(cfg["mk_layer_loop"])) and n_layers > 1
    strided = bool(int(cfg["mk_strided"]))
    # mk_l01 (EG_* above): layers 0 / 1 of the forward, ratio-0, the Engram L1 apply in layer 1's K-9
    l01 = int(cfg.get("mk_l01", 0) or 0)
    eg_at = int(cfg.get("mk_l01_eg_at", 0) or 0)
    if l01 not in L01_MODES or eg_at not in L01_EG_AT:
        raise ValueError(f"mk_l01 {l01} / mk_l01_eg_at {eg_at}: one of {L01_MODES} / one of {L01_EG_AT}")
    if l01 != int(d.get("l01", 0) or 0):
        raise ValueError("mk_l01: dims() must carry l01 (build_call sets it) for the Engram buffers")
    if l01 and (n_layers != 2 or enter != "pending_y" or layer_loop or prefetch_mode != 2 or not swa_overlay or derep
                or reps or capture_layers or d.get("engram")):  # fmt: skip
        raise ValueError("mk_l01: layers 0 + 1 (2 layers) entered pending_y from the embedding, mk_layer_loop 0, "
                         "mk_prefetch 2, swa_overlay, no exit_engram, captures, mk_k9_derep or mk_replicas")
    # mk_trow_out, mk_drop_shw13t, mk_hide_cmeta, mk_hoist_cs (T1.7)
    # + mk_att_vreg_opt, mk_att_flat_u32, mk_att_stack_96r (T2.5a/b/c); all default off, bit-exact.
    trow_out = int(cfg.get("mk_trow_out", 0) or 0)
    if trow_out not in (0, 1):
        raise ValueError(f"mk_trow_out {trow_out}: 0 or 1")
    if bool(trow_out) != bool(d.get("trow_out")):
        raise ValueError("mk_trow_out: dims() must carry trow_out (build_call sets it)")
    drop_shw13t = int(cfg.get("mk_drop_shw13t", 0) or 0)
    if drop_shw13t not in (0, 1):
        raise ValueError(f"mk_drop_shw13t {drop_shw13t}: 0 or 1")
    if bool(drop_shw13t) != bool(d.get("drop_shw13t")):
        raise ValueError("mk_drop_shw13t: dims() must carry drop_shw13t (build_call sets it)")
    no_shw13t = bool(drop_shw13t) and d["sh13"] == SH13_FORMS[1]
    hide_cmeta = int(cfg.get("mk_hide_cmeta", 0) or 0)
    if hide_cmeta not in (0, 1):
        raise ValueError(f"mk_hide_cmeta {hide_cmeta}: 0 or 1")
    if hide_cmeta and not dedup_vec:
        raise ValueError("mk_hide_cmeta: requires mk_dedup_vec 1")
    if bool(hide_cmeta) != bool(d.get("hide_cmeta")):
        raise ValueError("mk_hide_cmeta: dims() must carry hide_cmeta (build_call sets it)")
    hoist_cs = int(cfg.get("mk_hoist_cs", 0) or 0)
    if hoist_cs not in (0, 1):
        raise ValueError(f"mk_hoist_cs {hoist_cs}: 0 or 1")
    if bool(hoist_cs) != bool(d.get("hoist_cs")):
        raise ValueError("mk_hoist_cs: dims() must carry hoist_cs (build_call sets it)")
    att_vreg_opt = int(cfg.get("mk_att_vreg_opt", 0) or 0)
    if att_vreg_opt not in (0, 1):
        raise ValueError(f"mk_att_vreg_opt {att_vreg_opt}: 0 or 1")
    if att_vreg_opt and l01:
        raise ValueError("mk_att_vreg_opt: not with mk_l01")
    if bool(att_vreg_opt) != bool(d.get("att_vreg_opt")):
        raise ValueError("mk_att_vreg_opt: dims() must carry att_vreg_opt (build_call sets it) for dec2")
    flat_u32 = int(cfg.get("mk_att_flat_u32", 0) or 0)
    if flat_u32 not in (0, 1):
        raise ValueError(f"mk_att_flat_u32 {flat_u32}: 0 or 1")
    if bool(flat_u32) != bool(d.get("flat_u32")):
        raise ValueError("mk_att_flat_u32: dims() must carry flat_u32 (build_call sets it) for flat AR #1 buffers")
    stack_96r_cfg = int(cfg.get("mk_att_stack_96r", 0) or 0)
    if stack_96r_cfg not in (0, 1):
        raise ValueError(f"mk_att_stack_96r {stack_96r_cfg}: 0 or 1")
    stack_96r = bool(stack_96r_cfg) and bool(reps)
    if stack_96r != bool(d.get("stack_96r")):
        raise ValueError("mk_att_stack_96r: dims() must carry stack_96r (build_call sets it) for merged tables")
    # mk_exit_engram: in-kernel 4-slab FP8 (2) or 8-slab MXFP4 (1) Engram apply inside the exit K-9 (e.g. L14 in 8-13)
    exit_eg = int(cfg.get("mk_exit_engram", 0) or 0)
    if exit_eg not in L01_MODES:
        raise ValueError(f"mk_exit_engram {exit_eg}: one of {L01_MODES}")
    if exit_eg != int(d.get("exit_eg", 0) or 0):
        raise ValueError("mk_exit_engram: dims() must carry exit_eg (build_call sets it) for the Engram buffers")
    if exit_eg and (exit_mode != "index_pre" or l01 or d.get("engram") or layer_loop or prefetch_mode != 2 or derep):
        raise ValueError("mk_exit_engram: requires exit_mode 'index_pre', mk_layer_loop 0, mk_prefetch 2, "
                         "and no mk_l01, exit_engram (eg_kv) or mk_k9_derep")
    ins, outs, _ = _names(n_layers, taps, enter, len(capture_layers), exit_mode, bool(d.get("engram")), bool(reps),
                          bool(l01), stack_96r, bool(exit_eg))  # fmt: skip
    names = ins + outs + [n for n, _ in _scratch(d)]
    enter_residual = enter == "residual"
    enter_attention = enter == "attention"  # layer 0's K-9 and qb ran outside: q and kv are inputs
    entered = enter != "pending_y"  # layer 0 runs no K-9
    att_order = bool(att_entry_order) and enter_attention
    defer_stage_in = att_order and bool(stage_par) and (0 not in capture_layers)
    # The exit layer (index n_layers of the weights and the slab) runs only its K-9 + qa epilogue, after the last layer.
    exit_pre = exit_mode == "index_pre"
    # exit_engram: the exit layer has Engram; its gate runs on the folded residual inside the exit K-9 (engram_fold),
    # from eg_kv [g, (MULT + 1) * HIDDEN] bf16 (key per copy, then the value) and eg_w [MULT, HIDDEN] f32 (q * k).
    exit_engram = bool(d.get("engram"))
    if exit_engram and not exit_pre:
        raise ValueError("exit_engram needs exit_mode 'index_pre' (the exit layer's K-9 runs in the call)")
    eg_eps, eg_clamp = (float(eps[k]) for k in ("eg_eps", "eg_clamp")) if exit_engram or l01 or exit_eg else (None, None)
    sl = _scalar_layout(d)
    f32, bf16, i32, u32, fp8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint32, jnp.float8_e4m3fn
    mesh_id = pl.DeviceIdType.MESH
    rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps = (eps[k] for k in ("rms_eps", "hc_eps", "sinkhorn", "norm_eps", "qa_eps"))  # fmt: skip
    slots = d["slots"]
    assert 1 <= depth <= slots

    def kernel(rank_ref, scal_ref, kinds_ref, *refs):
        R = dict(zip(names, refs, strict=True))
        me = rank_ref[0]
        chip, core = me // 2, me % 2
        mate = me + 1 - 2 * core
        res, gl, ynat, rmix, val = R["res"], R["gl"], R["ynat"], R["rmix"], R["val"]
        w1r, w2r, s1r, s2r = R["w1r"], R["w2r"], R["s1r"], R["s2r"]
        slab = R["slab"]
        barrier = pltpu.get_barrier_semaphore()

        def sc(name, i):
            return scal_ref[sl[name] + i]

        def peer(k):
            return jax.lax.rem(me + k, WORLD)

        def xpeer(d):
            return jnp.bitwise_xor(me, d)

        def dyn_cols(c):
            return pl.ds(pl.multiple_of(c * CHUNK, LANE), CHUNK)

        def u32v(ref):
            return ref if ref.dtype == u32 else ref.bitcast(u32)

        def big(name, li):
            return R[f"{name}{li}"]

        def per_layer(lx, fn):
            """fn(li) issues DMAs from layer li's operands; lx static or traced."""
            if isinstance(lx, int):
                fn(lx)
            else:
                for li in range(n_layers):
                    pl.when(lx == li)(functools.partial(fn, li))

        def slab_row(lx, cols):
            """[1, n] f32: slab row slab_offset + lx at lanes `cols`. A traced lx (the layer loop) reads the rows' 8-row
            tile and picks the row in registers (exact): Mosaic has no dynamic load at an unaligned sublane."""
            if isinstance(lx, int):
                return slab[pl.ds(slab_offset + lx, 1), cols]
            rows = slab.shape[0]
            if rows <= 8:
                block, row = slab[:, cols], slab_offset + lx
            else:
                assert rows % 8 == 0, f"traced layer loop: slab rows {rows} must be <= 8 or a multiple of 8"
                base = pl.multiple_of((slab_offset + lx) // 8 * 8, 8)
                block, row = slab[pl.ds(base, 8), cols], slab_offset + lx - base
            pick = jax.lax.broadcasted_iota(i32, block.shape, 0) == row
            return jnp.max(jnp.where(pick, block, -jnp.inf), axis=0, keepdims=True)

        class _Row:
            """A slab row value read as ref[...] (qa_chain._finish reads its norm weights that way)."""

            def __init__(self, v):
                self.v = v

            def __getitem__(self, idx):
                assert idx is Ellipsis
                return self.v

        def small(lx, name, lanes=None):
            off, n = SMALL_LAYOUT[name]
            return _Row(slab_row(lx, pl.ds(off, n if lanes is None else lanes)))

        def small_col(lx, name, n):
            """[n, 1] column of a short slab entry ([1, 128] row, transposed)."""
            return small(lx, name, LANE)[...].T[:n]

        # ---------------------------------------------------------------- weight DMAs (u32 views of the ring)
        def cp_qa(li, s, c):
            src = u32v(big("qa_w", li)).at[pl.ds(s * 640, 640), pl.ds(c * QA_CHUNK, QA_CHUNK)]
            return pltpu.make_async_copy(src, w1r.at[s, :, pl.ds(c * QA_CHUNK, QA_CHUNK)], R["sem_qa"].at[s, c])

        # mk_k9_derep: the wqkv_a chunk this rank owns (ranks >= N_QA own none; the clamp only keeps addresses in range)
        qa_own, has_qa = (jnp.minimum(me, N_QA - 1), me < N_QA) if derep else (None, None)

        class _OwnerCopy:
            """A copy only the chunk-owning ranks run (start and wait under the same condition)."""

            def __init__(self, cp):
                self.cp = cp

            def start(self):
                pl.when(has_qa)(self.cp.start)

            def wait(self):
                pl.when(has_qa)(self.cp.wait)

        def cp_qa_own(li, s, p):
            """mk_k9_derep: row piece p of K half s of this rank's wqkv_a chunk -> ring slot s, lanes 0..QA_CHUNK."""
            rows = pl.ds(s * 640 + p * QA_PIECE_ROWS, QA_PIECE_ROWS)
            src = u32v(big("qa_w", li)).at[rows, pl.ds(pl.multiple_of(qa_own * QA_CHUNK, QA_CHUNK), QA_CHUNK)]
            dst = w1r.at[s, pl.ds(p * QA_PIECE_ROWS, QA_PIECE_ROWS), pl.ds(0, QA_CHUNK)]
            return _OwnerCopy(pltpu.make_async_copy(src, dst, R["sem_qa"].at[s, p]))

        def qa_copies(li, s):
            """K half s of layer li's wqkv_a as it is streamed: every chunk, or this rank's own (mk_k9_derep)."""
            if derep:
                return [cp_qa_own(li, s, p) for p in range(QA_PIECES)]
            return [cp_qa(li, s, c) for c in range(N_QA)]

        def cp_mix(li, name, k):
            mrows = 640
            src = u32v(big(name, li)).at[pl.ds(k * mrows, mrows), :]
            return pltpu.make_async_copy(src, R["mixb"].at[:, pl.ds(k * LANE, LANE)], R["sem_mix"].at[k])

        def cp_wqb(li, h):
            src = u32v(big("wq_b", li)).at[:, pl.ds(h * 2048, 2048)]
            return pltpu.make_async_copy(src, w1r.at[2, pl.ds(h * 320, 320), pl.ds(0, 2048)], R["sem_wqb"].at[h])

        def cp_gate(li, c):
            if gate_t:  # [384, 5120]: experts 128c..128c+127 = u32 rows 64c.., to B-part rows (c % 2) * 64 of slot c // 2
                src = u32v(big("gate_w", li)).at[pl.ds(c * 64, 64), :]
                dst = w2r.at[c // 2, pl.ds((c % 2) * 64, 64), :]
            else:  # [5120, 384]: K rows 256c.. = u32 rows 128c..
                src = u32v(big("gate_w", li)).at[pl.ds(c * LANE, LANE), :]
                dst = w2r.at[c // GATE_PER_B, pl.ds(0, LANE), pl.ds((c % GATE_PER_B) * EXPERTS, EXPERTS)]
            return pltpu.make_async_copy(src, dst, R["sem_gate"].at[c])

        n_gate = GATE_T_PIECES if gate_t else GATE_CHUNKS
        gate_split = 2 if gate_t else GATE_PER_B  # router pieces in slot 0's B-part, the rest in slot 1's

        def cp_shw2(li):
            return pltpu.make_async_copy(u32v(big("sh_w2", li)), w2r.at[2, pl.ds(0, SHARED_LOCAL // 4), :],
                                         R["sem_sh"].at[0])  # fmt: skip

        def cp_shw13(li, h):
            """K half h: its first SH13_MAIN lanes into ring slot 2 at lane h * 640, the tail into shw13t[h]
            (or with mk_drop_shw13t on 640-col sh_w13, one 640-lane DMA straight into ring slot 2)."""
            src = u32v(big("sh_w13", li)).at[pl.ds(h * 640, 640)]
            if no_shw13t:
                return [
                    pltpu.make_async_copy(src.at[:, pl.ds(0, SH13_FORMS[1])],
                                          w1r.at[2, :, pl.ds(h * 640, SH13_FORMS[1])], R["sem_sh"].at[1 + h]),
                ]  # fmt: skip
            # The rest of the stored row: 64 lanes that end a [., 576] row, or a whole tile of the padded [., 640] one.
            # Mosaic refuses a 64-lane HBM slice that ends mid-tile.
            tail = d["sh13"] - SH13_MAIN
            return [
                pltpu.make_async_copy(src.at[:, pl.ds(0, SH13_MAIN)], w1r.at[2, :, pl.ds(h * 640, SH13_MAIN)],
                                      R["sem_sh"].at[1 + h]),
                pltpu.make_async_copy(src.at[:, pl.ds(SH13_MAIN, tail)], R["shw13t"].at[h], R["sem_sh"].at[1 + h]),
            ]  # fmt: skip

        def cp_woa(li, k):
            src = u32v(big("wo_a", li)).at[pl.ds(k * LANE, LANE), :]
            dst = w1r.at[0, pl.ds((k % 5) * LANE, LANE), pl.ds((k // 5) * O_RANK, O_RANK)]
            return pltpu.make_async_copy(src, dst, R["sem_woa"].at[k])

        AR1_TOPO_SEND = (4, 5, 2, 3, 6, 7, 1)  # diag (chip^2) -> adj (chip^1, ^3) -> mate (me^1)
        AR1_TOPO_WAIT = (0, 1, 2, 3, 6, 7, 4, 5)  # own -> mate -> adj -> diag
        wob_order = list(AR1_TOPO_SEND) + [0] if ar1_topo else list(range(1, WORLD)) + [0]

        def wob_owner(k):
            return xpeer(k) if ar1_topo else peer(k)

        def cp_wob(li, j, slot=1):
            k = wob_order[j]
            src = u32v(big("wo_b", li)).at[:, pl.ds(pl.multiple_of(wob_owner(k) * CHUNK, LANE), CHUNK)]
            dst = w1r.at[slot, pl.ds((j % 2) * 256, 256), pl.ds((j // 2) * CHUNK, CHUNK)]
            return pltpu.make_async_copy(src, dst, R["sem_wob"].at[j])

        def slot_copies(li, s, with_k9=True):
            """The weights layer li needs first, by the ring slot they occupy (prefetched as the slot frees).
            with_k9=False: a layer entered after its K-9 (enter="residual") needs no wqkv_a / K-9 mix weight."""
            if s == 0:
                qa = qa_copies(li, 0) if with_k9 else []
                return qa + [cp_gate(li, c) for c in range(gate_split)]
            if s == 1:
                qa = qa_copies(li, 1) if with_k9 else []
                return qa + [cp_gate(li, c) for c in range(gate_split, n_gate)]
            if s == 2:
                return [cp_wqb(li, 0), cp_wqb(li, 1), cp_shw2(li)]
            return []  # slots beyond 3 (expert_loop_depth 4) hold experts only

        def issue_slot(lx, s, with_k9=True):
            def go(li):
                for cp in slot_copies(li, s, with_k9):
                    cp.start()

            per_layer(lx, go)

        def issue_slot_traced(lx, slot):
            for s in range(slots):
                pl.when(slot == s)(functools.partial(issue_slot, lx, s))

        def issue(lx, make):
            def go(li):
                for cp in make(li):
                    cp.start()

            per_layer(lx, go)

        def wait(cps):
            for cp in cps:
                cp.wait()

        def need_order(li, with_k9):
            """A layer's first ring column in the order it is consumed (not the slot order)."""
            k9w = exit_order(li) if with_k9 else []
            return k9w + [cp_wqb(li, 0), cp_wqb(li, 1), cp_shw2(li)] + [cp_gate(li, c) for c in range(n_gate)]

        def exit_order(li):
            """A layer's K-9 weights (wqkv_a, the K-9 mix weight): all the exit layer reads."""
            return [cp for s in range(2) for cp in qa_copies(li, s)] + [
                cp_mix(li, "attn_mix", k) for k in range(MIX_CHUNKS)]  # fmt: skip

        def entered_order(li):
            """Layer 0's weights after an entry past its K-9. residual: wq_b + shared w2, then the second column
            (wo_a, wo_b, K-10 mix), then the router. attention: no wq_b; the second column, then the shared expert
            (its w13 too, which qb issues otherwise; slot 2 holds no wq_b), then the router."""
            second = ([cp_woa(li, k) for k in range(KA // QB)] + [cp_wob(li, j) for j in range(WORLD)]
                      + [cp_mix(li, "ffn_mix", k) for k in range(MIX_CHUNKS)])  # fmt: skip
            router = [cp_gate(li, c) for c in range(n_gate)]
            if enter_attention:
                return second + [cp_shw2(li)] + [cp for h in range(2) for cp in cp_shw13(li, h)] + router
            return [cp_wqb(li, 0), cp_wqb(li, 1), cp_shw2(li)] + second + router

        # ---------------------------------------------------------------- attention DMAs
        def tile_scalars(k):
            """csa2 _swa_window_compact for a uniform 6-row tile k (= request k)."""
            pos0 = sc("pos", k * ROWS_PER_REQUEST)
            uniform = (sc("st", k) == k * ROWS_PER_REQUEST) & (sc("st", k + 1) == (k + 1) * ROWS_PER_REQUEST)
            left = jnp.maximum(jnp.maximum(pos0 - (SWA_WINDOW - 1), 0), sc("meta", k * (2 + n_cols) + 1))
            right = jnp.where(uniform, pos0 + ROWS_PER_REQUEST, left)
            anchor = left // SWA_PAGE * SWA_PAGE
            return pos0, left, right, anchor, uniform

        def cp_pages(li, k, bank):
            _, _, _, anchor, _ = tile_scalars(k)
            base = sc("meta", k * (2 + n_cols))
            pool = big("swa", li)
            cps = []
            for p in range(SWA_PAGES):
                column = jnp.clip((anchor + p * SWA_PAGE - base) // SWA_PAGE, 0, n_cols - 1)
                phys = jnp.clip(sc("meta", k * (2 + n_cols) + 2 + column), 0, pool.shape[0] - 1)
                cps.append(pltpu.make_async_copy(pool.at[phys], R["swin"].at[bank, p], R["sem_pg"].at[bank, p]))
            return cps

        def wait_pages(bank):
            pool = big("swa", 0)
            for p in range(SWA_PAGES):
                pltpu.make_async_copy(pool.at[0], R["swin"].at[bank, p], R["sem_pg"].at[bank, p]).wait()

        def cp_rec(row, buf):
            return pltpu.make_async_copy(R["words"].at[row], R["rec"].at[buf], R["sem_rec"].at[buf])

        def start_attention_dmas(lx):
            issue(lx, lambda li: [cp for k in range(min(2, nt)) for cp in cp_pages(li, k, k)])
            for r in range(0 if l01 else rec_bufs):  # mk_l01: ratio-0 layers read no records
                cp_rec(r, r).start()

        # ---------------------------------------------------------------- shared math
        def gate_cols():
            """[g, 1] columns of the current gates (1a's `[1, g].T` pattern): post, comb[i][j], pre."""
            col = [gl[pl.ds(r, 1), pl.ds(0, g)].T for r in range(MIXES)]
            return col[0:MULT], [[col[MULT + MULT * i + j] for j in range(MULT)] for i in range(MULT)], col[20:24]

        def compute_rmix():
            """rmix_j = sum_i comb[i, j] * residual_i for every column (the next seam's y-independent half)."""
            _, comb_c, _ = gate_cols()
            for ec in range(HIDDEN // NORM_COLS):
                cs = pl.ds(ec * NORM_COLS, NORM_COLS)
                rv = [res[:, pl.ds(i * HIDDEN + ec * NORM_COLS, NORM_COLS)].astype(f32) for i in range(MULT)]
                for j in range(MULT):
                    acc = comb_c[0][j] * rv[0]
                    for i in range(1, MULT):
                        acc = acc + comb_c[i][j] * rv[i]
                    rmix[j, :, cs] = acc

        def write_gates(proj, sq, lx, scale_name, base_name):
            """shifted_post_pre_rms.finish_projection + the _pre_gates body on one 128-token block -> gl."""
            pt = proj.T  # [128, g]
            R["mh"][...] = jnp.zeros((MIXES, LANE), f32)
            R["mh"][:, pl.ds(0, g)] = pt[0:MIXES] + pt[MIXES : 2 * MIXES] + pt[2 * MIXES : 3 * MIXES]
            R["sqh"][...] = jnp.zeros((1, LANE), f32)
            R["sqh"][:, pl.ds(0, g)] = sq.T
            m = MULT
            mixed = R["mh"][...] * jax.lax.rsqrt(R["sqh"][...] / (m * HIDDEN) + rms_eps)
            scales = small_col(lx, scale_name, 3)
            bias = small_col(lx, base_name, MIXES)
            pre_mix = jax.nn.sigmoid(mixed[:m, :] * scales[:1, :] + bias[:m, :]) + hc_eps
            post_mix = jax.nn.sigmoid(mixed[m : 2 * m, :] * scales[1:2, :] + bias[m : 2 * m, :]) * HC_POST_MULT
            comb_logits = (mixed[2 * m :, :] * scales[2:3, :] + bias[2 * m :, :]).reshape(m, m, LANE)
            comb_mix = jax.nn.softmax(comb_logits, axis=1) + hc_eps
            comb_mix = comb_mix / (jnp.sum(comb_mix, axis=0, keepdims=True) + hc_eps)
            for _ in range(sinkhorn - 1):
                comb_mix = comb_mix / (jnp.sum(comb_mix, axis=1, keepdims=True) + hc_eps)
                comb_mix = comb_mix / (jnp.sum(comb_mix, axis=0, keepdims=True) + hc_eps)
            gl[pl.ds(0, m), :] = post_mix
            for i in range(m):
                gl[pl.ds(m + m * i, m), :] = comb_mix[i]
            gl[pl.ds(20, m), :] = pre_mix

        def value_norm(sq_val, lx, norm_name):
            inv = jax.lax.rsqrt(sq_val / HIDDEN + norm_eps)
            off, _ = SMALL_LAYOUT[norm_name]
            for cb in range(HIDDEN // NORM_COLS):
                cs = pl.ds(cb * NORM_COLS, NORM_COLS)
                w = slab_row(lx, pl.ds(off + cb * NORM_COLS, NORM_COLS))
                val[:, cs] = (val[:, cs].astype(f32) * inv * w).astype(bf16)

        def fp8_rows(x):
            """fp8_linear's per-row activation: (bf16(fp8 codes), scale); bf16(fp8) x fp8 is exact on the MXU (F-0135)."""
            xsc = jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True) / FP8_MAX, 1e-12)
            return (x / xsc).astype(fp8).astype(bf16), xsc

        def blocks_load(src, rows):
            """[n, 512] value of rows `rows` of a lane-blocked [4, n_rows, 128] ref."""
            return jnp.concatenate([src[j, rows, :] for j in range(src.shape[0])], axis=1)

        def blocks_store(dst, rows, v):
            for j in range(dst.shape[0]):
                dst[j, rows, :] = v[:, j * LANE : (j + 1) * LANE]

        def entry_rows(dst, src):
            """dst [g, n] = src [g, n], or src [t, n] (mk_trow_in) and dst's rows >= t zero, as XLA's pad left them."""
            n = src.shape[0]
            if n == dst.shape[0]:
                dst[...] = src[...]
                return
            dst[pl.ds(0, n), :] = src[...]
            dst[pl.ds(n, dst.shape[0] - n), :] = jnp.zeros((dst.shape[0] - n, dst.shape[1]), dst.dtype)

        def main_scales(row):
            """[1, 512] f32 record scales of query row `row`: one mscale row, or four [., 128] rows with mk_trow_in."""
            if not trow:
                return R["mscale"][pl.ds(row, 1), :]
            return jnp.concatenate([R["mscale"][pl.ds(row * 4 + j, 1), :] for j in range(MAX_SELECTED // LANE)], axis=1)

        def heads_store(dst, h, v):
            """dst[8t + h] = v[t] for t < g (token-major [g * 8, 512] rows of a lane-blocked ref)."""
            if strided:
                blocks_store(dst, pl.ds(h, g, stride=HEADS_LOCAL), v)
            else:
                for r in range(g):
                    blocks_store(dst, pl.ds(r * HEADS_LOCAL + h, 1), v[r : r + 1])

        def heads_load(src, h):
            if strided:
                return blocks_load(src, pl.ds(h, g, stride=HEADS_LOCAL))
            return jnp.concatenate([blocks_load(src, pl.ds(r * HEADS_LOCAL + h, 1)) for r in range(g)], axis=0)

        # ---------------------------------------------------------------- mk_l01: the Engram L1 apply
        def eg_decode():
            """engram_host.unpack_rows (MXFP4 when l01 == 1, FP8 e4m3fn when l01 == 2 -> bf16) then fp8_linear's
            per-row FP8 activation, into egx (K' order) and egxs. Slab j holds nibble j (MXFP4: 8 slabs of 768) or
            byte j (FP8: 4 slabs of 1536) of every payload word; a lane's E8M0 scale is byte
            8 c + w // (raw_words // 8) of the column scales (spread to the lanes by one-hot dots: exact, <= 255)."""
            egx = R["egx"]
            fp8_rows_mode = (l01 == 2) or (exit_eg == 2)
            raw_words = EG_RAW_WORDS_FP8 if fp8_rows_mode else EG_RAW_WORDS
            payload = EG_PAYLOAD_FP8 if fp8_rows_mode else EG_PAYLOAD
            slabs = EG_SLABS_FP8 if fp8_rows_mode else EG_SLABS
            words = R["egr"][:, pl.ds(0, payload)]  # [g, payload] i32 (rows >= t zero: codes 0)
            sw = R["egr"][:, pl.ds(payload, LANE)]  # [g, 128] i32: the 48 scale words, then zero words
            row = jax.lax.broadcasted_iota(i32, (LANE, payload), 0)
            lane = jax.lax.broadcasted_iota(i32, (LANE, payload), 1)
            q = 8 * (lane // raw_words) + (lane % raw_words) // (raw_words // 8)  # the lane's scale byte
            expo = None
            for k in range(4):  # scale word i byte k is scale byte 4 i + k
                bk = jnp.bitwise_and(jax.lax.shift_right_logical(sw, 8 * k), 0xFF).astype(f32).astype(bf16)
                sel = jnp.where((row < EG_SW) & (4 * row + k == q), 1.0, 0.0).astype(bf16)
                part = jnp.dot(bk, sel, preferred_element_type=f32)
                expo = part if expo is None else expo + part
            e = expo.astype(i32)
            power = jax.lax.bitcast_convert_type(jax.lax.shift_left(e, 23), f32)
            if not fp8_rows_mode:
                power = jnp.where(e == 0, 2.0**-127, power)
            invalid = e == 255
            amax = jnp.zeros((g, 1), f32)
            for j in range(slabs):
                if fp8_rows_mode:
                    # Exact bit-for-bit IEEE f32 decode of float8_e4m3fn (bias 7 -> 127, delta 120 = 960 >> 3):
                    # normals (mag 8..126): ((mag + 960) << 20); subnormals (0..7): mag * 2^-9; NaN (127): nan.
                    byte = jnp.bitwise_and(jax.lax.shift_right_logical(words, 8 * j), 0xFF)
                    mag = jnp.bitwise_and(byte, 0x7F)
                    norm = jax.lax.bitcast_convert_type(jax.lax.shift_left(mag + 960, 20), f32)
                    val = jnp.where(mag >= 8, norm, mag.astype(f32) * (2.0**-9))
                    val = jnp.where(mag == 0x7F, jnp.nan, val)
                    val = jnp.where(jnp.bitwise_and(byte, 0x80) != 0, -val, val)
                    xj = jnp.where(invalid, 0.0, val * power).astype(bf16)
                else:
                    nib = jnp.bitwise_and(jax.lax.shift_right_logical(words, 4 * j), 0xF)
                    mag = jnp.bitwise_and(nib, 7)  # E2M1 magnitude code: 0, 0.5, 1, 1.5, 2, 3, 4, 6
                    bits = jnp.where(mag >= 2, jax.lax.shift_left(mag + 252, 22), jnp.where(mag == 1, 252 << 22, 0))
                    bits = jnp.bitwise_or(bits, jax.lax.shift_left(jnp.bitwise_and(nib, 8), 28))
                    xj = jnp.where(invalid, 0.0, jax.lax.bitcast_convert_type(bits, f32) * power).astype(bf16)
                egx[:, pl.ds(j * payload, payload)] = xj
                amax = jnp.maximum(amax, jnp.max(jnp.abs(xj.astype(f32)), axis=1, keepdims=True))
            xs = jnp.maximum(amax / FP8_MAX, 1e-12)
            for j in range(slabs):
                cs = pl.ds(j * payload, payload)
                egx[:, cs] = (egx[:, cs].astype(f32) / xs).astype(fp8).astype(bf16)
            R["egxs"][...] = jnp.broadcast_to(xs, (g, LANE))

        def eg_w_copy(c, b):
            """wkv chunk c (kv block c's 640 columns of this rank, rows in K' order) into buffer b."""
            src = u32v(R["egk"]).at[pl.ds(c * (EG_K // 4), EG_K // 4), :]
            return pltpu.make_async_copy(src, R["egwb"].at[b], R["sem_egw"].at[b])

        def eg_w_copy_q(idx, b):
            """exit_eg: wkv quarter idx (0..19, 384 u32 rows = 2 * EG_KP fp8 rows) into buffer b."""
            src = u32v(R["egk"]).at[pl.ds(idx * EG_EXIT_QROWS, EG_EXIT_QROWS), :]
            return pltpu.make_async_copy(src, R["egwb"].at[b], R["sem_egw"].at[b])

        def eg_issue():
            if exit_eg:
                for idx in range(EG_BUFS):
                    eg_w_copy_q(idx, idx % EG_BUFS).start()
            else:
                for c in range(min(EG_BUFS, EG_CHUNKS)):
                    eg_w_copy(c, c % EG_BUFS).start()

        def eg_gemv():
            """fp8_linear(rows, wkv slice) -> egkv: per chunk, the full-K dot of the codes (bf16(fp8) x fp8, exact
            products, F-0135) in EG_KP-row pieces, times the row and column scales, bf16. Each freed buffer takes the
            chunk (or quarter for exit_eg) EG_BUFS ahead."""
            xs = R["egxs"][:, pl.ds(0, 1)]
            if exit_eg:
                pieces_per_q = EG_EXIT_QROWS // (EG_KP // 4)
                total_q = EG_CHUNKS * EG_EXIT_QUARTERS
                for c in range(EG_CHUNKS):
                    acc = None
                    for q in range(EG_EXIT_QUARTERS):
                        idx = c * EG_EXIT_QUARTERS + q
                        b = idx % EG_BUFS
                        eg_w_copy_q(idx, b).wait()
                        for p in range(pieces_per_q):
                            w = pltpu.bitcast(R["egwb"][b, pl.ds(p * (EG_KP // 4), EG_KP // 4), :], fp8)
                            k0 = (q * pieces_per_q + p) * EG_KP
                            part = jnp.dot(R["egx"][:, pl.ds(k0, EG_KP)], w, preferred_element_type=f32)
                            acc = part if acc is None else acc + part
                        if idx + EG_BUFS < total_q:
                            eg_w_copy_q(idx + EG_BUFS, b).start()
                    s = R["egs"][:, pl.ds(c * EG_PART, EG_PART)]
                    R["egkv"][:, pl.ds(c * EG_PART, EG_PART)] = (acc * xs * s).astype(bf16)
                return
            for c in range(EG_CHUNKS):
                b = c % EG_BUFS
                eg_w_copy(c, b).wait()
                acc = None
                for p in range(EG_K // EG_KP):
                    w = pltpu.bitcast(R["egwb"][b, pl.ds(p * (EG_KP // 4), EG_KP // 4), :], fp8)  # [768, 640]
                    part = jnp.dot(R["egx"][:, pl.ds(p * EG_KP, EG_KP)], w, preferred_element_type=f32)
                    acc = part if acc is None else acc + part
                if c + EG_BUFS < EG_CHUNKS:
                    eg_w_copy(c + EG_BUFS, b).start()
                s = R["egs"][:, pl.ds(c * EG_PART, EG_PART)]
                R["egkv"][:, pl.ds(c * EG_PART, EG_PART)] = (acc * xs * s).astype(bf16)

        def eg_own():
            return pl.ds(pl.multiple_of(me * EG_PART, LANE), EG_PART)

        def eg_copies(owner, k):
            """This rank's value slice / key partials (owner's) to the rank k places after the owner."""
            dev = (jax.lax.rem(owner + k, WORLD),)
            cs = pl.ds(pl.multiple_of(owner * EG_PART, LANE), EG_PART)
            return (pltpu.make_async_remote_copy(R["egv"].at[:, cs], R["egv"].at[:, cs], R["eg_send"].at[k],
                                                 R["eg_recv"].at[k], device_id=dev, device_id_type=mesh_id),
                    pltpu.make_async_remote_copy(R["egp"].at[owner], R["egp"].at[owner], R["egp_send"].at[k],
                                                 R["egp_recv"].at[k], device_id=dev, device_id_type=mesh_id))  # fmt: skip

        def engram_seam(post_c, pre_c):
            """Layer 1's K-9 with the Engram write (engram_tp8_split.split_gate_local): fold y into the residual (bf16),
            the gate's rank-local sums over this rank's 640 columns of each stream, one all-gather of (value slice,
            partials), the gate for whole rows, residual += gate * value (bf16), then the collapse with the incoming pre.
            Returns the [g, 128] partial square sums of the new residual and of the collapsed value."""
            hsq = [None] * MULT
            for ec in range(HIDDEN // NORM_COLS):
                cs = pl.ds(ec * NORM_COLS, NORM_COLS)
                yv = ynat[:, cs]
                for j in range(MULT):
                    nbf = (post_c[j] * yv + rmix[j, :, cs]).astype(bf16)
                    res[:, pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)] = nbf
                    nf = nbf.astype(f32)
                    for k in range(NORM_COLS // LANE):
                        qq = nf[:, k * LANE : (k + 1) * LANE]
                        hsq[j] = qq * qq if hsq[j] is None else hsq[j] + qq * qq
            if l01 and eg_at == 0:
                eg_gemv()
            own = eg_own()
            lane_g = jax.lax.broadcasted_iota(i32, (g, LANE), 1)
            part = jnp.zeros((g, LANE), f32)
            for j in range(MULT):
                key = R["egkv"][:, pl.ds(j * EG_PART, EG_PART)].astype(f32)
                hs = res[:, pl.ds(pl.multiple_of(j * HIDDEN + me * EG_PART, LANE), EG_PART)].astype(f32)
                ws = R["egw"][pl.ds(j, 1), own]
                part = jnp.where(lane_g == j, jnp.sum(key * key, axis=1, keepdims=True), part)
                part = jnp.where(lane_g == MULT + j, jnp.sum(hs * ws * key, axis=1, keepdims=True), part)
            R["egp"][me] = part
            R["egv"][:, own] = R["egkv"][:, pl.ds(MULT * EG_PART, EG_PART)]
            for k in range(1, WORLD):
                for cp in eg_copies(me, k):
                    cp.start()
            for k in range(1, WORLD):
                for cp in eg_copies(jax.lax.rem(me - k + WORLD, WORLD), k):
                    cp.wait_recv()
            sums = R["egp"][0]
            for r in range(1, WORLD):  # rank order on every rank: the gate is identical everywhere
                sums = sums + R["egp"][r]

            def lane_of(v, j):  # [g, 1] = v[:, j] (a masked lane sum: no unaligned lane slice)
                return jnp.sum(jnp.where(lane_g == j, v, 0.0), axis=1, keepdims=True)

            gate = []
            for j in range(MULT):
                hm = jnp.sum(hsq[j], axis=1, keepdims=True) / HIDDEN
                rstd = jax.lax.rsqrt(hm + eg_eps) * jax.lax.rsqrt(lane_of(sums, j) / HIDDEN + eg_eps)
                dot = lane_of(sums, MULT + j) * rstd * HIDDEN**-0.5
                mag = jnp.sqrt(jnp.maximum(jnp.abs(dot), eg_clamp))
                # engram_host.signed_sqrt: the sign bit decides, so -0.0 stays negative
                neg = pltpu.bitcast(dot, i32) < 0
                gate.append(jax.nn.sigmoid(jnp.where(neg, -mag, mag)))
            rsq = jnp.zeros((g, LANE), f32)
            vsq = jnp.zeros((g, LANE), f32)
            for ec in range(HIDDEN // NORM_COLS):
                cs = pl.ds(ec * NORM_COLS, NORM_COLS)
                vv = R["egv"][:, cs].astype(f32)
                news = []
                for j in range(MULT):
                    rs = pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)
                    nbf = (res[:, rs].astype(f32) + gate[j] * vv).astype(bf16)
                    res[:, rs] = nbf
                    nf = nbf.astype(f32)
                    for k in range(NORM_COLS // LANE):
                        qq = nf[:, k * LANE : (k + 1) * LANE]
                        rsq = rsq + qq * qq
                    news.append(nf)
                v = functools.reduce(jnp.add, [pre_c[j] * news[j] for j in range(MULT)]).astype(bf16)
                val[:, cs] = v
                vf = v.astype(f32)
                for k in range(NORM_COLS // LANE):
                    qq = vf[:, k * LANE : (k + 1) * LANE]
                    vsq = vsq + qq * qq
            for k in range(1, WORLD):
                for cp in eg_copies(me, k):
                    cp.wait_send()
            return rsq, vsq

        # ================================================================ entry
        for k in range(1, WORLD):
            pl.semaphore_signal(barrier, 1, device_id=(peer(k),), device_id_type=mesh_id)
        rstage, sem_st = R["rstage"], R["sem_st"]
        if stage_par:  # a buffer per staged stream: rstage's slots, then (when not flat_u32) xg and (tp == t) xs
            stage_bufs = (
                [rstage.at[k] for k in range(rstage.shape[0])]
                + ([] if flat_u32 else [R["xg"]])
                + ([R["xs"]] if tp == t else [])
            )
            if len(stage_bufs) != MULT + 1:
                raise ValueError(f"mk_stage_par: {len(stage_bufs)} staging buffers for {MULT + 1} streams")
            stage_sems = [sem_st.at[k] for k in range(MULT + 1)]
        else:  # the 2-slot ring
            stage_bufs = [rstage.at[k % 2] for k in range(MULT + 1)]
            stage_sems = [sem_st.at[k % 2] for k in range(MULT + 1)]

        def cp_stage(src, buf):
            return pltpu.make_async_copy(src, stage_bufs[buf], stage_sems[buf])

        def entry_column():
            if entered:
                issue(0, entered_order)
            else:
                issue(0, lambda li: need_order(li, True))

        n_first = 0 if entered else 1  # the pending y goes through the staging buffers first
        stage_in = ([] if entered else [cp_stage(R["y_in"], 0)]) + ([] if l01 else [  # mk_l01: no residual yet
            cp_stage(R["res_in"].at[:, pl.ds(i * HIDDEN, HIDDEN)], i + n_first) for i in range(MULT)])  # fmt: skip

        def finish_stage_in():
            for i, cp in enumerate(stage_in):
                cp.wait()
                if i < n_first:
                    ynat[pl.ds(0, t), :] = stage_bufs[0][...].astype(f32)
                else:
                    res[pl.ds(0, t), pl.ds((i - n_first) * HIDDEN, HIDDEN)] = stage_bufs[i][...]
                if not stage_par and i + 2 < len(stage_in):
                    stage_in[i + 2].start()

        if att_order:  # mk_att_entry_order: att_dmas -> stage_in -> entered_order (no 23 MiB HoL block before attn)
            start_attention_dmas(0)
            if stage_par:
                for cp in stage_in:
                    cp.start()
                issue(0, entered_order)
            else:
                stage_in[0].start()
                stage_in[1].start()
        elif stage_par:  # every stream's copy first, so its bytes land ahead of the entry column's weights
            for cp in stage_in:
                cp.start()
            if entry_prefetch:  # layer 0's first column behind the stage-in (layer(0) then issues nothing)
                entry_column()
        else:
            if entry_prefetch:  # layer 0's first column now, under the stage-in and rmix (layer(0) then issues nothing)
                entry_column()
            for cp in stage_in[:2]:
                cp.start()
        if g > t:
            res[pl.ds(t, g - t), :] = jnp.zeros((g - t, WIDTH), bf16)
            ynat[pl.ds(t, g - t), :] = jnp.zeros((g - t, HIDDEN), f32)
        gl[...] = jnp.zeros((MIXES, LANE), f32)
        gl[:, pl.ds(0, R["gin"].shape[-1])] = R["gin"][...]  # [24, t], or a previous call's raw [24, 128]
        if g > t:  # padding tokens: no tile writes them, the o-proj reads them
            for name in ("q3",):
                blocks_store(R[name], pl.ds(t * HEADS_LOCAL, (g - t) * HEADS_LOCAL),
                             jnp.zeros(((g - t) * HEADS_LOCAL, HEAD_DIM), f32))  # fmt: skip
        if not defer_stage_in:
            finish_stage_in()
            if att_order and not stage_par:
                issue(0, entered_order)
        if enter_residual:  # the first layer's K-9 ran outside: its q_lora / kv rows are inputs (rows >= t zero)
            entry_rows(R["qlr"], R["qlr_in"])
            entry_rows(R["kvr"], R["kv_in"])
        elif enter_attention:  # its qb too: the RoPE'd bf16 q (row 8t + h, rows >= 8t zero) into q3 as qb leaves it
            q_rows = pl.ds(0, R["q_in"].shape[0])  # g * 8, or t * 8 with mk_trow_in (q3's rows past it zeroed above)
            for j in range(HEAD_DIM // LANE):
                R["q3"][j, q_rows, :] = R["q_in"][:, pl.ds(j * LANE, LANE)].astype(f32)
            entry_rows(R["kvr"], R["kv_in"])
        elif l01:  # layer 0's K-9 broadcasts the embedding rows (no residual to mix); the Engram rows' FP8 codes
            eg_decode()
        else:
            compute_rmix()  # layer 0's K-9
        if hoist_cs:  # mk_hoist_cs: expand step-constant cos/sin once into cs_lanes [2, g, 128] VMEM
            cos0, sin0 = _cos_sin_lanes(R["cos_sin"][...], rotary_dim=R["cos_sin"].shape[-1], inverse=False)
            R["cs_lanes"][0] = cos0
            R["cs_lanes"][1] = sin0
        if exit_eg and n_layers == 1 and entered:  # single-layer entered call skips k9(0): issue wkv quarters here
            eg_issue()

        # DSpark capture (capture_layers): the stream mean of a listed layer's attention-input residual (after its
        # K-9, or the entered residual when K-9 ran outside), what serving's hook takes before the layer runs
        # (mhc_stream_mean(state.residual): +0 + s0 + s1 + s2 + s3 in f32, times 1/4, bf16). Staged in rstage[0] (idle
        # between the stage-in and the exit) and written to capture lanes k * 5120 (rows first, as every output) under
        # the rest of the layer.
        def cap_index(lx):
            """(captured?, block k of `capture`): static for an unrolled layer, traced in the layer loop."""
            if isinstance(lx, int):
                return lx in capture_layers, (capture_layers.index(lx) if lx in capture_layers else 0)
            hit, k = None, jnp.int32(0)
            for kk, li in enumerate(capture_layers):
                hit = (lx == li) if hit is None else hit | (lx == li)
                k = jnp.where(lx == li, jnp.int32(kk), k)
            return (False if hit is None else hit), k

        def cap_copy(k):
            cols = pl.ds(k * HIDDEN if isinstance(k, int) else pl.multiple_of(k * HIDDEN, LANE), HIDDEN)
            return pltpu.make_async_copy(rstage.at[0], R["capture"].at[:, cols], sem_st.at[0])

        def capture_start(lx):
            hit, k = cap_index(lx)

            def go():
                for c in range(HIDDEN // CHUNK):
                    acc = jnp.zeros((t, CHUNK), f32)
                    for j in range(MULT):
                        acc = acc + res[pl.ds(0, t), pl.ds(j * HIDDEN + c * CHUNK, CHUNK)].astype(f32)
                    rstage[0, :, pl.ds(c * CHUNK, CHUNK)] = (acc * (1.0 / MULT)).astype(bf16)
                cap_copy(k).start()

            _when(hit, go)

        def capture_wait(lx):
            hit, k = cap_index(lx)
            _when(hit, lambda: cap_copy(k).wait())

        # ================================================================ one layer
        def engram_fold(post_c):
            """exit_engram: the exit seam's fold (residual += post * y + comb mixing) into res, then the exit layer's
            Engram gate per (row, copy) over it: hooks.tpu_dsv41_engram_gate's math on the whole kv (key per copy, then
            the value), f32 sums over 128-lane partials. Returns the gates, MULT [g, 1] f32 columns."""
            hsq = [jnp.zeros((g, LANE), f32) for _ in range(MULT)]
            ksq = [jnp.zeros((g, LANE), f32) for _ in range(MULT)]
            dot = [jnp.zeros((g, LANE), f32) for _ in range(MULT)]
            for ec in range(HIDDEN // NORM_COLS):
                cs = pl.ds(ec * NORM_COLS, NORM_COLS)
                yv = ynat[:, cs]
                for j in range(MULT):
                    nbf = (post_c[j] * yv + rmix[j, :, cs]).astype(bf16)
                    res[:, pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)] = nbf
                    h = nbf.astype(f32)
                    key = R["eg_kv"][:, pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)].astype(f32)
                    hw = h * R["eg_w"][pl.ds(j, 1), cs]
                    for k in range(NORM_COLS // LANE):
                        ls = slice(k * LANE, (k + 1) * LANE)
                        hsq[j] = hsq[j] + h[:, ls] * h[:, ls]
                        ksq[j] = ksq[j] + key[:, ls] * key[:, ls]
                        dot[j] = dot[j] + hw[:, ls] * key[:, ls]
            gates = []
            for j in range(MULT):
                rstd = jax.lax.rsqrt(jnp.sum(hsq[j], axis=1, keepdims=True) / HIDDEN + eg_eps) * jax.lax.rsqrt(
                    jnp.sum(ksq[j], axis=1, keepdims=True) / HIDDEN + eg_eps)  # fmt: skip
                dj = jnp.sum(dot[j], axis=1, keepdims=True) * rstd * (HIDDEN**-0.5)
                mag = jnp.sqrt(jnp.maximum(jnp.abs(dj), eg_clamp))
                # engram_host.signed_sqrt: the sign bit decides, so -0.0 stays negative
                neg = pltpu.bitcast(dj, i32) < 0
                gates.append(jax.nn.sigmoid(jnp.where(neg, -mag, mag)))
            return gates

        def k9(lx, exit_layer=False):
            """MoE->attention seam of layer lx: residual += post * y (+ comb mixing), collapse with pre, norms,
            wqkv_a W8A8 + q/kv RMSNorm + kv RoPE, mix projection + gates (rung 1b's _seam). exit_layer: the exit
            layer's (nothing of it runs after: no second column; q_lora / kv to the exit outputs)."""
            post_c, _, pre_c = gate_cols()
            # mk_l01: layer 0 broadcasts the embedding rows into the 4 streams and, with no pre yet, its attention input
            # is the norm of stream 0 (deepseek_v4_mhc._combine); layer 1 applies the Engram write in between
            embed = bool(l01) and lx == 0 and not exit_layer
            eg_seam = (bool(l01) and lx == 1 and not exit_layer) or (bool(exit_eg) and exit_layer)
            if eg_seam:
                rsq, vsq = engram_seam(post_c, pre_c)
            else:
                rsq = jnp.zeros((g, LANE), f32)
                vsq = jnp.zeros((g, LANE), f32)
            eg_gate = engram_fold(post_c) if exit_layer and exit_engram else None
            for ec in range(0 if eg_seam else HIDDEN // NORM_COLS):
                cs = pl.ds(ec * NORM_COLS, NORM_COLS)
                yv = ynat[:, cs]
                news = []
                for j in range(MULT):
                    if embed:
                        nbf = yv.astype(bf16)
                    elif eg_gate is None:
                        nbf = (post_c[j] * yv + rmix[j, :, cs]).astype(bf16)
                    else:  # engram_gate's h + gate * value on the folded residual engram_fold stored
                        h = res[:, pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)].astype(f32)
                        nbf = (h + eg_gate[j] * R["eg_kv"][:, pl.ds(MULT * HIDDEN + ec * NORM_COLS, NORM_COLS)]
                               .astype(f32)).astype(bf16)  # fmt: skip
                    res[:, pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)] = nbf
                    nf = nbf.astype(f32)
                    for k in range(NORM_COLS // LANE):
                        q = nf[:, k * LANE : (k + 1) * LANE]
                        rsq = rsq + q * q
                    news.append(nf)
                if embed:
                    v = news[0].astype(bf16)
                else:
                    v = functools.reduce(jnp.add, [pre_c[j] * news[j] for j in range(MULT)]).astype(bf16)
                val[:, cs] = v
                vf = v.astype(f32)
                for k in range(NORM_COLS // LANE):
                    q = vf[:, k * LANE : (k + 1) * LANE]
                    vsq = vsq + q * q
            sq_res = jnp.sum(rsq, axis=1, keepdims=True)
            value_norm(jnp.sum(vsq, axis=1, keepdims=True), lx, "attn_norm")
            # wqkv_a: two K halves from ring slots 0 / 1
            x_q, x_scale = _quantize(val, fp8)
            half = HIDDEN // 2
            qa_off, _ = SMALL_LAYOUT["qa_s"]

            def qa_cols(c, off=0):
                return pl.ds(off + c * QA_CHUNK if isinstance(c, int) else pl.multiple_of(off + c * QA_CHUNK, LANE),
                             QA_CHUNK)  # fmt: skip

            def qa_chunk(c, wcols):
                """qy chunk c (lanes c * QA_CHUNK..) from the ring slots' lanes `wcols`."""
                cols = qa_cols(c)
                acc = None
                for s in range(2):
                    w = pltpu.bitcast(w1r[s, :, wcols], fp8)
                    part = jax.lax.dot_general(x_q[:, s * half : (s + 1) * half], w, (((1,), (0,)), ((), ())),
                                               preferred_element_type=f32)  # fmt: skip
                    acc = part if acc is None else acc + part
                qs = slab_row(lx, qa_cols(c, qa_off))
                R["qy"][:, cols] = (acc * x_scale * qs).astype(bf16)

            def qa_gather(c, k):
                """mk_k9_derep: qy chunk c (all g rows) to the rank k places after this one (its chunk-c semaphore)."""
                cols = qa_cols(c)
                return pltpu.make_async_remote_copy(R["qy"].at[:, cols], R["qy"].at[:, cols], R["qa_send"].at[k],
                                                    R["qa_recv"].at[c], device_id=(peer(k),), device_id_type=mesh_id)  # fmt: skip

            if derep:
                wait([cp for s in range(2) for cp in qa_copies(0, s)])

                pl.when(has_qa)(lambda: qa_chunk(qa_own, pl.ds(0, QA_CHUNK)))
                if barrier_in_k9:  # the call's first remote write: every peer has entered the call
                    _when(lx == 0, lambda: pl.semaphore_wait(barrier, WORLD - 1))

                def send_own():
                    for k in range(1, WORLD):
                        qa_gather(qa_own, k).start()

                pl.when(has_qa)(send_own)
            else:
                wait([cp_qa(0, s, c) for s in range(2) for c in range(N_QA)])
                for c in range(N_QA):
                    cols = pl.ds(c * QA_CHUNK, QA_CHUNK)
                    acc = None
                    for s in range(2):
                        w = pltpu.bitcast(w1r[s, :, cols], fp8)
                        part = jax.lax.dot_general(x_q[:, s * half : (s + 1) * half], w, (((1,), (0,)), ((), ())),
                                                   preferred_element_type=f32)  # fmt: skip
                        acc = part if acc is None else acc + part
                    qs = slab_row(lx, pl.ds(qa_off + c * QA_CHUNK, QA_CHUNK))
                    R["qy"][:, cols] = (acc * x_scale * qs).astype(bf16)
            if ar_prefetch == 2 and not exit_layer:  # a later layer's wo_b went into WOB_AR_SLOT at the previous MoE AR
                issue(lx, lambda li: [cp_woa(li, k) for k in range(KA // QB)])
                _when(lx == 0, lambda: issue(lx, lambda li: [cp_wob(li, j) for j in range(WORLD)]))
            elif not exit_layer:
                issue(lx, lambda li: [cp_woa(li, k) for k in range(KA // QB)] + [cp_wob(li, j) for j in range(WORLD)])
            if (l01 and eg_at == 1 and lx == 0 and not exit_layer) or (
                exit_eg and lx == n_layers - 1 and not exit_layer
            ):  # the wkv chunks behind o-proj weights
                eg_issue()

            def qa_epilogue():
                if hoist_cs:
                    y_vmem = R["qy"]
                    R["qlr"][...] = _rms_norm(
                        y_vmem[:, :Q_RANK].astype(f32), small(lx, "q_norm")[...], qa_eps
                    ).astype(R["qlr"].dtype)
                    kv = _rms_norm(y_vmem[:, Q_RANK:].astype(f32), small(lx, "kv_norm")[...], qa_eps)
                    R["kvr"][:, : KV_DIM - LANE] = kv[:, : KV_DIM - LANE].astype(R["kvr"].dtype)
                    tail = kv[:, KV_DIM - LANE :].astype(f32)
                    R["kvr"][:, KV_DIM - LANE :] = (
                        tail * R["cs_lanes"][0] + _rotate_gptj(tail) * R["cs_lanes"][1]
                    ).astype(R["kvr"].dtype)
                else:
                    _finish(R["qy"], small(lx, "q_norm"), small(lx, "kv_norm"), R["cos_sin"], R["qlr"], R["kvr"],
                            q_rank=Q_RANK, eps=qa_eps)  # fmt: skip
                if exit_layer:
                    if trow_out:
                        R["qlr_out"][...] = R["qlr"][pl.ds(0, t), :]
                        R["kvx_out"][...] = R["kvr"][pl.ds(0, t), :]
                    else:
                        R["qlr_out"][...] = R["qlr"][...]
                        R["kvx_out"][...] = R["kvr"][...]
                else:
                    R["kv_out"][lx] = R["kvr"][pl.ds(0, t), :] if trow_out else R["kvr"][...]

            if not derep:
                qa_epilogue()
            # mix projection (3-part bf16 weight, mixb) + gates
            wait([cp_mix(0, "attn_mix", k) for k in range(MIX_CHUNKS)])
            krows = WIDTH // MIX_CHUNKS
            proj = None
            for k in range(MIX_CHUNKS):
                w = pltpu.bitcast(R["mixb"][:, pl.ds(k * LANE, LANE)], bf16)
                part = jnp.dot(res[:, pl.ds(k * krows, krows)], w, preferred_element_type=f32)
                proj = part if proj is None else proj + part
            if not exit_layer:
                issue(lx, lambda li: [cp_mix(li, "ffn_mix", k) for k in range(MIX_CHUNKS)])
            if gl_k9 and not exit_layer:  # mk_gates_late: oproj gates them under the RS round (gl's first reader)
                R["k9p_s"][...] = proj
                R["k9sq_s"][...] = sq_res
            else:  # the exit layer has no oproj after it
                write_gates(proj, sq_res, lx, "attn_scale", "attn_base")
            if derep:  # the qy gather landed under the mix projection: the peers' chunks, then the norms and RoPE
                for c in range(N_QA):
                    pl.when(me != c)(lambda c=c: qa_gather(c, 1).wait_recv())

                def sent_own():  # before the next layer reuses qa_send
                    for k in range(1, WORLD):
                        qa_gather(qa_own, k).wait_send()

                pl.when(has_qa)(sent_own)
                qa_epilogue()

        def qb(lx):
            """TP8 wq_b (fp8_linear's per-row FP8 activations) + V4 RoPE on each head's last 64 lanes -> q3."""
            xq, xsc = fp8_rows(R["qlr"][...].astype(f32))
            wait([cp_wqb(0, h) for h in range(2)])
            if hoist_cs:
                cos, sin = R["cs_lanes"][0], R["cs_lanes"][1]
            else:
                cos, sin = _cos_sin_lanes(R["cos_sin"][...], rotary_dim=R["cos_sin"].shape[-1], inverse=False)
            off, _ = SMALL_LAYOUT["wq_b_s"]
            for h in range(HEADS_LOCAL):
                w = pltpu.bitcast(w1r[2, pl.ds((h // 4) * 320, 320), pl.ds((h % 4) * HEAD_DIM, HEAD_DIM)], fp8)
                qs = slab_row(lx, pl.ds(off + h * HEAD_DIM, HEAD_DIM))
                qh = _bf16r(jnp.dot(xq, w, preferred_element_type=f32) * xsc * qs)
                tail = qh[:, HEAD_DIM - LANE :]
                rot = _bf16r(tail * cos + _rotate_gptj(tail) * sin)
                heads_store(R["q3"], h, jnp.concatenate([qh[:, : HEAD_DIM - LANE], rot], axis=1))
            issue(lx, lambda li: [cp for h in range(2) for cp in cp_shw13(li, h)])

        def unpack_records(buf, dec):
            """csa2 main_unpack of one row: byte g of word w at record k -> dec[k, g * 128 + w] (FP8)."""
            src = R["rec"].at[buf]
            unpack_rows = 64
            for row in range(0, MAX_SELECTED, unpack_rows):
                words = src[pl.ds(row, unpack_rows), :]
                for subrow in range(0, unpack_rows, 32):
                    subwords = words[subrow : subrow + 32]
                    halves = (subwords.astype(jnp.uint16), jax.lax.shift_right_logical(subwords, 16).astype(jnp.uint16))
                    for group in range(4):
                        h16 = halves[group // 2]
                        if group % 2:
                            pairs = pltpu.bitcast(h16, u32)
                            pairs = jax.lax.shift_right_logical(pairs, jnp.uint32(8))
                            h16 = pltpu.bitcast(pairs, jnp.uint16)
                        bits = h16.astype(jnp.uint8)
                        dec[pl.ds(row + subrow, 32), pl.ds(group * LANE, LANE)] = jax.lax.bitcast_convert_type(bits, fp8)

        def attention(lx):
            """csa2 (uniform 6-row tiles) on the high-level MXU API: one tile (request) per loop step."""
            scale2 = sm_scale * LOG2E

            def tile_vreg_opt(k, carry):
                is_static = isinstance(k, int)
                sink = small_col(lx, "sink", HEADS_LOCAL) * LOG2E  # [8, 1]
                bank = (k % 2) if is_static else jax.lax.rem(k, 2)
                pos0, left, right, anchor, uniform = tile_scalars(k)
                wait_pages(bank)
                win = R["swin"][bank].reshape(SWA_KEYS, HEAD_DIM)
                key_col = anchor + jax.lax.broadcasted_iota(i32, (SWA_KEYS, 1), 0)
                win = jnp.where((key_col >= left) & (key_col < right), win, jnp.zeros_like(win))
                if swa_overlay:  # this step's kv rows of request k at window rows pos - anchor (one-hot: exact)
                    tok = jax.lax.broadcasted_iota(i32, (1, g), 1)
                    tpos = jnp.zeros((1, g), i32)
                    for r in range(t):
                        tpos = jnp.where(tok == r, sc("pos", r), tpos)
                    own = (tok // ROWS_PER_REQUEST == k) & (tok < t)
                    hit = own & (tpos == key_col)  # [256, g]: token t's kv row at window row pos_t - anchor
                    over = jnp.dot(hit.astype(bf16), R["kvr"][...], preferred_element_type=f32).astype(bf16)
                    win = jnp.where(jnp.any(hit, axis=1, keepdims=True), over, win)
                # Write masked+overlaid win back to swin[bank] (idle until cp_pages after pv_swa) so 256 KiB win
                # is never held live in Vregs across the 6-row main-record loop.
                for p in range(SWA_PAGES):
                    R["swin"][bank, p] = win[p * SWA_PAGE : (p + 1) * SWA_PAGE]
                rows8 = ROWS_PER_REQUEST * HEADS_LOCAL
                qoff = k * rows8 if is_static else pl.multiple_of(k * rows8, 8)
                qblk = blocks_load(R["q3"], pl.ds(qoff, rows8)).astype(bf16)
                s_swa = jax.lax.dot_general(qblk, win, (((1,), (1,)), ((), ())), preferred_element_type=f32)
                key_lane = anchor + jax.lax.broadcasted_iota(i32, (1, SWA_KEYS), 1)
                key512 = jax.lax.broadcasted_iota(i32, (1, MAX_SELECTED), 1)
                q_pad = jnp.zeros((HEADS_LOCAL, HEAD_DIM), bf16)
                p_pad = jnp.zeros((HEADS_LOCAL, MAX_SELECTED), bf16)
                inv, swa_p = [], []
                if rec_hoist:
                    for i in range(ROWS_PER_REQUEST):
                        row = k * ROWS_PER_REQUEST + i
                        buf = (row % rec_bufs) if is_static else jax.lax.rem(row, rec_bufs)
                        cp_rec(row, buf).wait()

                def _row_off(row):
                    return row * HEADS_LOCAL if is_static else pl.multiple_of(row * HEADS_LOCAL, 8)

                def _softmax_row(i, row, s_m):
                    pos_i = pos0 + i
                    lo = jnp.maximum(left, pos_i - (SWA_WINDOW - 1))
                    hi = jnp.minimum(right, pos_i + 1)
                    s_i = s_swa[i * HEADS_LOCAL : (i + 1) * HEADS_LOCAL]
                    s_i = jnp.where((key_lane >= lo) & (key_lane < hi), s_i * scale2, -jnp.inf)
                    kv_scales = main_scales(row)
                    if have_counts:
                        count = sc("cnt", row)
                    else:
                        count = jnp.minimum((sc("pos", row) + 1) // kinds_ref[lx], MAX_SELECTED)
                    m_i = jnp.where(key512 < count, s_m * (kv_scales * scale2), -jnp.inf)
                    logits = jnp.concatenate([m_i, s_i], axis=1)
                    mx = jnp.maximum(sink, jnp.max(logits, axis=1, keepdims=True))
                    e = jnp.exp2(logits - mx)
                    den = jnp.exp2(sink - mx) + jnp.sum(e, axis=1, keepdims=True)
                    p_m = (e[:, :MAX_SELECTED] * kv_scales).astype(bf16)
                    p_m = jnp.concatenate([p_m, p_pad], axis=0)
                    return p_m, e[:, MAX_SELECTED:].astype(bf16), 1.0 / den

                dec0, dec1 = R["dec"], R["dec2"]
                for p in range(ROWS_PER_REQUEST // 2):
                    i0, i1 = 2 * p, 2 * p + 1
                    row0, row1 = k * ROWS_PER_REQUEST + i0, k * ROWS_PER_REQUEST + i1
                    buf0 = (row0 % rec_bufs) if is_static else jax.lax.rem(row0, rec_bufs)
                    buf1 = (row1 % rec_bufs) if is_static else jax.lax.rem(row1, rec_bufs)

                    if not rec_hoist:
                        cp_rec(row0, buf0).wait()
                    unpack_records(buf0, dec0)
                    if not rec_hoist:
                        _when(row0 + rec_bufs < t, lambda row0=row0, buf0=buf0: cp_rec(row0 + rec_bufs, buf0).start())
                    q0 = jnp.concatenate([qblk[i0 * HEADS_LOCAL : (i0 + 1) * HEADS_LOCAL], q_pad], axis=0)
                    s_m0 = jax.lax.dot_general(q0, dec0[...], (((1,), (1,)), ((), ())), preferred_element_type=f32)[
                        :HEADS_LOCAL
                    ]

                    if not rec_hoist:
                        cp_rec(row1, buf1).wait()
                    unpack_records(buf1, dec1)
                    if not rec_hoist:
                        _when(row1 + rec_bufs < t, lambda row1=row1, buf1=buf1: cp_rec(row1 + rec_bufs, buf1).start())
                    q1 = jnp.concatenate([qblk[i1 * HEADS_LOCAL : (i1 + 1) * HEADS_LOCAL], q_pad], axis=0)
                    s_m1 = jax.lax.dot_general(q1, dec1[...], (((1,), (1,)), ((), ())), preferred_element_type=f32)[
                        :HEADS_LOCAL
                    ]

                    p_m0, swa_p0, inv0 = _softmax_row(i0, row0, s_m0)
                    inv.append(inv0)
                    swa_p.append(swa_p0)
                    pv0 = jnp.dot(p_m0, dec0[...], preferred_element_type=f32)[:HEADS_LOCAL]
                    blocks_store(R["q3"], pl.ds(_row_off(row0), HEADS_LOCAL), pv0)

                    p_m1, swa_p1, inv1 = _softmax_row(i1, row1, s_m1)
                    inv.append(inv1)
                    swa_p.append(swa_p1)
                    pv1 = jnp.dot(p_m1, dec1[...], preferred_element_type=f32)[:HEADS_LOCAL]
                    blocks_store(R["q3"], pl.ds(_row_off(row1), HEADS_LOCAL), pv1)

                pv_swa = jnp.dot(
                    jnp.concatenate(swa_p, axis=0), R["swin"][bank].reshape(SWA_KEYS, HEAD_DIM),
                    preferred_element_type=f32,
                )
                _when(k + 2 < nt, lambda: issue(lx, lambda li: cp_pages(li, k + 2, bank)))

                for i in range(ROWS_PER_REQUEST):
                    row = k * ROWS_PER_REQUEST + i
                    pv_m = blocks_load(R["q3"], pl.ds(_row_off(row), HEADS_LOCAL))
                    out = (pv_m + pv_swa[i * HEADS_LOCAL : (i + 1) * HEADS_LOCAL]) * inv[i]
                    rot = R["inv_rope"][row]  # [2, 128]
                    tail = out[:, HEAD_DIM - LANE :]
                    partner = jnp.take_along_axis(
                        tail, jnp.broadcast_to((jnp.arange(LANE) ^ 1)[None, :], tail.shape), axis=1,
                        mode="promise_in_bounds")  # fmt: skip
                    rotated = tail * rot[0:1, :] + partner * rot[1:2, :]
                    out = jnp.concatenate([out[:, : HEAD_DIM - LANE], rotated], axis=1)
                    valid = uniform & (row < sc("st", nt))
                    out = jnp.where(valid, _bf16r(out), 0.0)
                    blocks_store(R["q3"], pl.ds(_row_off(row), HEADS_LOCAL), out)
                return carry

            if att_vreg_opt:
                if nt == 1:
                    tile_vreg_opt(0, 0)
                else:
                    jax.lax.fori_loop(0, nt, tile_vreg_opt, 0)
                return

            def tile(k, carry):
                sink = small_col(lx, "sink", HEADS_LOCAL) * LOG2E  # [8, 1]
                bank = jax.lax.rem(k, 2)
                pos0, left, right, anchor, uniform = tile_scalars(k)
                wait_pages(bank)
                win = R["swin"][bank].reshape(SWA_KEYS, HEAD_DIM)
                key_col = anchor + jax.lax.broadcasted_iota(i32, (SWA_KEYS, 1), 0)
                win = jnp.where((key_col >= left) & (key_col < right), win, jnp.zeros_like(win))
                if swa_overlay:  # this step's kv rows of request k at window rows pos - anchor (one-hot: exact)
                    tok = jax.lax.broadcasted_iota(i32, (1, g), 1)
                    tpos = jnp.zeros((1, g), i32)
                    for r in range(t):
                        tpos = jnp.where(tok == r, sc("pos", r), tpos)
                    own = (tok // ROWS_PER_REQUEST == k) & (tok < t)
                    hit = own & (tpos == key_col)  # [256, g]: token t's kv row at window row pos_t - anchor
                    over = jnp.dot(hit.astype(bf16), R["kvr"][...], preferred_element_type=f32).astype(bf16)
                    win = jnp.where(jnp.any(hit, axis=1, keepdims=True), over, win)
                rows8 = ROWS_PER_REQUEST * HEADS_LOCAL
                qblk = blocks_load(R["q3"], pl.ds(pl.multiple_of(k * rows8, 8), rows8)).astype(bf16)
                s_swa = jax.lax.dot_general(qblk, win, (((1,), (1,)), ((), ())), preferred_element_type=f32)
                key_lane = anchor + jax.lax.broadcasted_iota(i32, (1, SWA_KEYS), 1)
                key512 = jax.lax.broadcasted_iota(i32, (1, MAX_SELECTED), 1)
                pv_main, inv, swa_p = [], [], []
                if rec_hoist and not l01:  # mk_att_pipe: every row's DMA started at the attention start; no wait between rows
                    for i in range(ROWS_PER_REQUEST):
                        row = k * ROWS_PER_REQUEST + i
                        cp_rec(row, jax.lax.rem(row, rec_bufs)).wait()
                for i in range(ROWS_PER_REQUEST):
                    if l01:  # ratio-0 (ops/csa2._attend_swa): the SWA window only, no records
                        pos_i = pos0 + i
                        lo = jnp.maximum(left, pos_i - (SWA_WINDOW - 1))
                        hi = jnp.minimum(right, pos_i + 1)
                        s_i = s_swa[i * HEADS_LOCAL : (i + 1) * HEADS_LOCAL]
                        s_i = jnp.where((key_lane >= lo) & (key_lane < hi), s_i * scale2, -jnp.inf)
                        mx = jnp.maximum(sink, jnp.max(s_i, axis=1, keepdims=True))
                        e = jnp.exp2(s_i - mx)
                        den = jnp.exp2(sink - mx) + jnp.sum(e, axis=1, keepdims=True)
                        inv.append(1.0 / den)
                        swa_p.append(_bf16r(e))
                        continue
                    row = k * ROWS_PER_REQUEST + i
                    buf = jax.lax.rem(row, rec_bufs)
                    dec_ref = R["dec2"] if att_pipe and i % 2 else R["dec"]  # mk_att_pipe: alternate decode buffers
                    if not rec_hoist:
                        cp_rec(row, buf).wait()
                    unpack_records(buf, dec_ref)

                    if not rec_hoist:  # (hoisted: row + rec_bufs < t never holds)

                        @pl.when(row + rec_bufs < t)
                        def _():
                            cp_rec(row + rec_bufs, buf).start()

                    pos_i = pos0 + i
                    lo = jnp.maximum(left, pos_i - (SWA_WINDOW - 1))
                    hi = jnp.minimum(right, pos_i + 1)
                    s_i = s_swa[i * HEADS_LOCAL : (i + 1) * HEADS_LOCAL]
                    s_i = jnp.where((key_lane >= lo) & (key_lane < hi), s_i * scale2, -jnp.inf)
                    q_i = blocks_load(R["q3"], pl.ds(pl.multiple_of(row * HEADS_LOCAL, 8), HEADS_LOCAL))
                    q_i = jnp.concatenate([q_i, jnp.zeros_like(q_i)], axis=0).astype(bf16)  # 16 rows, csa2's mxu_heads
                    dec = dec_ref[...]
                    s_m = jax.lax.dot_general(q_i, dec, (((1,), (1,)), ((), ())), preferred_element_type=f32)
                    s_m = s_m[:HEADS_LOCAL]
                    kv_scales = main_scales(row)
                    if have_counts:
                        count = sc("cnt", row)
                    else:
                        count = jnp.minimum((sc("pos", row) + 1) // kinds_ref[lx], MAX_SELECTED)
                    m_i = jnp.where(key512 < count, s_m * (kv_scales * scale2), -jnp.inf)
                    logits = jnp.concatenate([m_i, s_i], axis=1)
                    mx = jnp.maximum(sink, jnp.max(logits, axis=1, keepdims=True))
                    e = jnp.exp2(logits - mx)
                    den = jnp.exp2(sink - mx) + jnp.sum(e, axis=1, keepdims=True)
                    inv.append(1.0 / den)
                    p_m = _bf16r(e[:, :MAX_SELECTED] * kv_scales)
                    swa_p.append(_bf16r(e[:, MAX_SELECTED:]))
                    p_m = jnp.concatenate([p_m, jnp.zeros_like(p_m)], axis=0).astype(bf16)
                    pv_main.append(jnp.dot(p_m, dec, preferred_element_type=f32)[:HEADS_LOCAL])
                pv_swa = jnp.dot(jnp.concatenate(swa_p, axis=0).astype(bf16), win, preferred_element_type=f32)

                @pl.when(k + 2 < nt)
                def _():
                    issue(lx, lambda li: cp_pages(li, k + 2, bank))

                for i in range(ROWS_PER_REQUEST):
                    row = k * ROWS_PER_REQUEST + i
                    if l01:
                        out = pv_swa[i * HEADS_LOCAL : (i + 1) * HEADS_LOCAL] * inv[i]
                    else:
                        out = (pv_main[i] + pv_swa[i * HEADS_LOCAL : (i + 1) * HEADS_LOCAL]) * inv[i]
                    rot = R["inv_rope"][row]  # [2, 128]
                    tail = out[:, HEAD_DIM - LANE :]
                    partner = jnp.take_along_axis(
                        tail, jnp.broadcast_to((jnp.arange(LANE) ^ 1)[None, :], tail.shape), axis=1,
                        mode="promise_in_bounds")  # fmt: skip
                    rotated = tail * rot[0:1, :] + partner * rot[1:2, :]
                    out = jnp.concatenate([out[:, : HEAD_DIM - LANE], rotated], axis=1)
                    valid = uniform & (row < sc("st", nt))
                    out = jnp.where(valid, _bf16r(out), 0.0)
                    blocks_store(R["q3"], pl.ds(pl.multiple_of(row * HEADS_LOCAL, 8), HEADS_LOCAL), out)  # in place: tile k's q is read
                return carry

            jax.lax.fori_loop(0, nt, tile, 0)

        if ar1_topo:  # AR #1 topology-ordered copies (kernel scope so post-loop exit waits the last layer's sends)
            def ar1_rs_send(d):
                dst = xpeer(d)
                kr = jax.lax.rem(dst - me + WORLD, WORLD)
                return pltpu.make_async_remote_copy(R["send_t"].at[d], R["rs_pad"].at[kr], R["rs_send"].at[d],
                                                    R["rs_recv"].at[kr], device_id=(dst,), device_id_type=mesh_id)  # fmt: skip

            def ar1_rs_recv(k):
                return pltpu.make_async_remote_copy(R["send_t"].at[0], R["rs_pad"].at[k], R["rs_send"].at[0],
                                                    R["rs_recv"].at[k], device_id=(mate,), device_id_type=mesh_id)  # fmt: skip

            def ar1_ag_send(d):
                if flat_u32:
                    return pltpu.make_async_remote_copy(R["xg"].at[me], R["xg"].at[me], R["ag_send"].at[d],
                                                        R["ag_recv"].at[me], device_id=(xpeer(d),),
                                                        device_id_type=mesh_id)  # fmt: skip
                cs = dyn_cols(me)
                return pltpu.make_async_remote_copy(R["xg"].at[:, cs], R["xg"].at[:, cs], R["ag_send"].at[d],
                                                    R["ag_recv"].at[me], device_id=(xpeer(d),), device_id_type=mesh_id)  # fmt: skip

            def ar1_ag_recv(owner):
                if flat_u32:
                    return pltpu.make_async_remote_copy(R["xg"].at[owner], R["xg"].at[owner], R["ag_send"].at[0],
                                                        R["ag_recv"].at[owner], device_id=(mate,),
                                                        device_id_type=mesh_id)  # fmt: skip
                cs = dyn_cols(owner)
                return pltpu.make_async_remote_copy(R["xg"].at[:, cs], R["xg"].at[:, cs], R["ag_send"].at[0],
                                                    R["ag_recv"].at[owner], device_id=(mate,), device_id_type=mesh_id)  # fmt: skip

            def ar1_wait_sends():
                for d in AR1_TOPO_SEND:
                    ar1_rs_send(d).wait_send()
                    ar1_ag_send(d).wait_send()

        def oproj(lx, first_layer, skip_k9=False):
            """Rung 1a: wo_a -> wo_b streamed by owner chunk (reduce-scatter as each partial is ready) -> all-gather
            folded into the K-10 seam (+ gates, value norm) -> val = the MoE input x."""
            send_t, rs_pad, xg, part_g = R["send_t"], R["rs_pad"], R["xg"], R["part_g"]

            amax = None
            for h in range(HEADS_LOCAL):
                m_h = jnp.max(jnp.abs(heads_load(R["q3"], h)), axis=1, keepdims=True)
                amax = m_h if amax is None else jnp.maximum(amax, m_h)
            xs = jnp.maximum(amax / FP8_MAX, 1e-12)
            acc = None
            for h in range(HEADS_LOCAL):
                cp_woa(0, h).wait()
                w = pltpu.bitcast(w1r[0, pl.ds((h % 5) * LANE, LANE), pl.ds((h // 5) * O_RANK, O_RANK)], fp8)
                oq = (heads_load(R["q3"], h) / xs).astype(fp8).astype(bf16)
                part = jnp.dot(oq, w, preferred_element_type=f32)
                acc = part if acc is None else acc + part
            oa = (acc * xs * small(lx, "wo_a_s")[...]).astype(bf16).astype(f32)
            oaq, xs2 = fp8_rows(oa)

            def rs_copy(k):
                return pltpu.make_async_remote_copy(send_t.at[k], rs_pad.at[k], R["rs_send"].at[k],
                                                    R["rs_recv"].at[k], device_id=(peer(k),), device_id_type=mesh_id)  # fmt: skip

            if ar1_topo:  # previous layer's RS + AG sends complete before send_t / xg are next written
                _when(_not(first_layer), ar1_wait_sends)
            wob_off, _ = SMALL_LAYOUT["wo_b_s"]
            wob_slot = 1
            if ar_prefetch == 2:
                wob_slot = (1 if first_layer else WOB_AR_SLOT) if isinstance(first_layer, bool) else jnp.where(
                    first_layer, 1, WOB_AR_SLOT).astype(i32)  # fmt: skip
            ht = t // 2
            n_blk = CHUNK // LANE
            for j, k in enumerate(wob_order):
                cp_wob(0, j).wait()
                w = pltpu.bitcast(w1r[wob_slot, pl.ds((j % 2) * 256, 256), pl.ds((j // 2) * CHUNK, CHUNK)], fp8)
                p = jnp.dot(oaq, w, preferred_element_type=f32)
                ws = slab_row(lx, pl.ds(pl.multiple_of(wob_off + wob_owner(k) * CHUNK, LANE), CHUNK))
                if flat_u32:
                    # Bitcast full g-row (16/32 bf16 <-> 8/16 u32) tile-aligned partial, then pack 1-row [1, 128] u32
                    # into contiguous [5t // 2, 128] u32 (row-major: u32-row r, lane-block b at r * 5 + b).
                    part_g[...] = pltpu.bitcast((p * xs2 * ws).astype(bf16), u32)
                    dst = rs_pad.at[0] if k == 0 else send_t.at[k]
                    for r in range(ht):
                        row_u = part_g[pl.ds(r, 1), :]
                        for b in range(n_blk):
                            dst[pl.ds(r * n_blk + b, 1), :] = row_u[:, b * LANE : (b + 1) * LANE]
                    if k != 0:
                        if j == 0:
                            if not barrier_in_k9:  # mk_k9_derep took the entry barrier at layer 0's qy gather
                                _when(first_layer, lambda: pl.semaphore_wait(barrier, WORLD - 1))
                        (ar1_rs_send(k) if ar1_topo else rs_copy(k)).start()
                else:
                    part_g[...] = (p * xs2 * ws).astype(bf16)
                    if k == 0:
                        rs_pad[0] = part_g[pl.ds(0, t), :]
                    else:
                        send_t[k] = part_g[pl.ds(0, t), :]
                        if j == 0:
                            if not barrier_in_k9:  # mk_k9_derep took the entry barrier at layer 0's qy gather
                                _when(first_layer, lambda: pl.semaphore_wait(barrier, WORLD - 1))
                        (ar1_rs_send(k) if ar1_topo else rs_copy(k)).start()
            if gl_k9:  # mk_gates_late: this layer's K-9 gates, under the RS round (none when no K-9 ran)
                _when(_not(skip_k9),
                      lambda: write_gates(R["k9p_s"][...], R["k9sq_s"][...], lx, "attn_scale", "attn_base"))  # fmt: skip
            # under the reduce-scatter round: K-10's rmix from this layer's residual and K-9's gates
            if defer_stage_in:
                _when(first_layer, finish_stage_in)
            post_c, _, pre_c = gate_cols()
            compute_rmix()
            if l01 and eg_at == 1 and lx == 0:  # layer 1's Engram GEMV under layer 0's reduce-scatter round
                eg_gemv()
            if exit_eg:
                if n_layers >= 2 and lx == n_layers - 2:  # decode exit Engram rows under penultimate layer's RS round
                    eg_decode()
                if lx == n_layers - 1:  # exit Engram wkv GEMV under last layer's RS round
                    if n_layers == 1:
                        eg_decode()
                    eg_gemv()
            for k in range(1, WORLD):
                (ar1_rs_recv(k) if ar1_topo else rs_copy(k)).wait_recv()
            if flat_u32:
                # Elementwise f32 sum of packed bf16 pairs in fixed k=0..7 order (invariant to sublane pair endianness).
                def _unpack_bf16_pair(u):
                    lo = jax.lax.bitcast_convert_type(jnp.left_shift(u, jnp.uint32(16)), f32)
                    hi = jax.lax.bitcast_convert_type(jnp.bitwise_and(u, jnp.uint32(0xFFFF0000)), f32)
                    return lo, hi

                tot_lo, tot_hi = _unpack_bf16_pair(rs_pad[0])
                for k in range(1, WORLD):
                    lo_k, hi_k = _unpack_bf16_pair(rs_pad[k])
                    tot_lo = tot_lo + lo_k
                    tot_hi = tot_hi + hi_k
                lo_u = jax.lax.shift_right_logical(jax.lax.bitcast_convert_type(_bf16r(tot_lo), u32), jnp.uint32(16))
                hi_u = jax.lax.bitcast_convert_type(_bf16r(tot_hi), u32)
                xg[me] = jnp.bitwise_or(hi_u, lo_u)

                def ag_copy(owner, k):
                    return pltpu.make_async_remote_copy(
                        xg.at[owner], xg.at[owner], R["ag_send"].at[k], R["ag_recv"].at[k],
                        device_id=(jax.lax.rem(owner + k, WORLD),), device_id_type=mesh_id,
                    )
            else:
                total = rs_pad[0].astype(f32)
                for k in range(1, WORLD):
                    total = total + rs_pad[k].astype(f32)
                xg[:, dyn_cols(me)] = total.astype(bf16)

                def ag_copy(owner, k):
                    cs = dyn_cols(owner)
                    return pltpu.make_async_remote_copy(xg.at[:, cs], xg.at[:, cs], R["ag_send"].at[k], R["ag_recv"].at[k],
                                                        device_id=(jax.lax.rem(owner + k, WORLD),), device_id_type=mesh_id)  # fmt: skip

            if ar1_topo:
                for d in AR1_TOPO_SEND:
                    ar1_ag_send(d).start()
            else:
                for k in range(1, WORLD):
                    ag_copy(me, k).start()
            wait([cp_mix(0, "ffn_mix", k) for k in range(MIX_CHUNKS)])
            xpad = R["xpad"]
            if flat_u32:
                for r in range(ht, g // 2):
                    xpad[pl.ds(r, 1), :] = jnp.zeros((1, CHUNK), u32)
            elif g > t:
                xpad[pl.ds(t, g - t), :] = jnp.zeros((g - t, CHUNK), bf16)
            for k in (AR1_TOPO_WAIT if ar1_topo else range(WORLD)):
                c = xpeer(k) if ar1_topo else jax.lax.rem(me - k + WORLD, WORLD)
                if k:
                    (ar1_ag_recv(c) if ar1_topo else ag_copy(c, k)).wait_recv()
                cs = dyn_cols(c)
                if flat_u32:
                    for r in range(ht):
                        xpad[pl.ds(r, 1), :] = jnp.concatenate(
                            [xg[c, pl.ds(r * n_blk + b, 1), :] for b in range(n_blk)], axis=1
                        )
                    x = pltpu.bitcast(xpad[...], bf16).astype(f32)
                else:
                    xpad[pl.ds(0, t), :] = xg[:, cs]
                    x = xpad[...].astype(f32)
                terms, rsq, proj = [], None, None
                for j in range(MULT):
                    y = (post_c[j] * x + rmix[j, :, cs]).astype(bf16)
                    res[:, pl.ds(pl.multiple_of(j * HIDDEN + c * CHUNK, LANE), CHUNK)] = y
                    yf = y.astype(f32)
                    for lane in range(CHUNK // LANE):
                        q = yf[:, lane * LANE : (lane + 1) * LANE]
                        rsq = q * q if rsq is None else rsq + q * q
                    terms.append(pre_c[j] * yf)
                    # mix rows j * 5120 + c * 640: chunk 4j + c // 2 (1280 bf16 rows), u32 rows (c % 2) * 320
                    w = pltpu.bitcast(R["mixb"][pl.ds(pl.multiple_of(jax.lax.rem(c, 2) * 320, 8), 320),
                                          pl.ds(pl.multiple_of((4 * j + c // 2) * LANE, LANE), LANE)], bf16)  # fmt: skip
                    pj = jnp.dot(y, w, preferred_element_type=f32)
                    proj = pj if proj is None else proj + pj
                v = functools.reduce(jnp.add, terms).astype(bf16)
                val[:, cs] = v
                vf = v.astype(f32)
                vsq = None
                for lane in range(CHUNK // LANE):
                    q = vf[:, lane * LANE : (lane + 1) * LANE]
                    vsq = q * q if vsq is None else vsq + q * q
                R["rsq_s"][c] = rsq
                R["vsq_s"][c] = vsq
                R["proj_s"][c] = proj
            if gl_k10:  # mk_gates_late bit 2: only the value norm's sum here, moe() gates rsq / proj
                vsq = None
                for c in range(WORLD):
                    vsq = R["vsq_s"][c] if vsq is None else vsq + R["vsq_s"][c]
            else:
                rsq = vsq = proj = None
                for c in range(WORLD):  # chunk order on every rank: replicated outputs bit-identical
                    rsq = R["rsq_s"][c] if rsq is None else rsq + R["rsq_s"][c]
                    vsq = R["vsq_s"][c] if vsq is None else vsq + R["vsq_s"][c]
                    proj = R["proj_s"][c] if proj is None else proj + R["proj_s"][c]
                write_gates(proj, jnp.sum(rsq, axis=1, keepdims=True), lx, "ffn_scale", "ffn_base")
            value_norm(jnp.sum(vsq, axis=1, keepdims=True), lx, "ffn_norm")
            if not ar1_topo:
                for k in range(1, WORLD):
                    rs_copy(k).wait_send()
                    ag_copy(me, k).wait_send()

        if combine1:  # the 1-level combine's copies (kernel scope: the last layer's sends are waited at exit)
            c1_st, c1_rx, c1_ss, c1_rs, c1_sg, c1_rg = (R[k] for k in ("c1_st", "c1_rx", "c1_ss", "c1_rs", "c1_sg", "c1_rg"))

            def c1_live(o):
                return o * rc < t

            def c1_send(j):  # this rank's partial of block own[j] -> slot me of the owner
                return pltpu.make_async_remote_copy(c1_st.at[j], c1_rx.at[me], c1_ss.at[j], c1_rs.at[me],
                                                    device_id=(R["own"][j],), device_id_type=mesh_id)  # fmt: skip

            def c1_recv(s):  # rank s's partial of this rank's block (receive side)
                return pltpu.make_async_remote_copy(c1_st.at[0], c1_rx.at[s], c1_ss.at[0], c1_rs.at[s],
                                                    device_id=(mate,), device_id_type=mesh_id)  # fmt: skip

            def c1_gather(k):  # this rank's summed y block -> peer me + k
                return pltpu.make_async_remote_copy(R["agb"].at[me], R["agb"].at[me], c1_sg.at[k], c1_rg.at[me],
                                                    device_id=(peer(k),), device_id_type=mesh_id)  # fmt: skip

            def c1_gathered(o):  # owner o's y block (receive side)
                return pltpu.make_async_remote_copy(R["agb"].at[o], R["agb"].at[o], c1_sg.at[0], c1_rg.at[o],
                                                    device_id=(mate,), device_id_type=mesh_id)  # fmt: skip

            def c1_wait_sends():
                """One layer's combine sends: its partials (c1_st) and, as an owner, its y block (agb[me])."""
                for j in range(WORLD - 1):
                    pl.when(c1_live(R["own"][j]))(lambda j=j: c1_send(j).wait_send())

                @pl.when(c1_live(me))
                def _():
                    for k in range(1, WORLD):
                        c1_gather(k).wait_send()

        def moe(lx, next_layer):
            """Rung 1b without its seam: router, shared expert, expert loop with owner-block sends, tail flush,
            pair-route all-gather -> ynat. Frees ring slots to layer next_layer's first weights as the loop ends.
            mk_combine1: 1-level owner sends and a direct all-gather instead (c1_combine)."""
            has_next = next_layer < n_layers
            has_exit = (next_layer == n_layers) if exit_pre else False  # the exit layer's K-9 follows
            xs = R["xs"]
            xs[...] = val[pl.ds(0, tp), :]
            def shared_expert():
                # ---- shared expert (before slab SHARED_SLOT: its w2 sits in ring slot 2, w13 in slot 2 + shw13)
                wait([cp for h in range(2) for cp in cp_shw13(0, h)] + [cp_shw2(0)])
                xf = xs[...].astype(f32)
                xq, xsc = fp8_rows(xf)
                gu = None
                for h in range(2):
                    if no_shw13t:
                        w = pltpu.bitcast(w1r[2, :, pl.ds(h * 640, SH13_FORMS[1])], fp8)[:, : 2 * SHARED_LOCAL]
                    else:
                        w13t = R["shw13t"][h, :, pl.ds(0, 2 * SHARED_LOCAL - SH13_MAIN)]  # zero columns 576-639 dropped
                        w = jnp.concatenate([w1r[2, :, pl.ds(h * 640, SH13_MAIN)], w13t], axis=1)  # [640, 576]
                        w = pltpu.bitcast(w, fp8)
                    part = jnp.dot(xq[:, h * 2560 : (h + 1) * 2560], w, preferred_element_type=f32)
                    gu = part if gu is None else gu + part
                gu = _bf16r(gu * xsc * small(lx, "sh_s13")[...])
                gate = jnp.minimum(jax.nn.silu(gu[:, :SHARED_LOCAL]), SWIGLU_LIMIT)
                up = jnp.clip(gu[:, SHARED_LOCAL:], -SWIGLU_LIMIT, SWIGLU_LIMIT)
                hq, hsc = fp8_rows(_bf16r(gate * up))
                w2 = pltpu.bitcast(w2r[2, pl.ds(0, SHARED_LOCAL // 4), :], fp8)
                R["sh_o"][...] = _bf16r(jnp.dot(hq, w2, preferred_element_type=f32) * hsc * small(lx, "sh_s2")[...])

            if not shared_late:
                shared_expert()
            # ---- router (weight chunks in the B-parts of slots 0 / 1)
            if router_dots:  # every chunk landed under the attention: wait them all, then the dots back to back
                for c in range(n_gate):
                    cp_gate(0, c).wait()
            if gate_t:  # serving's [384, 5120]: one x . W^T per 128 experts, lane-aligned pieces
                pieces = []
                for c in range(GATE_T_PIECES):
                    if not router_dots:
                        cp_gate(0, c).wait()
                    wk = pltpu.bitcast(w2r[c // 2, pl.ds((c % 2) * 64, 64), :], bf16)  # [128, 5120]
                    pieces.append(jax.lax.dot_general(xs[...], wk, (((1,), (1,)), ((), ())), preferred_element_type=f32))
                logits = jnp.concatenate(pieces, axis=1)
            else:
                logits = None
                for c in range(GATE_CHUNKS):
                    if not router_dots:
                        cp_gate(0, c).wait()
                    wk = pltpu.bitcast(w2r[c // GATE_PER_B, pl.ds(0, LANE), pl.ds((c % GATE_PER_B) * EXPERTS, EXPERTS)],
                                       bf16)  # fmt: skip
                    part = jnp.dot(xs[:, pl.ds(c * 2 * LANE, 2 * LANE)], wk, preferred_element_type=f32)
                    logits = part if logits is None else logits + part
            scores = jnp.sqrt(jnp.maximum(logits, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(logits))))
            R["sc_v"][...] = scores
            R["ch_v"][...] = scores + small(lx, "gate_bias")[...]
            R["ch_v"][pl.ds(0, t), :] = R["ch_v"][pl.ds(0, t), :] + R["rbias"][...]
            _topk_kernel(R["sc_v"], R["ch_v"], R["wk_v"], R["ik_v"], k=TOPK, renormalize=False, eps=0.0, scale=1.0,
                         prescored=True, with_choice=True)  # fmt: skip
            wsel = R["wk_v"][...]
            wsel = wsel / (jnp.sum(wsel, axis=-1, keepdims=True) + RENORM_EPS) * ROUTED_SCALE
            local = R["ik_v"][...] - chip * N_LOCAL
            rowi = jax.lax.broadcasted_iota(i32, (tp, TOPK), 0)
            ok = (local >= 0) & (local < N_LOCAL) & (rowi < jnp.minimum(sc("live", 0), t))  # padding rows route nothing
            if reps:  # each pick's slot on this EP rank, replica slots N_LOCAL.. included
                live_k = rowi < jnp.minimum(sc("live", 0), t)
                planned = replica_plan(R["ik_v"][...], live_k, chip, rep_r,
                                       lambda h, k: R[REP_FLEX][(lx * CHIPS + h) * rep_r + k])  # fmt: skip
                if rep_probe:  # a runtime select that never takes the plan (live >= 0): the primary slots, as 0
                    local = jnp.where((local >= 0) & (local < N_LOCAL), local, -1)
                    take = jnp.where(sc("live", 0) < 0, 1, 0)
                    local = local + take * (planned - local)
                else:
                    local = planned
                ok = (local >= 0) & (local < N_LOCAL + rep_r) & live_k
            own, blk_end = R["own"], R["blk_end"]
            if not dedup_vec:
                R["ids_v"][...] = jnp.full((tp, LANE), -1, i32)
                R["ids_v"][:, pl.ds(0, TOPK)] = jnp.where(ok, local, -1)
                R["wts_v"][...] = jnp.zeros((tp, LANE), f32)
                R["wts_v"][:, pl.ds(0, TOPK)] = jnp.where(ok, wsel, 0.0)
                c_ids = pltpu.make_async_copy(R["ids_v"], R["ids_s"], R["lsem"].at[0])
                c_wts = pltpu.make_async_copy(R["wts_v"], R["wts_s"], R["lsem"].at[1])
                c_ids.start()
                c_wts.start()
                for j in range(WORLD):
                    own[j] = _owner(me, j)
                c_ids.wait()
                c_wts.wait()
            else:  # ---- mk_dedup_vec: the scan's result as vectors, local experts on lanes
                own_v = [_owner(me, j) for j in range(WORLD)]
                wv, meta = dedup_vectors(local, ok, wsel, own_v, rc, compact=bool(hide_cmeta))
                R["dv_w"][...] = wv
                R["dv_meta"][...] = meta
                c_meta = pltpu.make_async_copy(R["dv_meta"], R["dv_meta_s"], R["lsem"].at[0])
                c_meta.start()
                for j in range(WORLD):
                    own[j] = own_v[j]
                if hide_cmeta:  # mk_hide_cmeta: hide VMEM->SMEM c_meta under acc=0 + rowquant_fp8(xs)
                    R["acc"][...] = jnp.zeros((tp, HIDDEN), f32)
                    act_q, act_scale = rowquant_fp8(xs[...])
                c_meta.wait()
            # ---- dedup in owner-block order; the first `depth` slabs start on pick
            w1u, w2u, s1h, s2h = u32v(R["w1"]), u32v(R["w2"]), R["s1"], R["s2"]
            rsem = R["rsem"]
            if not dedup_vec:
                ids_s, wts_s, seen, lid, wmat, cnt = (R[k] for k in ("ids_s", "wts_s", "seen", "lid", "wmat", "cnt"))
            ebase = lx * expert_stride
            ring_half, w2_rows, s1_rows, s2_rows = (rd[k] for k in ("ring_half", "w2_rows", "s1_rows", "s2_rows"))
            lid_of = (lambda j: R["dv_meta_s"][0, j]) if dedup_vec else (lambda j: lid[j])

            def copies(j, slot, src="pri", part=None):
                """Slab j's DMAs into ring slot `slot`. mk_replicas: with mk_att_stack_96r, replica rows sit at slots
                96..96+R-1 in the merged (96 + R) stack so lid_of(j) + ebase indexes one table branchlessly; otherwise
                src "rep" reads replica slot j (lid >= N_LOCAL) from the replica tables and "pri" clamps. mk_slab_split:
                part 0 builds only w1 gate/up + s1 gate/up, part 1 only w2 + s2, None all 6 copies."""
                if not reps or stack_96r:
                    e, tw1, tw2, ts1, ts2 = lid_of(j) + ebase, w1u, w2u, s1h, s2h
                elif src == "rep":  # the call's replica tables, layer lx's R slots at rows lx * R ..
                    e = lid_of(j) - N_LOCAL + lx * rep_r
                    tw1, tw2, ts1, ts2 = u32v(R["rw1"]), u32v(R["rw2"]), R["rs1"], R["rs2"]
                else:
                    e, tw1, tw2, ts1, ts2 = jnp.minimum(lid_of(j), N_LOCAL - 1) + ebase, w1u, w2u, s1h, s2h
                if part == 0:
                    return (
                        pltpu.make_async_copy(tw1.at[e, :, pl.ds(0, INTER_HALF)], w1r.at[slot, :, pl.ds(0, INTER_HALF)],
                                              rsem.at[slot, 0]),
                        pltpu.make_async_copy(tw1.at[e, :, pl.ds(INTER_PAD, INTER_HALF)],
                                              w1r.at[slot, :, pl.ds(ring_half, INTER_HALF)], rsem.at[slot, 0]),
                        pltpu.make_async_copy(ts1.at[pl.ds(e * s1_rows, s1_rows), pl.ds(0, INTER_HALF)],
                                              s1r.at[slot, :, pl.ds(0, INTER_HALF)], rsem.at[slot, 2]),
                        pltpu.make_async_copy(ts1.at[pl.ds(e * s1_rows, s1_rows), pl.ds(INTER_PAD, INTER_HALF)],
                                              s1r.at[slot, :, pl.ds(ring_half, INTER_HALF)], rsem.at[slot, 2]),
                    )  # fmt: skip
                if part == 1:
                    return (
                        pltpu.make_async_copy(tw2.at[e, pl.ds(0, w2_rows), :], w2r.at[slot], rsem.at[slot, 1]),
                        pltpu.make_async_copy(ts2.at[pl.ds(e * s2_rows, s2_rows), :], s2r.at[slot], rsem.at[slot, 3]),
                    )  # fmt: skip
                return (
                    pltpu.make_async_copy(tw1.at[e, :, pl.ds(0, INTER_HALF)], w1r.at[slot, :, pl.ds(0, INTER_HALF)],
                                          rsem.at[slot, 0]),
                    pltpu.make_async_copy(tw1.at[e, :, pl.ds(INTER_PAD, INTER_HALF)],
                                          w1r.at[slot, :, pl.ds(ring_half, INTER_HALF)], rsem.at[slot, 0]),
                    pltpu.make_async_copy(tw2.at[e, pl.ds(0, w2_rows), :], w2r.at[slot], rsem.at[slot, 1]),
                    pltpu.make_async_copy(ts1.at[pl.ds(e * s1_rows, s1_rows), pl.ds(0, INTER_HALF)],
                                          s1r.at[slot, :, pl.ds(0, INTER_HALF)], rsem.at[slot, 2]),
                    pltpu.make_async_copy(ts1.at[pl.ds(e * s1_rows, s1_rows), pl.ds(INTER_PAD, INTER_HALF)],
                                          s1r.at[slot, :, pl.ds(ring_half, INTER_HALF)], rsem.at[slot, 2]),
                    pltpu.make_async_copy(ts2.at[pl.ds(e * s2_rows, s2_rows), :], s2r.at[slot], rsem.at[slot, 3]),
                )  # fmt: skip

            def start_copies(j, slot, part=None):
                if not reps or stack_96r:
                    for c3 in copies(j, slot, part=part):
                        c3.start()
                    return
                is_rep = lid_of(j) >= N_LOCAL  # a replica slot's slab comes from the replica tables

                def go(src):
                    for c3 in copies(j, slot, src, part=part):
                        c3.start()

                pl.when(jnp.logical_not(is_rep))(lambda: go("pri"))
                pl.when(is_rep)(lambda: go("rep"))

            def issue_slab(s, part=None):
                pl.when(s < n_u)(lambda: start_copies(s, s, part))

            def issue_slabs(lo, hi):
                for part in (0, 1) if slab_split else (None,):
                    for s in range(lo, hi):
                        issue_slab(s, part)

            if not dedup_vec:

                def clear_seen(e, cc):
                    seen[e] = jnp.int32(-1)
                    return cc

                jax.lax.fori_loop(0, N_LOCAL, clear_seen, 0)
                cnt[0] = jnp.int32(0)

                def pick(p, cc):
                    r, kk = p // TOPK, p % TOPK
                    e = ids_s[r, kk]

                    @pl.when((e >= 0) & (e < N_LOCAL))
                    def _():
                        @pl.when(seen[e] < 0)
                        def _():
                            n = cnt[0]
                            seen[e] = n
                            lid[n] = e
                            cnt[0] = n + 1

                            def clear_row(r2, c2):
                                wmat[n * tp + r2] = jnp.float32(0)
                                return c2

                            jax.lax.fori_loop(0, tp, clear_row, 0)

                            @pl.when(n < early_slabs)
                            def _():
                                for c3 in copies(n, n):
                                    c3.start()

                        jj = seen[e]
                        wmat[jj * tp + r] = wmat[jj * tp + r] + wts_s[r, kk]

                    return cc

                def scan_block(j, cc):
                    r0 = own[j] * rc
                    nrow = jnp.clip(t - r0, 0, rc)
                    jax.lax.fori_loop(r0 * TOPK, (r0 + nrow) * TOPK, pick, 0)
                    blk_end[j] = cnt[0]
                    return cc

                jax.lax.fori_loop(0, WORLD, scan_block, 0)
                n_u = cnt[0]
            else:  # every expert is known: the first slabs start now, then the block ends go to blk_end
                n_u = R["dv_meta_s"][1, WORLD - 1] if hide_cmeta else R["dv_meta_s"][2, 0]
                issue_slabs(0, early_slabs)
                for j in range(WORLD):
                    blk_end[j] = R["dv_meta_s"][1, j]
            if shared_late:  # under the first slabs' DMAs; then the slabs whose ring slots held its weights
                shared_expert()
                issue_slabs(early_slabs, depth)
            if prefetch_mode == 1:
                for s in range(slots):  # slots no expert of this layer uses: the next layer's weights now
                    _when(has_next, lambda s=s: pl.when(n_u <= s)(lambda: issue_slot(next_layer, s)))
            if not hide_cmeta:
                R["acc"][...] = jnp.zeros((tp, HIDDEN), f32)
            if gl_k10:  # mk_gates_late: K-10's gates (oproj's chunk-order sums), every layer (the exit reads gl too)
                rsq = proj = None
                for c in range(WORLD):  # chunk order on every rank: replicated outputs bit-identical
                    rsq = R["rsq_s"][c] if rsq is None else rsq + R["rsq_s"][c]
                    proj = R["proj_s"][c] if proj is None else proj + R["proj_s"][c]
                write_gates(proj, jnp.sum(rsq, axis=1, keepdims=True), lx, "ffn_scale", "ffn_base")
            # the next layer's K-9 rmix (needs only the residual and K-10's gates) under the first slab DMAs
            _when(_or(has_next, has_exit), compute_rmix)
            # ---- block closes (y-block sends)
            acc, sh_o = R["acc"], R["sh_o"]
            if not combine1:
                stA, rxA, stB, rxB = (R[k] for k in ("stA", "rxA", "stB", "rxB"))
                sA, rA, sB, rB = R["sA"], R["rA"], R["sB"], R["rB"]

            def live(o):
                return o * rc < t

            def pack(o, dst):
                if dst.dtype == bf16:
                    rows_b = []
                    for r in range(rc):
                        rr = o * rc + r
                        p = (_bf16r(acc[pl.ds(rr, 1), :]) + sh_o[pl.ds(rr, 1), :]).astype(bf16)
                        for c in range(CH):
                            rows_b.append(p[:, c * LANE : (c + 1) * LANE])
                    dst[...] = jnp.concatenate(rows_b, axis=0)
                    return
                for r in range(rc):
                    rr = o * rc + r
                    p = _bf16r(_bf16r(acc[pl.ds(rr, 1), :]) + sh_o[pl.ds(rr, 1), :])
                    for c in range(CH):
                        dst[pl.ds(r * CH + c, 1), :] = p[:, c * LANE : (c + 1) * LANE]

            def send_a(j):
                return pltpu.make_async_remote_copy(stA.at[j], rxA.at[own[j] // 2], sA.at[j], rA.at[own[j] // 2],
                                                    device_id=(mate,), device_id_type=mesh_id)  # fmt: skip

            def recv_a(slot):
                return pltpu.make_async_remote_copy(stA.at[0], rxA.at[slot], sA.at[0], rA.at[slot],
                                                    device_id=(mate,), device_id_type=mesh_id)  # fmt: skip

            def send_b(j):
                return pltpu.make_async_remote_copy(stB.at[j - 4], rxB.at[chip], sB.at[j - 4], rB.at[chip],
                                                    device_id=(own[j],), device_id_type=mesh_id)  # fmt: skip

            def close(nb):
                o = own[nb]

                @pl.when((nb < 4) & live(o))
                def _():
                    pack(o, stA.at[nb])
                    send_a(nb).start()

                @pl.when((nb >= 4) & live(o))
                def _():
                    slot = o // 2
                    recv_a(slot).wait_recv()
                    jj = nb - 4
                    pack(o, stB.at[jj])
                    stB[jj] = stB[jj] + rxA[slot]
                    send_b(nb).start()

                return nb + 1

            if combine1:

                def close(nb):  # this rank's partial of block nb straight to its owner
                    o = own[nb]

                    @pl.when(live(o))
                    def _():
                        pack(o, c1_st.at[nb])
                        c1_send(nb).start()

                    return nb + 1

                def c1_combine():
                    """Owner sum of the 8 partials, then this rank's y block straight to the 7 peers -> ynat. Each
                    chip's pair is added first and the chips in a fixed order, as the 2-level route sums (cown or a
                    hop-B pair sum per chip): identical rounding, and identical on every owner."""
                    agb, yst = R["agb"], R["yst"]

                    @pl.when(live(me))
                    def _():
                        pack(me, c1_rx.at[me])
                        total = jnp.zeros((blk, LANE), f32)
                        for ch in range(CHIPS):
                            for s in (2 * ch, 2 * ch + 1):
                                pl.when(s != me)(lambda s=s: c1_recv(s).wait_recv())
                            if c1_bf16:
                                total = total + (c1_rx[2 * ch].astype(f32) + c1_rx[2 * ch + 1].astype(f32))
                            else:
                                total = total + (c1_rx[2 * ch] + c1_rx[2 * ch + 1])
                        agb[me] = total.astype(bf16)
                        for k in range(1, WORLD):
                            c1_gather(k).start()

                    # ---- unpack each owner's y block as it arrives (rows >= t stay zero)
                    for o in range(WORLD):
                        if live(o):
                            pl.when(o != me)(lambda o=o: c1_gathered(o).wait_recv())
                            yst[pl.ds(o * blk, blk), :] = agb[o].astype(f32)
                    if strided:
                        for c in range(CH):
                            ynat[pl.ds(0, t), pl.ds(c * LANE, LANE)] = yst[pl.ds(c, t, stride=CH), :]
                    else:
                        for r in range(t):
                            for c in range(CH):
                                ynat[pl.ds(r, 1), pl.ds(c * LANE, LANE)] = yst[pl.ds(r * CH + c, 1), :]

                # the previous layer's combine sends complete here, where their buffers are next written (c1_st by the
                # closes from now on, agb[me] by the owner sum); a call's first layer has none
                _when(lx > 0, c1_wait_sends)
            nb0 = jax.lax.while_loop(lambda nb: (nb < WORLD - 1) & (blk_end[nb] <= 0), close, jnp.int32(0))
            # ---- the expert loop (production body)
            if not hide_cmeta:
                act_q, act_scale = rowquant_fp8(xs[...])
            row_id = jax.lax.broadcasted_iota(i32, (tp, 1), 0)
            nb1, nb2 = rd["nb1"], rd["nb2"]

            def body(i, nb):
                slot = jax.lax.rem(i, slots)
                for cp in copies(i, slot, part=0 if slab_split else None):
                    cp.wait()

                def wait_w2():
                    for cp in copies(i, slot, part=1):
                        cp.wait()

                def w1_block(b, n0, n1):
                    return pltpu.bitcast(w1r[slot, pl.ds(b * (QB // PACK4), QB // PACK4), pl.ds(n0, n1 - n0)],
                                         FP4).astype(FP8)  # fmt: skip

                def w2_block(b, n0, n1, *, block_rows=None):
                    active = QB if block_rows is None else block_rows
                    return pltpu.bitcast(w2r[slot, pl.ds(b * (QB // PACK4), active // PACK4), pl.ds(n0, n1 - n0)],
                                         FP4).astype(FP8)  # fmt: skip

                s1_blocks = s1r[slot, pl.ds(0, nb1), :]
                s2_blocks = _SlotRows(s2r, slot, nb2) if slab_split else s2r[slot, pl.ds(0, nb2), :]
                acc2, mid_scale = expert_ffn_blockscale(
                    act_q, act_scale, w1_block, w2_block, s1_blocks, s2_blocks,
                    qb=QB, act_fn=ACT_FN, logical_intermediate_size=INTER_HALF,
                    before_w2=wait_w2 if slab_split else None,
                )  # fmt: skip

                @pl.when(i + depth < n_u)
                def _():
                    for part in (0, 1) if slab_split else (None,):
                        start_copies(i + depth, jax.lax.rem(i + depth, slots), part)

                if prefetch_mode == 1:  # no later expert lands in this slot: the next layer's first weights may
                    _when(has_next, lambda: pl.when(i + slots >= n_u)(lambda: issue_slot_traced(next_layer, slot)))
                if dedup_vec:  # expert i's weights per row: its lane of dv_w (one nonzero term per row: exact)
                    pick_e = jax.lax.broadcasted_iota(i32, (tp, LANE), 1) == lid_of(i)
                    col = jnp.sum(jnp.where(pick_e, R["dv_w"][...], 0.0), axis=1, keepdims=True)
                else:
                    col = jnp.zeros((tp, 1), f32)
                    for r in range(tp):
                        col = jnp.where(row_id == r, wmat[i * tp + r], col)
                acc[...] += jnp.where(col != 0, acc2 * mid_scale * col, 0.0)
                return jax.lax.while_loop(lambda nb: (nb < WORLD - 1) & (blk_end[nb] <= i + 1), close, nb)

            nb_end = jax.lax.fori_loop(0, n_u, body, nb0)
            if prefetch_mode == 1:  # the K-9 mix weight has its own buffer, free since this layer's K-10
                _when(has_next, lambda: issue(next_layer, lambda li: [cp_mix(li, "attn_mix", k) for k in range(MIX_CHUNKS)]))
            if prefetch_mode == 2:  # every slot is free: the next layer's first column, in need order, no loop code
                if ar_prefetch:  # its attention data first (small; its banks and record buffers are free since attention)
                    _when(has_next, lambda: start_attention_dmas(next_layer))
                if l01 and eg_at == 0 and lx == 0:  # layer 1's K-9 needs the Engram GEMV's wkv chunks first
                    eg_issue()
                _when(has_next, lambda: issue(next_layer, lambda li: need_order(li, True)))
                _when(has_exit, lambda: issue(n_layers, exit_order))
                if ar_prefetch == 2:  # then its wo_b, into the 4th ring slot (every expert slab of this layer is waited)
                    _when(has_next, lambda: issue(next_layer, lambda li: [cp_wob(li, j, WOB_AR_SLOT) for j in range(WORLD)]))
            jax.lax.while_loop(lambda nb: nb < WORLD - 1, close, nb_end)  # tail flush (F-0236)
            if combine1:
                c1_combine()
                return
            # ---- own block: chip sum + 3 chip sums -> y block; all-gather on the pair route
            agb, cown, sC, rC, sF = R["agb"], R["cown"], R["sC"], R["rC"], R["sF"]
            others = [(chip + 1 + jj) % CHIPS for jj in range(3)]

            def send_c(dst, sem):
                return pltpu.make_async_remote_copy(agb.at[me], agb.at[me], sem, rC.at[me], device_id=(dst,),
                                                    device_id_type=mesh_id)  # fmt: skip

            def recv_c(o):
                return pltpu.make_async_remote_copy(agb.at[o], agb.at[o], sF.at[0], rC.at[o], device_id=(mate,),
                                                    device_id_type=mesh_id)  # fmt: skip

            def fwd(o, jj):
                return pltpu.make_async_remote_copy(agb.at[o], agb.at[o], sF.at[jj], rC.at[o], device_id=(mate,),
                                                    device_id_type=mesh_id)  # fmt: skip

            @pl.when(live(me))
            def _():
                recv_a(chip).wait_recv()
                pack(me, cown)
                cown[...] = cown[...] + rxA[chip]
                for ch in range(CHIPS):

                    @pl.when(ch != chip)
                    def _():
                        pltpu.make_async_remote_copy(stB.at[0], rxB.at[ch], sB.at[0], rB.at[ch], device_id=(mate,),
                                                     device_id_type=mesh_id).wait_recv()  # fmt: skip

                total = jnp.zeros((blk, LANE), f32)
                for ch in range(CHIPS):  # fixed chip order: identical rounding on every owner
                    total = total + jnp.where(chip == ch, cown[...], rxB[ch])
                agb[me] = total.astype(bf16)
                send_c(mate, sC.at[0]).start()
                for jj, ch in enumerate(others):
                    send_c(2 * ch + core, sC.at[1 + jj]).start()

            for jj, ch in enumerate(others):
                o = 2 * ch + core

                @pl.when(live(o))
                def _():
                    recv_c(o).wait_recv()
                    fwd(o, jj).start()

            pl.when(live(mate))(lambda: recv_c(mate).wait_recv())
            for ch in others:
                o = 2 * ch + (1 - core)
                pl.when(live(o))(lambda o=o: recv_c(o).wait_recv())
            # ---- unpack the all-gathered y (rows >= t stay zero)
            yst = R["yst"]
            for o in range(WORLD):
                if o * rc < t:
                    yst[pl.ds(o * blk, blk), :] = agb[o].astype(f32)
            if strided:
                for c in range(CH):
                    ynat[pl.ds(0, t), pl.ds(c * LANE, LANE)] = yst[pl.ds(c, t, stride=CH), :]
            else:
                for r in range(t):
                    for c in range(CH):
                        ynat[pl.ds(r, 1), pl.ds(c * LANE, LANE)] = yst[pl.ds(r * CH + c, 1), :]
            # ---- every send of this layer completes before the next layer reuses its buffers
            for j in range(4):
                pl.when(live(own[j]))(lambda j=j: send_a(j).wait_send())
            for j in range(4, 7):
                pl.when(live(own[j]))(lambda j=j: send_b(j).wait_send())

            @pl.when(live(me))
            def _():
                send_c(mate, sC.at[0]).wait_send()
                for jj, ch in enumerate(others):
                    send_c(2 * ch + core, sC.at[1 + jj]).wait_send()

            for jj, ch in enumerate(others):
                o = 2 * ch + core
                pl.when(live(o))(lambda o=o, jj=jj: fwd(o, jj).wait_send())

        def layer(lx):
            first = lx == 0
            cold = first if prefetch else True  # weights of the first ring column not prefetched by layer lx-1
            skip_k9 = first if entered else False  # entered after the first layer's K-9
            skip_qb = first if enter_attention else False  # entered at the first layer's attention
            if entry_prefetch:  # layer 0's first column was issued at kernel entry
                cold = False if prefetch else (not first if isinstance(first, bool) else jnp.logical_not(first))

            def issue_cold():
                issue(lx, lambda li: need_order(li, True))

            def issue_entered():  # no K-9 weights; the second ring column can start at once
                issue(lx, entered_order)

            if entered:
                if not entry_prefetch and not att_order:
                    _when(skip_k9, issue_entered)
                _when(jnp.logical_not(skip_k9) & cold if not isinstance(skip_k9, bool) else (not skip_k9 and cold),
                      issue_cold)  # fmt: skip
            else:
                _when(cold, issue_cold)

            def tap(name, src):
                if name in taps:
                    if len(src.shape) == 3:  # lane-blocked q3
                        R[f"tap_{name}"][...] = blocks_load(src, pl.ds(0, src.shape[1]))
                    else:
                        R[f"tap_{name}"][...] = src[...]

            if att_order:  # layer 0's attention DMAs were issued at entry ahead of stage_in and entered_order(0)
                if not ar_prefetch:
                    _when(_not(first), lambda: start_attention_dmas(lx))
            elif ar_prefetch:  # later layers' attention DMAs were issued at the previous layer's MoE AR
                _when(first, lambda: start_attention_dmas(lx))
            else:
                start_attention_dmas(lx)
            if entered:
                _when(_not(skip_k9), lambda: k9(lx))

                def _store_kv():
                    R["kv_out"][lx] = R["kvr"][pl.ds(0, t), :] if trow_out else R["kvr"][...]

                _when(skip_k9, _store_kv)
            else:
                k9(lx)
            if capture_layers:
                capture_start(lx)
            tap("qlr", R["qlr"])
            _when(_not(skip_qb), lambda: qb(lx))
            tap("q3", R["q3"])
            attention(lx)
            tap("o3", R["q3"])  # the attention output overwrote q in place
            oproj(lx, first, skip_k9)
            tap("x", val)
            tap("res_k10", res)
            moe(lx, lx + 1)
            if capture_layers:  # before the next layer's capture (or the exit) rewrites rstage[0]
                capture_wait(lx)

        if layer_loop:

            def loop_body(lx, carry):
                layer(lx)
                return carry

            jax.lax.fori_loop(0, n_layers, loop_body, 0)
        else:
            for li in range(n_layers):
                layer(li)
        if ar1_topo:  # the last layer's AR #1 sends (before exit reuses xg as a stage_par buffer)
            ar1_wait_sends()
        if combine1:  # the last layer's combine sends (each earlier layer's were waited in the next layer's MoE)
            c1_wait_sends()
        if exit_pre:  # the exit layer's K-9 seam + qa epilogue (its weights: issued after the last expert loop)
            if prefetch_mode != 2:
                issue(n_layers, exit_order)
            k9(n_layers, exit_layer=True)

        # ================================================================ exit
        R["gl_out"][...] = gl[:, pl.ds(0, t)] if trow_out else gl[...]
        out_cps = [pltpu.make_async_copy(stage_bufs[0], R["y_out"], stage_sems[0])] + [
            pltpu.make_async_copy(stage_bufs[i + 1], R["res_out"].at[:, pl.ds(i * HIDDEN, HIDDEN)],
                                  stage_sems[i + 1]) for i in range(MULT)]  # fmt: skip
        for i, cp in enumerate(out_cps):
            if not stage_par and i >= 2:
                out_cps[i - 2].wait()
            if i == 0:  # the pending y, or after the exit layer's K-9 its attention input x
                stage_bufs[0][...] = val[pl.ds(0, t), :] if exit_pre else ynat[pl.ds(0, t), :].astype(bf16)
            else:
                stage_bufs[i][...] = res[pl.ds(0, t), pl.ds((i - 1) * HIDDEN, HIDDEN)]
            cp.start()
        for cp in out_cps if stage_par else out_cps[-2:]:
            cp.wait()

    return kernel


@functools.cache
def build_call(rows: int, n_layers: int, swa_cols: int, *, swa_overlay: bool, have_counts: bool, expert_stride: int,
               sm_scale: float, cfg_items: tuple, eps_items: tuple, gate_t: bool = False, enter: str = "pending_y",
               slab_offset: int = 0, interpret: bool = False, taps: tuple = (),
               sh13_cols: int = SH13_FORMS[0], capture_layers: tuple = (), exit_mode: str = "pending_y",
               exit_engram: bool = False):  # fmt: skip
    """The per-device pallas_call: fn(rank [1] i32, scal [n] i32, kinds [L] i32, *inputs in `_names` order).
    capture_layers: call-local layer indices whose DSpark capture (attention-input stream mean) the call returns as
    one more output, capture [rows, len(capture_layers) * 5120] bf16 in HBM. exit_mode "index_pre": two more outputs,
    the exit layer's q_lora [g, 1280] and kv [g, 512] bf16 (VMEM)."""
    if not rows_supported(rows):
        raise ValueError(f"segment megakernel takes whole 6-row requests up to {MAX_ROWS} rows, got {rows}")
    if sh13_cols not in SH13_FORMS:
        raise ValueError(f"sh_w13: {SH13_FORMS} columns, got {sh13_cols}")
    capture_layers = tuple(int(li) for li in capture_layers)
    if list(capture_layers) != sorted(set(capture_layers)) or any(not 0 <= li < n_layers for li in capture_layers):
        raise ValueError(f"capture_layers {capture_layers}: distinct increasing layer indices in [0, {n_layers})")
    cfg = dict(cfg_items)
    eps = dict(eps_items)
    depth = int(cfg["expert_loop_depth"])
    rec_bufs = int(cfg.get("mk_rec_bufs", REC_BUFS))
    if not 1 <= rec_bufs <= MAX_ROWS:
        raise ValueError(f"mk_rec_bufs {rec_bufs}: 1..{MAX_ROWS} record-row buffers")
    d = dims(rows, n_layers, swa_cols, depth, sh13_cols, rec_bufs)
    if int(cfg.get("mk_k9_derep", 0) or 0):
        d["derep"] = 1  # _scratch adds the qy gather's semaphores
    combine1 = int(cfg.get("mk_combine1", 0) or 0)
    if combine1:
        d["combine1"] = 1  # _scratch swaps the 2-level route's buffers and semaphores for the 1-level combine's
    c1_bf16 = int(cfg.get("mk_c1_bf16", 0) or 0)
    if c1_bf16:
        if not combine1:
            raise ValueError("mk_c1_bf16: requires mk_combine1 1")
        d["c1_bf16"] = 1  # _scratch allocates c1_st / c1_rx in bf16 instead of f32
    dedup_vec = int(cfg.get("mk_dedup_vec", 0) or 0)
    if dedup_vec:
        d["dedup_vec"] = 1  # _scratch adds the vector dedup's result buffers
    gates_late = int(cfg.get("mk_gates_late", 0) or 0)
    if gates_late:
        d["gates_late"] = gates_late  # _scratch adds K-9's stored proj / sq_res (bit 1)
    att_pipe = int(cfg.get("mk_att_pipe", 0) or 0)
    if att_pipe:
        d["att_pipe"] = 1  # _scratch adds the second decode buffer (dec2)
    att_vreg_opt = int(cfg.get("mk_att_vreg_opt", 0) or 0)
    if att_vreg_opt not in (0, 1):
        raise ValueError(f"mk_att_vreg_opt {att_vreg_opt}: 0 or 1")
    if att_vreg_opt:
        d["att_vreg_opt"] = 1  # _scratch ensures dec2 for pair-interleaved attention
    flat_u32 = int(cfg.get("mk_att_flat_u32", 0) or 0)
    if flat_u32 not in (0, 1):
        raise ValueError(f"mk_att_flat_u32 {flat_u32}: 0 or 1")
    if flat_u32:
        d["flat_u32"] = 1  # _scratch uses contiguous [5t // 2, 128] u32 AR #1 buffers
    trow_out = int(cfg.get("mk_trow_out", 0) or 0)
    if trow_out not in (0, 1):
        raise ValueError(f"mk_trow_out {trow_out}: 0 or 1")
    if trow_out:
        d["trow_out"] = 1
    drop_shw13t = int(cfg.get("mk_drop_shw13t", 0) or 0)
    if drop_shw13t not in (0, 1):
        raise ValueError(f"mk_drop_shw13t {drop_shw13t}: 0 or 1")
    if drop_shw13t:
        d["drop_shw13t"] = 1
    hide_cmeta = int(cfg.get("mk_hide_cmeta", 0) or 0)
    if hide_cmeta not in (0, 1):
        raise ValueError(f"mk_hide_cmeta {hide_cmeta}: 0 or 1")
    if hide_cmeta:
        d["hide_cmeta"] = 1
    hoist_cs = int(cfg.get("mk_hoist_cs", 0) or 0)
    if hoist_cs not in (0, 1):
        raise ValueError(f"mk_hoist_cs {hoist_cs}: 0 or 1")
    if hoist_cs:
        d["hoist_cs"] = 1
    stage_par = int(cfg.get("mk_stage_par", 0) or 0)
    if stage_par not in (0, 1):
        raise ValueError(f"mk_stage_par {stage_par}: 0 or 1")
    if enter not in ENTER_MODES:
        raise ValueError(f"enter {enter!r}: one of {ENTER_MODES}")
    if exit_mode not in EXIT_MODES:
        raise ValueError(f"exit_mode {exit_mode!r}: one of {EXIT_MODES}")
    l01 = int(cfg.get("mk_l01", 0) or 0)
    if l01 not in L01_MODES:
        raise ValueError(f"mk_l01 {l01}: one of {L01_MODES}")
    if l01:
        if not {"eg_eps", "eg_clamp"} <= set(eps):
            raise ValueError("mk_l01: the Engram gate's eg_eps / eg_clamp")
        d["l01"] = l01  # _scratch adds the Engram buffers, _io_vmem / _names the Engram operands
    exit_eg = int(cfg.get("mk_exit_engram", 0) or 0)
    if exit_eg not in L01_MODES:
        raise ValueError(f"mk_exit_engram {exit_eg}: one of {L01_MODES}")
    if exit_eg:
        if exit_mode != "index_pre" or exit_engram or l01 or rows > ENGRAM_MAX_ROWS or not {"eg_eps", "eg_clamp"} <= set(eps):
            raise ValueError(f"mk_exit_engram: exit_mode 'index_pre', at most {ENGRAM_MAX_ROWS} rows, eg_eps / eg_clamp, "
                             "and no mk_l01 or legacy exit_engram")
        d["exit_eg"] = exit_eg
    v29_kw = dict(trow_out=trow_out, drop_shw13t=drop_shw13t, hide_cmeta=hide_cmeta, hoist_cs=hoist_cs,
                  att_vreg_opt=att_vreg_opt, flat_u32=flat_u32, exit_eg=exit_eg)  # fmt: skip
    if stage_par:  # only where its buffers leave the kernel's 12 MiB headroom under the cap; else the 2-slot ring
        # (r18 / r24 with mk_rec_bufs 12 and the gates_late / att_pipe buffers), and the name has no _sp
        fit = [vmem_budget(rows, n_layers, swa_cols, enter, depth, rec_bufs, combine1, dedup_vec, sh13_cols, exit_mode,
                           gates_late, att_pipe, sp, int(exit_engram), l01, c1_bf16, **v29_kw)["declared"] + (12 << 20)
               for sp in (0, 1)]  # fmt: skip
        stage_par = int(fit[1] <= max(VMEM_CAP, fit[0]))
        cfg["mk_stage_par"] = stage_par
    if exit_engram:
        if exit_mode != "index_pre" or rows > ENGRAM_MAX_ROWS or not {"eg_eps", "eg_clamp"} <= set(eps):
            raise ValueError(f"exit_engram: exit_mode 'index_pre', at most {ENGRAM_MAX_ROWS} rows, eg_eps / eg_clamp")
        d["engram"] = 1  # _io_vmem adds eg_kv / eg_w
    if stage_par:
        d["stage_par"] = 1  # _scratch gives each staged stream its own rstage buffer and semaphore
    reps = int(cfg.get("mk_replicas", 0) or 0)
    if reps:
        d["reps"] = reps  # _names adds the replica tables (unless stack_96r) and REP_FLEX
    stack_96r = bool(int(cfg.get("mk_att_stack_96r", 0) or 0)) and bool(reps)
    if stack_96r:
        d["stack_96r"] = 1
    ins, outs, hbm = _names(n_layers, taps, enter, len(capture_layers), exit_mode, exit_engram, bool(reps), bool(l01),
                            stack_96r, bool(exit_eg))  # fmt: skip
    kernel = _make_kernel(d, cfg=cfg, eps=eps, sm_scale=sm_scale, swa_overlay=swa_overlay, have_counts=have_counts,
                          expert_stride=expert_stride, gate_t=gate_t, enter=enter, slab_offset=slab_offset,
                          taps=taps, capture_layers=capture_layers, exit_mode=exit_mode)  # fmt: skip
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    t, g = d["t"], d["g"]
    out_r = t if trow_out else g
    out_shapes = {
        "y_out": ((t, HIDDEN), jnp.bfloat16),
        "res_out": ((t, WIDTH), jnp.bfloat16),
        "gl_out": ((MIXES, t if trow_out else LANE), jnp.float32),
        "kv_out": ((n_layers, out_r, KV_DIM), jnp.bfloat16),
        **{f"tap_{n}": (_TAPS[n][0](d), _TAPS[n][1]) for n in taps},
        "capture": ((t, len(capture_layers) * HIDDEN), jnp.bfloat16),
        "qlr_out": ((out_r, Q_RANK), jnp.bfloat16),
        "kvx_out": ((out_r, KV_DIM), jnp.bfloat16),
    }
    budget = vmem_budget(rows, n_layers, swa_cols, enter, depth, rec_bufs, combine1, dedup_vec, sh13_cols, exit_mode,
                         gates_late, att_pipe, stage_par, int(exit_engram), l01, c1_bf16, **v29_kw)  # fmt: skip
    if d["rec"] > REC_BUFS:  # mk_rec_bufs must not take the kernel's own 12 MiB headroom under the cap
        base = vmem_budget(rows, n_layers, swa_cols, enter, depth, combine1=combine1, dedup_vec=dedup_vec,
                           sh13_cols=sh13_cols, exit_mode=exit_mode, gates_late=gates_late,
                           stage_par=stage_par, engram=int(exit_engram), l01=l01, c1_bf16=c1_bf16, **v29_kw)  # fmt: skip
        if budget["declared"] + (12 << 20) > max(VMEM_CAP, base["declared"] + (12 << 20)):
            raise ValueError(f"mk_rec_bufs {rec_bufs}: {budget['declared'] / 2**20:.1f} MiB declared VMEM + 12 MiB "
                             f"headroom exceeds the {VMEM_CAP >> 20} MiB cap at {rows} rows, {n_layers} layers")
    limit = budget["limit"] if cfg.get("mk_vmem_mib") is None else int(cfg["mk_vmem_mib"]) << 20
    extra = {"interpret": True} if interpret else {}
    # The kernel DMAs its HBM outputs as HBM: pin them, or XLA may place one in VMEM (as segment_call pins inputs).
    pinned = pltpu.HBM if not interpret else jax.ShapeDtypeStruct
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    in_specs = [hbm_spec if n in hbm else smem_spec if n == REP_FLEX else vmem_spec for n in ins]
    out_specs = [hbm_spec if n in hbm else vmem_spec for n in outs]
    # mk_no_bounds (K-25 V-328): Mosaic's DMA bounds checks off (the checked DMA issue's scalar bundles, F-0237). The
    # check is the only thing that catches an HBM DMA on an operand XLA placed elsewhere (LF-0022), so only with every
    # HBM-spec operand pinned: inputs by segment_call (with_hbm_pins), outputs by their HBM out_shape here.
    no_bounds = bool(int(cfg.get("mk_no_bounds", 0) or 0)) and not interpret
    params = dict(collective_id=COLLECTIVE_ID, vmem_limit_bytes=limit)
    if no_bounds:
        unpinned = [n for n, s in (*zip(ins, in_specs), *zip(outs, out_specs))
                    if s.memory_space == pltpu.HBM and n not in hbm]  # fmt: skip
        if unpinned:
            raise ValueError(f"mk_no_bounds: HBM-spec operands {unpinned} are not pinned to HBM")
        params["disable_bounds_checks"] = True
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=[s for _, s in _scratch(d)],
        ),
        out_shape=[(pinned if n in hbm else jax.ShapeDtypeStruct)(*out_shapes[n]) for n in outs],
        compiler_params=pltpu.CompilerParams(**params),
        name=(f"dsv41_l2_mk_segment_L{n_layers}_t{rows}{_ENTER_SUFFIX[enter]}"
              + "".join(f"_cap{li}" for li in capture_layers) + ("_xpre" if exit_mode == "index_pre" else "")
              + ("_gl" if gates_late else "") + ("_ap" if att_pipe else "") + ("_nb" if no_bounds else "")
              + ("_sp" if stage_par else "") + ("_eg" if exit_engram else "")
              + ("_tr" if int(cfg.get("mk_trow_in", 0) or 0) else "")
              + (f"_rep{reps}" + ("p" if int(cfg.get("mk_rep_probe", 0) or 0) else "v") if reps else "")
              + (f"_l01{'f' if l01 == 2 else ''}e{int(cfg.get('mk_l01_eg_at', 0) or 0)}" if l01 else "")
              + ("_ss" if int(cfg.get("mk_slab_split", 0) or 0) else "")
              + ("_aeo" if enter == "attention" and int(cfg.get("mk_att_entry_order", 0) or 0) else "")
              + ("_art" if int(cfg.get("mk_ar1_topo", 0) or 0) else "")
              + ("_c1b" if c1_bf16 else "")
              + ("_tro" if trow_out else "")
              + ("_nsh" if drop_shw13t else "")
              + ("_hcm" if hide_cmeta else "")
              + ("_hcs" if hoist_cs else "")
              + ("_av" if att_vreg_opt else "")
              + ("_fu" if flat_u32 else "")
              + ("_s96" if stack_96r else "")
              + (f"_xeg{'f' if exit_eg == 2 else 'm'}" if exit_eg else "")),
        **extra,
    )
    return call, ins, outs, d


class StepOperands(NamedTuple):
    """Per-step operands every segment call of one forward shares (prepare_step); passing them to several calls
    keeps their XLA preparation out of each call."""

    scal: jax.Array  # [n] i32 SMEM: positions, starts, swa_meta, counts, live rows (_scalar_layout)
    cos_sin: jax.Array  # [g, 64] f32 RoPE rows of the positions (rows >= T: position 0)
    inv_rope: jax.Array  # [g, 2, 128] f32
    mscale: jax.Array  # [g, 512] f32 main record scales (rows >= T zero); trow: [T * 4, 128], no padding rows
    rbias: jax.Array  # [T, 384] f32 router choice bias (zero in serving)
    counts_given: bool  # static: main_counts given (else derived per layer kind)
    swa_cols: int  # static: C, the SWA page-table columns of swa_meta


def prepare_step(positions, rope_table, inv_rope, starts, swa_meta, main_scales, main_counts, *, route_bias=None,
                 n_live=None, trow=False) -> StepOperands:  # fmt: skip
    """The per-step operands of segment_call (see its docstring for each input), prepared once for every call.
    trow (the calls' mk_trow_in): mscale is main_scales' row-major [T * 4, 128] view, which XLA folds into the
    gather's own flat-to-[T, 512] reshape instead of padding it to g rows."""
    from sglang_tpu.dsv4.rope import cos_sin_rows

    t = positions.shape[0]
    g = -(-t // 16) * 16
    i32 = jnp.int32
    pad = ((0, g - t),)
    live = starts[-1:] if n_live is None else jnp.asarray(n_live, i32).reshape(1)
    scal = jnp.concatenate([
        positions.astype(i32), starts.astype(i32), swa_meta.astype(i32).reshape(-1),
        (jnp.zeros((t,), i32) if main_counts is None else main_counts.astype(i32)), live.astype(i32),
    ])  # fmt: skip
    return StepOperands(
        scal=scal,
        cos_sin=cos_sin_rows(rope_table, jnp.pad(positions.astype(i32), pad)).astype(jnp.float32),
        inv_rope=jnp.pad(inv_rope.astype(jnp.float32), (*pad, (0, 0), (0, 0))),
        mscale=(main_scales.astype(jnp.float32).reshape(t * (MAX_SELECTED // LANE), LANE) if trow
                else jnp.pad(main_scales.astype(jnp.float32), (*pad, (0, 0)))),  # fmt: skip
        rbias=jnp.zeros((t, EXPERTS), jnp.float32) if route_bias is None else route_bias.astype(jnp.float32),
        counts_given=main_counts is not None,
        swa_cols=swa_meta.shape[1] - 2,
    )


def gates_raw(post, comb, pre) -> jax.Array:
    """(post [T, 4], comb [T, 4, 4], pre [T, 4]) -> the kernel's gate layout [24, T] f32 (tokens on lanes)."""
    t = post.shape[0]
    return jnp.concatenate([post.reshape(t, MULT).T, comb.reshape(t, MULT, MULT).transpose(1, 2, 0).reshape(-1, t),
                            pre.reshape(t, MULT).T], axis=0).astype(jnp.float32)  # fmt: skip


def small_slab(layers) -> jax.Array:
    """[L, SMALL_LANES] f32: every layer's small tensors at SMALL_LAYOUT offsets (bf16 norms widen exactly)."""
    rows = []
    for w in layers:
        parts = []
        for name, n in _SMALL:
            v = jnp.asarray(w[name]).reshape(-1).astype(jnp.float32)
            assert v.shape == (n,), (name, v.shape, n)
            parts.append(jnp.pad(v, (0, -(-n // LANE) * LANE - n)))
        rows.append(jnp.concatenate(parts))
    return jnp.stack(rows)


def segment_call(
    y: jax.Array | None,
    residual: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    pre: jax.Array,
    positions: jax.Array,
    rope_table: jax.Array,
    inv_rope: jax.Array,
    starts: jax.Array,
    swa_meta: jax.Array,
    main_words: jax.Array,
    main_scales: jax.Array,
    main_counts: jax.Array | None,
    layers: Sequence[Mapping[str, jax.Array]],
    experts: Sequence[jax.Array],
    rank: jax.Array,
    *,
    enter: str = "pending_y",
    q_lora: jax.Array | None = None,
    kv: jax.Array | None = None,
    q: jax.Array | None = None,
    exit_layer: Mapping[str, jax.Array] | None = None,
    exit_engram: Mapping | None = None,
    n_live: jax.Array | int | None = None,
    step: StepOperands | None = None,
    gl_in: jax.Array | None = None,
    raw_out: dict | None = None,
    slab: jax.Array | None = None,
    slab_offset: int = 0,
    experts_stacked: bool = False,
    layer_kinds: Sequence[int] | None = None,
    route_bias: jax.Array | None = None,
    swa_overlay: bool = True,
    sm_scale: float = 512**-0.5,
    rms_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    sinkhorn: int = 20,
    norm_eps: float = 1e-6,
    qa_eps: float = 1e-6,
    cfg: Mapping | None = None,
    interpret: bool = False,
    taps: Sequence[str] = (),
    taps_out: dict | None = None,
    capture_layers: Sequence[int] = (),
    replicas: Sequence[jax.Array] | None = None,
    engram_l01: Mapping | None = None,
) -> SegmentOut:
    """Run L = len(layers) consecutive plain DSv4.1 layers as ONE pallas_call on this device.

    Call it per device inside a shard_map over the TP8 ("model",) mesh (check_vma=False), as spec.build / the decoder
    hook do. T = verify rows of the step: whole 6-row requests (DSpark verify, 5 drafts + 1), T in {6, 12, 18, 24, 30};
    request b owns rows [6b, 6b + 6) and padding requests (starts[b] == starts[b + 1]) only come after the real ones
    (their rows return zero attention, as csa2's padding rows).

    Inputs (local shards), enter="pending_y" (default; the state of the unfused chain between two layers):
      y           [T, 5120] bf16    the preceding layer's MoE output after its all-reduce (not yet in the residual)
      residual    [T, 20480] bf16   the 4-stream mHC residual (any [T, 4, 5120] view of it)
      post        [T, 4] f32        \
      comb        [T, 4, 4] f32      > the gates the preceding layer's K-10 produced (HcState)
      pre         [T, 4] f32        /
    enter="residual" (the first layer's MoE->attention seam + qa epilogue already ran outside, e.g. serving's
    boundary `_boundary_qa_rope` at the end of the index layer): the kernel starts the first layer at wq_b and runs
    no K-9 for it.
      y           None (unused)
      residual    [T, 20480] bf16   the residual AFTER that seam (y folded in)
      post, comb, pre               the triplet that seam produced for this layer's attention hyper-connection (what
                                    _boundary_qa_rope returns as post / comb / pre; K-10 consumes it)
      q_lora=     [T, 1280] bf16    keyword: the seam's qa epilogue outputs (q RMSNormed; kv RMSNormed + RoPE'd)
      kv=         [T, 512] bf16     keyword; returned again as kv[0] for the pool writer
    enter="attention" (the first layer's seam, qa epilogue AND qb ran outside, e.g. an index layer whose selection
    and record gather sit between its q and its attention): as "residual" but no q_lora, and no wq_b for it
      q=          [T, 8, 512] or [T, 4096] bf16  keyword: the first layer's RoPE'd q, its 8 local heads
      kv=         [T, 512] bf16     keyword, as with "residual"
    Common to all:
      positions   [T] i32
      rope_table  [P, 128] f32      lane-packed [cos | sin] table (get_or_build_rope_lane_table) or plain [P, 64]
      inv_rope    [T, 2, 128] f32   CSA2's inverse-RoPE rows (ops/csa2._inverse_rope(cos_sin, positions))
      starts      [T / 6 + 1] i32   query_start_loc
      swa_meta    [T / 6, 2 + C] i32 SWA window metadata + page table (ops/csa2.swa_metadata, 64-token pages)
      main_words  [T, 512, 128] i32 \
      main_scales [T, 512] f32       > the top-512 main KV records the preceding index layer selected and gathered
      main_counts [T] i32 | None    /  (its csa2_ops.attention(keep_gathered=True) result); shared by every layer of
                                       the segment (one gather group). None: min((positions + 1) // ratio, 512) per
                                       layer kind, as csa2(main_lengths=None)
      layers      L mappings name -> array with the names in LAYER_WEIGHTS (each layer's own weights). The large ones
                  (_BIG) are separate HBM operands the kernel streams, never stacked or copied; the small ones are
                  packed into one [L, SMALL_LANES] f32 slab per call (~120 KB per layer). `swa` is read only.
                  Serving's forms are taken as they are: per-channel scales [N] or [N, 1]; gate_w [5120, 384] (Perf Lab)
                  or [384, 5120] (nn.Linear, every layer the same form): no transposes or copies around the call.
      experts     (w1, w2, s1, s2): one layer's local routed-expert tables shared by every layer (the Perf Lab pack),
                  or with experts_stacked=True the segment's L layers' tables stacked on the expert axis
                  ([L * 96, ...], layer l's experts at rows l * 96 ..; stacked once at load: per-call stacking
                  would copy GBs)
      rank        [1] i32           this device's position in the mesh (never lax.axis_index)

    Keyword arguments:
      exit_layer   the next layer's weights (attn_mix, qa_w; with slab=None every LAYER_WEIGHTS small name too): after
                   its last layer the call runs that layer's K-9 seam and qa epilogue (exit "index_pre") and returns
                   what the serving boundary into it does: y = its normed attention input x, residual and gates after
                   its seam, and SegmentOut.exit_q_lora / exit_kv. The slab then has a row for it after the call's.
      exit_engram  the exit layer's Engram, applied to the residual inside its seam (between the fold and the
                   collapse, where the model loop applies it): {"kv": [T, (4 + 1) * 5120] bf16, the wkv projection of
                   its lookup on every rank (key per copy, then the value), "weight": [4, 5120] f32 q_weight * k_weight,
                   "eps", "clamp"}. Needs exit_layer and at most ENGRAM_MAX_ROWS rows; no image-token mask.
      n_live       live rows (i32 scalar / [1] or int): rows >= n_live are padding and route no expert (the unfused
                   LOCAL_EXPERT_LIVE_ROWS path). Default starts[-1] (csa2's padding convention: padding requests after
                   the real ones); attention already returns zero rows from starts[-1] on.
      step         prepare_step(...) of this forward, shared by every call: the per-step positional inputs (positions,
                   rope_table, inv_rope, starts, swa_meta, main_scales, main_counts) and route_bias / n_live are then
                   ignored, so their XLA preparation runs once per step instead of once per call.
      gl_in        [24, T] f32 gates in the kernel's layout (gates_raw(post, comb, pre)), or the previous call's
                   raw_out["gl"] ([24, 128]): post / comb / pre are then ignored. raw_out: a dict the call fills with "gl" (the
                   output gates in that layout), for chaining calls without converting the gates in between.
      slab         [L', SMALL_LANES] f32 = small_slab(layers'), built once (serving: at load): skips the per-call
                   packing of the small per-layer tensors; slab_offset (static) = the row of this call's first layer.
      layer_kinds  compress ratio (1 or 2) per layer, default 2; only read when main_counts is None. Segments are
                   homogeneous in serving; the kernel holds them in an SMEM layer table.
      route_bias   [T, 384] f32 added to the router's choice scores (the Perf Lab pack pins its routing with it);
                   None in serving.
      swa_overlay  True (serving): each layer's attention sees this step's kv rows from VMEM in its SWA window, as if
                   the writer had published them first. False: the window is read from the pool as is (the Perf Lab
                   pack, whose unfused chain publishes nothing).
      sm_scale, rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps: the model constants (layer.scaling, config.rms_norm_eps,
                   hc eps, sinkhorn rounds, norm eps, q/kv norm eps).
      cfg          knobs (DEFAULT_CFG): mk_ar_prefetch (0 default; 1: layer l+1's SWA pages / record rows are issued
                   with its first weight column after layer l's expert loop, before the MoE all-reduce waits; 2: also
                   its wo_b into ring slot 3, needs expert_loop_depth 4), mk_k9_derep (0 default; 1: rank c < 7 streams
                   only wqkv_a's 256-column chunk c and all-gathers its bf16 qy chunk in K-9), mk_rec_bufs (3 default:
                   gathered-record rows in flight, 256 KiB VMEM each, at most T; refused when it eats the 12 MiB VMEM
                   headroom under the 62 MiB cap), expert_loop_depth (1-4, default 3), mk_prefetch (2, default: layer l+1's
                   K-9 / qb / router / shared-w2 weights are issued right after layer l's expert loop, in the order
                   they are consumed; 1: each slot's share as soon as the loop frees it (DMA code in the loop body);
                   0: every layer loads them at its own start), mk_layer_loop (1: traced loop over layers, code size
                   independent of L; 0: unrolled), mk_strided (1: strided head (de)interleave and y unpack; 0: row
                   copies), mk_vmem_mib (scoped VMEM limit; default declared + 12 MiB, cap 62), mk_shared_after_dedup
                   (0 default; 1: the shared expert runs after the dedup, under the first slabs' DMAs), mk_router_dots
                   (0 default; 1: every router chunk is waited first, then the dots back to back), mk_dedup_vec (0 default;
                   1: the dedup on the VPU, then the first slabs at once); all three keep the arithmetic. mk_gates_late
                   (0 default; bitmask 1: K-9's gates written under the o-proj RS round, 2: K-10's under the first
                   slabs), mk_att_pipe (0 default; 1: two record-decode buffers, the tile's record waits hoisted),
                   mk_no_bounds (0 default; 1: DMA bounds checks off, HBM operands pinned), mk_stage_par (0 default;
                   1: a staging buffer per stream, every stage-in / write-back copy in flight at once), mk_trow_in (0
                   default; 1: q / q_lora / kv enter at T rows and step.mscale is [T * 4, 128], no XLA pads per call;
                   needs step from prepare_step(trow=True)); also bit-exact. mk_replicas (0 default; REP_SLOTS: expert
                   replicas, needs mk_dedup_vec 1 and `replicas`) and mk_rep_probe (0 default; 1: the plan computed,
                   every pick on its primary, bit-exact): not bit-exact where an expert moves (REP_SLOTS above).
      capture_layers  call-local indices of the layers whose DSpark capture the call returns (SegmentOut.capture
                   [T, n * 5120] bf16, capture_layers[k] at lanes k * 5120): the 4-stream mean of the layer's
                   attention-input residual (after its K-9),
                   as serving's mhc_stream_mean(state.residual) before the layer. () (default): no extra output.
      replicas     cfg mk_replicas R * 4 > 0 only: (rw1, rw2, rs1, rs2, rflex). The four tables hold this rank's
                   replica slots in the expert tables' forms, call layer l's R slots at rows l * R .. (slot k: EP rank
                   h - 1's k-th flexible expert of that layer, this rank's moe-TP half); rflex [L * 4 * R] i32 each EP
                   rank's flexible local slots per layer (REP_FLEX).
      engram_l01   cfg mk_l01 1 only (layers 0 + 1; y = the embedding rows [T, 5120] bf16; residual / main_words /
                   the gates unread, any HBM array / shapes; gl_in fills gl until layer 0's K-9 writes it): {"egr":
                   [g, 896] i32 layer 1's packed MXFP4 lookup rows (816 words, then zero words; rows >= T zero), "egw":
                   [4, 5120] f32 q_weight * k_weight, "egs": [1, 3200] f32 this rank's wkv split column scales, "egk":
                   [5 * 6144, 640] fp8 this rank's wkv split slice (chunk c = kv block c's 640 columns, rows in the K'
                   order of EG_* above, laid out at load), "eps", "clamp"}.

    Returns SegmentOut(y, residual, post, comb, pre, kv), kv [L, T, 512] bf16: the SWA row of every layer of the
    segment (kv_norm + RoPE, what ops/csa2.publish_swa writes), for a local writer that aliases the pools AFTER the
    call. Not bit-exact vs the unfused chain (f32 association; module docstring): gate with GSM8K before serving.

    Engages only for attn_tp = 8, attn_dp = 1, the local EP4 loop active and whole-request verify batches of <= 32
    rows. Env flags read inside must be in the compile-cache key (F-0086).
    """
    t = residual.shape[0]
    n_layers = len(layers)
    nt = t // ROWS_PER_REQUEST
    trow = bool(int({**DEFAULT_CFG, **(cfg or {})}["mk_trow_in"] or 0))
    if step is None:
        if starts.shape != (nt + 1,) or swa_meta.shape[0] != nt:
            raise ValueError(f"segment megakernel: {t} rows need {nt} six-row requests, got starts {starts.shape}")
        step = prepare_step(positions, rope_table, inv_rope, starts, swa_meta, main_scales, main_counts,
                            route_bias=route_bias, n_live=n_live, trow=trow)  # fmt: skip
    if trow != (step.mscale.shape == (t * (MAX_SELECTED // LANE), LANE)):
        raise ValueError(f"mk_trow_in {int(trow)}: prepare_step(trow={trow}) makes the step's mscale, got "
                         f"{step.mscale.shape}")  # fmt: skip
    if enter not in ENTER_MODES:
        raise ValueError(f"enter {enter!r}: one of {ENTER_MODES}")
    if (enter == "residual") != (q_lora is not None) or (enter == "attention") != (q is not None) or (
            (enter == "pending_y") != (kv is None)):  # fmt: skip
        raise ValueError("enter='residual' takes q_lora and kv (the first layer's seam outputs), 'attention' q and kv, "
                         "'pending_y' none of them")  # fmt: skip
    exit_mode = "pending_y" if exit_layer is None else "index_pre"
    if exit_engram is not None and exit_layer is None:
        raise ValueError("exit_engram needs exit_layer")
    gate_forms = {w["gate_w"].shape[-1] for w in layers}  # 384: [5120, 384]; 5120: [384, 5120] (u32 views keep it)
    if gate_forms not in ({EXPERTS}, {HIDDEN}):
        raise ValueError(f"gate_w: [5120, 384] or [384, 5120], one form per call, got {[w['gate_w'].shape for w in layers]}")
    sh13_forms = {w["sh_w13"].shape[-1] for w in layers}
    if len(sh13_forms) != 1 or not sh13_forms <= set(SH13_FORMS):
        raise ValueError(f"sh_w13: {SH13_FORMS} columns, one form per call, got {[w['sh_w13'].shape for w in layers]}")
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    reps = int(cfg["mk_replicas"] or 0)
    stack_96r = bool(int(cfg["mk_att_stack_96r"] or 0)) and bool(reps)
    if bool(reps) != (replicas is not None):
        raise ValueError("mk_replicas: pass replicas (rw1, rw2, rs1, rs2, rflex) [or (rflex,) with mk_att_stack_96r] "
                         "exactly when it is on")
    if reps:
        rep_r = reps // CHIPS
        rep_rows = n_layers * rep_r
        if stack_96r:
            exp_rows = (n_layers if experts_stacked else 1) * (N_LOCAL + rep_r)
            if experts[0].shape[0] != exp_rows:
                raise ValueError(f"mk_att_stack_96r: expected merged experts with {exp_rows} rows "
                                 f"((96 + {rep_r}) per layer), got {experts[0].shape[0]}")
            if len(replicas) != 1 or replicas[0].shape != (rep_rows * CHIPS,):
                raise ValueError(f"mk_att_stack_96r: expected replicas=(rflex,) with shape ({rep_rows * CHIPS},), "
                                 f"got {[tuple(x.shape) for x in replicas]}")
        elif len(replicas) != len(REPLICA_TABLES) + 1 or replicas[0].shape[0] != rep_rows or (
                replicas[-1].shape != (rep_rows * CHIPS,)):  # fmt: skip
            raise ValueError(f"replicas: {len(REPLICA_TABLES)} tables of {rep_rows} expert rows and a "
                             f"[{rep_rows * CHIPS}] slot table, got {[tuple(x.shape) for x in replicas]}")  # fmt: skip
    eps = dict(rms_eps=rms_eps, hc_eps=hc_eps, sinkhorn=sinkhorn, norm_eps=norm_eps, qa_eps=qa_eps)
    exit_eg = int(cfg.get("mk_exit_engram", 0) or 0)
    if exit_eg and exit_engram is None:
        raise ValueError("mk_exit_engram: pass exit_engram with L01_INS operands when it is on")
    if exit_engram is not None:
        if exit_eg:
            eg_u32 = exit_engram["egk"].dtype == jnp.uint32
            eg_payload = EG_PAYLOAD_FP8 if exit_eg == 2 else EG_PAYLOAD
            eg_shapes = dict(egr=(-(-t // 16) * 16, eg_payload + LANE), egw=(MULT, HIDDEN), egs=(1, EG_N),
                             egk=(EG_CHUNKS * EG_K // (4 if eg_u32 else 1), EG_PART))  # fmt: skip
            got = {k: tuple(exit_engram[k].shape) for k in L01_INS}
            if got != eg_shapes:
                raise ValueError(f"mk_exit_engram: exit_engram shapes {eg_shapes}, got {got}")
        eps.update(eg_eps=float(exit_engram["eps"]), eg_clamp=float(exit_engram["clamp"]))
    l01 = int(cfg.get("mk_l01", 0) or 0)
    if bool(l01) != (engram_l01 is not None):
        raise ValueError("mk_l01: pass engram_l01 exactly when it is on")
    if l01:
        eg_u32 = engram_l01["egk"].dtype == jnp.uint32  # its u32 view (interpret mode cannot bitcast a DMA'd ref)
        eg_payload = EG_PAYLOAD_FP8 if l01 == 2 else EG_PAYLOAD
        eg_shapes = dict(egr=(-(-t // 16) * 16, eg_payload + LANE), egw=(MULT, HIDDEN), egs=(1, EG_N),
                         egk=(EG_CHUNKS * EG_K // (4 if eg_u32 else 1), EG_PART))  # fmt: skip
        got = {k: tuple(engram_l01[k].shape) for k in L01_INS}
        if got != eg_shapes:
            raise ValueError(f"mk_l01: engram_l01 shapes {eg_shapes}, got {got}")
        eps.update(eg_eps=float(engram_l01["eps"]), eg_clamp=float(engram_l01["clamp"]))
    kinds = tuple(layer_kinds) if layer_kinds is not None else (2,) * n_layers
    n_cols = step.swa_cols
    call, ins, outs, d = build_call(
        t, n_layers, n_cols, swa_overlay=bool(swa_overlay), have_counts=step.counts_given,
        expert_stride=experts[0].shape[0] // n_layers if experts_stacked else 0, sm_scale=float(sm_scale),
        cfg_items=tuple(sorted(cfg.items())), eps_items=tuple(sorted(eps.items())),
        gate_t=gate_forms == {HIDDEN}, enter=enter, slab_offset=int(slab_offset), interpret=bool(interpret),
        taps=tuple(taps), sh13_cols=int(sh13_forms.pop()), capture_layers=tuple(int(li) for li in capture_layers),
        exit_mode=exit_mode, exit_engram=(exit_engram is not None and not exit_eg),
    )  # fmt: skip
    assert step.scal.shape[0] == _scalar_layout(d)["size"], (step.scal.shape, _scalar_layout(d))
    g = d["g"]
    i32 = jnp.int32

    def padded(x, rows=g):
        return jnp.pad(x.astype(jnp.bfloat16), ((0, rows - x.shape[0]), (0, 0)))

    def entry(x, rows=g):  # mk_trow_in: the kernel zeroes the padding rows (entry_rows), no XLA pad per call
        return x.astype(jnp.bfloat16) if trow else padded(x, rows)

    first = {
        "pending_y": lambda: dict(y_in=y),
        "residual": lambda: dict(qlr_in=entry(q_lora), kv_in=entry(kv)),
        # row 8t + h of q3; padding tokens' rows zero
        "attention": lambda: dict(q_in=entry(q.reshape(t * HEADS_LOCAL, HEAD_DIM), g * HEADS_LOCAL), kv_in=entry(kv)),
    }[enter]()
    last = {} if exit_layer is None else {f"{name}{n_layers}": exit_layer[name] for name in EXIT_BIG}
    if exit_engram is not None and not exit_eg:
        last.update(eg_kv=padded(exit_engram["kv"]), eg_w=jnp.asarray(exit_engram["weight"], jnp.float32))
    args = dict(
        **first, res_in=residual.reshape(t, WIDTH), gin=gates_raw(post, comb, pre) if gl_in is None else gl_in,
        cos_sin=step.cos_sin, inv_rope=step.inv_rope, words=main_words, mscale=step.mscale, rbias=step.rbias,
        slab=small_slab(list(layers) + ([] if exit_layer is None else [exit_layer])) if slab is None else slab,
        **{f"{name}{li}": w[name] for li, w in enumerate(layers) for name in _BIG}, **last,
        **dict(zip(EXPERT_TABLES, experts, strict=True)),
        **(({REP_FLEX: replicas[0]} if stack_96r else dict(zip((*REPLICA_TABLES, REP_FLEX), replicas, strict=True)))
           if reps else {}),
        **({k: engram_l01[k] for k in L01_INS} if l01 else {}),
        **({k: exit_engram[k] for k in L01_INS} if exit_eg else {}),
    )  # fmt: skip
    if reps:
        args[REP_FLEX] = jnp.asarray(args[REP_FLEX], i32)
    if not interpret:  # interpret mode has no memory spaces to pin
        # The HBM BlockSpecs set only the Mosaic memref; unpinned, XLA may prefetch an operand into VMEM while the
        # kernel DMAs from it as HBM (core halt: BoundsCheck on dma.hbm_to_vmem).
        # Pinned inside one jit with the call (pallas_hbm_pin): jax refuses a pinned value under any other op.
        hbm = _names(n_layers, tuple(taps), enter, exit_mode=exit_mode, reps=bool(reps), l01=bool(l01),
                     stack_96r=stack_96r, exit_eg=bool(exit_eg))[2]  # fmt: skip
        if int(cfg.get("mk_no_bounds", 0) or 0):  # bounds checks off: every HBM-spec input must be pinned
            spec_hbm = _names(n_layers, tuple(taps), enter, len(capture_layers), exit_mode, reps=bool(reps),
                              l01=bool(l01), stack_96r=stack_96r, exit_eg=bool(exit_eg))[2]  # fmt: skip
            assert {n for n in ins if n in hbm} == {n for n in ins if n in spec_hbm}, (hbm, spec_hbm)
        call = with_hbm_pins(call, [3 + i for i, n in enumerate(ins) if n in hbm])
    kinds_op = jnp.asarray(kinds, i32)
    res = dict(zip(outs, call(rank.reshape(1).astype(i32), step.scal, kinds_op, *[args[n] for n in ins]), strict=True))
    trow_out = bool(int(cfg["mk_trow_out"] or 0))
    if raw_out is not None:
        raw_out["gl"] = res["gl_out"]  # [24, 128] or [24, T] (trow_out)
    gl = res["gl_out"] if trow_out else res["gl_out"][:, :t]
    if taps:  # debug (CPU checks): the last layer's intermediates into the caller's dict, same trace
        taps_out.update({n: res[f"tap_{n}"] for n in taps})
    return SegmentOut(
        y=res["y_out"],
        residual=res["res_out"],
        post=gl[0:MULT].T,
        comb=gl[MULT : MULT + MULT * MULT].reshape(MULT, MULT, t).transpose(2, 0, 1),
        pre=gl[20:24].T,
        kv=res["kv_out"] if trow_out else res["kv_out"][:, :t],
        capture=res.get("capture"),
        exit_q_lora=(res["qlr_out"] if trow_out else res["qlr_out"][:t]) if exit_layer is not None else None,
        exit_kv=(res["kvx_out"] if trow_out else res["kvx_out"][:t]) if exit_layer is not None else None,
    )
