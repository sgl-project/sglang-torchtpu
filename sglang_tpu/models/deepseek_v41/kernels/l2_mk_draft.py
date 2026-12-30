# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash Layout-2 whole-draft megakernel: all 3 DSpark stages, FP8 LM head,
and 5-step greedy Markov walk in ONE ``pallas_call`` (``grid=()``) per device.

Architecture (tpu7x 2x2x1, TP8 attention / EP4xTP2 MoE, DSpark gamma=5, block_width=5,
bs in {1, 2, 3, 4, 6, 8} -> T = 5 * bs in {5, 10, 15, 20, 30, 40}):

  Entry   Expand [T, 5120] BF16 token embeddings into the 4-stream mHC residual
          [T, 4, 5120]; Stage 0 attn_hc collapses stream 0 with input_layernorm
          (apply_pre is None) and projects attn_mix for Stage 0's attention gates.
  Stages  3 DSpark MoE stages (mtp.0..2):
    K-9   MoE->attention mHC seam (Stages 1, 2; entry expand for Stage 0) +
          separate wq_a ([5120, 1280] FP8) and wkv ([5120, 512] FP8) -> q_norm,
          kv_norm + RoPE -> kv_out[lx] (SWA pools are READ ONLY; a local writer
          after the call publishes kv_out so XLA never deep-copies pools, F-0134).
    qb    TP8 wq_b ([1280, 4096] FP8, 8 local heads) + RoPE on last 64 lanes.
    swa   Ratio-0 non-causal SWA-128 block attention (ROWS_PER_REQUEST = 5,
          [left, right) from swa_bounds & swa_meta, overlaying this step's 5 new
          KV rows from VMEM), sink softmax, PV, inverse RoPE.
    1a    wo_a BF16 ([1024, 4096] = 8.0 MiB, streamed in 2 x 4.0 MiB halves across
          ring slots 0 and 1 to honor DRAFT_PRECISION_KEYS) -> wo_b FP8 ([1024, 5120])
          -> column-streamed RS + AG folded into K-10 (attn->ffn mHC seam).
    1b    Router (128 experts, top-3 sqrtsoftplus) + TP8 shared expert (288 cols
          FP8 SwiGLU clamp 10) + EP4xTP2 local expert loop (G=32, half-intermediate
          1152, 3-slot MXFP4 ring) + 1-level mk_combine1 with empty-rank block tail
          flush (F-0236).
  Exit    Stage 2 final hc_post + mhc_combine + stages[-1].norm -> normed [T, 5120].
  Head    FP8 LM head GEMM ([T, 5120] @ [shard, 5120]^T, shard=16160), explicitly
          overlaid in VMEM onto the dead expert ring (w1r[0..1] double-buffer,
          w2r[0..1] step-major base [5, 8, 16384] f32).
  Markov  5-step greedy Markov walk: w2_slice ([shard, 256] BF16) DMA'd ONCE into
          VMEM (overlaid onto w1r[2] + mixb), active w1_full rows DMA'd per step,
          latent @ w2^T + base, in-kernel remote-DMA (max, id) exchange across 8
          ranks (rank as input, never lax.axis_index) -> drafts [bs, 5] int32.

Collective id 25 (0..21 in use in sglang_tpu, 24 used by Rung-1 markov_walk; 25 is
fresh and registered in sglang_tpu/k3_megakernel/config.py).
Single MXU API (jnp.dot / jax.lax.dot_general, F-0183); bf16(fp8) x fp8 dots (F-0135).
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

# Fresh collective ID (re-grepped across sglang_tpu/: 0..21 used in-tree, 24 in
# sibling markov_walk branch). Documented in sglang_tpu/k3_megakernel/config.py.
COLLECTIVE_ID = 25

WORLD = 8  # TP8 over the 8 TensorCores of one tpu7x 2x2x1 host
CHIPS = WORLD // 2  # EP4
HIDDEN = 5120
MULT = 4  # mHC streams
WIDTH = MULT * HIDDEN  # 20480
MIXES = MULT * (MULT + 2)  # 24
HEADS_LOCAL = 8
HEAD_DIM = 512
KA = HEADS_LOCAL * HEAD_DIM  # 4096
O_RANK = 1024
CHUNK = HIDDEN // WORLD  # 640 reduce-scatter columns per owner
Q_RANK = 1280
KV_DIM = 512
QA_N = Q_RANK + KV_DIM  # 1792
EXPERTS = 128
N_LOCAL = EXPERTS // CHIPS  # 32 local experts per EP4 rank
TOPK = 3
QB = 512
INTER_HALF = 1152
INTER_PAD = 1536
SHARED_LOCAL = 2304 // WORLD  # 288
FP8_MAX = 448.0
RENORM_EPS = 1e-20
SWIGLU_LIMIT = 10.0
HC_POST_MULT = 2.0
LANE = 128
SH13_MAIN = 2 * SHARED_LOCAL // LANE * LANE  # 512
SH13_FORMS = (2 * SHARED_LOCAL, -(-2 * SHARED_LOCAL // LANE) * LANE)  # (576, 640)
CH = HIDDEN // LANE  # 40
NORM_COLS = 256
QA_CHUNK = 256
N_WQA = Q_RANK // QA_CHUNK  # 5
N_WKV = KV_DIM // QA_CHUNK  # 2
N_QA = QA_N // QA_CHUNK  # 7
MIX_CHUNKS = 16  # [20480, 128] bf16 = [10240, 128] u32 -> 16 x [640, 128]
N_STAGES = 3
GAMMA = 5
ROWS_PER_REQUEST = 5
MAX_BS = 8
MAX_ROWS = MAX_BS * ROWS_PER_REQUEST  # 40
SWA_PAGE = 64
SWA_PAGES = 4
SWA_KEYS = SWA_PAGE * SWA_PAGES  # 256
RING_SLOTS = 3
SHARED_SLOT = 2
DEDUP_BIG = 4096.0
VMEM_CAP = 62 << 20
LOG2E = math.log2(math.e)

# LM head + Markov walk constants (overlaid onto w1r / w2r / mixb after Stage 2).
MARKOV_RANK = 256
LM_CHUNK = 1024  # vocab rows per FP8 LM head & w2 tile (256 u32 fp8 rows, 512 u32 bf16 rows)
LM_CHUNK_BF16 = 512  # vocab rows per BF16 LM head tile (256 u32 bf16 rows = 5.0 MiB in w1r[buf])
HEAD_DTYPES = ("fp8", "bf16")
MAX_SHARD = 16 * LM_CHUNK  # 16384 (DSv4.1-Flash shard = 129280 / 8 = 16160 <= 16384)
W2_IN_W1R2 = 10  # w1r[2] holds 10 x 256 = 2560 lanes -> 10 chunks of w2_v
ROWS_MK = 8  # sublane-aligned batch rows for Markov walk (bs <= MAX_BS)
W1_ALIGN = 2  # BF16 HBM tile alignment for w1_full row fetches (as embed_rows / markov_walk)
_BIG_I32 = 2**31 - 1

# Per-stage large weights streamed from HBM (serving forms, zero copy / transpose).
STAGE_BIG = (
    "attn_mix",  # [20480, 128] bf16   packed K-9 mix weight
    "wq_a",      # [5120, 1280] fp8    separate draft wq_a
    "wkv",       # [5120, 512] fp8     separate draft wkv
    "wq_b",      # [1280, 4096] fp8    8 local heads
    "swa",       # [pages, 64, 512] bf16 READ ONLY SWA pool
    "wo_a",      # [1024, 4096] bf16   BF16 grouped o-proj (DRAFT_PRECISION_KEYS)
    "wo_b",      # [1024, 5120] fp8    row-parallel o-proj
    "ffn_mix",   # [20480, 128] bf16   packed K-10 mix weight
    "gate_w",    # [128, 5120] bf16    draft router (nn.Linear form)
    "sh_w13",    # [5120, 576|640] fp8 TP8 shared expert gate|up
    "sh_w2",     # [288, 5120] fp8     TP8 shared expert down
)
STAGE_BIG_NO_SWA = tuple(n for n in STAGE_BIG if n != "swa")

# Small per-stage tensors packed into [N_STAGES + 1, SMALL_LANES] f32 slab at load.
# Row N_STAGES (= 3) holds stages[-1].norm at attn_norm's offset.
SMALL_WEIGHTS = (
    ("wq_a_s", Q_RANK),
    ("wkv_s", KV_DIM),
    ("q_norm", Q_RANK),
    ("kv_norm", KV_DIM),
    ("wq_b_s", KA),
    ("sink", HEADS_LOCAL),
    ("wo_b_s", HIDDEN),
    ("attn_scale", 3),
    ("attn_base", MIXES),
    ("attn_norm", HIDDEN),
    ("ffn_scale", 3),
    ("ffn_base", MIXES),
    ("ffn_norm", HIDDEN),
    ("gate_bias", EXPERTS),
    ("sh_s13", 2 * SHARED_LOCAL),
    ("sh_s2", HIDDEN),
)

EXPERT_TABLES = ("w1", "w2", "s1", "s2")
HEAD_BIG = ("lm_w", "mk_w2", "mk_w1_full")


def _small_layout():
    out, off = {}, 0
    for name, n in SMALL_WEIGHTS:
        out[name] = (off, n)
        off += -(-n // LANE) * LANE
    return out, off


SMALL_LAYOUT, SMALL_LANES = _small_layout()


class DraftOut(NamedTuple):
    drafts: jax.Array  # [bs, 5] int32   sampled greedy Markov draft tokens
    kv: jax.Array      # [3, T, 512] bf16 new SWA KV rows per stage for local writer


class StepOperands(NamedTuple):
    scal: jax.Array      # [size] i32      packed SMEM scalars
    cos_sin: jax.Array   # [g, 64] f32     gathered RoPE [cos | sin] rows
    inv_rope: jax.Array  # [g, 2, 128] f32 inverse-RoPE rows
    rbias: jax.Array     # [t, 128] f32    optional router choice bias (zeros in serving)
    swa_cols: int


def bs_supported(bs: int) -> bool:
    return 0 < bs <= MAX_BS


def rows_supported(rows: int) -> bool:
    return 0 < rows <= MAX_ROWS and rows % ROWS_PER_REQUEST == 0


def dims(
    rows: int,
    swa_cols: int,
    *,
    n_stages: int = N_STAGES,
    sh13_cols: int = SH13_FORMS[1],
    shard: int = 16160,
    markov_rank: int = MARKOV_RANK,
    head_dtype: str = "fp8",
) -> dict:
    """t rows (= 5 * bs); tp 8-aligned expert/DMA rows; g 16-aligned bf16 tile rows;
    rc rows per y owner block; nt requests (= bs); n_lm w2/FP8 1024-row chunks;
    n_lm_bf16 BF16 512-row chunks."""
    if head_dtype not in HEAD_DTYPES:
        raise ValueError(f"draft megakernel head_dtype must be in {HEAD_DTYPES}, got {head_dtype!r}")
    if not rows_supported(rows):
        raise ValueError(
            f"draft megakernel takes whole 5-row requests up to {MAX_ROWS} rows, got {rows}"
        )
    if shard <= 0 or shard > MAX_SHARD or shard % 32 != 0:
        raise ValueError(
            f"draft megakernel requires 0 < shard <= {MAX_SHARD} divisible by 32, got {shard}"
        )
    if markov_rank != MARKOV_RANK:
        raise ValueError(f"draft megakernel requires markov_rank={MARKOV_RANK}, got {markov_rank}")
    tp = -(-rows // 8) * 8
    g = -(-rows // 16) * 16
    nt = rows // ROWS_PER_REQUEST
    n_lm = pl.cdiv(shard, LM_CHUNK)
    n_lm_bf16 = pl.cdiv(shard, LM_CHUNK_BF16)
    return dict(
        t=rows,
        tp=tp,
        g=g,
        rc=tp // WORLD,
        blk=(tp // WORLD) * CH,
        nt=nt,
        L=n_stages,
        C=swa_cols,
        slots=RING_SLOTS,
        sh13=sh13_cols,
        shard=shard,
        n_lm=n_lm,
        n_lm_bf16=n_lm_bf16,
        head_dtype=head_dtype,
        markov_rank=markov_rank,
    )


def _scalar_layout(d) -> dict:
    """Offsets in the packed per-step SMEM i32 operand:
    positions [t], starts [nt + 1], swa_meta [nt * (2 + C)], swa_bounds [nt * 2],
    prev [nt], live [1]."""
    t, nt, c = d["t"], d["nt"], d["C"]
    pos = 0
    st = pos + t
    meta = st + nt + 1
    bnd = meta + nt * (2 + c)
    prev = bnd + nt * 2
    live = prev + nt
    return dict(pos=pos, st=st, meta=meta, bnd=bnd, prev=prev, live=live, size=live + 1)


def _ring_dims():
    # Pure-Python constants mirroring fused_moe_v2.{host,kernel} so vmem_budget()
    # runs on CPU hosts without torch_tpu (PACK4=8, FP4_OUTPUT_CHUNK=256, 8-row scale pad).
    pack4 = 8
    fp4_output_chunk = 256
    ring_half = -(-INTER_HALF // fp4_output_chunk) * fp4_output_chunk  # 1280

    def _srows(k: int) -> int:
        return -(-(k // QB) // 8) * 8

    return dict(
        ring_half=ring_half,
        k_rows=HIDDEN // pack4,       # 640 u32 rows
        w2_rows=INTER_HALF // pack4,  # 144 u32 rows
        s1_rows=_srows(HIDDEN),       # 16
        s2_rows=_srows(INTER_PAD),    # 8
        nb1=HIDDEN // QB,             # 10
        nb2=-(-INTER_HALF // QB),     # 3
    )


def _scratch(d):
    """[(name, scratch spec)] in call order (budget: vmem_budget)."""
    rd = _ring_dims()
    tp, g, blk, nt = d["tp"], d["g"], d["blk"], d["nt"]
    f32, bf16, i32, u32 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint32
    V, S, D = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    return [
        # ---- mHC state carried across the 3 stages
        ("res", V((g, WIDTH), bf16)),
        ("gl", V((MIXES, LANE), f32)),
        ("ynat", V((g, HIDDEN), f32)),
        ("rmix", V((MULT, g, HIDDEN), f32)),
        ("val", V((g, HIDDEN), bf16)),
        ("mh", V((MIXES, LANE), f32)),
        ("sqh", V((1, LANE), f32)),
        # ---- K-9 epilogue, qb, ratio-0 SWA attention (no main KV buffers!)
        ("qy", V((g, QA_N), bf16)),
        ("qlr", V((g, Q_RANK), bf16)),
        ("kvr", V((g, KV_DIM), bf16)),
        ("q3", V((HEAD_DIM // LANE, g * HEADS_LOCAL, LANE), f32)),
        ("swin", V((2, SWA_PAGES, SWA_PAGE, HEAD_DIM), bf16)),
        # ---- 1a (o-proj RS + AG + K-10; tp is 8-aligned / even BF16 rows)
        ("part_g", V((g, CHUNK), bf16)),
        ("send_t", V((WORLD, tp, CHUNK), bf16)),
        ("rs_pad", V((WORLD, tp, CHUNK), bf16)),
        ("xg", V((tp, HIDDEN), bf16)),
        ("xpad", V((g, CHUNK), bf16)),
        ("rsq_s", V((WORLD, g, LANE), f32)),
        ("vsq_s", V((WORLD, g, LANE), f32)),
        ("proj_s", V((WORLD, g, LANE), f32)),
        # ---- 1b (router, vector dedup, 3-slot expert ring, mk_combine1)
        ("xs", V((tp, HIDDEN), bf16)),
        ("sc_v", V((tp, EXPERTS), f32)),
        ("ch_v", V((tp, EXPERTS), f32)),
        ("wk_v", V((tp, TOPK), f32)),
        ("ik_v", V((tp, TOPK), i32)),
        ("own", S((WORLD,), i32)),
        ("blk_end", S((WORLD,), i32)),
        ("dv_meta", V((8, LANE), i32)),
        ("dv_meta_s", S((8, LANE), i32)),
        ("dv_w", V((tp, LANE), f32)),
        # 3-slot expert weight ring + mixb: explicitly overlaid AFTER Stage 2 by:
        #   w1r[0..1]     <- FP8 LM head double-buffer (2 x 5.0 MiB)
        #   w1r[2] + mixb <- Markov w2_v [16384, 256] bf16 (8.0 MiB)
        #   w2r[0..1]     <- step-major LM base [5, 8, 16384] f32 (2.5 MiB)
        ("w1r", V((d["slots"], rd["k_rows"], 2 * rd["ring_half"]), u32)),
        ("w2r", V((d["slots"], rd["w2_rows"], HIDDEN), u32)),
        ("s1r", V((d["slots"], rd["s1_rows"], 2 * rd["ring_half"]), f32)),
        ("s2r", V((d["slots"], rd["s2_rows"], HIDDEN), f32)),
        ("mixb", V((WIDTH // 2 // MIX_CHUNKS, MIX_CHUNKS * LANE), u32)),
        ("shw13t", V((2, HIDDEN // 2 // 4, d["sh13"] - SH13_MAIN), u32)),
        ("acc", V((tp, HIDDEN), f32)),
        ("sh_o", V((tp, HIDDEN), f32)),
        ("c1_st", V((WORLD - 1, blk, LANE), f32)),
        ("c1_rx", V((WORLD, blk, LANE), f32)),
        ("agb", V((WORLD, blk, LANE), bf16)),
        ("yst", V((tp * CH, LANE), f32)),
        # ---- Markov walk compact scratch (w2_v, lm_w, base live in the overlaid ring)
        ("mk_rows_v", V((ROWS_MK, W1_ALIGN, MARKOV_RANK), bf16)),
        ("mk_send_v", V((GAMMA, 2, ROWS_MK, LANE), i32)),
        ("mk_recv_v", V((GAMMA, WORLD, 2, ROWS_MK, LANE), i32)),
        ("mk_ids_v", V((ROWS_MK, LANE), i32)),
        ("mk_ids_s", S((ROWS_MK, LANE), i32)),
        # ---- DMA semaphores (every semaphore waited before reuse)
        ("sem_qa", D((2, N_QA))),
        ("sem_mix", D((MIX_CHUNKS,))),
        ("sem_wqb", D((2,))),
        ("sem_gate", D((1,))),
        ("sem_sh", D((3,))),
        ("sem_woa", D((2,))),
        ("sem_wob", D((WORLD,))),
        ("sem_pg", D((2, SWA_PAGES))),
        ("rsem", D((d["slots"], 4))),
        ("lsem", D((1,))),
        ("rs_send", D((WORLD,))),
        ("rs_recv", D((WORLD,))),
        ("ag_send", D((WORLD,))),
        ("ag_recv", D((WORLD,))),
        ("c1_ss", D((WORLD - 1,))),
        ("c1_rs", D((WORLD,))),
        ("c1_sg", D((WORLD,))),
        ("c1_rg", D((WORLD,))),
        ("sem_w2", D((d["n_lm"],))),
        ("sem_lm", D((2, 8))),
        ("sem_mk_row", D((nt,))),
        ("sem_mk_ids", D((1,))),
        ("sem_mk_send", D((GAMMA, WORLD))),
        ("sem_mk_recv", D((GAMMA, WORLD))),
    ]


def _padded_bytes(shape, itemsize) -> int:
    """Tile-padded VMEM bytes: (sublane, 128-lane) tiles."""
    shape = tuple(int(x) for x in shape) or (1,)
    lanes = -(-shape[-1] // 128) * 128
    sub = 8 * max(1, 4 // itemsize)
    rows = -(-(shape[-2] if len(shape) > 1 else 1) // sub) * sub
    lead = math.prod(shape[:-2]) if len(shape) > 2 else 1
    return lead * rows * lanes * itemsize


def _io_vmem(d) -> dict:
    """VMEM-resident operands (inputs & outputs Pallas places in VMEM)."""
    t, g, n_stages, n_lm = d["t"], d["g"], d["L"], d["n_lm"]
    io = {
        "embeds": _padded_bytes((g, HIDDEN), 2),
        "cos_sin": _padded_bytes((g, 64), 4),
        "inv_rope": _padded_bytes((g, 2, LANE), 4),
        "rbias": _padded_bytes((t, EXPERTS), 4),
        "slab": _padded_bytes((n_stages + 1, SMALL_LANES), 4),
        "drafts_out": _padded_bytes((ROWS_MK, LANE), 4),
        "kv_out": n_stages * _padded_bytes((g, KV_DIM), 2),
    }
    if d["head_dtype"] == "fp8":
        io["lm_scale"] = _padded_bytes((n_lm, LM_CHUNK), 4)
    return io


def vmem_budget(
    bs: int,
    swa_cols: int = 4,
    *,
    n_stages: int = N_STAGES,
    sh13_cols: int = SH13_FORMS[1],
    shard: int = 16160,
    head_dtype: str = "fp8",
) -> dict:
    """Declared VMEM per device (tile-padded scratch + VMEM operands), SMEM bytes,
    and the scoped VMEM limit."""
    d = dims(
        bs * ROWS_PER_REQUEST,
        swa_cols,
        n_stages=n_stages,
        sh13_cols=sh13_cols,
        shard=shard,
        head_dtype=head_dtype,
    )
    scratch, smem, n_sems = {}, 0, 0
    for name, spec_ in _scratch(d):
        space = str(spec_.memory_space)
        if space == "vmem":
            scratch[name] = _padded_bytes(spec_.shape, jnp.dtype(spec_.dtype).itemsize)
        elif space == "smem":
            smem += math.prod(spec_.shape) * 4
        else:
            n_sems += math.prod(spec_.shape)
    io = _io_vmem(d)
    declared = sum(scratch.values()) + sum(io.values())
    smem += (_scalar_layout(d)["size"] + 1) * 4  # scal + rank
    ring = sum(v for k, v in scratch.items() if k in ("w1r", "w2r", "s1r", "s2r", "mixb"))
    markov = sum(v for k, v in scratch.items() if k.startswith("mk_"))
    limit = min(declared + (12 << 20), VMEM_CAP)
    return dict(
        bs=bs,
        rows=d["t"],
        declared=declared,
        ring=ring,
        markov_extra=markov,
        scratch=scratch,
        io=io,
        smem=smem,
        n_sems=n_sems,
        limit=limit,
    )


def _bf16r(v):
    return v.astype(jnp.bfloat16).astype(jnp.float32)


def _owner(me, j):
    """Owner rank of y block position j in rank `me`'s close order."""
    chip, core = me // 2, me % 2
    if j < 3:
        return 2 * ((chip + j + 1) % CHIPS) + (1 - core)
    if j == 3:
        return me + 1 - 2 * core
    if j < 7:
        return 2 * ((chip + j - 3) % CHIPS) + core
    return me


def dedup_vectors(local, ok, wsel, own_v, rc):
    """Vectorized expert dedup in owner-block close order (adapted for N_LOCAL=32, TOPK=3)."""
    f32, i32 = jnp.float32, jnp.int32
    tp = local.shape[0]
    rows_c = jax.lax.broadcasted_iota(i32, (tp, 1), 0)
    base = jnp.zeros((tp, 1), i32)
    for o in range(WORLD):
        jo = jnp.int32(0)
        for j in range(WORLD):
            jo = jnp.where(own_v[j] == o, jnp.int32(j), jo)
        in_blk = (rows_c >= o * rc) & (rows_c < (o + 1) * rc)
        base = jnp.where(in_blk, jo * (rc * TOPK) + (rows_c - o * rc) * TOPK, base)
    base = base.astype(f32)
    k3 = jax.lax.broadcasted_iota(i32, (tp, TOPK), 1)
    idf = jnp.where(ok, local, -1).astype(f32)
    wf = jnp.where(ok, wsel, 0.0)
    lane_e = jax.lax.broadcasted_iota(i32, (tp, LANE), 1).astype(f32)
    first = jnp.full((tp, LANE), DEDUP_BIG, f32)
    w = jnp.zeros((tp, LANE), f32)
    for k in range(TOPK):
        idk = jnp.sum(jnp.where(k3 == k, idf, 0.0), axis=1, keepdims=True)
        wk = jnp.sum(jnp.where(k3 == k, wf, 0.0), axis=1, keepdims=True)
        hit = lane_e == idk
        first = jnp.minimum(first, jnp.where(hit, base + float(k), DEDUP_BIG))
        w = w + jnp.where(hit, wk, 0.0)
    first_row = jnp.min(first, axis=0, keepdims=True)  # [1, 128]
    first_col = first_row.T  # [128, 1]
    rank_col = jnp.sum(jnp.where(first_row < first_col, 1.0, 0.0), axis=1, keepdims=True)
    rank_col = jnp.where(first_col < DEDUP_BIG, rank_col, -1.0)
    sq_e = jax.lax.broadcasted_iota(i32, (LANE, LANE), 0).astype(f32)
    sq_n = jax.lax.broadcasted_iota(i32, (LANE, LANE), 1).astype(f32)
    lid_row = jnp.sum(jnp.where(rank_col == sq_n, sq_e, 0.0), axis=0, keepdims=True)
    ends = (jax.lax.broadcasted_iota(i32, (1, LANE), 1).astype(f32) + 1.0) * float(rc * TOPK)
    be_row = jnp.sum(jnp.where(first_col < ends, 1.0, 0.0), axis=0, keepdims=True)
    n_u_row = jnp.sum(jnp.where(first_row < DEDUP_BIG, 1.0, 0.0), axis=1, keepdims=True)
    sub8 = jax.lax.broadcasted_iota(i32, (8, LANE), 0)
    meta = jnp.where(sub8 == 0, lid_row, jnp.where(sub8 == 1, be_row, n_u_row)).astype(i32)
    return w, meta


def _names(n_stages: int, head_dtype: str = "fp8"):
    """(inputs after the two scalar-prefetch operands, outputs, HBM operand set)."""
    ins = ["embeds", "cos_sin", "inv_rope", "rbias", "slab"]
    if head_dtype == "fp8":
        ins.append("lm_scale")
    ins += [f"{name}{li}" for li in range(n_stages) for name in STAGE_BIG]
    ins += list(EXPERT_TABLES) + list(HEAD_BIG)
    outs = ["drafts_out", "kv_out"]
    hbm = {*EXPERT_TABLES, *HEAD_BIG}
    hbm |= {f"{name}{li}" for li in range(n_stages) for name in STAGE_BIG}
    return ins, outs, hbm


def _make_kernel(
    d,
    *,
    eps: Mapping[str, float | int],
    sm_scale: float,
    routed_scale: float,
    swa_overlay: bool,
    expert_stride: int,
    vocab: int,
    strided: bool = True,
):
    from sglang_tpu.dsv4.rope import _cos_sin_lanes, _rotate_gptj
    from sglang_tpu.kernels.router_topk import _topk_kernel
    from sglang_tpu.models.deepseek_v41.fused_ep import ACT_FN
    from sglang_tpu.models.deepseek_v41.kernels.qa_chain import _finish
    from sglang_tpu.moe.pallas.fused_moe_v2.host import FP4, FP8, PACK4
    from sglang_tpu.moe.pallas.fused_moe_v2.kernel import expert_ffn_blockscale, rowquant_fp8

    rd = _ring_dims()
    t, tp, g, rc, blk, nt, n_stages, n_cols = (
        d[k] for k in ("t", "tp", "g", "rc", "blk", "nt", "L", "C")
    )
    shard, n_lm = d["shard"], d["n_lm"]
    head_dtype = d["head_dtype"]
    is_bf16_head = head_dtype == "bf16"
    n_lm_head = d["n_lm_bf16"] if is_bf16_head else n_lm
    lm_chunk_rows = LM_CHUNK_BF16 if is_bf16_head else LM_CHUNK
    lm_u32_rows = LM_CHUNK_BF16 // 2 if is_bf16_head else LM_CHUNK // 4  # 256 u32 rows in both modes
    slots = d["slots"]
    depth = RING_SLOTS
    early_slabs = min(depth, SHARED_SLOT)  # 2 (shared_after_dedup)
    last_lm_rows = shard - (n_lm - 1) * LM_CHUNK
    last_lm_u32_fp8 = last_lm_rows // 4
    last_lm_u32_bf16 = last_lm_rows // 2
    assert last_lm_u32_fp8 % 8 == 0 and last_lm_u32_bf16 % 8 == 0, last_lm_rows
    last_lm_head_rows = shard - (n_lm_head - 1) * lm_chunk_rows
    last_lm_head_u32 = last_lm_head_rows // (2 if is_bf16_head else 4)
    assert last_lm_head_u32 % 8 == 0, last_lm_head_rows

    rms_eps = float(eps["rms_eps"])
    hc_eps = float(eps["hc_eps"])
    sinkhorn = int(eps["sinkhorn"])
    norm_eps = float(eps["norm_eps"])
    qa_eps = float(eps["qa_eps"])
    final_norm_eps = float(eps.get("final_norm_eps", norm_eps))

    sl = _scalar_layout(d)
    ins, outs, _ = _names(n_stages, head_dtype=head_dtype)
    sc_names = [name for name, _ in _scratch(d)]

    def kernel(rank_ref, scal_ref, *refs):
        f32, bf16, i32, u32, fp8 = (
            jnp.float32,
            jnp.bfloat16,
            jnp.int32,
            jnp.uint32,
            jnp.float8_e4m3fn,
        )
        R = dict(zip(ins + outs + sc_names, refs, strict=True))
        me = rank_ref[0]
        chip = me // 2
        mate = me + 1 - 2 * (me % 2)
        mesh_id = pl.DeviceIdType.MESH
        barrier = pltpu.get_barrier_semaphore()
        res, gl, ynat, rmix, val = (R[k] for k in ("res", "gl", "ynat", "rmix", "val"))
        w1r, w2r, s1r, s2r, slab = (R[k] for k in ("w1r", "w2r", "s1r", "s2r", "slab"))

        def sc(name, i):
            return scal_ref[sl[name] + i]

        def peer(k):
            return jax.lax.rem(me + k, WORLD)

        def u32v(ref):
            return ref if ref.dtype == u32 else ref.bitcast(u32)

        def big(name, li):
            return R[f"{name}{li}"]

        def slab_row(li: int, cols):
            return slab[pl.ds(li, 1), cols]

        class _Row:
            def __init__(self, v):
                self.v = v

            def __getitem__(self, idx):
                assert idx is Ellipsis
                return self.v

        def small(li: int, name: str, lanes=None):
            off, n = SMALL_LAYOUT[name]
            return _Row(slab_row(li, pl.ds(off, n if lanes is None else lanes)))

        def small_col(li: int, name: str, n: int):
            return small(li, name, LANE)[...].T[:n]

        def wait(cps):
            for cp in cps:
                cp.wait()

        # ---------------------------------------------------------------- weight DMAs
        def cp_qa(li: int, s: int, c: int):
            if c < N_WQA:
                src = u32v(big("wq_a", li)).at[pl.ds(s * 640, 640), pl.ds(c * QA_CHUNK, QA_CHUNK)]
            else:
                src = u32v(big("wkv", li)).at[
                    pl.ds(s * 640, 640), pl.ds((c - N_WQA) * QA_CHUNK, QA_CHUNK)
                ]
            return pltpu.make_async_copy(
                src, w1r.at[s, :, pl.ds(c * QA_CHUNK, QA_CHUNK)], R["sem_qa"].at[s, c]
            )

        def cp_mix(li: int, name: str, k: int):
            mrows = 640
            src = u32v(big(name, li)).at[pl.ds(k * mrows, mrows), :]
            return pltpu.make_async_copy(
                src, R["mixb"].at[:, pl.ds(k * LANE, LANE)], R["sem_mix"].at[k]
            )

        def cp_wqb(li: int, h: int):
            src = u32v(big("wq_b", li)).at[:, pl.ds(h * 2048, 2048)]
            return pltpu.make_async_copy(
                src, w1r.at[2, pl.ds(h * 320, 320), pl.ds(0, 2048)], R["sem_wqb"].at[h]
            )

        def cp_gate(li: int):
            # Serving nn.Linear form: [128, 5120] bf16 -> [64, 5120] u32 (1 piece in w2r[0]).
            src = u32v(big("gate_w", li))
            dst = w2r.at[0, pl.ds(0, 64), :]
            return pltpu.make_async_copy(src, dst, R["sem_gate"].at[0])

        def cp_shw2(li: int):
            return pltpu.make_async_copy(
                u32v(big("sh_w2", li)),
                w2r.at[2, pl.ds(0, SHARED_LOCAL // 4), :],
                R["sem_sh"].at[0],
            )

        def cp_shw13(li: int, h: int):
            src = u32v(big("sh_w13", li)).at[pl.ds(h * 640, 640)]
            tail = d["sh13"] - SH13_MAIN
            return [
                pltpu.make_async_copy(
                    src.at[:, pl.ds(0, SH13_MAIN)],
                    w1r.at[2, :, pl.ds(h * 640, SH13_MAIN)],
                    R["sem_sh"].at[1 + h],
                ),
                pltpu.make_async_copy(
                    src.at[:, pl.ds(SH13_MAIN, tail)],
                    R["shw13t"].at[h],
                    R["sem_sh"].at[1 + h],
                ),
            ]

        def cp_woa(li: int, h_half: int):
            # wo_a is BF16 [1024, 4096] -> [512, 4096] u32; split into 2 x [512, 2048] u32
            # (4.0 MiB each) into w1r[0] and w1r[1] (DRAFT_PRECISION_KEYS: stays BF16).
            src = u32v(big("wo_a", li)).at[:, pl.ds(h_half * 2048, 2048)]
            dst = w1r.at[h_half, pl.ds(0, 512), pl.ds(0, 2048)]
            return pltpu.make_async_copy(src, dst, R["sem_woa"].at[h_half])

        wob_order = list(range(1, WORLD)) + [0]

        def cp_wob(li: int, j: int):
            # wo_b [1024, 5120] fp8 -> [256, 5120] u32; 8 owner chunks [256, 640] into w1r[2].
            k = wob_order[j]
            src = u32v(big("wo_b", li)).at[:, pl.ds(pl.multiple_of(peer(k) * CHUNK, LANE), CHUNK)]
            dst = w1r.at[2, pl.ds((j % 2) * 256, 256), pl.ds((j // 2) * CHUNK, CHUNK)]
            return pltpu.make_async_copy(src, dst, R["sem_wob"].at[j])

        def issue_first_column(li: int):
            cps = (
                [cp_qa(li, s, c) for s in range(2) for c in range(N_QA)]
                + [cp_mix(li, "attn_mix", k) for k in range(MIX_CHUNKS)]
                + [cp_wqb(li, 0), cp_wqb(li, 1), cp_shw2(li), cp_gate(li)]
            )
            for cp in cps:
                cp.start()

        # ---------------------------------------------------------------- attention DMAs
        def tile_scalars(k):
            """Non-causal ratio-0 SWA window for 5-row draft request k (csa2.py:137-141)."""
            pos0 = sc("pos", k * ROWS_PER_REQUEST)
            uniform = (sc("st", k) == k * ROWS_PER_REQUEST) & (
                sc("st", k + 1) == (k + 1) * ROWS_PER_REQUEST
            )
            left_raw = sc("bnd", 2 * k)
            right_raw = sc("bnd", 2 * k + 1)
            anchor = left_raw // SWA_PAGE * SWA_PAGE
            left = jnp.maximum(left_raw, sc("meta", k * (2 + n_cols) + 1))
            right = jnp.where(uniform, right_raw, left)
            return pos0, left, right, anchor, uniform

        def cp_pages(li: int, k, bank):
            _, _, _, anchor, _ = tile_scalars(k)
            base = sc("meta", k * (2 + n_cols))
            pool = big("swa", li)
            cps = []
            for p in range(SWA_PAGES):
                column = jnp.clip((anchor + p * SWA_PAGE - base) // SWA_PAGE, 0, n_cols - 1)
                phys = jnp.clip(sc("meta", k * (2 + n_cols) + 2 + column), 0, pool.shape[0] - 1)
                cps.append(
                    pltpu.make_async_copy(
                        pool.at[phys], R["swin"].at[bank, p], R["sem_pg"].at[bank, p]
                    )
                )
            return cps

        def wait_pages(bank):
            pool = big("swa", 0)
            for p in range(SWA_PAGES):
                pltpu.make_async_copy(
                    pool.at[0], R["swin"].at[bank, p], R["sem_pg"].at[bank, p]
                ).wait()

        # ---------------------------------------------------------------- shared math
        def gate_cols():
            col = [gl[pl.ds(r, 1), pl.ds(0, g)].T for r in range(MIXES)]
            return (
                col[0:MULT],
                [[col[MULT + MULT * i + j] for j in range(MULT)] for i in range(MULT)],
                col[20:24],
            )

        def compute_rmix():
            _, comb_c, _ = gate_cols()
            for ec in range(HIDDEN // NORM_COLS):
                cs = pl.ds(ec * NORM_COLS, NORM_COLS)
                rv = [
                    res[:, pl.ds(i * HIDDEN + ec * NORM_COLS, NORM_COLS)].astype(f32)
                    for i in range(MULT)
                ]
                for j in range(MULT):
                    acc = comb_c[0][j] * rv[0]
                    for i in range(1, MULT):
                        acc = acc + comb_c[i][j] * rv[i]
                    rmix[j, :, cs] = acc

        def write_gates(proj, sq, li: int, scale_name: str, base_name: str):
            pt = proj.T  # [128, g]
            R["mh"][...] = jnp.zeros((MIXES, LANE), f32)
            R["mh"][:, pl.ds(0, g)] = (
                pt[0:MIXES] + pt[MIXES : 2 * MIXES] + pt[2 * MIXES : 3 * MIXES]
            )
            R["sqh"][...] = jnp.zeros((1, LANE), f32)
            R["sqh"][:, pl.ds(0, g)] = sq.T
            m = MULT
            mixed = R["mh"][...] * jax.lax.rsqrt(R["sqh"][...] / (m * HIDDEN) + rms_eps)
            scales = small_col(li, scale_name, 3)
            bias = small_col(li, base_name, MIXES)
            pre_mix = jax.nn.sigmoid(mixed[:m, :] * scales[:1, :] + bias[:m, :]) + hc_eps
            post_mix = (
                jax.nn.sigmoid(mixed[m : 2 * m, :] * scales[1:2, :] + bias[m : 2 * m, :])
                * HC_POST_MULT
            )
            comb_logits = (mixed[2 * m :, :] * scales[2:3, :] + bias[2 * m :, :]).reshape(
                m, m, LANE
            )
            comb_mix = jax.nn.softmax(comb_logits, axis=1) + hc_eps
            comb_mix = comb_mix / (jnp.sum(comb_mix, axis=0, keepdims=True) + hc_eps)
            for _ in range(sinkhorn - 1):
                comb_mix = comb_mix / (jnp.sum(comb_mix, axis=1, keepdims=True) + hc_eps)
                comb_mix = comb_mix / (jnp.sum(comb_mix, axis=0, keepdims=True) + hc_eps)
            gl[pl.ds(0, m), :] = post_mix
            for i in range(m):
                gl[pl.ds(m + m * i, m), :] = comb_mix[i]
            gl[pl.ds(20, m), :] = pre_mix

        def value_norm(sq_val, li: int, norm_name: str, eps_val: float = norm_eps):
            inv = jax.lax.rsqrt(sq_val / HIDDEN + eps_val)
            off, _ = SMALL_LAYOUT[norm_name]
            for cb in range(HIDDEN // NORM_COLS):
                cs = pl.ds(cb * NORM_COLS, NORM_COLS)
                w = slab_row(li, pl.ds(off + cb * NORM_COLS, NORM_COLS))
                val[:, cs] = (val[:, cs].astype(f32) * inv * w).astype(bf16)

        def fp8_rows(x):
            """Per-row FP8 activation as bf16(fp8 codes) + f32 scale (exact on MXU, F-0135)."""
            xsc = jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True) / FP8_MAX, 1e-12)
            return (x / xsc).astype(fp8).astype(bf16), xsc

        def blocks_load(src, rows):
            return jnp.concatenate([src[j, rows, :] for j in range(src.shape[0])], axis=1)

        def blocks_store(dst, rows, v):
            for j in range(dst.shape[0]):
                dst[j, rows, :] = v[:, j * LANE : (j + 1) * LANE]

        def heads_store(dst, h, v):
            if strided:
                blocks_store(dst, pl.ds(h, g, stride=HEADS_LOCAL), v)
            else:
                for r in range(g):
                    blocks_store(dst, pl.ds(r * HEADS_LOCAL + h, 1), v[r : r + 1])

        def heads_load(src, h):
            if strided:
                return blocks_load(src, pl.ds(h, g, stride=HEADS_LOCAL))
            return jnp.concatenate(
                [blocks_load(src, pl.ds(r * HEADS_LOCAL + h, 1)) for r in range(g)], axis=0
            )

        # ---------------------------------------------------------------- 1-level MoE combine
        c1_st, c1_rx, c1_ss, c1_rs, c1_sg, c1_rg = (
            R[k] for k in ("c1_st", "c1_rx", "c1_ss", "c1_rs", "c1_sg", "c1_rg")
        )

        def c1_live(o):
            return o * rc < t

        def c1_send(j):
            return pltpu.make_async_remote_copy(
                c1_st.at[j],
                c1_rx.at[me],
                c1_ss.at[j],
                c1_rs.at[me],
                device_id=(R["own"][j],),
                device_id_type=mesh_id,
            )

        def c1_recv(s):
            return pltpu.make_async_remote_copy(
                c1_st.at[0],
                c1_rx.at[s],
                c1_ss.at[0],
                c1_rs.at[s],
                device_id=(mate,),
                device_id_type=mesh_id,
            )

        def c1_gather(k):
            return pltpu.make_async_remote_copy(
                R["agb"].at[me],
                R["agb"].at[me],
                c1_sg.at[k],
                c1_rg.at[me],
                device_id=(peer(k),),
                device_id_type=mesh_id,
            )

        def c1_gathered(o):
            return pltpu.make_async_remote_copy(
                R["agb"].at[o],
                R["agb"].at[o],
                c1_sg.at[0],
                c1_rg.at[o],
                device_id=(mate,),
                device_id_type=mesh_id,
            )

        def c1_wait_sends():
            for j in range(WORLD - 1):
                pl.when(c1_live(R["own"][j]))(lambda j=j: c1_send(j).wait_send())

            @pl.when(c1_live(me))
            def _():
                for k in range(1, WORLD):
                    c1_gather(k).wait_send()

        # ---------------------------------------------------------------- Post-Stage-2 overlay DMAs
        def cp_w2_chunk(c: int):
            rows_u32 = last_lm_u32_bf16 if c == n_lm - 1 else LM_CHUNK // 2
            src = u32v(R["mk_w2"]).at[pl.ds(c * (LM_CHUNK // 2), rows_u32), :]
            if c < W2_IN_W1R2:
                dst = w1r.at[2, pl.ds(0, rows_u32), pl.ds(c * MARKOV_RANK, MARKOV_RANK)]
            else:
                dst = R["mixb"].at[
                    pl.ds(0, rows_u32), pl.ds((c - W2_IN_W1R2) * MARKOV_RANK, MARKOV_RANK)
                ]
            return pltpu.make_async_copy(src, dst, R["sem_w2"].at[c])

        def cp_lm_chunk(c: int, buf: int):
            total_u32 = last_lm_head_u32 if c == n_lm_head - 1 else lm_u32_rows
            row0 = c * lm_u32_rows
            lm_u = u32v(R["lm_w"])
            if is_bf16_head:
                cps = []
                strip = 64
                for r_idx in range(4):
                    off = r_idx * strip
                    rem = min(strip, total_u32 - off)
                    if rem <= 0:
                        break
                    cps.append(
                        pltpu.make_async_copy(
                            lm_u.at[pl.ds(row0 + off, rem), pl.ds(0, HIDDEN // 2)],
                            w1r.at[buf, pl.ds(off, rem), :],
                            R["sem_lm"].at[buf, 2 * r_idx],
                        )
                    )
                    cps.append(
                        pltpu.make_async_copy(
                            lm_u.at[pl.ds(row0 + off, rem), pl.ds(HIDDEN // 2, HIDDEN // 2)],
                            w1r.at[buf, pl.ds(lm_u32_rows + off, rem), :],
                            R["sem_lm"].at[buf, 2 * r_idx + 1],
                        )
                    )
                return cps
            return (
                pltpu.make_async_copy(
                    lm_u.at[pl.ds(row0, total_u32), pl.ds(0, HIDDEN // 2)],
                    w1r.at[buf, pl.ds(0, total_u32), :],
                    R["sem_lm"].at[buf, 0],
                ),
                pltpu.make_async_copy(
                    lm_u.at[pl.ds(row0, total_u32), pl.ds(HIDDEN // 2, HIDDEN // 2)],
                    w1r.at[buf, pl.ds(lm_u32_rows, total_u32), :],
                    R["sem_lm"].at[buf, 1],
                ),
            )

        # ================================================================ Entry
        # One entry barrier for the entire call: signal 7 peers now, wait before the
        # first remote write (Stage 0 oproj RS) so arrival skew hides under Stage 0.
        for k in range(1, WORLD):
            pl.semaphore_signal(barrier, 1, device_id=(peer(k),), device_id_type=mesh_id)
        issue_first_column(0)
        if g > t:
            ynat[pl.ds(t, g - t), :] = jnp.zeros((g - t, HIDDEN), f32)
            blocks_store(
                R["q3"],
                pl.ds(t * HEADS_LOCAL, (g - t) * HEADS_LOCAL),
                jnp.zeros(((g - t) * HEADS_LOCAL, HEAD_DIM), f32),
            )

        # ================================================================ Stage helpers
        def k9(li: int):
            if li == 0:
                # Stage 0 entry: expand [g, 5120] embeds -> [g, 4*5120] residual,
                # collapse stream 0 (apply_pre is None -> input_layernorm(embeds)).
                vsq = jnp.zeros((g, LANE), f32)
                for ec in range(HIDDEN // NORM_COLS):
                    cs = pl.ds(ec * NORM_COLS, NORM_COLS)
                    eb = R["embeds"][:, cs]
                    for j in range(MULT):
                        res[:, pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)] = eb
                    val[:, cs] = eb
                    ef = eb.astype(f32)
                    for k in range(NORM_COLS // LANE):
                        q = ef[:, k * LANE : (k + 1) * LANE]
                        vsq = vsq + q * q
                sq_val = jnp.sum(vsq, axis=1, keepdims=True)
                sq_res = sq_val * float(MULT)
            else:
                post_c, _, pre_c = gate_cols()
                rsq = jnp.zeros((g, LANE), f32)
                vsq = jnp.zeros((g, LANE), f32)
                for ec in range(HIDDEN // NORM_COLS):
                    cs = pl.ds(ec * NORM_COLS, NORM_COLS)
                    yv = ynat[:, cs]
                    news = []
                    for j in range(MULT):
                        nbf = (post_c[j] * yv + rmix[j, :, cs]).astype(bf16)
                        res[:, pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)] = nbf
                        nf = nbf.astype(f32)
                        for k in range(NORM_COLS // LANE):
                            q = nf[:, k * LANE : (k + 1) * LANE]
                            rsq = rsq + q * q
                        news.append(nf)
                    v = functools.reduce(
                        jnp.add, [pre_c[j] * news[j] for j in range(MULT)]
                    ).astype(bf16)
                    val[:, cs] = v
                    vf = v.astype(f32)
                    for k in range(NORM_COLS // LANE):
                        q = vf[:, k * LANE : (k + 1) * LANE]
                        vsq = vsq + q * q
                sq_res = jnp.sum(rsq, axis=1, keepdims=True)
                sq_val = jnp.sum(vsq, axis=1, keepdims=True)
            value_norm(sq_val, li, "attn_norm")

            # wq_a (chunks 0..4) + wkv (chunks 5..6) from ring slots 0 / 1.
            x_q, x_scale = fp8_rows(val[...].astype(f32))
            half = HIDDEN // 2
            wqa_off, _ = SMALL_LAYOUT["wq_a_s"]
            wkv_off, _ = SMALL_LAYOUT["wkv_s"]
            wait([cp_qa(li, s, c) for s in range(2) for c in range(N_QA)])
            for c in range(N_QA):
                cols = pl.ds(c * QA_CHUNK, QA_CHUNK)
                acc = None
                for s in range(2):
                    w = pltpu.bitcast(w1r[s, :, cols], fp8)
                    part = jax.lax.dot_general(
                        x_q[:, s * half : (s + 1) * half],
                        w,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=f32,
                    )
                    acc = part if acc is None else acc + part
                if c < N_WQA:
                    qs = slab_row(li, pl.ds(wqa_off + c * QA_CHUNK, QA_CHUNK))
                else:
                    qs = slab_row(li, pl.ds(wkv_off + (c - N_WQA) * QA_CHUNK, QA_CHUNK))
                R["qy"][:, cols] = (acc * x_scale * qs).astype(bf16)

            # Slots 0 & 1 are free: immediately stream BF16 wo_a in 2 halves!
            cp_woa(li, 0).start()
            cp_woa(li, 1).start()

            _finish(
                R["qy"],
                small(li, "q_norm"),
                small(li, "kv_norm"),
                R["cos_sin"],
                R["qlr"],
                R["kvr"],
                q_rank=Q_RANK,
                eps=qa_eps,
            )
            R["kv_out"][li] = R["kvr"][...]

            # K-9 mix projection + gates (attn_mix -> mixb).
            wait([cp_mix(li, "attn_mix", k) for k in range(MIX_CHUNKS)])
            krows = WIDTH // MIX_CHUNKS
            proj = None
            for k in range(MIX_CHUNKS):
                w = pltpu.bitcast(R["mixb"][:, pl.ds(k * LANE, LANE)], bf16)
                part = jnp.dot(res[:, pl.ds(k * krows, krows)], w, preferred_element_type=f32)
                proj = part if proj is None else proj + part
            for k in range(MIX_CHUNKS):
                cp_mix(li, "ffn_mix", k).start()
            write_gates(proj, sq_res, li, "attn_scale", "attn_base")

        def qb(li: int):
            xq, xsc = fp8_rows(R["qlr"][...].astype(f32))
            wait([cp_wqb(li, 0), cp_wqb(li, 1)])
            cos, sin = _cos_sin_lanes(
                R["cos_sin"][...], rotary_dim=R["cos_sin"].shape[-1], inverse=False
            )
            off, _ = SMALL_LAYOUT["wq_b_s"]
            for h in range(HEADS_LOCAL):
                w = pltpu.bitcast(
                    w1r[2, pl.ds((h // 4) * 320, 320), pl.ds((h % 4) * HEAD_DIM, HEAD_DIM)],
                    fp8,
                )
                qs = slab_row(li, pl.ds(off + h * HEAD_DIM, HEAD_DIM))
                qh = _bf16r(jnp.dot(xq, w, preferred_element_type=f32) * xsc * qs)
                tail = qh[:, HEAD_DIM - LANE :]
                rot = _bf16r(tail * cos + _rotate_gptj(tail) * sin)
                heads_store(
                    R["q3"], h, jnp.concatenate([qh[:, : HEAD_DIM - LANE], rot], axis=1)
                )
            # Slot 2 is free: immediately issue all 8 owner chunks of wo_b!
            for j in range(WORLD):
                cp_wob(li, j).start()

        def attention(li: int):
            """Ratio-0 SWA-128 non-causal block attention (5 queries / request)."""
            scale2 = sm_scale * LOG2E
            for k in range(min(2, nt)):
                for cp in cp_pages(li, k, k):
                    cp.start()

            def tile(k, carry):
                sink = small_col(li, "sink", HEADS_LOCAL) * LOG2E  # [8, 1]
                bank = jax.lax.rem(k, 2)
                _, left, right, anchor, uniform = tile_scalars(k)
                wait_pages(bank)
                win = R["swin"][bank].reshape(SWA_KEYS, HEAD_DIM)
                key_col = anchor + jax.lax.broadcasted_iota(i32, (SWA_KEYS, 1), 0)
                win = jnp.where((key_col >= left) & (key_col < right), win, jnp.zeros_like(win))
                if swa_overlay:
                    tok = jax.lax.broadcasted_iota(i32, (1, g), 1)
                    tpos = jnp.zeros((1, g), i32)
                    for r in range(t):
                        tpos = jnp.where(tok == r, sc("pos", r), tpos)
                    own = (tok // ROWS_PER_REQUEST == k) & (tok < t)
                    hit = own & (tpos == key_col)
                    over = jnp.dot(
                        hit.astype(bf16), R["kvr"][...], preferred_element_type=f32
                    ).astype(bf16)
                    win = jnp.where(jnp.any(hit, axis=1, keepdims=True), over, win)
                rows8 = ROWS_PER_REQUEST * HEADS_LOCAL  # 40 (exact multiple of 8)
                qblk = blocks_load(R["q3"], pl.ds(pl.multiple_of(k * rows8, 8), rows8)).astype(
                    bf16
                )
                s_swa = jax.lax.dot_general(
                    qblk, win, (((1,), (1,)), ((), ())), preferred_element_type=f32
                )
                key_lane = anchor + jax.lax.broadcasted_iota(i32, (1, SWA_KEYS), 1)
                valid_key = (key_lane >= left) & (key_lane < right)
                logits = jnp.where(valid_key, s_swa * scale2, -jnp.inf)
                sink5 = jnp.concatenate([sink] * ROWS_PER_REQUEST, axis=0)  # [40, 1]
                mx = jnp.maximum(sink5, jnp.max(logits, axis=1, keepdims=True))
                e = jnp.exp2(logits - mx)
                den = jnp.exp2(sink5 - mx) + jnp.sum(e, axis=1, keepdims=True)
                inv = 1.0 / den
                swa_p = _bf16r(e).astype(bf16)
                pv_swa = jnp.dot(swa_p, win, preferred_element_type=f32)

                @pl.when(k + 2 < nt)
                def _():
                    for cp in cp_pages(li, k + 2, bank):
                        cp.start()

                for i in range(ROWS_PER_REQUEST):
                    row = k * ROWS_PER_REQUEST + i
                    out = (
                        pv_swa[i * HEADS_LOCAL : (i + 1) * HEADS_LOCAL]
                        * inv[i * HEADS_LOCAL : (i + 1) * HEADS_LOCAL]
                    )
                    rot = R["inv_rope"][row]  # [2, 128]
                    tail = out[:, HEAD_DIM - LANE :]
                    partner = jnp.take_along_axis(
                        tail,
                        jnp.broadcast_to((jnp.arange(LANE) ^ 1)[None, :], tail.shape),
                        axis=1,
                        mode="promise_in_bounds",
                    )
                    rotated = tail * rot[0:1, :] + partner * rot[1:2, :]
                    out = jnp.concatenate([out[:, : HEAD_DIM - LANE], rotated], axis=1)
                    valid = uniform & (row < sc("st", nt))
                    out = jnp.where(valid, _bf16r(out), 0.0)
                    blocks_store(
                        R["q3"], pl.ds(pl.multiple_of(row * HEADS_LOCAL, 8), HEADS_LOCAL), out
                    )
                return carry

            jax.lax.fori_loop(0, nt, tile, 0)

        def oproj(li: int):
            """BF16 wo_a (2 halves) -> FP8 wo_b -> 1a RS + AG folded into K-10."""
            send_t, rs_pad, xg, part_g = R["send_t"], R["rs_pad"], R["xg"], R["part_g"]

            def dyn_cols(c):
                return pl.ds(pl.multiple_of(c * CHUNK, LANE), CHUNK)

            # BF16 wo_a: [g, 4096] @ [1024, 4096]^T in 2 halves of 4 heads (2048 dims).
            acc = None
            for h_half in range(2):
                cp_woa(li, h_half).wait()
                o_half = jnp.concatenate(
                    [heads_load(R["q3"], 4 * h_half + j) for j in range(4)], axis=1
                ).astype(bf16)
                w_half = pltpu.bitcast(
                    w1r[h_half, pl.ds(0, 512), pl.ds(0, 2048)], bf16
                )  # [1024, 2048]
                part = jax.lax.dot_general(
                    o_half, w_half, (((1,), (1,)), ((), ())), preferred_element_type=f32
                )
                acc = part if acc is None else acc + part
            oa = _bf16r(acc)
            oaq, xs2 = fp8_rows(oa)

            def rs_copy(k):
                return pltpu.make_async_remote_copy(
                    send_t.at[k],
                    rs_pad.at[k],
                    R["rs_send"].at[k],
                    R["rs_recv"].at[k],
                    device_id=(peer(k),),
                    device_id_type=mesh_id,
                )

            wob_off, _ = SMALL_LAYOUT["wo_b_s"]
            for j, k in enumerate(wob_order):
                cp_wob(li, j).wait()
                w = pltpu.bitcast(
                    w1r[2, pl.ds((j % 2) * 256, 256), pl.ds((j // 2) * CHUNK, CHUNK)], fp8
                )
                p = jnp.dot(oaq, w, preferred_element_type=f32)
                ws = slab_row(li, pl.ds(pl.multiple_of(wob_off + peer(k) * CHUNK, LANE), CHUNK))
                part_g[...] = (p * xs2 * ws).astype(bf16)
                if k == 0:
                    rs_pad[0] = part_g[pl.ds(0, tp), :]
                else:
                    send_t[k] = part_g[pl.ds(0, tp), :]
                    if li == 0 and k == 1:
                        pl.semaphore_wait(barrier, WORLD - 1)
                    rs_copy(k).start()

            # Slot 2 is free: issue shared w13 (hidden behind RS + AG + K-10!).
            for h in range(2):
                for cp in cp_shw13(li, h):
                    cp.start()

            post_c, _, pre_c = gate_cols()
            compute_rmix()
            for k in range(1, WORLD):
                rs_copy(k).wait_recv()
            total = rs_pad[0].astype(f32)
            for k in range(1, WORLD):
                total = total + rs_pad[k].astype(f32)
            xg[:, dyn_cols(me)] = total.astype(bf16)

            def ag_copy(owner, k):
                cs = dyn_cols(owner)
                return pltpu.make_async_remote_copy(
                    xg.at[:, cs],
                    xg.at[:, cs],
                    R["ag_send"].at[k],
                    R["ag_recv"].at[k],
                    device_id=(jax.lax.rem(owner + k, WORLD),),
                    device_id_type=mesh_id,
                )

            for k in range(1, WORLD):
                ag_copy(me, k).start()
            wait([cp_mix(li, "ffn_mix", k) for k in range(MIX_CHUNKS)])
            xpad = R["xpad"]
            if g > t:
                xpad[pl.ds(t, g - t), :] = jnp.zeros((g - t, CHUNK), bf16)
            for k in range(WORLD):
                c = jax.lax.rem(me - k + WORLD, WORLD)
                if k:
                    ag_copy(c, k).wait_recv()
                cs = dyn_cols(c)
                xpad[pl.ds(0, t), :] = xg[pl.ds(0, t), cs]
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
                    w = pltpu.bitcast(
                        R["mixb"][
                            pl.ds(pl.multiple_of(jax.lax.rem(c, 2) * 320, 8), 320),
                            pl.ds(pl.multiple_of((4 * j + c // 2) * LANE, LANE), LANE),
                        ],
                        bf16,
                    )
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
            rsq = vsq = proj = None
            for c in range(WORLD):
                rsq = R["rsq_s"][c] if rsq is None else rsq + R["rsq_s"][c]
                vsq = R["vsq_s"][c] if vsq is None else vsq + R["vsq_s"][c]
                proj = R["proj_s"][c] if proj is None else proj + R["proj_s"][c]
            write_gates(proj, jnp.sum(rsq, axis=1, keepdims=True), li, "ffn_scale", "ffn_base")
            value_norm(jnp.sum(vsq, axis=1, keepdims=True), li, "ffn_norm")
            for k in range(1, WORLD):
                rs_copy(k).wait_send()
                ag_copy(me, k).wait_send()

        def moe(li: int):
            """Router (128, top-3) + TP8 shared expert + EP4xTP2 expert loop + 1-level combine."""
            xs = R["xs"]
            xs[...] = val[pl.ds(0, tp), :]

            def shared_expert():
                wait([cp for h in range(2) for cp in cp_shw13(li, h)] + [cp_shw2(li)])
                xq, xsc = fp8_rows(xs[...].astype(f32))
                gu = None
                for h in range(2):
                    w13t = R["shw13t"][h, :, pl.ds(0, 2 * SHARED_LOCAL - SH13_MAIN)]
                    w = jnp.concatenate([w1r[2, :, pl.ds(h * 640, SH13_MAIN)], w13t], axis=1)
                    w = pltpu.bitcast(w, fp8)
                    part = jnp.dot(
                        xq[:, h * 2560 : (h + 1) * 2560], w, preferred_element_type=f32
                    )
                    gu = part if gu is None else gu + part
                gu = _bf16r(gu * xsc * small(li, "sh_s13")[...])
                gate = jnp.minimum(jax.nn.silu(gu[:, :SHARED_LOCAL]), SWIGLU_LIMIT)
                up = jnp.clip(gu[:, SHARED_LOCAL:], -SWIGLU_LIMIT, SWIGLU_LIMIT)
                hq, hsc = fp8_rows(_bf16r(gate * up))
                w2 = pltpu.bitcast(w2r[2, pl.ds(0, SHARED_LOCAL // 4), :], fp8)
                R["sh_o"][...] = _bf16r(
                    jnp.dot(hq, w2, preferred_element_type=f32) * hsc * small(li, "sh_s2")[...]
                )

            # ---- Router: [tp, 5120] @ [128, 5120]^T (1 piece in w2r[0]).
            cp_gate(li).wait()
            wk = pltpu.bitcast(w2r[0, pl.ds(0, 64), :], bf16)  # [128, 5120]
            logits = jax.lax.dot_general(
                xs[...], wk, (((1,), (1,)), ((), ())), preferred_element_type=f32
            )
            scores = jnp.sqrt(jnp.maximum(logits, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(logits))))
            R["sc_v"][...] = scores
            R["ch_v"][...] = scores + small(li, "gate_bias")[...]
            R["ch_v"][pl.ds(0, t), :] = R["ch_v"][pl.ds(0, t), :] + R["rbias"][...]
            _topk_kernel(
                R["sc_v"],
                R["ch_v"],
                R["wk_v"],
                R["ik_v"],
                k=TOPK,
                renormalize=False,
                eps=0.0,
                scale=1.0,
                prescored=True,
                with_choice=True,
            )
            wsel = R["wk_v"][...]
            wsel = wsel / (jnp.sum(wsel, axis=-1, keepdims=True) + RENORM_EPS) * routed_scale
            local = R["ik_v"][...] - chip * N_LOCAL
            rowi = jax.lax.broadcasted_iota(i32, (tp, TOPK), 0)
            ok = (local >= 0) & (local < N_LOCAL) & (rowi < jnp.minimum(sc("live", 0), t))

            # ---- Vector dedup in owner-block close order.
            own, blk_end = R["own"], R["blk_end"]
            own_v = [_owner(me, j) for j in range(WORLD)]
            wv, meta = dedup_vectors(local, ok, wsel, own_v, rc)
            R["dv_w"][...] = wv
            R["dv_meta"][...] = meta
            c_meta = pltpu.make_async_copy(R["dv_meta"], R["dv_meta_s"], R["lsem"].at[0])
            c_meta.start()
            for j in range(WORLD):
                own[j] = own_v[j]
            c_meta.wait()

            # ---- Expert slabs.
            w1u, w2u, s1h, s2h = u32v(R["w1"]), u32v(R["w2"]), R["s1"], R["s2"]
            rsem = R["rsem"]
            ebase = li * expert_stride
            ring_half, w2_rows, s1_rows, s2_rows = (
                rd[k] for k in ("ring_half", "w2_rows", "s1_rows", "s2_rows")
            )

            def lid_of(j):
                return R["dv_meta_s"][0, j]

            def copies(j, slot):
                e = lid_of(j) + ebase
                return (
                    pltpu.make_async_copy(
                        w1u.at[e, :, pl.ds(0, INTER_HALF)],
                        w1r.at[slot, :, pl.ds(0, INTER_HALF)],
                        rsem.at[slot, 0],
                    ),
                    pltpu.make_async_copy(
                        w1u.at[e, :, pl.ds(INTER_PAD, INTER_HALF)],
                        w1r.at[slot, :, pl.ds(ring_half, INTER_HALF)],
                        rsem.at[slot, 0],
                    ),
                    pltpu.make_async_copy(
                        w2u.at[e, pl.ds(0, w2_rows), :], w2r.at[slot], rsem.at[slot, 1]
                    ),
                    pltpu.make_async_copy(
                        s1h.at[pl.ds(e * s1_rows, s1_rows), pl.ds(0, INTER_HALF)],
                        s1r.at[slot, :, pl.ds(0, INTER_HALF)],
                        rsem.at[slot, 2],
                    ),
                    pltpu.make_async_copy(
                        s1h.at[pl.ds(e * s1_rows, s1_rows), pl.ds(INTER_PAD, INTER_HALF)],
                        s1r.at[slot, :, pl.ds(ring_half, INTER_HALF)],
                        rsem.at[slot, 2],
                    ),
                    pltpu.make_async_copy(
                        s2h.at[pl.ds(e * s2_rows, s2_rows), :], s2r.at[slot], rsem.at[slot, 3]
                    ),
                )

            def start_copies(j, slot):
                for cp in copies(j, slot):
                    cp.start()

            n_u = R["dv_meta_s"][2, 0]
            for s in range(early_slabs):
                pl.when(s < n_u)(lambda s=s: start_copies(s, s))
            for j in range(WORLD):
                blk_end[j] = R["dv_meta_s"][1, j]

            # Shared expert runs under slabs 0..1, then frees slot 2 for slab 2.
            shared_expert()
            for s in range(early_slabs, depth):
                pl.when(s < n_u)(lambda s=s: start_copies(s, s))

            R["acc"][...] = jnp.zeros((tp, HIDDEN), f32)
            # Compute rmix for the next K-9 (stages 0,1) OR final exit hc_post (stage 2)!
            compute_rmix()

            acc, sh_o = R["acc"], R["sh_o"]

            def pack(o, dst):
                for r in range(rc):
                    rr = o * rc + r
                    p = _bf16r(_bf16r(acc[pl.ds(rr, 1), :]) + sh_o[pl.ds(rr, 1), :])
                    for c in range(CH):
                        dst[pl.ds(r * CH + c, 1), :] = p[:, c * LANE : (c + 1) * LANE]

            def close(nb):
                o = own[nb]

                @pl.when(c1_live(o))
                def _():
                    pack(o, c1_st.at[nb])
                    c1_send(nb).start()

                return nb + 1

            if li > 0:
                c1_wait_sends()

            nb0 = jax.lax.while_loop(
                lambda nb: (nb < WORLD - 1) & (blk_end[nb] <= 0), close, jnp.int32(0)
            )
            act_q, act_scale = rowquant_fp8(xs[...])
            nb1, nb2 = rd["nb1"], rd["nb2"]

            def body(i, nb):
                slot = jax.lax.rem(i, slots)
                for cp in copies(i, slot):
                    cp.wait()

                def w1_block(b, n0, n1):
                    return pltpu.bitcast(
                        w1r[slot, pl.ds(b * (QB // PACK4), QB // PACK4), pl.ds(n0, n1 - n0)],
                        FP4,
                    ).astype(FP8)

                def w2_block(b, n0, n1, *, block_rows=None):
                    active = QB if block_rows is None else block_rows
                    return pltpu.bitcast(
                        w2r[slot, pl.ds(b * (QB // PACK4), active // PACK4), pl.ds(n0, n1 - n0)],
                        FP4,
                    ).astype(FP8)

                acc2, mid_scale = expert_ffn_blockscale(
                    act_q,
                    act_scale,
                    w1_block,
                    w2_block,
                    s1r[slot, pl.ds(0, nb1), :],
                    s2r[slot, pl.ds(0, nb2), :],
                    qb=QB,
                    act_fn=ACT_FN,
                    logical_intermediate_size=INTER_HALF,
                )

                @pl.when(i + depth < n_u)
                def _():
                    start_copies(i + depth, jax.lax.rem(i + depth, slots))

                pick_e = jax.lax.broadcasted_iota(i32, (tp, LANE), 1) == lid_of(i)
                col = jnp.sum(jnp.where(pick_e, R["dv_w"][...], 0.0), axis=1, keepdims=True)
                acc[...] += jnp.where(col != 0, acc2 * mid_scale * col, 0.0)
                return jax.lax.while_loop(
                    lambda nb: (nb < WORLD - 1) & (blk_end[nb] <= i + 1), close, nb
                )

            nb_end = jax.lax.fori_loop(0, n_u, body, nb0)
            # Mandatory tail flush for empty/skewed ranks (F-0236).
            jax.lax.while_loop(lambda nb: nb < WORLD - 1, close, nb_end)

            # Every expert slab has landed and all 3 ring slots + mixb are free:
            # prefetch the next stage's first column OR (after Stage 2) w2_v + LM tiles 0..1!
            if li + 1 < n_stages:
                issue_first_column(li + 1)
            else:
                if is_bf16_head:
                    for c in range(min(2, n_lm_head)):
                        for cp in cp_lm_chunk(c, c):
                            cp.start()
                    for c in range(n_lm):
                        cp_w2_chunk(c).start()
                else:
                    for c in range(n_lm):
                        cp_w2_chunk(c).start()
                    for c in range(min(2, n_lm_head)):
                        for cp in cp_lm_chunk(c, c):
                            cp.start()

            # 1-level MoE combine -> ynat.
            agb, yst = R["agb"], R["yst"]

            @pl.when(c1_live(me))
            def _():
                pack(me, c1_rx.at[me])
                total = jnp.zeros((blk, LANE), f32)
                for ch in range(CHIPS):
                    for s in (2 * ch, 2 * ch + 1):
                        pl.when(s != me)(lambda s=s: c1_recv(s).wait_recv())
                    total = total + (c1_rx[2 * ch] + c1_rx[2 * ch + 1])
                agb[me] = total.astype(bf16)
                for k in range(1, WORLD):
                    c1_gather(k).start()

            for o in range(WORLD):
                if c1_live(o):
                    pl.when(o != me)(lambda o=o: c1_gathered(o).wait_recv())
                    yst[pl.ds(o * blk, blk), :] = agb[o].astype(f32)
            if strided:
                for c in range(CH):
                    ynat[pl.ds(0, t), pl.ds(c * LANE, LANE)] = yst[pl.ds(c, t, stride=CH), :]
            else:
                for r in range(t):
                    for c in range(CH):
                        ynat[pl.ds(r, 1), pl.ds(c * LANE, LANE)] = yst[
                            pl.ds(r * CH + c, 1), :
                        ]

        # ================================================================ Run 3 DSpark stages
        for li in range(n_stages):
            k9(li)
            qb(li)
            attention(li)
            oproj(li)
            moe(li)
        c1_wait_sends()

        # ================================================================ Final mHC exit + norm
        post_c, _, pre_c = gate_cols()
        vsq = jnp.zeros((g, LANE), f32)
        for ec in range(HIDDEN // NORM_COLS):
            cs = pl.ds(ec * NORM_COLS, NORM_COLS)
            yv = ynat[:, cs]
            news = []
            for j in range(MULT):
                nbf = (post_c[j] * yv + rmix[j, :, cs]).astype(bf16)
                news.append(nbf.astype(f32))
            v = functools.reduce(jnp.add, [pre_c[j] * news[j] for j in range(MULT)]).astype(bf16)
            val[:, cs] = v
            vf = v.astype(f32)
            for k in range(NORM_COLS // LANE):
                q = vf[:, k * LANE : (k + 1) * LANE]
                vsq = vsq + q * q
        value_norm(jnp.sum(vsq, axis=1, keepdims=True), n_stages, "attn_norm", final_norm_eps)

        # ================================================================ LM head GEMM (BF16 or FP8)
        # Overlaid onto w1r[0..1] (double-buffer) -> step-major base in w2r[0..1].
        half_k = HIDDEN // 2
        row_mk = jax.lax.broadcasted_iota(i32, (ROWS_MK, g), 0)
        col_g = jax.lax.broadcasted_iota(i32, (ROWS_MK, g), 1)
        step_picks = [
            ((row_mk < nt) & (col_g == row_mk * ROWS_PER_REQUEST + s)).astype(bf16)
            for s in range(GAMMA)
        ]
        if is_bf16_head:
            x_bf16 = val[...]
            col_lm_bf16 = jax.lax.broadcasted_iota(i32, (ROWS_MK, LM_CHUNK_BF16), 1)
            for c in range(n_lm_head):
                buf = c % 2
                for cp in cp_lm_chunk(c, buf):
                    cp.wait()
                if c == n_lm_head - 1 and last_lm_head_rows < LM_CHUNK_BF16:
                    pad_u32 = lm_u32_rows - last_lm_head_u32
                    w1r[buf, pl.ds(last_lm_head_u32, pad_u32), :] = jnp.zeros(
                        (pad_u32, half_k), u32
                    )
                    w1r[buf, pl.ds(lm_u32_rows + last_lm_head_u32, pad_u32), :] = jnp.zeros(
                        (pad_u32, half_k), u32
                    )
                w_h0 = pltpu.bitcast(w1r[buf, pl.ds(0, lm_u32_rows), :], bf16)
                w_h1 = pltpu.bitcast(w1r[buf, pl.ds(lm_u32_rows, lm_u32_rows), :], bf16)
                part0 = jax.lax.dot_general(
                    x_bf16[:, :half_k], w_h0, (((1,), (1,)), ((), ())), preferred_element_type=f32
                )
                part1 = jax.lax.dot_general(
                    x_bf16[:, half_k:], w_h1, (((1,), (1,)), ((), ())), preferred_element_type=f32
                )
                if c + 2 < n_lm_head:
                    for cp in cp_lm_chunk(c + 2, buf):
                        cp.start()
                base_bf16 = (part0 + part1).astype(bf16)
                c_w2, h_w2 = c // 2, c % 2
                slot_b, row_b = c_w2 // 8, (c_w2 % 8) * ROWS_MK
                for s in range(GAMMA):
                    bs_tile = jnp.dot(step_picks[s], base_bf16, preferred_element_type=f32)
                    if c == n_lm_head - 1 and last_lm_head_rows < LM_CHUNK_BF16:
                        bs_tile = jnp.where(col_lm_bf16 < last_lm_head_rows, bs_tile, -jnp.inf)
                    w2r[
                        slot_b,
                        pl.ds(row_b, ROWS_MK),
                        pl.ds(s * LM_CHUNK + h_w2 * LM_CHUNK_BF16, LM_CHUNK_BF16),
                    ] = pltpu.bitcast(bs_tile, u32)
            if n_lm_head < 2 * n_lm:
                c_last = n_lm - 1
                slot_b, row_b = c_last // 8, (c_last % 8) * ROWS_MK
                neg_inf = pltpu.bitcast(jnp.full((ROWS_MK, LM_CHUNK_BF16), -jnp.inf, f32), u32)
                for s in range(GAMMA):
                    w2r[
                        slot_b,
                        pl.ds(row_b, ROWS_MK),
                        pl.ds(s * LM_CHUNK + LM_CHUNK_BF16, LM_CHUNK_BF16),
                    ] = neg_inf
        else:
            xq, xsc = fp8_rows(val[...].astype(f32))
            col_lm = jax.lax.broadcasted_iota(i32, (ROWS_MK, LM_CHUNK), 1)
            for c in range(n_lm):
                buf = c % 2
                for cp in cp_lm_chunk(c, buf):
                    cp.wait()
                if c == n_lm - 1 and last_lm_rows < LM_CHUNK:
                    pad_u32 = LM_CHUNK // 4 - last_lm_u32_fp8
                    w1r[buf, pl.ds(last_lm_u32_fp8, pad_u32), :] = jnp.zeros(
                        (pad_u32, half_k), u32
                    )
                    w1r[buf, pl.ds(LM_CHUNK // 4 + last_lm_u32_fp8, pad_u32), :] = jnp.zeros(
                        (pad_u32, half_k), u32
                    )
                w_h0 = pltpu.bitcast(w1r[buf, pl.ds(0, LM_CHUNK // 4), :], fp8)
                w_h1 = pltpu.bitcast(w1r[buf, pl.ds(LM_CHUNK // 4, LM_CHUNK // 4), :], fp8)
                part0 = jax.lax.dot_general(
                    xq[:, :half_k], w_h0, (((1,), (1,)), ((), ())), preferred_element_type=f32
                )
                part1 = jax.lax.dot_general(
                    xq[:, half_k:], w_h1, (((1,), (1,)), ((), ())), preferred_element_type=f32
                )
                if c + 2 < n_lm:
                    for cp in cp_lm_chunk(c + 2, buf):
                        cp.start()
                base_bf16 = ((part0 + part1) * xsc * R["lm_scale"][pl.ds(c, 1), :]).astype(bf16)
                slot_b, row_b = c // 8, (c % 8) * ROWS_MK
                for s in range(GAMMA):
                    bs_tile = jnp.dot(step_picks[s], base_bf16, preferred_element_type=f32)
                    if c == n_lm - 1 and last_lm_rows < LM_CHUNK:
                        bs_tile = jnp.where(col_lm < last_lm_rows, bs_tile, -jnp.inf)
                    w2r[slot_b, pl.ds(row_b, ROWS_MK), pl.ds(s * LM_CHUNK, LM_CHUNK)] = (
                        pltpu.bitcast(bs_tile, u32)
                    )

        # ================================================================ 5-step Markov walk
        # w2_v lives in w1r[2] (chunks 0..9) + mixb (chunks 10..n_lm-1); base in w2r[0..1].
        w1_hbm = R["mk_w1_full"]
        mk_rows_v = R["mk_rows_v"]
        mk_send_v, mk_recv_v = R["mk_send_v"], R["mk_recv_v"]
        mk_ids_v, mk_ids_s = R["mk_ids_v"], R["mk_ids_s"]
        sem_mk_row, sem_mk_ids = R["sem_mk_row"], R["sem_mk_ids"]
        sem_mk_send, sem_mk_recv = R["sem_mk_send"], R["sem_mk_recv"]
        offset = me * shard

        def mk_fetch(ids):
            cps, picks = [], []
            for b in range(nt):
                p = ids[b]
                valid = jnp.logical_and(p >= 0, p < vocab)
                q = jnp.minimum(jnp.maximum(p, 0), vocab - 1)
                low = jax.lax.rem(q, W1_ALIGN)
                start = pl.multiple_of(q - low, W1_ALIGN)
                cp = pltpu.make_async_copy(
                    w1_hbm.at[pl.ds(start, W1_ALIGN)], mk_rows_v.at[b], sem_mk_row.at[b]
                )
                cp.start()
                cps.append(cp)
                picks.append(jnp.where(valid, low, -1))
            return cps, picks

        block_row = jax.lax.broadcasted_iota(i32, (W1_ALIGN, MARKOV_RANK), 0)
        mk_slots = jax.lax.broadcasted_iota(i32, (ROWS_MK, MARKOV_RANK), 0)
        mk_lane = jax.lax.broadcasted_iota(i32, (ROWS_MK, LANE), 1)
        mk_sub = jax.lax.broadcasted_iota(i32, (ROWS_MK, LANE), 0)
        mk_col = jax.lax.broadcasted_iota(i32, (ROWS_MK, LM_CHUNK), 1)

        def mk_latent(cps, picks):
            acc_bits = jnp.zeros((ROWS_MK, MARKOV_RANK), i32)
            for b in range(nt):
                cps[b].wait()
                bits = pltpu.bitcast(mk_rows_v[b].astype(f32), i32)
                row = jnp.sum(
                    jnp.where(block_row == picks[b], bits, 0), axis=0, keepdims=True
                )
                acc_bits = jnp.where(mk_slots == b, row, acc_bits)
            return pltpu.bitcast(acc_bits, f32).astype(bf16)

        pending = mk_fetch([sc("prev", b) for b in range(nt)])
        for c in range(n_lm):
            cp_w2_chunk(c).wait()
        if last_lm_rows < LM_CHUNK:
            pad_u32 = LM_CHUNK // 2 - last_lm_u32_bf16
            c_last = n_lm - 1
            if c_last < W2_IN_W1R2:
                w1r[2, pl.ds(last_lm_u32_bf16, pad_u32), pl.ds(c_last * MARKOV_RANK, MARKOV_RANK)] = (
                    jnp.zeros((pad_u32, MARKOV_RANK), u32)
                )
            else:
                R["mixb"][
                    pl.ds(last_lm_u32_bf16, pad_u32),
                    pl.ds((c_last - W2_IN_W1R2) * MARKOV_RANK, MARKOV_RANK),
                ] = jnp.zeros((pad_u32, MARKOV_RANK), u32)

        def mk_remote_send(s: int, k: int):
            return pltpu.make_async_remote_copy(
                mk_send_v.at[s],
                mk_recv_v.at[s, me],
                sem_mk_send.at[s, k],
                sem_mk_recv.at[s, me],
                device_id=(peer(k),),
                device_id_type=mesh_id,
            )

        def mk_remote_recv(s: int, src: int):
            return pltpu.make_async_remote_copy(
                mk_send_v.at[s],
                mk_recv_v.at[s, src],
                sem_mk_send.at[s, 0],
                sem_mk_recv.at[s, src],
                device_id=(mate,),
                device_id_type=mesh_id,
            )

        drafts = jnp.zeros((ROWS_MK, LANE), i32)
        for s in range(GAMMA):
            lat = mk_latent(*pending)
            run_v = jnp.full((ROWS_MK, 1), -jnp.inf, f32)
            run_i = jnp.zeros((ROWS_MK, 1), i32)
            for c in range(n_lm):
                if c < W2_IN_W1R2:
                    w2_c = pltpu.bitcast(
                        w1r[2, pl.ds(0, LM_CHUNK // 2), pl.ds(c * MARKOV_RANK, MARKOV_RANK)],
                        bf16,
                    )
                else:
                    w2_c = pltpu.bitcast(
                        R["mixb"][
                            pl.ds(0, LM_CHUNK // 2),
                            pl.ds((c - W2_IN_W1R2) * MARKOV_RANK, MARKOV_RANK),
                        ],
                        bf16,
                    )
                bias = _bf16r(
                    jax.lax.dot_general(
                        lat, w2_c, (((1,), (1,)), ((), ())), preferred_element_type=f32
                    )
                )
                base_c = pltpu.bitcast(
                    w2r[c // 8, pl.ds((c % 8) * ROWS_MK, ROWS_MK), pl.ds(s * LM_CHUNK, LM_CHUNK)],
                    f32,
                )
                score = base_c + bias
                c_v = jnp.max(score, axis=1, keepdims=True)
                hit = jnp.logical_or(score == c_v, score != score)
                c_i = jnp.min(jnp.where(hit, mk_col + c * LM_CHUNK, _BIG_I32), axis=1, keepdims=True)
                take = jnp.logical_or(
                    c_v > run_v, jnp.logical_and(c_v != c_v, run_v == run_v)
                )
                run_v = jnp.where(take, c_v, run_v)
                run_i = jnp.where(take, c_i, run_i)

            v_bits = pltpu.bitcast(jnp.broadcast_to(run_v, (ROWS_MK, LANE)), i32)
            ids = jnp.broadcast_to(run_i + offset, (ROWS_MK, LANE))
            mk_send_v[s, 0] = v_bits
            mk_send_v[s, 1] = ids
            mk_recv_v[s, me, 0] = v_bits
            mk_recv_v[s, me, 1] = ids

            for k in range(1, WORLD):
                mk_remote_send(s, k).start()
            for src in range(WORLD):
                pl.when(src != me)(lambda s=s, src=src: mk_remote_recv(s, src).wait_recv())

            # _pick_global over mesh positions 0..WORLD-1: larger value (NaN first), ties low.
            best_v = pltpu.bitcast(mk_recv_v[s, 0, 0], f32)
            best_i = mk_recv_v[s, 0, 1]
            for src in range(1, WORLD):
                v = pltpu.bitcast(mk_recv_v[s, src, 0], f32)
                take = jnp.logical_or(v > best_v, jnp.logical_and(v != v, best_v == best_v))
                best_v = jnp.where(take, v, best_v)
                best_i = jnp.where(take, mk_recv_v[s, src, 1], best_i)
            drafts = jnp.where(mk_lane == s, best_i, drafts)

            if s + 1 < GAMMA:
                # Row b in every lane -> lane b of row 0 -> SMEM for next step's w1_full fetch.
                row0 = jnp.sum(jnp.where(mk_sub == mk_lane, best_i, 0), axis=0, keepdims=True)
                mk_ids_v[...] = jnp.broadcast_to(row0, (ROWS_MK, LANE))
                cp = pltpu.make_async_copy(mk_ids_v, mk_ids_s, sem_mk_ids.at[0])
                cp.start()
                cp.wait()
                pending = mk_fetch([mk_ids_s[0, b] for b in range(nt)])

        R["drafts_out"][...] = drafts
        for s in range(GAMMA):
            for k in range(1, WORLD):
                mk_remote_send(s, k).wait_send()

    return kernel


@functools.cache
def build_call(
    rows: int,
    swa_cols: int,
    *,
    n_stages: int = N_STAGES,
    sh13_cols: int = SH13_FORMS[1],
    shard: int = 16160,
    vocab: int = 129280,
    swa_overlay: bool = True,
    expert_stride: int = N_LOCAL,
    sm_scale: float = 512**-0.5,
    routed_scale: float = 1.5,
    eps_items: tuple = (),
    strided: bool = True,
    head_dtype: str = "fp8",
    vmem_mib: int | None = None,
    interpret: bool = False,
):
    """Build and cache the per-device ``pallas_call`` for one static bucket."""
    if sh13_cols not in SH13_FORMS:
        raise ValueError(f"sh_w13 columns must be in {SH13_FORMS}, got {sh13_cols}")
    d = dims(
        rows,
        swa_cols,
        n_stages=n_stages,
        sh13_cols=sh13_cols,
        shard=shard,
        head_dtype=head_dtype,
    )
    eps = dict(eps_items)
    ins, outs, hbm = _names(n_stages, head_dtype=head_dtype)
    kernel = _make_kernel(
        d,
        eps=eps,
        sm_scale=sm_scale,
        routed_scale=routed_scale,
        swa_overlay=swa_overlay,
        expert_stride=expert_stride,
        vocab=vocab,
        strided=strided,
    )
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    in_specs = [hbm_spec if n in hbm else vmem_spec for n in ins]
    out_specs = [vmem_spec for _ in outs]
    g = d["g"]
    out_shapes = {
        "drafts_out": jax.ShapeDtypeStruct((ROWS_MK, LANE), jnp.int32),
        "kv_out": jax.ShapeDtypeStruct((n_stages, g, KV_DIM), jnp.bfloat16),
    }
    budget = vmem_budget(
        d["nt"],
        swa_cols,
        n_stages=n_stages,
        sh13_cols=sh13_cols,
        shard=shard,
        head_dtype=head_dtype,
    )
    limit = budget["limit"] if vmem_mib is None else int(vmem_mib) << 20
    extra = {"interpret": True} if interpret else {}
    hd = "" if head_dtype == "fp8" else f"_{head_dtype}"
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=[s for _, s in _scratch(d)],
        ),
        out_shape=[out_shapes[n] for n in outs],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=limit
        ),
        name=f"dsv41_l2_mk_draft_L{n_stages}_b{d['nt']}_t{rows}{hd}",
        **extra,
    )
    return call, ins, outs, d


def prepare_step(
    positions: jax.Array,
    rope_table: jax.Array,
    inv_rope: jax.Array,
    starts: jax.Array,
    swa_meta: jax.Array,
    swa_bounds: jax.Array,
    prev: jax.Array,
    *,
    n_live: jax.Array | int | None = None,
    route_bias: jax.Array | None = None,
) -> StepOperands:
    """Pack per-step positional scalars and pad VMEM tables once per draft call."""
    from sglang_tpu.dsv4.rope import cos_sin_rows

    t = positions.shape[0]
    nt = t // ROWS_PER_REQUEST
    g = -(-t // 16) * 16
    i32 = jnp.int32
    pos = positions.astype(i32)
    st = starts.astype(i32)
    meta = swa_meta.astype(i32)
    bnd = swa_bounds.astype(i32)
    pv = prev.astype(i32)
    live = st[-1:] if n_live is None else jnp.asarray(n_live, i32).reshape(1)
    scal = jnp.concatenate(
        [pos, st, meta.reshape(-1), bnd.reshape(-1), pv.reshape(-1), live]
    )
    cs = cos_sin_rows(rope_table, pos).astype(jnp.float32)
    cs = jnp.pad(cs, ((0, g - t), (0, 0)))
    ir = jnp.pad(inv_rope.astype(jnp.float32), ((0, g - t), (0, 0), (0, 0)))
    rb = (
        jnp.zeros((t, EXPERTS), jnp.float32)
        if route_bias is None
        else route_bias.astype(jnp.float32)
    )
    return StepOperands(scal=scal, cos_sin=cs, inv_rope=ir, rbias=rb, swa_cols=int(meta.shape[1]) - 2)


def small_slab(stages: Sequence[Mapping[str, jax.Array]], final_norm: jax.Array) -> jax.Array:
    """[N_STAGES + 1, SMALL_LANES] f32 slab: rows 0..N_STAGES-1 hold stage small tensors,
    row N_STAGES holds stages[-1].norm at attn_norm's offset."""
    rows = []
    for w in stages:
        parts = []
        for name, n in SMALL_WEIGHTS:
            v = jnp.asarray(w[name]).reshape(-1).astype(jnp.float32)
            assert v.shape == (n,), (name, v.shape, n)
            parts.append(jnp.pad(v, (0, -(-n // LANE) * LANE - n)))
        rows.append(jnp.concatenate(parts))
    tail = jnp.zeros((SMALL_LANES,), jnp.float32)
    off, n = SMALL_LAYOUT["attn_norm"]
    fn = jnp.asarray(final_norm).reshape(-1).astype(jnp.float32)
    assert fn.shape == (n,), (fn.shape, n)
    tail = tail.at[off : off + n].set(fn)
    rows.append(tail)
    return jnp.stack(rows)


def pack_lm_scale(scale: jax.Array) -> jax.Array:
    """[shard] f32 -> [n_lm, LM_CHUNK] f32 (padded tail zeroed)."""
    s = jnp.asarray(scale, jnp.float32).reshape(-1)
    shard = s.shape[0]
    n_lm = pl.cdiv(shard, LM_CHUNK)
    pad = n_lm * LM_CHUNK - shard
    if pad:
        s = jnp.pad(s, (0, pad))
    return s.reshape(n_lm, LM_CHUNK)


def draft_call(
    embeds: jax.Array,
    prev: jax.Array,
    positions: jax.Array,
    rope_table: jax.Array,
    inv_rope: jax.Array,
    starts: jax.Array,
    swa_meta: jax.Array,
    swa_bounds: jax.Array,
    stages: Sequence[Mapping[str, jax.Array]],
    experts: Sequence[jax.Array],
    lm_w: jax.Array,
    lm_scale: jax.Array | None,
    mk_w2: jax.Array,
    mk_w1_full: jax.Array,
    rank: jax.Array,
    *,
    slab: jax.Array | None = None,
    final_norm: jax.Array | None = None,
    n_live: jax.Array | int | None = None,
    route_bias: jax.Array | None = None,
    swa_overlay: bool = True,
    experts_stacked: bool = True,
    sm_scale: float = 512**-0.5,
    routed_scale: float = 1.5,
    rms_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    sinkhorn: int = 20,
    norm_eps: float = 1e-6,
    qa_eps: float = 1e-6,
    final_norm_eps: float | None = None,
    strided: bool = True,
    head_dtype: str = "fp8",
    vmem_mib: int | None = None,
    interpret: bool = False,
) -> DraftOut:
    """Execute the full DSpark draft forward (3 MoE stages + BF16/FP8 LM head + 5-step
    Markov walk) in ONE ``pallas_call`` on this device (inside ``shard_map`` over TP8).

    SWA pools in ``stages[i]["swa"]`` are READ ONLY; ``DraftOut.kv`` returns [3, T, 512]
    BF16 new SWA rows for a local post-call writer (F-0134).
    """
    if head_dtype not in HEAD_DTYPES:
        raise ValueError(f"draft megakernel head_dtype must be in {HEAD_DTYPES}, got {head_dtype!r}")
    t = embeds.shape[0]
    nt = t // ROWS_PER_REQUEST
    n_stages = len(stages)
    if n_stages != N_STAGES:
        raise ValueError(f"draft megakernel expects {N_STAGES} stages, got {n_stages}")
    sh13_forms = {int(w["sh_w13"].shape[-1]) for w in stages}
    if len(sh13_forms) != 1 or not sh13_forms <= set(SH13_FORMS):
        raise ValueError(
            f"sh_w13 columns must be one of {SH13_FORMS}, got {[w['sh_w13'].shape for w in stages]}"
        )
    sh13_cols = sh13_forms.pop()
    vocab = int(mk_w1_full.shape[0])
    if head_dtype == "bf16":
        if vocab % WORLD != 0:
            raise ValueError(f"draft megakernel requires vocab divisible by {WORLD}, got {vocab}")
        shard = vocab // WORLD
    else:
        if lm_scale is None:
            raise ValueError("draft megakernel FP8 head_dtype requires lm_scale")
        shard = int(lm_scale.reshape(-1).shape[0])
    step = prepare_step(
        positions,
        rope_table,
        inv_rope,
        starts,
        swa_meta,
        swa_bounds,
        prev,
        n_live=n_live,
        route_bias=route_bias,
    )
    eps = dict(
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn=sinkhorn,
        norm_eps=norm_eps,
        qa_eps=qa_eps,
        final_norm_eps=norm_eps if final_norm_eps is None else final_norm_eps,
    )
    call, ins, outs, d = build_call(
        t,
        step.swa_cols,
        n_stages=n_stages,
        sh13_cols=sh13_cols,
        shard=shard,
        vocab=vocab,
        swa_overlay=bool(swa_overlay),
        expert_stride=int(experts[0].shape[0]) // n_stages if experts_stacked else 0,
        sm_scale=float(sm_scale),
        routed_scale=float(routed_scale),
        eps_items=tuple(sorted(eps.items())),
        strided=bool(strided),
        head_dtype=head_dtype,
        vmem_mib=vmem_mib,
        interpret=bool(interpret),
    )
    assert step.scal.shape[0] == _scalar_layout(d)["size"]
    g = d["g"]
    embeds_g = jnp.pad(embeds.astype(jnp.bfloat16), ((0, g - t), (0, 0)))
    if slab is None:
        if final_norm is None:
            raise ValueError("pass either slab or final_norm")
        slab = small_slab(stages, final_norm)
    args = dict(
        embeds=embeds_g,
        cos_sin=step.cos_sin,
        inv_rope=step.inv_rope,
        rbias=step.rbias,
        slab=slab,
        **{f"{name}{li}": w[name] for li, w in enumerate(stages) for name in STAGE_BIG},
        **dict(zip(EXPERT_TABLES, experts, strict=True)),
        lm_w=lm_w,
        mk_w2=mk_w2,
        mk_w1_full=mk_w1_full,
    )
    if head_dtype == "fp8":
        args["lm_scale"] = pack_lm_scale(lm_scale)
    if not interpret:
        # Pin ONLY this MK call's HBM operands (scoped to this call, per megakernel-build §8).
        hbm = _names(n_stages, head_dtype=head_dtype)[2]
        call = with_hbm_pins(call, [2 + i for i, n in enumerate(ins) if n in hbm])
    res = dict(
        zip(
            outs,
            call(rank.reshape(1).astype(jnp.int32), step.scal, *[args[n] for n in ins]),
            strict=True,
        )
    )
    return DraftOut(
        drafts=res["drafts_out"][:nt, :GAMMA],
        kv=res["kv_out"][:, :t],
    )
