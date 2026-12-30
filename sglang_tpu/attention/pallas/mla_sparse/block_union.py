# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA prefill attention over block unions (SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS).

The per-query kernel gathers every query's own top-k rows on the SparseCore:
tokens x topk rows per layer, which bounds a prefill layer. Neighbouring queries
select mostly the same rows (a block of 16 selects ~2.8x one query's rows at 90K),
so here a block of ``BLOCK`` queries gathers the union of its selections once and
the TensorCore scores every query row of the block against it under a membership
mask. Same selected keys per query, so the result is the per-query kernel's up
to accumulation order (flash softmax over ``PIECE``-key steps).

Three kernels:

* ``block_union`` (SparseCore): per block, the sorted union of its rows'
  positions and one membership word per union slot (bit q: query q picked it).
  One subcore owns a block: it scatters each row into a strided bitmap
  (dsa_select_bits' layout), walks the bitmaps in position order and
  store_compresses the picked positions.
* ``pack_union_rows`` (SparseCore): every block's union as physical cache rows,
  packed in ``PIECE``-row pieces (XLA gathers for the same took 8x as long).
* ``_score_kernel`` (TensorCore): a block's query rows against its pieces.

The union lists depend only on the indexer's rows and the page table, so layers
that share one indexer result share them.
"""

import functools
import logging
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang_tpu.attention.pallas.mla_sparse import dsa_gather

logger = logging.getLogger(__name__)

LANES = 16
# TensorCore vreg lanes.
_TC_LANES = 128
# Queries per block: the membership word's bits; measured best of 16 / 32 / 64.
BLOCK = 16
# Union rows per scoring step and per packed piece.
PIECE = 1024
# Union slots per block. A SparseCore tile holds 131,071 words: 16 row bitmaps of
# _MAX_WORDS, one row of picks and the two union lists.
UNION_CAP = 24576
_MAX_WORDS = 4096
# block_union's strided membership words: a block's row, piece-aligned in 1D.
MEM_STRIDE = -(-(UNION_CAP + LANES) // PIECE) * PIECE
# Packed union pieces per block on average; a batch needing more falls back.
_MEAN_PIECES = 8


def mean_pieces() -> int:
    """The packed-piece budget per block (SGLANG_TPU_DSA_BLOCK_UNION_MEAN_PIECES)."""
    from sglang_tpu.envs import envs

    return envs.SGLANG_TPU_DSA_BLOCK_UNION_MEAN_PIECES.get() or _MEAN_PIECES


NOPE_DIM = 512
_NEG = float(jnp.finfo(jnp.float32).min)
FP8 = jnp.float8_e4m3fn
FP8_MAX = float(jnp.finfo(FP8).max)
# FP8 P is exp(s - m + _P_FP8_LOG), up to FP8_MAX with no multiply; just under
# log(FP8_MAX) so f32 rounding never passes it.
_P_FP8_LOG = math.log(FP8_MAX) - 2.0**-10
# FP8 operands take whole 32-row sublane tiles: each row half of a block.
_FP8_ROW_TILE = 32
# FP8 mode 3's BF16 scores take whole 16-row tiles: heads % 16 == 0, else mode 1.
_BF16_ROW_TILE = 16
# FP8 mode 3: P = 2^(s - F), F >= the row max minus this, rounded up to BF16; the
# 0.125 margin keeps P under FP8_MAX through BF16 rounding of s - F and of exp2.
_P_FP8_LOG2 = math.log2(FP8_MAX) - 0.125
_NEG_BF16 = float(jnp.finfo(jnp.bfloat16).min)
# Frames at or below this belong to rows with no live key yet.
_NO_FRAME = -1e30
# FP8 mode 3: a step's last piece runs over the smallest of these covering its keys.
_TAIL_SIZES = (256, 512, 768, PIECE)
# FP8 mode 3 with four pieces per step: pieces are scored whole (4 step variants; the
# 8-variant kernel's code size costs more than its tails save).
_QUAD_TAIL_SIZES = (PIECE,)


def _trim() -> bool:
    """SGLANG_TPU_DSA_BLOCK_UNION_TRIM."""
    from sglang_tpu.envs import envs

    return envs.SGLANG_TPU_DSA_BLOCK_UNION_TRIM.get()


def _quad_pieces() -> bool:
    """SGLANG_TPU_DSA_BLOCK_UNION_QUAD_PIECES."""
    from sglang_tpu.envs import envs

    return envs.SGLANG_TPU_DSA_BLOCK_UNION_QUAD_PIECES.get()


def _emit_transpose() -> bool:
    """SGLANG_TPU_DSA_BLOCK_UNION_EMIT_TRANSPOSE."""
    from sglang_tpu.envs import envs

    return envs.SGLANG_TPU_DSA_BLOCK_UNION_EMIT_TRANSPOSE.get()


# Split-slot emit: a block's most pieces (the three row-half classes each round up
# once); its layout and piece table reuse the bitmaps.
_SLOT_ROWS = (UNION_CAP // PIECE + 2) * PIECE


def _key_transpose() -> bool:
    """SGLANG_TPU_DSA_BLOCK_UNION_KEY_TRANSPOSE."""
    from sglang_tpu.envs import envs

    return envs.SGLANG_TPU_DSA_BLOCK_UNION_KEY_TRANSPOSE.get()


def _fetch_slack(fp8: int, per: int, split_slot: bool = False) -> int:
    """Dead pieces the key gathers append for SGLANG_TPU_DSA_BLOCK_UNION_MERGED_FETCH:
    a step's ``per``-piece fetch from its first piece stays in the gathered rows
    (``per + 1`` pieces with a split slot)."""
    from sglang_tpu.envs import envs

    merged = fp8 == 3 and envs.SGLANG_TPU_DSA_BLOCK_UNION_MERGED_FETCH.get()
    return per - 1 + split_slot if merged else 0


def union_supported(num_tokens: int, positions: int, topk: int) -> bool:
    """Whether batches of this shape can take the union path at all."""
    return (
        num_tokens % BLOCK == 0
        and num_tokens >= BLOCK
        and positions <= 32 * _MAX_WORDS
        and topk % LANES == 0
    )


def _mesh_workers():
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
    )
    return mesh, sc.num_cores * sc.num_subcores


def _flat_subcore():
    sc = pltpu.get_tpu_info().sparse_core
    return lax.axis_index("core") * sc.num_subcores + lax.axis_index("subcore")


def _union_kernel(*refs, trim: bool, **kw):
    if trim:
        idx_hbm, top_hbm, *outs, top_vmem = refs
        pltpu.sync_copy(top_hbm, top_vmem)
    else:
        idx_hbm, *outs = refs
        top_vmem = None
    _union_body(idx_hbm, *outs, top_vmem=top_vmem, **kw)


def _union_body(
    idx_hbm,  # i32[rows * topk], or tile order i32[rows // 8, topk // 128, 8, 128]
    pos_hbm,  # i32[padded_blocks * cap]
    mem_hbm,  # i32[padded_blocks * mem_stride]
    cnt_hbm,  # i32[padded_blocks * LANES]
    rowbits,
    idx_vmem,
    pos_vmem,
    mem_vmem,
    cnt_vmem,
    *,
    top_vmem,  # trim: i32[padded_blocks + LANES], each block's largest pick
    topk: int,
    words: int,
    num_waves: int,
    num_workers: int,
    last: int,
    pmask: int,
    mem_stride: int,
    emit_transpose: bool = False,
    split_slot: bool = False,
    per: int = 0,
):
    flat = _flat_subcore()
    shift = words.bit_length() - 1
    vecs = words // LANES
    vshift = vecs.bit_length() - 1
    zeros = jnp.zeros((LANES,), jnp.int32)
    iota = lax.iota(jnp.int32, LANES)
    cap = UNION_CAP + LANES

    # A run-time loop: unrolled waves pass the SparseCore's code limit past 2,048 rows.
    @pl.loop(0, num_waves)
    def _(w):
        slot = w * num_workers + flat
        # Subcores past the last block redo it; their lists are padding.
        blk = jnp.minimum(slot, last)

        def zero(i):
            rowbits[pl.ds(i * LANES, LANES)] = zeros

        plsc.parallel_loop(0, BLOCK * words // LANES, unroll=8)(zero)
        for r in range(BLOCK):
            if idx_hbm.ndim == 4:
                # A row in tile order: one 128-word chunk per column tile, any order.
                tile = blk * (BLOCK // 8) + r // 8
                pltpu.sync_copy(idx_hbm.at[tile, :, r % 8], idx_vmem)
            else:
                pltpu.sync_copy(
                    idx_hbm.at[pl.ds((blk * BLOCK + r) * topk, topk)], idx_vmem
                )
            row = rowbits.at[pl.ds(r * words, words)]

            def scatter(i, row=row):
                if idx_vmem.ndim == 2:
                    chunk = 128 // LANES
                    p = idx_vmem[i // chunk, pl.ds((i % chunk) * LANES, LANES)]
                else:
                    p = idx_vmem[pl.ds(i * LANES, LANES)]
                ok = p >= 0
                p = jnp.maximum(p, 0)
                bit = jnp.left_shift(jnp.int32(1), jnp.right_shift(p, shift))
                plsc.addupdate_scatter(
                    row, (jnp.bitwise_and(p, words - 1),), bit, mask=ok
                )

            plsc.parallel_loop(0, topk // LANES, unroll=8)(scatter)

        def transpose(i):
            # Two 16x16 bit transposes per lane, over column i in place (read first):
            # word k then holds plane k's row bits low and plane k + 16's high.
            a = [rowbits[pl.ds(r * words + i * LANES, LANES)] for r in range(BLOCK)]
            for j, m in ((8, 0x00FF00FF), (4, 0x0F0F0F0F), (2, 0x33333333), (1, 0x55555555)):
                for k in range(BLOCK):
                    if not k & j:
                        t = (jnp.right_shift(a[k], j) ^ a[k + j]) & m
                        a[k], a[k + j] = a[k] ^ jnp.left_shift(t, j), a[k + j] ^ t
            for k in range(BLOCK):
                rowbits[pl.ds(k * words + i * LANES, LANES)] = a[k]

        def emit(j, woff, transposed):
            # Strided bitmaps: bit b of word w is position w + b * words, so
            # (b, w) order is position order.
            b = jnp.right_shift(j, vshift)
            i = jnp.bitwise_and(j, vecs - 1)
            if transposed:
                wv = rowbits[pl.ds(jnp.bitwise_and(b, 15) * words + i * LANES, LANES)]
                acc = jnp.right_shift(wv, jnp.bitwise_and(b, 16)) & 0xFFFF
            else:
                acc = zeros
                for r in range(BLOCK):
                    wv = rowbits[pl.ds(r * words + i * LANES, LANES)]
                    acc = acc | jnp.left_shift(
                        jnp.bitwise_and(jnp.right_shift(wv, b), 1), r
                    )
            sel = acc != 0
            at = jnp.minimum(woff, UNION_CAP)
            plsc.store_compressed(
                pos_vmem.at[pl.ds(at, LANES)], b * words + i * LANES + iota, mask=sel
            )
            plsc.store_compressed(mem_vmem.at[pl.ds(at, LANES)], acc, mask=sel)
            return woff + plsc.all_reduce_population_count(sel)[0]

        planes = 32
        if top_vmem is not None:
            # Bit planes past the block's largest pick are empty.
            top = top_vmem[pl.ds(blk, LANES)][0]
            planes = jnp.where(top >= 0, jnp.right_shift(top, shift) + 1, 0)

        def emit_all(transposed):
            if transposed:
                plsc.parallel_loop(0, vecs)(transpose)
            return plsc.parallel_loop(0, planes * vecs, unroll=2, carry=jnp.int32(0))(
                functools.partial(emit, transposed=transposed)
            )

        if emit_transpose and not isinstance(planes, int):
            # Below 4 planes the transpose costs more than the row reads it saves.
            n = lax.cond(planes > 3, lambda: emit_all(True), lambda: emit_all(False))
        else:
            n = emit_all(emit_transpose)
        nc = jnp.minimum(n, UNION_CAP)
        if split_slot:
            pieces = _slot_layout(
                pos_vmem, mem_vmem, rowbits, cnt_vmem, n=n, nc=nc, block=slot,
                pmask=pmask, per=per,
            )  # fmt: skip
            _copy_pieces(
                rowbits, rowbits, pos_hbm, mem_hbm, pieces, slot, cap, mem_stride,
                mem_at=_SLOT_ROWS,
            )  # fmt: skip
            pltpu.sync_copy(cnt_vmem, cnt_hbm.at[pl.ds(slot * LANES, LANES)])
            return

        def fill(i):
            # Slots past the count read distinct rows: one repeated row is a
            # SparseCore read hot spot (5x the gather time).
            at = jnp.minimum(jnp.right_shift(nc, 4) + i, UNION_CAP // LANES) * LANES
            lane = at + iota
            spread = jnp.bitwise_and(lane * 40503 + slot * 977, pmask)
            pos_vmem[pl.ds(at, LANES)] = jnp.where(
                lane >= nc, spread, pos_vmem[pl.ds(at, LANES)]
            )

        plsc.parallel_loop(0, PIECE // LANES + 1, unroll=4)(fill)
        cnt_vmem[pl.ds(0, LANES)] = zeros + n
        if top_vmem is not None:
            # Readers stop at the block's last piece (pack_union_rows, the scorers).
            live = jnp.maximum(jnp.right_shift(nc + PIECE - 1, PIECE.bit_length() - 1), 1)
            _copy_pieces(
                pos_vmem, mem_vmem, pos_hbm, mem_hbm, live, slot, cap, mem_stride
            )
        else:
            pltpu.sync_copy(pos_vmem, pos_hbm.at[pl.ds(slot * cap, cap)])
            pltpu.sync_copy(mem_vmem, mem_hbm.at[pl.ds(slot * mem_stride, cap)])
        pltpu.sync_copy(cnt_vmem, cnt_hbm.at[pl.ds(slot * LANES, LANES)])


def _copy_pieces(
    pos_src, mem_src, pos_hbm, mem_hbm, live, slot, cap, mem_stride, mem_at=0
):
    """A block's first ``live`` pieces (at most UNION_CAP's) to its HBM lists."""
    for c in range(UNION_CAP // PIECE):

        @pl.when(c < live)
        def _(c=c):
            out = pl.ds(slot * cap + c * PIECE, PIECE)
            pltpu.sync_copy(pos_src.at[pl.ds(c * PIECE, PIECE)], pos_hbm.at[out])
            out = pl.ds(slot * mem_stride + c * PIECE, PIECE)
            at = pl.ds(mem_at + c * PIECE, PIECE)
            pltpu.sync_copy(mem_src.at[at], mem_hbm.at[out])


def _div_const(x, d: int):
    """``x // d`` for 0 <= x < 64 and a static ``d``, without a vector divide."""
    if d & (d - 1) == 0:
        return jnp.right_shift(x, d.bit_length() - 1)
    m = -(-(1 << 16) // d)
    assert all((i * m) >> 16 == i // d for i in range(64))
    return jnp.right_shift(x * m, 16)


def _slot_layout(pos_vmem, mem_vmem, buf, cnt_vmem, *, n, nc, block, pmask, per):
    """split_slot_layout's order of one block's union (``nc`` keys in position
    order) into ``buf``: rows at 0, words at _SLOT_ROWS, the physical piece of each
    logical one (shared, then each pair's two) at 2 * _SLOT_ROWS. One count pass,
    pads written over the live pieces, one scatter pass. ``cnt_vmem``: padded rows
    (an overflow past UNION_CAP or for a cut union), then pairs. Returns the
    pieces."""
    pshift = PIECE.bit_length() - 1
    iota = lax.iota(jnp.int32, LANES)
    zeros = jnp.zeros((LANES,), jnp.int32)
    ones = zeros + 1
    nv = jnp.right_shift(nc + LANES - 1, 4)

    def classes(v):
        w = mem_vmem[pl.ds(v * LANES, LANES)]
        ok = v * LANES + iota < nc
        lo = jnp.bitwise_and(w, 0xFF) != 0
        hi = jnp.bitwise_and(w, 0xFF00) != 0
        not_lo, not_hi = jnp.logical_not(lo), jnp.logical_not(hi)
        return w, ok, ok & lo & hi, ok & lo & not_hi, ok & not_lo

    def count(v, carry):
        _, _, both, own_a, _ = classes(v)
        return (
            carry[0] + plsc.all_reduce_population_count(both)[0],
            carry[1] + plsc.all_reduce_population_count(own_a)[0],
        )

    n_s, n_a = plsc.parallel_loop(0, nv, carry=(jnp.int32(0), jnp.int32(0)))(count)
    n_b = nc - n_s - n_a

    def up(x):
        return jnp.right_shift(x + PIECE - 1, pshift)

    def rem(x):  # a half's last partial run of own keys
        return jnp.where(x > 0, x - PIECE * jnp.right_shift(x - 1, pshift), 0)

    s = up(n_s)
    room = s * PIECE - n_s
    best = None
    for fa, fb in ((0, 0), (rem(n_a), 0), (0, rem(n_b)), (rem(n_a), rem(n_b))):
        fa, fb = jnp.int32(fa), jnp.int32(fb)
        oa, ob = up(n_a - fa), up(n_b - fb)
        # Fewest slots, then fewest pieces; the first such choice.
        score = (s + jnp.maximum(oa, ob)) * 64 + oa + ob
        score = jnp.where(fa + fb <= room, score, jnp.iinfo(jnp.int32).max)
        cand = (score, fa, fb, oa, ob)
        if best is None:
            best = cand
        else:
            take = cand[0] < best[0]
            best = tuple(jnp.where(take, c, b) for c, b in zip(cand, best))
    _, fa, fb, oa, ob = best
    pairs = jnp.minimum(oa, ob)
    shared = s + jnp.abs(oa - ob)
    shared = jnp.where(shared + pairs == 0, 1, shared)  # no picks: one masked piece
    pieces = shared + 2 * pairs
    steps = jnp.maximum((shared + pairs + per - 1) // per, pairs)
    plain = (steps - pairs) * per  # shared pieces before the split steps

    tab = 2 * _SLOT_ROWS
    for h in range(2):
        lg = iota + h * LANES
        k = _div_const(jnp.maximum(lg - plain, 0), per - 1)
        at_shared = lg + jnp.where(lg >= plain, 2 * k, 0)
        u = jnp.right_shift(lg - shared, 1)
        end = jnp.minimum(plain + (per - 1) * (u + 1), shared)
        at_pair = end + 2 * u + jnp.bitwise_and(lg - shared, 1)
        buf[pl.ds(tab + h * LANES, LANES)] = jnp.where(lg < shared, at_shared, at_pair)

    def pad(i):
        at = i * LANES
        # Today's fill formula at the new slot: distinct rows within a piece.
        spread = (at + iota) * 40503 + block * 977
        buf[pl.ds(at, LANES)] = jnp.bitwise_and(spread, pmask)
        buf[pl.ds(_SLOT_ROWS + at, LANES)] = zeros

    plsc.parallel_loop(0, pieces * (PIECE // LANES), unroll=8)(pad)

    def place(v, carry):
        n_both, n_own_a = carry
        w, ok, both, own_a, own_b = classes(v)
        cs = n_both + plsc.cumsum(jnp.where(both, ones, zeros))
        ca = n_own_a + plsc.cumsum(jnp.where(own_a, ones, zeros))
        r_a, r_b = ca - 1, v * LANES + iota - cs - ca
        fill_a = own_a & (r_a >= n_a - fa)
        fill_b = own_b & (r_b >= n_b - fb)
        logical = jnp.where(both, cs - 1, n_s + r_a - (n_a - fa))
        logical = jnp.where(fill_b, n_s + fa + r_b - (n_b - fb), logical)
        r_own = jnp.where(own_a, r_a, r_b)
        k_own = jnp.right_shift(r_own, pshift)
        mine = (own_a & jnp.logical_not(fill_a)) | (own_b & jnp.logical_not(fill_b))
        # Own pieces past the pairs are shared, after the both-class ones.
        own_at = jnp.bitwise_and(r_own, PIECE - 1)
        logical = jnp.where(mine, (s + k_own - pairs) * PIECE + own_at, logical)
        side = jnp.where(own_b, ones, zeros)
        paired = mine & (k_own < pairs)
        lg = jnp.right_shift(logical, pshift)
        lg = jnp.where(paired, shared + 2 * k_own + side, lg)
        lg = jnp.where(ok, lg, 0)
        at = jnp.bitwise_and(logical, PIECE - 1)
        dest = plsc.load_gather(buf, [tab + lg]) * PIECE + at
        plsc.store_scatter(buf, [dest], pos_vmem[pl.ds(v * LANES, LANES)], mask=ok)
        plsc.store_scatter(buf, [_SLOT_ROWS + dest], w, mask=ok)
        return (
            n_both + plsc.all_reduce_population_count(both)[0],
            n_own_a + plsc.all_reduce_population_count(own_a)[0],
        )

    plsc.parallel_loop(0, nv, carry=(jnp.int32(0), jnp.int32(0)))(place)
    fits = (n <= UNION_CAP) & (pieces <= UNION_CAP // PIECE)
    rows = jnp.where(fits, pieces * PIECE, UNION_CAP + PIECE)
    out = jnp.where(iota == 1, pairs, 0)
    cnt_vmem[pl.ds(0, LANES)] = jnp.where(iota == 0, rows, out)
    return pieces


@functools.partial(
    jax.jit,
    static_argnames=("positions", "mem_strided", "tile_rows", "split_slot", "per"),
)
def block_union(
    rows: jax.Array,
    *,
    positions: int,
    mem_strided: bool = False,
    tile_rows: bool = False,
    split_slot: bool = False,
    per: int = 0,
) -> tuple:
    """``i32[tokens, topk]`` position lists (``-1`` padded, no repeats in a row;
    positions below ``positions``) to, per block of ``BLOCK`` rows: the raw union
    lists for ``pack_union_rows`` (sorted positions, then ``PIECE`` distinct
    padding positions), ``i32[blocks, UNION_CAP]`` membership words and
    ``i32[blocks]`` union sizes (above ``UNION_CAP``: the lists are cut).
    ``mem_strided``: the words 1D as written, block b's at ``b * MEM_STRIDE`` (the
    scoring kernels' layout; slicing them to 2D is an XLA copy). ``tile_rows``:
    the rows read in their TensorCore tile order (no XLA relayout); same bits.
    ``split_slot`` (needs ``mem_strided``; ``per`` pieces a step): lists and words
    in split_slot_layout's order and sizes, plus its ``pairs``; the words keep
    ``per`` pieces after the last block's for the scorer's window."""
    n, topk = rows.shape
    if split_slot and not (mem_strided and per > 1):
        raise ValueError("the split-slot emit needs strided words and per > 1")
    if not union_supported(n, positions, topk):
        raise ValueError(f"unsupported block-union shape: {rows.shape}, {positions=}")
    words = max(LANES, 1 << (max(positions - 1, 1) // 32).bit_length())
    bits = max(BLOCK * words, 2 * (_SLOT_ROWS + LANES) * split_slot)
    blocks = n // BLOCK
    mesh, workers = _mesh_workers()
    waves = -(-blocks // workers)
    padded = waves * workers
    cap = UNION_CAP + LANES
    mem_stride = MEM_STRIDE if mem_strided else cap
    rows = rows.astype(jnp.int32)
    tile_rows = tile_rows and topk % 128 == 0
    if tile_rows:
        # The [n, topk] array's TensorCore tile order: a bitcast, not a relayout.
        tiled = rows.reshape(n // 8, 8, topk // 128, 128).transpose(0, 2, 1, 3)
        inputs, idx_scratch = (tiled,), pltpu.VMEM((topk // 128, 128), jnp.int32)
    else:
        inputs, idx_scratch = (rows.reshape(-1),), pltpu.VMEM((topk,), jnp.int32)
    trim_scratch = ()
    if _trim():
        top = jnp.max(rows.reshape(blocks, BLOCK * topk), axis=1).astype(jnp.int32)
        inputs += (jnp.pad(top, (0, padded - blocks + LANES), constant_values=-1),)
        trim_scratch = (pltpu.VMEM((padded + LANES,), jnp.int32),)
    pos, mem, cnt = pl.kernel(
        functools.partial(
            _union_kernel,
            trim=bool(trim_scratch),
            topk=topk,
            words=words,
            num_waves=waves,
            num_workers=workers,
            last=blocks - 1,
            pmask=(1 << (max(positions, 2).bit_length() - 1)) - 1,
            mem_stride=mem_stride,
            emit_transpose=_emit_transpose(),
            split_slot=split_slot,
            per=per,
        ),
        out_type=(
            jax.ShapeDtypeStruct((padded * cap,), jnp.int32),
            jax.ShapeDtypeStruct((padded * mem_stride + per * PIECE,), jnp.int32),
            jax.ShapeDtypeStruct((padded * LANES,), jnp.int32),
        ),
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM((bits,), jnp.int32),
            idx_scratch,
            pltpu.VMEM((cap,), jnp.int32),
            pltpu.VMEM((cap,), jnp.int32),
            pltpu.VMEM((LANES,), jnp.int32),
            *trim_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        name=f"dsa_block_union_r{n}_k{topk}_w{words}"
        + ("_t" if trim_scratch else "")
        + ("_tr" if tile_rows else "")
        + ("_et" if _emit_transpose() else "")
        + (f"_ss{per}" if split_slot else ""),
    )(*inputs)
    if not mem_strided:
        mem = mem.reshape(padded, cap)[:blocks, :UNION_CAP]
    cnt = cnt.reshape(padded, LANES)[:blocks]
    if split_slot:
        return pos, mem, cnt[:, 0], cnt[:, 1]
    return pos, mem, cnt[:, 0]


def _pack_kernel(
    pos_hbm,
    off_hbm,
    steps_hbm,
    base_hbm,
    pt_hbm,
    out_hbm,
    piece_vmem,
    off_vmem,
    steps_vmem,
    base_vmem,
    pt_vmem,
    *,
    page: int,
    num_waves: int,
    num_workers: int,
    blocks: int,
    pieces: int,
):
    flat = _flat_subcore()
    pshift = page.bit_length() - 1
    cap = UNION_CAP + LANES
    pltpu.sync_copy(off_hbm, off_vmem)
    pltpu.sync_copy(steps_hbm, steps_vmem)
    pltpu.sync_copy(base_hbm, base_vmem)
    pltpu.sync_copy(pt_hbm, pt_vmem)

    @pl.loop(0, num_waves)
    def _(w):
        blk = w * num_workers + flat
        blk_c = jnp.minimum(blk, blocks - 1)
        off = off_vmem[pl.ds(blk_c, LANES)][0]
        base = base_vmem[pl.ds(blk_c, LANES)][0]
        steps = jnp.where(blk < blocks, steps_vmem[pl.ds(blk_c, LANES)][0], 0)
        for s in range(UNION_CAP // PIECE):
            # A batch past `pieces` takes the per-query kernel but still runs this;
            # with bounds checks off, a write past the output clobbers other HBM.

            @pl.when((s < steps) & (off + s < pieces))
            def _(s=s, off=off, base=base, blk_c=blk_c):
                pltpu.sync_copy(
                    pos_hbm.at[pl.ds(blk_c * cap + s * PIECE, PIECE)], piece_vmem
                )

                def translate(i):
                    p = piece_vmem[pl.ds(i * LANES, LANES)]
                    pg = plsc.load_gather(pt_vmem, [base + jnp.right_shift(p, pshift)])
                    piece_vmem[pl.ds(i * LANES, LANES)] = pg * page + jnp.bitwise_and(
                        p, page - 1
                    )

                plsc.parallel_loop(0, PIECE // LANES, unroll=4)(translate)
                pltpu.sync_copy(piece_vmem, out_hbm.at[pl.ds((off + s) * PIECE, PIECE)])


@functools.partial(jax.jit, static_argnames=("total_rows", "page"))
def pack_union_rows(
    pos_raw: jax.Array,  # block_union's raw lists
    off: jax.Array,  # i32[blocks]: a block's first piece
    steps: jax.Array,  # i32[blocks]: its pieces
    base: jax.Array,  # i32[blocks]: its request's first page-table entry
    page_table: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    *,
    total_rows: int,
    page: int,
) -> jax.Array:
    """``i32[total_rows]`` physical cache rows: block b's piece s at rows
    ``(off[b] + s) * PIECE``. Rows past the last piece stay unwritten."""
    blocks = off.shape[0]
    mesh, workers = _mesh_workers()

    def pad(x):
        return jnp.pad(x.astype(jnp.int32), (0, (-x.shape[0]) % LANES + LANES))

    offp, stepsp, basep, ptp = pad(off), pad(steps), pad(base), pad(page_table)
    return pl.kernel(
        functools.partial(
            _pack_kernel,
            page=page,
            num_waves=-(-blocks // workers),
            num_workers=workers,
            blocks=blocks,
            pieces=total_rows // PIECE,
        ),
        out_type=jax.ShapeDtypeStruct((total_rows,), jnp.int32),
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM((PIECE,), jnp.int32),
            pltpu.VMEM(offp.shape, jnp.int32),
            pltpu.VMEM(stepsp.shape, jnp.int32),
            pltpu.VMEM(basep.shape, jnp.int32),
            pltpu.VMEM(ptp.shape, jnp.int32),
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        name=f"dsa_union_pack_b{blocks}_p{ptp.shape[0]}",
    )(pos_raw, offp, stepsp, basep, ptp)


def union_plan(
    topk_indices: jax.Array,  # i32[tokens, topk]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    page_size: int,
    mean_pieces: int = _MEAN_PIECES,
    mem_strided: bool = False,
    tile_rows: bool = False,
    split_slot: bool = False,
) -> tuple:
    """Everything of the union path that depends only on the rows and the page
    table: ``(ok, rows, mem, cnt, step_block, step_local, step_first, step_last,
    num_valid)``. ``ok`` False: the batch must take the per-query kernel (a block
    spans two requests, a union passes UNION_CAP, or the packed rows overflow
    ``mean_pieces`` per block). union_attention's ``split`` takes every plan that
    fits. ``split_slot`` (needs ``mem_strided``): split_slot_layout's pieces, and
    its ``pairs`` appended to the plan."""
    num_tokens = topk_indices.shape[0]
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    blocks = num_tokens // BLOCK
    total_rows = blocks * mean_pieces * PIECE
    total_steps = total_rows // PIECE
    if split_slot and not mem_strided:
        raise ValueError("the split-slot layout needs the strided membership words")
    pos_raw, mem, cnt, *pairs = block_union(
        topk_indices, positions=pages_per_seq * page_size, mem_strided=mem_strided,
        tile_rows=tile_rows, split_slot=split_slot,
        per=_pieces_per_step(3) if split_slot else 0,
    )  # fmt: skip
    # A block with no pick still takes one (fully masked) step: its outputs are written.
    steps = jnp.maximum((cnt + PIECE - 1) // PIECE, 1).astype(jnp.int32)
    off = (jnp.cumsum(steps) - steps).astype(jnp.int32)
    ends = cu_q_lens[1:]
    real = jnp.arange(max_num_seqs) < distribution[2]
    # Positions are per request: every block must lie in one.
    aligned = jnp.all(jnp.where(real[:-1], ends[:-1] % BLOCK == 0, True))
    ok = aligned & (jnp.max(cnt) <= UNION_CAP) & (jnp.sum(steps) <= total_steps)
    first_token = jnp.arange(blocks, dtype=jnp.int32) * BLOCK
    seq = jnp.sum(first_token[:, None] >= ends[None, :], axis=1)
    base = (jnp.minimum(seq, max_num_seqs - 1) * pages_per_seq).astype(jnp.int32)
    rows = pack_union_rows(
        pos_raw, off, steps, base, page_indices, total_rows=total_rows, page=page_size
    )
    gs = jnp.arange(total_steps, dtype=jnp.int32)
    blk = jnp.sum(gs[:, None] >= (off + steps)[None, :], axis=1).astype(jnp.int32)
    live = blk < blocks
    blk = jnp.minimum(blk, blocks - 1)
    local = jnp.where(live, gs - off[blk], -1).astype(jnp.int32)
    first = (local == 0).astype(jnp.int32)
    last = (live & (local == steps[blk] - 1)).astype(jnp.int32)
    num_valid = (jnp.minimum(jnp.sum(steps), total_steps) * PIECE).astype(jnp.int32)
    plan = ok, rows, mem, cnt.astype(jnp.int32), blk, local, first, last, num_valid
    return plan + tuple(pairs)


def _slot_steps(pieces, pairs, per: int):
    """Scoring steps of a split-slot block: ``pieces`` with ``pairs`` split pairs
    (two pieces, one slot each), ``per`` slots a step, a pair ending a step."""
    return jnp.maximum((pieces - pairs + per - 1) // per, pairs)


def _slot_step(j, pieces, pairs, per: int) -> tuple:
    """Step ``j`` of such a block: ``(first piece, slots - 1, split)``. Shared pieces
    fill the steps in order, ``per`` a step or ``per - 1`` beside a pair; the last
    ``pairs`` steps end in one."""
    shared = pieces - 2 * pairs
    plain = _slot_steps(pieces, pairs, per) - pairs
    k = j - plain
    split = k >= 0
    first = jnp.where(split, jnp.minimum(per * plain + (per - 1) * k, shared), per * j)
    n = jnp.minimum(jnp.where(split, per - 1, per), shared - first)
    return first + 2 * jnp.maximum(k, 0), n + split - 1, split.astype(jnp.int32)


def _ceil_pieces(n):
    return (n + PIECE - 1) // PIECE


def _slot_counts(n_s, n_a, n_b, per: int) -> tuple:
    """split_slot_layout's per-block counts from the class sizes (keys of both row
    halves, of the first only, of the second only): ``(shared pieces, pairs, fill
    of the first half, fill of the second)``; a fill is the own keys (that half's
    last) in the shared pieces' free slots."""
    s = _ceil_pieces(n_s)
    room = s * PIECE - n_s

    def rem(n):
        return jnp.where(n > 0, n - PIECE * ((n - 1) // PIECE), 0)

    best = None
    for fa, fb in ((0, 0), (rem(n_a), 0), (0, rem(n_b)), (rem(n_a), rem(n_b))):
        oa, ob = _ceil_pieces(n_a - fa), _ceil_pieces(n_b - fb)
        # Fewest slots, then fewest pieces; the first such choice.
        score = (s + jnp.maximum(oa, ob)) * 64 + oa + ob
        score = jnp.where(fa + fb <= room, score, jnp.iinfo(jnp.int32).max)
        cand = (score, fa, fb, oa, ob)
        if best is None:
            best = cand
        else:
            take = cand[0] < best[0]
            best = tuple(jnp.where(take, c, b) for c, b in zip(cand, best))
    _, fa, fb, oa, ob = best
    pairs = jnp.minimum(oa, ob)
    shared = s + jnp.abs(oa - ob)
    # A block without picks keeps one (masked) piece.
    shared = jnp.where(shared + pairs == 0, 1, shared)
    return shared, pairs, fa, fb


def _spread_pads(slot, block, positions: int):
    """block_union's padding position for list slot ``slot`` of ``block``: distinct
    within a piece (positions >= PIECE); one repeated row is a SparseCore read hot
    spot."""
    pmask = (1 << (max(positions, 2).bit_length() - 1)) - 1
    return jnp.bitwise_and(slot * 40503 + block * 977, pmask)


def split_slot_layout(pos, mem, cnt, *, per: int, positions: int) -> tuple:
    """SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_SLOT's order of block_union's ``(pos, mem,
    cnt)`` (strided words), in XLA: ``(pos, mem, cnt, pairs)``. A block's keys used
    by both row halves fill shared pieces (scored by both), then those pieces' free
    slots take own keys; the rest of each half's keys fill own pieces, paired: a
    pair is the last slot of a step, its first half's piece then its second's (an
    unpaired own piece is shared, masked for the other half). Pads: word 0 and
    _spread_pads at their slot (lists past their live pieces may be unwritten:
    SGLANG_TPU_DSA_BLOCK_UNION_TRIM). ``cnt``: pieces * PIECE, or past
    UNION_CAP when they or the union do not fit; ``pairs``: i32[blocks]. The
    layout a split-slot dsa_block_union emit writes."""
    blocks = cnt.shape[0]
    cap = UNION_CAP + LANES
    padded = pos.shape[0] // cap
    pos2 = pos.reshape(padded, cap)[:blocks]
    words = mem[: padded * MEM_STRIDE].reshape(padded, MEM_STRIDE)[:blocks, :cap]
    n = jnp.minimum(cnt, UNION_CAP)[:, None]
    slot = jnp.arange(cap, dtype=jnp.int32)[None, :]
    live = slot < n
    low, high = (words & 0xFF) != 0, (words & 0xFF00) != 0
    both, own_a, own_b = live & low & high, live & low & ~high, live & ~low & high

    def rank(m):
        return jnp.cumsum(m, axis=1, dtype=jnp.int32) - 1

    r_s, r_a, r_b = rank(both), rank(own_a), rank(own_b)
    n_s, n_a, n_b = (
        jnp.sum(m, axis=1, dtype=jnp.int32)[:, None] for m in (both, own_a, own_b)
    )
    shared, pairs, fa, fb = _slot_counts(n_s, n_a, n_b, per)
    s = _ceil_pieces(n_s)
    plain = _slot_steps(shared + 2 * pairs, pairs, per) - pairs
    fill_a, fill_b = own_a & (r_a >= n_a - fa), own_b & (r_b >= n_b - fb)
    # Logical shared slots, then own (piece, offset) and whether that piece pairs.
    logical = jnp.where(both, r_s, n_s + r_a - (n_a - fa))
    logical = jnp.where(fill_b, n_s + fa + r_b - (n_b - fb), logical)
    r_own = jnp.where(own_a, r_a, r_b)
    k_own, off_own = r_own // PIECE, r_own % PIECE
    in_pair = (own_a & ~fill_a | own_b & ~fill_b) & (k_own < pairs)
    extra = (own_a & ~fill_a | own_b & ~fill_b) & (k_own >= pairs)
    logical = jnp.where(extra, (s + k_own - pairs) * PIECE + off_own, logical)
    sp, off = logical // PIECE, logical % PIECE
    split_before = jnp.where(sp >= per * plain, (sp - per * plain) // (per - 1), 0)
    dest = (sp + 2 * split_before) * PIECE + off
    end = jnp.minimum(per * plain + (per - 1) * (k_own + 1), shared)
    pair_piece = end + 2 * k_own + own_b.astype(jnp.int32)
    dest = jnp.where(in_pair, pair_piece * PIECE + off_own, dest)
    dest = jnp.where(live, dest, cap)  # dropped
    rows = jnp.broadcast_to(jnp.arange(blocks, dtype=jnp.int32)[:, None], dest.shape)
    pos_d = _spread_pads(slot, rows, positions).at[rows, dest].set(pos2, mode="drop")
    mem_d = (
        jnp.zeros((blocks, MEM_STRIDE), jnp.int32)
        .at[rows, dest]
        .set(words, mode="drop")
    )
    pieces = (shared + 2 * pairs)[:, 0]
    fits = (cnt <= UNION_CAP) & (pieces <= UNION_CAP // PIECE)
    pos_d = jnp.pad(pos_d, ((0, padded - blocks), (0, 0))).reshape(-1)
    # The kernel's (per + 1)-piece membership window may read past the last block.
    mem_d = jnp.pad(
        mem_d.reshape(-1), (0, (padded - blocks) * MEM_STRIDE + per * PIECE)
    )
    cnt_d = jnp.where(fits, pieces * PIECE, UNION_CAP + PIECE).astype(jnp.int32)
    return pos_d, mem_d, cnt_d, pairs[:, 0].astype(jnp.int32)


def _score_kernel(
    block_ref,
    local_ref,
    first_ref,
    last_ref,
    cnt_ref,
    q_ref,  # [BLOCK, heads, head_dim]
    nope_ref,  # u8[PIECE * 4, 128]
    rope_ref,  # [PIECE, 128]
    mem_ref,  # i32[PIECE]
    *refs,
    scale: float,
    k_scale: float,
    return_lse: bool,
):
    if return_lse:
        o_ref, lse_ref, acc, m, l = refs
    else:
        o_ref, acc, m, l = refs
        lse_ref = None
    heads, head_dim = q_ref.shape[1], q_ref.shape[2]
    rows = BLOCK * heads
    g = pl.program_id(0)
    local = local_ref[g]

    @pl.when(first_ref[g] == 1)
    def _():
        acc[...] = jnp.zeros_like(acc)
        m[...] = jnp.full_like(m, _NEG)
        l[...] = jnp.zeros_like(l)

    @pl.when(local >= 0)
    def _():
        q = q_ref[...].reshape(rows, head_dim)
        live_n = cnt_ref[block_ref[g]] - local * PIECE
        nope = _fp8_nope(nope_ref, PIECE)
        rope = pltpu.bitcast(rope_ref[...], jnp.float8_e4m3fn)
        k = jnp.concatenate([nope, rope], axis=-1)
        # Padding slots hold arbitrary cache rows: zero them (0 * NaN in PV).
        k = jnp.where(lax.broadcasted_iota(jnp.int32, k.shape, 0) < live_n, k, 0)
        s = jnp.einsum("nd,md->nm", q, k, preferred_element_type=jnp.float32)
        s *= scale
        qi = lax.broadcasted_iota(jnp.int32, (BLOCK, PIECE), 0)
        si = lax.broadcasted_iota(jnp.int32, (BLOCK, PIECE), 1)
        member = jnp.bitwise_and(jnp.right_shift(mem_ref[...][None, :], qi), 1) == 1
        live = jnp.repeat(member & (si < live_n), heads, axis=0)
        s = jnp.where(live, s, _NEG)
        m_new = jnp.maximum(m[...], jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m[...] - m_new)
        p = jnp.where(live, jnp.exp(s - m_new), 0.0)
        pv = jnp.einsum(
            "nm,md->nd", p, k[:, :NOPE_DIM], preferred_element_type=jnp.float32
        )
        acc[...] = acc[...] * alpha + pv
        l[...] = l[...] * alpha + jnp.sum(p, axis=1, keepdims=True)
        m[...] = m_new

    @pl.when(last_ref[g] == 1)
    def _():
        l_sum = l[...]
        out = (acc[...] * k_scale) * pltpu.reciprocal(
            jnp.maximum(l_sum, 1e-30), approx=True
        )
        o_ref[...] = out.astype(o_ref.dtype).reshape(BLOCK, heads, NOPE_DIM)
        if lse_ref is not None:
            # The per-query kernel's floor for a row without keys.
            lse = jnp.where(
                l_sum > 0, m[...] + jnp.log(jnp.maximum(l_sum, 1e-30)), _NEG
            )
            _store_lse(lse_ref, lse)


def _store_lse(lse_ref, lse):
    """A block's lse ``[BLOCK * heads, 1]`` (token-major rows) into ``lse_ref``:
    ``[BLOCK, heads, 1]``, or lane-dense ``[BLOCK, heads]`` (_lse_out)."""
    if lse_ref.ndim == 3:
        lse_ref[...] = lse.reshape(lse_ref.shape)
        return
    tokens, heads = lse_ref.shape
    # Row t * heads + h to row t, lane h: each row's value kept at its head's lane
    # only, then summed over the heads (exact: one value plus zeros).
    wide = jnp.broadcast_to(lse, (tokens * heads, _TC_LANES))
    wide = wide.reshape(tokens, heads, _TC_LANES)
    head = lax.broadcasted_iota(jnp.int32, (heads, _TC_LANES), 0)
    lane = lax.broadcasted_iota(jnp.int32, (heads, _TC_LANES), 1)
    lse_ref[...] = jnp.sum(jnp.where(head == lane, wide, 0.0), axis=1)[:, :heads]


def _store_lse_heads(lse_ref, lse):
    """A block's lse ``[BLOCK * heads, 1]`` in head-major half rows (half, head,
    token) into lane-dense ``lse_ref [BLOCK, heads]``."""
    tokens, heads = lse_ref.shape
    half = tokens // 2
    head = lax.broadcasted_iota(jnp.int32, (heads, 1, _TC_LANES), 0)
    lane = lax.broadcasted_iota(jnp.int32, (heads, 1, _TC_LANES), 2)
    for h in range(2):
        # Row (head, token) to row token, lane head: a sum over the leading head dim.
        col = lse[h * half * heads : (h + 1) * half * heads]
        wide = jnp.broadcast_to(col, (half * heads, _TC_LANES)).reshape(
            heads, half, _TC_LANES
        )
        dense = jnp.sum(jnp.where(head == lane, wide, 0.0), axis=0)
        lse_ref[h * half : (h + 1) * half, :] = dense[:, :heads]


def _lse_out(num_tokens: int, heads: int, at_block, dense: bool) -> tuple:
    """The lse output's (BlockSpec, shape): f32[T, heads, 1], or with ``dense``
    f32[T, heads] (a [..., 1] array pads every value to 128 lanes in HBM)."""
    if dense:
        return (
            pl.BlockSpec((BLOCK, heads), lambda *a: at_block(*a)[:2]),
            jax.ShapeDtypeStruct((num_tokens, heads), jnp.float32),
        )
    return (
        pl.BlockSpec((BLOCK, heads, 1), at_block),
        jax.ShapeDtypeStruct((num_tokens, heads, 1), jnp.float32),
    )


def _pair_tables(cnt: jax.Array, total_steps: int, per: int = 2) -> tuple:
    """``per`` pieces per grid step: ``(blk, local_a, has_b, piece_0 .. piece_per-1,
    first, last)`` per step. A block's pieces group in order; its last step takes
    the rest; ``has_b`` counts a step's pieces after the first, slots past them
    repeat its last piece. Dead steps have ``local_a`` -1 and re-read piece 0."""
    blocks = cnt.shape[0]
    steps = jnp.maximum((cnt + PIECE - 1) // PIECE, 1).astype(jnp.int32)
    off = (jnp.cumsum(steps) - steps).astype(jnp.int32)
    pairs = (steps + per - 1) // per
    poff = (jnp.cumsum(pairs) - pairs).astype(jnp.int32)
    gp = jnp.arange(total_steps // per + blocks, dtype=jnp.int32)
    blk = jnp.sum(gp[:, None] >= (poff + pairs)[None, :], axis=1).astype(jnp.int32)
    live = blk < blocks
    blk = jnp.minimum(blk, blocks - 1)
    j = gp - poff[blk]
    local_a = jnp.where(live, per * j, -1).astype(jnp.int32)
    has_b = jnp.where(live, jnp.minimum(steps[blk] - per * j, per) - 1, 0)
    has_b = has_b.astype(jnp.int32)
    piece_a = jnp.where(live, off[blk] + per * j, 0).astype(jnp.int32)
    pieces = [(piece_a + jnp.minimum(has_b, k)).astype(jnp.int32) for k in range(per)]
    first = (live & (j == 0)).astype(jnp.int32)
    last = (live & (j == pairs[blk] - 1)).astype(jnp.int32)
    return blk, local_a, has_b, *pieces, first, last


def _split_slot_tables(cnt, pairs, total_steps: int, per: int) -> tuple:
    """_pair_tables for a split-slot plan (``pairs`` per block), then ``split``: the
    step's last slot is a pair (its second half's piece follows the first's)."""
    blocks = cnt.shape[0]
    pieces = jnp.maximum(_ceil_pieces(cnt), 1).astype(jnp.int32)
    off = (jnp.cumsum(pieces) - pieces).astype(jnp.int32)
    steps = _slot_steps(pieces, pairs, per).astype(jnp.int32)
    soff = (jnp.cumsum(steps) - steps).astype(jnp.int32)
    # A block takes at most ceil(pieces / 2) steps.
    gp = jnp.arange(total_steps // 2 + blocks, dtype=jnp.int32)
    blk = jnp.sum(gp[:, None] >= (soff + steps)[None, :], axis=1).astype(jnp.int32)
    live = blk < blocks
    blk = jnp.minimum(blk, blocks - 1)
    j = gp - soff[blk]
    start, extra, split = _slot_step(j, pieces[blk], pairs[blk], per)
    local = jnp.where(live, start, -1).astype(jnp.int32)
    has_b = jnp.where(live, extra, 0).astype(jnp.int32)
    piece_a = jnp.where(live, off[blk] + start, 0).astype(jnp.int32)
    pcs = [(piece_a + jnp.minimum(has_b, k)).astype(jnp.int32) for k in range(per)]
    first = (live & (j == 0)).astype(jnp.int32)
    last = (live & (j == steps[blk] - 1)).astype(jnp.int32)
    split = jnp.where(live, split, 0).astype(jnp.int32)
    return blk, local, has_b, *pcs, first, last, split


def _pair_score_kernel(
    block_ref,
    local_ref,
    has_b_ref,
    piece_a_ref,
    piece_b_ref,
    first_ref,
    last_ref,
    cnt_ref,
    q_ref,  # [BLOCK, heads, head_dim]
    nope_a_ref,  # u8[PIECE * 4, 128]
    rope_a_ref,  # [PIECE, 128]
    mem_a_ref,  # i32[PIECE]
    nope_b_ref,
    rope_b_ref,
    mem_b_ref,
    *refs,
    scale: float,
    k_scale: float,
    return_lse: bool,
    row_halves: bool,
    fp8_qk: bool = False,
    fp8_pv: bool = False,
):
    """_score_kernel over two consecutive pieces of a block per step: each piece's
    flash update runs in order with the same arithmetic, but the pieces' matmuls
    and masks are independent, so one piece's MXU work overlaps the other's
    vector work. ``row_halves`` splits the rows in two, issues the next half's QK
    ahead of this half's softmax, transposes the keys once per piece and drops
    the mask select from exp; same bits.

    ``fp8_qk`` and ``fp8_pv`` need ``row_halves``. ``fp8_qk``: FP8 query rows,
    each scaled so its max maps to FP8_MAX once per block, against the FP8 cache
    keys. ``fp8_pv``: P in FP8 as exp(s - m + _P_FP8_LOG) (<= FP8_MAX; acc and l
    carry the same factor). Softmax and accumulation stay f32; not bit-equal to
    the BF16 path."""
    if return_lse:
        o_ref, lse_ref, acc, m, l, *q8_refs = refs
    else:
        o_ref, acc, m, l, *q8_refs = refs
        lse_ref = None
    heads, head_dim = q_ref.shape[1], q_ref.shape[2]
    halves = 2 if row_halves else 1
    rows, queries = BLOCK * heads // halves, BLOCK // halves
    g = pl.program_id(0)
    local = local_ref[g]

    @pl.when(first_ref[g] == 1)
    def _():
        acc[...] = jnp.zeros_like(acc)
        m[...] = jnp.full_like(m, _NEG)
        l[...] = jnp.zeros_like(l)
        if fp8_qk:
            _quantize_query_rows(q_ref, *q8_refs, scale=scale)

    def keys(nope_ref, rope_ref, mem_ref, piece_local):
        live_n = cnt_ref[block_ref[g]] - piece_local * PIECE
        nope = _fp8_nope(nope_ref, PIECE)
        rope = pltpu.bitcast(rope_ref[...], jnp.float8_e4m3fn)
        k = jnp.concatenate([nope, rope], axis=-1)
        # Padding slots hold arbitrary cache rows: zero them (0 * NaN in PV).
        k = jnp.where(lax.broadcasted_iota(jnp.int32, k.shape, 0) < live_n, k, 0)
        qi = lax.broadcasted_iota(jnp.int32, (BLOCK, PIECE), 0)
        si = lax.broadcasted_iota(jnp.int32, (BLOCK, PIECE), 1)
        member = jnp.bitwise_and(jnp.right_shift(mem_ref[...][None, :], qi), 1) == 1
        live = (member & (si < live_n))[:, None, :]
        return k, k.T if row_halves else None, live

    def scores(piece, half):
        k, k_t, live = piece
        if fp8_qk:
            q8_ref, qs_ref = q8_refs
            at = pl.ds(half * rows, rows)
            s = jnp.dot(q8_ref[at, :], k_t, preferred_element_type=jnp.float32)
            s *= qs_ref[at, :]
        else:
            q = q_ref[half * queries : (half + 1) * queries].reshape(rows, head_dim)
            if k_t is None:
                s = jnp.einsum("nd,md->nm", q, k, preferred_element_type=jnp.float32)
            else:
                s = jnp.dot(q, k_t, preferred_element_type=jnp.float32)
            s *= scale
        live = live[half * queries : (half + 1) * queries]
        return jnp.where(live, s.reshape(queries, heads, PIECE), _NEG)

    def update(piece, half, s3, m_prev, acc_prev, l_prev):
        k, _, live = piece
        m_new = jnp.maximum(
            m_prev, jnp.max(s3.reshape(rows, PIECE), axis=1, keepdims=True)
        )
        alpha = jnp.exp(m_prev - m_new)
        if row_halves:
            # Masked scores are _NEG, so exp gives 0 there for any finite max; a row
            # with no live key yet subtracts 0 instead, so its exp(_NEG) is 0 too.
            m_top = m_new - _P_FP8_LOG if fp8_pv else m_new
            m_exp = jnp.where(m_new > _NEG, m_top, 0.0)
            p = jnp.exp(s3 - m_exp.reshape(queries, heads, 1))
        else:
            p = jnp.where(live, jnp.exp(s3 - m_new.reshape(BLOCK, heads, 1)), 0.0)
        p = p.reshape(rows, PIECE)
        pv = jnp.einsum(
            "nm,md->nd",
            p.astype(FP8) if fp8_pv else p,
            k[:, :NOPE_DIM],
            preferred_element_type=jnp.float32,
        )
        return (
            m_new,
            acc_prev * alpha + pv,
            l_prev * alpha + jnp.sum(p, axis=1, keepdims=True),
        )

    def run(two):
        pieces = [keys(nope_a_ref, rope_a_ref, mem_a_ref, local)]
        if two:
            pieces.append(keys(nope_b_ref, rope_b_ref, mem_b_ref, local + 1))
        s = [scores(piece, 0) for piece in pieces]
        for half in range(halves):
            # The next half's QK goes first: it overlaps this half's vector work.
            s_next = (
                [scores(piece, half + 1) for piece in pieces]
                if half + 1 < halves
                else []
            )
            at = pl.ds(half * rows, rows)
            state = (m[at, :], acc[at, :], l[at, :])
            for piece, s_piece in zip(pieces, s):
                state = update(piece, half, s_piece, *state)
            m[at, :], acc[at, :], l[at, :] = state
            s = s_next

    two = has_b_ref[g] == 1
    pl.when((local >= 0) & two)(lambda: run(True))
    pl.when((local >= 0) & jnp.logical_not(two))(lambda: run(False))

    @pl.when(last_ref[g] == 1)
    def _():
        l_sum = l[...]
        out = (acc[...] * k_scale) * pltpu.reciprocal(
            jnp.maximum(l_sum, 1e-30), approx=True
        )
        o_ref[...] = out.astype(o_ref.dtype).reshape(BLOCK, heads, NOPE_DIM)
        if lse_ref is not None:
            lse = jnp.where(
                l_sum > 0, m[...] + jnp.log(jnp.maximum(l_sum, 1e-30)), _NEG
            )
            if fp8_pv:
                # l carries P's FP8 factor.
                lse = jnp.where(l_sum > 0, lse - _P_FP8_LOG, _NEG)
            _store_lse(lse_ref, lse)


def _pair_score_kernel_bf16(
    *refs,
    scale: float,
    k_scale: float,
    return_lse: bool,
    per: int = 2,
    tails: tuple = _TAIL_SIZES,
    head_major: bool = False,
    merged: bool = False,
    split_slot: bool = False,
):
    """FP8 mode 3 of _pair_score_kernel (FP8 query rows and keys, FP8 P, row
    halves): scores leave the MXU as BF16 in base-2 units (log2(e) folded into
    the query scale) and scale, mask, max and exp2 run in BF16; m holds the
    frame F of P = 2^(s - F), so the f32 rescale matches P exactly. A step's
    pieces share one frame and one PV matmul; its last piece is scored over
    ``tails`` keys. Not bit-equal to mode 1. Refs: _pair_tables' (``per`` pieces
    per step) and the counts, the queries, then per piece slot its nope
    ``u8[PIECE * 4, 128]``, rope ``[PIECE, 128]`` and membership ``i32[PIECE]``.
    ``head_major``: q and out blocks are ``[heads, BLOCK, d]`` and a half's rows
    run (head, token), not (token, head); lse lane-dense. Same bits. ``merged``:
    one nope, rope and membership ref of the step's ``per`` adjacent pieces.
    ``split_slot`` (needs ``merged``; refs of ``per + 1`` pieces): a last table,
    ``split``, makes the step's last slot a pair: the second row half scores the
    piece after the first half's last."""
    block_ref, local_ref, has_b_ref = refs[:3]
    first_ref, last_ref = refs[3 + per : 5 + per]
    split_ref = refs[5 + per] if split_slot else None
    keys = 7 + per + split_slot  # the first key ref
    cnt_ref, q_ref = refs[keys - 2 : keys]
    if merged:
        slots = [(*refs[keys : keys + 3], k * PIECE) for k in range(per)]
        refs = refs[keys + 3 :]
    else:
        slots = [(*refs[keys + 3 * k : keys + 3 + 3 * k], 0) for k in range(per)]
        refs = refs[keys + 3 * per :]
    if return_lse:
        o_ref, lse_ref, acc, m, l, q8_ref, qs_ref = refs
    else:
        o_ref, acc, m, l, q8_ref, qs_ref = refs
        lse_ref = None
    heads = q_ref.shape[0 if head_major else 1]
    rows, queries = BLOCK * heads // 2, BLOCK // 2
    g = pl.program_id(0)
    local = local_ref[g]
    cnt = cnt_ref[block_ref[g]]

    @pl.when(first_ref[g] == 1)
    def _():
        acc[...] = jnp.zeros_like(acc)
        m[...] = jnp.full_like(m, _NEG)
        l[...] = jnp.zeros_like(l)
        _quantize_query_rows(
            q_ref, q8_ref, qs_ref, scale=scale / math.log(2.0), head_major=head_major
        )

    def scores(piece, half):
        _, k_t, live = piece
        at = pl.ds(half * rows, rows)
        s = jnp.dot(q8_ref[at, :], k_t, preferred_element_type=jnp.float32)
        s = s.astype(jnp.bfloat16) * qs_ref[at, :].astype(jnp.bfloat16)
        if head_major:
            # Rows (head, token) in whole BF16 tiles of 2 heads: live [2, 1, 2 *
            # queries, n] is a half's token mask twice, broadcast over the tiles.
            s = s.reshape(rows // (2 * queries), 2 * queries, -1)
            return jnp.where(live[half], s, _NEG_BF16)
        live = live[half * queries : (half + 1) * queries]
        return jnp.where(live, s.reshape(queries, heads, -1), _NEG_BF16)

    def run(extra, size):
        # A step's pieces before the last are full; the last may be a partial tail.
        # In a split-slot block any piece may end in pads, and cnt counts whole pieces.
        sources = [(*slots[k], PIECE) for k in range(extra)] + [(*slots[extra], size)]
        split = split_ref is not None
        pieces = [
            _piece_keys(
                nope_ref=nope_ref,
                rope_ref=rope_ref,
                mem_ref=mem_ref,
                live_n=None if split else cnt - (local + i) * PIECE,
                size=n,
                zero_tail=split or i == len(sources) - 1,
                head_major=head_major,
                base=base,
            )
            for i, (nope_ref, rope_ref, mem_ref, base, n) in enumerate(sources)
        ]
        halves = [pieces, pieces]
        if split_ref is not None:
            # The second half's last slot: piece extra + split of the step's window.
            nope_ref, rope_ref, mem_ref, _ = slots[0]
            last_b = _piece_keys(
                nope_ref=nope_ref,
                rope_ref=rope_ref,
                mem_ref=mem_ref,
                live_n=None,
                size=size,
                zero_tail=True,
                head_major=head_major,
                base=pl.multiple_of((extra + split_ref[g]) * PIECE, PIECE),
            )
            halves[1] = pieces[:-1] + [last_b]
        s = [scores(piece, 0) for piece in halves[0]]
        for half in range(2):
            # The next half's QK goes first: it overlaps this half's vector work.
            s_next = [scores(piece, 1) for piece in halves[1]] if half == 0 else []
            at = pl.ds(half * rows, rows)
            m[at, :], acc[at, :], l[at, :] = _bf16_flash_update(
                f_prev=m[at, :],
                acc_prev=acc[at, :],
                l_prev=l[at, :],
                values=[v for v, _, _ in halves[half]],
                scores=s,
            )
            s = s_next

    extra = has_b_ref[g]
    live_last = cnt - (local + extra) * PIECE
    for i, size in enumerate(tails):
        above = live_last > tails[i - 1] if i else True
        fits = above & (live_last <= size) if size < PIECE else above
        for e in reversed(range(per)):
            pl.when((local >= 0) & (extra == e) & fits)(functools.partial(run, e, size))

    @pl.when(last_ref[g] == 1)
    def _():
        l_sum = l[...]
        out = (acc[...] * k_scale) * pltpu.reciprocal(
            jnp.maximum(l_sum, 1e-30), approx=True
        )
        if head_major:
            # Half h's rows (head, token) are tokens h * queries.. of each head.
            out = out.reshape(2, heads, queries, NOPE_DIM)
            o_ref[...] = jnp.concatenate([out[0], out[1]], axis=1).astype(o_ref.dtype)
        else:
            o_ref[...] = out.astype(o_ref.dtype).reshape(BLOCK, heads, NOPE_DIM)
        if lse_ref is not None:
            # log2 of the scores' sum of 2^s is F + log2(l); natural log out.
            lse = (m[...] + jnp.log2(jnp.maximum(l_sum, 1e-30))) * math.log(2.0)
            lse = jnp.where(l_sum > 0, lse, _NEG)
            (_store_lse_heads if head_major else _store_lse)(lse_ref, lse)


def _delta_swap(x, y, shift, mask):
    """Swaps x's bits ``mask << shift`` with y's bits ``mask``."""
    t = ((x >> shift) ^ y) & mask
    return x ^ (t << shift), y ^ t


def _byte_transpose(words: list) -> list:
    """4x4 byte transpose of four int32 words: word c of the result packs byte c
    of words 0..3, word k's in byte k."""
    w0, w1, w2, w3 = words
    # Words 0 / 2 and 1 / 3 swap 16-bit halves, then the pairs swap odd / even bytes.
    a0, a2 = _delta_swap(w0, w2, 16, jnp.int32(0xFFFF))
    a1, a3 = _delta_swap(w1, w3, 16, jnp.int32(0xFFFF))
    o0, o1 = _delta_swap(a0, a1, 8, jnp.int32(0x00FF00FF))
    o2, o3 = _delta_swap(a2, a3, 8, jnp.int32(0x00FF00FF))
    return [o0, o1, o2, o3]


def _fp8_nope(nope_ref, size, base=0):
    """Keys ``base`` .. ``base + size``'s FP8 ``[size, NOPE_DIM]`` nope from gathered
    ``u8[keys * 4, 128]`` rows (a key's 4 chunks per 32-bit word)."""
    if _key_transpose():
        # words[k]: key k of each 4-key group; result c: chunk c of the 4 keys.
        words = nope_ref.bitcast(jnp.int32)
        if not isinstance(base, int):
            # A traced (piece-aligned) base: slice first; strided starts must be static.
            words, base = words.at[pl.ds(base, size)], 0
        words = [words[pl.ds(base + k, size // 4, stride=4), :] for k in range(4)]
        chunks = jnp.concatenate(_byte_transpose(words), axis=-1)
        return pltpu.bitcast(chunks, FP8)
    nope = nope_ref[pl.ds(base * 4, size * 4), :]
    return pltpu.bitcast(nope.reshape(size, NOPE_DIM), FP8)


def _zero_nope_tail(nope, live_n, size):
    """FP8 ``nope`` [size, NOPE_DIM] with rows from ``live_n`` on zeroed, four rows per int32."""
    # Byte k of word row g is key 4 * g + k. An FP8 select needs four times the registers.
    d = live_n - lax.broadcasted_iota(jnp.int32, (size // 4, _TC_LANES), 0) * 4
    rem = jnp.clip(d, 0, 3)
    mask = jnp.where(d >= 4, jnp.int32(-1), (jnp.int32(1) << (rem * 8)) - 1)
    x = pltpu.bitcast(nope, jnp.int32)
    x = jnp.concatenate(
        [x[:, c : c + _TC_LANES] & mask for c in range(0, NOPE_DIM, _TC_LANES)],
        axis=-1,
    )
    return pltpu.bitcast(x, FP8)


def _piece_keys(
    *, nope_ref, rope_ref, mem_ref, live_n, size, zero_tail, head_major=False, base=0
):  # fmt: skip
    """A piece's first ``size`` keys for _pair_score_kernel_bf16, from key ``base``
    of the refs: FP8 nope values ``[size, NOPE_DIM]``, transposed FP8 keys
    ``[head_dim, size]``, and the live mask ``bool[BLOCK, 1, size]``
    (``head_major``: ``[2, 1, BLOCK, size]``, by row half). ``live_n`` None (a
    split-slot piece): live keys come first and pads have membership word 0."""
    words = mem_ref[pl.ds(base, size)]
    nope = _fp8_nope(nope_ref, size, base=base)
    rope = pltpu.bitcast(rope_ref[pl.ds(base, size), :], FP8)
    k_t = jnp.concatenate([nope, rope], axis=-1).T
    if zero_tail:
        # Padding slots hold arbitrary cache rows: zero the PV value rows
        # (0 * NaN in PV); QK already masks pad columns via ``live``.
        ln = live_n
        if ln is None:
            ln = jnp.sum((words[None, :] != 0).astype(jnp.int32), axis=1, keepdims=True)
        nope = _zero_nope_tail(nope, ln, size)
    if head_major:
        # Per row half, its tokens' masks twice: one BF16 tile of a 2-head row pair.
        shape = (2, 1, BLOCK, size)
        qi = lax.broadcasted_iota(jnp.int32, shape, 0) * (BLOCK // 2)
        qi = qi + lax.broadcasted_iota(jnp.int32, shape, 2) % (BLOCK // 2)
        member = (
            jnp.bitwise_and(jnp.right_shift(words.reshape(1, 1, 1, size), qi), 1) == 1
        )
        if live_n is not None:
            member = member & (lax.broadcasted_iota(jnp.int32, shape, 3) < live_n)
        return nope, k_t, member
    qi = lax.broadcasted_iota(jnp.int32, (BLOCK, size), 0)
    member = jnp.bitwise_and(jnp.right_shift(words[None, :], qi), 1) == 1
    if live_n is not None:
        member = member & (lax.broadcasted_iota(jnp.int32, (BLOCK, size), 1) < live_n)
    return nope, k_t, member[:, None, :]


def _bf16_flash_update(*, f_prev, acc_prev, l_prev, values, scores):
    """One flash step of FP8 mode 3 over a step's pieces (``scores``
    bf16[queries, heads, n] each, base 2, masked to _NEG_BF16): one frame, one
    PV matmul. Returns the new (frame, acc, l)."""
    queries, heads = scores[0].shape[:2]
    rows = queries * heads
    row_max = functools.reduce(
        jnp.maximum,
        [jnp.max(s.reshape(rows, -1), axis=1, keepdims=True) for s in scores],
    )
    f_new = jnp.maximum(
        f_prev, _round_up_bf16(row_max.astype(jnp.float32) - _P_FP8_LOG2)
    )
    f_exp = jnp.where(f_new > _NO_FRAME, f_new, 0.0).astype(jnp.bfloat16)
    ps = [
        jnp.exp2(s - f_exp.reshape(queries, heads, 1)).reshape(rows, -1) for s in scores
    ]
    pv = jnp.dot(
        jnp.concatenate([p.astype(FP8) for p in ps], axis=1),
        jnp.concatenate(values, axis=0),
        preferred_element_type=jnp.float32,
    )
    # BF16 adds down to one 128-lane partial per row, then f32.
    p_sum = _tree_add(
        [p[:, i : i + 128] for p in ps for i in range(0, p.shape[1], 128)]
    )
    alpha = jnp.exp2(f_prev - f_new)
    l_new = l_prev * alpha + jnp.sum(p_sum.astype(jnp.float32), axis=1, keepdims=True)
    return f_new, acc_prev * alpha + pv, l_new


def _round_up_bf16(x):
    """``x`` rounded toward +inf to a BF16 value (kept f32)."""
    bits = lax.bitcast_convert_type(x, jnp.int32)
    bits = jnp.where(x > 0, bits + 0xFFFF, bits) & jnp.int32(-0x10000)
    return lax.bitcast_convert_type(bits, jnp.float32)


def _tree_add(parts):
    while len(parts) > 1:
        odd = [parts[-1]] if len(parts) % 2 else []
        parts = [a + b for a, b in zip(parts[::2], parts[1::2])] + odd
    return parts[0]


def _live_steps(cnt: jax.Array, per: int = 2, pairs=None) -> jax.Array:
    """_pair_tables' (with ``pairs``, _split_slot_tables') live steps (they come
    first; dead steps trail)."""
    steps = jnp.maximum((cnt + PIECE - 1) // PIECE, 1)
    if pairs is not None:
        return jnp.sum(_slot_steps(steps, pairs, per)).astype(jnp.int32)
    return jnp.sum((steps + per - 1) // per).astype(jnp.int32)


def _quantize_query_rows(q_ref, q8_ref, qs_ref, *, scale, head_major=False):
    """Per-row FP8 query (SGLANG_TPU_DSA_FP8_QK_PV's scaling): the row's max maps
    to FP8_MAX; ``qs_ref`` takes the row's dequantization scale times ``scale``.
    ``head_major``: ``q_ref [heads, BLOCK, d]`` to rows (half, head, token)."""
    if head_major:
        # f32 halves are whole sublane tiles: the row order costs no relayout.
        qf = q_ref[...].astype(jnp.float32)
        half = qf.shape[1] // 2
        qf = jnp.concatenate(
            [
                qf[:, :half].reshape(-1, qf.shape[2]),
                qf[:, half:].reshape(-1, qf.shape[2]),
            ],
            axis=0,
        )
    else:
        qf = q_ref[...].reshape(q8_ref.shape).astype(jnp.float32)
    amax = jnp.max(jnp.abs(qf), axis=1, keepdims=True)
    q_scale = jnp.where(amax > 0, amax / FP8_MAX, 1.0)
    q8_ref[...] = jnp.clip(qf / q_scale, -FP8_MAX, FP8_MAX).astype(FP8)
    qs_ref[...] = q_scale * scale


@functools.cache
def _log_traced(tokens: int, heads: int, fp8: int) -> None:
    # Trace time, once per shape: which scoring a compiled graph holds.
    logger.info(
        "block-union scoring traced: %d tokens, %d heads, fp8=%d", tokens, heads, fp8
    )


def union_fp8_supported(heads: int) -> bool:
    """Whether FP8 scoring can take a call with ``heads`` heads (row halves of
    whole FP8 sublane tiles, for the query and P); other calls keep BF16."""
    return (BLOCK * heads // 2) % _FP8_ROW_TILE == 0


def _paired_scores(
    q, nope, rope, mem, cnt, total_steps,
    *, sm_scale, k_scale, return_lse, row_halves, fp8_qk=False, fp8_pv=False,
    bf16_softmax=False, live_grid=False, tables=None, into=None, per=2,
    lse_dense=False, mem_steps=UNION_CAP // PIECE, head_major=False, merged=False,
    pairs=None,
):  # fmt: skip
    """``tables``: one block range's ``(_range_tables tables, live steps)``, else
    every block's; ``pairs``: a split-slot plan's (split_slot_layout; needs
    ``merged`` and ``per`` dead pieces after the keys); ``into``: earlier ranges'
    outputs to write into (aliased); ``per``: pieces per step (4 needs
    ``bf16_softmax``); ``lse_dense``: _lse_out's; ``mem_steps``: pieces between
    two blocks' membership words in ``mem``;
    ``head_major``: q ``[heads, tokens, d]`` and out ``[heads, tokens, 512]``
    (needs ``bf16_softmax`` and, with lse, ``lse_dense``); ``merged``: one fetch per
    key operand per step (needs ``bf16_softmax`` and ``per - 1`` dead pieces after
    the gathered keys)."""
    if head_major:
        heads, num_tokens, head_dim = q.shape
        if not bf16_softmax or (return_lse and not lse_dense):
            raise ValueError("head-major scoring runs FP8 mode 3 with a lane-dense lse")
    else:
        num_tokens, heads, head_dim = q.shape
    split_slot = pairs is not None
    if split_slot and not merged:
        raise ValueError("split-slot plans need the merged key fetch")
    if tables is None:
        if split_slot:
            tables = _split_slot_tables(cnt, pairs, total_steps, per)
        else:
            tables = _pair_tables(cnt, total_steps, per)
        live = _live_steps(cnt, per, pairs)
    else:
        tables, live = tables

    def at_block(i, sb, *_):
        return (sb[i], 0, 0)

    def at_heads(i, sb, *_):
        return (0, sb[i], 0)

    def at_a(i, sb, sl, hb, pa, *_):
        return (pa[i], 0)

    def at_b(i, sb, sl, hb, pa, pb, *_):
        return (pb[i], 0)

    def mem_a(i, sb, sl, *_):
        return (sb[i] * mem_steps + jnp.maximum(sl[i], 0),)

    def mem_b(i, sb, sl, hb, *_):
        return (sb[i] * mem_steps + jnp.maximum(sl[i], 0) + jnp.minimum(hb[i], 1),)

    if head_major:
        q_spec = pl.BlockSpec((heads, BLOCK, head_dim), at_heads)
        out_specs = [pl.BlockSpec((heads, BLOCK, NOPE_DIM), at_heads)]
        out_shape = [jax.ShapeDtypeStruct((heads, num_tokens, NOPE_DIM), q.dtype)]
    else:
        q_spec = pl.BlockSpec((BLOCK, heads, head_dim), at_block)
        out_specs = [pl.BlockSpec((BLOCK, heads, NOPE_DIM), at_block)]
        out_shape = [jax.ShapeDtypeStruct((num_tokens, heads, NOPE_DIM), q.dtype)]
    if return_lse:
        lse_spec, lse_shape = _lse_out(num_tokens, heads, at_block, lse_dense)
        out_specs.append(lse_spec)
        out_shape.append(lse_shape)
    if merged:
        if not bf16_softmax:
            raise ValueError("merged key fetches need the BF16 softmax kernel")
        piece_specs = _merged_piece_specs(per=per + split_slot, mem_steps=mem_steps)
    else:
        piece_specs = [
            pl.BlockSpec((PIECE * 4, 128), at_a),
            pl.BlockSpec((PIECE, 128), at_a),
            pl.BlockSpec((PIECE,), mem_a),
            pl.BlockSpec((PIECE * 4, 128), at_b),
            pl.BlockSpec((PIECE, 128), at_b),
            pl.BlockSpec((PIECE,), mem_b),
        ]
    for k in range(2, 2 if merged else per):
        # Slot k: the step's piece k (its last piece's when it has fewer).
        def at_k(i, sb, sl, hb, *pieces, k=k):
            return (pieces[k][i], 0)

        def mem_k(i, sb, sl, hb, *_, k=k):
            return (sb[i] * mem_steps + jnp.maximum(sl[i], 0) + jnp.minimum(hb[i], k),)

        piece_specs += [
            pl.BlockSpec((PIECE * 4, 128), at_k),
            pl.BlockSpec((PIECE, 128), at_k),
            pl.BlockSpec((PIECE,), mem_k),
        ]
    nope_rows = nope.reshape(-1, 128)
    if (fp8_qk or fp8_pv) and not (row_halves and union_fp8_supported(heads)):
        raise ValueError(f"FP8 scoring needs row halves and whole tiles, not {heads=}")
    scratch = [
        pltpu.VMEM((BLOCK * heads, NOPE_DIM), jnp.float32),
        pltpu.VMEM((BLOCK * heads, 1), jnp.float32),
        pltpu.VMEM((BLOCK * heads, 1), jnp.float32),
    ]
    if fp8_qk:
        # The block's FP8 query rows and their scales.
        scratch += [
            pltpu.VMEM((BLOCK * heads, head_dim), FP8),
            pltpu.VMEM((BLOCK * heads, 1), jnp.float32),
        ]
    fp8_tag = ("_q8" if fp8_qk else "") + ("_p8" if fp8_pv else "")
    if bf16_softmax:
        if not (fp8_qk and fp8_pv):
            raise ValueError("the BF16 softmax runs on FP8 QK and PV")
        fp8_tag += "_b16"
        kernel = functools.partial(
            _pair_score_kernel_bf16,
            scale=sm_scale * k_scale,
            k_scale=k_scale,
            return_lse=return_lse,
            per=per,
            tails=_QUAD_TAIL_SIZES if per == 4 else _TAIL_SIZES,
            head_major=head_major,
            merged=merged,
            split_slot=split_slot,
        )
        fp8_tag += ("_x4" if per == 4 else "") + ("_hm" if head_major else "")
        fp8_tag += ("_mf" if merged else "") + ("_ss" if split_slot else "")
    else:
        if per != 2:
            raise ValueError(f"{per} pieces per step need the BF16 softmax")
        kernel = functools.partial(
            _pair_score_kernel,
            scale=sm_scale * k_scale,
            k_scale=k_scale,
            return_lse=return_lse,
            row_halves=row_halves,
            fp8_qk=fp8_qk,
            fp8_pv=fp8_pv,
        )
    into = tuple(into or ())
    # Earlier ranges' outputs, written in place: operands from ``at`` alias the outputs.
    at = len(tables) + 2 + len(piece_specs)
    if into:
        kernel = functools.partial(_skip_refs, kernel, at=at, count=len(into))
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(tables) + 1,
            # The live grid skips the trailing dead steps (~0.3 us of pipeline each).
            grid=(live if live_grid else tables[0].shape[0],),
            in_specs=[q_spec]
            + piece_specs
            + [pl.BlockSpec(memory_space=pl.ANY) for _ in into],
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        out_shape=out_shape,
        input_output_aliases={at + i: i for i in range(len(into))},
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 << 20),
        name=f"mla_block_union_score2{'h' if row_halves else ''}{fp8_tag}_h{heads}",
    )(*tables, cnt, q, *[nope_rows, rope, mem] * (1 if merged else per), *into)


def _merged_piece_specs(*, per: int, mem_steps: int) -> list:
    """_paired_scores' key operands for ``merged``: each a ``per``-piece Element block
    from the step's first piece (its pieces are adjacent: _pair_tables)."""

    def at_nope(i, sb, sl, hb, pa, *_):
        return (pa[i] * PIECE * 4, 0)

    def at_rope(i, sb, sl, hb, pa, *_):
        return (pa[i] * PIECE, 0)

    def at_mem(i, sb, sl, *_):
        return ((sb[i] * mem_steps + jnp.maximum(sl[i], 0)) * PIECE,)

    # Mosaic takes Element offsets in every dim or none.
    return [
        pl.BlockSpec((pl.Element(per * PIECE * 4), pl.Element(128)), at_nope),
        pl.BlockSpec((pl.Element(per * PIECE), pl.Element(128)), at_rope),
        pl.BlockSpec((pl.Element(per * PIECE),), at_mem),
    ]


def _skip_refs(kernel, *refs, at, count):
    return kernel(*refs[:at], *refs[at + count :])


# Range boundaries are piece fractions in 1/_SPLIT_ONE.
_SPLIT_ONE = 4096
# Most pieces of one block's union.
_BLOCK_MAX_PIECES = UNION_CAP // PIECE


def _split_caps(split: tuple, total: int) -> tuple:
    """``split``'s cuts in 1/_SPLIT_ONE and each range's most pieces: a range holds the
    blocks whose first piece lies in its fraction of the batch's pieces, so it passes
    that fraction of ``total`` by less than one block."""
    cuts = sorted({min(max(round(f * _SPLIT_ONE), 1), _SPLIT_ONE - 1) for f in split})
    edges = [0, *cuts, _SPLIT_ONE]
    caps = [
        min(total, total * (b - a) // _SPLIT_ONE + _BLOCK_MAX_PIECES + 2)
        for a, b in zip(edges[:-1], edges[1:])
    ]
    return tuple(cuts), tuple(caps)


def _range_tables(
    cnt: jax.Array, cuts: tuple, caps: tuple, total: int, per: int = 2, pairs=None
) -> list:
    """Per range of ``cuts`` (_split_caps): ``(tables, live, start, valid)``, tables
    as _pair_tables' (with ``pairs``, _split_slot_tables') over the range's blocks
    with global block ids and pieces counted from ``start``, ``live`` its live steps
    (at least 1), ``start`` and ``valid`` the range's packed rows within ``total``
    pieces (i32[1] each). An empty range's steps point at the next range's first
    block, which that range rewrites. One scalar-core kernel: XLA's tables cost ~40
    us a range."""
    blocks = cnt.shape[0]
    split_slot = pairs is not None
    # A split-slot block takes at most ceil(pieces / 2) steps.
    most = 2 if split_slot else per
    sizes = [(cap + (most - 1) * min(cap, blocks)) // most + 1 for cap in caps]
    tabs = per + 5 + split_slot  # step tables per range, then live, start, valid
    width = tabs + 3

    def kernel(cnt_ref, *refs):
        pairs_ref, refs = (refs[0], refs[1:]) if split_slot else (None, refs)
        bounds = _range_bounds(cnt_ref, cuts)
        piece0 = jnp.int32(0)
        for k, (cap, b0, b1) in enumerate(zip(caps, bounds[:-1], bounds[1:])):
            piece0 += _fill_range_tables(
                cnt_ref, refs[width * k : width * (k + 1)], b0=b0, b1=b1,
                first_piece=piece0, cap=cap, total=total, per=per, pairs_ref=pairs_ref,
            )  # fmt: skip

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    shapes = [shape for n in sizes for shape in [(n,)] * tabs + [(1,)] * 3]
    ins = (cnt, pairs) if split_slot else (cnt,)
    outs = pl.pallas_call(
        kernel,
        in_specs=[smem] * len(ins),
        out_specs=[smem] * len(shapes),
        out_shape=[jax.ShapeDtypeStruct(shape, jnp.int32) for shape in shapes],
        name="mla_block_union_range_tables" + ("_ss" if split_slot else ""),
    )(*(x.astype(jnp.int32) for x in ins))
    return [
        (tuple(outs[at : at + tabs]), *outs[at + tabs : at + width])
        for at in range(0, width * len(caps), width)
    ]


def _block_steps(cnt_ref, b):
    return jnp.maximum((cnt_ref[b] + PIECE - 1) // PIECE, 1)


def _range_bounds(cnt_ref, cuts: tuple) -> list:
    """Block bounds of the ranges: range k holds the blocks whose first piece lies in
    [cut k, cut k+1) of the pieces; the last range keeps at least the last block."""
    blocks = cnt_ref.shape[0]
    used = lax.fori_loop(
        0, blocks, lambda b, n: n + _block_steps(cnt_ref, b), jnp.int32(0)
    )
    targets = [used * cut // _SPLIT_ONE for cut in cuts]

    def count(b, carry):
        off, firsts = carry
        firsts = tuple(f + (off < t).astype(jnp.int32) for f, t in zip(firsts, targets))
        return off + _block_steps(cnt_ref, b), firsts

    _, firsts = lax.fori_loop(
        0, blocks, count, (jnp.int32(0), (jnp.int32(0),) * len(cuts))
    )
    firsts = list(firsts)
    for k in reversed(range(len(firsts))):
        firsts[k] = jnp.minimum(
            firsts[k], firsts[k + 1] if k + 1 < len(firsts) else blocks - 1
        )
    return [jnp.int32(0), *firsts, jnp.int32(blocks)]


def _fill_range_tables(
    cnt_ref, refs, *, b0, b1, first_piece, cap, total, per=2, pairs_ref=None
):  # fmt: skip
    """_range_tables' kernel for blocks ``b0 .. b1``; returns their pieces. The
    range's rows start ``cap`` pieces before the end at the latest (its gather slice
    stays in the packed rows), its pieces counted from there."""
    if pairs_ref is None:
        blk, local, has_b, *pieces, first, last, live, start, valid = refs
        split = None
    else:
        blk, local, has_b, *pieces, first, last, split, live, start, valid = refs
    n = blk.shape[0]
    shift = jnp.maximum(first_piece + cap - total, 0)

    def block(b, carry):
        g, piece = carry
        steps = _block_steps(cnt_ref, b)
        if pairs_ref is None:
            nsteps = (steps + per - 1) // per
        else:
            nsteps = _slot_steps(steps, pairs_ref[b], per)
        fits = jnp.minimum(nsteps, n - g)

        @pl.loop(0, fits)
        def _(j):
            if pairs_ref is None:
                lo, hb = per * j, jnp.minimum(steps - per * j, per) - 1
            else:
                lo, hb, split[g + j] = _slot_step(j, steps, pairs_ref[b], per)
            blk[g + j], local[g + j], has_b[g + j] = b, lo, hb
            for k, piece_k in enumerate(pieces):
                piece_k[g + j] = piece + lo + jnp.minimum(hb, k)
            first[g + j] = (j == 0).astype(jnp.int32)
            last[g + j] = (j == nsteps - 1).astype(jnp.int32)

        return g + fits, piece + steps

    g, end = lax.fori_loop(b0, b1, block, (jnp.int32(0), shift))
    dead_block = jnp.where(b1 > b0, b1 - 1, b1)

    @pl.loop(g, n)
    def _(i):  # dead steps: the range's last block, piece 0
        blk[i], local[i], has_b[i] = dead_block, -1, 0
        for piece_k in pieces:
            piece_k[i] = 0
        first[i], last[i] = 0, 0
        if split is not None:
            split[i] = 0

    live[0] = jnp.maximum(g, 1)
    start[0], valid[0] = (first_piece - shift) * PIECE, end * PIECE
    return end - shift


def _padless_cap(cap: int, total: int) -> int:
    """The least cap' >= cap (at most ``total``) whose cap' * PIECE rows dsa_gather
    walks without padding its indices, else ``cap``; mirrors dsa_gather's default
    block size."""
    sc = pltpu.get_tpu_info().sparse_core
    block_rows = sc.num_lanes * sc.num_cores * sc.num_subcores
    for c in range(cap, total + 1):
        n = c * PIECE
        blocks = pl.cdiv(n, block_rows * 32)
        subchunks = pl.cdiv(pl.cdiv(n, block_rows * blocks), 4) * 4
        if n % (block_rows * subchunks) == 0:
            return c
    return cap


class SplitRanges(NamedTuple):
    """_split_scores' plan-only work: each range's piece cap, its _range_tables
    entry and its slice of the plan's rows."""

    caps: tuple
    ranges: list
    parts: list


def split_ranges(
    rows, cnt, split: tuple, per: int, slack: int = 0, pairs=None
) -> SplitRanges:
    """The ranges _split_scores cuts the plan (``rows``, ``cnt``, a split-slot plan's
    ``pairs``) into; ``slack``: _fetch_slack's dead pieces after each range's rows."""
    from sglang_tpu.envs import envs

    total = rows.shape[0] // PIECE
    cuts, caps = _split_caps(split, total)
    early = envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_EARLY.get()
    if early:
        caps = tuple(_padless_cap(cap, total) for cap in caps)
    ranges = _range_tables(cnt, cuts, caps, total, per, pairs)
    parts = [
        _with_slack(
            lax.dynamic_slice(rows, (start[0],), (cap * PIECE,)), slack, padless=early
        )
        for cap, (_, _, start, _) in zip(caps, ranges)
    ]
    return SplitRanges(caps=caps, ranges=ranges, parts=parts)


def _with_slack(rows, slack: int, *, padless: bool):
    """``rows`` and at least ``slack`` pieces of dead indices after them (the gather
    skips rows past its valid count); ``padless``: _padless_cap's length."""
    if not slack:
        return rows
    pieces = rows.shape[0] // PIECE
    want = pieces + slack
    if padless:
        want = _padless_cap(want, want + 64)
    return jnp.pad(rows, (0, (want - pieces) * PIECE))


def plan_split_ranges(
    plan: tuple, *, heads: int, num_tokens: int, split: tuple
) -> SplitRanges | None:
    """union_attention's ranges for ``plan`` (union_plan's, with ``ok``) and ``split``
    under the serving flags, or None when its union path does not split. Plan-only,
    so layers sharing a plan share them when built outside the union/per-query cond."""
    from sglang_tpu.envs import envs

    fp8 = _resolve_fp8(envs.SGLANG_TPU_DSA_BLOCK_UNION_FP8.get(), heads)
    paired = (
        envs.SGLANG_TPU_DSA_BLOCK_UNION_PAIRED_PIECES.get()
        or envs.SGLANG_TPU_DSA_BLOCK_UNION_ROW_HALVES.get()
        or fp8
    )
    if not (paired and split and num_tokens > BLOCK):
        return None
    _, rows, _, cnt, *_ = plan
    pairs = plan[9] if len(plan) > 9 else None
    per = _pieces_per_step(fp8)
    slack = _fetch_slack(fp8, per, pairs is not None)
    return split_ranges(rows, cnt, split, per, slack, pairs)


def _resolve_fp8(fp8: int, heads: int) -> int:
    """The FP8 mode union_attention runs for ``heads`` heads."""
    if fp8 not in (0, 1, 2, 3):
        raise ValueError(f"block-union FP8 mode must be 0, 1, 2 or 3, got {fp8}")
    fp8 = fp8 if union_fp8_supported(heads) else 0
    if fp8 == 3 and heads % _BF16_ROW_TILE:
        fp8 = 1
    return fp8


def _pieces_per_step(fp8: int) -> int:
    return 4 if fp8 == 3 and _quad_pieces() else 2


def _range_gather_operands(ranges: SplitRanges) -> tuple:
    """Each range's (indices, count) as _split_scores hands them to dsa_gather."""
    from sglang_tpu.envs import envs

    valids = [valid for *_, valid in ranges.ranges]
    if envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_EARLY.get():
        lanes = pltpu.get_tpu_info().sparse_core.num_lanes
        valids = [jnp.broadcast_to(v, (lanes,)) for v in valids]
    return ranges.parts, valids


def first_range_keys(cache_nope, cache_rope, ranges: SplitRanges, ok) -> tuple:
    """The first range's gathered (nope, rope), for running outside the union/per-query
    cond. A plan the union path rejects (``ok`` False) gathers no rows."""
    parts, valids = _range_gather_operands(ranges)
    valid = jnp.where(ok, valids[0], 0)
    return dsa_gather.dsa_gather(cache_nope, cache_rope, parts[0], valid)


def _split_scores(
    score, q, cache_nope, cache_rope, rows, mem, cnt, split, per=2, ranges=None,
    slack=0, first_keys=None, pairs=None,
):  # fmt: skip
    """``score`` over block ranges of about ``split``'s piece fractions, one SparseCore
    gather per range: XLA runs each range's gather under the previous range's
    scoring. The ranges write one output; any plan that fits works. ``ranges``:
    split_ranges' for this plan, else built here with ``slack``. ``first_keys``: the
    first range's keys, already gathered (first_range_keys); ``pairs``: a split-slot
    plan's."""
    from sglang_tpu.envs import envs

    if ranges is None:
        ranges = split_ranges(rows, cnt, split, per, slack, pairs)
    caps = ranges.caps
    parts, valids = _range_gather_operands(ranges)
    ranges = ranges.ranges
    if envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_EARLY.get():
        # A gather's SparseCore run waits for its index operands, which XLA would
        # otherwise compute just before its done: build every range's (padless
        # indices, lane-wide count) before the first gather.
        parts, valids = lax.optimization_barrier((parts, valids))
    outs = None
    for i, (cap, (tables, live, _, _), part, valid) in enumerate(
        zip(caps, ranges, parts, valids)
    ):
        if i == 0 and first_keys is not None:
            keys = first_keys
        else:
            keys = dsa_gather.dsa_gather(cache_nope, cache_rope, part, valid)
        outs = score(
            q, *keys, mem.reshape(-1), cnt, cap, tables=(tables, live[0]), into=outs
        )
    return outs


def _heads_native(heads: int, fp8: int, return_lse: bool, lse_dense: bool) -> bool:
    # Head-major scoring: FP8 mode 3 with, for lse, its lane-dense store.
    return (
        _resolve_fp8(fp8, heads) == 3
        and heads % 8 == 0
        and (lse_dense or not return_lse)
    )


def union_attention(
    q: jax.Array,  # bf16[tokens, heads, 640]: the kernel's padded query
    cache_nope: jax.Array,  # u8[pages, page_size, 4, 128]
    cache_rope: jax.Array,  # u8[pages, page_size // 4, 4, 128]
    plan: tuple,  # union_plan's, without ``ok``
    *,
    sm_scale: float,
    k_scale: float,
    return_lse: bool = False,
    paired: bool = False,
    row_halves: bool = False,
    fp8: int = 0,
    live_grid: bool = False,
    split: tuple = (),
    ranges: SplitRanges | None = None,
    lse_dense: bool = False,
    head_major: bool = False,
    first_keys: tuple | None = None,
):
    """Attention of every query over its own selected rows, by block unions.
    Returns ``bf16[tokens, heads, 512]``, with ``return_lse`` also
    ``f32[tokens, heads]`` (the per-query kernel's log-sum-exp). ``paired``
    scores two pieces per grid step (_pair_score_kernel), ``row_halves`` also
    splits its rows in two; same bits. ``fp8`` (implies ``row_halves``; not
    bit-equal) runs QK and PV (1) or PV only (2) with FP8 operands where
    union_fp8_supported; 3 is 1 with _pair_score_kernel_bf16's softmax (heads a
    multiple of 16, else 1).
    ``live_grid`` sizes the paired kernels' grid to the live steps; same bits.
    ``split`` (piece fractions, paired kernels only) cuts the blocks into ranges
    whose SparseCore gathers run under the previous range's scoring; same bits.
    ``ranges``: plan_split_ranges' for this plan (built once per shared plan).
    ``lse_dense``: lse written lane-dense (_lse_out; heads a multiple of 8); same
    bits. ``head_major``: q ``[heads, tokens, 640]`` and out ``[heads, tokens,
    512]``, natively in FP8 mode 3 with a lane-dense lse, else by XLA transposes;
    same bits. ``first_keys``: the first split range's keys (first_range_keys)."""
    if head_major and not _heads_native(q.shape[0], fp8, return_lse, lse_dense):
        res = union_attention(
            jnp.swapaxes(q, 0, 1), cache_nope, cache_rope, plan, sm_scale=sm_scale,
            k_scale=k_scale, return_lse=return_lse, paired=paired,
            row_halves=row_halves, fp8=fp8, live_grid=live_grid, split=split,
            ranges=ranges, lse_dense=lse_dense, first_keys=first_keys,
        )  # fmt: skip
        if return_lse:
            return jnp.swapaxes(res[0], 0, 1), res[1]
        return jnp.swapaxes(res, 0, 1)
    rows, mem, cnt, blk, local, first, last, num_valid, *pairs = plan
    pairs = pairs[0] if pairs else None
    if head_major:
        heads, num_tokens, head_dim = q.shape
    else:
        num_tokens, heads, head_dim = q.shape
    total_rows = rows.shape[0]
    fp8 = _resolve_fp8(fp8, heads)
    _log_traced(num_tokens, heads, fp8)
    # _store_lse's [BLOCK, heads, lanes] view needs whole f32 sublane tiles.
    lse_dense = lse_dense and heads % 8 == 0
    # 1D: block_union's strided words.
    mem_steps = (MEM_STRIDE if mem.ndim == 1 else UNION_CAP) // PIECE
    if paired or row_halves or fp8:
        per = _pieces_per_step(fp8)
        slack = _fetch_slack(fp8, per, pairs is not None)
        if pairs is not None and not slack:
            raise ValueError("split-slot plans need FP8 mode 3 with merged key fetches")
        score = functools.partial(
            _paired_scores, sm_scale=sm_scale, k_scale=k_scale, return_lse=return_lse,
            row_halves=row_halves or bool(fp8), fp8_qk=fp8 in (1, 3), fp8_pv=bool(fp8),
            bf16_softmax=fp8 == 3, live_grid=live_grid, per=per, lse_dense=lse_dense,
            mem_steps=mem_steps, head_major=head_major, merged=bool(slack), pairs=pairs,
        )  # fmt: skip
        if split and num_tokens > BLOCK:
            outs = _split_scores(
                score, q, cache_nope, cache_rope, rows, mem, cnt, split, per, ranges,
                slack, first_keys, pairs,
            )  # fmt: skip
        else:
            nope, rope = dsa_gather.dsa_gather(
                cache_nope,
                cache_rope,
                _with_slack(rows, slack, padless=False),
                num_valid.reshape(1),
            )
            outs = score(q, nope, rope, mem.reshape(-1), cnt, total_rows // PIECE)
        if return_lse:
            return outs[0], outs[1] if lse_dense else outs[1][..., 0]
        return outs[0]
    if pairs is not None:
        raise ValueError("split-slot plans need the paired scoring kernels")
    nope, rope = dsa_gather.dsa_gather(
        cache_nope, cache_rope, rows, num_valid.reshape(1)
    )

    def at_block(i, sb, *_):
        return (sb[i], 0, 0)

    def at_piece(i, sb, sl, *_):
        # Dead steps re-read piece 0: no new DMA.
        return (jnp.where(sl[i] >= 0, i, 0), 0)

    out_specs = [pl.BlockSpec((BLOCK, heads, NOPE_DIM), at_block)]
    out_shape = [jax.ShapeDtypeStruct((num_tokens, heads, NOPE_DIM), q.dtype)]
    if return_lse:
        lse_spec, lse_shape = _lse_out(num_tokens, heads, at_block, lse_dense)
        out_specs.append(lse_spec)
        out_shape.append(lse_shape)
    outs = pl.pallas_call(
        functools.partial(
            _score_kernel,
            scale=sm_scale * k_scale,
            k_scale=k_scale,
            return_lse=return_lse,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(total_rows // PIECE,),
            in_specs=[
                pl.BlockSpec((BLOCK, heads, head_dim), at_block),
                pl.BlockSpec((PIECE * 4, 128), at_piece),
                pl.BlockSpec((PIECE, 128), at_piece),
                pl.BlockSpec(
                    (PIECE,),
                    lambda i, sb, sl, *_: (sb[i] * mem_steps + jnp.maximum(sl[i], 0),),
                ),
            ],
            out_specs=out_specs,
            scratch_shapes=[
                pltpu.VMEM((BLOCK * heads, NOPE_DIM), jnp.float32),
                pltpu.VMEM((BLOCK * heads, 1), jnp.float32),
                pltpu.VMEM((BLOCK * heads, 1), jnp.float32),
            ],
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 << 20),
        name=f"mla_block_union_score_h{heads}",
    )(
        blk,
        local,
        first,
        last,
        cnt,
        q,
        nope.reshape(total_rows * 4, 128),
        rope,
        mem.reshape(-1),
    )
    if return_lse:
        return outs[0], outs[1] if lse_dense else outs[1][..., 0]
    return outs[0]
