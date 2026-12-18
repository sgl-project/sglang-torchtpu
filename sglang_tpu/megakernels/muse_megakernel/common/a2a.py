# SPDX-License-Identifier: Apache-2.0
"""All-to-all by remote DMA for the Muse SP + EP programs, decode (decode/spep megakernel,
in-kernel) and prefill (prefill/spep, XLA-level pallas_calls).

Shared pieces: segments of rows start on SEG-row boundaries, move as SEG-row DMAs (local when
the peer is this rank, remote otherwise) and are waited for chunk by chunk (seg_copy,
wait_chunks).

Prefill (plan / sort_rows / dispatch / combine / wait_rows): rows are whole HBM tiles (e4m3
[32, 128] out, u32-packed bf16 [16, 128] back), so segments start on any row. Sender m sorts
its (row, slot) pairs by global expert in VMEM (sort_rows); receiver d lays out what it gets by
local expert, then source, then sorted order, so every (source, expert) segment is contiguous
on both sides and moves as a few DMAs (one per set bit of its length; no padding but the
GROUP_ALIGN gaps); the expert FFN reads the buffer as is and the combine sends each segment
back into the source's sorted rows. Counts, sorted pair order and row scales travel in one
all-gather. Local experts form chunks:
send kernels only start DMAs and return their semaphores, wait kernels block on one chunk, so
chunk j's expert FFN runs while chunk j + 1 arrives and chunk j - 1 returns.

Decode (mk_*): inside the EP megakernel, every rank's slot counts first (one row each), then
per (source, destination) one contiguous segment of slot rows; the y rows go back one by one
from the expert loop (decode/spep/layer.py).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    LANE,
    SP_COMBINE_COLLECTIVE_ID,
    SP_DISPATCH_COLLECTIVE_ID,
)

SEG = 8  # rows per DMA: an HBM (8, 128) tile of u32 / bf16 rows (offsets must be tile-aligned)


def seg_copy(src_buf, dst_buf, s0, d0, i, peer, me, recv, sent) -> None:
    """Start chunk i (SEG rows) of the segment at src_buf row s0 into peer's dst_buf row d0.
    The receiver's recv semaphore counts it; a remote copy also counts on this rank's sent."""
    src = src_buf.at[pl.ds(pl.multiple_of(s0 + i * SEG, SEG), SEG)]
    dst = dst_buf.at[pl.ds(pl.multiple_of(d0 + i * SEG, SEG), SEG)]

    @pl.when(peer == me)
    def _():
        pltpu.make_async_copy(src, dst, recv).start()

    @pl.when(peer != me)
    def _():
        pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=sent,
            recv_sem=recv,
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        ).start()


def wait_chunks(buf, sem, n, rows: int = SEG) -> None:
    """Wait for n DMAs of `rows` rows of buf on sem (DMA semaphores count bytes)."""
    tmpl = pltpu.make_async_copy(buf.at[pl.ds(0, rows)], buf.at[pl.ds(0, rows)], sem)

    def one(_, carry):
        tmpl.wait()
        return carry

    jax.lax.fori_loop(0, n, one, 0)


# ===== prefill (prefill/spep) =====

# each expert's group starts on this row in the receive buffer: gmm_v2 faults (TPU
# UserFatalError) on bf16 groups starting off a 16-row tile; the gap rows are never sent
GROUP_ALIGN = 16
UNPACK_ROWS = 256  # unpack / pack block
SORT_ROWS = 512  # sort_rows output block
# rows are whole HBM tiles, so a DMA may start on any row (row slices of 2D tiled operands
# must start on a tile row; 1-row slices compile but move the wrong bytes)
X_SUB = 32  # e4m3 [32, 128] tile: He = 4096 dispatch bytes
# dispatch rows travel as u32 [8, 128] tiles in gmm_v2's packed byte order (byte b of word c =
# element b * He / 4 + c, word c = sublane c // 128, lane c % 128): the byte shuffle runs once per
# own row in sort_rows, not per received row
X_W = X_SUB // 4
# u32 [16, 128] tiles: He bf16 combine values, word g * 128 + l = (y[256 g + 128 + l],
# y[256 g + l]): each 256-column MXU chunk of the w2 gmm packs on its own (gmm_v2 out_row_tiles)
Y_SUB = 16

_HBM = pl.BlockSpec(memory_space=pltpu.HBM)
_SEM = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
_SMEM = pl.BlockSpec(memory_space=pltpu.SMEM)


def _in_hbm(x):
    """x pinned to HBM: DMAs outlive the kernels, and the compiler may otherwise move a small
    buffer through VMEM between them (a copy the in-flight DMAs never see)."""
    if isinstance(x, jax.ShapeDtypeStruct):
        return pltpu.HBM(shape=x.shape, dtype=x.dtype)
    return pltpu.with_memory_space_constraint(x, pltpu.HBM)


def _exclusive_cumsum(x, axis: int = 0):
    return jnp.cumsum(x, axis=axis) - x


class A2APlan(NamedTuple):
    """One rank's tables. Pairs are (row, slot), pair index i = row * top_k + slot; the sender
    sorts them by global expert g = d * El + e (sorted index k), the receiver lays them out by
    local expert, then source, then k (GROUP_ALIGN gaps between experts), so every (source,
    expert) segment is contiguous on both sides. Chunk c covers local experts bounds[c] ..
    bounds[c + 1]. Segment tables are int32 [peer, El, 3]: (from row, to row, rows)."""

    order: jax.Array  # [P] pair index of sorted pair k
    inv: jax.Array  # [P] sorted index of pair i
    send_seg: jax.Array  # this rank's sorted rows -> peer's receive rows
    comb_seg: jax.Array  # receive rows from source peer -> its sorted rows
    recv_n: jax.Array  # [C] rows this rank receives per chunk
    sent_n: jax.Array  # [C] rows this rank sends to other ranks per chunk
    back_n: jax.Array  # [C] combine rows coming back to this rank per chunk
    back_sent_n: jax.Array  # [C] combine rows this rank sends to other ranks per chunk
    group_sizes: jax.Array  # [El] receive rows per local expert, GROUP_ALIGN-padded
    chunk_rows: jax.Array  # [C + 1] receive row where each chunk starts


def plan(ids, me, *, tp: int, el: int, bounds, gather) -> A2APlan:
    """ids [P] int32 global expert per pair; gather(x [1, n]) -> [tp, n] is every rank's x (the
    all-gather of the per-expert counts)."""
    p = ids.shape[0]
    g = tp * el
    iota = jnp.arange(p, dtype=jnp.int32)
    sg, order = jax.lax.sort((ids, iota), num_keys=1, is_stable=True)
    _, inv = jax.lax.sort((order, iota), num_keys=1)
    cnt = jax.nn.one_hot(sg, g, dtype=jnp.int32).sum(axis=0)
    cnt_all = gather(cnt[None])
    c3 = cnt_all.reshape(tp, tp, el)  # [s, d, e]
    tot = (c3.sum(0) + GROUP_ALIGN - 1) // GROUP_ALIGN * GROUP_ALIGN  # [d, e]
    lo = jnp.asarray(bounds[:-1], jnp.int32)
    hi = jnp.asarray(bounds[1:], jnp.int32)

    def by_chunk(x):  # [..., e] -> [..., C]
        cs = jnp.concatenate(
            [jnp.zeros(x.shape[:-1] + (1,), x.dtype), jnp.cumsum(x, -1)], -1
        )
        return cs[..., hi] - cs[..., lo]

    # each chunk starts on an UNPACK_ROWS block: no block spans two chunks, so a chunk's kernels
    # never touch rows a later chunk's DMAs are still writing, nor rows its combine reads
    ctot = by_chunk(tot)  # [d, C]
    cstart = _exclusive_cumsum(
        (ctot + UNPACK_ROWS - 1) // UNPACK_ROWS * UNPACK_ROWS, axis=1
    )
    chunk_of = jnp.asarray(
        [c for c in range(len(bounds) - 1) for _ in range(bounds[c], bounds[c + 1])],
        jnp.int32,
    )
    within = (
        _exclusive_cumsum(tot, axis=1)
        - _exclusive_cumsum(tot, axis=1)[:, lo][:, chunk_of]
    )
    gbase = cstart[:, chunk_of] + within  # [d, e]
    to_row = gbase[None] + _exclusive_cumsum(c3, axis=0)  # [s, d, e] receive row
    firstk = _exclusive_cumsum(cnt_all, axis=1).reshape(
        tp, tp, el
    )  # [s, d, e] sorted row
    ranks = jnp.arange(tp, dtype=jnp.int32)

    mine_in = c3[:, me, :]  # [s, e] what this rank receives (and sends back)
    mine_out = c3[me]  # [d, e] what this rank sends (and gets back)
    others = (ranks != me)[:, None]
    send_seg = jnp.stack([firstk[me], to_row[me], mine_out], axis=-1)  # [d, e, 3]
    comb_seg = jnp.stack(
        [to_row[:, me, :], firstk[:, me, :], mine_in], axis=-1
    )  # [s, e, 3]
    chunk_rows = jnp.concatenate([cstart[me], cstart[me, -1:] + ctot[me, -1:]])
    i32 = jnp.int32
    return A2APlan(
        order,
        inv.astype(i32),
        send_seg.astype(i32),
        comb_seg.astype(i32),
        by_chunk(mine_in).sum(0).astype(i32),
        by_chunk(jnp.where(others, mine_out, 0)).sum(0).astype(i32),
        by_chunk(mine_out).sum(0).astype(i32),
        by_chunk(jnp.where(others, mine_in, 0)).sum(0).astype(i32),
        tot[me].astype(i32),
        chunk_rows.astype(i32),
    )


def chunk_group_sizes(pl_: A2APlan, bounds, j: int):
    """gmm_v2 group sizes (use group_offset 1) covering only chunk j's experts: a leading
    skipped group spans the rows before the chunk."""
    el = pl_.group_sizes.shape[0]
    e = jnp.arange(el)
    mask = (e >= bounds[j]) & (e < bounds[j + 1])
    return jnp.concatenate(
        [pl_.chunk_rows[j : j + 1], jnp.where(mask, pl_.group_sizes, 0)]
    ).astype(jnp.int32)


def recv_scales(pl_: A2APlan, cap: int, xs_sorted_all, after=None):
    """[cap / 256, 2, 128] f32 (lane-dense per 256-row block: a [cap, 1] column pads 128x)
    e4m3 scale of each receive row: a copy of its source's sorted scales (xs_sorted_all [tp * P]
    f32 bits, sort_rows' second output gathered). GROUP_ALIGN gap rows stay unwritten, as in v1:
    the gmm computes every row on its own, and a gap row's output is never sent back.
    after: an array this must run after (keeps it off the dispatch's critical path; a token
    output of dispatch did not hold XLA's order, its receive buffer does)."""
    tp, el = pl_.comb_seg.shape[:2]
    p = xs_sorted_all.shape[0] // tp
    if after is not None:
        xs_sorted_all, _ = jax.lax.optimization_barrier((xs_sorted_all, after))

    nsrc = tp * p // LANE

    def kernel(seg_ref, xs_ref, out_ref):
        # each (source, expert) segment is a contiguous run of its source's sorted scales: copy
        # it 128 lanes at a time (rotate two source rows into place, merge under a lane mask)
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, LANE), 1)
        for s in range(tp):

            def seg(e, carry, s=s):
                g0, k0, n = (seg_ref[s, e, f] for f in range(3))
                d = s * p + k0 - g0  # source index - destination index

                def row(t, cc):
                    r = g0 // LANE + t
                    base = r * LANE + d
                    r0 = base // LANE
                    sh = base - r0 * LANE
                    lo = xs_ref[pl.ds(jnp.clip(r0, 0, nsrc - 1), 1), :]
                    hi = xs_ref[pl.ds(jnp.clip(r0 + 1, 0, nsrc - 1), 1), :]
                    # lane l takes source index base + l
                    val = jnp.where(
                        lane < LANE - sh,
                        pltpu.roll(lo, (LANE - sh) % LANE, 1),
                        pltpu.roll(hi, (LANE - sh) % LANE, 1),
                    )
                    el = r * LANE + lane
                    keep = (el >= g0) & (el < g0 + n)
                    out_ref[pl.ds(r, 1), :] = jnp.where(
                        keep, val, out_ref[pl.ds(r, 1), :]
                    )
                    return cc

                nrow = (g0 % LANE + n + LANE - 1) // LANE
                return jax.lax.fori_loop(0, jnp.where(n > 0, nrow, 0), row, carry)

            jax.lax.fori_loop(0, el, seg, 0)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    bits = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((cap // LANE, LANE), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, in_specs=[vmem], out_specs=vmem
        ),
        name="sp_moe_recv_scales",
    )(pl_.comb_seg, xs_sorted_all.reshape(nsrc, LANE))
    rpb = UNPACK_ROWS // LANE
    return jax.lax.bitcast_convert_type(bits, jnp.float32).reshape(
        cap // UNPACK_ROWS, rpb, LANE
    )


def _shuffle_rows(w_ref, in0, n: int, out2d, out0):
    """n e4m3 row tiles from u32 row in0 of w_ref (tile word sublane j byte q = element
    (4j + q) * 128 + lane) -> packed byte order rows into out2d rows out0 + 8 * i + t."""
    q4 = X_SUB * LANE // 4
    for t in range(q4 // LANE):  # output word c = t * 128 + lane
        w = None
        for b in range(4):  # element b * q4 + c sits in tile row 8b + t
            j = (b * q4 // LANE + t) // 4
            byte = (w_ref[pl.ds(in0 + j, n, stride=X_W), :] >> (8 * (t % 4))) & 0xFF
            w = byte << (8 * b) if w is None else w | (byte << (8 * b))
        out2d[pl.ds(out0 + t, n, stride=X_W), :] = w


def sort_rows(x8, xs, rows):
    """Own e4m3 row tiles [Ts, 32, 128] and f32 [Ts] row scales -> (u32 [P, 8, 128] in packed byte
    order, [P] int32 f32 bits) in sorted pair order (rows [P]: own row of each sorted pair),
    shuffled and gathered in VMEM / SMEM."""
    ts = x8.shape[0]
    p = rows.shape[0]
    b = SORT_ROWS
    # shuffle block: a 1024-row chunk leaves 128 own rows per rank at tp=8
    sb = min(UNPACK_ROWS, ts)
    if p % b or ts % sb or x8.shape[1:] != (X_SUB, LANE):
        raise ValueError(
            f"{p} pairs / rows {x8.shape}: [k * {b}] / [k * {sb}, {X_SUB}, {LANE}]"
        )

    def kernel(rows_ref, xs_ref, x_ref, o_ref, s_ref, own):
        xw = x_ref.reshape(ts * X_SUB, LANE).bitcast(jnp.uint32)
        ow = o_ref.reshape(b * X_W, LANE)
        base = pl.program_id(0) * b

        @pl.when(pl.program_id(0) == 0)
        def _():
            for i in range(ts // sb):
                _shuffle_rows(xw, i * sb * X_W, sb, own, i * sb * X_W)

        def one(t, carry):
            r = rows_ref[base + t]
            ow[pl.ds(pl.multiple_of(t * X_W, X_W), X_W), :] = own[
                pl.ds(pl.multiple_of(r * X_W, X_W), X_W), :
            ]
            s_ref[base + t] = xs_ref[r]
            return carry

        jax.lax.fori_loop(0, b, one, 0, unroll=8)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((p, X_W, LANE), jnp.uint32),
            jax.ShapeDtypeStruct((p,), jnp.int32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(p // b,),
            in_specs=[pl.BlockSpec((ts, X_SUB, LANE), lambda i, r, x: (0, 0, 0))],
            out_specs=(pl.BlockSpec((b, X_W, LANE), lambda i, r, x: (i, 0, 0)), _SMEM),
            scratch_shapes=[pltpu.VMEM((ts * X_W, LANE), jnp.uint32)],
        ),
        # step 0 fills the shuffled own rows every step gathers from; one SMEM scale output
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name="sp_moe_sort_rows",
    )(rows, jax.lax.bitcast_convert_type(xs, jnp.int32), x8)


def _scale_column(s_ref, r: int):
    """[r, 1] column of the lane-dense [1, r / 128, 128] scale block (XLU transpose)."""
    blk = s_ref[0]
    pad = jnp.concatenate([blk, jnp.zeros((8 - blk.shape[0], LANE), blk.dtype)], axis=0)
    t = pad.T  # [128, 8]: column j holds scales j * 128 ..
    return jnp.concatenate([t[:, j : j + 1] for j in range(r // LANE)], axis=0)


def _blocks(lo, hi, cap: int):
    # an empty chunk names no block (b1 == b0), still in range at lo == cap: it must not write
    # the shared output buffer another chunk's DMAs read
    b0 = jnp.minimum(lo, cap - 1) // UNPACK_ROWS
    b1 = jnp.where(hi > lo, (hi + UNPACK_ROWS - 1) // UNPACK_ROWS, b0)
    return jnp.stack([b0, b1]).astype(jnp.int32)


def _block(i, blk):
    # past the last block, revisit it: no fetch, no write-back
    return (jnp.minimum(blk[0] + i, jnp.maximum(blk[1] - 1, blk[0])), 0)


def _block3(i, blk):
    return _block(i, blk) + (0,)


def unpack_rows(x8, scale, lo, hi):
    """u32 row tiles [cap, 8, 128] (packed byte order, X_W) and f32 [cap / 256, 2, 128] scales ->
    bf16 [cap, He]; only the UNPACK_ROWS blocks covering rows [lo, hi) (traced) are decoded, the
    rest is left unwritten."""
    cap = x8.shape[0]
    he = X_SUB * LANE
    r = UNPACK_ROWS
    if cap % r or x8.shape[1:] != (X_W, LANE):
        raise ValueError(f"receive rows {x8.shape}: [k * {r}, {X_W}, {LANE}] needed")

    def kernel(blk_ref, x_ref, s_ref, o_ref):
        @pl.when(blk_ref[0] + pl.program_id(0) < blk_ref[1])
        def _():
            # word sublane j byte q holds element q * He / 4 + j * 128 + lane
            w_ref = x_ref.reshape(r * X_W, LANE)
            s = _scale_column(s_ref, r)
            for j in range(X_W):
                w = w_ref[pl.ds(j, r, stride=X_W), :]
                for q in range(4):
                    byte = (w >> (8 * q)) & 0xFF
                    # e4m3 sign | exponent, mantissa moved into f32's fields: the value times
                    # 2^-120 (e4m3 subnormals land on f32 subnormals, flushed to zero)
                    bits = ((byte & 0x80) << 24) | ((byte & 0x7F) << 20)
                    x = pltpu.bitcast(bits, jnp.float32) * (2.0**120)
                    c = q * he // 4 + j * LANE
                    o_ref[:, c : c + LANE] = (x * s).astype(o_ref.dtype)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((cap, he), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(cap // r,),
            in_specs=[
                pl.BlockSpec((r, X_W, LANE), _block3),
                pl.BlockSpec((1, r // LANE, LANE), _block3),
            ],
            out_specs=pl.BlockSpec((r, he), _block),
        ),
        name="sp_moe_unpack",
    )(_blocks(lo, hi, cap), x8, scale)


def _chunk_blocks(
    body, ins, in_blocks, out_shape, out_block, lo, hi, name: str, prev=None
):
    """body(*in VMEM refs, out VMEM ref) over the UNPACK_ROWS-row blocks covering rows [lo, hi)
    only, double-buffered by hand: a dynamic trip count instead of a whole-buffer grid of
    mostly skipped steps. ins / in_blocks: HBM arrays and their per-block shapes. prev: an
    earlier output to write into (aliased); its blocks outside [lo, hi) keep their values
    (plan starts every chunk on a block)."""
    cap = out_shape.shape[0]
    r = UNPACK_ROWS
    n_in = len(ins)
    chained = prev is not None

    def kernel(blk_ref, *refs):
        in_hbm = refs[:n_in]
        out_hbm = refs[n_in + chained]
        bufs = refs[n_in + chained + 1 :]
        in_v = [bufs[2 * i : 2 * i + 2] for i in range(n_in)]
        out_v = bufs[2 * n_in : 2 * n_in + 2]
        in_sem, out_sem = bufs[-2], bufs[-1]
        b0, b1 = blk_ref[0], blk_ref[1]

        def fetch(b, slot):
            for i in range(n_in):
                n = in_blocks[i][0]
                pltpu.make_async_copy(
                    in_hbm[i].at[pl.ds(b * n, n)], in_v[i][slot], in_sem.at[slot, i]
                ).start()

        def put(b, slot):
            return pltpu.make_async_copy(
                out_v[slot], out_hbm.at[pl.ds(b * r, r)], out_sem.at[slot]
            )

        @pl.when(b0 < b1)
        def _():
            fetch(b0, 0)

        def step(b, slot):
            for i in range(n_in):
                pltpu.make_async_copy(
                    in_hbm[i].at[pl.ds(0, in_blocks[i][0])],
                    in_v[i][slot],
                    in_sem.at[slot, i],
                ).wait()

            @pl.when(b + 1 < b1)
            def _():
                fetch(b + 1, 1 - slot)

            # this slot's previous write-back (block b - 2) is done before reuse
            @pl.when(b - 2 >= b0)
            def _():
                put(b0, slot).wait()

            body(*(v[slot] for v in in_v), out_v[slot])
            put(b, slot).start()

        def pair(k, carry):
            b = b0 + 2 * k
            step(b, 0)

            @pl.when(b + 1 < b1)
            def _():
                step(b + 1, 1)

            return carry

        jax.lax.fori_loop(0, (b1 - b0 + 1) // 2, pair, 0)
        for slot in range(2):
            # each slot's last write-back
            @pl.when(b1 - b0 > slot)
            def _(slot=slot):
                put(b0, slot).wait()

    scratch = []
    for x, blk in zip(ins, in_blocks):
        scratch += [pltpu.VMEM(blk, x.dtype)] * 2
    scratch += [pltpu.VMEM(out_block, out_shape.dtype)] * 2
    scratch += [pltpu.SemaphoreType.DMA((2, n_in)), pltpu.SemaphoreType.DMA((2,))]
    tab = _blocks(lo, hi, cap)
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            # HBM, not ANY: a VMEM-placed buffer would cost a copy before the DMA kernels
            in_specs=[_HBM] * (n_in + chained),
            out_specs=_HBM,
            scratch_shapes=scratch,
        ),
        input_output_aliases={1 + n_in: 0} if chained else {},
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 2**20),
        name=name,
    )(tab, *ins, *((prev,) if chained else ()))


def repack_rows(x8, scale, lo, hi):
    """u32 row tiles [cap, 8, 128] in packed byte order (X_W) and f32 [cap / 256, 2, 128] scales
    -> gmm_v2 packed lhs rows u32 [cap, He / 4 + 128] (word He / 4 = the scale): a relayout, the
    bytes were shuffled by the sender; only the rows [lo, hi) blocks are written."""
    cap = x8.shape[0]
    q4 = X_SUB * LANE // 4
    r = UNPACK_ROWS
    if cap % r or x8.shape[1:] != (X_W, LANE):
        raise ValueError(f"receive rows {x8.shape}: [k * {r}, {X_W}, {LANE}] needed")

    def body(x_ref, s_ref, o_ref):
        w_ref = x_ref.reshape(r * X_W, LANE)
        for t in range(X_W):
            o_ref[:, t * LANE : (t + 1) * LANE] = w_ref[pl.ds(t, r, stride=X_W), :]
        lane = jax.lax.broadcasted_iota(jnp.int32, (r, LANE), 1)
        s = pltpu.bitcast(
            jnp.broadcast_to(_scale_column(s_ref, r), (r, LANE)), jnp.uint32
        )
        o_ref[:, q4 : q4 + LANE] = jnp.where(lane == 0, s, jnp.zeros_like(s))

    return _chunk_blocks(
        body,
        (x8, scale),
        ((r, X_W, LANE), (1, r // LANE, LANE)),
        jax.ShapeDtypeStruct((cap, q4 + LANE), jnp.uint32),
        (r, q4 + LANE),
        lo,
        hi,
        "sp_moe_repack",
    )


def pack_y(y, lo, hi, prev=None):
    """bf16 [cap, He] expert outputs -> u32 row tiles [cap, 16, 128] (Y_SUB word order), rows
    [lo, hi) only; into prev (aliased) when given, so the chunks share one buffer."""
    cap, he = y.shape
    r = UNPACK_ROWS
    if he != 2 * Y_SUB * LANE or cap % r:
        raise ValueError(
            f"expert outputs {y.shape}: [k * {r}, {2 * Y_SUB * LANE}] needed"
        )

    def body(y_ref, o_ref):
        o2 = o_ref.reshape(r * Y_SUB, LANE)
        for j in range(Y_SUB):
            a = y_ref[:, 2 * j * LANE : (2 * j + 1) * LANE].astype(jnp.float32)
            b = y_ref[:, (2 * j + 1) * LANE : (2 * j + 2) * LANE].astype(jnp.float32)
            w = (pltpu.bitcast(a, jnp.uint32) >> 16) | (
                (pltpu.bitcast(b, jnp.uint32) >> 16) << 16
            )
            o2[pl.ds(j, r, stride=Y_SUB), :] = w

    return _chunk_blocks(
        body,
        (y,),
        ((r, he),),
        jax.ShapeDtypeStruct((cap, Y_SUB, LANE), jnp.uint32),
        (r, Y_SUB, LANE),
        lo,
        hi,
        "sp_moe_pack_y",
        prev=prev,
    )


def unpack_y(yw):
    """u32 row tiles [n, 16, 128] (pack_y) -> bf16 [n, He]."""
    n = yw.shape[0]
    r = UNPACK_ROWS
    if n % r:
        raise ValueError(f"{n} pair rows: a multiple of {r} needed")

    def kernel(w_ref, o_ref):
        w2 = w_ref.reshape(r * Y_SUB, LANE)
        for j in range(Y_SUB):
            w = w2[pl.ds(j, r, stride=Y_SUB), :]
            lo = pltpu.bitcast(w << 16, jnp.float32)
            hi = pltpu.bitcast((w >> 16) << 16, jnp.float32)
            o_ref[:, 2 * j * LANE : (2 * j + 1) * LANE] = lo.astype(o_ref.dtype)
            o_ref[:, (2 * j + 1) * LANE : (2 * j + 2) * LANE] = hi.astype(o_ref.dtype)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n, 2 * Y_SUB * LANE), jnp.bfloat16),
        grid=(n // r,),
        in_specs=[pl.BlockSpec((r, Y_SUB, LANE), lambda i: (i, 0, 0))],
        out_specs=pl.BlockSpec((r, 2 * Y_SUB * LANE), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="sp_moe_unpack_y",
    )(yw)


def _barrier(tp: int) -> None:
    """Every rank is inside this exchange's kernel: its destination buffers are live."""
    bar = pltpu.get_barrier_semaphore()
    for p in range(tp):
        pl.semaphore_signal(bar, device_id=(p,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(bar, tp)


def _seg_copy(
    src_hbm, dst_hbm, s0, d0, n, bits: int, dd: int, peer, recv, sent,
    id_type=pl.DeviceIdType.MESH,
) -> None:  # fmt: skip
    """Rows [s0, s0 + n) of src into peer's dst from row d0, one DMA per set bit of n (DMA
    shapes are static); dd == 0 is this rank (local copies count on recv only)."""
    for b in reversed(range(bits)):
        size = 1 << b
        off = (n >> (b + 1)) << (b + 1)  # rows the higher bits moved

        @pl.when((n & size) != 0)
        def _(size=size, off=off):
            src = src_hbm.at[pl.ds(s0 + off, size)]
            dst = dst_hbm.at[pl.ds(d0 + off, size)]
            if dd == 0:
                pltpu.make_async_copy(src, dst, recv).start()
            else:
                pltpu.make_async_remote_copy(
                    src_ref=src,
                    dst_ref=dst,
                    send_sem=sent,
                    recv_sem=recv,
                    device_id=(peer,) if id_type == pl.DeviceIdType.MESH else peer,
                    device_id_type=id_type,
                ).start()


def dispatch(pl_: A2APlan, bounds, me, xs8, cap: int, max_seg: int, back_row):
    """Every (peer, expert) segment of the sorted u32 row tiles xs8 [P, 8, 128] into the peer's
    receive buffer, chunk by chunk, peers staggered by rank. Also allocates the combine's
    destination [P, *back_row] and its (recv, sent) semaphores here, behind the barrier, so the
    combine kernels need none. Returns (receive buffer [cap, 8, 128], combine destination, xs8
    (the buffer the DMAs read: keep it to the last wait), recv_0 .. recv_{C-1}, sent, combine
    recv, combine sent) without waiting."""
    tp = pl_.send_seg.shape[0]
    nc = len(bounds) - 1
    bits = max_seg.bit_length()
    n_pairs = xs8.shape[0]

    import os as _os

    semdbg = "cka2a" in _os.environ.get("V3DEV", "").split(",")  # DEV

    def kernel(seg_ref, me_ref, x_hbm, out_hbm, back_hbm, x_alias, *sems):
        del back_hbm, x_alias
        if semdbg:
            # DEV (V3DEV=cksum,cka2a): every semaphore's value at entry, before any signal
            *sems, dbg_hbm = sems
            vals = [pl.semaphore_read(r) for r in sems]

            def dump(buf, sem):
                for i, v in enumerate(vals):
                    buf[pl.ds(i, 1), :] = jnp.full((1, 128), v, jnp.int32)
                cp = pltpu.make_async_copy(buf, dbg_hbm.at[pl.ds(0, len(vals))], sem)
                cp.start()
                cp.wait()

            pl.run_scoped(
                dump, pltpu.VMEM((len(vals), 128), jnp.int32), pltpu.SemaphoreType.DMA
            )
        recvs, sent = sems[:nc], sems[nc]
        me_ = me_ref[0]
        _barrier(tp)
        for c in range(nc):
            for dd in range(tp):
                peer = jax.lax.rem(me_ + dd, tp)

                def seg(e, carry, c=c, dd=dd, peer=peer):
                    s0, d0, n = (seg_ref[peer, e, f] for f in range(3))
                    _seg_copy(x_hbm, out_hbm, s0, d0, n, bits, dd, peer, recvs[c], sent)
                    return carry

                jax.lax.fori_loop(bounds[c], bounds[c + 1], seg, 0)

    outs = pl.pallas_call(
        kernel,
        out_shape=(
            _in_hbm(jax.ShapeDtypeStruct((cap,) + xs8.shape[1:], xs8.dtype)),
            _in_hbm(jax.ShapeDtypeStruct((n_pairs,) + back_row.shape, back_row.dtype)),
            _in_hbm(jax.ShapeDtypeStruct(xs8.shape, xs8.dtype)),
        )
        + (pltpu.SemaphoreType.DMA(()),) * (nc + 3)
        + (
            (_in_hbm(jax.ShapeDtypeStruct((8 * (-(-(nc + 3) // 8)), 128), jnp.int32)),)
            if semdbg
            else ()
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[_HBM],
            out_specs=(_HBM, _HBM, _HBM)
            + (_SEM,) * (nc + 3)
            + ((_HBM,) if semdbg else ()),
        ),
        # the DMAs read xs8 after the kernel returns: carry the very buffer they read to the
        # last wait (an unaliased operand may be a copy XLA frees, e.g. out of VMEM, 4096 rows)
        input_output_aliases={2: 2},
        compiler_params=pltpu.CompilerParams(collective_id=SP_DISPATCH_COLLECTIVE_ID),
        name="sp_moe_dispatch" + ("_cka2a" if semdbg else ""),
    )(pl_.send_seg, me, xs8)
    if semdbg:
        A2A_SEMDBG.append(outs[-1][: nc + 3, 0])
        outs = outs[:-1]
    return outs


A2A_SEMDBG: list = []  # DEV (V3DEV=cka2a): per dispatch, its semaphores' entry values (traced)


def combine(pl_: A2APlan, bounds, j: int, me, yw, max_seg: int, back, recv, sent):
    """Chunk j's (source, expert) segments of expert output row tiles back into their sources'
    sorted rows of back (from dispatch, live on every rank: no barrier). Returns (back, yw: the
    buffer the DMAs read, keep it to the last wait), without waiting; the DMAs count on
    dispatch's combine semaphores."""
    tp = pl_.comb_seg.shape[0]
    bits = max_seg.bit_length()

    def kernel(seg_ref, me_ref, y_hbm, back_in, recv_sem, sent_sem, out_hbm, y_alias):
        del back_in, y_alias
        me_ = me_ref[0]
        for dd in range(tp):
            peer = jax.lax.rem(me_ + dd, tp)

            def seg(e, carry, dd=dd, peer=peer):
                s0, d0, n = (seg_ref[peer, e, f] for f in range(3))
                # logical ids (= mesh ranks on the 1D mesh): with no barrier, the kernel's top
                # level has no comms effect, so Pallas gives it no mesh
                _seg_copy(
                    y_hbm, out_hbm, s0, d0, n, bits, dd, peer, recv_sem, sent_sem,
                    pl.DeviceIdType.LOGICAL,
                )  # fmt: skip
                return carry

            jax.lax.fori_loop(bounds[j], bounds[j + 1], seg, 0)

    return pl.pallas_call(
        kernel,
        out_shape=(
            _in_hbm(jax.ShapeDtypeStruct(back.shape, back.dtype)),
            _in_hbm(jax.ShapeDtypeStruct(yw.shape, yw.dtype)),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[_HBM, _HBM, _SEM, _SEM],
            out_specs=(_HBM, _HBM),
        ),
        # yw comes back aliased: the buffer the DMAs read, to keep until the last wait
        input_output_aliases={3: 0, 2: 1},
        # the mesh for remote DMAs comes with a collective id; no barrier is taken
        # no has_side_effects: the exported serving program's SPMD partitioner rejects a
        # side-effecting custom call without a sharding; the outputs feed the last wait
        compiler_params=pltpu.CompilerParams(
            collective_id=SP_COMBINE_COLLECTIVE_ID,
            allow_collective_id_without_custom_barrier=True,
        ),
        name="sp_moe_combine",
    )(pl_.comb_seg, me, yw, back, recv, sent)


def wait_rows(out, counts, sems, *keep):
    """out once each scalar DMA semaphore saw its count of out's rows (counts [m] int32).
    keep: buffers outstanding DMAs still read."""
    m = len(sems)

    def kernel(cnt_ref, out_hbm, *refs):
        for i in range(m):
            n = cnt_ref[i]
            big = pltpu.make_async_copy(
                out_hbm.at[pl.ds(0, 8)], out_hbm.at[pl.ds(0, 8)], refs[i]
            )
            one = pltpu.make_async_copy(
                out_hbm.at[pl.ds(0, 1)], out_hbm.at[pl.ds(0, 1)], refs[i]
            )

            def w8(_, c, big=big):
                big.wait()
                return c

            def w1(_, c, one=one):
                one.wait()
                return c

            jax.lax.fori_loop(0, n // 8, w8, 0)
            jax.lax.fori_loop(0, n % 8, w1, 0)

    return pl.pallas_call(
        kernel,
        out_shape=_in_hbm(jax.ShapeDtypeStruct(out.shape, out.dtype)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[_HBM] + [_SEM] * m + [_HBM] * len(keep),
            out_specs=_HBM,
        ),
        input_output_aliases={1: 0},
        # keep operands are never read: as operands they stay alive until this wait runs
        name="sp_moe_wait",
    )(counts, out, *sems, *map(_in_hbm, keep))


# ===== decode megakernel (decode/spep) =====


def mk_exchange_counts(c: MKConfig, S: dict, me) -> None:
    """ep_cnt_v[s] = rank s's slots per expert, on every rank."""
    src = S["ep_csend"].at[pl.ds(0, 1)]
    dst = S["ep_cnt_v"].at[pl.ds(me, 1)]
    recv, sent = S["ep_cnt_sems"].at[0], S["ep_cnt_sems"].at[1]
    pltpu.make_async_copy(src, dst, recv).start()
    for d in range(1, c.tp):
        peer = (me + d) % c.tp
        pltpu.make_async_remote_copy(
            src_ref=src, dst_ref=dst, send_sem=sent, recv_sem=recv, device_id=(peer,)
        ).start()
    tmpl = pltpu.make_async_copy(src, dst, recv)
    for _ in range(c.tp):
        tmpl.wait()
    sent_tmpl = pltpu.make_async_copy(src, dst, sent)
    for _ in range(c.tp - 1):
        sent_tmpl.wait()


def mk_dispatch(c: MKConfig, S: dict, me) -> None:
    """This rank's send segment for each destination d (ep_xs) into d's receive buffer
    (ep_xr) after the sources before this rank."""
    from sglang_tpu.megakernels.muse_megakernel.decode.spep.route import (
        T_DST,
        T_SEND,
        seg_dmas,
    )

    tab = S["ep_tab_s"]
    recv, sent = S["ep_a2a_sems"].at[0], S["ep_a2a_sems"].at[1]
    for d in range(c.tp):
        s0, d0 = tab[T_SEND, d], tab[T_DST, d]

        def one(i, carry, s0=s0, d0=d0, d=d):
            seg_copy(S["ep_xs"], S["ep_xr"], s0, d0, i, d, me, recv, sent)
            return carry

        jax.lax.fori_loop(0, seg_dmas(S, me, d), one, 0)


def mk_wait_dispatch(c: MKConfig, S: dict, me) -> None:
    """Waits for every source's segment into ep_xr and this rank's sends out of ep_xs."""
    from sglang_tpu.megakernels.muse_megakernel.decode.spep.route import (
        T_DMAS,
        seg_dmas,
    )

    tab = S["ep_tab_s"]
    wait_chunks(S["ep_xr"], S["ep_a2a_sems"].at[0], tab[T_DMAS, 0])
    wait_chunks(
        S["ep_xs"], S["ep_a2a_sems"].at[1], tab[T_DMAS, 1] - seg_dmas(S, me, me)
    )


def mk_wait_give_back(c: MKConfig, S: dict, me) -> None:
    """Waits for the y rows of this rank's slots on other ranks into ep_yb (the expert loop
    returns each item's rows to their sources, own ones locally)."""
    from sglang_tpu.megakernels.muse_megakernel.decode.spep.route import T_N

    tab = S["ep_tab_s"]
    n = sum(tab[T_N + me, d] for d in range(c.tp)) - tab[T_N + me, me]
    wait_chunks(S["ep_yb"], S["ep_a2a_sems"].at[2], n, rows=1)
