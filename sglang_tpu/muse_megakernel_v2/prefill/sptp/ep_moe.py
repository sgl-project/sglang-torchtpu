# SPDX-License-Identifier: Apache-2.0
"""EP MoE for the SP + TP prefill prototype (SPTP_MOE), in place of the expert-TP fused-RS
kernel. Same boundary: own rows' expert inputs and routing in, y [Ts, He] bf16 out (post-expert
norm and top-k weighted sum applied).

    ep8     E / tp whole experts per rank; prefill/spep's streamed remote-DMA dispatch (e4m3
            rows) and combine (bf16 rows).
    ep8rep  ep8's experts, no dispatch: every rank gathers its experts' rows from the
            all-gathered expert input (the AG prefill/sptp does for the fused-RS MoE anyway).
    ep4tp2  E / (tp / 2) whole experts per chip; its two cores split the intermediate for w13
            (gate / up columns) and the hidden width for w2 (columns), exchanging silu(gate) * up
            halves over die-to-die DMA, so every (row, slot) still returns once (two half rows).

Expert operands per layer (w13, s13, w2, s2), natural K order, w13 columns [gate | up]:
    ep8 / ep8rep: [E / tp, He / pack, 2I] / [E / tp, He / blk, 2I] / [E / tp, I / pack, He] /
        [E / tp, I / blk, He]
    ep4tp2: this core's half p of the chip's experts' intermediate (w13 [gate_p | up_p]) and
        of w2's columns: [Ec, He / pack, I] / [Ec, He / blk, I] / [Ec, I / pack, He / 2] /
        [Ec, I / blk, He / 2], Ec = E / (tp / 2)
"""

import functools
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.muse_megakernel_v2.common import a2a
from sglang_tpu.muse_megakernel_v2.common.config import PFConfig
from sglang_tpu.muse_megakernel_v2.common.consts import (
    LANE,
    SP_COMBINE_COLLECTIVE_ID,
    SP_DISPATCH_COLLECTIVE_ID,
    SPTP_EP_PAIR_COLLECTIVE_ID,
    small_row,
)
from sglang_tpu.muse_megakernel_v2.common.numerics import _rms
from sglang_tpu.muse_megakernel_v2.prefill.spep.program import (
    EXPERT_TILES,
    N_CHUNKS,
)

EP_VARIANTS = ("ep8", "ep8rep", "ep4tp2")
# Load-skew debugging only: when a list, every layer's [tp, E] per-source expert counts are
# appended at trace time (the recipe's stats mode returns them).
STATS: list | None = None
_F32, _BF16 = jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)
# rows per DMA of the expert-input gather and the half-h exchange (gmm_v2 groups start on
# GROUP_ALIGN rows, so chunk boundaries do too)
_ROWS_DMA = a2a.GROUP_ALIGN
_BIG_DMA = 256
_GATHER_BLOCK = 256
_HBM = pl.BlockSpec(memory_space=pltpu.HBM)
_SEM = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)


def variant() -> str:
    """SPTP_MOE: tp (the fused-RS kernel) or one of EP_VARIANTS."""
    v = os.environ.get("SPTP_MOE", "tp")
    if v != "tp" and v not in EP_VARIANTS:
        raise ValueError(f"SPTP_MOE={v}: tp or one of {EP_VARIANTS}")
    return v


def ranks_per_group(v: str) -> int:
    """Ranks sharing one expert group (whole experts per rank, or per two-core chip)."""
    return 2 if v == "ep4tp2" else 1


def expert_shapes(
    v: str, c: PFConfig, kind: str, inter: int, qblk: int
) -> list[tuple[tuple[int, ...], object]]:
    """Per-device (shape, dtype) of one layer's (w13, s13, w2, s2) under variant v; inter is the
    whole expert intermediate, qblk the fp4 scale block (fp8: 2 scale rows over K)."""
    tp, he = c.tp, c.expert_hidden
    rpg = ranks_per_group(v)
    el = c.n_experts * rpg // tp
    i13, n2 = inter // rpg, he // rpg
    if kind == "fp4":
        return [
            ((el, he // 8, 2 * i13), jnp.int32),
            ((el, he // qblk, 2 * i13), jnp.bfloat16),
            ((el, inter // 8, n2), jnp.int32),
            ((el, inter // qblk, n2), jnp.bfloat16),
        ]
    return [
        ((el, he // 4, 2 * i13), jnp.int32),
        ((el, 2, 2 * i13), jnp.bfloat16),
        ((el, inter // 4, n2), jnp.int32),
        ((el, 2, n2), jnp.bfloat16),
    ]


def _pad(n):
    return (n + a2a.SEG - 1) // a2a.SEG * a2a.SEG


def _excl(x, axis: int = 0):
    return jnp.cumsum(x, axis=axis) - x


class GroupPlan(NamedTuple):
    """Receiver group d's layout (expert-major, then source; every (source, expert) segment on
    SEG rows, every expert on GROUP_ALIGN rows) and its combine back to the sources' padded
    sorted order (a2a.A2APlan's)."""

    combine: jax.Array  # [chunk, tp * ec, 4]: from row, to row, SEG chunks, source rank
    recv_chunks: jax.Array  # [chunk] SEG-row DMAs this rank receives back per chunk
    sent_chunks: (
        jax.Array
    )  # [chunk] SEG-row DMAs this rank sends to other ranks per chunk
    group_sizes: jax.Array  # [el]
    chunk_rows: jax.Array  # [n_chunks + 1]
    send_shift: jax.Array  # [G], as A2APlan.send_shift
    seg_row: jax.Array  # [tp, el] receive row of each (source, local expert) segment


def group_plan(cnt_all, me, tp: int, rpg: int, n_chunks: int) -> GroupPlan:
    """cnt_all [tp, G] int32: source s's pairs per global expert. Groups of rpg ranks hold
    G / (tp / rpg) experts each; every rank of a group sends its share of each row back."""
    ng = tp // rpg
    g = cnt_all.shape[1]
    el, d = g // ng, me // rpg
    ec = el // n_chunks
    pc = _pad(cnt_all)
    pc3 = pc.reshape(tp, ng, el)
    tot = (pc3.sum(0) + a2a.GROUP_ALIGN - 1) // a2a.GROUP_ALIGN * a2a.GROUP_ALIGN
    dst_off = _excl(tot, axis=1)[None] + _excl(pc3, axis=0)  # [s, d, e]
    pad_src = _excl(pc, axis=1).reshape(tp, ng, el)
    ranks = jnp.broadcast_to(jnp.arange(tp, dtype=jnp.int32)[:, None], (tp, el))

    def by_chunk(x):  # [s, e] -> [chunk, s * ec]
        return x.reshape(tp, n_chunks, ec).transpose(1, 0, 2).reshape(n_chunks, -1)

    mine_in = pc3[:, d, :]
    combine = jnp.stack(
        [
            by_chunk(t)
            for t in (dst_off[:, d], pad_src[:, d], mine_in // a2a.SEG, ranks)
        ],
        axis=-1,
    )
    recv = pc3[me].reshape(ng, n_chunks, ec).sum((0, 2)) * rpg // a2a.SEG
    sent = by_chunk(jnp.where(ranks != me, mine_in, 0)).sum(1) // a2a.SEG
    chunk_tot = tot[d].reshape(n_chunks, ec).sum(1)
    chunk_rows = jnp.concatenate(
        [jnp.zeros((1,), chunk_tot.dtype), jnp.cumsum(chunk_tot)]
    )
    i32 = jnp.int32
    return GroupPlan(
        combine.astype(i32),
        recv.astype(i32),
        sent.astype(i32),
        tot[d].astype(i32),
        chunk_rows.astype(i32),
        (pad_src[me].reshape(g) - _excl(cnt_all[me])).astype(i32),
        dst_off[:, d].astype(i32),
    )


def chunk_group_sizes(gp: GroupPlan, j: int, n_chunks: int):
    """a2a.chunk_group_sizes on a GroupPlan."""
    el = gp.group_sizes.shape[0]
    mask = (jnp.arange(el) // (el // n_chunks)) == j
    return jnp.concatenate(
        [gp.chunk_rows[j : j + 1], jnp.where(mask, gp.group_sizes, 0)]
    ).astype(jnp.int32)


def gather_rows_call(cap: int, he: int):
    """(src [cap] int32, n [1], x [T, he / 128, 128] bf16) -> [cap, he] bf16: out row r = x row
    src[r] for r < n; blocks past n are left unwritten. x is 3-D so one row is whole tiles (a
    row DMA of 2-D x is off its 16-row tiling)."""
    B = _GATHER_BLOCK
    if cap % B:
        raise ValueError(f"gather rows {cap} not a multiple of {B}")

    def kernel(n_ref, src_ref, x_hbm, o_ref, buf, sem):
        i = pl.program_id(0)

        @pl.when(i * B < n_ref[0])
        def _():
            n = jnp.minimum(n_ref[0] - i * B, B)

            def issue(r, carry):
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(src_ref[r], 1)], buf.at[pl.ds(r, 1)], sem
                ).start()
                return carry

            jax.lax.fori_loop(0, n, issue, 0)
            tmpl = pltpu.make_async_copy(
                x_hbm.at[pl.ds(0, 1)], buf.at[pl.ds(0, 1)], sem
            )

            def wait(r, carry):
                tmpl.wait()
                return carry

            jax.lax.fori_loop(0, n, wait, 0)
            # rows past n hold stale data: never read back (outside every group)
            o_ref[...] = buf[...].reshape(B // 16, 16, he).reshape(B, he)

    def block(i, n):
        # past the last block, revisit it: no write-back
        last = jnp.maximum((n[0] + B - 1) // B - 1, 0)
        return (jnp.minimum(i, last), 0)

    def src_block(i, n):
        return (block(i, n)[0],)

    def run(src, n, x):
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((cap, he), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(cap // B,),
                in_specs=[
                    pl.BlockSpec((B,), src_block, memory_space=pltpu.SMEM),
                    _HBM,
                ],
                out_specs=pl.BlockSpec((B, he), block),
                scratch_shapes=[
                    pltpu.VMEM((B, he // 128, 128), jnp.bfloat16),
                    pltpu.SemaphoreType.DMA(()),
                ],
            ),
            name="sptp_ep_gather",
        )(n, src, x)

    return run


def finish_fp8_call(cap: int, he: int, eps: float, wcols: int, wblk: int, wlane: int):
    """(rows [2] = (lo, hi), y [cap, he] bf16, w [cap, *] u32, post [1, he] f32) -> u32 [cap,
    row_words(he)]: rows of [lo, hi) as a2a.pack_rows(e4m3(w * rms(y * post)), scale), w the
    f32 bits in column wblk * wcols + wlane of each row; the rest unwritten. e4m3 subnormals go to
    zero, as unpack_rows decodes them."""
    B, q = a2a.UNPACK_ROWS, he // 4
    W = a2a.row_words(he)

    def kernel(blk_ref, y_ref, w_ref, post_ref, o_ref):
        @pl.when(blk_ref[0] + pl.program_id(0) < blk_ref[1])
        def _():
            x = y_ref[...].astype(jnp.float32) * post_ref[...]
            r = jax.lax.rsqrt(jnp.mean(x * x, axis=1, keepdims=True) + eps)
            wt = pltpu.bitcast(w_ref[:, wlane : wlane + 1], jnp.float32)
            x = x * (r * wt)
            sc = jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True), 1e-30) / 448.0
            v = (x / sc).astype(jnp.float8_e4m3fn).astype(jnp.float32)
            bits = pltpu.bitcast(v, jnp.uint32)
            # f32 -> e4m3 bits: sign, exponent rebased from 127 to 7, top 3 mantissa bits
            code = ((bits >> 24) & 0x80) | (((bits >> 20) - (120 << 3)) & 0x7F)
            code = jnp.where(jnp.abs(v) >= 2.0**-6, code, (bits >> 24) & 0x80)
            words = code[:, :q]
            for b in range(1, 4):
                words = words | (code[:, b * q : (b + 1) * q] << (8 * b))
            o_ref[:, :q] = words
            o_ref[:, q:] = jnp.broadcast_to(pltpu.bitcast(sc, jnp.uint32), (B, W - q))

    def block(i, blk):
        return (jnp.minimum(blk[0] + i, jnp.maximum(blk[1] - 1, blk[0])), 0)

    def run(rows, y, w, post):
        lo, hi = rows[0], rows[1]
        blk = jnp.stack([lo // B, (hi + B - 1) // B]).astype(jnp.int32)
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((cap, W), jnp.uint32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(cap // B,),
                in_specs=[
                    pl.BlockSpec((B, he), block),
                    pl.BlockSpec((B, wcols), lambda i, blk: (block(i, blk)[0], wblk)),
                    pl.BlockSpec((1, he), lambda i, blk: (0, 0)),
                ],
                out_specs=pl.BlockSpec((B, W), block),
            ),
            name="sptp_ep_finish_fp8",
        )(blk, y, w, post)

    return run


def _unpack_sum(words, he: int):
    """u32 a2a.pack_rows rows [n, row_words(he)] -> f32 [n, he] (XLA)."""
    q = he // 4
    w = words[:, :q]
    b = [
        jax.lax.bitcast_convert_type(
            ((w >> (8 * k)) & 0xFF).astype(jnp.uint8), jnp.float8_e4m3fn
        )
        for k in range(4)
    ]
    x = jnp.concatenate([t.astype(jnp.float32) for t in b], axis=1)
    return x * jax.lax.bitcast_convert_type(words[:, q : q + 1], jnp.float32)


_BIN_MAX = 64  # largest segment DMA in SEG-row chunks (512 rows)


def _seg_copy_n(src_buf, dst_buf, s0, d0, rows: int, peer, me, recv, sent) -> None:
    """a2a.seg_copy of `rows` rows (a multiple of SEG) from src row s0 to peer's dst row d0."""
    src = src_buf.at[pl.ds(pl.multiple_of(s0, a2a.SEG), rows)]
    dst = dst_buf.at[pl.ds(pl.multiple_of(d0, a2a.SEG), rows)]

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


def send_bin(
    tp: int,
    rows_out: int,
    width: int,
    dtype,
    cid: int,
    name: str,
    chained: bool,
    chain_barrier: bool = True,
):
    """a2a._send with each segment in few DMAs (_BIN_MAX-chunk DMAs, then one per set bit of the
    remainder) instead of one per SEG rows: the combine is bound by DMA count, not bytes
    (fp8 rows took as long as bf16). Receivers still wait per SEG-row chunk: DMA semaphores
    count bytes. chain_barrier=False: a chained call skips the entry barrier (the first call's
    barrier already saw every peer's destination live), so ranks do not sync per chunk."""
    seg = a2a.SEG

    def kernel(tab_ref, me_ref, src_hbm, *refs):
        n_chunks = tab_ref.shape[0]
        out_hbm, sems = refs[-1 - 2 * n_chunks], refs[-2 * n_chunks :]
        me = me_ref[0]
        if chain_barrier or not chained:
            bar = pltpu.get_barrier_semaphore()
            for p_ in range(tp):
                pl.semaphore_signal(
                    bar, device_id=(p_,), device_id_type=pl.DeviceIdType.MESH
                )
            pl.semaphore_wait(bar, tp)
        n_seg = tab_ref.shape[1]

        for c in range(n_chunks):
            recv, sent = sems[2 * c], sems[2 * c + 1]

            def segment(i, carry, c=c, recv=recv, sent=sent):
                fr, to, n, peer = (tab_ref[c, i, j] for j in range(4))

                def big(k, cc):
                    off = k * (_BIN_MAX * seg)
                    _seg_copy_n(
                        src_hbm,
                        out_hbm,
                        fr + off,
                        to + off,
                        _BIN_MAX * seg,
                        peer,
                        me,
                        recv,
                        sent,
                    )
                    return cc

                nb = n // _BIN_MAX
                jax.lax.fori_loop(0, nb, big, 0)
                rem = n - nb * _BIN_MAX
                bit = _BIN_MAX // 2
                while bit >= 1:
                    off = (nb * _BIN_MAX + (rem // (2 * bit)) * (2 * bit)) * seg

                    @pl.when((rem & bit) != 0)
                    def _(off=off, bit=bit):
                        _seg_copy_n(
                            src_hbm,
                            out_hbm,
                            fr + off,
                            to + off,
                            bit * seg,
                            peer,
                            me,
                            recv,
                            sent,
                        )

                    bit //= 2
                return carry

            jax.lax.fori_loop(0, n_seg, segment, 0)

    def run(tab, me, src, prev=None):
        n_chunks = tab.shape[0]
        operands = (tab, me, src) + ((prev,) if chained else ())
        return pl.pallas_call(
            kernel,
            out_shape=(jax.ShapeDtypeStruct((rows_out, width), dtype),)
            + (pltpu.SemaphoreType.DMA(()),) * (2 * n_chunks),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[_HBM] * (2 if chained else 1),
                out_specs=(_HBM,) + (_SEM,) * (2 * n_chunks),
            ),
            input_output_aliases={3: 0} if chained else {},
            compiler_params=pltpu.CompilerParams(
                collective_id=cid if chain_barrier or not chained else None
            ),
            name=name + "_bin",
        )(*operands)

    return run


def _copy_rows(src, dst, lo, hi, me, peer, recv, sent) -> None:
    """Start rows [lo, hi) (GROUP_ALIGN-aligned) of src into the same rows of dst: locally when
    peer == me, else into peer's dst (DMAs of _BIG_DMA rows, then _ROWS_DMA rows)."""
    n_big = (hi - lo) // _BIG_DMA
    tail = lo + n_big * _BIG_DMA

    def start(r0, rows):
        s = src.at[pl.ds(pl.multiple_of(r0, _ROWS_DMA), rows)]
        d = dst.at[pl.ds(pl.multiple_of(r0, _ROWS_DMA), rows)]

        @pl.when(peer == me)
        def _():
            pltpu.make_async_copy(s, d, recv).start()

        @pl.when(peer != me)
        def _():
            pltpu.make_async_remote_copy(
                src_ref=s,
                dst_ref=d,
                send_sem=sent,
                recv_sem=recv,
                device_id=(peer,),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()

    def big(k, c):
        start(lo + k * _BIG_DMA, _BIG_DMA)
        return c

    def small(k, c):
        start(tail + k * _ROWS_DMA, _ROWS_DMA)
        return c

    jax.lax.fori_loop(0, n_big, big, 0)
    jax.lax.fori_loop(0, (hi - tail) // _ROWS_DMA, small, 0)


def _wait_rows(buf, sem, lo, hi) -> None:
    """Wait for _copy_rows(lo, hi)'s DMAs on sem."""
    n_big = (hi - lo) // _BIG_DMA
    n_small = (hi - lo - n_big * _BIG_DMA) // _ROWS_DMA
    a2a.wait_chunks(buf, sem, n_big, _BIG_DMA)
    a2a.wait_chunks(buf, sem, n_small, _ROWS_DMA)


def half_exchange_call(cap: int, half: int):
    """(rows [2] = (lo, hi), me [1], h [cap, half], prev [cap, 2 half] or none) -> [cap, 2 half]:
    rows [lo, hi) of this core's half h into columns half p = me % 2 of its own buffer and of its
    sibling's (die-to-die); returns once the sibling's rows landed in the other half."""

    def kernel(rows_ref, me_ref, h_hbm, *refs):
        out_hbm, lsem, rsem, ssem = refs[-4:]
        me = me_ref[0]
        p = me % 2
        sib = me + 1 - 2 * p
        bar = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(bar, device_id=(sib,), device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(bar, 1)
        lo, hi = rows_ref[0], rows_ref[1]
        mine = out_hbm.at[:, pl.ds(pl.multiple_of(p * half, half), half)]
        theirs = out_hbm.at[:, pl.ds(pl.multiple_of((1 - p) * half, half), half)]
        _copy_rows(h_hbm, mine, lo, hi, me, me, lsem, ssem)
        _copy_rows(h_hbm, mine, lo, hi, me, sib, rsem, ssem)
        _wait_rows(mine, lsem, lo, hi)
        _wait_rows(mine, ssem, lo, hi)
        _wait_rows(theirs, rsem, lo, hi)

    def run(rows, me, h, prev=None):
        chained = prev is not None
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((cap, 2 * half), h.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[_HBM] * (2 if chained else 1),
                out_specs=_HBM,
                scratch_shapes=[pltpu.SemaphoreType.DMA(())] * 3,
            ),
            input_output_aliases={3: 0} if chained else {},
            compiler_params=pltpu.CompilerParams(
                collective_id=SPTP_EP_PAIR_COLLECTIVE_ID
            ),
            name="sptp_ep_half_xchg",
        )(rows, me, h, *((prev,) if chained else ()))

    return run


def build_ep_moe(c: PFConfig, v: str, axis: str = "model"):
    """The EP MoE of variant v: moe(l, me, xe8, xs, ids, tw, xe_all, experts, sm) -> y [Ts, He]
    bf16. xe8 [Ts, He] e4m3 / xs [Ts, 1]: own rows' expert input (ep8); xe_all [T, He] bf16:
    every row's (ep8rep / ep4tp2); ids / tw [Ts, top_k] own rows', ids_all [T, top_k] every
    row's (ep8rep / ep4tp2)."""
    from sglang_tpu.moe.pallas.gmm_v2 import TileSizes, gmm_v2

    if v not in EP_VARIANTS:
        raise ValueError(f"EP MoE variant {v}: one of {EP_VARIANTS}")
    if len(c.expert_kinds) != c.n_layers:
        raise ValueError(f"expert_kinds {c.expert_kinds}: one per layer needed")
    if c.expert_groups or c.sp_ep_layout:
        raise ValueError(
            "the sptp EP MoE takes per-layer experts in the natural layout"
        )
    T, tp, K, He = c.rows, c.tp, c.top_k, c.expert_hidden
    Ts = T // tp
    rpg = ranks_per_group(v)
    G = c.n_experts
    El = G * rpg // tp  # experts per group
    P = Ts * K
    Pp = P + G * (a2a.SEG - 1)
    # receive rows: every row's every slot, padded (gather / unpack blocks)
    cap = T * K + G * (a2a.SEG - 1) + El * (a2a.GROUP_ALIGN - 1)
    blk = max(a2a.UNPACK_ROWS, _GATHER_BLOCK)
    cap = -(-cap // blk) * blk
    n_chunks = int(os.environ.get("SPTP_EP_CHUNKS", str(N_CHUNKS)))
    if El % n_chunks:
        raise ValueError(f"SPTP_EP_CHUNKS={n_chunks}: {El} experts per group")
    xchg = a2a.exchange(tp, cap, Pp, He) if v == "ep8" else None
    # SPTP_EP_BIN=1: dispatch / combine segments in few large DMAs (send_bin)
    # SPTP_EP_CHAIN_NOBAR=1 (with SPTP_EP_BIN): no per-chunk barrier after the first combine
    chain_bar = os.environ.get("SPTP_EP_CHAIN_NOBAR", "0") != "1"
    if os.environ.get("SPTP_EP_BIN", "0") == "1":
        sender = functools.partial(send_bin, chain_barrier=chain_bar)
    elif not chain_bar:
        raise ValueError("SPTP_EP_CHAIN_NOBAR needs SPTP_EP_BIN=1")
    else:
        sender = a2a._send
    if v == "ep8" and sender is not a2a._send:
        xchg = xchg._replace(
            dispatch_send=send_bin(
                tp,
                cap,
                a2a.row_words(He),
                jnp.uint32,
                SP_DISPATCH_COLLECTIVE_ID,
                "sp_moe_dispatch",
                False,
            ),
            combine_first=send_bin(
                tp,
                Pp,
                He,
                jnp.bfloat16,
                SP_COMBINE_COLLECTIVE_ID,
                "sp_moe_combine",
                False,
            ),
            combine_next=sender(
                tp,
                Pp,
                He,
                jnp.bfloat16,
                SP_COMBINE_COLLECTIVE_ID,
                "sp_moe_combine",
                True,
            ),
        )
    hw = He // rpg  # combine row width per rank
    comb = {
        ch: sender(
            tp,
            rpg * Pp,
            hw,
            jnp.bfloat16,
            SP_COMBINE_COLLECTIVE_ID,
            "sp_moe_combine",
            ch,
        )
        for ch in (False, True)
    }
    wait = a2a._wait("sp_moe_wait")
    gather = gather_rows_call(cap, He)
    # SPTP_EP_COMBINE=fp8 (ep8rep): post-expert norm and top-k weight at the expert, rows back as
    # e4m3 + row scale (half the bf16 combine bytes); the owner only sums its slots
    fp8_comb = os.environ.get("SPTP_EP_COMBINE", "bf16") == "fp8"
    if fp8_comb and v == "ep4tp2":
        raise ValueError(
            "SPTP_EP_COMBINE=fp8 takes SPTP_MOE=ep8 / ep8rep (a whole row per rank)"
        )
    # the top-k weight: ep8 carries it in dispatch word He / 4 + 1, ep8rep gathers it per row
    finish = (
        finish_fp8_call(cap, He, c.post_eps, LANE, He // 4 // LANE, 1)
        if v == "ep8"
        else finish_fp8_call(cap, He, c.post_eps, 1, 0, 0)
    )
    comb_ep8 = (
        {False: xchg.combine_first, True: xchg.combine_next} if v == "ep8" else None
    )
    if fp8_comb:
        W = a2a.row_words(He)
        comb = {
            ch: sender(
                tp, Pp, W, jnp.uint32, SP_COMBINE_COLLECTIVE_ID, "sp_moe_combine", ch
            )
            for ch in (False, True)
        }
        if v == "ep8":
            comb_ep8 = comb
    pair = None
    stats = STATS  # read at build time; appended to at trace time

    def gmm(kind, lhs, group_sizes, rhs, scale, fuse_act=None):
        if scale.ndim == 3:  # [E, K / block, N] -> gmm_v2's [E, K / block, 1, N]
            scale = scale[:, :, None, :]
        return gmm_v2(
            lhs=lhs,
            rhs=rhs,
            group_sizes=group_sizes,
            group_offset=jnp.ones((1,), jnp.int32),
            rhs_scale=scale,
            zero_initialize=False,
            preferred_element_type=_BF16,
            rhs_quant_dtype=jnp.float4_e2m1fn if kind == "fp4" else jnp.float8_e4m3fn,
            maybe_quantize_lhs=True,
            lhs_scale_per_row=True,
            fuse_act=fuse_act,
            tile_info=TileSizes(*EXPERT_TILES),
        )

    def sorted_rows(ids_own, gp_send_shift):
        """Own pairs' padded-layout rows (the combine destination) in row-major order."""
        flat = ids_own.reshape(P)
        order = jnp.argsort(flat, stable=True)
        rows = jnp.arange(P, dtype=jnp.int32) + gp_send_shift[flat[order]]
        return rows[jnp.argsort(order)]

    def own_counts(ids_own):
        return jnp.sum(
            (
                ids_own.reshape(P, 1) == jnp.arange(G, dtype=ids_own.dtype)[None, :]
            ).astype(jnp.int32),
            axis=0,
        )

    def recv_pairs(gp: GroupPlan, cnt_all, ids_all, me):
        """[cap] (row, slot) pair index of each receive row of this rank's group (padding: 0)."""
        flat = ids_all.reshape(T * K)
        order = jnp.argsort(flat, stable=True)
        g = flat[order]
        s = order // (K * Ts)
        off = _excl(cnt_all.sum(0))[None, :] + _excl(cnt_all, axis=0)  # [s, g]
        k = jnp.arange(T * K, dtype=jnp.int32) - off[s, g]
        mine = (g // El) == (me // rpg)
        dst = jnp.where(mine, gp.seg_row[s, g % El] + k, cap)
        return jnp.zeros((cap,), jnp.int32).at[dst].set(order, mode="drop")

    def moe_ep8(l, me, xe8, xs, ids, tw, experts, post):
        """prefill/spep's moe: dispatch and combine by streamed remote-DMA a2as."""
        kind = c.expert_kinds[l]
        w13, s13, w2, s2 = experts[4 * l : 4 * l + 4]
        flat = ids.reshape(P)
        order = jnp.argsort(flat, stable=True)
        sorted_ids = flat[order]
        cnt = own_counts(ids)
        pln = a2a.plan(
            jax.lax.all_gather(cnt[None], axis, axis=0, tiled=True),
            me,
            tp,
            El,
            n_chunks,
        )
        rows = a2a.padded_rows(pln, sorted_ids)
        me1 = me.reshape(1)
        src = (order // K)[jnp.zeros((Pp,), jnp.int32).at[rows].set(jnp.arange(P))]
        send = a2a.pack_rows(xe8, xs)[src]
        if fp8_comb:
            tw_send = tw.reshape(P)[order][
                jnp.zeros((Pp,), jnp.int32).at[rows].set(jnp.arange(P))
            ]
            send = send.at[:, He // 4 + 1].set(
                jax.lax.bitcast_convert_type(tw_send, jnp.uint32)
            )
        recv, *dsems = xchg.dispatch_send(pln.dispatch, me1, send)
        back, csems, ccnts, ys = None, [], [], []
        for j in range(n_chunks):
            sems, cnts, keep = [dsems[2 * j]], [pln.dispatch_counts[j, 0]], ()
            if j == n_chunks - 1:
                sems += dsems[1::2]
                cnts += list(pln.dispatch_counts[:, 1])
                keep = (send,)
            recv = xchg.wait(recv, jnp.stack(cnts), sems, *keep)
            lo, hi = pln.chunk_rows[j], pln.chunk_rows[j + 1]
            gs = a2a.chunk_group_sizes(pln, j, n_chunks)
            x = a2a.unpack_rows(recv, lo, hi, He)
            y = gmm(kind, gmm(kind, x, gs, w13, s13, "silu"), gs, w2, s2)
            if fp8_comb:
                y = finish(jnp.stack([lo, hi]), y, recv, post)
            tab = pln.combine[j : j + 1]
            if back is None:
                back, *cs = comb_ep8[False](tab, me1, y)
            else:
                back, *cs = comb_ep8[True](tab, me1, y, back)
            recv, back, dsems, cs = jax.lax.optimization_barrier(
                (recv, back, dsems, cs)
            )
            csems += cs
            ccnts += list(pln.combine_counts[j])
            ys.append(y)
        back = xchg.wait(back, jnp.stack(ccnts), csems, *ys)
        own = back[rows[jnp.argsort(order)]]
        if fp8_comb:
            return _unpack_sum(own, He).reshape(Ts, K, He).sum(1).astype(_BF16)
        return own.reshape(Ts, K, He)

    def moe_local(l, me, ids, ids_all, tw_all, xe_all, experts, post):
        """ep8rep / ep4tp2: this group's rows gathered from the every-row expert input."""
        kind = c.expert_kinds[l]
        w13, s13, w2, s2 = experts[4 * l : 4 * l + 4]
        cnt_all = jax.lax.all_gather(own_counts(ids)[None], axis, axis=0, tiled=True)
        if stats is not None:
            stats.append(cnt_all)
        gp = group_plan(cnt_all, me, tp, rpg, n_chunks)
        pairs = recv_pairs(gp, cnt_all, ids_all, me)
        if fp8_comb:
            w_r = jax.lax.bitcast_convert_type(
                tw_all.reshape(T * K)[pairs].reshape(cap, 1), jnp.uint32
            )
        x = gather(
            pairs // K,
            gp.chunk_rows[-1:],
            xe_all.reshape(T, He // 128, 128),
        )
        me1 = me.reshape(1)
        p = me % 2
        back, csems, ccnts, keep, hfull = None, [], [], [], None
        for j in range(n_chunks):
            lo, hi = gp.chunk_rows[j], gp.chunk_rows[j + 1]
            gs = chunk_group_sizes(gp, j, n_chunks)
            h = gmm(kind, x, gs, w13, s13, "silu")
            if rpg == 2:
                # [cap, I]: both cores' halves of every row (natural intermediate order)
                h = hfull = pair(jnp.stack([lo, hi]), me1, h, hfull)
            y = gmm(kind, h, gs, w2, s2)
            if fp8_comb:
                y = finish(jnp.stack([lo, hi]), y, w_r, post)
            tab = gp.combine[j : j + 1]
            if (
                rpg == 2
            ):  # this core's column half lands in half p of the sources' buffers
                tab = tab.at[..., 1].add(p * Pp)
            if back is None:
                back, *cs = comb[False](tab, me1, y)
            else:
                back, *cs = comb[True](tab, me1, y, back)
            back, cs = jax.lax.optimization_barrier((back, cs))
            csems += cs
            ccnts += [gp.recv_chunks[j], gp.sent_chunks[j]]
            keep.append(y)
        back = wait(back, jnp.stack(ccnts), csems, *keep)
        idx = sorted_rows(ids, gp.send_shift)
        if fp8_comb:
            return _unpack_sum(back[idx], He).reshape(Ts, K, He).sum(1).astype(_BF16)
        if rpg == 2:
            return jnp.concatenate([back[:Pp][idx], back[Pp:][idx]], axis=-1).reshape(
                Ts, K, He
            )
        return back[idx].reshape(Ts, K, He)

    def combine(y, tw, sm):
        post = small_row(sm, "post_expert_w")[0, :He]
        ynorm = _rms(y.astype(_F32) * post, c.post_eps)
        return jnp.sum(ynorm * tw[:, :, None], axis=1).astype(_BF16)

    def moe(l, me, xe8, xs, ids, tw, ids_all, tw_all, xe_all, experts, sm):
        nonlocal pair
        post = small_row(sm, "post_expert_w")[:, :He]
        if v == "ep8":
            y = moe_ep8(l, me, xe8, xs, ids, tw, experts, post)
            return y if fp8_comb else combine(y, tw, sm)
        if rpg == 2 and pair is None:
            inter_w = experts[4 * l + 2].shape[1] * (
                8 if c.expert_kinds[l] == "fp4" else 4
            )
            pair = half_exchange_call(cap, inter_w // 2)
        y = moe_local(l, me, ids, ids_all, tw_all, xe_all, experts, post)
        return y if fp8_comb else combine(y, tw, sm)

    return moe
