# SPDX-License-Identifier: Apache-2.0
"""SP + TP x_norm all-gather and qkvg card as one Pallas kernel.

The e4m3 own rows go to every rank by in-kernel remote DMA (common.coll.GridColl's grid route:
x, y, then the partner core) one row tile at a time, and each tile's qkvg runs as soon as it has
landed, so the gather of the next tiles hides under the matmul (XLA's AG plus a chunked Pallas
qkvg overlapped only partly). Tile j holds rows [j * seg, (j + 1) * seg) of every rank's block.
The layer's wqkvg stays in VMEM for the whole kernel (one HBM read per layer, not per chunk).
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.coll import GridColl, ag_kinds
from sglang_tpu.megakernels.muse_megakernel.common.config import PFConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    SPTP_XAG_QKVG_COLLECTIVE_ID,
    small_row,
)
from sglang_tpu.megakernels.muse_megakernel.common.numerics import _rope_roll
from sglang_tpu.megakernels.muse_megakernel.common.trace import _scope

_FP8_MAX = 448.0
# rows of one rank block per tile (fp8 sublane tile: whole 32-row tiles)
SEG = 32
# from this many own rows: 64-row tiles (the ICI AG bounds the kernel; larger hops cost less per
# row) and 256-column accumulators (half the spills of one [rows, nq]); fewer rows lose more to
# the longer pipeline fill than they gain
BIG_ROWS, SEG_BIG, NT = 1024, 64, 256
# fp8 contraction depth per MXU pass
KC = 512


def _split_dot(a, b, dims=(((1,), (0,)), ((), ()))):
    """f32 a @ 0/1 matrix b as two bf16 MXU passes (a's bf16 head plus its bf16 residual):
    relative error ~2^-17, a third of Precision.HIGHEST's passes."""
    hi = a.astype(jnp.bfloat16)
    lo = (a - hi.astype(jnp.float32)).astype(jnp.bfloat16)
    bb = b.astype(jnp.bfloat16)
    f32 = jnp.float32
    return jax.lax.dot_general(
        hi, bb, dims, preferred_element_type=f32
    ) + jax.lax.dot_general(lo, bb, dims, preferred_element_type=f32)


def _heads_rms_split(x, n_heads: int, d: int, eps: float, gain=1.0):
    """qkvg._heads_rms_mxu with the two head-matrix dots as _split_dot."""
    w = n_heads * d
    blk = (
        jax.lax.broadcasted_iota(jnp.int32, (w, 128), 0) // d
        == jax.lax.broadcasted_iota(jnp.int32, (w, 128), 1)
    ).astype(jnp.float32)
    inv = jax.lax.rsqrt(_split_dot(x * x, blk) * (1.0 / d) + eps)
    inv_w = _split_dot(inv, blk, (((1,), (1,)), ((), ())))
    return x * inv_w * gain


def _rope_tiled(x, n_heads: int, d: int, cos_x, sin_x):
    """numerics._rope_roll with the tables widened once to a 128-lane vreg (two heads) and the
    pair sign folded into the sin table, so the per-head copies are whole vregs."""
    w = n_heads * d
    if 128 % d or w % 128:
        return _rope_roll(x, n_heads, d, cos_x, sin_x)
    r = 128 // d
    lane = jax.lax.broadcasted_iota(jnp.int32, (x.shape[0], 128), 1)
    even = (lane % 2) == 0
    c1 = jnp.concatenate([cos_x] * r, axis=1) if r > 1 else cos_x
    s1 = jnp.concatenate([sin_x] * r, axis=1) if r > 1 else sin_x
    s1 = jnp.where(even, -s1, s1)
    c = jnp.concatenate([c1] * (w // 128), axis=1)
    sg = jnp.concatenate([s1] * (w // 128), axis=1)
    lw = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    partner = jnp.where(
        (lw % 2) == 0,
        pltpu.roll(x, shift=w - 1, axis=1),
        pltpu.roll(x, shift=1, axis=1),
    )
    return x * c + partner * sg


def qkv_epilogue_split(c: PFConfig, qkvg, rope):
    """qkvg.qkv_epilogue with _heads_rms_split and _rope_tiled."""
    qd, kvd, hd = c.q_dim, c.kv_dim, c.head_dim
    q = _heads_rms_split(qkvg[:, :qd], c.q_heads, hd, c.rms_eps, gain=c.scale_query_by)
    k = _heads_rms_split(qkvg[:, qd : qd + kvd], c.kv_heads, hd, c.rms_eps)
    if rope is not None:
        q = _rope_tiled(q, c.q_heads, hd, rope[:, :hd], rope[:, hd:])
        k = _rope_tiled(k, c.kv_heads, hd, rope[:, :hd], rope[:, hd:])
    kv = jnp.concatenate([k, qkvg[:, qd + kvd : qd + 2 * kvd]], axis=1)
    return (
        q.astype(jnp.bfloat16),
        kv.astype(jnp.bfloat16),
        qkvg[:, qd + 2 * kvd :].astype(jnp.bfloat16),
    )


def _pipeline(stages: tuple, order: tuple, nt: int) -> None:
    """common.coll.run_pipeline with a chosen stage order per iteration: stage k runs on tile
    i - k. Running the DMA relays before the compute gives every relay's sends a whole compute
    to land (run_pipeline's later-stages-first order issues the partner share right after the
    compute that waits for it)."""
    n_it = nt + len(stages) - 1

    def body(i, carry):
        for k in order:
            j = i - k

            @pl.when(jnp.logical_and(j >= 0, j < nt))
            def _(st=stages[k], j=j):
                with _scope(f"pf_{st.__name__}"):
                    st(j)

        return carry

    jax.lax.fori_loop(0, n_it, body, 0)


class _RowBlocks:
    """pad [S, tp * seg, W] seen as GridColl's [S, tp] blocks: block (s, r) = rows of rank r."""

    def __init__(self, ref, seg: int):
        self.ref, self.seg = ref, seg

    @property
    def at(self):
        return self

    def __getitem__(self, idx):
        s, r = idx
        r0 = (
            r * self.seg
            if isinstance(r, int)
            else pl.multiple_of(r * self.seg, self.seg)
        )
        return self.ref.at[s, pl.ds(r0, self.seg)]


def xag_qkvg_call(c: PFConfig, rope: bool, axis: str = "model"):
    """(layer [1] i32, stream [Ts, H] f32 own rows, rope [T, 2 hd] f32, stacked wqkvg
    [L, H, nq] e4m3, smalls [L, 16, H] f32) -> (q [Hkv, T * G, 128], kv [T, 2 kvd], gate
    [T, qd]) bf16; rope False: a NoPE layer. The pre-attention rms and e4m3 row quant run per
    own tile here and the row scales travel with the rows (one [8, 128] f32 tile per rank block,
    scales in row 0's first SEG lanes). Each tile's rows go out as two row halves in one block,
    so a half's epilogue (VPU) overlaps the next half's dot (MXU). q is batched RPA's query
    layout ([Hkv, T, G, 128] bytes): head g of every row goes to rows g, g + G, ... by a
    sublane-strided f32 store, then one cast."""
    T, H, tp, nq = c.rows, c.hidden, c.tp, c.qkvg_dim
    big = T // c.tp >= BIG_ROWS
    seg, kc, m_split = SEG_BIG if big else SEG, KC, 2
    ncol = NT if big else nq
    qd, kvd, hd = c.q_dim, c.kv_dim, c.head_dim
    kvh, gq = c.kv_heads, c.q_heads // c.kv_heads
    Ts = T // tp
    tm = tp * seg
    nt = Ts // seg
    if Ts % seg or H % kc or nq % ncol or hd != 64:
        raise ValueError(
            f"{Ts} rows per rank / hidden {H} / qkvg {nq} / head_dim {hd} do not tile by "
            f"{seg} / {kc} / {ncol} / 64"
        )
    # a peer runs at most one stage spacing ahead per stage (post_moe's / attn_out's sizing)
    n_slots = 5
    kinds = ag_kinds("x") + ag_kinds("xsc")

    def kernel(
        lyr,
        x_hbm,
        rope_hbm,
        w_hbm,
        sm_hbm,
        q_hbm,
        kv_hbm,
        g_hbm,
        w_v,
        sm_v,
        pad,
        _xs_v,
        rope_v,
        q_v,
        kv_v,
        g_v,
        w_sem,
        own_sem,
        in_sem,
        out_sem,
        xin_v,
        sc_pad,
        *rest,
    ):
        *coll_sems, qs_v = rest
        me = jax.lax.axis_index(axis).astype(jnp.int32)

        def slot_of(j):
            return j % n_slots

        col = GridColl(
            tp, me, {k: coll_sems[2 * i : 2 * i + 2] for i, k in enumerate(kinds)}
        )
        blocks = _RowBlocks(pad, seg)
        kp = (("x", blocks), ("xsc", sc_pad))
        l = lyr[0]
        # smalls first: the fused norm of tile 0 needs them, the dot not before iteration 3
        w_cps = [
            pltpu.make_async_copy(sm_hbm.at[l], sm_v, w_sem.at[1]),
            pltpu.make_async_copy(w_hbm.at[l], w_v, w_sem.at[0]),
        ]

        def own_load(j):
            rows = x_hbm.at[pl.ds(pl.multiple_of(j * seg, seg), seg)]
            return pltpu.make_async_copy(rows, xin_v.at[j % 2], own_sem.at[j % 2])

        def own_norm(j):
            """program._rms_fp8_rows of own tile j into its pad block and scale tile."""
            s = slot_of(j)
            x32 = xin_v[j % 2]
            w = small_row(sm_v[...], "pre_attn_w")
            r = jax.lax.rsqrt(
                jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + c.rms_eps
            )
            m = jnp.max(jnp.abs(x32 * w), axis=-1, keepdims=True)
            sc = jnp.maximum(m * r, 1e-30) / _FP8_MAX
            v = x32 * (r / sc) * w
            blocks.at[s, me][...] = v.astype(jnp.float8_e4m3fn)
            # [seg, 1] -> lanes of one row (exact: one nonzero term per lane)
            diag = jax.lax.broadcasted_iota(
                jnp.int32, (seg, 128), 0
            ) == jax.lax.broadcasted_iota(jnp.int32, (seg, 128), 1)
            row = jnp.sum(jnp.where(diag, sc, 0.0), axis=0, keepdims=True)
            sc_pad[s, me] = jnp.broadcast_to(row, (8, 128))

        def gathered_scales(s):
            """Every rank block's scales of slot s as the tile's [tm, 1] column."""
            diag = jax.lax.broadcasted_iota(
                jnp.int32, (seg, 128), 0
            ) == jax.lax.broadcasted_iota(jnp.int32, (seg, 128), 1)
            cols = [
                jnp.sum(
                    jnp.where(diag, sc_pad[s, p][0:1, :], 0.0),
                    axis=1,
                    keepdims=True,
                )
                for p in range(tp)
            ]
            return jnp.concatenate(cols, axis=0)

        def src_rows(j, r):
            return pl.ds(pl.multiple_of(r * Ts + j * seg, seg), seg)

        def tile_rows(r):
            return pl.ds(r * seg, seg)

        def in_loads(j):
            b = j % 2
            srcs = [(rope_hbm, rope_v)] if rope else []
            return [
                pltpu.make_async_copy(
                    h.at[src_rows(j, p)],
                    v.at[b, tile_rows(p)],
                    in_sem.at[i, b],
                )
                for i, (h, v) in enumerate(srcs)
                for p in range(tp)
            ]

        def out_writes(j):
            b = j % 2
            cps = []
            for p in range(tp):
                dst = src_rows(j, p)
                cps.append(
                    (
                        q_v.at[b, :, pl.ds(p * seg * gq, seg * gq)],
                        q_hbm.at[
                            :,
                            pl.ds(
                                pl.multiple_of((p * Ts + j * seg) * gq, seg * gq),
                                seg * gq,
                            ),
                        ],
                    )
                )
                cps.append((kv_v.at[b, tile_rows(p)], kv_hbm.at[dst]))
                cps.append((g_v.at[b, tile_rows(p)], g_hbm.at[dst]))
            return [
                pltpu.make_async_copy(a, d, out_sem.at[i % 3, b])
                for i, (a, d) in enumerate(cps)
            ]

        # tile 0's own rows ahead of the 18.9 MB weight copy, which it would queue behind
        w_cps[0].start()
        own_load(0).start()
        # every peer is in the kernel before anyone writes into its pads
        col.barrier()
        w_cps[1].start()

        def s1(j):
            own_load(j).wait()

            @pl.when(j + 1 < nt)
            def _():
                own_load(j + 1).start()

            @pl.when(j == 0)
            def _():
                w_cps[0].wait()

            with _scope("xq_norm"):
                own_norm(j)
            col.ag_start(kp, slot_of(j))

        def s2a(j):
            col.ag_relay(kp, slot_of(j))

        def s2(j):
            col.ag_to_partner(kp, slot_of(j))
            for cp in in_loads(j):
                cp.start()

        def kdot(s, r0, n, n0):
            acc = None
            for k0 in range(0, H, kc):
                part = jnp.dot(
                    pad[s, r0 : r0 + n, k0 : k0 + kc],
                    w_v[k0 : k0 + kc, n0 : n0 + ncol],
                    preferred_element_type=jnp.float32,
                )
                acc = part if acc is None else acc + part
            return acc

        def s3(j):
            s, b = slot_of(j), j % 2

            @pl.when(j == 0)
            def _():
                w_cps[1].wait()

            with _scope("xq_wait"):
                col.ag_wait(kp, s)
                for cp in in_loads(j):
                    cp.wait()
            sm = sm_v[...]
            xs_all = gathered_scales(s)
            hm = tm // m_split
            outs = []
            # one trace region around the row halves (regions are scheduling barriers)
            with _scope("qk_dotepi"):
                for h in range(m_split):
                    r0 = h * hm
                    ws = small_row(sm, "wqkvg_s")[:, :nq]
                    qkvg = jnp.concatenate(
                        [
                            kdot(s, r0, hm, n0)
                            * xs_all[r0 : r0 + hm]
                            * ws[:, n0 : n0 + ncol]
                            for n0 in range(0, nq, ncol)
                        ],
                        axis=1,
                    )
                    outs.append(
                        qkv_epilogue_split(
                            c, qkvg, rope_v[b, r0 : r0 + hm] if rope else None
                        )
                    )
            q, kv, g = (jnp.concatenate([o[i] for o in outs], axis=0) for i in range(3))

            # out buffers are double-buffered: tile j - 2's writes must have drained
            @pl.when(j >= 2)
            def _():
                for cp in out_writes(j - 2):
                    cp.wait()

            qf = q.astype(jnp.float32)
            lane = jax.lax.broadcasted_iota(jnp.int32, (qf.shape[0], 128), 1)
            for k in range(kvh):
                for i in range(gq // 2):
                    v = qf[:, (k * gq // 2 + i) * 128 : (k * gq // 2 + i + 1) * 128]
                    lo = jnp.where(lane < 64, v, 0.0)
                    hi = jnp.where(lane < 64, pltpu.roll(v, 64, 1), 0.0)
                    qs_v[k, pl.ds(2 * i, tm, stride=gq), :] = lo
                    qs_v[k, pl.ds(2 * i + 1, tm, stride=gq), :] = hi
                q_v[b, k] = qs_v[k].astype(jnp.bfloat16)
            kv_v[b] = kv
            g_v[b] = g
            for cp in out_writes(j):
                cp.start()

        _pipeline((s1, s2a, s2, s3), (1, 2, 0, 3), nt)
        for j in range(max(0, nt - 2), nt):
            for cp in out_writes(j):
                cp.wait()

    vmem = pltpu.VMEM
    sem = pltpu.SemaphoreType.DMA
    scratch = [
        vmem((H, nq), jnp.float8_e4m3fn),
        vmem((16, H), jnp.float32),
        vmem((n_slots, tm, H), jnp.float8_e4m3fn),
        # unused (the served kernel's operand list)
        vmem((2, tm, 1), jnp.float32),
        vmem((2, tm, 2 * hd), jnp.float32),
        vmem((2, kvh, tm * gq, 128), jnp.bfloat16),
        vmem((2, tm, 2 * kvd), jnp.bfloat16),
        vmem((2, tm, qd), jnp.bfloat16),
        sem((2,)),
        sem((2,)),
        sem((2, 2)),
        sem((3, 2)),
        vmem((2, seg, H), jnp.float32),
        vmem((n_slots, tp, 8, 128), jnp.float32),
    ]
    scratch += [sem((n_slots,)) for _ in range(2 * len(kinds))]
    scratch += [vmem((kvh, tm * gq, 128), jnp.float32)]
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    # served name (dma-first stages, split epilogue, 2 row halves, strided q, fused norm)
    name = f"muse_sptp_xag_qkvg_t{T}_s{seg}_k{kc}_g0_r{int(rope)}_df_se_w0_ms2{f'_nt{ncol}' if big else ''}_qs_mxun_qrpa_norm"

    def call(lyr, x, *args):
        """(lyr, stream, rope_rows, wqkvg, smalls)."""
        if x.shape != (Ts, H) or len(args) != 3:
            raise ValueError(f"own rows {x.shape} / {len(args) + 2} operands")
        outs = (
            jax.ShapeDtypeStruct((kvh, T * gq, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((T, 2 * kvd), jnp.bfloat16),
            jax.ShapeDtypeStruct((T, qd), jnp.bfloat16),
        )
        return pl.pallas_call(
            kernel,
            out_shape=outs,
            input_output_aliases={},
            in_specs=[smem] + [hbm] * (len(args) + 1),
            out_specs=(hbm,) * len(outs),
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                collective_id=SPTP_XAG_QKVG_COLLECTIVE_ID,
                vmem_limit_bytes=60 * 2**20,
            ),
            name=name,
        )(lyr, x, *args)

    return call
