# SPDX-License-Identifier: Apache-2.0
"""SP + TP own-rows post-attention card as two Pallas kernels.

A: the a2a'd gated attention rows -> row requant -> o proj (replicated wo, streamed by column
block) -> attention residual -> pool input rms + e4m3, router and top-k.
B: pool (replicated wpool, streamed) -> pre-expert rms + e4m3.

All Ts own rows stay in VMEM so every weight byte is read once per layer. Two kernels so the
ids / weights all-gather runs under B. Weights stay stacked [L, ...] and the layer comes in as a
prefetched scalar: a per-layer slice passed to a custom call is materialized (64 MB for wo)."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.muse_megakernel_v2.common.coll import GridColl, ag_kinds
from sglang_tpu.muse_megakernel_v2.common.config import PFConfig
from sglang_tpu.muse_megakernel_v2.common.consts import SMALL, SMALL_ROWS
from sglang_tpu.muse_megakernel_v2.common.trace import _scope

_F32, _BF16, _FP8 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
_FP8_MAX = 448.0
# router dot rows per pass: the N = E dot is bound by MXU weight loads, amortized over the rows
_ROUTER_ROWS = 256


def _router_rows(Ts: int) -> int:
    """Router dot rows per pass: _ROUTER_ROWS, or the largest power-of-two divisor of Ts below."""
    rr = min(_ROUTER_ROWS, Ts)
    while Ts % rr:
        rr //= 2
    return rr


def _row(sm_ref, name: str, lo, n: int):
    i = SMALL[name]
    return sm_ref[i : i + 1, pl.ds(lo, n)]


# fp8 contraction depth per MXU pass (common/dots._fp8_dot)
_KC = 512
# the o gate stage (oproj_a2a_call(ogate=True)): rows gated per send, staging slots in flight
_OG_ROWS = 128
_OG_SLOTS = 4
# input (raw o, gate) row blocks in flight: one block's gate math (~0.8 us) is shorter than a
# DMA's latency
_OG_IN = 4


def _dims(c: PFConfig):
    """(Ts, tp, qd): own rows, ranks, one rank's head width (one K block of wo / wpool)."""
    return c.rows // c.tp, c.tp, c.q_dim


def oproj_call(c: PFConfig, n_router: int, tn: int = 512, rc: int = 64):
    """(lyr [1] i32, g8 [tp, Ts, qd] e4m3 (the token-major gated output a2a'd by row: block src
    is rank src's heads of own rows), gs [tp, Ts, 1] f32 (their row scales), stream [Ts, H] f32,
    smalls [L, 16, H], wo [L, H, H] e4m3, wrouter [L, H, E] bf16) -> (stream [Ts, H] f32,
    ids [k, Ts] i32, tw [k, Ts] f32, f8 [tp, Ts, qd] e4m3 (the pool input by K block),
    fs [Ts, 1] f32)."""
    Ts, tp, qd = _dims(c)
    H, k_top, E = c.hidden, c.top_k, n_router
    nN = H // tn
    rr = min(_ROUTER_ROWS, Ts)
    if H % tn or Ts % rc or Ts % rr or H != tp * qd or qd % _KC or nN < 2:
        raise ValueError(f"o proj tiles {tn} / {rc} do not fit H {H} Ts {Ts}")
    n_rc = Ts // rc

    def kernel(
        lyr, g8_hbm, gs_ref, st_hbm, sm_ref, wo_ref, wr_hbm,
        so_hbm, ids_ref, tw_ref, f8_hbm, fs_ref,
        gq, big, wr, sbuf, obuf, gsc, sso, sem, sin, sout,
    ):  # fmt: skip
        s = pl.program_id(0)
        wr_cp = pltpu.make_async_copy(wr_hbm.at[lyr[0]], wr, sem.at[1])

        @pl.when(s == 0)
        def _():
            g_cp = pltpu.make_async_copy(g8_hbm, gq, sem.at[0])
            g_cp.start()
            wr_cp.start()
            g_cp.wait()
            # src rows were quantized per (row, src); one scale per own row for the o proj
            with _scope("pa_requant"):
                m = jnp.zeros((Ts, 1), _F32)
                for src in range(tp):
                    a = gq[src].astype(_F32) * gs_ref[src]
                    m = jnp.maximum(m, jnp.max(jnp.abs(a), axis=1, keepdims=True))
                sc = jnp.maximum(m, 1e-30) / _FP8_MAX
                gsc[...] = sc
                inv = 1.0 / sc
                for src in range(tp):
                    gq[src] = (gq[src].astype(_F32) * (gs_ref[src] * inv)).astype(_FP8)

        with _scope("pa_oproj"):
            acc = None
            for k0 in range(0, H, _KC):
                src, c0 = divmod(k0, qd)
                part = jnp.dot(
                    gq[src, :, c0 : c0 + _KC],
                    wo_ref[k0 : k0 + _KC, :],
                    preferred_element_type=_F32,
                )
                acc = part if acc is None else acc + part
            lo = pl.multiple_of(s * tn, tn)
            o = acc * gsc[...] * _row(sm_ref, "wo_s", lo, tn)
            big[:, pl.ds(lo, tn)] = o
            # the residual's rms of o, accumulated under the MXU-bound steps
            ss = jnp.sum(o * o, axis=1, keepdims=True)

            @pl.when(s == 0)
            def _():
                sso[...] = ss

            @pl.when(s > 0)
            def _():
                sso[...] += ss

        ep = _Epilogue(c, Ts, rc, sm_ref, st_hbm, so_hbm, big, sbuf, obuf, sin, sout)

        @pl.when(s == nN - 2)
        def _():
            ep.prefetch()

        @pl.when(s == nN - 1)
        def _():
            ep.residual(
                gq, fs_ref, lambda rows: big[rows, :], lambda rows: sso[rows, :]
            )
            ep.route(gq, f8_hbm, sem.at[0], wr, wr_cp, E, ids_ref, tw_ref)

    anyspec = pl.BlockSpec(memory_space=pl.ANY)

    def whole(*shape):
        return pl.BlockSpec(shape, lambda s, lyr: (0,) * len(shape))

    in_specs = [
        anyspec,
        whole(tp, Ts, 1),
        anyspec,
        pl.BlockSpec((None, SMALL_ROWS, H), lambda s, lyr: (lyr[0], 0, 0)),
        pl.BlockSpec((None, H, tn), lambda s, lyr: (lyr[0], 0, s)),
        anyspec,
    ]
    out_specs = (anyspec, whole(k_top, Ts), whole(k_top, Ts), anyspec, whole(Ts, 1))
    out_shape = (
        jax.ShapeDtypeStruct((Ts, H), _F32),
        jax.ShapeDtypeStruct((k_top, Ts), jnp.int32),
        jax.ShapeDtypeStruct((k_top, Ts), _F32),
        jax.ShapeDtypeStruct((tp, Ts, qd), _FP8),
        jax.ShapeDtypeStruct((Ts, 1), _F32),
    )
    vmem = pltpu.VMEM
    scratch = [
        vmem((tp, Ts, qd), _FP8),
        vmem((Ts, H), _F32),
        vmem((H, E), _BF16),
        vmem((2, rc, H), _F32),
        vmem((2, rc, H), _F32),
        vmem((Ts, 1), _F32),
        vmem((Ts, 1), _F32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(nN,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
    )
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",), vmem_limit_bytes=60 * 2**20
    )

    def call(layer: int, g8, gs, stream, smalls, wo, wrouter):
        return pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=out_shape,
            compiler_params=params,
            name=f"muse_sptp_pa_oproj_t{c.rows}_n{tn}_r{rc}",
        )(jnp.full((1,), layer, jnp.int32), g8, gs, stream, smalls, wo, wrouter)

    return call


def oproj_a2a_call(
    c: PFConfig,
    n_router: int,
    collective_id: int,
    tn: int = 512,
    rc: int = 64,
    la: int = 7,
    pool_tn: int = 0,
    ns: int = 2,
    order: tuple = (),
    head: bool = False,
    tmaj: bool = False,
    group: tuple = (),
    ogate: bool = False,
    ogate_tok: bool = False,
):
    """oproj_call with the gated-output a2a inside: (lyr_me [2] i32 (layer, rank), g8 [T, qd]
    e4m3 (this rank's heads of every row, token major), gs [1, T] f32 (their row scales),
    stream, smalls, wo, wrouter) -> oproj_call's outputs.

    Every rank DMAs rows [d * Ts, (d + 1) * Ts) to rank d's VMEM at the start; the o proj
    walks wo by K block (one source rank's heads) from its own block on (nearest
    sources first), so each block's
    matmul runs while later blocks land. Each source block keeps its own row scale (applied to
    its partial product): no requant, one e4m3 rounding of the gated output instead of two.
    la: sends in flight ahead of the receivers' use (7: all at the start).
    pool_tn > 0: pool_call's steps (wpool [L, H, He] after wrouter, column blocks of pool_tn)
    follow in this kernel (the pool input stays in VMEM, wpool's first block loads under the
    epilogue); outputs (stream, ids, tw, xe8 [Ts, He] e4m3, xs [1, Ts] f32).
    ns: stream row chunks in flight + 1; the first ns - 1 load under the last o proj steps.
    order: step r takes source m ^ order[r] (default r: partner core, then chip ^ 1, ^ 2, ^ 3).
    head: g8 in the o gate's head layout [kvh, T, w] (w = qd / kvh, wo's row order within a
    rank) instead of token major; each send gathers rank d's rows of every head group.
    tmaj: g8 [qd, T] (rows in lanes: the o gate fusion's own layout, no relayout before the
    kernel); blocks land as [qd, Ts] and are transposed once per o proj step; the pool input
    goes to wo's free first buffer as [Ts, H].
    group (j, n): own rows [j * G, (j + 1) * G) of n groups (G = Ts / n; VMEM holds 512 rows):
    stream is updated in place (aliased), ids / tw write their column block over the previous
    group's outputs (call(..., prev=(ids, tw))), f8 / fs are the group's rows.
    ogate: the o gate (sptp/ogate.py o_gate_pk_call v12, same ops) as this kernel's input stage:
    g8 / gs are the raw batched-RPA output o [Hkv, T * G, 128] bf16 and gate [T, qd] bf16; each
    destination's rows are gated 128 at a time and sent as they are done (own rows first, then
    the send order), with no HBM round trip of the e4m3 rows. ogate_tok: o from
    SPTP_RPA_OUT_TOK (slot 0 = the token-major [T, Hkv * G * d] rows; only slot 0 is read)."""
    Tf, tp, qd = _dims(c)
    gj, ng = group or (0, 1)
    if Tf % ng or (ng > 1 and (Tf // ng) % 128):
        raise ValueError(
            f"{Tf} own rows do not split into {ng} groups of 128-row multiples"
        )
    Ts = Tf // ng
    row0 = gj * Ts
    if ng > 1 and (pool_tn or not tmaj):
        raise ValueError("row groups need the tmaj layout and the separate pool kernel")
    H, E = c.hidden, n_router
    if (
        H % tn
        or Ts % rc
        or Ts % _router_rows(Ts)
        or H != tp * qd
        or qd % _KC
        or tp & (tp - 1)
    ):
        raise ValueError(f"o proj tiles {tn} / {rc} do not fit H {H} Ts {Ts}")

    if head and tmaj:
        raise ValueError("head and tmaj layouts are exclusive")
    if ogate and (head or tmaj or la < tp - 1 or pool_tn):
        raise ValueError(
            "the o gate stage goes with the token-major layout, LA 7, own pool"
        )
    act = (tp, c.kv_heads, Ts, qd // c.kv_heads) if head else (tp, Ts, qd)
    if head and act[-1] % _KC:
        raise ValueError(f"head group width {act[-1]} is not a multiple of {_KC}")
    f8_shape = act
    if tmaj:
        act, f8_shape = (tp, qd, Ts), (Ts, H)
    order = tuple(order) or tuple(range(tp))
    if sorted(order) != list(range(tp)) or order[0] != 0:
        raise ValueError(
            f"source order {order} is not a permutation of 0..{tp - 1} from 0"
        )

    def peer_xor(r):
        # order[r] for a traced step r
        x = jnp.int32(0)
        for k, v in enumerate(order):
            x = jnp.where(r == k, v, x)
        return x

    fuse = pool_tn > 0
    He = c.expert_hidden
    nP = He // pool_tn if fuse else 0
    if fuse and (He % pool_tn or He > H):
        raise ValueError(f"pool tile {pool_tn} does not fit He {He}")

    def kernel(lm, *refs):
        if fuse:
            (
                g8_hbm, gs_hbm, st_hbm, sm_ref, wo_hbm, wr_hbm, wp_ref,
                so_hbm, ids_ref, tw_ref, xe_ref, xs_ref,
                gq, gsr, big, wr, sbuf, obuf, sso, sem, rg, rs, sg, ss_, sin, sout,
                wbuf, wsem, fs_ref, ssq, amx, xsc, *og,
            ) = refs  # fmt: skip
            f8_hbm = None
        else:
            if ng > 1 and gj:
                # the previous group's ids / tw: aliased to this call's outputs, never read
                refs = refs[:6] + refs[8:]
            if ogate:
                # the stage's HBM staging output, after fs
                gst, refs = refs[11], refs[:11] + refs[12:]
            (
                g8_hbm, gs_hbm, st_hbm, sm_ref, wo_hbm, wr_hbm,
                so_hbm, ids_ref, tw_ref, f8_hbm, fs_ref,
                gq, gsr, big, wr, sbuf, obuf, sso, sem, rg, rs, sg, ss_, sin, sout,
                wbuf, wsem, *og,
            ) = refs  # fmt: skip
        # the pool input's buffer once the o proj is done: gq, or with tmaj ([qd, Ts] blocks)
        # wo's first buffer as [Ts, H]
        f8b = wbuf.at[0, pl.ds(0, Ts)] if tmaj else gq
        r = pl.program_id(0)
        me = lm[1]
        # step r takes source m ^ r: own block, the partner core, then the other chips' cores
        # nearest first (2 x 2 chips, 2 cores each: chip ^ 3 is the diagonal, two hops); rank m
        # sends to m ^ 1, m ^ 2, ... in the same order
        src = jnp.bitwise_xor(me, peer_xor(r))
        wr_cp = pltpu.make_async_copy(wr_hbm.at[lm[0]], wr, sem.at[1])

        def g8_rows(rows):
            # token-major [T, qd] or the head layout [kvh, T, w]: rank d's rows of every group
            return g8_hbm.at[:, rows] if head or tmaj else g8_hbm.at[rows]

        def src_row(d):
            # rank d's rows of this group in the [.., T] gate output
            return d * Tf + row0 if row0 else d * Tf

        def sends(d):
            rows = pl.ds(pl.multiple_of(src_row(d), 128 if ng > 1 else Ts), Ts)
            return (
                pltpu.make_async_remote_copy(
                    g8_rows(rows), gq.at[me], sg.at[d], rg.at[me],
                    device_id=(d,), device_id_type=pl.DeviceIdType.MESH,
                ),
                pltpu.make_async_remote_copy(
                    gs_hbm.at[:, rows], gsr.at[me], ss_.at[d], rs.at[me],
                    device_id=(d,), device_id_type=pl.DeviceIdType.MESH,
                ),
            )  # fmt: skip

        def locals_(d):
            rows = pl.ds(pl.multiple_of(src_row(d), 128 if ng > 1 else Ts), Ts)
            return (
                pltpu.make_async_copy(g8_rows(rows), gq.at[d], rg.at[d]),
                pltpu.make_async_copy(gs_hbm.at[:, rows], gsr.at[d], rs.at[d]),
            )

        def wo_cp(step, slot):
            # wo's K block of step's source, by hand: the first one loads under the barrier
            k0 = pl.multiple_of(jnp.bitwise_xor(me, peer_xor(step)) * qd, qd)
            return pltpu.make_async_copy(
                wo_hbm.at[lm[0], pl.ds(k0, qd)], wbuf.at[slot], wsem.at[slot]
            )

        def barrier():
            # every peer is in this kernel (its gq free) before anyone writes into it
            with _scope("pa_barrier"):
                bar = pltpu.get_barrier_semaphore()
                for p in range(tp):
                    pl.semaphore_signal(
                        bar, device_id=(p,), device_id_type=pl.DeviceIdType.MESH
                    )
                pl.semaphore_wait(bar, tp)

        if ogate:

            @pl.when(r == 0)
            def _():
                wo_cp(0, 0).start()
                wr_cp.start()
                with _scope("pa_ogate"):
                    _ogate_stage(
                        c, me, Ts, tp, qd, order, peer_xor, src_row, barrier, g8_hbm,
                        gs_hbm, gq, gsr, rg, rs, ss_, sg, gst, *og, tok=ogate_tok,
                    )  # fmt: skip
                wo_cp(1, 1).start()

        if not ogate:

            @pl.when(r == 0)
            def _():
                wo_cp(0, 0).start()
                for cp in locals_(me):
                    cp.start()
                # every peer is in this kernel (its gq free) before anyone writes into it
                with _scope("pa_barrier"):
                    bar = pltpu.get_barrier_semaphore()
                    for p in range(tp):
                        pl.semaphore_signal(
                            bar, device_id=(p,), device_id_type=pl.DeviceIdType.MESH
                        )
                    pl.semaphore_wait(bar, tp)
                for k in range(1, min(la, tp - 1) + 1):
                    for cp in sends(jnp.bitwise_xor(me, order[k])):
                        cp.start()
                wo_cp(1, 1).start()
                wr_cp.start()

        @pl.when(jnp.logical_and(r >= 1, r + 1 < tp))
        def _():
            wo_cp(r + 1, (r + 1) % 2).start()

        if la < tp - 1:
            # one more send per step, la ahead of its use: a block lands every step instead of
            # every block late on links all the sends share
            @pl.when(jnp.logical_and(r >= 1, r + la <= tp - 1))
            def _():
                for cp in sends(jnp.bitwise_xor(me, peer_xor(r + la))):
                    cp.start()

        @pl.when(r < tp)
        def _():
            with _scope("pa_a2a_wait"):
                if ogate:
                    # own rows were written in place by the o gate stage

                    @pl.when(r > 0)
                    def _():
                        # byte-count templates: src's e4m3 rows and row scales landed
                        pltpu.make_async_copy(gq.at[src], gq.at[src], rg.at[src]).wait()
                        pltpu.make_async_copy(
                            gsr.at[src], gsr.at[src], rs.at[src]
                        ).wait()

                else:
                    for cp in locals_(src):
                        cp.wait()
                wo_cp(r, r % 2).wait()
            wo_ref = wbuf.at[r % 2]
            with _scope("pa_oproj"):
                # src's row scales as a column
                g_col = jnp.transpose(jnp.broadcast_to(gsr[src], (8, Ts)))[:, 0:1]

                # tmaj: the landed [qd, Ts] block transposed once per step (a transposed-lhs
                # dot per N tile re-transposed it every time: 47 vs 42 us)
                x_t = jnp.transpose(gq[src]) if tmaj else None

                def block(n0, first=False):
                    acc = None
                    for k0 in range(0, qd, _KC):
                        w_k = wo_ref[k0 : k0 + _KC, n0 : n0 + tn]
                        if tmaj:
                            part = jnp.dot(
                                x_t[:, k0 : k0 + _KC], w_k, preferred_element_type=_F32
                            )
                        else:
                            part = jnp.dot(
                                _kblk(gq, k0, src), w_k, preferred_element_type=_F32
                            )
                        acc = part if acc is None else acc + part
                    acc = acc * g_col
                    return acc if first else big[:, n0 : n0 + tn] + acc

                @pl.when(r == 0)
                def _():
                    for n0 in range(0, H, tn):
                        big[:, n0 : n0 + tn] = block(n0, first=True)

                @pl.when(jnp.logical_and(r > 0, r < tp - 1))
                def _():
                    for n0 in range(0, H, tn):
                        big[:, n0 : n0 + tn] = block(n0)

                # the last block: wo's column scales and the residual's row sums of squares under
                # its matmuls
                @pl.when(r == tp - 1)
                def _():
                    ss = jnp.zeros((Ts, 1), _F32)
                    for n0 in range(0, H, tn):
                        o = block(n0) * _row(sm_ref, "wo_s", n0, tn)
                        big[:, n0 : n0 + tn] = o
                        ss = ss + jnp.sum(o * o, axis=1, keepdims=True)
                    sso[...] = ss

        ep = _Epilogue(
            c, Ts, rc, sm_ref, st_hbm, so_hbm, big, sbuf, obuf, sin, sout, row0
        )

        @pl.when(r == tp - 2)
        def _():
            ep.prefetch()

        @pl.when(r == tp - 1)
        def _():
            ep.residual(
                f8b, fs_ref, lambda rows: big[rows, :], lambda rows: sso[rows, :]
            )
            ep.route(f8b, f8_hbm, sem.at[0], wr, wr_cp, E, ids_ref, tw_ref)
            for k in range(1, tp):
                d = jnp.bitwise_xor(me, order[k])
                if ogate:
                    # the stage's sends to d: its rows out of gst (one byte count) and scales
                    pltpu.make_async_remote_copy(
                        gst.at[pl.ds(0, Ts)], gq.at[me], sg.at[d], rg.at[me],
                        device_id=(d,), device_id_type=pl.DeviceIdType.MESH,
                    ).wait_send()  # fmt: skip
                    pltpu.make_async_remote_copy(
                        og[5].at[k], gsr.at[me], ss_.at[d], rs.at[me],
                        device_id=(d,), device_id_type=pl.DeviceIdType.MESH,
                    ).wait_send()  # fmt: skip
                    continue
                for cp in sends(d):
                    cp.wait_send()

        if fuse:
            # the pool input stays in gq; pooled over big's dead router input
            @pl.when(r >= tp)
            def _():
                _pool_step(
                    c, r - tp, nP, pool_tn, rc, f8b, fs_ref, sm_ref, wp_ref, big, ssq,
                    amx, xsc, xe_ref, xs_ref,
                )  # fmt: skip

    anyspec = pl.BlockSpec(memory_space=pl.ANY)

    def whole(*shape):
        return pl.BlockSpec(shape, lambda r, lm: (0,) * len(shape))

    in_specs = [
        anyspec,
        anyspec,
        anyspec,
        pl.BlockSpec((None, SMALL_ROWS, H), lambda r, lm: (lm[0], 0, 0)),
        anyspec,
        anyspec,
    ]
    k_top = c.top_k
    if ng > 1:
        # this group's column block of the full [k, Tf] ids / tw
        col = pl.BlockSpec((k_top, Ts), lambda r, lm: (0, gj))
        out_specs = [anyspec, col, col]
    else:
        out_specs = [anyspec, whole(k_top, Ts), whole(k_top, Ts)]
    out_shape = [
        jax.ShapeDtypeStruct((Tf, H), _F32),
        jax.ShapeDtypeStruct((k_top, Tf), jnp.int32),
        jax.ShapeDtypeStruct((k_top, Tf), _F32),
    ]
    if fuse:
        in_specs.append(
            pl.BlockSpec(
                (None, H, pool_tn), lambda r, lm: (lm[0], 0, jnp.maximum(r - tp, 0))
            )
        )
        out_specs += [whole(Ts, He), whole(1, Ts)]
        out_shape += [
            jax.ShapeDtypeStruct((Ts, He), _FP8),
            jax.ShapeDtypeStruct((1, Ts), _F32),
        ]
    else:
        out_specs += [anyspec, whole(Ts, 1)]
        out_shape += [
            jax.ShapeDtypeStruct(f8_shape, _FP8),
            jax.ShapeDtypeStruct((Ts, 1), _F32),
        ]
    if ogate:
        # HBM staging of the gated rows the stage sends to peers
        out_specs.append(anyspec)
        out_shape.append(jax.ShapeDtypeStruct((c.rows, qd), _FP8))
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    scratch = [
        vmem(act, _FP8),
        vmem((tp, 1, Ts), _F32),
        vmem((Ts, H), _F32),
        vmem((H, E), _BF16),
        vmem((ns, rc, H), _F32),
        vmem((2, rc, H), _F32),
        vmem((Ts, 1), _F32),
        dma((2,)),
        dma((tp,)),
        dma((tp,)),
        dma((tp,)),
        dma((tp,)),
        dma((ns,)),
        dma((2,)),
    ]
    scratch += [vmem((2, qd, H), _FP8), dma((2,))]
    if fuse:
        scratch += [vmem((Ts, 1), _F32) for _ in range(4)]
    if ogate:
        gqh = c.q_heads // c.kv_heads
        scratch += [
            vmem((_OG_IN, 1 if ogate_tok else c.kv_heads, _OG_ROWS * gqh, 128), _BF16),
            vmem((_OG_IN, _OG_ROWS, qd), _BF16),
            dma((2 * _OG_IN,)),
            vmem((_OG_SLOTS, _OG_ROWS, qd), _FP8),
            dma((_OG_SLOTS,)),
            vmem((tp, 1, Ts), _F32),
            vmem((_OG_ROWS, 1), _F32),
        ]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(tp + nP,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=scratch,
    )
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=62 * 2**20,
        collective_id=collective_id,
    )

    if ng > 1:
        # stream in place; the previous group's ids / tw under this group's column block
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(tp + nP,),
            in_specs=in_specs + ([anyspec, anyspec] if gj else []),
            out_specs=tuple(out_specs),
            scratch_shapes=scratch,
        )
        aliases = {3: 0}
        if gj:
            aliases.update({7: 1, 8: 2})
    else:
        aliases = {}

    def call(layer: int, me, g8, gs, stream, smalls, wo, wrouter, *wpool, prev=()):
        lm = jnp.stack([jnp.asarray(layer, jnp.int32), me.astype(jnp.int32)])
        tag = f"_g{gj}of{ng}" if ng > 1 else ""
        outs = pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=tuple(out_shape),
            compiler_params=params,
            input_output_aliases=aliases,
            name=f"muse_sptp_pa_oproj_a2a{'_og' if ogate else ''}{'t' if ogate_tok else ''}_t{c.rows}_n{tn}_r{rc}_la{la}_p{pool_tn}_s{ns}_o{''.join(map(str, order))}{'_h' if head else ''}{'_t' if tmaj else ''}{tag}",
        )(lm, g8, gs, stream, smalls, wo, wrouter, *wpool, *prev)
        return outs[:5] if ogate else outs

    return call


def _kblk(ref, k0, src=None):
    """K columns [k0, k0 + _KC) of an activation buffer by K block: [tp, Ts, qd] or the head
    layout [tp, kvh, Ts, w] (block src, head group k); src: a traced block, k0 within it."""
    if ref.ndim == 2:
        return ref[:, k0 : k0 + _KC]
    if ref.ndim == 3:
        b, c0 = divmod(k0, ref.shape[2])
        return ref[b if src is None else src, :, c0 : c0 + _KC]
    kvh, w = ref.shape[1], ref.shape[3]
    b, rem = divmod(k0, kvh * w)
    k, c0 = divmod(rem, w)
    return ref[b if src is None else src, k, :, c0 : c0 + _KC]


def _kstore(ref, rows, x):
    """x [rc, H] into an activation buffer's rows, by K block (_kblk's layouts)."""
    if ref.ndim == 2:
        ref[rows, :] = x
        return
    if ref.ndim == 3:
        qd = ref.shape[2]
        for b in range(ref.shape[0]):
            ref[b, rows, :] = x[:, b * qd : (b + 1) * qd]
        return
    kvh, w = ref.shape[1], ref.shape[3]
    for b in range(ref.shape[0]):
        for k in range(kvh):
            c0 = (b * kvh + k) * w
            ref[b, k, rows, :] = x[:, c0 : c0 + w]


class _Epilogue:
    """Kernel A's tail on the o proj rows in big: attention residual (stream in / out by row
    chunk), pool input rms + e4m3 into gq, router input over big, router and top-k."""

    def __init__(
        self, c, Ts, rc, sm_ref, st_hbm, so_hbm, big, sbuf, obuf, sin, sout, row0=0
    ):
        self.c, self.Ts, self.rc, self.n_rc, self.row0 = c, Ts, rc, Ts // rc, row0
        self.sm, self.st, self.so, self.big = sm_ref, st_hbm, so_hbm, big
        self.sbuf, self.obuf, self.sin, self.sout = sbuf, obuf, sin, sout

    def _rows(self, i):
        r0 = i * self.rc
        return pl.ds(r0 + self.row0 if self.row0 else r0, self.rc)

    def cp_in(self, i, slot):
        rows = self._rows(i)
        return pltpu.make_async_copy(
            self.st.at[rows], self.sbuf.at[slot], self.sin.at[slot]
        )

    def cp_out(self, i, slot):
        rows = self._rows(i)
        return pltpu.make_async_copy(
            self.obuf.at[slot], self.so.at[rows], self.sout.at[slot]
        )

    def prefetch(self):
        """The first sbuf slots - 1 stream chunks (the loop keeps that many in flight)."""
        for i in range(min(self.sbuf.shape[0] - 1, self.n_rc)):
            self.cp_in(i, i).start()

    def residual(self, gq, fs_ref, o_rows, sso_rows):
        """o_rows(rows) -> o [rc, H] f32; sso_rows(rows) -> its row sums of squares [rc, 1]."""
        c, rc, n_rc, sm, big = self.c, self.rc, self.n_rc, self.sm, self.big
        H = c.hidden
        alpha = _row(sm, "attn_alpha", 0, H)
        beta = _row(sm, "attn_beta", 0, H)
        wf = _row(sm, "pre_ffn_w", 0, H)

        ns = self.sbuf.shape[0]

        def body(i, carry):
            slot = i % 2
            rows = pl.ds(pl.multiple_of(i * rc, rc), rc)

            @pl.when(i + ns - 1 < n_rc)
            def _():
                self.cp_in(i + ns - 1, (i + ns - 1) % ns).start()

            self.cp_in(i, i % ns).wait()

            @pl.when(i >= 2)
            def _():
                self.cp_out(i - 2, slot).wait()

            o = o_rows(rows)
            ro = jax.lax.rsqrt(sso_rows(rows) * (1.0 / H) + c.post_eps)
            new = alpha * self.sbuf[i % ns] + beta * (o * ro).astype(_BF16).astype(_F32)
            self.obuf[slot] = new
            self.cp_out(i, slot).start()
            r = jax.lax.rsqrt(jnp.mean(new * new, axis=1, keepdims=True) + c.rms_eps)
            # the router input (rms * pre_ffn_w) over o's dead rows
            big[rows, :] = new * r * wf
            # pool input: rms + e4m3 with the amax from the same pass (program._rms_fp8_rows)
            mf = jnp.max(jnp.abs(new * wf), axis=1, keepdims=True)
            fs = jnp.maximum(mf * r, 1e-30) / _FP8_MAX
            fs_ref[rows, :] = fs
            f8 = (new * (r / fs) * wf).astype(_FP8)
            # gq is free after the o proj: the pool input by K block
            _kstore(gq, rows, f8)
            return carry

        with _scope("pa_residual"):
            jax.lax.fori_loop(0, n_rc, body, 0)

    def route(self, gq, f8_hbm, f8_sem, wr, wr_cp, E, ids_ref, tw_ref):
        c, Ts, big = self.c, self.Ts, self.big
        f8_cp = None if f8_hbm is None else pltpu.make_async_copy(gq, f8_hbm, f8_sem)
        if f8_cp is not None:
            f8_cp.start()
        wr_cp.wait()
        bias = _row(self.sm, "expert_bias", 0, E)
        rr = _router_rows(Ts)
        with _scope("pa_router"):
            for r0 in range(0, Ts, rr):
                x = big[r0 : r0 + rr, :].astype(_BF16)
                sc = jax.nn.sigmoid(
                    jnp.dot(x, wr[...], preferred_element_type=_F32) * c.router_mult
                )
                ids, tw = _top_k(sc, bias, c.top_k, c.router_eps, c.route_scale)
                ids_ref[:, r0 : r0 + rr] = ids
                tw_ref[:, r0 : r0 + rr] = tw
        if f8_cp is not None:
            f8_cp.wait()
        for i in range(max(self.n_rc - 2, 0), self.n_rc):
            self.cp_out(i, i % 2).wait()


def _top_k(sc, bias, k: int, eps: float, scale: float):
    """spep's route on sigmoid scores sc [rows, E]: k rounds of the biased row max (ties to the
    lower id) -> (ids i32, normalized weights f32) [k, rows]. Rows go to lanes (one transpose):
    the rounds reduce over sublanes and the outputs are lane dense ([rows, k] outputs pad k to
    128 lanes, and their all-gathers move the padding)."""
    rows, E = sc.shape
    st = jnp.transpose(sc)
    b = jnp.transpose(sc + bias)
    idx = jax.lax.broadcasted_iota(jnp.int32, (E, rows), 0).astype(_F32)
    sub = jax.lax.broadcasted_iota(jnp.int32, (k, rows), 0)
    ids = jnp.zeros((k, rows), _F32)
    wts = jnp.zeros((k, rows), _F32)
    for t in range(k):
        m = jnp.max(b, axis=0, keepdims=True)
        sel = jnp.min(jnp.where(b == m, idx, float(E)), axis=0, keepdims=True)
        pick = idx == sel
        wsel = jnp.sum(jnp.where(pick, st, 0.0), axis=0, keepdims=True)
        ids = jnp.where(sub == t, sel, ids)
        wts = jnp.where(sub == t, wsel, wts)
        b = jnp.where(pick, -jnp.inf, b)
    tw = wts / (jnp.sum(wts, axis=0, keepdims=True) + eps) * scale
    return ids.astype(jnp.int32), tw


def pool_call(
    c: PFConfig,
    tpn: int = 512,
    rc: int = 64,
    head: bool = False,
    flat: bool = False,
    group: tuple = (),
    own_out: bool = False,
    xe3d: bool = False,
):
    """(lyr [1] i32, f8 [tp, Ts, qd] e4m3, fs [Ts, 1] f32, smalls [L, 16, H],
    wpool [L, H, He] e4m3) -> (xe8 [Ts, He] e4m3, xs [1, Ts] f32): pool, pre-expert rms + e4m3.
    group (j, n): f8 / fs are row group j of n; xe8 / xs [.., Tf] get its block over the
    previous group's outputs (call(..., prev=(xe8, xs))). own_out: the group's rows alone, so
    their AG starts before the next group's kernels. xe3d: xe8 in the MoE's row-tiled
    [.., He / 128, 128] layout (a row is one e4m3 tile), so no relayout follows its AG."""
    Tf, tp, qd = _dims(c)
    gj, ng = group or (0, 1)
    Ts = Tf // ng
    alias = bool(gj) and not own_out
    H, He = c.hidden, c.expert_hidden
    nP = He // tpn
    if He % tpn or Ts % rc:
        raise ValueError(f"pool tiles {tpn} / {rc} do not fit He {He} Ts {Ts}")
    n_rc = Ts // rc

    def kernel(lyr, f8_ref, fs_ref, sm_ref, wp_ref, *refs):
        xe_ref, xs_ref, pooled, ssq, amx, xsc = refs[-6:]
        _pool_step(
            c, pl.program_id(0), nP, tpn, rc, f8_ref, fs_ref, sm_ref, wp_ref, pooled,
            ssq, amx, xsc, xe_ref, xs_ref,
        )  # fmt: skip

    def whole(*shape):
        return pl.BlockSpec(shape, lambda p, lyr: (0,) * len(shape))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(nP,),
        in_specs=[
            whole(
                *(
                    (Ts, H)
                    if flat
                    else (tp, c.kv_heads, Ts, qd // c.kv_heads)
                    if head
                    else (tp, Ts, qd)
                )
            ),
            whole(Ts, 1),
            pl.BlockSpec((None, SMALL_ROWS, H), lambda p, lyr: (lyr[0], 0, 0)),
            pl.BlockSpec((None, H, tpn), lambda p, lyr: (lyr[0], 0, p)),
        ]
        + [pl.BlockSpec(memory_space=pl.ANY)] * (2 if alias else 0),
        out_specs=(
            (
                pl.BlockSpec((Ts, He // 128, 128), lambda p, lyr: (gj, 0, 0))
                if xe3d
                else pl.BlockSpec((Ts, He), lambda p, lyr: (gj, 0)),
                pl.BlockSpec((1, Ts), lambda p, lyr: (0, gj)),
            )
            if ng > 1 and not own_out
            else (whole(Ts, He // 128, 128) if xe3d else whole(Ts, He), whole(1, Ts))
        ),
        scratch_shapes=[
            pltpu.VMEM((Ts, He), _F32),
            pltpu.VMEM((Ts, 1), _F32),
            pltpu.VMEM((Ts, 1), _F32),
            pltpu.VMEM((Ts, 1), _F32),
        ],
    )
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",), vmem_limit_bytes=60 * 2**20
    )

    To = Ts if own_out else Tf

    def call(layer: int, f8, fs, smalls, wpool, prev=()):
        if own_out and prev:
            raise ValueError("own_out pool groups take no previous outputs")
        tag = f"_g{gj}of{ng}" if ng > 1 else ""
        return pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=(
                jax.ShapeDtypeStruct((To, He // 128, 128) if xe3d else (To, He), _FP8),
                jax.ShapeDtypeStruct((1, To), _F32),
            ),
            compiler_params=params,
            input_output_aliases={5: 0, 6: 1} if alias else {},
            name=f"muse_sptp_pa_pool_t{c.rows}_p{tpn}{'_h' if head else ''}{'_f' if flat else ''}{tag}",
        )(jnp.full((1,), layer, jnp.int32), f8, fs, smalls, wpool, *prev)

    return call


def _pool_step(c, p, nP, tpn, rc, f8_ref, fs_ref, sm_ref, wp_ref, pooled, ssq, amx, xsc, xe_ref, xs_ref):  # fmt: skip
    """Pool column block p of nP (f8 [tp, Ts, qd] by K block) into pooled[:, p * tpn ...], the
    pre-expert rms sums and amax; the last block quantizes the rows into xe_ref / xs_ref."""
    Ts, H, He = pooled.shape[0], c.hidden, c.expert_hidden
    n_rc = Ts // rc
    with _scope("pa_pool"):
        acc = None
        for k0 in range(0, H, _KC):
            part = jnp.dot(
                _kblk(f8_ref, k0),
                wp_ref[k0 : k0 + _KC, :],
                preferred_element_type=_F32,
            )
            acc = part if acc is None else acc + part
        lo = pl.multiple_of(p * tpn, tpn)
        pb = acc * fs_ref[...] * _row(sm_ref, "wpool_s", lo, tpn)
        pooled[:, pl.ds(lo, tpn)] = pb
        ss = jnp.sum(pb * pb, axis=1, keepdims=True)
        pe = _row(sm_ref, "pre_expert_w", lo, tpn)
        mx = jnp.max(jnp.abs(pb * pe), axis=1, keepdims=True)

        @pl.when(p == 0)
        def _():
            ssq[...] = ss
            amx[...] = mx

        @pl.when(p > 0)
        def _():
            ssq[...] += ss
            amx[...] = jnp.maximum(amx[...], mx)

    @pl.when(p == nP - 1)
    def _():
        with _scope("pa_xe_quant"):
            r = jax.lax.rsqrt(ssq[...] * (1.0 / He) + c.rms_eps)
            xs = jnp.maximum(amx[...] * r, 1e-30) / _FP8_MAX
            xsc[...] = xs
            # lane dense [1, Ts] (a [Ts, 1] output pads every row to 128 lanes)
            xs_ref[...] = jnp.transpose(jnp.broadcast_to(xs, (Ts, 128)))[0:1]
            pe = _row(sm_ref, "pre_expert_w", 0, He)

            def body(i, carry):
                rows = pl.ds(pl.multiple_of(i * rc, rc), rc)
                f = jax.lax.rsqrt(ssq[rows, :] * (1.0 / He) + c.rms_eps)
                f = f / xsc[rows, :]
                x = pooled[rows, :He] * f * pe
                if xe_ref.ndim == 3:
                    # the MoE's tiled lhs layout [Ts, He / 128, 128]: each row one (32, 128)
                    # e4m3 tile, 32 rows at a time by a major / sublane swap
                    nb = He // 128
                    for s0 in range(0, rc, 32):
                        w = jnp.stack(
                            [
                                x[s0 : s0 + 32, j * 128 : (j + 1) * 128]
                                for j in range(nb)
                            ]
                        )
                        r32 = pl.ds(pl.multiple_of(i * rc + s0, 32), 32)
                        xe_ref[r32] = pltpu.einshape("jrl->rjl", w).astype(_FP8)
                else:
                    xe_ref[rows, :] = x.astype(_FP8)
                return carry

            jax.lax.fori_loop(0, n_rc, body, 0)


def pool_ag_call(
    c: PFConfig,
    collective_id: int,
    tpn: int = 512,
    rc: int = 64,
    flat: bool = False,
    group: tuple = (),
    n_send: int = 1,
):
    """pool_call with the expert input's all-gather inside: (lyr_me [2] i32 (layer, rank), f8,
    fs, smalls, wpool) -> (xe_all [T, He / 128, 128] e4m3 (the fused-RS MoE's tiled lhs layout:
    a row is one (32, 128) tile, so a row DMA gathers it), xs_all [1, T] f32, recv sem, send
    sem).

    The last step writes this rank's xe rows / scales into its own slot of xe_all / xs_all
    (rank-major rows) and starts their remote DMAs into every peer's same slot; it does not wait
    for them: xe_wait_call does, so XLA can run the MoE routing glue meanwhile (the XLA AG of
    the [Ts, He] rows sat between the pool and the MoE, ~107 us / layer). group (j, n): row
    group j's rows; the previous group's xe_all / xs_all alias in (prev=...), each group gets
    its own semaphores."""
    Tf, tp, qd = _dims(c)
    gj, ng = group or (0, 1)
    Ts = Tf // ng
    row0 = gj * Ts
    H, He = c.hidden, c.expert_hidden
    nP = He // tpn
    if He % tpn or Ts % rc or Ts % 128 or rc % 32 or He % 128:
        raise ValueError(f"pool AG tiles {tpn} / {rc} do not fit He {He} Ts {Ts}")

    def kernel(lm, f8_ref, fs_ref, sm_ref, wp_ref, *refs):
        if gj:
            refs = refs[2:]  # aliased previous outputs, written by DMA only
        xa_hbm, sa_hbm, rsem, ssem = refs[:4]
        xe_v, xs_v, pooled, ssq, amx, xsc, lsem = refs[4:]
        p = pl.program_id(0)
        me = lm[1]

        @pl.when(p == 0)
        def _():
            # every peer is in this kernel (its xe_all allocated) before anyone writes into it
            with _scope("pa_xe_barrier"):
                bar = pltpu.get_barrier_semaphore()
                for d in range(tp):
                    pl.semaphore_signal(
                        bar, device_id=(d,), device_id_type=pl.DeviceIdType.MESH
                    )
                pl.semaphore_wait(bar, tp)

        _pool_step(
            c, p, nP, tpn, rc, f8_ref, fs_ref, sm_ref, wp_ref, pooled, ssq, amx, xsc,
            xe_v, xs_v,
        )  # fmt: skip

        @pl.when(p == nP - 1)
        def _():
            r0 = pl.multiple_of(me * Tf + row0 if row0 else me * Tf, 128)
            own_x = xa_hbm.at[pl.ds(r0, Ts)]
            own_s = sa_hbm.at[:, pl.ds(r0, Ts)]
            cps = (
                pltpu.make_async_copy(xe_v, own_x, lsem.at[0]),
                pltpu.make_async_copy(xs_v, own_s, lsem.at[1]),
            )
            for cp in cps:
                cp.start()
            for cp in cps:
                cp.wait()
            with _scope("pa_xe_send"):
                sub = Ts // n_send
                for q in range(n_send):
                    rq = pl.ds(pl.multiple_of(r0 + q * sub, 32), sub)
                    for k in range(1, tp):
                        d = jnp.bitwise_xor(me, k)
                        src = xa_hbm.at[rq]
                        pltpu.make_async_remote_copy(
                            src, src, ssem, rsem,
                            device_id=(d,), device_id_type=pl.DeviceIdType.MESH,
                        ).start()  # fmt: skip
                for k in range(1, tp):
                    d = jnp.bitwise_xor(me, k)
                    pltpu.make_async_remote_copy(
                        own_s, own_s, ssem, rsem,
                        device_id=(d,), device_id_type=pl.DeviceIdType.MESH,
                    ).start()  # fmt: skip

    def whole(*shape):
        return pl.BlockSpec(shape, lambda p, lm: (0,) * len(shape))

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    semspec = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(nP,),
        in_specs=[
            whole(*((Ts, H) if flat else (tp, Ts, qd))),
            whole(Ts, 1),
            pl.BlockSpec((None, SMALL_ROWS, H), lambda p, lm: (lm[0], 0, 0)),
            pl.BlockSpec((None, H, tpn), lambda p, lm: (lm[0], 0, p)),
        ]
        + ([anyspec, anyspec] if gj else []),
        out_specs=(anyspec, anyspec, semspec, semspec),
        scratch_shapes=[
            pltpu.VMEM((Ts, He // 128, 128), _FP8),
            pltpu.VMEM((1, Ts), _F32),
            pltpu.VMEM((Ts, He), _F32),
            pltpu.VMEM((Ts, 1), _F32),
            pltpu.VMEM((Ts, 1), _F32),
            pltpu.VMEM((Ts, 1), _F32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=60 * 2**20,
        collective_id=collective_id,
    )

    def call(layer: int, me, f8, fs, smalls, wpool, prev=()):
        lm = jnp.stack([jnp.asarray(layer, jnp.int32), me.astype(jnp.int32)])
        tag = f"_g{gj}of{ng}" if ng > 1 else ""
        return pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=(
                jax.ShapeDtypeStruct((c.rows, He // 128, 128), _FP8),
                jax.ShapeDtypeStruct((1, c.rows), _F32),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA(()),
            ),
            compiler_params=params,
            input_output_aliases={5: 0, 6: 1} if gj else {},
            name=f"muse_sptp_pa_pool_ag_t{c.rows}_p{tpn}{'_f' if flat else ''}{tag}_s{n_send}",
        )(lm, f8, fs, smalls, wpool, *prev)

    return call


def xe_wait_call(c: PFConfig, ng: int = 1):
    """(xe_all [T, He / 128, 128], xs_all, *(recv sem, send sem) per row group) -> (xe_all, xs_all) once every
    peer's rows landed and this rank's sends left (DMA semaphores count bytes: one wait per
    sem for the tp - 1 peers' rows of the group)."""
    T, tp = c.rows, c.tp
    G = T // tp // ng
    He = c.expert_hidden

    def kernel(xa_hbm, sa_hbm, *refs):
        sems = refs[: 2 * ng]
        n = (tp - 1) * G
        for sem in sems:
            pltpu.make_async_copy(
                xa_hbm.at[pl.ds(0, n)], xa_hbm.at[pl.ds(0, n)], sem
            ).wait()
            pltpu.make_async_copy(
                sa_hbm.at[:, pl.ds(0, n)], sa_hbm.at[:, pl.ds(0, n)], sem
            ).wait()

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    semspec = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)

    def call(xa, sa, *sems):
        with _scope("sp_xe_wait"):
            return pl.pallas_call(
                kernel,
                in_specs=[anyspec, anyspec] + [semspec] * (2 * ng),
                out_specs=(anyspec, anyspec),
                out_shape=(
                    jax.ShapeDtypeStruct((T, He // 128, 128), _FP8),
                    jax.ShapeDtypeStruct((1, T), _F32),
                ),
                input_output_aliases={0: 0, 1: 1},
                name=f"muse_sptp_pa_xe_wait_t{T}",
            )(xa, sa, *sems)

    return call


def _ogate_rows(c, o_ref, g_ref, x_ref, s_ref, tok: bool = False):
    """sptp/ogate.py o_gate_pk_call v12 on one block of rows (the same ops per 32-row chunk, so
    the same bits): o_ref [Hkv, n * G, 128] bf16 raw RPA rows, g_ref [n, qd] bf16 ->
    x_ref [n, qd] e4m3, s_ref [n, 1] f32 row scales. tok: o_ref [1, n * G, 128] is RPA_OUT_TOK's
    slot 0, token row t's 128-lane chunks j at rows t * G + j: chunk j is exactly v12's x2 for
    (kv head, pair) = divmod(j, G / 2), read as the low / high bf16 of a stride-G/2 u32 row."""
    hd = c.head_dim
    hkv, gq = c.kv_heads, c.q_heads // c.kv_heads
    npair = gq // 2
    n = g_ref.shape[0]
    R = 32
    ou = o_ref.bitcast(jnp.uint32)
    lane = jax.lax.broadcasted_iota(jnp.int32, (R, 128), 1)
    lo_half = lane < hd
    blk = (
        jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0) // hd
        == jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1) // hd
    ).astype(jnp.bfloat16)
    for ci in range(n // R):
        r0 = ci * R
        m = jnp.zeros((R, 128), jnp.float32)
        acts = []
        for k in range(hkv):
            for p in range(npair):
                if tok:
                    j = k * npair + p
                    w = ou[0, pl.ds(r0 * npair + j // 2, R, stride=npair), :]
                    if j % 2:
                        x2 = pltpu.bitcast(w & jnp.uint32(0xFFFF0000), jnp.float32)
                    else:
                        x2 = pltpu.bitcast(w << 16, jnp.float32)
                else:
                    w = ou[k, pl.ds(r0 * npair + p, R, stride=npair), :]
                    ev = pltpu.bitcast(w << 16, jnp.float32)
                    od = pltpu.bitcast(w & jnp.uint32(0xFFFF0000), jnp.float32)
                    x2 = jnp.where(lo_half, ev, pltpu.roll(od, hd, 1))
                q = x2 * x2
                qh = q.astype(jnp.bfloat16)
                ql = (q - qh.astype(jnp.float32)).astype(jnp.bfloat16)
                ss = jnp.dot(qh, blk, preferred_element_type=jnp.float32) + jnp.dot(
                    ql, blk, preferred_element_type=jnp.float32
                )
                col = k * npair * 128 + p * 128
                gf = g_ref[pl.ds(r0, R), col : col + 128].astype(jnp.float32)
                a = jax.nn.sigmoid(gf) * x2 * jax.lax.rsqrt(ss / hd + c.rms_eps)
                acts.append(a)
                m = jnp.maximum(m, jnp.abs(a))
        sc = jnp.maximum(jnp.max(m, axis=1, keepdims=True), 1e-30) / 448.0
        s_ref[pl.ds(r0, R), :] = sc
        inv = 1.0 / sc
        for j, a in enumerate(acts):
            x_ref[pl.ds(r0, R), j * 128 : (j + 1) * 128] = jnp.clip(
                a * inv, -448.0, 448.0
            ).astype(jnp.float8_e4m3fn)


def _ogate_stage(
    c, me, Ts, tp, qd, order, peer_xor, src_row, barrier, o_hbm, g_hbm, gq, gsr, rg, rs, ss_,
    sg, gst, ob, gb, isem, xst, ssl, srow, scol, tok=False,
):  # fmt: skip
    """oproj_a2a_call's o gate stage: destination k = 0, 1, ... (rank me ^ order[k]; 0 = own
    rows) in blocks of _OG_ROWS rows: load raw o / gate rows, gate them into a staging slot;
    own rows go straight into gq[me], a peer's rows to their place in gst (HBM) and from there,
    one iteration later, to the peer's gq[me] without waiting (the sends drain under the o
    proj as the separate gate kernel's did; waiting on them per slot ran the stage at ICI
    speed). After a destination's last block its row scales go to gsr[me]. The barrier comes
    before the first remote write."""
    SC = _OG_ROWS
    nsub = Ts // SC
    n_it = tp * nsub
    gqh = c.q_heads // c.kv_heads
    NS = _OG_SLOTS
    LAG = NS - 1

    def rows_of(it):
        k = it // nsub
        sub = it % nsub
        d = jnp.bitwise_xor(me, peer_xor(k))
        return k, sub, d, src_row(d) + sub * SC

    def in_cps(it, slot):
        _, _, _, t0 = rows_of(it)
        t0 = pl.multiple_of(t0, SC)
        return (
            pltpu.make_async_copy(
                o_hbm.at[
                    pl.ds(0, 1) if tok else slice(None), pl.ds(t0 * gqh, SC * gqh)
                ],
                ob.at[slot],
                isem.at[2 * slot],
            ),
            pltpu.make_async_copy(
                g_hbm.at[pl.ds(t0, SC)], gb.at[slot], isem.at[2 * slot + 1]
            ),
        )

    def slot_wait(j):
        pltpu.make_async_copy(xst.at[j], xst.at[j], ssl.at[j]).wait()

    def send(it):
        """iteration it's peer rows: staged in gst (its local DMA done) -> the peer's gq[me]."""
        k, sub, d, t0 = rows_of(it)
        rows = gst.at[pl.ds(pl.multiple_of(t0, SC), SC)]
        dst = gq.at[me, pl.ds(pl.multiple_of(sub * SC, SC), SC)]
        slot_wait(it % NS)
        pltpu.make_async_remote_copy(
            rows, dst, sg.at[d], rg.at[me],
            device_id=(d,), device_id_type=pl.DeviceIdType.MESH,
        ).start()  # fmt: skip

        @pl.when(sub == nsub - 1)
        def _():
            pltpu.make_async_remote_copy(
                srow.at[k], gsr.at[me], ss_.at[d], rs.at[me],
                device_id=(d,), device_id_type=pl.DeviceIdType.MESH,
            ).start()  # fmt: skip

    NI = _OG_IN
    for i in range(min(NI - 1, n_it)):
        for cp in in_cps(i, i):
            cp.start()

    def body(it, carry):
        slot = it % NI
        k, sub, d, t0 = rows_of(it)
        j = it % NS

        @pl.when(it + NI - 1 < n_it)
        def _():
            for cp in in_cps(it + NI - 1, (it + NI - 1) % NI):
                cp.start()

        @pl.when(it == nsub)
        def _():
            barrier()

        # peer rows of LAG iterations ago: their staging copy is done by now (one iteration
        # later still waited ~0.7 us on it)
        @pl.when(it - LAG >= nsub)
        def _():
            with _scope("og_send"):
                send(it - LAG)

        # slot j last held own rows (NS iterations ago): their local copy into gq
        @pl.when(jnp.logical_and(it >= NS, it - NS < nsub))
        def _():
            with _scope("og_slot"):
                slot_wait(j)

        with _scope("og_in"):
            for cp in in_cps(it, slot):
                cp.wait()
        with _scope("og_rows"):
            _ogate_rows(c, ob.at[slot], gb.at[slot], xst.at[j], scol, tok)
        lanes = pl.ds(pl.multiple_of(sub * SC, SC), SC)
        srow[k, :, lanes] = jnp.transpose(jnp.broadcast_to(scol[...], (SC, 128)))[0:1]

        @pl.when(k == 0)
        def _():
            dst = gq.at[me, pl.ds(pl.multiple_of(sub * SC, SC), SC)]
            pltpu.make_async_copy(xst.at[j], dst, ssl.at[j]).start()

            @pl.when(sub == nsub - 1)
            def _():
                gsr[me] = srow[0]

        @pl.when(k > 0)
        def _():
            rows = gst.at[pl.ds(pl.multiple_of(t0, SC), SC)]
            pltpu.make_async_copy(xst.at[j], rows, ssl.at[j]).start()

        return carry

    jax.lax.fori_loop(0, n_it, body, 0)
    for it in range(max(n_it - LAG, nsub), n_it):
        send(it)
    # own rows' local copies not waited for by a later slot reuse
    for it in range(nsub):
        if it + NS >= n_it:
            slot_wait(it % NS)


# ----------------------------------------------------------------------------- grid xe AG
_GAG_KINDS = ag_kinds("xe") + ag_kinds("xs")
_GAG_SROWS = 8


def pool_gag_call(
    c: PFConfig,
    collective_id: int,
    tpn: int = 512,
    rc: int = 64,
    flat: bool = False,
    group: tuple = (),
    axis: str = "model",
):
    """pool_call whose row group j of n starts the expert input's grid all-gather (GridColl:
    two 1-hop cross-chip phases with relay, then the partner core; no 2-hop routes).

    (lyr_me [2] i32, f8, fs, smalls, wpool, *prev) -> (xa [n, tp, Tg, He / 128, 128] e4m3,
    sa [n, tp, 8, Tg] f32 (each row scale broadcast over 8 rows: a small buffer is staged by
    XLA in another memory, where the peers' DMAs never land), *12 DMA semaphore arrays [n]). Group 0 creates them; group j > 0
    takes group 0's outputs (prev; xa / sa aliased) and returns (xa, sa), first relays group j - 1 (its phase 1 landed
    during the kernels in between), then starts its own phase 1. gag_wait_call finishes."""
    Tf, tp, qd = _dims(c)
    gj, ng = group or (0, 1)
    Tg = Tf // ng
    H, He = c.hidden, c.expert_hidden
    nk = He // 128
    nP = He // tpn
    if He % tpn or Tg % rc or Tg % 128 or rc % 32 or He % 128:
        raise ValueError(f"pool grid AG tiles {tpn} / {rc} do not fit He {He} Tg {Tg}")
    nsem = 2 * len(_GAG_KINDS)

    def kernel(lm, f8_ref, fs_ref, sm_ref, wp_ref, *refs):
        if gj:
            # previous (xa, sa) aliased to ours, then group 0's semaphores
            sems = refs[2 : 2 + nsem]
            xa, sa = refs[2 + nsem : 4 + nsem]
        else:
            xa, sa = refs[:2]
            sems = refs[2 : 2 + nsem]
        xe_v, xs_v, pooled, ssq, amx, xsc, lsem, sa_v = refs[
            4 + nsem if gj else 2 + nsem :
        ]
        p = pl.program_id(0)
        # axis_index: the named-axis effect marks the kernel as communicating (mesh info)
        me = jax.lax.axis_index(axis).astype(jnp.int32)
        col = GridColl(
            tp,
            me,
            {k: (sems[2 * i], sems[2 * i + 1]) for i, k in enumerate(_GAG_KINDS)},
        )
        kp = [("xe", xa), ("xs", sa)]

        @pl.when(p == 0)
        def _():
            if gj:
                with _scope("pa_gag_relay"):
                    col.ag_relay(kp, gj - 1)
            else:
                # every peer's xa is allocated before anyone writes into it
                with _scope("pa_xe_barrier"):
                    col.barrier()

        _pool_step(
            c, p, nP, tpn, rc, f8_ref, fs_ref, sm_ref, wp_ref, pooled, ssq, amx, xsc,
            xe_v, xs_v,
        )  # fmt: skip

        @pl.when(p == nP - 1)
        def _():
            sa_v[...] = jnp.broadcast_to(xs_v[...], sa_v.shape)
            cps = (
                pltpu.make_async_copy(xe_v, xa.at[gj, me], lsem.at[0]),
                pltpu.make_async_copy(sa_v, sa.at[gj, me], lsem.at[1]),
            )
            for cp in cps:
                cp.start()
            for cp in cps:
                cp.wait()
            with _scope("pa_gag_start"):
                col.ag_start(kp, gj)

    def whole(*shape):
        return pl.BlockSpec(shape, lambda p, lm: (0,) * len(shape))

    # HBM: peers write these by remote DMA, XLA must not stage them in another memory
    anyspec = pl.BlockSpec(memory_space=pltpu.HBM)
    semspec = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(nP,),
        in_specs=[
            whole(*((Tg, H) if flat else (tp, Tg, qd))),
            whole(Tg, 1),
            pl.BlockSpec((None, SMALL_ROWS, H), lambda p, lm: (lm[0], 0, 0)),
            pl.BlockSpec((None, H, tpn), lambda p, lm: (lm[0], 0, p)),
        ]
        + ([anyspec, anyspec] + [semspec] * nsem if gj else []),
        out_specs=(anyspec, anyspec) + ((semspec,) * nsem if not gj else ()),
        scratch_shapes=[
            pltpu.VMEM((Tg, nk, 128), _FP8),
            pltpu.VMEM((1, Tg), _F32),
            pltpu.VMEM((Tg, He), _F32),
            pltpu.VMEM((Tg, 1), _F32),
            pltpu.VMEM((Tg, 1), _F32),
            pltpu.VMEM((Tg, 1), _F32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((_GAG_SROWS, Tg), _F32),
        ],
    )
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=60 * 2**20,
        # only group 0 holds the barrier
        collective_id=None if gj else collective_id,
    )

    def call(layer: int, me, f8, fs, smalls, wpool, prev=()):
        if bool(prev) != bool(gj):
            raise ValueError("pool grid AG: groups j > 0 take group 0's outputs")
        lm = jnp.stack([jnp.asarray(layer, jnp.int32), me.astype(jnp.int32)])
        n_in = 5
        return pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=(
                jax.ShapeDtypeStruct((ng, tp, Tg, nk, 128), _FP8),
                jax.ShapeDtypeStruct((ng, tp, _GAG_SROWS, Tg), _F32),
            )
            + ((pltpu.SemaphoreType.DMA((ng,)),) * nsem if not gj else ()),
            compiler_params=params,
            input_output_aliases={n_in: 0, n_in + 1: 1} if gj else {},
            name=f"muse_sptp_pa_pool_gag_t{c.rows}_p{tpn}{'_f' if flat else ''}_g{gj}of{ng}",
        )(lm, f8, fs, smalls, wpool, *prev)

    return call


def gag_wait_call(c: PFConfig, ng: int, axis: str = "model"):
    """(lyr_me, xa, sa, *sems) -> (xa, sa) gathered: relays the last group, sends every group's
    blocks to the partner core and waits for all of it."""
    tp = c.tp
    nsem = 2 * len(_GAG_KINDS)

    def kernel(lm, xa_in, sa_in, *refs):
        sems = refs[:nsem]
        xa, sa = refs[nsem:]
        me = jax.lax.axis_index(axis).astype(jnp.int32)
        col = GridColl(
            tp,
            me,
            {k: (sems[2 * i], sems[2 * i + 1]) for i, k in enumerate(_GAG_KINDS)},
        )
        kp = [("xe", xa), ("xs", sa)]
        with _scope("pa_gag_wait"):
            col.ag_relay(kp, ng - 1)
            for j in range(ng):
                col.ag_to_partner(kp, j)
            for j in range(ng):
                col.ag_wait(kp, j)

    # HBM: peers write these by remote DMA, XLA must not stage them in another memory
    anyspec = pl.BlockSpec(memory_space=pltpu.HBM)
    semspec = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)

    def call(layer: int, me, xa, sa, *sems):
        lm = jnp.stack([jnp.asarray(layer, jnp.int32), me.astype(jnp.int32)])
        with _scope("sp_xe_wait"):
            return pl.pallas_call(
                kernel,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    in_specs=[anyspec, anyspec] + [semspec] * nsem,
                    out_specs=(anyspec, anyspec),
                ),
                out_shape=(
                    jax.ShapeDtypeStruct(xa.shape, xa.dtype),
                    jax.ShapeDtypeStruct(sa.shape, sa.dtype),
                ),
                input_output_aliases={1: 0, 2: 1},
                name=f"muse_sptp_pa_gag_wait_t{c.rows}",
            )(lm, xa, sa, *sems)

    return call
