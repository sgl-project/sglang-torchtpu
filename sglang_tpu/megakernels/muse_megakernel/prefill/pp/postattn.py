# SPDX-License-Identifier: Apache-2.0
"""The PP-stage post-attention segment as two Pallas kernels (tp 1, no cross-device step).

    pp_ogate   batched RPA's raw output + gate -> sigmoid(gate) * head_rms(o) as e4m3 K blocks
               [H / KB, T, KB] and f32 row scales [T, 1]
    pp_oproj   those rows -> o proj (wo streamed by K block) -> attention residual (stream in
               place) -> pre-FFN rms and e4m3 rows (the pool input) -> router and top-k
    pp_pool    the pool input -> pool dot (wpool by column block) -> pre-expert rms, e4m3 rows

prefill/sptp/ogate.py and postattn.py kernel A with the all-to-all, the all-gathers and the
remote DMAs removed: every head and every row is already on this device. A group of GROUP rows
stays in VMEM while wo passes once, so wo is read T / GROUP times per layer.

Layouts at the boundaries (isolated here for the other tracks):
  o raw     [Hkv, T, G / 2, 2, 128] bf16, the wrapper's kernel output before prepare_outputs:
            u32 row (h, t, p) holds q heads 2p (low bf16) and 2p + 1 (high bf16) of KV head h in
            lanes [0, head_dim); lanes [head_dim, 128) are padding (o_pair_block reads it)
  gate      [T, qd] bf16, q heads in order (qkv_from_proj's third output)
  stream    [T, H] f32, updated in place
  f8, fs    [T, H] e4m3, [T, 1] f32: rms(stream) * pre_ffn_w rows scaled to e4m3's range
  ids, tw   [top_k, T] i32 / f32 (rows in lanes, as sptp's router)
"""

import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.config import PFConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import SMALL_ROWS
from sglang_tpu.megakernels.muse_megakernel.common.trace import _scope
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.postattn import (
    _POOL_TN,
    _pool_step,
    _router_rows,
    _row,
    _top_k,
)

_F32, _BF16, _FP8 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
_FP8_MAX = 448.0
# K rows of wo per grid step = the fp8 contraction depth of one MXU pass
KB = 512
# rows kept in VMEM while wo passes once (MUSE_PP_PA_GROUP for an A/B; 512 is the most the
# [group, H] f32 accumulator leaves room for)
GROUP = int(os.environ.get("MUSE_PP_PA_GROUP", "512"))
# o proj column tile, stream row chunk of the residual, stream chunks in flight + 1
_TN, _RC, _NS = 512, 64, 4
# o gate rows per grid step
OGATE_ROWS = 256


def o_pair_block(ou, h: int, p: int, r0, rows: int, npair: int, hd: int):
    """Rows [r0, r0 + rows) of q heads (2p, 2p + 1) of KV head h as f32 [rows, 128], head 2p in
    lanes [0, hd): the two bf16 halves of the kernel output's u32 rows side by side."""
    w = ou[h, pl.ds(r0 * npair + p, rows, stride=npair), :]
    lo = pltpu.bitcast(w << 16, _F32)
    hi = pltpu.bitcast(w & jnp.uint32(0xFFFF0000), _F32)
    lane = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
    return jnp.where(lane < hd, lo, pltpu.roll(hi, shift=hd, axis=1))


def pp_ogate_call(c: PFConfig, tm: int = OGATE_ROWS):
    """(o raw [Hkv, T, G / 2, 2, 128] bf16, gate [T, qd] bf16) -> (g8 [qd / KB, T, KB] e4m3,
    gs [T, 1] f32): sigmoid(gate) * head_rms(o), each row scaled to e4m3's range."""
    T, qd, hd = c.rows, c.q_dim, c.head_dim
    hkv, gq = c.kv_heads, c.q_heads // c.kv_heads
    npair = gq // 2
    while T % tm and tm > 128:
        tm //= 2
    if T % tm or hd != 64 or gq % 2 or qd % KB or KB % 128:
        raise ValueError(f"pp o gate: {T} rows / tile {tm}, head_dim {hd}, group {gq}")
    nk = qd // KB

    def kernel(o_ref, g_ref, x_ref, s_ref, a_ref):
        ou = o_ref.bitcast(jnp.uint32)  # [Hkv, tm * G / 2, 128]
        blk = (
            jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0) // hd
            == jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1) // hd
        ).astype(_BF16)
        m = jnp.zeros((tm, 128), _F32)
        for j in range(hkv * npair):
            x2 = o_pair_block(ou, j // npair, j % npair, 0, tm, npair, hd)
            # head sums of squares as two bf16 dots (hi + lo), not a 6-pass f32 dot
            q = x2 * x2
            qh = q.astype(_BF16)
            ql = (q - qh.astype(_F32)).astype(_BF16)
            ss = jnp.dot(qh, blk, preferred_element_type=_F32) + jnp.dot(
                ql, blk, preferred_element_type=_F32
            )
            col = j * 128
            gf = g_ref[:, col : col + 128].astype(_F32)
            a = jax.nn.sigmoid(gf) * x2 * jax.lax.rsqrt(ss / hd + c.rms_eps)
            a_ref[:, col : col + 128] = a
            m = jnp.maximum(m, jnp.abs(a))
        sc = jnp.maximum(jnp.max(m, axis=1, keepdims=True), 1e-30) / _FP8_MAX
        s_ref[...] = sc
        for r0 in range(0, tm, 128):
            inv = 1.0 / s_ref[pl.ds(r0, 128), :]
            for kb in range(nk):
                x_ref[kb, pl.ds(r0, 128), :] = (
                    a_ref[pl.ds(r0, 128), kb * KB : (kb + 1) * KB] * inv
                ).astype(_FP8)

    def call(o, gate):
        o3 = o.reshape(hkv, T * gq, 128)
        return pl.pallas_call(
            kernel,
            grid=(T // tm,),
            in_specs=[
                pl.BlockSpec((hkv, tm * gq, 128), lambda i: (0, i, 0)),
                pl.BlockSpec((tm, qd), lambda i: (i, 0)),
            ],
            out_specs=(
                pl.BlockSpec((nk, tm, KB), lambda i: (0, i, 0)),
                pl.BlockSpec((tm, 1), lambda i: (i, 0)),
            ),
            out_shape=(
                jax.ShapeDtypeStruct((nk, T, KB), _FP8),
                jax.ShapeDtypeStruct((T, 1), _F32),
            ),
            scratch_shapes=[pltpu.VMEM((tm, qd), _F32)],
            # blocks and scratch are 22.5 MiB at 256 rows; Mosaic's temporaries took the
            # scoped total to 36.8 MiB, over the 32 MiB default
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",), vmem_limit_bytes=60 * 2**20
            ),
            name=f"muse_pp_o_gate_t{T}_m{tm}_k{KB}",
        )(o3, gate.reshape(T, qd))

    return call


class _Epilogue:
    """The tail of a row group on its o proj rows in big: attention residual (stream in / out
    by row chunk), pool input rms + e4m3 into f8b, router input over big, router and top-k.
    sptp's _Epilogue with a traced first row."""

    def __init__(self, c, Ts, rc, sm_ref, st_hbm, so_hbm, big, sbuf, obuf, sin, sout, row0):
        self.c, self.Ts, self.rc, self.n_rc, self.row0 = c, Ts, rc, Ts // rc, row0
        self.sm, self.st, self.so, self.big = sm_ref, st_hbm, so_hbm, big
        self.sbuf, self.obuf, self.sin, self.sout = sbuf, obuf, sin, sout

    def _rows(self, i):
        return pl.ds(pl.multiple_of(self.row0 + i * self.rc, self.rc), self.rc)

    def cp_in(self, i, slot):
        return pltpu.make_async_copy(
            self.st.at[self._rows(i)], self.sbuf.at[slot], self.sin.at[slot]
        )

    def cp_out(self, i, slot):
        return pltpu.make_async_copy(
            self.obuf.at[slot], self.so.at[self._rows(i)], self.sout.at[slot]
        )

    def prefetch(self):
        for i in range(min(self.sbuf.shape[0] - 1, self.n_rc)):
            self.cp_in(i, i).start()

    def residual(self, f8b, fs_ref, sso):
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

            o = big[rows, :]
            ro = jax.lax.rsqrt(sso[rows, :] * (1.0 / H) + c.post_eps)
            new = alpha * self.sbuf[i % ns] + beta * (o * ro).astype(_BF16).astype(_F32)
            self.obuf[slot] = new
            self.cp_out(i, slot).start()
            r = jax.lax.rsqrt(jnp.mean(new * new, axis=1, keepdims=True) + c.rms_eps)
            # the router input (rms * pre_ffn_w) over o's dead rows
            big[rows, :] = new * r * wf
            # pool input: rms + e4m3 with the amax from the same pass
            mf = jnp.max(jnp.abs(new * wf), axis=1, keepdims=True)
            fs = jnp.maximum(mf * r, 1e-30) / _FP8_MAX
            fs_ref[rows, :] = fs
            f8b[rows, :] = (new * (r / fs) * wf).astype(_FP8)
            return carry

        with _scope("pp_pa_residual"):
            jax.lax.fori_loop(0, n_rc, body, 0)

    def route(self, f8b, f8_hbm, f8_sem, wr, wr_cp, E, ids_ref, tw_ref):
        c, Ts, big = self.c, self.Ts, self.big
        f8_rows = pl.ds(pl.multiple_of(self.row0, Ts), Ts)
        f8_cp = pltpu.make_async_copy(f8b, f8_hbm.at[f8_rows], f8_sem)
        f8_cp.start()
        wr_cp.wait()
        bias = _row(self.sm, "expert_bias", 0, E)
        rr = _router_rows(Ts)
        with _scope("pp_pa_router"):
            for r0 in range(0, Ts, rr):
                x = big[r0 : r0 + rr, :].astype(_BF16)
                sc = jax.nn.sigmoid(
                    jnp.dot(x, wr[...], preferred_element_type=_F32) * c.router_mult
                )
                ids, tw = _top_k(sc, bias, c.top_k, c.router_eps, c.route_scale)
                ids_ref[:, r0 : r0 + rr] = ids
                tw_ref[:, r0 : r0 + rr] = tw
        f8_cp.wait()
        for i in range(max(self.n_rc - 2, 0), self.n_rc):
            self.cp_out(i, i % 2).wait()


def pp_oproj_call(c: PFConfig, n_router: int, group: int = GROUP):
    """(layer, g8 [qd / KB, T, KB] e4m3, gs [T, 1] f32, stream [T, H] f32, smalls [L, 16, H],
    wo [L, qd, H] e4m3, wrouter [L, H, E] bf16) -> (stream (in place), ids [k, T] i32,
    tw [k, T] f32, f8 [T, H] e4m3, fs [T, 1] f32).

    Grid (row group, K block): a group's gated rows land in VMEM at its first step, each step
    multiplies one K block of wo into the [group, H] accumulator, the last one runs the
    residual, the pool input and the router."""
    tn, rc, ns = _TN, _RC, _NS
    T, H, qd, E = c.rows, c.hidden, c.q_dim, n_router
    Ts = min(group, T)
    while T % Ts:
        Ts //= 2
    ng, nk = T // Ts, qd // KB
    if H % tn or Ts % rc or Ts % _router_rows(Ts) or qd % KB or nk < 2 or Ts % 128:
        raise ValueError(f"pp o proj tiles {tn} / {rc} / {KB} do not fit H {H} rows {Ts}")
    k_top = c.top_k

    def kernel(lyr, *refs):
        (
            g8_hbm, gs_ref, st_hbm, sm_ref, wo_hbm, wr_hbm,
            so_hbm, ids_ref, tw_ref, f8_hbm, fs_ref,
            gq, big, wr, sbuf, obuf, sso, f8b, sem, sin, sout, wbuf, wsem,
        ) = refs  # fmt: skip
        g = pl.program_id(0)
        r = pl.program_id(1)
        row0 = g * Ts
        rows_g = pl.ds(pl.multiple_of(row0, Ts), Ts)

        def wo_cp(step, slot):
            k0 = pl.multiple_of(step * KB, KB)
            return pltpu.make_async_copy(
                wo_hbm.at[lyr[0], pl.ds(k0, KB)], wbuf.at[slot], wsem.at[slot]
            )

        g8_cp = pltpu.make_async_copy(g8_hbm.at[:, rows_g], gq, sem.at[0])
        wr_cp = pltpu.make_async_copy(wr_hbm.at[lyr[0]], wr, sem.at[1])

        @pl.when(r == 0)
        def _():
            wo_cp(0, 0).start()
            g8_cp.start()
            wo_cp(1, 1).start()
            wr_cp.start()
            g8_cp.wait()

        @pl.when(jnp.logical_and(r >= 1, r + 1 < nk))
        def _():
            wo_cp(r + 1, (r + 1) % 2).start()

        wo_cp(r, r % 2).wait()
        wo_ref = wbuf.at[r % 2]

        def block(n0):
            return jnp.dot(
                gq[r], wo_ref[:, n0 : n0 + tn], preferred_element_type=_F32
            )

        with _scope("pp_pa_oproj"):

            @pl.when(r == 0)
            def _():
                for n0 in range(0, H, tn):
                    big[:, n0 : n0 + tn] = block(n0)

            @pl.when(jnp.logical_and(r > 0, r < nk - 1))
            def _():
                for n0 in range(0, H, tn):
                    big[:, n0 : n0 + tn] = big[:, n0 : n0 + tn] + block(n0)

            # the last K block: the row scales, wo's column scales and the residual's row sums
            # of squares under its matmuls
            @pl.when(r == nk - 1)
            def _():
                g_col = gs_ref[...]
                ss = jnp.zeros((Ts, 1), _F32)
                for n0 in range(0, H, tn):
                    o = (big[:, n0 : n0 + tn] + block(n0)) * (
                        g_col * _row(sm_ref, "wo_s", n0, tn)
                    )
                    big[:, n0 : n0 + tn] = o
                    ss = ss + jnp.sum(o * o, axis=1, keepdims=True)
                sso[...] = ss

        ep = _Epilogue(c, Ts, rc, sm_ref, st_hbm, so_hbm, big, sbuf, obuf, sin, sout, row0)

        @pl.when(r == nk - 2)
        def _():
            ep.prefetch()

        @pl.when(r == nk - 1)
        def _():
            ep.residual(f8b, fs_ref, sso)
            ep.route(f8b, f8_hbm, sem.at[2], wr, wr_cp, E, ids_ref, tw_ref)

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    in_specs = [
        anyspec,
        pl.BlockSpec((Ts, 1), lambda g, r, lyr: (g, 0)),
        anyspec,
        pl.BlockSpec((None, SMALL_ROWS, H), lambda g, r, lyr: (lyr[0], 0, 0)),
        anyspec,
        anyspec,
    ]
    col = pl.BlockSpec((k_top, Ts), lambda g, r, lyr: (0, g))
    out_specs = [
        anyspec,
        col,
        col,
        anyspec,
        pl.BlockSpec((Ts, 1), lambda g, r, lyr: (g, 0)),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((T, H), _F32),
        jax.ShapeDtypeStruct((k_top, T), jnp.int32),
        jax.ShapeDtypeStruct((k_top, T), _F32),
        jax.ShapeDtypeStruct((T, H), _FP8),
        jax.ShapeDtypeStruct((T, 1), _F32),
    ]
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    scratch = [
        vmem((nk, Ts, KB), _FP8),
        vmem((Ts, H), _F32),
        vmem((H, E), _BF16),
        vmem((ns, rc, H), _F32),
        vmem((2, rc, H), _F32),
        vmem((Ts, 1), _F32),
        vmem((Ts, H), _FP8),
        dma((3,)),
        dma((ns,)),
        dma((2,)),
        vmem((2, KB, H), _FP8),
        dma((2,)),
    ]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(ng, nk),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=scratch,
    )
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary", "arbitrary"),
        vmem_limit_bytes=62 * 2**20,
    )
    name = f"muse_pp_pa_oproj_t{T}_g{Ts}_k{KB}_n{tn}_r{rc}_s{ns}"

    def call(layer: int, g8, gs, stream, smalls, wo, wrouter):
        lyr = jnp.full((1,), layer, jnp.int32)
        return pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=tuple(out_shape),
            compiler_params=params,
            # the stream is updated in place (operand 3 counts the prefetched scalar)
            input_output_aliases={3: 0},
            name=name,
        )(lyr, g8, gs, stream, smalls, wo, wrouter)

    return call


def pp_pool_call(c: PFConfig, group: int = GROUP):
    """(layer, f8 [T, H] e4m3, fs [T, 1] f32, smalls [L, 16, H], wpool [L, H, He] e4m3) ->
    (xe8 [T, He] e4m3, xs [1, T] f32): pool, pre-expert rms and e4m3 rows (sptp's kernel B on a
    (row group, column block) grid; wpool is read T / group times per layer)."""
    tpn, rc = _POOL_TN, _RC
    T, H, He = c.rows, c.hidden, c.expert_hidden
    Ts = min(group, T)
    while T % Ts:
        Ts //= 2
    ng, nP = T // Ts, He // tpn
    if He % tpn or Ts % rc or Ts % 128:
        raise ValueError(f"pp pool tiles {tpn} / {rc} do not fit He {He} rows {Ts}")

    def kernel(lyr, f8_ref, fs_ref, sm_ref, wp_ref, xe_ref, xs_ref, pooled, ssq, amx, xsc):
        _pool_step(
            c, pl.program_id(1), nP, tpn, rc, f8_ref, fs_ref, sm_ref, wp_ref, pooled,
            ssq, amx, xsc, xe_ref, xs_ref,
        )  # fmt: skip

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(ng, nP),
        in_specs=[
            pl.BlockSpec((Ts, H), lambda g, p, lyr: (g, 0)),
            pl.BlockSpec((Ts, 1), lambda g, p, lyr: (g, 0)),
            pl.BlockSpec((None, SMALL_ROWS, H), lambda g, p, lyr: (lyr[0], 0, 0)),
            pl.BlockSpec((None, H, tpn), lambda g, p, lyr: (lyr[0], 0, p)),
        ],
        out_specs=(
            pl.BlockSpec((Ts, He), lambda g, p, lyr: (g, 0)),
            pl.BlockSpec((1, Ts), lambda g, p, lyr: (0, g)),
        ),
        scratch_shapes=[
            pltpu.VMEM((Ts, He), _F32),
            pltpu.VMEM((Ts, 1), _F32),
            pltpu.VMEM((Ts, 1), _F32),
            pltpu.VMEM((Ts, 1), _F32),
        ],
    )
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary", "arbitrary"), vmem_limit_bytes=60 * 2**20
    )

    def call(layer: int, f8, fs, smalls, wpool):
        return pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=(
                jax.ShapeDtypeStruct((T, He), _FP8),
                jax.ShapeDtypeStruct((1, T), _F32),
            ),
            compiler_params=params,
            name=f"muse_pp_pa_pool_t{T}_g{Ts}_p{tpn}",
        )(jnp.full((1,), layer, jnp.int32), f8, fs, smalls, wpool)

    return call
