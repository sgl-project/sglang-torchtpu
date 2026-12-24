# SPDX-License-Identifier: Apache-2.0
"""Pallas kernels of the Muse Spark PP prefill stage (one stage of whole layers on one core).

Ported from the anvil recipe mk_prefill_pp (fastest config qv 46, opt 3583, dn 25, rx 1,
gx 6145, rk 1, ws 19303, fu 39, gl 13, sc 4450, gm 3). A stage holds all 128 q / 16 kv heads
and all 256 experts of its layers, so no kernel here communicates.

Dtypes: e4m3 activations (a row scale each) into every dot; f32 at the norms and the residual
stream; bf16 dot outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Muse Spark Open 816B-A42B geometry; stage.check_model_geometry checks the served model.
HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 8192, 64, 128, 16
N_EXPERTS, TOP_K, EXPERT_HIDDEN, INTER = 256, 8, 4096, 4096
WINDOW, PAGE, SAL_PACK = 2048, 256, 4
SMALL_ROWS = 16
QBLOCK = 256
RMS_EPS, POST_EPS = 1e-5, 1e-8
# Muse Spark config qk_scale_factor / output_multiplier (weights.py checks the served config)
SCALE_Q, ROUTER_MULT = 5.4730064863875, 0.17677669529663687
ROUTER_EPS = 1e-15
# The batched RPA's VMEM grows with kv heads (16 at once overflow 64 MiB at bq / bkv 512):
# one call per 2 kv heads.
KV_GROUP = 2
N_KV_GROUPS = KV_HEADS // KV_GROUP
ATTN_SCALE = HEAD_DIM**-0.5
QD, KVD = Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
QKVG = 2 * QD + 2 * KVD
FP8 = jnp.float8_e4m3fn
F32, BF16 = jnp.float32, jnp.bfloat16
# smalls rows (common/consts.py SMALL)
S_PRE_ATTN, S_ATTN_A, S_ATTN_B, S_PRE_FFN, S_POST_FFN, S_FFN_A, S_FFN_B = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
)
S_PRE_EXPERT, S_EXPERT_BIAS, S_POST_EXPERT = 7, 8, 9
S_WQKVG, S_WO, S_WPOOL, S_WUNPOOL = 10, 11, 12, 13
# bf16 dot outputs (recipe opt bit 2)
DOT_BF16 = True


def _rms(x, eps):
    x = x.astype(F32)
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)


def _bf(x):
    return x.astype(BF16).astype(F32)


def _fp8_rows(x):
    s = jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True), 1e-30) / 448.0
    return (x / s).astype(FP8), s


def _row(sm, i, n=HIDDEN):
    return sm[i : i + 1, :n]


def _cp(**kw):
    """Mosaic compiler params; bounds checks off (shalt.err), as the recipe's gl bit 1."""
    kw.setdefault("disable_bounds_checks", True)
    return pltpu.CompilerParams(**kw)


@dataclass(frozen=True)
class _LSpec:
    """A BlockSpec whose index map also takes the stacked-weight layer: f(*grid_idx, layer)."""

    block_shape: tuple
    f: Any
    pipeline_mode: Any = None


def _layer_call(
    kernel, layer, args, *, grid, in_specs, out_specs, scratch_shapes=(), **kw
):
    """pallas_call of kernel(*refs) whose _LSpec index maps also get the stacked-weight layer."""

    def conv(sp):
        if isinstance(sp, _LSpec):
            f = sp.f
            extra = (
                {} if sp.pipeline_mode is None else {"pipeline_mode": sp.pipeline_mode}
            )
            return pl.BlockSpec(sp.block_shape, lambda *a: f(*a, layer), **extra)
        return sp

    ins = [conv(sp) for sp in in_specs]
    outs = (
        tuple(conv(sp) for sp in out_specs)
        if isinstance(out_specs, (tuple, list))
        else conv(out_specs)
    )
    return pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=ins,
        out_specs=outs,
        scratch_shapes=scratch_shapes,
        **kw,
    )(*args)


def _residual(stream, sm, ia, ib, delta):
    return _row(sm, ia) * stream + _row(sm, ib) * _bf(_rms(delta, POST_EPS))


def _rt_rows(ref, k, row0, n, ng):
    """f32 [n, 2 ng 128] rows row0.. of the u32 row tiles ref[k] ([rows * ng, 128], word g * 128 + l
    = bf16 bits of col 256 g + l | col 256 g + 128 + l << 16): sublane-strided word loads, the
    column tiles in order (the same array as the bf16 rows' f32 values)."""
    cols = []
    for g in range(ng):
        w = ref[k, pl_ds(row0 * ng + g, n, ng), :]
        cols += [
            jax.lax.bitcast_convert_type(w << 16, F32),
            jax.lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), F32),
        ]
    return jnp.concatenate(cols, axis=1)


def pl_ds(start, size, stride):
    return pl.ds(start, size, stride=stride)


def _wsum_pallas(
    y3,
    tw,
    post,
    rsub=16,
    rblk=64,
    tw_rows=False,
    into=None,
    unroll=1,
    rt=False,
    cp=0,
    pwin=False,
    two=0,
    direct_fp8=False,
):
    """(e4m3 u [T, He], f32 [T, 1] scales) of sum_k tw[t, k] * rms(post * y3[k, t]) over the
    slot-major y3 [K, T, He] bf16, in one pass (slots summed in order). tw_rows: read tw [T, K]
    as is (no slot-major relayout copy). into: (u, s) of more rows, written in place at rows
    [0, T). direct_fp8: use log-depth tree reductions (_rsum/_rmax), fused scalar multiply
    rsqrt * twk, and direct fp8 output stores per rsub piece (no rblk f32 VMEM staging buffer)."""

    if rt:  # y3 u32 row tiles [K, T, He / 256, 128] (gmm_v2 out_row_tiles rows)
        K_, T_, ng = y3.shape[:3]
        He_ = 256 * ng
        y3 = y3.reshape(K_, T_ * ng, 128)
    elif cp:  # y3 u32 column pairs [>= cp, T, He / 2] (_w2_rp): slots [0, cp)
        K_, T_, He_ = cp, y3.shape[1], 2 * y3.shape[2]
    else:
        K_, T_, He_ = y3.shape
    if direct_fp8:
        assert not two and into is None, (two, into)
        assert T_ % rblk == 0 and rblk % rsub == 0 and rsub >= 16, (T_, rblk, rsub)
    tw3 = tw.astype(F32) if tw_rows else tw.astype(F32).T.reshape(K_, T_, 1)

    def kernel(y_ref, tw_ref, post_ref, *refs):
        if direct_fp8:
            u_ref, s_ref = refs[-2:]
            q_ref = None
        elif two:
            u_ref, s_ref, q_ref, xsc = refs[-4:]
        else:
            u_ref, s_ref, q_ref = refs[-3:]
        pw = (
            None if pwin or two else post_ref[...]
        )  # pwin: loaded per use, not held over the loop
        hi = jnp.uint32(0xFFFF0000)

        def sub2(j, c):
            """cp, two passes over column chunks of width two (no x held in vregs): pass 1 stores
            x = bf16 * post to xsc and carries each slot's lane-wise sum of squares across the
            chunks in column order (the order of jnp.sum's vreg chain, then one lane reduce);
            pass 2 sums z = x * rsqrt * tw over the slots per chunk. Same ops and order as sub."""
            r0 = pl.multiple_of(j * rsub, rsub)
            ss = [None] * K_
            for c0 in range(0, He_, two):
                pwc = post_ref[:, c0 : c0 + two]
                for k in range(K_):
                    w = y_ref[k, pl.ds(r0, rsub), c0 // 2 : (c0 + two) // 2]
                    xk = jnp.concatenate(
                        [
                            pltpu.bitcast(f(w[:, g * 128 : (g + 1) * 128]), F32)
                            for g in range(two // 256)
                            for f in (lambda v: v << 16, lambda v: v & hi)
                        ],
                        axis=1,
                    )
                    x = xk * pwc
                    xsc[k, :, c0 : c0 + two] = x
                    for q in range(two // 128):
                        sq = (
                            x[:, q * 128 : (q + 1) * 128]
                            * x[:, q * 128 : (q + 1) * 128]
                        )
                        ss[k] = sq if ss[k] is None else ss[k] + sq
            rs = [
                jax.lax.rsqrt(
                    jnp.sum(ss[k], axis=-1, keepdims=True) * (1.0 / He_) + POST_EPS
                )
                for k in range(K_)
            ]
            tws = [tw_ref[pl.ds(r0, rsub), k : k + 1] for k in range(K_)]
            mx = None
            for c0 in range(0, He_, two):
                acc = None
                for k in range(K_):
                    z = xsc[k, :, c0 : c0 + two] * rs[k] * tws[k]
                    acc = z if acc is None else acc + z
                q_ref[pl.ds(r0, rsub), c0 : c0 + two] = acc
                m = jnp.abs(acc)
                mx = m if mx is None else jnp.maximum(mx, m)
            sc = jnp.maximum(jnp.max(mx, axis=1, keepdims=True), 1e-30) * (1.0 / 448.0)
            for c0 in range(0, He_, two):
                q_ref[pl.ds(r0, rsub), c0 : c0 + two] = (
                    q_ref[pl.ds(r0, rsub), c0 : c0 + two] / sc
                )
            s_ref[pl.ds(r0, rsub), :] = sc
            return c

        def sub(j, c):
            r0 = pl.multiple_of(j * rsub, rsub)
            acc = None
            for k in range(K_):
                if rt:
                    xk = _rt_rows(y_ref, k, r0, rsub, He_ // 256)
                elif cp:
                    w = y_ref[k, pl.ds(r0, rsub), :]
                    hi = jnp.uint32(0xFFFF0000)
                    xk = jnp.concatenate(
                        [
                            pltpu.bitcast(f(w[:, g * 128 : (g + 1) * 128]), F32)
                            for g in range(He_ // 256)
                            for f in (lambda v: v << 16, lambda v: v & hi)
                        ],
                        axis=1,
                    )
                else:
                    xk = y_ref[k, pl.ds(r0, rsub), :].astype(F32)
                x = xk * (post_ref[...] if pw is None else pw)
                twk = (
                    tw_ref[pl.ds(r0, rsub), k : k + 1]
                    if tw_rows
                    else tw_ref[k, pl.ds(r0, rsub), :]
                )
                if direct_fp8:
                    ms = _rsum(x * x) * (1.0 / He_)
                    z = x * (jax.lax.rsqrt(ms + POST_EPS) * twk)
                else:
                    ms = jnp.sum(x * x, axis=-1, keepdims=True) * (1.0 / He_)
                    z = x * jax.lax.rsqrt(ms + POST_EPS) * twk
                acc = z if acc is None else acc + z
            if direct_fp8:
                sc = jnp.maximum(_rmax(jnp.abs(acc)), 1e-30) * (1.0 / 448.0)
                # Clamp before e4m3fn cast so reciprocal rounding cannot push max abs past 448.
                u_ref[pl.ds(r0, rsub), :] = jnp.clip(
                    acc * (1.0 / sc), -448.0, 448.0
                ).astype(FP8)
            else:
                sc = jnp.maximum(
                    jnp.max(jnp.abs(acc), axis=1, keepdims=True), 1e-30
                ) * (1.0 / 448.0)
                q_ref[pl.ds(r0, rsub), :] = acc / sc
            s_ref[pl.ds(r0, rsub), :] = sc
            return c

        jax.lax.fori_loop(0, rblk // rsub, sub2 if two else sub, 0, unroll=unroll)
        if not direct_fp8:
            u_ref[...] = q_ref[...].astype(FP8)

    Tout = into[0].shape[0] if into is not None else T_
    tw_spec = (
        pl.BlockSpec((rblk, K_), lambda i: (i, 0))
        if tw_rows
        else pl.BlockSpec((K_, rblk, 1), lambda i: (0, i, 0))
    )
    extra = [pl.BlockSpec(memory_space=pl.ANY)] * 2 if into is not None else []
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((Tout, He_), FP8),
            jax.ShapeDtypeStruct((Tout, 1), F32),
        ),
        grid=(T_ // rblk,),
        in_specs=[
            pl.BlockSpec(
                (K_, rblk * He_ // 256, 128)
                if rt
                else (K_, rblk, He_ // 2)
                if cp
                else (K_, rblk, He_),
                lambda i: (0, i, 0),
            ),
            tw_spec,
            pl.BlockSpec((1, He_), lambda i: (0, 0)),
        ]
        + extra,
        out_specs=(
            pl.BlockSpec((rblk, He_), lambda i: (i, 0)),
            pl.BlockSpec((rblk, 1), lambda i: (i, 0)),
        ),
        scratch_shapes=(
            []
            if direct_fp8
            else [pltpu.VMEM((rblk, He_), F32)]
            + ([pltpu.VMEM((K_, rsub, He_), F32)] if two else [])
        ),
        input_output_aliases={3: 0, 4: 1} if into is not None else {},
        compiler_params=_cp(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024
        ),
        name="pp_wsum_cp" if cp else "pp_wsum",
    )(y3, tw3, post, *(into or ()))


def _tree(x, op):
    """[r, w] -> [r, 128] by halving with op (log depth; a lane reduce of the sum is serial)."""
    while x.shape[-1] > 128:
        h = x.shape[-1] // 2
        x = op(x[:, :h], x[:, h:])
    return x


def _rsum(x):
    return jnp.sum(_tree(x, jnp.add), axis=-1, keepdims=True)


def _rmax(x):
    return jnp.max(_tree(x, jnp.maximum), axis=-1, keepdims=True)


def _xe_pack_pallas(xd, pre, rblk=256, sub=8, grp=32, unroll=1):
    """u32 gmm_v2 packed rows [T, He / 4 + 128] of the e4m3 row quantization of rms(xd) * pre
    (xd [T, He] f32 / bf16): one pass, the packed rows' row scale in word He / 4."""

    T_, He_ = xd.shape
    q4 = He_ // 4

    def kernel(x_ref, pre_ref, o_ref, z_ref):
        pw = pre_ref[...]

        def norm(j, c):
            r0 = pl.multiple_of(j * sub, sub)
            x = x_ref[pl.ds(r0, sub), :].astype(F32)
            ms = jnp.sum(x * x, axis=-1, keepdims=True) * (1.0 / He_)
            z = x * jax.lax.rsqrt(ms + RMS_EPS) * pw
            sc = jnp.maximum(jnp.max(jnp.abs(z), axis=1, keepdims=True), 1e-30) / 448.0
            z_ref[pl.ds(r0, sub), :] = z / sc
            lane = jax.lax.broadcasted_iota(jnp.int32, (sub, 128), 1)
            sw = pltpu.bitcast(jnp.broadcast_to(sc, (sub, 128)), jnp.uint32)
            o_ref[pl.ds(r0, sub), q4 : q4 + 128] = jnp.where(
                lane == 0, sw, jnp.zeros_like(sw)
            )
            return c

        def pack(j, c):
            r0 = pl.multiple_of(j * grp, grp)
            for t in range(q4 // 128):
                w = None
                for bb in range(4):
                    c0 = bb * q4 + t * 128
                    q8 = z_ref[pl.ds(r0, grp), c0 : c0 + 128].astype(FP8)
                    code = pltpu.bitcast(q8, jnp.uint8).astype(jnp.uint32) << (8 * bb)
                    w = code if w is None else w | code
                o_ref[pl.ds(r0, grp), t * 128 : (t + 1) * 128] = w
            return c

        jax.lax.fori_loop(0, rblk // sub, norm, 0, unroll=unroll)
        jax.lax.fori_loop(0, rblk // grp, pack, 0, unroll=unroll)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((T_, q4 + 128), jnp.uint32),
        grid=(T_ // rblk,),
        in_specs=[
            pl.BlockSpec((rblk, He_), lambda i: (i, 0)),
            pl.BlockSpec((1, He_), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((rblk, q4 + 128), lambda i: (i, 0)),
        scratch_shapes=[pltpu.VMEM((rblk, He_), F32)],
        compiler_params=_cp(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024
        ),
        name="pp_xe_pack",
    )(xd, pre)


def _dense_pallas(
    x8,
    xs,
    w_all,
    layer,
    colscale,
    tm=1024,
    tn=1024,
    topk=None,
    tk_sub=32,
    tk_first=True,
):
    """bf16(x8 @ w_all[layer] * xs * colscale): weight-stationary (column tile j outer, row
    tile i inner), whole K per step. topk (logits [T, E], bias [1, E]): also _topk_pallas of
    T / steps rows per step, straight-line in the dot's basic block (tk_sub-row pieces, no
    spills) so its VPU / XLU work issues under the MXU stream. -> out[, ids, weights]."""

    T_, Kd = x8.shape
    N_ = w_all.shape[2]
    tm, tn = min(tm, T_), min(tn, N_)
    NJ, NI = N_ // tn, T_ // tm
    tk = topk is not None
    tr = T_ // (NJ * NI)  # top-k rows per step
    assert not tk or (tr * NJ * NI == T_ and tr % tk_sub == 0)

    def kernel(*refs):
        x_ref, xs_ref, w_ref, cs_ref = refs[:4]
        if tk:
            l_ref, b_ref, o_ref, id_ref, tw_ref = refs[4:]
        else:
            (o_ref,) = refs[4:]

        def topk_rows():
            for r in range(tr // tk_sub):
                rs = slice(r * tk_sub, (r + 1) * tk_sub)
                _topk_body(
                    l_ref[rs, :], b_ref[...], TOP_K, id_ref.at[rs, :], tw_ref.at[rs, :]
                )

        if tk and tk_first:
            topk_rows()
        y = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=F32)
        o_ref[...] = (y * xs_ref[...] * cs_ref[...]).astype(BF16)
        if tk and not tk_first:
            topk_rows()

    in_specs = [
        pl.BlockSpec((tm, Kd), lambda j, i: (i, 0)),
        pl.BlockSpec((tm, 1), lambda j, i: (i, 0)),
        _LSpec((None, Kd, tn), lambda j, i, l: (l, 0, j)),
        pl.BlockSpec((1, tn), lambda j, i: (0, j)),
    ]
    args = (x8, xs, w_all, colscale.astype(F32))
    out_shape = jax.ShapeDtypeStruct((T_, N_), BF16)
    out_specs = pl.BlockSpec((tm, tn), lambda j, i: (i, j))
    if tk:
        logits, bias = topk
        E_ = logits.shape[1]
        in_specs += [
            pl.BlockSpec((tr, E_), lambda j, i: (j * NI + i, 0)),
            pl.BlockSpec((1, E_), lambda j, i: (0, 0)),
        ]
        args += (logits, bias.astype(F32))
        out_shape = (
            out_shape,
            jax.ShapeDtypeStruct((T_, TOP_K), jnp.int32),
            jax.ShapeDtypeStruct((T_, TOP_K), F32),
        )
        out_specs = (
            out_specs,
            *[pl.BlockSpec((tr, TOP_K), lambda j, i: (j * NI + i, 0))] * 2,
        )
    return _layer_call(
        kernel,
        layer,
        args,
        out_shape=out_shape,
        grid=(NJ, NI),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=_cp(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        name="pp_dense",
    )


def _dot_res_ws_pallas(
    x8,
    xs,
    w_all,
    layer,
    colscale,
    stream,
    a,
    b,
    pre,
    post=None,
    wr=None,
    tm=256,
    tn=2048,
    rsub=32,
    chunk=1024,
    il=False,
    efirst=False,
    sv=False,
    ry=False,
    pin=True,
    ys=False,
    chain=False,
    bias=None,
    dsplit=1,
    last=False,
    last_f32=False,
    og=None,
    osub=32,
):
    """_dense_pallas (bf16 out) + _res_norm_pallas in one kernel, w_all[layer] pinned in VMEM
    (one buffer, loaded once). Step (i, j): block i's column tile j dot and the residual
    epilogue of rows [j * er, (j + 1) * er) of block i - 1; bit-exact vs the two kernels (same
    whole-K dot, same elementwise ops, same chunked reductions). wr: also the router logits
    bf16(z) @ wr of block i - 1 at its last step. il: one fori iteration = a column sub-tile
    of the dot + one rsub-row epilogue piece. sv: pass 1 keeps d * post and pass 2 x * pre in
    a VMEM row buffer instead of recomputing them. ry: the dot stores raw f32 y (its MXU drain
    needs no VPU op); the epilogue applies bf16(y * xs * colscale). pin=False: the weight
    streams as [K, tn] column tiles (re-read once per row block; for wo, 64 MiB). ys: the dot
    drains raw f32 into a [tm, tn] VMEM stage, scaled to the bf16 block after the epilogue.
    chain: piece s's r1 takes + 0 * r2 of piece s - 1 (exact): a longer VPU critical path, so the
    LLO list scheduler interleaves the epilogue with the MXU stream instead of after it.
    bias (with wr): also the router top-k (ids, weights) of each router row block. dsplit: the
    step's dot as dsplit column sub-dots (smaller live result sets). last (the stage's last
    layer): only stream' (no next-layer rows; pre unused), as f32 when last_f32 else bf16.
    og (the RPA outputs, gate; x8 / xs None): the o-gate quant (_ogate_pallas, bit-exact) of
    block i + 1 runs in step (i, j)'s basic block (osub-row pieces of its rows [j * er,
    (j + 1) * er)) into a VMEM e4m3 buffer the dot of block i + 1 reads: grid row -1 runs only
    block 0's o-gate. -> (stream', z8, zs[, logits]) or stream'."""

    T_, Kd = og[1].shape if og is not None else x8.shape
    H_ = w_all.shape[2]
    NI, NJ = T_ // tm, H_ // tn
    er = tm // NJ
    nsub = er // rsub
    nc = H_ // chunk
    sv = sv or ry
    assert er % rsub == 0 and T_ % tm == 0 and H_ % tn == 0 and tn % (nsub * 128) == 0
    rows_in = [a, b, pre] + ([post] if post is not None else [])
    assert og is None or not (ry or ys or pin or last) and er % osub == 0
    n_g = len(og[0]) if og is not None else 0
    ogh = KV_GROUP * Q_HEADS // KV_HEADS  # o-gate: 16 heads per RPA group
    orows = ogh // 4  # u32 rows per token
    assert not last or (wr is None and not ys and rsub >= 16)
    assert not last_f32 or last
    E_ = wr.shape[1] if wr is not None else 0
    tk = bias is not None
    zc = rsub < 16  # e4m3 rows of fewer than 16 rows do not store; stage them in f32
    rr = max(
        er, 128
    )  # router dot rows: pp_res_norm's 128 (another M changed the logits' bits)
    R = rr // er

    def kernel(*refs):
        if og is not None:
            o_refs, g_ref = refs[:n_g], refs[n_g]
            w_ref, cs_ref, s_ref = refs[n_g + 1 : n_g + 4]
            x_ref = xs_ref = xse_ref = None
            o = n_g + 4
            abufs, asbufs, oscr = refs[-5:-3], refs[-3:-1], refs[-1]
        else:
            x_ref, xs_ref, w_ref, cs_ref, s_ref, xse_ref = refs[:6]
            o = 6
        a_ref, b_ref, pre_ref = refs[o : o + 3]
        o += 3
        post_ref = refs[o] if post is not None else None
        o += post is not None
        wr_ref = refs[o] if wr is not None else None
        o += wr is not None
        bias_ref = refs[o] if tk else None
        o += tk
        if last:
            so_ref, q8_ref, qs_ref = refs[o], None, None
            o += 1
        else:
            so_ref, q8_ref, qs_ref = refs[o : o + 3]
            o += 3
        lg_ref = refs[o] if wr is not None else None
        o += wr is not None
        id_ref, tw_ref = (refs[o], refs[o + 1]) if tk else (None, None)
        o += 2 * tk
        dbufs = refs[
            o : o + 2
        ]  # two refs, not one [2, ...] ref: a dynamic slot index made the
        # epilogue's loads alias the dot's stores, so no VPU work issued under the MXU
        o += 2
        dscr = refs[o] if sv else None
        o += sv
        zb = refs[o] if wr is not None else None
        o += wr is not None
        ystage = refs[o] if ys else None
        o += ys
        zq = refs[o] if zc else None
        i, j = pl.program_id(0) - (og is not None), pl.program_id(1)
        cur = {
            "x": x_ref,
            "xs": xs_ref,
        }  # the dot's e4m3 rows (og: this parity's VMEM buffer)

        def ogate(
            slot,
        ):  # block i + 1's rows [j * er, (j + 1) * er) (same ops as _ogate_pallas)
            for q in range(er // osub):
                t0 = q * osub
                m = jnp.zeros((osub, 128), F32)
                for g in range(n_g):
                    view = o_refs[g].bitcast(jnp.uint32).reshape(er * orows, 128)
                    for r in range(orows):
                        wd = view[pl.ds(t0 * orows + r, osub, stride=orows)]
                        for half, bits in (
                            (0, wd << 16),
                            (1, wd & jnp.uint32(0xFFFF0000)),
                        ):
                            c0 = (g * ogh + 4 * r + 2 * half) * HEAD_DIM
                            gt = g_ref[t0 : t0 + osub, c0 : c0 + 128].astype(F32)
                            av = jax.lax.bitcast_convert_type(bits, F32) * (
                                1.0 / (1.0 + jnp.exp(-gt))
                            )
                            oscr[:, c0 : c0 + 128] = av
                            m = jnp.maximum(m, jnp.abs(av))
                sc = jnp.maximum(jnp.max(m, axis=1, keepdims=True), 1e-30) / 448.0
                r0 = pl.ds(pl.multiple_of(j * er + t0, osub), osub)
                for c in range(Kd // 512):  # 512-col pieces: 16 + 16 + 4 live vregs
                    abufs[slot][r0, c * 512 : (c + 1) * 512] = (
                        oscr[:, c * 512 : (c + 1) * 512] / sc
                    ).astype(FP8)
                asbufs[slot][r0, :] = sc

        def scale(dst, c0, n):
            dst[:, pl.ds(c0, n)] = (
                ystage[:, :n] * cur["xs"][...] * cs_ref[:, pl.ds(c0, n)]
            ).astype(BF16)

        def dot(dst, c0, n, defer=False):
            if dsplit > 1 and not ys:
                m = n // dsplit
                for q in range(dsplit):
                    dot1(dst, pl.multiple_of(c0 + q * m, m), m)
                return
            dot1(dst, c0, n, defer)

        def dot1(dst, c0, n, defer=False):
            w = w_ref[:, pl.ds(c0, n)] if pin else w_ref[:, pl.ds(c0 - j * tn, n)]
            y = jnp.dot(cur["x"][...], w, preferred_element_type=F32)
            if ys:
                ystage[:, :n] = y
                if not defer:
                    scale(dst, c0, n)
            elif ry:
                dst[:, pl.ds(c0, n)] = y
            else:
                dst[:, pl.ds(c0, n)] = (
                    y * cur["xs"][...] * cs_ref[:, pl.ds(c0, n)]
                ).astype(BF16)

        def cs(c):
            return slice(c * chunk, (c + 1) * chunk)

        def epi(src, s, dep=None):
            rd = pl.ds(
                pl.multiple_of(j * er + s * rsub, rsub), rsub
            )  # rows of block i - 1
            re = pl.ds(
                pl.multiple_of(s * rsub, rsub), rsub
            )  # rows of the er-row out block

            def dl(c):
                if ry:
                    d = _bf(src[rd, cs(c)] * xse_ref[re, :] * cs_ref[:, cs(c)])
                else:
                    d = src[rd, cs(c)].astype(F32)
                return d * post_ref[:, cs(c)] if post_ref is not None else d

            ss = None
            for c in range(nc):
                d = dl(c)
                if sv:
                    dscr[:, cs(c)] = d
                v = _rsum(d * d)
                ss = v if ss is None else ss + v
            r1 = jax.lax.rsqrt(ss * (1.0 / H_) + POST_EPS)
            if dep is not None:
                r1 = r1 + 0.0 * dep
            ss = None
            mx = None
            for c in range(nc):
                d = dscr[:, cs(c)] if sv else dl(c)
                x = a_ref[:, cs(c)] * s_ref[re, cs(c)].astype(F32) + b_ref[
                    :, cs(c)
                ] * _bf(d * r1)
                if last:
                    so_ref[re, cs(c)] = x if last_f32 else x.astype(BF16)
                    continue
                so_ref[re, cs(c)] = x
                v = _rsum(x * x)
                ss = v if ss is None else ss + v
                xp = x * pre_ref[:, cs(c)]
                if sv:
                    dscr[:, cs(c)] = xp
                u = _rmax(jnp.abs(xp))
                mx = u if mx is None else jnp.maximum(mx, u)
            if last:
                return None
            r2 = jax.lax.rsqrt(ss * (1.0 / H_) + RMS_EPS)
            sc = jnp.maximum(mx * r2, 1e-30) / 448.0
            g = r2 / sc
            for c in range(nc):
                xp = dscr[:, cs(c)] if sv else so_ref[re, cs(c)] * pre_ref[:, cs(c)]
                if zc:
                    zq[re, cs(c)] = xp * g
                else:
                    q8_ref[re, cs(c)] = (xp * g).astype(FP8)
                if zb is not None:
                    rz = pl.ds(pl.multiple_of((j % R) * er + s * rsub, rsub), rsub)
                    zb[rz, cs(c)] = (xp * r2).astype(BF16)
            qs_ref[re, :] = sc
            return r2 if chain else None

        def router():
            if wr is not None:

                @pl.when(j % R == R - 1)
                def _():
                    lg = jnp.dot(zb[...], wr_ref[...], preferred_element_type=F32)
                    lg_ref[...] = lg
                    if tk:
                        _topk_body(lg, bias_ref[...], TOP_K, id_ref, tw_ref)

        sub_n = tn // nsub

        def both(dst, src):
            if il:

                def body(s, c):
                    if efirst:
                        epi(src, s)
                    dot(dst, pl.multiple_of(j * tn + s * sub_n, sub_n), sub_n)
                    if not efirst:
                        epi(src, s)
                    return c

                jax.lax.fori_loop(0, nsub, body, 0)
            else:
                c0 = pl.multiple_of(j * tn, tn)
                if not efirst:
                    dot(dst, c0, tn, defer=True)
                dep = None
                for s in range(nsub):
                    dep = epi(src, s, dep)
                if efirst:
                    dot(dst, c0, tn, defer=True)
                if ys:
                    scale(dst, c0, tn)
            zcast()
            router()

        def zcast():
            if zc:
                for c in range(nc):
                    q8_ref[:, cs(c)] = zq[:, cs(c)].astype(FP8)

        def epi_all(src):
            for s in range(nsub):
                epi(src, s)
            zcast()
            router()

        if (
            og is not None
        ):  # straight-line branches: the o-gate shares the dot's basic block

            def step(p, first, with_og, with_dot):
                cur["x"], cur["xs"] = abufs[p], asbufs[p]
                if with_og:
                    ogate(1 - p)
                if with_dot:
                    if first:
                        dot(dbufs[0], pl.multiple_of(j * tn, tn), tn)
                    else:
                        both(dbufs[p], dbufs[1 - p])

            pl.when(i == -1)(lambda: step(1, False, True, False))  # (ogate(0) only)
            pl.when(i == 0)(lambda: step(0, True, True, True))
            for p in range(2):
                pl.when((i > 0) & (i < NI - 1) & (i % 2 == p))(
                    lambda p=p: step(p, False, True, True)
                )
                pl.when((i == NI - 1) & (i % 2 == p))(
                    lambda p=p: step(p, False, False, True)
                )
                pl.when((i == NI) & (i % 2 == p))(lambda p=p: epi_all(dbufs[1 - p]))
        else:
            pl.when(i == 0)(lambda: dot(dbufs[0], pl.multiple_of(j * tn, tn), tn))
            for p in range(2):  # block i lands in dbufs[i % 2]
                pl.when((i > 0) & (i < NI) & (i % 2 == p))(
                    lambda p=p: both(dbufs[p], dbufs[1 - p])
                )
                pl.when((i == NI) & (i % 2 == p))(lambda p=p: epi_all(dbufs[1 - p]))

    def ep(
        i, j
    ):  # epilogue row chunk of step (i, j): block i - 1 (step 0 parks on chunk 0)
        return (jnp.maximum(i - 1, 0) * NJ + jnp.where(i <= 0, 0, j), 0)

    sh = (
        (lambda m: lambda g, j, *r: m(g - 1, j, *r))
        if og is not None
        else (lambda m: m)
    )
    blk = pl.BlockSpec((er, H_), sh(ep))
    row = pl.BlockSpec((1, H_), lambda *_: (0, 0))
    wspec = (
        _LSpec(
            (None, Kd, H_),
            lambda i, j, l: (l, 0, 0),
            pipeline_mode=pl.Buffered(buffer_count=1),
        )
        if pin
        else _LSpec(
            (None, Kd, tn),
            sh(
                lambda i, j, l: (
                    l,
                    0,
                    jnp.where(i == NI, NJ - 1, jnp.where(i < 0, 0, j)),
                )
            ),
        )
    )
    if og is not None:
        os_, gate = og
        ob = lambda i, j: jnp.minimum(
            (i + 1) * NJ + j, NI * NJ - 1
        )  # o-gate rows: block i + 1
        in_specs = [
            pl.BlockSpec(
                (1, er, os_[0].shape[2], 2, 128),
                sh(lambda i, j: (0, ob(i, j), 0, 0, 0)),
            )
            for _ in range(n_g)
        ]
        in_specs += [
            pl.BlockSpec((er, Kd), sh(lambda i, j: (ob(i, j), 0))),
            wspec,
            pl.BlockSpec((1, H_), lambda *_: (0, 0)),
            blk,
        ] + [row] * len(rows_in)
        args = [*os_, gate, w_all, colscale.astype(F32), stream] + [
            r.astype(F32) for r in rows_in
        ]
    else:
        in_specs = [
            pl.BlockSpec((tm, Kd), lambda i, j: (jnp.minimum(i, NI - 1), 0)),
            pl.BlockSpec((tm, 1), lambda i, j: (jnp.minimum(i, NI - 1), 0)),
            wspec,
            pl.BlockSpec((1, H_), lambda i, j: (0, 0)),
            blk,
            pl.BlockSpec((er, 1), ep),
        ] + [row] * len(rows_in)
        args = [x8, xs, w_all, colscale.astype(F32), stream, xs] + [
            r.astype(F32) for r in rows_in
        ]
    if wr is not None:
        in_specs.append(
            pl.BlockSpec(
                wr.shape, lambda i, j: (0, 0), pipeline_mode=pl.Buffered(buffer_count=1)
            )
        )
        args.append(wr)
    if tk:
        in_specs.append(pl.BlockSpec((1, E_), lambda i, j: (0, 0)))
        args.append(bias.astype(F32))
    out_shape = [
        jax.ShapeDtypeStruct((T_, H_), F32),
        jax.ShapeDtypeStruct((T_, H_), FP8),
        jax.ShapeDtypeStruct((T_, 1), F32),
    ]
    out_specs = [blk, blk, pl.BlockSpec((er, 1), sh(ep))]
    if last:
        out_shape, out_specs = (
            [jax.ShapeDtypeStruct((T_, H_), F32 if last_f32 else BF16)],
            [blk],
        )
    dt = F32 if ry else BF16
    scratch = [pltpu.VMEM((tm, H_), dt), pltpu.VMEM((tm, H_), dt)]
    if sv:
        scratch.append(pltpu.VMEM((rsub, H_), F32))
    if wr is not None:
        out_shape.append(jax.ShapeDtypeStruct((T_, E_), F32))
        out_specs.append(pl.BlockSpec((rr, E_), sh(lambda i, j: (ep(i, j)[0] // R, 0))))
        if tk:
            out_shape += [
                jax.ShapeDtypeStruct((T_, TOP_K), jnp.int32),
                jax.ShapeDtypeStruct((T_, TOP_K), F32),
            ]
            out_specs += [
                pl.BlockSpec((rr, TOP_K), sh(lambda i, j: (ep(i, j)[0] // R, 0)))
            ] * 2
        scratch.append(pltpu.VMEM((rr, H_), BF16))
    if ys:
        scratch.append(pltpu.VMEM((tm, tn), F32))
    if zc:
        scratch.append(pltpu.VMEM((er, H_), F32))
    if (
        og is not None
    ):  # (last 5 scratch refs) e4m3 rows x2, row scales x2, o-gate f32 piece
        scratch += (
            [pltpu.VMEM((tm, Kd), FP8)] * 2
            + [pltpu.VMEM((tm, 1), F32)] * 2
            + [pltpu.VMEM((osub, Kd), F32)]
        )
    res = _layer_call(
        kernel,
        layer,
        args,
        out_shape=tuple(out_shape),
        grid=(NI + 1 + (og is not None), NJ),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=scratch,
        compiler_params=_cp(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=int((63 if og is None else 63.9) * 2**20),
        ),
        name="pp_dot_res_ws",
    )
    return res[0] if last else res


def _topk_body(logits, bias, k, id_ref, w_ref):
    """In-kernel router top-k of one row block (see _topk_pallas)."""
    E_ = logits.shape[1]
    sc = jax.nn.sigmoid(logits * ROUTER_MULT)
    kv = sc + bias
    iota = jax.lax.broadcasted_iota(jnp.int32, kv.shape, 1)
    lane = jax.lax.broadcasted_iota(jnp.int32, (kv.shape[0], k), 1)
    ids = jnp.zeros((kv.shape[0], k), jnp.int32)
    tsc = jnp.zeros((kv.shape[0], k), F32)
    for j in range(k):
        m = jnp.max(kv, axis=1, keepdims=True)
        idx = jnp.min(jnp.where(kv == m, iota, E_), axis=1, keepdims=True)
        hit = iota == idx
        v = jnp.sum(jnp.where(hit, sc, 0.0), axis=1, keepdims=True)
        ids = jnp.where(lane == j, idx, ids)
        tsc = jnp.where(lane == j, v, tsc)
        kv = jnp.where(hit, -jnp.inf, kv)
    id_ref[...] = ids
    w_ref[...] = tsc / (jnp.sum(tsc, axis=1, keepdims=True) + 1e-15)


def _pre_quant_pallas(stream, w, rblk=256):
    """(e4m3 [T, H], f32 [T, 1]) = _fp8_rows(_rms(stream) * w) in one pass over stream."""

    T_, H_ = stream.shape

    def kernel(x_ref, w_ref, o_ref, s_ref):
        x = x_ref[...].astype(F32)  # (gl bit 4: bf16 emb rows, exact)
        ms = jnp.mean(x * x, axis=-1, keepdims=True)
        xn = x * jax.lax.rsqrt(ms + RMS_EPS) * w_ref[...]
        s = jnp.maximum(jnp.max(jnp.abs(xn), axis=1, keepdims=True), 1e-30) / 448.0
        o_ref[...] = (xn / s).astype(FP8)
        s_ref[...] = s

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((T_, H_), FP8),
            jax.ShapeDtypeStruct((T_, 1), F32),
        ),
        grid=(T_ // rblk,),
        in_specs=[
            pl.BlockSpec((rblk, H_), lambda i: (i, 0)),
            pl.BlockSpec((1, H_), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((rblk, H_), lambda i: (i, 0)),
            pl.BlockSpec((rblk, 1), lambda i: (i, 0)),
        ),
        compiler_params=_cp(
            dimension_semantics=("parallel",), vmem_limit_bytes=56 * 1024 * 1024
        ),
        name="pp_pre_quant",
    )(stream, w)


def rope_tables(cs):
    """[T, 256] f32: lane-expanded cos | signed sin for the in-kernel interleaved rope
    (lane 2i: cos_i, -sin_i; lane 2i + 1: cos_i, sin_i; two heads per 128 lanes)."""
    c, s = cs[:, : HEAD_DIM // 2], cs[:, HEAD_DIM // 2 : HEAD_DIM]
    c2 = jnp.repeat(c, 2, axis=1)
    s2 = jnp.stack([-s, s], axis=-1).reshape(cs.shape[0], HEAD_DIM)
    return jnp.concatenate([c2, c2, s2, s2], axis=1)


def _qkvg_pallas(
    x8,
    xs,
    w_all,
    sm_all,
    layer,
    rope2,
    *,
    use_rope,
    tm=1024,
    tn=512,
    sub=256,
    kv_direct=False,
    kc=0,
    ncol=0,
    defer=False,
    ilv=0,
    mat=False,
    erc=0,
    xp=0,
    one=False,
    perm=False,
    kvx=0,
    q3=False,
    qd=False,
):
    """The qkvg dot of stacked-weight layer `layer` with its epilogue. -> (q per kv-head group:
    8 x bf16 [2, T, 4, 2, 128] in the RPA's layout (head 2a + p at [a, p, :64]); gate bf16
    [T, QD]; e4m3 k, v [T, KVD]). q = rope(head_rms(y_q)) * SCALE_Q, k = rope(head_rms(y_k)),
    y = dot * xs * colscale (f32); head sums of squares on the MXU from bf16 squares.
    Grid (column tile j, row tile i), i inner: the weight tile stays in VMEM. q tiles go out by
    manual double-buffered DMA; gate / k / v blocks keep their index outside their own j range,
    so only written blocks are flushed."""

    T_, Kd = x8.shape
    NI = T_ // tm
    nq, ng, nk = QD // tn, QD // tn, KVD // tn  # 16, 16, 2
    j_gate, j_k, j_v = nq, nq + ng, nq + ng + nk
    NJ = j_v + nk
    gq_ = Q_HEADS // KV_HEADS
    kpt = tn // (gq_ * HEAD_DIM)  # kv heads per q tile (1 or KV_GROUP)
    words_per_tok = gq_ // 2
    assert kpt in (1, KV_GROUP) and nq * kpt == KV_HEADS

    def pinned(j, i, lo, hi):
        return jnp.where(j < lo, 0, jnp.where(j >= hi, NI - 1, i))

    if xp:  # q sub-block 1's epilogue runs in the next grid step, under its first dot
        assert (
            tm == 2 * sub
            and kv_direct
            and kpt == KV_GROUP
            and not (kc or ilv or mat or erc)
        )
    assert not kvx or (xp and one and nk == 1)
    assert not qd or (xp and one and not q3)

    def kernel(*refs):
        x_ref, xs_ref, w_ref, sm_ref = refs[:4]
        rope_ref = refs[4] if use_rope else None
        rest = refs[5 if use_rope else 4 :]
        rope_p = None
        if xp:
            if use_rope:
                rope_p, rest = rest[0], rest[1:]
            if one:
                ys0, ys1, rest = None, rest[-1], rest[:-1]
            else:
                ys0, ys1, rest = rest[-2], rest[-1], rest[:-2]
        q_refs = rest[:N_KV_GROUPS]
        ysc = rest[-1] if mat or erc else None
        rest = rest[:-1] if mat or erc else rest
        if kv_direct:
            gate_ref, kvn_ref, qbuf, sem, kvbuf, kvsem = rest[N_KV_GROUPS:]
        else:
            gate_ref, k_ref, v_ref, qbuf, sem = rest[N_KV_GROUPS:]
        j, i = pl.program_id(0), pl.program_id(1)
        lane = jax.lax.broadcasted_iota(jnp.int32, (sub, 128), 1)
        rr = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0) // HEAD_DIM
        cc = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1) // HEAD_DIM
        bd = (rr == cc).astype(
            BF16
        )  # block-diagonal ones: per-head lane sums on the MXU

        def dot_rows(r0, n):
            if not kc:
                y = jnp.dot(
                    x_ref[pl.ds(r0, n), :], w_ref[...], preferred_element_type=F32
                )
            else:  # explicit K chunks / column accumulators (sptp xag_qkvg's kdot)
                nc = ncol or tn
                cols = []
                for n0 in range(0, tn, nc):
                    acc = None
                    for k0 in range(0, Kd, kc):
                        part = jnp.dot(
                            x_ref[pl.ds(r0, n), k0 : k0 + kc],
                            w_ref[k0 : k0 + kc, n0 : n0 + nc],
                            preferred_element_type=F32,
                        )
                        acc = part if acc is None else acc + part
                    cols.append(acc)
                y = cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=1)
            return y * xs_ref[pl.ds(r0, n), :] * sm_ref[S_WQKVG : S_WQKVG + 1, :]

        def dot_cols(r0, n, c0, nc):
            y = jnp.dot(
                x_ref[pl.ds(r0, n), :],
                w_ref[:, c0 : c0 + nc],
                preferred_element_type=F32,
            )
            return (
                y
                * xs_ref[pl.ds(r0, n), :]
                * sm_ref[S_WQKVG : S_WQKVG + 1, c0 : c0 + nc]
            )

        def head_norm(y, scale, r0):
            outs_ = []
            for c in range(y.shape[1] // 128):
                x = y[:, c * 128 : (c + 1) * 128]
                ss = jnp.dot((x * x).astype(BF16), bd, preferred_element_type=F32)
                x = x * (jax.lax.rsqrt(ss * (1.0 / HEAD_DIM) + RMS_EPS) * scale)
                if use_rope:
                    even = (lane % 2) == 0
                    sw = jnp.where(even, pltpu.roll(x, 127, 1), pltpu.roll(x, 1, 1))
                    x = (
                        x * rope_ref[pl.ds(r0, sub), :128]
                        + sw * rope_ref[pl.ds(r0, sub), 128:]
                    )
                outs_.append(x)
            return outs_

        def q_dma(slot, g, h, row0):
            if kpt == 1:
                return pltpu.make_async_copy(
                    qbuf.at[slot, 0], q_refs[g].at[h, pl.ds(row0, tm)], sem.at[slot]
                )
            return pltpu.make_async_copy(
                qbuf.at[slot], q_refs[g].at[:, pl.ds(row0, tm)], sem.at[slot]
            )

        def q_piece(src, r0, c0, slot, row_base, rope_r):
            x = src[pl.ds(r0, xp), c0 : c0 + 128]
            ss = jnp.dot((x * x).astype(BF16), bd, preferred_element_type=F32)
            x = x * (jax.lax.rsqrt(ss * (1.0 / HEAD_DIM) + RMS_EPS) * SCALE_Q)
            ln = jax.lax.broadcasted_iota(jnp.int32, (xp, 128), 1)
            if use_rope:
                if perm:  # pair swap as one lane gather (same values as the two rolls + select)
                    sw = jnp.take_along_axis(
                        x, ln ^ 1, axis=1, mode="promise_in_bounds"
                    )
                else:
                    sw = jnp.where(
                        ln % 2 == 0, pltpu.roll(x, 127, 1), pltpu.roll(x, 1, 1)
                    )
                x = x * rope_r[pl.ds(r0, xp), :128] + sw * rope_r[pl.ds(r0, xp), 128:]
            kk, a = divmod(c0 // 128, words_per_tok)
            u = jax.lax.bitcast_convert_type(x.astype(BF16).astype(F32), jnp.uint32)
            wd = jnp.where(
                ln < HEAD_DIM, (u >> 16) | pltpu.roll(u, 64, 1), jnp.uint32(0)
            )
            view = (
                qbuf.at[slot, kk].bitcast(jnp.uint32).reshape(tm * words_per_tok, 128)
            )
            view[
                pl.ds((row_base + r0) * words_per_tok + a, xp, stride=words_per_tok)
            ] = wd

        def q_epi(src, slot, row_base, rope_r):
            for c0 in range(0, tn, 128):
                for r0 in range(0, sub, xp):
                    q_piece(src, r0, c0, slot, row_base, rope_r)

        def q_half_dma(
            slot, half, g, row0
        ):  # rows [half * sub, half * sub + sub) of a q tile
            return pltpu.make_async_copy(
                qbuf.at[slot, :, pl.ds(half * sub, sub)],
                q_refs[g].at[:, pl.ds(row0 + half * sub, sub)],
                sem.at[2 * slot + half],
            )

        def q_start3(s):  # the whole q tile of step s - 1
            jp, ip = (s - 1) // NI, (s - 1) % NI
            for g in range(N_KV_GROUPS):

                @pl.when(jnp.logical_and(s >= 1, jp == g))
                def _(g=g):
                    q_dma((s + 2) % 3, g, 0, pl.multiple_of(ip * tm, tm)).start()

        def q_start(s, half):  # half 0 of step s, half 1 of step s - 1
            sp = s - half
            jp, ip = sp // NI, sp % NI
            for g in range(N_KV_GROUPS):

                @pl.when(jnp.logical_and(sp >= 0, jp == g))
                def _(g=g):
                    q_half_dma(sp % 2, half, g, pl.multiple_of(ip * tm, tm)).start()

        if xp:
            rope_c = (
                (rope_ref.at[pl.ds(0, sub)], rope_ref.at[pl.ds(sub, sub)])
                if use_rope
                else (None, None)
            )
            if one:
                ys0 = ys1

            # each half goes out by its own DMA, started at the end of the step that finished it
            # and waited a whole step later
            @pl.when(j < j_gate)
            def _():
                s = j * NI + i
                slot = s % 2

                if q3:  # three q tiles: step s fills s % 3 (half 0) and s - 1's (half 1); s - 1's
                    # whole tile goes out at the end of step s, waited two steps later
                    slot = s % 3
                    pslot = (s + 2) % 3

                    @pl.when(s >= 3)
                    def _():
                        q_dma(slot, 0, 0, 0).wait()
                else:
                    pslot = 1 - slot

                    @pl.when(s >= 2)
                    def _():
                        q_half_dma(slot, 0, 0, 0).wait()

                    @pl.when(s >= 3)
                    def _():
                        q_half_dma(1 - slot, 1, 0, 0).wait()

                if one:  # one buffer: each epilogue's loads precede the next dot's stores (WAR),
                    # which pins it under that dot in the scheduler
                    q_epi(
                        ys1, pslot, sub, rope_p
                    )  # step s - 1 (garbage at s = 0, never sent)
                    ys1[...] = dot_rows(0, sub)
                    q_epi(ys1, slot, 0, rope_c[0])
                    ys1[...] = dot_rows(sub, sub)
                else:
                    ys0[...] = dot_rows(0, sub)
                    q_epi(
                        ys1, pslot, sub, rope_p
                    )  # step s - 1 (garbage at s = 0, never sent)
                    ys1[...] = dot_rows(sub, sub)
                    q_epi(ys0, slot, 0, rope_c[0])
                if q3:
                    q_start3(s)
                else:
                    q_start(s, 0)
                    q_start(s, 1)
                if (
                    qd
                ):  # the last q step finishes its own sub-block 1 (no extra gate body)

                    @pl.when(s == NI * nq - 1)
                    def _():
                        q_half_dma(slot, 1, 0, 0).wait()
                        q_epi(ys1, slot, sub, rope_c[1])
                        q_half_dma(slot, 1, N_KV_GROUPS - 1, (NI - 1) * tm).start()

            @(pl.when(jnp.logical_and(j == j_gate, i == 0)) if qd else (lambda f: f))
            def _():
                for slot_ in range(2):
                    for half in range(2):
                        q_half_dma(slot_, half, 0, 0).wait()

            @(
                pl.when(jnp.logical_and(j == j_gate, i == 0))
                if not qd
                else (lambda f: f)
            )
            def _():
                if not q3:
                    q_half_dma(1, 1, 0, 0).wait()
                gate_ref[pl.ds(0, sub), :] = dot_rows(0, sub).astype(BF16)
                q_epi(ys1, (NI * nq - 1) % 3 if q3 else 1, sub, rope_p)
                gate_ref[pl.ds(sub, sub), :] = dot_rows(sub, sub).astype(BF16)
                if q3:
                    q_start3(j * NI + i)
                else:
                    q_start(j * NI + i, 1)

            @(
                pl.when(jnp.logical_and(j == j_gate, i == 1))
                if not qd
                else (lambda f: f)
            )
            def _():
                if q3:
                    for slot_ in range(3):
                        q_dma(slot_, 0, 0, 0).wait()
                else:
                    for slot_ in range(2):
                        for half in range(2):
                            q_half_dma(slot_, half, 0, 0).wait()

        # row sub-blocks in one basic block: sub-block r's epilogue overlaps r + 1's dot
        @(pl.when(j < j_gate) if not xp else (lambda f: f))
        def _():
            s = j * NI + i
            slot = s % 2

            @pl.when(s >= 2)
            def _():
                q_dma(slot, 0, 0, 0).wait()

            views = [
                qbuf.at[slot, kk].bitcast(jnp.uint32).reshape(tm * words_per_tok, 128)
                for kk in range(kpt)
            ]
            pending = []
            if erc:  # column-chunk dots over all tm rows into VMEM; chunk n's epilogue runs in
                # erc-row pieces (few vregs live, no spills) emitted after chunk n + 1's dot
                def piece(r0, c0):
                    x = ysc[pl.ds(r0, erc), c0 : c0 + 128]
                    ss = jnp.dot((x * x).astype(BF16), bd, preferred_element_type=F32)
                    x = x * (jax.lax.rsqrt(ss * (1.0 / HEAD_DIM) + RMS_EPS) * SCALE_Q)
                    if use_rope:
                        ln = jax.lax.broadcasted_iota(jnp.int32, (erc, 128), 1)
                        sw = jnp.where(
                            ln % 2 == 0, pltpu.roll(x, 127, 1), pltpu.roll(x, 1, 1)
                        )
                        x = (
                            x * rope_ref[pl.ds(r0, erc), :128]
                            + sw * rope_ref[pl.ds(r0, erc), 128:]
                        )
                    kk, a = divmod(c0 // 128, words_per_tok)
                    u = jax.lax.bitcast_convert_type(
                        x.astype(BF16).astype(F32), jnp.uint32
                    )
                    ln = jax.lax.broadcasted_iota(jnp.int32, (erc, 128), 1)
                    wd = jnp.where(
                        ln < HEAD_DIM, (u >> 16) | pltpu.roll(u, 64, 1), jnp.uint32(0)
                    )
                    views[kk][
                        pl.ds(r0 * words_per_tok + a, erc, stride=words_per_tok)
                    ] = wd

                def epi_chunk(c0):
                    for r0 in range(0, tm, erc):
                        for p0 in range(c0, c0 + ilv, 128):
                            piece(r0, p0)

                for n_, c0 in enumerate(range(0, tn, ilv)):
                    ysc[:, c0 : c0 + ilv] = dot_cols(0, tm, c0, ilv)
                    if n_:
                        epi_chunk(c0 - ilv)
                epi_chunk(tn - ilv)
            if mat:  # each sub-block's dot lands in VMEM (its MXU results popped at once), and
                # sub-block r's epilogue is emitted after sub-block r + 1's dot
                def q_epi_rows(r0):
                    y = ysc[pl.ds(r0, sub), :]
                    for c, x in enumerate(head_norm(y, SCALE_Q, r0)):
                        kk, a = divmod(c, words_per_tok)
                        u = jax.lax.bitcast_convert_type(
                            x.astype(BF16).astype(F32), jnp.uint32
                        )
                        wd = jnp.where(
                            lane < HEAD_DIM,
                            (u >> 16) | pltpu.roll(u, 64, 1),
                            jnp.uint32(0),
                        )
                        views[kk][
                            pl.ds(r0 * words_per_tok + a, sub, stride=words_per_tok)
                        ] = wd

                for r in range(tm // sub):
                    ysc[pl.ds(r * sub, sub), :] = dot_rows(r * sub, sub)
                    if r:
                        q_epi_rows((r - 1) * sub)
                q_epi_rows(tm - sub)
            if (
                ilv and not erc
            ):  # column chunks: chunk n's epilogue is emitted next to chunk n + 1's dot

                def q_epi(r0, c0, y):
                    for p_, x in enumerate(head_norm(y, SCALE_Q, r0)):
                        kk, a = divmod(c0 // 128 + p_, words_per_tok)
                        u = jax.lax.bitcast_convert_type(
                            x.astype(BF16).astype(F32), jnp.uint32
                        )
                        wd = jnp.where(
                            lane < HEAD_DIM,
                            (u >> 16) | pltpu.roll(u, 64, 1),
                            jnp.uint32(0),
                        )
                        views[kk][
                            pl.ds(r0 * words_per_tok + a, sub, stride=words_per_tok)
                        ] = wd

                prev = None
                for r in range(tm // sub):
                    for c0 in range(0, tn, ilv):
                        y = dot_cols(r * sub, sub, c0, ilv)
                        if prev is not None:
                            q_epi(*prev)
                        prev = (r * sub, c0, y)
                q_epi(*prev)
            for r in range(0 if ilv or mat or erc else tm // sub):
                r0 = r * sub
                for c, x in enumerate(head_norm(dot_rows(r0, sub), SCALE_Q, r0)):
                    # heads (2a, 2a + 1) of kv head kk -> u32 (low, high) at lanes 0..63
                    kk, a = divmod(c, words_per_tok)
                    u = jax.lax.bitcast_convert_type(
                        x.astype(BF16).astype(F32), jnp.uint32
                    )
                    wd = jnp.where(
                        lane < HEAD_DIM, (u >> 16) | pltpu.roll(u, 64, 1), jnp.uint32(0)
                    )
                    pending.append((kk, r0 * words_per_tok + a, wd))
                if (
                    not defer
                ):  # defer: every store after every dot (no store-load ordering)
                    for kk, row, wd in pending:
                        views[kk][pl.ds(row, sub, stride=words_per_tok)] = wd
                    pending = []
            for kk, row, wd in pending:
                views[kk][pl.ds(row, sub, stride=words_per_tok)] = wd
            gpt = KV_GROUP // kpt  # q tiles per group
            for g in range(N_KV_GROUPS):

                @pl.when(j // gpt == g)
                def _(g=g):
                    q_dma(slot, g, j % gpt, pl.multiple_of(i * tm, tm)).start()

        @(pl.when(jnp.logical_and(j == j_gate, i == 0)) if not xp else (lambda f: f))
        def _():
            q_dma(0, 0, 0, 0).wait()
            q_dma(1, 0, 0, 0).wait()

        gate_plain = jnp.logical_and(j >= j_gate, j < j_k)
        if xp and not qd:
            gate_plain = jnp.logical_and(
                gate_plain, jnp.logical_or(j != j_gate, i != 0)
            )

        @pl.when(gate_plain)
        def _():
            gate_ref[...] = dot_rows(0, tm).astype(BF16)

        if not kv_direct:

            @pl.when(jnp.logical_and(j >= j_k, j < j_v))
            def _():
                for r in range(tm // sub):
                    r0 = r * sub
                    k_ref[pl.ds(r0, sub), :] = jnp.concatenate(
                        head_norm(dot_rows(r0, sub), 1.0, r0), axis=1
                    ).astype(FP8)

            @pl.when(j >= j_v)
            def _():
                v_ref[...] = dot_rows(0, tm).astype(FP8)
        else:
            # k / v rows straight into the RPA's new-KV layout: u32 [group, 2 Hkv, D / 4, T]
            # (word = 4 consecutive head-dim bytes of one token), one DMA per kv head
            hpk = tn // HEAD_DIM  # kv heads per tile
            d4 = HEAD_DIM // SAL_PACK

            def kv_dma(slot, hh, jj, is_v, row0):
                head = jj * hpk + hh
                return pltpu.make_async_copy(
                    kvbuf.at[slot, pl.ds(hh * d4, d4)],
                    kvn_ref.at[
                        head // KV_GROUP,
                        2 * (head % KV_GROUP) + is_v,
                        :,
                        pl.ds(row0, tm),
                    ],
                    kvsem.at[slot],
                )

            def kv_step(is_v):
                jj = j - (j_v if is_v else j_k)
                s = jj * NI + i + (nk * NI if is_v else 0)
                slot = s % 2

                @pl.when(s >= 2)
                def _():
                    for hh in range(hpk):
                        kv_dma(slot, hh, 0, 0, 0).wait()

                for r in range(tm // sub):
                    r0 = r * sub
                    y = dot_rows(r0, sub)
                    if not is_v:
                        y = jnp.concatenate(head_norm(y, 1.0, r0), axis=1)
                    words = pltpu.bitcast(y.T.astype(FP8), jnp.uint32)  # [tn / 4, sub]
                    kvbuf[slot, :, pl.ds(r0, sub)] = words
                for hh in range(hpk):
                    kv_dma(slot, hh, jj, is_v, pl.multiple_of(i * tm, tm)).start()

            if kvx:  # k / v sub-block 1's epilogue runs in the next step of the same kind (one
                # buffer, as the q tiles); each half goes out by its own DMAs (sem 2 slot + half)
                def kvh_dma(slot, half, hh, is_v, row0):
                    return pltpu.make_async_copy(
                        kvbuf.at[slot, pl.ds(hh * d4, d4), pl.ds(half * sub, sub)],
                        kvn_ref.at[
                            hh // KV_GROUP,
                            2 * (hh % KV_GROUP) + is_v,
                            :,
                            pl.ds(row0 + half * sub, sub),
                        ],
                        kvsem.at[2 * slot + half],
                    )

                def kvh_all(slot, half, is_v, row0, start):
                    for hh in range(hpk):
                        d = kvh_dma(slot, half, hh, is_v, row0)
                        d.start() if start else d.wait()

                def kv_piece(src, r0, slot, half, rope_r, is_v):
                    y = src[pl.ds(r0, kvx), :]
                    if not is_v:
                        ln = jax.lax.broadcasted_iota(jnp.int32, (kvx, 128), 1)
                        parts = []
                        for c in range(tn // 128):
                            x = y[:, c * 128 : (c + 1) * 128]
                            ss = jnp.dot(
                                (x * x).astype(BF16), bd, preferred_element_type=F32
                            )
                            x = x * (
                                jax.lax.rsqrt(ss * (1.0 / HEAD_DIM) + RMS_EPS) * 1.0
                            )
                            if use_rope:
                                sw = jnp.where(
                                    ln % 2 == 0,
                                    pltpu.roll(x, 127, 1),
                                    pltpu.roll(x, 1, 1),
                                )
                                x = (
                                    x * rope_r[pl.ds(r0, kvx), :128]
                                    + sw * rope_r[pl.ds(r0, kvx), 128:]
                                )
                            parts.append(x)
                        y = jnp.concatenate(parts, axis=1)
                    kvbuf[slot, :, pl.ds(half * sub + r0, kvx)] = pltpu.bitcast(
                        y.T.astype(FP8), jnp.uint32
                    )

                def kv_epi(src, slot, half, rope_r, is_v):
                    for r0 in range(0, sub, kvx):
                        kv_piece(src, r0, slot, half, rope_r, is_v)

                rope_c2 = (
                    (rope_ref.at[pl.ds(0, sub)], rope_ref.at[pl.ds(sub, sub)])
                    if use_rope
                    else (None, None)
                )
                yk = ys1

                def kvx_step(is_v):
                    sp = i + (NI if is_v else 0)  # 0..2 NI - 1 over the k then v steps
                    slot = sp % 2
                    row0 = pl.multiple_of(i * tm, tm)
                    rowp = pl.multiple_of(jnp.maximum(i - 1, 0) * tm, tm)

                    @pl.when(sp >= 2)
                    def _():
                        kvh_all(slot, 0, 0, 0, False)

                    # pending half 1 on 1 - slot: step sp - 2's, or the k drain's at v step 0
                    h1_pending = jnp.logical_and(sp >= 3, sp != NI + 2)
                    if is_v:
                        h1_pending = jnp.logical_or(h1_pending, i == 0)

                    @pl.when(h1_pending)
                    def _():
                        kvh_all(1 - slot, 1, 0, 0, False)

                    kv_epi(
                        yk, 1 - slot, 1, rope_p, is_v
                    )  # step sp - 1 (garbage at i = 0)
                    yk[...] = dot_rows(0, sub)
                    kv_epi(yk, slot, 0, rope_c2[0], is_v)
                    yk[...] = dot_rows(sub, sub)
                    kvh_all(slot, 0, is_v, row0, True)

                    @pl.when(i >= 1)
                    def _():
                        kvh_all(1 - slot, 1, is_v, rowp, True)

                    @pl.when(
                        i == NI - 1
                    )  # drain: sub-block 1 of the last step of this kind
                    def _():
                        if (
                            NI >= 3
                        ):  # half 1 of step sp - 2 (started by step sp - 1 only if i >= 2)
                            kvh_all(slot, 1, 0, 0, False)
                        kv_epi(yk, slot, 1, rope_c2[1], is_v)
                        kvh_all(slot, 1, is_v, row0, True)

                @pl.when(jnp.logical_and(j >= j_k, j < j_v))
                def _():
                    kvx_step(0)

                @pl.when(j >= j_v)
                def _():
                    kvx_step(1)

                @pl.when(jnp.logical_and(j == NJ - 1, i == NI - 1))
                def _():
                    for slot in range(2):
                        for half in range(2):
                            if not (
                                NI == 1 and (slot, half) == (0, 1)
                            ):  # waited at v step 0
                                kvh_all(slot, half, 0, 0, False)
            else:

                @pl.when(jnp.logical_and(j >= j_k, j < j_v))
                def _():
                    kv_step(0)

                @pl.when(j >= j_v)
                def _():
                    kv_step(1)

                @pl.when(jnp.logical_and(j == NJ - 1, i == NI - 1))
                def _():
                    for slot in range(2):
                        for hh in range(hpk):
                            kv_dma(slot, hh, 0, 0, 0).wait()

    in_specs = [
        pl.BlockSpec((tm, Kd), lambda j, i: (i, 0)),
        pl.BlockSpec((tm, 1), lambda j, i: (i, 0)),
        _LSpec((None, Kd, tn), lambda j, i, l: (l, 0, j)),
        _LSpec((None, SMALL_ROWS, tn), lambda j, i, l: (l, 0, j)),
    ]
    args = [x8, xs, w_all, sm_all]
    if use_rope:
        in_specs.append(pl.BlockSpec((tm, 256), lambda j, i: (i, 0)))
        args.append(rope2)
        if xp:  # rows of the previous step's sub-block 1
            in_specs.append(
                pl.BlockSpec((sub, 256), lambda j, i: (((i + NI - 1) % NI) * 2 + 1, 0))
            )
            args.append(rope2)
    gate_spec = pl.BlockSpec(
        (tm, tn),
        lambda j, i: (pinned(j, i, j_gate, j_k), jnp.clip(j - j_gate, 0, ng - 1)),
    )
    q_shapes = [
        jax.ShapeDtypeStruct((KV_GROUP, T_, words_per_tok, 2, 128), BF16)
    ] * N_KV_GROUPS
    scratch = [
        pltpu.VMEM((3 if q3 else 2, kpt, tm, words_per_tok, 2, 128), BF16),
        pltpu.SemaphoreType.DMA((4 if xp else 2,)),
    ]
    if kv_direct:
        out_specs = (
            *[pl.BlockSpec(memory_space=pltpu.HBM)] * N_KV_GROUPS,
            gate_spec,
            pl.BlockSpec(memory_space=pltpu.HBM),
        )
        out_shape = (
            *q_shapes,
            jax.ShapeDtypeStruct((T_, QD), BF16),
            jax.ShapeDtypeStruct(
                (N_KV_GROUPS, 2 * KV_GROUP, HEAD_DIM // SAL_PACK, T_), jnp.uint32
            ),
        )
        scratch += [
            pltpu.VMEM((2, tn // SAL_PACK, tm), jnp.uint32),
            pltpu.SemaphoreType.DMA((4 if kvx else 2,)),
        ]
    else:
        out_specs = (
            *[pl.BlockSpec(memory_space=pltpu.HBM)] * N_KV_GROUPS,
            gate_spec,
            pl.BlockSpec(
                (tm, tn),
                lambda j, i: (pinned(j, i, j_k, j_v), jnp.clip(j - j_k, 0, nk - 1)),
            ),
            pl.BlockSpec(
                (tm, tn),
                lambda j, i: (pinned(j, i, j_v, NJ), jnp.clip(j - j_v, 0, nk - 1)),
            ),
        )
        out_shape = (
            *q_shapes,
            jax.ShapeDtypeStruct((T_, QD), BF16),
            jax.ShapeDtypeStruct((T_, KVD), FP8),
            jax.ShapeDtypeStruct((T_, KVD), FP8),
        )
    if mat or erc:
        scratch.append(pltpu.VMEM((tm, tn), F32))
    if xp:
        scratch += [pltpu.VMEM((sub, tn), F32)] * (1 if one else 2)
    res = _layer_call(
        kernel,
        layer,
        args,
        out_shape=out_shape,
        grid=(NJ, NI),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=_cp(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=(64 if kvx or q3 else 60) * 1024 * 1024,
        ),
        name="pp_qkvg_fused"
        + (f"_xp{xp}" if xp else "")
        + ("o" if one else "")
        + ("p" if perm else "")
        + (f"k{kvx}" if kvx else "")
        + ("t" if q3 else "")
        + ("d" if qd else ""),
    )
    if kv_direct:  # -> (qs, gate, new-KV operands)
        kvn = [
            jax.lax.bitcast_convert_type(res[N_KV_GROUPS + 1][g], FP8).swapaxes(-1, -2)
            for g in range(N_KV_GROUPS)
        ]
        return list(res[:N_KV_GROUPS]), res[N_KV_GROUPS], kvn
    return (
        list(res[:N_KV_GROUPS]),
        res[N_KV_GROUPS],
        res[N_KV_GROUPS + 1],
        res[N_KV_GROUPS + 2],
    )


def _ogate_pallas(os_, gate, tm=256, sub=0, unroll=1):
    """(e4m3 a [T, QD], f32 [T, 1]) = _fp8_rows(o * sigmoid(gate)) straight from the RPA's
    token-major outputs (transposed_out_tok: o_g[0] u32 row (t, r) holds heads (4r, 4r + 1)
    in the low halves and (4r + 2, 4r + 3) in the high halves of the group's 16 heads)."""

    T_ = gate.shape[0]
    n_g = len(os_)
    gh = KV_GROUP * Q_HEADS // KV_HEADS  # 16 heads per group
    rows = gh // 4  # u32 rows per token

    def kernel_sub(*refs):  # sub-row pieces: ~4 live vregs per operand, no spills
        o_refs, (g_ref, a_ref, s_ref, scr) = refs[:n_g], refs[n_g:]
        views = [
            o_refs[g].bitcast(jnp.uint32).reshape(tm * rows, 128) for g in range(n_g)
        ]

        def piece(p, carry):
            t0 = pl.multiple_of(p * sub, sub)
            ts = pl.ds(t0, sub)
            m = jnp.zeros((sub, 128), F32)
            for g in range(n_g):
                for r in range(rows):
                    wd = views[g][pl.ds(t0 * rows + r, sub, stride=rows)]
                    for half, bits in ((0, wd << 16), (1, wd & jnp.uint32(0xFFFF0000))):
                        c0 = (g * gh + 4 * r + 2 * half) * HEAD_DIM
                        gt = g_ref[ts, c0 : c0 + 128].astype(F32)
                        a = jax.lax.bitcast_convert_type(bits, F32) * (
                            1.0 / (1.0 + jnp.exp(-gt))
                        )
                        scr[ts, c0 : c0 + 128] = a
                        m = jnp.maximum(m, jnp.abs(a))
            sc = jnp.maximum(jnp.max(m, axis=1, keepdims=True), 1e-30) / 448.0
            for c in range(QD // 512):
                cs = slice(c * 512, (c + 1) * 512)
                a_ref[ts, cs] = (scr[ts, cs] / sc).astype(FP8)
            s_ref[ts, :] = sc
            return carry

        jax.lax.fori_loop(0, tm // sub, piece, 0, unroll=unroll)

    def kernel(*refs):
        if sub:
            return kernel_sub(*refs)
        o_refs, (g_ref, a_ref, s_ref, scr) = refs[:n_g], refs[n_g:]
        m = jnp.zeros((tm, 128), F32)
        for g in range(n_g):
            view = o_refs[g].bitcast(jnp.uint32).reshape(tm * rows, 128)
            for r in range(rows):
                wd = view[pl.ds(r, tm, stride=rows)]
                for half, bits in ((0, wd << 16), (1, wd & jnp.uint32(0xFFFF0000))):
                    c0 = (g * gh + 4 * r + 2 * half) * HEAD_DIM
                    gt = g_ref[:, c0 : c0 + 128].astype(F32)
                    a = jax.lax.bitcast_convert_type(bits, F32) * (
                        1.0 / (1.0 + jnp.exp(-gt))
                    )
                    scr[:, c0 : c0 + 128] = a
                    m = jnp.maximum(m, jnp.abs(a))
        s = jnp.maximum(jnp.max(m, axis=1, keepdims=True), 1e-30) / 448.0
        a_ref[...] = (scr[...] / s).astype(FP8)
        s_ref[...] = s

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((T_, QD), FP8),
            jax.ShapeDtypeStruct((T_, 1), F32),
        ),
        grid=(T_ // tm,),
        in_specs=[
            pl.BlockSpec((1, tm, os_[0].shape[2], 2, 128), lambda i: (0, i, 0, 0, 0))
            for _ in range(n_g)
        ]
        + [pl.BlockSpec((tm, QD), lambda i: (i, 0))],
        out_specs=(
            pl.BlockSpec((tm, QD), lambda i: (i, 0)),
            pl.BlockSpec((tm, 1), lambda i: (i, 0)),
        ),
        scratch_shapes=[pltpu.VMEM((tm, QD), F32)],
        compiler_params=_cp(
            dimension_semantics=("parallel",), vmem_limit_bytes=56 * 1024 * 1024
        ),
        name="pp_ogate_fused",
    )(*os_, gate)


def _cp_pack(a):
    """bf16 [rows, 256] -> (even, odd) u32 [rows / 2, 128]: rows 2s / 2s + 1, word l = bf16 bits of
    col l | col 128 + l << 16 (a packed bf16 word holds rows 2s, 2s + 1 of one column)."""

    ua = pltpu.bitcast(a[:, :128], jnp.uint32)
    ub = pltpu.bitcast(a[:, 128:], jnp.uint32)
    lo, hi = jnp.uint32(0xFFFF), jnp.uint32(0xFFFF0000)
    return (ua & lo) | (ub << 16), (ua >> 16) | (ub & hi)
