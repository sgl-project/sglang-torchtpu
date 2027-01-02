# SPDX-License-Identifier: Apache-2.0
"""Fused mHC (manifold-constrained hyper-connection) site kernel.

One Pallas call per mHC site replaces the torch reference's ~80 small XLA ops:
the previous sublayer's hc_post (stream remix) and the next sublayer's hc_pre
(RMS-scaled 4*d -> 24 projection, sigmoid gates, softmax plus Sinkhorn on the
4x4 mix, stream collapse). Gate and Sinkhorn math follows sglang-jax
sgl_jax/srt/kernels/mhc/mhc.py (63584e276f4b); the post/pre seam follows
tpu-inference kernels/experimental/deepseek_v4/mhc/fused_post_pre_kernel.py.

Layouts: streams are [T, hc * d] bf16 (stream-major), post is [T, hc] f32 and
comb is [T, hc * hc] f32 row-major in (i, j), matching
y[t, j] = post[t, j] * x[t] + sum_i comb[t, i, j] * res[t, i].
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Prefill token block; smaller batches run as one block.
_MAX_BLOCK_TOKENS = 128
# hc_post-only tile: one bf16 row tile by up to 512 lanes of every stream.
_POST_TILE_ROWS = 16
_POST_TILE_COLS = (512, 256, 128)
# From this many rows per block the projection holds the stream in the MXU and
# streams the 2 * mix weight rows through it, instead of streaming every row.
_STATIONARY_STREAM_ROWS = 64
_PREFILL_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _remix(x_ref, res_ref, post_ref, comb_ref, new_res_ref, stored, *, hc, d):
    """hc_post: returns the new streams as f32 values of their bf16 rounding;
    stored(j) runs once stream j is in new_res_ref."""
    x = x_ref[...].astype(jnp.float32)
    post = post_ref[...]
    comb = comb_ref[...]
    old = [res_ref[:, i * d : (i + 1) * d].astype(jnp.float32) for i in range(hc)]
    streams = []
    for j in range(hc):
        acc = post[:, j : j + 1] * x
        for i in range(hc):
            acc = acc + comb[:, i * hc + j : i * hc + j + 1] * old[i]
        rounded = acc.astype(new_res_ref.dtype)
        new_res_ref[:, j * d : (j + 1) * d] = rounded
        stored(j)
        streams.append(rounded.astype(jnp.float32))
    return streams


def _remix_tiles(x_ref, res_ref, post_ref, comb_ref, new_res_ref, stored, *, hc, d):
    """hc_post alone, the same arithmetic as _remix in [rows, cols] tiles of
    every stream: a tile's inputs and sums stay in registers, where whole
    [T, d] f32 streams spill to VMEM. stored(r0, n) runs once rows
    [r0, r0 + n) of every stream are in new_res_ref."""
    rows = _POST_TILE_ROWS
    cols = next(c for c in _POST_TILE_COLS if d % c == 0)
    bt = x_ref.shape[0]
    post = post_ref[...]
    comb = comb_ref[...]
    for r0 in range(0, bt, rows):
        n = min(rows, bt - r0)
        post_t = [post[r0 : r0 + n, j : j + 1] for j in range(hc)]
        comb_t = [comb[r0 : r0 + n, k : k + 1] for k in range(hc * hc)]
        for c0 in range(0, d, cols):
            x = x_ref[r0 : r0 + n, c0 : c0 + cols].astype(jnp.float32)
            old = [
                res_ref[r0 : r0 + n, i * d + c0 : i * d + c0 + cols].astype(jnp.float32)
                for i in range(hc)
            ]
            for j in range(hc):
                acc = post_t[j] * x
                for i in range(hc):
                    acc = acc + comb_t[i * hc + j] * old[i]
                new_res_ref[r0 : r0 + n, j * d + c0 : j * d + c0 + cols] = acc.astype(
                    new_res_ref.dtype
                )
        stored(r0, n)


def _gates_and_collapse(
    streams,
    fn_ref,
    base_ref,
    scale_ref,
    norm_ref,
    layer_ref,
    post_ref,
    comb_ref,
    stored,
    *,
    hc,
    d,
    iters,
    rms_eps,
    hc_eps,
    norm_eps,
):
    """hc_pre on f32 streams: writes the collapsed layer input (RMS-normalized
    by the sublayer's input norm when norm_ref is given), post and comb.
    stored() runs once the layer input is in layer_ref, before the Sinkhorn
    iterations, which only comb waits for."""
    mix = (2 + hc) * hc
    sq = functools.reduce(
        jnp.add, [jnp.sum(s * s, axis=-1, keepdims=True) for s in streams]
    )
    rms = jax.lax.rsqrt(sq / (hc * d) + rms_eps)
    dims = (((1,), (1,)), ((), ()))

    def project(s, w):
        return jax.lax.dot_general(s, w, dims, preferred_element_type=jnp.float32)

    # The streams are bf16-exact; the f32 weight is split into bf16 hi + lo, so
    # two bf16 passes with f32 accumulation track the f32 projection.
    stationary = streams[0].shape[0] >= _STATIONARY_STREAM_ROWS
    terms = []
    for i, s in enumerate(streams):
        s = s.astype(jnp.bfloat16)
        w = fn_ref[:, i * d : (i + 1) * d]
        # Both forms take the same bf16 hi and lo; only the operand the MXU
        # holds, and so the f32 accumulation order, differs.
        if stationary:
            hi = w.astype(jnp.bfloat16).astype(jnp.float32)
            hi_lo = jnp.concatenate([w, w - hi], axis=0).astype(jnp.bfloat16)
            out = project(hi_lo, s)  # [2 * mix, bt]
            terms += [out[:mix], out[mix:]]
        else:
            hi = w.astype(jnp.bfloat16)
            lo = (w - hi.astype(jnp.float32)).astype(jnp.bfloat16)
            terms += [project(s, hi), project(s, lo)]
    mixes = functools.reduce(jnp.add, terms)
    mixes = (mixes.T if stationary else mixes) * rms
    base = base_ref[...].reshape(1, mix)
    scale = scale_ref[...].reshape(1, 3)
    s0, s1, s2 = scale[:, 0:1], scale[:, 1:2], scale[:, 2:3]

    pre = jax.nn.sigmoid(mixes[:, :hc] * s0 + base[:, :hc]) + hc_eps
    post_ref[...] = 2.0 * jax.nn.sigmoid(
        mixes[:, hc : 2 * hc] * s1 + base[:, hc : 2 * hc]
    )

    layer = functools.reduce(
        jnp.add, [pre[:, i : i + 1] * s for i, s in enumerate(streams)]
    ).astype(layer_ref.dtype)
    if norm_ref is not None:
        # Matches RMSNorm.forward_native on the bf16 collapse.
        x = layer.astype(jnp.float32)
        x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + norm_eps)
        layer = (x * norm_ref[...].astype(jnp.float32).reshape(1, -1)).astype(
            layer_ref.dtype
        )
    layer_ref[...] = layer
    stored()

    # Tokens on lanes: row and column sums are elementwise adds of hc rows.
    logits = (mixes[:, 2 * hc :] * s2 + base[:, 2 * hc :]).T  # [hc * hc, bt]
    c = [[logits[i * hc + j : i * hc + j + 1] for j in range(hc)] for i in range(hc)]

    def row_sum(r):
        return functools.reduce(jnp.add, r)

    for i in range(hc):
        top = functools.reduce(jnp.maximum, c[i])
        e = [jnp.exp(v - top) for v in c[i]]
        total = row_sum(e)
        c[i] = [v / total + hc_eps for v in e]

    def col_norm(c):
        cols = [row_sum([c[i][j] for i in range(hc)]) + hc_eps for j in range(hc)]
        return [[c[i][j] / cols[j] for j in range(hc)] for i in range(hc)]

    c = col_norm(c)
    for _ in range(iters - 1):
        c = [[v / (row_sum(c[i]) + hc_eps) for v in c[i]] for i in range(hc)]
        c = col_norm(c)
    comb_ref[...] = jnp.concatenate([v for r in c for v in r], axis=0).T


def _site_kernel(
    *refs,
    hc,
    d,
    has_post,
    has_pre,
    has_norm,
    write_back,
    iters,
    rms_eps,
    hc_eps,
    norm_eps,
):
    """With write_back (one token block with hc_post), new_res and the layer
    input are HBM outputs written from VMEM scratch, each part copied out as
    soon as it is final, under the compute that follows rather than after
    the whole body."""
    refs = list(refs)
    if has_post:
        x_ref, res_ref, post_in_ref, comb_in_ref = refs[:4]
        refs = refs[4:]
    else:
        res_ref = refs.pop(0)
    norm_ref = None
    if has_pre:
        fn_ref, base_ref, scale_ref = refs[:3]
        refs = refs[3:]
        if has_norm:
            norm_ref = refs.pop(0)
    new_res_out = refs.pop(0) if has_post else None
    if has_pre:
        layer_out, post_ref, comb_ref = refs[:3]
        refs = refs[3:]
    copies = []

    def copy_out(src, dst):
        if write_back:
            copy = pltpu.make_async_copy(src, dst, refs[-1].at[len(copies)])
            copy.start()
            copies.append(copy)

    new_res_ref = refs[0] if write_back and has_post else new_res_out
    layer_ref = refs[int(has_post)] if write_back and has_pre else None
    if has_pre and layer_ref is None:
        layer_ref = layer_out

    def stream_stored(j):
        cols = pl.ds(j * d, d)
        copy_out(new_res_ref.at[:, cols], new_res_out.at[:, cols])

    def rows_stored(r0, n):
        rows = pl.ds(r0, n)
        copy_out(new_res_ref.at[rows], new_res_out.at[rows])

    if has_post and not has_pre:
        _remix_tiles(
            x_ref,
            res_ref,
            post_in_ref,
            comb_in_ref,
            new_res_ref,
            rows_stored,
            hc=hc,
            d=d,
        )
    elif has_post:
        streams = _remix(
            x_ref,
            res_ref,
            post_in_ref,
            comb_in_ref,
            new_res_ref,
            stream_stored,
            hc=hc,
            d=d,
        )
    else:
        streams = [
            res_ref[:, i * d : (i + 1) * d].astype(jnp.float32) for i in range(hc)
        ]
    if has_pre:
        _gates_and_collapse(
            streams,
            fn_ref,
            base_ref,
            scale_ref,
            norm_ref,
            layer_ref,
            post_ref,
            comb_ref,
            lambda: copy_out(layer_ref, layer_out),
            hc=hc,
            d=d,
            iters=iters,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            norm_eps=norm_eps,
        )
    for copy in copies:
        copy.wait()


def _write_back_copies(tokens, hc, has_pre):
    """The DMAs a write_back body starts: one per stream for the seam (or
    per row tile for hc_post alone), plus the layer input."""
    if has_pre:
        return hc + 1
    return pl.cdiv(tokens, _POST_TILE_ROWS)


def mhc_site(
    x,
    res,
    post,
    comb,
    fn,
    base,
    scale,
    *,
    hc: int,
    iters: int,
    rms_eps: float,
    hc_eps: float,
    norm_weight=None,
    norm_eps: float = 0.0,
):
    """One mHC site. x/post/comb are None for the first hc_pre; fn/base/scale
    (hc_fn, hc_base, hc_scale) are None for the final hc_post. norm_weight ([d],
    the next sublayer's RMSNorm, in its own dtype) makes
    layer_input the normalized sublayer input. Returns the outputs present among
    (new_res [T, hc*d], layer_input [T, d], post [T, hc], comb [T, hc*hc])."""
    has_post = x is not None
    has_pre = fn is not None
    tokens, width = res.shape
    d = width // hc
    mix = (2 + hc) * hc
    # A partial last block is safe: every reduction is within a token, and
    # Pallas drops the out-of-bounds rows' writes.
    bt = tokens if tokens <= _MAX_BLOCK_TOKENS else _MAX_BLOCK_TOKENS

    def rows_spec(cols):
        return pl.BlockSpec((bt, cols), lambda t: (t, 0))

    def full_spec(shape):
        return pl.BlockSpec(shape, lambda t: (0, 0))

    def vector_spec(n):
        return pl.BlockSpec((n,), lambda t: (0,))

    write_back = has_post and bt == tokens
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    operands, in_specs, out_shape, out_specs, scratch = [], [], [], [], []
    if has_post:
        operands += [x, res, post.astype(jnp.float32), comb.astype(jnp.float32)]
        in_specs += [rows_spec(d), rows_spec(width), rows_spec(hc), rows_spec(hc * hc)]
        out_shape.append(jax.ShapeDtypeStruct((tokens, width), res.dtype))
        out_specs.append(hbm if write_back else rows_spec(width))
        if write_back:
            scratch.append(pltpu.VMEM((tokens, width), res.dtype))
    else:
        operands.append(res)
        in_specs.append(rows_spec(width))
    if has_pre:
        # hc_base, hc_scale and the norm weight go in 1-D, the norm weight in
        # its own dtype: packing them into f32 rows is an XLA op per call.
        operands += [
            fn.astype(jnp.float32),
            base.astype(jnp.float32),
            scale.astype(jnp.float32),
        ]
        in_specs += [full_spec((mix, width)), vector_spec(mix), vector_spec(3)]
        if norm_weight is not None:
            operands.append(norm_weight)
            in_specs.append(vector_spec(d))
        out_shape += [
            jax.ShapeDtypeStruct((tokens, d), res.dtype),
            jax.ShapeDtypeStruct((tokens, hc), jnp.float32),
            jax.ShapeDtypeStruct((tokens, hc * hc), jnp.float32),
        ]
        out_specs += [
            hbm if write_back else rows_spec(d),
            rows_spec(hc),
            rows_spec(hc * hc),
        ]
        if write_back:
            scratch.append(pltpu.VMEM((tokens, d), res.dtype))
    if write_back:
        n_copies = _write_back_copies(tokens, hc, has_pre)
        scratch.append(pltpu.SemaphoreType.DMA((n_copies,)))

    params = {"dimension_semantics": ("parallel",)}
    # Only token blocks need the raised limit. A single block fits the default
    # one, which leaves XLA room to stage its operands in VMEM ahead of the call
    # instead of the kernel copying them in from HBM.
    if bt < tokens:
        params["vmem_limit_bytes"] = _PREFILL_VMEM_LIMIT_BYTES
    outs = pl.pallas_call(
        functools.partial(
            _site_kernel,
            hc=hc,
            d=d,
            has_post=has_post,
            has_pre=has_pre,
            has_norm=has_pre and norm_weight is not None,
            write_back=write_back,
            iters=iters,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            norm_eps=norm_eps,
        ),
        grid=(pl.cdiv(tokens, bt),),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(**params),
        name=f"mhc_{'post' if has_post else ''}{'pre' if has_pre else ''}",
    )(*operands)
    return tuple(outs)
