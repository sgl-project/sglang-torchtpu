# SPDX-License-Identifier: Apache-2.0

"""One-pass expert-TP fused-RS post-kernel combine for models with a post-expert norm.

Replaces three XLA fusions (ep-shard sum, per-slot RMS variance, normalize +
top-k
weighted sum) with one Pallas pass over the kernel's partial rows. Every bf16
cast of the JAX reference is
kept (torch_tpu compiles without XLA excess precision), so results differ only
in
f32 summation order.
"""

import functools

import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.envs import envs as tpu_envs

# Tokens per grid step: 32 overflowed scoped VMEM at a 4096-wide hidden.
_TOKENS_PER_BLOCK = 16


def _combine_kernel(x_ref, gain_ref, w_ref, o_ref, *, tokens, topk, ep, eps):
    rows = tokens * topk
    hidden = x_ref.shape[1] * x_ref.shape[2]
    x = x_ref[...].reshape(rows, ep, *x_ref.shape[1:])
    acc = x[:, 0].astype(jnp.float32)
    for e in range(1, ep):
        acc = acc + x[:, e].astype(jnp.float32)
    y = acc.astype(x_ref.dtype).astype(jnp.float32) * gain_ref[...][None]
    sum_sq = jnp.sum(jnp.sum(y * y, axis=1), axis=-1, keepdims=True)
    z = (y * jax.lax.rsqrt(sum_sq / hidden + eps)[:, :, None]).astype(x_ref.dtype)
    z = z.astype(jnp.float32).reshape(tokens, topk, *x_ref.shape[1:])
    w = w_ref[...].astype(jnp.float32)
    out = None
    for k in range(topk):
        prod = (z[:, k] * w[:, k : k + 1, None]).astype(o_ref.dtype)
        out = (
            prod.astype(jnp.float32) if out is None else out + prod.astype(jnp.float32)
        )
    o_ref[...] = out.astype(o_ref.dtype)


def supports_fused_post_combine(out_buf, chunk_size: int, norm_size: int) -> bool:
    """Tiled expert-TP output, unpadded hidden, and a token count the blocks tile."""
    if out_buf.ndim != 3 or out_buf.shape[1] * out_buf.shape[2] != norm_size:
        return False
    return chunk_size % 8 == 0 or chunk_size < 8


def fused_post_combine(
    out_buf: jax.Array,  # [chunk * topk * ep, H1, H2] partial rows, token-major
    post_norm_weight: jax.Array,  # [H1 * H2], zero-centered gain
    topk_weights: jax.Array,  # [chunk, topk]
    *,
    chunk_size: int,
    topk: int,
    ep_size: int,
    eps: float,
) -> jax.Array:
    """[chunk, H1 * H2]: per-slot ep sum, post-expert RMS norm, top-k weighted sum."""
    h1, h2 = out_buf.shape[1:]
    tokens = min(_TOKENS_PER_BLOCK, chunk_size)
    while chunk_size % tokens:
        tokens //= 2
    if tokens % 8 and tokens != chunk_size:
        tokens = chunk_size
    gain = (post_norm_weight.astype(jnp.float32) + 1.0).reshape(h1, h2)
    out_dtype = jnp.result_type(out_buf.dtype, topk_weights.dtype)
    out = pl.pallas_call(
        functools.partial(
            _combine_kernel, tokens=tokens, topk=topk, ep=ep_size, eps=eps
        ),
        grid=(chunk_size // tokens,),
        in_specs=[
            pl.BlockSpec((tokens * topk * ep_size, h1, h2), lambda i: (i, 0, 0)),
            pl.BlockSpec((h1, h2), lambda i: (0, 0)),
            pl.BlockSpec((tokens, topk), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((tokens, h1, h2), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((chunk_size, h1, h2), out_dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(out_buf, gain, topk_weights)
    return out.reshape(chunk_size, h1 * h2)


def _pair_combine_kernel(x_ref, gain_ref, w_ref, *refs, eps, q8: bool = False):
    if q8:
        q8_ref, qs_ref, o_ref = refs
    else:
        (o_ref,) = refs
    blocks = x_ref.shape[0]
    hidden = x_ref.shape[2] * x_ref.shape[3]
    acc = x_ref[0].astype(jnp.float32)
    for e in range(1, blocks):
        acc = acc + x_ref[e].astype(jnp.float32)
    if q8:
        for e in range(q8_ref.shape[0]):
            scale = qs_ref[e][:, :1]
            acc = acc + q8_ref[e].astype(jnp.float32) * scale[:, :, None]
    y = acc.astype(x_ref.dtype).astype(jnp.float32) * gain_ref[...][None]
    sum_sq = jnp.sum(jnp.sum(y * y, axis=1), axis=-1, keepdims=True)
    z = (y * jax.lax.rsqrt(sum_sq / hidden + eps)[:, :, None]).astype(x_ref.dtype)
    w = w_ref[...][:, :1]
    o_ref[...] = (z.astype(jnp.float32) * w[:, :, None]).astype(o_ref.dtype)


def pair_post_combine(
    recv: jax.Array,  # [blocks * rows, H1, H2] pair-exchange receive blocks, rank order
    post_norm_weight: jax.Array,  # [H1 * H2], zero-centered gain
    rank_weight: jax.Array,  # [rows] f32: the top-k weight of each rank's (token, slot)
    *,
    rows: int,
    eps: float,
    rows_per_block: int = 256,
    recv_q8: jax.Array | None = None,  # [q8_blocks * rows, H1, H2] e4m3 receive blocks
    recv_q8_scale: jax.Array | None = None,  # [q8_blocks * rows, 128] f32 row scales
) -> jax.Array:
    """[rows, H1, H2] bf16: block sum, post-expert RMS norm and top-k weight, per rank row."""
    h1, h2 = recv.shape[1:]
    blocks = recv.shape[0] // rows
    if (recv_q8 is None) != (recv_q8_scale is None):
        raise ValueError("recv_q8 and recv_q8_scale come together")
    q8 = recv_q8 is not None
    # e4m3 blocks add VMEM per row: halve the row block
    rb = min(rows_per_block // (2 if q8 else 1), rows)
    x = recv.reshape(blocks, rows, h1, h2)
    gain = (post_norm_weight.astype(jnp.float32) + 1.0).reshape(h1, h2)
    w = jnp.broadcast_to(rank_weight.astype(jnp.float32)[:, None], (rows, 128))
    in_specs = [
        pl.BlockSpec((blocks, rb, h1, h2), lambda i: (0, i, 0, 0)),
        pl.BlockSpec((h1, h2), lambda i: (0, 0)),
        pl.BlockSpec((rb, 128), lambda i: (i, 0)),
    ]
    args = [x, gain, w]
    if q8:
        q8_blocks = recv_q8.shape[0] // rows
        lanes = recv_q8_scale.shape[-1]
        in_specs += [
            pl.BlockSpec((q8_blocks, rb, h1, h2), lambda i: (0, i, 0, 0)),
            pl.BlockSpec((q8_blocks, rb, lanes), lambda i: (0, i, 0)),
        ]
        args += [
            recv_q8.reshape(q8_blocks, rows, h1, h2),
            recv_q8_scale.reshape(q8_blocks, rows, lanes),
        ]
    return pl.pallas_call(
        functools.partial(_pair_combine_kernel, eps=eps, q8=q8),
        grid=(rows // rb,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((rb, h1, h2), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, h1, h2), recv.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(*args)


def _pair_combine_scatter_kernel(
    tok_ref,
    *refs,
    num_steps: int,
    rb: int,
    out_b: int,
    chunk_size: int,
    blocks: int,
    eps: float,
    q8_blocks: int = 0,
    w_scatter: bool = False,
    out_q8: int = 0,
    pipe: bool = False,
    f32_rows: bool = False,
):
    """Pallas kernel: block sum + RMSNorm + top-k weight + VMEM scatter-add.

    q8_blocks > 0: that many more blocks arrive as e4m3 rows with f32 row scales.
    w_scatter: the weights are SMEM scalars applied per row in the scatter loop.
    out_q8 1: also each token's amax over its bf16 output row; 2: e4m3 rows (row / scale,
    scale = amax / 448) and the scales instead of the bf16 rows; 3: those e4m3 rows as a
    token-major [chunk, h1 * h2] matrix (a dot's lhs layout).
    pipe: step s's scatter-add runs in straight-line code beside step s + 1's norm pass (two
    row buffers, three input slots), so its load / store chain fills the VALU-bound pass;
    same ops in the same order per accumulator row.
    f32_rows (with pipe): no bf16 rounding of the block sum (y), the normed row (z) or the
    weighted row; numerics change.
    """
    if w_scatter:
        ws_ref, x_hbm_ref, gain_ref, *refs = refs
        w_ref = None
    else:
        x_hbm_ref, gain_ref, w_ref, *refs = refs
    row_buf2_ref = None
    if pipe:
        row_buf2_ref = refs[-1]
        refs = refs[:-1]
    amax_ref = q8_buf = None
    if out_q8:
        # outputs (rows, amax) follow the inputs; out_q8 2 appends its e4m3 staging scratch
        n_in = 2 if q8_blocks else 0
        amax_ref = refs[n_in + 1]
        refs = refs[: n_in + 1] + refs[n_in + 2 :]
        if out_q8 >= 2:
            q8_buf = refs[-1]
            refs = refs[:-1]
    if q8_blocks:
        (
            q8_hbm_ref,
            qs_hbm_ref,
            o_hbm_ref,
            x_buf_ref,
            q8_buf_ref,
            qs_buf_ref,
            acc_ref,
            row_buf_ref,
            in_sem,
            out_sem,
        ) = refs
    else:
        o_hbm_ref, x_buf_ref, acc_ref, row_buf_ref, in_sem, out_sem = refs
    h1, h2 = x_hbm_ref.shape[2], x_hbm_ref.shape[3]
    hidden = h1 * h2

    def _copies(slot, step):
        rows = pl.ds(step * rb, rb)
        pairs = [(x_hbm_ref.at[:, rows, :, :], x_buf_ref.at[slot])]
        if q8_blocks:
            pairs += [
                (q8_hbm_ref.at[:, rows, :, :], q8_buf_ref.at[slot]),
                (qs_hbm_ref.at[:, rows, :], qs_buf_ref.at[slot]),
            ]
        return [
            pltpu.make_async_copy(src_ref=src, dst_ref=dst, sem=in_sem.at[slot])
            for src, dst in pairs
        ]

    def _start_in(slot, step):
        for c in _copies(slot, step):
            c.start()

    def _wait_in(slot):
        for c in _copies(slot, 0):
            c.wait()

    _start_in(0, 0)
    if num_steps > 1:
        _start_in(1, 1)

    zero_tile = jnp.zeros((out_b, h1, h2), jnp.float32)

    def _zero_acc(c, carry):
        acc_ref[pl.ds(c * out_b, out_b)] = zero_tile
        return carry

    jax.lax.fori_loop(0, chunk_size // out_b, _zero_acc, 0)

    def _step(step, carry):
        slot = step % 2
        _wait_in(slot)
        acc = x_buf_ref[slot, 0].astype(jnp.float32)
        for e in range(1, blocks):
            acc = acc + x_buf_ref[slot, e].astype(jnp.float32)
        for e in range(q8_blocks):
            scale = qs_buf_ref[slot, e][:, :1]
            acc = acc + q8_buf_ref[slot, e].astype(jnp.float32) * scale[:, :, None]

        @pl.when(step + 2 < num_steps)
        def _():
            _start_in(slot, step + 2)

        y = acc.astype(x_buf_ref.dtype).astype(jnp.float32) * gain_ref[...][None]
        sum_sq = jnp.sum(jnp.sum(y * y, axis=1), axis=-1, keepdims=True)
        z = (y * jax.lax.rsqrt(sum_sq / hidden + eps)[:, :, None]).astype(
            x_buf_ref.dtype
        )
        if w_scatter:
            row_buf_ref[...] = z.astype(row_buf_ref.dtype)
        else:
            w = w_ref[pl.ds(step * rb, rb), :1]
            row_buf_ref[...] = (z.astype(jnp.float32) * w[:, :, None]).astype(
                row_buf_ref.dtype
            )

        base = step * rb

        def _scatter8(k, c):
            for u in range(8):
                r = k * 8 + u
                t = tok_ref[base + r]
                if w_scatter:
                    row = row_buf_ref[r].astype(jnp.float32) * ws_ref[base + r]
                    row = row.astype(row_buf_ref.dtype).astype(jnp.float32)
                    acc_ref[t] = acc_ref[t] + row
                else:
                    acc_ref[t] = acc_ref[t] + row_buf_ref[r].astype(jnp.float32)
            return c

        jax.lax.fori_loop(0, rb // 8, _scatter8, 0)
        return carry

    def _main(step, rbuf):
        """Step's block sum and norm into rbuf; prefetches step + 2 (clamped) into its slot."""
        slot = step % 3
        _wait_in(slot)
        acc = x_buf_ref[slot, 0].astype(jnp.float32)
        for e in range(1, blocks):
            acc = acc + x_buf_ref[slot, e].astype(jnp.float32)
        for e in range(q8_blocks):
            scale = qs_buf_ref[slot, e][:, :1]
            acc = acc + q8_buf_ref[slot, e].astype(jnp.float32) * scale[:, :, None]
        # unconditional (no branch splitting the block): the last two refetch the last step,
        # waited after the loop
        _start_in((step + 2) % 3, jnp.minimum(step + 2, num_steps - 1))
        if f32_rows:
            y = acc * gain_ref[...][None]
        else:
            y = acc.astype(x_buf_ref.dtype).astype(jnp.float32) * gain_ref[...][None]
        sum_sq = jnp.sum(jnp.sum(y * y, axis=1), axis=-1, keepdims=True)
        z = y * jax.lax.rsqrt(sum_sq / hidden + eps)[:, :, None]
        if not f32_rows:
            z = z.astype(x_buf_ref.dtype)
        rbuf[...] = z.astype(rbuf.dtype)

    def _scatter(step, rbuf):
        base = step * rb
        for r in range(rb):
            t = tok_ref[base + r]
            row = rbuf[r].astype(jnp.float32) * ws_ref[base + r]
            if not f32_rows:
                row = row.astype(rbuf.dtype).astype(jnp.float32)
            acc_ref[t] = acc_ref[t] + row

    if pipe:
        bufs = (
            (row_buf2_ref.at[0], row_buf2_ref.at[1])
            if f32_rows
            else (row_buf_ref.at[pl.ds(0, rb)], row_buf2_ref)
        )
        _main(0, bufs[0])

        def _pair(k, carry):
            s1 = 2 * k + 1
            _main(s1, bufs[1])
            _scatter(s1 - 1, bufs[0])
            _main(s1 + 1, bufs[0])
            _scatter(s1, bufs[1])
            return carry

        jax.lax.fori_loop(0, num_steps // 2 - 1, _pair, 0)
        _main(num_steps - 1, bufs[1])
        _scatter(num_steps - 2, bufs[0])
        _scatter(num_steps - 1, bufs[1])
        for k in (num_steps, num_steps + 1):
            _wait_in(k % 3)
    else:
        jax.lax.fori_loop(0, num_steps, _step, 0)

    def _store_acc_tok(c, carry):
        # out_q8 3: a token's [h1, h2] row as one [out_b, h1 * h2] row: chunk j of out_b tokens
        # is one stride-h1 load of the accumulator
        acc2 = acc_ref.reshape(chunk_size * h1, h2)
        ys = [
            acc2[pl.ds(c * out_b * h1 + j, out_b, stride=h1), :]
            .astype(row_buf_ref.dtype)
            .astype(jnp.float32)
            for j in range(h1)
        ]
        m = jnp.abs(ys[0])
        for yj in ys[1:]:
            m = jnp.maximum(m, jnp.abs(yj))
        sc = jnp.maximum(jnp.max(m, axis=-1, keepdims=True), 1e-30) / 448.0
        for j, yj in enumerate(ys):
            q8_buf[:, j * h2 : (j + 1) * h2] = (yj / sc).astype(q8_buf.dtype)
        amax_ref[pl.ds(c * out_b, out_b), :] = sc
        cp = pltpu.make_async_copy(
            src_ref=q8_buf,
            dst_ref=o_hbm_ref.at[pl.ds(c * out_b, out_b)],
            sem=out_sem.at[0],
        )
        cp.start()
        cp.wait()
        return carry

    def _store_acc(c, carry):
        y = acc_ref[pl.ds(c * out_b, out_b)].astype(row_buf_ref.dtype)
        src = row_buf_ref.at[pl.ds(0, out_b)]
        if out_q8:
            yf = y.astype(jnp.float32)
            m = jnp.max(jnp.max(jnp.abs(yf), axis=1), axis=-1, keepdims=True)
            if out_q8 == 2:
                sc = jnp.maximum(m, 1e-30) / 448.0
                q8_buf[...] = (yf / sc[:, :, None]).astype(q8_buf.dtype)
                amax_ref[pl.ds(c * out_b, out_b), :] = sc
                src = q8_buf
            else:
                amax_ref[pl.ds(c * out_b, out_b), :] = m
        if out_q8 != 2:
            row_buf_ref[pl.ds(0, out_b)] = y
        pltpu.make_async_copy(
            src_ref=src,
            dst_ref=o_hbm_ref.at[pl.ds(c * out_b, out_b)],
            sem=out_sem.at[0],
        ).start()
        pltpu.make_async_copy(
            src_ref=src,
            dst_ref=src,
            sem=out_sem.at[0],
        ).wait()
        return carry

    jax.lax.fori_loop(
        0, chunk_size // out_b, _store_acc_tok if out_q8 == 3 else _store_acc, 0
    )


def pair_post_combine_scatter(
    recv: jax.Array,  # [blocks * rows, H1, H2] pair-exchange receive blocks
    post_norm_weight: jax.Array,  # [H1 * H2], zero-centered gain
    rank_weight: jax.Array,  # [rows] f32: top-k weight per (token, slot)
    rank_token: jax.Array,  # [rows] i32: local token index in [0, chunk_size)
    *,
    rows: int,
    chunk_size: int,
    eps: float,
    out_dtype: jnp.dtype,
    rows_per_block: int = 128,
    recv_q8: jax.Array | None = None,  # [q8_blocks * rows, H1, H2] e4m3 receive blocks
    recv_q8_scale: jax.Array | None = None,  # [q8_blocks * rows, 128] f32 row scales
    out_q8: int = 0,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """[chunk_size, H1 * H2]: block sum, RMS norm, top-k weight, scatter-add.

    out_q8 1: (that, [chunk_size, 1] f32 row amax); 2: (e4m3 rows, [chunk_size, 1] f32 row
    scales), the unpool's row quantization of the bf16 output."""
    h1, h2 = recv.shape[1:]
    blocks = recv.shape[0] // rows
    q8_blocks = 0 if recv_q8 is None else recv_q8.shape[0] // rows
    if (recv_q8 is None) != (recv_q8_scale is None):
        raise ValueError("recv_q8 and recv_q8_scale come together")
    rb = min(rows_per_block, rows)
    while rows % rb or rb % 8:
        rb //= 2
    out_b = min(rb, chunk_size)
    while chunk_size % out_b or out_b % 8:
        out_b //= 2
    num_steps = rows // rb
    vmem_limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.95)
    x = recv.reshape(blocks, rows, h1, h2)
    gain = (post_norm_weight.astype(jnp.float32) + 1.0).reshape(h1, h2)
    w = jnp.broadcast_to(rank_weight.astype(jnp.float32)[:, None], (rows, 128))
    tok = rank_token.astype(jnp.int32)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    w_scatter = tpu_envs.SGLANG_TPU_FUSED_RS_COMBINE_W_SCATTER.get()
    pipe = tpu_envs.SGLANG_TPU_FUSED_RS_COMBINE_PIPE.get()
    if pipe and not (w_scatter and num_steps % 2 == 0 and num_steps >= 4):
        raise ValueError(
            "SGLANG_TPU_FUSED_RS_COMBINE_PIPE pairs steps of the w_scatter combine: "
            f"COMBINE_W_SCATTER=1 and an even step count >= 4, got {num_steps}"
        )
    f32_rows = tpu_envs.SGLANG_TPU_FUSED_RS_COMBINE_F32.get()
    if f32_rows and not pipe:
        raise ValueError(
            "SGLANG_TPU_FUSED_RS_COMBINE_F32 is a COMBINE_PIPE variant: set it"
        )
    ns = 3 if pipe else 2
    if w_scatter:
        in_specs = [hbm, vmem]
        args = [tok, rank_weight.astype(jnp.float32), x, gain]
    else:
        in_specs = [hbm, vmem, vmem]
        args = [tok, x, gain, w]
    q8_scratch = []
    if q8_blocks:
        in_specs += [hbm, hbm]
        args += [
            recv_q8.reshape(q8_blocks, rows, h1, h2),
            recv_q8_scale.reshape(q8_blocks, rows, recv_q8_scale.shape[-1]),
        ]
        q8_scratch = [
            pltpu.VMEM((ns, q8_blocks, rb, h1, h2), recv_q8.dtype),
            pltpu.VMEM((ns, q8_blocks, rb, recv_q8_scale.shape[-1]), jnp.float32),
        ]
    out_shape = jax.ShapeDtypeStruct(
        (chunk_size, h1 * h2) if out_q8 == 3 else (chunk_size, h1, h2),
        jnp.float8_e4m3fn if out_q8 >= 2 else out_dtype,
    )
    out_specs = hbm
    out_scratch = []
    if out_q8:
        out_shape = (out_shape, jax.ShapeDtypeStruct((chunk_size, 1), jnp.float32))
        out_specs = (hbm, vmem)
    if out_q8 == 2:
        out_scratch = [pltpu.VMEM((out_b, h1, h2), jnp.float8_e4m3fn)]
    elif out_q8 == 3:
        out_scratch = [pltpu.VMEM((out_b, h1 * h2), jnp.float8_e4m3fn)]
    out = pl.pallas_call(
        functools.partial(
            _pair_combine_scatter_kernel,
            num_steps=num_steps,
            rb=rb,
            out_b=out_b,
            chunk_size=chunk_size,
            blocks=blocks,
            eps=eps,
            q8_blocks=q8_blocks,
            w_scatter=w_scatter,
            out_q8=out_q8,
            pipe=pipe,
            f32_rows=f32_rows,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2 if w_scatter else 1,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=[
                pltpu.VMEM((ns, blocks, rb, h1, h2), recv.dtype),
                *q8_scratch,
                pltpu.VMEM((chunk_size, h1, h2), jnp.float32),
                pltpu.VMEM((rb, h1, h2), out_dtype),
                pltpu.SemaphoreType.DMA((ns,)),
                pltpu.SemaphoreType.DMA((1,)),
                *out_scratch,
                *(
                    [pltpu.VMEM((2, rb, h1, h2), jnp.float32)]
                    if f32_rows
                    else [pltpu.VMEM((rb, h1, h2), out_dtype)]
                    if pipe
                    else []
                ),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            disable_bounds_checks=True,
        ),
        name=f"pair_post_combine_scatter-C_{chunk_size}-R_{rows}"
        + (f"-q8_{q8_blocks}" if q8_blocks else "")
        + (f"-oq{out_q8}" if out_q8 else "")
        + ("-pipe" if pipe else "")
        + ("-f32" if f32_rows else ""),
    )(*args)
    if out_q8:
        return out[0].reshape(chunk_size, h1 * h2), out[1]
    return out.reshape(chunk_size, h1 * h2)


def _scatter_add_tiled_kernel(tok_ref, x_ref, o_ref, acc_ref, *, rb: int):
    """Grid (hidden tiles, row blocks): acc[token] += row over the row blocks of one tile."""
    i = pl.program_id(1)

    @pl.when(i == 0)
    def _():
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    base = i * rb

    def _add8(k, c):
        for u in range(8):
            r = k * 8 + u
            t = tok_ref[base + r]
            acc_ref[t] = acc_ref[t] + x_ref[r].astype(jnp.float32)
        return c

    jax.lax.fori_loop(0, rb // 8, _add8, 0)

    @pl.when(i == pl.num_programs(1) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def pair_scatter_add_tiled(
    weighted: jax.Array,  # [rows, H1, H2]: normed, top-k weighted rows in rank order
    rank_token: jax.Array,  # [rows] i32: local token of each rank
    *,
    chunk_size: int,
    out_dtype: jnp.dtype,
    tile_h1: int = 16,
    rows_per_block: int = 128,
) -> jax.Array:
    """[chunk, H1 * H2]: per-token sum of its rows, the f32 accumulator tiled over hidden so
    VMEM stays chunk x tile_h1 x H2 x 4 B at any chunk. Same adds in the same (rank) order as
    pair_post_combine_scatter, so the same bytes."""
    rows, h1, h2 = weighted.shape
    rb = min(rows_per_block, rows)
    while rows % rb or rb % 8:
        rb //= 2
    th = min(tile_h1, h1)
    while h1 % th:
        th //= 2
    out = pl.pallas_call(
        functools.partial(_scatter_add_tiled_kernel, rb=rb),
        out_shape=jax.ShapeDtypeStruct((chunk_size, h1, h2), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(h1 // th, rows // rb),
            in_specs=[pl.BlockSpec((rb, th, h2), lambda j, i, tok: (i, j, 0))],
            out_specs=pl.BlockSpec((chunk_size, th, h2), lambda j, i, tok: (0, j, 0)),
            scratch_shapes=[pltpu.VMEM((chunk_size, th, h2), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.95),
        ),
        name=f"pair_scatter_add_tiled-C_{chunk_size}-R_{rows}",
    )(rank_token.astype(jnp.int32), weighted)
    return out.reshape(chunk_size, h1 * h2)
