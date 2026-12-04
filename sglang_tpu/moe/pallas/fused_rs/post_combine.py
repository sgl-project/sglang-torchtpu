# SPDX-License-Identifier: Apache-2.0

"""Fused-RS post-kernel combines for models with a post-expert norm.

Two-level: sums the receive blocks, applies the post-expert RMS norm and each row's top-k
weight in one Pallas pass; the scatter variant also adds the rows into their tokens in VMEM.
Expert TP (fused_post_combine): ep-shard sum, norm and top-k weighted sum in one pass over
the kernel's tiled partial rows. Every bf16 cast of the JAX reference is kept (torch_tpu
compiles without XLA excess precision), so results differ only in f32 summation order.
"""

import functools

import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Receive-block bytes per grid step (scoped VMEM holds 1.5x this).
_BLOCK_BYTES = 8 << 20
# Share of VMEM the scatter combine's buffers may take. Arbitrary; the Muse TP8
# 16384-token call (45 MiB of 64) compiled and ran with it.
_SCATTER_VMEM_FRACTION = 0.75
# Scoped-VMEM limit above the buffers, for Mosaic's [rows, H] f32 norm temporaries.
_SCATTER_VMEM_HEADROOM = 16 << 20
# Share of SMEM the scatter combine's per-row token and weight may take. Arbitrary; the
# rest is left to Mosaic.
_SCATTER_SMEM_FRACTION = 0.5
# fused_post_combine tokens per grid step: 32 overflowed scoped VMEM at a 4096-wide hidden.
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


def _normed_rows(*, block, blocks, gain, eps, dtype):
    """[rb, H1, H2] in dtype: sum of block(0..blocks-1), then the post-expert RMS norm."""
    acc = block(0).astype(jnp.float32)
    for e in range(1, blocks):
        acc = acc + block(e).astype(jnp.float32)
    hidden = acc.shape[1] * acc.shape[2]
    y = acc.astype(dtype).astype(jnp.float32) * gain[None]
    sum_sq = jnp.sum(jnp.sum(y * y, axis=1), axis=-1, keepdims=True)
    return (y * jax.lax.rsqrt(sum_sq / hidden + eps)[:, :, None]).astype(dtype)


def _weighted(z, w):
    """z (normed rows, any leading shape) times the top-k weight w, rounded back to z's dtype."""
    return (z.astype(jnp.float32) * w).astype(z.dtype)


def _twolevel_combine_kernel(x_ref, gain_ref, w_ref, o_ref, *, eps):
    z = _normed_rows(
        block=lambda e: x_ref[e],
        blocks=x_ref.shape[0],
        gain=gain_ref[...],
        eps=eps,
        dtype=x_ref.dtype,
    )
    o_ref[...] = _weighted(z, w_ref[...][:, :1, None]).astype(o_ref.dtype)


def twolevel_post_combine(
    recv: jax.Array,  # [blocks * rows, H1, H2] two-level receive blocks, rank order
    post_norm_weight: jax.Array,  # [H1 * H2], zero-centered gain
    rank_weight: jax.Array,  # [rows] f32: the top-k weight of each rank's (token, slot)
    *,
    rows: int,
    eps: float,
) -> jax.Array:
    """[rows, H1, H2] bf16: block sum, post-expert RMS norm and top-k weight, per rank row."""
    h1, h2 = recv.shape[1:]
    blocks = recv.shape[0] // rows
    # Up to 256 rows per step, fewer when the receive blocks would not fit VMEM; a
    # partial last step writes only the rows that exist.
    rb = 256
    while (
        rb > 8 and blocks * rb * h1 * h2 * recv.dtype.itemsize > _BLOCK_BYTES * 3 // 2
    ):
        rb //= 2
    rb = min(rb, rows)
    x = recv.reshape(blocks, rows, h1, h2)
    gain = (post_norm_weight.astype(jnp.float32) + 1.0).reshape(h1, h2)
    w = jnp.broadcast_to(rank_weight.astype(jnp.float32)[:, None], (rows, 128))
    return pl.pallas_call(
        functools.partial(_twolevel_combine_kernel, eps=eps),
        grid=(pl.cdiv(rows, rb),),
        in_specs=[
            pl.BlockSpec((blocks, rb, h1, h2), lambda i: (0, i, 0, 0)),
            pl.BlockSpec((h1, h2), lambda i: (0, 0)),
            pl.BlockSpec((rb, 128), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((rb, h1, h2), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, h1, h2), recv.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x, gain, w)


def _scatter_tiles(
    *, rows: int, chunk: int, blocks: int, h: int, dtype, out_dtype
) -> tuple[int, int, int] | None:
    """(rows per step, tokens per output store, VMEM bytes) of the scatter combine, or None
    when its f32 [chunk, H] accumulator and buffers do not fit VMEM or its per-row token
    and weight do not fit SMEM."""
    info = pltpu.get_tpu_info()
    if rows * 8 > info.smem_capacity_bytes * _SCATTER_SMEM_FRACTION:
        return None
    budget = int(info.vmem_capacity_bytes * _SCATTER_VMEM_FRACTION)

    def padded(dt):
        """Bytes of one [H1, 128] row in dtype, H1 padded to whole sublane tiles."""
        sub = info.get_sublane_tiling(dt)
        return -(-(h // 128) // sub) * sub * 128 * jnp.dtype(dt).itemsize

    out_b = min(chunk, 256)
    fixed = (
        chunk * padded(jnp.float32)  # accumulator
        + padded(jnp.float32)  # gain
        + out_b * padded(out_dtype)
    )
    for rb in (128, 64, 32, 16, 8):
        need = fixed + (2 * blocks + 1) * rb * padded(dtype)
        if rb <= rows and need <= budget:
            return rb, out_b, need
    return None


def supports_twolevel_post_combine_scatter(
    recv: jax.Array, *, rows: int, chunk: int, out_dtype
) -> bool:
    """Whether twolevel_post_combine_scatter fits this chunk; it adds 8 rows per loop
    iteration, so rows must be a multiple of 8."""
    if recv.ndim != 3 or rows % 8:
        return False
    h = recv.shape[1] * recv.shape[2]
    tiles = _scatter_tiles(
        rows=rows,
        chunk=chunk,
        blocks=recv.shape[0] // rows,
        h=h,
        dtype=recv.dtype,
        out_dtype=out_dtype,
    )
    return tiles is not None


def _twolevel_combine_scatter_kernel(
    token_ref,  # SMEM [rows] i32: this rank's token of each rank row
    w_ref,  # SMEM [rows] f32: the top-k weight of each rank row
    x_hbm_ref,  # HBM [blocks, rows, H1, H2]
    gain_ref,  # VMEM [H1, H2] f32
    o_hbm_ref,  # HBM [chunk, H1, H2]
    x_buf_ref,  # VMEM [2, blocks, rb, H1, H2]
    acc_ref,  # VMEM [chunk, H1, H2] f32
    row_buf_ref,  # VMEM [rb, H1, H2] recv dtype
    out_buf_ref,  # VMEM [out_b, H1, H2] out dtype
    in_sem,
    out_sem,
    *,
    eps: float,
):
    blocks, rows = x_hbm_ref.shape[:2]
    rb = row_buf_ref.shape[0]
    out_b = out_buf_ref.shape[0]
    chunk = acc_ref.shape[0]
    num_steps = pl.cdiv(rows, rb)
    num_stores = pl.cdiv(chunk, out_b)

    # Row steps and token stores are all full size: the last one ends at the array's end
    # and may overlap the one before it.
    def _row0(step):
        return jnp.minimum(step * rb, rows - rb)

    def _tok0(c):
        return jnp.minimum(c * out_b, chunk - out_b)

    def _in_copy(slot, step):
        return pltpu.make_async_copy(
            src_ref=x_hbm_ref.at[:, pl.ds(_row0(step), rb), :, :],
            dst_ref=x_buf_ref.at[slot],
            sem=in_sem.at[slot],
        )

    _in_copy(0, 0).start()
    if num_steps > 1:
        _in_copy(1, 1).start()

    def _zero(c, carry):
        acc_ref[pl.ds(_tok0(c), out_b)] = jnp.zeros(
            (out_b, *acc_ref.shape[1:]), jnp.float32
        )
        return carry

    jax.lax.fori_loop(0, num_stores, _zero, 0)

    def _step(step, carry):
        slot = step % 2
        _in_copy(slot, step).wait()
        row_buf_ref[...] = _normed_rows(
            block=lambda e: x_buf_ref[slot, e],
            blocks=blocks,
            gain=gain_ref[...],
            eps=eps,
            dtype=row_buf_ref.dtype,
        )

        @pl.when(step + 2 < num_steps)
        def _():
            _in_copy(slot, step + 2).start()

        row0 = _row0(step)

        def _add8(k, c):
            for u in range(8):
                r = k * 8 + u
                t = token_ref[row0 + r]
                row = _weighted(row_buf_ref[r], w_ref[row0 + r])
                acc_ref[t] = acc_ref[t] + row.astype(jnp.float32)
            return c

        # The last step's rows below step * rb were added by the step before it.
        jax.lax.fori_loop((step * rb - row0) // 8, rb // 8, _add8, 0)
        return carry

    jax.lax.fori_loop(0, num_steps, _step, 0)

    def _store(c, carry):
        tok0 = _tok0(c)
        out_buf_ref[...] = acc_ref[pl.ds(tok0, out_b)].astype(out_buf_ref.dtype)
        copy = pltpu.make_async_copy(
            src_ref=out_buf_ref,
            dst_ref=o_hbm_ref.at[pl.ds(tok0, out_b)],
            sem=out_sem.at[0],
        )
        copy.start()
        copy.wait()
        return carry

    jax.lax.fori_loop(0, num_stores, _store, 0)


def twolevel_post_combine_scatter(
    recv: jax.Array,  # [blocks * rows, H1, H2] two-level receive blocks, rank order
    post_norm_weight: jax.Array,  # [H1 * H2], zero-centered gain
    rank_weight: jax.Array,  # [rows] f32: the top-k weight of each rank's (token, slot)
    rank_token: jax.Array,  # [rows] i32: each rank's token, in [0, chunk)
    *,
    rows: int,
    chunk: int,
    eps: float,
    out_dtype,
) -> jax.Array:
    """[chunk, H1, H2]: twolevel_post_combine's rows, summed per token in an f32 VMEM
    accumulator (one pass, no [chunk, rows] 0/1 matmul). Call only when
    supports_twolevel_post_combine_scatter holds."""
    h1, h2 = recv.shape[1:]
    blocks = recv.shape[0] // rows
    rb, out_b, need = _scatter_tiles(
        rows=rows,
        chunk=chunk,
        blocks=blocks,
        h=h1 * h2,
        dtype=recv.dtype,
        out_dtype=out_dtype,
    )
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    gain = (post_norm_weight.astype(jnp.float32) + 1.0).reshape(h1, h2)
    return pl.pallas_call(
        functools.partial(_twolevel_combine_scatter_kernel, eps=eps),
        out_shape=jax.ShapeDtypeStruct((chunk, h1, h2), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, blocks, rb, h1, h2), recv.dtype),
                pltpu.VMEM((chunk, h1, h2), jnp.float32),
                pltpu.VMEM((rb, h1, h2), recv.dtype),
                pltpu.VMEM((out_b, h1, h2), out_dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=int(min(capacity * 0.95, need + _SCATTER_VMEM_HEADROOM)),
        ),
        name=f"twolevel_post_combine_scatter-C_{chunk}-R_{rows}",
    )(
        rank_token.astype(jnp.int32),
        rank_weight.astype(jnp.float32),
        recv.reshape(blocks, rows, h1, h2),
        gain,
    )
