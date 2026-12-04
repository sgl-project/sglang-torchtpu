# SPDX-License-Identifier: Apache-2.0

"""prefill/sptp's pair-exchange combine: block sum (bf16 and e4m3 pair-sum blocks), post-expert
RMS norm, top-k weight and VMEM scatter-add into this rank's tokens in one Pallas pass. Every
bf16 cast of the JAX reference is kept, so results differ only in f32 summation order."""

import functools

import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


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
    out_q8: int = 0,
    pipe: bool = False,
):
    """Pallas kernel: block sum + RMSNorm + top-k weight + VMEM scatter-add.

    q8_blocks > 0: that many more blocks arrive as e4m3 rows with f32 row scales. The top-k
    weights are SMEM scalars applied per row in the scatter loop.
    out_q8 1: also each token's amax over its bf16 output row; 2: e4m3 rows (row / scale,
    scale = amax / 448) and the scales instead of the bf16 rows.
    pipe: step s's scatter-add runs in straight-line code beside step s + 1's norm pass (two
    row buffers, three input slots), so its load / store chain fills the VALU-bound pass;
    same ops in the same order per accumulator row.
    """
    ws_ref, x_hbm_ref, gain_ref, *refs = refs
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
        if out_q8 == 2:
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
        row_buf_ref[...] = z.astype(row_buf_ref.dtype)

        base = step * rb

        def _scatter8(k, c):
            for u in range(8):
                r = k * 8 + u
                t = tok_ref[base + r]
                row = row_buf_ref[r].astype(jnp.float32) * ws_ref[base + r]
                row = row.astype(row_buf_ref.dtype).astype(jnp.float32)
                acc_ref[t] = acc_ref[t] + row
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
        y = acc.astype(x_buf_ref.dtype).astype(jnp.float32) * gain_ref[...][None]
        sum_sq = jnp.sum(jnp.sum(y * y, axis=1), axis=-1, keepdims=True)
        z = (y * jax.lax.rsqrt(sum_sq / hidden + eps)[:, :, None]).astype(
            x_buf_ref.dtype
        )
        rbuf[...] = z.astype(rbuf.dtype)

    def _scatter(step, rbuf):
        base = step * rb
        for r in range(rb):
            t = tok_ref[base + r]
            row = rbuf[r].astype(jnp.float32) * ws_ref[base + r]
            row = row.astype(rbuf.dtype).astype(jnp.float32)
            acc_ref[t] = acc_ref[t] + row

    if pipe:
        bufs = (row_buf_ref.at[pl.ds(0, rb)], row_buf2_ref)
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

    jax.lax.fori_loop(0, chunk_size // out_b, _store_acc, 0)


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
    tok = rank_token.astype(jnp.int32)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    # steps go in pairs: an even count >= 4 (same ops either way)
    pipe = num_steps % 2 == 0 and num_steps >= 4
    ns = 3 if pipe else 2
    in_specs = [hbm, vmem]
    args = [tok, rank_weight.astype(jnp.float32), x, gain]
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
        (chunk_size, h1, h2), jnp.float8_e4m3fn if out_q8 == 2 else out_dtype
    )
    out_specs = hbm
    out_scratch = []
    if out_q8:
        out_shape = (out_shape, jax.ShapeDtypeStruct((chunk_size, 1), jnp.float32))
        out_specs = (hbm, vmem)
    if out_q8 == 2:
        out_scratch = [pltpu.VMEM((out_b, h1, h2), jnp.float8_e4m3fn)]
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
            out_q8=out_q8,
            pipe=pipe,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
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
                *([pltpu.VMEM((rb, h1, h2), out_dtype)] if pipe else []),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            disable_bounds_checks=True,
        ),
        name=f"pair_post_combine_scatter-C_{chunk_size}-R_{rows}"
        + (f"-q8_{q8_blocks}" if q8_blocks else "")
        + (f"-oq{out_q8}" if out_q8 else "")
        + ("-pipe" if pipe else ""),
    )(*args)
    if out_q8:
        return out[0].reshape(chunk_size, h1 * h2), out[1]
    return out.reshape(chunk_size, h1 * h2)
