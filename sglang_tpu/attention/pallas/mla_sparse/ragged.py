# SPDX-License-Identifier: Apache-2.0
"""Batched Ragged Sparse Attention for DCP (width <= 4096).
In DCP, each query token has a different number of KV tokens (ragged).

1. Global sort tokens by KV length bucket so in a batch contain multiple
same query tokens with same KV length bucket.
2. Run SparseCore `dsa_gather` per chunk (a chunk may contain queries from
   different buckets).
3. Run batched single-pass sparse attention per non-empty bucket inside each
   chunk, sharing one 32-block (4,096-row) VMEM buffer.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.mla_sparse import dsa_gather, kv_cache_utils
from sglang_tpu.attention.pallas.mla_sparse.kernel import (
    DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    DEFAULT_VMEM_LIMIT_BYTES,
    prepare_gather_indices,
    prepare_q_inputs,
)

CHUNK_ROWS = DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE

_F32_MIN = float(jnp.finfo(jnp.float32).min)


def _live_blocks(kv_lens, token_end, block):
    live = jnp.arange(kv_lens.shape[0], dtype=jnp.int32) < token_end
    return jnp.where(live, (kv_lens + block - 1) // block, 0).astype(jnp.int32)


def _row_of(ends, entries):
    """The row each flat entry falls in (rows end at ``ends``, inclusive cumsum)."""
    row = jnp.sum((ends[None, :] <= entries[:, None]).astype(jnp.int32), axis=1)
    return jnp.minimum(row, ends.shape[0] - 1)


def _row_start(ends, entries):
    """First entry of each entry's row: the largest row end at or before it. Not
    ``(ends - counts)[row]``: XLA TPU ran that scalar gather as a 36 us loop at 512."""
    done = ends[None, :] <= entries[:, None]
    return jnp.max(jnp.where(done, ends[None, :], 0), axis=1)


def ragged_schedule(
    kv_lens: jax.Array,  # i32[T]: live slots per row
    token_end: jax.Array,  # i32: rows at or past it are padding
    *,
    block: int,
    width: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Each row's live blocks back to back, in row order.

    Returns ``(block_row i32[C], block_index i32[C], blocks i32[T], total i32)``
    for capacity ``C = T * width // block``: entry ``b < total`` is block
    ``block_index[b]`` of row ``block_row[b]``; entries past ``total`` are clamped
    in-range filler.
    """
    num_rows = kv_lens.shape[0]
    per_row = width // block
    capacity = num_rows * per_row
    blocks = _live_blocks(kv_lens, token_end, block)
    ends = jnp.cumsum(blocks, dtype=jnp.int32)
    b = jnp.arange(capacity, dtype=jnp.int32)
    block_row = _row_of(ends, b)
    block_index = jnp.clip(b - _row_start(ends, b), 0, per_row - 1)
    return block_row, block_index, blocks, ends[-1]


_BUCKET_WIDTHS = (256, 384, 512, 1024)
_MAX_BATCH = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE
MAX_WIDTH = _MAX_BATCH * _BUCKET_WIDTHS[0]
_NUM_BUFS = 2
_SEM_NOPE, _SEM_ROPE, _SEM_Q, _SEM_O, _SEM_LSE, _NUM_SEMS = range(6)


def _get_bucket_specs(width: int, num_lanes: int) -> tuple[tuple[int, int, int], ...]:
    """Return `(bucket_width, blocks_per_row, batch_size)` for each bucket."""
    max_blocks = MAX_WIDTH // num_lanes
    top_width = max(_BUCKET_WIDTHS[-1] * 2, width)
    specs = []
    for w in (*_BUCKET_WIDTHS, top_width):
        bpr = w // num_lanes
        max_bs = max(1, max_blocks // bpr)
        # Largest power-of-2 batch_size fitting in MAX_WIDTH (divides CHUNK_ROWS).
        bs = 1 << (max_bs.bit_length() - 1)
        specs.append((w, bpr, bs))
    return tuple(specs)


def _global_bucket_sort(
    kv_lens: jax.Array,  # i32[T]
    token_end: jax.Array,  # i32
):
    """Sort ALL T tokens once into buckets."""
    num_rows = kv_lens.shape[0]
    live = (jnp.arange(num_rows, dtype=jnp.int32) < token_end) & (kv_lens > 0)
    eff_lens = jnp.where(live, kv_lens, 0).astype(jnp.int32)

    empty_bucket = len(_BUCKET_WIDTHS) + 1
    b_id = jnp.full((num_rows,), len(_BUCKET_WIDTHS), dtype=jnp.int32)
    for idx in range(len(_BUCKET_WIDTHS) - 1, -1, -1):
        b_id = jnp.where(eff_lens <= _BUCKET_WIDTHS[idx], idx, b_id)
    b_id = jnp.where(eff_lens == 0, empty_bucket, b_id).astype(jnp.int32)

    order = jnp.argsort(b_id, stable=True).astype(jnp.int32)
    sorted_b_id = b_id[order]
    sorted_lens = eff_lens[order]
    return order, sorted_b_id, sorted_lens, live


def _chunk_schedule_from_sorted(
    sorted_b_id: jax.Array,  # i32[chunk]
    *,
    width: int,
    num_lanes: int,
):
    """Build per-chunk bucket counts and packed block gather schedule."""
    specs = _get_bucket_specs(width, num_lanes)
    num_buckets = len(specs)
    counts = jnp.sum(
        (
            sorted_b_id[:, None] == jnp.arange(num_buckets, dtype=jnp.int32)[None, :]
        ).astype(jnp.int32),
        axis=0,
    )
    rounded_lens = jnp.zeros_like(sorted_b_id)
    for idx, (b_width, _, _) in enumerate(specs):
        rounded_lens = jnp.where(sorted_b_id == idx, b_width, rounded_lens)
    live_total = jnp.sum(counts, dtype=jnp.int32)
    block_row, block_index, _, total_blocks = ragged_schedule(
        rounded_lens, live_total, block=num_lanes, width=width
    )
    return counts, block_row, block_index, total_blocks


def _bucketed_attention_kernel(
    order_ref,  # SMEM i32[chunk_pad]: chunk-sorted idx -> global original token idx
    sorted_lens_ref,  # SMEM i32[chunk_pad]: live kv_len in sorted order
    counts_ref,  # SMEM i32[num_buckets]: token count per bucket in this chunk
    q_hbm_ref,  # HBM [total_T, H, D] (aliased with o_hbm_ref)
    nope_hbm_ref,  # HBM u8[C_pad, base_block * 4, 128]
    rope_hbm_ref,  # HBM u8[C_pad, base_block, 128]
    lse_in_hbm_ref,  # HBM f32[total_T, H, 1] (aliased with lse_hbm_ref)
    o_hbm_ref,  # HBM [total_T, H, D]
    lse_hbm_ref,  # HBM f32[total_T, H, 1]
    nbuf,  # VMEM u8[2, max_blocks_per_dma, base_block * 4, 128]
    rbuf,  # VMEM u8[2, max_blocks_per_dma, base_block, 128] or None
    qbuf,  # VMEM [2, 16, H, D]
    obuf,  # VMEM [2, 16, H, D]
    lsebuf,  # VMEM f32[2, 16, H, 1]
    sems,  # DMA[5, 2]: nope, rope, q, o, lse
    *,
    bucket_specs: tuple[tuple[int, int, int], ...],
    sm_scale: float,
    k_scale: float,
):
    del lse_in_hbm_ref
    _, num_heads, head_dim = q_hbm_ref.shape
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    q_dtype = q_hbm_ref.dtype

    bucket_counts = []
    bucket_row_starts = []
    bucket_blk_starts = []
    r_acc = jnp.int32(0)
    b_acc = jnp.int32(0)
    for idx, (_, bpr, _) in enumerate(bucket_specs):
        c = counts_ref[idx]
        bucket_counts.append(c)
        bucket_row_starts.append(r_acc)
        bucket_blk_starts.append(b_acc)
        r_acc = r_acc + c
        b_acc = b_acc + c * bpr

    def run_bucket(count, row0, blk0, width: int, blk_per_row: int, batch_size: int):
        row_end = row0 + count
        num_steps = (count + batch_size - 1) // batch_size
        blks_per_step = batch_size * blk_per_row

        def start_fetch(step_i, bi):
            r_start = row0 + step_i * batch_size
            b_start = blk0 + step_i * blks_per_step
            pltpu.make_async_copy(
                nope_hbm_ref.at[pl.ds(b_start, blks_per_step)],
                nbuf.at[bi, pl.ds(0, blks_per_step)],
                sems.at[_SEM_NOPE, bi],
            ).start()
            if rope_hbm_ref is not None:
                pltpu.make_async_copy(
                    rope_hbm_ref.at[pl.ds(b_start, blks_per_step)],
                    rbuf.at[bi, pl.ds(0, blks_per_step)],
                    sems.at[_SEM_ROPE, bi],
                ).start()
            for i in range(batch_size):
                tok = order_ref[r_start + i]
                pltpu.make_async_copy(
                    q_hbm_ref.at[tok], qbuf.at[bi, i], sems.at[_SEM_Q, bi]
                ).start()

        def wait_fetch(bi):
            pltpu.make_async_copy(
                nope_hbm_ref.at[pl.ds(0, blks_per_step)],
                nbuf.at[bi, pl.ds(0, blks_per_step)],
                sems.at[_SEM_NOPE, bi],
            ).wait()
            if rope_hbm_ref is not None:
                pltpu.make_async_copy(
                    rope_hbm_ref.at[pl.ds(0, blks_per_step)],
                    rbuf.at[bi, pl.ds(0, blks_per_step)],
                    sems.at[_SEM_ROPE, bi],
                ).wait()
            for i in range(batch_size):
                pltpu.make_async_copy(
                    q_hbm_ref.at[0], qbuf.at[bi, i], sems.at[_SEM_Q, bi]
                ).wait()

        def start_send(r_start, bo):
            for i in range(batch_size):
                r = r_start + i

                @pl.when(r < row_end)
                def _send_one():
                    orig_tok = order_ref[r]
                    pltpu.make_async_copy(
                        obuf.at[bo, i], o_hbm_ref.at[orig_tok], sems.at[_SEM_O, bo]
                    ).start()
                    pltpu.make_async_copy(
                        lsebuf.at[bo, i],
                        lse_hbm_ref.at[orig_tok],
                        sems.at[_SEM_LSE, bo],
                    ).start()

        def wait_send(r_start, bo):
            for i in range(batch_size):
                r = r_start + i

                @pl.when(r < row_end)
                def _wait_one():
                    pltpu.make_async_copy(
                        obuf.at[bo, i], o_hbm_ref.at[0], sems.at[_SEM_O, bo]
                    ).wait()
                    pltpu.make_async_copy(
                        lsebuf.at[bo, i], lse_hbm_ref.at[0], sems.at[_SEM_LSE, bo]
                    ).wait()

        def unpack_kv(bi, i, kv_len):
            nope = nbuf[bi, pl.ds(i * blk_per_row, blk_per_row)].reshape(
                width, nope_dim
            )
            nope = pltpu.bitcast(nope, jnp.float8_e4m3fn)
            if rbuf is not None:
                rope = rbuf[bi, pl.ds(i * blk_per_row, blk_per_row)].reshape(
                    width, kv_cache_utils.TILE_LANE_BYTES
                )
                rope = pltpu.bitcast(rope, jnp.float8_e4m3fn)
                kv = jnp.concatenate([nope, rope], axis=-1)
            else:
                kv = nope
            if kv.shape[-1] < head_dim:
                kv = jnp.pad(kv, ((0, 0), (0, head_dim - kv.shape[-1])))
            kv = jnp.where(lax.broadcasted_iota(jnp.int32, kv.shape, 0) < kv_len, kv, 0)
            return kv

        def step1_qk_softmax(q, kv, kv_len):
            s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
            s *= sm_scale
            if k_scale != 1.0:
                s *= k_scale
            s = jnp.where(
                lax.broadcasted_iota(jnp.int32, s.shape, 1) < kv_len, s, _F32_MIN
            )
            m = jnp.max(s, axis=1, keepdims=True)
            p = jnp.exp(s - m)
            l_sum = jnp.sum(p, axis=1, keepdims=True)
            return p, l_sum, m

        def step2_pv(p, kv, l_sum):
            pv = jnp.einsum("nm,md->nd", p, kv, preferred_element_type=jnp.float32)
            if k_scale != 1.0:
                pv *= k_scale
            return (pv * pltpu.reciprocal(l_sum, approx=True)).astype(q_dtype)

        @pl.when(count > 0)
        def _run_this_bucket():
            start_fetch(0, 0)

            def body(step_i, carry):
                bi = lax.rem(step_i, 2)
                next_bi = 1 - bi
                bo = bi
                r_start = row0 + step_i * batch_size

                @pl.when(step_i + 1 < num_steps)
                def _prefetch():
                    start_fetch(step_i + 1, next_bi)

                wait_fetch(bi)

                @pl.when(step_i >= 2)
                def _wait_prev_out():
                    wait_send(r_start - 2 * batch_size, bo)

                prev_p = None
                prev_kv = None
                prev_l = None
                prev_m = None
                prev_out = None

                for i in range(batch_size):
                    r = r_start + i
                    kv_len = sorted_lens_ref[r]
                    kv = unpack_kv(bi, i, kv_len)
                    q = qbuf[bi, i]
                    if prev_out is not None:
                        q = jnp.where(prev_out == jnp.inf, prev_out, q)
                    p, l_sum, m = step1_qk_softmax(q, kv, kv_len)

                    if prev_p is not None:
                        out = step2_pv(prev_p, prev_kv, prev_l)
                        obuf[bo, i - 1] = out
                        lsebuf[bo, i - 1] = prev_m + jnp.log(prev_l)
                        prev_out = out

                    prev_p = p
                    prev_kv = kv
                    prev_l = l_sum
                    prev_m = m

                out = step2_pv(prev_p, prev_kv, prev_l)
                obuf[bo, batch_size - 1] = out
                lsebuf[bo, batch_size - 1] = prev_m + jnp.log(prev_l)

                start_send(r_start, bo)
                return carry

            lax.fori_loop(0, num_steps, body, 0)

            @pl.when(num_steps >= 1)
            def _drain_last():
                last_step = num_steps - 1
                wait_send(row0 + last_step * batch_size, lax.rem(last_step, 2))

            @pl.when(num_steps >= 2)
            def _drain_prev():
                prev_step = num_steps - 2
                wait_send(row0 + prev_step * batch_size, lax.rem(prev_step, 2))

    for b_idx, (w, bpr, bs) in enumerate(bucket_specs):
        run_bucket(
            bucket_counts[b_idx],
            bucket_row_starts[b_idx],
            bucket_blk_starts[b_idx],
            w,
            bpr,
            bs,
        )


def _bucketed_attention_kernel_no_rope(
    order_ref,
    sorted_lens_ref,
    counts_ref,
    q_hbm_ref,
    nope_hbm_ref,
    lse_in_hbm_ref,
    o_hbm_ref,
    lse_hbm_ref,
    nbuf,
    qbuf,
    obuf,
    lsebuf,
    sems,
    *,
    bucket_specs: tuple[tuple[int, int, int], ...],
    sm_scale: float,
    k_scale: float,
):
    return _bucketed_attention_kernel(
        order_ref,
        sorted_lens_ref,
        counts_ref,
        q_hbm_ref,
        nope_hbm_ref,
        None,
        lse_in_hbm_ref,
        o_hbm_ref,
        lse_hbm_ref,
        nbuf,
        None,
        qbuf,
        obuf,
        lsebuf,
        sems,
        bucket_specs=bucket_specs,
        sm_scale=sm_scale,
        k_scale=k_scale,
    )


def _infer_bucketed_vmem_limit(
    *,
    max_blocks_per_dma: int,
    nope_shape: tuple[int, ...],
    nope_dtype,
    rope_shape: tuple[int, ...] | None,
    rope_dtype,
    num_heads: int,
    head_dim: int,
    q_dtype,
) -> int:
    """Right-size scoped VMEM so XLA MSA keeps headroom for async weight
    prefetches across the ragged sparse MLA call."""
    nbuf_bytes = (
        2 * max_blocks_per_dma * nope_shape[1] * nope_shape[2] * jnp.dtype(nope_dtype).itemsize
    )
    rbuf_bytes = (
        0
        if rope_shape is None
        else 2
        * max_blocks_per_dma
        * rope_shape[1]
        * rope_shape[2]
        * jnp.dtype(rope_dtype).itemsize
    )
    qo_bytes = 2 * 2 * _MAX_BATCH * num_heads * head_dim * jnp.dtype(q_dtype).itemsize
    lse_bytes = 2 * _MAX_BATCH * num_heads * 4
    # Add working-register + compiler scratch margin (min 16 MiB, cap 60 MiB).
    mib = 1 << 20
    est = nbuf_bytes + rbuf_bytes + qo_bytes + lse_bytes + 12 * mib
    limit = max(16 * mib, -(-int(est * 1.25) // mib) * mib)
    return min(60 * mib, limit)


def bucketed_attention_kernel(
    q: jax.Array,  # [total_T, H, D] (aliased in-place with output!)
    nope: jax.Array,  # u8[C_pad, base_block * 4, 128]
    rope: jax.Array | None,  # u8[C_pad, base_block, 128] or None when zero_rope
    lse: jax.Array,  # f32[total_T, H, 1] (aliased in-place!)
    order: jax.Array,  # i32[chunk_pad] (global original token indices)
    sorted_lens: jax.Array,  # i32[chunk_pad]
    counts: jax.Array,  # i32[num_buckets]
    *,
    bucket_specs: tuple[tuple[int, int, int], ...],
    max_blocks_per_dma: int,
    sm_scale: float,
    k_scale: float,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> tuple[jax.Array, jax.Array]:
    _, num_heads, head_dim = q.shape
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    if vmem_limit_bytes == DEFAULT_VMEM_LIMIT_BYTES:
        vmem_limit_bytes = _infer_bucketed_vmem_limit(
            max_blocks_per_dma=max_blocks_per_dma,
            nope_shape=nope.shape,
            nope_dtype=nope.dtype,
            rope_shape=None if rope is None else rope.shape,
            rope_dtype=None if rope is None else rope.dtype,
            num_heads=num_heads,
            head_dim=head_dim,
            q_dtype=q.dtype,
        )
    has_rope = rope is not None
    scratch = [
        pltpu.VMEM((2, max_blocks_per_dma, nope.shape[1], nope.shape[2]), nope.dtype),
    ]
    if has_rope:
        scratch.append(
            pltpu.VMEM(
                (2, max_blocks_per_dma, rope.shape[1], rope.shape[2]), rope.dtype
            )
        )
    scratch.extend(
        [
            pltpu.VMEM((2, _MAX_BATCH, num_heads, head_dim), q.dtype),
            pltpu.VMEM((2, _MAX_BATCH, num_heads, head_dim), q.dtype),
            pltpu.VMEM((2, _MAX_BATCH, num_heads, 1), jnp.float32),
            pltpu.SemaphoreType.DMA((_NUM_SEMS, _NUM_BUFS)),
        ]
    )
    name = f"MLA-bucketed-{len(bucket_specs)}b" + ("" if has_rope else "-norope")
    kernel_fn = (
        _bucketed_attention_kernel if has_rope else _bucketed_attention_kernel_no_rope
    )
    # Scalar prefetches: 0..2; HBM inputs: 3=q, 4=nope, (5=rope,) last=lse.
    hbm_args = (q, nope, rope, lse) if has_rope else (q, nope, lse)
    aliases = {3: 0, 6: 1} if has_rope else {3: 0, 5: 1}
    return pl.pallas_call(
        functools.partial(
            kernel_fn,
            bucket_specs=bucket_specs,
            sm_scale=sm_scale,
            k_scale=k_scale,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[hbm] * len(hbm_args),
            out_specs=[hbm, hbm],
            scratch_shapes=scratch,
        ),
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(lse.shape, lse.dtype),
        ],
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
    )(
        order,
        sorted_lens,
        counts,
        *hbm_args,
    )


def _attend_chunk_bucketed(
    q,
    lse,
    order_chunk,
    b_id_chunk,
    lens_chunk,
    phys_chunk,
    cache_nope,
    cache_rope,
    *,
    sm_scale: float,
    k_scale: float,
    gather_rope: bool,
):
    num_lanes = pltpu.get_tpu_info().num_lanes
    max_blocks_per_dma = MAX_WIDTH // num_lanes
    num_rows, width = phys_chunk.shape
    specs = _get_bucket_specs(width, num_lanes)
    counts, block_row, block_index, total_blocks = _chunk_schedule_from_sorted(
        b_id_chunk, width=width, num_lanes=num_lanes
    )

    per_row = width // num_lanes
    capacity = block_row.shape[0]
    rows = phys_chunk.reshape(num_rows * per_row, num_lanes)[
        block_row * per_row + block_index
    ]
    rows_pad = jnp.pad(rows, ((0, max_blocks_per_dma), (0, 0)))
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    skip_rope = (not gather_rope) and (q.shape[-1] == nope_dim)
    nope, rope = dsa_gather.dsa_gather(
        cache_nope,
        cache_rope,
        rows_pad.reshape(-1),
        num_valid_indices=total_blocks * num_lanes,
        num_row_subchunks=None,
        gather_rope=gather_rope,
        write_rope=not skip_rope,
    )
    cap_pad = capacity + max_blocks_per_dma
    nope_pad = nope.reshape(cap_pad, num_lanes * kv_cache_utils.WORD_BYTES, -1)
    rope_pad = (
        None
        if skip_rope or rope is None
        else rope.reshape(cap_pad, num_lanes, -1)
    )

    order_pad = jnp.pad(order_chunk, ((0, _MAX_BATCH),))
    lens_pad = jnp.pad(lens_chunk, ((0, _MAX_BATCH),))

    return bucketed_attention_kernel(
        q,
        nope_pad,
        rope_pad,
        lse,
        order_pad,
        lens_pad,
        counts,
        bucket_specs=specs,
        max_blocks_per_dma=max_blocks_per_dma,
        sm_scale=sm_scale,
        k_scale=k_scale,
    )


def sparse_attention_ragged(
    q: jax.Array,  # [T, H, head_dim]
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    topk_indices: jax.Array,  # i32[T, width]; left-compacted, -1 padded
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    k_scale: float,
    gather_rope: bool = True,
    chunk_rows: int = CHUNK_ROWS,
) -> tuple[jax.Array, jax.Array]:
    """Batched ragged sparse attention over 5 KV width buckets (width <= MAX_WIDTH)."""
    num_lanes = pltpu.get_tpu_info().num_lanes
    num_rows, num_heads, head_dim = q.shape
    width = topk_indices.shape[1]
    if width % num_lanes:
        raise ValueError(f"row width {width} must be a multiple of {num_lanes}")
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
    token_end = cu_q_lens[distribution[2]]
    kv_lens, physical = prepare_gather_indices(
        topk_indices,
        page_indices,
        cu_q_lens,
        page_size=cache_nope.shape[1],
        total_num_pages=cache_nope.shape[0],
    )
    kv_lens, physical = jax.lax.optimization_barrier(
        (kv_lens.astype(jnp.int32), physical)
    )

    order, sorted_b_id, sorted_lens, live = _global_bucket_sort(kv_lens, token_end)
    sorted_phys = physical[order]

    qp = prepare_q_inputs(q)
    lse = jnp.full((num_rows, qp.shape[1], 1), _F32_MIN, dtype=jnp.float32)
    for start in range(0, num_rows, chunk_rows):
        end = min(start + chunk_rows, num_rows)
        qp, lse = _attend_chunk_bucketed(
            qp,
            lse,
            order[start:end],
            sorted_b_id[start:end],
            sorted_lens[start:end],
            sorted_phys[start:end],
            cache_nope=cache_nope,
            cache_rope=cache_rope,
            sm_scale=sm_scale,
            k_scale=k_scale,
            gather_rope=gather_rope,
        )
    out = jnp.where(live[:, None, None], qp[:, :num_heads, :head_dim], 0)
    lse_out = jnp.where(live[:, None], lse[:, :num_heads, 0], _F32_MIN)
    return out.astype(q.dtype), lse_out
