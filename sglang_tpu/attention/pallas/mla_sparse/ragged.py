# SPDX-License-Identifier: Apache-2.0
"""Ragged Sparse MLA attention kernels:

1. Batched Ragged Sparse Attention for DCP (width <= 4096): global sort by KV
   length bucket, SparseCore ``dsa_gather`` per chunk, batched single-pass
   sparse attention per bucket (``bucketed_attention_kernel``).
2. Ragged per-row candidate counts for decode on a page-sharded latent cache
   (``kv_shard.py``): gather live blocks per bank via ``prepare_ragged_bank`` /
   ``ragged_row_plan`` and attend one or two banks in one softmax
   (``bucket_attention_kernel``).
"""

import functools
from typing import NamedTuple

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
# Gather subchunks per subcore (multiples of 4 = the gather's streams): 4 spreads a
# packed live prefix of a few thousand rows over all subcores. Read at trace time.
GATHER_SUBCHUNKS = 4
_F32_MIN = float(jnp.finfo(jnp.float32).min)
# Rows whose block DMAs are in flight ahead of the row being attended (row-bucket
# kernel): one row's compute (~0.3 us) is shorter than a DMA's latency.
ROW_PREFETCH = 7
# Rows of the kernel's table (i32[ROW_TABLE_ROWS, T]).
_R_TOKEN, _R_SRC0, _R_N0, _R_SRC1, _R_N1, _R_LEN0, _R_LEN1, ROW_TABLE_ROWS = range(8)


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
    rbuf,  # VMEM u8[2, max_blocks_per_dma, base_block, 128]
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
            rope = rbuf[bi, pl.ds(i * blk_per_row, blk_per_row)].reshape(
                width, kv_cache_utils.TILE_LANE_BYTES
            )
            rope = pltpu.bitcast(rope, jnp.float8_e4m3fn)
            kv = jnp.concatenate([nope, rope], axis=-1)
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


def bucketed_attention_kernel(
    q: jax.Array,  # [total_T, H, D] (aliased in-place with output!)
    nope: jax.Array,  # u8[C_pad, base_block * 4, 128]
    rope: jax.Array,  # u8[C_pad, base_block, 128]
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
    scratch = [
        pltpu.VMEM((2, max_blocks_per_dma, nope.shape[1], nope.shape[2]), nope.dtype),
        pltpu.VMEM((2, max_blocks_per_dma, rope.shape[1], rope.shape[2]), rope.dtype),
        pltpu.VMEM((2, _MAX_BATCH, num_heads, head_dim), q.dtype),
        pltpu.VMEM((2, _MAX_BATCH, num_heads, head_dim), q.dtype),
        pltpu.VMEM((2, _MAX_BATCH, num_heads, 1), jnp.float32),
        pltpu.SemaphoreType.DMA((_NUM_SEMS, _NUM_BUFS)),
    ]
    name = f"MLA-bucketed-{len(bucket_specs)}b"
    # Scalar prefetches: 0..2; HBM inputs: 3=q, 4=nope, 5=rope, 6=lse.
    return pl.pallas_call(
        functools.partial(
            _bucketed_attention_kernel,
            bucket_specs=bucket_specs,
            sm_scale=sm_scale,
            k_scale=k_scale,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[hbm] * 4,
            out_specs=[hbm, hbm],
            scratch_shapes=scratch,
        ),
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(lse.shape, lse.dtype),
        ],
        input_output_aliases={3: 0, 6: 1},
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
        q,
        nope,
        rope,
        lse,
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
    nope, rope = dsa_gather.dsa_gather(
        cache_nope,
        cache_rope,
        rows_pad.reshape(-1),
        num_valid_indices=total_blocks * num_lanes,
        num_row_subchunks=None,
        gather_rope=gather_rope,
    )
    cap_pad = capacity + max_blocks_per_dma
    nope_pad = nope.reshape(cap_pad, num_lanes * kv_cache_utils.WORD_BYTES, -1)
    rope_pad = rope.reshape(cap_pad, num_lanes, -1)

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


def _sparse_attention_ragged_dcp(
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


def row_tables(
    bank_lens: list[jax.Array],  # per bank: i32[T] live slots per row
    token_end: jax.Array,
    *,
    block: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Rows with a live block, in row order: ``(table i32[ROW_TABLE_ROWS, T],
    attended bool[T], rows i32)``; per row its token, each bank's first packed
    block (ragged_schedule order), block count and live slots."""
    num_rows = bank_lens[0].shape[0]
    zeros = jnp.zeros((num_rows,), jnp.int32)
    counts = [_live_blocks(lens, token_end, block) for lens in bank_lens]
    lens = list(bank_lens) + [zeros] * (2 - len(bank_lens))
    counts += [zeros] * (2 - len(counts))
    starts = [jnp.cumsum(c, dtype=jnp.int32) - c for c in counts]
    attended = (counts[0] + counts[1]) > 0
    dest = jnp.where(attended, jnp.cumsum(attended, dtype=jnp.int32) - 1, num_rows)
    cols = jnp.stack(
        [jnp.arange(num_rows, dtype=jnp.int32), starts[0], counts[0], starts[1],
         counts[1], lens[0], lens[1]]
    ).astype(jnp.int32)  # fmt: skip
    table = jnp.zeros((ROW_TABLE_ROWS, num_rows), jnp.int32)
    table = table.at[:, dest].set(cols, mode="drop")
    return table, attended, jnp.sum(attended.astype(jnp.int32))


def _bucket_kernel(
    table_ref,  # i32[ROW_TABLE_ROWS, T]
    rows_ref,  # i32[1]: rows with a live block
    q_hbm_ref,
    nope0_hbm_ref,
    rope0_hbm_ref,
    nope1_hbm_ref,
    rope1_hbm_ref,
    o_hbm_ref,
    lse_hbm_ref,
    nbuf,  # u8[S, max_blocks * block * WORD_BYTES, 128]; S = ROW_PREFETCH + 1 slots
    rbuf,  # u8[S, max_blocks * block, 128]
    q_ref,  # [S, H, D]
    o_ref,  # [S, H, D]
    lse_ref,  # f32[S, H, 1]
    sems,  # DMA[5, S]: kv nope, kv rope, q, o, lse
    *,
    block: int,
    buckets: tuple[int, ...],
    sm_scale: float,
    k_scale: float,
):
    _, num_heads, head_dim = q_hbm_ref.shape
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    rows_b4 = block * kv_cache_utils.WORD_BYTES
    q_dtype = q_hbm_ref.dtype
    num_live = rows_ref[0]
    num_slots = nbuf.shape[0]

    def block_copies(bank, src, slot, j):
        nope, rope = (
            (nope0_hbm_ref, rope0_hbm_ref)
            if bank == 0
            else (nope1_hbm_ref, rope1_hbm_ref)
        )
        return (
            pltpu.make_async_copy(nope.at[src], nbuf.at[slot, pl.ds(j * rows_b4, rows_b4)], sems.at[0, slot]),
            pltpu.make_async_copy(rope.at[src], rbuf.at[slot, pl.ds(j * block, block)], sems.at[1, slot]),
        )  # fmt: skip

    def q_copy(row, slot):
        return pltpu.make_async_copy(
            q_hbm_ref.at[row], q_ref.at[slot], sems.at[2, slot]
        )

    def out_copies(row, slot):
        return (
            pltpu.make_async_copy(o_ref.at[slot], o_hbm_ref.at[row], sems.at[3, slot]),
            pltpu.make_async_copy(lse_ref.at[slot], lse_hbm_ref.at[row], sems.at[4, slot]),
        )  # fmt: skip

    def issue(k, slot):
        n0 = table_ref[_R_N0, k]

        def bank_blocks(bank, src0, offset):
            def one(j, carry):
                for cp in block_copies(bank, src0 + j, slot, offset + j):
                    cp.start()
                return carry

            return one

        lax.fori_loop(0, n0, bank_blocks(0, table_ref[_R_SRC0, k], 0), 0)
        lax.fori_loop(
            0, table_ref[_R_N1, k], bank_blocks(1, table_ref[_R_SRC1, k], n0), 0
        )
        q_copy(table_ref[_R_TOKEN, k], slot).start()

    def wait(k, slot):
        def one(j, carry):
            for cp in block_copies(0, 0, slot, 0):  # waits count bytes
                cp.wait()
            return carry

        lax.fori_loop(0, table_ref[_R_N0, k] + table_ref[_R_N1, k], one, 0)
        q_copy(0, slot).wait()

    def attend(k, slot, width):
        n0 = table_ref[_R_N0, k]
        len0 = table_ref[_R_LEN0, k]
        len1 = table_ref[_R_LEN1, k]
        start1 = n0 * block

        def live(pos):  # bank 0's slots first, bank 1's from its first block
            return (pos < len0) | ((pos >= start1) & (pos - start1 < len1))

        nope = nbuf[slot, pl.ds(0, width * kv_cache_utils.WORD_BYTES)].reshape(
            width, nope_dim
        )
        nope = pltpu.bitcast(nope, jnp.float8_e4m3fn)
        rope = pltpu.bitcast(rbuf[slot, pl.ds(0, width)], jnp.float8_e4m3fn)
        kv = jnp.concatenate([nope, rope], axis=-1)
        if kv.shape[-1] < head_dim:
            kv = jnp.pad(kv, ((0, 0), (0, head_dim - kv.shape[-1])))
        kv = jnp.where(live(lax.broadcasted_iota(jnp.int32, kv.shape, 0)), kv, 0)
        q = q_ref[slot]
        s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
        s *= sm_scale
        if k_scale != 1.0:
            s *= k_scale
        s = jnp.where(live(lax.broadcasted_iota(jnp.int32, s.shape, 1)), s, _F32_MIN)
        m = jnp.max(s, axis=1, keepdims=True)
        p = jnp.exp(s - m)
        l_sum = jnp.sum(p, axis=1, keepdims=True)
        pv = jnp.einsum("nm,md->nd", p, kv, preferred_element_type=jnp.float32)
        if k_scale != 1.0:
            pv *= k_scale
        o_ref[slot] = (pv * pltpu.reciprocal(l_sum, approx=True)).astype(q_dtype)
        lse_ref[slot] = m + jnp.log(l_sum)

    def body(k, carry):
        slot = lax.rem(k, num_slots)
        ahead = k + num_slots - 1

        @pl.when(ahead < num_live)
        def _prefetch():
            issue(ahead, lax.rem(ahead, num_slots))

        wait(k, slot)

        @pl.when(k >= num_slots)
        def _slot_free():
            for cp in out_copies(0, slot):
                cp.wait()

        blocks = table_ref[_R_N0, k] + table_ref[_R_N1, k]
        lower = 0
        for bucket in buckets:
            pl.when((blocks > lower) & (blocks <= bucket))(
                functools.partial(attend, k, slot, bucket * block)
            )
            lower = bucket
        for cp in out_copies(table_ref[_R_TOKEN, k], slot):
            cp.start()
        return carry

    @pl.when(num_live > 0)
    def _run():
        for j in range(num_slots - 1):
            pl.when(j < num_live)(functools.partial(issue, j, j))
        lax.fori_loop(0, num_live, body, 0)
        # Each used slot still has its last row's output copies in flight.
        for j in range(num_slots):

            @pl.when(j < num_live)
            def _drain():
                for cp in out_copies(0, j):
                    cp.wait()


def bucket_attention_kernel(
    q: jax.Array,  # [T, H, D], D a multiple of 128
    banks: list[tuple[jax.Array, jax.Array]],  # per bank: gathered (nope, rope)
    table: jax.Array,  # row_tables
    rows: jax.Array,  # i32
    *,
    block: int,
    max_blocks: int,
    sm_scale: float,
    k_scale: float,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> tuple[jax.Array, jax.Array]:
    """``(out [T, H, D], lse f32[T, H, 1])``: one softmax per table row over a
    bucket of its blocks; rows with no block are left unwritten (the caller masks
    them)."""
    num_rows, num_heads, head_dim = q.shape
    nope0, rope0 = banks[0]
    nope1, rope1 = banks[-1]
    buckets = tuple(sorted({b for b in (1, 2, 4, 8) if b < max_blocks} | {max_blocks}))
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    slots = ROW_PREFETCH + 1
    scratch = [
        pltpu.VMEM((slots, max_blocks * nope0.shape[1], nope0.shape[2]), nope0.dtype),
        pltpu.VMEM((slots, max_blocks * rope0.shape[1], rope0.shape[2]), rope0.dtype),
        pltpu.VMEM((slots, num_heads, head_dim), q.dtype),
        pltpu.VMEM((slots, num_heads, head_dim), q.dtype),
        pltpu.VMEM((slots, num_heads, 1), jnp.float32),
        pltpu.SemaphoreType.DMA((5, slots)),
    ]
    name = f"MLA-ragged-rows-b{block}-k{len(banks)}-m{max_blocks}-s{slots}"
    return pl.pallas_call(
        functools.partial(
            _bucket_kernel,
            block=block,
            buckets=buckets,
            sm_scale=sm_scale,
            k_scale=k_scale,
        ),  # fmt: skip
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[hbm] * 5,
            out_specs=[hbm, hbm],
            scratch_shapes=scratch,
        ),
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct((num_rows, num_heads, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
    )(
        table,
        jnp.reshape(rows, (1,)).astype(jnp.int32),
        q,
        nope0,
        rope0,
        nope1,
        rope1,
    )


def gather_ragged_blocks(
    cache_nope: jax.Array,  # u8[pages, page_size, 4, 128]
    cache_rope: jax.Array,  # u8[pages, page_size // 4, 4, 128]
    rows: jax.Array,  # i32[C * block]; RaggedPrep.rows
    total: jax.Array,  # i32: live blocks
    *,
    block: int,
    gather_rope: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """The scheduled blocks' rows, packed: (u8[C, block * 4, 128], u8[C, block, 128])."""
    capacity = rows.shape[0] // block
    nope, rope = dsa_gather.dsa_gather(
        cache_nope,
        cache_rope,
        rows,
        num_valid_indices=total * block,
        num_row_subchunks=GATHER_SUBCHUNKS,
        gather_rope=gather_rope,
    )
    return (
        nope.reshape(capacity, block * kv_cache_utils.WORD_BYTES, -1),
        rope.reshape(capacity, block, -1),
    )


class RaggedPrep(NamedTuple):
    """One bank's gather plan (``prepare_ragged_bank``). It depends only on the
    bank's rows and page table, so layers attending the same rows can share one."""

    kv_lens: jax.Array  # i32[T]: live slots per row
    rows: jax.Array  # i32[C * block]: cache rows of the scheduled blocks, packed
    total: jax.Array  # i32: live blocks


class RowPlan(NamedTuple):
    """The attention kernel's rows over a call's banks (``ragged_row_plan``)."""

    table: jax.Array  # i32[ROW_TABLE_ROWS, T]
    attended: jax.Array  # bool[T]: rows with a live block
    rows: jax.Array  # i32: rows with a live block


class RaggedBank(NamedTuple):
    """One bank: a TensorCore-layout cache and its packed rows (RaggedPrep)."""

    cache_nope: jax.Array  # u8[pages, page_size, 4, 128]
    cache_rope: jax.Array  # u8[pages, page_size // 4, 4, 128]
    rows: jax.Array  # i32[C * block]
    total: jax.Array  # i32: live blocks
    gather_rope: bool = True


def prepare_ragged_bank(
    rows: jax.Array,  # i32[T, width]: positions, -1 padded
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    page_size: int,
    total_num_pages: int,
    block: int,
    kv_shards: tuple[int, int] | None = None,
    kv_shard_role: jax.Array | None = None,
) -> RaggedPrep:
    """The gather plan of one bank whose rows index ``page_indices``."""
    num_rows, width = rows.shape
    if width % block:
        raise ValueError(f"row width {width} is not a multiple of block {block}")
    kv_lens, physical = prepare_gather_indices(
        rows,
        page_indices,
        cu_q_lens,
        page_size=page_size,
        total_num_pages=total_num_pages,
        kv_shards=kv_shards,
        kv_shard_role=kv_shard_role,
    )
    # Materialize: without it XLA fused the [T, width] row count into each of the
    # schedule's T * width / block entries (a 36 us fusion at T = 64).
    kv_lens, physical = jax.lax.optimization_barrier(
        (kv_lens.astype(jnp.int32), physical)
    )
    block_row, block_index, _, total = ragged_schedule(
        kv_lens, cu_q_lens[distribution[2]], block=block, width=width
    )
    per_row = width // block
    packed = physical.reshape(num_rows * per_row, block)[
        block_row * per_row + block_index
    ]
    return RaggedPrep(kv_lens, packed.reshape(-1), total)


def ragged_row_plan(
    bank_lens: list[jax.Array],  # per bank: RaggedPrep.kv_lens
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    block: int,
) -> RowPlan:
    return RowPlan(*row_tables(bank_lens, cu_q_lens[distribution[2]], block=block))


def _sparse_attention_ragged_banks(
    q: jax.Array,  # [T, H, head_dim]
    banks: list[RaggedBank],  # 1 or 2; one softmax over all of them
    plan: RowPlan,
    *,
    sm_scale: float,
    k_scale: float,
    block: int,
) -> tuple[jax.Array, jax.Array]:
    """``sparse_ragged_paged_attention(..., return_lse=True)`` for a decode-sized
    batch, gathering and attending only each row's live blocks of every bank.

    Returns ``(out [T, H, head_dim], lse f32[T, H])``. A row with no live entry
    gets out 0 and lse at the f32 floor, as the per-query kernel gives it.
    """
    num_rows, num_heads, head_dim = q.shape
    gathered = [
        gather_ragged_blocks(
            bank.cache_nope,
            bank.cache_rope,
            bank.rows,
            bank.total,
            block=block,
            gather_rope=bank.gather_rope,
        )
        for bank in banks
    ]
    max_blocks = sum(bank.rows.shape[0] // (num_rows * block) for bank in banks)
    out, lse = bucket_attention_kernel(
        prepare_q_inputs(q), gathered, plan.table, plan.rows, block=block,
        max_blocks=max_blocks, sm_scale=sm_scale, k_scale=k_scale,
    )  # fmt: skip
    out = jnp.where(plan.attended[:, None, None], out[:, :num_heads, :head_dim], 0)
    lse = jnp.where(plan.attended[:, None], lse[:, :num_heads, 0], _F32_MIN)
    return out.astype(q.dtype), lse


def sparse_attention_ragged(
    q: jax.Array,
    *args,
    **kwargs,
) -> tuple[jax.Array, jax.Array]:
    """Dispatch between the page-sharded multi-bank ragged kernel and the DCP
    bucketed ragged kernel."""
    if (
        (args and isinstance(args[0], (list, tuple)))
        or "banks" in kwargs
        or "plan" in kwargs
    ):
        return _sparse_attention_ragged_banks(q, *args, **kwargs)
    return _sparse_attention_ragged_dcp(q, *args, **kwargs)
