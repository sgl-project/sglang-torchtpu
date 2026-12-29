# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/mla/sparse/kernel.py
"""TPU-Friendly MLA Ragged Paged Attention kernel - GLM5.2 DeepSeek Sparse Attention."""

import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.mla_sparse import (
    dsa_gather,
    kv_cache_utils,
    native_sc_gather,
)

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
TENSORCORE_CACHE_LAYOUT = "tensorcore"
SPARSECORE_CACHE_LAYOUT = "sparsecore"
DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE = 64
DEFAULT_ATTENTION_KERNEL_BATCH_SIZE = 16
# The native SparseCore gather's unit, which `topk_cap` must be a multiple of.
GATHER_ATOM_ROWS = native_sc_gather.OCCURRENCES_PER_ATOM
FP8_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
# FP8 QK/PV needs whole 8-bit sublane tiles of query rows (heads).
FP8_QKPV_MIN_HEADS = 32


def fp8_qkpv_enabled(num_q_heads: int, fp8_qkpv: bool | None) -> bool:
    """FP8 QK/PV for a call with ``num_q_heads`` heads; None reads SGLANG_TPU_DSA_FP8_QK_PV."""
    if fp8_qkpv is None:
        from sglang_tpu.envs import envs

        fp8_qkpv = envs.SGLANG_TPU_DSA_FP8_QK_PV.get()
    return bool(fp8_qkpv) and num_q_heads % FP8_QKPV_MIN_HEADS == 0


def cdiv(a, b):
    assert b != 0
    return (a + b - 1) // b


def align_to(x, a):
    return cdiv(x, a) * a


def get_dtype_bitwidth(dtype):
    return jax.dtypes.itemsize_bits(dtype)


def get_dtype_packing(dtype):
    bits = get_dtype_bitwidth(dtype)
    return 32 // bits


def _largest_divisor(x: int, cap: int) -> int:
    """Largest divisor of ``x`` that is <= ``cap``."""
    for candidate in range(min(x, cap), 0, -1):
        if x % candidate == 0:
            return candidate
    return 1


_GATHER_PAGE_CHUNK = 128
# Rows of an int32 (8, 128) VMEM tile: the page table is read 8 chunks of one sequence at a
# time.
_PAGE_TABLE_TILE_CHUNKS = 8


def _lane_gather(window_chunk: jax.Array, lane: jax.Array) -> jax.Array:
    """``out[t, j] = window_chunk[t, lane[t, j]]``: one XLU lane gather per (8, 128) vreg.

    ``lane`` is promised to be in ``[0, 128)``, so no clamping or negative-index wrap is emitted.
    """
    dimension_numbers = lax.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(1,),
        start_index_map=(1,),
        operand_batching_dims=(0,),
        start_indices_batching_dims=(0,),
    )
    return lax.gather(
        window_chunk,
        lane[..., None],
        dimension_numbers,
        slice_sizes=(1, 1),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _split_logical_pages(logical: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Splits logical page ids into (lane within a 128-page chunk, chunk index).

    Done once per token block, so each chunk step is just a gather and a compare-select, and
    nothing but the output has to stay live across the gather.
    """
    return (
        logical & (_GATHER_PAGE_CHUNK - 1),
        logical >> (_GATHER_PAGE_CHUNK.bit_length() - 1),
    )


def _gather_page_ids_kernel(windows_ref, logical_ref, out_ref, *, num_chunks):
    lane, chunk = _split_logical_pages(logical_ref[...])  # i32[block_tokens, topk]
    out = jnp.zeros_like(lane)
    for c in range(num_chunks):
        window_chunk = windows_ref[
            :, c * _GATHER_PAGE_CHUNK : (c + 1) * _GATHER_PAGE_CHUNK
        ]  # i32[block_tokens, 128]
        out = jnp.where(chunk == c, _lane_gather(window_chunk, lane), out)
    out_ref[...] = out


def _gather_page_chunk_step_cycles(block_tokens: int, topk: int) -> float:
    """Cycles of one chunk step for one token block, from the TensorCore LLO schedule on tpu7x.

    A chunk step is bound by the cross-lane unit (XLU): one lane gather per (8, 128) vreg of the
    block's top-k indices.

    Args:
      block_tokens: Query tokens per grid step.
      topk: Top-k page ids per query token.

    Returns:
      Cycles the busier XLU spends on one 128-page chunk step of one token block.
    """
    num_vregs = cdiv(block_tokens, 8) * cdiv(topk, _GATHER_PAGE_CHUNK)
    # The permute reserves an XLU for 4 cycles and the all-sublanes set-pattern for 4 more, but
    # every chunk gathers with the same lane indices, so the compiler reuses about a quarter of
    # the patterns (187 set-patterns for 256 gathers in a 16-chunk body): ~7 cycles per gather.
    gather_cycles = 7
    # Share of the gathers that lands on the busier of the two XLUs: the compiler assigns these
    # independent gathers about 1:2, which makes the busier XLU the critical path.
    # NOTE(b/586649669): 1/2 once the assignment is balanced.
    busier_xlu_share = 2 / 3
    return num_vregs * busier_xlu_share * gather_cycles


def _gather_page_chunks_per_iteration(
    num_chunks: int,
    block_tokens: int,
    topk: int,
    nblocks: int,
    *,
    table_in_vmem: bool = False,
) -> int | None:
    """Chunks per loop iteration for the bounded kernel, or None to use the unrolled kernel.

    Picks the option with the lowest expected cycles per token block, assuming the number of
    chunks ``c`` a block needs is uniform over ``1..num_chunks``. Both kernels wait at least
    for the step's DMAs (``floor``); on top of a fixed part, the unrolled kernel runs every
    chunk step and the bounded kernel pays a per-call ``setup`` across ``nblocks`` and runs
    ``ceil(c / g)`` iterations of ``g`` steps:

      unrolled: max(floor, fixed + num_chunks * u)
      bounded:  setup / nblocks + max(floor, fixed + ceil(c / g) * (o + g * u))

    With the page table resident in VMEM (``table_in_vmem``), a grid step no longer DMAs a
    page-table row, so ``floor`` loses its per-chunk term, and chunks are read as aligned
    (8, 128) tiles of 8 chunks, so a loop iteration covers a multiple of 8 chunks; the one
    exception is a single iteration over the whole table (``g = num_chunks``, the unrolled
    kernel's equivalent), which steps only through the table's chunks.

    Args:
      num_chunks: Width of a page-table row in 128-page chunks (static, from
        ``context_length``).
      block_tokens: Query tokens per grid step.
      topk: Top-k page ids per query token.
      nblocks: Token blocks per kernel call (``padded_tokens // block_tokens``).
      table_in_vmem: Whether the kernel reads the page table from VMEM
        (``_gather_page_ids_vmem_table_kernel``).

    Returns:
      The number of chunk steps to unroll per ``fori_loop`` iteration of the bounded kernel,
      or None if the unrolled kernel is expected to be cheaper (never None with
      ``table_in_vmem``).
    """
    u = _gather_page_chunk_step_cycles(block_tokens, topk)
    # Per-iteration overhead of the fori_loop: the last gather's push-to-pop latency plus the
    # final select and copies (44-49 bundles after the last XLU issue in every loop body), plus
    # about as much loop control that the static schedule does not show (per-iteration time
    # over 8, 11, 16 and 22 chunks per iteration fits this + 73 cycles per chunk).
    o = 100
    # Per-step work outside the chunk steps: load and split the block's top-k tile, store its
    # output tile, drain the last gathers (both kernels' time fits this + chunk steps).
    fixed = 330
    # A grid step also waits on its DMAs (top-k tile in, output tile out): a 1-chunk step takes
    # ~1030 cycles although its body is ~120 bundles.
    floor = 1030
    if table_in_vmem:
        tile = _PAGE_TABLE_TILE_CHUNKS
        best_cycles, best_g = float("inf"), None
        candidates = [*range(tile, num_chunks, tile), num_chunks]
        setup_per_block = 0.0
    else:
        # If not table_in_vmem, each chunk needs ~10 cycles for the page-table row (4 KB per
        # 128-page chunk per block; ~1700 cycles at 64 chunks), and the bounded kernel adds a
        # per-call setup that the unrolled kernel avoids: a separate XLA max-reduction over
        # ``logical`` (``chunks_needed``, ~2600 cycles) plus the HBM-to-SMEM scalar-prefetch
        # DMA wait before step 0 (~1000 cycles).
        floor += 10 * num_chunks
        best_cycles, best_g = max(floor, fixed + num_chunks * u), None
        candidates = range(1, num_chunks)
        setup_per_block = 3600 / nblocks
    for g in candidates:
        cycles = setup_per_block + (
            sum(
                max(floor, fixed + -(-c // g) * (o + g * u))
                for c in range(1, num_chunks + 1)
            )
            / num_chunks
        )
        if cycles < best_cycles:
            best_cycles, best_g = cycles, g
    return best_g


def _gather_page_ids_bounded_kernel(
    nchunks_ref, windows_ref, logical_ref, out_ref, *, chunks_per_iteration, num_chunks
):
    """Visits only the chunks up to each token block's largest logical page.

    ``chunks_per_iteration`` chunks are unrolled per loop iteration so the loop overhead is
    amortized; tail steps past the table repeat its last chunk, which selects the same values.
    """
    lane, chunk = _split_logical_pages(logical_ref[...])  # i32[block_tokens, topk]
    g = chunks_per_iteration

    def body(i, out):
        for j in range(g):
            c = jnp.minimum(i * g + j, num_chunks - 1)
            start = pl.multiple_of(c * _GATHER_PAGE_CHUNK, _GATHER_PAGE_CHUNK)
            window_chunk = windows_ref[:, pl.ds(start, _GATHER_PAGE_CHUNK)]
            out = jnp.where(chunk == c, _lane_gather(window_chunk, lane), out)
        return out

    num_iterations = (nchunks_ref[pl.program_id(0)] + g - 1) // g
    out_ref[...] = lax.fori_loop(0, num_iterations, body, jnp.zeros_like(lane))


def _gather_page_ids_vmem_table_kernel(
    nchunks_ref,  # SMEM i32[num_blocks]: chunks each token block needs
    seq_ids_ref,  # SMEM i32[padded_tokens]: sequence id of each token
    page_table_ref,  # VMEM i32[max_num_seqs, padded_chunks, 128]: whole page table
    logical_ref,  # VMEM i32[num_tokens_per_block, topk]: this block's logical page ids
    out_ref,  # VMEM i32[num_tokens_per_block, topk]: this block's physical page ids
    *,
    chunks_per_iteration,
    num_chunks,
):
    """Bounded kernel that reads the page table from VMEM instead of a per-token row.

    ``page_table_ref`` is the whole table as i32[max_num_seqs, padded_chunks, 128], so a
    sequence's 8 consecutive chunks are one aligned (8, 128) tile and only the tiles a block
    visits are read. A block of one sequence broadcasts each tile row to all its tokens; a block
    spanning sequences builds each chunk's window from its tokens' tiles.

    ``chunks_per_iteration`` is a multiple of 8, or ``num_chunks`` for a single iteration over
    the whole table, which skips the padding chunks of its last tile.
    """
    # Grid step: one block of num_tokens_per_block query tokens.
    block_idx = pl.program_id(0)
    num_tokens_per_block = out_ref.shape[0]
    tile_size = _PAGE_TABLE_TILE_CHUNKS
    last_tile_start = page_table_ref.shape[1] - tile_size
    g = chunks_per_iteration
    # i32[num_tokens_per_block, topk] each.
    lane, chunk = _split_logical_pages(logical_ref[...])
    seq_ids = [
        seq_ids_ref[block_idx * num_tokens_per_block + r]
        for r in range(num_tokens_per_block)
    ]
    row = lax.broadcasted_iota(jnp.int32, (num_tokens_per_block, _GATHER_PAGE_CHUNK), 0)
    one_seq = seq_ids[0] == seq_ids[1]
    for r in range(2, num_tokens_per_block):
        one_seq = jnp.logical_and(one_seq, seq_ids[0] == seq_ids[r])

    def make_body(token_seq_ids):
        def body(i, out):
            for k in range(cdiv(g, tile_size)):
                # Tail tiles past the table repeat its last tile, which selects the same values.
                c0 = pl.multiple_of(
                    jnp.minimum(i * g + k * tile_size, last_tile_start), tile_size
                )
                tiles = [
                    page_table_ref[s, pl.ds(c0, tile_size), :] for s in token_seq_ids
                ]
                # Only a whole-table iteration (g == num_chunks) has a partial tile.
                for j in range(min(tile_size, g - k * tile_size)):
                    window_chunk = jnp.broadcast_to(tiles[0][j : j + 1], row.shape)
                    for r in range(1, len(tiles)):
                        window_chunk = jnp.where(
                            row == r,
                            jnp.broadcast_to(tiles[r][j : j + 1], row.shape),
                            window_chunk,
                        )
                    out = jnp.where(
                        chunk == c0 + j, _lane_gather(window_chunk, lane), out
                    )
            return out

        return body

    num_iterations = (nchunks_ref[block_idx] + g - 1) // g

    @pl.when(one_seq)
    def _():
        out_ref[...] = lax.fori_loop(
            0, num_iterations, make_body(seq_ids[:1]), jnp.zeros_like(lane)
        )

    @pl.when(jnp.logical_not(one_seq))
    def _():
        out_ref[...] = lax.fori_loop(
            0, num_iterations, make_body(seq_ids), jnp.zeros_like(lane)
        )


def _page_table_fits_in_vmem(
    max_num_seqs: int,
    padded_chunks: int,
    padded_tokens: int,
    block_tokens: int,
    topk: int,
) -> bool:
    """Whether ``_gather_page_ids_vmem_table_kernel`` fits this TPU's VMEM and SMEM.

    Args:
      max_num_seqs: Rows of the page table.
      padded_chunks: Width of a page-table row in 128-page chunks, a multiple of 8.
      padded_tokens: Query tokens, a multiple of ``block_tokens``.
      block_tokens: Query tokens per grid step.
      topk: Top-k page ids per query token.

    Returns:
      True if the single-buffered page table plus the double-buffered top-k and output blocks
      fit in the default scoped VMEM limit, and the per-token sequence ids plus per-block chunk
      counts fit in SMEM.
    """
    info = pltpu.get_tpu_info()
    vmem = 4 * (
        max_num_seqs * padded_chunks * _GATHER_PAGE_CHUNK + 2 * 2 * block_tokens * topk
    )
    smem = 4 * (padded_tokens + padded_tokens // block_tokens)
    # Stay within the default scoped VMEM limit (half of VMEM): raising the limit to all of VMEM
    # made this kernel ~4x slower on short tables on tpu7x.
    # Same SMEM reserve as the batched RPA schedule (batched_rpa/configs.py).
    return (
        vmem <= info.vmem_capacity_bytes // 2
        and smem <= info.smem_capacity_bytes - 32 * 1024
    )


def gather_page_ids(
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    seq_page_ids: jax.Array,  # i32[num_tokens, topk]  (logical page within seq)
    seq_ids_segment: jax.Array,  # i32[num_tokens]  (token -> seq id)
    max_num_seqs: int,
    *,
    block_tokens: int = 8,
) -> jax.Array:
    """Gathers physical page ids for the CSA top-k tokens."""
    num_tokens, topk = seq_page_ids.shape
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    num_chunks = cdiv(pages_per_seq, _GATHER_PAGE_CHUNK)
    padded_pps = num_chunks * _GATHER_PAGE_CHUNK
    padded_tokens = align_to(num_tokens, block_tokens)
    nblocks = padded_tokens // block_tokens

    def chunks_needed(logical):
        """i32[nblocks]: chunks up to each block's largest logical page."""
        return (
            logical.reshape(nblocks, block_tokens * topk).max(axis=1)
            // _GATHER_PAGE_CHUNK
            + 1
        ).astype(jnp.int32)

    padded_chunks = align_to(num_chunks, _PAGE_TABLE_TILE_CHUNKS)
    # Load the whole page table into VMEM once per call when it is smaller than the per-token
    # rows it replaces (fewer sequences than tokens, i.e. prefill) and fits. With a token per
    # sequence (decode), the rows are no bigger and every token block mixes sequences, so the
    # row-window kernels are cheaper.
    if max_num_seqs < num_tokens and _page_table_fits_in_vmem(
        max_num_seqs, padded_chunks, padded_tokens, block_tokens, topk
    ):
        pad = padded_tokens - num_tokens
        logical = jnp.pad(
            jnp.clip(seq_page_ids, 0, pages_per_seq - 1), ((0, pad), (0, 0))
        )
        seq_ids = jnp.pad(seq_ids_segment.astype(jnp.int32), (0, pad))
        page_table = jnp.pad(
            page_indices.reshape(max_num_seqs, pages_per_seq),
            ((0, 0), (0, padded_chunks * _GATHER_PAGE_CHUNK - pages_per_seq)),
        ).reshape(max_num_seqs, padded_chunks, _GATHER_PAGE_CHUNK)
        chunks_per_iteration = _gather_page_chunks_per_iteration(
            num_chunks, block_tokens, topk, nblocks, table_in_vmem=True
        )
        out = pl.pallas_call(
            functools.partial(
                _gather_page_ids_vmem_table_kernel,
                chunks_per_iteration=chunks_per_iteration,
                num_chunks=num_chunks,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[
                    # Same block every step: fetched once, so one buffer is enough.
                    pl.BlockSpec(
                        page_table.shape,
                        lambda t, n, s: (0, 0, 0),
                        pipeline_mode=pl.Buffered(1),
                    ),
                    pl.BlockSpec((block_tokens, topk), lambda t, n, s: (t, 0)),
                ],
                out_specs=pl.BlockSpec((block_tokens, topk), lambda t, n, s: (t, 0)),
                grid=(nblocks,),
            ),
            out_shape=jax.ShapeDtypeStruct((padded_tokens, topk), jnp.int32),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
            ),
            name="gather_page_ids_vmem_table",
        )(chunks_needed(logical), seq_ids, page_table, logical)
        return out[:num_tokens]

    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))
    # Per-token page-table window. This is a whole-row gather.
    windows = page_table[seq_ids_segment]  # i32[num_tokens, padded_pps]
    logical = jnp.clip(seq_page_ids, 0, pages_per_seq - 1)

    if padded_tokens != num_tokens:
        pad = padded_tokens - num_tokens
        windows = jnp.pad(windows, ((0, pad), (0, 0)))
        logical = jnp.pad(logical, ((0, pad), (0, 0)))

    chunks_per_iteration = _gather_page_chunks_per_iteration(
        num_chunks, block_tokens, topk, nblocks
    )
    if chunks_per_iteration is not None:
        out = pl.pallas_call(
            functools.partial(
                _gather_page_ids_bounded_kernel,
                chunks_per_iteration=chunks_per_iteration,
                num_chunks=num_chunks,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[
                    pl.BlockSpec((block_tokens, padded_pps), lambda t, n: (t, 0)),
                    pl.BlockSpec((block_tokens, topk), lambda t, n: (t, 0)),
                ],
                out_specs=pl.BlockSpec((block_tokens, topk), lambda t, n: (t, 0)),
                grid=(nblocks,),
            ),
            out_shape=jax.ShapeDtypeStruct((padded_tokens, topk), jnp.int32),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
            ),
            name="gather_page_ids_bounded",
        )(chunks_needed(logical), windows, logical)
        return out[:num_tokens]

    out = pl.pallas_call(
        functools.partial(_gather_page_ids_kernel, num_chunks=num_chunks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((block_tokens, padded_pps), lambda t: (t, 0)),
                pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
            ],
            out_specs=pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
            grid=(padded_tokens // block_tokens,),
        ),
        out_shape=jax.ShapeDtypeStruct((padded_tokens, topk), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
        ),
        name="gather_page_ids",
    )(windows, logical)
    return out[:num_tokens]


def _attention_kernel(
    # Prefetch
    kv_lens_ref,  # [max_num_tokens] valid top-k count per query token
    start_end_seq_idx_ref,  # [2] (start_seq_idx, end_seq_idx)
    sem_ids_ref,  # [2] (bi_sem_idx, bo_sem_idx)
    # Input
    q_hbm_ref,  # [max_num_tokens, num_q_heads, head_dim]
    # [num_tokens, topk * WORD_BYTES, TILE_LANE_BYTES] (gathered, raw tiles)
    cache_kv_nope_hbm_ref,
    cache_kv_rope_hbm_ref,  # [num_tokens, topk, rope_dim] (gathered)
    # Output (+ scratch) refs are positional and their count depends on
    # `return_lse`, so they arrive packed and are unpacked below.
    *refs,
    sm_scale: float,
    k_scale: float = 1.0,
    batch_size: int = 1,
    preserve_suffix: bool = False,
    return_lse: bool = False,
    sparsecore_layout: bool = False,
    capped_windows: int | None = None,
    fp8_qkpv: bool = False,
):
    # Capped mode (`capped_windows` = W set, SparseCore layout only): the
    # gathered buffers hold W windows of `bkv_sz` rows per token, window-major
    # (`[W * chunk, bkv_sz, ...]`), and the pipelined body attends window 0
    # exactly like the uncapped path. Tokens with more than `bkv_sz` live rows
    # are recomputed over all their windows by an online-softmax fix-up with
    # double-buffered window DMAs (two-slot scratch trails the usual scratch).
    fix_refs = None
    if capped_windows is not None:
        assert sparsecore_layout
        fix_refs = refs[-6:]
        refs = refs[:-6]
    if return_lse:
        (
            _lse_in_hbm_ref,  # aliased with lse_hbm_ref; never read
            o_hbm_ref,  # [max_num_tokens, num_q_heads, head_dim]
            lse_hbm_ref,  # f32[max_num_tokens, num_q_heads, 1]
            bkv_nope_x2_ref,  # [2, bsz, topk * WORD_BYTES, TILE_LANE_BYTES]
            bkv_rope_x2_ref,  # [2, bsz, topk, rope_dim]
            bq_x2_ref,  # [2, bsz, num_q_heads, head_dim]
            bo_x2_ref,  # [2, bsz, num_q_heads, head_dim]
            blse_x2_ref,  # f32[2, bsz, num_q_heads, 1]
            sems,  # [5, 2]
        ) = refs
    else:
        (
            o_hbm_ref,
            bkv_nope_x2_ref,
            bkv_rope_x2_ref,
            bq_x2_ref,
            bo_x2_ref,
            sems,  # [4, 2]
        ) = refs
        lse_hbm_ref = None
        blse_x2_ref = None

    assert q_hbm_ref.shape == o_hbm_ref.shape

    num_tokens, num_q_heads, head_dim = q_hbm_ref.shape
    o_dim = head_dim
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    assert kv_lens_ref.shape[0] == num_tokens
    bkv_sz = (
        cache_kv_nope_hbm_ref.shape[1]
        if sparsecore_layout
        else cache_kv_nope_hbm_ref.shape[1] // kv_cache_utils.WORD_BYTES
    )

    q_dtype = q_hbm_ref.dtype
    q_packing = get_dtype_packing(q_dtype)
    # Validate against the KV dtype.
    assert o_hbm_ref.dtype == q_dtype

    assert head_dim % 128 == 0
    assert num_q_heads % q_packing == 0

    start_seq_idx = start_end_seq_idx_ref[0]
    end_seq_idx = start_end_seq_idx_ref[1]
    if preserve_suffix:
        prefix_end = start_end_seq_idx_ref[2]

    batch_start_seq_idx = start_seq_idx + pl.program_id(0) * batch_size
    batch_end_seq_idx = batch_start_seq_idx + batch_size - 1

    def attention_step1_qk_softmax(
        q,  # [num_q_heads, head_dim]
        kv,  # [bkv_sz, head_dim] <- Correspond to data from bkv_*_x2_ref
        kv_len,  # i32[] number of valid (non "-1") top-k rows in kv
    ):
        assert len(q.shape) == 2
        assert len(kv.shape) == 2
        assert q.shape[0] % num_q_heads == 0
        assert q.shape[1] == head_dim
        assert kv.shape == (bkv_sz, head_dim)

        # Single-block softmax: each query attends exactly one gathered kv
        # block, so no FlashAttention running-max/rescale state (GLM-5.2 DSA
        # has no SWA or sinks). The step1/step2 split only interleaves VPU
        # and MXU work across batch entries.
        if fp8_qkpv:
            # Per-row (head) scale: the row's max maps to the FP8 max.
            qf = q.astype(jnp.float32)
            q_amax = jnp.max(jnp.abs(qf), axis=1, keepdims=True)
            q_scale = jnp.where(q_amax > 0, q_amax / FP8_MAX, 1.0)
            q8 = jnp.clip(qf / q_scale, -FP8_MAX, FP8_MAX).astype(kv.dtype)
            s = jnp.einsum("nd,md->nm", q8, kv, preferred_element_type=jnp.float32)
            s *= q_scale
        else:
            s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
        s *= sm_scale
        if k_scale != 1.0:
            s *= k_scale

        # Mask scores past kv_len (the "-1" tail): zeroing the keys alone is
        # not enough -- a zeroed key still scores 0 and inflates the softmax
        # denominator whenever kv_len << topk.
        kv_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(kv_span < kv_len, s, jnp.finfo(jnp.float32).min)

        m = jnp.max(s, axis=1, keepdims=True)
        p = jnp.exp(s - m)
        l_sum = jnp.sum(p, axis=1, keepdims=True)

        # `m` is needed only to reconstruct the log-sum-exp for a cross-shard
        # merge; the single-device path drops it.
        return p, l_sum, m

    def attention_step2_pv(
        p,
        kv,
        l_sum,
    ):
        if fp8_qkpv:
            # p <= 1 (the row max is subtracted), so FP8_MAX is the per-row scale.
            p8 = jnp.clip(p * FP8_MAX, 0.0, FP8_MAX).astype(kv.dtype)
            pv = jnp.einsum("nm,md->nd", p8, kv, preferred_element_type=jnp.float32)
            pv *= 1.0 / FP8_MAX
        else:
            pv = jnp.einsum("nm,md->nd", p, kv, preferred_element_type=jnp.float32)

        # We use `k_scale` for the PV step as well since MLA uses a shared
        # compressed latent for k/v and k_scale ~= v_scale.
        # TODO: Add a separate v_scale param and apply it to the
        # PV step.
        if k_scale != 1.0:
            pv *= k_scale

        out = (
            lax.div(pv, l_sum)
            if q_dtype == jnp.float32
            else (pv * pltpu.reciprocal(l_sum, approx=True)).astype(q_dtype)
        )
        return out

    def _async_copy(src, dst, sem, wait):
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, *, wait=False):
        sem_nope = sems.at[0, bkv_sem_idx]
        sem_rope = sems.at[3, bkv_sem_idx]

        bkv_nope_vmem_ref = bkv_nope_x2_ref.at[bkv_sem_idx, :]
        bkv_rope_vmem_ref = bkv_rope_x2_ref.at[bkv_sem_idx, :]

        # The index into cache_kv_hbm_ref should be relative to the current
        # chunk.
        page_idx_start = seq_idx_start - start_seq_idx
        if not wait:
            _async_copy(
                cache_kv_nope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
                bkv_nope_vmem_ref,
                sem_nope,
                wait,
            )
            _async_copy(
                cache_kv_rope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
                bkv_rope_vmem_ref,
                sem_rope,
                wait,
            )
        else:
            dst_nope = bkv_nope_vmem_ref
            _async_copy(src=dst_nope, dst=dst_nope, sem=sem_nope, wait=True)
            dst_rope = bkv_rope_vmem_ref
            _async_copy(src=dst_rope, dst=dst_rope, sem=sem_rope, wait=True)

    def _fetch_bq_batch(seq_idx_start, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        bq_vmem_ref = bq_x2_ref.at[bq_sem_idx, :]

        if not wait:
            _async_copy(
                q_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                bq_vmem_ref,
                sem,
                wait,
            )
        else:
            _async_copy(src=bq_vmem_ref, dst=bq_vmem_ref, sem=sem, wait=True)

    def _send_bo_batch(seq_idx_start, bo_sem_idx, *, wait=False):
        sem = sems.at[2, bo_sem_idx]
        vmem_ref = bo_x2_ref.at[bo_sem_idx, :]

        if preserve_suffix:
            # Split routing owns only the prefix, including in the last
            # rounded batch. Leave suffix queries untouched in HBM.
            rows = jnp.minimum(batch_size, prefix_end - seq_idx_start)
            _async_copy(
                vmem_ref.at[pl.ds(0, rows)],
                o_hbm_ref.at[pl.ds(seq_idx_start, rows)],
                sem,
                wait,
            )
            return

        if not wait:
            _async_copy(
                vmem_ref,
                o_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                sem,
                wait,
            )
        else:
            _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

    def _send_blse_batch(seq_idx_start, bo_sem_idx, *, wait=False):
        sem = sems.at[4, bo_sem_idx]
        vmem_ref = blse_x2_ref.at[bo_sem_idx, :]

        if not wait:
            _async_copy(
                vmem_ref,
                lse_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                sem,
                wait,
            )
        else:
            _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

    def start_fetch_bkv_batch(seq_idx_start, bkv_sem_idx):
        return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx)

    def wait_fetch_bkv_batch(seq_idx_start, bkv_sem_idx):
        return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, wait=True)

    def start_fetch_bq_batch(seq_idx_start, bq_sem_idx):
        return _fetch_bq_batch(seq_idx_start, bq_sem_idx)

    def wait_fetch_bq_batch(seq_idx_start, bq_sem_idx):
        return _fetch_bq_batch(seq_idx_start, bq_sem_idx, wait=True)

    def start_send_bo_batch(seq_idx_start, bo_sem_idx):
        return _send_bo_batch(seq_idx_start, bo_sem_idx)

    def wait_send_bo_batch(seq_idx_start, bo_sem_idx):
        return _send_bo_batch(seq_idx_start, bo_sem_idx, wait=True)

    def load_bq(bq_sem_idx, batch_idx):
        return bq_x2_ref.at[bq_sem_idx, batch_idx][...]

    def store_blse(bo_sem_idx, batch_idx, lse_col):
        """Stores one token's f32[num_q_heads, 1] log-sum-exp column."""
        blse_x2_ref.at[bo_sem_idx, batch_idx][...] = lse_col

    def load_bkv(bkv_sem_idx, batch_idx):
        return unpack_bkv(
            bkv_nope_x2_ref.at[bkv_sem_idx, batch_idx],
            bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx],
            lambda: kv_lens_ref[batch_start_seq_idx + batch_idx],
        )

    def unpack_bkv(bkv_nope_ref, bkv_rope_ref, get_kv_len):
        bkv_nope = bkv_nope_ref[...]
        if sparsecore_layout:
            # Native SC returns one uint32[128] row per token. Bitcasting
            # expands the packed byte lanes before folding them into the
            # logical 512-byte NOPE vector.
            bkv_nope = pltpu.bitcast(bkv_nope, jnp.uint8)
        bkv_nope = bkv_nope.reshape(bkv_sz, nope_dim)
        bkv_nope = pltpu.bitcast(bkv_nope, jnp.float8_e4m3fn)

        bkv_rope = bkv_rope_ref[...]
        if sparsecore_layout:
            # The native gather's delta-swap produces four-token grouped
            # uint32[128] rows. Expanding their byte lanes recovers one
            # contiguous 128-byte row per selected token.
            bkv_rope = pltpu.bitcast(bkv_rope, jnp.uint8)
            bkv_rope = bkv_rope.reshape(bkv_sz, 128)
        bkv_rope = pltpu.bitcast(bkv_rope, jnp.float8_e4m3fn)
        bkv = jnp.concatenate([bkv_nope, bkv_rope], axis=-1)

        # Pad kv (576) to q's 128-aligned head_dim (640); the padded dims are
        # no-ops in the einsums since q's padded dims are also zero.
        if bkv.shape[-1] < head_dim:
            bkv = jnp.pad(bkv, ((0, 0), (0, head_dim - bkv.shape[-1])))

        # Zero keys beyond kv_len: the "-1" tail is gathered from scattered
        # pages and can decode to fp8 NaN; score masking zeroes the weights,
        # but 0 * NaN = NaN in the PV einsum, so the data must be finite too.
        kv_len = get_kv_len()
        k_span = lax.broadcasted_iota(jnp.int32, bkv.shape, 0)
        bkv = jnp.where(k_span < kv_len, bkv, 0)
        return bkv

    def fixup_capped_overflow(bi_sem_idx, bo_sem_idx):
        """Recompute tokens with more than `bkv_sz` live rows (capped mode).

        The pipelined body attended only window 0 of such a token. This pass
        redoes it over windows `0 .. cdiv(kv_len, bkv_sz) - 1` with an online
        softmax: window 0 from the VMEM slot the body just read (the next
        batch prefetches into the other slot), window j >= 1 from gathered row
        `j * chunk + (seq - start)` into a two-slot scratch, the DMA of window
        j + 1 started before window j is computed. Overwrites the token's `bo`
        and `blse` entries before they are sent. Tokens within `bkv_sz` skip it.
        """
        assert fix_refs is not None and capped_windows is not None
        fix_nope_ref, fix_rope_ref, fix_m_ref, fix_l_ref, fix_acc_ref, fix_sems = (
            fix_refs
        )
        f32_min = jnp.finfo(jnp.float32).min
        chunk_rows = cache_kv_nope_hbm_ref.shape[0] // capped_windows

        def window_copies(local_idx, j, slot):
            row = j * chunk_rows + local_idx
            return (
                pltpu.make_async_copy(
                    cache_kv_nope_hbm_ref.at[row],
                    fix_nope_ref.at[slot],
                    fix_sems.at[0, slot],
                ),
                pltpu.make_async_copy(
                    cache_kv_rope_hbm_ref.at[row],
                    fix_rope_ref.at[slot],
                    fix_sems.at[1, slot],
                ),
            )

        def accumulate(q, kv, rem):
            s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
            s *= sm_scale
            if k_scale != 1.0:
                s *= k_scale
            kv_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
            s = jnp.where(kv_span < rem, s, f32_min)
            m_prev = fix_m_ref[...]
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            p = jnp.exp(s - m_new)
            alpha = jnp.exp(m_prev - m_new)
            fix_l_ref[...] = alpha * fix_l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
            fix_acc_ref[...] = alpha * fix_acc_ref[...] + jnp.einsum(
                "nm,md->nd", p, kv, preferred_element_type=jnp.float32
            )
            fix_m_ref[...] = m_new

        def fix_token(batch_idx, carry):
            seq_idx = batch_start_seq_idx + batch_idx
            kv_len = kv_lens_ref[seq_idx]

            @pl.when(kv_len > bkv_sz)
            def _fix():
                local_idx = seq_idx - start_seq_idx
                num_windows = cdiv(kv_len, bkv_sz)
                for cp in window_copies(local_idx, 1, 1):
                    cp.start()
                q = load_bq(bi_sem_idx, batch_idx)
                fix_m_ref[...] = jnp.full(fix_m_ref.shape, f32_min, jnp.float32)
                fix_l_ref[...] = jnp.zeros(fix_l_ref.shape, jnp.float32)
                fix_acc_ref[...] = jnp.zeros(fix_acc_ref.shape, jnp.float32)
                accumulate(
                    q,
                    unpack_bkv(
                        bkv_nope_x2_ref.at[bi_sem_idx, batch_idx],
                        bkv_rope_x2_ref.at[bi_sem_idx, batch_idx],
                        lambda: kv_len,
                    ),
                    kv_len,
                )

                def window(j, window_carry):
                    slot = lax.rem(j, 2)

                    @pl.when(j + 1 < num_windows)
                    def _prefetch_next():
                        for cp in window_copies(local_idx, j + 1, 1 - slot):
                            cp.start()

                    for cp in window_copies(local_idx, j, slot):
                        cp.wait()
                    rem = kv_len - j * bkv_sz
                    kv = unpack_bkv(
                        fix_nope_ref.at[slot], fix_rope_ref.at[slot], lambda: rem
                    )
                    accumulate(q, kv, rem)
                    return window_carry

                lax.fori_loop(1, num_windows, window, 0)
                l_sum = fix_l_ref[...]
                pv = fix_acc_ref[...]
                if k_scale != 1.0:
                    pv *= k_scale
                out = (
                    lax.div(pv, l_sum)
                    if q_dtype == jnp.float32
                    else (pv * pltpu.reciprocal(l_sum, approx=True)).astype(q_dtype)
                )
                bo_x2_ref.at[bo_sem_idx, batch_idx][...] = out[:, :o_dim]
                if return_lse:
                    store_blse(bo_sem_idx, batch_idx, fix_m_ref[...] + jnp.log(l_sum))

            return carry

        lax.fori_loop(0, batch_size, fix_token, 0)

    def process():
        def get_next_seq_ids(seq_idx, bi_sem_idx):
            next_seq_idx = seq_idx + batch_size
            next_bi_sem_idx = lax.select(bi_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bi_sem_idx

        bi_sem_idx = sem_ids_ref[0]
        next_seq_idx, next_bi_sem_idx = get_next_seq_ids(
            batch_start_seq_idx, bi_sem_idx
        )

        # Prefetch next seq
        @pl.when(next_seq_idx < end_seq_idx)
        def prefetch_next_seq():
            sem_ids_ref[0] = next_bi_sem_idx
            start_fetch_bq_batch(next_seq_idx, next_bi_sem_idx)
            start_fetch_bkv_batch(next_seq_idx, next_bi_sem_idx)

        bo_sem_idx = sem_ids_ref[1]
        sem_ids_ref[1] = lax.select(bo_sem_idx == 0, 1, 0)

        prev_p = None
        prev_bkv = None
        prev_l_sum = None
        prev_m = None
        prev_out = None

        def write_blse(batch_idx, m, l_sum):
            # log-sum-exp in the *unshifted* frame, so a peer holding a
            # disjoint slice of the same token's top-k can merge with
            # o = sum_r softmax(lse_r) * o_r without knowing our max.
            if not return_lse:
                return
            store_blse(bo_sem_idx, batch_idx, m + jnp.log(l_sum))

        # Wait for cur blocks if not ready yet
        wait_fetch_bq_batch(batch_start_seq_idx, bi_sem_idx)
        wait_fetch_bkv_batch(batch_start_seq_idx, bi_sem_idx)

        @pl.when(pl.program_id(0) >= 2)
        def _wait_send():
            # This slot holds the transfer from two batches earlier.
            sent_start = (
                batch_start_seq_idx - 2 * batch_size
                if preserve_suffix
                else batch_start_seq_idx
            )
            wait_send_bo_batch(sent_start, bo_sem_idx)
            if return_lse:
                _send_blse_batch(batch_start_seq_idx, bo_sem_idx, wait=True)

        for batch_idx in range(batch_size):
            kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
            bkv = load_bkv(bi_sem_idx, batch_idx)
            bq = load_bq(bi_sem_idx, batch_idx)

            if prev_out is not None:
                # Artificial dependency to force MXU/VPU interleaving by limiting
                # LLO's QK runahead
                # We use jnp.where to prevent XLA from optimizing the dependency away.
                # prev_out won't be inf in practice.
                bq = jnp.where(prev_out == jnp.inf, prev_out, bq)

            p, l_sum, m = attention_step1_qk_softmax(bq, bkv, kv_len)

            if prev_p is not None:
                assert prev_bkv is not None
                assert prev_l_sum is not None
                out = attention_step2_pv(prev_p, prev_bkv, prev_l_sum)

                # Store output from acc to bo.
                bo_x2_ref.at[bo_sem_idx, batch_idx - 1][...] = out[:, :o_dim]
                write_blse(batch_idx - 1, prev_m, prev_l_sum)
                prev_out = out

            prev_p = p
            prev_bkv = bkv
            prev_l_sum = l_sum
            prev_m = m

        # end of pipelining loop
        out = attention_step2_pv(prev_p, prev_bkv, prev_l_sum)
        bo_x2_ref.at[bo_sem_idx, batch_size - 1][...] = out[:, :o_dim]
        write_blse(batch_size - 1, prev_m, prev_l_sum)
        if capped_windows is not None:
            fixup_capped_overflow(bi_sem_idx, bo_sem_idx)
        start_send_bo_batch(batch_start_seq_idx, bo_sem_idx)
        if return_lse:
            _send_blse_batch(batch_start_seq_idx, bo_sem_idx)

    ### ------- Kernel start ------- ###

    @pl.when(batch_start_seq_idx == start_seq_idx)
    def prologue():
        start_fetch_bq_batch(batch_start_seq_idx, 0)
        start_fetch_bkv_batch(batch_start_seq_idx, 0)

    process()

    @pl.when(batch_end_seq_idx == end_seq_idx - 1)
    def epilogue():
        # Partial stores must wait for the same byte count as their send.
        last_even = (pl.num_programs(0) - 1) // 2 * 2
        sent_start = start_seq_idx + last_even * batch_size if preserve_suffix else 0
        wait_send_bo_batch(sent_start, 0)
        if return_lse:
            _send_blse_batch(0, 0, wait=True)

        @pl.when(pl.num_programs(0) >= 2)
        def _wait_1():
            last_odd = (pl.num_programs(0) - 2) // 2 * 2 + 1
            sent_start = start_seq_idx + last_odd * batch_size if preserve_suffix else 0
            wait_send_bo_batch(sent_start, 1)
            if return_lse:
                _send_blse_batch(0, 1, wait=True)

    ### ------- Kernel end ------- ###


def _chunk_kernel_batch_size(
    chunk_size: int,
    attention_kernel_batch_size: int,
    small_chunk_tokens: int,
    small_chunk_batch_size: int | None,
) -> tuple[bool, int]:
    """(is a small chunk, attention grid step) -- as `sparse_attention_chunk`."""
    small_chunk = small_chunk_tokens > 0 and chunk_size <= small_chunk_tokens
    batch_cap = attention_kernel_batch_size
    if small_chunk and small_chunk_batch_size is not None:
        batch_cap = small_chunk_batch_size
    return small_chunk, _largest_divisor(chunk_size, batch_cap)


def prepare_q_inputs(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim],
):
    _, actual_num_q_heads, actual_head_dim = q.shape
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads = align_to(actual_num_q_heads, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    q = jnp.pad(
        q,
        (
            (0, 0),
            (0, num_q_heads - actual_num_q_heads),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    )
    return q


def prepare_outputs(
    out,  # [max_num_tokens, num_q_heads, head_dim]
    actual_num_q_heads: int,
    actual_head_dim: int,
):
    return out[:, :actual_num_q_heads, :actual_head_dim]


# Main attention kernel for GLM-5.2 DSA (top-k gather and attention).
# The KV entries referenced by `topk_indices` (including the current batch's
# own tokens) must already be resident in the caches before this call;
# per-token kv_lens derive from the "-1" padding in `topk_indices`.
@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "k_scale",
        "attention_kernel_batch_size",
        "gather_and_attention_chunk_size",
        "vmem_limit_bytes",
        "return_lse",
        "cache_layout",
        "sparsecore_atoms_per_batch",
        "sparsecore_gather_wait_mode",
        "sparsecore_gather_pipelined",
        "small_chunk_tokens",
        "small_chunk_batch_size",
        "small_chunk_live_gather",
        "small_chunk_gather_atoms",
        "live_gather_all_chunks",
        "topk_cap",
        "gather_rope",
        "kv_shards",
        "fp8_qkpv",
        "gather_ahead",
    ),
)
def sparse_ragged_paged_attention(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, head_dim]
    # TensorCore: u8[pages, page_size, 4, 128].
    # SparseCore: u32[pages, page_size, 128].
    cache_kv_nope: jax.Array,
    # TensorCore: u8[pages, page_size/4, 4, 128].
    # SparseCore: u32[pages, page_size/tokens_per_row, 128].
    cache_kv_rope: jax.Array,
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    # Kernel optimization params.
    gather_and_attention_chunk_size: int = (DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE),
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    return_lse: bool = False,
    cache_layout: str = TENSORCORE_CACHE_LAYOUT,
    sparsecore_atoms_per_batch: int = 16,
    sparsecore_gather_wait_mode: str = "overlap_rope",
    sparsecore_gather_pipelined: bool = True,
    small_chunk_tokens: int = 16,
    small_chunk_batch_size: int | None = 1,
    small_chunk_live_gather: bool = True,
    small_chunk_gather_atoms: int = 1,
    live_gather_all_chunks: bool = True,
    topk_cap: int | None = None,
    gather_rope: bool = True,
    kv_shards: tuple[int, int] | None = None,
    kv_shard_role: jax.Array | None = None,
    fp8_qkpv: bool | None = None,
    gather_ahead: bool | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """MLA Ragged paged attention that supports mixed prefill and decode.

    Args:
      q: concatenated all sequences' queries.
      cache_kv_nope: the current kv cache for nope.
      cache_kv_rope: the current kv cache for rope.
      topk_indices: for each query token, the indices of the top k key tokens to
        attend to.
      page_indices: flattened page indices look-up table by (seq_id, page_id).
      cu_q_lens: the cumulative sum of the effective query lengths. Similar to
        kv_lens, only the first num_seqs+1 values are valid.
      distribution: (i, j, k) represents that sequences[0:i] are decode-only,
        sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
        k is also the total number of sequences.
      sm_scale: the softmax scale which will be applied to the Q@K^T.
      k_scale: per-tensor dequantization scale for the fp8 nope cache.
      vmem_limit_bytes: the vmem limit for the pallas kernel.
      return_lse: also return the per-(token, head) log-sum-exp of the attention
        scores. Needed only when `topk_indices` holds a slice of a token's
        global top-k and the partial outputs of several ranks must be merged.
      cache_layout: Physical cache layout: ``"tensorcore"`` for tiled uint8
        caches or ``"sparsecore"`` for native uint32 caches. Both modes perform
        the same sparse attention computation.
      sparsecore_atoms_per_batch: Native SparseCore gather pipeline atoms per
        owner batch.
      sparsecore_gather_wait_mode: Whether native SparseCore NOPE output DMA
        overlaps ROPE work.
      sparsecore_gather_pipelined: Whether to pipeline native SparseCore gather
        serving.
      small_chunk_tokens: Chunks of at most this many tokens (the decode
        bucket) take the small-chunk path below; 0 disables it. Full
        `gather_and_attention_chunk_size` prefill chunks are unaffected.
      small_chunk_batch_size: Attention grid step for small chunks, so the
        traced grid `cdiv(real tokens, batch)` walks real tokens only. None
        keeps `attention_kernel_batch_size`.
      small_chunk_live_gather: For small chunks on the SparseCore layout, bound
        the native SparseCore gather to the rows the attention grid reads,
        `[start_pos, batch_end) x topk`; the remaining rows stay unwritten.
      small_chunk_gather_atoms: `atoms_per_batch` for that bounded gather.
      live_gather_all_chunks: Also bound the native SparseCore gather of
        larger chunks to `[start_pos, batch_end) x topk`, keeping
        `sparsecore_atoms_per_batch` (live granularity: one owner round).
        Fully dead chunks issue no gather; an all-live chunk traces the same
        grid length as the unbounded gather.
      topk_cap: SparseCore layout only (ignored otherwise; None disables).
        Gather and attend `topk_cap` top-k slots per token instead of `topk`,
        exactly: rows are prefix-packed, so a token with at most `topk_cap`
        live entries holds them all in its first window, and a token with more
        is recomputed in-kernel over all its `topk_cap`-slot windows (online
        softmax). The native gather is bounded to the chunk's live windows, so
        a chunk with no such token gathers `topk_cap` slots per row only. Must
        be a multiple of 64 dividing `topk`. Pays off when rows hold far fewer
        than `topk` live entries (DCP).
      gather_rope: TensorCore layout only (ignored otherwise). False skips the
        rope cache in the gather and attends with zero rope keys; exact only
        when the queries' rope lane is identically zero (a model without rope).
      kv_shards: ``(shards, group)`` for a cache sharded by page
        (mla_sparse/kv_shard.py): ``page_indices`` holds allocator page ids,
        this rank attends only the candidates whose page id is
        ``kv_shard_role`` mod ``shards`` (at page id // shards), and ``group``
        consecutive top-k entries share a page (the pooled indexer's pools).
        Use with ``return_lse`` and merge the ranks' partials.
      kv_shard_role: i32[1], this rank's role; a device value, so one program
        serves every rank.
      fp8_qkpv: native FP8 QK and PV (fp8_qkpv_enabled; None reads the env).
      gather_ahead: TensorCore layout: chunk i + 1's SparseCore gather must finish
        before chunk i's attention starts, so it runs under chunk i - 1's
        (None reads SGLANG_TPU_DSA_GATHER_AHEAD).

    Returns:
      The output of attention, or `(output, lse)` when `return_lse` is set.
      `lse` is f32[max_num_tokens, actual_num_q_heads].
    """
    if cache_layout not in (TENSORCORE_CACHE_LAYOUT, SPARSECORE_CACHE_LAYOUT):
        raise ValueError(
            f"cache_layout must be {TENSORCORE_CACHE_LAYOUT!r} or "
            f"{SPARSECORE_CACHE_LAYOUT!r}, got {cache_layout!r}"
        )
    sparsecore_layout = cache_layout == SPARSECORE_CACHE_LAYOUT
    if sparsecore_layout:
        if (
            cache_kv_nope.dtype != jnp.uint32
            or cache_kv_nope.ndim != 3
            or cache_kv_nope.shape[-1] != 128
        ):
            raise ValueError(
                "sparsecore NOPE cache must be uint32[pages,page_size,128]"
            )
        if (
            cache_kv_rope.dtype != jnp.uint32
            or cache_kv_rope.ndim != 3
            or cache_kv_rope.shape[-1] != 128
        ):
            raise ValueError(
                "sparsecore ROPE cache must be uint32[pages,rope_rows,128]"
            )
        rope_rows = cache_kv_rope.shape[1]
        if rope_rows <= 0 or cache_kv_nope.shape[1] % rope_rows != 0:
            raise ValueError(
                "NOPE and ROPE caches must have matching page counts and page geometry"
            )
        rope_tokens_per_row = cache_kv_nope.shape[1] // rope_rows
        rope_words = (
            128 // rope_tokens_per_row if 128 % rope_tokens_per_row == 0 else -1
        )
        if (
            rope_words <= 0
            or rope_words % native_sc_gather.NUM_LANES != 0
            or native_sc_gather.ROPE_PACKING * rope_words > 128
        ):
            raise ValueError(
                f"sparsecore ROPE cache packs {rope_tokens_per_row} tokens per "
                "128-word row, which is incompatible with SparseCore gather"
            )
    else:
        rope_tokens_per_row = 4
        if (
            cache_kv_nope.dtype != jnp.uint8
            or cache_kv_nope.ndim != 4
            or cache_kv_nope.shape[-2:] != (4, 128)
        ):
            raise ValueError(
                "tensorcore NOPE cache must be uint8[pages,page_size,4,128]"
            )
        if (
            cache_kv_rope.dtype != jnp.uint8
            or cache_kv_rope.ndim != 4
            or cache_kv_rope.shape[-2:] != (4, 128)
        ):
            raise ValueError(
                "tensorcore ROPE cache must be uint8[pages,page_size/4,4,128]"
            )
    # A TensorCore call with gather_rope=False never reads the rope cache, so
    # it may be a placeholder (a model without rope allocates one row).
    rope_read = sparsecore_layout or gather_rope
    if rope_read and cache_kv_nope.size != rope_tokens_per_row * cache_kv_rope.size:
        raise ValueError(
            f"NOPE cache size ({cache_kv_nope.size}) must be exactly "
            f"{rope_tokens_per_row} * ROPE cache size ({cache_kv_rope.size})"
        )
    if rope_read and (
        cache_kv_nope.shape[0] != cache_kv_rope.shape[0]
        or cache_kv_nope.shape[1] != rope_tokens_per_row * cache_kv_rope.shape[1]
    ):
        raise ValueError(
            "NOPE and ROPE caches must have matching page counts and page geometry"
        )

    _, actual_num_q_heads, actual_head_dim = q.shape

    q = prepare_q_inputs(q)  # [max_num_tokens, num_q_heads, head_dim]

    page_size = cache_kv_nope.shape[1]

    _, num_q_heads, _ = q.shape
    fp8_qkpv = fp8_qkpv_enabled(num_q_heads, fp8_qkpv)

    if topk_indices.dtype != jnp.int32 or topk_indices.ndim != 2:
        raise ValueError("topk_indices must be int32[num_tokens, topk]")
    if q.shape[0] != topk_indices.shape[0]:
        raise ValueError(
            f"q tokens ({q.shape[0]}) must match topk_indices tokens "
            f"({topk_indices.shape[0]})"
        )
    topk = topk_indices.shape[-1]
    if sparsecore_layout and topk % native_sc_gather.ROPE_PACKING != 0:
        raise ValueError(
            f"topk ({topk}) must be a multiple of "
            f"{native_sc_gather.ROPE_PACKING} for sparsecore ROPE packing"
        )
    if not sparsecore_layout or (topk_cap is not None and topk_cap >= topk):
        topk_cap = None
    if topk_cap is not None and (topk_cap % GATHER_ATOM_ROWS or topk % topk_cap):
        raise ValueError(
            f"topk_cap ({topk_cap}) must be a multiple of {GATHER_ATOM_ROWS} "
            f"dividing topk ({topk})"
        )

    num_chunks = cdiv(q.shape[0], gather_and_attention_chunk_size)
    kv_lens, physical_indices = prepare_gather_indices(
        topk_indices,
        page_indices,
        cu_q_lens,
        page_size=page_size,
        total_num_pages=cache_kv_nope.shape[0],
        kv_shards=kv_shards,
        kv_shard_role=kv_shard_role,
    )

    # Rows the grid never reaches (padding past `batch_end`) keep this
    # sentinel, so a downstream merge weights them at exp(min - max) == 0
    # instead of tripping on uninitialised memory.
    lse = (
        jnp.full(
            (q.shape[0], num_q_heads, 1),
            jnp.finfo(jnp.float32).min,
            dtype=jnp.float32,
        )
        if return_lse
        else None
    )

    if gather_ahead is None:
        from sglang_tpu.envs import envs

        gather_ahead = envs.SGLANG_TPU_DSA_GATHER_AHEAD.get()
    gather_ahead = gather_ahead and not sparsecore_layout and num_chunks > 1
    gathered = {}

    def chunk_bounds(i):
        start = i * gather_and_attention_chunk_size
        return start, min(start + gather_and_attention_chunk_size, q.shape[0])

    def gather_chunk(i):
        start, end = chunk_bounds(i)
        return sparse_attention_chunk(
            q, cache_kv_nope, cache_kv_rope, kv_lens, physical_indices, lse,
            start_pos=start, end_pos=end, token_end=cu_q_lens[distribution[2]],
            sm_scale=sm_scale, k_scale=k_scale,
            attention_kernel_batch_size=attention_kernel_batch_size,
            cache_layout=cache_layout, small_chunk_tokens=small_chunk_tokens,
            small_chunk_batch_size=small_chunk_batch_size, topk_override=topk,
            gather_rope=gather_rope, gather_only=True,
        )  # fmt: skip

    if gather_ahead:
        gathered[0] = gather_chunk(0)
    for i in range(num_chunks):
        start_pos, end_pos = chunk_bounds(i)
        if gather_ahead and i + 1 < num_chunks:
            # Chunk i + 1's gather completes before chunk i's attention starts.
            q, *nxt = jax.lax.optimization_barrier((q, *gather_chunk(i + 1)))
            gathered[i + 1] = tuple(nxt)
        result = sparse_attention_chunk(
            q,
            cache_kv_nope,
            cache_kv_rope,
            kv_lens,
            physical_indices,
            lse,
            start_pos=start_pos,
            end_pos=end_pos,
            token_end=cu_q_lens[distribution[2]],
            pregathered=gathered.pop(i, None),
            sm_scale=sm_scale,
            k_scale=k_scale,
            attention_kernel_batch_size=attention_kernel_batch_size,
            vmem_limit_bytes=vmem_limit_bytes,
            cache_layout=cache_layout,
            sparsecore_atoms_per_batch=sparsecore_atoms_per_batch,
            sparsecore_gather_wait_mode=sparsecore_gather_wait_mode,
            sparsecore_gather_pipelined=sparsecore_gather_pipelined,
            small_chunk_tokens=small_chunk_tokens,
            small_chunk_batch_size=small_chunk_batch_size,
            small_chunk_live_gather=small_chunk_live_gather,
            small_chunk_gather_atoms=small_chunk_gather_atoms,
            live_gather_all_chunks=live_gather_all_chunks,
            topk_cap=topk_cap,
            topk_override=topk,
            gather_rope=gather_rope,
            fp8_qkpv=fp8_qkpv,
        )
        if return_lse:
            q, lse = result
        else:
            q = result

    # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    out = prepare_outputs(q, actual_num_q_heads, actual_head_dim)
    if return_lse:
        return out, lse[:, :actual_num_q_heads, 0]
    return out


def _spread(hashed: jax.Array, bound: int) -> jax.Array:
    """Map arbitrary int32 values into [0, bound) to spread padding reads.

    TPU has no integer divider, so ``%`` by a non-power-of-two constant lowers
    to a multiply-shift sequence per element. Masking to the largest power of
    two <= bound spreads the reads just as well.
    """
    return hashed & ((1 << (bound.bit_length() - 1)) - 1)


def prepare_gather_indices(
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    *,
    page_size: int,
    total_num_pages: int,
    kv_shards: tuple[int, int] | None = None,
    kv_shard_role: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Per-token valid top-k counts and flat cache row indices to gather.

    Depends only on the indexer output and the page table, not on the query.
    With ``kv_shards`` (see sparse_ragged_paged_attention), only this rank's
    candidates are kept, as a prefix in their order.
    """
    max_num_seqs = cu_q_lens.shape[0] - 1
    num_tokens, topk = topk_indices.shape
    # TODO: skip gather for padding tokens in topk_indices.
    kv_lens = jnp.sum(topk_indices != -1, axis=-1)
    is_padding = topk_indices == -1
    flat_element_index = jnp.arange(num_tokens * topk, dtype=jnp.int32).reshape(
        num_tokens, topk
    )
    if page_indices is not None:
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"page_indices size ({num_page_indices}) must be divisible by "
                f"the sequence count ({max_num_seqs})"
            )
        tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
        seq_ids_segment = jnp.repeat(
            jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens
        )
        seq_page_ids = topk_indices // page_size
        token_offset = topk_indices % page_size
        page_ids = gather_page_ids(
            page_indices, seq_page_ids, seq_ids_segment, max_num_seqs
        )
        if kv_shards is not None:
            from sglang_tpu.attention.pallas.mla_sparse.kv_shard import (
                own_shard_entries,
            )

            page_ids, token_offset, is_padding = own_shard_entries(
                page_ids,
                token_offset,
                is_padding,
                shards=kv_shards[0],
                group=kv_shards[1],
                role=kv_shard_role[0],
            )
            kv_lens = jnp.sum(~is_padding, axis=-1)

        # Scatter "-1" padding across the cache to avoid read hot spots.
        scattered_page_ids = _spread(flat_element_index * 104729, total_num_pages)
        scattered_token_offset = _spread(flat_element_index * 15485863, page_size)
        page_ids = jnp.where(is_padding, scattered_page_ids, page_ids)
        token_offset = jnp.where(is_padding, scattered_token_offset, token_offset)
        physical_indices = page_ids * page_size + token_offset
    else:
        if kv_shards is not None:
            raise ValueError("kv_shards needs page_indices: ownership is by page id")
        total_tokens = total_num_pages * page_size
        scattered_physical = _spread(flat_element_index * 15485863, total_tokens)
        physical_indices = jnp.where(is_padding, scattered_physical, topk_indices)

    physical_indices = physical_indices.astype(jnp.int32)
    return kv_lens, physical_indices


def _merge_two_partials(
    out_a: jax.Array, lse_a: jax.Array, out_b: jax.Array, lse_b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Merge two partial attentions over disjoint candidate slices of the same rows."""
    m = jnp.maximum(lse_a, lse_b)
    w_a, w_b = jnp.exp(lse_a - m), jnp.exp(lse_b - m)
    total = w_a + w_b
    out = jnp.where(w_a > 0, w_a * out_a.astype(jnp.float32), 0.0) + jnp.where(
        w_b > 0, w_b * out_b.astype(jnp.float32), 0.0
    )
    return (out / total).astype(out_a.dtype), m + jnp.log(total)


def _lookup_local_slice(
    slice_rows: jax.Array,
    seq_ids: jax.Array,
    *,
    page_indices: jax.Array,
    page_size: int,
    total_num_pages: int,
    max_num_seqs: int,
    flat_base: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Per-token valid counts and physical cache indices for a localized slice."""
    num_tokens, width = slice_rows.shape
    is_padding = slice_rows == -1
    kv_lens = jnp.sum(~is_padding, axis=-1)
    flat_idx = flat_base + jnp.arange(num_tokens * width, dtype=jnp.int32).reshape(
        num_tokens, width
    )
    seq_page_ids = slice_rows // page_size
    token_offset = slice_rows % page_size
    page_ids = gather_page_ids(page_indices, seq_page_ids, seq_ids, max_num_seqs)
    # Scatter "-1" padding across HBM pages/offsets using large primes (same as
    # prepare_gather_indices above) to avoid read hot spots in sc_dsa_gather.
    scattered_page = _spread(flat_idx * 104729, total_num_pages)
    scattered_offset = _spread(flat_idx * 15485863, page_size)
    page_ids = jnp.where(is_padding, scattered_page, page_ids)
    token_offset = jnp.where(is_padding, scattered_offset, token_offset)
    return kv_lens, (page_ids * page_size + token_offset).astype(jnp.int32)


def sparse_attention_owned_rows_dcp(
    ql_nope: jax.Array,  # [max_num_tokens, heads, 512]
    q_pe: jax.Array,  # [max_num_tokens, heads, 64]
    cache_kv_nope: jax.Array,  # u8[pages, page_size, 4, 128]
    cache_kv_rope: jax.Array,
    rows: jax.Array,  # i32[max_num_tokens, passes * width]; localized & left-compacted
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    k_scale: float,
    width: int,
    chunk: int,
    gather_rope: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """TensorCore-layout attention over localized left-compacted DCP rows,
    gathering ``width`` slots per token instead of the full top-k width.

    Every chunk of ``chunk`` tokens attends its first ``width`` entries; any
    chunk whose tokens hold more runs overflow ``width``-slices and merges
    them by log-sum-exp. Returns ``(output [T, heads, 576], lse f32[T, heads])``.
    """
    num_tokens, heads, _ = ql_nope.shape
    head_dim = ql_nope.shape[-1] + q_pe.shape[-1]
    if num_tokens % chunk:
        raise ValueError(f"{num_tokens} tokens are not whole {chunk}-token chunks")
    if rows.shape[1] % width:
        raise ValueError(f"row width {rows.shape[1]} is not whole {width}-slices")
    page_size = cache_kv_nope.shape[1]
    max_num_seqs = cu_q_lens.shape[0] - 1
    tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
    seq_ids = jnp.repeat(
        jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens
    ).astype(jnp.int32)
    token_end = cu_q_lens[distribution[2]]
    lookup = functools.partial(
        _lookup_local_slice,
        page_indices=page_indices,
        page_size=page_size,
        total_num_pages=cache_kv_nope.shape[0],
        max_num_seqs=max_num_seqs,
    )
    attend = functools.partial(
        sparse_attention_chunk,
        sm_scale=sm_scale,
        k_scale=k_scale,
        small_chunk_tokens=16,
        small_chunk_batch_size=1,
        small_chunk_live_gather=True,
        live_gather_all_chunks=True,
        topk_override=width,
        gather_rope=gather_rope,
    )

    def q_of(start, size):
        part = lambda x: lax.dynamic_slice_in_dim(x, start, size)  # noqa: E731
        return prepare_q_inputs(jnp.concatenate([part(ql_nope), part(q_pe)], axis=-1))

    q = q_of(0, num_tokens)
    q_heads = q.shape[1]
    floor = jnp.finfo(jnp.float32).min
    lse = jnp.full((num_tokens, q_heads, 1), floor, jnp.float32)
    kv_lens, physical = lookup(rows[:, :width], seq_ids)
    for start in range(0, num_tokens, chunk):
        q, lse = attend(
            q,
            cache_kv_nope,
            cache_kv_rope,
            kv_lens,
            physical,
            lse,
            start_pos=start,
            end_pos=start + chunk,
            token_end=token_end,
        )

    passes = rows.shape[1] // width
    if passes > 1:
        counts = jnp.sum(rows >= 0, axis=-1)

        def chunk_body(c, carry):
            start = c * chunk
            most = jnp.max(lax.dynamic_slice_in_dim(counts, start, chunk))
            need = (most + width - 1) // width
            seq = lax.dynamic_slice_in_dim(seq_ids, start, chunk)
            end = jnp.clip(token_end - start, 0, chunk)

            def pass_body(state):
                p, out, lse_acc = state
                part_rows = lax.dynamic_slice(rows, (start, p * width), (chunk, width))
                part_lens, part_physical = lookup(
                    part_rows, seq, flat_base=(p * num_tokens + start) * width
                )
                part_out, part_lse = attend(
                    q_of(start, chunk),
                    cache_kv_nope,
                    cache_kv_rope,
                    part_lens,
                    part_physical,
                    jnp.full((chunk, q_heads, 1), floor, jnp.float32),
                    start_pos=0,
                    end_pos=chunk,
                    token_end=end,
                )
                merged_out, merged_lse = _merge_two_partials(
                    lax.dynamic_slice_in_dim(out, start, chunk),
                    lax.dynamic_slice_in_dim(lse_acc, start, chunk),
                    part_out,
                    part_lse,
                )
                out = lax.dynamic_update_slice_in_dim(out, merged_out, start, 0)
                lse_acc = lax.dynamic_update_slice_in_dim(lse_acc, merged_lse, start, 0)
                return p + 1, out, lse_acc

            _, out, lse_acc = lax.while_loop(
                lambda state: state[0] < need, pass_body, (jnp.int32(1), *carry)
            )
            return out, lse_acc

        q, lse = lax.cond(
            jnp.max(counts) > width,
            lambda carry: lax.fori_loop(0, num_tokens // chunk, chunk_body, carry),
            lambda carry: carry,
            (q, lse),
        )
    return prepare_outputs(q, heads, head_dim), lse[:, :heads, 0]


def sparse_attention_chunk(
    q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim], padded
    # TensorCore: u8[pages, page_size, 4, 128].
    # SparseCore: u32[pages, page_size, 128].
    cache_kv_nope: jax.Array,
    # TensorCore: u8[pages, page_size/4, 4, 128].
    # SparseCore: u32[pages, page_size/tokens_per_row, 128].
    cache_kv_rope: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_tokens]
    physical_indices: jax.Array | None,  # i32[max_num_tokens, csa_topk]
    lse: jax.Array | None,  # f32[max_num_tokens, num_q_heads, 1]
    *,
    start_pos: int,
    end_pos: int,
    token_end: jax.Array,  # i32
    sm_scale: float,
    k_scale: float,
    preserve_suffix: bool = False,
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    cache_layout: str = TENSORCORE_CACHE_LAYOUT,
    sparsecore_atoms_per_batch: int = 16,
    sparsecore_gather_wait_mode: str = "overlap_rope",
    sparsecore_gather_pipelined: bool = True,
    small_chunk_tokens: int = 0,
    small_chunk_batch_size: int | None = None,
    small_chunk_live_gather: bool = False,
    small_chunk_gather_atoms: int = 1,
    live_gather_all_chunks: bool = False,
    topk_cap: int | None = None,
    topk_override: int | None = None,
    gather_rope: bool = True,
    fp8_qkpv: bool = False,
    gather_only: bool = False,
    pregathered: tuple[jax.Array, jax.Array] | None = None,
):
    """Gathers and attends query rows `[start_pos, min(end_pos, token_end))`.

    The output aliases `q`. Returns the updated `q`, or `(q, lse)` when `lse`
    is given. The attention grid is rounded up to its kernel batch size, so
    up to `attention_kernel_batch_size - 1` rows at or after `token_end` may
    also be overwritten; rows further on keep their input values. Private
    split routing sets `preserve_suffix` to restrict stores to owned rows.

    `topk_cap` (SparseCore layout only; a multiple of 64 dividing topk) gathers
    the chunk's top-k window-major in `topk_cap`-slot windows, bounded to the
    windows its live rows reach, and attends window 0 per token with an
    in-kernel fix-up over all windows for tokens holding more live entries.
    """
    return_lse = lse is not None
    if topk_override is not None:
        topk = topk_override
    else:
        assert physical_indices is not None
        topk = physical_indices.shape[-1]
    sparsecore_layout = cache_layout == SPARSECORE_CACHE_LAYOUT
    if topk_cap is not None and not sparsecore_layout:
        raise ValueError("topk_cap requires the sparsecore cache layout")
    if topk_cap is not None and (topk_cap % GATHER_ATOM_ROWS or topk % topk_cap):
        raise ValueError(
            f"topk_cap ({topk_cap}) must be a multiple of {GATHER_ATOM_ROWS} "
            f"dividing topk ({topk})"
        )
    if preserve_suffix and (return_lse or sparsecore_layout):
        raise ValueError("Prefix stores require TensorCore caches without LSE")
    _, num_q_heads, head_dim = q.shape
    chunk_size = end_pos - start_pos
    capped_windows = None if topk_cap is None else topk // topk_cap

    def run_mla_kernel(
        q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim]
        # [num_tokens, topk * WORD_BYTES, TILE_LANE_BYTES] (gathered raw tiles)
        cache_kv_nope: jax.Array,
        cache_kv_rope: jax.Array,  # [num_tokens, topk, rope_dim] (gathered)
        kv_lens: jax.Array,  # i32[max_num_tokens]
        start_seq_idx: jax.Array,  # i32
        end_seq_idx: jax.Array,  # i32
        kernel_batch_size: int,
        lse: jax.Array | None = None,  # f32[max_num_tokens, num_q_heads, 1]
    ):
        batch_size = kernel_batch_size
        end_seq_idx = jnp.maximum(start_seq_idx, end_seq_idx)
        grid = (cdiv(end_seq_idx - start_seq_idx, batch_size),)
        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),  # q
            pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_nope
            pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_rope
        ]

        out_specs = pl.BlockSpec(memory_space=pltpu.HBM)  # o
        # Each chunk writes only its own token rows, so -- exactly like `q` --
        # the lse buffer is threaded through as an aliased in/out to carry
        # earlier chunks' rows forward.
        if return_lse:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # lse (in)
            out_specs = [out_specs, pl.BlockSpec(memory_space=pltpu.HBM)]

        # One batch entry's worth of gathered top-k rows, per cache.
        nope_tile = cache_kv_nope.shape[1:]
        rope_tile = cache_kv_rope.shape[1:]
        bkv_nope_double_buf = pltpu.VMEM(
            (2, batch_size, *nope_tile),
            cache_kv_nope.dtype,
        )
        bkv_rope_double_buf = pltpu.VMEM(
            (2, batch_size, *rope_tile),
            cache_kv_rope.dtype,
        )

        bq_double_buf = pltpu.VMEM(
            (2, batch_size, num_q_heads, q.shape[-1]),
            q.dtype,
        )

        bo_double_buf = bq_double_buf

        scratch_shapes = [
            bkv_nope_double_buf,
            bkv_rope_double_buf,
            bq_double_buf,
            bo_double_buf,  # Double buffering for output block.
        ]
        if return_lse:
            scratch_shapes.append(
                pltpu.VMEM((2, batch_size, num_q_heads, 1), jnp.float32)
            )
        # Semaphores for double buffering of bkv_nope, bq, bo, bkv_rope
        # (+ blse when the log-sum-exp is exported).
        scratch_shapes.append(pltpu.SemaphoreType.DMA((5 if return_lse else 4, 2)))
        if capped_windows is not None:
            # Overflow fix-up: two window slots per cache, running max / sum /
            # accumulator, and a semaphore per (cache, slot).
            scratch_shapes += [
                pltpu.VMEM((2, *nope_tile), cache_kv_nope.dtype),
                pltpu.VMEM((2, *rope_tile), cache_kv_rope.dtype),
                pltpu.VMEM((num_q_heads, 1), jnp.float32),
                pltpu.VMEM((num_q_heads, 1), jnp.float32),
                pltpu.VMEM((num_q_heads, head_dim), jnp.float32),
                pltpu.SemaphoreType.DMA((2, 2)),
            ]

        bounds = [start_seq_idx, end_seq_idx]
        if preserve_suffix:
            bounds.append(token_end)
        scalar_prefetches = (
            kv_lens,
            jnp.array(bounds, jnp.int32),
            # (bi_sem_idx, bo_sem_idx)
            jnp.zeros((2,), jnp.int32),
        )
        kernel_body = functools.partial(
            _attention_kernel,
            sm_scale=sm_scale,
            k_scale=k_scale,
            batch_size=batch_size,
            preserve_suffix=preserve_suffix,
            return_lse=return_lse,
            sparsecore_layout=sparsecore_layout,
            capped_windows=capped_windows,
            fp8_qkpv=fp8_qkpv,
        )

        scope_name = (
            f"MLA-{cache_layout}-p_{cache_kv_rope.shape[1]}-"
            f"bz_{batch_size}-gcz_{cache_kv_nope.shape[0]}"
        )
        if capped_windows is not None:
            scope_name += f"-capw_{capped_windows}"
        if fp8_qkpv:
            scope_name += "-fp8qkpv"
        effective_vmem_limit_bytes = vmem_limit_bytes
        decode_vmem_limit_mb = int(
            os.environ.get("SGLANG_TPU_DSA_DECODE_VMEM_LIMIT_MB", "0")
        )
        if (
            decode_vmem_limit_mb > 0
            and batch_size <= 4
            and num_q_heads <= 8
            and capped_windows is None
        ):
            effective_vmem_limit_bytes = min(
                vmem_limit_bytes, decode_vmem_limit_mb * 1024 * 1024
            )
        num_prefetch = len(scalar_prefetches)
        kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                kernel_body,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=len(scalar_prefetches),
                    in_specs=in_specs,
                    out_specs=out_specs,
                    grid=grid,
                    scratch_shapes=scratch_shapes,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",),
                    vmem_limit_bytes=effective_vmem_limit_bytes,
                    disable_bounds_checks=True,
                ),
                out_shape=(
                    [
                        jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
                        jax.ShapeDtypeStruct(shape=lse.shape, dtype=lse.dtype),
                    ]
                    if return_lse
                    else jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype)
                ),
                input_output_aliases=(
                    {
                        num_prefetch: 0,
                        num_prefetch + 3: 1,
                    }
                    if return_lse
                    else {
                        # 3 = q; operand indices count the scalar prefetches
                        # (DSV4's "4" also counted attention_sinks).
                        num_prefetch: 0,  # Alias output activation with q
                    }
                ),
                name=scope_name,
            )
        )
        operands = [q, cache_kv_nope, cache_kv_rope]
        if return_lse:
            operands.append(lse)
        return kernel(*scalar_prefetches, *operands)

    indices = None if physical_indices is None else physical_indices[start_pos:end_pos]

    # Batching
    small_chunk, kernel_batch_size = _chunk_kernel_batch_size(
        chunk_size,
        attention_kernel_batch_size,
        small_chunk_tokens,
        small_chunk_batch_size,
    )
    assert chunk_size % kernel_batch_size == 0
    # The kernel grid walks [start_pos, batch_end) in `kernel_batch_size`
    # steps, so `batch_end - start_pos` MUST be a multiple of
    # `kernel_batch_size`.
    valid_rows = jnp.maximum(0, jnp.minimum(token_end, end_pos) - start_pos)
    batch_end = start_pos + cdiv(valid_rows, kernel_batch_size) * kernel_batch_size
    num_valid_indices = jnp.maximum(0, batch_end - start_pos) * topk

    # For prefilling of short sequences (or early in the sequence), there are
    # very few number of KVs in the sequence, so different qs' selected topk
    # would have large overlap. This causes gather read hotspotting. We've seen
    # 30%+ performance degradation compared to the no-duplicate-indices case.
    #
    # TODO: we could consider let the caller (tpu-runner) to sort the sequences
    # based on their lengths. For the sequences-segment below certain length,
    # we use a different kernel (dense attention and mask), for the rest of
    # sequences, we use this gather-and-attention kernel.
    if pregathered is not None:
        gathered_nope_buffer, gathered_rope_buffer = pregathered
    elif topk_cap is not None:
        # Window-major: window w of the chunk's top-k is rows [w*C, (w+1)*C)
        # of a [W*C, topk_cap] index array; window 0 is the plain `topk_cap`
        # slice. The live bound reaches the last window any gridded row needs
        # (always window 0's live rows, so a chunk without overflow gathers
        # exactly `(batch_end - start) * topk_cap` rows).
        assert capped_windows is not None and indices is not None
        gather_atoms = sparsecore_atoms_per_batch
        if small_chunk and small_chunk_live_gather:
            gather_atoms = small_chunk_gather_atoms
        live_tokens = batch_end - start_pos
        token_windows = jnp.where(
            jnp.arange(chunk_size) < live_tokens,
            (jnp.maximum(kv_lens[start_pos:end_pos], 1) + topk_cap - 1) // topk_cap,
            1,
        )
        live_windows = jnp.clip(jnp.max(token_windows), 1, capped_windows)
        num_live_capped = (live_windows - 1) * chunk_size * topk_cap + jnp.maximum(
            0, live_tokens
        ) * topk_cap
        window_indices = (
            indices.reshape(chunk_size, capped_windows, topk_cap)
            .transpose(1, 0, 2)
            .reshape(capped_windows * chunk_size, topk_cap)
        )
        gathered_nope_buffer, gathered_rope_buffer = (
            native_sc_gather.dsa_gather_native_sc(
                cache_kv_nope,
                cache_kv_rope,
                window_indices,
                out_size=chunk_size * topk,
                atoms_per_batch=gather_atoms,
                wait_mode=sparsecore_gather_wait_mode,
                serve_pipelined=sparsecore_gather_pipelined,
                num_live_indices=num_live_capped,
                live_multiple=kernel_batch_size * topk_cap,
            )
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(
            capped_windows * chunk_size, topk_cap, 128
        )
        gathered_rope_buffer = gathered_rope_buffer.reshape(
            capped_windows * chunk_size, topk_cap // native_sc_gather.ROPE_PACKING, 128
        )
    elif sparsecore_layout:
        live_kwargs = {}
        gather_atoms = sparsecore_atoms_per_batch
        if small_chunk and small_chunk_live_gather:
            gather_atoms = small_chunk_gather_atoms
            live_kwargs = dict(
                num_live_indices=num_valid_indices,
                live_multiple=kernel_batch_size * topk,
            )
        elif live_gather_all_chunks:
            live_kwargs = dict(
                num_live_indices=num_valid_indices,
                live_multiple=kernel_batch_size * topk,
            )
        gathered_nope_buffer, gathered_rope_buffer = (
            native_sc_gather.dsa_gather_native_sc(
                cache_kv_nope,
                cache_kv_rope,
                indices,
                out_size=chunk_size * topk,
                atoms_per_batch=gather_atoms,
                wait_mode=sparsecore_gather_wait_mode,
                serve_pipelined=sparsecore_gather_pipelined,
                **live_kwargs,
            )
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(chunk_size, topk, 128)
        gathered_rope_buffer = gathered_rope_buffer.reshape(
            chunk_size, topk // native_sc_gather.ROPE_PACKING, 128
        )
    else:
        assert indices is not None
        gathered_nope_buffer, gathered_rope_buffer = dsa_gather.dsa_gather(
            cache_kv_nope,
            cache_kv_rope,
            indices.reshape(-1),
            num_valid_indices=num_valid_indices,
            gather_rope=gather_rope,
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(
            chunk_size,
            topk * kv_cache_utils.WORD_BYTES,
            kv_cache_utils.TILE_LANE_BYTES,
        )
        gathered_rope_buffer = gathered_rope_buffer.reshape(chunk_size, topk, -1)
    if gather_only:
        return gathered_nope_buffer, gathered_rope_buffer
    # We treat each query token as a one independent sequence, attend to their
    # respective gathered kv tokens in the `gathered_kv_buffer`.
    # -1 in topk_indices is padded elements at the end of each row.
    return run_mla_kernel(
        q,
        gathered_nope_buffer,
        gathered_rope_buffer,
        kv_lens,
        start_seq_idx=start_pos,
        end_seq_idx=batch_end,
        kernel_batch_size=kernel_batch_size,
        lse=lse,
    )
