# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/deepseek_v41/index_selection/publication.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Google LLC
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-block candidate scores for candidate publication.

A candidate-source layer publishes, per query, the IDs of its best token
blocks for later layers to rescore. This module computes the block scores:
each block's maximum visible token score, with the newest visible block forced
to +inf so it is always published. Selecting the top blocks happens in
``selection._publish_candidate_blocks``. The source's SparseCore
``publish_candidates`` kernel has no caller in the FP8 path and is not
ported; its ``Radix`` selector is shared with ``block_topk``.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang_tpu.kernels.deepseek_v41.index_selection import tuned_block_sizes
from sglang_tpu.kernels.deepseek_v41.index_selection.streaming_topk import (
    FP32_BITS,
    ORDERED_NEG_INF,
    RADIX_BITS,
    RADIX_BUCKETS,
    RADIX_MASK,
)


class Radix:
    """Radix selection over ordered FP32 key bits staged in VMEM.

    Byte histograms refine the quota-th largest key, then one pass emits the
    winners in candidate order, so IDs come out ascending without a sort.
    """

    def __init__(self, histogram, lanes):
        self.histogram, self.lanes = histogram, lanes
        self.lane_ids = jnp.arange(lanes, dtype=jnp.int32)

    def positions(self, i):
        return i * self.lanes + self.lane_ids

    def clear(self):
        @plsc.parallel_loop(0, RADIX_BUCKETS, self.lanes, unroll=4)
        def clear(i):
            self.histogram[pl.ds(i, self.lanes)] = jnp.zeros(self.lanes, jnp.int32)

    def add(self, bits):
        """Count the top byte of the keys above -inf."""
        digits = (bits >> (FP32_BITS - RADIX_BITS)).astype(jnp.int32)
        counts, last = plsc.scan_count(digits, mask=bits > ORDERED_NEG_INF)
        plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

    def pivot(self, quota):
        """The bucket holding the quota-th largest counted key."""
        histogram, lanes = self.histogram, self.lanes
        zero = jnp.asarray(0, jnp.int32)

        @plsc.parallel_loop(0, RADIX_BUCKETS, lanes, carry=zero, unroll=2)
        def total(i, running):
            cumulative = plsc.cumsum(histogram[pl.ds(i, lanes)]) + running
            histogram[pl.ds(i, lanes)] = cumulative
            return cumulative[-1]

        @plsc.parallel_loop(0, RADIX_BUCKETS, lanes, carry=zero, unroll=2)
        def find(i, bucket):
            below = histogram[pl.ds(i, lanes)] <= total - quota
            return bucket + plsc.all_reduce_population_count(below)[0]

        bucket = jnp.minimum(find, RADIX_MASK)
        index = jnp.maximum(bucket - self.lane_ids, 0)
        gathered = plsc.load_gather(histogram, [index])
        cumulative, previous = gathered[0], gathered[1]
        count = cumulative - jnp.where(bucket > 0, previous, 0)
        return bucket, quota - (total - cumulative), total, count

    def threshold(self, values, chunks, quota):
        """The quota-th largest key; the top byte's histogram is filled."""
        lanes = self.lanes
        prefix, remaining, total, count = self.pivot(jnp.int32(quota))
        keep_all = total <= quota
        done = keep_all | (remaining == count)
        remaining_bits = jnp.int32(FP32_BITS - RADIX_BITS)
        for shift in reversed(range(0, FP32_BITS - RADIX_BITS, RADIX_BITS)):
            self.clear()

            @plsc.parallel_loop(0, jnp.where(done, 0, chunks), unroll=8)
            def refine(i, shift=shift, prefix=prefix):
                bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
                match = (bits >> (shift + RADIX_BITS)) == prefix.astype(jnp.uint32)
                digits = ((bits >> shift) & RADIX_MASK).astype(jnp.int32)
                counts, last = plsc.scan_count(digits, mask=match)
                plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

            bucket, next_remaining, _, count = self.pivot(remaining)
            prefix = jnp.where(done, prefix, (prefix << RADIX_BITS) | bucket)
            remaining = jnp.where(done, remaining, next_remaining)
            remaining_bits = jnp.where(done, remaining_bits, shift)
            done |= remaining == count
        lower = prefix.astype(jnp.uint32) << remaining_bits.astype(jnp.uint32)
        floor = jnp.uint32(ORDERED_NEG_INF + 1)
        gate = jnp.where(keep_all, floor, jnp.maximum(lower, floor))
        return total, lower, gate, remaining, done

    def emit(self, values, chunks, quota, selection, destination, ids=None):
        """Write `ids(i)` (default: positions) of the selected keys, -1 after."""
        lanes, ids = self.lanes, ids or self.positions
        total, lower, gate, remaining, done = selection

        @plsc.parallel_loop(
            jnp.minimum(total // lanes * lanes, quota), quota, lanes, unroll=4
        )
        def initialize(i):
            destination[pl.ds(i, lanes)] = jnp.full(lanes, -1, jnp.int32)

        def store(i, count, selected):
            ranks = plsc.cumsum(selected.astype(jnp.int32))
            plsc.store_scatter(destination, [count + ranks - 1], ids(i), mask=selected)
            return count + plsc.all_reduce_population_count(selected)

        @plsc.parallel_loop(
            0, jnp.where(done, chunks, 0), carry=jnp.zeros(lanes, jnp.int32), unroll=8
        )
        def emit_whole(i, count):
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            return store(i, count, bits >= gate)

        @plsc.parallel_loop(
            0,
            jnp.where(done, 0, chunks),
            carry=(jnp.zeros(lanes, jnp.int32), jnp.zeros(lanes, jnp.int32)),
            unroll=4,
        )
        def emit_ranked(i, state):
            count, ties = state
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            equal = bits == lower
            ranks = plsc.cumsum(equal.astype(jnp.int32)) + ties
            selected = (bits > lower) | (equal & (ranks <= remaining))
            return store(i, count, selected), ties + plsc.all_reduce_population_count(
                equal
            )


@functools.partial(jax.jit, static_argnames=("block_size",))
def candidate_block_scores(
    scores: jax.Array, lengths: jax.Array, *, block_size: int
) -> jax.Array:
    """Reduce visible token scores by block and force the newest block to win."""
    rows, width = scores.shape
    blocks = pl.cdiv(width, block_size)
    lengths = jnp.clip(lengths, 0, width)
    from sglang_tpu.envs import envs as tpu_envs

    table = dict(tuned_block_sizes.PUBLISH_BLOCK_MAX_CONFIG)
    table.update(tuned_block_sizes.PUBLISH_BLOCK_MAX_CLAMPED_CONFIG)
    config = None
    if (
        scores.dtype == jnp.float32
        and lengths.dtype == jnp.int32
        and any(key[1:] == (rows, width, block_size) for key in table)
        and jax.default_backend() == "tpu"
    ):
        config = table.get((pltpu.get_tpu_info().generation, rows, width, block_size))
    _log_block_max_path(
        rows,
        width,
        config,
        tpu_envs.SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL.get()
        or any(
            key[1:] == (rows, width, block_size)
            for key in tuned_block_sizes.PUBLISH_BLOCK_MAX_CLAMPED_CONFIG
        ),
    )
    if config is not None:
        # The clamp serves the verify tiles; prefill tiles keep the full read unless
        # SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL also clamps them.
        verify_tile = any(
            key[1:] == (rows, width, block_size)
            for key in tuned_block_sizes.PUBLISH_BLOCK_MAX_CLAMPED_CONFIG
        )
        prefill = tpu_envs.SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL.get()
        return _candidate_block_scores(
            scores, lengths, block_size, config, verify_tile or prefill
        )
    masked = jnp.where(jnp.arange(width)[None, :] < lengths[:, None], scores, -jnp.inf)
    reduced = (
        jnp.pad(
            masked,
            ((0, 0), (0, blocks * block_size - width)),
            constant_values=-jnp.inf,
        )
        .reshape(rows, blocks, block_size)
        .max(-1)
    )
    last = (lengths - 1) // block_size
    return jnp.where(jnp.arange(blocks)[None, :] == last[:, None], jnp.inf, reduced)


def visible_block_scores(
    maxima: jax.Array, lengths: jax.Array, *, block_size: int
) -> jax.Array:
    """`candidate_block_scores` from the scores' block maxima.

    Blocks at or past each row's length may hold anything; they become -inf,
    and the newest visible block is forced to win.
    """
    lengths = jnp.clip(lengths, 0, maxima.shape[1] * block_size)
    blocks = jnp.arange(maxima.shape[1])[None, :]
    live = pl.cdiv(lengths, block_size)[:, None]
    visible = jnp.where(blocks < live, maxima, -jnp.inf)
    return jnp.where(blocks == live - 1, jnp.inf, visible)


def newest_block_forced(
    maxima: jax.Array, lengths: jax.Array, *, block_size: int
) -> jax.Array:
    """`visible_block_scores` for a consumer that excludes blocks at or past each
    row's length from selection: only the newest visible block is forced to win
    (a row with no visible block is left as is); later blocks keep whatever they hold."""
    rows, blocks = maxima.shape
    lengths = jnp.clip(lengths, 0, blocks * block_size)
    live = pl.cdiv(lengths, block_size)
    newest = jnp.where(live > 0, live - 1, blocks)  # out of range: dropped
    return maxima.at[jnp.arange(rows), newest].set(jnp.inf, mode="drop")


_LOGGED_BLOCK_MAX = set()


def _log_block_max_path(rows, width, config, clamp):
    # Debug: once per traced bucket, which block-max path the publication uses.
    key = (int(rows), int(width), config, bool(clamp))
    if key not in _LOGGED_BLOCK_MAX:
        _LOGGED_BLOCK_MAX.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[publish_block_max] rows=%d width=%d path=%s clamp=%s",
            rows,
            width,
            "pallas%s" % (config,) if config else "jnp",
            clamp,
        )


def _candidate_block_scores(scores, lengths, block_size, config, clamp=False):
    rows, width = scores.shape
    row_tile, block_tile = config
    lanes = pltpu.get_tpu_info().num_lanes
    blocks = pl.cdiv(width, block_size)
    padded_blocks = pl.cdiv(blocks, block_tile) * block_tile
    token_tile = block_tile * block_size
    # Live-length clamp: the score window of a row tile stops at the tile holding
    # its longest row; later grid steps re-reference that window (no new DMA) and
    # the column mask below makes their outputs -inf, as reading them would.
    tile_max = jnp.max(lengths.reshape(rows // row_tile, row_tile), axis=1)
    last_tile = jnp.maximum(tile_max - 1, 0) // token_tile
    if not clamp:
        last_tile = jnp.full_like(last_tile, padded_blocks // block_tile - 1)

    def kernel(length_ref, last_ref, score_ref, out_ref):
        if clamp:
            live = pl.program_id(1) <= last_ref[pl.program_id(0)]

            @pl.when(jnp.logical_not(live))
            def _():
                # Past every row of the tile: every block is invisible.
                out_ref[...] = jnp.full(out_ref.shape, -jnp.inf, out_ref.dtype)

            pl.when(live)(lambda: _reduce(length_ref, score_ref, out_ref))
        else:
            _reduce(length_ref, score_ref, out_ref)

    def _reduce(length_ref, score_ref, out_ref):
        start = pl.program_id(1) * block_tile
        limits = jnp.stack(
            [length_ref[pl.program_id(0) * row_tile + i] for i in range(row_tile)]
        )
        columns = jnp.arange(token_tile) + start * block_size
        values = jnp.where(columns[None, :] < limits[:, None], score_ref[...], -jnp.inf)
        vectors = values.reshape(row_tile, token_tile // lanes, lanes)
        # Each lane ending a block receives its maximum; gather those lanes
        # without expanding the block axis into padded vectors.
        for bit in range(block_size.bit_length() - 1):
            vectors = jnp.maximum(vectors, pltpu.roll(vectors, 1 << bit, axis=2))
        indices = jnp.arange(lanes // block_size) * block_size + block_size - 1
        indices = jnp.broadcast_to(indices, (*vectors.shape[:-1], indices.size))
        reduced = jnp.take_along_axis(vectors, indices, axis=2).reshape(
            row_tile, block_tile
        )
        last = (limits - 1) // block_size
        out_ref[...] = jnp.where(
            jnp.arange(block_tile)[None, :] + start == last[:, None], jnp.inf, reduced
        )

    # The final input window can be partial. Its invisible columns are masked
    # in the kernel, avoiding a full score-buffer copy to pad the DMA tile.
    result = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, padded_blocks), scores.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(rows // row_tile, padded_blocks // block_tile),
            in_specs=(
                pl.BlockSpec(
                    (row_tile, token_tile),
                    lambda i, j, _, last: (i, jnp.minimum(j, last[i])),
                ),
            ),
            out_specs=pl.BlockSpec((row_tile, block_tile), lambda i, j, *_: (i, j)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel")
        ),
        name="indexer_candidate_block_max",
    )(lengths, last_tile.astype(jnp.int32), scores)
    return result[:, :blocks]
