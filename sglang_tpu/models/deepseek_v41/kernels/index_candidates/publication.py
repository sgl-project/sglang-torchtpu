# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Google LLC
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 candidate publication.

A candidate-source layer publishes, per query, the IDs of its best token
blocks for later layers to rescore: the blocks with the highest maximum visible
token score, the newest visible block forced to +inf so it is always
published. Decode takes the same blocks from ``block_topk``'s top-k pass
(``top_blocks`` with ``force_last_block``).
"""

import functools
import logging

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.kernels.index_selection import streaming_topk
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.tuned import (
    PUBLISH_BLOCK_MAX_CLAMPED_CONFIG,
    PUBLISH_BLOCK_MAX_CONFIG,
)
from sglang_tpu.pallas_export import get_tpu_info_or_none

_LOGGED_BLOCK_MAX: set[tuple[int, int, tuple[int, int] | None, bool]] = set()


def _log_block_max_path(rows, width, config, clamp):
    """Log once per traced bucket which block-max path publication uses."""
    key = (int(rows), int(width), config, bool(clamp))
    if key not in _LOGGED_BLOCK_MAX:
        _LOGGED_BLOCK_MAX.add(key)
        logging.getLogger(__name__).info(
            "[publish_block_max] rows=%d width=%d path=%s clamp=%s",
            rows,
            width,
            f"pallas{config}" if config else "jnp",
            clamp,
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

    table = {**PUBLISH_BLOCK_MAX_CONFIG, **PUBLISH_BLOCK_MAX_CLAMPED_CONFIG}
    verify_tile = any(
        key[1:] == (rows, width, block_size) for key in PUBLISH_BLOCK_MAX_CLAMPED_CONFIG
    )
    prefill_clamp = tpu_envs.SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL.get()
    clamp = verify_tile or prefill_clamp
    config = None
    target = get_tpu_info_or_none()
    if (
        target is not None
        and scores.dtype == jnp.float32
        and lengths.dtype == jnp.int32
        and any(key[1:] == (rows, width, block_size) for key in table)
    ):
        config = table.get((target.generation, rows, width, block_size))
    _log_block_max_path(rows, width, config, clamp)
    if config is not None:
        return _candidate_block_scores(scores, lengths, block_size, config, clamp)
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
    """``candidate_block_scores`` from the scorer's block maxima.

    Blocks at or past each row's length may hold anything; they become -inf,
    and the newest visible block is forced to win.
    """
    lengths = jnp.clip(lengths, 0, maxima.shape[1] * block_size)
    blocks = jnp.arange(maxima.shape[1])[None, :]
    live = pl.cdiv(lengths, block_size)[:, None]
    visible = jnp.where(blocks < live, maxima, -jnp.inf)
    return jnp.where(blocks == live - 1, jnp.inf, visible)


def _candidate_block_scores(scores, lengths, block_size, config, clamp=False):
    rows, width = scores.shape
    row_tile, block_tile = config
    lanes = pltpu.get_tpu_info().num_lanes
    blocks = pl.cdiv(width, block_size)
    padded_blocks = pl.cdiv(blocks, block_tile) * block_tile
    token_tile = block_tile * block_size
    # Live-length clamp: the score window of a row tile stops at the tile
    # holding its longest row; later grid steps re-reference that window (no new
    # DMA) and write -inf directly without reducing.
    tile_max = jnp.max(lengths.reshape(rows // row_tile, row_tile), axis=1)
    last_tile = jnp.maximum(tile_max - 1, 0) // token_tile
    if not clamp:
        last_tile = jnp.full_like(last_tile, padded_blocks // block_tile - 1)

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


def publish_candidate_blocks(
    scores,
    lengths,
    count,
    block_size,
    unordered,
    *,
    block_scores=None,
    scheduling_group_id=None,
):
    """Publish winning block IDs in ascending order with -1 suffix padding."""
    width = scores.shape[1]
    lengths = jnp.clip(lengths, 0, width)
    if block_scores is None:
        block_scores = candidate_block_scores(scores, lengths, block_size=block_size)
    blocks = block_scores.shape[1]
    cand_k = min(count, blocks)
    target = get_tpu_info_or_none()
    has_sc = target is not None and target.sparse_core is not None
    if (
        unordered
        and has_sc
        and blocks >= 2048
        and blocks % 16 == 0
        and 0 < cand_k <= 4096
        and cand_k % 16 == 0
    ):
        from sglang_tpu.dsv4.sparsecore_topk import sparsecore_topk

        published = sparsecore_topk(
            block_scores,
            k=cand_k,
            row_lengths=jnp.minimum(pl.cdiv(lengths, block_size), blocks),
            scheduling_group_id=scheduling_group_id,
        ).astype(jnp.int32)
    elif unordered and blocks >= 2048 and streaming_topk.is_supported(blocks, cand_k):
        published = streaming_topk.streaming_topk(
            block_scores,
            valid_lengths=jnp.minimum(pl.cdiv(lengths, block_size), blocks),
            k=cand_k,
            exclude_neg_inf=True,
            unordered=False,
            scheduling_group_id=scheduling_group_id,
        )
    else:
        values, ids = jax.lax.top_k(block_scores, cand_k)
        ids = jnp.sort(jnp.where(values > -jnp.inf, ids, blocks), axis=-1)
        published = jnp.where(ids < blocks, ids, -1)
    return jnp.pad(published, ((0, 0), (0, count - cand_k)), constant_values=-1)


def publish_candidate_blocks_from_maxima(
    scores,
    maxima,
    lengths,
    count,
    block_size,
    unordered,
    *,
    scheduling_group_id=None,
):
    """Publish winning block IDs directly from the scorer's block maxima."""
    return publish_candidate_blocks(
        scores,
        lengths,
        count,
        block_size,
        unordered,
        block_scores=visible_block_scores(maxima, lengths, block_size=block_size),
        scheduling_group_id=scheduling_group_id,
    )
