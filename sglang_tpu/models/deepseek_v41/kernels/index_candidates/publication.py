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

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from sglang_tpu.kernels.index_selection import streaming_topk


@functools.partial(jax.jit, static_argnames=("block_size",))
def candidate_block_scores(
    scores: jax.Array, lengths: jax.Array, *, block_size: int
) -> jax.Array:
    """Reduce visible token scores by block and force the newest block to win."""
    rows, width = scores.shape
    blocks = pl.cdiv(width, block_size)
    lengths = jnp.clip(lengths, 0, width)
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


def publish_candidate_blocks(
    scores,
    lengths,
    count,
    block_size,
    unordered,
    *,
    scheduling_group_id=None,
):
    """Publish winning block IDs in ascending order with -1 suffix padding."""
    width = scores.shape[1]
    lengths = jnp.clip(lengths, 0, width)
    block_scores = candidate_block_scores(scores, lengths, block_size=block_size)
    blocks = block_scores.shape[1]
    cand_k = min(count, blocks)
    if unordered and blocks >= 2048 and streaming_topk.is_supported(blocks, cand_k):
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
