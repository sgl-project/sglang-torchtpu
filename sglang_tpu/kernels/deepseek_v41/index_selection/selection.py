# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Sources (epic/dsv41):
#   src/vllm_torchtpu/kernels/deepseek_v41/indexer.py (score/top-k pipelines)
#   src/vllm_torchtpu/models/vllm/deepseek_v41/v2/indexer_select.py
#   src/vllm_torchtpu/models/vllm/deepseek_v41/v2/indexer_fp8.py (JAX parts)
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FP8 index selection: dense and candidate scoring with top-k.

Candidate sources and unfiltered layers score the paged cache with
``fp8_paged_mqa_logits``; prefill bounds the score buffer by query chunks
pipelined against streaming top-k. Candidate consumers gather their request
unions once with ``prepare_fp8_candidates`` and score them with
``fp8_gathered_mqa_logits`` for both prefill and decode. Torch op
registration stays with the model layer.
"""

import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.kernels.deepseek_v41.index_selection import (
    block_topk,
    block_topk_maxima,
    publication,
    streaming_topk,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import PackedFP8Layout
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.candidates import (
    PreparedCandidates,
    prepare_candidates,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.fused_topk import (
    candidate_byte_table,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.sparse_logits import (
    candidate_windows,
    fp8_gathered_mqa_logits,
    fp8_gathered_mqa_topk,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    PACKED_FP8_PREFILL_QUERY_TILE,
    indexer_query_rows,
    paged_mqa_key_tile,
    topk_reconstruction_threshold,
)


@functools.cache
def _log_prefill_query_tile(rows: int, chunk_rows: int, width: int) -> None:
    # Engagement, once per traced shape.
    import logging

    logging.getLogger(__name__).info(
        "[dsv41] site=idx_prefill_query_tile8 used=True rows=%d chunk_rows=%d width=%d",
        rows,
        chunk_rows,
        width,
    )


def _prefill_query_tile() -> int:
    """Dense-scorer query tile when the indexer scores in chunks (prefill-sized
    steps). SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8: 8
    queries x 32 heads fill the MXU's 256 rows where the decode tile of 6 fills
    192. The head-sum grouping follows the tile, so scores can differ in the
    last BF16 bit. Read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8.get():
        return PACKED_FP8_PREFILL_QUERY_TILE
    return PACKED_FP8_MQA_CONFIG.query_tile


def pipeline_score_topk_unrolled(
    num_tiles: int,
    prepare: Callable[[jax.Array], Any],
    score: Callable[[Any, int | None], jax.Array],
    select: Callable[[jax.Array, jax.Array, int | None], Any],
    write: Callable[[jax.Array, Any, Any], Any],
    output: Any,
) -> Any:
    """Leave independent score/selection tiles available to the scheduler.

    Use for tuned small-query batches; score lifetimes are not bounded here.
    """
    if num_tiles < 1:
        raise ValueError("The score/top-k pipeline requires at least one tile")
    for tile in range(num_tiles):
        index = jnp.int32(tile)
        scores = score(prepare(index), None)
        selected = select(index, scores, None)
        output = write(index, selected, output)
    return output


def pipeline_score_topk_bounded(
    num_tiles: int,
    prepare: Callable[[jax.Array], Any],
    score: Callable[[Any, int | None], jax.Array],
    select: Callable[[jax.Array, jax.Array, int | None], Any],
    write: Callable[[jax.Array, Any, Any], Any],
    output: Any,
) -> Any:
    """Bound score lifetime and pair next-tile scoring with current selection.

    Callbacks accept an optional scheduling group after their data arguments.
    Each pair gets a program-unique group so the compiler keeps TensorCore
    scoring between SparseCore selection start and completion.
    """
    if num_tiles < 1:
        raise ValueError("The score/top-k pipeline requires at least one tile")
    if num_tiles > 16:
        return pipeline_score_topk(
            num_tiles,
            prepare,
            lambda prepared: score(prepared, None),
            lambda tile, scores: select(tile, scores, None),
            write,
            output,
        )

    # Share V4's process-wide counter so the two pipelines never reuse an ID.
    # Imported here: the dsv4 package pulls in its attention backend.
    from sglang_tpu.dsv4.streamindex_topk import config

    group_base = (
        config.reserve_scheduling_group_ids(num_tiles - 1) if num_tiles > 1 else 0
    )
    # Gate current scores and next preparation on the previous selection
    # so unrolling does not extend every score buffer's lifetime.
    with jax.named_scope("DSV41ScoreTopKBoundedPipeline"):
        current = score(prepare(jnp.int32(0)), None)
        previous = None
        for tile in range(num_tiles - 1):
            prepared = prepare(jnp.int32(tile + 1))
            if previous is not None:
                previous, current, prepared = lax.optimization_barrier(
                    (previous, current, prepared)
                )
                output = write(jnp.int32(tile - 1), previous, output)
            group = group_base + tile
            following = score(prepared, group)
            previous = select(jnp.int32(tile), current, group)
            current = following
        if previous is not None:
            previous, current = lax.optimization_barrier((previous, current))
            output = write(jnp.int32(num_tiles - 2), previous, output)
        last = jnp.int32(num_tiles - 1)
        return write(last, select(last, current, None), output)


def pipeline_score_topk(num_tiles, prepare, score, select, write, output):
    """Order TensorCore scoring and SparseCore selection across two query tiles.

    The barrier gates score-buffer reuse on selection completion, before
    output scatter. Physical execution overlap depends on the compiler.
    """
    first = score(prepare(jnp.int32(0)))

    def advance(tile, state):
        current, result = state
        following = score(prepare(tile + 1))
        return following, write(tile, select(tile, current), result)

    def body(pair, state):
        tile = 2 * pair
        current, result = state
        following = score(prepare(tile + 1))
        selected = select(tile, current)
        prepared, selected = lax.optimization_barrier((prepare(tile + 2), selected))
        replacement = score(prepared)
        following_selected = select(tile + 1, following)
        result = write(tile, selected, result)
        result = write(tile + 1, following_selected, result)
        return replacement, result

    pairs = (num_tiles - 1) // 2
    with jax.named_scope("DSV41ScoreTopKPipeline"):
        state = lax.fori_loop(0, pairs, body, (first, output))
        if 2 * pairs < num_tiles - 1:
            state = advance(jnp.int32(2 * pairs), state)
        last, result = state
        return write(
            jnp.int32(num_tiles - 1), select(jnp.int32(num_tiles - 1), last), result
        )


_INDEX_UNTILED_SCORE_ELEMENTS = 1 << 27
# Keys per block maximum that block top-k reduces on SparseCore for layers
# without candidate publication: one maximum per half 16-lane vector.
_BLOCK_TOPK_BLOCK = 8


_LOGGED_MAXIMA = set()


def stream_skips_compact(
    compact: bool,
    stream_select: bool,
    block_compact: bool,
    enabled: bool,
    prefill: bool,
) -> bool:
    """SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT: the pipelined path's ids skip
    compact_ids when they come from streaming top-k (a valid prefix: winners, then
    -1). Only with ``compact`` (IDX_BLOCK_COMPACT), where the caller does not sort
    again; only for extend-sized programs (``prefill``: at least
    STREAM_NO_COMPACT_MIN_ROWS rows, the smallest extend token bucket; decode and
    verify programs are at most 64 x 6 = 384 rows and keep their order); never on
    the block top-k paths (already ascending)."""
    return bool(enabled and compact and prefill and stream_select and not block_compact)


# The smallest extend token bucket; decode / verify programs stay below it.
STREAM_NO_COMPACT_MIN_ROWS = 512

_LOGGED_STREAM_NO_COMPACT = set()


def _log_stream_no_compact(tokens: int, width: int, used: bool) -> None:
    # Debug (flag on only): once per traced bucket, whether the ids skipped the sort.
    key = (int(tokens), int(width), bool(used))
    if key not in _LOGGED_STREAM_NO_COMPACT:
        _LOGGED_STREAM_NO_COMPACT.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=idx_stream_no_compact tokens=%d width=%d used=%s", *key
        )


def _log_maxima(site: str, rows: int, width: int, used: bool) -> None:
    # Debug: once per traced bucket, whether the scorer-maxima path engaged.
    key = (site, int(rows), int(width), bool(used))
    if key not in _LOGGED_MAXIMA:
        _LOGGED_MAXIMA.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[idx_maxima] site=%s rows=%d width=%d used=%s", *key
        )


def _compact_selected(records: jax.Array) -> jax.Array:
    """Sort valid (>= 0) indices ascending and move -1 to the tail."""
    limit = jnp.iinfo(jnp.int32).max
    records = jnp.sort(jnp.where(records >= 0, records, limit), axis=-1)
    return jnp.where(records == limit, -1, records)


def _prefix_count(mask: jax.Array, block: int = 128) -> jax.Array:
    """Inclusive ``cumsum(mask, -1)`` as exact blockwise 0/1 matmuls."""
    rows, width = mask.shape
    blocks = -(-width // block)
    x = jnp.pad(mask, ((0, 0), (0, blocks * block - width))).astype(jnp.bfloat16)
    x = x.reshape(rows, blocks, block)
    upper = jnp.triu(jnp.ones((block, block), jnp.bfloat16))
    inner = jnp.einsum("nbi,ij->nbj", x, upper, preferred_element_type=jnp.float32)
    totals = inner[..., -1].astype(jnp.bfloat16)  # at most `block`: exact
    strict = jnp.triu(jnp.ones((blocks, blocks), jnp.bfloat16), 1)
    before = jnp.einsum("nb,bc->nc", totals, strict, preferred_element_type=jnp.float32)
    return (inner + before[..., None]).reshape(rows, -1)[:, :width].astype(jnp.int32)


def _threshold_top_k(scores: jax.Array, k: int) -> jax.Array:
    """Ascending indices of ``jax.lax.top_k(scores, k)``, no sort.

    Finds the k-th largest value by bisecting an order-preserving integer key,
    breaks ties at it by lowest index (as top_k does), then compacts.
    """
    rows = scores.shape[0]
    # No -0.0 -> +0.0 folding: top_k ranks +0.0 above -0.0 (TPU and CPU), as
    # does the order-preserving key below.
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32)
    key = jnp.where(bits < 0, bits ^ jnp.int32(0x7FFFFFFF), bits) ^ jnp.int32(-(2**31))
    key = jax.lax.bitcast_convert_type(key, jnp.uint32)

    def bisect(bit, threshold):
        candidate = threshold | (jnp.uint32(1) << (31 - bit).astype(jnp.uint32))
        enough = (key >= candidate[:, None]).sum(-1) >= k
        return jnp.where(enough, candidate, threshold)

    threshold = jax.lax.fori_loop(0, 32, bisect, jnp.zeros((rows,), jnp.uint32))
    above = key > threshold[:, None]
    tied = key == threshold[:, None]
    remaining = k - above.sum(-1)
    chosen = above | (tied & (_prefix_count(tied) <= remaining[:, None]))
    ranks = _prefix_count(chosen)
    targets = jnp.broadcast_to(jnp.arange(1, k + 1, dtype=jnp.int32), (rows, k))
    return jax.vmap(functools.partial(jnp.searchsorted, side="left"))(
        ranks, targets
    ).astype(jnp.int32)


def _sparsecore_top_k(
    scores: jax.Array,
    k: int,
    lengths: jax.Array,
    scheduling_group_id: int | None = None,
    short_slice: bool = False,
) -> jax.Array:
    """V4's SparseCore top-k (`sglang_tpu/dsv4/sparsecore_topk.py`).

    Same set as ``jax.lax.top_k`` over the finite scores (ties at the k-th
    value by lowest index), unordered, ``-1`` suffix-padded; ``-inf`` and
    columns ``>= lengths`` are never selected. ``short_slice``: see
    SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE.
    """
    from sglang_tpu.dsv4.sparsecore_topk import LANES, sparsecore_topk

    if not (0 < k <= 4096 and k % LANES == 0):
        masked = jnp.where(
            jnp.arange(scores.shape[1]) < lengths[:, None], scores, -jnp.inf
        )
        values, ids = jax.lax.top_k(masked, k)
        return jnp.where(values > -jnp.inf, ids, -1)
    # The SGLang ops run unpartitioned on each rank, so no shard_map is needed
    # where the source wraps this call for its SPMD model mesh.
    if short_slice:
        return sparsecore_topk(
            scores,
            k=k,
            row_lengths=lengths,
            scheduling_group_id=scheduling_group_id,
            short_slice=True,
        )
    return sparsecore_topk(
        scores, k=k, row_lengths=lengths, scheduling_group_id=scheduling_group_id
    )


def _publish_slice(rows: int) -> bool:
    """SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE, read at trace time: decode / verify
    programs only (at most IDX_MAXIMA_MAX_ROWS rows), where a batch with a row
    past the slice pays one discarded slice call; extend keeps the switch."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE.get():
        return False
    max_rows = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
    used = 0 < rows <= max_rows
    if not used:
        _log_publish_slice_rows(rows, max_rows)
    return used


@functools.cache
def _log_publish_slice_rows(rows: int, max_rows: int) -> None:
    import logging

    logging.getLogger(__name__).info(
        "[dsv41] site=sctopk_publish_slice used=False b=%d reason=rows>%d",
        rows,
        max_rows,
    )


def _visible_top_k(
    scores: jax.Array,
    k: int,
    bound: jax.Array,
    lengths: jax.Array | None = None,
    unordered: bool = False,
) -> jax.Array:
    """Ascending ``jax.lax.top_k(scores, k)`` indices when columns ``>= bound``
    are ``-inf``.

    Selects only within a static power-of-two bucket of columns covering
    ``bound`` (the full width otherwise). Exact: buckets hold at least ``k``
    columns, so ``-inf`` ties still resolve to the lowest indices. Large
    selections use `_threshold_top_k`; small ones (decode) sort.

    ``unordered`` callers (which re-sort and drop ``-1``) accept the finite
    top-k set in any order, ``-1`` padded instead of ``-inf`` columns; large
    selections then run on SparseCore over the full width, bounded by
    ``lengths`` instead of buckets (no SparseCore op inside `lax.switch`).
    Small decode query batches stay unpadded to avoid extra subcore waves.
    """
    width = scores.shape[1]
    if (
        unordered
        and lengths is not None
        and width >= 2048
        and width % 16 == 0
        and k % 16 == 0
    ):
        return _sparsecore_top_k(scores, k, jnp.minimum(lengths, width))

    def select(columns, scores):
        scores = scores[:, :columns]
        if scores.shape[0] >= 16 and columns >= 2048:
            return _threshold_top_k(scores, k)
        return jnp.sort(jax.lax.top_k(scores, k)[1], axis=-1)

    buckets = []
    bucket = max(k, 1024)
    while bucket < width:
        buckets.append(bucket)
        bucket *= 2
    buckets.append(width)
    if len(buckets) == 1:
        return select(width, scores)
    branch = jnp.searchsorted(jnp.asarray(buckets[:-1]), bound, side="left")
    return jax.lax.switch(
        branch, [functools.partial(select, b) for b in buckets], scores
    )


class DeferredPublish(NamedTuple):
    """The publication top-k's operands, for a caller that issues it later
    (SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER): `publish_sparsecore` of them is what
    `_publish_candidate_blocks` returns."""

    block_scores: jax.Array  # f32 [rows, blocks]
    block_lengths: jax.Array  # i32 [rows], at most blocks


def publishes_on_sparsecore(blocks: int, count: int, unordered: bool) -> bool:
    """Whether the publication ranks its blocks with the SparseCore top-k."""
    cand_k = min(count, blocks)
    return (
        unordered
        and blocks >= 2048
        and blocks % 16 == 0
        and 0 < cand_k <= 4096
        and cand_k % 16 == 0
    )


def publish_sparsecore(block_scores, block_lengths, count, scheduling_group_id=None):
    """The SparseCore publication top-k, -1 padded to ``count`` columns."""
    rows, blocks = block_scores.shape
    cand_k = min(count, blocks)
    published = _sparsecore_top_k(
        block_scores,
        cand_k,
        block_lengths,
        scheduling_group_id,
        short_slice=_publish_slice(rows),
    ).astype(jnp.int32)
    return jnp.pad(published, ((0, 0), (0, count - cand_k)), constant_values=-1)


def _publish_candidate_blocks(
    scores,
    lengths,
    count,
    block_size,
    unordered,
    *,
    block_scores=None,
    block_maxima=None,
    scheduling_group_id=None,
    defer=False,
):
    """Candidate blocks: per-query block maxima plus the newest block.

    ``block_maxima`` (instead of ``block_scores``): the scorer's raw block maxima;
    the visibility mask is applied here, as cheaply as the chosen top-k allows.
    ``defer``: return the SparseCore top-k's `DeferredPublish` operands instead."""
    if block_scores is not None and block_maxima is not None:
        raise ValueError("block_scores and block_maxima are mutually exclusive")
    rows, width = scores.shape
    lengths = jnp.clip(lengths, 0, width)
    if block_maxima is not None:
        blocks = block_maxima.shape[1]
    else:
        if block_scores is None:
            block_scores = publication.candidate_block_scores(
                scores, lengths, block_size=block_size
            )
        blocks = block_scores.shape[1]
    cand_k = min(count, blocks)
    sparse_core = publishes_on_sparsecore(blocks, count, unordered)
    if block_maxima is not None:
        # The SparseCore top-k excludes columns >= its row lengths from
        # histogramming and selection (it still DMAs them).
        mask = (
            publication.newest_block_forced
            if sparse_core
            else publication.visible_block_scores
        )
        block_scores = mask(block_maxima, lengths, block_size=block_size)
    if sparse_core:
        block_lengths = (lengths + block_size - 1) // block_size
        block_lengths = jnp.minimum(block_lengths, blocks)
        if defer:
            return DeferredPublish(block_scores, block_lengths)
        return publish_sparsecore(
            block_scores, block_lengths, count, scheduling_group_id
        )
    if defer:
        raise ValueError("only the SparseCore publication top-k can be deferred")
    values, ids = jax.lax.top_k(block_scores, cand_k)
    published = _compact_selected(jnp.where(values > -jnp.inf, ids, -1))
    return jnp.pad(published, ((0, 0), (0, count - cand_k)), constant_values=-1)


def select_indices_jax(
    scores: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    topk: int,
    block_size: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool = False,
    batch_max: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Source publishes candidates without filtering its own selection.

    ``unordered``: see `_visible_top_k` (the selection may come back in any
    order with ``-1`` anywhere; FP8 attention re-sorts via `compact_records`).
    ``batch_max``: the whole batch's longest length when ``scores`` holds only
    part of the batch's queries (defaults to ``lengths.max()``).
    """
    count, width = scores.shape
    if topk < 1 or width < 1 or block_size < 1:
        raise ValueError("Positive top-k, score width and block size required")
    if candidate_write and sparse_logits:
        raise ValueError("Candidate sources must not use sparse logits")
    if candidates.ndim != 2 or candidates.shape[0] != count:
        raise ValueError("Candidate rows must match query rows")
    lengths = jnp.clip(lengths.reshape(count), 0, width)
    batch_max = (
        lengths.max() if batch_max is None else jnp.clip(batch_max.max(), 0, width)
    )
    logical = jnp.arange(width)[None, :]
    visible = logical < lengths[:, None]
    scores = jnp.where(visible, scores, -jnp.inf)
    published = candidates
    # When the candidate buffer covers every block, publication/filtering are
    # identities. Keep the caller's buffer untouched in this static case.
    if (candidate_write or sparse_logits) and candidates.shape[1] * block_size < width:
        blocks = (width + block_size - 1) // block_size
        if candidate_write:
            published = _publish_candidate_blocks(
                scores, lengths, candidates.shape[1], block_size, unordered
            )
        else:
            # One extra column absorbs invalid candidate IDs; no 3-D membership
            # tensor and no dependence on the order of candidate IDs.
            padded_blocks = ((blocks + 128) // 128) * 128
            valid = (candidates >= 0) & (candidates < blocks)
            ids = jnp.where(valid, candidates, blocks)
            membership = (
                jnp.zeros((count, padded_blocks), jnp.int32)
                .at[jnp.arange(count)[:, None], ids]
                .add(1)
            )
            allowed = jnp.broadcast_to(
                membership[:, :blocks, None] > 0, (count, blocks, block_size)
            ).reshape(count, blocks * block_size)[:, :width]
            # Match the upstream batch-wide short-context bypass.
            scores = jnp.where(allowed | (batch_max <= topk), scores, -jnp.inf)
    # Ascending: preserves V4.1's logical, hence attention accumulation, order.
    k = min(topk, width)
    indices = _visible_top_k(scores, k, lengths.max(), lengths, unordered)
    if unordered and width >= 2048 and width % 16 == 0 and k % 16 == 0:
        return _compact_selected(indices.astype(jnp.int32)), published
    values = jnp.take_along_axis(scores, jnp.maximum(indices, 0), axis=1)
    valid = (indices >= 0) & (values > -jnp.inf)
    selected = jnp.where(valid, indices, -1).astype(jnp.int32)
    if unordered:
        selected = _compact_selected(selected)
    return selected, published


def _select_candidate_tokens(
    scores: jax.Array,
    candidates: jax.Array,
    *,
    k: int,
    block_size: int,
    unordered: bool,
    valid_lengths: jax.Array | None = None,
    scheduling_group_id: int | None = None,
) -> jax.Array:
    """Select compact scores and map winners to logical token IDs."""
    if k == 0:
        return jnp.empty((scores.shape[0], 0), jnp.int32)
    if unordered and streaming_topk.is_supported(
        scores.shape[1],
        k,
        reconstruct_threshold=topk_reconstruction_threshold(k),
        logical_block_count=candidates.shape[1],
    ):
        return streaming_topk.streaming_topk(
            scores,
            valid_lengths=(
                None if valid_lengths is None else valid_lengths.reshape(-1, 1)
            ),
            logical_blocks=candidates,
            k=k,
            exclude_neg_inf=True,
            unordered=True,
            reconstruct_threshold=topk_reconstruction_threshold(k),
            scheduling_group_id=scheduling_group_id,
        )
    if unordered:
        values, slots = jax.lax.top_k(scores, k)
        logical = (
            jnp.take_along_axis(candidates, slots // block_size, axis=1) * block_size
            + slots % block_size
        )
        return jnp.where(jnp.isfinite(values), logical, -1)
    slots = jnp.broadcast_to(jnp.arange(scores.shape[1]), scores.shape)
    logical = (
        jnp.take_along_axis(candidates, slots // block_size, axis=1) * block_size
        + slots % block_size
    )
    _, logical, slots = jax.lax.sort(
        (~streaming_topk._ordered_bits(scores), logical, slots), dimension=1, num_keys=2
    )
    logical, slots = logical[:, :k], slots[:, :k]
    values = jnp.take_along_axis(scores, slots, axis=1)
    valid = jnp.isfinite(values) if unordered else values > -jnp.inf
    sentinel = jnp.iinfo(jnp.int32).max
    logical = jnp.sort(jnp.where(valid, logical, sentinel))
    return jnp.where(logical < sentinel, logical, -1)


def _score_and_select_candidates(
    q,
    weights,
    lengths,
    gathered_candidates,
    topk,
    candidate_block_size,
    unordered,
    context_width,
):
    (
        candidate_keys,
        candidate_block_ids,
        query_group_offsets,
        valid_queries,
        block_spans,
    ) = gathered_candidates
    k = min(topk, context_width, candidate_block_ids.shape[1] * candidate_block_size)
    lengths = jnp.where(valid_queries, jnp.clip(lengths, 0, context_width), 0)
    windows = candidate_windows(
        candidate_block_ids, block_spans, lengths, candidate_block_size
    )
    candidate_token_counts = jnp.maximum(windows[:, 2], windows[:, 3]) - windows[:, 0]
    num_queries = q.shape[0]
    candidate_token_capacity = candidate_block_ids.shape[1] * candidate_block_size
    query_chunk_size = indexer_query_rows(num_queries, PACKED_FP8_MQA_CONFIG.query_tile)
    query_chunk_size = (
        query_chunk_size
        if unordered and num_queries % query_chunk_size == 0
        else num_queries
    )

    def score(start, group):
        scorer = (
            fp8_gathered_mqa_logits.__wrapped__
            if query_chunk_size < num_queries
            else fp8_gathered_mqa_logits
        )
        scores = scorer(
            q,
            candidate_keys,
            weights.astype(jnp.float32),
            windows,
            query_start_loc=query_group_offsets,
            output_width=candidate_token_capacity,
            query_start=start,
            query_count=query_chunk_size,
        )
        return (
            scores
            if group is None
            else xla_metadata.set_xla_metadata(scores, _scheduling_group_id=group)
        )

    if unordered:

        def select(tile, scores, group):
            return _select_candidate_tokens(
                scores,
                jax.lax.dynamic_slice_in_dim(
                    candidate_block_ids, tile * query_chunk_size, query_chunk_size
                ),
                k=k,
                block_size=candidate_block_size,
                unordered=True,
                valid_lengths=jax.lax.dynamic_slice_in_dim(
                    candidate_token_counts, tile * query_chunk_size, query_chunk_size
                ),
                scheduling_group_id=group,
            )

        selected = pipeline_score_topk_unrolled(
            num_queries // query_chunk_size,
            lambda tile: tile * query_chunk_size,
            score,
            select,
            lambda tile, src, dst: jax.lax.dynamic_update_slice_in_dim(
                dst, src, tile * query_chunk_size, axis=0
            ),
            jnp.full((num_queries, k), -1, jnp.int32),
        )
    else:
        scores = score(jnp.int32(0), None)
        selected = _select_candidate_tokens(
            scores,
            candidate_block_ids,
            k=k,
            block_size=candidate_block_size,
            unordered=False,
        )
    return jnp.pad(
        selected,
        ((0, 0), (0, min(topk, context_width) - k)),
        constant_values=-1,
    )


def even_untiled_rows(tokens: int, limit: int, chunk: int) -> int | None:
    """The largest divisor of ``tokens`` that is at most ``limit`` and a multiple
    of ``chunk`` (the decode query chunk), or None. With it the rows split evenly,
    so a decode program above the untiled score cap keeps the pipelined path."""
    if chunk <= 0 or chunk >= tokens or tokens % chunk:
        return None
    fits = [d for d in range(chunk, min(limit, tokens) + 1, chunk) if tokens % d == 0]
    return fits[-1] if fits else None


def _even_untiled_rows(tokens: int, limit: int) -> int | None:
    """SGLANG_TPU_DSV41_IDX_EVEN_ROWS, read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_IDX_EVEN_ROWS.get():
        return None
    # Decode / verify programs only (extend programs keep today's split). An
    # evened program keeps the decode tile of 6 (validated), also when
    # IDX_PREFILL_QUERY_TILE8 is on: that option then still applies to extend
    # programs and to decode programs that cannot be evened.
    if tokens > tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get():
        _log_even_rows(tokens, limit, 0, None, "extend program")
        return None
    chunk = indexer_query_rows(tokens, PACKED_FP8_MQA_CONFIG.query_tile)
    rows = even_untiled_rows(tokens, limit, chunk)
    _log_even_rows(tokens, limit, chunk, rows, "")
    return rows


@functools.cache
def _log_even_rows(tokens: int, limit: int, chunk: int, rows, reason: str) -> None:
    import logging

    logging.getLogger(__name__).info(
        "[indexer] site=dsv41_idx_even_rows tokens=%d limit=%d chunk=%d used=%s rows=%s%s",
        tokens,
        limit,
        chunk,
        rows is not None,
        rows,
        f" reason={reason}" if reason else "",
    )


def _skip_past_pages(tokens: int) -> bool:
    """SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES, capped by ..._MAX_ROWS when set."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES.get():
        return False
    cap = tpu_envs.SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES_MAX_ROWS.get()
    return cap is None or tokens <= cap


@functools.cache
def _log_skip_past_pages(tokens: int, used: bool, reuse_keys: bool) -> None:
    """One line per traced (rows, used, reuse); with reuse_keys the kernel
    ignores the skip (reuse_bypass=True)."""
    import logging

    logging.getLogger(__name__).info(
        "[indexer] site=idx_skip_past_pages tokens=%d used=%s reuse_bypass=%s",
        tokens,
        used and not reuse_keys,
        used and reuse_keys,
    )


def _query_start_loc(requests: jax.Array, num_requests: int) -> jax.Array:
    """[num_requests + 1] row boundaries; padding (-1) rows join the last request."""
    last = num_requests - 1
    owners = jnp.where(requests >= 0, jnp.minimum(requests, last), last)
    bounds = jnp.arange(num_requests + 1, dtype=owners.dtype)
    return jnp.sum(owners[:, None] < bounds, axis=0, dtype=jnp.int32)


def _select_fp8_indexer_jax(
    q: jax.Array,
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    layout_args: tuple[int, ...],
    topk: int,
    block_size: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool,
    score_width: int,
    *,
    query_start_loc: jax.Array | None = None,
    prefill_chunk_rows: int | None = None,
    compact: bool = False,
    defer_publish: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``compact``: return selected ids valid-ascending then -1 (``compact_ids``).
    The pipelined block top-k path already returns that order and skips the sort.
    ``defer_publish``: where the pipelined path publishes with the SparseCore
    top-k, return its `DeferredPublish` operands instead of the published blocks
    (the caller issues them: ``ops/indexer._publish_deferred``)."""

    def done(result, already_compact=False):
        if not compact or already_compact:
            return result
        return compact_ids(result[0]), result[1]

    layout = PackedFP8Layout(*layout_args)
    tokens, width = q.shape[0], score_width
    if tokens == 0:
        return jnp.empty((0, min(topk, width)), jnp.int32), candidates
    if q.shape[1:] != (32, 128) or width < 1:
        raise ValueError(
            "Packed FP8 model scorer requires H32/D128 and nonempty context"
        )
    if candidate_write and sparse_logits:
        raise ValueError("Candidate sources must not use sparse logits")
    if (
        sparse_logits
        and block_size in (8, 16, 32, 64, 128)
        and candidates.shape[1] * block_size < width
    ):

        def sparse():
            if not candidates.shape[1]:
                return (
                    jnp.full((q.shape[0], min(topk, width)), -1, jnp.int32),
                    candidates,
                )
            gathered_candidates = prepare_candidates(
                banks,
                page_table,
                candidates,
                requests,
                layout,
                block_size,
                width,
                ascending=True,
            )
            return (
                _score_and_select_candidates(
                    q,
                    weights,
                    lengths,
                    gathered_candidates,
                    topk,
                    block_size,
                    unordered,
                    width,
                ),
                candidates,
            )

        return done(
            jax.lax.cond(
                jnp.minimum(batch_max.max(), width) <= topk,
                lambda: select_fp8_indexer_jax(
                    q,
                    banks,
                    page_table,
                    weights,
                    lengths,
                    candidates,
                    requests,
                    batch_max,
                    layout_args,
                    topk,
                    block_size,
                    False,
                    False,
                    unordered,
                    width,
                    query_start_loc=query_start_loc,
                ),
                sparse,
            )
        )
    key_tile = paged_mqa_key_tile(
        width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    query_tile = PACKED_FP8_MQA_CONFIG.query_tile
    capacity = (width + key_tile - 1) // key_tile * key_tile
    pages = page_table[:, : (width + layout.page_size - 1) // layout.page_size]
    pages = jnp.pad(
        pages,
        ((0, 0), (0, capacity // layout.page_size - pages.shape[1])),
        constant_values=-1,
    )

    rows = prefill_chunk_rows or min(
        max(tokens, query_tile),
        max(query_tile, _INDEX_UNTILED_SCORE_ELEMENTS // capacity),
    )
    evened = None
    if prefill_chunk_rows is None and rows < tokens:
        evened = _even_untiled_rows(tokens, rows)
        if evened is not None:
            rows = evened
    # Steps scored in row chunks (prefill-sized; also the CPU-export serving
    # path, which never sets prefill_chunk_rows) may take the prefill tile.
    # An evened decode program keeps the decode tile.
    if prefill_chunk_rows is not None or (rows < tokens and evened is None):
        query_tile = _prefill_query_tile()
        if query_tile != PACKED_FP8_MQA_CONFIG.query_tile:
            _log_prefill_query_tile(int(tokens), int(rows), int(width))
    padded = (tokens + rows - 1) // rows * rows
    # Callers group each request's queries contiguously in ascending request
    # order; padding requests (-1) trail them. Clamping padding to the last
    # request keeps that order, which the pipelined path relies on.
    safe_requests = jnp.where(
        requests >= 0,
        jnp.minimum(requests, page_table.shape[0] - 1),
        page_table.shape[0] - 1,
    )
    valid_requests = (requests >= 0) & (requests < page_table.shape[0])
    lengths = jnp.where(valid_requests, jnp.clip(lengths, 0, width), 0)
    inputs = (q, weights, lengths, candidates, safe_requests)
    inputs = tuple(
        jnp.pad(x, ((0, padded - tokens),) + ((0, 0),) * (x.ndim - 1)) for x in inputs
    )
    # Derived boundaries only count rows per request; they are valid only for
    # grouped rows, so the pipelined path below checks grouping at run time.
    derived_offsets = query_start_loc is None
    if derived_offsets:
        query_start_loc = _query_start_loc(requests, page_table.shape[0])
    if query_start_loc.shape != (page_table.shape[0] + 1,):
        raise ValueError("query_start_loc needs one entry per page-table row, plus one")
    # Trailing padding rows belong to the last request, as in safe_requests.
    query_offsets = jnp.minimum(query_start_loc.astype(jnp.int32), tokens)
    query_offsets = query_offsets.at[-1].set(tokens)
    if padded > tokens:
        # Tile padding rows own request 0, after its rows once sorted.
        query_offsets = query_offsets.at[1:].add(padded - tokens)
    stream_select = (
        unordered
        and not sparse_logits
        and streaming_topk.is_supported(
            width,
            topk,
            reconstruct_threshold=topk_reconstruction_threshold(topk),
        )
    )
    publish_rows = candidate_write and candidates.shape[1] * block_size < width
    select_topk = functools.partial(
        streaming_topk.streaming_topk,
        k=topk,
        exclude_neg_inf=True,
        reconstruct_threshold=topk_reconstruction_threshold(topk),
        # Attention re-sorts the records; skip ID tie-breaks and output sorting.
        unordered=unordered,
    )
    # TorchTPU traces on CPU with target TPU metadata. A publishing source
    # can rank keys and candidate blocks in the same SparseCore pass.
    export_source = (
        publish_rows
        and unordered
        and candidates.shape[1] == 2048
        and block_size == 8
        and topk == 512
        and padded == tokens
    )
    chunk_rows = prefill_chunk_rows or indexer_query_rows(
        tokens, PACKED_FP8_MQA_CONFIG.query_tile, cpu_export=export_source
    )
    # Decode top-k scans only the blocks that can hold a winner. Publishing
    # layers rank the same SparseCore block maxima for their candidates.
    select_block = block_size if publish_rows else _BLOCK_TOPK_BLOCK
    decode_tiles = (
        stream_select and prefill_chunk_rows is None and chunk_rows is not None
    )
    from sglang_tpu.envs import envs as tpu_envs

    # SGLANG_TPU_DSV41_IDX_MAXIMA: the dense scorer also reduces the
    # block maxima, which block top-k reads instead of a SparseCore pass over the
    # whole visible row. Publishing layers whose 8-key maxima overflow SparseCore
    # VMEM (1M contexts) select over 16-key blocks folded from them and publish
    # from the scorer's maxima directly, replacing streaming top-k and the
    # TensorCore block-max kernel.
    maxima_env = decode_tiles and maxima_rows_allowed(tokens)
    # SGLANG_TPU_DSV41_IDX_MAXIMA_SITES: "all", "block_topk" (plain layers only)
    # or "folded_1m" (the 1M publishing layer only), to attribute each site.
    sites = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_SITES.get()
    if sites not in ("all", "block_topk", "folded_1m"):
        raise ValueError(f"SGLANG_TPU_DSV41_IDX_MAXIMA_SITES={sites!r}")
    given_select = (
        maxima_env
        and sites != "folded_1m"
        and block_topk_maxima.is_supported(
            chunk_rows, capacity, topk, select_block, given_maxima=True
        )
    )
    folded_select = (
        maxima_env
        and sites != "block_topk"
        and publish_rows
        and not given_select
        and block_topk_maxima.is_supported(
            chunk_rows,
            capacity,
            topk,
            2 * select_block,
            given_maxima=True,
            maxima_block=select_block,
        )
    )
    if maxima_env:
        _log_maxima("block_topk", chunk_rows, capacity, given_select)
        if publish_rows:
            _log_maxima("folded_1m", chunk_rows, capacity, folded_select)
    block_select = (
        (stream_select or (export_source and chunk_rows <= rows))
        and prefill_chunk_rows is None
        and chunk_rows is not None
        and not (given_select or folded_select)
        and block_topk.is_supported(chunk_rows, capacity, topk, select_block)
    )
    pool = banks[0] if len(banks) == 1 else banks
    # SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES: key tiles load only the pages up to
    # their query group's longest row, bitwise. ..._MAX_ROWS (unset: every row
    # count) limits it to calls of at most that many rows (decode / verify /
    # decoder-tail buckets).
    skip_past_pages = _skip_past_pages(tokens)
    _log_skip_past_pages(
        tokens, skip_past_pages, prefill_chunk_rows is not None and capacity == key_tile
    )
    publish_blocks = (capacity + block_size - 1) // block_size
    # given_select / block_select rank both outputs in one SparseCore pass.
    defer = (
        defer_publish
        and publish_rows
        and not (given_select or block_select)
        and publishes_on_sparsecore(publish_blocks, candidates.shape[1], unordered)
    )

    def score(start, rows, inputs, *, pipelined, group=None, maxima=False):
        """Scores of `rows` queries from `start`; decode tiles share the inputs.

        `maxima` also returns the scores' block maxima for block top-k.
        """
        shared = pipelined and prefill_chunk_rows is None
        queries, row_weights, row_lengths = (
            inputs[:3]
            if shared
            else (jax.lax.dynamic_slice_in_dim(x, start, rows) for x in inputs[:3])
        )
        # Pipelined tiles inline inside the outer model jit so scheduling
        # metadata reaches the Pallas call instead of the inner jit boundary.
        scorer = fp8_paged_mqa_logits.__wrapped__ if pipelined else fp8_paged_mqa_logits
        scores = scorer(
            queries,
            pool,
            row_weights.astype(jnp.float32),
            row_lengths,
            pages,
            query_start_loc=(
                query_offsets if shared else jnp.clip(query_offsets - start, 0, rows)
            ),
            max_model_len=(
                capacity if stream_select or (block_select and pipelined) else width
            ),
            q_scale=jnp.ones_like(row_weights, dtype=jnp.float32),
            query_size=query_tile,
            cache_layout=layout,
            query_start=start if shared else 0,
            query_count=rows,
            reuse_keys=prefill_chunk_rows is not None and capacity == key_tile,
            skip_past_pages=skip_past_pages,
            **({"block_maxima": select_block} if maxima else {}),
        )
        if group is None:
            return scores
        tag = functools.partial(
            xla_metadata.set_xla_metadata, _scheduling_group_id=group
        )
        return jax.tree.map(tag, scores)

    def select_serial():
        order = jnp.argsort(inputs[-1], stable=True)
        sorted_inputs = tuple(x[order] for x in inputs)
        output = jnp.full((padded, min(topk, width)), -1, jnp.int32)
        published = jnp.full((padded, candidates.shape[1]), -1, jnp.int32)
        # Unroll SparseCore calls to avoid XLA loop lowering failures;
        # barriers bound score-buffer lifetimes.
        for index in range(padded // rows):
            start, output, published = jax.lax.optimization_barrier(
                (jnp.int32(index * rows), output, published)
            )
            scores = score(start, rows, sorted_inputs, pipelined=False)
            row_lengths, row_candidates = (
                jax.lax.dynamic_slice_in_dim(x, start, rows) for x in sorted_inputs[2:4]
            )
            if not stream_select:
                selected, row_candidates = select_indices_jax(
                    scores,
                    row_lengths,
                    row_candidates,
                    topk,
                    block_size,
                    candidate_write,
                    sparse_logits,
                    unordered,
                    batch_max,
                )
            else:
                selected = select_topk(scores, valid_lengths=row_lengths)
                if publish_rows:
                    row_candidates = _publish_candidate_blocks(
                        scores, row_lengths, candidates.shape[1], block_size, unordered
                    )
            output, published = (
                jax.lax.dynamic_update_slice_in_dim(dst, src, start, axis=0)
                for dst, src in zip((output, published), (selected, row_candidates))
            )
        inverse = jnp.argsort(order)
        return output[inverse][:tokens], published[inverse][:tokens]

    if (
        not (stream_select or block_select)
        or chunk_rows is None
        or chunk_rows > rows
        or padded != tokens
    ):
        return done(select_serial())

    def select(tile, scores, group):
        row_lengths = jax.lax.dynamic_slice_in_dim(
            inputs[2], tile * chunk_rows, chunk_rows
        )
        if folded_select:
            scores, maxima = scores
            from sglang_tpu.kernels.deepseek_v41.index_selection import dual_sc_topk

            from sglang_tpu.envs import mega_v4_bitwise_flag

            if (
                not defer
                and mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_L20_DUAL_SC_TOPK)
                and dual_sc_topk.is_supported(
                    chunk_rows,
                    capacity,
                    topk,
                    block_size=2 * select_block,
                    maxima_block=select_block,
                    publish=candidates.shape[1],
                    maxima_width=maxima.shape[1],
                )
            ):
                def _long_publish(raw_maxima, clipped_lengths):
                    cand_count = candidates.shape[1]
                    blocks_8 = raw_maxima.shape[1]
                    cand_k = min(cand_count, blocks_8)
                    b_scores = publication.newest_block_forced(
                        raw_maxima, clipped_lengths, block_size=block_size
                    )
                    b_lens = jnp.minimum(
                        (clipped_lengths + block_size - 1) // block_size, blocks_8
                    )
                    from sglang_tpu.dsv4 import sparsecore_topk as _sct

                    p_long = _sct._pick_partition(b_scores.shape[0], blocks_8, cand_k)
                    out = _sct._sc_topk_direct(
                        b_scores,
                        cand_k,
                        b_lens,
                        p=p_long,
                        write_empty=True,
                        return_scores=False,
                        scheduling_group_id=group,
                    ).astype(jnp.int32)
                    return jnp.pad(
                        out, ((0, 0), (0, cand_count - cand_k)), constant_values=-1
                    )

                return dual_sc_topk.dual_sc_l20_select(
                    scores,
                    maxima,
                    row_lengths,
                    k=topk,
                    publish=candidates.shape[1],
                    block_size=2 * select_block,
                    maxima_block=select_block,
                    long_publish_fn=_long_publish,
                    scheduling_group_id=group,
                )
            selected = block_topk_maxima.block_topk(
                scores,
                row_lengths,
                k=topk,
                block_size=2 * select_block,
                maxima=maxima,
                maxima_block=select_block,
                scheduling_group_id=group,
            )
            return selected, _publish_candidate_blocks(
                scores,
                row_lengths,
                candidates.shape[1],
                block_size,
                unordered,
                **(
                    {"block_maxima": maxima}
                    if tpu_envs.SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER.get()
                    else {
                        "block_scores": publication.visible_block_scores(
                            maxima, row_lengths, block_size=block_size
                        )
                    }
                ),
                scheduling_group_id=group,
                defer=defer,
            )
        if given_select:
            scores, maxima = scores
            # One SparseCore pass ranks the scorer's maxima for both outputs.
            return block_topk_maxima.block_topk(
                scores,
                row_lengths,
                k=topk,
                block_size=select_block,
                publish=candidates.shape[1] if publish_rows else 0,
                maxima=maxima,
                scheduling_group_id=group,
            )
        if block_select:
            # One SparseCore pass ranks the block maxima for both outputs.
            return block_topk.block_topk(
                scores,
                row_lengths,
                k=topk,
                block_size=select_block,
                publish=candidates.shape[1] if publish_rows else 0,
                scheduling_group_id=group,
            )
        selected = select_topk(
            scores, valid_lengths=row_lengths, scheduling_group_id=group
        )
        if publish_rows:
            return selected, _publish_candidate_blocks(
                scores,
                row_lengths,
                candidates.shape[1],
                block_size,
                unordered,
                scheduling_group_id=group,
                defer=defer,
            )
        return selected

    def write(tile, selected, output):
        update = functools.partial(
            jax.lax.dynamic_update_slice_in_dim, start_index=tile * chunk_rows, axis=0
        )
        return jax.tree.map(update, output, selected)

    def select_pipelined():
        # Grouped requests need neither sorting nor output reordering, so no
        # runtime branch to the serial path: a branch costs an overlay load at its
        # entry. Score tiles may split a request; the kernel resumes it mid-group.
        output = jnp.full((tokens, topk), -1, jnp.int32)
        if defer:
            output = (
                output,
                DeferredPublish(
                    jnp.full((tokens, publish_blocks), -jnp.inf, jnp.float32),
                    jnp.zeros((tokens,), jnp.int32),
                ),
            )
        elif publish_rows:
            output = (output, jnp.full(candidates.shape, -1, jnp.int32))
        pipeline = (
            pipeline_score_topk_bounded
            if prefill_chunk_rows is not None or publish_rows
            else pipeline_score_topk_unrolled
        )
        selected = pipeline(
            padded // chunk_rows,
            lambda tile: tile * chunk_rows,
            lambda start, group: score(
                start,
                chunk_rows,
                inputs,
                pipelined=True,
                group=group,
                maxima=given_select or folded_select,
            ),
            select,
            write,
            output,
        )
        published = candidates
        if defer:
            selected, published = selected
        elif publish_rows:
            selected, published = selected
            published = jnp.where(valid_requests[:, None], published, -1)
        # Batch-wide short-context bypass: every visible key, as in the reference.
        # A select rather than a cond keeps the scoring path free of branches.
        short = jnp.minimum(batch_max.max(), width) <= topk
        ids = jnp.arange(topk, dtype=jnp.int32)
        visible = jnp.where(ids < lengths[:tokens, None], ids, -1)
        return jnp.where(short, visible, selected), published

    # A caller-supplied query_start_loc asserts grouped rows, as upstream: no
    # runtime branch. Derived boundaries fall back to the sorting serial path.
    # Pipelined block top-k ids (and the short-context bypass) are already
    # valid-ascending then -1; the serial path sorts its own ids by request only.
    ascending = block_select or given_select or folded_select
    skip_stream = stream_skips_compact(
        compact,
        stream_select,
        ascending,
        tpu_envs.SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT.get(),
        tokens >= STREAM_NO_COMPACT_MIN_ROWS,
    )
    if tpu_envs.SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT.get() and compact:
        _log_stream_no_compact(tokens, capacity, skip_stream)
    pipelined_compact = ascending or skip_stream
    if not derived_offsets:
        return done(select_pipelined(), pipelined_compact)
    grouped = jnp.all(inputs[-1][1:] >= inputs[-1][:-1])
    return jax.lax.cond(
        grouped,
        lambda: done(select_pipelined(), pipelined_compact),
        lambda: done(select_serial()),
    )


def maxima_rows_allowed(tokens: int) -> bool:
    """SGLANG_TPU_DSV41_IDX_MAXIMA engages only for verify-sized programs: rows at
    most SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS (default 384 = 64 requests x 6).
    Extend programs (>= 512 rows) keep today's selection: there the scorer's
    maxima store costs more than block top-k saves."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA.get():
        return False
    return 0 < tokens <= tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()


def compact_ids(ids: jax.Array) -> jax.Array:
    """Valid (>= 0) ids ascending, then -1."""
    limit = jnp.iinfo(jnp.int32).max
    ids = jnp.sort(jnp.where(ids >= 0, ids, limit), axis=-1)
    return jnp.where(ids == limit, -1, ids)


def select_fp8_indexer_jax(
    q: jax.Array,
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    layout_args: tuple[int, ...],
    topk: int,
    block_size: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool,
    score_width: int,
    *,
    query_start_loc: jax.Array | None = None,
    compact: bool = False,
    defer_publish: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Select exact FP8 scores with a bounded, overlapped prefill working set.

    ``compact``: selected ids come back valid-ascending then -1.
    ``defer_publish``: see `_select_fp8_indexer_jax` (candidate sources only)."""
    arguments = (
        q,
        banks,
        page_table,
        weights,
        lengths,
        candidates,
        requests,
        batch_max,
        layout_args,
        topk,
        block_size,
        candidate_write,
        sparse_logits,
        unordered,
    )
    layout = PackedFP8Layout(*layout_args)
    width = paged_mqa_key_tile(
        score_width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    capacity = (score_width + width - 1) // width * width
    chunk = max(
        _prefill_query_tile(),
        _INDEX_UNTILED_SCORE_ELEMENTS // max(capacity, 1),
    )
    if (
        width >= score_width
        or chunk >= q.shape[0]
        or q.shape[0] % chunk
        or candidate_write
        or sparse_logits
        or not unordered
        or topk > width
        or jax.default_backend() != "tpu"
    ):
        if defer_publish:
            return _select_fp8_indexer_jax(
                *arguments,
                score_width,
                query_start_loc=query_start_loc,
                compact=compact,
                defer_publish=True,
            )
        return _select_fp8_indexer_jax(
            *arguments, score_width, query_start_loc=query_start_loc, compact=compact
        )

    # Preserve score-buffer row boundaries for both widths. Only contexts
    # covered by one K tile can narrow the scores and retain their keys.
    live = (requests >= 0) & (requests < page_table.shape[0])
    longest = jnp.where(live, lengths, 0).max()
    grouped = jnp.all(requests[1:] >= requests[:-1])
    return jax.lax.cond(
        grouped & (longest <= width),
        lambda: _select_fp8_indexer_jax(
            *arguments,
            width,
            query_start_loc=query_start_loc,
            compact=compact,
            prefill_chunk_rows=chunk,
        ),
        lambda: _select_fp8_indexer_jax(
            *arguments,
            score_width,
            query_start_loc=query_start_loc,
            compact=compact,
            prefill_chunk_rows=chunk,
        ),
    )


def prepare_fp8_candidates(
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    layout: tuple[int, ...],
    block: int,
    width: int,
) -> tuple[jax.Array, ...]:
    return tuple(
        prepare_candidates(
            banks,
            page_table,
            candidates,
            requests,
            PackedFP8Layout(*layout),
            block,
            width,
            ascending=True,
        )
    )


def _branch_free_consumers(rows: int) -> bool:
    """Whether consumer layers' prepared-candidate select runs with no
    conditional (read at trace time): decode / verify programs only (at most
    IDX_MAXIMA_MAX_ROWS rows), since a short extend batch would otherwise pay a
    whole discarded scoring pass."""
    from sglang_tpu.envs import envs as tpu_envs

    return 0 < rows <= tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()


def select_fp8_prepared(
    q: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    gathered_candidates: tuple[jax.Array, ...],
    topk: int,
    candidate_block_size: int,
    unordered: bool,
    context_width: int,
) -> jax.Array:
    gathered_candidates = PreparedCandidates(*gathered_candidates)
    lengths = jnp.where(gathered_candidates.valid_queries, lengths, 0)

    def short():
        ids = jnp.broadcast_to(
            jnp.arange(min(topk, context_width), dtype=jnp.int32),
            (q.shape[0], min(topk, context_width)),
        )
        return jnp.where(ids < lengths[:, None], ids, -1)

    if _branch_free_consumers(q.shape[0]):
        # No conditional: a short batch scores an empty view (zero lengths and
        # zero block spans, so no candidate window opens; its result is
        # discarded), a long one exactly today's inputs.
        is_short = jnp.max(lengths) <= topk
        view = gathered_candidates._replace(
            block_spans=jnp.where(is_short, 0, gathered_candidates.block_spans)
        )
        scored = _score_and_select_candidates(
            q,
            weights,
            jnp.where(is_short, 0, lengths),
            view,
            topk,
            candidate_block_size,
            unordered,
            context_width,
        )
        return jnp.where(is_short, short(), scored)

    return jax.lax.cond(
        jnp.max(lengths) <= topk,
        short,
        lambda: _score_and_select_candidates(
            q,
            weights,
            lengths,
            gathered_candidates,
            topk,
            candidate_block_size,
            unordered,
            context_width,
        ),
    )


def _candidate_tie_order(width: int, k: int, logical_block_count: int):
    """Column runs in the order `_select_candidate_tokens` (unordered) takes
    ties at the k-th score: the SparseCore top-k's scan order, or None (by
    column, as lax.top_k) where that path falls back."""
    if not streaming_topk.is_supported(
        width,
        k,
        reconstruct_threshold=topk_reconstruction_threshold(k),
        logical_block_count=logical_block_count,
    ):
        return None
    return streaming_topk.unordered_visit_order(
        width, k, generation=pltpu.get_tpu_info().generation
    )


def _score_and_select_fused(
    q, weights, lengths, gathered_candidates, topk, block, context_width, tables
):
    """`_score_and_select_candidates` with the top-k fused into the scorer
    (one call for all rows); IDs come back valid-ascending then -1, ties at
    the k-th score resolved as the SparseCore top-k resolves them."""
    keys, block_ids, offsets, valid_queries, block_spans = gathered_candidates
    capacity = block_ids.shape[1] * block
    k = min(topk, context_width, capacity)
    lengths = jnp.where(valid_queries, jnp.clip(lengths, 0, context_width), 0)
    windows = candidate_windows(block_ids, block_spans, lengths, block)
    if tables is None:
        tables = candidate_byte_table(block_ids, block)
    selected = fp8_gathered_mqa_topk(
        q,
        keys,
        weights.astype(jnp.float32),
        windows,
        tables,
        query_start_loc=offsets,
        output_width=capacity,
        k=k,
        block=block,
        tie_order=_candidate_tie_order(capacity, k, block_ids.shape[1]),
    )
    return jnp.pad(
        selected, ((0, 0), (0, min(topk, context_width) - k)), constant_values=-1
    )


def select_fp8_prepared_topk(
    q: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    gathered_candidates: tuple[jax.Array, ...],
    topk: int,
    candidate_block_size: int,
    context_width: int,
    tables: jax.Array | None = None,
) -> jax.Array:
    """`select_fp8_prepared` (unordered) with the TensorCore top-k fused into
    `fp8_gathered_mqa_topk`: no score buffer, SparseCore top-k or sort. IDs
    are valid-ascending then -1, as `compact_ids` returns them. ``tables``:
    `candidate_byte_table` of the prepared block IDs, built here when None."""
    gathered_candidates = PreparedCandidates(*gathered_candidates)
    lengths = jnp.where(gathered_candidates.valid_queries, lengths, 0)

    def short():
        ids = jnp.broadcast_to(
            jnp.arange(min(topk, context_width), dtype=jnp.int32),
            (q.shape[0], min(topk, context_width)),
        )
        return jnp.where(ids < lengths[:, None], ids, -1)

    def scored(lengths, view):
        return _score_and_select_fused(
            q,
            weights,
            lengths,
            view,
            topk,
            candidate_block_size,
            context_width,
            tables,
        )

    if _branch_free_consumers(q.shape[0]):
        is_short = jnp.max(lengths) <= topk
        view = gathered_candidates._replace(
            block_spans=jnp.where(is_short, 0, gathered_candidates.block_spans)
        )
        return jnp.where(
            is_short, short(), scored(jnp.where(is_short, 0, lengths), view)
        )

    return jax.lax.cond(
        jnp.max(lengths) <= topk,
        short,
        lambda: scored(lengths, gathered_candidates),
    )
