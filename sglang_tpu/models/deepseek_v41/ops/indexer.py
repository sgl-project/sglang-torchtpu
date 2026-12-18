# SPDX-License-Identifier: Apache-2.0
"""Torch ops over the DeepSeek-V4.1 packed FP8 indexer (ratio 1 and 2 layers).

Single bank, one device per process (no mesh). Each op is a
``cpu_export_jax_op`` over the shared kernels in
``sglang_tpu.kernels.deepseek_v41.index_selection``. ``write_index_k`` donates
the cache and returns its new value; the caller does ``index_k.copy_(result)``.

Layout (``memory_pool.DSV41TPUTokenToKVPool.get_index_k``): INT32
``[P * 33, 128]``, ``PackedFP8Layout(P, 33, 0, 128)``. Record ``full_loc // r``
lives on indexer page ``record // 128``; the per-request indexer page table is
``expand_index_page_table`` of the full page table for ratio 1 (full page p ->
indexer pages 2p, 2p + 1) and the full page table itself for ratio 2.

Numerics follow the vllm-torchtpu epic (``indexer_fp8._quantize_query``,
``_produce_index_k``): Q and K are RoPE'd and rounded to BF16, then quantized
per 128-vector to E4M3 with a power-of-two scale. K scales live in the cache;
the Q scale is folded into the FP32 head weights once, inside ``select``.
"""

# PEP 563 must stay off so cpu_export_jax_op sees real jax.Array annotations.

import functools
from threading import Lock

import jax
import jax.numpy as jnp
import torch

from sglang_tpu._logging import get_logger
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
    write_fp8_records,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.selection import (
    DeferredPublish,
    _query_start_loc,
    prepare_fp8_candidates,
    publish_sparsecore,
    select_fp8_indexer_jax,
    select_fp8_prepared,
    select_fp8_prepared_topk,
)

logger = get_logger(__name__)

INDEX_TOPK = 512
CANDIDATE_BLOCK_SIZE = 8

_OP_PREFIX = "sglang_tpu_pallas::dsv41_indexer_"
_OPS: dict = {}
_OPS_LOCK = Lock()


# =============================================================================
# JAX bridges (traced by cpu_export_jax_op; non-array arguments are static)
# =============================================================================


def _write_index_k(
    index_k: jax.Array,
    records: jax.Array,
    keys: jax.Array,
    pages: int,
    page_stride: int,
    page_offset: int,
    page_size: int,
) -> jax.Array:
    layout = PackedFP8Layout(pages, page_stride, page_offset, page_size)
    return write_fp8_records((index_k,), records, keys.astype(jnp.bfloat16), layout)[0]


def _block_compact() -> bool:
    """SGLANG_TPU_DSV41_IDX_BLOCK_COMPACT: compact selected ids inside the
    selection, skipping the redundant sort on the block top-k path."""
    from sglang_tpu.envs import envs as tpu_envs

    on = bool(tpu_envs.SGLANG_TPU_DSV41_IDX_BLOCK_COMPACT.get())
    if on:
        _log_block_compact()
    return on


@functools.cache
def _log_block_compact() -> None:
    logger.info("[dsv41][idx_block_compact] on: block top-k ids skip the _compact sort")


def _compact(ids: jax.Array) -> jax.Array:
    """Valid (>= 0) ids ascending, then -1."""
    limit = jnp.iinfo(jnp.int32).max
    ids = jnp.sort(jnp.where(ids >= 0, ids, limit), axis=-1)
    return jnp.where(ids == limit, -1, ids)


def _visible_ids(lengths: jax.Array, count: int) -> jax.Array:
    ids = jnp.arange(count, dtype=jnp.int32)[None, :]
    return jnp.where(ids < lengths[:, None], ids, -1)


def _mask_pages_past_rows(
    index_pages: jax.Array,
    requests: jax.Array,
    lengths: jax.Array,
    page_size: int,
) -> jax.Array:
    """Invalidate storage pages at or past each page-table row's longest query.

    Columns past a request's context hold leftover req_to_token entries: 0 in a
    never-used row, so every one names page 0 (or pages 0 and 1 for ratio 1).
    Those keys already score -inf by length; -1 lets the dense scorer spread
    masked reads instead of queueing hundreds of DMAs of page 0 per K tile.
    """
    count = index_pages.shape[0]
    live = (requests >= 0) & (requests < count)
    # A [tokens, rows] TensorCore comparison; a segment max would lower to a
    # SparseCore scatter.
    owner = live[:, None] & (requests[:, None] == jnp.arange(count, dtype=jnp.int32))
    row_keys = jnp.max(jnp.where(owner, lengths[:, None], 0), axis=0, initial=0)
    starts = jnp.arange(index_pages.shape[1], dtype=jnp.int32) * page_size
    return jnp.where(starts[None, :] < row_keys[:, None], index_pages, -1)


def _select(
    q: jax.Array,
    weights: jax.Array,
    index_k: jax.Array,
    index_pages: jax.Array,
    requests: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    pages: int,
    page_stride: int,
    page_offset: int,
    page_size: int,
    topk: int,
    block_size: int,
    publish: bool,
    consume: bool,
) -> tuple[jax.Array, jax.Array]:
    return _select_impl(
        q,
        weights,
        index_k,
        index_pages,
        requests,
        lengths,
        candidates,
        (pages, page_stride, page_offset, page_size),
        topk=topk,
        block_size=block_size,
        publish=publish,
        consume=consume,
        defer=False,
    )


def _select_deferred(
    q: jax.Array,
    weights: jax.Array,
    index_k: jax.Array,
    index_pages: jax.Array,
    requests: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    pages: int,
    page_stride: int,
    page_offset: int,
    page_size: int,
    topk: int,
    block_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """A candidate source's `_select` that leaves its SparseCore publication top-k
    to `_publish_deferred` (SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER): ``(selected,
    candidates, block scores f32 [T, blocks], block lengths i32 [T])``. A path
    that publishes another way returns ``(selected, published, f32 [T, 0], i32
    [T])``: the caller reads the block scores' width."""
    selected, published = _select_impl(
        q,
        weights,
        index_k,
        index_pages,
        requests,
        lengths,
        candidates,
        (pages, page_stride, page_offset, page_size),
        topk=topk,
        block_size=block_size,
        publish=True,
        consume=False,
        defer=True,
    )
    if isinstance(published, DeferredPublish):
        return selected, candidates, *published
    tokens = candidates.shape[0]
    empty = jnp.zeros((tokens, 0), jnp.float32), jnp.zeros((tokens,), jnp.int32)
    return selected, published, *empty


def _publish_deferred(
    block_scores: jax.Array,
    block_lengths: jax.Array,
    requests: jax.Array,
    lengths: jax.Array,
    fence: jax.Array,
    rows: int,
    width: int,
    topk: int,
    block_size: int,
    count: int,
) -> jax.Array:
    """The blocks `_select` publishes, from `_select_deferred`'s operands: the
    SparseCore top-k issued only after ``fence`` (the source layer's gathered
    records) through one barrier, then the same masks `_select_sc_outside_cond`
    and the pipelined selection apply. ``requests`` / ``lengths`` are the
    select's inputs; ``rows`` is its index page table's row count."""
    (block_scores, block_lengths), _ = jax.lax.optimization_barrier(
        ((block_scores, block_lengths), fence)
    )
    raw = publish_sparsecore(block_scores, block_lengths, count)
    masks = _branch_free_masks(requests, lengths, rows=rows, width=width, topk=topk)
    live, lengths, short, valid_requests = masks
    raw = jnp.where(valid_requests[:, None], raw, -1)
    visible = _visible_ids(-(-lengths // block_size), count)
    return jnp.where(live[:, None], jnp.where(short, visible, raw), -1)


def _branch_free_masks(requests, lengths, *, rows, width, topk):
    """(live, clipped lengths, short batch, the pipelined selection's valid
    requests) exactly as `_select_impl` and `_select_sc_outside_cond` derive
    them for a decode / verify batch."""
    live = (requests >= 0) & (requests < rows)
    lengths = jnp.where(live, jnp.clip(lengths, 0, width), 0)
    short = lengths.max().reshape(1)[0] <= topk
    grouped = jnp.maximum(
        jax.lax.cummax(jnp.where(live, requests, -1), axis=0), 0
    ).astype(requests.dtype)
    score_requests = jnp.where(jnp.logical_not(short), grouped, -1)
    valid_requests = (score_requests >= 0) & (score_requests < rows)
    return live, lengths, short, valid_requests


def _select_impl(
    q: jax.Array,
    weights: jax.Array,
    index_k: jax.Array,
    index_pages: jax.Array,
    requests: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    layout_args: tuple[int, int, int, int],
    *,
    topk: int,
    block_size: int,
    publish: bool,
    consume: bool,
    defer: bool,
):
    page_size = layout_args[3]
    tokens, count = candidates.shape
    width = index_pages.shape[1] * page_size
    k = min(topk, width)
    if tokens == 0:
        return jnp.empty((0, k), jnp.int32), candidates
    live = (requests >= 0) & (requests < index_pages.shape[0])
    lengths = jnp.where(live, jnp.clip(lengths, 0, width), 0)
    batch_max = lengths.max().reshape(1)
    # The candidate buffer covers every block: publication and filtering are
    # identities and the buffer passes through, as in the epic.
    filters = (publish or consume) and count * block_size < width

    def every_visible_id():
        published = candidates
        if publish and filters:
            published = _visible_ids(-(-lengths // block_size), count)
        return _visible_ids(lengths, k), published

    def scored():
        q8, q_scales, _ = quantize_index_rows(q)
        masked_pages = _mask_pages_past_rows(index_pages, requests, lengths, page_size)
        selected, published = select_fp8_indexer_jax(
            q8,
            (index_k,),
            masked_pages,
            weights.astype(jnp.float32) * q_scales,
            lengths,
            candidates,
            requests,
            batch_max,
            layout_args,
            topk,
            block_size,
            publish,
            consume,
            True,
            width,
            compact=_block_compact(),
        )
        if _block_compact():
            # Compacted inside the selection; the block top-k path skips the sort.
            return selected[:, :k], published
        return _compact(selected[:, :k]), published

    # A source whose buffer cannot hold every block of a top-k-long context
    # must rank its blocks even when the selection itself is short.
    if publish and filters and count * block_size < topk:
        return scored()
    if _sc_outside_cond(consume=consume, tokens=tokens, width=width):
        return _select_sc_outside_cond(
            q,
            weights,
            index_k,
            index_pages,
            requests,
            lengths,
            candidates,
            batch_max,
            layout_args,
            topk=topk,
            block_size=block_size,
            publish=publish,
            every_visible_id=every_visible_id,
            defer=defer,
        )
    # Batch-wide short-context rule of the epic (`_all_indices_fit` statically,
    # `batch_max <= topk` at run time): every visible id, no scoring.
    return jax.lax.cond(batch_max[0] <= topk, every_visible_id, scored)


def _sc_outside_cond(*, consume: bool, tokens: int, width: int) -> bool:
    """SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE, for plain and publishing layers of
    decode / verify programs: candidate consumers keep the cond, and so do
    programs above IDX_MAXIMA_MAX_ROWS rows (extend), where a short batch would
    pay a whole discarded scoring pass to save one conditional."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE.get():
        return False
    reason = ""
    if consume:
        reason = "candidate consumer"
    elif tokens > tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get():
        reason = "extend program (rows above IDX_MAXIMA_MAX_ROWS)"
    _log_sc_outside_cond(not reason, tokens, width, reason)
    return not reason


@functools.cache
def _log_sc_outside_cond(used: bool, tokens: int, width: int, reason: str) -> None:
    logger.info(
        "[indexer] site=dsv41_indexer_sc_outside_cond used=%s tokens=%d width=%d%s",
        used,
        tokens,
        width,
        f" reason={reason}" if reason else "",
    )


@functools.cache
def _log_branch_free(used: bool) -> None:
    logger.info("[indexer] site=dsv41_indexer_branch_free used=%s", used)


def _select_sc_outside_cond(
    q: jax.Array,
    weights: jax.Array,
    index_k: jax.Array,
    index_pages: jax.Array,
    requests: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    batch_max: jax.Array,
    layout_args: tuple[int, int, int, int],
    *,
    topk: int,
    block_size: int,
    publish: bool,
    every_visible_id,
    defer: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """`_select`'s result with no conditional: the scored path's SparseCore top-k
    runs outside any lax.cond, so XLA may overlap its waits with independent
    TensorCore work.

    The scored path runs unconditionally with an explicit query_start_loc
    (equal to the one it derives), which skips its grouped-rows cond. It scores
    this rank's lengths only when the batch is long; otherwise zero visible keys
    (no key tile is read) and its result is discarded. Short batches get every
    visible id. Requires grouped rows (each request contiguous, ascending), which
    decode / verify batches satisfy.
    """
    rows = index_pages.shape[0]
    width = index_pages.shape[1] * layout_args[3]
    short = batch_max[0] <= topk
    _log_branch_free(True)
    # Rows come request-contiguous in ascending order, but an invalid row
    # (e.g. cache slot 0) is -1 in place. Such rows take the previous row's
    # request (request 0 before the first one); their lengths are already 0,
    # so they select nothing and the rows stay grouped.
    live = (requests >= 0) & (requests < rows)
    requests = jnp.maximum(
        jax.lax.cummax(jnp.where(live, requests, -1), axis=0), 0
    ).astype(requests.dtype)
    # An invalid row can now share a query tile with live rows: zero its
    # query and weights so no non-finite padding activation reaches the
    # tile's shared head reduction.
    q = jnp.where(live[:, None, None], q, 0).astype(q.dtype)
    weights = jnp.where(live[:, None], weights, 0).astype(weights.dtype)
    long = jnp.logical_not(short)
    # A short batch scores an all-padding view (every row request -1, length
    # 0): its inputs keep the scorer's contracts (grouped rows, batch_max equal
    # to the longest length) and the result is discarded.
    score_requests = jnp.where(long, requests, -1)
    score_lengths = jnp.where(long, lengths, 0)
    score_batch_max = jnp.where(long, batch_max, 0)
    q8, q_scales, _ = quantize_index_rows(q)
    masked_pages = _mask_pages_past_rows(
        index_pages, score_requests, score_lengths, layout_args[3]
    )
    k = min(topk, width)
    selected, published = select_fp8_indexer_jax(
        q8,
        (index_k,),
        masked_pages,
        weights.astype(jnp.float32) * q_scales,
        score_lengths,
        candidates,
        score_requests,
        score_batch_max,
        layout_args,
        topk,
        block_size,
        candidate_write=publish,
        sparse_logits=False,
        unordered=True,
        score_width=width,
        query_start_loc=_query_start_loc(score_requests, rows),
        compact=_block_compact(),
        **({"defer_publish": True} if defer else {}),
    )
    selected = selected[:, :k] if _block_compact() else _compact(selected[:, :k])
    visible = every_visible_id()
    # Invalid rows select and publish nothing (their lengths are 0 on every path).
    selected = jnp.where(live[:, None], jnp.where(short, visible[0], selected), -1)
    if isinstance(published, DeferredPublish):
        # _publish_deferred applies the masks below to the top-k it issues.
        return selected, published
    if publish and candidates.shape[1] * block_size < width:
        # Computed (publishing layers with filters); otherwise the buffer
        # passes through unchanged.
        published = jnp.where(
            live[:, None], jnp.where(short, visible[1], published), -1
        )
    return selected, published


def _prepare_candidates(
    index_k: jax.Array,
    index_pages: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    pages: int,
    page_stride: int,
    page_offset: int,
    page_size: int,
    block_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    layout_args = (pages, page_stride, page_offset, page_size)
    width = index_pages.shape[1] * page_size
    return prepare_fp8_candidates(
        (index_k,), index_pages, candidates, requests, layout_args, block_size, width
    )


def _prepared_ids(q, weights, lengths, prepared, width, topk, block_size):
    """The SparseCore top-k's raw (unordered, -1 padded) consumer IDs."""
    q8, q_scales, _ = quantize_index_rows(q)
    return select_fp8_prepared(
        q8,
        weights.astype(jnp.float32) * q_scales,
        jnp.clip(lengths, 0, width),
        prepared,
        topk,
        block_size,
        True,
        width,
    )


def _select_prepared(
    q: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    keys: jax.Array,
    block_ids: jax.Array,
    offsets: jax.Array,
    valid: jax.Array,
    spans: jax.Array,
    width: int,
    topk: int,
    block_size: int,
) -> jax.Array:
    prepared = (keys, block_ids, offsets, valid, spans)
    selected = _prepared_ids(q, weights, lengths, prepared, width, topk, block_size)
    return _compact(selected[:, : min(topk, width)])


def _select_prepared_fenced(
    q: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    keys: jax.Array,
    block_ids: jax.Array,
    offsets: jax.Array,
    valid: jax.Array,
    spans: jax.Array,
    fence: jax.Array,
    width: int,
    topk: int,
    block_size: int,
) -> tuple[jax.Array, jax.Array]:
    """`_select_prepared` with ``fence`` (independent TensorCore work's output)
    and the raw top-k IDs through one optimization barrier before the sort, so
    XLA schedules that work inside the top-k's wait (Perf Lab LF-0094). Both
    pass through unchanged."""
    prepared = (keys, block_ids, offsets, valid, spans)
    selected = _prepared_ids(q, weights, lengths, prepared, width, topk, block_size)
    selected, fence = jax.lax.optimization_barrier((selected, fence))
    return _compact(selected[:, : min(topk, width)]), fence


def _select_prepared_topk(
    q: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    keys: jax.Array,
    block_ids: jax.Array,
    offsets: jax.Array,
    valid: jax.Array,
    spans: jax.Array,
    width: int,
    topk: int,
    block_size: int,
) -> jax.Array:
    """`_select_prepared` with the TensorCore top-k fused into the scorer: the
    IDs come back valid-ascending then -1, so no `_compact` sort."""
    q8, q_scales, _ = quantize_index_rows(q)
    return select_fp8_prepared_topk(
        q8,
        weights.astype(jnp.float32) * q_scales,
        jnp.clip(lengths, 0, width),
        (keys, block_ids, offsets, valid, spans),
        topk,
        block_size,
        width,
    )


def fused_topk_reason(*, rows: int, count: int, block_size: int, width: int, topk: int):
    """Why a candidate-consumer select of ``rows`` rows keeps the SparseCore top-k
    (SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS), or None."""
    from sglang_tpu.envs import envs as tpu_envs

    max_rows = tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS.get()
    if max_rows <= 0:
        return "off"
    if rows > max_rows:
        return f"rows>{max_rows}"
    # fp8_gathered_mqa_topk's k: a power of two, a multiple of 128.
    k = min(topk, width, count * block_size)
    if k != topk or k % PAGE_RECORDS or k & (k - 1):
        return f"k={k}"
    return None


_FUSED_TOPK_LOGGED: set = set()


def _log_fused_topk(rows: int, why) -> None:
    if (rows, why) in _FUSED_TOPK_LOGGED:
        return
    _FUSED_TOPK_LOGGED.add((rows, why))
    logger.info(
        "[dsv41] site=idx_fused_topk rows=%d used=%s%s",
        rows,
        why is None,
        "" if why is None else f" why={why}",
    )


# =============================================================================
# Fakes and registration
# =============================================================================


def _fake_write_index_k(index_k, records, keys, *_):
    return torch.empty_like(index_k)


def _fake_select(
    q, weights, index_k, index_pages, requests, lengths, candidates, *static_args
):
    page_size, topk = static_args[3], static_args[4]
    width = index_pages.shape[1] * page_size
    return (
        q.new_empty((q.shape[0], min(topk, width)), dtype=torch.int32),
        torch.empty_like(candidates),
    )


def _fake_publish_deferred(block_scores, *args):
    count = args[-1]
    return block_scores.new_empty((block_scores.shape[0], count), dtype=torch.int32)


def _fake_select_prepared(q, *args):
    width, topk = args[-3], args[-2]
    return q.new_empty((q.shape[0], min(topk, width)), dtype=torch.int32)


def _fake_select_prepared_fenced(q, *args):
    return _fake_select_prepared(q, *args), torch.empty_like(args[-4])


# name -> (JAX function, fake, donated argument positions); a None fake keeps
# cpu_export_jax_op's exported shapes (the candidate gather pads its rows).
_DEFINITIONS = {
    "write_index_k": (_write_index_k, _fake_write_index_k, (0,)),
    "select": (_select, _fake_select, ()),
    "select_deferred": (_select_deferred, None, ()),
    "publish_deferred": (_publish_deferred, _fake_publish_deferred, ()),
    "prepare_candidates": (_prepare_candidates, None, ()),
    "select_prepared": (_select_prepared, _fake_select_prepared, ()),
    "select_prepared_topk": (_select_prepared_topk, _fake_select_prepared, ()),
    "select_prepared_fenced": (
        _select_prepared_fenced,
        _fake_select_prepared_fenced,
        (),
    ),
}


def _op(name: str):
    op = _OPS.get(name)
    if op is not None:
        return op
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    with _OPS_LOCK:
        op = _OPS.get(name)
        if op is None:
            function, fake, donated = _DEFINITIONS[name]
            op = cpu_export_jax_op(_OP_PREFIX + name, function, donate_argnums=donated)
            if fake is not None:
                op.register_fake(fake)
            _OPS[name] = op
    return op


def register_indexer_ops() -> None:
    """Register every op; call before torch.compile traces the model."""
    for name in _DEFINITIONS:
        _op(name)


# =============================================================================
# Public interface
# =============================================================================


def _i32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.int32 else x.to(torch.int32)


def head_weights(
    weights_proj_out: torch.Tensor, *, n_heads: int, head_dim: int
) -> torch.Tensor:
    """FP32 ``weights_proj(x) * head_dim**-0.5 * n_heads**-0.5`` [T, H].

    FP32 and two roundings as in the epic (``attention._prepare_tpu``); core
    ``DeepseekV41Indexer.head_weights`` scales once, in BF16.
    """
    return weights_proj_out.float() * head_dim**-0.5 * n_heads**-0.5


def write_index_k(
    index_k: torch.Tensor,
    records: torch.Tensor,
    keys: torch.Tensor,
    layout: tuple[int, int, int, int],
) -> torch.Tensor:
    """Quantize normed, RoPE'd BF16 ``keys`` [N, 128] and write them at ``records``.

    ``records`` [N] i32 is ``full_loc // r`` per compressed key; -1 skips, and
    valid records must be unique. ``layout`` is ``pool.index_k_layout(layer)``.
    Returns the new ``index_k``; the caller does ``index_k.copy_(...)``.
    """
    return _op("write_index_k")(
        index_k, _i32(records), keys.reshape(-1, PAGE_RECORDS), *layout
    )


def select(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    index_pages: torch.Tensor,
    requests: torch.Tensor,
    lengths: torch.Tensor,
    candidates: torch.Tensor,
    layout: tuple[int, int, int, int],
    *,
    topk: int = INDEX_TOPK,
    block_size: int = CANDIDATE_BLOCK_SIZE,
    publish: bool = False,
    consume: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``topk`` logical compressed ids per query from the packed FP8 cache.

    ``q`` [T, 32, 128] BF16, RoPE'd, not quantized (the op quantizes it).
    ``weights`` [T, 32] FP32 from `head_weights`, without any Q scale.
    ``index_pages`` [B, C'] i32 indexer page table; the score width is
    ``C' * 128`` compressed positions. ``requests`` [T] i32 row into
    ``index_pages``, -1 on padding rows, each request's rows contiguous.
    ``lengths`` [T] i32 visible compressed keys, ``(pos + 1) // r``.
    ``candidates`` [T, K] i32 candidate block ids (``K`` may be 0 off the
    candidate scheme); ``publish`` for the candidate-source layer,
    ``consume`` for later index layers.

    Returns ``selected`` [T, min(topk, C' * 128)] i32 ids in ``[0, length)``,
    ascending, -1 padded; and ``blocks`` [T, K] i32, the published block ids
    (unordered, -1 padded) under ``publish``, else ``candidates`` unchanged.
    When every live length is at most ``topk`` the selection is every visible
    id and ``blocks`` every visible block, with no scoring.
    """
    assert not (publish and consume), "a candidate source does not filter"
    return _op("select")(
        q,
        weights,
        index_k,
        _i32(index_pages),
        _i32(requests),
        _i32(lengths).reshape(-1),
        _i32(candidates),
        *layout,
        topk,
        block_size,
        publish,
        consume,
    )


def select_deferred(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    index_pages: torch.Tensor,
    requests: torch.Tensor,
    lengths: torch.Tensor,
    candidates: torch.Tensor,
    layout: tuple[int, int, int, int],
    *,
    topk: int = INDEX_TOPK,
    block_size: int = CANDIDATE_BLOCK_SIZE,
) -> tuple[torch.Tensor, ...]:
    """A candidate source's ``select`` (``publish=True``) with its SparseCore
    publication top-k left to `publish_deferred`: ``(selected, blocks,
    block_scores, block_lengths)``. ``block_scores.shape[1] == 0`` means this
    path published itself and ``blocks`` holds the result; otherwise ``blocks``
    is ``candidates`` and `publish_deferred` of the last two gives it."""
    return _op("select_deferred")(
        q,
        weights,
        index_k,
        _i32(index_pages),
        _i32(requests),
        _i32(lengths).reshape(-1),
        _i32(candidates),
        *layout,
        topk,
        block_size,
    )


def publish_deferred(
    block_scores: torch.Tensor,
    block_lengths: torch.Tensor,
    requests: torch.Tensor,
    lengths: torch.Tensor,
    fence: torch.Tensor,
    *,
    rows: int,
    width: int,
    topk: int = INDEX_TOPK,
    block_size: int = CANDIDATE_BLOCK_SIZE,
    count: int,
) -> torch.Tensor:
    """The blocks ``select`` publishes, from `select_deferred`'s operands, with
    the SparseCore top-k issued after ``fence`` is computed. ``requests`` /
    ``lengths`` are the select's; ``rows`` its index page table's rows,
    ``width`` its score width, ``count`` the candidates' columns."""
    return _op("publish_deferred")(
        block_scores,
        _i32(block_lengths),
        _i32(requests),
        _i32(lengths).reshape(-1),
        fence,
        rows,
        width,
        topk,
        block_size,
        count,
    )


def uses_prepared_candidates(*, count: int, block_size: int, width: int) -> bool:
    """Whether a candidate consumer scores only its candidate blocks (the epic's
    sparse-logits path); otherwise ``select`` scores the whole context."""
    return block_size in (8, 16, 32, 64, 128) and 0 < count * block_size < width


def prepare_candidates(
    index_k: torch.Tensor,
    index_pages: torch.Tensor,
    candidates: torch.Tensor,
    requests: torch.Tensor,
    layout: tuple[int, int, int, int],
    *,
    block_size: int = CANDIDATE_BLOCK_SIZE,
) -> tuple[torch.Tensor, ...]:
    """Gather the packed FP8 K of every query's candidate blocks, once per batch.

    Every consumer layer of one source reads the same candidates and index K, so
    the caller shares the result (the epic's ``packed_fp8_candidate_keys``
    stage cache): the gathered K is ``[tokens * 2 * K * block / 128 * 33, 128]``
    int32, 8.25 GiB at 2048 tokens and K = 2048.
    """
    return _op("prepare_candidates")(
        index_k,
        _i32(index_pages),
        _i32(candidates),
        _i32(requests),
        *layout,
        block_size,
    )


def select_prepared(
    q: torch.Tensor,
    weights: torch.Tensor,
    lengths: torch.Tensor,
    prepared: tuple[torch.Tensor, ...],
    *,
    width: int,
    topk: int = INDEX_TOPK,
    block_size: int = CANDIDATE_BLOCK_SIZE,
) -> torch.Tensor:
    """``select``'s consumer result from ``prepare_candidates``'s gathered K.

    ``width`` is ``index_pages.shape[1] * 128``; the other arguments are as in
    ``select``. Returns ``selected`` only; the candidates pass through.
    """
    rows, count = q.shape[0], prepared[1].shape[1]
    why = fused_topk_reason(
        rows=rows, count=count, block_size=block_size, width=width, topk=topk
    )
    if why != "off":
        _log_fused_topk(rows, why)
    name = "select_prepared_topk" if why is None else "select_prepared"
    return _op(name)(
        q,
        weights,
        _i32(lengths).reshape(-1),
        *prepared,
        width,
        topk,
        block_size,
    )


def select_prepared_fenced(
    q: torch.Tensor,
    weights: torch.Tensor,
    lengths: torch.Tensor,
    prepared: tuple[torch.Tensor, ...],
    fence: torch.Tensor,
    *,
    width: int,
    topk: int = INDEX_TOPK,
    block_size: int = CANDIDATE_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``select_prepared``'s SparseCore path, with ``fence`` and the raw top-k IDs
    through one barrier (`_select_prepared_fenced`): ``(selected, fence)``."""
    from sglang_tpu.envs import envs as tpu_envs

    rows, count = q.shape[0], prepared[1].shape[1]
    why = fused_topk_reason(
        rows=rows, count=count, block_size=block_size, width=width, topk=topk
    )
    if why is None and not tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL.get():
        raise ValueError("the fused TensorCore top-k has no SparseCore wait to fence")
    if why is None:
        why = "yield_to_fill"
    if why != "off":
        _log_fused_topk(rows, why)
    return _op("select_prepared_fenced")(
        q,
        weights,
        _i32(lengths).reshape(-1),
        *prepared,
        fence,
        width,
        topk,
        block_size,
    )


def index_k_rows(pages: int) -> int:
    """INT32 rows of a ``pages``-page cache."""
    return pages * PAGE_ROWS
