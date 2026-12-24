# SPDX-License-Identifier: Apache-2.0
"""Torch ops over the DeepSeek-V4.1 packed FP8 indexer (ratio 1 and 2 layers).

One device per process (no mesh). Each op is a
``cpu_export_jax_op`` over the shared kernels in
``sglang_tpu.kernels.index_selection`` and the V4.1 candidate kernels in
``models.deepseek_v41.kernels.index_candidates``. ``write_index_k`` donates
the cache and returns its new value; the caller does ``index_k.copy_(result)``.

Layout (``memory_pool.DSV41TPUTokenToKVPool.get_index_k_root`` /
``get_index_k``): tile-aligned packed FP8 int32 roots
``[P_full, rows_per_full, 128]`` and flat views ``[P * page_stride, 128]``
(``page_stride=36`` for ratio 1, ``40`` for ratio 2; ``fp8.pages.cache_layout``
also accepts tight uint8 ``[P, 33, 4, 128]`` when ``page_stride=0``). Record
``full_loc // r`` lives on indexer page ``record // 128``; the per-request
indexer page table is ``expand_index_page_table`` of the full page table for
ratio 1 (full page p -> indexer pages 2p, 2p + 1) and the full page table
itself for ratio 2.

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
from sglang_tpu.kernels.index_selection.fp8.cache import (
    quantize_index_rows,
    write_index_keys,
)
from sglang_tpu.kernels.index_selection.fp8.pages import TOKENS_PER_ROW
from sglang_tpu.kernels.index_selection.selection import _query_start_loc
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.selection import (
    prepare_candidate_keys,
    select_fp8_prepared_topk,
    select_from_prepared_candidates,
    select_indices_and_blocks,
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
    page_stride: int = 0,
) -> jax.Array:
    return write_index_keys(
        index_k,
        records,
        keys.astype(jnp.bfloat16),
        page_stride=page_stride or None,
    )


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
    topk: int,
    block_size: int,
    publish: bool,
    page_stride: int = 0,
) -> tuple[jax.Array, jax.Array]:
    page_size = index_k.shape[-1]
    tokens, count = candidates.shape
    width = index_pages.shape[1] * page_size
    k = min(topk, width)
    if tokens == 0:
        return jnp.empty((0, k), jnp.int32), candidates
    live = (requests >= 0) & (requests < index_pages.shape[0])
    lengths = jnp.where(live, jnp.clip(lengths, 0, width), 0)
    batch_max = lengths.max().reshape(1)
    # A source only needs to publish when its buffer covers part of the context.
    publish_blocks = publish and count * block_size < width

    def every_visible_id():
        published = candidates
        if publish_blocks:
            published = _visible_ids(-(-lengths // block_size), count)
        return _visible_ids(lengths, k), published

    def scored():
        q8, q_scales, _ = quantize_index_rows(q)
        masked_pages = _mask_pages_past_rows(index_pages, requests, lengths, page_size)
        # Compact inside selection so block top-k / block_topk_maxima skip the
        # redundant _compact sort while streaming/serial paths still compact.
        selected, published = select_indices_and_blocks(
            q8,
            index_k,
            masked_pages,
            weights.astype(jnp.float32) * q_scales,
            lengths,
            candidates,
            requests,
            batch_max,
            topk,
            block_size,
            publish,
            True,
            width,
            page_stride=page_stride or None,
            compact=True,
        )
        return selected[:, :k], published

    # A source whose buffer cannot hold every block of a top-k-long context
    # must rank its blocks even when the selection itself is short.
    if publish_blocks and count * block_size < topk:
        return scored()
    if _sc_outside_cond(tokens=tokens, width=width):
        return _select_sc_outside_cond(
            q,
            weights,
            index_k,
            index_pages,
            requests,
            lengths,
            candidates,
            batch_max,
            topk=topk,
            block_size=block_size,
            publish=publish,
            page_stride=page_stride,
            every_visible_id=every_visible_id,
        )
    # Batch-wide short-context rule of the epic (`_all_indices_fit` statically,
    # `batch_max <= topk` at run time): every visible id, no scoring.
    return jax.lax.cond(batch_max[0] <= topk, every_visible_id, scored)


def _sc_outside_cond(*, tokens: int, width: int, consume: bool = False) -> bool:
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
    *,
    topk: int,
    block_size: int,
    publish: bool,
    page_stride: int,
    every_visible_id,
) -> tuple[jax.Array, jax.Array]:
    """``_select``'s result with no conditional: the scored path's SparseCore
    top-k runs outside any lax.cond, so XLA may overlap its waits with
    independent TensorCore work."""
    rows = index_pages.shape[0]
    page_size = index_k.shape[-1]
    width = index_pages.shape[1] * page_size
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
        index_pages, score_requests, score_lengths, page_size
    )
    k = min(topk, width)
    selected, published = select_indices_and_blocks(
        q8,
        index_k,
        masked_pages,
        weights.astype(jnp.float32) * q_scales,
        score_lengths,
        candidates,
        score_requests,
        score_batch_max,
        topk,
        block_size,
        publish,
        True,
        width,
        query_start_loc=_query_start_loc(score_requests, rows),
        page_stride=page_stride or None,
        compact=True,
    )
    selected = selected[:, :k]
    visible = every_visible_id()
    # Invalid rows select and publish nothing (their lengths are 0 on every path).
    selected = jnp.where(live[:, None], jnp.where(short, visible[0], selected), -1)
    if publish and candidates.shape[1] * block_size < width:
        published = jnp.where(
            live[:, None], jnp.where(short, visible[1], published), -1
        )
    return selected, published


def _prepare_candidates(
    index_k: jax.Array,
    index_pages: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    block_size: int,
    page_stride: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    page_size = index_k.shape[-1]
    width = index_pages.shape[1] * page_size
    return prepare_candidate_keys(
        index_k,
        index_pages,
        candidates,
        requests,
        block_size,
        width,
        page_stride=page_stride or None,
    )


def _prepared_ids(q, weights, lengths, prepared, width, topk, block_size):
    """The SparseCore top-k's raw (unordered, -1 padded) consumer IDs."""
    q8, q_scales, _ = quantize_index_rows(q)
    return select_from_prepared_candidates(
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
    """``_select_prepared`` with ``fence`` (independent TensorCore work's output)
    and the raw top-k IDs through one optimization barrier before the sort, so
    XLA schedules that work inside the top-k's wait. Both pass through unchanged."""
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
    """``_select_prepared`` with TensorCore top-k fused into the scorer: the IDs
    come back valid-ascending then -1, so no ``_compact`` sort."""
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
    if k != topk or k % TOKENS_PER_ROW or k & (k - 1):
        return f"k={k}"
    return None


_FUSED_TOPK_LOGGED: set = set()


def _log_fused_topk(rows: int, why) -> None:
    if torch.compiler.is_dynamo_compiling():
        return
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
    q, weights, index_k, index_pages, requests, lengths, candidates, topk, *_
):
    width = index_pages.shape[1] * index_k.shape[-1]
    return (
        q.new_empty((q.shape[0], min(topk, width)), dtype=torch.int32),
        torch.empty_like(candidates),
    )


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
    *,
    page_stride: int = 0,
) -> torch.Tensor:
    """Quantize normed, RoPE'd BF16 ``keys`` [N, 128] and write them at ``records``.

    ``records`` [N] i32 is ``full_loc // r`` per compressed key; -1 skips, and
    valid records must be unique. ``page_stride`` gives the word-row stride
    between 128-record pages for tile-aligned ``int32`` caches (0 for tight
    ``uint8`` pages). Returns the new ``index_k``; the caller does
    ``index_k.copy_(...)``.
    """
    return _op("write_index_k")(index_k, _i32(records), keys, int(page_stride))


def select(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    index_pages: torch.Tensor,
    requests: torch.Tensor,
    lengths: torch.Tensor,
    candidates: torch.Tensor,
    *,
    topk: int = INDEX_TOPK,
    block_size: int = CANDIDATE_BLOCK_SIZE,
    publish: bool = False,
    page_stride: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``topk`` logical compressed ids per query from the packed FP8 cache.

    ``q`` [T, 32, 128] BF16, RoPE'd, not quantized (the op quantizes it).
    ``weights`` [T, 32] FP32 from `head_weights`, without any Q scale.
    ``index_pages`` [B, C'] i32 indexer page table; the score width is
    ``C' * 128`` compressed positions. ``requests`` [T] i32 row into
    ``index_pages``, -1 on padding rows, each request's rows contiguous.
    ``lengths`` [T] i32 visible compressed keys, ``(pos + 1) // r``.
    ``candidates`` [T, K] i32 candidate block ids (``K`` may be 0 off the
    candidate scheme); ``publish`` for the candidate-source layer.

    Returns ``selected`` [T, min(topk, C' * 128)] i32 ids in ``[0, length)``,
    ascending, -1 padded; and ``blocks`` [T, K] i32, the published block ids
    (ascending, -1 padded) when published, else ``candidates`` unchanged.
    When every live length is at most ``topk`` the selection is every visible
    id and ``blocks`` every visible block, with no scoring.
    """
    return _op("select")(
        q,
        weights,
        index_k,
        _i32(index_pages),
        _i32(requests),
        _i32(lengths).reshape(-1),
        _i32(candidates),
        topk,
        block_size,
        publish,
        int(page_stride),
    )


def prepare_candidates(
    index_k: torch.Tensor,
    index_pages: torch.Tensor,
    candidates: torch.Tensor,
    requests: torch.Tensor,
    *,
    block_size: int = CANDIDATE_BLOCK_SIZE,
    page_stride: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Gather the packed FP8 K of every query's candidate blocks, once per batch.

    Each row of ``candidates`` contains ascending block IDs with -1 suffix padding.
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
        block_size,
        int(page_stride),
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
    through one barrier (``_select_prepared_fenced``): ``(selected, fence)``."""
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
