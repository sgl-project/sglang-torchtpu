# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer's work on the device, as one JAX function.

For each layer that has an indexer, a forward pass does three things:

1. Quantize this step's queries and keys to FP8.
2. Store the new keys in the layer's index-key cache.
3. Score every cached key against each query and keep the top-k positions.

All three run inside one custom op, so an indexer layer costs one kernel
launch per forward pass.

The index-key cache is paged like the KV cache and uses the same page table.
Each token has one record in it: the key's FP8 bytes, then one byte holding
the key's scale, then zero padding.

Step 2 is an XLA scatter of whole cache rows (see ``scatter_whole_rows``),
or for decode-sized batches the Pallas writer in ``dsa_key_store``.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from sglang_tpu.attention.pallas.dsa_key_store import store_keys_pallas
from sglang_tpu.attention.pallas.mla_sparse import kv_cache_utils
from sglang_tpu.attention.pallas.util import align_to, quantize_fp8_ue8m0
from sglang_tpu.dsv4.streamindex_topk import (
    KVLayout,
    streamindex_topk,
)
from sglang_tpu.dsv4.streamindex_topk.streamindex_topk import (
    get_kv_cache_shape,
)
from sglang_tpu.envs import envs as tpu_envs

# Block sizes for the top-k kernel's (decode batch, decode tail, mixed)
# passes. A decode query scores a 128-token page in a few cycles, so at 2
# pages per block the per-block overhead dominates: 16 pages cut a bs1 8K
# indexer decode step from 73 to 63 us on TPU7x. The mixed pass keeps the
# kernel authors' value; it is not tuned for GLM or Kimi.
_NUM_KV_PAGES_PER_BLOCK = (16, 16, 2)
_NUM_QUERIES_PER_BLOCK = (1, 128, 128)


def index_key_cache_shape(
    num_pages: int, page_size: int, index_head_dim: int
) -> tuple[int, ...]:
    """Shape of one layer's index-key cache, as the top-k kernel reads it.

    ``uint8[num_pages, page_size // 4, 4, record_bytes]``.

    ``record_bytes`` is the size of one token's record. The kernel computes it
    as: the key, padded to whole 128-byte lanes, plus one scale byte per lane,
    rounded up to whole lanes again. For a 128-wide key that is 128 + 1 = 129
    bytes, rounded up to 256.

    ``KVLayout.HEAD_ALONG_SUBLANE`` is not a size. It names how the kernel
    arranges the records inside a page.
    """
    return get_kv_cache_shape(
        num_pages, page_size, index_head_dim, KVLayout.HEAD_ALONG_SUBLANE
    )


def _store_keys(
    cache_k: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]
    key: jax.Array,  # fp8[max_num_tokens, index_head_dim]
    key_scale_byte: jax.Array,  # u8[max_num_tokens, 1]
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
) -> jax.Array:
    """Write this step's keys into the index-key cache and return the cache."""
    num_tokens = key.shape[0]
    page_size = cache_k.shape[1] * cache_k.shape[2]
    records = key_records(cache_k, key, key_scale_byte)

    # A batch is padded to a fixed number of rows. A padded row still carries
    # one query token, but it is not a real request, so its key must not be
    # stored. distribution[2] is the number of real requests; clipping
    # cu_q_lens there makes every token after them count as "not in the batch".
    active_cu_q_lens = jnp.minimum(cu_q_lens, cu_q_lens[distribution[2]])
    # Find each token's page and slot the same way the KV writer does, so a
    # token's key and its KV entry always sit at the same position.
    page, slot = kv_cache_utils.get_page_and_slot(
        num_tokens, kv_lens, page_indices, active_cu_q_lens, page_size
    )
    if tpu_envs.SGLANG_TPU_DSA_INDEX_KEY_GROUP_STORE.get():
        return kv_cache_utils.scatter_slot_groups(
            cache_k,
            records,
            page=page,
            slot=slot,
            seq_lens=kv_lens,
            query_start_loc=active_cu_q_lens,
            name="scatter_index_key_groups",
            words=True,
        )
    return scatter_whole_rows(cache_k, records, page, slot)


def key_records(
    cache_k: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]
    key: jax.Array,  # fp8[max_num_tokens, index_head_dim]
    key_scale_byte: jax.Array,  # u8[max_num_tokens, 1]
) -> jax.Array:  # u8[max_num_tokens, record_bytes]
    """One cache record per token: the key bytes, padded to whole lanes, then
    the scale byte, then zeros up to the record size."""
    index_head_dim = key.shape[1]
    num_pages, rows_per_page, tokens_per_row, record_bytes = cache_k.shape
    page_size = rows_per_page * tokens_per_row
    # The pool allocates this buffer without importing the kernel, so check
    # here that its shape is the one the kernel reads.
    expected_shape = index_key_cache_shape(num_pages, page_size, index_head_dim)
    if cache_k.shape != expected_shape:
        raise ValueError(
            f"index-key cache has shape {cache_k.shape}, but the top-k kernel "
            f"reads {expected_shape}."
        )
    key_bytes = jax.lax.bitcast_convert_type(key, jnp.uint8)
    key_lanes = align_to(index_head_dim, kv_cache_utils.TILE_LANE_BYTES)
    key_bytes = jnp.pad(key_bytes, ((0, 0), (0, key_lanes - index_head_dim)))
    records = jnp.concatenate([key_bytes, key_scale_byte], axis=-1)
    return jnp.pad(records, ((0, 0), (0, record_bytes - records.shape[-1])))


def scatter_whole_rows(
    cache_k: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]
    records: jax.Array,  # u8[num_tokens, record_bytes]
    page: jax.Array,  # i32[num_tokens]; out of range for tokens not stored
    slot: jax.Array,  # i32[num_tokens]
) -> jax.Array:
    """Write each token's record at (page, slot), one whole cache row at a time.

    The tokens of a cache row share 32-bit words, so XLA lowers a per-token
    scatter by converting the whole cache to one row per token and back: two
    full-pool copies per call. Writing whole rows keeps the native layout.

    A token's row is rebuilt from the cache plus every token of this batch that
    lands in it. Those are its neighbours on the token axis, because a
    request's tokens are contiguous there and occupy consecutive slots. Only
    the first of them writes the row, so the scatter indices are unique.
    """
    num_tokens = records.shape[0]
    num_pages, _, tokens_per_row, _ = cache_k.shape
    row, col = slot // tokens_per_row, slot % tokens_per_row
    rows = cache_k[jnp.minimum(page, num_pages - 1), row]
    tok = jnp.arange(num_tokens, dtype=jnp.int32)

    def shifted(x, d):
        """x[t + d] for every t, edge-clamped; d is a static offset."""
        d = max(-num_tokens, min(d, num_tokens))
        if d > 0:
            return jnp.concatenate([x[d:], jnp.repeat(x[-1:], d, axis=0)])
        if d < 0:
            return jnp.concatenate([jnp.repeat(x[:1], -d, axis=0), x[: num_tokens + d]])
        return x

    # Slot j of token t's row holds token t - col[t] + j when that token is in
    # this batch and lands there. The offset d = j - col[t] takes only
    # tokens_per_row values per j, so read the neighbours through static
    # shifts instead of a gather per slot (XLA gathers of 1K rows are slow).
    new_rows = []
    for j in range(tokens_per_row):
        slot_j = rows[:, j]
        for d in range(j - tokens_per_row + 1, j + 1):
            lands_here = (
                (col == j - d)
                & (tok + d >= 0)
                & (tok + d < num_tokens)
                & (shifted(page, d) == page)
                & (shifted(row, d) == row)
                & (shifted(col, d) == j)
            )
            slot_j = jnp.where(lands_here[:, None], shifted(records, d), slot_j)
        new_rows.append(slot_j)
    rows = jnp.stack(new_rows, axis=1)
    first = (tok == 0) | (shifted(page, -1) != page) | (shifted(row, -1) != row)
    # Tokens that are not stored, and all but the first token of a row, get an
    # out-of-range page; mode="drop" skips them.
    page = jnp.where(first, page, kv_cache_utils.OOB_PAGE)
    return cache_k.at[page, row].set(rows, mode="drop", unique_indices=True)


def store_index_keys(
    cache_k: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]
    key: jax.Array,  # float[max_num_tokens, index_head_dim]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    *,
    key_store: str = "xla",
) -> jax.Array:
    """Quantize this step's index keys to FP8 and store them; return the cache.

    ``key_store`` picks the writer as in ``dsa_indexer_step``. This is the
    indexer step's store: any other writer of this cache must call it.
    """
    if key_store == "xla":
        k_fp8, _, k_scale_byte = quantize_fp8_ue8m0(key)
        return _store_keys(
            cache_k, k_fp8, k_scale_byte, kv_lens, page_indices, cu_q_lens, distribution
        )
    return store_keys_pallas(
        cache_k, key, kv_lens, page_indices, cu_q_lens, distribution
    )


def dsa_indexer_step(
    query: jax.Array,  # float[max_num_tokens, index_n_heads, index_head_dim]
    key: jax.Array,  # float[max_num_tokens, index_head_dim]
    head_weights: jax.Array,  # float[max_num_tokens, index_n_heads]
    cache_k: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    row_start: jax.Array | None = None,  # i32[1]; first scored row (token split)
    *,
    weight_scale: float,
    topk: int,
    decode_query_size: int = 1,
    segments: str = "all",
    key_store: str = "xla",
    row_count: int = 0,
    tail_work: Callable | None = None,
    tail_args: tuple = (),
) -> tuple[jax.Array, jax.Array]:
    """Store this step's index keys, then pick the top-k keys for each query.

    An FP8 ``query`` is taken as quantized (dsa_index_query), its scale already
    multiplied into ``head_weights``.

    A key's score for a query token is
    ``sum over heads of relu(query_head . key) * head_weight``. Only keys at or
    before the query's own position are scored.

    ``weight_scale`` is a constant factor on the head weights: the indexer's
    softmax scale times ``index_n_heads ** -0.5``.

    ``decode_query_size`` is the number of query rows of each decode-range
    sequence (fixed-width speculative verify); 1 for ordinary decode.

    ``segments`` is the forward's ``PallasForwardMetadata.segments``: the
    kernel passes ``distribution`` can populate. The others are not built.

    ``key_store`` picks the index-key writer: ``"xla"`` (the whole-row
    scatter, any batch) or ``"pallas"`` (one Pallas kernel, decode-sized
    batches; same bytes).

    ``row_count`` > 0 (with ``row_start``) is the DSA indexer token split
    (attention_pallas_mla_sparse.py): the keys of every token are still
    stored, but only query rows ``[row_start, row_start + row_count)`` are
    scored and selected, and ``topk_indices`` is ``i32[row_count, topk]``.
    Each row equals the same row of an unsplit call (rows past the batch are
    ``-1``); the caller assembles the slices of the TP ranks.

    ``tail_work(*tail_args)``: TensorCore work the selection does not read,
    run under the last SparseCore top-k (streamindex_topk's ``tail_work``); its
    result is a third output.

    Returns ``(topk_indices, cache_k)``:

    * ``topk_indices``: ``i32[max_num_tokens, topk]``. Each row lists the
      chosen positions, counted from the start of the token's own sequence.
      The chosen positions come first, in no particular order, and the rest of
      the row is ``-1``. A token with at most ``topk`` keys gets all of them.
    * ``cache_k``: the cache with this step's keys stored.
    """
    if query.dtype == jnp.float8_e4m3fn:
        # Quantized by the indexer query prep; head_weights carry its scale.
        q_fp8, q_scale = query, None
    else:
        q_fp8, q_scale, _ = quantize_fp8_ue8m0(query)
    cache_k = store_index_keys(
        cache_k,
        key,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        key_store=key_store,
    )

    # The kernel reads each key's scale from the cache. It has no input for the
    # query's scale, so multiply that into the head weight instead.
    weights = head_weights.astype(jnp.float32)
    if q_scale is not None:
        weights = weights * q_scale[..., 0]
    weights = weights * weight_scale

    # Keep enable_early_exit off. It is a shortcut for batches where every
    # sequence is shorter than top-k. With it on, the server returned wrong
    # logits for the sampled token (seen with GLM-5.2 at TP8). The cause is
    # not known yet.
    # TODO(sglang-torchtpu#1072): find the cause, then turn it on.
    topk_indices = streamindex_topk(
        q_fp8,
        weights,
        cache_k,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        k=topk,
        compression_ratio=1,
        num_kv_pages_per_block=_kv_pages_per_block(),
        num_queries_per_block=_queries_per_block(),
        decode_query_size=decode_query_size,
        segments=segments,
        enable_early_exit=False,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        flat_scores=tpu_envs.SGLANG_TPU_SCTOPK_FLAT_SCORES.get(),
        mxu_key_scales=tpu_envs.SGLANG_TPU_DSA_INDEX_MXU_KEY_SCALES.get(),
        tc_block_maxima=tpu_envs.SGLANG_TPU_DSA_INDEX_TC_BLOCK_MAXIMA.get(),
        **(
            dict(row_start=row_start.reshape(()), row_count=row_count)
            if row_count
            else _chunk_kwargs(query.shape[0], segments)
        ),
        **(dict(tail_work=tail_work, tail_args=tail_args) if tail_work else {}),
    )
    if tail_work:
        topk_indices, tail_out = topk_indices
        return topk_indices, cache_k, tail_out
    return topk_indices, cache_k


def _kv_pages_per_block() -> tuple[int, int, int]:
    """SGLANG_TPU_DSA_INDEX_MIXED_KV_PAGES: KV pages per block of the mixed pass."""
    mixed = tpu_envs.SGLANG_TPU_DSA_INDEX_MIXED_KV_PAGES.get()
    if mixed <= 0:
        return _NUM_KV_PAGES_PER_BLOCK
    return (*_NUM_KV_PAGES_PER_BLOCK[:2], mixed)


def _queries_per_block() -> tuple[int, int, int]:
    """SGLANG_TPU_DSA_INDEX_MIXED_QUERIES: queries per block of the mixed pass."""
    mixed = tpu_envs.SGLANG_TPU_DSA_INDEX_MIXED_QUERIES.get()
    if mixed <= 0:
        return _NUM_QUERIES_PER_BLOCK
    return (*_NUM_QUERIES_PER_BLOCK[:2], mixed)


def _chunk_kwargs(num_tokens: int, segments: str) -> dict:
    """SGLANG_TPU_DSA_INDEX_TOPK_CHUNK_TOKENS: score a long-row extend batch in
    chunks, so one chunk's SparseCore top-k runs under the next chunk's scoring."""
    chunk = tpu_envs.SGLANG_TPU_DSA_INDEX_TOPK_CHUNK_TOKENS.get()
    if chunk <= 0 or segments != "mixed" or num_tokens <= chunk or num_tokens % chunk:
        return {}
    return dict(long_rows_chunk_tokens=chunk)


def dsa_indexer_step_strided(
    query: jax.Array,
    key: jax.Array,
    head_weights: jax.Array,
    cache_k: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    role: jax.Array,
    *,
    weight_scale: float,
    shards: int,
    shard_k: int,
    decode_query_size: int = 1,
    segments: str = "decode",
    key_store: str = "pallas",
    return_scores: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Decode-only page-strided indexer over an unsharded index-key cache.

    Each rank in a subgroup of size ``shards`` scores only pages ``col % shards == role``
    (1/shards of the context), picks its top ``shard_k`` positions, and maps them back
    to global positions. When ``return_scores=True``, packs global indices and bitcast
    f32 scores into ``[2 * rows_pad, shard_k]`` int32 for a single oneshot_all_gather
    followed by exact global top-k merge.
    """
    if query.dtype == jnp.float8_e4m3fn:
        q_fp8, q_scale = query, None
    else:
        q_fp8, q_scale, _ = quantize_fp8_ue8m0(query)
    if key_store == "xla":
        k_fp8, _, k_scale_byte = quantize_fp8_ue8m0(key)
        cache_k = _store_keys(
            cache_k, k_fp8, k_scale_byte, kv_lens, page_indices, cu_q_lens, distribution
        )
    else:
        cache_k = store_keys_pallas(
            cache_k, key, kv_lens, page_indices, cu_q_lens, distribution
        )

    weights = head_weights.astype(jnp.float32)
    if q_scale is not None:
        weights = weights * q_scale[..., 0]
    weights = weights * weight_scale

    num_tokens = q_fp8.shape[0]
    num_seqs = kv_lens.shape[0]
    page_size = cache_k.shape[1] * cache_k.shape[2]
    pps = page_indices.shape[0] // num_seqs
    loc = role[0].astype(jnp.int32)

    pps_pad = ((pps + shards - 1) // shards) * shards
    pages = page_indices.reshape(num_seqs, pps)
    if pps_pad != pps:
        pages = jnp.pad(pages, ((0, 0), (0, pps_pad - pps)), constant_values=0)
    my_pages = pages.reshape(num_seqs, pps_pad // shards, shards)[:, :, loc].reshape(-1)

    num_pgs = (kv_lens + page_size - 1) // page_size
    last_pg = num_pgs - 1
    tail = kv_lens - last_pg * page_size
    full_before_last = jnp.maximum(0, (last_pg - loc + shards - 1) // shards)
    my_kvl = jnp.where(
        kv_lens > 0,
        full_before_last * page_size
        + jnp.where(jnp.mod(last_pg, shards) == loc, tail, 0),
        0,
    ).astype(jnp.int32)

    active_cu = jnp.minimum(cu_q_lens, cu_q_lens[distribution[2]])
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq = jnp.minimum(
        jnp.searchsorted(active_cu[1:], tok, side="right").astype(jnp.int32),
        num_seqs - 1,
    )
    q_len = active_cu[seq + 1] - active_cu[seq]
    pos = kv_lens[seq] - q_len + (tok - active_cu[seq])
    q_pg = jnp.maximum(pos // page_size, 0)
    q_full = jnp.maximum(0, (q_pg - loc + shards - 1) // shards)
    q_in = jnp.mod(q_pg, shards) == loc
    row_lens = jnp.where(
        (tok < active_cu[-1]) & (pos >= 0),
        q_full * page_size + jnp.where(q_in, jnp.mod(pos, page_size) + 1, 0),
        0,
    ).astype(jnp.int32)

    res = streamindex_topk(
        q_fp8,
        weights,
        cache_k,
        my_kvl,
        my_pages,
        cu_q_lens,
        distribution,
        k=shard_k,
        compression_ratio=1,
        num_kv_pages_per_block=_kv_pages_per_block(),
        num_queries_per_block=_queries_per_block(),
        decode_query_size=decode_query_size,
        segments=segments,
        enable_early_exit=False,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        flat_scores=tpu_envs.SGLANG_TPU_SCTOPK_FLAT_SCORES.get(),
        mxu_key_scales=tpu_envs.SGLANG_TPU_DSA_INDEX_MXU_KEY_SCALES.get(),
        tc_block_maxima=tpu_envs.SGLANG_TPU_DSA_INDEX_TC_BLOCK_MAXIMA.get(),
        row_lengths=row_lens,
        return_scores=return_scores,
    )
    if return_scores:
        loc_idx, loc_scores = res
    else:
        loc_idx, loc_scores = res, None

    g_idx = jnp.where(
        loc_idx >= 0,
        ((loc_idx // page_size) * shards + loc) * page_size
        + jnp.mod(loc_idx, page_size),
        jnp.int32(-1),
    )
    if not return_scores:
        return g_idx, cache_k

    rows_pad = ((num_tokens + 7) // 8) * 8
    neg_inf = jnp.float32(-1e30)
    g_scores = jnp.where(loc_idx >= 0, loc_scores.astype(jnp.float32), neg_inf)
    g_scores_i32 = jax.lax.bitcast_convert_type(g_scores, jnp.int32)
    if rows_pad != num_tokens:
        g_idx = jnp.pad(
            g_idx, ((0, rows_pad - num_tokens), (0, 0)), constant_values=jnp.int32(-1)
        )
        neg_i32 = jax.lax.bitcast_convert_type(neg_inf, jnp.int32)
        g_scores_i32 = jnp.pad(
            g_scores_i32, ((0, rows_pad - num_tokens), (0, 0)), constant_values=neg_i32
        )
    packed = jnp.concatenate([g_idx, g_scores_i32], axis=0)
    return packed, cache_k
