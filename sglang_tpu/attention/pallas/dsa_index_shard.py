# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer on an index-key cache sharded by page across a group of ranks.

Page id ``g`` of the index-key cache lives only on the rank with role
``g % shards``, at local page ``g // shards``, as the MLA latent does
(mla_sparse/kv_shard.py). For a decode-sized batch each rank scores the queries
against its own pages only, keeps its best ``M`` candidates per row with their
scores, and the group merges by a score threshold: every rank sees all ranks'
candidate scores, finds each row's k-th largest, and keeps its own candidates
above it (ties filled in (rank, slot) order, so the group keeps exactly k).

A rank's rows are positions in its own pages: its pages of a sequence, in
sequence order, make one dense position range (``local positions``). The
attention reads them through ``rows_page_indices``, a page table of that range
whose entries are this rank's page ids, so the sharded attention keeps them as
its own and finds them at ``g // shards``.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.dsa_index_topk import (
    _NUM_KV_PAGES_PER_BLOCK,
    _NUM_QUERIES_PER_BLOCK,
    _store_keys,
)
from sglang_tpu.attention.pallas.dsa_key_store import store_keys_pallas
from sglang_tpu.attention.pallas.mla_sparse import kv_cache_utils
from sglang_tpu.attention.pallas.mla_sparse.kv_shard import compact_left
from sglang_tpu.attention.pallas.util import quantize_fp8_ue8m0
from sglang_tpu.dsv4.streamindex_topk import KVLayout, streamindex_topk

# f32 -inf as int32 bits (sparsecore_topk.BITS_NEG_INF).
BITS_NEG_INF = -8388608
_INT32_MIN = -(2**31)
# Rows per block of the merge kernel.
_MERGE_ROWS = 8


def shard_index_tables(
    page_indices: jax.Array,  # i32[S * pages_per_seq]; allocator page ids
    kv_lens: jax.Array,  # i32[S]; counts this step's tokens
    cu_q_lens: jax.Array,  # i32[S + 1]
    distribution: jax.Array,  # i32[3]
    role: jax.Array,  # i32[1]
    *,
    shards: int,
    page_size: int,
    num_tokens: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """This rank's view of the batch's index pages.

    Returns ``(local_page_indices i32[S * pps], local_seq_lens i32[S],
    row_lengths i32[T], rows_page_indices i32[S * pps])``: each sequence's own
    pages compacted in order (as local pages; 0 past the end), its own token
    count, each query row's visible count in local positions (0 for padding),
    and the compacted table as this rank's page ids for the attention.
    """
    num_seqs = kv_lens.shape[0]
    pps = page_indices.shape[0] // num_seqs
    shift = shards.bit_length() - 1
    pages = page_indices.reshape(num_seqs, pps)
    col = jnp.arange(pps, dtype=jnp.int32)[None, :]
    real = (jnp.arange(num_seqs) < distribution[2])[:, None]
    num_pages = (kv_lens + page_size - 1) // page_size
    live = real & (col < num_pages[:, None])
    own = live & ((pages & (shards - 1)) == role[0])
    local = pages >> shift
    packed = compact_left(local[..., None], own)[..., 0]  # -1 past the own pages
    local_page_indices = jnp.maximum(packed, 0)
    rows_page_indices = jnp.where(packed >= 0, packed, 0) * shards + role[0]
    last_tokens = kv_lens - (num_pages - 1) * page_size
    tokens = jnp.where(col == num_pages[:, None] - 1, last_tokens[:, None], page_size)
    local_seq_lens = jnp.sum(jnp.where(own, tokens, 0), axis=1).astype(jnp.int32)
    own_before = jnp.cumsum(own, axis=1, dtype=jnp.int32) - own  # own pages before

    active_cu = jnp.minimum(cu_q_lens, cu_q_lens[distribution[2]])
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq = jnp.searchsorted(active_cu[1:], tok, side="right").astype(jnp.int32)
    seq = jnp.minimum(seq, num_seqs - 1)
    q_len = active_cu[seq + 1] - active_cu[seq]
    pos = kv_lens[seq] - q_len + (tok - active_cu[seq])  # global position of the row
    page = jnp.clip(pos // page_size, 0, pps - 1)
    flat = seq * pps + page
    in_own = own.reshape(-1)[flat]
    visible = own_before.reshape(-1)[flat] * page_size + jnp.where(
        in_own, pos % page_size + 1, 0
    )
    valid = (tok < active_cu[-1]) & (pos >= 0)
    row_lengths = jnp.where(valid, visible, 0).astype(jnp.int32)
    return (
        local_page_indices.reshape(-1).astype(jnp.int32),
        local_seq_lens,
        row_lengths,
        rows_page_indices.reshape(-1).astype(jnp.int32),
    )


def shard_store_pages(
    page_indices: jax.Array, role: jax.Array, *, shards: int, sink_page: int
) -> jax.Array:
    """Local page of each page id on this rank; ``sink_page`` for other ranks'."""
    shift = shards.bit_length() - 1
    return jnp.where(
        (page_indices & (shards - 1)) == role[0], page_indices >> shift, sink_page
    ).astype(jnp.int32)


def store_index_keys_shard(
    cache_k: jax.Array,  # u8[local_pages + 1, page_size // 4, 4, record_bytes]
    key: jax.Array,  # [T, index_head_dim]
    kv_lens: jax.Array,
    page_indices: jax.Array,  # allocator page ids
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    role: jax.Array,
    *,
    shards: int,
    key_store: str = "xla",
) -> jax.Array:
    """Store this step's index keys that land on this rank's pages."""
    if key_store == "xla":
        pages = shard_store_pages(
            page_indices, role, shards=shards, sink_page=kv_cache_utils.OOB_PAGE
        )
        k_fp8, _, k_scale_byte = quantize_fp8_ue8m0(key)
        return _store_keys(
            cache_k, k_fp8, k_scale_byte, kv_lens, pages, cu_q_lens, distribution
        )
    # The Pallas writer DMAs every token's row: other ranks' go to the trash page.
    pages = shard_store_pages(
        page_indices, role, shards=shards, sink_page=cache_k.shape[0] - 1
    )
    return store_keys_pallas(cache_k, key, kv_lens, pages, cu_q_lens, distribution)


def dsa_indexer_step_shard(
    query: jax.Array,  # float[T, index_n_heads, index_head_dim]
    key: jax.Array,  # float[T, index_head_dim]
    head_weights: jax.Array,  # float[T, index_n_heads]
    cache_k: jax.Array,  # this rank's index pages (+ trash page)
    kv_lens: jax.Array,
    page_indices: jax.Array,  # allocator page ids
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    local_page_indices: jax.Array,  # shard_index_tables
    local_seq_lens: jax.Array,
    row_lengths: jax.Array,
    role: jax.Array,
    *,
    weight_scale: float,
    topk: int,
    shards: int,
    decode_query_size: int = 1,
    segments: str = "all",
    key_store: str = "xla",
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Store the step's own keys, then pick this rank's top ``topk`` per row.

    Returns ``(local positions i32[T, topk] (-1 tail), their scores as f32 bits
    i32[T, topk] (-inf at -1), cache_k)``.
    """
    q_fp8, q_scale, _ = quantize_fp8_ue8m0(query)
    cache_k = store_index_keys_shard(
        cache_k, key, kv_lens, page_indices, cu_q_lens, distribution, role,
        shards=shards, key_store=key_store,
    )  # fmt: skip
    weights = head_weights.astype(jnp.float32) * q_scale[..., 0] * weight_scale
    idx, scores = streamindex_topk(
        q_fp8,
        weights,
        cache_k,
        local_seq_lens,
        local_page_indices,
        cu_q_lens,
        distribution,
        k=topk,
        compression_ratio=1,
        num_kv_pages_per_block=_NUM_KV_PAGES_PER_BLOCK,
        num_queries_per_block=_NUM_QUERIES_PER_BLOCK,
        decode_query_size=decode_query_size,
        segments=segments,
        enable_early_exit=False,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        return_scores=True,
        row_lengths=row_lengths,
    )
    scores = jnp.where(idx >= 0, scores.astype(jnp.int32), BITS_NEG_INF)
    return idx, scores, cache_k


def _monotone(bits: jax.Array) -> jax.Array:
    """f32 bits -> int32 whose signed order is the float order."""
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


def _prefix_count(x: jax.Array) -> jax.Array:
    """Exclusive prefix sum along the last axis (i32[R, M]) by lane rolls."""
    width = x.shape[-1]
    lane = lax.broadcasted_iota(jnp.int32, x.shape, x.ndim - 1)
    total = x
    shift = 1
    while shift < width:
        total = total + jnp.where(
            lane >= shift, pltpu.roll(total, shift, x.ndim - 1), 0
        )
        shift *= 2
    return total - x


def _merge_kernel(role_ref, keys_ref, idx_ref, out_ref, *, topk: int):
    role = role_ref[0]
    keys = _monotone(keys_ref[...])  # [S, R, M]
    rows = keys.shape[1]

    def count(mask):  # [S, R, M] -> [R, 1]
        return jnp.sum(jnp.sum(mask.astype(jnp.int32), axis=0), axis=-1, keepdims=True)

    def bit_step(i, t):
        cand = t + jnp.left_shift(jnp.int32(1), 31 - i)  # wraps from INT32_MIN
        return jnp.where(count(keys >= cand[None]) >= topk, cand, t)

    t = lax.fori_loop(0, 32, bit_step, jnp.full((rows, 1), _INT32_MIN, jnp.int32))
    above = count(keys > t[None])
    ties = jnp.sum((keys == t[None]).astype(jnp.int32), axis=-1, keepdims=True)
    rank = lax.broadcasted_iota(jnp.int32, ties.shape, 0)  # [S, R, 1]
    ties_before = jnp.sum(jnp.where(rank < role, ties, 0), axis=0)  # [R, 1]
    idx = idx_ref[...]
    own = _monotone(keys_ref[role])  # [R, M]
    valid = idx >= 0
    own_tie = (valid & (own == t)).astype(jnp.int32)
    quota = topk - above - ties_before
    mine = valid & ((own > t) | ((own_tie == 1) & (_prefix_count(own_tie) < quota)))
    out_ref[...] = jnp.where(mine, idx, -1)


@functools.partial(jax.jit, static_argnames=("topk",))
def merge_shard_topk(
    all_scores: jax.Array,  # i32[S, T, M]: every rank's candidate scores (f32 bits)
    own_idx: jax.Array,  # i32[T, M]: this rank's candidates, -1 padded
    role: jax.Array,  # i32[1]
    *,
    topk: int,
) -> jax.Array:  # i32[T, M]
    """This rank's candidates in the group's top ``topk`` of each row, else -1.

    ``all_scores[role]`` must be this rank's scores, -inf at padding.
    """
    shards, num_tokens, width = all_scores.shape
    if shards * width < topk:
        raise ValueError(f"{shards} ranks x {width} candidates < top-k {topk}")
    rows = -(-num_tokens // _MERGE_ROWS) * _MERGE_ROWS
    if rows != num_tokens:
        pad = rows - num_tokens
        all_scores = jnp.pad(
            all_scores, ((0, 0), (0, pad), (0, 0)), constant_values=BITS_NEG_INF
        )
        own_idx = jnp.pad(own_idx, ((0, pad), (0, 0)), constant_values=-1)
    out = pl.pallas_call(
        functools.partial(_merge_kernel, topk=topk),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows // _MERGE_ROWS,),
            in_specs=[
                pl.BlockSpec((shards, _MERGE_ROWS, width), lambda i, r: (0, i, 0)),
                pl.BlockSpec((_MERGE_ROWS, width), lambda i, r: (i, 0)),
            ],
            out_specs=pl.BlockSpec((_MERGE_ROWS, width), lambda i, r: (i, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((rows, width), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name=f"dsa_index_shard_merge_s{shards}_m{width}_k{topk}",
    )(role.astype(jnp.int32), all_scores, own_idx)
    return out[:num_tokens]
