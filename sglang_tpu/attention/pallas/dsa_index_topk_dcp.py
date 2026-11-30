# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer over a decode-context-parallel (DCP) sharded index-key cache.

With SGLANG_TPU_DCP_SHARDED_INDEX the index keys are page-striped over the DCP
group like the MLA latents (``attention/pallas/mla_sparse_dcp.py``): global
position ``p`` lives on rank ``(p // page_size) % dcp`` at local position
``(p // (page_size * dcp)) * page_size + p % page_size``, through the stripe
page table every rank shares. Each rank stores only the keys it owns.

The attention op (``sparse_mla_attention_dcp``) takes the top-k as global
positions and localizes them itself, so this module only has to produce the
global top-k an unsharded indexer would:

* decode / verify: each rank scores its shard (``dsa_indexer_step_dcp``); the
  global top-k is the top-k of every rank's candidates (``merge_dcp_topk``), or,
  by score threshold, each rank's own share of it (``merge_dcp_topk_threshold``);
* prefill: each rank stores its keys and reads back the batch's pages
  (``store_index_keys_dcp_and_gather``); the backend assembles the group's
  pages into an unsharded cache and runs the unsharded ``dsa_indexer_step``.

Adapted from the sparse MLA DCP stack of sglang-torchtpu (s/2243).
"""

import jax
import jax.numpy as jnp

from sglang_tpu.attention.pallas.dsa_index_topk import (
    _NUM_KV_PAGES_PER_BLOCK,
    _NUM_QUERIES_PER_BLOCK,
    key_records,
    scatter_whole_rows,
)
from sglang_tpu.attention.pallas.mla_sparse.kv_cache_utils import (
    get_dcp_page_and_slot,
)
from sglang_tpu.attention.pallas.page_gather import gather_pages
from sglang_tpu.attention.pallas.util import quantize_fp8_ue8m0
from sglang_tpu.dsv4.sparsecore_topk import BITS_NEG_INF, sparsecore_topk
from sglang_tpu.dsv4.streamindex_topk import KVLayout, streamindex_topk
from sglang_tpu.dsv4.streamindex_topk.metadata import cp_local_to_global


def store_index_keys_dcp(
    key: jax.Array,  # float[max_num_tokens, index_head_dim]
    cache_k: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]; this rank's shard
    seq_lens: jax.Array,  # i32[max_num_seqs]; global, counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; stripe pages
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    dcp_rank: jax.Array,  # i32[1]
    *,
    dcp_size: int,
    interleave_size: int,
) -> jax.Array:
    """Store the keys of this step this rank owns in its index-key shard, at
    the (page, slot) the MLA latent writer uses for them."""
    k_fp8, _, k_scale_byte = quantize_fp8_ue8m0(key)
    records = key_records(cache_k, k_fp8, k_scale_byte)
    # Padded rows past distribution[2] are not stored (as in _store_keys).
    active_cu_q_lens = jnp.minimum(cu_q_lens, cu_q_lens[distribution[2]])
    page, slot = get_dcp_page_and_slot(
        key.shape[0],
        seq_lens,
        page_indices,
        active_cu_q_lens,
        dcp_rank.reshape(()),
        page_size=cache_k.shape[1] * cache_k.shape[2],
        num_pages=cache_k.shape[0],
        dcp_size=dcp_size,
        interleave_size=interleave_size,
    )
    return scatter_whole_rows(cache_k, records, page, slot)


def store_index_keys_dcp_and_gather(
    key: jax.Array,  # float[max_num_tokens, index_head_dim]
    cache_k: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]; this rank's shard
    seq_lens: jax.Array,  # i32[max_num_seqs]; global, counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; stripe pages
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    dcp_rank: jax.Array,  # i32[1]
    gather_page_ids: jax.Array,  # i32[G]; shard pages to read back
    *,
    dcp_size: int,
    interleave_size: int,
) -> tuple[jax.Array, jax.Array]:
    """``store_index_keys_dcp``, then the updated shard's pages
    ``gather_page_ids``: ``(u8[G, page_size // 4, 4, record_bytes], cache_k)``.

    One op owns the shard's update and its read: a second op reading the
    donated shard made XLA copy the whole shard."""
    cache_k = store_index_keys_dcp(
        key,
        cache_k,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        dcp_rank,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
    )
    return gather_pages(cache_k, gather_page_ids), cache_k


def dsa_indexer_step_dcp(
    query: jax.Array,  # float[max_num_tokens, index_n_heads, index_head_dim]
    key: jax.Array,  # float[max_num_tokens, index_head_dim]
    head_weights: jax.Array,  # float[max_num_tokens, index_n_heads]
    cache_k: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]; this rank's shard
    seq_lens: jax.Array,  # i32[max_num_seqs]; global, counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; stripe pages
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    dcp_rank: jax.Array,  # i32[1]
    *,
    weight_scale: float,
    topk: int,
    dcp_size: int,
    interleave_size: int,
    segments: str = "all",
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``dsa_indexer_step`` over this rank's shard of the index-key cache.

    Each rank stores only the keys it owns and scores only its shard, so its
    top-k is the best ``topk`` of the keys it owns. Every key of the global
    top-k is in the top-k of its owner, so a merge of all ranks' candidates
    recovers the global top-k. A query sees the owned keys at or before its
    own global position: those are a prefix of the shard in local order, which
    ``streamindex_topk`` derives from the global lengths (cp_size > 1).

    Returns ``(indices, scores, cache_k)``: ``i32[max_num_tokens, topk]``
    global positions counted from the start of the token's sequence (-1
    padded), their scores as ``i32`` f32 bits, and the updated shard.
    """
    rank = dcp_rank.reshape(())
    q_fp8, q_scale, _ = quantize_fp8_ue8m0(query)
    cache_k = store_index_keys_dcp(
        key,
        cache_k,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        dcp_rank,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
    )
    # As in dsa_indexer_step: the query's scale rides on the head weights.
    weights = head_weights.astype(jnp.float32) * q_scale[..., 0] * weight_scale
    local_indices, scores = streamindex_topk(
        q_fp8,
        weights,
        cache_k,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        k=topk,
        compression_ratio=1,
        num_kv_pages_per_block=_NUM_KV_PAGES_PER_BLOCK,
        num_queries_per_block=_NUM_QUERIES_PER_BLOCK,
        segments=segments,
        enable_early_exit=False,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        cp_size=dcp_size,
        cp_rank=rank,
        interleave_size=interleave_size,
        return_scores=True,
    )
    # streamindex_topk returns the shard's rank-local positions under cp_size > 1.
    indices = jnp.where(
        local_indices >= 0,
        cp_local_to_global(local_indices, rank, dcp_size, interleave_size),
        -1,
    )
    return indices, scores, cache_k


def merge_dcp_topk(
    cand_indices: jax.Array,  # i32[dcp_size, max_num_tokens, topk]; global, -1 padded
    cand_scores: jax.Array,  # i32[dcp_size, max_num_tokens, topk]; f32 bits
    *,
    topk: int,
) -> jax.Array:  # i32[max_num_tokens, topk]
    """The global top-k of every rank's candidates, as global positions.

    The same rows on every rank (the inputs are the group's, gathered): the
    top-k an unsharded indexer picks, up to the order of ties at the k-th
    score. Invalid (-1) candidates score -inf, and a pick among them stays -1,
    so a rank that owns no keys of a row contributes nothing.
    """
    dcp_size, num_tokens, _ = cand_indices.shape
    indices = jnp.moveaxis(cand_indices, 0, 1).reshape(num_tokens, dcp_size * topk)
    scores = jnp.moveaxis(cand_scores, 0, 1).reshape(num_tokens, dcp_size * topk)
    scores = jnp.where(indices >= 0, scores, jnp.int32(BITS_NEG_INF))
    slots = sparsecore_topk(
        scores,
        topk,
        row_lengths=jnp.full((num_tokens,), dcp_size * topk, dtype=jnp.int32),
        write_empty_rows=True,
    )
    merged = jnp.take_along_axis(indices, jnp.maximum(slots, 0), axis=1)
    return jnp.where(slots >= 0, merged, -1)


def _sortable_u32(score_bits: jax.Array) -> jax.Array:
    """f32 bits (as i32) to u32 keys whose unsigned order is the float order."""
    flipped = jnp.where(score_bits < 0, score_bits ^ jnp.int32(0x7FFFFFFF), score_bits)
    return jax.lax.bitcast_convert_type(flipped, jnp.uint32) ^ jnp.uint32(0x80000000)


def merge_dcp_topk_threshold(
    all_scores: jax.Array,  # i32[dcp_size, max_num_tokens, topk]; f32 bits, every rank
    own_indices: jax.Array,  # i32[max_num_tokens, topk]; this rank's, global, -1 padded
    own_scores: jax.Array,  # i32[max_num_tokens, topk]; this rank's f32 bits
    dcp_rank: jax.Array,  # i32[1]
    *,
    topk: int,
) -> jax.Array:  # i32[max_num_tokens, topk]
    """This rank's share of the global top-k, without gathering any indices.

    The global top-k is every candidate above the k-th largest score ``t``
    plus as many ties at ``t`` as fill k, ties taken in (rank, slot) order.
    ``t`` comes from a 32-step bitwise search over counts, so no rank needs
    another rank's indices. Returns the winners this rank owns as global
    positions, left-packed, -1 after them: over the group they are the
    global top-k, and the attention op keeps exactly a rank's own winners of
    any row, so each rank attends what it would for the whole top-k. Every
    rank must gather its scores with -inf at its invalid (-1) candidates.
    """
    rank = dcp_rank.reshape(())
    dcp_size = all_scores.shape[0]
    neg_inf = jnp.int32(BITS_NEG_INF)
    own_valid = own_indices >= 0
    own_keys = _sortable_u32(jnp.where(own_valid, own_scores, neg_inf))
    keys = _sortable_u32(all_scores)  # [dcp, T, k]
    keys = jnp.moveaxis(keys, 0, 1).reshape(keys.shape[1], dcp_size * topk)

    def bit_step(bit, threshold):
        candidate = threshold | (jnp.uint32(1) << (31 - bit).astype(jnp.uint32))
        count = jnp.sum(keys >= candidate[:, None], axis=1, dtype=jnp.int32)
        return jnp.where(count >= topk, candidate, threshold)

    threshold = jax.lax.fori_loop(
        0, 32, bit_step, jnp.zeros((keys.shape[0],), jnp.uint32)
    )[:, None]
    above = jnp.sum(keys > threshold, axis=1, dtype=jnp.int32)[:, None]
    ties_needed = topk - above
    per_rank_ties = jnp.sum(
        (keys == threshold).reshape(keys.shape[0], dcp_size, topk),
        axis=2,
        dtype=jnp.int32,
    )  # [T, dcp]
    lower = jnp.arange(dcp_size, dtype=jnp.int32)[None, :] < rank
    ties_before = jnp.sum(jnp.where(lower, per_rank_ties, 0), axis=1, keepdims=True)
    own_tie = own_valid & (own_keys == threshold)
    tie_slot = jnp.cumsum(own_tie, axis=1, dtype=jnp.int32) - own_tie
    mine = own_valid & (
        (own_keys > threshold) | (own_tie & (ties_before + tie_slot < ties_needed))
    )
    # Left-pack with a stable two-operand sort: an XLA scatter or gather of
    # these [T, topk] rows costs ~0.5-1 ms per layer on TPU at T = 64.
    _, packed = jax.lax.sort(
        (jnp.where(mine, 0, 1).astype(jnp.int32), jnp.where(mine, own_indices, -1)),
        dimension=1,
        is_stable=True,
        num_keys=1,
    )
    return packed
