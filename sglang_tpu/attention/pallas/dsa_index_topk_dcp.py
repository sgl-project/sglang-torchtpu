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

* decode / verify: each rank scores its shard (``dsa_indexer_step_dcp`` /
  ``kpool_indexer_step_dcp``) and merges by score threshold
  (``merge_dcp_topk_threshold``), or falls back to candidate merge
  (``merge_dcp_topk``) when full global top-k rows leave the layer;
* prefill: each rank scores its shard directly and exchanges per-row score cuts
  by row slice (``kpool_slice_cuts`` + ``kpool_cut_pools`` / ``kpool_cut_rows``)
  without gathering any index pages across ranks.

Adapted from the sparse MLA DCP stack of sglang-torchtpu (s/2243).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang_tpu.attention.pallas.dsa_index_topk import (
    _NUM_KV_PAGES_PER_BLOCK,
    _NUM_QUERIES_PER_BLOCK,
    key_records,
    scatter_whole_rows,
)
from sglang_tpu.attention.pallas.dsa_kpool_topk import (
    _CHUNK_TOKENS,
    _MAX_UNCHUNKED_SCORE_BYTES,
    _NUM_POOLS_PER_BLOCK,
)
from sglang_tpu.attention.pallas.dsa_kpool_topk import (
    _NUM_QUERIES_PER_BLOCK as _KPOOL_NUM_QUERIES_PER_BLOCK,
)
from sglang_tpu.attention.pallas.dsa_kpool_topk import (
    _align,
    _token_rows,
    expand_picked,
    hadamard_rotate,
    quantize_ue8m0,
    store_pooled_keys,
)
from sglang_tpu.attention.pallas.mla_sparse.kv_cache_utils import (
    get_dcp_page_and_slot,
)
from sglang_tpu.attention.pallas.util import quantize_fp8_ue8m0
from sglang_tpu.dsv4.sparsecore_topk import BITS_NEG_INF, sparsecore_topk
from sglang_tpu.dsv4.streamindex_topk import KVLayout, streamindex_topk
from sglang_tpu.dsv4.streamindex_topk.metadata import cp_local_to_global
from sglang_tpu.envs import envs as tpu_envs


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
    decode_query_size: int = 1,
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
    page_size = cache_k.shape[1] * cache_k.shape[2]
    pages_per_seq = page_indices.shape[0] // seq_lens.shape[0]
    chunked = (
        segments != "decode"
        and query.shape[0] > _CHUNK_TOKENS
        and query.shape[0] * pages_per_seq * page_size * 4 > _MAX_UNCHUNKED_SCORE_BYTES
    )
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
        decode_query_size=decode_query_size,
        segments=segments,
        enable_early_exit=False,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        chunk_tokens=_CHUNK_TOKENS if chunked else None,
        overlap_chunks=False,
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
    return take_rows_sc(indices, slots)


def _take_rows_body(
    table_hbm,  # i32[padded_b * n]
    slots_hbm,  # i32[padded_b * k]
    out_hbm,  # i32[padded_b * k]
    *,
    n: int,
    k: int,
    num_waves: int,
    lanes: int,
    num_subcores: int,
    num_workers: int,
):
    worker = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")

    def pipeline_step(table_vmem, slots_vmem, out_vmem):
        def take(i):
            slot = slots_vmem[pl.ds(i * lanes, lanes)]
            value = plsc.load_gather(table_vmem, [jnp.clip(slot, 0, n - 1)])
            out_vmem[pl.ds(i * lanes, lanes)] = jnp.where(slot >= 0, value, -1)

        plsc.parallel_loop(0, k // lanes, unroll=8)(take)

    buffers = 1 if num_waves == 1 else 2

    def row_spec(width):
        return pl.BlockSpec(
            (width,),
            lambda w: (w * num_workers + worker,),
            pipeline_mode=pl.Buffered(buffers),
        )

    pltpu.emit_pipeline(
        pipeline_step,
        grid=(num_waves,),
        in_specs=(row_spec(n), row_spec(k)),
        out_specs=row_spec(k),
    )(table_hbm, slots_hbm, out_hbm)


def take_rows_sc(
    table: jax.Array,  # i32[b, n]
    slots: jax.Array,  # i32[b, k]; column of each pick, -1 for none
) -> jax.Array:  # i32[b, k]
    """``table[r, slots[r, j]]`` (``-1`` where the slot is negative) on the
    SparseCore, one row per vector subcore at a time.

    The TensorCore lowers this take_along_axis to a serial element gather when
    the SparseCore gather offload is off (the served LIBTPU_INIT_ARGS): about
    14 ns per element, 30 ms for a 4096-token prefill's [4096, 512] picks.
    """
    b, n = table.shape
    k = slots.shape[1]
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")
    lanes = sc.num_lanes
    if n % lanes or k % lanes:
        raise ValueError(f"row widths {n} and {k} must be multiples of {lanes}")
    num_workers = sc.num_cores * sc.num_subcores
    num_waves = -(-b // num_workers)
    padded_b = num_waves * num_workers
    table = table.astype(jnp.int32)
    slots = slots.astype(jnp.int32)
    if padded_b > b:
        table = jnp.pad(table, ((0, padded_b - b), (0, 0)))
        slots = jnp.pad(slots, ((0, padded_b - b), (0, 0)), constant_values=-1)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = pl.kernel(
        functools.partial(
            _take_rows_body,
            n=n,
            k=k,
            num_waves=num_waves,
            lanes=lanes,
            num_subcores=sc.num_subcores,
            num_workers=num_workers,
        ),
        out_type=jax.ShapeDtypeStruct((padded_b * k,), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        mesh=mesh,
        name=f"sc_take_rows_b{b}_n{n}_k{k}",
    )(table.reshape(-1), slots.reshape(-1))
    return out.reshape(padded_b, k)[:b]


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
    from sglang_tpu.attention.pallas.mla_sparse_dcp import _get_sparse_core_info
    from sglang_tpu.dsv4.sparsecore_topk import LANES as _SC_LANES
    from sglang_tpu.dsv4.sparsecore_topk import sparsecore_topk_dcp_merge

    if _get_sparse_core_info() is not None and topk % _SC_LANES == 0:
        scores_2d = jnp.moveaxis(all_scores, 0, 1).reshape(
            own_indices.shape[0], dcp_size * topk
        )
        return sparsecore_topk_dcp_merge(
            scores_2d,
            own_indices,
            topk,
            dcp_rank=rank,
            dcp_size=dcp_size,
        )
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


def store_pooled_keys_dcp(
    key: jax.Array,  # bf16[num_tokens, d]
    gate: jax.Array,  # bf16[num_tokens, d]
    ape: jax.Array,  # f32[kpool, d]
    raw_cache: jax.Array,  # bf16[num_raw_pages, page_size, 2 * d]
    pooled_cache: jax.Array,  # u8[num_pages, page_size // kpool // 4, 4, record_bytes]
    seq_lens: jax.Array,  # i32[max_num_seqs]; global
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; stripe pages
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    dcp_rank: jax.Array,  # i32[1]
    *,
    kpool: int,
    dcp_size: int,
    interleave_size: int,
    max_query_length: int | None = None,
    raw_page_base: jax.Array | None = None,
    raw_ring_pages_cnt: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Store this rank's owned raw key|gate rows and compress its newly closed
    pools into ``pooled_cache``.

    Requires page-level striping (``interleave_size == page_size``): since
    ``kpool`` divides ``page_size``, every pool's ``kpool`` tokens live in the
    same page and on the same DCP rank, so compression is rank-local.
    """
    page_size = raw_cache.shape[1]
    if interleave_size != page_size:
        raise ValueError(
            f"kpool DCP sharded index requires interleave_size ({interleave_size}) "
            f"== page_size ({page_size})."
        )
    return store_pooled_keys(
        key,
        gate,
        ape,
        raw_cache,
        pooled_cache,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        kpool=kpool,
        max_query_length=max_query_length,
        raw_page_base=raw_page_base,
        raw_ring_pages_cnt=raw_ring_pages_cnt,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank.reshape(()),
    )


def kpool_indexer_step_dcp(
    query: jax.Array,  # bf16[num_tokens, n_heads, d]; not rotated
    key: jax.Array,  # bf16[num_tokens, d]
    gate: jax.Array,  # bf16[num_tokens, d]
    head_weights: jax.Array,  # f32[num_tokens, n_heads]
    ape: jax.Array,  # f32[kpool, d]
    raw_cache: jax.Array,  # bf16[num_raw_pages, page_size, 2 * d]
    pooled_cache: jax.Array,  # u8[num_pages, page_size // kpool // 4, 4, record_bytes]
    seq_lens: jax.Array,  # i32[max_num_seqs]; global
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; stripe pages
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    dcp_rank: jax.Array,  # i32[1]
    *,
    weight_scale: float,
    topk: int,
    kpool: int,
    dcp_size: int,
    interleave_size: int,
    segments: str = "all",
    decode_query_size: int = 1,
    max_query_length: int | None = None,
    raw_page_base: jax.Array | None = None,
    raw_ring_pages_cnt: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``kpool_indexer_step`` over this rank's shard of the pooled index cache.

    Stores owned raw keys, compresses owned closing pools, and scores this
    rank's closed pools with ``streamindex_topk(..., compression_ratio=kpool,
    cp_size=dcp_size, return_scores=True)``.

    Returns ``(pool_indices, scores, raw_cache, pooled_cache)`` where
    ``pool_indices`` are ``i32[num_tokens, topk // kpool]`` global pool IDs
    (-1 padded) and ``scores`` are their ``i32`` f32 score bits.
    """
    if topk % kpool != 0:
        raise ValueError(f"topk ({topk}) must be a multiple of kpool ({kpool})")
    rank = dcp_rank.reshape(())
    raw_cache, pooled_cache = store_pooled_keys_dcp(
        key,
        gate,
        ape,
        raw_cache,
        pooled_cache,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        dcp_rank,
        kpool=kpool,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
        max_query_length=max_query_length,
        raw_page_base=raw_page_base,
        raw_ring_pages_cnt=raw_ring_pages_cnt,
    )
    num_tokens = query.shape[0]
    page_size = raw_cache.shape[1]
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    pool_page_size = page_size // kpool
    block_pages = max(1, _NUM_POOLS_PER_BLOCK // pool_page_size)
    pool_pages = _align(pages_per_seq, block_pages)
    pool_page_indices = jnp.pad(
        page_indices.reshape(num_seqs, pages_per_seq),
        ((0, 0), (0, pool_pages - pages_per_seq)),
    ).reshape(-1)
    query = hadamard_rotate(query).astype(jnp.bfloat16)
    q_fp8, q_scale, _ = quantize_ue8m0(query)
    weights = head_weights.astype(jnp.float32) * q_scale[..., 0] * weight_scale
    n_pick = topk // kpool
    chunked = (
        num_tokens > _CHUNK_TOKENS
        and num_tokens % _CHUNK_TOKENS == 0
        and num_tokens * pool_pages * pool_page_size * 4 > _MAX_UNCHUNKED_SCORE_BYTES
    )
    local_pools, scores = streamindex_topk(
        q_fp8,
        weights,
        pooled_cache,
        seq_lens,
        pool_page_indices,
        cu_q_lens,
        distribution,
        k=n_pick,
        compression_ratio=kpool,
        causal_offset=kpool - 1,
        num_kv_pages_per_block=(block_pages,) * 3,
        num_queries_per_block=_KPOOL_NUM_QUERIES_PER_BLOCK,
        decode_query_size=decode_query_size,
        segments=segments,
        enable_early_exit=False,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        page_table_in_hbm=tpu_envs.SGLANG_TPU_GLM_FLASH_PAGE_TABLE_HBM.get(),
        chunk_tokens=_CHUNK_TOKENS if chunked else None,
        overlap_chunks=False,
        cp_size=dcp_size,
        cp_rank=rank,
        interleave_size=interleave_size,
        return_scores=True,
    )
    pool_indices = jnp.where(
        local_pools >= 0,
        cp_local_to_global(local_pools, rank, dcp_size, interleave_size // kpool),
        -1,
    )
    return pool_indices, scores, raw_cache, pooled_cache


# Threshold key of a row with no candidate: above every score's key.
_NO_CUT_KEY = np.iinfo(np.int32).max

# Widths up to this take the matmul prefix count (a [G, G] bf16 triangle).
_MATMUL_COUNT_MAX_WIDTH = 2048


def _score_key(bits: jax.Array) -> jax.Array:
    """f32 score bits -> i32 keys in the SparseCore top-k's order (its
    ``monotone_key``): -0.0 sorts below +0.0, which f32 compares equal."""
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


def _inclusive_count(flags: jax.Array) -> jax.Array:
    """``jnp.cumsum(flags, axis=1)`` for bool ``[N, G]`` as i32. On TPU XLA
    lowers cumsum to a reduce-window; a 0/1 bf16 matmul with an upper triangle
    accumulates in f32 and is exact for counts below 2**24."""
    width = flags.shape[1]
    if width > _MATMUL_COUNT_MAX_WIDTH:
        return jnp.cumsum(flags, axis=1, dtype=jnp.int32)
    row = jax.lax.broadcasted_iota(jnp.int32, (width, width), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (width, width), 1)
    upper = (row <= col).astype(jnp.bfloat16)
    count = jnp.dot(
        flags.astype(jnp.bfloat16), upper, preferred_element_type=jnp.float32
    )
    return count.astype(jnp.int32)


def kpool_slice_cuts(
    slice_scores: jax.Array,  # i32[dcp_size, rows, n_pick]; rank i's local top scores
) -> jax.Array:
    """The exact global top ``n_pick`` of each row of this rank's slice over
    every rank's local candidates (``kpool_indexer_step_dcp`` scores of the
    same rows), as a cut per destination rank: ``i32[dcp_size, rows, 2]`` of
    ``(threshold_key, last_tied_slot)``. Rank ``s`` keeps its candidates above
    the threshold and those equal to it at local slots ``<= last_tied_slot``.

    Ties at the threshold go to the lower rank, then the lower local slot: the
    SparseCore top-k's column order on rank-major rows, as ``merge_dcp_topk``
    breaks them, so each rank keeps exactly the pools ``merge_dcp_topk`` keeps.
    """
    dcp_size, rows, n_pick = slice_scores.shape
    scores = slice_scores.transpose(1, 0, 2).reshape(rows, dcp_size * n_pick)
    won, won_bits = sparsecore_topk(scores, n_pick, return_scores=True)
    won_key = jnp.where(won >= 0, _score_key(won_bits), _NO_CUT_KEY)
    cut = jnp.min(won_key, axis=1)  # [rows]; _NO_CUT_KEY without a winner
    n_tied = jnp.sum((won >= 0) & (won_key == cut[:, None]), axis=1)
    tied = _score_key(slice_scores) == cut[None, :, None]  # [dcp, rows, n_pick]
    per_rank = jnp.sum(tied, axis=2, dtype=jnp.int32)
    before = jnp.cumsum(per_rank, axis=0) - per_rank  # lower ranks' tied entries
    quota = n_tied[None, :] - before  # tied entries rank s keeps, if positive
    rank_in = _inclusive_count(tied.reshape(dcp_size * rows, n_pick))
    kept = tied & (rank_in.reshape(dcp_size, rows, n_pick) <= quota[..., None])
    slot = jnp.arange(n_pick, dtype=jnp.int32)
    last = jnp.max(jnp.where(kept, slot, -1), axis=2)  # [dcp, rows]
    return jnp.stack([jnp.broadcast_to(cut, last.shape), last], axis=-1)


def kpool_cut_pools(
    picked: jax.Array,  # i32[T, n_pick]; this rank's global pool ids, -1 padded
    scores: jax.Array,  # i32[T, n_pick]; their f32 score bits (-inf where -1)
    cuts: jax.Array,  # i32[>= T, 2]; each row's cut for this rank (kpool_slice_cuts)
) -> jax.Array:
    """This rank's global top pools of each row, ``i32[T, n_pick]`` global pool
    ids in local order, -1 elsewhere: the exact set ``merge_dcp_topk`` keeps
    for this rank. Rank-independent (SPMD-compile safe)."""
    num_tokens, n_pick = picked.shape
    cut, last = cuts[:num_tokens, 0:1], cuts[:num_tokens, 1:2]
    key = _score_key(scores)
    slot = jnp.arange(n_pick, dtype=jnp.int32)[None, :]
    keep = (picked >= 0) & ((key > cut) | ((key == cut) & (slot <= last)))
    return jnp.where(keep, picked, -1)


def kpool_cut_rows(
    picked: jax.Array,  # i32[T, n_pick]; this rank's global pool ids, -1 padded
    scores: jax.Array,  # i32[T, n_pick]; their f32 score bits (-inf where -1)
    cuts: jax.Array,  # i32[>= T, 2]; each row's cut for this rank
    kv_lens: jax.Array,  # i32[max_num_seqs]; global
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    topk: int,
    kpool: int,
    out_width: int = 0,
) -> jax.Array:
    """This rank's winning token rows from the row-slice cuts, expanded with
    the open-pool tail like ``expand_picked``. Rank-independent (SPMD-safe)."""
    pools = kpool_cut_pools(picked, scores, cuts)
    _, pos, valid = _token_rows(kv_lens, cu_q_lens, distribution, picked.shape[0])
    return expand_picked(pools, pos, valid, topk=topk, kpool=kpool, out_width=out_width)


def kpool_cut_rows_local(
    picked: jax.Array,  # i32[T, n_pick]; this rank's global pool ids, -1 padded
    scores: jax.Array,  # i32[T, n_pick]; their f32 score bits (-inf where -1)
    cuts: jax.Array,  # i32[>= T, 2]; each row's cut for this rank
    kv_lens: jax.Array,  # i32[max_num_seqs]; global
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    dcp_rank: jax.Array,  # i32[1]
    *,
    topk: int,
    kpool: int,
    page_size: int,
    dcp_size: int,
    out_width: int,
) -> jax.Array:
    """``kpool_cut_rows`` as the DCP attention op localizes it: this rank's
    rows in local stripe positions, left-packed, -1 after, ``i32[T,
    out_width]`` (what ``dcp_topk_compact_tc`` makes of ``kpool_cut_rows``).

    A pool's ``kpool`` tokens share one page, so the pools are localized and
    compacted at pool granularity (a quarter of the token width for kpool 4)
    and expanded after, instead of expanding every row to ``topk`` token
    columns and compacting those; the open-pool tail follows if this rank
    owns its page.
    """
    from sglang_tpu.attention.pallas.mla_sparse.dcp_topk_compact_tc import (
        dcp_topk_compact_tc,
        dcp_topk_compact_tc_supported,
    )

    num_tokens, n_pick = picked.shape
    if out_width < topk + kpool - 1:
        raise ValueError(f"out_width {out_width} cannot hold {topk} rows and a tail")
    # The compaction works on whole 8-row tiles: pad rows with -1 pools.
    tile_rows = -(-num_tokens // 8) * 8
    if not dcp_topk_compact_tc_supported(
        (tile_rows, n_pick), page_size=page_size // kpool, dcp_size=dcp_size
    ):
        raise ValueError(
            f"{n_pick} pool slots (page_size {page_size}, kpool {kpool}, dcp "
            f"{dcp_size}) are not a dcp_topk_compact_tc shape"
        )
    _, pos, valid = _token_rows(kv_lens, cu_q_lens, distribution, num_tokens)
    pool_len = (pos + 1) // kpool
    slot = jnp.arange(n_pick, dtype=jnp.int32)[None, :]
    # expand_picked reads only the first min(pool_len, n_pick) slots.
    in_hist = valid[:, None] & (slot < jnp.minimum(pool_len, n_pick)[:, None])
    pools = jnp.where(in_hist, kpool_cut_pools(picked, scores, cuts), -1)
    local_pools, _ = dcp_topk_compact_tc(
        jnp.pad(pools, ((0, tile_rows - num_tokens), (0, 0)), constant_values=-1),
        dcp_rank,
        page_size=page_size // kpool,
        dcp_size=dcp_size,
    )
    local_pools = local_pools[:num_tokens]
    n_hist = jnp.sum(local_pools >= 0, axis=1) * kpool  # [T]

    page_shift = page_size.bit_length() - 1
    dcp_shift = dcp_size.bit_length() - 1
    tail_start = pool_len * kpool  # the open pool: positions [tail_start, pos]
    tail_count = (pos + 1) % kpool
    tail_owned = valid & (((tail_start >> page_shift) & (dcp_size - 1)) == dcp_rank[0])
    tail_count = jnp.where(tail_owned, tail_count, 0)
    tail_local = ((tail_start >> (page_shift + dcp_shift)) << page_shift) | (
        tail_start & (page_size - 1)
    )

    hist = local_pools[:, :, None] * kpool + jnp.arange(kpool, dtype=jnp.int32)
    hist = jnp.pad(
        hist.reshape(num_tokens, n_pick * kpool),
        ((0, 0), (0, out_width - n_pick * kpool)),
        constant_values=-1,
    )
    col = jnp.arange(out_width, dtype=jnp.int32)[None, :]
    tail_off = col - n_hist[:, None]
    out = jnp.where(
        col < n_hist[:, None],
        hist,
        jnp.where(
            (tail_off >= 0) & (tail_off < tail_count[:, None]),
            tail_local[:, None] + tail_off,
            -1,
        ),
    )
    return out.astype(jnp.int32)
