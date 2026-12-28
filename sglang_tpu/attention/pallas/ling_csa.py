# SPDX-License-Identifier: Apache-2.0
"""Ling 4:1 indexer: paged block state and weighted, post-pool normalized keys.

Unlike GLM KPool, Ling rotates both Q and K and normalizes *after* pooling.
The two models share raw storage, FP8 layout, causal StreamIndex and expansion,
not the fused GLM compressor. The MLA cache itself remains token-addressed.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.dsa_kpool_topk import (
    _page_slot,
    _pool_records,
    _raw_page_slot,
    _token_rows,
    hadamard_rotate,
    kpool_score_step,
    round_bf16_exact,
    store_raw_rows,
)
from sglang_tpu.attention.pallas.kpool.compute import pool_rows
from sglang_tpu.attention.pallas.kpool_compress import supports_page_size

# Four 4-token pools share a native uint32 row. StreamIndex reads bytes 0:128
# (key) and 128 (exponent) only. Preserve the signed T/H/W anchor even after
# closing: a speculative suffix can be rejected and the same block reclosed.
_ANCHOR_BYTES = 3 * 4
_QUAD_TOKENS = 16


def index_rotary(x, positions, inv_freq):
    """[T, ..., 128] adjacent pairs in, split halves out; positions [3, T]."""
    # Bailing video RoPE: H and W alternate, then the eight time frequencies.
    f = jnp.arange(32, dtype=jnp.int32)
    axes = jnp.where(f < 24, 1 + f % 2, 0)
    angle = positions[axes].T.astype(jnp.float32) * inv_freq
    angle = angle.reshape((x.shape[0],) + (1,) * (x.ndim - 2) + (32,))
    c, s = jnp.cos(angle), jnp.sin(angle)
    x = x.astype(jnp.float32)
    a, b = x[..., :64:2], x[..., 1:64:2]
    return round_bf16_exact(
        jnp.concatenate((a * c - b * s, b * c + a * s, x[..., 64:]), -1)
    )


def compress_ling_blocks(raw, ape, norm_weight, norm_bias, anchors, inv_freq, norm_eps):
    """[blocks, 4, 256] BF16 key|gate to rotated, rounded [blocks, 128].

    The learned per-channel softmax is over the four members. The mean and
    variance for LayerNorm are over the 128 channels of the rounded pool.
    """
    pooled = pool_rows(raw.reshape(-1, 256), ape, output_dtype=jnp.float32)
    pooled = round_bf16_exact(pooled)
    centered = pooled - pooled.mean(axis=-1, keepdims=True)
    var = jnp.mean(centered * centered, axis=-1, keepdims=True)
    norm = centered * jax.lax.rsqrt(var + norm_eps)
    key = round_bf16_exact(norm * norm_weight + norm_bias)
    key = index_rotary(key, anchors.T, inv_freq)
    return round_bf16_exact(hadamard_rotate(key))


def _write_quads_kernel(count, desc, rows, old, out, buf, read_sem, write_sem):
    del old  # out aliases old, including all the unaddressed pages.

    def read(i):
        return pltpu.make_async_copy(rows.at[pl.ds(i, 1)], buf.at[i % 2], read_sem)

    def write(i):
        location = out.at[desc[0, i], pl.ds(desc[1, i], 1)]
        return pltpu.make_async_copy(buf.at[i % 2], location, write_sem.at[i % 2])

    # Each quad occurs once, so its write can overlap the next quad's read.
    @pl.loop(0, count[0])
    def emit(i):
        @pl.when(i >= 2)
        def reuse():
            write(i - 2).wait()

        read(i).start()
        read(i).wait()
        write(i).start()

    @pl.loop(jnp.maximum(count[0] - 2, 0), count[0])
    def drain(i):
        write(i).wait()


def _write_quads(cache, page, quad, live, rows):
    """DMA complete 1 KiB rows without changing the layout of the cache."""
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    return pl.pallas_call(
        _write_quads_kernel,
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=(hbm, hbm),
            out_specs=hbm,
            scratch_shapes=(
                pltpu.VMEM((2, 1, 4, 256), jnp.uint8),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((2,)),
            ),
        ),
        input_output_aliases={3: 0},
        name="ling_csa_write_quads",
    )(live.sum(dtype=jnp.int32)[None], jnp.stack((page, quad)), rows, cache)


def store_ling_keys(
    key,
    gate,
    ape,
    norm_weight,
    norm_bias,
    inv_freq,
    positions,
    raw_cache,
    pooled_cache,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    raw_page_base,
    *,
    norm_eps,
    raw_ring_pages_cnt,
    max_query_length=None,
):
    """Update only the blocks touched by a ragged batch of new tokens.

    Args:
        key, gate: Unnormalized BF16 projections [T,128].
        ape, norm_weight, norm_bias: FP32 slot biases [4,128] and affine [128].
        inv_freq, positions: FP32[32] and signed int32[3,T], in token order.
        raw_cache: BF16[raw_pages,page_size,256], either paged or a request ring.
        pooled_cache: uint8[pages,page_size//16,4,256] in StreamIndex layout.
        kv_lens, page_indices, cu_q_lens, distribution: MLA step metadata.
        raw_page_base, raw_ring_pages_cnt: Base pages per request and static
            ring size in pages (zero for the directly paged raw cache).
        norm_eps: LayerNorm epsilon.
        max_query_length: Static upper bound on new tokens per request.
    """
    tokens, dim = key.shape
    num_raw, page_size, raw_dim = raw_cache.shape
    pages, batch = pooled_cache.shape[0], kv_lens.shape[0]
    if not supports_page_size(page_size) or (dim, raw_dim) != (128, 256):
        raise ValueError("Ling CSA needs 128 channels and 16-token aligned pages")
    if pooled_cache.shape != (pages, page_size // _QUAD_TOKENS, 4, 256):
        raise ValueError("unexpected Ling CSA pooled-cache layout")
    if positions.shape != (3, tokens) or inv_freq.shape != (32,):
        raise ValueError("Ling CSA needs [3,T] positions and 32 inverse frequencies")
    if not tokens:
        return raw_cache, pooled_cache

    req, pos, valid = _token_rows(kv_lens, cu_q_lens, distribution, tokens)
    loc = dict(
        page_indices=page_indices, num_seqs=batch, page_size=page_size, num_pages=pages
    )
    raw_page, slot = _raw_page_slot(
        req,
        pos,
        raw_page_base=raw_page_base,
        raw_ring_pages_cnt=raw_ring_pages_cnt,
        valid=valid,
        loc=loc,
        num_raw=num_raw,
    )
    raw_cache = store_raw_rows(raw_cache, key, gate, req, raw_page, slot, valid, batch)

    # Compact the touched 16-token rows. Each request may have two partial
    # rows; no two live requests write the same page (radix shares full pages).
    first = valid & ((pos % _QUAD_TOKENS == 0) | (jnp.arange(tokens) == cu_q_lens[req]))
    max_q = max_query_length or tokens
    # Even a one-token decode can have a partially filled leading quad.
    max_quads = pl.cdiv(max_q + _QUAD_TOKENS - 1, _QUAD_TOKENS)
    capacity = min(tokens, tokens // _QUAD_TOKENS + 2 * batch, batch * max_quads)
    starts = jnp.nonzero(first, size=capacity, fill_value=tokens)[0]
    live = starts < tokens
    t = jnp.minimum(starts, tokens - 1)
    page, offset = _page_slot(req[t], pos[t], valid=live, **loc)
    quad = offset // _QUAD_TOKENS
    old = pooled_cache[jnp.where(live, page, 0), quad]
    block = (pos[t] - offset % _QUAD_TOKENS)[:, None] + 4 * jnp.arange(4)
    begins = live[:, None] & (block >= pos[t, None]) & (block < kv_lens[req[t], None])
    closes = (
        live[:, None]
        & (block + 3 >= pos[t, None])
        & (block + 3 < kv_lens[req[t], None])
    )
    # A block may straddle chunks or a partial speculative acceptance. The
    # token positions are media coordinates, not derivable from sequence ids.
    anchor_rows = jnp.clip(t[:, None] + block - pos[t, None], 0, tokens - 1)
    anchor_bytes = jax.lax.bitcast_convert_type(
        positions.T[anchor_rows].astype(jnp.int32), jnp.uint8
    )
    anchors = jnp.where(
        begins[..., None],
        anchor_bytes.reshape(capacity, 4, _ANCHOR_BYTES),
        old[..., -_ANCHOR_BYTES:],
    )

    # Only completed pools need normalization, RoPE and the Hadamard product.
    # There can be at most one carry-in block per request. Nonzero's static
    # size (and the padded rows below) keeps token values out of the trace.
    bound = min(tokens, tokens // 4 + batch, batch * pl.cdiv(max_q, 4))
    closed = jnp.nonzero(closes.reshape(-1), size=bound, fill_value=0)[0]
    row, col = closed // 4, closed % 4
    member = quad[row, None] * _QUAD_TOKENS + col[:, None] * 4 + jnp.arange(4)
    raw = raw_cache[jnp.minimum(raw_page[t[row]], num_raw - 1)[:, None], member]
    coords = jax.lax.bitcast_convert_type(
        anchors[row, col].reshape(-1, 3, 4), jnp.int32
    )
    compressed = compress_ling_blocks(
        raw, ape, norm_weight, norm_bias, coords, inv_freq, norm_eps
    )
    records = _pool_records(compressed, 256, exact_scale=True)
    which = jnp.maximum(jnp.cumsum(closes.reshape(-1)) - 1, 0).reshape(capacity, 4)
    rows = jnp.where(closes[..., None], records[which], old)
    rows = jnp.concatenate((rows[..., :-_ANCHOR_BYTES], anchors), axis=-1)
    return raw_cache, _write_quads(pooled_cache, page, quad, live, rows)


def ling_csa_indexer_step(
    query,
    key,
    gate,
    head_weights,
    ape,
    norm_weight,
    norm_bias,
    inv_freq,
    positions,
    raw_cache,
    pooled_cache,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    raw_page_base,
    *,
    norm_eps,
    weight_scale,
    topk,
    kpool,
    out_width,
    decode_query_size,
    max_query_length,
    raw_ring_pages_cnt,
    row_start=None,
    row_count=0,
):
    """Store every raw member, then rank the causally closed blocks per query.

    ``query`` is BF16[T,H,128], ``head_weights`` FP32[T,H]; remaining arrays
    follow ``store_ling_keys``. Returns static token rows (or a TP slice of
    pooled ids), followed by the two aliased caches.
    """
    if kpool != 4:
        raise ValueError("Ling CSA requires 4-token compression")
    if raw_ring_pages_cnt and decode_query_size > 1:
        if decode_query_size + kpool - 1 > raw_ring_pages_cnt * raw_cache.shape[1]:
            raise ValueError(
                "Ling CSA raw ring cannot hold the verify window and its carry"
            )
    raw_cache, pooled_cache = store_ling_keys(
        key,
        gate,
        ape,
        norm_weight,
        norm_bias,
        inv_freq,
        positions,
        raw_cache,
        pooled_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        raw_page_base,
        norm_eps=norm_eps,
        raw_ring_pages_cnt=raw_ring_pages_cnt,
        max_query_length=max_query_length,
    )
    # A rejected suffix cannot change a committed block. StreamIndex only
    # reads blocks below floor((query_pos + 1)/4), and each rejected member
    # is replaced before its provisional block is visible again.
    rows = kpool_score_step(
        index_rotary(query, positions, inv_freq),
        head_weights,
        pooled_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        weight_scale=weight_scale,
        topk=topk,
        kpool=kpool,
        out_width=out_width,
        decode_query_size=decode_query_size,
        row_start=row_start,
        row_count=row_count,
        strict_numerics=True,
        # Leave at least half the 1 MiB SMEM for the StreamIndex schedule
        # when many requests share a long-context bucket.
        page_table_in_hbm=page_indices.nbytes >= 512 * 1024,
    )
    return rows, raw_cache, pooled_cache
