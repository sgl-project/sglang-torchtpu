# SPDX-License-Identifier: Apache-2.0
"""The pooled ("kpool") DSA indexer of GLM-5.3-Flash on the device, as one JAX function.

GLM-5.3-Flash scores pools of ``kpool`` consecutive tokens instead of single
tokens (upstream ``IndexerKPool``, CUDA only). Per indexer layer and forward:

1. Store each new token's raw index key (k_norm(wk(x)), bf16) and compression
   gate score (compress_gate(x), bf16) in the layer's raw cache.
2. Every token that closes a pool (``pos % kpool == kpool - 1``) compresses it:
   per channel, a softmax over the pool's slots of ``gate + ape`` weights the
   raw keys; the sum is rounded to bf16, Hadamard-rotated in f32 and quantized
   to FP8 with a power-of-two scale. Pool ``p`` is stored in the page of its
   own tokens, record ``p % (page_size // kpool)``, so a request never writes
   a page it shares with another request through the radix tree.
3. Each query scores the closed pools before it,
   ``sum over heads of w_h * relu(q_h . k_pool) * scale``, keeps the top
   ``topk // kpool`` pools (all of them when there are no more), expands each
   to its ``kpool`` tokens and appends the open pool's tokens (the tail).

Pools closed by rejected speculative tokens are rewritten when the pool closes
again, and a query only sees pools closed at or before its own position.

Step 3 runs on the StreamIndex top-k kernel (DeepSeek-V4's compressed indexer)
with a closed-pools-only causal mask.
"""

import logging
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sglang_tpu.attention.pallas.kpool_compress import (
    compress_and_store,
    supports_page_size,
)
from sglang_tpu.dsv4.streamindex_topk import KVLayout, streamindex_topk
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

_FP8_MAX = 448.0
# The index-key record layout (dsa_index_topk.index_key_cache_shape): FP8 key
# bytes in whole lanes, one scale byte per lane, rounded up to whole lanes.
_LANE_BYTES = 128
_TOKENS_PER_ROW = 4
# Upstream act_quant / the kpool writer floor the absolute max before scaling.
_AMAX_FLOOR = 1e-4
# Pools per StreamIndex KV block for its prefill and mixed passes (here the decode
# passes take _NUM_DECODE_POOLS_PER_BLOCK; the DCP indexer keeps this for every pass).
# The kernel's per-step schedule is a scalar-prefetch (SMEM) operand of seqs x query
# blocks x KV blocks entries: at a 1M context with 8-page blocks it is 513 KB for 16
# sequences and the mixed pass fails to compile; 32-page blocks keep it under 128 KB.
_NUM_POOLS_PER_BLOCK = 1024
# The decode passes' KV block when the page table stays in HBM. Their schedule stays
# short at any block size, and each pipeline step carries a fixed cost, so fewer,
# larger blocks pay it less often. With the table in SMEM, whose padded rows already
# near the SMEM limit at long contexts, they keep _NUM_POOLS_PER_BLOCK.
_NUM_DECODE_POOLS_PER_BLOCK = 4096
_NUM_QUERIES_PER_BLOCK = (1, 128, 128)
# Query rows per scoring chunk: the kernel's score buffer is rows x positions.
_CHUNK_TOKENS = 2048
# Row-chunk only when one pass's f32 score buffer would exceed this; an
# unchunked 8k prefill at 10k context is ~84 MiB.
_MAX_UNCHUNKED_SCORE_BYTES = 512 << 20
# f32 -inf as int32 bits: a score the SparseCore top-k never picks.
_BITS_NEG_INF = int(np.array(-np.inf, np.float32).view(np.int32))


def _hadamard_matrix(n: int) -> np.ndarray:
    """Sylvester-ordered +-1 Hadamard matrix, the fast_hadamard_transform order."""
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def hadamard_rotate(x: jax.Array) -> jax.Array:
    """x @ H_d * d**-0.5 in f32, d = x.shape[-1] (a power of two)."""
    d = x.shape[-1]
    h = jnp.asarray(_hadamard_matrix(d))
    return jnp.einsum(
        "...i,ij->...j",
        x.astype(jnp.float32),
        h,
        precision=jax.lax.Precision.HIGHEST,
    ) * (d**-0.5)


def quantize_ue8m0(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-row FP8 e4m3 with a power-of-two scale over the last axis.

    Returns (fp8 values, f32 scale [..., 1], u8 scale exponent byte [..., 1]),
    matching upstream's ue8m0 rule: amax floored at 1e-4,
    scale = 2 ** ceil(log2(amax / 448)).
    """
    xf = x.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), _AMAX_FLOOR)
    exponent = jnp.ceil(jnp.log2(amax / _FP8_MAX))
    scale = jnp.exp2(exponent)
    q = jnp.clip(xf / scale, -_FP8_MAX, _FP8_MAX).astype(jnp.float8_e4m3fn)
    scale_byte = (exponent + 127).astype(jnp.uint8)
    return q, scale, scale_byte


def _token_rows(kv_lens, cu_q_lens, distribution, num_tokens, row_start=None):
    """Per token: request index, position in its sequence, and whether it is real.

    ``row_start`` (i32[1]) offsets the rows: batch tokens ``[row_start,
    row_start + num_tokens)``; rows past the batch are not real."""
    num_reqs = distribution[2]
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    if row_start is not None:
        tok = tok + row_start.reshape(())
    req = jnp.searchsorted(
        cu_q_lens[1:], tok, side="right", method="compare_all"
    ).astype(jnp.int32)
    req = jnp.minimum(req, kv_lens.shape[0] - 1)
    q_len = cu_q_lens[req + 1] - cu_q_lens[req]
    pos = kv_lens[req] - q_len + (tok - cu_q_lens[req])
    valid = tok < cu_q_lens[num_reqs]
    return req, pos, valid


def _page_slot(
    req, pos, page_indices, num_seqs, page_size, num_pages, valid, dcp_size: int = 1
):
    """Physical (page, slot) of sequence position ``pos`` of request ``req``;
    invalid rows get an out-of-range page so scatters drop them."""
    pages_per_seq = page_indices.shape[0] // num_seqs
    page = page_indices[req * pages_per_seq + pos // (page_size * dcp_size)]
    page = jnp.where(valid, page, num_pages)
    return page, pos % page_size


def _raw_page_slot(
    req: jax.Array,
    pos: jax.Array,
    *,
    raw_page_base: jax.Array | None,
    raw_ring_pages_cnt: int,
    valid: jax.Array,
    loc: dict[str, Any],
    num_raw: int,
) -> tuple[jax.Array, jax.Array]:
    """Physical (page, slot) of a raw key|gate row. With a raw ring, request
    ``req`` keeps its rows at ``raw_page_base[req] + page % raw_ring_pages_cnt``;
    otherwise they share the request's page ids."""
    if not raw_ring_pages_cnt:
        return _page_slot(req, pos, valid=valid, **loc)
    page_stride = loc["page_size"] * loc.get("dcp_size", 1)
    page = raw_page_base[req] + (pos // page_stride) % raw_ring_pages_cnt
    page = jnp.where(valid, page, num_raw)
    return page, pos % loc["page_size"]


def _write_raw_pages(raw_cache, raw, req, page, slot, valid, max_runs):
    """``raw_cache.at[page, slot].set(raw, mode="drop")`` a page at a time.

    A request fills consecutive slots of pages no other request writes, so a
    step is one run of rows per (request, page), each on its own page. The
    runs' pages are read into a small buffer, the rows scattered there (far
    cheaper on a small table than on the cache), and written back by one scatter.
    """
    del req
    num_raw = raw_cache.shape[0]
    tok = jnp.arange(raw.shape[0], dtype=jnp.int32)
    first = valid & ((tok == 0) | (page != jnp.roll(page, 1)))
    run = jnp.where(valid, jnp.cumsum(first) - 1, max_runs)
    run_page = jnp.full((max_runs,), num_raw, page.dtype)
    run_page = run_page.at[run].set(page, mode="drop")
    pages = raw_cache[jnp.minimum(run_page, num_raw - 1)]
    pages = pages.at[run, slot].set(raw, mode="drop")
    return raw_cache.at[run_page].set(pages, mode="drop")


def _should_use_page_write(
    num_tokens: int, num_seqs: int, num_raw: int, page_size: int, raw_dim: int
) -> bool:
    """Picks ``_write_raw_pages`` when its worst-case TPU7x cycle estimate beats row scatter.

    Models XLA's three scatter lowerings (in-VMEM, sort+stream, per-row RMW) at
    trace time using worst-case active runs ``R = T // page_size + 2 * S``
    (validated on Ghostfish TPU7x in cl/1027000430).

    Args:
        num_tokens: Padded token count in the step.
        num_seqs: Static max concurrent sequence slots.
        num_raw: Total pages in ``raw_cache``.
        page_size: Slots per page.
        raw_dim: Row width in bf16 elements (``2 * head_dim``).
    """
    if num_tokens <= 16 or num_seqs <= 0 or num_raw <= 0:
        return False
    # TPU7x DMA latency (cycles) / bandwidth (B/cycle) and VMEM budgets.
    dma_in, dma_out, dma_smem, bw, bw_smem = 692.0, 594.0, 722.0, 1688.0, 32.0
    vmem_window_staging = 32 * 1024 * 1024 * 39 // 40  # 32 MiB, leaving 1/40 headroom
    vmem_staging_bytes = 32704 * 1024  # ~31.9 MiB before staging spills to HBM
    old_sort, new_sort = 9000.0, 15000.0  # one-time sort+stream index sort
    old_fmt, new_fmt = 55.0, 125.0  # VMEM bf16 <-> f32 unpack/repack per page
    old_row, new_row = 10.4, 9.5  # in-VMEM row update cycles
    rw_passes, rand_cyc = 2.0, 38.0  # HBM read+write passes, non-contiguous penalty
    row_b, page_b = float(raw_dim * 2), float(page_size * raw_dim * 2)
    tile_b = 8.0 * row_b  # default T(8,128)(2,1) copies an 8-row tile per RMW
    n_win = max(
        1,
        (vmem_window_staging - 2 * min(512, num_tokens) * raw_dim * 4)
        // (page_size * raw_dim * 4),
    )
    log2_t = max(1, math.ceil(math.log2(max(2, num_tokens))))
    t, r = num_tokens, num_tokens // page_size + 2 * num_seqs
    fits = r * page_b + t * row_b <= vmem_staging_bytes

    def branch(n_pages: int) -> str:
        if t < 1024:
            return "per-row"
        if n_pages <= n_win:
            return "in-vmem"
        sort_cost = 11 * t + page_size * n_pages + int(0.01 * t * log2_t * log2_t)
        return "sort+stream" if sort_cost < 80 * t else "per-row"

    old_br, new_br = branch(num_raw), branch(r)
    if old_br == "in-vmem" or (new_br == "per-row" and not fits):
        return False

    # Old path: raw_cache.at[page, slot].set(raw).
    if old_br == "sort+stream":
        old_cyc = (
            old_sort
            + math.ceil(num_raw / n_win) * (dma_in + dma_out)
            + rw_passes * num_raw * page_b / bw
            + old_fmt * num_raw
            + old_row * t
        )
    else:
        iters = math.ceil(t / 16.0)
        uniq = min(t, math.ceil(t / 8.0) + 1) if t < 256 else t
        smem = math.ceil(t / 256) * (dma_smem + 1024.0 / bw_smem)
        dma = (
            iters * (dma_in + dma_out)
            + (t * (tile_b + row_b) + uniq * tile_b) / bw
            + ((t + uniq) * rand_cyc if uniq > 16 else uniq * 15.0)
        )
        tc = iters * (1860.0 if uniq > 16 else 650.0)
        old_cyc = max(6500.0, smem + dma + tc - (8000.0 if t >= 256 else 0.0))

    # Step 1: run-id cumsum and run_page scatter.
    s1 = dma_smem + 4.0 * t / bw_smem + 1.5 * t + 6.0 * r
    # Step 2: gather R pages HBM -> VMEM (plus HBM spill if > VMEM).
    s2_dma = (
        math.ceil(r / 16.0) * dma_in
        + r * page_b / bw
        + r * (rand_cyc if t >= 1024 else 12.0)
    )
    if not fits:
        s2_dma += math.ceil(r / 16.0) * dma_out + r * page_b / bw
    s2 = dma_smem + 4.0 * r / bw_smem + max(s2_dma, 24.0 * r)
    # Step 3: row scatter into the [R, page_size, raw_dim] staging buffer.
    if new_br == "in-vmem":
        s3 = 5000.0 + dma_in + t * row_b / bw + new_fmt * r + new_row * t
    elif new_br == "sort+stream":
        nw = math.ceil(r / n_win)
        if fits:
            s3 = (
                new_sort
                + nw * 2500.0
                + dma_in
                + t * row_b / bw
                + 155.0 * r
                + new_row * t
            )
        else:
            s3 = (
                new_sort
                + nw * (dma_in + dma_out)
                + rw_passes * r * page_b / bw
                + 65.0 * r
                + new_row * t
            )
    else:
        s3 = dma_smem + math.ceil(t / 16.0) * 1560.0
    # Step 4: scatter R updated pages VMEM -> HBM (worst case R_act = R).
    scan = 95.0 if (t >= 1024 or not fits) else 45.0
    s4 = (
        dma_smem
        + 4.0 * r / bw_smem
        + (scan + 85.0) * r
        + math.ceil(r / 16.0) * dma_out
        + r * page_b / bw
    )
    return s1 + s2 + s3 + s4 < old_cyc


def _align(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def pooled_record_bytes(head_dim: int) -> int:
    key_bytes = _align(head_dim, _LANE_BYTES)
    return _align(key_bytes + key_bytes // _LANE_BYTES, _LANE_BYTES)


def _pool_records(compressed: jax.Array, record_bytes: int) -> jax.Array:
    """GLM-5.2 index-key records: FP8 key bytes in whole lanes, scale byte, zeros."""
    k_fp8, _, k_scale_byte = quantize_ue8m0(compressed)
    key_bytes = jax.lax.bitcast_convert_type(k_fp8, jnp.uint8)
    head_dim = key_bytes.shape[-1]
    key_lanes = _align(head_dim, _LANE_BYTES)
    key_bytes = jnp.pad(key_bytes, ((0, 0), (0, key_lanes - head_dim)))
    records = jnp.concatenate([key_bytes, k_scale_byte], axis=-1)
    return jnp.pad(records, ((0, 0), (0, record_bytes - records.shape[-1])))


def compress_pools(keys: jax.Array, gates: jax.Array, ape: jax.Array) -> jax.Array:
    """keys / gates [..., kpool, d] (bf16), ape [kpool, d] f32 -> rotated pooled
    keys [..., d] f32. The pooled sum is rounded to bf16; the rotation is not,
    unlike upstream's writer (see kpool/compute.py pack_pools)."""
    score = gates.astype(jnp.float32) + ape.astype(jnp.float32)
    weight = jax.nn.softmax(score, axis=-2)
    pooled = _round_bf16(jnp.sum(weight * keys.astype(jnp.float32), axis=-2))
    return hadamard_rotate(pooled)


def _round_bf16(x: jax.Array) -> jax.Array:
    # XLA's excess-precision pass may drop an f32->bf16->f32 convert pair;
    # reduce_precision is always honored.
    return jax.lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)


def store_pooled_keys(
    key: jax.Array,  # bf16[num_tokens, d]; k_norm(wk(x)), not rotated
    gate: jax.Array,  # bf16[num_tokens, d]; compress_gate(x)
    ape: jax.Array,  # f32[kpool, d]
    raw_cache: jax.Array,  # bf16[num_pages, page_size, 2 * d]: key | gate
    pooled_cache: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    *,
    kpool: int,
    max_query_length: int | None = None,
    raw_page_base: jax.Array | None = None,  # i32[max_num_seqs]; raw ring only
    raw_ring_pages_cnt: int = 0,
    dcp_size: int = 1,
    dcp_rank: jax.Array | int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Store this step's raw key | gate records and compress the pools it
    closes; return ``(raw_cache, pooled_cache)``.

    With ``dcp_size > 1`` only positions owned by ``dcp_rank`` (global page
    ``(pos // page_size) % dcp_size == dcp_rank``) are stored and compressed;
    every pool lies inside a single page, so compression is rank-local.

    The store half of ``kpool_indexer_step``: any other writer of these caches
    must call it to leave the indexer step's bytes.
    """
    num_tokens, d = key.shape
    num_raw, page_size, _ = raw_cache.shape
    num_pages = pooled_cache.shape[0]
    _, tokens_per_row, record_bytes = pooled_cache.shape[1:]
    num_seqs = kv_lens.shape[0]
    expected = (
        num_pages,
        page_size // kpool // _TOKENS_PER_ROW,
        _TOKENS_PER_ROW,
        pooled_record_bytes(d),
    )
    if pooled_cache.shape != expected:
        raise ValueError(
            f"pooled cache has shape {pooled_cache.shape}; the index-key layout "
            f"is {expected}"
        )
    if page_size % (kpool * _TOKENS_PER_ROW) != 0:
        raise ValueError(f"page_size must be a multiple of {kpool * _TOKENS_PER_ROW}")

    req, pos, valid = _token_rows(kv_lens, cu_q_lens, distribution, num_tokens)
    owned = valid
    if dcp_size > 1:
        owned = valid & (((pos // page_size) % dcp_size) == dcp_rank)
    loc = dict(
        page_indices=page_indices,
        num_seqs=num_seqs,
        page_size=page_size,
        num_pages=num_pages,
        dcp_size=dcp_size,
    )

    raw_loc = dict(
        raw_page_base=raw_page_base,
        raw_ring_pages_cnt=raw_ring_pages_cnt,
        loc=loc,
        num_raw=num_raw,
    )
    # 1. Raw key | gate records of this step's tokens.
    page, slot = _raw_page_slot(req, pos, valid=owned, **raw_loc)
    raw = jnp.concatenate([key, gate], axis=-1).astype(raw_cache.dtype)
    # Runs: a page per page_size tokens and two partial pages per request.
    max_runs = num_tokens // page_size + 2 * num_seqs
    if _should_use_page_write(
        num_tokens, num_seqs, num_raw, page_size, raw_cache.shape[2]
    ):
        raw_cache = _write_raw_pages(raw_cache, raw, req, page, slot, owned, max_runs)
    else:
        raw_cache = raw_cache.at[page, slot].set(raw, mode="drop")

    # 2. Compress the pools this step closes, reading the cache just written.
    fused = (
        kpool == 4
        and d == 128
        and supports_page_size(page_size)
        and raw_cache.dtype == jnp.bfloat16
    )
    if fused:
        # Keep the native cache layout through the update. A generic scatter
        # can introduce full-pool layout conversions even for a few new pools.
        pooled_cache = compress_and_store(
            raw_cache,
            pooled_cache,
            ape,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            num_tokens,
            max_query_length=max_query_length,
            raw_page_base=raw_page_base,
            raw_ring_pages_cnt=raw_ring_pages_cnt,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
    else:
        # Logged at trace time, once per compiled shape.
        logger.warning(
            "kpool indexer: kpool=%d, head_dim=%d, page_size=%d, raw dtype=%s has "
            "no fused pooling kernel; using the generic scatter, which can copy "
            "the whole pooled cache per step.",
            kpool,
            d,
            page_size,
            raw_cache.dtype,
        )
        closing = owned & (pos % kpool == kpool - 1)
        first = pos - (kpool - 1)
        member = first[:, None] + jnp.arange(kpool, dtype=jnp.int32)[None, :]
        m_page, m_slot = _raw_page_slot(
            jnp.broadcast_to(req[:, None], member.shape),
            jnp.maximum(member, 0),
            valid=jnp.broadcast_to(closing[:, None], member.shape),
            **raw_loc,
        )
        rows = raw_cache[jnp.minimum(m_page, num_raw - 1), m_slot]  # [T, kpool, 2d]
        pooled = compress_pools(rows[..., :d], rows[..., d:], ape)
        records = _pool_records(pooled, record_bytes)
        p_page, p_slot = _page_slot(req, jnp.maximum(first, 0), valid=closing, **loc)
        record = p_slot // kpool
        pooled_cache = pooled_cache.at[
            p_page, record // tokens_per_row, record % tokens_per_row
        ].set(records, mode="drop")

    return raw_cache, pooled_cache


def _window_kwargs(row_start, row_count: int, decode_query_size: int) -> dict:
    """streamindex_topk's token-split window arguments, or none unsplit.

    A window of verify or draft-extend rows (decode_query_size > 1) holds whole
    requests, not whole 4-request blocks, so its decode pass takes one request
    per block (attention_pallas_mla_sparse._verify_split_rows).
    """
    if not row_count:
        return {}
    window = dict(row_start=row_start.reshape(()), row_count=row_count)
    if decode_query_size > 1:
        window["decode_req_batch_size"] = 1
    return window


def _kv_block_pages(pool_page_size: int) -> tuple[int, int]:
    """Pages per KV block of streamindex_topk's (mixed and tail, decode) passes."""
    block_pages = max(1, _NUM_POOLS_PER_BLOCK // pool_page_size)
    if not tpu_envs.SGLANG_TPU_GLM_FLASH_PAGE_TABLE_HBM.get():
        return block_pages, block_pages
    return block_pages, max(block_pages, _NUM_DECODE_POOLS_PER_BLOCK // pool_page_size)


def _pick_pools(
    query: jax.Array,
    head_weights: jax.Array,
    pooled_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    weight_scale: float,
    n_pick: int,
    kpool: int,
    decode_query_size: int,
    row_start: jax.Array | None,
    row_count: int,
    return_scores: bool = False,
    decode_req_batch_size: int | None = None,
):
    """streamindex_topk over the pooled cache: each query row's best ``n_pick``
    closed pools, ascending, then -1 (and their f32 score bits with
    ``return_scores``)."""
    num_tokens = query.shape[0]
    pool_page_size = pooled_cache.shape[1] * pooled_cache.shape[2]
    num_seqs = kv_lens.shape[0]
    # Score each query against its request's closed pools and keep the best
    # n_pick. The pooled cache is paged like the raw cache with
    # page_size // kpool pools per page, so the kernel reads the request's own
    # page table. Pad each row to whole kernel blocks so no block reads past it;
    # page 0 is never a real page and kv_lens masks the padding.
    pages_per_seq = page_indices.shape[0] // num_seqs
    page_table_in_hbm = tpu_envs.SGLANG_TPU_GLM_FLASH_PAGE_TABLE_HBM.get()
    block_pages, decode_block_pages = _kv_block_pages(pool_page_size)
    pool_pages = _align(pages_per_seq, decode_block_pages)
    pool_page_indices = jnp.pad(
        page_indices.reshape(num_seqs, pages_per_seq),
        ((0, 0), (0, pool_pages - pages_per_seq)),
    ).reshape(-1)
    # Upstream rotates the bf16 query (rotate_activation) before quantizing.
    query = hadamard_rotate(query).astype(jnp.bfloat16)
    q_fp8, q_scale, _ = quantize_ue8m0(query)
    w = head_weights.astype(jnp.float32) * q_scale[..., 0] * weight_scale  # [T, H]
    # A token split window scores few rows; the kernel takes no row chunks
    # with a window.
    chunked = (
        not row_count
        and num_tokens > _CHUNK_TOKENS
        and num_tokens % _CHUNK_TOKENS == 0
        and num_tokens * pool_pages * pool_page_size * 4 > _MAX_UNCHUNKED_SCORE_BYTES
    )
    # causal_offset = kpool - 1: a query at pos sees pools < (pos + 1) // kpool,
    # the ones closed at or before it.
    return streamindex_topk(
        q_fp8,
        w,
        pooled_cache,
        kv_lens,
        pool_page_indices,
        cu_q_lens,
        distribution,
        k=n_pick,
        compression_ratio=kpool,
        causal_offset=kpool - 1,
        num_kv_pages_per_block=(decode_block_pages, block_pages, block_pages),
        num_queries_per_block=_NUM_QUERIES_PER_BLOCK,
        decode_query_size=decode_query_size,
        enable_early_exit=False,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        # GLM-5.3-Flash only; the DeepSeek-V4.1 indexer keeps the prefetched table.
        page_table_in_hbm=page_table_in_hbm,
        chunk_tokens=_CHUNK_TOKENS if chunked else None,
        overlap_chunks=False,
        return_scores=return_scores,
        **_window_kwargs(row_start, row_count, decode_query_size),
        **(
            {}
            if decode_req_batch_size is None
            else {"decode_req_batch_size": decode_req_batch_size}
        ),
    )


def kpool_score_step(
    query: jax.Array,  # bf16[num_tokens, n_heads, d]; wq_b(q_lora), not rotated
    head_weights: jax.Array,  # f32[num_tokens, n_heads]; weights_proj(x)
    pooled_cache: jax.Array,  # u8[num_pages, page_size // kpool // 4, 4, record_bytes]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    *,
    weight_scale: float,
    topk: int,
    kpool: int,
    out_width: int = 0,
    decode_query_size: int = 1,
    row_start: jax.Array | None = None,  # i32[1]; first scored row (token split)
    row_count: int = 0,
) -> jax.Array:
    """Score queries against an already-populated unsharded ``pooled_cache``
    and return expanded token rows (or picked pools when ``row_count > 0``)."""
    if topk % kpool != 0:
        raise ValueError(f"topk ({topk}) must be a multiple of kpool ({kpool})")
    _, pos, valid = _token_rows(kv_lens, cu_q_lens, distribution, query.shape[0])
    picked = _pick_pools(
        query,
        head_weights,
        pooled_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        weight_scale=weight_scale,
        n_pick=topk // kpool,
        kpool=kpool,
        decode_query_size=decode_query_size,
        row_start=row_start,
        row_count=row_count,
    )  # i32[T or row_count, n_pick], chosen pools first, then -1
    if row_count:
        return picked
    return expand_picked(
        picked, pos, valid, topk=topk, kpool=kpool, out_width=out_width
    )


def context_split_granularity(
    page_size: int, kpool: int, decode_query_size: int, num_ranks: int
) -> tuple[int, int]:
    """(block_pages, margin_pages) of ``context_split_bounds`` for the pooled
    indexer: slices are cut at the decode pass's KV blocks, since a slice costs
    its request one kernel step per block, whole or not. Rows see the pools of
    their last ``decode_query_size - 1`` tokens past a slice that ends inside
    its request (``kpool_score_context_slice``); when those close a pool, a cut
    one page short of a block boundary keeps it in the slice's last block."""
    _, block_pages = _kv_block_pages(page_size // kpool)
    margin_pages = 1 if (decode_query_size - 1) // kpool else 0
    # The margin only balances the ranks: without room for one per cut, none.
    if margin_pages * (num_ranks - 1) >= block_pages:
        margin_pages = 0
    return block_pages, margin_pages


def context_split_bounds(
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    *,
    num_ranks: int,
    page_size: int,
    block_pages: int,
    margin_pages: int,
) -> jax.Array:  # i32[num_ranks + 1, max_num_seqs]
    """Page boundaries of the ranks' slices of every request: rank ``r`` scores
    pages ``[bounds[r, i], bounds[r + 1, i])`` of request ``i``.

    The real requests' pages, in blocks of ``block_pages`` from each request's
    start (its last block partial), are laid end to end in request order and
    cut into ``num_ranks`` runs of equal block counts, so every rank scores
    about as many blocks as any other however the context is spread over the
    requests. The ``j``-th cut inside a request falls ``j * margin_pages``
    pages short of its block boundary, so a slice that ends inside its request
    is a whole number of blocks less ``margin_pages``. A rank's run covers
    consecutive requests, so rank ``r``'s slice of request ``i`` is the only
    one at slot ``i + r`` (context_split_slot_ranges).
    """
    if margin_pages * (num_ranks - 1) >= block_pages:
        raise ValueError(f"{num_ranks - 1} cuts of {margin_pages} pages fill a block")
    num_seqs = kv_lens.shape[0]
    live = jnp.arange(num_seqs) < distribution[2]
    pages = jnp.where(live, -(-kv_lens // page_size), 0).astype(jnp.int32)
    blocks = -(-pages // block_pages)
    block_ends = jnp.cumsum(blocks)
    block_starts = block_ends - blocks
    ranks = jnp.arange(num_ranks + 1, dtype=jnp.int32)
    cuts = (ranks * block_ends[-1] + num_ranks - 1) // num_ranks  # [R + 1], blocks
    rel = cuts[:, None] - block_starts[None, :]  # [R + 1, S], blocks into request
    inside = (rel > 0) & (rel < blocks[None, :])
    # Ranks that share a cut (fewer blocks than ranks) share its margin too.
    new_cut = jnp.concatenate([jnp.ones((1,), bool), cuts[1:] != cuts[:-1]])
    nth = jnp.cumsum(inside & new_cut[:, None], axis=0)
    bounds = jnp.where(
        inside,
        rel * block_pages - margin_pages * nth,
        jnp.where(rel >= blocks[None, :], pages[None, :], 0),
    )
    return bounds.astype(jnp.int32)


def context_split_slot_ranges(
    bounds: jax.Array,  # i32[num_ranks + 1, max_num_seqs]; context_split_bounds
) -> jax.Array:  # i32[2, num_ranks]
    """The slots of the packed candidates each rank's
    ``kpool_score_context_slice`` output fills (slot ``i + r`` for rank ``r``'s
    slice of request ``i``): its first slot, then its slot count (0 for none).
    A rank's run covers consecutive requests and the next rank's run starts at
    or after its last one, so the ranges of two ranks never overlap."""
    num_ranks, num_seqs = bounds.shape[0] - 1, bounds.shape[1]
    covered = bounds[1:] > bounds[:-1]  # [R, S]
    seq = jnp.arange(num_seqs, dtype=jnp.int32)[None, :]
    first = jnp.min(jnp.where(covered, seq, num_seqs), axis=1)
    last = jnp.max(jnp.where(covered, seq, -1), axis=1)
    count = jnp.maximum(last - first + 1, 0)
    start = jnp.where(count > 0, first + jnp.arange(num_ranks, dtype=jnp.int32), 0)
    return jnp.stack([start, count]).astype(jnp.int32)


def kpool_score_context_slice(
    query: jax.Array,  # bf16[num_tokens, n_heads, d]; wq_b(q_lora), not rotated
    head_weights: jax.Array,  # f32[num_tokens, n_heads]
    pooled_cache: jax.Array,  # u8[num_pages, page_size // kpool // 4, 4, record_bytes]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    bounds: jax.Array,  # i32[num_ranks + 1, max_num_seqs]; context_split_bounds
    rank: jax.Array,  # i32[1]
    *,
    weight_scale: float,
    topk: int,
    kpool: int,
    decode_query_size: int,
) -> jax.Array:  # i32[max_num_seqs + num_ranks - 1, decode_query_size, 2, n_pick]
    """Every verify row's best ``topk // kpool`` pools among this rank's slice
    of its request (``bounds``), packed for ``kpool_merge_context_slices``.

    The slice is scored as a request of its own: its page-table row starts at
    the slice, and its length is the request's (rows keep their causal limit)
    or, for a slice that ends before the rows' closed pools do, the slice plus
    ``decode_query_size - 1`` tokens (every row sees the whole slice). Pools the
    rows then see past the slice's end belong to the next rank and are
    dropped; the slice's own best pools are still all picked, since a pool
    past the end only ever displaces a pool that ranks below it.

    Rows come ``decode_query_size`` per request (verify, draft extend). Slot
    ``i + rank`` of the output holds this rank's slice of request ``i``: pool
    ids + 1 (0 for none) and their f32 score bits; every other slot is 0, so
    an all-reduce (sum) of the ranks' outputs holds every slice, and so does
    a gather of each rank's slots from it (context_split_slot_ranges).
    """
    num_tokens = query.shape[0]
    num_seqs = kv_lens.shape[0]
    num_ranks = bounds.shape[0] - 1
    dqs = decode_query_size
    if num_tokens != num_seqs * dqs:
        raise ValueError(
            f"context split needs {dqs} rows per request slot, got {num_tokens}"
            f" rows for {num_seqs} slots"
        )
    if topk % kpool != 0:
        raise ValueError(f"topk ({topk}) must be a multiple of kpool ({kpool})")
    n_pick = topk // kpool
    pool_page_size = pooled_cache.shape[1] * pooled_cache.shape[2]
    page_size = pool_page_size * kpool
    lo_hi = jax.lax.dynamic_slice_in_dim(bounds, rank.reshape(()), 2, axis=0)
    lo, hi = lo_hi[0], lo_hi[1]
    live = jnp.arange(num_seqs) < distribution[2]
    local_lens = jnp.where(
        hi > lo,
        jnp.minimum(kv_lens - lo * page_size, (hi - lo) * page_size + dqs - 1),
        dqs - 1,
    )
    local_lens = jnp.where(live, local_lens, kv_lens)
    # Each row of the table shifted to its slice: static rows, one dynamic
    # slice each (an XLA gather here may be offloaded to the SparseCore).
    pages_per_seq = page_indices.shape[0] // num_seqs
    table = jnp.pad(
        page_indices.reshape(num_seqs, pages_per_seq), ((0, 0), (0, pages_per_seq))
    )
    local_table = jnp.stack(
        [
            jax.lax.dynamic_slice_in_dim(table[i], lo[i], pages_per_seq)
            for i in range(num_seqs)
        ]
    ).reshape(-1)
    picked, scores = _pick_pools(
        query,
        head_weights,
        pooled_cache,
        local_lens,
        local_table,
        cu_q_lens,
        distribution,
        weight_scale=weight_scale,
        n_pick=n_pick,
        kpool=kpool,
        decode_query_size=dqs,
        row_start=None,
        row_count=0,
        return_scores=True,
        # One request per decode block: a rank's slices sit in few requests,
        # and a block of 4 requests costs its longest member's steps for all 4.
        decode_req_batch_size=1,
    )  # i32[T, n_pick] slice-relative pools, ascending, then -1
    slice_pools = jnp.repeat((hi - lo) * pool_page_size, dqs)[:, None]
    first_pool = jnp.repeat(lo * pool_page_size, dqs)[:, None]
    keep = (picked >= 0) & (picked < slice_pools)
    ids = jnp.where(keep, picked + first_pool + 1, 0)
    scores = jnp.where(keep, scores, jnp.int32(_BITS_NEG_INF))
    block = jnp.stack([ids, scores], axis=1).reshape(num_seqs, dqs, 2, n_pick)
    block = jnp.where((hi > lo)[:, None, None, None], block, 0)
    packed = jnp.zeros((num_seqs + num_ranks - 1, dqs, 2, n_pick), jnp.int32)
    return jax.lax.dynamic_update_slice(packed, block, (rank.reshape(()), 0, 0, 0))


def kpool_merge_context_slices(
    packed: jax.Array,  # i32[max_num_seqs + num_ranks - 1, dqs, 2, n_pick]; gathered
    bounds: jax.Array,  # i32[num_ranks + 1, max_num_seqs]
    kv_lens: jax.Array,  # i32[max_num_seqs]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    topk: int,
    kpool: int,
    out_width: int = 0,
) -> jax.Array:  # i32[num_tokens, max(out_width, topk + kpool - 1)]
    """The token rows of an unsplit ``kpool_score_step`` from the ranks'
    ``kpool_score_context_slice`` outputs, summed or gathered rank by rank
    (context_split_slot_ranges): only the slots of covered slices are read.

    Each row's candidates are laid out rank after rank, and the ranks' slices
    of a request follow its pages in order, so candidate columns ascend with
    the pool id. The SparseCore top-k takes the best ``topk // kpool`` of them,
    ties to the lowest column, in column order: the pools, and their order,
    that the unsplit call's top-k over the whole row picks, and emits their
    pool ids itself (sparsecore_topk_values), with no XLA gather.
    """
    from sglang_tpu.dsv4.sparsecore_topk import sparsecore_topk_values

    num_seqs = kv_lens.shape[0]
    num_ranks = bounds.shape[0] - 1
    _, dqs, _, n_pick = packed.shape
    num_tokens = num_seqs * dqs
    # [S, R, dqs, 2, n_pick]: slot i + r of every request i.
    win = jnp.stack([packed[i : i + num_ranks] for i in range(num_seqs)])
    covered = (bounds[1:] > bounds[:-1]).T[:, :, None, None]  # [S, R, 1, 1]
    ids = win[:, :, :, 0] - 1
    ok = covered & (ids >= 0)
    ids = jnp.where(ok, ids, -1).transpose(0, 2, 1, 3)
    scores = jnp.where(ok, win[:, :, :, 1], jnp.int32(_BITS_NEG_INF))
    scores = scores.transpose(0, 2, 1, 3)
    width = num_ranks * n_pick
    picked = sparsecore_topk_values(
        scores.reshape(num_tokens, width), ids.reshape(num_tokens, width), n_pick
    )
    _, pos, valid = _token_rows(kv_lens, cu_q_lens, distribution, num_tokens)
    return expand_picked(
        picked, pos, valid, topk=topk, kpool=kpool, out_width=out_width
    )


def kpool_indexer_step(
    query: jax.Array,  # bf16[num_tokens, n_heads, d]; wq_b(q_lora), not rotated
    key: jax.Array,  # bf16[num_tokens, d]; k_norm(wk(x)), not rotated
    gate: jax.Array,  # bf16[num_tokens, d]; compress_gate(x)
    head_weights: jax.Array,  # f32[num_tokens, n_heads]; weights_proj(x)
    ape: jax.Array,  # f32[kpool, d]
    raw_cache: jax.Array,  # bf16[num_pages, page_size, 2 * d]: key | gate
    pooled_cache: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    *,
    weight_scale: float,
    topk: int,
    kpool: int,
    out_width: int = 0,
    decode_query_size: int = 1,
    max_query_length: int | None = None,
    row_start: jax.Array | None = None,  # i32[1]; first scored row (token split)
    row_count: int = 0,
    raw_page_base: jax.Array | None = None,  # i32[max_num_seqs]; raw ring only
    raw_ring_pages_cnt: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Returns (topk_indices i32[num_tokens, max(out_width, topk + kpool - 1)],
    raw_cache, pooled_cache). Rows list sequence-relative token positions: the
    selected pools' tokens, then the tail, then -1.

    ``row_count`` > 0 (with ``row_start``) is the DSA indexer token split
    (attention_pallas_mla_sparse.py): every token's raw key is stored and
    every closing pool compressed, as without it, but only query rows
    ``[row_start, row_start + row_count)`` are scored, and the first output is
    those rows' picked pools, ``i32[row_count, topk // kpool]`` (chosen pools
    first, then -1; rows past the batch are all -1), not token rows. The caller
    puts the ranks' slices together and expands them with
    ``kpool_expand_rows``; each row then equals the same row of an unsplit call.
    """
    if topk % kpool != 0:
        raise ValueError(f"topk ({topk}) must be a multiple of kpool ({kpool})")
    raw_cache, pooled_cache = store_pooled_keys(
        key,
        gate,
        ape,
        raw_cache,
        pooled_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        kpool=kpool,
        max_query_length=max_query_length,
        raw_page_base=raw_page_base,
        raw_ring_pages_cnt=raw_ring_pages_cnt,
    )
    out = kpool_score_step(
        query,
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
    )
    return out, raw_cache, pooled_cache


def kpool_indexer_context_slice(
    query: jax.Array,  # bf16[num_tokens, n_heads, d]; not rotated
    key: jax.Array,  # bf16[num_tokens, d]
    gate: jax.Array,  # bf16[num_tokens, d]
    head_weights: jax.Array,  # f32[num_tokens, n_heads]
    ape: jax.Array,  # f32[kpool, d]
    raw_cache: jax.Array,  # bf16[num_pages, page_size, 2 * d]: key | gate
    pooled_cache: jax.Array,  # u8[num_pages, page_size // 4, 4, record_bytes]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    bounds: jax.Array,  # i32[num_ranks + 1, max_num_seqs]; context_split_bounds
    rank: jax.Array,  # i32[1]
    *,
    weight_scale: float,
    topk: int,
    kpool: int,
    decode_query_size: int,
    max_query_length: int | None = None,
    raw_page_base: jax.Array | None = None,
    raw_ring_pages_cnt: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``kpool_indexer_step`` under the context split: store every token's raw
    key and close every pool, then score this rank's slices
    (``kpool_score_context_slice``). Returns (packed, raw_cache, pooled_cache)."""
    raw_cache, pooled_cache = store_pooled_keys(
        key,
        gate,
        ape,
        raw_cache,
        pooled_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        kpool=kpool,
        max_query_length=max_query_length,
        raw_page_base=raw_page_base,
        raw_ring_pages_cnt=raw_ring_pages_cnt,
    )
    packed = kpool_score_context_slice(
        query,
        head_weights,
        pooled_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        bounds,
        rank,
        weight_scale=weight_scale,
        topk=topk,
        kpool=kpool,
        decode_query_size=decode_query_size,
    )
    return packed, raw_cache, pooled_cache


def expand_picked(
    picked: jax.Array,  # i32[num_tokens, topk // kpool]; chosen pools, then -1
    pos: jax.Array,  # i32[num_tokens]; each token's position in its sequence
    valid: jax.Array,  # bool[num_tokens]; real tokens
    *,
    topk: int,
    kpool: int,
    out_width: int = 0,
) -> jax.Array:
    """Token rows from picked pools: each pool's ``kpool`` tokens, then the
    open pool's tokens (the tail), then -1. ``i32[num_tokens, width]``."""
    num_tokens, n_pick = picked.shape
    pool_len = (pos + 1) // kpool
    picked_ok = picked >= 0
    tokens = picked[:, :, None] * kpool + jnp.arange(kpool, dtype=jnp.int32)
    tokens = jnp.where(picked_ok[:, :, None], tokens, -1).reshape(num_tokens, -1)

    # Tail: the open pool's tokens, right after the selected history.
    hist_len = jnp.minimum(pool_len, n_pick) * kpool
    tail_count = (pos + 1) % kpool
    width = max(out_width, topk + kpool - 1)
    col = jnp.arange(width, dtype=jnp.int32)[None, :]
    tail_off = col - hist_len[:, None]
    tail = jnp.where(
        (tail_off >= 0) & (tail_off < tail_count[:, None]),
        pool_len[:, None] * kpool + tail_off,
        -1,
    )
    hist = jnp.pad(tokens, ((0, 0), (0, width - topk)), constant_values=-1)
    out = jnp.where(col < hist_len[:, None], hist, tail)
    return jnp.where(valid[:, None], out, -1).astype(jnp.int32)


def kpool_expand_rows(
    picked: jax.Array,  # i32[num_tokens, topk // kpool], all ranks' slices
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    *,
    topk: int,
    kpool: int,
    out_width: int = 0,
    row_start: jax.Array | None = None,  # i32[1]; batch row of picked's row 0
) -> jax.Array:
    """The token rows of ``kpool_indexer_step`` from the pools its token split
    picked, put together over the ranks (``row_count``).

    With ``row_start``, ``picked`` is one rank's slice (rows ``[row_start,
    row_start + len(picked))`` of the batch, as the split op returned them),
    and so are the rows returned (DSA attention token split)."""
    _, pos, valid = _token_rows(
        kv_lens, cu_q_lens, distribution, picked.shape[0], row_start=row_start
    )
    return expand_picked(
        picked, pos, valid, topk=topk, kpool=kpool, out_width=out_width
    )
