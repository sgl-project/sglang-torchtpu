# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA attention with the cache write fused in.

On each forward pass, an attention layer does two things:

1. Store this step's new tokens in the layer's KV cache.
2. Attend, for each query token, over the keys the DSA indexer picked for it.

The sparse MLA kernels (``mla_sparse``) have a separate call for each of the
two. This module fuses them into one JAX function, which the attention op
runs.

The kernels keep a layer's cache in two buffers of raw FP8 bytes:

* NoPE, ``uint8[num_pages, page_size, 4, 128]``: 512 bytes per token.
* RoPE, ``uint8[num_pages, page_size // 4, 4, 128]``: 64 bytes per token,
  padded to 128.

``TpuSplitMLATokenToKVPool`` allocates them. The kernels call this the
TensorCore layout; it keeps all of a token's bytes together.
TODO(sglang-torchtpu#1072): measure the kernels' other layout (SparseCore),
which is meant to gather keys faster.
"""

import jax
import jax.numpy as jnp

from sglang_tpu.attention.pallas.mla_sparse import kv_cache_utils
from sglang_tpu.attention.pallas.mla_sparse.kernel import (
    DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    TENSORCORE_CACHE_LAYOUT,
    prepare_q_inputs,
    sparse_ragged_paged_attention,
)
from sglang_tpu.attention.pallas.mla_sparse.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from sglang_tpu.attention.pallas.mla_sparse_qblock import (
    MIN_QUERY_BLOCK,
    QUERY_BLOCK,
    sparse_mla_prefill_qblock,
    vmem_limit_bytes,
    vmem_required_by_sparse_mla,
)
from sglang_tpu.attention.pallas.mla_sparse_qblock_tokens import (
    sparse_mla_prefill_qblock_tokens,
)
from sglang_tpu.envs import envs

# Query tokens per sparse-attention gather chunk under the q-block opt-in. The
# kernel unrolls its chunk loop at trace time, one SparseCore gather program per
# chunk; its default (64) builds 128 per layer at an 8192-token prefill, 256
# builds 32. Each chunk's gather intermediate grows with it (4x at 256), so
# models that do not opt in keep the default.
QBLOCK_GATHER_CHUNK_TOKENS = 256
# With qblock_kpool set, batches of at least this many rows take the
# query-blocked kernel. Only prefill ops set it: the caller keeps decode,
# verify and draft extend on an op without it.
QBLOCK_MIN_TOKENS = 512
# ... and only up to this many pages per request: the kernel builds its page
# membership over every (block, page, query, selected pool), so that setup
# grows with the context. Measured at 80 pages (10k context); longer contexts
# keep the per-query kernel until measured.
QBLOCK_MAX_PAGES_PER_SEQ = 128
# Query blocks the query-blocked kernel may take, largest first: its default
# and its smallest. Its VMEM grows with num_heads * query_block, so the op
# takes the largest whose VMEM estimate fits
# (mla_sparse_qblock.vmem_required_by_sparse_mla).
QBLOCK_QUERY_BLOCKS = (QUERY_BLOCK, MIN_QUERY_BLOCK)
# Plain DSA (token top-k rows, sparse_mla_prefill_fused_tokens): the bitmap
# setup grows only with the bitmap width, so the bound is the attention itself.
# A block of 256 queries with 2048 picks each touches nearly every page of the
# context: its work grows with the context while the per-query kernel's does
# not. 256 pages (32k tokens) is a conservative cut; 73 pages (9k) measured.
QBLOCK_TOKENS_MAX_PAGES_PER_SEQ = 256

# The sparse kernels only support these two sizes.
NOPE_DIM = 512
ROPE_DIM = 64


def qblock_query_block(
    num_heads: int,
    *,
    q_width: int,
    page_size: int,
    pages_per_seq: int,
    dtype: jnp.dtype,
) -> int | None:
    """Queries per block of the query-blocked kernel for ``num_heads`` heads
    per chip: the largest choice that fits in VMEM, or None if none fits."""
    limit = vmem_limit_bytes()
    return next(
        (
            qb
            for qb in QBLOCK_QUERY_BLOCKS
            if vmem_required_by_sparse_mla(
                num_heads,
                qb,
                q_width=q_width,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                dtype=dtype,
            )
            <= limit
        ),
        None,
    )


def _split_specs(
    num_pages: int, page_size: int
) -> tuple[SparseMLAKVCacheSpec, SparseMLAKVCacheSpec]:
    """Describe one layer's NoPE and RoPE buffers.

    A spec gives a buffer's shape and dtype. The kernels' cache writer checks
    the buffers it is given against these specs.
    """
    return (
        SparseMLAKVCacheSpec.create(
            KVCacheType.NOPE, KVCacheLayout.TENSORCORE, num_pages, page_size, NOPE_DIM
        ),
        SparseMLAKVCacheSpec.create(
            KVCacheType.ROPE, KVCacheLayout.TENSORCORE, num_pages, page_size, ROPE_DIM
        ),
    )


def _store_step(
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    write_rope: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Store this step's tokens in the layer's two cache buffers.

    ``write_rope=False`` leaves the rope buffer untouched (see
    ``update_sparse_mla_kv_cache``).
    """
    # The pool allocates the buffers without importing the kernels. The writer
    # below checks them against these specs, so a buffer with the wrong shape
    # or dtype fails here instead of being written with a wrong layout.
    num_pages, page_size = cache_nope.shape[:2]
    nope_spec, rope_spec = _split_specs(num_pages, page_size)
    # A batch is padded to a fixed number of rows. A padded row still carries
    # one query token, but it is not a real request, so its token must not be
    # stored. distribution[2] is the number of real requests; clipping
    # cu_q_lens there makes the writer skip every token after them.
    active_cu_q_lens = jnp.minimum(cu_q_lens, cu_q_lens[distribution[2]])
    return kv_cache_utils.update_sparse_mla_kv_cache(
        cache_nope,
        cache_rope,
        new_kv_c,
        new_k_pe,
        kv_lens,
        page_indices,
        active_cu_q_lens,
        nope_spec=nope_spec,
        rope_spec=rope_spec,
        write_rope=write_rope,
    )


_BLOCK_UNION_MIN_TOKENS = 256


def _block_union_plan(
    rows, page_indices, cu_q_lens, distribution, *, page_size, heads: int
):
    """mla_sparse/block_union.py's plan for these rows, or None."""
    from sglang_tpu.attention.pallas.mla_sparse import block_union

    num_tokens, topk = rows.shape
    pages_per_seq = page_indices.shape[0] // (cu_q_lens.shape[0] - 1)
    if (
        num_tokens < _BLOCK_UNION_MIN_TOKENS
        or block_union._resolve_fp8(3, heads) != 3
        or not block_union.union_supported(num_tokens, pages_per_seq * page_size, topk)
    ):
        return None
    return block_union.union_plan(
        rows,
        page_indices,
        cu_q_lens,
        distribution,
        page_size=page_size,
        mean_pieces=block_union.mean_pieces(),
        mem_strided=True,
        tile_rows=True,
        split_slot=envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_SLOT.get(),
    )


def _union_split() -> tuple:
    return (0.08, 0.25, 0.55)


def _plan_ranges(plan, *, heads: int, num_tokens: int):
    from sglang_tpu.attention.pallas.mla_sparse import block_union

    if plan is None:
        return None
    return block_union.plan_split_ranges(
        plan, heads=heads, num_tokens=num_tokens, split=_union_split()
    )


def _attend_rows(
    q,
    nope,
    rope,
    rows,
    page_indices,
    cu_q_lens,
    distribution,
    plan,
    *,
    sm_scale,
    k_scale,
    chunk,
    return_lse,
    ranges=None,
    head_major=False,
):
    from sglang_tpu.attention.pallas.mla_sparse import block_union

    num_tokens, heads = (q.shape[1], q.shape[0]) if head_major else q.shape[:2]
    if ranges is None:
        ranges = _plan_ranges(plan, heads=heads, num_tokens=num_tokens)

    def per_query():
        res = sparse_ragged_paged_attention(
            jnp.swapaxes(q, 0, 1) if head_major else q,
            nope,
            rope,
            rows,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
            cache_layout=TENSORCORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=chunk,
            return_lse=return_lse,
        )
        out = (res[0] if return_lse else res)[..., :NOPE_DIM]
        if head_major:
            out = jnp.swapaxes(out, 0, 1)
        return (out, res[1]) if return_lse else out

    if plan is None:
        return per_query()
    ok, *rest = plan
    first_keys = None
    if ranges is not None:
        first_keys = block_union.first_range_keys(nope, rope, ranges, ok)

    def union():
        return block_union.union_attention(
            q if head_major else prepare_q_inputs(q),
            nope,
            rope,
            tuple(rest),
            sm_scale=sm_scale,
            k_scale=k_scale,
            return_lse=return_lse,
            paired=True,
            row_halves=True,
            fp8=3,
            live_grid=True,
            split=_union_split(),
            ranges=ranges,
            lse_dense=True,
            head_major=head_major,
            first_keys=first_keys,
        )

    return jax.lax.cond(ok, union, per_query)


def _heads_fused(
    q,
    q_pe,
    new_kv_c,
    new_k_pe,
    cache_nope,
    cache_rope,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    topk_indices,
    *,
    sm_scale,
    k_scale,
    qblock_kpool,
    gather_chunk_tokens,
    zero_rope,
):
    num_tokens = q.shape[1]
    plan = None
    if not (zero_rope or qblock_kpool):
        plan = _block_union_plan(
            topk_indices,
            page_indices,
            cu_q_lens,
            distribution,
            page_size=cache_nope.shape[1],
            heads=q.shape[0],
        )
    if plan is None:
        out, cache_nope, cache_rope = sparse_mla_attention_fused(
            jnp.swapaxes(q, 0, 1),
            q_pe,
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            topk_indices,
            sm_scale=sm_scale,
            k_scale=k_scale,
            qblock_kpool=qblock_kpool,
            gather_chunk_tokens=gather_chunk_tokens,
            zero_rope=zero_rope,
        )
        return jnp.swapaxes(out, 0, 1), cache_nope, cache_rope
    cache_nope, cache_rope = _store_step(
        cache_nope,
        cache_rope,
        new_kv_c,
        new_k_pe,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )
    out = _attend_rows(
        q,
        cache_nope,
        cache_rope,
        topk_indices,
        page_indices,
        cu_q_lens,
        distribution,
        plan,
        sm_scale=sm_scale,
        k_scale=k_scale,
        return_lse=False,
        chunk=min(gather_chunk_tokens, max(64, num_tokens)),
        head_major=True,
    )
    return out, cache_nope, cache_rope


def _kernel_query(ql_nope: jax.Array, q_pe: jax.Array) -> jax.Array:
    """Return ``ql_nope`` directly if already padded (query_prep), else concatenate."""
    if ql_nope.shape[-1] > NOPE_DIM:
        return ql_nope
    return jnp.concatenate([ql_nope, q_pe], axis=-1)


def sparse_mla_attention_fused(
    ql_nope: jax.Array,  # bf16[max_num_tokens, num_q_heads, 512]
    q_pe: jax.Array,  # bf16[max_num_tokens, num_q_heads, 64]
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[num_pages, page_size, 4, 128]
    cache_rope: jax.Array,  # u8[num_pages, page_size // 4, 4, 128]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    topk_indices: jax.Array,  # i32[max_num_tokens, index_topk], from the indexer
    *,
    sm_scale: float,
    k_scale: float,
    qblock_kpool: int = 0,
    gather_chunk_tokens: int = DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    zero_rope: bool = False,
    head_major: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run one step: store the new tokens in the cache, then attend.

    Each row of ``topk_indices`` lists the key positions one query token may
    attend to, counted from the start of its own sequence. The valid positions
    come first and the rest of the row is ``-1``.

    ``zero_rope`` is for a model without rope, whose rope lane (``q_pe`` and
    ``new_k_pe``) is identically zero. The rope cache is allocated zeroed, so
    the step neither writes nor reads it: the rope score term is 0 either way,
    and the output does not change.

    Returns ``(output, cache_nope, cache_rope)``: the attention output
    ``[max_num_tokens, num_q_heads, 512]`` and the two updated buffers.
    """
    if head_major:
        return _heads_fused(
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            topk_indices,
            sm_scale=sm_scale,
            k_scale=k_scale,
            qblock_kpool=qblock_kpool,
            gather_chunk_tokens=gather_chunk_tokens,
            zero_rope=zero_rope,
        )
    if new_kv_c.shape[-1] != NOPE_DIM or new_k_pe.shape[-1] != ROPE_DIM:
        raise ValueError(
            f"sparse MLA needs a {NOPE_DIM}-wide latent and a {ROPE_DIM}-wide rope, "
            f"got {new_kv_c.shape[-1]} and {new_k_pe.shape[-1]}."
        )
    cache_nope, cache_rope = _store_step(
        cache_nope,
        cache_rope,
        new_kv_c,
        new_k_pe,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        write_rope=not zero_rope,
    )

    pages_per_seq = page_indices.shape[0] // (cu_q_lens.shape[0] - 1)
    query_block = qblock_query_block(
        ql_nope.shape[1],
        q_width=ql_nope.shape[-1] + q_pe.shape[-1],
        page_size=cache_nope.shape[1],
        pages_per_seq=pages_per_seq,
        dtype=ql_nope.dtype,
    )
    if (
        qblock_kpool
        and query_block is not None
        and ql_nope.shape[0] >= QBLOCK_MIN_TOKENS
        and pages_per_seq <= QBLOCK_MAX_PAGES_PER_SEQ
        # One 32-bit selection word per page: page_size // kpool pools.
        and cache_nope.shape[1] // qblock_kpool == 32
        and topk_indices.shape[1] % qblock_kpool == 0
    ):
        # Rows from the pooled indexer (pool size qblock_kpool): one program per
        # block of queries reads the union of their pages once.
        out = sparse_mla_prefill_qblock(
            ql_nope,
            q_pe,
            cache_nope,
            cache_rope,
            topk_indices,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
            kpool=qblock_kpool,
            query_block=query_block,
            read_rope=not zero_rope,
        )
        return out, cache_nope, cache_rope

    # out: bf16[max_num_tokens, num_q_heads, 576].
    if not zero_rope:
        plan = _block_union_plan(
            topk_indices,
            page_indices,
            cu_q_lens,
            distribution,
            page_size=cache_nope.shape[1],
            heads=ql_nope.shape[1],
        )
        if plan is not None:
            out = _attend_rows(
                _kernel_query(ql_nope, q_pe),
                cache_nope,
                cache_rope,
                topk_indices,
                page_indices,
                cu_q_lens,
                distribution,
                plan,
                sm_scale=sm_scale,
                k_scale=k_scale,
                return_lse=False,
                chunk=min(gather_chunk_tokens, max(64, ql_nope.shape[0])),
            )
            return out, cache_nope, cache_rope
    out = sparse_ragged_paged_attention(
        _kernel_query(ql_nope, q_pe),
        cache_nope,
        cache_rope,
        topk_indices,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        cache_layout=TENSORCORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=min(
            gather_chunk_tokens, max(64, ql_nope.shape[0])
        ),
        gather_rope=not zero_rope,
    )
    # The kernel returns 512 NoPE + 64 RoPE values per head. Only the NoPE part
    # is the attention output.
    return out[..., :NOPE_DIM], cache_nope, cache_rope


def qblock_tokens_supported(
    num_tokens: int, pages_per_seq: int, page_size: int
) -> bool:
    """Whether sparse_mla_prefill_fused_tokens takes the query-blocked kernel."""
    return (
        num_tokens >= QBLOCK_MIN_TOKENS
        and num_tokens % 128 == 0
        and pages_per_seq <= QBLOCK_TOKENS_MAX_PAGES_PER_SEQ
        and page_size % 128 == 0
        and page_size & (page_size - 1) == 0
    )


def sparse_mla_prefill_window(
    ql_nope: jax.Array,  # bf16[window, all heads, 512]
    q_pe: jax.Array,  # bf16[window, all heads, 64]
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[num_pages, page_size, 4, 128]
    cache_rope: jax.Array,  # u8[num_pages, page_size // 4, 4, 128]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1], of the whole batch
    window_cu_q_lens: jax.Array,  # i32[max_num_seqs + 1], of the window
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    topk_indices: jax.Array,  # i32[window, index_topk], the window's rows
    *,
    sm_scale: float,
    k_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Store every token of the step, then attend one window of it.

    SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT: each attention-TP rank passes
    its window's queries for every head and the indexer rows it selected for
    them. ``window_cu_q_lens`` is ``clip(cu_q_lens - window_start, 0,
    window)``: each request keeps its slot, with its tokens inside the window.
    Each (token, head) then goes through the per-query path of
    ``sparse_mla_attention_fused`` as it does there: the same gathered cache
    rows, mask and softmax.

    Returns ``(output, cache_nope, cache_rope)``: ``[window, all heads, 512]``
    and the two updated buffers.
    """
    cache_nope, cache_rope = _store_step(
        cache_nope,
        cache_rope,
        new_kv_c,
        new_k_pe,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )
    q = _kernel_query(ql_nope, q_pe)
    plan = _block_union_plan(
        topk_indices,
        page_indices,
        window_cu_q_lens,
        distribution,
        page_size=cache_nope.shape[1],
        heads=ql_nope.shape[1],
    )
    chunk = min(DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE, max(64, ql_nope.shape[0]))
    out = _attend_rows(
        q,
        cache_nope,
        cache_rope,
        topk_indices,
        page_indices,
        window_cu_q_lens,
        distribution,
        plan,
        sm_scale=sm_scale,
        k_scale=k_scale,
        chunk=chunk,
        return_lse=False,
    )
    return out, cache_nope, cache_rope


def sparse_mla_prefill_fused_tokens(
    ql_nope: jax.Array,  # bf16[num_q_heads, max_num_tokens, 512], head-major
    q_pe: jax.Array,  # bf16[num_q_heads, max_num_tokens, 64], head-major
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[num_pages, page_size, 4, 128]
    cache_rope: jax.Array,  # u8[num_pages, page_size // 4, 4, 128]
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    topk_indices: jax.Array,  # i32[max_num_tokens, index_topk], from the indexer
    *,
    sm_scale: float,
    k_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_attention_fused`` for plain-DSA prefill, head-major queries.

    Rows are exact token top-k lists (``index_kpool == 1``). Batches of
    ``QBLOCK_MIN_TOKENS``+ tokens, a multiple of 128, with contexts up
    to ``QBLOCK_TOKENS_MAX_PAGES_PER_SEQ`` pages, take the query-blocked kernel
    (``mla_sparse_qblock_tokens``); the others the per-query kernel.

    Returns ``(output, cache_nope, cache_rope)`` with the output head-major,
    ``[num_q_heads, max_num_tokens, 512]``.
    """
    num_tokens = ql_nope.shape[1]
    page_size = cache_nope.shape[1]
    pages_per_seq = page_indices.shape[0] // (cu_q_lens.shape[0] - 1)
    if qblock_tokens_supported(num_tokens, pages_per_seq, page_size):
        cache_nope, cache_rope = _store_step(
            cache_nope,
            cache_rope,
            new_kv_c,
            new_k_pe,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
        )
        out = sparse_mla_prefill_qblock_tokens(
            ql_nope,
            q_pe,
            cache_nope,
            cache_rope,
            topk_indices,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
        )
        return out, cache_nope, cache_rope
    out, cache_nope, cache_rope = sparse_mla_attention_fused(
        ql_nope.transpose(1, 0, 2),
        q_pe.transpose(1, 0, 2),
        new_kv_c,
        new_k_pe,
        cache_nope,
        cache_rope,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        topk_indices,
        sm_scale=sm_scale,
        k_scale=k_scale,
    )
    return out.transpose(1, 0, 2), cache_nope, cache_rope


def merge_two_partials(
    out_a: jax.Array, lse_a: jax.Array, out_b: jax.Array, lse_b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """One softmax over two disjoint key sets from their normalized outputs and LSEs."""
    lse_max = jnp.maximum(lse_a, lse_b)[..., None]
    w_a = jnp.exp(lse_a[..., None] - lse_max)
    w_b = jnp.exp(lse_b[..., None] - lse_max)
    total = w_a + w_b
    out = (out_a.astype(jnp.float32) * w_a + out_b.astype(jnp.float32) * w_b) / total
    return out, (lse_max + jnp.log(total))[..., 0]


def merge_two_partials_lane_dense(
    out_a: jax.Array, lse_a: jax.Array, out_b: jax.Array, lse_b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """``merge_two_partials`` with lane-dense LSE weights behind a barrier."""
    lse_max = jnp.maximum(lse_a, lse_b)
    w_a = jnp.exp(lse_a - lse_max)
    w_b = jnp.exp(lse_b - lse_max)
    total = w_a + w_b
    w_a, w_b = jax.lax.optimization_barrier((w_a / total, w_b / total))
    out = (
        out_a.astype(jnp.float32) * w_a[..., None]
        + out_b.astype(jnp.float32) * w_b[..., None]
    )
    return out, lse_max + jnp.log(total)


def _merge_banks(prefix, current):
    (out_p, lse_p), (out_c, lse_c) = prefix, current
    out_p, lse_p, out_c, lse_c = jax.lax.optimization_barrier(
        (out_p, lse_p, out_c, lse_c)
    )
    return merge_two_partials_lane_dense(
        out_p[..., :NOPE_DIM], lse_p, out_c[..., :NOPE_DIM], lse_c
    )


def _lse_merge(out_a, lse_a, out_b, lse_b):
    return merge_two_partials(out_a, lse_a, out_b, lse_b)[0]


def _attend_lse(
    q, nope, rope, rows, page_indices, cu_q_lens, distribution, *, sm_scale, k_scale
):
    out, lse = sparse_ragged_paged_attention(
        q,
        nope,
        rope,
        rows,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        cache_layout=TENSORCORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=min(
            DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE, max(64, q.shape[0])
        ),
        return_lse=True,
    )
    return out[..., :NOPE_DIM], lse


def _tc_window_decode_merge(
    prefix,
    q,
    cache_nope,
    cache_rope,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    *,
    window: int,
    sm_scale: float,
    k_scale: float,
):
    out_p, lse_p = prefix
    num_tokens = q.shape[0]
    num_s = kv_lens.shape[0]
    pps = page_indices.shape[0] // num_s
    pages = page_indices.reshape(num_s, pps)
    active_cu = jnp.minimum(cu_q_lens, cu_q_lens[distribution[2]])
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq = jnp.minimum(
        jnp.searchsorted(active_cu[1:], tok, side="right").astype(jnp.int32),
        num_s - 1,
    )
    q_len = active_cu[seq + 1] - active_cu[seq]
    qpos = kv_lens[seq] - q_len + (tok - active_cu[seq])
    valid_tok = tok < active_cu[-1]

    p_hi = jnp.clip((kv_lens - 1) // 128, 0, pps - 1)
    p_mid = jnp.maximum(p_hi - 1, 0)
    p_lo = jnp.maximum(p_hi - 2, 0)
    s_idx = jnp.arange(num_s, dtype=jnp.int32)
    phys = jnp.stack(
        [pages[s_idx, p_lo], pages[s_idx, p_mid], pages[s_idx, p_hi]], axis=1
    )
    nope_u8 = cache_nope[phys]
    rope_u8 = cache_rope[phys]
    nope_k = (
        jax.lax.bitcast_convert_type(nope_u8, jnp.float8_e4m3fn)
        .reshape(num_s, 384, 512)
        .astype(jnp.bfloat16)
    )
    rope_k = (
        jax.lax.bitcast_convert_type(rope_u8, jnp.float8_e4m3fn)
        .reshape(num_s, 384, 128)[:, :, :64]
        .astype(jnp.bfloat16)
    )
    k = jnp.concatenate([nope_k, rope_k], axis=-1)
    k_seq = k[seq]
    p_hi_t = jnp.maximum((kv_lens[seq] - 1) // 128, 0)
    kpos = (p_hi_t[:, None] - 2) * 128 + jnp.arange(384, dtype=jnp.int32)[None, :]
    in_req = (kpos >= 0) & (kpos < kv_lens[seq][:, None])
    k_seq = jnp.where(in_req[:, :, None], k_seq, jnp.bfloat16(0.0))
    v_seq = k_seq[:, :, :512]
    mask = (
        (kpos <= qpos[:, None])
        & (kpos > qpos[:, None] - window)
        & in_req
        & valid_tok[:, None]
    )
    scores = jnp.einsum(
        "thd,tkd->thk", q.astype(jnp.float32), k_seq.astype(jnp.float32)
    ) * (sm_scale * k_scale)
    scores = jnp.where(mask[:, None, :], scores, -1e30)
    m_w = jnp.max(scores, axis=-1)
    p_w = jnp.exp(scores - m_w[..., None]) * mask[:, None, :]
    l_w = jnp.sum(p_w, axis=-1)
    lse_w = jnp.where(l_w > 0, m_w + jnp.log(jnp.maximum(l_w, 1e-30)), -1e30)
    out_w = jnp.einsum("thk,tkd->thd", p_w, v_seq.astype(jnp.float32)) / jnp.maximum(
        l_w[..., None], 1e-30
    )
    hi = jnp.maximum(lse_p, lse_w)
    wp = jnp.exp(lse_p - hi)
    ww = jnp.exp(lse_w - hi)
    denom = jnp.maximum(wp + ww, 1e-30)
    out = (wp[..., None] * out_p.astype(jnp.float32) + ww[..., None] * out_w) / denom[
        ..., None
    ]
    return out.astype(q.dtype)


def _window_bank(
    q,
    nope,
    rope,
    rows,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    *,
    sm_scale,
    k_scale,
    chunk,
):
    from sglang_tpu.attention.pallas.mla_sparse import window_band

    if envs.SGLANG_TPU_DSA_WINDOW_BAND.get() and window_band.band_supported(
        q.shape[0], nope.shape[1], window_band.BLOCK
    ):
        return window_band.band_attention(
            q,
            nope,
            rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            window=rows.shape[1],
            sm_scale=sm_scale,
            k_scale=k_scale,
        )
    return sparse_ragged_paged_attention(
        q,
        nope,
        rope,
        rows,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        cache_layout=TENSORCORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=chunk,
        return_lse=True,
    )


def _merged_window_bank(
    prefix,
    q,
    nope,
    rope,
    rows,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    *,
    sm_scale,
    k_scale,
    chunk,
    head_major=False,
):
    from sglang_tpu.attention.pallas.mla_sparse import window_band

    if (
        not head_major
        and rows.shape[0] <= 16
        and nope.shape[1] == 128
        and rows.shape[1] == 128
    ):
        return _tc_window_decode_merge(
            prefix,
            q,
            nope,
            rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            window=rows.shape[1],
            sm_scale=sm_scale,
            k_scale=k_scale,
        )
    if envs.SGLANG_TPU_DSA_WINDOW_BAND.get() and window_band.band_supported(
        rows.shape[0], nope.shape[1], window_band.BLOCK
    ):
        return window_band.band_attention(
            q,
            nope,
            rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            window=rows.shape[1],
            sm_scale=sm_scale,
            k_scale=k_scale,
            prior=prefix,
            head_major=head_major,
        )[0]
    if head_major:
        out = _merged_window_bank(
            (jnp.swapaxes(prefix[0], 0, 1), prefix[1]),
            jnp.swapaxes(q, 0, 1),
            nope,
            rope,
            rows,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
            chunk=chunk,
        )
        return jnp.swapaxes(out, 0, 1)
    own = _window_bank(
        q,
        nope,
        rope,
        rows,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        chunk=chunk,
    )
    return _merge_banks(prefix, own)[0]


def sparse_mla_loop_dual_bank(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    new_kv_c: jax.Array,
    new_k_pe: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    prefix_nope: jax.Array,
    prefix_rope: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    prefix_topk: jax.Array,
    window_topk: jax.Array,
    *,
    sm_scale: float,
    k_scale: float,
    gather_chunk_tokens: int = DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    head_major: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """GLM LoopLM later cycle: one softmax over prefix and window banks."""
    plan = _block_union_plan(
        prefix_topk,
        page_indices,
        cu_q_lens,
        distribution,
        page_size=cache_nope.shape[1],
        heads=ql_nope.shape[0] if head_major else ql_nope.shape[1],
    )
    if head_major and plan is None:
        out, cache_nope, cache_rope = sparse_mla_loop_dual_bank(
            jnp.swapaxes(ql_nope, 0, 1),
            q_pe,
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            prefix_nope,
            prefix_rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            prefix_topk,
            window_topk,
            sm_scale=sm_scale,
            k_scale=k_scale,
            gather_chunk_tokens=gather_chunk_tokens,
        )
        return jnp.swapaxes(out, 0, 1), cache_nope, cache_rope
    num_tokens, heads = ql_nope.shape[:2]
    if head_major:
        num_tokens, heads = heads, num_tokens
    ranges = _plan_ranges(plan, heads=heads, num_tokens=num_tokens)
    if num_tokens > 16:
        new_kv_c, prefix_nope, prefix_rope, prefix_topk, plan, ranges = (
            jax.lax.optimization_barrier(
                (new_kv_c, prefix_nope, prefix_rope, prefix_topk, plan, ranges)
            )
        )
    cache_nope, cache_rope = _store_step(
        cache_nope,
        cache_rope,
        new_kv_c,
        new_k_pe,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )
    q = _kernel_query(ql_nope, q_pe)
    chunk = min(gather_chunk_tokens, max(64, num_tokens))
    if plan is not None:
        prefix = _attend_rows(
            q,
            prefix_nope,
            prefix_rope,
            prefix_topk,
            page_indices,
            cu_q_lens,
            distribution,
            plan,
            sm_scale=sm_scale,
            k_scale=k_scale,
            chunk=chunk,
            return_lse=True,
            ranges=ranges,
            head_major=head_major,
        )
        out = _merged_window_bank(
            prefix,
            q,
            cache_nope,
            cache_rope,
            window_topk,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
            chunk=chunk,
            head_major=head_major,
        )
        return out.astype(ql_nope.dtype), cache_nope, cache_rope
    out_p, lse_p = sparse_ragged_paged_attention(
        q,
        prefix_nope,
        prefix_rope,
        prefix_topk,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        cache_layout=TENSORCORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=chunk,
        return_lse=True,
    )
    out = _merged_window_bank(
        (out_p[..., :NOPE_DIM], lse_p),
        q,
        cache_nope,
        cache_rope,
        window_topk,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        chunk=chunk,
    )
    return out.astype(ql_nope.dtype), cache_nope, cache_rope


def sparse_mla_loop_dual_bank_window(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    new_kv_c: jax.Array,
    new_k_pe: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    prefix_nope: jax.Array,
    prefix_rope: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    window_cu_q_lens: jax.Array,
    distribution: jax.Array,
    prefix_topk: jax.Array,
    window_topk: jax.Array,
    *,
    sm_scale: float,
    k_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_loop_dual_bank`` under the attention token split."""
    cache_nope, cache_rope = _store_step(
        cache_nope,
        cache_rope,
        new_kv_c,
        new_k_pe,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )
    q = _kernel_query(ql_nope, q_pe)
    q, prefix_nope, prefix_rope, prefix_topk = jax.lax.optimization_barrier(
        (q, prefix_nope, prefix_rope, prefix_topk)
    )
    plan = _block_union_plan(
        prefix_topk,
        page_indices,
        window_cu_q_lens,
        distribution,
        page_size=cache_nope.shape[1],
        heads=ql_nope.shape[1],
    )
    chunk = min(DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE, max(64, ql_nope.shape[0]))
    out_p, lse_p = _attend_rows(
        q,
        prefix_nope,
        prefix_rope,
        prefix_topk,
        page_indices,
        window_cu_q_lens,
        distribution,
        plan,
        sm_scale=sm_scale,
        k_scale=k_scale,
        chunk=chunk,
        return_lse=True,
    )
    out_c, lse_c = _attend_lse(
        q,
        cache_nope,
        cache_rope,
        window_topk,
        page_indices,
        window_cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
    )
    out = _lse_merge(out_p, lse_p, out_c, lse_c)
    return out.astype(ql_nope.dtype), cache_nope, cache_rope
