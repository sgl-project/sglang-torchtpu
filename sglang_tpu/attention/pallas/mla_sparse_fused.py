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
    fp8_qkpv_enabled,
    prepare_q_inputs,
    sparse_ragged_paged_attention,
)
from sglang_tpu.attention.pallas.mla_sparse.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from sglang_tpu.attention.pallas.mla_sparse.ragged import (
    RaggedBank,
    RaggedPrep,
    RowPlan,
    prepare_ragged_bank,
    ragged_row_plan,
    sparse_attention_ragged,
)
from sglang_tpu.attention.pallas.mla_sparse_qblock import (
    MIN_QUERY_BLOCK,
    QUERY_BLOCK,
    sparse_mla_prefill_qblock,
    vmem_limit_bytes,
    vmem_required_by_sparse_mla,
)
from sglang_tpu.attention.pallas.mla_sparse_qblock_tokens import (
    bitmap_fits,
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


def _block_union_plan(rows, page_indices, cu_q_lens, distribution, *, page_size):
    """mla_sparse/block_union.py's plan for these rows, or None when the batch
    keeps the per-query kernel (SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS)."""
    from sglang_tpu.attention.pallas.mla_sparse import block_union

    min_tokens = envs.SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS.get()
    num_tokens, topk = rows.shape
    pages_per_seq = page_indices.shape[0] // (cu_q_lens.shape[0] - 1)
    if (
        not min_tokens
        or num_tokens < min_tokens
        or not block_union.union_supported(num_tokens, pages_per_seq * page_size, topk)
    ):
        return None
    return block_union.union_plan(
        rows, page_indices, cu_q_lens, distribution, page_size=page_size,
        mean_pieces=block_union.mean_pieces(),
        mem_strided=envs.SGLANG_TPU_DSA_BLOCK_UNION_MEM_STRIDED.get(),
        tile_rows=envs.SGLANG_TPU_DSA_BLOCK_UNION_TILE_ROWS.get(),
        split_slot=envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_SLOT.get(),
    )  # fmt: skip


def _attend_rows(
    q, nope, rope, rows, page_indices, cu_q_lens, distribution, plan,
    *, sm_scale, k_scale, chunk, return_lse, ranges=None, head_major=False,
):  # fmt: skip
    """Every query over its own rows: ``out [T, H, 512]`` (and lse with
    ``return_lse``). With a block-union ``plan`` the union path, unless the plan
    says this batch cannot take it. ``ranges``: _plan_ranges' for ``plan``.
    ``head_major``: q ``[H, T, 640]`` and out ``[H, T, 512]``; lse stays [T, H]."""
    from sglang_tpu.attention.pallas.mla_sparse import block_union

    num_tokens, heads = (q.shape[1], q.shape[0]) if head_major else q.shape[:2]
    if ranges is None:
        ranges = _plan_ranges(plan, heads=heads, num_tokens=num_tokens)

    def per_query():
        # The over-budget fallback: XLA transposes around the per-query kernel.
        res = sparse_ragged_paged_attention(
            jnp.swapaxes(q, 0, 1) if head_major else q, nope, rope, rows,
            page_indices, cu_q_lens, distribution, sm_scale=sm_scale,
            k_scale=k_scale, cache_layout=TENSORCORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=chunk, return_lse=return_lse,
        )  # fmt: skip
        out = (res[0] if return_lse else res)[..., :NOPE_DIM]
        if head_major:
            out = jnp.swapaxes(out, 0, 1)
        return (out, res[1]) if return_lse else out

    if plan is None:
        return per_query()
    ok, *rest = plan
    first_keys = None
    if ranges is not None and envs.SGLANG_TPU_DSA_BLOCK_UNION_GATHER_FIRST.get():
        first_keys = block_union.first_range_keys(nope, rope, ranges, ok)

    def union():
        return block_union.union_attention(
            q if head_major else prepare_q_inputs(q), nope, rope, tuple(rest),
            sm_scale=sm_scale, k_scale=k_scale, return_lse=return_lse,
            paired=envs.SGLANG_TPU_DSA_BLOCK_UNION_PAIRED_PIECES.get(),
            row_halves=envs.SGLANG_TPU_DSA_BLOCK_UNION_ROW_HALVES.get(),
            fp8=envs.SGLANG_TPU_DSA_BLOCK_UNION_FP8.get(),
            live_grid=envs.SGLANG_TPU_DSA_BLOCK_UNION_LIVE_GRID.get(),
            split=_union_split(), ranges=ranges,
            lse_dense=envs.SGLANG_TPU_DSA_BLOCK_UNION_LSE_DENSE.get(),
            head_major=head_major, first_keys=first_keys,
        )  # fmt: skip

    return jax.lax.cond(ok, union, per_query)


def _plan_ranges(plan, *, heads: int, num_tokens: int):
    """SGLANG_TPU_DSA_BLOCK_UNION_PLAN_RANGES: the union path's split ranges built
    from ``plan`` outside the union/per-query cond, so layers sharing a plan build
    them once; else None (built per layer inside the cond)."""
    from sglang_tpu.attention.pallas.mla_sparse import block_union

    if plan is None or not envs.SGLANG_TPU_DSA_BLOCK_UNION_PLAN_RANGES.get():
        return None
    return block_union.plan_split_ranges(
        plan, heads=heads, num_tokens=num_tokens, split=_union_split()
    )


def _union_split() -> tuple:
    # SGLANG_TPU_DSA_BLOCK_UNION_SPLIT's piece fractions.
    text = envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT.get() or ""
    return tuple(float(x) for x in text.split(",") if x.strip())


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

    ``head_major``: ``ql_nope`` is the whole padded query as ``[heads, tokens,
    640]`` and the output ``[heads, tokens, 512]``; the union path reads and
    writes that layout, other paths transpose around their kernels.
    """
    if head_major:
        return _heads_fused(
            ql_nope, q_pe, new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens,
            page_indices, cu_q_lens, distribution, topk_indices, sm_scale=sm_scale,
            k_scale=k_scale, qblock_kpool=qblock_kpool,
            gather_chunk_tokens=gather_chunk_tokens, zero_rope=zero_rope,
        )  # fmt: skip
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
            topk_indices, page_indices, cu_q_lens, distribution,
            page_size=cache_nope.shape[1],
        )  # fmt: skip
        if plan is not None:
            out = _attend_rows(
                _kernel_query(ql_nope, q_pe), cache_nope, cache_rope, topk_indices,
                page_indices, cu_q_lens, distribution, plan, sm_scale=sm_scale,
                k_scale=k_scale, return_lse=False,
                chunk=min(gather_chunk_tokens, max(64, ql_nope.shape[0])),
            )  # fmt: skip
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


def _heads_fused(
    q, q_pe, new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens, page_indices,
    cu_q_lens, distribution, topk_indices, *, sm_scale, k_scale, qblock_kpool,
    gather_chunk_tokens, zero_rope,
):  # fmt: skip
    """sparse_mla_attention_fused on a head-major padded query ``[H, T, 640]``."""
    num_tokens = q.shape[1]
    plan = None
    if not (zero_rope or qblock_kpool):
        plan = _block_union_plan(
            topk_indices, page_indices, cu_q_lens, distribution,
            page_size=cache_nope.shape[1],
        )  # fmt: skip
    if plan is None:
        out, cache_nope, cache_rope = sparse_mla_attention_fused(
            jnp.swapaxes(q, 0, 1), q_pe, new_kv_c, new_k_pe, cache_nope, cache_rope,
            kv_lens, page_indices, cu_q_lens, distribution, topk_indices,
            sm_scale=sm_scale, k_scale=k_scale, qblock_kpool=qblock_kpool,
            gather_chunk_tokens=gather_chunk_tokens, zero_rope=zero_rope,
        )  # fmt: skip
        return jnp.swapaxes(out, 0, 1), cache_nope, cache_rope
    cache_nope, cache_rope = _store_step(
        cache_nope, cache_rope, new_kv_c, new_k_pe, kv_lens, page_indices, cu_q_lens,
        distribution,
    )  # fmt: skip
    out = _attend_rows(
        q, cache_nope, cache_rope, topk_indices, page_indices, cu_q_lens,
        distribution, plan, sm_scale=sm_scale, k_scale=k_scale, return_lse=False,
        chunk=min(gather_chunk_tokens, max(64, num_tokens)), head_major=True,
    )  # fmt: skip
    return out, cache_nope, cache_rope


def sparse_mla_loop_dual_bank(
    ql_nope: jax.Array,  # bf16[max_num_tokens, num_q_heads, 512]
    q_pe: jax.Array,  # bf16[max_num_tokens, num_q_heads, 64]
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[num_pages, page_size, 4, 128]; this layer's
    cache_rope: jax.Array,  # u8[num_pages, page_size // 4, 4, 128]; this layer's
    prefix_nope: jax.Array,  # the paired layer's NoPE cache, read only
    prefix_rope: jax.Array,  # the paired layer's RoPE cache, read only
    kv_lens: jax.Array,  # i32[max_num_seqs]; already counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    prefix_topk: jax.Array,  # i32[max_num_tokens, topk], positions, -1 tail
    window_topk: jax.Array,  # i32[max_num_tokens, window], positions, -1 tail
    *,
    sm_scale: float,
    k_scale: float,
    gather_chunk_tokens: int = DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    head_major: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """GLM LoopLM later cycle: one softmax over two banks.

    Stores this step's tokens in this layer's cache, attends the paired layer's
    cache at ``prefix_topk`` and this layer's cache at ``window_topk``, and
    merges the two by their log-sum-exp. Returns ``(output [T, H, 512],
    cache_nope, cache_rope)``. ``head_major``: as sparse_mla_attention_fused's
    (query ``[H, T, 640]``, output ``[H, T, 512]``).
    """
    # The prefix bank reads only cycle-0 state, so XLA would otherwise start
    # every later cycle's gather right after cycle 0 and keep all of their
    # buffers live at once (CompileTimeHbmOom); tie it to this layer's new KV,
    # not its query, so the gather can run under the query projection.
    # Before the barrier: later cycles share cycle 0's rows, so they share its plan.
    plan = _block_union_plan(
        prefix_topk, page_indices, cu_q_lens, distribution,
        page_size=cache_nope.shape[1],
    )  # fmt: skip
    if head_major and plan is None:
        out, cache_nope, cache_rope = sparse_mla_loop_dual_bank(
            jnp.swapaxes(ql_nope, 0, 1), q_pe, new_kv_c, new_k_pe, cache_nope,
            cache_rope, prefix_nope, prefix_rope, kv_lens, page_indices, cu_q_lens,
            distribution, prefix_topk, window_topk, sm_scale=sm_scale,
            k_scale=k_scale, gather_chunk_tokens=gather_chunk_tokens,
        )  # fmt: skip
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
            q, prefix_nope, prefix_rope, prefix_topk, page_indices, cu_q_lens,
            distribution, plan, sm_scale=sm_scale, k_scale=k_scale, chunk=chunk,
            return_lse=True, ranges=ranges, head_major=head_major,
        )  # fmt: skip
        out = _merged_window_bank(
            prefix, q, cache_nope, cache_rope, window_topk, kv_lens, page_indices,
            cu_q_lens, distribution, sm_scale=sm_scale, k_scale=k_scale, chunk=chunk,
            head_major=head_major,
        )  # fmt: skip
        return out.astype(ql_nope.dtype), cache_nope, cache_rope

    def attend(nope, rope, rows):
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

    out_p, lse_p = attend(prefix_nope, prefix_rope, prefix_topk)
    out = _merged_window_bank(
        (out_p[..., :NOPE_DIM], lse_p), q, cache_nope, cache_rope, window_topk,
        kv_lens, page_indices, cu_q_lens, distribution, sm_scale=sm_scale,
        k_scale=k_scale, chunk=chunk,
    )  # fmt: skip
    return out.astype(ql_nope.dtype), cache_nope, cache_rope


def _merged_window_bank(
    prefix, q, nope, rope, rows, kv_lens, page_indices, cu_q_lens, distribution,
    *, sm_scale, k_scale, chunk, head_major=False,
):  # fmt: skip
    """The window bank merged with ``prefix`` (the other bank's ``(out [T, H, 512],
    lse)``) as one softmax: ``out [T, H, 512]``. ``head_major``: q, the prefix
    out and the result are ``[H, T, d]``."""
    from sglang_tpu.attention.pallas.mla_sparse import window_band

    if (
        not head_major
        and rows.shape[0] <= 16
        and nope.shape[1] == 128
        and rows.shape[1] == 128
    ):
        return _tc_window_decode_merge(
            prefix, q, nope, rope, kv_lens, page_indices, cu_q_lens, distribution,
            window=rows.shape[1], sm_scale=sm_scale, k_scale=k_scale,
        )
    if (
        envs.SGLANG_TPU_DSA_WINDOW_BAND.get()
        and envs.SGLANG_TPU_DSA_WINDOW_BAND_MERGE.get()
        and window_band.band_supported(rows.shape[0], nope.shape[1], window_band.BLOCK)
    ):
        return window_band.band_attention(
            q, nope, rope, kv_lens, page_indices, cu_q_lens, distribution,
            window=rows.shape[1], sm_scale=sm_scale, k_scale=k_scale, prior=prefix,
            head_major=head_major,
        )[0]  # fmt: skip
    if head_major:
        out = _merged_window_bank(
            (jnp.swapaxes(prefix[0], 0, 1), prefix[1]), jnp.swapaxes(q, 0, 1), nope,
            rope, rows, kv_lens, page_indices, cu_q_lens, distribution,
            sm_scale=sm_scale, k_scale=k_scale, chunk=chunk,
        )  # fmt: skip
        return jnp.swapaxes(out, 0, 1)
    own = _window_bank(
        q, nope, rope, rows, kv_lens, page_indices, cu_q_lens, distribution,
        sm_scale=sm_scale, k_scale=k_scale, chunk=chunk,
    )  # fmt: skip
    return _merge_banks(prefix, own)[0]


def _window_bank(
    q, nope, rope, rows, kv_lens, page_indices, cu_q_lens, distribution,
    *, sm_scale, k_scale, chunk,
):  # fmt: skip
    """The window bank's ``(out, lse)``: ``rows`` are each query's last
    ``rows.shape[1]`` positions (glm_loop_attention.loop_window_rows)."""
    from sglang_tpu.attention.pallas.mla_sparse import window_band

    if envs.SGLANG_TPU_DSA_WINDOW_BAND.get() and window_band.band_supported(
        q.shape[0], nope.shape[1], window_band.BLOCK
    ):
        return window_band.band_attention(
            q, nope, rope, kv_lens, page_indices, cu_q_lens, distribution,
            window=rows.shape[1], sm_scale=sm_scale, k_scale=k_scale,
        )  # fmt: skip
    return sparse_ragged_paged_attention(
        q, nope, rope, rows, page_indices, cu_q_lens, distribution,
        sm_scale=sm_scale, k_scale=k_scale, cache_layout=TENSORCORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=chunk, return_lse=True,
    )  # fmt: skip


def _kernel_query(ql_nope: jax.Array, q_pe: jax.Array) -> jax.Array:
    """The kernel's query: ``ql_nope`` itself when it is the whole padded query
    (query_prep.absorbed_padded_query; ``q_pe`` is then unread), else the two halves."""
    if ql_nope.shape[-1] > NOPE_DIM:
        return ql_nope
    return jnp.concatenate([ql_nope, q_pe], axis=-1)


def _merge_banks(prefix, current):
    """The two banks' ``(output [T, H, 576], lse)`` as one softmax over their rows."""
    from sglang_tpu.attention.pallas.mla_sparse.kv_shard import (
        merge_two_partials,
        merge_two_partials_lane_dense,
    )

    (out_p, lse_p), (out_c, lse_c) = prefix, current
    if envs.SGLANG_TPU_DSA_MERGE_BANKS_LANE_DENSE.get():
        # Keeps XLA from moving the merge's f32 casts and [..., None] into the producers.
        out_p, lse_p, out_c, lse_c = jax.lax.optimization_barrier(
            (out_p, lse_p, out_c, lse_c)
        )
        return merge_two_partials_lane_dense(
            out_p[..., :NOPE_DIM], lse_p, out_c[..., :NOPE_DIM], lse_c
        )
    return merge_two_partials(
        out_p[..., :NOPE_DIM], lse_p, out_c[..., :NOPE_DIM], lse_c
    )


def sparse_mla_attention_kv_shard(
    ql_nope: jax.Array,  # bf16[max_num_tokens, group_heads, 512]; the group's heads
    q_pe: jax.Array,  # bf16[max_num_tokens, group_heads, 64]
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[shard_pages, page_size, 4, 128]; this rank's pages
    cache_rope: jax.Array,  # u8[shard_pages, page_size // 4, 4, 128]
    kv_lens: jax.Array,
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; allocator page ids
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    topk_indices: jax.Array,  # i32[max_num_tokens, width]; the indexer's rows
    role: jax.Array,  # i32[1]; this rank's role in its shard group
    *,
    sm_scale: float,
    k_scale: float,
    shards: int,
    kpool: int = 1,
    zero_rope: bool = False,
    gather_chunk_tokens: int = DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    rows_page_indices: jax.Array | None = None,
    ragged_block: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_attention_fused`` on a latent cache sharded by page
    (mla_sparse/kv_shard.py): store the step's tokens that land on this rank's
    pages, then attend this rank's candidates (``kpool`` consecutive entries
    of a row share a page). ``rows_page_indices`` is the page table the rows'
    positions index (default ``page_indices``; dsa_index_shard.py's local rows).
    ``ragged_block`` > 0: decode-sized batches gather and attend only each row's
    live candidates, in blocks of that many (mla_sparse/ragged.py).

    Returns ``(output, lse, cache_nope, cache_rope)``: the partial output
    ``[max_num_tokens, group_heads, 512]`` normalized over this rank's
    candidates, and its f32 natural-log sum (the kernel's floor with no candidate).
    """
    table = page_indices if rows_page_indices is None else rows_page_indices
    block = ragged_block_for(
        ragged_block, ql_nope.shape[0], ql_nope.shape[1], topk_indices.shape[1]
    )
    if block:
        prep = prepare_ragged_bank(
            topk_indices,
            table,
            cu_q_lens,
            distribution,
            page_size=cache_nope.shape[1],
            total_num_pages=cache_nope.shape[0],
            block=block,
            kv_shards=(shards, kpool),
            kv_shard_role=role,
        )
        plan = ragged_row_plan([prep.kv_lens], cu_q_lens, distribution, block=block)
        return sparse_mla_attention_kv_shard_planned(
            jnp.concatenate([ql_nope, q_pe], axis=-1), new_kv_c, new_k_pe, cache_nope,
            cache_rope, kv_lens, page_indices, cu_q_lens, distribution, role, prep, plan,
            sm_scale=sm_scale, k_scale=k_scale, shards=shards, block=block,
            zero_rope=zero_rope,
        )  # fmt: skip
    # Writers skip other ranks' pages; the reader keeps this rank's candidates.
    cache_nope, cache_rope = _store_own_pages(
        cache_nope, cache_rope, new_kv_c, new_k_pe, kv_lens, page_indices, cu_q_lens,
        distribution, role, shards=shards, write_rope=not zero_rope,
    )  # fmt: skip
    q = jnp.concatenate([ql_nope, q_pe], axis=-1)
    out, lse = sparse_ragged_paged_attention(
        q,
        cache_nope,
        cache_rope,
        topk_indices,
        table,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        cache_layout=TENSORCORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=min(
            gather_chunk_tokens, max(64, ql_nope.shape[0])
        ),
        gather_rope=not zero_rope,
        return_lse=True,
        kv_shards=(shards, kpool),
        kv_shard_role=role,
    )
    return out[..., :NOPE_DIM], lse, cache_nope, cache_rope


def sparse_mla_attention_kv_shard_planned(
    q: jax.Array,  # bf16[T, group_heads, 576 or padded 640]: absorbed nope, rope
    new_kv_c: jax.Array,
    new_k_pe: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    role: jax.Array,
    prep: RaggedPrep,  # the rows' plan on this rank (prepare_ragged_bank)
    plan: RowPlan,  # ragged_row_plan([prep.kv_lens])
    *,
    sm_scale: float,
    k_scale: float,
    shards: int,
    block: int,
    zero_rope: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_attention_kv_shard``'s ragged path with the rows' plan built
    already: layers attending the same rows share one."""
    cache_nope, cache_rope = _store_own_pages(
        cache_nope, cache_rope, new_kv_c, new_k_pe, kv_lens, page_indices, cu_q_lens,
        distribution, role, shards=shards, write_rope=not zero_rope,
    )  # fmt: skip
    bank = RaggedBank(
        cache_nope, cache_rope, prep.rows, prep.total, gather_rope=not zero_rope
    )
    out, lse = sparse_attention_ragged(
        q, [bank], plan, sm_scale=sm_scale, k_scale=k_scale, block=block
    )
    return out[..., :NOPE_DIM], lse, cache_nope, cache_rope


def _store_own_pages(
    cache_nope, cache_rope, new_kv_c, new_k_pe, kv_lens, page_indices, cu_q_lens,
    distribution, role, *, shards: int, write_rope: bool = True,
):  # fmt: skip
    """Store the step's tokens that land on this rank's pages."""
    from sglang_tpu.attention.pallas.mla_sparse import kv_shard

    store_pages = kv_shard.mla_page_indices(
        page_indices, shards=shards, role=role[0], oob_page=kv_cache_utils.OOB_PAGE
    )
    return _store_step(
        cache_nope, cache_rope, new_kv_c, new_k_pe, kv_lens, store_pages, cu_q_lens,
        distribution, write_rope=write_rope,
    )  # fmt: skip


def ragged_block_for(
    ragged_block: int, num_tokens: int, num_heads: int, width: int
) -> int:
    """The ragged path's block for this call, or 0 for the per-query kernel: it
    takes decode-sized batches (one gather chunk; its packed gather buffer is
    sized for every slot) in BF16, with a block that tiles the row width."""
    block = min(ragged_block, width)
    if (
        block <= 0
        or width % block
        or num_tokens > envs.SGLANG_TPU_DSA_KV_SHARD_RAGGED_MAX_ROWS.get()
        or fp8_qkpv_enabled(num_heads, None)
    ):
        return 0
    return block


def sparse_mla_loop_dual_bank_kv_shard(
    ql_nope: jax.Array,  # bf16[max_num_tokens, group_heads, 512]; the group's heads
    q_pe: jax.Array,  # bf16[max_num_tokens, group_heads, 64]
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[shard_pages, page_size, 4, 128]; this layer's
    cache_rope: jax.Array,  # u8[shard_pages, page_size // 4, 4, 128]; this layer's
    prefix_nope: jax.Array,  # the paired layer's NoPE shard, read only
    prefix_rope: jax.Array,  # the paired layer's RoPE shard, read only
    kv_lens: jax.Array,
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; allocator page ids
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    prefix_topk: jax.Array,  # i32[max_num_tokens, topk], positions, -1 tail
    window_topk: jax.Array,  # i32[max_num_tokens, window], positions, -1 tail
    role: jax.Array,  # i32[1]; this rank's role in its shard group
    *,
    sm_scale: float,
    k_scale: float,
    shards: int,
    gather_chunk_tokens: int = DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    prefix_page_indices: jax.Array | None = None,
    ragged_block: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_loop_dual_bank`` on latent caches sharded by page: both
    banks attend this rank's candidates and merge here; the group merges the
    ranks' partials by the returned lse. ``prefix_page_indices`` is the page
    table ``prefix_topk`` indexes (default ``page_indices``). ``ragged_block``
    as ``sparse_mla_attention_kv_shard``'s, with one softmax over both banks.

    Returns ``(output bf16[T, Hg, 512], lse f32[T, Hg], cache_nope, cache_rope)``.
    """
    prefix_table = page_indices if prefix_page_indices is None else prefix_page_indices
    block = ragged_block_for(
        ragged_block, ql_nope.shape[0], ql_nope.shape[1], window_topk.shape[1]
    )
    if block and prefix_topk.shape[1] % block == 0:
        preps = [
            prepare_ragged_bank(
                rows,
                table,
                cu_q_lens,
                distribution,
                page_size=cache_nope.shape[1],
                total_num_pages=cache_nope.shape[0],
                block=block,
                kv_shards=(shards, 1),
                kv_shard_role=role,
            )
            for rows, table in (
                (prefix_topk, prefix_table),
                (window_topk, page_indices),
            )
        ]
        plan = ragged_row_plan(
            [p.kv_lens for p in preps], cu_q_lens, distribution, block=block
        )
        return sparse_mla_loop_dual_bank_kv_shard_planned(
            jnp.concatenate([ql_nope, q_pe], axis=-1), new_kv_c, new_k_pe, cache_nope,
            cache_rope, prefix_nope, prefix_rope, kv_lens, page_indices, cu_q_lens,
            distribution, role, *preps, plan, sm_scale=sm_scale, k_scale=k_scale, shards=shards, block=block,
        )  # fmt: skip
    # As sparse_mla_loop_dual_bank: keep each later cycle's gathers in its layer.
    new_kv_c, prefix_nope, prefix_rope, prefix_topk = jax.lax.optimization_barrier(
        (new_kv_c, prefix_nope, prefix_rope, prefix_topk)
    )
    cache_nope, cache_rope = _store_own_pages(
        cache_nope, cache_rope, new_kv_c, new_k_pe, kv_lens, page_indices, cu_q_lens,
        distribution, role, shards=shards,
    )  # fmt: skip
    q = jnp.concatenate([ql_nope, q_pe], axis=-1)
    chunk = min(gather_chunk_tokens, max(64, ql_nope.shape[0]))

    def attend(nope, rope, rows, table):
        return sparse_ragged_paged_attention(
            q,
            nope,
            rope,
            rows,
            table,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
            cache_layout=TENSORCORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=chunk,
            return_lse=True,
            kv_shards=(shards, 1),
            kv_shard_role=role,
        )

    out, lse = _merge_banks(
        attend(prefix_nope, prefix_rope, prefix_topk, prefix_table),
        attend(cache_nope, cache_rope, window_topk, page_indices),
    )
    return out.astype(ql_nope.dtype), lse, cache_nope, cache_rope


def sparse_mla_loop_dual_bank_kv_shard_planned(
    q: jax.Array,  # bf16[T, group_heads, 576 or padded 640]: absorbed nope, rope
    new_kv_c: jax.Array,
    new_k_pe: jax.Array,
    cache_nope: jax.Array,  # this layer's
    cache_rope: jax.Array,
    prefix_nope: jax.Array,  # the paired layer's, read only
    prefix_rope: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    role: jax.Array,
    prefix_prep: RaggedPrep,  # the prefix rows' plan on this rank
    window_prep: RaggedPrep,  # the window rows' plan on this rank
    plan: RowPlan,  # ragged_row_plan over both banks' kv_lens
    *,
    sm_scale: float,
    k_scale: float,
    shards: int,
    block: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_loop_dual_bank_kv_shard``'s ragged path with both banks' plans
    built already: one softmax over both banks' blocks."""
    # As sparse_mla_loop_dual_bank: keep each later cycle's gathers in its layer.
    new_kv_c, prefix_nope, prefix_rope = jax.lax.optimization_barrier(
        (new_kv_c, prefix_nope, prefix_rope)
    )
    cache_nope, cache_rope = _store_own_pages(
        cache_nope, cache_rope, new_kv_c, new_k_pe, kv_lens, page_indices, cu_q_lens,
        distribution, role, shards=shards,
    )  # fmt: skip
    banks = [
        RaggedBank(prefix_nope, prefix_rope, prefix_prep.rows, prefix_prep.total),
        RaggedBank(cache_nope, cache_rope, window_prep.rows, window_prep.total),
    ]
    out, lse = sparse_attention_ragged(
        q, banks, plan, sm_scale=sm_scale, k_scale=k_scale, block=block
    )
    return out[..., :NOPE_DIM], lse, cache_nope, cache_rope


def store_kv_shard_step(
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[shard_pages, page_size, 4, 128]; this rank's pages
    cache_rope: jax.Array,  # u8[shard_pages, page_size // 4, 4, 128]
    kv_lens: jax.Array,
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; allocator page ids
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    role: jax.Array,  # i32[1]; this rank's role in its shard group
    *,
    shards: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Store the step's tokens that land on this rank's pages; returns
    ``(token f32[1], cache_nope, cache_rope)``, the token ordered after the store."""
    from sglang_tpu.attention.pallas.mla_sparse import kv_shard

    store_pages = kv_shard.mla_page_indices(
        page_indices, shards=shards, role=role[0], oob_page=kv_cache_utils.OOB_PAGE
    )
    cache_nope, cache_rope = _store_step(
        cache_nope, cache_rope, new_kv_c, new_k_pe, kv_lens, store_pages, cu_q_lens,
        distribution,
    )  # fmt: skip
    token, cache_nope, cache_rope = jax.lax.optimization_barrier(
        (jnp.zeros((1,), jnp.float32), cache_nope, cache_rope)
    )
    return token, cache_nope, cache_rope


def sparse_mla_scratch_attention(
    ql_nope: jax.Array,  # bf16[window, all heads, 512]
    q_pe: jax.Array,  # bf16[window, all heads, 64]
    scratch_nope: jax.Array,  # u8[shards * shard_pages, page_size, 4, 128] (mla_shard_gather)
    scratch_rope: jax.Array,  # u8[shards * shard_pages, page_size // 4, 4, 128]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; allocator page ids
    window_cu_q_lens: jax.Array,  # i32[max_num_seqs + 1], of the window
    distribution: jax.Array,
    rows: jax.Array,  # i32[window, width]; positions, -1 tail
    *,
    sm_scale: float,
    k_scale: float,
    shards: int,
    return_lse: bool = False,
):
    """Attend one window of the step over the gathered unsharded scratch of a
    page-sharded cache (the per-query path of sparse_mla_prefill_window): output
    ``[window, heads, 512]``, with ``return_lse`` also ``lse f32[window, heads]``."""
    from sglang_tpu.kernels.mla_shard_gather import scratch_page_indices

    pages = scratch_page_indices(
        page_indices, shards=shards, local_pages=scratch_nope.shape[0] // shards
    )
    res = sparse_ragged_paged_attention(
        jnp.concatenate([ql_nope, q_pe], axis=-1),
        scratch_nope,
        scratch_rope,
        rows,
        pages,
        window_cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        cache_layout=TENSORCORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=min(
            DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE, max(64, ql_nope.shape[0])
        ),
        return_lse=return_lse,
    )
    if return_lse:
        out, lse = res
        return out[..., :NOPE_DIM], lse
    return res[..., :NOPE_DIM]


def sparse_mla_scratch_attention_merge(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    scratch_nope: jax.Array,
    scratch_rope: jax.Array,
    page_indices: jax.Array,
    window_cu_q_lens: jax.Array,
    distribution: jax.Array,
    rows: jax.Array,
    prev_out: jax.Array,  # [window, heads, 512]; the other bank's output
    prev_lse: jax.Array,  # f32[window, heads]
    *,
    sm_scale: float,
    k_scale: float,
    shards: int,
) -> jax.Array:
    """sparse_mla_scratch_attention over this bank's rows, merged by lse with the
    other bank's (out, lse) in f32, as sparse_mla_loop_dual_bank_window does."""
    out, lse = sparse_mla_scratch_attention(
        ql_nope, q_pe, scratch_nope, scratch_rope, page_indices, window_cu_q_lens,
        distribution, rows, sm_scale=sm_scale, k_scale=k_scale, shards=shards,
        return_lse=True,
    )  # fmt: skip
    return _lse_merge(prev_out, prev_lse, out, lse).astype(ql_nope.dtype)


def _qblock_tokens_shape_ok(num_tokens: int, page_size: int) -> bool:
    return (
        num_tokens >= QBLOCK_MIN_TOKENS
        and num_tokens % 128 == 0
        and page_size % 128 == 0
        and page_size & (page_size - 1) == 0
    )


def qblock_tokens_supported(
    num_tokens: int, pages_per_seq: int, page_size: int, live_pages: int = 0
) -> bool:
    """Whether sparse_mla_prefill_fused_tokens takes the query-blocked kernel
    for every batch of this shape (``live_pages``: see _qblock_live_bound)."""
    return _qblock_tokens_shape_ok(num_tokens, page_size) and (
        pages_per_seq <= QBLOCK_TOKENS_MAX_PAGES_PER_SEQ
        or (live_pages >= pages_per_seq and bitmap_fits(pages_per_seq, page_size))
    )


def _qblock_live_bound(
    num_tokens: int, pages_per_seq: int, page_size: int, live_pages: int
) -> int:
    """Pages up to which a batch takes the query-blocked kernel at run time,
    or 0: past QBLOCK_TOKENS_MAX_PAGES_PER_SEQ, a batch whose longest request
    holds at most ``live_pages`` pages takes it, the others the per-query kernel."""
    if (
        not live_pages
        or live_pages >= pages_per_seq
        or not _qblock_tokens_shape_ok(num_tokens, page_size)
        or not bitmap_fits(live_pages, page_size)
    ):
        return 0
    return live_pages


def _per_query_tokens(
    ql_nope, q_pe, cache_nope, cache_rope, rows, page_indices, cu_q_lens, distribution,
    *, sm_scale, k_scale, return_lse,
):  # fmt: skip
    """The per-query kernel on head-major queries: (out [H, T, 512], lse [H, T])."""
    res = sparse_ragged_paged_attention(
        jnp.concatenate([ql_nope, q_pe], axis=-1).transpose(1, 0, 2),
        cache_nope,
        cache_rope,
        rows,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        cache_layout=TENSORCORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=min(
            DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE, max(64, ql_nope.shape[1])
        ),
        return_lse=return_lse,
    )
    out, lse = res if return_lse else (res, None)
    out = out[..., :NOPE_DIM].transpose(1, 0, 2)
    return (out, lse.T) if return_lse else out


def _prefill_attention_tokens(
    ql_nope: jax.Array,  # bf16[num_q_heads, max_num_tokens, 512], head-major
    q_pe: jax.Array,  # bf16[num_q_heads, max_num_tokens, 64], head-major
    cache_nope: jax.Array,  # already holds this step's tokens
    cache_rope: jax.Array,
    rows: jax.Array,  # i32[max_num_tokens, topk]
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    k_scale: float,
    live_pages: int,
    return_lse: bool,
):
    """Plain-DSA prefill attention, head-major: the query-blocked kernel where
    it serves the batch (qblock_tokens_supported, or at run time below
    _qblock_live_bound), the per-query kernel otherwise.

    Returns ``out [H, T, 512]``, with ``return_lse`` also ``lse f32[H, T]``.
    """
    num_tokens = ql_nope.shape[1]
    page_size = cache_nope.shape[1]
    pages_per_seq = page_indices.shape[0] // kv_lens.shape[0]
    args = (cache_nope, cache_rope, rows, kv_lens, page_indices, cu_q_lens)
    kw = dict(sm_scale=sm_scale, k_scale=k_scale, return_lse=return_lse)

    def qblock(max_pages=None):
        return sparse_mla_prefill_qblock_tokens(
            ql_nope, q_pe, *args, distribution, max_pages=max_pages, **kw
        )

    def per_query():
        return _per_query_tokens(
            ql_nope, q_pe, cache_nope, cache_rope, rows, page_indices, cu_q_lens,
            distribution, **kw,
        )  # fmt: skip

    if qblock_tokens_supported(num_tokens, pages_per_seq, page_size, live_pages):
        return qblock()
    bound = _qblock_live_bound(num_tokens, pages_per_seq, page_size, live_pages)
    if not bound:
        return per_query()
    real = jnp.arange(kv_lens.shape[0]) < distribution[2]
    longest = jnp.max(jnp.where(real, kv_lens, 0))
    return jax.lax.cond(longest <= bound * page_size, lambda: qblock(bound), per_query)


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
    live_pages: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_attention_fused`` for plain-DSA prefill, head-major queries.

    Rows are exact token top-k lists (``index_kpool == 1``). Batches of
    ``QBLOCK_MIN_TOKENS``+ tokens, a multiple of 128, with contexts up
    to ``QBLOCK_TOKENS_MAX_PAGES_PER_SEQ`` pages, take the query-blocked kernel
    (``mla_sparse_qblock_tokens``); past that, with ``live_pages``, so do
    batches whose longest request holds at most that many pages (a run-time
    switch); the others the per-query kernel.

    Returns ``(output, cache_nope, cache_rope)`` with the output head-major,
    ``[num_q_heads, max_num_tokens, 512]``.
    """
    num_tokens = ql_nope.shape[1]
    page_size = cache_nope.shape[1]
    pages_per_seq = page_indices.shape[0] // (cu_q_lens.shape[0] - 1)
    if qblock_tokens_supported(
        num_tokens, pages_per_seq, page_size, live_pages
    ) or _qblock_live_bound(num_tokens, pages_per_seq, page_size, live_pages):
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
        out = _prefill_attention_tokens(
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
            live_pages=live_pages,
            return_lse=False,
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


def _lse_merge(out_a, lse_a, out_b, lse_b):
    """Two partial softmaxes over disjoint rows as one, in f32: ``[T, H, D]``."""
    from sglang_tpu.attention.pallas.mla_sparse.kv_shard import merge_two_partials

    return merge_two_partials(out_a, lse_a, out_b, lse_b)[0]


def _attend_lse(q, nope, rope, rows, page_indices, cu_q_lens, distribution, *, sm_scale, k_scale):  # fmt: skip
    """Per-query kernel with lse on token-major ``q [T, H, 576]``: (out [T, H, 512], lse [T, H])."""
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


def sparse_mla_loop_dual_bank_prefill(
    ql_nope: jax.Array,  # bf16[max_num_tokens, num_q_heads, 512]
    q_pe: jax.Array,  # bf16[max_num_tokens, num_q_heads, 64]
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # this layer's
    cache_rope: jax.Array,
    prefix_nope: jax.Array,  # the paired layer's, read only
    prefix_rope: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    prefix_topk: jax.Array,  # i32[max_num_tokens, topk], positions, -1 tail
    window_topk: jax.Array,  # i32[max_num_tokens, window], positions, -1 tail
    *,
    sm_scale: float,
    k_scale: float,
    live_pages: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_loop_dual_bank`` for prefill: the prefix bank (the paired
    cycle-0 cache at its Top-K, a plain-DSA shape) through the query-blocked
    kernel where it serves the batch (see _prefill_attention_tokens), the
    128-row window bank per query; merged by lse in f32."""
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
    q = jnp.concatenate([ql_nope, q_pe], axis=-1)
    # As sparse_mla_loop_dual_bank: keep each later cycle's prefix reads in its layer.
    q, prefix_nope, prefix_rope, prefix_topk = jax.lax.optimization_barrier(
        (q, prefix_nope, prefix_rope, prefix_topk)
    )
    q_hm = q.transpose(1, 0, 2)
    out_p, lse_p = _prefill_attention_tokens(
        q_hm[..., :NOPE_DIM],
        q_hm[..., NOPE_DIM:],
        prefix_nope,
        prefix_rope,
        prefix_topk,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        live_pages=live_pages,
        return_lse=True,
    )
    out_c, lse_c = _attend_lse(
        q, cache_nope, cache_rope, window_topk, page_indices, cu_q_lens, distribution,
        sm_scale=sm_scale, k_scale=k_scale,
    )  # fmt: skip
    out = _lse_merge(out_p.transpose(1, 0, 2), lse_p.T, out_c, lse_c)
    return out.astype(ql_nope.dtype), cache_nope, cache_rope


def sparse_mla_loop_dual_bank_window(
    ql_nope: jax.Array,  # bf16[window, all heads, 512]
    q_pe: jax.Array,  # bf16[window, all heads, 64]
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # this layer's
    cache_rope: jax.Array,
    prefix_nope: jax.Array,  # the paired layer's, read only
    prefix_rope: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1], of the whole batch
    window_cu_q_lens: jax.Array,  # i32[max_num_seqs + 1], of the window
    distribution: jax.Array,
    prefix_topk: jax.Array,  # i32[window, topk], the window's cycle-0 rows
    window_topk: jax.Array,  # i32[window, window rows], the window's own rows
    *,
    sm_scale: float,
    k_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``sparse_mla_loop_dual_bank`` under the attention token split: store
    every token of the step, then attend one window of it with every head
    (``window_cu_q_lens`` as in sparse_mla_prefill_window). Each (token, head)
    takes the same kernels, rows and merge as in the unsplit op."""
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
    kw = dict(sm_scale=sm_scale, k_scale=k_scale)
    plan = _block_union_plan(
        prefix_topk,
        page_indices,
        window_cu_q_lens,
        distribution,
        page_size=cache_nope.shape[1],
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
        q, cache_nope, cache_rope, window_topk, page_indices, window_cu_q_lens,
        distribution, **kw,
    )  # fmt: skip
    out = _lse_merge(out_p, lse_p, out_c, lse_c)
    return out.astype(ql_nope.dtype), cache_nope, cache_rope


def _tc_window_decode_merge(
    prefix, q, cache_nope, cache_rope, kv_lens, page_indices, cu_q_lens, distribution,
    *, window: int, sm_scale: float, k_scale: float,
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
    phys = jnp.stack([pages[s_idx, p_lo], pages[s_idx, p_mid], pages[s_idx, p_hi]], axis=1)
    nope_u8 = cache_nope[phys]
    rope_u8 = cache_rope[phys]
    nope_k = jax.lax.bitcast_convert_type(nope_u8, jnp.float8_e4m3fn).reshape(num_s, 384, 512).astype(jnp.bfloat16)
    rope_k = jax.lax.bitcast_convert_type(rope_u8, jnp.float8_e4m3fn).reshape(num_s, 384, 128)[:, :, :64].astype(jnp.bfloat16)
    k = jnp.concatenate([nope_k, rope_k], axis=-1)
    k_seq = k[seq]
    p_hi_t = jnp.maximum((kv_lens[seq] - 1) // 128, 0)
    kpos = (p_hi_t[:, None] - 2) * 128 + jnp.arange(384, dtype=jnp.int32)[None, :]
    in_req = (kpos >= 0) & (kpos < kv_lens[seq][:, None])
    k_seq = jnp.where(in_req[:, :, None], k_seq, jnp.bfloat16(0.0))
    v_seq = k_seq[:, :, :512]
    mask = (kpos <= qpos[:, None]) & (kpos > qpos[:, None] - window) & in_req & valid_tok[:, None]
    scores = jnp.einsum("thd,tkd->thk", q.astype(jnp.float32), k_seq.astype(jnp.float32)) * (sm_scale * k_scale)
    scores = jnp.where(mask[:, None, :], scores, -1e30)
    m_w = jnp.max(scores, axis=-1)
    p_w = jnp.exp(scores - m_w[..., None]) * mask[:, None, :]
    l_w = jnp.sum(p_w, axis=-1)
    lse_w = jnp.where(l_w > 0, m_w + jnp.log(jnp.maximum(l_w, 1e-30)), -1e30)
    out_w = jnp.einsum("thk,tkd->thd", p_w, v_seq.astype(jnp.float32)) / jnp.maximum(l_w[..., None], 1e-30)
    hi = jnp.maximum(lse_p, lse_w)
    wp = jnp.exp(lse_p - hi)
    ww = jnp.exp(lse_w - hi)
    denom = jnp.maximum(wp + ww, 1e-30)
    out = (wp[..., None] * out_p.astype(jnp.float32) + ww[..., None] * out_w) / denom[..., None]
    return out.astype(q.dtype)
