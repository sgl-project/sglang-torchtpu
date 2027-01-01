# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA attention backend for TPU (``--attention-backend pallas_tpu_mla_sparse``).

This backend serves models with DeepSeek Sparse Attention (DSA). Each layer
attends only over the keys the DSA indexer picked for it:

* The indexer runs here too. One op per indexer layer stores that layer's
  index keys and returns the top-k rows (see ``dsa_indexer_tpu``).
* The attention op takes those rows and runs the sparse MLA kernels
  (``sglang_tpu.attention.pallas.mla_sparse``).

Everything else is inherited from ``pallas_tpu_mla``: how the model calls the
backend, and the metadata built for each forward pass.

The KV cache is a ``TpuSplitMLATokenToKVPool``: two buffers per layer, in the
layout the sparse kernels read.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here — see the
# annotation-introspection note in attention_pallas_rpa_v3.py.

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.model_config import (
    get_dsa_index_kpool,
    get_dsa_index_topk,
    get_dsa_mtp_topk_width,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang_tpu.attention_pallas_mla import (
    TpuPallasMlaAttnBackend,
    mla_latents_for_store,
)
from sglang_tpu.attention_pallas_mla_sparse_dcp import (
    build_sparse_mla_dcp_op,
    index_page_indices,
)
from sglang_tpu.attention_pallas_rpa_dcp import (
    _all_reduce_gather,
    _use_native_all_gather,
    cp_lse_ag_out_rs,
    gather_heads,
)
from sglang_tpu.dsa_index_dcp import (
    DcpIndexRows,
    build_dsa_cut_indices_dcp_op,
    build_dsa_index_topk_dcp_op,
    build_dsa_kpool_cut_rows_dcp_op,
    build_dsa_kpool_slice_cuts_dcp_op,
    build_dsa_kpool_topk_dcp_op,
    build_dsa_topk_merge_dcp_op,
    build_dsa_topk_threshold_merge_dcp_op,
    dcp_verify_rows,
)
from sglang_tpu.dsa_indexer_tpu import (
    build_dsa_index_topk_op,
    build_dsa_index_topk_split_op,
    build_dsa_kpool_expand_op,
    build_dsa_kpool_topk_op,
    build_dsa_kpool_topk_split_op,
    indexer_forward,
    kpool_indexer_forward,
)
from sglang_tpu.dsa_layer_kv_store_op import (
    call_op,
    plain_store_op_name,
    pooled_store_op_name,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.pallas_export import (
    argnums,
    tpu_info_for_cpu_export,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner


logger = logging.getLogger(__name__)

_PALLAS_SPARSE_MLA_OPS = {}

# sparsecore_topk.BITS_NEG_INF (f32 -inf as int32 bits), not imported so the
# backend does not load the SparseCore kernels at import.
_BITS_NEG_INF = -8388608


def topk_row_width(hf_config) -> int:
    """Columns of the top-k rows index_topk / index_topk_kpool return."""
    if get_dsa_index_kpool(hf_config) == 1:
        return get_dsa_index_topk(hf_config)
    # Pooled tokens plus the open pool's tail, padded with -1 to whole lanes for
    # the sparse kernel's gather (SparseCore RoPE packing).
    return -(-get_dsa_mtp_topk_width(hf_config) // 128) * 128


def _build_pallas_sparse_mla_kernel_op(
    qblock_kpool: int = 0,
    gather_chunk_tokens: Optional[int] = None,
    zero_rope: bool = False,
    window: bool = False,
    head_major: bool = False,
):
    """Register the sparse MLA step as a torch custom op, once per process.

    The op takes the same arguments as the ``pallas_tpu_mla`` op, with the two
    cache buffers in place of the fused one, followed by the indexer's top-k
    rows. ``cu_kv_lens`` and ``v_scale`` are accepted but not used: the sparse
    kernels find pages with a fixed stride, and they use one scale for both
    keys and values.

    ``zero_rope`` neither writes nor reads the rope cache, for a model whose
    rope lane is identically zero (see ``sparse_mla_attention_fused``).

    ``window`` (SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT) builds
    ``sparse_mla_prefill_window`` instead: the queries and rows are one window
    of the batch, and the ``cu_kv_lens`` slot carries the window's cu_q_lens.
    """
    key = (qblock_kpool, gather_chunk_tokens, zero_rope, window, head_major)
    if key in _PALLAS_SPARSE_MLA_OPS:
        return _PALLAS_SPARSE_MLA_OPS[key]

    import jax  # noqa: F401  (force loud failure if JAX is missing)
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse_fused import (
        sparse_mla_attention_fused,
        sparse_mla_prefill_fused_tokens,
        sparse_mla_prefill_window,
    )

    op_name = "sglang_tpu_pallas::sparse_mla_attention_fused"
    if window:
        op_name = "sglang_tpu_pallas::sparse_mla_prefill_window"
    chunk_kwargs = {}
    if gather_chunk_tokens is not None:
        # The chunk size changes the op body; naming it keeps cached graphs apart.
        op_name += f"_g{gather_chunk_tokens}"
        chunk_kwargs["gather_chunk_tokens"] = gather_chunk_tokens
    if qblock_kpool:
        # qblock_kpool > 0 sends prefill batches through the query-blocked kernel
        # (sparse_mla_attention_fused); it changes the body, so it is in the name.
        # qblock_kpool == 1 (plain DSA) also takes and returns head-major
        # queries and output, [heads, tokens, ...] (_forward_mla).
        op_name += f"_qblock{qblock_kpool}"
    if zero_rope:
        # No rope cache write or read: a different body, so a different name.
        op_name += "_zero_rope"
        chunk_kwargs["zero_rope"] = True
    if head_major:
        assert not (window or qblock_kpool), "head-major runs the plain fused op"
        op_name += "_heads"

    # custom_jax_kernel reads this function's signature: every tensor has to
    # be a positional parameter annotated ``jax.Array``. The JAX step cannot be
    # passed in directly, because it has keyword-only arguments and does not
    # take cu_kv_lens or v_scale. This wrapper adapts one to the other.
    def _wrapped(
        ql_nope: jax.Array,
        q_pe: jax.Array,
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        cache_nope: jax.Array,
        cache_rope: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        cu_kv_lens: jax.Array,
        distribution: jax.Array,
        sm_scale: float,
        k_scale: Optional[float],
        v_scale: Optional[float],
        topk_indices: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        if window:
            return sparse_mla_prefill_window(
                ql_nope,
                q_pe,
                new_kv_c,
                new_k_pe,
                cache_nope,
                cache_rope,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                topk_indices,
                sm_scale=sm_scale,
                k_scale=k_scale,
            )
        if qblock_kpool == 1:
            return sparse_mla_prefill_fused_tokens(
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
            )
        if head_major:
            tokens, heads, width = ql_nope.shape
            out, cache_nope, cache_rope = sparse_mla_attention_fused(
                ql_nope.reshape(heads, tokens, width),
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
                head_major=True,
                **chunk_kwargs,
            )
            return out.reshape(tokens, heads, out.shape[-1]), cache_nope, cache_rope
        return sparse_mla_attention_fused(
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
            **chunk_kwargs,
        )

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "sm_scale", "k_scale", "v_scale"),
        # The kernel updates both caches in place: its outputs 1 and 2 are the
        # same buffers as the cache_nope and cache_rope inputs. This only works
        # when each cache is a whole tensor, not a view of a larger one.
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 1, rope_argnum: 2},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name,
        mutates_args=("cache_nope", "cache_rope"),
        device_types=["tpu"],
    )
    def custom_op(
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        cache_nope: torch.Tensor,
        cache_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        cu_kv_lens: torch.Tensor,
        distribution: torch.Tensor,
        sm_scale: float,
        k_scale: Optional[float],
        v_scale: Optional[float],
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        # The first call with a new shape compiles the kernel. In this process
        # JAX has no TPU device of its own (torch_tpu owns the device), so
        # Pallas cannot find out which TPU it is compiling for. This context
        # gives it the answer.
        with tpu_info_for_cpu_export():
            output, _updated_nope, _updated_rope = jax_kernel(
                ql_nope,
                q_pe,
                new_kv_c,
                new_k_pe,
                cache_nope,
                cache_rope,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                sm_scale,
                k_scale,
                v_scale,
                topk_indices,
            )
        return output

    # Shape-only version for torch.compile tracing: same shape as the queries.
    def _fake_impl(ql_nope: torch.Tensor, *args, **kwargs):
        return torch.empty_like(ql_nope)

    custom_op.register_fake(_fake_impl)

    _PALLAS_SPARSE_MLA_OPS[key] = custom_op
    return custom_op


_FUSED_OUT_DIM = 512


def _build_loop_dual_bank_op(head_major: bool = False):
    """Register the GLM LoopLM later-cycle Pallas dual-bank step once."""
    op_name = "sglang_tpu_pallas::sparse_mla_loop_dual_bank"
    if head_major:
        op_name += "_heads"
    if op_name in _PALLAS_SPARSE_MLA_OPS:
        return _PALLAS_SPARSE_MLA_OPS[op_name]

    import jax

    from sglang_tpu.attention.pallas.mla_sparse_fused import sparse_mla_loop_dual_bank

    def _wrapped(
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
        sm_scale: float,
        k_scale: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        if head_major:
            tokens, heads, width = ql_nope.shape
            out, cache_nope, cache_rope = sparse_mla_loop_dual_bank(
                ql_nope.reshape(heads, tokens, width),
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
                head_major=True,
            )
            return out.reshape(tokens, heads, out.shape[-1]), cache_nope, cache_rope
        return sparse_mla_loop_dual_bank(
            ql_nope,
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
        )

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = torch.tpu.pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "sm_scale", "k_scale"),
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 1, rope_argnum: 2},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("cache_nope", "cache_rope"), device_types=["tpu"]
    )
    def custom_op(
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        cache_nope: torch.Tensor,
        cache_rope: torch.Tensor,
        prefix_nope: torch.Tensor,
        prefix_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        prefix_topk: torch.Tensor,
        window_topk: torch.Tensor,
        sm_scale: float,
        k_scale: float,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            output, _updated_nope, _updated_rope = jax_kernel(
                ql_nope,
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
                sm_scale,
                k_scale,
            )
        return output

    custom_op.register_fake(
        lambda ql_nope, *args, **kwargs: ql_nope.new_empty(
            (*ql_nope.shape[:-1], _FUSED_OUT_DIM)
        )
    )
    _PALLAS_SPARSE_MLA_OPS[op_name] = custom_op
    return custom_op


def _build_loop_dual_bank_window_op():
    """Register the token-split window variant of ``sparse_mla_loop_dual_bank``."""
    op_name = "sglang_tpu_pallas::sparse_mla_loop_dual_bank_window"
    if op_name in _PALLAS_SPARSE_MLA_OPS:
        return _PALLAS_SPARSE_MLA_OPS[op_name]

    import jax

    from sglang_tpu.attention.pallas.mla_sparse_fused import (
        sparse_mla_loop_dual_bank_window,
    )

    def _wrapped(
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
        attend_cu_q_lens: jax.Array,
        distribution: jax.Array,
        prefix_topk: jax.Array,
        window_topk: jax.Array,
        sm_scale: float,
        k_scale: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return sparse_mla_loop_dual_bank_window(
            ql_nope,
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
            attend_cu_q_lens,
            distribution,
            prefix_topk,
            window_topk,
            sm_scale=sm_scale,
            k_scale=k_scale,
        )

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = torch.tpu.pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "sm_scale", "k_scale"),
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 1, rope_argnum: 2},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("cache_nope", "cache_rope"), device_types=["tpu"]
    )
    def custom_op(
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        cache_nope: torch.Tensor,
        cache_rope: torch.Tensor,
        prefix_nope: torch.Tensor,
        prefix_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        attend_cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        prefix_topk: torch.Tensor,
        window_topk: torch.Tensor,
        sm_scale: float,
        k_scale: float,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            output, _updated_nope, _updated_rope = jax_kernel(
                ql_nope,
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
                attend_cu_q_lens,
                distribution,
                prefix_topk,
                window_topk,
                sm_scale,
                k_scale,
            )
        return output

    custom_op.register_fake(
        lambda ql_nope, *args, **kwargs: ql_nope.new_empty(
            (*ql_nope.shape[:-1], _FUSED_OUT_DIM)
        )
    )
    _PALLAS_SPARSE_MLA_OPS[op_name] = custom_op
    return custom_op


def _has_zero_rope(hf_config) -> bool:
    """Whether the model has no rope (``qk_rope_head_dim == 0``, GLM-5.3-Flash).

    Such a model attends with an identically-zero rope lane
    (``_mla_kernel_args``), so the rope cache, allocated zeroed, never needs
    writing or reading.
    """
    rope_dim = getattr(hf_config, "qk_rope_head_dim", None)
    if rope_dim is None:
        text_config = getattr(hf_config, "text_config", None) or hf_config
        rope_dim = getattr(text_config, "qk_rope_head_dim", None)
    return rope_dim == 0


def _dcp_global_kv_lens(backend, forward_batch: ForwardBatch) -> torch.Tensor:
    # The fused draft loop runs every step on step 0's metadata and passes
    # each step's absolute (global) KV length in-graph.
    draft_kv_lens = getattr(forward_batch.spec_info, "rpa_draft_kv_lens", None)
    if draft_kv_lens is not None:
        return draft_kv_lens
    return backend.forward_metadata.dcp_kv_lens_global


def _index_kv_lens(backend, forward_batch: ForwardBatch) -> torch.Tensor:
    if backend._dcp > 1:
        return _dcp_global_kv_lens(backend, forward_batch)
    return backend._kv_lens(forward_batch)


def _index_page_indices(backend) -> torch.Tensor:
    # Sharded DCP index keys (SGLANG_TPU_DCP_SHARDED_INDEX) share the latents'
    # stripe table; the replicated ones span the allocator's whole slot space.
    # getattr: tests drive these methods on stand-in backends.
    if backend._dcp > 1 and not getattr(backend, "_dcp_sharded_index", False):
        return backend.forward_metadata.dcp_index_page_indices
    return backend.forward_metadata.page_indices


def _kpool_query_bound(metadata, *, num_tokens: int) -> int:
    """Static per-request new-token bound for fused kpool pooling.

    Decode carries one row per request. Verify and draft extend carry exactly
    ``decode_query_size`` rows when it is above 1: _forward_decode_query_size
    only reports it for uniform batches, and it is already a compiled-graph
    constant for the attention kernel. Ragged extend keeps the token bucket.
    """
    if metadata.decode_query_size > 1 or metadata.segments == "decode":
        return min(metadata.decode_query_size, num_tokens)
    return num_tokens


# Token split: fewer rows per rank than this would make the SparseCore top-k
# pick a different partition than the unsplit call (_pick_partition depends
# on the row count below 32), so rows could be ordered or tie-broken
# differently. The split is skipped there.
_TOKEN_SPLIT_MIN_ROWS_PER_RANK = 32


def _assemble_split_rows(
    local_rows: torch.Tensor, rank: torch.Tensor, world: int, all_reduce
) -> torch.Tensor:
    """Put the ranks' ``i32[R, topk]`` row slices together in rank order.

    An all-reduce (sum), not an all-gather: each rank writes its slice plus 1
    (the -1 padding becomes 0) into its own slot of a zero ``[world, R, topk]``
    buffer, and the sum minus 1 is every rank's slice in rank order. Exact on
    int32. XLA's all-gather of these rows (32 MiB at T=4096) in the compiled
    prefill graph delivered wrong rows on TPU (13L TP8 and 93L TP32), with and
    without the SparseCore all-gather offload; this all-reduce was bit-exact
    against the unsplit indexer on both.
    """
    mine = (torch.arange(world, device=local_rows.device) == rank).view(world, 1, 1)
    buf = torch.where(
        mine, (local_rows + 1).unsqueeze(0), torch.zeros_like(local_rows).unsqueeze(0)
    ).to(torch.int32)
    buf = all_reduce(buf)
    return (buf - 1).reshape(world * local_rows.shape[0], local_rows.shape[1])


def _dcp_all_gather(
    x: torch.Tensor,
    group,
    world_size: int,
    dcp_rank: torch.Tensor,
    dim: int = 0,
) -> torch.Tensor:
    """Gather ``x`` along ``dim`` across the DCP group in rank order."""
    if world_size == 1:
        return x
    if _use_native_all_gather():
        return group.all_gather(x.contiguous(), dim=dim).contiguous()
    return _all_reduce_gather(x, group, world_size, dcp_rank, dim=dim)


def _topk_rows_leave_layer(forward_batch: ForwardBatch) -> bool:
    """Whether this forward's top-k rows are read outside the layer: MTP top-k
    sharing (IndexTopKShareState publishes them) or the indexer top-k
    capturer. A layer must then return every row of the whole top-k."""
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer

    spec_info = getattr(forward_batch, "spec_info", None)
    return (
        getattr(forward_batch, "reuse_dsa_topk_indices", False)
        or getattr(spec_info, "dsa_seed_topk_capture", None) is not None
        or get_global_indexer_capturer() is not None
    )


def _dcp_seed_select_only(
    forward_batch: ForwardBatch, kv_lens: torch.Tensor
) -> Optional[torch.Tensor]:
    """When the only consumer outside the layer is an MTP prefill seed capture
    of one row per request (``dsa_seed_topk_select``), return that ``[bs]``
    index vector so the full ``[T, ...]`` batch can stay on the fast owned-row
    path and only the ``bs`` seed rows run the global all-gather + merge."""
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer

    if (
        getattr(forward_batch, "reuse_dsa_topk_indices", False)
        or get_global_indexer_capturer() is not None
        or not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
    ):
        return None
    spec_info = getattr(forward_batch, "spec_info", None)
    if spec_info is None or getattr(spec_info, "dsa_seed_topk_capture", None) is None:
        return None
    select = getattr(spec_info, "dsa_seed_topk_select", None)
    if select is None or select.shape[0] != kv_lens.shape[0]:
        return None
    return select


def _split_pool(pool):
    """The TPU split MLA pool behind a hybrid linear-attention model's pool."""
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

    return pool.full_kv_pool if isinstance(pool, HybridLinearKVPool) else pool


class TpuPallasSparseMlaAttnBackend(TpuPallasMlaAttnBackend):
    """``pallas_tpu_mla`` with sparse attention: it runs the DSA indexer too."""

    # Later loop cycles attend their paired prefix layer (_forward_loop_later_cycle).
    supports_loop_prefix_attention = True
    # Set by _build_kernel_op under the q-block opt-in.
    _prefill_op = None
    # Set by _init_dcp_sharded_index under SGLANG_TPU_DCP_SHARDED_INDEX.
    _dcp_sharded_index = False
    runs_own_dcp_forward = True
    # Target verify needs nothing of its own under DCP. Its W rows per request
    # reach _forward_mla_dcp as ragged queries (cu_q_lens), as an extend's do:
    # the indexer selects global positions <= seq_len + i for each row, and
    # sparse_mla_attention_dcp writes the rows' latents at seq_len + i in the
    # owning stripe before attending. The global lengths must count the rows
    # (_build_metadata_host).
    runs_dcp_target_verify = True
    _attn_split_pg = None
    _split_xla_a2a = False
    _padded_query_op = None
    _padded_query_attn = None
    _window_query_unpack_op = None
    _fused_q_min_rows = 0
    _head_major_op = None
    _head_major_ok = False
    _head_major_out = False
    _tail_layer = None
    _tail_inputs = None
    _tail_query = None

    def __init__(
        self, model_runner: "ModelRunner", speculative_step_id: int = 0
    ) -> None:
        hf_config = model_runner.model_config.hf_config
        # Set before super().__init__(), which calls _build_kernel_op().
        self._kpool = get_dsa_index_kpool(hf_config)
        self._zero_rope = _has_zero_rope(hf_config)
        super().__init__(model_runner, speculative_step_id)
        self._topk = get_dsa_index_topk(hf_config)
        self.raw_ring_pages_cnt = 0
        if self._kpool > 1:
            self._kpool_width = topk_row_width(hf_config)
            self._index_topk_op = build_dsa_kpool_topk_op()
            pool = _split_pool(self.token_to_kv_pool)
            self.raw_ring_pages_cnt = pool.raw_ring_pages_cnt
            pool.attach_raw_ring(self.req_to_token_pool.req_to_token.shape[0])
        else:
            self._index_topk_op = build_dsa_index_topk_op()
        self._init_indexer_token_split()
        self._init_attention_token_split()
        self._init_dcp()
        self._init_prefill_fused_query()

    def _init_dcp(self) -> None:
        """Build the DCP attention op; the base class set up the DCP group."""
        from sglang.srt.runtime_context import get_parallel

        self._dcp_replicate_q_proj = bool(get_parallel().dcp_replicate_q_proj)
        if self._dcp == 1:
            return
        if self._prefill_op is not None:
            # TODO(RFC #2441): Supports SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL with DCP
            logger.info(
                "Decode context parallelism: SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_"
                "PREFILL is ignored"
            )
            self._prefill_op = None
        share = -(-self._topk // self._dcp)
        owned_width = -(-2 * share // 128) * 128
        self._dcp_op = build_sparse_mla_dcp_op(
            dcp_size=self._dcp,
            zero_rope=self._zero_rope,
            kpool=self._kpool,
            owned_width=owned_width,
        )
        if tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.get():
            self._init_dcp_sharded_index()

    def _init_dcp_sharded_index(self) -> None:
        """SGLANG_TPU_DCP_SHARDED_INDEX: the index keys are page-striped like
        the latents (dsa_index_dcp), for both plain DSA and pooled (kpool)."""
        pool = _split_pool(self.token_to_kv_pool)
        if getattr(pool, "index_dcp", 1) != 1:
            raise RuntimeError(
                "SGLANG_TPU_DCP_SHARDED_INDEX is on, but the KV pool replicates "
                f"the index keys over {pool.index_dcp} DCP ranks."
            )
        self._dcp_sharded_index = True
        # Rank r holds the r-th page_size run of every widened page, as the
        # latent stripe does (sparse_mla_attention_dcp).
        interleave = self.page_size
        if self._kpool > 1:
            self._kpool_topk_dcp_op = build_dsa_kpool_topk_dcp_op(self._dcp, interleave)
            if getattr(self, "_kpool_expand_op", None) is None:
                self._kpool_expand_op = build_dsa_kpool_expand_op()
        else:
            self._index_topk_dcp_op = build_dsa_index_topk_dcp_op(self._dcp, interleave)
        self._dcp_kpool_row_split = self._init_dcp_kpool_row_split()
        logger.info(
            "DSA indexer under DCP sharded index: dcp=%d, kpool=%d, "
            "prefill row-slice exchange %s.",
            self._dcp,
            self._kpool,
            self._dcp_kpool_row_split,
        )
        self._topk_merge_dcp_op = build_dsa_topk_merge_dcp_op()
        self._topk_threshold_merge_dcp_op = build_dsa_topk_threshold_merge_dcp_op()

    def _init_dcp_kpool_row_split(self) -> bool:
        """Whether prefill exchanges row slices via one-shot all-to-all:
        the one-shot all-to-all addresses peers by mesh position, so the DCP
        group must be the whole world in rank order. Otherwise prefill uses
        the all-gather merge."""
        import torch.distributed as dist

        if (
            not dist.is_initialized()
            or dist.get_world_size() != self._dcp
            or self._dcp_rank != dist.get_rank()
        ):
            return False
        from sglang_tpu.oneshot_collectives import get_oneshot_all_to_all_op

        get_oneshot_all_to_all_op(self._dcp)  # build before torch.compile traces
        self._kpool_cuts_op = build_dsa_kpool_slice_cuts_dcp_op(self._dcp)
        if self._kpool > 1:
            self._kpool_cut_rows_op = build_dsa_kpool_cut_rows_dcp_op()
        else:
            self._dcp_cut_indices_op = build_dsa_cut_indices_dcp_op()
        return True

    def _init_prefill_fused_query(self) -> None:
        """SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS: prefill fused query op."""
        min_rows = tpu_envs.SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS.get()
        if not min_rows:
            return
        if self._prefill_op is not None or self._zero_rope:
            raise ValueError(
                "SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS needs rope and no q-block prefill op"
            )
        from sglang_tpu.attention.pallas.mla_sparse.query_prep_ops import (
            build_padded_query_op,
        )

        if self._padded_query_op is None:
            self._padded_query_op = build_padded_query_op(
                head_major=True, token_major=True
            )
        self._fused_q_min_rows = min_rows
        if tpu_envs.SGLANG_TPU_MLA_FUSED_VC_O_PROJ_MIN_TOKENS.get() > 0:
            self._head_major_op = _build_pallas_sparse_mla_kernel_op(head_major=True)

    def padded_query_eligible(
        self, forward_batch: ForwardBatch, num_tokens: int, rotary_emb
    ) -> bool:
        from sglang.srt.layers.rotary_embedding.rope_variant import (
            DeepseekScalingRotaryEmbedding,
        )

        self._head_major_ok = False
        if not (
            self._padded_query_op is not None
            and isinstance(rotary_emb, DeepseekScalingRotaryEmbedding)
            and rotary_emb.rotary_dim == rotary_emb.head_size
        ):
            return False
        if self._attention_split_rows(forward_batch, num_tokens):
            return getattr(self, "_window_query_unpack_op", None) is not None
        fused = 0 < self._fused_q_min_rows <= num_tokens
        self._head_major_ok = fused and self._head_major_op is not None
        return fused

    def build_padded_query(
        self,
        *,
        q: torch.Tensor,
        w_kc: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb,
    ) -> torch.Tensor:
        cos_sin, rot = rotary_emb.tpu_rope_tables(positions)
        assert cos_sin.dtype == q.dtype, (cos_sin.dtype, q.dtype)
        cos_sin, rot = cos_sin.contiguous(), rot.to(q.dtype).contiguous()
        self._padded_query_attn = None
        return self._padded_query_op(
            q.reshape(q.shape[0], -1).contiguous(), w_kc.contiguous(), cos_sin, rot
        )

    def build_padded_query_and_key(
        self,
        *,
        q: torch.Tensor,
        k_pe: torch.Tensor,
        w_kc: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._tail_inputs is not None:
            tail = self._take_tail_query()
            if tail is not None:
                return tail[0], tail[1].view(k_pe.shape)
            q = self._tail_inputs[2]()
            self._tail_inputs = None
        if self._takes_head_major(q):
            return self._build_heads_query(
                q=q, k_pe=k_pe, w_kc=w_kc, positions=positions, rotary_emb=rotary_emb
            )
        from sglang_tpu.attention.pallas.mla_sparse.query_prep_ops import (
            build_padded_key_query_op,
        )

        cos_sin, rot = rotary_emb.tpu_rope_tables(positions)
        assert cos_sin.dtype == q.dtype, (cos_sin.dtype, q.dtype)
        self._padded_query_attn = None
        use_hm = self._fused_q_min_rows > 0
        query, key = build_padded_key_query_op(head_major=use_hm, token_major=use_hm)(
            q.reshape(q.shape[0], -1).contiguous(),
            w_kc.contiguous(),
            cos_sin.contiguous(),
            rot.to(q.dtype).contiguous(),
            k_pe.reshape(k_pe.shape[0], -1).contiguous(),
        )
        return query, key.view(k_pe.shape)

    def arm_tail_query(
        self, *, attn, positions: torch.Tensor, forward_batch: ForwardBatch, prev_topk
    ) -> None:
        self._tail_layer = None
        if (
            tpu_envs.SGLANG_TPU_DSA_INDEX_TAIL_QUERY.get()
            and attn.use_dsa
            and attn.should_run_indexer(prev_topk)
        ):
            self._tail_layer = (attn, positions, forward_batch)

    def disarm_tail_query(self) -> None:
        self._tail_layer = self._tail_inputs = self._tail_query = None

    def take_tail_q_b(self, *, attn, q_lora: torch.Tensor, q_b) -> bool:
        from sglang.srt.layers.layer_boundary import get_attn_tp_context
        from sglang_tpu.fp8_linear import fp8_rows_gemm_applies, mla_vc_o_proj_applies
        from sglang_tpu.hooks.mla_padded_query import plain_absorbed_query

        if self._tail_layer is None or self._tail_layer[0] is not attn:
            return False
        _, _, forward_batch = self._tail_layer
        tokens = q_lora.shape[0]
        w_qb = attn.q_b_proj.weight
        if not (
            q_lora.dtype == torch.bfloat16
            and self._kpool <= 1
            and not self._indexer_split_rows(forward_batch, tokens)
            and fp8_rows_gemm_applies(q_lora, w_qb, attn.q_b_proj.weight_scale)
            and plain_absorbed_query(attn)
            and self.padded_query_eligible(forward_batch, tokens, attn.rotary_emb)
            and self._head_major_ok
            and mla_vc_o_proj_applies(
                tokens=tokens,
                lat=attn.kv_lora_rank,
                dtype=q_lora.dtype,
                w_vc=attn.w_vc,
                o_proj=attn.o_proj,
            )
        ):
            return False
        latent = get_attn_tp_context().fetch_qkv_latent()
        k_pe = latent[..., attn.q_lora_rank + attn.kv_lora_rank :]
        self._tail_inputs = (q_lora, k_pe, q_b)
        return True

    def _index_topk_tail(
        self,
        forward_batch,
        *,
        layer_id,
        query,
        key,
        head_weights,
        weight_scale,
        key_store,
    ) -> torch.Tensor:
        from sglang_tpu.dsa_indexer_tpu import build_dsa_index_topk_tail_op

        assert self._tail_query is None, "an unconsumed tail query"
        attn, positions, _ = self._tail_layer
        q_lora, k_pe, _ = self._tail_inputs
        metadata = self.forward_metadata
        cos_sin, rot = attn.rotary_emb.tpu_rope_tables(positions)
        assert cos_sin.dtype == q_lora.dtype, (cos_sin.dtype, q_lora.dtype)
        rows, out, roped = build_dsa_index_topk_tail_op()(
            query.contiguous(),
            key.contiguous(),
            head_weights.contiguous(),
            self.token_to_kv_pool.get_index_key_cache(layer_id),
            self._kv_lens(forward_batch),
            metadata.page_indices,
            metadata.cu_q_lens,
            metadata.distribution,
            q_lora.contiguous(),
            attn.q_b_proj.weight,
            attn.q_b_proj.weight_scale.reshape(-1).float(),
            attn.w_kc.contiguous(),
            cos_sin.contiguous(),
            rot.to(q_lora.dtype).contiguous(),
            k_pe.reshape(k_pe.shape[0], -1).contiguous(),
            weight_scale,
            self._topk,
            metadata.decode_query_size,
            metadata.segments,
            key_store,
        )
        self._tail_query = (out, roped)
        return rows

    def _take_tail_query(self):
        tail, self._tail_query = self._tail_query, None
        if tail is None:
            return None
        assert not self._head_major_out, "an unconsumed head-major query"
        self._tail_inputs = None
        self._padded_query_attn = None
        self._head_major_ok = False
        self._head_major_out = True
        return tail

    def _takes_head_major(self, q: torch.Tensor) -> bool:
        from sglang_tpu.fp8_linear import mla_vc_o_proj_applies

        ok, self._head_major_ok = self._head_major_ok, False
        attn = self._padded_query_attn
        return ok and mla_vc_o_proj_applies(
            tokens=q.shape[0],
            lat=attn.kv_lora_rank,
            dtype=q.dtype,
            w_vc=attn.w_vc,
            o_proj=attn.o_proj,
        )

    def _build_heads_query(self, *, q, k_pe, w_kc, positions, rotary_emb):
        from sglang_tpu.attention.pallas.mla_sparse.query_prep_ops import (
            build_key_rope_op,
            build_padded_heads_query_op,
        )

        cos_sin, rot = rotary_emb.tpu_rope_tables(positions)
        assert cos_sin.dtype == q.dtype, (cos_sin.dtype, q.dtype)
        assert not self._head_major_out, "an unconsumed head-major query"
        self._padded_query_attn = None
        self._head_major_out = True
        args = (
            q.reshape(q.shape[0], -1).contiguous(),
            w_kc.contiguous(),
            cos_sin.contiguous(),
            rot.to(q.dtype).contiguous(),
        )
        key = build_key_rope_op()(
            k_pe.reshape(k_pe.shape[0], -1).contiguous(), args[2], args[3]
        )
        return build_padded_heads_query_op(with_key=False)(*args), key.view(k_pe.shape)

    def _take_head_major(self) -> bool:
        from sglang_tpu.fp8_linear import mark_head_major_latent

        head_major, self._head_major_out = self._head_major_out, False
        if head_major:
            mark_head_major_latent()
        return head_major

    def _mla_kernel_args(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        q_rope: Optional[torch.Tensor],
        k_rope: Optional[torch.Tensor],
        kv_lens: Optional[torch.Tensor] = None,
        page_indices: Optional[torch.Tensor] = None,
        q_head_num: Optional[int] = None,
    ) -> tuple:
        if q.shape[-1] == layer.v_head_dim:
            return TpuPallasMlaAttnBackend._mla_kernel_args(
                self,
                q=q,
                k=k,
                layer=layer,
                forward_batch=forward_batch,
                q_rope=q_rope,
                k_rope=k_rope,
                kv_lens=kv_lens,
                page_indices=page_indices,
                q_head_num=q_head_num,
            )
        args = TpuPallasMlaAttnBackend._mla_kernel_args(
            self,
            q=q[..., : layer.v_head_dim],
            k=k,
            layer=layer,
            forward_batch=forward_batch,
            q_rope=q_rope,
            k_rope=k_rope,
            kv_lens=kv_lens,
            page_indices=page_indices,
            q_head_num=q_head_num,
        )
        if getattr(self, "_fused_q_min_rows", 0):
            return (q.contiguous(), *args[1:])
        return (q.contiguous(), None, *args[2:])

    def _init_attention_token_split(self) -> None:
        """Set up SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT (on the indexer split)."""
        self._attn_split_world = 0
        self._split_xla_a2a = False
        self._attn_split_pg = None
        if not tpu_envs.SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.get():
            return
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel

        world = dist.get_world_size()
        self._split_xla_a2a = tpu_envs.SGLANG_TPU_DSA_TOKEN_SPLIT_XLA_A2A.get()
        tp = self._idx_split_size
        if self._kpool > 1 or self._idx_split_group is None or tp <= 1:
            raise RuntimeError(
                "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT needs plain DSA "
                "(index kpool 1) and attn_tp_size > 1."
            )
        if self._dcp > 1:
            raise RuntimeError(
                "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT splits prefill "
                "attention over the attention-TP ranks, whose KV caches hold "
                "different stripes under decode context parallelism."
            )
        if tp != world or get_parallel().attn_tp_rank != dist.get_rank():
            if not self._split_xla_a2a:
                raise RuntimeError(
                    "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT with attn_tp < world "
                    "requires SGLANG_TPU_DSA_TOKEN_SPLIT_XLA_A2A=1."
                )
            self._attn_split_pg = get_parallel().attn_tp_group.device_group
        from sglang_tpu.oneshot_collectives import (
            get_oneshot_all_to_all_op,
            get_xla_all_to_all_op,
        )

        if self._attn_split_pg is None:
            if self._split_xla_a2a:
                get_xla_all_to_all_op(tp, 0, 1)
                get_xla_all_to_all_op(tp, 1, 0)
            else:
                get_oneshot_all_to_all_op(tp)
        self._window_op = _build_pallas_sparse_mla_kernel_op(window=True)
        self._attn_split_world = tp
        if (
            tpu_envs.SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY.get()
            and self._window_query_unpack_op is None
            and self._attn_split_pg is None
            and self._split_xla_a2a
        ):
            from sglang_tpu.attention.pallas.mla_sparse.query_prep_ops import (
                build_padded_query_op,
                build_window_query_unpack_op,
            )

            self._padded_query_op = build_padded_query_op()
            self._window_query_unpack_op = build_window_query_unpack_op()
            get_xla_all_to_all_op(tp, 0, 0)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if self._dcp > 1 and forward_batch.forward_mode.is_mixed():
            # The base DCP metadata re-splits a mixed batch's distribution in
            # the batched RPA kernel's terms, which the MLA kernels read
            # differently.
            raise NotImplementedError(
                "Decode context parallelism with pallas_tpu_mla_sparse does not "
                "run mixed prefill + decode batches; disable --enable-mixed-chunk."
            )
        super().init_forward_metadata(forward_batch)
        if self.raw_ring_pages_cnt:
            self.forward_metadata.raw_ring_slots = self._raw_ring_slots(forward_batch)
        if self._dcp > 1:
            self._rebind_dcp_metadata()

    def _rebind_dcp_metadata(self) -> None:
        """Build the replicated indexer's page table under DCP."""
        # getattr: tests drive these methods on stand-in backends.
        if getattr(self, "_dcp_sharded_index", False):
            # The sharded index keys share the latents' stripe: the indexer
            # reads page_indices with the global lengths (_index_page_indices).
            return
        metadata = self.forward_metadata
        metadata.dcp_index_page_indices = index_page_indices(
            metadata.page_indices,
            num_seqs=metadata.cu_q_lens.shape[0] - 1,
            dcp=self._dcp,
        )

    def _raw_ring_slots(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """[rows] request slots on device; _raw_ring_args scales them in-graph."""
        from sglang_tpu.cp_forward import get_tpu_cp_layout

        if get_tpu_cp_layout(forward_batch) is not None:
            raise NotImplementedError(
                "The pooled indexer's raw ring addresses one row per request; "
                "prefill context parallelism runs two pseudo-rows per request."
            )
        return forward_batch.req_pool_indices.to(
            forward_batch.seq_lens.device, non_blocking=True
        )

    def _raw_ring_args(self) -> tuple[torch.Tensor, int]:
        """(raw_page_base, raw_ring_pages_cnt) for the pooled indexer ops. Without a
        ring the op ignores the base, so kv_lens stands in as an i32[rows] input."""
        metadata = self.forward_metadata
        if self.raw_ring_pages_cnt:
            base = metadata.raw_ring_slots.to(torch.int32) * self.raw_ring_pages_cnt
            return base, self.raw_ring_pages_cnt
        return metadata.kv_lens, 0

    def _init_indexer_token_split(self) -> None:
        """Set up the DSA indexer token split (always on with attn-TP > 1)."""
        self._idx_split_group = None
        self._idx_split_size = 1
        self._idx_split_min_tokens = 0
        self._index_topk_split_op = None
        self._kpool_expand_op = None
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        group = parallel.attn_tp_group
        if group.world_size <= 1:
            return
        # Each rank scores the rows of slot attn_tp_rank, and the all-reduce
        # lays the slots out in group-rank order: the two must agree.
        if group.rank_in_group != parallel.attn_tp_rank:
            raise RuntimeError(
                "DSA indexer token split: attention-TP rank "
                f"{parallel.attn_tp_rank} is rank {group.rank_in_group} of its "
                "group; the gathered rows would be out of order."
            )
        self._idx_split_group = group
        self._idx_split_size = group.world_size
        self._idx_split_min_tokens = max(
            tpu_envs.SGLANG_TPU_DSA_INDEXER_TOKEN_SPLIT_MIN_TOKENS.get(),
            _TOKEN_SPLIT_MIN_ROWS_PER_RANK * group.world_size,
        )
        if self._kpool > 1:
            # Pooled indexer: the ranks exchange picked pools (topk // kpool
            # per row), not token rows, and expand them after the all-reduce.
            self._index_topk_split_op = build_dsa_kpool_topk_split_op()
            self._kpool_expand_op = build_dsa_kpool_expand_op()
        else:
            self._index_topk_split_op = build_dsa_index_topk_split_op()

    def _indexer_split_rows(self, forward_batch: ForwardBatch, num_tokens: int) -> int:
        """Rows per rank for the indexer token split, or 0 to run unsplit.

        A trace-time (static) decision: every rank sees the same token bucket,
        forward mode and metadata, so all ranks take the same branch and the
        all-reduce always has every rank.
        """
        # getattr: tests build the backend without __init__.
        if getattr(self, "_idx_split_group", None) is None:
            return 0
        if not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed():
            return 0  # decode, idle, target verify, draft extend
        if self.forward_metadata.decode_query_size != 1:
            return 0
        if num_tokens < self._idx_split_min_tokens:
            return 0
        tp = self._idx_split_size
        # Multiple of 8: whole sublanes, and a multiple of the decode pass's
        # 4-sequence group so a window never cuts one (MIXED batches).
        rows = -(-num_tokens // tp)  # ceil
        rows = -(-rows // 8) * 8
        if rows < _TOKEN_SPLIT_MIN_ROWS_PER_RANK:
            return 0
        return rows

    def _attention_split_rows(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> int:
        """Rows per rank for the attention token split, or 0 to attend unsplit.

        Static per trace, like _indexer_split_rows: prefill batches the
        indexer splits and the per-query kernel would attend. Batches the
        query-blocked kernel takes keep it.
        """
        # getattr: tests build the backend without __init__.
        if not getattr(self, "_attn_split_world", 0):
            return 0
        if not forward_batch.forward_mode.is_extend_without_speculative():
            return 0
        # Rows that leave the layer must be the whole batch's.
        if _topk_rows_leave_layer(forward_batch):
            return 0
        rows = self._indexer_split_rows(forward_batch, num_tokens)
        if not rows or self._prefill_takes_qblock(num_tokens):
            return 0
        return rows

    def _prefill_takes_qblock(self, num_tokens: int) -> bool:
        """Whether this prefill batch goes through the query-blocked kernel."""
        if self._prefill_op is None:
            return False
        from sglang_tpu.attention.pallas.mla_sparse_fused import (
            qblock_tokens_supported,
        )

        metadata = self.forward_metadata
        pages_per_seq = metadata.page_indices.shape[0] // (
            metadata.cu_q_lens.shape[0] - 1
        )
        return qblock_tokens_supported(num_tokens, pages_per_seq, self.page_size)

    def _build_kernel_op(self):
        # The base class constructor calls this to set self._op. The q-block
        # opt-in adds a prefill op: decode, verify and draft extend keep the
        # per-query kernel.
        self._prefill_op = None
        zero_rope = self._zero_rope
        if not tpu_envs.SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL.get():
            return _build_pallas_sparse_mla_kernel_op(zero_rope=zero_rope)
        if self._kpool == 1:
            # Plain DSA: token-bitmap q-block prefill. Its fallback (short or
            # long-context batches) and the decode op keep the default chunk.
            self._prefill_op = _build_pallas_sparse_mla_kernel_op(1)
            return _build_pallas_sparse_mla_kernel_op(zero_rope=zero_rope)
        from sglang_tpu.attention.pallas.mla_sparse_fused import (
            QBLOCK_GATHER_CHUNK_TOKENS,
        )

        self._prefill_op = _build_pallas_sparse_mla_kernel_op(
            self._kpool, QBLOCK_GATHER_CHUNK_TOKENS, zero_rope=zero_rope
        )
        return _build_pallas_sparse_mla_kernel_op(
            0, QBLOCK_GATHER_CHUNK_TOKENS, zero_rope=zero_rope
        )

    def forward_indexer(
        self,
        indexer: "Indexer",
        *,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
    ) -> torch.Tensor:
        """Run one layer's indexer. ``Indexer.forward_tpu`` calls this."""
        if self._kpool > 1:
            return kpool_indexer_forward(
                indexer,
                backend=self,
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                layer_id=layer_id,
            )
        return indexer_forward(
            indexer,
            backend=self,
            x=x,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
        )

    def index_takes_quantized_query(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> bool:
        return self._kpool <= 1 and not self._indexer_split_rows(
            forward_batch, num_tokens
        )

    def index_topk(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,  # [num_tokens, index_n_heads, index_head_dim]
        key: torch.Tensor,  # [num_tokens, index_head_dim]
        head_weights: torch.Tensor,  # [num_tokens, index_n_heads]
        weight_scale: float,
        key_store: str = "xla",
    ) -> torch.Tensor:
        """Run one layer's indexer: store its index keys, return its top-k rows.

        Returns ``i32[num_tokens, index_topk]``, or only this rank's window of
        rows under the attention token split. Each row lists the chosen key
        positions, counted from the start of the token's own sequence. The
        chosen positions come first and the rest of the row is ``-1``.
        Under DCP with sharded index keys, see ``_index_topk_dcp``.
        """
        # getattr: tests drive these methods on stand-in backends.
        if getattr(self, "_dcp_sharded_index", False):
            return self._index_topk_dcp(
                forward_batch=forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                head_weights=head_weights,
                weight_scale=weight_scale,
            )
        metadata = self.forward_metadata
        num_tokens = query.shape[0]
        split_rows = self._indexer_split_rows(forward_batch, num_tokens)
        if split_rows:
            return self._index_topk_token_split(
                forward_batch=forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                head_weights=head_weights,
                weight_scale=weight_scale,
                key_store=key_store,
                split_rows=split_rows,
            )
        # The torch-to-JAX bridge passes raw buffers, so a tensor with strides
        # would be read wrongly. contiguous() makes each input dense.
        stride_shards = int(
            os.environ.get("SGLANG_TPU_DSA_DECODE_INDEX_STRIDE_SHARDS", "0")
        )
        if (
            stride_shards > 1
            and self._dcp == 1
            and (metadata.segments == "decode" or metadata.decode_query_size > 1)
            and num_tokens <= 16
            and getattr(self, "_tail_inputs", None) is None
        ):
            from sglang.srt.layers.dp_attention import _rank_tensor
            from sglang.srt.runtime_context import get_parallel
            from sglang_tpu.dsa_indexer_tpu import (
                build_dsa_index_topk_strided_op,
                build_dsa_strided_merge_op,
            )
            from sglang_tpu.oneshot_collectives import oneshot_all_gather

            world_size = get_parallel().tp_size
            shard_k = max(256, self._topk // stride_shards)
            need_merge = (shard_k * stride_shards) > self._topk
            if world_size % stride_shards == 0 and (
                need_merge or shard_k * stride_shards == self._topk
            ):
                rank_t = _rank_tensor("attn_tp", query.device)
                role = (rank_t % stride_shards).to(torch.int32).reshape(1)
                rows_pad = ((num_tokens + 7) // 8) * 8
                out_local = build_dsa_index_topk_strided_op()(
                    query.contiguous(),
                    key.contiguous(),
                    head_weights.contiguous(),
                    self.token_to_kv_pool.get_index_key_cache(layer_id),
                    _index_kv_lens(self, forward_batch),
                    _index_page_indices(self),
                    metadata.cu_q_lens,
                    metadata.distribution,
                    role,
                    weight_scale,
                    stride_shards,
                    shard_k,
                    metadata.decode_query_size,
                    metadata.segments,
                    key_store,
                    need_merge,
                )
                if need_merge:
                    gathered = oneshot_all_gather(
                        out_local.contiguous(),
                        rank_input=role,
                        world_size=world_size,
                    ).view(stride_shards, 2 * rows_pad, shard_k)
                    all_idx = (
                        gathered[:, :num_tokens, :]
                        .transpose(0, 1)
                        .contiguous()
                        .view(num_tokens, stride_shards * shard_k)
                    )
                    all_scores = (
                        gathered[:, rows_pad : rows_pad + num_tokens, :]
                        .transpose(0, 1)
                        .contiguous()
                        .view(num_tokens, stride_shards * shard_k)
                        .view(torch.float32)
                    )
                    return build_dsa_strided_merge_op(False)(
                        all_idx.contiguous(), all_scores.contiguous(), self._topk
                    )
                g_in = (
                    torch.nn.functional.pad(
                        out_local, (0, 0, 0, rows_pad - num_tokens), value=-1
                    )
                    if rows_pad != num_tokens
                    else out_local
                )
                gathered = oneshot_all_gather(
                    g_in.contiguous(),
                    rank_input=role,
                    world_size=world_size,
                ).view(stride_shards, rows_pad, shard_k)
                return (
                    gathered[:, :num_tokens, :]
                    .transpose(0, 1)
                    .contiguous()
                    .view(num_tokens, self._topk)
                )
        if getattr(self, "_tail_inputs", None) is not None:
            return self._index_topk_tail(
                forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                head_weights=head_weights,
                weight_scale=weight_scale,
                key_store=key_store,
            )
        return self._index_topk_op(
            query.contiguous(),
            key.contiguous(),
            head_weights.contiguous(),
            self.token_to_kv_pool.get_index_key_cache(layer_id),
            _index_kv_lens(self, forward_batch),
            _index_page_indices(self),
            metadata.cu_q_lens,
            metadata.distribution,
            weight_scale,
            self._topk,
            metadata.decode_query_size,
            metadata.segments,
            key_store,
        )

    def _index_topk_token_split(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        weight_scale: float,
        key_store: str,
        split_rows: int,
        index_key_cache: Optional[torch.Tensor] = None,
        page_indices: Optional[torch.Tensor] = None,
        kv_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """index_topk with the DSA indexer token split.

        Every rank stores the index keys of all tokens (each keeps the full
        index-key cache) and selects the rows of its own token slice
        ``[rank * split_rows, (rank + 1) * split_rows)``; ``_assemble_split_rows``
        puts the slices of the attention-TP group together. Under the attention
        token split, each rank attends its own slice and gets ``i32[split_rows,
        topk]`` back instead. The rank enters as a device tensor, so all ranks
        run one compiled program.

        ``index_key_cache``, ``page_indices`` and ``kv_lens`` replace the
        pool's cache and the forward's metadata (the gathered DCP prefill
        scores an unsharded copy of the index keys).
        """
        from sglang.srt.layers.dp_attention import _rank_tensor

        metadata = self.forward_metadata
        num_tokens = query.shape[0]
        rank = _rank_tensor("attn_tp", query.device)
        row_start = (rank * split_rows).to(torch.int32).reshape(1)
        if index_key_cache is None:
            index_key_cache = self.token_to_kv_pool.get_index_key_cache(layer_id)
        local_rows = self._index_topk_split_op(
            query.contiguous(),
            key.contiguous(),
            head_weights.contiguous(),
            index_key_cache,
            _index_kv_lens(self, forward_batch) if kv_lens is None else kv_lens,
            _index_page_indices(self) if page_indices is None else page_indices,
            metadata.cu_q_lens,
            metadata.distribution,
            row_start,
            weight_scale,
            self._topk,
            metadata.decode_query_size,
            metadata.segments,
            key_store,
            split_rows,
        )  # i32[split_rows, topk]
        if self._attention_split_rows(forward_batch, num_tokens):
            # The attention token split attends this rank's window with these
            # rows; no other rank needs them.
            return local_rows
        rows = _assemble_split_rows(
            local_rows, rank, self._idx_split_size, self._idx_split_group.all_reduce
        )
        if rows.shape[0] != num_tokens:
            # Padding rows of the last slices (all -1) are dropped.
            rows = rows[:num_tokens].contiguous()
        return rows

    def _dcp_rank_input(self) -> torch.Tensor:
        """i32[1] rank of this rank in its DCP group, as data of the forward
        (see _forward_mla_dcp)."""
        dcp_rank = getattr(self.forward_metadata, "dcp_rank", None)
        if dcp_rank is None:
            dcp_rank = self._dcp_rank_tensor
        return dcp_rank

    def _index_topk_dcp(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        weight_scale: float,
    ) -> torch.Tensor:
        """index_topk under DCP with sharded index keys (dsa_index_dcp).

        Every rank stores its owned keys and scores its own shard directly.
        Prefill batches with enough rows exchange local scores by row slice via
        one-shot all-to-all; decode, verify, and fallback cases merge via
        threshold or candidate all-gather.
        """
        return self._index_topk_dcp_shards(
            forward_batch=forward_batch,
            layer_id=layer_id,
            query=query,
            key=key,
            head_weights=head_weights,
            weight_scale=weight_scale,
        )

    def _dcp_index_rows(self, forward_batch: ForwardBatch) -> DcpIndexRows:
        """The sequences dsa_index_topk_dcp / dsa_kpool_topk_dcp scores for
        this forward: the forward's own, or target verify's rows as one-token
        sequences (dcp_verify_rows)."""
        md = self.forward_metadata
        raw_base = (
            self._raw_ring_args()[0] if getattr(self, "raw_ring_pages_cnt", 0) else None
        )
        global_lens = _dcp_global_kv_lens(self, forward_batch)
        if (
            not forward_batch.forward_mode.is_target_verify()
            or md.decode_query_size > 1
        ):
            return DcpIndexRows(
                seq_lens=global_lens,
                page_indices=md.page_indices,
                cu_q_lens=md.cu_q_lens,
                distribution=md.distribution,
                segments=md.segments,
                raw_page_base=raw_base,
            )
        assert forward_batch.spec_info is not None
        return dcp_verify_rows(
            global_lens=global_lens,
            page_indices=md.page_indices,
            distribution=md.distribution,
            width=forward_batch.spec_info.num_tokens_per_req,
            raw_page_base=raw_base,
        )

    def _index_topk_dcp_shards(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        weight_scale: float,
    ) -> torch.Tensor:
        """Decode / verify: store the owned keys, score this rank's shard and
        merge the group's candidates into the global top-k."""
        rows = self._dcp_index_rows(forward_batch)
        cp_rank = self._dcp_rank_input()
        indices, scores = self._index_topk_dcp_op(
            query.contiguous(),
            key.contiguous(),
            head_weights.contiguous(),
            self.token_to_kv_pool.get_index_key_cache(layer_id),
            rows.seq_lens,
            rows.page_indices,
            rows.cu_q_lens,
            rows.distribution,
            cp_rank,
            weight_scale,
            self._topk,
            rows.segments,
            decode_query_size=self.forward_metadata.decode_query_size,
        )
        # A rank that owns no key of a row returns it all -1; its scores go to
        # -inf before they cross the group, so they never displace a winner.
        scores = torch.where(indices >= 0, scores, _BITS_NEG_INF)
        seed_select = _dcp_seed_select_only(forward_batch, rows.seq_lens)
        if seed_select is not None:
            self._dcp_capture_global_seed(
                forward_batch=forward_batch,
                indices=indices,
                scores=scores,
                seed_select=seed_select,
                cp_rank=cp_rank,
                n_pick=self._topk,
                kpool=1,
            )
        split_rows = self._dcp_kpool_split_rows(forward_batch, query.shape[0])
        if split_rows:
            cuts = self._dcp_exchange_row_slice_cuts(scores, split_rows)
            return self._dcp_cut_indices_op(indices, scores, cuts)
        if seed_select is not None or not _topk_rows_leave_layer(forward_batch):
            # Only the scores cross the group; each rank keeps its own winners.
            all_scores = _dcp_all_gather(
                scores.unsqueeze(0), self._dcp_group, self._dcp, cp_rank, dim=0
            )  # i32[dcp, num_tokens, topk]
            return self._topk_threshold_merge_dcp_op(
                all_scores, indices, scores, cp_rank, self._topk
            )
        candidates = _dcp_all_gather(
            torch.stack([indices, scores]).unsqueeze(0),
            self._dcp_group,
            self._dcp,
            cp_rank,
            dim=0,
        )  # i32[dcp, 2, num_tokens, topk]
        return self._topk_merge_dcp_op(
            candidates[:, 0].contiguous(), candidates[:, 1].contiguous(), self._topk
        )

    def index_topk_kpool(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,  # [num_tokens, index_n_heads, index_head_dim]
        key: torch.Tensor,  # [num_tokens, index_head_dim]
        gate: torch.Tensor,  # [num_tokens, index_head_dim]
        head_weights: torch.Tensor,  # [num_tokens, index_n_heads], f32
        ape: torch.Tensor,  # [kpool, index_head_dim], f32
        weight_scale: float,
        kpool: int,
    ) -> torch.Tensor:
        """Pooled indexer (GLM-5.3-Flash): store raw keys, close pools, return
        ``i32[num_tokens, width]`` rows in the format of index_topk."""
        if getattr(self, "_dcp_sharded_index", False):
            return self._index_topk_kpool_dcp(
                forward_batch=forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                gate=gate,
                head_weights=head_weights,
                ape=ape,
                weight_scale=weight_scale,
                kpool=kpool,
            )
        metadata = self.forward_metadata
        pool = self.token_to_kv_pool
        split_rows = self._indexer_split_rows(forward_batch, query.shape[0])
        if split_rows:
            return self._index_topk_kpool_token_split(
                forward_batch=forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                gate=gate,
                head_weights=head_weights,
                ape=ape,
                weight_scale=weight_scale,
                kpool=kpool,
                split_rows=split_rows,
            )
        raw_page_base, raw_ring_pages_cnt = self._raw_ring_args()
        return self._index_topk_op(
            query.contiguous(),
            key.contiguous(),
            gate.contiguous(),
            head_weights.contiguous(),
            ape.contiguous(),
            pool.get_kpool_raw_cache(layer_id),
            pool.get_index_key_cache(layer_id),
            _index_kv_lens(self, forward_batch),
            _index_page_indices(self),
            metadata.cu_q_lens,
            metadata.distribution,
            raw_page_base,
            weight_scale,
            self._topk,
            kpool,
            self._kpool_width,
            metadata.decode_query_size,
            _kpool_query_bound(metadata, num_tokens=query.shape[0]),
            raw_ring_pages_cnt,
        )

    def _index_topk_kpool_token_split(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        gate: torch.Tensor,
        head_weights: torch.Tensor,
        ape: torch.Tensor,
        weight_scale: float,
        kpool: int,
        split_rows: int,
    ) -> torch.Tensor:
        """index_topk_kpool with the DSA indexer token split.

        Every rank stores all tokens' raw keys and closes all pools (each
        keeps the full caches), and scores only its own token slice
        ``[rank * split_rows, (rank + 1) * split_rows)``. Scoring every query
        against every closed pool is the part that grows with the context, and
        unsplit, all attention-TP ranks repeat it for the whole batch. The
        ranks' picked pools, ``i32[split_rows, topk // kpool]``, are put
        together by ``_assemble_split_rows`` and expanded to token rows.
        """
        from sglang.srt.layers.dp_attention import _rank_tensor

        metadata = self.forward_metadata
        pool = self.token_to_kv_pool
        num_tokens = query.shape[0]
        kv_lens = _index_kv_lens(self, forward_batch)
        rank = _rank_tensor("attn_tp", query.device)
        row_start = (rank * split_rows).to(torch.int32).reshape(1)
        raw_page_base, raw_ring_pages_cnt = self._raw_ring_args()
        local_picked = self._index_topk_split_op(
            query.contiguous(),
            key.contiguous(),
            gate.contiguous(),
            head_weights.contiguous(),
            ape.contiguous(),
            pool.get_kpool_raw_cache(layer_id),
            pool.get_index_key_cache(layer_id),
            kv_lens,
            _index_page_indices(self),
            metadata.cu_q_lens,
            metadata.distribution,
            row_start,
            raw_page_base,
            weight_scale,
            self._topk,
            kpool,
            _kpool_query_bound(metadata, num_tokens=num_tokens),
            split_rows,
            raw_ring_pages_cnt,
        )  # i32[split_rows, topk // kpool]
        picked = _assemble_split_rows(
            local_picked, rank, self._idx_split_size, self._idx_split_group.all_reduce
        )
        if picked.shape[0] != num_tokens:
            # Padding rows of the last slices (all -1) are dropped.
            picked = picked[:num_tokens].contiguous()
        return self._kpool_expand_op(
            picked,
            kv_lens,
            metadata.cu_q_lens,
            metadata.distribution,
            self._topk,
            kpool,
            self._kpool_width,
        )

    def _dcp_kpool_split_rows(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> int:
        """Rows per DCP rank for the sharded pooled-indexer row-slice exchange,
        or 0 to use the all-gather merge instead."""
        if not getattr(self, "_dcp_kpool_row_split", False):
            return 0
        if not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed():
            return 0
        if (
            _topk_rows_leave_layer(forward_batch)
            and _dcp_seed_select_only(
                forward_batch, _dcp_global_kv_lens(self, forward_batch)
            )
            is None
        ):
            return 0
        rows = -(-num_tokens // self._dcp)  # ceil
        if rows < _TOKEN_SPLIT_MIN_ROWS_PER_RANK:
            return 0
        return rows

    def _index_topk_kpool_dcp(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        gate: torch.Tensor,
        head_weights: torch.Tensor,
        ape: torch.Tensor,
        weight_scale: float,
        kpool: int,
    ) -> torch.Tensor:
        """index_topk_kpool under DCP with sharded index keys (dsa_index_dcp).

        Every rank stores its owned raw keys, compresses its owned closing
        pools, and scores its own pooled shard directly with
        ``kpool_indexer_step_dcp`` — never gathering pooled pages across ranks.
        Prefill batches with enough rows exchange local scores by row slice via
        one-shot all-to-all (``_index_topk_kpool_dcp_row_slice``); decode,
        verify, and fallback cases merge via threshold or candidate all-gather.
        """
        md = self.forward_metadata
        pool = self.token_to_kv_pool
        rows = self._dcp_index_rows(forward_batch)
        cp_rank = self._dcp_rank_input()
        raw_ring_pages_cnt = getattr(self, "raw_ring_pages_cnt", 0)
        raw_page_base = (
            rows.raw_page_base if rows.raw_page_base is not None else rows.seq_lens
        )
        n_pick = self._topk // kpool
        # Expanded verify rows (when decode_query_size == 1) are 1-token sequences.
        max_q = (
            1
            if (
                forward_batch.forward_mode.is_target_verify()
                and md.decode_query_size == 1
            )
            else _kpool_query_bound(md, num_tokens=query.shape[0])
        )
        pool_indices, scores = self._kpool_topk_dcp_op(
            query.contiguous(),
            key.contiguous(),
            gate.contiguous(),
            head_weights.contiguous(),
            ape.contiguous(),
            pool.get_kpool_raw_cache(layer_id),
            pool.get_index_key_cache(layer_id),
            rows.seq_lens,
            rows.page_indices,
            rows.cu_q_lens,
            rows.distribution,
            raw_page_base,
            cp_rank,
            weight_scale,
            self._topk,
            kpool,
            rows.segments,
            md.decode_query_size,
            max_q,
            raw_ring_pages_cnt,
        )
        scores = torch.where(pool_indices >= 0, scores, _BITS_NEG_INF)
        seed_select = _dcp_seed_select_only(forward_batch, rows.seq_lens)
        if seed_select is not None:
            self._dcp_capture_global_seed(
                forward_batch=forward_batch,
                indices=pool_indices,
                scores=scores,
                seed_select=seed_select,
                cp_rank=cp_rank,
                n_pick=n_pick,
                kpool=kpool,
            )
        split_rows = self._dcp_kpool_split_rows(forward_batch, query.shape[0])
        if split_rows:
            return self._index_topk_kpool_dcp_row_slice(
                pool_indices=pool_indices,
                scores=scores,
                kpool=kpool,
                split_rows=split_rows,
            )
        if seed_select is not None or not _topk_rows_leave_layer(forward_batch):
            all_scores = _dcp_all_gather(
                scores.unsqueeze(0), self._dcp_group, self._dcp, cp_rank, dim=0
            )
            picked = self._topk_threshold_merge_dcp_op(
                all_scores, pool_indices, scores, cp_rank, n_pick
            )
        else:
            candidates = _dcp_all_gather(
                torch.stack([pool_indices, scores]).unsqueeze(0),
                self._dcp_group,
                self._dcp,
                cp_rank,
                dim=0,
            )
            picked = self._topk_merge_dcp_op(
                candidates[:, 0].contiguous(), candidates[:, 1].contiguous(), n_pick
            )
        return self._kpool_expand_op(
            picked,
            _dcp_global_kv_lens(self, forward_batch),
            md.cu_q_lens,
            md.distribution,
            self._topk,
            kpool,
            self._kpool_width,
        )

    def _dcp_capture_global_seed(
        self,
        *,
        forward_batch: ForwardBatch,
        indices: torch.Tensor,
        scores: torch.Tensor,
        seed_select: torch.Tensor,
        cp_rank: torch.Tensor,
        n_pick: int,
        kpool: int,
    ) -> None:
        """Merge the global top-k for only the selected MTP seed rows (one per
        request) instead of all T prompt tokens, and stash it for
        ``prepare_mtp_seed_indices`` to hand to ``write_mtp_seed``."""
        sel_indices = indices.index_select(0, seed_select)
        sel_scores = scores.index_select(0, seed_select)
        candidates = _dcp_all_gather(
            torch.stack([sel_indices, sel_scores]).unsqueeze(0),
            self._dcp_group,
            self._dcp,
            cp_rank,
            dim=0,
        )  # i32[dcp, 2, bs, n_pick]
        picked = self._topk_merge_dcp_op(
            candidates[:, 0].contiguous(), candidates[:, 1].contiguous(), n_pick
        )
        if kpool > 1:
            md = self.forward_metadata
            cu_q_sel = torch.arange(
                picked.shape[0] + 1,
                dtype=md.cu_q_lens.dtype,
                device=picked.device,
            )
            picked = self._kpool_expand_op(
                picked,
                _dcp_global_kv_lens(self, forward_batch),
                cu_q_sel,
                md.distribution,
                self._topk,
                kpool,
                self._kpool_width,
            )
        self._dcp_seed_topk = picked

    def prepare_mtp_seed_indices(self, src: torch.Tensor, forward_mode) -> torch.Tensor:
        seed = getattr(self, "_dcp_seed_topk", None)
        if seed is not None:
            self._dcp_seed_topk = None
            return seed
        return src

    def _dcp_exchange_row_slice_cuts(
        self, scores: torch.Tensor, split_rows: int
    ) -> torch.Tensor:
        """Prefill row-slice exchange: rank r owns rows
        ``[r * split_rows, (r + 1) * split_rows)``. One all-to-all hands it
        every rank's local scores of those rows, it computes each rank's exact
        top-k cut (``kpool_slice_cuts``; ties to lower rank then lower slot),
        and a second all-to-all returns each rank's cuts of every row."""
        from sglang_tpu.oneshot_collectives import oneshot_all_to_all

        world = self._dcp
        num_tokens, n_pick = scores.shape
        slices = scores
        if world * split_rows != num_tokens:
            slices = torch.nn.functional.pad(
                slices,
                (0, 0, 0, world * split_rows - num_tokens),
                value=_BITS_NEG_INF,
            )
        slices = oneshot_all_to_all(
            slices.reshape(world, split_rows * n_pick), world_size=world
        )
        cuts = self._kpool_cuts_op(slices, n_pick)
        return oneshot_all_to_all(cuts, world_size=world)

    def _index_topk_kpool_dcp_row_slice(
        self,
        *,
        pool_indices: torch.Tensor,
        scores: torch.Tensor,
        kpool: int,
        split_rows: int,
    ) -> torch.Tensor:
        """Prefill row-slice exchange for pooled (kpool>1) indexers: exchange
        per-row cuts and expand each rank's winning pools + open-pool tail."""
        md = self.forward_metadata
        cuts = self._dcp_exchange_row_slice_cuts(scores, split_rows)
        return self._kpool_cut_rows_op(
            pool_indices,
            scores,
            cuts,
            md.dcp_kv_lens_global,
            md.cu_q_lens,
            md.distribution,
            self._topk,
            kpool,
            self._kpool_width,
        )

    def _forward_mla_dcp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        md = self.forward_metadata
        full_q_heads = layer.tp_q_head_num * self._dcp
        q_replicated = (
            getattr(self, "_dcp_replicate_q_proj", False)
            and q.numel() == q.shape[0] * full_q_heads * layer.v_head_dim
        )
        args = self._mla_kernel_args(
            q=q,
            k=k,
            layer=layer,
            forward_batch=forward_batch,
            q_rope=q_rope,
            k_rope=k_rope,
            kv_lens=_dcp_global_kv_lens(self, forward_batch),
            page_indices=md.page_indices,
            q_head_num=full_q_heads if q_replicated else layer.tp_q_head_num,
        )
        ql_nope, q_pe = args[0], args[1]
        if q_replicated:
            q_nope_all = ql_nope
            q_pe_all = q_pe
        elif self._zero_rope:
            q_nope_all = gather_heads(
                ql_nope.contiguous(),
                self._dcp_group,
                self._dcp,
                md.dcp_rank,
            )
            q_pe_all = q_pe.new_zeros(
                (q_nope_all.shape[0], q_nope_all.shape[1], q_pe.shape[-1])
            )
        else:
            nope = ql_nope.shape[-1]
            q_all = gather_heads(
                torch.cat([ql_nope, q_pe], dim=-1).contiguous(),
                self._dcp_group,
                self._dcp,
                md.dcp_rank,
            )
            q_nope_all = q_all[..., :nope].contiguous()
            q_pe_all = q_all[..., nope:].contiguous()
        out, lse = self._dcp_op(
            q_nope_all,
            q_pe_all,
            *args[2:],
            topk_indices.contiguous(),
            md.dcp_rank,
        )
        out, _ = cp_lse_ag_out_rs(
            out,
            lse,
            self._dcp_group,
            self._dcp,
            md.dcp_rank,
        )
        return out.to(ql_nope.dtype).reshape(
            q.shape[0], layer.tp_q_head_num * layer.v_head_dim
        )

    def _forward_mla(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # Every layer gets rows: from its own indexer, or from the layer before.
        assert topk_indices is not None, (
            f"layer {layer.layer_id} reached pallas_tpu_mla_sparse without the "
            "indexer's top-k rows."
        )
        head_major = False
        if getattr(self, "_head_major_out", False):
            head_major = self._take_head_major()
        if getattr(layer, "loop_prefix_layer_id", None) is not None:
            return self._forward_loop_later_cycle(
                q=q,
                k=k,
                layer=layer,
                forward_batch=forward_batch,
                q_rope=q_rope,
                k_rope=k_rope,
                topk_indices=topk_indices,
                head_major=head_major,
            )
        if self._zero_rope:
            # The zero-rope ops are exact only for a zero rope lane, which
            # _mla_kernel_args builds when the layer has no rope dims.
            assert layer.qk_head_dim == layer.v_head_dim, (
                f"layer {layer.layer_id} has rope dims, but the sparse MLA ops "
                "were built for a model without rope."
            )
        if self._dcp > 1:
            return self._forward_mla_dcp(
                q,
                k,
                layer,
                forward_batch,
                q_rope=q_rope,
                k_rope=k_rope,
                topk_indices=topk_indices,
                **kwargs,
            )
        args = self._mla_kernel_args(
            q=q,
            k=k,
            layer=layer,
            forward_batch=forward_batch,
            q_rope=q_rope,
            k_rope=k_rope,
        )
        split_rows = self._attention_split_rows(forward_batch, q.shape[0])
        if split_rows:
            out = self._forward_mla_token_split(args, topk_indices, split_rows)
        elif (
            self._prefill_op is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            if self._kpool == 1:
                # The plain-DSA prefill op is head-major: MLA's absorbed query
                # is a per-head matmul output, so the transposes cancel in XLA
                # with the ones that made it token-major.
                ql_nope, q_pe, *rest = args
                out = self._prefill_op(
                    ql_nope.transpose(0, 1).contiguous(),
                    q_pe.transpose(0, 1).contiguous(),
                    *rest,
                    topk_indices,
                ).transpose(0, 1)
            else:
                out = self._prefill_op(*args, topk_indices)
        elif head_major:
            out = self._head_major_op(*args, topk_indices)
        else:
            out = self._op(*args, topk_indices)
        # TODO(sglang-torchtpu#1072): avoid this reshape, as in pallas_tpu_mla.
        return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)

    def _forward_loop_later_cycle(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        q_rope: Optional[torch.Tensor],
        k_rope: Optional[torch.Tensor],
        topk_indices: torch.Tensor,
        head_major: bool = False,
    ) -> torch.Tensor:
        from sglang_tpu.glm_loop_attention import loop_window_rows

        prefix_layer = layer.loop_prefix_layer_id
        assert prefix_layer is not None and layer.loop_window > 0
        args = self._mla_kernel_args(
            q=q,
            k=k,
            layer=layer,
            forward_batch=forward_batch,
            q_rope=q_rope,
            k_rope=k_rope,
        )
        (
            kv_lens,
            page_indices,
            cu_q_lens,
            _cu_kv_lens,
            distribution,
            sm_scale,
            k_scale,
        ) = args[6:13]
        pool = self.token_to_kv_pool
        prefix_caches = (
            pool.get_nope_cache(prefix_layer),
            pool.get_rope_cache(prefix_layer),
        )
        window_rows = loop_window_rows(
            num_tokens=q.shape[0],
            window=layer.loop_window,
            kv_lens=kv_lens,
            cu_q_lens=cu_q_lens,
            num_real_seqs=distribution[2],
        )
        split_rows = self._attention_split_rows(forward_batch, q.shape[0])
        if split_rows:
            out = self._forward_loop_token_split(
                args,
                prefix_caches=prefix_caches,
                prefix_rows=topk_indices,
                window_rows=window_rows,
                rows=split_rows,
            )
            return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        out = _build_loop_dual_bank_op(head_major)(
            *args[:6],
            *prefix_caches,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            topk_indices.contiguous(),
            window_rows,
            sm_scale,
            1.0 if k_scale is None else k_scale,
        )
        return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)

    def _forward_mla_token_split(
        self, args: tuple, topk_indices: torch.Tensor, rows: int
    ) -> torch.Tensor:
        ql_nope, q_pe, cu_q_lens = args[0], args[1], args[8]
        num_tokens, heads, nope = ql_nope.shape
        q, window_cu_q_lens, _ = self._split_queries(ql_nope, q_pe, cu_q_lens, rows)
        q_n, q_r = (
            (q.contiguous(), q[..., :1].contiguous())
            if q_pe is None
            else (q[..., :nope].contiguous(), q[..., nope:].contiguous())
        )
        out = self._window_op(
            q_n,
            q_r,
            *args[2:9],
            window_cu_q_lens,
            *args[10:],
            topk_indices.contiguous(),
        )
        return self._unsplit_output(out, heads=heads, num_tokens=num_tokens)

    def _split_queries(
        self, ql_nope: torch.Tensor, q_pe: Optional[torch.Tensor], cu_q_lens, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from sglang.srt.layers.dp_attention import _rank_tensor
        from sglang_tpu.oneshot_collectives import oneshot_all_to_all

        num_tokens, heads, _ = ql_nope.shape
        world = self._attn_split_world
        q = ql_nope if q_pe is None else torch.cat([ql_nope, q_pe], dim=-1)
        if world * rows != num_tokens:
            q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, world * rows - num_tokens))
        if q_pe is None:
            from sglang_tpu.oneshot_collectives import xla_all_to_all

            q = xla_all_to_all(
                q,
                world_size=world,
                split_axis=0,
                concat_axis=0,
                process_group=self._attn_split_pg,
            )
            q = self._window_query_unpack_op(q.view(world, rows, heads, -1))
        elif self._attn_split_pg is not None:
            import torch.distributed as dist

            inp = q.view(world, rows, heads, -1).contiguous()
            recv = torch.empty_like(inp)
            dist.all_to_all_single(recv, inp, group=self._attn_split_pg)
            q = recv.transpose(0, 1).reshape(rows, world * heads, -1).contiguous()
        elif self._split_xla_a2a:
            from sglang_tpu.oneshot_collectives import xla_all_to_all

            q = xla_all_to_all(q, world_size=world, split_axis=0, concat_axis=1)
        else:
            q = oneshot_all_to_all(q.reshape(world, -1), world_size=world)
            q = q.view(world, rows, heads, -1).transpose(0, 1)
            q = q.reshape(rows, world * heads, -1)
        rank = _rank_tensor("attn_tp", q.device)
        window_cu_q_lens = (cu_q_lens - rank * rows).clamp(0, rows).to(torch.int32)
        return q, window_cu_q_lens, rank

    def _unsplit_output(
        self, out: torch.Tensor, *, heads: int, num_tokens: int
    ) -> torch.Tensor:
        from sglang_tpu.oneshot_collectives import oneshot_all_to_all

        rows, world, nope = out.shape[0], self._attn_split_world, out.shape[-1]
        if self._attn_split_pg is not None:
            import torch.distributed as dist

            inp = out.view(rows, world, heads, nope).transpose(0, 1).contiguous()
            recv = torch.empty_like(inp)
            dist.all_to_all_single(recv, inp, group=self._attn_split_pg)
            return recv.reshape(world * rows, heads, nope)[:num_tokens]
        if self._split_xla_a2a:
            from sglang_tpu.oneshot_collectives import xla_all_to_all

            out = xla_all_to_all(out, world_size=world, split_axis=1, concat_axis=0)
            return out[:num_tokens]
        out = out.view(rows, world, heads, nope).transpose(0, 1)
        out = oneshot_all_to_all(out.reshape(world, -1), world_size=world)
        return out.view(world * rows, heads, nope)[:num_tokens]

    def _forward_loop_token_split(
        self,
        args: tuple,
        *,
        prefix_caches: tuple[torch.Tensor, torch.Tensor],
        prefix_rows: torch.Tensor,
        window_rows: torch.Tensor,
        rows: int,
    ) -> torch.Tensor:
        ql_nope, q_pe, cu_q_lens = args[0], args[1], args[8]
        num_tokens, heads, nope = ql_nope.shape
        assert prefix_rows.shape[0] == rows, (prefix_rows.shape, rows)
        q, window_cu_q_lens, rank = self._split_queries(ql_nope, q_pe, cu_q_lens, rows)
        world = self._attn_split_world
        if world * rows != num_tokens:
            window_rows = torch.nn.functional.pad(
                window_rows, (0, 0, 0, world * rows - num_tokens), value=-1
            )
        local = rank * rows + torch.arange(rows, device=window_rows.device)
        k_scale = args[12]
        q_n, q_r = (
            (q.contiguous(), q[..., :1].contiguous())
            if q_pe is None
            else (q[..., :nope].contiguous(), q[..., nope:].contiguous())
        )
        out = _build_loop_dual_bank_window_op()(
            q_n,
            q_r,
            *args[2:6],
            *prefix_caches,
            *args[6:9],
            window_cu_q_lens,
            args[10],
            prefix_rows.contiguous(),
            window_rows.index_select(0, local).contiguous(),
            args[11],
            1.0 if k_scale is None else k_scale,
        )
        return self._unsplit_output(out, heads=heads, num_tokens=num_tokens)

    def forward_mla_window_local(
        self,
        *,
        q_window: torch.Tensor,
        k_nope: torch.Tensor,
        k_rope: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        topk_indices: torch.Tensor,
        rows: int,
    ) -> torch.Tensor:
        """Run this rank's window attention locally with zero all_to_all."""
        from sglang.srt.layers.dp_attention import _rank_tensor
        from sglang_tpu.attention_pallas_mla import _quantize_kv_to_fp8

        kv_lora_rank = layer.v_head_dim
        rope_dim = layer.qk_head_dim - layer.v_head_dim
        num_tokens = k_nope.shape[0]
        new_kv_c = k_nope.reshape(num_tokens, kv_lora_rank).contiguous()
        new_k_pe = k_rope.reshape(num_tokens, rope_dim).contiguous()
        if self.kv_cache_quant_dtype is not None:
            k_scale = layer.k_scale_float if layer.k_scale_float is not None else 1.0
            v_scale = k_scale
            new_kv_c = _quantize_kv_to_fp8(new_kv_c, k_scale, self.kv_cache_quant_dtype)
            new_k_pe = _quantize_kv_to_fp8(new_k_pe, k_scale, self.kv_cache_quant_dtype)
        else:
            k_scale = None
            v_scale = None
        cache_nope, cache_rope = self._kv_cache_buffers(layer.layer_id)
        kv_lens = self._kv_lens(forward_batch)
        page_indices = self.forward_metadata.page_indices
        cu_q_lens = self.forward_metadata.cu_q_lens
        distribution = self.forward_metadata.distribution
        sm_scale = float(layer.scaling)
        rank = _rank_tensor("attn_tp", q_window.device)
        window_cu_q_lens = (cu_q_lens - rank * rows).clamp(0, rows).to(torch.int32)
        q_n = q_window.contiguous()
        q_r = q_window[..., :1].contiguous()

        if layer.loop_prefix_layer_id is not None:
            from sglang_tpu.glm_loop_attention import loop_window_rows

            pool = self.token_to_kv_pool
            prefix_layer = layer.loop_prefix_layer_id
            prefix_nope = pool.get_nope_cache(prefix_layer)
            prefix_rope = pool.get_rope_cache(prefix_layer)
            window_rows = loop_window_rows(
                num_tokens=num_tokens,
                window=layer.loop_window,
                kv_lens=kv_lens,
                cu_q_lens=cu_q_lens,
                num_real_seqs=distribution[2],
            )
            world = self._attn_split_world
            if world * rows != num_tokens:
                window_rows = torch.nn.functional.pad(
                    window_rows, (0, 0, 0, world * rows - num_tokens), value=-1
                )
            local = rank * rows + torch.arange(rows, device=window_rows.device)
            return _build_loop_dual_bank_window_op()(
                q_n,
                q_r,
                new_kv_c,
                new_k_pe,
                cache_nope,
                cache_rope,
                prefix_nope,
                prefix_rope,
                kv_lens,
                page_indices,
                cu_q_lens,
                window_cu_q_lens,
                distribution,
                topk_indices.contiguous(),
                window_rows.index_select(0, local).contiguous(),
                sm_scale,
                1.0 if k_scale is None else k_scale,
            )

        return self._window_op(
            q_n,
            q_r,
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            window_cu_q_lens,
            distribution,
            sm_scale,
            k_scale,
            v_scale,
            topk_indices.contiguous(),
        )

    def _kv_cache_buffers(self, layer_id: int) -> tuple:
        # This backend's pool has two buffers per layer where the fused pool
        # has one. The op takes them in this order.
        pool = self.token_to_kv_pool
        return (pool.get_nope_cache(layer_id), pool.get_rope_cache(layer_id))

    def store_layer_kv(
        self,
        *,
        forward_batch: ForwardBatch,
        layer: "RadixAttention",
        index_layer_id: int,
        k: torch.Tensor,  # [num_tokens, 1, kv_lora_rank], as _forward_mla's k
        k_rope: torch.Tensor,  # [num_tokens, 1, rope_dim], as _forward_mla's k_rope
        index_keys: torch.Tensor,  # [num_tokens, index_head_dim], as index_topk's key
        key_store: str,
    ) -> None:
        """Plain DSA: store one layer's latents and index keys, without
        attending or scoring.

        The caches end up as ``_forward_mla`` and ``index_topk`` leave them
        for the same inputs: every token of the batch is stored, on every
        attention-TP rank, as under the token splits.
        """
        if self._kpool > 1:
            raise NotImplementedError(
                "the pooled indexer stores through store_layer_kv_pooled"
            )
        new_kv_c, new_k_pe = self._latents_for_store(layer=layer, k=k, k_rope=k_rope)
        metadata = self.forward_metadata
        call_op(
            plain_store_op_name(key_store, write_rope=not self._zero_rope),
            new_kv_c,
            new_k_pe,
            index_keys.contiguous(),
            *self._kv_cache_buffers(layer.layer_id),
            self.token_to_kv_pool.get_index_key_cache(index_layer_id),
            self._kv_lens(forward_batch),
            metadata.page_indices,
            metadata.cu_q_lens,
            metadata.distribution,
        )

    def store_layer_kv_pooled(
        self,
        *,
        forward_batch: ForwardBatch,
        layer: "RadixAttention",
        index_layer_id: int,
        k: torch.Tensor,  # [num_tokens, 1, kv_lora_rank], as _forward_mla's k
        k_rope: torch.Tensor,  # [num_tokens, 1, rope_dim], as _forward_mla's k_rope
        keys: torch.Tensor,  # [num_tokens, index_head_dim], as index_topk_kpool's key
        gates: torch.Tensor,  # [num_tokens, index_head_dim], as its gate
        ape: torch.Tensor,  # [kpool, index_head_dim], f32, as its ape
    ) -> None:
        """Pooled indexer: store one layer's latents and raw key | gate
        records and close the step's pools, without attending or scoring.

        The caches end up as ``_forward_mla`` and ``index_topk_kpool`` leave
        them for the same inputs, on every attention-TP rank.
        """
        if self._kpool == 1:
            raise NotImplementedError("plain DSA stores through store_layer_kv")
        new_kv_c, new_k_pe = self._latents_for_store(layer=layer, k=k, k_rope=k_rope)
        metadata = self.forward_metadata
        pool = self.token_to_kv_pool
        raw_page_base, raw_ring_pages_cnt = self._raw_ring_args()
        call_op(
            pooled_store_op_name(
                self._kpool,
                _kpool_query_bound(metadata, num_tokens=keys.shape[0]),
                raw_ring_pages_cnt,
                write_rope=not self._zero_rope,
            ),
            new_kv_c,
            new_k_pe,
            keys.contiguous(),
            gates.contiguous(),
            ape.contiguous(),
            *self._kv_cache_buffers(layer.layer_id),
            pool.get_kpool_raw_cache(index_layer_id),
            pool.get_index_key_cache(index_layer_id),
            self._kv_lens(forward_batch),
            metadata.page_indices,
            metadata.cu_q_lens,
            metadata.distribution,
            raw_page_base,
        )

    def _latents_for_store(
        self, *, layer: "RadixAttention", k: torch.Tensor, k_rope: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._zero_rope:
            # As in _forward_mla: the zero-rope store is exact only without rope.
            assert layer.qk_head_dim == layer.v_head_dim, (
                f"layer {layer.layer_id} has rope dims, but the store ops were "
                "built for a model without rope."
            )
        new_kv_c, new_k_pe, _, _ = mla_latents_for_store(
            k=k, k_rope=k_rope, layer=layer, quant_dtype=self.kv_cache_quant_dtype
        )
        return new_kv_c, new_k_pe
