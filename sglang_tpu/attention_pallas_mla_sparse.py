import os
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
# The sparse MLA ops' output lanes (kv_lora_rank), whatever the query's width.
_FUSED_OUT_DIM = 512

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
    qblock_live_pages: int = 0,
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

    ``qblock_live_pages`` (plain-DSA q-block only): past the q-block page cut,
    batches whose longest request holds at most this many pages still take
    the query-blocked kernel (sparse_mla_prefill_fused_tokens).

    ``head_major`` (SGLANG_TPU_DSA_HEAD_MAJOR_ATTN): the query and the output are
    ``[T, heads, d]`` tensors holding ``[heads, T, d]`` bytes.
    """
    key = (qblock_kpool, gather_chunk_tokens, zero_rope, window, qblock_live_pages)
    key += (head_major,)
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
    if qblock_live_pages:
        op_name += f"_live{qblock_live_pages}"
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
                live_pages=qblock_live_pages,
            )
        if head_major:
            tokens, heads, width = ql_nope.shape
            # Heads and tokens are whole bf16 tiles: both reshapes are bitcasts.
            out, cache_nope, cache_rope = sparse_mla_attention_fused(
                ql_nope.reshape(heads, tokens, width), q_pe, new_kv_c, new_k_pe,
                cache_nope, cache_rope, kv_lens, page_indices, cu_q_lens,
                distribution, topk_indices, sm_scale=sm_scale, k_scale=k_scale,
                head_major=True, **chunk_kwargs,
            )  # fmt: skip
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
        return ql_nope.new_empty((*ql_nope.shape[:-1], _FUSED_OUT_DIM))

    custom_op.register_fake(_fake_impl)

    _PALLAS_SPARSE_MLA_OPS[key] = custom_op
    return custom_op


def _build_loop_dual_bank_op(head_major: bool = False):
    """Register the GLM LoopLM later-cycle step (``sparse_mla_loop_dual_bank``) once.

    Takes this layer's caches (updated in place, as the sparse MLA op) and the
    paired layer's caches (read only), plus both banks' top-k rows.
    ``head_major``: as _build_pallas_sparse_mla_kernel_op's.
    """
    op_name = "sglang_tpu_pallas::sparse_mla_loop_dual_bank"
    if head_major:
        op_name += "_heads"
    if op_name in _PALLAS_SPARSE_MLA_OPS:
        return _PALLAS_SPARSE_MLA_OPS[op_name]

    import jax  # noqa: F401  (force loud failure if JAX is missing)
    from torch_tpu._internal import pallas as _torch_pallas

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
            # Heads and tokens are whole bf16 tiles: both reshapes are bitcasts.
            out, cache_nope, cache_rope = sparse_mla_loop_dual_bank(
                ql_nope.reshape(heads, tokens, width), q_pe, new_kv_c, new_k_pe,
                cache_nope, cache_rope, prefix_nope, prefix_rope, kv_lens,
                page_indices, cu_q_lens, distribution, prefix_topk, window_topk,
                sm_scale=sm_scale, k_scale=k_scale, head_major=True,
            )  # fmt: skip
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
    jax_kernel = _torch_pallas.custom_jax_kernel(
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

    def _fake_impl(ql_nope: torch.Tensor, *args, **kwargs):
        return ql_nope.new_empty((*ql_nope.shape[:-1], _FUSED_OUT_DIM))

    custom_op.register_fake(_fake_impl)
    _PALLAS_SPARSE_MLA_OPS[op_name] = custom_op
    return custom_op


def _build_loop_dual_bank_variant_op(variant: str, live_pages: int = 0):
    """Register a later-cycle dual-bank variant once.

    ``"prefill"``: sparse_mla_loop_dual_bank_prefill (q-block prefix bank;
    ``attend_cu_q_lens`` unused). ``"window"``: sparse_mla_loop_dual_bank_window
    (the attention token split: the queries and both banks' rows are this
    rank's window, ``attend_cu_q_lens`` the window's cu_q_lens).
    """
    assert variant in ("prefill", "window"), variant
    op_name = f"sglang_tpu_pallas::sparse_mla_loop_dual_bank_{variant}"
    if live_pages:
        op_name += f"_live{live_pages}"
    if op_name in _PALLAS_SPARSE_MLA_OPS:
        return _PALLAS_SPARSE_MLA_OPS[op_name]

    import jax  # noqa: F401  (force loud failure if JAX is missing)
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse_fused import (
        sparse_mla_loop_dual_bank_prefill,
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
        caches = (cache_nope, cache_rope, prefix_nope, prefix_rope)
        kw = dict(sm_scale=sm_scale, k_scale=k_scale)
        if variant == "window":
            return sparse_mla_loop_dual_bank_window(
                ql_nope, q_pe, new_kv_c, new_k_pe, *caches, kv_lens, page_indices,
                cu_q_lens, attend_cu_q_lens, distribution, prefix_topk, window_topk,
                **kw,
            )  # fmt: skip
        return sparse_mla_loop_dual_bank_prefill(
            ql_nope, q_pe, new_kv_c, new_k_pe, *caches, kv_lens, page_indices,
            cu_q_lens, distribution, prefix_topk, window_topk, live_pages=live_pages,
            **kw,
        )  # fmt: skip

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = _torch_pallas.custom_jax_kernel(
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

    def _fake_impl(ql_nope: torch.Tensor, *args, **kwargs):
        return ql_nope.new_empty((*ql_nope.shape[:-1], _FUSED_OUT_DIM))

    custom_op.register_fake(_fake_impl)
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


# Bytes of one gathered prefix-bank row: 512 NoPE (fp8) + 128 RoPE (bf16 x 64).
_LOOP_PREFIX_ROW_BYTES = 640


def _loop_prefix_stash(hf_config) -> tuple[Optional[int], int]:
    """(SGLANG_TPU_GLM_LOOP_PREFIX_STASH_MIB in bytes or None for no limit, the
    first loop slot) of a GLM LoopLM model; (None, 0) otherwise."""
    mib = tpu_envs.SGLANG_TPU_GLM_LOOP_PREFIX_STASH_MIB.get()
    if mib < 0:
        return None, 0
    from sglang.srt.configs.glm_loop import resolve_glm_loop_layout

    text_config = getattr(hf_config, "text_config", None) or hf_config
    layout = resolve_glm_loop_layout(text_config)
    if layout is None:
        return None, 0
    return mib << 20, layout.first_cycle_start


def _loop_swa_window(hf_config) -> int:
    """GLM LoopLM's later-cycle own window (``loop_swa_window``); 0 for other models."""
    text_config = getattr(hf_config, "text_config", None) or hf_config
    return int(getattr(text_config, "loop_swa_window", None) or 0)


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


# Largest batch whose kv-shard query gather and merge go one-shot; payloads are
# sent in <= 1 MiB copies, so this only bounds the copy count (MTP verify at 85 x 6).
_KV_SHARD_ONESHOT_MAX_TOKENS = 512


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
    _qblock_live_pages = 0
    _padded_query_op = None
    _window_query_unpack_op = None
    # Decode-sized kv-shard batches gather the q_b output and absorb every head here
    # (SGLANG_TPU_DSA_KV_SHARD_RAW_Q_MIN_ROWS); 0 = off.
    _raw_q_min_rows = 0
    _fused_q_min_rows = 0
    _raw_q_pending = False
    _raw_q_stash = None
    _padded_query_attn = None
    # SGLANG_TPU_DSA_HEAD_MAJOR_ATTN: the fused-query batch may go head-major
    # (padded_query_eligible), this layer's query went head-major (its attention
    # call takes the head-major op), and that op (None when off).
    _head_major_ok = False
    _head_major_out = False
    _head_major_op = None
    # SGLANG_TPU_DSA_INDEX_TAIL_QUERY (hooks/dsa_tail_query.py): the armed layer's
    # (attention module, positions, batch), its skipped q_b's (q_lora, k_pe,
    # q_b call), then the top-k op's (query, roped k_pe).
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
        self._loop_swa_window = _loop_swa_window(hf_config)
        self._loop_stash_bytes, self._loop_first_slot = _loop_prefix_stash(hf_config)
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
        # Debug only (dsa_topk_overlap_debug.py): i32[layers, stats] on the device.
        self._topk_overlap_debug = False
        if tpu_envs.SGLANG_TPU_DEBUG_DSA_TOPK_OVERLAP.get():
            from sglang_tpu import dsa_topk_overlap_debug as overlap_debug

            overlap_debug.build_overlap_op()
            # Pool state: the direct tracer keeps only pool buffers writable.
            _split_pool(self.token_to_kv_pool).debug_buffers = [
                torch.zeros(
                    (overlap_debug.MAX_LAYERS, overlap_debug.STATS),
                    dtype=torch.int32,
                    device=model_runner.device,
                )
            ]
            self._topk_overlap_debug = True
        # Debug only (dsa_union_fallback_debug.py): i32[STATS] on the device.
        self._union_fallback_debug = None
        if tpu_envs.SGLANG_TPU_DEBUG_DSA_UNION_FALLBACK.get():
            from sglang_tpu import dsa_union_fallback_debug as fallback_debug

            fallback_debug.build_fallback_op()
            pool = _split_pool(self.token_to_kv_pool)
            counters = torch.zeros(
                (fallback_debug.STATS,), dtype=torch.int32, device=model_runner.device
            )
            pool.debug_buffers = [*pool.debug_buffers, counters]
            self._union_fallback_debug = len(pool.debug_buffers) - 1
        self._model = model_runner.model
        self._init_mla_kv_shards()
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

    def _init_mla_kv_shards(self) -> None:
        """The sharded latent cache's ops and group (attention_pallas_mla_kv_shard)."""
        from sglang_tpu.kv_pool import index_key_shards, mla_kv_shards

        # The same source as the pool's (TpuSplitMLATokenToKVPool.mla_shards).
        self.mla_shards = mla_kv_shards()
        self._index_shards = index_key_shards()
        self._kv_shard_world = 0
        self._a2a_merge_op = None
        self._index_tables_memo: list = []
        self._shard_pages_memo: list = []
        self._ragged_memo: list = []
        self._ragged_block = 0
        if self.mla_shards <= 1:
            return
        from sglang_tpu.attention.pallas.mla_sparse.kernel import (
            DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
        )
        from sglang_tpu.attention_pallas_mla_kv_shard import (
            build_kv_shard_attention_op,
            build_kv_shard_loop_dual_bank_op,
            build_kv_shard_pages_op,
        )
        from sglang_tpu.mla_kv_shard_group import mla_kv_shard_group

        # Built here: the op registry takes a lock, which traced code cannot.
        self._kv_shard_pages_ops = {
            shards: build_kv_shard_pages_op(shards=shards, page_size=self.page_size)
            for shards in {self.mla_shards, self._index_shards}
            if shards > 1
        }

        self._mla_group = mla_kv_shard_group(self.mla_shards)
        self._kv_shard_op = build_kv_shard_attention_op(
            zero_rope=self._zero_rope,
            gather_chunk_tokens=DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
        )
        self._kv_shard_loop_op = build_kv_shard_loop_dual_bank_op()
        self._init_kv_shard_ragged_plans()
        if self._attn_split_world:
            self._init_kv_shard_split()
        self._init_kv_shard_oneshot()
        if self._index_shards > 1:
            self._init_index_shards()

    def _init_kv_shard_ragged_plans(self) -> None:
        """Ops of the ragged path with per-forward shared plans: layers attending
        the same rows (shared top-k, cycle 0's bank, the loop window) build one."""
        from sglang_tpu.attention_pallas_mla_kv_shard import (
            build_kv_shard_attention_planned_op,
            build_kv_shard_loop_dual_bank_planned_op,
            build_kv_shard_ragged_prep_op,
            build_ragged_row_plan_op,
        )

        self._ragged_block = tpu_envs.SGLANG_TPU_DSA_KV_SHARD_RAGGED_BLOCK.get()
        if not self._ragged_block:
            return
        if self._padded_query_op is None:
            from sglang_tpu.attention_pallas_mla_kv_shard import build_padded_query_op

            # The planned path's query: W_UK, rope and pad in one kernel.
            self._padded_query_op = build_padded_query_op()
        self._ragged_prep_op = build_kv_shard_ragged_prep_op()
        self._ragged_row_plan_op = build_ragged_row_plan_op()
        self._kv_shard_planned_op = build_kv_shard_attention_planned_op(
            zero_rope=self._zero_rope
        )
        self._kv_shard_loop_planned_op = build_kv_shard_loop_dual_bank_planned_op()

    def _init_kv_shard_oneshot(self) -> None:
        """One-shot collectives of a shard group that is the whole mesh (TP rank =
        mesh position): the A2A merge, the index shards' score exchange."""
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel

        world = dist.get_world_size()
        if (
            self.mla_shards <= 1
            or world % self.mla_shards != 0
            or get_parallel().attn_tp_rank != dist.get_rank()
        ):
            return
        from sglang_tpu.attention_pallas_mla_kv_shard import build_kv_shard_a2a_merge_op
        from sglang_tpu.oneshot_collectives import get_oneshot_all_gather_op

        self._kv_shard_world = world
        get_oneshot_all_gather_op(world, self.mla_shards)
        self._a2a_merge_op = (
            build_kv_shard_a2a_merge_op(world, self.mla_shards)
            if tpu_envs.SGLANG_TPU_DSA_MLA_KV_SHARD_A2A_MERGE.get()
            else None
        )
        min_rows = tpu_envs.SGLANG_TPU_DSA_KV_SHARD_RAW_Q_MIN_ROWS.get()
        if min_rows > 0 and self._a2a_merge_op is not None:
            self._init_raw_query(min_rows)

    def _init_raw_query(self, min_rows: int) -> None:
        """Decode-sized batches all-gather the q_b output (nope + rope per head: 256
        lanes, not the absorbed 576) and absorb every head of the group here. Each MLA
        module keeps its group's W_UK as ``w_kc_group`` (all heads, rank-major)."""
        from sglang_tpu.attention_pallas_mla_kv_shard import build_padded_query_op

        if self._padded_query_op is None:
            self._padded_query_op = build_padded_query_op()
        from sglang_tpu.attention.pallas.mla_sparse.query_prep import padded_head_dim
        from sglang_tpu.attention.pallas.mla_sparse_fused import NOPE_DIM, ROPE_DIM

        self._padded_head_dim = padded_head_dim(NOPE_DIM, ROPE_DIM)
        groups: dict[int, torch.Tensor] = {}
        for module in self._model.modules():
            w_kc = vars(module).get("w_kc")
            if not isinstance(w_kc, torch.Tensor) or w_kc.dtype != torch.bfloat16:
                continue
            if id(w_kc) not in groups:
                # Eager, once at init: a plain attribute the compile policy lists.
                groups[id(w_kc)] = self._mla_group.all_gather(w_kc.contiguous(), dim=0)
            module.w_kc_group = groups[id(w_kc)]
        self._raw_q_min_rows = min_rows

    def _init_index_shards(self) -> None:
        """Ops of the page-sharded index-key cache (dsa_index_shard_ops)."""
        from sglang_tpu import dsa_index_shard_ops as ops

        if self._kpool > 1 or not self._kv_shard_world or not self._idx_split_size > 1:
            raise RuntimeError(
                "SGLANG_TPU_DSA_INDEX_KEY_SHARDS needs plain DSA (index kpool 1) and "
                "a latent shard group that is the whole attention-TP world in order."
            )
        shards = self._index_shards
        width = tpu_envs.SGLANG_TPU_DSA_INDEX_SHARD_TOPK.get()
        # Candidates per rank: whole lanes, at least an even share of the top-k.
        width = max(-(-self._topk // shards), min(width, self._topk))
        self._index_shard_width = -(-width // 128) * 128
        self._index_tables_op = ops.build_index_shard_tables_op(
            shards=shards, page_size=self.page_size
        )
        self._index_shard_topk_op = ops.build_index_shard_topk_op()
        self._index_shard_merge_op = ops.build_index_shard_merge_op()
        self._index_key_store_op = ops.build_index_key_store_shard_op()
        self._index_scratch_op = ops.build_index_key_scratch_op(
            world=self._kv_shard_world, shards=shards
        )

    def _init_kv_shard_split(self) -> None:
        """Ops of the attention token split on a page-sharded cache: store owned
        tokens, gather the batch's live pages unsharded, attend the window there."""
        from sglang_tpu.attention_pallas_mla_kv_shard import (
            build_kv_shard_scratch_attention_op,
            build_kv_shard_scratch_op,
            build_kv_shard_store_op,
        )

        if self._zero_rope:
            raise RuntimeError(
                "SGLANG_TPU_DSA_MLA_KV_SHARDS with the attention token split needs RoPE"
            )
        world, shards = self._attn_split_world, self.mla_shards
        self._kv_shard_store_op = build_kv_shard_store_op()
        self._kv_shard_scratch_op = build_kv_shard_scratch_op(
            world=world, shards=shards
        )
        # Later loop cycles' paired scratch under the gathered-row cap: never merged
        # into cycle 0's (_loop_prefix_regather picks the slots).
        self._kv_shard_scratch_ordered_op = (
            None
            if self._loop_stash_bytes is None
            else build_kv_shard_scratch_op(world=world, shards=shards, ordered=True)
        )
        self._kv_shard_scratch_lse_op = build_kv_shard_scratch_attention_op(False)
        self._kv_shard_scratch_merge_op = build_kv_shard_scratch_attention_op(True)
        if tpu_envs.SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY.get():
            if not self._split_xla_a2a:
                raise RuntimeError(
                    "SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY needs "
                    "SGLANG_TPU_DSA_TOKEN_SPLIT_XLA_A2A"
                )
            from sglang_tpu.attention_pallas_mla_kv_shard import (
                build_padded_query_op,
                build_window_query_unpack_op,
            )
            from sglang_tpu.oneshot_collectives import get_xla_all_to_all_op

            self._padded_query_op = build_padded_query_op()
            self._window_query_unpack_op = build_window_query_unpack_op()
            get_xla_all_to_all_op(world, 0, 0)  # build before torch.compile traces

    def _init_prefill_fused_query(self) -> None:
        """SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS: an unsharded cache's
        per-query kernel takes build_padded_query's query (no token split, no q-block)."""
        min_rows = tpu_envs.SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS.get()
        if not min_rows:
            return
        if (
            self.mla_shards > 1
            or self._prefill_op is not None
            or self._zero_rope
            or not tpu_envs.SGLANG_TPU_GLM_LOOP_PALLAS_DUAL_BANK.get()
        ):
            raise ValueError(
                "SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS needs an unsharded "
                "latent cache with rope, the Pallas dual bank and no q-block prefill op"
            )
        from sglang_tpu.attention_pallas_mla_kv_shard import build_padded_query_op

        if self._padded_query_op is None:
            self._padded_query_op = build_padded_query_op()
        self._fused_q_min_rows = min_rows
        if tpu_envs.SGLANG_TPU_DSA_HEAD_MAJOR_ATTN.get():
            self._head_major_op = _build_pallas_sparse_mla_kernel_op(head_major=True)

    def padded_query_eligible(
        self, forward_batch: ForwardBatch, num_tokens: int, rotary_emb
    ) -> bool:
        """Whether this batch's query comes from build_padded_query: the model then
        skips its W_UK bmm and q rope (SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY). Only
        the page-sharded token split (_forward_*_kv_shard_split) takes that query."""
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
            # The split's fused query (its unpack op is built with it).
            return getattr(self, "_window_query_unpack_op", None) is not None
        assert self._raw_q_stash is None, "an unconsumed raw-query stash"
        self._raw_q_pending = (
            self._raw_q_min_rows > 0
            and num_tokens >= self._raw_q_min_rows
            and self._kv_shard_oneshot(num_tokens)
        )
        if self._raw_q_pending or self._planned_rows(num_tokens):
            return True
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
        """``[T, heads, 640]`` from the q_b output ``q`` [T, heads, nope + rope]: per
        head ``[q_nope @ w_kc, rope(q_pe), 0]``, the token split's all-to-all operand."""
        cos_sin, rot = rotary_emb.tpu_rope_tables(positions)
        assert cos_sin.dtype == q.dtype, (cos_sin.dtype, q.dtype)
        cos_sin, rot = cos_sin.contiguous(), rot.to(q.dtype).contiguous()
        attn, self._padded_query_attn = self._padded_query_attn, None
        w_group = getattr(attn, "w_kc_group", None)
        if self._raw_q_pending and w_group is not None:
            from sglang_tpu.attention_pallas_mla_kv_shard import (
                gather_group_queries_oneshot,
            )

            self._raw_q_pending = False
            # Every head's q_b output, absorbed and roped here as the XLA path does
            # (same bits as the padded kernel; ~30% faster at 16-128 rows).
            group_q = gather_group_queries_oneshot(
                q,
                rank_input=self._mla_shard_role(q.device),
                world=self._kv_shard_world,
                group_size=self.mla_shards,
            )
            nope, rope = w_group.shape[1], rot.shape[0]
            q_nope, q_pe = group_q[..., :nope], group_q[..., nope:]
            absorbed = torch.bmm(q_nope.transpose(0, 1), w_group).transpose(0, 1)
            rotated = torch.matmul(q_pe, rot)
            roped = q_pe * cos_sin[:, None, :rope] + rotated * cos_sin[:, None, rope:]
            self._raw_q_stash = (absorbed.contiguous(), roped.contiguous())
            # Unread by the kv-shard path (it takes the stash): only shapes matter.
            return q.new_zeros((q.shape[0], q.shape[1], self._padded_head_dim))
        self._raw_q_pending = False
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
        """build_padded_query's query and, with SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE,
        ``k_pe`` [T, 1, rope] roped by the same kernel; else ``(query, None)`` and
        the caller ropes k_pe."""
        if self._tail_inputs is not None:
            tail = self._take_tail_query()
            if tail is not None:
                return tail[0], tail[1].view(k_pe.shape)
            # The layer's indexer took no tail: its skipped q_b runs here.
            q = self._tail_inputs[2]()
            self._tail_inputs = None
        if self._takes_head_major(q):
            return self._build_heads_query(
                q=q, k_pe=k_pe, w_kc=w_kc, positions=positions, rotary_emb=rotary_emb
            )
        if not tpu_envs.SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE.get() or self._raw_q_pending:
            query = self.build_padded_query(
                q=q, w_kc=w_kc, positions=positions, rotary_emb=rotary_emb
            )
            return query, None
        from sglang_tpu.attention_pallas_mla_kv_shard import build_padded_key_query_op

        cos_sin, rot = rotary_emb.tpu_rope_tables(positions)
        assert cos_sin.dtype == q.dtype, (cos_sin.dtype, q.dtype)
        self._padded_query_attn = None
        self._raw_q_pending = False
        query, key = build_padded_key_query_op()(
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
        """SGLANG_TPU_DSA_INDEX_TAIL_QUERY: hooks/dsa_tail_query's arm for a layer that
        runs its own indexer (take_tail_q_b decides on its q_b input)."""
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
        """Whether the armed layer's q_b on ``q_lora`` and its query prep run under its
        indexer's last top-k (_index_topk_tail): its plain top-k op, the head-major
        query with the key roped (_build_heads_query), fp8_linear's Pallas q_b. Then
        ``q_b`` (the skipped call) is kept for a layer whose indexer takes no tail."""
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        from sglang_tpu.fp8_linear import fp8_rows_gemm_applies, mla_vc_o_proj_applies
        from sglang_tpu.hooks.mla_padded_query import plain_absorbed_query

        if self._tail_layer is None or self._tail_layer[0] is not attn:
            return False
        _, _, forward_batch = self._tail_layer
        tokens = q_lora.shape[0]
        w_qb = attn.q_b_proj.weight
        if not (
            tpu_envs.SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE.get()
            and q_lora.dtype == torch.bfloat16
            and self._kpool <= 1
            and self._index_shards <= 1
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
        # Core's k_pe: the rope lanes of the fetched latent (cached per forward).
        latent = get_attn_tp_context().fetch_qkv_latent()
        k_pe = latent[..., attn.q_lora_rank + attn.kv_lora_rank :]
        self._tail_inputs = (q_lora, k_pe, q_b)
        return True

    def _index_topk_tail(
        self, forward_batch, *, layer_id, query, key, head_weights, weight_scale,
        key_store,
    ) -> torch.Tensor:  # fmt: skip
        """index_topk's plain op for the armed layer (take_tail_q_b): its q_b and
        head-major query with the roped key also come out, for build_padded_query."""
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
        """The armed layer's (query, roped key) from _index_topk_tail, its head-major
        bookkeeping as _build_heads_query's; None when its indexer took no tail."""
        tail, self._tail_query = self._tail_query, None
        if tail is None:
            return None
        assert not self._head_major_out, "an unconsumed head-major query"
        self._tail_inputs = None
        self._padded_query_attn = None
        self._raw_q_pending = False
        self._head_major_ok = False
        self._head_major_out = True
        return tail

    def _takes_head_major(self, q: torch.Tensor) -> bool:
        """SGLANG_TPU_DSA_HEAD_MAJOR_ATTN for this layer: a fused-query batch whose
        attention output the fused MLA vc + o_proj path takes."""
        from sglang_tpu.fp8_linear import mla_vc_o_proj_applies

        ok, self._head_major_ok = self._head_major_ok, False
        attn = self._padded_query_attn
        return ok and mla_vc_o_proj_applies(
            tokens=q.shape[0], lat=attn.kv_lora_rank, dtype=q.dtype, w_vc=attn.w_vc,
            o_proj=attn.o_proj,
        )  # fmt: skip

    def _build_heads_query(self, *, q, k_pe, w_kc, positions, rotary_emb):
        """build_padded_query_and_key's outputs with the query head-major
        (build_padded_heads_query_op); the layer's attention call then runs the
        head-major op."""
        from sglang_tpu.attention_pallas_mla_kv_shard import build_padded_heads_query_op

        cos_sin, rot = rotary_emb.tpu_rope_tables(positions)
        assert cos_sin.dtype == q.dtype, (cos_sin.dtype, q.dtype)
        assert not self._head_major_out, "an unconsumed head-major query"
        self._padded_query_attn = None
        self._raw_q_pending = False
        self._head_major_out = True
        args = (
            q.reshape(q.shape[0], -1).contiguous(),
            w_kc.contiguous(),
            cos_sin.contiguous(),
            rot.to(q.dtype).contiguous(),
        )
        if not tpu_envs.SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE.get():
            return build_padded_heads_query_op(with_key=False)(*args), None
        if tpu_envs.SGLANG_TPU_DSA_QUERY_PREP_KEY_FIRST.get():
            from sglang_tpu.attention_pallas_mla_kv_shard import build_key_rope_op

            key = build_key_rope_op()(
                k_pe.reshape(k_pe.shape[0], -1).contiguous(), args[2], args[3]
            )
            return build_padded_heads_query_op(with_key=False)(*args), key.view(
                k_pe.shape
            )
        query, key = build_padded_heads_query_op(with_key=True)(
            *args, k_pe.reshape(k_pe.shape[0], -1).contiguous()
        )
        return query, key.view(k_pe.shape)

    def _take_head_major(self) -> bool:
        """Whether this layer's query is head-major (_build_heads_query): its
        attention output is then head-major too, and its o_proj is told so."""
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
    ) -> tuple:
        if q.shape[-1] == layer.v_head_dim:
            return super()._mla_kernel_args(
                q=q, k=k, layer=layer, forward_batch=forward_batch, q_rope=q_rope,
                k_rope=k_rope,
            )  # fmt: skip
        # A query from build_padded_query: it rides in args[0] whole, args[1] is None.
        args = super()._mla_kernel_args(
            q=q[..., : layer.v_head_dim], k=k, layer=layer,
            forward_batch=forward_batch, q_rope=q_rope, k_rope=k_rope,
        )  # fmt: skip
        if self._fused_q_min_rows:
            # The unsharded ops read args[0] whole; args[1] only fills their slot.
            return (q.contiguous(), *args[1:])
        return (q.contiguous(), None, *args[2:])

    def _mla_shard_role(self, device: torch.device) -> torch.Tensor:
        """This rank's role in its shard group, i32[1], as a device value."""
        from sglang.srt.layers.dp_attention import _rank_tensor

        rank = _rank_tensor("attn_tp", device)
        return (rank % self.mla_shards).to(torch.int32).reshape(1)

    def _init_attention_token_split(self) -> None:
        """Set up SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT (on the indexer split)."""
        self._attn_split_world = 0
        self._split_xla_a2a = False
        if not tpu_envs.SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.get():
            return
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel

        # The all-to-all addresses peers by mesh position, which is the global
        # rank (get_pallas_mesh is rank-aligned): the attention-TP group must be
        # the whole world, in order. The pooled indexer has no local rows.
        world = dist.get_world_size()
        self._split_xla_a2a = tpu_envs.SGLANG_TPU_DSA_TOKEN_SPLIT_XLA_A2A.get()
        tp = self._idx_split_size
        self._attn_split_pg = None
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

        # Build before torch.compile traces.
        if self._attn_split_pg is None:
            if self._split_xla_a2a:
                get_xla_all_to_all_op(tp, 0, 1)
                get_xla_all_to_all_op(tp, 1, 0)
            else:
                get_oneshot_all_to_all_op(tp)
        self._window_op = _build_pallas_sparse_mla_kernel_op(window=True)
        self._attn_split_world = tp
        # unsharded token-split fused query
        if (
            tpu_envs.SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY.get()
            and self._window_query_unpack_op is None
            and self._attn_split_pg is None
            and self._split_xla_a2a
        ):
            from sglang_tpu.attention_pallas_mla_kv_shard import (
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
        if self._topk_overlap_debug:
            from sglang_tpu.dsa_topk_overlap_debug import log_and_clear

            pool = _split_pool(self.token_to_kv_pool)
            log_and_clear(pool.debug_buffers[0], "previous forward")
        if self._union_fallback_debug is not None:
            from sglang_tpu.dsa_union_fallback_debug import log_totals

            pool = _split_pool(self.token_to_kv_pool)
            log_totals(pool.debug_buffers[self._union_fallback_debug])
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
        return qblock_tokens_supported(
            num_tokens, pages_per_seq, self.page_size, self._qblock_live_pages
        )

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
            live = tpu_envs.SGLANG_TPU_QBLOCK_SPARSE_MLA_PREFILL_LIVE_PAGES.get()
            self._qblock_live_pages = live
            self._prefill_op = _build_pallas_sparse_mla_kernel_op(
                1, qblock_live_pages=live
            )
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
        """Whether index_topk takes an FP8 query (its scale in head_weights): the
        unsplit, unsharded top-k op does; the shard and token-split ops quantize."""
        return (
            self._kpool <= 1
            and self._index_shards <= 1
            and not self._indexer_split_rows(forward_batch, num_tokens)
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
        if self._index_shards > 1:
            return self._index_topk_shard(
                forward_batch=forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                head_weights=head_weights,
                weight_scale=weight_scale,
                key_store=key_store,
            )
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
        stride_shards = int(os.environ.get("SGLANG_TPU_DSA_DECODE_INDEX_STRIDE_SHARDS", "0"))
        if (
            stride_shards > 1
            and self._dcp == 1
            and (metadata.segments == "decode" or metadata.decode_query_size > 1)
            and num_tokens <= 16
            and self._tail_inputs is None
        ):
            from sglang.srt.layers.dp_attention import _rank_tensor
            from sglang.srt.runtime_context import get_parallel
            from sglang_tpu.dsa_indexer_tpu import build_dsa_index_topk_strided_op
            from sglang_tpu.oneshot_collectives import oneshot_all_gather

            world_size = get_parallel().tp_size
            stride_k = int(os.environ.get("SGLANG_TPU_DSA_DECODE_INDEX_STRIDE_K", "0"))
            shard_k = stride_k if stride_k > 0 else (self._topk // stride_shards)
            need_merge = (shard_k * stride_shards) > self._topk
            if world_size % stride_shards == 0 and (need_merge or shard_k * stride_shards == self._topk):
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
                        group_size=stride_shards,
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
                    from sglang_tpu.dsa_indexer_tpu import build_dsa_strided_merge_op
                    use_sc = os.environ.get("SGLANG_TPU_DSA_STRIDED_MERGE_SC", "0") == "1"
                    return build_dsa_strided_merge_op(use_sc)(all_idx.contiguous(), all_scores.contiguous(), self._topk)
                g_in = (
                    torch.nn.functional.pad(out_local, (0, 0, 0, rows_pad - num_tokens), value=-1)
                    if rows_pad != num_tokens
                    else out_local
                )
                gathered = oneshot_all_gather(
                    g_in.contiguous(),
                    rank_input=role,
                    world_size=world_size,
                    group_size=stride_shards,
                ).view(stride_shards, rows_pad, shard_k)
                return gathered[:, :num_tokens, :].transpose(0, 1).contiguous().view(num_tokens, self._topk)
        if self._tail_inputs is not None:
            rows = self._index_topk_tail(
                forward_batch, layer_id=layer_id, query=query, key=key,
                head_weights=head_weights, weight_scale=weight_scale,
                key_store=key_store,
            )  # fmt: skip
        else:
            # The torch-to-JAX bridge passes raw buffers, so a tensor with strides
            # would be read wrongly. contiguous() makes each input dense.
            rows = self._index_topk_op(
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
        if self._topk_overlap_debug and num_tokens >= 1024:
            from sglang_tpu.dsa_topk_overlap_debug import build_overlap_op

            pages_per_seq = metadata.page_indices.shape[0] // (
                metadata.cu_q_lens.shape[0] - 1
            )
            build_overlap_op()(
                rows,
                _split_pool(self.token_to_kv_pool).debug_buffers[0],
                layer_id,
                pages_per_seq * self.page_size,
            )
        if self._union_fallback_debug is not None:
            self._count_union_fallback(rows, metadata)
        return rows

    def _count_union_fallback(self, rows: torch.Tensor, metadata) -> None:
        """Debug: add this indexer result's block-union decision to the counters."""
        from sglang_tpu import dsa_union_fallback_debug as fallback_debug

        positions = (
            metadata.page_indices.shape[0]
            // (metadata.cu_q_lens.shape[0] - 1)
            * self.page_size
        )
        if not fallback_debug.eligible(rows.shape[0], positions, rows.shape[1]):
            return
        pool = _split_pool(self.token_to_kv_pool)
        fallback_debug.build_fallback_op()(
            rows,
            metadata.cu_q_lens,
            metadata.distribution,
            pool.debug_buffers[self._union_fallback_debug],
            positions,
        )

    def _index_topk_shard(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        weight_scale: float,
        key_store: str,
    ) -> torch.Tensor:
        """index_topk on a page-sharded index-key cache (dsa_index_shard.py).

        Batches the indexer token split takes (prefill-sized) store the step's own
        keys, gather the batch's live index pages unsharded on every rank and run
        the split there: global positions. Smaller batches (decode, verify) score
        this rank's pages and merge the group's top-k by score threshold: this
        rank's winners as local positions (_index_rows_table).
        """
        from sglang_tpu.dsa_index_shard_ops import oneshot_gather_rows
        from sglang_tpu.kernels.mla_shard_gather import scratch_page_indices

        metadata = self.forward_metadata
        num_tokens = query.shape[0]
        role = self._mla_shard_role(query.device)
        cache = self.token_to_kv_pool.get_index_key_cache(layer_id)
        kv_lens = self._kv_lens(forward_batch)
        split_rows = self._indexer_split_rows(forward_batch, num_tokens)
        if split_rows:
            token = self._index_key_store_op(
                key.contiguous(), cache, kv_lens, metadata.page_indices,
                metadata.cu_q_lens, metadata.distribution, role, self._index_shards,
            )  # fmt: skip
            pages, counts = self._shard_pages(
                shards=self._index_shards,
                local_pages=cache.shape[0],
                page_indices=metadata.page_indices,
                kv_lens=kv_lens,
                cu_q_lens=metadata.cu_q_lens,
                distribution=metadata.distribution,
            )
            scratch = self._index_scratch_op(cache, pages, counts, role, token)
            return self._index_topk_token_split(
                forward_batch=forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                head_weights=head_weights,
                weight_scale=weight_scale,
                key_store="xla",
                split_rows=split_rows,
                cache=scratch,
                page_indices=scratch_page_indices(
                    metadata.page_indices,
                    shards=self._index_shards,
                    local_pages=cache.shape[0],
                ),
            )
        local_pages, local_lens, row_lengths, _ = self._index_tables(
            forward_batch, num_tokens
        )
        idx, scores = self._index_shard_topk_op(
            query.contiguous(), key.contiguous(), head_weights.contiguous(), cache,
            kv_lens, metadata.page_indices, metadata.cu_q_lens, metadata.distribution,
            local_pages, local_lens, row_lengths, role, weight_scale,
            self._index_shard_width, self._index_shards, metadata.decode_query_size,
            metadata.segments, key_store,
        )  # fmt: skip
        all_scores = oneshot_gather_rows(
            scores,
            rank_input=role,
            world_size=self._kv_shard_world,
            group_size=self._index_shards,
        )  # [shards, T, width]: every subgroup rank's candidate scores
        return self._index_shard_merge_op(all_scores, idx, role, self._topk)

    def _index_tables(self, forward_batch: ForwardBatch, num_tokens: int) -> tuple:
        """shard_index_tables of this forward and KV lengths, built once per trace."""
        metadata = self.forward_metadata
        kv_lens = self._kv_lens(forward_batch)
        for md, lens, tokens, tables in self._index_tables_memo:
            if md is metadata and lens is kv_lens and tokens == num_tokens:
                return tables
        if self._index_tables_memo and self._index_tables_memo[0][0] is not metadata:
            self._index_tables_memo.clear()
        tables = self._index_tables_op(
            metadata.page_indices,
            kv_lens,
            metadata.cu_q_lens,
            metadata.distribution,
            self._mla_shard_role(kv_lens.device),
            num_tokens,
        )
        self._index_tables_memo.append((metadata, kv_lens, num_tokens, tables))
        return tables

    def _index_rows_table(
        self, forward_batch: ForwardBatch, num_tokens: int, page_indices: torch.Tensor
    ) -> torch.Tensor:
        """The page table this forward's indexer rows index: the local one when the
        index-key cache is sharded and the batch merged by threshold."""
        if self._index_shards <= 1 or self._indexer_split_rows(
            forward_batch, num_tokens
        ):
            return page_indices
        return self._index_tables(forward_batch, num_tokens)[3]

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
        cache: Optional[torch.Tensor] = None,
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
            index_key_cache = (
                self.token_to_kv_pool.get_index_key_cache(layer_id)
                if cache is None
                else cache
            )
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
        split_rows = self._dcp_kpool_split_rows(forward_batch, query.shape[0])
        if split_rows:
            cuts = self._dcp_exchange_row_slice_cuts(scores, split_rows)
            return self._dcp_cut_indices_op(indices, scores, cuts)
        if not _topk_rows_leave_layer(forward_batch):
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
        if _topk_rows_leave_layer(forward_batch):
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
        split_rows = self._dcp_kpool_split_rows(forward_batch, query.shape[0])
        if split_rows:
            return self._index_topk_kpool_dcp_row_slice(
                pool_indices=pool_indices,
                scores=scores,
                kpool=kpool,
                split_rows=split_rows,
            )
        if not _topk_rows_leave_layer(forward_batch):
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
        head_major = self._take_head_major()
        if layer.loop_prefix_layer_id is not None:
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
        if head_major:
            # Fused-query batches only: unsharded, no token split, no q-block op.
            out = self._head_major_op(*args, topk_indices)
            return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        split_rows = self._attention_split_rows(forward_batch, q.shape[0])
        if self.mla_shards > 1:
            if split_rows:
                out = self._forward_mla_kv_shard_split(args, topk_indices, split_rows)
            else:
                rows_table = self._index_rows_table(forward_batch, q.shape[0], args[7])
                out = self._forward_mla_kv_shard(args, topk_indices, rows_table)
            return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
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
        """GLM LoopLM later cycle: its own window plus cycle 0's Top-K bank."""
        from sglang_tpu.glm_loop_attention import (
            loop_dual_bank_attention,
            loop_window_rows,
        )

        assert not self._zero_rope and self._kpool == 1 and self._dcp == 1, (
            "GLM LoopLM later cycles need plain DSA with RoPE and no DCP"
        )
        args = self._mla_kernel_args(
            q=q,
            k=k,
            layer=layer,
            forward_batch=forward_batch,
            q_rope=q_rope,
            k_rope=k_rope,
        )
        ql_nope, q_pe = args[0], args[1]
        kv_lens, page_indices, cu_q_lens = args[6], args[7], args[8]
        distribution, sm_scale, k_scale = args[10], args[11], args[12]
        pool = self.token_to_kv_pool
        prefix_layer = layer.loop_prefix_layer_id
        if self.mla_shards > 1:
            prefix_caches = (
                pool.get_nope_cache(prefix_layer),
                pool.get_rope_cache(prefix_layer),
            )
            split_rows = self._attention_split_rows(forward_batch, q.shape[0])
            if split_rows:
                out = self._forward_loop_kv_shard_split(
                    args,
                    prefix_caches=prefix_caches,
                    prefix_rows=topk_indices,
                    window=layer.loop_window,
                    rows=split_rows,
                    regather=self._loop_prefix_regather(
                        prefix_layer, split_rows, topk_indices.shape[-1]
                    ),
                )
            else:
                out = self._forward_loop_later_cycle_kv_shard(
                    args,
                    prefix_caches=prefix_caches,
                    prefix_topk=topk_indices,
                    prefix_table=self._index_rows_table(
                        forward_batch, q.shape[0], args[7]
                    ),
                    window=layer.loop_window,
                )
            return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        if tpu_envs.SGLANG_TPU_GLM_LOOP_PALLAS_DUAL_BANK.get():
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
            dual_bank_args = (
                *args[:6],
                *prefix_caches,
                kv_lens,
                page_indices,
                cu_q_lens,
            )
            tail = (
                distribution,
                topk_indices.contiguous(),
                window_rows,
                sm_scale,
                1.0 if k_scale is None else k_scale,
            )
            if (
                self._prefill_op is not None
                and forward_batch.forward_mode.is_extend_without_speculative()
            ):
                # The prefix bank is a plain-DSA prefill: same q-block gate.
                out = _build_loop_dual_bank_variant_op(
                    "prefill", self._qblock_live_pages
                )(*dual_bank_args, cu_q_lens, *tail)
            else:
                out = _build_loop_dual_bank_op(head_major)(*dual_bank_args, *tail)
            return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        assert not self._attention_split_rows(forward_batch, q.shape[0]), (
            "the torch dual-bank path does not run under the attention token split"
        )
        # Store this slot's latents in its own cache; the op's attention over
        # the cycle-0 rows of this slot's cache is not the loop's and is unused.
        self._op(*args, topk_indices)
        out = loop_dual_bank_attention(
            ql_nope=ql_nope,
            q_pe=q_pe,
            prefix_cache=(
                pool.get_nope_cache(prefix_layer),
                pool.get_rope_cache(prefix_layer),
            ),
            current_cache=(
                pool.get_nope_cache(layer.layer_id),
                pool.get_rope_cache(layer.layer_id),
            ),
            topk_positions=topk_indices,
            window=layer.loop_window,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            num_real_seqs=distribution[2],
            page_size=self.page_size,
            sm_scale=sm_scale,
            k_scale=1.0 if k_scale is None else k_scale,
        )
        return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)

    def _forward_mla_kv_shard(
        self, args: tuple, topk_indices: torch.Tensor, rows_table: torch.Tensor
    ):
        """Attention over a latent cache sharded across the group: gather the
        group's queries, attend this rank's candidates, merge into own heads."""
        (ql_nope, q_pe, new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens,
         page_indices, cu_q_lens, _cu_kv_lens, distribution, sm_scale, k_scale,
         _v_scale) = args  # fmt: skip
        role = self._mla_shard_role(ql_nope.device)
        k_scale = 1.0 if k_scale is None else k_scale
        block = self._planned_block(ql_nope, topk_indices.shape[1])
        if block:
            prep = self._ragged_prep(
                topk_indices, rows_table, args, block=block, kpool=max(self._kpool, 1)
            )
            out, lse = self._kv_shard_planned_op(
                self._gather_group_query(ql_nope, q_pe), new_kv_c, new_k_pe,
                cache_nope, cache_rope, kv_lens, page_indices, cu_q_lens, distribution,
                role, *prep[1:], sm_scale, k_scale, self.mla_shards, block,
            )  # fmt: skip
            return self._merge_kv_shards(out, lse)
        ql_nope, q_pe = self._gather_group_queries(ql_nope, q_pe)
        out, lse = self._kv_shard_op(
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
            rows_table,
            role,
            sm_scale,
            k_scale,
            self.mla_shards,
            max(self._kpool, 1),
        )
        return self._merge_kv_shards(out, lse)

    def _planned_block(self, ql_nope: torch.Tensor, width: int) -> int:
        """The planned path's ragged block for rows of ``width``, or 0; ``ql_nope``
        is this rank's [T, heads, ...] query."""
        from sglang_tpu.attention.pallas.mla_sparse_fused import ragged_block_for

        num_tokens, heads = ql_nope.shape[:2]
        if not self._planned_rows(num_tokens):
            return 0
        return ragged_block_for(
            self._ragged_block, num_tokens, heads * self.mla_shards, width
        )

    def _planned_rows(self, num_tokens: int) -> bool:
        """Whether a batch of ``num_tokens`` rows may take the planned path."""
        return (
            self._ragged_block > 0
            and num_tokens <= tpu_envs.SGLANG_TPU_DSA_KV_SHARD_RAGGED_MAX_ROWS.get()
        )

    def _gather_group_query(
        self, ql_nope: torch.Tensor, q_pe: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """The group's whole query [T, group heads, D], rank-major: D 576, or 640
        for build_padded_query's (``q_pe`` None; the raw-query stash if one waits)."""
        if q_pe is not None:
            return self._gather_group_queries_whole(torch.cat([ql_nope, q_pe], dim=-1))
        stash, self._raw_q_stash = self._raw_q_stash, None
        if stash is not None:
            return torch.cat(stash, dim=-1)
        return self._gather_group_queries_whole(ql_nope)

    def _ragged_prep(
        self,
        rows: torch.Tensor,
        table: torch.Tensor,
        args: tuple,
        *,
        block: int,
        kpool: int,
    ) -> tuple:
        """One bank's ragged gather plan and one-bank row plan
        (build_kv_shard_ragged_prep_op), built once per forward for each rows and
        page table, not per layer."""
        cu_q_lens, distribution, total_num_pages = args[8], args[10], args[4].shape[0]
        return self._per_forward(
            self._ragged_memo,
            tensors=(rows, table, cu_q_lens, distribution),
            key=("prep", block, kpool, total_num_pages),
            build=lambda: self._ragged_prep_op(
                rows.contiguous(),
                table,
                cu_q_lens,
                distribution,
                self._mla_shard_role(rows.device),
                self.page_size,
                total_num_pages,
                block,
                self.mla_shards,
                kpool,
            ),
        )

    def _per_forward(self, memo: list, *, tensors: tuple, key: tuple, build):
        """``build()``'s result for these tensors (by identity) and key, once per
        forward: ``memo`` holds this forward's entries only."""
        metadata = self.forward_metadata
        for md, memo_tensors, memo_key, result in memo:
            same = all(a is b for a, b in zip(memo_tensors, tensors))
            if md is metadata and same and memo_key == key:
                return result
        if memo and memo[0][0] is not metadata:
            memo.clear()
        result = build()
        memo.append((metadata, tensors, key, result))
        return result

    def _kv_shard_oneshot(self, num_tokens: int) -> bool:
        """Whether this batch's shard collectives go one-shot (A2A merge)."""
        return (
            self._a2a_merge_op is not None
            and num_tokens <= _KV_SHARD_ONESHOT_MAX_TOKENS
        )

    def _merge_kv_shards(self, out: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
        """The group's partials merged into this rank's heads."""
        from sglang_tpu.attention_pallas_mla_kv_shard import merge_kv_shards

        if self._kv_shard_oneshot(out.shape[0]):
            return self._a2a_merge_op(out, lse)
        return merge_kv_shards(out, lse, self._mla_group)

    def _gather_group_queries(
        self, ql_nope: torch.Tensor, q_pe: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Every head of the shard group, rank-major, with one all-gather of the
        concatenated query instead of one per part."""
        from sglang_tpu.attention.pallas.mla_sparse_fused import NOPE_DIM, ROPE_DIM

        if q_pe is None:
            # build_padded_query's [T, heads, padded] query: the group's from the
            # raw-query stash (absorbed nope, roped rope), else gathered here.
            stash, self._raw_q_stash = self._raw_q_stash, None
            if stash is not None:
                return stash
            q = self._gather_group_queries_whole(ql_nope)
            return (
                q[..., :NOPE_DIM].contiguous(),
                q[..., NOPE_DIM : NOPE_DIM + ROPE_DIM].contiguous(),
            )
        nope = ql_nope.shape[-1]
        q = self._gather_group_queries_whole(torch.cat([ql_nope, q_pe], dim=-1))
        return q[..., :nope].contiguous(), q[..., nope:].contiguous()

    def _gather_group_queries_whole(self, q: torch.Tensor) -> torch.Tensor:
        """[T, heads, D] of this rank to [T, group heads, D], rank-major."""
        from sglang_tpu.attention_pallas_mla_kv_shard import (
            gather_group_queries_oneshot,
        )

        if self._kv_shard_oneshot(q.shape[0]):
            q = gather_group_queries_oneshot(
                q,
                rank_input=self._mla_shard_role(q.device),
                world=self._kv_shard_world,
                group_size=self.mla_shards,
            )
        else:
            q = self._mla_group.all_gather(q, dim=1)
        return q

    def _forward_loop_later_cycle_kv_shard(
        self,
        args: tuple,
        *,
        prefix_caches: tuple[torch.Tensor, torch.Tensor],
        prefix_topk: torch.Tensor,
        prefix_table: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        """The later-cycle dual bank on sharded caches: both banks attend this
        rank's candidates for the group's heads, then the group merges."""
        from sglang_tpu.glm_loop_attention import loop_window_rows

        (ql_nope, q_pe, new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens,
         page_indices, cu_q_lens, _cu_kv_lens, distribution, sm_scale, k_scale,
         _v_scale) = args  # fmt: skip
        num_tokens = ql_nope.shape[0]
        window_rows = self._per_forward(
            self._ragged_memo,
            tensors=(kv_lens, cu_q_lens, distribution),
            key=("window", num_tokens, window),
            build=lambda: loop_window_rows(
                num_tokens=num_tokens,
                window=window,
                kv_lens=kv_lens,
                cu_q_lens=cu_q_lens,
                num_real_seqs=distribution[2],
            ),
        )
        role = self._mla_shard_role(ql_nope.device)
        k_scale = 1.0 if k_scale is None else k_scale
        block = self._planned_block(ql_nope, window_rows.shape[1])
        if block and prefix_topk.shape[1] % block == 0:
            prefix = self._ragged_prep(
                prefix_topk, prefix_table, args, block=block, kpool=1
            )
            current = self._ragged_prep(
                window_rows, page_indices, args, block=block, kpool=1
            )
            plan = self._per_forward(
                self._ragged_memo,
                tensors=(prefix[0], current[0], cu_q_lens, distribution),
                key=("row_plan", block),
                build=lambda: self._ragged_row_plan_op(
                    prefix[0], current[0], cu_q_lens, distribution, block
                ),
            )
            out, lse = self._kv_shard_loop_planned_op(
                self._gather_group_query(ql_nope, q_pe), new_kv_c, new_k_pe,
                cache_nope, cache_rope, *prefix_caches, kv_lens, page_indices,
                cu_q_lens, distribution, role, prefix[1], prefix[2], current[1],
                current[2], *plan, sm_scale, k_scale, self.mla_shards, block,
            )  # fmt: skip
            return self._merge_kv_shards(out, lse)
        ql_nope, q_pe = self._gather_group_queries(ql_nope, q_pe)
        out, lse = self._kv_shard_loop_op(
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            *prefix_caches,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            prefix_topk.contiguous(),
            window_rows,
            prefix_table,
            role,
            sm_scale,
            k_scale,
            self.mla_shards,
        )
        return self._merge_kv_shards(out, lse)

    def _loop_prefix_regather(self, prefix_layer: int, rows: int, width: int) -> bool:
        """Whether a later-cycle slot (token split, page-sharded caches) rebuilds
        its paired layer's scratch and gathers its Top-K rows again. Otherwise
        XLA merges that rebuild into cycle 0's identical one, and cycle 0's
        gathered rows (rows x width x 640 B per rank) stay alive until this slot.
        The first loop offsets whose rows fit SGLANG_TPU_GLM_LOOP_PREFIX_STASH_MIB
        keep reusing; later offsets rebuild. ``rows`` is static per compiled
        batch size, so only large buckets rebuild."""
        if self._loop_stash_bytes is None:
            return False
        keep = self._loop_stash_bytes // (rows * width * _LOOP_PREFIX_ROW_BYTES)
        return prefix_layer - self._loop_first_slot >= keep

    def _kv_shard_scratch(
        self,
        caches,
        args: tuple,
        *,
        dep: torch.Tensor,
        window: int = 0,
        ordered: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The batch's live pages of a page-sharded layer cache, unsharded on
        every rank (mla_shard_gather); ``dep`` (f32[1]) orders it. ``ordered``:
        ``dep`` is a kernel operand, so XLA never merges the call into an earlier
        identical one (build_kv_shard_scratch_op)."""
        kv_lens, page_indices, cu_q_lens, distribution = (
            args[6], args[7], args[8], args[10]
        )  # fmt: skip
        pages, counts = self._shard_pages(
            shards=self.mla_shards,
            local_pages=caches[0].shape[0],
            page_indices=page_indices,
            kv_lens=kv_lens,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            window=window,
        )
        op = self._kv_shard_scratch_ordered_op if ordered else self._kv_shard_scratch_op
        return op(
            *caches, pages, counts, self._mla_shard_role(page_indices.device), dep
        )

    def _shard_pages(
        self,
        *,
        shards: int,
        local_pages: int,
        page_indices: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        window: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The scratch gathers' copy list (this rank's live local pages, every
        role's count), built once per forward and look-back, not per layer."""
        return self._per_forward(
            self._shard_pages_memo,
            tensors=(page_indices, kv_lens, cu_q_lens, distribution),
            key=(shards, local_pages, window),
            build=lambda: self._kv_shard_pages_ops[shards](
                page_indices,
                kv_lens,
                cu_q_lens,
                distribution,
                self._mla_shard_role(page_indices.device),
                local_pages,
                window,
            ),
        )

    def _kv_shard_store(self, args: tuple) -> torch.Tensor:
        """Store this step's tokens on their owners' pages; an f32[1] token after it."""
        (_q, _pe, new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens, page_indices,
         cu_q_lens, _cu_kv_lens, distribution, *_rest) = args  # fmt: skip
        return self._kv_shard_store_op(
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            self._mla_shard_role(new_kv_c.device),
            self.mla_shards,
        )

    def _forward_mla_kv_shard_split(
        self, args: tuple, topk_indices: torch.Tensor, rows: int
    ) -> torch.Tensor:
        """The attention token split on a page-sharded latent cache: store the
        owned tokens, gather the batch's live pages unsharded on every rank, then
        attend this rank's window with every head there (_forward_mla_token_split)."""
        ql_nope, q_pe, cu_q_lens = args[0], args[1], args[8]
        (num_tokens, heads), nope = ql_nope.shape[:2], args[2].shape[-1]
        q, window_cu_q_lens, _ = self._split_queries(ql_nope, q_pe, cu_q_lens, rows)
        token = self._kv_shard_store(args)
        scratch = self._kv_shard_scratch(args[4:6], args, dep=token)
        out, _lse = self._kv_shard_scratch_lse_op(
            q[..., :nope].contiguous(),
            q[..., nope:].contiguous(),
            *scratch,
            args[7],
            window_cu_q_lens,
            args[10],
            topk_indices.contiguous(),
            args[11],
            1.0 if args[12] is None else args[12],
            self.mla_shards,
        )  # [rows, world * heads, 512]
        return self._unsplit_output(out, heads=heads, num_tokens=num_tokens)

    def _forward_loop_kv_shard_split(
        self,
        args: tuple,
        *,
        prefix_caches: tuple[torch.Tensor, torch.Tensor],
        prefix_rows: torch.Tensor,
        window: int,
        rows: int,
        regather: bool = False,
    ) -> torch.Tensor:
        """_forward_loop_token_split on page-sharded caches: the prefix bank over
        the paired layer's gathered scratch, then this layer's window bank over
        its own (only pages the window reaches), merged by lse. ``regather``:
        rebuild the paired scratch here (_loop_prefix_regather); otherwise XLA
        reuses cycle 0's scratch and gathered rows."""
        from sglang_tpu.glm_loop_attention import loop_window_rows

        ql_nope, q_pe, kv_lens, cu_q_lens, distribution = (
            args[0], args[1], args[6], args[8], args[10]
        )  # fmt: skip
        (num_tokens, heads), nope = ql_nope.shape[:2], args[2].shape[-1]
        assert prefix_rows.shape[0] == rows, (prefix_rows.shape, rows)
        q, window_cu_q_lens, rank = self._split_queries(ql_nope, q_pe, cu_q_lens, rows)
        token = self._kv_shard_store(args)
        window_rows = loop_window_rows(
            num_tokens=num_tokens,
            window=window,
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
        q_nope, q_rope = q[..., :nope].contiguous(), q[..., nope:].contiguous()
        k_scale = 1.0 if args[12] is None else args[12]
        attend = (args[7], window_cu_q_lens, distribution)
        # Not before this layer's query: the paired cache is ready at step start.
        dep = q_rope.reshape(-1)[:1].float() + token
        out_p, lse_p = self._kv_shard_scratch_lse_op(
            q_nope, q_rope,
            *self._kv_shard_scratch(prefix_caches, args, dep=dep, ordered=regather),
            *attend, prefix_rows.contiguous(), args[11], k_scale, self.mla_shards,
        )  # fmt: skip
        # After the prefix bank: its scratch is dead before this one is gathered.
        own = self._kv_shard_scratch(
            args[4:6], args, dep=lse_p.reshape(-1)[:1], window=window
        )
        out = self._kv_shard_scratch_merge_op(
            q_nope, q_rope, *own, *attend,
            window_rows.index_select(0, local).contiguous(), out_p, lse_p,
            args[11], k_scale, self.mla_shards,
        )  # fmt: skip
        return self._unsplit_output(out, heads=heads, num_tokens=num_tokens)

    def _forward_mla_token_split(
        self, args: tuple, topk_indices: torch.Tensor, rows: int
    ) -> torch.Tensor:
        """Prefill attention with SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.

        Each rank holds its heads' queries for all T tokens and the indexer
        rows of its window ``[rank * rows, (rank + 1) * rows)``. An all-to-all
        gives each rank its window's queries for every head; the window op
        stores the step's latents (every token, on every rank) and attends the
        window; a second all-to-all returns each rank's heads for every token.
        Returns ``[T, heads, 512]``, as the per-query op does.
        """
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
            window_cu_q_lens,  # in the cu_kv_lens slot
            *args[10:],
            topk_indices.contiguous(),
        )  # [rows, world * heads, 512]
        return self._unsplit_output(out, heads=heads, num_tokens=num_tokens)

    def _split_queries(
        self, ql_nope: torch.Tensor, q_pe: Optional[torch.Tensor], cu_q_lens, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """This rank's window of queries for every head, ``[rows, world * heads,
        512 + 64]`` (``[..., 640]`` when ``q_pe`` is None: ``ql_nope`` is then
        build_padded_query's whole query), the window's cu_q_lens and the rank (a
        device value)."""
        from sglang.srt.layers.dp_attention import _rank_tensor
        from sglang_tpu.oneshot_collectives import oneshot_all_to_all

        num_tokens, heads, _ = ql_nope.shape
        world = self._attn_split_world
        # Send block j = window j's tokens: [world, rows * heads * (512 + 64)].
        q = ql_nope if q_pe is None else torch.cat([ql_nope, q_pe], dim=-1)
        if world * rows != num_tokens:
            q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, world * rows - num_tokens))
        if q_pe is None:
            from sglang_tpu.oneshot_collectives import xla_all_to_all

            # Received block i = rank i's heads, source-major; one Pallas copy puts
            # them at block i of the head axis (XLA's own transpose is ~3.5x slower).
            q = xla_all_to_all(q, world_size=world, split_axis=0, concat_axis=0, process_group=self._attn_split_pg)
            q = self._window_query_unpack_op(q.view(world, rows, heads, -1))
        elif self._attn_split_pg is not None:
            import torch.distributed as dist

            inp = q.view(world, rows, heads, -1).contiguous()
            recv = torch.empty_like(inp)
            dist.all_to_all_single(recv, inp, group=self._attn_split_pg)
            q = recv.transpose(0, 1).reshape(rows, world * heads, -1).contiguous()
        elif self._split_xla_a2a:
            from sglang_tpu.oneshot_collectives import xla_all_to_all

            # Window j's rows go to rank j; rank i's heads land at block i of
            # the head axis: [rows, world * heads, 512 + 64] directly.
            q = xla_all_to_all(q, world_size=world, split_axis=0, concat_axis=1)
        else:
            q = oneshot_all_to_all(q.reshape(world, -1), world_size=world)
            # Received block i = rank i's heads: [rows, world * heads, 512 + 64].
            q = q.view(world, rows, heads, -1).transpose(0, 1)
            q = q.reshape(rows, world * heads, -1)
        # The window's own cu_q_lens: each request's tokens inside the window.
        rank = _rank_tensor("attn_tp", q.device)
        window_cu_q_lens = (cu_q_lens - rank * rows).clamp(0, rows).to(torch.int32)
        return q, window_cu_q_lens, rank

    def _unsplit_output(
        self, out: torch.Tensor, *, heads: int, num_tokens: int
    ) -> torch.Tensor:
        """``[rows, world * heads, 512]`` window outputs back to this rank's
        heads for every token, ``[T, heads, 512]``."""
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

            # Head block i (rank i's heads) goes to rank i; window j's rows land
            # at block j of the token axis: [world * rows, heads, 512].
            out = xla_all_to_all(out, world_size=world, split_axis=1, concat_axis=0)
            return out[:num_tokens]
        # Send block i = this window for rank i's heads; receive every window.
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
        """The later-cycle dual bank under the attention token split: each rank
        attends its window of tokens with every head on both banks (its
        cycle-0 rows are already the window's) and the outputs return as in
        _forward_mla_token_split. Returns ``[T, heads, 512]``."""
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
        out = _build_loop_dual_bank_variant_op("window")(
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
        )  # [rows, world * heads, 512]
        return self._unsplit_output(out, heads=heads, num_tokens=num_tokens)

    def forward_mla_window_local(
        self,
        *,
        q_window: torch.Tensor,  # bf16[rows, all_heads, 640] (or 576)
        k_nope: torch.Tensor,  # bf16[T, 1, 512]
        k_rope: torch.Tensor,  # bf16[T, 1, 64]
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        topk_indices: torch.Tensor,  # i32[rows, topk]
        rows: int,
    ) -> torch.Tensor:
        """Run this rank's window attention locally on [rows, all_heads, 640] with ZERO all_to_all."""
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
            return _build_loop_dual_bank_variant_op("window")(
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
            )  # [rows, all_heads, 512]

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
        )  # [rows, all_heads, 512]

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
