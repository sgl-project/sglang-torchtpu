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

import functools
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
    build_dsa_kpool_cut_rows_local_dcp_op,
    build_dsa_kpool_slice_cuts_dcp_op,
    build_dsa_kpool_topk_dcp_op,
    build_dsa_topk_merge_dcp_op,
    build_dsa_topk_threshold_merge_dcp_op,
    dcp_verify_rows,
    kpool_cut_rows_local_supported,
)
from sglang_tpu.dsa_indexer_tpu import (
    build_dsa_index_topk_op,
    build_dsa_index_topk_split_op,
    build_dsa_kpool_context_bounds_op,
    build_dsa_kpool_context_merge_op,
    build_dsa_kpool_context_ranges_op,
    build_dsa_kpool_expand_op,
    build_dsa_kpool_expand_window_op,
    build_dsa_kpool_topk_context_split_op,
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
    key = (qblock_kpool, gather_chunk_tokens, zero_rope, window)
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
                **chunk_kwargs,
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
# Fewest rows per rank of a verify token split: below 9 rows _pick_partition can
# widen the SparseCore top-k's partition (max_p = 32 // rows >= 4); from 9 rows
# up it picks the unsplit call's.
_VERIFY_SPLIT_MIN_ROWS = 9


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
    capturer. A layer must then return every row of the whole top-k, except
    for a seed-only capture (see ``_dcp_seed_select_only``)."""
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer

    spec_info = getattr(forward_batch, "spec_info", None)
    return (
        getattr(forward_batch, "reuse_dsa_topk_indices", False)
        or getattr(spec_info, "dsa_seed_topk_capture", None) is not None
        or get_global_indexer_capturer() is not None
    )


# The one-shot all-gather stages its whole input in VMEM.
_ONESHOT_LSE_MAX_BYTES = 4 * 1024 * 1024


def _oneshot_gather_lse(
    lse: torch.Tensor, *, rank: torch.Tensor, world_size: int
) -> torch.Tensor:
    """``[T, heads]`` of every DCP rank as ``[world_size, T, heads]``: XLA's
    all-gather of this small block is latency-bound."""
    from sglang_tpu.oneshot_collectives import oneshot_all_gather

    out = oneshot_all_gather(lse, rank_input=rank, world_size=world_size)
    return out.view(world_size, *lse.shape)


def _dcp_seed_select_only(
    forward_batch: ForwardBatch, kv_lens: torch.Tensor
) -> Optional[torch.Tensor]:
    """When the only consumer outside the layer is an MTP prefill seed capture
    of one row per request (``dsa_seed_topk_select``), return that ``[bs]``
    index vector so the full ``[T, ...]`` batch can stay on the fast owned-row
    path and only the ``bs`` seed rows run the global all-gather + merge.
    The seed rows must be each request's last prompt row, in request order
    (the pooled seed expand places seed row i at request i's last position)."""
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


def _group_spans_world_in_rank_order(group, attn_tp_rank: int) -> bool:
    """Whether the attention-TP group is the whole world with TP rank = global
    rank: the one-shot Pallas collectives address peers by mesh position, which
    is the global rank (get_pallas_mesh is rank-aligned)."""
    import torch.distributed as dist

    return group.world_size == dist.get_world_size() and attn_tp_rank == dist.get_rank()


def _split_pool(pool):
    """The TPU split MLA pool behind a hybrid linear-attention model's pool."""
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

    return pool.full_kv_pool if isinstance(pool, HybridLinearKVPool) else pool


class TpuPallasSparseMlaAttnBackend(TpuPallasMlaAttnBackend):
    """``pallas_tpu_mla`` with sparse attention: it runs the DSA indexer too."""

    # Set by _build_kernel_op under the q-block opt-in.
    _prefill_op = None
    # Set by _init_dcp_sharded_index under SGLANG_TPU_DCP_SHARDED_INDEX.
    _dcp_sharded_index = False
    runs_own_dcp_forward = True
    # _forward_mla_dcp takes dcp_v_weights (W_UV of every head) in extend.
    projects_dcp_values = True
    # Target verify needs nothing of its own under DCP. Its W rows per request
    # reach _forward_mla_dcp as ragged queries (cu_q_lens), as an extend's do:
    # the indexer selects global positions <= seq_len + i for each row, and
    # sparse_mla_attention_dcp writes the rows' latents at seq_len + i in the
    # owning stripe before attending. The global lengths must count the rows
    # (_build_metadata_host).
    runs_dcp_target_verify = True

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

    def _init_dcp(self) -> None:
        """Build the DCP attention op; the base class set up the DCP group."""
        from sglang.srt.runtime_context import get_parallel

        self._dcp_replicate_q_proj = bool(get_parallel().dcp_replicate_q_proj)
        if self._dcp == 1:
            return
        self._dcp_group_is_world = self._init_dcp_group_is_world()
        if self._prefill_op is not None:
            # TODO(RFC #2441): Supports SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL with DCP
            logger.info(
                "Decode context parallelism: SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_"
                "PREFILL is ignored"
            )
            self._prefill_op = None
        share = -(-self._topk // self._dcp)
        owned_width = -(-2 * share // 128) * 128
        self._dcp_owned_width = owned_width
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

    def _init_dcp_group_is_world(self) -> bool:
        """Whether the DCP group is the whole world in rank order, so one-shot
        collectives (which address peers by mesh position) serve it."""
        import torch.distributed as dist

        if (
            not dist.is_initialized()
            or dist.get_world_size() != self._dcp
            or self._dcp_rank != dist.get_rank()
        ):
            return False
        from sglang_tpu.oneshot_collectives import get_oneshot_all_gather_op

        get_oneshot_all_gather_op(self._dcp)  # build before torch.compile traces
        return True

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
            if not kpool_cut_rows_local_supported(
                page_size=self.page_size, dcp_size=self._dcp, kpool=self._kpool
            ):
                logger.info(
                    "DCP row-slice exchange off: it localizes rows by power-of-two "
                    "shifts (page_size %d, dcp %d, kpool %d).",
                    self.page_size,
                    self._dcp,
                    self._kpool,
                )
                return False
            # The row-slice rows reach the attention op localized and
            # left-packed (_forward_mla_dcp picks the rows_local op for them).
            self._kpool_cut_rows_op = build_dsa_kpool_cut_rows_local_dcp_op(
                page_size=self.page_size, dcp_size=self._dcp
            )
            owned = self._dcp_owned_width
            self._kpool_local_rows_width = -(-self._kpool_width // owned) * owned
            self._dcp_op_rows_local = build_sparse_mla_dcp_op(
                dcp_size=self._dcp,
                zero_rope=self._zero_rope,
                kpool=self._kpool,
                owned_width=owned,
                rows_local=True,
            )
        else:
            self._dcp_cut_indices_op = build_dsa_cut_indices_dcp_op()
        return True

    def _init_attention_token_split(self) -> None:
        """Set up SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT (on the indexer split)."""
        self._attn_split_world = 0
        if not tpu_envs.SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.get():
            return
        from sglang.srt.runtime_context import get_parallel

        if self._idx_split_group is None or not _group_spans_world_in_rank_order(
            self._idx_split_group, get_parallel().attn_tp_rank
        ):
            raise RuntimeError(
                "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT needs the DSA indexer "
                "token split over an attention-TP group that spans the world "
                "in rank order."
            )
        if self._dcp > 1:
            raise RuntimeError(
                "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT splits prefill "
                "attention over the attention-TP ranks, whose KV caches hold "
                "different stripes under decode context parallelism."
            )
        from sglang_tpu.oneshot_collectives import get_oneshot_all_to_all_op

        world = self._idx_split_size
        get_oneshot_all_to_all_op(world)  # build before torch.compile traces
        if self._kpool > 1:
            self._kpool_expand_window_op = build_dsa_kpool_expand_window_op()
        # The kernel's default gather chunk: a window holds at most
        # ceil(T / attn_tp) rows, and on GLM-5.3-Flash at TP8 (512-row windows)
        # 64-token chunks ran no slower than 128 or 256.
        self._window_op = _build_pallas_sparse_mla_kernel_op(
            zero_rope=self._zero_rope, window=True
        )
        self._attn_split_world = world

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
        # A seed-only capture hands its global seed to write_mtp_seed through
        # prepare_mtp_seed_indices in the same forward; one left over means
        # the seed went out as rank-local rows.
        if getattr(self, "_dcp_seed_topk", None) is not None:
            raise RuntimeError(
                "a DCP MTP seed was merged but never reached write_mtp_seed "
                "(prepare_mtp_seed_indices)"
            )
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
        self._kpool_context_ops = None
        self._kpool_context_ranges_op = None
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
            self._kpool_context_ops = (
                build_dsa_kpool_context_bounds_op(),
                build_dsa_kpool_topk_context_split_op(),
                build_dsa_kpool_context_merge_op(),
            )
            if tpu_envs.SGLANG_TPU_DSA_CONTEXT_SPLIT_ONESHOT_GATHER.get() and (
                _group_spans_world_in_rank_order(group, parallel.attn_tp_rank)
            ):
                from sglang_tpu.oneshot_collectives import get_oneshot_slot_gather_op

                get_oneshot_slot_gather_op(group.world_size)  # build before tracing
                self._kpool_context_ranges_op = build_dsa_kpool_context_ranges_op()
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
        decode_query_size = self.forward_metadata.decode_query_size
        if decode_query_size > 1:
            if self._context_split_applies(num_tokens):
                return 0  # index_topk_kpool splits the context instead
            return self._verify_split_rows(num_tokens, decode_query_size)
        if not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed():
            return 0  # decode, idle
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

    def _verify_split_rows(self, num_tokens: int, decode_query_size: int) -> int:
        """Rows per rank of a verify or draft-extend batch (decode_query_size
        rows per request) for the pooled indexer's token split, or 0.

        Unsplit, every rank scores and selects every row, and at long contexts
        that is most of the indexer's time. A window holds whole requests (the
        scoring kernel then batches one request per decode block) and at least
        _VERIFY_SPLIT_MIN_ROWS rows.
        """
        if getattr(self, "_kpool", 1) <= 1:
            return 0
        rows = -(-num_tokens // self._idx_split_size)  # ceil
        rows = max(rows, _VERIFY_SPLIT_MIN_ROWS)
        rows = -(-rows // decode_query_size) * decode_query_size
        # Fewer than two full windows would save less scoring than the
        # all-reduce the split adds.
        return rows if 2 * rows <= num_tokens else 0

    def _context_split_applies(self, num_tokens: int) -> bool:
        """Whether this forward's pooled indexer splits the context of its
        verify or draft-extend rows over attention TP
        (_index_topk_kpool_context_split) instead of splitting the rows: a
        static decision, like _indexer_split_rows. The split's packing takes
        decode_query_size rows for every request slot."""
        # getattr: tests build the backend without __init__.
        if getattr(self, "_kpool_context_ops", None) is None or self._dcp > 1:
            return False
        metadata = self.forward_metadata
        dqs = metadata.decode_query_size
        return dqs > 1 and num_tokens == (metadata.cu_q_lens.shape[0] - 1) * dqs

    def _attention_split_rows(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> int:
        """Rows per rank for the attention token split, or 0 to attend unsplit.

        Static per trace, like _indexer_split_rows: prefill batches the
        indexer splits and the per-query kernel would attend. Batches the
        query-blocked kernel takes keep it. Where the rows leave the layer
        (_topk_rows_leave_layer: the MTP draft prompt's top-k seeds), the
        indexer still assembles the whole batch's rows and each rank attends
        its window of them.
        """
        # getattr: tests build the backend without __init__.
        if not getattr(self, "_attn_split_world", 0):
            return 0
        if not forward_batch.forward_mode.is_extend_without_speculative():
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
            qblock_kpool_supported,
            qblock_tokens_supported,
        )

        metadata = self.forward_metadata
        pages_per_seq = metadata.page_indices.shape[0] // (
            metadata.cu_q_lens.shape[0] - 1
        )
        if self._kpool > 1:
            # Shapes only: a batch whose query block does not fit VMEM also
            # stays unsplit, on the per-query kernel.
            return qblock_kpool_supported(
                num_tokens,
                pages_per_seq,
                self.page_size,
                kpool=self._kpool,
                topk_width=self._kpool_width,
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
        rows under the attention token split (unless the rows leave the layer,
        _topk_rows_leave_layer). Each row lists the chosen key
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
        topk]`` back instead, unless the rows leave the layer
        (_topk_rows_leave_layer). The rank enters as a device tensor, so all ranks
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
        if self._attention_split_rows(
            forward_batch, num_tokens
        ) and not _topk_rows_leave_layer(forward_batch):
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
        if self._context_split_applies(query.shape[0]):
            return self._index_topk_kpool_context_split(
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
            metadata.decode_query_size,
        )  # i32[split_rows, topk // kpool]
        if self._attention_split_rows(
            forward_batch, num_tokens
        ) and not _topk_rows_leave_layer(forward_batch):
            # The attention token split attends this rank's window with these
            # rows; no other rank needs them.
            return self._kpool_expand_window_op(
                local_picked,
                kv_lens,
                metadata.cu_q_lens,
                metadata.distribution,
                row_start,
                self._topk,
                kpool,
                self._kpool_width,
            )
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

    def _index_topk_kpool_context_split(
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
        """index_topk_kpool of verify and draft-extend rows with the context
        split.

        Every rank stores all tokens' raw keys and closes all pools, as
        unsplit. Scoring is split by context, not by rows: the requests' pages,
        end to end, are cut into one equal run per attention-TP rank
        (``context_split_bounds``), and each rank scores every row against its
        run only, so the ranks' scoring work is even however the context is
        spread over the requests, and one long request is shared by all of
        them. Each slice's best pools and their scores reach every rank, and
        the merge picks, per row, the pools an unsplit call picks.
        """
        from sglang.srt.layers.dp_attention import _rank_tensor

        metadata = self.forward_metadata
        pool = self.token_to_kv_pool
        kv_lens = _index_kv_lens(self, forward_batch)
        bounds_op, split_op, merge_op = self._kpool_context_ops
        bounds = metadata.context_split_bounds
        if bounds is None:
            bounds = bounds_op(
                kv_lens,
                metadata.distribution,
                self._idx_split_size,
                self.page_size,
                kpool,
                metadata.decode_query_size,
            )
            metadata.context_split_bounds = bounds
        rank = _rank_tensor("attn_tp", query.device).to(torch.int32).reshape(1)
        raw_page_base, raw_ring_pages_cnt = self._raw_ring_args()
        packed = split_op(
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
            bounds,
            rank,
            raw_page_base,
            weight_scale,
            self._topk,
            kpool,
            _kpool_query_bound(metadata, num_tokens=query.shape[0]),
            raw_ring_pages_cnt,
            metadata.decode_query_size,
        )  # i32[max_num_seqs + attn_tp - 1, decode_query_size, 2, topk // kpool]
        packed = self._gather_context_slices(packed, bounds, rank)
        return merge_op(
            packed,
            bounds,
            kv_lens,
            metadata.cu_q_lens,
            metadata.distribution,
            self._topk,
            kpool,
            self._kpool_width,
        )

    def _gather_context_slices(
        self, packed: torch.Tensor, bounds: torch.Tensor, rank: torch.Tensor
    ) -> torch.Tensor:
        """Every rank's slices of the packed candidates on every rank: each
        rank's slots straight from it, in one hop, when the attention-TP group
        is the whole world (the XLA all-reduce of the 0-padded buffers is
        latency-bound at these sizes); else that all-reduce."""
        # The gather moves whole [rows, 128] tiles of each slot.
        if self._kpool_context_ranges_op is None or packed[0].numel() % 128:
            return self._idx_split_group.all_reduce(packed)
        from sglang_tpu.oneshot_collectives import oneshot_slot_gather

        metadata = self.forward_metadata
        ranges = metadata.context_split_ranges
        if ranges is None:
            ranges = self._kpool_context_ranges_op(bounds)
            metadata.context_split_ranges = ranges
        return oneshot_slot_gather(
            packed, ranges, rank_input=rank, world_size=self._idx_split_size
        )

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
            self._dcp_rank_input(),
            self._topk,
            kpool,
            self._kpool_local_rows_width,
        )

    def _dcp_rows_local(self, forward_batch: ForwardBatch, num_tokens: int) -> bool:
        """Whether this forward's top-k rows came from the pooled row-slice
        exchange, already localized for this rank (kpool_cut_rows_local)."""
        return (
            self._kpool > 1
            and getattr(self, "_dcp_sharded_index", False)
            and self._dcp_kpool_split_rows(forward_batch, num_tokens) > 0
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
        dcp_v_weights: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """``dcp_v_weights`` (``[heads * dcp, 512, v_head_dim]``): project the
        partials before the merge and return ``[T, heads * v_head_dim]``."""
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
        # getattr: tests drive this method on stand-in backends.
        rows_local_op = getattr(self, "_dcp_op_rows_local", None)
        dcp_op = (
            rows_local_op
            if rows_local_op is not None
            and self._dcp_rows_local(forward_batch, q.shape[0])
            else self._dcp_op
        )
        out, lse = dcp_op(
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
            value_proj=dcp_v_weights,
            lse_all_gather=(
                functools.partial(
                    _oneshot_gather_lse, rank=md.dcp_rank, world_size=self._dcp
                )
                if getattr(self, "_dcp_group_is_world", False)
                and lse.numel() * 4 <= _ONESHOT_LSE_MAX_BYTES
                else None
            ),
        )
        return out.to(ql_nope.dtype).reshape(q.shape[0], -1)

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
            out = self._forward_mla_token_split(
                args,
                topk_indices,
                split_rows,
                whole_rows=_topk_rows_leave_layer(forward_batch),
            )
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

    def _forward_mla_token_split(
        self, args: tuple, topk_indices: torch.Tensor, rows: int, whole_rows: bool
    ) -> torch.Tensor:
        """Prefill attention with SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.

        Each rank holds its heads' queries for all T tokens and the indexer
        rows of its window ``[rank * rows, (rank + 1) * rows)`` (``whole_rows``:
        the whole batch's, as the indexer returns rows that leave the layer).
        An all-to-all
        gives each rank its window's queries for every head; the window op
        stores the step's latents (every token, on every rank) and attends the
        window; a second all-to-all returns each rank's heads for every token.
        Returns ``[T, heads, 512]``, as the per-query op does.
        """
        from sglang.srt.layers.dp_attention import _rank_tensor
        from sglang_tpu.oneshot_collectives import oneshot_all_to_all

        ql_nope, q_pe, cu_q_lens = args[0], args[1], args[8]
        num_tokens, heads, nope = ql_nope.shape
        world = self._attn_split_world
        rank = _rank_tensor("attn_tp", ql_nope.device)
        if whole_rows:
            # Take this rank's window.
            assert topk_indices.shape[0] == num_tokens, topk_indices.shape
            if world * rows != num_tokens:
                topk_indices = torch.nn.functional.pad(
                    topk_indices,
                    (0, 0, 0, world * rows - topk_indices.shape[0]),
                    value=-1,
                )
            topk_indices = topk_indices.reshape(world, rows, -1).index_select(
                0, rank.reshape(1)
            )[0]
        # Send block j = window j's tokens: [world, rows * heads * (512 + 64)].
        # A zero rope lane stays home: the window op gets zeros of its own.
        q = ql_nope if self._zero_rope else torch.cat([ql_nope, q_pe], dim=-1)
        if world * rows != num_tokens:
            q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, world * rows - num_tokens))
        q = oneshot_all_to_all(q.reshape(world, -1), world_size=world)
        # Received block i = rank i's heads: [rows, world * heads, 512 (+ 64)].
        q = q.view(world, rows, heads, -1).transpose(0, 1)
        q = q.reshape(rows, world * heads, -1)
        if self._zero_rope:
            window_q_pe = q.new_zeros(rows, world * heads, q_pe.shape[-1])
        else:
            window_q_pe = q[..., nope:].contiguous()
        # The window's own cu_q_lens: each request's tokens inside the window.
        window_cu_q_lens = (cu_q_lens - rank * rows).clamp(0, rows).to(torch.int32)
        out = self._window_op(
            q[..., :nope].contiguous(),
            window_q_pe,
            *args[2:9],
            window_cu_q_lens,  # in the cu_kv_lens slot
            *args[10:],
            topk_indices.contiguous(),
        )  # [rows, world * heads, 512]
        # Send block i = this window for rank i's heads; receive every window.
        out = out.view(rows, world, heads, nope).transpose(0, 1)
        out = oneshot_all_to_all(out.reshape(world, -1), world_size=world)
        return out.view(world * rows, heads, nope)[:num_tokens]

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
