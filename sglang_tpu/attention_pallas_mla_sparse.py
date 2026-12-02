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
    cp_lse_ag_out_rs,
    gather_heads,
)
from sglang_tpu.dsa_index_dcp import (
    DcpIndexRows,
    assemble_dense_index_cache,
    build_dsa_index_key_store_gather_dcp_op,
    build_dsa_index_topk_dcp_op,
    build_dsa_kpool_score_op,
    build_dsa_kpool_score_split_op,
    build_dsa_kpool_store_gather_dcp_op,
    build_dsa_kpool_topk_dcp_op,
    build_dsa_topk_merge_dcp_op,
    build_dsa_topk_threshold_merge_dcp_op,
    dcp_verify_rows,
    dense_index_page_indices,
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

# The threshold merge of the sharded DCP index (SGLANG_TPU_DCP_TOPK_THRESHOLD_
# MERGE) sums rows x dcp x topk keys per search step; decode and verify
# batches stay far below this, and larger ones keep the gathering merge.
_DCP_THRESHOLD_MERGE_MAX_ROWS = 1024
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


def _index_kv_lens(backend, forward_batch: ForwardBatch) -> torch.Tensor:
    if backend._dcp > 1:
        return backend.forward_metadata.dcp_kv_lens_global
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
            self._kpool_store_gather_dcp_op = build_dsa_kpool_store_gather_dcp_op(
                self._dcp, interleave
            )
            self._kpool_score_op = build_dsa_kpool_score_op()
            self._kpool_score_split_op = build_dsa_kpool_score_split_op()
            if getattr(self, "_kpool_expand_op", None) is None:
                self._kpool_expand_op = build_dsa_kpool_expand_op()
        else:
            self._index_topk_dcp_op = build_dsa_index_topk_dcp_op(self._dcp, interleave)
            self._index_key_store_gather_op = build_dsa_index_key_store_gather_dcp_op(
                self._dcp, interleave
            )
        self._topk_merge_dcp_op = build_dsa_topk_merge_dcp_op()
        self._topk_threshold_merge_dcp_op = (
            build_dsa_topk_threshold_merge_dcp_op()
            if tpu_envs.SGLANG_TPU_DCP_TOPK_THRESHOLD_MERGE.get()
            else None
        )

    def _init_attention_token_split(self) -> None:
        """Set up SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT (on the indexer split)."""
        self._attn_split_world = 0
        if not tpu_envs.SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.get():
            return
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel

        # The all-to-all addresses peers by mesh position, which is the global
        # rank (get_pallas_mesh is rank-aligned): the attention-TP group must be
        # the whole world, in order. The pooled indexer has no local rows.
        world = dist.get_world_size()
        if (
            self._kpool > 1
            or self._idx_split_group is None
            or self._idx_split_size != world
            or get_parallel().attn_tp_rank != dist.get_rank()
        ):
            raise RuntimeError(
                "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT needs plain DSA "
                "(index kpool 1) and an attention-TP group that spans the "
                "world in rank order."
            )
        if self._dcp > 1:
            raise RuntimeError(
                "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT splits prefill "
                "attention over the attention-TP ranks, whose KV caches hold "
                "different stripes under decode context parallelism."
            )
        from sglang_tpu.oneshot_collectives import get_oneshot_all_to_all_op

        get_oneshot_all_to_all_op(world)  # build before torch.compile traces
        self._window_op = _build_pallas_sparse_mla_kernel_op(window=True)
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
        if self.raw_ring_pages_cnt:
            self.forward_metadata.raw_page_base = self._raw_page_base(forward_batch)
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

    def _raw_page_base(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """i32[rows]: each row's first raw-ring page, its request slot times the ring."""
        from sglang_tpu.cp_forward import get_tpu_cp_layout

        if get_tpu_cp_layout(forward_batch) is not None:
            raise NotImplementedError(
                "The pooled indexer's raw ring addresses one row per request; "
                "prefill context parallelism runs two pseudo-rows per request."
            )
        rows = forward_batch.req_pool_indices_cpu
        if rows is None:
            rows = forward_batch.req_pool_indices
        base = rows.to(torch.int32) * self.raw_ring_pages_cnt
        return base.to(forward_batch.seq_lens.device, non_blocking=True)

    def _raw_ring_args(self) -> tuple[torch.Tensor, int]:
        """(raw_page_base, raw_ring_pages_cnt) for the pooled indexer ops. Without a
        ring the op ignores the base, so kv_lens stands in as an i32[rows] input."""
        metadata = self.forward_metadata
        if self.raw_ring_pages_cnt:
            return metadata.raw_page_base, self.raw_ring_pages_cnt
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

        Returns global positions, as the replicated indexer does, for
        _forward_mla_dcp, which localizes them. Decode and target verify score
        each rank's shard and merge the group's candidates; any other forward
        (prefill) scores an unsharded copy of the batch's index keys. The
        branch is a function of the forward mode alone, so every rank of the
        group takes it and issues the same collectives.
        """
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            return self._index_topk_dcp_shards(
                forward_batch=forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                head_weights=head_weights,
                weight_scale=weight_scale,
            )
        return self._index_topk_dcp_gathered(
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
        raw_base = md.raw_page_base if getattr(self, "raw_ring_pages_cnt", 0) else None
        if not forward_batch.forward_mode.is_target_verify():
            return DcpIndexRows(
                seq_lens=md.dcp_kv_lens_global,
                page_indices=md.page_indices,
                cu_q_lens=md.cu_q_lens,
                distribution=md.distribution,
                segments=md.segments,
                raw_page_base=raw_base,
            )
        assert forward_batch.spec_info is not None
        return dcp_verify_rows(
            global_lens=md.dcp_kv_lens_global,
            page_indices=md.page_indices,
            distribution=md.distribution,
            width=forward_batch.spec_info.num_tokens_per_req,
            raw_page_base=raw_base,
        )

    def _dcp_threshold_merge(self, forward_batch: ForwardBatch, rows: int) -> bool:
        """Whether this forward merges the sharded top-k by score threshold.

        Static per trace (env, batch bucket, capture state), so every rank of
        the group decides alike. Its rows are each rank's own winners, not the
        whole top-k, so it is skipped when the rows leave the layer.
        """
        return (
            self._topk_threshold_merge_dcp_op is not None
            and rows <= _DCP_THRESHOLD_MERGE_MAX_ROWS
            and not _topk_rows_leave_layer(forward_batch)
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
        )
        # A rank that owns no key of a row returns it all -1; its scores go to
        # -inf before they cross the group, so they never displace a winner.
        scores = torch.where(indices >= 0, scores, _BITS_NEG_INF)
        if self._dcp_threshold_merge(forward_batch, query.shape[0]):
            # Only the scores cross the group; each rank keeps its own winners.
            all_scores = _all_reduce_gather(
                scores.unsqueeze(0), self._dcp_group, self._dcp, cp_rank, dim=0
            )  # i32[dcp, num_tokens, topk]
            return self._topk_threshold_merge_dcp_op(
                all_scores, indices, scores, cp_rank, self._topk
            )
        # One gather for both: int32 sums of zero-padded blocks are exact.
        candidates = _all_reduce_gather(
            torch.stack([indices, scores]).unsqueeze(0),
            self._dcp_group,
            self._dcp,
            cp_rank,
            dim=0,
        )  # i32[dcp, 2, num_tokens, topk]
        return self._topk_merge_dcp_op(
            candidates[:, 0].contiguous(), candidates[:, 1].contiguous(), self._topk
        )

    def _index_topk_dcp_gathered(
        self,
        *,
        forward_batch: ForwardBatch,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        weight_scale: float,
    ) -> torch.Tensor:
        """Prefill: store the owned keys, gather the group's index pages of
        every page-table slot of the batch into an unsharded cache, and run the
        unsharded indexer on it (rows equal to an unsharded server's).

        The gather reads the whole stripe page table, ``bs * pages_per_seq``
        widened pages: one static shape per prefill graph (no gather buckets
        to compile), and the extent a cap bucket would read anyway. Slots
        past a row's length hold whatever page the table names there; the
        indexer reads only up to each row's length.
        """
        md = self.forward_metadata
        num_seqs = md.cu_q_lens.shape[0] - 1
        stripe = md.page_indices
        global_lens = md.dcp_kv_lens_global
        cp_rank = self._dcp_rank_input()
        pages = self._index_key_store_gather_op(
            key.contiguous(),
            self.token_to_kv_pool.get_index_key_cache(layer_id),
            global_lens,
            stripe,
            md.cu_q_lens,
            md.distribution,
            cp_rank,
            stripe,
        )
        dense = assemble_dense_index_cache(pages, self._dcp_group, self._dcp, cp_rank)
        dense_pages = dense_index_page_indices(
            num_seqs=num_seqs,
            pages_per_seq=stripe.shape[0] // num_seqs,
            dcp=self._dcp,
            device=stripe.device,
        )
        # Every attention-TP rank now holds the unsharded index keys, as
        # without DCP, so the token split applies unchanged. The dense copy is
        # discarded after the layer: the indexer's store into it only repeats
        # the keys the gather brought.
        split_rows = self._indexer_split_rows(forward_batch, query.shape[0])
        if split_rows:
            return self._index_topk_token_split(
                forward_batch=forward_batch,
                layer_id=layer_id,
                query=query,
                key=key,
                head_weights=head_weights,
                weight_scale=weight_scale,
                key_store="xla",
                split_rows=split_rows,
                index_key_cache=dense,
                page_indices=dense_pages,
                kv_lens=global_lens,
            )
        return self._index_topk_op(
            query.contiguous(),
            key.contiguous(),
            head_weights.contiguous(),
            dense,
            global_lens,
            dense_pages,
            md.cu_q_lens,
            md.distribution,
            weight_scale,
            self._topk,
            md.decode_query_size,
            md.segments,
            "xla",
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
        """index_topk_kpool under DCP with sharded index keys (dsa_index_dcp)."""
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            return self._index_topk_kpool_dcp_shards(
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
        return self._index_topk_kpool_dcp_gathered(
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

    def _index_topk_kpool_dcp_shards(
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
        """Decode / verify: store owned raw keys, compress owned pools, score
        this rank's pooled shard, merge the group's top ``topk // kpool`` pools
        and expand them to global token positions plus the open-pool tail."""
        md = self.forward_metadata
        pool = self.token_to_kv_pool
        rows = self._dcp_index_rows(forward_batch)
        cp_rank = self._dcp_rank_input()
        raw_ring_pages_cnt = getattr(self, "raw_ring_pages_cnt", 0)
        raw_page_base = (
            rows.raw_page_base if rows.raw_page_base is not None else rows.seq_lens
        )
        n_pick = self._topk // kpool
        # Each expanded verify row is a 1-token sequence, so max_query_length=1.
        max_q = (
            1
            if forward_batch.forward_mode.is_target_verify()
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
            max_q,
            raw_ring_pages_cnt,
        )
        scores = torch.where(pool_indices >= 0, scores, _BITS_NEG_INF)
        if self._dcp_threshold_merge(forward_batch, query.shape[0]):
            all_scores = _all_reduce_gather(
                scores.unsqueeze(0), self._dcp_group, self._dcp, cp_rank, dim=0
            )
            picked = self._topk_threshold_merge_dcp_op(
                all_scores, pool_indices, scores, cp_rank, n_pick
            )
        else:
            candidates = _all_reduce_gather(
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
            md.dcp_kv_lens_global,
            md.cu_q_lens,
            md.distribution,
            self._topk,
            kpool,
            self._kpool_width,
        )

    def _index_topk_kpool_dcp_gathered(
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
        """Prefill: store owned raw keys and compress owned closing pools,
        gather the group's pooled pages into an unsharded pooled cache, and
        score it without re-storing raw keys."""
        from sglang.srt.layers.dp_attention import _rank_tensor

        md = self.forward_metadata
        pool = self.token_to_kv_pool
        num_seqs = md.cu_q_lens.shape[0] - 1
        stripe = md.page_indices
        global_lens = md.dcp_kv_lens_global
        cp_rank = self._dcp_rank_input()
        raw_page_base, raw_ring_pages_cnt = self._raw_ring_args()
        pages = self._kpool_store_gather_dcp_op(
            key.contiguous(),
            gate.contiguous(),
            ape.contiguous(),
            pool.get_kpool_raw_cache(layer_id),
            pool.get_index_key_cache(layer_id),
            global_lens,
            stripe,
            md.cu_q_lens,
            md.distribution,
            raw_page_base,
            cp_rank,
            stripe,
            kpool,
            _kpool_query_bound(md, num_tokens=query.shape[0]),
            raw_ring_pages_cnt,
        )
        dense_pooled = assemble_dense_index_cache(
            pages, self._dcp_group, self._dcp, cp_rank
        )
        dense_pages = dense_index_page_indices(
            num_seqs=num_seqs,
            pages_per_seq=stripe.shape[0] // num_seqs,
            dcp=self._dcp,
            device=stripe.device,
        )
        num_tokens = query.shape[0]
        split_rows = self._indexer_split_rows(forward_batch, num_tokens)
        if split_rows:
            rank = _rank_tensor("attn_tp", query.device)
            row_start = (rank * split_rows).to(torch.int32).reshape(1)
            local_picked = self._kpool_score_split_op(
                query.contiguous(),
                head_weights.contiguous(),
                dense_pooled,
                global_lens,
                dense_pages,
                md.cu_q_lens,
                md.distribution,
                row_start,
                weight_scale,
                self._topk,
                kpool,
                split_rows,
            )
            picked = _assemble_split_rows(
                local_picked,
                rank,
                self._idx_split_size,
                self._idx_split_group.all_reduce,
            )
            if picked.shape[0] != num_tokens:
                picked = picked[:num_tokens].contiguous()
            return self._kpool_expand_op(
                picked,
                global_lens,
                md.cu_q_lens,
                md.distribution,
                self._topk,
                kpool,
                self._kpool_width,
            )
        return self._kpool_score_op(
            query.contiguous(),
            head_weights.contiguous(),
            dense_pooled,
            global_lens,
            dense_pages,
            md.cu_q_lens,
            md.distribution,
            weight_scale,
            self._topk,
            kpool,
            self._kpool_width,
            md.decode_query_size,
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
            kv_lens=md.dcp_kv_lens_global,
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
        else:
            out = self._op(*args, topk_indices)
        # TODO(sglang-torchtpu#1072): avoid this reshape, as in pallas_tpu_mla.
        return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)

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
        from sglang.srt.layers.dp_attention import _rank_tensor
        from sglang_tpu.oneshot_collectives import oneshot_all_to_all

        ql_nope, q_pe, cu_q_lens = args[0], args[1], args[8]
        num_tokens, heads, nope = ql_nope.shape
        world = self._attn_split_world
        # Send block j = window j's tokens: [world, rows * heads * (512 + 64)].
        q = torch.cat([ql_nope, q_pe], dim=-1)
        if world * rows != num_tokens:
            q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, world * rows - num_tokens))
        q = oneshot_all_to_all(q.reshape(world, -1), world_size=world)
        # Received block i = rank i's heads: [rows, world * heads, 512 + 64].
        q = q.view(world, rows, heads, -1).transpose(0, 1)
        q = q.reshape(rows, world * heads, -1)
        # The window's own cu_q_lens: each request's tokens inside the window.
        rank = _rank_tensor("attn_tp", q.device)
        window_cu_q_lens = (cu_q_lens - rank * rows).clamp(0, rows).to(torch.int32)
        out = self._window_op(
            q[..., :nope].contiguous(),
            q[..., nope:].contiguous(),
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
