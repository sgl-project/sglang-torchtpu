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
)
from sglang_tpu.dsa_indexer_tpu import (
    build_dsa_index_topk_op,
    build_dsa_index_topk_split_op,
    build_dsa_kpool_expand_op,
    build_dsa_kpool_row_split_ops,
    build_dsa_kpool_shard_ops,
    build_dsa_kpool_topk_op,
    build_dsa_kpool_topk_split_op,
    indexer_forward,
    kpool_indexer_forward,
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
    ``gather_chunk_tokens`` and ``zero_rope`` apply to it as to the per-query op.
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


# f32 -inf as int32 bits: the local scores' padding, below every score.
_SCORE_BITS_NEG_INF = -(1 << 23)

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


def _split_pool(pool):
    """The TPU split MLA pool behind a hybrid linear-attention model's pool."""
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

    return pool.full_kv_pool if isinstance(pool, HybridLinearKVPool) else pool


class TpuPallasSparseMlaAttnBackend(TpuPallasMlaAttnBackend):
    """``pallas_tpu_mla`` with sparse attention: it runs the DSA indexer too."""

    # Set by _build_kernel_op under the q-block opt-in.
    _prefill_op = None
    # Set by _init_index_kv_shard; tests build the backend without __init__.
    _index_shards = 1
    _index_row_split = False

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
        self._init_mla_kv_shards()
        self._init_index_kv_shard()
        self._init_attention_token_split()

    def _init_index_kv_shard(self) -> None:
        """SGLANG_TPU_DSA_INDEX_KV_SHARD: the pooled indexer's ops on a key cache
        split like the latent cache (kpool_indexer_local / kpool_merge_rows)."""
        pool = _split_pool(self.token_to_kv_pool)
        self._index_shards = pool.index_shards
        if self._index_shards <= 1:
            return
        if self._index_shards != self.mla_shards:
            raise ValueError(
                f"index-key split {self._index_shards} != latent split {self.mla_shards}"
            )
        self._index_local_op, self._index_merge_op = build_dsa_kpool_shard_ops(
            self._index_shards, self.mla_role
        )
        self._index_own_pools = self.page_size // self._kpool // self._index_shards
        self._index_row_split = self._init_index_row_split()
        logger.info(
            "Pooled DSA indexer on a split key cache: %d shards, role %d, %d pools "
            "per page per rank, prefill row-slice exchange %s.",
            self._index_shards,
            self.mla_role,
            self._index_own_pools,
            self._index_row_split,
        )

    def _init_index_row_split(self) -> bool:
        """Whether prefill takes the row-slice exchange (_index_rows_by_slice):
        the one-shot all-to-all addresses peers by mesh position, so the shard
        group must be the whole world in rank order. Otherwise prefill keeps the
        all-gather."""
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel

        if (
            self._idx_split_size != self._index_shards
            or dist.get_world_size() != self._index_shards
            or get_parallel().attn_tp_rank != dist.get_rank()
        ):
            return False
        from sglang_tpu.oneshot_collectives import get_oneshot_all_to_all_op

        get_oneshot_all_to_all_op(
            self._index_shards
        )  # build before torch.compile traces
        self._index_cuts_op, self._index_cut_rows_op = build_dsa_kpool_row_split_ops(
            self._index_shards, self.mla_role
        )
        return True

    def _init_attention_token_split(self) -> None:
        """Set up SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT (on the indexer split)."""
        self._attn_split_world = 0
        if not tpu_envs.SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.get():
            return
        if getattr(self, "mla_shards", 1) > 1:
            self._init_kv_shard_owned_rows()
            return
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel

        # The all-to-all addresses peers by mesh position, which is the global
        # rank (get_pallas_mesh is rank-aligned): the attention-TP group must be
        # the whole world, in order.
        world = dist.get_world_size()
        if (
            self._idx_split_group is None
            or self._idx_split_size != world
            or get_parallel().attn_tp_rank != dist.get_rank()
        ):
            raise RuntimeError(
                "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT needs the DSA indexer "
                "token split over an attention-TP group that spans the world in "
                "rank order."
            )
        from sglang_tpu.oneshot_collectives import get_oneshot_all_to_all_op

        get_oneshot_all_to_all_op(world)  # build before torch.compile traces
        self._window_op = _build_pallas_sparse_mla_kernel_op(
            gather_chunk_tokens=self._gather_chunk_tokens,
            zero_rope=self._zero_rope,
            window=True,
        )
        self._attn_split_world = world
        logger.info(
            "DSA attention token split on: %d ranks, index kpool %d, gather "
            "chunk %s, zero rope %s.",
            world,
            self._kpool,
            self._gather_chunk_tokens,
            self._zero_rope,
        )

    def _init_kv_shard_owned_rows(self) -> None:
        """The token split on a split latent cache: each selected row is already
        attended by its owner alone, so prefill gathers only the owner's share
        of each row (sparse_mla_attention_kv_shard's owned_width)."""
        from sglang_tpu.attention.pallas.mla_sparse_fused import (
            QBLOCK_GATHER_CHUNK_TOKENS,
        )
        from sglang_tpu.attention_pallas_mla_kv_shard import build_kv_shard_attention_op

        # A rank's mean share of a row plus headroom (twice the share at 8 shards,
        # share + 384 at 2); tokens holding more run more slices.
        share = -(-self._topk // self.mla_shards)
        width = -(-min(2 * share, share + 384) // 128) * 128
        self._kv_shard_owned_op = build_kv_shard_attention_op(
            zero_rope=self._zero_rope,
            gather_chunk_tokens=QBLOCK_GATHER_CHUNK_TOKENS,
            owned_width=width,
        )
        logger.info(
            "DSA attention token split on the split latent cache: %d shards, "
            "prefill gathers %d slots of each row per rank.",
            self.mla_shards,
            width,
        )

    def _kv_shard_owned_rows(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> bool:
        """Whether this batch attends through the owned-rows op: the prefill
        batches the token split would split."""
        return (
            getattr(self, "_kv_shard_owned_op", None) is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
            and bool(self._indexer_split_rows(forward_batch, num_tokens))
        )

    def _init_mla_kv_shards(self) -> None:
        """The sharded latent cache's ops and group (attention_pallas_mla_kv_shard)."""
        split = _split_pool(self.token_to_kv_pool)
        self.mla_shards, self.mla_role = split.mla_shards, split.mla_role
        self._kv_shard_owned_op = None
        self._kv_shard_bf16_merge = (
            tpu_envs.SGLANG_TPU_DSA_MLA_KV_SHARD_BF16_MERGE.get()
        )
        if self.mla_shards <= 1:
            return
        from sglang_tpu.attention.pallas.mla_sparse.kernel import (
            DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
        )
        from sglang_tpu.attention_pallas_mla_kv_shard import build_kv_shard_attention_op
        from sglang_tpu.mla_kv_shard_group import mla_kv_shard_group

        self._mla_group = mla_kv_shard_group(self.mla_shards)
        self._kv_shard_op = build_kv_shard_attention_op(
            zero_rope=self._zero_rope,
            gather_chunk_tokens=DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        if self.raw_ring_pages_cnt:
            self.forward_metadata.raw_ring_slots = self._raw_ring_slots(forward_batch)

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
        return metadata.device_kv_lens(), 0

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
        rows = self._indexer_split_rows(forward_batch, num_tokens)
        if not rows or self._prefill_takes_qblock(num_tokens):
            return 0
        return rows

    @staticmethod
    def _split_rows_whole(forward_batch: ForwardBatch) -> bool:
        """Whether the top-k rows leave the layer, so the attention token split
        must still put every token's rows together: MTP top-k sharing
        (IndexTopKShareState publishes them, or a layer reuses them) and the
        indexer top-k capturer. Each rank then attends its window of them."""
        from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer

        spec_info = getattr(forward_batch, "spec_info", None)
        return (
            getattr(forward_batch, "reuse_dsa_topk_indices", False)
            or getattr(spec_info, "dsa_seed_topk_capture", None) is not None
            or get_global_indexer_capturer() is not None
        )

    def _keep_window_rows(self, forward_batch: ForwardBatch, num_tokens: int) -> bool:
        """Whether index_topk returns only this rank's window of rows."""
        return bool(
            self._attention_split_rows(forward_batch, num_tokens)
        ) and not self._split_rows_whole(forward_batch)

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
            return qblock_kpool_supported(
                num_tokens,
                pages_per_seq,
                self.page_size,
                self._kpool,
                self._kpool_width,
            )
        return qblock_tokens_supported(num_tokens, pages_per_seq, self.page_size)

    def _build_kernel_op(self):
        # The base class constructor calls this to set self._op. The q-block
        # opt-in adds a prefill op: decode, verify and draft extend keep the
        # per-query kernel.
        self._prefill_op = None
        # The per-query op's gather chunk; the token split's window op keeps it.
        self._gather_chunk_tokens = None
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

        self._gather_chunk_tokens = QBLOCK_GATHER_CHUNK_TOKENS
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
        """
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
            self._kv_lens(forward_batch),
            metadata.page_indices,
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
    ) -> torch.Tensor:
        """index_topk with the DSA indexer token split.

        Every rank stores the index keys of all tokens (each keeps the full
        index-key cache) and selects the rows of its own token slice
        ``[rank * split_rows, (rank + 1) * split_rows)``; ``_assemble_split_rows``
        puts the slices of the attention-TP group together. Under the attention
        token split, each rank attends its own slice and gets ``i32[split_rows,
        topk]`` back instead, unless the rows leave the layer
        (``_split_rows_whole``). The rank enters as a device tensor, so all
        ranks run one compiled program.
        """
        from sglang.srt.layers.dp_attention import _rank_tensor

        metadata = self.forward_metadata
        num_tokens = query.shape[0]
        rank = _rank_tensor("attn_tp", query.device)
        row_start = (rank * split_rows).to(torch.int32).reshape(1)
        local_rows = self._index_topk_split_op(
            query.contiguous(),
            key.contiguous(),
            head_weights.contiguous(),
            self.token_to_kv_pool.get_index_key_cache(layer_id),
            self._kv_lens(forward_batch),
            metadata.page_indices,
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
        if self._keep_window_rows(forward_batch, num_tokens):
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
        metadata = self.forward_metadata
        pool = self.token_to_kv_pool
        if self._index_shards > 1:
            return self._index_topk_kpool_split_cache(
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
            self._kv_lens(forward_batch),
            metadata.page_indices,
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

    def _index_topk_kpool_split_cache(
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
        """index_topk_kpool on a split key cache: every rank scores all rows
        against its own pools and keeps the global winners it holds, found from
        every rank's local top-k scores: all-gathered, or for prefill batches
        the token split would split, exchanged by row slice
        (_index_rows_by_slice). The latent cache is split the same way, so the
        rows go straight to this rank's attention."""
        metadata = self.forward_metadata
        pool = self.token_to_kv_pool
        kv_lens = self._kv_lens(forward_batch)
        raw_page_base, raw_ring_pages_cnt = self._raw_ring_args()
        picked, scores = self._index_local_op(
            query.contiguous(),
            key.contiguous(),
            gate.contiguous(),
            head_weights.contiguous(),
            ape.contiguous(),
            pool.get_kpool_raw_cache(layer_id),
            pool.get_index_key_cache(layer_id),
            kv_lens,
            metadata.page_indices,
            metadata.cu_q_lens,
            metadata.distribution,
            raw_page_base,
            self._mla_role_input(query.device),
            weight_scale,
            self._topk,
            kpool,
            metadata.decode_query_size,
            _kpool_query_bound(metadata, num_tokens=query.shape[0]),
            raw_ring_pages_cnt,
        )  # i32[T, topk // kpool] each: local pools, their score bits
        if self._index_row_split:
            split_rows = self._indexer_split_rows(forward_batch, query.shape[0])
            if split_rows:
                return self._index_rows_by_slice(
                    picked=picked,
                    scores=scores,
                    kv_lens=kv_lens,
                    kpool=kpool,
                    split_rows=split_rows,
                )
        all_scores = self._mla_group.all_gather(scores, dim=0)
        return self._index_merge_op(
            all_scores,
            picked,
            kv_lens,
            metadata.cu_q_lens,
            metadata.distribution,
            self._mla_role_input(picked.device),
            self._index_own_pools,
            self._topk,
            kpool,
            self._kpool_width,
        )

    def _index_rows_by_slice(
        self,
        *,
        picked: torch.Tensor,
        scores: torch.Tensor,
        kv_lens: torch.Tensor,
        kpool: int,
        split_rows: int,
    ) -> torch.Tensor:
        """The merge's rows from a row-slice exchange: rank r owns rows ``[r *
        split_rows, (r + 1) * split_rows)``. An all-to-all hands it every rank's
        local scores of them, it cuts each row at the exact global top-k
        (kpool_slice_cuts; ties to the lower rank, as the merge), a second
        all-to-all hands each rank its cuts of every row, and the rank keeps its
        local pools above them. The pool ids never move."""
        from sglang_tpu.oneshot_collectives import oneshot_all_to_all

        metadata = self.forward_metadata
        world = self._index_shards
        num_tokens, n_pick = scores.shape
        slices = scores
        if world * split_rows != num_tokens:
            slices = torch.nn.functional.pad(
                slices,
                (0, 0, 0, world * split_rows - num_tokens),
                value=_SCORE_BITS_NEG_INF,
            )
        slices = oneshot_all_to_all(
            slices.reshape(world, split_rows * n_pick), world_size=world
        )  # block i: rank i's local scores of this rank's rows
        cuts = self._index_cuts_op(slices, n_pick)  # block s: rank s's cuts
        cuts = oneshot_all_to_all(cuts, world_size=world)  # block r: rows of slice r
        return self._index_cut_rows_op(
            picked,
            scores,
            cuts,
            kv_lens,
            metadata.cu_q_lens,
            metadata.distribution,
            self._mla_role_input(picked.device),
            self._index_own_pools,
            self._topk,
            kpool,
            self._kpool_width,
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
        together by ``_assemble_split_rows`` and expanded to token rows. Under
        the attention token split, each rank expands only its own slice into
        ``i32[split_rows, width]``, unless the rows leave the layer
        (``_split_rows_whole``).
        """
        from sglang.srt.layers.dp_attention import _rank_tensor

        metadata = self.forward_metadata
        pool = self.token_to_kv_pool
        num_tokens = query.shape[0]
        kv_lens = self._kv_lens(forward_batch)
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
            metadata.page_indices,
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
        if self._keep_window_rows(forward_batch, num_tokens):
            # The attention token split attends this rank's window with these
            # rows; no other rank needs them.
            picked = local_picked
        else:
            picked = _assemble_split_rows(
                local_picked,
                rank,
                self._idx_split_size,
                self._idx_split_group.all_reduce,
            )
            if picked.shape[0] != num_tokens:
                # Padding rows of the last slices (all -1) are dropped.
                picked = picked[:num_tokens].contiguous()
            row_start = torch.zeros_like(row_start)
        return self._kpool_expand_op(
            picked,
            kv_lens,
            metadata.cu_q_lens,
            metadata.distribution,
            row_start,
            self._topk,
            kpool,
            self._kpool_width,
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
        args = self._mla_kernel_args(
            q=q,
            k=k,
            layer=layer,
            forward_batch=forward_batch,
            q_rope=q_rope,
            k_rope=k_rope,
        )
        if self.mla_shards > 1:
            owned = self._kv_shard_owned_rows(forward_batch, q.shape[0])
            bf16_sum = (
                self._kv_shard_bf16_merge
                and forward_batch.forward_mode.is_extend_without_speculative()
            )
            out = self._forward_mla_kv_shard(
                args, topk_indices, owned=owned, bf16_sum=bf16_sum
            )
            return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        split_rows = self._attention_split_rows(forward_batch, q.shape[0])
        if split_rows:
            if self._split_rows_whole(forward_batch):
                topk_indices = self._window_of_rows(topk_indices, split_rows)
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

    def _window_of_rows(self, topk_indices: torch.Tensor, rows: int) -> torch.Tensor:
        """This rank's window ``[rank * rows, (rank + 1) * rows)`` of every
        token's top-k rows; rows past the batch are -1."""
        from sglang.srt.layers.dp_attention import _rank_tensor

        world = self._attn_split_world
        pad = world * rows - topk_indices.shape[0]
        if pad:
            topk_indices = torch.nn.functional.pad(
                topk_indices, (0, 0, 0, pad), value=-1
            )
        rank = _rank_tensor("attn_tp", topk_indices.device)
        window = topk_indices.view(world, rows, -1).index_select(0, rank.view(1))
        return window.view(rows, -1)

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
        # Send block j = window j's tokens: [world, rows * heads * (512 + 64)];
        # a zero rope lane stays home.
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
        rank = _rank_tensor("attn_tp", q.device)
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

    def _mla_role_input(self, device) -> torch.Tensor:
        """This rank's share of the split caches as int32[1]: the lifted rank in
        a rank-parameterized (SPMD) trace, else a constant of this rank's
        program."""
        from sglang_tpu.rank_local import traced_rank

        rank = traced_rank(self.mla_role, group_size=self.mla_shards)
        if rank is None:
            return torch.full((1,), self.mla_role, dtype=torch.int32, device=device)
        return rank.to(torch.int32).reshape(1)

    def _forward_mla_kv_shard(
        self,
        args: tuple,
        topk_indices: torch.Tensor,
        owned: bool = False,
        bf16_sum: bool = False,
    ):
        """Attention over a latent cache sharded across the group: gather the
        group's queries, attend this rank's candidates, merge into own heads.
        ``owned``: through the owned-rows op (_kv_shard_owned_rows);
        ``bf16_sum``: see merge_kv_shards."""
        from sglang_tpu.attention_pallas_mla_kv_shard import merge_kv_shards

        (ql_nope, q_pe, new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens,
         page_indices, cu_q_lens, _cu_kv_lens, distribution, sm_scale, k_scale,
         _v_scale) = args  # fmt: skip
        group = self._mla_group
        role = self._mla_role_input(ql_nope.device)
        op = self._kv_shard_owned_op if owned else self._kv_shard_op
        if owned and self._zero_rope:
            # A zero rope lane stays home.
            tokens, heads, rope = q_pe.shape
            q_pe = q_pe.new_zeros(tokens, heads * group.world_size, rope)
        else:
            q_pe = group.all_gather(q_pe, dim=1).contiguous()
        out, lse = op(
            group.all_gather(ql_nope, dim=1).contiguous(),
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
            sm_scale,
            1.0 if k_scale is None else k_scale,
            self.mla_shards,
            role,
            max(self._kpool, 1),
        )
        return merge_kv_shards(out, lse, group, bf16_sum=bf16_sum, role=role)

    def _kv_cache_buffers(self, layer_id: int) -> tuple:
        # This backend's pool has two buffers per layer where the fused pool
        # has one. The op takes them in this order.
        pool = self.token_to_kv_pool
        return (pool.get_nope_cache(layer_id), pool.get_rope_cache(layer_id))
