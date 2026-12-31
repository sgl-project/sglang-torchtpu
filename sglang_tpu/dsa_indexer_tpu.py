# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer on TPU.

``Indexer.forward_tpu`` asks the attention backend to run the indexer, and the
backend calls ``indexer_forward`` in this module. It has two parts:

* In torch: the indexer's linear layers and the rotary embedding.
* In one custom op per layer: quantize the queries and keys, store the keys in
  the layer's index-key cache, and pick the top-k keys for each query. The JAX
  code for that op is in ``sglang_tpu.attention.pallas.dsa_index_topk``.

The attention backend owns the cache and the per-forward metadata and passes
them to the op. This module keeps no state except the registered op.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here — see the
# annotation-introspection note in attention_pallas_rpa_v3.py.

from typing import TYPE_CHECKING

import torch

from sglang_tpu.pallas_export import (
    argnums,
    tpu_info_for_cpu_export,
)
from sglang_tpu.rope import tpu_rope_tables

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang_tpu.attention_pallas_mla_sparse import TpuPallasSparseMlaAttnBackend

_PALLAS_DSA_INDEX_TOPK_OP = None
_PALLAS_DSA_KPOOL_TOPK_OP = None
_PALLAS_DSA_KPOOL_TOPK_SPLIT_OP = None
_PALLAS_DSA_KPOOL_EXPAND_OP = None


def build_dsa_index_topk_op():
    """Register the indexer step as a torch custom op, once per process."""
    global _PALLAS_DSA_INDEX_TOPK_OP
    if _PALLAS_DSA_INDEX_TOPK_OP is not None:
        return _PALLAS_DSA_INDEX_TOPK_OP

    import jax  # noqa: F401  (force loud failure if JAX is missing)
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk import dsa_indexer_step

    op_name = "sglang_tpu_pallas::dsa_index_topk"

    # custom_jax_kernel reads this function's signature: every tensor has to
    # be a positional parameter annotated ``jax.Array``. The JAX step has
    # keyword-only arguments, so it cannot be passed in directly. This wrapper
    # adapts one to the other.
    def _wrapped(
        query: jax.Array,
        key: jax.Array,
        head_weights: jax.Array,
        cache_k: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        weight_scale: float,
        topk: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
    ) -> tuple[jax.Array, jax.Array]:
        return dsa_indexer_step(
            query,
            key,
            head_weights,
            cache_k,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            weight_scale=weight_scale,
            topk=topk,
            decode_query_size=decode_query_size,
            segments=segments,
            key_store=key_store,
        )

    (cache_argnum,) = argnums(_wrapped, "cache_k")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped,
            "weight_scale",
            "topk",
            "decode_query_size",
            "segments",
            "key_store",
        ),
        # The step updates the cache in place: its second output is the same
        # buffer as the cache_k input.
        donate_argnums=(cache_argnum,),
        input_output_aliases={cache_argnum: 1},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name,
        mutates_args=("cache_k",),
        device_types=["tpu"],
    )
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        weight_scale: float,
        topk: int,
        decode_query_size: int = 1,
        segments: str = "all",
        key_store: str = "xla",
    ) -> torch.Tensor:
        # The first call with a new shape compiles the kernel. In this process
        # JAX has no TPU device of its own (torch_tpu owns the device), so
        # Pallas cannot find out which TPU it is compiling for. This context
        # gives it the answer.
        with tpu_info_for_cpu_export():
            topk_indices, _updated_cache = jax_kernel(
                query,
                key,
                head_weights,
                cache_k,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                weight_scale,
                topk,
                decode_query_size,
                segments,
                key_store,
            )
        return topk_indices

    # Shape-only version for torch.compile tracing: one row of topk per token.
    def _fake_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        weight_scale: float,
        topk: int,
        decode_query_size: int = 1,
        segments: str = "all",
        key_store: str = "xla",
    ):
        return torch.empty(
            (query.shape[0], topk), dtype=torch.int32, device=query.device
        )

    custom_op.register_fake(_fake_impl)

    _PALLAS_DSA_INDEX_TOPK_OP = custom_op
    return custom_op


_PALLAS_DSA_INDEX_TOPK_TAIL_OP = None


def build_dsa_index_topk_tail_op():
    """build_dsa_index_topk_op's step that also runs the layer's q_b and head-major
    padded query (query_prep.q_b_query_heads) under its last top-k
    (SGLANG_TPU_DSA_INDEX_TAIL_QUERY): ``(rows, query [T, heads, padded] holding
    [heads, T, padded] bytes, roped k_pe [T, rope])``, once per process."""
    global _PALLAS_DSA_INDEX_TOPK_TAIL_OP
    if _PALLAS_DSA_INDEX_TOPK_TAIL_OP is not None:
        return _PALLAS_DSA_INDEX_TOPK_TAIL_OP

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk import dsa_indexer_step
    from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
        padded_head_dim,
        q_b_query_heads,
    )

    op_name = "sglang_tpu_pallas::dsa_index_topk_tail"

    def _wrapped(
        query: jax.Array,
        key: jax.Array,
        head_weights: jax.Array,
        cache_k: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        q_lora: jax.Array,
        w_qb: jax.Array,
        w_qb_scale: jax.Array,
        w_kc: jax.Array,
        cos_sin: jax.Array,
        rot: jax.Array,
        k_pe: jax.Array,
        weight_scale: float,
        topk: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        rows, cache, (out, roped) = dsa_indexer_step(
            query, key, head_weights, cache_k, kv_lens, page_indices, cu_q_lens,
            distribution, weight_scale=weight_scale, topk=topk,
            decode_query_size=decode_query_size, segments=segments,
            key_store=key_store, tail_work=q_b_query_heads,
            tail_args=(q_lora, w_qb, w_qb_scale, w_kc, cos_sin, rot, k_pe),
        )  # fmt: skip
        # Heads and tokens are whole bf16 tiles: the reshape is a bitcast.
        out = out.reshape(q_lora.shape[0], w_kc.shape[0], out.shape[-1])
        return rows, cache, out, roped

    (cache_argnum,) = argnums(_wrapped, "cache_k")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped,
            "weight_scale",
            "topk",
            "decode_query_size",
            "segments",
            "key_store",
        ),
        donate_argnums=(cache_argnum,),
        input_output_aliases={cache_argnum: 1},
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=("cache_k",), device_types=["tpu"])
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        q_lora: torch.Tensor,
        w_qb: torch.Tensor,
        w_qb_scale: torch.Tensor,
        w_kc: torch.Tensor,
        cos_sin: torch.Tensor,
        rot: torch.Tensor,
        k_pe: torch.Tensor,
        weight_scale: float,
        topk: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            rows, _cache, out, roped = jax_kernel(
                query, key, head_weights, cache_k, kv_lens, page_indices, cu_q_lens,
                distribution, q_lora, w_qb, w_qb_scale, w_kc, cos_sin, rot, k_pe,
                weight_scale, topk, decode_query_size, segments, key_store,
            )  # fmt: skip
        return rows, out, roped

    def _fake_impl(query, key, head_weights, cache_k, kv_lens, page_indices,
                   cu_q_lens, distribution, q_lora, w_qb, w_qb_scale, w_kc,
                   cos_sin, rot, k_pe, weight_scale, topk, decode_query_size,
                   segments, key_store):  # fmt: skip
        tokens, heads = q_lora.shape[0], w_kc.shape[0]
        width = padded_head_dim(w_kc.shape[2], rot.shape[0])
        return (
            torch.empty((tokens, topk), dtype=torch.int32, device=query.device),
            q_lora.new_empty((tokens, heads, width)),
            torch.empty_like(k_pe),
        )

    custom_op.register_fake(_fake_impl)
    _PALLAS_DSA_INDEX_TOPK_TAIL_OP = custom_op
    return custom_op


_PALLAS_DSA_INDEX_QUERY_PREP_OP = None


def build_dsa_index_query_prep_op():
    """Register dsa_index_query.rope_quantize_query as a torch custom op, once per
    process: ``(fp8 query [T, heads, dim], f32 scale [T, heads], roped key [T, dim])``."""
    global _PALLAS_DSA_INDEX_QUERY_PREP_OP
    if _PALLAS_DSA_INDEX_QUERY_PREP_OP is not None:
        return _PALLAS_DSA_INDEX_QUERY_PREP_OP

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_query import rope_quantize_query

    op_name = "sglang_tpu_pallas::dsa_index_query_prep"

    def _wrapped(
        query: jax.Array, key: jax.Array, cos_sin: jax.Array, rot: jax.Array, heads: int
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return rope_quantize_query(query, key, cos_sin, rot, heads=heads)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "heads"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin: torch.Tensor,
        rot: torch.Tensor,
        heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            return jax_kernel(query, key, cos_sin, rot, heads)

    def _fake_impl(query, key, cos_sin, rot, heads):
        num_tokens, dim = key.shape
        return (
            query.new_empty((num_tokens, heads, dim), dtype=torch.float8_e4m3fn),
            query.new_empty((num_tokens, heads), dtype=torch.float32),
            torch.empty_like(key),
        )

    custom_op.register_fake(_fake_impl)
    _PALLAS_DSA_INDEX_QUERY_PREP_OP = custom_op
    return custom_op


_PALLAS_DSA_INDEX_TOPK_SPLIT_OP = None


def build_dsa_index_topk_split_op():
    """Register the token-split indexer step as a torch custom op, once.

    DSA indexer token split: same as ``dsa_index_topk`` (it stores
    the keys of every token), but it scores and selects only the query rows
    ``[row_start, row_start + row_count)`` and returns ``i32[row_count,
    topk]``. ``row_start`` is a device tensor (this rank's TP rank times
    ``row_count``), so every rank runs one identical compiled program. A
    separate op, so the default path's op and its compiled programs do not
    change.
    """
    global _PALLAS_DSA_INDEX_TOPK_SPLIT_OP
    if _PALLAS_DSA_INDEX_TOPK_SPLIT_OP is not None:
        return _PALLAS_DSA_INDEX_TOPK_SPLIT_OP

    import jax  # noqa: F401  (force loud failure if JAX is missing)
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk import dsa_indexer_step

    op_name = "sglang_tpu_pallas::dsa_index_topk_split"

    # Positional jax.Array tensors, as in build_dsa_index_topk_op.
    def _wrapped(
        query: jax.Array,
        key: jax.Array,
        head_weights: jax.Array,
        cache_k: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        row_start: jax.Array,
        weight_scale: float,
        topk: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
        row_count: int,
    ) -> tuple[jax.Array, jax.Array]:
        return dsa_indexer_step(
            query,
            key,
            head_weights,
            cache_k,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            row_start,
            weight_scale=weight_scale,
            topk=topk,
            decode_query_size=decode_query_size,
            segments=segments,
            key_store=key_store,
            row_count=row_count,
        )

    (cache_argnum,) = argnums(_wrapped, "cache_k")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped,
            "weight_scale",
            "topk",
            "decode_query_size",
            "segments",
            "key_store",
            "row_count",
        ),
        donate_argnums=(cache_argnum,),
        input_output_aliases={cache_argnum: 1},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name,
        mutates_args=("cache_k",),
        device_types=["tpu"],
    )
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        row_start: torch.Tensor,
        weight_scale: float,
        topk: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
        row_count: int,
    ) -> torch.Tensor:
        # See build_dsa_index_topk_op: JAX needs the TPU info to compile here.
        with tpu_info_for_cpu_export():
            topk_indices, _updated_cache = jax_kernel(
                query,
                key,
                head_weights,
                cache_k,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                row_start,
                weight_scale,
                topk,
                decode_query_size,
                segments,
                key_store,
                row_count,
            )
        return topk_indices

    def _fake_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        row_start: torch.Tensor,
        weight_scale: float,
        topk: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
        row_count: int,
    ):
        return torch.empty((row_count, topk), dtype=torch.int32, device=query.device)

    custom_op.register_fake(_fake_impl)

    _PALLAS_DSA_INDEX_TOPK_SPLIT_OP = custom_op
    return custom_op


def rope_query_key(
    indexer: "Indexer",
    *,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the first ``rope_head_dim`` dims of ``query`` [T, heads, D] and
    ``key`` [T, D] at ``positions``: [T], or [3, T] MRoPE positions."""
    rope_dim = indexer.rope_head_dim
    # The key is one head: rope classes broadcast cos/sin over a head axis.
    q_rope, k_rope = indexer.rotary_emb(
        positions, query[..., :rope_dim], key[..., :rope_dim].unsqueeze(1)
    )
    k_rope = k_rope.reshape(key.shape[0], rope_dim)
    # TODO(sglang-torchtpu#1072): write the rotated part back in place
    # instead of building new tensors with torch.cat.
    query = torch.cat([q_rope.to(query.dtype), query[..., rope_dim:]], dim=-1)
    key = torch.cat([k_rope.to(key.dtype), key[..., rope_dim:]], dim=-1)
    return query, key


def indexer_forward(
    indexer: "Indexer",
    *,
    backend: "TpuPallasSparseMlaAttnBackend",
    x: torch.Tensor,
    q_lora: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: "ForwardBatch",
    layer_id: int,
) -> torch.Tensor:
    """Return the top-k key positions for each query token.

    The result is ``i32[num_tokens, index_topk]``; see
    ``TpuPallasSparseMlaAttnBackend.index_topk`` for the row format.

    The keys are stored without the Hadamard rotation. The fused CUDA writer,
    which is what this checkpoint family uses on GPU, skips it as well.
    """
    query, _ = indexer.wq_b(q_lora)
    query = query.view(-1, indexer.n_heads, indexer.head_dim)
    head_weights = None
    if x.shape[0] == query.shape[0]:
        key = _project_index_key(indexer, x)
    else:
        # GLM LoopLM sequence-parallel prefill: x is this rank's token shard.
        key, head_weights = _shard_key_and_head_weights(
            indexer, x, num_tokens=query.shape[0]
        )

    q_scale = None
    # A NoPE indexer (Kimi-K3.1) has no rotary embedding at all.
    if _fused_query_prep(
        indexer, backend=backend, forward_batch=forward_batch, query=query
    ):
        cos_sin, rot = tpu_rope_tables(indexer.rotary_emb, positions)
        query, q_scale, key = build_dsa_index_query_prep_op()(
            query.reshape(query.shape[0], -1).contiguous(),
            key.contiguous(),
            cos_sin.contiguous(),
            rot.to(query.dtype).contiguous(),
            indexer.n_heads,
        )
    elif not indexer.skip_rope:
        query, key = rope_query_key(indexer, positions=positions, query=query, key=key)

    if head_weights is None:
        head_weights, _ = indexer.weights_proj(x)
    weight_scale = indexer.softmax_scale * indexer.n_heads**-0.5
    if indexer.bf16_head_gate:
        # The gate is rounded to bf16 after the n_heads**-0.5 factor.
        head_weights = (head_weights * indexer.n_heads**-0.5).to(torch.bfloat16)
        weight_scale = indexer.softmax_scale
    if q_scale is not None:
        # The top-k op's own product, (head_weights * q_scale) * weight_scale.
        head_weights = head_weights.float() * q_scale
    return backend.index_topk(
        forward_batch=forward_batch,
        layer_id=layer_id,
        query=query,
        key=key,
        head_weights=head_weights,
        weight_scale=weight_scale,
        key_store=key_store_mode(indexer, query.shape[0]),
    )


def _project_index_key(indexer: "Indexer", x: torch.Tensor) -> torch.Tensor:
    """The indexer's key before rope, ``[num_tokens, index_head_dim]``."""
    key, _ = indexer.wk(x)
    return indexer.k_norm(key)


def index_key(
    indexer: "Indexer", *, x: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """The key ``indexer_forward`` stores for each token, without its query side.

    For a writer that fills the index-key cache without scoring: same
    projection, same rotary module and the same rotated columns, so the key
    matches the one ``indexer_forward`` hands ``index_topk``.
    """
    key = _project_index_key(indexer, x)
    if indexer.skip_rope:
        return key
    rope_dim = indexer.rope_head_dim
    k_rope = key[..., :rope_dim]
    # The rotary module ropes a query and a key in one call. A copy stands in
    # for the query: aliasing the key would rotate it twice if rope is in place.
    _, k_rope = indexer.rotary_emb(positions, k_rope.clone(), k_rope)
    return torch.cat([k_rope.to(key.dtype), key[..., rope_dim:]], dim=-1)


def _fused_query_prep(
    indexer: "Indexer",
    *,
    backend: "TpuPallasSparseMlaAttnBackend",
    forward_batch: "ForwardBatch",
    query: torch.Tensor,
) -> bool:
    """Whether fused query prep applies for this layer and batch: a roped indexer
    with TPU rope tables, a token count the kernel blocks, and the unsplit top-k op."""
    index_takes_quantized_query = getattr(backend, "index_takes_quantized_query", None)
    if index_takes_quantized_query is None:
        return False

    from sglang.srt.layers.rotary_embedding.rope_variant import (
        DeepseekScalingRotaryEmbedding,
    )

    rotary_emb = indexer.rotary_emb
    num_tokens, heads, dim = query.shape
    if not (
        isinstance(rotary_emb, DeepseekScalingRotaryEmbedding)
        and rotary_emb.rotary_dim == rotary_emb.head_size == indexer.rope_head_dim
        and query.dtype == torch.bfloat16
        and heads <= dim
        and index_takes_quantized_query(forward_batch, num_tokens)
    ):
        return False

    from sglang_tpu.attention.pallas.dsa_index_query import query_prep_block

    return query_prep_block(num_tokens) > 0


def _shard_key_and_head_weights(
    indexer: "Indexer", x: torch.Tensor, *, num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Index keys (normed, before RoPE) and head weights of every token from this
    rank's token shard ``x``: both are per-token projections, gathered together."""
    from sglang_tpu.glm_loop_prefill_sp import gather_shard_rows

    key, _ = indexer.wk(x)
    key = indexer.k_norm(key)
    head_weights, _ = indexer.weights_proj(x)
    return gather_shard_rows(key, num_tokens=num_tokens, others=(head_weights,))


# Batches up to this many tokens store their index keys with the Pallas
# writer, which walks the tokens one by one (about 1 us each); larger batches
# (prefill) keep the XLA whole-row scatter.
_PALLAS_KEY_STORE_MAX_TOKENS = 16


def key_store_mode(indexer: "Indexer", num_tokens: int) -> str:
    """The ``key_store`` of ``dsa_indexer_step`` for this layer and batch."""
    from sglang_tpu.envs import envs as tpu_envs

    if (
        num_tokens > _PALLAS_KEY_STORE_MAX_TOKENS
        or indexer.head_dim % 128
        or not tpu_envs.SGLANG_TPU_DSA_PALLAS_KEY_STORE.get()
    ):
        return "xla"
    return "pallas"


def pooled_index_key_and_gate(
    indexer: "IndexerKPool", x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The pooled indexer's raw record inputs: the key (no rope) and the
    compression gate, each ``[num_tokens, index_head_dim]``.

    ``kpool_indexer_forward`` stores them; any other writer of the pooled
    caches must store the same.
    """
    gate = torch.nn.functional.linear(x, indexer.index_kpool_compress_gate)
    return _project_index_key(indexer, x), gate


def build_dsa_kpool_topk_op():
    """Register the pooled (kpool) indexer step as a torch custom op, once per process."""
    global _PALLAS_DSA_KPOOL_TOPK_OP
    if _PALLAS_DSA_KPOOL_TOPK_OP is not None:
        return _PALLAS_DSA_KPOOL_TOPK_OP

    import jax  # noqa: F401  (force loud failure if JAX is missing)
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_kpool_topk import kpool_indexer_step

    op_name = "sglang_tpu_pallas::dsa_kpool_topk"

    # Same adapter as build_dsa_index_topk_op: positional jax.Array tensors.
    def _wrapped(
        query: jax.Array,
        key: jax.Array,
        gate: jax.Array,
        head_weights: jax.Array,
        ape: jax.Array,
        raw_cache: jax.Array,
        pooled_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        raw_page_base: jax.Array,
        weight_scale: float,
        topk: int,
        kpool: int,
        out_width: int,
        decode_query_size: int,
        max_query_length: int,
        raw_ring_pages_cnt: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return kpool_indexer_step(
            query,
            key,
            gate,
            head_weights,
            ape,
            raw_cache,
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
            max_query_length=max_query_length or None,
            raw_page_base=raw_page_base,
            raw_ring_pages_cnt=raw_ring_pages_cnt,
        )

    raw_argnum, pooled_argnum = argnums(_wrapped, "raw_cache", "pooled_cache")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped,
            "weight_scale",
            "topk",
            "kpool",
            "out_width",
            "decode_query_size",
            "max_query_length",
            "raw_ring_pages_cnt",
        ),
        # Both caches are updated in place: outputs 1 and 2 alias them.
        donate_argnums=(raw_argnum, pooled_argnum),
        input_output_aliases={raw_argnum: 1, pooled_argnum: 2},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name,
        mutates_args=("raw_cache", "pooled_cache"),
        device_types=["tpu"],
    )
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        gate: torch.Tensor,
        head_weights: torch.Tensor,
        ape: torch.Tensor,
        raw_cache: torch.Tensor,
        pooled_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        raw_page_base: torch.Tensor,
        weight_scale: float,
        topk: int,
        kpool: int,
        out_width: int,
        decode_query_size: int = 1,
        max_query_length: int = 0,
        raw_ring_pages_cnt: int = 0,
    ) -> torch.Tensor:
        # See build_dsa_index_topk_op: JAX needs the TPU info to compile here.
        with tpu_info_for_cpu_export():
            topk_indices, _raw, _pooled = jax_kernel(
                query,
                key,
                gate,
                head_weights,
                ape,
                raw_cache,
                pooled_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                raw_page_base,
                weight_scale,
                topk,
                kpool,
                out_width,
                decode_query_size,
                max_query_length,
                raw_ring_pages_cnt,
            )
        return topk_indices

    def _fake_impl(query: torch.Tensor, *args, **kwargs):
        topk, kpool, out_width = args[12:15]
        width = max(out_width, topk + kpool - 1)
        return torch.empty(
            (query.shape[0], width), dtype=torch.int32, device=query.device
        )

    custom_op.register_fake(_fake_impl)

    _PALLAS_DSA_KPOOL_TOPK_OP = custom_op
    return custom_op


def build_dsa_kpool_topk_split_op():
    """Register the token-split pooled indexer step as a torch custom op, once.

    DSA indexer token split for the pooled indexer: same as
    ``dsa_kpool_topk`` (it stores every token's raw key and closes every pool),
    but it scores only the query rows ``[row_start, row_start + row_count)``
    and returns their picked pools, ``i32[row_count, topk // kpool]``. The
    backend puts the ranks' slices together, then ``dsa_kpool_expand`` turns
    the pools into token rows. A separate op, so the default path's op and its
    compiled programs do not change.
    """
    global _PALLAS_DSA_KPOOL_TOPK_SPLIT_OP
    if _PALLAS_DSA_KPOOL_TOPK_SPLIT_OP is not None:
        return _PALLAS_DSA_KPOOL_TOPK_SPLIT_OP

    import jax  # noqa: F401  (force loud failure if JAX is missing)
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_kpool_topk import kpool_indexer_step

    op_name = "sglang_tpu_pallas::dsa_kpool_topk_split"

    # Positional jax.Array tensors, as in build_dsa_index_topk_op.
    def _wrapped(
        query: jax.Array,
        key: jax.Array,
        gate: jax.Array,
        head_weights: jax.Array,
        ape: jax.Array,
        raw_cache: jax.Array,
        pooled_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        row_start: jax.Array,
        raw_page_base: jax.Array,
        weight_scale: float,
        topk: int,
        kpool: int,
        max_query_length: int,
        row_count: int,
        raw_ring_pages_cnt: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return kpool_indexer_step(
            query,
            key,
            gate,
            head_weights,
            ape,
            raw_cache,
            pooled_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            weight_scale=weight_scale,
            topk=topk,
            kpool=kpool,
            max_query_length=max_query_length or None,
            row_start=row_start,
            row_count=row_count,
            raw_page_base=raw_page_base,
            raw_ring_pages_cnt=raw_ring_pages_cnt,
        )

    raw_argnum, pooled_argnum = argnums(_wrapped, "raw_cache", "pooled_cache")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped,
            "weight_scale",
            "topk",
            "kpool",
            "max_query_length",
            "row_count",
            "raw_ring_pages_cnt",
        ),
        donate_argnums=(raw_argnum, pooled_argnum),
        input_output_aliases={raw_argnum: 1, pooled_argnum: 2},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name,
        mutates_args=("raw_cache", "pooled_cache"),
        device_types=["tpu"],
    )
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        gate: torch.Tensor,
        head_weights: torch.Tensor,
        ape: torch.Tensor,
        raw_cache: torch.Tensor,
        pooled_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        row_start: torch.Tensor,
        raw_page_base: torch.Tensor,
        weight_scale: float,
        topk: int,
        kpool: int,
        max_query_length: int,
        row_count: int,
        raw_ring_pages_cnt: int = 0,
    ) -> torch.Tensor:
        # See build_dsa_index_topk_op: JAX needs the TPU info to compile here.
        with tpu_info_for_cpu_export():
            picked, _raw, _pooled = jax_kernel(
                query,
                key,
                gate,
                head_weights,
                ape,
                raw_cache,
                pooled_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                row_start,
                raw_page_base,
                weight_scale,
                topk,
                kpool,
                max_query_length,
                row_count,
                raw_ring_pages_cnt,
            )
        return picked

    def _fake_impl(query: torch.Tensor, *args, **kwargs):
        topk, kpool, _max_query_length, row_count = args[13:17]
        return torch.empty(
            (row_count, topk // kpool), dtype=torch.int32, device=query.device
        )

    custom_op.register_fake(_fake_impl)

    _PALLAS_DSA_KPOOL_TOPK_SPLIT_OP = custom_op
    return custom_op


def build_dsa_kpool_expand_op():
    """Register ``kpool_expand_rows`` (picked pools -> token rows) as a torch
    custom op, once: the last step of the pooled indexer's token split."""
    global _PALLAS_DSA_KPOOL_EXPAND_OP
    if _PALLAS_DSA_KPOOL_EXPAND_OP is not None:
        return _PALLAS_DSA_KPOOL_EXPAND_OP

    import jax  # noqa: F401  (force loud failure if JAX is missing)
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_kpool_topk import kpool_expand_rows

    op_name = "sglang_tpu_pallas::dsa_kpool_expand"

    def _wrapped(
        picked: jax.Array,
        kv_lens: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        topk: int,
        kpool: int,
        out_width: int,
    ) -> jax.Array:
        return kpool_expand_rows(
            picked,
            kv_lens,
            cu_q_lens,
            distribution,
            topk=topk,
            kpool=kpool,
            out_width=out_width,
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "topk", "kpool", "out_width"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        picked: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        topk: int,
        kpool: int,
        out_width: int,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(
                picked, kv_lens, cu_q_lens, distribution, topk, kpool, out_width
            )

    def _fake_impl(
        picked: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        topk: int,
        kpool: int,
        out_width: int,
    ):
        width = max(out_width, topk + kpool - 1)
        return torch.empty(
            (picked.shape[0], width), dtype=torch.int32, device=picked.device
        )

    custom_op.register_fake(_fake_impl)

    _PALLAS_DSA_KPOOL_EXPAND_OP = custom_op
    return custom_op


def kpool_indexer_forward(
    indexer: "IndexerKPool",
    *,
    backend: "TpuPallasSparseMlaAttnBackend",
    x: torch.Tensor,
    q_lora: torch.Tensor,
    forward_batch: "ForwardBatch",
    layer_id: int,
) -> torch.Tensor:
    """Top-k token positions for each query of a pooled (kpool) indexer.

    GLM-5.3-Flash's indexer has no rope. The op Hadamard-rotates the query and
    each pooled key, as upstream's kpool path does.
    """
    query, _ = indexer.wq_b(q_lora)
    query = query.view(-1, indexer.n_heads, indexer.head_dim)
    key, gate = pooled_index_key_and_gate(indexer, x)
    head_weights, _ = indexer.weights_proj(x.float())
    return backend.index_topk_kpool(
        forward_batch=forward_batch,
        layer_id=layer_id,
        query=query,
        key=key,
        gate=gate,
        head_weights=head_weights,
        ape=indexer.index_kpool_compress_ape,
        weight_scale=indexer.softmax_scale * indexer.n_heads**-0.5,
        kpool=indexer.index_kpool,
    )


_PALLAS_DSA_INDEX_TOPK_STRIDED_OP = None


def build_dsa_index_topk_strided_op():
    global _PALLAS_DSA_INDEX_TOPK_STRIDED_OP
    if _PALLAS_DSA_INDEX_TOPK_STRIDED_OP is not None:
        return _PALLAS_DSA_INDEX_TOPK_STRIDED_OP

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk import dsa_indexer_step_strided
    from sglang_tpu.pallas_jax_op import tpu_info_for_cpu_export

    op_name = "sglang_tpu_pallas::dsa_index_topk_strided"

    def _jax_fn(
        query: jax.Array,
        key: jax.Array,
        head_weights: jax.Array,
        cache_k: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        role: jax.Array,
        weight_scale: float,
        shards: int,
        shard_k: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
        return_scores: bool,
    ):
        return dsa_indexer_step_strided(
            query,
            key,
            head_weights,
            cache_k,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            role,
            weight_scale=weight_scale,
            shards=shards,
            shard_k=shard_k,
            decode_query_size=decode_query_size,
            segments=segments,
            key_store=key_store,
            return_scores=return_scores,
        )

    cache_argnum = 3
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _jax_fn,
        static_argnums=(9, 10, 11, 12, 13, 14, 15),
        input_output_aliases={cache_argnum: 1},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name,
        mutates_args=("cache_k",),
        device_types=["tpu"],
    )
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        role: torch.Tensor,
        weight_scale: float,
        shards: int,
        shard_k: int,
        decode_query_size: int = 1,
        segments: str = "decode",
        key_store: str = "pallas",
        return_scores: bool = False,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            out, _updated = jax_kernel(
                query,
                key,
                head_weights,
                cache_k,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                role,
                weight_scale,
                shards,
                shard_k,
                decode_query_size,
                segments,
                key_store,
                return_scores,
            )
        return out

    def _fake_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        role: torch.Tensor,
        weight_scale: float,
        shards: int,
        shard_k: int,
        decode_query_size: int = 1,
        segments: str = "decode",
        key_store: str = "pallas",
        return_scores: bool = False,
    ):
        num_tokens = query.shape[0]
        if return_scores:
            rows_pad = ((num_tokens + 7) // 8) * 8
            return torch.empty(
                (2 * rows_pad, shard_k), dtype=torch.int32, device=query.device
            )
        return torch.empty(
            (num_tokens, shard_k), dtype=torch.int32, device=query.device
        )

    custom_op.register_fake(_fake_impl)
    _PALLAS_DSA_INDEX_TOPK_STRIDED_OP = custom_op
    return custom_op


_PALLAS_DSA_STRIDED_MERGE_OPS = {}


def build_dsa_strided_merge_op(use_sc: bool = False):
    """Exact 4096->2048 merge using lax.top_k + SparseCore VMEM plsc.load_gather (bit-exact, 0 scalar gather_fusion)."""
    if use_sc in _PALLAS_DSA_STRIDED_MERGE_OPS:
        return _PALLAS_DSA_STRIDED_MERGE_OPS[use_sc]

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.pallas_jax_op import tpu_info_for_cpu_export

    op_name = f"sglang_tpu_pallas::dsa_strided_merge_{'sc' if use_sc else 'tc'}"

    def _sc_gather_2d(all_idx: jax.Array, pos: jax.Array, vals: jax.Array) -> jax.Array:
        B, N = all_idx.shape
        K = pos.shape[1]
        tpu_info = pltpu.get_tpu_info()
        sc_info = tpu_info.sparse_core
        lanes = sc_info.num_lanes
        num_sc = sc_info.num_cores
        num_sub = sc_info.num_subcores
        mesh = plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=num_sc,
            num_subcores=num_sub,
        )

        def _k(
            idx_hbm,
            pos_hbm,
            vals_hbm,
            out_hbm,
            idx_v,
            pos_v,
            vals_v,
            out_v,
            s1,
            s2,
            s3,
            s4,
        ):
            cid = jax.lax.axis_index("core")
            sid = jax.lax.axis_index("subcore")
            wid = cid * num_sub + sid

            @pl.when(wid < B)
            def _():
                c1 = pltpu.make_async_copy(idx_hbm.at[wid], idx_v, s1)
                c2 = pltpu.make_async_copy(pos_hbm.at[wid], pos_v, s2)
                c3 = pltpu.make_async_copy(vals_hbm.at[wid], vals_v, s3)
                c1.start()
                c2.start()
                c3.start()
                c1.wait()
                c2.wait()
                c3.wait()
                for c in range(0, K, lanes):
                    p = pos_v[pl.ds(c, lanes)]
                    v = vals_v[pl.ds(c, lanes)]
                    g = plsc.load_gather(idx_v, (p,))
                    out_v[pl.ds(c, lanes)] = jnp.where(v > -1e29, g, jnp.int32(-1))
                c4 = pltpu.make_async_copy(out_v, out_hbm.at[wid], s4)
                c4.start()
                c4.wait()

        return pl.kernel(
            _k,
            out_type=jax.ShapeDtypeStruct((B, K), jnp.int32),
            mesh=mesh,
            scratch_types=(
                pltpu.VMEM((N,), jnp.int32),
                pltpu.VMEM((K,), jnp.int32),
                pltpu.VMEM((K,), jnp.float32),
                pltpu.VMEM((K,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ),
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
            name=f"sc_gather_2d_b{B}_n{N}_k{K}",
        )(all_idx, pos, vals)

    def _jax_fn(all_idx: jax.Array, all_scores: jax.Array, topk: int):
        vals, pos = jax.lax.top_k(all_scores, topk)
        return _sc_gather_2d(all_idx, pos, vals)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _jax_fn,
        static_argnums=(2,),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        all_idx: torch.Tensor, all_scores: torch.Tensor, topk: int
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(all_idx, all_scores, topk)

    def _fake_impl(all_idx: torch.Tensor, all_scores: torch.Tensor, topk: int):
        return torch.empty(
            (all_idx.shape[0], topk), dtype=torch.int32, device=all_idx.device
        )

    custom_op.register_fake(_fake_impl)
    _PALLAS_DSA_STRIDED_MERGE_OPS[use_sc] = custom_op
    return custom_op
