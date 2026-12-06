# SPDX-License-Identifier: Apache-2.0
"""FlyWheel sparse MLA attention (``--attention-backend flywheel`` on a DSA model).

``pallas_tpu_mla_sparse`` with flywheel-tpu's DSA attention in place of the
in-tree sparse MLA kernels. The indexer is unchanged: sglang's index-key
caches, its top-k ops (plain and pooled) and their token split all stay, and
their rows (each token's chosen key positions within its own request, ``-1``
past the last) are what ``dsa_attention_from_indices`` reads. In one step:

* ``dsa_cache_write`` writes the step's fp8 latents into the split cache;
* ``dsa_attention_from_indices`` attends each token to its chosen latents,
  routing each request to sparse or masked-dense attention by its lengths.

The latent caches are flywheel's (``dsa_cache_shapes``), so the pool is
:class:`sglang_tpu.kv_pool.TpuFlywheelSplitMLATokenToKVPool`.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_pallas_rpa_base for why torch_tpu's jax_op needs real annotations).

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang_tpu.attention_pallas_mla_sparse import TpuPallasSparseMlaAttnBackend
from sglang_tpu.pallas_export import tpu_info_for_cpu_export

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

# Query heads per rank flywheel_tpu's sparse MLA takes (a multiple of 8 up
# to 128); with 8 (GLM-5.3-Flash at TP8) every request attends sparse, since
# masked-dense takes 16 or more. Restated so validating imports no flywheel_tpu.
FLYWHEEL_DSA_HEADS = (8, 16, 32, 64, 128)
# flywheel's masked-dense mode takes 16 heads or more (masked_dense.py
# SUPPORTED_HEADS); the sparse mode gathers each token's own top-k rows, which
# for a long prefill costs far more than attending the whole cache. A batch
# of at least _PAD_MIN_TOKENS tokens with fewer heads is padded with zero
# heads up to _MASKED_DENSE_MIN_HEADS so flywheel can route it masked-dense.
_MASKED_DENSE_MIN_HEADS = 16
_PAD_MIN_TOKENS = 512

_OP_NAME = "sglang_tpu_flywheel::flywheel_dsa_attention"
_flywheel_dsa_op = None


def flywheel_dsa_attention(
    ql_nope,  # [T, H, LATENT_DIM] bf16
    q_pe,  # [T, H, ROPE_DIM] bf16
    new_kv_c,  # [T, LATENT_DIM] fp8
    new_k_pe,  # [T, ROPE_DIM] fp8
    nope_cache,  # dsa_cache_shapes(...)[0], int32
    rope_cache,  # dsa_cache_shapes(...)[1], int32
    kv_lens,  # i32[max_num_seqs], this step's tokens included
    page_indices,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens,  # i32[max_num_seqs + 1]
    distribution,  # i32[3]; distribution[2] is the live request count
    topk_indices,  # i32[T, top_k], positions within the request, -1 unused
    *,
    sm_scale: float,
    kv_scale: float,
):
    """One layer's sparse MLA on the split latent cache, in JAX.

    Returns ``(o_latent [T, H, LATENT_DIM], nope_cache, rope_cache)``. Rows
    past the live count are padding: they get kv_len 0 and no query tokens,
    so they write and attend nothing.
    """
    import jax.numpy as jnp
    from flywheel_tpu.sparse_attention.dsa.attention import (
        dsa_attention_from_indices,
    )
    from flywheel_tpu.sparse_attention.dsa.cache_write import dsa_cache_write

    num_seqs = kv_lens.shape[0]
    block_table = page_indices.reshape(num_seqs, -1)
    live = distribution[2]
    kv_lens = jnp.where(jnp.arange(num_seqs) < live, kv_lens, 0)
    cu_q_lens = jnp.where(jnp.arange(num_seqs + 1) <= live, cu_q_lens, cu_q_lens[live])
    nope_cache, rope_cache = dsa_cache_write(
        new_kv_c, new_k_pe, nope_cache, rope_cache, cu_q_lens, kv_lens, block_table
    )
    page_size = nope_cache.shape[1]
    num_tokens, heads, _ = ql_nope.shape
    pad = 0
    if heads < _MASKED_DENSE_MIN_HEADS and num_tokens >= _PAD_MIN_TOKENS:
        pad = _MASKED_DENSE_MIN_HEADS - heads
        ql_nope = jnp.pad(ql_nope, ((0, 0), (0, pad), (0, 0)))
        q_pe = jnp.pad(q_pe, ((0, 0), (0, pad), (0, 0)))
    out = dsa_attention_from_indices(
        ql_nope,
        q_pe,
        nope_cache,
        rope_cache,
        topk_indices,
        cu_q_lens,
        kv_lens,
        block_table,
        max_seqlen_k=block_table.shape[1] * page_size,
        sm_scale=sm_scale,
        kv_scale=jnp.float32(kv_scale),
        max_seqlen_q=num_tokens,
    )
    return out[:, :heads], nope_cache, rope_cache


def _get_flywheel_dsa_op():
    """Register flywheel_dsa_attention as a torch custom op, once per process."""
    global _flywheel_dsa_op
    if _flywheel_dsa_op is not None:
        return _flywheel_dsa_op

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    def _wrapped(
        ql_nope: jax.Array,
        q_pe: jax.Array,
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        nope_cache: jax.Array,
        rope_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        topk_indices: jax.Array,
        sm_scale: float = 1.0,
        kv_scale: float = 1.0,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return flywheel_dsa_attention(
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            nope_cache,
            rope_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            topk_indices,
            sm_scale=sm_scale,
            kv_scale=kv_scale,
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{_OP_NAME}",
        static_argnums=(11, 12),  # sm_scale, kv_scale
        donate_argnums=(4, 5),
        input_output_aliases={4: 1, 5: 2},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        _OP_NAME, mutates_args=("nope_cache", "rope_cache"), device_types=["tpu"]
    )
    def flywheel_dsa_op(
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        nope_cache: torch.Tensor,
        rope_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        topk_indices: torch.Tensor,
        sm_scale: float,
        kv_scale: float,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            output, _, _ = jax_kernel(
                ql_nope,
                q_pe,
                new_kv_c,
                new_k_pe,
                nope_cache,
                rope_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                topk_indices,
                sm_scale,
                kv_scale,
            )
        return output

    @flywheel_dsa_op.register_fake
    def _(ql_nope, *args, **kwargs):
        return torch.empty_like(ql_nope)

    _flywheel_dsa_op = flywheel_dsa_op
    return flywheel_dsa_op


def check_flywheel_dsa_model(model_runner: "ModelRunner") -> list[str]:
    """The DSA model features flywheel's sparse MLA lacks, as error phrases."""
    from sglang.srt.runtime_context import get_parallel

    problems = []
    heads = model_runner.model_config.get_num_attention_heads(
        get_parallel().attn_tp_size
    )
    if heads not in FLYWHEEL_DSA_HEADS:
        problems.append(
            f"{heads} query heads per rank is not one of {FLYWHEEL_DSA_HEADS}"
        )
    if model_runner.kv_cache_dtype != torch.float8_e4m3fn:
        problems.append("sparse (DSA) MLA needs --kv-cache-dtype fp8_e4m3")
    return problems


class TpuFlywheelDsaAttnBackend(TpuPallasSparseMlaAttnBackend):
    """``pallas_tpu_mla_sparse`` with flywheel's sparse MLA attention."""

    def _build_kernel_op(self):
        # No q-block prefill op: flywheel routes long requests itself.
        self._prefill_op = None
        return _get_flywheel_dsa_op()

    def _init_attention_token_split(self) -> None:
        # The attention token split runs the in-tree window kernel.
        self._attn_split_world = 0

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_mixed():
            raise NotImplementedError(
                "The flywheel DSA backend does not serve mixed batches."
            )
        super().init_forward_metadata(forward_batch)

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
        assert topk_indices is not None, (
            f"layer {layer.layer_id} reached the flywheel DSA backend without "
            "the indexer's top-k rows."
        )
        (
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            nope_cache,
            rope_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            _cu_kv_lens,  # flywheel's kernels read the block table directly
            distribution,
            sm_scale,
            k_scale,
            _v_scale,  # MLA's V is the latent K, stored with k_scale
        ) = self._mla_kernel_args(
            q=q,
            k=k,
            layer=layer,
            forward_batch=forward_batch,
            q_rope=q_rope,
            k_rope=k_rope,
        )
        out = self._op(
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            nope_cache,
            rope_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            topk_indices.contiguous(),
            sm_scale,
            k_scale,
        )
        return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)

    def store_layer_kv(self, **kwargs) -> None:
        raise NotImplementedError(
            "The flywheel DSA backend has no store-only path; the in-tree "
            "store ops write the in-tree cache layout."
        )

    def store_layer_kv_pooled(self, **kwargs) -> None:
        raise NotImplementedError(
            "The flywheel DSA backend has no store-only path; the in-tree "
            "store ops write the in-tree cache layout."
        )
