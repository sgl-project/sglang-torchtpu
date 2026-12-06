# SPDX-License-Identifier: Apache-2.0
"""FlyWheel MLA attention (``--attention-backend flywheel`` on an MLA model).

Runs flywheel-tpu's absorbed MLA kernels on the paged latent pool of
``pallas_tpu_mla`` (:class:`sglang_tpu.kv_pool.TpuFusedMLATokenToKVPool`),
whose ``[num_pages, page_size // packing, packing, 640]`` buffer is
flywheel's ``mla_cache_shape`` as is. In one step:

* decode: ``flash_mla_decode`` appends each request's new latent and attends
  its cache;
* extend: ``mla_cache_write`` writes the chunk's latents, then
  ``flash_mla_prefill`` attends the ragged chunk to its requests' caches.

Everything around the kernel is ``pallas_tpu_mla``'s: the absorbed call form
(``attn_mqa`` with ``q_rope``/``k_rope``), the latents and fp8 scales stored,
and the RPA v3 metadata, whose rectangular ``page_indices`` is a
``[max_num_seqs, pages_per_seq]`` block table.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_pallas_rpa_base for why torch_tpu's jax_op needs real annotations).

from typing import TYPE_CHECKING

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang_tpu.attention_pallas_mla import TpuPallasMlaAttnBackend
from sglang_tpu.pallas_export import tpu_info_for_cpu_export

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

# flywheel_tpu's MLA v2 geometry (LATENT_DIM, ROPE_DIM) and the query heads its
# prefill kernel runs. Restated so validating a model imports no flywheel_tpu.
FLYWHEEL_MLA_LATENT_DIM = 512
FLYWHEEL_MLA_ROPE_DIM = 64
FLYWHEEL_MLA_HEADS = (8, 16, 32, 64, 128)

_OP_NAME = "sglang_tpu_flywheel::flywheel_mla_attention"
_flywheel_mla_op = None


def flywheel_mla_attention(
    ql_nope,  # [T, H, LATENT_DIM] bf16
    q_pe,  # [T, H, ROPE_DIM] bf16
    new_kv_c,  # [T, LATENT_DIM], the cache dtype
    new_k_pe,  # [T, ROPE_DIM], the cache dtype
    kv_cache,  # mla_cache_shape(num_pages, page_size, dtype)
    kv_lens,  # i32[max_num_seqs], this step's tokens included
    page_indices,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens,  # i32[max_num_seqs + 1]
    distribution,  # i32[3]; distribution[2] is the live request count
    *,
    sm_scale: float,
    kv_scale: float | None,
    is_decode: bool,
):
    """One layer's MLA attention on the latent cache, in JAX.

    Returns ``(o_latent [T, H, LATENT_DIM], kv_cache)``. A decode step has one
    query token per request (T == max_num_seqs). Rows past the live count
    are padding: they get kv_len 0 and no query tokens, so they append and
    attend nothing.
    """
    import jax.numpy as jnp
    from flywheel_tpu.softmax_attention.mla.cache_write import mla_cache_write
    from flywheel_tpu.softmax_attention.mla.decode import flash_mla_decode
    from flywheel_tpu.softmax_attention.mla.prefill import flash_mla_prefill

    num_seqs = kv_lens.shape[0]
    block_table = page_indices.reshape(num_seqs, -1)
    live = distribution[2]
    kv_lens = jnp.where(jnp.arange(num_seqs) < live, kv_lens, 0)
    scale = None if kv_scale is None else jnp.float32(kv_scale)
    if is_decode:
        if ql_nope.shape[0] != num_seqs:
            raise ValueError(
                f"A decode step has one token per request; got {ql_nope.shape[0]} "
                f"tokens for {num_seqs} requests."
            )
        out, kv_cache = flash_mla_decode(
            ql_nope[:, None],
            q_pe[:, None],
            new_kv_c[:, None],
            new_k_pe[:, None],
            kv_cache,
            kv_lens,
            block_table,
            sm_scale=sm_scale,
            kv_scale=scale,
        )
        return out[:, 0], kv_cache
    cu_q_lens = jnp.where(jnp.arange(num_seqs + 1) <= live, cu_q_lens, cu_q_lens[live])
    kv_cache = mla_cache_write(
        new_kv_c, new_k_pe, kv_cache, cu_q_lens, kv_lens, block_table
    )
    page_size = kv_cache.shape[1] * kv_cache.shape[2]
    out = flash_mla_prefill(
        ql_nope,
        q_pe,
        kv_cache,
        cu_q_lens,
        kv_lens,
        block_table,
        sm_scale=sm_scale,
        kv_scale=scale,
        causal=True,
        max_seqlen_q=ql_nope.shape[0],
        max_seqlen_k=block_table.shape[1] * page_size,
    )
    return out, kv_cache


def _get_flywheel_mla_op():
    """Register flywheel_mla_attention as a torch custom op, once per process."""
    global _flywheel_mla_op
    if _flywheel_mla_op is not None:
        return _flywheel_mla_op

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    def _wrapped(
        ql_nope: jax.Array,
        q_pe: jax.Array,
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        kv_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        sm_scale: float = 1.0,
        kv_scale: float | None = None,
        is_decode: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        return flywheel_mla_attention(
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            kv_scale=kv_scale,
            is_decode=is_decode,
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{_OP_NAME}",
        static_argnums=(9, 10, 11),  # sm_scale, kv_scale, is_decode
        donate_argnums=(4,),
        input_output_aliases={4: 1},
        warn_deprecated=False,
    )

    @torch.library.custom_op(_OP_NAME, mutates_args=("kv_cache",), device_types=["tpu"])
    def flywheel_mla_op(
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        sm_scale: float,
        kv_scale: float | None = None,
        is_decode: bool = False,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            output, _ = jax_kernel(
                ql_nope,
                q_pe,
                new_kv_c,
                new_k_pe,
                kv_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                sm_scale,
                kv_scale,
                is_decode,
            )
        return output

    @flywheel_mla_op.register_fake
    def _(ql_nope, *args, **kwargs):
        return torch.empty_like(ql_nope)

    _flywheel_mla_op = flywheel_mla_op
    return flywheel_mla_op


def check_flywheel_mla_model(model_runner: "ModelRunner") -> list[str]:
    """The MLA model features flywheel's MLA kernels lack, as error phrases."""
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.runtime_context import get_parallel

    model_config = model_runner.model_config
    problems = []
    if is_deepseek_dsa(model_config.hf_config):
        from sglang_tpu.attention_flywheel_dsa import check_flywheel_dsa_model

        problems += check_flywheel_dsa_model(model_runner)
    if model_config.kv_lora_rank != FLYWHEEL_MLA_LATENT_DIM:
        problems.append(
            f"kv_lora_rank {model_config.kv_lora_rank} is not {FLYWHEEL_MLA_LATENT_DIM}"
        )
    # A NoPE model stores a zero rope of the placeholder width, which is 64.
    if model_config.qk_rope_head_dim not in (0, FLYWHEEL_MLA_ROPE_DIM):
        problems.append(
            f"qk_rope_head_dim {model_config.qk_rope_head_dim} is not "
            f"{FLYWHEEL_MLA_ROPE_DIM}"
        )
    heads = model_config.get_num_attention_heads(get_parallel().attn_tp_size)
    if heads not in FLYWHEEL_MLA_HEADS:
        problems.append(
            f"{heads} query heads per rank is not one of {FLYWHEEL_MLA_HEADS}"
        )
    return problems


class TpuFlywheelMlaAttnBackend(TpuPallasMlaAttnBackend):
    """``pallas_tpu_mla`` with flywheel's MLA kernels."""

    def _build_kernel_op(self):
        return _get_flywheel_mla_op()

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_mixed():
            raise NotImplementedError(
                "The flywheel MLA backend does not serve mixed batches."
            )
        super().init_forward_metadata(forward_batch)

    def _forward_mla(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        q_rope: torch.Tensor | None = None,
        k_rope: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        (
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            kv_cache,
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
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale,
            k_scale,
            self.forward_metadata.segments == "decode",
        )
        return out.reshape(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
