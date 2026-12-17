# SPDX-License-Identifier: Apache-2.0
"""Pallas v3 ragged-paged-attention backend for the TPU torch_tpu platform.

Thin wrapper over :class:`BaseTpuPallasRpaAttnBackend` (see
``attention_pallas_rpa_base``) selecting the JAX/Pallas v3 kernel
(``sglang_tpu.attention.pallas.ragged_paged_attention_v3``). Selected via
``--attention-backend pallas_tpu_rpa_v3`` (the TPU platform default). Supports
attention sinks, bidirectional (``ENCODER_ONLY``) layers, and EAGLE speculative decoding (TARGET_VERIFY,
DRAFT_EXTEND_V2, multi-step draft decode). Target verification and the
decode-phase draft extension run on the kernel's DECODE range with a static
``decode_query_size``.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_pallas_rpa_base for why torch_tpu's jax_op needs real annotations).

from typing import Optional

from sglang_tpu.attention_pallas_rpa_base import (
    BaseTpuPallasRpaAttnBackend,
    PallasForwardMetadata,
    RpaKernelSpec,
)
from sglang_tpu.envs import envs

__all__ = [
    "PallasForwardMetadata",
    "TpuPallasRpaV3AttnBackend",
]


def _import_v3_kernel():
    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        ragged_paged_attention,
    )

    return ragged_paged_attention


def _carry_dtype():
    """The kernel's ``carry_dtype``: float32 with SGLANG_TPU_RPA_F32_SOFTMAX, else its default."""
    if not envs.SGLANG_TPU_RPA_F32_SOFTMAX.get():
        return None
    import jax.numpy as jnp

    return jnp.float32


def _invoke_v3_kernel(
    jax_rpa,
    *,
    queries,
    keys,
    values,
    kv_cache_fused,
    kv_lens,
    page_indices,
    cu_q_lens,
    cu_kv_lens,
    distribution,
    attention_sink,
    sm_scale,
    sliding_window,
    soft_cap,
    k_scale,
    v_scale,
    decode_query_size=1,
    use_causal_mask=True,
    rel_r=None,
    rel_proj=None,
    token_sink=None,
):
    return jax_rpa(
        queries,
        keys,
        values,
        kv_cache_fused,
        kv_lens,
        page_indices,
        cu_q_lens,
        cu_kv_lens,
        distribution,
        None,  # custom_mask
        attention_sink,
        rel_r,
        rel_proj,
        token_sink,
        causal=1 if use_causal_mask else 0,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        k_scale=k_scale,
        v_scale=v_scale,
        decode_query_size=decode_query_size,
        carry_dtype=_carry_dtype(),
    )


RPA_V3_SPEC = RpaKernelSpec(
    op_name="sglang_tpu_pallas::ragged_paged_attention",
    import_kernel=_import_v3_kernel,
    invoke_kernel=_invoke_v3_kernel,
    supports_attention_sink=True,
    uses_cu_kv_lens=True,
    is_batched=False,
    supports_decode_query_size=True,
    supports_rel_bias=True,
)


class TpuPallasRpaV3AttnBackend(BaseTpuPallasRpaAttnBackend):
    """RPA v3 attention backend (``--attention-backend pallas_tpu_rpa_v3``)."""

    kernel_spec = RPA_V3_SPEC

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info, cuda_graph_bs: Optional[int] = None
    ):
        # RPA-v3 rebuilds verify metadata and has no graph-capture buffers.
        pass
