# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 KDA layers: the packed weight operand the TPU KDA kernel reads.

The kernel reads conv weight, dt_bias and A_log as one packed f32 operand
(``kda_layout``), because XLA stages every small kernel operand with its own
copy. The platform's ``process_model_after_loading`` binds it at the end of
``KimiK3LinearForCausalLM.post_load_weights``, from the weights
``KimiK3DeltaAttention._bind_tpu_attn_weights`` bound earlier in that call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3LinearForCausalLM


def pack_kda_layer_weights(kda: KimiK3DeltaAttention) -> torch.Tensor:
    """The packed operand from the weights bound on ``kda.attn``."""
    from sglang_tpu.kda_layout import pack_kda_weights

    attn = kda.attn
    packed = pack_kda_weights(
        attn.conv_weights,
        attn.dt_bias,
        attn.A_log,
        attn.num_v_heads,
        attn.head_k_dim,
    )
    return packed.to(attn.conv_weights.device)


def bind_packed_kda_weights(causal_lm: KimiK3LinearForCausalLM) -> None:
    """Set ``packed_kernel_weights`` on every KDA layer's attention."""
    from sglang.srt.layers.utils import PPMissingLayer
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention

    for layer in causal_lm.model.layers:
        if isinstance(layer, PPMissingLayer) or not isinstance(
            layer.self_attn, KimiK3DeltaAttention
        ):
            continue
        attn = layer.self_attn.attn
        # The packed operand has no conv bias, and qkv_conv1d is built without one.
        assert attn.bias is None, "packed KDA weights carry no conv bias"
        attn.packed_kernel_weights = pack_kda_layer_weights(layer.self_attn)
