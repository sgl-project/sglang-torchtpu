# SPDX-License-Identifier: Apache-2.0
"""KDA layers on flywheel-tpu's KDA kernels (``--attention-backend flywheel``).

:class:`TpuKDAAttnBackend` with the per-layer call swapped for
``flywheel_kda``; metadata and the state pools stay the in-tree backend's.
"""

from typing import TYPE_CHECKING

import torch

from sglang_tpu.attention_flywheel_gdn import build_flywheel_kda_op
from sglang_tpu.attention_kda_pallas import TpuKDAAttnBackend

if TYPE_CHECKING:
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention


class FlywheelKDAAttnBackend(TpuKDAAttnBackend):
    """TpuKDAAttnBackend on flywheel's KDA kernel."""

    def __init__(self, model_runner):
        super().__init__(model_runner)
        self._op = build_flywheel_kda_op()

    def _run(
        self,
        layer: "RadixLinearAttention",
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        layer_cache = self._layer_state(layer.layer_id)
        num_tokens = mixed_qkv.shape[0]
        n_v, d_k, d_v = layer.num_v_heads, layer.head_k_dim, layer.head_v_dim
        conv_weight = layer.conv_weights
        if conv_weight.ndim == 2:
            conv_weight = conv_weight.unsqueeze(1)
        state_rows, _ = self._state_rows()
        # flywheel's KDA kernel reads the raw conv / dt_bias / A_log weights.
        out = self._op(
            mixed_qkv.contiguous(),
            b.reshape(num_tokens, n_v).contiguous(),
            a.reshape(num_tokens, n_v * d_k).contiguous(),
            layer_cache.conv[0],
            layer_cache.temporal,
            conv_weight,
            layer.bias,
            layer.A_log.reshape(-1),
            layer.dt_bias.reshape(-1),
            self._query_start_loc,
            state_rows,
            self._distribution,
            self._seq_lens,
            layer.num_k_heads,
            n_v,
            d_k,
            d_v,
            conv_weight.shape[-1],
            getattr(layer, "fused_qkvg", False),
            layer.lower_bound,
        )
        return out.view(1, num_tokens, n_v, d_v)
