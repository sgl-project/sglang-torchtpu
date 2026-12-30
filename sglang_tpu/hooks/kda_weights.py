# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash and Kimi-K3 KDA layers: kernel weights bound after load.

bind_glm5_next_kda_weights
  Why: Glm5NextLinearAttention binds a squeezed view of its [dim, 1, K] conv
       weight, which the TPU backend unsqueezes again, and passes conv, dt_bias
       and A_log as three small operands that XLA stages one copy each, every
       KDA layer, every forward. Kimi-K3 binds the parameter itself and one
       packed f32 operand post-load (kimi_k3._bind_tpu_attn_weights and
       sglang_tpu.kimi_k3.kda_weights).
  How: AFTER Glm5NextForConditionalGeneration.load_weights, each KDA layer's
       attention takes the [dim, 1, K] parameter and the packed weights
       (kda_layout.pack_kda_weights), as Kimi-K3 does. The conv and batched
       f/g up-projection weights, built through views at load, are re-homed
       through the host so torch_tpu does not relay them out on every call.
       Weight updates that go through load_weights rerun the binding; a
       path that writes these parameters in place would leave the packed
       copy stale.
  Upstream PR or issue: none yet (model-side binding, as in kimi_k3.py).
  Remove when: glm5_next.py binds its TPU kernel weights post-load.
  Also: on non-prefill engines each RMSNorm-fed fused_qkvbfg_a_proj gets a
       static-input-scale W8A8 FP8 copy (quantize_rmsnorm_fed_weight, columns
       reordered to 128-lane-aligned [qkv, fg_a, beta] + zero pad and stored as
       contiguous 2D [K, N_pad]) used for decode-sized calls (T <= 256): the
       2D K-tiled Pallas GEMV for T <= 80 and zero-permute 2D XLA fp8 dot
       above. The BF16 weight stays for prefill.

rehome_kimi_k3_kda_weights
  Why: kimi_k3.KimiK3DeltaAttention._bind_tpu_attn_weights binds the conv
       weight (an unsqueeze view made at load), dt_bias, A_log and an A_log
       copy cloned on device. torch_tpu 0.2 relays such device-built tensors
       out with an execute_as_strided program before every compiled call
       (about 0.1 ms of host dispatch each); at TP32 that doubled Kimi-K3's
       decode TPOT (7.86 -> 15.66 ms).
  How: AFTER KimiK3LinearForCausalLM.post_load_weights, each KDA layer's
       conv weight, dt_bias, A_log and bound A_log copy are re-homed through
       the host, as for GLM-5.3-Flash above, and the packed kernel operand
       (bound earlier by the platform's process_model_after_loading,
       sglang_tpu.kimi_k3.kda_weights) is rebuilt from them. The parameters
       keep their identity, so the attention's references to them stay valid.
  Upstream PR or issue: none yet (model-side binding in kimi_k3.py).
  Remove when: kimi_k3.py re-homes these weights when it binds them, or
       torch_tpu stops relaying out device-built inputs.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

# Largest token count routed through the static FP8 KDA qkvbfg projection:
# covers decode, MTP verify (bs * (nextn + 1)) and draft batches up to
# max_running_requests=48 at nextn=3 (192 rows). 2D K-tiled Pallas GEMV for
# M <= 80 (bs <= 20), zero-permute 2D XLA fp8 dot above; larger (prefill)
# chunks keep the BF16 XLA matmul.
_STATIC_FP8_QKVBFG_MAX_TOKENS = 256


def _is_prefill_disagg_server() -> bool:
    """Whether this server is a P/D disaggregation prefill engine."""
    try:
        from sglang.srt.runtime_context import get_disagg

        return get_disagg().disaggregation_mode == "prefill"
    except Exception:  # runtime context not initialised (e.g. unit tests)
        return False


class _StaticFp8LinearModule(torch.nn.Module):
    """Buffer-backed StaticFp8Weight submodule lifted by direct_compile and Dynamo."""

    def __init__(
        self,
        static_weight: Any,
        apply_fn: Any,
        weight_cls: Any,
        max_tokens: int = _STATIC_FP8_QKVBFG_MAX_TOKENS,
        aligned_qkv_fg_beta: bool = False,
    ) -> None:
        super().__init__()
        self.max_tokens = int(max_tokens)
        self.aligned_qkv_fg_beta = bool(aligned_qkv_fg_beta)
        self.register_buffer("weight", static_weight.weight, persistent=False)
        self.register_buffer("out_scale", static_weight.out_scale, persistent=False)
        self.register_buffer("one", static_weight.one, persistent=False)
        self.register_buffer("inv_x", static_weight.inv_x, persistent=False)
        self.inv_x_scale = float(static_weight.inv_x_scale)
        self.n_out = int(static_weight.n_out)
        self._apply_fn = apply_fn
        self._weight_cls = weight_cls

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply_fn(
            x,
            self._weight_cls(
                weight=self.weight,
                out_scale=self.out_scale,
                inv_x_scale=self.inv_x_scale,
                one=self.one,
                inv_x=self.inv_x,
                n_out=self.n_out,
            ),
        )


def enable_aligned_glm5_next_qkvbfg_split(module: Any, *args, **kwargs):
    """BEFORE Glm5NextLinearAttention.__init__: avoid fusing unaligned
    qkv+beta+fg_a projections on TPU when unsharded 3*projection_size is
    already 128-lane aligned."""
    module._avoid_unaligned_qkvbfg_fusion = True
    return (module, *args), kwargs


def bind_glm5_next_kda_weights(result: None, model: Any, *args, **kwargs) -> None:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models.glm5_next import (
        Glm5NextDecoderLayer,
        Glm5NextLinearAttention,
    )
    from sglang_tpu.fp8_linear import (
        StaticFp8Weight,
        apply_tpu_static_fp8_linear,
        quantize_rmsnorm_fed_weight,
        register_static_fp8_gemv_op,
    )
    from sglang_tpu.kda_layout import pack_kda_weights
    from sglang_tpu.kernels.static_fp8_gemv import (
        MAX_TOKENS as _STATIC_FP8_GEMV_MAX_TOKENS,
    )

    # Snapshot before attaching submodules below so dict iteration stays safe.
    modules = list(model.modules())
    for module in modules:
        if not isinstance(module, Glm5NextLinearAttention):
            continue
        attn = module.attn
        if attn.bias is not None:
            continue  # the packed operand carries no conv bias
        # Weights reshaped or filled through views after load: re-home them
        # through the host, or torch_tpu relays them out at every compiled call.
        for name in ("qkv_conv1d", "fused_fg_b_proj"):
            proj = getattr(module, name, None)
            if proj is not None:
                proj.weight.data = proj.weight.data.cpu().to(proj.weight.device)
        onorm = getattr(module, "o_norm", None)
        can_fuse_onorm = (
            onorm is not None
            and onorm.weight is not None
            and onorm.bias is None
            and onorm.activation == "sigmoid"
            and onorm.weight.numel() == attn.head_v_dim
        )
        attn.conv_weights = module.qkv_conv1d.weight
        attn.packed_kernel_weights = pack_kda_weights(
            module.qkv_conv1d.weight,
            module.dt_bias,
            module.A_log,
            attn.num_v_heads,
            attn.head_k_dim,
            onorm_weight=onorm.weight if can_fuse_onorm else None,
        ).to(module.qkv_conv1d.weight.device)
        attn.packed_has_onorm = can_fuse_onorm
        attn.onorm_eps = float(onorm.eps) if can_fuse_onorm else None

    # Static FP8 qkvbfg targets decode-sized calls; a P/D prefill engine runs
    # prefill chunks only (T >= 1024), so it keeps its BF16 path untouched.
    if _is_prefill_disagg_server():
        return result
    register_static_fp8_gemv_op()
    bound_layers = 0
    for layer in modules:
        if not isinstance(layer, Glm5NextDecoderLayer):
            continue
        attn_mod = getattr(layer, "self_attn", None)
        if not isinstance(attn_mod, Glm5NextLinearAttention):
            continue
        if not getattr(attn_mod, "do_fuse_qkvbfg", False):
            continue
        proj = getattr(attn_mod, "fused_qkvbfg_a_proj", None)
        if proj is None or not isinstance(
            getattr(proj, "quant_method", None), UnquantizedLinearMethod
        ):
            continue
        norm = getattr(layer, "input_layernorm", None)
        if norm is None or getattr(norm, "variance_size_override", None) is not None:
            continue
        norm_weight = getattr(norm, "weight", None)
        if norm_weight is None:
            continue
        w_nk = proj.weight.detach()
        if w_nk.dim() != 2 or w_nk.shape[1] != norm_weight.shape[0]:
            continue
        w_kn = w_nk.t()  # [K, N], e.g. [4096, 3336]
        n_out = int(w_kn.shape[1])
        split_sizes = getattr(attn_mod, "split_sizes", None)
        aligned_qkv_fg_beta = False
        if (
            split_sizes is not None
            and len(split_sizes) == 3
            and split_sizes[0] % 128 == 0
            and split_sizes[2] % 128 == 0
            and sum(split_sizes) == n_out
        ):
            # Reorder [qkv, beta, fg_a] -> [qkv, fg_a, beta] so both qkv and
            # fg_a start and end on 128-lane tile boundaries (eliminating XLA
            # misaligned as_strided/pad_slice_fusion before fused_fg_b_proj).
            qkv_sz, beta_sz, fg_sz = (int(s) for s in split_sizes)
            w_kn = torch.cat(
                [
                    w_kn[:, :qkv_sz],
                    w_kn[:, qkv_sz + beta_sz : qkv_sz + beta_sz + fg_sz],
                    w_kn[:, qkv_sz : qkv_sz + beta_sz],
                ],
                dim=1,
            )
            aligned_qkv_fg_beta = True
        pad_n = (-n_out) % 128
        w_pad = torch.nn.functional.pad(w_kn, (0, pad_n)) if pad_n else w_kn
        packed = quantize_rmsnorm_fed_weight(w_pad, norm_weight)
        out_scale_cpu = packed.out_scale.cpu()
        if pad_n:
            out_scale_cpu[n_out:] = 0.0
        device = w_nk.device
        # Host-rehome every tensor as contiguous 2D [K, N_pad] / 1D [N_pad] so
        # torch_tpu does not emit eager as_strided and M > MAX_TOKENS XLA
        # torch._scaled_mm runs directly with zero weight permutation.
        static_w = StaticFp8Weight(
            weight=packed.weight.cpu().contiguous().to(device),
            out_scale=out_scale_cpu.contiguous().to(device),
            inv_x_scale=packed.inv_x_scale,
            one=packed.one.cpu().to(device),
            inv_x=packed.inv_x.cpu().to(device),
            # When aligned_qkv_fg_beta is True, keep the 128-aligned row stride
            # (e.g. 3456) and let glm5_next slice qkv, fg_a, beta directly.
            n_out=0 if aligned_qkv_fg_beta else (n_out if pad_n else 0),
        )
        attn_mod._tpu_static_fp8_qkvbfg = _StaticFp8LinearModule(
            static_w,
            apply_tpu_static_fp8_linear,
            StaticFp8Weight,
            aligned_qkv_fg_beta=aligned_qkv_fg_beta,
        )
        bound_layers += 1

    if bound_layers:
        logger.info(
            "Bound static FP8 W8A8 Pallas GEMV on %d GLM-5.3-Flash KDA "
            "fused_qkvbfg_a_proj layer(s) (T <= %d, 2D K-tiled M <= %d + 128-aligned [qkv, fg_a, beta]).",
            bound_layers,
            _STATIC_FP8_QKVBFG_MAX_TOKENS,
            _STATIC_FP8_GEMV_MAX_TOKENS,
        )
    return result


def _rehome(tensor) -> None:
    tensor.data = tensor.data.cpu().to(tensor.device)


def rehome_kimi_k3_kda_weights(result: None, causal_lm: Any, *args, **kwargs) -> None:
    from sglang.srt.layers.utils import PPMissingLayer
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention
    from sglang_tpu.kimi_k3.kda_weights import pack_kda_layer_weights

    for layer in causal_lm.model.layers:
        if isinstance(layer, PPMissingLayer):
            continue
        attn_layer = layer.self_attn
        if not isinstance(attn_layer, KimiK3DeltaAttention):
            continue
        attn = attn_layer.attn
        if getattr(attn, "packed_kernel_weights", None) is None:
            continue  # not bound for the TPU kernel
        for tensor in (
            attn_layer.qkv_conv1d.weight,
            attn_layer.dt_bias,
            attn_layer.A_log,
            attn.A_log,
        ):
            _rehome(tensor)
        attn.packed_kernel_weights = pack_kda_layer_weights(attn_layer)
    return result
