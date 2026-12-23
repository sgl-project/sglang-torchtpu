# SPDX-License-Identifier: Apache-2.0
"""TPU MoE methods selected before shared checkpoint loading and model tracing.

``register_moe_quantization_methods`` (called from ``init_backend`` of both the
srt and the diffusion TPU platform) makes core build these subclasses wherever
it builds the in-tree method. Lookup is by exact type, so a subclass of an
in-tree method must derive from the TPU method here to keep the TPU weight
layout and apply path.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
    CompressedTensorsWNA16MoE,
)
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod, fp8_dtype
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.plugins.oot_classes import register_oot_replacement
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.fp8_moe import _free_replaced_storage
from sglang_tpu.rl.bf16_gmm_layout import (
    prepare_bf16_gmm_experts,
    restore_bf16_gmm_experts,
    uses_bf16_gmm_layout,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)


def _register_fused_moe_op() -> None:
    # Registration cannot run inside a Dynamo trace, so every TPU MoE method
    # registers the Pallas op while its layer is built.
    from sglang_tpu.moe.pallas.fused_moe_op import _build_fused_moe_op as build

    build()


def _quantize_fp8_weight(
    weight: torch.Tensor, scale: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 quantization fallback for TPU weight post-processing."""
    fp8_max = torch.finfo(fp8_dtype).max
    device = weight.device
    weight = weight.detach().cpu()
    if scale is None:
        scale = weight.abs().max().to(torch.float32).clamp(min=1e-12) / fp8_max
    else:
        scale = scale.detach().cpu().to(torch.float32)
    qweight = (weight / scale).clamp(min=-fp8_max, max=fp8_max).to(fp8_dtype)
    return qweight.to(device), scale.to(device)


# SGLang's (num_experts, n, k) <-> gmm_v2's (num_experts, k, n), for w13 and w2
def _swap_expert_weight_layout(layer: torch.nn.Module) -> None:
    for name in ("w13_weight", "w2_weight"):
        old = getattr(layer, name).data
        copy_or_rebind_param(layer, name, old.transpose(1, 2).contiguous())
        # A square transpose can reuse the original storage.
        _free_replaced_storage(old, getattr(layer, name).data)


def _drain_restored_experts(layer: torch.nn.Module) -> None:
    # torch_tpu defers the restore's copies and frees, and the deferred transpose
    # keeps the gmm_v2 copy alive. Undrained, every layer's old and new copies are
    # live at once at the first device read (397B: ~45 GiB per rank, HBM OOM).
    if layer.w13_weight.device.type != "cpu":
        torch.accelerator.synchronize()


class TpuUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """BF16 experts on the Pallas gmm_v2 kernel, in its (num_experts, k, n) layout."""

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs):
        # The intermediate-dim padding while the experts are in gmm_v2's layout, None otherwise.
        layer.tpu_gmm_pad = None
        layer.bf16_gmm_layout_applied = False
        super().create_weights(layer, *args, **kwargs)

    def create_moe_runner(self, layer, moe_runner_config):
        _register_fused_moe_op()
        super().create_moe_runner(layer, moe_runner_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if uses_bf16_gmm_layout(layer):
            return prepare_bf16_gmm_experts(layer)
        # gmm_v2 tiles the intermediate dim in 128 lanes: zero-pad gate, up and w2
        # (e.g. 704 -> 768). Exact without bias: act(0) * 0 = 0 and the w2 pad is 0.
        inter = layer.w2_weight.shape[-1]
        pad = (-inter) % 128
        if pad and getattr(layer, "w13_weight_bias", None) is None:
            from sglang_tpu.moe.mxfp4_tpu_util import (
                _pad_axis1,
                _pad_gate_up_halves_axis1,
                _pad_last_axis,
            )

            if layer.moe_runner_config.is_gated:
                w13 = _pad_gate_up_halves_axis1(layer.w13_weight.data, inter, pad)
            else:
                w13 = _pad_axis1(layer.w13_weight.data, pad)
            copy_or_rebind_param(layer, "w13_weight", w13)
            w2 = _pad_last_axis(layer.w2_weight.data, pad)
            copy_or_rebind_param(layer, "w2_weight", w2)
        else:
            pad = 0
        # Swap once at load time so forward_tpu hands the weights to the kernel
        # with no per-step transpose.
        _swap_expert_weight_layout(layer)
        # The padding while the experts are in gmm_v2's layout, for a reload.
        layer.tpu_gmm_pad = pad

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if uses_bf16_gmm_layout(layer):
            return restore_bf16_gmm_experts(layer)
        # The FusedMoE weight loader writes SGLang's (num_experts, n, k) layout, so a
        # reload first undoes process_weights_after_loading's gmm_v2 layout and padding.
        pad = layer.tpu_gmm_pad
        if pad is None:
            super().restore_weights_before_loading(layer)
            return
        _swap_expert_weight_layout(layer)
        if pad:
            inter = layer.w2_weight.shape[-1] - pad
            if layer.moe_runner_config.is_gated:
                gate, up = layer.w13_weight.data.split(inter + pad, dim=1)
                w13 = torch.cat([gate[:, :inter], up[:, :inter]], dim=1)
            else:
                w13 = layer.w13_weight.data[:, :inter].contiguous()
            copy_or_rebind_param(layer, "w13_weight", w13)
            copy_or_rebind_param(
                layer, "w2_weight", layer.w2_weight.data[..., :inter].contiguous()
            )
        layer.tpu_gmm_pad = None
        _drain_restored_experts(layer)

    def _torch_compile_forward(self, num_tokens):
        # forward_tpu must stay under torch.compile.
        return None

    def forward_tpu(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
        *,
        w1_scale: Optional[torch.Tensor] = None,
        w2_scale: Optional[torch.Tensor] = None,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang_tpu.moe.pallas.fused_moe_op import fused_moe_call

        moe_runner_config = self.moe_runner_config
        if moe_runner_config.apply_router_weight_on_input:
            raise NotImplementedError(
                "apply_router_weight_on_input is not supported on TPU yet."
            )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output
        topk_ids = topk_ids.to(torch.int32)
        if moe_runner_config.num_fused_shared_experts:
            raise NotImplementedError(
                "Fused shared experts are not supported on the TPU MoE path."
            )
        no_combine = moe_runner_config.no_combine
        kernel_topk_weights = topk_weights.to(x.dtype)
        # Hand the router's global expert IDs to the kernel unchanged, together
        # with the window this rank owns, [expert_group_offset,
        # expert_group_offset + num_local_experts). gmm_v2 only touches the rows
        # of expert groups inside that window, so non-local experts cost nothing
        # and no remapping to local IDs is needed. Under EP1 the offset is 0 and
        # the window spans every expert, so the window check is a no-op. The
        # kernel drops IDs outside the global range (TopK's -1 padded tokens).
        global_num_experts = layer.num_local_experts * get_parallel().moe_ep_size
        expert_group_offset = layer.num_local_experts * get_parallel().moe_ep_rank

        # Weights are already in gmm_v2's (num_experts, k, n) layout — the swap
        # from SGLang's (num_experts, n, k) happens once in
        # process_weights_after_loading above. Per-expert biases are optional:
        # present for GPT-OSS (MXFP4 dequantized to bf16, which reuses this
        # forward) and absent for plain-bf16 models like Qwen3, so read them via
        # getattr (mirrors the XPU path).
        output = fused_moe_call(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=getattr(layer, "w13_weight_bias", None),
            w2_bias=getattr(layer, "w2_weight_bias", None),
            topk_weights=kernel_topk_weights,
            topk_ids=topk_ids,
            topk=int(topk_ids.shape[-1]),
            activation=moe_runner_config.activation,
            no_combine=no_combine,
            global_num_experts=global_num_experts,
            expert_group_offset=expert_group_offset,
            gemm1_alpha=moe_runner_config.gemm1_alpha,
            gemm1_clamp_limit=moe_runner_config.gemm1_clamp_limit,
            post_expert_rms_norm_weight=getattr(
                layer, "post_expert_rms_norm_weight", None
            ),
            post_expert_rms_norm_eps=float(
                getattr(layer, "post_expert_rms_norm_eps", 1e-12)
            ),
        )
        if no_combine:
            # The EP kernel masks by ownership only; zero-weight slots stay zero
            # for the caller's per-expert normalization, as without EP.
            output = torch.where(kernel_topk_weights.unsqueeze(-1) != 0, output, 0)
        return StandardCombineInput(hidden_states=output)


class TpuFp8MoEMethod(Fp8MoEMethod):
    """FP8 (and packed-FP4) experts on the Pallas MoE kernels."""

    keep_fp4_weights_packed = True

    def _resolve_moe_runner_backend(self):
        # The Pallas backends are TPU's own; every other choice resolves in core.
        backend = get_moe_runner_backend()
        if (
            backend.is_pallas_tpu()
            or backend.is_pallas_tpu_fused_rs()
            or backend.is_pallas_tpu_fused_decode()
        ):
            return backend
        return super()._resolve_moe_runner_backend()

    def create_moe_runner(self, layer, moe_runner_config):
        _register_fused_moe_op()
        super().create_moe_runner(layer, moe_runner_config)

    def _quantize_weight(self, weight, scale=None):
        return _quantize_fp8_weight(weight, scale)

    def _prepare_weights_for_backend(self, layer: torch.nn.Module) -> None:
        from sglang_tpu.fp8_moe import (
            prepare_tpu_fp8_moe_weights,
        )

        prepare_tpu_fp8_moe_weights(
            layer,
            block_quant=self.block_quant,
            weight_block_size=self.quant_config.weight_block_size,
            use_mxfp8=self.use_mxfp8,
            is_fp4_expert=self.is_fp4_expert,
        )
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() or moe_runner_backend.is_pallas_tpu_fused_rs():
            from sglang_tpu.fp8_moe_fused_rs import (
                prepare_fp8_fused_rs,
            )

            self.handles_moe_reduction = prepare_fp8_fused_rs(layer)
            if self.handles_moe_reduction and get_parallel().tp_rank == 0:
                logger.info_once("Using TPU Pallas FP8 fused-RS MoE backend")
            if (
                moe_runner_backend.is_pallas_tpu_fused_rs()
                and not self.handles_moe_reduction
            ):
                reason = getattr(
                    layer,
                    "_tpu_fused_rs_unsupported_reason",
                    "unknown incompatibility",
                )
                raise ValueError(
                    "--moe-runner-backend pallas_tpu_fused_rs is not supported by "
                    f"this model or parallel layout: {reason}"
                )

    def apply(self, layer, dispatch_output):
        moe_runner_config = self.moe_runner_config
        if self.handles_moe_reduction:
            from sglang_tpu.fp8_moe_fused_rs import (
                apply_fp8_fused_rs,
            )

            return apply_fp8_fused_rs(
                layer=layer,
                dispatch_output=dispatch_output,
                activation=moe_runner_config.activation,
                swiglu_limit=moe_runner_config.swiglu_limit,
            )
        from sglang_tpu.fp8_moe import apply_tpu_fp8_moe

        return apply_tpu_fp8_moe(
            layer=layer,
            dispatch_output=dispatch_output,
            activation=moe_runner_config.activation,
            block_quant=self.block_quant,
            apply_router_weight_on_input=moe_runner_config.apply_router_weight_on_input,
            no_combine=moe_runner_config.no_combine,
            swiglu_limit=moe_runner_config.swiglu_limit,
        )


class TpuMxfp4MoEMethod(Mxfp4MoEMethod):
    """MXFP4 experts on TPU, run through the unquantized/native-FP4 TPU forward."""

    # Align to mxfp4_block (32) rather than Triton's 64 so TPU MXFP4 intermediates
    # with inter % 64 == 32 match the checkpoint shard width at load time.
    _dequant_padding_alignment: int = 32

    def create_moe_runner(self, layer, moe_runner_config):
        _register_fused_moe_op()
        if get_moe_runner_backend().is_pallas_tpu():
            # apply() calls the kernel directly, so there is no MoeRunner to build.
            self.moe_runner_config = moe_runner_config
            return
        super().create_moe_runner(layer, moe_runner_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang_tpu.moe.mxfp4_tpu_util import (
            prepare_tpu_mxfp4_moe_weights,
        )

        prepare_tpu_mxfp4_moe_weights(layer, with_bias=self.with_bias)

    def apply(self, layer, dispatch_output):
        # TODO(qinghan): once the packed-FP4 fast path lands, gate this on a
        # config flag instead of unconditionally taking the BF16 triage path.
        # Scales are None on the BF16 path, packed-FP4 block scales otherwise.
        return TpuUnquantizedFusedMoEMethod.forward_tpu(
            self,
            layer,
            dispatch_output,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
        )


class TpuCompressedTensorsWNA16MoE(CompressedTensorsWNA16MoE):
    """TPU W4A16 MoE via the Pallas fused grouped-GEMM (gmm_v2) backend.

    Inherits pack-quantized weight creation (packed int32 + group scales)
    from CompressedTensorsWNA16MoE; replaces the Marlin repack with the TPU
    relayout (nibble sign flip + scale reshape) and dispatches apply
    straight to the Pallas bridge — same idiom as the fp8 TPU MoE path.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang_tpu.w4a16_moe import (
            prepare_tpu_w4a16_moe_weights,
        )

        prepare_tpu_w4a16_moe_weights(layer, group_size=self.group_size)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        # No MoeRunner backend: apply_weights dispatches directly to the
        # Pallas fused grouped-GEMM bridge.
        _register_fused_moe_op()
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        cfg = self.moe_runner_config
        from sglang_tpu.w4a16_moe import apply_tpu_w4a16_moe

        return apply_tpu_w4a16_moe(
            layer=layer,
            dispatch_output=dispatch_output,
            activation=cfg.activation,
            apply_router_weight_on_input=cfg.apply_router_weight_on_input,
            no_combine=cfg.no_combine,
        )


class TpuCompressedTensorsConfig(CompressedTensorsConfig):
    def _is_tpu_w4a16_moe(self, weight_quant: QuantizationArgs) -> bool:
        """Symmetric 4-bit int group-quantized: the only WNA16 shape the TPU
        Pallas gmm_v2 path implements. It decodes signed-int4 nibbles, reads no
        zero points and drops g_idx, so float4, asymmetric or act-order
        checkpoints would silently decode wrong.
        """
        return (
            weight_quant.num_bits == 4
            and weight_quant.type == QuantizationType.INT
            and weight_quant.symmetric
            and weight_quant.strategy == QuantizationStrategy.GROUP.value
            and not weight_quant.actorder
        )

    def _get_wna16_moe_scheme(self, weight_quant, input_quant):
        if not self._is_tpu_w4a16_moe(weight_quant):
            raise ValueError(
                "TPU W4A16 MoE supports only symmetric 4-bit "
                "group-quantized checkpoints without act-order; got "
                f"num_bits={weight_quant.num_bits} "
                f"symmetric={weight_quant.symmetric} "
                f"strategy={weight_quant.strategy} "
                f"actorder={weight_quant.actorder}"
            )
        logger.info_once("Using TpuCompressedTensorsWNA16MoE (Pallas gmm_v2 W4A16)")
        # Built as TpuCompressedTensorsWNA16MoE through the registration below.
        return CompressedTensorsWNA16MoE(self, weight_quant=weight_quant)


def _register_core_model_moe_methods() -> None:
    """Give core models' own subclasses of a replaced method the TPU path.

    Such a subclass is built by exact type, so it needs a replacement of its own.
    Like the model registry, skip a model module that does not import here: this
    host cannot serve that model.
    """
    try:
        from sglang_tpu.quantization.core_model_moe import (
            CORE_MODEL_MOE_REPLACEMENTS,
        )
    except Exception:
        logger.debug("Core model MoE methods are not importable", exc_info=True)
        return
    for base, replacement in CORE_MODEL_MOE_REPLACEMENTS:
        register_oot_replacement(base, replacement)


def register_moe_quantization_methods():
    register_oot_replacement(UnquantizedFusedMoEMethod, TpuUnquantizedFusedMoEMethod)
    register_oot_replacement(Fp8MoEMethod, TpuFp8MoEMethod)
    register_oot_replacement(Mxfp4MoEMethod, TpuMxfp4MoEMethod)
    register_oot_replacement(CompressedTensorsWNA16MoE, TpuCompressedTensorsWNA16MoE)
    _register_core_model_moe_methods()
