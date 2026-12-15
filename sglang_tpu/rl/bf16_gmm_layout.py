# SPDX-License-Identifier: Apache-2.0
"""bf16 MoE experts in the TPU gmm_v2 layout, and back.

The bf16 GPT-OSS checkpoint takes the layout core's MXFP4 path builds after
dequantization (``mxfp4_tpu_util.process_mxfp4_moe_weights_bf16``). gmm_v2
takes ``(E, K, N)`` weights with K and N in 128 lanes and ``(E, 1, N)`` fp32
biases; gate and up are separate halves of w13, each zero-padded to
``padded_intermediate``. The pads are exact: the
kernel zero-pads the activations to the padded hidden size and slices the
output, and the intermediate pad yields act(0 + 0) * 0 = 0.
"""

from __future__ import annotations

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.layers.utils.common import copy_or_rebind_param
from sglang_tpu.fp8_moe import _own_storage


class GmmExperts(msgspec.Struct, frozen=True):
    """One layer's expert weights and biases, in the order of `_EXPERT_PARAMS`."""

    w13: torch.Tensor
    w13_bias: torch.Tensor
    w2: torch.Tensor
    w2_bias: torch.Tensor


def gmm_padded_intermediate(hidden_size: int, intermediate_size: int) -> int:
    """Intermediate width at which the fused MoE's first GEMM runs the fewest N tiles on this TPU.

    ``_fused_moe_jax`` runs GMM1 on bf16 activations and bf16 weights, contracting over
    hidden padded to 128 lanes, with the gated activation fused, so N is tiled per
    gate/up half; see ``gmm_v2.pad_size_n_to_fewest_tiles``. The tile depends on the
    chip's VMEM: gpt-oss's 2880 pads to 3072 on tpu7x (64 MiB) and to 2944, the next
    multiple of 128, where 2944 fits one tile (128 MiB).
    """
    from sglang_tpu.moe.pallas.fused_moe_op import _fuse_act_name
    from sglang_tpu.moe.pallas.gmm_v2 import pad_size_n_to_fewest_tiles
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    # JAX runs CPU-only next to TorchTPU; this swaps in the physical TPU's
    # metadata, the VMEM the kernel's tiles are sized against.
    with tpu_info_for_cpu_export():
        return pad_size_n_to_fewest_tiles(
            size_k=-(-hidden_size // 128) * 128,
            size_n=intermediate_size,
            fuse_act=_fuse_act_name("swigluoai"),
        )


def _split_gate_up(
    t: torch.Tensor, *, interleaved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate and up rows of ``t`` along dim 1; GPT-OSS interleaves them as [gate_0, up_0, ...]."""
    if interleaved:
        return t[:, 0::2], t[:, 1::2]
    return t.chunk(2, dim=1)


def _pad_dim(t: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    pad = [0, 0] * (t.dim() - 1 - dim % t.dim()) + [0, size - t.shape[dim]]
    return F.pad(t, pad)


def to_gmm_layout(
    experts: GmmExperts, *, interleaved: bool, padded_intermediate: int
) -> GmmExperts:
    """Checkpoint layout (w13 ``(E, 2I, H)``, w2 ``(E, H, I)``, biases ``(E, 2I)`` / ``(E, H)``)
    to gmm_v2's."""
    hidden = experts.w13.shape[-1]
    padded_hidden = -(-hidden // 128) * 128

    def gate_up(t: torch.Tensor) -> torch.Tensor:
        halves = _split_gate_up(t, interleaved=interleaved)
        return torch.cat([_pad_dim(h, 1, padded_intermediate) for h in halves], dim=1)

    w13 = _pad_dim(gate_up(experts.w13), 2, padded_hidden).transpose(1, 2)
    w2 = _pad_dim(_pad_dim(experts.w2, 2, padded_intermediate), 1, padded_hidden)
    w2_bias = _pad_dim(experts.w2_bias.float(), 1, padded_hidden)
    return GmmExperts(
        w13=w13.contiguous(),
        # (E, 1, N) views of (E, N) buffers get relaid out by torch_tpu at every call
        w13_bias=_own_storage(gate_up(experts.w13_bias.float()).unsqueeze(1)),
        w2=w2.transpose(1, 2).contiguous(),
        w2_bias=_own_storage(w2_bias.unsqueeze(1)),
    )


def from_gmm_layout(
    experts: GmmExperts, *, hidden: int, intermediate: int, interleaved: bool
) -> GmmExperts:
    """Undo `to_gmm_layout`."""

    def gate_up(t: torch.Tensor) -> torch.Tensor:
        gate, up = (h[:, :intermediate] for h in t.chunk(2, dim=1))
        if interleaved:
            return torch.stack([gate, up], dim=2).flatten(1, 2)
        return torch.cat([gate, up], dim=1)

    return GmmExperts(
        w13=gate_up(experts.w13.transpose(1, 2)[..., :hidden]).contiguous(),
        w13_bias=gate_up(experts.w13_bias.squeeze(1)).contiguous(),
        w2=experts.w2.transpose(1, 2)[:, :hidden, :intermediate].contiguous(),
        w2_bias=experts.w2_bias.squeeze(1)[:, :hidden].contiguous(),
    )


_EXPERT_PARAMS = ("w13_weight", "w13_weight_bias", "w2_weight", "w2_weight_bias")


def _layer_experts(layer: torch.nn.Module) -> GmmExperts:
    return GmmExperts(*(getattr(layer, name).data for name in _EXPERT_PARAMS))


def _bind(layer: torch.nn.Module, experts: GmmExperts) -> None:
    # the Parameter objects stay, so their weight loaders and compiled graphs keep them
    for name, value in zip(
        _EXPERT_PARAMS, msgspec.structs.astuple(experts), strict=True
    ):
        old = getattr(layer, name).data
        copy_or_rebind_param(layer, name, value)
        if (
            getattr(layer, name).data.untyped_storage().data_ptr()
            != old.untyped_storage().data_ptr()
        ):
            old.untyped_storage().resize_(0)


def uses_bf16_gmm_layout(layer: torch.nn.Module) -> bool:
    """GPT-OSS's biased, interleaved experts; other bf16 MoE keeps core's TPU layout."""
    cfg = getattr(layer, "moe_runner_config", None)
    return getattr(cfg, "activation", None) == "swigluoai"


def prepare_bf16_gmm_experts(layer: torch.nn.Module) -> None:
    # a retried end_weight_update post-processes layers it already finished
    if getattr(layer, "bf16_gmm_layout_applied", False):
        return
    hidden, intermediate = layer.hidden_size, layer.intermediate_size_per_partition
    experts = to_gmm_layout(
        _layer_experts(layer),
        interleaved=layer.moe_runner_config.gate_up_interleaved,
        padded_intermediate=gmm_padded_intermediate(hidden, intermediate),
    )
    _bind(layer, experts)
    layer.bf16_gmm_layout_applied = True


def restore_bf16_gmm_experts(layer: torch.nn.Module) -> None:
    # a failed reload rolls back by restoring again, onto the checkpoint layout
    if not getattr(layer, "bf16_gmm_layout_applied", False):
        return
    experts = from_gmm_layout(
        _layer_experts(layer),
        hidden=layer.hidden_size,
        intermediate=layer.intermediate_size_per_partition,
        interleaved=layer.moe_runner_config.gate_up_interleaved,
    )
    _bind(layer, experts)
    layer.bf16_gmm_layout_applied = False
    if layer.w13_weight.device.type == "tpu":
        # Flush deferred torch_tpu copies/frees per layer (mirrors DefaultModelLoader.postprocess_weights)
        # so multi-layer reloads (e.g. 120B) do not stack old and new weights across layers in HBM.
        from sglang.srt.platforms import current_platform

        current_platform.synchronize()
