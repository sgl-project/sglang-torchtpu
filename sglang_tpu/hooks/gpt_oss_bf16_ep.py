# SPDX-License-Identifier: Apache-2.0
"""EP dim-0 slicing for BF16 GPT-OSS expert weights and biases on TPU.

Why: GptOssForCausalLM._load_normal_weights passes full (num_experts, ...) BF16
     expert weights and biases directly into FusedMoE.weight_loader_fused without
     slicing dim 0 for moe_ep_size > 1 (unlike _load_mxfp4_experts_weights), and
     mutates down_proj_bias in place with .zero_() on moe_tp_rank != 0.
How: AROUND sglang.srt.models.gpt_oss.GptOssForCausalLM._load_normal_weights:
     slice full (num_experts, ...) expert tensors to this rank's EP shard while
     passing already-EP-local reload slices (e.g. from tpu-sync / ICI) through
     unchanged, and pass a fresh zeros_like buffer for down_proj_bias when
     moe_tp_rank != 0.
Upstream PR or issue: not filed.
Remove when: GptOssForCausalLM._load_normal_weights handles EP dim-0 slicing and
     non-mutating w2_weight_bias zeroing upstream.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

import torch

from sglang.srt.plugins.hook_registry import HookType

_GPT_OSS_NORMAL_LOAD = (
    "sglang.srt.models.gpt_oss.GptOssForCausalLM._load_normal_weights"
)
_EXPERT_TENSOR_RE = re.compile(r"\.experts\.(gate_up_proj|down_proj)(_bias)?$")


def _iter_ep_sliced(
    model: torch.nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
) -> Iterator[tuple[str, torch.Tensor]]:
    for name, tensor in weights:
        if _EXPERT_TENSOR_RE.search(name):
            try:
                experts = model.get_submodule(name.rsplit(".", 1)[0])
            except AttributeError:
                experts = None
            if experts is not None:
                if experts.num_local_experts < experts.num_experts:
                    if tensor.shape[0] == experts.num_experts:
                        ep_start = (
                            experts._expert_storage_rank * experts.num_local_experts
                        )
                        tensor = tensor[ep_start : ep_start + experts.num_local_experts]
                    elif tensor.shape[0] != experts.num_local_experts:
                        raise NotImplementedError(
                            "BF16 GPT-OSS EP loading does not support redundant experts "
                            f"({name}: checkpoint has {tensor.shape[0]} experts, "
                            f"layer expects {experts.num_experts} total / "
                            f"{experts.num_local_experts} local)"
                        )
                if name.endswith(".down_proj_bias") and experts.moe_tp_rank != 0:
                    tensor = torch.zeros_like(tensor)
        yield name, tensor


def slice_bf16_experts_for_ep(original_fn, self, weights, *args, **kwargs):
    return original_fn(self, _iter_ep_sliced(self, weights), *args, **kwargs)


def hook_specs() -> list[tuple]:
    return [
        (_GPT_OSS_NORMAL_LOAD, slice_bf16_experts_for_ep, HookType.AROUND),
    ]
