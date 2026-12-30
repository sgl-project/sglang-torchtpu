# SPDX-License-Identifier: Apache-2.0
"""Load BF16 GPT-OSS experts on the owning EP rank.

Why: The loader expects local experts and may zero `down_proj_bias` in place.
How: Wrap GptOssForCausalLM._load_normal_weights (AROUND) to slice full tensors,
     pass through local shards and give nonzero MoE TP ranks a private zero bias.
Upstream PR or issue: None in sgl-project/sglang yet.
Remove when: The loader handles EP sharding without mutating checkpoint tensors.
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
