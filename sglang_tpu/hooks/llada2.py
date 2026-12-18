# SPDX-License-Identifier: Apache-2.0
"""LLaDA2 MoE hooks.

llada2_moe_apply_routed_scaling:
  Why: TPU MoE runners never apply routed_scaling_factor, and LLaDA2 only folds
       it into TopK on NPU, so LLaDA2.1 routed experts ran 2.5x too small.
  How: AFTER LLaDA2MoeSparseMoeBlock.__init__: fold the factor into TopK, as NPU does.
  Upstream PR or issue: none (TPU MoE runner parity for LLaDA2).
  Remove when: upstream ``LLaDA2MoeSparseMoeBlock`` folds or applies
       ``routed_scaling_factor`` on TPU (or TPU MoE runners apply it uniformly).
"""

from __future__ import annotations


def llada2_moe_apply_routed_scaling(result, moe, *args, **kwargs):
    if (
        moe.routed_scaling_factor not in (None, 1.0)
        and not moe.experts.should_fuse_routed_scaling_factor_in_topk
    ):
        moe.topk.topk_config.apply_routed_scaling_factor_on_output = True
        # Tells TPU kernels that read this flag (fused_moe_decode) not to scale again.
        moe.experts.should_fuse_routed_scaling_factor_in_topk = True
    return result


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.models.llada2.LLaDA2MoeSparseMoeBlock.__init__",
            llada2_moe_apply_routed_scaling,
            HookType.AFTER,
        ),
    ]
