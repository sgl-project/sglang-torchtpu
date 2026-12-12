# SPDX-License-Identifier: Apache-2.0
"""GPT-OSS bf16 experts in the gmm_v2 layout, and back before a weight reload.

Why: core's TPU branch of UnquantizedFusedMoEMethod pads only the intermediate
     size and only when the experts have no bias, and never splits gpt-oss's
     interleaved gate/up, so the bf16 gpt-oss checkpoint (hidden 2880, biased)
     cannot load. Its MXFP4 checkpoint already gets the right layout after
     dequantization; the bf16 one needs the same, plus the inverse for RL
     weight reloads.
How: AROUND UnquantizedFusedMoEMethod.process_weights_after_loading and
     .restore_weights_before_loading: a gpt-oss (swigluoai) layer takes
     sglang_tpu.rl.bf16_gmm_layout; every other layer takes the original.
     AFTER .create_weights records that no layer holds the gmm layout yet.
Upstream PR or issue: not filed.
Remove when: UnquantizedFusedMoEMethod's weight post-processing and restore
     dispatch to the platform.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType

_UNQUANT_MOE = "sglang.srt.layers.quantization.unquant.UnquantizedFusedMoEMethod"


def init_layout_state(result, self, layer, *args, **kwargs):
    layer.bf16_gmm_layout_applied = False


def process_after_load(original_fn, self, layer):
    from sglang_tpu.rl.bf16_gmm_layout import (
        prepare_bf16_gmm_experts,
        uses_bf16_gmm_layout,
    )

    if not uses_bf16_gmm_layout(layer):
        return original_fn(self, layer)
    prepare_bf16_gmm_experts(layer)
    return None


def restore_before_load(original_fn, self, layer):
    from sglang_tpu.rl.bf16_gmm_layout import (
        restore_bf16_gmm_experts,
        uses_bf16_gmm_layout,
    )

    if not uses_bf16_gmm_layout(layer):
        return original_fn(self, layer)
    restore_bf16_gmm_experts(layer)
    return None


def hook_specs() -> list[tuple]:
    return [
        (f"{_UNQUANT_MOE}.create_weights", init_layout_state, HookType.AFTER),
        (
            f"{_UNQUANT_MOE}.process_weights_after_loading",
            process_after_load,
            HookType.AROUND,
        ),
        (
            f"{_UNQUANT_MOE}.restore_weights_before_loading",
            restore_before_load,
            HookType.AROUND,
        ),
    ]
