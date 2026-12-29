# SPDX-License-Identifier: Apache-2.0
"""Online RL weight reload hooks for TPU FP8 linear and MoE quantization methods.

fp8_reload_hooks
  Why: An RL weight update runs restore_weights_before_loading -> load_weights ->
       process_weights_after_loading on a live engine. TPU FP8 post-processing
       transposes weights to K-major ([K, N], [E, K, N]) and swaps checkpoint scales
       for runtime ones, so the loaders cannot write a second load. Core's online
       --quantization fp8 MoE path also runs a host per-tensor loop instead of
       TPU channelwise quantization.
  How: Before post-processing, record each weight/scale's checkpoint shape. Since
       post-processing keeps every Parameter object (dropped scales are parked),
       restore gives those same objects, loaders included, their checkpoint shapes
       back. Online channelwise MoE post-processing runs rl.online_fp8_moe, or
       rl.online_fp4_moe with SGLANG_TPU_ONLINE_FP4_EXPERTS=1. Restored
       weights start as NaN, and postprocess_weights fails the reload if one stays
       unwritten.
  Upstream PR or issue: sgl-project/sglang-torchtpu#2431 (TPU online FP8 RL weight reload).
  Remove when: QuantizeMethodBase / Fp8LinearMethod / Fp8MoEMethod expose a
       platform weight-reload seam in shared core.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType


def record_fp8_linear_before_process(self, layer):
    from sglang_tpu.rl.fp8_reload_state import (
        LINEAR_RELOAD_PARAMS,
        queue_reload_sentinel_checks,
        record_reload_shapes,
    )

    queue_reload_sentinel_checks(layer)
    record_reload_shapes(layer, LINEAR_RELOAD_PARAMS)
    return None


def check_reload_complete_around_postprocess(original_fn, *args, **kwargs):
    from sglang_tpu.rl.fp8_reload_state import (
        discard_reload_sentinel_checks,
        raise_if_reload_left_sentinels,
    )

    discard_reload_sentinel_checks()
    result = original_fn(*args, **kwargs)
    raise_if_reload_left_sentinels()
    return result


_UNSUPPORTED_RELOAD = (
    "TPU FP8 online weight reload supports block-FP8 checkpoints and online "
    "--quantization fp8 only; core post-processing for {} rebinds parameters that "
    "direct_compile has already captured, so a reload would serve stale weights."
)


def restore_fp8_linear_before_load(result, self, layer):
    from sglang_tpu.rl.fp8_reload_state import restore_reload_params

    if self.use_mxfp8 or (self.is_checkpoint_fp8_serialized and not self.block_quant):
        raise NotImplementedError(
            _UNSUPPORTED_RELOAD.format("per-tensor or MXFP8 linear layers")
        )
    restore_reload_params(layer)
    return result


def _is_online_channelwise_moe(method) -> bool:
    from sglang_tpu.fp8_moe import _get_tpu_fp8_runtime

    return (
        not method.block_quant
        and not method.quant_config.is_checkpoint_fp8_serialized
        and not method.use_mxfp8
        and not method.is_fp4_expert
        and _get_tpu_fp8_runtime() == "channelwise"
    )


def restore_fp8_moe_before_load(result, self, layer):
    from sglang_tpu.rl.fp8_reload_state import restore_reload_params

    is_fp8_expert = not self.is_fp4_expert and not self.use_mxfp8
    if is_fp8_expert and not self.block_quant and not _is_online_channelwise_moe(self):
        raise NotImplementedError(
            _UNSUPPORTED_RELOAD.format("per-tensor or non-channelwise MoE layers")
        )
    restore_reload_params(layer)
    return result


def process_fp8_moe_after_load(original_fn, self, layer):
    from sglang_tpu.rl.fp8_reload_state import (
        MOE_RELOAD_PARAMS,
        queue_reload_sentinel_checks,
        record_reload_shapes,
    )
    from sglang_tpu.rl.online_fp4_moe import (
        online_fp4_experts_enabled,
        prepare_tpu_online_fp4_moe_weights,
        refuse_online_fp4_experts,
    )
    from sglang_tpu.rl.online_fp8_moe import (
        finalize_tpu_fp8_moe_after_loading,
        prepare_tpu_online_fp8_moe_weights,
    )

    queue_reload_sentinel_checks(layer)
    if not self.is_fp4_expert and not self.use_mxfp8:
        record_reload_shapes(layer, MOE_RELOAD_PARAMS)
    fp4_experts = online_fp4_experts_enabled()
    if _is_online_channelwise_moe(self):
        if fp4_experts:
            prepare_tpu_online_fp4_moe_weights(layer)
        else:
            prepare_tpu_online_fp8_moe_weights(layer)
        finalize_tpu_fp8_moe_after_loading(self, layer, fp4_experts=fp4_experts)
        return None
    if fp4_experts:
        refuse_online_fp4_experts(
            "a block-FP8, FP8-serialized, MXFP8 or FP4-checkpoint MoE layer"
        )
    return original_fn(self, layer)


def hook_specs() -> list[tuple]:
    return [
        (
            # TPU builds this replacement; its block and online FP8 paths skip the base method.
            "sglang_tpu.quantization.dense_fp8.TpuDenseFp8LinearMethod.process_weights_after_loading",
            record_fp8_linear_before_process,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.restore_weights_before_loading",
            restore_fp8_linear_before_load,
            HookType.AFTER,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8MoEMethod.restore_weights_before_loading",
            restore_fp8_moe_before_load,
            HookType.AFTER,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8MoEMethod.process_weights_after_loading",
            process_fp8_moe_after_load,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            check_reload_complete_around_postprocess,
            HookType.AROUND,
        ),
    ]
