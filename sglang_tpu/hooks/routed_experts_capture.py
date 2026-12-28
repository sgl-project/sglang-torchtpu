# SPDX-License-Identifier: Apache-2.0
"""Trace the routed-experts capture writes on every rank.

Why: core gives only the io rank a device cache, so TPU ranks compile different
     programs and warmup hangs at TP>1 with --enable-return-routed-experts.
How: every rank gets a device cache; ranks without a host cache skip the
     readback unless pipelined.
Upstream PR or issue: not filed.
Remove when: core lets the platform choose where the device cache lives.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

# Distinct from valid expert IDs (>= 0) and the bucket-padding sentinel (-1).
UNCAPTURED_EXPERT_ID: int = -2

TPU_MEGAKERNEL_ENVS: tuple[str, ...] = (
    "SGLANG_TPU_MUSE_MEGAKERNEL",
    "SGLANG_TPU_GLM_FLASH_MEGAKERNEL",
    "SGLANG_TPU_ENABLE_K3_DECODE_MEGAKERNEL",
)


def device_cache_on_every_rank(*args, **kwargs):
    return args, {**kwargs, "allocate_device_cache": True}


def skip_readback_without_host_cache(original, capturer, *args, **kwargs):
    if not capturer.has_host_cache and not capturer.is_pipelined:
        return None
    return original(capturer, *args, **kwargs)


def is_routed_experts_capture_requested() -> bool:
    """Return whether routed-experts capture is active or configured."""
    from sglang.srt.runtime_context import get_context, get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    if get_global_experts_capturer() is not None:
        return True
    if get_context().is_config_namespace_published("exec"):
        return bool(get_exec().features.enable_return_routed_experts)
    return False


def reject_megakernel_with_routed_experts(
    env_names: Sequence[str] = TPU_MEGAKERNEL_ENVS,
) -> None:
    """Raise ValueError when any listed TPU megakernel env var is enabled."""
    from sglang_tpu.envs import envs as tpu_envs

    enabled = [name for name in env_names if getattr(tpu_envs, name).get()]
    if enabled:
        names = ", ".join(enabled)
        raise ValueError(
            f"TPU megakernel ({names}) cannot be used with "
            "--enable-return-routed-experts: megakernels bypass per-layer MoE "
            "routing capture. Disable the megakernel for routing replay."
        )


def expected_routed_moe_layers(
    model: Any, stage_start_layer: int, stage_end_layer: int
) -> frozenset[int]:
    """Return global layer IDs in ``[stage_start_layer, stage_end_layer)`` that
    must write routed expert IDs to the capturer."""
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.hash_topk import HashTopK
    from sglang.srt.layers.moe.topk import TopK

    # HashTopK layers (e.g. DeepSeek-V4) route deterministically from token IDs
    # and never capture into RoutedExpertsCapturer.
    hash_routed_experts = {
        id(m.experts)
        for m in model.modules()
        if isinstance(getattr(m, "topk", None), HashTopK)
        and getattr(m, "experts", None) is not None
    }
    expected: set[int] = set()
    for m in model.modules():
        if isinstance(m, FusedMoE) and id(m) not in hash_routed_experts:
            layer_id = getattr(m, "layer_id", None)
        elif isinstance(m, TopK) and getattr(
            getattr(m, "topk_config", None), "allow_routed_experts_capture", False
        ):
            layer_id = getattr(m, "layer_id", None)
        else:
            continue
        if layer_id is not None and stage_start_layer <= layer_id < stage_end_layer:
            expected.add(layer_id)
    return frozenset(expected)


def seed_routed_experts_sentinel(capturer: Any) -> None:
    """Fill the capturer's device buffer with ``UNCAPTURED_EXPERT_ID`` before a
    warmup phase so untouched layers are distinguishable from expert ID 0."""
    capturer.device_cache.buffer.fill_(UNCAPTURED_EXPERT_ID)


def verify_routed_experts_captured(capturer: Any, *, model: Any, phase: str) -> None:
    """Verify every expected routed MoE layer wrote row 0 during ``phase``,
    then reset the device buffer back to 0 for serving."""
    expected = expected_routed_moe_layers(
        model, capturer.stage_start_layer, capturer.stage_end_layer
    )
    try:
        if not expected:
            return
        row0 = capturer.device_cache.buffer[0, :, : capturer.topk_size].cpu()
        missing = sorted(
            layer_id
            for layer_id in expected
            if bool((row0[layer_id] == UNCAPTURED_EXPERT_ID).any())
        )
        if missing:
            raise RuntimeError(
                f"{type(model).__name__} missed routed-experts capture during "
                f"warmup phase {phase!r}: missing layers {missing} "
                f"(expected {len(expected)} routed MoE layers). Every routed MoE "
                "layer must write its topk_ids into get_global_experts_capturer() "
                "when --enable-return-routed-experts is enabled; check custom MoE "
                "routers bypassing TopK or megakernel/fused-EP hooks skipping MoE "
                "layers."
            )
    finally:
        capturer.device_cache.buffer.zero_()
