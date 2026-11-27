# SPDX-License-Identifier: Apache-2.0
"""HookRegistry entries of the diffusion TPU platform (the
``sglang.multimodal_gen.plugins`` entry point).

Every hook is tracked debt; its Why / How / Upstream PR or issue / Remove when
header sits with its implementation. ``apply_plugin_hooks`` resolves each
target explicitly; a target of this package that does not resolve fails
startup (``_require_hooks_applied``).
"""

from __future__ import annotations

from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry, HookType

_WAN_DIT = "sglang.multimodal_gen.runtime.models.dits.wanvideo.WanTransformer3DModel"
# (target, function of wan_megakernel/hook.py, hook type): the Wan2.2 DiT
# megakernel, with SGLANG_TPU_ENABLE_WAN_MEGAKERNEL.
WAN_MEGAKERNEL_HOOKS = [
    (f"{_WAN_DIT}.post_load_weights", "pack_after_load", HookType.AFTER),
    (f"{_WAN_DIT}.forward", "run_forward", HookType.AROUND),
    (
        f"{_WAN_DIT}.validate_weight_update_source",
        "refuse_weight_updates",
        HookType.BEFORE,
    ),
    (f"{_WAN_DIT}.validate_lora_layers", "refuse_lora_layers", HookType.BEFORE),
    (
        "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline.LoRAPipeline._reject_lora_on_packed_weights",
        "refuse_lora_on_packed_dit",
        HookType.BEFORE,
    ),
    (
        "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising.DenoisingStage._maybe_enable_cache_dit",
        "refuse_cache_dit",
        HookType.BEFORE,
    ),
]


def _wan_megakernel(name: str):
    """``wan_megakernel.hook.<name>``, imported at its first call: only a worker
    that runs the hooks loads the megakernel package."""

    def call(*args, **kwargs):
        from sglang_tpu.multimodal_gen.wan_megakernel import hook

        return getattr(hook, name)(*args, **kwargs)

    return call


def register() -> None:
    """Register the hooks of the options this process's environment sets."""
    from sglang_tpu.envs import envs

    if envs.SGLANG_TPU_ENABLE_WAN_MEGAKERNEL.get():
        for target, name, hook_type in WAN_MEGAKERNEL_HOOKS:
            HookRegistry.register(target, _wan_megakernel(name), hook_type)


def require_wan_megakernel_hooks() -> None:
    """Raise unless every Wan megakernel hook is applied: without them, as in an
    install that predates this entry point, the blocks would run in torch."""
    missing = [
        target
        for target, _, _ in WAN_MEGAKERNEL_HOOKS
        if target not in HookRegistry._patched
    ]
    if missing:
        raise RuntimeError(
            "SGLANG_TPU_ENABLE_WAN_MEGAKERNEL is set, but the Wan megakernel hooks "
            f"are not applied on {', '.join(missing)}. The tpu_oot_hooks entry "
            "point of sglang.multimodal_gen.plugins registers them: reinstall "
            "sglang-tpu (pip install --no-deps -e .) and keep tpu_oot_hooks in "
            "SGLANG_PLUGINS when it is set."
        )
