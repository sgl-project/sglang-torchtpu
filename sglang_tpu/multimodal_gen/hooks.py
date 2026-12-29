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

# (target, function of minimax_h3/megakernel/hook.py, hook type): the MiniMax H3 DiT
# megakernel, with SGLANG_TPU_ENABLE_H3_MEGAKERNEL.
H3_MEGAKERNEL_HOOKS = [
    (
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel.post_load_weights",
        "pack_after_load",
        HookType.AFTER,
    ),
    (
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._validate_ulysses_heads",
        "allow_padded_heads",
        HookType.AROUND,
    ),
    (
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel.validate_weight_update_source",
        "refuse_weight_updates",
        HookType.BEFORE,
    ),
    (
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel.validate_lora_layers",
        "refuse_lora_layers",
        HookType.BEFORE,
    ),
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
    (
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising.MiniMaxH3DenoisingStage._run_full_loop",
        "run_request",
        HookType.AROUND,
    ),
    (
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising.MiniMaxH3DenoisingStage._run_image_loop",
        "run_request",
        HookType.AROUND,
    ),
    (
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence.minimax_h3_padded_seq_len",
        "pad_to_kernel_rows",
        HookType.AROUND,
    ),
]

# (target, function of minimax_h3/vae_opt.py, hook type) with the fused ViT blocks
# (SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS): the room an H3 decode leaves for weight splits.
H3_VAE_HOOKS = [
    (
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding.MiniMaxH3DecodingStage.forward",
        "note_stage_room_after",
        HookType.AROUND,
    ),
]

# (target, function of minimax_h3/image_vae.py, hook type) with parallel image
# VAE tiled encode (SGLANG_TPU_ENABLE_H3_IMAGE_VAE_PARALLEL_ENCODE): scopes
# parallel_tiling=True to the visual encoding stage on "lossless" requests so
# every replica rank enters tiled_encode together.
H3_IMAGE_VAE_ENCODE_HOOKS = [
    (
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.visual_encoding.MiniMaxH3VisualEncodingStage.forward",
        "parallel_encode_stage",
        HookType.AROUND,
    ),
]

_WAN_DIT = "sglang.multimodal_gen.runtime.models.dits.wanvideo.WanTransformer3DModel"
# (target, function of wan/megakernel/hook.py, hook type): the Wan2.2 DiT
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
        "refuse_step_caching",
        HookType.BEFORE,
    ),
]


def _h3_megakernel(name: str):
    """``minimax_h3.megakernel.hook.<name>``, imported at its first call: only a worker
    that runs the hooks loads the megakernel package."""

    def call(*args, **kwargs):
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import hook

        return getattr(hook, name)(*args, **kwargs)

    # Tracebacks and HookRegistry's logs name the hook, not "call".
    call.__name__ = call.__qualname__ = f"minimax_h3.megakernel.hook.{name}"
    return call


def _wan_megakernel(name: str):
    """``wan.megakernel.hook.<name>``, imported at its first call: only a worker
    that runs the hooks loads the megakernel package."""

    def call(*args, **kwargs):
        from sglang_tpu.multimodal_gen.wan.megakernel import hook

        return getattr(hook, name)(*args, **kwargs)

    # Tracebacks and HookRegistry's logs name the hook, not "call".
    call.__name__ = call.__qualname__ = f"wan.megakernel.hook.{name}"
    return call


def register() -> None:
    """Register the hooks of the options this process's environment sets."""
    from sglang_tpu.envs import envs

    if envs.SGLANG_TPU_ENABLE_H3_MEGAKERNEL.get():
        for target, name, hook_type in H3_MEGAKERNEL_HOOKS:
            HookRegistry.register(target, _h3_megakernel(name), hook_type)
    if envs.SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS.get():
        from sglang_tpu.multimodal_gen.minimax_h3 import vae_opt

        for target, name, hook_type in H3_VAE_HOOKS:
            HookRegistry.register(target, getattr(vae_opt, name), hook_type)
    if envs.SGLANG_TPU_ENABLE_H3_IMAGE_VAE_PARALLEL_ENCODE.get():
        from sglang_tpu.multimodal_gen.minimax_h3 import image_vae

        for target, name, hook_type in H3_IMAGE_VAE_ENCODE_HOOKS:
            HookRegistry.register(target, getattr(image_vae, name), hook_type)
    if envs.SGLANG_TPU_ENABLE_WAN_MEGAKERNEL.get():
        for target, name, hook_type in WAN_MEGAKERNEL_HOOKS:
            HookRegistry.register(target, _wan_megakernel(name), hook_type)


def require_h3_megakernel_hooks() -> None:
    """Raise unless every H3 megakernel hook is applied: without them, as in an
    install that predates this entry point, the blocks would run in torch."""
    missing = [
        target
        for target, _, _ in H3_MEGAKERNEL_HOOKS
        if target not in HookRegistry._patched
    ]
    if missing:
        raise RuntimeError(
            "SGLANG_TPU_ENABLE_H3_MEGAKERNEL is set, but the MiniMax H3 "
            f"megakernel hooks are not applied on {', '.join(missing)}. The "
            "tpu_oot_hooks entry point of sglang.multimodal_gen.plugins registers "
            "them: reinstall sglang-tpu (pip install --no-deps -e .) and keep "
            "tpu_oot_hooks in SGLANG_PLUGINS when it is set."
        )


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
