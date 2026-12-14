"""Compile policies the plugin attaches to core model classes.

Core model modules must not import ``sglang_tpu`` (the ratchet in
``tools/plugin/check_tpu_branches.py``), so a TPU compile boundary that core does
not declare itself with ``support_torch_compile`` is declared here instead.

``TpuGraphRunner`` calls :func:`annotate_core_compile_boundaries` right before it
discovers policies, and the vision runner factories (``vision_graph_runners``)
call it for the encoder's module when they build its runner. The model module is
loaded by then, so this only looks at modules already in ``sys.modules``: it
never imports a model module for a model that is not being served.
"""

import sys
from typing import Callable, NamedTuple

from sglang.srt.compilation.support_torch_compile import (
    CompilePolicy,
    get_torch_compile_policy,
    support_torch_compile,
)


class _CoreCompileBoundary(NamedTuple):
    module: str
    class_name: str
    # Imported lazily: the policy modules pull in TorchTPU.
    policy: Callable[[], type[CompilePolicy]]


def _qwen3_vl_vision_policy() -> type[CompilePolicy]:
    from sglang_tpu.graph_runner.vit_tpu_compile_runner import (
        Qwen3VLVisionTpuCompilePolicy,
    )

    return Qwen3VLVisionTpuCompilePolicy


def _kimi_k25_vision_policy() -> type[CompilePolicy]:
    from sglang_tpu.graph_runner.moonvit_tpu_compile_runner import (
        MoonVitTpuCompilePolicy,
    )

    return MoonVitTpuCompilePolicy


def _gemma4_vision_policy() -> type[CompilePolicy]:
    from sglang_tpu.graph_runner.gemma4_vision_tpu_compile_runner import (
        Gemma4VisionTpuCompilePolicy,
    )

    return Gemma4VisionTpuCompilePolicy


def _qwen3_vl_decoder_policy() -> type[CompilePolicy]:
    from sglang_tpu.compilation.decoder_compile_policy import (
        Qwen3VLDecoderTpuCompilePolicy,
    )

    return Qwen3VLDecoderTpuCompilePolicy


def _bailing_vl_decoder_policy() -> type[CompilePolicy]:
    from sglang_tpu.compilation.decoder_compile_policy import (
        BailingVLDecoderTpuCompilePolicy,
    )

    return BailingVLDecoderTpuCompilePolicy


def _deepseek_v4_decoder_policy() -> type[CompilePolicy]:
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        DeepseekV4DecoderTpuCompilePolicy,
    )

    return DeepseekV4DecoderTpuCompilePolicy


def _kimi_k3_vision_policy() -> type[CompilePolicy]:
    from sglang_tpu.graph_runner.kimi_k3_vit_tpu_compile_runner import (
        KimiK3VisionTpuCompilePolicy,
    )

    return KimiK3VisionTpuCompilePolicy


def _glm5_next_vision_policy() -> type[CompilePolicy]:
    from sglang_tpu.graph_runner.glm5_next_vit_tpu_compile_runner import (
        Glm5NextVisionTpuCompilePolicy,
    )

    return Glm5NextVisionTpuCompilePolicy


CORE_COMPILE_BOUNDARIES: tuple[_CoreCompileBoundary, ...] = (
    # Vision encoders whose block loop runs on the TPU runner the plugin
    # supplies through vision_graph_runner_registry (graph_runners); each
    # policy compiles that runner per padded patch bucket. Qwen3-VL's also
    # serves Qwen3.5, Qwen3-Omni and Bailing-VL, which build the same tower.
    _CoreCompileBoundary(
        module="sglang.srt.models.qwen3_vl",
        class_name="Qwen3VLMoeVisionModel",
        policy=_qwen3_vl_vision_policy,
    ),
    _CoreCompileBoundary(
        module="sglang.srt.models.kimi_k25",
        class_name="MoonViT3dEncoder",
        policy=_kimi_k25_vision_policy,
    ),
    _CoreCompileBoundary(
        module="sglang.srt.models.gemma4_vision",
        class_name="Gemma4VisionEncoder",
        policy=_gemma4_vision_policy,
    ),
    # The Qwen3-VL MoE decoder (Qwen3-VL-30B-A3B, 235B-A22B). qwen3_vl annotates
    # only the dense Qwen3LLMModel, and the vision tower's annotation (above)
    # alone suppresses TpuGraphRunner's whole-model fallback. Without
    # this entry the MoE decoder runs eager under --enable-torch-compile while
    # only the ViT compiles. Annotating Qwen3MoeLLMModel rather than its base
    # Qwen3MoeModel keeps the text-only Qwen3-MoE models on the fallback. Models
    # built on this class compile their decoder too: InternS1-Pro subclasses it,
    # and the Qwen3-Omni thinker uses it as-is.
    _CoreCompileBoundary(
        module="sglang.srt.models.qwen3_vl_moe",
        class_name="Qwen3MoeLLMModel",
        policy=_qwen3_vl_decoder_policy,
    ),
    # The Bailing/Ling-3 VL decoder. Same suppression by the vision tower's
    # class-level annotation; the VL-specific BailingMoeV3VLModel subclass
    # keeps the text-only BailingMoeV3ForCausalLM on the generic fallback.
    _CoreCompileBoundary(
        module="sglang.srt.models.bailing_mm_v3",
        class_name="BailingMoeV3VLModel",
        policy=_bailing_vl_decoder_policy,
    ),
    # DeepSeek-V4 and V4.1 share this class. The policy pads like the generic
    # whole-model fallback, then stages host Engram rows (Engram models) and,
    # under attention DP, the token embedding before attention planning.
    _CoreCompileBoundary(
        module="sglang.srt.models.deepseek_v4",
        class_name="DeepseekV4ForCausalLM",
        policy=_deepseek_v4_decoder_policy,
    ),
    # The DSpark draft bundled with V4/V4.1 embeds with the target's table, so it
    # needs the same DP embedding staging.
    _CoreCompileBoundary(
        module="sglang.srt.models.deepseek_v4_dspark",
        class_name="DeepseekV4ForCausalLMDSpark",
        policy=_deepseek_v4_decoder_policy,
    ),
    # Kimi-K3's vision encoder. Its layer loop runs on the TPU runner the
    # plugin attaches as graph_runners (sglang_tpu.hooks.kimi_k3_vision); this
    # compiles that runner per padded patch bucket. The language model carries
    # its own annotation, so this does not suppress the decoder's compile.
    _CoreCompileBoundary(
        module="sglang.srt.models.kimi_k3_vl",
        class_name="MoonViT3dEncoder",
        policy=_kimi_k3_vision_policy,
    ),
    # GLM-5.3-Flash's vision encoder. Its block loop and 2x2 patch merger run
    # on the TPU runner attached by sglang_tpu.hooks.glm5_next_vision. Unless
    # mm_config.language_model_only or --enable-dp-attention is set,
    # compile_glm5_next_decoder_only attaches _Glm5NextLanguageModel on
    # model.language_model with Glm5NextVLDecoderTpuCompilePolicy (covering
    # both standard multimodal and EPD language-only servers); under
    # --language-model-only it annotates the whole model with
    # Glm5NextDecoderTpuCompilePolicy, and under --enable-dp-attention both
    # boundaries decline, keeping TpuGraphRunner's whole-model fallback.
    _CoreCompileBoundary(
        module="sglang.srt.models.glm5_next",
        class_name="Glm5NextVisionModel",
        policy=_glm5_next_vision_policy,
    ),
)


def annotate_core_compile_boundaries(only_module: str | None = None) -> None:
    """Attach each boundary's policy to its class, if the class is loaded.

    A class that already carries a policy keeps it, so a boundary that core
    later annotates itself wins over this table. ``only_module`` limits this to
    the boundaries of one model module.
    """
    for boundary in CORE_COMPILE_BOUNDARIES:
        if only_module is not None and boundary.module != only_module:
            continue
        module = sys.modules.get(boundary.module)
        if module is None:
            continue
        cls = getattr(module, boundary.class_name)
        if get_torch_compile_policy(cls) is None:
            support_torch_compile(cls, policy=boundary.policy())
