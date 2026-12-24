"""Compile policies the plugin attaches to core model classes.

Core model modules must not import ``sglang_tpu`` (the ratchet in
``tools/plugin/check_tpu_branches.py``), so a TPU compile boundary that core does
not declare itself with ``support_torch_compile`` is declared here instead: a
class in ``CORE_COMPILE_BOUNDARIES``, or a submodule of each instance of a class
in ``CORE_INSTANCE_COMPILE_BOUNDARIES``.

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


def _kimi_k3_vl_decoder_policy() -> type[CompilePolicy]:
    from sglang.srt.runtime_context import get_exec, get_parallel

    graph = get_exec().graph
    if graph.enable_torch_compile and (
        graph.tpu_compile_tracer == "direct" or get_parallel().pp_size > 1
    ):
        # Fail before the weight load: the shared VL policy has no later-stage
        # warmup and no input_ids-only direct-tracer key.
        raise ValueError(
            "Kimi-K3's multimodal model does not support pipeline "
            "parallelism or --tpu-compile-tracer direct with "
            "--enable-torch-compile on TPU yet."
        )
    from sglang_tpu.compilation.decoder_compile_policy import (
        KimiK3VLDecoderTpuCompilePolicy,
    )

    return KimiK3VLDecoderTpuCompilePolicy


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


def _glm_loop_decoder_policy() -> type[CompilePolicy]:
    from sglang_tpu.compilation.glm_loop_compile_policy import (
        GlmLoopDecoderTpuCompilePolicy,
    )

    return GlmLoopDecoderTpuCompilePolicy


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
    # The Qwen3-VL dense decoder.
    _CoreCompileBoundary(
        module="sglang.srt.models.qwen3_vl",
        class_name="Qwen3LLMModel",
        policy=_qwen3_vl_decoder_policy,
    ),
    # The Qwen3.5 decoder. Both serving paths hold this same module --
    # Qwen3_5TextForCausalLM as `self.model`, the multimodal wrapper as
    # `language_model_cls` -- so annotating it makes both compile, and
    # Qwen3_5MoeForCausalLM inherits it. Without it the decoder runs eager on
    # both entries even with --enable-torch-compile. The VL policy only diverges
    # from the plain decoder policy when the owner exposes the VL input_embeds
    # path (`_uses_input_embeds`), so it is correct for both.
    _CoreCompileBoundary(
        module="sglang.srt.models.qwen3_5",
        class_name="Qwen3_5ForCausalLM",
        policy=_qwen3_vl_decoder_policy,
    ),
    # The Qwen3-VL MoE decoder (Qwen3-VL-30B-A3B, 235B-A22B). The dense entry
    # above covers only Qwen3LLMModel, and the vision tower's annotation (above)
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
    # GLM LoopLM and its MTP draft. Their absorbed MLA tensors are plain attributes
    # that the direct tracer must take as inputs; the generic fallback lists none.
    # With the vision tower built, the policy embeds EXTEND batches (image rows
    # merged) outside this boundary; the tower compiles under its own entry below.
    _CoreCompileBoundary(
        module="sglang.srt.models.glm_loop",
        class_name="GlmLoopForConditionalGeneration",
        policy=_glm_loop_decoder_policy,
    ),
    _CoreCompileBoundary(
        module="sglang.srt.models.glm_loop_nextn",
        class_name="GlmLoopForConditionalGenerationNextN",
        policy=_glm_loop_decoder_policy,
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


class CoreInstanceCompileBoundary(NamedTuple):
    module: str
    class_name: str
    # The boundary is this submodule of each instance, not a class: the text-only
    # models that share its class keep TpuGraphRunner's generic fallback.
    attribute: str
    policy: Callable[[], type[CompilePolicy]]


CORE_INSTANCE_COMPILE_BOUNDARIES: tuple[CoreInstanceCompileBoundary, ...] = (
    # Compile the language model with its logits processor: eager logits
    # collectives deadlock under DP attention. Vision and embed merge stay eager.
    CoreInstanceCompileBoundary(
        module="sglang.srt.models.kimi_k25",
        class_name="KimiK25ForConditionalGeneration",
        attribute="language_model",
        policy=_qwen3_vl_decoder_policy,
    ),
    # Compile the language model with its logits processor; the vision tower
    # and the multimodal embed merge stay eager. The text-only entry
    # (KimiK3LinearForCausalLM) keeps the generic decoder policy.
    CoreInstanceCompileBoundary(
        module="sglang.srt.models.kimi_k3",
        class_name="KimiK3ForConditionalGeneration",
        attribute="language_model",
        policy=_kimi_k3_vl_decoder_policy,
    ),
    CoreInstanceCompileBoundary(
        module="sglang.srt.models.gemma4_mm",
        class_name="Gemma4ForConditionalGeneration",
        attribute="language_model",
        policy=_qwen3_vl_decoder_policy,
    ),
)


def declares_core_compile_boundary(cls: type) -> bool:
    """Whether this table lists ``cls`` itself; a subclass of a listed class does
    not count."""
    return any(
        boundary.module == cls.__module__ and boundary.class_name == cls.__name__
        for boundary in CORE_COMPILE_BOUNDARIES
    )


def annotate_instance_compile_boundary(
    boundary: CoreInstanceCompileBoundary, owner: object
) -> None:
    """Attach the boundary's policy to ``owner``'s submodule, unless it has none.

    Runs right after the owner class's ``__init__`` (sglang_tpu.hooks.
    compile_boundaries). The instance's policy overrides any its class carries.
    """
    submodule = getattr(owner, boundary.attribute)
    if submodule is not None:
        support_torch_compile(submodule, policy=boundary.policy())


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
