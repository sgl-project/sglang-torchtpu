# SPDX-License-Identifier: Apache-2.0
"""TPU compile boundaries on the language model a core multimodal wrapper owns.

hook_specs (one AFTER hook per entry of CORE_INSTANCE_COMPILE_BOUNDARIES, spelled out)
  Why: KimiK25ForConditionalGeneration, KimiK3ForConditionalGeneration and
       Gemma4ForConditionalGeneration compile their language_model (with its
       logits processor) under a VL decoder policy, while the text-only models
       that share the language model's class keep TpuGraphRunner's generic
       fallback. The policy is per instance, so a class-level entry in
       CORE_COMPILE_BOUNDARIES cannot express it, and core cannot import the
       policies (sglang_tpu).
  How: AFTER <wrapper>.__init__ annotates the instance's language_model with the
       entry's policy (sglang_tpu.compilation.core_compile_annotations), so
       subclasses that run that __init__ get it and ones that bypass it
       (Gemma4UnifiedForConditionalGeneration) do not. Kimi-K3's policy getter
       first rejects the setups that policy cannot serve, before the weight
       load.
  Upstream PR or issue: none; support_torch_compile is fork-only.
  Remove when: these wrappers declare their TPU compile boundary through a
       platform seam, or the plugin owns their compile policies another way.
"""

from __future__ import annotations

from typing import Any, Callable

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.compilation.core_compile_annotations import (
    CORE_INSTANCE_COMPILE_BOUNDARIES,
    CoreInstanceCompileBoundary,
    annotate_instance_compile_boundary,
)


def _annotate_after_init(boundary: CoreInstanceCompileBoundary) -> Callable:
    def annotate(result: None, owner: Any, *args, **kwargs) -> None:
        annotate_instance_compile_boundary(boundary, owner)

    annotate.__qualname__ = (
        f"annotate_after_init[{boundary.class_name}.{boundary.attribute}]"
    )
    return annotate


def _after_init(module: str, class_name: str) -> Callable:
    for boundary in CORE_INSTANCE_COMPILE_BOUNDARIES:
        if (boundary.module, boundary.class_name) == (module, class_name):
            return _annotate_after_init(boundary)
    raise KeyError(
        f"no CORE_INSTANCE_COMPILE_BOUNDARIES entry for {module}.{class_name}"
    )


def hook_specs() -> list[tuple[str, Callable, HookType]]:
    # Targets are spelled out (not derived from the table) so the static hook
    # inventory (tools/plugin/inventory.py) counts each one.
    specs = [
        (
            "sglang.srt.models.kimi_k25.KimiK25ForConditionalGeneration.__init__",
            _after_init(
                "sglang.srt.models.kimi_k25", "KimiK25ForConditionalGeneration"
            ),
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.kimi_k3.KimiK3ForConditionalGeneration.__init__",
            _after_init("sglang.srt.models.kimi_k3", "KimiK3ForConditionalGeneration"),
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.gemma4_mm.Gemma4ForConditionalGeneration.__init__",
            _after_init(
                "sglang.srt.models.gemma4_mm", "Gemma4ForConditionalGeneration"
            ),
            HookType.AFTER,
        ),
    ]
    if len(specs) != len(CORE_INSTANCE_COMPILE_BOUNDARIES):
        raise RuntimeError(
            "compile_boundaries.hook_specs must list every "
            "CORE_INSTANCE_COMPILE_BOUNDARIES entry"
        )
    return specs
