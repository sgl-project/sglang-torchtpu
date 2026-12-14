# SPDX-License-Identifier: Apache-2.0
"""TPU compile boundaries on the language model a core multimodal wrapper owns.

hook_specs (one AFTER hook per entry of CORE_INSTANCE_COMPILE_BOUNDARIES)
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


def hook_specs() -> list[tuple[str, Callable, HookType]]:
    return [
        (
            f"{boundary.module}.{boundary.class_name}.__init__",
            _annotate_after_init(boundary),
            HookType.AFTER,
        )
        for boundary in CORE_INSTANCE_COMPILE_BOUNDARIES
    ]
