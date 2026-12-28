# SPDX-License-Identifier: Apache-2.0
"""The TPU compile runners this package supplies to core vision encoders.

``register_vision_graph_runners`` runs from ``TpuSRTPlatform.init_backend()``,
before any model is built. Each factory also applies the plugin's compile
boundaries (``core_compile_annotations``) of the encoder's model module when it
builds the runner: the EPD encode server installs vision policies without going
through TpuGraphRunner, so the encoder class must carry its policy by then.
"""

from __future__ import annotations

from typing import Any

import torch

_TPU = "tpu"


def register_vision_graph_runners() -> None:
    from sglang.srt.multimodal.vision_graph_runner_registry import (
        register_vision_graph_runner,
    )

    register_vision_graph_runner("qwen3_vl", _TPU, _qwen3_vl_runner)
    register_vision_graph_runner("kimi_k25", _TPU, _kimi_k25_runner)
    register_vision_graph_runner("gemma4_vision", _TPU, _gemma4_vision_runner)


def _annotate_compile_boundaries(model_module: str) -> None:
    from sglang_tpu.compilation.core_compile_annotations import (
        annotate_core_compile_boundaries,
    )

    annotate_core_compile_boundaries(only_module=model_module)


def _qwen3_vl_runner(encoder: torch.nn.Module) -> Any:
    from sglang_tpu.graph_runner.vit_tpu_compile_runner import ViTTpuCompileRunner

    _annotate_compile_boundaries("sglang.srt.models.qwen3_vl")
    return ViTTpuCompileRunner(encoder)


def _kimi_k25_runner(encoder: torch.nn.Module) -> Any:
    from sglang_tpu.graph_runner.moonvit_tpu_compile_runner import (
        MoonVitTpuCompileRunner,
    )

    _annotate_compile_boundaries("sglang.srt.models.kimi_k25")
    runner = MoonVitTpuCompileRunner(encoder)
    # Without segment-id attention nothing would mask the padded bucket.
    return runner if runner.supports_segment_ids else None


def _gemma4_vision_runner(encoder: torch.nn.Module) -> Any:
    from sglang_tpu.graph_runner.gemma4_vision_tpu_compile_runner import (
        Gemma4VisionTpuCompileRunner,
    )

    _annotate_compile_boundaries("sglang.srt.models.gemma4_vision")
    return Gemma4VisionTpuCompileRunner(encoder)
