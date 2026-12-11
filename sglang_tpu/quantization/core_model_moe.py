# SPDX-License-Identifier: Apache-2.0
"""TPU replacements for core models' own subclasses of a replaced MoE method.

Core builds such a subclass by exact type, so the replacement of its in-tree base
never reaches it. Each replacement here puts the model's overrides on top of the
TPU method, which keeps the layout and apply path the subclass had on TPU.
"""

from sglang.srt.models.beam import BeamUnquantizedFusedMoEMethod
from sglang_tpu.quantization.moe import TpuUnquantizedFusedMoEMethod


class TpuBeamUnquantizedFusedMoEMethod(
    BeamUnquantizedFusedMoEMethod, TpuUnquantizedFusedMoEMethod
):
    """Beam's BF16 experts: Beam's compile opt-out over the TPU unquantized method."""


# (core subclass, its TPU replacement)
CORE_MODEL_MOE_REPLACEMENTS = (
    (BeamUnquantizedFusedMoEMethod, TpuBeamUnquantizedFusedMoEMethod),
)
