# SPDX-License-Identifier: Apache-2.0
"""Kernel-level entry points of the Qwen3.8 megakernels. Not wired into the sglang model runner.

prefill: one chunk of one request (tokens a multiple of layout.token_align(), all layers), under
the caller's mesh from dcp_mesh. weight_specs / state_specs give the shapes and shardings it
expects; state is updated functionally (donate it).

full_step: one MTP (k = 3) decode step of B sequences (verify, greedy acceptance, 3 drafter passes)
under the same mesh. decode_state_specs plus tail_state_specs give its state, decode_input_specs
and tail_input_specs its per-step inputs, tail_weight_specs the lm_head and drafter weights.
"""

from sglang_tpu.qwen38_megakernel.common.layout import (
    state_specs,
    token_align,
    weight_specs,
)
from sglang_tpu.qwen38_megakernel.decode.spep.layout import (
    device_ids,
)
from sglang_tpu.qwen38_megakernel.decode.spep.layout import (
    input_specs as decode_input_specs,
)
from sglang_tpu.qwen38_megakernel.decode.spep.layout import (
    state_specs as decode_state_specs,
)
from sglang_tpu.qwen38_megakernel.decode.spep.program import (
    StepOut,
    full_step,
    tail_input_specs,
    tail_state_specs,
    tail_weight_specs,
)
from sglang_tpu.qwen38_megakernel.prefill.spep.program import dcp_mesh, prefill

__all__ = [
    "StepOut",
    "dcp_mesh",
    "decode_input_specs",
    "decode_state_specs",
    "device_ids",
    "full_step",
    "prefill",
    "state_specs",
    "tail_input_specs",
    "tail_state_specs",
    "tail_weight_specs",
    "token_align",
    "weight_specs",
]
