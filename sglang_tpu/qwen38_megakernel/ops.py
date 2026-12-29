# SPDX-License-Identifier: Apache-2.0
"""Kernel-level entry points of the Qwen3.8 megakernels. Not wired into the sglang model runner.

prefill: one chunk of one request (tokens a multiple of layout.token_align(), all layers), under
the caller's mesh from dcp_mesh. weight_specs / state_specs give the shapes and shardings it
expects; state is updated functionally (donate it).
"""

from sglang_tpu.qwen38_megakernel.common.layout import (
    state_specs,
    token_align,
    weight_specs,
)
from sglang_tpu.qwen38_megakernel.prefill.spep.program import dcp_mesh, prefill

__all__ = [
    "dcp_mesh",
    "prefill",
    "state_specs",
    "token_align",
    "weight_specs",
]
