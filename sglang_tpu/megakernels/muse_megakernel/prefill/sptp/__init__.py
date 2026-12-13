# SPDX-License-Identifier: Apache-2.0
"""Muse Spark prefill program with TP experts: prefill/spep's sequence-parallel dense path and
an expert-TP fused-RS MoE."""

from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.program import (  # noqa: F401
    N_STEP_ARGS,
    build_forward,
    n_expert_refs,
)
