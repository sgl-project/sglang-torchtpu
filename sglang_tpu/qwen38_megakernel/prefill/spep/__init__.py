# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 8k-chunk prefill: tokens sequence-parallel, experts expert-parallel."""

from sglang_tpu.qwen38_megakernel.prefill.spep.program import (  # noqa: F401
    dcp_mesh,
    prefill,
)
