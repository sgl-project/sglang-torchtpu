# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas TPU megakernel for Muse Spark Open DFlash2 speculative decoding.

Fuses target LM head projection, greedy or lossless stochastic Top-64 verification
(with exact MurmurHash3 hash_uniforms and optional block verification), context KV
projection and in-place FP8 sliding-window KV ring writeback, the 5-layer DFlash2
backbone with 2-tap grouped convolutions, draft LM head Top-16 selection, and the
CandidateSelector lattice walk into a single pallas_call per decode step.
"""

from sglang_tpu.megakernels.dflash2_megakernel.config import (
    SIMULATE_FIXED,
    SIMULATE_OFF,
    SIMULATE_REAL_DRAFT,
    DFlash2MKConfig,
    batch_tile_plan,
    scratch_vmem_bytes,
    weight_keys_for_config,
)

_OPS_EXPORTS = {
    "DFlash2Megakernel",
    "build_extend_ring_indices_cpu",
    "is_dflash2_megakernel_enabled",
    "resolve_simulate_mode",
}


def __getattr__(name: str):
    """Lazily load torch/torch_tpu-backed ops so pure-JAX tooling can import kernel.py."""
    if name in _OPS_EXPORTS:
        from sglang_tpu.megakernels.dflash2_megakernel import ops

        return getattr(ops, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DFlash2MKConfig",
    "DFlash2Megakernel",
    "SIMULATE_FIXED",
    "SIMULATE_OFF",
    "SIMULATE_REAL_DRAFT",
    "batch_tile_plan",
    "build_extend_ring_indices_cpu",
    "is_dflash2_megakernel_enabled",
    "resolve_simulate_mode",
    "scratch_vmem_bytes",
    "weight_keys_for_config",
]
