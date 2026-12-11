"""Pallas fused-MoE kernels for the TPU torch_tpu platform.

The ``gmm_v2`` kernel is vendored from sglang-jax (which adapts the upstream
`tpu-inference` megablox v2 kernel) and exposed to PyTorch via
``torch_tpu._internal.pallas.jax_op``. It is imported lazily so that
submodules and environments without ``torch_tpu`` or JAX installed can still
load cleanly.
"""

from typing import Any

__all__ = [
    "fused_moe_call",
]


def __getattr__(name: str) -> Any:
    if name == "fused_moe_call":
        from sglang_tpu.moe.pallas.fused_moe_op import fused_moe_call

        globals()["fused_moe_call"] = fused_moe_call
        return fused_moe_call
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
