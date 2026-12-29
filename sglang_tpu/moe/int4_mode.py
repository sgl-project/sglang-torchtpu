"""INT4 MoE kernel mode (SGLANG_TPU_INT4_MOE_MODE)."""

from __future__ import annotations

from typing import Optional

# SGLANG_TPU_INT4_MOE_MODE values; None = default W4A16 group products.
INT4_MOE_MODE_VMEM_BF16 = "vmem-bf16"
INT4_MOE_MODE_VMEM_FP8 = "vmem-fp8"


def resolve_int4_moe_mode() -> Optional[str]:
    """The INT4 MoE mode from the environment, validated.

    Returns:
        ``None`` for the default W4A16 path, else one of
        ``INT4_MOE_MODE_VMEM_BF16`` / ``INT4_MOE_MODE_VMEM_FP8``.

    Raises:
        ValueError: The environment names a mode that does not exist.
    """
    from sglang_tpu.envs import envs

    mode = envs.SGLANG_TPU_INT4_MOE_MODE.get()
    if mode in (None, ""):
        return None
    if mode not in (INT4_MOE_MODE_VMEM_BF16, INT4_MOE_MODE_VMEM_FP8):
        raise ValueError(f"Unsupported TPU INT4 MoE mode: {mode!r}")
    return mode
