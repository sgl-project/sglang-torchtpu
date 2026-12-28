# SPDX-License-Identifier: Apache-2.0
"""Pallas MoE activation names from a FusedMoE layer's runner config."""

from __future__ import annotations

import torch

# "silu_post_clamp:{limit}": min(silu(gate), limit) * clip(up, -limit, limit), what
# a runner config's gemm1_clamp_limit means for SiLU (Ling-3.3). swiglu_limit's
# "silu_and_mul_clamp:{limit}" clamps the gate before the SiLU instead.
SILU_POST_CLAMP = "silu_post_clamp:"


def clamped_silu_activation(
    activation: str,
    *,
    swiglu_limit: float | None = None,
    gemm1_clamp_limit: float | None = None,
) -> str:
    """The Pallas activation name that carries a runner config's SwiGLU clamp.

    Activations other than SiLU read gemm1_clamp_limit themselves (SiTU's
    linear_beta, GPT-OSS's clamp) and come back unchanged.
    """
    if swiglu_limit is not None:
        if activation != "silu":
            raise ValueError("TPU clamped MoE requires silu activation")
        if gemm1_clamp_limit is not None:
            raise ValueError(
                "swiglu_limit clamps the gate before SiLU and gemm1_clamp_limit "
                "after it; a MoE cannot set both"
            )
        return f"silu_and_mul_clamp:{float(swiglu_limit)}"
    if activation == "silu" and gemm1_clamp_limit is not None:
        return f"{SILU_POST_CLAMP}{float(gemm1_clamp_limit)}"
    return activation


def post_silu_clamp_limit(moe_runner_config) -> float | None:
    """gemm1_clamp_limit where it clamps a plain SiLU's output, else None.

    With gemm1_alpha set the activation is not plain SiLU (MiniMax-M3), and the
    limit belongs to that activation.
    """
    if moe_runner_config.gemm1_alpha is not None:
        return None
    return moe_runner_config.gemm1_clamp_limit


def pallas_moe_activation(activation: str, layer: torch.nn.Module) -> str:
    """SiTU carries its (beta, linear_beta), the runner's gemm1 alpha / clamp, inline."""
    if activation != "situ":
        return activation
    config = layer.moe_runner_config
    if config.gemm1_alpha is None:
        raise ValueError("SiTU MoE requires gemm1_alpha (SiTU beta).")
    linear_beta = (
        "none" if config.gemm1_clamp_limit is None else config.gemm1_clamp_limit
    )
    return f"situ:{config.gemm1_alpha}:{linear_beta}"
