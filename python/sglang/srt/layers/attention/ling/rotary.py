"""Table-free VideoRoPE inputs for Ling compressed sparse attention."""

import torch


def csa_inv_freq(rotary_dim: int, base: float, device: torch.device) -> torch.Tensor:
    # Match HF's FP32 reciprocal of a positive power. Even one ULP here
    # changes the phase at long contexts, so compute once on the host.
    channels = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cpu")
    return (1.0 / (base ** (channels / rotary_dim))).to(device)


def csa_positions(positions: torch.Tensor, rows: int) -> torch.Tensor:
    """Normalize text or multimodal positions to signed [time, height, width]."""
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("Ling CSA positions must be signed int32 or int64")
    positions = positions.to(torch.int32)
    if positions.shape == (rows,):
        # Text-only warmup uses the same coordinate on every axis.
        positions = positions.expand(3, -1)
    elif positions.shape != (3, rows):
        raise ValueError(f"Expected Ling CSA positions [{rows}] or [3, {rows}]")
    return positions.contiguous()
