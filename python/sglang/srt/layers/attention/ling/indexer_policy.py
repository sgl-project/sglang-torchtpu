"""Activation policy for Ling compressed sparse attention."""

import torch


def prepare_csa_inputs(x) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the same restored BF16 activations for projections and gates.

    A tuple carries an FP8 payload and floating scalar, token, or group scales.
    A third item describes the producer's output dtype or BF16 passthrough;
    neither replaces the values reconstructed from the quantized payload.
    """
    if isinstance(x, torch.Tensor):
        if x.dtype != torch.bfloat16:
            raise TypeError(f"Ling CSA activations must be BF16, got {x.dtype}")
        return x, x
    if not isinstance(x, tuple) or len(x) not in (2, 3):
        raise TypeError(
            "Ling CSA expects BF16 or (FP8, scale[, dtype/BF16 passthrough])"
        )
    payload, scale = x[:2]
    fp8_types = (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2)
    if (
        not isinstance(payload, torch.Tensor)
        or payload.ndim != 2
        or payload.dtype not in fp8_types
    ):
        raise TypeError("Ling CSA requires a two-dimensional FP8 payload")
    if not isinstance(scale, torch.Tensor) or not scale.dtype.is_floating_point:
        raise TypeError("Ling CSA requires explicit floating dequantization scales")
    if scale.device != payload.device:
        raise ValueError("Ling CSA payload and scales must be on the same device")
    if len(x) == 3:
        third = x[2]
        if isinstance(third, torch.dtype):
            if third != torch.bfloat16:
                raise TypeError("Ling CSA requires BF16 projection output")
        elif isinstance(third, torch.Tensor):
            if (
                third.dtype != torch.bfloat16
                or third.shape != payload.shape
                or third.device != payload.device
            ):
                raise ValueError("Ling CSA BF16 passthrough must match the FP8 payload")
        else:
            raise TypeError("Unknown Ling CSA quantized input producer protocol")

    rows, width = payload.shape
    if scale.numel() == 1:
        restored = payload.float() * scale.float().reshape(())
    elif scale.shape == (rows,):
        restored = payload.float() * scale.float().unsqueeze(-1)
    elif (
        scale.ndim == 2
        and scale.shape[0] == rows
        and scale.shape[1] > 0
        and width % scale.shape[1] == 0
    ):
        groups = scale.shape[1]
        restored = (
            payload.float().reshape(rows, groups, width // groups)
            * scale.float().unsqueeze(-1)
        ).reshape(rows, width)
    else:
        raise ValueError(
            f"Unsupported Ling CSA scale shape {scale.shape} for {payload.shape}"
        )
    restored = restored.to(torch.bfloat16)
    return restored, restored
