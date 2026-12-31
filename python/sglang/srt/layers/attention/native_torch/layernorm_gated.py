import torch
import torch.nn as nn


class RMSNormGated(nn.Module):
    """Pure-torch gated RMSNorm for TPU (``norm_before_gate=True``).

    Computes ``rmsnorm(x) * silu(z)`` (or ``* sigmoid(z)``, Qwen4-Exp) over the
    last dim, matching FLA's ``RMSNormGated`` (whose Triton kernel is CUDA-only). The learnable
    ``weight`` param name matches so checkpoint loading is unchanged.
    """

    def __init__(
        self,
        hidden_size,
        eps=1e-6,
        activation="silu",
        group_size=None,
        norm_before_gate=True,
        dtype=None,
    ):
        super().__init__()
        # Accepted for constructor parity with FLA's RMSNorm so callers don't
        # need a platform branch; only ungrouped norm-before-gate is implemented.
        if group_size is not None:
            raise NotImplementedError(
                f"RMSNormGated group_size={group_size!r} not supported (only None)"
            )
        if not norm_before_gate:
            raise NotImplementedError(
                "RMSNormGated norm_before_gate=False not supported"
            )
        # Qwen3.8 calls the same SiLU gate "swish", as accepted by FLA; Qwen4-Exp
        # gates with sigmoid. Guard other activations rather than silently
        # applying no gate — that would be a subtle correctness bug.
        if activation not in ("silu", "swish", "sigmoid"):
            raise NotImplementedError(
                f"RMSNormGated gate activation {activation!r} not supported "
                "(only 'silu', 'swish' or 'sigmoid')"
            )
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, x, z=None):
        in_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(-1, keepdim=True)
        out = x * torch.rsqrt(var + self.eps) * self.weight.float()
        if z is not None:
            if self.activation == "sigmoid":
                out = out * torch.sigmoid(z.float())
            else:
                out = out * torch.nn.functional.silu(z.float())
        return out.to(in_dtype)
