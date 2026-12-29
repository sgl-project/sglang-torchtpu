# SPDX-License-Identifier: Apache-2.0
"""RMSNorm of decode-sized batches as one Pallas op (kernels/rms_norm_small_m.py)."""

# cpu_export_jax_op reads the op wrappers' jax.Array annotations as objects: no
# ``from __future__ import annotations`` here (it turns them into strings).
from typing import Callable

import torch

from sglang_tpu import add_rmsnorm_fp8
from sglang_tpu.envs import envs as tpu_envs

_OPS: dict = {}
# f32 working set of one call (x, its square, residual, outputs); larger keeps XLA.
_VMEM_BUDGET = 8 * 1024 * 1024


def supports(rows: int, hidden: int, max_rows: int) -> bool:
    return (
        0 < rows <= max_rows
        and hidden % 128 == 0
        and 4 * rows * hidden * 4 <= _VMEM_BUDGET
    )


def _op(with_residual: bool, cast_x_before_out_mul: bool):
    key = (with_residual, cast_x_before_out_mul)
    if key in _OPS:
        return _OPS[key]
    import jax

    from sglang_tpu.kernels.rms_norm_small_m import rms_norm_small_m
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    name = "sglang_tpu_pallas::rms_norm_small_m"
    name += "_add" if with_residual else ""
    name += "_cast_first" if cast_x_before_out_mul else ""
    if with_residual:

        def _wrapped(
            x: jax.Array, residual: jax.Array, weight: jax.Array, eps: float
        ) -> tuple[jax.Array, jax.Array]:
            return rms_norm_small_m(
                x, weight, residual, eps=eps,
                cast_x_before_out_mul=cast_x_before_out_mul,
            )  # fmt: skip

        op = cpu_export_jax_op(name, _wrapped)

        def _fake(x, residual, weight, eps):
            return torch.empty_like(x), torch.empty_like(x)

    else:

        def _wrapped(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
            return rms_norm_small_m(
                x, weight, eps=eps, cast_x_before_out_mul=cast_x_before_out_mul
            )

        op = cpu_export_jax_op(name, _wrapped)

        def _fake(x, weight, eps):
            return torch.empty_like(x)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def _eligible(norm, x, residual, post_residual_addition, quant_linear) -> bool:
    max_rows = tpu_envs.SGLANG_TPU_RMSNORM_SMALL_M_MAX_ROWS.get()
    if max_rows <= 0 or x.dim() != 2 or x.dtype != torch.bfloat16:
        return False
    if post_residual_addition is not None or quant_linear is not None:
        return False
    if (
        norm.variance_size_override is not None
        or norm.override_orig_dtype is not None
        or norm.fp32_residual
        or norm.weight.dtype not in (torch.bfloat16, torch.float32)
        or (norm.cast_x_before_out_mul and norm.weight.dtype != x.dtype)
    ):
        return False
    if residual is not None and (
        residual.shape != x.shape or residual.dtype != x.dtype
    ):
        return False
    return supports(x.shape[0], x.shape[1], max_rows=max_rows)


def _rounded_residual_applies(norm, x, residual) -> bool:
    min_tokens = tpu_envs.SGLANG_TPU_RMSNORM_ROUNDED_RESIDUAL_MIN_TOKENS.get()
    return (
        0 < min_tokens <= x.shape[0]
        and residual is not None
        and x.dim() == 2
        and residual.dtype == x.dtype
        and norm.variance_size_override is None
        and norm.override_orig_dtype is None
        and not norm.fp32_residual
        and not norm.cast_x_before_out_mul
    )


def _rounded_residual_forward(norm, x, residual, post_residual_addition):
    """forward_native, normalizing the stored (rounded) residual rather than the f32
    sum: XLA's apply pass then reads one tensor instead of re-adding every summand."""
    s = x.float() + residual.float()
    if post_residual_addition is not None:
        s = s + post_residual_addition.float()
    residual = s.to(x.dtype)
    t = residual.float()
    r = torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + norm.variance_epsilon)
    y = t * r * norm.weight.float()
    out = y.to(x.dtype)
    if tpu_envs.SGLANG_TPU_RMSNORM_ROUNDED_RESIDUAL_FP8.get():
        from sglang_tpu.fp8_linear import stash_quantized_input

        # Row amax as r * max|t * w|: a reduction in the sum-of-squares pass, so the
        # quantize joins the apply pass instead of a third pass over the output.
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        scale = torch.clamp(
            r * (t * norm.weight.float()).abs().amax(dim=-1, keepdim=True) / fp8_max,
            min=1e-12,
        )
        stash_quantized_input(out, (y * (1.0 / scale)).to(torch.float8_e4m3fn), scale)
    return out, residual


def rms_norm_forward_native_around(
    original: Callable,
    norm,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
    post_residual_addition: torch.Tensor | None = None,
    quant_linear=None,
):
    """AROUND hook for ``RMSNorm.forward_native``."""
    if not _eligible(norm, x, residual, post_residual_addition, quant_linear):
        if add_rmsnorm_fp8.applies(
            norm=norm,
            x=x,
            residual=residual,
            post_residual_addition=post_residual_addition,
            quant_linear=quant_linear,
        ):
            return add_rmsnorm_fp8.forward(
                norm=norm,
                x=x,
                residual=residual,
                post_residual_addition=post_residual_addition,
            )
        if quant_linear is None and _rounded_residual_applies(norm, x, residual):
            return _rounded_residual_forward(norm, x, residual, post_residual_addition)
        return original(norm, x, residual, post_residual_addition, quant_linear)
    op = _op(residual is not None, norm.cast_x_before_out_mul)
    eps = float(norm.variance_epsilon)
    if residual is None:
        return op(x.contiguous(), norm.weight, eps)
    return op(x.contiguous(), residual.contiguous(), norm.weight, eps)
