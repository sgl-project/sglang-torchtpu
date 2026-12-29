# SPDX-License-Identifier: Apache-2.0
"""Prefill RMSNorm with a residual as one Pallas pass that also quantizes its output
(kernels/add_rmsnorm_fp8.py); see SGLANG_TPU_ADD_RMSNORM_FP8_MIN_TOKENS."""

# cpu_export_jax_op reads the op wrappers' jax.Array annotations as objects: no
# ``from __future__ import annotations`` here (it turns them into strings).

import torch

from sglang_tpu.envs import envs as tpu_envs

_OPS: dict = {}


def _op(n_in: int):
    if n_in in _OPS:
        return _OPS[n_in]
    import jax

    from sglang_tpu.kernels.add_rmsnorm_fp8 import add_rmsnorm_fp8
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _fake(*args):
        x = args[0]
        return (
            torch.empty_like(x),
            torch.empty_like(x),
            x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
        )

    if n_in == 2:

        def _wrapped(
            x: jax.Array, residual: jax.Array, weight: jax.Array, eps: float
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return tuple(add_rmsnorm_fp8((x, residual), weight, eps=eps))

    else:

        def _wrapped(
            x: jax.Array,
            residual: jax.Array,
            post: jax.Array,
            weight: jax.Array,
            eps: float,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return tuple(add_rmsnorm_fp8((x, residual, post), weight, eps=eps))

    op = cpu_export_jax_op(f"sglang_tpu_pallas::add_rmsnorm_fp8_{n_in}", _wrapped)
    op.register_fake(_fake)
    _OPS[n_in] = op
    return op


def applies(*, norm, x, residual, post_residual_addition, quant_linear) -> bool:
    min_tokens = tpu_envs.SGLANG_TPU_ADD_RMSNORM_FP8_MIN_TOKENS.get()
    if min_tokens <= 0 or residual is None or quant_linear is not None:
        return False
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[0] < min_tokens:
        return False
    if any(
        t is not None and (t.shape != x.shape or t.dtype != x.dtype)
        for t in (residual, post_residual_addition)
    ):
        return False
    if (
        norm.variance_size_override is not None
        or norm.override_orig_dtype is not None
        or norm.fp32_residual
        or norm.cast_x_before_out_mul
        or norm.weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    from sglang_tpu.kernels.add_rmsnorm_fp8 import block_rows

    return block_rows(x.shape[0], x.shape[1]) > 0


def forward(*, norm, x, residual, post_residual_addition):
    """``(norm(x + residual [+ post]), x + residual [+ post])`` as forward_native
    returns them; the output's FP8 rows go to fp8_linear's stash."""
    from sglang_tpu.fp8_linear import stash_quantized_input

    inputs = [x.contiguous(), residual.contiguous()]
    if post_residual_addition is not None:
        inputs.append(post_residual_addition.contiguous())
    residual_out, out, x_q, x_scale = _op(len(inputs))(
        *inputs, norm.weight, float(norm.variance_epsilon)
    )
    stash_quantized_input(out, x_q, x_scale)
    return out, residual_out
