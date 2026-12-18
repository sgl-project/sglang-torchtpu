# SPDX-License-Identifier: Apache-2.0
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/layers/adapter/rmsnorm.py
"""Opt-in one-pass Pallas (fused add +) RMSNorm bridge for TPU prefill steps.

Registered via ``BaseFusedOp.register_oot_forward`` on ``RMSNorm`` during
``TpuSRTPlatform.init_backend`` when
``SGLANG_TPU_FUSED_ADD_RMSNORM_MIN_TOKENS > 0`` (and not under true on-policy
mode). Prefill/mixed residual-stream calls that meet the row-count, hidden-size,
and tiling alignment constraints run in one HBM pass through
``sglang_tpu.kernels.fused_add_rmsnorm``; all other calls (decode batches,
narrow latent norms, non-contiguous slices, special RMSNorm options) keep
``RMSNorm.forward_native``.
"""

# PEP 563 must remain disabled so cpu_export_jax_op reads jax.Array annotations.

import logging
from collections.abc import Callable
from threading import Lock

import torch

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kernels import fused_add_rmsnorm as kernel

logger = logging.getLogger(__name__)

# Residual-stream norms only: narrower norms (such as MLA q/kv latent norms)
# read strided slices that XLA fuses into neighbors, and hidden=2048 does not
# beat XLA on TPU v7x.
_MIN_HIDDEN = 4096

# Module-level state populated once in init_backend() before torch.compile
# traces any model, keeping the forward path free of env reads and lazy imports.
_OPS: tuple[Callable, Callable] | None = None
_OPS_LOCK = Lock()
_MIN_TOKENS: int = 0


def _register_ops() -> tuple[Callable, Callable]:
    """Build and cache the residual and non-residual custom ops before tracing."""
    global _OPS
    ops = _OPS
    if ops is not None:
        return ops
    with _OPS_LOCK:
        ops = _OPS
        if ops is not None:
            return ops
        import jax

        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        def _fused_add_rmsnorm(
            x: jax.Array,
            residual: jax.Array,
            weight: jax.Array,
            eps: float,
            block_rows: int,
            cast_x_before_out_mul: bool,
        ) -> tuple[jax.Array, jax.Array]:
            return kernel.fused_add_rms_norm(
                x,
                residual,
                weight,
                eps=eps,
                block_rows=block_rows,
                cast_x_before_out_mul=cast_x_before_out_mul,
            )

        def _fused_rmsnorm(
            x: jax.Array,
            weight: jax.Array,
            eps: float,
            block_rows: int,
            cast_x_before_out_mul: bool,
        ) -> jax.Array:
            return kernel.fused_add_rms_norm(
                x,
                None,
                weight,
                eps=eps,
                block_rows=block_rows,
                cast_x_before_out_mul=cast_x_before_out_mul,
            )

        op_res = cpu_export_jax_op(
            "sglang_tpu_pallas::fused_add_rmsnorm", _fused_add_rmsnorm
        )
        op_res.register_fake(
            lambda x, residual, *_: (torch.empty_like(x), torch.empty_like(residual))
        )
        op_nores = cpu_export_jax_op("sglang_tpu_pallas::fused_rmsnorm", _fused_rmsnorm)
        op_nores.register_fake(lambda x, *_: torch.empty_like(x))
        ops = (op_res, op_nores)
        _OPS = ops
        return ops


def _select_pallas_block_rows(
    norm,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    post_residual_addition: torch.Tensor | None,
    min_tokens: int,
) -> int | None:
    """Return the Pallas row tile if this call qualifies, else None."""
    if min_tokens <= 0:
        return None
    if (
        not norm.has_weight
        or norm.variance_size_override is not None
        or norm.fp32_residual
        or norm.override_orig_dtype is not None
        or post_residual_addition is not None
    ):
        return None
    if x.device.type != "tpu":
        return None
    if x.dtype != torch.bfloat16 or norm.weight.dtype != torch.bfloat16:
        return None
    hidden = norm.hidden_size
    if hidden < _MIN_HIDDEN or x.ndim < 2 or x.shape[-1] != hidden:
        return None
    if not x.is_contiguous():
        return None
    if residual is not None and (
        residual.device != x.device
        or residual.dtype != x.dtype
        or residual.shape != x.shape
        or not residual.is_contiguous()
    ):
        return None
    rows = x.numel() // hidden
    # Guard against specializing dynamic symbolic traces.
    if not isinstance(rows, int):
        return None
    block_rows = kernel.select_block_rows(
        rows,
        hidden,
        itemsize=x.element_size(),
        has_residual=residual is not None,
    )
    if block_rows is None or rows < max(min_tokens, block_rows):
        return None
    return block_rows


def rms_norm_tpu_forward(
    norm,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
    post_residual_addition: torch.Tensor | None = None,
    quant_linear=None,
):
    """TPU OOT forward for ``RMSNorm``: Pallas one-pass kernel or native fallback."""
    ops = _OPS
    block_rows = (
        None
        if ops is None
        else _select_pallas_block_rows(
            norm, x, residual, post_residual_addition, _MIN_TOKENS
        )
    )
    if block_rows is None:
        return norm.forward_native(x, residual, post_residual_addition, quant_linear)
    op_res, op_nores = ops
    eps = float(norm.variance_epsilon)
    cast_before_mul = norm.cast_x_before_out_mul
    if x.dim() == 2:
        # Avoid reshape view ops on the 2-D residual stream: a relayout would
        # erase the single-pass HBM saving.
        if residual is None:
            return op_nores(x, norm.weight, eps, block_rows, cast_before_mul)
        return op_res(x, residual, norm.weight, eps, block_rows, cast_before_mul)
    shape = x.shape
    x2 = x.reshape(-1, norm.hidden_size)
    if residual is None:
        return op_nores(x2, norm.weight, eps, block_rows, cast_before_mul).reshape(
            shape
        )
    y, new_res = op_res(
        x2,
        residual.reshape(-1, norm.hidden_size),
        norm.weight,
        eps,
        block_rows,
        cast_before_mul,
    )
    return y.reshape(shape), new_res.reshape(shape)


def register_fused_add_rmsnorm() -> bool:
    """Register the one-pass Pallas RMSNorm custom ops and ``RMSNorm`` OOT forward.

    Must run during backend initialization before ``torch.compile`` traces any
    model. Returns True when registration is active.
    """
    global _MIN_TOKENS
    min_tokens = tpu_envs.SGLANG_TPU_FUSED_ADD_RMSNORM_MIN_TOKENS.get()
    if min_tokens <= 0:
        return False
    if tpu_envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.get():
        logger.warning(
            "Ignoring SGLANG_TPU_FUSED_ADD_RMSNORM_MIN_TOKENS=%d while "
            "SGLANG_TPU_ENABLE_TRUE_ON_POLICY=1.",
            min_tokens,
        )
        return False

    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.srt.layers.layernorm import RMSNorm

    _register_ops()
    _MIN_TOKENS = min_tokens
    BaseFusedOp.register_oot_forward(RMSNorm, rms_norm_tpu_forward, "tpu")
    BaseFusedOp.register_oot_compile_forward(RMSNorm, rms_norm_tpu_forward, "tpu")
    logger.info(
        "Registered one-pass Pallas fused_add_rmsnorm for RMSNorm (min_tokens=%d).",
        min_tokens,
    )
    return True
