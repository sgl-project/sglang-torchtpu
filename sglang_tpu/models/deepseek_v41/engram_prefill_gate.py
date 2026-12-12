# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram gate for prefill rows as one Pallas pass.

The stock TPU gate (``hooks.tpu_dsv41_engram_gate``) converts the whole
``x`` [T, hc, dim] to F32 and XLA writes that copy out (an F32 [4096, 4, 5120]
of 335 MB per Engram layer at a 4096-row extend). With
SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE, forwards of at least
SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE_MIN_ROWS rows run this kernel instead: per
block of rows it reads ``x``, the key and value columns of ``kv`` and the F32
gate weight once, and writes the gated rows once.

Numerics: the stock gate's math, row by row, in F32 (rstd from the means of
h^2 and key^2, the weighted dot, signed_sqrt with the sign of -0, sigmoid),
but the two reductions over dim run in the kernel's order, not XLA's: not
bitwise (a small fraction of output elements differ by one BF16 ulp).
"""

from __future__ import annotations

import functools

import torch

from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

# Rows per grid step: x and the output as [32, hc * dim] BF16 blocks.
BLOCK_ROWS = 32


def min_rows() -> int:
    from sglang_tpu.envs import envs as tpu_envs

    return int(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE_MIN_ROWS.get())


def _signed_sqrt(dot, clamp_value):
    import jax
    import jax.numpy as jnp

    magnitude = jnp.sqrt(jnp.maximum(jnp.abs(dot), clamp_value))
    # Sign bit as engram_host.signed_sqrt reads it: -0.0 counts as negative.
    negative = jax.lax.bitcast_convert_type(dot, jnp.int32) < 0
    return jnp.where(negative, -magnitude, magnitude)


def _kernel(x_ref, kv_ref, w_ref, o_ref, *, hc, dim, eps, clamp_value):
    import jax
    import jax.numpy as jnp

    value = kv_ref[:, hc * dim :].astype(jnp.float32)
    for c in range(hc):
        cols = slice(c * dim, (c + 1) * dim)
        h = x_ref[:, cols].astype(jnp.float32)
        key = kv_ref[:, cols].astype(jnp.float32)
        w = w_ref[c : c + 1, :]
        rstd = jax.lax.rsqrt(
            jnp.sum(h * h, axis=-1, keepdims=True) / dim + eps
        ) * jax.lax.rsqrt(jnp.sum(key * key, axis=-1, keepdims=True) / dim + eps)
        dot = jnp.sum(h * w * key, axis=-1, keepdims=True) * rstd * dim**-0.5
        gate = jax.nn.sigmoid(_signed_sqrt(dot, clamp_value))
        o_ref[:, cols] = (h + gate * value).astype(o_ref.dtype)


def prefill_gate(x, kv, weight, *, eps, clamp_value, interpret=False):
    """x [T, hc, dim] BF16, kv [T, (hc + 1) * dim] BF16, weight [hc, dim] F32 ->
    [T, hc, dim] BF16 (T a multiple of BLOCK_ROWS)."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, hc, dim = x.shape
    x2 = x.reshape(rows, hc * dim)
    out = pl.pallas_call(
        functools.partial(_kernel, hc=hc, dim=dim, eps=eps, clamp_value=clamp_value),
        grid=(rows // BLOCK_ROWS,),
        in_specs=[
            pl.BlockSpec((BLOCK_ROWS, hc * dim), lambda i: (i, 0)),
            pl.BlockSpec((BLOCK_ROWS, (hc + 1) * dim), lambda i: (i, 0)),
            pl.BlockSpec((hc, dim), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((BLOCK_ROWS, hc * dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct(x2.shape, x2.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="dsv41_engram_prefill_gate",
    )(x2, kv, weight)
    return out.reshape(rows, hc, dim)


def _op_name(hc: int, dim: int, eps: float, clamp_value: float) -> str:
    consts = f"e{float(eps)!r}_c{float(clamp_value)!r}"
    consts = consts.replace(".", "p").replace("-", "m").replace("+", "P")
    return f"sglang_tpu_pallas::dsv41_engram_prefill_gate_h{hc}_d{dim}_{consts}"


# Ops built at load by prepare_model, keyed (hc, dim, eps, clamp_value). The forward
# only reads this dict: Dynamo inlines a functools.cache wrapper and would trace the
# op registration itself, so nothing is built under a tracer.
_OPS: dict = {}


def _gate_op(hc: int, dim: int, eps: float, clamp_value: float):
    """Build (or return) the torch op of the kernel. Call at load only."""
    key = (hc, dim, eps, clamp_value)
    if key in _OPS:
        return _OPS[key]
    import jax

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _op(x: jax.Array, kv: jax.Array, weight: jax.Array) -> jax.Array:
        return prefill_gate(x, kv, weight, eps=eps, clamp_value=clamp_value)

    _op.__annotations__ = {
        "x": jax.Array,
        "kv": jax.Array,
        "weight": jax.Array,
        "return": jax.Array,
    }
    op = cpu_export_jax_op(_op_name(hc, dim, eps, clamp_value), _op)
    op.register_fake(lambda x, *_: torch.empty_like(x))
    _OPS[key] = op
    return op


@functools.cache
def _log_engaged(rows: int) -> None:
    logger.info("[dsv41] site=engram_prefill_gate used=True rows=%d", rows)


def gate(x, kv, weight, eps, clamp_value):
    """The fused gate for a prefill-sized forward, or None for the stock gate.
    The branch reads only static shapes (the bucket's rows), so every rank of a
    lockstep group takes the same one."""
    if x.dim() != 3 or kv.dim() != 2:
        return None
    rows, hc, dim = x.shape
    if (
        rows < max(min_rows(), BLOCK_ROWS)
        or rows % BLOCK_ROWS
        or kv.shape != (rows, (hc + 1) * dim)
        or x.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or dim % 128
    ):
        return None
    op = _OPS.get((int(hc), int(dim), float(eps), float(clamp_value)))
    if op is None:  # not prepared at load (or other constants): the stock gate
        return None
    if not torch.compiler.is_dynamo_compiling():  # Dynamo cannot trace a logger
        _log_engaged(int(rows))
    return op(x.contiguous(), kv.contiguous(), weight.float().contiguous())


def prepare_model(model) -> int:
    """Build the op for the model's Engram constants (every layer must share them;
    otherwise the stock gate stays); returns how many layers it covers."""
    from sglang.srt.layers.engram import Engram

    engrams = [m for m in model.modules() if isinstance(m, Engram)]
    if not engrams:
        return 0
    keys = {
        (*tuple(e.q_weight.shape), float(e.eps), float(e.clamp_value)) for e in engrams
    }
    if len(keys) != 1:
        logger.info(
            "DSV4.1 Engram prefill gate off: mixed Engram shapes/constants %s", keys
        )
        _DISABLED[0] = True
        return 0
    hc, dim, eps, clamp_value = next(iter(keys))
    _gate_op(int(hc), int(dim), eps, clamp_value)
    logger.info(
        "DSV4.1 Engram prefill gate on %d layers: forwards of >= %d rows",
        len(engrams),
        max(min_rows(), BLOCK_ROWS),
    )
    return len(engrams)


# Set when prepare_model refuses (mixed constants): the gate hook keeps the stock path.
_DISABLED = [False]
