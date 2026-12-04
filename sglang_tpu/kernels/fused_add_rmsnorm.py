# SPDX-License-Identifier: Apache-2.0
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/fused_add_rmsnorm.py
"""One-pass (fused add +) RMSNorm over row tiles (Pallas).

Adds ``x`` to the residual stream, writes the new residual, and writes the
RMS-normalized and scaled sum. For a ``[rows, hidden]`` input with many rows,
XLA lowers this as two fusions: a row reduction that also writes the new
residual, and an apply pass that re-reads both inputs and repeats the add.
Holding whole row tiles in VMEM reads ``x`` and ``residual`` once and writes
the new residual and ``y`` once, cutting HBM traffic by one-third (4T vs 6T).

Numerics match ``RMSNorm.forward_native`` step by step:

    s        = f32(x) + f32(residual)
    residual = bf16(s)
    # cast_x_before_out_mul=False (SGLang default):
    y        = bf16(s * rsqrt(mean(s^2) + eps) * f32(weight))
    # cast_x_before_out_mul=True:
    y        = bf16(bf16(s * rsqrt(mean(s^2) + eps)) * f32(weight))

Only the f32 summation order of ``mean(s^2)`` is free, so the new residual is
bit-identical and ``y`` differs by at most 2 bf16 ULP.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import jax

_MIB = 1 << 20
_TPU_LANE_WIDTH = 128
_TPU_SUBLANE_COUNT = 8

# Rows per grid step. One [256, 6144] bf16 tile is 3 MiB; tuned on TPU v7x at
# [4096, 6144] bf16 where 256 rows outperformed 128.
DEFAULT_BLOCK_ROWS = 256
# Candidate row tiles tried by select_block_rows: 256 fits hidden <= 7168 with
# VMEM headroom, and 128 covers wider hidden sizes such as 8192.
_BLOCK_ROW_CANDIDATES = (DEFAULT_BLOCK_ROWS, DEFAULT_BLOCK_ROWS // 2)

# Estimated live f32 [block_rows, hidden] tiles in the kernel body: sum, its
# square, normalized value, and weighted product.
_F32_TEMPORARIES = 4

# TPU v7x TensorCore VMEM (64 MiB), the smallest supported TPU generation.
_MIN_VMEM_CAPACITY_BYTES = 64 * _MIB
# Reserve 4 MiB (1/16 of a 64 MiB TensorCore) for the [1, hidden] weight tile,
# scalar scratch, and Mosaic compiler overhead.
_VMEM_HEADROOM_BYTES = 4 * _MIB
# Floor for vmem_limit_bytes so small decode-sized tiles keep Mosaic lowering
# scratch space.
_MIN_VMEM_LIMIT_BYTES = 16 * _MIB

# VMEM working-set budget of supports() (60 MiB on a 64 MiB TensorCore).
# supports() runs inside torch.compile traces where pltpu.get_tpu_info()
# cannot be traced, so it checks this static budget instead of querying the chip.
SUPPORTS_VMEM_BYTES = _MIN_VMEM_CAPACITY_BYTES - _VMEM_HEADROOM_BYTES


def _vmem_working_set_bytes(
    block_rows: int, hidden: int, itemsize: int, has_residual: bool
) -> int:
    """Estimated VMEM bytes per grid step: double-buffered row tiles (4 with
    residual, 2 without) plus ``_F32_TEMPORARIES`` f32 ``[block_rows, hidden]``
    tiles; the ``[1, hidden]`` weight tile is covered by ``_VMEM_HEADROOM_BYTES``."""
    row_arrays = 4 if has_residual else 2
    block_elems = block_rows * hidden
    return 2 * row_arrays * block_elems * itemsize + _F32_TEMPORARIES * block_elems * 4


def _vmem_limit_bytes(need: int, capacity: int | None) -> int:
    """Mosaic ``vmem_limit_bytes``: ``need + _VMEM_HEADROOM_BYTES`` rounded up
    to 1 MiB, floored at ``_MIN_VMEM_LIMIT_BYTES``, capped at ``capacity``."""
    raw = max(_MIN_VMEM_LIMIT_BYTES, need + _VMEM_HEADROOM_BYTES)
    limit = -(-raw // _MIB) * _MIB
    if capacity is not None:
        limit = min(limit, capacity)
    return limit


def _vmem_capacity_bytes() -> int | None:
    """Return one TensorCore's VMEM capacity in bytes, or None without a TPU target."""
    from sglang_tpu.pallas_export import get_tpu_info_or_none

    info = get_tpu_info_or_none()
    return None if info is None else info.vmem_capacity_bytes


def _check_shape(rows: int, hidden: int, block_rows: int) -> None:
    """Validate ``[rows, hidden]`` and ``block_rows`` alignment (128 lanes, 8 sublanes)."""
    if rows <= 0 or hidden <= 0 or block_rows <= 0:
        raise ValueError(f"{rows=}, {hidden=}, and {block_rows=} must all be positive")
    if rows % block_rows:
        raise ValueError(f"{rows=} must be a multiple of {block_rows=}")
    if hidden % _TPU_LANE_WIDTH:
        raise ValueError(
            f"{hidden=} must be a multiple of {_TPU_LANE_WIDTH}, the TPU lane width"
        )
    if block_rows % _TPU_SUBLANE_COUNT and block_rows != rows:
        raise ValueError(
            f"{block_rows=} must be a multiple of {_TPU_SUBLANE_COUNT} or equal {rows=}"
        )


def _check_inputs(
    x: jax.Array,
    residual: jax.Array | None,
    weight: jax.Array,
    block_rows: int,
) -> tuple[int, int]:
    """Validate operand ranks, shapes, dtypes, and tiling alignment."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D [rows, hidden], got shape {x.shape}")
    rows, hidden = x.shape
    _check_shape(rows, hidden, block_rows)
    if weight.shape != (hidden,):
        raise ValueError(f"weight shape {weight.shape} must match ({hidden},)")
    if weight.dtype != x.dtype:
        raise ValueError(f"weight dtype {weight.dtype} must match x dtype {x.dtype}")
    if residual is not None:
        if residual.shape != x.shape:
            raise ValueError(
                f"residual shape {residual.shape} must match x shape {x.shape}"
            )
        if residual.dtype != x.dtype:
            raise ValueError(
                f"residual dtype {residual.dtype} must match x dtype {x.dtype}"
            )
    return rows, hidden


def supports(
    num_rows: int,
    hidden: int,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    *,
    itemsize: int = 2,
    has_residual: bool = True,
) -> bool:
    """Return whether ``fused_add_rms_norm`` accepts a ``[num_rows, hidden]`` call.

    Checks shape alignment and compares ``_vmem_working_set_bytes`` against the
    static ``SUPPORTS_VMEM_BYTES`` budget without querying the TPU chip, so it
    is safe inside ``torch.compile`` traces.

    Args:
        num_rows: Number of rows in ``x``.
        hidden: Size of the normalized (last) dimension.
        block_rows: Rows per grid step.
        itemsize: Element width of ``x`` in bytes (default 2 for bf16).
        has_residual: Whether a residual input/output is present.
    """
    if num_rows <= 0 or hidden <= 0 or block_rows <= 0 or itemsize <= 0:
        return False
    if num_rows < block_rows or num_rows % block_rows or hidden % _TPU_LANE_WIDTH:
        return False
    if block_rows % _TPU_SUBLANE_COUNT and block_rows != num_rows:
        return False
    need = _vmem_working_set_bytes(block_rows, hidden, itemsize, has_residual)
    return need <= SUPPORTS_VMEM_BYTES


def select_block_rows(
    num_rows: int,
    hidden: int,
    *,
    itemsize: int = 2,
    has_residual: bool = True,
) -> int | None:
    """Pick the largest supported row tile for ``hidden``, or None if unsupported.

    Chooses the tile size from ``hidden`` and VMEM headroom first (256 for
    bf16 hidden <= 7168, 128 for wider hidden sizes up to 14336), then checks
    whether ``num_rows`` aligns to that tile. Does not fall back to a smaller
    slower tile solely because ``num_rows`` is not a multiple of 256.

    Args:
        num_rows: Number of rows in ``x``.
        hidden: Size of the normalized (last) dimension.
        itemsize: Element width of ``x`` in bytes (default 2 for bf16).
        has_residual: Whether a residual input/output is present.
    """
    if num_rows <= 0 or hidden <= 0 or itemsize <= 0 or hidden % _TPU_LANE_WIDTH:
        return None
    for block_rows in _BLOCK_ROW_CANDIDATES:
        need = _vmem_working_set_bytes(block_rows, hidden, itemsize, has_residual)
        if need <= SUPPORTS_VMEM_BYTES:
            if supports(
                num_rows,
                hidden,
                block_rows,
                itemsize=itemsize,
                has_residual=has_residual,
            ):
                return block_rows
            return None
    return None


@functools.cache
def _get_jitted_pallas_impl():
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def _kernel(*refs, eps: float, has_residual: bool, cast_x_before_out_mul: bool):
        if has_residual:
            x_ref, r_ref, w_ref, y_ref, ro_ref = refs
            s = x_ref[...].astype(jnp.float32) + r_ref[...].astype(jnp.float32)
            ro_ref[...] = s.astype(ro_ref.dtype)
        else:
            x_ref, w_ref, y_ref = refs
            s = x_ref[...].astype(jnp.float32)
        var = jnp.mean(s * s, axis=-1, keepdims=True)
        inv = jax.lax.rsqrt(var + eps)
        w = w_ref[...].astype(jnp.float32)
        if cast_x_before_out_mul:
            normed = (s * inv).astype(y_ref.dtype)
            y_ref[...] = (normed.astype(jnp.float32) * w).astype(y_ref.dtype)
        else:
            y_ref[...] = (s * inv * w).astype(y_ref.dtype)

    @functools.partial(
        jax.jit,
        static_argnames=(
            "eps",
            "block_rows",
            "cast_x_before_out_mul",
            "vmem_limit",
            "interpret",
        ),
    )
    def _impl(
        x: jax.Array,
        residual: jax.Array | None,
        weight: jax.Array,
        *,
        eps: float,
        block_rows: int,
        cast_x_before_out_mul: bool,
        vmem_limit: int,
        interpret: bool,
    ):
        rows, hidden = x.shape
        has_residual = residual is not None
        row_spec = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
        w_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
        out_shape = [jax.ShapeDtypeStruct((rows, hidden), x.dtype)]
        out_specs = [row_spec]
        in_specs = [row_spec]
        args = [x]
        if has_residual:
            in_specs.append(row_spec)
            args.append(residual)
            out_shape.append(jax.ShapeDtypeStruct((rows, hidden), x.dtype))
            out_specs.append(row_spec)
        in_specs.append(w_spec)
        args.append(weight.reshape(1, hidden))
        outs = pl.pallas_call(
            functools.partial(
                _kernel,
                eps=eps,
                has_residual=has_residual,
                cast_x_before_out_mul=cast_x_before_out_mul,
            ),
            grid=(rows // block_rows,),
            in_specs=in_specs,
            out_specs=out_specs,
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=vmem_limit,
            ),
            name=(
                f"fused_add_rmsnorm_r{int(has_residual)}"
                f"_c{int(cast_x_before_out_mul)}_b{block_rows}_h{hidden}"
            ),
            interpret=interpret,
        )(*args)
        if has_residual:
            return outs[0], outs[1]
        return outs[0]

    return _impl


def fused_add_rms_norm(
    x: jax.Array,
    residual: jax.Array | None,
    weight: jax.Array,
    *,
    eps: float,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    cast_x_before_out_mul: bool = False,
    interpret: bool = False,
):
    """Compute (fused add +) RMSNorm in one pass over HBM.

    Args:
        x: ``[rows, hidden]`` input (for example bf16).
        residual: ``[rows, hidden]`` residual of the same dtype as ``x``, or
            None for a plain RMSNorm of ``x``.
        weight: ``[hidden]`` scale of the same dtype as ``x``.
        eps: Constant added to mean(s^2) before rsqrt.
        block_rows: Rows per grid step. ``rows`` must be a positive multiple of
            it; values not divisible by 8 are valid only when equal to ``rows``.
        cast_x_before_out_mul: When True, round ``s * rsqrt(...)`` to
            ``x.dtype`` before multiplying by ``weight``, matching
            ``RMSNorm(cast_x_before_out_mul=True).forward_native``. Default
            False matches SGLang's default ``RMSNorm.forward_native``.
        interpret: Run the kernel in the Pallas CPU interpreter for host tests.

    Returns:
        ``(y, new_residual)`` when ``residual`` is not None, otherwise ``y``.
    """
    _, hidden = _check_inputs(x, residual, weight, block_rows)
    has_residual = residual is not None
    capacity = None if interpret else _vmem_capacity_bytes()
    need = _vmem_working_set_bytes(block_rows, hidden, x.dtype.itemsize, has_residual)
    if capacity is not None and need > capacity:
        raise ValueError(
            f"{block_rows=} and {hidden=} need about {need} bytes of VMEM, more "
            f"than the {capacity} bytes of one TensorCore; use a smaller block_rows"
        )
    vmem_limit = _vmem_limit_bytes(need, capacity)
    return _get_jitted_pallas_impl()(
        x,
        residual,
        weight,
        eps=float(eps),
        block_rows=block_rows,
        cast_x_before_out_mul=cast_x_before_out_mul,
        vmem_limit=vmem_limit,
        interpret=interpret,
    )
