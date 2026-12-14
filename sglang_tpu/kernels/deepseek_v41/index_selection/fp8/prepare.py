# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/deepseek_v41/index_selection/fp8/prepare.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sorted D128 FP8 preparation for verified bounded decode token counts."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Decode token counts whose fused write was measured on TPU v7 to match the
# native writer bitwise; other counts take the native path.
_MEASURED_TOKENS = frozenset({128, 256, 288, 384, 512})
# The c256 144-row decode bucket, with SGLANG_TPU_DSV41_B24_FUSED_PATHS (bitwise).
_B24_TOKENS = frozenset({144})


def _measured_tokens(tokens: int) -> bool:
    if tokens in _MEASURED_TOKENS:
        return True
    if tokens not in _B24_TOKENS:
        return False
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_B24_FUSED_PATHS.get())


def one_bank_admitted() -> bool:
    """SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK: the served one-bank index cache
    (ops/indexer.py) may take the fused write; else only two banks."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK.get())


def sorted_fp8_rows_admitted(rows: int, page_size: int) -> bool:
    """The backend, row-count and page clauses of supports_sorted_fp8."""
    return (
        jax.default_backend() == "tpu"
        and _measured_tokens(rows)
        # 128-record pages (block-outer layouts at --block-size 256) make each
        # page one owner row wide; the write is bitwise the native writer's.
        and page_size in (128, 256)
    )


def _shape_admitted(banks, records, keys, page_size: int) -> bool:
    return (
        len(keys.shape) == 2
        and sorted_fp8_rows_admitted(keys.shape[0], page_size)
        and keys.shape[1] == 128
        and keys.dtype == jnp.bfloat16
        and tuple(records.shape) == (keys.shape[0],)
        and records.dtype == jnp.int32
        and all(
            len(bank.shape) == 2 and bank.shape[1] == 128 and bank.dtype == jnp.int32
            for bank in banks
        )
    )


def sorted_fp8_write_admitted(banks, records, keys, page_size: int) -> bool:
    """Every clause write_fp8_records checks before it takes the fused write."""
    one_bank = len(banks) == 1 and one_bank_admitted()
    return _shape_admitted(banks, records, keys, page_size) and (
        one_bank or len(banks) == 2
    )


def supports_sorted_fp8(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    keys: jax.Array,
    page_size: int,
) -> bool:
    return sorted_fp8_write_admitted(banks, records, keys, page_size)


def prepare_sorted_fp8(
    keys: jax.Array, columns: jax.Array, order: jax.Array, scales: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Quantize and reorder, yielding the original writer's exact layout."""
    count = keys.shape[0]
    padded = pl.cdiv(count, 128) * 128

    def kernel(key_ref, column_ref, order_ref, scale_ref, column_out, value_out):
        order = order_ref[:]
        # Mosaic dynamic_gather requires 32-bit data for int32 indices.
        # Encode first: reorder 33 packed fields instead of 128 widened keys.
        values = key_ref[:, :].astype(jnp.float32)
        # Preserve the original XLA ceil(log2) producer's rounding at powers
        # of two. Recomputing it inside Mosaic can change the encoded scale.
        scale = scale_ref[:]
        quantized = (values / scale[:, None]).astype(jnp.float8_e4m3fn)
        # Native bitcast packs the second-minor dimension. Feature-major
        # FP8 therefore becomes the writer's 32 packed int32 feature rows.
        words = pltpu.bitcast(quantized.T, jnp.int32)
        packed = jnp.concatenate(
            (
                words,
                jax.lax.bitcast_convert_type(scale, jnp.int32)[None, :],
            ),
            axis=0,
        )
        active = jnp.arange(padded) < count
        # Include columns in the same gather; both use the identical permutation.
        sorted_values = _tiled_gather(
            jnp.concatenate((packed, column_ref[:][None, :]), axis=0), order
        )
        value_out[:, :] = jnp.where(active[None, :], sorted_values[:33], 0)
        column_out[:] = jnp.where(active, sorted_values[33], 0)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((padded,), jnp.int32),
            jax.ShapeDtypeStruct((33, padded), jnp.int32),
        ),
        in_specs=(
            pl.BlockSpec((padded, 128), lambda: (0, 0)),
            pl.BlockSpec((padded,), lambda: (0,)),
            pl.BlockSpec((padded,), lambda: (0,)),
            pl.BlockSpec((padded,), lambda: (0,)),
        ),
        out_specs=(pl.BlockSpec(), pl.BlockSpec()),
        name="indexer_sorted_fp8_prepare",
    )(
        jnp.pad(keys, ((0, padded - count), (0, 0))),
        jnp.pad(columns, (0, padded - count)),
        jnp.pad(order, (0, padded - count)),
        jnp.pad(scales, (0, padded - count), constant_values=1),
    )


def _tiled_gather(values, order):
    """Mosaic permits one 128-lane source register per dynamic gather."""
    outputs = []
    for output in range(order.shape[0] // 128):
        indices = order[output * 128 : (output + 1) * 128]
        local = jnp.broadcast_to(indices[None, :] % 128, (values.shape[0], 128))
        result = jnp.zeros(local.shape, values.dtype)
        for source in range(values.shape[1] // 128):
            part = jnp.take_along_axis(
                values[:, source * 128 : (source + 1) * 128], local, axis=1
            )
            result = jnp.where(indices[None, :] // 128 == source, part, result)
        outputs.append(result)
    return jnp.concatenate(outputs, axis=1)
