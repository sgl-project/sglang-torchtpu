# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sorted D128 FP8 preparation for verified bounded decode token counts."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.kernels.index_selection.fp8.pages import (
    TOKENS_PER_ROW,
    cache_layout,
)
from sglang_tpu.pallas_export import get_tpu_info_or_none

# Decode token counts whose fused write matches the native writer bitwise;
# other counts take the native XLA pack + transpose path.
_MEASURED_TOKENS = frozenset({128, 144, 256, 288, 384, 512})


def one_bank_admitted() -> bool:
    """SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK: admit the fused sorted FP8 write."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK.get())


def supports_sorted_fp8(
    cache: jax.Array,
    records: jax.Array,
    keys: jax.Array,
    *,
    page_stride: int | None = None,
) -> bool:
    """Return True when ``write_index_keys`` may use ``prepare_sorted_fp8``."""
    if get_tpu_info_or_none() is None or not one_bank_admitted():
        return False
    if (
        keys.ndim != 2
        or keys.shape[0] not in _MEASURED_TOKENS
        or keys.shape[1] != TOKENS_PER_ROW
        or keys.dtype != jnp.bfloat16
        or tuple(records.shape) != (keys.shape[0],)
        or records.dtype != jnp.int32
    ):
        return False
    try:
        _, _, page_size, _, _ = cache_layout(
            cache.shape,
            cache.dtype,
            page_stride=page_stride,
            head_dim=keys.shape[1],
        )
    except ValueError:
        return False
    return page_size in (128, 256)


def prepare_sorted_fp8(
    keys: jax.Array,
    columns: jax.Array,
    order: jax.Array,
    scales: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Quantize and reorder, yielding the native writer's exact [33, padded] layout."""
    count = keys.shape[0]
    padded = pl.cdiv(count, TOKENS_PER_ROW) * TOKENS_PER_ROW

    def kernel(key_ref, column_ref, order_ref, scale_ref, column_out, value_out):
        perm = order_ref[:]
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
            jnp.concatenate((packed, column_ref[:][None, :]), axis=0), perm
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
            pl.BlockSpec((padded, TOKENS_PER_ROW), lambda: (0, 0)),
            pl.BlockSpec((padded,), lambda: (0,)),
            pl.BlockSpec((padded,), lambda: (0,)),
            pl.BlockSpec((padded,), lambda: (0,)),
        ),
        out_specs=(pl.BlockSpec(), pl.BlockSpec()),
        interpret=pltpu.InterpretParams() if interpret else False,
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
    for output in range(order.shape[0] // TOKENS_PER_ROW):
        indices = order[output * TOKENS_PER_ROW : (output + 1) * TOKENS_PER_ROW]
        local = jnp.broadcast_to(
            indices[None, :] % TOKENS_PER_ROW, (values.shape[0], TOKENS_PER_ROW)
        )
        result = jnp.zeros(local.shape, values.dtype)
        for source in range(values.shape[1] // TOKENS_PER_ROW):
            part = jnp.take_along_axis(
                values[:, source * TOKENS_PER_ROW : (source + 1) * TOKENS_PER_ROW],
                local,
                axis=1,
            )
            result = jnp.where(
                indices[None, :] // TOKENS_PER_ROW == source, part, result
            )
        outputs.append(result)
    return jnp.concatenate(outputs, axis=1)
