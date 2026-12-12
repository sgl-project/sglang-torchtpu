# SPDX-License-Identifier: Apache-2.0
"""DCP top-k localization and left-compaction in one 2D TensorCore Pallas pass.

For a pooled indexer (``group = kpool``, e.g. 4), ``group`` consecutive entries
of a top-k row belong to the same pool (or the open-pool tail at the end of the
row, starting on a multiple-of-``group`` column) and therefore live in the same
global page and on the same DCP rank. Consequently, every kept entry's drop
count to its left is a multiple of ``group``, so the shift compaction network
starts at ``bit = group`` instead of ``1``.

The kernel reads 2D ``[tokens, width]`` directly from HBM (zero outer pad or
3D transpose when ``width % 128 == 0``), reads runtime ``dcp_rank`` from SMEM
(SPMD-compatible), computes the prefix drop count via an MXU bf16
upper-triangular matmul, runs the shift compaction network in VMEM, and writes
2D ``[tokens, out_width]`` directly to HBM.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BLOCK_TOKENS = 128
_LANES = 128
# upper: bf16[in_width, in_width] is staged in VMEM (2 * in_width^2 bytes).
# At in_width=4096, upper alone is 32 MiB and hits CompileTimeScopedVmemOom
# (36-40 MiB > 32 MiB scoped VMEM limit). Cap at 2560 (~12.5 MiB for upper)
# so wider top-k shapes fall back cleanly to localize_topk (SparseCore).
_MAX_IN_WIDTH = 2560


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def dcp_topk_compact_tc_supported(
    rows_shape: tuple[int, int],
    *,
    page_size: int,
    dcp_size: int,
    group: int = 1,
) -> bool:
    num_tokens, width = rows_shape
    in_width = -(-width // _LANES) * _LANES
    return (
        _is_pow2(group)
        and group <= _LANES
        and _is_pow2(page_size)
        and _is_pow2(dcp_size)
        and page_size % group == 0
        and width % group == 0
        and 0 < in_width <= _MAX_IN_WIDTH
        and num_tokens % 8 == 0
        and num_tokens > 0
    )


def _left(x, bit, width):
    return pltpu.roll(x, width - bit, 1)


def _kernel(
    rank_ref,
    rows_ref,
    upper_ref,
    out_ref,
    *,
    page_size: int,
    dcp_size: int,
    group: int,
):
    tb, width = rows_ref.shape
    page_shift = page_size.bit_length() - 1
    dcp_shift = dcp_size.bit_length() - 1
    page_mask = page_size - 1
    dcp_mask = dcp_size - 1
    rank = rank_ref[0]

    x = rows_ref[...]
    lane = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    chunk = x >> page_shift
    keep = jnp.logical_and(x >= 0, (chunk & dcp_mask) == rank)

    dropped = jnp.where(keep, 0.0, 1.0).astype(jnp.bfloat16)
    shift = jnp.dot(dropped, upper_ref[...], preferred_element_type=jnp.float32)
    shift = jnp.where(keep, shift.astype(jnp.int32), -1)

    local_x = ((x >> (page_shift + dcp_shift)) << page_shift) | (x & page_mask)
    vals = jnp.where(keep, local_x, -1)

    bit = group
    while bit < width:
        inside = lane < width - bit
        ls = _left(shift, bit, width)
        arrive = jnp.logical_and(inside, jnp.logical_and(ls >= 0, (ls & bit) != 0))
        stay = jnp.logical_and(shift >= 0, (shift & bit) == 0)
        vals = jnp.where(arrive, _left(vals, bit, width), jnp.where(stay, vals, -1))
        shift = jnp.where(arrive, ls, jnp.where(stay, shift, -1))
        bit *= 2

    out_width = out_ref.shape[1]
    copy_w = min(width, out_width)
    out_ref[:, :copy_w] = vals[:, :copy_w]
    if out_width > width:
        out_ref[:, width:] = jnp.full((tb, out_width - width), -1, jnp.int32)


@functools.partial(
    jax.jit, static_argnames=("page_size", "dcp_size", "group", "out_width")
)
def dcp_topk_compact_tc(
    rows: jax.Array,  # i32[num_tokens, width]
    dcp_rank: jax.Array,  # i32[1] or scalar
    *,
    page_size: int,
    dcp_size: int,
    group: int = 1,
    out_width: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Localize and left-compact ``rows`` in one 2D TensorCore Pallas pass.

    Returns ``(packed i32[num_tokens, out_width], owns bool[num_tokens])``.
    """
    num_tokens, width = rows.shape
    target_width = width if out_width is None else out_width
    in_width = -(-width // _LANES) * _LANES
    out_pad_width = -(-target_width // _LANES) * _LANES
    in_rows = rows.astype(jnp.int32)
    if in_width > width:
        in_rows = jnp.pad(in_rows, ((0, 0), (0, in_width - width)), constant_values=-1)
    tb = min(_BLOCK_TOKENS, num_tokens)
    while num_tokens % tb:
        tb //= 2
    upper = jnp.triu(jnp.ones((in_width, in_width), jnp.bfloat16))
    rank_arr = dcp_rank.astype(jnp.int32).reshape(1)
    packed = pl.pallas_call(
        functools.partial(_kernel, page_size=page_size, dcp_size=dcp_size, group=group),
        out_shape=jax.ShapeDtypeStruct((num_tokens, out_pad_width), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tokens // tb,),
            in_specs=[
                pl.BlockSpec((tb, in_width), lambda i, _: (i, 0)),
                pl.BlockSpec(
                    (in_width, in_width),
                    lambda i, _: (0, 0),
                    pipeline_mode=pl.Buffered(1),
                ),
            ],
            out_specs=pl.BlockSpec((tb, out_pad_width), lambda i, _: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="dcp_topk_compact_tc",
    )(rank_arr, in_rows, upper)
    if out_pad_width > target_width:
        packed = packed[:, :target_width]
    return packed, packed[:, 0] >= 0
