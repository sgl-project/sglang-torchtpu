# SPDX-License-Identifier: Apache-2.0
"""DCP-localized ``localize_topk`` as one Pallas pass on ``kpool`` planes.

For a pooled indexer (``group = kpool``, e.g. 4), ``group`` consecutive entries
of a top-k row belong to the same pool (or the open-pool tail at the end of the
row, starting on a multiple-of-``group`` column) and therefore live in the same
global page and on the same DCP rank.

The rows enter as ``group`` planes of one entry per pool
(``[group, tokens, lane_pools]``); the kernel reads runtime ``dcp_rank`` from
SMEM (SPMD-compatible), checks ownership on plane 0, localizes all ``group``
planes in place, computes the prefix count via an MXU bf16 upper-triangular
matmul, and runs the shift compaction network over pools in VMEM.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BLOCK_TOKENS = 64
_LANES = 128


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def supported(
    rows_shape: tuple[int, int], *, page_size: int, dcp_size: int, group: int
) -> bool:
    num_tokens, width = rows_shape
    return (
        _is_pow2(group)
        and _is_pow2(page_size)
        and _is_pow2(dcp_size)
        and page_size % group == 0
        and width % group == 0
        and num_tokens % 8 == 0
        and num_tokens > 0
    )


def _left(x, bit, width):
    return pltpu.roll(x, width - bit, 1)


def _kernel(
    rank_ref,
    planes_ref,
    upper_ref,
    out_ref,
    *,
    page_size: int,
    dcp_size: int,
):
    group, _, pools = planes_ref.shape
    page_shift = page_size.bit_length() - 1
    dcp_shift = dcp_size.bit_length() - 1
    page_mask = page_size - 1
    dcp_mask = dcp_size - 1
    rank = rank_ref[0]

    head = planes_ref[0]
    lane = lax.broadcasted_iota(jnp.int32, head.shape, 1)
    chunk = head >> page_shift
    keep = jnp.logical_and(head >= 0, (chunk & dcp_mask) == rank)

    dropped = jnp.where(keep, 0.0, 1.0).astype(jnp.bfloat16)
    shift = jnp.dot(dropped, upper_ref[...], preferred_element_type=jnp.float32)
    shift = jnp.where(keep, shift.astype(jnp.int32), -1)

    planes = []
    for r in range(group):
        p = planes_ref[r]
        local_p = ((p >> (page_shift + dcp_shift)) << page_shift) | (p & page_mask)
        planes.append(jnp.where(jnp.logical_and(keep, p >= 0), local_p, -1))

    bit = 1
    while bit < pools:
        inside = lane < pools - bit
        ls = _left(shift, bit, pools)
        arrive = jnp.logical_and(inside, jnp.logical_and(ls >= 0, (ls & bit) != 0))
        stay = jnp.logical_and(shift >= 0, (shift & bit) == 0)
        planes = [
            jnp.where(arrive, _left(p, bit, pools), jnp.where(stay, p, -1))
            for p in planes
        ]
        shift = jnp.where(arrive, ls, jnp.where(stay, shift, -1))
        bit *= 2

    out_pools = out_ref.shape[2]
    for r in range(group):
        out_ref[r, :, :pools] = planes[r]
        if out_pools > pools:
            out_ref[r, :, pools:] = jnp.full(
                (head.shape[0], out_pools - pools), -1, jnp.int32
            )


@functools.partial(
    jax.jit, static_argnames=("page_size", "dcp_size", "group", "out_width")
)
def owned_rows_kernel_dcp(
    rows: jax.Array,  # i32[num_tokens, width]
    dcp_rank: jax.Array,  # i32[1] or scalar
    *,
    page_size: int,
    dcp_size: int,
    group: int,
    out_width: int,
) -> tuple[jax.Array, jax.Array]:
    """Localize and left-compact ``rows`` in one Pallas pass on ``group`` planes.

    Returns ``(packed i32[num_tokens, out_width], owns bool[num_tokens])``.
    """
    num_tokens, width = rows.shape
    pools = width // group
    lane_pools = -(-pools // _LANES) * _LANES
    out_pools = max(-(-(out_width // group) // _LANES) * _LANES, lane_pools)
    planes = jnp.pad(
        rows.astype(jnp.int32).reshape(num_tokens, pools, group),
        ((0, 0), (0, lane_pools - pools), (0, 0)),
        constant_values=-1,
    ).transpose(2, 0, 1)
    tb = min(_BLOCK_TOKENS, num_tokens)
    while num_tokens % tb:
        tb //= 2
    upper = jnp.triu(jnp.ones((lane_pools, lane_pools), jnp.bfloat16))
    rank_arr = dcp_rank.astype(jnp.int32).reshape(1)
    out = pl.pallas_call(
        functools.partial(_kernel, page_size=page_size, dcp_size=dcp_size),
        out_shape=jax.ShapeDtypeStruct((group, num_tokens, out_pools), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tokens // tb,),
            in_specs=[
                pl.BlockSpec((group, tb, lane_pools), lambda i, _: (0, i, 0)),
                pl.BlockSpec(
                    (lane_pools, lane_pools),
                    lambda i, _: (0, 0),
                    pipeline_mode=pl.Buffered(1),
                ),
            ],
            out_specs=pl.BlockSpec((group, tb, out_pools), lambda i, _: (0, i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="dsa_owned_rows_dcp",
    )(rank_arr, planes, upper)
    packed = out.transpose(1, 2, 0).reshape(num_tokens, out_pools * group)[
        :, :out_width
    ]
    return packed, packed[:, 0] >= 0
