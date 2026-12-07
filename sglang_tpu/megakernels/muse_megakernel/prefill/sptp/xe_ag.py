# SPDX-License-Identifier: Apache-2.0
"""The gathered expert input dequantized to bf16 row by row by a Pallas pass, written in the MoE's
row-tiled lhs layout. XLA dequantized the whole [T, He] after the AG into a transposed layout and
a SparseCore layout conversion: ~40 us / layer, exposed between the AG and the MoE."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def xe_unpack_gathered_call(rows: int, cols: int, tp: int, tm: int):
    """(gathered e4m3 [rows, cols / 128, 128] row tiles, xs_all [rows] f32, both rank-major) ->
    bf16 [rows, cols / 128, 128], dequantized row by row (scales from SMEM: a scalar operand per
    row)."""
    nk = cols // 128
    sub = rows // tp
    bm = min(tm, sub)
    if rows % tp or sub % bm or bm % 8 or nk % 4:
        raise ValueError(f"xe unpack: {rows} rows of {tp} ranks, {bm}-row steps")
    nb = sub // bm

    def kernel(s_ref, x_ref, o_ref):
        base = (pl.program_id(0) * nb + pl.program_id(1)) * bm

        def row(r, carry):
            v = x_ref[r].astype(jnp.float32) * s_ref[base + r]
            o_ref[r] = v.astype(jnp.bfloat16)
            return carry

        jax.lax.fori_loop(0, bm, row, 0, unroll=8)

    def call(gathered: jax.Array, xs_all: jax.Array) -> jax.Array:
        blk = pl.BlockSpec((bm, nk, 128), lambda r, i, s: (r * nb + i, 0, 0))
        return pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(tp, nb),
                in_specs=[blk],
                out_specs=blk,
            ),
            out_shape=jax.ShapeDtypeStruct((rows, nk, 128), jnp.bfloat16),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel")
            ),
            name=f"muse_sptp_xe_unpack_rows_t{rows}_n1_j0_m{bm}",
        )(xs_all.reshape(rows), gathered.reshape(rows, nk, 128))

    return call
