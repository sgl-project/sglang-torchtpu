# SPDX-License-Identifier: Apache-2.0

"""V4.1 mHC post, bitwise equal to TorchTPU's lowering of the torch reference.

``out[t, j] = bf16(post[t, j] * x[t] + sum_i comb[t, i, j] * residual[t, i])``
(deepseek_v4_mhc.post -> post_torch_impl). TorchTPU hands XLA one
multiply + reduce fusion and one multiply + add + convert fusion; on TPU7x the
products and partial sums are each rounded to FP32 (no FMA) and the post term is
added last. The order of the four-term reduce is the emitter's choice and depends
on the row count, with no simple rule: the pairwise ``(c0 + c1) + (c2 + c3)`` at
``PAIR_ROWS``, the sequential ``((c0 + c1) + c2) + c3`` at ``SEQ_ROWS`` (both
measured against TorchTPU's compiled post, raw bits). This kernel does the same
FP32 operations in the same order on the VPU (no MXU dot), so its output is
bitwise equal at those row counts; other row counts are not served.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

M, D = 4, 5120
# Row counts at which TorchTPU's XLA lowering of the torch post sums pairwise / in
# sequence (TPU7x, libtpu of 2026-12).
PAIR_ROWS = frozenset({48, 72, 96, 136, 144, 160, 168, 240, 264, 272, 288})
SEQ_ROWS = frozenset(
    {1, 2, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}
    | {25, 27, 28, 30, 31, 32, 40, 56, 64, 80, 88, 104, 112, 128, 152, 176, 184}
    | {192, 200, 208, 216, 224, 232, 248, 256, 280}
    | (set(range(296, 513, 8)) - {408})
    | set(range(768, 2049, 128))
    | set(range(3072, 8193, 512))
)
# One (row, column) tile per four grid steps (one per output stream); the body is
# VPU-bound, so larger tiles amortize the per-step cost (1024 x 1280 at 4096
# rows, 96 x 2560 at 96 rows).
_TILE_ELEMENTS = 1024 * 1280
_MAX_COL_TILE = 2560
_VMEM_LIMIT_BYTES = 60 * 1024 * 1024


def sum_order(rows: int) -> str | None:
    """The measured sum order at ``rows``, or None where it was not measured."""
    if rows in PAIR_ROWS:
        return "pair"
    return "seq" if rows in SEQ_ROWS else None


def is_supported_shape(rows: int, mult: int, hidden: int) -> bool:
    return (
        mult == M
        and hidden == D
        and sum_order(rows) is not None
        and _row_tile(rows) is not None
    )


def _row_tile(rows: int) -> int | None:
    if rows <= 1024:
        return rows
    for tile in range(1024, 15, -16):
        if rows % tile == 0:
            return tile
    return None


def _col_tile(row_tile: int) -> int:
    cap = min(_MAX_COL_TILE, max(128, _TILE_ELEMENTS // row_tile))
    return max(t for t in range(128, cap + 1, 128) if D % t == 0)


def _post_kernel(
    order, x_ref, r0_ref, r1_ref, r2_ref, r3_ref, post_ref, comb_ref, o_ref
):
    """Grid step (row tile, column tile, j) writes output stream j of the tile.
    The inputs' block indices do not depend on j, so they are copied in once per
    tile; each step recomputes its FP32 operands from them."""
    j = pl.program_id(2)
    res_refs = (r0_ref, r1_ref, r2_ref, r3_ref)

    def stream(jj):
        comb = comb_ref[...]
        terms = [
            comb[:, i * M + jj : i * M + jj + 1] * res_refs[i][...].astype(jnp.float32)
            for i in range(M)
        ]
        if order == "pair":
            mixed = (terms[0] + terms[1]) + (terms[2] + terms[3])
        else:
            mixed = ((terms[0] + terms[1]) + terms[2]) + terms[3]
        scaled = post_ref[:, jj : jj + 1] * x_ref[...].astype(jnp.float32)
        o_ref[...] = (scaled + mixed).astype(o_ref.dtype)

    for jj in range(M):
        pl.when(j == jj)(functools.partial(stream, jj))


def exact_post_jax(
    x: jax.Array, residual: jax.Array, post_mix: jax.Array, comb: jax.Array
) -> jax.Array:
    """x [T, D] bf16, residual [T, M * D] bf16 (the [T, M, D] streams flattened),
    post_mix [T, M] f32, comb [T, M, M] f32 -> [T, M * D] bf16, in the sum order
    TorchTPU's lowering uses at T rows."""
    return exact_post(x, residual, post_mix, comb, sum_order(x.shape[0]))


def exact_post(x, residual, post_mix, comb, order):
    """exact_post_jax with an explicit sum order ("pair" or "seq")."""
    rows = x.shape[0]
    assert order in ("pair", "seq") and _row_tile(rows) is not None
    assert x.shape == (rows, D) and residual.shape == (rows, M * D)
    assert x.dtype == residual.dtype == jnp.bfloat16
    assert post_mix.shape == (rows, M) and comb.shape == (rows, M, M)
    row_tile = _row_tile(rows)
    col_tile = _col_tile(row_tile)
    cols = D // col_tile

    def res_spec(i):
        return pl.BlockSpec((row_tile, col_tile), lambda t, c, j: (t, i * cols + c))

    return pl.pallas_call(
        functools.partial(_post_kernel, order),
        grid=(rows // row_tile, cols, M),
        in_specs=[
            pl.BlockSpec((row_tile, col_tile), lambda t, c, j: (t, c)),
            *(res_spec(i) for i in range(M)),
            pl.BlockSpec((row_tile, M), lambda t, c, j: (t, 0)),
            pl.BlockSpec((row_tile, M * M), lambda t, c, j: (t, 0)),
        ],
        out_specs=pl.BlockSpec((row_tile, col_tile), lambda t, c, j: (t, j * cols + c)),
        out_shape=jax.ShapeDtypeStruct((rows, M * D), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary", "arbitrary"),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
    )(x, residual, residual, residual, residual, post_mix, comb.reshape(rows, M * M))
