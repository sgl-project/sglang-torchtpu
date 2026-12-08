# SPDX-License-Identifier: Apache-2.0
"""Exact embedding-row gather for small token counts.

``table[ids]`` for a BF16 ``[V, D]`` table and INT32 ``[T]`` ids. HBM slices of
a tiled table must start on a (sub)tile, so each token's row is fetched as the
aligned ``align``-row block that holds it (one DMA), and the
row is picked out in VMEM (all of a 16-token block's fetches in flight at
once) by selecting its FP32 bit pattern (BF16 -> FP32 is
exact; one non-zero term per sum), then written back as BF16: bitwise equal to
an exact gather for every finite value and signed zero. Used inside compiled
DeepSeek-V4.1 graphs under attention DP, where XLA's BF16 gather of the
unsharded embedding returned wrong rows (see compile_policy), so the lookup
otherwise runs as its own eager program every step.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BLOCK_TOKENS = 16


def _kernel(ids_ref, table, out_ref, buf, sem, *, align):
    i = pl.program_id(0)
    width = out_ref.shape[1]

    def fetch(j):
        row = ids_ref[i * BLOCK_TOKENS + j]
        start = pl.multiple_of((row // align) * align, align)
        return pltpu.make_async_copy(
            table.at[pl.ds(start, align)], buf.at[j], sem.at[j]
        )

    # All of the block's fetches are in flight at once: one DMA latency per
    # block rather than one per token.
    for j in range(BLOCK_TOKENS):
        fetch(j).start()
    rows = jax.lax.broadcasted_iota(jnp.int32, (align, width), 0)
    slots = jax.lax.broadcasted_iota(jnp.int32, (BLOCK_TOKENS, width), 0)
    acc = jnp.zeros((BLOCK_TOKENS, width), jnp.int32)
    for j in range(BLOCK_TOKENS):
        fetch(j).wait()
        offset = ids_ref[i * BLOCK_TOKENS + j] % align
        bits = pltpu.bitcast(buf[j].astype(jnp.float32), jnp.int32)
        picked = jnp.sum(jnp.where(rows == offset, bits, 0), axis=0, keepdims=True)
        acc = jnp.where(slots == j, picked, acc)
    out_ref[...] = pltpu.bitcast(acc, jnp.float32).astype(out_ref.dtype)


@functools.partial(jax.jit, static_argnames=("align",))
def embed_rows(table: jax.Array, ids: jax.Array, *, align: int = 2) -> jax.Array:
    """``table[ids]``: ``[T, D]`` rows of the BF16 ``[V, D]`` table.

    ``ids`` must be in ``[0, V)`` (callers clamp sentinels first); ``align``
    (rows per fetched block) must divide ``V``.
    """
    if table.ndim != 2 or ids.ndim != 1:
        raise ValueError(f"embed_rows needs [V, D] and [T]: {table.shape} {ids.shape}")
    if table.shape[0] % align:
        raise ValueError(f"table rows {table.shape[0]} must be a multiple of {align}")
    tokens = ids.shape[0]
    if not tokens:
        return jnp.zeros((0, table.shape[1]), table.dtype)
    blocks = pl.cdiv(tokens, BLOCK_TOKENS)
    padded = jnp.pad(ids.astype(jnp.int32), (0, blocks * BLOCK_TOKENS - tokens))
    out = pl.pallas_call(
        functools.partial(_kernel, align=align),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(blocks,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(
                (BLOCK_TOKENS, table.shape[1]), lambda i, ids: (i, 0)
            ),
            scratch_shapes=[
                pltpu.VMEM((BLOCK_TOKENS, align, table.shape[1]), table.dtype),
                pltpu.SemaphoreType.DMA((BLOCK_TOKENS,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(
            (blocks * BLOCK_TOKENS, table.shape[1]), table.dtype
        ),
        name="dsv41_embed_rows",
    )(padded, table)
    return out[:tokens]


def reference_embed_rows(table: jax.Array, ids: jax.Array) -> jax.Array:
    return jnp.take(table, ids, axis=0)
