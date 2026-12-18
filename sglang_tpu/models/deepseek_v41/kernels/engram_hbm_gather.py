# SPDX-License-Identifier: Apache-2.0
"""1-call Pallas async-DMA gather for packed DeepSeek-V4.1 Engram HBM shards (V-847).

Replaces XLA's ``gather_packed`` (two ``gather_fusion`` ops + 64-way one-hot
sum) at small verify buckets (``T <= 24``, below ``SC_MIN_TOKENS``) with one
4 MiB VMEM Pallas call that queues all aligned 8-row HBM DMAs upfront on two
shared semaphores and extracts each slot's payload + scale words in VMEM via
128-lane VPU shuffles. Strict 0.0 bit-exact for both FP8-word and MXFP4 packed
shards.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.dsv4.rope import _lane_gather

PACKED_LANES = 128
TILE_R = 8
# Covers c4 (6r, 12r, 18r) and c8 (24r) verify buckets with <= 72 slots
# (~0.6 MiB DMA scratch inside 4 MiB scoped VMEM cap); larger buckets fall back.
ENGRAM_GATHER_V1_MAX_TOKENS = 24
ENGRAM_GATHER_V1_MAX_SLOTS = 72
ENGRAM_GATHER_V1_VMEM_BYTES = 4 << 20


def _pin_hbm(arr: jax.Array) -> jax.Array:
    return pltpu.with_memory_space_constraint(arr, pltpu.HBM)


def can_use_pallas_gather(
    *,
    tokens: int,
    n_slots: int,
    raw_words: int,
    scale_words: int,
    table_rows: int,
    scale_rows: int,
) -> bool:
    """True when the 1-call aligned 8-row async-DMA gather applies safely."""
    return (
        0 < tokens <= ENGRAM_GATHER_V1_MAX_TOKENS
        and 0 < n_slots <= ENGRAM_GATHER_V1_MAX_SLOTS
        and raw_words > 0
        and scale_words > 0
        and raw_words + scale_words <= PACKED_LANES
        and PACKED_LANES % raw_words == 0
        and PACKED_LANES % scale_words == 0
        and table_rows >= TILE_R
        and table_rows % TILE_R == 0
        and scale_rows >= TILE_R
        and scale_rows % TILE_R == 0
    )


def engram_hbm_gather_owned_words(
    row: jax.Array,
    valid: jax.Array,
    table: jax.Array,
    scales: jax.Array,
    *,
    raw_words: int,
    scale_words: int,
    interpret: bool = False,
) -> jax.Array:
    """Gather and pack ``n_slots`` owned Engram rows from 128-lane packed HBM shards.

    Args:
      row: ``[n_slots]`` int32 logical row indices in ``[0, plan.rows)``.
      valid: ``[n_slots]`` bool or int32 validity mask (invalid slots get 0 payload,
        -1 scale words).
      table: ``[packed_raw_rows, 128]`` int32 packed payload shard (``rows % 8 == 0``).
      scales: ``[packed_sc_rows, 128]`` int32 packed scale shard (``rows % 8 == 0``).
      raw_words: int32 payload words per logical row (64 for FP8 words, 32 for MXFP4).
      scale_words: int32 scale words per logical row (2).

    Returns:
      ``[n_slots, raw_words + scale_words]`` int32 packed payload + scale words.
    """
    n_slots = int(row.shape[0])
    n_pad = ((n_slots + TILE_R - 1) // TILE_R) * TILE_R
    per_raw = PACKED_LANES // raw_words
    per_scale = PACKED_LANES // scale_words

    raw_rows = (row // per_raw).astype(jnp.int32)
    raw_subs = (row % per_raw).astype(jnp.int32)
    sc_rows = (row // per_scale).astype(jnp.int32)
    sc_subs = (row % per_scale).astype(jnp.int32)
    valid_i32 = valid.astype(jnp.int32)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)

    def kernel(
        raw_rows_smem,
        raw_subs_smem,
        sc_rows_smem,
        sc_subs_smem,
        valid_smem,
        table_hbm,
        scales_hbm,
        out_vmem,
        raw_buf,
        sc_buf,
        sems,
    ):
        raw_cps = []
        sc_cps = []
        for i in range(n_slots):
            r_row = raw_rows_smem[i]
            r_base = pl.multiple_of((r_row // TILE_R) * TILE_R, TILE_R)
            raw_cps.append(
                pltpu.make_async_copy(
                    table_hbm.at[pl.ds(r_base, TILE_R), :],
                    raw_buf.at[i],
                    sems.at[0],
                )
            )
            s_row = sc_rows_smem[i]
            s_base = pl.multiple_of((s_row // TILE_R) * TILE_R, TILE_R)
            sc_cps.append(
                pltpu.make_async_copy(
                    scales_hbm.at[pl.ds(s_base, TILE_R), :],
                    sc_buf.at[i],
                    sems.at[1],
                )
            )
        for cp in raw_cps:
            cp.start()
        for cp in sc_cps:
            cp.start()

        tile_rows = lax.broadcasted_iota(jnp.int32, (TILE_R, PACKED_LANES), 0)
        lanes = jnp.arange(PACKED_LANES, dtype=jnp.int32)
        is_raw_lane = lanes < raw_words

        for cp in raw_cps:
            cp.wait()
        for cp in sc_cps:
            cp.wait()

        out_vmem[...] = jnp.zeros((n_pad, PACKED_LANES), jnp.int32)
        for i in range(n_slots):
            r_off = raw_rows_smem[i] & (TILE_R - 1)
            raw_tile = raw_buf[i]
            raw_line = jnp.sum(
                jnp.where(tile_rows == r_off, raw_tile, 0), axis=0, keepdims=True
            )
            r_sub = raw_subs_smem[i]
            raw_shifted = _lane_gather(raw_line, (lanes + r_sub * raw_words) & 127)

            s_off = sc_rows_smem[i] & (TILE_R - 1)
            sc_tile = sc_buf[i]
            sc_line = jnp.sum(
                jnp.where(tile_rows == s_off, sc_tile, 0), axis=0, keepdims=True
            )
            s_sub = sc_subs_smem[i]
            sc_shifted = _lane_gather(
                sc_line, (s_sub * scale_words + (lanes - raw_words)) & 127
            )

            is_valid = valid_smem[i] != 0
            raw_masked = jnp.where(is_valid, raw_shifted, jnp.int32(0))
            sc_masked = jnp.where(is_valid, sc_shifted, jnp.int32(-1))
            combined = jnp.where(is_raw_lane[None, :], raw_masked, sc_masked)
            out_vmem[pl.ds(i, 1), :] = combined

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_pad, PACKED_LANES), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            in_specs=[hbm, hbm],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((n_slots, TILE_R, PACKED_LANES), jnp.int32),
                pltpu.VMEM((n_slots, TILE_R, PACKED_LANES), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=None
        if interpret
        else pltpu.CompilerParams(
            vmem_limit_bytes=ENGRAM_GATHER_V1_VMEM_BYTES,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"dsv41_engram_hbm_gather_s{n_slots}_w{raw_words}",
    )
    table_in = table if interpret else _pin_hbm(table)
    scales_in = scales if interpret else _pin_hbm(scales)
    packed = call(
        raw_rows,
        raw_subs,
        sc_rows,
        sc_subs,
        valid_i32,
        table_in,
        scales_in,
    )
    return packed[:n_slots, : raw_words + scale_words]
