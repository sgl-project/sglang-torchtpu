# SPDX-License-Identifier: Apache-2.0
"""Fused H1 Pre-L01 verify prologue kernels for DeepSeek-V4.1 on TPU7x.

100%-bitwise TensorCore Pallas kernels that collapse the fragmented pre-L01
verify prologue:

1. ``verify_rope_prep_pallas`` / ``verify_rope_prep_pair_pallas``:
   Gather each lane-packed FP32 ``[P, 128]`` RoPE table once per verify step
   (using aligned 8-row HBM DMAs on 1 shared semaphore per table) and derive
   all five consumer views in VMEM: ``rope_rows [T, 64]``, ``rope_rows_even
   [T, 64]`` (for ratio-2 compressor ``group_pos = pos - (pos & 1)`` with zero
   extra HBM reads), ``rope_rows_padded [g, 64]`` (position-0 padded for
   segment MK ``prepare_step``), ``inv_rope [T, 2, 128]``, and
   ``inv_rope_padded [g, 2, 128]``.

2. ``verify_meta_prep_pallas`` / ``verify_meta_and_rope_prep_pallas``:
   Fuse ``_row_fields_tensors`` + ``ring_window_pages`` +
   ``prepare_swa_metadata`` + ``~valid`` record masking into one
   ``(8, 128)``-tiled Pallas call. Computes ring SWA block IDs directly from
   the closed-form ring formula without materializing a ``[B, ring_columns]``
   HBM table or launching a separate window-block DMA kernel. The combined
   ``verify_meta_and_rope_prep_pallas`` overlaps both RoPE tables' HBM DMAs
   with the metadata VMEM compute (zero dependency on ``token_map``).

3. ``verify_engram_hash_pallas``:
   Fuse ``batch_windows`` + ``hash_windows`` (Engram device-history verify
   hashing) into one Pallas call that gathers only the ``T + B * (N - 1)``
   unique token-map entries in a single ``jnp.take`` and runs the 4-limb
   64-bit product, rolling XOR, and exact 6-step ``top24`` modulo-prime
   reduction in VMEM vector registers (with pre-packable constant tiles).

All outputs match their unfused XLA references bit for bit (``max_abs = 0.0``).
"""

# PEP 563 must stay off so cpu_export_jax_op sees real jax.Array annotations.

import functools
import logging
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.dsv4.rope import LANE, ROPE_DIM, _lane_gather, cos_sin_positions, cos_sin_rows

logger = logging.getLogger(__name__)

# Hardware tile constants for TPU7x VMEM / HBM alignment.
_TILE_R = 8
_TILE_C = 128
_SWA_PAGE_TOKENS = 64
_SWA_WINDOW_TOKENS = 128
_RING_PAGES = 4
_RESERVED_PAGES = 4
_LIMB_BITS = 15
_LIMBS = 4

# Maximum verify shapes admitted by the single-tile Pallas prologue kernels.
VERIFY_PREP_MAX_TOKENS = 64
VERIFY_PREP_MAX_REQUESTS = 16


def _pad16(tokens: int) -> int:
    return ((tokens + 15) // 16) * 16


def _pad8(tokens: int) -> int:
    return ((tokens + 7) // 8) * 8


def _swa_window_columns(tokens: int, page_size: int = _SWA_PAGE_TOKENS) -> int:
    return (tokens + _SWA_WINDOW_TOKENS + page_size - 1) // page_size + 1


def _rotation_jax(rows: jax.Array) -> jax.Array:
    """Reference ``[T, 2, 128]`` inverse-RoPE rotation from ``[T, 64]`` rows."""
    half = ROPE_DIM // 2
    tokens = rows.shape[0]
    cos = jnp.concatenate(
        (
            jnp.ones((tokens, _TILE_C - ROPE_DIM), jnp.float32),
            jnp.repeat(rows[:, :half], 2, axis=1),
        ),
        axis=1,
    )
    sin = jnp.repeat(rows[:, half:], 2, axis=1)
    sin = sin * jnp.where(jnp.arange(ROPE_DIM) % 2 == 0, 1.0, -1.0).astype(jnp.float32)
    sin = jnp.concatenate(
        (jnp.zeros((tokens, _TILE_C - ROPE_DIM), jnp.float32), sin),
        axis=1,
    )
    return jnp.stack((cos, sin), axis=1).astype(jnp.float32)


def _even_positions_jax(positions: jax.Array) -> jax.Array:
    """``torch.where(pos % 2 == 1, pos - 1, pos)`` in int32."""
    p = positions.astype(jnp.int32)
    return jnp.where((p & 1) == 1, p - 1, p)


# =============================================================================
# 1. RoPE 6x -> 1x Deduplicated Prep (JAX fallback + Pallas TPU7x kernels)
# =============================================================================


def verify_rope_prep_jax(
    table: jax.Array, positions: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX bitwise equivalent of ``verify_rope_prep_pallas``.

    Returns ``(rope_rows [T, 64], rope_rows_even [T, 64], rope_rows_padded [g, 64],
    inv_rope [T, 2, 128], inv_rope_padded [g, 2, 128])`` from one gather of the
    lane-packed ``table [P, 128]`` (or plain ``[max_pos, 64]``).
    """
    t = positions.shape[0]
    g = _pad16(t)
    pos32 = positions.astype(jnp.int32)
    if table.ndim == 2 and table.shape[-1] == LANE:
        max_pos = cos_sin_positions(table)
        p_clip = jnp.clip(pos32, 0, max_pos - 1)
        lane_rows = jnp.take(table, p_clip // 2, axis=0).astype(jnp.float32)
        odd = ((p_clip & 1) == 1)[:, None]
        rope_rows = jnp.where(odd, lane_rows[:, ROPE_DIM:], lane_rows[:, :ROPE_DIM])
        # Exact identity for all int32 p: clip(where(p&1, p-1, p), 0, 2P-1) // 2
        # == clip(p, 0, 2P-1) // 2, and its parity is odd iff p >= 2P.
        even_odd = (pos32 >= max_pos)[:, None]
        rope_rows_even = jnp.where(
            even_odd, lane_rows[:, ROPE_DIM:], lane_rows[:, :ROPE_DIM]
        )
        row0 = table[0, :ROPE_DIM].astype(jnp.float32)
        if g > t:
            pad_tail = jnp.broadcast_to(row0[None, :], (g - t, ROPE_DIM))
            rope_rows_padded = jnp.concatenate((rope_rows, pad_tail), axis=0)
        else:
            rope_rows_padded = rope_rows
    else:
        rope_rows = cos_sin_rows(table, pos32).astype(jnp.float32)
        rope_rows_even = cos_sin_rows(table, _even_positions_jax(pos32)).astype(
            jnp.float32
        )
        rope_rows_padded = cos_sin_rows(
            table, jnp.pad(pos32, ((0, g - t),))
        ).astype(jnp.float32)
    inv_rope = _rotation_jax(rope_rows)
    inv_rope_padded = jnp.pad(inv_rope, ((0, g - t), (0, 0), (0, 0)))
    return rope_rows, rope_rows_even, rope_rows_padded, inv_rope, inv_rope_padded


def _rope_vmem_from_fetched(
    gathered_bits: jax.Array,  # [g, 128] int32 bitcast of f32 lane rows
    odd_mask: jax.Array,  # [g, 128] or [g, 1] bool
    even_odd_mask: jax.Array,  # [g, 128] or [g, 1] bool
    real_mask: jax.Array,  # [g, 1] bool: row < T
) -> tuple[jax.Array, jax.Array]:
    """Build packed ``[g, 128]`` f32 (``[rope_rows_padded | rope_rows_even]``)
    and ``[2 * g, 128]`` f32 interleaved ``inv_rope_padded`` in VMEM."""
    g = gathered_bits.shape[0]
    lanes = jnp.arange(_TILE_C, dtype=jnp.int32)
    swap_idx = (lanes + ROPE_DIM) % _TILE_C
    low_bits = gathered_bits
    high_bits = _lane_gather(gathered_bits, swap_idx)

    in_first = (lanes < ROPE_DIM)[None, :]
    first_bits = jnp.where(odd_mask, high_bits, low_bits)
    second_bits = jnp.where(even_odd_mask, low_bits, high_bits)
    packed_f32 = pltpu.bitcast(
        jnp.where(in_first, first_bits, second_bits), jnp.float32
    )

    cos_src = jnp.where(lanes < ROPE_DIM, 0, (lanes - ROPE_DIM) // 2)
    sin_src = jnp.where(
        lanes < ROPE_DIM, 0, (ROPE_DIM // 2) + (lanes - ROPE_DIM) // 2
    )
    cos_vals = _lane_gather(packed_f32, cos_src)
    sin_vals = _lane_gather(packed_f32, sin_src)
    sign = jnp.where((lanes & 1) == 0, 1.0, -1.0).astype(jnp.float32)[None, :]
    cos_row = jnp.where(
        real_mask, jnp.where(in_first, jnp.float32(1.0), cos_vals), jnp.float32(0.0)
    )
    sin_row = jnp.where(
        real_mask,
        jnp.where(in_first, jnp.float32(0.0), sin_vals * sign),
        jnp.float32(0.0),
    )
    inv_interleaved = jnp.stack((cos_row, sin_row), axis=1).reshape(2 * g, _TILE_C)
    return packed_f32, inv_interleaved


def _start_rope_table_dmas(pos_ref, table_ref, buf_ref, sem, *, tokens: int, max_pos: int):
    """Queue ``tokens + 1`` aligned 8-row HBM->VMEM DMAs on ONE shared semaphore."""
    copies = []
    for t in range(tokens):
        p = pos_ref[t]
        row_idx = jnp.clip(p, 0, max_pos - 1) // 2
        start = pl.multiple_of((row_idx // _TILE_R) * _TILE_R, _TILE_R)
        copies.append(
            pltpu.make_async_copy(
                table_ref.at[pl.ds(start, _TILE_R), :], buf_ref.at[t], sem
            )
        )
    copies.append(
        pltpu.make_async_copy(
            table_ref.at[pl.ds(0, _TILE_R), :], buf_ref.at[tokens], sem
        )
    )
    for c in copies:
        c.start()
    return copies


def _finish_rope_table_vmem(
    copies, pos_ref, buf_ref, *, tokens: int, g: int, max_pos: int
) -> tuple[jax.Array, jax.Array]:
    """Wait on a table's DMAs and assemble ``(packed_f32 [g, 128], inv [2*g, 128])``."""
    for c in copies:
        c.wait()
    tile_rows = lax.broadcasted_iota(jnp.int32, (_TILE_R, _TILE_C), 0)
    slot_col = lax.broadcasted_iota(jnp.int32, (g, 1), 0)
    real_mask = slot_col < tokens

    rows = []
    odd_rows = []
    even_odd_rows = []
    for t in range(tokens):
        p = pos_ref[t]
        p_clip = jnp.clip(p, 0, max_pos - 1)
        offset = (p_clip // 2) % _TILE_R
        bits = pltpu.bitcast(buf_ref[t], jnp.int32)
        rows.append(
            jnp.sum(jnp.where(tile_rows == offset, bits, 0), axis=0, keepdims=True)
        )
        odd_rows.append(jnp.broadcast_to((p_clip & 1), (1, _TILE_C)))
        even_odd_rows.append(
            jnp.broadcast_to((p >= max_pos).astype(jnp.int32), (1, _TILE_C))
        )
    if g > tokens:
        row0_bits = pltpu.bitcast(buf_ref[tokens], jnp.int32)
        picked0 = jnp.sum(
            jnp.where(tile_rows == 0, row0_bits, 0), axis=0, keepdims=True
        )
        rows.append(jnp.broadcast_to(picked0, (g - tokens, _TILE_C)))
        zeros_pad = jnp.zeros((g - tokens, _TILE_C), jnp.int32)
        odd_rows.append(zeros_pad)
        even_odd_rows.append(zeros_pad)

    acc = jnp.concatenate(rows, axis=0)
    odd_m = jnp.concatenate(odd_rows, axis=0) != 0
    even_odd_m = jnp.concatenate(even_odd_rows, axis=0) != 0
    return _rope_vmem_from_fetched(acc, odd_m, even_odd_m, real_mask)


def _unpack_rope_bundle(packed: jax.Array, inv_flat: jax.Array, *, tokens: int, g: int):
    r_pad = packed[:, :ROPE_DIM]
    inv_pad = inv_flat.reshape(g, 2, _TILE_C)
    return r_pad[:tokens], packed[:tokens, ROPE_DIM:], r_pad, inv_pad[:tokens], inv_pad


def can_use_rope_pallas(table: jax.Array, tokens: int) -> bool:
    return (
        table.ndim == 2
        and table.shape[1] == LANE
        and table.shape[0] >= _TILE_R
        and table.shape[0] % _TILE_R == 0
        and 0 < tokens <= VERIFY_PREP_MAX_TOKENS
    )


@functools.partial(jax.jit, static_argnames=("interpret",))
def verify_rope_prep_pallas(
    table: jax.Array,
    positions: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-table Pallas RoPE gather + inverse-rotation prep (100% bitwise)."""
    tokens = positions.shape[0]
    if not can_use_rope_pallas(table, tokens):
        return verify_rope_prep_jax(table, positions)
    g = _pad16(tokens)
    max_pos = 2 * table.shape[0]
    pos32 = positions.astype(jnp.int32)

    def kernel(pos_ref, table_ref, packed_out_ref, inv_out_ref, buf_ref, sem_ref):
        copies = _start_rope_table_dmas(
            pos_ref, table_ref, buf_ref, sem_ref.at[0], tokens=tokens, max_pos=max_pos
        )
        packed_f32, inv_f32 = _finish_rope_table_vmem(
            copies, pos_ref, buf_ref, tokens=tokens, g=g, max_pos=max_pos
        )
        packed_out_ref[...] = packed_f32
        inv_out_ref[...] = inv_f32

    packed, inv_flat = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=[
                pl.BlockSpec((g, _TILE_C), lambda i, p: (0, 0)),
                pl.BlockSpec((2 * g, _TILE_C), lambda i, p: (0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((tokens + 1, _TILE_R, _TILE_C), jnp.float32),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((2 * g, _TILE_C), jnp.float32),
        ],
        interpret=interpret,
        name="dsv41_verify_rope_prep",
    )(pos32, table.astype(jnp.float32))
    return _unpack_rope_bundle(packed, inv_flat, tokens=tokens, g=g)


@functools.partial(jax.jit, static_argnames=("interpret",))
def verify_rope_prep_pair_pallas(
    table_0: jax.Array,
    table_c: jax.Array,
    positions: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
]:
    """Gather both ``table_0`` (L0-1) and ``table_c`` (L2-39) in ONE Pallas call
    on 2 shared DMA semaphores with all DMAs overlapped concurrently."""
    tokens = positions.shape[0]
    if not (can_use_rope_pallas(table_0, tokens) and can_use_rope_pallas(table_c, tokens)):
        return (
            verify_rope_prep_jax(table_0, positions),
            verify_rope_prep_jax(table_c, positions),
        )
    g = _pad16(tokens)
    max_pos_0 = 2 * table_0.shape[0]
    max_pos_c = 2 * table_c.shape[0]
    pos32 = positions.astype(jnp.int32)
    n_slots = tokens + 1

    def kernel(
        pos_ref,
        t0_ref,
        tc_ref,
        p0_out,
        i0_out,
        pc_out,
        ic_out,
        buf0_ref,
        bufc_ref,
        sem_ref,
    ):
        copies_0 = _start_rope_table_dmas(
            pos_ref, t0_ref, buf0_ref, sem_ref.at[0], tokens=tokens, max_pos=max_pos_0
        )
        copies_c = _start_rope_table_dmas(
            pos_ref, tc_ref, bufc_ref, sem_ref.at[1], tokens=tokens, max_pos=max_pos_c
        )
        p0, i0 = _finish_rope_table_vmem(
            copies_0, pos_ref, buf0_ref, tokens=tokens, g=g, max_pos=max_pos_0
        )
        pc, ic = _finish_rope_table_vmem(
            copies_c, pos_ref, bufc_ref, tokens=tokens, g=g, max_pos=max_pos_c
        )
        p0_out[...] = p0
        i0_out[...] = i0
        pc_out[...] = pc
        ic_out[...] = ic

    p0, i0, pc, ic = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec((g, _TILE_C), lambda i, p: (0, 0)),
                pl.BlockSpec((2 * g, _TILE_C), lambda i, p: (0, 0)),
                pl.BlockSpec((g, _TILE_C), lambda i, p: (0, 0)),
                pl.BlockSpec((2 * g, _TILE_C), lambda i, p: (0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((n_slots, _TILE_R, _TILE_C), jnp.float32),
                pltpu.VMEM((n_slots, _TILE_R, _TILE_C), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((2 * g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((2 * g, _TILE_C), jnp.float32),
        ],
        interpret=interpret,
        name="dsv41_verify_rope_prep_pair",
    )(pos32, table_0.astype(jnp.float32), table_c.astype(jnp.float32))
    return (
        _unpack_rope_bundle(p0, i0, tokens=tokens, g=g),
        _unpack_rope_bundle(pc, ic, tokens=tokens, g=g),
    )


# =============================================================================
# 2. Verify Metadata Prep (Row Fields + Ring SWA Metadata -> 1 Pallas Kernel)
# =============================================================================


def verify_meta_prep_jax(
    positions: jax.Array,
    out_cache_loc: jax.Array,
    host_rows: jax.Array,
    req_pool_indices: jax.Array,
    query_start_loc: jax.Array,
    swa_minimum: jax.Array,
    *,
    ring_columns: int,
    ratios: Sequence[int] = (1, 2),
    non_causal: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    tuple[tuple[jax.Array, jax.Array], ...],
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Pure-JAX bitwise reference for ``verify_meta_prep_pallas``."""
    t = positions.shape[0]
    b = req_pool_indices.shape[0]
    pos = positions.astype(jnp.int32)
    out_loc = out_cache_loc.astype(jnp.int32)
    hrows = host_rows.astype(jnp.int32)
    slots = req_pool_indices.astype(jnp.int32)
    starts = query_start_loc.astype(jnp.int32)
    minimum = swa_minimum.astype(jnp.int32)

    valid = (hrows >= 0) & (out_loc > 0)
    token_rows = jnp.where(valid, hrows, -1)
    token_req_pool = jnp.where(valid, slots[jnp.maximum(token_rows, 0)], 0)

    low_list = []
    seq = pos + 1
    for ratio in ratios:
        completes = ((seq % ratio) == 0) & valid
        low_out = jnp.where(completes, out_loc // ratio, -1)
        low_len = jnp.where(valid, seq // ratio, 0)
        low_list.append((low_out, low_len))

    first = pos[jnp.minimum(starts[:-1], t - 1)]
    count = starts[1:] - starts[:-1]
    left = jnp.where(count > 0, jnp.maximum(first - (128 if non_causal else 127), 0), 0)
    right = jnp.where(count > 0, first + count, 0)
    first_page = left // _SWA_PAGE_TOKENS
    cols = _swa_window_columns(t, _SWA_PAGE_TOKENS)
    logical_pages = first_page[:, None] + jnp.arange(cols, dtype=jnp.int32)[None, :]
    clamped_lp = jnp.minimum(logical_pages, ring_columns - 1)
    blocks = slots[:, None] * _RING_PAGES + _RESERVED_PAGES + (clamped_lp % _RING_PAGES)
    visible = (
        (count[:, None] > 0)
        & (logical_pages < ring_columns)
        & (logical_pages * _SWA_PAGE_TOKENS < right[:, None])
    )
    swa_meta = jnp.concatenate(
        (
            (first_page * _SWA_PAGE_TOKENS)[:, None],
            minimum[:, None],
            jnp.where(visible, blocks, 0),
        ),
        axis=1,
    ).astype(jnp.int32)
    swa_bounds = jnp.stack((left, right), axis=1).astype(jnp.int32)

    ends = starts[1:] - starts[0]
    tok_idx = jnp.arange(t, dtype=jnp.int32)
    req = jnp.minimum(
        jnp.sum(ends[None, :] <= tok_idx[:, None], axis=1, dtype=jnp.int32), b - 1
    )
    cur_col = jnp.minimum(pos // _SWA_PAGE_TOKENS, ring_columns - 1)
    cur_blocks = slots[req] * _RING_PAGES + _RESERVED_PAGES + (cur_col % _RING_PAGES)
    raw_records = cur_blocks * _SWA_PAGE_TOKENS + (pos % _SWA_PAGE_TOKENS)
    swa_write_records = jnp.where((tok_idx < starts[-1]) & valid, raw_records, -1).astype(
        jnp.int32
    )
    return (
        token_rows,
        token_req_pool,
        valid,
        tuple(low_list),
        swa_meta,
        swa_bounds,
        swa_write_records,
    )


def can_use_meta_pallas(
    tokens: int, requests: int, ring_columns: int, ratios: Sequence[int]
) -> bool:
    cols = _swa_window_columns(tokens, _SWA_PAGE_TOKENS)
    return (
        0 < tokens <= VERIFY_PREP_MAX_TOKENS
        and 0 < requests <= VERIFY_PREP_MAX_REQUESTS
        and ring_columns > 0
        and len(ratios) <= 2
        and requests * (2 + cols) <= _TILE_C
    )


def _meta_pack_vmem(
    pos_ref,
    out_loc_ref,
    hrows_ref,
    slots_ref,
    starts_ref,
    min_ref,
    *,
    tokens: int,
    requests: int,
    ring_columns: int,
    ratios: tuple[int, ...],
    non_causal: bool,
) -> jax.Array:
    """Compute all verify row fields + ring SWA metadata into ONE ``[8, 128]`` int32 tile.

    Tile row layout (all lanes 0..127 int32):
      row 0 [0:T]: token_rows
      row 1 [0:T]: token_req_pool
      row 2 [0:T]: valid (0/1)
      row 3 [0:T]: swa_write_records
      row 4 [0:T]: low_ratio[0].out_loc   | [64:64+T]: low_ratio[0].lengths
      row 5 [0:T]: low_ratio[1].out_loc   | [64:64+T]: low_ratio[1].lengths
      row 6 [0:B*(2+C)]: swa_meta.reshape(-1)
      row 7 [0:2*B]: swa_bounds.reshape(-1)
    """
    cols = _swa_window_columns(tokens, _SWA_PAGE_TOKENS)
    meta_stride = 2 + cols
    lanes = lax.broadcasted_iota(jnp.int32, (1, _TILE_C), 1)

    pos_v = jnp.zeros((1, _TILE_C), jnp.int32)
    out_loc_v = jnp.zeros((1, _TILE_C), jnp.int32)
    hrows_v = jnp.full((1, _TILE_C), -1, jnp.int32)
    for t in range(tokens):
        pos_v = jnp.where(lanes == t, pos_ref[t], pos_v)
        out_loc_v = jnp.where(lanes == t, out_loc_ref[t], out_loc_v)
        hrows_v = jnp.where(lanes == t, hrows_ref[t], hrows_v)

    s_start0 = starts_ref[0]
    s_total = starts_ref[requests]
    req_ends = [starts_ref[r + 1] - s_start0 for r in range(requests)]
    req_slots = [slots_ref[r] for r in range(requests)]

    # Vectorized slot lookups across all 128 lanes in O(requests) VPU ops.
    hrows_c = jnp.maximum(hrows_v, 0)
    tok_slot_v = jnp.full((1, _TILE_C), req_slots[0], jnp.int32)
    for r in range(1, requests):
        tok_slot_v = jnp.where(hrows_c == r, req_slots[r], tok_slot_v)

    cnt_ge = jnp.zeros((1, _TILE_C), jnp.int32)
    for r in range(requests):
        cnt_ge = cnt_ge + (req_ends[r] <= lanes).astype(jnp.int32)
    req_t_v = jnp.minimum(cnt_ge, requests - 1)
    cur_slot_v = jnp.full((1, _TILE_C), req_slots[0], jnp.int32)
    for r in range(1, requests):
        cur_slot_v = jnp.where(req_t_v == r, req_slots[r], cur_slot_v)

    valid_b = (hrows_v >= 0) & (out_loc_v > 0) & (lanes < tokens)
    token_rows_v = jnp.where(valid_b, hrows_v, -1)
    token_req_pool_v = jnp.where(valid_b, tok_slot_v, 0)
    valid_i = valid_b.astype(jnp.int32)

    cur_col = jnp.minimum(pos_v // _SWA_PAGE_TOKENS, ring_columns - 1)
    cur_blk = cur_slot_v * _RING_PAGES + _RESERVED_PAGES + (cur_col % _RING_PAGES)
    raw_rec = cur_blk * _SWA_PAGE_TOKENS + (pos_v % _SWA_PAGE_TOKENS)
    swa_rec_v = jnp.where((lanes < s_total) & valid_b, raw_rec, -1)

    low_rows = [jnp.zeros((1, _TILE_C), jnp.int32), jnp.zeros((1, _TILE_C), jnp.int32)]
    seq_v = pos_v + 1
    shift64_idx = (jnp.arange(_TILE_C, dtype=jnp.int32) - 64) % _TILE_C
    for idx, ratio in enumerate(ratios):
        completes = ((seq_v % ratio) == 0) & valid_b
        lo_out = jnp.where(completes, out_loc_v // ratio, -1)
        lo_len = jnp.where(valid_b, seq_v // ratio, 0)
        low_rows[idx] = jnp.where(lanes < 64, lo_out, _lane_gather(lo_len, shift64_idx))

    swa_meta_v = jnp.zeros((1, _TILE_C), jnp.int32)
    swa_bounds_v = jnp.zeros((1, _TILE_C), jnp.int32)
    win_back = 128 if non_causal else 127
    for r in range(requests):
        s0 = starts_ref[r]
        s1 = starts_ref[r + 1]
        cnt = s1 - s0
        first_idx = jnp.minimum(s0, tokens - 1)
        first_p = pos_ref[0]
        for t in range(1, tokens):
            first_p = jnp.where(first_idx == t, pos_ref[t], first_p)
        left = jnp.where(cnt > 0, jnp.maximum(first_p - win_back, 0), 0)
        right = jnp.where(cnt > 0, first_p + cnt, 0)
        fp = left // _SWA_PAGE_TOKENS
        base = r * meta_stride
        swa_meta_v = jnp.where(lanes == base, fp * _SWA_PAGE_TOKENS, swa_meta_v)
        swa_meta_v = jnp.where(lanes == base + 1, min_ref[r], swa_meta_v)
        slot_r = req_slots[r]
        for c in range(cols):
            lp = fp + c
            clp = jnp.minimum(lp, ring_columns - 1)
            blk = slot_r * _RING_PAGES + _RESERVED_PAGES + (clp % _RING_PAGES)
            vis = (cnt > 0) & (lp < ring_columns) & (lp * _SWA_PAGE_TOKENS < right)
            swa_meta_v = jnp.where(
                lanes == base + 2 + c, jnp.where(vis, blk, 0), swa_meta_v
            )
        swa_bounds_v = jnp.where(lanes == 2 * r, left, swa_bounds_v)
        swa_bounds_v = jnp.where(lanes == 2 * r + 1, right, swa_bounds_v)

    return jnp.concatenate(
        (
            token_rows_v,
            token_req_pool_v,
            valid_i,
            swa_rec_v,
            low_rows[0],
            low_rows[1],
            swa_meta_v,
            swa_bounds_v,
        ),
        axis=0,
    )


def _unpack_meta_tile(
    tile: jax.Array,
    *,
    tokens: int,
    requests: int,
    ratios: tuple[int, ...],
):
    cols = _swa_window_columns(tokens, _SWA_PAGE_TOKENS)
    token_rows = tile[0, :tokens]
    token_req_pool = tile[1, :tokens]
    valid = tile[2, :tokens] != 0
    swa_write_records = tile[3, :tokens]
    low = tuple(
        (tile[4 + i, :tokens], tile[4 + i, 64 : 64 + tokens])
        for i in range(len(ratios))
    )
    swa_meta = tile[6, : requests * (2 + cols)].reshape(requests, 2 + cols)
    swa_bounds = tile[7, : 2 * requests].reshape(requests, 2)
    return (
        token_rows,
        token_req_pool,
        valid,
        low,
        swa_meta,
        swa_bounds,
        swa_write_records,
    )


@functools.partial(
    jax.jit, static_argnames=("ring_columns", "ratios", "non_causal", "interpret")
)
def verify_meta_prep_pallas(
    positions: jax.Array,
    out_cache_loc: jax.Array,
    host_rows: jax.Array,
    req_pool_indices: jax.Array,
    query_start_loc: jax.Array,
    swa_minimum: jax.Array,
    *,
    ring_columns: int,
    ratios: tuple[int, ...] = (1, 2),
    non_causal: bool = False,
    interpret: bool = False,
):
    """Single-kernel Pallas verify metadata prep (row fields + ring SWA metadata)."""
    tokens = positions.shape[0]
    requests = req_pool_indices.shape[0]
    ratios = tuple(int(r) for r in ratios)
    if not can_use_meta_pallas(tokens, requests, ring_columns, ratios):
        return verify_meta_prep_jax(
            positions,
            out_cache_loc,
            host_rows,
            req_pool_indices,
            query_start_loc,
            swa_minimum,
            ring_columns=ring_columns,
            ratios=ratios,
            non_causal=non_causal,
        )

    def kernel(
        pos_ref, out_loc_ref, hrows_ref, slots_ref, starts_ref, min_ref, out_tile_ref
    ):
        out_tile_ref[...] = _meta_pack_vmem(
            pos_ref,
            out_loc_ref,
            hrows_ref,
            slots_ref,
            starts_ref,
            min_ref,
            tokens=tokens,
            requests=requests,
            ring_columns=ring_columns,
            ratios=ratios,
            non_causal=non_causal,
        )

    tile = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(1,),
            in_specs=[],
            out_specs=pl.BlockSpec((_TILE_R, _TILE_C), lambda i, *_: (0, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((_TILE_R, _TILE_C), jnp.int32),
        interpret=interpret,
        name="dsv41_verify_meta_prep",
    )(
        positions.astype(jnp.int32),
        out_cache_loc.astype(jnp.int32),
        host_rows.astype(jnp.int32),
        req_pool_indices.astype(jnp.int32),
        query_start_loc.astype(jnp.int32),
        swa_minimum.astype(jnp.int32),
    )
    return _unpack_meta_tile(tile, tokens=tokens, requests=requests, ratios=ratios)


@functools.partial(
    jax.jit, static_argnames=("ring_columns", "ratios", "non_causal", "interpret")
)
def verify_meta_and_rope_prep_pallas(
    positions: jax.Array,
    out_cache_loc: jax.Array,
    host_rows: jax.Array,
    req_pool_indices: jax.Array,
    query_start_loc: jax.Array,
    swa_minimum: jax.Array,
    table_0: jax.Array,
    table_c: jax.Array,
    *,
    ring_columns: int,
    ratios: tuple[int, ...] = (1, 2),
    non_causal: bool = False,
    interpret: bool = False,
):
    """Fused Pallas call overlapping 2-table RoPE HBM DMAs with meta + ring-SWA VMEM.

    Has zero dependency on ``token_map`` or ``history`` so RoPE DMAs start at
    cycle 0 while metadata VMEM compute hides behind them.
    """
    tokens = positions.shape[0]
    requests = req_pool_indices.shape[0]
    ratios = tuple(int(r) for r in ratios)
    if not (
        can_use_meta_pallas(tokens, requests, ring_columns, ratios)
        and can_use_rope_pallas(table_0, tokens)
        and can_use_rope_pallas(table_c, tokens)
    ):
        meta = verify_meta_prep_pallas(
            positions,
            out_cache_loc,
            host_rows,
            req_pool_indices,
            query_start_loc,
            swa_minimum,
            ring_columns=ring_columns,
            ratios=ratios,
            non_causal=non_causal,
            interpret=interpret,
        )
        r0, rc = verify_rope_prep_pair_pallas(
            table_0, table_c, positions, interpret=interpret
        )
        return meta, r0, rc

    g = _pad16(tokens)
    n_slots = tokens + 1
    max_pos_0 = 2 * table_0.shape[0]
    max_pos_c = 2 * table_c.shape[0]

    def kernel(
        pos_ref,
        out_loc_ref,
        hrows_ref,
        slots_ref,
        starts_ref,
        min_ref,
        t0_ref,
        tc_ref,
        meta_out_ref,
        p0_out,
        i0_out,
        pc_out,
        ic_out,
        buf0_ref,
        bufc_ref,
        sem_ref,
    ):
        copies_0 = _start_rope_table_dmas(
            pos_ref, t0_ref, buf0_ref, sem_ref.at[0], tokens=tokens, max_pos=max_pos_0
        )
        copies_c = _start_rope_table_dmas(
            pos_ref, tc_ref, bufc_ref, sem_ref.at[1], tokens=tokens, max_pos=max_pos_c
        )
        meta_out_ref[...] = _meta_pack_vmem(
            pos_ref,
            out_loc_ref,
            hrows_ref,
            slots_ref,
            starts_ref,
            min_ref,
            tokens=tokens,
            requests=requests,
            ring_columns=ring_columns,
            ratios=ratios,
            non_causal=non_causal,
        )
        p0, i0 = _finish_rope_table_vmem(
            copies_0, pos_ref, buf0_ref, tokens=tokens, g=g, max_pos=max_pos_0
        )
        pc, ic = _finish_rope_table_vmem(
            copies_c, pos_ref, bufc_ref, tokens=tokens, g=g, max_pos=max_pos_c
        )
        p0_out[...] = p0
        i0_out[...] = i0
        pc_out[...] = pc
        ic_out[...] = ic

    meta_tile, p0, i0, pc, ic = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec((_TILE_R, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((g, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((2 * g, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((g, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((2 * g, _TILE_C), lambda i, *_: (0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((n_slots, _TILE_R, _TILE_C), jnp.float32),
                pltpu.VMEM((n_slots, _TILE_R, _TILE_C), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((_TILE_R, _TILE_C), jnp.int32),
            jax.ShapeDtypeStruct((g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((2 * g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((2 * g, _TILE_C), jnp.float32),
        ],
        interpret=interpret,
        name="dsv41_verify_meta_rope_prep",
    )(
        positions.astype(jnp.int32),
        out_cache_loc.astype(jnp.int32),
        host_rows.astype(jnp.int32),
        req_pool_indices.astype(jnp.int32),
        query_start_loc.astype(jnp.int32),
        swa_minimum.astype(jnp.int32),
        table_0.astype(jnp.float32),
        table_c.astype(jnp.float32),
    )
    meta = _unpack_meta_tile(meta_tile, tokens=tokens, requests=requests, ratios=ratios)
    return (
        meta,
        _unpack_rope_bundle(p0, i0, tokens=tokens, g=g),
        _unpack_rope_bundle(pc, ic, tokens=tokens, g=g),
    )


# =============================================================================
# 3. Verify Engram Device-History Hash (1 Pallas Kernel, Exact 6-step Mod-Prime)
# =============================================================================


def pack_engram_hash_consts(
    limbs: jax.Array, primes: jax.Array, offsets: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Pack static Engram hash constants ``(limbs, primes, offsets)`` into
    native ``(8, 128)``-aligned VMEM tiles once per model/program."""
    num_layers, ngram, _ = limbs.shape
    heads = primes.shape[2]
    cols_per_layer = (ngram - 1) * heads
    total_cols = num_layers * cols_per_layer
    layer_for_col = jnp.repeat(
        jnp.arange(num_layers, dtype=jnp.int32), cols_per_layer
    )
    limbs_cols = limbs[layer_for_col].transpose(1, 2, 0)
    lp_rows = _pad8(ngram * _LIMBS)
    limbs_packed = jnp.pad(
        limbs_cols.reshape(ngram * _LIMBS, total_cols),
        ((0, lp_rows - ngram * _LIMBS), (0, _TILE_C - total_cols)),
    ).astype(jnp.int32)
    po_tile = jnp.zeros((_TILE_R, _TILE_C), jnp.int32)
    po_tile = po_tile.at[0, :total_cols].set(primes.reshape(total_cols).astype(jnp.int32))
    po_tile = po_tile.at[0, total_cols:].set(2)
    po_tile = po_tile.at[1, :total_cols].set(offsets.reshape(total_cols).astype(jnp.int32))
    return limbs_packed, po_tile


def pack_engram_hash_consts_torch(
    limbs: torch.Tensor, primes: torch.Tensor, offsets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch equivalent of ``pack_engram_hash_consts`` (caches static model tiles)."""
    num_layers, ngram, _ = limbs.shape
    heads = primes.shape[2]
    cols_per_layer = (ngram - 1) * heads
    total_cols = num_layers * cols_per_layer
    dev = limbs.device
    layer_for_col = torch.arange(num_layers, dtype=torch.long, device=dev).repeat_interleave(
        cols_per_layer
    )
    limbs_cols = limbs.index_select(0, layer_for_col).permute(1, 2, 0).contiguous()
    lp_rows = _pad8(ngram * _LIMBS)
    limbs_packed = torch.zeros((lp_rows, _TILE_C), dtype=torch.int32, device=dev)
    limbs_packed[: ngram * _LIMBS, :total_cols] = limbs_cols.reshape(
        ngram * _LIMBS, total_cols
    ).to(torch.int32)
    po_tile = torch.zeros((_TILE_R, _TILE_C), dtype=torch.int32, device=dev)
    po_tile[0, :total_cols] = primes.reshape(total_cols).to(torch.int32)
    po_tile[0, total_cols:] = 2
    po_tile[1, :total_cols] = offsets.reshape(total_cols).to(torch.int32)
    return limbs_packed, po_tile


def _engram_hash_vmem_body(
    mapped_src: jax.Array,  # [T_pad, N] uint32: source token ids (blocked already = pad_id)
    limbs_v: jax.Array,  # [N, 4, 128] uint32 (broadcasted per output column 0..L*C-1)
    prime_v: jax.Array,  # [1, 128] uint32 (unused lanes >= L*C set to 2)
    offset_v: jax.Array,  # [1, 128] int32 (unused lanes 0)
    *,
    num_layers: int,
    ngram: int,
    heads: int,
) -> jax.Array:
    """Compute exact ``[T_pad, 128]`` int32 Engram hash IDs in VMEM registers.

    Uses 6-step ``top24`` f32-assisted exact unsigned division for
    ``(hash_hi * 2^32 + hash_lo) % prime`` (zero integer division ops;
    mathematically exact across all ``2 <= prime < 2^24`` and all ``uint64``).
    """
    t_pad = mapped_src.shape[0]
    cols_per_layer = (ngram - 1) * heads
    total_cols = num_layers * cols_per_layer
    lanes = lax.broadcasted_iota(jnp.int32, (1, _TILE_C), 1)
    order_of_lane = (lanes % cols_per_layer) // heads

    roll_hi = jnp.zeros((t_pad, _TILE_C), jnp.uint32)
    roll_lo = jnp.zeros((t_pad, _TILE_C), jnp.uint32)
    hash_hi = jnp.zeros((t_pad, _TILE_C), jnp.uint32)
    hash_lo = jnp.zeros((t_pad, _TILE_C), jnp.uint32)

    for s in range(ngram):
        val = mapped_src[:, s : s + 1]
        hi = jnp.zeros((t_pad, _TILE_C), jnp.uint32)
        lo = jnp.zeros((t_pad, _TILE_C), jnp.uint32)
        for i in range(_LIMBS):
            limb = limbs_v[s, i : i + 1, :]
            part = val * limb
            shift = _LIMB_BITS * i
            if shift == 0:
                ph = jnp.zeros_like(part)
                pl_ = part
            elif shift < 32:
                ph = part >> jnp.uint32(32 - shift)
                pl_ = part << jnp.uint32(shift)
            else:
                ph = part << jnp.uint32(shift - 32)
                pl_ = jnp.zeros_like(part)
            total = lo + pl_
            carry = (total < lo).astype(jnp.uint32)
            hi = hi + ph + carry
            lo = total
        if s == 0:
            roll_hi, roll_lo = hi, lo
        else:
            roll_hi = roll_hi ^ hi
            roll_lo = roll_lo ^ lo
            order_idx = s - 1
            take_m = (lanes < total_cols) & (order_of_lane == order_idx)
            hash_hi = jnp.where(take_m, roll_hi, hash_hi)
            hash_lo = jnp.where(take_m, roll_lo, hash_lo)

    # Step 0: reduce top 24 bits (hash_hi >> 8 < 2^24, exact in IEEE-754 f32).
    prime_f = prime_v.astype(jnp.float32)
    inv_p = jnp.float32(1.0) / prime_f
    top24 = hash_hi >> jnp.uint32(8)
    q0 = jnp.clip(
        jnp.floor(top24.astype(jnp.float32) * inv_p),
        jnp.float32(0.0),
        jnp.float32(float(1 << 23)),
    ).astype(jnp.uint32)
    prod0 = q0 * prime_v
    prod0 = jnp.where(prod0 > top24, prod0 - prime_v, prod0)
    r0 = top24 - prod0
    rest = jnp.where(r0 >= prime_v, r0 - prime_v, r0)

    # Steps 1..5: remaining 5 bytes (hash_hi & 0xFF, then hash_lo bytes 3..0).
    for word, shift in (
        (hash_hi, 0),
        (hash_lo, 24),
        (hash_lo, 16),
        (hash_lo, 8),
        (hash_lo, 0),
    ):
        byte = (word >> jnp.uint32(shift)) & jnp.uint32(0xFF)
        x32 = (rest << jnp.uint32(8)) + byte
        q_f = jnp.floor(
            (rest.astype(jnp.float32) * jnp.float32(256.0) + byte.astype(jnp.float32))
            * inv_p
        )
        q = jnp.clip(q_f, jnp.float32(0.0), jnp.float32(256.0)).astype(jnp.uint32)
        prod = q * prime_v
        prod = jnp.where(prod > x32, prod - prime_v, prod)
        r = x32 - prod
        rest = jnp.where(r >= prime_v, r - prime_v, r)

    return rest.astype(jnp.int32) + offset_v


def can_use_engram_hash_pallas(
    tokens: int,
    requests: int,
    num_layers: int,
    ngram: int,
    heads: int,
) -> bool:
    return (
        0 < tokens <= VERIFY_PREP_MAX_TOKENS
        and 0 < requests <= VERIFY_PREP_MAX_REQUESTS
        and num_layers * (ngram - 1) * heads <= _TILE_C
    )


def _prepare_unique_token_lookups(
    token_map: jax.Array,
    history: jax.Array,
    req: jax.Array,
    input_ids: jax.Array,
    *,
    mm_pad_shift: int,
    image_token_id: int | None,
) -> tuple[jax.Array, jax.Array]:
    """Map only the ``T + B * (N - 1)`` unique tokens through ``token_map`` in
    ONE single ``jnp.take`` call (2.67x fewer lookups than mapping ``T * N``)."""
    hist_rows = jnp.take(history, req, axis=0).astype(jnp.int32).reshape(-1)
    all_ids = jnp.concatenate((input_ids.astype(jnp.int32), hist_rows), axis=0)
    all_sent = (all_ids < 0) | (all_ids >= mm_pad_shift)
    if image_token_id is not None:
        all_sent = all_sent | (all_ids == image_token_id)
    all_mapped = jnp.take(
        token_map, jnp.where(all_sent, 0, all_ids), mode="clip"
    ).astype(jnp.int32)
    return all_mapped, all_sent.astype(jnp.int32)


def _build_engram_src_vmem(
    all_m_ref,
    all_s_ref,
    pos_ref,
    starts_ref,
    lens_ref,
    *,
    tokens: int,
    t_pad: int,
    requests: int,
    ngram: int,
    pad_id: int,
) -> jax.Array:
    """Assemble ``[T_pad, N]`` uint32 Engram source window in VMEM with hoisted
    per-token history lookup (O(T * (B + N)) scalar ops instead of O(T * N * B))."""
    n1 = ngram - 1
    row_iota = lax.broadcasted_iota(jnp.int32, (t_pad, ngram), 0)
    col_iota = lax.broadcasted_iota(jnp.int32, (t_pad, ngram), 1)
    src_mat = jnp.full((t_pad, ngram), pad_id, jnp.int32)

    s_list = [starts_ref[r] for r in range(requests)]
    e_list = [starts_ref[r] + lens_ref[r] for r in range(requests)]

    for t in range(tokens):
        row_r = jnp.int32(0)
        found = jnp.bool_(False)
        for r in range(requests):
            in_r = (t >= s_list[r]) & (t < e_list[r])
            row_r = jnp.where((~found) & in_r, jnp.int32(r), row_r)
            found = found | in_r
        st_r = s_list[0]
        for r in range(1, requests):
            st_r = jnp.where(row_r == r, s_list[r], st_r)
        offset = t - st_r
        pos_t = pos_ref[t]

        # Hoist request row's (N-1) history slots ONCE per token.
        hm_row = [all_m_ref[tokens + c] for c in range(n1)]
        hs_row = [all_s_ref[tokens + c] != 0 for c in range(n1)]
        for r in range(1, requests):
            is_r = row_r == r
            for c in range(n1):
                hm_row[c] = jnp.where(is_r, all_m_ref[tokens + r * n1 + c], hm_row[c])
                hs_row[c] = jnp.where(
                    is_r, all_s_ref[tokens + r * n1 + c] != 0, hs_row[c]
                )

        blocked_so_far = jnp.bool_(False)
        for s in range(ngram):
            in_batch = s <= offset
            ib_idx = max(t - s, 0)
            ib_m = all_m_ref[ib_idx]
            ib_s = all_s_ref[ib_idx] != 0

            h_col = jnp.clip(n1 - (s - offset), 0, n1 - 1)
            hm = hm_row[0]
            hs = hs_row[0]
            for c in range(1, n1):
                hm = jnp.where(h_col == c, hm_row[c], hm)
                hs = jnp.where(h_col == c, hs_row[c], hs)

            tok_m = jnp.where(in_batch, ib_m, hm)
            tok_sent = jnp.where(in_batch, ib_s, hs)
            blk = (pos_t < s) | tok_sent
            blocked_so_far = blocked_so_far | blk
            val = jnp.where(blocked_so_far, jnp.int32(pad_id), tok_m)
            src_mat = jnp.where((row_iota == t) & (col_iota == s), val, src_mat)

    return src_mat.astype(jnp.uint32)


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_layers",
        "ngram",
        "heads",
        "pad_id",
        "image_token_id",
        "mm_pad_shift",
        "interpret",
    ),
)
def _verify_engram_hash_packed_pallas(
    token_map: jax.Array,
    limbs_packed: jax.Array,
    po_tile: jax.Array,
    history: jax.Array,
    req: jax.Array,
    input_ids: jax.Array,
    positions: jax.Array,
    starts: jax.Array,
    lens: jax.Array,
    *,
    num_layers: int,
    ngram: int,
    heads: int,
    pad_id: int,
    image_token_id: int | None,
    mm_pad_shift: int,
    interpret: bool = False,
) -> jax.Array:
    """Core Pallas Engram verify hash taking pre-packed ``(limbs_packed, po_tile)``."""
    tokens = input_ids.shape[0]
    requests = req.shape[0]
    t_pad = _pad8(tokens)
    cols_per_layer = (ngram - 1) * heads
    total_cols = num_layers * cols_per_layer
    lp_rows = limbs_packed.shape[0]

    all_mapped, all_sent = _prepare_unique_token_lookups(
        token_map,
        history,
        req,
        input_ids,
        mm_pad_shift=mm_pad_shift,
        image_token_id=image_token_id,
    )

    def kernel(
        all_m_ref,
        all_s_ref,
        pos_ref,
        starts_ref,
        lens_ref,
        limbs_ref,
        po_ref,
        out_ref,
    ):
        src_u32 = _build_engram_src_vmem(
            all_m_ref,
            all_s_ref,
            pos_ref,
            starts_ref,
            lens_ref,
            tokens=tokens,
            t_pad=t_pad,
            requests=requests,
            ngram=ngram,
            pad_id=pad_id,
        )
        limbs_v = limbs_ref[: ngram * _LIMBS, :].reshape(
            ngram, _LIMBS, _TILE_C
        ).astype(jnp.uint32)
        po = po_ref[...]
        out_ref[...] = _engram_hash_vmem_body(
            src_u32,
            limbs_v,
            po[0:1, :].astype(jnp.uint32),
            po[1:2, :],
            num_layers=num_layers,
            ngram=ngram,
            heads=heads,
        )

    raw_out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((lp_rows, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((_TILE_R, _TILE_C), lambda i, *_: (0, 0)),
            ],
            out_specs=pl.BlockSpec((t_pad, _TILE_C), lambda i, *_: (0, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((t_pad, _TILE_C), jnp.int32),
        interpret=interpret,
        name="dsv41_verify_engram_hash",
    )(
        all_mapped,
        all_sent,
        positions.astype(jnp.int32),
        starts.astype(jnp.int32),
        lens.astype(jnp.int32),
        limbs_packed,
        po_tile,
    )
    return (
        raw_out[:tokens, :total_cols]
        .reshape(tokens, num_layers, cols_per_layer)
        .transpose(1, 0, 2)
        .reshape(num_layers, tokens * cols_per_layer)
    )


@functools.partial(
    jax.jit,
    static_argnames=("pad_id", "image_token_id", "mm_pad_shift", "interpret"),
)
def verify_engram_hash_pallas(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    history: jax.Array,
    req: jax.Array,
    input_ids: jax.Array,
    positions: jax.Array,
    starts: jax.Array,
    lens: jax.Array,
    *,
    pad_id: int,
    image_token_id: int | None,
    mm_pad_shift: int,
    interpret: bool = False,
) -> jax.Array:
    """Fused Pallas Engram device-history verify hash -> ``INT32 [L, T * C]``.

    100% bit-exact with ``engram_device_history.verify_hash_ids``.
    """
    tokens = input_ids.shape[0]
    requests = req.shape[0]
    num_layers, ngram, _ = limbs.shape
    heads = primes.shape[2]
    if not can_use_engram_hash_pallas(tokens, requests, num_layers, ngram, heads):
        from sglang_tpu.models.deepseek_v41.engram_device_history import verify_hash_ids

        return verify_hash_ids(
            token_map,
            limbs,
            primes,
            offsets,
            history,
            req,
            input_ids,
            positions,
            starts,
            lens,
            pad_id=pad_id,
            image_token_id=image_token_id,
            mm_pad_shift=mm_pad_shift,
        )
    limbs_packed, po_tile = pack_engram_hash_consts(limbs, primes, offsets)
    return _verify_engram_hash_packed_pallas(
        token_map,
        limbs_packed,
        po_tile,
        history,
        req,
        input_ids,
        positions,
        starts,
        lens,
        num_layers=num_layers,
        ngram=ngram,
        heads=heads,
        pad_id=pad_id,
        image_token_id=image_token_id,
        mm_pad_shift=mm_pad_shift,
        interpret=interpret,
    )


# =============================================================================
# 4. Combined 1-Kernel H1 Pre-L01 Verify Prologue (Meta + 2x RoPE + Engram Hash)
# =============================================================================


@functools.partial(
    jax.jit,
    static_argnames=(
        "ring_columns",
        "ratios",
        "non_causal",
        "pad_id",
        "image_token_id",
        "mm_pad_shift",
        "interpret",
    ),
)
def verify_prel01_mega_pallas(
    positions: jax.Array,
    out_cache_loc: jax.Array,
    host_rows: jax.Array,
    req_pool_indices: jax.Array,
    query_start_loc: jax.Array,
    swa_minimum: jax.Array,
    table_0: jax.Array,
    table_c: jax.Array,
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    history: jax.Array,
    engram_req: jax.Array,
    input_ids: jax.Array,
    engram_starts: jax.Array,
    engram_lens: jax.Array,
    *,
    ring_columns: int,
    ratios: tuple[int, ...] = (1, 2),
    non_causal: bool = False,
    pad_id: int,
    image_token_id: int | None,
    mm_pad_shift: int,
    interpret: bool = False,
):
    """Single Pallas call fusing ALL of H1 Pre-L01 (meta + 2x RoPE + Engram hash)."""
    tokens = positions.shape[0]
    requests = req_pool_indices.shape[0]
    ratios = tuple(int(r) for r in ratios)
    num_layers, ngram, _ = limbs.shape
    heads = primes.shape[2]
    cols_per_layer = (ngram - 1) * heads
    total_cols = num_layers * cols_per_layer

    if not (
        can_use_meta_pallas(tokens, requests, ring_columns, ratios)
        and can_use_rope_pallas(table_0, tokens)
        and can_use_rope_pallas(table_c, tokens)
        and can_use_engram_hash_pallas(
            tokens, engram_req.shape[0], num_layers, ngram, heads
        )
    ):
        meta, r0, rc = verify_meta_and_rope_prep_pallas(
            positions,
            out_cache_loc,
            host_rows,
            req_pool_indices,
            query_start_loc,
            swa_minimum,
            table_0,
            table_c,
            ring_columns=ring_columns,
            ratios=ratios,
            non_causal=non_causal,
            interpret=interpret,
        )
        eh = verify_engram_hash_pallas(
            token_map,
            limbs,
            primes,
            offsets,
            history,
            engram_req,
            input_ids,
            positions,
            engram_starts,
            engram_lens,
            pad_id=pad_id,
            image_token_id=image_token_id,
            mm_pad_shift=mm_pad_shift,
            interpret=interpret,
        )
        return meta, r0, rc, eh

    g = _pad16(tokens)
    t_pad = _pad8(tokens)
    e_reqs = engram_req.shape[0]
    n_slots = tokens + 1
    max_pos_0 = 2 * table_0.shape[0]
    max_pos_c = 2 * table_c.shape[0]
    limbs_packed, po_tile = pack_engram_hash_consts(limbs, primes, offsets)
    lp_rows = limbs_packed.shape[0]
    all_mapped, all_sent = _prepare_unique_token_lookups(
        token_map,
        history,
        engram_req,
        input_ids,
        mm_pad_shift=mm_pad_shift,
        image_token_id=image_token_id,
    )

    def kernel(
        pos_ref,
        out_loc_ref,
        hrows_ref,
        slots_ref,
        starts_ref,
        min_ref,
        all_m_ref,
        all_s_ref,
        e_starts_ref,
        e_lens_ref,
        t0_ref,
        tc_ref,
        limbs_ref,
        po_ref,
        meta_out_ref,
        p0_out,
        i0_out,
        pc_out,
        ic_out,
        eh_out_ref,
        buf0_ref,
        bufc_ref,
        sem_ref,
    ):
        copies_0 = _start_rope_table_dmas(
            pos_ref, t0_ref, buf0_ref, sem_ref.at[0], tokens=tokens, max_pos=max_pos_0
        )
        copies_c = _start_rope_table_dmas(
            pos_ref, tc_ref, bufc_ref, sem_ref.at[1], tokens=tokens, max_pos=max_pos_c
        )
        meta_out_ref[...] = _meta_pack_vmem(
            pos_ref,
            out_loc_ref,
            hrows_ref,
            slots_ref,
            starts_ref,
            min_ref,
            tokens=tokens,
            requests=requests,
            ring_columns=ring_columns,
            ratios=ratios,
            non_causal=non_causal,
        )
        src_u32 = _build_engram_src_vmem(
            all_m_ref,
            all_s_ref,
            pos_ref,
            e_starts_ref,
            e_lens_ref,
            tokens=tokens,
            t_pad=t_pad,
            requests=e_reqs,
            ngram=ngram,
            pad_id=pad_id,
        )
        limbs_v = limbs_ref[: ngram * _LIMBS, :].reshape(
            ngram, _LIMBS, _TILE_C
        ).astype(jnp.uint32)
        po = po_ref[...]
        eh_out_ref[...] = _engram_hash_vmem_body(
            src_u32,
            limbs_v,
            po[0:1, :].astype(jnp.uint32),
            po[1:2, :],
            num_layers=num_layers,
            ngram=ngram,
            heads=heads,
        )
        p0, i0 = _finish_rope_table_vmem(
            copies_0, pos_ref, buf0_ref, tokens=tokens, g=g, max_pos=max_pos_0
        )
        pc, ic = _finish_rope_table_vmem(
            copies_c, pos_ref, bufc_ref, tokens=tokens, g=g, max_pos=max_pos_c
        )
        p0_out[...] = p0
        i0_out[...] = i0
        pc_out[...] = pc
        ic_out[...] = ic

    meta_tile, p0, i0, pc, ic, eh_raw = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=10,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((lp_rows, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((_TILE_R, _TILE_C), lambda i, *_: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((_TILE_R, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((g, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((2 * g, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((g, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((2 * g, _TILE_C), lambda i, *_: (0, 0)),
                pl.BlockSpec((t_pad, _TILE_C), lambda i, *_: (0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((n_slots, _TILE_R, _TILE_C), jnp.float32),
                pltpu.VMEM((n_slots, _TILE_R, _TILE_C), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((_TILE_R, _TILE_C), jnp.int32),
            jax.ShapeDtypeStruct((g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((2 * g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((2 * g, _TILE_C), jnp.float32),
            jax.ShapeDtypeStruct((t_pad, _TILE_C), jnp.int32),
        ],
        interpret=interpret,
        name="dsv41_verify_prel01_mega",
    )(
        positions.astype(jnp.int32),
        out_cache_loc.astype(jnp.int32),
        host_rows.astype(jnp.int32),
        req_pool_indices.astype(jnp.int32),
        query_start_loc.astype(jnp.int32),
        swa_minimum.astype(jnp.int32),
        all_mapped,
        all_sent,
        engram_starts.astype(jnp.int32),
        engram_lens.astype(jnp.int32),
        table_0.astype(jnp.float32),
        table_c.astype(jnp.float32),
        limbs_packed,
        po_tile,
    )
    meta = _unpack_meta_tile(meta_tile, tokens=tokens, requests=requests, ratios=ratios)
    eh = (
        eh_raw[:tokens, :total_cols]
        .reshape(tokens, num_layers, cols_per_layer)
        .transpose(1, 0, 2)
        .reshape(num_layers, tokens * cols_per_layer)
    )
    return (
        meta,
        _unpack_rope_bundle(p0, i0, tokens=tokens, g=g),
        _unpack_rope_bundle(pc, ic, tokens=tokens, g=g),
        eh,
    )


# =============================================================================
# 5. Torch custom-op bridges (TPU cpu_export_jax_op + exact CPU fallback)
# =============================================================================


def _i32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.int32 else x.to(torch.int32)


@functools.cache
def _tpu_rope_prep_op():
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _fn(
        table: jax.Array, positions: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return verify_rope_prep_pallas(table, positions)

    op = cpu_export_jax_op("sglang_tpu_pallas::dsv41_verify_rope_prep", _fn)

    @op.register_fake
    def _fake(table: torch.Tensor, positions: torch.Tensor):
        t = positions.shape[0]
        g = _pad16(t)
        return (
            table.new_empty((t, ROPE_DIM), dtype=torch.float32),
            table.new_empty((t, ROPE_DIM), dtype=torch.float32),
            table.new_empty((g, ROPE_DIM), dtype=torch.float32),
            table.new_empty((t, 2, _TILE_C), dtype=torch.float32),
            table.new_empty((g, 2, _TILE_C), dtype=torch.float32),
        )

    return op


@functools.cache
def _tpu_rope_prep_pair_op():
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _fn(
        table_0: jax.Array, table_c: jax.Array, positions: jax.Array
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        r0, rc = verify_rope_prep_pair_pallas(table_0, table_c, positions)
        return (*r0, *rc)

    op = cpu_export_jax_op("sglang_tpu_pallas::dsv41_verify_rope_prep_pair", _fn)

    @op.register_fake
    def _fake(table_0: torch.Tensor, table_c: torch.Tensor, positions: torch.Tensor):
        t = positions.shape[0]
        g = _pad16(t)
        one = (
            table_0.new_empty((t, ROPE_DIM), dtype=torch.float32),
            table_0.new_empty((t, ROPE_DIM), dtype=torch.float32),
            table_0.new_empty((g, ROPE_DIM), dtype=torch.float32),
            table_0.new_empty((t, 2, _TILE_C), dtype=torch.float32),
            table_0.new_empty((g, 2, _TILE_C), dtype=torch.float32),
        )
        return one + tuple(x.clone() for x in one)

    return op


@functools.cache
def _tpu_meta_prep_op(ring_columns: int, ratios: tuple, non_causal: bool):
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    ratios_t = tuple(int(r) for r in ratios)

    def _fn(
        positions: jax.Array,
        out_cache_loc: jax.Array,
        host_rows: jax.Array,
        req_pool_indices: jax.Array,
        query_start_loc: jax.Array,
        swa_minimum: jax.Array,
    ):
        (
            token_rows,
            token_req_pool,
            valid,
            low,
            swa_meta,
            swa_bounds,
            swa_recs,
        ) = verify_meta_prep_pallas(
            positions,
            out_cache_loc,
            host_rows,
            req_pool_indices,
            query_start_loc,
            swa_minimum,
            ring_columns=ring_columns,
            ratios=ratios_t,
            non_causal=non_causal,
        )
        flat_low = tuple(x for pair in low for x in pair)
        return (
            token_rows,
            token_req_pool,
            valid,
            swa_meta,
            swa_bounds,
            swa_recs,
            *flat_low,
        )

    r_tag = "_".join(map(str, ratios_t)) if ratios_t else "none"
    name = (
        f"sglang_tpu_pallas::dsv41_verify_meta_prep_"
        f"c{int(ring_columns)}_r{r_tag}_nc{int(non_causal)}"
    )
    _fn.__annotations__["return"] = tuple[(jax.Array,) * (6 + 2 * len(ratios_t))]
    op = cpu_export_jax_op(name, _fn)

    @op.register_fake
    def _fake(
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        host_rows: torch.Tensor,
        req_pool_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        swa_minimum: torch.Tensor,
    ):
        t = positions.shape[0]
        b = req_pool_indices.shape[0]
        cols = _swa_window_columns(t, _SWA_PAGE_TOKENS)
        flat_low = tuple(
            positions.new_empty((t,), dtype=torch.int32)
            for _ in range(2 * len(ratios_t))
        )
        return (
            positions.new_empty((t,), dtype=torch.int32),
            positions.new_empty((t,), dtype=torch.int32),
            positions.new_empty((t,), dtype=torch.bool),
            positions.new_empty((b, 2 + cols), dtype=torch.int32),
            positions.new_empty((b, 2), dtype=torch.int32),
            positions.new_empty((t,), dtype=torch.int32),
            *flat_low,
        )

    return op


@functools.cache
def _tpu_meta_rope_prep_op(ring_columns: int, ratios: tuple, non_causal: bool):
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    ratios_t = tuple(int(r) for r in ratios)

    def _fn(
        positions: jax.Array,
        out_cache_loc: jax.Array,
        host_rows: jax.Array,
        req_pool_indices: jax.Array,
        query_start_loc: jax.Array,
        swa_minimum: jax.Array,
        table_0: jax.Array,
        table_c: jax.Array,
    ):
        meta, r0, rc = verify_meta_and_rope_prep_pallas(
            positions,
            out_cache_loc,
            host_rows,
            req_pool_indices,
            query_start_loc,
            swa_minimum,
            table_0,
            table_c,
            ring_columns=ring_columns,
            ratios=ratios_t,
            non_causal=non_causal,
        )
        token_rows, token_req_pool, valid, low, swa_meta, swa_bounds, swa_recs = meta
        flat_low = tuple(x for pair in low for x in pair)
        return (
            token_rows,
            token_req_pool,
            valid,
            swa_meta,
            swa_bounds,
            swa_recs,
            *flat_low,
            *r0,
            *rc,
        )

    r_tag = "_".join(map(str, ratios_t)) if ratios_t else "none"
    name = (
        f"sglang_tpu_pallas::dsv41_verify_meta_rope_prep_"
        f"c{int(ring_columns)}_r{r_tag}_nc{int(non_causal)}"
    )
    _fn.__annotations__["return"] = tuple[(jax.Array,) * (16 + 2 * len(ratios_t))]
    op = cpu_export_jax_op(name, _fn)

    @op.register_fake
    def _fake(
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        host_rows: torch.Tensor,
        req_pool_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        swa_minimum: torch.Tensor,
        table_0: torch.Tensor,
        table_c: torch.Tensor,
    ):
        t = positions.shape[0]
        g = _pad16(t)
        b = req_pool_indices.shape[0]
        cols = _swa_window_columns(t, _SWA_PAGE_TOKENS)
        flat_low = tuple(
            positions.new_empty((t,), dtype=torch.int32)
            for _ in range(2 * len(ratios_t))
        )
        one_rope = (
            table_0.new_empty((t, ROPE_DIM), dtype=torch.float32),
            table_0.new_empty((t, ROPE_DIM), dtype=torch.float32),
            table_0.new_empty((g, ROPE_DIM), dtype=torch.float32),
            table_0.new_empty((t, 2, _TILE_C), dtype=torch.float32),
            table_0.new_empty((g, 2, _TILE_C), dtype=torch.float32),
        )
        return (
            positions.new_empty((t,), dtype=torch.int32),
            positions.new_empty((t,), dtype=torch.int32),
            positions.new_empty((t,), dtype=torch.bool),
            positions.new_empty((b, 2 + cols), dtype=torch.int32),
            positions.new_empty((b, 2), dtype=torch.int32),
            positions.new_empty((t,), dtype=torch.int32),
            *flat_low,
            *one_rope,
            *(x.clone() for x in one_rope),
        )

    return op


@functools.cache
def _tpu_engram_hash_op(
    pad_id: int, image_token_id: Optional[int], mm_pad_shift: int
):
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _fn(
        token_map: jax.Array,
        limbs: jax.Array,
        primes: jax.Array,
        offsets: jax.Array,
        history: jax.Array,
        req: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
        starts: jax.Array,
        lens: jax.Array,
    ) -> jax.Array:
        return verify_engram_hash_pallas(
            token_map,
            limbs,
            primes,
            offsets,
            history,
            req,
            input_ids,
            positions,
            starts,
            lens,
            pad_id=pad_id,
            image_token_id=image_token_id,
            mm_pad_shift=mm_pad_shift,
        )

    img = "none" if image_token_id is None else str(int(image_token_id))
    name = f"sglang_tpu_pallas::dsv41_verify_engram_hash_p{int(pad_id)}_img{img}"
    op = cpu_export_jax_op(name, _fn)

    @op.register_fake
    def _fake(
        token_map: torch.Tensor,
        limbs: torch.Tensor,
        primes: torch.Tensor,
        offsets: torch.Tensor,
        history: torch.Tensor,
        req: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        starts: torch.Tensor,
        lens: torch.Tensor,
    ) -> torch.Tensor:
        t = input_ids.shape[0]
        layers = limbs.shape[0]
        c = offsets.shape[1]
        return input_ids.new_empty((layers, t * c), dtype=torch.int32)

    return op


@functools.cache
def _tpu_engram_hash_packed_op(
    num_layers: int,
    ngram: int,
    heads: int,
    pad_id: int,
    image_token_id: Optional[int],
    mm_pad_shift: int,
):
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _fn(
        token_map: jax.Array,
        limbs_packed: jax.Array,
        po_tile: jax.Array,
        history: jax.Array,
        req: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
        starts: jax.Array,
        lens: jax.Array,
    ) -> jax.Array:
        return _verify_engram_hash_packed_pallas(
            token_map,
            limbs_packed,
            po_tile,
            history,
            req,
            input_ids,
            positions,
            starts,
            lens,
            num_layers=num_layers,
            ngram=ngram,
            heads=heads,
            pad_id=pad_id,
            image_token_id=image_token_id,
            mm_pad_shift=mm_pad_shift,
        )

    img = "none" if image_token_id is None else str(int(image_token_id))
    name = (
        f"sglang_tpu_pallas::dsv41_verify_engram_hash_pk_"
        f"l{int(num_layers)}_n{int(ngram)}_h{int(heads)}_p{int(pad_id)}_img{img}"
    )
    op = cpu_export_jax_op(name, _fn)

    @op.register_fake
    def _fake(
        token_map: torch.Tensor,
        limbs_packed: torch.Tensor,
        po_tile: torch.Tensor,
        history: torch.Tensor,
        req: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        starts: torch.Tensor,
        lens: torch.Tensor,
    ) -> torch.Tensor:
        t = input_ids.shape[0]
        c = (ngram - 1) * heads
        return input_ids.new_empty((num_layers, t * c), dtype=torch.int32)

    return op


def _torch_rope_prep_cpu(
    table: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU Torch implementation matching ``verify_rope_prep_jax`` bit for bit."""
    t = positions.shape[0]
    g = _pad16(t)
    pos = positions.to(torch.int32)
    if table.dim() == 2 and table.shape[-1] == LANE:
        max_pos = 2 * table.shape[0]
        p_clip = pos.clamp(0, max_pos - 1)
        lane_rows = table.index_select(0, (p_clip // 2).long()).to(torch.float32)
        odd = ((p_clip & 1) == 1)[:, None]
        rope_rows = torch.where(odd, lane_rows[:, ROPE_DIM:], lane_rows[:, :ROPE_DIM])
        even_odd = (pos >= max_pos)[:, None]
        rope_rows_even = torch.where(
            even_odd, lane_rows[:, ROPE_DIM:], lane_rows[:, :ROPE_DIM]
        )
        row0 = table[0, :ROPE_DIM].to(torch.float32)
        if g > t:
            pad_tail = row0.unsqueeze(0).expand(g - t, ROPE_DIM)
            rope_rows_padded = torch.cat((rope_rows, pad_tail), dim=0)
        else:
            rope_rows_padded = rope_rows
    else:
        max_pos = table.shape[0]
        p_clip = pos.clamp(0, max_pos - 1)
        even_pos = torch.where((pos & 1) == 1, pos - 1, pos).clamp(0, max_pos - 1)
        rope_rows = table.index_select(0, p_clip.long()).to(torch.float32)
        rope_rows_even = table.index_select(0, even_pos.long()).to(torch.float32)
        pad_p = torch.nn.functional.pad(p_clip, (0, g - t))
        rope_rows_padded = table.index_select(0, pad_p.long()).to(torch.float32)

    half = ROPE_DIM // 2
    cos = torch.cat(
        (
            torch.ones(
                (t, _TILE_C - ROPE_DIM), dtype=torch.float32, device=table.device
            ),
            rope_rows[:, :half].repeat_interleave(2, dim=1),
        ),
        dim=1,
    )
    sign = torch.where(
        (torch.arange(ROPE_DIM, device=table.device) % 2) == 0, 1.0, -1.0
    ).to(torch.float32)
    sin = torch.cat(
        (
            torch.zeros(
                (t, _TILE_C - ROPE_DIM), dtype=torch.float32, device=table.device
            ),
            rope_rows[:, half:].repeat_interleave(2, dim=1) * sign,
        ),
        dim=1,
    )
    inv_rope = torch.stack((cos, sin), dim=1).to(torch.float32)
    if g > t:
        inv_rope_padded = torch.nn.functional.pad(inv_rope, (0, 0, 0, 0, 0, g - t))
    else:
        inv_rope_padded = inv_rope
    return rope_rows, rope_rows_even, rope_rows_padded, inv_rope, inv_rope_padded


def torch_verify_rope_prep(
    table: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if table.device.type == "tpu":
        return _tpu_rope_prep_op()(table, _i32(positions))
    return _torch_rope_prep_cpu(table, positions)


def torch_verify_rope_prep_pair(
    table_0: torch.Tensor, table_c: torch.Tensor, positions: torch.Tensor
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    if table_0.device.type == "tpu" and table_c.device.type == "tpu":
        out = _tpu_rope_prep_pair_op()(table_0, table_c, _i32(positions))
        return out[:5], out[5:]
    return (
        _torch_rope_prep_cpu(table_0, positions),
        _torch_rope_prep_cpu(table_c, positions),
    )


def _torch_meta_prep_cpu(
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    host_rows: torch.Tensor,
    req_pool_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    swa_minimum: torch.Tensor,
    *,
    ring_columns: int,
    ratios: tuple,
    non_causal: bool,
):
    pos = positions.to(torch.int32)
    out_loc = out_cache_loc.to(torch.int32)
    hrows = host_rows.to(torch.int32)
    slots = req_pool_indices.to(torch.int32)
    starts = query_start_loc.to(torch.int32)
    minimum = swa_minimum.to(torch.int32)
    t = pos.shape[0]
    b = slots.shape[0]
    dev = pos.device

    valid = (hrows >= 0) & (out_loc > 0)
    token_rows = hrows.masked_fill(~valid, -1)
    token_req_pool = slots[token_rows.clamp_min(0).long()].masked_fill(~valid, 0)
    seq = pos + 1
    low = tuple(
        (
            torch.where(
                ((seq % r) == 0) & valid,
                torch.div(out_loc, r, rounding_mode="floor"),
                -1,
            ),
            torch.where(valid, torch.div(seq, r, rounding_mode="floor"), 0),
        )
        for r in ratios
    )

    first = pos[starts[:-1].clamp(max=t - 1).long()]
    count = starts[1:] - starts[:-1]
    left = torch.where(
        count > 0, (first - (128 if non_causal else 127)).clamp_min(0), 0
    )
    right = torch.where(count > 0, first + count, 0)
    fp = torch.div(left, _SWA_PAGE_TOKENS, rounding_mode="floor")
    cols = _swa_window_columns(t, _SWA_PAGE_TOKENS)
    lp = fp[:, None] + torch.arange(cols, dtype=torch.int32, device=dev)[None, :]
    clp = lp.clamp(max=ring_columns - 1)
    blocks = slots[:, None] * _RING_PAGES + _RESERVED_PAGES + (clp % _RING_PAGES)
    vis = (
        (count[:, None] > 0)
        & (lp < ring_columns)
        & (lp * _SWA_PAGE_TOKENS < right[:, None])
    )
    swa_meta = torch.cat(
        (
            (fp * _SWA_PAGE_TOKENS)[:, None],
            minimum[:, None],
            torch.where(vis, blocks, 0),
        ),
        dim=1,
    ).to(torch.int32)
    swa_bounds = torch.stack((left, right), dim=1).to(torch.int32)

    ends = starts[1:] - starts[0]
    ti = torch.arange(t, dtype=torch.int32, device=dev)
    req_t = (
        (ends[None, :] <= ti[:, None]).sum(dim=1, dtype=torch.int32).clamp(max=b - 1)
    )
    cur_col = torch.div(pos, _SWA_PAGE_TOKENS, rounding_mode="floor").clamp(
        max=ring_columns - 1
    )
    cur_blk = slots[req_t.long()] * _RING_PAGES + _RESERVED_PAGES + (cur_col % _RING_PAGES)
    raw_rec = cur_blk * _SWA_PAGE_TOKENS + (pos % _SWA_PAGE_TOKENS)
    swa_recs = torch.where((ti < starts[-1]) & valid, raw_rec, -1).to(torch.int32)
    return token_rows, token_req_pool, valid, low, swa_meta, swa_bounds, swa_recs


def torch_verify_meta_prep(
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    host_rows: torch.Tensor,
    req_pool_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    swa_minimum: torch.Tensor,
    *,
    ring_columns: int,
    ratios: Sequence[int] = (1, 2),
    non_causal: bool = False,
):
    ratios_t = tuple(int(r) for r in ratios)
    if positions.device.type == "tpu":
        res = _tpu_meta_prep_op(int(ring_columns), ratios_t, bool(non_causal))(
            _i32(positions),
            _i32(out_cache_loc),
            _i32(host_rows),
            _i32(req_pool_indices),
            _i32(query_start_loc),
            _i32(swa_minimum),
        )
        token_rows, token_req_pool, valid, swa_meta, swa_bounds, swa_recs = res[:6]
        flat_low = res[6:]
        low = tuple(
            (flat_low[2 * i], flat_low[2 * i + 1]) for i in range(len(ratios_t))
        )
        return token_rows, token_req_pool, valid, low, swa_meta, swa_bounds, swa_recs
    return _torch_meta_prep_cpu(
        positions,
        out_cache_loc,
        host_rows,
        req_pool_indices,
        query_start_loc,
        swa_minimum,
        ring_columns=int(ring_columns),
        ratios=ratios_t,
        non_causal=bool(non_causal),
    )


def torch_verify_meta_and_rope_prep(
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    host_rows: torch.Tensor,
    req_pool_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    swa_minimum: torch.Tensor,
    table_0: torch.Tensor,
    table_c: torch.Tensor,
    *,
    ring_columns: int,
    ratios: Sequence[int] = (1, 2),
    non_causal: bool = False,
):
    ratios_t = tuple(int(r) for r in ratios)
    if (
        positions.device.type == "tpu"
        and table_0.device.type == "tpu"
        and table_c.device.type == "tpu"
    ):
        res = _tpu_meta_rope_prep_op(int(ring_columns), ratios_t, bool(non_causal))(
            _i32(positions),
            _i32(out_cache_loc),
            _i32(host_rows),
            _i32(req_pool_indices),
            _i32(query_start_loc),
            _i32(swa_minimum),
            table_0,
            table_c,
        )
        n_low = 2 * len(ratios_t)
        token_rows, token_req_pool, valid, swa_meta, swa_bounds, swa_recs = res[:6]
        flat_low = res[6 : 6 + n_low]
        low = tuple(
            (flat_low[2 * i], flat_low[2 * i + 1]) for i in range(len(ratios_t))
        )
        r0 = res[6 + n_low : 11 + n_low]
        rc = res[11 + n_low : 16 + n_low]
        meta = (token_rows, token_req_pool, valid, low, swa_meta, swa_bounds, swa_recs)
        return meta, r0, rc

    meta = _torch_meta_prep_cpu(
        positions,
        out_cache_loc,
        host_rows,
        req_pool_indices,
        query_start_loc,
        swa_minimum,
        ring_columns=int(ring_columns),
        ratios=ratios_t,
        non_causal=bool(non_causal),
    )
    return meta, _torch_rope_prep_cpu(table_0, positions), _torch_rope_prep_cpu(table_c, positions)


def torch_verify_engram_hash(
    token_map: torch.Tensor,
    limbs: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    history: torch.Tensor,
    req: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    *,
    pad_id: int,
    image_token_id: Optional[int],
    mm_pad_shift: int,
    packed_consts: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    if input_ids.device.type == "tpu":
        if packed_consts is not None:
            limbs_packed, po_tile = packed_consts
            return _tpu_engram_hash_packed_op(
                int(limbs.shape[0]),
                int(limbs.shape[1]),
                int(primes.shape[2]),
                int(pad_id),
                image_token_id,
                int(mm_pad_shift),
            )(
                _i32(token_map),
                _i32(limbs_packed),
                _i32(po_tile),
                _i32(history),
                _i32(req),
                _i32(input_ids),
                _i32(positions),
                _i32(starts),
                _i32(lens),
            )
        return _tpu_engram_hash_op(int(pad_id), image_token_id, int(mm_pad_shift))(
            _i32(token_map),
            _i32(limbs),
            _i32(primes),
            _i32(offsets),
            _i32(history),
            _i32(req),
            _i32(input_ids),
            _i32(positions),
            _i32(starts),
            _i32(lens),
        )
    out = verify_engram_hash_pallas(
        jnp.asarray(token_map.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(limbs.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(primes.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(offsets.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(history.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(req.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(input_ids.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(positions.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(starts.detach().cpu().numpy(), dtype=jnp.int32),
        jnp.asarray(lens.detach().cpu().numpy(), dtype=jnp.int32),
        pad_id=int(pad_id),
        image_token_id=image_token_id,
        mm_pad_shift=int(mm_pad_shift),
        interpret=True,
    )
    return torch.from_numpy(jax.device_get(out).copy()).to(
        device=input_ids.device, dtype=torch.int32
    )
