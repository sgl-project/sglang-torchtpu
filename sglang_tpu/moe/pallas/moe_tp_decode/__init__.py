# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""MoE-TP decode MoE layer in one Pallas call, all-reduce included (TPU7x).

For MoE layers served with tensor-parallel experts (`moe_ep_size == 1`: every
rank holds all routed experts, each with a slice of the intermediate dim, and
its slice of the shared expert) at decode token counts up to 64. One Pallas
call per rank streams the experts any token picked, runs this rank's shared
expert slice, combines `shared + routed_scaling_factor * routed` and all-reduces
the result in-kernel, so the decoder layer skips its FFN all-reduce.

It is the MoE-TP counterpart of `fused_moe_decode` (which serves
`moe_ep_size == tp_size`) and is selected by the same
`--moe-runner-backend pallas_tpu_fused_decode`.

Modules:
  - `kernel`: the Pallas kernel (`moe_tp_decode`, `can_use_moe_tp_decode`).
  - `all_reduce`: the in-kernel reduce-scatter + all-gather it ends with.
  - `routing`: SGLang top-k output to the kernel's routing table.
  - `op`: TorchTPU custom op, layer preparation and dispatch.
"""

import math

# Pure-int packed MXFP4 layout protocol shared between kernel.py, gmm_v2.py,
# mxfp4_tpu_util.py, fused_moe_op.py, and fused_moe_decode_op.py (no jax/torch).
# One uint8 sublane tile (8 sublanes x 4 bytes) and lane width; avoids unaligned DMA.
MXFP4_SCALE_ALIGN = 32
MXFP4_LANE_ALIGN = 128
# K permutation group: 8 blocks x 8 u32 rows x 4 E5M2 values = 256 FP4 codes.
MXFP4_PERM_BLOCKS = 8
MXFP4_PERM_U32_ROWS = 8
MXFP4_PERM_GROUP = MXFP4_PERM_BLOCKS * MXFP4_PERM_U32_ROWS * 4
MXFP4_U8_SPLAT_U32 = 0x01010101


def permute_mxfp4_last(a):
    """Reorder last axis ``[..., N]`` (``N % 256 == 0``) to match ``perm_k`` (involution)."""
    return (
        a.reshape(
            *a.shape[:-1],
            a.shape[-1] // MXFP4_PERM_GROUP,
            MXFP4_PERM_BLOCKS,
            MXFP4_PERM_U32_ROWS,
            4,
        )
        .swapaxes(-3, -2)
        .reshape(a.shape)
    )


def mxfp4_shift_e5m2(w_f8, s_raw):
    """Apply ``uint8`` E5M2 shift bytes ``[K/32, N]`` to ``perm_k`` ``e5m2`` ``[K, N]``."""
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    k, cols = w_f8.shape
    ng = k // MXFP4_PERM_GROUP
    shift = s_raw.astype(jnp.uint32) * jnp.uint32(MXFP4_U8_SPLAT_U32)
    # perm_k puts the 8 blocks across the 8-sublane axis (zero vslreplicate).
    w_u = pltpu.bitcast(w_f8, jnp.uint32).reshape(
        ng, MXFP4_PERM_U32_ROWS, MXFP4_PERM_BLOCKS, cols
    )
    return pltpu.bitcast(
        (w_u + shift.reshape(ng, 1, MXFP4_PERM_BLOCKS, cols)).reshape(k // 4, cols),
        jnp.float8_e5m2,
    )


def mxfp4_scale_shape(k: int, n: int, *, allow_fold: bool = True) -> tuple[int, int]:
    """32-row-aligned ``(rows, cols)`` for packed uint8 E5M2 shift scales.

    When ``k // 32 < 32`` (e.g. ``k=256`` -> 8 rows) and ``allow_fold`` is set,
    packs ``fold = 32 // gcd(k // 32, 32)`` lane-aligned column slices vertically
    to avoid 4x sublane padding; otherwise pads rows to a multiple of 32.
    """
    kb = k // 32
    fold = MXFP4_SCALE_ALIGN // math.gcd(kb, MXFP4_SCALE_ALIGN)
    if (
        allow_fold
        and kb < MXFP4_SCALE_ALIGN
        and fold > 1
        and n % (fold * MXFP4_LANE_ALIGN) == 0
    ):
        return kb * fold, n // fold
    rows = ((kb + MXFP4_SCALE_ALIGN - 1) // MXFP4_SCALE_ALIGN) * MXFP4_SCALE_ALIGN
    return rows, n
