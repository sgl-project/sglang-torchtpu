# SPDX-License-Identifier: Apache-2.0
"""Weight packing and tile schedule for the DFlash2 draft megakernel (K2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFLASH_RING_SLOT_K_U32,
    DFLASH_RING_SLOT_N,
    DFLASH_SMALL,
    DFLASH_SMALL_ROWS,
    DFlashMKConfig,
)

# Per-layer fp8 projection names in kernel argument order (6 per layer = 30 HBM refs).
LAYER_WEIGHT_NAMES = ("aconv", "mconv", "qkv", "o", "gate_up", "down")


class DFlashTile(NamedTuple):
    """One full-K fp8 weight tile streamed into a [2048, 512] u32 (4.0 MiB) ring slot.

    Args:
      name: Logical weight name ("aconv", "qkv", "o", "mconv", "gate_up", "down").
      k_dim: Full contraction dimension K in fp8 elements (<= 8192).
      n0: Starting column offset in fp8 elements (multiple of 128; base offset for rotated/sliced).
      tn: Tile column width in fp8 elements (<= 512, multiple of 128).
      group_idx: Logical group index (for o/down: RS block 0..tp-1; for gate_up: pair 0..6).
      sub_idx: Sub-tile index within group (for o/down: half 0..1; for gate_up: 0=gate, 1=up).
      rotated: True when group_idx rotates across TP ranks (own block streamed last).
      sliced_by_rank: True when Stage 4 conv_slice offsets n0 by rank * conv_proj_local.
    """

    name: str
    k_dim: int
    n0: int
    tn: int
    group_idx: int
    sub_idx: int
    rotated: bool
    sliced_by_rank: bool


class DFlashPackedWeights(NamedTuple):
    """Per-rank device tensors consumed directly by K2 without runtime weight copies.

    Each per-layer fp8 projection stays an independent 2D [K, N] HBM leaf buffer
    (matching serving TpuFp8LinearMethod buffers and avoiding XLA slice_bitcast_fusion
    copies on stacked [L, K, N] arrays). Only norms, conv bases, and scales are packed
    into one [L, DFLASH_SMALL_ROWS, H] f32 slab once at load time.
    """

    smalls: jax.Array
    final_norm: jax.Array
    aconv_w: tuple[jax.Array, ...]
    mconv_w: tuple[jax.Array, ...]
    qkv_w: tuple[jax.Array, ...]
    o_w: tuple[jax.Array, ...]
    gate_up_w: tuple[jax.Array, ...]
    down_w: tuple[jax.Array, ...]
    head_w: jax.Array
    head_s: jax.Array

    def flat_layer_weights(self) -> tuple[jax.Array, ...]:
        """Flatten 6 * n_layers per-layer 2D fp8 HBM weight refs in LAYER_WEIGHT_NAMES order."""
        return (
            *self.aconv_w,
            *self.mconv_w,
            *self.qkv_w,
            *self.o_w,
            *self.gate_up_w,
            *self.down_w,
        )


def dflash_layer_tiles(cfg: DFlashMKConfig) -> tuple[DFlashTile, ...]:
    """Build the static per-layer tile sequence in exact consumption order.

    Every tile holds the full contraction dimension K and <= 512 output columns,
    fitting inside one [2048, 512] u32 (4.0 MiB) ring slot so no matmul needs
    cross-slot K-accumulation and the ring hands directly to K3 fp8_head_topk_body:
      - aconv / mconv: 4 x [8192, 512] (unsliced), or 1 x [8192, 256] (conv_slice).
      - qkv: 2 x [8192, 512] (Q) + 1 x [8192, 256] (KV) = 3 tiles.
      - o: 16 x [1024, 512] (2 halves per TP8 RS block, rotated so own block runs last).
      - gate_up: 14 x [8192, 512] interleaved (gate_i, up_i) for immediate SiLU*mul.
      - down: 16 x [3584, 512] (2 halves per TP8 RS block, rotated so own block runs last).

    Args:
      cfg: Validated DFlashMKConfig.

    Returns:
      Tuple of DFlashTile descriptors for one draft layer (57 unsliced, 51 sliced).
    """
    tk_max = DFLASH_RING_SLOT_K_U32 * 4  # 8192 fp8 elements
    tn_max = DFLASH_RING_SLOT_N  # 512 fp8 elements
    h = cfg.hidden
    hl = cfg.hidden_local
    if h > tk_max:
        raise ValueError(f"hidden={h} exceeds ring slot K capacity {tk_max}")
    tiles: list[DFlashTile] = []

    def add_conv(name: str) -> None:
        if cfg.conv_slice and cfg.tp > 1:
            local_n = cfg.conv_proj_local
            tn = min(tn_max, local_n)
            for ni in range(local_n // tn):
                tiles.append(
                    DFlashTile(
                        name=name,
                        k_dim=h,
                        n0=ni * tn,
                        tn=tn,
                        group_idx=ni,
                        sub_idx=0,
                        rotated=False,
                        sliced_by_rank=True,
                    )
                )
        else:
            tn = min(tn_max, cfg.conv_proj_out)
            for ni in range(cfg.conv_proj_out // tn):
                tiles.append(
                    DFlashTile(
                        name=name,
                        k_dim=h,
                        n0=ni * tn,
                        tn=tn,
                        group_idx=ni,
                        sub_idx=0,
                        rotated=False,
                        sliced_by_rank=False,
                    )
                )

    def add_row_parallel(name: str, k_dim: int) -> None:
        rotate = cfg.tp > 1 and not cfg.few_rows_mode
        n_blocks = cfg.tp if cfg.tp > 1 else (h // tn_max)
        block_w = hl if cfg.tp > 1 else tn_max
        tn = min(tn_max, block_w)
        halves = block_w // tn
        for bi in range(n_blocks):
            for hi in range(halves):
                tiles.append(
                    DFlashTile(
                        name=name,
                        k_dim=k_dim,
                        n0=bi * block_w + hi * tn,
                        tn=tn,
                        group_idx=bi,
                        sub_idx=hi,
                        rotated=rotate,
                        sliced_by_rank=False,
                    )
                )

    add_conv("aconv")

    q_tn = min(tn_max, cfg.q_dim)
    for ni in range(cfg.q_dim // q_tn):
        tiles.append(
            DFlashTile(
                name="qkv",
                k_dim=h,
                n0=ni * q_tn,
                tn=q_tn,
                group_idx=0,
                sub_idx=ni,
                rotated=False,
                sliced_by_rank=False,
            )
        )
    tiles.append(
        DFlashTile(
            name="qkv",
            k_dim=h,
            n0=cfg.q_dim,
            tn=2 * cfg.kv_dim,
            group_idx=1,
            sub_idx=0,
            rotated=False,
            sliced_by_rank=False,
        )
    )

    add_row_parallel("o", cfg.q_dim)
    add_conv("mconv")

    gu_tn = min(tn_max, cfg.inter_local)
    for gi in range(cfg.inter_local // gu_tn):
        tiles.append(
            DFlashTile(
                name="gate_up",
                k_dim=h,
                n0=gi * gu_tn,
                tn=gu_tn,
                group_idx=gi,
                sub_idx=0,
                rotated=False,
                sliced_by_rank=False,
            )
        )
        tiles.append(
            DFlashTile(
                name="gate_up",
                k_dim=h,
                n0=cfg.inter_local + gi * gu_tn,
                tn=gu_tn,
                group_idx=gi,
                sub_idx=1,
                rotated=False,
                sliced_by_rank=False,
            )
        )

    add_row_parallel("down", cfg.inter_local)
    return tuple(tiles)


def _pad_1d_to_h(arr: jax.Array, hidden: int) -> jax.Array:
    """Pad a 1D [width] array to [hidden] f32."""
    flat = arr.reshape(-1).astype(jnp.float32)
    pad = hidden - flat.shape[0]
    if pad == 0:
        return flat
    return jnp.pad(flat, (0, pad))


def pack_dflash_smalls(
    w: Mapping[str, Any], *, cfg: DFlashMKConfig
) -> tuple[jax.Array, jax.Array]:
    """Pack per-layer norms, conv base kernels, and fp8 scales into one [L, 24, H] f32 slab.

    Accepts the per-layer leaf-array schema from ``anvil_dflash_draft_mk.py``.

    Args:
      w: Weight mapping holding per-layer leaf arrays for norms, conv bases, and fp8 scales.
      cfg: Validated DFlashMKConfig.

    Returns:
      Tuple (smalls [n_layers, DFLASH_SMALL_ROWS, hidden] f32, final_norm [8, hidden] f32).
    """
    n_layers = cfg.n_layers
    h = cfg.hidden
    layer_slabs: list[jax.Array] = []
    zero_row = jnp.zeros((h,), jnp.float32)

    for layer in range(n_layers):
        rows: list[jax.Array] = [zero_row] * DFLASH_SMALL_ROWS
        rows[DFLASH_SMALL["input_norm_w"]] = _pad_1d_to_h(w["in_norm_w"][layer], h)
        rows[DFLASH_SMALL["post_attn_norm_w"]] = _pad_1d_to_h(
            w["post_norm_w"][layer], h
        )
        rows[DFLASH_SMALL["q_norm_w"]] = _pad_1d_to_h(w["q_norm_w"][layer], h)
        rows[DFLASH_SMALL["k_norm_w"]] = _pad_1d_to_h(w["k_norm_w"][layer], h)

        ab0 = w["attn_conv_base0"][layer].reshape(cfg.conv_taps, h).astype(jnp.float32)
        ab1 = w["attn_conv_base1"][layer].reshape(cfg.conv_taps, h).astype(jnp.float32)
        mb0 = w["mlp_conv_base0"][layer].reshape(cfg.conv_taps, h).astype(jnp.float32)
        mb1 = w["mlp_conv_base1"][layer].reshape(cfg.conv_taps, h).astype(jnp.float32)
        rows[DFLASH_SMALL["aconv_base_in_t0"]] = ab0[0]
        rows[DFLASH_SMALL["aconv_base_in_t1"]] = ab0[1]
        rows[DFLASH_SMALL["aconv_base_out_t0"]] = ab1[0]
        rows[DFLASH_SMALL["aconv_base_out_t1"]] = ab1[1]
        rows[DFLASH_SMALL["mconv_base_in_t0"]] = mb0[0]
        rows[DFLASH_SMALL["mconv_base_in_t1"]] = mb0[1]
        rows[DFLASH_SMALL["mconv_base_out_t0"]] = mb1[0]
        rows[DFLASH_SMALL["mconv_base_out_t1"]] = mb1[1]

        rows[DFLASH_SMALL["aconv_s"]] = _pad_1d_to_h(w["attn_conv_s"][layer], h)
        rows[DFLASH_SMALL["qkv_s"]] = _pad_1d_to_h(w["qkv_s"][layer], h)
        rows[DFLASH_SMALL["o_s"]] = _pad_1d_to_h(w["o_s"][layer], h)
        rows[DFLASH_SMALL["mconv_s"]] = _pad_1d_to_h(w["mlp_conv_s"][layer], h)
        rows[DFLASH_SMALL["gate_up_s"]] = _pad_1d_to_h(w["gate_up_s"][layer], h)
        rows[DFLASH_SMALL["down_s"]] = _pad_1d_to_h(w["down_s"][layer], h)
        layer_slabs.append(jnp.stack(rows, axis=0))

    smalls = jnp.stack(layer_slabs, axis=0)
    fn_row = w["final_norm_w"].reshape(1, h).astype(jnp.float32)
    final_norm = jnp.concatenate([fn_row, jnp.zeros((7, h), jnp.float32)], axis=0)
    return smalls, final_norm


def pack_dflash_weights(
    w: Mapping[str, Any], *, cfg: DFlashMKConfig
) -> DFlashPackedWeights:
    """Build a DFlashPackedWeights bundle from per-rank leaf K-major fp8 weight tensors.

    Args:
      w: Per-rank weight dictionary (anvil_dflash_draft_mk.py leaf-array schema).
        If ``"dflash_smalls"`` and ``"dflash_final_norm"`` are already present,
        they are reused directly without runtime packing.
      cfg: Validated DFlashMKConfig.

    Returns:
      DFlashPackedWeights ready for direct consumption by build_dflash_draft_kernel.
    """
    if "dflash_smalls" in w and "dflash_final_norm" in w:
        smalls = w["dflash_smalls"]
        final_norm = w["dflash_final_norm"]
    else:
        smalls, final_norm = pack_dflash_smalls(w, cfg=cfg)
    head_s = w["head_s"].reshape(1, cfg.v_pad).astype(jnp.float32)
    return DFlashPackedWeights(
        smalls=smalls,
        final_norm=final_norm,
        aconv_w=tuple(w["attn_conv_w"]),
        mconv_w=tuple(w["mlp_conv_w"]),
        qkv_w=tuple(w["qkv_w"]),
        o_w=tuple(w["o_w"]),
        gate_up_w=tuple(w["gate_up_w"]),
        down_w=tuple(w["down_w"]),
        head_w=w["head_w"],
        head_s=head_s,
    )
