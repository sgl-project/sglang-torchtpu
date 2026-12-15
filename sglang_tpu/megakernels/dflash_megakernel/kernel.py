# SPDX-License-Identifier: Apache-2.0
"""Fused 5-layer DFlash2 draft Pallas megakernel (K2) with K3 head/top-k tail.

One grid-less ``pallas_call`` per TP rank executes:
  1. Optional in-kernel all-reduce of partial block embeddings.
  2. All 5 DFlash2 draft transformer layers:
     - RMSNorm -> grouped 2-tap conv prepare (with optional Stage 4 column-sliced
       kernel_projection + all-gather) -> QKV -> per-head QK-RMSNorm + neox RoPE ->
       non-causal SWA paged attention (block rows appended in VMEM, zero HBM write) ->
       o_proj with rotated streamed reduce-scatter + all-gather -> fused conv finish
       + residual add + post-attention RMSNorm -> MLP conv prepare -> interleaved
       gate_up + SiLU*mul -> down_proj with rotated streamed reduce-scatter +
       all-gather -> fused conv finish + residual add + next norm.
  3. Final RMSNorm -> draft-row extraction (slots 1..3 of each 4-token block) ->
     K3 ``fp8_head_topk_body`` tail reusing the same 4 MiB weight ring.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.dflash_megakernel.config import (
    CONV_EXPAND_COLS,
    CONV_EXPAND_GROUPS,
    DFLASH_RING_SLOT_K_U32,
    DFLASH_RING_SLOT_N,
    DFLASH_SMALL,
    DFLASH_SMALL_ROWS,
    DFlashMKConfig,
)
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    LAYER_WEIGHT_NAMES,
    DFlashTile,
    dflash_layer_tiles,
)
from sglang_tpu.megakernels.muse_megakernel.common.coll import Coll
from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE, LOG2E, NEG
from sglang_tpu.megakernels.muse_megakernel.common.dots import _fp8_dot
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _bf16_bits,
    _pack_bf16x2,
    _unpack_bf16x2,
)

# Contraction chunk in u32 words (64 u32 = 256 fp8 elements per MXU step).
# Sub-tile width uses 512 cols when R <= 32 (single pass over both weights and LHS)
# and 256 cols when R > 32 (single pass over weights while staying <= 64 VREGs).
_FP8_DOT_CHUNK_WORDS = 64
# Output column strip width for VALU conv/norm passes to stay <= 24 VREGs.
_VALU_COL_STEP = 512
# K3 head top-k all-gather payload width in u32 words (fits k <= 64).
_HEAD_TOPK_AG_WIDTH = LANE


def _kv_jnp_dtype(cfg: DFlashMKConfig) -> jnp.dtype:
    return jnp.float8_e4m3fn if cfg.kv_dtype == "fp8_e4m3" else jnp.bfloat16


def dflash_scratch_plan(cfg: DFlashMKConfig) -> list[tuple[str, Any]]:
    """Declare VMEM and DMA semaphore scratch buffers for K2 + K3 tail.

    Args:
      cfg: Validated DFlashMKConfig.

    Returns:
      Ordered list of (name, pltpu.VMEM | pltpu.SemaphoreType.DMA) descriptors.
    """
    r = cfg.rows
    h = cfg.hidden
    hl = cfg.hidden_local
    m_pad = cfg.draft_rows_pad
    tp = cfg.tp
    kv_dt = _kv_jnp_dtype(cfg)

    from sglang_tpu.kernels.fp8_head_topk import fp8_head_topk_scratch

    k3_scratch = fp8_head_topk_scratch(
        m_pad=m_pad,
        hidden=h,
        tp=tp,
        k=cfg.top_k,
        include_ring=False,
        include_coll_pad=(tp > 1),
    )

    items: list[tuple[str, Any]] = [
        # Unified 4.0 MiB/slot fp8 weight ring, reused directly by K3 fp8_head_topk_body.
        (
            "ring",
            pltpu.VMEM(
                (cfg.ring_slots, DFLASH_RING_SLOT_K_U32, DFLASH_RING_SLOT_N),
                jnp.uint32,
            ),
        ),
        ("ring_sems", pltpu.SemaphoreType.DMA((cfg.ring_slots,))),
        # Double-buffered per-layer smalls slab (norms, conv bases, fp8 scales).
        ("smalls", pltpu.VMEM((2, DFLASH_SMALL_ROWS, h), jnp.float32)),
        ("small_sems", pltpu.SemaphoreType.DMA((2,))),
        ("final_norm", pltpu.VMEM((8, h), jnp.float32)),
        ("misc_sems", pltpu.SemaphoreType.DMA((2,))),
        # Main residual stream and current-sublayer bf16 LHS.
        ("residual", pltpu.VMEM((r, h), jnp.float32)),
        ("lhs", pltpu.VMEM((r, h), jnp.bfloat16)),
        # Constant 0/1 MXU expansion matrix for grouped conv (128 groups -> 2048 cols).
        (
            "conv_expand",
            pltpu.VMEM((CONV_EXPAND_GROUPS, CONV_EXPAND_COLS), jnp.bfloat16),
        ),
        # Side-0 (prepare) and side-1 (finish) conv deltas [R, 2*512] f32.
        ("conv_side0", pltpu.VMEM((r, cfg.conv_proj_out // 2), jnp.float32)),
        ("conv_side1", pltpu.VMEM((r, cfg.conv_proj_out // 2), jnp.float32)),
        # Attention staging (Q, K, V, and output) in VMEM.
        ("q_buf", pltpu.VMEM((r, cfg.q_dim), jnp.float32)),
        ("attn_buf", pltpu.VMEM((r, cfg.q_dim), jnp.float32)),
        ("k_buf", pltpu.VMEM((r, cfg.kv_dim), jnp.float32)),
        ("v_buf", pltpu.VMEM((r, cfg.kv_dim), jnp.float32)),
        # MLP SiLU*up activation staging [R, inter_local] + 512-col f32 gate scratch.
        ("act_buf", pltpu.VMEM((r, cfg.inter_local), jnp.bfloat16)),
        ("gate_tmp", pltpu.VMEM((r, DFLASH_RING_SLOT_N), jnp.float32)),
        # Double-buffered SWA KV chunk ring: 2 slots x kv_chunk_pages pages.
        (
            "kv_chunk",
            pltpu.VMEM(
                (
                    2,
                    cfg.kv_chunk_pages,
                    cfg.page_size,
                    cfg.kv_heads_packed,
                    cfg.kv_packing,
                    cfg.head_dim,
                ),
                kv_dt,
            ),
        ),
        ("kv_sems", pltpu.SemaphoreType.DMA((2, cfg.kv_chunk_pages))),
        # K3 streaming head/top-k scratch (exact shapes from fp8_head_topk_scratch).
        ("top_v", k3_scratch["top_v"]),
        ("top_i", k3_scratch["top_i"]),
        ("head_ag_send", k3_scratch["ag_send"]),
    ]

    if tp > 1:
        n_kinds = 1  # head_topk
        if cfg.few_rows_mode:
            items += [
                ("few_send", pltpu.VMEM((r, h // 2), jnp.uint32)),
                ("pad_o_few", pltpu.VMEM((tp, r, h // 2), jnp.uint32)),
                ("pad_d_few", pltpu.VMEM((tp, r, h // 2), jnp.uint32)),
            ]
            n_kinds += 2
        else:
            items += [
                ("xpack", pltpu.VMEM((r, h // 2), jnp.uint32)),
                ("ag_send", pltpu.VMEM((r, hl // 2), jnp.uint32)),
                ("pad_o_rs", pltpu.VMEM((tp, r, hl // 2), jnp.uint32)),
                ("pad_o_ag", pltpu.VMEM((tp, r, hl // 2), jnp.uint32)),
                ("pad_d_rs", pltpu.VMEM((tp, r, hl // 2), jnp.uint32)),
                ("pad_d_ag", pltpu.VMEM((tp, r, hl // 2), jnp.uint32)),
            ]
            n_kinds += 4
        if cfg.conv_slice:
            cw = cfg.conv_proj_local // 2
            items += [
                ("conv_send", pltpu.VMEM((r, cw), jnp.uint32)),
                ("pad_aconv", pltpu.VMEM((tp, r, cw), jnp.uint32)),
                ("pad_mconv", pltpu.VMEM((tp, r, cw), jnp.uint32)),
            ]
            n_kinds += 2
        items += [
            ("pad_head_topk", k3_scratch["coll_pad"]),
            ("coll_ssems", pltpu.SemaphoreType.DMA((n_kinds,))),
            ("coll_rsems", pltpu.SemaphoreType.DMA((n_kinds,))),
        ]
        if cfg.pair_ag >= 1:
            items += [
                ("pair_ssems", pltpu.SemaphoreType.DMA((n_kinds,))),
                ("pair_rsems", pltpu.SemaphoreType.DMA((n_kinds,))),
            ]
    return items


def dflash_scratch_vmem_bytes(cfg: DFlashMKConfig) -> int:
    """Exact VMEM bytes of dflash_scratch_plan(cfg) (excluding VMEM in/out specs)."""
    total = 0
    for _, spec in dflash_scratch_plan(cfg):
        if isinstance(spec, pl.MemoryRef) and spec.memory_space == pltpu.VMEM:
            total += math.prod(spec.shape) * jnp.dtype(spec.dtype).itemsize
    return total


class _DFlashWeightStream:
    """Global multi-layer HBM->VMEM fp8 weight prefetch ring.

    Tiles across all 5 draft layers share one monotonic global index
    ``g = layer * T + t``, landing in slot ``g % ring_slots``. Refills cross
    both matvec boundaries (overlapping attention & ICI collectives) and layer
    boundaries without requiring ``T % ring_slots == 0``.
    """

    def __init__(
        self,
        *,
        cfg: DFlashMKConfig,
        weights: dict[str, Any],
        ring: Any,
        sems: Any,
        tiles: tuple[DFlashTile, ...],
        me: Any,
    ) -> None:
        self.cfg = cfg
        self.weights = weights
        self.ring = ring
        self.sems = sems
        self.tiles = tiles
        self.me = me
        self.slots = cfg.ring_slots
        self.depth = cfg.stream_depth
        self.t_per_layer = len(tiles)
        self.total_tiles = cfg.n_layers * self.t_per_layer
        self.ranges: dict[str, tuple[int, int]] = {}
        for idx, tile in enumerate(tiles):
            if tile.name not in self.ranges:
                self.ranges[tile.name] = (idx, idx + 1)
            else:
                self.ranges[tile.name] = (self.ranges[tile.name][0], idx + 1)

    def phys_block(self, tile: DFlashTile):
        """Physical RS block index for a rotated row-parallel tile (own block last)."""
        if not tile.rotated:
            return tile.group_idx
        return jax.lax.rem(tile.group_idx + self.me + 1, self.cfg.tp)

    def phys_n0(self, tile: DFlashTile):
        """Physical starting output column in HBM / smalls scale row."""
        if tile.rotated:
            pb = self.phys_block(tile)
            return pl.multiple_of(
                pb * self.cfg.hidden_local + tile.sub_idx * tile.tn, LANE
            )
        if tile.sliced_by_rank:
            return pl.multiple_of(self.me * self.cfg.conv_proj_local + tile.n0, LANE)
        return tile.n0

    def _copy(self, global_idx: int):
        layer = global_idx // self.t_per_layer
        tile = self.tiles[global_idx % self.t_per_layer]
        slot = global_idx % self.slots
        k_words = tile.k_dim // 4
        c0 = self.phys_n0(tile)
        src = (
            self.weights[tile.name][layer]
            .bitcast(jnp.uint32)
            .at[pl.ds(0, k_words), pl.ds(c0, tile.tn)]
        )
        dst = self.ring.at[slot, pl.ds(0, k_words), pl.ds(0, tile.tn)]
        return pltpu.make_async_copy(src, dst, self.sems.at[slot])

    def prologue(self) -> None:
        """Issue initial prefetch window before layer 0 begins."""
        for g in range(min(self.depth, self.total_tiles)):
            self._copy(g).start()

    def wait(self, layer: int, t: int):
        """Wait for tile (layer, t) and return its ring slot ref."""
        g = layer * self.t_per_layer + t
        self._copy(g).wait()
        return self.ring.at[g % self.slots]

    def refill(self, layer: int, t: int) -> None:
        """Issue the tile depth slots ahead of (layer, t) if within the 5-layer schedule."""
        g_next = layer * self.t_per_layer + t + self.depth
        if g_next < self.total_tiles:
            self._copy(g_next).start()


def _init_conv_expand(expand_ref: Any) -> None:
    """Populate the [128, 2048] bf16 0/1 group->channel repeat matrix in VMEM once."""
    r_idx = jax.lax.broadcasted_iota(jnp.int32, (CONV_EXPAND_GROUPS, LANE), 0)
    g_lane = jax.lax.broadcasted_iota(jnp.int32, (CONV_EXPAND_GROUPS, LANE), 1) // 16
    for s in range(CONV_EXPAND_COLS // LANE):
        expand_ref[:, pl.ds(s * LANE, LANE)] = (
            (g_lane + jnp.int32(s * (LANE // 16))) == r_idx
        ).astype(jnp.bfloat16)


def _dot_all_rows_sub(
    lhs_ref: Any,
    w_slot: Any,
    scale_row: jax.Array,
    *,
    k_dim: int,
    n_off: int,
    tn_sub: int,
    rows: int,
) -> jax.Array:
    """Run _fp8_dot over ALL R rows against [k_dim/4, tn_sub] of a VMEM weight tile.

    Running all R rows in one pass over w_slot (splitting N into 256-col sub-tiles
    instead of tiling R outside _fp8_dot) loads every weight word from VMEM exactly
    once even at R=48..64 while keeping [R, 256] acc + [64, 256] w inside 64 VREGs.
    """

    def _lhs_chunk(c_half: int, cw_half: int, _use_fp8: bool) -> jax.Array:
        return lhs_ref[:, pl.ds(c_half * 8, cw_half * 8)].astype(jnp.bfloat16)

    return _fp8_dot(
        None,
        w_slot.at[:, pl.ds(n_off, tn_sub)],
        scale_row[:, n_off : n_off + tn_sub],
        k_dim,
        tn_sub,
        chunk_words=_FP8_DOT_CHUNK_WORDS,
        lhs_chunk_fn=_lhs_chunk,
        nrows=rows,
    )


def _expand_conv_delta_512(
    delta_ref: Any,
    expand_ref: Any,
    *,
    r0: int,
    rt: int,
    tap: int,
    col0: int,
    conv_groups: int,
) -> jax.Array:
    """Expand 32 conv groups into 512 channels via one exact 0/1 bf16 MXU dot."""
    gc = col0 // CONV_EXPAND_COLS  # 0..3 (128-group chunk)
    sc = (col0 % CONV_EXPAND_COLS) // _VALU_COL_STEP  # 0..3 (512-col strip)
    g0 = tap * conv_groups + gc * CONV_EXPAND_GROUPS
    d_g = delta_ref[pl.ds(r0, rt), pl.ds(g0, CONV_EXPAND_GROUPS)].astype(jnp.bfloat16)
    e_tile = expand_ref[:, pl.ds(sc * _VALU_COL_STEP, _VALU_COL_STEP)]
    return jnp.dot(d_g, e_tile, preferred_element_type=jnp.float32)


def _conv_prepare_inplace(
    lhs_ref: Any,
    delta_ref: Any,
    expand_ref: Any,
    sm_ref: Any,
    *,
    base_t0_row: int,
    base_t1_row: int,
    cfg: DFlashMKConfig,
) -> None:
    """Apply DFlashGroupedConv.prepare in-place on lhs_ref [R, H] bf16.

    Each row tile (rt in {8, 16}) holds an integer number of 4- or 8-token DFlash
    blocks, so a 1-row sublane roll masked by ``(row % block_size) >= 1`` never
    crosses a tile or block boundary.
    """
    rt = cfg.effective_row_tile
    has_tap1 = (jax.lax.broadcasted_iota(jnp.int32, (rt, 1), 0) % cfg.block_size) >= 1
    for r0 in range(0, cfg.rows, rt):
        for col0 in range(0, cfg.hidden, _VALU_COL_STEP):
            d0 = _expand_conv_delta_512(
                delta_ref,
                expand_ref,
                r0=r0,
                rt=rt,
                tap=0,
                col0=col0,
                conv_groups=cfg.conv_groups,
            )
            b0 = sm_ref[base_t0_row : base_t0_row + 1, pl.ds(col0, _VALU_COL_STEP)]
            x_c = lhs_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)].astype(
                jnp.float32
            )
            y_c = (b0 + d0) * x_c
            d1 = _expand_conv_delta_512(
                delta_ref,
                expand_ref,
                r0=r0,
                rt=rt,
                tap=1,
                col0=col0,
                conv_groups=cfg.conv_groups,
            )
            b1 = sm_ref[base_t1_row : base_t1_row + 1, pl.ds(col0, _VALU_COL_STEP)]
            x_shift = jnp.where(has_tap1, pltpu.roll(x_c, shift=1, axis=0), 0.0)
            y_c = y_c + (b1 + d1) * x_shift
            lhs_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)] = y_c.astype(
                jnp.bfloat16
            )


def _rmsnorm_vmem(
    src_ref: Any,
    dst_ref: Any,
    norm_w_ref: Any,
    *,
    norm_row: int,
    cfg: DFlashMKConfig,
) -> None:
    """RMSNorm src_ref [R, H] f32 -> dst_ref [R, H] bf16 using one XLU sum per row tile."""
    rt = cfg.effective_row_tile
    inv_h = jnp.float32(1.0 / cfg.hidden)
    eps = jnp.float32(cfg.rms_eps)
    for r0 in range(0, cfg.rows, rt):
        sq_lanes = jnp.zeros((rt, LANE), jnp.float32)
        for col0 in range(0, cfg.hidden, _VALU_COL_STEP):
            x_c = src_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)]
            for lc in range(0, _VALU_COL_STEP, LANE):
                xl = x_c[:, lc : lc + LANE]
                sq_lanes = sq_lanes + xl * xl
        inv = jax.lax.rsqrt(jnp.sum(sq_lanes, axis=1, keepdims=True) * inv_h + eps)
        for col0 in range(0, cfg.hidden, _VALU_COL_STEP):
            x_c = src_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)]
            w_c = norm_w_ref[norm_row : norm_row + 1, pl.ds(col0, _VALU_COL_STEP)]
            dst_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)] = (
                x_c * inv * w_c
            ).astype(jnp.bfloat16)


def _fused_conv_finish_residual_norm(
    *,
    get_block_fn,
    residual_ref: Any,
    lhs_out_ref: Any,
    delta_ref: Any,
    expand_ref: Any,
    sm_ref: Any,
    base_t0_row: int,
    base_t1_row: int,
    norm_ref: Any,
    norm_row: int,
    cfg: DFlashMKConfig,
) -> None:
    """Fused conv.finish + residual add + RMSNorm over [R, H] without extra H-wide buffers.

    Args:
      get_block_fn: Callable ``(r0, rt, col0) -> [rt, 512] f32`` supplying the
        all-reduced sublayer output strip.
      residual_ref: In/out [R, H] f32 residual stream (rounded to bf16 after add).
      lhs_out_ref: Output [R, H] bf16 normalized hidden states.
      delta_ref: Saved side-1 conv deltas [R, 1024] f32.
      expand_ref: Constant [128, 2048] bf16 group->channel expand matrix.
      sm_ref: Current layer's smalls VMEM ref.
      base_t0_row: Smalls row index for side-1 tap-0 base kernel.
      base_t1_row: Smalls row index for side-1 tap-1 base kernel.
      norm_ref: VMEM ref holding the RMSNorm weight (sm_ref or final_norm).
      norm_row: Row index inside norm_ref.
      cfg: Validated DFlashMKConfig.
    """
    rt = cfg.effective_row_tile
    has_tap1 = (jax.lax.broadcasted_iota(jnp.int32, (rt, 1), 0) % cfg.block_size) >= 1
    inv_h = jnp.float32(1.0 / cfg.hidden)
    eps = jnp.float32(cfg.rms_eps)

    for r0 in range(0, cfg.rows, rt):
        sq_lanes = jnp.zeros((rt, LANE), jnp.float32)
        for col0 in range(0, cfg.hidden, _VALU_COL_STEP):
            x_c = get_block_fn(r0, rt, col0)
            d0 = _expand_conv_delta_512(
                delta_ref,
                expand_ref,
                r0=r0,
                rt=rt,
                tap=0,
                col0=col0,
                conv_groups=cfg.conv_groups,
            )
            b0 = sm_ref[base_t0_row : base_t0_row + 1, pl.ds(col0, _VALU_COL_STEP)]
            y_c = (b0 + d0) * x_c
            d1 = _expand_conv_delta_512(
                delta_ref,
                expand_ref,
                r0=r0,
                rt=rt,
                tap=1,
                col0=col0,
                conv_groups=cfg.conv_groups,
            )
            b1 = sm_ref[base_t1_row : base_t1_row + 1, pl.ds(col0, _VALU_COL_STEP)]
            x_shift = jnp.where(has_tap1, pltpu.roll(x_c, shift=1, axis=0), 0.0)
            conv_out = (y_c + (b1 + d1) * x_shift).astype(jnp.bfloat16)
            res_new = (
                (
                    residual_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)]
                    + conv_out.astype(jnp.float32)
                )
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
            residual_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)] = res_new
            for lc in range(0, _VALU_COL_STEP, LANE):
                xl = res_new[:, lc : lc + LANE]
                sq_lanes = sq_lanes + xl * xl
        inv = jax.lax.rsqrt(jnp.sum(sq_lanes, axis=1, keepdims=True) * inv_h + eps)
        for col0 in range(0, cfg.hidden, _VALU_COL_STEP):
            r_c = residual_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)]
            w_c = norm_ref[norm_row : norm_row + 1, pl.ds(col0, _VALU_COL_STEP)]
            lhs_out_ref[pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)] = (
                r_c * inv * w_c
            ).astype(jnp.bfloat16)


def _qk_norm_and_neox_rope(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    cos_full_ref: Any,
    sin_signed_ref: Any,
    sm_ref: Any,
    *,
    cfg: DFlashMKConfig,
) -> None:
    """Apply per-head QK-RMSNorm (with learned weights) and neox RoPE in-place.

    Neox RoPE swaps [x1, x2] via one 128-lane half-roll (shift=64):
      rotated = x * [cos, cos] + roll(x, 64, axis=1) * [-sin, sin].
    Own-block K and V are rounded to kv_dtype in VMEM (no HBM write).
    """
    rt = cfg.effective_row_tile
    hd = cfg.head_dim
    eps = jnp.float32(cfg.rms_eps)
    kv_dt = _kv_jnp_dtype(cfg)
    qw = sm_ref[DFLASH_SMALL["q_norm_w"] : DFLASH_SMALL["q_norm_w"] + 1, :hd]
    kw = sm_ref[DFLASH_SMALL["k_norm_w"] : DFLASH_SMALL["k_norm_w"] + 1, :hd]

    for r0 in range(0, cfg.rows, rt):
        cos_f = cos_full_ref[pl.ds(r0, rt), :]
        sin_s = sin_signed_ref[pl.ds(r0, rt), :]
        for h in range(cfg.q_heads):
            qh = q_ref[pl.ds(r0, rt), pl.ds(h * hd, hd)]
            q_inv = jax.lax.rsqrt(jnp.mean(qh * qh, axis=-1, keepdims=True) + eps)
            qn = (qh * q_inv * qw).astype(jnp.bfloat16).astype(jnp.float32)
            qr = qn * cos_f + pltpu.roll(qn, shift=hd // 2, axis=1) * sin_s
            q_ref[pl.ds(r0, rt), pl.ds(h * hd, hd)] = qr.astype(jnp.bfloat16).astype(
                jnp.float32
            )
        kh = k_ref[pl.ds(r0, rt), :]
        k_inv = jax.lax.rsqrt(jnp.mean(kh * kh, axis=-1, keepdims=True) + eps)
        kn = (kh * k_inv * kw).astype(jnp.bfloat16).astype(jnp.float32)
        kr = kn * cos_f + pltpu.roll(kn, shift=hd // 2, axis=1) * sin_s
        vh = v_ref[pl.ds(r0, rt), :]
        if kv_dt == jnp.float8_e4m3fn:
            # float8_e4m3fn has no Inf (|x| > 464 rounds to NaN); saturate to
            # [-448, +448] to match RPA v3 _quantize_kv_to_fp8.
            fp8_finfo = jnp.finfo(jnp.float8_e4m3fn)
            fp8_lo = jnp.float32(float(fp8_finfo.min))
            fp8_hi = jnp.float32(float(fp8_finfo.max))
            kr = jnp.clip(kr, fp8_lo, fp8_hi)
            vh = jnp.clip(vh, fp8_lo, fp8_hi)
        k_ref[pl.ds(r0, rt), :] = (
            kr.astype(jnp.bfloat16).astype(kv_dt).astype(jnp.float32)
        )
        v_ref[pl.ds(r0, rt), :] = (
            vh.astype(jnp.bfloat16).astype(kv_dt).astype(jnp.float32)
        )


def _unpack_fused_kv_k(page_ref: Any, *, cfg: DFlashMKConfig) -> jax.Array:
    """Unpack K [page_size, 128] from one VMEM page [page_size, 1, kv_packing, 128]."""
    u = page_ref.bitcast(jnp.uint32).reshape(cfg.page_size, cfg.head_dim)[...]
    if cfg.kv_dtype == "fp8_e4m3":
        # TpuFusedMHATokenToKVPool kv_packing=4: byte 0 = K, byte 1 = V, bytes 2..3 = 0.
        return pltpu.bitcast(u.astype(jnp.uint16).astype(jnp.uint8), jnp.float8_e4m3fn)
    # kv_packing=2 (bfloat16): low 16 bits = K, high 16 bits = V.
    return pltpu.bitcast(u.astype(jnp.uint16), jnp.bfloat16)


def _unpack_fused_kv_v(page_ref: Any, *, cfg: DFlashMKConfig) -> jax.Array:
    """Unpack V [page_size, 128] from one VMEM page [page_size, 1, kv_packing, 128]."""
    u = page_ref.bitcast(jnp.uint32).reshape(cfg.page_size, cfg.head_dim)[...]
    if cfg.kv_dtype == "fp8_e4m3":
        return pltpu.bitcast(
            (u >> 8).astype(jnp.uint16).astype(jnp.uint8), jnp.float8_e4m3fn
        )
    return pltpu.bitcast((u >> 16).astype(jnp.uint16), jnp.bfloat16)


def _swa_attention(
    *,
    kv_hbm: Any,
    next_kv_hbm: Any = None,
    kv_lens_ref: Any,
    page_indices_ref: Any,
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    attn_out_ref: Any,
    kv_chunk_ref: Any,
    kv_sems_ref: Any,
    cfg: DFlashMKConfig,
    prefetched_req0: bool = False,
) -> None:
    """Non-causal SWA paged attention over all b requests for 1 local KV head.

    Each request's 4 block tokens x 8 Q heads form a single [32, 128] query
    matrix sharing 1 KV head. Cached SWA context pages stream through a
    double-buffered 4-page (1024-token) KV ring with cross-request and
    cross-layer prefetching; the request's own 4 block K/V rows attend
    directly from VMEM (is_causal=False, zero HBM KV write).
    """
    hd = cfg.head_dim
    hq = cfg.q_heads
    q_blk = cfg.block_size
    ps = cfg.page_size
    cp = cfg.kv_chunk_pages
    cpt = cp * ps  # 1024 tokens per chunk
    win = cfg.sliding_window
    max_pg = cfg.max_pages_per_req
    sm_scale_log2 = jnp.float32((hd**-0.5) * LOG2E)

    def req_chunk_bounds(j: Any):
        ctx_len = jnp.maximum(kv_lens_ref[j] - q_blk, 0)
        first_tok = jnp.maximum(ctx_len - win + 1, 0)
        first_ch = first_tok // cpt
        n_ch = jnp.where(ctx_len > 0, (ctx_len - 1) // cpt - first_ch + 1, 0)
        return ctx_len, first_ch, n_ch

    def start_chunk(hbm_ref: Any, j: Any, ci: Any, slot: Any) -> None:
        base_ent = j * max_pg
        for pi in range(cp):
            pg_no = jnp.minimum(ci * cp + pi, max_pg - 1)
            page_id = page_indices_ref[base_ent + pg_no]
            pltpu.make_async_copy(
                hbm_ref.at[page_id],
                kv_chunk_ref.at[slot, pi],
                kv_sems_ref.at[slot, pi],
            ).start()

    def wait_chunk(hbm_ref: Any, j: Any, ci: Any, slot: int) -> None:
        base_ent = j * max_pg
        for pi in range(cp):
            pg_no = jnp.minimum(ci * cp + pi, max_pg - 1)
            page_id = page_indices_ref[base_ent + pg_no]
            pltpu.make_async_copy(
                hbm_ref.at[page_id],
                kv_chunk_ref.at[slot, pi],
                kv_sems_ref.at[slot, pi],
            ).wait()

    # Load 8-row-aligned slices of Q/K/V and pick each request's q_blk rows in VREGs.
    def load_req_blk(ref: Any, j: int, width: int) -> jax.Array:
        if q_blk == 4:
            blk_r0 = (j // 2) * 8
            blk = ref[pl.ds(blk_r0, 8), pl.ds(0, width)]
            return blk[0:4, :] if (j % 2 == 0) else blk[4:8, :]
        return ref[pl.ds(j * q_blk, q_blk), pl.ds(0, width)]

    _, fc0, nch0 = req_chunk_bounds(0)
    if not prefetched_req0:
        pl.when(nch0 > 0)(lambda: start_chunk(kv_hbm, 0, fc0, 0))

    page_iota = jax.lax.broadcasted_iota(jnp.int32, (1, ps), 1)
    v_page_iota = jax.lax.broadcasted_iota(jnp.int32, (ps, 1), 0)
    own_iota = jax.lax.broadcasted_iota(jnp.int32, (1, 8), 1)
    # Token offset t in 0..q_blk-1 for each row (t * hq + h) of the [q_blk * hq, 128] query tile.
    q_tok_off = jax.lax.broadcasted_iota(jnp.int32, (q_blk * hq, 1), 0) // hq

    base_slot = jnp.int32(0)
    for j in range(cfg.n_req):
        ctx_len, first_ch, n_ch = req_chunk_bounds(j)
        if j + 1 < cfg.n_req:
            _, fc_nxt, nch_nxt = req_chunk_bounds(j + 1)
        else:
            fc_nxt, nch_nxt = jnp.int32(0), jnp.int32(0)

        # Assemble [q_blk * hq, 128] query tile ordered as (t * hq + h) using 8-row-aligned load.
        q_blk_arr = load_req_blk(q_ref, j, cfg.q_dim)  # [q_blk, 1024]
        q_parts = [
            q_blk_arr[t : t + 1, h * hd : (h + 1) * hd]
            for t in range(q_blk)
            for h in range(hq)
        ]
        q_scaled = (jnp.concatenate(q_parts, axis=0) * sm_scale_log2).astype(
            jnp.bfloat16
        )
        # Earliest live key position per query row: k_pos >= ctx_len + q_tok_off - win + 1.
        row_win_min = ctx_len + q_tok_off - jnp.int32(win - 1)  # [32, 1]
        v_win_min = ctx_len - jnp.int32(win - 1)

        init_carry = (
            jnp.full((q_blk * hq, 1), NEG, jnp.float32),
            jnp.zeros((q_blk * hq, 1), jnp.float32),
            jnp.zeros((q_blk * hq, hd), jnp.float32),
        )

        def chunk_step(ci_rel, carry):
            m, lsum, acc = carry
            ci = first_ch + ci_rel
            slot = (base_slot + ci_rel) % 2
            other_slot = 1 - slot

            # Prefetch next chunk of this request, OR request j+1's first chunk when on
            # the last chunk of request j so req j+1 hides under all 4 pages of compute.
            @pl.when(ci_rel + 1 < n_ch)
            def _prefetch_same():
                start_chunk(kv_hbm, j, ci + 1, other_slot)

            if j + 1 < cfg.n_req:

                @pl.when((ci_rel + 1 == n_ch) & (nch_nxt > 0))
                def _prefetch_next_req():
                    start_chunk(kv_hbm, j + 1, fc_nxt, other_slot)

            # Wait all 4 pages upfront, then unpack K before Q@K^T and V only after exp2.
            def consume_slot(s: int):
                wait_chunk(kv_hbm, j, ci, s)
                m_cur, l_cur, a_cur = m, lsum, acc
                for pi in range(cp):
                    k_pg = _unpack_fused_kv_k(kv_chunk_ref.at[s, pi], cfg=cfg)
                    scores = jax.lax.dot_general(
                        q_scaled,
                        k_pg,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    k_base = (ci * cp + pi) * ps
                    k_pos = k_base + page_iota
                    live = (k_pos < ctx_len) & (k_pos >= row_win_min)
                    scores = jnp.where(live, scores, NEG)
                    m_new = jnp.maximum(m_cur, jnp.max(scores, axis=1, keepdims=True))
                    corr = jnp.exp2(m_cur - m_new)
                    p = jnp.where(live, jnp.exp2(scores - m_new), jnp.float32(0.0))
                    l_cur = l_cur * corr + jnp.sum(p, axis=1, keepdims=True)
                    v_pg = _unpack_fused_kv_v(kv_chunk_ref.at[s, pi], cfg=cfg)
                    v_pos = k_base + v_page_iota
                    v_live = (v_pos < ctx_len) & (v_pos >= v_win_min)
                    v_pg = jnp.where(
                        v_live, v_pg.astype(jnp.bfloat16), jnp.bfloat16(0.0)
                    )
                    a_cur = a_cur * corr + jnp.dot(
                        p.astype(jnp.bfloat16), v_pg, preferred_element_type=jnp.float32
                    )
                    m_cur = m_new
                return m_cur, l_cur, a_cur

            return jax.lax.cond(
                slot == 0,
                lambda: consume_slot(0),
                lambda: consume_slot(1),
            )

        m, lsum, acc = jax.lax.fori_loop(0, n_ch, chunk_step, init_carry)

        if j + 1 < cfg.n_req:

            @pl.when((n_ch == 0) & (nch_nxt > 0))
            def _prefetch_from_empty():
                start_chunk(kv_hbm, j + 1, fc_nxt, base_slot)

        base_slot = (base_slot + n_ch) % 2

        # On the last request, all layer KV chunks are done; overlap next layer's req 0
        # chunk 0 across own-block attention + o_proj + MLP + next aconv/qkv/qk_norm.
        if j + 1 == cfg.n_req and next_kv_hbm is not None:
            pl.when(nch0 > 0)(lambda: start_chunk(next_kv_hbm, 0, fc0, 0))

        # Own block tokens (is_causal=False: all q_blk queries attend to all q_blk block keys).
        if q_blk == 4:
            k_4 = load_req_blk(k_ref, j, hd).astype(jnp.bfloat16)
            v_4 = load_req_blk(v_ref, j, hd).astype(jnp.bfloat16)
            z_4 = jnp.zeros((4, hd), jnp.bfloat16)
            k_8 = jnp.concatenate([k_4, z_4], axis=0)
            v_8 = jnp.concatenate([v_4, z_4], axis=0)
        else:
            k_8 = load_req_blk(k_ref, j, hd).astype(jnp.bfloat16)
            v_8 = load_req_blk(v_ref, j, hd).astype(jnp.bfloat16)
        s_own = jax.lax.dot_general(
            q_scaled, k_8, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        if q_blk < 8:
            s_own = jnp.where(own_iota < q_blk, s_own, NEG)
        m_new = jnp.maximum(m, jnp.max(s_own, axis=1, keepdims=True))
        corr = jnp.exp2(m - m_new)
        p_own = jnp.exp2(s_own - m_new)
        lsum = lsum * corr + jnp.sum(p_own, axis=1, keepdims=True)
        acc = acc * corr + jnp.dot(
            p_own.astype(jnp.bfloat16), v_8, preferred_element_type=jnp.float32
        )
        out = acc / jnp.maximum(lsum, jnp.float32(1e-30))  # [32, 128] f32

        r0 = j * q_blk
        for t in range(q_blk):
            attn_out_ref[pl.ds(r0 + t, 1), :] = jnp.concatenate(
                [out[t * hq + h : t * hq + h + 1, :] for h in range(hq)], axis=1
            )


def _extract_draft_rows(
    lhs_ref: Any, draft_h_out_ref: Any, *, cfg: DFlashMKConfig
) -> None:
    """Extract slots 1..block_size-1 of each block from lhs_ref [R, H] -> draft_h [m_pad, H].

    Uses 8-row-aligned VMEM loads and 512-column strips so every operation stays
    sublane-aligned and under 24 VREGs.
    """
    b = cfg.n_req
    q_blk = cfg.block_size
    m_draft = cfg.draft_rows
    m_pad = cfg.draft_rows_pad
    pad_tail = m_pad - m_draft

    for col0 in range(0, cfg.hidden, _VALU_COL_STEP):
        parts: list[jax.Array] = []
        for j in range(b):
            if q_blk == 4:
                blk = lhs_ref[pl.ds((j // 2) * 8, 8), pl.ds(col0, _VALU_COL_STEP)]
                parts.append(blk[1:4, :] if (j % 2 == 0) else blk[5:8, :])
            else:
                blk = lhs_ref[pl.ds(j * q_blk, q_blk), pl.ds(col0, _VALU_COL_STEP)]
                parts.append(blk[1:q_blk, :])
        if pad_tail > 0:
            parts.append(jnp.zeros((pad_tail, _VALU_COL_STEP), jnp.bfloat16))
        packed = jnp.concatenate(parts, axis=0)
        draft_h_out_ref[:, pl.ds(col0, _VALU_COL_STEP)] = packed


def build_dflash_draft_kernel(cfg: DFlashMKConfig, *, axis_name: str = "model"):
    """Build the grid-less Pallas body and scratch list for K2 + K3 tail.

    Args:
      cfg: Validated DFlashMKConfig.
      axis_name: Mesh axis name for TP collectives (default "model").

    Returns:
      Tuple (kernel_fn, scratch_specs).
    """
    from sglang_tpu.kernels.fp8_head_topk import fp8_head_topk_body

    c = cfg.validate()
    tiles = dflash_layer_tiles(c)
    scratch = dflash_scratch_plan(c)
    snames = [name for name, _ in scratch]
    tp = c.tp
    hl = c.hidden_local
    rt = c.effective_row_tile
    dot_tn_sub = 512 if c.rows <= 32 else 256

    def kernel(
        kv_lens_ref,
        page_indices_ref,
        emb_ref,
        cos_full_ref,
        sin_signed_ref,
        smalls_hbm,
        final_norm_hbm,
        head_w_hbm,
        head_s_vmem,
        *rest,
    ):
        n_layers = c.n_layers
        n_lw = len(LAYER_WEIGHT_NAMES) * n_layers
        lw_refs = rest[:n_lw]
        weights = {
            name: lw_refs[i * n_layers : (i + 1) * n_layers]
            for i, name in enumerate(LAYER_WEIGHT_NAMES)
        }
        kv_bufs = rest[n_lw : n_lw + n_layers]
        cand_ids_out, cand_vals_out, draft_h_out = rest[
            n_lw + n_layers : n_lw + n_layers + 3
        ]
        S = dict(zip(snames, rest[n_lw + n_layers + 3 :]))

        me = jax.lax.axis_index(axis_name) if tp > 1 else jnp.int32(0)

        # Entry barrier: ensure no peer remote DMA lands before this rank enters.
        if tp > 1:
            barrier = pltpu.get_barrier_semaphore()
            for d in range(1, tp):
                pl.semaphore_signal(barrier, device_id=(jnp.mod(me + d, tp),))
            pl.semaphore_wait(barrier, tp - 1)

        # Initialize Coll with disjoint pad and semaphore per collective kind.
        coll = None
        if tp > 1:
            coll_pads: dict[str, Any] = {"head_topk": S["pad_head_topk"]}
            if c.few_rows_mode:
                coll_pads["o_few"] = S["pad_o_few"]
                coll_pads["d_few"] = S["pad_d_few"]
            else:
                coll_pads["o_rs"] = S["pad_o_rs"]
                coll_pads["o_ag"] = S["pad_o_ag"]
                coll_pads["d_rs"] = S["pad_d_rs"]
                coll_pads["d_ag"] = S["pad_d_ag"]
            if c.conv_slice:
                coll_pads["aconv_ag"] = S["pad_aconv"]
                coll_pads["mconv_ag"] = S["pad_mconv"]
            coll = Coll(
                tp,
                me,
                axis_name,
                coll_pads,
                S["coll_ssems"],
                S["coll_rsems"],
                order="xor",
                pair_ag=c.pair_ag,
                pair_ssems=S["pair_ssems"] if c.pair_ag >= 1 else None,
                pair_rsems=S["pair_rsems"] if c.pair_ag >= 1 else None,
            )

        ws = _DFlashWeightStream(
            cfg=c,
            weights=weights,
            ring=S["ring"],
            sems=S["ring_sems"],
            tiles=tiles,
            me=me,
        )

        def smalls_copy(layer: int, slot: int):
            return pltpu.make_async_copy(
                smalls_hbm.at[layer], S["smalls"].at[slot], S["small_sems"].at[slot]
            )

        # Kick off layer 0 smalls, weight ring prologue, and conv_expand init before embed AR.
        smalls_copy(0, 0).start()
        ws.prologue()
        _init_conv_expand(S["conv_expand"])

        # Step 1: Load embeddings (and all-reduce if partial), storing into residual [R, H].
        if c.emb_is_partial and tp > 1:
            if c.few_rows_mode:
                # Pack in 1024-col blocks (512 u32 words each) to match our unpack helper.
                for m in range(tp):
                    c0 = emb_ref[:, pl.ds(m * hl, _VALU_COL_STEP)].astype(jnp.float32)
                    c1 = emb_ref[
                        :, pl.ds(m * hl + _VALU_COL_STEP, _VALU_COL_STEP)
                    ].astype(jnp.float32)
                    S["few_send"][:, pl.ds(m * (hl // 2), hl // 2)] = _bf16_bits(c0) | (
                        _bf16_bits(c1) << 16
                    )
                pad_e = coll.gather_few("d_few", S["few_send"], me)
                for m in range(tp):
                    acc_blk = _unpack_bf16x2(pad_e[0, :, pl.ds(m * (hl // 2), hl // 2)])
                    for d in range(1, tp):
                        acc_blk = acc_blk + _unpack_bf16x2(
                            pad_e[d, :, pl.ds(m * (hl // 2), hl // 2)]
                        )
                    S["residual"][:, pl.ds(m * hl, hl)] = acc_blk.astype(
                        jnp.bfloat16
                    ).astype(jnp.float32)
            else:
                send_e, finish_e = coll.reduce_scatter_cols_streamed(
                    "d_rs", S["xpack"], hl // 2
                )
                for m in range(tp):
                    for r0 in range(0, c.rows, rt):
                        c0 = emb_ref[
                            pl.ds(r0, rt), pl.ds(m * hl, _VALU_COL_STEP)
                        ].astype(jnp.float32)
                        c1 = emb_ref[
                            pl.ds(r0, rt),
                            pl.ds(m * hl + _VALU_COL_STEP, _VALU_COL_STEP),
                        ].astype(jnp.float32)
                        S["xpack"][pl.ds(r0, rt), pl.ds(m * (hl // 2), hl // 2)] = (
                            _bf16_bits(c0) | (_bf16_bits(c1) << 16)
                        )
                    send_e(m)
                pad_rs = finish_e()
                for r0 in range(0, c.rows, rt):
                    mine = _unpack_bf16x2(pad_rs[0, pl.ds(r0, rt), :])
                    for d in range(1, tp):
                        mine = mine + _unpack_bf16x2(pad_rs[d, pl.ds(r0, rt), :])
                    S["ag_send"][pl.ds(r0, rt), :] = _pack_bf16x2(mine)
                pad_ag = coll.all_gather_start("d_ag", S["ag_send"], me)()
                for m in range(tp):
                    for r0 in range(0, c.rows, rt):
                        S["residual"][pl.ds(r0, rt), pl.ds(m * hl, hl)] = (
                            _unpack_bf16x2(pad_ag[m, pl.ds(r0, rt), :])
                        )
        else:
            for r0 in range(0, c.rows, rt):
                for col0 in range(0, c.hidden, _VALU_COL_STEP):
                    S["residual"][pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)] = emb_ref[
                        pl.ds(r0, rt), pl.ds(col0, _VALU_COL_STEP)
                    ].astype(jnp.float32)

        # Layer 0 input_layernorm (residual is emb; no prior layer output to add).
        smalls_copy(0, 0).wait()
        _rmsnorm_vmem(
            S["residual"],
            S["lhs"],
            S["smalls"].at[0],
            norm_row=DFLASH_SMALL["input_norm_w"],
            cfg=c,
        )

        # Helpers for conv projection + row-parallel projection + AR.
        def run_conv_proj(
            layer: int,
            name: str,
            scale_key: str,
            ag_kind: str,
            sm_ref: Any,
        ) -> None:
            t0, t1 = ws.ranges[name]
            s_row = DFLASH_SMALL[scale_key]
            if c.conv_slice and tp > 1:
                local_n = c.conv_proj_local
                # Single [8192, 256] tile per rank -> pack bf16x2 -> all-gather -> side0/side1.
                for t in range(t0, t1):
                    tile = tiles[t]
                    w_slot = ws.wait(layer, t)
                    c0_phys = ws.phys_n0(tile)
                    sc = sm_ref[s_row : s_row + 1, pl.ds(c0_phys, tile.tn)]
                    part = _dot_all_rows_sub(
                        S["lhs"],
                        w_slot,
                        sc,
                        k_dim=tile.k_dim,
                        n_off=0,
                        tn_sub=tile.tn,
                        rows=c.rows,
                    )
                    S["conv_send"][:, pl.ds(tile.n0 // 2, tile.tn // 2)] = _pack_bf16x2(
                        part
                    )
                    ws.refill(layer, t)
                pad_c = coll.all_gather_start(ag_kind, S["conv_send"], me)()
                # Unpack ranks 0..3 -> conv_side0 [R, 1024], ranks 4..7 -> conv_side1 [R, 1024].
                half_ranks = tp // 2
                for d in range(half_ranks):
                    for r0 in range(0, c.rows, rt):
                        S["conv_side0"][pl.ds(r0, rt), pl.ds(d * local_n, local_n)] = (
                            _unpack_bf16x2(pad_c[d, pl.ds(r0, rt), :])
                        )
                        S["conv_side1"][pl.ds(r0, rt), pl.ds(d * local_n, local_n)] = (
                            _unpack_bf16x2(pad_c[half_ranks + d, pl.ds(r0, rt), :])
                        )
                return

            # Unsliced: 4 tiles of [8192, 512] -> tiles 0..1 to conv_side0, 2..3 to conv_side1.
            half_out = c.conv_proj_out // 2
            for t in range(t0, t1):
                tile = tiles[t]
                w_slot = ws.wait(layer, t)
                sc = sm_ref[s_row : s_row + 1, pl.ds(tile.n0, tile.tn)]
                dst_ref = S["conv_side0"] if tile.n0 < half_out else S["conv_side1"]
                dst_c0 = tile.n0 if tile.n0 < half_out else (tile.n0 - half_out)
                tn_sub = min(dot_tn_sub, tile.tn)
                for n_off in range(0, tile.tn, tn_sub):
                    dst_ref[:, pl.ds(dst_c0 + n_off, tn_sub)] = _dot_all_rows_sub(
                        S["lhs"],
                        w_slot,
                        sc,
                        k_dim=tile.k_dim,
                        n_off=n_off,
                        tn_sub=tn_sub,
                        rows=c.rows,
                    )
                ws.refill(layer, t)

        def run_row_parallel_and_finish(
            *,
            layer: int,
            name: str,
            in_ref: Any,
            scale_key: str,
            rs_kind: str,
            ag_kind: str,
            few_kind: str,
            sm_ref: Any,
            base_t0_row: int,
            base_t1_row: int,
            norm_ref: Any,
            norm_row: int,
        ) -> None:
            t0, t1 = ws.ranges[name]
            s_row = DFLASH_SMALL[scale_key]

            if tp == 1:
                # Single-device path: stage [R, H] in temp dict per tile, then finish+norm.
                out_cols: dict[int, jax.Array] = {}
                for t in range(t0, t1):
                    tile = tiles[t]
                    w_slot = ws.wait(layer, t)
                    sc = sm_ref[s_row : s_row + 1, pl.ds(tile.n0, tile.tn)]
                    tn_sub = min(dot_tn_sub, tile.tn)
                    parts = [
                        _dot_all_rows_sub(
                            in_ref,
                            w_slot,
                            sc,
                            k_dim=tile.k_dim,
                            n_off=n_off,
                            tn_sub=tn_sub,
                            rows=c.rows,
                        )
                        for n_off in range(0, tile.tn, tn_sub)
                    ]
                    out_cols[tile.n0] = (
                        parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
                    )
                    ws.refill(layer, t)

                def get_tp1(r0: int, rt_: int, col0: int) -> jax.Array:
                    return out_cols[col0][r0 : r0 + rt_, :]

                _fused_conv_finish_residual_norm(
                    get_block_fn=get_tp1,
                    residual_ref=S["residual"],
                    lhs_out_ref=S["lhs"],
                    delta_ref=S["conv_side1"],
                    expand_ref=S["conv_expand"],
                    sm_ref=sm_ref,
                    base_t0_row=base_t0_row,
                    base_t1_row=base_t1_row,
                    norm_ref=norm_ref,
                    norm_row=norm_row,
                    cfg=c,
                )
                return

            if c.few_rows_mode:
                # R <= 8: pack each 1024-col block (2 x 512 tiles) -> one gather_few round.
                for t in range(t0, t1):
                    tile = tiles[t]
                    w_slot = ws.wait(layer, t)
                    sc = sm_ref[s_row : s_row + 1, pl.ds(tile.n0, tile.tn)]
                    dst_base = tile.group_idx * (hl // 2)
                    tn_sub = min(dot_tn_sub, tile.tn)
                    for n_off in range(0, tile.tn, tn_sub):
                        part = _dot_all_rows_sub(
                            in_ref,
                            w_slot,
                            sc,
                            k_dim=tile.k_dim,
                            n_off=n_off,
                            tn_sub=tn_sub,
                            rows=c.rows,
                        )
                        if tile.sub_idx == 0:
                            S["few_send"][:, pl.ds(dst_base + n_off, tn_sub)] = (
                                _bf16_bits(part)
                            )
                        else:
                            lo = S["few_send"][:, pl.ds(dst_base + n_off, tn_sub)]
                            S["few_send"][:, pl.ds(dst_base + n_off, tn_sub)] = lo | (
                                _bf16_bits(part) << 16
                            )
                    ws.refill(layer, t)
                pad_f = coll.gather_few(few_kind, S["few_send"], me)

                def get_few(r0: int, rt_: int, col0: int) -> jax.Array:
                    m = col0 // hl
                    half = (col0 % hl) // _VALU_COL_STEP
                    u_sl = pl.ds(m * (hl // 2), hl // 2)
                    tot = _unpack_bf16x2(pad_f[0, pl.ds(r0, rt_), u_sl])
                    for d in range(1, tp):
                        tot = tot + _unpack_bf16x2(pad_f[d, pl.ds(r0, rt_), u_sl])
                    tot = tot.astype(jnp.bfloat16).astype(jnp.float32)
                    return (
                        tot[:, :_VALU_COL_STEP]
                        if half == 0
                        else tot[:, _VALU_COL_STEP:]
                    )

                _fused_conv_finish_residual_norm(
                    get_block_fn=get_few,
                    residual_ref=S["residual"],
                    lhs_out_ref=S["lhs"],
                    delta_ref=S["conv_side1"],
                    expand_ref=S["conv_expand"],
                    sm_ref=sm_ref,
                    base_t0_row=base_t0_row,
                    base_t1_row=base_t1_row,
                    norm_ref=norm_ref,
                    norm_row=norm_row,
                    cfg=c,
                )
                return

            # Rotated streamed reduce-scatter + all-gather (own block runs last).
            send_col, finish_rs = coll.reduce_scatter_cols_streamed(
                rs_kind, S["xpack"], hl // 2
            )
            for t in range(t0, t1):
                tile = tiles[t]
                w_slot = ws.wait(layer, t)
                c0_phys = ws.phys_n0(tile)
                sc = sm_ref[s_row : s_row + 1, pl.ds(c0_phys, tile.tn)]
                pb = ws.phys_block(tile)
                x_c0 = pl.multiple_of(pb * (hl // 2), LANE)
                tn_sub = min(dot_tn_sub, tile.tn)
                if tile.sub_idx == 0:
                    # Stage low-16 bf16 bits in xpack to carry 0 VREGs across ws.wait.
                    for n_off in range(0, tile.tn, tn_sub):
                        part0 = _dot_all_rows_sub(
                            in_ref,
                            w_slot,
                            sc,
                            k_dim=tile.k_dim,
                            n_off=n_off,
                            tn_sub=tn_sub,
                            rows=c.rows,
                        )
                        S["xpack"][:, pl.ds(x_c0 + n_off, tn_sub)] = _bf16_bits(part0)
                    ws.refill(layer, t)
                else:
                    for n_off in range(0, tile.tn, tn_sub):
                        part1 = _dot_all_rows_sub(
                            in_ref,
                            w_slot,
                            sc,
                            k_dim=tile.k_dim,
                            n_off=n_off,
                            tn_sub=tn_sub,
                            rows=c.rows,
                        )
                        lo_bits = S["xpack"][:, pl.ds(x_c0 + n_off, tn_sub)]
                        S["xpack"][:, pl.ds(x_c0 + n_off, tn_sub)] = lo_bits | (
                            _bf16_bits(part1) << 16
                        )
                    ws.refill(layer, t)
                    send_col(pb)
            pad_rs = finish_rs()
            for r0 in range(0, c.rows, rt):
                mine = _unpack_bf16x2(pad_rs[0, pl.ds(r0, rt), :])
                for d in range(1, tp):
                    mine = mine + _unpack_bf16x2(pad_rs[d, pl.ds(r0, rt), :])
                S["ag_send"][pl.ds(r0, rt), :] = _pack_bf16x2(mine)
            pad_ag = coll.all_gather_start(ag_kind, S["ag_send"], me)()

            def get_rsag(r0: int, rt_: int, col0: int) -> jax.Array:
                m = col0 // hl
                half = (col0 % hl) // _VALU_COL_STEP
                w_u32 = pad_ag[m, pl.ds(r0, rt_), :]
                if half == 0:
                    return jax.lax.bitcast_convert_type(w_u32 << 16, jnp.float32)
                return jax.lax.bitcast_convert_type(
                    w_u32 & jnp.uint32(0xFFFF0000), jnp.float32
                )

            _fused_conv_finish_residual_norm(
                get_block_fn=get_rsag,
                residual_ref=S["residual"],
                lhs_out_ref=S["lhs"],
                delta_ref=S["conv_side1"],
                expand_ref=S["conv_expand"],
                sm_ref=sm_ref,
                base_t0_row=base_t0_row,
                base_t1_row=base_t1_row,
                norm_ref=norm_ref,
                norm_row=norm_row,
                cfg=c,
            )

        # Step 2: 5 DFlash2 draft transformer layers (unrolled for clean static refs).
        fn_cp = pltpu.make_async_copy(
            final_norm_hbm, S["final_norm"], S["misc_sems"].at[0]
        )
        # Prefetch layer 0 request 0 chunk 0 across layer 0's aconv + qkv + qk_norm.
        cpt0 = c.kv_chunk_pages * c.page_size
        ctx0 = jnp.maximum(kv_lens_ref[0] - c.block_size, 0)
        ft0 = jnp.maximum(ctx0 - c.sliding_window + 1, 0)
        fc0 = ft0 // cpt0
        nch0 = jnp.where(ctx0 > 0, (ctx0 - 1) // cpt0 - fc0 + 1, 0)

        @pl.when(nch0 > 0)
        def _prefetch_l0_req0_kv():
            for pi in range(c.kv_chunk_pages):
                pg_no = jnp.minimum(
                    fc0 * c.kv_chunk_pages + pi, c.max_pages_per_req - 1
                )
                page_id = page_indices_ref[pg_no]
                pltpu.make_async_copy(
                    kv_bufs[0].at[page_id],
                    S["kv_chunk"].at[0, pi],
                    S["kv_sems"].at[0, pi],
                ).start()

        for layer in range(n_layers):
            slot = layer % 2
            is_last = layer == n_layers - 1
            # Prefetch next layer's smalls (or final_norm on the last layer) across this layer.
            if is_last:
                fn_cp.start()
            else:
                smalls_copy(layer + 1, 1 - slot).start()
            sm_ref = S["smalls"].at[slot]

            # 2a. Attention grouped conv prepare.
            run_conv_proj(layer, "aconv", "aconv_s", "aconv_ag", sm_ref)
            _conv_prepare_inplace(
                S["lhs"],
                S["conv_side0"],
                S["conv_expand"],
                sm_ref,
                base_t0_row=DFLASH_SMALL["aconv_base_in_t0"],
                base_t1_row=DFLASH_SMALL["aconv_base_in_t1"],
                cfg=c,
            )

            # 2b. QKV projection (2 x 512 Q tiles + 1 x 256 KV tile).
            qkv_t0, qkv_t1 = ws.ranges["qkv"]
            qkv_s_row = DFLASH_SMALL["qkv_s"]
            for t in range(qkv_t0, qkv_t1):
                tile = tiles[t]
                w_slot = ws.wait(layer, t)
                sc = sm_ref[qkv_s_row : qkv_s_row + 1, pl.ds(tile.n0, tile.tn)]
                if tile.group_idx == 0:
                    tn_sub = min(dot_tn_sub, tile.tn)
                    for n_off in range(0, tile.tn, tn_sub):
                        S["q_buf"][:, pl.ds(tile.n0 + n_off, tn_sub)] = (
                            _dot_all_rows_sub(
                                S["lhs"],
                                w_slot,
                                sc,
                                k_dim=tile.k_dim,
                                n_off=n_off,
                                tn_sub=tn_sub,
                                rows=c.rows,
                            )
                        )
                else:
                    kv_part = _dot_all_rows_sub(
                        S["lhs"],
                        w_slot,
                        sc,
                        k_dim=tile.k_dim,
                        n_off=0,
                        tn_sub=tile.tn,
                        rows=c.rows,
                    )
                    S["k_buf"][...] = kv_part[:, : c.kv_dim]
                    S["v_buf"][...] = kv_part[:, c.kv_dim :]
                ws.refill(layer, t)

            # 2c. QK-RMSNorm + neox RoPE + non-causal SWA paged attention (req 0 chunk 0
            # already prefetched from layer 0 entry or previous layer's SWA exit).
            _qk_norm_and_neox_rope(
                S["q_buf"],
                S["k_buf"],
                S["v_buf"],
                cos_full_ref,
                sin_signed_ref,
                sm_ref,
                cfg=c,
            )
            _swa_attention(
                kv_hbm=kv_bufs[layer],
                next_kv_hbm=kv_bufs[layer + 1] if layer + 1 < n_layers else None,
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=page_indices_ref,
                q_ref=S["q_buf"],
                k_ref=S["k_buf"],
                v_ref=S["v_buf"],
                attn_out_ref=S["attn_buf"],
                kv_chunk_ref=S["kv_chunk"],
                kv_sems_ref=S["kv_sems"],
                cfg=c,
                prefetched_req0=True,
            )

            # 2d. o_proj + AR + fused attention conv finish + residual + post-attn norm.
            run_row_parallel_and_finish(
                layer=layer,
                name="o",
                in_ref=S["attn_buf"],
                scale_key="o_s",
                rs_kind="o_rs",
                ag_kind="o_ag",
                few_kind="o_few",
                sm_ref=sm_ref,
                base_t0_row=DFLASH_SMALL["aconv_base_out_t0"],
                base_t1_row=DFLASH_SMALL["aconv_base_out_t1"],
                norm_ref=sm_ref,
                norm_row=DFLASH_SMALL["post_attn_norm_w"],
            )

            # 2e. MLP grouped conv prepare.
            run_conv_proj(layer, "mconv", "mconv_s", "mconv_ag", sm_ref)
            _conv_prepare_inplace(
                S["lhs"],
                S["conv_side0"],
                S["conv_expand"],
                sm_ref,
                base_t0_row=DFLASH_SMALL["mconv_base_in_t0"],
                base_t1_row=DFLASH_SMALL["mconv_base_in_t1"],
                cfg=c,
            )

            # 2f. Interleaved gate_up projection + immediate SiLU*mul -> act_buf [R, 3584].
            gu_t0, gu_t1 = ws.ranges["gate_up"]
            gu_s_row = DFLASH_SMALL["gate_up_s"]
            for t in range(gu_t0, gu_t1):
                tile = tiles[t]
                w_slot = ws.wait(layer, t)
                sc = sm_ref[gu_s_row : gu_s_row + 1, pl.ds(tile.n0, tile.tn)]
                tn_sub = min(dot_tn_sub, tile.tn)
                if tile.sub_idx == 0:
                    # Stage f32 gate tile in gate_tmp to carry 0 VREGs across ws.wait.
                    for n_off in range(0, tile.tn, tn_sub):
                        S["gate_tmp"][:, pl.ds(n_off, tn_sub)] = _dot_all_rows_sub(
                            S["lhs"],
                            w_slot,
                            sc,
                            k_dim=tile.k_dim,
                            n_off=n_off,
                            tn_sub=tn_sub,
                            rows=c.rows,
                        )
                    ws.refill(layer, t)
                else:
                    dst_c0 = tile.group_idx * tile.tn
                    for n_off in range(0, tile.tn, tn_sub):
                        u_part = _dot_all_rows_sub(
                            S["lhs"],
                            w_slot,
                            sc,
                            k_dim=tile.k_dim,
                            n_off=n_off,
                            tn_sub=tn_sub,
                            rows=c.rows,
                        )
                        g_part = S["gate_tmp"][:, pl.ds(n_off, tn_sub)]
                        S["act_buf"][:, pl.ds(dst_c0 + n_off, tn_sub)] = (
                            g_part * jax.nn.sigmoid(g_part) * u_part
                        ).astype(jnp.bfloat16)
                    ws.refill(layer, t)

            # Wait for next layer's smalls (or final_norm) before down_proj finish.
            if is_last:
                fn_cp.wait()
                next_norm_ref = S["final_norm"]
                next_norm_row = 0
            else:
                smalls_copy(layer + 1, 1 - slot).wait()
                next_norm_ref = S["smalls"].at[1 - slot]
                next_norm_row = DFLASH_SMALL["input_norm_w"]

            # 2g. down_proj + AR + fused MLP conv finish + residual + next/final norm.
            run_row_parallel_and_finish(
                layer=layer,
                name="down",
                in_ref=S["act_buf"],
                scale_key="down_s",
                rs_kind="d_rs",
                ag_kind="d_ag",
                few_kind="d_few",
                sm_ref=sm_ref,
                base_t0_row=DFLASH_SMALL["mconv_base_out_t0"],
                base_t1_row=DFLASH_SMALL["mconv_base_out_t1"],
                norm_ref=next_norm_ref,
                norm_row=next_norm_row,
            )

        # Step 3: Extract 3*b draft rows (slots 1..3 per 4-token block) into draft_h_out.
        _extract_draft_rows(S["lhs"], draft_h_out, cfg=c)

        # Step 4: Tail K3 fp8_head_topk_body reusing the 4 MiB weight ring directly.
        # Pass the VMEM ref directly so K3 K-chunks from VMEM without hoisting [m_pad, H].
        ids, vals = fp8_head_topk_body(
            draft_h_out,
            head_w_hbm,
            head_s_vmem,
            S["ring"],
            S["ring_sems"],
            S["top_v"],
            S["top_i"],
            S["head_ag_send"],
            coll=coll,
            coll_kind="head_topk",
            me=me,
            tp=tp,
            k=c.top_k,
            vocab_size=c.vocab_size,
            shard_vocab_size=c.v_local,
            num_prefetch=min(c.head_num_prefetch, c.ring_slots - 1),
            output_multiplier=c.output_multiplier,
            final_logit_softcapping=c.final_logit_softcapping,
        )
        # Pad trailing width from k=16 to LANE=128 for Mosaic VMEM output tiling.
        pad_k = LANE - c.top_k
        cand_ids_out[...] = jnp.pad(ids.astype(jnp.int32), ((0, 0), (0, pad_k)))
        cand_vals_out[...] = jnp.pad(vals.astype(jnp.float32), ((0, 0), (0, pad_k)))

    return kernel, [spec for _, spec in scratch]


def dflash_draft_call(cfg: DFlashMKConfig, *, axis_name: str = "model"):
    """Build the per-device ``pallas_call`` wrapper for K2 (called inside ``shard_map``).

    Args:
      cfg: Validated DFlashMKConfig.
      axis_name: Mesh axis name for TP collectives (default "model").

    Returns:
      Callable taking (kv_lens, page_indices, emb_pad, cos_full, sin_signed,
      *packed_weights, *kv_bufs) -> (cand_ids [3*b, k], cand_vals [3*b, k],
      draft_h [3*b, H]).
    """
    c = cfg.validate()
    kernel, scratch_specs = build_dflash_draft_kernel(c, axis_name=axis_name)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    m_pad = c.draft_rows_pad
    m_live = c.draft_rows

    def call(
        kv_lens: jax.Array,
        page_indices: jax.Array,
        emb_pad: jax.Array,
        cos_full: jax.Array,
        sin_signed: jax.Array,
        smalls: jax.Array,
        final_norm: jax.Array,
        head_w: jax.Array,
        head_s: jax.Array,
        *layer_weights_and_kv: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        n_lw = len(LAYER_WEIGHT_NAMES) * c.n_layers
        assert len(layer_weights_and_kv) == n_lw + c.n_layers
        out_shapes = [
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.int32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, c.hidden), jnp.bfloat16),
        ]
        # 2 SMEM metadata + 3 VMEM step inputs + 3 HBM (smalls/final_norm/head_w)
        # + 1 VMEM head_s + 6*L HBM per-layer fp8 weights + L HBM KV buffers.
        in_specs = (
            [smem, smem]
            + [vmem, vmem, vmem]
            + [hbm, hbm, hbm, vmem]
            + [hbm] * (n_lw + c.n_layers)
        )
        out_specs = [vmem, vmem, vmem]
        bs_sfx = "" if c.block_size == 4 else f"_bs{c.block_size}"
        tag = f"dflash_draft_mk_r{c.rows}_b{c.n_req}{bs_sfx}_{'slice' if c.conv_slice else 'full'}"
        ids_pad, vals_pad, draft_h_pad = pl.pallas_call(
            kernel,
            out_shape=out_shapes,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_specs,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=c.vmem_limit_bytes,
                collective_id=c.collective_id if c.tp > 1 else None,
                disable_bounds_checks=True,
            ),
            name=tag,
        )(
            kv_lens,
            page_indices,
            emb_pad,
            cos_full,
            sin_signed,
            smalls,
            final_norm,
            head_w,
            head_s,
            *layer_weights_and_kv,
        )
        return (
            ids_pad[:m_live, : c.top_k],
            vals_pad[:m_live, : c.top_k],
            draft_h_pad[:m_live, :],
        )

    return call
