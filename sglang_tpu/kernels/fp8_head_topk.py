# SPDX-License-Identifier: Apache-2.0
"""Fused weight-only FP8 LM head + distributed exact top-k Pallas kernel (K3).

Streams K-major FP8 LM-head weights (``TpuFp8LmHeadMethod`` tensors, zero copy)
through a 4-DMA VMEM ring (calibrated by Stage 0 arm 104: 3.18 TB/s, eta=0.86),
computes K-chunked BF16xFP8 logits without spilling activations, maintains each
row's exact running top-k across tiles via an adaptive compressed-transpose
bitonic network (strict ``(value DESC, global_id ASC)`` tie-breaking, zero XLU
cross-lane reductions), all-gathers packed ``(val, global_id)`` candidates via
``Coll`` remote DMAs, and merges them in fixed rank order so all TP ranks
return bit-identical IDs.

Exports both:
- ``fp8_head_topk_body`` / ``fp8_head_topk_scratch``: reusable Pallas in-kernel
  tail embedded by K2 (``dflash_draft_block``).
- ``fp8_head_topk``: standalone Pallas entrypoint callable inside
  ``jax.shard_map`` for Anvil benchmarking and SGLang serving.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import msgspec
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.coll import Coll

# Pallas barrier semaphore id for standalone K3 (K1=19, K2=20, Muse MK=6).
HEAD_TOPK_COLLECTIVE_ID = 18
# Vocab columns per streamed weight tile: 8192 x 512 fp8 = 4.0 MiB, matching
# TpuFp8LmHeadMethod._TN so existing weights stream without repacking.
HEAD_TOPK_TILE_N = 512
# TPU hardware vector lane width (minor dim alignment for VMEM and remote DMA).
_LANE = 128
# TPU hardware sublane height (row alignment for VMEM and remote DMA).
_SUBLANE = 8
# Remote-DMA all-gather row width in u32 words: packs up to 64 f32 values and
# 64 i32 global IDs in one 128-lane tile (2 * 64 = 128).
HEAD_TOPK_AG_WIDTH = _LANE
MAX_HEAD_TOPK = _LANE // 2
# Contraction chunk for K-sliced BF16xFP8 dot: 48 x 512 bf16 = 48 KiB = 12
# VREGs (+ 24 VREGs acc = 36 <= 64 VREGs -> 0 activation spills across tiles).
_DOT_K_CHUNK = 512
# Default parallel HBM weight DMAs in flight calibrated by Stage 0 arm 104
# (3.18 TB/s, eta=0.86 on 209.7 MB [8192, 25600] fp8; ring_slots = 6 -> 24 MiB).
DEFAULT_NUM_PREFETCH = 4
DEFAULT_RING_SLOTS = 6
# Scoped VMEM limit for standalone K3: 24 MiB weight ring + < 3 MiB activations,
# scales, running top-k, and collective pads, leaving > 36 MiB headroom in the
# 64 MiB TPUv7x VMEM.
_STANDALONE_VMEM_LIMIT_BYTES = 48 * 1024 * 1024


class HeadTopKSpec(msgspec.Struct, frozen=True):
    """Static shape and hardware budget parameters for K3.

    Attributes:
      m: Logical input row count (e.g. 3*b for draft or 4*b for target).
      m_pad: Row count padded up to a multiple of 8 sublanes.
      hidden: Hidden dimension K (8192 for Muse Spark).
      vp: Padded per-rank vocab columns (multiple of ``tile_n``).
      vocab_size: Global unpadded vocabulary size.
      shard_vocab_size: Logical vocab rows per TP rank before tile padding.
      k: Requested top-k output width (1 <= k <= 64).
      tp: Tensor-parallel world size.
      tile_n: Weight columns per DMA tile (512).
      ring_slots: VMEM weight ring slots (>= num_prefetch + 1).
      num_prefetch: Concurrent weight DMAs kept in flight.
    """

    m: int
    m_pad: int
    hidden: int
    vp: int
    vocab_size: int
    shard_vocab_size: int
    k: int
    tp: int
    tile_n: int = HEAD_TOPK_TILE_N
    ring_slots: int = DEFAULT_RING_SLOTS
    num_prefetch: int = DEFAULT_NUM_PREFETCH

    @property
    def n_tiles(self) -> int:
        return self.vp // self.tile_n

    @property
    def ring_bytes(self) -> int:
        return self.ring_slots * self.hidden * self.tile_n


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _ceil_multiple(value: int, multiple: int) -> int:
    return _ceil_div(value, multiple) * multiple


def _log2_ceil(value: int) -> int:
    return 0 if value <= 1 else math.ceil(math.log2(value))


def _resolve_m_pad(m: int) -> int:
    if m <= 0:
        raise ValueError(f"fp8_head_topk requires m > 0, got {m}")
    return max(_SUBLANE, _ceil_multiple(m, _SUBLANE))


def _resolve_k_pow2(k: int) -> int:
    return max(_SUBLANE, 1 << _log2_ceil(k))


def _chunk_plan(m_pad: int, k_pow2: int) -> tuple[tuple[int, int, int], ...]:
    """Partition ``m_pad`` rows into adaptive ``(r0, rn, br)`` bitonic chunks.

    Greedily peels power-of-two batch sizes ``32, 16, 8`` (subject to
    ``4 * br >= k_pow2`` so each 512-col tile holds at least ``k_pow2``
    elements per lane group). At ``b=12`` (``m_pad=40, k=16``) this emits
    ``(0, 32, 32)`` + ``(32, 8, 8)`` = 20 tiles instead of 32 padded tiles.
    """
    min_br = max(_SUBLANE, k_pow2 // (HEAD_TOPK_TILE_N // _LANE))
    chunks: list[tuple[int, int, int]] = []
    r0 = 0
    while r0 < m_pad:
        rem = m_pad - r0
        if rem >= 24:
            rn = min(32, rem)
            br = 32
        elif rem >= 16:
            rn, br = 16, 16
        else:
            rn = rem
            br = max(min_br, 1 << _log2_ceil(rn))
        chunks.append((r0, rn, br))
        r0 += rn
    return tuple(chunks)


def make_head_topk_spec(
    *,
    m: int,
    hidden: int,
    vp: int,
    vocab_size: int,
    shard_vocab_size: int | None,
    k: int,
    tp: int,
    tile_n: int = HEAD_TOPK_TILE_N,
    ring_slots: int = DEFAULT_RING_SLOTS,
    num_prefetch: int = DEFAULT_NUM_PREFETCH,
) -> HeadTopKSpec:
    """Validate shapes and build a ``HeadTopKSpec``.

    Args:
      m: Logical input rows.
      hidden: Hidden dimension (must be divisible by 32 for FP8 u32 tiling).
      vp: Padded per-rank vocab columns (must be a positive multiple of tile_n).
      vocab_size: Global unpadded vocabulary size.
      shard_vocab_size: Logical vocab columns per rank; defaults to
        ``ceil_div(vocab_size, tp)``.
      k: Requested top-k count (1 <= k <= 64).
      tp: Tensor-parallel world size (>= 1).
      tile_n: Vocab columns per streamed weight tile (512).
      ring_slots: VMEM weight ring slot count (>= 2).
      num_prefetch: Number of concurrent HBM DMAs in flight (>= 1).

    Returns:
      Validated ``HeadTopKSpec``.
    """
    if hidden <= 0 or hidden % 32 != 0:
        raise ValueError(f"hidden must be a positive multiple of 32, got {hidden}")
    if tile_n != HEAD_TOPK_TILE_N:
        raise ValueError(f"tile_n must be {HEAD_TOPK_TILE_N}, got {tile_n}")
    if vp <= 0 or vp % tile_n != 0:
        raise ValueError(f"vp must be a positive multiple of {tile_n}, got {vp}")
    if not (1 <= k <= MAX_HEAD_TOPK):
        raise ValueError(f"fp8_head_topk requires 1 <= k <= {MAX_HEAD_TOPK}, got {k}")
    if tp <= 0:
        raise ValueError(f"tp must be positive, got {tp}")
    if ring_slots < 2:
        raise ValueError(f"ring_slots must be >= 2, got {ring_slots}")
    if num_prefetch < 1:
        raise ValueError(f"num_prefetch must be >= 1, got {num_prefetch}")
    sv = (
        _ceil_div(vocab_size, tp) if shard_vocab_size is None else int(shard_vocab_size)
    )
    if sv > vp:
        raise ValueError(f"shard_vocab_size ({sv}) exceeds padded vp ({vp})")
    n_tiles = vp // tile_n
    eff_prefetch = min(num_prefetch, ring_slots - 1, n_tiles)
    return HeadTopKSpec(
        m=m,
        m_pad=_resolve_m_pad(m),
        hidden=hidden,
        vp=vp,
        vocab_size=vocab_size,
        shard_vocab_size=sv,
        k=k,
        tp=tp,
        tile_n=tile_n,
        ring_slots=ring_slots,
        num_prefetch=eff_prefetch,
    )


def fp8_head_topk_scratch(
    *,
    m_pad: int,
    hidden: int,
    tp: int,
    k: int = 16,
    tile_n: int = HEAD_TOPK_TILE_N,
    ring_slots: int = DEFAULT_RING_SLOTS,
    ring_dtype: jnp.dtype = jnp.float8_e4m3fn,
    include_ring: bool = True,
    include_coll_pad: bool = True,
) -> dict[str, Any]:
    """Return Pallas scratch specs required by ``fp8_head_topk_body``.

    Args:
      m_pad: Input row count padded to a multiple of 8 sublanes.
      hidden: Hidden dimension K (8192 for Muse Spark).
      tp: Tensor-parallel world size.
      k: Requested top-k width (1 <= k <= 64).
      tile_n: Vocab columns per weight tile (512).
      ring_slots: VMEM weight ring slots (default 6 -> 24 MiB).
      ring_dtype: Weight ring element dtype (``float8_e4m3fn`` or ``uint32``).
      include_ring: Include ``w_ring`` and ``w_sems``; set False when K2 aliases
        its own weight ring and DMA semaphores.
      include_coll_pad: Include ``coll_pad``; set False when the caller already
        registers the ``"head_topk"`` pad inside its ``Coll`` pads dictionary.

    Returns:
      Dictionary mapping scratch names (``w_ring``, ``w_sems``, ``top_v``,
      ``top_i``, ``ag_send``, ``coll_pad``) to Pallas memory-space specs.
    """
    if m_pad % _SUBLANE != 0 or m_pad <= 0:
        raise ValueError(
            f"m_pad must be a positive multiple of {_SUBLANE}, got {m_pad}"
        )
    if not (1 <= k <= MAX_HEAD_TOPK):
        raise ValueError(f"fp8_head_topk requires 1 <= k <= {MAX_HEAD_TOPK}, got {k}")
    k_pow2 = _resolve_k_pow2(k)
    n_chunks = len(_chunk_plan(m_pad, k_pow2))
    scratches: dict[str, Any] = {}
    if include_ring:
        if jnp.dtype(ring_dtype) == jnp.uint32:
            ring_shape = (ring_slots, hidden // 4, tile_n)
        elif jnp.dtype(ring_dtype) == jnp.float8_e4m3fn:
            ring_shape = (ring_slots, hidden, tile_n)
        else:
            raise ValueError(
                f"ring_dtype must be uint32 or float8_e4m3fn, got {ring_dtype}"
            )
        scratches["w_ring"] = pltpu.VMEM(ring_shape, ring_dtype)
        scratches["w_sems"] = pltpu.SemaphoreType.DMA((ring_slots,))
    # Running per-chunk compressed-transpose top-k buffer: <= 64 * 128 * 4 B = 32 KiB.
    scratches["top_v"] = pltpu.VMEM((n_chunks * k_pow2, _LANE), jnp.float32)
    scratches["top_i"] = pltpu.VMEM((n_chunks * k_pow2, _LANE), jnp.int32)
    # Packed local top-k for remote DMA all-gather: <= 64 * 128 * 4 B = 32 KiB.
    scratches["ag_send"] = pltpu.VMEM((m_pad, HEAD_TOPK_AG_WIDTH), jnp.uint32)
    if include_coll_pad and tp > 1:
        # Collective gather pad across TP ranks: 8 * 64 * 128 * 4 B = 256 KiB.
        scratches["coll_pad"] = pltpu.VMEM((tp, m_pad, HEAD_TOPK_AG_WIDTH), jnp.uint32)
    return scratches


# -----------------------------------------------------------------------------
# Adaptive compressed-transpose bitonic top-k (strict (val DESC, global_id ASC))
# -----------------------------------------------------------------------------


def _iota_tile(axis: int, shape: tuple[int, int] = (_SUBLANE, _LANE)) -> jax.Array:
    return jax.lax.broadcasted_iota(jnp.int32, shape, axis)


def _bit_indicator(bit: int, index: jax.Array) -> jax.Array:
    return (index & jnp.int32(1 << bit)) > jnp.int32(0)


def _pair_start(index: int, separation: int) -> int:
    return (index // separation) * 2 * separation + index % separation


def _to_compressed_transpose(array: jax.Array) -> jax.Array:
    """Fold ``[br, 512]`` into ``[512 // (128 // br), 128]`` via 128x128 XLU."""
    rows, columns = array.shape
    assert rows <= _LANE and _LANE % rows == 0
    lane_groups = _LANE // rows
    row_groups = jnp.split(array, lane_groups, axis=1)
    stacked = jnp.concatenate(row_groups, axis=0)  # (128, columns // lane_groups)
    c = stacked.shape[1]
    if c < _LANE:
        pad_val = -jnp.inf if jnp.issubdtype(array.dtype, jnp.floating) else 0
        stacked = jnp.pad(stacked, ((0, 0), (0, _LANE - c)), constant_values=pad_val)
        return stacked.T[:c, :]
    return stacked.T


def _from_compressed_transpose(ct_array: jax.Array, br: int) -> jax.Array:
    """Unfold ``[k_pow2, 128]`` compressed-transpose top-k back to ``[br, k_pow2]``."""
    orig_cols = ct_array.shape[0]
    arr = ct_array
    if orig_cols < _LANE:
        arr = jnp.pad(arr, ((0, _LANE - orig_cols), (0, 0)))
    arr = arr.T  # (128, max(orig_cols, 128))
    return arr[:br, :orig_cols]


def _compare_and_swap_strict(
    lv: jax.Array,
    li: jax.Array,
    rv: jax.Array,
    ri: jax.Array,
    *,
    descending: bool | jax.Array,
    right_half: jax.Array | None = None,
    max_reduce: bool = False,
):
    """Compare-and-swap with strict ``(val DESC, id ASC)`` ordering."""
    if right_half is not None:
        cl_v = jnp.where(right_half, rv, lv)
        cl_i = jnp.where(right_half, ri, li)
        cr_v = jnp.where(right_half, lv, rv)
        cr_i = jnp.where(right_half, li, ri)
    else:
        cl_v, cl_i, cr_v, cr_i = lv, li, rv, ri

    left_better = (cl_v > cr_v) | ((cl_v == cr_v) & (cl_i < cr_i))
    if isinstance(descending, bool):
        take_left = left_better if descending else ~left_better
    else:
        take_left = left_better ^ (~descending)

    if right_half is not None:
        return (
            jnp.where(take_left, lv, rv),
            jnp.where(take_left, li, ri),
        )
    out_lv = jnp.where(take_left, lv, rv)
    out_li = jnp.where(take_left, li, ri)
    if max_reduce:
        return out_lv, out_li
    return (
        out_lv,
        out_li,
        jnp.where(take_left, rv, lv),
        jnp.where(take_left, ri, li),
    )


def _is_descending(
    stage: int,
    tile_start: int,
    tile_offset: jax.Array,
    sort_offset: int,
    full_size: int,
) -> jax.Array | bool:
    if stage < _log2_ceil(_SUBLANE) or stage >= _log2_ceil(full_size):
        return _bit_indicator(stage, tile_offset + jnp.int32(sort_offset))
    return bool(((tile_start + sort_offset) & (1 << stage)) > 0)


def _bitonic_substage(
    val_tiles: list[jax.Array],
    idx_tiles: list[jax.Array],
    *,
    substage: int,
    batch_size: int,
    stage: int | None = None,
    fixed_descending: bool | None = None,
    max_reduce: bool = False,
    interpret: bool = False,
) -> tuple[list[jax.Array], list[jax.Array]]:
    """Run one compressed-transpose bitonic compare-swap substage."""
    sep = 1 << substage
    n_tiles = len(val_tiles)
    full_size = n_tiles * _SUBLANE

    if sep < _SUBLANE or sep >= full_size:
        axis = 0 if sep < _SUBLANE else 1
        intra_sep = sep if axis == 0 else (sep * batch_size // full_size)
        iota_ax = _iota_tile(axis)
        right_half = _bit_indicator(_log2_ceil(intra_sep), iota_ax)
        perm = None if interpret else jnp.bitwise_xor(iota_ax, jnp.int32(intra_sep))
        tile_offset = _iota_tile(0) + (
            _iota_tile(1) // jnp.int32(batch_size)
        ) * jnp.int32(full_size)
        out_v: list[jax.Array] = []
        out_i: list[jax.Array] = []
        for t_idx, (vt, it) in enumerate(zip(val_tiles, idx_tiles, strict=True)):
            if interpret:
                if axis == 0:
                    p_shape = (_SUBLANE // (2 * intra_sep), 2, intra_sep, _LANE)
                    pv = vt.reshape(p_shape)[:, ::-1, :, :].reshape(_SUBLANE, _LANE)
                    pi = it.reshape(p_shape)[:, ::-1, :, :].reshape(_SUBLANE, _LANE)
                else:
                    p_shape = (_SUBLANE, _LANE // (2 * intra_sep), 2, intra_sep)
                    pv = vt.reshape(p_shape)[:, :, ::-1, :].reshape(_SUBLANE, _LANE)
                    pi = it.reshape(p_shape)[:, :, ::-1, :].reshape(_SUBLANE, _LANE)
            else:
                assert perm is not None
                pv = jnp.take_along_axis(vt, perm, axis=axis)
                pi = jnp.take_along_axis(it, perm, axis=axis)
            if max_reduce:
                desc: bool | jax.Array = True
            elif fixed_descending is not None:
                desc = fixed_descending
            else:
                assert stage is not None
                desc = _is_descending(
                    stage, t_idx * _SUBLANE, tile_offset, 0, full_size
                )
            nv, ni = _compare_and_swap_strict(
                vt, it, pv, pi, descending=desc, right_half=right_half
            )
            out_v.append(nv)
            out_i.append(ni)
        return out_v, out_i

    tile_sep = sep // _SUBLANE
    tile_offset = _iota_tile(0) + (_iota_tile(1) // jnp.int32(batch_size)) * jnp.int32(
        full_size
    )
    out_v_opt: list[jax.Array | None] = [None] * n_tiles
    out_i_opt: list[jax.Array | None] = [None] * n_tiles
    for pair_idx in range(n_tiles // 2):
        left = _pair_start(pair_idx, tile_sep)
        right = left + tile_sep
        if max_reduce:
            desc = True
        elif fixed_descending is not None:
            desc = fixed_descending
        else:
            assert stage is not None
            desc = _is_descending(stage, left * _SUBLANE, tile_offset, 0, full_size)
        res = _compare_and_swap_strict(
            val_tiles[left],
            idx_tiles[left],
            val_tiles[right],
            idx_tiles[right],
            descending=desc,
            max_reduce=max_reduce,
        )
        out_v_opt[left], out_i_opt[left] = res[0], res[1]
        if not max_reduce:
            out_v_opt[right], out_i_opt[right] = res[2], res[3]
    if max_reduce:
        return (
            [v for v in out_v_opt if v is not None],
            [i for i in out_i_opt if i is not None],
        )
    return (
        [v for v in out_v_opt if v is not None],
        [i for i in out_i_opt if i is not None],
    )


def _bitonic_topk_ct_512(
    logits_chunk: jax.Array,
    col_base: jax.Array,
    run_v: jax.Array,
    run_i: jax.Array,
    *,
    br: int,
    k_pow2: int,
    vocab_size: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Extract exact ascending top-``k_pow2`` from ``[rn, 512]`` and merge into ``(run_v, run_i)``.

    ``(run_v, run_i)`` are kept sorted DESCENDING in compressed-transpose layout
    ``[k_pow2, 128]``. Each incoming tile's top-``k_pow2`` is sorted ASCENDING
    so pairwise max-reduce + descending bitonic sort produces the exact merged
    descending top-``k_pow2`` with zero mask VREGs in Steps 4-5.
    """
    rn = logits_chunk.shape[0]
    if rn < br:
        logits_chunk = jnp.concatenate(
            [
                logits_chunk,
                jnp.full((br - rn, HEAD_TOPK_TILE_N), -jnp.inf, jnp.float32),
            ],
            axis=0,
        )
    val_ct = _to_compressed_transpose(logits_chunk)  # [full_size, 128]
    full_size = val_ct.shape[0]
    n_tiles = full_size // _SUBLANE
    lane_groups = _LANE // br
    log_k = _log2_ceil(k_pow2)
    tile_merges = _log2_ceil(full_size) - log_k
    lane_merges = _log2_ceil(lane_groups)

    # Reconstruct global token IDs directly in compressed-transpose layout:
    # col(r, g, c) = col_base + g * full_size + c.
    g_base = (_iota_tile(1) // jnp.int32(br)) * jnp.int32(full_size) + col_base
    sub_iota = _iota_tile(0)
    val_tiles = [val_ct[t * _SUBLANE : (t + 1) * _SUBLANE, :] for t in range(n_tiles)]
    idx_tiles = [
        jnp.where(
            val_tiles[t] > jnp.float32(-jnp.inf),
            g_base + sub_iota + jnp.int32(t * _SUBLANE),
            jnp.int32(vocab_size),
        )
        for t in range(n_tiles)
    ]

    def _sub(vt, it, **kw):
        return _bitonic_substage(vt, it, batch_size=br, interpret=interpret, **kw)

    def _reduce_stage(vt, it, stage: int):
        for sub in reversed(range(log_k)):
            vt, it = _sub(vt, it, substage=sub, stage=stage)
        return _sub(vt, it, substage=stage, max_reduce=True)

    # Step 1: build sorted k_pow2-element runs in alternating asc/desc order.
    for stage in range(1, log_k):
        for sub in reversed(range(stage)):
            val_tiles, idx_tiles = _sub(val_tiles, idx_tiles, substage=sub, stage=stage)

    # Step 2: halve tile count down to k_pow2 // 8 tiles per lane group.
    for _ in range(tile_merges):
        val_tiles, idx_tiles = _reduce_stage(val_tiles, idx_tiles, log_k)

    # Step 3: reduce across lane groups so every lane group holds the top-k_pow2.
    for lane_stage in reversed(range(lane_merges)):
        val_tiles, idx_tiles = _reduce_stage(val_tiles, idx_tiles, log_k + lane_stage)

    # Step 4: sort incoming tile top-k_pow2 ASCENDING (constant bool -> 0 mask VREGs).
    for sub in reversed(range(log_k)):
        val_tiles, idx_tiles = _sub(
            val_tiles, idx_tiles, substage=sub, fixed_descending=False
        )

    # Step 5: merge DESCENDING running top-k_pow2 with ASCENDING tile top-k_pow2
    # via pairwise max-reduce, then restore DESCENDING bitonic order.
    n_k = k_pow2 // _SUBLANE
    merged_v: list[jax.Array] = []
    merged_i: list[jax.Array] = []
    for t in range(n_k):
        rv_t = run_v[t * _SUBLANE : (t + 1) * _SUBLANE, :]
        ri_t = run_i[t * _SUBLANE : (t + 1) * _SUBLANE, :]
        mv, mi = _compare_and_swap_strict(
            rv_t,
            ri_t,
            val_tiles[t],
            idx_tiles[t],
            descending=True,
            max_reduce=True,
        )
        merged_v.append(mv)
        merged_i.append(mi)
    for sub in reversed(range(log_k)):
        merged_v, merged_i = _sub(
            merged_v, merged_i, substage=sub, fixed_descending=True
        )
    return jnp.concatenate(merged_v, axis=0), jnp.concatenate(merged_i, axis=0)


def _strict_topk_select(
    cand_v: jax.Array,
    cand_i: jax.Array,
    *,
    k: int,
    vocab_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Extract exact descending top-``k`` under strict ``(val DESC, id ASC)``.

    Args:
      cand_v: Candidate values ``[m_pad, W]`` float32 (unique IDs per finite entry).
      cand_i: Candidate global token IDs ``[m_pad, W]`` int32.
      k: Number of top candidates to extract (1 <= k <= 64).
      vocab_size: Global unpadded vocab size (sentinel upper bound).

    Returns:
      ``(out_v, out_i)`` of shape ``[m_pad, 128]`` (f32, i32) with sorted
      descending top-``k`` in lanes ``0..k-1`` and zeros in lanes ``k..127``.
    """
    m_pad, w = cand_v.shape
    w_pad = max(_LANE, _ceil_multiple(w, _LANE))
    if w_pad > w:
        pad_w = w_pad - w
        cand_v = jnp.concatenate(
            [cand_v, jnp.full((m_pad, pad_w), -jnp.inf, jnp.float32)], axis=1
        )
        cand_i = jnp.concatenate(
            [cand_i, jnp.full((m_pad, pad_w), vocab_size, jnp.int32)], axis=1
        )
    n_q = w_pad // _LANE
    v_qs = [cand_v[:, q * _LANE : (q + 1) * _LANE] for q in range(n_q)]
    i_qs = [cand_i[:, q * _LANE : (q + 1) * _LANE] for q in range(n_q)]
    lane_128 = jax.lax.broadcasted_iota(jnp.int32, (m_pad, _LANE), 1)
    big_id = jnp.int32(vocab_size + 1)

    def _one_pass(j: int | jax.Array, carry):
        cur_v_qs, out_v, out_i = carry
        vmax = cur_v_qs[0]
        for q in range(1, n_q):
            vmax = jnp.maximum(vmax, cur_v_qs[q])
        best_v = jnp.max(vmax, axis=1, keepdims=True)
        imin = jnp.where(cur_v_qs[0] == best_v, i_qs[0], big_id)
        for q in range(1, n_q):
            imin = jnp.minimum(imin, jnp.where(cur_v_qs[q] == best_v, i_qs[q], big_id))
        best_id = jnp.min(imin, axis=1, keepdims=True)
        # Contract: NaN / all -inf rows emit vocab_size (OOB) so serving ends the
        # request loudly via _check_vocab_boundary_finish rather than masking to 0.
        write_id = jnp.minimum(best_id, jnp.int32(vocab_size))
        is_j = lane_128 == jnp.asarray(j, dtype=jnp.int32)
        out_v = jnp.where(is_j, best_v, out_v)
        out_i = jnp.where(is_j, write_id, out_i)
        new_v_qs = [
            jnp.where(
                (cur_v_qs[q] == best_v) & (i_qs[q] == best_id), -jnp.inf, cur_v_qs[q]
            )
            for q in range(n_q)
        ]
        return (new_v_qs, out_v, out_i)

    init_carry = (
        v_qs,
        jnp.zeros((m_pad, _LANE), jnp.float32),
        jnp.zeros((m_pad, _LANE), jnp.int32),
    )
    _, out_v, out_i = jax.lax.fori_loop(0, k, _one_pass, init_carry)
    return out_v, out_i


def _apply_unary_transform(
    vals: jax.Array,
    *,
    output_multiplier: float,
    final_logit_softcapping: float | None,
) -> jax.Array:
    """Match ``DFlash2DraftModel._transform_unary_logits`` in float32."""
    out = vals.astype(jnp.float32)
    if output_multiplier != 1.0:
        out = out * jnp.float32(output_multiplier)
    if final_logit_softcapping is not None:
        cap = jnp.float32(final_logit_softcapping)
        out = jnp.tanh(out / cap) * cap
    return out


# -----------------------------------------------------------------------------
# Reusable Pallas in-kernel body (shared by K3 standalone and K2 tail)
# -----------------------------------------------------------------------------


def fp8_head_topk_body(
    x: Any,
    w8k_hbm: Any,
    scale_vmem: Any,
    w_ring: Any,
    w_sems: Any,
    top_v_ref: Any,
    top_i_ref: Any,
    ag_send_ref: Any,
    *,
    coll: Coll | None,
    coll_kind: str = "head_topk",
    me: Any,
    tp: int,
    k: int,
    vocab_size: int,
    shard_vocab_size: int,
    num_prefetch: int = DEFAULT_NUM_PREFETCH,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """In-kernel FP8 LM-head streaming matmul + distributed exact top-k.

    Streams ``[H, 512]`` FP8 tiles from ``w8k_hbm`` through ``w_ring`` using up
    to ``num_prefetch`` concurrent HBM DMAs, executes K-chunked BF16xFP8 dots
    directly from VMEM (zero activation spills), overlaps adaptive
    compressed-transpose bitonic top-k updates with the next tile's DMA,
    all-gathers packed local ``(value, global_id)`` candidates via ``coll``,
    and merges across ranks in fixed order so every rank produces bit-identical
    IDs.

    Args:
      x: Input hidden states ``[M, H]`` (bf16 or f32), either a VMEM ref (with
        ``M`` already a multiple of 8) or a JAX array already in VREGs/VMEM.
      w8k_hbm: HBM ref to ``TpuFp8LmHeadMethod.fp8_w8k`` ``[H, Vp]``
        ``float8_e4m3fn`` (K-major).
      scale_vmem: VMEM ref to ``TpuFp8LmHeadMethod.fp8_scale`` ``[1, Vp]``
        ``float32``.
      w_ring: VMEM weight ring ref of shape ``(ring_slots, H // 4, 512)``
        ``uint32`` or ``(ring_slots, H, 512)`` ``float8_e4m3fn``.
      w_sems: DMA semaphore array of shape ``(ring_slots,)``.
      top_v_ref: VMEM scratch ``(n_chunks * k_pow2, 128)`` ``float32`` for
        running compressed-transpose top-k values.
      top_i_ref: VMEM scratch ``(n_chunks * k_pow2, 128)`` ``int32`` for
        running compressed-transpose top-k global IDs.
      ag_send_ref: VMEM scratch ``(m_pad, 128)`` ``uint32`` for packing local
        candidates prior to remote DMA all-gather.
      coll: ``Coll`` instance from ``muse_megakernel.common.coll`` (or ``None``
        when ``tp == 1``).
      coll_kind: Key in ``coll.pads`` with shape ``(tp, m_pad, 128)`` ``uint32``.
      me: Scalar int32 rank index along the TP mesh axis (``0`` when ``tp == 1``).
      tp: Tensor-parallel world size.
      k: Number of global top-k candidates to return (1 <= k <= 64).
      vocab_size: Global unpadded vocabulary size.
      shard_vocab_size: Logical vocab columns per rank before tile padding.
      num_prefetch: Concurrent HBM weight DMAs in flight (clamped to
        ``min(num_prefetch, ring_slots - 1, n_tiles)``).
      output_multiplier: Post-topk unary logit multiplier (1.0 disables).
      final_logit_softcapping: Post-topk tanh soft-cap (None disables).
      interpret: Use Python tile loop for fast CPU Pallas interpret execution.

    Returns:
      ``(global_ids, global_vals)`` with shapes ``[M, k]`` int32 and ``[M, k]``
      float32, bit-identical across all TP ranks.
    """
    m_orig, hidden = x.shape
    vp = w8k_hbm.shape[1]
    ring_slots = w_ring.shape[0]
    spec = make_head_topk_spec(
        m=m_orig,
        hidden=hidden,
        vp=vp,
        vocab_size=vocab_size,
        shard_vocab_size=shard_vocab_size,
        k=k,
        tp=tp,
        ring_slots=ring_slots,
        num_prefetch=num_prefetch,
    )
    m_pad = spec.m_pad
    n_tiles = spec.n_tiles
    eff_prefetch = spec.num_prefetch
    tile_n = spec.tile_n
    k_pow2 = _resolve_k_pow2(k)
    chunks = _chunk_plan(m_pad, k_pow2)
    w_ring_is_u32 = jnp.dtype(w_ring.dtype) == jnp.uint32
    k_chunk = _DOT_K_CHUNK if hidden % _DOT_K_CHUNK == 0 else hidden

    x_is_array = isinstance(x, jax.Array)
    if x_is_array:
        x_arr = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
        if m_pad > m_orig:
            x_arr = jnp.concatenate(
                [x_arr, jnp.zeros((m_pad - m_orig, hidden), jnp.bfloat16)], axis=0
            )
    else:
        assert m_pad == m_orig, (
            f"When passing a VMEM ref to fp8_head_topk_body, its row dim ({m_orig}) "
            f"must already be a multiple of {_SUBLANE}"
        )
        x_arr = None

    me_i32 = jnp.asarray(me, dtype=jnp.int32)
    shard_start = me_i32 * jnp.int32(spec.shard_vocab_size)
    valid_cols = jnp.clip(
        jnp.int32(vocab_size) - shard_start,
        jnp.int32(0),
        jnp.int32(spec.shard_vocab_size),
    )

    top_v_ref[...] = jnp.full(top_v_ref.shape, -jnp.inf, jnp.float32)
    top_i_ref[...] = jnp.full(top_i_ref.shape, vocab_size, jnp.int32)

    w_src_u32 = w8k_hbm.bitcast(jnp.uint32) if w_ring_is_u32 else w8k_hbm

    def _tile_copy(t: int | jax.Array, slot: int | jax.Array):
        col0 = t * tile_n if isinstance(t, int) else pl.multiple_of(t * tile_n, tile_n)
        return pltpu.make_async_copy(
            w_src_u32.at[:, pl.ds(col0, tile_n)],
            w_ring.at[slot],
            w_sems.at[slot],
        )

    for p in range(eff_prefetch):
        _tile_copy(p, p).start()

    def _dot_k_chunked(slot: jax.Array) -> jax.Array:
        acc: jax.Array | None = None
        for k0 in range(0, hidden, k_chunk):
            if w_ring_is_u32:
                w_sub = pltpu.bitcast(
                    w_ring[slot, pl.ds(k0 // 4, k_chunk // 4), :],
                    jnp.float8_e4m3fn,
                )
            else:
                w_sub = w_ring[slot, pl.ds(k0, k_chunk), :]
            if x_is_array:
                assert x_arr is not None
                lhs = x_arr[:, k0 : k0 + k_chunk]
            else:
                lhs = x[:, pl.ds(k0, k_chunk)]
                if lhs.dtype != jnp.bfloat16:
                    lhs = lhs.astype(jnp.bfloat16)
            part = jnp.dot(lhs, w_sub, preferred_element_type=jnp.float32)
            acc = part if acc is None else acc + part
        assert acc is not None
        return acc

    def _process_tile(t: jax.Array, _: None) -> None:
        slot = jax.lax.rem(t, jnp.int32(ring_slots))
        _tile_copy(t, slot).wait()
        next_t = t + jnp.int32(eff_prefetch)
        next_slot = jax.lax.rem(next_t, jnp.int32(ring_slots))

        @pl.when(next_t < n_tiles)
        def _():
            _tile_copy(next_t, next_slot).start()

        col0 = pl.multiple_of(t * tile_n, tile_n)
        s_tile = scale_vmem[:, pl.ds(col0, tile_n)]
        logits_t = _dot_k_chunked(slot) * s_tile
        tile_local_base = t * jnp.int32(tile_n)
        col_offsets = jax.lax.broadcasted_iota(jnp.int32, (1, tile_n), 1)
        logits_t = jnp.where(
            (tile_local_base + col_offsets) < valid_cols, logits_t, -jnp.inf
        )
        col_base_global = shard_start + tile_local_base

        for c_idx, (r0, rn, br) in enumerate(chunks):
            c_row = c_idx * k_pow2
            new_v, new_i = _bitonic_topk_ct_512(
                logits_t[r0 : r0 + rn, :],
                col_base_global,
                top_v_ref[pl.ds(c_row, k_pow2), :],
                top_i_ref[pl.ds(c_row, k_pow2), :],
                br=br,
                k_pow2=k_pow2,
                vocab_size=vocab_size,
                interpret=interpret,
            )
            top_v_ref[pl.ds(c_row, k_pow2), :] = new_v
            top_i_ref[pl.ds(c_row, k_pow2), :] = new_i
        return None

    if interpret:
        for t_py in range(n_tiles):
            _process_tile(jnp.int32(t_py), None)
    else:
        jax.lax.fori_loop(0, n_tiles, _process_tile, None)

    # Unfold each chunk's compressed-transpose running top-k once after all tiles.
    local_v_parts: list[jax.Array] = []
    local_i_parts: list[jax.Array] = []
    for c_idx, (_, rn, br) in enumerate(chunks):
        c_row = c_idx * k_pow2
        cv = _from_compressed_transpose(top_v_ref[pl.ds(c_row, k_pow2), :], br)
        ci = _from_compressed_transpose(top_i_ref[pl.ds(c_row, k_pow2), :], br)
        local_v_parts.append(cv[:rn, :k])
        local_i_parts.append(ci[:rn, :k])
    local_v = (
        local_v_parts[0]
        if len(local_v_parts) == 1
        else jnp.concatenate(local_v_parts, axis=0)
    )
    local_i = (
        local_i_parts[0]
        if len(local_i_parts) == 1
        else jnp.concatenate(local_i_parts, axis=0)
    )

    if tp == 1:
        out_v_128 = _apply_unary_transform(
            local_v,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        )
        return local_i[:m_orig, :k], out_v_128[:m_orig, :k]

    assert coll is not None, "Coll instance is required when tp > 1"
    lv_u32 = jax.lax.bitcast_convert_type(local_v, jnp.uint32)
    li_u32 = jax.lax.bitcast_convert_type(local_i, jnp.uint32)
    packed = jnp.concatenate([lv_u32, li_u32], axis=1)
    if packed.shape[1] < HEAD_TOPK_AG_WIDTH:
        packed = jnp.concatenate(
            [
                packed,
                jnp.zeros((m_pad, HEAD_TOPK_AG_WIDTH - packed.shape[1]), jnp.uint32),
            ],
            axis=1,
        )
    ag_send_ref[...] = packed
    pad = coll.all_gather(coll_kind, ag_send_ref, me_i32)
    # Fixed rank order 0..tp-1 so every rank merges identical inputs.
    cand_v = jnp.concatenate(
        [jax.lax.bitcast_convert_type(pad[r][:, :k], jnp.float32) for r in range(tp)],
        axis=1,
    )
    cand_i = jnp.concatenate(
        [
            jax.lax.bitcast_convert_type(pad[r][:, k : 2 * k], jnp.int32)
            for r in range(tp)
        ],
        axis=1,
    )

    out_v_128, out_i_128 = _strict_topk_select(
        cand_v, cand_i, k=k, vocab_size=vocab_size
    )
    out_v_128 = _apply_unary_transform(
        out_v_128,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
    )
    return out_i_128[:m_orig, :k], out_v_128[:m_orig, :k]


# -----------------------------------------------------------------------------
# Standalone Pallas kernel entrypoint (callable inside jax.shard_map)
# -----------------------------------------------------------------------------


def fp8_head_topk(
    x: jax.Array,
    w8k: jax.Array,
    scale: jax.Array,
    *,
    k: int,
    vocab_size: int,
    shard_vocab_size: int | None = None,
    tp: int = 8,
    axis_name: str = "model",
    num_prefetch: int = DEFAULT_NUM_PREFETCH,
    ring_slots: int | None = None,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
    collective_id: int = HEAD_TOPK_COLLECTIVE_ID,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Standalone fused FP8 LM-head + distributed exact top-k Pallas kernel.

    Callable inside ``jax.shard_map`` over ``axis_name`` (or standalone with
    ``tp=1``). Reuses ``TpuFp8LmHeadMethod``'s K-major ``w8k`` and ``scale``
    tensors directly with zero repacking.

    Args:
      x: Hidden states ``[M, H]`` (bf16 or f32).
      w8k: Per-rank FP8 K-major head weight ``[H, Vp]`` ``float8_e4m3fn``.
      scale: Per-column FP8 scale ``[1, Vp]`` ``float32`` (padded cols 0).
      k: Number of global top-k candidates to return (1 <= k <= 64).
      vocab_size: Global unpadded vocabulary size (202048 for Muse Spark).
      shard_vocab_size: Logical vocab columns per rank before tile padding;
        defaults to ``ceil_div(vocab_size, tp)``.
      tp: Tensor-parallel world size (8 for Muse Spark 2x2x1).
      axis_name: Mesh axis name for ``jax.lax.axis_index`` and ``Coll``.
      num_prefetch: Concurrent HBM weight DMAs kept in flight.
      ring_slots: VMEM weight ring slot count; defaults to ``num_prefetch + 2``.
      output_multiplier: Post-topk unary logit multiplier (1.0 disables).
      final_logit_softcapping: Post-topk tanh soft-cap (None disables).
      collective_id: Pallas barrier semaphore ID (must not collide with
        co-resident collective kernels).
      interpret: Run Pallas in CPU interpret mode for unit tests (``tp=1``).

    Returns:
      ``(global_ids, global_vals)`` with shapes ``[M, k]`` int32 and ``[M, k]``
      float32, bit-identical across all TP ranks.
    """
    m_orig, hidden = x.shape
    vp = w8k.shape[1]
    eff_ring_slots = max(2, num_prefetch + 2) if ring_slots is None else ring_slots
    spec = make_head_topk_spec(
        m=m_orig,
        hidden=hidden,
        vp=vp,
        vocab_size=vocab_size,
        shard_vocab_size=shard_vocab_size,
        k=k,
        tp=tp,
        ring_slots=eff_ring_slots,
        num_prefetch=num_prefetch,
    )
    m_pad = spec.m_pad
    x_in = x.astype(jnp.bfloat16)
    if m_pad > m_orig:
        x_in = jnp.concatenate(
            [x_in, jnp.zeros((m_pad - m_orig, hidden), jnp.bfloat16)], axis=0
        )

    scratches = fp8_head_topk_scratch(
        m_pad=m_pad,
        hidden=hidden,
        tp=tp,
        k=k,
        ring_slots=spec.ring_slots,
        ring_dtype=jnp.float8_e4m3fn,
        include_ring=True,
        include_coll_pad=True,
    )
    scratch_list = [
        scratches["w_ring"],
        scratches["w_sems"],
        scratches["top_v"],
        scratches["top_i"],
        scratches["ag_send"],
    ]
    use_pair_ag = tp == 8
    if tp > 1:
        scratch_list.extend(
            [
                scratches["coll_pad"],
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
            ]
        )
        if use_pair_ag:
            scratch_list.extend(
                [
                    pltpu.SemaphoreType.DMA((1,)),
                    pltpu.SemaphoreType.DMA((1,)),
                ]
            )

    def _kernel(
        x_ref,
        w8k_hbm,
        scale_vmem,
        out_ids_ref,
        out_vals_ref,
        w_ring,
        w_sems,
        top_v_ref,
        top_i_ref,
        ag_send_ref,
        *coll_refs,
    ) -> None:
        if tp > 1:
            me = jax.lax.axis_index(axis_name).astype(jnp.int32)
            barrier = pltpu.get_barrier_semaphore()
            for d in range(1, tp):
                pl.semaphore_signal(barrier, device_id=(jnp.mod(me + d, tp),))
            pl.semaphore_wait(barrier, tp - 1)
            if use_pair_ag:
                coll_pad, ssems, rsems, pair_ssems, pair_rsems = coll_refs
            else:
                coll_pad, ssems, rsems = coll_refs
                pair_ssems = pair_rsems = None
            coll = Coll(
                tp=tp,
                me=me,
                axis=axis_name,
                pads={"head_topk": coll_pad},
                ssems=ssems,
                rsems=rsems,
                order="xor",
                pair_ag=1 if use_pair_ag else 0,
                pair_ssems=pair_ssems,
                pair_rsems=pair_rsems,
            )
        else:
            me = jnp.int32(0)
            coll = None

        ids, vals = fp8_head_topk_body(
            x_ref,
            w8k_hbm,
            scale_vmem,
            w_ring,
            w_sems,
            top_v_ref,
            top_i_ref,
            ag_send_ref,
            coll=coll,
            coll_kind="head_topk",
            me=me,
            tp=tp,
            k=k,
            vocab_size=vocab_size,
            shard_vocab_size=spec.shard_vocab_size,
            num_prefetch=spec.num_prefetch,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
            interpret=interpret,
        )
        # Pad outputs to [m_pad, 128] so VMEM -> HBM out_specs stay tile-aligned.
        if k < _LANE:
            ids_out = jnp.concatenate(
                [ids, jnp.zeros((m_pad, _LANE - k), jnp.int32)], axis=1
            )
            vals_out = jnp.concatenate(
                [vals, jnp.zeros((m_pad, _LANE - k), jnp.float32)], axis=1
            )
        else:
            ids_out = ids
            vals_out = vals
        out_ids_ref[...] = ids_out
        out_vals_ref[...] = vals_out

    compiler_params = pltpu.CompilerParams(
        vmem_limit_bytes=_STANDALONE_VMEM_LIMIT_BYTES,
        **({"collective_id": collective_id} if tp > 1 else {}),
    )
    ids_pad, vals_pad = pl.pallas_call(
        _kernel,
        out_shape=[
            jax.ShapeDtypeStruct((m_pad, _LANE), jnp.int32),
            jax.ShapeDtypeStruct((m_pad, _LANE), jnp.float32),
        ],
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        scratch_shapes=scratch_list,
        compiler_params=compiler_params,
        interpret=interpret,
        name=f"fp8_head_topk_m{m_pad}_k{k}_p{spec.num_prefetch}",
    )(x_in, w8k, scale.astype(jnp.float32))
    return ids_pad[:m_orig, :k], vals_pad[:m_orig, :k]
