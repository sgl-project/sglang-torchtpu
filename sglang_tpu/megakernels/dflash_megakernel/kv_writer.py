# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas draft KV writer (K1) replacing ``dflash_write_draft_kv``.

Combines the entire DFlash2 draft context-KV update into one XLA program
backed by two Pallas kernels:

1. **Collective projection + RoPE + packing kernel (``_kv_proj_call``):**
   - Streams row-parallel ``fc`` FP8 weights (``[5120, 8192]``, 40 MiB) in
     ``512``-column tiles across ``fc_prefetch=4`` parallel HBM DMAs (calibrated
     by Stage 0 arm 104: 3.18 TB/s, eta=0.86), streaming each peer's ``1024``-col
     block into ``Coll.reduce_scatter_cols_streamed`` as soon as its two tiles
     finish (hiding 7/8 of the reduce-scatter under the ``fc`` weight stream).
   - Prefetches all ``L`` K/V-only slices of per-layer ``qkv_proj`` weights
     (``L x [8192, 256]`` = 10 MiB total, skipping the 42 MB Q slice and taking
     separate per-layer leaf arrays so XLA emits zero HBM slice/stack copies) in
     parallel with the final reduce-scatter wait, deterministic fixed-order f32
     reduction, and ``pair_ag=1`` ``Coll.all_gather`` (Stage 0 arm 110 winner).
   - Runs ``hidden_norm``, the ``L`` K/V-only FP8 dots, per-head ``k_norm``,
     neox RoPE, and fused-pool K/V interleaving + dtype cast inside VMEM,
     emitting a compact ``[L, R_pad, kv_heads_packed, kv_packing, head_dim]``
     tensor (10-160 KiB).

2. **Local in-place span scatter kernel (``_span_scatter_call``):**
   - Reuses ``kv_fused_rope_write``'s scalar-prefetched span table and
     donated/aliased KV pool contract.
   - Contains **no** remote DMAs or ``collective_id``, so XLA aliases every
     layer's KV pool in place with zero buffer copy (a collective kernel with
     aliased buffers causes XLA to copy each aliased operand).

Returns the updated layer KV pools and (optionally) ``kv_fence_tail`` read from
the last written pool so the host KV-free fence contract is preserved without
adding a device-to-host sync.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import msgspec
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.coll import Coll
from sglang_tpu.megakernels.muse_megakernel.common.numerics import _rms
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _bf16_bits,
    _pack_bf16x2,
    _unpack_bf16x2,
)

# Pallas barrier semaphore id for K1 (K3=18, K2=20, Muse MK=6).
KV_WRITER_COLLECTIVE_ID = 19
# TPU hardware vector lane width and sublane height.
_LANE = 128
_SUBLANE = 8
# Column tile width for fc streaming: 5120 x 512 fp8 = 2.5 MiB per tile.
_FC_TILE_N = 512
# Concurrent HBM DMAs in flight calibrated by Stage 0 arm 104 (ring_slots = 6 -> 15 MiB).
DEFAULT_FC_PREFETCH = 4
DEFAULT_FC_RING_SLOTS = 6
# Scoped VMEM limit for K1 projection kernel:
#   fc weight ring (6 x 2.5 MiB = 15.0 MiB)
# + all 5 K/V weight slices (5 x 2.0 MiB = 10.0 MiB)
# + collective send/recv pads at R=64 (~3.2 MiB)
# + aux, scales, norms, cos/sin (< 2.0 MiB)
# = ~30.2 MiB total, leaving > 33 MiB headroom in 64 MiB TPUv7x VMEM.
_PROJ_VMEM_LIMIT_BYTES = 48 * 1024 * 1024
# Scoped VMEM limit for local span scatter (only stages the <= 160 KiB new_kv).
_SCATTER_VMEM_LIMIT_BYTES = 8 * 1024 * 1024


class KVWriterSpec(msgspec.Struct, frozen=True):
    """Validated geometry and VMEM budget for K1 ``dflash_kv_writer``.

    Attributes:
      rows: Logical input token rows (``4 * b`` in verify).
      rows_pad: Rows padded up to a multiple of 8 sublanes.
      k_fc: Local input width of row-parallel ``fc`` (5120 for Muse Spark TP8).
      hidden: Draft model hidden size (8192).
      num_layers: Draft layer count (5).
      q_size: Per-rank Q projection columns in each ``qkv_w[l]`` (1024; 0 if pre-sliced).
      kv_size: Per-rank K (or V) projection columns (128 = 1 kv_head x 128).
      head_dim: Attention head dimension (128).
      num_kv_heads: Per-rank KV head count (``kv_size // head_dim``).
      tp: Tensor-parallel world size (8).
      fc_tile_n: Column tile width for ``fc`` DMA streaming (512).
      fc_ring_slots: VMEM ring slots for ``fc`` tiles (6 -> 15.0 MiB).
      fc_prefetch: Concurrent ``fc`` DMAs kept in flight (4).
    """

    rows: int
    rows_pad: int
    k_fc: int
    hidden: int
    num_layers: int
    q_size: int
    kv_size: int
    head_dim: int
    num_kv_heads: int
    tp: int
    fc_tile_n: int = _FC_TILE_N
    fc_ring_slots: int = DEFAULT_FC_RING_SLOTS
    fc_prefetch: int = DEFAULT_FC_PREFETCH

    @property
    def fc_ring_bytes(self) -> int:
        return self.fc_ring_slots * self.k_fc * self.fc_tile_n

    @property
    def kv_weights_bytes(self) -> int:
        return self.num_layers * self.hidden * (2 * self.kv_size)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _ceil_multiple(value: int, multiple: int) -> int:
    return _ceil_div(value, multiple) * multiple


def make_kv_writer_spec(
    *,
    rows: int,
    k_fc: int,
    hidden: int,
    num_layers: int,
    qkv_width: int,
    q_size: int,
    kv_size: int,
    head_dim: int,
    tp: int,
    fc_tile_n: int = _FC_TILE_N,
    fc_ring_slots: int = DEFAULT_FC_RING_SLOTS,
    fc_prefetch: int = DEFAULT_FC_PREFETCH,
) -> KVWriterSpec:
    """Validate shapes and build a ``KVWriterSpec``.

    Args:
      rows: Logical input rows.
      k_fc: Per-rank ``fc`` input dimension (multiple of 32).
      hidden: Draft hidden dimension (multiple of ``tp * 256`` when ``tp > 1``,
        and multiple of ``fc_tile_n``).
      num_layers: Draft layer count (>= 1).
      qkv_width: Columns of each ``qkv_w[l]`` (either ``q_size + 2 * kv_size``
        or ``2 * kv_size`` when pre-sliced).
      q_size: Q column offset in ``qkv_w[l]`` (multiple of 128).
      kv_size: K (and V) width per rank (multiple of ``head_dim``).
      head_dim: Attention head dimension (multiple of 128).
      tp: Tensor-parallel world size (>= 1).
      fc_tile_n: Column tile width for ``fc`` streaming.
      fc_ring_slots: VMEM ring slot count for ``fc`` (>= 2).
      fc_prefetch: Concurrent ``fc`` DMAs (>= 1).

    Returns:
      Validated ``KVWriterSpec``.
    """
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    if k_fc <= 0 or k_fc % 32 != 0:
        raise ValueError(f"k_fc must be a positive multiple of 32, got {k_fc}")
    if hidden <= 0 or hidden % fc_tile_n != 0 or hidden % 32 != 0:
        raise ValueError(
            f"hidden must be a positive multiple of max(32, {fc_tile_n}), got {hidden}"
        )
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if head_dim <= 0 or head_dim % _LANE != 0:
        raise ValueError(
            f"head_dim must be a positive multiple of {_LANE}, got {head_dim}"
        )
    if kv_size <= 0 or kv_size % head_dim != 0:
        raise ValueError(
            f"kv_size ({kv_size}) must be a positive multiple of head_dim ({head_dim})"
        )
    if qkv_width == 2 * kv_size:
        eff_q_size = 0
    elif qkv_width == q_size + 2 * kv_size:
        eff_q_size = q_size
    else:
        raise ValueError(
            f"qkv_w width ({qkv_width}) must be q_size+2*kv_size "
            f"({q_size + 2 * kv_size}) or 2*kv_size ({2 * kv_size})"
        )
    if eff_q_size % _LANE != 0:
        raise ValueError(f"q_size ({eff_q_size}) must be a multiple of {_LANE}")
    if tp <= 0:
        raise ValueError(f"tp must be positive, got {tp}")
    if tp > 1:
        if hidden % tp != 0:
            raise ValueError(f"hidden ({hidden}) must be divisible by tp ({tp})")
        col_per_rank = hidden // tp
        if col_per_rank % fc_tile_n != 0 or (col_per_rank // 2) % _LANE != 0:
            raise ValueError(
                f"hidden // tp ({col_per_rank}) must be a multiple of {fc_tile_n} "
                f"and have 128-lane-aligned bf16x2 width"
            )
    if fc_ring_slots < 2:
        raise ValueError(f"fc_ring_slots must be >= 2, got {fc_ring_slots}")
    n_fc_tiles = hidden // fc_tile_n
    eff_prefetch = min(max(1, fc_prefetch), fc_ring_slots - 1, n_fc_tiles)
    return KVWriterSpec(
        rows=rows,
        rows_pad=max(_SUBLANE, _ceil_multiple(rows, _SUBLANE)),
        k_fc=k_fc,
        hidden=hidden,
        num_layers=num_layers,
        q_size=eff_q_size,
        kv_size=kv_size,
        head_dim=head_dim,
        num_kv_heads=kv_size // head_dim,
        tp=tp,
        fc_tile_n=fc_tile_n,
        fc_ring_slots=fc_ring_slots,
        fc_prefetch=eff_prefetch,
    )


def compute_kv_fence_tail(
    kv_bufs: Sequence[jax.Array],
) -> jax.Array:
    """Read the scalar-like KV free fence tail from the last written pool.

    Matches ``TpuBlockDraftWorker._write_draft_kv_eager``: reducing a ``[:1, :1]``
    slice of the two untiled leading dims produces a fresh 1-element f32 tensor
    with zero whole-pool relayout.
    """
    return kv_bufs[-1][:1, :1].astype(jnp.float32).sum(axis=(1, 2, 3, 4))


def _apply_neox_rope_128(
    k: jax.Array, cos2: jax.Array, sin2: jax.Array, *, interpret: bool
) -> jax.Array:
    """Neox RoPE on ``[R, head_dim]`` using lane-expanded ``cos2=[c,c]``, ``sin2=[-s,s]``.

    Using ``pltpu.roll(shift=half, axis=1)`` avoids sub-128 slicing/concat on
    TPU VREGs while computing exact ``[x1*c - x2*s, x2*c + x1*s]``.
    """
    half = k.shape[1] // 2
    if interpret:
        partner = jnp.concatenate([k[:, half:], k[:, :half]], axis=1)
    else:
        partner = pltpu.roll(k, shift=half, axis=1)
    return (k * cos2 + partner * sin2).astype(k.dtype)


def _kv_proj_call(
    aux: jax.Array,
    fc_w: jax.Array,
    fc_s: jax.Array,
    hidden_norm_w: jax.Array,
    kv_s: jax.Array,
    k_norm_w: jax.Array,
    cos2: jax.Array,
    sin2: jax.Array,
    qkv_ws: Sequence[jax.Array],
    *,
    spec: KVWriterSpec,
    kv_tail_shape: tuple[int, int, int],
    kv_dtype: jnp.dtype,
    rms_eps: float,
    axis_name: str,
    collective_id: int,
    interpret: bool,
) -> jax.Array:
    """Sub-kernel 1: ``fc`` + RS/AG + ``hidden_norm`` + K/V-only dots + k-norm + RoPE + pack."""
    r_pad = spec.rows_pad
    k_fc = spec.k_fc
    hidden = spec.hidden
    num_layers = spec.num_layers
    kv_width = 2 * spec.kv_size
    head_dim = spec.head_dim
    num_kv_heads = spec.num_kv_heads
    tp = spec.tp
    tile_n = spec.fc_tile_n
    ring_slots = spec.fc_ring_slots
    prefetch = spec.fc_prefetch
    n_fc_tiles = hidden // tile_n
    kv_heads_packed, kv_packing, padded_head_dim = kv_tail_shape
    use_pair_ag = tp == 8

    scratches: list[Any] = [
        pltpu.VMEM((ring_slots, k_fc, tile_n), jnp.float8_e4m3fn),
        pltpu.SemaphoreType.DMA((ring_slots,)),
        pltpu.VMEM((num_layers, hidden, kv_width), jnp.float8_e4m3fn),
        pltpu.SemaphoreType.DMA((num_layers,)),
        # Dedicated VMEM staging for normalized ctx [R_pad, H] bf16 (<= 1.0 MiB)
        # so ctx is never spilled across the 5 K/V dot layers.
        pltpu.VMEM((r_pad, hidden), jnp.bfloat16),
    ]
    if tp > 1:
        col_per_rank = hidden // tp
        w_per_rank = col_per_rank // 2  # bf16x2 u32 words per rank block
        scratches.extend(
            [
                pltpu.VMEM((r_pad, hidden // 2), jnp.uint32),  # rs_send
                pltpu.VMEM((tp, r_pad, w_per_rank), jnp.uint32),  # rs_pad
                pltpu.VMEM((r_pad, w_per_rank), jnp.uint32),  # ag_send
                pltpu.VMEM((tp, r_pad, w_per_rank), jnp.uint32),  # ag_pad
                pltpu.SemaphoreType.DMA((2,)),  # ssems
                pltpu.SemaphoreType.DMA((2,)),  # rsems
            ]
        )
        if use_pair_ag:
            scratches.extend(
                [
                    pltpu.SemaphoreType.DMA((2,)),  # pair_ssems
                    pltpu.SemaphoreType.DMA((2,)),  # pair_rsems
                ]
            )

    def _kernel(
        aux_vmem,
        fc_w_hbm,
        fc_s_vmem,
        hnorm_vmem,
        kv_s_vmem,
        knorm_vmem,
        cos2_vmem,
        sin2_vmem,
        *rest,
    ) -> None:
        qkv_hbm_list = rest[:num_layers]
        out_new_kv_hbm = rest[num_layers]
        fc_ring, fc_sems, kv_w_vmem, kv_sems, ctx_vmem = rest[
            num_layers + 1 : num_layers + 6
        ]
        coll_scratches = rest[num_layers + 6 :]

        if tp > 1:
            me = jax.lax.axis_index(axis_name).astype(jnp.int32)
            barrier = pltpu.get_barrier_semaphore()
            for d in range(1, tp):
                pl.semaphore_signal(barrier, device_id=(jnp.mod(me + d, tp),))
            pl.semaphore_wait(barrier, tp - 1)
            if use_pair_ag:
                (
                    rs_send,
                    rs_pad,
                    ag_send,
                    ag_pad,
                    ssems,
                    rsems,
                    pair_ssems,
                    pair_rsems,
                ) = coll_scratches
            else:
                rs_send, rs_pad, ag_send, ag_pad, ssems, rsems = coll_scratches
                pair_ssems = pair_rsems = None
            coll = Coll(
                tp=tp,
                me=me,
                axis=axis_name,
                pads={"fc_rs": rs_pad, "fc_ag": ag_pad},
                ssems=ssems,
                rsems=rsems,
                order="xor",
                pair_ag=1 if use_pair_ag else 0,
                pair_ssems=pair_ssems,
                pair_rsems=pair_rsems,
            )
            col_per_rank = hidden // tp
            tiles_per_rank = col_per_rank // tile_n
            w_per_rank = col_per_rank // 2
        else:
            me = jnp.int32(0)
            coll = None
            col_per_rank = hidden
            tiles_per_rank = n_fc_tiles
            w_per_rank = hidden // 2

        # Remote peers first, own rank last, so reduce-scatter DMAs overlap the
        # remaining fc weight stream.
        if tp > 1:
            rank_order = [jnp.mod(me + d, tp) for d in range(1, tp)] + [me]
            tile_cols = [
                pl.multiple_of(r * col_per_rank + sub * tile_n, tile_n)
                for r in rank_order
                for sub in range(tiles_per_rank)
            ]
        else:
            tile_cols = [t * tile_n for t in range(n_fc_tiles)]

        def _fc_copy(t_idx: int, slot: int):
            c0 = tile_cols[t_idx]
            return pltpu.make_async_copy(
                fc_w_hbm.at[:, pl.ds(c0, tile_n)],
                fc_ring.at[slot],
                fc_sems.at[slot],
            )

        def _kv_copy(layer: int):
            return pltpu.make_async_copy(
                qkv_hbm_list[layer].at[:, pl.ds(spec.q_size, kv_width)],
                kv_w_vmem.at[layer],
                kv_sems.at[layer],
            )

        # Pre-fill the fc DMA ring.
        for p in range(prefetch):
            _fc_copy(p, p).start()

        kv_prefetched = False

        def _maybe_start_kv_prefetch(t_idx: int) -> None:
            nonlocal kv_prefetched
            # Once the last fc tile has been issued, stream all L K/V-only
            # weights (10 MiB total) so they overlap the fc tail and AG.
            if not kv_prefetched and t_idx + prefetch >= n_fc_tiles:
                for layer in range(num_layers):
                    _kv_copy(layer).start()
                kv_prefetched = True

        def _fc_dot_tile(slot: int, c0: int | jax.Array) -> jax.Array:
            # K-chunked dot reads 2.5 MiB fc_ring[slot] once while keeping
            # aux live VREGs <= 24 (48 x 1024 bf16 = 96 KiB) -> 0 spills.
            s_tile = fc_s_vmem[:, pl.ds(c0, tile_n)]
            kc = 1024 if k_fc % 1024 == 0 else k_fc
            acc: jax.Array | None = None
            for k0 in range(0, k_fc, kc):
                part = jnp.dot(
                    aux_vmem[:, pl.ds(k0, kc)],
                    fc_ring[slot, pl.ds(k0, kc), :],
                    preferred_element_type=jnp.float32,
                )
                acc = part if acc is None else acc + part
            assert acc is not None
            return acc * s_tile

        if tp > 1:
            assert coll is not None
            rs_send_fn, rs_finish_fn = coll.reduce_scatter_cols_streamed(
                "fc_rs", rs_send, w_per_rank
            )
            t_idx = 0
            for r_step in range(tp):
                peer = rank_order[r_step]
                peer_w0 = pl.multiple_of(peer * w_per_rank, _LANE)
                if tiles_per_rank == 2:
                    # Single dot per tile (reads 2.5 MiB fc_ring[slot] once) and
                    # stream-packs low/high bf16 halves straight into rs_send so
                    # only one [R_pad, 512] f32 tile is live at a time.
                    slot0 = t_idx % ring_slots
                    _fc_copy(t_idx, slot0).wait()
                    if t_idx + prefetch < n_fc_tiles:
                        _fc_copy(
                            t_idx + prefetch, (t_idx + prefetch) % ring_slots
                        ).start()
                    _maybe_start_kv_prefetch(t_idx)
                    c0_a = tile_cols[t_idx]
                    t_idx += 1
                    p0 = _fc_dot_tile(slot0, c0_a)
                    rs_send[:, pl.ds(peer_w0, tile_n)] = _bf16_bits(p0)

                    slot1 = t_idx % ring_slots
                    _fc_copy(t_idx, slot1).wait()
                    if t_idx + prefetch < n_fc_tiles:
                        _fc_copy(
                            t_idx + prefetch, (t_idx + prefetch) % ring_slots
                        ).start()
                    _maybe_start_kv_prefetch(t_idx)
                    c0_b = tile_cols[t_idx]
                    t_idx += 1
                    p1 = _fc_dot_tile(slot1, c0_b)
                    rs_send[:, pl.ds(peer_w0, tile_n)] = rs_send[
                        :, pl.ds(peer_w0, tile_n)
                    ] | (_bf16_bits(p1) << jnp.uint32(16))
                else:
                    sub_parts: list[jax.Array] = []
                    for _ in range(tiles_per_rank):
                        slot = t_idx % ring_slots
                        _fc_copy(t_idx, slot).wait()
                        next_t = t_idx + prefetch
                        if next_t < n_fc_tiles:
                            _fc_copy(next_t, next_t % ring_slots).start()
                        _maybe_start_kv_prefetch(t_idx)
                        c0 = tile_cols[t_idx]
                        sub_parts.append(_fc_dot_tile(slot, c0))
                        t_idx += 1
                    block_f32 = (
                        sub_parts[0]
                        if len(sub_parts) == 1
                        else jnp.concatenate(sub_parts, axis=1)
                    )
                    rs_send[:, pl.ds(peer_w0, w_per_rank)] = _pack_bf16x2(block_f32)
                rs_send_fn(peer)

            _maybe_start_kv_prefetch(n_fc_tiles)
            rs_arrived = rs_finish_fn()
            # Deterministic fixed-order f32 sum per 16-row strip (<= 16 VREGs).
            for r0 in range(0, r_pad, 16):
                rn = min(16, r_pad - r0)
                own_sum = _unpack_bf16x2(rs_arrived[0, pl.ds(r0, rn), :])
                for r in range(1, tp):
                    own_sum = own_sum + _unpack_bf16x2(rs_arrived[r, pl.ds(r0, rn), :])
                ag_send[pl.ds(r0, rn), :] = _pack_bf16x2(own_sum)
            # Stage 0 arm 110 proved RS+AG with pair_ag beats gather_few for all R.
            ag_arrived = coll.all_gather("fc_ag", ag_send, me)
            # Two-pass per-block RMSNorm in fori_loops so Mosaic cannot CSE
            # bf16->f32 unpacks across ranks or passes (<= 24 VREGs live -> 0 spills).
            # bf16 VMEM dynamic row slicing requires 16-sublane alignment when
            # iterating over multiple strips; r_pad >= 16 is always divisible by 16.
            strip = 16 if (r_pad >= 16 and r_pad % 16 == 0) else _SUBLANE
            n_strips = r_pad // strip

            def _norm_strip(s_idx: jax.Array, _: None) -> None:
                r0 = pl.multiple_of(s_idx * strip, strip)

                def _acc_sq(r_i: jax.Array, sq_acc: jax.Array) -> jax.Array:
                    blk = _unpack_bf16x2(ag_arrived[r_i, pl.ds(r0, strip), :])
                    return sq_acc + jnp.sum(jnp.square(blk), axis=1, keepdims=True)

                sq = jax.lax.fori_loop(
                    0, tp, _acc_sq, jnp.zeros((strip, 1), jnp.float32)
                )
                inv_rms = jax.lax.rsqrt(
                    sq * jnp.float32(1.0 / hidden) + jnp.float32(rms_eps)
                )

                def _write_norm(r_i: jax.Array, _: None) -> None:
                    c_start = pl.multiple_of(r_i * col_per_rank, col_per_rank)
                    blk = _unpack_bf16x2(ag_arrived[r_i, pl.ds(r0, strip), :])
                    w_sub = hnorm_vmem[:, pl.ds(c_start, col_per_rank)]
                    ctx_vmem[pl.ds(r0, strip), pl.ds(c_start, col_per_rank)] = (
                        blk * inv_rms * w_sub
                    ).astype(jnp.bfloat16)
                    return None

                jax.lax.fori_loop(0, tp, _write_norm, None)
                return None

            if interpret:
                for s_py in range(n_strips):
                    _norm_strip(jnp.int32(s_py), None)
            else:
                jax.lax.fori_loop(0, n_strips, _norm_strip, None)
        else:
            parts: list[jax.Array] = []
            for t_idx in range(n_fc_tiles):
                slot = t_idx % ring_slots
                _fc_copy(t_idx, slot).wait()
                next_t = t_idx + prefetch
                if next_t < n_fc_tiles:
                    _fc_copy(next_t, next_t % ring_slots).start()
                _maybe_start_kv_prefetch(t_idx)
                c0 = tile_cols[t_idx]
                parts.append(_fc_dot_tile(slot, c0))
            _maybe_start_kv_prefetch(n_fc_tiles)
            fc_full = jnp.concatenate(parts, axis=1).astype(jnp.bfloat16)
            ctx_vmem[...] = _rms(fc_full, rms_eps, hnorm_vmem[...]).astype(jnp.bfloat16)

        for layer in range(num_layers):
            _kv_copy(layer).wait()
            kv_s_row = kv_s_vmem[layer : layer + 1, :]
            kn_w = knorm_vmem[layer : layer + 1, :]
            total_slots = kv_heads_packed * kv_packing
            # K-chunked dot reads 2 MiB kv_w_vmem[layer] once while keeping
            # ctx live VREGs <= 24 (48 x 1024 bf16 = 96 KiB) -> 0 spills.
            kv_kc = 1024 if hidden % 1024 == 0 else hidden
            kv_acc: jax.Array | None = None
            for k0 in range(0, hidden, kv_kc):
                part = jnp.dot(
                    ctx_vmem[:, pl.ds(k0, kv_kc)],
                    kv_w_vmem[layer, pl.ds(k0, kv_kc), :],
                    preferred_element_type=jnp.float32,
                )
                kv_acc = part if kv_acc is None else kv_acc + part
            assert kv_acc is not None
            kv_all_f32 = kv_acc * kv_s_row
            for r0 in range(0, r_pad, 16):
                rn = min(16, r_pad - r0)
                k_bf16 = kv_all_f32[r0 : r0 + rn, : spec.kv_size].astype(jnp.bfloat16)
                v_bf16 = kv_all_f32[r0 : r0 + rn, spec.kv_size :].astype(jnp.bfloat16)
                cos2_arr = cos2_vmem[pl.ds(r0, rn), :].astype(jnp.bfloat16)
                sin2_arr = sin2_vmem[pl.ds(r0, rn), :].astype(jnp.bfloat16)
                interleaved: list[jax.Array] = []
                fp8_bounds = (
                    (
                        jnp.float32(float(jnp.finfo(jnp.float8_e4m3fn).min)),
                        jnp.float32(float(jnp.finfo(jnp.float8_e4m3fn).max)),
                    )
                    if kv_dtype == jnp.float8_e4m3fn
                    else None
                )
                for h in range(num_kv_heads):
                    h0 = h * head_dim
                    kh = _rms(k_bf16[:, h0 : h0 + head_dim], rms_eps, kn_w).astype(
                        jnp.bfloat16
                    )
                    kh = _apply_neox_rope_128(
                        kh, cos2_arr, sin2_arr, interpret=interpret
                    )
                    vh = v_bf16[:, h0 : h0 + head_dim]
                    if fp8_bounds is not None:
                        # float8_e4m3fn has no Inf (|x| > 464 rounds to NaN);
                        # clamp K/V to [-448, +448] before casting to pool dtype.
                        kh = jnp.clip(
                            kh.astype(jnp.float32), fp8_bounds[0], fp8_bounds[1]
                        ).astype(jnp.bfloat16)
                        vh = jnp.clip(
                            vh.astype(jnp.float32), fp8_bounds[0], fp8_bounds[1]
                        ).astype(jnp.bfloat16)
                    interleaved.append(kh)
                    interleaved.append(vh)
                while len(interleaved) < total_slots:
                    interleaved.append(jnp.zeros((rn, head_dim), jnp.bfloat16))
                packed = jnp.stack(interleaved, axis=1)
                if padded_head_dim > head_dim:
                    packed = jnp.concatenate(
                        [
                            packed,
                            jnp.zeros(
                                (rn, total_slots, padded_head_dim - head_dim),
                                jnp.bfloat16,
                            ),
                        ],
                        axis=2,
                    )
                out_new_kv_hbm[layer, pl.ds(r0, rn)] = packed.reshape(
                    rn, kv_heads_packed, kv_packing, padded_head_dim
                ).astype(kv_dtype)

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(
            (num_layers, r_pad, kv_heads_packed, kv_packing, padded_head_dim),
            kv_dtype,
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),  # aux
            pl.BlockSpec(memory_space=pltpu.HBM),  # fc_w
            pl.BlockSpec(memory_space=pltpu.VMEM),  # fc_s
            pl.BlockSpec(memory_space=pltpu.VMEM),  # hidden_norm_w
            pl.BlockSpec(memory_space=pltpu.VMEM),  # kv_s
            pl.BlockSpec(memory_space=pltpu.VMEM),  # k_norm_w
            pl.BlockSpec(memory_space=pltpu.VMEM),  # cos2
            pl.BlockSpec(memory_space=pltpu.VMEM),  # sin2
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(num_layers)],
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=scratches,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_PROJ_VMEM_LIMIT_BYTES,
            collective_id=collective_id if tp > 1 else None,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"dflash_kv_proj_r{r_pad}_l{num_layers}",
    )(aux, fc_w, fc_s, hidden_norm_w, kv_s, k_norm_w, cos2, sin2, *qkv_ws)


def _span_scatter_call(
    dst_starts: jax.Array,
    src_starts: jax.Array,
    span_lens: jax.Array,
    new_kv: jax.Array,
    *kv_bufs: jax.Array,
    max_span_len: int,
    interpret: bool,
) -> list[jax.Array]:
    """Sub-kernel 2: local in-place span scatter into donated ``kv_bufs``.

    No remote DMA or ``collective_id``, so XLA aliases every KV pool buffer in
    place with zero whole-pool copy. Stages ``new_kv`` (<= 160 KiB) in VMEM
    once and overlaps all spans' VMEM->HBM writes across layers.
    """
    num_layers = len(kv_bufs)
    num_spans = int(dst_starts.shape[0])
    # Cap concurrent span semaphore slots to keep semaphore count bounded for
    # large extend batches while overlapping all verify spans (<= 32).
    sem_slots = min(num_spans, 16)

    def _scatter_kernel(dst_ref, src_ref, len_ref, new_kv_vmem, *rest) -> None:
        outs = rest[num_layers : 2 * num_layers]
        out_sem = rest[2 * num_layers]

        if interpret:
            # JAX CPU HLO interpreter requires static DMA slice lengths; emit
            # per-token copies (size 1) guarded by offset < n.
            for span in range(num_spans):
                n, src, dst = len_ref[span], src_ref[span], dst_ref[span]

                @pl.when(n > 0)
                def _(n=n, src=src, dst=dst):
                    for offset in range(max_span_len):

                        @pl.when(offset < n)
                        def _(off=offset):
                            for layer in range(num_layers):
                                buf = outs[layer]
                                flat = buf.reshape(
                                    buf.shape[0] * buf.shape[1], *buf.shape[2:]
                                )
                                cp_out = pltpu.make_async_copy(
                                    new_kv_vmem.at[layer, pl.ds(src + off, 1)],
                                    flat.at[pl.ds(dst + off, 1)],
                                    out_sem.at[layer],
                                )
                                cp_out.start()
                                cp_out.wait()

            return

        # Issue up to sem_slots spans x num_layers VMEM->HBM writes in parallel.
        for s0 in range(0, num_spans, sem_slots):
            s_end = min(num_spans, s0 + sem_slots)
            batch_writes = []
            for span in range(s0, s_end):
                n, src, dst = len_ref[span], src_ref[span], dst_ref[span]
                slot = span - s0
                for layer in range(num_layers):
                    buf = outs[layer]
                    flat = buf.reshape(buf.shape[0] * buf.shape[1], *buf.shape[2:])
                    cp = pltpu.make_async_copy(
                        new_kv_vmem.at[layer, pl.ds(src, n)],
                        flat.at[pl.ds(dst, n)],
                        out_sem.at[slot * num_layers + layer],
                    )
                    batch_writes.append((n, cp))
            for n, cp in batch_writes:
                pl.when(n > 0)(cp.start)
            for n, cp in batch_writes:
                pl.when(n > 0)(cp.wait)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(1,),
        in_specs=[vmem] + [hbm] * num_layers,
        out_specs=[hbm] * num_layers,
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((sem_slots * num_layers,)),
        ],
    )
    return list(
        pl.pallas_call(
            _scatter_kernel,
            grid_spec=grid_spec,
            out_shape=[jax.ShapeDtypeStruct(b.shape, b.dtype) for b in kv_bufs],
            input_output_aliases={4 + i: i for i in range(num_layers)},
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=_SCATTER_VMEM_LIMIT_BYTES,
                disable_bounds_checks=True,
            ),
            interpret=interpret,
            name=f"dflash_kv_scatter_l{num_layers}_s{max_span_len}",
        )(
            dst_starts.astype(jnp.int32),
            src_starts.astype(jnp.int32),
            span_lens.astype(jnp.int32),
            new_kv,
            *kv_bufs,
        )
    )


def _as_layer_list(
    arr_or_seq: jax.Array | Sequence[jax.Array], num_layers: int
) -> list[jax.Array]:
    if isinstance(arr_or_seq, (list, tuple)):
        assert len(arr_or_seq) == num_layers
        return list(arr_or_seq)
    return [arr_or_seq[l] for l in range(num_layers)]


def dflash_kv_writer_jax(
    *,
    aux: jax.Array,
    dst_starts: jax.Array,
    src_starts: jax.Array,
    span_lens: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    fc_w: jax.Array,
    fc_s: jax.Array,
    hidden_norm_w: jax.Array,
    qkv_w: Sequence[jax.Array] | jax.Array,
    qkv_s: Sequence[jax.Array] | jax.Array,
    k_norm_w: Sequence[jax.Array] | jax.Array,
    kv_bufs: Sequence[jax.Array],
    max_span_len: int = 4,
    q_size: int = 1024,
    kv_size: int = 128,
    head_dim: int = 128,
    rms_eps: float = 1e-5,
    tp: int = 8,
    axis_name: str = "model",
    fc_prefetch: int = DEFAULT_FC_PREFETCH,
    collective_id: int = KV_WRITER_COLLECTIVE_ID,
    return_fence_tail: bool = False,
    interpret: bool = False,
) -> list[jax.Array] | tuple[list[jax.Array], jax.Array]:
    """Fused Pallas DFlash2 draft KV writer (explicit tensor API).

    Args:
      aux: Local slice of concatenated target aux hidden ``[R, K_fc]`` bf16.
      dst_starts: Destination flat KV slot per span ``[num_spans]`` int32.
      src_starts: Source token index per span ``[num_spans]`` int32.
      span_lens: Contiguous token count per span ``[num_spans]`` int32.
      cos: Neox RoPE cosines ``[R, 1, head_dim // 2]`` or ``[R, head_dim // 2]``.
      sin: Neox RoPE sines, same shape as ``cos``.
      fc_w: Row-parallel ``fc`` FP8 K-major weight ``[K_fc, H]`` ``float8_e4m3fn``.
      fc_s: Per-column FP8 scale for ``fc`` ``[1, H]`` float32.
      hidden_norm_w: ``hidden_norm`` weight ``[H]`` or ``[1, H]``.
      qkv_w: Per-layer ``qkv_proj`` FP8 K-major leaf arrays (each ``[H, QKV]``
        or pre-sliced ``[H, 2*kv_size]``), or a stacked ``[L, H, QKV]`` array.
        Only the K/V columns are DMA'd from HBM.
      qkv_s: Per-layer ``qkv_proj`` FP8 scales (each ``[1, QKV]`` or
        ``[1, 2*kv_size]``), or stacked ``[L, 1, QKV]``.
      k_norm_w: Per-layer ``k_norm`` weights (each ``[head_dim]``), or stacked
        ``[L, head_dim]``.
      kv_bufs: Donated fused KV pool buffers, one per layer, each
        ``[num_pages, page_size, kv_heads_packed, kv_packing, padded_head_dim]``.
      max_span_len: Upper bound on ``span_lens`` (4 for verify, ``page_size`` for extend).
      q_size: Q columns skipped in ``qkv_w[l]`` (1024 for Muse Spark TP8).
      kv_size: K (and V) columns per rank (128 for Muse Spark TP8).
      head_dim: Attention head dimension (128).
      rms_eps: RMSNorm variance epsilon (1e-5).
      tp: Tensor-parallel world size (8).
      axis_name: Mesh axis name for ``jax.lax.axis_index`` and ``Coll``.
      fc_prefetch: Concurrent HBM DMAs for ``fc_w`` streaming.
      collective_id: Pallas barrier semaphore ID (19).
      return_fence_tail: When True, return ``(new_kv, kv_fence_tail)``.
      interpret: Run Pallas in CPU interpret mode for unit tests (``tp=1``).

    Returns:
      Updated ``kv_bufs`` list (aliased in place), or ``(new_kv, fence_tail)``
      when ``return_fence_tail=True``.
    """
    rows, k_fc = aux.shape
    hidden = fc_w.shape[1]
    num_layers = len(kv_bufs)
    qkv_w_list = _as_layer_list(qkv_w, num_layers)
    qkv_s_list = _as_layer_list(qkv_s, num_layers)
    k_norm_list = _as_layer_list(k_norm_w, num_layers)

    spec = make_kv_writer_spec(
        rows=rows,
        k_fc=k_fc,
        hidden=hidden,
        num_layers=num_layers,
        qkv_width=qkv_w_list[0].shape[1],
        q_size=q_size,
        kv_size=kv_size,
        head_dim=head_dim,
        tp=tp,
        fc_prefetch=fc_prefetch,
    )
    r_pad = spec.rows_pad

    aux_in = aux.astype(jnp.bfloat16)
    if r_pad > rows:
        aux_in = jnp.concatenate(
            [aux_in, jnp.zeros((r_pad - rows, k_fc), jnp.bfloat16)], axis=0
        )

    cos_2d = cos.reshape(rows, head_dim // 2).astype(jnp.bfloat16)
    sin_2d = sin.reshape(rows, head_dim // 2).astype(jnp.bfloat16)
    if r_pad > rows:
        pad_cs = jnp.zeros((r_pad - rows, head_dim // 2), jnp.bfloat16)
        cos_2d = jnp.concatenate([cos_2d, pad_cs], axis=0)
        sin_2d = jnp.concatenate([sin_2d, pad_cs], axis=0)
    cos2 = jnp.concatenate([cos_2d, cos_2d], axis=1)
    sin2 = jnp.concatenate([-sin_2d, sin_2d], axis=1)

    hnorm_2d = hidden_norm_w.reshape(1, hidden).astype(jnp.float32)
    kv_s_2d = jnp.concatenate(
        [
            s.reshape(1, -1)[:, spec.q_size : spec.q_size + 2 * kv_size]
            for s in qkv_s_list
        ],
        axis=0,
    ).astype(jnp.float32)
    knorm_2d = jnp.concatenate(
        [kn.reshape(1, head_dim) for kn in k_norm_list], axis=0
    ).astype(jnp.float32)
    kv_tail_shape = tuple(int(d) for d in kv_bufs[0].shape[2:])
    assert len(kv_tail_shape) == 3

    new_kv = _kv_proj_call(
        aux_in,
        fc_w,
        fc_s.reshape(1, hidden).astype(jnp.float32),
        hnorm_2d,
        kv_s_2d,
        knorm_2d,
        cos2,
        sin2,
        qkv_w_list,
        spec=spec,
        kv_tail_shape=kv_tail_shape,
        kv_dtype=kv_bufs[0].dtype,
        rms_eps=rms_eps,
        axis_name=axis_name,
        collective_id=collective_id,
        interpret=interpret,
    )
    updated_kv = _span_scatter_call(
        dst_starts,
        src_starts,
        span_lens,
        new_kv,
        *kv_bufs,
        max_span_len=max_span_len,
        interpret=interpret,
    )
    if return_fence_tail:
        return updated_kv, compute_kv_fence_tail(updated_kv)
    return updated_kv


def dflash_kv_writer(
    w: dict[str, Any],
    x: dict[str, Any],
    kv_bufs: Sequence[jax.Array],
    *,
    max_span_len: int = 4,
    q_size: int = 1024,
    kv_size: int = 128,
    head_dim: int = 128,
    rms_eps: float = 1e-5,
    tp: int = 8,
    axis_name: str = "model",
    fc_prefetch: int = DEFAULT_FC_PREFETCH,
    collective_id: int = KV_WRITER_COLLECTIVE_ID,
    return_fence_tail: bool = False,
    interpret: bool = False,
) -> list[jax.Array] | tuple[list[jax.Array], jax.Array]:
    """Anvil / megakernel dictionary entrypoint for K1 ``dflash_kv_writer``.

    Matches ``anvil_dflash_draft_mk.py`` arms 4 and 5 (``dflash_kv_writer(w, x, kv)``).
    """
    return dflash_kv_writer_jax(
        aux=x["aux"],
        dst_starts=x["dst_starts"],
        src_starts=x["src_starts"],
        span_lens=x["span_lens"],
        cos=x["cos"],
        sin=x["sin"],
        fc_w=w["fc_w"],
        fc_s=w["fc_s"],
        hidden_norm_w=w["hidden_norm_w"],
        qkv_w=w["qkv_w"],
        qkv_s=w["qkv_s"],
        k_norm_w=w["k_norm_w"],
        kv_bufs=kv_bufs,
        max_span_len=max_span_len,
        q_size=q_size,
        kv_size=kv_size,
        head_dim=head_dim,
        rms_eps=rms_eps,
        tp=tp,
        axis_name=axis_name,
        fc_prefetch=fc_prefetch,
        collective_id=collective_id,
        return_fence_tail=return_fence_tail,
        interpret=interpret,
    )
