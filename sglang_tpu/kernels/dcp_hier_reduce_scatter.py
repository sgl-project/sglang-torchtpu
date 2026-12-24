# SPDX-License-Identifier: Apache-2.0
# NOTE: do *not* add `from __future__ import annotations` here --
# `sglang_tpu.pallas_jax_op.cpu_export_jax_op` inspects
# `param.annotation is jax.Array` at registration time.
"""Fused LSE-weight + TP8 hierarchical D2D + 1-hop 2D torus butterfly
reduce-scatter for decode context parallelism (DCP8) attention outputs.

Runs on a single TPU v7x 2x2x1 host (4 chips, 8 TensorCores). Every rank holds
its partial sparse-MLA output ``out [T, H_all, D]`` over all ``H_all = 8 * hl``
query heads (``hl = 8`` heads per destination rank, ``D % 256 == 0``) plus the
transposed log-sum-exp merge weight ``wt [H_all, 128] f32`` (``wt[h, t]`` =
weight of token ``t``; zero for padded tokens ``t >= T``). Rank ``j`` receives
``sum_r where(w_r > 0, out_r * w_r, 0)`` for its own heads ``[8j, 8j + 8)`` as
``[Tp * hl, D]`` bf16 (rows ``t * hl + h``; ``Tp = round_up(T, 2)``, so zero
padding for every even ``T``).

- Zero-copy input & 4-slab pipelined weight + pack (VMEM only, replacing both
  the XLA ``out * weight`` HBM round trip and pre-collective transpose copies):
  ``out`` stays in its native ``[T, H_all, D]`` layout. Each chip ``c``'s pair
  of ranks ``(2c, 2c + 1)`` forms one exact 16-row bf16 tile ``[16c : 16c+16]``
  in ``out_ref``, and each rank's 8 weight rows form one exact ``(8, 128)`` f32
  VREG in ``wt_ref`` (shifted 2 lanes per pair via ``pltpu.roll``). Only the 4
  opposite-parity destination slabs are packed into ``d2d_send_ref [4, R, D]``
  bf16, pipelined one chip at a time with Stage 1 on-die D2D; the 4 same-parity
  slabs are read and weighted in f32 directly on demand in Stage 2a/2b (saving
  half the pack work and 2 MiB of VMEM at T=64).
- Weighted 3-peer 1-hop-only split entry barrier: on-die partner (``me ^ 1``)
  signals weight 3 and the two 1-hop ICI neighbors (``me ^ off_x``,
  ``me ^ off_y``) signal weight 1 each. Packing ``p_x`` overlaps the D2D barrier
  signal; ``wait(3)`` gates Stage 1 D2D and ``wait(2)`` gates Stage 2a ICI,
  followed by a scoped D2D semaphore signal to ``partner`` (drained at exit) so
  consecutive calls sharing ``collective_id`` are causally race-free across the
  two parity planes.
- Stage 1 (600 GB/s on-die D2D with ``partner``): exchanges the 4 opposite-
  parity slabs in bf16.
- Stage 2a & 2b (dual-link 1-hop 2D torus butterfly, zero 2-hop diagonal):
  splits columns ``D`` into two ``half_d = D // 2`` halves ``h0`` / ``h1``
  (keeping ``rows = Tp * 8`` a multiple of 16 for every even ``T`` without
  4-token padding). ``h0`` reduces X-then-Y while ``h1`` reduces Y-then-X,
  saturating both 1-hop links. Wire payloads are bf16 (half the ICI bytes and
  VMEM of an f32 wire, matching ``SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE=bf16``);
  every addition accumulates in f32 in vector registers with one bf16 rounding
  per hop and one final bf16 rounding.
"""

import functools
import logging
from collections.abc import Callable
from threading import Lock

# Default 1-hop ICI XOR peer offsets on a TPU v7x 2x2x1 Gray-code ring mesh.
DEFAULT_TP8_ICI_PEER_OFFSETS = (2, 6)

logger = logging.getLogger(__name__)

# Unused in GLM-5.3-Flash / non-Muse decode programs (0=moe_tp_decode/fused_rs,
# 1=twolevel_allreduce, 2=host_split_gemv, 3=oneshot_all_to_all, 5=oneshot_ag,
# 7=twoshot_all_reduce).
DCP_HIER_RS_COLLECTIVE_ID = 17

# Heads per destination rank (two tokens = 16 rows = one packed (16, 128) bf16
# sublane tile; one chip's even+odd rank pair = 16 heads = one (16, 128) tile).
DCP_HIER_RS_HEADS_PER_RANK = 8
# Tokens live on the 128 lanes of ``wt``.
DCP_HIER_RS_MAX_TOKENS_CAP = 128
# Two tokens fill 16 bf16 rows per destination rank; column-half splitting keeps
# every even T (all verify buckets and 14/15 draft buckets) completely unpadded.
_TOKEN_ALIGN = 2

# Right-sized scoped VMEM tiers keyed on padded tokens. Declared IO + scratch
# VMEM at D=512, hl=8, bf16 input is ~0.195 MiB/token (~0.81 MiB at T=4,
# ~1.59 MiB at T=8, ~3.16 MiB at T=16, ~4.72 MiB at T=24, ~6.28 MiB at T=32,
# ~9.41 MiB at T=48, ~12.53 MiB at T=64), leaving 2.4-3.7 MiB headroom per tier.
_VMEM_TIER_SMALL = 4 << 20
_VMEM_TIER_16 = 6 << 20
_VMEM_TIER_24 = 8 << 20
_VMEM_TIER_32 = 10 << 20
_VMEM_TIER_48 = 14 << 20
_VMEM_TIER_64 = 16 << 20

_OPS: dict[int, Callable] = {}
_OPS_LOCK = Lock()


def padded_tokens(num_tokens: int) -> int:
    """Token count padded up to an even number so rows = Tp * 8 is % 16 == 0."""
    return -(-num_tokens // _TOKEN_ALIGN) * _TOKEN_ALIGN


def _declared_vmem_bytes(
    num_tokens: int, heads_all: int, head_dim: int, in_itemsize: int
) -> int:
    hl = heads_all // 8
    rows = padded_tokens(num_tokens) * hl
    half_d = head_dim // 2
    slab = rows * head_dim
    half_slab = rows * half_d
    return (
        num_tokens * heads_all * head_dim * in_itemsize  # out_ref
        + heads_all * 128 * 4  # wt_ref
        + slab * 2  # o_ref (bf16)
        + 4 * slab * 2  # d2d_send (bf16)
        + 4 * slab * 2  # d2d_recv (bf16)
        + 4 * (2 * half_slab) * 2  # s2a h0/h1 send/recv (bf16)
        + 4 * half_slab * 2  # s2b h0/h1 send/recv (bf16)
        + slab * 4  # acc (f32)
    )


def _fused_rs_vmem_limit(
    num_tokens: int, heads_all: int, head_dim: int, in_itemsize: int
) -> int:
    tp = padded_tokens(num_tokens)
    if tp <= 8:
        base = _VMEM_TIER_SMALL
    elif tp <= 16:
        base = _VMEM_TIER_16
    elif tp <= 24:
        base = _VMEM_TIER_24
    elif tp <= 32:
        base = _VMEM_TIER_32
    elif tp <= 48:
        base = _VMEM_TIER_48
    else:
        base = _VMEM_TIER_64
    declared = _declared_vmem_bytes(num_tokens, heads_all, head_dim, in_itemsize)
    return max(base, declared + (2 << 20))


def _fused_weight_hier_d2d_2d_butterfly_rs_kernel(
    out_ref,  # [T, H_all, D] attention partial output (bf16/f32) in VMEM
    wt_ref,  # [H_all, 128] f32: wt[h, t] LSE merge weight (0 for t >= T)
    o_ref,  # [R, D] bf16: this rank's reduced heads, rows t * hl + h
    d2d_send_ref,  # [4, R, D] bf16: opposite-parity slabs 0=p_me, 1=p_x, 2=p_y, 3=p_d
    d2d_recv_ref,  # [4, R, D] bf16: partner's slabs 0=r_me, 1=r_x, 2=r_y, 3=r_d
    s2a_h0_send_ref,  # [2*R, half_d] bf16: [0:R]=c_x[:, :half_d], [R:2R]=c_d[:, :half_d]
    s2a_h0_recv_ref,  # [2*R, half_d] bf16: same from x_peer
    s2a_h1_send_ref,  # [2*R, half_d] bf16: [0:R]=c_y[:, half_d:], [R:2R]=c_d[:, half_d:]
    s2a_h1_recv_ref,  # [2*R, half_d] bf16: same from y_peer
    s2b_h0_send_ref,  # [R, half_d] bf16: x_y[:, :half_d] -> y_peer
    s2b_h0_recv_ref,  # [R, half_d] bf16: x_y(y_peer)[:, :half_d]
    s2b_h1_send_ref,  # [R, half_d] bf16: y_x[:, half_d:] -> x_peer
    s2b_h1_recv_ref,  # [R, half_d] bf16: y_x(x_peer)[:, half_d:]
    acc_ref,  # [R, D] f32: c_me + first-hop partials
    d2d_s1_send_sem,  # DMA((4,))
    d2d_s1_recv_sem,  # DMA((4,))
    s2a_h0_send_sem,
    s2a_h0_recv_sem,
    s2a_h1_send_sem,
    s2a_h1_recv_sem,
    s2b_h0_send_sem,
    s2b_h0_recv_sem,
    s2b_h1_send_sem,
    s2b_h1_recv_sem,
    partner_s2_sem,  # REGULAR: closes causal barrier loop between parity planes
    *,
    num_tokens: int,
    heads: int,
    head_dim: int,
    half_d: int,
    rows: int,
    num_pairs: int,
    off_x: int,
    off_y: int,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    f32 = jnp.float32
    wire = d2d_send_ref.dtype
    off_d = off_x ^ off_y
    me = lax.axis_index("model").astype(jnp.int32)
    partner = me ^ 1
    x_peer = me ^ off_x
    y_peer = me ^ off_y
    diag_peer = me ^ off_d

    # Destination ranks kept on this core (same core parity as `me`):
    r_me = me
    r_x = x_peer
    r_y = y_peer
    r_d = diag_peer
    # Opposite-parity destination ranks sent to `partner` in Stage 1 D2D:
    p_me = partner
    p_x = partner ^ off_x
    p_y = partner ^ off_y
    p_d = partner ^ off_d

    # Each chip's even/odd rank pair (2c, 2c+1) occupies one 16-row bf16 tile
    # [16c : 16c + 16] in out_ref; off_x/off_y are even so p_* and r_* share chip.
    pair_rows = 2 * heads  # 16
    take_same_lo = (me & 1) == 0
    take_opp_lo = (me & 1) != 0
    chip_me_h0 = pl.multiple_of((me // 2) * pair_rows, pair_rows)
    chip_x_h0 = pl.multiple_of((x_peer // 2) * pair_rows, pair_rows)
    chip_y_h0 = pl.multiple_of((y_peer // 2) * pair_rows, pair_rows)
    chip_d_h0 = pl.multiple_of((diag_peer // 2) * pair_rows, pair_rows)

    mesh_id = pl.DeviceIdType.MESH
    last_token = num_tokens - 1
    col_all = slice(None)
    col_h0 = slice(0, half_d)
    col_h1 = slice(half_d, head_dim)

    def _load_wt(rank_id):
        # Single (8, 128) f32 VREG holding all token weights for `rank_id`.
        return wt_ref[pl.ds(pl.multiple_of(rank_id * heads, heads), heads), :]

    def _weighted_tok(t, chip_h0, w_col, col_slice, cols, take_lo):
        t_safe = jnp.minimum(t, last_token)
        pair = out_ref[t_safe, pl.ds(chip_h0, pair_rows), col_slice].astype(f32)
        x = lax.select(take_lo, pair[:heads, :], pair[heads:, :])
        w = jnp.broadcast_to(w_col, (heads, cols))
        return jnp.where(w > 0.0, x * w, 0.0)

    def _weighted_pair(p, chip_h0, wt_cur, col_slice, cols, take_lo):
        if num_tokens == 1:
            pair0 = out_ref[0, pl.ds(chip_h0, pair_rows), col_slice].astype(f32)
            x0 = lax.select(take_lo, pair0[:heads, :], pair0[heads:, :])
            w0 = jnp.broadcast_to(wt_cur[:, 0:1], (heads, cols))
            y0 = jnp.where(w0 > 0.0, x0 * w0, 0.0)
            y1 = jnp.zeros((heads, cols), dtype=f32)
            return jnp.concatenate([y0, y1], axis=0)
        t0 = 2 * p
        y0 = _weighted_tok(t0, chip_h0, wt_cur[:, 0:1], col_slice, cols, take_lo)
        y1 = _weighted_tok(t0 + 1, chip_h0, wt_cur[:, 1:2], col_slice, cols, take_lo)
        return jnp.concatenate([y0, y1], axis=0)

    def _pack_d2d_slab(slot, rank_id, chip_h0):
        wt_init = _load_wt(rank_id)
        if num_pairs == 1:
            d2d_send_ref[slot, :, :] = _weighted_pair(
                0, chip_h0, wt_init, col_all, head_dim, take_opp_lo
            ).astype(wire)
            return

        def _body(p, wt_cur):
            r0 = pl.multiple_of(p * pair_rows, pair_rows)
            d2d_send_ref[slot, pl.ds(r0, pair_rows), :] = _weighted_pair(
                p, chip_h0, wt_cur, col_all, head_dim, take_opp_lo
            ).astype(wire)
            return pltpu.roll(wt_cur, 128 - 2, axis=1)

        lax.fori_loop(0, num_pairs, _body, wt_init)

    # Weighted 3-peer 1-hop-only split entry barrier (partner 3, x/y peers 1
    # each; since 1 + 1 < 3, wait(3) guarantees partner residency). Packing the
    # first D2D slab (`p_x`) hides the on-die barrier flight.
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 3, device_id=(partner,), device_id_type=mesh_id)
    pl.semaphore_signal(barrier, 1, device_id=(x_peer,), device_id_type=mesh_id)
    pl.semaphore_signal(barrier, 1, device_id=(y_peer,), device_id_type=mesh_id)

    # Stage 1: pipeline packing each opposite-parity slab with 600 GB/s on-die
    # D2D so `d2d_x` starts as soon as `p_x` is ready while `p_d`, `p_y`, `p_me`
    # pack behind the active D2D transfers.
    d2d_x = pltpu.make_async_remote_copy(
        d2d_send_ref.at[1],
        d2d_recv_ref.at[1],
        d2d_s1_send_sem.at[1],
        d2d_s1_recv_sem.at[1],
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_d = pltpu.make_async_remote_copy(
        d2d_send_ref.at[3],
        d2d_recv_ref.at[3],
        d2d_s1_send_sem.at[3],
        d2d_s1_recv_sem.at[3],
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_y = pltpu.make_async_remote_copy(
        d2d_send_ref.at[2],
        d2d_recv_ref.at[2],
        d2d_s1_send_sem.at[2],
        d2d_s1_recv_sem.at[2],
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_me = pltpu.make_async_remote_copy(
        d2d_send_ref.at[0],
        d2d_recv_ref.at[0],
        d2d_s1_send_sem.at[0],
        d2d_s1_recv_sem.at[0],
        device_id=(partner,),
        device_id_type=mesh_id,
    )

    _pack_d2d_slab(1, p_x, chip_x_h0)
    pl.semaphore_wait(barrier, 3)
    d2d_x.start()

    _pack_d2d_slab(3, p_d, chip_d_h0)
    d2d_d.start()

    _pack_d2d_slab(2, p_y, chip_y_h0)
    d2d_y.start()

    _pack_d2d_slab(0, p_me, chip_me_h0)
    d2d_me.start()

    # Load same-parity weight VREGs once (1 VREG each = 4 VREGs total).
    wt_r_x = _load_wt(r_x)
    wt_r_d = _load_wt(r_d)
    wt_r_y = _load_wt(r_y)
    wt_r_me = _load_wt(r_me)

    # Prepare Stage 2a h0 send buffer: [0:R]=c_x[:, :half_d], [R:2R]=c_d[:, :half_d].
    d2d_x.wait_recv()
    d2d_d.wait_recv()
    if num_pairs == 1:
        s2a_h0_send_ref[:rows, :] = (
            _weighted_pair(0, chip_x_h0, wt_r_x, col_h0, half_d, take_same_lo)
            + d2d_recv_ref[1, :, :half_d].astype(f32)
        ).astype(wire)
        s2a_h0_send_ref[rows:, :] = (
            _weighted_pair(0, chip_d_h0, wt_r_d, col_h0, half_d, take_same_lo)
            + d2d_recv_ref[3, :, :half_d].astype(f32)
        ).astype(wire)
    else:

        def _s2a_h0_body(p, carry):
            wx, wd = carry
            r0 = pl.multiple_of(p * pair_rows, pair_rows)
            s0 = pl.ds(r0, pair_rows)
            s1 = pl.ds(pl.multiple_of(rows + r0, pair_rows), pair_rows)
            s2a_h0_send_ref[s0, :] = (
                _weighted_pair(p, chip_x_h0, wx, col_h0, half_d, take_same_lo)
                + d2d_recv_ref[1, s0, :half_d].astype(f32)
            ).astype(wire)
            s2a_h0_send_ref[s1, :] = (
                _weighted_pair(p, chip_d_h0, wd, col_h0, half_d, take_same_lo)
                + d2d_recv_ref[3, s0, :half_d].astype(f32)
            ).astype(wire)
            return (
                pltpu.roll(wx, 128 - 2, axis=1),
                pltpu.roll(wd, 128 - 2, axis=1),
            )

        lax.fori_loop(0, num_pairs, _s2a_h0_body, (wt_r_x, wt_r_d))

    # Wait for both 1-hop ICI peers before writing into their VMEM scratch.
    pl.semaphore_wait(barrier, 2)

    # Stage 2a (X-link): send [c_x.h0, c_d.h0] -> x_peer immediately so X-link
    # ICI flight overlaps with Stage 2a Y-link VPU prep.
    s2a_h0 = pltpu.make_async_remote_copy(
        s2a_h0_send_ref,
        s2a_h0_recv_ref,
        s2a_h0_send_sem,
        s2a_h0_recv_sem,
        device_id=(x_peer,),
        device_id_type=mesh_id,
    )
    s2a_h0.start()

    # Signal partner that this core has consumed all 5 entry barrier credits.
    # Partner is guaranteed resident (passed wait(3) and cannot exit before
    # waiting on partner_s2_sem); latency is hidden behind Stage 2a+2b.
    pl.semaphore_signal(partner_s2_sem, 1, device_id=(partner,), device_id_type=mesh_id)

    # Prepare Stage 2a h1 send buffer: [0:R]=c_y[:, half_d:], [R:2R]=c_d[:, half_d:].
    d2d_y.wait_recv()
    if num_pairs == 1:
        s2a_h1_send_ref[:rows, :] = (
            _weighted_pair(0, chip_y_h0, wt_r_y, col_h1, half_d, take_same_lo)
            + d2d_recv_ref[2, :, half_d:].astype(f32)
        ).astype(wire)
        s2a_h1_send_ref[rows:, :] = (
            _weighted_pair(0, chip_d_h0, wt_r_d, col_h1, half_d, take_same_lo)
            + d2d_recv_ref[3, :, half_d:].astype(f32)
        ).astype(wire)
    else:

        def _s2a_h1_body(p, carry):
            wy, wd = carry
            r0 = pl.multiple_of(p * pair_rows, pair_rows)
            s0 = pl.ds(r0, pair_rows)
            s1 = pl.ds(pl.multiple_of(rows + r0, pair_rows), pair_rows)
            s2a_h1_send_ref[s0, :] = (
                _weighted_pair(p, chip_y_h0, wy, col_h1, half_d, take_same_lo)
                + d2d_recv_ref[2, s0, half_d:].astype(f32)
            ).astype(wire)
            s2a_h1_send_ref[s1, :] = (
                _weighted_pair(p, chip_d_h0, wd, col_h1, half_d, take_same_lo)
                + d2d_recv_ref[3, s0, half_d:].astype(f32)
            ).astype(wire)
            return (
                pltpu.roll(wy, 128 - 2, axis=1),
                pltpu.roll(wd, 128 - 2, axis=1),
            )

        lax.fori_loop(0, num_pairs, _s2a_h1_body, (wt_r_y, wt_r_d))

    # Stage 2a (Y-link): send [c_y.h1, c_d.h1] -> y_peer simultaneously.
    s2a_h1 = pltpu.make_async_remote_copy(
        s2a_h1_send_ref,
        s2a_h1_recv_ref,
        s2a_h1_send_sem,
        s2a_h1_recv_sem,
        device_id=(y_peer,),
        device_id_type=mesh_id,
    )
    s2a_h1.start()

    # Overlap remaining D2D r_me wait with Stage 2a ICI flight.
    d2d_me.wait_recv()

    # Stage 2b (Y-link for h0): c_y[:, :half_d] + c_d(x_peer)[:, :half_d] -> y_peer.
    s2a_h0.wait_recv()
    if num_pairs == 1:
        s2b_h0_send_ref[...] = (
            _weighted_pair(0, chip_y_h0, wt_r_y, col_h0, half_d, take_same_lo)
            + d2d_recv_ref[2, :, :half_d].astype(f32)
            + s2a_h0_recv_ref[rows:, :].astype(f32)
        ).astype(wire)
    else:

        def _s2b_h0_body(p, wy):
            r0 = pl.multiple_of(p * pair_rows, pair_rows)
            s0 = pl.ds(r0, pair_rows)
            s1 = pl.ds(pl.multiple_of(rows + r0, pair_rows), pair_rows)
            c_y_h0 = _weighted_pair(
                p, chip_y_h0, wy, col_h0, half_d, take_same_lo
            ) + d2d_recv_ref[2, s0, :half_d].astype(f32)
            s2b_h0_send_ref[s0, :] = (
                c_y_h0 + s2a_h0_recv_ref[s1, :].astype(f32)
            ).astype(wire)
            return pltpu.roll(wy, 128 - 2, axis=1)

        lax.fori_loop(0, num_pairs, _s2b_h0_body, wt_r_y)

    s2b_h0 = pltpu.make_async_remote_copy(
        s2b_h0_send_ref,
        s2b_h0_recv_ref,
        s2b_h0_send_sem,
        s2b_h0_recv_sem,
        device_id=(y_peer,),
        device_id_type=mesh_id,
    )
    s2b_h0.start()

    # Stage 2b (X-link for h1): c_x[:, half_d:] + c_d(y_peer)[:, half_d:] -> x_peer.
    s2a_h1.wait_recv()
    if num_pairs == 1:
        s2b_h1_send_ref[...] = (
            _weighted_pair(0, chip_x_h0, wt_r_x, col_h1, half_d, take_same_lo)
            + d2d_recv_ref[1, :, half_d:].astype(f32)
            + s2a_h1_recv_ref[rows:, :].astype(f32)
        ).astype(wire)
    else:

        def _s2b_h1_body(p, wx):
            r0 = pl.multiple_of(p * pair_rows, pair_rows)
            s0 = pl.ds(r0, pair_rows)
            s1 = pl.ds(pl.multiple_of(rows + r0, pair_rows), pair_rows)
            c_x_h1 = _weighted_pair(
                p, chip_x_h0, wx, col_h1, half_d, take_same_lo
            ) + d2d_recv_ref[1, s0, half_d:].astype(f32)
            s2b_h1_send_ref[s0, :] = (
                c_x_h1 + s2a_h1_recv_ref[s1, :].astype(f32)
            ).astype(wire)
            return pltpu.roll(wx, 128 - 2, axis=1)

        lax.fori_loop(0, num_pairs, _s2b_h1_body, wt_r_x)

    s2b_h1 = pltpu.make_async_remote_copy(
        s2b_h1_send_ref,
        s2b_h1_recv_ref,
        s2b_h1_send_sem,
        s2b_h1_recv_sem,
        device_id=(x_peer,),
        device_id_type=mesh_id,
    )
    s2b_h1.start()

    # While both Stage 2b ICI copies are in flight, accumulate c_me plus the
    # first-hop partials c_x(x_peer).h0 / c_y(y_peer).h1 in f32.
    if num_pairs == 1:
        c_me = _weighted_pair(
            0, chip_me_h0, wt_r_me, col_all, head_dim, take_same_lo
        ) + d2d_recv_ref[0, :, :].astype(f32)
        acc_ref[:, :half_d] = c_me[:, :half_d] + s2a_h0_recv_ref[:rows, :].astype(f32)
        acc_ref[:, half_d:] = c_me[:, half_d:] + s2a_h1_recv_ref[:rows, :].astype(f32)
    else:

        def _acc_body(p, w_me):
            r0 = pl.multiple_of(p * pair_rows, pair_rows)
            s0 = pl.ds(r0, pair_rows)
            c_me = _weighted_pair(
                p, chip_me_h0, w_me, col_all, head_dim, take_same_lo
            ) + d2d_recv_ref[0, s0, :].astype(f32)
            acc_ref[s0, :half_d] = c_me[:, :half_d] + s2a_h0_recv_ref[s0, :].astype(f32)
            acc_ref[s0, half_d:] = c_me[:, half_d:] + s2a_h1_recv_ref[s0, :].astype(f32)
            return pltpu.roll(w_me, 128 - 2, axis=1)

        lax.fori_loop(0, num_pairs, _acc_body, wt_r_me)

    # Finalize h0 and h1 with a single f32 -> bf16 rounding into o_ref.
    s2b_h0.wait_recv()
    if num_pairs == 1:
        o_ref[:, :half_d] = (
            acc_ref[:, :half_d] + s2b_h0_recv_ref[...].astype(f32)
        ).astype(o_ref.dtype)
    else:

        def _fin_h0(p, carry):
            r0 = pl.multiple_of(p * pair_rows, pair_rows)
            s0 = pl.ds(r0, pair_rows)
            o_ref[s0, :half_d] = (
                acc_ref[s0, :half_d] + s2b_h0_recv_ref[s0, :].astype(f32)
            ).astype(o_ref.dtype)
            return carry

        lax.fori_loop(0, num_pairs, _fin_h0, 0)

    s2b_h1.wait_recv()
    if num_pairs == 1:
        o_ref[:, half_d:] = (
            acc_ref[:, half_d:] + s2b_h1_recv_ref[...].astype(f32)
        ).astype(o_ref.dtype)
    else:

        def _fin_h1(p, carry):
            r0 = pl.multiple_of(p * pair_rows, pair_rows)
            s0 = pl.ds(r0, pair_rows)
            o_ref[s0, half_d:] = (
                acc_ref[s0, half_d:] + s2b_h1_recv_ref[s0, :].astype(f32)
            ).astype(o_ref.dtype)
            return carry

        lax.fori_loop(0, num_pairs, _fin_h1, 0)

    # Drain every outgoing DMA and partner's entry-barrier completion before
    # releasing VMEM scratch or allowing call t+1 to touch collective_id.
    d2d_x.wait_send()
    d2d_d.wait_send()
    d2d_y.wait_send()
    d2d_me.wait_send()
    s2a_h0.wait_send()
    s2a_h1.wait_send()
    s2b_h0.wait_send()
    s2b_h1.wait_send()
    pl.semaphore_wait(partner_s2_sem, 1)


def fused_weight_hier_reduce_scatter_tp8(
    out,
    wt,
    *,
    world_size: int = 8,
    collective_id: int = DCP_HIER_RS_COLLECTIVE_ID,
    ici_peer_offsets: tuple[int, int] | None = None,
):
    """LSE-weight and reduce-scatter one rank's DCP8 attention partial.

    ``out`` is ``[T, 8 * hl, D]`` (bf16 or f32, ``hl = 8``, ``D % 256 == 0``,
    ``0 < T <= 128``) and ``wt`` is ``[8 * hl, 128]`` f32 with
    ``wt[h, t]`` = merge weight of token ``t`` (zero for ``t >= T``).
    Returns this rank's ``[round_up(T, 2) * hl, D]`` bf16 reduced head block
    (row ``t * hl + h``); rows of padded tokens are zero.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if world_size != 8:
        raise ValueError(
            f"fused_weight_hier_reduce_scatter_tp8 requires world_size=8, got {world_size}"
        )
    if out.ndim != 3:
        raise ValueError(f"expected out [T, H_all, D], got {out.shape}")
    num_tokens, heads_all, head_dim = out.shape
    heads = heads_all // 8
    if (
        heads_all % 8 != 0
        or heads != DCP_HIER_RS_HEADS_PER_RANK
        or head_dim <= 0
        or head_dim % 256 != 0
        or not 0 < num_tokens <= DCP_HIER_RS_MAX_TOKENS_CAP
    ):
        raise ValueError(
            f"unsupported out shape {out.shape}: need [1..{DCP_HIER_RS_MAX_TOKENS_CAP}, "
            f"{8 * DCP_HIER_RS_HEADS_PER_RANK}, k * 256]"
        )
    if tuple(wt.shape) != (heads_all, 128):
        raise ValueError(f"expected wt [{heads_all}, 128], got {wt.shape}")

    off_x, off_y = (
        DEFAULT_TP8_ICI_PEER_OFFSETS if ici_peer_offsets is None else ici_peer_offsets
    )
    if (
        off_x not in (2, 4, 6)
        or off_y not in (2, 4, 6)
        or off_x == off_y
        or (off_x & 1) != 0
        or (off_y & 1) != 0
    ):
        raise ValueError(
            f"ici_peer_offsets must be two distinct even values from (2, 4, 6), got {(off_x, off_y)}"
        )

    tp = padded_tokens(num_tokens)
    num_pairs = tp // 2
    rows = tp * heads
    half_d = head_dim // 2
    wire = jnp.bfloat16
    in_itemsize = jnp.dtype(out.dtype).itemsize

    scratch_shapes = [
        pltpu.VMEM((4, rows, head_dim), wire),  # d2d_send
        pltpu.VMEM((4, rows, head_dim), wire),  # d2d_recv
        pltpu.VMEM((2 * rows, half_d), wire),  # s2a_h0_send
        pltpu.VMEM((2 * rows, half_d), wire),  # s2a_h0_recv
        pltpu.VMEM((2 * rows, half_d), wire),  # s2a_h1_send
        pltpu.VMEM((2 * rows, half_d), wire),  # s2a_h1_recv
        pltpu.VMEM((rows, half_d), wire),  # s2b_h0_send
        pltpu.VMEM((rows, half_d), wire),  # s2b_h0_recv
        pltpu.VMEM((rows, half_d), wire),  # s2b_h1_send
        pltpu.VMEM((rows, half_d), wire),  # s2b_h1_recv
        pltpu.VMEM((rows, head_dim), jnp.float32),  # acc
        pltpu.SemaphoreType.DMA((4,)),
        pltpu.SemaphoreType.DMA((4,)),
        *(pltpu.SemaphoreType.DMA for _ in range(8)),
        pltpu.SemaphoreType.REGULAR,
    ]
    kernel = functools.partial(
        _fused_weight_hier_d2d_2d_butterfly_rs_kernel,
        num_tokens=num_tokens,
        heads=heads,
        head_dim=head_dim,
        half_d=half_d,
        rows=rows,
        num_pairs=num_pairs,
        off_x=off_x,
        off_y=off_y,
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, head_dim), wire),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_fused_rs_vmem_limit(
                num_tokens, heads_all, head_dim, in_itemsize
            ),
            disable_bounds_checks=True,
        ),
        name="fused_weight_hier_d2d_2d_butterfly_reduce_scatter_tp8",
    )(out, wt)


@functools.cache
def _get_mesh(world_size: int):
    import torch

    return torch.tpu.pallas.get_pallas_mesh(("model",), (world_size,))


def _resolve_tp8_ici_peer_offsets(mesh) -> tuple[int, int]:
    """Return the two 1-hop ICI XOR peer offsets in ``mesh`` index space."""
    try:
        from sglang_tpu.twoshot_all_reduce import (
            _resolve_tp8_ici_peer_offsets as _shared_resolver,
        )

        return _shared_resolver(mesh)
    except ImportError:
        pass
    devs = getattr(mesh, "devices", None)
    if devs is None:
        return DEFAULT_TP8_ICI_PEER_OFFSETS
    try:
        flat = list(devs.flat)
        if len(flat) != 8:
            return DEFAULT_TP8_ICI_PEER_OFFSETS
        dev_ids = [int(d.id) for d in flat]
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_TP8_ICI_PEER_OFFSETS
    coords_by_id: dict[int, tuple[int, ...]] = {}
    for d, did in zip(flat, dev_ids):
        raw_coords = getattr(d, "coords", None)
        if raw_coords:
            coords_by_id[did] = tuple(int(c) for c in raw_coords)
    if all(did in coords_by_id for did in dev_ids):
        coords = [coords_by_id[did] for did in dev_ids]
        if all(coords[r] == coords[r ^ 1] for r in range(8)):
            one_hop = [
                off
                for off in (2, 4, 6)
                if all(
                    sum(abs(a - b) for a, b in zip(coords[r], coords[r ^ off])) == 1
                    for r in range(8)
                )
            ]
            if len(one_hop) == 2:
                return (one_hop[0], one_hop[1])
    if dev_ids == [0, 1, 2, 3, 4, 5, 6, 7]:
        return (2, 4)
    return DEFAULT_TP8_ICI_PEER_OFFSETS


def _build_op(world_size: int) -> Callable:
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    if world_size != 8:
        raise ValueError(
            f"dcp_hier_reduce_scatter requires world_size=8, got {world_size}"
        )
    mesh = _get_mesh(world_size)
    ici_peer_offsets = _resolve_tp8_ici_peer_offsets(mesh)
    logger.info(
        "DCP8 fused-weight hierarchical D2D + 2D butterfly reduce-scatter 1-hop "
        "ICI XOR offsets: %s",
        ici_peer_offsets,
    )
    sharded = jax.shard_map(
        functools.partial(
            fused_weight_hier_reduce_scatter_tp8,
            world_size=world_size,
            ici_peer_offsets=ici_peer_offsets,
        ),
        mesh=mesh,
        in_specs=(P("model"), P("model")),
        out_specs=P("model"),
        check_vma=False,
    )

    def _wrapped(out: jax.Array, wt: jax.Array) -> jax.Array:
        return sharded(out, wt)

    return cpu_export_jax_op(
        f"sglang_tpu_pallas::dcp_fused_hier_reduce_scatter_tp{world_size}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P("model"), P("model")),
        output_partition_specs=(P("model"),),
    )


def get_dcp_hier_reduce_scatter_op(world_size: int = 8) -> Callable:
    """Return the pre-registered fused-weight TP8 hierarchical reduce-scatter op
    ``(out [T, H_all, D], wt [H_all, 128] f32) -> [round_up(T, 2) * hl, D] bf16``."""
    op = _OPS.get(world_size)
    if op is not None:
        return op
    with _OPS_LOCK:
        op = _OPS.get(world_size)
        if op is None:
            op = _build_op(world_size)
            _OPS[world_size] = op
    return op
