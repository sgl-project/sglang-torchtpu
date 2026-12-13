# SPDX-License-Identifier: Apache-2.0
"""Two-stage XOR=1 chipmate-bridge Pallas All-Gather for TPU7x sequence-parallel prefill.

On TPU7x `2x2x1` (4 chips on a 2x2 torus, 2 TensorCores per chip connected by a fast
intra-chip die-to-die bridge):
  - `id = 2 * chip + core_on_chip`, with `coords = [(chip & 1), (chip >> 1), 0]`.
  - `mate = me ^ 1` is the on-chip mate (D2D port).
  - `px = me ^ 2` is the 1-hop X-axis inter-chip neighbor.
  - `py = me ^ 4` is the 1-hop Y-axis inter-chip neighbor.
  - `pxy = me ^ 6` is the 2-hop XY-diagonal chip.

Supports two inter-chip schedules:
  1. `xy_torus=True` (default on TP=8 when `rows` splits evenly into 2 aligned halves):
     Dual-port 1-hop XY-torus + `XOR=1` D2D bridge! Half 0 routes X -> Y while Half 1
     routes Y -> X simultaneously (`1.5M` bytes per X/Y ICI port, `0` 2-hop diagonal
     contention!), forwarding arriving halves immediately over the `XOR=1` D2D bridge.
  2. `xy_torus=False`: 1-shot same-parity inter-chip (`me ^ 2, me ^ 4, me ^ 6`, `3M`
     inter-chip bytes vs `7M` = `-57.1%`) + pipelined `XOR=1` D2D bridge.

All remote copies stream HBM -> HBM (`0` bytes of VMEM scratch, `0` register spills) and
preserve every input bit (`0-ULP` lossless for BF16, FP32, FP8, and INT8).
"""

from __future__ import annotations

import functools


def _xor1_xy_torus_ag_kernel(
    x_hbm,
    out_hbm,
    local_sem,
    inter_send_sems,
    inter_recv_sems,
    d2d_send_sems,
    d2d_recv_sems,
    *,
    axis_name: str,
    half_rows: int,
    dst_row_offset: int = 0,
) -> None:
    """Dual-port 1-hop XY-torus + XOR=1 intra-chip D2D bridge for world_size=8."""
    for ph in emit_xor1_ag_phases(
        x_hbm,
        out_hbm,
        local_sem,
        inter_send_sems,
        inter_recv_sems,
        d2d_send_sems,
        d2d_recv_sems,
        axis_name=axis_name,
        tp_size=8,
        kind="xy",
        part_rows=(half_rows, half_rows),
        dst_row_offset=dst_row_offset,
    ):
        ph()


def _xyz_row_splits(rows: int, min_row_align: int) -> tuple[int, int, int]:
    """Balanced 3-way split of ``rows`` into ``min_row_align``-aligned positive chunks."""
    n_blocks = rows // min_row_align
    b0 = (n_blocks + 2) // 3
    b1 = (n_blocks + 1) // 3
    b2 = n_blocks // 3
    return b0 * min_row_align, b1 * min_row_align, b2 * min_row_align


def xor1_ag_min_row_align(item_bytes: int) -> int:
    """Minimum dim-0 row alignment matching TPU Mosaic 8/16/32x128 sublane packing."""
    return 8 * max(1, 4 // max(1, int(item_bytes)))


def xor1_ag_schedule_spec(
    tp_size: int, rows: int, item_bytes: int, *, xy_torus: bool = True
) -> tuple[str, tuple[int, ...], tuple[int, int, int, int, int]]:
    """Return ``(schedule_kind, part_rows, (local, inter_s, inter_r, d2d_s, d2d_r))``."""
    min_row_align = xor1_ag_min_row_align(item_bytes)
    if (
        xy_torus
        and tp_size == 8
        and (rows // 2) >= min_row_align
        and (rows % (2 * min_row_align) == 0)
    ):
        return "xy", (rows // 2, rows // 2), (1, 6, 6, 7, 7)
    if (
        xy_torus
        and tp_size == 16
        and rows >= 3 * min_row_align
        and (rows % min_row_align == 0)
    ):
        return "xyz", _xyz_row_splits(rows, min_row_align), (1, 9, 9, 10, 10)
    num_chips = tp_size // 2
    num_inter = num_chips - 1
    return "flat", (rows,), (1, num_inter, num_inter, num_chips, num_chips)


def emit_xor1_ag_phases(
    x_hbm,
    out_hbm,
    local_sem,
    inter_send_sems,
    inter_recv_sems,
    d2d_send_sems,
    d2d_recv_sems,
    *,
    axis_name: str,
    tp_size: int,
    kind: str,
    part_rows: tuple[int, ...],
    dst_row_offset: int = 0,
):
    """Return zero-arg phase callables so standalone or fused Pallas kernels share one schedule.

    Each returned callable lazily creates its descriptors when invoked so phases can be placed
    in separate ``@pl.when`` blocks across grid steps (overlapped with compute).
    """
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    x_rows = int(x_hbm.shape[1])
    full_buf = dst_row_offset == 0 and int(out_hbm.shape[1]) == x_rows

    def _out_full(rank_idx):
        if full_buf:
            return out_hbm.at[pl.ds(rank_idx, 1)]
        return out_hbm.at[pl.ds(rank_idx, 1), pl.ds(dst_row_offset, x_rows), :]

    def _me_and_mate():
        me = lax.axis_index(axis_name).astype(jnp.int32)
        mate = lax.bitwise_xor(me, jnp.int32(1))
        return me, mate

    def _copy_self_and_own(me, mate):
        b = pltpu.get_barrier_semaphore()
        if kind == "xyz" and tp_size == 16:
            for _bm in (1, 2, 4, 8):
                pl.semaphore_signal(
                    b,
                    1,
                    device_id={axis_name: lax.bitwise_xor(me, jnp.int32(_bm))},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(b, 4)
        elif kind == "xy" and tp_size == 8:
            for _bm in (1, 2, 4):
                pl.semaphore_signal(
                    b,
                    1,
                    device_id={axis_name: lax.bitwise_xor(me, jnp.int32(_bm))},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(b, 3)
        elif kind == "flat" and ((tp_size // 2) & ((tp_size // 2) - 1)) == 0:
            _n_ch = tp_size // 2
            _bar_masks = (1,) + tuple((k + 1) * 2 for k in range(_n_ch - 1))
            for _bm in _bar_masks:
                pl.semaphore_signal(
                    b,
                    1,
                    device_id={axis_name: lax.bitwise_xor(me, jnp.int32(_bm))},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(b, _n_ch)
        else:
            for off in range(1, tp_size):
                pl.semaphore_signal(
                    b,
                    1,
                    device_id={axis_name: lax.rem(me + off, tp_size)},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(b, tp_size - 1)
        dst_me = _out_full(me)
        pltpu.make_async_copy(
            src_ref=x_hbm,
            dst_ref=dst_me,
            sem=local_sem.at[0],
        ).start()
        pltpu.make_async_remote_copy(
            src_ref=x_hbm,
            dst_ref=dst_me,
            send_sem=d2d_send_sems.at[0],
            recv_sem=d2d_recv_sems.at[0],
            device_id={axis_name: mate},
            device_id_type=pl.DeviceIdType.MESH,
        ).start()

    def _wait_self_and_own(me, mate):
        dst_me = _out_full(me)
        pltpu.make_async_copy(
            src_ref=x_hbm,
            dst_ref=dst_me,
            sem=local_sem.at[0],
        ).wait()
        c_own = pltpu.make_async_remote_copy(
            src_ref=x_hbm,
            dst_ref=dst_me,
            send_sem=d2d_send_sems.at[0],
            recv_sem=d2d_recv_sems.at[0],
            device_id={axis_name: mate},
            device_id_type=pl.DeviceIdType.MESH,
        )
        c_own.wait_send()
        c_own.wait_recv()

    def _slice_inter(sem_idx: int, me, owner_rank, p_span: tuple[int, int], dst_peer):
        p_off, p_len = p_span
        src_sl = pl.ds(p_off, p_len)
        dst_sl = src_sl if full_buf else pl.ds(dst_row_offset + p_off, p_len)
        src = (
            x_hbm.at[:, src_sl, :]
            if owner_rank is None
            else out_hbm.at[pl.ds(owner_rank, 1), dst_sl, :]
        )
        dst_slot = me if owner_rank is None else owner_rank
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=out_hbm.at[pl.ds(dst_slot, 1), dst_sl, :],
            send_sem=inter_send_sems.at[sem_idx],
            recv_sem=inter_recv_sems.at[sem_idx],
            device_id={axis_name: dst_peer},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _slice_d2d(sem_idx: int, mate, owner_rank, p_span: tuple[int, int]):
        p_off, p_len = p_span
        dst_sl = pl.ds(p_off, p_len) if full_buf else pl.ds(dst_row_offset + p_off, p_len)
        ref = out_hbm.at[pl.ds(owner_rank, 1), dst_sl, :]
        return pltpu.make_async_remote_copy(
            src_ref=ref,
            dst_ref=ref,
            send_sem=d2d_send_sems.at[sem_idx],
            recv_sem=d2d_recv_sems.at[sem_idx],
            device_id={axis_name: mate},
            device_id_type=pl.DeviceIdType.MESH,
        )

    if kind == "xy":
        h = part_rows[0]
        h0, h1 = (0, h), (h, h)

        def _xy_peers():
            me, mate = _me_and_mate()
            return (
                me,
                mate,
                lax.bitwise_xor(me, jnp.int32(2)),
                lax.bitwise_xor(me, jnp.int32(4)),
                lax.bitwise_xor(me, jnp.int32(6)),
            )

        def _xy_s1_ops(me, px, py):
            return (
                _slice_inter(0, me, None, h0, px),
                _slice_inter(1, me, None, h1, py),
            )

        def _xy_s2_inter(me, px, py):
            return (
                _slice_inter(2, me, None, h0, py),
                _slice_inter(3, me, px, h0, py),
                _slice_inter(4, me, None, h1, px),
                _slice_inter(5, me, py, h1, px),
            )

        def _xy_s2_none(me, px, py):
            return (
                _slice_inter(2, me, None, h0, py),
                _slice_inter(4, me, None, h1, px),
            )

        def _xy_s2_fwd(me, px, py):
            return (
                _slice_inter(3, me, px, h0, py),
                _slice_inter(5, me, py, h1, px),
            )

        def _xy_s1_d2d(mate, px, py):
            return (
                _slice_d2d(1, mate, px, h0),
                _slice_d2d(2, mate, py, h1),
            )

        def _xy_s3_ops(mate, px, py, pxy):
            return tuple(
                _slice_d2d(3 + idx, mate, peer_s, h_sl)
                for idx, (peer_s, h_sl) in enumerate(
                    ((py, h0), (pxy, h0), (px, h1), (pxy, h1))
                )
            )

        def _xy_p1():
            me, mate, px, py, _ = _xy_peers()
            _copy_self_and_own(me, mate)
            for c in (*_xy_s1_ops(me, px, py), *_xy_s2_none(me, px, py)):
                c.start()

        def _xy_p2():
            me, mate, px, py, _ = _xy_peers()
            s1 = _xy_s1_ops(me, px, py)
            s2_f = _xy_s2_fwd(me, px, py)
            d1 = _xy_s1_d2d(mate, px, py)
            for idx in range(2):
                s1[idx].wait_recv()
                s2_f[idx].start()
                d1[idx].start()

        def _xy_p3():
            me, mate, px, py, pxy = _xy_peers()
            s2 = _xy_s2_inter(me, px, py)
            s3 = _xy_s3_ops(mate, px, py, pxy)
            # Start direct-peer D2D (s3[0], s3[2]) immediately underneath forwarded Stage-2 ICI (s2[1], s2[3]).
            for idx in (0, 2, 1, 3):
                s2[idx].wait_recv()
                s3[idx].start()

        def _xy_drain():
            me, mate, px, py, pxy = _xy_peers()
            _wait_self_and_own(me, mate)
            for c in (*_xy_s1_ops(me, px, py), *_xy_s2_inter(me, px, py)):
                c.wait_send()
            for cd in (*_xy_s1_d2d(mate, px, py), *_xy_s3_ops(mate, px, py, pxy)):
                cd.wait_send()
                cd.wait_recv()

        return (_xy_p1, _xy_p2, _xy_p3, _xy_drain)

    if kind == "xyz":
        r0, r1, r2 = part_rows
        parts = ((0, r0), (r0, r1), (r0 + r1, r2))
        pipe_xyz = int(inter_send_sems.shape[0]) >= 21

        def _xyz_peers():
            me, mate = _me_and_mate()
            return (
                me,
                mate,
                lax.bitwise_xor(me, jnp.int32(2)),
                lax.bitwise_xor(me, jnp.int32(4)),
                lax.bitwise_xor(me, jnp.int32(8)),
                lax.bitwise_xor(me, jnp.int32(6)),
                lax.bitwise_xor(me, jnp.int32(10)),
                lax.bitwise_xor(me, jnp.int32(12)),
                lax.bitwise_xor(me, jnp.int32(14)),
            )

        def _xyz_s1_ops(me, px, py, pz):
            return (
                _slice_inter(0, me, None, parts[0], px),
                _slice_inter(1, me, None, parts[1], py),
                _slice_inter(2, me, None, parts[2], pz),
            )

        def _xyz_s2_inter(me, px, py, pz):
            inter = []
            sem_i = 3
            for slab_idx, (h_sl, dst_peer, owners) in enumerate(
                (
                    (parts[0], py, (None, px)),
                    (parts[1], pz, (None, py)),
                    (parts[2], px, (None, pz)),
                )
            ):
                for owner in owners:
                    inter.append(_slice_inter(sem_i if pipe_xyz else (3 + slab_idx), me, owner, h_sl, dst_peer))
                    sem_i += 1
            return tuple(inter)

        def _xyz_s1_d2d(mate, px, py, pz):
            return tuple(
                _slice_d2d(1 + idx, mate, peer, parts[idx])
                for idx, peer in enumerate((px, py, pz))
            )

        def _xyz_s3_specs(me, px, py, pz, pxy, pxz, pyz, pxyz):
            return (
                (9, None, parts[0], pz, pz),
                (10, py, parts[0], pz, pyz),
                (11, px, parts[0], pz, pxz),
                (12, pxy, parts[0], pz, pxyz),
                (13, None, parts[1], px, px),
                (14, pz, parts[1], px, pxz),
                (15, py, parts[1], px, pxy),
                (16, pyz, parts[1], px, pxyz),
                (17, None, parts[2], py, py),
                (18, px, parts[2], py, pxy),
                (19, pz, parts[2], py, pyz),
                (20, pxz, parts[2], py, pxyz),
            )

        def _xyz_s3_inter(me, px, py, pz, pxy, pxz, pyz, pxyz=None):
            if pipe_xyz:
                return tuple(
                    _slice_inter(si, me, ow, sl, dst)
                    for si, ow, sl, dst, _ in _xyz_s3_specs(me, px, py, pz, pxy, pxz, pyz, pxyz)
                )
            inter = []
            for sem_i, (h_sl, dst_peer, owners) in enumerate(
                (
                    (parts[0], pz, (None, px, py, pxy)),
                    (parts[1], px, (None, py, pz, pyz)),
                    (parts[2], py, (None, pz, px, pxz)),
                ),
                start=6,
            ):
                for owner in owners:
                    inter.append(_slice_inter(sem_i, me, owner, h_sl, dst_peer))
            return tuple(inter)

        def _xyz_s2_d2d(mate, px, py, pz, pxy, pxz, pyz):
            return tuple(
                _slice_d2d(4 + idx, mate, peer, parts[idx])
                for idx, peers in enumerate(((py, pxy), (pz, pyz), (px, pxz)))
                for peer in peers
            )

        def _xyz_s4_ops(mate, px, py, pz, pxy, pxz, pyz, pxyz):
            return tuple(
                _slice_d2d(7 + idx, mate, peer, parts[idx])
                for idx, peers in enumerate(
                    (
                        (pz, pxz, pyz, pxyz),
                        (px, pxy, pxz, pxyz),
                        (py, pyz, pxy, pxyz),
                    )
                )
                for peer in peers
            )

        def _xyz_s2_one(me, px, py, pz, idx):
            slab_idx, ow_idx = divmod(idx, 2)
            h_sl, dst_peer, owners = (
                (parts[0], py, (None, px)),
                (parts[1], pz, (None, py)),
                (parts[2], px, (None, pz)),
            )[slab_idx]
            sem_i = (3 + idx) if pipe_xyz else (3 + slab_idx)
            return _slice_inter(sem_i, me, owners[ow_idx], h_sl, dst_peer)

        def _xyz_s3_one(me, px, py, pz, pxy, pxz, pyz, pxyz, idx):
            si, ow, sl, dst, _ = _xyz_s3_specs(me, px, py, pz, pxy, pxz, pyz, pxyz)[idx]
            return _slice_inter(si, me, ow, sl, dst)

        def _xyz_s1_one(me, px, py, pz, slab_idx):
            dst = (px, py, pz)[slab_idx]
            return _slice_inter(slab_idx, me, None, parts[slab_idx], dst)

        def _xyz_d1_one(mate, px, py, pz, slab_idx):
            return _slice_d2d(1 + slab_idx, mate, (px, py, pz)[slab_idx], parts[slab_idx])

        def _xyz_d2_one(mate, px, py, pz, pxy, pxz, pyz, idx):
            slab_idx, p_idx = divmod(idx, 2)
            peer = ((py, pxy), (pz, pyz), (px, pxz))[slab_idx][p_idx]
            return _slice_d2d(4 + slab_idx, mate, peer, parts[slab_idx])

        def _xyz_p1():
            me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
            _copy_self_and_own(me, mate)
            for c in _xyz_s1_ops(me, px, py, pz):
                c.start()
            if pipe_xyz:
                # Eagerly start local (None-owner) Stage-2 & Stage-3 sends at t=0.
                for idx in (0, 2, 4):
                    _xyz_s2_one(me, px, py, pz, idx).start()
                for idx in (0, 4, 8):
                    _xyz_s3_one(me, px, py, pz, pxy, pxz, pyz, pxyz, idx).start()

        def _xyz_p2():
            me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
            if pipe_xyz:
                # Per-slab forwarding with zero cross-axis wait: s1[i] unlocks s2_fwd[i], s3_w2[i], d1[i].
                for slab_idx in range(3):
                    _xyz_s1_one(me, px, py, pz, slab_idx).wait_recv()
                    _xyz_s2_one(me, px, py, pz, slab_idx * 2 + 1).start()
                    _xyz_s3_one(me, px, py, pz, pxy, pxz, pyz, pxyz, slab_idx * 4 + 2).start()
                    _xyz_d1_one(mate, px, py, pz, slab_idx).start()
                return
            for c in _xyz_s1_ops(me, px, py, pz):
                c.wait_recv()
            for c in (*_xyz_s2_inter(me, px, py, pz), *_xyz_s1_d2d(mate, px, py, pz)):
                c.start()

        def _xyz_p3():
            me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
            if pipe_xyz:
                for slab_idx in range(3):
                    _xyz_s2_one(me, px, py, pz, slab_idx * 2).wait_recv()
                    _xyz_s3_one(me, px, py, pz, pxy, pxz, pyz, pxyz, slab_idx * 4 + 1).start()
                    _xyz_d2_one(mate, px, py, pz, pxy, pxz, pyz, slab_idx * 2).start()
                for slab_idx in range(3):
                    _xyz_s2_one(me, px, py, pz, slab_idx * 2 + 1).wait_recv()
                    _xyz_s3_one(me, px, py, pz, pxy, pxz, pyz, pxyz, slab_idx * 4 + 3).start()
                    _xyz_d2_one(mate, px, py, pz, pxy, pxz, pyz, slab_idx * 2 + 1).start()
                return
            for c in _xyz_s2_inter(me, px, py, pz):
                c.wait_recv()
            for c in (
                *_xyz_s3_inter(me, px, py, pz, pxy, pxz, pyz, pxyz),
                *_xyz_s2_d2d(mate, px, py, pz, pxy, pxz, pyz),
            ):
                c.start()

        def _xyz_p4():
            me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
            if pipe_xyz:
                specs = _xyz_s3_specs(me, px, py, pz, pxy, pxz, pyz, pxyz)
                s3_ops = _xyz_s3_inter(me, px, py, pz, pxy, pxz, pyz, pxyz)
                # Forward each Stage-3 wave over D2D immediately so 75% of Stage-4 D2D hides under Stage-3 ICI.
                for w_idx in range(4):
                    for slab_idx in range(3):
                        idx = slab_idx * 4 + w_idx
                        s3_ops[idx].wait_recv()
                        src_ow = specs[idx][4]
                        _slice_d2d(7 + slab_idx, mate, src_ow, parts[slab_idx]).start()
                return
            for c in _xyz_s3_inter(me, px, py, pz, pxy, pxz, pyz):
                c.wait_recv()
            for cd in _xyz_s4_ops(mate, px, py, pz, pxy, pxz, pyz, pxyz):
                cd.start()

        def _xyz_drain():
            me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
            _wait_self_and_own(me, mate)
            for c in (
                *_xyz_s1_ops(me, px, py, pz),
                *_xyz_s2_inter(me, px, py, pz),
                *_xyz_s3_inter(me, px, py, pz, pxy, pxz, pyz, pxyz),
            ):
                c.wait_send()
            for cd in (
                *_xyz_s1_d2d(mate, px, py, pz),
                *_xyz_s2_d2d(mate, px, py, pz, pxy, pxz, pyz),
                *_xyz_s4_ops(mate, px, py, pz, pxy, pxz, pyz, pxyz),
            ):
                cd.wait_send()
                cd.wait_recv()

        return (_xyz_p1, _xyz_p2, _xyz_p3, _xyz_p4, _xyz_drain)

    num_chips = tp_size // 2
    num_inter = num_chips - 1
    use_xor_masks = (num_chips & (num_chips - 1)) == 0

    def _flat_inter(me):
        inter = []
        dst_me = _out_full(me)
        for k in range(num_inter):
            if use_xor_masks:
                dst_peer = lax.bitwise_xor(me, jnp.int32((k + 1) * 2))
            else:
                step = (k + 1) * 2
                dst_peer = lax.rem(me + step, tp_size)
            inter.append(
                pltpu.make_async_remote_copy(
                    src_ref=x_hbm,
                    dst_ref=dst_me,
                    send_sem=inter_send_sems.at[k],
                    recv_sem=inter_recv_sems.at[k],
                    device_id={axis_name: dst_peer},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            )
        return tuple(inter)

    def _flat_d2d(me, mate):
        d2d = []
        for k in range(num_inter):
            if use_xor_masks:
                src_peer = lax.bitwise_xor(me, jnp.int32((k + 1) * 2))
            else:
                step = (k + 1) * 2
                src_peer = lax.rem(me + tp_size - step, tp_size)
            peer_ref = _out_full(src_peer)
            d2d.append(
                pltpu.make_async_remote_copy(
                    src_ref=peer_ref,
                    dst_ref=peer_ref,
                    send_sem=d2d_send_sems.at[k + 1],
                    recv_sem=d2d_recv_sems.at[k + 1],
                    device_id={axis_name: mate},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            )
        return tuple(d2d)

    def _flat_p1():
        me, mate = _me_and_mate()
        _copy_self_and_own(me, mate)
        for c in _flat_inter(me):
            c.start()

    def _flat_p2():
        me, mate = _me_and_mate()
        for c in _flat_inter(me):
            c.wait_recv()
        for cd in _flat_d2d(me, mate):
            cd.start()

    def _flat_drain():
        me, mate = _me_and_mate()
        _wait_self_and_own(me, mate)
        for c in _flat_inter(me):
            c.wait_send()
        for cd in _flat_d2d(me, mate):
            cd.wait_send()
            cd.wait_recv()

    return (_flat_p1, _flat_p2, _flat_drain)


def _xor1_xyz_torus_ag_kernel(
    x_hbm,
    out_hbm,
    local_sem,
    inter_send_sems,
    inter_recv_sems,
    d2d_send_sems,
    d2d_recv_sems,
    *,
    axis_name: str,
    r0: int,
    r1: int,
    r2: int,
    dst_row_offset: int = 0,
) -> None:
    """Tri-port 1-hop XYZ-torus + XOR=1 intra-chip D2D bridge for world_size=16 (2x2x2)."""
    for ph in emit_xor1_ag_phases(
        x_hbm,
        out_hbm,
        local_sem,
        inter_send_sems,
        inter_recv_sems,
        d2d_send_sems,
        d2d_recv_sems,
        axis_name=axis_name,
        tp_size=16,
        kind="xyz",
        part_rows=(r0, r1, r2),
        dst_row_offset=dst_row_offset,
    ):
        ph()


def _xor1_bridge_ag_kernel(
    x_hbm,
    out_hbm,
    local_sem,
    inter_send_sems,
    inter_recv_sems,
    d2d_send_sems,
    d2d_recv_sems,
    *,
    axis_name: str,
    world_size: int,
    pipelined: bool,
    dst_row_offset: int = 0,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    me = lax.axis_index(axis_name).astype(jnp.int32)
    mate = lax.bitwise_xor(me, jnp.int32(1))
    num_chips = world_size // 2
    num_inter = num_chips - 1
    x_rows = int(x_hbm.shape[1])
    full_buf = dst_row_offset == 0 and int(out_hbm.shape[1]) == x_rows

    def _out_slot(rank_idx):
        if full_buf:
            return out_hbm.at[pl.ds(rank_idx, 1)]
        return out_hbm.at[pl.ds(rank_idx, 1), pl.ds(dst_row_offset, x_rows), :]

    use_xor_masks = (num_chips & (num_chips - 1)) == 0
    _xor_masks = (2, 4, 8, 6, 10, 12, 14) if world_size == 16 else tuple((kk + 1) * 2 for kk in range(num_inter))
    dst_me = _out_slot(me)
    c_self = pltpu.make_async_copy(
        src_ref=x_hbm,
        dst_ref=dst_me,
        sem=local_sem.at[0],
    )
    c_self.start()
    barrier = pltpu.get_barrier_semaphore()
    if use_xor_masks:
        for _bm in (1, *_xor_masks):
            pl.semaphore_signal(
                barrier,
                1,
                device_id={axis_name: lax.bitwise_xor(me, jnp.int32(_bm))},
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, num_chips)
    else:
        for offset in range(1, world_size):
            pl.semaphore_signal(
                barrier,
                1,
                device_id={axis_name: lax.rem(me + offset, world_size)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, world_size - 1)

    c_d2d_own = pltpu.make_async_remote_copy(
        src_ref=x_hbm,
        dst_ref=dst_me,
        send_sem=d2d_send_sems.at[0],
        recv_sem=d2d_recv_sems.at[0],
        device_id={axis_name: mate},
        device_id_type=pl.DeviceIdType.MESH,
    )
    c_d2d_own.start()

    c_inter = []
    src_peers = []
    for k in range(num_inter):
        if use_xor_masks:
            mask = _xor_masks[k]
            dst_peer = lax.bitwise_xor(me, jnp.int32(mask))
            src_peer = dst_peer
        else:
            step = (k + 1) * 2
            dst_peer = lax.rem(me + step, world_size)
            src_peer = lax.rem(me + world_size - step, world_size)
        src_peers.append(src_peer)
        cp = pltpu.make_async_remote_copy(
            src_ref=x_hbm,
            dst_ref=dst_me,
            send_sem=inter_send_sems.at[k],
            recv_sem=inter_recv_sems.at[k],
            device_id={axis_name: dst_peer},
            device_id_type=pl.DeviceIdType.MESH,
        )
        cp.start()
        c_inter.append(cp)

    c_d2d_fwd = []
    if pipelined:
        for k in range(num_inter):
            c_inter[k].wait_recv()
            sp_ref = _out_slot(src_peers[k])
            cf = pltpu.make_async_remote_copy(
                src_ref=sp_ref,
                dst_ref=sp_ref,
                send_sem=d2d_send_sems.at[k + 1],
                recv_sem=d2d_recv_sems.at[k + 1],
                device_id={axis_name: mate},
                device_id_type=pl.DeviceIdType.MESH,
            )
            cf.start()
            c_d2d_fwd.append(cf)
    else:
        for k in range(num_inter):
            c_inter[k].wait_recv()
        for k in range(num_inter):
            sp_ref = _out_slot(src_peers[k])
            cf = pltpu.make_async_remote_copy(
                src_ref=sp_ref,
                dst_ref=sp_ref,
                send_sem=d2d_send_sems.at[k + 1],
                recv_sem=d2d_recv_sems.at[k + 1],
                device_id={axis_name: mate},
                device_id_type=pl.DeviceIdType.MESH,
            )
            cf.start()
            c_d2d_fwd.append(cf)

    c_self.wait()
    c_d2d_own.wait_send()
    c_d2d_own.wait_recv()
    for k in range(num_inter):
        c_inter[k].wait_send()
    for cf in c_d2d_fwd:
        cf.wait_send()
        cf.wait_recv()


def _wrap_aliased_ag_kernel(inner_kernel):
    """Adapt a 7-ref AG kernel to accept ``(x_hbm, _dst_in_hbm, out_hbm, *sems)``."""

    def _wrapped(x_hbm, _dst_in_hbm, out_hbm, *sems):
        return inner_kernel(x_hbm, out_hbm, *sems)

    return _wrapped


def _ag_1stage_direct_u8(
    x,
    axis_name: str = "model",
    *,
    collective_id: int = 29,
    src_vmem: bool = False,
):
    """1-stage direct peer All-Gather for small uint8 top-k buffers with pre-barrier c_self."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tp_size = int(lax.axis_size(axis_name))
    orig_shape = x.shape
    rows = int(orig_shape[0])
    cols = 1
    for d in orig_shape[1:]:
        cols *= int(d)
    x_3d = x.reshape(1, rows, cols)
    if tp_size == 16:
        xor_order = (14, 15, 6, 7, 10, 11, 12, 13, 2, 3, 4, 5, 8, 9, 1)
    elif tp_size == 8:
        xor_order = (6, 7, 2, 3, 4, 5, 1)
    else:
        xor_order = tuple(range(1, tp_size))
    n_peers = tp_size - 1
    in_mem = pltpu.VMEM if src_vmem else pltpu.HBM

    def _kern(x_ref, out_ref, local_sem, send_sems, recv_sems):
        me = lax.axis_index(axis_name).astype(jnp.int32)
        dst_me = out_ref.at[pl.ds(me, 1)]
        c_self = pltpu.make_async_copy(
            src_ref=x_ref,
            dst_ref=dst_me,
            sem=local_sem.at[0],
        )
        c_self.start()

        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, tp_size):
            pl.semaphore_signal(
                barrier,
                1,
                device_id={axis_name: lax.rem(me + off, tp_size)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, tp_size - 1)

        copies = []
        for idx, msk in enumerate(xor_order):
            peer = lax.bitwise_xor(me, jnp.int32(msk))
            cp = pltpu.make_async_remote_copy(
                src_ref=x_ref,
                dst_ref=dst_me,
                send_sem=send_sems.at[idx],
                recv_sem=recv_sems.at[idx],
                device_id={axis_name: peer},
                device_id_type=pl.DeviceIdType.MESH,
            )
            cp.start()
            copies.append(cp)

        c_self.wait()
        for cp in copies:
            cp.wait_send()
            cp.wait_recv()

    out = pl.pallas_call(
        _kern,
        out_shape=jax.ShapeDtypeStruct((tp_size, rows, cols), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=in_mem),),
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((n_peers,)),
                pltpu.SemaphoreType.DMA((n_peers,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        name=(
            f"ag_1stage_{'vh' if src_vmem else 'hh'}_tp{tp_size}_"
            f"{rows}x{cols}_{jnp.dtype(x.dtype).name}"
        ),
    )(x_3d)
    return out.reshape(tp_size, *orig_shape)


def xor1_bridge_all_gather(
    x,
    axis_name: str = "model",
    *,
    axis: int = 0,
    tiled: bool = False,
    pipelined: bool = True,
    xy_torus: bool | None = None,
    collective_id: int = 13,
    dst_hbm=None,
    dst_row_offset: int = 0,
):
    """2-stage XOR=1 chipmate-bridge All-Gather matching ``lax.all_gather`` semantics.

    When ``dst_hbm`` is provided (``tiled=False``), remote DMAs write directly into
    ``dst_hbm[:, dst_row_offset:dst_row_offset + x.shape[0], ...]`` via ``input_output_aliases``
    with zero VMEM scratch and zero intermediate ``dynamic_update_slice`` HBM copies.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.envs import envs

    tp_size = int(lax.axis_size(axis_name))

    if dst_hbm is not None:
        if tiled:
            raise ValueError("xor1_bridge_all_gather with dst_hbm requires tiled=False")
        if axis != 0 or x.ndim < 2:
            raise ValueError(
                f"xor1_bridge_all_gather with dst_hbm requires axis=0 and x.ndim>=2, got axis={axis}, shape={x.shape}"
            )
        rows = int(x.shape[0])
        if (
            dst_hbm.dtype != x.dtype
            or dst_hbm.ndim != x.ndim + 1
            or int(dst_hbm.shape[0]) != tp_size
            or tuple(map(int, dst_hbm.shape[2:])) != tuple(map(int, x.shape[1:]))
        ):
            raise ValueError(
                f"dst_hbm mismatch: expected ({tp_size}, >= {rows}, {x.shape[1:]}) {x.dtype}, "
                f"got {dst_hbm.shape} {dst_hbm.dtype}"
            )
        tot_rows = int(dst_hbm.shape[1])
        row_off = int(dst_row_offset)
        if row_off < 0 or row_off + rows > tot_rows:
            raise ValueError(
                f"dst_row_offset={row_off} + rows={rows} out of bounds for dst_hbm.shape[1]={tot_rows}"
            )
    else:
        row_off = 0
        tot_rows = 0

    if axis != 0 or tp_size < 4 or (tp_size % 2) != 0 or x.ndim < 2:
        ag = lax.all_gather(x, axis_name, axis=axis, tiled=tiled)
        if dst_hbm is not None:
            return lax.dynamic_update_slice(dst_hbm, ag, (0, row_off, *((0,) * (x.ndim - 1))))
        return ag

    orig_shape = x.shape
    rows = int(orig_shape[0])
    cols = 1
    for d in orig_shape[1:]:
        cols *= int(d)

    item_bytes = jax.dtypes.itemsize_bits(x.dtype) // 8
    min_row_align = xor1_ag_min_row_align(item_bytes)
    if rows % min_row_align != 0 or cols % 128 != 0 or (row_off % min_row_align) != 0:
        ag = lax.all_gather(x, axis_name, axis=axis, tiled=tiled)
        if dst_hbm is not None:
            return lax.dynamic_update_slice(dst_hbm, ag, (0, row_off, *((0,) * (x.ndim - 1))))
        return ag

    if (
        dst_hbm is None
        and not tiled
        and jnp.dtype(x.dtype) == jnp.uint8
        and (
            (tp_size == 16 and rows in (32, 64, 96, 128))
            or (tp_size == 8 and rows in (64, 256))
            or (
                cols <= 128
                and (
                    (tp_size == 16 and rows in (192, 256))
                    or (tp_size == 8 and rows in (32, 96, 128, 192))
                )
            )
        )
    ):
        return _ag_1stage_direct_u8(
            x,
            axis_name=axis_name,
            collective_id=collective_id,
            src_vmem=((tp_size == 8 and rows == 256)),
        )

    if xy_torus is None:
        # Enable dual-port 1-hop XY-torus automatically when XOR1_BRIDGE_AG >= 3 or by default on >=128-row TP=8 shards
        xy_torus = envs.SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG.get() >= 3

    x_3d = x.reshape(1, rows, cols)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    use_dst_alias = dst_hbm is not None
    call_inputs = (x_3d, dst_hbm.reshape(tp_size, tot_rows, cols)) if use_dst_alias else (x_3d,)
    in_specs = (hbm_spec, hbm_spec) if use_dst_alias else (hbm_spec,)
    out_3d_shape = (tp_size, tot_rows if use_dst_alias else rows, cols)
    call_extra = {"input_output_aliases": {1: 0}} if use_dst_alias else {}
    zc_sfx = f"_zc{row_off}" if use_dst_alias else ""

    if xy_torus and tp_size == 8 and (rows // 2) >= min_row_align and (rows % (2 * min_row_align) == 0):
        kernel = functools.partial(
            _xor1_xy_torus_ag_kernel,
            axis_name=axis_name,
            half_rows=rows // 2,
            dst_row_offset=row_off,
        )
        out_3d = pl.pallas_call(
            _wrap_aliased_ag_kernel(kernel) if use_dst_alias else kernel,
            out_shape=jax.ShapeDtypeStruct(out_3d_shape, x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(1,),
                in_specs=in_specs,
                out_specs=hbm_spec,
                scratch_shapes=(
                    pltpu.SemaphoreType.DMA((1,)),
                    pltpu.SemaphoreType.DMA((6,)),
                    pltpu.SemaphoreType.DMA((6,)),
                    pltpu.SemaphoreType.DMA((7,)),
                    pltpu.SemaphoreType.DMA((7,)),
                ),
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=collective_id,
                disable_bounds_checks=True,
            ),
            name=f"xor1_xytorus_ag_tp{tp_size}_{rows}x{cols}_{jnp.dtype(x.dtype).name}{zc_sfx}",
            **call_extra,
        )(*call_inputs)
    elif xy_torus and tp_size == 16 and rows >= 3 * min_row_align:
        r0, r1, r2 = _xyz_row_splits(rows, min_row_align)
        kernel = functools.partial(
            _xor1_xyz_torus_ag_kernel,
            axis_name=axis_name,
            r0=r0,
            r1=r1,
            r2=r2,
            dst_row_offset=row_off,
        )
        out_3d = pl.pallas_call(
            _wrap_aliased_ag_kernel(kernel) if use_dst_alias else kernel,
            out_shape=jax.ShapeDtypeStruct(out_3d_shape, x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(1,),
                in_specs=in_specs,
                out_specs=hbm_spec,
                scratch_shapes=(
                    pltpu.SemaphoreType.DMA((1,)),
                    pltpu.SemaphoreType.DMA((21,)),
                    pltpu.SemaphoreType.DMA((21,)),
                    pltpu.SemaphoreType.DMA((10,)),
                    pltpu.SemaphoreType.DMA((10,)),
                ),
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=collective_id,
                disable_bounds_checks=True,
            ),
            name=f"xor1_xyztorus_ag_tp{tp_size}_{rows}x{cols}_{jnp.dtype(x.dtype).name}{zc_sfx}",
            **call_extra,
        )(*call_inputs)
    else:
        num_chips = tp_size // 2
        num_inter = num_chips - 1
        kernel = functools.partial(
            _xor1_bridge_ag_kernel,
            axis_name=axis_name,
            world_size=tp_size,
            pipelined=pipelined,
            dst_row_offset=row_off,
        )
        out_3d = pl.pallas_call(
            _wrap_aliased_ag_kernel(kernel) if use_dst_alias else kernel,
            out_shape=jax.ShapeDtypeStruct(out_3d_shape, x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(1,),
                in_specs=in_specs,
                out_specs=hbm_spec,
                scratch_shapes=(
                    pltpu.SemaphoreType.DMA((1,)),
                    pltpu.SemaphoreType.DMA((num_inter,)),
                    pltpu.SemaphoreType.DMA((num_inter,)),
                    pltpu.SemaphoreType.DMA((num_chips,)),
                    pltpu.SemaphoreType.DMA((num_chips,)),
                ),
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=collective_id,
                disable_bounds_checks=True,
            ),
            name=f"xor1_bridge_ag_tp{tp_size}_{'pipe' if pipelined else '2ph'}_{rows}x{cols}_{jnp.dtype(x.dtype).name}{zc_sfx}",
            **call_extra,
        )(*call_inputs)

    if use_dst_alias:
        return out_3d.reshape(dst_hbm.shape)
    if tiled:
        return out_3d.reshape(tp_size * rows, *orig_shape[1:])
    return out_3d.reshape(tp_size, *orig_shape)


def _bitonic_stage_128_lanes(v_list, k: int, dir_asc_rows, *, lane_masks, lane_xors=None):
    """Apply intra-row (128-lane) bitonic compare-swap stages `min(k, 6) .. 0`."""
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    if lane_xors is None:
        _l = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        lane_xors = tuple(lax.bitwise_xor(_l, jnp.int32(1 << b)) for b in range(6))

    for j in range(min(k, 6), -1, -1):
        sh = 1 << j
        is_hi = lane_masks[j]
        out = []
        for idx_v, v in enumerate(v_list):
            if k <= 5:
                wb = ~lane_masks[k + 1]
                wa = wb if dir_asc_rows[idx_v] else ~wb
            else:
                wa = dir_asc_rows[idx_v]
            pm = is_hi ^ wa
            if sh == 64:
                p = pltpu.roll(v, 64, axis=1)
            else:
                p = jnp.where(
                    is_hi,
                    pltpu.roll(v, sh, axis=1),
                    pltpu.roll(v, 128 - sh, axis=1),
                )
            out.append(jnp.where(pm, jnp.minimum(v, p), jnp.maximum(v, p)))
        v_list = out
    return v_list


def _bitonic_n_tiles(
    tiles,
    n_tiles: int,
    asc: bool,
    *,
    start_k: int = 0,
    end_k: int | None = None,
):
    """Bitonic sort/merge over power-of-2 `n_tiles` (`2`, `4`, `8`, or `16`) `(8, 128)` VREG tiles."""
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    if end_k is None:
        end_k = 10 + (n_tiles.bit_length() - 1)
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    lane_masks = tuple((lane & jnp.int32(1 << b)) != 0 for b in range(7))
    r8_masks = tuple((r8 & jnp.int32(1 << b)) != 0 for b in range(3))

    if start_k <= 6:
        for k in range(start_k, min(end_k, 7)):
            if k <= 5:
                dirs = [asc] * n_tiles
            else:
                d0 = ~r8_masks[0]
                dirs = [d0 if asc else ~d0] * n_tiles
            tiles = _bitonic_stage_128_lanes(tiles, k, dirs, lane_masks=lane_masks)

    for k in range(max(start_k, 7), min(end_k, 10)):
        dir_bit_r = jnp.int32(1 << (k - 6))
        dirs = [
            (((jnp.int32(b * 8) + r8) & dir_bit_r) == 0)
            if asc
            else (((jnp.int32(b * 8) + r8) & dir_bit_r) != 0)
            for b in range(n_tiles)
        ]
        for j in range(k - 7, -1, -1):
            sh_r = 1 << j
            is_hi_r = r8_masks[j]
            new_t = []
            for b, v in enumerate(tiles):
                if sh_r == 4:
                    p = pltpu.roll(v, 4, axis=0)
                else:
                    p = jnp.where(
                        is_hi_r,
                        pltpu.roll(v, sh_r, axis=0),
                        pltpu.roll(v, 8 - sh_r, axis=0),
                    )
                new_t.append(
                    jnp.where(is_hi_r ^ dirs[b], jnp.minimum(v, p), jnp.maximum(v, p))
                )
            tiles = new_t
        tiles = _bitonic_stage_128_lanes(tiles, 7, dirs, lane_masks=lane_masks)

    for k in range(max(start_k, 10), end_k):
        dir_bit_b = 1 << (k - 9)
        dirs = [
            (((b & dir_bit_b) == 0) if asc else ((b & dir_bit_b) != 0))
            for b in range(n_tiles)
        ]
        for j in range(k - 10, -1, -1):
            sb = 1 << j
            nt = [None] * n_tiles
            for b in range(n_tiles):
                if (b & sb) == 0:
                    pb = b | sb
                    a, c = tiles[b], tiles[pb]
                    nt[b] = jnp.minimum(a, c) if dirs[b] else jnp.maximum(a, c)
                    nt[pb] = jnp.maximum(a, c) if dirs[b] else jnp.minimum(a, c)
            tiles = nt
        for j in (2, 1, 0):
            sh_r = 1 << j
            is_hi_r = r8_masks[j]
            nt = []
            for b, v in enumerate(tiles):
                if sh_r == 4:
                    p = pltpu.roll(v, 4, axis=0)
                else:
                    p = jnp.where(
                        is_hi_r,
                        pltpu.roll(v, sh_r, axis=0),
                        pltpu.roll(v, 8 - sh_r, axis=0),
                    )
                nt.append(
                    jnp.where(is_hi_r ^ dirs[b], jnp.minimum(v, p), jnp.maximum(v, p))
                )
            tiles = nt
        tiles = _bitonic_stage_128_lanes(tiles, 7, dirs, lane_masks=lane_masks)
    return tiles


def _bitonic_16_tiles(tiles, asc: bool, *, start_k: int = 0, end_k: int = 14):
    """Bitonic sort/merge over 16 `(8, 128)` VREG tiles (`16,384` `int32` keys)."""
    return _bitonic_n_tiles(tiles, 16, asc, start_k=start_k, end_k=end_k)


def _divmod_chunk(val, chunk_size: int, cs_pow2: bool, cs_div3: bool):
    """Fast integer ``val // chunk_size, val % chunk_size`` in VREGs."""
    from jax import lax
    import jax.numpy as jnp

    if cs_pow2:
        cs_sh = chunk_size.bit_length() - 1
        return lax.shift_right_logical(val, jnp.int32(cs_sh)), val & jnp.int32(chunk_size - 1)
    if cs_div3:
        b_sh = (chunk_size // 3).bit_length() - 1
        q_b = lax.shift_right_logical(val, jnp.int32(b_sh))
        q_c = lax.shift_right_logical(q_b * jnp.int32(43691), jnp.int32(17))
        return q_c, val - q_c * jnp.int32(chunk_size)
    return lax.div(val, jnp.int32(chunk_size)), lax.rem(val, jnp.int32(chunk_size))


def _make_bitonic_pack_decode_fns(
    *,
    num_tokens: int,
    chunk_size: int,
    ep_size: int,
    num_local_experts: int,
    rotate_rs: bool,
    mask_sentinel: bool,
):
    """Build VREG tile packers/decoders sharing chunk/chip arithmetic."""
    from jax import lax
    import jax.numpy as jnp

    tok_bits = max(1, (num_tokens - 1).bit_length())
    tok_mask_py = (1 << tok_bits) - 1
    sentinel_py = int(num_local_experts) << tok_bits
    ep_pow2 = (ep_size & (ep_size - 1)) == 0
    cs_pow2 = (chunk_size & (chunk_size - 1)) == 0
    cs_div3 = (
        chunk_size % 3 == 0
        and ((chunk_size // 3) & ((chunk_size // 3) - 1)) == 0
        and (num_tokens // max(1, chunk_size // 3)) <= 65535
    )

    def _pack_tile(b: int, g_tile, go_val, me_val, r8, lane_tok):
        rel = g_tile - go_val
        is_loc = (rel >= 0) & (rel < jnp.int32(num_local_experts))
        tok_id = (jnp.int32(b * 8) + r8) * jnp.int32(16) + lane_tok
        if not rotate_rs:
            bucket = jnp.where(is_loc, rel, jnp.int32(num_local_experts))
            return lax.shift_left(bucket, jnp.int32(tok_bits)) | tok_id
        q_c, rem_t = _divmod_chunk(tok_id, chunk_size, cs_pow2, cs_div3)
        if ep_pow2:
            chip_r = (q_c + jnp.int32(ep_size - 1) - me_val) & jnp.int32(ep_size - 1)
        else:
            chip_r = jnp.mod(q_c + jnp.int32(ep_size - 1) - me_val, jnp.int32(ep_size))
        sort_tok = chip_r * jnp.int32(chunk_size) + rem_t
        return jnp.where(
            is_loc,
            lax.shift_left(rel, jnp.int32(tok_bits)) | sort_tok,
            jnp.int32(sentinel_py),
        )

    def _decode_tile(tile, me_val):
        raw_tok = tile & jnp.int32(tok_mask_py)
        if not rotate_rs:
            return jnp.where(tile < jnp.int32(sentinel_py), raw_tok, jnp.int32(0)) if mask_sentinel else raw_tok
        is_valid = tile < jnp.int32(sentinel_py)
        q_c, rem_t = _divmod_chunk(raw_tok, chunk_size, cs_pow2, cs_div3)
        if ep_pow2:
            orig_c = (q_c + me_val + jnp.int32(1)) & jnp.int32(ep_size - 1)
        else:
            orig_c = jnp.mod(q_c + me_val + jnp.int32(1), jnp.int32(ep_size))
        return jnp.where(is_valid, orig_c * jnp.int32(chunk_size) + rem_t, jnp.int32(0))

    return _pack_tile, _decode_tile


def _bitonic_n_tiles_lowreg(
    tiles,
    n_tiles: int,
    asc: bool,
    *,
    start_k: int = 0,
    end_k: int | None = None,
):
    """Low-VREG-pressure bitonic sort/merge computing lane masks on-the-fly."""
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    if end_k is None:
        end_k = 10 + (n_tiles.bit_length() - 1)
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)

    def _stage_128(v_list, k: int, dirs):
        wb = ((lane & jnp.int32(1 << (k + 1))) == 0) if k <= 5 else None
        for j in range(min(k, 6), -1, -1):
            sh = 1 << j
            is_hi = (lane & jnp.int32(sh)) != 0
            out = []
            for idx_v, v in enumerate(v_list):
                wa = (wb if dirs[idx_v] else ~wb) if k <= 5 else dirs[idx_v]
                pm = is_hi ^ wa
                if sh == 64:
                    p = pltpu.roll(v, 64, axis=1)
                else:
                    p = jnp.where(
                        is_hi,
                        pltpu.roll(v, sh, axis=1),
                        pltpu.roll(v, 128 - sh, axis=1),
                    )
                out.append(jnp.where(pm, jnp.minimum(v, p), jnp.maximum(v, p)))
            v_list = out
        return v_list

    if start_k <= 6:
        for k in range(start_k, min(end_k, 7)):
            if k <= 5:
                dirs = [asc] * n_tiles
            else:
                d0 = (r8 & jnp.int32(1)) == 0
                dirs = [d0 if asc else ~d0] * n_tiles
            tiles = _stage_128(tiles, k, dirs)

    for k in range(max(start_k, 7), min(end_k, 10)):
        dir_bit_r = jnp.int32(1 << (k - 6))
        dirs = [
            (((jnp.int32(b * 8) + r8) & dir_bit_r) == 0)
            if asc
            else (((jnp.int32(b * 8) + r8) & dir_bit_r) != 0)
            for b in range(n_tiles)
        ]
        for j in range(k - 7, -1, -1):
            sh_r = 1 << j
            is_hi_r = (r8 & jnp.int32(sh_r)) != 0
            new_t = []
            for b, v in enumerate(tiles):
                if sh_r == 4:
                    p = pltpu.roll(v, 4, axis=0)
                else:
                    p = jnp.where(
                        is_hi_r,
                        pltpu.roll(v, sh_r, axis=0),
                        pltpu.roll(v, 8 - sh_r, axis=0),
                    )
                new_t.append(
                    jnp.where(is_hi_r ^ dirs[b], jnp.minimum(v, p), jnp.maximum(v, p))
                )
            tiles = new_t
        tiles = _stage_128(tiles, 7, dirs)

    for k in range(max(start_k, 10), end_k):
        dir_bit_b = 1 << (k - 9)
        dirs = [
            (((b & dir_bit_b) == 0) if asc else ((b & dir_bit_b) != 0))
            for b in range(n_tiles)
        ]
        for j in range(k - 10, -1, -1):
            sb = 1 << j
            nt = [None] * n_tiles
            for b in range(n_tiles):
                if (b & sb) == 0:
                    pb = b | sb
                    a, c = tiles[b], tiles[pb]
                    nt[b] = jnp.minimum(a, c) if dirs[b] else jnp.maximum(a, c)
                    nt[pb] = jnp.maximum(a, c) if dirs[b] else jnp.minimum(a, c)
            tiles = nt
        for j in (2, 1, 0):
            sh_r = 1 << j
            is_hi_r = (r8 & jnp.int32(sh_r)) != 0
            nt = []
            for b, v in enumerate(tiles):
                if sh_r == 4:
                    p = pltpu.roll(v, 4, axis=0)
                else:
                    p = jnp.where(
                        is_hi_r,
                        pltpu.roll(v, sh_r, axis=0),
                        pltpu.roll(v, 8 - sh_r, axis=0),
                    )
                nt.append(
                    jnp.where(is_hi_r ^ dirs[b], jnp.minimum(v, p), jnp.maximum(v, p))
                )
            tiles = nt
        tiles = _stage_128(tiles, 7, dirs)
    return tiles


def _bitonic_n_tiles_btf(
    tiles,
    n_tiles: int,
    asc: bool,
    *,
    start_k: int = 0,
    end_k: int | None = None,
):
    """Tile-first Bitonic sort/merge over power-of-2 `n_tiles` `(8, 128)` VREG tiles (`pltpu.roll`, `32K` two-half)."""
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    if end_k is None:
        end_k = 10 + (n_tiles.bit_length() - 1)
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    lane_masks = tuple((lane & jnp.int32(1 << b)) != 0 for b in range(7))
    r8_masks = tuple((r8 & jnp.int32(1 << b)) != 0 for b in range(3))

    def _lanes_1(v, k: int, wa):
        for j in range(min(k, 6), -1, -1):
            sh = 1 << j
            is_hi = lane_masks[j]
            if k <= 5:
                wb = ~lane_masks[k + 1]
                w_eff = wb if wa else ~wb
            else:
                w_eff = wa
            pm = is_hi ^ w_eff
            if sh == 64:
                p = pltpu.roll(v, 64, axis=1)
            else:
                p = jnp.where(
                    is_hi,
                    pltpu.roll(v, sh, axis=1),
                    pltpu.roll(v, 128 - sh, axis=1),
                )
            v = jnp.where(pm, jnp.minimum(v, p), jnp.maximum(v, p))
        return v

    def _sublanes_1(v, max_j: int, wa):
        for j in range(max_j, -1, -1):
            sh_r = 1 << j
            is_hi_r = r8_masks[j]
            if sh_r == 4:
                p = pltpu.roll(v, 4, axis=0)
            else:
                p = jnp.where(
                    is_hi_r,
                    pltpu.roll(v, sh_r, axis=0),
                    pltpu.roll(v, 8 - sh_r, axis=0),
                )
            v = jnp.where(is_hi_r ^ wa, jnp.minimum(v, p), jnp.maximum(v, p))
        return v

    def _tile_k0_to_9(v, b: int):
        if start_k <= 6:
            for k in range(start_k, min(end_k, 7)):
                wa = asc if k <= 5 else ((~r8_masks[0]) if asc else r8_masks[0])
                v = _lanes_1(v, k, wa)
        for k in range(max(start_k, 7), min(end_k, 10)):
            if k == 7:
                wa = (~r8_masks[1]) if asc else r8_masks[1]
            elif k == 8:
                wa = (~r8_masks[2]) if asc else r8_masks[2]
            else:
                wa = ((b & 1) == 0) if asc else ((b & 1) != 0)
            v = _sublanes_1(v, k - 7, wa)
            v = _lanes_1(v, 7, wa)
        return v

    if start_k < 10:
        tiles = [_tile_k0_to_9(tiles[b], b) for b in range(n_tiles)]

    for k in range(max(start_k, 10), end_k):
        dir_bit_b = 1 << (k - 9)
        dirs = [
            (((b & dir_bit_b) == 0) if asc else ((b & dir_bit_b) != 0))
            for b in range(n_tiles)
        ]
        for j in range(k - 10, -1, -1):
            sb = 1 << j
            nt = [None] * n_tiles
            for b in range(n_tiles):
                if (b & sb) == 0:
                    pb = b | sb
                    a, c = tiles[b], tiles[pb]
                    nt[b] = jnp.minimum(a, c) if dirs[b] else jnp.maximum(a, c)
                    nt[pb] = jnp.maximum(a, c) if dirs[b] else jnp.minimum(a, c)
            tiles = nt
        tiles = [
            _lanes_1(_sublanes_1(tiles[b], 2, dirs[b]), 7, dirs[b])
            for b in range(n_tiles)
        ]
    return tiles


def _bitonic_n_tiles_btf_lowreg(
    tiles,
    n_tiles: int,
    asc: bool,
    *,
    start_k: int = 0,
    end_k: int | None = None,
):
    """Low-VREG tile-first bitonic sort/merge using `pltpu.roll` (`32K` two-half)."""
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    if end_k is None:
        end_k = 10 + (n_tiles.bit_length() - 1)
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)

    def _lanes_lr(v, k: int, wa):
        wb = ((lane & jnp.int32(1 << (k + 1))) == 0) if k <= 5 else None
        w_eff = (wb if wa else ~wb) if k <= 5 else wa
        for j in range(min(k, 6), -1, -1):
            sh = 1 << j
            is_hi = (lane & jnp.int32(sh)) != 0
            pm = is_hi ^ w_eff
            if sh == 64:
                p = pltpu.roll(v, 64, axis=1)
            else:
                p = jnp.where(
                    is_hi,
                    pltpu.roll(v, sh, axis=1),
                    pltpu.roll(v, 128 - sh, axis=1),
                )
            v = jnp.where(pm, jnp.minimum(v, p), jnp.maximum(v, p))
        return v

    def _sublanes_lr(v, max_j: int, wa):
        for j in range(max_j, -1, -1):
            sh_r = 1 << j
            is_hi_r = (r8 & jnp.int32(sh_r)) != 0
            if sh_r == 4:
                p = pltpu.roll(v, 4, axis=0)
            else:
                p = jnp.where(
                    is_hi_r,
                    pltpu.roll(v, sh_r, axis=0),
                    pltpu.roll(v, 8 - sh_r, axis=0),
                )
            v = jnp.where(is_hi_r ^ wa, jnp.minimum(v, p), jnp.maximum(v, p))
        return v

    def _tile_k0_to_9_lr(v, b: int):
        if start_k <= 6:
            for k in range(start_k, min(end_k, 7)):
                if k <= 5:
                    wa = asc
                else:
                    d0 = (r8 & jnp.int32(1)) == 0
                    wa = d0 if asc else ~d0
                v = _lanes_lr(v, k, wa)
        for k in range(max(start_k, 7), min(end_k, 10)):
            if k == 7:
                d = (r8 & jnp.int32(2)) == 0
                wa = d if asc else ~d
            elif k == 8:
                d = (r8 & jnp.int32(4)) == 0
                wa = d if asc else ~d
            else:
                wa = ((b & 1) == 0) if asc else ((b & 1) != 0)
            v = _sublanes_lr(v, k - 7, wa)
            v = _lanes_lr(v, 7, wa)
        return v

    if start_k < 10:
        tiles = [_tile_k0_to_9_lr(tiles[b], b) for b in range(n_tiles)]

    for k in range(max(start_k, 10), end_k):
        dir_bit_b = 1 << (k - 9)
        dirs = [
            (((b & dir_bit_b) == 0) if asc else ((b & dir_bit_b) != 0))
            for b in range(n_tiles)
        ]
        for j in range(k - 10, -1, -1):
            sb = 1 << j
            nt = [None] * n_tiles
            for b in range(n_tiles):
                if (b & sb) == 0:
                    pb = b | sb
                    a, c = tiles[b], tiles[pb]
                    nt[b] = jnp.minimum(a, c) if dirs[b] else jnp.maximum(a, c)
                    nt[pb] = jnp.maximum(a, c) if dirs[b] else jnp.minimum(a, c)
            tiles = nt
        tiles = [
            _lanes_lr(_sublanes_lr(tiles[b], 2, dirs[b]), 7, dirs[b])
            for b in range(n_tiles)
        ]
    return tiles


def _run_bitonic_32k_two_half(
    load_lo_fn,
    load_hi_fn,
    decode_fn,
    out_ref,
    me_val,
    *,
    lowreg: bool = False,
    use_btf: bool = False,
):
    """Sort+decode `32,768` keys in two VMEM halves (`Q0 asc` / `Q1 desc` -> merge)."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    sort_fn = (_bitonic_n_tiles_btf_lowreg if use_btf else _bitonic_n_tiles_lowreg) if lowreg else (_bitonic_n_tiles_btf if use_btf else _bitonic_n_tiles)
    t0 = sort_fn(load_lo_fn(), 16, True)
    for b in range(16):
        out_ref[pl.ds(b * 8, 8), :] = t0[b]
    t1 = sort_fn(load_hi_fn(), 16, False)
    hi = []
    for b in range(16):
        a, c = out_ref[pl.ds(b * 8, 8), :], t1[b]
        out_ref[pl.ds(b * 8, 8), :] = jnp.minimum(a, c)
        hi.append(jnp.maximum(a, c))
    hi_s = sort_fn(hi, 16, True, start_k=13, end_k=14)
    for b in range(16):
        out_ref[pl.ds(128 + b * 8, 8), :] = decode_fn(hi_s[b], me_val)
    lo_s = sort_fn(
        [out_ref[pl.ds(b * 8, 8), :] for b in range(16)],
        16,
        True,
        start_k=13,
        end_k=14,
    )
    for b in range(16):
        out_ref[pl.ds(b * 8, 8), :] = decode_fn(lo_s[b], me_val)


def pallas_bitonic_sort_decode_compact_keys(
    x_1d,
    my_id,
    *,
    num_tokens: int,
    chunk_size: int,
    ep_size: int,
    num_local_experts: int,
    rotate_rs: bool,
    pad_out_len: int = 0,
    lowreg: bool = False,
    hbm_stream: bool = True,
    allow_ovz_ep8: bool = True,
    interpret: bool | object = False,
):
    """Pallas VMEM bitonic sort + fused token decode for Tier-0 compacted keys (`16K` / `32K`) with HBM streaming tail."""
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n = int(x_1d.shape[0])
    if n not in (16384, 32768):
        raise ValueError(f"Expected 16384 or 32768 compacted keys, got {n}")
    out_elems = pad_out_len if pad_out_len >= n else n
    assert out_elems % (128 * 128) == 0
    out_rows = out_elems // 128
    n_rows = n // 128
    use_hbm_stream = hbm_stream and (out_rows > n_rows) and (n >= 32768) and ((out_elems <= 393216) or (ep_size == 8))
    x_2d = x_1d.reshape(n_rows, 128)
    me_sp = my_id.reshape(-1)[0:1].astype(jnp.int32)
    _, _decode_tile = _make_bitonic_pack_decode_fns(
        num_tokens=num_tokens,
        chunk_size=chunk_size,
        ep_size=ep_size,
        num_local_experts=num_local_experts,
        rotate_rs=rotate_rs,
        mask_sentinel=True,
    )
    sort_fn = _bitonic_n_tiles_lowreg if lowreg else _bitonic_n_tiles_btf

    if use_hbm_stream:
        use_ovz_ep8 = allow_ovz_ep8 and (ep_size == 8) and (n == 32768)
        z_blk_rows = 128 if use_ovz_ep8 else (256 if (out_rows - n_rows) % 256 == 0 else 128)
        n_tail_blks = (out_rows - n_rows) // z_blk_rows
        use_btf_32k = ep_size >= 16 and out_elems <= 262144
        s32_fn = (
            (_bitonic_n_tiles_btf_lowreg if use_btf_32k else _bitonic_n_tiles_lowreg)
            if lowreg
            else (_bitonic_n_tiles_btf if use_btf_32k else _bitonic_n_tiles)
        )

        def _kern_hbm(me_ref, in_ref, out_hbm_ref, scr_ref, zero_ref, dma_sems):
            me_val = me_ref[0]
            zero_ref[:, :] = jnp.zeros((z_blk_rows, 128), dtype=jnp.int32)
            if use_ovz_ep8:
                inflight_z = []
                next_zb = 0

                def _drain_z():
                    for cz in inflight_z:
                        cz.wait()
                    inflight_z.clear()

                def _step_z():
                    nonlocal next_zb
                    _drain_z()
                    for s_i in range(4):
                        if next_zb < n_tail_blks:
                            r_dst = pl.multiple_of(n_rows + next_zb * 128, 128)
                            cz = pltpu.make_async_copy(
                                zero_ref,
                                out_hbm_ref.at[pl.ds(r_dst, 128), :],
                                dma_sems.at[2 + s_i],
                            )
                            cz.start()
                            inflight_z.append(cz)
                            next_zb += 1

                _step_z()
                t0 = s32_fn([in_ref[pl.ds(b * 8, 8), :] for b in range(16)], 16, True)
                for b in range(16):
                    scr_ref[pl.ds(b * 8, 8), :] = t0[b]
                _step_z()
                t1 = s32_fn([in_ref[pl.ds(128 + b * 8, 8), :] for b in range(16)], 16, False)
                hi = []
                for b in range(16):
                    a, c = scr_ref[pl.ds(b * 8, 8), :], t1[b]
                    scr_ref[pl.ds(b * 8, 8), :] = jnp.minimum(a, c)
                    hi.append(jnp.maximum(a, c))
                hi_s = s32_fn(hi, 16, True, start_k=13, end_k=14)
                for b in range(16):
                    scr_ref[pl.ds(128 + b * 8, 8), :] = _decode_tile(hi_s[b], me_val)
                c_hi = pltpu.make_async_copy(
                    scr_ref.at[pl.ds(128, 128), :],
                    out_hbm_ref.at[pl.ds(128, 128), :],
                    dma_sems.at[1],
                )
                c_hi.start()
                _step_z()
                lo_s = s32_fn(
                    [scr_ref[pl.ds(b * 8, 8), :] for b in range(16)],
                    16,
                    True,
                    start_k=13,
                    end_k=14,
                )
                for b in range(16):
                    scr_ref[pl.ds(b * 8, 8), :] = _decode_tile(lo_s[b], me_val)
                c_lo = pltpu.make_async_copy(
                    scr_ref.at[pl.ds(0, 128), :],
                    out_hbm_ref.at[pl.ds(0, 128), :],
                    dma_sems.at[0],
                )
                c_lo.start()
                while next_zb < n_tail_blks:
                    _step_z()
                _drain_z()
                c_hi.wait()
                c_lo.wait()
                return
            if n == 16384:
                tiles = sort_fn(
                    [in_ref[pl.ds(b * 8, 8), :] for b in range(16)], 16, True
                )
                for b in range(16):
                    scr_ref[pl.ds(b * 8, 8), :] = _decode_tile(tiles[b], me_val)
            else:
                _run_bitonic_32k_two_half(
                    lambda: [in_ref[pl.ds(b * 8, 8), :] for b in range(16)],
                    lambda: [in_ref[pl.ds(128 + b * 8, 8), :] for b in range(16)],
                    _decode_tile,
                    scr_ref,
                    me_val,
                    lowreg=lowreg,
                    use_btf=use_btf_32k,
                )
            c_act = pltpu.make_async_copy(
                scr_ref,
                out_hbm_ref.at[pl.ds(0, n_rows), :],
                dma_sems.at[0],
            )
            c_act.start()

            def _z_body(zb, _):
                r_dst = pl.multiple_of(n_rows + zb * z_blk_rows, 128)
                cz = pltpu.make_async_copy(
                    zero_ref,
                    out_hbm_ref.at[pl.ds(r_dst, z_blk_rows), :],
                    dma_sems.at[1],
                )
                cz.start()
                cz.wait()
                return _

            lax.fori_loop(0, n_tail_blks, _z_body, 0)
            c_act.wait()

        call_kw = dict(
            out_shape=jax.ShapeDtypeStruct((out_rows, 128), jnp.int32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),),
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=(
                    pltpu.VMEM((n_rows, 128), jnp.int32),
                    pltpu.VMEM((z_blk_rows, 128), jnp.int32),
                    pltpu.SemaphoreType.DMA((6 if use_ovz_ep8 else 2,)),
                ),
            ),
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
            name=f"pallas_bitonic_sort_decode_{n}_hbm{out_elems}{'_lr' if lowreg else ''}{'_rot' if rotate_rs else ''}",
        )
        if interpret is not False:
            call_kw["interpret"] = interpret
        return pl.pallas_call(_kern_hbm, **call_kw)(me_sp, x_2d).reshape(-1)

    def _zero_tail(out_ref):
        if out_rows > n_rows:
            z_128 = jnp.zeros((128, 128), dtype=jnp.int32)

            def _z_body(zb, _):
                out_ref[
                    pl.ds(pl.multiple_of(n_rows + zb * 128, 128), 128), :
                ] = z_128
                return _

            lax.fori_loop(0, (out_rows - n_rows) // 128, _z_body, 0)

    if n == 16384:

        def _kern(me_ref, in_ref, out_ref):
            me_val = me_ref[0]
            tiles = sort_fn(
                [in_ref[pl.ds(b * 8, 8), :] for b in range(16)], 16, True
            )
            for b in range(16):
                out_ref[pl.ds(b * 8, 8), :] = _decode_tile(tiles[b], me_val)
            _zero_tail(out_ref)

    else:

        def _kern(me_ref, in_ref, out_ref):
            _run_bitonic_32k_two_half(
                lambda: [in_ref[pl.ds(b * 8, 8), :] for b in range(16)],
                lambda: [in_ref[pl.ds(128 + b * 8, 8), :] for b in range(16)],
                _decode_tile,
                out_ref,
                me_ref[0],
                lowreg=lowreg,
                use_btf=(ep_size >= 16 and out_elems <= 262144),
            )
            _zero_tail(out_ref)

    call_kw = dict(
        out_shape=jax.ShapeDtypeStruct((out_rows, 128), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),),
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=(),
        ),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=f"pallas_bitonic_sort_decode_{n}_out{out_elems}{'_lr' if lowreg else ''}{'_rot' if rotate_rs else ''}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    return pl.pallas_call(_kern, **call_kw)(me_sp, x_2d).reshape(-1)


def pallas_pack_bitonic_sort_decode(
    global_topk_ids,
    go_val,
    my_id,
    *,
    ep_size: int,
    num_local_experts: int,
    rotate_rs: bool,
    interpret: bool | object = False,
):
    """Fused VMEM key-pack, bitonic sort, and token decode for `n_flat in (8192, 16384, 32768)`."""
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if global_topk_ids.ndim != 2 or int(global_topk_ids.shape[1]) != 8:
        raise ValueError(f"Expected global_topk_ids shape (T, 8), got {global_topk_ids.shape}")
    num_tokens = int(global_topk_ids.shape[0])
    n_flat = num_tokens * 8
    if n_flat not in (8192, 16384, 32768):
        raise ValueError(f"Expected n_flat in (8192, 16384, 32768), got {n_flat}")
    chunk_size = num_tokens // ep_size
    g_2d = global_topk_ids.astype(jnp.int32).reshape(n_flat // 128, 128)
    go_sp = go_val.reshape(-1)[0:1].astype(jnp.int32)
    me_sp = my_id.reshape(-1)[0:1].astype(jnp.int32)
    _pack_tile, _decode_tile = _make_bitonic_pack_decode_fns(
        num_tokens=num_tokens,
        chunk_size=chunk_size,
        ep_size=ep_size,
        num_local_experts=num_local_experts,
        rotate_rs=rotate_rs,
        mask_sentinel=False,
    )

    if n_flat in (8192, 16384):
        n_tiles = n_flat // 1024

        def _kern(go_ref, me_ref, g_ref, out_ref):
            go_v, me_v = go_ref[0], me_ref[0]
            r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
            lane_tok = lax.shift_right_logical(
                lax.broadcasted_iota(jnp.int32, (8, 128), 1), jnp.int32(3)
            )
            tiles = _bitonic_n_tiles(
                [
                    _pack_tile(b, g_ref[pl.ds(b * 8, 8), :], go_v, me_v, r8, lane_tok)
                    for b in range(n_tiles)
                ],
                n_tiles,
                True,
            )
            for b in range(n_tiles):
                out_ref[pl.ds(b * 8, 8), :] = _decode_tile(tiles[b], me_v)

    else:

        def _kern(go_ref, me_ref, g_ref, out_ref):
            go_v, me_v = go_ref[0], me_ref[0]
            r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
            lane_tok = lax.shift_right_logical(
                lax.broadcasted_iota(jnp.int32, (8, 128), 1), jnp.int32(3)
            )
            _run_bitonic_32k_two_half(
                lambda: [
                    _pack_tile(b, g_ref[pl.ds(b * 8, 8), :], go_v, me_v, r8, lane_tok)
                    for b in range(16)
                ],
                lambda: [
                    _pack_tile(16 + b, g_ref[pl.ds(128 + b * 8, 8), :], go_v, me_v, r8, lane_tok)
                    for b in range(16)
                ],
                _decode_tile,
                out_ref,
                me_v,
            )

    call_kw = dict(
        out_shape=jax.ShapeDtypeStruct((n_flat // 128, 128), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),),
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=(),
        ),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=f"pallas_pack_bitonic_decode_{n_flat}{'_rot' if rotate_rs else ''}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    return pl.pallas_call(_kern, **call_kw)(go_sp, me_sp, g_2d).reshape(-1)


def pallas_ulysses_xor_a2a_gate_wo(
    q_3d,
    gate_2d,
    wo_fp8,
    wo_scale_2d,
    *,
    tp_axis: str = "model",
    act_scale: float | None = None,
    collective_id: int = 39,
    vmem_limit_mb: int = 63,
    interpret: bool | object = False,
):
    """Fused hop-ordered XOR P2P A2A + sigmoid gate + Wo FP8 matmul in one TPU Pallas call.

    Supports both ``TP=16`` (``2x2x2``, ``c_k <= 8192``) and ``TP=8`` (``2x2x1``, ``c_k <= 8192``),
    overlapping ``(tp_deg - 1)``-peer ``make_async_remote_copy`` All-to-All directly inside
    ``lax.fori_loop`` K-major VMEM accumulation (``sub_n=1024`` when ``n_dim % 1024 == 0``),
    paired-peer ``k_sub=1024`` on ``TP=16 c_k >= 1024`` and ``TP=8``, early next-pass ``W/G``
    prefetch, and double-buffered ``out_bm in (128, 256)`` to stay <= 63 MiB VMEM and <= 1.0 MiB IMEM.
    """
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if act_scale is None:
        from sglang_tpu.muse_prefill_kernels.attn_kernels.kernel_a3 import (
            STATIC_A3_ACT_SCALE,
        )

        act_scale = STATIC_A3_ACT_SCALE

    if q_3d.ndim != 3:
        raise ValueError(f"Expected 3D q_3d (tp_deg, c_k, q_local), got {q_3d.shape}")
    tp_deg, c_k, q_local = map(int, q_3d.shape)
    g_ck, k_dim = map(int, gate_2d.shape)
    w_k, n_dim = map(int, wo_fp8.shape)
    if (
        tp_deg not in (8, 16)
        or q_local < 128
        or q_local % 128 != 0
        or q_local > 1024
        or k_dim != tp_deg * q_local
        or w_k != k_dim
        or n_dim < 512
        or n_dim % 512 != 0
        or n_dim > 8192
    ):
        raise ValueError(
            "Expected TP in (8, 16) Muse Ulysses aligned shapes q_3d=(tp_deg, c_k, q_local), "
            "gate_2d=(c_k, tp_deg*q_local), wo_fp8=(tp_deg*q_local, n_dim); got "
            f"q_3d={q_3d.shape}, gate_2d={gate_2d.shape}, wo_fp8={wo_fp8.shape}"
        )
    max_ck = 8192
    use_tp8_ks1024 = (
        tp_deg == 8 and q_local == 1024 and c_k >= 512 and c_k % 512 == 0 and c_k <= max_ck
    )
    use_tp16_pair_ks1024 = (
        tp_deg == 16 and q_local == 512 and c_k >= 1024 and c_k % 512 == 0 and c_k <= max_ck
    )
    if use_tp8_ks1024 or use_tp16_pair_ks1024:
        m_chunk = 512
        m_passes = c_k // m_chunk
        k_sub = 1024
    else:
        if c_k <= 1024:
            m_passes = 1
            if c_k < 128 or c_k % 128 != 0:
                raise ValueError(f"Expected 128 <= c_k <= {max_ck} aligned, got {c_k}")
        elif c_k <= 2048:
            m_passes = 2
            if c_k % 256 != 0:
                raise ValueError(f"Expected 128 <= c_k <= {max_ck} aligned, got {c_k}")
        else:
            m_passes = 3
            if c_k > 3072 or c_k % 384 != 0:
                raise ValueError(f"Expected 128 <= c_k <= {max_ck} aligned, got {c_k}")
        m_chunk = c_k // m_passes
        k_sub = 512 if q_local > 512 else q_local
    if g_ck != c_k or tuple(map(int, wo_scale_2d.shape)) != (1, n_dim):
        raise ValueError(
            f"Shape mismatch for gate_2d={gate_2d.shape} / wo_scale_2d={wo_scale_2d.shape}"
        )

    n_k_sub = 1 if use_tp16_pair_ks1024 else (q_local // k_sub)
    if n_k_sub not in (1, 2) or (not use_tp16_pair_ks1024 and q_local % k_sub != 0):
        raise ValueError(f"Expected q_local <= 1024 divisible by k_sub, got q_local={q_local}")
    n_recv_slots = 1 if m_passes == 1 else 2

    bn = n_dim
    bm = 128
    sub_n = 1024 if (bn >= 1024 and bn % 1024 == 0) else 512
    out_bm = (
        256
        if (not use_tp16_pair_ks1024 and m_chunk >= 512 and m_chunk % 256 == 0)
        else (128 if (m_chunk >= 256 and m_chunk % 128 == 0) else 64)
    )
    fp8_max = 448.0
    n_out_chunks = m_chunk // out_bm
    # Hop-ordered XOR schedule on 2x2x2 (TP=16; core-orthogonal Y/Z & XY/XZ pairs when
    # paired k_sub=1024 so core 0 and core 1 drive orthogonal torus links in parallel)
    # or 2x2x1 (TP=8).
    d_order = jnp.asarray(
        (
            (0, 1, 2, 3, 4, 5, 8, 9, 6, 7, 10, 11, 12, 13, 14, 15),
            (0, 1, 2, 3, 8, 9, 4, 5, 10, 11, 6, 7, 12, 13, 14, 15),
        )
        if use_tp16_pair_ks1024
        else (
            (0, 1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14, 15)
            if tp_deg == 16
            else (0, 1, 2, 4, 3, 5, 6, 7)
        ),
        dtype=jnp.int32,
    )
    n_k_steps = 8 if use_tp16_pair_ks1024 else tp_deg

    def _kern(
        d_smem,
        src_hbm,
        g_hbm,
        w_hbm,
        w_sc_ref,
        out_hbm,
        recv_vmem,
        acc_vmem,
        w_buf,
        g_buf,
        out_buf,
        rsems,
        ssems,
        w_sems,
        g_sems,
        out_sems,
    ):
        me = lax.axis_index(tp_axis).astype(jnp.int32)
        c_bit = me & jnp.int32(1)
        is_odd = c_bit == jnp.int32(1)

        def _start_pass_a2a(m_p):
            rbuf = lax.rem(m_p, 2)
            m_off = m_p * m_chunk
            sem_base = rbuf * tp_deg
            pltpu.make_async_copy(
                src_hbm.at[pl.ds(me, 1), pl.ds(m_off, m_chunk), :],
                recv_vmem.at[rbuf, pl.ds(0, 1), :, :],
                rsems.at[sem_base],
            ).start()
            for slot in range(1, tp_deg):
                if use_tp16_pair_ks1024:
                    d_val = d_smem[c_bit, slot]
                    peer = lax.bitwise_xor(me, d_val)
                    r_idx = d_val
                else:
                    peer = lax.bitwise_xor(me, d_smem[slot])
                    r_idx = slot
                pltpu.make_async_remote_copy(
                    src_ref=src_hbm.at[pl.ds(peer, 1), pl.ds(m_off, m_chunk), :],
                    dst_ref=recv_vmem.at[rbuf, pl.ds(r_idx, 1), :, :],
                    send_sem=ssems.at[sem_base + r_idx],
                    recv_sem=rsems.at[sem_base + r_idx],
                    device_id={tp_axis: peer},
                ).start()

        def _step_k0(step_idx):
            if use_tp16_pair_ks1024:
                p0 = lax.bitwise_xor(me, d_smem[c_bit, 2 * step_idx])
                return lax.bitwise_and(p0, jnp.int32(-2)) * q_local
            return lax.bitwise_xor(me, d_smem[step_idx]) * q_local

        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, tp_deg):
            pl.semaphore_signal(barrier, device_id={tp_axis: lax.rem(me + off, tp_deg)})
        k0_init = _step_k0(jnp.int32(0))
        pltpu.make_async_copy(
            w_hbm.at[pl.ds(k0_init, k_sub), :],
            w_buf.at[0, :, :],
            w_sems.at[0],
        ).start()
        pltpu.make_async_copy(
            g_hbm.at[pl.ds(0, m_chunk), pl.ds(k0_init, k_sub)],
            g_buf.at[0, :, :],
            g_sems.at[0],
        ).start()
        pl.semaphore_wait(barrier, tp_deg - 1)
        # On TP=16 paired k_sub=1024 (m_passes >= 2), stage pass 1 after step 2's
        # remote waits in pass 0 so pass 0 steps 0..2 run uncontended while
        # step 2..7 compute still hides pass 1's ICI latency.
        if use_tp16_pair_ks1024 and m_passes >= 2:
            _start_pass_a2a(jnp.int32(0))
        else:
            for init_p in range(n_recv_slots):
                _start_pass_a2a(jnp.int32(init_p))

        z_tile = jnp.zeros((bm, sub_n), dtype=jnp.float32)
        act_sc_f32 = jnp.float32(act_scale)

        def _pass_body(m_p, _):
            m_off = m_p * m_chunk
            rbuf = lax.rem(m_p, 2)
            sem_base = rbuf * tp_deg

            for m0 in range(0, m_chunk, bm):
                for c0 in range(0, bn, sub_n):
                    acc_vmem[m0 : m0 + bm, c0 : c0 + sub_n] = z_tile

            def _k_body(step_idx, _):
                cur_k0 = _step_k0(step_idx)
                if use_tp16_pair_ks1024:
                    cur = lax.rem(step_idx, 2)
                    nxt = lax.rem(step_idx + 1, 2)
                    s0 = d_smem[c_bit, 2 * step_idx]
                    s1 = d_smem[c_bit, 2 * step_idx + 1]

                    @pl.when(step_idx + 1 < n_k_steps)
                    def _prefetch_nxt():
                        nk0 = _step_k0(step_idx + 1)
                        pltpu.make_async_copy(
                            w_hbm.at[pl.ds(nk0, k_sub), :],
                            w_buf.at[nxt, :, :],
                            w_sems.at[nxt],
                        ).start()
                        pltpu.make_async_copy(
                            g_hbm.at[pl.ds(m_off, m_chunk), pl.ds(nk0, k_sub)],
                            g_buf.at[nxt, :, :],
                            g_sems.at[nxt],
                        ).start()

                    pltpu.make_async_copy(
                        recv_vmem.at[rbuf, pl.ds(s0, 1), :, :],
                        recv_vmem.at[rbuf, pl.ds(s0, 1), :, :],
                        rsems.at[sem_base + s0],
                    ).wait()
                    pltpu.make_async_copy(
                        recv_vmem.at[rbuf, pl.ds(s1, 1), :, :],
                        recv_vmem.at[rbuf, pl.ds(s1, 1), :, :],
                        rsems.at[sem_base + s1],
                    ).wait()
                    if m_passes >= 2:

                        @pl.when((m_p == 0) & (step_idx == 2))
                        def _start_p1_staged():
                            _start_pass_a2a(jnp.int32(1))
                    pltpu.make_async_copy(
                        g_buf.at[cur, :, :],
                        g_hbm.at[pl.ds(m_off, m_chunk), pl.ds(cur_k0, k_sub)],
                        g_sems.at[cur],
                    ).wait()
                    pltpu.make_async_copy(
                        w_buf.at[cur, :, :],
                        w_hbm.at[pl.ds(cur_k0, k_sub), :],
                        w_sems.at[cur],
                    ).wait()

                    for m0 in range(0, m_chunk, bm):
                        m1 = m0 + bm
                        g_sig = jax.nn.sigmoid(g_buf[cur, m0:m1, :].astype(jnp.float32)).astype(
                            jnp.bfloat16
                        )
                        r0 = recv_vmem[rbuf, s0, m0:m1, :].astype(jnp.bfloat16)
                        r1 = recv_vmem[rbuf, s1, m0:m1, :].astype(jnp.bfloat16)
                        r_full = jnp.concatenate(
                            [lax.select(is_odd, r1, r0), lax.select(is_odd, r0, r1)],
                            axis=1,
                        )
                        prod = (g_sig * r_full).astype(jnp.float32)
                        q_fp8 = jnp.clip(prod, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
                        for c0 in range(0, bn, sub_n):
                            c1 = c0 + sub_n
                            acc_vmem[m0:m1, c0:c1] = acc_vmem[m0:m1, c0:c1] + jnp.dot(
                                q_fp8,
                                w_buf[cur, :, c0:c1],
                                preferred_element_type=jnp.float32,
                            )
                else:
                    slot = step_idx
                    if n_k_sub == 2:
                        pltpu.make_async_copy(
                            recv_vmem.at[rbuf, pl.ds(slot, 1), :, :],
                            recv_vmem.at[rbuf, pl.ds(slot, 1), :, :],
                            rsems.at[sem_base + slot],
                        ).wait()

                    for sub in range(n_k_sub):
                        cur = sub if n_k_sub == 2 else lax.rem(slot, 2)
                        nxt = ((sub + 1) % 2) if n_k_sub == 2 else lax.rem(slot + 1, 2)
                        cur_sub_k0 = cur_k0 + sub * k_sub
                        if n_k_sub == 2 and sub == 0:
                            nk0 = cur_k0 + k_sub
                            pltpu.make_async_copy(
                                w_hbm.at[pl.ds(nk0, k_sub), :],
                                w_buf.at[nxt, :, :],
                                w_sems.at[nxt],
                            ).start()
                            pltpu.make_async_copy(
                                g_hbm.at[pl.ds(m_off, m_chunk), pl.ds(nk0, k_sub)],
                                g_buf.at[nxt, :, :],
                                g_sems.at[nxt],
                            ).start()
                        else:

                            @pl.when(slot + 1 < tp_deg)
                            def _prefetch_nxt():
                                nk0 = _step_k0(slot + 1)
                                pltpu.make_async_copy(
                                    w_hbm.at[pl.ds(nk0, k_sub), :],
                                    w_buf.at[nxt, :, :],
                                    w_sems.at[nxt],
                                ).start()
                                pltpu.make_async_copy(
                                    g_hbm.at[pl.ds(m_off, m_chunk), pl.ds(nk0, k_sub)],
                                    g_buf.at[nxt, :, :],
                                    g_sems.at[nxt],
                                ).start()

                        if n_k_sub == 1:
                            pltpu.make_async_copy(
                                recv_vmem.at[rbuf, pl.ds(slot, 1), :, :],
                                recv_vmem.at[rbuf, pl.ds(slot, 1), :, :],
                                rsems.at[sem_base + slot],
                            ).wait()
                        pltpu.make_async_copy(
                            g_buf.at[cur, :, :],
                            g_hbm.at[pl.ds(m_off, m_chunk), pl.ds(cur_sub_k0, k_sub)],
                            g_sems.at[cur],
                        ).wait()
                        pltpu.make_async_copy(
                            w_buf.at[cur, :, :],
                            w_hbm.at[pl.ds(cur_sub_k0, k_sub), :],
                            w_sems.at[cur],
                        ).wait()

                        r_c0, r_c1 = sub * k_sub, (sub + 1) * k_sub
                        for m0 in range(0, m_chunk, bm):
                            m1 = m0 + bm
                            g_sig = jax.nn.sigmoid(
                                g_buf[cur, m0:m1, :].astype(jnp.float32)
                            ).astype(jnp.bfloat16)
                            prod = (
                                g_sig
                                * recv_vmem[rbuf, slot, m0:m1, r_c0:r_c1].astype(jnp.bfloat16)
                            ).astype(jnp.float32)
                            q_fp8 = jnp.clip(prod, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
                            for c0 in range(0, bn, sub_n):
                                c1 = c0 + sub_n
                                acc_vmem[m0:m1, c0:c1] = acc_vmem[m0:m1, c0:c1] + jnp.dot(
                                    q_fp8,
                                    w_buf[cur, :, c0:c1],
                                    preferred_element_type=jnp.float32,
                                )
                return None

            lax.fori_loop(0, n_k_steps, _k_body, None)

            @pl.when(m_p + 1 < m_passes)
            def _pref_next_pass_wg():
                k0_p = _step_k0(jnp.int32(0))
                pltpu.make_async_copy(
                    w_hbm.at[pl.ds(k0_p, k_sub), :],
                    w_buf.at[0, :, :],
                    w_sems.at[0],
                ).start()
                pltpu.make_async_copy(
                    g_hbm.at[pl.ds((m_p + 1) * m_chunk, m_chunk), pl.ds(k0_p, k_sub)],
                    g_buf.at[0, :, :],
                    g_sems.at[0],
                ).start()

            for idx, m0 in enumerate(range(0, m_chunk, out_bm)):
                ob_s = idx % 2
                if idx >= 2:
                    pltpu.make_async_copy(
                        out_buf.at[ob_s, :, :],
                        out_hbm.at[pl.ds(m_off + m0 - 2 * out_bm, out_bm), :],
                        out_sems.at[ob_s],
                    ).wait()
                for c0 in range(0, bn, sub_n):
                    c1 = c0 + sub_n
                    sc_tile = w_sc_ref[:, c0:c1] * act_sc_f32
                    out_buf[ob_s, :, c0:c1] = (
                        acc_vmem[m0 : m0 + out_bm, c0:c1] * sc_tile
                    ).astype(jnp.bfloat16)
                pltpu.make_async_copy(
                    out_buf.at[ob_s, :, :],
                    out_hbm.at[pl.ds(m_off + m0, out_bm), :],
                    out_sems.at[ob_s],
                ).start()
            for slot in range(1, tp_deg):
                if use_tp16_pair_ks1024:
                    d_val = d_smem[c_bit, slot]
                    peer = lax.bitwise_xor(me, d_val)
                    r_idx = d_val
                else:
                    peer = lax.bitwise_xor(me, d_smem[slot])
                    r_idx = slot
                pltpu.make_async_copy(
                    src_hbm.at[pl.ds(peer, 1), pl.ds(m_off, m_chunk), :],
                    src_hbm.at[pl.ds(peer, 1), pl.ds(m_off, m_chunk), :],
                    ssems.at[sem_base + r_idx],
                ).wait()
            if m_passes > 2:

                @pl.when(m_p + 2 < m_passes)
                def _next_a2a():
                    b2 = pltpu.get_barrier_semaphore()
                    for off in range(1, tp_deg):
                        pl.semaphore_signal(b2, device_id={tp_axis: lax.rem(me + off, tp_deg)})
                    pl.semaphore_wait(b2, tp_deg - 1)
                    _start_pass_a2a(m_p + 2)
            for tail_idx in range(max(0, n_out_chunks - 2), n_out_chunks):
                ob_s = tail_idx % 2
                pltpu.make_async_copy(
                    out_buf.at[ob_s, :, :],
                    out_hbm.at[pl.ds(m_off + tail_idx * out_bm, out_bm), :],
                    out_sems.at[ob_s],
                ).wait()
            return None

        if m_passes > 2 or ((use_tp8_ks1024 or use_tp16_pair_ks1024) and m_passes >= 2):
            lax.fori_loop(0, m_passes, _pass_body, None)
        else:
            for m_p in range(m_passes):
                _pass_body(jnp.int32(m_p), None)

    any_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
    call_kw = dict(
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                any_spec,
                any_spec,
                any_spec,
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=any_spec,
            scratch_shapes=[
                pltpu.VMEM((n_recv_slots, tp_deg, m_chunk, q_local), jnp.float8_e4m3fn),
                pltpu.VMEM((m_chunk, bn), jnp.float32),
                pltpu.VMEM((2, k_sub, bn), jnp.float8_e4m3fn),
                pltpu.VMEM((2, m_chunk, k_sub), jnp.bfloat16),
                pltpu.VMEM((2, out_bm, bn), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((n_recv_slots * tp_deg,)),
                pltpu.SemaphoreType.DMA((n_recv_slots * tp_deg,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((c_k, n_dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=collective_id,
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
            disable_bounds_checks=True,
        ),
        name=f"pallas_ulysses_xor_a2a_gate_wo_ck{c_k}_bn{bn}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    return pl.pallas_call(_kern, **call_kw)(
        d_order, q_3d, gate_2d, wo_fp8, wo_scale_2d
    )
