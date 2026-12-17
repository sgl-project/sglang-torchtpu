# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas TP8 FP8 LM head with online (max, argmax) and 96B remote DMA.

Replaces the unfused XLA FP8 vocab-parallel top-1 sequence (FP8 row quantization,
full [T, V/8] logit materialization in HBM, max/argmax, and XLA all-to-all) with
a single Pallas TPU kernel per TP8 rank:

1. Streams this rank's FP8 vocab weight slice from HBM through a multi-slot VMEM
   ring buffer (depth 4-6) to saturate HBM->VMEM bandwidth while keeping VMEM
   working set well under 32 MiB (<= 62 MiB TPU7x budget).
2. Computes per-tile logits in VMEM/Vregs via bf16(x8) x fp8(w) -> f32 dots,
   applies activation and vocab-row scales, rounds once to bf16, masks padded
   tail columns, and updates running (cur_max, cur_col) online in Vregs without
   ever materializing [T, V/8] logits to HBM.
3. Signals the entry barrier at kernel entry (hiding barrier latency under the
   entire ~24 us vocab scan), then performs a one-shot remote DMA exchange of
   each rank's packed (max_f32_bits, local_col) pairs (2 * T int32 = 48B @ r6,
   96B @ r12, 192B @ r24) directly across the 8 TP8 ranks in VMEM.
4. Reduces the 8 ranks' pairs in rank order with strict '>' tie-breaking (lowest
   global token ID wins on ties, matching make_head_fp8_top1 and argmax).
"""

from __future__ import annotations

import functools
import logging

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

logger = logging.getLogger(__name__)

_AXIS = "model"
_FP8_MAX = 448.0
# Distinct from all existing collective IDs in sglang_tpu (highest prior: 21 in l2_mk_segment.py).
COLLECTIVE_ID = 22
DEFAULT_TILE_N = 512
DEFAULT_RING_DEPTH = 4
VMEM_LIMIT_BYTES = 32 << 20


def padded_vocab_shard(shard: int, tile_n: int = DEFAULT_TILE_N) -> int:
    """Pad per-rank vocab shard up to a multiple of ``tile_n`` (and 128 lanes)."""
    align = max(int(tile_n), 128)
    return -(-int(shard) // align) * align


def pack_fp8_head_slice_torch(
    weight_fp8,
    weight_scale,
    *,
    tile_n: int = DEFAULT_TILE_N,
    k_major_tiled: bool = True,
):
    """Pad and optionally tile-pack one rank's FP8 head slice at model load.

    Inputs:
        weight_fp8: [shard, width] float8_e4m3fn
        weight_scale: [shard] float32
    Outputs:
        w_packed: [n_tiles, width, tile_n] float8_e4m3fn if ``k_major_tiled``
                  else [v_pad, width] float8_e4m3fn
        ws_pad:   [v_pad] float32
    """
    import torch

    shard, width = int(weight_fp8.shape[0]), int(weight_fp8.shape[1])
    v_pad = padded_vocab_shard(shard, tile_n)
    if v_pad > shard:
        pad_rows = v_pad - shard
        w_pad = torch.cat(
            [
                weight_fp8,
                torch.zeros(
                    (pad_rows, width),
                    dtype=weight_fp8.dtype,
                    device=weight_fp8.device,
                ),
            ],
            dim=0,
        )
        ws_pad = torch.cat(
            [
                weight_scale,
                torch.zeros(
                    (pad_rows,),
                    dtype=weight_scale.dtype,
                    device=weight_scale.device,
                ),
            ],
            dim=0,
        )
    else:
        w_pad = weight_fp8
        ws_pad = weight_scale

    if k_major_tiled:
        n_tiles = v_pad // tile_n
        # [n_tiles, tile_n, width] -> [n_tiles, width, tile_n] contiguous per tile
        w_packed = (
            w_pad.reshape(n_tiles, tile_n, width).transpose(1, 2).contiguous().clone()
        )
    else:
        w_packed = w_pad.contiguous().clone()
    return w_packed, ws_pad.contiguous().clone()


def make_pallas_head_fp8_top1(
    mesh,
    world: int,
    vocab: int,
    width: int,
    *,
    tile_n: int = DEFAULT_TILE_N,
    depth: int = DEFAULT_RING_DEPTH,
    k_major_tiled: bool = True,
    fp8_dot: bool = False,
    unroll: int = 2,
    collective_id: int = COLLECTIVE_ID,
    vmem_limit_bytes: int = VMEM_LIMIT_BYTES,
    interpret: bool = False,
):
    """Build the SPMD Pallas FP8 top-1 LM head over ``mesh`` (tp == world).

    Inputs (sharded on axis 0 across ``mesh``):
        x:      [world * T, width] bfloat16 (replicated rows per rank)
        w_pad:  [world * n_tiles, width, tile_n] fp8 if ``k_major_tiled``
                else [world * v_pad, width] fp8
        ws_pad: [world * v_pad] float32

    Outputs (sharded on axis 0 across ``mesh``):
        values: [world * T, 1] float32  (global top-1 BF16 logit, exact in f32)
        ids:    [world * T, 1] int32    (global token id, lowest on ties)
    """
    assert vocab % world == 0, f"vocab {vocab} not divisible by world {world}"
    assert tile_n % 128 == 0, f"tile_n {tile_n} must be a multiple of 128"
    assert vmem_limit_bytes <= (62 << 20), f"vmem_limit_bytes {vmem_limit_bytes} > 62 MiB"

    shard = vocab // world
    v_pad = padded_vocab_shard(shard, tile_n)
    n_tiles = v_pad // tile_n
    eff_depth = min(max(1, int(depth)), n_tiles)
    eff_unroll = int(unroll) if (unroll > 1 and n_tiles % int(unroll) == 0) else 1

    def local(x, w_pad, ws_pad):
        t = int(x.shape[0])
        t_pad = -(-t // 8) * 8

        def kernel(
            x_ref,
            w_hbm,
            ws_hbm,
            out_val_ref,
            out_id_ref,
            w_ring,
            ws_v,
            send_buf,
            recv_buf,
            sem_w,
            sem_ws,
            sem_send,
            sem_recv,
        ):
            me = lax.axis_index(_AXIS).astype(jnp.int32)

            # 1. Kick off weight-scale DMA + initial ring-buffer weight tile DMAs.
            c_ws = pltpu.make_async_copy(ws_hbm, ws_v, sem_ws.at[0])
            c_ws.start()

            def _w_slice(idx):
                if k_major_tiled:
                    return w_hbm.at[idx]
                return w_hbm.at[pl.ds(pl.multiple_of(idx * tile_n, 128), tile_n), :]

            for d in range(eff_depth):
                pltpu.make_async_copy(_w_slice(d), w_ring.at[d], sem_w.at[d]).start()

            # 2. Signal entry barrier now; wait right before remote DMA so barrier
            #    transit hides completely under the ~24 us vocab scan.
            barrier = pltpu.get_barrier_semaphore()
            for off in range(1, world):
                peer = jnp.mod(me + off, world)
                pl.semaphore_signal(
                    barrier, 1, device_id=(peer,), device_id_type=pl.DeviceIdType.MESH
                )

            # 3. Quantize x [t, width] -> x8 [t_pad, width] + x_scale [t_pad]
            #    while the prologue DMAs are in flight.
            xv = x_ref[...].astype(jnp.float32)
            if t_pad > t:
                xv = jnp.pad(xv, ((0, t_pad - t), (0, 0)))
            x_scale = jnp.maximum(jnp.max(jnp.abs(xv), axis=-1) / _FP8_MAX, 1e-12)
            # Default bf16(x8) x fp8(w) avoids tpu7x fp8 x fp8 dot drift (F-0135)
            # with max_abs=0.0; fp8_dot=True selects native fp8 x fp8 MXU.
            x_q8 = (xv / x_scale[:, None]).astype(jnp.float8_e4m3fn)
            x_q = x_q8 if fp8_dot else x_q8.astype(jnp.bfloat16)

            c_ws.wait()

            col_iota = lax.broadcasted_iota(jnp.int32, (t_pad, tile_n), 1)
            neg_inf = jnp.full((t_pad, tile_n), -jnp.inf, jnp.float32)

            # 4. Stream vocab tiles through VMEM ring with fused online (max, argmax).
            def _one_tile(ti, cur_max, cur_col):
                slot = ti % eff_depth
                pltpu.make_async_copy(
                    _w_slice(ti), w_ring.at[slot], sem_w.at[slot]
                ).wait()
                w_tile = w_ring[slot]
                if k_major_tiled:
                    acc = jnp.dot(x_q, w_tile, preferred_element_type=jnp.float32)
                else:
                    acc = lax.dot_general(
                        x_q,
                        w_tile,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )

                def issue_next():
                    nxt = ti + eff_depth
                    pltpu.make_async_copy(
                        _w_slice(nxt), w_ring.at[slot], sem_w.at[slot]
                    ).start()

                lax.cond(ti + eff_depth < n_tiles, issue_next, lambda: None)

                v0 = pl.multiple_of(ti * tile_n, 128)
                ws_tile = ws_v[pl.ds(v0, tile_n)]
                logits = (
                    (acc * x_scale[:, None] * ws_tile[None, :])
                    .astype(jnp.bfloat16)
                    .astype(jnp.float32)
                )
                if v_pad > shard:
                    logits = jnp.where(v0 + col_iota < shard, logits, neg_inf)

                tile_max = jnp.max(logits, axis=-1)
                is_max = logits == tile_max[:, None]
                tile_col = jnp.min(jnp.where(is_max, col_iota, tile_n), axis=-1) + v0
                better = tile_max > cur_max
                return (
                    jnp.where(better, tile_max, cur_max),
                    jnp.where(better, tile_col, cur_col),
                )

            def tile_step(bi, carry):
                cur_max, cur_col = carry
                for u in range(eff_unroll):
                    cur_max, cur_col = _one_tile(bi * eff_unroll + u, cur_max, cur_col)
                return cur_max, cur_col

            init_max = jnp.full((t_pad,), -jnp.inf, jnp.float32)
            init_col = jnp.zeros((t_pad,), jnp.int32)
            best_max, best_col = lax.fori_loop(
                0, n_tiles // eff_unroll, tile_step, (init_max, init_col)
            )

            # 5. Pack (max_f32_bits, local_col) -> [2, t_pad] int32 (96B payload at t=12)
            #    and exchange one-shot across all peers via remote DMA directly in VMEM.
            max_bits = lax.bitcast_convert_type(best_max, jnp.int32)
            packed = jnp.stack([max_bits, best_col], axis=0)
            send_buf[...] = packed
            recv_buf[me] = packed

            pl.semaphore_wait(barrier, world - 1)
            copies = []
            for off in range(1, world):
                peer = jnp.mod(me + off, world)
                copies.append(
                    pltpu.make_async_remote_copy(
                        send_buf,
                        recv_buf.at[me],
                        sem_send.at[off - 1],
                        sem_recv.at[off - 1],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                )
            for c in copies:
                c.start()
            for c in copies:
                c.wait()

            # 6. Global top-1 merge in rank order: lowest global id wins ties.
            slot0 = recv_buf[0]
            g_val = lax.bitcast_convert_type(slot0[0], jnp.float32)
            g_id = slot0[1]
            for r in range(1, world):
                slot_r = recv_buf[r]
                rv = lax.bitcast_convert_type(slot_r[0], jnp.float32)
                rc = slot_r[1]
                better = rv > g_val
                g_val = jnp.where(better, rv, g_val)
                g_id = jnp.where(better, r * shard + rc, g_id)

            out_val_ref[...] = g_val[:t, None]
            out_id_ref[...] = g_id[:t, None]

        w_ring_shape = (
            (eff_depth, width, tile_n)
            if k_major_tiled
            else (eff_depth, tile_n, width)
        )
        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
        interp = pltpu.InterpretParams(detect_races=True) if interpret else False
        call = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((t, 1), jnp.float32),
                jax.ShapeDtypeStruct((t, 1), jnp.int32),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(),
                in_specs=[vmem, hbm, hbm],
                out_specs=(vmem, vmem),
                scratch_shapes=[
                    pltpu.VMEM(w_ring_shape, jnp.float8_e4m3fn),
                    pltpu.VMEM((v_pad,), jnp.float32),
                    pltpu.VMEM((2, t_pad), jnp.int32),
                    pltpu.VMEM((world, 2, t_pad), jnp.int32),
                    pltpu.SemaphoreType.DMA((eff_depth,)),
                    pltpu.SemaphoreType.DMA((1,)),
                    pltpu.SemaphoreType.DMA((world - 1,)),
                    pltpu.SemaphoreType.DMA((world - 1,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=collective_id,
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            interpret=interp,
            name=(
                f"dsv41_fp8_lmhead_top1_{'km' if k_major_tiled else 'nm'}"
                f"_tn{tile_n}_d{eff_depth}"
                f"{'_fp8' if fp8_dot else ''}"
                f"{f'_u{eff_unroll}' if eff_unroll > 1 else ''}"
            ),
        )
        if not interpret:
            from sglang_tpu.pallas_hbm_pin import with_hbm_pins

            call = with_hbm_pins(call, (1, 2))
        return call(x, w_pad, ws_pad)

    w_spec = P(_AXIS, None, None) if k_major_tiled else P(_AXIS, None)

    def head(x, w_pad, ws_pad):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(_AXIS, None), w_spec, P(_AXIS)),
            out_specs=(P(_AXIS, None), P(_AXIS, None)),
            check_vma=False,
        )(x, w_pad, ws_pad)

    return head
