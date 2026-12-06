# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: src/vllm_torchtpu/megakernel/kimi_k3/kernels/prefill_moe/moe_down_valu.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Portions of this file are modified copies of code Copyright 2026 Google LLC,
# licensed under the Apache License, Version 2.0, from
# vllm_torchtpu/kernels/megablox/gmm_v2.py.
"""MXFP4 down, weighted token accumulation, and pipelined reduce-scatter.

The 8K window's route-overflow down projection. While the MXU produces tile
n, VALU accumulates tile n-1 in packed token layout. Completed column-block
subtotals feed the ring directly from VMEM; the previous block's ring
advances between tiles of the next down block. Products and local subtotals
round to BF16; token weighting and the ring use FP32.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.k3_programs.kimi_k3.kernels import prefill_megakernel as k

TOKENS = 8192  # the window whose routes can overflow the fused MoE's metadata
COMPACT_ROWS = 32768  # product rows of the compact variant's SMEM metadata


def ring_step(
    tables_ref,
    x_ref,
    o_ref,
    send_sems,
    recv_sems,
    credits,
    store_sem,
    payload,
    received,
    *,
    streams,
    buffers,
    step,
):
    tile = 0
    rank = lax.axis_index("k3_sp")
    descriptors = []
    positions = [tables_ref[f, 0, rank] for f in range(3)]

    def ring_coords(pos, family):
        peer = tables_ref[family, 1, pos]
        return (peer,)

    @pl.when(step == 0)
    def enter():
        peers = [
            ring_coords((positions[f] + direction) % 32, jnp.int32(f))
            for f in range(3)
            for direction in (-1, 1)
        ]
        sem = pltpu.get_barrier_semaphore()
        for peer in peers:
            pl.semaphore_signal(
                sem, 1, device_id=peer, device_id_type=pl.DeviceIdType.MESH
            )
        pl.semaphore_wait(sem, len(peers))

        @functools.partial(pl.run_scoped, ready=pltpu.SemaphoreType.REGULAR)
        def initialized(ready):
            for peer in peers:
                pl.semaphore_signal(
                    ready, 1, device_id=peer, device_id_type=pl.DeviceIdType.MESH
                )
            pl.semaphore_wait(ready, len(peers))

    for stream, region in enumerate(streams):
        begin, size, col_begin, width = region
        cols = pl.ds(col_begin, width)
        family = stream // 2 % 3
        direction = -1 if stream % 2 == 0 else 1
        position = positions[family]
        target = ring_coords((position + direction) % 32, jnp.int32(family))
        source = ring_coords((position - direction) % 32, jnp.int32(family))
        owner_mesh = ring_coords(
            (position - direction * (step + 1)) % 32, jnp.int32(family)
        )[0]
        owner = tables_ref[family, 2, owner_mesh]
        rows = pl.ds(begin, size)
        source_rows = pl.ds(
            owner * o_ref.shape[0] + tile * payload.shape[0] + begin, size
        )
        descriptors.append((target, source, rows, cols, source_rows))
    for stream, (target, source, rows, cols, source_rows) in enumerate(descriptors):

        def local_value(cols=cols, source_rows=source_rows):
            return (
                x_ref.reshape(x_ref.shape[0], o_ref.shape[1])
                .at[source_rows, cols][...]
                .astype(payload.dtype)
            )

        def remote(index, rows=rows, cols=cols, stream=stream, target=target):
            return pltpu.make_async_remote_copy(
                payload.at[rows, cols],
                received.at[index % buffers, rows, cols],
                send_sems.at[stream],
                recv_sems.at[index % buffers, stream],
                device_id=target,
                device_id_type=pl.DeviceIdType.MESH,
            )

        @pl.when(step > 0)
        def wait(remote=remote):
            remote(step - 1).wait()

        @pl.when(step == 0)
        def seed(rows=rows, cols=cols, local_value=local_value):
            payload.at[rows, cols][...] = local_value()

        @pl.when(step > 0)
        def add(
            rows=rows, cols=cols, stream=stream, source=source, local_value=local_value
        ):
            payload.at[rows, cols][...] = (
                local_value() + received.at[(step - 1) % buffers, rows, cols][...]
            )
            pl.semaphore_signal(
                credits.at[stream],
                1,
                device_id=source,
                device_id_type=pl.DeviceIdType.MESH,
            )

        @pl.when(step < 31)
        def forward(remote=remote, stream=stream):
            @pl.when(step >= buffers)
            def acquire():
                pl.semaphore_wait(credits.at[stream], 1)

            remote(step).start()

        @pl.when(step == 31)
        def finish(rows=rows, cols=cols, stream=stream):
            pl.semaphore_wait(credits.at[stream], buffers)

    @pl.when(step == 31)
    def store_complete_shard():
        output = pltpu.make_async_copy(payload, o_ref, store_sem)
        output.start()
        output.wait()


def down_valu(
    x,
    rhs,
    scales,
    counts,
    destinations,
    probabilities,
    tables,
    layer,
    *,
    stream_metadata,
):
    """Complete BF16 products are immediately combined with FP32 routing weights.

    Destination metadata follows expert-major product rows. There is one writer
    per local token accumulator. Columns share one bounded accumulator; only
    complete local subtotals are rounded to BF16 for the ring, whose running
    sum and reduced output are FP32. The compact variant reads the routes of
    the first ``COMPACT_ROWS`` product rows from SMEM; ``stream_metadata``
    streams 8K-row route chunks of every row through a two-chunk cache.
    """
    tokens, tm, tn, unroll = TOKENS, 256, 896, 32
    ring_dtype = jnp.float32
    metadata_cache_rows = 8192 if stream_metadata else 0
    rows, width = (x.shape[0] if stream_metadata else COMPACT_ROWS, rhs.shape[-1])
    assert rows <= x.shape[0]
    localrows = tokens // 32
    assert width % tn == 0
    limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.98)
    offset = jnp.zeros((1,), jnp.int32)
    cfg = k.make_gmm_configs(
        jax.ShapeDtypeStruct((rows, x.shape[-1]), x.dtype),
        jax.ShapeDtypeStruct(rhs.shape[1:], rhs.dtype),
        jax.ShapeDtypeStruct(scales.shape[1:], scales.dtype),
        counts,
        offset,
        vmem_limit_bytes=limit,
    )
    cfg = dataclasses.replace(
        cfg, tiles=dataclasses.replace(cfg.tiles, tile_m=tm, tile_n=tn)
    )
    sub = cfg.dims.size_lhs_sublane
    max_gm = cfg.dims.size_group + pl.cdiv(rows, tm) - 1
    regions = k._regions(localrows, tn)
    streams = len(regions)
    store_tile = 128
    # Cache adjacent 8K metadata chunks across product and column tiles.
    route_chunk = 8192
    route_span = route_chunk + tm

    def kernel(
        counts,
        offset,
        layer,
        tables,
        destinations,
        probabilities,
        x,
        w,
        out,
        subtotals,
        partial,
        acc,
        metadata,
        y,
        packed,
        sums,
        cast,
        sum_sem,
        loads,
        sends,
        receives,
        credits,
        stores,
        localbuf,
        payload,
        rx,
        state,
        subtotal_vmem,
        dest_tiles,
        prob_tiles,
        route_sem,
        route_tags,
    ):
        w = dataclasses.replace(
            w, weight=w.weight.at[layer[0]], scale=w.scale.at[layer[0]]
        )
        w = dataclasses.replace(w, weight=w.weight.bitcast(jnp.float4_e2m1fn))
        active_ng = k.fill_metadata(counts, offset, metadata, cfgs=cfg)

        @pl.when(active_ng == 0)
        def empty_metadata():
            metadata.gm_id_to_group_id[0] = 0
            metadata.gm_id_to_m_offset[0] = 0
            metadata.gm_id_to_m_offset[1] = 0

        # Empty ranks retain the same collective call sites as active ranks.
        # A separate empty-rank ring branch can allocate different semaphores.
        ng = jnp.maximum(active_ng, 1)
        (xs, ws), _ = k.generate_block_specs(metadata, cfg)
        state[0] = 0
        if stream_metadata:
            route_tags[0] = -1
            route_tags[1] = -1

        def advance(stop, block):
            @pl.loop(state[0], stop)
            def hop(step):
                ring_step(
                    tables,
                    subtotal_vmem,
                    out.at[:, pl.ds(block * tn, tn)],
                    sends,
                    receives,
                    credits,
                    stores,
                    payload,
                    rx,
                    streams=regions,
                    buffers=2,
                    step=step,
                )

            state[0] = stop

        def emit_subtotals(n):
            @pl.loop(0, tokens // store_tile)
            def block(b):
                cast[...] = (
                    sums[pl.ds(b * store_tile, store_tile)]
                    .reshape(store_tile, tn)
                    .astype(jnp.bfloat16)
                )
                subtotal_vmem.at[pl.ds(b * store_tile, store_tile)][...] = cast[...]

        def route(tile_g, i):
            if stream_metadata:
                chunk = metadata.gm_id_to_m_offset[tile_g] // route_chunk
                begin = chunk * route_chunk
                return (
                    dest_tiles[chunk % 2, i - begin],
                    prob_tiles[chunk % 2, i - begin],
                )
            return (destinations[i], probabilities[i])

        def consume(tile_g, source, first=0):
            start = metadata.gm_id_to_m_offset[tile_g]
            end = metadata.gm_id_to_m_offset[tile_g + 1]
            begin = start // sub * sub
            start = jnp.minimum(start + first, end)

            def update(i):
                dest, weight = route(tile_g, i)
                value = source.at[pl.ds(i - begin, 1)][...].astype(jnp.float32)
                target = sums.at[pl.ds(dest, 1)]
                target[...] = target[...] + value * weight

            full = (end - start) // unroll

            @pl.loop(0, full)
            def chunk(b):
                for u in range(unroll):
                    update(start + b * unroll + u)

            @pl.loop(start + full * unroll, end)
            def tail(i):
                update(i)

        def inner(x, w, metadata):
            g, n = (pl.program_id(1), pl.program_id(0))
            if stream_metadata:
                chunk = metadata.gm_id_to_m_offset[g] // route_chunk
                # The previous tile's chunk is read as well; the cache tags
                # decide whether the chunk is loaded.
                _ = metadata.gm_id_to_m_offset[jnp.maximum(g - 1, 0)] // route_chunk
                missing = route_tags[chunk % 2] != chunk

                @pl.when(missing)
                def load_routes():
                    begin = chunk * route_chunk
                    copies = (
                        pltpu.make_async_copy(
                            destinations.at[pl.ds(begin, route_span)],
                            dest_tiles.at[chunk % 2],
                            route_sem,
                        ),
                        pltpu.make_async_copy(
                            probabilities.at[pl.ds(begin, route_span)],
                            prob_tiles.at[chunk % 2],
                            route_sem,
                        ),
                    )
                    for cp in copies:
                        cp.start()
                    for cp in copies:
                        cp.wait()
                    route_tags[chunk % 2] = chunk

            @pl.when(g == 0)
            def clear():
                sums[...] = jnp.zeros(sums.shape, jnp.float32)

            @pl.when(n > 0)
            def progress():
                advance(jnp.minimum(32, (g + 1) * 32 // ng), n - 1)

            current = packed.at[g % 2]
            previous = packed.at[(g + 1) % 2]
            previous_g = jnp.maximum(g - 1, 0)
            panel_count = pl.cdiv(tn, pltpu.get_tpu_info().mxu_column_size)

            # These callbacks issue VALU work between MXU panel issue/use.
            # Ping-pong output banks keep the previous tile live throughout.
            def overlap_work(panel):
                start = metadata.gm_id_to_m_offset[previous_g]
                end = metadata.gm_id_to_m_offset[previous_g + 1]
                begin = start // sub * sub
                for row in range(unroll):
                    offset = panel * unroll + row
                    i = jnp.minimum(start + offset, end - 1)
                    dest, prob = route(previous_g, i)
                    weight = jnp.where((g > 0) & (start + offset < end), prob, 0)
                    value = previous.at[pl.ds(i - begin, 1)][...].astype(jnp.float32)
                    target = sums.at[pl.ds(dest, 1)]
                    target[...] = target[...] + value * weight

            @pl.when(g == 0)
            def initialize_previous():
                previous[...] = jnp.zeros(previous.shape, previous.dtype)

            @pl.when(active_ng > 0)
            def product():
                packed_inner_kernel(
                    x, w, current, metadata, cfgs=cfg, overlap_work=overlap_work
                )

            @pl.when(g > 0)
            def previous_tail():
                consume(previous_g, previous, panel_count * unroll)

            @pl.when(g == ng - 1)
            def finish():
                consume(g, current)

                @pl.when(n > 0)
                def previous():
                    advance(jnp.int32(32), n - 1)

                emit_subtotals(n)
                state[0] = 0

                @pl.when(n == width // tn - 1)
                def last():
                    advance(jnp.int32(32), n)

        pltpu.emit_pipeline(
            inner, grid=(width // tn, ng, 1), in_specs=(xs, ws), out_specs=()
        )(x.reshape(-1, sub, x.shape[-1]), w, scratches=(metadata,))

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((localrows, width), ring_dtype),
            jax.ShapeDtypeStruct((tokens, tn), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4 if stream_metadata else 6,
            in_specs=((hbm, hbm) if stream_metadata else ())
            + (hbm, k.WeightsRef(weight=hbm, scale=hbm)),
            out_specs=(hbm, hbm),
            scratch_shapes=(
                None,
                pltpu.VMEM((tm, tn), jnp.float32),
                k.MetadataRef(
                    gm_id_to_group_id=pltpu.SMEM((max_gm,), jnp.int32),
                    gm_id_to_m_offset=pltpu.SMEM((max_gm + 1,), jnp.int32),
                ),
                None,
                pltpu.VMEM((2,) + (tm, 2, tn // 2), x.dtype),
                pltpu.VMEM((tokens, 2, tn // 2), jnp.float32),
                pltpu.VMEM((store_tile, tn), x.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((2, streams)),
                pltpu.SemaphoreType.REGULAR((streams,)),
                pltpu.SemaphoreType.DMA,
                None,
                pltpu.VMEM((localrows, tn), ring_dtype),
                pltpu.VMEM((2, localrows, tn), ring_dtype),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.VMEM((tokens, tn), x.dtype),
                pltpu.SMEM((2, route_span), jnp.int32) if stream_metadata else None,
                pltpu.SMEM((2, route_span), jnp.float32) if stream_metadata else None,
                pltpu.SemaphoreType.DMA if stream_metadata else None,
                pltpu.SMEM((2,), jnp.int32) if stream_metadata else None,
            ),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=77, vmem_limit_bytes=limit),
        name=(
            f"down_valu_spread_m{tm}_n{tn}_u{unroll}_v1_b0_p1_f0_h0_g1_c0_x1_z1_r0_d1"
            f"_o1_mc{metadata_cache_rows}"
        ),
    )
    return call(
        counts,
        offset,
        layer,
        jnp.asarray(tables, jnp.int32),
        jnp.pad(destinations, (0, route_span)) if stream_metadata else destinations,
        jnp.pad(probabilities, (0, route_span)) if stream_metadata else probabilities,
        x,
        k.WeightsRef(weight=rhs, scale=scales),
    )[0]


def packed_inner_kernel(
    tiled_lhs_ref: jax.Array,
    tiled_rhs_ref: k.WeightsRef,
    tiled_out_ref: jax.Array,
    metadata_ref: k.MetadataRef,
    *,
    cfgs: k.GmmConfigs,
    overlap_work,
):
    """``prefill_megakernel.inner_kernel``'s arithmetic and row buckets for one
    full-K step, with a direct packed final store.

    Each valid expert row is consumed immediately, so no adjacent-group
    sublane carry is needed. Output is [tile_m, 2, tile_n // 2]. Products
    round to BF16 before the caller's FP32 routing weighting; ``overlap_work``
    runs between the MXU panels.
    """
    assert cfgs.dims.size_k == cfgs.tiles.tile_k
    assert cfgs.fuse_act is None
    gm_id = pl.program_id(1)
    m_start = metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
    m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane
    m_start_local = m_start - m_offset
    m_end_local = m_end - m_offset

    def _matmul(bucket_m: int):
        mxu_size = pltpu.get_tpu_info().mxu_column_size
        tiled_lhs = tiled_lhs_ref.reshape(-1, cfgs.tiles.tile_k)[:bucket_m]
        tiled_rhs = tiled_rhs_ref.get_weight()
        rhs_tile_n = tiled_rhs.shape[1]
        rhs_qbs = cfgs.rhs_cfgs.quant_block_size
        tiled_rhs_scale = tiled_rhs_ref.get_scale(replicate_size=rhs_qbs).astype(
            cfgs.lhs_cfgs.dtype
        )
        num_blocks = cfgs.num_quant_blocks_per_tile_k
        tiled_rhs_dequant = tiled_rhs.astype(cfgs.lhs_cfgs.dtype).reshape(
            num_blocks, rhs_qbs, rhs_tile_n
        )
        tiled_rhs_dequant = tiled_rhs_dequant * tiled_rhs_scale
        tiled_rhs = tiled_rhs_dequant.reshape(cfgs.tiles.tile_k, rhs_tile_n)
        acc_list = []
        for start_n in range(0, rhs_tile_n, mxu_size):
            end_n = min(rhs_tile_n, start_n + mxu_size)
            col_size = end_n - start_n
            acc_n = jnp.zeros((bucket_m, col_size), dtype=cfgs.acc_dtype)
            block_acc = jnp.matmul(
                tiled_lhs[:, 0 : cfgs.tiles.tile_k],
                tiled_rhs[0 : cfgs.tiles.tile_k, start_n:end_n],
                preferred_element_type=jnp.float32,
            ).astype(cfgs.acc_dtype)
            overlap_work(start_n // mxu_size)
            acc_n += block_acc
            acc_list.append(acc_n)
        acc = jnp.concatenate(acc_list, axis=1)
        acc_m = acc.shape[0]
        iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
        mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
        acc_masked = jnp.where(mask, acc, 0)
        tiled_out_ref[:acc_m] = acc_masked.astype(tiled_out_ref.dtype).reshape(
            acc_m, 2, cfgs.tiles.tile_n // 2
        )

    def run_matmul_step(bucket_idx: int):
        bucket_m = cfgs.tiles.bucket_base * (bucket_idx + 1)
        with jax.named_scope(f"bm{bucket_m}_fragment"):
            _matmul(bucket_m)

    branches = []
    for bucket_idx in range(cfgs.tiles.tile_m // cfgs.tiles.bucket_base):
        branches.append(functools.partial(run_matmul_step, bucket_idx=bucket_idx))
    bucket_idx = m_end_local // cfgs.tiles.bucket_base
    lax.switch(bucket_idx, branches)


def down_valu_compact(
    x, rhs, scales, counts, destinations, probabilities, tables, layer, global_route_max
):
    """Uniform compact-prefix fast path with an exact, uncapped overflow path.

    All ranks must select the same collective-containing branch: the caller
    supplies the maximum of the globally replicated route counts. The full
    activation buffer stays in HBM; only the scalar metadata prefix is
    bounded. Overflow never drops routes.
    """
    return lax.cond(
        global_route_max <= COMPACT_ROWS,
        lambda: down_valu(
            x,
            rhs,
            scales,
            counts,
            destinations[:COMPACT_ROWS],
            probabilities[:COMPACT_ROWS],
            tables,
            layer,
            stream_metadata=False,
        ),
        lambda: down_valu(
            x,
            rhs,
            scales,
            counts,
            destinations,
            probabilities,
            tables,
            layer,
            stream_metadata=True,
        ),
    )
