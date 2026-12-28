# SPDX-License-Identifier: Apache-2.0
"""Two-shot and TP8 hierarchical all-reduce for small and medium TPU payloads.

For TP8 payloads up to 1152 KiB per rank with ``cols % 512 == 0`` (decode/verify
up to bs=36 and MTP draft activations on a 2x2x1 tpu7x host), uses a 3-stage
hierarchical on-die D2D + dual-link 1-hop 2D torus butterfly kernel with a
weighted 3-peer split entry barrier (hiding 1-hop ICI barrier latency behind
Stage 1 D2D), dense sublane tile packing for ``rows < 16``, VREG-resident
unpacked arithmetic for ``rows <= 64`` (<= 512 KiB at H=4096 bf16),
16-row-stripped direct-to-scratch VPU loops for larger shapes (``rows > 64`` /
> 512 KiB), and single-f32 accumulation.
Smaller TP8 payloads where ``cols % 512 != 0`` (only ``cols % 256 == 0``) fall
back to the 4-chip ICI one-shot kernel up to 128 KiB, and larger or non-TP8
payloads up to 1152 KiB use the flat column reduce-scatter + all-gather
two-shot kernel at default VMEM.
TP8 payloads up to 96 KiB (``cols % 256 == 0``) are routed first to the 4-chip
ICI one-shot kernel with a weighted 4-peer split entry barrier, which beats the
2D butterfly at that size; everything above 96 KiB up to 1152 KiB keeps the
f32-wire butterfly.
"""

import functools

# Largest per-rank payload routed to this kernel instead of XLA's all-reduce.
# Extended to 1152 KiB (rows <= 144 at H=4096 bf16) so TP8 verify buckets
# bs=20, 24, 28, 32, 36 (640-1152 KiB) stay on the f32-wire Pallas 2D butterfly
# rather than falling back to slower SparseCore-offloaded XLA all-reduce.
TWOSHOT_ALL_REDUCE_MAX_BYTES = 1152 * 1024

# Largest per-rank payload routed first to the TP8 split-barrier 4-chip ICI
# one-shot kernel (rows <= 12 at H=4096 bf16: bs=1..3 verify, bs<=12 drafts).
# Measured on tpu7x 2x2x1: one-shot 9.26 us vs f32-wire 2D butterfly 9.56 us at
# bf16[12, 4096] = 96 KiB. Larger payloads keep the f32-wire butterfly.
HIER_ONESHOT_PREFERRED_MAX_BYTES = 96 * 1024

# Largest per-rank payload routed to the TP8 3-stage hierarchical D2D +
# dual-link 1-hop 2D butterfly kernel (rows <= 144 at H=4096 bf16).
HIER_BUTTERFLY_MAX_BYTES = TWOSHOT_ALL_REDUCE_MAX_BYTES

# Largest per-rank payload routed to the fallback 4-chip ICI one-shot kernel
# when cols % 512 != 0 (only cols % 256 == 0).
HIER_ONESHOT_MAX_BYTES = 128 * 1024

# Right-sized scoped VMEM budgets for the hierarchical kernels so XLA MSA keeps
# weight prefetches resident across all TP8 all-reduces instead of reserving the
# default 32 MiB. Declared IO + scratch VMEM is 7 * payload_bytes for unpacked
# bf16 shapes (~0.9 MiB at 128 KiB, ~3.5 MiB at 512 KiB, ~5.25 MiB at 768 KiB,
# ~7.0 MiB at 1024 KiB, ~7.875 MiB at 1152 KiB), and 16-row-stripped
# direct-to-scratch VPU loops keep temporary spills well below 1 MiB.
_HIER_VMEM_LIMIT_BYTES = 4 << 20
_HIER_LARGE_VMEM_LIMIT_BYTES = 8 << 20
_HIER_XLARGE_VMEM_LIMIT_BYTES = 12 << 20
_HIER_XXLARGE_VMEM_LIMIT_BYTES = 16 << 20
_HIER_XXXLARGE_VMEM_LIMIT_BYTES = 18 << 20

# Default 1-hop ICI XOR offsets in 1-D MESH order for a TPU v7x 2x2x1 host
# whose torch rank -> physical device assignment is [0, 1, 4, 5, 6, 7, 2, 3]:
#   me ^ 1 -> on-die partner (same chip, 600 GB/s D2D)
#   me ^ 2 -> 1-hop neighbor ((0,0)<->(0,1), (1,1)<->(1,0))
#   me ^ 6 -> 1-hop neighbor ((0,0)<->(1,0), (0,1)<->(1,1))
#   me ^ 4 -> 2-hop diagonal (never signaled or sent to)
DEFAULT_TP8_ICI_PEER_OFFSETS = (2, 6)


def _can_use_hier_d2d_2d_butterfly(
    rows: int, cols: int, itemsize: int, world_size: int
) -> bool:
    return (
        world_size == 8
        and cols % 512 == 0
        and 0 < rows * cols * itemsize <= HIER_BUTTERFLY_MAX_BYTES
    )


def _prefer_hier_d2d_4chip_oneshot(
    rows: int, cols: int, itemsize: int, world_size: int
) -> bool:
    return (
        world_size == 8
        and cols % 256 == 0
        and 0 < rows * cols * itemsize <= HIER_ONESHOT_PREFERRED_MAX_BYTES
    )


def _can_use_hier_d2d_4chip(
    rows: int, cols: int, itemsize: int, world_size: int
) -> bool:
    return (
        world_size == 8
        and cols % 256 == 0
        and 0 < rows * cols * itemsize <= HIER_ONESHOT_MAX_BYTES
    )


def _hier_vmem_limit(
    rows: int, cols: int, itemsize: int, *, dense_pack: bool = False
) -> int:
    payload_bytes = rows * cols * itemsize
    if payload_bytes <= HIER_ONESHOT_MAX_BYTES:
        base = _HIER_VMEM_LIMIT_BYTES
    elif payload_bytes <= 512 * 1024:
        base = _HIER_LARGE_VMEM_LIMIT_BYTES
    elif payload_bytes <= 768 * 1024:
        base = _HIER_XLARGE_VMEM_LIMIT_BYTES
    elif payload_bytes <= 1024 * 1024:
        base = _HIER_XXLARGE_VMEM_LIMIT_BYTES
    else:
        base = _HIER_XXXLARGE_VMEM_LIMIT_BYTES
    # Guard against pathologically wide, short shapes (e.g. [1, 65536] bf16)
    # where 16-row sublane padding on x_ref and out_ref dominates VMEM, and
    # guarantee >= 3 MiB headroom above all declared IO + scratch VMEM buffers.
    padded_rows = ((rows + 15) // 16) * 16
    io_vmem = 2 * padded_rows * cols * itemsize
    if dense_pack:
        # 4 dense-packed half-buffers (itemsize) + 8 dense-packed quarter-f32 buffers.
        declared_vmem = io_vmem + 2 * payload_bytes + 8 * rows * (cols // 4) * 4
    else:
        # 2 unpacked half-buffers (itemsize) + 8 unpacked quarter-f32 buffers.
        half_vmem = 2 * padded_rows * (cols // 2) * itemsize
        quarter_f32_vmem = 8 * padded_rows * (cols // 4) * 4
        declared_vmem = io_vmem + half_vmem + quarter_f32_vmem
    return max(base, declared_vmem + (3 << 20))


def _hier_d2d_2d_butterfly_kernel(
    x_ref,
    out_ref,
    d2d_s1_recv_ref,
    q0_send_ref,
    q1_send_ref,
    q0_s2a_recv_ref,
    q1_s2a_recv_ref,
    q0_x_ref,
    q1_y_ref,
    q0_s2b_recv_ref,
    q1_s2b_recv_ref,
    d2d_s3_send_ref,
    d2d_s1_send_sem,
    d2d_s1_recv_sem,
    s2a_q0_send_sem,
    s2a_q0_recv_sem,
    s2a_q1_send_sem,
    s2a_q1_recv_sem,
    s2b_q0_send_sem,
    s2b_q0_recv_sem,
    s2b_q1_send_sem,
    s2b_q1_recv_sem,
    d2d_s3_send_sem,
    d2d_s3_recv_sem,
    *packed_refs,
    rows: int,
    half: int,
    quarter: int,
    h_pack_rows: int,
    q_pack_rows: int,
    off_x: int,
    off_y: int,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    dense_pack = h_pack_rows > 0
    if dense_pack:
        d2d_s1_send_ref, d2d_s3_recv_ref = packed_refs
    # Keep the fast VREG-resident path for unpacked shapes up to 512 KiB
    # (rows <= 64 at H=4096 bf16, i.e., rows * half <= 128 Ki elements) and use
    # direct-to-scratch + 16-row-stripped VPU loops strictly for larger shapes
    # (rows > 64 / 640-1152 KiB) to avoid VMEM round-trip overhead on bs=4..16
    # while preventing VREG spills on bs=20..36.
    strip_large = (not dense_pack) and (rows > 64 or rows * half > 128 * 1024)

    me = lax.axis_index("model").astype(jnp.int32)
    half_bit = me & 1
    peer_bit = 1 - half_bit
    partner = me ^ 1
    x_peer = me ^ off_x
    y_peer = me ^ off_y
    mesh_id = pl.DeviceIdType.MESH

    # Weighted 3-peer 1-hop-only split entry barrier (zero 2-hop diagonal):
    # on-die partner (me ^ 1) signals weight 3; the two 1-hop ICI neighbors
    # (me ^ off_x, me ^ off_y) signal weight 1 each. Because 1 + 1 < 3,
    # wait(3) guarantees partner is resident before Stage 1 D2D, completely
    # overlapping the 1-hop ICI barrier flight behind Stage 1 D2D + f32 sum.
    # Race-free across consecutive calls sharing collective_id (including
    # mixed butterfly / oneshot / flat two-shot) because Stage 2b + Stage 3
    # create a causal dependency from every rank's Stage 2a to every rank's
    # exit, so no rank can enter call t+1 until all 8 ranks passed wait(2).
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 3, device_id=(partner,), device_id_type=mesh_id)
    pl.semaphore_signal(barrier, 1, device_id=(x_peer,), device_id_type=mesh_id)
    pl.semaphore_signal(barrier, 1, device_id=(y_peer,), device_id_type=mesh_id)

    own_col0 = pl.multiple_of(half_bit * half, 128)
    own_cols = pl.ds(own_col0, half)
    peer_cols = pl.ds(pl.multiple_of(peer_bit * half, 128), half)

    # Overlap dense sublane tile packing and f32 cast with D2D barrier signal.
    if dense_pack:
        d2d_s1_send_ref[...] = x_ref[:, peer_cols].reshape(h_pack_rows, 128)
        own_f32 = x_ref[:, own_cols].reshape(h_pack_rows, 128).astype(jnp.float32)
    elif strip_large:
        own_q0_cols = pl.ds(own_col0, quarter)
        own_q1_cols = pl.ds(pl.multiple_of(own_col0 + quarter, 128), quarter)
        # Strip VPU elementwise loops into 16-row (bf16/f32 tile-aligned) chunks
        # on larger shapes to prevent VREG spills into VMEM at 640-1152 KiB.
        row_slices = (
            tuple(pl.ds(r0, 16) for r0 in range(0, rows, 16))
            if rows >= 32 and rows % 16 == 0
            else (slice(None),)
        )
        # Cast directly into q0/q1_send_ref so no separate (rows, half) f32
        # temporary spills across Stage 1.
        for r in row_slices:
            q0_send_ref[r, :] = x_ref[r, own_q0_cols].astype(jnp.float32)
            q1_send_ref[r, :] = x_ref[r, own_q1_cols].astype(jnp.float32)
    else:
        own_f32 = x_ref[:, own_cols].astype(jnp.float32)

    pl.semaphore_wait(barrier, 3)

    # Stage 1: on-die D2D column-half reduce-scatter with partner = me ^ 1.
    # Keep the per-chip partial sum in float32 and split into quarters q0, q1
    # while the 1-hop ICI barrier signals finish in parallel.
    d2d_s1 = pltpu.make_async_remote_copy(
        d2d_s1_send_ref if dense_pack else x_ref.at[:, peer_cols],
        d2d_s1_recv_ref,
        d2d_s1_send_sem,
        d2d_s1_recv_sem,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_s1.start()
    d2d_s1.wait_recv()

    # Stage 2a: simultaneous dual-link 1-hop ICI exchange in float32:
    #   q0 <-> x_peer (me ^ off_x)  and  q1 <-> y_peer (me ^ off_y).
    s2a_q0 = pltpu.make_async_remote_copy(
        q0_send_ref,
        q0_s2a_recv_ref,
        s2a_q0_send_sem,
        s2a_q0_recv_sem,
        device_id=(x_peer,),
        device_id_type=mesh_id,
    )
    s2a_q1 = pltpu.make_async_remote_copy(
        q1_send_ref,
        q1_s2a_recv_ref,
        s2a_q1_send_sem,
        s2a_q1_recv_sem,
        device_id=(y_peer,),
        device_id_type=mesh_id,
    )
    if strip_large:
        for r in row_slices:
            q0_send_ref[r, :] = q0_send_ref[r, :] + d2d_s1_recv_ref[
                r, :quarter
            ].astype(jnp.float32)
        # Wait for both 1-hop ICI peers, then start s2a_q0 immediately so its
        # ICI flight overlaps with the q1 VPU addition.
        pl.semaphore_wait(barrier, 2)
        s2a_q0.start()
        for r in row_slices:
            q1_send_ref[r, :] = q1_send_ref[r, :] + d2d_s1_recv_ref[
                r, quarter:
            ].astype(jnp.float32)
        s2a_q1.start()
    else:
        if dense_pack:
            chip_f32 = own_f32 + d2d_s1_recv_ref[...].astype(jnp.float32)
            q0_send_ref[...] = chip_f32[:q_pack_rows, :]
            q1_send_ref[...] = chip_f32[q_pack_rows:, :]
        else:
            q0_send_ref[...] = own_f32[:, :quarter] + d2d_s1_recv_ref[
                :, :quarter
            ].astype(jnp.float32)
            q1_send_ref[...] = own_f32[:, quarter:] + d2d_s1_recv_ref[
                :, quarter:
            ].astype(jnp.float32)
        # Wait for both 1-hop ICI peers before writing into their VMEM scratch.
        pl.semaphore_wait(barrier, 2)
        s2a_q0.start()
        s2a_q1.start()

    # Stage 2b: orthogonal 1-hop ICI exchange into separate scratch buffers
    # (no mid-barrier needed). Issue s2b_q0 immediately after s2a_q0 arrives so
    # its DMA flight overlaps with s2a_q1 wait and q1_y VPU addition.
    s2a_q0.wait_recv()
    if strip_large:
        for r in row_slices:
            q0_x_ref[r, :] = q0_send_ref[r, :] + q0_s2a_recv_ref[r, :]
    else:
        q0_x_ref[...] = q0_send_ref[...] + q0_s2a_recv_ref[...]
    s2b_q0 = pltpu.make_async_remote_copy(
        q0_x_ref,
        q0_s2b_recv_ref,
        s2b_q0_send_sem,
        s2b_q0_recv_sem,
        device_id=(y_peer,),
        device_id_type=mesh_id,
    )
    s2b_q0.start()

    s2a_q1.wait_recv()
    if strip_large:
        for r in row_slices:
            q1_y_ref[r, :] = q1_send_ref[r, :] + q1_s2a_recv_ref[r, :]
    else:
        q1_y_ref[...] = q1_send_ref[...] + q1_s2a_recv_ref[...]
    s2b_q1 = pltpu.make_async_remote_copy(
        q1_y_ref,
        q1_s2b_recv_ref,
        s2b_q1_send_sem,
        s2b_q1_recv_sem,
        device_id=(x_peer,),
        device_id_type=mesh_id,
    )
    s2b_q1.start()

    # By IEEE-754 commutativity of f32 addition, all 4 chips produce bit-identical
    # (c0+c_x)+(c_y+c_xy) on q0 and (c0+c_y)+(c_x+c_xy) on q1.
    # Stage 3: single f32 -> bf16 rounding and on-die D2D half-swap with partner.
    if strip_large:
        s2b_q0.wait_recv()
        for r in row_slices:
            d2d_s3_send_ref[r, :quarter] = (
                q0_x_ref[r, :] + q0_s2b_recv_ref[r, :]
            ).astype(x_ref.dtype)
        s2b_q1.wait_recv()
        for r in row_slices:
            d2d_s3_send_ref[r, quarter:] = (
                q1_y_ref[r, :] + q1_s2b_recv_ref[r, :]
            ).astype(x_ref.dtype)
    else:
        s2b_q0.wait_recv()
        q0_tot = q0_x_ref[...] + q0_s2b_recv_ref[...]
        s2b_q1.wait_recv()
        q1_tot = q1_y_ref[...] + q1_s2b_recv_ref[...]
        concat_axis = 0 if dense_pack else 1
        reduced = jnp.concatenate([q0_tot, q1_tot], axis=concat_axis).astype(
            x_ref.dtype
        )
        d2d_s3_send_ref[...] = reduced

    d2d_s3 = pltpu.make_async_remote_copy(
        d2d_s3_send_ref,
        d2d_s3_recv_ref if dense_pack else out_ref.at[:, own_cols],
        d2d_s3_send_sem,
        d2d_s3_recv_sem,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_s3.start()
    if dense_pack:
        out_ref[:, own_cols] = reduced.reshape(rows, half)
    elif strip_large:
        for r in row_slices:
            out_ref[r, own_cols] = d2d_s3_send_ref[r, :]
    else:
        out_ref[:, own_cols] = reduced
    d2d_s3.wait_recv()
    if dense_pack:
        out_ref[:, peer_cols] = d2d_s3_recv_ref[...].reshape(rows, half)

    # Drain all outgoing send semaphores before exit so no DMA still reads VMEM.
    d2d_s1.wait_send()
    s2a_q0.wait_send()
    s2a_q1.wait_send()
    s2b_q0.wait_send()
    s2b_q1.wait_send()
    d2d_s3.wait_send()


def _hier_d2d_2d_butterfly_all_reduce(
    x,
    *,
    collective_id: int = 7,
    ici_peer_offsets: tuple[int, int] | None = None,
):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    off_x, off_y = (
        DEFAULT_TP8_ICI_PEER_OFFSETS
        if ici_peer_offsets is None
        else ici_peer_offsets
    )
    if off_x not in (2, 4, 6) or off_y not in (2, 4, 6) or off_x == off_y:
        raise ValueError(
            f"ici_peer_offsets must be two distinct values from (2, 4, 6), got {(off_x, off_y)}"
        )

    rows, cols = x.shape
    itemsize = jnp.dtype(x.dtype).itemsize
    half = cols // 2
    quarter = cols // 4
    # Dense-pack rows < 16 whenever the half fills whole (16, 128) bf16 tiles,
    # which equivalently means each quarter fills whole (8, 128) f32 tiles
    # (covers every rows=1..15 at cols=4096, including bs=1 draft T=1).
    dense_pack = (
        rows < 16 and itemsize >= 2 and (rows * half) % (16 * 128) == 0
    )
    h_pack_rows = (rows * half) // 128 if dense_pack else 0
    q_pack_rows = h_pack_rows // 2
    half_shape = (h_pack_rows, 128) if dense_pack else (rows, half)
    quarter_shape = (q_pack_rows, 128) if dense_pack else (rows, quarter)

    scratch_shapes = [
        pltpu.VMEM(half_shape, x.dtype),
        pltpu.VMEM(quarter_shape, jnp.float32),
        pltpu.VMEM(quarter_shape, jnp.float32),
        pltpu.VMEM(quarter_shape, jnp.float32),
        pltpu.VMEM(quarter_shape, jnp.float32),
        pltpu.VMEM(quarter_shape, jnp.float32),
        pltpu.VMEM(quarter_shape, jnp.float32),
        pltpu.VMEM(quarter_shape, jnp.float32),
        pltpu.VMEM(quarter_shape, jnp.float32),
        pltpu.VMEM(half_shape, x.dtype),
        *(pltpu.SemaphoreType.DMA for _ in range(12)),
    ]
    if dense_pack:
        scratch_shapes.extend(
            [
                pltpu.VMEM(half_shape, x.dtype),
                pltpu.VMEM(half_shape, x.dtype),
            ]
        )

    kernel = functools.partial(
        _hier_d2d_2d_butterfly_kernel,
        rows=rows,
        half=half,
        quarter=quarter,
        h_pack_rows=h_pack_rows,
        q_pack_rows=q_pack_rows,
        off_x=off_x,
        off_y=off_y,
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, cols), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_hier_vmem_limit(
                rows, cols, itemsize, dense_pack=dense_pack
            ),
            disable_bounds_checks=True,
        ),
        name=(
            "hier_d2d_2d_butterfly_all_reduce_tp8_packed"
            if dense_pack
            else "hier_d2d_2d_butterfly_all_reduce_tp8"
        ),
    )(x)


def _hier_d2d_4chip_oneshot_kernel(
    x_ref,
    out_ref,
    d2d_s1_recv_ref,
    chip_ref,
    gather_ref,
    d2d_s3_send_ref,
    d2d_s1_send_sem,
    d2d_s1_recv_sem,
    ici_send_sem,
    ici_recv_sem,
    d2d_s3_send_sem,
    d2d_s3_recv_sem,
    *packed_refs,
    rows: int,
    half: int,
    pack_rows: int,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    dense_pack = pack_rows > 0
    if dense_pack:
        d2d_s1_send_ref, d2d_s3_recv_ref = packed_refs

    me = lax.axis_index("model").astype(jnp.int32)
    chip = me // 2
    half_bit = me & 1
    peer_bit = 1 - half_bit
    partner = me ^ 1
    mesh_id = pl.DeviceIdType.MESH

    # Weighted 4-peer split entry barrier over only the actual DMA peers:
    # on-die partner (me ^ 1) signals weight 4 and the 3 remote-chip same-bit
    # cores (me ^ 2, me ^ 4, me ^ 6) signal weight 1 each (7 total). Since
    # 1 + 1 + 1 < 4, wait(4) before Stage 1 guarantees partner is resident
    # while overlapping the remote ICI barrier flight (including the 2-hop
    # diagonal) with dense pack, Stage 1 on-die D2D, and the chip_ref f32 sum;
    # wait(3) before Stage 2 ensures all 3 remote peers are resident before ICI
    # DMAs. Race-free across consecutive calls sharing collective_id (including
    # mixed oneshot / butterfly / flat two-shot) because Stage 2 and Stage 3
    # prevent any other rank from exiting call t before this rank passes wait(3).
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(
        barrier,
        4,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    for off in (2, 4, 6):
        pl.semaphore_signal(
            barrier,
            1,
            device_id=(me ^ off,),
            device_id_type=mesh_id,
        )

    own_cols = pl.ds(pl.multiple_of(half_bit * half, 128), half)
    peer_cols = pl.ds(pl.multiple_of(peer_bit * half, 128), half)

    # Overlap dense sublane tile packing and f32 cast with D2D barrier signal.
    if dense_pack:
        d2d_s1_send_ref[...] = x_ref[:, peer_cols].reshape(pack_rows, 128)
        own_f32 = x_ref[:, own_cols].reshape(pack_rows, 128).astype(jnp.float32)
    else:
        own_f32 = x_ref[:, own_cols].astype(jnp.float32)

    pl.semaphore_wait(barrier, 4)

    # Stage 1: on-die D2D column-half reduce-scatter with partner = me ^ 1.
    # Keep the per-chip partial sum in float32 (no intermediate bf16 rounding).
    d2d_s1 = pltpu.make_async_remote_copy(
        d2d_s1_send_ref if dense_pack else x_ref.at[:, peer_cols],
        d2d_s1_recv_ref,
        d2d_s1_send_sem,
        d2d_s1_recv_sem,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_s1.start()
    d2d_s1.wait_recv()
    chip_ref[...] = own_f32 + d2d_s1_recv_ref[...].astype(jnp.float32)

    # Wait for all 3 remote-chip same-bit peers before writing into their
    # gather_ref VMEM scratch.
    pl.semaphore_wait(barrier, 3)

    # Stage 2: single-round-trip 4-chip ICI one-shot in float32 across the
    # same-bit cores on the 3 remote chips, summed in fixed chip order 0..3.
    ici_copies = []
    for off in (2, 4, 6):
        c = pltpu.make_async_remote_copy(
            chip_ref,
            gather_ref.at[chip],
            ici_send_sem,
            ici_recv_sem,
            device_id=(me ^ off,),
            device_id_type=mesh_id,
        )
        c.start()
        ici_copies.append(c)
    gather_ref[chip] = chip_ref[...]
    for c in ici_copies:
        c.wait_recv()
    total = (gather_ref[0] + gather_ref[1]) + (gather_ref[2] + gather_ref[3])

    # Stage 3: on-die D2D half-swap of the single-rounded reduced output.
    reduced = total.astype(x_ref.dtype)
    d2d_s3_send_ref[...] = reduced
    d2d_s3 = pltpu.make_async_remote_copy(
        d2d_s3_send_ref,
        d2d_s3_recv_ref if dense_pack else out_ref.at[:, own_cols],
        d2d_s3_send_sem,
        d2d_s3_recv_sem,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_s3.start()
    if dense_pack:
        out_ref[:, own_cols] = reduced.reshape(rows, half)
    else:
        out_ref[:, own_cols] = reduced
    d2d_s3.wait_recv()
    if dense_pack:
        out_ref[:, peer_cols] = d2d_s3_recv_ref[...].reshape(rows, half)

    # Drain all outgoing send semaphores before exit so no DMA still reads VMEM.
    d2d_s1.wait_send()
    for c in ici_copies:
        c.wait_send()
    d2d_s3.wait_send()


def _hier_d2d_4chip_oneshot_all_reduce(x, *, collective_id: int = 7):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, cols = x.shape
    half = cols // 2
    dense_pack = rows < 16 and (rows * half) % (16 * 128) == 0
    pack_rows = (rows * half) // 128 if dense_pack else 0
    buf_shape = (pack_rows, 128) if dense_pack else (rows, half)

    scratch_shapes = [
        pltpu.VMEM(buf_shape, x.dtype),
        pltpu.VMEM(buf_shape, jnp.float32),
        pltpu.VMEM((4, *buf_shape), jnp.float32),
        pltpu.VMEM(buf_shape, x.dtype),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
    ]
    if dense_pack:
        scratch_shapes.extend(
            [
                pltpu.VMEM(buf_shape, x.dtype),
                pltpu.VMEM(buf_shape, x.dtype),
            ]
        )

    kernel = functools.partial(
        _hier_d2d_4chip_oneshot_kernel,
        rows=rows,
        half=half,
        pack_rows=pack_rows,
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, cols), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_HIER_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        name=(
            "hier_d2d_4chip_oneshot_all_reduce_tp8_packed"
            if dense_pack
            else "hier_d2d_4chip_oneshot_all_reduce_tp8"
        ),
    )(x)


def _twoshot_all_reduce_kernel(
    x_ref,
    out_ref,
    scatter_ref,
    own_ref,
    scatter_send,
    scatter_receive,
    gather_send,
    gather_receive,
    *,
    world_size: int,
    chunk: int,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    me = lax.axis_index("model").astype(jnp.int32)
    # Peers write into this kernel's VMEM, so every device must be resident before any send.
    barrier = pltpu.get_barrier_semaphore()
    for offset in range(1, world_size):
        pl.semaphore_signal(
            barrier,
            1,
            device_id=(jnp.mod(me + offset, world_size),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, world_size - 1)

    def columns(rank):
        return pl.ds(pl.multiple_of(rank * chunk, 128), chunk)

    def exchange(source, slot_of_offset, send, receive):
        # Symmetric pairing: what this device receives from (me - offset) lands in the slot
        # it sends to (me + offset) under, with the same semaphore index.
        copies = []
        for offset in range(1, world_size):
            peer = jnp.mod(me + offset, world_size)
            copy = pltpu.make_async_remote_copy(
                source(peer),
                slot_of_offset(offset),
                send.at[offset - 1],
                receive.at[offset - 1],
                device_id=(peer,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()

    # Reduce-scatter: column chunk `peer` of this partial goes to `peer`, summed there in f32.
    exchange(
        lambda peer: x_ref.at[:, columns(peer)],
        lambda offset: scatter_ref.at[offset - 1],
        scatter_send,
        scatter_receive,
    )
    total = x_ref[:, columns(me)].astype(jnp.float32)
    for slot in range(world_size - 1):
        total = total + scatter_ref[slot].astype(jnp.float32)
    own_ref[...] = total.astype(own_ref.dtype)
    out_ref[:, columns(me)] = own_ref[...]
    # All-gather: this device's reduced chunk goes to the same columns of every peer's output.
    exchange(
        lambda peer: own_ref,
        lambda offset: out_ref.at[:, columns(me)],
        gather_send,
        gather_receive,
    )


def twoshot_all_reduce(
    x,
    *,
    world_size: int,
    collective_id: int = 7,
    ici_peer_offsets: tuple[int, int] | None = None,
):
    """Sum ``x`` [m, n] over the ``model`` mesh axis, accumulating in f32.

    Every device gets the same rounded total. ``n`` must be a multiple of
    ``128 * world_size``.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, cols = x.shape
    itemsize = jnp.dtype(x.dtype).itemsize
    if _prefer_hier_d2d_4chip_oneshot(rows, cols, itemsize, world_size):
        return _hier_d2d_4chip_oneshot_all_reduce(x, collective_id=collective_id)
    if _can_use_hier_d2d_2d_butterfly(rows, cols, itemsize, world_size):
        return _hier_d2d_2d_butterfly_all_reduce(
            x,
            collective_id=collective_id,
            ici_peer_offsets=ici_peer_offsets,
        )
    if _can_use_hier_d2d_4chip(rows, cols, itemsize, world_size):
        return _hier_d2d_4chip_oneshot_all_reduce(x, collective_id=collective_id)

    chunk = cols // world_size
    kernel = functools.partial(
        _twoshot_all_reduce_kernel, world_size=world_size, chunk=chunk
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, cols), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((world_size - 1, rows, chunk), x.dtype),
            pltpu.VMEM((rows, chunk), x.dtype),
            pltpu.SemaphoreType.DMA((world_size - 1,)),
            pltpu.SemaphoreType.DMA((world_size - 1,)),
            pltpu.SemaphoreType.DMA((world_size - 1,)),
            pltpu.SemaphoreType.DMA((world_size - 1,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=f"twoshot_all_reduce_tp{world_size}",
    )(x)
