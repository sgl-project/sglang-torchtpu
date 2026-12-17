# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout-2 sequence-parallel prefill: the row collectives (JAX side).

Under SGLANG_TPU_DSV41_L2_SP_PREFILL (models/deepseek_v41/sp_prefill.py) each of
the TP8 layout's ranks owns ``rows / W`` contiguous rows of a prefill chunk between
layers. Two collectives move rows between the ranks, both inside one ``shard_map``
over the TP8 ("model",) mesh, each rank passing its local tensor
(``P("model")`` on dim 0, as the two-shot all-reduce does):

- ``all_gather_rows``: every rank's ``[R, ...]`` rows, concatenated in rank order
  (``[W * R, ...]`` on every rank). One XLA all-gather; exact.
- ``ring_reduce_scatter``: each rank's ``[W * R, ...]`` partial of every row in,
  the sum over ranks of its own rows ``[rank * R, (rank + 1) * R)`` out. ``W - 1``
  collective-permutes around the ring ``0 -> 1 -> ... -> W-1 -> 0``, one ``R``-row
  block per hop in the input dtype; each rank adds its own block in f32 and
  rounds the running sum to the input dtype before it sends it on (as a bf16 ring
  all-reduce rounds). Not an XLA reduce-scatter: the Layout-2 recipe turns the
  SparseCore reduce-scatter offload off, and XLA then lowers a reduce-scatter to
  an all-reduce (F-0117; Perf Lab A-1391 measured 272 us for it at [2048, 5120]
  bf16 against 245 us for this ring).
- ``two_level_reduce_scatter`` (SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL, default
  off): 2-level pure-JAX reduce-scatter over 4 whole chips x 2 cores on a 2x2x1
  host in 3 ``collective_permute`` ops (0 new Pallas kernels, 0 ``partition_id``):
  Stage 1 exchanges 4 blocks (``4 * R`` rows) over each chip's fast die-to-die
  sibling link; Stage 2 runs a 2-step 2D orthogonal 1-hop ICI butterfly (core 0
  reduces along grid axis Y then X, core 1 reduces along X then Y) so all 8
  directed 1-hop ICI links carry 1 uncontended sender per step (``2 * R`` then
  ``R`` rows). Balanced binary-tree reduction (depth 3 vs 7 in the ring).
- ``quant_all_gather_fp8`` (SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG, default
  off): quantize this rank's ``[R, H]`` bf16 rows with ``rowquant_fp8_local``
  (op-for-op identical to ``fused_moe_v2.kernel.rowquant_fp8``) and all-gather
  ``(f8e4m3fn[W * R, H], f32[W * R, 1])``, halving MoE AG ICI bytes and cutting
  activation quantization work 16x (0 new Pallas kernels, 0 ``partition_id``).

The rank is an input (``[1]`` int32, the rank's mesh position), never
``lax.axis_index``: that lowers to partition-id, which the serving SPMD compile
refuses. No torch import here, so both build and export on a CPU host.
"""

# PEP 563 stays off: cpu_export_jax_op reads real jax.Array annotations.

import jax
import jax.numpy as jnp

AXIS = "model"
WORLD = 8
_FP8_DTYPE = jnp.float8_e4m3fn
_FP8_MAX = float(jnp.finfo(_FP8_DTYPE).max)

# Canonical TPU7x 2x2x1 serving order (torch rank -> physical device id
# [0, 1, 4, 5, 6, 7, 2, 3]): chip_grid[gx][gy] = (core0_pos, core1_pos),
# where (0,0)=(0,1), (0,1)=(2,3), (1,0)=(6,7), (1,1)=(4,5).
DEFAULT_CHIP_GRID_2X2 = (
    ((0, 1), (2, 3)),
    ((6, 7), (4, 5)),
)


def ring_pairs(world: int) -> list:
    """The ring's (source, target) mesh positions: each rank sends to the next."""
    return [(i, (i + 1) % world) for i in range(world)]


def chip_grid_2x2(locations) -> tuple:
    """Build a 2x2x2 chip grid ``grid[gx][gy] = (core0_pos, core1_pos)`` from
    8 ``((slice_index, coords), core_on_chip)`` tuples (one per mesh position).

    Validates that all 8 positions live on one slice, fill 4 whole 2-core chips,
    and form a 2x2 coordinate grid so every Stage-1 pair is intra-chip (0 ICI
    hops) and every Stage-2 pair is a direct 1-hop ICI neighbor."""
    locs = list(locations)
    if len(locs) != WORLD:
        raise ValueError(
            f"two_level_reduce_scatter requires {WORLD} positions, got {len(locs)}"
        )
    slices = {sl for (sl, _), _ in locs}
    if len(slices) != 1:
        raise ValueError(
            f"two_level_reduce_scatter requires one slice, got slices {sorted(slices)}"
        )
    by_coords = {}
    for pos, ((_, coords), core) in enumerate(locs):
        key = tuple(int(c) for c in coords)
        by_coords.setdefault(key, []).append((int(core), pos))
    if len(by_coords) != 4:
        raise ValueError(
            f"two_level_reduce_scatter requires 4 chips, got {len(by_coords)}: "
            f"{sorted(by_coords)}"
        )
    chip_pairs = {}
    for coords, members in by_coords.items():
        cores = sorted(c for c, _ in members)
        if len(members) != 2 or len(set(cores)) != 2:
            raise ValueError(
                f"chip {coords} must hold 2 distinct cores, got {members}"
            )
        ordered = sorted(members, key=lambda item: item[0])
        chip_pairs[coords] = (ordered[0][1], ordered[1][1])
    coord_list = list(chip_pairs)
    ndim = len(coord_list[0])
    if any(len(c) != ndim for c in coord_list):
        raise ValueError(f"inconsistent chip coordinate lengths: {coord_list}")
    varying = [
        ax for ax in range(ndim) if len({c[ax] for c in coord_list}) > 1
    ]
    if len(varying) != 2:
        raise ValueError(
            f"two_level_reduce_scatter requires a 2x2 chip grid (2 varying axes), "
            f"got varying axes {varying} for chips {sorted(coord_list)}"
        )
    ax0, ax1 = varying
    v0 = sorted({c[ax0] for c in coord_list})
    v1 = sorted({c[ax1] for c in coord_list})
    if len(v0) != 2 or len(v1) != 2:
        raise ValueError(
            f"two_level_reduce_scatter requires 2x2 chip grid extents, "
            f"got {len(v0)}x{len(v1)} for chips {sorted(coord_list)}"
        )
    by_2d = {(c[ax0], c[ax1]): pair for c, pair in chip_pairs.items()}
    if len(by_2d) != 4:
        raise ValueError(f"chips do not cover all 4 2x2 corners: {sorted(coord_list)}")
    return tuple(
        tuple(by_2d[(x_val, y_val)] for y_val in v1)
        for x_val in v0
    )


def two_level_tables(chip_grid=DEFAULT_CHIP_GRID_2X2) -> tuple:
    """Derive the 3 ``ppermute`` pair tables, static block gather order, and
    per-position ``(parity, d0, d1)`` LUTs from a 2x2x2 ``chip_grid``.

    Layout contract: blocks are reordered statically into ``[p, d0, d1]`` so
    every dynamic slice in Stage 1 (axis 0: ``p``), Stage 2 Step 0 (axis 0:
    ``d0``), and Stage 2 Step 1 (axis 0: ``d1``) is contiguous on axis 0.
    Core 0 (``p=0``) reduces along ``gy`` (``d0=gy``) then ``gx`` (``d1=gx``);
    core 1 (``p=1``) reduces along ``gx`` (``d0=gx``) then ``gy`` (``d1=gy``),
    keeping both cores on orthogonal 1-hop ICI links with zero link contention."""
    if len(chip_grid) != 2 or any(
        len(row) != 2 or any(len(pair) != 2 for pair in row) for row in chip_grid
    ):
        raise ValueError(f"chip_grid must be 2x2x2, got {chip_grid}")
    seen = [
        int(chip_grid[gx][gy][p])
        for gx in range(2)
        for gy in range(2)
        for p in range(2)
    ]
    if sorted(seen) != list(range(WORLD)):
        raise ValueError(
            f"chip_grid must contain positions 0..{WORLD - 1} once each, got {chip_grid}"
        )

    pair_perm = []
    step0_perm = []
    step1_perm = []
    for gx in range(2):
        for gy in range(2):
            r0, r1 = int(chip_grid[gx][gy][0]), int(chip_grid[gx][gy][1])
            pair_perm.extend([(r0, r1), (r1, r0)])
    # Step 0: core 0 swaps along gy ((gx, 0) <-> (gx, 1));
    #         core 1 swaps along gx ((0, gy) <-> (1, gy)).
    for gx in range(2):
        a0, b0 = int(chip_grid[gx][0][0]), int(chip_grid[gx][1][0])
        step0_perm.extend([(a0, b0), (b0, a0)])
    for gy in range(2):
        a1, b1 = int(chip_grid[0][gy][1]), int(chip_grid[1][gy][1])
        step0_perm.extend([(a1, b1), (b1, a1)])
    # Step 1: core 0 swaps along gx ((0, gy) <-> (1, gy));
    #         core 1 swaps along gy ((gx, 0) <-> (gx, 1)).
    for gy in range(2):
        a0, b0 = int(chip_grid[0][gy][0]), int(chip_grid[1][gy][0])
        step1_perm.extend([(a0, b0), (b0, a0)])
    for gx in range(2):
        a1, b1 = int(chip_grid[gx][0][1]), int(chip_grid[gx][1][1])
        step1_perm.extend([(a1, b1), (b1, a1)])

    # Flat static block order [p, d0, d1]:
    # p=0 -> (d0=gy, d1=gx) -> chip_grid[d1][d0][0]
    # p=1 -> (d0=gx, d1=gy) -> chip_grid[d0][d1][1]
    flat_order = tuple(
        [int(chip_grid[d1][d0][0]) for d0 in range(2) for d1 in range(2)]
        + [int(chip_grid[d0][d1][1]) for d0 in range(2) for d1 in range(2)]
    )
    p_lut = [0] * WORLD
    d0_lut = [0] * WORLD
    d1_lut = [0] * WORLD
    for gx in range(2):
        for gy in range(2):
            r0, r1 = int(chip_grid[gx][gy][0]), int(chip_grid[gx][gy][1])
            p_lut[r0], d0_lut[r0], d1_lut[r0] = 0, gy, gx
            p_lut[r1], d0_lut[r1], d1_lut[r1] = 1, gx, gy
    return (
        sorted(pair_perm),
        sorted(step0_perm),
        sorted(step1_perm),
        flat_order,
        tuple(p_lut),
        tuple(d0_lut),
        tuple(d1_lut),
    )


def all_gather_rows(x: jax.Array, *, axis: str = AXIS) -> jax.Array:
    """Inside a shard_map over ``axis``: this rank's ``[R, ...]`` rows -> every
    rank's, ``[W * R, ...]`` in rank order."""
    return jax.lax.all_gather(x, axis, axis=0, tiled=True)


def rowquant_fp8_local(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row dynamic FP8 quantization, op-for-op identical to
    ``fused_moe_v2.kernel.rowquant_fp8`` (reducing and applying in bf16).

    Returns ``(q, scale)`` where ``q`` is ``f8e4m3fn[R, H]`` and ``scale`` is
    ``f32[R, 1]`` (zero for all-zero or non-finite rows)."""
    rows = x.astype(jnp.bfloat16)
    amax = jnp.max(jnp.abs(rows), axis=-1, keepdims=True)
    scale = amax.astype(jnp.float32) / _FP8_MAX
    usable = jnp.isfinite(scale) & (scale > 0)
    scale = jnp.where(usable, scale, 0.0)
    sinv = jnp.where(usable, 1.0 / jnp.where(usable, scale, 1.0), 0.0)
    q = jnp.where(
        usable, rows * sinv.astype(rows.dtype), jnp.zeros_like(rows)
    ).astype(_FP8_DTYPE)
    return q, scale


def quant_all_gather_fp8(
    x: jax.Array, *, axis: str = AXIS
) -> tuple[jax.Array, jax.Array]:
    """Inside a shard_map over ``axis``: quantize this rank's ``[R, H]`` bf16
    rows with ``rowquant_fp8_local`` and all-gather ``(q_all, scale_all)`` of
    shapes ``([W * R, H] f8e4m3fn, [W * R, 1] f32)``."""
    q_local, scale_local = rowquant_fp8_local(x)
    return (
        jax.lax.all_gather(q_local, axis, axis=0, tiled=True),
        jax.lax.all_gather(scale_local, axis, axis=0, tiled=True),
    )


def ring_reduce_scatter(
    x: jax.Array, rank: jax.Array, *, world: int, axis: str = AXIS
) -> jax.Array:
    """Inside a shard_map over ``axis``: ``x`` ``[W * R, ...]`` is this rank's
    partial of every row, ``rank`` ``[1]`` int32 its mesh position. Returns the
    ``[R, ...]`` sum over ranks of rows ``[rank * R, (rank + 1) * R)``, in x's dtype.

    At step ``s`` rank ``r`` adds its block ``(r - s - 1) mod W`` to the running
    sum it received from rank ``r - 1`` (step 0: its own block alone) and passes
    it on; after ``W - 1`` hops the sum it holds is block ``r``'s, complete."""
    if x.shape[0] % world:
        raise ValueError(f"{x.shape[0]} rows do not split over {world} ranks")
    rows = x.shape[0] // world
    blocks = x.reshape(world, rows, *x.shape[1:])
    r = rank.reshape(())

    def block(step: int) -> jax.Array:
        index = jnp.mod(r - (step + 1), world)
        return jax.lax.dynamic_index_in_dim(blocks, index, axis=0, keepdims=False)

    pairs = ring_pairs(world)
    acc = block(0)
    for step in range(1, world):
        acc = jax.lax.ppermute(acc, axis, pairs)
        acc = (acc.astype(jnp.float32) + block(step).astype(jnp.float32)).astype(
            x.dtype
        )
    return acc


def two_level_reduce_scatter(
    x: jax.Array,
    rank: jax.Array,
    *,
    chip_grid=DEFAULT_CHIP_GRID_2X2,
    axis: str = AXIS,
) -> jax.Array:
    """Inside a shard_map over ``axis``: 2-level reduce-scatter over 4 whole
    2-core chips arranged in a 2x2 grid (``WORLD = 8``).

    Returns the ``[R, ...]`` sum over all 8 ranks of rows
    ``[rank * R, (rank + 1) * R)`` in ``x.dtype``, using 3 ``collective_permute``
    ops (no ``partition_id``, no ``gather``):
      1. Intra-chip sibling swap (``4 * R`` rows over the die-to-die link),
         adding in f32 and rounding to ``x.dtype``;
      2. 2D orthogonal 1-hop ICI swap Step 0 (``2 * R`` rows, core 0 on Y /
         core 1 on X), f32 add -> ``x.dtype``;
      3. 2D orthogonal 1-hop ICI swap Step 1 (``R`` rows, core 0 on X /
         core 1 on Y), f32 add -> ``x.dtype``."""
    if x.shape[0] % WORLD:
        raise ValueError(f"{x.shape[0]} rows do not split over {WORLD} ranks")
    rows = x.shape[0] // WORLD
    rest = x.shape[1:]
    (
        pair_perm,
        step0_perm,
        step1_perm,
        flat_order,
        p_lut,
        d0_lut,
        d1_lut,
    ) = two_level_tables(chip_grid)

    blocks = x.reshape(WORLD, rows, *rest)
    r = rank.reshape(())
    p = jax.lax.dynamic_index_in_dim(
        jnp.asarray(p_lut, dtype=jnp.int32), r, axis=0, keepdims=False
    )
    d0 = jax.lax.dynamic_index_in_dim(
        jnp.asarray(d0_lut, dtype=jnp.int32), r, axis=0, keepdims=False
    )
    d1 = jax.lax.dynamic_index_in_dim(
        jnp.asarray(d1_lut, dtype=jnp.int32), r, axis=0, keepdims=False
    )

    # Static contiguous slices avoid a dynamic gather over the full [8, R, H] buffer.
    ordered = jnp.concatenate([blocks[i : i + 1] for i in flat_order], axis=0).reshape(
        2, 2, 2, rows, *rest
    )

    # Stage 1: intra-chip die-to-die pair reduce-scatter [4 * R, *rest].
    keep1 = jax.lax.dynamic_index_in_dim(ordered, p, axis=0, keepdims=False)
    send1 = jax.lax.dynamic_index_in_dim(ordered, 1 - p, axis=0, keepdims=False)
    recv1 = jax.lax.ppermute(
        send1.reshape(4 * rows, *rest), axis, pair_perm
    ).reshape(2, 2, rows, *rest)
    s1 = (keep1.astype(jnp.float32) + recv1.astype(jnp.float32)).astype(x.dtype)

    # Stage 2 Step 0: orthogonal 1-hop ICI swap [2 * R, *rest].
    keep2 = jax.lax.dynamic_index_in_dim(s1, d0, axis=0, keepdims=False)
    send2 = jax.lax.dynamic_index_in_dim(s1, 1 - d0, axis=0, keepdims=False)
    recv2 = jax.lax.ppermute(
        send2.reshape(2 * rows, *rest), axis, step0_perm
    ).reshape(2, rows, *rest)
    s2 = (keep2.astype(jnp.float32) + recv2.astype(jnp.float32)).astype(x.dtype)

    # Stage 2 Step 1: orthogonal 1-hop ICI swap [R, *rest].
    keep3 = jax.lax.dynamic_index_in_dim(s2, d1, axis=0, keepdims=False)
    send3 = jax.lax.dynamic_index_in_dim(s2, 1 - d1, axis=0, keepdims=False)
    recv3 = jax.lax.ppermute(send3, axis, step1_perm)
    return (keep3.astype(jnp.float32) + recv3.astype(jnp.float32)).astype(x.dtype)


def build_all_gather(mesh, *, axis: str = AXIS):
    """``fn(x)`` over ``mesh``: local ``[R, ...]`` in (``P(axis)``), ``[W * R, ...]``
    out on every rank (``P()``)."""
    from jax.sharding import PartitionSpec as P

    return jax.shard_map(
        lambda x: all_gather_rows(x, axis=axis),
        mesh=mesh,
        in_specs=(P(axis),),
        out_specs=P(),
        check_vma=False,
    )


def build_reduce_scatter(mesh, *, world: int, axis: str = AXIS):
    """``fn(x, rank)`` over ``mesh``: local ``[W * R, ...]`` partial and ``[1]`` rank
    in (``P(axis)`` each), this rank's ``[R, ...]`` sum out (``P(axis)``)."""
    from jax.sharding import PartitionSpec as P

    return jax.shard_map(
        lambda x, rank: ring_reduce_scatter(x, rank, world=world, axis=axis),
        mesh=mesh,
        in_specs=(P(axis), P(axis)),
        out_specs=P(axis),
        check_vma=False,
    )


def build_two_level_reduce_scatter(
    mesh, *, chip_grid=DEFAULT_CHIP_GRID_2X2, axis: str = AXIS
):
    """``fn(x, rank)`` over ``mesh``: 2-level reduce-scatter on 4 whole 2-core
    chips (``WORLD = 8``)."""
    from jax.sharding import PartitionSpec as P

    return jax.shard_map(
        lambda x, rank: two_level_reduce_scatter(
            x, rank, chip_grid=chip_grid, axis=axis
        ),
        mesh=mesh,
        in_specs=(P(axis), P(axis)),
        out_specs=P(axis),
        check_vma=False,
    )


def all_gather_op_body(mesh, *, axis: str = AXIS):
    """The op body cpu_export_jax_op wraps (annotated with jax.Array)."""
    sharded = build_all_gather(mesh, axis=axis)

    def all_gather(x: jax.Array) -> jax.Array:
        return sharded(x)

    return all_gather


def reduce_scatter_op_body(mesh, *, world: int, axis: str = AXIS):
    """The op body cpu_export_jax_op wraps (annotated with jax.Array)."""
    sharded = build_reduce_scatter(mesh, world=world, axis=axis)

    def reduce_scatter(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(x, rank)

    return reduce_scatter


def build_quant_all_gather_fp8(mesh, *, axis: str = AXIS):
    """``fn(x)`` over ``mesh``: local ``[R, H]`` bf16 in (``P(axis)``),
    ``([W * R, H] f8e4m3fn, [W * R, 1] f32)`` out on every rank (``P()`` each)."""
    from jax.sharding import PartitionSpec as P

    return jax.shard_map(
        lambda x: quant_all_gather_fp8(x, axis=axis),
        mesh=mesh,
        in_specs=(P(axis),),
        out_specs=(P(), P()),
        check_vma=False,
    )


def two_level_reduce_scatter_op_body(
    mesh, *, chip_grid=DEFAULT_CHIP_GRID_2X2, axis: str = AXIS
):
    """The op body cpu_export_jax_op wraps for 2-level reduce-scatter
    (annotated with jax.Array)."""
    sharded = build_two_level_reduce_scatter(mesh, chip_grid=chip_grid, axis=axis)

    def two_level_reduce_scatter_op(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(x, rank)

    return two_level_reduce_scatter_op


def quant_all_gather_fp8_op_body(mesh, *, axis: str = AXIS):
    """The op body cpu_export_jax_op wraps for local FP8 rowquant + all-gather
    (annotated with jax.Array)."""
    sharded = build_quant_all_gather_fp8(mesh, axis=axis)

    def quant_all_gather_fp8_op(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return sharded(x)

    return quant_all_gather_fp8_op
