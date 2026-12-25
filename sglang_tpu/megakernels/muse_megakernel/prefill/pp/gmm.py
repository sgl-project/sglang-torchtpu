# SPDX-License-Identifier: Apache-2.0
"""gmm_v2 with per-gm row metadata, and an output that may be a row segment of a larger one.

fill_metadata also stores each gm tile's lhs / out row start and row counts (unsigned shifts, once
per tile), so the pipeline index maps are SMEM loads instead of signed floor / ceil divisions per
ref and step. Same tiles, DMAs and body as gmm_v2 (bit-exact). With PPTiles out_m, the output has
out_m rows and lhs row 0 lands on row out_off; out_prev (aliased) keeps the rows outside this
call, so two calls over consecutive lhs row ranges fill one output.

Only the forked pieces live here (copied from gmm_v2 with the changes); the rest is gmm_v2's.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.moe.pallas.gmm_v2 import (
    PREQUANT_SCALE_LANES,
    FusedWeightsRef,
    GmmConfigs,
    PrequantLhsRef,
    RhsRef,
    TileFn,
    TileSizes,
    WeightsRef,
    act_chunk,
    align_to,
    calculate_tiling,
    create_rhs_spec,
    default_vmem_limit_bytes,
    get_cost_estimate,
    get_metadata,
    get_scope_name,
    inner_kernel,
    make_gmm_configs,
    zero_out_end,
    zero_out_start,
)


@dataclasses.dataclass(frozen=True)
class PPTiles(TileSizes):
    out_off: int = 0  # output row of lhs row 0
    out_m: int = 0  # output rows (0: the lhs rows)


def scope_name(cfgs: GmmConfigs) -> str:
    """gmm_v2's scope name, with -off{out_off} for a row-segment output."""
    t = cfgs.tiles
    seg = isinstance(t, PPTiles) and t.out_m
    return get_scope_name(cfgs) + (f"-off{t.out_off}" if seg else "")


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
    gm_id_to_group_id: jax.Array
    gm_id_to_m_offset: jax.Array
    gm_row_start: jax.Array
    gm_lhs_rows: jax.Array
    gm_out_rows: jax.Array


class IndexMaps:
    """Index maps for GMM kernel."""

    def __init__(self, metadata_ref: MetadataRef, cfgs: GmmConfigs, lhs_off: int = 0):
        self.metadata_ref = metadata_ref
        self.cfgs = cfgs
        self.lhs_off = lhs_off  # lhs row of the metadata's row 0

    def lhs_index_map(self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        md = self.metadata_ref
        start = md.gm_row_start[gm_id]
        if self.lhs_off:  # no add otherwise: a call over the whole lhs keeps its ops
            start = start + self.lhs_off // self.cfgs.dims.size_lhs_sublane
        return (pl.ds(start, md.gm_lhs_rows[gm_id]), 0, k_id)

    def rhs_weight_index_map(
        self,
        n_id: jax.Array,
        gm_id: jax.Array,
        k_id: jax.Array,
        *,
        offset: int = 0,
    ):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        return (group_id, k_id, offset + n_id)

    def rhs_bias_index_map(
        self,
        n_id: jax.Array,
        gm_id: jax.Array,
        _: jax.Array,
        *,
        offset: int = 0,
    ):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        return (group_id, 0, offset + n_id)

    def rhs_scale_index_map(
        self,
        n_id: jax.Array,
        gm_id: jax.Array,
        k_id: jax.Array,
        *,
        offset: int = 0,
    ):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        b_id = (k_id * self.cfgs.tiles.tile_k) // self.cfgs.rhs_cfgs.quant_block_size
        b_tile_id = b_id // self.cfgs.num_quant_blocks_per_tile_k
        return (group_id, b_tile_id, 0, offset + n_id)

    def rhs_scale_index_map_3d(self, n_id, gm_id, k_id, *, offset: int = 0):
        g, b, _, n = self.rhs_scale_index_map(n_id, gm_id, k_id, offset=offset)
        return (g, b, n)

    def out_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
        md = self.metadata_ref
        tiles = self.cfgs.tiles
        off = tiles.out_off if isinstance(tiles, PPTiles) else 0
        off //= self.cfgs.dims.size_lhs_sublane
        return (pl.ds(md.gm_row_start[gm_id] + off, md.gm_out_rows[gm_id]), 0, n_id)


def generate_block_specs(
    metadata_ref: MetadataRef, cfgs: GmmConfigs, lhs_off: int = 0
) -> tuple[tuple[pl.BlockSpec, RhsRef], pl.BlockSpec]:
    """gmm_v2.generate_block_specs as is: copied so it builds this module's IndexMaps. With
    lhs_off, the group sizes cover a row segment of the lhs that starts at row lhs_off."""

    # whole sublane rows; the row-tile scales are not read through the lhs index map
    assert lhs_off % cfgs.dims.size_lhs_sublane == 0, lhs_off
    assert not (lhs_off and cfgs.lhs_cfgs.row_tiles)
    index_map = IndexMaps(metadata_ref, cfgs, lhs_off)
    bounded_slice_gm = pl.BoundedSlice(cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane)

    if cfgs.lhs_cfgs.row_tiles:
        lanes = pltpu.get_tpu_info().num_lanes
        lhs_block_spec = PrequantLhsRef(
            data=pl.BlockSpec(
                (
                    bounded_slice_gm,
                    cfgs.dims.size_lhs_sublane,
                    cfgs.dims.size_k // 4 // lanes,
                    lanes,
                ),
                lambda n_id, gm_id, k_id: (
                    index_map.lhs_index_map(n_id, gm_id, 0) + (0,)
                ),
            ),
            # whole lane-dense scale array, fetched once
            scale=pl.BlockSpec(
                (pl.cdiv(cfgs.dims.size_m, lanes), lanes),
                lambda n_id, gm_id, k_id: (0, 0),
            ),
        )
    elif cfgs.lhs_cfgs.packed_rows:
        scale_block = cfgs.dims.size_k // 4 // PREQUANT_SCALE_LANES
        lhs_block_spec = PrequantLhsRef(
            data=pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k // 4),
                index_map.lhs_index_map,
            ),
            scale=pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, PREQUANT_SCALE_LANES),
                lambda n_id, gm_id, k_id: (
                    index_map.lhs_index_map(n_id, gm_id, 0)[:2] + (scale_block,)
                ),
            ),
        )
    elif cfgs.lhs_cfgs.lhs_is_quantized:
        lhs_block_spec = PrequantLhsRef(
            data=pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k // 4),
                index_map.lhs_index_map,
            ),
            scale=pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, PREQUANT_SCALE_LANES),
                lambda n_id, gm_id, k_id: index_map.lhs_index_map(n_id, gm_id, 0),
            ),
        )
    else:
        lhs_block_spec = pl.BlockSpec(
            (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k),
            index_map.lhs_index_map,
        )

    rhs_block_spec = create_rhs_spec(index_map, cfgs)

    if cfgs.out_row_tiles:
        lanes = pltpu.get_tpu_info().num_lanes
        out_block_spec = pl.BlockSpec(
            (
                bounded_slice_gm,
                cfgs.dims.size_lhs_sublane,
                cfgs.dims.size_n // (2 * lanes),
                lanes,
            ),
            lambda n_id, gm_id, k_id: index_map.out_index_map(n_id, gm_id, k_id) + (0,),
        )
    else:
        out_block_spec = pl.BlockSpec(
            (
                bounded_slice_gm,
                cfgs.dims.size_lhs_sublane,
                cfgs.tiles.tile_n,
            ),
            index_map.out_index_map,
        )

    in_specs = (lhs_block_spec, rhs_block_spec)
    return in_specs, out_block_spec


def fill_metadata(
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
) -> jax.Array:
    """gmm_v2.fill_metadata, plus each gm tile's row start and lhs / out row counts."""

    group_offset = group_offset_ref[0]
    max_num_group = group_offset + cfgs.dims.size_group
    metadata_ref.gm_id_to_m_offset[0] = 0

    @jax.named_scope("inner_tm_loop")
    def inner_tm_loop(tm_id, curr_m_offset, *, end_m_offset, group_id):
        local_offset = curr_m_offset % cfgs.dims.size_lhs_sublane
        tm_size = jnp.minimum(
            cfgs.tiles.tile_m - local_offset, end_m_offset - curr_m_offset
        )

        metadata_ref.gm_id_to_group_id[tm_id] = group_id

        next_m_offset = curr_m_offset + tm_size
        metadata_ref.gm_id_to_m_offset[tm_id] = curr_m_offset
        metadata_ref.gm_id_to_m_offset[tm_id + 1] = next_m_offset
        # offsets are >= 0: logical shifts (sublanes a power of 2)
        sh = cfgs.dims.size_lhs_sublane.bit_length() - 1
        sub1 = cfgs.dims.size_lhs_sublane - 1
        r0 = lax.shift_right_logical(curr_m_offset, sh)
        metadata_ref.gm_row_start[tm_id] = r0
        metadata_ref.gm_lhs_rows[tm_id] = (
            lax.shift_right_logical(next_m_offset + sub1, sh) - r0
        )
        metadata_ref.gm_out_rows[tm_id] = (
            lax.shift_right_logical(next_m_offset, sh) - r0
        )

        return next_m_offset

    @jax.named_scope("outer_group_loop")
    def outer_group_loop(lhs_group_id, carry):
        num_gm, start_m_offset = carry

        group_id = lhs_group_id - group_offset
        group_size = lhs_group_sizes_ref[lhs_group_id]
        end_m_offset = start_m_offset + group_size

        # Assume following arguments:
        # - size_lhs_sublane & tile_m = 4
        # - group_size = 3
        # - start_m_offset = 7
        #
        # If we visualize it, it will look like this where:
        # - |: denotes boundaries between sublanes
        # - 0: denotes values for other groups
        # - 1: denotes values for the current group
        # | 0 0 0 0 | 0 0 0 1 | 1 1 0 0 |
        #
        # In this example, we see that we require processing 2 m tiles.
        # But, performing a naive cdiv(group_size, tile_m) will return 1.
        # Instead, adding local_offset will give us the correct value.
        local_offset = start_m_offset % cfgs.dims.size_lhs_sublane
        aligned_group_size = group_size + local_offset
        curr_num_gm = pl.cdiv(aligned_group_size, cfgs.tiles.tile_m)

        # We need to handle cases where we should not process the group.
        # 1. Even if group_size is 0, if local_offset is not 0, cdiv will return 1.
        # 2. If group comes before the group_offset, we should not process it.
        should_process = jnp.logical_and(group_size > 0, group_id >= 0)
        curr_num_gm = jnp.where(should_process, curr_num_gm, 0)
        next_num_gm = num_gm + curr_num_gm

        tm_loop_fn = functools.partial(
            inner_tm_loop,
            end_m_offset=end_m_offset,
            group_id=group_id,
        )
        lax.fori_loop(num_gm, next_num_gm, tm_loop_fn, start_m_offset)

        return next_num_gm, end_m_offset

    num_gm, _ = lax.fori_loop(0, max_num_group, outer_group_loop, (0, 0))
    assert cfgs.dims.size_lhs_sublane & (cfgs.dims.size_lhs_sublane - 1) == 0

    @pl.when(num_gm > 0)
    def _():  # the last gm tile's output keeps its partial last sublane row
        last = num_gm - 1
        metadata_ref.gm_out_rows[last] = metadata_ref.gm_lhs_rows[last]

    return num_gm


def kernel_main(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In
    lhs_ref: jax.Array,  # [size_m, size_k]
    rhs_ref: WeightsRef,  # [size_group, size_k, size_n]
    # Out
    out_ref: jax.Array,  # [size_m, size_n]
    # Scratch memory
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    zero_ref: jax.Array | None,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array | None,  # [1]
    *,
    cfgs: GmmConfigs,
):
    """gmm_v2.kernel_main over this module's metadata, block specs and index maps."""

    if cfgs.fuse_act is not None:
        assert acc_ref.shape[1] == 2 * cfgs.tiles.tile_n, (
            f"acc_ref's n dimension {acc_ref.shape[1]} should be 2x of tile_n"
            f" {cfgs.tiles.tile_n} when fuse_act is not None"
        )
        assert partial_out_ref.shape[1] == cfgs.tiles.tile_n, (
            f"partial_out_ref's n dimension {partial_out_ref.shape[1]} should match"
            f" tile_n {cfgs.tiles.tile_n} when fuse_act is not None"
        )

    num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
    assert num_k * cfgs.tiles.tile_k < cfgs.dims.size_k + cfgs.tiles.tile_k, (
        f"num_k {num_k} * tile_k {cfgs.tiles.tile_k} should be greater than or"
        f" equal to size_k {cfgs.dims.size_k}"
    )
    num_n = pl.cdiv(cfgs.dims.size_n, cfgs.tiles.tile_n)
    assert num_n * cfgs.tiles.tile_n < cfgs.dims.size_n + cfgs.tiles.tile_n, (
        f"num_n {num_n} * tile_n {cfgs.tiles.tile_n} should be greater than or"
        f" equal to size_n {cfgs.dims.size_n}"
    )

    # Pack along K (2nd minor dim) so that pltpu.bitcast can unpack inside the
    # kernel.
    # [G, K, N] -> [G, K//packing, N] uint32
    if cfgs.rhs_cfgs.quant_dtype is not None:
        rhs_weight = rhs_ref.weight
        rhs_weight = rhs_weight.bitcast(jnp.uint32)
        assert rhs_weight.shape == (
            cfgs.dims.size_group,
            cfgs.dims.size_k // cfgs.rhs_cfgs.packing,
            cfgs.dims.size_n * (2 if cfgs.fuse_act else 1),
        )
        rhs_ref = dataclasses.replace(rhs_ref, weight=rhs_weight)

    # Fill metadata buffer and return number of group & m iterations.
    num_gm = fill_metadata(
        lhs_group_sizes_ref,
        group_offset_ref,
        metadata_ref,
        cfgs=cfgs,
    )

    in_specs, out_specs = generate_block_specs(metadata_ref, cfgs)

    if cfgs.zero_init:
        zero_size = zero_out_start(
            out_ref,
            zero_ref,
            semaphore_ref,
            metadata_ref,
            num_gm,
            dims=cfgs.dims,
        )

    # Execute the inner kernel.
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(inner_kernel, cfgs=cfgs),
        grid=(num_n, num_gm, num_k),
        in_specs=in_specs,
        out_specs=out_specs,
    )

    # Bounded slice requires second last dim to be aligned to the sublane size.
    # rhs_ref uses static tiling thus reshape is not needed.
    if cfgs.lhs_cfgs.row_tiles:
        lhs_in = PrequantLhsRef(
            data=lhs_ref.data.reshape(
                -1, cfgs.dims.size_lhs_sublane, *lhs_ref.data.shape[1:]
            ),
            scale=lhs_ref.scale,
        )
    elif cfgs.lhs_cfgs.lhs_is_quantized:
        lhs_in = PrequantLhsRef(
            data=lhs_ref.data.reshape(
                -1, cfgs.dims.size_lhs_sublane, lhs_ref.data.shape[-1]
            ),
            scale=lhs_ref.scale.reshape(
                -1, cfgs.dims.size_lhs_sublane, lhs_ref.scale.shape[-1]
            ),
        )
    else:
        lhs_in = lhs_ref.reshape(-1, cfgs.dims.size_lhs_sublane, lhs_ref.shape[-1])
    out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, *out_ref.shape[1:])
    scratches = [partial_out_ref, acc_ref, metadata_ref]
    if cfgs.fuse_act is not None and not act_chunk(cfgs.fuse_act):
        # Up half = sub-view of rhs_ref at column size_n.
        rhs_up_ref = WeightsRef(
            weight=rhs_ref.weight.at[..., cfgs.dims.size_n :],
            # The scale ref must be offset to point to the up half's columns
            # like the weight ref.
            scale=(
                rhs_ref.scale.at[..., cfgs.dims.size_n // cfgs.rhs_cfgs.scale_block_n :]
                if rhs_ref.scale is not None
                else None
            ),
            bias=(
                rhs_ref.bias.at[..., cfgs.dims.size_n :]
                if rhs_ref.bias is not None
                else None
            ),
        )
        rhs_inner_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)
    else:
        rhs_inner_ref = rhs_ref
    pipeline_fn(lhs_in, rhs_inner_ref, out_in, scratches=scratches)

    if cfgs.zero_init:
        zero_out_end(out_ref, semaphore_ref, zero_size, dims=cfgs.dims)


@jax.jit(
    static_argnames=[
        "tile_info",
        "vmem_limit_bytes",
        "precision",
        "preferred_element_type",
        "acc_dtype",
        "maybe_quantize_lhs",
        "zero_initialize",
        "fuse_act",
        "packed_fp4",
        "rhs_quant_dtype",
        "dequantize_rhs",
        "lhs_scale_per_row",
        "lhs_packed_rows",
        "out_row_tiles",
        "out_row_tiles_staged",
    ]
)
def gmm_pp(
    lhs: jax.Array,  # [size_m, size_k]
    rhs: jax.Array,  # [size_group, size_k, size_n]
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs_scale: jax.Array | None = None,  # [size_group, num_blocks, 1, out_size]
    rhs_bias: jax.Array | None = None,  # [size_group, 1, out_size]
    group_offset: jax.Array | None = None,  # int32[1]
    *,
    tile_info: TileSizes | TileFn = calculate_tiling,
    vmem_limit_bytes: int | None = None,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    preferred_element_type: jnp.dtype | None = None,
    acc_dtype: jnp.dtype | None = None,
    maybe_quantize_lhs: bool = True,
    zero_initialize: bool = True,
    fuse_act: str | None = None,
    packed_fp4: bool = False,
    rhs_quant_dtype: jnp.dtype | None = None,  # set when rhs is pre-packed
    dequantize_rhs: bool = False,
    rhs_channel_scale: jax.Array | None = None,
    lhs_scale_per_row: bool = False,
    lhs_scale: jax.Array | None = None,
    lhs_packed_rows: bool = False,
    lhs_row_scales: jax.Array | None = None,
    out_row_tiles: bool = False,
    out_prev: jax.Array | None = None,
    out_row_tiles_staged: bool = False,
) -> jax.Array:
    """gmm_v2 over per-gm row metadata; PPTiles may make out a row segment of out_prev."""

    del precision

    requantize_rhs = rhs_channel_scale is not None
    if requantize_rhs:
        if rhs_bias is not None:
            raise ValueError("rhs_bias and rhs_channel_scale are mutually exclusive")
        # Channel scale rides the bias buffer; requantize_in_vmem says which it is.
        rhs_bias = rhs_channel_scale

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    else:
        if jnp.isscalar(group_offset):
            group_offset = group_offset[None]

    if vmem_limit_bytes is None:
        vmem_limit_bytes = default_vmem_limit_bytes()

    cfgs = make_gmm_configs(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=vmem_limit_bytes,
        out_dtype=preferred_element_type,
        acc_dtype=acc_dtype,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        packed_fp4=packed_fp4,
        rhs_quant_dtype=rhs_quant_dtype,
        dequantize_rhs=dequantize_rhs,
        requantize_rhs=requantize_rhs,
        lhs_scale_per_row=lhs_scale_per_row,
        lhs_prequant=lhs_scale is not None,
        lhs_packed_rows=lhs_packed_rows,
        lhs_row_tiles=lhs_row_scales is not None,
        out_row_tiles=out_row_tiles,
        out_row_tiles_staged=out_row_tiles_staged,
    )
    dims = cfgs.dims
    tiles = cfgs.tiles
    if isinstance(tiles, PPTiles) and (tiles.out_m or out_prev is not None):
        # the zero init and the index maps know nothing of the segment
        if zero_initialize or tiles.out_off % dims.size_lhs_sublane:
            raise ValueError(
                f"PPTiles segment {tiles} needs zero_initialize=False and "
                f"out_off a multiple of {dims.size_lhs_sublane}"
            )
        if tiles.out_off + dims.size_m > (tiles.out_m or dims.size_m):
            raise ValueError(f"PPTiles segment {tiles} past the {tiles.out_m}-row out")

    # Prepare block specs.
    rhs_scale_spec = rhs_bias_spec = None
    if rhs_scale is not None:
        # Keep a narrow (fp8/bf16) per-block scale narrow through HBM/VMEM so its
        # stream isn't inflated to fp32; the inner kernel upcasts to the
        # accumulator dtype at multiply time (see ``block_acc *= ...astype``).
        # fp32 scales are unchanged; any non-float scale normalizes to fp32.
        if not jnp.issubdtype(rhs_scale.dtype, jnp.floating):
            rhs_scale = rhs_scale.astype(jnp.float32)
        rhs_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_bias is not None:
        rhs_bias = rhs_bias.astype(jnp.float32)
        rhs_bias_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    # Initialize scratch shapes.
    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
    acc_cols = 2 * tiles.tile_n if cfgs.fuse_act is not None else tiles.tile_n
    scratch_shapes = [
        # partial_out_ref
        pltpu.VMEM((dims.size_lhs_sublane, tiles.tile_n), cfgs.out_dtype),
        # acc_ref
        pltpu.VMEM((tiles.tile_m, acc_cols), cfgs.acc_dtype),
        # metadata_ref
        MetadataRef(
            gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
            gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
            gm_row_start=pltpu.SMEM((max_num_gm,), jnp.int32),
            gm_lhs_rows=pltpu.SMEM((max_num_gm,), jnp.int32),
            gm_out_rows=pltpu.SMEM((max_num_gm,), jnp.int32),
        ),
    ]

    num_lanes = pltpu.get_tpu_info().num_lanes
    if cfgs.zero_init:
        # TODO(kyuyeunk): Create better heuristics for determining this value.
        target_zero_ref_bytes = 2 * 1024 * 1024

        # Zero initialization is done by tiling size_m dim where each tile invokes
        # zero initializing DMA for up-to tile_zero_m rows. This means larger
        # tile_zero_m will result in fewer number of tiles and lead to smaller
        # overhead. However, in order to invoke DMA call up-to tile_zero_m rows, we
        # need to store equivalent sized memory in VMEM buffer for the duration of
        # DMA. Storing [tile_zero_m, size_n] in buffer will trigger OOM if
        # tile_zero_m is too large. Instead, if we set column size as num_lanes
        # (which is smallest allowed column size for DMA) and reuse the buffer by
        # size_n//num_lanes times in a single tile, we can significantly increase
        # tile_zero_m without triggering OOM.
        out_bytes = jnp.dtype(cfgs.out_dtype).itemsize
        tile_zero_m = target_zero_ref_bytes // num_lanes // out_bytes
        tile_zero_m = min(tile_zero_m, dims.size_m)

        scratch_shapes += [
            pltpu.VMEM((tile_zero_m, num_lanes), cfgs.out_dtype),
            pltpu.SemaphoreType.DMA((1,)),
        ]
    else:
        scratch_shapes += [None, None]

    aligned_n = align_to(dims.size_n, num_lanes)
    out_m = tiles.out_m if isinstance(tiles, PPTiles) else 0
    out_init = jax.ShapeDtypeStruct((out_m or dims.size_m, aligned_n), cfgs.out_dtype)
    if out_row_tiles:
        out_init = jax.ShapeDtypeStruct(
            (dims.size_m, dims.size_n // (2 * num_lanes), num_lanes), jnp.uint32
        )
    rhs_weights = WeightsRef(
        weight=rhs,
        scale=rhs_scale,
        bias=rhs_bias,
    )

    lhs_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if lhs_row_scales is not None:
        assert lhs_row_scales.shape == (pl.cdiv(dims.size_m, num_lanes), num_lanes), (
            lhs_row_scales.shape
        )
        lhs = PrequantLhsRef(data=lhs, scale=lhs_row_scales.astype(jnp.float32))
        lhs_spec = PrequantLhsRef(data=lhs_spec, scale=lhs_spec)
    elif lhs_packed_rows:
        lhs = PrequantLhsRef(data=lhs, scale=lhs)
        lhs_spec = PrequantLhsRef(data=lhs_spec, scale=lhs_spec)
    elif lhs_scale is not None:
        assert lhs_scale.shape == (dims.size_m, PREQUANT_SCALE_LANES), lhs_scale.shape
        lhs = PrequantLhsRef(data=lhs, scale=lhs_scale.astype(jnp.float32))
        lhs_spec = PrequantLhsRef(data=lhs_spec, scale=lhs_spec)

    in_specs = [
        lhs_spec,
        WeightsRef(
            weight=pl.BlockSpec(memory_space=pltpu.HBM),
            scale=rhs_scale_spec,
            bias=rhs_bias_spec,
        ),
    ]
    operands = (group_sizes, group_offset, lhs, rhs_weights)
    kernel = functools.partial(kernel_main, cfgs=cfgs)
    aliases = {}
    if out_prev is not None:
        assert out_prev.shape == out_init.shape and out_prev.dtype == out_init.dtype
        aliases = {len(jax.tree.leaves(operands)): 0}
        operands += (out_prev,)
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

        def kernel(gs, go, lhs_ref, rhs_ref, _prev, *refs):
            kernel_main(gs, go, lhs_ref, rhs_ref, *refs, cfgs=cfgs)

    out = pl.pallas_call(
        kernel,
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=in_specs,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch_shapes,
        ),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=scope_name(cfgs) + "-gm1",
        cost_estimate=get_cost_estimate(cfgs),
        metadata=get_metadata(cfgs),
    )(*operands)
    return out if out_row_tiles else out[:, : dims.size_n]
