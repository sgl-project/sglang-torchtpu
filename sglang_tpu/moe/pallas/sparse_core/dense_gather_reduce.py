# Ported from tpu-inference (https://github.com/vllm-project/tpu-inference)
#   tpu_inference/kernels/sparse_core/dense_gather_reduce.py @ 4367dcff1 (2026-07-19).

"""SparseCore gather-reduce kernel implementation using Pallas.

This module contains a Pallas kernel implementation for performing a
gather-reduce operation on TPU SparseCore. It groups rows of an operand
based on provided indices, sums them up, and scatters the results.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc


def is_compatible(
    op: jax.Array,
    idx: jax.Array,
    reduce_group_size: int,
    row_chunk_size: int = 512,
    single_sc: bool = False,
) -> bool:
    """Checks if the inputs are compatible with the SparseCore Pallas kernel."""
    if op.dtype != jnp.bfloat16 and op.dtype != jnp.float32:
        return False
    if op.shape[0] % reduce_group_size != 0:
        return False

    sc_info = pltpu.get_tpu_info().sparse_core
    if sc_info is None:
        return False

    if sc_info.num_lanes % reduce_group_size != 0:
        return False

    # The output block has (num_lanes // reduce_group_size) // packing rows;
    # fall back to JAX when that is 0 (the kernel can't emit a zero-row block).
    packing = 32 // jax.dtypes.itemsize_bits(op.dtype)
    if (sc_info.num_lanes // reduce_group_size) // packing < 1:
        return False

    num_cores = 1 if single_sc else sc_info.num_cores
    num_subcores = sc_info.num_subcores
    row_wave_size = row_chunk_size * num_cores * num_subcores
    if idx.size % row_wave_size != 0:
        return False

    return True


def _sc_gather_reduce(
    op: jax.Array,
    idx: jax.Array,
    topk_weights: jax.Array | None = None,
    *,
    reduce_group_size: int,
    single_sc: bool = False,
    col_chunk_size: int = int(3.5 * 1024),
    row_chunk_size: int = 512,
    topk_wgt_zero_nan: bool = False,
) -> jax.Array:
    """Performs a gather-reduce operation on SparseCore.

    This kernel groups rows of the operand ``op`` based on ``idx``, sums them
    up, and scatters the results. The gather and add operations are performed
    in fp32, and the results are written back in bf16.

    Equivalent JAX code::

      gathered = op[idx, :]
      if topk_weights is not None:
        flat_weights = topk_weights.flatten()
        gathered = gathered * flat_weights[:, None].astype(jnp.float32)
      gathered = jnp.reshape(gathered, (-1, reduce_group_size, op.shape[1]))
      output = jnp.sum(gathered.astype(jnp.float32), axis=1).astype(jnp.bfloat16)

    Args:
      op: The operand matrix [B, K] in f32 or bf16 to gather from and reduce.
      idx: The indices [M,] in int32 guiding the gather.
      topk_weights: Optional weights [M // 128, 128] in bf16 to apply to the
        gathered rows before reduction.
      reduce_group_size: The number of gathered rows to sum per output row.
      single_sc: Whether to use a single SparseCore.
      col_chunk_size: The size of column chunks to process.
      row_chunk_size: The size of row chunks for internal processing. Must be ``2
        * reduce_group_size``.
      topk_wgt_zero_nan: If True, treat zero ``topk_weights`` as indicators of NaN
        during multiplication, resulting in zero output.

    Returns:
      The reduced result as a bf16 matrix [M / reduce_group_size, K].
    """

    sc_info = pltpu.get_tpu_info().sparse_core
    if sc_info is None:
        raise RuntimeError("SparseCore is not available on this TPU version.")

    [M] = idx.shape
    _, K = op.shape
    M_out = M // reduce_group_size

    if topk_weights is not None:
        topk_weights = topk_weights.flatten()

    @jax.jit
    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((M_out, K), op.dtype),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=1 if single_sc else sc_info.num_cores,
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
        ),
    )
    def kernel(in_hbm_ref, idx_hbm_ref, weights_hbm_ref, out_hbm_ref):
        row_wave_size = row_chunk_size * lax.axis_size(("core", "subcore"))
        if M % row_wave_size:
            raise NotImplementedError(
                f"{M=} must be divisible by {row_chunk_size=} *"
                f" num_cores={lax.axis_size('core')} *"
                f" num_vector_subcores={lax.axis_size('subcore')} = {row_wave_size}"
            )
        num_row_chunks = M // row_wave_size
        num_col_chunks = K // col_chunk_size
        packing = 32 // jax.dtypes.itemsize_bits(op.dtype)

        subcore_first_row_chunk = lax.axis_index(("core", "subcore")) * num_row_chunks

        in_spec = pl.BlockSpec(
            (row_chunk_size,), lambda i: (subcore_first_row_chunk + i,)
        )
        in_specs = (in_spec,) * (1 + (weights_hbm_ref is not None))

        @functools.partial(
            pltpu.emit_pipeline, grid=(num_row_chunks,), in_specs=in_specs
        )
        def idx_pipeline(idx_ref, weights_ref=None):
            row_chunk_idx = subcore_first_row_chunk + pl.program_id(0)

            row_subchunk_size = sc_info.num_lanes
            out_rows_per_step = row_subchunk_size // reduce_group_size
            assert reduce_group_size * out_rows_per_step == sc_info.num_lanes
            num_row_subchunks = row_chunk_size // row_subchunk_size
            if row_chunk_size % row_subchunk_size:
                raise ValueError(
                    f"row_chunk_size needs to be a multiple of {row_subchunk_size}, but"
                    f" got {row_chunk_size}"
                )

            @functools.partial(
                pltpu.emit_pipeline,
                grid=(num_row_subchunks, num_col_chunks),
                in_specs=pl.BlockSpec(
                    (pl.Indirect(row_subchunk_size), col_chunk_size),
                    lambda r, c: (
                        lax.div(
                            idx_ref[pl.ds(r * row_subchunk_size, row_subchunk_size)],
                            packing,
                        ),
                        c,
                    ),
                ),
                out_specs=pl.BlockSpec(
                    (out_rows_per_step // packing, col_chunk_size),
                    lambda r, c: (row_chunk_idx * num_row_subchunks + r, c),
                ),
            )
            def data_pipeline(gather_ref, out_ref):
                gather_ref = gather_ref.bitcast(op.dtype)
                out_ref = out_ref.bitcast(op.dtype)

                row_slice = pl.ds(
                    pl.program_id(0) * row_subchunk_size, row_subchunk_size
                )
                subchunk_idxs = idx_ref[row_slice]
                weights = (
                    None
                    if weights_ref is None
                    else weights_ref[row_slice].astype(jnp.float32)
                )

                unpack_col_chunk = 32  # 32 seems to works best when tuning.

                @plsc.parallel_loop(0, col_chunk_size, step=unpack_col_chunk)
                def _(col_base):
                    accs = []
                    for reduce_group in range(out_rows_per_step):
                        row_datas = []
                        for row_in_group in range(reduce_group_size):
                            row = reduce_group * reduce_group_size + row_in_group
                            row_data = gather_ref[
                                pl.ds(row * packing, packing),
                                pl.ds(col_base, unpack_col_chunk),
                            ].astype(jnp.float32)
                            if packing == 1:
                                row_data = row_data[0]
                            else:
                                assert packing == 2
                                row_data = jnp.where(
                                    lax.bitwise_and(subchunk_idxs[row], 1) == 0,
                                    row_data[0],
                                    row_data[1],
                                )
                            if weights is not None:
                                row_data *= weights[row]
                                if topk_wgt_zero_nan:
                                    row_data = jnp.where(
                                        weights[row] == 0.0,
                                        jnp.zeros_like(row_data),
                                        row_data,
                                    )
                            row_datas.append(row_data)

                        # Tree reduction to reduce critical path and stalls
                        while len(row_datas) > 1:
                            next_level = []
                            for i in range(0, len(row_datas), 2):
                                if i + 1 < len(row_datas):
                                    next_level.append(row_datas[i] + row_datas[i + 1])
                                else:
                                    next_level.append(row_datas[i])
                            row_datas = next_level
                        accs.append(row_datas[0])
                    out = jnp.stack(accs, axis=0).astype(op.dtype)
                    out_ref[:, pl.ds(col_base, unpack_col_chunk)] = out

            data_pipeline(in_hbm_ref.bitcast(jnp.int32), out_hbm_ref.bitcast(jnp.int32))

        idx_pipeline(
            idx_hbm_ref, *([weights_hbm_ref] if weights_hbm_ref is not None else [])
        )

    return kernel(op, idx, topk_weights)  # pylint: disable=no-value-for-parameter


def _jax_fallback(x, indices, topk_weights, reduce_group_size, topk_wgt_zero_nan=False):
    token_hidden_full = x[indices]
    cur_sorted = token_hidden_full.reshape((-1, reduce_group_size, x.shape[-1]))
    # topk_weights is already 2D [tokens, reduce_group_size]
    cur_topk_weights = jnp.expand_dims(topk_weights, axis=-1)
    # Accumulate in float32 to match reference precision and Pallas kernel
    # behavior.
    if topk_wgt_zero_nan:
        cur_weighted = jnp.where(
            cur_topk_weights == 0.0,
            0.0,
            cur_sorted.astype(jnp.float32) * cur_topk_weights.astype(jnp.float32),
        )
    else:
        cur_weighted = cur_sorted.astype(jnp.float32) * cur_topk_weights.astype(
            jnp.float32
        )
    out = cur_weighted.sum(axis=-2)
    return out.astype(x.dtype)


@jax.jit(static_argnames=("reduce_group_size", "topk_wgt_zero_nan"))
def dense_gather_reduce(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    reduce_group_size: int,
    topk_wgt_zero_nan: bool = False,
) -> jax.Array:
    """Wrapper that redirects to Pallas dense gather reduce kernel if constraints are met.

    Otherwise, it falls back to the JAX baseline.

    Args:
      x: Input array [out_size, hidden_size].
      indices: Gather indices [out_size].
      topk_weights: 2D weights [tokens, reduce_group_size], where tokens *
        reduce_group_size = out_size.
      reduce_group_size: Group size for reduction (topk).
      topk_wgt_zero_nan: If True, treat zero weights as indicators of NaN during
        multiplication, resulting in zero output.
    """
    if is_compatible(x, indices, reduce_group_size):
        K = x.shape[-1]
        # The kernel slices the operand along the hidden (column) dimension,
        # which carries a 128-wide lane tile in the HBM layout
        # (#tpu.tiled<(4, 128)>). A column chunk that is not a multiple of 128
        # produces a tpu.memref_slice whose size along the tiled dimension is
        # not tile-aligned, which Mosaic rejects at compile time with
        # "Slice sizes along tiled dimensions must be aligned to tiles" (e.g.
        # hidden_size=2880 -> chunk 1440, and 1440 % 128 = 32). Require the
        # chunk to be a multiple of the 128 lane tile; when 128 does not divide
        # hidden_size (as for gpt-oss's 2880) no valid chunk exists and we fall
        # back to the JAX implementation below.
        col_chunk_size = (min(2048, K) // 128) * 128
        while col_chunk_size > 0:
            if K % col_chunk_size == 0:
                break
            col_chunk_size -= 128
        if col_chunk_size > 0:
            # Pallas kernel expects 1D weights
            return _sc_gather_reduce(
                x,
                indices,
                topk_weights.reshape(-1),
                reduce_group_size=reduce_group_size,
                col_chunk_size=col_chunk_size,
                topk_wgt_zero_nan=topk_wgt_zero_nan,
            )
    # Fallback to JAX baseline
    return _jax_fallback(x, indices, topk_weights, reduce_group_size, topk_wgt_zero_nan)


def sc_u32_to_bf16_supported(
    x_u32: jax.Array, idx: jax.Array, topk: int, row_chunk: int = 512
) -> bool:
    sc_info = pltpu.get_tpu_info().sparse_core
    if sc_info is None or x_u32.dtype != jnp.uint32:
        return False
    M = idx.shape[0]
    W = x_u32.shape[1]
    n_sub = sc_info.num_cores * sc_info.num_subcores
    return (
        topk == 8
        and sc_info.num_lanes == 16
        and M % (row_chunk * n_sub) == 0
        and W % 128 == 0
        and x_u32.shape[0] == M
    )


def sc_u32_to_bf16(
    x_u32: jax.Array,
    idx: jax.Array,
    topk_weights: jax.Array,
    reduce_group_size: int = 8,
    row_chunk: int = 512,
    topk_wgt_zero_nan: bool = False,
) -> jax.Array:
    """SparseCore gather-reduce over u32 column-half-packed bf16 rows -> bf16[T, 2*W].

    x_u32[n, c] stores bf16[n, c] in lo16 and bf16[n, c + W] in hi16 (packing=1 along rows:
    eliminates the 2x HBM row-pair over-fetch of dense_gather_reduce).
    """
    sc_info = pltpu.get_tpu_info().sparse_core
    M = idx.shape[0]
    W = x_u32.shape[1]
    H = W * 2
    topk = reduce_group_size
    M_out = M // topk
    lanes = sc_info.num_lanes
    out_rows_per_step = lanes // topk

    col_chunk = min(1536, W)
    col_chunk = (col_chunk // 128) * 128
    while col_chunk > 0 and W % col_chunk != 0:
        col_chunk -= 128
    assert col_chunk > 0, f"No 128-aligned col_chunk divides W={W}"

    w_flat = topk_weights.reshape(-1)

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((M_out, H), jnp.bfloat16),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=sc_info.num_cores,
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True, needs_layout_passes=True
        ),
    )
    def kernel(in_hbm, idx_hbm, w_hbm, out_hbm):
        n_sub = lax.axis_size(("core", "subcore"))
        row_wave = row_chunk * n_sub
        num_row_chunks = M // row_wave
        num_col_chunks = W // col_chunk
        sub_first = lax.axis_index(("core", "subcore")) * num_row_chunks
        in_spec = pl.BlockSpec((row_chunk,), lambda i: (sub_first + i,))

        @functools.partial(
            pltpu.emit_pipeline, grid=(num_row_chunks,), in_specs=(in_spec, in_spec)
        )
        def idx_pipe(idx_ref, w_ref):
            rc_idx = sub_first + pl.program_id(0)
            num_sub = row_chunk // lanes

            @functools.partial(
                pltpu.emit_pipeline,
                grid=(num_sub, num_col_chunks),
                in_specs=pl.BlockSpec(
                    (pl.Indirect(lanes), col_chunk),
                    lambda r, c: (idx_ref[pl.ds(r * lanes, lanes)], c),
                ),
                out_specs=(
                    pl.BlockSpec(
                        (out_rows_per_step // 2, col_chunk),
                        lambda r, c: (rc_idx * num_sub + r, c),
                    ),
                    pl.BlockSpec(
                        (out_rows_per_step // 2, col_chunk),
                        lambda r, c: (rc_idx * num_sub + r, num_col_chunks + c),
                    ),
                ),
            )
            def data_pipe(g_ref, o_lo_ref, o_hi_ref):
                o_lo = o_lo_ref.bitcast(jnp.bfloat16)
                o_hi = o_hi_ref.bitcast(jnp.bfloat16)
                r_sl = pl.ds(pl.program_id(0) * lanes, lanes)
                ws = w_ref[r_sl].astype(jnp.float32)
                step = 16

                @plsc.parallel_loop(0, col_chunk, step=step)
                def _(cb):
                    accs_lo, accs_hi = [], []
                    for g in range(out_rows_per_step):
                        los, his = [], []
                        for k in range(topk):
                            row = g * topk + k
                            u = g_ref[row, pl.ds(cb, step)]
                            lo = lax.bitcast_convert_type(
                                lax.shift_left(u, jnp.uint32(16)), jnp.float32
                            )
                            hi = lax.bitcast_convert_type(
                                lax.bitwise_and(u, jnp.uint32(0xFFFF0000)), jnp.float32
                            )
                            wk = ws[row]
                            lo = lo * wk
                            hi = hi * wk
                            if topk_wgt_zero_nan:
                                z = jnp.zeros_like(lo)
                                lo = jnp.where(wk == 0.0, z, lo)
                                hi = jnp.where(wk == 0.0, z, hi)
                            los.append(lo)
                            his.append(hi)
                        accs_lo.append(
                            ((los[0] + los[1]) + (los[2] + los[3]))
                            + ((los[4] + los[5]) + (los[6] + los[7]))
                        )
                        accs_hi.append(
                            ((his[0] + his[1]) + (his[2] + his[3]))
                            + ((his[4] + his[5]) + (his[6] + his[7]))
                        )
                    o_lo[:, pl.ds(cb, step)] = jnp.stack(accs_lo, axis=0).astype(
                        jnp.bfloat16
                    )
                    o_hi[:, pl.ds(cb, step)] = jnp.stack(accs_hi, axis=0).astype(
                        jnp.bfloat16
                    )

            out_i32 = out_hbm.bitcast(jnp.int32)
            data_pipe(in_hbm, out_i32, out_i32)

        idx_pipe(idx_hbm, w_hbm)

    return kernel(x_u32, idx, w_flat)
