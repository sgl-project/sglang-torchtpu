# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/mla/sparse/dsa_gather.py
import functools

# Concurrent pl.Indirect gather DMA streams issued per subcore per pipeline step.
NUM_STREAMS = 4
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang_tpu.attention.pallas.mla_sparse import kv_cache_utils


def main_kernel(
    nope_in_hbm_ref: Any,
    rope_in_hbm_ref: Any,
    indices_hbm_ref: Any,
    valid_indices_ref: Any,
    nope_out_hbm_ref: Any,
    *rest: Any,
    core_axis_name: str,
    subcore_axis_name: str,
    num_row_subchunks: int,
    num_streams: int,
    exact_out_size: int | None = None,
    gather_rope: bool = True,
    write_rope: bool = True,
):
    # exact_out_size: the outputs hold exactly this many rows instead of the
    # block-padded count (a multiple of one pipeline step's
    # num_streams * num_lanes rows), so the caller needs no slice. Steps past
    # it write nothing; `scratch` then holds rope's staging buffer and its
    # DMA semaphore (when `write_rope` is True).
    #
    # gather_rope=False: the rope lane is identically zero, so the rope cache is
    # not read; if `write_rope` is True the rope output rows are written as
    # zeros, and if `write_rope` is False no rope output buffer is allocated or
    # written at all.
    if write_rope:
        rope_out_hbm_ref, nope_sem, *scratch = rest
    else:
        rope_out_hbm_ref = None
        nope_sem, *scratch = rest

    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes
    num_cores = jax.lax.axis_size((core_axis_name, subcore_axis_name))
    row_subchunk_size = num_simd_lanes
    row_chunk_size = row_subchunk_size * num_row_subchunks
    block_size = row_chunk_size * num_cores
    num_blocks = pl.cdiv(indices_hbm_ref.shape[0], block_size)

    # Inputs are 8-bit;
    # nope and rope output stays uint8 (4/int32).
    in_bits = jax.dtypes.itemsize_bits(nope_in_hbm_ref.dtype)
    in_packing = 32 // in_bits
    in_mask = (1 << in_bits) - 1  # 0xFF for 8-bit.
    core_index = lax.axis_index((core_axis_name, subcore_axis_name))

    # SparseCore gather 32-bit words
    nope_in_i32 = nope_in_hbm_ref.bitcast(jnp.int32)
    nope_out_i32 = nope_out_hbm_ref.bitcast(jnp.int32)
    nope_in_cols = nope_in_i32.shape[1]

    if write_rope:
        rope_out_bits = jax.dtypes.itemsize_bits(rope_out_hbm_ref.dtype)
        rope_out_packing = 32 // rope_out_bits
        rope_out_i32 = rope_out_hbm_ref.bitcast(jnp.int32)
        rope_out_cols = rope_out_hbm_ref.shape[1]
        rope_rows_per_stream = row_subchunk_size // rope_out_packing
    if gather_rope:
        rope_in_i32 = rope_in_hbm_ref.bitcast(jnp.int32)
        rope_in_cols = rope_in_i32.shape[1]

    def process_rope(gather_ref, out_ref, idx_sub, out_row_base=0):
        # gather_ref: (16, 128) int32
        # out_ref: (16, 128) int32 (tiled block)
        # idx_sub: (16,) int32 (token indices)
        for rg in range(rope_rows_per_stream):
            packed = jnp.zeros((1, rope_out_cols), dtype=jnp.int32)
            for sub in range(rope_out_packing):
                k = rg * rope_out_packing + sub
                sub_in = lax.rem(idx_sub[k], in_packing)
                data = gather_ref[pl.ds(k, 1), :]
                val = jnp.bitwise_and(
                    jnp.bitwise_right_shift(data, 8 * sub_in), in_mask
                )
                packed = jnp.bitwise_or(packed, jnp.left_shift(val, 8 * sub))
            out_ref[pl.ds(out_row_base + rg, 1), :] = packed

    def outer_pipeline(idx_ref, valid_ref):
        valid_indices = valid_ref[pl.ds(0, row_subchunk_size)][0]
        b = pl.program_id(0)
        out_row_base = (b * num_cores + core_index) * num_row_subchunks

        # Subchunk handled by stream `s` at inner step `r`. `num_streams`
        # independent `pl.Indirect` gathers run concurrently per step, keeping
        # several gather DMAs in flight to raise effective read bandwidth.
        def subchunk(r, s):
            return r * num_streams + s

        def idx_window(r, s):
            return idx_ref[pl.ds(subchunk(r, s) * row_subchunk_size, row_subchunk_size)]

        def _gather_step(r, nope_g, rope_g, rope_o=None, rope_copy=None):
            # nope needs no vector work at all. The nope output keeps the cache's raw
            # per-token layout. The gathered row *is* the output row.
            #
            # DMA the gather buffer straight to HBM rather than routing it through
            # a pipeline output buffer: staging it there costs a VMEM->VMEM copy.
            nope_copies = []
            for s in range(num_streams):
                out_row = (out_row_base + subchunk(r, s)) * row_subchunk_size
                copy = pltpu.make_async_copy(
                    nope_g[s],
                    nope_out_i32.at[pl.ds(out_row, row_subchunk_size)],
                    nope_sem.at[s],
                )
                copy.start()
                nope_copies.append(copy)

            if rope_o is not None:
                if rope_g is None:
                    # The attention kernel still reads these rows, and uninitialised
                    # bytes could decode to FP8 NaN, so write zeros.
                    for row in range(num_streams * rope_rows_per_stream):
                        rope_o[pl.ds(row, 1), :] = jnp.zeros(
                            (1, rope_out_cols), dtype=jnp.int32
                        )
                else:
                    for s in range(num_streams):
                        process_rope(
                            gather_ref=rope_g[s],
                            out_ref=rope_o,
                            idx_sub=idx_window(r, s),
                            out_row_base=s * rope_rows_per_stream,
                        )
                if rope_copy is not None:
                    rope_copy.start()

            # Wait for all nope DMAs (and the rope DMA) to complete.
            for copy in nope_copies:
                copy.wait()
            if rope_copy is not None:
                rope_copy.wait()

        def _body(nope_sem, nope_out_i32, *refs):
            r = pl.program_id(0)
            nope_g = refs[:num_streams]
            if not write_rope:
                if exact_out_size is None:
                    _gather_step(r, nope_g, None)
                    return
                first_row = (out_row_base + subchunk(r, 0)) * row_subchunk_size

                @pl.when(first_row < exact_out_size)
                def _step_with_output_rows():
                    _gather_step(r, nope_g, None)

                return

            num_in = 2 * num_streams if gather_rope else num_streams
            rope_g = refs[num_streams:num_in] if gather_rope else None
            if exact_out_size is None:
                _gather_step(r, nope_g, rope_g, rope_o=refs[num_in])
                return

            # Exact-size outputs: a step whose rows start at or past the end
            # writes nothing, and rope is staged in VMEM and DMA'd under the same
            # guard (a pipeline output block would be written back out of bounds).
            rope_vmem, rope_sem = scratch
            rope_rows = num_streams * rope_rows_per_stream
            first_row = (out_row_base + subchunk(r, 0)) * row_subchunk_size

            # Runs only for steps that have output rows.
            @pl.when(first_row < exact_out_size)
            def _step_with_output_rows():
                rope_dst = rope_out_i32.at[
                    pl.ds((out_row_base // num_streams + r) * rope_rows, rope_rows)
                ]
                _gather_step(
                    r,
                    nope_g,
                    rope_g,
                    rope_o=rope_vmem,
                    rope_copy=pltpu.make_async_copy(
                        rope_vmem, rope_dst, rope_sem.at[0]
                    ),
                )

        # Have multiple parallel `pl.Indirect` to hide random access read latency.
        # Output contiguous memory access, multiple output parallel DMAs not help
        # with performance.

        # nope: gather int32 row == index (1 int32 row per entry).
        nope_in_specs = tuple(
            pl.BlockSpec(
                (pl.Indirect(row_subchunk_size), nope_in_cols),
                lambda r, s=s: (idx_window(r, s), 0),
            )
            for s in range(num_streams)
        )
        # rope: gather int32 row == index (1 int32 row per entry).
        rope_in_specs = (
            tuple(
                pl.BlockSpec(
                    (pl.Indirect(row_subchunk_size), rope_in_cols),
                    lambda r, s=s: (lax.div(idx_window(r, s), in_packing), 0),
                )
                for s in range(num_streams)
            )
            if gather_rope
            else ()
        )

        # One merged rope output block, covering all `num_streams` subchunks.
        #
        # nope has no pipeline output block -- `_body` DMAs it to HBM directly (
        # based on microbenchmarks, this approach has better performance than
        # having a pipeline output buffer).
        core_start_idx = out_row_base * row_subchunk_size

        # Exact-size outputs DMA rope themselves (see `_body`); write_rope=False
        # omits the rope output entirely.
        if write_rope and exact_out_size is None:
            rope_out_spec = pl.BlockSpec(
                (num_streams * rope_rows_per_stream, rope_out_i32.shape[1]),
                lambda r: (out_row_base // num_streams + r, 0),
            )
            out_kwargs = {"out_specs": (rope_out_spec,)}
            out_refs = (rope_out_i32,)
        else:
            out_kwargs = {}
            out_refs = ()

        @pl.when(core_start_idx < valid_indices)
        def _run_gather():
            # Without rope reads, only the nope gathers are pipeline inputs.
            rope_specs = rope_in_specs if gather_rope else ()
            rope_inputs = [rope_in_i32] * num_streams if gather_rope else []
            pltpu.emit_pipeline(
                functools.partial(_body, nope_sem, nope_out_i32),
                grid=(num_row_subchunks // num_streams,),
                in_specs=nope_in_specs + rope_specs,
                **out_kwargs,
            )(
                *([nope_in_i32] * num_streams),
                *rope_inputs,
                *out_refs,
            )

    pltpu.emit_pipeline(
        outer_pipeline,
        grid=(num_blocks,),
        in_specs=(
            pl.BlockSpec(
                (row_chunk_size,),
                lambda b: (b * num_cores + core_index,),
            ),
            pl.BlockSpec(
                (row_subchunk_size,),
                lambda b: (0,),
            ),
        ),
    )(indices_hbm_ref, valid_indices_ref)


@functools.partial(
    jax.jit, static_argnames=("num_row_subchunks", "gather_rope", "write_rope")
)
def dsa_gather(
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    indices: jax.Array,
    num_valid_indices: jax.Array | None = None,
    num_row_subchunks: int | None = None,
    gather_rope: bool = True,
    write_rope: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
    """Fused SparseCore gather of the nope and rope caches.

    Args:
      nope_cache: (total_pages, page_size, WORD_BYTES, TILE_LANE_BYTES) uint8.
        Each (WORD_BYTES, TILE_LANE_BYTES) uint8 is token's nope. It encodes 512
        fp8 values (per-tensor k_scale applied by the attention kernel; no inline
        scales).
      rope_cache: (total_pages, page_size // WORD_BYTES, WORD_BYTES,
        TILE_LANE_BYTES) uint8. Each (1, TILE_LANE_BYTES) uint8 is token's rope.
        It encodes 128 (rope_out_cols) fp8 values.
      indices: (N,) int32. Token indices into the caches.
      num_valid_indices: Optional (1,) or scalar int32. Number of valid indices
        to gather. Subcores assigned to indices beyond this count skip gathering.
      num_row_subchunks: Subchunks of `num_lanes` rows each subcore gathers per
        block; a multiple of 4. None picks the smallest block that covers N,
        up to 32 subchunks.
      gather_rope: False skips the rope cache reads (and writes zero rope rows
        when `write_rope=True`), for a model whose rope lane is identically
        zero. Halves the gather's indirect reads and drops the rope unpacking.
      write_rope: When False (requires `gather_rope=False`), skips allocating,
        zero-filling, and DMA'ing `rope_out` entirely and returns
        `(nope_out, None)`.

    The kernel walks whole blocks, so the index list is padded to a multiple
    of the block size. When N is a multiple of one pipeline step's rows
    (num_streams * num_lanes = 64 on tpu7x), the kernel writes exactly N output
    rows. Otherwise it writes block-padded outputs and slices them to N, which
    copies every gathered row once more. Every caller that gathers whole top-k
    rows (widths that are multiples of 128) takes the exact path.

    Returns:
      nope_out: (N, WORD_BYTES, TILE_LANE_BYTES) uint8. Each token's nope tile
        is copied out in the cache's raw layout.
      rope_out: (N, 128) uint8 when `write_rope=True`, else None.
        (64) fp8 is token's rope, the rest 64 are padding.
    """
    if gather_rope and not write_rope:
        raise ValueError("write_rope=False requires gather_rope=False")
    word_bytes = kv_cache_utils.WORD_BYTES
    tile_lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert indices.ndim == 1, "Indices must be 1D."
    assert nope_cache.dtype == rope_cache.dtype, "Caches must share a dtype."
    assert nope_cache.dtype == jnp.uint8, "Caches must be uint8."
    assert nope_cache.shape[2:] == (word_bytes, tile_lane_bytes), (
        f"nope_cache must be tiled (..., {word_bytes}, {tile_lane_bytes}), "
        f"got {nope_cache.shape}"
    )
    assert rope_cache.shape[2:] == (word_bytes, tile_lane_bytes), (
        f"rope_cache must be tiled (..., {word_bytes}, {tile_lane_bytes}), "
        f"got {rope_cache.shape}"
    )
    rope_out_cols = rope_cache.shape[3]

    # Flatten both caches to 128-wide rows and view as raw bytes.
    nope_cache = nope_cache.reshape(-1, nope_cache.shape[3])
    rope_cache = rope_cache.reshape(-1, rope_cache.shape[3])
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None, "SparseCore info is missing."
    out_size = indices.size
    num_simd_lanes = sc_info.num_lanes
    num_cores = sc_info.num_cores * sc_info.num_subcores
    row_subchunk_size = num_simd_lanes

    if num_valid_indices is None:
        valid_indices = jnp.full((row_subchunk_size,), out_size, dtype=jnp.int32)
    else:
        valid_indices = jnp.full(
            (row_subchunk_size,), num_valid_indices, dtype=jnp.int32
        )

    # `num_streams` independent `pl.Indirect` gathers are issued per
    # pipeline step to keep multiple gather DMAs in flight.
    # See `outer_pipeline` for details.
    num_streams = NUM_STREAMS
    if num_row_subchunks is None:
        # Each subcore owns num_row_subchunks * num_lanes consecutive rows, so
        # a block bigger than out_size leaves subcores idle: with 32 subchunks a
        # decode step's 2048 rows would all land on 4 of the 32 subcores.
        num_row_subchunks = num_streams
        while num_row_subchunks < 32 and (
            row_subchunk_size * num_row_subchunks * num_cores < out_size
        ):
            num_row_subchunks *= 2
    assert num_row_subchunks % num_streams == 0, (
        f"{num_streams=} must divide {num_row_subchunks=}."
    )
    row_chunk_size = row_subchunk_size * num_row_subchunks
    block_size = row_chunk_size * num_cores
    out_pad_size = ((out_size + block_size - 1) // block_size) * block_size - out_size
    indices = jnp.pad(indices, ((0, out_pad_size)))
    # Exact-size outputs need every pipeline step to lie fully inside or fully
    # past out_size (see the docstring); with no padding there is nothing to do.
    step_rows = num_streams * row_subchunk_size
    exact = out_pad_size > 0 and out_size % step_rows == 0
    out_rows = out_size if exact else out_size + out_pad_size
    scratch_types: tuple[Any, ...] = (pltpu.SemaphoreType.DMA((num_streams,)),)
    if exact and write_rope:
        rope_rows = num_streams * row_subchunk_size * rope_cache.dtype.itemsize // 4
        scratch_types += (
            pltpu.VMEM((rope_rows, rope_out_cols), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
        )
    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    nope_out_type = jax.ShapeDtypeStruct(
        (out_rows * word_bytes, tile_lane_bytes), jnp.uint8
    )
    out_type: Any = (
        (
            nope_out_type,
            jax.ShapeDtypeStruct((out_rows, rope_out_cols), jnp.uint8),
        )
        if write_rope
        else nope_out_type
    )
    kernel_out = cast(
        Any,
        pl.kernel(
            functools.partial(
                main_kernel,
                core_axis_name=vector_mesh.core_axis_name,
                subcore_axis_name=vector_mesh.subcore_axis_name,
                num_row_subchunks=num_row_subchunks,
                num_streams=num_streams,
                exact_out_size=out_size if exact else None,
                gather_rope=gather_rope,
                write_rope=write_rope,
            ),
            out_type=out_type,
            # One DMA semaphore per stream for the direct nope gather-buffer -> HBM
            # copies issued in `main_kernel` (plus, for exact outputs with
            # write_rope=True, the rope staging buffer and its semaphore).
            scratch_types=scratch_types,
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=True,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            mesh=vector_mesh,
            name="sc_dsa_gather",
        )(nope_cache, rope_cache, indices, valid_indices),
    )
    if not write_rope:
        nope_out = kernel_out.reshape(-1, word_bytes, tile_lane_bytes)
        return (nope_out if exact else nope_out[:out_size]), None
    nope_out, rope_out = kernel_out
    if exact:
        return nope_out.reshape(-1, word_bytes, tile_lane_bytes), rope_out
    return (
        nope_out.reshape(-1, word_bytes, tile_lane_bytes)[:out_size],
        rope_out[:out_size],
    )
