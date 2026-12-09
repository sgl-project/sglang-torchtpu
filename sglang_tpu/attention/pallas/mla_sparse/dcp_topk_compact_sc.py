# SPDX-License-Identifier: Apache-2.0
"""DCP top-k localization and left-compaction in one SparseCore Pallas pass.

TensorCore filters and localizes the global top-k indices to ``-1`` for
non-owned entries; SparseCore then left-compacts each row across all
``(num_cores * num_subcores)`` vector subcores via ``plsc.store_compressed``
and ``plsc.all_reduce_population_count``.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

_SCAN_UNROLL = 8


def _get_sparse_core_info():
    try:
        return pltpu.get_tpu_info().sparse_core
    except Exception:
        return None


def dcp_topk_compact_sc_supported(
    rows_shape: tuple[int, int],
    *,
    page_size: int,
    dcp_size: int,
    group: int = 1,
) -> bool:
    del page_size, dcp_size, group
    num_tokens, width = rows_shape
    if num_tokens <= 0 or width <= 0:
        return False
    sc = _get_sparse_core_info()
    if sc is None:
        return False
    return width % sc.num_lanes == 0


def _filter_and_localize(
    rows: jax.Array,
    dcp_rank: jax.Array,
    *,
    page_size: int,
    dcp_size: int,
) -> jax.Array:
    rows = rows.astype(jnp.int32)
    rank = dcp_rank.astype(jnp.int32).reshape(())
    if page_size & (page_size - 1) == 0:
        page_shift = page_size.bit_length() - 1
        chunk = rows >> page_shift
        offset = rows & (page_size - 1)
    else:
        chunk = rows // page_size
        offset = rows % page_size

    if dcp_size & (dcp_size - 1) == 0:
        dcp_shift = dcp_size.bit_length() - 1
        owned = (rows >= 0) & ((chunk & (dcp_size - 1)) == rank)
        local_chunk = chunk >> dcp_shift
    else:
        owned = (rows >= 0) & (chunk % dcp_size == rank)
        local_chunk = chunk // dcp_size

    if page_size & (page_size - 1) == 0:
        local = (local_chunk << page_shift) | offset
    else:
        local = local_chunk * page_size + offset
    return jnp.where(owned, local, jnp.int32(-1))


def _kernel(
    rows_hbm,  # i32[padded_tokens * width]
    out_hbm,  # i32[padded_tokens * kernel_out_width]
    rowbuf_vmem,  # i32[width + lanes]
    *,
    num_tokens: int,
    width: int,
    out_width: int,
    num_waves: int,
    lanes: int,
    num_cores: int,
    num_subcores: int,
):
    flat = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
    in_chunks = width // lanes
    out_chunks = out_width // lanes

    def pipeline_step(rows_vmem, out_vmem):
        row = pl.program_id(0) * (num_cores * num_subcores) + flat

        def fill(i):
            rowbuf_vmem[pl.ds(i * lanes, lanes)] = jnp.full((lanes,), -1, jnp.int32)

        # Pad up front; the scan below only overwrites the owned prefix.
        plsc.parallel_loop(0, in_chunks, unroll=4)(fill)

        def emit(i, woff):
            g = rows_vmem[pl.ds(i * lanes, lanes)]
            owned = g >= 0
            plsc.store_compressed(rowbuf_vmem.at[pl.ds(woff, lanes)], g, mask=owned)
            return woff + plsc.all_reduce_population_count(owned)[0]

        plsc.parallel_loop(
            0,
            jnp.where(row < num_tokens, in_chunks, 0),
            unroll=_SCAN_UNROLL,
            carry=jnp.int32(0),
        )(emit)

        def copy_out(i):
            out_vmem[pl.ds(i * lanes, lanes)] = rowbuf_vmem[pl.ds(i * lanes, lanes)]

        plsc.parallel_loop(0, in_chunks, unroll=4)(copy_out)

        if out_chunks > in_chunks:

            def pad_tail(i):
                out_vmem[pl.ds((in_chunks + i) * lanes, lanes)] = jnp.full(
                    (lanes,), -1, jnp.int32
                )

            plsc.parallel_loop(0, out_chunks - in_chunks, unroll=4)(pad_tail)

    cores_per_chip = num_cores * num_subcores
    buf_count = 1 if num_waves == 1 else 2
    in_specs = (
        pl.BlockSpec(
            (width,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
    )
    out_specs = pl.BlockSpec(
        (out_width,),
        lambda w: (w * cores_per_chip + flat,),
        pipeline_mode=pl.Buffered(buf_count),
    )
    pltpu.emit_pipeline(
        pipeline_step, grid=(num_waves,), in_specs=in_specs, out_specs=out_specs
    )(rows_hbm, out_hbm)


@functools.partial(
    jax.jit, static_argnames=("page_size", "dcp_size", "group", "out_width")
)
def dcp_topk_compact_sc(
    rows: jax.Array,  # i32[num_tokens, width]
    dcp_rank: jax.Array,  # i32[1] or scalar
    *,
    page_size: int,
    dcp_size: int,
    group: int = 1,
    out_width: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Localize and left-compact ``rows`` in one SparseCore Pallas pass.

    Returns ``(packed i32[num_tokens, out_width], owns bool[num_tokens])``.
    """
    del group
    num_tokens, width = rows.shape
    sc = _get_sparse_core_info()
    if sc is None:
        raise NotImplementedError("SparseCore is not available")

    lanes = sc.num_lanes
    rows_per_wave = sc.num_cores * sc.num_subcores
    if width % lanes != 0:
        raise ValueError(f"width ({width}) must be a multiple of {lanes}")

    target_width = width if out_width is None else out_width
    fuse_pad = target_width >= width and target_width % lanes == 0
    kernel_out_width = target_width if fuse_pad else width

    masked_rows = _filter_and_localize(
        rows, dcp_rank, page_size=page_size, dcp_size=dcp_size
    )
    num_waves = (num_tokens + rows_per_wave - 1) // rows_per_wave
    padded_tokens = num_waves * rows_per_wave
    if padded_tokens > num_tokens:
        masked_rows = jnp.pad(
            masked_rows, ((0, padded_tokens - num_tokens), (0, 0)), constant_values=-1
        )

    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = pl.kernel(
        functools.partial(
            _kernel,
            num_tokens=num_tokens,
            width=width,
            out_width=kernel_out_width,
            num_waves=num_waves,
            lanes=lanes,
            num_cores=sc.num_cores,
            num_subcores=sc.num_subcores,
        ),
        out_type=jax.ShapeDtypeStruct((padded_tokens * kernel_out_width,), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=(pltpu.VMEM((width + lanes,), jnp.int32),),
        mesh=mesh,
        name=f"dcp_topk_compact_sc_b{num_tokens}_w{width}_ow{kernel_out_width}",
    )(masked_rows.reshape(-1))
    packed = out.reshape(padded_tokens, kernel_out_width)[:num_tokens]
    if target_width > kernel_out_width:
        packed = jnp.pad(
            packed, ((0, 0), (0, target_width - kernel_out_width)), constant_values=-1
        )
    elif target_width < kernel_out_width:
        packed = packed[:, :target_width]
    return packed, packed[:, 0] >= 0
