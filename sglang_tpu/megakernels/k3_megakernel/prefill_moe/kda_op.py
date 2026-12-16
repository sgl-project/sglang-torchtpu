# SPDX-License-Identifier: Apache-2.0
"""Torch/XLA custom-op bridge for the fused KDA prefill Pallas kernel."""

import functools
from threading import Lock

_KDA_OPS: dict = {}
_KDA_LOCK = Lock()


def get_fused_prefill_kda_op(seq_len: int, *, eps: float = 1e-5):
    """Return a cached ``cpu_export_jax_op`` running ``_kda_layer_body`` for ``seq_len``.

    Supported ``seq_len``: 512, 1024, 2048, 4096, 8192 (16384 is dispatched as two
    8192 halves carrying ``(rec, hist)`` state by the caller).
    """
    key = (int(seq_len), float(eps))
    op = _KDA_OPS.get(key)
    if op is not None:
        return op
    with _KDA_LOCK:
        op = _KDA_OPS.get(key)
        if op is not None:
            return op
        op = _build_kda_op(*key)
        _KDA_OPS[key] = op
        return op


def _build_kda_op(seq_len: int, eps: float):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.megakernels.k3_megakernel.prefill_moe import pool_alias
    from sglang_tpu.megakernels.k3_megakernel.prefill_moe import prefill_megakernel as k
    from sglang_tpu.kernels.sp_collectives import _mesh_and_tables
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh, tables = _mesh_and_tables(32)
    if mesh.size != 32 or tables is None:
        raise ValueError(
            f"Fused KDA prefill requires 32 TensorCores + ring tables, got mesh={mesh.size}"
        )
    k.check_window(seq_len, "fused norm/gather/KDA")

    segments = 1
    state_lead = (segments,)
    rows, width = seq_len // 32, 7168
    stripe = k.window_stripe(rows)
    blocks = rows // stripe
    streams = len(k._half_ring_streams(width))
    pool_bytes = max(
        sum(
            pool_alias.storage_size(shape, jnp.dtype(dtype))
            for shape, dtype in k._kda_mix_shapes(stripe)
        ),
        sum(
            pool_alias.storage_size(shape, jnp.dtype(dtype))
            for shape, dtype in k._kda_reduce_shapes(stripe)
        ),
    )
    shapes = (
        jax.ShapeDtypeStruct((width, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((width, 1664), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 3, 3, 128), jnp.float32),
        jax.ShapeDtypeStruct((3, 1), jnp.float32),
        jax.ShapeDtypeStruct((3, 128), jnp.float32),
        jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )
    scratch = (
        pltpu.VMEM((pool_bytes // 128, 128), jnp.uint8),
        *k.mixture_norm_tiled_scratch_shapes(width, stripe)[4:],
        pltpu.SemaphoreType.DMA((streams,)),
        pltpu.SemaphoreType.DMA((streams,)),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA((2, streams)),
        pltpu.SemaphoreType.DMA((streams,)),
        pltpu.SemaphoreType.DMA((2, streams)),
        pltpu.SemaphoreType.REGULAR((streams,)),
        pltpu.SemaphoreType.DMA,
        pltpu.VMEM((384, width), jnp.bfloat16),
        pltpu.VMEM((2, 128, width), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((2,)),
        *k.kda_prefill_tiled_scratch_shapes(width, 128, *shapes),
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    output_shapes = (
        jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((seq_len, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((seq_len, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((*state_lead, 3, 128, 128), jnp.float32),
        jax.ShapeDtypeStruct((*state_lead, 3, 3, 3, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((*state_lead, 3, 128, 128), jnp.float32),
        jax.ShapeDtypeStruct((*state_lead, 3, 3, 3, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((seq_len, width), jnp.bfloat16),
    )
    call = pl.pallas_call(
        functools.partial(
            k._kda_layer_body, count=segments, eps=eps, blocks=blocks
        ),
        out_shape=output_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(1, k.HALF_STEPS * (blocks + 2)),
            in_specs=(hbm,) * 14,
            out_specs=(hbm,) * len(output_shapes),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=17,
            vmem_limit_bytes=64 * 1024**2,
        ),
        name=f"k3mk_fused_kda_pallas_{seq_len}",
    )

    def _local(
        prefix,
        blocks_in,
        folded,
        norm,
        k_gate,
        k_fb,
        k_projection,
        k_conv,
        k_a_log,
        k_dt,
        k_norm,
        k_o,
        rec,
        hist,
        active,
        length,
        slot,
        segment_desc,
    ):
        outputs = call(
            slot.reshape((1,)).astype(jnp.int32),
            segment_desc.reshape((3,)).astype(jnp.int32),
            active.reshape((1,)).astype(jnp.int32),
            jnp.asarray(tables, jnp.int32),
            length.reshape((1,)).astype(jnp.int32),
            prefix,
            blocks_in,
            folded,
            norm,
            k_gate,
            k_fb,
            k_projection,
            k_conv,
            k_a_log,
            k_dt,
            k_norm,
            rec,
            hist,
            k_o,
        )
        _, _, _, new_rec, new_hist, final, rec_at, hist_at, _ = outputs
        return final, new_rec, new_hist, rec_at, hist_at

    in_specs = (P("model"),) * 14 + (P(), P(), P(), P())
    out_specs = (P("model"),) * 5
    sharded = jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )

    def _wrapped(
        prefix: jax.Array,
        blocks_in: jax.Array,
        folded: jax.Array,
        norm: jax.Array,
        k_gate: jax.Array,
        k_fb: jax.Array,
        k_projection: jax.Array,
        k_conv: jax.Array,
        k_a_log: jax.Array,
        k_dt: jax.Array,
        k_norm: jax.Array,
        k_o: jax.Array,
        rec: jax.Array,
        hist: jax.Array,
        active: jax.Array,
        length: jax.Array,
        slot: jax.Array,
        segment_desc: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return sharded(
            prefix,
            blocks_in,
            folded,
            norm,
            k_gate,
            k_fb,
            k_projection,
            k_conv,
            k_a_log,
            k_dt,
            k_norm,
            k_o,
            rec,
            hist,
            active,
            length,
            slot,
            segment_desc,
        )

    return cpu_export_jax_op(
        f"sglang_tpu_k3mk::fused_prefill_kda_t{seq_len}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
    )
