# SPDX-License-Identifier: Apache-2.0
"""Torch/XLA custom-op bridge for the fused EP16/TP2 prefill MoE Pallas kernel."""

import functools
from threading import Lock

_OPS: dict = {}
_LOCK = Lock()


def get_fused_prefill_moe_op(
    seq_len: int,
    *,
    gu_k_blocks: int = 0,
    dn_k_blocks: int = 0,
):
    """Return a cached ``cpu_export_jax_op`` running ``prefill_moe.fused`` for ``seq_len``.

    Supported ``seq_len``: 512, 1024, 2048, 4096, 8192 (16384 is dispatched as two
    8192 halves by the caller).
    """
    key = (int(seq_len), int(gu_k_blocks), int(dn_k_blocks))
    op = _OPS.get(key)
    if op is not None:
        return op
    with _LOCK:
        op = _OPS.get(key)
        if op is not None:
            return op
        op = _build_op(*key)
        _OPS[key] = op
        return op


def _build_op(seq_len: int, gu_k_blocks: int, dn_k_blocks: int):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.megakernels.k3_megakernel.prefill_moe import prefill_megakernel as k
    from sglang_tpu.megakernels.k3_megakernel.prefill_moe.fused import _layer_kernel
    from sglang_tpu.megakernels.k3_megakernel.prefill_moe.layer import routed_experts_prepared
    from sglang_tpu.kernels.sp_collectives import _mesh_and_tables
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh, tables = _mesh_and_tables(32)
    if mesh.size != 32 or tables is None:
        raise ValueError(
            f"Fused EP16/TP2 prefill MoE requires 32 TensorCores + ring tables, got mesh={mesh.size}"
        )
    if seq_len not in (512, 1024, 2048, 4096, 8192):
        raise ValueError(f"Unsupported seq_len={seq_len} for fused prefill MoE")

    rows = seq_len // 32
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    shape = (seq_len // 8, 128)
    bf16 = jnp.bfloat16
    workspace_shapes = [
        ((rows, 7168), bf16),
        ((seq_len, 2, 1792), bf16),
        ((seq_len * 16, 1536), bf16),
    ]
    output_specs = [hbm] * 3
    if seq_len == 8192:
        workspace_shapes += [
            (shape, jnp.int32),
            (shape, jnp.float32),
            ((56,), jnp.int32),
            ((rows, 7168), bf16),
            ((1,), jnp.int32),
        ]
        output_specs += [hbm] * 4 + [pl.BlockSpec()]

    kernel = pl.pallas_call(
        _layer_kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(s, d) for s, d in workspace_shapes),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=(hbm,) * 13,
            out_specs=tuple(output_specs),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=16,
            vmem_limit_bytes=64 * 1024**2,
            disable_bounds_checks=True,
            shape_invariant_numerics=False,
        ),
        name=f"k3mk_fused_moe_pallas_{seq_len}",
    )

    def _local(
        hidden,
        prefix,
        router,
        router_bias,
        latent_down,
        shared_gu,
        shared_down,
        expert_gu,
        expert_gu_scale,
        expert_down,
        expert_down_scale,
        latent_norm,
        latent_up,
        m_idx,
    ):
        # Scales are pre-sliced and pre-reshaped to 5D [L, 56, nb, 1, N] (or 4D u8)
        # once at server init so zero HBM copy / reformat occurs inside the layer loop.
        gu_s = expert_gu_scale
        dn_s = expert_down_scale
        length = jnp.asarray([seq_len], dtype=jnp.int32)
        slot = m_idx.reshape((1,)).astype(jnp.int32)
        control = jnp.concatenate((length, slot))
        outputs = kernel(
            jnp.asarray(tables),
            control,
            hidden,
            router,
            router_bias,
            latent_down,
            shared_gu,
            shared_down,
            expert_gu,
            gu_s,
            expert_down,
            dn_s,
            latent_norm,
            latent_up,
            prefix,
        )
        if seq_len < 8192:
            return outputs[0]
        final, latent, _, ids, probs, counts, shared, maximum = outputs

        def overflow():
            reduced = routed_experts_prepared(
                latent,
                ids.reshape(-1),
                probs.reshape(-1),
                counts,
                expert_gu,
                gu_s,
                expert_down,
                dn_s,
                reduce_tables=tables,
                expert_layer=slot,
                global_route_max=maximum[0],
            )
            # Inline epilogue without jax.lax.axis_index("model") so torch_tpu's
            # SPMD partitioner never sees a bare partitionId op outside pallas_call.
            mean = jnp.mean(reduced * reduced, axis=-1, keepdims=True)
            normed = (
                reduced
                * jax.lax.rsqrt(mean + 1e-5)
                * latent_norm[slot[0], 0, :3584]
            ).astype(jnp.bfloat16)
            up = jnp.dot(
                normed, latent_up[slot[0]], preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            return (prefix + shared + up).astype(jnp.bfloat16)

        return jax.lax.cond(maximum[0] <= 32768, lambda: final, overflow)

    in_specs = (P("model"),) * 13 + (P(),)
    out_specs = (P("model"),)
    sharded = jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=P("model"),
        check_vma=False,
    )

    def _wrapped(
        hidden: jax.Array,
        prefix: jax.Array,
        router: jax.Array,
        router_bias: jax.Array,
        latent_down: jax.Array,
        shared_gu: jax.Array,
        shared_down: jax.Array,
        expert_gu: jax.Array,
        expert_gu_scale: jax.Array,
        expert_down: jax.Array,
        expert_down_scale: jax.Array,
        latent_norm: jax.Array,
        latent_up: jax.Array,
        m_idx: jax.Array,
    ) -> jax.Array:
        return sharded(
            hidden,
            prefix,
            router,
            router_bias,
            latent_down,
            shared_gu,
            shared_down,
            expert_gu,
            expert_gu_scale,
            expert_down,
            expert_down_scale,
            latent_norm,
            latent_up,
            m_idx,
        )

    return cpu_export_jax_op(
        f"sglang_tpu_k3mk::fused_prefill_moe_ep16_t{seq_len}_g{gu_k_blocks}_d{dn_k_blocks}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
    )
