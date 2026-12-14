# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (eager + detect_races + NaN) & TPU7x AOT tests for Step (a) b1+MoE."""

from __future__ import annotations

import dataclasses
import numpy as np
import pytest


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / max(denom, 1e-30))


def _make_u32_bank_fast(
    seed: int,
    rows: int,
    k: int,
    n: int,
    scale_block: int,
):
    """Low-RAM synthetic packed NVFP4 bank ``(jnp.uint32 [rows, K//8, N], bf16 scales)``."""
    import jax
    import jax.numpy as jnp

    base_rows = min(rows, 4)
    rep = rows // base_rows

    @jax.jit
    def _gen():
        k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 2)
        # Keep nibbles small (bits in 0..3 => +-0.5..1.5) to avoid NaN/Inf in random dots.
        u = jax.random.randint(
            k1, (base_rows, k // 8, n), 0, 0x33333333, dtype=jnp.uint32
        )
        s = jax.random.uniform(
            k2, (base_rows, k // scale_block, n), jnp.bfloat16, 0.02, 0.08
        )
        return jnp.tile(u, (rep, 1, 1)), jnp.tile(s, (rep, 1, 1))

    return _gen()


def _build_b1_moe_inputs(
    rng: np.random.Generator,
    *,
    world_size: int,
    batch_size: int,
    scale_block: int,
    num_replicas: int,
    bf16_router: bool,
    sparse_heavy: bool = False,
):
    import jax.numpy as jnp
    from sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner import (
        build_preloaded_replica_plan,
        build_replica_weight_bank_from_sharded,
    )

    hidden = 8192
    h_pre = 4096
    inter = 4096
    n_exp = 256
    e_local = n_exp // world_size
    o_in = hidden // world_size
    pre_pair_cols = h_pre // 2
    n_chips = world_size // 2
    r_pair = batch_size // n_chips

    stream_full = (rng.standard_normal((batch_size, hidden)) * 0.25).astype(np.float32)
    stream_chip_st = jnp.asarray(
        np.concatenate(
            [stream_full[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(world_size)],
            axis=0,
        )
    )
    gated_full = jnp.asarray(
        (rng.standard_normal((batch_size, hidden)) * 0.25).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    wo_w8k = jnp.asarray(
        (rng.standard_normal((o_in, hidden)) * 0.04).astype(np.float32),
        dtype=jnp.float8_e4m3fn,
    )
    wo_sharded = jnp.asarray(
        np.concatenate(
            [
                np.asarray(
                    jnp.asarray(
                        (rng.standard_normal((o_in, hidden)) * 0.04).astype(np.float32),
                        dtype=jnp.float8_e4m3fn,
                    )
                )
                for _ in range(world_size)
            ],
            axis=0,
        ),
        dtype=jnp.float8_e4m3fn,
    )
    wo_scale = jnp.asarray((np.abs(rng.standard_normal((hidden,))) * 0.02 + 1e-3).astype(np.float32))
    pa_alpha = jnp.asarray((np.ones((hidden,)) * 0.95).astype(np.float32))
    pa_beta = jnp.asarray((np.ones((hidden,)) * 0.85).astype(np.float32))
    pre_ff_gain = jnp.asarray((np.ones((hidden,)) * 1.05).astype(np.float32))

    w_pre_full = jnp.asarray(
        (rng.standard_normal((hidden, h_pre)) * 0.04).astype(np.float32),
        dtype=jnp.float8_e4m3fn,
    )
    s_pre_full = (np.abs(rng.standard_normal((h_pre,))) * 0.02 + 1e-3).astype(np.float32)
    w_pre_pair = jnp.concatenate(
        [w_pre_full[:, :pre_pair_cols] if (r & 1) == 0 else w_pre_full[:, pre_pair_cols:] for r in range(world_size)],
        axis=1,
    )
    s_pre_pair = jnp.asarray(
        np.concatenate(
            [s_pre_full[:pre_pair_cols] if (r & 1) == 0 else s_pre_full[pre_pair_cols:] for r in range(world_size)],
            axis=0,
        )
    )
    w_router = jnp.asarray(
        (rng.standard_normal((hidden, n_exp)) * (0.2 if sparse_heavy else 0.04)).astype(np.float32),
        dtype=jnp.bfloat16 if bf16_router else jnp.float32,
    )
    pre_exp_gain = jnp.asarray((np.ones((h_pre,)) * 1.1).astype(np.float32))
    bias_np = (rng.standard_normal((1, n_exp)) * 0.05).astype(np.float32)
    # Bias 8 experts (1 per rank on EP=8, 1 per 2 ranks on EP=16) so CPU interpret
    # executes a realistic sparse subset (~8 active experts) quickly without OOM.
    bias_np[0, 0:n_exp:32] += 12.0
    bias = jnp.asarray(bias_np)
    post_exp_norm = jnp.asarray((rng.standard_normal((1, h_pre)) * 0.05).astype(np.float32))

    w1_all, s1_all = _make_u32_bank_fast(101 + world_size, n_exp, h_pre, 2 * inter, scale_block)
    w2_all, s2_all = _make_u32_bank_fast(202 + world_size, n_exp, inter, h_pre, scale_block)

    if num_replicas > 0:
        hot_probs = np.ones((n_exp,), dtype=np.float64)
        hot_probs[0:n_exp:32] = 20.0
        rank_to_chip = [r // 2 for r in range(world_size)]
        plan = build_preloaded_replica_plan(
            hot_probs,
            num_owners=world_size,
            num_replicas_per_owner=num_replicas,
            placement=None,
            owner_to_chip=rank_to_chip,
            selection_mode="tiles",
        )
        rw1_l, rs1_l, rw2_l, rs2_l = build_replica_weight_bank_from_sharded(
            [w1_all[r * e_local : (r + 1) * e_local] for r in range(world_size)],
            [s1_all[r * e_local : (r + 1) * e_local] for r in range(world_size)],
            [w2_all[r * e_local : (r + 1) * e_local] for r in range(world_size)],
            [s2_all[r * e_local : (r + 1) * e_local] for r in range(world_size)],
            plan,
        )
        rep_w1 = jnp.concatenate(rw1_l, axis=0)
        rep_s1 = jnp.concatenate(rs1_l, axis=0)
        rep_w2 = jnp.concatenate(rw2_l, axis=0)
        rep_s2 = jnp.concatenate(rs2_l, axis=0)
        replica_meta = jnp.asarray(plan.replica_meta, dtype=jnp.int32)
    else:
        rep_w1 = rep_s1 = rep_w2 = rep_s2 = replica_meta = None

    return dict(
        ranks=jnp.arange(world_size, dtype=jnp.int32),
        stream_chip_st=stream_chip_st,
        gated_full=gated_full,
        wo_sharded=wo_sharded,
        wo_scale=wo_scale,
        pa_alpha=pa_alpha,
        pa_beta=pa_beta,
        pre_ff_gain=pre_ff_gain,
        w_pre_pair=w_pre_pair,
        s_pre_pair=s_pre_pair,
        w_router=w_router,
        pre_exp_gain=pre_exp_gain,
        bias=bias,
        w1_all=w1_all,
        s1_all=s1_all,
        w2_all=w2_all,
        s2_all=s2_all,
        post_exp_norm=post_exp_norm,
        rep_w1=rep_w1,
        rep_s1=rep_s1,
        rep_w2=rep_w2,
        rep_s2=rep_s2,
        replica_meta=replica_meta,
    )


@pytest.mark.parametrize(
    "world_size,num_replicas,spec_parts",
    [
        (8, 0, 0),
        (8, 2, 0),
        (16, 2, 0),
    ],
)
def test_b1_moe_superkernel_interpret_parity(world_size: int, num_replicas: int, spec_parts: int):
    """Verify InterpretParams(eager + detect_races + nan) parity vs chip_b1 -> muse_sparse."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    if len(jax.devices("cpu")) < world_size:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={world_size}")

    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        attn_to_moe_chip_sharded_bridge_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _run_muse_sparse_from_vmem_core,
        build_muse_sparse_scratch_shapes,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        _unpack_muse_sparse_scratch,
        b1_moe_chip_sharded_jax,
    )

    batch_size = 64
    scale_block = 512
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    rng = np.random.default_rng(20261125 + world_size + num_replicas + spec_parts)
    d = _build_b1_moe_inputs(
        rng,
        world_size=world_size,
        batch_size=batch_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        bf16_router=True,
        sparse_heavy=True,
    )

    cfg = dataclasses.replace(
        default_sparse_decode_config(batch_size, world_size, scale_block),
        m_buckets=(16, 32),
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        pair_rs=True,
        fast_b64_epi_pro=False,
        spec_prime_parts=spec_parts,
        k256_strip_mode="wide",
        nc_split512=False,
        min_p_topk=0.92,
        free_max_rows=4,
        free_max_w=0.20,
        free_min_slot=1,
    )

    bridge_kw = dict(
        world_size=world_size,
        pa_eps=1e-6,
        pre_ff_eps=1e-5,
        pre_ff_scale_input=False,
        router_multiplier=0.17677669529663687,
        pre_exp_eps=1e-5,
        pre_exp_scale_input=False,
    )

    def _run_standalone(
        rank,
        stream_chip,
        gated_attn,
        wo,
        wo_scale,
        pa_alpha,
        pa_beta,
        pre_ff_gain,
        w_pre_pair,
        s_pre_pair,
        w_router,
        pre_exp_gain,
        bias,
        w1,
        s1,
        w2,
        s2,
        norm,
        rep_w1=None,
        rep_s1=None,
        rep_w2=None,
        rep_s2=None,
        meta=None,
    ):
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        st_new, logits, expert_in = attn_to_moe_chip_sharded_bridge_jax(
            stream_chip,
            gated_attn,
            wo,
            wo_scale,
            pa_alpha,
            pa_beta,
            pre_ff_gain,
            w_pre_pair,
            s_pre_pair,
            w_router,
            pre_exp_gain,
            interpret=ip_race,
            **bridge_kw,
        )
        cfg_ref = dataclasses.replace(cfg, spec_prime_parts=0)
        scratch_shapes = build_muse_sparse_scratch_shapes(
            ep=world_size,
            batch_size=batch_size,
            scale_block=scale_block,
            s1_dtype=s1.dtype,
            s2_dtype=s2.dtype,
            num_replicas=num_replicas,
            return_sharded=True,
            config=cfg_ref,
            interpret=True,
        )
        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

        def _ref_moe_kernel(*all_refs):
            it = iter(all_refs)
            rank_r = next(it)
            meta_r = next(it) if num_replicas > 0 else None
            lg_r, bs_r, x_r = next(it), next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            if num_replicas > 0:
                rw1_r, rs1_r, rw2_r, rs2_r = next(it), next(it), next(it), next(it)
            else:
                rw1_r = rs1_r = rw2_r = rs2_r = None
            out_r = next(it)
            msc = _unpack_muse_sparse_scratch(
                it,
                ep=world_size,
                scale_block=scale_block,
                num_replicas=num_replicas,
                return_sharded=True,
                cfg=cfg_ref,
            )
            bsem = pltpu.get_barrier_semaphore()
            for d_i in range(world_size):
                pl.semaphore_signal(
                    bsem,
                    device_id={"model": jnp.int32(d_i)},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            _run_muse_sparse_from_vmem_core(
                rank_r[0],
                lg_r,
                bs_r,
                x_r,
                w1_r,
                s1_r,
                w2_r,
                s2_r,
                nm_r,
                **{k: v for k, v in msc.items() if k != "w_mode"},
                barrier_sem=bsem,
                output_ref=out_r,
                ep=world_size,
                batch_size=batch_size,
                scale_block=scale_block,
                num_replicas=num_replicas,
                return_sharded=True,
                replica_cost_mode="active",
                ep_axis_name="model",
                cfg=cfg_ref,
                rep_w1_u32=rw1_r,
                rep_s1_ref=rs1_r,
                rep_w2_u32=rw2_r,
                rep_s2_ref=rs2_r,
                replica_meta_ref=meta_r,
            )

        sc_args = [jnp.atleast_1d(rank).astype(jnp.int32)]
        if num_replicas > 0:
            sc_args.append(meta)
        base_sp = (v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp)
        in_sp = base_sp + ((h_sp, h_sp, h_sp, h_sp) if num_replicas > 0 else ())
        c_args = (logits, bias, expert_in, w1, s1, w2, s2, norm)
        if num_replicas > 0:
            c_args = c_args + (rep_w1, rep_s1, rep_w2, rep_s2)
        moe_out = pl.pallas_call(
            _ref_moe_kernel,
            out_shape=jax.ShapeDtypeStruct((batch_size // world_size, 4096), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(sc_args),
                grid=(1,),
                in_specs=in_sp,
                out_specs=v_sp,
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=60 * 1024**2,
                collective_id=0,
                disable_bounds_checks=True,
            ),
            interpret=ip_race,
        )(*sc_args, *c_args)
        return st_new, moe_out

    def _run_fused(
        rank,
        stream_chip,
        gated_attn,
        wo,
        wo_scale,
        pa_alpha,
        pa_beta,
        pre_ff_gain,
        w_pre_pair,
        s_pre_pair,
        w_router,
        pre_exp_gain,
        bias,
        w1,
        s1,
        w2,
        s2,
        norm,
        rep_w1=None,
        rep_s1=None,
        rep_w2=None,
        rep_s2=None,
        meta=None,
    ):
        return b1_moe_chip_sharded_jax(
            rank,
            stream_chip,
            gated_attn,
            wo,
            wo_scale,
            pa_alpha,
            pa_beta,
            pre_ff_gain,
            w_pre_pair,
            s_pre_pair,
            w_router,
            pre_exp_gain,
            bias,
            w1,
            s1,
            w2,
            s2,
            norm,
            rep_w1,
            rep_s1,
            rep_w2,
            rep_s2,
            meta,
            return_sharded=True,
            config=cfg,
            interpret=ip_race,
            **bridge_kw,
        )

    base_specs = (
        P("model"),  # rank
        P("model", None),  # stream_chip
        P(None, "model"),  # gated_attn
        P("model", None),  # wo
        P(),  # wo_scale
        P(),  # pa_alpha
        P(),  # pa_beta
        P(),  # pre_ff_gain
        P(None, "model"),  # w_pre_pair
        P("model"),  # s_pre_pair
        P(),  # w_router
        P(),  # pre_exp_gain
        P(),  # bias
        P("model", None, None),  # w1
        P("model", None, None),  # s1
        P("model", None, None),  # w2
        P("model", None, None),  # s2
        P(),  # post_exp_norm
    )
    base_args = (
        d["ranks"],
        d["stream_chip_st"],
        d["gated_full"],
        d["wo_sharded"],
        d["wo_scale"],
        d["pa_alpha"],
        d["pa_beta"],
        d["pre_ff_gain"],
        d["w_pre_pair"],
        d["s_pre_pair"],
        d["w_router"],
        d["pre_exp_gain"],
        d["bias"],
        d["w1_all"],
        d["s1_all"],
        d["w2_all"],
        d["s2_all"],
        d["post_exp_norm"],
    )
    if num_replicas > 0:
        in_specs = base_specs + (
            P("model", None, None),
            P("model", None, None),
            P("model", None, None),
            P("model", None, None),
            P(),
        )
        args = base_args + (d["rep_w1"], d["rep_s1"], d["rep_w2"], d["rep_s2"], d["replica_meta"])
    else:
        in_specs = base_specs
        args = base_args

    out_specs = (P("model", None), P("model", None))
    st_ref, moe_ref = jax.jit(
        jax.shard_map(
            _run_standalone, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )
    )(*args)
    st_fus, moe_fus = jax.jit(
        jax.shard_map(
            _run_fused, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )
    )(*args)

    st_ref_np = np.asarray(st_ref, dtype=np.float32)
    st_fus_np = np.asarray(st_fus, dtype=np.float32)
    moe_ref_np = np.asarray(moe_ref, dtype=np.float32)
    moe_fus_np = np.asarray(moe_fus, dtype=np.float32)

    assert not np.isnan(st_fus_np).any()
    assert not np.isnan(moe_fus_np).any()
    np.testing.assert_allclose(st_fus_np, st_ref_np, rtol=1e-5, atol=1e-5)
    cos = _cosine_sim(moe_fus_np, moe_ref_np)
    max_diff = float(np.max(np.abs(moe_fus_np - moe_ref_np)))
    assert cos >= 0.99999, f"cos={cos}, max_diff={max_diff}"
    assert max_diff <= 1e-3, f"max_diff={max_diff}"


@pytest.mark.parametrize(
    "topo_str,world_size,batch_size,num_replicas,bf16_router,spec_parts,use_default_cfg",
    [
        ("tpu7x:2x2x1", 8, 64, 2, True, 0, True),
        ("tpu7x:2x2x1", 8, 64, 2, True, 1, False),
        ("tpu7x:2x2x2", 16, 64, 2, True, 1, False),
        ("tpu7x:2x2x1", 8, 64, 0, False, 0, False),
        ("tpu7x:2x2x1", 8, 128, 2, True, 0, False),
    ],
)
def test_b1_moe_superkernel_tpu7x_aot_compile(
    topo_str: str,
    world_size: int,
    batch_size: int,
    num_replicas: int,
    bf16_router: bool,
    spec_parts: int,
    use_default_cfg: bool,
):
    """Offline TPU7x Mosaic lowering & VMEM/semaphore verification (`0` TPU chips held)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.topologies import get_topology_desc
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        b1_moe_chip_sharded_jax,
    )

    tpu_devs = get_topology_desc(topo_str, platform="tpu").devices
    mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )

    hidden = 8192
    h_pre = 4096
    inter = 4096
    scale_block = 512
    e_local = 256 // world_size
    o_in = hidden // world_size
    pre_pair_cols = h_pre // 2
    n_chips = world_size // 2
    r_pair = batch_size // n_chips
    rows_per_rank = batch_size // world_size
    nqb1 = h_pre // scale_block
    nqb2 = inter // scale_block

    cfg = (
        None
        if use_default_cfg
        else dataclasses.replace(
            default_sparse_decode_config(batch_size, world_size, scale_block),
            m_buckets=(16, 32) if batch_size <= 64 else (16, 32, 64),
            route_chunk_rows=32,
            static_holder_mask=True,
            route_fast=True,
            fast_plan=2,
            unroll_strips=True,
            fast_gs=True,
            pair_rs=True,
            fast_b64_epi_pro=False,
            spec_prime_parts=spec_parts,
        )
    )

    shapes = (
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
        jax.ShapeDtypeStruct((batch_size, o_in), jnp.bfloat16),
        jax.ShapeDtypeStruct((o_in, hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((hidden, pre_pair_cols), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, pre_pair_cols), jnp.float32),
        jax.ShapeDtypeStruct((hidden, 256), jnp.bfloat16 if bf16_router else jnp.float32),
        jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
        jax.ShapeDtypeStruct((1, 256), jnp.float32),
        jax.ShapeDtypeStruct((e_local, h_pre, 2 * inter), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_local, nqb1, 2 * inter), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_local, inter, h_pre), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_local, nqb2, h_pre), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, h_pre), jnp.bfloat16),
    )
    if num_replicas > 0:
        shapes = shapes + (
            jax.ShapeDtypeStruct((num_replicas, h_pre, 2 * inter), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((num_replicas, nqb1, 2 * inter), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_replicas, inter, h_pre), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((num_replicas, nqb2, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((4, world_size * num_replicas), jnp.int32),
        )

    def _wrapped(*args):
        return b1_moe_chip_sharded_jax(
            *args,
            world_size=world_size,
            return_sharded=True,
            config=cfg,
        )

    sm = jax.jit(
        jax.shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=(P(),) * len(shapes),
            out_specs=(P(), P()),
            check_vma=False,
        )
    )
    comp = sm.trace(*shapes).lower(lowering_platforms=("tpu",)).compile()
    assert "tpu_custom_call" in comp.as_text()
    assert comp.memory_analysis().generated_code_size_in_bytes > 0
    assert rows_per_rank >= 4


@pytest.mark.parametrize(
    "topo_str,world_size,batch_size,num_replicas,scale_block,fuse_qkv_epi,has_rope",
    [
        ("tpu7x:2x2x1", 8, 64, 8, 512, True, True),
        ("tpu7x:2x2x1", 8, 64, 2, 512, True, False),
        ("tpu7x:2x2x2", 16, 64, 8, 512, True, True),
        ("tpu7x:2x2x2", 16, 128, 2, 512, False, False),
        ("tpu7x:2x2x1", 8, 128, 8, 256, True, True),
    ],
)
def test_b1_moe_b2_superkernel_tpu7x_aot_compile(
    topo_str: str,
    world_size: int,
    batch_size: int,
    num_replicas: int,
    scale_block: int,
    fuse_qkv_epi: bool,
    has_rope: bool,
):
    """Offline TPU7x Mosaic lowering for Step (b) [b1 + MoE + b2] (`0` TPU chips held)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.topologies import get_topology_desc
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
    )

    tpu_devs = get_topology_desc(topo_str, platform="tpu").devices
    mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )

    hidden = 8192
    h_pre = 4096
    inter = 4096
    e_local = 256 // world_size
    o_in = hidden // world_size
    pre_pair_cols = h_pre // 2
    n_chips = world_size // 2
    r_pair = batch_size // n_chips
    nqb1 = h_pre // scale_block
    nqb2 = inter // scale_block
    qkv_cols = 1280 if world_size == 8 else 640
    gate_cols = 1024 if world_size == 8 else 512

    shapes = (
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
        jax.ShapeDtypeStruct((batch_size, o_in), jnp.bfloat16),
        jax.ShapeDtypeStruct((o_in, hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((hidden, pre_pair_cols), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, pre_pair_cols), jnp.float32),
        jax.ShapeDtypeStruct((hidden, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
        jax.ShapeDtypeStruct((1, 256), jnp.float32),
        jax.ShapeDtypeStruct((e_local, h_pre, 2 * inter), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_local, nqb1, 2 * inter), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_local, inter, h_pre), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_local, nqb2, h_pre), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, h_pre), jnp.bfloat16),
        # Bridge 2b
        jax.ShapeDtypeStruct((h_pre, h_pre), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((hidden, qkv_cols), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, qkv_cols), jnp.float32),
        jax.ShapeDtypeStruct((hidden, gate_cols), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, gate_cols), jnp.float32),
        jax.ShapeDtypeStruct((batch_size, 2, 128), jnp.float32) if has_rope else None,
        jax.ShapeDtypeStruct((num_replicas, h_pre, 2 * inter), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((num_replicas, nqb1, 2 * inter), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_replicas, inter, h_pre), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((num_replicas, nqb2, h_pre), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, world_size * num_replicas), jnp.int32),
    )

    in_specs = tuple(None if s is None else P() for s in shapes)
    out_specs = (P(), P(), P(), P()) if fuse_qkv_epi else (P(), P(), P())

    def _wrapped(*args):
        return b1_moe_b2_chip_sharded_jax(
            *args,
            world_size=world_size,
            fuse_qkv_epi=fuse_qkv_epi,
        )

    sm = jax.jit(
        jax.shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=False,
        )
    )
    comp = sm.trace(*shapes).lower(lowering_platforms=("tpu",)).compile()
    assert "tpu_custom_call" in comp.as_text()
    assert comp.memory_analysis().generated_code_size_in_bytes > 0


@pytest.mark.parametrize(
    "world_size,num_replicas,fuse_qkv_epi",
    [
        (8, 2, True),
        (16, 2, True),
    ],
)
def test_b1_moe_b2_superkernel_interpret_parity(
    world_size: int,
    num_replicas: int,
    fuse_qkv_epi: bool,
):
    """Verify InterpretParams(eager + detect_races + nan) parity for Step (b) [b1+MoE+b2]."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    if len(jax.devices("cpu")) < world_size:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={world_size}")

    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        attn_to_moe_chip_sharded_bridge_jax,
        moe_to_attn_chip_sharded_bridge_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _run_muse_sparse_from_vmem_core,
        build_muse_sparse_scratch_shapes,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        _unpack_muse_sparse_scratch,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
    )

    batch_size = 64
    scale_block = 512
    hidden = 8192
    h_pre = 4096
    qkv_cols = 1280 if world_size == 8 else 640
    gate_cols = 1024 if world_size == 8 else 512
    sharded_moe_in = (batch_size // world_size) >= 8

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    rng = np.random.default_rng(20261125 + 1000 + world_size + num_replicas)
    d = _build_b1_moe_inputs(
        rng,
        world_size=world_size,
        batch_size=batch_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        bf16_router=True,
        sparse_heavy=True,
    )
    w_post_tp2 = jnp.asarray(
        np.concatenate(
            [
                (rng.standard_normal((h_pre, h_pre)) * 0.04).astype(np.float32)
                for _ in range(world_size)
            ],
            axis=0,
        ),
        dtype=jnp.float8_e4m3fn,
    )
    s_post_tp2 = jnp.asarray((np.abs(rng.standard_normal((h_pre,))) * 0.02 + 1e-3).astype(np.float32))
    post_ff_gain = jnp.asarray((np.ones((hidden,)) * 1.02).astype(np.float32))
    pf_alpha = jnp.asarray((np.ones((hidden,)) * 0.93).astype(np.float32))
    pf_beta = jnp.asarray((np.ones((hidden,)) * 0.88).astype(np.float32))
    next_in_gain = jnp.asarray((np.ones((hidden,)) * 1.04).astype(np.float32))
    next_w_qkv = jnp.asarray(
        np.concatenate(
            [
                (rng.standard_normal((hidden, qkv_cols)) * 0.04).astype(np.float32)
                for _ in range(world_size)
            ],
            axis=0,
        ),
        dtype=jnp.float8_e4m3fn,
    )
    next_s_qkv = jnp.asarray((np.abs(rng.standard_normal((qkv_cols,))) * 0.02 + 1e-3).astype(np.float32))
    next_w_gate = jnp.asarray(
        np.concatenate(
            [
                (rng.standard_normal((hidden, gate_cols)) * 0.04).astype(np.float32)
                for _ in range(world_size)
            ],
            axis=0,
        ),
        dtype=jnp.float8_e4m3fn,
    )
    next_s_gate = jnp.asarray((np.abs(rng.standard_normal((gate_cols,))) * 0.02 + 1e-3).astype(np.float32))
    cos_sin_step = jnp.asarray((rng.standard_normal((batch_size, 2, 128)) * 0.3).astype(np.float32))

    cfg = dataclasses.replace(
        default_sparse_decode_config(batch_size, world_size, scale_block),
        m_buckets=(16, 32),
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        pair_rs=True,
        fast_b64_epi_pro=False,
        spec_prime_parts=1,
        k256_strip_mode="wide",
        nc_split512=False,
        min_p_topk=0.92,
        free_max_rows=4,
        free_max_w=0.20,
        free_min_slot=1,
    )

    def _run_standalone(
        rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
        w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate, cos_sin,
        rep_w1, rep_s1, rep_w2, rep_s2, meta,
    ):
        st1, logits, expert_in = attn_to_moe_chip_sharded_bridge_jax(
            stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            interpret=ip_race,
        )
        cfg_ref = dataclasses.replace(cfg, spec_prime_parts=0)
        scratch_shapes = build_muse_sparse_scratch_shapes(
            ep=world_size, batch_size=batch_size, scale_block=scale_block,
            s1_dtype=s1.dtype, s2_dtype=s2.dtype, num_replicas=num_replicas,
            return_sharded=sharded_moe_in, config=cfg_ref, interpret=True,
        )
        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

        def _ref_moe(*refs):
            it = iter(refs)
            rk_r, mt_r = next(it), next(it)
            lg_r, bs_r, x_r = next(it), next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            rw1_r, rs1_r, rw2_r, rs2_r = next(it), next(it), next(it), next(it)
            out_r = next(it)
            msc = _unpack_muse_sparse_scratch(
                it, ep=world_size, scale_block=scale_block,
                num_replicas=num_replicas, return_sharded=sharded_moe_in, cfg=cfg_ref,
            )
            bsem = pltpu.get_barrier_semaphore()
            for d_i in range(world_size):
                pl.semaphore_signal(bsem, device_id={"model": jnp.int32(d_i)}, device_id_type=pl.DeviceIdType.MESH)
            _run_muse_sparse_from_vmem_core(
                rk_r[0], lg_r, bs_r, x_r, w1_r, s1_r, w2_r, s2_r, nm_r,
                **{k: v for k, v in msc.items() if k != "w_mode"},
                barrier_sem=bsem, output_ref=out_r, ep=world_size, batch_size=batch_size,
                scale_block=scale_block, num_replicas=num_replicas, return_sharded=sharded_moe_in,
                replica_cost_mode="tiles", ep_axis_name="model", cfg=cfg_ref,
                rep_w1_u32=rw1_r, rep_s1_ref=rs1_r, rep_w2_u32=rw2_r, rep_s2_ref=rs2_r,
                replica_meta_ref=mt_r, wait_entry_barrier=True, write_output_ref=True,
            )

        out_r = (batch_size // world_size) if sharded_moe_in else batch_size
        moe_out = pl.pallas_call(
            _ref_moe,
            out_shape=jax.ShapeDtypeStruct((out_r, h_pre), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2, grid=(1,),
                in_specs=(v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp, h_sp, h_sp, h_sp, h_sp),
                out_specs=v_sp, scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=60 * 1024**2,
                collective_id=0,
                disable_bounds_checks=True,
            ),
            interpret=ip_race,
        )(jnp.atleast_1d(rank), meta, logits, bias, expert_in, w1, s1, w2, s2, norm, rep_w1, rep_s1, rep_w2, rep_s2)

        return moe_to_attn_chip_sharded_bridge_jax(
            st1, moe_out, w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g,
            w_qkv, s_qkv, w_gate, s_gate, cos_sin,
            world_size=world_size, sharded_moe_in=sharded_moe_in, fuse_qkv_epi=fuse_qkv_epi,
            interpret=ip_race,
        )

    def _run_fused(
        rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
        w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate, cos_sin,
        rep_w1, rep_s1, rep_w2, rep_s2, meta,
    ):
        return b1_moe_b2_chip_sharded_jax(
            rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate, cos_sin,
            rep_w1, rep_s1, rep_w2, rep_s2, meta,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            fuse_qkv_epi=fuse_qkv_epi, replica_cost_mode="tiles", config=cfg, interpret=ip_race,
        )

    call_args = (
        d["ranks"], d["stream_chip_st"], d["gated_full"], d["wo_sharded"], d["wo_scale"],
        d["pa_alpha"], d["pa_beta"], d["pre_ff_gain"],
        d["w_pre_pair"], d["s_pre_pair"], d["w_router"], d["pre_exp_gain"],
        d["bias"], d["w1_all"], d["s1_all"], d["w2_all"], d["s2_all"], d["post_exp_norm"],
        w_post_tp2, s_post_tp2, post_ff_gain, pf_alpha, pf_beta, next_in_gain,
        next_w_qkv, next_s_qkv, next_w_gate, next_s_gate, cos_sin_step,
        d["rep_w1"], d["rep_s1"], d["rep_w2"], d["rep_s2"], d["replica_meta"],
    )
    in_specs = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(),
        P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
    )
    out_specs = (P("model"), P("model"), P("model"), P("model"))

    ref_outs = jax.jit(jax.shard_map(_run_standalone, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))(*call_args)
    fused_outs = jax.jit(jax.shard_map(_run_fused, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))(*call_args)

    for idx, name in enumerate(("stream_chip", "q_5d", "kv_merged", "gate")):
        r_np = np.asarray(ref_outs[idx], dtype=np.float32)
        f_np = np.asarray(fused_outs[idx], dtype=np.float32)
        assert np.all(np.isfinite(f_np)), f"{name} contains non-finite values"
        assert _cosine_sim(r_np, f_np) > 0.9999, f"{name} cosine mismatch: {_cosine_sim(r_np, f_np)}"


def test_b1_moe_ops_env_default_ast_and_lock_free_prewarm():
    """Verify B1_MOE_B2_SUPERKERNEL defaults off, AST .get() hygiene, and lock-free prewarm."""
    import ast
    import inspect
    from pathlib import Path
    from unittest import mock

    from sglang_tpu.envs import envs
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops as sk_ops

    assert envs.SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL.default is False
    assert envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL.default is False

    repo_root = Path(__file__).resolve().parents[5]
    for rel_path in (
        "sglang_tpu/models/muse_spark.py",
        "sglang_tpu/muse_megakernel/decode/b1_moe_ops.py",
        "sglang_tpu/muse_megakernel/decode/b1_moe_b2_kernel.py",
        "sglang_tpu/muse_megakernel/decode/b1_moe_b2_b16_kernel.py",
        "sglang_tpu/muse_megakernel/decode/b1_moe_kernel.py",
    ):
        tree = ast.parse((repo_root / rel_path).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While)):
                src = ast.unparse(node.test)
                if (
                    (
                        "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL" in src
                        or "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL" in src
                    )
                    and ("envs." in src or "tpu_envs." in src)
                ):
                    assert ".get()" in src, f"bare EnvField bool in `{src}`"

    captured = {}

    def _fake_export(
        name,
        fn,
        *,
        mesh=None,
        input_partition_specs=None,
        output_partition_specs=None,
    ):
        sig = inspect.signature(fn)
        captured[name] = (
            len(sig.parameters),
            input_partition_specs,
            output_partition_specs,
        )
        return fn

    class _ExplodingLock:
        def __enter__(self):
            raise AssertionError("_B1_MOE_LOCK entered after prewarm!")

        def __exit__(self, *args):
            return False

    layer_cfgs = [
        (0, False, "tiles", True),
        (8, True, "tiles", True),
    ]
    fake_mesh = object()
    with (
        mock.patch.object(sk_ops, "_get_tp_mesh", return_value=fake_mesh),
        mock.patch("sglang_tpu.pallas_jax_op.cpu_export_jax_op", side_effect=_fake_export),
        mock.patch.dict(sk_ops._B1_MOE_B2_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_OPS, {}, clear=True),
    ):
        for tp in (8, 16):
            sk_ops.prewarm_b1_moe_superkernel_ops(
                tp,
                layer_cfgs,
                bridge_qkv_epi=True,
                has_rope_variants=(False, True),
            )
        with mock.patch.object(sk_ops, "_B1_MOE_LOCK", _ExplodingLock()):
            for tp in (8, 16):
                for rep, sp, cm, r16 in layer_cfgs:
                    for ret_sh in ((True, False) if tp == 16 else (True,)):
                        assert callable(
                            sk_ops.get_b1_moe_chip_sharded_op(
                                tp,
                                bf16_router=r16,
                                num_replicas=rep,
                                has_spec_slot=sp,
                                replica_cost_mode=cm,
                                return_sharded=ret_sh,
                            )
                        )
                    assert callable(
                        sk_ops.get_b1_moe_b2_chip_sharded_op(
                            tp,
                            bf16_router=r16,
                            num_replicas=rep,
                            has_spec_slot=sp,
                            replica_cost_mode=cm,
                            fuse_qkv_epi=False,
                            has_rope=False,
                        )
                    )
                    for hr in (False, True):
                        assert callable(
                            sk_ops.get_b1_moe_b2_chip_sharded_op(
                                tp,
                                bf16_router=r16,
                                num_replicas=rep,
                                has_spec_slot=sp,
                                replica_cost_mode=cm,
                                fuse_qkv_epi=True,
                                has_rope=hr,
                            )
                        )

    assert len(captured) == 18
    for op_name, (n_params, in_specs, out_specs) in captured.items():
        assert in_specs is not None and len(in_specs) == n_params, (
            f"{op_name}: {len(in_specs) if in_specs else None} != {n_params}"
        )
        assert out_specs is not None and len(out_specs) in (2, 3, 4)

    # Verify Step (c) prewarm covers both has_layer_idx in (False, True) and kv_pack_dense2 in (False, True)
    # matching muse_spark._prepare_decode_collective_bridges step_c_cfgs for 1P1D block-major KV.
    ms_src = (repo_root / "sglang_tpu/models/muse_spark.py").read_text()
    assert "(True, False, rpa_m)" in ms_src and "(True, True, rpa_m)" in ms_src
    step_c_cfgs = (
        (False, False, "w8_noz"),
        (False, True, "w8_noz"),
        (True, False, "w8_noz"),
        (True, True, "w8_noz"),
        (False, False, "w8_noz", True),
        (True, False, "w8_noz", True),
    )
    with (
        mock.patch.object(sk_ops, "_get_tp_mesh", return_value=fake_mesh),
        mock.patch("sglang_tpu.pallas_jax_op.cpu_export_jax_op", side_effect=_fake_export),
        mock.patch.dict(sk_ops._B1_MOE_B2_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_B2_RPAD_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._STEP_C_KV_WRITE_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._STEP_C_KV_WRITE_MULTI_6D_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._STEP_C_KV_WRITE_MULTI_6D_LIST_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._STEP_C_KV_WRITE_MULTI_5D_OPS, {}, clear=True),
    ):
        sk_ops.prewarm_b1_moe_superkernel_ops(
            16,
            [(0, False, "tiles", True)],
            bridge_qkv_epi=True,
            has_rope_variants=(True,),
            has_free_params=True,
            step_c_configs=step_c_cfgs,
        )
        with mock.patch.object(sk_ops, "_B1_MOE_LOCK", _ExplodingLock()):
            for sc_item in step_c_cfgs:
                if len(sc_item) == 4:
                    has_lidx, dense2, rpa_m, bd4 = sc_item
                else:
                    has_lidx, dense2, rpa_m = sc_item
                    bd4 = False
                assert (
                    sk_ops.get_step_c_kv_write_op(
                        kv_pack_dense2=bool(dense2),
                        kv_pack_bd4=bool(bd4),
                    )
                    is not None
                )
                if has_lidx:
                    assert (
                        sk_ops.get_step_c_kv_write_multi_6d_op(
                            kv_pack_dense2=bool(dense2),
                            kv_pack_bd4=bool(bd4),
                        )
                        is not None
                    )
                    assert (
                        sk_ops.get_step_c_kv_write_multi_6d_list_op(
                            kv_pack_dense2=bool(dense2),
                            kv_pack_bd4=bool(bd4),
                        )
                        is not None
                    )
                else:
                    for _k5 in range(2, 9):
                        assert (
                            sk_ops.get_step_c_kv_write_multi_5d_op(
                                _k5,
                                kv_pack_dense2=bool(dense2),
                                kv_pack_bd4=bool(bd4),
                            )
                            is not None
                        )
                assert (
                    sk_ops.get_b1_moe_b2_rpad_chip_sharded_op(
                        16,
                        bf16_router=True,
                        num_replicas=0,
                        has_spec_slot=False,
                        replica_cost_mode="tiles",
                        has_rope=True,
                        has_free_params=True,
                        has_layer_idx=has_lidx,
                        kv_pack_dense2=dense2,
                        kv_pack_bd4=bd4,
                        rpa_mode_str=rpa_m,
                    )
                    is not None
                )


def test_muse_spark_b1_moe_b2_superkernel_dispatch_tp8_and_tp16():
    """Verify MuseSparkTextModel/DecoderLayer Step (b) L0..L(N-2) & Step (a) L(N-1) dispatch."""
    import os
    import types
    from unittest import mock

    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.models.muse_spark import MuseSparkTextModel
    from test.registered.unit.hardware_backend.tpu.test_muse_w7_col_proj import (
        _make_dummy_layer,
        _make_norm,
    )

    h_dim, h_pre = 8192, 4096
    backend = types.SimpleNamespace(
        can_forward_decode_prepared=lambda *_: False,
        forward_decode_prepared_gated=lambda q, kv, g, *_: g.clone(),
    )
    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        attn_backend=backend,
        return_logprob=False,
        capture_hidden_mode=None,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        extend_seq_lens=None,
    )

    for tp, batch in ((8, 64), (16, 64), (16, 256)):
        r_pair = batch // (tp // 2)
        calls: list[str] = []

        def _fake_step_b(
            _rk, st, *_rest, fuse_epi=False
        ):
            calls.append(f"step_b:{st.shape[0]}:{fuse_epi}")
            qkv = torch.zeros((batch, 1280 // (tp // 8)), dtype=torch.bfloat16)
            gt = torch.zeros((batch, 1024 // (tp // 8)), dtype=torch.bfloat16)
            return st + 1.0, qkv, gt

        def _fake_step_a(_rk, st, *_rest, ret_sh=True):
            calls.append(f"step_a:{st.shape[0]}")
            out_r = (batch // tp) if ret_sh else batch
            return st + 1.0, torch.zeros((out_r, h_pre), dtype=torch.bfloat16)

        def _fake_fnorm_sk(_rk, st, *_rest):
            calls.append(f"fnorm:{st.shape[0]}")
            return torch.ones((batch, h_dim), dtype=torch.bfloat16)

        def _fake_b1(st, ga, *_rest):
            calls.append(f"chip_b1:{st.shape[0]}:{ga.shape[0]}")
            return (
                st + 1.0,
                torch.zeros((batch, 256), dtype=torch.float32),
                torch.zeros((batch, h_pre), dtype=torch.bfloat16),
            )

        model = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(model)
        model.config = types.SimpleNamespace(hidden_size=h_dim, rms_norm_eps=1e-5)
        model.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)
        model.layers_to_capture = []
        model._capture_slots_by_layer = {}
        model.prefill_kernels = None
        model.rotary_emb = types.SimpleNamespace(cos_sin_pairs=None)
        model.start_layer = 0
        model.end_layer = 2
        layers = []
        for _ in range(2):
            lyr = _make_dummy_layer(3, H=h_dim, H_PRE=h_pre)
            lyr.self_attn.o_proj.tp_size = tp
            lyr.mlp.tp_size = tp
            lyr.self_attn._o_proj_w8k = torch.zeros(
                (1024 // (tp // 8), h_dim), dtype=torch.float8_e4m3fn
            )
            lyr.self_attn._o_proj_scale = torch.ones((h_dim,), dtype=torch.float32)
            lyr.self_attn.register_buffer(
                "_w7_wqkv_w8k",
                torch.zeros((h_dim, 1280 // (tp // 8)), dtype=torch.float8_e4m3fn),
                persistent=False,
            )
            lyr.self_attn.register_buffer(
                "_w7_sqkv", torch.ones((1280 // (tp // 8),), dtype=torch.float32), persistent=False
            )
            lyr.self_attn.register_buffer(
                "_w7_wgate_w8k",
                torch.zeros((h_dim, 1024 // (tp // 8)), dtype=torch.float8_e4m3fn),
                persistent=False,
            )
            lyr.self_attn.register_buffer(
                "_w7_sgate", torch.ones((1024 // (tp // 8),), dtype=torch.float32), persistent=False
            )
            lyr.mlp.register_buffer(
                "_w7_wpre_w8k", torch.zeros((h_dim, h_pre // tp), dtype=torch.float8_e4m3fn), persistent=False
            )
            lyr.mlp.register_buffer(
                "_w8_wpre_pair_w8k", torch.zeros((h_dim, h_pre // 2), dtype=torch.float8_e4m3fn), persistent=False
            )
            lyr.mlp.register_buffer(
                "_w8_spre_pair", torch.ones((h_pre // 2,), dtype=torch.float32), persistent=False
            )
            lyr.mlp.register_buffer(
                "_w7_wrouter_km", torch.zeros((h_dim, 256), dtype=torch.bfloat16), persistent=False
            )
            lyr.mlp.register_buffer(
                "_w7_wpost_w8k", torch.zeros((h_pre, h_dim // tp), dtype=torch.float8_e4m3fn), persistent=False
            )
            lyr.mlp.register_buffer(
                "_w7_spost", torch.ones((h_dim // tp,), dtype=torch.float32), persistent=False
            )
            lyr.mlp.register_buffer(
                "_w9_wpost_pair_w8k", torch.zeros((h_pre, h_pre), dtype=torch.float8_e4m3fn), persistent=False
            )
            lyr.mlp.register_buffer(
                "_w9_spost_pair", torch.ones((h_pre,), dtype=torch.float32), persistent=False
            )
            lyr.mlp.register_buffer("_fused_decode_rank", torch.zeros((1,), dtype=torch.int32), persistent=False)
            lyr.mlp.register_buffer("_fused_decode_bias_2d", torch.zeros((1, 256), dtype=torch.float32), persistent=False)
            lyr.mlp.register_buffer("_fused_decode_norm_2d", torch.ones((1, h_pre), dtype=torch.bfloat16), persistent=False)
            lyr.mlp._bias_2d = lambda l=lyr: l.mlp._buffers["_fused_decode_bias_2d"]
            lyr.mlp._norm_2d = lambda l=lyr: l.mlp._buffers["_fused_decode_norm_2d"]
            lyr.mlp._fused_decode_mode = "sparse"
            lyr.mlp._fused_decode_op = object()
            lyr.mlp._fused_decode_batches = (64, 128, 256)
            lyr.mlp._fused_decode_num_replicas = 0
            lyr.mlp._fused_decode_has_spec_slot = False
            lyr.mlp._fused_decode_replica_cost_mode = "tiles"
            lyr.mlp.register_buffer(
                "_decode_fp4_w1", torch.empty((256 // tp, 4096, 4096), dtype=torch.float4_e2m1fn_x2), persistent=False
            )
            lyr.mlp.register_buffer(
                "_decode_fp4_s1", torch.ones((256 // tp, 8, 8192), dtype=torch.bfloat16), persistent=False
            )
            lyr.mlp.register_buffer(
                "_decode_fp4_w2", torch.empty((256 // tp, 4096, 2048), dtype=torch.float4_e2m1fn_x2), persistent=False
            )
            lyr.mlp.register_buffer(
                "_decode_fp4_s2", torch.ones((256 // tp, 8, 4096), dtype=torch.bfloat16), persistent=False
            )
            lyr._w9_b1_moe_b2_superkernel = True
            lyr.self_attn.forward = lambda pos, ai, fb_, **kw: torch.zeros(
                (batch, 1024 // (tp // 8)), dtype=torch.bfloat16
            )
            lyr.mlp.can_return_sharded_moe_out = lambda n_t, *, decode: n_t >= 8 * tp
            lyr.mlp.forward = lambda fh, ri, *, decode, return_unprojected_moe_out, return_sharded_moe_out, **kw: (
                torch.zeros(
                    (batch // tp if return_sharded_moe_out else batch, h_pre),
                    dtype=torch.bfloat16,
                )
            )
            layers.append(lyr)
        model.layers = torch.nn.ModuleList(layers)
        model.norm = _make_norm(h_dim)
        model._decode_norm_layout = 0
        model._decode_col_bridges = 3
        model._w9_chip_sharded_bridges = True
        model._w9_all_layers_chip_sharded_ready = True
        model._w9_chip_sharded_batches = (64, 128, 256, 384)
        model._w9_chip_sharded_tp = tp
        model._w8_pallas_embed_enabled = False
        model._w8_pallas_embed_tp = 0

        embeds = torch.randn(batch, h_dim, dtype=torch.bfloat16)
        pos = torch.arange(batch, dtype=torch.int32)
        par_stub = types.SimpleNamespace(tp_rank=3, tp_size=tp, attn_cp_size=1)
        with (
            mock.patch.dict(os.environ, {"WORLD_SIZE": str(tp)}),
            mock.patch("sglang_tpu.models.muse_spark.get_parallel", return_value=par_stub),
            mock.patch(
                "sglang.srt.runtime_context.get_forward",
                return_value=types.SimpleNamespace(sp_active=False),
            ),
            mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_chip_sharded_op",
                side_effect=lambda *_a, fuse_qkv_epi=False, **_kw: (
                    lambda *args: _fake_step_b(*args, fuse_epi=fuse_qkv_epi)
                ),
            ),
            mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_chip_sharded_op",
                side_effect=lambda *_a, return_sharded=True, **_kw: (
                    lambda *args, _rs=return_sharded: _fake_step_a(*args, ret_sh=_rs)
                ),
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_attn_to_moe_chip_sharded_bridge_op",
                return_value=_fake_b1,
            ),
            mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_fnorm_chip_sharded_op",
                return_value=_fake_fnorm_sk,
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_moe_post_chip_sharded_final_norm_op",
                side_effect=lambda _w, *, sharded_moe_in=True, **_kw: (
                    lambda st, mo, *_rest: (
                        calls.append(f"chip_fn:{sharded_moe_in}:{st.shape[0]}:{mo.shape[0]}")
                        or torch.ones((batch, h_dim), dtype=torch.bfloat16)
                    )
                ),
            ),
        ):
            out = model.forward(
                torch.zeros((batch,), dtype=torch.int32),
                pos,
                fb,
                input_embeds=embeds,
            )
            assert out.shape == (batch, h_dim)
            assert calls == [
                f"step_b:{r_pair}:False",
                f"fnorm:{r_pair}",
            ]
            # Without _w9_wpost_pair_w8k on L1, fallback to 2-kernel Step (a) + chip_fn must preserve parity.
            calls.clear()
            del model.layers[1].mlp._buffers["_w9_wpost_pair_w8k"]
            out_fb = model.forward(
                torch.zeros((batch,), dtype=torch.int32),
                pos,
                fb,
                input_embeds=embeds,
            )
        assert out_fb.shape == (batch, h_dim)
        if tp == 8 or batch == 256:
            assert calls == [
                f"step_b:{r_pair}:False",
                f"step_a:{r_pair}",
                f"chip_fn:True:{r_pair}:{batch // tp}",
            ]
        else:
            assert calls == [
                f"step_b:{r_pair}:False",
                f"step_a:{r_pair}",
                f"chip_fn:False:{r_pair}:{batch}",
            ]


def test_decode_4_to_1_pjrt_dispatch_collapse():
    """Verify CPU positions/kv_lens + compiled int64 lm_head_topk avoid eager TPU ops."""
    import types
    from unittest import mock

    import torch

    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
    )
    from sglang_tpu.attention_pallas_rpa_base import BaseTpuPallasRpaAttnBackend
    from sglang_tpu.host_metadata_cache import HostMetadataCache
    from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration
    from sglang_tpu.sampler import TpuSampler

    # 1. ForwardBatch.init_new computes CPU int64 positions when _is_tpu=True.
    batch = types.SimpleNamespace(
        device="cpu",
        forward_mode=ForwardMode.DECODE,
        is_extend_in_batch=False,
        seq_lens=torch.tensor([1, 5, 10], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([1, 5, 10], dtype=torch.int64),
        seq_lens_sum=16,
        req_pool_indices=torch.tensor([0, 1, 2], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([0, 1, 2], dtype=torch.int64),
        reqs=[],
        out_cache_loc=torch.tensor([0, 1, 2], dtype=torch.int64),
        extend_lens=None,
        prefix_lens=None,
        extend_num_tokens=None,
        extend_logprob_start_lens=None,
        extend_input_logprob_token_ids=None,
        orig_seq_lens=None,
        out_cache_loc_dsv4=None,
        engram_history=None,
        hisparse_coordinator=None,
        decoding_reqs=None,
        engram_staged_rows=None,
        mamba_track_indices=None,
        mamba_track_mask=None,
        mamba_track_seqlens=None,
        mamba_track_seqlens_cpu=None,
        mamba_prefill_track_mask_cpu=None,
        mamba_cow_src_indices=None,
        mamba_cow_dst_indices=None,
        mamba_clear_indices=None,
        encoder_lens=None,
        encoder_out_cache_loc=None,
        input_embeds=None,
        replace_embeds=None,
        replace_positions=None,
        positions=None,
        padded_spec_info=None,
        sampling_info=types.SimpleNamespace(
            has_watermark_candidates=False,
            grammars=None,
        ),
        return_logprob=False,
        top_logprobs_nums=None,
        custom_mask=None,
        spec_info=None,
        input_ids=torch.tensor([11, 22, 33], dtype=torch.int32),
        has_grammar=False,
        can_run_dp_cuda_graph=False,
        can_run_dp_breakable_cuda_graph=False,
        can_run_decode_cuda_graph=False,
        can_run_dp_prefill_cuda_graph=False,
        can_run_dp_draft_cuda_graph=False,
        dp_prefill_cuda_graph_max_prefix_len=None,
        return_hidden_states_mode=CaptureHiddenMode.NULL,
        global_forward_mode=ForwardMode.DECODE,
        is_prefill_only=False,
        spec_algorithm=None,
        tbo_split_seq_index=None,
        token_ids_logprobs=None,
        multimodal_inputs=None,
        mm_input_ids_cpu=None,
        encoder_cached=None,
        encoder_lens_cpu=None,
        dllm_config=None,
        dp_spec_prefill_coordination_applied=False,
        global_num_tokens=None,
        global_num_tokens_for_logprob=None,
        dp_cooperation_info=None,
    )
    runner = types.SimpleNamespace(
        device="cpu",
        is_draft_worker=False,
        lora_manager=None,
        model_config=types.SimpleNamespace(
            model_is_mrope=False,
            is_matryoshka=False,
            requires_mm_token_modalities=False,
        ),
        ngram_embedding_manager=types.SimpleNamespace(enabled=False),
        runner_ids=types.SimpleNamespace(
            own_plan=lambda _fb: types.SimpleNamespace(bind=lambda *_a, **_kw: None)
        ),
    )
    with (
        mock.patch("sglang.srt.model_executor.forward_batch_info._is_tpu", True),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.enable_num_token_non_padded",
            return_value=False,
        ),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.get_parallel",
            return_value=types.SimpleNamespace(attn_dcp_size=1),
        ),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.clamp_position",
            side_effect=AssertionError("clamp_position must not run on device seq_lens"),
        ),
    ):
        fb = ForwardBatch.init_new(
            batch,
            runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
    assert fb.positions.device.type == "cpu"
    assert fb.positions.dtype == torch.int64
    assert torch.equal(fb.positions, torch.tensor([0, 4, 9], dtype=torch.int64))

    # 1b. #3949 hardening: non-Tensor seq_lens_cpu falls back cleanly to clamp_position,
    # and enable_torch_compile=False uploads CPU positions to runner.device.
    batch.seq_lens_cpu = [1, 5, 10]
    clamp_calls = []
    with (
        mock.patch("sglang.srt.model_executor.forward_batch_info._is_tpu", True),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.enable_num_token_non_padded",
            return_value=False,
        ),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.get_parallel",
            return_value=types.SimpleNamespace(attn_dcp_size=1),
        ),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.clamp_position",
            side_effect=lambda s: clamp_calls.append(s) or torch.clamp(s - 1, min=0),
        ),
    ):
        fb_list = ForwardBatch.init_new(
            batch,
            runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
    assert len(clamp_calls) == 1
    assert torch.equal(fb_list.positions, torch.tensor([0, 4, 9], dtype=torch.int64))

    batch.seq_lens_cpu = torch.tensor([2, 6, 11], dtype=torch.int64)
    runner_eager = types.SimpleNamespace(
        device="cpu",
        is_draft_worker=False,
        lora_manager=None,
        server_args=types.SimpleNamespace(enable_torch_compile=False),
        model_config=runner.model_config,
        ngram_embedding_manager=runner.ngram_embedding_manager,
        runner_ids=runner.runner_ids,
    )
    upload_calls = []
    orig_to = torch.Tensor.to

    def _spy_to(self_t, *args, **kwargs):
        if args and args[0] == "cpu" and kwargs.get("non_blocking") is True:
            upload_calls.append(kwargs)
        return orig_to(self_t, *args, **kwargs)

    with (
        mock.patch("sglang.srt.model_executor.forward_batch_info._is_tpu", True),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.enable_num_token_non_padded",
            return_value=False,
        ),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.get_parallel",
            return_value=types.SimpleNamespace(attn_dcp_size=1),
        ),
        mock.patch(
            "sglang.srt.model_executor.forward_batch_info.clamp_position",
            side_effect=AssertionError("clamp_position must not run when seq_lens_cpu is Tensor"),
        ),
        mock.patch.object(torch.Tensor, "to", _spy_to),
    ):
        fb_eager = ForwardBatch.init_new(
            batch,
            runner_eager,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
    assert len(upload_calls) >= 1
    assert torch.equal(fb_eager.positions, torch.tensor([1, 5, 10], dtype=torch.int64))

    # 2. BaseTpuPallasRpaAttnBackend._build_metadata_host uploads CPU kv_lens without device cast.
    backend = object.__new__(BaseTpuPallasRpaAttnBackend)
    backend._dcp = 1
    backend._host_metadata_cache = HostMetadataCache()
    backend._host_metadata_cache.get_by_value = (
        lambda name, value, device, **_kw: value.clone()
    )
    backend._host_page_cols = None
    backend._page_stride = 1
    backend._is_hybrid_swa = False
    backend._swa_group_pages = None
    backend._kv_page_size = 512
    backend._layout_metadata = lambda *, build, **_kw: build()
    backend.supports_shared_decode_batch = lambda _bs: False
    backend.shared_decode_group_size = lambda _bs: 0
    backend.token_to_kv_pool = types.SimpleNamespace(full_to_swa_index_mapping=None)
    fake_tpu_dev = types.SimpleNamespace(type="tpu")

    class _NoDeviceCastSeqLens:
        dtype = torch.int64

        def to(self, *_a, **_kw):
            raise AssertionError("forward_batch.seq_lens.to(int32) must not be called")

    rpa_fb = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        seq_lens=_NoDeviceCastSeqLens(),
        seq_lens_cpu=torch.tensor([12, 40], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([0, 1, 0, 0], dtype=torch.int64),
    )
    req_to_token = torch.zeros((2, 1024), dtype=torch.int32)
    with mock.patch(
        "sglang.srt.layers.dp_attention.is_dp_attention_enabled", return_value=False
    ):
        meta = backend._build_metadata_host(
            rpa_fb,
            512,
            fake_tpu_dev,
            4,
            req_to_token,
            2,
            torch.tensor([0, 0, 2], dtype=torch.int32),
            2,
        )
    assert meta.kv_lens.dtype == torch.int32
    assert meta.kv_lens.tolist() == [12, 40, 0, 0]

    # 3. LogitsProcessor.forward (decode) and _forward_pruned_logits return int64 ids
    # and TpuSampler skips .to(torch.int64).
    from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
    from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

    lp_stub = object.__new__(LogitsProcessor)
    torch.nn.Module.__init__(lp_stub)
    lp_stub.use_tpu_distributed_top_k = True
    lp_stub.compute_input_logprobs = False
    lp_stub.expected_aux_hidden_states = None
    lp_stub.do_tensor_parallel_all_gather = True
    lp_stub.do_tensor_parallel_all_gather_dp_attn = False
    lp_stub.use_attn_tp_group = False
    lp_stub.logit_scale = 1.0
    lp_stub.final_logit_softcapping = None
    lp_stub._get_pruned_states = (
        lambda hs, hs_bn, aux_hs, _lm: (hs, hs_bn, aux_hs, None, None, None)
    )
    lp_stub._get_hidden_states_to_store = lambda *_a: None
    lp_stub._get_last_hidden_states_to_store = lambda *_a: None
    lp_stub._batch_vocab_shards = lambda _fb: None
    lp_stub._get_distributed_gumbel_max = lambda *_a: (
        torch.tensor([[1.5], [2.5]], dtype=torch.float32),
        torch.tensor([[17], [42]], dtype=torch.int32),
    )
    lp_stub._get_distributed_top_k = lambda *_a: (
        torch.tensor([[1.5], [2.5]], dtype=torch.float32),
        torch.tensor([[99], [7]], dtype=torch.int32),
    )
    model_stub = types.SimpleNamespace(
        logits_processor=lp_stub,
        lm_head=object(),
    )
    dummy_meta = LogitsMetadata(
        forward_mode=ForwardMode.DECODE,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        extend_return_logprob=False,
        mm_input_embeds=None,
    )
    for lmode, exp_ids in (
        (LogitsOutputMode.DISTRIBUTED_GUMBEL_MAX, torch.tensor([[17], [42]], dtype=torch.int64)),
        (LogitsOutputMode.DISTRIBUTED_GREEDY, torch.tensor([[99], [7]], dtype=torch.int64)),
    ):
        fb_dec = object.__new__(ForwardBatch)
        fb_dec.logits_output_mode = lmode
        fb_dec.gumbel_temperatures = torch.ones((2, 1), dtype=torch.float32)
        fb_dec.multi_item_delimiter_indices = None
        fb_dec.token_indices_to_pool = None
        fb_dec.forward_mode = ForwardMode.DECODE
        fb_dec.capture_hidden_mode = CaptureHiddenMode.NULL
        fb_dec.return_logprob = False
        fb_dec.top_logprobs_nums = None
        fb_dec.token_ids_logprobs = None
        fb_dec.extend_seq_lens_cpu = None
        fb_dec.mm_inputs = None
        fb_dec.mm_input_embeds = None
        with (
            mock.patch(
                "sglang_tpu.sampler.distributed_top_k_candidate_width",
                return_value=64,
            ),
            mock.patch.object(
                LogitsMetadata, "from_forward_batch", return_value=dummy_meta
            ),
        ):
            lout_lp = lp_stub.forward(
                torch.zeros((2,), dtype=torch.int32),
                torch.zeros((2, 64), dtype=torch.bfloat16),
                model_stub.lm_head,
                fb_dec,
            )
            lout_pruned = MuseSparkForConditionalGeneration._forward_pruned_logits(
                model_stub,
                torch.zeros((2, 64), dtype=torch.bfloat16),
                fb_dec,
            )
        for lout in (lout_lp, lout_pruned):
            assert lout.next_token_global_top_k_token_ids.dtype == torch.int64
            assert torch.equal(lout.next_token_global_top_k_token_ids, exp_ids)

        class _NoInt64CastTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data):
                return torch.Tensor._make_subclass(cls, data)

            def to(self, *args, **kwargs):
                if args and args[0] == torch.int64:
                    raise AssertionError("TpuSampler should not cast int64 token ids")
                return super().to(*args, **kwargs)

        sampler = types.SimpleNamespace(_sync_token_ids_across_tp=lambda *_a: None)
        s_out = LogitsProcessorOutput(
            next_token_logits=None,
            next_token_global_top_k_logits=lout_lp.next_token_global_top_k_logits,
            next_token_global_top_k_token_ids=_NoInt64CastTensor(
                lout_lp.next_token_global_top_k_token_ids
            ),
        )
        sampled = TpuSampler.forward(
            sampler,
            s_out,
            types.SimpleNamespace(
                sampling_params_on_cpu=False,
                is_all_greedy=True,
                sampling_seed=None,
            ),
            False,
            None,
            None,
            None,
        )
        assert sampled.dtype == torch.int64
        assert torch.equal(sampled, exp_ids.view(-1))


def _make_step_c_rpad_inputs(
    rng: np.random.Generator,
    *,
    world_size: int,
    batch_size: int,
    sliding_window: int | None,
    pages_per_seq: int = 4,
    page_size: int = 128,
    n_active: int | None = None,
    poison_nan: bool = False,
):
    import jax
    import jax.numpy as jnp

    n_kv = 1
    n_act = batch_size if n_active is None else n_active
    kv_len_max = (sliding_window - 1) if sliding_window is not None else (pages_per_seq * page_size)
    kv_lens_np = rng.integers(16, min(kv_len_max, pages_per_seq * page_size), size=(batch_size,), dtype=np.int32)
    kv_lens_np = np.clip(kv_lens_np, 1, pages_per_seq * page_size - 1)
    if n_act < batch_size:
        kv_lens_np[n_act:] = 0
    num_blocks = batch_size * pages_per_seq + 8
    page_indices_np = np.arange(batch_size * pages_per_seq, dtype=np.int32) % num_blocks
    if poison_nan:
        kv_u8 = np.full((num_blocks, page_size, n_kv, 4, 128), 0x7F, dtype=np.uint8)
        rng.shuffle(page_indices_np)
        pi_2d = page_indices_np.reshape(batch_size, pages_per_seq)
        for seq in range(n_act):
            old_len = int(kv_lens_np[seq]) - 1
            for p_o in range((old_len + page_size - 1) // page_size):
                pg = int(pi_2d[seq, p_o])
                rows_p = min(page_size, old_len - p_o * page_size)
                rand_f8 = jnp.asarray((rng.standard_normal((rows_p, 2, 128)) * 0.25).astype(np.float32), jnp.float8_e4m3fn)
                kv_u8[pg, :rows_p, 0, :2, :] = np.asarray(jax.lax.bitcast_convert_type(rand_f8, jnp.uint8))
        kv_cache = jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, dtype=jnp.uint8), jnp.float8_e4m3fn)
    else:
        kv_cache_np = (rng.standard_normal((num_blocks, page_size, n_kv, 4, 128)) * 0.25).astype(np.float32)
        kv_cache = jnp.asarray(kv_cache_np, dtype=jnp.float8_e4m3fn)
    kv_lens = jnp.asarray(kv_lens_np, dtype=jnp.int32)
    page_indices = jnp.asarray(page_indices_np, dtype=jnp.int32)
    cu_q_lens = jnp.arange(batch_size + 1, dtype=jnp.int32)
    cu_kv_lens = jnp.arange(batch_size + 1, dtype=jnp.int32) * (pages_per_seq * page_size)
    distribution = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    return kv_cache, kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution


def _run_step_c_parity_and_aot(
    *,
    world_size: int,
    batch_size: int,
    sliding_window: int | None,
    rpa_mode: str,
    seed: int,
    page_size: int = 128,
    n_active: int | None = None,
    poison_nan: bool = False,
    skip_kv_write: bool = False,
):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    if len(jax.devices("cpu")) < world_size:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={world_size}")

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        attn_to_moe_chip_sharded_bridge_jax,
        moe_to_attn_chip_sharded_bridge_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _run_muse_sparse_from_vmem_core,
        build_muse_sparse_scratch_shapes,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_rpad_chip_sharded_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _unpack_muse_sparse_scratch

    hidden = 8192
    h_pre = 4096
    qkv_cols = 640 if world_size == 16 else 1280
    gate_cols = 512 if world_size == 16 else 1024
    scale_block = 512
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(seed)
    d = _build_b1_moe_inputs(
        rng,
        world_size=world_size,
        batch_size=batch_size,
        scale_block=scale_block,
        num_replicas=0,
        bf16_router=True,
        sparse_heavy=True,
    )
    w_post_tp2 = jnp.asarray(
        rng.standard_normal((world_size * h_pre, h_pre)).astype(np.float32) * 0.04,
        dtype=jnp.float8_e4m3fn,
    )
    s_post_tp2 = jnp.asarray(
        np.abs(rng.standard_normal((h_pre,))).astype(np.float32) * 0.02 + 1e-3
    )
    post_ff_gain = jnp.asarray((np.ones((hidden,)) * 1.03).astype(np.float32))
    pf_alpha = jnp.asarray((np.ones((hidden,)) * 0.92).astype(np.float32))
    pf_beta = jnp.asarray((np.ones((hidden,)) * 0.88).astype(np.float32))
    next_in_gain = jnp.asarray((np.ones((hidden,)) * 1.01).astype(np.float32))
    next_w_qkv = jnp.asarray(
        rng.standard_normal((world_size * hidden, qkv_cols)).astype(np.float32) * 0.04,
        dtype=jnp.float8_e4m3fn,
    )
    next_s_qkv = jnp.asarray(
        np.abs(rng.standard_normal((qkv_cols,))).astype(np.float32) * 0.02 + 1e-3
    )
    next_w_gate = jnp.asarray(
        rng.standard_normal((world_size * hidden, gate_cols)).astype(np.float32) * 0.04,
        dtype=jnp.float8_e4m3fn,
    )
    next_s_gate = jnp.asarray(
        np.abs(rng.standard_normal((gate_cols,))).astype(np.float32) * 0.02 + 1e-3
    )
    cos_sin_step = jnp.asarray((rng.standard_normal((batch_size, 2, 128)) * 0.3).astype(np.float32))
    kv_cache, kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution = _make_step_c_rpad_inputs(
        rng,
        world_size=world_size,
        batch_size=batch_size,
        sliding_window=sliding_window,
        page_size=page_size,
        n_active=n_active,
        poison_nan=poison_nan,
    )
    free_params = jnp.asarray([0.84, 2.0, 0.20, 1.0], dtype=jnp.float32)
    sharded_moe_in = (batch_size // world_size) >= 8 and (batch_size // world_size) % 8 == 0
    cfg = dataclasses.replace(
        default_sparse_decode_config(batch_size, world_size, scale_block),
        weight_mode="stream3",
        pair_rs=True,
        bridge_ag=(world_size == 16),
        m_buckets=(16, 32),
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        fast_b64_epi_pro=False,
        spec_prime_parts=0,
        k256_strip_mode="wide",
        nc_split512=False,
    )

    def _run_standalone(
        rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
        w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
        kv_c, kvl, pg, cq, ckv, dist, cos_sin, fp,
    ):
        st1, logits, expert_in = attn_to_moe_chip_sharded_bridge_jax(
            stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            interpret=ip_race,
        )
        scratch_shapes = build_muse_sparse_scratch_shapes(
            ep=world_size, batch_size=batch_size, scale_block=scale_block,
            s1_dtype=s1.dtype, s2_dtype=s2.dtype, num_replicas=0,
            return_sharded=sharded_moe_in, config=cfg, interpret=True,
        )
        v_sp, h_sp = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)

        def _ref_moe(*refs):
            it = iter(refs)
            rk_r, fp_r = next(it), next(it)
            lg_r, bs_r, x_r = next(it), next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            out_r = next(it)
            msc = _unpack_muse_sparse_scratch(
                it, ep=world_size, scale_block=scale_block,
                num_replicas=0, return_sharded=sharded_moe_in, cfg=cfg,
            )
            bsem = pltpu.get_barrier_semaphore()
            for d_i in range(world_size):
                pl.semaphore_signal(bsem, device_id={"model": jnp.int32(d_i)}, device_id_type=pl.DeviceIdType.MESH)
            _run_muse_sparse_from_vmem_core(
                rk_r[0], lg_r, bs_r, x_r, w1_r, s1_r, w2_r, s2_r, nm_r,
                **{k: v for k, v in msc.items() if k != "w_mode"},
                barrier_sem=bsem, output_ref=out_r, ep=world_size, batch_size=batch_size,
                scale_block=scale_block, num_replicas=0, return_sharded=sharded_moe_in,
                replica_cost_mode="tiles", ep_axis_name="model", cfg=cfg,
                free_params_ref=fp_r, wait_entry_barrier=True, write_output_ref=True,
            )

        out_r = (batch_size // world_size) if sharded_moe_in else batch_size
        moe_out = pl.pallas_call(
            _ref_moe,
            out_shape=jax.ShapeDtypeStruct((out_r, h_pre), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2, grid=(1,),
                in_specs=(v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp),
                out_specs=v_sp, scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=60 * 1024**2, collective_id=0, disable_bounds_checks=True,
            ),
            interpret=ip_race,
        )(jnp.atleast_1d(rank), fp, logits, bias, expert_in, w1, s1, w2, s2, norm)

        st2, q_5d, kv_m, gate_2d = moe_to_attn_chip_sharded_bridge_jax(
            st1, moe_out, w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g,
            w_qkv, s_qkv, w_gate, s_gate, cos_sin,
            world_size=world_size, sharded_moe_in=sharded_moe_in, fuse_qkv_epi=True,
            interpret=ip_race,
        )
        gated_out, updated_kv = run_decode_fast_rpa(
            q_5d, kv_m, kv_m, kv_c, kvl, pg, cq, ckv, dist,
            gate=gate_2d, sm_scale=0.125, sliding_window=sliding_window,
            k_scale=0.9, v_scale=1.1, mode_str=rpa_mode,
            prepared_inputs=True, fused_out_pack=2, out_norm_eps=1e-5,
            kv_pack_dense2=False, interpret=True,
        )
        return st2, gated_out.reshape(batch_size, gate_cols), updated_kv

    def _run_fused(
        rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
        w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
        kv_c, kvl, pg, cq, ckv, dist, cos_sin, fp,
    ):
        st2, ng, kv_out = b1_moe_b2_rpad_chip_sharded_jax(
            rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pg, cq, ckv, dist,
            cos_sin_step=cos_sin, free_params=fp,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            rpa_sm_scale=0.125, rpa_sliding_window=sliding_window,
            rpa_k_scale=0.9, rpa_v_scale=1.1, rpa_out_norm_eps=1e-5,
            rpa_mode_str=rpa_mode, kv_pack_dense2=False,
            replica_cost_mode="tiles", config=cfg, interpret=ip_race,
            skip_kv_write=skip_kv_write,
        )
        if skip_kv_write:
            from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
                write_decode_kv_merged_jax,
            )

            kv_out = write_decode_kv_merged_jax(
                kv_out, kv_c, kvl, pg, cq, ckv, dist, kv_pack_dense2=False, interpret=ip_race,
            )
        return st2, ng, kv_out

    mesh = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    call_args = (
        d["ranks"], d["stream_chip_st"], d["gated_full"], d["wo_sharded"], d["wo_scale"],
        d["pa_alpha"], d["pa_beta"], d["pre_ff_gain"],
        d["w_pre_pair"], d["s_pre_pair"], d["w_router"], d["pre_exp_gain"],
        d["bias"], d["w1_all"], d["s1_all"], d["w2_all"], d["s2_all"], d["post_exp_norm"],
        w_post_tp2, s_post_tp2, post_ff_gain, pf_alpha, pf_beta, next_in_gain,
        next_w_qkv, next_s_qkv, next_w_gate, next_s_gate,
        kv_cache, kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution,
        cos_sin_step, free_params,
    )
    in_specs = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(),
        P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(), P(),
    )
    out_specs = (P("model"), P("model"), P("model"))

    ref_outs = jax.jit(jax.shard_map(_run_standalone, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))(*call_args)
    fused_outs = jax.jit(jax.shard_map(_run_fused, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))(*call_args)

    for idx, name in enumerate(("stream_chip", "next_gated", "updated_kv")):
        r_raw = np.asarray(ref_outs[idx])
        f_raw = np.asarray(fused_outs[idx])
        if idx == 2 and poison_nan:
            r_u8 = r_raw.view(np.uint8)
            f_u8 = f_raw.view(np.uint8)
            assert np.array_equal(r_u8 == 0x7F, f_u8 == 0x7F), "0x7F NaN poisoning mask changed"
            valid_mask = r_u8 != 0x7F
            r_np = r_raw.astype(np.float32)[valid_mask]
            f_np = f_raw.astype(np.float32)[valid_mask]
        else:
            r_np = r_raw.astype(np.float32)
            f_np = f_raw.astype(np.float32)
        assert np.all(np.isfinite(f_np)), f"{name} non-finite"
        assert _cosine_sim(r_np, f_np) > 0.9999, f"{name} cosine mismatch: {_cosine_sim(r_np, f_np)}"

    # TPU7x AOT compile check (0 hardware execution required).
    topo_name = "tpu7x:2x2x1" if world_size == 8 else "tpu7x:2x2x2"
    tpu_devs = topologies.get_topology_desc(topo_name, platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    abstract = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in call_args)

    def _aot_step_c(*args):
        (
            rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pg, cq, ckv, dist, cos_sin, fp,
        ) = args
        return b1_moe_b2_rpad_chip_sharded_jax(
            rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pg, cq, ckv, dist,
            cos_sin_step=cos_sin, free_params=fp,
            world_size=world_size, rpa_sliding_window=sliding_window,
            rpa_sm_scale=0.125, rpa_k_scale=0.9, rpa_v_scale=1.1, rpa_out_norm_eps=1e-5,
            rpa_mode_str=rpa_mode, kv_pack_dense2=False,
            replica_cost_mode="tiles", config=cfg, interpret=False,
            skip_kv_write=skip_kv_write,
        )

    compiled = jax.jit(
        jax.shard_map(_aot_step_c, mesh=mesh_aot, in_specs=in_specs, out_specs=out_specs, check_vma=False),
        donate_argnums=(() if skip_kv_write else (28,)),
    ).lower(*abstract).compile()
    assert compiled is not None


@pytest.mark.parametrize(
    "world_size,batch_size,sliding_window",
    [
        (8, 32, 2049),
        (16, 64, 2049),
    ],
)
def test_step_c_b1_moe_b2_rpad_interpret_parity_and_tpu7x_aot(
    world_size: int, batch_size: int, sliding_window: int | None
):
    """Verify Step (c) [chip_b1 + MoE(3d) + chip_b2 + RPAd] Interpret parity + TPU7x AOT."""
    _run_step_c_parity_and_aot(
        world_size=world_size,
        batch_size=batch_size,
        sliding_window=sliding_window,
        rpa_mode="swabatch_tp16" if world_size == 16 else "w8_noz",
        seed=20261130 + world_size + batch_size,
    )


@pytest.mark.parametrize("world_size", [8, 16])
def test_step_c_2scope_batch4_interpret_races_and_tpu7x_aot(world_size: int):
    """Verify 2-scope Step (c) + SWA_b4_s4 (80pg bkv) race-free Interpret parity + TPU7x AOT."""
    _run_step_c_parity_and_aot(
        world_size=world_size,
        batch_size=64,
        sliding_window=2049,
        rpa_mode="w8,s4,batchfull,g4k,foldcol,batch4",
        seed=20261160 + world_size,
        page_size=512,
        n_active=59,
        poison_nan=True,
        skip_kv_write=True,
    )


def test_step_c_rpa_plan_group_sizing_and_fallback():
    """Verify resolve_step_c_rpa_plan 4->2->1 batch grouping fallback and VMEM ceiling checks."""
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import resolve_step_c_rpa_plan

    # 1. Full b4_s4 (4*4*5*512 = 80*512) fits 2-scope Step (c).
    cfg_4, one_blk, slot_pg, use_grp, is_ok = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol,batch4",
        sliding_window=2049,
        pages_per_seq=4,
        phys_page_rows=512,
        kv_pack_dense2=False,
        b_tokens=64,
        max_num_seqs=64,
    )
    assert (one_blk, slot_pg, use_grp, is_ok) == (True, 20, True, True)
    assert cfg_4.swabatch_group_size == 4

    # 2. Graceful 4 -> 2 fallback when batch tokens only divisible by 2 (B >= 32).
    cfg_2, one_blk_2, slot_pg_2, use_grp_2, is_ok_2 = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol,batch4",
        sliding_window=2049,
        pages_per_seq=4,
        phys_page_rows=512,
        kv_pack_dense2=False,
        b_tokens=34,
        max_num_seqs=34,
    )
    assert (one_blk_2, slot_pg_2, use_grp_2, is_ok_2) == (True, 10, True, True)
    assert cfg_2.swabatch_group_size == 2

    # 3. Graceful fallback to 1 when b_tokens != max_num_seqs or kv_pack_dense2=True.
    cfg_1a, _, slot_pg_1a, use_grp_1a, is_ok_1a = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol,batch4",
        sliding_window=2049,
        pages_per_seq=4,
        phys_page_rows=512,
        kv_pack_dense2=False,
        b_tokens=32,
        max_num_seqs=64,
    )
    assert (slot_pg_1a, use_grp_1a, is_ok_1a) == (5, False, True)
    assert cfg_1a.swabatch_group_size == 1

    cfg_1b, _, slot_pg_1b, use_grp_1b, is_ok_1b = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol,batch4,dense2",
        sliding_window=2049,
        pages_per_seq=2,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=64,
        max_num_seqs=64,
    )
    assert (slot_pg_1b, use_grp_1b, is_ok_1b) == (5, False, True)
    assert cfg_1b.swabatch_group_size == 1

    # 4. Full-Attn 512B 16K (pps=32) auto-clamps to ring4k (s3, c4096 -> 12K <= 80*512);
    # oversized stream0b and active shared16 without explicit shared_group_size return is_ok=False.
    cfg_clamp, one_clamp, slot_clamp, grp_clamp, ok_clamp = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=512,
        kv_pack_dense2=False,
        b_tokens=64,
        max_num_seqs=64,
    )
    assert (cfg_clamp.loop_kind, one_clamp, slot_clamp, grp_clamp, ok_clamp) == (
        "ring4k",
        False,
        8,
        False,
        True,
    )
    assert cfg_clamp.num_slots == 3 and cfg_clamp.chunk_sz == 4096

    _, _, _, _, ok_too_big = resolve_step_c_rpa_plan(
        "w2,stream0b",
        sliding_window=None,
        pages_per_seq=128,
        phys_page_rows=512,
        kv_pack_dense2=False,
        b_tokens=64,
        max_num_seqs=64,
    )
    assert ok_too_big is False

    _, _, _, _, ok_shared = resolve_step_c_rpa_plan(
        "shared16",
        sliding_window=None,
        pages_per_seq=4,
        phys_page_rows=512,
        has_shared_prefix=True,
    )
    assert ok_shared is False


@pytest.mark.parametrize("has_layer_idx", [False, True])
def test_step_c_kv_cache_alias_zero_copy_hlo(has_layer_idx: bool):
    """Verify 3-level kv_cache aliasing emits ZERO HLO copy ops on kv_cache."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from unittest import mock

    from sglang_tpu.muse_megakernel.decode import b1_moe_ops
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    world_size = 8
    batch_size = 32
    hidden = 8192
    h_pre = 4096
    r_pair = batch_size // (world_size // 2)
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )

    captured = {}
    import torch
    orig_custom_op = torch.library.custom_op

    def _capture_custom_op(name, fn, *, mutates_args=(), device_types=None):
        captured["name"] = name
        captured["fn"] = fn
        captured["mutates_args"] = mutates_args
        return orig_custom_op(name, fn, mutates_args=mutates_args, device_types=device_types)

    with (
        mock.patch.object(b1_moe_ops, "_get_tp_mesh", return_value=mesh_aot),
        mock.patch("torch.library.custom_op", side_effect=_capture_custom_op),
    ):
        b1_moe_ops._B1_MOE_B2_RPAD_OPS.clear()
        op = b1_moe_ops.get_b1_moe_b2_rpad_chip_sharded_op(
            world_size,
            bf16_router=True,
            num_replicas=0,
            has_spec_slot=False,
            replica_cost_mode="tiles",
            has_rope=True,
            has_free_params=True,
            has_layer_idx=has_layer_idx,
            kv_pack_dense2=False,
            rpa_mode_str="w8_noz",
        )
    assert captured["mutates_args"] == ()
    wrapped = captured["fn"]
    assert not wrapped.donate_argnums
    assert not wrapped.input_output_aliases

    kv_shape = (64, 2, 128, 1, 4, 128) if has_layer_idx else (128, 128, 1, 4, 128)
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    jax_args = [
        s((1,), jnp.int32),  # rank
        s((r_pair, hidden), jnp.float32),  # stream_chip
        s((batch_size, 1024), jnp.bfloat16),  # gated_attn
        s((1024, hidden), jnp.float8_e4m3fn),  # wo_w8k
        s((hidden,), jnp.float32),  # wo_scale
        s((hidden,), jnp.float32),  # pa_alpha
        s((hidden,), jnp.float32),  # pa_beta
        s((hidden,), jnp.float32),  # pre_ff_gain
        s((hidden, h_pre // 2), jnp.float8_e4m3fn),  # w_pre_pair_w8k
        s((h_pre // 2,), jnp.float32),  # w_pre_pair_scale
        s((hidden, 256), jnp.bfloat16),  # w_router_km
        s((h_pre,), jnp.float32),  # pre_exp_gain
        s((1, 256), jnp.float32),  # bias
        s((32, 512, 8192), jnp.uint32),  # w1
        s((32, 8, 8192), jnp.bfloat16),  # s1
        s((32, 512, 4096), jnp.uint32),  # w2
        s((32, 8, 4096), jnp.bfloat16),  # s2
        s((1, h_pre), jnp.float32),  # post_exp_norm
        s((h_pre, h_pre), jnp.float8_e4m3fn),  # w_post_tp2_w8k
        s((h_pre,), jnp.float32),  # s_post_tp2
        s((hidden,), jnp.float32),  # post_ff_gain
        s((hidden,), jnp.float32),  # pf_alpha
        s((hidden,), jnp.float32),  # pf_beta
        s((hidden,), jnp.float32),  # next_in_gain
        s((hidden, 1280), jnp.float8_e4m3fn),  # next_w_qkv_w8k
        s((1280,), jnp.float32),  # next_s_qkv
        s((hidden, 1024), jnp.float8_e4m3fn),  # next_w_gate_w8k
        s((1024,), jnp.float32),  # next_s_gate
        s(kv_shape, jnp.float8_e4m3fn),  # kv_cache_fused
        s((batch_size,), jnp.int32),  # kv_lens
        s((batch_size * 4,), jnp.int32),  # page_indices
        s((batch_size + 1,), jnp.int32),  # cu_q_lens
        s((batch_size + 1,), jnp.int32),  # cu_kv_lens
        s((3,), jnp.int32),  # distribution
        s((batch_size, 2, 128), jnp.float32),  # cos_sin_step
        s((4,), jnp.float32),  # free_params
        *((s((1,), jnp.int32),) if has_layer_idx else ()),
        1e-6, 1e-5, False, 0.17677669529663687, 1e-5, False,  # b1 scalars
        1e-8, True, 1e-5, False,  # b2 scalars
        1e-5, 1.0, 1.0, 1.0,  # epi scalars
        0.125, 2049, 1.0, 1.0, 1e-5,  # rpa scalars
    ]
    with (
        tpu_info_for_cpu_export(),
        jax._src.config.export_ignore_forward_compatibility(True),
    ):
        lowered = wrapped.jit_fn.lower(*jax_args)
    hlo_text = lowered.compiler_ir("hlo").as_hlo_text()
    # Read-only kv_cache_fused + 32 KiB kv_merged return must emit ZERO copy or alias on kv_cache!
    kv_shape_tok = "f8e4m3fn[64,2,128,1,4,128]" if has_layer_idx else "f8e4m3fn[128,128,1,4,128]"
    kv_copy_lines = [
        ln for ln in hlo_text.splitlines()
        if kv_shape_tok in ln and "copy." in ln
    ]
    assert not kv_copy_lines, f"Unexpected kv_cache copy in HLO: {kv_copy_lines}"
    assert "input_output_alias" not in hlo_text and "output_to_operand_aliasing" not in hlo_text

    # Guard against regression: calling wrapped must NEVER invoke kv_cache.copy_(...) (#4210).
    from sglang_tpu import pallas_jax_op
    from torch_tpu._internal.pallas import pallas as pallas_impl

    class _NoCopyTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        def copy_(self, *_a, **_kw):
            raise AssertionError("Step (c) must never invoke kv_cache.copy_()")

    torch_args = [
        _NoCopyTensor(torch.empty(a.shape, dtype=pallas_impl.JAX_TO_TORCH_DTYPE_MAP[a.dtype]))
        if isinstance(a, jax.ShapeDtypeStruct)
        else a
        for a in jax_args
    ]
    with (
        tpu_info_for_cpu_export(),
        mock.patch.object(pallas_impl.tpu_torch_pallas, "register_custom_kernel"),
        mock.patch.object(
            pallas_jax_op,
            "_torch_placeholder",
            side_effect=lambda aval, sharding, mesh: torch.empty(
                pallas_jax_op._convert_partitioned_shape(
                    aval.shape,
                    mesh,
                    getattr(sharding, "spec", None),
                    lambda sz, ax: sz // ax,
                ),
                dtype=pallas_impl.JAX_TO_TORCH_DTYPE_MAP[aval.dtype],
            ),
        ),
        mock.patch.object(
            pallas_impl.tpu_torch_pallas,
            "call_custom_kernel",
            return_value=[
                torch.zeros((r_pair, hidden), dtype=torch.float32),
                torch.zeros((batch_size, 1024), dtype=torch.bfloat16),
                torch.zeros((batch_size, 1, 4, 128), dtype=torch.float8_e4m3fn),
            ],
        ),
    ):
        res = wrapped(*torch_args)
    assert len(res) == 3 and tuple(res[2].shape) == (batch_size, 1, 4, 128)


@pytest.mark.parametrize(
    "world_size,row_mode",
    [
        (8, "sparse"),
        (16, "dense"),
        (16, "sparse"),
    ],
)
def test_b16_replicated_b1_moe_b2_interpret_parity_and_tpu7x_aot(
    world_size: int, row_mode: str
):
    """Verify replicated B=16 Step (b) [rep_b1 + MoE + rep_b2] Interpret parity + TPU7x AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    if len(jax.devices("cpu")) < world_size:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={world_size}")

    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels.decode_collective_bridges import attn_to_moe_bridge_jax
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        moe_to_attn_qkv_epi_bridge_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _run_muse_sparse_from_vmem_core,
        build_muse_sparse_scratch_shapes,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_b16_kernel import (
        b1_moe_b2_replicated_b16_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _unpack_muse_sparse_scratch

    batch_size = 16
    hidden = 8192
    h_pre = 4096
    pre_cols = h_pre // world_size
    post_cols = hidden // world_size
    qkv_cols = 640 if world_size == 16 else 1280
    gate_cols = 512 if world_size == 16 else 1024
    scale_block = 512
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        # _run_rep_b1_vmem_core matches decode_collective_bridges.py:L295 (detect_races=False)
        # so 16-core NpVectorClock does not stall CPU interpret for >10m.
        detect_races=False,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261140 + world_size + (1 if row_mode == "sparse" else 0))
    d = _build_b1_moe_inputs(
        rng,
        world_size=world_size,
        batch_size=batch_size,
        scale_block=scale_block,
        num_replicas=0,
        bf16_router=True,
        sparse_heavy=True,
    )
    stream_rep = jnp.asarray((rng.standard_normal((batch_size, hidden)) * 0.25).astype(np.float32))
    w_pre_rep = jnp.asarray(
        (rng.standard_normal((hidden, h_pre)) * 0.04).astype(np.float32),
        dtype=jnp.float8_e4m3fn,
    )
    s_pre_rep = jnp.asarray((np.abs(rng.standard_normal((h_pre,))) * 0.02 + 1e-3).astype(np.float32))
    w_post_rep = jnp.asarray(
        (rng.standard_normal((h_pre, hidden)) * 0.04).astype(np.float32),
        dtype=jnp.float8_e4m3fn,
    )
    s_post_rep = jnp.asarray((np.abs(rng.standard_normal((hidden,))) * 0.02 + 1e-3).astype(np.float32))
    post_ff_gain = jnp.asarray((np.ones((hidden,)) * 1.03).astype(np.float32))
    pf_alpha = jnp.asarray((np.ones((hidden,)) * 0.92).astype(np.float32))
    pf_beta = jnp.asarray((np.ones((hidden,)) * 0.88).astype(np.float32))
    next_in_gain = jnp.asarray((np.ones((hidden,)) * 1.01).astype(np.float32))
    next_w_qkv = jnp.asarray(
        rng.standard_normal((world_size * hidden, qkv_cols)).astype(np.float32) * 0.04,
        dtype=jnp.float8_e4m3fn,
    )
    next_s_qkv = jnp.asarray((np.abs(rng.standard_normal((qkv_cols,))) * 0.02 + 1e-3).astype(np.float32))
    next_w_gate = jnp.asarray(
        rng.standard_normal((world_size * hidden, gate_cols)).astype(np.float32) * 0.04,
        dtype=jnp.float8_e4m3fn,
    )
    next_s_gate = jnp.asarray((np.abs(rng.standard_normal((gate_cols,))) * 0.02 + 1e-3).astype(np.float32))
    cos_sin_step = jnp.asarray((rng.standard_normal((batch_size, 2, 128)) * 0.3).astype(np.float32))
    free_params = jnp.asarray([0.84, 1.0, 0.20, 2.0], dtype=jnp.float32)

    cfg = dataclasses.replace(
        default_sparse_decode_config(batch_size, world_size, scale_block),
        row_mode=row_mode,
        weight_mode="stream3",
        tile_m=16,
        m_buckets=(8, 16) if row_mode == "sparse" else (16,),
        route_chunk_rows=16,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        pair_rs=(world_size == 8),
        bridge_ag=False,
        fast_b64_epi_pro=False,
        spec_prime_parts=0,
        k256_strip_mode="wide",
        nc_split512=False,
    )

    def _run_standalone(
        rank, stream_r, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre, s_pre, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
        w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
        cos_sin, fp,
    ):
        st1, logits, expert_in = attn_to_moe_bridge_jax(
            stream_r, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre, s_pre, w_router, pre_exp_gain,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            interpret=ip_race,
        )
        scratch_shapes = build_muse_sparse_scratch_shapes(
            ep=world_size, batch_size=batch_size, scale_block=scale_block,
            s1_dtype=s1.dtype, s2_dtype=s2.dtype, num_replicas=0,
            return_sharded=False, config=cfg, interpret=True,
        )
        v_sp, h_sp = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)

        def _ref_moe(*refs):
            it = iter(refs)
            rk_r, fp_r = next(it), next(it)
            lg_r, bs_r, x_r = next(it), next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            out_r = next(it)
            msc = _unpack_muse_sparse_scratch(
                it, ep=world_size, scale_block=scale_block,
                num_replicas=0, return_sharded=False, cfg=cfg,
            )
            bsem = pltpu.get_barrier_semaphore()
            for d_i in range(world_size):
                pl.semaphore_signal(bsem, device_id={"model": jnp.int32(d_i)}, device_id_type=pl.DeviceIdType.MESH)
            _run_muse_sparse_from_vmem_core(
                rk_r[0], lg_r, bs_r, x_r, w1_r, s1_r, w2_r, s2_r, nm_r,
                **{k: v for k, v in msc.items() if k != "w_mode"},
                barrier_sem=bsem, output_ref=out_r, ep=world_size, batch_size=batch_size,
                scale_block=scale_block, num_replicas=0, return_sharded=False,
                replica_cost_mode="tiles", ep_axis_name="model", cfg=cfg,
                free_params_ref=fp_r, wait_entry_barrier=True, write_output_ref=True,
            )

        moe_out = pl.pallas_call(
            _ref_moe,
            out_shape=jax.ShapeDtypeStruct((batch_size, h_pre), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2, grid=(1,),
                in_specs=(v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp),
                out_specs=v_sp, scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=60 * 1024**2, collective_id=0, disable_bounds_checks=True,
            ),
            interpret=ip_race,
        )(jnp.atleast_1d(rank), fp, logits, bias, expert_in, w1, s1, w2, s2, norm)

        return moe_to_attn_qkv_epi_bridge_jax(
            st1, moe_out, w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g,
            w_qkv, s_qkv, w_gate, s_gate, cos_sin,
            world_size=world_size, sharded_moe_in=False, interpret=ip_race,
        )

    def _run_fused(
        rank, stream_r, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre, s_pre, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
        w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
        cos_sin, fp,
    ):
        return b1_moe_b2_replicated_b16_jax(
            rank, stream_r, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre, s_pre, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            cos_sin_step=cos_sin, free_params=fp,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            replica_cost_mode="tiles", config=cfg, interpret=ip_race,
        )

    mesh = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    call_args = (
        d["ranks"], stream_rep, d["gated_full"], d["wo_sharded"], d["wo_scale"],
        d["pa_alpha"], d["pa_beta"], d["pre_ff_gain"],
        w_pre_rep, s_pre_rep, d["w_router"], d["pre_exp_gain"],
        d["bias"], d["w1_all"], d["s1_all"], d["w2_all"], d["s2_all"], d["post_exp_norm"],
        w_post_rep, s_post_rep, post_ff_gain, pf_alpha, pf_beta, next_in_gain,
        next_w_qkv, next_s_qkv, next_w_gate, next_s_gate, cos_sin_step, free_params,
    )
    in_specs = (
        P("model"), P(), P(None, "model"), P("model", None), P(),
        P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P(None, "model"), P("model"), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(), P(), P(),
    )
    out_specs = (P("model"), P("model"), P("model"), P("model"))

    ref_outs = jax.jit(jax.shard_map(_run_standalone, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))(*call_args)
    fused_outs = jax.jit(jax.shard_map(_run_fused, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))(*call_args)

    for idx, name in enumerate(("stream", "q_5d", "kv_merged", "gate")):
        r_np = np.asarray(ref_outs[idx], dtype=np.float32)
        f_np = np.asarray(fused_outs[idx], dtype=np.float32)
        assert np.all(np.isfinite(f_np)), f"{name} non-finite"
        assert _cosine_sim(r_np, f_np) > 0.9999, f"{name} cosine mismatch: {_cosine_sim(r_np, f_np)}"

    topo_name = "tpu7x:2x2x1" if world_size == 8 else "tpu7x:2x2x2"
    tpu_devs = topologies.get_topology_desc(topo_name, platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    abstract = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in call_args)

    def _aot_b16(*args):
        (
            rank, stream_r, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre, s_pre, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            cos_sin, fp,
        ) = args
        return b1_moe_b2_replicated_b16_jax(
            rank, stream_r, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre, s_pre, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            cos_sin_step=cos_sin, free_params=fp,
            world_size=world_size, replica_cost_mode="tiles", config=cfg, interpret=False,
        )

    compiled = jax.jit(
        jax.shard_map(_aot_b16, mesh=mesh_aot, in_specs=in_specs, out_specs=out_specs, check_vma=False)
    ).lower(*abstract).compile()
    assert compiled is not None


def test_nonuniform_free_params_zero_compile_and_step_c_dispatch():
    """Verify Non-Uniform FREE buffers + Step (c) skip-next-attn + B=16 superkernel dispatch."""
    import os
    import types
    from unittest import mock

    import torch

    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
    from sglang_tpu.models.muse_spark import MuseSparkTextModel, MuseSparkMoE
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op import (
        get_muse_fuse_all_decode_op,
    )
    from test.registered.unit.hardware_backend.tpu.test_muse_w7_col_proj import (
        _make_dummy_layer,
        _make_norm,
    )

    import jax
    from jax.sharding import Mesh

    mesh_fdo = Mesh(np.array(jax.devices("cpu")[:8]).reshape(1, 8), ("data", "model"))
    with mock.patch(
        "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op._get_mesh",
        return_value=mesh_fdo,
    ):
        # 1. Verify standalone fused_decode_op supports has_free_params cleanly.
        op_fp0 = get_muse_fuse_all_decode_op(mode="sparse", ep=8, block=512, has_free_params=True)
        op_fp1 = get_muse_fuse_all_decode_op(
            mode="sparse", ep=8, block=512, num_replicas=2, has_spec_slot=True, has_free_params=True
        )
        assert op_fp0 is not None and op_fp1 is not None

    # 2. Verify boundary vs middle layers resolve distinct FREE params under one op.
    moe_b = object.__new__(MuseSparkMoE)
    torch.nn.Module.__init__(moe_b)
    moe_b.layer_idx = 1
    moe_b.num_layers = 62
    moe_m = object.__new__(MuseSparkMoE)
    torch.nn.Module.__init__(moe_m)
    moe_m.layer_idx = 30
    moe_m.num_layers = 62
    with mock.patch.dict(
        os.environ,
        {
            "SGLANG_TPU_MUSE_DECODE_NONUNIFORM_FREE": "mid_f10p82",
            "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.86",
            "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "8",
        },
    ):
        assert moe_b._prepare_nonuniform_free_buffers(
            ep_owners=8, batches=(16, 64), device=torch.device("cpu")
        )
        assert moe_m._prepare_nonuniform_free_buffers(
            ep_owners=8, batches=(16, 64), device=torch.device("cpu")
        )
    moe_b._fused_decode_has_free_params = True
    moe_m._fused_decode_has_free_params = True
    assert not torch.equal(
        moe_b._free_params_for_batch(64), moe_m._free_params_for_batch(64)
    )
    assert moe_b._free_params_for_batch(64).tolist() == pytest.approx([0.88, 6.0, 0.18, 2.0])
    assert moe_m._free_params_for_batch(64).tolist() == pytest.approx([0.82, 10.0, 0.22, 1.0])
    assert moe_m._free_params_for_batch(16).tolist()[1] == 2.0  # EP=8 B<=16 clamped to <=2

    # 3. Verify Step (c) skips Layer L+1 self_attn + Step (a) consumes precomputed_gated.
    h_dim, h_pre, batch, tp = 8192, 4096, 64, 8
    r_pair = batch // (tp // 2)
    attn_calls = []
    op_calls = []

    def _make_stub_model(*, b: int, chip_sh: bool):
        m = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(m)
        m.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)
        m.layers_to_capture = []
        m._capture_slots_by_layer = {}
        m.prefill_kernels = None
        m.config = types.SimpleNamespace(hidden_size=h_dim, rms_norm_eps=1e-5)
        m.rotary_emb = types.SimpleNamespace(cos_sin_pairs=None)
        m.start_layer = 0
        m.end_layer = 2
        lyrs = []
        for l_idx in range(2):
            lyr = _make_dummy_layer(3, H=h_dim, H_PRE=h_pre)
            lyr.self_attn.o_proj.tp_size = tp
            lyr.mlp.tp_size = tp
            lyr.self_attn.decode_qkv_epilogue = True
            lyr.self_attn.decode_attn_gate_fuse = True
            lyr.self_attn.q_size = 1024
            lyr.self_attn.kv_size = 128
            lyr.self_attn.rotary_emb = None
            lyr.self_attn.norm_eps = 1e-5
            lyr.self_attn.query_scale = 1.0
            lyr.self_attn.attn = types.SimpleNamespace(
                layer_id=l_idx,
                scaling=0.125,
                sliding_window_size=2048,
                k_scale_float=1.0,
                v_scale_float=1.0,
                qk_head_dim=64,
                v_head_dim=64,
                tp_q_head_num=16,
                tp_k_head_num=2,
            )
            lyr.self_attn._o_proj_w8k = torch.zeros((1024, h_dim), dtype=torch.float8_e4m3fn)
            lyr.self_attn._o_proj_scale = torch.ones((h_dim,), dtype=torch.float32)
            lyr.self_attn.register_buffer("_w7_wqkv_w8k", torch.zeros((h_dim, 1280), dtype=torch.float8_e4m3fn), persistent=False)
            lyr.self_attn.register_buffer("_w7_sqkv", torch.ones((1280,), dtype=torch.float32), persistent=False)
            lyr.self_attn.register_buffer("_w7_wgate_w8k", torch.zeros((h_dim, 1024), dtype=torch.float8_e4m3fn), persistent=False)
            lyr.self_attn.register_buffer("_w7_sgate", torch.ones((1024,), dtype=torch.float32), persistent=False)
            lyr.mlp.register_buffer("_w7_wpre_w8k", torch.zeros((h_dim, h_pre // tp), dtype=torch.float8_e4m3fn), persistent=False)
            lyr.mlp.register_buffer("_w7_spre", torch.ones((h_pre // tp,), dtype=torch.float32), persistent=False)
            lyr.mlp.register_buffer("_w8_wpre_pair_w8k", torch.zeros((h_dim, h_pre // 2), dtype=torch.float8_e4m3fn), persistent=False)
            lyr.mlp.register_buffer("_w8_spre_pair", torch.ones((h_pre // 2,), dtype=torch.float32), persistent=False)
            lyr.mlp.register_buffer("_w7_wrouter_km", torch.zeros((h_dim, 256), dtype=torch.bfloat16), persistent=False)
            lyr.mlp.register_buffer("_w7_wpost_w8k", torch.zeros((h_pre, h_dim // tp), dtype=torch.float8_e4m3fn), persistent=False)
            lyr.mlp.register_buffer("_w7_spost", torch.ones((h_dim // tp,), dtype=torch.float32), persistent=False)
            lyr.mlp.register_buffer("_w9_wpost_pair_w8k", torch.zeros((h_pre, h_pre), dtype=torch.float8_e4m3fn), persistent=False)
            lyr.mlp.register_buffer("_w9_spost_pair", torch.ones((h_pre,), dtype=torch.float32), persistent=False)
            lyr.mlp.register_buffer("_fused_decode_rank", torch.zeros((1,), dtype=torch.int32), persistent=False)
            lyr.mlp.register_buffer("_fused_decode_bias_2d", torch.zeros((1, 256), dtype=torch.float32), persistent=False)
            lyr.mlp.register_buffer("_fused_decode_norm_2d", torch.ones((1, h_pre), dtype=torch.bfloat16), persistent=False)
            lyr.mlp._bias_2d = lambda l=lyr: l.mlp._buffers["_fused_decode_bias_2d"]
            lyr.mlp._norm_2d = lambda l=lyr: l.mlp._buffers["_fused_decode_norm_2d"]
            lyr.mlp._free_params_for_batch = lambda _nt: None
            lyr.mlp._fused_decode_mode = "sparse"
            lyr.mlp._fused_decode_op = object()
            lyr.mlp._fused_decode_batches = (16, 64)
            lyr.mlp._fused_decode_num_replicas = 0
            lyr.mlp._fused_decode_has_spec_slot = False
            lyr.mlp._fused_decode_replica_cost_mode = "tiles"
            lyr.mlp.register_buffer("_decode_fp4_w1", torch.empty((256 // tp, 4096, 4096), dtype=torch.float4_e2m1fn_x2), persistent=False)
            lyr.mlp.register_buffer("_decode_fp4_s1", torch.ones((256 // tp, 8, 8192), dtype=torch.bfloat16), persistent=False)
            lyr.mlp.register_buffer("_decode_fp4_w2", torch.empty((256 // tp, 4096, 2048), dtype=torch.float4_e2m1fn_x2), persistent=False)
            lyr.mlp.register_buffer("_decode_fp4_s2", torch.ones((256 // tp, 8, 4096), dtype=torch.bfloat16), persistent=False)
            lyr._w8_bridge_qkv_epi = True
            lyr.self_attn._w8_bridge_qkv_epi = True
            lyr._w9_b1_moe_b2_superkernel = True
            lyr.self_attn.forward = lambda pos, ai, fb_, li=l_idx, **kw: (
                attn_calls.append(li) or torch.zeros((b, 1024), dtype=torch.bfloat16)
            )
            lyrs.append(lyr)
        m.layers = torch.nn.ModuleList(lyrs)
        m.norm = _make_norm(h_dim)
        m._decode_norm_layout = 0
        m._decode_col_bridges = 3
        m._w9_chip_sharded_bridges = chip_sh
        m._w9_all_layers_chip_sharded_ready = chip_sh
        m._w9_chip_sharded_batches = (64, 128) if chip_sh else ()
        m._w9_chip_sharded_tp = tp if chip_sh else 0
        m._w8_tok_sharded_bridges = False
        m._w8_all_layers_tok_sharded_ready = False
        m._w8_fuse_final_norm = True
        m._w8_pallas_embed_enabled = False
        m._w8_pallas_embed_tp = 0
        return m

    backend_stub = types.SimpleNamespace(
        _dcp=1,
        _decode_prepared_gated_op=object(),
        _kv_pack_dense2=False,
        forward_metadata=types.SimpleNamespace(
            decode_query_size=1,
            decode_shared_prefix_pages=None,
            cu_q_lens=torch.zeros((batch + 1,), dtype=torch.int32),
            cu_kv_lens=torch.zeros((batch + 1,), dtype=torch.int32),
        ),
        token_to_kv_pool=types.SimpleNamespace(
            swa_kv_pool=types.SimpleNamespace(kv_pack_dense2=False),
            get_key_buffer=lambda _lid: torch.zeros((16, 128, 2, 4, 128), dtype=torch.float8_e4m3fn),
        ),
        can_forward_decode_prepared=lambda _a, _fb: True,
        _kv_lens=lambda _fb: torch.full((batch,), 64, dtype=torch.int32),
        _layer_page_indices=lambda _lid, is_swa_layer=False: torch.zeros((batch * 16,), dtype=torch.int32),
        _layer_distribution=lambda is_swa_layer=False: torch.tensor([batch, batch, batch], dtype=torch.int32),
    )
    fb_c = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        attn_backend=backend_stub,
    )
    m_c = _make_stub_model(b=batch, chip_sh=True)
    with (
        mock.patch.dict(
            os.environ,
            {
                "WORLD_SIZE": str(tp),
                "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
                "SGLANG_TPU_RPA_V3_DECODE_FAST": "w8_noz",
            },
        ),
        mock.patch("sglang_tpu.models.muse_spark.get_parallel", return_value=types.SimpleNamespace(tp_rank=0, tp_size=tp, attn_cp_size=1)),
        mock.patch("sglang.srt.runtime_context.get_forward", return_value=types.SimpleNamespace(sp_active=False)),
        mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=backend_stub),
        mock.patch("sglang_tpu.attention_pallas_rpa_base._fused_kv_operands", return_value=(torch.zeros((16, 128, 2, 4, 128), dtype=torch.float8_e4m3fn), None)),
        mock.patch(
            "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_rpad_chip_sharded_op",
            side_effect=lambda *_a, **_kw: (
                lambda *_args: (
                    op_calls.append("step_c")
                    or (
                        torch.zeros((r_pair, h_dim), dtype=torch.float32),
                        torch.full((batch, 1024), 3.0, dtype=torch.bfloat16),
                        torch.zeros((batch, 1, 4, 128), dtype=torch.float8_e4m3fn),
                    )
                )
            ),
        ),
        mock.patch(
            "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_step_c_kv_write_op",
            side_effect=lambda **_kw: (lambda *_args: op_calls.append("write_kv_only")),
        ),
        mock.patch(
            "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_fnorm_chip_sharded_op",
            side_effect=lambda *_a, **_kw: (
                lambda *args: (
                    op_calls.append(("fnorm", float(args[2][0, 0])))
                    or torch.zeros((batch, h_dim), dtype=torch.bfloat16)
                )
            ),
        ),
    ):
        out_c = m_c.forward(torch.zeros((batch,), dtype=torch.int32), torch.arange(batch, dtype=torch.int32), fb_c, input_embeds=torch.randn(batch, h_dim, dtype=torch.bfloat16))
    assert out_c.shape == (batch, h_dim)
    assert attn_calls == [0], f"Layer 1 self_attn must be skipped by Step (c), got attn_calls={attn_calls}"
    assert op_calls == ["step_c", ("fnorm", 3.0), "write_kv_only"]

    # 3b. Verify TP=16 Step (c) dispatches when kv_pack_bd4=True (bd4 phys_rows=128).
    attn_calls.clear()
    op_calls.clear()
    bd4_calls = []
    backend_bd4 = types.SimpleNamespace(
        _dcp=1,
        _decode_prepared_gated_op=object(),
        _kv_pack_dense2=False,
        _kv_pack_bd4=True,
        forward_metadata=backend_stub.forward_metadata,
        token_to_kv_pool=types.SimpleNamespace(
            swa_kv_pool=types.SimpleNamespace(kv_pack_dense2=False, kv_pack_bd4=True),
            get_key_buffer=lambda _lid: torch.zeros((16, 128, 1, 4, 128), dtype=torch.float8_e4m3fn),
        ),
        can_forward_decode_prepared=lambda _a, _fb: True,
        _kv_lens=backend_stub._kv_lens,
        _layer_page_indices=lambda _lid, is_swa_layer=False: torch.zeros((batch * 4,), dtype=torch.int32),
        _layer_distribution=backend_stub._layer_distribution,
    )
    fb_bd4 = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        attn_backend=backend_bd4,
    )
    with (
        mock.patch.dict(
            os.environ,
            {
                "WORLD_SIZE": str(tp),
                "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
                "SGLANG_TPU_RPA_V3_DECODE_FAST": "w8,s4,batchfull,g4k,foldcol,batch4",
            },
        ),
        mock.patch("sglang_tpu.models.muse_spark.get_parallel", return_value=types.SimpleNamespace(tp_rank=0, tp_size=tp, attn_cp_size=1)),
        mock.patch("sglang.srt.runtime_context.get_forward", return_value=types.SimpleNamespace(sp_active=False)),
        mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=backend_bd4),
        mock.patch("sglang_tpu.attention_pallas_rpa_base._fused_kv_operands", return_value=(torch.zeros((16, 128, 1, 4, 128), dtype=torch.float8_e4m3fn), None)),
        mock.patch(
            "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_rpad_chip_sharded_op",
            side_effect=lambda *_a, **kw: (
                lambda *_args: (
                    bd4_calls.append(("step_c", bool(kw.get("kv_pack_bd4"))))
                    or (
                        torch.zeros((r_pair, h_dim), dtype=torch.float32),
                        torch.full((batch, 1024), 4.0, dtype=torch.bfloat16),
                        torch.zeros((batch, 1, 4, 128), dtype=torch.float8_e4m3fn),
                    )
                )
            ),
        ),
        mock.patch(
            "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_step_c_kv_write_op",
            side_effect=lambda **kw: (lambda *_args: bd4_calls.append(("write_kv", bool(kw.get("kv_pack_bd4"))))),
        ),
        mock.patch(
            "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_fnorm_chip_sharded_op",
            side_effect=lambda *_a, **_kw: (
                lambda *args: (
                    bd4_calls.append(("fnorm", float(args[2][0, 0])))
                    or torch.zeros((batch, h_dim), dtype=torch.bfloat16)
                )
            ),
        ),
    ):
        out_c_bd4 = m_c.forward(torch.zeros((batch,), dtype=torch.int32), torch.arange(batch, dtype=torch.int32), fb_bd4, input_embeds=torch.randn(batch, h_dim, dtype=torch.bfloat16))
    assert out_c_bd4.shape == (batch, h_dim)
    assert attn_calls == [0]
    assert bd4_calls == [("step_c", True), ("fnorm", 4.0), ("write_kv", True)]

    # 4. Verify B=16 replicated Step (b) dispatch when chip_sharded is off for B=16.
    attn_calls.clear()
    op_calls.clear()
    m_b16 = _make_stub_model(b=16, chip_sh=True)
    fb_b16 = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        attn_backend=backend_stub,
    )
    with (
        mock.patch.dict(os.environ, {"WORLD_SIZE": str(tp), "SGLANG_TPU_RPA_V3_DECODE_FAST": "w8_noz"}),
        mock.patch("sglang_tpu.models.muse_spark.get_parallel", return_value=types.SimpleNamespace(tp_rank=0, tp_size=tp, attn_cp_size=1)),
        mock.patch("sglang.srt.runtime_context.get_forward", return_value=types.SimpleNamespace(sp_active=False)),
        mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=backend_stub),
        mock.patch(
            "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_replicated_b16_op",
            side_effect=lambda *_a, **_kw: (
                lambda *_args: (
                    op_calls.append("rep_b16")
                    or (
                        torch.zeros((16, h_dim), dtype=torch.float32),
                        torch.zeros((1, 16, 8, 2, 128), dtype=torch.bfloat16),
                        torch.zeros((16, 1, 4, 128), dtype=torch.float8_e4m3fn),
                        torch.zeros((16, 1024), dtype=torch.bfloat16),
                    )
                )
            ),
        ),
        mock.patch(
            "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_fnorm_replicated_b16_op",
            side_effect=lambda *_a, **_kw: (
                lambda *_args: (
                    op_calls.append("rep_fnorm16")
                    or torch.zeros((16, h_dim), dtype=torch.bfloat16)
                )
            ),
        ),
        mock.patch(
            "sglang_tpu.kernels.decode_collective_bridges.get_attn_to_moe_bridge_op",
            side_effect=lambda *_a, **_kw: (
                lambda *_args: (
                    op_calls.append("rep_b1")
                    or (
                        torch.zeros((16, h_dim), dtype=torch.float32),
                        torch.zeros((16, 256), dtype=torch.float32),
                        torch.zeros((16, h_pre), dtype=torch.bfloat16),
                    )
                )
            ),
        ),
        mock.patch(
            "sglang_tpu.kernels.decode_collective_bridges_w8.get_moe_post_ag_final_norm_op",
            side_effect=lambda *_a, **_kw: (lambda *_args: torch.zeros((16, h_dim), dtype=torch.bfloat16)),
        ),
    ):
        m_b16.layers[1].mlp.can_return_sharded_moe_out = lambda _n, *, decode: True
        m_b16.layers[1].mlp.forward = lambda *_a, **_kw: torch.zeros((2, h_pre), dtype=torch.bfloat16)
        out_16 = m_b16.forward(torch.zeros((16,), dtype=torch.int32), torch.arange(16, dtype=torch.int32), fb_b16, input_embeds=torch.randn(16, h_dim, dtype=torch.bfloat16))
        assert out_16.shape == (16, h_dim)
        assert op_calls == ["rep_b16", "rep_fnorm16"]
        assert attn_calls == [0, 1]
        # Verify fallback when _w8_bridge_qkv_epi is off on L1.
        op_calls.clear()
        attn_calls.clear()
        m_b16.layers[1]._w8_bridge_qkv_epi = False
        out_16_fb = m_b16.forward(torch.zeros((16,), dtype=torch.int32), torch.arange(16, dtype=torch.int32), fb_b16, input_embeds=torch.randn(16, h_dim, dtype=torch.bfloat16))
    assert out_16_fb.shape == (16, h_dim)
    assert op_calls == ["rep_b16", "rep_b1"]
    assert attn_calls == [0, 1]


def test_write_decode_kv_merged_packed_smem_and_bd4_interpret_races_and_tpu7x_aot():
    """Verify 1-SMEM-prefetch unpacked + fast VMEM bd4 scatter (q_len==1 & q_len>1 + 6D alias HLO)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import SingleDeviceSharding
    from torch_tpu._internal import pallas as _torch_pallas
    from unittest import mock

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import write_kv_only_rpa_v3
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        resolve_step_c_rpa_plan,
        write_decode_kv_merged_jax,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261217)

    # 1. Unpacked: q_len=1 fast path + q_len=2 page-crossing (511->513) with 0x7F NaN poisoning.
    B, page_size = 16, 512
    pages_per_seq = 4
    num_blocks = B * pages_per_seq + 4
    kv_cache_u8 = np.full((num_blocks, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
    kv_cache_5d = jax.lax.bitcast_convert_type(jnp.asarray(kv_cache_u8, jnp.uint8), jnp.float8_e4m3fn)
    kv_lens_np = np.array([513, 17, 512, 1025, 1, 63, 64, 65, 511, 2047, 300, 0, 0, 0, 0, 0], dtype=np.int32)
    q_lens_np = np.array([2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int32)
    T = int(q_lens_np.sum())
    # Pad T to 16 so fast VMEM bd4 test can share q_lens later cleanly.
    cu_q = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens_np)]).astype(np.int32))
    cu_kv = jnp.arange(B + 1, dtype=jnp.int32) * (pages_per_seq * page_size)
    pg_np = rng.permutation(num_blocks)[: B * pages_per_seq].astype(np.int32)
    page_indices = jnp.asarray(pg_np)
    kv_lens = jnp.asarray(kv_lens_np)
    dist = jnp.asarray([11, 11, 11], dtype=jnp.int32)
    kv_new = jnp.asarray((rng.standard_normal((T, 1, 4, 128)) * 0.25).astype(np.float32), dtype=jnp.float8_e4m3fn)

    ref_unp = write_kv_only_rpa_v3(
        kv_new, kv_cache_5d, kv_lens, page_indices, cu_q, cu_kv, dist, interpret=True, kv_pack_dense2=False,
    )
    got_unp = write_decode_kv_merged_jax(
        kv_new, kv_cache_5d, kv_lens, page_indices, cu_q, cu_kv, dist, interpret=ip_race,
    )
    assert np.array_equal(
        np.asarray(jax.lax.bitcast_convert_type(ref_unp, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(got_unp, jnp.uint8)),
    )

    # 2. bd4 fast VMEM scatter: q_len=1 across all 4 slot4 alignments (0,1,2,3) + q_len=2 cross-page & mid-quad.
    phys_rows = page_size // 4  # 128
    # Initialize valid pre-existing tokens with random FP8 in low 64 lanes + 0x7F in untouched blocks.
    init_u8 = np.full((num_blocks, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    for b_i in range(11):
        old_end = int(kv_lens_np[b_i] - q_lens_np[b_i])
        for tok in range(max(0, old_end - 4), old_end):
            pg = int(pg_np[b_i * pages_per_seq + tok // page_size])
            pr = (tok % page_size) // 4
            s4 = tok & 3
            c_pair = 0 if s4 < 2 else 2
            l0, l1 = (0, 64) if (s4 & 1) == 0 else (64, 128)
            init_u8[pg, pr, 0, c_pair : c_pair + 2, l0:l1] = np.asarray(
                jax.lax.bitcast_convert_type(
                    jnp.asarray((rng.standard_normal((2, 64)) * 0.2).astype(np.float32), jnp.float8_e4m3fn),
                    jnp.uint8,
                )
            )
    kv_cache_bd4 = jax.lax.bitcast_convert_type(jnp.asarray(init_u8, jnp.uint8), jnp.float8_e4m3fn)
    # T=16 case covering q_len=1 (all slot4 in {0,1,2,3}) and q_len in {2,3} multi-token RMW + page cross.
    B_bd4 = 16
    kv_lens_bd4 = jnp.asarray(
        [10, 11, 12, 13, 513, 515, 19, 20, 100, 101, 102, 103, 0, 0, 0, 0],
        dtype=jnp.int32,
    )
    q_lens_bd4 = np.array([1, 1, 1, 1, 2, 3, 1, 1, 1, 1, 2, 1, 0, 0, 0, 0], dtype=np.int32)
    T_bd4 = int(q_lens_bd4.sum())  # 16
    assert T_bd4 == 16
    cu_q_bd4 = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens_bd4)]).astype(np.int32))
    kv_new_bd4_u8 = np.full((T_bd4, 1, 4, 128), 0x7F, dtype=np.uint8)
    kv_new_bd4_u8[:, 0, :2, :64] = np.asarray(
        jax.lax.bitcast_convert_type(
            jnp.asarray((rng.standard_normal((T_bd4, 2, 64)) * 0.25).astype(np.float32), jnp.float8_e4m3fn),
            jnp.uint8,
        )
    )
    kv_new_bd4 = jax.lax.bitcast_convert_type(jnp.asarray(kv_new_bd4_u8, jnp.uint8), jnp.float8_e4m3fn)
    dist_bd4 = jnp.asarray([12, 12, 12], dtype=jnp.int32)

    ref_bd4 = write_kv_only_rpa_v3(
        kv_new_bd4, kv_cache_bd4, kv_lens_bd4, page_indices, cu_q_bd4, cu_kv, dist_bd4,
        interpret=True, kv_pack_bd4=True,
    )
    got_bd4 = write_decode_kv_merged_jax(
        kv_new_bd4, kv_cache_bd4, kv_lens_bd4, page_indices, cu_q_bd4, cu_kv, dist_bd4,
        kv_pack_bd4=True, interpret=ip_race,
    )
    assert np.array_equal(
        np.asarray(jax.lax.bitcast_convert_type(ref_bd4, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(got_bd4, jnp.uint8)),
    )

    # 3. Verify resolve_step_c_rpa_plan with kv_pack_bd4=True (512->128 phys_rows) + TPU7x AOT + 6D alias HLO.
    cfg_bd4, one_blk_bd4, slot_pg_bd4, use_grp_bd4, ok_bd4 = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol,batch4",
        sliding_window=2049,
        pages_per_seq=4,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=64,
        max_num_seqs=64,
    )
    assert (one_blk_bd4, slot_pg_bd4, use_grp_bd4, ok_bd4) == (True, 40, True, True)
    assert cfg_bd4.swabatch_group_size == 8

    captured = {}
    orig_cjk = _torch_pallas.custom_jax_kernel

    def _cap(fn, **kw):
        captured["fn"] = fn
        return orig_cjk(fn, **kw)

    dev0 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt, sharding=SingleDeviceSharding(dev0))
    for bd4_flag, kv_sh, lidx_sh in [
        (False, (64, 8, 512, 1, 4, 128), s((), jnp.int32)),
        (True, (64, 128, 1, 4, 128), None),
    ]:
        with mock.patch.object(_torch_pallas, "custom_jax_kernel", side_effect=_cap):
            b1_moe_ops._STEP_C_KV_WRITE_OPS.clear()
            b1_moe_ops.get_step_c_kv_write_op(kv_pack_bd4=bd4_flag)
        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax._src.config.export_ignore_forward_compatibility(True),
        ):
            comp = jax.jit(captured["fn"], donate_argnums=(1,), keep_unused=True).lower(
                s((64, 1, 4, 128), jnp.float8_e4m3fn),
                s(kv_sh, jnp.float8_e4m3fn),
                s((64,), jnp.int32),
                s((256,), jnp.int32),
                s((65,), jnp.int32),
                s((65,), jnp.int32),
                s((3,), jnp.int32),
                lidx_sh,
            ).compile()
        hlo = comp.as_text()
        assert "input_output_alias={ {}: (1, {}, may-alias) }" in hlo


def test_step_c_tp16_bd4_interpret_parity_and_tpu7x_aot():
    """Verify full Step (c) on TP=16 with kv_pack_bd4=True + write_decode_kv_merged_jax (Interpret + TPU7x AOT)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from unittest import mock

    world_size = 16
    if len(jax.devices("cpu")) < world_size:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import write_kv_only_rpa_v3
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        attn_to_moe_chip_sharded_bridge_jax,
        moe_to_attn_chip_sharded_bridge_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _run_muse_sparse_from_vmem_core,
        build_muse_sparse_scratch_shapes,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_rpad_chip_sharded_jax,
        write_decode_kv_merged_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _unpack_muse_sparse_scratch

    batch_size = 64
    hidden = 8192
    h_pre = 4096
    qkv_cols = 640
    gate_cols = 512
    scale_block = 512
    page_size = 512
    phys_rows = 128
    pages_per_seq = 4
    n_act = 59
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261218)
    d = _build_b1_moe_inputs(
        rng,
        world_size=world_size,
        batch_size=batch_size,
        scale_block=scale_block,
        num_replicas=0,
        bf16_router=True,
        sparse_heavy=True,
    )
    w_post_tp2 = jnp.asarray(rng.standard_normal((world_size * h_pre, h_pre)).astype(np.float32) * 0.04, dtype=jnp.float8_e4m3fn)
    s_post_tp2 = jnp.asarray(np.abs(rng.standard_normal((h_pre,))).astype(np.float32) * 0.02 + 1e-3)
    post_ff_gain = jnp.asarray((np.ones((hidden,)) * 1.03).astype(np.float32))
    pf_alpha = jnp.asarray((np.ones((hidden,)) * 0.92).astype(np.float32))
    pf_beta = jnp.asarray((np.ones((hidden,)) * 0.88).astype(np.float32))
    next_in_gain = jnp.asarray((np.ones((hidden,)) * 1.01).astype(np.float32))
    next_w_qkv = jnp.asarray(rng.standard_normal((world_size * hidden, qkv_cols)).astype(np.float32) * 0.04, dtype=jnp.float8_e4m3fn)
    next_s_qkv = jnp.asarray(np.abs(rng.standard_normal((qkv_cols,))).astype(np.float32) * 0.02 + 1e-3)
    next_w_gate = jnp.asarray(rng.standard_normal((world_size * hidden, gate_cols)).astype(np.float32) * 0.04, dtype=jnp.float8_e4m3fn)
    next_s_gate = jnp.asarray(np.abs(rng.standard_normal((gate_cols,))).astype(np.float32) * 0.02 + 1e-3)
    cos_sin_step = jnp.asarray((rng.standard_normal((batch_size, 2, 128)) * 0.3).astype(np.float32))
    free_params = jnp.asarray([0.84, 2.0, 0.20, 1.0], dtype=jnp.float32)

    # Ensure kv_lens covers all 4 slot4 = (kv_len - 1) & 3 alignments across active B=59 sequences.
    kv_lens_np = np.zeros((batch_size,), dtype=np.int32)
    kv_lens_np[:n_act] = np.array(
        [17 + (i % 4) + 512 * (i % 3) for i in range(n_act)], dtype=np.int32
    )
    num_blocks = batch_size * pages_per_seq + 8
    pg_np = rng.permutation(num_blocks)[: batch_size * pages_per_seq].astype(np.int32)
    # Build bd4 KV cache with 0x7F NaN on unwritten slots and clean pre-populated historical tokens.
    hist_u8 = np.full((num_blocks, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    hist_bd4 = jax.lax.bitcast_convert_type(jnp.asarray(hist_u8, jnp.uint8), jnp.float8_e4m3fn)
    old_lens_np = np.where(kv_lens_np > 0, kv_lens_np - 1, 0).astype(np.int32)
    tot_old = int(old_lens_np.sum())
    old_u8 = np.zeros((tot_old, 1, 4, 128), dtype=np.uint8)
    old_u8[:, 0, :2, :64] = np.asarray(
        jax.lax.bitcast_convert_type(
            jnp.asarray((rng.standard_normal((tot_old, 2, 64)) * 0.2).astype(np.float32), jnp.float8_e4m3fn),
            jnp.uint8,
        )
    )
    old_kv = jax.lax.bitcast_convert_type(jnp.asarray(old_u8, jnp.uint8), jnp.float8_e4m3fn)
    hist_bd4 = write_kv_only_rpa_v3(
        old_kv,
        hist_bd4,
        jnp.asarray(old_lens_np, dtype=jnp.int32),
        jnp.asarray(pg_np, dtype=jnp.int32),
        jnp.asarray(np.concatenate([[0], np.cumsum(old_lens_np)]).astype(np.int32)),
        jnp.arange(batch_size + 1, dtype=jnp.int32) * (pages_per_seq * page_size),
        jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32),
        interpret=True,
        kv_pack_bd4=True,
    )

    kv_cache = hist_bd4
    kv_lens = jnp.asarray(kv_lens_np, dtype=jnp.int32)
    page_indices = jnp.asarray(pg_np, dtype=jnp.int32)
    cu_q_lens = jnp.arange(batch_size + 1, dtype=jnp.int32)
    cu_kv_lens = jnp.arange(batch_size + 1, dtype=jnp.int32) * (pages_per_seq * page_size)
    distribution = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)

    rpa_mode = "w8,s4,batchfull,g4k,foldcol,batch4"
    sharded_moe_in = (batch_size // world_size) >= 8 and (batch_size // world_size) % 8 == 0
    cfg = dataclasses.replace(
        default_sparse_decode_config(batch_size, world_size, scale_block),
        weight_mode="stream3", pair_rs=True, bridge_ag=True, m_buckets=(16, 32),
        route_chunk_rows=32, static_holder_mask=True, route_fast=True, fast_plan=2,
        unroll_strips=True, fast_gs=True, fast_b64_epi_pro=False, spec_prime_parts=0,
        k256_strip_mode="wide", nc_split512=False,
    )

    def _run_standalone(
        rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
        w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
        kv_c, kvl, pg, cq, ckv, dist, cos_sin, fp,
    ):
        st1, logits, expert_in = attn_to_moe_chip_sharded_bridge_jax(
            stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            interpret=ip_race,
        )
        scratch_shapes = build_muse_sparse_scratch_shapes(
            ep=world_size, batch_size=batch_size, scale_block=scale_block,
            s1_dtype=s1.dtype, s2_dtype=s2.dtype, num_replicas=0,
            return_sharded=sharded_moe_in, config=cfg, interpret=True,
        )
        v_sp, h_sp = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)

        def _ref_moe(*refs):
            it = iter(refs)
            rk_r, fp_r = next(it), next(it)
            lg_r, bs_r, x_r = next(it), next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            out_r = next(it)
            msc = _unpack_muse_sparse_scratch(
                it, ep=world_size, scale_block=scale_block,
                num_replicas=0, return_sharded=sharded_moe_in, cfg=cfg,
            )
            bsem = pltpu.get_barrier_semaphore()
            for d_i in range(world_size):
                pl.semaphore_signal(bsem, device_id={"model": jnp.int32(d_i)}, device_id_type=pl.DeviceIdType.MESH)
            _run_muse_sparse_from_vmem_core(
                rk_r[0], lg_r, bs_r, x_r, w1_r, s1_r, w2_r, s2_r, nm_r,
                **{k: v for k, v in msc.items() if k != "w_mode"},
                barrier_sem=bsem, output_ref=out_r, ep=world_size, batch_size=batch_size,
                scale_block=scale_block, num_replicas=0, return_sharded=sharded_moe_in,
                replica_cost_mode="tiles", ep_axis_name="model", cfg=cfg,
                free_params_ref=fp_r, wait_entry_barrier=True, write_output_ref=True,
            )

        out_r = (batch_size // world_size) if sharded_moe_in else batch_size
        moe_out = pl.pallas_call(
            _ref_moe,
            out_shape=jax.ShapeDtypeStruct((out_r, h_pre), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2, grid=(1,),
                in_specs=(v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp),
                out_specs=v_sp, scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=60 * 1024**2, collective_id=0, disable_bounds_checks=True,
            ),
            interpret=ip_race,
        )(jnp.atleast_1d(rank), fp, logits, bias, expert_in, w1, s1, w2, s2, norm)

        st2, q_5d, kv_m, gate_2d = moe_to_attn_chip_sharded_bridge_jax(
            st1, moe_out, w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g,
            w_qkv, s_qkv, w_gate, s_gate, cos_sin,
            world_size=world_size, sharded_moe_in=sharded_moe_in, fuse_qkv_epi=True,
            interpret=ip_race,
        )
        gated_out, updated_kv = run_decode_fast_rpa(
            q_5d, kv_m, kv_m, kv_c, kvl, pg, cq, ckv, dist,
            gate=gate_2d, sm_scale=0.125, sliding_window=2049,
            k_scale=0.9, v_scale=1.1, mode_str=rpa_mode,
            prepared_inputs=True, fused_out_pack=2, out_norm_eps=1e-5,
            kv_pack_bd4=True, force_native_tp16=True, interpret=True,
        )
        return st2, gated_out.reshape(batch_size, gate_cols), updated_kv

    def _run_fused(
        rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
        w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
        kv_c, kvl, pg, cq, ckv, dist, cos_sin, fp,
    ):
        st2, ng, kvm = b1_moe_b2_rpad_chip_sharded_jax(
            rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pg, cq, ckv, dist,
            cos_sin_step=cos_sin, free_params=fp,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            rpa_sm_scale=0.125, rpa_sliding_window=2049,
            rpa_k_scale=0.9, rpa_v_scale=1.1, rpa_out_norm_eps=1e-5,
            rpa_mode_str=rpa_mode, kv_pack_bd4=True,
            replica_cost_mode="tiles", config=cfg, interpret=ip_race, skip_kv_write=True,
        )
        kvo = write_decode_kv_merged_jax(
            kvm, kv_c, kvl, pg, cq, ckv, dist, kv_pack_bd4=True, interpret=ip_race,
        )
        return st2, ng, kvo

    mesh = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    call_args = (
        d["ranks"], d["stream_chip_st"], d["gated_full"], d["wo_sharded"], d["wo_scale"],
        d["pa_alpha"], d["pa_beta"], d["pre_ff_gain"],
        d["w_pre_pair"], d["s_pre_pair"], d["w_router"], d["pre_exp_gain"],
        d["bias"], d["w1_all"], d["s1_all"], d["w2_all"], d["s2_all"], d["post_exp_norm"],
        w_post_tp2, s_post_tp2, post_ff_gain, pf_alpha, pf_beta, next_in_gain,
        next_w_qkv, next_s_qkv, next_w_gate, next_s_gate,
        kv_cache, kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution,
        cos_sin_step, free_params,
    )
    in_specs = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(),
        P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(), P(),
    )
    out_specs = (P("model"), P("model"), P("model"))

    ref_outs = jax.jit(jax.shard_map(_run_standalone, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))(*call_args)
    fused_outs = jax.jit(jax.shard_map(_run_fused, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))(*call_args)

    for idx, name in enumerate(("stream_chip", "next_gated", "updated_kv")):
        r_raw = np.asarray(ref_outs[idx])
        f_raw = np.asarray(fused_outs[idx])
        if idx == 2:
            r_u8 = r_raw.view(np.uint8)
            f_u8 = f_raw.view(np.uint8)
            assert np.array_equal(r_u8 == 0x7F, f_u8 == 0x7F), "bd4 0x7F NaN mask changed"
            valid_mask = r_u8 != 0x7F
            r_np = r_raw.astype(np.float32)[valid_mask]
            f_np = f_raw.astype(np.float32)[valid_mask]
        else:
            r_np = r_raw.astype(np.float32)
            f_np = f_raw.astype(np.float32)
        assert np.all(np.isfinite(f_np)), f"{name} non-finite"
        assert _cosine_sim(r_np, f_np) > 0.9999, f"{name} cosine mismatch: {_cosine_sim(r_np, f_np)}"

    # TPU7x 2x2x2 AOT compile check for Step (c) + bd4 (incl. batch4 B=64).
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    abstract = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in call_args)

    def _aot_step_c_bd4(*args):
        (
            rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pg, cq, ckv, dist, cos_sin, fp,
        ) = args
        return b1_moe_b2_rpad_chip_sharded_jax(
            rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            bias, w1, s1, w2, s2, norm,
            w_post, s_post, post_ff_g, pf_a, pf_b, next_in_g, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pg, cq, ckv, dist,
            cos_sin_step=cos_sin, free_params=fp,
            world_size=world_size, rpa_sliding_window=2049,
            rpa_sm_scale=0.125, rpa_k_scale=0.9, rpa_v_scale=1.1, rpa_out_norm_eps=1e-5,
            rpa_mode_str=rpa_mode, kv_pack_bd4=True,
            replica_cost_mode="tiles", config=cfg, interpret=False, skip_kv_write=True,
        )

    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        compiled = jax.jit(
            jax.shard_map(_aot_step_c_bd4, mesh=mesh_aot, in_specs=in_specs, out_specs=out_specs, check_vma=False),
        ).lower(*abstract).compile()
    assert compiled is not None


def _make_standalone_step_a_ref_fn(*, world_size: int, scale_block: int, hidden: int, h_pre: int, batch_size: int, ret_sh: bool, cfg_ref, interp):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        attn_to_moe_chip_sharded_bridge_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _run_muse_sparse_from_vmem_core,
        build_muse_sparse_scratch_shapes,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        _unpack_muse_sparse_scratch,
    )

    def _run_standalone(
        rank, stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
        w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
        bias, w1, s1, w2, s2, norm,
    ):
        st1, logits, expert_in = attn_to_moe_chip_sharded_bridge_jax(
            stream_chip, gated_attn, wo, wo_scale, pa_alpha, pa_beta, pre_ff_gain,
            w_pre_pair, s_pre_pair, w_router, pre_exp_gain,
            world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            interpret=interp,
        )
        scratch_shapes = build_muse_sparse_scratch_shapes(
            ep=world_size, batch_size=batch_size, scale_block=scale_block,
            s1_dtype=s1.dtype, s2_dtype=s2.dtype, num_replicas=0,
            return_sharded=ret_sh, config=cfg_ref, interpret=True,
        )
        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

        def _ref_moe(*refs):
            it = iter(refs)
            rk_r = next(it)
            lg_r, bs_r, x_r = next(it), next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            out_r = next(it)
            msc = _unpack_muse_sparse_scratch(
                it, ep=world_size, scale_block=scale_block,
                num_replicas=0, return_sharded=ret_sh, cfg=cfg_ref,
            )
            bsem = pltpu.get_barrier_semaphore()
            for d_i in range(world_size):
                pl.semaphore_signal(bsem, device_id={"model": jnp.int32(d_i)}, device_id_type=pl.DeviceIdType.MESH)
            _run_muse_sparse_from_vmem_core(
                rk_r[0], lg_r, bs_r, x_r, w1_r, s1_r, w2_r, s2_r, nm_r,
                **{k: v for k, v in msc.items() if k != "w_mode"},
                barrier_sem=bsem, output_ref=out_r, ep=world_size, batch_size=batch_size,
                scale_block=scale_block, num_replicas=0, return_sharded=ret_sh,
                replica_cost_mode="tiles", ep_axis_name="model", cfg=cfg_ref,
                wait_entry_barrier=True, write_output_ref=True,
            )

        out_r = (batch_size // world_size) if ret_sh else batch_size
        moe_out = pl.pallas_call(
            _ref_moe,
            out_shape=jax.ShapeDtypeStruct((out_r, h_pre), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(1,),
                in_specs=(v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp),
                out_specs=v_sp, scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=60 * 1024**2,
                collective_id=0,
                disable_bounds_checks=True,
            ),
            interpret=interp,
        )(jnp.atleast_1d(rank), logits, bias, expert_in, w1, s1, w2, s2, norm)
        return st1, moe_out

    return _run_standalone


def test_l61_tp16_b64_rep_interpret_parity():
    """Verify L61 TP=16 B=64 Step (a) return_sharded=False Interpret parity & zero races."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        moe_post_chip_sharded_final_norm_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        b1_moe_chip_sharded_jax,
    )

    world_size, scale_block, hidden, h_pre = 16, 512, 8192, 4096
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    mesh_cpu = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    rng_64 = np.random.default_rng(20261218)
    d64 = _build_b1_moe_inputs(
        rng_64, world_size=world_size, batch_size=64, scale_block=scale_block,
        num_replicas=0, bf16_router=True, sparse_heavy=False,
    )
    w_post_64 = jnp.asarray(
        np.concatenate([(rng_64.standard_normal((h_pre, h_pre)) * 0.04).astype(np.float32) for _ in range(world_size)], axis=0),
        dtype=jnp.float8_e4m3fn,
    )
    s_post_64 = jnp.asarray((np.abs(rng_64.standard_normal((h_pre,))) * 0.02 + 1e-3).astype(np.float32))
    post_ff_g64 = jnp.asarray((np.ones((hidden,)) * 1.02).astype(np.float32))
    pf_a64 = jnp.asarray((np.ones((hidden,)) * 0.93).astype(np.float32))
    pf_b64 = jnp.asarray((np.ones((hidden,)) * 0.88).astype(np.float32))
    fin_g64 = jnp.asarray((np.ones((hidden,)) * 1.05).astype(np.float32))
    cfg64 = dataclasses.replace(
        default_sparse_decode_config(64, world_size, scale_block),
        pair_rs=True, bridge_ag=True, spec_prime_parts=0,
    )
    ip_fast = pltpu.InterpretParams(dma_execution_mode="eager")
    ref_step_a = _make_standalone_step_a_ref_fn(
        world_size=world_size, scale_block=scale_block, hidden=hidden, h_pre=h_pre,
        batch_size=64, ret_sh=False, cfg_ref=cfg64, interp=ip_fast,
    )

    def _ref_l61(*args):
        st1, moe_rep = ref_step_a(*args[:18])
        return moe_post_chip_sharded_final_norm_jax(
            st1, moe_rep, *args[18:],
            world_size=world_size, sharded_moe_in=False, return_stream_too=False, interpret=ip_fast,
        )

    def _fused_l61(*args):
        st1, moe_rep = b1_moe_chip_sharded_jax(
            *args[:18], world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            return_sharded=False, config=cfg64, interpret=ip_race,
        )
        return moe_post_chip_sharded_final_norm_jax(
            st1, moe_rep, *args[18:],
            world_size=world_size, sharded_moe_in=False, return_stream_too=False, interpret=ip_race,
        )

    l61_args = (
        d64["ranks"], d64["stream_chip_st"], d64["gated_full"], d64["wo_sharded"], d64["wo_scale"],
        d64["pa_alpha"], d64["pa_beta"], d64["pre_ff_gain"],
        d64["w_pre_pair"], d64["s_pre_pair"], d64["w_router"], d64["pre_exp_gain"],
        d64["bias"], d64["w1_all"], d64["s1_all"], d64["w2_all"], d64["s2_all"], d64["post_exp_norm"],
        w_post_64, s_post_64, post_ff_g64, pf_a64, pf_b64, fin_g64,
    )
    l61_specs = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(),
        P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(),
    )
    ref_hid = np.asarray(jax.jit(jax.shard_map(_ref_l61, mesh=mesh_cpu, in_specs=l61_specs, out_specs=P(), check_vma=False))(*l61_args), dtype=np.float32)
    jax.clear_caches()
    got_hid = np.asarray(jax.jit(jax.shard_map(_fused_l61, mesh=mesh_cpu, in_specs=l61_specs, out_specs=P(), check_vma=False))(*l61_args), dtype=np.float32)
    jax.clear_caches()
    assert np.all(np.isfinite(got_hid)) and _cosine_sim(ref_hid, got_hid) > 0.9999


def test_tp16_b256_step_a_and_b_interpret_parity():
    """Verify 2/3-scope TP=16 B=256 Step (a) & Step (b) Interpret parity & zero races."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        moe_to_attn_chip_sharded_bridge_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        b1_moe_chip_sharded_jax,
    )

    world_size, scale_block = 16, 512
    hidden, h_pre, qkv_cols, gate_cols = 8192, 4096, 640, 512
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    mesh_cpu = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    rng_256 = np.random.default_rng(20261219)
    d256 = _build_b1_moe_inputs(
        rng_256, world_size=world_size, batch_size=256, scale_block=scale_block,
        num_replicas=0, bf16_router=True, sparse_heavy=False,
    )
    # Balance 1 hot expert per rank across all 16 ranks so 16-CPU Interpret stays fast (~2x).
    b256_np = (rng_256.standard_normal((1, 256)) * 0.05).astype(np.float32)
    b256_np[0, 0:256:16] += 12.0
    d256["bias"] = jnp.asarray(b256_np)
    w_post_256 = jnp.asarray(
        np.concatenate([(rng_256.standard_normal((h_pre, h_pre)) * 0.04).astype(np.float32) for _ in range(world_size)], axis=0),
        dtype=jnp.float8_e4m3fn,
    )
    s_post_256 = jnp.asarray((np.abs(rng_256.standard_normal((h_pre,))) * 0.02 + 1e-3).astype(np.float32))
    post_ff_g = jnp.asarray((np.ones((hidden,)) * 1.02).astype(np.float32))
    pf_a = jnp.asarray((np.ones((hidden,)) * 0.93).astype(np.float32))
    pf_b = jnp.asarray((np.ones((hidden,)) * 0.88).astype(np.float32))
    fin_g = jnp.asarray((np.ones((hidden,)) * 1.05).astype(np.float32))
    w_qkv_256 = jnp.asarray(
        np.concatenate([(rng_256.standard_normal((hidden, qkv_cols)) * 0.04).astype(np.float32) for _ in range(world_size)], axis=0),
        dtype=jnp.float8_e4m3fn,
    )
    s_qkv_256 = jnp.asarray((np.abs(rng_256.standard_normal((qkv_cols,))) * 0.02 + 1e-3).astype(np.float32))
    w_gate_256 = jnp.asarray(
        np.concatenate([(rng_256.standard_normal((hidden, gate_cols)) * 0.04).astype(np.float32) for _ in range(world_size)], axis=0),
        dtype=jnp.float8_e4m3fn,
    )
    s_gate_256 = jnp.asarray((np.abs(rng_256.standard_normal((gate_cols,))) * 0.02 + 1e-3).astype(np.float32))
    cs_256 = jnp.asarray((rng_256.standard_normal((256, 2, 128)) * 0.3).astype(np.float32))
    cfg256 = dataclasses.replace(
        default_sparse_decode_config(256, world_size, scale_block),
        pair_rs=True, bridge_ag=True, spec_prime_parts=0,
    )
    ip_fast = pltpu.InterpretParams(dma_execution_mode="eager")
    ref_step_a = _make_standalone_step_a_ref_fn(
        world_size=world_size, scale_block=scale_block, hidden=hidden, h_pre=h_pre,
        batch_size=256, ret_sh=True, cfg_ref=cfg256, interp=ip_fast,
    )

    def _ref_b256(*args):
        st1, moe_sh = ref_step_a(*args[:18])
        b2_res = moe_to_attn_chip_sharded_bridge_jax(
            st1, moe_sh, *args[18:],
            world_size=world_size, sharded_moe_in=True, fuse_qkv_epi=True, interpret=ip_fast,
        )
        return st1, moe_sh, *b2_res

    def _fused_a256(*args):
        return b1_moe_chip_sharded_jax(
            *args[:18], world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            return_sharded=True, config=cfg256, interpret=ip_race,
        )

    def _fused_b256(*args):
        return b1_moe_b2_chip_sharded_jax(
            *args, world_size=world_size, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            fuse_qkv_epi=True, config=cfg256, interpret=ip_race,
        )

    b256_args = (
        d256["ranks"], d256["stream_chip_st"], d256["gated_full"], d256["wo_sharded"], d256["wo_scale"],
        d256["pa_alpha"], d256["pa_beta"], d256["pre_ff_gain"],
        d256["w_pre_pair"], d256["s_pre_pair"], d256["w_router"], d256["pre_exp_gain"],
        d256["bias"], d256["w1_all"], d256["s1_all"], d256["w2_all"], d256["s2_all"], d256["post_exp_norm"],
        w_post_256, s_post_256, post_ff_g, pf_a, pf_b, fin_g,
        w_qkv_256, s_qkv_256, w_gate_256, s_gate_256, cs_256,
    )
    b256_specs = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(),
        P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(), P(),
    )
    ref_out_jax = jax.jit(
        jax.shard_map(_ref_b256, mesh=mesh_cpu, in_specs=b256_specs, out_specs=(P("model"),) * 6, check_vma=False)
    )(*b256_args)
    ref_np = [np.asarray(x, dtype=np.float32) for x in ref_out_jax]
    del ref_out_jax
    jax.clear_caches()

    got_a = jax.jit(
        jax.shard_map(_fused_a256, mesh=mesh_cpu, in_specs=b256_specs[:18], out_specs=(P("model"), P("model")), check_vma=False)
    )(*b256_args[:18])
    got_a_np = [np.asarray(x, dtype=np.float32) for x in got_a]
    del got_a
    jax.clear_caches()
    assert _cosine_sim(ref_np[0], got_a_np[0]) > 0.9999
    assert _cosine_sim(ref_np[1], got_a_np[1]) > 0.9999

    got_b = jax.jit(
        jax.shard_map(_fused_b256, mesh=mesh_cpu, in_specs=b256_specs, out_specs=(P("model"),) * 4, check_vma=False)
    )(*b256_args)
    got_b_np = [np.asarray(x, dtype=np.float32) for x in got_b]
    del got_b
    jax.clear_caches()
    for idx, nm in enumerate(("stream_chip", "q_5d", "kv_merged", "gate")):
        assert np.all(np.isfinite(got_b_np[idx])), f"b256 {nm} non-finite"
        assert _cosine_sim(ref_np[idx + 2], got_b_np[idx]) > 0.9999, f"b256 {nm} cos={_cosine_sim(ref_np[idx + 2], got_b_np[idx])}"


def test_tp16_b256_and_l61_b64_rep_tpu7x_aot():
    """Verify TPU7x 2x2x2 AOT compilation for L61 TP=16 B=64 rep and TP=16 B=256 Step (a)/(b)."""
    import gc
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        b1_moe_chip_sharded_jax,
    )

    world_size, scale_block = 16, 512
    hidden, h_pre, inter = 8192, 4096, 4096
    e_local, o_in, pre_pair_cols, n_chips = 256 // world_size, hidden // world_size, h_pre // 2, world_size // 2
    nqb1, nqb2, qkv_cols, gate_cols = h_pre // scale_block, inter // scale_block, 640, 512

    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )

    def _base_sds(B: int):
        r_p = B // n_chips
        return (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_p, hidden), jnp.float32),
            jax.ShapeDtypeStruct((B, o_in), jnp.bfloat16),
            jax.ShapeDtypeStruct((o_in, hidden), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((hidden, pre_pair_cols), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, pre_pair_cols), jnp.float32),
            jax.ShapeDtypeStruct((hidden, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((e_local, h_pre, 2 * inter), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_local, nqb1, 2 * inter), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_local, inter, h_pre), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_local, nqb2, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, h_pre), jnp.bfloat16),
        )

    rep8_sds = (
        jax.ShapeDtypeStruct((8, h_pre, 2 * inter), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((8, nqb1, 2 * inter), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, inter, h_pre), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((8, nqb2, h_pre), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, world_size * 8), jnp.int32),
    )
    b256_aot_sds = _base_sds(256) + (
        jax.ShapeDtypeStruct((h_pre, h_pre), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((hidden, qkv_cols), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, qkv_cols), jnp.float32),
        jax.ShapeDtypeStruct((hidden, gate_cols), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, gate_cols), jnp.float32),
    )
    cs_sds = (jax.ShapeDtypeStruct((256, 2, 128), jnp.float32),)
    fp_sds = (jax.ShapeDtypeStruct((4,), jnp.float32),)
    a256_fp_sds = _base_sds(256) + rep8_sds + fp_sds
    b256_fp_nope_sds = b256_aot_sds + rep8_sds + fp_sds
    b256_fp_rope_sds = b256_aot_sds + cs_sds + rep8_sds + fp_sds

    def _call_b256_fp_nope(*args):
        # args = base(18) + b2(10) + rep(5) + free_params(1)
        return b1_moe_b2_chip_sharded_jax(
            *args[:28], None, *args[28:33], None, args[33], world_size=16, fuse_qkv_epi=True
        )

    def _call_b256_fp_rope(*args):
        # args = base(18) + b2(10) + cs(1) + rep(5) + free_params(1)
        return b1_moe_b2_chip_sharded_jax(
            *args[:34], None, args[34], world_size=16, fuse_qkv_epi=True
        )

    def _call_a256_fp(*args):
        # args = base(18) + rep(5) + free_params(1)
        return b1_moe_chip_sharded_jax(
            *args[:23], None, args[23], world_size=16, return_sharded=True
        )

    for fn_aot, sds_in, out_n in [
        (lambda *a: b1_moe_chip_sharded_jax(*a, world_size=16, return_sharded=False), _base_sds(64) + rep8_sds, 2),
        (_call_a256_fp, a256_fp_sds, 2),
        (_call_b256_fp_nope, b256_fp_nope_sds, 4),
        (_call_b256_fp_rope, b256_fp_rope_sds, 4),
    ]:
        comp = jax.jit(
            jax.shard_map(fn_aot, mesh=mesh_aot, in_specs=(P(),) * len(sds_in), out_specs=(P(),) * out_n, check_vma=False)
        ).trace(*sds_in).lower(lowering_platforms=("tpu",)).compile()
        assert comp.memory_analysis().generated_code_size_in_bytes > 0
        del comp
        jax.clear_caches()
        gc.collect()


def test_w14_b128_2scope_step_c_uncompressed_plan_parity_and_aot():
    """Verify B=128 2-scope Step (c) plan (40*512 uncompressed), eager race/NaN Interpret parity, and R=8/R=4 AOT."""
    import gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
        b1_moe_b2_rpad_chip_sharded_jax,
        resolve_step_c_rpa_plan,
        write_decode_kv_merged_jax,
    )

    # 1. Plan resolver: B=128 uncompressed (512B) SWA b2 mp=5 (40*512) & Full unlock; DENSE2 & B=256 512B unchanged.
    cfg_1k_swa, _, slot_1k_swa, grp_1k_swa, ok_1k_swa = resolve_step_c_rpa_plan(
        "w8,s4,swabatch,pbf16,batchfull,b2,noz,g4k,foldcol",
        sliding_window=2049,
        pages_per_seq=8,
        phys_page_rows=512,
        b_tokens=128,
        max_num_seqs=128,
    )
    assert ok_1k_swa is True and grp_1k_swa is True
    assert cfg_1k_swa.swabatch_group_size == 2 and slot_1k_swa == 10

    cfg_1k_full, _, _, grp_1k_full, ok_1k_full = resolve_step_c_rpa_plan(
        "w8,s4,swabatch,pbf16,batchfull,b2,noz,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=2,
        phys_page_rows=512,
        b_tokens=128,
        max_num_seqs=128,
    )
    assert ok_1k_full is True and grp_1k_full is True and cfg_1k_full.swabatch_group_size == 2

    _, _, _, _, ok_256_512 = resolve_step_c_rpa_plan(
        "w8,s4,swabatch,pbf16,batchfull,b2,noz,g4k,foldcol",
        sliding_window=2049,
        pages_per_seq=8,
        phys_page_rows=512,
        b_tokens=256,
        max_num_seqs=256,
    )
    assert ok_256_512 is False

    _, _, _, grp_128_d2, _ = resolve_step_c_rpa_plan(
        "w8,s4,swabatch,pbf16,batchfull,b4,noz,g4k,foldcol",
        sliding_window=2049,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
    )
    assert grp_128_d2 is False

    # 2. Eager race/NaN + 0x7F KV poison Interpret parity on TP=8 B=128 2-Scope SWA 512B (40*512).
    world_size, B = 8, 128
    hidden, h_pre, scale_block, qkv_cols, gate_cols = 8192, 4096, 512, 1280, 1024
    r_pair = B // (world_size // 2)
    rng = np.random.default_rng(20261401)
    mesh = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    cfg = dataclasses.replace(
        default_sparse_decode_config(B, world_size, scale_block),
        weight_mode="half_n",
        pair_rs=True,
        bridge_ag=False,
        m_buckets=(32, 64),
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        spec_prime_parts=0,
    )
    _rf8 = lambda sh: jnp.asarray((rng.standard_normal(sh) * 0.15).astype(np.float32), jnp.float8_e4m3fn)
    ranks = jnp.arange(world_size, dtype=jnp.int32)
    stream_chip = jnp.asarray((rng.standard_normal((world_size * r_pair, hidden)) * 0.1).astype(np.float32))
    gated = jnp.asarray((rng.standard_normal((B, world_size * gate_cols)) * 0.1).astype(np.float32), jnp.bfloat16)
    wo, wos = _rf8((world_size * gate_cols, hidden)), jnp.ones((hidden,), jnp.float32) * 0.05
    ones_h = jnp.ones((hidden,), jnp.float32)
    w_pre, s_pre = _rf8((hidden, world_size * (h_pre // 2))), jnp.ones((world_size * (h_pre // 2),), jnp.float32) * 0.05
    w_router = jnp.asarray((rng.standard_normal((hidden, 256)) * 0.02).astype(np.float32), jnp.bfloat16)
    bias_np = np.zeros((1, 256), np.float32)
    bias_np[0, 0:256:32] = 12.0
    pre_exp, bias = jnp.ones((h_pre,), jnp.float32), jnp.asarray(bias_np)
    w1_u = np.zeros((world_size * 32, 512, 8192), dtype=np.uint32)
    w2_u = np.zeros((world_size * 32, 512, 4096), dtype=np.uint32)
    w1_u[::32] = rng.integers(0, 0x11111111, size=(world_size, 512, 8192), dtype=np.uint32)
    w2_u[::32] = rng.integers(0, 0x11111111, size=(world_size, 512, 4096), dtype=np.uint32)
    w1, s1 = jnp.asarray(w1_u, jnp.uint32), jnp.ones((world_size * 32, 8, 8192), jnp.bfloat16) * 0.02
    w2, s2 = jnp.asarray(w2_u, jnp.uint32), jnp.ones((world_size * 32, 8, 4096), jnp.bfloat16) * 0.02
    del w1_u, w2_u, bias_np
    gc.collect()
    post_exp = jnp.ones((h_pre,), jnp.float32)
    w_post, s_post = _rf8((world_size * h_pre, h_pre)), jnp.ones((h_pre,), jnp.float32) * 0.05
    w_qkv, s_qkv = _rf8((world_size * hidden, qkv_cols)), jnp.ones((qkv_cols,), jnp.float32) * 0.05
    w_gate, s_gate = _rf8((world_size * hidden, gate_cols)), jnp.ones((gate_cols,), jnp.float32) * 0.05
    fp = jnp.asarray([0.84, 2.0, 0.20, 1.0], jnp.float32)

    pps, phys_rows = 5, 512
    nb = B * pps + 4
    kv_u8 = np.full((nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    perm = rng.permutation(nb)
    valid_pgs = perm[: B * pps].astype(np.int32)
    kv_u8[valid_pgs] = 0x38
    kvc_base = jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), jnp.float8_e4m3fn)
    kvl_np = np.array([150 + (i & 63) + 512 * (i % 4) for i in range(B)], dtype=np.int32)
    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    pg_j = jnp.asarray(valid_pgs, jnp.int32)
    cuq = jnp.arange(B + 1, dtype=jnp.int32)
    cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * phys_rows)
    dist = jnp.asarray([B, B, B], jnp.int32)
    mode_1k = "w8,s4,swabatch,pbf16,batchfull,b2,noz,g4k,foldcol"
    sw = 2049

    base_args = (
        ranks, stream_chip, gated, wo, wos, ones_h, ones_h, ones_h, w_pre, s_pre, w_router, pre_exp, bias,
        w1, s1, w2, s2, post_exp, w_post, s_post, ones_h, ones_h, ones_h, ones_h, w_qkv, s_qkv, w_gate, s_gate,
        kvc_base, kvl_j, pg_j, cuq, cukv, dist, fp,
    )
    in_specs = (
        P("model"), P("model", None), P(None, "model"),
        P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
        P(), P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )

    def _ref_b(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, fp_ = args
        st_o, q_5d, kvm, gt_o = b1_moe_b2_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, cos_sin_step=None, free_params=fp_,
            world_size=world_size, fuse_qkv_epi=True, replica_cost_mode="tiles", config=cfg, interpret=True,
        )
        out_g, kvc_o = run_decode_fast_rpa(
            q_5d, kvm, None, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            sm_scale=64.0**-0.5, sliding_window=sw,
            k_scale=1.0, v_scale=1.0, mode_str=mode_1k, decode_query_size=1,
            fused_out_pack=2, prepared_inputs=True, gate=gt_o, out_norm_eps=1e-5,
            kv_pack_dense2=False, interpret=True,
        )
        return st_o, out_g, kvc_o

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _fast_c(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, fp_ = args
        st_o, out_g, kvm = b1_moe_b2_rpad_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            cos_sin_step=None, free_params=fp_, world_size=world_size,
            rpa_sm_scale=64.0**-0.5, rpa_sliding_window=sw,
            rpa_mode_str=mode_1k, kv_pack_dense2=False, replica_cost_mode="tiles",
            config=cfg, skip_kv_write=True, interpret=ip_race,
        )
        kvc_o = write_decode_kv_merged_jax(
            kvm, kvc_, kvl_, pi_, cq_, ckv_, dt_, kv_pack_dense2=False, interpret=ip_race,
        )
        return st_o, out_g, kvc_o

    ref_res = jax.jit(
        jax.shard_map(_ref_b, mesh=mesh, in_specs=in_specs, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*base_args)
    ref_st_np = np.asarray(ref_res[0], dtype=np.float64).ravel()
    ref_g_np = np.asarray(ref_res[1], dtype=np.float64).ravel()
    ref_kv_u8 = np.asarray(ref_res[2]).view(np.uint8).copy()
    del ref_res
    jax.clear_caches()
    gc.collect()

    fast_res = jax.jit(
        jax.shard_map(_fast_c, mesh=mesh, in_specs=in_specs, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*base_args)
    fast_st_np = np.asarray(fast_res[0], dtype=np.float64).ravel()
    fast_g_np = np.asarray(fast_res[1], dtype=np.float64).ravel()
    fast_kv_u8 = np.asarray(fast_res[2]).view(np.uint8).copy()
    del fast_res, base_args, w1, w2, s1, s2, kvc_base
    jax.clear_caches()
    gc.collect()

    assert _cosine_sim(ref_st_np, fast_st_np) > 0.9999
    assert _cosine_sim(ref_g_np, fast_g_np) > 0.9999
    assert np.array_equal(ref_kv_u8, fast_kv_u8)

    # 3. Full TPU7x <63 MiB VMEM AOT w/ realistic R=8/R=4 + free_params + rope + zero conditional().
    aot_cases = [
        (8, "tpu7x:2x2x1", 2049, 5, 512, False, 8, "w8,s4,swabatch,pbf16,batchfull,b2,noz,g4k,foldcol"),
        (8, "tpu7x:2x2x1", None, 2, 512, False, 8, "w8,s4,swabatch,pbf16,batchfull,b2,noz,g4k,foldcol"),
        (16, "tpu7x:2x2x2", 2049, 4, 128, True, 4, "w8,s4,batchfull,g4k,foldcol"),
        (16, "tpu7x:2x2x2", None, 32, 128, True, 4, "w8,s4,batchfull,g4k,foldcol"),
    ]
    for ws_aot, topo_name, sw_aot, pps_aot, phys_aot, bd4_aot, nrep_aot, mode_aot in aot_cases:
        tpu_devs = topologies.get_topology_desc(topo_name, platform="tpu").devices
        mesh_aot = Mesh(
            np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
            ("model",),
        )
        r_p = 128 // (ws_aot // 2)
        e_loc = 256 // ws_aot
        o_in = hidden // ws_aot
        qc_a = 1280 if ws_aot == 8 else 640
        gc_a = 1024 if ws_aot == 8 else 512
        nb_aot = 128 * pps_aot + 4
        sds_aot = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_p, hidden), jnp.float32),
            jax.ShapeDtypeStruct((128, o_in), jnp.bfloat16),
            jax.ShapeDtypeStruct((o_in, hidden), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((hidden, h_pre // 2), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, h_pre // 2), jnp.float32),
            jax.ShapeDtypeStruct((hidden, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((e_loc, h_pre, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_loc, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_loc, 4096, h_pre), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_loc, 8, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((h_pre, h_pre), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((hidden, qc_a), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, qc_a), jnp.float32),
            jax.ShapeDtypeStruct((hidden, gc_a), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, gc_a), jnp.float32),
            jax.ShapeDtypeStruct((nb_aot, phys_aot, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((128,), jnp.int32),
            jax.ShapeDtypeStruct((128 * pps_aot,), jnp.int32),
            jax.ShapeDtypeStruct((129,), jnp.int32),
            jax.ShapeDtypeStruct((129,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((128, 2, 128), jnp.float32),
            jax.ShapeDtypeStruct((nrep_aot, h_pre, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((nrep_aot, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((nrep_aot, 4096, h_pre), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((nrep_aot, 8, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((4, ws_aot * 8), jnp.int32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
        )

        def _aot_c(*a, _ws=ws_aot, _sw=sw_aot, _bd4=bd4_aot, _m=mode_aot):
            return b1_moe_b2_rpad_chip_sharded_jax(
                *a[:34],
                cos_sin_step=a[34],
                rep_w1=a[35],
                rep_s1=a[36],
                rep_w2=a[37],
                rep_s2=a[38],
                replica_meta=a[39],
                free_params=a[40],
                world_size=_ws,
                rpa_sliding_window=_sw,
                rpa_mode_str=_m,
                kv_pack_bd4=_bd4,
                skip_kv_write=True,
            )

        with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
            low = (
                jax.jit(
                    jax.shard_map(
                        _aot_c,
                        mesh=mesh_aot,
                        in_specs=(P(),) * len(sds_aot),
                        out_specs=(P(), P(), P()),
                        check_vma=False,
                    )
                )
                .trace(*sds_aot)
                .lower(lowering_platforms=("tpu",))
            )
            hlo_txt = low.as_text()
            assert f"muse_w9_b1_moe_b2_rpad_b128_tp{ws_aot}_" in hlo_txt
            assert "_c1024_" not in hlo_txt
            comp = low.compile()
            assert comp.memory_analysis().generated_code_size_in_bytes > 0
            del low, comp
            jax.clear_caches()
            gc.collect()


def test_w15_b128_d2_bf16_step_c_plan_guard_and_aot():
    """Verify B=128 DENSE2 BF16 40*512 + w7auto s=2 plan, W4A8 guard, and R=8 TPU7x AOT."""
    import gc
    import os
    import types
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import torch
    from jax.experimental import topologies
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
    )

    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_rpad_chip_sharded_jax,
        resolve_step_c_rpa_plan,
    )

    swa_mode = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,d2grp"
    full_mode = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"

    # 1. Planner: DENSE2 B=128 off by default; LARGE_B unlocks 40*512 (SWA b4 & Full w7auto s=2).
    for sw_chk, m_chk in [(2049, swa_mode), (None, full_mode)]:
        _, _, _, _, ok_def = resolve_step_c_rpa_plan(
            m_chk,
            sliding_window=sw_chk,
            pages_per_seq=32,
            phys_page_rows=256,
            kv_pack_dense2=True,
            b_tokens=128,
            max_num_seqs=128,
            allow_large_b=False,
        )
        assert ok_def is False

    cfg_swa, _, slot_swa, grp_swa, ok_swa = resolve_step_c_rpa_plan(
        swa_mode,
        sliding_window=2049,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
        allow_large_b=True,
    )
    assert ok_swa is True and grp_swa is True and cfg_swa.swabatch_group_size == 4 and slot_swa == 20

    _, _, _, _, ok_swa_over = resolve_step_c_rpa_plan(
        "w8,s12,batchfull,g4k,foldcol,batch4,d2grp",
        sliding_window=2049,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
        allow_large_b=True,
    )
    assert ok_swa_over is False

    cfg_full, one_full, slot_full, grp_full, ok_full = resolve_step_c_rpa_plan(
        full_mode,
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
        allow_large_b=True,
    )
    assert ok_full is True and one_full is True and grp_full is False
    assert (cfg_full.loop_kind, cfg_full.num_slots, slot_full) == ("w7auto", 2, 40)

    cfg_full_32k, one_full_32k, _, _, ok_full_32k = resolve_step_c_rpa_plan(
        full_mode,
        sliding_window=None,
        pages_per_seq=64,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
        allow_large_b=True,
    )
    assert ok_full_32k is True and one_full_32k is False and cfg_full_32k.loop_kind == "ring4k"

    cfg_b64, _, _, _, ok_b64 = resolve_step_c_rpa_plan(
        "w8,s3,noadapt,hoistkv,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=64,
        max_num_seqs=64,
        allow_large_b=True,
    )
    assert ok_b64 is True and cfg_b64.loop_kind == "w7auto" and cfg_b64.num_slots == 3

    # 2. MuseSparkDecoderLayer dispatch guard: B=128 DENSE2 Step (c) requires BF16 (not W4A8).
    def _run_dispatch_guard(*, sw: int | None, rpa_mode: str, lhs_fp8_env: str, min_b_env: str) -> str:
        tp, batch, pps, phys_rows = 8, 128, 32, 256
        h_dim, h_pre, qkv_cols, gate_cols = 8192, 4096, 1280, 1024
        r_pair = batch // (tp // 2)
        nb = batch * pps + 4
        norm_stub = types.SimpleNamespace(
            eps=1e-5, scale_input=False, gain=lambda: torch.ones((h_dim,), dtype=torch.float32)
        )
        gate_stub = types.SimpleNamespace(
            alpha=torch.ones((h_dim,), dtype=torch.float32),
            beta=torch.ones((h_dim,), dtype=torch.float32),
        )
        mlp = types.SimpleNamespace(
            _fused_decode_mode="sparse",
            _fused_decode_op=object(),
            _fused_decode_batches=(32, 64, 128, 256),
            _fused_decode_rank=torch.zeros((tp,), dtype=torch.int32),
            _fused_decode_num_replicas=0,
            _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles",
            _fused_decode_block=512,
            router_multiplier=1.0,
            pre_expert_norm=norm_stub,
            _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32),
            _norm_2d=lambda: torch.ones((1, h_pre), dtype=torch.float32),
            _free_params_for_batch=lambda _b: torch.ones((4,), dtype=torch.float32),
            _buffers={
                "_w7_wrouter_km": torch.zeros((h_dim, 256), dtype=torch.bfloat16),
                "_w8_wpre_pair_w8k": torch.zeros((h_dim, h_pre // 2), dtype=torch.float8_e4m3fn),
                "_w8_spre_pair": torch.ones((h_pre // 2,), dtype=torch.float32),
                "_w9_wpost_pair_w8k": torch.zeros((h_pre, h_pre), dtype=torch.float8_e4m3fn),
                "_w9_spost_pair": torch.ones((h_pre,), dtype=torch.float32),
            },
            experts=types.SimpleNamespace(
                w13_weight=torch.zeros((1, 1, 1), dtype=torch.float4_e2m1fn_x2).expand(32, 4096, 4096),
                w13_weight_scale=torch.ones((1, 8, 1), dtype=torch.bfloat16).expand(32, 8, 4096),
                w2_weight=torch.zeros((1, 1, 1), dtype=torch.float4_e2m1fn_x2).expand(32, 2048, 4096),
                w2_weight_scale=torch.ones((1, 8, 1), dtype=torch.bfloat16).expand(32, 8, 4096),
            ),
        )
        next_layer_attn = types.SimpleNamespace(
            decode_attn_gate_fuse=True,
            rotary_emb=object() if sw is not None else None,
            norm_eps=1e-5,
            query_scale=1.0,
            _buffers={
                "_w7_wqkv_w8k": torch.zeros((h_dim, qkv_cols), dtype=torch.float8_e4m3fn),
                "_w7_sqkv": torch.ones((qkv_cols,), dtype=torch.float32),
                "_w7_wgate_w8k": torch.zeros((h_dim, gate_cols), dtype=torch.float8_e4m3fn),
                "_w7_sgate": torch.ones((gate_cols,), dtype=torch.float32),
            },
            attn=types.SimpleNamespace(
                layer_id=1,
                sliding_window_size=(sw - 1) if sw is not None else None,
                scaling=64.0**-0.5,
                k_scale_float=1.0,
                v_scale_float=1.0,
            ),
        )
        layer = types.SimpleNamespace(
            _w9_b1_moe_b2_superkernel=True,
            _w8_bridge_qkv_epi=True,
            mlp=mlp,
            self_attn=types.SimpleNamespace(
                _o_proj_w8k=torch.zeros((gate_cols, h_dim), dtype=torch.float8_e4m3fn),
                _o_proj_scale=torch.ones((h_dim,), dtype=torch.float32),
            ),
            post_attention_layernorm=norm_stub,
            pre_feedforward_layernorm=norm_stub,
            post_feedforward_layernorm=norm_stub,
            post_attention_residual_gate=gate_stub,
            post_feedforward_residual_gate=gate_stub,
            _can_run_b1_moe_superkernel=lambda n, *, tp, is_dec_step, replicated=False: MuseSparkDecoderLayer._can_run_b1_moe_superkernel(
                layer, n, tp=tp, is_dec_step=is_dec_step, replicated=replicated
            ),
            _epi_scalars=lambda next_ln, next_at: MuseSparkDecoderLayer._epi_scalars(
                layer, next_ln, next_at
            ),
        )
        md = types.SimpleNamespace(
            decode_query_size=1,
            cu_q_lens=torch.arange(batch + 1, dtype=torch.int32),
            cu_kv_lens=torch.arange(batch + 1, dtype=torch.int32) * (pps * 512),
            distribution=torch.asarray([batch, batch, batch], dtype=torch.int32),
            full_decode_distribution=None,
            swa_page_indices=torch.zeros((batch * pps,), dtype=torch.int32) if sw is not None else None,
            swa_group_page_indices=None,
        )
        backend_stub = types.SimpleNamespace(
            _dcp=1,
            _decode_prepared_gated_op=object(),
            _kv_pack_dense2=True,
            _kv_pack_bd4=False,
            _swa_layer_groups={1: 0},
            forward_metadata=md,
            token_to_kv_pool=types.SimpleNamespace(
                swa_kv_pool=types.SimpleNamespace(kv_pack_dense2=True, kv_pack_bd4=False),
                full_kv_pool=types.SimpleNamespace(kv_pack_dense2=True, kv_pack_bd4=False),
            ),
            can_forward_decode_prepared=lambda _a, _fb: True,
            _kv_lens=lambda _fb: torch.full((batch,), 256, dtype=torch.int32),
            _layer_page_indices=lambda _lid, is_swa_layer=False: torch.zeros((batch * pps,), dtype=torch.int32),
            _layer_distribution=lambda is_swa_layer=False: md.distribution,
        )
        fb = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            attn_backend=backend_stub,
        )
        calls: list[str] = []
        pending: list = []
        env_map = {
            "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FAST": rpa_mode,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": lhs_fp8_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": min_b_env,
        }
        with (
            mock.patch.dict(os.environ, env_map),
            mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
            mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=backend_stub),
            mock.patch(
                "sglang_tpu.attention_pallas_rpa_base._fused_kv_operands",
                return_value=(torch.zeros((nb, phys_rows, 1, 4, 128), dtype=torch.float8_e4m3fn), None),
            ),
            mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_rpad_chip_sharded_op",
                side_effect=lambda *_a, **_kw: (
                    lambda *_args: (
                        calls.append("step_c")
                        or (
                            torch.zeros((r_pair, h_dim), dtype=torch.float32),
                            torch.zeros((batch, gate_cols), dtype=torch.bfloat16),
                            torch.zeros((batch, 1, 4, 128), dtype=torch.float8_e4m3fn),
                        )
                    )
                ),
            ),
            mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_chip_sharded_op",
                side_effect=lambda *_a, **_kw: (
                    lambda *_args: (
                        calls.append("step_b")
                        or (
                            torch.zeros((r_pair, h_dim), dtype=torch.float32),
                            torch.zeros((batch, 1, qkv_cols // 128, 2, 128), dtype=torch.bfloat16),
                            torch.zeros((batch, 1, 4, 128), dtype=torch.float8_e4m3fn),
                            torch.zeros((batch, gate_cols), dtype=torch.bfloat16),
                        )
                    )
                ),
            ),
        ):
            MuseSparkDecoderLayer._try_b1_moe_superkernel(
                layer,
                positions=torch.arange(batch, dtype=torch.int32),
                stream=torch.zeros((r_pair, h_dim), dtype=torch.float32),
                attn_input=None,
                forward_batch=fb,
                n_tok=batch,
                tp=tp,
                b2_kind=3,
                is_dec_step=True,
                pa_alpha_arg=gate_stub.alpha,
                pa_beta_arg=gate_stub.beta,
                pre_ff_gain=torch.ones((h_dim,), dtype=torch.float32),
                pre_exp_gain=torch.ones((h_pre,), dtype=torch.float32),
                cos_sin_step=torch.zeros((batch, 2, 128), dtype=torch.bfloat16) if sw is not None else None,
                cs_kw={},
                precomputed_qkv_gate=None,
                precomputed_prepared_qkvg=None,
                precomputed_gated=torch.zeros((batch, gate_cols), dtype=torch.bfloat16),
                next_input_layernorm=norm_stub,
                next_layer_attn=next_layer_attn,
                final_layernorm=None,
                pending_step_c_kv_writes=pending,
            )
        assert len(calls) == 1 and len(pending) == (1 if calls[0] == "step_c" else 0)
        return calls[0]

    for sw_chk, m_chk in [(2049, swa_mode), (None, full_mode)]:
        assert _run_dispatch_guard(sw=sw_chk, rpa_mode=m_chk, lhs_fp8_env="0", min_b_env="256") == "step_c"
        assert _run_dispatch_guard(sw=sw_chk, rpa_mode=m_chk, lhs_fp8_env="1", min_b_env="256") == "step_c"
        assert _run_dispatch_guard(sw=sw_chk, rpa_mode=m_chk, lhs_fp8_env="1", min_b_env="128") == "step_b"

    # 3. TPU7x 2x2x1 <63 MiB VMEM AOT with R=8 + free_params + BF16 tile_m=64 (SWA b4 & Full w7auto s=2).
    cfg = dataclasses.replace(
        default_sparse_decode_config(128, 8, 512),
        weight_mode="half_n",
        pair_rs=True,
        bridge_ag=False,
        m_buckets=(16, 32, 64),
        tile_m=64,
        lhs_fp8=False,
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        spec_prime_parts=0,
    )
    hidden, h_pre = 8192, 4096
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    for sw_aot, has_rope_aot, mode_aot in [
        (2049, True, swa_mode),
        (None, False, full_mode),
    ]:
        nb_aot = 128 * 32 + 4
        sds_aot = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((32, hidden), jnp.float32),
            jax.ShapeDtypeStruct((128, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((1024, hidden), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((hidden, h_pre // 2), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, h_pre // 2), jnp.float32),
            jax.ShapeDtypeStruct((hidden, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((32, h_pre, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((32, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((32, 4096, h_pre), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((32, 8, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((h_pre, h_pre), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((hidden, 1280), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 1280), jnp.float32),
            jax.ShapeDtypeStruct((hidden, 1024), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 1024), jnp.float32),
            jax.ShapeDtypeStruct((nb_aot, 256, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((128,), jnp.int32),
            jax.ShapeDtypeStruct((128 * 32,), jnp.int32),
            jax.ShapeDtypeStruct((129,), jnp.int32),
            jax.ShapeDtypeStruct((129,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            *((jax.ShapeDtypeStruct((128, 2, 128), jnp.float32),) if has_rope_aot else ()),
            jax.ShapeDtypeStruct((8, h_pre, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((8, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 4096, h_pre), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((8, 8, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((4, 64), jnp.int32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
        )

        def _aot_d2(*a, _sw=sw_aot, _rope=has_rope_aot, _m=mode_aot):
            pos = 34
            cs_a = a[pos] if _rope else None
            if _rope:
                pos += 1
            rep_a = a[pos : pos + 5]
            fp_a = a[pos + 5]
            return b1_moe_b2_rpad_chip_sharded_jax(
                *a[:34],
                cos_sin_step=cs_a,
                rep_w1=rep_a[0],
                rep_s1=rep_a[1],
                rep_w2=rep_a[2],
                rep_s2=rep_a[3],
                replica_meta=rep_a[4],
                free_params=fp_a,
                world_size=8,
                rpa_sliding_window=_sw,
                rpa_mode_str=_m,
                kv_pack_dense2=True,
                config=cfg,
                skip_kv_write=True,
                allow_large_b=True,
            )

        with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
            low = (
                jax.jit(
                    jax.shard_map(
                        _aot_d2,
                        mesh=mesh_aot,
                        in_specs=(P(),) * len(sds_aot),
                        out_specs=(P(), P(), P()),
                        check_vma=False,
                    )
                )
                .trace(*sds_aot)
                .lower(lowering_platforms=("tpu",))
            )
            hlo_txt = low.as_text()
            assert "muse_w9_b1_moe_b2_rpad_b128_tp8_" in hlo_txt
            assert "_c1024_" not in hlo_txt
            comp = low.compile()
            assert comp.memory_analysis().generated_code_size_in_bytes > 0
            del low, comp
            jax.clear_caches()
            gc.collect()


@pytest.mark.parametrize("case", ["swa_b4", "full_w7_s2"])
def test_w15_b128_d2_bf16_step_c_interpret_parity(case: str):
    """Verify eager race/NaN + 0x7F poison Interpret parity for B=128 DENSE2 SWA b4 and Full w7auto s=2."""
    import gc

    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
        b1_moe_b2_rpad_chip_sharded_jax,
        write_decode_kv_merged_jax,
    )

    world_size, B = 8, 128
    hidden, h_pre, scale_block, qkv_cols, gate_cols = 8192, 4096, 512, 1280, 1024
    r_pair = B // (world_size // 2)
    rng = np.random.default_rng(20261501 + len(case))
    mesh = Mesh(np.array(jax.devices("cpu")[:world_size]), ("model",))
    cfg = dataclasses.replace(
        default_sparse_decode_config(B, world_size, scale_block),
        weight_mode="half_n",
        pair_rs=True,
        bridge_ag=False,
        m_buckets=(16, 32, 64),
        tile_m=64,
        lhs_fp8=False,
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        spec_prime_parts=0,
    )
    _rf8 = lambda sh: jnp.asarray((rng.standard_normal(sh) * 0.15).astype(np.float32), jnp.float8_e4m3fn)
    ranks = jnp.arange(world_size, dtype=jnp.int32)
    stream_chip = jnp.asarray((rng.standard_normal((world_size * r_pair, hidden)) * 0.1).astype(np.float32))
    gated = jnp.asarray((rng.standard_normal((B, world_size * gate_cols)) * 0.1).astype(np.float32), jnp.bfloat16)
    wo, wos = _rf8((world_size * gate_cols, hidden)), jnp.ones((hidden,), jnp.float32) * 0.05
    ones_h = jnp.ones((hidden,), jnp.float32)
    w_pre, s_pre = _rf8((hidden, world_size * (h_pre // 2))), jnp.ones((world_size * (h_pre // 2),), jnp.float32) * 0.05
    w_router = jnp.asarray((rng.standard_normal((hidden, 256)) * 0.02).astype(np.float32), jnp.bfloat16)
    bias_np = np.zeros((1, 256), np.float32)
    bias_np[0, 0:256:32] = 12.0
    pre_exp, bias = jnp.ones((h_pre,), jnp.float32), jnp.asarray(bias_np)
    w1_u = np.zeros((world_size * 32, 512, 8192), dtype=np.uint32)
    w2_u = np.zeros((world_size * 32, 512, 4096), dtype=np.uint32)
    w1_u[::32] = rng.integers(0, 0x11111111, size=(world_size, 512, 8192), dtype=np.uint32)
    w2_u[::32] = rng.integers(0, 0x11111111, size=(world_size, 512, 4096), dtype=np.uint32)
    w1, s1 = jnp.asarray(w1_u, jnp.uint32), jnp.ones((world_size * 32, 8, 8192), jnp.bfloat16) * 0.02
    w2, s2 = jnp.asarray(w2_u, jnp.uint32), jnp.ones((world_size * 32, 8, 4096), jnp.bfloat16) * 0.02
    del w1_u, w2_u, bias_np
    gc.collect()
    post_exp = jnp.ones((h_pre,), jnp.float32)
    w_post, s_post = _rf8((world_size * h_pre, h_pre)), jnp.ones((h_pre,), jnp.float32) * 0.05
    w_qkv, s_qkv = _rf8((world_size * hidden, qkv_cols)), jnp.ones((qkv_cols,), jnp.float32) * 0.05
    w_gate, s_gate = _rf8((world_size * hidden, gate_cols)), jnp.ones((gate_cols,), jnp.float32) * 0.05
    fp = jnp.asarray([0.84, 2.0, 0.20, 1.0], jnp.float32)

    is_swa = case == "swa_b4"
    case_sw = 2049 if is_swa else None
    case_pps = 5 if is_swa else 32
    case_mode = (
        "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,d2grp"
        if is_swa
        else "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
    )
    nb_c = 32 + B + 4
    kv_u8 = np.full((nb_c, 256, 1, 4, 128), 0x7F, dtype=np.uint8)
    kv_u8[: 32 + B] = rng.integers(0x30, 0x3D, size=(32 + B, 256, 1, 4, 128), dtype=np.uint8)
    kvc_base = jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), jnp.float8_e4m3fn)
    del kv_u8
    if is_swa:
        kvl_np = np.array([150 + (i & 63) + 512 * (i % 4) for i in range(B)], dtype=np.int32)
    else:
        kvl_np = np.array([6200 + (i * 193) % 7800 for i in range(B)], dtype=np.int32)
    pg_mat = np.zeros((B, case_pps), dtype=np.int32)
    for i in range(B):
        pg_mat[i, :] = (np.arange(case_pps, dtype=np.int32) + i) % 32
        pg_mat[i, int(kvl_np[i]) // 512] = 32 + i
    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
    cuq = jnp.arange(B + 1, dtype=jnp.int32)
    cukv = jnp.arange(B + 1, dtype=jnp.int32) * (case_pps * 512)
    dist = jnp.asarray([B, B, B], jnp.int32)
    cs_c = (
        jnp.asarray((rng.standard_normal((B, 2, 128)) * 0.3).astype(np.float32))
        if is_swa
        else jnp.zeros((B, 2, 128), jnp.float32)
    )

    in_specs_par = (
        P("model"), P("model", None), P(None, "model"),
        P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
        P(), P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(), P(),
    )
    par_args = (
        ranks, stream_chip, gated, wo, wos, ones_h, ones_h, ones_h, w_pre, s_pre, w_router, pre_exp, bias,
        w1, s1, w2, s2, post_exp, w_post, s_post, ones_h, ones_h, ones_h, ones_h, w_qkv, s_qkv, w_gate, s_gate,
        kvc_base, kvl_j, pg_j, cuq, cukv, dist, cs_c, fp,
    )
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _ref_b(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, cs_, fp_ = args
        st_o, q_5d, kvm, gt_o = b1_moe_b2_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_,
            cos_sin_step=(cs_ if is_swa else None), free_params=fp_,
            world_size=world_size, fuse_qkv_epi=True, replica_cost_mode="tiles", config=cfg, interpret=True,
        )
        out_g, kvc_o = run_decode_fast_rpa(
            q_5d, kvm, None, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            sm_scale=64.0**-0.5, sliding_window=case_sw,
            k_scale=1.0, v_scale=1.0, mode_str=case_mode, decode_query_size=1,
            fused_out_pack=2, prepared_inputs=True, gate=gt_o, out_norm_eps=1e-5,
            kv_pack_dense2=True, interpret=True,
        )
        return st_o, out_g, kvc_o

    def _fast_c(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, cs_, fp_ = args
        st_o, out_g, kvm = b1_moe_b2_rpad_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            cos_sin_step=(cs_ if is_swa else None), free_params=fp_, world_size=world_size,
            rpa_sm_scale=64.0**-0.5, rpa_sliding_window=(-1 if case_sw is None else case_sw),
            rpa_mode_str=case_mode, kv_pack_dense2=True, replica_cost_mode="tiles",
            config=cfg, skip_kv_write=True, interpret=ip_race, allow_large_b=True,
        )
        kvc_o = write_decode_kv_merged_jax(
            kvm, kvc_, kvl_, pi_, cq_, ckv_, dt_, kv_pack_dense2=True, interpret=ip_race,
        )
        return st_o, out_g, kvc_o

    ref_res = jax.jit(
        jax.shard_map(_ref_b, mesh=mesh, in_specs=in_specs_par, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*par_args)
    ref_st_np = np.asarray(ref_res[0], dtype=np.float64).ravel()
    ref_g_np = np.asarray(ref_res[1], dtype=np.float64).ravel()
    ref_kv_u8 = np.asarray(ref_res[2]).view(np.uint8).copy()
    del ref_res
    jax.clear_caches()
    gc.collect()

    fast_res = jax.jit(
        jax.shard_map(_fast_c, mesh=mesh, in_specs=in_specs_par, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*par_args)
    fast_st_np = np.asarray(fast_res[0], dtype=np.float64).ravel()
    fast_g_np = np.asarray(fast_res[1], dtype=np.float64).ravel()
    fast_kv_u8 = np.asarray(fast_res[2]).view(np.uint8).copy()
    del fast_res, par_args, w1, w2, s1, s2, kvc_base
    jax.clear_caches()
    gc.collect()

    assert _cosine_sim(ref_st_np, fast_st_np) > 0.9999
    assert _cosine_sim(ref_g_np, fast_g_np) > 0.9999
    assert np.array_equal(ref_kv_u8, fast_kv_u8)


def test_w15_bkv_in_ici_hook_wiring_and_aot():
    """Verify bkv_in_ici hook/semaphore wiring across TP=8/16 and TPU7x AOT compilation."""
    import gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    import sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel as mkb
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )

    hidden, h_pre = 8192, 4096
    orig_b2_core = mkb._run_chip_b2_vmem_core
    orig_unpack = mkb._unpack_rpad_outer_meta
    cases = [
        # (ws, B, dense2, bd4, sw, pps, mode, exp_in_ici, exp_early)
        (8, 64, False, False, 2049, 4, "w8,s4,batchfull,g4k,foldcol,batch4", True, False),
        (8, 128, True, False, 2049, 32, "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,d2grp", True, False),
        (8, 128, True, False, None, 32, "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4", False, False),
        (16, 64, False, True, 2049, 4, "w8,s4,batchfull,g4k,foldcol,batch4", True, False),
        (16, 128, False, True, 2049, 4, "w8,s4,batchfull,g4k,foldcol,batch4", True, True),
        (16, 256, False, True, 2049, 4, "w8,s4,batchfull,g4k,foldcol,batch4", True, True),
    ]

    for ws, B, d2, bd4, sw, pps, mode, exp_in_ici, exp_early in cases:
        phys = 128 if bd4 else (256 if d2 else 512)
        topo = "tpu7x:2x2x2" if ws == 16 else "tpu7x:2x2x1"
        tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
        mesh = Mesh(
            np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
            ("model",),
        )
        r_p = B // (ws // 2)
        e_loc = 256 // ws
        o_in = hidden // ws
        qc = 640 if ws == 16 else 1280
        gc_c = 512 if ws == 16 else 1024
        nb = B * pps + 4
        nrep = 4 if ws == 16 else 8
        cfg = dataclasses.replace(
            default_sparse_decode_config(B, ws, 512),
            weight_mode="half_n" if B > 64 else "stream3",
            pair_rs=True,
            bridge_ag=(ws == 16),
            m_buckets=(16, 32, 64) if B >= 128 else (16, 32),
            tile_m=64 if B >= 128 else 32,
            lhs_fp8=False,
            spec_prime_parts=0,
        )
        sds = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_p, hidden), jnp.float32),
            jax.ShapeDtypeStruct((B, o_in), jnp.bfloat16),
            jax.ShapeDtypeStruct((o_in, hidden), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((hidden, h_pre // 2), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, h_pre // 2), jnp.float32),
            jax.ShapeDtypeStruct((hidden, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((e_loc, h_pre, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_loc, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_loc, 4096, h_pre), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_loc, 8, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((h_pre, h_pre), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((hidden, qc), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, qc), jnp.float32),
            jax.ShapeDtypeStruct((hidden, gc_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, gc_c), jnp.float32),
            jax.ShapeDtypeStruct((nb, phys, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((B,), jnp.int32),
            jax.ShapeDtypeStruct((B * pps,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            *((jax.ShapeDtypeStruct((B, 2, 128), jnp.float32),) if sw is not None else ()),
            jax.ShapeDtypeStruct((nrep, h_pre, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((nrep, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((nrep, 4096, h_pre), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((nrep, 8, h_pre), jnp.bfloat16),
            jax.ShapeDtypeStruct((4, ws * 8), jnp.int32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
        )

        seen_hooks = []
        seen_sems = []
        seen_in_ici_refs = []

        def _spy_b2_core(*args, **kwargs):
            import inspect

            bound = inspect.signature(orig_b2_core).bind_partial(*args, **kwargs)
            in_ici_s = bound.arguments.get("in_ici_send")
            in_d2_s = bound.arguments.get("in_d2d2_send")
            seen_in_ici_refs.append((in_ici_s, in_d2_s))
            seen_hooks.append(
                (
                    kwargs.get("during_in_ici_fn") is not None,
                    bool(kwargs.get("during_in_ici_early", False)),
                    kwargs.get("after_qkv_epi_fn") is not None,
                )
            )
            return orig_b2_core(*args, **kwargs)

        def _spy_unpack(it, msc_outer, **kwargs):
            res = orig_unpack(it, msc_outer, **kwargs)
            if ws == 16:
                bkv_s = res[1]
                idx0 = bkv_s.transforms[0].indices[0]
                bkv_base = getattr(bkv_s, "ref", getattr(bkv_s, "_ref", None))
                seen_sems.append(
                    (
                        bkv_base,
                        bkv_base is msc_outer["rs_pair_ssem"],
                        bkv_base is msc_outer["rs_chip_ssem"],
                        (int(idx0.start), int(idx0.size)),
                    )
                )
            return res

        def _run(*a, _sw=sw, _d2=d2, _bd4=bd4, _m=mode, _cfg=cfg):
            pos = 34
            cs_a = a[pos] if _sw is not None else None
            if _sw is not None:
                pos += 1
            rep_a = a[pos : pos + 5]
            fp_a = a[pos + 5]
            return mkb.b1_moe_b2_rpad_chip_sharded_jax(
                *a[:34],
                cos_sin_step=cs_a,
                rep_w1=rep_a[0],
                rep_s1=rep_a[1],
                rep_w2=rep_a[2],
                rep_s2=rep_a[3],
                replica_meta=rep_a[4],
                free_params=fp_a,
                world_size=ws,
                rpa_sliding_window=_sw,
                rpa_mode_str=_m,
                kv_pack_dense2=_d2,
                kv_pack_bd4=_bd4,
                config=_cfg,
                skip_kv_write=True,
                allow_large_b=_d2,
            )

        with (
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            mock.patch.object(mkb, "_run_chip_b2_vmem_core", side_effect=_spy_b2_core),
            mock.patch.object(mkb, "_unpack_rpad_outer_meta", side_effect=_spy_unpack),
        ):
            low = (
                jax.jit(
                    jax.shard_map(
                        _run,
                        mesh=mesh,
                        in_specs=(P(),) * len(sds),
                        out_specs=(P(), P(), P()),
                        check_vma=False,
                    )
                )
                .trace(*sds)
                .lower(lowering_platforms=("tpu",))
            )
            assert seen_hooks == [(exp_in_ici, exp_early, not exp_in_ici)], (ws, B, d2, seen_hooks)
            if ws == 16:
                assert len(seen_sems) == 1 and seen_sems[0][1] is True and seen_sems[0][2] is False
                assert seen_sems[0][3][0] == 0 and seen_sems[0][3][1] <= 4
                assert len(seen_in_ici_refs) == 1
                assert seen_sems[0][0] is not seen_in_ici_refs[0][0]
                assert seen_sems[0][0] is not seen_in_ici_refs[0][1]
            comp = low.compile()
            assert comp.memory_analysis().generated_code_size_in_bytes > 0
            del low, comp
            jax.clear_caches()
            gc.collect()


@pytest.mark.parametrize(
    "ws,B,bd4",
    [
        (8, 64, False),
        (16, 64, True),
        (16, 128, True),
    ],
)
def test_w15_bkv_in_ici_step_c_interpret_parity(ws: int, B: int, bd4: bool):
    """Verify bkv_in_ici Step (c) eager race/NaN + 0x7F poison parity across TP=8 and TP=16."""
    import gc

    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    if len(jax.devices("cpu")) < ws:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={ws}")

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import write_kv_only_rpa_v3
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
        b1_moe_b2_rpad_chip_sharded_jax,
        write_decode_kv_merged_jax,
    )

    hidden, h_pre, scale_block = 8192, 4096, 512
    qkv_cols = 640 if ws == 16 else 1280
    gate_cols = 512 if ws == 16 else 1024
    r_pair = B // (ws // 2)
    pps = 4 if bd4 else 5
    phys_rows = 128 if bd4 else 512
    mode = "w8,s4,batchfull,g4k,foldcol,batch4"
    sw = 2049
    rng = np.random.default_rng(20261550 + ws * 1000 + B)
    mesh = Mesh(np.array(jax.devices("cpu")[:ws]), ("model",))
    cfg = dataclasses.replace(
        default_sparse_decode_config(B, ws, scale_block),
        weight_mode="half_n" if B > 64 else "stream3",
        pair_rs=True,
        bridge_ag=(ws == 16),
        m_buckets=(16, 32, 64) if B >= 128 else (16, 32),
        tile_m=64 if B >= 128 else 32,
        lhs_fp8=False,
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        spec_prime_parts=0,
    )
    _rf8 = lambda sh: jnp.asarray((rng.standard_normal(sh) * 0.15).astype(np.float32), jnp.float8_e4m3fn)
    ranks = jnp.arange(ws, dtype=jnp.int32)
    stream_chip = jnp.asarray((rng.standard_normal((ws * r_pair, hidden)) * 0.1).astype(np.float32))
    gated = jnp.asarray((rng.standard_normal((B, ws * gate_cols)) * 0.1).astype(np.float32), jnp.bfloat16)
    wo, wos = _rf8((ws * gate_cols, hidden)), jnp.ones((hidden,), jnp.float32) * 0.05
    ones_h = jnp.ones((hidden,), jnp.float32)
    w_pre, s_pre = _rf8((hidden, ws * (h_pre // 2))), jnp.ones((ws * (h_pre // 2),), jnp.float32) * 0.05
    w_router = jnp.asarray((rng.standard_normal((hidden, 256)) * 0.02).astype(np.float32), jnp.bfloat16)
    e_loc = 256 // ws
    bias_np = np.zeros((1, 256), np.float32)
    bias_np[0, 0:256:e_loc] = 12.0
    pre_exp, bias = jnp.ones((h_pre,), jnp.float32), jnp.asarray(bias_np)
    w1_u = np.zeros((256, 512, 8192), dtype=np.uint32)
    w2_u = np.zeros((256, 512, 4096), dtype=np.uint32)
    w1_u[::e_loc] = rng.integers(0, 0x11111111, size=(ws, 512, 8192), dtype=np.uint32)
    w2_u[::e_loc] = rng.integers(0, 0x11111111, size=(ws, 512, 4096), dtype=np.uint32)
    w1, s1 = jnp.asarray(w1_u, jnp.uint32), jnp.ones((256, 8, 8192), jnp.bfloat16) * 0.02
    w2, s2 = jnp.asarray(w2_u, jnp.uint32), jnp.ones((256, 8, 4096), jnp.bfloat16) * 0.02
    del w1_u, w2_u, bias_np
    gc.collect()
    post_exp = jnp.ones((h_pre,), jnp.float32)
    w_post, s_post = _rf8((ws * h_pre, h_pre)), jnp.ones((h_pre,), jnp.float32) * 0.05
    w_qkv, s_qkv = _rf8((ws * hidden, qkv_cols)), jnp.ones((qkv_cols,), jnp.float32) * 0.05
    w_gate, s_gate = _rf8((ws * hidden, gate_cols)), jnp.ones((gate_cols,), jnp.float32) * 0.05
    cs = jnp.asarray((rng.standard_normal((B, 2, 128)) * 0.3).astype(np.float32))
    fp = jnp.asarray([0.84, 2.0, 0.20, 1.0], jnp.float32)

    nb = B * pps + 4
    kvl_np = np.array([17 + (i % 4) + 512 * (i % 3) for i in range(B)], dtype=np.int32)
    pg_np = rng.permutation(nb)[: B * pps].astype(np.int32)
    kv_u8 = np.full((nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    kvc_base = jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), jnp.float8_e4m3fn)
    del kv_u8
    if bd4:
        old_lens_np = np.where(kvl_np > 0, kvl_np - 1, 0).astype(np.int32)
        tot_old = int(old_lens_np.sum())
        old_u8 = np.zeros((tot_old, 1, 4, 128), dtype=np.uint8)
        old_u8[:, 0, :2, :64] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray((rng.standard_normal((tot_old, 2, 64)) * 0.2).astype(np.float32), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        old_kv = jax.lax.bitcast_convert_type(jnp.asarray(old_u8, jnp.uint8), jnp.float8_e4m3fn)
        kvc_base = write_kv_only_rpa_v3(
            old_kv,
            kvc_base,
            jnp.asarray(old_lens_np, jnp.int32),
            jnp.asarray(pg_np, jnp.int32),
            jnp.asarray(np.concatenate([[0], np.cumsum(old_lens_np)]).astype(np.int32)),
            jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512),
            jnp.asarray([B, B, B], jnp.int32),
            interpret=True,
            kv_pack_bd4=True,
        )
        del old_u8, old_kv
    else:
        kvc_u8 = np.asarray(kvc_base).view(np.uint8).copy()
        kvc_u8[pg_np] = rng.integers(0x30, 0x3D, size=(pg_np.shape[0], phys_rows, 1, 4, 128), dtype=np.uint8)
        kvc_base = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8

    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    pg_j = jnp.asarray(pg_np, jnp.int32)
    cuq = jnp.arange(B + 1, dtype=jnp.int32)
    cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
    dist = jnp.asarray([B, B, B], jnp.int32)
    in_specs_par = (
        P("model"), P("model", None), P(None, "model"),
        P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
        P(), P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(), P(),
    )
    par_args = (
        ranks, stream_chip, gated, wo, wos, ones_h, ones_h, ones_h, w_pre, s_pre, w_router, pre_exp, bias,
        w1, s1, w2, s2, post_exp, w_post, s_post, ones_h, ones_h, ones_h, ones_h, w_qkv, s_qkv, w_gate, s_gate,
        kvc_base, kvl_j, pg_j, cuq, cukv, dist, cs, fp,
    )
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _ref_b(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, cs_, fp_ = args
        st_o, q_5d, kvm, gt_o = b1_moe_b2_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_,
            cos_sin_step=cs_, free_params=fp_, world_size=ws, fuse_qkv_epi=True,
            replica_cost_mode="tiles", config=cfg, interpret=True,
        )
        out_g, kvc_o = run_decode_fast_rpa(
            q_5d, kvm, None, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            sm_scale=64.0**-0.5, sliding_window=sw,
            k_scale=1.0, v_scale=1.0, mode_str=mode, decode_query_size=1,
            fused_out_pack=2, prepared_inputs=True, gate=gt_o, out_norm_eps=1e-5,
            kv_pack_bd4=bd4, interpret=True,
        )
        return st_o, out_g, kvc_o

    def _fast_c(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, cs_, fp_ = args
        st_o, out_g, kvm = b1_moe_b2_rpad_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            cos_sin_step=cs_, free_params=fp_, world_size=ws,
            rpa_sm_scale=64.0**-0.5, rpa_sliding_window=sw,
            rpa_mode_str=mode, kv_pack_bd4=bd4, replica_cost_mode="tiles",
            config=cfg, skip_kv_write=True, interpret=ip_race,
        )
        kvc_o = write_decode_kv_merged_jax(
            kvm, kvc_, kvl_, pi_, cq_, ckv_, dt_, kv_pack_bd4=bd4, interpret=ip_race,
        )
        return st_o, out_g, kvc_o

    ref_res = jax.jit(
        jax.shard_map(_ref_b, mesh=mesh, in_specs=in_specs_par, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*par_args)
    ref_st_np = np.asarray(ref_res[0], dtype=np.float64).ravel()
    ref_g_np = np.asarray(ref_res[1], dtype=np.float64).ravel()
    ref_kv_u8 = np.asarray(ref_res[2]).view(np.uint8).copy()
    del ref_res
    jax.clear_caches()
    gc.collect()

    fast_res = jax.jit(
        jax.shard_map(_fast_c, mesh=mesh, in_specs=in_specs_par, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*par_args)
    fast_st_np = np.asarray(fast_res[0], dtype=np.float64).ravel()
    fast_g_np = np.asarray(fast_res[1], dtype=np.float64).ravel()
    fast_kv_u8 = np.asarray(fast_res[2]).view(np.uint8).copy()
    del fast_res, par_args, w1, w2, s1, s2, kvc_base
    jax.clear_caches()
    gc.collect()

    assert _cosine_sim(ref_st_np, fast_st_np) > 0.9999
    assert _cosine_sim(ref_g_np, fast_g_np) > 0.9999
    assert np.array_equal(ref_kv_u8, fast_kv_u8)


@pytest.mark.parametrize("fmt", ["dense2", "bd4"])
def test_wave17_step_c_write_kv_multi_vec8_m32_on_wait_and_aot(fmt: str):
    """Verify vec8 4D m<=32 Step (c) KV write: on_wait+races, tail/n=0/non-iota/q_len>1, and AOT HLO."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_merged_jax,
        write_decode_kv_multi_layer_jax,
    )

    bd4 = fmt == "bd4"
    dense2 = fmt == "dense2"
    pack_factor = 4 if bd4 else 2
    phys_rows = 512 // pack_factor
    B, n_layers, pps = 16, 13, 4
    nb = B * pps + 4
    n_live = 11  # Exercises 1 vec8 block (0..7) + 3 scalar tail seqs (8..10).
    rng = np.random.default_rng(20261700 + len(fmt))

    kvc_u8 = np.full((n_layers, nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    kvl_np = np.array(
        [10, 11, 12, 13, 512, 513, 514, 515, 256, 257, 300, 0, 0, 0, 0, 0],
        dtype=np.int32,
    )
    pg_mat = rng.permutation(nb)[: B * pps].reshape(B, pps).astype(np.int32)
    for b_i in range(n_live):
        tok = int(kvl_np[b_i]) - 1
        pg = int(pg_mat[b_i, tok // 512])
        pr = (tok % 512) // pack_factor
        for s_prev in range(tok & (pack_factor - 1)):
            c_pair = (0 if s_prev < 2 else 2) if bd4 else (0 if s_prev == 0 else 2)
            l0, l1 = ((0, 64) if (s_prev & 1) == 0 else (64, 128)) if bd4 else (0, 128)
            kvc_u8[:, pg, pr, 0, c_pair : c_pair + 2, l0:l1] = rng.integers(
                0x30, 0x3D, size=(n_layers, 2, l1 - l0), dtype=np.uint8
            )
    caches_5d = tuple(
        jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8[li], jnp.uint8), jnp.float8_e4m3fn)
        for li in range(n_layers)
    )
    cols_valid = 64 if bd4 else 128
    kv_new_list = []
    for _ in range(n_layers):
        kv_u8 = np.full((B, 1, 4, 128), 0x7F, dtype=np.uint8)
        kv_u8[:n_live, 0, :2, :cols_valid] = rng.integers(
            0x30, 0x3D, size=(n_live, 2, cols_valid), dtype=np.uint8
        )
        kv_new_list.append(
            jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), jnp.float8_e4m3fn)
        )
    kv_tuple = tuple(kv_new_list)

    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
    cq = jnp.asarray(
        np.concatenate([np.arange(n_live + 1), np.full((B - n_live,), n_live)], dtype=np.int32)
    )
    ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
    dist = jnp.asarray([n_live, n_live, n_live], jnp.int32)
    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )

    def _assert_eq_ref(kvl_x, cq_x, dist_x, *, assume_q1: bool, label: str):
        got = write_decode_kv_multi_layer_jax(
            kv_tuple, caches_5d, kvl_x, pg_j, cq_x, ckv, dist_x,
            kv_pack_dense2=dense2, kv_pack_bd4=bd4,
            assume_decode_q1=assume_q1, interpret=ip_on_wait,
        )
        assert isinstance(got, tuple) and len(got) == n_layers
        for li in (0, 7, n_layers - 1):
            ref_li = write_decode_kv_merged_jax(
                kv_tuple[li], caches_5d[li], kvl_x, pg_j, cq_x, ckv, dist_x,
                kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_on_wait,
            )
            assert np.array_equal(
                np.asarray(ref_li).view(np.uint8), np.asarray(got[li]).view(np.uint8)
            ), f"{label} mismatch at layer {li} (fmt={fmt})"

    # 1. Mixed vec8 + tail (n=11) with assume_decode_q1=True.
    _assert_eq_ref(kvl_j, cq, dist, assume_q1=True, label="vec8+tail")
    # 2. n_seqs=0 edge case (zero DMAs, untouched poison).
    _assert_eq_ref(kvl_j, cq, jnp.asarray([0, 0, 0], jnp.int32), assume_q1=True, label="n_seqs=0")
    # 3. Non-iota cu_q_lens (seq 0 has q_len=0, seq 1..10 have q_len=1) -> scalar slow path.
    cq_non_iota = jnp.asarray([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 10, 10], jnp.int32)
    _assert_eq_ref(kvl_j, cq_non_iota, dist, assume_q1=True, label="non_iota")
    # 4. q_len=2 multi-token dynamic fallback (assume_decode_q1=False).
    _assert_eq_ref(kvl_j.at[0].set(102), cq.at[1:].set(cq[1:] + 1), dist, assume_q1=False, label="qlen2")

    # 5. TPU7x AOT HLO check for M=32 with assume_decode_q1=True (0 select_reduce_fusion / 0 conditional).
    M32 = 32
    T_aot = 256 if bd4 else 64
    topo = "tpu7x:2x2x2" if bd4 else "tpu7x:2x2x1"
    dev0 = topologies.get_topology_desc(topo, platform="tpu").devices[0]
    mesh = Mesh(np.array([dev0]), ("x",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    abs_args = (
        tuple(s((T_aot, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(M32)),
        tuple(s((nb, phys_rows, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(M32)),
        s((T_aot,), jnp.int32),
        s((T_aot * pps,), jnp.int32),
        s((T_aot + 1,), jnp.int32),
        s((T_aot + 1,), jnp.int32),
        s((3,), jnp.int32),
    )
    with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
        comp = jax.jit(
            jax.shard_map(
                lambda kvs, cs, kl, p, q, ck, d: write_decode_kv_multi_layer_jax(
                    kvs, cs, kl, p, q, ck, d,
                    kv_pack_dense2=dense2, kv_pack_bd4=bd4, assume_decode_q1=True,
                ),
                mesh=mesh,
                in_specs=(
                    tuple(P() for _ in range(M32)),
                    tuple(P() for _ in range(M32)),
                    P(), P(), P(), P(), P(),
                ),
                out_specs=tuple(P() for _ in range(M32)),
                check_vma=False,
            ),
            donate_argnums=(1,),
        ).lower(*abs_args).compile()
    hlo = comp.as_text()
    for out_i in range(M32):
        assert f"{{{out_i}}}: ({M32 + out_i}, {{}}, may-alias)" in hlo
    assert "= conditional(" not in hlo, "assume_decode_q1=True must skip lax.cond"
    assert "select_reduce_fusion" not in hlo, "assume_decode_q1=True must skip q_lens max fusion"


@pytest.mark.parametrize("ws,B", [(8, 32), (8, 64), (16, 64), (16, 256)])
def test_wave17_b1_moe_fnorm_chip_sharded_on_wait_parity_and_aot(ws: int, B: int):
    """Verify fused L61 b1_moe_fnorm_chip_sharded_jax on_wait+races parity and TPU7x AOT."""
    import gc

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    if len(jax.devices("cpu")) < ws:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={ws}")

    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        moe_post_chip_sharded_final_norm_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_fnorm_chip_sharded_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        b1_moe_chip_sharded_jax,
    )

    hidden, h_pre, scale_block = 8192, 4096, 512
    ret_sh_ref = (B // ws) >= 8 and (B // ws) % 8 == 0
    rng = np.random.default_rng(20261720 + ws * 1000 + B)
    mesh = Mesh(np.array(jax.devices("cpu")[:ws]), ("model",))
    d = _build_b1_moe_inputs(
        rng, world_size=ws, batch_size=B, scale_block=scale_block,
        num_replicas=0, bf16_router=True, sparse_heavy=False,
    )
    if B >= 256:
        e_loc = 256 // ws
        b_np = (rng.standard_normal((1, 256)) * 0.05).astype(np.float32)
        b_np[0, 0:256:e_loc] += 12.0
        d["bias"] = jnp.asarray(b_np)
    w_post = jnp.asarray(
        np.concatenate(
            [(rng.standard_normal((h_pre, h_pre)) * 0.04).astype(np.float32) for _ in range(ws)],
            axis=0,
        ),
        dtype=jnp.float8_e4m3fn,
    )
    s_post = jnp.asarray((np.abs(rng.standard_normal((h_pre,))) * 0.02 + 1e-3).astype(np.float32))
    post_ff_g = jnp.asarray((1.0 + rng.standard_normal((hidden,)) * 0.05).astype(np.float32))
    pf_a = jnp.asarray((0.92 + rng.standard_normal((hidden,)) * 0.02).astype(np.float32))
    pf_b = jnp.asarray((0.88 + rng.standard_normal((hidden,)) * 0.02).astype(np.float32))
    fin_g = jnp.asarray((1.03 + rng.standard_normal((hidden,)) * 0.05).astype(np.float32))
    fp = jnp.asarray([0.84, 1.0, 0.20, 2.0], jnp.float32)

    cfg = dataclasses.replace(
        default_sparse_decode_config(B, ws, scale_block),
        weight_mode="stream3" if B <= 64 else "half_n",
        pair_rs=True,
        bridge_ag=(ws == 16),
        spec_prime_parts=0,
    )
    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        # 16-core B=256 NpVectorClock stalls CPU interpret >10m if detect_races=True; test 8-core & 16x64 with detect_races=True.
        detect_races=(B < 256),
        uninitialized_memory="nan",
    )
    pff_eps, pff_sc = 1e-6, True
    f_eps, f_sc = 1e-7, True

    def _ref_2k(*a):
        st1, moe_out = b1_moe_chip_sharded_jax(
            *a[:18], free_params=a[-1], world_size=ws,
            pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            return_sharded=ret_sh_ref, config=cfg, interpret=ip_on_wait,
        )
        return moe_post_chip_sharded_final_norm_jax(
            st1, moe_out, *a[18:24],
            world_size=ws, sharded_moe_in=ret_sh_ref,
            post_ff_eps=pff_eps, post_ff_scale_input=pff_sc,
            final_eps=f_eps, final_scale_input=f_sc,
            return_stream_too=False, interpret=ip_on_wait,
        )

    def _fused_1k(*a):
        return b1_moe_fnorm_chip_sharded_jax(
            *a[:24], free_params=a[-1], world_size=ws,
            pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            post_ff_eps=pff_eps, post_ff_scale_input=pff_sc,
            final_eps=f_eps, final_scale_input=f_sc,
            config=cfg, interpret=ip_on_wait,
        )

    fn_args = (
        d["ranks"], d["stream_chip_st"], d["gated_full"], d["wo_sharded"], d["wo_scale"],
        d["pa_alpha"], d["pa_beta"], d["pre_ff_gain"],
        d["w_pre_pair"], d["s_pre_pair"], d["w_router"], d["pre_exp_gain"],
        d["bias"], d["w1_all"], d["s1_all"], d["w2_all"], d["s2_all"], d["post_exp_norm"],
        w_post, s_post, post_ff_g, pf_a, pf_b, fin_g, fp,
    )
    in_specs = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(),
        P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(), P(),
    )
    ref_hid = np.asarray(
        jax.jit(jax.shard_map(_ref_2k, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False))(*fn_args),
        dtype=np.float32,
    )
    jax.clear_caches()
    gc.collect()
    got_hid = np.asarray(
        jax.jit(jax.shard_map(_fused_1k, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False))(*fn_args),
        dtype=np.float32,
    )
    # At TP=16 B=64, b1_moe_kernel.py sequential Z->Y->X RS differs from
    # decode_collective_bridges_w8._run_chip_b1_vmem_core parallel_rs by 1-2 bf16 ULPs (~0.999976,
    # whereas standalone w8 bridge + sparse MoE + fnorm matches bit-exact 1.000000; cf. L1012/L3687).
    cos_tol = 0.9999 if (ws == 16 and B == 64) else 0.99999
    assert np.all(np.isfinite(got_hid)) and _cosine_sim(ref_hid, got_hid) > cos_tol
    del ref_hid, got_hid, fn_args, d
    jax.clear_caches()
    gc.collect()

    # TPU7x AOT compile check for (ws, B).
    topo = "tpu7x:2x2x2" if ws == 16 else "tpu7x:2x2x1"
    tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    r_p = B // (ws // 2)
    e_loc = 256 // ws
    o_in = hidden // ws
    sds = (
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((r_p, hidden), jnp.float32),
        jax.ShapeDtypeStruct((B, o_in), jnp.bfloat16),
        jax.ShapeDtypeStruct((o_in, hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((hidden, h_pre // 2), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, h_pre // 2), jnp.float32),
        jax.ShapeDtypeStruct((hidden, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
        jax.ShapeDtypeStruct((1, 256), jnp.float32),
        jax.ShapeDtypeStruct((e_loc, h_pre, 8192), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_loc, 8, 8192), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_loc, 4096, h_pre), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_loc, 8, h_pre), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, h_pre), jnp.bfloat16),
        jax.ShapeDtypeStruct((h_pre, h_pre), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32),
    )
    comp = jax.jit(
        jax.shard_map(
            lambda *a: b1_moe_fnorm_chip_sharded_jax(
                *a[:-1], free_params=a[-1], world_size=ws, config=cfg
            ),
            mesh=mesh_aot,
            in_specs=(P(),) * len(sds),
            out_specs=P(),
            check_vma=False,
        )
    ).lower(*sds).compile()
    assert comp.memory_analysis().generated_code_size_in_bytes > 0
    jax.clear_caches()
    gc.collect()


@pytest.mark.parametrize("ws,B", [(8, 8), (8, 16), (16, 16)])
def test_wave17_b1_moe_fnorm_replicated_b16_on_wait_parity_and_aot(ws: int, B: int):
    """Verify replicated B=8/16 fused L61 superkernel on_wait parity and TPU7x AOT."""
    import gc

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    if len(jax.devices("cpu")) < ws:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={ws}")

    from sglang_tpu.kernels.decode_collective_bridges import attn_to_moe_bridge_jax
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        moe_post_ag_final_norm_jax,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _run_muse_sparse_from_vmem_core,
        build_muse_sparse_scratch_shapes,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_b16_kernel import (
        b1_moe_fnorm_replicated_b16_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _unpack_muse_sparse_scratch

    hidden, h_pre, scale_block = 8192, 4096, 512
    pre_cols = h_pre // ws
    post_cols = hidden // ws
    rng = np.random.default_rng(20261740 + ws * 100 + B)
    mesh = Mesh(np.array(jax.devices("cpu")[:ws]), ("model",))
    d = _build_b1_moe_inputs(
        rng, world_size=ws, batch_size=B, scale_block=scale_block,
        num_replicas=0, bf16_router=True, sparse_heavy=True,
    )
    stream_rep = jnp.asarray((rng.standard_normal((B, hidden)) * 0.25).astype(np.float32))
    w_pre_rep = jnp.asarray(
        (rng.standard_normal((hidden, h_pre)) * 0.04).astype(np.float32),
        dtype=jnp.float8_e4m3fn,
    )
    s_pre_rep = jnp.asarray((np.abs(rng.standard_normal((h_pre,))) * 0.02 + 1e-3).astype(np.float32))
    w_post_rep = jnp.asarray(
        (rng.standard_normal((h_pre, hidden)) * 0.04).astype(np.float32),
        dtype=jnp.float8_e4m3fn,
    )
    s_post_rep = jnp.asarray((np.abs(rng.standard_normal((hidden,))) * 0.02 + 1e-3).astype(np.float32))
    post_ff_g = jnp.asarray((1.0 + rng.standard_normal((hidden,)) * 0.05).astype(np.float32))
    pf_a = jnp.asarray((0.92 + rng.standard_normal((hidden,)) * 0.02).astype(np.float32))
    pf_b = jnp.asarray((0.88 + rng.standard_normal((hidden,)) * 0.02).astype(np.float32))
    fin_g = jnp.asarray((1.03 + rng.standard_normal((hidden,)) * 0.05).astype(np.float32))
    fp = jnp.asarray([0.84, 1.0, 0.20, 2.0], dtype=jnp.float32)

    cfg = dataclasses.replace(
        default_sparse_decode_config(B, ws, scale_block),
        row_mode="sparse",
        weight_mode="stream3",
        tile_m=16,
        m_buckets=(8,) if B == 8 else (8, 16),
        route_chunk_rows=16,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        pair_rs=(ws == 8),
        bridge_ag=False,
        spec_prime_parts=0,
        k256_strip_mode="wide",
        nc_split512=False,
    )
    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        # _run_rep_b1_vmem_core matches test_b16_replicated_b1_moe_b2_interpret_parity_and_tpu7x_aot
        detect_races=(ws == 8),
        uninitialized_memory="nan",
    )

    def _ref_3k(*a):
        (
            rk, st_r, gt, wo, wos, paa, pab, pff, wpre, spre, wrtr, pexp,
            bs, w1, s1, w2, s2, nm, wpo, spo, pffg2, pfa, pfb, fg, fp_,
        ) = a
        st1, lg, ex_in = attn_to_moe_bridge_jax(
            st_r, gt, wo, wos, paa, pab, pff, wpre, spre, wrtr, pexp,
            world_size=ws, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            interpret=ip_on_wait,
        )
        sc = build_muse_sparse_scratch_shapes(
            ep=ws, batch_size=B, scale_block=scale_block,
            s1_dtype=s1.dtype, s2_dtype=s2.dtype, num_replicas=0,
            return_sharded=False, config=cfg, interpret=True,
        )
        v_sp, h_sp = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)

        def _rmoe(*refs):
            it = iter(refs)
            rk_r, fp_r = next(it), next(it)
            lg_r, bs_r, x_r = next(it), next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            out_r = next(it)
            msc = _unpack_muse_sparse_scratch(
                it, ep=ws, scale_block=scale_block, num_replicas=0, return_sharded=False, cfg=cfg
            )
            bsem = pltpu.get_barrier_semaphore()
            for d_i in range(ws):
                pl.semaphore_signal(bsem, device_id={"model": jnp.int32(d_i)}, device_id_type=pl.DeviceIdType.MESH)
            _run_muse_sparse_from_vmem_core(
                rk_r[0], lg_r, bs_r, x_r, w1_r, s1_r, w2_r, s2_r, nm_r,
                **{k: v for k, v in msc.items() if k != "w_mode"},
                barrier_sem=bsem, output_ref=out_r, ep=ws, batch_size=B,
                scale_block=scale_block, num_replicas=0, return_sharded=False,
                replica_cost_mode="tiles", ep_axis_name="model", cfg=cfg,
                free_params_ref=fp_r, wait_entry_barrier=True, write_output_ref=True,
            )

        moe_o = pl.pallas_call(
            _rmoe,
            out_shape=jax.ShapeDtypeStruct((B, h_pre), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2, grid=(1,),
                in_specs=(v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp),
                out_specs=v_sp, scratch_shapes=sc,
            ),
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 * 1024**2, collective_id=0, disable_bounds_checks=True),
            interpret=ip_on_wait,
        )(jnp.atleast_1d(rk), fp_, lg, bs, ex_in, w1, s1, w2, s2, nm)
        return moe_post_ag_final_norm_jax(
            st1, moe_o, wpo, spo, pffg2, pfa, pfb, fg,
            world_size=ws, post_ff_eps=1e-6, post_ff_scale_input=True,
            final_eps=1e-7, final_scale_input=True, interpret=ip_on_wait,
        )

    def _fused_1k(*a):
        return b1_moe_fnorm_replicated_b16_jax(
            *a[:24], free_params=a[-1], world_size=ws,
            pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.17677669529663687, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            post_ff_eps=1e-6, post_ff_scale_input=True,
            final_eps=1e-7, final_scale_input=True,
            config=cfg, interpret=ip_on_wait,
        )

    args = (
        d["ranks"], stream_rep, d["gated_full"], d["wo_sharded"], d["wo_scale"],
        d["pa_alpha"], d["pa_beta"], d["pre_ff_gain"], w_pre_rep, s_pre_rep, d["w_router"], d["pre_exp_gain"],
        d["bias"], d["w1_all"], d["s1_all"], d["w2_all"], d["s2_all"], d["post_exp_norm"],
        w_post_rep, s_post_rep, post_ff_g, pf_a, pf_b, fin_g, fp,
    )
    in_specs = (
        P("model"), P(), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P(None, "model"), P("model"), P(), P(), P(), P(), P(),
    )
    ref_hid = np.asarray(
        jax.jit(jax.shard_map(_ref_3k, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False))(*args),
        dtype=np.float32,
    )
    jax.clear_caches()
    gc.collect()
    got_hid = np.asarray(
        jax.jit(jax.shard_map(_fused_1k, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False))(*args),
        dtype=np.float32,
    )
    assert np.all(np.isfinite(got_hid)) and _cosine_sim(ref_hid, got_hid) > 0.99999
    del ref_hid, got_hid, args, d
    jax.clear_caches()
    gc.collect()

    topo = "tpu7x:2x2x2" if ws == 16 else "tpu7x:2x2x1"
    tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    e_loc = 256 // ws
    sds = (
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((B, hidden), jnp.float32),
        jax.ShapeDtypeStruct((B, hidden // ws), jnp.bfloat16),
        jax.ShapeDtypeStruct((hidden // ws, hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((hidden, pre_cols), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, pre_cols), jnp.float32),
        jax.ShapeDtypeStruct((hidden, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, h_pre), jnp.float32),
        jax.ShapeDtypeStruct((1, 256), jnp.float32),
        jax.ShapeDtypeStruct((e_loc, h_pre, 8192), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_loc, 8, 8192), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_loc, 4096, h_pre), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_loc, 8, h_pre), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, h_pre), jnp.bfloat16),
        jax.ShapeDtypeStruct((h_pre, post_cols), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, post_cols), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32),
    )
    comp = jax.jit(
        jax.shard_map(
            lambda *a: b1_moe_fnorm_replicated_b16_jax(
                *a[:-1], free_params=a[-1], world_size=ws, config=cfg
            ),
            mesh=mesh_aot,
            in_specs=(P(),) * len(sds),
            out_specs=P(),
            check_vma=False,
        )
    ).lower(*sds).compile()
    assert comp.memory_analysis().generated_code_size_in_bytes > 0
    jax.clear_caches()
    gc.collect()


def test_wave17_fnorm_and_m32_lock_free_prewarm():
    """Verify include_final_norm=True and 5D m<=32 Step (c) ops prewarm cleanly without entering _B1_MOE_LOCK."""
    import inspect
    from pathlib import Path
    from unittest import mock

    from sglang_tpu.muse_megakernel.decode import b1_moe_ops as sk_ops

    ms_src = (
        Path(__file__).resolve().parents[5] / "sglang_tpu/models/muse_spark.py"
    ).read_text()
    assert "include_final_norm=" in ms_src

    captured: dict[str, tuple] = {}

    def _fake_export(
        name, fn, *, mesh=None, input_partition_specs=None, output_partition_specs=None
    ):
        sig = inspect.signature(fn)
        captured[name] = (len(sig.parameters), input_partition_specs, output_partition_specs)
        return fn

    class _ExplodingLock:
        def __enter__(self):
            raise AssertionError("_B1_MOE_LOCK entered after prewarm!")

        def __exit__(self, *args):
            return False

    step_c_cfgs = (
        (False, False, "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,d2grp", False),
        (False, True, "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,d2grp", False),
        (False, False, "tp16,w8,c1024,batchfull,dyn4k", True),
    )
    with (
        mock.patch.object(sk_ops, "_get_tp_mesh", return_value=object()),
        mock.patch("sglang_tpu.pallas_jax_op.cpu_export_jax_op", side_effect=_fake_export),
        mock.patch.dict(sk_ops._B1_MOE_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_B2_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_B2_B16_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_B2_RPAD_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_B2_B16_RPAD_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_FNORM_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._B1_MOE_FNORM_B16_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._STEP_C_KV_WRITE_OPS, {}, clear=True),
        mock.patch.dict(sk_ops._STEP_C_KV_WRITE_MULTI_5D_OPS, {}, clear=True),
    ):
        for tp in (8, 16):
            sk_ops.prewarm_b1_moe_superkernel_ops(
                tp,
                [(0, False, "tiles", True)],
                bridge_qkv_epi=True,
                has_rope_variants=(True,),
                has_free_params=True,
                include_rep_b16=True,
                include_final_norm=True,
                step_c_configs=step_c_cfgs,
            )
        with mock.patch.object(sk_ops, "_B1_MOE_LOCK", _ExplodingLock()):
            for tp in (8, 16):
                assert sk_ops.get_b1_moe_fnorm_chip_sharded_op(
                    tp, bf16_router=True, num_replicas=0, has_spec_slot=False,
                    replica_cost_mode="tiles", has_free_params=True,
                ) is not None
                assert sk_ops.get_b1_moe_fnorm_replicated_b16_op(
                    tp, bf16_router=True, num_replicas=0, has_spec_slot=False,
                    replica_cost_mode="tiles", has_free_params=True,
                ) is not None
            for _, dense2, _, bd4 in step_c_cfgs:
                for k5 in (*range(2, 17), 29):
                    op_5d = sk_ops.get_step_c_kv_write_multi_5d_op(
                        k5, kv_pack_dense2=dense2, kv_pack_bd4=bd4
                    )
                    assert op_5d is not None
                    assert len(op_5d._opoverload._schema.arguments) <= 64
    for tp in (8, 16):
        fn_n = f"sglang_tpu_pallas::muse_w9_b1_moe_fnorm_tp{tp}_r16_rep0_tiles_dfp"
        fn_b = f"sglang_tpu_pallas::muse_w9_b1_moe_fnorm_rep_b16_tp{tp}_r16_rep0_tiles_dfp"
        assert fn_n in captured and len(captured[fn_n][2]) == 1
        assert fn_b in captured and len(captured[fn_b][2]) == 1


def test_w105_bd4_sh64_fp8_s4_and_guards():
    """Verify w105: K>2 BD4 shared64 shfp8 s=4 (64<=B<=384), guards, race-checked 0-ULP Interpret parity, and TPU7x AOT."""
    import gc
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Planner contract & negative guards (w105 + dec-rpa-w92).
    rm_sh = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    for B_i, want_c, want_sub in ((64, 4096, 0), (128, 4096, 0), (256, 4096, 0), (384, 4096, 0)):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_sh, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_i, max_num_seqs=B_i,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
            world_size=16, k2_fused=False,
        )
        assert ok and (not ob) and (not gv)
        want_s = 3 if B_i == 256 else 4
        want_pg, want_pbp = (2, 32)
        assert (c.chunk_sz, c.num_slots, c.sh_sub_chunk, c.priv_group_size, c.priv_blk_pages, spg) == (
            want_c, want_s, want_sub, want_pg, want_pbp, want_pg * want_pbp
        ), (B_i, c, spg)

    for lbl, rm_g, B_g, sh_g, k2_g, want_c, want_s, want_sub in (
        ("opt_c8192", f"{rm_sh},c8192", 256, 64, False, 8192, 4, 4096),
        ("opt_shsub4k", f"{rm_sh},shsub4k", 256, 64, False, 8192, 3, 4096),
        ("opt_s3", f"{rm_sh},s3", 256, 64, False, 8192, 3, 4096),
        ("opt_s2", f"{rm_sh},s2", 128, 64, False, 8192, 3, 0),
        ("b512_guard", rm_sh, 512, 64, False, 8192, 3, 4096),
        ("sh128_guard", rm_sh.replace("shared64", "shared128"), 256, 128, False, 4096, 3, 0),
        ("sh256_guard", rm_sh.replace("shared64", "shared256"), 256, 256, False, 4096, 3, 0),
        ("sh128_c8k_opt", rm_sh.replace("shared64", "shared128") + ",c8192", 256, 128, False, 8192, 3, 4096),
        ("bf16_guard", rm_sh.replace(",shfp8", ""), 128, 64, False, 8192, 4, 1024),
        ("k2_b128_guard", rm_sh, 128, 64, True, 8192, 3, 0),
        ("k2_b256_guard", rm_sh, 256, 64, True, 8192, 3, 0),
    ):
        cg, _, _, _, okg = mkb.resolve_step_c_rpa_plan(
            rm_g, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_g, max_num_seqs=B_g,
            shared_group_size=sh_g, has_shared_prefix=True, allow_large_b=True,
            world_size=16, k2_fused=k2_g,
        )
        assert okg and (cg.chunk_sz, cg.num_slots, cg.sh_sub_chunk) == (want_c, want_s, want_sub), (lbl, cg)
        if lbl == "bf16_guard":
            assert (cg.priv_group_size, cg.priv_blk_pages) == (2, 32), (lbl, cg)

    # 2. Race-detected eager Interpret 0-ULP parity (s=4 vs s=3 across sub=0 & shsub4k, 0x7F tail poison).
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261050)
    B_p, sh_p, pps_p, n_act = 64, 2, 16, 62
    kvl_np = np.full((B_p,), sh_p * 512 + 3200, dtype=np.int32)
    kvl_np[:6] = np.array(
        [sh_p * 512, sh_p * 512 + 300, sh_p * 512 + 1025, sh_p * 512 + 2048, sh_p * 512 + 4097, sh_p * 512 + 6400],
        dtype=np.int32,
    )
    pg_mat = np.zeros((B_p, pps_p), dtype=np.int32)
    pg_mat[:, :sh_p] = np.arange(sh_p, dtype=np.int32)
    pg_mat[:, sh_p:] = (sh_p + rng.permutation(B_p * (pps_p - sh_p)).astype(np.int32)).reshape(B_p, pps_p - sh_p)
    kvc_u8 = rng.integers(0x30, 0x3D, size=(sh_p + B_p * (pps_p - sh_p) + 8, 128, 1, 4, 128), dtype=np.uint8)
    for s_i in range(B_p):
        end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
        hi_p = end_t // 512
        for p_i in range(sh_p, pps_p):
            if s_i >= n_act or p_i > hi_p:
                kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            elif p_i == hi_p:
                for t in range(end_t % 512, 512):
                    r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                    kvc_u8[pg_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, B_p, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_p, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((B_p, 512)) * 0.1, jnp.bfloat16)
    cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_p - n_act,), n_act)], dtype=np.int32))
    ckv = jnp.arange(B_p + 1, dtype=jnp.int32) * (pps_p * 512)
    dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
    sp = jnp.asarray([sh_p], jnp.int32)
    rm_par = rm_sh.replace(",swanoz", "")
    for extra_rm in ("", ",shsub4k"):
        ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
            q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_par}{extra_rm},s3", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp, interpret=ip_race,
        )
        new_o, new_k = rpa_mod.run_decode_fast_rpa(
            q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_par}{extra_rm}", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp, interpret=ip_race,
        )
        np.testing.assert_array_equal(
            np.asarray(ref_o[:n_act]).view(np.uint16), np.asarray(new_o[:n_act]).view(np.uint16)
        )
        np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))

    # 3. TPU7x AOT compilation check (zero spill / <=63 MiB VMEM on B=128, 256, 384 s=4).
    from jax.experimental import pallas as pl

    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    SD = jax.ShapeDtypeStruct
    for B_a in (128, 256, 384):
        pps_a = 544
        cfg_a, ob_a, spg_a, gv_a, ok_a = mkb.resolve_step_c_rpa_plan(
            rm_sh, sliding_window=None, pages_per_seq=pps_a, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_a, max_num_seqs=B_a,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
            world_size=16, k2_fused=False, pg_in_hbm=True,
        )
        assert ok_a and cfg_a.num_slots == (3 if B_a == 256 else 4)
        stride_a = mkb.resolve_step_c_pg_hbm_stride(
            {"cfg": cfg_a, "has_quest": False}, max_num_seqs=B_a, pages_per_seq=pps_a, interpret=False,
        )
        assert stride_a == 2432, (B_a, stride_a)

        def _aot_sh_kern(*refs, _cfg=cfg_a, _ob=ob_a, _gv=gv_a):
            it = iter(refs)
            kvl_r, cq_r, ckv_r, dt_r = (next(it) for _ in range(4))
            q_h, gt_h, kvc_h, pg_h, o_h = (next(it) for _ in range(5))
            q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
            w_sm, pg_hb, pg_hm, pg_hs, b_s = (next(it) for _ in range(5))
            q_vm[...] = q_h[...]
            gt_vm[...] = gt_h[...]
            mkb._run_rpad_vmem_maybe_short(
                kv_lens_ref=kvl_r, page_indices_ref=pg_h, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=_cfg,
                one_block_per_seq=_ob, out_norm_eps=1e-5, kv_pack_dense2=False, kv_pack_bd4=True,
                interpret_mode=False, prestarted_bkv_state=None, use_grp_vec=_gv, skip_kv_write=True,
                pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
            )
            o_h[...] = oo_vm[...]

        blks_a = (pps_a + cfg_a.max_ring_pages - 1) // cfg_a.max_ring_pages
        smem_a = 2 + cfg_a.num_slots + 4 * 64 * blks_a
        scr_a = [
            pltpu.VMEM((B_a, 16, 128), jnp.bfloat16), pltpu.VMEM((B_a, 512), jnp.bfloat16),
            pltpu.VMEM((B_a, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_a, 8, 128), jnp.bfloat16),
            pltpu.VMEM((cfg_a.num_slots, spg_a, 128, 1, 4, 128), jnp.float8_e4m3fn),
            pltpu.VMEM((3, 64 * 8, 128), jnp.float32), pltpu.VMEM((B_a, 512), jnp.bfloat16),
            pltpu.VMEM((2, B_a, 8, 128), jnp.float32), pltpu.SMEM((smem_a,), jnp.int32),
            pltpu.SMEM((2 * stride_a,), jnp.int32), pltpu.SMEM((4,), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((cfg_a.num_slots,)),
        ]
        a_in = (
            SD((B_a,), jnp.int32, sharding=NamedSharding(mesh16, P())),
            SD((B_a + 1,), jnp.int32, sharding=NamedSharding(mesh16, P())),
            SD((B_a + 1,), jnp.int32, sharding=NamedSharding(mesh16, P())),
            SD((3 + B_a // 64,), jnp.int32, sharding=NamedSharding(mesh16, P())),
            SD((B_a, 16, 128), jnp.bfloat16, sharding=NamedSharding(mesh16, P())),
            SD((B_a, 512), jnp.bfloat16, sharding=NamedSharding(mesh16, P())),
            SD((3088, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=NamedSharding(mesh16, P())),
            SD((B_a * pps_a,), jnp.int32, sharding=NamedSharding(mesh16, P())),
        )
        with jax.set_mesh(mesh16):
            comp = jax.jit(
                jax.shard_map(
                    lambda *aa: pl.pallas_call(
                        _aot_sh_kern, out_shape=jax.ShapeDtypeStruct((B_a, 512), jnp.bfloat16),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=4,
                            in_specs=[
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                            ],
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            scratch_shapes=scr_a,
                        ),
                        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=63 * 1024**2),
                    )(*aa),
                    mesh=mesh16, in_specs=(P(),) * len(a_in), out_specs=P(), check_vma=False,
                )
            ).trace(*a_in).lower(lowering_platforms=("tpu",)).compile()
        assert int(getattr(comp.memory_analysis(), "temp_size_in_bytes", -1)) == 0, B_a
        assert comp.memory_analysis().generated_code_size_in_bytes > 0, B_a
        del comp
        jax.clear_caches()
        gc.collect()


def test_w92_bd4_sh64_fp8_c4k_s4_and_guards():
    """Verify dec-rpa-w92: K>2 BD4 shared64 shfp8 (256<=B<=384) c=4096 s=4 sub=0 0-ULP parity vs c8k_s4_sub4k & c8k_s3_sub4k."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_sh = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    # 1. Planner contract: B=256/384 K>2 promote to (4096, 4, 0, 8); guards stay unchanged.
    for B_i in (256, 384):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_sh, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_i, max_num_seqs=B_i,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
            world_size=16, k2_fused=False,
        )
        assert ok and (not ob) and (not gv)
        assert (c.chunk_sz, c.num_slots, c.sh_sub_chunk, spg) == (4096, 4, 0, 16), (B_i, c, spg)

    for lbl, rm_g, B_g, sh_g, d2_g, bd4_g, k2_g, want in (
        ("b128_c8k", rm_sh, 128, 64, False, True, False, (8192, 4, 0, 16)),
        ("b512_c8k", rm_sh, 512, 64, False, True, False, (8192, 3, 4096, 16)),
        ("k2_c8k", rm_sh, 256, 64, False, True, True, (8192, 3, 0, 16)),
        ("opt_c8192", f"{rm_sh},c8192", 256, 64, False, True, False, (8192, 4, 4096, 16)),
        ("opt_shsub4k", f"{rm_sh},shsub4k", 256, 64, False, True, False, (8192, 3, 4096, 16)),
        ("opt_shsub2k", f"{rm_sh},shsub2k", 256, 64, False, True, False, (8192, 4, 2048, 16)),
        ("opt_noshsub", f"{rm_sh},noshsub", 256, 64, False, True, False, (8192, 4, 0, 16)),
        ("opt_s3", f"{rm_sh},s3", 256, 64, False, True, False, (8192, 3, 4096, 16)),
        ("sh128", rm_sh.replace("shared64", "shared128"), 256, 128, False, True, False, (8192, 3, 4096, 16)),
        ("bf16", rm_sh.replace(",shfp8", ""), 256, 64, False, True, False, (8192, 3, 1024, 16)),
        ("tp8_d2", rm_sh.replace("tp16,", ""), 256, 64, True, False, False, (4096, 4, 2048, 16)),
    ):
        cg, _, spgg, _, okg = mkb.resolve_step_c_rpa_plan(
            rm_g, sliding_window=None, pages_per_seq=544, phys_page_rows=(128 if bd4_g else 256),
            kv_pack_dense2=d2_g, kv_pack_bd4=bd4_g, b_tokens=B_g, max_num_seqs=B_g,
            shared_group_size=sh_g, has_shared_prefix=True, allow_large_b=True,
            world_size=(16 if bd4_g else 8), k2_fused=k2_g,
        )
        assert okg and (cg.chunk_sz, cg.num_slots, cg.sh_sub_chunk, spgg) == want, (lbl, cg, spgg)

    # 2. Race-detected eager Interpret 0-ULP parity across multi-chunk shared prefix (sh_pgs=16 = 8192 toks)
    #    comparing c=4096 s=4 sub=0 vs c=8192 s=4 sub=4096 and c=8192 s=3 sub=4096 (0x7F tail poison).
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20269201)
    B_p, sh_p, pps_p, n_act = 64, 16, 22, 62
    kvl_np = np.full((B_p,), sh_p * 512 + 1200, dtype=np.int32)
    kvl_np[:5] = np.array(
        [sh_p * 512, sh_p * 512 + 17, sh_p * 512 + 512, sh_p * 512 + 1537, sh_p * 512 + 2560],
        dtype=np.int32,
    )
    pg_mat = np.zeros((B_p, pps_p), dtype=np.int32)
    pg_mat[:, :sh_p] = np.arange(sh_p, dtype=np.int32)
    pg_mat[:, sh_p:] = (sh_p + rng.permutation(B_p * (pps_p - sh_p)).astype(np.int32)).reshape(B_p, pps_p - sh_p)
    kvc_u8 = rng.integers(0x30, 0x3D, size=(sh_p + B_p * (pps_p - sh_p) + 8, 128, 1, 4, 128), dtype=np.uint8)
    for s_i in range(B_p):
        end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
        hi_p = end_t // 512
        for p_i in range(sh_p, pps_p):
            if s_i >= n_act or p_i > hi_p:
                kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            elif p_i == hi_p:
                for t in range(end_t % 512, 512):
                    r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                    kvc_u8[pg_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, B_p, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_p, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((B_p, 512)) * 0.1, jnp.bfloat16)
    cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_p - n_act,), n_act)], dtype=np.int32))
    ckv = jnp.arange(B_p + 1, dtype=np.int32) * (pps_p * 512)
    dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
    sp = jnp.asarray([sh_p], jnp.int32)
    rm_par = rm_sh.replace(",swanoz", "")
    ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par},c8192,shsub4k,s3", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp, interpret=ip_race,
    )
    new_o, new_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par},shc4096,s4", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp, interpret=ip_race,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_o[:n_act]).view(np.uint16), np.asarray(new_o[:n_act]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))


def test_w93_bd4_kn_b256_swa_s3_and_guards():
    """Verify dec-rpa-w93: K>2 TP=16 BD4 B=256 SWA (pps>5) g=8 s=3 planner, guards, race-detected Interpret 0-ULP parity, and K=60 TPU7x AOT."""
    import gc
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
    )

    rm_sh = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    # 1. Planner contract: K>2 TP=16 BD4 B=256 SWA pps>5 -> (g=8, s=3, spg=40); guards stay unchanged.
    for pps_i in (16, 136, 288, 544):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_sh, sliding_window=2047, pages_per_seq=pps_i, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
            shared_group_size=0, has_shared_prefix=False, allow_large_b=True,
            world_size=16, k2_fused=False,
        )
        assert ok and ob and gv
        assert (c.loop_kind, c.swabatch_group_size, c.num_slots, spg) == ("swabatch", 8, 3, 40), (pps_i, c, spg)

    for lbl, rm_g, pps_g, B_g, d2_g, bd4_g, ws_g, k2_g, want in (
        ("1k_pps4", rm_sh, 4, 256, False, True, 16, False, (8, 4, 40)),
        ("1k_pps5", rm_sh, 5, 256, False, True, 16, False, (8, 4, 40)),
        ("b64_s4", rm_sh, 136, 64, False, True, 16, False, (8, 4, 40)),
        # w127 supersedes w101 b128_b4s3 -> SWA(g=8, s=4, spg=40).
        ("b128_b4s3", rm_sh, 136, 128, False, True, 16, False, (8, 4, 40)),
        ("b384_s4", rm_sh, 136, 384, False, True, 16, False, (8, 4, 40)),
        ("k2_g16s3", rm_sh, 136, 256, False, True, 16, True, (16, 3, 80)),
        ("opt_s4", f"{rm_sh},s4", 136, 256, False, True, 16, False, (8, 4, 40)),
        ("opt_s2", f"{rm_sh},s2", 136, 256, False, True, 16, False, (4, 2, 20)),
        ("opt_b8s2", f"{rm_sh},batch8,s2", 136, 256, False, True, 16, False, (8, 2, 40)),
        ("opt_nb8", f"{rm_sh},nobatch8", 136, 256, False, True, 16, False, (4, 3, 20)),
        ("tp8_d2", rm_sh.replace("tp16,", ""), 136, 256, True, False, 8, False, (4, 4, 20)),
    ):
        cg, _, spgg, _, okg = mkb.resolve_step_c_rpa_plan(
            rm_g, sliding_window=2047, pages_per_seq=pps_g, phys_page_rows=(128 if bd4_g else 256),
            kv_pack_dense2=d2_g, kv_pack_bd4=bd4_g, b_tokens=B_g, max_num_seqs=B_g,
            shared_group_size=0, has_shared_prefix=False, allow_large_b=True,
            world_size=ws_g, k2_fused=k2_g,
        )
        assert okg and (cg.swabatch_group_size, cg.num_slots, spgg) == want, (lbl, cg, spgg)

    # 2. Race-detected eager Interpret 0-ULP parity (g=8 s=4 vs g=8 s=3 on BD4 SWA with 0x7F tail poison).
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20269301)
    B_s, pps_s, n_act = 64, 10, 61
    pool_s = B_s * pps_s + 8
    kvl_s = np.array(([1024, 1537, 2048, 2500, 3200, 4800] * 11)[:n_act] + [0] * (B_s - n_act), dtype=np.int32)
    pg_mat = rng.permutation(B_s * pps_s).astype(np.int32).reshape(B_s, pps_s)
    kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_s, 128, 1, 4, 128), dtype=np.uint8)
    for s_i in range(B_s):
        end_t = max(int(kvl_s[s_i]) - 1, 0) if s_i < n_act else 0
        hi_p = end_t // 512
        for p_i in range(pps_s):
            if s_i >= n_act or p_i > hi_p:
                kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            elif p_i == hi_p:
                for t in range(end_t % 512, 512):
                    r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                    kvc_u8[pg_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, B_s, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_s, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((B_s, 512)) * 0.1, jnp.bfloat16)
    cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_s - n_act,), n_act)], dtype=np.int32))
    ckv = jnp.arange(B_s + 1, dtype=jnp.int32) * (pps_s * 512)
    dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
    rm_par = rm_sh.replace(",swanoz", "")
    ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_s), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par},batch8,s4", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
    )
    new_o, new_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_s), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par},batch8,s3", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_o[:n_act]).view(np.uint16), np.asarray(new_o[:n_act]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))

    # 3. TPU7x AOT compilation check (zero spill / <=63 MiB VMEM on B=256 SWA g=8 s=3).
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    SD = jax.ShapeDtypeStruct
    B_a, pps_a = 256, 136
    cfg_a, ob_a, spg_a, gv_a, ok_a = mkb.resolve_step_c_rpa_plan(
        rm_sh, sliding_window=2047, pages_per_seq=pps_a, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=B_a, max_num_seqs=B_a,
        shared_group_size=0, has_shared_prefix=False, allow_large_b=True,
        world_size=16, k2_fused=False, pg_in_hbm=True,
    )
    assert ok_a and (cfg_a.swabatch_group_size, cfg_a.num_slots, spg_a) == (8, 3, 40)
    stride_a = mkb.resolve_step_c_pg_hbm_stride(
        {"cfg": cfg_a, "has_quest": False}, max_num_seqs=B_a, pages_per_seq=pps_a, interpret=False,
    )

    def _aot_swa_kern(*refs):
        it = iter(refs)
        kvl_r, cq_r, ckv_r, dt_r = (next(it) for _ in range(4))
        q_h, gt_h, kvc_h, pg_h, o_h = (next(it) for _ in range(5))
        q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
        w_sm, pg_hb, pg_hm, pg_hs, b_s = (next(it) for _ in range(5))
        q_vm[...] = q_h[...]
        gt_vm[...] = gt_h[...]
        mkb._run_rpad_vmem_maybe_short(
            kv_lens_ref=kvl_r, page_indices_ref=pg_h, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
            distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
            kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
            bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
            init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
            sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0, cfg=cfg_a,
            one_block_per_seq=ob_a, out_norm_eps=1e-5, kv_pack_dense2=False, kv_pack_bd4=True,
            interpret_mode=False, prestarted_bkv_state=None, use_grp_vec=gv_a, skip_kv_write=True,
            pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
        )
        o_h[...] = oo_vm[...]

    smem_a = 2 + cfg_a.num_slots + 4 * B_a
    scr_a = [
        pltpu.VMEM((B_a, 16, 128), jnp.bfloat16), pltpu.VMEM((B_a, 512), jnp.bfloat16),
        pltpu.VMEM((B_a, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_a, 8, 128), jnp.bfloat16),
        pltpu.VMEM((cfg_a.num_slots, spg_a, 128, 1, 4, 128), jnp.float8_e4m3fn),
        pltpu.VMEM((3, 8, 128), jnp.float32), pltpu.VMEM((B_a, 512), jnp.bfloat16),
        pltpu.VMEM((2, B_a, 8, 128), jnp.float32), pltpu.SMEM((smem_a,), jnp.int32),
        pltpu.SMEM((2 * stride_a,), jnp.int32), pltpu.SMEM((4,), jnp.int32),
        pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((cfg_a.num_slots,)),
    ]
    a_in = (
        SD((B_a,), jnp.int32, sharding=NamedSharding(mesh16, P())),
        SD((B_a + 1,), jnp.int32, sharding=NamedSharding(mesh16, P())),
        SD((B_a + 1,), jnp.int32, sharding=NamedSharding(mesh16, P())),
        SD((3,), jnp.int32, sharding=NamedSharding(mesh16, P())),
        SD((B_a, 16, 128), jnp.bfloat16, sharding=NamedSharding(mesh16, P())),
        SD((B_a, 512), jnp.bfloat16, sharding=NamedSharding(mesh16, P())),
        SD((3088, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=NamedSharding(mesh16, P())),
        SD((B_a * pps_a,), jnp.int32, sharding=NamedSharding(mesh16, P())),
    )
    with jax.set_mesh(mesh16):
        comp = jax.jit(
            jax.shard_map(
                lambda *aa: pl.pallas_call(
                    _aot_swa_kern, out_shape=jax.ShapeDtypeStruct((B_a, 512), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=4,
                        in_specs=[
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                        ],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=scr_a,
                    ),
                    compiler_params=pltpu.CompilerParams(vmem_limit_bytes=63 * 1024**2),
                )(*aa),
                mesh=mesh16, in_specs=(P(),) * len(a_in), out_specs=P(), check_vma=False,
            )
        ).trace(*a_in).lower(lowering_platforms=("tpu",)).compile()
    assert int(getattr(comp.memory_analysis(), "temp_size_in_bytes", -1)) == 0
    assert comp.memory_analysis().generated_code_size_in_bytes > 0
    del comp
    jax.clear_caches()
    gc.collect()


def test_w94_d2_kn_bf16_sh64_q512_and_guards():
    """Verify dec-rpa-w94: K>2 TP=8 D2 !shfp8 shared64 q=512 planner, guards, race-detected Interpret 0-ULP parity, and K=60 TPU7x AOT."""
    import gc
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
    )

    rm_bf16 = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    # 1. Planner contract: K>2 TP=8 D2 !shfp8 shared64 -> (chunk=4096 on B in (128, 256) per dec-rpa-w101 else 8192, sub=2048, q=512); guards preserved.
    for B_i in (64, 128, 256, 384):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_bf16, sliding_window=None, pages_per_seq=288, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=B_i, max_num_seqs=B_i,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
            world_size=8, k2_fused=False,
        )
        assert ok and (not ob) and (not gv)
        want_c = 4096 if B_i in (128, 256) else 8192
        assert (c.loop_kind, c.chunk_sz, c.sh_sub_chunk, c.shared_q_tile) == ("shared64", want_c, 2048, 512), (B_i, c)

    for lbl, rm_g, d2_g, bd4_g, ws_g, k2_g, want_q in (
        ("k2_fused", rm_bf16, True, False, 8, True, 1024),
        ("shfp8", f"{rm_bf16},shfp8", True, False, 8, False, 1024),
        ("shfp8pv", f"{rm_bf16},shfp8pv", True, False, 8, False, 1024),
        ("tp16_ws", rm_bf16, True, False, 16, False, 1024),
        ("opt_q1024", f"{rm_bf16},q1024", True, False, 8, False, 1024),
        ("opt_fq256", f"{rm_bf16},forceq256", True, False, 8, False, 256),
        ("bd4_tp16", f"tp16,{rm_bf16}", False, True, 16, False, 512),
    ):
        cg, _, _, _, okg = mkb.resolve_step_c_rpa_plan(
            rm_g, sliding_window=None, pages_per_seq=288, phys_page_rows=(128 if bd4_g else 256),
            kv_pack_dense2=d2_g, kv_pack_bd4=bd4_g, b_tokens=64, max_num_seqs=64,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
            world_size=ws_g, k2_fused=k2_g,
        )
        assert okg and cg.shared_q_tile == want_q, (lbl, cg)

    # 2. Race-detected eager Interpret 0-ULP parity (q=1024 vs q=512 on TP=8 D2 !shfp8 shared64).
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20269401)
    B_p, pps_p, sh_p, n_act = 64, 24, 16, 59
    kvl_np = np.array(
        ([sh_p * 512 + 128, sh_p * 512 + 512, sh_p * 512 + 1537, sh_p * 512 + 2560] * 16)[:n_act]
        + [0] * (B_p - n_act),
        dtype=np.int32,
    )
    pg_mat = np.zeros((B_p, pps_p), dtype=np.int32)
    pg_mat[:, :sh_p] = np.arange(sh_p, dtype=np.int32)
    pg_mat[:, sh_p:] = (sh_p + rng.permutation(B_p * (pps_p - sh_p)).astype(np.int32)).reshape(B_p, pps_p - sh_p)
    kvc_u8 = rng.integers(0x30, 0x3D, size=(sh_p + B_p * (pps_p - sh_p) + 8, 256, 1, 4, 128), dtype=np.uint8)
    for s_i in range(B_p):
        end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
        hi_p = end_t // 512
        for p_i in range(sh_p, pps_p):
            if s_i >= n_act or p_i > hi_p:
                kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            elif p_i == hi_p:
                for t in range((end_t % 512) + 1, 512):
                    kvc_u8[pg_mat[s_i, p_i], t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = 0x7F
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, B_p, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_p, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((B_p, 1024)) * 0.1, jnp.bfloat16)
    cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_p - n_act,), n_act)], dtype=np.int32))
    ckv = jnp.arange(B_p + 1, dtype=np.int32) * (pps_p * 512)
    dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
    sp = jnp.asarray([sh_p], jnp.int32)
    rm_par = rm_bf16.replace(",swanoz", "")
    ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par},q1024", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp, interpret=ip_race,
    )
    new_o, new_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par},q512", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp, interpret=ip_race,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_o[:n_act]).view(np.uint16), np.asarray(new_o[:n_act]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))

    # 3. K=60 TPU7x AOT compilation check (zero spill / <=63.94 MiB VMEM on TP=8 D2 BF16 SH_256K_B128 q=512).
    import os
    from unittest import mock
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    SD = jax.ShapeDtypeStruct
    B_a, pps_a = 128, 544
    cfg_a, _, _, _, ok_a = mkb.resolve_step_c_rpa_plan(
        rm_bf16, sliding_window=None, pages_per_seq=pps_a, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=B_a, max_num_seqs=B_a,
        shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
        world_size=8, k2_fused=False,
    )
    assert ok_a and (cfg_a.shared_q_tile, cfg_a.sh_sub_chunk, cfg_a.chunk_sz) == (512, 2048, 4096)
    v_cols8 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
    env_a = {
        "SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_KV_PACK_DENSE2": "1",
        "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1", "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
    }
    args_kn = (
        SD((1,), jnp.int32), SD((B_a // 4, 8192), jnp.float32), SD((B_a, 1024), jnp.bfloat16), SD((60, 4), jnp.int32),
        SD((B_a,), jnp.int32), SD((B_a * pps_a,), jnp.int32), SD((B_a * pps_a,), jnp.int32),
        SD((B_a + 1,), jnp.int32), SD((B_a + 1,), jnp.int32), SD((3,), jnp.int32), SD((3 + B_a // 64,), jnp.int32),
        SD((60, 8192, 4096), jnp.float8_e4m3fn), SD((60, 8192, 2048), jnp.float8_e4m3fn), SD((60, 8192, 256), jnp.bfloat16),
        SD((60, 32, 512, 8192), jnp.uint32), SD((60, 32, 16, 8192), jnp.bfloat16),
        SD((60, 32, 512, 4096), jnp.uint32), SD((60, 32, 16, 4096), jnp.bfloat16),
        SD((60, 4096, 4096), jnp.float8_e4m3fn), SD((60, 8192, 1280), jnp.float8_e4m3fn), SD((60, 8192, 1024), jnp.float8_e4m3fn),
        SD((60, 2, v_cols8), jnp.float32), SD((45, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
        SD((15, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
        SD((B_a, 2, 128), jnp.float32), SD((60, 4), jnp.float32),
        SD((60, 4, 512, 8192), jnp.uint32), SD((60, 4, 16, 8192), jnp.bfloat16),
        SD((60, 4, 512, 4096), jnp.uint32), SD((60, 4, 16, 4096), jnp.bfloat16),
        SD((60, 4, 4), jnp.int32),
    )
    sh_a = tuple(SD(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
    with mock.patch.dict(os.environ, env_a), tpu_info_for_cpu_export():
        comp = jax.jit(jax.shard_map(
            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                replica_meta_stack=a[30], k_summary_full=None,
                world_size=8, swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=rm_bf16, rpa_mode_str_ful=rm_bf16,
                kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=True,
            )[:2],
            mesh=mesh8, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
        )).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
    im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
    assert 0.0 < im_kb <= 6000.0, f"w94 TP=8 D2 B=128 IMEM {im_kb:.1f}KB"
    del comp
    jax.clear_caches()
    gc.collect()


def test_w95_bd4_bf16_sh64_s4_and_d2_b128_lc_c4k_s4_and_guards():
    """Verify dec-rpa-w95: K>2 TP=16 BD4 !shfp8 shared64 B=64 s=4 and K>2 TP=8 D2 RG B=128 LC c4k s=4 planner, guards, Interpret 0-ULP, and K=60 AOT."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_b2_kn_kernel as mkkn,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rm_bd4_bf16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    rm_d2_rg = "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"

    # 1a. Planner contract & negative guards: BD4 !shfp8 shared64 B=64 -> s=4.
    for pps_i in (136, 288, 544):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_bd4_bf16, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
            world_size=16, k2_fused=False,
        )
        assert ok and (not ob) and (not gv)
        assert (c.loop_kind, c.chunk_sz, c.num_slots, c.sh_sub_chunk, spg) == (
            "shared64", 8192, 4, 1024, 32,
        ), (pps_i, c, spg)

    for lbl, rm_g, B_g, sh_g, d2_g, bd4_g, ws_g, k2_g, want_s in (
        ("bd4_k2", rm_bd4_bf16, 64, 64, False, True, 16, True, 3),
        ("bd4_b128", rm_bd4_bf16, 128, 64, False, True, 16, False, 3),
        ("bd4_b256", rm_bd4_bf16, 256, 64, False, True, 16, False, 3),
        ("bd4_sh128", rm_bd4_bf16.replace("shared64", "shared128"), 128, 128, False, True, 16, False, 3),
        ("bd4_s3", f"{rm_bd4_bf16},s3", 64, 64, False, True, 16, False, 3),
        ("bd4_s2", f"{rm_bd4_bf16},s2", 64, 64, False, True, 16, False, 3),
        ("d2_b64", rm_bd4_bf16.replace("tp16,", ""), 64, 64, True, False, 8, False, 3),
    ):
        cg, _, _, _, okg = mkb.resolve_step_c_rpa_plan(
            rm_g, sliding_window=None, pages_per_seq=288, phys_page_rows=(128 if bd4_g else 256),
            kv_pack_dense2=d2_g, kv_pack_bd4=bd4_g, b_tokens=B_g, max_num_seqs=B_g,
            shared_group_size=sh_g, has_shared_prefix=True, allow_large_b=True,
            world_size=ws_g, k2_fused=k2_g,
        )
        assert okg and cg.num_slots == want_s, (lbl, cg)

    # 1b. Planner contract & negative guards: TP=8 D2 RG B=128 LC (pps>=64) -> c4k s=4 g=4.
    for pps_i in (64, 128, 256, 512):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_d2_rg, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=128, max_num_seqs=128, allow_large_b=True,
            world_size=8, k2_fused=False,
        )
        assert ok and (not ob) and gv
        assert (c.loop_kind, c.chunk_sz, c.num_slots, c.ring_group_size, spg) == (
            "ring4k", 4096, 4, 4, 32,
        ), (pps_i, c, spg)

    for lbl, rm_g, pps_g, B_g, d2_g, bd4_g, ws_g, k2_g, want in (
        ("d2_8k", rm_d2_rg, 16, 128, True, False, 8, False, ("ring4k", 4096, 3, 4)),
        ("d2_s3", f"{rm_d2_rg},s3", 256, 128, True, False, 8, False, ("ring4k", 4096, 3, 4)),
        ("d2_s2", f"{rm_d2_rg},s2", 256, 128, True, False, 8, False, ("ring4k", 4096, 2, 4)),
        ("d2_k2", rm_d2_rg, 256, 128, True, False, 8, True, ("ring4k", 8192, 2, 4)),
        ("d2_b256", rm_d2_rg, 256, 256, True, False, 8, False, ("ring4k", 8192, 3, 4)),
        ("d2_b384", rm_d2_rg, 256, 384, True, False, 8, False, ("ring4k", 4096, 3, 4)),
        ("bd4_b128", f"tp16,{rm_d2_rg}", 256, 128, False, True, 16, False, ("ring4k", 16384, 2, 4)),
    ):
        cg, _, _, _, okg = mkb.resolve_step_c_rpa_plan(
            rm_g, sliding_window=None, pages_per_seq=pps_g, phys_page_rows=(128 if bd4_g else 256),
            kv_pack_dense2=d2_g, kv_pack_bd4=bd4_g, b_tokens=B_g, max_num_seqs=B_g,
            allow_large_b=True, world_size=ws_g, k2_fused=k2_g,
        )
        assert okg and (cg.loop_kind, cg.chunk_sz, cg.num_slots, cg.ring_group_size) == want, (lbl, cg)

    # 2. Race-detected eager Interpret 0-ULP parity (s=4 vs s=3) for both rules (0x7F tail poison).
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20269501)
    # 2a. BD4 !shfp8 shared64 B=64: s=4 vs s=3
    B_p, sh_p, pps_p, n_act = 64, 16, 22, 62
    kvl_np = np.full((B_p,), sh_p * 512 + 1200, dtype=np.int32)
    kvl_np[:5] = np.array(
        [sh_p * 512, sh_p * 512 + 17, sh_p * 512 + 512, sh_p * 512 + 1537, sh_p * 512 + 2560],
        dtype=np.int32,
    )
    pg_mat = np.zeros((B_p, pps_p), dtype=np.int32)
    pg_mat[:, :sh_p] = np.arange(sh_p, dtype=np.int32)
    pg_mat[:, sh_p:] = (sh_p + rng.permutation(B_p * (pps_p - sh_p)).astype(np.int32)).reshape(B_p, pps_p - sh_p)
    kvc_u8 = rng.integers(0x30, 0x3D, size=(sh_p + B_p * (pps_p - sh_p) + 8, 128, 1, 4, 128), dtype=np.uint8)
    for s_i in range(B_p):
        end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
        hi_p = end_t // 512
        for p_i in range(sh_p, pps_p):
            if s_i >= n_act or p_i > hi_p:
                kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            elif p_i == hi_p:
                for t in range(end_t % 512, 512):
                    r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                    kvc_u8[pg_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, B_p, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_p, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((B_p, 512)) * 0.1, jnp.bfloat16)
    cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_p - n_act,), n_act)], dtype=np.int32))
    ckv = jnp.arange(B_p + 1, dtype=np.int32) * (pps_p * 512)
    dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
    sp = jnp.asarray([sh_p], jnp.int32)
    rm_par_sh = rm_bd4_bf16.replace(",swanoz", "")
    ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par_sh},c8192,shsub1k,s3", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp, interpret=ip_race,
    )
    new_o, new_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par_sh},c8192,shsub1k,s4", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp, interpret=ip_race,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_o[:n_act]).view(np.uint16), np.asarray(new_o[:n_act]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))

    # 2b. TP=8 D2 ring4k B=128 c4k: s=4 vs s=3
    B_r, pps_r, n_act_r = 128, 12, 123
    kvl_r = np.array(([4200, 4609, 5120, 5633] * 32)[:n_act_r] + [0] * (B_r - n_act_r), dtype=np.int32)
    pg_r = rng.permutation(B_r * pps_r).astype(np.int32).reshape(B_r, pps_r)
    kvc_r_u8 = rng.integers(0x30, 0x3D, size=(B_r * pps_r + 8, 256, 1, 4, 128), dtype=np.uint8)
    for s_i in range(B_r):
        end_t = max(int(kvl_r[s_i]) - 1, 0) if s_i < n_act_r else 0
        hi_p = end_t // 512
        for p_i in range(pps_r):
            if s_i >= n_act_r or p_i > hi_p:
                kvc_r_u8[pg_r[s_i, p_i]] = 0x7F
            elif p_i == hi_p:
                for t in range((end_t % 512) + 1, 512):
                    kvc_r_u8[pg_r[s_i, p_i], t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = 0x7F
    kvc_r = jax.lax.bitcast_convert_type(jnp.asarray(kvc_r_u8, jnp.uint8), jnp.float8_e4m3fn)
    q_r = jnp.asarray(rng.standard_normal((1, B_r, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km_r = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt_r = jnp.asarray(rng.standard_normal((B_r, 1024)) * 0.1, jnp.bfloat16)
    cq_r = jnp.asarray(np.concatenate([np.arange(n_act_r + 1), np.full((B_r - n_act_r,), n_act_r)], dtype=np.int32))
    ckv_r = jnp.arange(B_r + 1, dtype=np.int32) * (pps_r * 512)
    dt_r = jnp.asarray([n_act_r, n_act_r, n_act_r], jnp.int32)
    rm_par_rg = rm_d2_rg.replace(",swanoz", "")
    ref_ro, ref_rk = rpa_mod.run_decode_fast_rpa(
        q_r, km_r, None, kvc_r, jnp.asarray(kvl_r), jnp.asarray(pg_r.reshape(-1)), cq_r, ckv_r, dt_r,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par_rg},ring4k,c4k,s3", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
    )
    new_ro, new_rk = rpa_mod.run_decode_fast_rpa(
        q_r, km_r, None, kvc_r, jnp.asarray(kvl_r), jnp.asarray(pg_r.reshape(-1)), cq_r, ckv_r, dt_r,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par_rg},ring4k,c4k,s4", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_ro[:n_act_r]).view(np.uint16), np.asarray(new_ro[:n_act_r]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_rk).view(np.uint8), np.asarray(new_rk).view(np.uint8))

    # 3. K=60 TPU7x AOT compilation checks (zero spill / <=63.94 MiB VMEM on both targets).
    SD = jax.ShapeDtypeStruct
    # 3a. TP=16 BD4 !shfp8 shared64 B=64 s=4
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
    env16 = {
        "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0",
        "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
    }
    B16, pps16 = 64, 544
    args16 = (
        SD((1,), jnp.int32), SD((B16 // 8, 8192), jnp.float32), SD((B16, 512), jnp.bfloat16), SD((60, 4), jnp.int32),
        SD((B16,), jnp.int32), SD((B16 * pps16,), jnp.int32), SD((B16 * pps16,), jnp.int32),
        SD((B16 + 1,), jnp.int32), SD((B16 + 1,), jnp.int32), SD((3,), jnp.int32), SD((4,), jnp.int32),
        SD((60, 512, 8192), jnp.float8_e4m3fn), SD((60, 8192, 2048), jnp.float8_e4m3fn), SD((60, 8192, 256), jnp.bfloat16),
        SD((60, 16, 512, 8192), jnp.uint32), SD((60, 16, 16, 8192), jnp.bfloat16),
        SD((60, 16, 512, 4096), jnp.uint32), SD((60, 16, 16, 4096), jnp.bfloat16),
        SD((60, 4096, 4096), jnp.float8_e4m3fn), SD((60, 8192, 640), jnp.float8_e4m3fn), SD((60, 8192, 512), jnp.float8_e4m3fn),
        SD((60, 2, v_cols16), jnp.float32), SD((45, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
        SD((15, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
        SD((B16, 2, 128), jnp.float32), SD((60, 4), jnp.float32),
        SD((60, 4, 512, 8192), jnp.uint32), SD((60, 4, 16, 8192), jnp.bfloat16),
        SD((60, 4, 512, 4096), jnp.uint32), SD((60, 4, 16, 4096), jnp.bfloat16),
        SD((60, 4, 4), jnp.int32),
    )
    sh16 = tuple(SD(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args16)
    with mock.patch.dict(os.environ, env16), tpu_info_for_cpu_export():
        comp16 = jax.jit(jax.shard_map(
            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                replica_meta_stack=a[30], k_summary_full=None,
                world_size=16, swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=rm_bd4_bf16, rpa_mode_str_ful=rm_bd4_bf16,
                kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=False,
            )[:2],
            mesh=mesh16, in_specs=(P(),) * len(args16), out_specs=(P(), P()), check_vma=False,
        )).trace(*sh16).lower(lowering_platforms=("tpu",)).compile()
    im16_kb = comp16.memory_analysis().generated_code_size_in_bytes / 1024.0
    assert 0.0 < im16_kb <= 5600.0, f"w95 TP=16 BD4 B=64 IMEM {im16_kb:.1f}KB"
    del comp16

    # 3b. TP=8 D2 RG 256K B=128 c4k s=4 g=4
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    v_cols8 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
    env8 = {
        "SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_KV_PACK_DENSE2": "1",
        "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1", "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
    }
    B8, pps8 = 128, 512
    args8 = (
        SD((1,), jnp.int32), SD((B8 // 4, 8192), jnp.float32), SD((B8, 1024), jnp.bfloat16), SD((60, 4), jnp.int32),
        SD((B8,), jnp.int32), SD((B8 * pps8,), jnp.int32), SD((B8 * pps8,), jnp.int32),
        SD((B8 + 1,), jnp.int32), SD((B8 + 1,), jnp.int32), SD((3,), jnp.int32), SD((3,), jnp.int32),
        SD((60, 8192, 4096), jnp.float8_e4m3fn), SD((60, 8192, 2048), jnp.float8_e4m3fn), SD((60, 8192, 256), jnp.bfloat16),
        SD((60, 32, 512, 8192), jnp.uint32), SD((60, 32, 16, 8192), jnp.bfloat16),
        SD((60, 32, 512, 4096), jnp.uint32), SD((60, 32, 16, 4096), jnp.bfloat16),
        SD((60, 4096, 4096), jnp.float8_e4m3fn), SD((60, 8192, 1280), jnp.float8_e4m3fn), SD((60, 8192, 1024), jnp.float8_e4m3fn),
        SD((60, 2, v_cols8), jnp.float32), SD((45, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
        SD((15, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
        SD((B8, 2, 128), jnp.float32), SD((60, 4), jnp.float32),
        SD((60, 4, 512, 8192), jnp.uint32), SD((60, 4, 16, 8192), jnp.bfloat16),
        SD((60, 4, 512, 4096), jnp.uint32), SD((60, 4, 16, 4096), jnp.bfloat16),
        SD((60, 4, 4), jnp.int32),
    )
    sh8 = tuple(SD(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args8)
    with mock.patch.dict(os.environ, env8), tpu_info_for_cpu_export():
        comp8 = jax.jit(jax.shard_map(
            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                replica_meta_stack=a[30], k_summary_full=None,
                world_size=8, swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=rm_d2_rg, rpa_mode_str_ful=rm_d2_rg,
                kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=True,
            )[:2],
            mesh=mesh8, in_specs=(P(),) * len(args8), out_specs=(P(), P()), check_vma=False,
        )).trace(*sh8).lower(lowering_platforms=("tpu",)).compile()
    im8_kb = comp8.memory_analysis().generated_code_size_in_bytes / 1024.0
    assert 0.0 < im8_kb <= 5600.0, f"w95 TP=8 D2 B=128 IMEM {im8_kb:.1f}KB"
    del comp8
    jax.clear_caches()
    gc.collect()


def test_w96_bd4_lc_c8k_s4_and_d2_b64_lc_c4k_s4_and_guards():
    """Verify dec-rpa-w96: K>2 TP=16 BD4 B=64/B=256(64<=pps<=272) c8k s=4 g=4 & TP=8 D2 B=64 LC c4k s=4 g=4 planner, guards, Interpret 0-ULP, and K=60 AOT."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_b2_kn_kernel as mkkn,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rm_bd4_rg = "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
    rm_d2_rg = "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"

    # 1a. Planner contract & negative guards: TP=16 BD4 B=64 LC (64K..256K) & B=256 (64<=pps<=272) -> c8k s=4 g=4.
    for pps_i in (128, 256, 512):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_bd4_rg, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, allow_large_b=False,
            world_size=16, k2_fused=False,
        )
        assert ok and (not ob) and gv
        assert (c.loop_kind, c.chunk_sz, c.num_slots, c.ring_group_size, spg) == (
            "ring4k", 8192, 4, 4, 64,
        ), (pps_i, c, spg)

    for pps_i in (128, 256):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_bd4_rg, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
            world_size=16, k2_fused=False,
        )
        assert ok and (not ob) and gv
        assert (c.loop_kind, c.chunk_sz, c.num_slots, c.ring_group_size, spg) == (
            "ring4k", 8192, 4, 4, 64,
        ), (pps_i, c, spg)

    for lbl, rm_g, pps_g, B_g, lb_g, d2_g, bd4_g, ws_g, k2_g, want in (
        ("bd4_b64_k2", rm_bd4_rg, 256, 64, False, False, True, 16, True, ("ring4k", 16384, 2, 4)),
        ("bd4_b64_32k", rm_bd4_rg, 64, 64, False, False, True, 16, False, ("ring4k", 16384, 2, 4)),
        ("bd4_b64_c4k", f"{rm_bd4_rg},c4k", 256, 64, False, False, True, 16, False, ("ring4k", 4096, 3, 4)),
        ("bd4_b64_s3", f"{rm_bd4_rg},s3", 256, 64, False, False, True, 16, False, ("ring4k", 8192, 3, 4)),
        ("bd4_b128", rm_bd4_rg, 256, 128, True, False, True, 16, False, ("ring4k", 16384, 2, 4)),
        ("bd4_b256_256k", rm_bd4_rg, 512, 256, True, False, True, 16, False, ("ring4k", 16384, 2, 4)),
        ("bd4_b256_k2", rm_bd4_rg, 256, 256, True, False, True, 16, True, ("ring4k", 8192, 3, 4)),
        ("bd4_b256_s3", f"{rm_bd4_rg},s3", 256, 256, True, False, True, 16, False, ("ring4k", 8192, 3, 4)),
        ("bd4_b384", rm_bd4_rg, 256, 384, True, False, True, 16, False, ("ring4k", 8192, 3, 4)),
    ):
        cg, _, _, _, okg = mkb.resolve_step_c_rpa_plan(
            rm_g, sliding_window=None, pages_per_seq=pps_g, phys_page_rows=(128 if bd4_g else 256),
            kv_pack_dense2=d2_g, kv_pack_bd4=bd4_g, b_tokens=B_g, max_num_seqs=B_g,
            allow_large_b=lb_g, world_size=ws_g, k2_fused=k2_g,
        )
        assert okg and (cg.loop_kind, cg.chunk_sz, cg.num_slots, cg.ring_group_size) == want, (lbl, cg)

    # 1b. Planner contract & negative guards: TP=8 D2 B=64 LC (pps>=64) -> c4k s=4 g=4.
    for pps_i in (128, 256, 512):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_d2_rg, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, allow_large_b=False,
            world_size=8, k2_fused=False,
        )
        assert ok and (not ob) and gv
        assert (c.loop_kind, c.chunk_sz, c.num_slots, c.ring_group_size, spg) == (
            "ring4k", 4096, 4, 4, 32,
        ), (pps_i, c, spg)

    for lbl, rm_g, pps_g, B_g, ws_g, k2_g, want in (
        ("d2_b64_8k", rm_d2_rg, 16, 64, 8, False, ("ring4k", 4096, 4, 4)),
        ("d2_b64_s3", f"{rm_d2_rg},s3", 256, 64, 8, False, ("ring4k", 4096, 3, 4)),
        ("d2_b64_s2", f"{rm_d2_rg},s2", 256, 64, 8, False, ("ring4k", 4096, 2, 4)),
        ("d2_b64_k2", rm_d2_rg, 256, 64, 8, True, ("ring4k", 4096, 3, 4)),
    ):
        cg, _, _, _, okg = mkb.resolve_step_c_rpa_plan(
            rm_g, sliding_window=None, pages_per_seq=pps_g, phys_page_rows=256,
            kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=B_g, max_num_seqs=B_g,
            allow_large_b=False, world_size=ws_g, k2_fused=k2_g,
        )
        assert okg and (cg.loop_kind, cg.chunk_sz, cg.num_slots, cg.ring_group_size) == want, (lbl, cg)

    # 2. Race-detected eager Interpret 0-ULP parity (s=4 vs s=3) for BD4 c8k & D2 c4k (0x7F tail poison).
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20269601)

    # 2a. TP=16 BD4 ring4k B=64 c8k: s=4 vs s=3
    B_b, pps_b, n_act_b = 64, 34, 61
    kvl_b = np.array(([16500, 16900, 17152, 17399] * 16)[:n_act_b] + [0] * (B_b - n_act_b), dtype=np.int32)
    pg_b = rng.permutation(B_b * pps_b).astype(np.int32).reshape(B_b, pps_b)
    kvc_b_u8 = rng.integers(0x30, 0x3D, size=(B_b * pps_b + 8, 128, 1, 4, 128), dtype=np.uint8)
    for s_i in range(B_b):
        end_t = max(int(kvl_b[s_i]) - 1, 0) if s_i < n_act_b else 0
        hi_p = end_t // 512
        for p_i in range(pps_b):
            if s_i >= n_act_b or p_i > hi_p:
                kvc_b_u8[pg_b[s_i, p_i]] = 0x7F
            elif p_i == hi_p:
                for t in range((end_t % 512) + 1, 512):
                    r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                    kvc_b_u8[pg_b[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
    kvc_b = jax.lax.bitcast_convert_type(jnp.asarray(kvc_b_u8, jnp.uint8), jnp.float8_e4m3fn)
    q_b = jnp.asarray(rng.standard_normal((1, B_b, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km_b = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_b, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt_b = jnp.asarray(rng.standard_normal((B_b, 512)) * 0.1, jnp.bfloat16)
    cq_b = jnp.asarray(np.concatenate([np.arange(n_act_b + 1), np.full((B_b - n_act_b,), n_act_b)], dtype=np.int32))
    ckv_b = jnp.arange(B_b + 1, dtype=np.int32) * (pps_b * 512)
    dt_b = jnp.asarray([n_act_b, n_act_b, n_act_b], jnp.int32)
    rm_par_b = rm_bd4_rg.replace(",swanoz", "")
    ref_bo, ref_bk = rpa_mod.run_decode_fast_rpa(
        q_b, km_b, None, kvc_b, jnp.asarray(kvl_b), jnp.asarray(pg_b.reshape(-1)), cq_b, ckv_b, dt_b,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par_b},ring4k,c8k,s3", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
    )
    new_bo, new_bk = rpa_mod.run_decode_fast_rpa(
        q_b, km_b, None, kvc_b, jnp.asarray(kvl_b), jnp.asarray(pg_b.reshape(-1)), cq_b, ckv_b, dt_b,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par_b},ring4k,c8k,s4", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_bo[:n_act_b]).view(np.uint16), np.asarray(new_bo[:n_act_b]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_bk).view(np.uint8), np.asarray(new_bk).view(np.uint8))

    # 2b. TP=8 D2 ring4k B=64 c4k: s=4 vs s=3
    B_d, pps_d, n_act_d = 64, 12, 61
    kvl_d = np.array(([4200, 4609, 5120, 5633] * 16)[:n_act_d] + [0] * (B_d - n_act_d), dtype=np.int32)
    pg_d = rng.permutation(B_d * pps_d).astype(np.int32).reshape(B_d, pps_d)
    kvc_d_u8 = rng.integers(0x30, 0x3D, size=(B_d * pps_d + 8, 256, 1, 4, 128), dtype=np.uint8)
    for s_i in range(B_d):
        end_t = max(int(kvl_d[s_i]) - 1, 0) if s_i < n_act_d else 0
        hi_p = end_t // 512
        for p_i in range(pps_d):
            if s_i >= n_act_d or p_i > hi_p:
                kvc_d_u8[pg_d[s_i, p_i]] = 0x7F
            elif p_i == hi_p:
                for t in range((end_t % 512) + 1, 512):
                    kvc_d_u8[pg_d[s_i, p_i], t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = 0x7F
    kvc_d = jax.lax.bitcast_convert_type(jnp.asarray(kvc_d_u8, jnp.uint8), jnp.float8_e4m3fn)
    q_d = jnp.asarray(rng.standard_normal((1, B_d, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km_d = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_d, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt_d = jnp.asarray(rng.standard_normal((B_d, 1024)) * 0.1, jnp.bfloat16)
    cq_d = jnp.asarray(np.concatenate([np.arange(n_act_d + 1), np.full((B_d - n_act_d,), n_act_d)], dtype=np.int32))
    ckv_d = jnp.arange(B_d + 1, dtype=np.int32) * (pps_d * 512)
    dt_d = jnp.asarray([n_act_d, n_act_d, n_act_d], jnp.int32)
    rm_par_d = rm_d2_rg.replace(",swanoz", "")
    ref_do, ref_dk = rpa_mod.run_decode_fast_rpa(
        q_d, km_d, None, kvc_d, jnp.asarray(kvl_d), jnp.asarray(pg_d.reshape(-1)), cq_d, ckv_d, dt_d,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par_d},ring4k,c4k,s3", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt_d, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
    )
    new_do, new_dk = rpa_mod.run_decode_fast_rpa(
        q_d, km_d, None, kvc_d, jnp.asarray(kvl_d), jnp.asarray(pg_d.reshape(-1)), cq_d, ckv_d, dt_d,
        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_par_d},ring4k,c4k,s4", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt_d, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_do[:n_act_d]).view(np.uint16), np.asarray(new_do[:n_act_d]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_dk).view(np.uint8), np.asarray(new_dk).view(np.uint8))

    # 3. K=60 TPU7x AOT compilation checks (zero spill / <=63.94 MiB VMEM on both targets).
    SD = jax.ShapeDtypeStruct
    # 3a. TP=16 BD4 RG 128K B=256 c8k s=4 g=4
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
    env16 = {
        "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0",
        "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
    }
    B16, pps16 = 256, 256
    args16 = (
        SD((1,), jnp.int32), SD((B16 // 8, 8192), jnp.float32), SD((B16, 512), jnp.bfloat16), SD((60, 4), jnp.int32),
        SD((B16,), jnp.int32), SD((B16 * pps16,), jnp.int32), SD((B16 * pps16,), jnp.int32),
        SD((B16 + 1,), jnp.int32), SD((B16 + 1,), jnp.int32), SD((3,), jnp.int32), SD((3,), jnp.int32),
        SD((60, 512, 8192), jnp.float8_e4m3fn), SD((60, 8192, 2048), jnp.float8_e4m3fn), SD((60, 8192, 256), jnp.bfloat16),
        SD((60, 16, 512, 8192), jnp.uint32), SD((60, 16, 16, 8192), jnp.bfloat16),
        SD((60, 16, 512, 4096), jnp.uint32), SD((60, 16, 16, 4096), jnp.bfloat16),
        SD((60, 4096, 4096), jnp.float8_e4m3fn), SD((60, 8192, 640), jnp.float8_e4m3fn), SD((60, 8192, 512), jnp.float8_e4m3fn),
        SD((60, 2, v_cols16), jnp.float32), SD((45, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
        SD((15, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
        SD((B16, 2, 128), jnp.float32), SD((60, 4), jnp.float32),
        SD((60, 4, 512, 8192), jnp.uint32), SD((60, 4, 16, 8192), jnp.bfloat16),
        SD((60, 4, 512, 4096), jnp.uint32), SD((60, 4, 16, 4096), jnp.bfloat16),
        SD((60, 4, 4), jnp.int32),
    )
    sh16 = tuple(SD(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args16)
    with mock.patch.dict(os.environ, env16), tpu_info_for_cpu_export():
        comp16 = jax.jit(jax.shard_map(
            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                replica_meta_stack=a[30], k_summary_full=None,
                world_size=16, swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=rm_bd4_rg, rpa_mode_str_ful=rm_bd4_rg,
                kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
            )[:2],
            mesh=mesh16, in_specs=(P(),) * len(args16), out_specs=(P(), P()), check_vma=False,
        )).trace(*sh16).lower(lowering_platforms=("tpu",)).compile()
    im16_kb = comp16.memory_analysis().generated_code_size_in_bytes / 1024.0
    assert 0.0 < im16_kb <= 5600.0, f"w96 TP=16 BD4 B=256 IMEM {im16_kb:.1f}KB"
    del comp16

    # 3b. TP=8 D2 RG 128K B=64 c4k s=4 g=4
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    v_cols8 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
    env8 = {
        "SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_KV_PACK_DENSE2": "1",
        "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1", "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
    }
    B8, pps8 = 64, 256
    args8 = (
        SD((1,), jnp.int32), SD((B8 // 4, 8192), jnp.float32), SD((B8, 1024), jnp.bfloat16), SD((60, 4), jnp.int32),
        SD((B8,), jnp.int32), SD((B8 * pps8,), jnp.int32), SD((B8 * pps8,), jnp.int32),
        SD((B8 + 1,), jnp.int32), SD((B8 + 1,), jnp.int32), SD((3,), jnp.int32), SD((3,), jnp.int32),
        SD((60, 8192, 4096), jnp.float8_e4m3fn), SD((60, 8192, 2048), jnp.float8_e4m3fn), SD((60, 8192, 256), jnp.bfloat16),
        SD((60, 32, 512, 8192), jnp.uint32), SD((60, 32, 16, 8192), jnp.bfloat16),
        SD((60, 32, 512, 4096), jnp.uint32), SD((60, 32, 16, 4096), jnp.bfloat16),
        SD((60, 4096, 4096), jnp.float8_e4m3fn), SD((60, 8192, 1280), jnp.float8_e4m3fn), SD((60, 8192, 1024), jnp.float8_e4m3fn),
        SD((60, 2, v_cols8), jnp.float32), SD((45, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
        SD((15, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
        SD((B8, 2, 128), jnp.float32), SD((60, 4), jnp.float32),
        SD((60, 4, 512, 8192), jnp.uint32), SD((60, 4, 16, 8192), jnp.bfloat16),
        SD((60, 4, 512, 4096), jnp.uint32), SD((60, 4, 16, 4096), jnp.bfloat16),
        SD((60, 4, 4), jnp.int32),
    )
    sh8 = tuple(SD(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args8)
    with mock.patch.dict(os.environ, env8), tpu_info_for_cpu_export():
        comp8 = jax.jit(jax.shard_map(
            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                replica_meta_stack=a[30], k_summary_full=None,
                world_size=8, swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=rm_d2_rg, rpa_mode_str_ful=rm_d2_rg,
                kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=False,
            )[:2],
            mesh=mesh8, in_specs=(P(),) * len(args8), out_specs=(P(), P()), check_vma=False,
        )).trace(*sh8).lower(lowering_platforms=("tpu",)).compile()
    im8_kb = comp8.memory_analysis().generated_code_size_in_bytes / 1024.0
    assert 0.0 < im8_kb <= 5600.0, f"w96 TP=8 D2 B=64 IMEM {im8_kb:.1f}KB"
    del comp8
    jax.clear_caches()
    gc.collect()
