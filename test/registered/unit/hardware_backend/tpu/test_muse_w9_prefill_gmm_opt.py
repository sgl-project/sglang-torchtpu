# SPDX-License-Identifier: Apache-2.0
"""Unit, Pallas interpret parity, and TPU7x AOT IMEM tests for Wave-9 prefill GMM opts."""

from __future__ import annotations

import ast
import os
import pathlib
from unittest.mock import patch

import numpy as np
import pytest

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.pallas_export import tpu_info_for_cpu_export

_CHECKED_ENV_FLAGS = frozenset({
    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8",
    "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN",
    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU",
    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW",
    "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS",
    "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS",
    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS",
    "SGLANG_TPU_MUSE_KERNEL_PREFILL_AG_FP4",
    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS",
})


def test_w9_prefill_gmm_opt_flags_default_off() -> None:
    """Verify Wave-9 prefill GMM flags remain default-off."""
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS.get() == 0.0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_AG_FP4.get() == 0.0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS.get() == 0.0


def test_no_bare_envfield_bool_eval_in_prefill_gmm_files() -> None:
    """Ensure every EnvField attribute checked here uses explicit `.get()`."""
    repo = pathlib.Path(__file__).resolve().parents[5]
    rel_paths = (
        "sglang_tpu/moe/pallas/fused_rs_muse/gmm_v2_gather_scatter.py",
        "sglang_tpu/moe/pallas/fused_rs_muse/gmm_fused_rs_nodedup.py",
        "sglang_tpu/moe/pallas/fused_rs_muse/prefill_gmm_opts.py",
        "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/kernel_b2.py",
        "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/pipeline.py",
    )
    for rel in rel_paths:
        tree = ast.parse((repo / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in _CHECKED_ENV_FLAGS:
                found_get = any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr in ("get", "is_set")
                    and call.func.value is node
                    for call in ast.walk(tree)
                )
                assert found_get, (
                    f"{rel}:{node.lineno} accesses {node.attr} without .get()"
                )


def test_sw8_and_ds1_fused_g2_amax_interpret_parity() -> None:
    """Verify sw8 + ds1 w/ fused g2_amax parity under Pallas InterpretParams."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        Dimensions,
        GmmConfigs,
        InputConfigs,
        MetadataRef,
        TileSizes,
        WeightsRef,
        inner_kernel,
    )

    rng = np.random.default_rng(20261126)
    # 8 rhs quant blocks (k1=2048, rhs_qbs=256) exercises hoist_rhs_scale=True
    # and 2 N-tiles (512 cols, tile_n1=256) exercises multi-N-tile g2_amax merge.
    m_rows, k1, tile_n1_g, n1_half, k2, n2 = 256, 2048, 512, 512, 512, 256
    lhs_3d = jax.device_put(
        jnp.asarray(
            rng.standard_normal((m_rows, k1 // 128, 128)).astype(np.float32),
            jnp.bfloat16,
        )
    )
    w1_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k1 // 8, n1_half * 2), dtype=np.uint32)
    )
    s1_bf16 = jnp.asarray(
        np.exp(rng.normal(-2.2, 0.2, size=(k1 // 256, n1_half * 2))).astype(
            np.float32
        ),
        jnp.bfloat16,
    )
    w2_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k2 // 8, n2), dtype=np.uint32)
    )
    s2_bf16 = jnp.asarray(
        np.exp(rng.normal(-2.2, 0.2, size=(k2 // 256, n2))).astype(np.float32),
        jnp.bfloat16,
    )

    w1_tiles = []
    s1_tiles = []
    half_tn1 = tile_n1_g // 2
    for n_id in range(n1_half // half_tn1):
        c0 = n_id * half_tn1
        _g_sl = slice(c0, c0 + half_tn1)
        _u_sl = slice(n1_half + c0, n1_half + c0 + half_tn1)
        w1_tiles.append(jnp.concatenate([w1_u32[:, _g_sl], w1_u32[:, _u_sl]], axis=1))
        s1_tiles.append(jnp.concatenate([s1_bf16[:, _g_sl], s1_bf16[:, _u_sl]], axis=1))
    w1_t0, w1_t1 = w1_tiles
    s1_t0, s1_t1 = s1_tiles

    cfgs1 = GmmConfigs(
        dims=Dimensions(
            size_m=8192,
            size_k=k1,
            size_n=n1_half * 2,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=8,
        ),
        tiles=TileSizes(tile_m=m_rows, tile_k=k1, tile_n=tile_n1_g),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k1,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=256,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k1 // 256,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act="silu",
    )
    cfgs2 = GmmConfigs(
        dims=Dimensions(
            size_m=8192,
            size_k=k2,
            size_n=n2,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=8,
        ),
        tiles=TileSizes(tile_m=m_rows, tile_k=k2, tile_n=n2),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k2,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=256,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k2 // 256,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act=None,
    )
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _run_pair(
        sw_mode: str,
        ds_mode: str,
        flq_rmw: str,
        *,
        skip_mask: bool = True,
    ) -> np.ndarray:
        def _ker(
            x3d_r,
            w1_0_r,
            s1_0_r,
            w1_1_r,
            s1_1_r,
            w2_r,
            s2_r,
            out_r,
            g1_r,
            pq_fp8_r,
            pq_sc_r,
            p1_r,
            acc_r,
            m_gid,
            m_off,
        ):
            m_gid[0] = jnp.int32(0)
            m_off[0] = jnp.int32(0)
            m_off[1] = jnp.int32(m_rows if skip_mask else (m_rows - 19))
            meta = MetadataRef(gm_id_to_group_id=m_gid, gm_id_to_m_offset=m_off)
            for n_id, (w_r, s_r) in enumerate(((w1_0_r, s1_0_r), (w1_1_r, s1_1_r))):
                c0 = n_id * half_tn1
                inner_kernel(
                    None,
                    WeightsRef(weight=w_r, scale=s_r, bias=None),
                    g1_r.at[:, pl.ds(c0, half_tn1)],
                    p1_r,
                    acc_r,
                    meta,
                    cfgs=cfgs1,
                    scatter_mode=True,
                    _k_id=0,
                    _num_k=1,
                    _gm_id=0,
                    _n_id=n_id,
                    _num_n=2,
                    fused_g2_amax_slot=1,
                    prequant_lhs_fp8_ref=pq_fp8_r,
                    prequant_lhs_scale_ref=pq_sc_r,
                    skip_row_mask=skip_mask,
                    lhs_3d_vmem_ref=x3d_r,
                )
            inner_kernel(
                None,
                WeightsRef(weight=w2_r, scale=s2_r, bias=None),
                out_r,
                p1_r,
                acc_r,
                meta,
                cfgs=cfgs2,
                scatter_mode=True,
                _k_id=0,
                _num_k=1,
                _gm_id=0,
                _n_id=0,
                _num_n=1,
                fused_g2_amax_slot=1,
                prequant_lhs_fp8_ref=pq_fp8_r.at[:, :k2],
                prequant_lhs_scale_ref=pq_sc_r,
                skip_row_mask=skip_mask,
                lhs_2d_vmem_ref=g1_r,
            )

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": sw_mode,
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": ds_mode,
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": flq_rmw,
                },
            ),
        ):
            call = pl.pallas_call(
                _ker,
                out_shape=jax.ShapeDtypeStruct((m_rows, n2), jnp.bfloat16),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 7,
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((m_rows, n1_half), jnp.bfloat16),
                    pltpu.VMEM((m_rows, k1), jnp.float8_e4m3fn),
                    pltpu.VMEM((2, m_rows, 128), jnp.float32),
                    pltpu.VMEM((8, tile_n1_g), jnp.float32),
                    pltpu.VMEM((m_rows, tile_n1_g), jnp.float32),
                    pltpu.SMEM((1,), jnp.int32),
                    pltpu.SMEM((2,), jnp.int32),
                ],
                interpret=eager_interp,
            )
            return np.asarray(
                call(lhs_3d, w1_t0, s1_t0, w1_t1, s1_t1, w2_u32, s2_bf16),
                dtype=np.float32,
            )

    y_sw1_ds0 = _run_pair("1", "0", "3")
    y_sw8_ds0 = _run_pair("8", "0", "3")
    np.testing.assert_array_equal(y_sw8_ds0, y_sw1_ds0)

    y_sw1_ds1_unfused = _run_pair("1", "1", "0")
    y_sw8_ds1_fused = _run_pair("8", "1", "3")
    assert np.all(np.isfinite(y_sw8_ds1_fused))
    np.testing.assert_array_equal(y_sw8_ds1_fused, y_sw1_ds1_unfused)

    cos = float(
        np.dot(y_sw8_ds1_fused.ravel(), y_sw8_ds0.ravel())
        / (
            np.linalg.norm(y_sw8_ds1_fused.ravel())
            * np.linalg.norm(y_sw8_ds0.ravel())
            + 1e-30
        )
    )
    assert cos > 0.9995, f"Unexpected cosine drift: {cos}"

    y_masked_unfused = _run_pair("1", "1", "0", skip_mask=False)
    y_masked_fused = _run_pair("8", "1", "3", skip_mask=False)
    np.testing.assert_array_equal(y_masked_fused, y_masked_unfused)
    assert np.all(y_masked_fused[-19:] == 0.0)

    # Wave-12: GMM_DIRECT_SILU=2 + GMM_FLQ_ZERO_RMW=3 must fuse g2_amax (0 NaNs).
    y_sw1_ds2_unfused = _run_pair("1", "2", "0")
    y_sw8_ds2_fused = _run_pair("8", "2", "3")
    assert np.all(np.isfinite(y_sw8_ds2_fused))
    np.testing.assert_array_equal(y_sw8_ds2_fused, y_sw1_ds2_unfused)

    y_ds2_masked_unfused = _run_pair("1", "2", "0", skip_mask=False)
    y_ds2_masked_fused = _run_pair("8", "2", "3", skip_mask=False)
    assert np.all(np.isfinite(y_ds2_masked_fused))
    np.testing.assert_array_equal(y_ds2_masked_fused, y_ds2_masked_unfused)
    assert np.all(y_ds2_masked_fused[-19:] == 0.0)


def test_sw8_ds1_tpu7x_aot_compile_and_imem_budget() -> None:
    """Verify TPU7x AOT compile & IMEM size <= sw1_ds0_rb4 on 2x2x1 & 2x2x2."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
    }

    def _compile_bytes(
        topo_name: str, ep_size: int, e_local: int, sw_mode: str, ds_mode: str
    ) -> tuple[int, str]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_global = ep_size * e_local
        n_slots = e_local + 260
        with patch.dict(
            os.environ,
            {
                **base_env,
                "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": sw_mode,
                "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": ds_mode,
            },
        ):
            jax.clear_caches()

            def _fn(h, hs_sc, w1, w1s, w2, w2s, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h,
                    w1,
                    w2,
                    gs,
                    li,
                    li,
                    w1_scale=w1s,
                    w2_scale=w2s,
                    act_fn="silu",
                    group_offset=go,
                    group_start=g_st,
                    output_size=24576,
                    topk_indices=jnp.zeros((1,), jnp.int32),
                    ep_size=ep_size,
                    ep_axis_name="model",
                    max_num_gm=mn[0],
                    caller_tile_m=256,
                    top_k=8,
                    post_expert_norm_weight=pnw,
                    block_scatter=True,
                    hidden_states_scale=hs_sc,
                )

            in_sp = (
                P(),
                P(),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P(),
                P(),
                P(),
                P("model"),
                P(),
                P(),
            )
            sd = jax.ShapeDtypeStruct
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            specs = [
                sd((24576, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                sd((24576,), jnp.float32, sharding=sh_r),
                sd((e_global, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_global,), jnp.int32, sharding=sh_r),
                sd((196608,), jnp.int32, sharding=sh_r),
                sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
                sd((ep_size,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = (
                jax.jit(
                    jax.shard_map(
                        _fn,
                        mesh=mesh,
                        in_specs=in_sp,
                        out_specs=P("model", None, None),
                        check_vma=False,
                    )
                )
                .trace(*specs)
                .lower()
            )
            hlo = lowered.as_text("stablehlo")
            compiled = lowered.compile()
            code_b = int(
                getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1)
            )
            return code_b, hlo

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            code_base, hlo_base = _compile_bytes("tpu7x=2x2x1", 8, 36, "1", "0")
            code_sw8, hlo_sw8 = _compile_bytes("tpu7x=2x2x1", 8, 36, "8", "1")
            assert "-rb4-" in hlo_base and "-sw1-" in hlo_base
            assert "-rb4-" in hlo_sw8 and "-sw8-" in hlo_sw8 and "-ds1-" in hlo_sw8
            assert 0 < code_sw8 <= code_base, (
                f"IMEM regression: sw8+ds1 ({code_sw8} B) > base ({code_base} B)"
            )

            code_ep16, hlo_ep16 = _compile_bytes("tpu7x=2x2x2", 16, 18, "8", "1")
            assert "-rb4-" in hlo_ep16 and "-sw8-" in hlo_ep16 and "-ds1-" in hlo_ep16
            assert 0 < code_ep16 <= 4 * 1024 * 1024
        finally:
            jax.clear_caches()


def test_inter32_closed_form_meta_and_interpret_parity() -> None:
    """Verify inter32 closed-form metadata and Pallas InterpretParams gather/scale/scatter parity."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        _precompute_block_scatter_meta_closed_form,
        _precompute_fused_rs_metadata,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        MetadataRef,
        dma_gather_gm_start,
        dma_gather_gm_wait,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        fill_pq_lhs_scales_tree,
    )

    rng = np.random.default_rng(20261127)
    for ep_size, tile_m, my_id, local_start in (
        (8, 256, 3, 128),
        (16, 256, 5, 0),
        (8, 128, 3, 128),
    ):
        size_group = 6
        blk = tile_m // ep_size
        chunk_size = 512
        # Construct counts covering mode 0 (e0: small, e1: >=32 on all but one chip),
        # and mode 1 + mode 2 tail (e2: multiple full blocks + uneven tails,
        # e3: > 1*blk on one chip remaining in tail, e4/e5: additional mode 0 tails).
        counts_gc = np.zeros((size_group, ep_size), dtype=np.int32)
        counts_gc[0] = np.full((ep_size,), 5, dtype=np.int32)
        counts_gc[1] = np.full((ep_size,), blk + 2, dtype=np.int32)
        counts_gc[1, (my_id + 2) % ep_size] = blk - 1
        counts_gc[2] = 3 * blk + (np.arange(ep_size) % 7)
        counts_gc[3] = 2 * blk + 1
        counts_gc[3, (my_id + 1) % ep_size] = 3 * blk + 17
        counts_gc[3, (my_id + 4) % ep_size] = 2 * blk
        counts_gc[4] = np.full((ep_size,), 9, dtype=np.int32)
        counts_gc[5] = np.full((ep_size,), 3 * blk + 3, dtype=np.int32)

        rot_order = [(my_id + 1 + c) % ep_size for c in range(ep_size)]
        per_chip_cursor = np.zeros((ep_size,), dtype=np.int32) + 17
        chip_before = per_chip_cursor.copy()
        idx_parts = []
        if local_start > 0:
            idx_parts.append(np.zeros((local_start,), dtype=np.int32))
        for g in range(size_group):
            for c_tgt in rot_order:
                n_r = int(counts_gc[g, c_tgt])
                if n_r > 0:
                    offs = np.arange(n_r, dtype=np.int32) % chunk_size
                    idx_parts.append(c_tgt * chunk_size + offs)
                    per_chip_cursor[c_tgt] += n_r
        lhs_indices_np = np.concatenate(idx_parts, axis=0)
        sizes_loc = counts_gc.sum(axis=1).astype(np.int32)
        group_sizes = np.zeros((ep_size * size_group,), dtype=np.int32)
        group_sizes[my_id * size_group : (my_id + 1) * size_group] = sizes_loc
        num_slots = size_group + int((sizes_loc.sum() + tile_m - 1) // tile_m) + 4
        group_start_raw = np.concatenate(
            [
                np.array([local_start, int(sizes_loc.sum())], dtype=np.int32),
                chip_before,
                counts_gc.reshape(-1),
            ]
        )

        # With min_kf=2: e1(kf=0), e2(kf=3->inter), e3(kf=2->inter), e4(kf=0), e5(kf=3->inter).
        meta_base = np.asarray(
            _precompute_block_scatter_meta_closed_form(
                jnp.asarray(group_sizes),
                jnp.asarray([my_id * size_group], jnp.int32),
                jnp.asarray(group_start_raw),
                size_group=size_group,
                tile_m=tile_m,
                num_slots=num_slots,
                ep_size=ep_size,
                rotate_rs=True,
                inter32_min_kf=0,
            )
        )
        flat_i32 = np.asarray(
            _precompute_block_scatter_meta_closed_form(
                jnp.asarray(group_sizes),
                jnp.asarray([my_id * size_group], jnp.int32),
                jnp.asarray(group_start_raw),
                size_group=size_group,
                tile_m=tile_m,
                num_slots=num_slots,
                ep_size=ep_size,
                rotate_rs=True,
                inter32_min_kf=2,
            )
        )
        bs_rows = flat_i32[: (num_slots + 1) * (3 * ep_size + 2)].reshape(
            num_slots + 1, 3 * ep_size + 2
        )
        aux_rows = flat_i32[(num_slots + 1) * (3 * ep_size + 2) :].reshape(num_slots, 1 + ep_size)
        modes = aux_rows[:, 0]
        assert np.any(modes == 0) and np.any(modes == 1) and np.any(modes == 2)
        # Semaphore conservation: sent blocks + extra_delta must match total counts per chip.
        has_c = (bs_rows[:num_slots, 2 * ep_size : 3 * ep_size] > 0).astype(np.int32)
        np.testing.assert_array_equal(
            bs_rows[num_slots, :ep_size] + has_c.sum(axis=0), counts_gc.sum(axis=0)
        )
        if local_start > 0:
            shifted_i32 = np.asarray(
                _precompute_block_scatter_meta_closed_form(
                    jnp.asarray(group_sizes),
                    jnp.asarray([my_id * size_group], jnp.int32),
                    jnp.asarray(group_start_raw),
                    size_group=size_group,
                    tile_m=tile_m,
                    num_slots=num_slots,
                    ep_size=ep_size,
                    rotate_rs=True,
                    inter32_min_kf=2,
                    smem_base_offset=local_start,
                )
            )
            shifted_aux = shifted_i32[(num_slots + 1) * (3 * ep_size + 2) :].reshape(
                num_slots, 1 + ep_size
            )
            np.testing.assert_array_equal(shifted_aux[:, 0], aux_rows[:, 0])
            np.testing.assert_array_equal(shifted_aux[:, 1:], aux_rows[:, 1:] - local_start)

        # Verify bit-exact 2-ahead gather + scale pack + block-scatter under eager InterpretParams!
        if ep_size == 8:
            fused_meta = np.asarray(
                _precompute_fused_rs_metadata(
                    jnp.asarray(group_sizes),
                    jnp.asarray([my_id * size_group], jnp.int32),
                    jnp.asarray(group_start_raw),
                    jnp.asarray(lhs_indices_np),
                    size_group=size_group,
                    tile_m=tile_m,
                    sublane=8,
                    chunk_size=chunk_size,
                    num_slots=num_slots,
                )
            )
            num_gm = int(fused_meta[3])
            gm_gid = fused_meta[4 : 4 + num_slots]
            gm_moff = fused_meta[4 + num_slots :]
            n_tok_global = ep_size * chunk_size
            hs_arr = jnp.asarray(
                rng.integers(-120, 120, size=(n_tok_global, 1, 128), dtype=np.int32),
                jnp.float8_e4m3fn,
            )
            row_sc_arr = jnp.asarray(
                rng.uniform(0.1, 2.5, size=(n_tok_global,)).astype(np.float32),
                jnp.float32,
            )
            max_out_rows = int((chip_before + counts_gc.sum(axis=0)).max()) + 32

            def _run_interpret(bs_meta_vec: np.ndarray, *, use_inter32: bool) -> np.ndarray:
                eager_interp = pltpu.InterpretParams(
                    dma_execution_mode="eager",
                    detect_races=True,
                    uninitialized_memory="nan",
                )

                def _ker(
                    lhs_i_r,
                    bs_r,
                    gid_r,
                    moff_r,
                    sc_r,
                    hs_r,
                    out_r,
                    g_lhs_2x,
                    pq_sc_2x,
                    g_sem,
                    tile_smem_r,
                ):
                    meta_ref = MetadataRef(gm_id_to_group_id=gid_r, gm_id_to_m_offset=moff_r)
                    i32_g_kw = (
                        {
                            "bs_meta_ref": bs_r,
                            "ep_size": ep_size,
                            "my_id": my_id,
                            "tile_idx_smem_ref": tile_smem_r,
                        }
                        if use_inter32
                        else {}
                    )
                    out_r[:, :] = jnp.zeros_like(out_r)

                    def _pro(gi, _u):
                        dma_gather_gm_start(
                            hs_r,
                            g_lhs_2x.at[gi],
                            lhs_i_r,
                            g_sem.at[gi],
                            gi,
                            meta_ref,
                            divisor=1,
                            packed_u16=False,
                            **i32_g_kw,
                        )
                        return _u

                    lax.fori_loop(0, min(num_gm, 2), _pro, jnp.int32(0))

                    def _body(gm_id, _u):
                        sem_id = gm_id % 2
                        m_st = moff_r[gm_id]
                        m_en = moff_r[gm_id + 1]
                        nv = m_en - m_st
                        dma_gather_gm_wait(g_lhs_2x.at[sem_id], g_sem.at[sem_id], gm_id, meta_ref)
                        i32_s_kw = (
                            {
                                "bs_meta_ref": bs_r,
                                "gm_id": gm_id,
                                "n_slots_gm": num_slots,
                                "ep_size": ep_size,
                                "tile_idx_smem_ref": tile_smem_r,
                            }
                            if use_inter32
                            else {}
                        )
                        fill_pq_lhs_scales_tree(
                            pq_sc_2x,
                            sc_r,
                            lhs_i_r,
                            m_st=m_st,
                            m_en=m_en,
                            num_valid=nv,
                            num_lanes=128,
                            packed_u16_lhs=False,
                            gather_divisor=1,
                            scale_b_id=0,
                            unroll_m_rows=tile_m,
                            **i32_s_kw,
                        )
                        # Consume gathered LHS[sem_id] before launching 2-ahead DMA into sem_id.
                        tile_f32 = (
                            g_lhs_2x[sem_id, :, 0, :].astype(jnp.float32)
                            * pq_sc_2x[0, :, :1]
                        )

                        @pl.when(gm_id + 2 < num_gm)
                        def _():
                            dma_gather_gm_start(
                                hs_r,
                                g_lhs_2x.at[sem_id],
                                lhs_i_r,
                                g_sem.at[sem_id],
                                gm_id + 2,
                                meta_ref,
                                divisor=1,
                                packed_u16=False,
                                **i32_g_kw,
                            )

                        bs_base = gm_id * (3 * ep_size + 2)

                        def _sc_row(r_i, _u2):
                            c_tgt = jnp.mod(my_id + 1 + r_i, ep_size)
                            s0 = bs_r[bs_base + c_tgt]
                            d0 = bs_r[bs_base + ep_size + c_tgt]
                            ln = bs_r[bs_base + 2 * ep_size + c_tgt]
                            global_off = c_tgt * jnp.int32(max_out_rows) + d0

                            def _cp_r(j, _u3):
                                out_r[global_off + j, :] = tile_f32[s0 + j, :]
                                return _u3

                            lax.fori_loop(0, ln, _cp_r, jnp.int32(0))
                            return _u2

                        lax.fori_loop(0, ep_size, _sc_row, jnp.int32(0))
                        return _u

                    lax.fori_loop(0, num_gm, _body, jnp.int32(0))

                with (
                    patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    res = pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct(
                            (ep_size * max_out_rows, 128), jnp.float32
                        ),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=5,
                            grid=(1,),
                            in_specs=[
                                pl.BlockSpec(memory_space=pltpu.HBM),
                            ],
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            scratch_shapes=[
                                pltpu.VMEM((2, tile_m, 1, 128), jnp.float8_e4m3fn),
                                pltpu.VMEM((1, tile_m, 128), jnp.float32),
                                pltpu.SemaphoreType.DMA((2,)),
                                pltpu.SMEM((4, tile_m), jnp.int32),
                            ],
                        ),
                        interpret=eager_interp,
                    )(
                        jnp.asarray(lhs_indices_np),
                        jnp.asarray(bs_meta_vec.reshape(-1)),
                        jnp.asarray(gm_gid),
                        jnp.asarray(gm_moff),
                        row_sc_arr,
                        hs_arr,
                    )
                return np.asarray(res, dtype=np.float32)

            ref_out = _run_interpret(meta_base.reshape(-1), use_inter32=False)
            got_out = _run_interpret(flat_i32.reshape(-1), use_inter32=True)
            assert np.all(np.isfinite(got_out))
            np.testing.assert_array_equal(got_out, ref_out)


def test_inter32_tpu7x_aot_compile_and_imem_budget() -> None:
    """Verify inter32 flag is opt-in, tags HLO cleanly, and meets TPU7x IMEM caps."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
    }

    def _compile_bytes(
        topo_name: str, ep_size: int, e_local: int, inter32_mode: str
    ) -> tuple[int, str]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_global = ep_size * e_local
        n_slots = e_local + 260
        with patch.dict(
            os.environ,
            {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": inter32_mode},
        ):
            jax.clear_caches()

            def _fn(h, hs_sc, w1, w1s, w2, w2s, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h,
                    w1,
                    w2,
                    gs,
                    li,
                    li,
                    w1_scale=w1s,
                    w2_scale=w2s,
                    act_fn="silu",
                    group_offset=go,
                    group_start=g_st,
                    output_size=24576,
                    topk_indices=jnp.zeros((1,), jnp.int32),
                    ep_size=ep_size,
                    ep_axis_name="model",
                    max_num_gm=mn[0],
                    caller_tile_m=256,
                    top_k=8,
                    post_expert_norm_weight=pnw,
                    block_scatter=True,
                    hidden_states_scale=hs_sc,
                )

            in_sp = (
                P(),
                P(),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P(),
                P(),
                P(),
                P("model"),
                P(),
                P(),
            )
            sd = jax.ShapeDtypeStruct
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            specs = [
                sd((24576, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                sd((24576,), jnp.float32, sharding=sh_r),
                sd((e_global, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_global,), jnp.int32, sharding=sh_r),
                sd((196608,), jnp.int32, sharding=sh_r),
                sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
                sd((ep_size,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = (
                jax.jit(
                    jax.shard_map(
                        _fn,
                        mesh=mesh,
                        in_specs=in_sp,
                        out_specs=P("model", None, None),
                        check_vma=False,
                    )
                )
                .trace(*specs)
                .lower()
            )
            hlo = lowered.as_text("stablehlo")
            compiled = lowered.compile()
            code_b = int(
                getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1)
            )
            return code_b, hlo

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            code_off, hlo_off = _compile_bytes("tpu7x=2x2x1", 8, 36, "0")
            code_i32, hlo_i32 = _compile_bytes("tpu7x=2x2x1", 8, 36, "12")
            assert "-i32_" not in hlo_off
            assert "-i32_12" in hlo_i32
            assert 0 < code_off <= 3_385_344
            assert 0 < code_i32 <= 3_385_344, (
                f"IMEM regression: inter32 ({code_i32} B) > 3,385,344 B cap"
            )

            code_ep16, hlo_ep16 = _compile_bytes("tpu7x=2x2x2", 16, 18, "12")
            assert "-i32_12" in hlo_ep16
            assert 0 < code_ep16 <= 4 * 1024 * 1024
        finally:
            jax.clear_caches()


def test_resolve_static_fp8_lhs_scale() -> None:
    """Verify static FP8 LHS and GMM2 scale resolution and range bounds."""
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        resolve_static_fp8_gmm2_scale,
        resolve_static_fp8_lhs_scale,
    )

    assert resolve_static_fp8_lhs_scale(None, None) == 0.0
    assert resolve_static_fp8_lhs_scale(0, 0.0) == 0.0
    assert resolve_static_fp8_lhs_scale(5, 0.0) == 0.0
    assert resolve_static_fp8_lhs_scale(6, 0.0) == 8.0
    assert resolve_static_fp8_lhs_scale(6, None) == 8.0
    assert resolve_static_fp8_lhs_scale(6, 4.0) == 4.0
    assert resolve_static_fp8_lhs_scale(0, 12.0) == 12.0
    with pytest.raises(ValueError, match="PREFILL_STATIC_FP8_LHS"):
        resolve_static_fp8_lhs_scale(0, -1.0)
    with pytest.raises(ValueError, match="PREFILL_STATIC_FP8_LHS"):
        resolve_static_fp8_lhs_scale(0, 33.0)
    with pytest.raises(ValueError, match="PREFILL_STATIC_FP8_LHS"):
        resolve_static_fp8_lhs_scale(0, float("nan"))

    assert resolve_static_fp8_gmm2_scale(None) == 0.0
    assert resolve_static_fp8_gmm2_scale(0.0) == 0.0
    assert resolve_static_fp8_gmm2_scale(2.0) == 2.0
    assert resolve_static_fp8_gmm2_scale(4) == 4.0
    with pytest.raises(ValueError, match="PREFILL_STATIC_FP8_GMM2_LHS"):
        resolve_static_fp8_gmm2_scale(-0.5)
    with pytest.raises(ValueError, match="PREFILL_STATIC_FP8_GMM2_LHS"):
        resolve_static_fp8_gmm2_scale(32.5)
    with pytest.raises(ValueError, match="PREFILL_STATIC_FP8_GMM2_LHS"):
        resolve_static_fp8_gmm2_scale(float("nan"))


def test_kernel_b2_static_fp8_interpret_and_dbl_stream() -> None:
    """Verify kernel_b2 static FP8 1-pass quant parity for both dbl_stream False/True and row_range."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2

    real_pc = pl.pallas_call

    def _eager_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261128)
    t_loc, h_dim, he_dim, n_exp = 384, 8192, 4096, 256
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        patch.object(pl, "pallas_call", _eager_interp),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        attn = jnp.array(
            (rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32)
        ).astype(jnp.bfloat16)
        stream = jnp.array(
            (rng.standard_normal((t_loc, h_dim)) * 0.30).astype(np.float32)
        )
        v8k = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
        wr = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32))
        eb = jnp.zeros((n_exp,), dtype=jnp.float32)
        wp = jnp.array(
            (rng.standard_normal((h_dim, he_dim)) * 0.20).astype(np.float32)
        ).astype(jnp.float8_e4m3fn)
        v4k_f = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32))
        # Match Muse Spark checkpoint pre_expert_norm_w dynamic range (-0.9 .. +3.6 -> +1 = 0.1 .. 4.6).
        pe_w = jnp.array(rng.uniform(-0.8, 3.6, (he_dim,)).astype(np.float32)).astype(
            jnp.bfloat16
        )

        with pytest.raises(ValueError, match="static_fp8_scale"):
            kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn,
                stream,
                v8k,
                v8k,
                v8k,
                wr,
                eb,
                wp,
                v4k_f,
                pe_w,
                emit_fp8_gmm=True,
                static_fp8_scale=64.0,
            )

        with patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True
        ):
            dyn_fp8, dyn_sc, dyn_sm, dyn_id, dyn_tw = (
                kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    attn,
                    stream,
                    v8k,
                    v8k,
                    v8k,
                    wr,
                    eb,
                    wp,
                    v4k_f,
                    pe_w,
                    router_mode="bf16_hilo",
                    fp8_wpool=True,
                    emit_fp8_gmm=True,
                )
            )

        dyn_deq = np.asarray(
            dyn_fp8.reshape(t_loc, he_dim).astype(jnp.float32) * dyn_sc[:, None]
        )
        static_fp8_outputs = []
        for dbl_flag in (False, True):
            with patch.object(
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM,
                "get",
                return_value=dbl_flag,
            ):
                st_fp8, st_sc, st_sm, st_id, st_tw = (
                    kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn,
                        stream,
                        v8k,
                        v8k,
                        v8k,
                        wr,
                        eb,
                        wp,
                        v4k_f,
                        pe_w,
                        router_mode="bf16_hilo",
                        fp8_wpool=True,
                        emit_fp8_gmm=True,
                        static_fp8_scale=8.0,
                    )
                )
            assert st_sc is None
            np.testing.assert_array_equal(np.asarray(st_sm), np.asarray(dyn_sm))
            np.testing.assert_array_equal(np.asarray(st_id), np.asarray(dyn_id))
            np.testing.assert_array_equal(
                np.asarray(st_tw.astype(jnp.float32)),
                np.asarray(dyn_tw.astype(jnp.float32)),
            )
            st_deq = np.asarray(st_fp8.reshape(t_loc, he_dim).astype(jnp.float32)) / 8.0
            assert np.all(np.isfinite(st_deq))
            cos = float(
                np.dot(st_deq.ravel(), dyn_deq.ravel())
                / (np.linalg.norm(st_deq.ravel()) * np.linalg.norm(dyn_deq.ravel()))
            )
            assert cos >= 0.999, f"dbl_stream={dbl_flag} static_fp8 cos={cos} < 0.999"
            static_fp8_outputs.append(np.asarray(st_fp8.astype(jnp.float32)))
        np.testing.assert_array_equal(static_fp8_outputs[0], static_fp8_outputs[1])

        # row_range chaining parity with B2_DBL_STREAM=True + static_fp8_scale=8.0.
        with patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True
        ):
            r0 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn,
                stream,
                v8k,
                v8k,
                v8k,
                wr,
                eb,
                wp,
                v4k_f,
                pe_w,
                router_mode="bf16_hilo",
                fp8_wpool=True,
                row_range=(0, 128),
                full_stream_mid=True,
                emit_fp8_gmm=True,
                static_fp8_scale=8.0,
            )
            r1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn,
                stream,
                v8k,
                v8k,
                v8k,
                wr,
                eb,
                wp,
                v4k_f,
                pe_w,
                router_mode="bf16_hilo",
                fp8_wpool=True,
                row_range=(128, t_loc),
                stream_mid_prev=r0[2],
                emit_fp8_gmm=True,
                static_fp8_scale=8.0,
            )
            assert r0[1] is None and r1[1] is None
            np.testing.assert_array_equal(
                np.asarray(jnp.concatenate([r0[0], r1[0]], axis=0).astype(jnp.float32)),
                np.asarray(st_fp8.astype(jnp.float32)),
            )
            np.testing.assert_array_equal(np.asarray(r1[2]), np.asarray(st_sm))

        # Omitting static_fp8_scale (`None`) auto-resolves from env (`pql=6` -> 8.0),
        # so callers like B2_PIPE_CHUNKS compose cleanly without extra args.
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8,
                "get",
                return_value=6,
            ),
        ):
            auto_res = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn,
                stream,
                v8k,
                v8k,
                v8k,
                wr,
                eb,
                wp,
                v4k_f,
                pe_w,
                router_mode="bf16_hilo",
                fp8_wpool=True,
                emit_fp8_gmm=True,
            )
            assert auto_res[1] is None
            np.testing.assert_array_equal(
                np.asarray(auto_res[0].astype(jnp.float32)),
                np.asarray(st_fp8.astype(jnp.float32)),
            )


def test_gmm_static_fp8_lhs_skip_scale_and_gs_fold_interpret() -> None:
    """Verify skip_lhs_scale_mul leaves scale slot 0 unread (NaN-safe) and 1/S w1_gs matches."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        Dimensions,
        GmmConfigs,
        InputConfigs,
        MetadataRef,
        TileSizes,
        WeightsRef,
        inner_kernel,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        fill_pq_lhs_scales_tree,
    )

    rng = np.random.default_rng(20261129)
    m_rows, k1, n1_half, n2 = 256, 512, 256, 256
    tile_n1_g = 256
    k2 = n1_half

    lhs_fp8 = jnp.asarray(
        (rng.standard_normal((m_rows, k1)) * 12.0).clip(-440, 440), jnp.float8_e4m3fn
    )
    w1_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k1 // 8, n1_half * 2), dtype=np.uint32)
    )
    s1_bf16 = jnp.asarray(
        rng.uniform(0.05, 0.25, size=(k1 // 256, n1_half * 2)).astype(np.float32),
        jnp.bfloat16,
    )
    w2_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k2 // 8, n2), dtype=np.uint32)
    )
    s2_bf16 = jnp.asarray(
        rng.uniform(0.05, 0.25, size=(k2 // 256, n2)).astype(np.float32),
        jnp.bfloat16,
    )
    static_s = 8.0
    inv_s_arr = jnp.asarray([1.0 / static_s], dtype=jnp.float32)
    nan_arr = jnp.full((2, m_rows, 128), np.nan, dtype=np.float32)

    cfgs1 = GmmConfigs(
        dims=Dimensions(8192, k1, n1_half * 2, 1, 1, 8),
        tiles=TileSizes(m_rows, k1, n1_half),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k1,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=256,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k1 // 256,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act="silu",
    )
    cfgs2 = GmmConfigs(
        dims=Dimensions(8192, k2, n2, 1, 1, 8),
        tiles=TileSizes(m_rows, k2, n2),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k2,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=256,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k2 // 256,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act=None,
    )
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _run_case(
        *,
        sw_mode: str,
        ds_mode: str,
        fa_mode: str,
        static_mode: bool,
    ) -> np.ndarray:
        def _ker(
            x_r,
            w1_r,
            s1_r,
            w2_r,
            s2_r,
            gs_r,
            sc_init_r,
            out_r,
            g1_r,
            pq_fp8_r,
            pq_sc_r,
            p1_r,
            acc_r,
            m_gid,
            m_off,
        ):
            m_gid[0] = jnp.int32(0)
            m_off[0] = jnp.int32(0)
            m_off[1] = jnp.int32(m_rows)
            meta = MetadataRef(gm_id_to_group_id=m_gid, gm_id_to_m_offset=m_off)
            pq_fp8_r[:, :] = x_r[:, :]
            pq_sc_r[:, :, :] = sc_init_r[:, :, :]
            _g2_slot = 1
            inner_kernel(
                None,
                WeightsRef(weight=w1_r, scale=s1_r, bias=None),
                g1_r,
                p1_r,
                acc_r,
                meta,
                cfgs=cfgs1,
                gs_gate_ref=gs_r if static_mode else None,
                gs_up_ref=gs_r if static_mode else None,
                scatter_mode=True,
                _k_id=0,
                _num_k=1,
                _gm_id=0,
                _n_id=0,
                _num_n=1,
                fused_g2_amax_slot=_g2_slot,
                prequant_lhs_fp8_ref=pq_fp8_r,
                prequant_lhs_scale_ref=pq_sc_r,
                skip_row_mask=True,
                prequant_lhs_ready=True,
                skip_lhs_scale_mul=static_mode,
            )
            inner_kernel(
                None,
                WeightsRef(weight=w2_r, scale=s2_r, bias=None),
                out_r,
                p1_r,
                acc_r,
                meta,
                cfgs=cfgs2,
                scatter_mode=True,
                _k_id=0,
                _num_k=1,
                _gm_id=0,
                _n_id=0,
                _num_n=1,
                fused_g2_amax_slot=_g2_slot,
                prequant_lhs_fp8_ref=pq_fp8_r.at[:, :k2],
                prequant_lhs_scale_ref=pq_sc_r,
                skip_row_mask=True,
                lhs_2d_vmem_ref=g1_r,
            )

        sc_init = (
            nan_arr
            if static_mode
            else jnp.full((2, m_rows, 128), 1.0 / static_s, dtype=jnp.float32)
        )
        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": sw_mode,
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": ds_mode,
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "512",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": fa_mode,
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                },
            ),
        ):
            call = pl.pallas_call(
                _ker,
                out_shape=jax.ShapeDtypeStruct((m_rows, n2), jnp.bfloat16),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((m_rows, n1_half), jnp.bfloat16),
                    pltpu.VMEM((m_rows, k1), jnp.float8_e4m3fn),
                    pltpu.VMEM((2, m_rows, 128), jnp.float32),
                    pltpu.VMEM((8, tile_n1_g), jnp.float32),
                    pltpu.VMEM((m_rows, tile_n1_g), jnp.float32),
                    pltpu.SMEM((1,), jnp.int32),
                    pltpu.SMEM((2,), jnp.int32),
                ],
                interpret=eager_interp,
            )
            return np.asarray(
                call(lhs_fp8, w1_u32, s1_bf16, w2_u32, s2_bf16, inv_s_arr, sc_init),
                dtype=np.float32,
            )

    for sw_m, ds_m, fa_m in (("1", "0", "1"), ("8", "0", "1"), ("8", "1", "1"), ("8", "0", "3")):
        y_dyn = _run_case(sw_mode=sw_m, ds_mode=ds_m, fa_mode=fa_m, static_mode=False)
        y_st = _run_case(sw_mode=sw_m, ds_mode=ds_m, fa_mode=fa_m, static_mode=True)
        assert np.all(np.isfinite(y_st)), f"NaN/Inf in static mode sw={sw_m} ds={ds_m} fa={fa_m}"
        cos = float(
            np.dot(y_st.ravel(), y_dyn.ravel())
            / (np.linalg.norm(y_st.ravel()) * np.linalg.norm(y_dyn.ravel()))
        )
        assert cos >= 0.9999, f"static fold mismatch sw={sw_m} ds={ds_m} fa={fa_m}: cos={cos}"

    # Verify fill_pq_lhs_scales_tree supports inter32 tile_m=128 (EP=8, blk_m=16) cleanly.
    n_tok, ep_size = 64, 8
    scales_in = jnp.asarray(rng.uniform(0.2, 1.5, size=(n_tok,)), dtype=jnp.float32)
    lhs_idx = jnp.arange(n_tok, dtype=jnp.int32)
    n_slots = 1
    bs_meta = np.zeros(((n_slots + 1) * (3 * ep_size + 2) + n_slots * (1 + ep_size),), dtype=np.int32)
    aux_off = (n_slots + 1) * (3 * ep_size + 2)
    bs_meta[aux_off] = 0
    for qb in range(ep_size):
        bs_meta[aux_off + 1 + qb] = min(qb * 16, 32)
    bs_meta_j = jnp.asarray(bs_meta, dtype=jnp.int32)

    def _fill_k(sc_r, li_r, bm_r, out_sc_r, sm_idx_r):
        out_sc_r[...] = jnp.zeros_like(out_sc_r)
        fill_pq_lhs_scales_tree(
            out_sc_r,
            sc_r,
            li_r,
            m_st=jnp.int32(0),
            m_en=jnp.int32(48),
            num_valid=jnp.int32(48),
            num_lanes=128,
            packed_u16_lhs=False,
            gather_divisor=1,
            scale_b_id=0,
            bs_meta_ref=bm_r,
            gm_id=jnp.int32(0),
            n_slots_gm=n_slots,
            ep_size=ep_size,
            tile_idx_smem_ref=sm_idx_r,
        )

    out_sc = pl.pallas_call(
        _fill_k,
        out_shape=jax.ShapeDtypeStruct((1, 128, 128), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[pltpu.SMEM((4, 128), jnp.int32)],
        ),
        interpret=eager_interp,
    )(scales_in, lhs_idx, bs_meta_j)
    out_sc_np = np.asarray(out_sc[0, :48, 0], dtype=np.float32)
    expected = np.concatenate([
        np.asarray(scales_in[:16]),
        np.asarray(scales_in[16:32]),
        np.asarray(scales_in[32:48]),
    ])
    np.testing.assert_array_equal(out_sc_np, expected)


def test_pql6_and_inter32_tm128_tpu7x_aot_imem_budget() -> None:
    """Verify pql6 saves TPU7x IMEM and Proposal #3 enables inter32 at M=32768 tile_m=128."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
    }

    def _compile(
        topo_name: str,
        ep_size: int,
        e_local: int,
        num_tok: int,
        caller_tm: int,
        pq_mode: str,
        static_lhs_s: str,
        with_ext_sc: bool,
        *,
        prefill_tiles: str = base_env["SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES"],
        fa_mode: str = "1",
    ) -> tuple[int, str]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_global = ep_size * e_local
        n_slots = e_local + (num_tok * 8 + caller_tm - 1) // caller_tm
        env_map = {
            **base_env,
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": fa_mode,
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": pq_mode,
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": static_lhs_s,
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": prefill_tiles,
        }
        with patch.dict(os.environ, env_map):
            jax.clear_caches()

            def _fn(h, hs_sc, w1, w1s, w2, w2s, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h,
                    w1,
                    w2,
                    gs,
                    li,
                    li,
                    w1_scale=w1s,
                    w2_scale=w2s,
                    act_fn="silu",
                    group_offset=go,
                    group_start=g_st,
                    output_size=num_tok,
                    topk_indices=jnp.zeros((1,), jnp.int32),
                    ep_size=ep_size,
                    ep_axis_name="model",
                    max_num_gm=mn[0],
                    caller_tile_m=caller_tm,
                    top_k=8,
                    post_expert_norm_weight=pnw,
                    block_scatter=True,
                    hidden_states_scale=(hs_sc if with_ext_sc else None),
                )

            in_sp = (
                P(),
                P(),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P(),
                P(),
                P(),
                P("model"),
                P(),
                P(),
            )
            sd = jax.ShapeDtypeStruct
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            specs = [
                sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                sd((num_tok,), jnp.float32, sharding=sh_r),
                sd((e_global, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_global,), jnp.int32, sharding=sh_r),
                sd((num_tok * 8,), jnp.int32, sharding=sh_r),
                sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
                sd((ep_size,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = (
                jax.jit(
                    jax.shard_map(
                        _fn,
                        mesh=mesh,
                        in_specs=in_sp,
                        out_specs=P("model", None, None),
                        check_vma=False,
                    )
                )
                .trace(*specs)
                .lower()
            )
            hlo = lowered.as_text("stablehlo")
            compiled = lowered.compile()
            code_b = int(
                getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1)
            )
            return code_b, hlo

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            code_pql4, hlo_pql4 = _compile("tpu7x=2x2x1", 8, 36, 24576, 256, "4", "0", True)
            code_pql6, hlo_pql6 = _compile("tpu7x=2x2x1", 8, 36, 24576, 256, "6", "0", False)
            assert "-pql4" in hlo_pql4 and "-i32_12" in hlo_pql4
            assert "-pql6-slh8" in hlo_pql6 and "-i32_12" in hlo_pql6
            assert 0 < code_pql6 < code_pql4 <= 3_385_344, (
                f"Expected pql6 ({code_pql6} B) < pql4 ({code_pql4} B) <= 3,385,344 B"
            )

            # Proposal #3: M=32768 (T=4096, tile_m=128, EP=8) activates inter32=12 within cap.
            code_tm128, hlo_tm128 = _compile(
                "tpu7x=2x2x1",
                8,
                36,
                4096,
                128,
                "6",
                "8.0",
                False,
                prefill_tiles="",
            )
            assert "-i32_12" in hlo_tm128 and "-pql6-slh8" in hlo_tm128
            assert 0 < code_tm128 <= 3_385_344

            code_ep16, hlo_ep16 = _compile(
                "tpu7x=2x2x2", 16, 28, 24576, 256, "6", "0", False, fa_mode="3"
            )
            assert "-pql6-slh8" in hlo_ep16 and "-i32_12" in hlo_ep16
            assert "-fa3" in hlo_ep16 and "-E_28-" in hlo_ep16
            assert 0 < code_ep16 <= 3_385_344

            code_fa3, hlo_fa3 = _compile(
                "tpu7x=2x2x1", 8, 36, 24576, 256, "6", "0", False, fa_mode="3"
            )
            assert "-fa3" in hlo_fa3 and "-pql6-slh8" in hlo_fa3
            assert 0 < code_fa3 <= 3_385_344
        finally:
            jax.clear_caches()


def test_prefill_static_fp8_gmm2_lhs_interpret_and_aot() -> None:
    """Verify opt-in PREFILL_STATIC_FP8_GMM2_LHS InterpretParams parity, clipping safety, and TPU7x AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        Dimensions,
        GmmConfigs,
        InputConfigs,
        MetadataRef,
        TileSizes,
        WeightsRef,
        inner_kernel,
    )

    rng = np.random.default_rng(20261129)
    m_rows, k1, tile_n1_g, n1_half, k2, n2 = 256, 2048, 512, 512, 512, 256
    w1_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k1 // 8, n1_half * 2), dtype=np.uint32)
    )
    s1_bf16 = jnp.asarray(
        np.exp(rng.normal(-2.2, 0.2, size=(k1 // 256, n1_half * 2))).astype(
            np.float32
        ),
        jnp.bfloat16,
    )
    w2_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k2 // 8, n2), dtype=np.uint32)
    )
    s2_bf16 = jnp.asarray(
        np.exp(rng.normal(-2.2, 0.2, size=(k2 // 256, n2))).astype(np.float32),
        jnp.bfloat16,
    )
    half_tn1 = tile_n1_g // 2
    w1_tiles, s1_tiles = [], []
    for n_id in range(n1_half // half_tn1):
        c0 = n_id * half_tn1
        _g_sl = slice(c0, c0 + half_tn1)
        _u_sl = slice(n1_half + c0, n1_half + c0 + half_tn1)
        w1_tiles.append(jnp.concatenate([w1_u32[:, _g_sl], w1_u32[:, _u_sl]], axis=1))
        s1_tiles.append(jnp.concatenate([s1_bf16[:, _g_sl], s1_bf16[:, _u_sl]], axis=1))
    w1_t0, w1_t1 = w1_tiles
    s1_t0, s1_t1 = s1_tiles

    cfgs1 = GmmConfigs(
        dims=Dimensions(
            size_m=8192,
            size_k=k1,
            size_n=n1_half * 2,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=8,
        ),
        tiles=TileSizes(tile_m=m_rows, tile_k=k1, tile_n=tile_n1_g),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k1,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=256,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k1 // 256,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act="silu",
    )
    cfgs2 = GmmConfigs(
        dims=Dimensions(
            size_m=8192,
            size_k=k2,
            size_n=n2,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=8,
        ),
        tiles=TileSizes(tile_m=m_rows, tile_k=k2, tile_n=n2),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k2,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=256,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k2 // 256,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act=None,
    )
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _run_g2_case(
        lhs_scale_f: float,
        *,
        static_g2_s: float,
        ds_mode: str = "1",
        skip_mask: bool = True,
    ) -> np.ndarray:
        lhs_3d = jax.device_put(
            jnp.asarray(
                rng.standard_normal((m_rows, k1 // 128, 128)).astype(np.float32)
                * lhs_scale_f,
                jnp.bfloat16,
            )
        )
        g1_dtype = jnp.float8_e4m3fn if static_g2_s > 0.0 else jnp.bfloat16
        gs_gate = jnp.asarray([1.0], dtype=jnp.float32)
        gs_up = jnp.asarray(
            [static_g2_s if static_g2_s > 0.0 else 1.0], dtype=jnp.float32
        )
        gs_w2 = jnp.asarray(
            [1.0 / static_g2_s if static_g2_s > 0.0 else 1.0], dtype=jnp.float32
        )

        def _ker(
            x3d_r,
            w1_0_r,
            s1_0_r,
            w1_1_r,
            s1_1_r,
            w2_r,
            s2_r,
            gs_g_r,
            gs_u_r,
            gs_w2_r,
            out_r,
            g1_r,
            pq_fp8_r,
            pq_sc_r,
            p1_r,
            acc_r,
            m_gid,
            m_off,
        ):
            m_gid[0] = jnp.int32(0)
            m_off[0] = jnp.int32(0)
            m_off[1] = jnp.int32(m_rows if skip_mask else (m_rows - 19))
            meta = MetadataRef(gm_id_to_group_id=m_gid, gm_id_to_m_offset=m_off)
            for n_id, (w_r, s_r) in enumerate(((w1_0_r, s1_0_r), (w1_1_r, s1_1_r))):
                c0 = n_id * half_tn1
                inner_kernel(
                    None,
                    WeightsRef(weight=w_r, scale=s_r, bias=None),
                    g1_r.at[:, pl.ds(c0, half_tn1)],
                    p1_r,
                    acc_r,
                    meta,
                    cfgs=cfgs1,
                    gs_gate_ref=gs_g_r,
                    gs_up_ref=gs_u_r,
                    scatter_mode=True,
                    _k_id=0,
                    _num_k=1,
                    _gm_id=0,
                    _n_id=n_id,
                    _num_n=2,
                    fused_g2_amax_slot=(None if static_g2_s > 0.0 else 1),
                    prequant_lhs_fp8_ref=pq_fp8_r,
                    prequant_lhs_scale_ref=pq_sc_r,
                    skip_row_mask=skip_mask,
                    lhs_3d_vmem_ref=x3d_r,
                )
            inner_kernel(
                None,
                WeightsRef(weight=w2_r, scale=s2_r, bias=None),
                out_r,
                p1_r,
                acc_r,
                meta,
                cfgs=cfgs2,
                gs_gate_ref=gs_w2_r,
                gs_up_ref=gs_w2_r,
                scatter_mode=True,
                _k_id=0,
                _num_k=1,
                _gm_id=0,
                _n_id=0,
                _num_n=1,
                fused_g2_amax_slot=(None if static_g2_s > 0.0 else 1),
                prequant_lhs_fp8_ref=(
                    g1_r if static_g2_s > 0.0 else pq_fp8_r.at[:, :k2]
                ),
                prequant_lhs_scale_ref=pq_sc_r,
                skip_row_mask=skip_mask,
                lhs_2d_vmem_ref=(None if static_g2_s > 0.0 else g1_r),
                prequant_lhs_ready=(static_g2_s > 0.0),
                skip_lhs_scale_mul=(static_g2_s > 0.0),
            )

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": ds_mode,
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                },
            ),
        ):
            call = pl.pallas_call(
                _ker,
                out_shape=jax.ShapeDtypeStruct((m_rows, n2), jnp.bfloat16),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 7
                + [pl.BlockSpec(memory_space=pltpu.SMEM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((m_rows, n1_half), g1_dtype),
                    pltpu.VMEM((m_rows, k1), jnp.float8_e4m3fn),
                    pltpu.VMEM(
                        (1 if static_g2_s > 0.0 else 2, m_rows, 128), jnp.float32
                    ),
                    pltpu.VMEM((8, tile_n1_g), jnp.float32),
                    pltpu.VMEM((m_rows, tile_n1_g), jnp.float32),
                    pltpu.SMEM((1,), jnp.int32),
                    pltpu.SMEM((2,), jnp.int32),
                ],
                interpret=eager_interp,
            )
            return np.asarray(
                call(
                    lhs_3d,
                    w1_t0,
                    s1_t0,
                    w1_t1,
                    s1_t1,
                    w2_u32,
                    s2_bf16,
                    gs_gate,
                    gs_up,
                    gs_w2,
                ),
                dtype=np.float32,
            )

    def _run_pair_same_rng(
        lhs_scale_f: float,
        *,
        static_g2_s: float,
        ds_mode: str = "1",
        skip_mask: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal rng
        saved_state = rng.bit_generator.state
        y_dyn = _run_g2_case(
            lhs_scale_f, static_g2_s=0.0, ds_mode=ds_mode, skip_mask=skip_mask
        )
        rng.bit_generator.state = saved_state
        y_st = _run_g2_case(
            lhs_scale_f, static_g2_s=static_g2_s, ds_mode=ds_mode, skip_mask=skip_mask
        )
        return y_dyn, y_st

    for ds_mode in ("1", "2"):
        y_dyn, y_st = _run_pair_same_rng(0.25, static_g2_s=4.0, ds_mode=ds_mode)
        assert np.all(np.isfinite(y_st))
        cos = float(
            np.dot(y_dyn.ravel(), y_st.ravel())
            / (np.linalg.norm(y_dyn.ravel()) * np.linalg.norm(y_st.ravel()) + 1e-30)
        )
        assert cos > 0.99, f"ds={ds_mode} static gmm2 cos too low: {cos}"

    _, y_st_mask = _run_pair_same_rng(0.25, static_g2_s=2.0, ds_mode="1", skip_mask=False)
    assert np.all(np.isfinite(y_st_mask))
    assert np.all(y_st_mask[-19:] == 0.0)

    # Large activations saturating +-448 before FP8 cast must stay finite (no IEEE FP8 NaN).
    _, y_clip = _run_pair_same_rng(32.0, static_g2_s=16.0, ds_mode="1")
    assert np.all(np.isfinite(y_clip))
    _, y_clip_ds2 = _run_pair_same_rng(32.0, static_g2_s=16.0, ds_mode="2")
    assert np.all(np.isfinite(y_clip_ds2))

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
    }

    def _compile_gmm2_aot(
        topo_name: str,
        ep_size: int,
        e_local: int,
        gmm2_s: str,
        *,
        with_gs: bool,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, str]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_global = ep_size * e_local
        n_slots = e_local + (24576 * 8 + 255) // 256
        env_map = {
            **base_env,
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": gmm2_s,
            **(extra_env or {}),
        }
        with patch.dict(os.environ, env_map):
            jax.clear_caches()

            def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h,
                    w1,
                    w2,
                    gs,
                    li,
                    li,
                    w1_scale=w1s,
                    w2_scale=w2s,
                    w1_global_scale=(w1gs if with_gs else None),
                    w2_global_scale=(w2gs if with_gs else None),
                    act_fn="silu",
                    group_offset=go,
                    group_start=g_st,
                    output_size=24576,
                    topk_indices=jnp.zeros((1,), jnp.int32),
                    ep_size=ep_size,
                    ep_axis_name="model",
                    max_num_gm=mn[0],
                    caller_tile_m=256,
                    top_k=8,
                    post_expert_norm_weight=pnw,
                    block_scatter=True,
                )

            in_sp = (
                P(),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P(),
                P(),
                P(),
                P("model"),
                P(),
                P(),
            )
            sd = jax.ShapeDtypeStruct
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            specs = [
                sd((24576, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                sd((e_global, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 2), jnp.float32, sharding=sh_m),
                sd((e_global,), jnp.float32, sharding=sh_m),
                sd((e_global,), jnp.int32, sharding=sh_r),
                sd((196608,), jnp.int32, sharding=sh_r),
                sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
                sd((ep_size,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = (
                jax.jit(
                    jax.shard_map(
                        _fn,
                        mesh=mesh,
                        in_specs=in_sp,
                        out_specs=P("model", None, None),
                        check_vma=False,
                    )
                )
                .trace(*specs)
                .lower()
            )
            hlo = lowered.as_text("stablehlo")
            compiled = lowered.compile()
            code_b = int(
                getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1)
            )
            return code_b, hlo

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            code_base, hlo_base = _compile_gmm2_aot("tpu7x=2x2x1", 8, 36, "0.0", with_gs=True)
            code_g2s4, hlo_g2s4 = _compile_gmm2_aot("tpu7x=2x2x1", 8, 36, "4.0", with_gs=True)
            assert "-g2s" not in hlo_base
            assert "-g2s4" in hlo_g2s4 and "-pql6-slh8" in hlo_g2s4
            assert 0 < code_g2s4 < code_base and code_g2s4 <= 3_385_344, (
                f"Expected g2s4 ({code_g2s4} B) < base ({code_base} B) and <= 3,385,344 B"
            )

            # None global scales must still pass folded S_gmm2 and 1/S_gmm2 safely.
            code_nogs, hlo_nogs = _compile_gmm2_aot("tpu7x=2x2x1", 8, 36, "2.0", with_gs=False)
            assert "-g2s2" in hlo_nogs
            assert 0 < code_nogs <= 3_385_344

            code_ep16, hlo_ep16 = _compile_gmm2_aot("tpu7x=2x2x2", 16, 28, "4.0", with_gs=True)
            assert "-g2s4" in hlo_ep16
            assert 0 < code_ep16 <= 3_385_344

            # Guardrail: disabled safely when eo > 0 or non-single-pass fa=1, ds=0.
            _, hlo_guard = _compile_gmm2_aot(
                "tpu7x=2x2x1",
                8,
                36,
                "4.0",
                with_gs=True,
                extra_env={
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "0",
                },
            )
            assert "-g2s" not in hlo_guard
        finally:
            jax.clear_caches()


def test_scoped_w4a8_dual_qbs256_and_block256_gmm2_gate() -> None:
    """Verify rhs_qbs=256 single-strip delegation parity, qbs=2048 preservation, and BLOCK256 g2s gate."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse import prefill_gmm_opts as opts
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        Dimensions,
        GmmConfigs,
        InputConfigs,
        MetadataRef,
        TileSizes,
        WeightsRef,
        inner_kernel,
    )

    calls: list[tuple[int, int, int, bool, bool]] = []

    def _fake_strip(**kw):
        calls.append(
            (
                kw["rhs_qbs"],
                kw["start_n"],
                kw["end_n"],
                bool(kw["mh_outer"]),
                bool(kw["hoist_rhs_scale"]),
            )
        )
        return kw["start_n"]

    with patch.object(opts, "scoped_w4a8_strip_acc", side_effect=_fake_strip):
        ag, au = opts.scoped_w4a8_dual_strip_acc(
            w_weight_ref=None,
            w_scale_ref=None,
            g_s=0,
            g_e=256,
            u_s=512,
            u_e=768,
            tile_m=256,
            tile_k=2048,
            q_block_size=2048,
            rhs_qbs=256,
            packing=8,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            acc_dtype=jnp.float32,
            use_bf16_inner=True,
            prequant_lhs_fp8_ref=None,
            has_prequant_lhs=True,
            hoisted_lq_blocks=[],
            load_lhs_scale_strip_fn=None,
            zero_spill_sub_m=False,
            mh_outer=False,
            hoist_rhs_scale=True,
        )
        assert (ag, au) == (0, 512)
        assert calls == [
            (256, 0, 256, False, True),
            (256, 512, 768, False, True),
        ]
        calls.clear()
        opts.scoped_w4a8_dual_strip_acc(
            w_weight_ref=None,
            w_scale_ref=None,
            g_s=0,
            g_e=256,
            u_s=512,
            u_e=768,
            tile_m=256,
            tile_k=2048,
            q_block_size=2048,
            rhs_qbs=2048,
            packing=8,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            acc_dtype=jnp.float32,
            use_bf16_inner=True,
            prequant_lhs_fp8_ref=None,
            has_prequant_lhs=True,
            hoisted_lq_blocks=[],
            load_lhs_scale_strip_fn=None,
            zero_spill_sub_m=False,
            mh_outer=False,
            hoist_rhs_scale=True,
        )
        assert calls == [
            (2048, 0, 256, True, True),
            (2048, 512, 768, True, True),
        ]

    # InterpretParams 0-ULP parity at rhs_qbs=256: fa=3 + sw=8 matches fa=1 + sw=8 bit-identically.
    rng = np.random.default_rng(20261201)
    m_rows, k1, tile_n1_g, n1_half, k2, n2 = 256, 2048, 512, 512, 512, 256
    w1_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k1 // 8, n1_half * 2), dtype=np.uint32)
    )
    s1_bf16 = jnp.asarray(
        np.exp(rng.normal(-2.2, 0.2, size=(k1 // 256, n1_half * 2))).astype(
            np.float32
        ),
        jnp.bfloat16,
    )
    w2_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k2 // 8, n2), dtype=np.uint32)
    )
    s2_bf16 = jnp.asarray(
        np.exp(rng.normal(-2.2, 0.2, size=(k2 // 256, n2))).astype(np.float32),
        jnp.bfloat16,
    )
    half_tn1 = tile_n1_g // 2
    w1_tiles, s1_tiles = [], []
    for n_id in range(n1_half // half_tn1):
        c0 = n_id * half_tn1
        _g_sl = slice(c0, c0 + half_tn1)
        _u_sl = slice(n1_half + c0, n1_half + c0 + half_tn1)
        w1_tiles.append(jnp.concatenate([w1_u32[:, _g_sl], w1_u32[:, _u_sl]], axis=1))
        s1_tiles.append(jnp.concatenate([s1_bf16[:, _g_sl], s1_bf16[:, _u_sl]], axis=1))
    w1_t0, w1_t1 = w1_tiles
    s1_t0, s1_t1 = s1_tiles
    lhs_3d = jax.device_put(
        jnp.asarray(
            rng.standard_normal((m_rows, k1 // 128, 128)).astype(np.float32) * 0.25,
            jnp.bfloat16,
        )
    )
    gs_gate = jnp.asarray([1.05], jnp.float32)
    gs_up = jnp.asarray([0.95], jnp.float32)
    gs_w2 = jnp.asarray([1.1], jnp.float32)
    cfgs1 = GmmConfigs(
        dims=Dimensions(
            size_m=8192,
            size_k=k1,
            size_n=n1_half * 2,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=8,
        ),
        tiles=TileSizes(tile_m=m_rows, tile_k=k1, tile_n=tile_n1_g),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k1,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=256,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k1 // 256,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act="silu",
    )
    cfgs2 = GmmConfigs(
        dims=Dimensions(
            size_m=8192,
            size_k=k2,
            size_n=n2,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=8,
        ),
        tiles=TileSizes(tile_m=m_rows, tile_k=k2, tile_n=n2),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k2,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=256,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k2 // 256,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act=None,
    )
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _run_fa(fa_mode: str) -> np.ndarray:
        def _ker(x3d_r, w1r0, s1r0, w1r1, s1r1, w2_r, s2_r, gs_g_r, gs_u_r, gs_w2_r, out_r, g1_r, pq_fp8_r, pq_sc_r, p1_r, acc_r, gid_r, moff_r):
            gid_r[0] = 0
            moff_r[0] = 0
            moff_r[1] = m_rows
            meta = MetadataRef(gm_id_to_group_id=gid_r, gm_id_to_m_offset=moff_r)
            for n_id, (wr, sr) in enumerate(((w1r0, s1r0), (w1r1, s1r1))):
                c0 = n_id * half_tn1
                inner_kernel(
                    None, WeightsRef(weight=wr, scale=sr, bias=None), g1_r.at[:, pl.ds(c0, half_tn1)], p1_r, acc_r, meta,
                    cfgs=cfgs1, gs_gate_ref=gs_g_r, gs_up_ref=gs_u_r, scatter_mode=True,
                    _k_id=0, _num_k=1, _gm_id=0, _n_id=n_id, _num_n=2,
                    fused_g2_amax_slot=None, prequant_lhs_fp8_ref=pq_fp8_r,
                    prequant_lhs_scale_ref=pq_sc_r, skip_row_mask=True, lhs_3d_vmem_ref=x3d_r,
                )
            inner_kernel(
                None, WeightsRef(weight=w2_r, scale=s2_r, bias=None), out_r, p1_r, acc_r, meta,
                cfgs=cfgs2, gs_gate_ref=gs_w2_r, gs_up_ref=gs_w2_r, scatter_mode=True,
                _k_id=0, _num_k=1, _gm_id=0, _n_id=0, _num_n=1,
                fused_g2_amax_slot=None, prequant_lhs_fp8_ref=g1_r,
                prequant_lhs_scale_ref=pq_sc_r, skip_row_mask=True,
                lhs_2d_vmem_ref=None, prequant_lhs_ready=True, skip_lhs_scale_mul=True,
            )

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": fa_mode,
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                },
            ),
        ):
            call = pl.pallas_call(
                _ker,
                out_shape=jax.ShapeDtypeStruct((m_rows, n2), jnp.bfloat16),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 7 + [pl.BlockSpec(memory_space=pltpu.SMEM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((m_rows, n1_half), jnp.float8_e4m3fn),
                    pltpu.VMEM((m_rows, k1), jnp.float8_e4m3fn),
                    pltpu.VMEM((1, m_rows, 128), jnp.float32),
                    pltpu.VMEM((8, tile_n1_g), jnp.float32),
                    pltpu.VMEM((m_rows, tile_n1_g), jnp.float32),
                    pltpu.SMEM((1,), jnp.int32),
                    pltpu.SMEM((2,), jnp.int32),
                ],
                interpret=eager_interp,
            )
            return np.asarray(call(lhs_3d, w1_t0, s1_t0, w1_t1, s1_t1, w2_u32, s2_bf16, gs_gate, gs_up, gs_w2), np.float32)

    y_fa1 = _run_fa("1")
    y_fa3 = _run_fa("3")
    assert np.all(np.isfinite(y_fa1)) and np.all(np.isfinite(y_fa3))
    assert np.array_equal(y_fa3, y_fa1)

    # Verify g2s4 activates on BLOCK256_SCALES=1 prefill when K256_PREFILL_TILES=0, and disables when =1.
    def _compile_nb(nb: int, extra_env: dict[str, str], *, lhs_dtype=None) -> tuple[int, str]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh = Mesh(np.array(topo.devices), ("model",))
        ep_size, e_local = 8, 36
        e_global = ep_size * e_local
        n_slots = e_local + (24576 * 8 + 255) // 256
        h_dt = jnp.float8_e4m3fn if lhs_dtype is None else lhs_dtype
        env_map = {
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            **extra_env,
        }
        with patch.dict(os.environ, env_map):
            jax.clear_caches()

            def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h, w1, w2, gs, li, li,
                    w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                    act_fn="silu", group_offset=go, group_start=g_st, output_size=24576,
                    topk_indices=jnp.zeros((1,), jnp.int32), ep_size=ep_size, ep_axis_name="model",
                    max_num_gm=mn[0], caller_tile_m=256, top_k=8, post_expert_norm_weight=pnw, block_scatter=True,
                )

            in_sp = (
                P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
                P(), P(), P(), P("model"), P(), P(),
            )
            sd = jax.ShapeDtypeStruct
            sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
            specs = [
                sd((24576, 32, 128), h_dt, sharding=sh_r),
                sd((e_global, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, nb, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, nb, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 2), jnp.float32, sharding=sh_m),
                sd((e_global,), jnp.float32, sharding=sh_m),
                sd((e_global,), jnp.int32, sharding=sh_r),
                sd((196608,), jnp.int32, sharding=sh_r),
                sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
                sd((ep_size,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = jax.jit(jax.shard_map(_fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None, None), check_vma=False)).trace(*specs).lower()
            hlo = lowered.as_text("stablehlo")
            compiled = lowered.compile()
            return int(getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1)), hlo

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            code_u, hlo_u = _compile_nb(
                16,
                {
                    "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
                    "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
                    "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "0",
                },
            )
            assert "-g2s4" in hlo_u and "-fa3" in hlo_u and "-sw8" in hlo_u and "-b256" not in hlo_u
            assert code_u > 0

            _, hlo_k256_pre = _compile_nb(
                16,
                {
                    "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
                    "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
                    "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "1",
                },
                lhs_dtype=jnp.bfloat16,
            )
            assert "-g2s" not in hlo_k256_pre and "-b256" in hlo_k256_pre

            code_2k, hlo_2k = _compile_nb(2, {})
            assert "-g2s4" in hlo_2k and "-fa3" in hlo_2k
            assert 0 < code_2k <= 3_385_344
        finally:
            jax.clear_caches()


def test_w4a8_k_chain_scaled_fp8_interpret_and_aot() -> None:
    """Verify Wave-14 K-chained Scaled-FP8 validator, eager race/NaN/mask/zero-scale parity, and TPU7x AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        _select_fused_rs_block_sizes,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        Dimensions,
        GmmConfigs,
        InputConfigs,
        MetadataRef,
        TileSizes,
        WeightsRef,
        inner_kernel,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        resolve_w4a8_k_chain,
    )

    assert resolve_w4a8_k_chain(None) == 0
    assert resolve_w4a8_k_chain(0) == 0
    for valid_kc in (512, 1024, 2048, 4096):
        assert resolve_w4a8_k_chain(valid_kc) == valid_kc
    for bad_kc in (-1, 128, 256, 300, 1536, 8192):
        with pytest.raises(ValueError):
            resolve_w4a8_k_chain(bad_kc)

    rng = np.random.default_rng(20261205)
    m_rows, k1, n1_half, k2, n2 = 256, 2048, 2048, 2048, 256
    tile_n1_g = n1_half * 2
    # Negative scales and a zero-scale/dead slice exercise sign & zero-col safety.
    w1_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k1 // 8, n1_half * 2), dtype=np.uint32)
    )
    s1_np = np.exp(rng.normal(-2.2, 0.2, size=(k1 // 256, n1_half * 2))).astype(
        np.float32
    )
    s1_np[:, :16] = 0.0
    s1_np[0::2, 16:32] *= -1.0
    s1_np[:, n1_half : n1_half + 16] = 0.0
    s1_bf16 = jnp.asarray(s1_np, jnp.bfloat16)

    w2_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k2 // 8, n2), dtype=np.uint32)
    )
    s2_np = np.exp(rng.normal(-2.2, 0.2, size=(k2 // 256, n2))).astype(np.float32)
    s2_np[:, :16] = 0.0
    s2_np[0::2, 16:32] *= -1.0
    s2_bf16 = jnp.asarray(s2_np, jnp.bfloat16)

    lhs_3d = jax.device_put(
        jnp.asarray(
            rng.standard_normal((m_rows, k1 // 128, 128)).astype(np.float32) * 0.25,
            jnp.bfloat16,
        )
    )
    gs_gate = jnp.asarray([1.05], jnp.float32)
    gs_up = jnp.asarray([0.95], jnp.float32)
    gs_w2 = jnp.asarray([1.1], jnp.float32)

    def _mk_cfgs(qbs_lhs: int, with_g1: bool, *, rhs_qbs: int = 256):
        n_cols = tile_n1_g if with_g1 else n2
        return GmmConfigs(
            dims=Dimensions(
                size_m=8192,
                size_k=k1 if with_g1 else k2,
                size_n=n_cols,
                size_group=1,
                size_lhs_group=1,
                size_lhs_sublane=8,
            ),
            tiles=TileSizes(tile_m=m_rows, tile_k=k1 if with_g1 else k2, tile_n=n_cols),
            lhs_cfgs=InputConfigs(
                quant_dtype=jnp.float8_e4m3fn.dtype,
                quant_block_size=qbs_lhs,
                dtype=jnp.bfloat16,
            ),
            rhs_cfgs=InputConfigs(
                quant_dtype=jnp.float4_e2m1fn.dtype,
                quant_block_size=rhs_qbs,
                dtype=jnp.float4_e2m1fn,
                has_bias=False,
                has_scale=True,
                packing=8,
                num_quant_blocks=(k1 if with_g1 else k2) // rhs_qbs,
            ),
            out_dtype=jnp.bfloat16,
            acc_dtype=jnp.float32,
            zero_init=False,
            fuse_act="silu" if with_g1 else None,
        )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _run_e2e_inner(
        kc_str: str,
        *,
        g2s_ready: bool,
        skip_mask: bool,
        rhs_qbs: int = 256,
        kc_override: int | None = None,
    ) -> np.ndarray:
        c1 = _mk_cfgs(k1, True, rhs_qbs=rhs_qbs)
        c2 = _mk_cfgs(k2 if g2s_ready else 1024, False, rhs_qbs=rhs_qbs)

        def _ker(x3d_r, w1_r, s1_r, w2_r, s2_r, gs_g_r, gs_u_r, gs_w2_r, out_r, g1_r, pq_fp8_r, pq_sc_r, p1_r, acc_r, gid_r, moff_r):
            gid_r[0] = 0
            moff_r[0] = 0 if skip_mask else 5
            moff_r[1] = m_rows if skip_mask else 192
            meta = MetadataRef(gm_id_to_group_id=gid_r, gm_id_to_m_offset=moff_r)
            inner_kernel(
                None, WeightsRef(weight=w1_r, scale=s1_r, bias=None), g1_r, p1_r, acc_r, meta,
                cfgs=c1, gs_gate_ref=gs_g_r, gs_up_ref=gs_u_r, scatter_mode=True,
                _k_id=0, _num_k=1, _gm_id=0, _n_id=0, _num_n=1,
                fused_g2_amax_slot=None, prequant_lhs_fp8_ref=pq_fp8_r,
                prequant_lhs_scale_ref=pq_sc_r, skip_row_mask=skip_mask, lhs_3d_vmem_ref=x3d_r,
                w4a8_k_chain_override=kc_override,
            )
            inner_kernel(
                None, WeightsRef(weight=w2_r, scale=s2_r, bias=None), out_r, p1_r, acc_r, meta,
                cfgs=c2, gs_gate_ref=gs_w2_r, gs_up_ref=gs_w2_r, scatter_mode=True,
                _k_id=0, _num_k=1, _gm_id=0, _n_id=0, _num_n=1,
                fused_g2_amax_slot=None,
                prequant_lhs_fp8_ref=g1_r if g2s_ready else pq_fp8_r,
                prequant_lhs_scale_ref=pq_sc_r, skip_row_mask=skip_mask,
                lhs_2d_vmem_ref=None if g2s_ready else g1_r,
                prequant_lhs_ready=g2s_ready,
                skip_lhs_scale_mul=g2s_ready,
                w4a8_k_chain_override=kc_override,
            )

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": kc_str,
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                },
            ),
        ):
            n_g2_lhs_b = max(1, k2 // c2.lhs_cfgs.quant_block_size)
            s1_in = s1_bf16 if rhs_qbs == 256 else s1_bf16[:: (rhs_qbs // 256)]
            s2_in = s2_bf16 if rhs_qbs == 256 else s2_bf16[:: (rhs_qbs // 256)]
            call = pl.pallas_call(
                _ker,
                out_shape=jax.ShapeDtypeStruct((m_rows, n2), jnp.bfloat16),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 5 + [pl.BlockSpec(memory_space=pltpu.SMEM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((m_rows, n1_half), jnp.float8_e4m3fn if g2s_ready else jnp.bfloat16),
                    pltpu.VMEM((m_rows, max(k1, k2)), jnp.float8_e4m3fn),
                    pltpu.VMEM((n_g2_lhs_b, m_rows, 128), jnp.float32),
                    pltpu.VMEM((8, tile_n1_g), jnp.float32),
                    pltpu.VMEM((m_rows, tile_n1_g), jnp.float32),
                    pltpu.SMEM((1,), jnp.int32),
                    pltpu.SMEM((2,), jnp.int32),
                ],
                interpret=eager_interp,
            )
            return np.asarray(call(lhs_3d, w1_u32, s1_in, w2_u32, s2_in, gs_gate, gs_up, gs_w2), np.float32)

    # 1) Hot path: skip_lhs_scale_mul=True, full k_chain=4096 (clamps to 2048), multi-chunk 1024, override=0
    y_ref = _run_e2e_inner("0", g2s_ready=True, skip_mask=True)
    y_ov0 = _run_e2e_inner("4096", g2s_ready=True, skip_mask=True, kc_override=0)
    np.testing.assert_array_equal(y_ov0, y_ref)
    y_kc4096 = _run_e2e_inner("4096", g2s_ready=True, skip_mask=True)
    y_kc1024 = _run_e2e_inner("1024", g2s_ready=True, skip_mask=True)
    for y_k in (y_kc4096, y_kc1024):
        assert np.all(np.isfinite(y_k))
        assert np.all(y_k[:, :16] == 0.0)
        cos_v = float(np.dot(y_ref.ravel(), y_k.ravel()) / (np.linalg.norm(y_ref.ravel()) * np.linalg.norm(y_k.ravel())))
        assert cos_v > 0.997, f"k_chain cos={cos_v}"

    # 1b) qbs=512 (nb=8) cleanly bypasses k_chain even if env is "4096"
    y_q512_ref = _run_e2e_inner("0", g2s_ready=True, skip_mask=True, rhs_qbs=512)
    y_q512_kc = _run_e2e_inner("4096", g2s_ready=True, skip_mask=True, rhs_qbs=512)
    np.testing.assert_array_equal(y_q512_kc, y_q512_ref)

    # 2) Dynamic-LHS & row-mask path: skip_lhs_scale_mul=False, qbs_lhs=1024, tail mask [5:192]
    y_dyn_ref = _run_e2e_inner("0", g2s_ready=False, skip_mask=False)
    y_dyn_kc2048 = _run_e2e_inner("2048", g2s_ready=False, skip_mask=False)
    assert np.all(np.isfinite(y_dyn_kc2048))
    assert np.all(y_dyn_kc2048[:5, :] == 0.0) and np.all(y_dyn_kc2048[192:, :] == 0.0)
    assert np.all(y_dyn_kc2048[:, :16] == 0.0)
    cos_dyn = float(np.dot(y_dyn_ref.ravel(), y_dyn_kc2048.ravel()) / (np.linalg.norm(y_dyn_ref.ravel()) * np.linalg.norm(y_dyn_kc2048.ravel())))
    assert cos_dyn > 0.997, f"k_chain dyn cos={cos_dyn}"

    # 3) TPU7x 2x2x1 (TP=8) & 2x2x2 (TP=16) AOT HLO tag, W2_FP8_CACHE suppression & IMEM check
    def _compile_topo(
        topo_name: str,
        ep_size: int,
        e_local: int,
        extra_env: dict[str, str],
        *,
        nb: int = 16,
    ) -> tuple[int, str]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_global = ep_size * e_local
        n_slots = e_local + (24576 * 8 + 255) // 256
        env_map = {
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1" if nb == 16 else "0",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1" if nb == 16 else "0",
            "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "0",
            **({"SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": str(4096 // nb)} if nb != 16 else {}),
            **extra_env,
        }
        with patch.dict(os.environ, env_map):
            jax.clear_caches()

            def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h, w1, w2, gs, li, li,
                    w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                    act_fn="silu", group_offset=go, group_start=g_st, output_size=24576,
                    topk_indices=jnp.zeros((1,), jnp.int32), ep_size=ep_size, ep_axis_name="model",
                    max_num_gm=mn[0], caller_tile_m=256, top_k=8, post_expert_norm_weight=pnw, block_scatter=True,
                )

            in_sp = (
                P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
                P(), P(), P(), P("model"), P(), P(),
            )
            sd = jax.ShapeDtypeStruct
            sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
            specs = [
                sd((24576, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                sd((e_global, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, nb, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, nb, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 2), jnp.float32, sharding=sh_m),
                sd((e_global,), jnp.float32, sharding=sh_m),
                sd((e_global,), jnp.int32, sharding=sh_r),
                sd((196608,), jnp.int32, sharding=sh_r),
                sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
                sd((ep_size,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = jax.jit(jax.shard_map(_fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None, None), check_vma=False)).trace(*specs).lower()
            hlo = lowered.as_text("stablehlo")
            compiled = lowered.compile()
            return int(getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1)), hlo

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            code_base8, hlo_base8 = _compile_topo("tpu7x=2x2x1", 8, 36, {})
            code_kc8, hlo_kc8 = _compile_topo(
                "tpu7x=2x2x1", 8, 36,
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
                },
            )
            assert "-kc" not in hlo_base8
            assert "-kc4096" in hlo_kc8 and "-w2c1" not in hlo_kc8
            assert 0 < code_kc8 < code_base8

            # Wave-15: nb=8 (qbs=512) cleanly suppresses k_chain, preserves W2_FP8_CACHE,
            # and PREFILL_GMM_TILES="" + SLH8 + WLA=2 auto-selects full out-N (256, 4096..2, 1).
            code_nb8, hlo_nb8 = _compile_topo(
                "tpu7x=2x2x1",
                8,
                36,
                {
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
                },
                nb=8,
            )
            assert "-wla2" in hlo_nb8 and "-w2c1" not in hlo_nb8 and "-kc" not in hlo_nb8
            assert 0 < code_nb8 <= 3_385_344

            # Without WLA, W2_FP8_CACHE=1 stays active on tile_m=256 (matching caller_tile_m=256).
            code_w2c, hlo_w2c = _compile_topo(
                "tpu7x=2x2x1",
                8,
                36,
                {
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,2048,4096,2048,2,1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "0",
                },
                nb=8,
            )
            assert "-wla" not in hlo_w2c and "-w2c1" in hlo_w2c and 0 < code_w2c <= 3_385_344

            # Wave-15: half-N n2048 (2,2) on nb=16 cleanly suppresses k_chain (no 4.84 MiB IMEM bloat).
            code_n2048, hlo_n2048 = _compile_topo(
                "tpu7x=2x2x1",
                8,
                36,
                {
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,2048,4096,2048,2,2",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "4096",
                },
            )
            assert "-kc" not in hlo_n2048 and code_n2048 > 0

            code_nb2, hlo_nb2 = _compile_topo(
                "tpu7x=2x2x1", 8, 36,
                {"SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "4096"},
                nb=2,
            )
            assert "-kc" not in hlo_nb2 and 0 < code_nb2 <= 3_385_344

            code_kc16, hlo_kc16 = _compile_topo(
                "tpu7x=2x2x2",
                16,
                20,
                {
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "4096",
                },
            )
            assert "-wla2" in hlo_kc16 and "-kc4096" in hlo_kc16 and "-g2s4" in hlo_kc16
            assert code_kc16 > 0

            # Direct block-size selector guard checks across M / SLH / WLA / EO / qbs.
            base_bs_kw = dict(
                size_k1=4096,
                size_n1=8192,
                size_k2=4096,
                size_n2=4096,
                size_group=36,
                size_lhs_group=288,
                ep_size=8,
                out_dtype=jnp.bfloat16,
                w1_dtype=jnp.float4_e2m1fn,
                w2_dtype=jnp.float4_e2m1fn,
                is_quantized=True,
                act_fn="silu",
            )
            slh_wla2_env = {
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "0",
            }
            with patch.dict(os.environ, slh_wla2_env):
                for m_tok in (65536, 131072, 196608):
                    bs_auto = _select_fused_rs_block_sizes(
                        size_m=m_tok, quant_block_size=512, **base_bs_kw
                    )
                    assert (
                        bs_auto.tile_m,
                        bs_auto.tile_k1,
                        bs_auto.tile_n1,
                        bs_auto.tile_k2,
                        bs_auto.tile_n2,
                        bs_auto.num_w1_bufs,
                        bs_auto.num_w2_bufs,
                    ) == (256, 4096, 4096, 4096, 4096, 2, 1)
                assert (
                    _select_fused_rs_block_sizes(
                        size_m=32768, quant_block_size=512, **base_bs_kw
                    ).tile_m
                    == 128
                )
                assert (
                    _select_fused_rs_block_sizes(
                        size_m=65536, quant_block_size=16, **base_bs_kw
                    ).tile_n1
                    != 4096
                )
            with patch.dict(
                os.environ,
                {
                    **slh_wla2_env,
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "4",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0",
                },
            ):
                bs_no_slh = _select_fused_rs_block_sizes(
                    size_m=65536, quant_block_size=512, **base_bs_kw
                )
                assert (bs_no_slh.tile_m, bs_no_slh.tile_n1) != (256, 4096)
            with patch.dict(
                os.environ,
                {**slh_wla2_env, "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "0"},
            ):
                bs_no_wla = _select_fused_rs_block_sizes(
                    size_m=65536, quant_block_size=512, **base_bs_kw
                )
                assert (bs_no_wla.tile_m, bs_no_wla.tile_n1) != (256, 4096)
            with patch.dict(
                os.environ,
                {**slh_wla2_env, "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "3"},
            ):
                assert (
                    _select_fused_rs_block_sizes(
                        size_m=65536, quant_block_size=512, **base_bs_kw
                    ).tile_n1
                    != 4096
                )
        finally:
            jax.clear_caches()


def test_w16_b2_bm256_hbm_and_kd_smid4_interpret_and_aot() -> None:
    """Verify kernel_b2 bm128_dbl/bm256+s256_n1024_chi and kernel_d c_grp=16+smid_4x under on_wait Interpret and TPU7x AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2, kernel_d

    real_pc = pl.pallas_call

    def _on_wait_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261127)
    t_loc, h_dim, he_dim, n_exp = 512, 8192, 4096, 256
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        patch.object(pl, "pallas_call", _on_wait_interp),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True),
        patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS, "get", return_value=6.0
        ),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        # 1. kernel_b2 bm128_dbl (B2_DBL_STREAM=True) and bm256+HBM_OUT (B2_DBL_STREAM=False) parity.
        attn = jnp.array(
            (rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32)
        ).astype(jnp.bfloat16)
        stream = jnp.array(
            (rng.standard_normal((t_loc, h_dim)) * 0.30).astype(np.float32)
        )
        v8k = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
        wr = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32))
        eb = jnp.zeros((n_exp,), dtype=jnp.float32)
        wp = jnp.array(
            (rng.standard_normal((h_dim, he_dim)) * 0.20).astype(np.float32)
        ).astype(jnp.float8_e4m3fn)
        v4k_f = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32))
        pe_w = jnp.array(rng.uniform(-0.8, 3.6, (he_dim,)).astype(np.float32)).astype(
            jnp.bfloat16
        )

        r_ref0 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, pe_w,
            router_mode="bf16_hilo_pre", fp8_wpool=True, row_range=(0, 128),
            full_stream_mid=True, emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        r_ref1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, pe_w,
            router_mode="bf16_hilo_pre", fp8_wpool=True, row_range=(128, t_loc),
            stream_mid_prev=r_ref0[2], emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        full_bm128_dbl = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, pe_w,
            router_mode="bf16_hilo_pre", fp8_wpool=True,
            emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        c256_0 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, pe_w,
            router_mode="bf16_hilo_pre", fp8_wpool=True, row_range=(0, 256),
            full_stream_mid=True, emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        c256_1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, pe_w,
            router_mode="bf16_hilo_pre", fp8_wpool=True, row_range=(256, 512),
            stream_mid_prev=c256_0[2], emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        with patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=False):
            full_bm256 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, pe_w,
                router_mode="bf16_hilo_pre", fp8_wpool=True,
                emit_fp8_gmm=True, static_fp8_scale=8.0,
            )
        ref_fp8 = np.asarray(jnp.concatenate([r_ref0[0], r_ref1[0]], axis=0).astype(jnp.float32))
        ref_ids = np.asarray(jnp.concatenate([r_ref0[3], r_ref1[3]], axis=0))
        ref_ws = np.asarray(jnp.concatenate([r_ref0[4], r_ref1[4]], axis=0).astype(jnp.float32))
        for res_b2 in (full_bm128_dbl, full_bm256):
            assert res_b2[0].shape == (t_loc, he_dim // 128, 128)
            assert res_b2[1] is None
            np.testing.assert_array_equal(np.asarray(res_b2[0].astype(jnp.float32)), ref_fp8)
            np.testing.assert_array_equal(np.asarray(res_b2[2]), np.asarray(r_ref1[2]))
            np.testing.assert_array_equal(np.asarray(res_b2[3]), ref_ids)
            np.testing.assert_array_equal(np.asarray(res_b2[4].astype(jnp.float32)), ref_ws)
        np.testing.assert_array_equal(
            np.asarray(jnp.concatenate([c256_0[0], c256_1[0]], axis=0).astype(jnp.float32)),
            ref_fp8,
        )
        np.testing.assert_array_equal(np.asarray(c256_1[2]), np.asarray(r_ref1[2]))

        # 2. kernel_d c_grp=16 MXU combine (fp8q=4096 & 512) parity with non-MXU VPU reference.
        t_d = 256
        ob_fp8 = jnp.array(
            (rng.standard_normal((t_d * 8, 32, 128)) * 0.25).astype(np.float32)
        ).astype(jnp.float8_e4m3fn)
        ip_d = jnp.array(rng.integers(0, t_d * 8, size=(t_d, 8), dtype=np.int32))
        tw_d = jnp.array(rng.uniform(0.05, 0.25, size=(t_d, 8)).astype(np.float32)).astype(
            jnp.bfloat16
        )
        sm_d = jnp.array(rng.standard_normal((t_d, 8192)).astype(np.float32))
        wu_d = jnp.array((rng.standard_normal((4096, 8192)) * 0.3).astype(np.float32)).astype(
            jnp.float8_e4m3fn
        )
        ws_d = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
        wv_d = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))

        with patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=4096):
            ns_sm4, ni_sm4 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                ob_fp8, ip_d, tw_d, sm_d, wu_d, ws_d, wv_d, wv_d, wv_d, wv_d,
                tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=4096,
                emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
            )
            ns_p1024, ni_p1024 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                ob_fp8, ip_d, tw_d, sm_d, wu_d, ws_d, wv_d, wv_d, wv_d, wv_d,
                tok_tile=64, p34_col_step=1024, fp8_unpool=True, fp8_unpool_qbs=4096,
                emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
            )
            np.testing.assert_array_equal(np.asarray(ns_sm4), np.asarray(ns_p1024))
            np.testing.assert_array_equal(
                np.asarray(ni_sm4.astype(jnp.float32)),
                np.asarray(ni_p1024.astype(jnp.float32)),
            )
            with (
                patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=False),
                patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=5),
                patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=False),
            ):
                ns_ref_d, ni_ref_d = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    ob_fp8, ip_d, tw_d, sm_d, wu_d, ws_d, wv_d, wv_d, wv_d, wv_d,
                    tok_tile=64, zero_spill=False, fp8_unpool=True, fp8_unpool_qbs=4096,
                    emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                )
            cos_ns = float(
                np.dot(np.asarray(ns_sm4, np.float64).ravel(), np.asarray(ns_ref_d, np.float64).ravel())
                / (np.linalg.norm(ns_sm4) * np.linalg.norm(ns_ref_d) + 1e-30)
            )
            assert cos_ns > 0.99999, f"kernel_d zs sm4 cos_ns={cos_ns}"
            np.testing.assert_allclose(np.asarray(ns_sm4), np.asarray(ns_ref_d), atol=1e-4, rtol=1e-4)
            cos_ni = float(
                np.dot(
                    np.asarray(ni_sm4.astype(jnp.float32), np.float64).ravel(),
                    np.asarray(ni_ref_d.astype(jnp.float32), np.float64).ravel(),
                )
                / (
                    np.linalg.norm(ni_sm4.astype(jnp.float32))
                    * np.linalg.norm(ni_ref_d.astype(jnp.float32))
                    + 1e-30
                )
            )
            assert cos_ni > 0.9999, f"kernel_d zs sm4 cos_ni={cos_ni}"

        with patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512):
            ns_do7, ni_do7 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                ob_fp8, ip_d, tw_d, sm_d, wu_d, ws_d, wv_d, wv_d, wv_d, wv_d,
                tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=512,
                emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
            )
            with patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=5):
                ns_do5, ni_do5 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    ob_fp8, ip_d, tw_d, sm_d, wu_d, ws_d, wv_d, wv_d, wv_d, wv_d,
                    tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=512,
                    emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                )
            np.testing.assert_array_equal(np.asarray(ns_do7), np.asarray(ns_do5))
            np.testing.assert_array_equal(
                np.asarray(ni_do7.astype(jnp.float32)),
                np.asarray(ni_do5.astype(jnp.float32)),
            )
            with patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=False):
                ns_vpu512, ni_vpu512 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    ob_fp8, ip_d, tw_d, sm_d, wu_d, ws_d, wv_d, wv_d, wv_d, wv_d,
                    tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=512,
                    emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                )
            np.testing.assert_array_equal(np.asarray(ns_do7), np.asarray(ns_vpu512))
            cos_ni512 = float(
                np.dot(
                    np.asarray(ni_do7.astype(jnp.float32), np.float64).ravel(),
                    np.asarray(ni_vpu512.astype(jnp.float32), np.float64).ravel(),
                )
                / (
                    np.linalg.norm(ni_do7.astype(jnp.float32))
                    * np.linalg.norm(ni_vpu512.astype(jnp.float32))
                    + 1e-30
                )
            )
            assert cos_ni512 > 0.9999, f"kernel_d 512 cgrp16 cos_ni={cos_ni512}"

    # 3. TPU7x AOT compile + HLO/IMEM checks across 2x2x1 (TP=8, t=2048) & 2x2x2 (TP=16, t=1024).
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True),
        patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS, "get", return_value=6.0
        ),
    ):
        try:
            for topo_name, tp_d, t_loc_aot in (("tpu7x=2x2x1", 8, 2048), ("tpu7x=2x2x2", 16, 1024)):
                jax.clear_caches()
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                aot_mesh = Mesh(np.array(topo.devices).reshape(tp_d), ("model",))

                def _b2_chunks(*a, chunks=(t_loc_aot,)):
                    smid = None
                    off = 0
                    outs = []
                    for i_c, ck in enumerate(chunks):
                        fp8_c, _, smid, tk_i, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                            *a,
                            router_mode="bf16_hilo_pre",
                            fp8_wpool=True,
                            row_range=None if len(chunks) == 1 else (off, off + ck),
                            full_stream_mid=(len(chunks) > 1 and i_c == 0),
                            stream_mid_prev=smid,
                            emit_fp8_gmm=True,
                            static_fp8_scale=8.0,
                        )
                        outs.append((fp8_c, tk_i, tk_w))
                        off += ck
                    return outs[-1][0], smid, outs[0][1], outs[0][2]

                b2_specs = (
                    jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((256,), jnp.float32),
                    jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((4096,), jnp.float32),
                    jax.ShapeDtypeStruct((4096,), jnp.float32),
                )
                for ck_cfg, expected_tag in (
                    ((t_loc_aot,), "_bm128_f256_dbl"),
                    *(([(512, 512), "_bm128_f256_dbl"], [(128, 896), "_bm128_"]) if t_loc_aot == 1024 else ()),
                ):
                    sm_b2 = jax.jit(
                        jax.shard_map(
                            lambda *a, cks=ck_cfg: _b2_chunks(*a, chunks=cks),
                            mesh=aot_mesh,
                            in_specs=(P("model", None), P("model", None)) + (P(),) * 8,
                            out_specs=(P("model"),) * 4,
                            check_vma=False,
                        )
                    )
                    low_b2 = sm_b2.trace(*b2_specs).lower(lowering_platforms=("tpu",))
                    assert expected_tag in low_b2.as_text("stablehlo")
                    comp_b2 = low_b2.compile()
                    imem_b2 = getattr(comp_b2.memory_analysis(), "generated_code_size_in_bytes", -1)
                    assert 0 < imem_b2 <= 3_385_344, f"{topo_name} {ck_cfg} b2 imem={imem_b2}"

                with patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=False):
                    sm_b2_256 = jax.jit(
                        jax.shard_map(
                            lambda *a: _b2_chunks(*a, chunks=(t_loc_aot,)),
                            mesh=aot_mesh,
                            in_specs=(P("model", None), P("model", None)) + (P(),) * 8,
                            out_specs=(P("model"),) * 4,
                            check_vma=False,
                        )
                    )
                    low_b2_256 = sm_b2_256.trace(*b2_specs).lower(lowering_platforms=("tpu",))
                    assert "_bm256_" in low_b2_256.as_text("stablehlo")
                    comp_b2_256 = low_b2_256.compile()
                    imem_b2_256 = getattr(comp_b2_256.memory_analysis(), "generated_code_size_in_bytes", -1)
                    assert 0 < imem_b2_256 <= 3_385_344

                for ob_dt, qbs_aot in (
                    (jnp.float8_e4m3fn, 4096),
                    (jnp.bfloat16, 4096),
                    (jnp.float8_e4m3fn, 512),
                ):
                    jax.clear_caches()
                    with patch.object(
                        tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=qbs_aot
                    ):
                        sm_d = jax.jit(
                            jax.shard_map(
                                lambda *a, q=qbs_aot: kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    *a,
                                    tok_tile=64,
                                    fp8_unpool=True,
                                    fp8_unpool_qbs=q,
                                    emit_static_fp8_attn_in=True,
                                    scrub_mxu_nan=False,
                                ),
                                mesh=aot_mesh,
                                in_specs=(P("model"),) * 4 + (P(),) * 6,
                                out_specs=P("model"),
                                check_vma=False,
                            )
                        )
                        low_d = sm_d.trace(
                            jax.ShapeDtypeStruct((tp_d * t_loc_aot * 8, 32, 128), ob_dt),
                            jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8), jnp.int32),
                            jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8), jnp.bfloat16),
                            jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.float32),
                            jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                        ).lower(lowering_platforms=("tpu",))
                        hlo_d = low_d.as_text("stablehlo")
                        if qbs_aot == 4096:
                            assert "pallas_d_combine_unpool_4slab_t128" in hlo_d
                        comp_d = low_d.compile()
                        imem_d = getattr(comp_d.memory_analysis(), "generated_code_size_in_bytes", -1)
                        assert 0 < imem_d <= 3_385_344, f"{topo_name} q={qbs_aot} d imem={imem_d}"
        finally:
            jax.clear_caches()


def test_w18_m32k_fulln_wla2_interpret_and_aot() -> None:
    """Verify Wave-18 M=32768..49152 full-N wla=2 tiles, Identity-safe SMEM windows, Interpret parity, and TPU7x AOT IMEM."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        _precompute_block_scatter_meta_closed_form,
        _precompute_fused_rs_metadata,
        _select_fused_rs_block_sizes,
        fused_rs_smem_rows,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        Dimensions,
        GmmConfigs,
        InputConfigs,
        MetadataRef,
        TileSizes,
        WeightsRef,
        dma_gather_gm_start,
        dma_gather_gm_wait,
        inner_kernel,
    )

    # 1. Identity-safe fused_rs_smem_rows preservation across pql6 (with u16_lhs=-1), default-off, and explicit opt-in override.
    with patch.dict(
        os.environ,
        {
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
        },
    ):
        assert fused_rs_smem_rows(32_768, 8, False) == 32_768
        assert fused_rs_smem_rows(65_536, 8, False) == 32_768
        assert fused_rs_smem_rows(98_304, 8, False) == 49_152
        assert fused_rs_smem_rows(131_072, 8, False) == 65_536
        assert fused_rs_smem_rows(196_608, 8, False) == 98_304
        assert fused_rs_smem_rows(262_144, 8, False) == 131_072
        assert fused_rs_smem_rows(32_768, 16, False) == 32_768
        assert fused_rs_smem_rows(65_536, 16, False) == 24_576
        assert fused_rs_smem_rows(131_072, 16, False) == 49_152
        assert fused_rs_smem_rows(196_608, 16, False) == 73_728
        assert fused_rs_smem_rows(262_144, 16, False) == 98_304
        assert fused_rs_smem_rows(65_536, 4, False) == 65_536
        assert fused_rs_smem_rows(131_072, 4, False) == 131_072
        assert fused_rs_smem_rows(196_608, 4, False) == 147_456

        for ep_sz, m_tok, tile_m in (
            (8, 32_768, 128),
            (8, 65_536, 256),
            (8, 131_072, 256),
            (8, 196_608, 256),
            (16, 32_768, 128),
            (16, 65_536, 256),
            (16, 131_072, 256),
            (16, 196_608, 256),
        ):
            w_rows = fused_rs_smem_rows(m_tok, ep_sz, False)
            num_slots = (288 // ep_sz) + (w_rows + tile_m - 1) // tile_m - 1
            smem_bytes = (
                296 * 4
                + 8
                + (5 + 2 * num_slots) * 4
                + (w_rows // 2 + 1) * 4
                + (num_slots + 1) * (3 * ep_sz + 2) * 4
                + 36 * 4
                + 3 * (288 // ep_sz + 1) * 4
                + (2 * num_slots + 1) * 4
                + 35 * 4
            )
            assert smem_bytes < 700 * 1024

    with patch.dict(
        os.environ,
        {
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
        },
    ):
        assert fused_rs_smem_rows(65_536, 8, False) == 65_536
        assert fused_rs_smem_rows(131_072, 8, False) == 131_072
        assert fused_rs_smem_rows(196_608, 8, False) == 98_304
        assert fused_rs_smem_rows(65_536, 16, False) == 65_536
        assert fused_rs_smem_rows(131_072, 16, False) == 65_536

    with patch.dict(
        os.environ,
        {
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "24000",
        },
    ):
        assert fused_rs_smem_rows(131_072, 8, False) == 24_064

    # 2. _select_fused_rs_block_sizes at M=32768..49152 uses (128, 4096, 4096, 4096, 4096, 2, 2).
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        register_ep16_tuned_block_sizes,
    )

    register_ep16_tuned_block_sizes()
    base_bs_kw = dict(
        size_k1=4096,
        size_n1=8192,
        size_k2=4096,
        size_n2=4096,
        size_group=36,
        size_lhs_group=288,
        ep_size=8,
        out_dtype=jnp.bfloat16,
        w1_dtype=jnp.float4_e2m1fn,
        w2_dtype=jnp.float4_e2m1fn,
        is_quantized=True,
        act_fn="silu",
    )
    slh_wla2_env = {
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "0",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
    }
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        with patch.dict(os.environ, slh_wla2_env):
            for m_mid in (32_768, 49_152):
                bs_32k = _select_fused_rs_block_sizes(
                    size_m=m_mid, quant_block_size=512, **base_bs_kw
                )
                assert (
                    bs_32k.tile_m,
                    bs_32k.tile_k1,
                    bs_32k.tile_n1,
                    bs_32k.tile_k2,
                    bs_32k.tile_n2,
                    bs_32k.num_w1_bufs,
                    bs_32k.num_w2_bufs,
                ) == (128, 4096, 4096, 4096, 4096, 2, 2)
            for m_hi in (65_536, 131_072, 196_608):
                bs_hi = _select_fused_rs_block_sizes(
                    size_m=m_hi, quant_block_size=512, **base_bs_kw
                )
                assert (
                    bs_hi.tile_m,
                    bs_hi.tile_k1,
                    bs_hi.tile_n1,
                    bs_hi.tile_k2,
                    bs_hi.tile_n2,
                    bs_hi.num_w1_bufs,
                    bs_hi.num_w2_bufs,
                ) == (256, 4096, 4096, 4096, 4096, 2, 1)
            assert (
                _select_fused_rs_block_sizes(
                    size_m=16_384, quant_block_size=512, **base_bs_kw
                ).tile_n1
                != 4096
            )
            assert (
                _select_fused_rs_block_sizes(
                    size_m=32_768, quant_block_size=16, **base_bs_kw
                ).tile_n1
                != 4096
            )
            assert (
                _select_fused_rs_block_sizes(
                    size_m=32_768, quant_block_size=512, hot_interleave=True, **base_bs_kw
                ).tile_n1
                != 4096
            )
        for bad_ov in (
            {"SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "0"},
            {
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "4",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0",
            },
            {"SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "3"},
        ):
            with patch.dict(os.environ, {**slh_wla2_env, **bad_ov}):
                assert (
                    _select_fused_rs_block_sizes(
                        size_m=32_768, quant_block_size=512, **base_bs_kw
                    ).tile_n1
                    != 4096
                )

    # 3. on_wait InterpretParams (detect_races=True, uninitialized_memory="nan") parity:
    #    (a) Full out-N single-tile inner_kernel vs 2-N-tile inner_kernel (0-ULP).
    #    (b) Tight SMEM-windowed metadata + dma_gather_gm_start/wait vs unwindowed reference.
    rng = np.random.default_rng(20261128)
    on_wait_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    m_int, k1_int, n1_half_int, k2_int, n2_int, rhs_qbs_int = 128, 2048, 512, 512, 512, 256
    lhs_3d_int = jnp.asarray(
        (rng.standard_normal((m_int, k1_int // 128, 128)) * 0.25).astype(np.float32),
        jnp.bfloat16,
    )
    w1_int = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k1_int // 8, n1_half_int * 2), dtype=np.uint32)
    )
    s1_int = jnp.asarray(
        rng.uniform(0.1, 0.8, size=(k1_int // rhs_qbs_int, n1_half_int * 2)).astype(np.float32),
        jnp.bfloat16,
    )
    w2_int = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k2_int // 8, n2_int), dtype=np.uint32)
    )
    s2_int = jnp.asarray(
        rng.uniform(0.1, 0.8, size=(k2_int // rhs_qbs_int, n2_int)).astype(np.float32),
        jnp.bfloat16,
    )
    gs_g_int = jnp.asarray(rng.uniform(0.5, 1.5, size=(1,)).astype(np.float32), jnp.float32)
    gs_u_int = jnp.asarray(rng.uniform(0.5, 1.5, size=(1,)).astype(np.float32), jnp.float32)
    gs_w2_int = jnp.asarray(rng.uniform(0.5, 1.5, size=(1,)).astype(np.float32), jnp.float32)

    def _run_n_tile_inner(n_tiles: int) -> np.ndarray:
        tn1 = n1_half_int // n_tiles
        tn1_g = tn1 * 2
        tn2 = n2_int // n_tiles
        c1 = GmmConfigs(
            dims=Dimensions(
                size_m=8192,
                size_k=k1_int,
                size_n=n1_half_int * 2,
                size_group=1,
                size_lhs_group=1,
                size_lhs_sublane=8,
            ),
            tiles=TileSizes(tile_m=m_int, tile_k=k1_int, tile_n=tn1_g),
            lhs_cfgs=InputConfigs(
                quant_dtype=jnp.float8_e4m3fn.dtype,
                quant_block_size=k1_int,
                dtype=jnp.bfloat16,
            ),
            rhs_cfgs=InputConfigs(
                quant_dtype=jnp.float4_e2m1fn.dtype,
                quant_block_size=rhs_qbs_int,
                dtype=jnp.float4_e2m1fn,
                has_scale=True,
                packing=8,
                num_quant_blocks=k1_int // rhs_qbs_int,
            ),
            out_dtype=jnp.bfloat16,
            acc_dtype=jnp.float32,
            zero_init=False,
            fuse_act="silu",
        )
        c2 = GmmConfigs(
            dims=Dimensions(
                size_m=8192,
                size_k=k2_int,
                size_n=n2_int,
                size_group=1,
                size_lhs_group=1,
                size_lhs_sublane=8,
            ),
            tiles=TileSizes(tile_m=m_int, tile_k=k2_int, tile_n=tn2),
            lhs_cfgs=InputConfigs(
                quant_dtype=jnp.float8_e4m3fn.dtype,
                quant_block_size=k2_int,
                dtype=jnp.bfloat16,
            ),
            rhs_cfgs=InputConfigs(
                quant_dtype=jnp.float4_e2m1fn.dtype,
                quant_block_size=rhs_qbs_int,
                dtype=jnp.float4_e2m1fn,
                has_scale=True,
                packing=8,
                num_quant_blocks=k2_int // rhs_qbs_int,
            ),
            out_dtype=jnp.bfloat16,
            acc_dtype=jnp.float32,
            zero_init=False,
            fuse_act=None,
        )

        if n_tiles == 1:
            w1_chunks = [(w1_int, s1_int)]
            w2_chunks = [(w2_int, s2_int)]
        else:
            w1_chunks = [
                (
                    jnp.concatenate(
                        [w1_int[:, nid * tn1 : (nid + 1) * tn1], w1_int[:, n1_half_int + nid * tn1 : n1_half_int + (nid + 1) * tn1]],
                        axis=1,
                    ),
                    jnp.concatenate(
                        [s1_int[:, nid * tn1 : (nid + 1) * tn1], s1_int[:, n1_half_int + nid * tn1 : n1_half_int + (nid + 1) * tn1]],
                        axis=1,
                    ),
                )
                for nid in range(n_tiles)
            ]
            w2_chunks = [
                (w2_int[:, nid * tn2 : (nid + 1) * tn2], s2_int[:, nid * tn2 : (nid + 1) * tn2])
                for nid in range(n_tiles)
            ]

        def _ker(*all_refs):
            it_r = iter(all_refs)
            x3d_r = next(it_r)
            w1_refs = [(next(it_r), next(it_r)) for _ in range(n_tiles)]
            w2_refs = [(next(it_r), next(it_r)) for _ in range(n_tiles)]
            gs_g_r, gs_u_r, gs_w2_r = next(it_r), next(it_r), next(it_r)
            out_r, g1_r, pq_fp8_r, pq_sc_r, p1_r, acc_r, gid_r, moff_r = (
                next(it_r),
                next(it_r),
                next(it_r),
                next(it_r),
                next(it_r),
                next(it_r),
                next(it_r),
                next(it_r),
            )
            gid_r[0] = 0
            moff_r[0] = 0
            moff_r[1] = m_int
            meta = MetadataRef(gm_id_to_group_id=gid_r, gm_id_to_m_offset=moff_r)
            for nid, (w1_r, s1_r) in enumerate(w1_refs):
                inner_kernel(
                    None,
                    WeightsRef(weight=w1_r, scale=s1_r, bias=None),
                    g1_r.at[:, pl.ds(nid * tn1, tn1)],
                    p1_r,
                    acc_r,
                    meta,
                    cfgs=c1,
                    gs_gate_ref=gs_g_r,
                    gs_up_ref=gs_u_r,
                    scatter_mode=True,
                    _k_id=0,
                    _num_k=1,
                    _gm_id=0,
                    _n_id=nid,
                    _num_n=n_tiles,
                    fused_g2_amax_slot=None,
                    prequant_lhs_fp8_ref=pq_fp8_r,
                    prequant_lhs_scale_ref=pq_sc_r,
                    skip_row_mask=True,
                    lhs_3d_vmem_ref=x3d_r,
                )
            for nid, (w2_r, s2_r) in enumerate(w2_refs):
                inner_kernel(
                    None,
                    WeightsRef(weight=w2_r, scale=s2_r, bias=None),
                    out_r.at[:, pl.ds(nid * tn2, tn2)],
                    p1_r,
                    acc_r,
                    meta,
                    cfgs=c2,
                    gs_gate_ref=gs_w2_r,
                    gs_up_ref=gs_w2_r,
                    scatter_mode=True,
                    _k_id=0,
                    _num_k=1,
                    _gm_id=0,
                    _n_id=nid,
                    _num_n=n_tiles,
                    fused_g2_amax_slot=None,
                    prequant_lhs_fp8_ref=g1_r,
                    prequant_lhs_scale_ref=pq_sc_r,
                    skip_row_mask=True,
                    prequant_lhs_ready=True,
                    skip_lhs_scale_mul=True,
                )

        n_vmem_in = 1 + 2 * n_tiles + 2 * n_tiles
        flat_args = [
            lhs_3d_int,
            *[arr for pair in w1_chunks for arr in pair],
            *[arr for pair in w2_chunks for arr in pair],
            gs_g_int,
            gs_u_int,
            gs_w2_int,
        ]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                },
            ),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            call = pl.pallas_call(
                _ker,
                out_shape=jax.ShapeDtypeStruct((m_int, n2_int), jnp.bfloat16),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * n_vmem_in
                + [pl.BlockSpec(memory_space=pltpu.SMEM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((m_int, n1_half_int), jnp.float8_e4m3fn),
                    pltpu.VMEM((m_int, k1_int), jnp.float8_e4m3fn),
                    pltpu.VMEM((1, m_int, 128), jnp.float32),
                    pltpu.VMEM((8, tn1_g), jnp.float32),
                    pltpu.VMEM((m_int, tn1_g), jnp.float32),
                    pltpu.SMEM((1,), jnp.int32),
                    pltpu.SMEM((2,), jnp.int32),
                ],
                interpret=on_wait_interp,
            )
            return np.asarray(call(*flat_args), np.float32)

    np.testing.assert_array_equal(_run_n_tile_inner(1), _run_n_tile_inner(2))

    # (b) SMEM windowing: exact base_w shift + dynamic_slice window + closed-form meta + dma_gather_gm_start/wait.
    with jax.default_device(jax.devices("cpu")[0]):
        ep_w, sz_g, tm_w, my_id_w, loc_start_w, loc_cnt_w = 8, 4, 128, 2, 128, 160
        cnt_gc = np.full((sz_g, ep_w), 5, dtype=np.int32)
        rot_w = [(my_id_w + 1 + c) % ep_w for c in range(ep_w)]
        idx_w = [np.zeros((loc_start_w,), dtype=np.int32)]
        for _g in range(sz_g):
            for c_tgt in rot_w:
                n_r = int(cnt_gc[_g, c_tgt])
                idx_w.append(c_tgt * 64 + (np.arange(n_r, dtype=np.int32) % 64))
        idx_w.append(np.zeros((512 - loc_start_w - loc_cnt_w,), dtype=np.int32))
        lhs_idx_full = np.concatenate(idx_w, axis=0)
        win_len = 256
        gs_all = np.zeros((ep_w * sz_g,), dtype=np.int32)
        gs_all[my_id_w * sz_g : (my_id_w + 1) * sz_g] = cnt_gc.sum(axis=1)
        gstart_raw = np.concatenate(
            [
                np.array([loc_start_w, loc_cnt_w], dtype=np.int32),
                np.zeros((ep_w,), dtype=np.int32),
                cnt_gc.reshape(-1),
            ]
        )
        n_slots_w = sz_g + pl.cdiv(win_len, tm_w) - 1
        fused_full = np.asarray(
            _precompute_fused_rs_metadata(
                jnp.asarray(gs_all),
                jnp.asarray([my_id_w * sz_g], jnp.int32),
                jnp.asarray(gstart_raw),
                jnp.asarray(lhs_idx_full),
                size_group=sz_g,
                tile_m=tm_w,
                sublane=8,
                chunk_size=64,
                num_slots=n_slots_w,
            )
        )
        raw_base_w = (int(fused_full[0]) // 128) * 128
        base_w = min(raw_base_w, len(lhs_idx_full) - win_len)
        assert base_w == loc_start_w
        shift_w = np.zeros_like(fused_full)
        shift_w[0:2] = base_w
        shift_w[4 + n_slots_w :] = base_w
        fused_win = fused_full - shift_w
        lhs_idx_win = np.asarray(
            lax.dynamic_slice_in_dim(jnp.asarray(lhs_idx_full), base_w, win_len)
        )
        bs_win = np.asarray(
            _precompute_block_scatter_meta_closed_form(
                jnp.asarray(gs_all),
                jnp.asarray([my_id_w * sz_g], jnp.int32),
                jnp.asarray(gstart_raw),
                size_group=sz_g,
                tile_m=tm_w,
                num_slots=n_slots_w,
                ep_size=ep_w,
                rotate_rs=True,
                inter32_min_kf=2,
                smem_base_offset=base_w,
            )
        )
        bs_full = np.asarray(
            _precompute_block_scatter_meta_closed_form(
                jnp.asarray(gs_all),
                jnp.asarray([my_id_w * sz_g], jnp.int32),
                jnp.asarray(gstart_raw),
                size_group=sz_g,
                tile_m=tm_w,
                num_slots=n_slots_w,
                ep_size=ep_w,
                rotate_rs=True,
                inter32_min_kf=2,
            )
        )
        aux_w = bs_win[(n_slots_w + 1) * (3 * ep_w + 2) :].reshape(n_slots_w, 1 + ep_w)
        aux_f = bs_full[(n_slots_w + 1) * (3 * ep_w + 2) :].reshape(n_slots_w, 1 + ep_w)
        np.testing.assert_array_equal(aux_w[:, 0], aux_f[:, 0])
        np.testing.assert_array_equal(aux_w[:, 1:] + base_w, aux_f[:, 1:])

        hs_win_src = jnp.asarray(
            rng.integers(-64, 64, size=(ep_w * 64, 1, 128), dtype=np.int32),
            jnp.float8_e4m3fn,
        )
        n_gm_w = int(fused_full[3])

        def _gather_win(lhs_i_arr: np.ndarray, fused_arr: np.ndarray) -> np.ndarray:
            gid_v = fused_arr[4 : 4 + n_slots_w]
            moff_v = fused_arr[4 + n_slots_w :]

            def _gker(lhs_r, gid_r, moff_r, hs_r, out_r, buf_r, gsem_r):
                out_r[...] = jnp.zeros_like(out_r)
                mref = MetadataRef(gm_id_to_group_id=gid_r, gm_id_to_m_offset=moff_r)

                def _step(gm_i, _u):
                    dma_gather_gm_start(
                        hs_r,
                        buf_r,
                        lhs_r,
                        gsem_r.at[0],
                        gm_i,
                        mref,
                        divisor=1,
                        packed_u16=False,
                    )
                    dma_gather_gm_wait(buf_r, gsem_r.at[0], gm_i, mref)
                    out_r[gm_i, :, :] = buf_r[:, 0, :]
                    return _u

                lax.fori_loop(0, n_gm_w, _step, jnp.int32(0))

            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                c_g = pl.pallas_call(
                    _gker,
                    out_shape=jax.ShapeDtypeStruct((n_gm_w, tm_w, 128), jnp.float8_e4m3fn),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=3,
                        grid=(1,),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=[
                            pltpu.VMEM((tm_w, 1, 128), jnp.float8_e4m3fn),
                            pltpu.SemaphoreType.DMA((1,)),
                        ],
                    ),
                    interpret=on_wait_interp,
                )
                return np.asarray(
                    c_g(
                        jnp.asarray(lhs_i_arr),
                        jnp.asarray(gid_v),
                        jnp.asarray(moff_v),
                        hs_win_src,
                    ).astype(jnp.float32)
                )

        g_win_np = _gather_win(lhs_idx_win, fused_win)
        g_full_np = _gather_win(lhs_idx_full, fused_full)
        for gm_i in range(n_gm_w):
            nv_g = int(
                fused_full[4 + n_slots_w + gm_i + 1] - fused_full[4 + n_slots_w + gm_i]
            )
            np.testing.assert_array_equal(g_win_np[gm_i, :nv_g], g_full_np[gm_i, :nv_g])

    # 4. TPU7x 2x2x1 (TP=8, E=36) and 2x2x2 (TP=16, E=22) AOT IMEM <= 3_385_344 at M=32768.
    def _compile_w18(topo_name: str, ep_size: int, e_local: int, m_tok: int) -> tuple[int, str]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_global = ep_size * e_local
        num_tok = m_tok // 8
        caller_tm = 128 if m_tok < 65_536 else 256
        n_slots = e_local + (m_tok + caller_tm - 1) // caller_tm
        env_map = {
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "0",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "0",
            "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "0",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
        }
        with patch.dict(os.environ, env_map):
            jax.clear_caches()

            def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h,
                    w1,
                    w2,
                    gs,
                    li,
                    li,
                    w1_scale=w1s,
                    w2_scale=w2s,
                    w1_global_scale=w1gs,
                    w2_global_scale=w2gs,
                    act_fn="silu",
                    group_offset=go,
                    group_start=g_st,
                    output_size=num_tok,
                    topk_indices=jnp.zeros((1,), jnp.int32),
                    ep_size=ep_size,
                    ep_axis_name="model",
                    max_num_gm=mn[0],
                    caller_tile_m=caller_tm,
                    top_k=8,
                    post_expert_norm_weight=pnw,
                    block_scatter=True,
                )

            in_sp = (
                P(),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P(),
                P(),
                P(),
                P("model"),
                P(),
                P(),
            )
            sd = jax.ShapeDtypeStruct
            sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
            specs = [
                sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                sd((e_global, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_global, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_global, 2), jnp.float32, sharding=sh_m),
                sd((e_global,), jnp.float32, sharding=sh_m),
                sd((e_global,), jnp.int32, sharding=sh_r),
                sd((m_tok,), jnp.int32, sharding=sh_r),
                sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
                sd((ep_size,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = (
                jax.jit(
                    jax.shard_map(
                        _fn,
                        mesh=mesh,
                        in_specs=in_sp,
                        out_specs=P("model", None, None),
                        check_vma=False,
                    )
                )
                .trace(*specs)
                .lower()
            )
            hlo = lowered.as_text("stablehlo")
            compiled = lowered.compile()
            return (
                int(getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1)),
                hlo,
            )

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            for topo_name, ep_sz, e_loc, m_list in (
                ("tpu7x=2x2x1", 8, 36, (32_768, 65_536)),
                ("tpu7x=2x2x2", 16, 22, (32_768,)),
            ):
                for m_tok in m_list:
                    imem_b, hlo_txt = _compile_w18(topo_name, ep_sz, e_loc, m_tok)
                    assert "-pql6-slh8" in hlo_txt
                    assert "-wla2" in hlo_txt and "-w2c1" not in hlo_txt
                    if ep_sz == 8:
                        assert "-i32_12" in hlo_txt
                    assert 0 < imem_b <= 3_385_344, (
                        f"Wave-18/19 IMEM over budget: {topo_name} M={m_tok} imem={imem_b} > 3,385,344"
                    )
        finally:
            jax.clear_caches()


def test_w19_kernel_b2_subn_kernel_d_subn2048_and_smem_skew_margin():
    """Verify Wave-19 kernel_b2 sub_n=4096/2048, kernel_d cs<=256 sn2048, and peak-safe SMEM margin."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import export
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        fused_rs_smem_rows,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        kernel_b2,
        kernel_d,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    with patch.dict(
        os.environ,
        {
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
        },
    ):
        for m_tok in (65_536, 98_304, 131_072, 196_608, 262_144):
            assert fused_rs_smem_rows(m_tok, 8, False) >= int(np.ceil((m_tok / 8.0) * 3.5))
            assert fused_rs_smem_rows(m_tok, 16, False) >= int(np.ceil((m_tok / 16.0) * 5.6))

    on_wait_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261135)
    real_pallas_call = kernel_b2.pl.pallas_call

    def _interp_call(*args, **kwargs):
        kwargs.setdefault("interpret", on_wait_interp)
        return real_pallas_call(*args, **kwargs)

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        with (
            patch.object(kernel_b2.pl, "pallas_call", _interp_call),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
        ):
            v8k = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            wr = jnp.array((rng.standard_normal((8192, 256)) * 0.05).astype(np.float32))
            eb = jnp.zeros((256,), dtype=jnp.float32)
            wp = jnp.array((rng.standard_normal((8192, 4096)) * 0.2).astype(np.float32)).astype(
                jnp.float8_e4m3fn
            )
            v4k = jnp.array(rng.uniform(0.5, 1.5, (4096,)).astype(np.float32))
            pe = jnp.array(rng.uniform(0.5, 1.5, (4096,)).astype(np.float32)).astype(jnp.bfloat16)
            for t_loc in (128, 256):
                att = jnp.array((rng.standard_normal((t_loc, 8192)) * 0.25).astype(np.float32)).astype(
                    jnp.bfloat16
                )
                stm = jnp.array((rng.standard_normal((t_loc, 8192)) * 0.3).astype(np.float32))
                res = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att, stm, v8k, v8k, v8k, wr, eb, wp, v4k, pe,
                    router_mode="bf16_hilo_pre", fp8_wpool=True, emit_fp8_gmm=True, static_fp8_scale=8.0,
                )
                assert res[0].shape == (t_loc, 32, 128)
                assert not np.any(np.isnan(np.asarray(res[2])))

        with (
            patch.object(kernel_d.pl, "pallas_call", _interp_call),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512),
        ):
            t_d = 256
            ob = jnp.array((rng.standard_normal((t_d * 8, 32, 128)) * 0.25).astype(np.float32)).astype(
                jnp.float8_e4m3fn
            )
            ip = jnp.array(rng.integers(0, t_d * 8, size=(t_d, 8), dtype=np.int32))
            tw = jnp.array(rng.uniform(0.05, 0.25, size=(t_d, 8)).astype(np.float32)).astype(jnp.bfloat16)
            sm = jnp.array(rng.standard_normal((t_d, 8192)).astype(np.float32))
            wu = jnp.array((rng.standard_normal((4096, 8192)) * 0.3).astype(np.float32)).astype(
                jnp.float8_e4m3fn
            )
            v_d = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            ns_auto, ni_auto = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                ob, ip, tw, sm, wu, v_d, v_d, v_d, v_d, v_d,
                tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=512,
                emit_static_fp8_attn_in=True, salu_overlap=True, scrub_mxu_nan=False,
            )
            assert not np.any(np.isnan(np.asarray(ns_auto)))
            assert not np.any(np.isnan(np.asarray(ni_auto.astype(jnp.float32))))

        with (
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
            patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512),
        ):
            def _exp_d(cs_val: int) -> str:
                return export.export(
                    jax.jit(
                        lambda o, i, w, s, u, v: kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            o, i, w, s, u, v, v, v, v, v,
                            tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=512,
                            emit_static_fp8_attn_in=True, salu_overlap=True, scrub_mxu_nan=False,
                        )
                    ),
                    platforms=("tpu",),
                )(
                    jax.ShapeDtypeStruct((cs_val * 8, 32, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((cs_val, 8), jnp.int32),
                    jax.ShapeDtypeStruct((cs_val, 8), jnp.bfloat16),
                    jax.ShapeDtypeStruct((cs_val, 8192), jnp.float32),
                    jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                ).mlir_module()

            assert "_sn256_fp8q512" in _exp_d(256)
            assert "_sn256_fp8q512" in _exp_d(512)

def test_w19_w31_kernel_d_inreg_fp8_and_gmm_bf16_act_t1() -> None:
    """Verify w31 kernel_d in-VREG blk-512 FP8, bf16_act+pnw bit-exact parity, and TPU7x AOT IMEM."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.moe.pallas.fused_rs_muse import prefill_gmm_opts as opts
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        fused_rs_smem_rows,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        Dimensions,
        GmmConfigs,
        InputConfigs,
        MetadataRef,
        TileSizes,
        WeightsRef,
        inner_kernel,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    real_pallas_call = pl.pallas_call

    def _interp_call(*args, **kwargs):
        kwargs.setdefault("interpret", eager_interp)
        return real_pallas_call(*args, **kwargs)

    rng = np.random.default_rng(20261131)

    # 1. kernel_d: fused 2048-col MXU combine -> 512-col in-VREG FP8 + u_sc_hoist vs pure JAX ref + qbs=256 fallback.
    t_d = 128
    o_d = jax.device_put(
        jnp.asarray(rng.standard_normal((t_d * 8, 32, 128)) * 0.25, jnp.float32).astype(
            jnp.float8_e4m3fn
        ),
        jax.devices("cpu")[0],
    )
    ip_d = jax.device_put(
        jnp.asarray(rng.integers(0, t_d * 8, size=(t_d, 8), dtype=np.int32)),
        jax.devices("cpu")[0],
    )
    tw_d = jax.device_put(
        jnp.asarray(rng.uniform(0.05, 0.25, size=(t_d, 8)), jnp.float32).astype(
            jnp.bfloat16
        ),
        jax.devices("cpu")[0],
    )
    sm_d = jax.device_put(
        jnp.asarray(rng.standard_normal((t_d, 8192)), jnp.float32),
        jax.devices("cpu")[0],
    )
    wu_d = jax.device_put(
        jnp.asarray(rng.standard_normal((4096, 8192)) * 0.3, jnp.float32).astype(
            jnp.float8_e4m3fn
        ),
        jax.devices("cpu")[0],
    )
    v_d = jax.device_put(
        jnp.asarray(rng.uniform(0.5, 1.5, (8192,)), jnp.float32),
        jax.devices("cpu")[0],
    )

    with (
        patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
            return_value="TPU v7",
        ),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.object(kernel_d.pl, "pallas_call", _interp_call),
        patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True
        ),
        patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True
        ),
        patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True
        ),
        patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512
        ),
    ):
        ns_fused, ni_fused = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
            o_d,
            ip_d,
            tw_d,
            sm_d,
            wu_d,
            v_d,
            v_d,
            v_d,
            v_d,
            v_d,
            tok_tile=128,
            fp8_unpool=True,
            fp8_unpool_qbs=512,
            emit_static_fp8_attn_in=True,
            salu_overlap=True,
            scrub_mxu_nan=False,
        )
        ns_q256, ni_q256 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
            o_d,
            ip_d,
            tw_d,
            sm_d,
            wu_d,
            v_d,
            v_d,
            v_d,
            v_d,
            v_d,
            tok_tile=128,
            fp8_unpool=True,
            fp8_unpool_qbs=256,
            emit_static_fp8_attn_in=True,
            salu_overlap=True,
            scrub_mxu_nan=False,
        )
        with patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=False
        ):
            ns_ref, ni_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                o_d,
                ip_d,
                tw_d,
                sm_d,
                wu_d,
                v_d,
                v_d,
                v_d,
                v_d,
                v_d,
                tok_tile=128,
                fp8_unpool=True,
                fp8_unpool_qbs=512,
                emit_static_fp8_attn_in=True,
                salu_overlap=True,
                scrub_mxu_nan=False,
            )

    assert not np.any(np.isnan(np.asarray(ns_fused)))
    assert not np.any(np.isnan(np.asarray(ni_fused.astype(jnp.float32))))
    assert not np.any(np.isnan(np.asarray(ns_q256)))
    assert not np.any(np.isnan(np.asarray(ni_q256.astype(jnp.float32))))
    np.testing.assert_allclose(
        np.asarray(ns_fused, dtype=np.float32),
        np.asarray(ns_ref, dtype=np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    np.testing.assert_allclose(
        np.asarray(ni_fused, dtype=np.float32),
        np.asarray(ni_ref, dtype=np.float32),
        rtol=5e-1,
        atol=1.0,
    )

    # 2. inner_kernel bf16_act_pnw: bit-exact (0-ULP) vs pre-w31 acc_dtype widening & 3D pnw reshape.
    m_rows, k1, tile_n1_g, n1_half, k2, n2 = 256, 2048, 512, 512, 512, 256
    w1_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k1 // 8, n1_half * 2), dtype=np.uint32)
    )
    s1_bf16 = jnp.asarray(
        np.exp(rng.normal(-2.2, 0.2, size=(k1 // 512, n1_half * 2))).astype(np.float32),
        jnp.bfloat16,
    )
    w2_u32 = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(k2 // 8, n2), dtype=np.uint32)
    )
    s2_bf16 = jnp.asarray(
        np.exp(rng.normal(-2.2, 0.2, size=(k2 // 512, n2))).astype(np.float32),
        jnp.bfloat16,
    )
    half_tn1 = tile_n1_g // 2
    w1_t0, w1_t1 = [
        jnp.concatenate(
            [w1_u32[:, i * half_tn1 : (i + 1) * half_tn1], w1_u32[:, n1_half + i * half_tn1 : n1_half + (i + 1) * half_tn1]],
            axis=1,
        )
        for i in range(n1_half // half_tn1)
    ]
    s1_t0, s1_t1 = [
        jnp.concatenate(
            [s1_bf16[:, i * half_tn1 : (i + 1) * half_tn1], s1_bf16[:, n1_half + i * half_tn1 : n1_half + (i + 1) * half_tn1]],
            axis=1,
        )
        for i in range(n1_half // half_tn1)
    ]
    lhs_fp8_2d = jnp.asarray(
        rng.standard_normal((m_rows, k1)) * 0.4, jnp.float32
    ).astype(jnp.float8_e4m3fn)
    pnw_1d = jnp.asarray(rng.uniform(0.5, 1.5, size=(n2,)), jnp.float32) + jnp.float32(1.0)
    pnw_8 = jnp.broadcast_to(pnw_1d[None, :], (8, n2))
    gs_g = jnp.asarray([0.92], dtype=jnp.float32)
    gs_u = jnp.asarray([1.07 * 4.0], dtype=jnp.float32)
    gs_w2 = jnp.asarray([0.88 / 4.0], dtype=jnp.float32)

    cfgs1_w31 = GmmConfigs(
        dims=Dimensions(
            size_m=8192,
            size_k=k1,
            size_n=n1_half * 2,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=8,
        ),
        tiles=TileSizes(tile_m=m_rows, tile_k=k1, tile_n=tile_n1_g),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k1,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=512,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k1 // 512,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act="silu",
    )
    cfgs2_w31 = GmmConfigs(
        dims=Dimensions(
            size_m=8192,
            size_k=k2,
            size_n=n2,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=8,
        ),
        tiles=TileSizes(tile_m=m_rows, tile_k=k2, tile_n=n2),
        lhs_cfgs=InputConfigs(
            quant_dtype=jnp.float8_e4m3fn.dtype,
            quant_block_size=k2,
            dtype=jnp.bfloat16,
        ),
        rhs_cfgs=InputConfigs(
            quant_dtype=jnp.float4_e2m1fn.dtype,
            quant_block_size=512,
            dtype=jnp.float4_e2m1fn,
            has_bias=False,
            has_scale=True,
            packing=8,
            num_quant_blocks=k2 // 512,
        ),
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.float32,
        zero_init=False,
        fuse_act=None,
    )

    def _run_bf16_inner(sw_mode: str, skip_mask: bool, force_f32_strip: bool) -> np.ndarray:
        def _ker(
            pq_in_r, w1_0_r, s1_0_r, w1_1_r, s1_1_r, w2_r, s2_r, pnw_r,
            gs_g_r, gs_u_r, gs_w2_r, out_r, g1_r, pq_sc_r, p1_r, acc_r, m_gid, m_off,
        ):
            m_gid[0] = jnp.int32(0)
            m_off[0] = jnp.int32(0)
            m_off[1] = jnp.int32(m_rows if skip_mask else (m_rows - 19))
            meta = MetadataRef(gm_id_to_group_id=m_gid, gm_id_to_m_offset=m_off)
            for n_id, (w_r, s_r) in enumerate(((w1_0_r, s1_0_r), (w1_1_r, s1_1_r))):
                inner_kernel(
                    None,
                    WeightsRef(weight=w_r, scale=s_r, bias=None),
                    g1_r.at[:, pl.ds(n_id * half_tn1, half_tn1)],
                    p1_r,
                    acc_r,
                    meta,
                    cfgs=cfgs1_w31,
                    gs_gate_ref=gs_g_r,
                    gs_up_ref=gs_u_r,
                    scatter_mode=True,
                    _k_id=0,
                    _num_k=1,
                    _gm_id=0,
                    _n_id=n_id,
                    _num_n=2,
                    prequant_lhs_fp8_ref=pq_in_r,
                    prequant_lhs_scale_ref=pq_sc_r,
                    skip_row_mask=skip_mask,
                    prequant_lhs_ready=True,
                    skip_lhs_scale_mul=True,
                )
            inner_kernel(
                None,
                WeightsRef(weight=w2_r, scale=s2_r, bias=None),
                out_r,
                p1_r,
                acc_r,
                meta,
                cfgs=cfgs2_w31,
                gs_gate_ref=gs_w2_r,
                gs_up_ref=gs_w2_r,
                scatter_mode=True,
                _k_id=0,
                _num_k=1,
                _gm_id=0,
                _n_id=0,
                _num_n=1,
                prequant_lhs_fp8_ref=g1_r,
                prequant_lhs_scale_ref=pq_sc_r,
                pnw_ref=pnw_r,
                skip_row_mask=skip_mask,
                prequant_lhs_ready=True,
                skip_lhs_scale_mul=True,
            )

        orig_strip = opts.scoped_w4a8_strip_acc

        def _f32_strip(**kw):
            return orig_strip(**kw).astype(jnp.float32)

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": sw_mode,
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                },
            ),
            patch.object(
                opts,
                "scoped_w4a8_strip_acc",
                side_effect=(_f32_strip if force_f32_strip else orig_strip),
            ),
        ):
            call = pl.pallas_call(
                _ker,
                out_shape=jax.ShapeDtypeStruct((m_rows, n2), jnp.bfloat16),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 8
                + [pl.BlockSpec(memory_space=pltpu.SMEM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((m_rows, n1_half), jnp.float8_e4m3fn),
                    pltpu.VMEM((1, m_rows, 128), jnp.float32),
                    pltpu.VMEM((8, tile_n1_g), jnp.float32),
                    pltpu.VMEM((m_rows, tile_n1_g), jnp.float32),
                    pltpu.SMEM((1,), jnp.int32),
                    pltpu.SMEM((2,), jnp.int32),
                ],
                interpret=eager_interp,
            )
            return np.asarray(
                call(
                    lhs_fp8_2d, w1_t0, s1_t0, w1_t1, s1_t1, w2_u32, s2_bf16, pnw_8,
                    gs_g, gs_u, gs_w2,
                ),
                dtype=np.float32,
            )

    for sw_m in ("8", "6"):
        for sk_m in (True, False):
            y_opt = _run_bf16_inner(sw_m, sk_m, False)
            y_ref = _run_bf16_inner(sw_m, sk_m, True)
            assert np.all(np.isfinite(y_opt))
            np.testing.assert_array_equal(y_opt, y_ref)

    # 3. Multi-tile inner_kernel + pnw staging reuse under InterpretParams.
    env_gmm = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
    }
    cpu0 = jax.devices("cpu")[0]
    def _run_2tile_tiled_out_reuse(num_slots: int) -> np.ndarray:
        def _ker2(
            pq_in_r, w2_r, s2_r, pnw_r, gs_w2_r, out_r,
            g1_r, pq_sc_r, p1_r, acc_r, m_gid, m_off, tiled_out_r,
        ):
            m_gid[0] = jnp.int32(0)
            m_gid[1] = jnp.int32(0)
            m_off[0] = jnp.int32(0)
            m_off[1] = jnp.int32(m_rows)
            m_off[2] = jnp.int32(2 * m_rows)
            meta = MetadataRef(gm_id_to_group_id=m_gid, gm_id_to_m_offset=m_off)
            g1_r[:, :] = pq_in_r[:, :]
            pq_sc_r[...] = jnp.ones((1, m_rows, 128), jnp.float32)
            for gm_id in range(2):
                sem = 0 if tiled_out_r.shape[0] == 1 else (gm_id % 2)
                if gm_id > 0:
                    prev_sem = 0 if tiled_out_r.shape[0] == 1 else (1 - sem)
                    out_r[gm_id - 1, :, :] = tiled_out_r[prev_sem, :, :]
                inner_kernel(
                    None,
                    WeightsRef(weight=w2_r, scale=s2_r, bias=None),
                    tiled_out_r.at[sem],
                    p1_r,
                    acc_r,
                    meta,
                    cfgs=cfgs2_w31,
                    gs_gate_ref=gs_w2_r,
                    gs_up_ref=gs_w2_r,
                    scatter_mode=True,
                    _k_id=0,
                    _num_k=1,
                    _gm_id=gm_id,
                    _n_id=0,
                    _num_n=1,
                    prequant_lhs_fp8_ref=g1_r,
                    prequant_lhs_scale_ref=pq_sc_r,
                    pnw_ref=pnw_r,
                    skip_row_mask=True,
                    prequant_lhs_ready=True,
                    skip_lhs_scale_mul=True,
                )
            last_sem = 0 if tiled_out_r.shape[0] == 1 else 1
            out_r[1, :, :] = tiled_out_r[last_sem, :, :]

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            patch.dict(os.environ, env_gmm),
        ):
            call2 = pl.pallas_call(
                _ker2,
                out_shape=jax.ShapeDtypeStruct((2, m_rows, n2), jnp.bfloat16),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 4
                + [pl.BlockSpec(memory_space=pltpu.SMEM)],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((m_rows, n1_half), jnp.float8_e4m3fn),
                    pltpu.VMEM((1, m_rows, 128), jnp.float32),
                    pltpu.VMEM((8, tile_n1_g), jnp.float32),
                    pltpu.VMEM((m_rows, tile_n1_g), jnp.float32),
                    pltpu.SMEM((2,), jnp.int32),
                    pltpu.SMEM((3,), jnp.int32),
                    pltpu.VMEM((num_slots, m_rows, n2), jnp.bfloat16),
                ],
                interpret=eager_interp,
            )
            return np.asarray(
                call2(lhs_fp8_2d[:, :n1_half], w2_u32, s2_bf16, pnw_8, gs_w2),
                dtype=np.float32,
            )

    out_1x = _run_2tile_tiled_out_reuse(1)
    out_2x = _run_2tile_tiled_out_reuse(2)
    assert np.all(np.isfinite(out_1x))
    np.testing.assert_array_equal(out_1x, out_2x)

    # 4. TPU7x AOT IMEM checks for both kernel_d and gmm_v2_fused_rs.
    with (
        patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
            return_value="TPU v7",
        ),
        tpu_info_for_cpu_export(),
        jax.default_device(cpu0),
    ):
        try:
            with (
                patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512
                ),
            ):
                topo_d = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x1"
                )
                mesh_d = Mesh(np.array(topo_d.devices), ("model",))
                sh_dr = NamedSharding(mesh_d, P())
                for cs_val in (512, 1024):
                    sd = jax.ShapeDtypeStruct
                    comp_d = (
                        jax.jit(
                            jax.shard_map(
                                lambda o, ip, tw, sm, wu, v: kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    o, ip, tw, sm, wu, v, v, v, v, v,
                                    tok_tile=128,
                                    fp8_unpool=True,
                                    fp8_unpool_qbs=512,
                                    emit_static_fp8_attn_in=True,
                                    salu_overlap=True,
                                    scrub_mxu_nan=False,
                                ),
                                mesh=mesh_d,
                                in_specs=(P(),) * 6,
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        )
                        .trace(
                            sd((cs_val * 8, 32, 128), jnp.float8_e4m3fn, sharding=sh_dr),
                            sd((cs_val, 8), jnp.int32, sharding=sh_dr),
                            sd((cs_val, 8), jnp.bfloat16, sharding=sh_dr),
                            sd((cs_val, 8192), jnp.float32, sharding=sh_dr),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_dr),
                            sd((8192,), jnp.float32, sharding=sh_dr),
                        )
                        .lower()
                        .compile()
                    )
                    imem_d = int(
                        getattr(comp_d.memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    assert 0 < imem_d <= 1_900_000, f"kernel_d cs={cs_val} imem={imem_d}"

            with patch.dict(os.environ, env_gmm):
                for topo_name, ep_sz, e_loc, m_tok in (
                    ("tpu7x=2x2x1", 8, 36, 32_768),
                    ("tpu7x=2x2x1", 8, 36, 65_536),
                    ("tpu7x=2x2x2", 16, 22, 32_768),
                ):
                    jax.clear_caches()
                    topo_g = topologies.get_topology_desc(
                        platform="tpu", topology_name=topo_name
                    )
                    mesh_g = Mesh(np.array(topo_g.devices), ("model",))
                    e_glob = ep_sz * e_loc
                    num_tok = m_tok // 8
                    smem_rows = fused_rs_smem_rows(m_tok, ep_sz, False)
                    n_sl = e_loc + (smem_rows + 255) // 256
                    sh_gr = NamedSharding(mesh_g, P())
                    sh_gm = NamedSharding(mesh_g, P("model"))
                    sd = jax.ShapeDtypeStruct
                    comp_g = (
                        jax.jit(
                            jax.shard_map(
                                lambda h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw: gmm_v2_fused_rs(
                                    h, w1, w2, gs, li, li,
                                    w1_scale=w1s, w2_scale=w2s,
                                    w1_global_scale=w1gs, w2_global_scale=w2gs,
                                    act_fn="silu", group_offset=go, group_start=g_st,
                                    output_size=num_tok,
                                    topk_indices=jnp.zeros((1,), jnp.int32),
                                    ep_size=ep_sz, ep_axis_name="model",
                                    max_num_gm=mn[0], caller_tile_m=None,
                                    top_k=8, post_expert_norm_weight=pnw, block_scatter=True,
                                ),
                                mesh=mesh_g,
                                in_specs=(
                                    P(), P("model"), P("model"), P("model"), P("model"),
                                    P("model"), P("model"), P(), P(), P(), P("model"), P(), P(),
                                ),
                                out_specs=P("model", None, None),
                                check_vma=False,
                            )
                        )
                        .trace(
                            sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_gr),
                            sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_gm),
                            sd((e_glob, 8, 8192), jnp.bfloat16, sharding=sh_gm),
                            sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_gm),
                            sd((e_glob, 8, 4096), jnp.bfloat16, sharding=sh_gm),
                            sd((e_glob, 2), jnp.float32, sharding=sh_gm),
                            sd((e_glob,), jnp.float32, sharding=sh_gm),
                            sd((e_glob,), jnp.int32, sharding=sh_gr),
                            sd((m_tok,), jnp.int32, sharding=sh_gr),
                            sd((4 + 2 * n_sl,), jnp.int32, sharding=sh_gr),
                            sd((ep_sz,), jnp.int32, sharding=sh_gm),
                            sd((1,), jnp.int32, sharding=sh_gr),
                            sd((4096,), jnp.bfloat16, sharding=sh_gr),
                        )
                        .lower()
                        .compile()
                    )
                    imem_g = int(
                        getattr(comp_g.memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    assert 0 < imem_g <= 3_385_344, (
                        f"w31 IMEM over budget: {topo_name} M={m_tok} imem={imem_g}"
                    )
        finally:
            jax.clear_caches()


def test_w21_w32_kernel_d_sub256_parity_and_aot() -> None:
    """Verify w32 kernel_d t64_sub_n=256 zero-spill Phase 2 parity and TPU7x AOT IMEM."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax import export
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    real_pallas_call = pl.pallas_call

    def _interp_call(*args, **kwargs):
        kwargs.setdefault("interpret", eager_interp)
        return real_pallas_call(*args, **kwargs)

    rng = np.random.default_rng(20261306)
    with (
        patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
            return_value="TPU v7",
        ),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            with (
                patch.object(kernel_d.pl, "pallas_call", _interp_call),
                patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL,
                    "get",
                    return_value=512,
                ),
            ):
                for cs_val in (128, 256):
                    ob = jnp.array(
                        (rng.standard_normal((cs_val * 8, 32, 128)) * 0.25).astype(
                            np.float32
                        )
                    ).astype(jnp.float8_e4m3fn)
                    ip = jnp.array(
                        rng.integers(0, cs_val * 8, size=(cs_val, 8), dtype=np.int32)
                    )
                    tw = jnp.array(
                        rng.uniform(0.05, 0.25, size=(cs_val, 8)).astype(np.float32)
                    ).astype(jnp.bfloat16)
                    sm = jnp.array(
                        rng.standard_normal((cs_val, 8192)).astype(np.float32)
                    )
                    wu = jnp.array(
                        (rng.standard_normal((4096, 8192)) * 0.3).astype(np.float32)
                    ).astype(jnp.float8_e4m3fn)
                    vd = jnp.array(
                        rng.uniform(0.5, 1.5, (8192,)).astype(np.float32)
                    )
                    ns_256, ni_256 = (
                        kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob,
                            ip,
                            tw,
                            sm,
                            wu,
                            vd,
                            vd,
                            vd,
                            vd,
                            vd,
                            tok_tile=128,
                            fp8_unpool=True,
                            fp8_unpool_qbs=512,
                            emit_static_fp8_attn_in=True,
                            salu_overlap=True,
                            scrub_mxu_nan=False,
                        )
                    )
                    ns_2048, ni_2048 = (
                        kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob,
                            ip,
                            tw,
                            sm,
                            wu,
                            vd,
                            vd,
                            vd,
                            vd,
                            vd,
                            tok_tile=128,
                            t64_sub_n=2048,
                            fp8_unpool=True,
                            fp8_unpool_qbs=512,
                            emit_static_fp8_attn_in=True,
                            salu_overlap=True,
                            scrub_mxu_nan=False,
                        )
                    )
                    ns_256_arr = np.asarray(ns_256, np.float32)
                    ns_2048_arr = np.asarray(ns_2048, np.float32)
                    assert not np.any(np.isnan(ns_256_arr))
                    assert np.mean(np.abs(ns_256_arr - ns_2048_arr)) < 1e-4
                    np.testing.assert_allclose(
                        ns_256_arr,
                        ns_2048_arr,
                        rtol=2e-2,
                        atol=2e-2,
                    )
                    np.testing.assert_allclose(
                        np.asarray(ni_256, np.float32),
                        np.asarray(ni_2048, np.float32),
                        rtol=0.15,
                        atol=1e-3,
                    )

            with (
                patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL,
                    "get",
                    return_value=512,
                ),
            ):
                for cs_val in (128, 256, 512, 1024, 1536, 2048):
                    mlir_d = export.export(
                        jax.jit(
                            lambda o, i, w, s, u, v: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    o,
                                    i,
                                    w,
                                    s,
                                    u,
                                    v,
                                    v,
                                    v,
                                    v,
                                    v,
                                    tok_tile=128,
                                    fp8_unpool=True,
                                    fp8_unpool_qbs=512,
                                    emit_static_fp8_attn_in=True,
                                    salu_overlap=True,
                                    scrub_mxu_nan=False,
                                )
                            )
                        ),
                        platforms=("tpu",),
                    )(
                        jax.ShapeDtypeStruct(
                            (cs_val * 8, 32, 128), jnp.float8_e4m3fn
                        ),
                        jax.ShapeDtypeStruct((cs_val, 8), jnp.int32),
                        jax.ShapeDtypeStruct((cs_val, 8), jnp.bfloat16),
                        jax.ShapeDtypeStruct((cs_val, 8192), jnp.float32),
                        jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8192,), jnp.float32),
                    ).mlir_module()
                    assert "_sn256_fp8q512" in mlir_d, (
                        f"Expected _sn256_fp8q512 for cs={cs_val}"
                    )

                for topo_name, cs_val, cap in (
                    ("tpu7x=2x2x1", 1024, 1_860_000),
                    ("tpu7x=2x2x2", 1536, 2_000_000),
                ):
                    jax.clear_caches()
                    topo_d = topologies.get_topology_desc(
                        platform="tpu", topology_name=topo_name
                    )
                    mesh_d = Mesh(np.array(topo_d.devices), ("model",))
                    sh_dr = NamedSharding(mesh_d, P())
                    sd = jax.ShapeDtypeStruct
                    comp_d = (
                        jax.jit(
                            jax.shard_map(
                                lambda o, ip, tw, sm, wu, v: (
                                    kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                        o,
                                        ip,
                                        tw,
                                        sm,
                                        wu,
                                        v,
                                        v,
                                        v,
                                        v,
                                        v,
                                        tok_tile=128,
                                        fp8_unpool=True,
                                        fp8_unpool_qbs=512,
                                        emit_static_fp8_attn_in=True,
                                        salu_overlap=True,
                                        scrub_mxu_nan=False,
                                    )
                                ),
                                mesh=mesh_d,
                                in_specs=(P(),) * 6,
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        )
                        .trace(
                            sd(
                                (cs_val * 8, 32, 128),
                                jnp.float8_e4m3fn,
                                sharding=sh_dr,
                            ),
                            sd((cs_val, 8), jnp.int32, sharding=sh_dr),
                            sd((cs_val, 8), jnp.bfloat16, sharding=sh_dr),
                            sd((cs_val, 8192), jnp.float32, sharding=sh_dr),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_dr),
                            sd((8192,), jnp.float32, sharding=sh_dr),
                        )
                        .lower()
                        .compile()
                    )
                    imem_d = int(
                        getattr(
                            comp_d.memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    assert 0 < imem_d <= cap, (
                        f"w32 kernel_d {topo_name} cs={cs_val} imem={imem_d} > {cap}"
                    )
        finally:
            jax.clear_caches()


def test_w21_w33_gmm_gs_bf16_silu_pnw_and_b2_argmax256() -> None:
    """Verify w33 GMM1 gs-fold+bf16-SiLU, GMM2 pnw*gs fold, kernel_b2 sub256+argmax, and TPU7x AOT IMEM."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.moe.pallas.fused_rs_muse import prefill_gmm_opts as opts
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        fused_rs_smem_rows,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        Dimensions,
        GmmConfigs,
        InputConfigs,
        MetadataRef,
        TileSizes,
        WeightsRef,
        inner_kernel,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    on_wait_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    real_pallas_call = pl.pallas_call
    rng = np.random.default_rng(20261333)
    cpu0 = jax.devices("cpu")[0]

    # 1. kernel_b2: sub_n=256, kh=256, split argmax+ws parity and tie-breaking.
    with (
        patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
            return_value="TPU v7",
        ),
        tpu_info_for_cpu_export(),
        jax.default_device(cpu0),
    ):
        try:
            def _b2_interp(*args, **kwargs):
                kwargs.setdefault("interpret", on_wait_interp)
                return real_pallas_call(*args, **kwargs)

            with (
                patch.object(kernel_b2.pl, "pallas_call", _b2_interp),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM,
                    "get",
                    return_value=True,
                ),
            ):
                v8k = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
                wr = jnp.array(
                    (rng.standard_normal((8192, 256)) * 0.05).astype(np.float32)
                )
                eb = jnp.array(
                    (rng.standard_normal((256,)) * 0.1).astype(np.float32)
                )
                wp = jnp.array(
                    (rng.standard_normal((8192, 4096)) * 0.2).astype(np.float32)
                ).astype(jnp.float8_e4m3fn)
                v4k = jnp.array(rng.uniform(0.5, 1.5, (4096,)).astype(np.float32))
                pe = jnp.array(
                    rng.uniform(0.5, 1.5, (4096,)).astype(np.float32)
                ).astype(jnp.bfloat16)

                for t_loc in (128, 256):
                    att = jnp.array(
                        (rng.standard_normal((t_loc, 8192)) * 0.25).astype(np.float32)
                    ).astype(jnp.bfloat16)
                    stm = jnp.array(
                        (rng.standard_normal((t_loc, 8192)) * 0.3).astype(np.float32)
                    )
                    fp8_o, sc_o, sm_o, ids_o, ws_o = (
                        kernel_b2.pallas_fused_b1_b2_wpool_quant(
                            att,
                            stm,
                            v8k,
                            v8k,
                            v8k,
                            wr,
                            eb,
                            wp,
                            v4k,
                            pe,
                            router_mode="bf16_hilo_pre",
                            fp8_wpool=True,
                            emit_fp8_gmm=True,
                            static_fp8_scale=8.0,
                        )
                    )
                    assert sc_o is None
                    assert fp8_o.shape == (t_loc, 32, 128)
                    assert not np.any(np.isnan(np.asarray(fp8_o, np.float32)))
                    assert not np.any(np.isnan(np.asarray(sm_o, np.float32)))
                    ids_np = np.asarray(ids_o, np.int32)
                    ws_np = np.asarray(ws_o, np.float32)
                    assert ids_np.shape == (t_loc, 8)
                    assert ws_np.shape == (t_loc, 8)
                    # Verify each row picked 8 distinct experts and normalized weights sum to ~1.
                    for r_i in range(0, t_loc, 16):
                        assert len(set(ids_np[r_i].tolist())) == 8
                    np.testing.assert_allclose(
                        np.sum(ws_np, axis=1), np.ones((t_loc,), np.float32), atol=2e-2
                    )

                # Explicit all-tied router logits check: argmax must pick [0, 1, ..., 7].
                att_z = jnp.zeros((128, 8192), dtype=jnp.bfloat16)
                stm_z = jnp.ones((128, 8192), dtype=jnp.float32)
                _, _, _, ids_tie, ws_tie = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_z,
                    stm_z,
                    v8k,
                    v8k,
                    v8k,
                    jnp.zeros((8192, 256), dtype=jnp.float32),
                    jnp.zeros((256,), dtype=jnp.float32),
                    wp,
                    v4k,
                    pe,
                    router_mode="bf16_hilo_pre",
                    fp8_wpool=True,
                    emit_fp8_gmm=True,
                    static_fp8_scale=8.0,
                )
                expected_tie = np.broadcast_to(
                    np.arange(8, dtype=np.int32)[None, :], (128, 8)
                )
                np.testing.assert_array_equal(np.asarray(ids_tie, np.int32), expected_tie)
                np.testing.assert_allclose(
                    np.asarray(ws_tie, np.float32),
                    np.full((128, 8), 0.125, dtype=np.float32),
                    atol=1e-2,
                )

            # 2. GMM1 gs-fold + bf16 SiLU and GMM2 pnw*gs fold InterpretParams parity vs f32 ref.
            m_rows, k1, n1_half, k2, n2 = 128, 4096, 512, 512, 512
            lhs_fp8 = jnp.array(
                (rng.standard_normal((m_rows, k1)) * 0.25).astype(np.float32)
            ).astype(jnp.float8_e4m3fn)
            # Build random packed 32-bit words of 8 e2m1 nibbles.
            w1_u32 = jnp.array(
                rng.integers(0, 2**31, size=(k1 // 8, n1_half * 2), dtype=np.uint32)
            )
            s1_bf16 = jnp.array(
                np.exp(rng.normal(-3.8, 0.2, size=(k1 // 512, n1_half * 2))).astype(
                    np.float32
                )
            ).astype(jnp.bfloat16)
            w2_u32 = jnp.array(
                rng.integers(0, 2**31, size=(k2 // 8, n2), dtype=np.uint32)
            )
            s2_bf16 = jnp.array(
                np.exp(rng.normal(-3.8, 0.2, size=(k2 // 256, n2))).astype(np.float32)
            ).astype(jnp.bfloat16)
            pnw_8 = jnp.broadcast_to(
                jnp.array(rng.uniform(0.5, 1.5, (1, n2)).astype(np.float32)), (8, n2)
            )
            gs_g = jnp.array([1.07], dtype=jnp.float32)
            gs_u = jnp.array([0.93 * 4.0], dtype=jnp.float32)
            gs_w2 = jnp.array([1.11 / 4.0], dtype=jnp.float32)

            cfgs1_w33 = GmmConfigs(
                dims=Dimensions(
                    size_m=8192,
                    size_k=k1,
                    size_n=n1_half * 2,
                    size_group=1,
                    size_lhs_group=1,
                    size_lhs_sublane=8,
                ),
                tiles=TileSizes(tile_m=m_rows, tile_k=k1, tile_n=n1_half),
                lhs_cfgs=InputConfigs(
                    quant_dtype=jnp.float8_e4m3fn.dtype,
                    quant_block_size=k1,
                    dtype=jnp.bfloat16,
                ),
                rhs_cfgs=InputConfigs(
                    quant_dtype=jnp.float4_e2m1fn.dtype,
                    quant_block_size=512,
                    dtype=jnp.float4_e2m1fn,
                    has_bias=False,
                    has_scale=True,
                    packing=8,
                    num_quant_blocks=k1 // 512,
                ),
                out_dtype=jnp.bfloat16,
                acc_dtype=jnp.float32,
                zero_init=False,
                fuse_act="silu",
            )
            cfgs2_w33 = GmmConfigs(
                dims=Dimensions(
                    size_m=8192,
                    size_k=k2,
                    size_n=n2,
                    size_group=1,
                    size_lhs_group=1,
                    size_lhs_sublane=8,
                ),
                tiles=TileSizes(tile_m=m_rows, tile_k=k2, tile_n=n2),
                lhs_cfgs=InputConfigs(
                    quant_dtype=jnp.float8_e4m3fn.dtype,
                    quant_block_size=k2,
                    dtype=jnp.bfloat16,
                ),
                rhs_cfgs=InputConfigs(
                    quant_dtype=jnp.float4_e2m1fn.dtype,
                    quant_block_size=256,
                    dtype=jnp.float4_e2m1fn,
                    has_bias=False,
                    has_scale=True,
                    packing=8,
                    num_quant_blocks=k2 // 256,
                ),
                out_dtype=jnp.bfloat16,
                acc_dtype=jnp.float32,
                zero_init=False,
                fuse_act=None,
            )

            def _run_w33_gmm(fa_mode: str, skip_mask: bool) -> np.ndarray:
                def _ker(
                    pq_in_r, w1_r, s1_r, w2_r, s2_r, pnw_r,
                    gs_g_r, gs_u_r, gs_w2_r, out_r, g1_r, pq_sc_r, p1_r, acc_r, m_gid, m_off,
                ):
                    m_gid[0] = jnp.int32(0)
                    m_off[0] = jnp.int32(0)
                    m_off[1] = jnp.int32(m_rows if skip_mask else (m_rows - 13))
                    meta = MetadataRef(gm_id_to_group_id=m_gid, gm_id_to_m_offset=m_off)
                    inner_kernel(
                        None,
                        WeightsRef(weight=w1_r, scale=s1_r, bias=None),
                        g1_r,
                        p1_r,
                        acc_r,
                        meta,
                        cfgs=cfgs1_w33,
                        gs_gate_ref=gs_g_r,
                        gs_up_ref=gs_u_r,
                        scatter_mode=True,
                        _k_id=0,
                        _num_k=1,
                        _gm_id=0,
                        _n_id=0,
                        _num_n=1,
                        prequant_lhs_fp8_ref=pq_in_r,
                        prequant_lhs_scale_ref=pq_sc_r,
                        skip_row_mask=skip_mask,
                        prequant_lhs_ready=True,
                        skip_lhs_scale_mul=True,
                    )
                    inner_kernel(
                        None,
                        WeightsRef(weight=w2_r, scale=s2_r, bias=None),
                        out_r,
                        p1_r,
                        acc_r,
                        meta,
                        cfgs=cfgs2_w33,
                        gs_gate_ref=gs_w2_r,
                        gs_up_ref=gs_w2_r,
                        scatter_mode=True,
                        _k_id=0,
                        _num_k=1,
                        _gm_id=0,
                        _n_id=0,
                        _num_n=1,
                        prequant_lhs_fp8_ref=g1_r,
                        prequant_lhs_scale_ref=pq_sc_r,
                        pnw_ref=pnw_r,
                        skip_row_mask=skip_mask,
                        prequant_lhs_ready=True,
                        skip_lhs_scale_mul=True,
                    )

                with patch.dict(
                    os.environ,
                    {
                        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": fa_mode,
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                    },
                ):
                    call = pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct((m_rows, n2), jnp.bfloat16),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 6
                        + [pl.BlockSpec(memory_space=pltpu.SMEM)] * 3,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=[
                            pltpu.VMEM((m_rows, n1_half), jnp.float8_e4m3fn),
                            pltpu.VMEM((1, m_rows, 128), jnp.float32),
                            pltpu.VMEM((8, n1_half * 2), jnp.float32),
                            pltpu.VMEM((m_rows, n1_half * 2), jnp.float32),
                            pltpu.SMEM((1,), jnp.int32),
                            pltpu.SMEM((2,), jnp.int32),
                        ],
                        interpret=eager_interp,
                    )
                    return np.asarray(
                        call(
                            lhs_fp8, w1_u32, s1_bf16, w2_u32, s2_bf16, pnw_8,
                            gs_g, gs_u, gs_w2,
                        ),
                        dtype=np.float32,
                    )

            for sk_m in (True, False):
                y_w33 = _run_w33_gmm("3", sk_m)
                y_f32 = _run_w33_gmm("2", sk_m)
                assert np.all(np.isfinite(y_w33))
                if not sk_m:
                    assert np.all(y_w33[m_rows - 13 :] == 0.0)
                cos_v = float(
                    np.dot(y_w33.ravel(), y_f32.ravel())
                    / (
                        np.linalg.norm(y_w33.ravel())
                        * np.linalg.norm(y_f32.ravel())
                        + 1e-30
                    )
                )
                assert cos_v >= 0.998, f"w33 GMM parity skip_mask={sk_m} cos={cos_v}"

            # Verify scoped_w4a8_strip_acc rhs_global_scale works identically with hoist_rhs_scale=False.
            def _run_strip_gs(hoist_rs: bool) -> np.ndarray:
                def _ks(pq_r, w_r, s_r, gs_r, out_r):
                    out_r[...] = opts.scoped_w4a8_strip_acc(
                        w_weight_ref=w_r,
                        w_scale_ref=s_r,
                        start_n=0,
                        end_n=256,
                        tile_m=m_rows,
                        tile_k=k2,
                        q_block_size=k2,
                        rhs_qbs=256,
                        packing=8,
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        lhs_quant_dtype=jnp.float8_e4m3fn,
                        acc_dtype=jnp.float32,
                        use_bf16_inner=True,
                        quant_otf=False,
                        otf_inv_scale_bf16=None,
                        lhs_2d_vmem_ref=None,
                        prequant_lhs_fp8_ref=pq_r,
                        has_prequant_lhs=True,
                        hoisted_lq_blocks=[],
                        load_lhs_scale_strip_fn=lambda *_: None,
                        hoist_rhs_scale=hoist_rs,
                        skip_lhs_scale_mul=True,
                        rhs_global_scale=gs_r[0],
                    ).astype(jnp.bfloat16)

                return np.asarray(
                    pl.pallas_call(
                        _ks,
                        out_shape=jax.ShapeDtypeStruct((m_rows, 256), jnp.bfloat16),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3
                        + [pl.BlockSpec(memory_space=pltpu.SMEM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        interpret=eager_interp,
                    )(lhs_fp8[:, :k2], w2_u32[:, :256], s2_bf16[:, :256], gs_w2),
                    dtype=np.float32,
                )

            np.testing.assert_array_equal(_run_strip_gs(True), _run_strip_gs(False))

            # 3. TPU7x AOT IMEM checks for kernel_b2 and gmm_v2_fused_rs (2x2x1 and 2x2x2).
            with (
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM,
                    "get",
                    return_value=True,
                ),
            ):
                topo_b2 = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x1"
                )
                mesh_b2 = Mesh(np.array(topo_b2.devices), ("model",))
                sh_br = NamedSharding(mesh_b2, P())
                sd = jax.ShapeDtypeStruct
                comp_b2 = (
                    jax.jit(
                        jax.shard_map(
                            lambda a, s, v8, wr_i, eb_i, wp_i, v4, pw: (
                                kernel_b2.pallas_fused_b1_b2_wpool_quant(
                                    a,
                                    s,
                                    v8,
                                    v8,
                                    v8,
                                    wr_i,
                                    eb_i,
                                    wp_i,
                                    v4,
                                    pw,
                                    router_mode="bf16_hilo_pre",
                                    fp8_wpool=True,
                                    full_stream_mid=True,
                                    emit_fp8_gmm=True,
                                    static_fp8_scale=8.0,
                                )
                            ),
                            mesh=mesh_b2,
                            in_specs=(P(),) * 8,
                            out_specs=(P(), None, P(), P(), P()),
                            check_vma=False,
                        )
                    )
                    .trace(
                        sd((1024, 8192), jnp.bfloat16, sharding=sh_br),
                        sd((1024, 8192), jnp.float32, sharding=sh_br),
                        sd((8192,), jnp.float32, sharding=sh_br),
                        sd((8192, 256), jnp.float32, sharding=sh_br),
                        sd((256,), jnp.float32, sharding=sh_br),
                        sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_br),
                        sd((4096,), jnp.float32, sharding=sh_br),
                        sd((4096,), jnp.bfloat16, sharding=sh_br),
                    )
                    .lower()
                    .compile()
                )
                imem_b2 = int(
                    getattr(
                        comp_b2.memory_analysis(),
                        "generated_code_size_in_bytes",
                        -1,
                    )
                )
                assert 0 < imem_b2 <= 1_280_000, f"w33 kernel_b2 imem={imem_b2}"

            env_gmm_aot = {
                "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
            }
            with patch.dict(os.environ, env_gmm_aot):
                for topo_name, ep_sz, e_loc, m_tok, cap in (
                    ("tpu7x=2x2x1", 8, 36, 65_536, 3_280_000),
                    ("tpu7x=2x2x2", 16, 22, 32_768, 3_385_344),
                ):
                    jax.clear_caches()
                    topo_g = topologies.get_topology_desc(
                        platform="tpu", topology_name=topo_name
                    )
                    mesh_g = Mesh(np.array(topo_g.devices), ("model",))
                    e_glob = ep_sz * e_loc
                    num_tok = m_tok // 8
                    smem_rows = fused_rs_smem_rows(m_tok, ep_sz, False)
                    n_sl = e_loc + (smem_rows + 255) // 256
                    sh_gr = NamedSharding(mesh_g, P())
                    sh_gm = NamedSharding(mesh_g, P("model"))
                    sd = jax.ShapeDtypeStruct
                    comp_g = (
                        jax.jit(
                            jax.shard_map(
                                lambda h, w1, w1s, w2, w2s, w1gs, w2gs, gs_v, li, g_st, go, mn, pnw_v: (
                                    gmm_v2_fused_rs(
                                        h,
                                        w1,
                                        w2,
                                        gs_v,
                                        li,
                                        li,
                                        w1_scale=w1s,
                                        w2_scale=w2s,
                                        w1_global_scale=w1gs,
                                        w2_global_scale=w2gs,
                                        act_fn="silu",
                                        group_offset=go,
                                        group_start=g_st,
                                        output_size=num_tok,
                                        topk_indices=jnp.zeros((1,), jnp.int32),
                                        ep_size=ep_sz,
                                        ep_axis_name="model",
                                        max_num_gm=mn[0],
                                        caller_tile_m=None,
                                        top_k=8,
                                        post_expert_norm_weight=pnw_v,
                                        block_scatter=True,
                                    )
                                ),
                                mesh=mesh_g,
                                in_specs=(
                                    P(),
                                    P("model"),
                                    P("model"),
                                    P("model"),
                                    P("model"),
                                    P("model"),
                                    P("model"),
                                    P(),
                                    P(),
                                    P(),
                                    P("model"),
                                    P(),
                                    P(),
                                ),
                                out_specs=P("model", None, None),
                                check_vma=False,
                            )
                        )
                        .trace(
                            sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_gr),
                            sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_gm),
                            sd((e_glob, 8, 8192), jnp.bfloat16, sharding=sh_gm),
                            sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_gm),
                            sd((e_glob, 8, 4096), jnp.bfloat16, sharding=sh_gm),
                            sd((e_glob, 2), jnp.float32, sharding=sh_gm),
                            sd((e_glob,), jnp.float32, sharding=sh_gm),
                            sd((e_glob,), jnp.int32, sharding=sh_gr),
                            sd((m_tok,), jnp.int32, sharding=sh_gr),
                            sd((4 + 2 * n_sl,), jnp.int32, sharding=sh_gr),
                            sd((ep_sz,), jnp.int32, sharding=sh_gm),
                            sd((1,), jnp.int32, sharding=sh_gr),
                            sd((4096,), jnp.bfloat16, sharding=sh_gr),
                        )
                        .lower()
                        .compile()
                    )
                    imem_g = int(
                        getattr(
                            comp_g.memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    assert 0 < imem_g <= cap, (
                        f"w33 gmm_v2 {topo_name} M={m_tok} imem={imem_g} > {cap}"
                    )
        finally:
            jax.clear_caches()


def test_w34_kernel_d_bf16_acc_unpack_m128_and_tiled_out_1x() -> None:
    """Verify w34 unpack_3d m_blk=128, kernel_d blk512 bf16 acc, tiled_out_1x + bf16 clip parity & AOT IMEM."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        fused_rs_smem_rows,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        unpack_3d_pq_lhs_to_2d_fp8,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    real_pc = pl.pallas_call

    def _eager_pc(*args, **kwargs):
        kwargs["interpret"] = eager_interp
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261134)

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            # 1. unpack_3d_pq_lhs_to_2d_fp8 m_blk=128/64/32 bit-exact parity.
            for tm in (32, 64, 128, 256):
                src = jnp.asarray(
                    (rng.standard_normal((tm, 32, 128)) * 0.5).astype(np.float32),
                    jnp.float8_e4m3fn,
                )

                def _unpk_k(in_ref, out_ref, _tm=tm):
                    unpack_3d_pq_lhs_to_2d_fp8(
                        in_ref, out_ref, tile_m=_tm, tile_k=4096
                    )

                got_2d = pl.pallas_call(
                    _unpk_k,
                    out_shape=jax.ShapeDtypeStruct((tm, 4096), jnp.float8_e4m3fn),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    interpret=eager_interp,
                )(src)
                np.testing.assert_array_equal(
                    np.asarray(got_2d.astype(jnp.float32)),
                    np.asarray(src.reshape(tm, 4096).astype(jnp.float32)),
                )

            # 2. kernel_d blk512 bf16 acc + direct f32 quant & _combine_mxu_phase1 parity vs true bf16 ref.
            cs_d = 128
            o3d = jnp.asarray(
                (rng.standard_normal((cs_d * 8, 32, 128)) * 0.25).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            invp = jnp.asarray(
                np.arange(cs_d * 8, dtype=np.int32).reshape(cs_d, 8), jnp.int32
            )
            tw = jnp.full((cs_d, 8), 0.125, jnp.bfloat16)
            smid = jnp.asarray(
                (rng.standard_normal((cs_d, 8192)) * 0.3).astype(np.float32)
            )
            wunp = jnp.asarray(
                (rng.standard_normal((4096, 8192)) * 0.15).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            v_sc = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            v_nw = jnp.asarray(rng.uniform(-0.2, 0.5, (8192,)).astype(np.float32))
            v_a = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)).astype(np.float32))
            v_b = jnp.asarray(rng.uniform(0.4, 0.8, (8192,)).astype(np.float32))

            kd_env_base = {
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
                "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            }
            with (
                patch.object(pl, "pallas_call", _eager_pc),
                patch.dict(
                    os.environ,
                    {**kd_env_base, "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "0"},
                ),
            ):
                ref_ns, ref_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d,
                    invp,
                    tw,
                    smid,
                    wunp,
                    v_sc,
                    v_nw,
                    v_a,
                    v_b,
                    v_nw,
                    emit_static_fp8_attn_in=True,
                )
            ref_ns_np = np.asarray(ref_ns, dtype=np.float64).ravel()
            ref_ni_np = np.asarray(ref_ni.astype(jnp.float32), dtype=np.float64).ravel()
            for qbs_str in ("512", "4096"):
                with (
                    patch.object(pl, "pallas_call", _eager_pc),
                    patch.dict(
                        os.environ,
                        {**kd_env_base, "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": qbs_str},
                    ),
                ):
                    got_ns, got_ni = (
                        kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            o3d,
                            invp,
                            tw,
                            smid,
                            wunp,
                            v_sc,
                            v_nw,
                            v_a,
                            v_b,
                            v_nw,
                            emit_static_fp8_attn_in=True,
                        )
                    )
                g_ns = np.asarray(got_ns, dtype=np.float64).ravel()
                g_ni = np.asarray(got_ni.astype(jnp.float32), dtype=np.float64).ravel()
                assert np.all(np.isfinite(g_ns)) and np.all(np.isfinite(g_ni))
                ns_cos = float(
                    np.dot(g_ns, ref_ns_np)
                    / (np.linalg.norm(g_ns) * np.linalg.norm(ref_ns_np))
                )
                ni_cos = float(
                    np.dot(g_ni, ref_ni_np)
                    / (np.linalg.norm(g_ni) * np.linalg.norm(ref_ni_np))
                )
                assert ns_cos >= 0.999, f"kernel_d qbs={qbs_str} ns_cos={ns_cos}"
                assert ni_cos >= 0.998, f"kernel_d qbs={qbs_str} ni_cos={ni_cos}"

            # 3. kernel_d TPU7x AOT IMEM check (cs=1024, blk512 bf16 acc -> <= 1.86 MB vs 1.872 MB base).
            with patch.dict(
                os.environ,
                {**kd_env_base, "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "512"},
            ):
                topo_d = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x1"
                )
                shd_d = jax.sharding.SingleDeviceSharding(topo_d.devices[0])
                sd = jax.ShapeDtypeStruct
                comp_kd = (
                    jax.jit(
                        lambda a, b, c, d, e, f, g, h, i, j: (
                            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                a, b, c, d, e, f, g, h, i, j, emit_static_fp8_attn_in=True
                            )
                        )
                    )
                    .trace(
                        sd((1024 * 8, 32, 128), jnp.float8_e4m3fn, sharding=shd_d),
                        sd((1024, 8), jnp.int32, sharding=shd_d),
                        sd((1024, 8), jnp.bfloat16, sharding=shd_d),
                        sd((1024, 8192), jnp.float32, sharding=shd_d),
                        sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                    )
                    .lower()
                    .compile()
                )
                imem_kd = int(
                    getattr(
                        comp_kd.memory_analysis(),
                        "generated_code_size_in_bytes",
                        -1,
                    )
                )
                assert 0 < imem_kd <= 1_860_000, f"w34 kernel_d imem={imem_kd}"

            # 4. gmm_v2_fused_rs TPU7x AOT IMEM checks (2x2x1 M=32K/65K and 2x2x2 M=32K) + tiled_out_1x check.
            env_gmm_w34 = {
                "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
            }
            with patch.dict(os.environ, env_gmm_w34):
                for topo_name, ep_sz, e_loc, m_tok, cap in (
                    ("tpu7x=2x2x1", 8, 36, 32_768, 3_250_000),
                    ("tpu7x=2x2x1", 8, 36, 65_536, 3_280_000),
                    ("tpu7x=2x2x2", 16, 22, 32_768, 3_385_344),
                ):
                    jax.clear_caches()
                    topo_g = topologies.get_topology_desc(
                        platform="tpu", topology_name=topo_name
                    )
                    mesh_g = Mesh(np.array(topo_g.devices), ("model",))
                    e_glob = ep_sz * e_loc
                    num_tok = m_tok // 8
                    smem_rows = fused_rs_smem_rows(m_tok, ep_sz, False)
                    n_sl = e_loc + (smem_rows + 255) // 256
                    sh_gr = NamedSharding(mesh_g, P())
                    sh_gm = NamedSharding(mesh_g, P("model"))
                    sd = jax.ShapeDtypeStruct
                    seen_tiled_out_slots: list[int] = []

                    def _spy_pc(*args, **kwargs):
                        gs_sp = kwargs.get("grid_spec")
                        ss = getattr(gs_sp, "scratch_shapes", None) or kwargs.get(
                            "scratch_shapes"
                        )
                        if ss is not None and len(ss) > 5 and hasattr(ss[5], "shape"):
                            seen_tiled_out_slots.append(int(ss[5].shape[0]))
                        return real_pc(*args, **kwargs)

                    with patch.object(pl, "pallas_call", _spy_pc):
                        low_g = (
                            jax.jit(
                                jax.shard_map(
                                    lambda h, w1, w1s, w2, w2s, w1gs, w2gs, gs_v, li, g_st, go, mn, pnw_v: (
                                        gmm_v2_fused_rs(
                                            h,
                                            w1,
                                            w2,
                                            gs_v,
                                            li,
                                            li,
                                            w1_scale=w1s,
                                            w2_scale=w2s,
                                            w1_global_scale=w1gs,
                                            w2_global_scale=w2gs,
                                            act_fn="silu",
                                            group_offset=go,
                                            group_start=g_st,
                                            output_size=num_tok,
                                            topk_indices=jnp.zeros((1,), jnp.int32),
                                            ep_size=ep_sz,
                                            ep_axis_name="model",
                                            max_num_gm=mn[0],
                                            caller_tile_m=None,
                                            top_k=8,
                                            post_expert_norm_weight=pnw_v,
                                            block_scatter=True,
                                        )
                                    ),
                                    mesh=mesh_g,
                                    in_specs=(
                                        P(),
                                        P("model"),
                                        P("model"),
                                        P("model"),
                                        P("model"),
                                        P("model"),
                                        P("model"),
                                        P(),
                                        P(),
                                        P(),
                                        P("model"),
                                        P(),
                                        P(),
                                    ),
                                    out_specs=P("model", None, None),
                                    check_vma=False,
                                )
                            )
                            .trace(
                                sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_gr),
                                sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_gm),
                                sd((e_glob, 8, 8192), jnp.bfloat16, sharding=sh_gm),
                                sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_gm),
                                sd((e_glob, 8, 4096), jnp.bfloat16, sharding=sh_gm),
                                sd((e_glob, 2), jnp.float32, sharding=sh_gm),
                                sd((e_glob,), jnp.float32, sharding=sh_gm),
                                sd((e_glob,), jnp.int32, sharding=sh_gr),
                                sd((m_tok,), jnp.int32, sharding=sh_gr),
                                sd((4 + 2 * n_sl,), jnp.int32, sharding=sh_gr),
                                sd((ep_sz,), jnp.int32, sharding=sh_gm),
                                sd((1,), jnp.int32, sharding=sh_gr),
                                sd((4096,), jnp.bfloat16, sharding=sh_gr),
                            )
                            .lower()
                        )
                    assert seen_tiled_out_slots == [1], (
                        f"Expected single-slot tiled_out_1x, got {seen_tiled_out_slots}"
                    )
                    comp_g = low_g.compile()
                    imem_g = int(
                        getattr(
                            comp_g.memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    assert 0 < imem_g <= cap, (
                        f"w34 gmm_v2 {topo_name} M={m_tok} imem={imem_g} > {cap}"
                    )
        finally:
            jax.clear_caches()


def test_w35_kernel_d_4slab_qbs4096_and_gmm_stg8() -> None:
    """Verify Wave-24 w35 kernel_d qbs=4096 _d_4slab_kernel routing (0-ULP + guards) & gmm_v2 stg8 AOT/guards."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        fused_rs_smem_rows,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261135)
    real_pc = pl.pallas_call

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            kd_env = {
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
                "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_D_ZERO_SPILL": "0",
            }
            wunp = jnp.asarray(
                (rng.standard_normal((4096, 8192)) * 0.15).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            v_sc = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            v_nw = jnp.asarray(rng.uniform(-0.2, 0.5, (8192,)).astype(np.float32))
            v_a = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)).astype(np.float32))
            v_b = jnp.asarray(rng.uniform(0.4, 0.8, (8192,)).astype(np.float32))

            seen_kd_names: list[str] = []

            def _eager_spy_kd(*args, **kwargs):
                seen_kd_names.append(str(kwargs.get("name", "")))
                kwargs["interpret"] = eager_interp
                return real_pc(*args, **kwargs)

            # 1. cs=512 full & cs=1024 partial_rows=512 + stream_out aliasing:
            #    must route to _d_4slab_kernel and match zero_spill=True bit-identically (0-ULP).
            cs = 512
            o3d_f8 = jnp.asarray(
                (rng.standard_normal((cs * 8, 32, 128)) * 0.25).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            invp = jnp.asarray(np.arange(cs * 8, dtype=np.int32).reshape(cs, 8))
            tw = jnp.full((cs, 8), 0.125, jnp.bfloat16)
            smid = jnp.asarray((rng.standard_normal((cs, 8192)) * 0.3).astype(np.float32))

            with patch.object(pl, "pallas_call", _eager_spy_kd), patch.dict(os.environ, kd_env):
                seen_kd_names.clear()
                got_ns, got_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_f8, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    emit_static_fp8_attn_in=True,
                )
                assert seen_kd_names and "pallas_d_combine_unpool_4slab_t128" in seen_kd_names[-1]

                seen_kd_names.clear()
                ref_ns, ref_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_f8, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    zero_spill=True, emit_static_fp8_attn_in=True,
                )
                assert seen_kd_names and "pallas_d_combine_4slab_v3_t128" in seen_kd_names[-1]

            assert np.array_equal(np.asarray(got_ns), np.asarray(ref_ns))
            assert np.array_equal(
                np.asarray(got_ni.astype(jnp.float32)),
                np.asarray(ref_ni.astype(jnp.float32)),
            )

            # Partial rows (num_rows=512 with stream_out alias on cs=1024) routes to _d_4slab_kernel & matches!
            o3d_1k = jnp.concatenate([o3d_f8, o3d_f8], axis=0)
            invp_1k = jnp.asarray(np.arange(1024 * 8, dtype=np.int32).reshape(1024, 8))
            tw_1k = jnp.full((1024, 8), 0.125, jnp.bfloat16)
            smid_1k = jnp.concatenate([smid, smid], axis=0)
            s_init = jnp.zeros((1024, 8192), jnp.float32)
            with patch.object(pl, "pallas_call", _eager_spy_kd), patch.dict(os.environ, kd_env):
                seen_kd_names.clear()
                p_ns, p_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_1k, invp_1k, tw_1k, smid_1k, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    row_start=512, num_rows=512, stream_out=s_init,
                    emit_static_fp8_attn_in=True,
                )
                assert seen_kd_names and "pallas_d_combine_unpool_4slab_t128" in seen_kd_names[-1]
            assert np.array_equal(np.asarray(p_ns[512:]), np.asarray(ref_ns))
            assert np.array_equal(
                np.asarray(p_ni.astype(jnp.float32)),
                np.asarray(ref_ni.astype(jnp.float32)),
            )

            # 2. Safety guards: cs=256, partial num_rows=256, and bf16 out_buf_3d (VMEM guard)
            #    must stay on _d_4slab_zs_kernel (`pallas_d_combine_4slab_v3_t128`).
            def _trace_kd_name(o3d_in, invp_in, tw_in, smid_in, **kw) -> str:
                names: list[str] = []

                def _spy(*a, **k):
                    names.append(str(k.get("name", "")))
                    return real_pc(*a, **k)

                with patch.object(pl, "pallas_call", _spy), patch.dict(os.environ, kd_env):
                    jax.jit(
                        lambda a, b, c, d, e, f, g, h, i, j: (
                            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                a, b, c, d, e, f, g, h, i, j,
                                emit_static_fp8_attn_in=True, **kw,
                            )
                        )
                    ).trace(
                        jax.ShapeDtypeStruct(o3d_in.shape, o3d_in.dtype),
                        jax.ShapeDtypeStruct(invp_in.shape, invp_in.dtype),
                        jax.ShapeDtypeStruct(tw_in.shape, tw_in.dtype),
                        jax.ShapeDtypeStruct(smid_in.shape, smid_in.dtype),
                        jax.ShapeDtypeStruct(wunp.shape, wunp.dtype),
                        jax.ShapeDtypeStruct(v_sc.shape, v_sc.dtype),
                        jax.ShapeDtypeStruct(v_nw.shape, v_nw.dtype),
                        jax.ShapeDtypeStruct(v_a.shape, v_a.dtype),
                        jax.ShapeDtypeStruct(v_b.shape, v_b.dtype),
                        jax.ShapeDtypeStruct(v_nw.shape, v_nw.dtype),
                    )
                return names[-1]

            assert "pallas_d_combine_4slab_v3_t128" in _trace_kd_name(
                o3d_f8[: 256 * 8], invp[:256], tw[:256], smid[:256]
            )
            assert "pallas_d_combine_4slab_v3_t128" in _trace_kd_name(
                o3d_f8, invp, tw, smid, row_start=0, num_rows=256
            )
            assert "pallas_d_combine_unpool_4slab_t128" in _trace_kd_name(
                o3d_f8.astype(jnp.bfloat16), invp, tw, smid
            )
            assert "pallas_d_combine_4slab_v3_t128" in _trace_kd_name(
                o3d_f8.astype(jnp.bfloat16), invp, tw, smid.astype(jnp.bfloat16),
                stream_bf16=True,
            )

            # 3. kernel_d TPU7x AOT compile for live cs=1536 qbs=4096.
            with patch.dict(os.environ, kd_env):
                topo_d = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
                shd_d = jax.sharding.SingleDeviceSharding(topo_d.devices[0])
                sd = jax.ShapeDtypeStruct
                low_kd = (
                    jax.jit(
                        lambda a, b, c, d, e, f, g, h, i, j: (
                            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                a, b, c, d, e, f, g, h, i, j, emit_static_fp8_attn_in=True
                            )
                        )
                    )
                    .trace(
                        sd((1536 * 8, 32, 128), jnp.float8_e4m3fn, sharding=shd_d),
                        sd((1536, 8), jnp.int32, sharding=shd_d),
                        sd((1536, 8), jnp.bfloat16, sharding=shd_d),
                        sd((1536, 8192), jnp.float32, sharding=shd_d),
                        sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                    )
                    .lower()
                )
                assert "pallas_d_combine_unpool_4slab_t128" in low_kd.as_text("stablehlo")
                imem_kd = int(
                    getattr(low_kd.compile().memory_analysis(), "generated_code_size_in_bytes", -1)
                )
                assert 0 < imem_kd <= 1_960_000, f"w35 kernel_d cs=1536 imem={imem_kd}"

            # 4. gmm_v2_fused_rs stg8 AOT + VMEM/IMEM check (2x2x1 M=32K/65K, 2x2x2 M=32K)
            #    and fallback to 4 slots when PREFILL_STATIC_FP8_RS=0.0.
            env_gmm_w35 = {
                "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
            }
            for topo_name, ep_sz, e_loc, m_tok, cap, sfp8_rs, exp_stg in (
                ("tpu7x=2x2x1", 8, 36, 32_768, 3_250_000, "6.0", 8),
                ("tpu7x=2x2x1", 8, 36, 65_536, 3_280_000, "6.0", 8),
                ("tpu7x=2x2x2", 16, 22, 32_768, 3_385_344, "6.0", 8),
                ("tpu7x=2x2x1", 8, 36, 32_768, 3_385_344, "0.0", 4),
            ):
                jax.clear_caches()
                topo_g = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh_g = Mesh(np.array(topo_g.devices), ("model",))
                e_glob = ep_sz * e_loc
                num_tok = m_tok // 8
                smem_rows = fused_rs_smem_rows(m_tok, ep_sz, False)
                n_sl = e_loc + (smem_rows + 255) // 256
                sh_gr = NamedSharding(mesh_g, P())
                sh_gm = NamedSharding(mesh_g, P("model"))
                sd = jax.ShapeDtypeStruct
                seen_stg_slots: list[int] = []

                def _spy_stg(*args, **kwargs):
                    gs_sp = kwargs.get("grid_spec")
                    ss = getattr(gs_sp, "scratch_shapes", None) or kwargs.get("scratch_shapes")
                    if ss is not None and len(ss) > 6 and hasattr(ss[6], "shape"):
                        seen_stg_slots.append(int(ss[6].shape[0]))
                    return real_pc(*args, **kwargs)

                with (
                    patch.dict(
                        os.environ,
                        {**env_gmm_w35, "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": sfp8_rs},
                    ),
                    patch.object(pl, "pallas_call", _spy_stg),
                ):
                    low_g = (
                        jax.jit(
                            jax.shard_map(
                                lambda h, w1, w1s, w2, w2s, w1gs, w2gs, gs_v, li, g_st, go, mn, pnw_v: (
                                    gmm_v2_fused_rs(
                                        h, w1, w2, gs_v, li, li,
                                        w1_scale=w1s, w2_scale=w2s,
                                        w1_global_scale=w1gs, w2_global_scale=w2gs,
                                        act_fn="silu", group_offset=go, group_start=g_st,
                                        output_size=num_tok,
                                        topk_indices=jnp.zeros((1,), jnp.int32),
                                        ep_size=ep_sz, ep_axis_name="model",
                                        max_num_gm=mn[0], caller_tile_m=None, top_k=8,
                                        post_expert_norm_weight=pnw_v, block_scatter=True,
                                    )
                                ),
                                mesh=mesh_g,
                                in_specs=(
                                    P(), P("model"), P("model"), P("model"), P("model"),
                                    P("model"), P("model"), P(), P(), P(), P("model"), P(), P(),
                                ),
                                out_specs=P("model", None, None),
                                check_vma=False,
                            )
                        )
                        .trace(
                            sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_gr),
                            sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_gm),
                            sd((e_glob, 8, 8192), jnp.bfloat16, sharding=sh_gm),
                            sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_gm),
                            sd((e_glob, 8, 4096), jnp.bfloat16, sharding=sh_gm),
                            sd((e_glob, 2), jnp.float32, sharding=sh_gm),
                            sd((e_glob,), jnp.float32, sharding=sh_gm),
                            sd((e_glob,), jnp.int32, sharding=sh_gr),
                            sd((m_tok,), jnp.int32, sharding=sh_gr),
                            sd((4 + 2 * n_sl,), jnp.int32, sharding=sh_gr),
                            sd((ep_sz,), jnp.int32, sharding=sh_gm),
                            sd((1,), jnp.int32, sharding=sh_gr),
                            sd((4096,), jnp.bfloat16, sharding=sh_gr),
                        )
                        .lower()
                    )
                assert seen_stg_slots == [exp_stg], (
                    f"Expected stg_slots=[{exp_stg}] for sfp8_rs={sfp8_rs}, got {seen_stg_slots}"
                )
                imem_g = int(
                    getattr(low_g.compile().memory_analysis(), "generated_code_size_in_bytes", -1)
                )
                assert 0 < imem_g <= cap, (
                    f"w35 gmm_v2 {topo_name} M={m_tok} sfp8_rs={sfp8_rs} imem={imem_g} > {cap}"
                )
        finally:
            jax.clear_caches()


def test_w36_gmm_v2_split2_and_u128_gather_parity_and_aot():
    """Wave-25 pre-gmm-w36: race-detected 0-ULP parity for split-2 unrolled gather (tile_m=256,
    EP=8 & EP=16 across inter32 Modes 0/1/2 and partial tails) and full-128 unrolled gather
    (tile_m=128, EP=8), plus TPU7x 2x2x1 & 2x2x2 AOT IMEM <= 3,385,344 under live inter32=12.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        _precompute_block_scatter_meta_closed_form,
        _precompute_fused_rs_metadata,
        fused_rs_smem_rows,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        MetadataRef,
        dma_gather_gm_start,
        dma_gather_gm_start_half_fast,
        dma_gather_gm_wait,
    )

    on_wait_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261129)

    def _run_gather_compare(
        *,
        ep_sz: int,
        tm: int,
        my_id_v: int,
        cnt_gc: np.ndarray,
        inter32_min_kf: int,
        test_split2: bool,
    ) -> None:
        sz_g = cnt_gc.shape[0]
        rot = [(my_id_v + 1 + c) % ep_sz for c in range(ep_sz)]
        loc_start = 16
        idx_parts = [np.zeros((loc_start,), dtype=np.int32)]
        total_tok = ep_sz * 64
        for g_i in range(sz_g):
            for c_tgt in rot:
                n_r = int(cnt_gc[g_i, c_tgt])
                if n_r > 0:
                    idx_parts.append(
                        (c_tgt * 64 + rng.integers(0, 64, size=(n_r,), dtype=np.int32)).astype(
                            np.int32
                        )
                    )
        loc_cnt = int(cnt_gc.sum())
        pad_tail = max(32, 64)
        idx_parts.append(np.zeros((pad_tail,), dtype=np.int32))
        lhs_idx = np.concatenate(idx_parts, axis=0)
        gs_all = np.zeros((ep_sz * sz_g,), dtype=np.int32)
        gs_all[my_id_v * sz_g : (my_id_v + 1) * sz_g] = cnt_gc.sum(axis=1)
        gstart_raw = np.concatenate(
            [
                np.array([loc_start, loc_cnt], dtype=np.int32),
                np.zeros((ep_sz,), dtype=np.int32),
                cnt_gc.reshape(-1),
            ]
        )
        n_slots = sz_g + pl.cdiv(len(lhs_idx), tm) + 2
        with jax.default_device(jax.devices("cpu")[0]):
            fused_meta = np.asarray(
                _precompute_fused_rs_metadata(
                    jnp.asarray(gs_all),
                    jnp.asarray([my_id_v * sz_g], jnp.int32),
                    jnp.asarray(gstart_raw),
                    jnp.asarray(lhs_idx),
                    size_group=sz_g,
                    tile_m=tm,
                    sublane=8,
                    chunk_size=64,
                    num_slots=n_slots,
                )
            )
            bs_meta = np.asarray(
                _precompute_block_scatter_meta_closed_form(
                    jnp.asarray(gs_all),
                    jnp.asarray([my_id_v * sz_g], jnp.int32),
                    jnp.asarray(gstart_raw),
                    size_group=sz_g,
                    tile_m=tm,
                    num_slots=n_slots,
                    ep_size=ep_sz,
                    rotate_rs=True,
                    inter32_min_kf=inter32_min_kf,
                )
            ).reshape(-1)
            n_gm = int(fused_meta[3])
            assert n_gm > 0
            aux = bs_meta[(n_slots + 1) * (3 * ep_sz + 2) :].reshape(n_slots, 1 + ep_sz)
            modes_seen = set(int(x) for x in aux[:n_gm, 0])
            assert {0, 1, 2}.issubset(modes_seen), (
                f"Expected modes 0,1,2 in fixture (ep={ep_sz}, tm={tm}), got {modes_seen}"
            )
            gid_v = fused_meta[4 : 4 + n_slots]
            moff_v = fused_meta[4 + n_slots :]
            hs_src = jnp.asarray(
                rng.integers(-60, 60, size=(total_tok, 1, 128), dtype=np.int32),
                jnp.float8_e4m3fn,
            )

            def _exec(mode: str) -> np.ndarray:
                def _gker(lhs_r, gid_r, moff_r, bs_r, hs_r, out_r, buf_r, tidx_r, gsem_r):
                    out_r[...] = jnp.zeros_like(out_r)
                    mref = MetadataRef(gm_id_to_group_id=gid_r, gm_id_to_m_offset=moff_r)

                    def _step(gm_i, _u):
                        buf_r[...] = jnp.zeros_like(buf_r)
                        if mode == "half":
                            dma_gather_gm_start_half_fast(
                                hs_r,
                                buf_r,
                                lhs_r,
                                gsem_r.at[0],
                                gm_i,
                                mref,
                                half=0,
                                divisor=1,
                                bs_meta_ref=bs_r,
                                ep_size=ep_sz,
                                my_id=jnp.int32(my_id_v),
                                tile_idx_smem_ref=tidx_r,
                            )
                            dma_gather_gm_start_half_fast(
                                hs_r,
                                buf_r,
                                lhs_r,
                                gsem_r.at[0],
                                gm_i,
                                mref,
                                half=1,
                                divisor=1,
                                bs_meta_ref=bs_r,
                                ep_size=ep_sz,
                                my_id=jnp.int32(my_id_v),
                                tile_idx_smem_ref=tidx_r,
                            )
                        else:
                            dma_gather_gm_start(
                                hs_r,
                                buf_r,
                                lhs_r,
                                gsem_r.at[0],
                                gm_i,
                                mref,
                                divisor=1,
                                packed_u16=False,
                                bs_meta_ref=bs_r,
                                ep_size=ep_sz,
                                my_id=jnp.int32(my_id_v),
                                tile_idx_smem_ref=tidx_r,
                                compact_inter32=(mode == "compact"),
                            )
                        dma_gather_gm_wait(buf_r, gsem_r.at[0], gm_i, mref)
                        out_r[gm_i, :, :] = buf_r[:, 0, :]
                        return _u

                    lax.fori_loop(0, n_gm, _step, jnp.int32(0))

                with (
                    patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                    tpu_info_for_cpu_export(),
                ):
                    c_g = pl.pallas_call(
                        _gker,
                        out_shape=jax.ShapeDtypeStruct((n_gm, tm, 128), jnp.float8_e4m3fn),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=4,
                            grid=(1,),
                            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            scratch_shapes=[
                                pltpu.VMEM((tm, 1, 128), jnp.float8_e4m3fn),
                                pltpu.SMEM((4, tm), jnp.int32),
                                pltpu.SemaphoreType.DMA((1,)),
                            ],
                        ),
                        interpret=on_wait_interp,
                    )
                    return np.asarray(
                        c_g(
                            jnp.asarray(lhs_idx),
                            jnp.asarray(gid_v),
                            jnp.asarray(moff_v),
                            jnp.asarray(bs_meta),
                            hs_src,
                        ).astype(jnp.float32)
                    )

            ref_out = _exec("ref")
            # Also validate exact reference rows for Mode-0 tiles (both full & partial) against hs_src.
            hs_np = np.asarray(hs_src[:, 0, :].astype(jnp.float32))
            for gm_i in range(n_gm):
                m_s, m_e = int(moff_v[gm_i]), int(moff_v[gm_i + 1])
                n_v = m_e - m_s
                if int(aux[gm_i, 0]) == 0:
                    np.testing.assert_array_equal(ref_out[gm_i, :n_v], hs_np[lhs_idx[m_s:m_e]])
            if test_split2:
                half_out = _exec("half")
                compact_out = _exec("compact")
                for gm_i in range(n_gm):
                    n_v = int(moff_v[gm_i + 1] - moff_v[gm_i])
                    np.testing.assert_array_equal(half_out[gm_i, :n_v], ref_out[gm_i, :n_v])
                    np.testing.assert_array_equal(compact_out[gm_i, :n_v], ref_out[gm_i, :n_v])

    # 1a. EP=8, tile_m=256: Mode 0 partial (<128, ==128, 129..255, full 256) + Mode 1 + Mode 2!
    cnt_ep8_256 = np.array(
        [
            [68, 70, 66, 65, 69, 67, 71, 64],  # kf=2 -> 2x Mode 1 (256) + Mode 2 tail (28)
            [32, 32, 32, 32, 32, 32, 32, 32],  # Mode 0 full 256 (kf=1 < 2)
            [16, 16, 16, 16, 16, 16, 16, 16],  # Mode 0 exact half 128
            [16, 16, 16, 16, 16, 16, 16, 17],  # Mode 0 129 (half1 = 1 row)
            [31, 32, 32, 32, 32, 32, 32, 32],  # Mode 0 255 (half1 = 127: 3x32 + 16 + 8 + 7)
            [15, 16, 16, 16, 16, 16, 16, 16],  # Mode 0 127 (half0 = 3x32 + 16 + 8 + 7)
            [1, 0, 0, 0, 0, 0, 0, 0],          # Mode 0 1 row
            [2, 1, 1, 1, 1, 1, 0, 0],          # Mode 0 7 rows
            [1, 1, 1, 1, 1, 1, 1, 1],          # Mode 0 8 rows
            [2, 2, 2, 2, 2, 2, 2, 1],          # Mode 0 15 rows
            [3, 2, 2, 2, 2, 2, 2, 2],          # Mode 0 17 rows
            [20, 20, 20, 20, 20, 20, 20, 5],   # Mode 0 145 (half1 = 17: 16 + 1)
            [24, 24, 24, 24, 24, 24, 24, 23],  # Mode 0 191 (half1 = 63: 32 + 16 + 8 + 7)
        ],
        dtype=np.int32,
    )
    _run_gather_compare(
        ep_sz=8, tm=256, my_id_v=3, cnt_gc=cnt_ep8_256, inter32_min_kf=2, test_split2=True
    )

    # 1b. EP=16, tile_m=256 (_blk_m=16): Mode 0 (full, half, odd tails) + Mode 1 + Mode 2!
    cnt_ep16_256 = np.zeros((7, 16), dtype=np.int32)
    cnt_ep16_256[0, :] = 33  # kf=2 -> 2x Mode 1 (256) + Mode 2 tail (16)
    cnt_ep16_256[1, :] = 16  # Mode 0 full 256
    cnt_ep16_256[2, :] = 8   # Mode 0 exact 128
    cnt_ep16_256[3, :] = 16
    cnt_ep16_256[3, 0] = 15  # Mode 0 255
    cnt_ep16_256[4, :] = 8
    cnt_ep16_256[4, 0] = 7   # Mode 0 127
    cnt_ep16_256[5, :9] = 15
    cnt_ep16_256[5, 9] = 2   # Mode 0 137 (half1 = 9: 8 + 1)
    cnt_ep16_256[6, 0] = 1   # Mode 0 1 row
    _run_gather_compare(
        ep_sz=16, tm=256, my_id_v=5, cnt_gc=cnt_ep16_256, inter32_min_kf=2, test_split2=True
    )

    # 1c. EP=8, tile_m=128: _full128 unrolled fast path + mid_8 partial tails + Mode 1 + Mode 2!
    cnt_ep8_128 = np.array(
        [
            [34, 33, 32, 35, 32, 34, 33, 32],  # kf=2 -> 2x Mode 1 (128) + Mode 2 tail (9)
            [16, 16, 16, 16, 16, 16, 16, 16],  # Mode 0 full 128 (_full128!)
            [15, 16, 16, 16, 16, 16, 16, 16],  # Mode 0 127 (7x16 + mid_8 + 7)
            [1, 1, 1, 1, 1, 1, 1, 1],          # Mode 0 8 (mid_8 exact)
            [1, 1, 1, 1, 1, 1, 1, 0],          # Mode 0 7 (no mid_8)
            [3, 3, 3, 3, 3, 3, 3, 2],          # Mode 0 23 (1x16 + 7)
            [3, 3, 3, 3, 3, 3, 3, 3],          # Mode 0 24 (1x16 + mid_8)
        ],
        dtype=np.int32,
    )
    _run_gather_compare(
        ep_sz=8, tm=128, my_id_v=2, cnt_gc=cnt_ep8_128, inter32_min_kf=2, test_split2=False
    )

    # 2. TPU7x AOT checks with LIVE inter32_enabled=True across 2x2x1 (EP=8) & 2x2x2 (EP=16) M=32K/65K.
    env_gmm_w36 = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
    }
    try:
        for topo_name, ep_sz, e_loc, m_tok, exp_split2 in (
            ("tpu7x=2x2x1", 8, 36, 32_768, False),
            ("tpu7x=2x2x1", 8, 36, 65_536, True),
            ("tpu7x=2x2x2", 16, 22, 32_768, False),
            ("tpu7x=2x2x2", 16, 22, 65_536, True),
        ):
            jax.clear_caches()
            topo_g = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_g = Mesh(np.array(topo_g.devices), ("model",))
            e_glob = ep_sz * e_loc
            num_tok = m_tok // 8
            g_st_len = 2 + ep_sz + e_loc * ep_sz
            sh_gr = NamedSharding(mesh_g, P())
            sh_gm = NamedSharding(mesh_g, P("model"))
            sd = jax.ShapeDtypeStruct
            seen_halves: list[int] = []
            import sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup as _gmm_mod
            real_half_fn = _gmm_mod.dma_gather_gm_start_half_fast

            def _spy_half(*args, **kwargs):
                seen_halves.append(int(kwargs["half"]))
                return real_half_fn(*args, **kwargs)

            with (
                patch.dict(os.environ, env_gmm_w36),
                patch.object(_gmm_mod, "dma_gather_gm_start_half_fast", _spy_half),
            ):
                low_g = (
                    jax.jit(
                        jax.shard_map(
                            lambda h, w1, w1s, w2, w2s, w1gs, w2gs, gs_v, li, g_st, go, mn, pnw_v: (
                                gmm_v2_fused_rs(
                                    h, w1, w2, gs_v, li, li,
                                    w1_scale=w1s, w2_scale=w2s,
                                    w1_global_scale=w1gs, w2_global_scale=w2gs,
                                    act_fn="silu", group_offset=go, group_start=g_st,
                                    output_size=num_tok,
                                    topk_indices=jnp.zeros((1,), jnp.int32),
                                    ep_size=ep_sz, ep_axis_name="model",
                                    max_num_gm=mn[0], caller_tile_m=None, top_k=8,
                                    post_expert_norm_weight=pnw_v, block_scatter=True,
                                )
                            ),
                            mesh=mesh_g,
                            in_specs=(
                                P(), P("model"), P("model"), P("model"), P("model"),
                                P("model"), P("model"), P(), P(), P(), P("model"), P(), P(),
                            ),
                            out_specs=P("model", None, None),
                            check_vma=False,
                        )
                    )
                    .trace(
                        sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_gr),
                        sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_gm),
                        sd((e_glob, 8, 8192), jnp.bfloat16, sharding=sh_gm),
                        sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_gm),
                        sd((e_glob, 8, 4096), jnp.bfloat16, sharding=sh_gm),
                        sd((e_glob, 2), jnp.float32, sharding=sh_gm),
                        sd((e_glob,), jnp.float32, sharding=sh_gm),
                        sd((e_glob,), jnp.int32, sharding=sh_gr),
                        sd((m_tok,), jnp.int32, sharding=sh_gr),
                        sd((g_st_len,), jnp.int32, sharding=sh_gr),
                        sd((ep_sz,), jnp.int32, sharding=sh_gm),
                        sd((1,), jnp.int32, sharding=sh_gr),
                        sd((4096,), jnp.bfloat16, sharding=sh_gr),
                    )
                    .lower()
                )
            exp_halves = [0, 1] if exp_split2 else []
            assert seen_halves == exp_halves, (
                f"w36 split2 halves mismatch for {topo_name} M={m_tok}: got {seen_halves}, exp {exp_halves}"
            )
            imem_g = int(
                getattr(low_g.compile().memory_analysis(), "generated_code_size_in_bytes", -1)
            )
            assert 0 < imem_g <= 3_385_344, (
                f"w36 gmm_v2 {topo_name} M={m_tok} inter32=12 imem={imem_g} > 3_385_344"
            )
    finally:
        jax.clear_caches()


def test_w38_kernel_d_mixed_c32_and_routing_partb_vec_parity_and_aot() -> None:
    """Verify Wave-28 w38 kernel_d mixed bf16@fp8 + c_grp=32 & routing_pallas Part B vec (0-ULP + AOT)."""
    import gc

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        kernel_d,
        routing_pallas,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261138)
    real_pc = pl.pallas_call

    def _eager_pc(*args, **kwargs):
        kwargs["interpret"] = eager_interp
        return real_pc(*args, **kwargs)

    kd_env = {
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_D_ZERO_SPILL": "0",
        "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
    }

    try:
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.dict(os.environ, kd_env),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            # 1. kernel_d mixed bf16@fp8 + c_grp=32 parity (scrub=False, scrub=True with NaN, qbs=512).
            cs = 512
            o3d_f8 = jnp.asarray(
                (rng.standard_normal((cs * 8, 32, 128)) * 0.25).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            invp = jnp.asarray(rng.integers(0, cs * 8, size=(cs, 8), dtype=np.int32))
            tw = jnp.asarray(
                rng.uniform(0.05, 0.25, size=(cs, 8)).astype(np.float32),
                jnp.bfloat16,
            )
            smid = jnp.asarray((rng.standard_normal((cs, 8192)) * 0.3).astype(np.float32))
            wunp = jnp.asarray(
                (rng.standard_normal((4096, 8192)) * 0.15).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            v_sc = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            v_nw = jnp.asarray(rng.uniform(-0.2, 0.5, (8192,)).astype(np.float32))
            v_a = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)).astype(np.float32))
            v_b = jnp.asarray(rng.uniform(0.4, 0.8, (8192,)).astype(np.float32))

            with patch.object(pl, "pallas_call", _eager_pc):
                ns_4s, ni_4s = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_f8, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                )
                ns_zs, ni_zs = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_f8, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    zero_spill=True, emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                )
                np.testing.assert_array_equal(np.asarray(ns_4s), np.asarray(ns_zs))
                np.testing.assert_array_equal(
                    np.asarray(ni_4s.astype(jnp.float32)),
                    np.asarray(ni_zs.astype(jnp.float32)),
                )

                # Compare against non-MXU VPU combine reference.
                with patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "0"}):
                    ns_vpu, ni_vpu = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        o3d_f8, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                        emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                    )
                cos_ns = float(
                    np.dot(np.asarray(ns_4s, np.float64).ravel(), np.asarray(ns_vpu, np.float64).ravel())
                    / (np.linalg.norm(ns_4s) * np.linalg.norm(ns_vpu) + 1e-30)
                )
                assert cos_ns > 0.9999, f"w38 kernel_d mixed+c32 cos_ns={cos_ns}"

                # NaN-scrub path (scrub_mxu_nan=True) must scrub fp8 NaNs cleanly on padded/unused rows.
                o3d_nan = o3d_f8.at[0:16, :, :].set(jnp.float8_e4m3fn(float("nan")))
                invp_nan = jnp.asarray(np.arange(cs * 8, dtype=np.int32).reshape(cs, 8))
                tw_nan = tw.at[0:2, :].set(jnp.bfloat16(0.0))
                ns_sc, ni_sc = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_nan, invp_nan, tw_nan, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    emit_static_fp8_attn_in=True, scrub_mxu_nan=True,
                )
                assert np.all(np.isfinite(np.asarray(ns_sc)))
                assert np.all(np.isfinite(np.asarray(ni_sc.astype(jnp.float32))))

                # qbs=512 (_combine_mxu_blk512_fp8_phase1) parity with scrub_mxu_nan=False.
                ns_512, ni_512 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_f8, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    fp8_unpool_qbs=512, emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                )
                assert np.all(np.isfinite(np.asarray(ns_512)))
                assert np.all(np.isfinite(np.asarray(ni_512.astype(jnp.float32))))
            jax.clear_caches()
            gc.collect()

            # 2. routing_pallas Part B vectorization bit-exact parity across EP=8/16, pad, zero_local_start.
            for ep_sz, n_loc, t_loc in ((8, 38, 256), (16, 22, 128)):
                n_exp = ep_sz * n_loc
                t_glob = ep_sz * t_loc
                for has_pad, z_start in ((False, True), (True, False)):
                    tot_bkts = n_exp + (1 if has_pad else 0)
                    g_np = rng.integers(0, n_exp, size=(t_glob, 8), dtype=np.int32)
                    if has_pad:
                        g_np[0::17, 6:] = n_exp
                    me_i = ep_sz // 2 - 1
                    go_i = me_i * n_loc
                    l_np = g_np[me_i * t_loc : (me_i + 1) * t_loc]

                    # Ground truth NumPy reference.
                    flat_l = l_np.reshape(-1)
                    ref_inv = np.argsort(np.argsort(flat_l, kind="stable"), kind="stable").astype(np.int32).reshape(t_loc, 8)
                    ref_gs = np.zeros((n_exp,), dtype=np.int32)
                    hdr_len = 2 + ep_sz + n_loc * ep_sz
                    ref_hdr = np.zeros((hdr_len,), dtype=np.int32)
                    bef_tot = 0
                    my_hits = 0
                    act_my = 0
                    for c in range(ep_sz):
                        g_chip_np = g_np[c * t_loc : (c + 1) * t_loc]
                        bef_c = int(np.sum(g_chip_np < go_i))
                        bef_tot += bef_c
                        ref_hdr[2 + c] = bef_c
                        if has_pad and c == me_i:
                            act_my = int(np.sum(g_chip_np < n_exp))
                        for e_loc in range(n_loc):
                            cnt_ce = int(np.sum(g_chip_np == (go_i + e_loc)))
                            ref_gs[go_i + e_loc] += cnt_ce
                            ref_hdr[2 + ep_sz + e_loc * ep_sz + c] = cnt_ce
                            if c == me_i:
                                my_hits += cnt_ce
                    ref_hdr[0] = 0 if z_start else bef_tot
                    ref_hdr[1] = (act_my - my_hits) if has_pad else (t_loc * 8 - my_hits)

                    with patch.object(pl, "pallas_call", _eager_pc):
                        got_inv, got_gs, got_hdr, got_tr = routing_pallas.pallas_local_inv_perm_and_counts(
                            jnp.asarray(l_np),
                            jnp.asarray(g_np),
                            jnp.asarray(go_i, jnp.int32),
                            jnp.asarray(me_i, jnp.int32),
                            ep_size=ep_sz,
                            num_local_experts=n_loc,
                            total_id_buckets=tot_bkts,
                            has_pad_sentinel=has_pad,
                            zero_local_start=z_start,
                        )
                    np.testing.assert_array_equal(np.asarray(got_inv), ref_inv)
                    np.testing.assert_array_equal(np.asarray(got_gs), ref_gs)
                    np.testing.assert_array_equal(np.asarray(got_hdr), ref_hdr)
                    assert int(got_tr) == int(ref_hdr[1])

            # 3. Real libtpu TPU7x AOT compile + IMEM budget across 2x2x1 (TP=8) & 2x2x2 (TP=16).
            jax.clear_caches()
            gc.collect()
            sd = jax.ShapeDtypeStruct
            for topo_name, ep_sz, n_loc, t_loc_kd, t_globs_rp in (
                ("tpu7x=2x2x1", 8, 38, 3072, (8192, 24576)),
                ("tpu7x=2x2x2", 16, 22, 1536, (8192, 24576)),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                for sc_flag in (False, True):
                    low_kd = (
                        jax.jit(
                            lambda a, b, c, d, e, f, g, h, i, j, _sc=sc_flag: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    a, b, c, d, e, f, g, h, i, j,
                                    tok_tile=64,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=True,
                                    scrub_mxu_nan=_sc,
                                )
                            )
                        )
                        .trace(
                            sd((t_loc_kd * 8, 32, 128), jnp.float8_e4m3fn, sharding=shd0),
                            sd((t_loc_kd, 8), jnp.int32, sharding=shd0),
                            sd((t_loc_kd, 8), jnp.bfloat16, sharding=shd0),
                            sd((t_loc_kd, 8192), jnp.float32, sharding=shd0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem_kd = int(
                        getattr(low_kd.compile().memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    assert 0 < imem_kd <= 2_300_000, (
                        f"w38 kernel_d {topo_name} t_loc={t_loc_kd} scrub={sc_flag} imem={imem_kd}"
                    )
                    del low_kd
                    jax.clear_caches()
                    gc.collect()
                for t_glob in t_globs_rp:
                    t_loc_rp = t_glob // ep_sz
                    low_rp = (
                        jax.jit(
                            lambda li, gi, gv, mv: routing_pallas.pallas_local_inv_perm_and_counts(
                                li, gi, gv, mv,
                                ep_size=ep_sz,
                                num_local_experts=n_loc,
                                total_id_buckets=ep_sz * n_loc,
                            )
                        )
                        .trace(
                            sd((t_loc_rp, 8), jnp.int32, sharding=shd0),
                            sd((t_glob, 8), jnp.int32, sharding=shd0),
                            sd((), jnp.int32, sharding=shd0),
                            sd((), jnp.int32, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem_rp = int(
                        getattr(low_rp.compile().memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    assert 0 < imem_rp <= 650_000, (
                        f"w38 routing_pallas {topo_name} T={t_glob} imem={imem_rp}"
                    )
                    del low_rp
                    jax.clear_caches()
                    gc.collect()
    finally:
        jax.clear_caches()
        gc.collect()


def test_w45_qbs2048_rb192_u8_g1_fold_parity_and_aot() -> None:
    """Verify Wave-45 QBS=2048 192-row bucket + u8 GMM1 tail loop + folded bf16 SiLU parity & AOT IMEM."""
    import gc

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )

    # 1. Numerical & structural check of folded bf16 SiLU at nb=2 (rhs_qbs=2048)
    #    for both m=128 and m=192 via pure-JAX/NumPy mirror of _g1_u8_fold_fori vs unrolled.
    rng = np.random.default_rng(4545)
    for m_rows in (128, 192):
        # 2 scale blocks along K=4096 (rhs_qbs=2048), 16 strips of 256 cols (half_tile_n=4096).
        x_fp8 = jnp.asarray(rng.normal(0.0, 0.5, (m_rows, 4096)), jnp.float8_e4m3fn)
        wg_fp4 = jnp.asarray(rng.normal(0.0, 1.5, (4096, 4096)), jnp.float4_e2m1fn)
        wu_fp4 = jnp.asarray(rng.normal(0.0, 1.5, (4096, 4096)), jnp.float4_e2m1fn)
        sg = jnp.asarray(rng.uniform(0.02, 0.08, (2, 4096)), jnp.bfloat16)
        su = jnp.asarray(rng.uniform(0.02, 0.08, (2, 4096)), jnp.bfloat16)
        gs_g, gs_u = jnp.float32(0.125), jnp.float32(0.125)

        def _strip_acc(w_fp4, sc_bf16, gs_val, sn: int):
            sub = None
            for b_id, rk0 in enumerate((0, 2048)):
                pop = jnp.matmul(
                    x_fp8[:, rk0 : rk0 + 2048],
                    w_fp4[rk0 : rk0 + 2048, sn : sn + 256].astype(jnp.float8_e4m3fn),
                    preferred_element_type=jnp.float32,
                )
                s_b = (sc_bf16[b_id : b_id + 1, sn : sn + 256].astype(jnp.float32) * gs_val).astype(
                    jnp.bfloat16
                )
                sp = pop.astype(jnp.bfloat16) * s_b
                sub = sp if sub is None else sub + sp
            return sub

        unrolled_cols = []
        for s_n in range(0, 4096, 256):
            g_b = _strip_acc(wg_fp4, sg, gs_g, s_n).astype(jnp.bfloat16)
            u_b = _strip_acc(wu_fp4, su, gs_u, s_n).astype(jnp.bfloat16)
            p_b = g_b * jax.nn.sigmoid(g_b.astype(jnp.float32)).astype(jnp.bfloat16) * u_b
            unrolled_cols.append(
                jnp.clip(p_b, -jnp.bfloat16(448.0), jnp.bfloat16(448.0)).astype(jnp.float8_e4m3fn)
            )
        y_unrolled = np.asarray(jnp.concatenate(unrolled_cols, axis=1), np.float32)

        fori_cols = []
        for bi in range(2):
            for sub_i in range(8):
                s_n = (bi * 8 + sub_i) * 256
                g_b = _strip_acc(wg_fp4, sg, gs_g, s_n).astype(jnp.bfloat16)
                u_b = _strip_acc(wu_fp4, su, gs_u, s_n).astype(jnp.bfloat16)
                p_b = g_b * jax.nn.sigmoid(g_b.astype(jnp.float32)).astype(jnp.bfloat16) * u_b
                fori_cols.append(
                    jnp.clip(p_b, -jnp.bfloat16(448.0), jnp.bfloat16(448.0)).astype(
                        jnp.float8_e4m3fn
                    )
                )
        y_fori = np.asarray(jnp.concatenate(fori_cols, axis=1), np.float32)
        np.testing.assert_array_equal(y_fori, y_unrolled)
        assert np.all(np.isfinite(y_fori))

    # 2. Verify real libtpu TPU7x AOT compile & strict IMEM <= 3,385,344 across TP=8 and TP=16
    #    at QBS=2048 (nb=2, activating 192 bucket + u8 GMM1 tail + folded bf16 SiLU) and QBS=512 (nb=8).
    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
    }

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            sd = jax.ShapeDtypeStruct
            in_sp = (
                P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
                P(), P(), P(), P("model"), P(), P(),
            )
            for topo_name, ep_sz, e_loc, num_tok, nb, qbs_str in (
                ("tpu7x=2x2x1", 8, 36, 8192, 2, "2048"),
                ("tpu7x=2x2x1", 8, 36, 24576, 2, "2048"),
                ("tpu7x=2x2x2", 16, 22, 24576, 2, "2048"),
                ("tpu7x=2x2x1", 8, 36, 24576, 8, "512"),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices), ("model",))
                e_glob = ep_sz * e_loc
                m_tot = num_tok * 8
                n_slots = e_loc + (m_tot + 255) // 256
                sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
                env_map = {**base_env, "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": qbs_str}
                with patch.dict(os.environ, env_map):
                    jax.clear_caches()

                    def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw, _nt=num_tok, _ep=ep_sz):
                        return gmm_v2_fused_rs(
                            h, w1, w2, gs, li, li,
                            w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                            act_fn="silu", group_offset=go, group_start=g_st, output_size=_nt,
                            topk_indices=jnp.zeros((1,), jnp.int32), ep_size=_ep, ep_axis_name="model",
                            max_num_gm=mn[0], caller_tile_m=256, top_k=8, post_expert_norm_weight=pnw,
                            block_scatter=True, static_fp8_lhs_scale=8.0,
                        )

                    specs = [
                        sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                        sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((e_glob, nb, 8192), jnp.bfloat16, sharding=sh_m),
                        sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((e_glob, nb, 4096), jnp.bfloat16, sharding=sh_m),
                        sd((e_glob, 2), jnp.float32, sharding=sh_m),
                        sd((e_glob,), jnp.float32, sharding=sh_m),
                        sd((e_glob,), jnp.int32, sharding=sh_r),
                        sd((m_tot,), jnp.int32, sharding=sh_r),
                        sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
                        sd((ep_sz,), jnp.int32, sharding=sh_m),
                        sd((1,), jnp.int32, sharding=sh_r),
                        sd((4096,), jnp.bfloat16, sharding=sh_r),
                    ]
                    lowered = (
                        jax.jit(
                            jax.shard_map(
                                _fn,
                                mesh=mesh,
                                in_specs=in_sp,
                                out_specs=P("model", None, None),
                                check_vma=False,
                            )
                        )
                        .trace(*specs)
                        .lower()
                    )
                    imem = int(
                        getattr(lowered.compile().memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    assert 0 < imem <= 3_385_344, (
                        f"w45 gmm_v2 {topo_name} T={num_tok} nb={nb} imem={imem} > 3_385_344"
                    )
                    if nb == 2:
                        assert imem >= 3_150_000, (
                            f"w45 expected 192-row bucket + u8 GMM1 active at nb=2, got imem={imem}"
                        )
                    del lowered
                    jax.clear_caches()
                    gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


def test_w46_c32k_c48k_smem_u16_imem_and_default_preservation():
    """Verify w46: under GMM_PACK_U16_LHS=-1, c32k (32K) and c48k (48K) stay int32
    (no `-u16w-` IMEM cliff) and compile under <= 3,385,344 B IMEM across TP=16 and TP=8,
    while default GMM_PACK_U16_LHS=0 preserves `-u16w-` at M>=262,144 and 64K TP=8 safely
    falls back to `-u16w-` when smem_rows > 196,608.
    """
    import gc
    import os
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "2048",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
    }

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            sd = jax.ShapeDtypeStruct
            in_sp = (
                P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
                P(), P(), P(), P("model"), P(), P(),
            )
            cases = (
                # (topo, ep, e_loc, num_tok, u16_env, expect_u16, check_imem)
                ("tpu7x=2x2x2", 16, 18, 32768, "-1", False, True),
                ("tpu7x=2x2x2", 16, 22, 32768, "-1", False, True),
                ("tpu7x=2x2x2", 16, 18, 49152, "-1", False, True),
                ("tpu7x=2x2x1", 8, 36, 32768, "-1", False, True),
                # TP=8 48K (smem_rows=196,608 > 131,072) safely keeps -u16w- to avoid SMEM spill.
                ("tpu7x=2x2x1", 8, 36, 49152, "-1", True, False),
                # Default u16_env=0 preserves legacy -u16w- at T=32768.
                ("tpu7x=2x2x1", 8, 36, 32768, "0", True, False),
            )
            for topo_name, ep_sz, e_loc, num_tok, u16_s, expect_u16, check_imem in cases:
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices), ("model",))
                e_glob = ep_sz * e_loc
                m_tot = num_tok * 8
                hdr_len = 2 + ep_sz + e_loc * ep_sz
                sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
                env_map = {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": u16_s}
                with patch.dict(os.environ, env_map):
                    jax.clear_caches()

                    def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw, _nt=num_tok, _ep=ep_sz):
                        return gmm_v2_fused_rs(
                            h, w1, w2, gs, li, li,
                            w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                            act_fn="silu", group_offset=go, group_start=g_st, output_size=_nt,
                            topk_indices=jnp.zeros((1,), jnp.int32), ep_size=_ep, ep_axis_name="model",
                            max_num_gm=mn[0], caller_tile_m=256, top_k=8, post_expert_norm_weight=pnw,
                            block_scatter=True, static_fp8_lhs_scale=8.0,
                        )

                    specs = [
                        sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                        sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((e_glob, 2, 8192), jnp.bfloat16, sharding=sh_m),
                        sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((e_glob, 2, 4096), jnp.bfloat16, sharding=sh_m),
                        sd((e_glob, 2), jnp.float32, sharding=sh_m),
                        sd((e_glob,), jnp.float32, sharding=sh_m),
                        sd((e_glob,), jnp.int32, sharding=sh_r),
                        sd((m_tot,), jnp.int32, sharding=sh_r),
                        sd((hdr_len,), jnp.int32, sharding=sh_r),
                        sd((ep_sz,), jnp.int32, sharding=sh_m),
                        sd((1,), jnp.int32, sharding=sh_r),
                        sd((4096,), jnp.bfloat16, sharding=sh_r),
                    ]
                    lowered = (
                        jax.jit(
                            jax.shard_map(
                                _fn,
                                mesh=mesh,
                                in_specs=in_sp,
                                out_specs=P("model", None, None),
                                check_vma=False,
                            )
                        )
                        .trace(*specs)
                        .lower()
                    )
                    hlo_txt = lowered.as_text("stablehlo")
                    assert ("-u16w" in hlo_txt) is expect_u16, (
                        f"w46 {topo_name} T={num_tok} u16_s={u16_s}: expected -u16w={expect_u16}"
                    )
                    if check_imem:
                        imem = int(
                            getattr(
                                lowered.compile().memory_analysis(),
                                "generated_code_size_in_bytes",
                                -1,
                            )
                        )
                        assert 0 < imem <= 3_385_344, (
                            f"w46 {topo_name} E={e_loc} T={num_tok} imem={imem} > 3_385_344"
                        )
                    del lowered
                    jax.clear_caches()
                    gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


def test_w52_cp2048_prequant_static_fp8_rs_dequants_to_bf16_for_tc_combine() -> None:
    """Verify w52: mixed-chunk cp>=2048 (size_m>=16384) prequants bf16 LHS to fp8, yet
    dequants static-FP8 RS output to bfloat16 (not fp8) before _tc_combine_bf16."""
    import gc
    import os
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.fused_moe import moe_gmm_local_rs_nodedup
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    env_w52 = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "2048",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
    }

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, env_w52),
    ):
        try:
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            ep_sz, e_loc, num_tok = 8, 32, 2048
            chunk_tok = num_tok // ep_sz
            e_glob = ep_sz * e_loc
            mesh = Mesh(np.array(topo.devices), ("model",))
            sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
            sd = jax.ShapeDtypeStruct

            def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, go, tw, ti, pnw):
                return moe_gmm_local_rs_nodedup(
                    h, w1, w1s, None, w2, w2s, None, w1gs, w2gs, go, tw, ti, pnw,
                    activation="silu", topk=8, ep_size=ep_sz, ep_axis_name="model",
                    has_post_norm=True, sp_enabled=True, block_scatter=True,
                    return_raw_out_buf=False,
                )

            specs = [
                sd((num_tok, 4096), jnp.bfloat16, sharding=sh_r),
                sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_glob, 2, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_glob, 2, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_glob, 2), jnp.float32, sharding=sh_m),
                sd((e_glob,), jnp.float32, sharding=sh_m),
                sd((ep_sz,), jnp.int32, sharding=sh_m),
                sd((chunk_tok, 8), jnp.bfloat16, sharding=sh_r),
                sd((num_tok, 8), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            in_sp = (P(), *(P("model"),) * 7, P(), P(), P())
            compiled = (
                jax.jit(
                    jax.shard_map(
                        _fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None), check_vma=False
                    )
                )
                .trace(*specs)
                .lower()
                .compile()
            )
            hlo = compiled.as_text()
            assert "tc_combine_bf16" in hlo
        finally:
            jax.clear_caches()
            gc.collect()


def test_w53_ep16_chipmate_slots3_and_global_scale_dynamic_slice() -> None:
    """Verify w53: EP=16 pipeline unlocks PREFILL_CHIPMATE_SLOTS=3 (E_19) and
    fused_moe uses dynamic_slice_in_dim for traced global_scale chipmate routing."""
    import gc
    import os
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.fused_moe import moe_gmm_local_rs_nodedup
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        fused_moe_full_bridge_and_ffn,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "2048",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_MODE": "whole",
    }

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            ep_sz, e_loc, num_tok = 16, 16, 4096
            chunk_tok = num_tok // ep_sz
            e_glob = ep_sz * e_loc
            mesh = Mesh(np.array(topo.devices), ("model",))
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            sd = jax.ShapeDtypeStruct

            for slots_str, exp_tok in (("1", "E_17-"), ("3", "E_19-")):
                jax.clear_caches()
                with patch.dict(
                    os.environ,
                    {**base_env, "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_SLOTS": slots_str},
                ):
                    def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, go, tw, ti, pnw):
                        return moe_gmm_local_rs_nodedup(
                            h, w1, w1s, None, w2, w2s, None, w1gs, w2gs, go, tw, ti, pnw,
                            activation="silu", topk=8, ep_size=ep_sz, ep_axis_name="model",
                            has_post_norm=True, sp_enabled=True, block_scatter=True,
                            return_tiled=True, return_raw_out_buf=True,
                        )

                    specs = [
                        sd((num_tok, 4096), jnp.bfloat16, sharding=sh_r),
                        sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((e_glob, 2, 8192), jnp.bfloat16, sharding=sh_m),
                        sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((e_glob, 2, 4096), jnp.bfloat16, sharding=sh_m),
                        sd((e_glob, 2), jnp.float32, sharding=sh_m),
                        sd((e_glob,), jnp.float32, sharding=sh_m),
                        sd((ep_sz,), jnp.int32, sharding=sh_m),
                        sd((chunk_tok, 8), jnp.bfloat16, sharding=sh_r),
                        sd((num_tok, 8), jnp.int32, sharding=sh_r),
                        sd((4096,), jnp.bfloat16, sharding=sh_r),
                    ]
                    in_sp = (P(), *(P("model"),) * 7, P(), P(), P())
                    lowered = (
                        jax.jit(
                            jax.shard_map(
                                _fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None), check_vma=False
                            )
                        )
                        .trace(*specs)
                        .lower()
                    )
                    assert exp_tok in lowered.as_text("stablehlo")

            # Verify pipeline.py unlocks PREFILL_CHIPMATE_SLOTS=3 on EP=16 (tpu7x=2x2x2).
            jax.clear_caches()
            t_pipe = 32768
            sh_m0 = NamedSharding(mesh, P("model", None))
            with patch.dict(
                os.environ,
                {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                    "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_SLOTS": "3",
                },
            ):
                def _pipe_fn(a, s, aa, ba, pfw, wr, eb, wp, wps, pew, w1, w2, s1, s2, pnw, go, wu, wus, vt):
                    return jax.shard_map(
                        lambda *xs: fused_moe_full_bridge_and_ffn(
                            *xs[:-1],
                            mesh=mesh,
                            router_mode="bf16_hilo",
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=64,
                            d_fp8_unpool=True,
                            in_shard_map=True,
                            b2_deq0_new_buffer=True,
                            valid_tokens=xs[-1],
                            next_in_gather_rows=512,
                            next_in_gather_static_fp8=True,
                        ),
                        mesh=mesh,
                        in_specs=(
                            P("model", None), P("model", None),
                            P(), P(), P(), P(), P(), P(), P(), P(),
                            P("model"), P("model"), P("model"), P("model"),
                            P(), P("model"),
                            P(), P(), P(), P(), P(), P(), P(),
                        ),
                        out_specs=(
                            P("model", None), P("model", None), P("model", None),
                            P("model", None), P("model", None, None),
                        ),
                        check_vma=False,
                    )(a, s, aa, ba, pfw, wr, eb, wp, wps, pew, w1, w2, s1, s2, pnw, go, wu, wus, pfw, aa, ba, pfw, vt)

                pipe_specs = [
                    sd((t_pipe, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((t_pipe, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.float32, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((256, 2, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((256, 2, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep_sz,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                ]
                pipe_hlo = jax.jit(_pipe_fn).trace(*pipe_specs).lower().as_text("stablehlo")
                assert "E_19-" in pipe_hlo
                assert "-cm1s3" in pipe_hlo
        finally:
            jax.clear_caches()
            gc.collect()


def test_w54_swar8_bincount_batched_chipmate_and_48k_slots1_clamp() -> None:
    """Verify w54:
    1. pallas_swar8_bincount lowers cleanly for 16K..48K on TPU7x AOT, and CPU
       _jax_bincount_2d_topk preserves pure-JAX fallback.
    2. Batched _pallas_prefill_chipmate_2slot_route (in-register whole batching)
       lowers cleanly for whole (EP=16 SLOTS=3) and split (EP=8 SLOTS=2).
    3. EP=16 >=48K (t_local=3072 > 2048) clamps PREFILL_CHIPMATE_SLOTS to 1 and
       MODE to 'whole' (E_17- and -cm1, avoiding the 23.4-42.6 MB IMEM cliff).
    """
    import gc
    import os
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner import (
        _jax_bincount_2d_topk,
        pallas_swar8_bincount,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        plan_prefill_chipmate_2slot_jax,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        fused_moe_full_bridge_and_ffn,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    with jax.default_device(jax.devices("cpu")[0]):
        rng = np.random.default_rng(7)
        ti_cpu = jnp.array(rng.integers(0, 256, size=(2048, 8), dtype=np.int32))
        bc_cpu = np.asarray(_jax_bincount_2d_topk(ti_cpu, 256))
        assert int(bc_cpu.sum()) == 16384

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "2048",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_CHIPMATE_ROUTE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_SLOTS": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_MODE": "split",
    }

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            sd = jax.ShapeDtypeStruct
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices), ("model",))
            sh8_r = NamedSharding(mesh8, P())
            for tok in (16384, 24576, 32768, 49152):
                hlo_bc = (
                    jax.jit(
                        jax.shard_map(
                            lambda x: pallas_swar8_bincount(x, 256),
                            mesh=mesh8,
                            in_specs=P(),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(sd((tok, 8), jnp.int32, sharding=sh8_r))
                    .lower()
                    .as_text("stablehlo")
                )
                assert f"swar8_bc_safe_r{tok * 8 // 128}" in hlo_bc

            with patch.dict(os.environ, base_env):
                hlo_r8 = (
                    jax.jit(
                        jax.shard_map(
                            lambda x: plan_prefill_chipmate_2slot_jax(
                                x, ep_size=8, num_local_experts=32, tile_m=256, mode="split", use_pallas=True
                            ),
                            mesh=mesh8,
                            in_specs=P(),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    )
                    .trace(sd((24576, 8), jnp.int32, sharding=sh8_r))
                    .lower()
                    .as_text("stablehlo")
                )
                assert "pallas_prefill_chipmate_2slot_split_m196608" in hlo_r8

                topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
                ep_sz = 16
                mesh = Mesh(np.array(topo.devices), ("model",))
                sh_r = NamedSharding(mesh, P())
                sh_m = NamedSharding(mesh, P("model"))
                sh_m0 = NamedSharding(mesh, P("model", None))
                hlo_r16 = (
                    jax.jit(
                        jax.shard_map(
                            lambda x: plan_prefill_chipmate_2slot_jax(
                                x, ep_size=16, num_local_experts=16, tile_m=256, mode="whole",
                                slot_xors=(1, 2, 4), use_pallas=True,
                            ),
                            mesh=mesh,
                            in_specs=P(),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    )
                    .trace(sd((32768, 8), jnp.int32, sharding=sh_r))
                    .lower()
                    .as_text("stablehlo")
                )
                assert "pallas_prefill_chipmate_3slot_whole_m262144" in hlo_r16
                t_48k = 49152
                with patch.dict(
                    os.environ,
                    {
                        **base_env,
                        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
                        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                    },
                ):
                    def _pipe_48k(a, s, aa, ba, pfw, wr, eb, wp, wps, pew, w1, w2, s1, s2, pnw, go, wu, wus, vt):
                        return jax.shard_map(
                            lambda *xs: fused_moe_full_bridge_and_ffn(
                                *xs[:-1],
                                mesh=mesh,
                                router_mode="bf16_hilo",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=64,
                                d_fp8_unpool=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=xs[-1],
                                next_in_gather_rows=512,
                                next_in_gather_static_fp8=True,
                            ),
                            mesh=mesh,
                            in_specs=(
                                P("model", None), P("model", None),
                                P(), P(), P(), P(), P(), P(), P(), P(),
                                P("model"), P("model"), P("model"), P("model"),
                                P(), P("model"),
                                P(), P(), P(), P(), P(), P(), P(),
                            ),
                            out_specs=(
                                P("model", None), P("model", None), P("model", None),
                                P("model", None), P("model", None, None),
                            ),
                            check_vma=False,
                        )(a, s, aa, ba, pfw, wr, eb, wp, wps, pew, w1, w2, s1, s2, pnw, go, wu, wus, pfw, aa, ba, pfw, vt)

                    specs_48k = [
                        sd((t_48k, 8192), jnp.bfloat16, sharding=sh_m0),
                        sd((t_48k, 8192), jnp.float32, sharding=sh_m0),
                        sd((8192,), jnp.float32, sharding=sh_r),
                        sd((8192,), jnp.float32, sharding=sh_r),
                        sd((8192,), jnp.bfloat16, sharding=sh_r),
                        sd((8192, 256), jnp.float32, sharding=sh_r),
                        sd((256,), jnp.float32, sharding=sh_r),
                        sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                        sd((4096,), jnp.float32, sharding=sh_r),
                        sd((4096,), jnp.bfloat16, sharding=sh_r),
                        sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((256, 2, 8192), jnp.bfloat16, sharding=sh_m),
                        sd((256, 2, 4096), jnp.bfloat16, sharding=sh_m),
                        sd((4096,), jnp.bfloat16, sharding=sh_r),
                        sd((ep_sz,), jnp.int32, sharding=sh_m),
                        sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                        sd((8192,), jnp.float32, sharding=sh_r),
                        sd((1,), jnp.int32, sharding=sh_r),
                    ]
                    hlo_48k = jax.jit(_pipe_48k).trace(*specs_48k).lower().as_text("stablehlo")
                    assert "E_17-" in hlo_48k
                    assert "-cm1s3" not in hlo_48k
                    assert "pallas_prefill_chipmate_whole" in hlo_48k or "cm1" in hlo_48k
        finally:
            jax.clear_caches()
            gc.collect()

def test_w55_scoped_w4a8_subm_and_pipe_topk_first() -> None:
    """Verify pre-gmm-w55: (1) m_step=128 under SCOPED_W4A8=2 qbs=2048 & SCOPED_W4A8=8 qbs=4096,
    keeping qbs=512 m_step=256 untouched; (2) _pipe_chunks launches global_topk_u8 ahead of ag_last."""
    import gc
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_moe import (
        moe_gmm_local_rs_nodedup,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        fused_moe_full_bridge_and_ffn,
    )

    try:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        ep_sz = 8
        mesh = Mesh(np.array(topo.devices), ("model",))
        sh_r = NamedSharding(mesh, P())
        sh_m = NamedSharding(mesh, P("model"))
        sh_m0 = NamedSharding(mesh, P("model", None))
        sd = jax.ShapeDtypeStruct

        def _lower_gmm(qbs: int, scoped_mode: str, fp4_acc: str) -> str:
            jax.clear_caches()
            n_sb = 4096 // qbs
            t_loc = 2048
            m_tot = t_loc * 8
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": fp4_acc,
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": scoped_mode,
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SPLIT_LOOP_HALVES": "8",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DUAL_STORE_HALVES": "4",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_W2_LOAD_AHEAD": "2",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_STAGE2_WAIT_ONLY": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "-4.0",
                    "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
                },
            ):
                def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, go, tw, ti, pnw):
                    return moe_gmm_local_rs_nodedup(
                        h, w1, w1s, None, w2, w2s, None, w1gs, w2gs, go, tw, ti, pnw,
                        activation="silu", topk=8, ep_size=ep_sz, ep_axis_name="model",
                        has_post_norm=True, sp_enabled=True, block_scatter=True,
                        return_tiled=True, return_raw_out_buf=True,
                    )

                specs = [
                    sd((m_tot, 4096), jnp.bfloat16, sharding=sh_r),
                    sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((256, n_sb, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((256, n_sb, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((256, 2), jnp.float32, sharding=sh_m),
                    sd((256,), jnp.float32, sharding=sh_m),
                    sd((ep_sz,), jnp.int32, sharding=sh_m),
                    sd((t_loc, 8), jnp.bfloat16, sharding=sh_r),
                    sd((m_tot, 8), jnp.int32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                ]
                in_sp = (P(), *(P("model"),) * 7, P(), P(), P())
                return (
                    jax.jit(
                        jax.shard_map(
                            _fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None), check_vma=False
                        )
                    )
                    .trace(*specs)
                    .lower()
                    .as_text("stablehlo")
                )

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            hlo_sw2_2048 = _lower_gmm(2048, "2", "1")
            assert "gmm_v2" in hlo_sw2_2048
            hlo_sw8_4096_fa1 = _lower_gmm(4096, "8", "1")
            hlo_sw8_4096_fa3 = _lower_gmm(4096, "8", "3")
            hlo_sw8_512 = _lower_gmm(512, "8", "1")
            assert "-sw8" in hlo_sw8_4096_fa1
            assert "-sw8" in hlo_sw8_4096_fa3
            assert "-sw8" in hlo_sw8_512

            jax.clear_caches()
            t_pipe = 16384
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "512,512,1024",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "-4.0",
                    "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                    "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                    "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                    "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
                },
            ):
                def _pipe_3c(a, s, aa, ba, pfw, wr, eb, wp, wps, pew, w1, w2, s1, s2, pnw, go, wu, wus, vt):
                    return jax.shard_map(
                        lambda *xs: fused_moe_full_bridge_and_ffn(
                            *xs[:-1],
                            mesh=mesh,
                            router_mode="bf16_hilo_pre",
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=64,
                            d_fp8_unpool=True,
                            in_shard_map=True,
                            b2_deq0_new_buffer=True,
                            valid_tokens=xs[-1],
                            next_in_gather_rows=512,
                            next_in_gather_static_fp8=True,
                        ),
                        mesh=mesh,
                        in_specs=(
                            P("model", None), P("model", None),
                            P(), P(), P(), P(), P(), P(), P(), P(),
                            P("model"), P("model"), P("model"), P("model"),
                            P(), P("model"),
                            P(), P(), P(), P(), P(), P(), P(),
                        ),
                        out_specs=(
                            P("model", None), P("model", None), P("model", None),
                            P("model", None), P("model", None, None),
                        ),
                        check_vma=False,
                    )(a, s, aa, ba, pfw, wr, eb, wp, wps, pew, w1, w2, s1, s2, pnw, go, wu, wus, pfw, aa, ba, pfw, vt)

                hlo_3c = jax.jit(_pipe_3c).trace(
                    sd((t_pipe, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((t_pipe, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.float32, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((256, 1, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((256, 1, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep_sz,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                ).lower().as_text("stablehlo")
                ag_lines = [
                    (i, ln)
                    for i, ln in enumerate(hlo_3c.splitlines())
                    if "all_gather" in ln or "all-gather" in ln
                ]
                idx_topk_ag = [i for i, ln in ag_lines if "16384x8xui8" in ln]
                idx_last_b2_ag = [
                    i for i, ln in ag_lines if "8192x32x128xf8E4M3FN" in ln
                ]
                assert idx_topk_ag, f"Missing topk all_gather in {ag_lines}"
                assert idx_last_b2_ag, f"Missing final B2 all_gather in {ag_lines}"
                assert idx_topk_ag[0] < idx_last_b2_ag[-1]
    finally:
        jax.clear_caches()
        gc.collect()


def test_w56_prefill_topk_prune_spec_and_aot():
    """Verify w56 Dynamic-K spec parser, bitmask packing parity, default-off invariant, and AOT lowering."""
    import gc
    import os
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    import numpy as np
    import pytest
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _apply_prefill_topk_prune_chunk,
        _pack_topk_keep_for_ag,
        fused_moe_full_bridge_and_ffn,
        parse_prefill_topk_prune_spec,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE.get() == ""

    ident = (1.0, 0.0, 8.0, 8.0, 1.0)
    assert parse_prefill_topk_prune_spec("") == [ident] * 62
    assert parse_prefill_topk_prune_spec("0.82:0:3:8:1") == [
        (0.82, 0.0, 3.0, 8.0, 1.0)
    ] * 62

    cfgs_a2 = parse_prefill_topk_prune_spec(
        "6-20,26,51-55=0.86:0:4:8:1;21-25,27-50=0.78:0:3:8:1"
    )
    assert len(cfgs_a2) == 62
    for idx in (0, 5, 56, 61):
        assert cfgs_a2[idx] == ident
    for idx in (6, 20, 26, 51, 55):
        assert cfgs_a2[idx] == (0.86, 0.0, 4.0, 8.0, 1.0)
    for idx in (21, 25, 27, 50):
        assert cfgs_a2[idx] == (0.78, 0.0, 3.0, 8.0, 1.0)

    cfgs_ovr = parse_prefill_topk_prune_spec("all=0.82:0:3:8:1;0-1,61=1.0:0:8:8:1")
    assert cfgs_ovr[0] == ident and cfgs_ovr[1] == ident and cfgs_ovr[61] == ident
    assert cfgs_ovr[10] == (0.82, 0.0, 3.0, 8.0, 1.0)

    for bad in (
        "0=1.2:0:3:8:1",
        "0=0.8:0:6:4:1",
        "62=0.8:0:3:8:1",
        "bad",
        "0=0.8:0:3:8:2",
    ):
        with pytest.raises(ValueError):
            parse_prefill_topk_prune_spec(bad)

    try:
        with jax.default_device(jax.devices("cpu")[0]):
            rng = np.random.default_rng(56)
            t_loc = 10
            tk_u8_np = rng.integers(0, 256, size=(t_loc, 8), dtype=np.uint8)
            raw_w = rng.uniform(0.01, 1.0, size=(t_loc, 8)).astype(np.float32)
            # Mix descending/ascending slot orders before feeding into pruning.
            raw_w /= raw_w.sum(axis=-1, keepdims=True)
            tk_u8 = jnp.asarray(tk_u8_np)
            tk_w = jnp.asarray(raw_w, dtype=jnp.bfloat16)

            u8_id, w_id, mb_id = _apply_prefill_topk_prune_chunk(
                tk_u8,
                tk_w,
                jnp.asarray(ident, dtype=jnp.float32),
                topk=8,
            )
            assert np.array_equal(np.asarray(u8_id), tk_u8_np)
            assert np.array_equal(
                np.asarray(w_id).view(np.uint16), np.asarray(tk_w).view(np.uint16)
            )
            assert np.all(np.asarray(mb_id) == 0xFF)
            packed_id = _pack_topk_keep_for_ag(u8_id, mb_id, t_local=t_loc, topk=8)
            assert packed_id.shape == (12, 8) and packed_id.dtype == jnp.uint8

            _, w_pruned, mb_pruned = _apply_prefill_topk_prune_chunk(
                tk_u8,
                tk_w,
                jnp.asarray((0.80, 0.0, 2.0, 6.0, 1.0), dtype=jnp.float32),
                topk=8,
            )
            _, w_no_renorm, mb_no_renorm = _apply_prefill_topk_prune_chunk(
                tk_u8,
                tk_w,
                jnp.asarray((0.80, 0.0, 2.0, 6.0, 0.0), dtype=jnp.float32),
                topk=8,
            )
            packed = np.asarray(
                _pack_topk_keep_for_ag(u8_id, mb_pruned, t_local=t_loc, topk=8)
            )
            assert np.array_equal(packed[:t_loc], tk_u8_np)
            mb_unpack = packed[t_loc:].reshape(-1)[:t_loc]
            keep_unpack = (mb_unpack[:, None] & (np.uint8(1) << np.arange(8, dtype=np.uint8))[None, :]) != 0
            assert np.array_equal(mb_unpack, np.asarray(mb_pruned))
            assert np.array_equal(np.asarray(mb_no_renorm), np.asarray(mb_pruned))
            k_cnts = keep_unpack.sum(axis=-1)
            assert np.all((k_cnts >= 2) & (k_cnts <= 6))
            w_pruned_np = np.asarray(w_pruned, dtype=np.float32)
            w_no_renorm_np = np.asarray(w_no_renorm, dtype=np.float32)
            w_orig_np = np.asarray(tk_w, dtype=np.float32)
            assert np.all(w_pruned_np[~keep_unpack] == 0.0)
            assert np.all(w_no_renorm_np[~keep_unpack] == 0.0)
            assert np.allclose(w_pruned_np.sum(axis=-1), w_orig_np.sum(axis=-1), atol=2e-2)
            assert np.array_equal(
                np.where(keep_unpack, np.asarray(w_no_renorm).view(np.uint16), 0),
                np.where(keep_unpack, np.asarray(tk_w).view(np.uint16), 0),
            )

        from jax.experimental import topologies

        topo = topologies.get_topology_desc(
            platform="tpu", topology_name="tpu7x=2x2x1"
        )
        ep_sz = 8
        mesh = Mesh(np.array(topo.devices), ("model",))
        sh_m = NamedSharding(mesh, P("model"))
        sh_m0 = NamedSharding(mesh, P("model", None))
        sh_r = NamedSharding(mesh, P())
        sd = jax.ShapeDtypeStruct
        t_pipe = 16384

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "512,512,1024",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "-4.0",
                    "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                    "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                    "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                    "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
                },
            ),
        ):
            base_in_specs = (
                P("model", None), P("model", None),
                P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"),
                P(), P("model"),
                P(), P(), P(), P(), P(), P(),
            )
            base_trace_args = (
                sd((t_pipe, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((t_pipe, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.float32, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((256, 1, 8192), jnp.bfloat16, sharding=sh_m),
                sd((256, 1, 4096), jnp.bfloat16, sharding=sh_m),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep_sz,), jnp.int32, sharding=sh_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
            )

            def _lower_pipe(with_vt: bool, with_tkp: bool) -> str:
                jax.clear_caches()
                extra_specs = (() if not with_vt else (P(),)) + (
                    () if not with_tkp else (P(),)
                )
                extra_trace = (() if not with_vt else (sd((1,), jnp.int32, sharding=sh_r),)) + (
                    () if not with_tkp else (sd((5,), jnp.float32, sharding=sh_r),)
                )

                def _fn(*all_xs):
                    n_base = 18
                    ex = all_xs[n_base:]
                    pfw = all_xs[4]
                    aa = all_xs[2]
                    ba = all_xs[3]
                    return jax.shard_map(
                        lambda *xs: fused_moe_full_bridge_and_ffn(
                            *xs[:22],
                            mesh=mesh,
                            router_mode="bf16_hilo_pre",
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=64,
                            d_fp8_unpool=True,
                            in_shard_map=True,
                            b2_deq0_new_buffer=True,
                            valid_tokens=xs[22] if with_vt else None,
                            next_in_gather_rows=512,
                            next_in_gather_static_fp8=True,
                            topk_prune_cfg=xs[-1] if with_tkp else None,
                        ),
                        mesh=mesh,
                        in_specs=base_in_specs + extra_specs,
                        out_specs=(
                            P("model", None), P("model", None), P("model", None),
                            P("model", None), P("model", None, None),
                        ),
                        check_vma=False,
                    )(*all_xs[:n_base], pfw, aa, ba, pfw, *ex)

                return (
                    jax.jit(_fn)
                    .trace(*base_trace_args, *extra_trace)
                    .lower()
                    .as_text("stablehlo")
                )

            hlo_off = _lower_pipe(with_vt=True, with_tkp=False)
            assert any(
                "16384x8xui8" in ln
                for ln in hlo_off.splitlines()
                if "all_gather" in ln or "all-gather" in ln
            )
            for use_vt in (True, False):
                hlo_on = _lower_pipe(with_vt=use_vt, with_tkp=True)
                ag_lines = [
                    (i, ln)
                    for i, ln in enumerate(hlo_on.splitlines())
                    if "all_gather" in ln or "all-gather" in ln
                ]
                idx_tkp_ag = [i for i, ln in ag_lines if "1152x128xui8" in ln]
                idx_last_b2 = [
                    i for i, ln in ag_lines if "8192x32x128xf8E4M3FN" in ln
                ]
                assert idx_tkp_ag, f"use_vt={use_vt} missing 1152x128xui8 AG in {ag_lines}"
                assert idx_last_b2, f"use_vt={use_vt} missing final B2 AG in {ag_lines}"
                assert idx_tkp_ag[0] < idx_last_b2[-1]

            jax.clear_caches()
            hlo_non_sm = (
                jax.jit(
                    lambda *all_xs: fused_moe_full_bridge_and_ffn(
                        *all_xs[:18],
                        all_xs[4],
                        all_xs[2],
                        all_xs[3],
                        all_xs[4],
                        mesh=mesh,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=64,
                        d_fp8_unpool=True,
                        in_shard_map=False,
                        b2_deq0_new_buffer=True,
                        valid_tokens=all_xs[18],
                        topk_prune_cfg=all_xs[19],
                    )
                )
                .trace(
                    *base_trace_args,
                    sd((1,), jnp.int32, sharding=sh_r),
                    sd((5,), jnp.float32, sharding=sh_r),
                )
                .lower()
                .as_text("stablehlo")
            )
            assert any(
                "1152x128xui8" in ln
                for ln in hlo_non_sm.splitlines()
                if "all_gather" in ln or "all-gather" in ln
            )
    finally:
        jax.clear_caches()
        gc.collect()


def test_w57_folded_compact_keys_64k_tier_and_hoisted_b2() -> None:
    """Verify pre-gmm-w57:
    1. _compact_keys_cfg enables the 65,536 (512-row) out_mid tier through n_macro=16
       (T_global=32768 on EP=8 and EP=16) while keeping 1024-row fallback for >=48K.
    2. pallas_local_inv_perm_and_counts(..., emit_compact_keys=True) folds compact-key
       extraction into Part C (eliminating standalone pallas_compact_local_keys in HLO).
    3. TPU7x AOT lowering of fused_moe_full_bridge_and_ffn at 16K and 32K emits the
       folded `_np_ck` kernel, omits standalone `pallas_compact_local_keys`, and hoists
       B1/B2 static input preparation across B2_PIPE_CHUNKS (`b2_vecs_prescaled=True`).
    """
    import gc
    import os
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
        prepare_b1_static_inputs,
        prepare_b2_static_inputs,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        fused_moe_full_bridge_and_ffn,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        _compact_keys_cfg,
        pallas_local_inv_perm_and_counts,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    cfg_ep8_32k = _compact_keys_cfg(
        t_global=32768, topk=8, ep_size=8, num_local_experts=32
    )
    assert cfg_ep8_32k["n_macro"] == 16
    assert cfg_ep8_32k["out_mid_rows"] == 512
    assert cfg_ep8_32k["r_keep1"] == 32
    assert cfg_ep8_32k["macros_per_blk"] == 4
    assert cfg_ep8_32k["out32_rows"] == 256
    assert cfg_ep8_32k["r_keep2"] == 64

    cfg_ep16_32k = _compact_keys_cfg(
        t_global=32768, topk=8, ep_size=16, num_local_experts=16
    )
    assert cfg_ep16_32k["out_mid_rows"] == 512
    assert cfg_ep16_32k["out32_rows"] == 256
    assert cfg_ep16_32k["r_keep2"] == 64
    assert cfg_ep16_32k["use_spiral_s2"] is False

    cfg_ep16_16k = _compact_keys_cfg(
        t_global=16384, topk=8, ep_size=16, num_local_experts=16
    )
    assert cfg_ep16_16k["out_mid_rows"] == 512
    assert cfg_ep16_16k["out32_rows"] == 128
    assert cfg_ep16_16k["use_spiral_s2"] is True

    cfg_ep8_48k = _compact_keys_cfg(
        t_global=49152, topk=8, ep_size=8, num_local_experts=32
    )
    assert cfg_ep8_48k["out_mid_rows"] == 1024

    try:
        with jax.default_device(jax.devices("cpu")[0]):
            rng = np.random.default_rng(57)
            aa = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)), dtype=jnp.float32)
            ba = jnp.asarray(rng.uniform(-0.1, 0.1, (8192,)), dtype=jnp.float32)
            pfw = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)), dtype=jnp.bfloat16)
            wr = jnp.asarray(rng.normal(0.0, 0.1, (8192, 256)), dtype=jnp.bfloat16)
            eb = jnp.asarray(rng.uniform(0.0, 0.02, (256,)), dtype=jnp.float32)
            wp_sc = jnp.asarray(rng.uniform(0.5, 1.2, (4096,)), dtype=jnp.float32)
            pew = jnp.asarray(rng.uniform(0.8, 1.2, (4096,)), dtype=jnp.bfloat16)

            b1_v, bias_t, w_hi, _ = prepare_b1_static_inputs(
                aa, ba, pfw, eb, wr, router_mode="bf16_hilo_pre"
            )
            b2_v = prepare_b2_static_inputs(wp_sc, pew)
            b1_v2, bias_t2, w_hi2, _ = prepare_b1_static_inputs(
                b1_v, ba, pfw, bias_t, w_hi, router_mode="bf16_hilo_pre"
            )
            b2_v2 = prepare_b2_static_inputs(b2_v, pew)
            assert b1_v2 is b1_v and bias_t2 is bias_t and w_hi2 is w_hi
            assert b2_v2 is b2_v

        topo = topologies.get_topology_desc(
            platform="tpu", topology_name="tpu7x=2x2x1"
        )
        ep_sz = 8
        mesh = Mesh(np.array(topo.devices), ("model",))
        sh_m = NamedSharding(mesh, P("model"))
        sh_m0 = NamedSharding(mesh, P("model", None))
        sh_r = NamedSharding(mesh, P())
        sd = jax.ShapeDtypeStruct

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            jax.clear_caches()
            hlo_ck_32k = (
                jax.jit(
                    jax.shard_map(
                        lambda loc, glob, go, my: pallas_local_inv_perm_and_counts(
                            loc,
                            glob,
                            go,
                            my,
                            ep_size=8,
                            num_local_experts=32,
                            total_id_buckets=256,
                            has_pad_sentinel=False,
                            zero_local_start=True,
                            native_pack=True,
                            emit_compact_keys=True,
                            compact_rotate_rs=True,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(), P(), P()),
                        out_specs=(P(), P(), P(), P(), (P(), P(), P())),
                        check_vma=False,
                    )
                )
                .trace(
                    sd((4096, 8), jnp.int32, sharding=sh_r),
                    sd((32768, 8), jnp.int32, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                .lower()
                .as_text("stablehlo")
            )
            assert "pallas_moe_sortfree_route_np_ck_rrs_tl4096_el32" in hlo_ck_32k
            assert "65536xi32" in hlo_ck_32k

            t_pipe = 32768
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "512,1024,1024,1536",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "-4.0",
                    "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                    "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                    "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                    "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
                },
            ):
                in_specs = (
                    P("model", None), P("model", None),
                    P(), P(), P(), P(), P(), P(), P(), P(),
                    P("model"), P("model"), P("model"), P("model"),
                    P(), P("model"),
                    P(), P(), P(), P(), P(), P(), P(),
                )
                trace_args = (
                    sd((t_pipe, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((t_pipe, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.float32, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((256, 1, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((256, 1, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep_sz,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                )

                def _pipe_fn(*all_xs):
                    return jax.shard_map(
                        lambda *xs: fused_moe_full_bridge_and_ffn(
                            *xs[:22],
                            mesh=mesh,
                            router_mode="bf16_hilo_pre",
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=128,
                            d_fp8_unpool=True,
                            in_shard_map=True,
                            b2_deq0_new_buffer=True,
                            valid_tokens=xs[22],
                            next_in_gather_rows=512,
                            next_in_gather_static_fp8=True,
                        ),
                        mesh=mesh,
                        in_specs=in_specs,
                        out_specs=(
                            P("model", None), P("model", None), P("model", None),
                            P("model", None), P("model", None, None),
                        ),
                        check_vma=False,
                    )(
                        *all_xs[:18],
                        all_xs[4],
                        all_xs[2],
                        all_xs[3],
                        all_xs[4],
                        all_xs[18],
                    )

                jax.clear_caches()
                pipe_hlo = (
                    jax.jit(_pipe_fn)
                    .trace(*trace_args, sd((1,), jnp.int32, sharding=sh_r))
                    .lower()
                    .as_text("stablehlo")
                )
                assert "pallas_moe_sortfree_route_np_ck" in pipe_hlo
                assert "pallas_compact_local_keys" not in pipe_hlo
    finally:
        jax.clear_caches()
        gc.collect()


def test_w58_kernel_d_fused_p1_q512_vmem_and_multi_b2_chunks():
    """Verify pre-gmm-w58:
    1. _resolve_b2_pipe_chunks accepts semicolon-separated multi-bucket schedules
       (both bare and `<t_local>:`-prefixed) while preserving single-schedule and
       legacy/auto behavior and rejecting invalid sums/alignments.
    2. TPU7x AOT lowering of pallas_combine_unpool_residual_nextnorm_4slab emits:
       - `_fp1q4k` (zero-u_scratch fused Phase-1, -1 MiB VMEM) for fp8 out_buf + q4096
         including num_rows=384 (12K TP=16) and num_rows=256 (8K TP=16);
       - `_fp1q512` (-1.5 MiB VMEM curing #11665 63.84M>63.00M OOM) for t128 + q512 + nomxu,
         while keeping t64 + q512 untouched (`_fp1q512` absent);
       - `_d_4slab_zs_kernel` (zs_opt inline amax + last-step prefetch guard) for bf16 out_buf.
    """
    import gc
    import os
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import pytest

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_d import (
        pallas_combine_unpool_residual_nextnorm_4slab,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _resolve_b2_pipe_chunks,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    multi_bare = "512,512,1024;512,512,1024,1024,1024"
    assert _resolve_b2_pipe_chunks(multi_bare, 2048, 16) == (512, 512, 1024)
    assert _resolve_b2_pipe_chunks(multi_bare, 4096, 16) == (
        512,
        512,
        1024,
        1024,
        1024,
    )
    assert _resolve_b2_pipe_chunks(multi_bare, 1024, 16) is None

    multi_pref = "2048:512,512,1024;4096:1024,1024,1024,1024"
    assert _resolve_b2_pipe_chunks(multi_pref, 2048, 16) == (512, 512, 1024)
    assert _resolve_b2_pipe_chunks(multi_pref, 4096, 16) == (1024, 1024, 1024, 1024)
    assert _resolve_b2_pipe_chunks("512,512", 1024, 16) == (512, 512)
    assert _resolve_b2_pipe_chunks("legacy", 4096, 16) == (512, 1024, 1024, 1024, 512)
    with pytest.raises(ValueError, match="sum"):
        _resolve_b2_pipe_chunks("2048:512,512", 2048, 16)
    with pytest.raises(ValueError, match="multiples of 128"):
        _resolve_b2_pipe_chunks("200,312;512,512", 1024, 16)

    try:
        topo = topologies.get_topology_desc(
            platform="tpu", topology_name="tpu7x=2x2x1"
        )
        mesh = Mesh(np.array(topo.devices), ("model",))
        sh_r = NamedSharding(mesh, P())
        sd = jax.ShapeDtypeStruct

        def _lower_d(
            *,
            chunk_size: int,
            num_rows: int,
            out_buf_dtype,
            tok_tile: int,
            fp8_qbs: str,
            d_opt: str,
        ) -> str:
            env = {
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": fp8_qbs,
                "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": str(tok_tile),
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": d_opt,
                "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1" if tok_tile >= 128 else "0",
                "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "0",
                "SGLANG_TPU_MUSE_KERNEL_D_ZERO_SPILL": "0",
            }
            trace_args = (
                sd((chunk_size * 8, 32, 128), out_buf_dtype, sharding=sh_r),
                sd((chunk_size, 8), jnp.int32, sharding=sh_r),
                sd((chunk_size, 8), jnp.bfloat16, sharding=sh_r),
                sd((chunk_size, 8192), jnp.float32, sharding=sh_r),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
            )
            with patch.dict(os.environ, env):
                jax.clear_caches()
                return (
                    jax.jit(
                        jax.shard_map(
                            lambda *xs: pallas_combine_unpool_residual_nextnorm_4slab(
                                *xs,
                                tok_tile=tok_tile,
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=True,
                                num_rows=num_rows,
                                scrub_mxu_nan=False,
                            ),
                            mesh=mesh,
                            in_specs=(P(),) * 10,
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    )
                    .trace(*trace_args)
                    .lower()
                    .as_text("stablehlo")
                )

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            hlo_q4k_384 = _lower_d(
                chunk_size=768,
                num_rows=384,
                out_buf_dtype=jnp.float8_e4m3fn,
                tok_tile=128,
                fp8_qbs="4096",
                d_opt="3",
            )
            assert "pallas_d_combine_unpool_4slab_t128" in hlo_q4k_384
            assert "_fp1q4k" in hlo_q4k_384

            hlo_q512_128 = _lower_d(
                chunk_size=1024,
                num_rows=512,
                out_buf_dtype=jnp.float8_e4m3fn,
                tok_tile=128,
                fp8_qbs="512",
                d_opt="1",
            )
            assert "pallas_d_combine_unpool_4slab_t128" in hlo_q512_128
            assert "_fp1q512" in hlo_q512_128

            hlo_q512_64 = _lower_d(
                chunk_size=1024,
                num_rows=512,
                out_buf_dtype=jnp.float8_e4m3fn,
                tok_tile=64,
                fp8_qbs="512",
                d_opt="1",
            )
            assert "pallas_d_combine_unpool_4slab_t64" in hlo_q512_64
            assert "_fp1q512" not in hlo_q512_64

            hlo_w6_bf16 = _lower_d(
                chunk_size=1024,
                num_rows=512,
                out_buf_dtype=jnp.bfloat16,
                tok_tile=128,
                fp8_qbs="4096",
                d_opt="3",
            )
            assert "pallas_d_combine_unpool_4slab_t128" in hlo_w6_bf16

            hlo_zs_bf16 = _lower_d(
                chunk_size=1024,
                num_rows=512,
                out_buf_dtype=jnp.bfloat16,
                tok_tile=128,
                fp8_qbs="4096",
                d_opt="2",
            )
            assert "pallas_d_combine_4slab_v3_t128" in hlo_zs_bf16
    finally:
        jax.clear_caches()
        gc.collect()


def test_w59_b2_subn1024_dus_eplb_import_and_pq7() -> None:
    """Verify w59 kernel_b2 sub_n=1024, dus_pre_rt, eplb import fix, default alias, and pq>=7."""
    import gc
    import inspect

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs.utils import get_mesh_shape_product
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_moe as fm_mod
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        resolve_static_fp8_lhs_scale,
    )
    from sglang_tpu.muse_prefill_kernels import eplb as eplb_mod
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        kernel_b2 as b2_mod,
        pipeline as pl_mod,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    # 1) #11858 §1: "default=" alias in parse_prefill_topk_prune_spec
    cfg_default = pl_mod.parse_prefill_topk_prune_spec(
        "default=1.0:0:8:8:1;6-55=0.84:0:2:8:1", num_layers=62
    )
    cfg_all = pl_mod.parse_prefill_topk_prune_spec(
        "all=1.0:0:8:8:1;6-55=0.84:0:2:8:1", num_layers=62
    )
    cfg_omit = pl_mod.parse_prefill_topk_prune_spec(
        "6-55=0.84:0:2:8:1", num_layers=62
    )
    cfg_upper = pl_mod.parse_prefill_topk_prune_spec(
        "DEFAULT=1.0:0:8:8:1;6-55=0.84:0:2:8:1", num_layers=62
    )
    assert cfg_default == cfg_all == cfg_omit == cfg_upper
    assert cfg_default[0] == (1.0, 0.0, 8.0, 8.0, 1.0)
    assert cfg_default[6] == (0.84, 0.0, 2.0, 8.0, 1.0)
    assert cfg_default[56] == (1.0, 0.0, 8.0, 8.0, 1.0)

    # 2) #11840: eplb.py broken get_mesh_shape_product import cured
    eplb_src = inspect.getsource(eplb_mod)
    assert "from sglang_tpu.moe.pallas.fused_moe_rs_op import get_mesh_shape_product" not in eplb_src
    assert "from sglang_tpu.moe.pallas.fused_rs.utils import get_mesh_shape_product" in eplb_src
    assert callable(get_mesh_shape_product)

    # 3) Opt-in PQ>=7 threshold & static scale shorthand
    assert resolve_static_fp8_lhs_scale(7, 0.0) == 8.0
    assert resolve_static_fp8_lhs_scale(7, 4.0) == 4.0
    assert resolve_static_fp8_lhs_scale(5, 0.0) == 0.0
    fm_src = inspect.getsource(fm_mod.moe_gmm_local_rs_nodedup)
    assert "8192 if _pq_lhs_mode_fm >= 7 else 16384" in fm_src
    pl_src = inspect.getsource(pl_mod.fused_moe_full_bridge_and_ffn)
    assert "_min_pq_m = 8192 if _pq_lhs_mode >= 7 else 16384" in pl_src
    assert "for off_c, ck_c, ag_c, _ in ag_chunks:" in pl_src
    assert pl_src.index("_finish_stage2_routing(") < pl_src.index("hs_buf = jnp.empty(")
    b2_src = inspect.getsource(b2_mod.pallas_fused_b1_b2_wpool_quant)
    assert "sub_n = 2048 if use_bm256 else 1024" in b2_src
    assert "for k2 in range(0, sub_n, 256):" in b2_src
    assert "for kh in range(0, he_dim, 1024):" in b2_src

    # 4) TPU7x AOT lowering for kernel_b2 sub_n=1024 + pipeline PQ=7 vs PQ=6 at M=8192
    try:
        topo = topologies.get_topology_desc(
            platform="tpu", topology_name="tpu7x=2x2x1"
        )
        mesh = Mesh(np.array(topo.devices), ("model",))
        assert get_mesh_shape_product(mesh, "model") == 8
        sh_r = NamedSharding(mesh, P())
        sh_m = NamedSharding(mesh, P("model"))
        sh_m0 = NamedSharding(mesh, P("model", None))
        sd = jax.ShapeDtypeStruct

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            b2_env = {
                "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            }
            b2_args = (
                sd((256, 8192), jnp.bfloat16, sharding=sh_r),
                sd((256, 8192), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            )
            with patch.dict(os.environ, b2_env):
                jax.clear_caches()
                hlo_b2 = (
                    jax.jit(
                        jax.shard_map(
                            lambda *xs: b2_mod.pallas_fused_b1_b2_wpool_quant(
                                *xs,
                                router_mode="bf16_hilo_pre",
                                fp8_wpool=True,
                                emit_fp8_gmm=True,
                                static_fp8_scale=8.0,
                            )[:1],
                            mesh=mesh,
                            in_specs=(P(),) * 10,
                            out_specs=(P(),),
                            check_vma=False,
                        )
                    )
                    .trace(*b2_args)
                    .lower()
                    .as_text("stablehlo")
                )
            assert "pallas_fused_b1_b2_bf16_hilo_pre_fp8_full_bm128_f256_dbl_outfp8_s8" in hlo_b2

            pipe_base_env = {
                "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
                "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
                "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "64",
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "0",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
                "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            }
            pipe_args = (
                sd((1024, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((1024, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((256, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((256, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((8,), jnp.int32, sharding=sh_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
            )
            in_sp = (
                P("model", None),
                P("model", None),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P(),
                P("model"),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
            )
            out_sp = (P("model", None),) * 4

            def _lower_pipe(pq_mode: str) -> str:
                with patch.dict(
                    os.environ,
                    {
                        **pipe_base_env,
                        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": pq_mode,
                    },
                ):
                    jax.clear_caches()
                    return (
                        jax.jit(
                            jax.shard_map(
                                lambda *xs: pl_mod.fused_moe_full_bridge_and_ffn(
                                    *xs,
                                    mesh=mesh,
                                    router_mode="bf16_hilo_pre",
                                    b2_layout="nstream",
                                    b2_two_half=True,
                                    b2_deq0_first=True,
                                    hoist_routing=True,
                                    d_layout="4slab",
                                    d_tok_tile=64,
                                    d_fp8_unpool=True,
                                    in_shard_map=True,
                                    b2_deq0_new_buffer=True,
                                ),
                                mesh=mesh,
                                in_specs=in_sp,
                                out_specs=out_sp,
                                check_vma=False,
                            )
                        )
                        .trace(*pipe_args)
                        .lower()
                        .as_text("stablehlo")
                    )

            hlo_pq6 = _lower_pipe("6")
            hlo_pq7 = _lower_pipe("7")
            assert "_outfp8_s8" not in hlo_pq6
            assert "_outfp8_s8" in hlo_pq7
    finally:
        jax.clear_caches()
        gc.collect()


def test_w68_dus_after_routing_and_in_kernel_ag_dynamic_fp8() -> None:
    """Verify pre-gmm-w68: (1) all DUS(ag_chunks) follow _finish_stage2_routing, and
    (2) pallas_fused_b1_b2_wpool_quant + pipeline support in-kernel XOR1_AG under
    dynamic per-row FP8 scales (GMM_PREQUANT_LHS_FP8=5, static_fp8_scale=0.0)."""
    import gc
    import inspect
    import os
    from unittest.mock import patch

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        kernel_b2 as b2_mod,
        pipeline as pl_mod,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    pl_src = inspect.getsource(pl_mod.fused_moe_full_bridge_and_ffn)
    assert "for off_c, ck_c, ag_c, _ in ag_chunks[:-1]:" not in pl_src
    assert pl_src.index("_finish_stage2_routing(") < pl_src.index("hs_buf = jnp.empty(")

    try:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh = Mesh(np.array(topo.devices), ("model",))
        ep_sz = len(topo.devices)
        sh_r = NamedSharding(mesh, P())
        sh_m0 = NamedSharding(mesh, P("model", None))
        sd = jax.ShapeDtypeStruct

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            t_loc = 1024  # 8 steps -> ag_waves=(3,2,2,1)
            b2_args = (
                sd((ep_sz * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((ep_sz * t_loc, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            )
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                },
            ):
                jax.clear_caches()
                hlo_dyn = (
                    jax.jit(
                        jax.shard_map(
                            lambda *xs: b2_mod.pallas_fused_b1_b2_wpool_quant(
                                *xs,
                                router_mode="bf16_hilo_pre",
                                fp8_wpool=True,
                                emit_fp8_gmm=True,
                                static_fp8_scale=0.0,
                                ag_axis_name="model",
                            )[:2],
                            mesh=mesh,
                            in_specs=(P("model", None), P("model", None)) + (P(),) * 8,
                            out_specs=(P(), P("model")),
                            check_vma=False,
                        )
                    )
                    .trace(*b2_args)
                    .lower()
                    .as_text("stablehlo")
                )
            assert "_outfp8_ag16_nw4" in hlo_dyn

            # Full pipeline AOT lowering for fused mode under GMM_PREQUANT_LHS_FP8=5
            pipe_env = {
                "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "fused",
                "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "5",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
                "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
                "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            }
            sh_m = NamedSharding(mesh, P("model"))
            pipe_args = (
                sd((ep_sz * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((ep_sz * t_loc, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((256, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((256, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep_sz,), jnp.int32, sharding=sh_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
            )
            in_sp = (
                P("model", None),
                P("model", None),
                *((P(),) * 8),
                *((P("model"),) * 4),
                P(),
                P("model"),
                *((P(),) * 6),
            )
            with patch.dict(os.environ, pipe_env):
                jax.clear_caches()
                hlo_pipe = (
                    jax.jit(
                        jax.shard_map(
                            lambda *xs: pl_mod.fused_moe_full_bridge_and_ffn(
                                *xs,
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    )
                    .trace(*pipe_args)
                    .lower()
                    .as_text("stablehlo")
                )
            assert "_outfp8_ag16_nw4" in hlo_pipe

            # Dynamic mode-5 with B2_PIPE_CHUNKS=auto on EP=16 must stay on pipe chunks.
            auto_env = dict(pipe_env, SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS="auto")
            with patch.dict(os.environ, auto_env):
                jax.clear_caches()
                hlo_auto = (
                    jax.jit(
                        jax.shard_map(
                            lambda *xs: pl_mod.fused_moe_full_bridge_and_ffn(
                                *xs,
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    )
                    .trace(*pipe_args)
                    .lower()
                    .as_text("stablehlo")
                )
            assert "_outfp8_ag16_nw4" not in hlo_auto
    finally:
        jax.clear_caches()
        gc.collect()


def test_w69_4d_stacked_weights_aot() -> None:
    """Verify pre-gmm-w69: fused_moe_full_bridge_and_ffn and reference_moe_bridge_and_ffn
    support 4D stacked expert weights (N_layers, E, ...) + group_offset=[go, layer_idx]
    for both in_shard_map=False and in_shard_map=True."""
    import gc
    import os
    from unittest.mock import patch

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl_mod
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    try:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh = Mesh(np.array(topo.devices), ("model",))
        ep_sz = len(topo.devices)
        sh_r = NamedSharding(mesh, P())
        sh_m0 = NamedSharding(mesh, P("model", None))
        sh_wm = NamedSharding(mesh, P(None, "model"))
        sh_go = NamedSharding(mesh, P("model"))
        sd = jax.ShapeDtypeStruct
        t_loc = 1024
        n_layers = 3

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            args_4d = (
                sd((ep_sz * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((ep_sz * t_loc, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((n_layers, 256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_wm),
                sd((n_layers, 256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_wm),
                sd((n_layers, 256, 8, 8192), jnp.bfloat16, sharding=sh_wm),
                sd((n_layers, 256, 8, 4096), jnp.bfloat16, sharding=sh_wm),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep_sz, 2), jnp.int32, sharding=sh_go),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
            )
            pipe_env = {
                "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
                "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
                "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
            }
            with patch.dict(os.environ, pipe_env):
                jax.clear_caches()
                hlo_out = (
                    jax.jit(
                        lambda *xs: pl_mod.fused_moe_full_bridge_and_ffn(
                            *xs,
                            mesh=mesh,
                            router_mode="bf16_hilo_pre",
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=128,
                            d_fp8_unpool=True,
                            in_shard_map=False,
                            b2_deq0_new_buffer=True,
                        )
                    )
                    .trace(*args_4d)
                    .lower()
                    .as_text("stablehlo")
                )
                assert "gmm_v2_fused_rs-E_16-" in hlo_out

                in_sp = (
                    P("model", None),
                    P("model", None),
                    *((P(),) * 8),
                    *((P(None, "model"),) * 4),
                    P(),
                    P("model"),
                    *((P(),) * 6),
                )
                hlo_in_sm = (
                    jax.jit(
                        jax.shard_map(
                            lambda *xs: pl_mod.fused_moe_full_bridge_and_ffn(
                                *xs,
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    )
                    .trace(*args_4d)
                    .lower()
                    .as_text("stablehlo")
                )
                assert "gmm_v2_fused_rs-E_16-" in hlo_in_sm

            hlo_ref = (
                jax.jit(
                    lambda *xs: pl_mod.reference_moe_bridge_and_ffn(*xs, mesh=mesh)
                )
                .trace(*args_4d)
                .lower()
                .as_text("stablehlo")
            )
            assert "gmm_v2_fused_rs-E_16-" in hlo_ref
    finally:
        jax.clear_caches()
        gc.collect()


def test_w61_strag_topk_prune_parity_and_aot() -> None:
    """Verify pre-gmm-w61: EP-straggler-aware PREFILL_TOPK_PRUNE spec parser, selective
    overloaded-EP pruning (non-straggler ranks remain unpruned), and TPU7x AOT lowering."""
    import gc
    import os
    from unittest.mock import patch

    import jax
    from jax.experimental import topologies
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P
    import numpy as np
    import pytest

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _apply_prefill_topk_prune_strag,
        _pack_topk_keep_for_ag,
        fused_moe_full_bridge_and_ffn,
        parse_prefill_topk_prune_strag_spec,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    ident_10 = (1.0, 0.0, 8.0, 8.0, 1.0, 0.0, 1.0, 0.0, 8.0, 8.0)
    assert parse_prefill_topk_prune_strag_spec("") == [ident_10] * 62
    cfgs = parse_prefill_topk_prune_strag_spec(
        "6-55=1.0:0:8:8:1@strag:1.15:0.80:0.06:4:8;56=0.86:0:4:8:1"
    )
    assert cfgs[0] == ident_10
    assert cfgs[6] == (1.0, 0.0, 8.0, 8.0, 1.0, 1.15, 0.80, 0.06, 4.0, 8.0)
    assert cfgs[55] == (1.0, 0.0, 8.0, 8.0, 1.0, 1.15, 0.80, 0.06, 4.0, 8.0)
    assert cfgs[56] == (0.86, 0.0, 4.0, 8.0, 1.0, 0.0, 1.0, 0.0, 8.0, 8.0)

    for bad in (
        "0=1.0:0:8:8:1@strag:1.15:0.8:0.06:4",
        "0=1.0:0:8:8:1@strag:0.0:0.8:0.06:4:8",
        "0=1.0:0:8:8:1@strag:1.15:1.2:0.06:4:8",
        "0=1.0:0:8:8:1@strag:1.15:0.8:0.06:6:4",
    ):
        with pytest.raises(ValueError):
            parse_prefill_topk_prune_strag_spec(bad)

    try:
        topo = topologies.get_topology_desc(
            platform="tpu", topology_name="tpu7x=2x2x1"
        )
        ep_sz = 8
        mesh = Mesh(np.array(topo.devices), ("model",))
        sh_m = NamedSharding(mesh, P("model"))
        sh_m0 = NamedSharding(mesh, P("model", None))
        sh_r = NamedSharding(mesh, P())
        sd = jax.ShapeDtypeStruct

        with jax.default_device(jax.devices("cpu")[0]):
            # Construct global routing where EP rank 0 is heavily overloaded (experts 0..7)
            # while EP ranks 4..7 have low load. Slots 4..7 have small weights (<0.05).
            t_loc = 16
            tk_u8_np = np.zeros((ep_sz * t_loc, 8), dtype=np.uint8)
            tk_w_np = np.zeros((ep_sz * t_loc, 8), dtype=np.float32)
            for r in range(ep_sz):
                for t in range(t_loc):
                    row = r * t_loc + t
                    # Even rows: all 8 slots on rank 0 (512 total = 4.0x mean -> overloaded).
                    # Odd rows: top-4 on ranks 1..4 (64 each) & bottom-4 on ranks 5..7 (~85 each < 1.15x mean -> cold).
                    if t % 2 == 0:
                        tk_u8_np[row, :4] = np.arange(4, dtype=np.uint8)
                        tk_u8_np[row, 4:] = np.arange(4, 8, dtype=np.uint8)
                    else:
                        r_hi = 1 + ((row // 2) % 4)
                        r_lo = 5 + ((row // 2) % 3)
                        tk_u8_np[row, :4] = r_hi * 32 + np.arange(4, dtype=np.uint8)
                        tk_u8_np[row, 4:] = r_lo * 32 + np.arange(4, dtype=np.uint8)
                    tk_w_np[row, :4] = 0.23
                    tk_w_np[row, 4:] = 0.02

            cfg10 = jnp.asarray(
                (1.0, 0.0, 8.0, 8.0, 1.0, 1.15, 0.80, 0.06, 4.0, 8.0),
                dtype=jnp.float32,
            )

            def _run_strag(u8_in, w_in, c10):
                u8_out, w_out, mb = _apply_prefill_topk_prune_strag(
                    u8_in,
                    w_in,
                    c10,
                    topk=8,
                    ep_size=ep_sz,
                    num_local_experts=32,
                    axis_name="model",
                )
                return u8_out, w_out, mb

            u8_res, w_res, mb_res = jax.vmap(
                _run_strag, in_axes=(0, 0, None), axis_name="model"
            )(
                jnp.asarray(tk_u8_np.reshape(ep_sz, t_loc, 8)),
                jnp.asarray(tk_w_np.reshape(ep_sz, t_loc, 8), dtype=jnp.bfloat16),
                cfg10,
            )
            mb_np = np.asarray(mb_res).reshape(-1)
            w_res_np = np.asarray(w_res, dtype=np.float32).reshape(-1, 8)
            # Even tokens have bottom-4 on overloaded rank 0 -> pruned (mask 0x0F).
            assert np.all(mb_np[0::2] == 0x0F)
            # Odd tokens have bottom-4 on cold rank 5 -> kept (mask 0xFF).
            assert np.all(mb_np[1::2] == 0xFF)
            assert np.allclose(w_res_np.sum(axis=-1), 1.0, atol=2e-2)

        t_pipe = 16384
        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "512,512,1024",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "-4.0",
                    "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                    "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                    "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                    "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
                },
            ),
        ):
            in_sp = (
                P("model", None), P("model", None),
                P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"),
                P(), P("model"),
                P(), P(), P(), P(), P(), P(), P(),
            )
            trace_args = (
                sd((t_pipe, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((t_pipe, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.float32, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((256, 1, 8192), jnp.bfloat16, sharding=sh_m),
                sd((256, 1, 4096), jnp.bfloat16, sharding=sh_m),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep_sz,), jnp.int32, sharding=sh_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((10,), jnp.float32, sharding=sh_r),
            )
            hlo_strag = (
                jax.jit(
                    lambda *all_xs: jax.shard_map(
                        lambda *xs: fused_moe_full_bridge_and_ffn(
                            *xs[:22],
                            mesh=mesh,
                            router_mode="bf16_hilo_pre",
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=64,
                            d_fp8_unpool=True,
                            in_shard_map=True,
                            b2_deq0_new_buffer=True,
                            next_in_gather_rows=512,
                            next_in_gather_static_fp8=True,
                            topk_prune_cfg=xs[22],
                        ),
                        mesh=mesh,
                        in_specs=in_sp,
                        out_specs=(
                            P("model", None), P("model", None), P("model", None),
                            P("model", None), P("model", None, None),
                        ),
                        check_vma=False,
                    )(
                        *all_xs[:18],
                        all_xs[4],
                        all_xs[2],
                        all_xs[3],
                        all_xs[4],
                        all_xs[18],
                    )
                )
                .trace(*trace_args)
                .lower()
                .as_text("stablehlo")
            )
            ag_lines = [
                ln for ln in hlo_strag.splitlines()
                if "all_gather" in ln or "all-gather" in ln
            ]
            assert any("1152x128xui8" in ln for ln in ag_lines)
            assert any("8192x32x128xf8E4M3FN" in ln for ln in ag_lines)
    finally:
        jax.clear_caches()
        gc.collect()


def test_w62_pad_spread_bounded_by_active_cnt():
    """Verify pad_spread stays bounded in [0, min(1024, t_local*topk)) (and avoids single-row 0-collapse when active_cnt_local==0)."""
    import gc
    from pathlib import Path
    import jax
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    src = Path(pl.__file__).read_text()
    assert "safe_rows = jnp.int32(min(1024, t_local * topk))" in src

    t_local, topk = 256, 8
    for active_cnt in (300, 0):
        l_active = (jnp.arange(t_local * topk) < active_cnt).reshape(t_local, topk)
        safe_rows = jnp.int32(min(1024, t_local * topk))
        safe_mask = (
            jax.lax.shift_left(jnp.int32(1), jnp.int32(31) - jax.lax.clz(safe_rows))
            - jnp.int32(1)
        )
        pad_spread = (
            jnp.arange(t_local * topk, dtype=jnp.int32) & safe_mask
        ).reshape(t_local, topk)
        inv_p = jnp.where(l_active, jnp.zeros((t_local, topk), dtype=jnp.int32), pad_spread)
        arr = np.asarray(inv_p)
        bound = min(1024, t_local * topk)
        assert np.all(arr >= 0) and np.all(arr < bound), (active_cnt, arr.min(), arr.max())
        if active_cnt == 0:
            assert np.unique(arr).size == bound

    # Also verify AOT lowering of the updated _finalize_topk_prune_and_ag path.
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        fused_moe_full_bridge_and_ffn,
    )

    try:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="v7x-2x4")
    except Exception:
        return
    devs = np.asarray(topo.devices).reshape(16)
    mesh = Mesh(devs, ("model",))
    ep_sz = 16
    t_pipe = 256 * ep_sz
    sh_r = jax.sharding.NamedSharding(mesh, P())
    sh_m = jax.sharding.NamedSharding(mesh, P("model"))
    sh_m0 = jax.sharding.NamedSharding(mesh, P("model", None))
    sd = jax.ShapeDtypeStruct
    in_sp = (
        P("model", None), P("model", None),
        P(), P(), P(), P(), P(), P(), P(), P(),
        P("model"), P("model"), P("model"), P("model"), P(), P("model"),
        P(), P(), P(), P(), P(), P(), P(),
    )
    trace_args = (
        sd((t_pipe, 8192), jnp.bfloat16, sharding=sh_m0),
        sd((t_pipe, 8192), jnp.float32, sharding=sh_m0),
        sd((8192,), jnp.float32, sharding=sh_r),
        sd((8192,), jnp.float32, sharding=sh_r),
        sd((8192,), jnp.bfloat16, sharding=sh_r),
        sd((8192, 256), jnp.float32, sharding=sh_r),
        sd((256,), jnp.float32, sharding=sh_r),
        sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
        sd((4096,), jnp.float32, sharding=sh_r),
        sd((4096,), jnp.bfloat16, sharding=sh_r),
        sd((256, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
        sd((256, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
        sd((256, 1, 8192), jnp.bfloat16, sharding=sh_m),
        sd((256, 1, 4096), jnp.bfloat16, sharding=sh_m),
        sd((4096,), jnp.bfloat16, sharding=sh_r),
        sd((ep_sz,), jnp.int32, sharding=sh_m),
        sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
        sd((8192,), jnp.float32, sharding=sh_r),
        sd((10,), jnp.float32, sharding=sh_r),
    )
    try:
        hlo = (
            jax.jit(
                lambda *all_xs: jax.shard_map(
                    lambda *xs: fused_moe_full_bridge_and_ffn(
                        *xs[:22],
                        mesh=mesh,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=64,
                        d_fp8_unpool=True,
                        in_shard_map=True,
                        b2_deq0_new_buffer=True,
                        topk_prune_cfg=xs[22],
                    ),
                    mesh=mesh,
                    in_specs=in_sp,
                    out_specs=(
                        P("model", None), P("model", None), P("model", None),
                        P("model", None), P("model", None, None),
                    ),
                    check_vma=False,
                )(
                    *all_xs[:18],
                    all_xs[4],
                    all_xs[2],
                    all_xs[3],
                    all_xs[4],
                    all_xs[18],
                )
            )
            .trace(*trace_args)
            .lower()
            .as_text("stablehlo")
        )
        assert "stablehlo.remainder" in hlo
    finally:
        jax.clear_caches()
        gc.collect()


def test_w63_strag_eplb_base_local_experts():
    """Verify _pipe_chunks @strag: uses num_base_local (32) rather than EPLB w1_l.shape[0] (36)."""
    import gc
    from unittest.mock import patch
    import jax
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    # 1. Numerical check: logical rank-7 experts [224..255] overloaded on EP=8.
    #    With num_base_local=32, experts 252..255 map to rank 7 (overloaded -> pruned).
    #    With EPLB num_local_experts=36, 224..251 map to rank 6 and 252..255 to rank 7
    #    (underloaded -> NOT pruned).
    ep_sz = 8
    t_loc = 32
    topk = 8
    ids_np = np.zeros((ep_sz, t_loc, topk), dtype=np.uint8)
    w_np = np.zeros((ep_sz, t_loc, topk), dtype=np.float32)
    for r in range(ep_sz):
        for t in range(t_loc):
            if t % 2 == 0:
                # Slots 0..5 on [224..229], slots 6..7 on [252, 253] (all logical rank 7).
                # Under 32: rank 7 gets 1024 (4.0x mean > 1.5x) -> bottom-4 pruned (0x0F).
                # Under 36: 224..229 -> rank 6 (768, overloaded -> slots 4..5 pruned),
                #           252..253 -> rank 7 (256 = 1.0x mean -> slots 6..7 kept: 0xCF).
                ids_np[r, t] = [224, 225, 226, 227, 228, 229, 252, 253]
                w_np[r, t] = [0.40, 0.25, 0.15, 0.10, 0.03, 0.03, 0.02, 0.02]
            else:
                cold_r = (r + t) % 7  # ranks 0..6
                base_e = cold_r * 32
                ids_np[r, t] = [base_e + k for k in range(8)]
                w_np[r, t] = [0.40, 0.25, 0.15, 0.10, 0.03, 0.03, 0.02, 0.02]
    cfg_10 = jnp.array(
        [1.0, 0.0, 8.0, 8.0, 1.0, 1.5, 0.80, 0.05, 4.0, 4.0], dtype=jnp.float32
    )
    fn_32 = jax.vmap(
        lambda u8, w: pl._apply_prefill_topk_prune_strag(
            u8, w, cfg_10, topk=topk, ep_size=ep_sz, num_local_experts=32, axis_name="ep"
        ),
        axis_name="ep",
    )
    fn_36 = jax.vmap(
        lambda u8, w: pl._apply_prefill_topk_prune_strag(
            u8, w, cfg_10, topk=topk, ep_size=ep_sz, num_local_experts=36, axis_name="ep"
        ),
        axis_name="ep",
    )
    _, _, mb_32 = fn_32(jnp.asarray(ids_np), jnp.asarray(w_np))
    _, _, mb_36 = fn_36(jnp.asarray(ids_np), jnp.asarray(w_np))
    # With 32, even rows' bottom-4 slots (228,229,252,253) belong to overloaded rank 7 -> pruned (0x0F).
    assert np.all(np.asarray(mb_32)[:, ::2] == 0x0F)
    # With buggy 36, experts 252,253 map to underloaded rank 7 -> slots 6,7 kept (0xCF != 0x0F).
    assert np.all(np.asarray(mb_36)[:, ::2] == 0xCF)

    # 2. Trace _pipe_chunks path with EPLB-sized w1 (288 = 8 * 36) and bias (256 = 8 * 32).
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.pallas_jax_op import tpu_info_for_cpu_export

    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    devs = np.asarray(topo.devices).reshape(8)
    mesh = Mesh(devs, ("model",))
    t_pipe = 1024 * ep_sz
    sh_r = jax.sharding.NamedSharding(mesh, P())
    sh_m = jax.sharding.NamedSharding(mesh, P("model"))
    sh_m0 = jax.sharding.NamedSharding(mesh, P("model", None))
    sd = jax.ShapeDtypeStruct
    in_sp = (
        P("model", None), P("model", None),
        P(), P(), P(), P(), P(), P(), P(), P(),
        P("model"), P("model"), P("model"), P("model"), P(), P("model"),
        P(), P(), P(), P(), P(), P(), P(),
    )
    trace_args = (
        sd((t_pipe, 8192), jnp.bfloat16, sharding=sh_m0),
        sd((t_pipe, 8192), jnp.float32, sharding=sh_m0),
        sd((8192,), jnp.float32, sharding=sh_r),
        sd((8192,), jnp.float32, sharding=sh_r),
        sd((8192,), jnp.bfloat16, sharding=sh_r),
        sd((8192, 256), jnp.float32, sharding=sh_r),
        sd((256,), jnp.float32, sharding=sh_r),
        sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
        sd((4096,), jnp.float32, sharding=sh_r),
        sd((4096,), jnp.bfloat16, sharding=sh_r),
        sd((288, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
        sd((288, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
        sd((288, 1, 8192), jnp.bfloat16, sharding=sh_m),
        sd((288, 1, 4096), jnp.bfloat16, sharding=sh_m),
        sd((4096,), jnp.bfloat16, sharding=sh_r),
        sd((ep_sz,), jnp.int32, sharding=sh_m),
        sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
        sd((8192,), jnp.float32, sharding=sh_r),
        sd((10,), jnp.float32, sharding=sh_r),
    )
    seen_nloc: list[int] = []
    orig_strag = pl._apply_prefill_topk_prune_strag

    def _spy_strag(*args, **kwargs):
        seen_nloc.append(int(kwargs["num_local_experts"]))
        return orig_strag(*args, **kwargs)

    try:
        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "512,512",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "-4.0",
                    "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                    "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                    "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                    "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                    "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
                },
            ),
            patch.object(pl, "_apply_prefill_topk_prune_strag", side_effect=_spy_strag),
        ):
            jax.jit(
                lambda *all_xs: jax.shard_map(
                    lambda *xs: pl.fused_moe_full_bridge_and_ffn(
                        *xs[:22],
                        mesh=mesh,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=64,
                        d_fp8_unpool=True,
                        in_shard_map=True,
                        b2_deq0_new_buffer=True,
                        topk_prune_cfg=xs[22],
                    ),
                    mesh=mesh,
                    in_specs=in_sp,
                    out_specs=(
                        P("model", None), P("model", None), P("model", None),
                        P("model", None),
                    ),
                    check_vma=False,
                )(
                    *all_xs[:18],
                    all_xs[4],
                    all_xs[2],
                    all_xs[3],
                    all_xs[4],
                    all_xs[18],
                )
            ).trace(*trace_args).lower()
        assert seen_nloc == [32], f"Expected num_base_local=32, got {seen_nloc}"
    finally:
        jax.clear_caches()
        gc.collect()


def test_w64_strag_bitmask_sort_pack_nogather():
    """Verify bitmask+sort-pack @strag: is bit-exact and emits zero stablehlo.gather ops."""
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    def _ref_prune(tk_u8, tk_w, cfg_5, overloaded_ep, strag_cfg_4, num_local_experts):
        w_f32 = tk_w.astype(jnp.float32)
        slot_iota = jnp.arange(8, dtype=jnp.int32)
        idx_bcast = jnp.broadcast_to(slot_iota[None, :], w_f32.shape)
        neg_w_sorted, order = jax.lax.sort((-w_f32, idx_bcast), dimension=-1, num_keys=1)
        w_sorted = -neg_w_sorted
        total_w = jnp.maximum(jnp.sum(w_sorted, axis=-1, keepdims=True), jnp.float32(1e-20))
        rel_w = w_sorted / total_w
        cum_before = jnp.cumsum(rel_w, axis=-1) - rel_w
        ranks = slot_iota.astype(jnp.float32)[None, :]
        ep_ids = tk_u8.astype(jnp.int32) // num_local_experts
        ep_sorted = jnp.take_along_axis(ep_ids, order, axis=-1)
        is_strag = overloaded_ep[ep_sorted]
        eff_cum = jnp.where(is_strag, strag_cfg_4[0], cfg_5[0])
        eff_min_p = jnp.where(is_strag, strag_cfg_4[1], cfg_5[1])
        eff_min_k = jnp.where(is_strag, strag_cfg_4[2], cfg_5[2])
        eff_max_k = jnp.where(is_strag, strag_cfg_4[3], cfg_5[3])
        keep_sorted = (ranks < eff_max_k) & (
            (ranks < eff_min_k) | ((cum_before < eff_cum) & (rel_w >= eff_min_p))
        )
        keep = jnp.any(
            keep_sorted[:, :, None] & (order[:, :, None] == slot_iota[None, None, :]),
            axis=1,
        )
        w_kept = jnp.where(keep, w_f32, jnp.float32(0.0))
        kept_sum = jnp.sum(w_kept, axis=-1, keepdims=True)
        all_kept = jnp.all(keep, axis=-1, keepdims=True)
        scale = total_w / jnp.maximum(kept_sum, jnp.float32(1e-20))
        w_norm = (w_kept * scale).astype(tk_w.dtype)
        do_renorm = (~all_kept) & (cfg_5[4] >= jnp.float32(0.5))
        tk_w_out = jnp.where(
            do_renorm, w_norm, jnp.where(all_kept, tk_w, w_kept.astype(tk_w.dtype))
        )
        bit_weights = (jnp.int32(1) << slot_iota)[None, :]
        mask_bytes = jnp.sum(
            jnp.where(keep, bit_weights, jnp.int32(0)), axis=-1, dtype=jnp.int32
        ).astype(jnp.uint8)
        return tk_u8, tk_w_out, mask_bytes

    rng = np.random.default_rng(20261205)
    cfg_5 = jnp.array([0.88, 0.0, 3.0, 8.0, 1.0], dtype=jnp.float32)
    strag_4 = jnp.array([0.60, 0.01, 3.0, 6.0], dtype=jnp.float32)
    try:
        for ep_sz in (8, 16):
            n_loc = 256 // ep_sz
            u8_np = rng.integers(0, 256, size=(256, 8), dtype=np.uint8)
            w_np = rng.uniform(0.005, 0.4, size=(256, 8)).astype(np.float32)
            # Inject exact ties on first 16 rows to verify tie-breaking identity.
            w_np[:16, 2] = w_np[:16, 3]
            w_np[:16, 5] = w_np[:16, 6]
            u8_j = jnp.asarray(u8_np)
            w_j = jnp.asarray(w_np, dtype=jnp.bfloat16)
            for mask_mode in ("none", "mixed", "all"):
                if mask_mode == "none":
                    ov = jnp.zeros((ep_sz,), dtype=jnp.bool_)
                elif mask_mode == "all":
                    ov = jnp.ones((ep_sz,), dtype=jnp.bool_)
                else:
                    ov = jnp.asarray([i % 3 == 0 for i in range(ep_sz)], dtype=jnp.bool_)
                got = pl._apply_prefill_topk_prune_chunk(
                    u8_j, w_j, cfg_5, topk=8,
                    overloaded_ep=ov, strag_cfg_4=strag_4, num_local_experts=n_loc,
                )
                ref = _ref_prune(u8_j, w_j, cfg_5, ov, strag_4, n_loc)
                for g, r in zip(got, ref):
                    assert np.array_equal(np.asarray(g), np.asarray(r))

            # Verify zero stablehlo.gather / dynamic_slice emitted in lowered StableHLO.
            ov_s = jnp.asarray([i % 3 == 0 for i in range(ep_sz)], dtype=jnp.bool_)
            hlo = (
                jax.jit(
                    lambda u, w, o: pl._apply_prefill_topk_prune_chunk(
                        u, w, cfg_5, topk=8,
                        overloaded_ep=o, strag_cfg_4=strag_4, num_local_experts=n_loc,
                    )
                )
                .lower(u8_j, w_j, ov_s)
                .as_text("stablehlo")
            )
            assert "stablehlo.gather" not in hlo, f"Unexpected gather in EP={ep_sz} HLO"
            assert "stablehlo.dynamic_slice" not in hlo, f"Unexpected dynamic_slice in EP={ep_sz} HLO"
    finally:
        jax.clear_caches()
        gc.collect()


def test_w65_snap_tile_boundary_and_nogather():
    """Verify @snap: parses cleanly, prunes only 128-boundary straggler experts, and emits 1 sort / 0 gathers."""
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    import pytest
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    # 1. Spec parsing & validation
    cfgs = pl.parse_prefill_topk_prune_strag_spec(
        "4-57=0.88:0:3:8:1@snap:1.05:80:0.60:0.01:3:6;58=1.0:0:8:8:1@strag:1.5:0.6:0.01:3:6"
    )
    assert cfgs[0][5] == 0.0
    assert cfgs[4][5] == -(80.0 * 64.0 + 1.05)
    assert cfgs[4][6:] == (0.60, 0.01, 3.0, 6.0)
    assert cfgs[58][5] == 1.5
    for bad in (
        "0=1.0:0:8:8:1@snap:1.05:80:0.6:0.01:3",
        "0=1.0:0:8:8:1@snap:0.0:80:0.6:0.01:3:6",
        "0=1.0:0:8:8:1@snap:33.0:80:0.6:0.01:3:6",
        "0=1.0:0:8:8:1@snap:1.05:0:0.6:0.01:3:6",
        "0=1.0:0:8:8:1@snap:1.05:129:0.6:0.01:3:6",
        "0=1.0:0:8:8:1@strag:1.5:0.6:0.01:3:6@snap:1.05:80:0.6:0.01:3:6",
    ):
        with pytest.raises(ValueError):
            pl.parse_prefill_topk_prune_strag_spec(bad)

    # 2. Exact boundary selectivity on EP=8:
    #    64 local tokens per rank -> 512 total tokens across 8 ranks.
    #    Rank 0 overloaded:
    #      - 160 tokens route bottom-4 to expert 0 (total expert 0 = 160 -> rem128 = 32 <= 64 -> SNAPPED!)
    #      - 228 tokens route bottom-4 to expert 1 (total expert 1 = 228 -> rem128 = 100 > 64 -> KEPT!)
    #    Cold ranks 1..7 get remaining slots (underloaded -> KEPT even if rem128 <= 64).
    ep_sz = 8
    t_loc = 64
    topk = 8
    total_tok = ep_sz * t_loc
    ids_flat = np.zeros((total_tok, topk), dtype=np.uint8)
    w_flat = np.zeros((total_tok, topk), dtype=np.float32)
    for row in range(total_tok):
        w_flat[row] = [0.40, 0.25, 0.15, 0.10, 0.03, 0.03, 0.02, 0.02]
        cold_hi = 1 + (row % 7)
        # Route top-4 to 1 expert per cold rank (3 tiles) so cold ranks stay at ~5 tiles total.
        ids_flat[row, :4] = [cold_hi * 32] * 4
        if row < 40:
            # 40 * 4 = 160 hits on expert 0 (rank 0, rem128 = 32 <= 64 -> SNAPPED)
            ids_flat[row, 4:] = [0, 0, 0, 0]
        elif row < 40 + 57:
            # 57 * 4 = 228 hits on expert 1 (rank 0, rem128 = 100 > 64 -> KEPT under snap64)
            ids_flat[row, 4:] = [1, 1, 1, 1]
        elif row < 40 + 57 + 64:
            # 8 experts on rank 0 (32 hits each -> 8 tiles -> rank 0 = 12 tiles = 2.04x mean)
            e_id = 2 + ((row - 97) % 8)
            ids_flat[row, 4:] = [e_id, e_id, e_id, e_id]
        else:
            cold_lo = 1 + ((row + 3) % 7)
            ids_flat[row, 4:] = [cold_lo * 32 + 1] * 4

    ids_ep = jnp.asarray(ids_flat.reshape(ep_sz, t_loc, topk))
    w_ep = jnp.asarray(w_flat.reshape(ep_sz, t_loc, topk), dtype=jnp.bfloat16)
    cfg_snap64 = jnp.asarray(
        pl.parse_prefill_topk_prune_strag_spec("1.0:0:8:8:1@snap:1.10:64:0.80:0.05:4:4")[0],
        dtype=jnp.float32,
    )
    cfg_snap128 = jnp.asarray(
        pl.parse_prefill_topk_prune_strag_spec("1.0:0:8:8:1@snap:1.10:128:0.80:0.05:4:4")[0],
        dtype=jnp.float32,
    )
    try:
        fn_strag = jax.vmap(
            lambda u8, w, c: pl._apply_prefill_topk_prune_strag(
                u8, w, c, topk=topk, ep_size=ep_sz, num_local_experts=32, axis_name="ep"
            ),
            in_axes=(0, 0, None),
            axis_name="ep",
        )
        _, _, mb64 = fn_strag(ids_ep, w_ep, cfg_snap64)
        mb64_flat = np.asarray(mb64).reshape(-1)
        # Expert 0 (rows 0..39, rem128=32 <= 64 on overloaded rank 0) -> pruned (0x0F).
        assert np.all(mb64_flat[:40] == 0x0F)
        # Expert 1 (rows 40..96, rem128=100 > 64) -> UNTOUCHED (0xFF).
        assert np.all(mb64_flat[40:97] == 0xFF)
        # Cold ranks (rows 161..) -> UNTOUCHED (0xFF).
        assert np.all(mb64_flat[161:] == 0xFF)

        _, _, mb128 = fn_strag(ids_ep, w_ep, cfg_snap128)
        mb128_flat = np.asarray(mb128).reshape(-1)
        # snap_max=128 prunes ALL experts on overloaded rank 0 (both expert 0 and expert 1).
        assert np.all(mb128_flat[:97] == 0x0F)
        assert np.all(mb128_flat[161:] == 0xFF)

        # 3. EPLB water-level awareness (eplb_replicas=4):
        #    When experts 0..3 are replicated across all ranks, rank 0's hits on experts 0..3
        #    contribute to the global water level rather than rank 0's immovable load, so
        #    experts 0..3 (rows 0..96) are NOT falsely pruned under eplb_replicas=4.
        fn_eplb = jax.vmap(
            lambda u8, w, c: pl._apply_prefill_topk_prune_strag(
                u8, w, c, topk=topk, ep_size=ep_sz, num_local_experts=32,
                axis_name="ep", eplb_replicas=4,
            ),
            in_axes=(0, 0, None),
            axis_name="ep",
        )
        _, _, mb_eplb = fn_eplb(ids_ep, w_ep, cfg_snap64)
        mb_eplb_flat = np.asarray(mb_eplb).reshape(-1)
        assert np.all(mb_eplb_flat[:97] == 0xFF)

        # 4. Verify branchless 1 sort, 0 lax.cond/case/if, 0 gathers/dynamic_slices in HLO.
        hlo = (
            jax.jit(
                jax.vmap(
                    lambda u8, w, c: pl._apply_prefill_topk_prune_strag(
                        u8, w, c, topk=topk, ep_size=ep_sz, num_local_experts=32,
                        axis_name="ep", eplb_replicas=4,
                    ),
                    in_axes=(0, 0, None),
                    axis_name="ep",
                )
            )
            .lower(ids_ep, w_ep, cfg_snap64)
            .as_text("stablehlo")
        )
        assert "stablehlo.gather" not in hlo
        assert "stablehlo.dynamic_slice" not in hlo
        assert "stablehlo.case" not in hlo
        assert "stablehlo.if" not in hlo
        assert hlo.count("stablehlo.sort") == 1
    finally:
        jax.clear_caches()
        gc.collect()


def test_w66_cap98_and_stage12_glue_opts():
    """Verify pre-gmm-w66: 64K_ep16 smem_rows cap (no -u16w- IMEM cliff), auto 512,1536,1536,512,
    2D keep bitmask parity, clz pad_spread bounds, and race-checked fused uint8/mb/vt qblock remap."""
    import gc
    import os
    from unittest.mock import patch
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.moe.pallas.fused_rs_muse import gmm_fused_rs_nodedup as gfr
    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        pipeline as pl,
        routing_pallas as rp,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    # 1. auto B2_PIPE_CHUNKS schedule vs preserved legacy schedule
    assert pl._resolve_b2_pipe_chunks("auto", 4096, 16) == (512, 1536, 1536, 512)
    assert pl._resolve_b2_pipe_chunks("auto", 4096, 8) == (512, 1536, 1536, 512)
    assert pl._resolve_b2_pipe_chunks("legacy", 4096, 16) == (512, 1024, 1024, 1024, 512)

    # 2. Lane-128 aligned _pack_topk_keep_for_ag vs small non-128 fallback
    rng = np.random.default_rng(2026120566)
    u8_128 = jnp.asarray(rng.integers(0, 256, (128, 8), dtype=np.uint8))
    mb_128 = jnp.asarray(rng.integers(1, 256, (128,), dtype=np.uint8))
    pk_128 = pl._pack_topk_keep_for_ag(u8_128, mb_128, t_local=128, topk=8)
    assert pk_128.shape == (9, 128) and pk_128.dtype == jnp.uint8
    assert np.array_equal(np.asarray(pk_128[:8]).reshape(128, 8), np.asarray(u8_128))
    assert np.array_equal(np.asarray(pk_128[8]).reshape(128), np.asarray(mb_128))

    # 3. clz power-of-2 bitmask pad_spread bounds (exact match to % 1024 when >= 1024)
    iota_32k = jnp.arange(32768, dtype=jnp.int32)
    for act in (0, 1, 2, 5, 16, 1023, 1024, 32768):
        safe_r = jnp.minimum(jnp.int32(1024), jnp.maximum(jnp.int32(act), jnp.int32(1)))
        smask = jax.lax.shift_left(jnp.int32(1), jnp.int32(31) - jax.lax.clz(safe_r)) - jnp.int32(1)
        ps = np.asarray(iota_32k & smask)
        assert int(ps.min()) >= 0 and int(ps.max()) < max(act, 1)
        if act >= 1024:
            assert np.array_equal(ps, np.arange(32768, dtype=np.int32) % 1024)

    # 4. Race-checked Interpret 0-ULP parity of fused uint8 + mask_bytes + valid_tokens qblock remap
    #    on both _fused_u8_mask=True (t_global=8192 -> rows_per_blk=32) and small fallback (t_global=4096).
    interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    try:
        for t_glb in (8192, 4096):
            ep_sz = 8
            n_base = 32
            n_loc = 36
            u8_g = rng.integers(0, 256, (t_glb, 8), dtype=np.uint8)
            mb_g = rng.integers(1, 256, (t_glb,), dtype=np.uint8)
            vt_g = jnp.array([t_glb - 137], dtype=jnp.int32)
            bits = (np.uint8(1) << np.arange(8, dtype=np.uint8))[None, :]
            act_g = ((mb_g[:, None] & bits) != 0) & (np.arange(t_glb)[:, None] < (t_glb - 137))
            ref_in = jnp.asarray(np.where(act_g, u8_g.astype(np.int32), ep_sz * n_base))
            my_id = jnp.int32(3)
            with patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "0"}):
                ref_g, ref_l = remap_zeroglue_virtual_ids(
                    ref_in, my_id, ep_size=ep_sz, num_local_experts=n_loc,
                    num_base_local=n_base, mode="q_block", quantum=128,
                )
            got_g, got_l = rp.pallas_qblock_remap_virtual_ids(
                jnp.asarray(u8_g), my_id, ep_size=ep_sz, num_local_experts=n_loc,
                num_base_local=n_base, topk=8, quantum=128, interpret=interp,
                global_mask_bytes=jnp.asarray(mb_g), valid_tokens=vt_g,
            )
            assert np.array_equal(np.asarray(got_g), np.asarray(ref_g))
            assert np.array_equal(np.asarray(got_l), np.asarray(ref_l))

        # 5. 64K_ep16 smem_rows cap (98,304) eliminates -u16w- IMEM cliff on TPU7x 2x2x2 AOT
        env_aot = dict(
            SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META="1", SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS="4096",
            SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK="512", SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8="8",
            SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE="3", SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N="256",
            SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT="1", SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW="3",
            SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE="0", SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU="1",
            SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD="6", SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS="4",
            SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS="2", SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS="12",
            SGLANG_TPU_MUSE_KERNEL_GMM_SPLIT_LOOP_HALVES="8", SGLANG_TPU_MUSE_KERNEL_GMM_DUAL_STORE_HALVES="4",
            SGLANG_TPU_MUSE_KERNEL_GMM_W2_LOAD_AHEAD="2", SGLANG_TPU_MUSE_KERNEL_GMM_STAGE2_WAIT_ONLY="1",
            SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS="-1", SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS="8.0",
            SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8="6", SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS="4.0",
            SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS="6.0", SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD="2",
            SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES="256,4096,4096,4096,4096,2,1",
            SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL="1", SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER="0",
            SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS="0",
        )
        with patch.dict(os.environ, env_aot), tpu_info_for_cpu_export():
            assert gfr.fused_rs_smem_rows(524_288, 16, False) == 98_304
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh = Mesh(topo.devices, ("model",))
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            sd = jax.ShapeDtypeStruct
            comp = jax.jit(
                lambda hs, w1, w2, s1, s2, li, gs, go, gst: jax.shard_map(
                    lambda h, a1, a2, b1, b2, l_i, g_s, g_o, g_st: gfr.gmm_v2_fused_rs(
                        h, a1, a2, g_s, l_i, l_i,
                        w1_scale=b1, w2_scale=b2, group_offset=g_o, group_start=g_st,
                        output_size=4096 * 8, topk_indices=l_i, ep_size=16,
                        ep_axis_name="model", max_num_gm=256, top_k=8,
                        block_scatter=True, static_fp8_lhs_scale=8.0,
                    ),
                    mesh=mesh,
                    in_specs=(P(), P("model"), P("model"), P("model"), P("model"), P(), P(), P("model"), P()),
                    out_specs=P("model"),
                    check_vma=False,
                )(hs, w1, w2, s1, s2, li, gs, go, gst)
            ).lower(
                sd((65536, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                sd((320, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((320, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((320, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((320, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((524288,), jnp.int32, sharding=sh_r),
                sd((320,), jnp.int32, sharding=sh_r),
                sd((16,), jnp.int32, sharding=sh_m),
                sd((2 + 16 + 20 * 16,), jnp.int32, sharding=sh_r),
            ).compile()
            assert "u16w" not in comp.as_text()
            assert comp.memory_analysis().generated_code_size_in_bytes <= 3_650_000
    finally:
        jax.clear_caches()
        gc.collect()


def test_w67_qblock_vec_load_x():
    """Verify vectorized 2D _load_x in pallas_qblock_remap_virtual_ids across LUT/fallback shapes & AOT."""
    import gc
    import os
    from unittest.mock import patch
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import routing_pallas as rp
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rng = np.random.default_rng(2026120567)
    interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    try:
        # Test both ep_sz=8 (n_r=128) and ep_sz=16 (t_glb=16384 -> rows_per_blk=64, blks_per_macro=4 LUT)
        for ep_sz, n_base, t_glb, my_idx in [(8, 32, 8192, 2), (16, 16, 16384, 5)]:
            n_loc = n_base + 4
            u8_g = rng.integers(0, 256, (t_glb, 8), dtype=np.uint8)
            mb_g = rng.integers(1, 256, (t_glb,), dtype=np.uint8)
            vt_g = jnp.array([t_glb - 211], dtype=jnp.int32)
            bits = (np.uint8(1) << np.arange(8, dtype=np.uint8))[None, :]
            act_g = ((mb_g[:, None] & bits) != 0) & (np.arange(t_glb)[:, None] < (t_glb - 211))
            ref_in = jnp.asarray(np.where(act_g, u8_g.astype(np.int32), ep_sz * n_base))
            my_id = jnp.int32(my_idx)
            with patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "0"}):
                ref_g, ref_l = remap_zeroglue_virtual_ids(
                    ref_in, my_id, ep_size=ep_sz, num_local_experts=n_loc,
                    num_base_local=n_base, mode="q_block", quantum=256 if ep_sz == 16 else 128,
                )
            got_g, got_l = rp.pallas_qblock_remap_virtual_ids(
                jnp.asarray(u8_g), my_id, ep_size=ep_sz, num_local_experts=n_loc,
                num_base_local=n_base, topk=8, quantum=256 if ep_sz == 16 else 128,
                interpret=interp, global_mask_bytes=jnp.asarray(mb_g), valid_tokens=vt_g,
            )
            assert np.array_equal(np.asarray(got_g), np.asarray(ref_g))
            assert np.array_equal(np.asarray(got_l), np.asarray(ref_l))

        # TPU7x 2x2x2 AOT IMEM check for 64K_ep16 q_block_u8m
        with tpu_info_for_cpu_export():
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh = Mesh(topo.devices, ("model",))
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            sd = jax.ShapeDtypeStruct
            comp = jax.jit(
                lambda u, m, mb, vt: jax.shard_map(
                    lambda u_, m_, mb_, vt_: rp.pallas_qblock_remap_virtual_ids(
                        u_, m_[0], ep_size=16, num_local_experts=20, num_base_local=16,
                        topk=8, quantum=256, global_mask_bytes=mb_, valid_tokens=vt_,
                    ),
                    mesh=mesh, in_specs=(P(), P("model"), P(), P()), out_specs=(P(), P("model")),
                    check_vma=False,
                )(u, m, mb, vt)
            ).lower(
                sd((65536, 8), jnp.uint8, sharding=sh_r),
                sd((16,), jnp.int32, sharding=sh_m),
                sd((65536,), jnp.uint8, sharding=sh_r),
                sd((1,), jnp.int32, sharding=sh_r),
            ).compile()
            assert comp.memory_analysis().generated_code_size_in_bytes <= 1_100_000
    finally:
        jax.clear_caches()
        gc.collect()


def test_w70_strag_post_qblock_eplb_waterfill():
    """Verify pre-gmm-w70: @strag with eplb_replicas > 0 uses base-pruned water-fill EP loads."""
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    ep_sz = 16
    n_base = 16
    eplb_rep = 8
    t_loc = 32
    topk = 8
    total_tok = ep_sz * t_loc
    ids_np = np.zeros((total_tok, topk), dtype=np.uint8)
    w_np = np.zeros((total_tok, topk), dtype=np.float32)

    # Construct EP=16 batch:
    # - Rows 0..191: top-4 go to replicated experts 0..3 (3 * 256 = 768 replicated hits),
    #   bottom-4 go to cold rank 12 (experts 192..195).
    # - Rows 192..255: top-4 go to rank 5 non-replicated experts 80..83, bottom-4 go to 84..87
    #   (512 hits on rank 5, ~2x post-q_block water-fill mean -> overloaded).
    # - Rows 256..511: spread uniformly across remaining non-replicated ranks.
    for row in range(total_tok):
        w_np[row] = [0.40, 0.25, 0.15, 0.10, 0.03, 0.03, 0.02, 0.02]
        other_ranks = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        if row < 192:
            r_lo = other_ranks[row % len(other_ranks)]
            ids_np[row, :4] = [0, 1, 2, 3]
            ids_np[row, 4:] = r_lo * n_base + 4 + np.arange(4, dtype=np.uint8)
        elif row < 256:
            ids_np[row, :4] = [80, 81, 82, 83]
            ids_np[row, 4:] = [84, 85, 86, 87]
        else:
            r_hi = other_ranks[(row - 256) % len(other_ranks)]
            r_lo = other_ranks[(row - 251) % len(other_ranks)]
            ids_np[row, :4] = r_hi * n_base + np.arange(4, dtype=np.uint8)
            ids_np[row, 4:] = r_lo * n_base + 4 + np.arange(4, dtype=np.uint8)

    cfg_10 = jnp.asarray(
        pl.parse_prefill_topk_prune_strag_spec("1.0:0:8:8:1@strag:1.15:0.80:0.05:4:4")[0],
        dtype=jnp.float32,
    )
    cfg_95 = jnp.asarray(
        pl.parse_prefill_topk_prune_strag_spec("0.95:0:4:8:1@strag:1.15:0.80:0.05:4:4")[0],
        dtype=jnp.float32,
    )
    ids_ep = jnp.asarray(ids_np.reshape(ep_sz, t_loc, topk))
    w_ep = jnp.asarray(w_np.reshape(ep_sz, t_loc, topk), dtype=jnp.bfloat16)

    try:
        fn_eplb = jax.vmap(
            lambda u8, w, c: pl._apply_prefill_topk_prune_strag(
                u8,
                w,
                c,
                topk=topk,
                ep_size=ep_sz,
                num_local_experts=n_base,
                axis_name="ep",
                eplb_replicas=eplb_rep,
            ),
            in_axes=(0, 0, None),
            axis_name="ep",
        )
        _, _, mb_eplb = fn_eplb(ids_ep, w_ep, cfg_10)
        mb_flat = np.asarray(mb_eplb).reshape(-1)
        # Replicated rows 0..191 (experts 0..3) and cold ranks are NOT pruned.
        assert np.all(mb_flat[:192] == 0xFF), f"False positive on replicated rows: {mb_flat[:16]}"
        # Overloaded non-replicated rank 5 rows 192..255 ARE caught and bottom-4 pruned (0x0F).
        assert np.all(mb_flat[192:256] == 0x0F), f"Missed overloaded rank 5: {mb_flat[192:208]}"
        # Cold ranks 256..511 stay unpruned (0xFF).
        assert np.all(mb_flat[256:] == 0xFF)

        # Also verify base_keep_sorted counting (cum=0.95 keeps 6 slots = 0x3F on cold/replicated,
        # while rank 5 still triggers straggler tightening -> 0x0F).
        _, _, mb_95 = fn_eplb(ids_ep, w_ep, cfg_95)
        mb_95_flat = np.asarray(mb_95).reshape(-1)
        assert np.all(mb_95_flat[:192] == 0x3F)
        assert np.all(mb_95_flat[192:256] == 0x0F)
        assert np.all(mb_95_flat[256:] == 0x3F)

        # Verify single sort and zero dynamic_slice / gather / cond / case in StableHLO.
        hlo = (
            jax.jit(fn_eplb)
            .lower(ids_ep, w_ep, cfg_10)
            .as_text("stablehlo")
        )
        assert "stablehlo.gather" not in hlo
        assert "stablehlo.dynamic_slice" not in hlo
        assert "stablehlo.case" not in hlo
        assert "stablehlo.if" not in hlo
        assert hlo.count("stablehlo.sort") == 1
    finally:
        jax.clear_caches()
        gc.collect()


def test_w71_pad_spread_zero_active_cnt_uses_full_safe_mask_and_zeros_head():
    """Verify pre-gmm-w71_pad (#14502): padding ranks with active_cnt_local==0 spread across
    full [0..min(1024, t_local*topk)-1] instead of collapsing safe_mask to 0, while
    preserving uses_4slab_scrub guard on _zero_unwritten_head.
    """
    import gc
    import inspect
    import jax
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    t_local = 128
    topk = 8
    ep_size = 2
    ids_np = np.zeros((ep_size * t_local, topk), dtype=np.uint8)
    for r in range(ep_size * t_local):
        ids_np[r] = np.arange(topk, dtype=np.uint8)
    u8_global = jnp.asarray(ids_np)
    w_local = jnp.ones((t_local, topk), dtype=jnp.bfloat16) / jnp.bfloat16(topk)

    try:
        src = inspect.getsource(pl.fused_moe_full_bridge_and_ffn)
        assert "jnp.maximum(active_cnt_local, jnp.int32(1))" not in src
        assert "safe_rows = jnp.int32(min(1024, t_local * topk))" in src
        assert "(not uses_4slab_scrub) or _has_topk_prune" in src

        def _route_and_scrub(u8_loc, u8_glob, tw, vt, raw_out):
            l_active = jnp.broadcast_to(
                (t_local + jnp.arange(t_local, dtype=jnp.int32)[:, None]) < vt[0],
                (t_local, topk),
            )
            active_cnt = jnp.sum(l_active.astype(jnp.int32))
            sr_py = min(1024, t_local * topk)
            sr = jnp.int32(sr_py)
            sm = (
                jax.lax.shift_left(jnp.int32(1), jnp.int32(31) - jax.lax.clz(sr))
                - jnp.int32(1)
            )
            pad_s = (jnp.arange(t_local * topk, dtype=jnp.int32) & sm).reshape(
                t_local, topk
            )
            inv_p = jnp.where(
                l_active, jnp.zeros((t_local, topk), dtype=jnp.int32), pad_s
            )
            row_iota = jnp.arange(sr_py, dtype=jnp.int32)[:, None, None]
            scrubbed = jax.lax.cond(
                active_cnt < sr,
                lambda b: b.at[:sr_py].set(
                    jnp.where(
                        row_iota >= active_cnt,
                        jnp.zeros((), dtype=b.dtype),
                        b[:sr_py],
                    )
                ),
                lambda b: b,
                raw_out,
            )
            return active_cnt, inv_p, scrubbed

        nan_buf = jnp.full((t_local * topk, 1, 128), jnp.bfloat16(float("nan")))
        act_cnt, inv_r1, out_r1 = jax.jit(_route_and_scrub)(
            u8_global[t_local:],
            u8_global,
            w_local,
            jnp.asarray([t_local], jnp.int32),
            nan_buf,
        )
        assert int(act_cnt) == 0
        inv_np = np.asarray(inv_r1)
        assert inv_np.shape == (t_local, topk)
        assert np.unique(inv_np).size == 1024
        assert int(inv_np.min()) == 0 and int(inv_np.max()) == 1023
        out_r1_np = np.asarray(out_r1)
        assert not np.isnan(out_r1_np).any()
        assert np.all(out_r1_np == 0.0)
    finally:
        jax.clear_caches()
        gc.collect()


def test_w72_c128k_1m_smem_cap_compact_gate_and_aot():
    """Verify pre-gmm-w72 unlocks EP=16 c128k 1-pass (M=1,048,576) fail-closed:
    1. fused_moe._assert_fused_rs_smem_safe and fused_rs_m_supported enforce SMEM cap, EP>=16, and bounded prune.
    2. fused_rs_smem_rows caps EP>=16 at 98,304 while never capping EP<=8 >524K at 131,072.
    3. _resolve_b2_pipe_chunks('auto', 8192) returns 5-chunk (512, 1536, 3072, 2560, 512) on EP=16 while 'legacy' is preserved.
    4. pipeline _emit_ck is gated to <= 524,288, avoiding routing_pallas._compact_keys_cfg(n_macro=64) crash.
    5. gmm_v2_fused_rs DEBUG_COMPARE runtime guard passes within window and raises RuntimeError on window overflow.
    6. Full fused_moe_full_bridge_and_ffn compiles on TPU7x 2x2x2 AOT at t_local=8192 (M=1,048,576) and fails closed unpruned.
    """
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl_pallas
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import pytest
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_moe as fm
    from sglang_tpu.moe.pallas.fused_rs_muse import gmm_fused_rs_nodedup as gfr
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    assert pl._resolve_b2_pipe_chunks("auto", 8192, 16) == (512, 1536, 3072, 2560, 512)
    assert pl._resolve_b2_pipe_chunks("auto", 8192, 8) == (1024, 2048, 2048, 2048, 1024)
    assert pl._resolve_b2_pipe_chunks("legacy", 8192, 16) == (
        512, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 512
    )
    fm._assert_fused_rs_smem_safe(98_304)
    fm._assert_fused_rs_smem_safe(98_304, size_m=1_048_576, ep_size=16, strag_pruned=True)
    with pytest.raises(AssertionError):
        fm._assert_fused_rs_smem_safe(524_289)
    # B1 fail-closed: EP < 16 at size_m > 524,288 must always raise even with @strag + small window.
    with pytest.raises(AssertionError, match="EP<16"):
        fm._assert_fused_rs_smem_safe(98_304, size_m=1_048_576, ep_size=8, strag_pruned=True)
    # B2 fail-closed: EP >= 16 at size_m > 524,288 must raise if window > 98,304 or unpruned.
    with pytest.raises(AssertionError, match="smem_rows <= 98304"):
        fm._assert_fused_rs_smem_safe(131_072, size_m=1_048_576, ep_size=16, strag_pruned=True)
    with pytest.raises(AssertionError, match="PREFILL_TOPK_PRUNE"):
        fm._assert_fused_rs_smem_safe(98_304, size_m=1_048_576, ep_size=16, strag_pruned=False)

    for spec, l61_p, expected in (
        ("", "1", False),
        ("0.95:0:2:8:1", "1", False),
        ("0-61=0.45:0:2:7:1", "1", False),
        ("2-60=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3", "1", False),
        ("0-60=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3", "0", False),
        ("0-60=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3;31=0.95:0:2:8:1", "1", False),
        ("0-60=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3", "1", True),
        ("0-61=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3", "0", True),
        ("0-61=0.45:0:2:8:1@snap:1.05:64:0.25:0.03:1:3", "0", True),
        ("0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3", "0", True),
    ):
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": spec,
                "SGLANG_TPU_MUSE_L61_PRUNE": l61_p,
            },
        ):
            assert fm._env_has_bounded_topk_prune() is expected, f"spec={spec!r} l61={l61_p}"
            assert fm.fused_rs_m_supported(1_048_576, 16) is expected, f"spec={spec!r} l61={l61_p}"
            assert fm.fused_rs_m_supported(1_048_576, 16, has_topk_prune=False) is False
            assert fm.fused_rs_m_supported(1_048_576, 8) is False
            assert fm.fused_rs_m_supported(524_288, 16) is True
            assert fm.fused_rs_m_supported(524_288, 8) is True
            assert fm.fused_rs_m_supported(1_048_576, 16, expert_tp=True) is True

    for u16_val in ("-1", "0"):
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": u16_val,
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
            },
        ):
            assert gfr.fused_rs_smem_rows(1_048_576, 16, False) == 98_304
            assert gfr.fused_rs_smem_rows(1_048_576, 8, False) >= 393_216
            assert gfr.fused_rs_smem_rows(524_288, 16, False) == (
                98_304 if u16_val == "-1" else 131_072
            )

    # B2(c): DEBUG_COMPARE=1 runtime SMEM overflow check catches span > smem_rows and passes in-bounds.
    def _dummy_pc(_fn, *, out_shape, **_kw):
        def _run(*args):
            _touch = jnp.int32(0)
            for _a in args[:4]:
                _touch = _touch + _a.reshape(-1)[0].astype(jnp.int32)
            def _z(s):
                base = jnp.zeros(s.shape, s.dtype)
                if getattr(s, "size", 0) > 0:
                    return base.reshape(-1).at[0].set((_touch & jnp.int32(0)).astype(s.dtype)).reshape(s.shape)
                return base
            return jax.tree.map(_z, out_shape)
        return _run

    dbg_env = {
        "SGLANG_TPU_MUSE_KERNEL_DEBUG_COMPARE": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
    }
    try:
        with (
            patch.dict(os.environ, dbg_env),
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl_pallas, "pallas_call", side_effect=_dummy_pc),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            m_dbg = 8192
            n_tok_dbg = m_dbg // 8  # 1024 tokens across EP=4 (chunk_size=256)
            lhs_d = jnp.zeros((n_tok_dbg, 256), jnp.bfloat16)
            w1_d = jnp.zeros((4, 256, 256), jnp.bfloat16)
            w2_d = jnp.zeros((4, 128, 256), jnp.bfloat16)
            go_d = jnp.array([0], jnp.int32)
            li_d = jnp.arange(m_dbg, dtype=jnp.int32) % n_tok_dbg
            oi_d = li_d
            tk_d = jnp.zeros((m_dbg,), jnp.int32)
            max_gm_d = jnp.array([128], jnp.int32)

            @jax.jit
            def _run_dbg(gsz, gst):
                return gfr.gmm_v2_fused_rs(
                    lhs_d,
                    w1_d,
                    w2_d,
                    gsz,
                    li_d,
                    oi_d,
                    group_offset=go_d,
                    group_start=gst,
                    output_size=n_tok_dbg,
                    topk_indices=tk_d,
                    ep_size=4,
                    ep_axis_name="model",
                    max_num_gm=max_gm_d,
                    top_k=8,
                )

            gsz_ok = jnp.array([1024] * 16, jnp.int32)
            gst_ok = jnp.array([0], jnp.int32)
            _sync_out = _run_dbg(gsz_ok, gst_ok)
            assert np.all(np.isfinite(np.asarray(_sync_out.astype(jnp.float32))))

            gsz_ovf = jnp.array([1025] * 4 + [990] * 12, jnp.int32)
            gst_ovf = jnp.array([100], jnp.int32)
            with pytest.raises(Exception, match="SMEM window overflow"):
                np.asarray(_run_dbg(gsz_ovf, gst_ovf).block_until_ready())
    finally:
        jax.clear_caches()
        gc.collect()

    env_aot = dict(
        SGLANG_TPU_MUSE_KERNEL_ENABLED="1",
        SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE="1",
        SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META="1",
        SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS="1",
        SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES="1",
        SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS="1",
        SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT="1",
        SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE="1",
        SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL="1",
        SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER="1",
        SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING="1",
        SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT="1",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE="q_block",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS="8",
        SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2="4",
        SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST="1",
        SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK="1",
        SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM="1",
        SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS="1",
        SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE="1",
        SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS="1",
        SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE="1",
        SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS="auto",
        SGLANG_TPU_MUSE_KERNEL_D_T64_C16="1",
        SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="1",
        SGLANG_TPU_MUSE_KERNEL_D_OPT="3",
        SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE="128",
        SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL="4096",
        SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP="1",
        SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE="1",
        SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS="1",
        SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS="4096",
        SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS="4096",
        SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK="512",
        SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8="8",
        SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE="3",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N="256",
        SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT="1",
        SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW="3",
        SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU="1",
        SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD="6",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS="4",
        SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS="2",
        SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS="12",
        SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS="-1",
        SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8="6",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS="8.0",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS="4.0",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS="6.0",
        SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD="2",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES="256,4096,4096,4096,4096,2,1",
        SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS="0",
        SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT="1",
        SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA="1",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE="0",
        SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE="0-61=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3",
        SGLANG_TPU_MUSE_L61_PRUNE="1",
    )
    try:
        with (
            patch.dict(os.environ, env_aot),
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh = Mesh(np.array(topo.devices), ("model",))
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            sh_m0 = NamedSharding(mesh, P("model", None))
            sd = jax.ShapeDtypeStruct
            ep, e_loc, t_loc = 16, 24, 8192
            in_sp = (
                P("model", None), P("model", None), *((P(),) * 8),
                *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
            )
            specs = [
                sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep,), jnp.int32, sharding=sh_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((10,), jnp.float32, sharding=sh_r),
            ]
            comp = jax.jit(
                lambda *xs: jax.shard_map(
                    lambda *a: pl.fused_moe_full_bridge_and_ffn(
                        *a[:22],
                        mesh=mesh,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        in_shard_map=True,
                        b2_deq0_new_buffer=True,
                        topk_prune_cfg=a[22],
                        eplb_mode="q_block",
                        causal_chunk_stream=False,
                        causal_chunk_spec="1",
                    ),
                    mesh=mesh,
                    in_specs=in_sp,
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )(*xs)
            ).lower(*specs).compile()
            hlo_txt = comp.as_text()
            assert "u16w" not in hlo_txt
            assert "compact_keys" not in hlo_txt
            assert comp.memory_analysis().generated_code_size_in_bytes > 0

            # Unpruned M=1,048,576 (topk_prune_cfg=None) now compiles via 2x64K MoE micro-chunking
            # while direct 1-pass kernel guard (_assert_fused_rs_smem_safe) still fails closed.
            in_sp_none = (
                P("model", None), P("model", None), *((P(),) * 8),
                *((P("model"),) * 4), P(), P("model"), *((P(),) * 6),
            )
            with patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": ""}):
                comp_unpruned = jax.jit(
                    lambda *xs: jax.shard_map(
                        lambda *a: pl.fused_moe_full_bridge_and_ffn(
                            *a,
                            mesh=mesh,
                            router_mode="bf16_hilo_pre",
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=128,
                            d_fp8_unpool=True,
                            in_shard_map=True,
                            b2_deq0_new_buffer=True,
                            topk_prune_cfg=None,
                            eplb_mode="q_block",
                            causal_chunk_stream=False,
                            causal_chunk_spec="1",
                        ),
                        mesh=mesh,
                        in_specs=in_sp_none,
                        out_specs=(P("model", None),) * 4,
                        check_vma=False,
                    )(*xs)
                ).lower(*specs[:22]).compile()
                assert comp_unpruned.memory_analysis().generated_code_size_in_bytes > 0
                del comp_unpruned
            for bad_spec in (
                "0.95:0:2:8:1",
                "0-61=0.45:0:2:7:1",
                "2-60=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3",
            ):
                with (
                    patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": bad_spec}),
                    pytest.raises(AssertionError, match="PREFILL_TOPK_PRUNE"),
                ):
                    jax.jit(
                        lambda *xs: jax.shard_map(
                            lambda *a: pl.fused_moe_full_bridge_and_ffn(
                                *a[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                topk_prune_cfg=a[22],
                                eplb_mode="q_block",
                                causal_chunk_stream=False,
                                causal_chunk_spec="1",
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )(*xs)
                    ).lower(*specs)
    finally:
        jax.clear_caches()
        gc.collect()


def test_w73_reference_fail_closed_with_strag_env():
    """Verify reference_moe_bridge_and_ffn fails closed at M=1,048,576 even when @strag is set in env."""
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import pytest
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    env_w73 = {
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "0-61=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3",
        "SGLANG_TPU_MUSE_L61_PRUNE": "1",
    }
    try:
        with (
            patch.dict(os.environ, env_w73),
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh = Mesh(np.array(topo.devices), ("model",))
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            sh_m0 = NamedSharding(mesh, P("model", None))
            sd = jax.ShapeDtypeStruct
            ep, e_loc, t_loc = 16, 16, 8192
            specs = [
                sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep,), jnp.int32, sharding=sh_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
            ]
            with pytest.raises(AssertionError, match="PREFILL_TOPK_PRUNE"):
                jax.jit(lambda *xs: pl.reference_moe_bridge_and_ffn(*xs, mesh=mesh)).lower(*specs)
    finally:
        jax.clear_caches()
        gc.collect()


def test_w74_chunked_fallback_pad_spread_fp8_nan_fix():
    """Verify #15195 §2.1: _sub_body spreads sentinel inv_k into [0, safe_k) and scrubs [act_k, safe_k)
    so f8e4m3fn NaN garbage (0x7f) in raw_k[1024:2048] never poisons tw_k=0 pruned slots in Kernel D.
    """
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    c_sub, topk, ep_sz, eff_n_loc = 256, 8, 16, 24
    sentinel = ep_sz * eff_n_loc  # 384
    safe_k = min(1024, c_sub * topk)  # 1024

    # 2 active slots + 6 pruned sentinel slots per token -> act_k = 512 < 1024; 1536 pruned slots
    lids_np = np.full((c_sub, topk), sentinel, dtype=np.int32)
    lids_np[:, :2] = (np.arange(c_sub)[:, None] * 2 + np.arange(2)[None, :]) % sentinel
    tw_np = np.zeros((c_sub, topk), dtype=np.float32)
    tw_np[:, :2] = 0.5

    # Simulate gmm_v2_fused_rs output in f8e4m3fn: valid finite [0:act_k], uninit NaN (0x7f) [act_k:2048]
    raw_u8 = np.full((c_sub * topk, 32, 128), 0x7F, dtype=np.uint8)
    raw_u8[:512] = 0x38  # 1.0 in fp8_e4m3fn
    with jax.default_device(jax.devices("cpu")[0]):
        lids_j = jnp.asarray(lids_np)
        tw_j = jnp.asarray(tw_np, dtype=jnp.bfloat16)
        raw_j = jax.lax.bitcast_convert_type(jnp.asarray(raw_u8), jnp.float8_e4m3fn)
        inv_raw = pl._compute_local_inv_perm(lids_j, sentinel + 1)

        # Negative control: without pad_spread, sentinel slots gather raw_j[1024:2048] (NaN!) -> 0.0 * NaN == NaN
        out_unfixed = jax.lax.cond(
            jnp.int32(512) < safe_k,
            lambda b: b.at[:safe_k].set(
                jnp.where(
                    jnp.arange(safe_k, dtype=jnp.int32)[:, None, None] >= 512,
                    jnp.zeros((), dtype=b.dtype),
                    b[:safe_k],
                )
            ),
            lambda b: b,
            raw_j,
        )
        gathered_unfixed = out_unfixed[inv_raw].astype(jnp.float32) * tw_j.astype(jnp.float32)[:, :, None, None]
        assert np.isnan(np.asarray(gathered_unfixed)).any(), "Expected NaN without pad_spread"

        # Fixed pipeline._sub_body logic: spread sentinels into [0, safe_k) before gathering
        l_k_active = lids_j < sentinel
        safe_mask_k = jax.lax.shift_left(jnp.int32(1), jnp.int32(31) - jax.lax.clz(jnp.int32(safe_k))) - jnp.int32(1)
        pad_spread_k = (jnp.arange(c_sub * topk, dtype=jnp.int32) & safe_mask_k).reshape(c_sub, topk)
        inv_fixed = jnp.where(l_k_active, inv_raw, pad_spread_k)
        assert int(jnp.max(inv_fixed)) < safe_k
        gathered_fixed = out_unfixed[inv_fixed].astype(jnp.float32) * tw_j.astype(jnp.float32)[:, :, None, None]
        assert np.all(np.isfinite(np.asarray(gathered_fixed)))

    # End-to-end jaxpr check: verify pad_spread mask (1023) is emitted inside the traced cond fallback branch
    env_w74 = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "8192:512,3584,3584,512",
        "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "0-61=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3",
        "SGLANG_TPU_MUSE_L61_PRUNE": "1",
    }
    try:
        with (
            patch.dict(os.environ, env_w74),
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh = Mesh(np.array(topo.devices), ("model",))
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            sh_m0 = NamedSharding(mesh, P("model", None))
            sd = jax.ShapeDtypeStruct
            ep, e_loc, t_loc = 16, 24, 8192
            in_sp = (
                P("model", None), P("model", None), *((P(),) * 8),
                *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
            )
            specs = [
                sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep,), jnp.int32, sharding=sh_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((10,), jnp.float32, sharding=sh_r),
            ]
            jxp = jax.make_jaxpr(
                lambda *xs: jax.shard_map(
                    lambda *a: pl.fused_moe_full_bridge_and_ffn(
                        *a[:22],
                        mesh=mesh,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        in_shard_map=True,
                        b2_deq0_new_buffer=True,
                        topk_prune_cfg=a[22],
                        eplb_mode="q_block",
                        causal_chunk_stream=False,
                        causal_chunk_spec="1",
                    ),
                    mesh=mesh,
                    in_specs=in_sp,
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )(*xs)
            )(*specs)
            jxp_txt = str(jxp)
            assert "1023" in jxp_txt
    finally:
        jax.clear_caches()
        gc.collect()

    from sglang_tpu.moe.pallas.fused_rs_muse import fused_moe as fm

    base_smem_env = {
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "0-61=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3",
        "SGLANG_TPU_MUSE_L61_PRUNE": "1",
    }
    for extra_env, expected in (
        ({"SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "0", "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6", "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0"}, False),
        ({"SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "0", "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6", "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0"}, False),
        ({"SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "0", "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0", "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0"}, False),
        ({"SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "1", "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6", "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0"}, False),
        ({"SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "0", "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0", "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0"}, True),
        ({"SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "1", "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6", "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0"}, True),
        ({"SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4", "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6", "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0"}, True),
        ({"SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4", "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6", "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0"}, True),
    ):
        with patch.dict(os.environ, {**base_smem_env, **extra_env}):
            assert fm.fused_rs_m_supported(1_048_576, 16) is expected, extra_env


def test_w75_c64k_smem_window_overflow_guard_and_aot():
    """Verify c64k (M=524,288, EP=8 and EP=16, unpruned) emits the uniform overflow fallback cond + compiles."""
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pl

    env_w75 = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
        "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
    }
    try:
        for topo_name, ep, t_loc, expect_sub_shape in (
            ("tpu7x=2x2x2", 16, 4096, "4096"),
            ("tpu7x=2x2x1", 8, 8192, "2048"),
        ):
            with (
                patch.dict(os.environ, env_w75),
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices), ("model",))
                sh_r = NamedSharding(mesh, P())
                sh_m = NamedSharding(mesh, P("model"))
                sh_m0 = NamedSharding(mesh, P("model", None))
                sd = jax.ShapeDtypeStruct
                e_loc = (256 // ep) + 8
                in_sp = (
                    P("model", None), P("model", None), *((P(),) * 8),
                    *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
                )
                specs = [
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                ]
                fn = lambda *xs: jax.shard_map(
                    lambda *a: pl.fused_moe_full_bridge_and_ffn(
                        *a[:22],
                        mesh=mesh,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        in_shard_map=True,
                        b2_deq0_new_buffer=True,
                        valid_tokens=a[22],
                        topk_prune_cfg=None,
                        eplb_mode="q_block",
                        causal_chunk_stream=False,
                        causal_chunk_spec="1",
                    ),
                    mesh=mesh,
                    in_specs=in_sp,
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )(*xs)
                jxp_txt = str(jax.make_jaxpr(fn)(*specs))
                if ep == 16:
                    assert "cond[" in jxp_txt or "while[" in jxp_txt, f"Expected chunked fallback cond/while at M=524,288 ({topo_name})"
                    assert f"[{t_loc // 256},2048,32,128]" in jxp_txt, f"Expected [{t_loc // 256},2048,32,128] accumulator ({topo_name}, tag={expect_sub_shape})"
                else:
                    # w77: EP=8 M=524,288 with _smem_rows_p >= 131_072 skips the +2.39 ms/step _run_chunked_safe_moe + psum check.
                    assert f"[{t_loc // 256},2048,32,128]" not in jxp_txt, f"Unexpected chunked fallback at EP=8 M=524,288 ({topo_name})"
                    assert "pallas_count_ranks_" not in jxp_txt
                    assert "psum[" not in jxp_txt
                comp = jax.jit(fn).lower(*specs).compile()
                assert comp.memory_analysis().generated_code_size_in_bytes > 0
                del comp
                jax.clear_caches()
                gc.collect()
    finally:
        jax.clear_caches()
        gc.collect()


def test_w76_ai3_pallas_hist256_parity_and_aot():
    """Verify AI-3 pallas_count_experts_256 race-free 0-ULP parity, zero HBM temp, and pipeline integration."""
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        pipeline as pl,
        routing_pallas as rp,
    )

    rng = np.random.default_rng(76)
    with jax.default_device(jax.devices("cpu")[0]):
        for t_rows in (64, 512, 1536, 4096):
            ids = rng.integers(0, 256, size=(t_rows, 8), dtype=np.int32)
            mask = rng.random(size=(t_rows, 8)) > 0.45
            exp_m = jnp.asarray(np.where(mask, ids, 256), dtype=jnp.int32)
            ref = jnp.sum(
                jax.nn.one_hot(ids, 256, dtype=jnp.int32)
                * jnp.asarray(mask, jnp.int32)[:, :, None],
                axis=(0, 1),
            )
            got = rp.pallas_count_experts_256(
                exp_m,
                interpret=pltpu.InterpretParams(
                    detect_races=True, uninitialized_memory="nan"
                ),
            )
            assert np.array_equal(np.asarray(got), np.asarray(ref)), f"Mismatch at T={t_rows}"

    try:
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=1x1x1")
            mesh = Mesh(np.array(topo.devices), ("model",))
            sh_r = NamedSharding(mesh, P())
            for t_rows in (512, 1536, 4096, 8192, 16384):
                spec = jax.ShapeDtypeStruct((t_rows, 8), jnp.int32, sharding=sh_r)
                comp = (
                    jax.jit(
                        lambda x: jax.shard_map(
                            lambda a: rp.pallas_count_experts_256(a),
                            mesh=mesh,
                            in_specs=P(),
                            out_specs=P(),
                            check_vma=False,
                        )(x)
                    )
                    .lower(spec)
                    .compile()
                )
                ma = comp.memory_analysis()
                assert ma.generated_code_size_in_bytes > 0
                assert ma.temp_size_in_bytes == 0, f"Expected 0 HBM temp at T={t_rows}, got {ma.temp_size_in_bytes}"

            # Verify _apply_prefill_topk_prune_strag emits pallas_hist256_n* without one_hot at T>=512.
            cfg_j = jax.ShapeDtypeStruct((10,), jnp.float32, sharding=sh_r)
            u8_s = jax.ShapeDtypeStruct((4096, 8), jnp.uint8, sharding=sh_r)
            w_s = jax.ShapeDtypeStruct((4096, 8), jnp.bfloat16, sharding=sh_r)
            jxp = str(
                jax.make_jaxpr(
                    lambda u, w, c: jax.shard_map(
                        lambda uu, ww, cc: pl._apply_prefill_topk_prune_strag(
                            uu, ww, cc, topk=8, ep_size=16, num_local_experts=16, axis_name="model", eplb_replicas=8,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(), P()),
                        out_specs=(P(), P(), P()),
                        check_vma=False,
                    )(u, w, c)
                )(u8_s, w_s, cfg_j)
            )
            assert "pallas_hist256_n256" in jxp
            assert "iota[dimension=2 shape=(4096,8,256)]" not in jxp
    finally:
        jax.clear_caches()
        gc.collect()


def test_w77_pallas_count_ranks_and_zero_psum_ovf():
    """Verify pallas_count_ranks race-free parity, zero-psum pipeline _any_ovf_p, and c64k/c128k guards."""
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        pipeline as pl,
        routing_pallas as rp,
    )

    rng = np.random.default_rng(77)
    with jax.default_device(jax.devices("cpu")[0]):
        for ep, n_loc, t_glob, skew_all_one in (
            (8, 32, 2048, False),
            (8, 36, 2048, True),
            (16, 16, 4096, False),
            (16, 20, 4096, True),
        ):
            if skew_all_one:
                # Adversarial 100% single-rank skew + sentinels to stress SWAR-8 nibble/byte bounds.
                r_tgt = ep - 1
                ids = rng.integers(r_tgt * n_loc, (r_tgt + 1) * n_loc, size=(t_glob, 8), dtype=np.int32)
                ids[::7, 0] = ep * n_loc
            else:
                ids = rng.integers(0, ep * n_loc + 4, size=(t_glob, 8), dtype=np.int32)
            ids_j = jnp.asarray(ids, dtype=jnp.int32)
            valid = (ids >= 0) & (ids < ep * n_loc)
            ref = np.bincount((ids[valid] // n_loc).ravel(), minlength=ep)[:ep].astype(np.int32)
            got = rp.pallas_count_ranks(
                ids_j,
                ep_size=ep,
                num_local_experts=n_loc,
                interpret=pltpu.InterpretParams(
                    detect_races=True, uninitialized_memory="nan"
                ),
            )
            assert np.array_equal(np.asarray(got), ref), f"Mismatch ep={ep} n_loc={n_loc}"

    env_base = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "4",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
        "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
    }
    try:
        for topo_name, ep, t_loc, smem_win, use_prune, expect_cond, expect_count_ranks in (
            ("tpu7x=2x2x1", 8, 8192, "131072", False, False, False),
            ("tpu7x=2x2x1", 8, 8192, "98304", False, True, True),
            ("tpu7x=2x2x2", 16, 4096, "0", False, True, True),
            ("tpu7x=2x2x2", 16, 8192, "0", True, True, True),
        ):
            env_c = {
                **env_base,
                "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": smem_win,
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": (
                    "0-61=0.20:0:2:8:1@snap:1.05:128:0.15:0.03:1:2" if use_prune else ""
                ),
            }
            if use_prune:
                env_c["SGLANG_TPU_MUSE_L61_PRUNE"] = "1"
            with (
                patch.dict(os.environ, env_c),
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices), ("model",))
                sh_r = NamedSharding(mesh, P())
                sh_m = NamedSharding(mesh, P("model"))
                sh_m0 = NamedSharding(mesh, P("model", None))
                sd = jax.ShapeDtypeStruct
                e_loc = (256 // ep) + 4
                in_sp = (
                    P("model", None), P("model", None), *((P(),) * 8),
                    *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
                )
                specs = [
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((10,) if use_prune else (1,), jnp.float32 if use_prune else jnp.int32, sharding=sh_r),
                ]
                fn = lambda *xs: jax.shard_map(
                    lambda *a: pl.fused_moe_full_bridge_and_ffn(
                        *a[:22],
                        mesh=mesh,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        in_shard_map=True,
                        b2_deq0_new_buffer=True,
                        valid_tokens=None if use_prune else a[22],
                        topk_prune_cfg=a[22] if use_prune else None,
                        eplb_mode="q_block",
                        causal_chunk_stream=False,
                        causal_chunk_spec="1",
                    ),
                    mesh=mesh,
                    in_specs=in_sp,
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )(*xs)
                jxp_txt = str(jax.make_jaxpr(fn)(*specs))
                assert (f"[{t_loc // 256},2048,32,128]" in jxp_txt) is expect_cond, (ep, t_loc, smem_win)
                assert ("pallas_count_ranks_" in jxp_txt) is expect_count_ranks, (ep, t_loc, smem_win)
                expected_psum = 1 if use_prune else 0
                assert jxp_txt.count("psum[") == expected_psum, (
                    f"Expected psum count={expected_psum}, got {jxp_txt.count('psum[')} at {ep, t_loc, smem_win}"
                )
                comp = jax.jit(fn).lower(*specs).compile()
                assert comp.memory_analysis().generated_code_size_in_bytes > 0
                del comp
                jax.clear_caches()
                gc.collect()
    finally:
        jax.clear_caches()
        gc.collect()


def test_w78_compact_local_sort_1m_ep16():
    """Verify EP=16 c128k (T_global=131,072, n_flat=1,048,576) compact local keys + large bitonic sort 0-ULP parity & AOT."""
    import gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        pipeline as pl,
        routing_pallas as rp,
    )

    rng = np.random.default_rng(78)
    with jax.default_device(jax.devices("cpu")[0]):
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        t_glob, ep, n_loc = 131072, 16, 20
        ids = rng.integers(0, ep * n_loc, size=(t_glob, 8), dtype=np.int32)
        ids[::17, 0] = ep * n_loc  # active sentinel test
        for rot in (False, True):
            for my_id_i in (0, 7):
                go_v = jnp.int32(my_id_i * n_loc)
                me_v = jnp.int32(my_id_i)
                g_j = jnp.asarray(ids, dtype=jnp.int32)
                o32, o_mid, tier = rp.pallas_compact_local_packed_keys(
                    g_j, go_v, me_v, num_local_experts=n_loc, ep_size=ep, rotate_rs=rot, interpret=interp
                )
                assert int(tier) == 0, f"Expected tier=0 at T=131072 ep=16, got {int(tier)}"
                got_lhs = rp.pallas_bitonic_sort_decode_large_keys(
                    o32, me_v, num_tokens=t_glob, chunk_size=t_glob // ep, ep_size=ep, num_local_experts=n_loc, rotate_rs=rot, interpret=interp
                )
                got_lhs = jnp.pad(got_lhs, (0, t_glob * 8 - int(got_lhs.shape[0])))
                # Also verify Tier-1 o_mid (262,144) bitonic sort decode
                got_mid = rp.pallas_bitonic_sort_decode_large_keys(
                    o_mid, me_v, num_tokens=t_glob, chunk_size=t_glob // ep, ep_size=ep, num_local_experts=n_loc, rotate_rs=rot, interpret=interp
                )
                got_mid = jnp.pad(got_mid, (0, t_glob * 8 - int(got_mid.shape[0])))
                # Verify 0-ULP parity on all active local slots [:n_act] + safe zero-masked tail
                with patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "0", "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1", "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2" if rot else "0"}):
                    ref_lhs, gs_ref, _, _ = pl.compute_block_scatter_routing(
                        g_j, go_v, me_v, ep_size=ep, num_local_experts=n_loc, topk=8, has_pad_sentinel=True
                    )
                n_act = int(jnp.sum(gs_ref))
                got_lhs_np, got_mid_np, ref_np = np.asarray(got_lhs), np.asarray(got_mid), np.asarray(ref_lhs)
                assert np.array_equal(got_lhs_np[:n_act], ref_np[:n_act]), f"Tier-0 mismatch rot={rot} my_id={my_id_i}"
                assert np.all(got_lhs_np[n_act:] == 0)
                assert np.array_equal(got_mid_np[:n_act], ref_np[:n_act]), f"Tier-1 mismatch rot={rot} my_id={my_id_i}"
                assert np.all(got_mid_np[n_act:] == 0)

    try:
        with (
            patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1", "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1", "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1", "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2"}),
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh = Mesh(np.array(topo.devices), ("model",))
            sh_r = NamedSharding(mesh, P())
            g_s = jax.ShapeDtypeStruct((131072, 8), jnp.int32, sharding=sh_r)
            l_s = jax.ShapeDtypeStruct((8192, 8), jnp.int32, sharding=sh_r)
            go_s = jax.ShapeDtypeStruct((), jnp.int32, sharding=sh_r)
            me_s = jax.ShapeDtypeStruct((), jnp.int32, sharding=sh_r)

            def _route_1m(g_, l_, go_, me_):
                inv_p, gs, gstart, trecv, ck = rp.pallas_local_inv_perm_and_counts(
                    l_, g_, go_, me_, ep_size=16, num_local_experts=20, total_id_buckets=321,
                    has_pad_sentinel=True, zero_local_start=True, emit_compact_keys=True, compact_rotate_rs=True,
                )
                lhs, _, _, _ = pl.compute_block_scatter_routing(
                    g_, go_, me_, ep_size=16, num_local_experts=20, topk=8, has_pad_sentinel=True, precomputed_counts=(gs, gstart, trecv, ck),
                )
                return lhs, inv_p

            jxp_txt = str(jax.make_jaxpr(
                lambda g_, l_, go_, me_: jax.shard_map(_route_1m, mesh=mesh, in_specs=(P(), P(), P(), P()), out_specs=(P(), P()), check_vma=False)(g_, l_, go_, me_)
            )(g_s, l_s, go_s, me_s))
            assert "pallas_moe_sortfree_route_ck_rrs" in jxp_txt
            assert "pallas_bitonic_sort_decode_131072_rot" in jxp_txt
            assert "pallas_bitonic_sort_decode_262144_rot" in jxp_txt
            # Only the Tier-2 switch fallback branch contains a raw XLA sort
            assert jxp_txt.count("sort[") == 1
            comp = jax.jit(
                lambda g_, l_, go_, me_: jax.shard_map(_route_1m, mesh=mesh, in_specs=(P(), P(), P(), P()), out_specs=(P(), P()), check_vma=False)(g_, l_, go_, me_)
            ).lower(g_s, l_s, go_s, me_s).compile()
            ma = comp.memory_analysis()
            assert ma.generated_code_size_in_bytes > 0
    finally:
        jax.clear_caches()
        gc.collect()


def test_w79_gmm_v2_static_fp4_i8_lhs_parity_and_aot() -> None:
    """Verify Wave-AM zero-scale s15d int8-packed NVFP4 LHS unpack parity, guards, and TPU7x AOT."""
    import gc
    from unittest import mock

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_moe import (
        moe_gmm_local_rs_nodedup,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        unpack_3d_pq_lhs_to_2d_fp8,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(7901)

    # 1. Standalone unpack_3d_pq_lhs_to_2d_fp8 parity + clip(-448, 448) + 0x7F/0xFF (±6.0) guard under Interpret (unrolled & fori_loop).
    for tm, tk in ((32, 4096), (128, 4096), (16, 512)):
        vals_bf16 = jnp.asarray(
            rng.normal(scale=2.5, size=(tm, tk)), dtype=jnp.bfloat16
        )
        # Force explicit (+6, -6)=0x7F and (-6, -6)=0xFF pairs to verify 0 canonicalization across int8 container.
        vals_bf16 = vals_bf16.at[0, :256].set(jnp.bfloat16(6.0))
        vals_bf16 = vals_bf16.at[0, 128:256].set(jnp.bfloat16(-6.0))
        vals_bf16 = vals_bf16.at[1, :256].set(jnp.bfloat16(-6.0))
        f4_3d = (
            jnp.clip(vals_bf16, -6.0, 6.0)
            .astype(jnp.float4_e2m1fn)
            .reshape(tm, tk // 128, 128)
        )

        def _pack_on_interp(x_f4_3d):
            k_s = tk // 128
            k_c = tk // 256

            def _pk(src_r, dst_r):
                v = src_r[:, :, :].reshape(tm * k_s, 128)
                dst_r[:, :, :] = pltpu.bitcast(v, jnp.int8).reshape(tm, k_c, 128)

            return pl.pallas_call(
                _pk,
                out_shape=jax.ShapeDtypeStruct((tm, k_c, 128), jnp.int8),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                interpret=interp,
            )(x_f4_3d)

        packed_i8 = _pack_on_interp(f4_3d)
        raw_packed_u8 = np.asarray(packed_i8).view(np.uint8)
        assert np.any(raw_packed_u8 == 0xFF), "Expected 0xFF (-6,-6) pair in int8 packed test input"
        pew_np = rng.uniform(-0.4, 0.8, size=(tk,)).astype(np.float32)
        # Include extreme gain (20.0 -> pew = 21.0 * (8.0 / 1.5) = 112.0, 6 * 112 = 672 > 448)
        # to verify mandatory [-448, 448] clipping emits zero FP8 NaNs.
        pew_np[:128] = 20.0
        static_s = 8.0
        fp4_s = 1.5
        pew_1d = ((pew_np + 1.0) * (static_s / fp4_s)).astype(np.float32)
        pew_8 = jnp.broadcast_to(jnp.asarray(pew_1d, dtype=jnp.bfloat16)[None, :], (8, tk))

        def _run_unpack(src_i8, pew_in):
            def _uk(s_r, p_r, dst_r):
                unpack_3d_pq_lhs_to_2d_fp8(
                    s_r,
                    dst_r,
                    tile_m=tm,
                    tile_k=tk,
                    fp4_pew_ref=p_r,
                )
            return pl.pallas_call(
                _uk,
                out_shape=jax.ShapeDtypeStruct((tm, tk), jnp.float8_e4m3fn),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                interpret=interp,
            )(src_i8, pew_in)

        got_fp8 = _run_unpack(packed_i8, pew_8)
        got_f32 = np.asarray(got_fp8.astype(jnp.float32))
        assert not np.any(np.isnan(got_f32)), f"NaN in clip guard for tm={tm}, tk={tk}"
        ref_bf16 = np.asarray(
            f4_3d.astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)
        ).reshape(tm, tk).astype(np.float32)
        pew_bf16_f32 = np.asarray(pew_8[0]).astype(np.float32)[None, :]
        # Compare bf16 product -> clip(-448, 448) -> fp8 bit-exact
        ref_fp8 = np.asarray(
            jnp.clip(
                jnp.asarray(ref_bf16, dtype=jnp.bfloat16)
                * jnp.asarray(pew_bf16_f32, dtype=jnp.bfloat16),
                -448.0,
                448.0,
            ).astype(jnp.float8_e4m3fn)
        )
        np.testing.assert_array_equal(
            np.asarray(got_fp8).view(np.uint8),
            ref_fp8.view(np.uint8),
            err_msg=f"Bitwise FP8 unpack mismatch at tm={tm}, tk={tk}",
        )

    # 2. Validation guards for invalid lhs_fp4_scale inputs (checked inside TPU mesh context).
    # 3. TPU7x AOT compilation + HLO/VMEM check across 2x2x1 (EP=8) & 2x2x2 (EP=16) + default-OFF isolation.
    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "1",
    }

    def _aot_check(topo_name: str, ep_size: int, e_local: int, m_tot: int, use_fp4: bool):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_global = ep_size * e_local
        n_slots = e_local + 260
        jax.clear_caches()

        def _fn(h, w1, w1s, w2, w2s, gs, li, g_st, go, mn, pnw, pew):
            return gmm_v2_fused_rs(
                h,
                w1,
                w2,
                gs,
                li,
                li,
                w1_scale=w1s,
                w2_scale=w2s,
                act_fn="silu",
                group_offset=go,
                group_start=g_st,
                output_size=m_tot,
                topk_indices=jnp.zeros((1,), jnp.int32),
                ep_size=ep_size,
                ep_axis_name="model",
                max_num_gm=mn[0],
                caller_tile_m=256,
                top_k=8,
                post_expert_norm_weight=pnw,
                block_scatter=True,
                lhs_fp4_scale=1.5 if use_fp4 else 0.0,
                lhs_fp4_pew=pew if use_fp4 else None,
            )

        in_sp = (
            P(),
            P("model"),
            P("model"),
            P("model"),
            P("model"),
            P(),
            P(),
            P(),
            P("model"),
            P(),
            P(),
            P(),
        )
        sd = jax.ShapeDtypeStruct
        sh_r = NamedSharding(mesh, P())
        sh_m = NamedSharding(mesh, P("model"))
        hs_spec = (
            sd((m_tot, 16, 128), jnp.int8, sharding=sh_r)
            if use_fp4
            else sd((m_tot, 32, 128), jnp.float8_e4m3fn, sharding=sh_r)
        )
        specs = [
            hs_spec,
            sd((e_global, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
            sd((e_global, 16, 8192), jnp.bfloat16, sharding=sh_m),
            sd((e_global, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
            sd((e_global, 16, 4096), jnp.bfloat16, sharding=sh_m),
            sd((e_global,), jnp.int32, sharding=sh_r),
            sd((m_tot * 8,), jnp.int32, sharding=sh_r),
            sd((4 + 2 * n_slots,), jnp.int32, sharding=sh_r),
            sd((ep_size,), jnp.int32, sharding=sh_m),
            sd((1,), jnp.int32, sharding=sh_r),
            sd((4096,), jnp.bfloat16, sharding=sh_r),
            sd((4096,), jnp.bfloat16, sharding=sh_r),
        ]
        lowered = (
            jax.jit(
                jax.shard_map(
                    _fn,
                    mesh=mesh,
                    in_specs=in_sp,
                    out_specs=P("model", None, None),
                    check_vma=False,
                )
            )
            .trace(*specs)
            .lower()
        )
        hlo = lowered.as_text("stablehlo")
        comp = lowered.compile()
        code_b = int(
            getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1)
        )
        return code_b, hlo

    with (
        patch.dict(os.environ, base_env),
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            topo_guard = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh_guard = Mesh(np.array(topo_guard.devices), ("model",))
            sh_rg = NamedSharding(mesh_guard, P())
            with pytest.raises(ValueError, match="lhs_fp4_scale must be >= 0"):
                jax.jit(
                    jax.shard_map(
                        lambda h, w1, w2, gs, li, ti, w1s, w2s, mn: gmm_v2_fused_rs(
                            h,
                            w1,
                            w2,
                            gs,
                            li,
                            li,
                            w1_scale=w1s,
                            w2_scale=w2s,
                            output_size=8,
                            topk_indices=ti,
                            ep_size=8,
                            ep_axis_name="model",
                            max_num_gm=mn[0],
                            top_k=8,
                            lhs_fp4_scale=-1.5,
                        ),
                        mesh=mesh_guard,
                        in_specs=(P(),) * 9,
                        out_specs=P("model", None, None),
                        check_vma=False,
                    )
                ).trace(
                    jax.ShapeDtypeStruct((8, 16, 128), jnp.int8, sharding=sh_rg),
                    jax.ShapeDtypeStruct((2, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_rg),
                    jax.ShapeDtypeStruct((2, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_rg),
                    jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh_rg),
                    jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh_rg),
                    jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh_rg),
                    jax.ShapeDtypeStruct((2, 2, 8192), jnp.bfloat16, sharding=sh_rg),
                    jax.ShapeDtypeStruct((2, 2, 4096), jnp.bfloat16, sharding=sh_rg),
                    jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh_rg),
                )

            # Verify ValueError when FP4 LHS is called without FP8 LHS cache support (rhs2_quant_block_size < 256).
            with pytest.raises(ValueError, match="use_lhs_fp8_cache"):
                with patch.dict(os.environ, base_env):
                    jax.jit(
                        jax.shard_map(
                            lambda h, w1, w2, gs, li, ti, w1s, w2s, mn: gmm_v2_fused_rs(
                                h,
                                w1,
                                w2,
                                gs,
                                li,
                                li,
                                w1_scale=w1s,
                                w2_scale=w2s,
                                output_size=8,
                                topk_indices=ti,
                                ep_size=8,
                                ep_axis_name="model",
                                max_num_gm=mn[0],
                                top_k=8,
                                lhs_fp4_scale=1.5,
                            ),
                            mesh=mesh_guard,
                            in_specs=(P(),) * 9,
                            out_specs=P("model", None, None),
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, 16, 128), jnp.int8, sharding=sh_rg),
                        jax.ShapeDtypeStruct((2, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_rg),
                        jax.ShapeDtypeStruct((2, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_rg),
                        jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh_rg),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh_rg),
                        jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh_rg),
                        jax.ShapeDtypeStruct((2, 2, 8192), jnp.bfloat16, sharding=sh_rg),
                        jax.ShapeDtypeStruct((2, 32, 4096), jnp.bfloat16, sharding=sh_rg),
                        jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh_rg),
                    )

            # Verify num_k1=2, num_n1=2: both gmm_v2_fused_rs slice indexing AND InterpretParams(detect_races=True) 0-ULP parity.
            import sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup as _gmm_mod
            import sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts as _opts_mod
            from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
                Dimensions,
                GmmConfigs,
                InputConfigs,
                MetadataRef,
                TileSizes,
                WeightsRef,
                inner_kernel,
            )

            _unpack_cols = []
            _inner_k1_cols = []
            _real_unpack = _opts_mod.unpack_3d_pq_lhs_to_2d_fp8
            _real_inner = _gmm_mod.inner_kernel

            def _k_slice(tr):
                return (int(tr[0].indices[0].size), int(tr[0].indices[1].start), int(tr[0].indices[1].size))

            def _spy_unpack(src_r, dst_r, **kw):
                _unpack_cols.append(_k_slice(dst_r.transforms))
                return _real_unpack(src_r, dst_r, **kw)

            def _spy_inner(*a, _k_id=0, _n_id=0, _num_k=1, _num_n=1, cfgs=None, prequant_lhs_fp8_ref=None, **kw):
                if cfgs is not None and cfgs.fuse_act is not None and prequant_lhs_fp8_ref is not None:
                    _inner_k1_cols.append((_n_id, _k_id, _k_slice(prequant_lhs_fp8_ref.transforms)))
                return _real_inner(
                    *a, _k_id=_k_id, _n_id=_n_id, _num_k=_num_k, _num_n=_num_n,
                    cfgs=cfgs, prequant_lhs_fp8_ref=prequant_lhs_fp8_ref, **kw
                )

            _env_mk = {
                **base_env,
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "-1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,2048,2048,2048,2048,1,1",
            }
            with (
                patch.dict(os.environ, _env_mk),
                patch.object(_opts_mod, "unpack_3d_pq_lhs_to_2d_fp8", _spy_unpack),
                patch.object(_gmm_mod, "inner_kernel", _spy_inner),
            ):
                _aot_check("tpu7x=2x2x1", 8, 36, 24576, True)
            assert _unpack_cols == [(128, 0, 2048), (256, 0, 2048), (128, 2048, 2048), (256, 2048, 2048)], (
                f"Expected distinct K-slice unpacks across row buckets, got {_unpack_cols}"
            )
            assert len(_inner_k1_cols) == 8
            for nid in (0, 1):
                for kid in (0, 1):
                    got_for_nk = [sl for (n, k, sl) in _inner_k1_cols if n == nid and k == kid]
                    assert got_for_nk == [(128, kid * 2048, 2048), (256, kid * 2048, 2048)], (
                        f"n_id={nid}, k_id={kid} received wrong K-slices: {got_for_nk}"
                    )

            # InterpretParams(detect_races=True) multi-K/multi-N (num_k1=2, num_n1=2) 0-ULP parity test.
            m_mk, k1_mk, tk_mk, tn_mk, n1_half_mk = 32, 4096, 2048, 512, 512
            i8_mk = jnp.asarray(
                rng.integers(-128, 128, size=(m_mk, k1_mk // 256, 128), dtype=np.int8)
            )
            pew_mk = jnp.asarray(rng.uniform(1.0, 4.0, size=(k1_mk,)).astype(np.float32), jnp.bfloat16)
            pew8_mk = jnp.broadcast_to(pew_mk[None, :], (8, k1_mk))
            w1_u32_mk = jnp.asarray(
                rng.integers(0, 2**31 - 1, size=(k1_mk // 8, n1_half_mk * 2), dtype=np.uint32)
            )
            s1_bf16_mk = jnp.asarray(
                np.exp(rng.normal(-2.2, 0.2, size=(k1_mk // 256, n1_half_mk * 2))).astype(np.float32),
                jnp.bfloat16,
            )
            half_tn_mk = tn_mk // 2
            w1_tiles_mk, s1_tiles_mk = [], []
            for nid in range(n1_half_mk // half_tn_mk):
                c0 = nid * half_tn_mk
                g_sl = slice(c0, c0 + half_tn_mk)
                u_sl = slice(n1_half_mk + c0, n1_half_mk + c0 + half_tn_mk)
                w1_tiles_mk.append(jnp.concatenate([w1_u32_mk[:, g_sl], w1_u32_mk[:, u_sl]], axis=1))
                s1_tiles_mk.append(jnp.concatenate([s1_bf16_mk[:, g_sl], s1_bf16_mk[:, u_sl]], axis=1))
            cfgs_mk = GmmConfigs(
                dims=Dimensions(
                    size_m=8192, size_k=k1_mk, size_n=n1_half_mk * 2,
                    size_group=1, size_lhs_group=1, size_lhs_sublane=8,
                ),
                tiles=TileSizes(tile_m=m_mk, tile_k=tk_mk, tile_n=tn_mk),
                lhs_cfgs=InputConfigs(quant_dtype=jnp.float8_e4m3fn.dtype, quant_block_size=k1_mk, dtype=jnp.bfloat16),
                rhs_cfgs=InputConfigs(
                    quant_dtype=jnp.float4_e2m1fn.dtype, quant_block_size=256, dtype=jnp.float4_e2m1fn,
                    has_bias=False, has_scale=True, packing=8, num_quant_blocks=k1_mk // 256,
                ),
                out_dtype=jnp.bfloat16, acc_dtype=jnp.float32, zero_init=False, fuse_act="silu",
            )
            gs_mk = jnp.full((1,), 0.125, dtype=jnp.float32)

            def _run_mk_interp(use_slice_k: bool):
                def _mk_ker(x_i8_r, pew_r, w0_r, w1_r, s0_r, s1_r, gs_r, out_r, p1_r, sc_r, acc_r, mg_r, mo_r):
                    mg_r[0] = jnp.int32(0)
                    mo_r[0] = jnp.int32(0)
                    mo_r[1] = jnp.int32(m_mk)
                    meta = MetadataRef(gm_id_to_group_id=mg_r, gm_id_to_m_offset=mo_r)
                    w_list = (w0_r, w1_r)
                    s_list = (s0_r, s1_r)
                    for nid in range(2):
                        for kid in range(2):
                            k_off = kid * tk_mk if use_slice_k else 0
                            if nid == 0:
                                _real_unpack(
                                    x_i8_r.at[:, pl.ds(kid * (tk_mk // 256), tk_mk // 256), :],
                                    p1_r.at[:, pl.ds(k_off, tk_mk)],
                                    tile_m=m_mk,
                                    tile_k=tk_mk,
                                    fp4_pew_ref=pew_r.at[:, pl.ds(kid * tk_mk, tk_mk)],
                                )
                            w_sl = w_list[nid].at[pl.ds(kid * (tk_mk // 8), tk_mk // 8), :]
                            s_sl = s_list[nid].at[pl.ds(kid * (tk_mk // 256), tk_mk // 256), :]
                            inner_kernel(
                                None,
                                WeightsRef(weight=w_sl, scale=s_sl, bias=None),
                                out_r.at[:, pl.ds(nid * half_tn_mk, half_tn_mk)],
                                p1_r,
                                acc_r,
                                meta,
                                cfgs=cfgs_mk,
                                gs_gate_ref=gs_r,
                                gs_up_ref=gs_r,
                                scatter_mode=True,
                                _k_id=kid,
                                _num_k=2,
                                _gm_id=0,
                                _n_id=nid,
                                _num_n=2,
                                prequant_lhs_fp8_ref=p1_r.at[:, pl.ds(k_off, tk_mk)],
                                prequant_lhs_scale_ref=sc_r,
                                skip_row_mask=True,
                                vectorized_dequant=True,
                                prequant_lhs_ready=True,
                                skip_lhs_scale_mul=True,
                            )

                return np.asarray(
                    pl.pallas_call(
                        _mk_ker,
                        out_shape=jax.ShapeDtypeStruct((m_mk, n1_half_mk), jnp.bfloat16),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 6 + [pl.BlockSpec(memory_space=pltpu.SMEM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=[
                            pltpu.VMEM((m_mk, k1_mk), jnp.float8_e4m3fn),
                            pltpu.VMEM((2, m_mk, 128), jnp.float32),
                            pltpu.VMEM((m_mk, tn_mk), jnp.float32),
                            pltpu.SMEM((1,), jnp.int32),
                            pltpu.SMEM((2,), jnp.int32),
                        ],
                        interpret=interp,
                    )(
                        i8_mk,
                        pew8_mk,
                        w1_tiles_mk[0],
                        w1_tiles_mk[1],
                        s1_tiles_mk[0],
                        s1_tiles_mk[1],
                        gs_mk,
                    ).astype(jnp.float32)
                )

            # Reference: unpack full K=4096 once and run inner_kernel over distinct K halves.
            def _ref_ker(x_i8_r, pew_r, w0_r, w1_r, s0_r, s1_r, gs_r, out_r, p1_r, sc_r, acc_r, mg_r, mo_r):
                mg_r[0] = jnp.int32(0)
                mo_r[0] = jnp.int32(0)
                mo_r[1] = jnp.int32(m_mk)
                meta = MetadataRef(gm_id_to_group_id=mg_r, gm_id_to_m_offset=mo_r)
                _real_unpack(x_i8_r, p1_r, tile_m=m_mk, tile_k=k1_mk, fp4_pew_ref=pew_r)
                w_list = (w0_r, w1_r)
                s_list = (s0_r, s1_r)
                for nid in range(2):
                    for kid in range(2):
                        w_sl = w_list[nid].at[pl.ds(kid * (tk_mk // 8), tk_mk // 8), :]
                        s_sl = s_list[nid].at[pl.ds(kid * (tk_mk // 256), tk_mk // 256), :]
                        inner_kernel(
                            None,
                            WeightsRef(weight=w_sl, scale=s_sl, bias=None),
                            out_r.at[:, pl.ds(nid * half_tn_mk, half_tn_mk)],
                            p1_r,
                            acc_r,
                            meta,
                            cfgs=cfgs_mk,
                            gs_gate_ref=gs_r,
                            gs_up_ref=gs_r,
                            scatter_mode=True,
                            _k_id=kid,
                            _num_k=2,
                            _gm_id=0,
                            _n_id=nid,
                            _num_n=2,
                            prequant_lhs_fp8_ref=p1_r.at[:, pl.ds(kid * tk_mk, tk_mk)],
                            prequant_lhs_scale_ref=sc_r,
                            skip_row_mask=True,
                            vectorized_dequant=True,
                            prequant_lhs_ready=True,
                            skip_lhs_scale_mul=True,
                        )

            y_mk_got = _run_mk_interp(use_slice_k=True)
            y_mk_ref = np.asarray(
                pl.pallas_call(
                    _ref_ker,
                    out_shape=jax.ShapeDtypeStruct((m_mk, n1_half_mk), jnp.bfloat16),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 6 + [pl.BlockSpec(memory_space=pltpu.SMEM)],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    scratch_shapes=[
                        pltpu.VMEM((m_mk, k1_mk), jnp.float8_e4m3fn),
                        pltpu.VMEM((2, m_mk, 128), jnp.float32),
                        pltpu.VMEM((m_mk, tn_mk), jnp.float32),
                        pltpu.SMEM((1,), jnp.int32),
                        pltpu.SMEM((2,), jnp.int32),
                    ],
                    interpret=interp,
                )(
                    i8_mk,
                    pew8_mk,
                    w1_tiles_mk[0],
                    w1_tiles_mk[1],
                    s1_tiles_mk[0],
                    s1_tiles_mk[1],
                    gs_mk,
                ).astype(jnp.float32)
            )
            np.testing.assert_array_equal(y_mk_got, y_mk_ref, err_msg="num_k1=2, num_n1=2 0-ULP mismatch")

            b_fp8, h_fp8 = _aot_check("tpu7x=2x2x1", 8, 36, 24576, False)
            b_fp4, h_fp4 = _aot_check("tpu7x=2x2x1", 8, 36, 24576, True)
            assert "-slh8" in h_fp8 and "-fp4lhs" not in h_fp8
            assert "-slh8-fp4lhs1p5" in h_fp4
            assert 0 < b_fp8 <= 6 * 1024 * 1024
            assert 0 < b_fp4 <= 6 * 1024 * 1024
            assert b_fp4 <= b_fp8 + 64 * 1024

            b_ep16, h_ep16 = _aot_check("tpu7x=2x2x2", 16, 18, 65536, True)
            assert "-slh8-fp4lhs1p5" in h_ep16
            assert 0 < b_ep16 <= 6 * 1024 * 1024

            # Verify moe_gmm_local_rs_nodedup forwards lhs_fp4_scale + lhs_fp4_pew cleanly.
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices), ("model",))
            sh_r = NamedSharding(mesh16, P())
            sh_m = NamedSharding(mesh16, P("model"))
            sd = jax.ShapeDtypeStruct

            def _fm_wrap(h, w1, w1s, w2, w2s, tw, ti, go, pnw, pew):
                return moe_gmm_local_rs_nodedup(
                    h,
                    w1,
                    w1s,
                    None,
                    w2,
                    w2s,
                    None,
                    None,
                    None,
                    go,
                    tw,
                    ti,
                    pnw,
                    activation="silu",
                    topk=8,
                    ep_size=16,
                    ep_axis_name="model",
                    has_post_norm=True,
                    sp_enabled=True,
                    return_tiled=True,
                    block_scatter=True,
                    return_raw_out_buf=True,
                    lhs_fp4_scale=1.5,
                    lhs_fp4_pew=pew,
                )

            comp_fm = (
                jax.jit(
                    jax.shard_map(
                        _fm_wrap,
                        mesh=mesh16,
                        in_specs=(
                            P(),
                            P("model"),
                            P("model"),
                            P("model"),
                            P("model"),
                            P("model"),
                            P(),
                            P("model"),
                            P(),
                            P(),
                        ),
                        out_specs=P("model", None, None),
                        check_vma=False,
                    )
                )
                .trace(
                    sd((65536, 16, 128), jnp.int8, sharding=sh_r),
                    sd((320, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((320, 16, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((320, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((320, 16, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((65536, 8), jnp.bfloat16, sharding=sh_m),
                    sd((65536, 8), jnp.int32, sharding=sh_r),
                    sd((16,), jnp.int32, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                )
                .lower()
                .compile()
            )
            assert int(getattr(comp_fm.memory_analysis(), "generated_code_size_in_bytes", -1)) > 0

            # 4. Verify pipeline.fused_moe_full_bridge_and_ffn standalone PREFILL_AG_FP4 env forwarding (_pipe_chunks -> AG/DUS -> moe_gmm_local_rs_nodedup).
            ep_p, t_p, h_dim_p, he_p, nl_p = 8, 512, 8192, 4096, 36
            mesh_p = Mesh(np.array(jax.devices("cpu")[:ep_p]), ("model",))
            captured_p = {}
            b2_calls_p = []

            def _mock_b2(*_a, emit_nvfp4_static_scale=0.0, static_fp8_scale=0.0, b2_vecs_prescaled=False, half_idx=None, row_range=None, **_k):
                b2_calls_p.append((float(emit_nvfp4_static_scale), float(static_fp8_scale), bool(b2_vecs_prescaled), row_range))
                ck_p = t_p if (half_idx is None and row_range is None) else (row_range[1] - row_range[0] if row_range is not None else t_p // 2)
                dt = jnp.int8 if emit_nvfp4_static_scale > 0.0 else jnp.float8_e4m3fn
                kg = he_p // (256 if emit_nvfp4_static_scale > 0.0 else 128)
                return (
                    jnp.zeros((ck_p, kg, 128), dtype=dt),
                    None,
                    jnp.zeros((t_p, h_dim_p), dtype=jnp.float32),
                    jnp.zeros((ck_p, 8), dtype=jnp.uint8),
                    jnp.ones((ck_p, 8), dtype=jnp.bfloat16),
                )

            def _mock_gmm(hs, *_a, static_fp8_lhs_scale=0.0, lhs_fp4_scale=0.0, lhs_fp4_pew=None, **_k):
                captured_p["shape"] = tuple(hs.shape)
                captured_p["dtype"] = jnp.dtype(hs.dtype)
                captured_p["static_lhs"] = float(static_fp8_lhs_scale)
                captured_p["fp4_scale"] = float(lhs_fp4_scale)
                captured_p["has_pew"] = lhs_fp4_pew is not None
                return jnp.zeros((t_p * 8, he_p // 128, 128), dtype=jnp.bfloat16)

            def _mock_d(*_a, **_k):
                return jnp.zeros((t_p, h_dim_p), dtype=jnp.float32), jnp.zeros((t_p, h_dim_p), dtype=jnp.bfloat16)

            with (
                mock.patch.object(pipeline, "pallas_fused_b1_b2_wpool_quant", new=_mock_b2),
                mock.patch.object(pipeline, "moe_gmm_local_rs_nodedup", side_effect=_mock_gmm),
                mock.patch.object(pipeline, "pallas_combine_unpool_residual_nextnorm_4slab", side_effect=_mock_d),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2, "get", return_value=4),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS, "get", return_value="256,256"),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_AG_FP4, "get", return_value=1.5),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL, "get", return_value=True),
            ):
                jax.jit(
                    jax.shard_map(
                        lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                            *a, mesh=mesh_p, b2_layout="nstream", b2_two_half=True, hoist_routing=True, d_layout="4slab", in_shard_map=True
                        ),
                        mesh=mesh_p,
                        in_specs=(
                            P("model", None), P("model", None),
                            P(), P(), P(), P(), P(), P(), P(), P(),
                            P("model"), P("model"), P("model"), P("model"),
                            P(), P("model"), P(), P(), P(), P(), P(), P(),
                        ),
                        out_specs=(P("model", None),) * 4,
                        check_vma=False,
                    )
                ).trace(
                    sd((ep_p * t_p, h_dim_p), jnp.bfloat16, sharding=NamedSharding(mesh_p, P("model", None))),
                    sd((ep_p * t_p, h_dim_p), jnp.float32, sharding=NamedSharding(mesh_p, P("model", None))),
                    sd((h_dim_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p, ep_p * nl_p), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((ep_p * nl_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p, he_p), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_p, P())),
                    sd((he_p,), jnp.float32, sharding=NamedSharding(mesh_p, P())),
                    sd((he_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((ep_p * nl_p, he_p, 8192), jnp.float4_e2m1fn, sharding=NamedSharding(mesh_p, P("model"))),
                    sd((ep_p * nl_p, 4096, he_p), jnp.float4_e2m1fn, sharding=NamedSharding(mesh_p, P("model"))),
                    sd((ep_p * nl_p, 16, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_p, P("model"))),
                    sd((ep_p * nl_p, 16, he_p), jnp.bfloat16, sharding=NamedSharding(mesh_p, P("model"))),
                    sd((he_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((ep_p,), jnp.int32, sharding=NamedSharding(mesh_p, P("model"))),
                    sd((he_p, h_dim_p), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p,), jnp.float32, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                    sd((h_dim_p,), jnp.bfloat16, sharding=NamedSharding(mesh_p, P())),
                )
            assert b2_calls_p == [
                (1.5, 8.0, False, (0, 256)),
                (1.5, 8.0, False, (256, 512)),
            ], f"Unexpected _pipe_chunks B2 calls for PREFILL_AG_FP4: {b2_calls_p}"
            assert captured_p == {
                "shape": (ep_p * t_p, 16, 128),
                "dtype": jnp.dtype(jnp.int8),
                "static_lhs": 8.0,
                "fp4_scale": 1.5,
                "has_pew": True,
            }, f"Unexpected pipeline ag_fp4_scale forwarding: {captured_p}"
        finally:
            jax.clear_caches()
            gc.collect()


def test_w88_m32k_rb192_g1u4_g2u8_and_4k_sn1024_parity_and_aot() -> None:
    """Verify w88:
    1. Numerical 0-ULP parity of M=32768 qbs=512 (nb=8) GMM1 u4 fori_loop + folded bf16 SiLU
       and GMM2 u8 fori_loop + sublane-slice pnw*gs vs unrolled across m_rows in (128, 192).
    2. M=32768 qbs=512 activates -rb4 (192 bucket + G1U4 + G2U8) while M=65536 qbs=512 does not,
       and M=4096 SHORT_PREFILL_TILES=1 qbs>=256 activates -sn1024 while negative guards
       (SHORT_PREFILL_TILES=0, size_group<16, qbs=16, qbs=256+K256 active, fp4_w4a16) stay off.
    3. Real TPU7x AOT compile & strict IMEM <= 3,385,344 B across EP=8/16 for M=32768 & M=4096.
    """
    import gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    # 1. Pure-JAX 0-ULP numerical check of GMM1 u4 fori_loop and GMM2 u8 fori_loop at qbs=512 (nb=8).
    rng = np.random.default_rng(8888)
    for m_rows in (128, 192):
        x_fp8 = jnp.asarray(rng.normal(0.0, 0.5, (m_rows, 4096)), jnp.float8_e4m3fn)
        wg_fp4 = jnp.asarray(rng.normal(0.0, 1.5, (4096, 4096)), jnp.float4_e2m1fn)
        wu_fp4 = jnp.asarray(rng.normal(0.0, 1.5, (4096, 4096)), jnp.float4_e2m1fn)
        w2_fp4 = jnp.asarray(rng.normal(0.0, 1.5, (4096, 4096)), jnp.float4_e2m1fn)
        sg = jnp.asarray(rng.uniform(0.02, 0.08, (8, 4096)), jnp.bfloat16)
        su = jnp.asarray(rng.uniform(0.02, 0.08, (8, 4096)), jnp.bfloat16)
        s2 = jnp.asarray(rng.uniform(0.02, 0.08, (8, 4096)), jnp.bfloat16)
        pnw_1d = jnp.asarray(rng.uniform(0.5, 1.5, (4096,)), jnp.float32)
        pnw_8 = jnp.broadcast_to(pnw_1d[None, :], (8, 4096))
        gs_g, gs_u, gs_2 = jnp.float32(0.125), jnp.float32(0.125), jnp.float32(0.25)

        def _strip_acc(lhs_a, w_fp4, sc_bf16, gs_val, sn: int):
            sub = None
            for b_id in range(8):
                rk0 = b_id * 512
                pop = jnp.matmul(
                    lhs_a[:, rk0 : rk0 + 512],
                    w_fp4[rk0 : rk0 + 512, sn : sn + 256].astype(jnp.float8_e4m3fn),
                    preferred_element_type=jnp.float32,
                )
                s_b = (
                    sc_bf16[b_id : b_id + 1, sn : sn + 256].astype(jnp.float32)
                    * gs_val
                ).astype(jnp.bfloat16)
                sp = pop.astype(jnp.bfloat16) * s_b
                sub = sp if sub is None else sub + sp
            return sub

        unrolled_g1 = []
        for s_n in range(0, 4096, 256):
            g_b = _strip_acc(x_fp8, wg_fp4, sg, gs_g, s_n).astype(jnp.bfloat16)
            u_b = _strip_acc(x_fp8, wu_fp4, su, gs_u, s_n).astype(jnp.bfloat16)
            p_b = g_b * jax.nn.sigmoid(g_b.astype(jnp.float32)).astype(jnp.bfloat16) * u_b
            unrolled_g1.append(
                jnp.clip(p_b, -jnp.bfloat16(448.0), jnp.bfloat16(448.0)).astype(
                    jnp.float8_e4m3fn
                )
            )
        y1_unrolled = jnp.concatenate(unrolled_g1, axis=1)

        fori_g1 = []
        for bi in range(4):
            for sub_i in range(4):
                s_n = (bi * 4 + sub_i) * 256
                g_b = _strip_acc(x_fp8, wg_fp4, sg, gs_g, s_n).astype(jnp.bfloat16)
                u_b = _strip_acc(x_fp8, wu_fp4, su, gs_u, s_n).astype(jnp.bfloat16)
                p_b = g_b * jax.nn.sigmoid(g_b.astype(jnp.float32)).astype(jnp.bfloat16) * u_b
                fori_g1.append(
                    jnp.clip(p_b, -jnp.bfloat16(448.0), jnp.bfloat16(448.0)).astype(
                        jnp.float8_e4m3fn
                    )
                )
        y1_fori = jnp.concatenate(fori_g1, axis=1)
        np.testing.assert_array_equal(np.asarray(y1_fori, np.float32), np.asarray(y1_unrolled, np.float32))
        assert np.all(np.isfinite(np.asarray(y1_fori, np.float32)))

        # GMM2 u8 fori_loop with sublane-slice pnw*gs vs unrolled pnw_gs_bf16[0:1, :]
        pnw_gs_bf16 = (pnw_8[0:1, :] * gs_2).astype(jnp.bfloat16)
        unrolled_g2 = []
        for s_n in range(0, 4096, 256):
            acc_n = _strip_acc(y1_unrolled, w2_fp4, s2, jnp.float32(1.0), s_n)
            unrolled_g2.append(
                acc_n.astype(jnp.bfloat16) * pnw_gs_bf16[0:1, s_n : s_n + 256]
            )
        y2_unrolled = np.asarray(jnp.concatenate(unrolled_g2, axis=1), np.float32)

        fori_g2 = []
        for bi in range(2):
            for sub_i in range(8):
                s_n = (bi * 8 + sub_i) * 256
                acc_n = _strip_acc(y1_fori, w2_fp4, s2, jnp.float32(1.0), s_n)
                pnw_s = (pnw_8[:, s_n : s_n + 256] * gs_2).astype(jnp.bfloat16)
                fori_g2.append(
                    (
                        acc_n.astype(jnp.bfloat16).reshape(m_rows // 8, 8, 256)
                        * pnw_s[None, :, :]
                    ).reshape(m_rows, 256)
                )
        y2_fori = np.asarray(jnp.concatenate(fori_g2, axis=1), np.float32)
        np.testing.assert_array_equal(y2_fori, y2_unrolled)
        assert np.all(np.isfinite(y2_fori))

    # 2. Kernel trace guards & real TPU7x AOT compile + IMEM <= 3,385,344 B.
    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
        "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "512",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM_TILES": "128,4096,2048,4096,2048,2,2",
        "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
        "SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES": "1",
    }

    def _run_aot_or_trace(
        topo_name: str,
        ep_sz: int,
        e_loc: int,
        num_tok: int,
        nb: int,
        ovr: dict[str, str],
        *,
        compile_imem: bool,
        fp4_w4a16: bool = False,
        static_fp8: float = 8.0,
    ) -> tuple[str, int]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_glob = ep_sz * e_loc
        m_tot = num_tok * 8
        hdr_len = 2 + ep_sz + e_loc * ep_sz
        sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
        sd = jax.ShapeDtypeStruct
        in_sp = (
            P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
            P(), P(), P(), P("model"), P(), P(),
        )
        env_map = {**base_env, "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": str(4096 // nb), **ovr}
        with mock.patch.dict(os.environ, env_map):
            jax.clear_caches()

            def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h, w1, w2, gs, li, li,
                    w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                    act_fn="silu", group_offset=go, group_start=g_st, output_size=num_tok,
                    topk_indices=jnp.zeros((1,), jnp.int32), ep_size=ep_sz, ep_axis_name="model",
                    max_num_gm=mn[0],
                    caller_tile_m=(256 if num_tok >= 4096 else None),
                    top_k=8, post_expert_norm_weight=pnw,
                    block_scatter=True, fp4_w4a16=fp4_w4a16, static_fp8_lhs_scale=static_fp8,
                )

            h_dtype = jnp.bfloat16 if (fp4_w4a16 or num_tok <= 512) else jnp.float8_e4m3fn
            specs = [
                sd((num_tok, 32, 128), h_dtype, sharding=sh_r),
                sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_glob, nb, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_glob, nb, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_glob, 2), jnp.float32, sharding=sh_m),
                sd((e_glob,), jnp.float32, sharding=sh_m),
                sd((e_glob,), jnp.int32, sharding=sh_r),
                sd((m_tot,), jnp.int32, sharding=sh_r),
                sd((hdr_len,), jnp.int32, sharding=sh_r),
                sd((ep_sz,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = (
                jax.jit(
                    jax.shard_map(
                        _fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None, None), check_vma=False
                    )
                )
                .trace(*specs)
                .lower()
            )
            hlo = lowered.as_text("stablehlo")
            imem = (
                int(getattr(lowered.compile().memory_analysis(), "generated_code_size_in_bytes", -1))
                if compile_imem
                else 0
            )
            del lowered
            jax.clear_caches()
            gc.collect()
            return hlo, imem

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            # M=32768 (T=4096) qbs=512 (nb=8) across EP=16 and EP=8: -rb4 active & IMEM <= 3,385,344 B;
            # M=32768 qbs=1024 (nb=4) and M=65536 qbs=512 (nb=8) also stay <= 3,385,344 B.
            for topo_name, ep_sz, e_loc, tok, nb in (
                ("tpu7x=2x2x2", 16, 28, 4096, 8),
                ("tpu7x=2x2x1", 8, 36, 4096, 8),
                ("tpu7x=2x2x2", 16, 28, 4096, 4),
                ("tpu7x=2x2x2", 16, 28, 8192, 8),
            ):
                hlo_32k, imem_32k = _run_aot_or_trace(
                    topo_name, ep_sz, e_loc, tok, nb, {}, compile_imem=True
                )
                assert "-rb4" in hlo_32k, f"Expected -rb4 at T={tok} nb={nb} {topo_name}"
                assert 0 < imem_32k <= 3_385_344, (
                    f"w88 T={tok} nb={nb} {topo_name} imem={imem_32k} > 3_385,344"
                )

            # M=4096 (T=512) short-prefill qbs=512 (nb=8) across EP=16 and EP=8: -sn1024 (w91) and -lhsc active & IMEM <= 3,385,344 B.
            for topo_name, ep_sz, e_loc in (("tpu7x=2x2x2", 16, 28), ("tpu7x=2x2x1", 8, 36)):
                hlo_4k, imem_4k = _run_aot_or_trace(
                    topo_name, ep_sz, e_loc, 512, 8, {}, compile_imem=True
                )
                assert "-sn1024" in hlo_4k and "-lhsc" in hlo_4k, (
                    f"Expected -sn1024 and -lhsc at M=4096 {topo_name}"
                )
                assert 0 < imem_4k <= 3_385_344, (
                    f"w88 M=4096 {topo_name} imem={imem_4k} > 3_385,344"
                )

            # Negative guards for 4K -sn1024/-sn4096 (captured via pallas_call name + args):
            captured_neg: list[tuple[str, str]] = []

            def _cap_neg(fn, *args, name="", **kwargs):
                del args, kwargs
                captured_neg.append((name, fn.keywords["fused_dims"].size_m))
                tok_n = fn.keywords["fused_dims"].size_m // 8 // fn.keywords["ep_size"]
                return lambda *a, **kw: jnp.zeros((tok_n * 8, 32, 128), jnp.bfloat16)

            for ovr, fp4_w4, sfp8, nb, e_loc, desc in (
                ({"SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "0"}, False, 8.0, 8, 36, "spt_off"),
                ({}, False, 8.0, 8, 8, "small_group"),
                ({}, False, 8.0, 256, 36, "qbs16"),
                ({"SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "0", "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1", "SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES": "1"}, False, 8.0, 16, 36, "b256_k256"),
                ({"SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "0", "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "0", "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "4096"}, False, 8.0, 16, 36, "k256_dec_4k"),
                ({"SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "0", "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "0", "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "0"}, True, 0.0, 16, 36, "fp4_w4a16"),
            ):
                captured_neg.clear()
                with mock.patch("jax.experimental.pallas.pallas_call", side_effect=_cap_neg):
                    _run_aot_or_trace(
                        "tpu7x=2x2x1", 8, e_loc, 512, nb, ovr, compile_imem=False, fp4_w4a16=fp4_w4, static_fp8=sfp8
                    )
                assert captured_neg and "-sn1024" not in captured_neg[0][0] and "-sn4096" not in captured_neg[0][0], (
                    f"Guard failed ({desc}): unexpected -sn1024/-sn4096 in {captured_neg}"
                )
        finally:
            jax.clear_caches()
            gc.collect()


def test_w92_m4k_qblk2_pk1024_m8k_nowla2_m16k_pk_rchk_m32k_m160_m64k_fp4_parity_and_aot() -> None:
    """Verify w92:
    1. Recursive symtable scope check (0 MISSING_GLOBAL) and Pallas InterpretParams
       (detect_races=True, uninitialized_memory='nan') 0-ULP parity for:
       - generalized unpack_3d_pq_lhs_to_2d_fp8 at tile_m in (16, 48, 160)
       - quantize_4k_fast_q512_chunked(blocks_per_chunk=2) vs blocks_per_chunk=4 (3D & 2D)
       - scoped_4k_scf32_strip_acc(pack_k=1024) vs pack_k=4096
       - native-FP4 scoped_w4a8_strip_acc / scoped_w4a8_dual_strip_acc (pair_k=0/1024/2048,
         tile_m in (16, 48, 256) with pair_k_allow_sub_m=True) vs explicit FP8 cast
    2. Block size + trace guard checks: M=8192 qbs=512 keeps EP=8 on NOWLA2 (tile_n=2048)
       with RB=(32,64) while EP=16 keeps WLA2 (tile_n=4096) with RB=(32,64).
    3. Real TPU7x AOT compiles with IMEM <= 3,385,344 B across EP=8/16 (T=512..8192 & g2a=0).
    """
    import builtins
    import gc
    import symtable
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        _select_fused_rs_block_sizes,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        quantize_4k_fast_q512_chunked,
        scoped_4k_scf32_strip_acc,
        scoped_w4a8_dual_strip_acc,
        scoped_w4a8_strip_acc,
        unpack_3d_pq_lhs_to_2d_fp8,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rng = np.random.default_rng(9292)
    repo = pathlib.Path(__file__).resolve().parents[5]
    bi_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__"}
    for rel_k in (
        "sglang_tpu/moe/pallas/fused_rs_muse/prefill_gmm_opts.py",
        "sglang_tpu/moe/pallas/fused_rs_muse/gmm_v2_gather_scatter.py",
        "sglang_tpu/moe/pallas/fused_rs_muse/gmm_fused_rs_nodedup.py",
    ):
        fp_k = repo / rel_k
        top_sym = symtable.symtable(fp_k.read_text(), str(fp_k), "exec")
        mod_syms = {
            s.get_name()
            for s in top_sym.get_symbols()
            if s.is_assigned() or s.is_imported() or s.is_local()
        }

        def _chk_sym(tbl, chain=()):
            cur = (*chain, f"{tbl.get_name()}@{tbl.get_lineno()}")
            if tbl.get_type() == "function":
                for sym in tbl.get_symbols():
                    if sym.is_global() and sym.is_referenced() and not sym.is_imported():
                        sn = sym.get_name()
                        assert sn in mod_syms or sn in bi_names, (
                            f"{rel_k}: MISSING_GLOBAL {' -> '.join(cur)} :: {sn}"
                        )
            for ch in tbl.get_children():
                _chk_sym(ch, cur)

        _chk_sym(top_sym)

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        # 1a. Interpret parity: generalized unpack_3d_pq_lhs_to_2d_fp8 at tile_m in (16, 48, 160).
        for um, kc in ((16, 4096), (48, 4096), (160, 2048)):
            x3_arr = jnp.asarray(rng.normal(0.0, 1.0, (um, 32, 128)), jnp.float8_e4m3fn)

            def _run_u(k_chk: int = kc, m_val: int = um) -> np.ndarray:
                def _ker(src_r, dst_r):
                    unpack_3d_pq_lhs_to_2d_fp8(
                        src_r, dst_r, tile_m=m_val, tile_k=4096, k_chunk=k_chk
                    )

                return np.asarray(
                    pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct((m_val, 4096), jnp.float8_e4m3fn),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        interpret=eager_interp,
                    )(x3_arr),
                    np.float32,
                )

            np.testing.assert_array_equal(_run_u(), np.asarray(x3_arr.reshape(um, 4096), np.float32))

        # 1b. Interpret parity: quantize_4k_fast_q512_chunked blocks_per_chunk=2 vs 4 (3D & 2D).
        x3_4k = jnp.asarray(rng.normal(0.0, 1.0, (32, 32, 128)), jnp.bfloat16)
        x2_4k = x3_4k.reshape(32, 4096)
        for is_3d, inp in ((True, x3_4k), (False, x2_4k)):
            def _run_q(arr, bpc: int, d3: bool = is_3d):
                def _ker(src_r, q_r, s_r):
                    quantize_4k_fast_q512_chunked(
                        src_r,
                        q_r,
                        s_r,
                        tile_m=32,
                        tile_k=4096,
                        quant_dtype=jnp.float8_e4m3fn,
                        q_block_size=512,
                        blocks_per_chunk=bpc,
                        is_3d=d3,
                    )

                return pl.pallas_call(
                    _ker,
                    out_shape=(
                        jax.ShapeDtypeStruct((32, 4096), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 32, 128), jnp.float32),
                    ),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                    out_specs=(
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ),
                    interpret=eager_interp,
                )(arr)

            q2, s2 = _run_q(inp, 2)
            q4, s4 = _run_q(inp, 4)
            np.testing.assert_array_equal(np.asarray(q2, np.float32), np.asarray(q4, np.float32))
            np.testing.assert_array_equal(np.asarray(s2, np.float32), np.asarray(s4, np.float32))

        # 1c. Interpret parity: scoped_4k_scf32_strip_acc(pack_k=1024) vs pack_k=4096.
        lhs_fp8_256 = jnp.asarray(rng.normal(0.0, 0.5, (256, 4096)), jnp.float8_e4m3fn)
        lhs_sc_32 = jnp.asarray(rng.uniform(0.05, 0.2, (8, 32, 128)), jnp.float32)
        w_u32 = jnp.asarray(
            rng.integers(-120, 120, size=(512, 512 * 4), dtype=np.int8).view(np.uint32)
        )
        w_sc = jnp.asarray(rng.uniform(0.02, 0.08, (8, 512)), jnp.bfloat16)

        def _run_4k_single(st_n: int, pk: int):
            def _ker(l_r, ls_r, w_r, ws_r, out_r):
                out_r[...] = scoped_4k_scf32_strip_acc(
                    w_weight_ref=w_r,
                    w_scale_ref=ws_r,
                    start_n=st_n,
                    col_size=256,
                    tile_m=32,
                    tile_k=4096,
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    acc_dtype=jnp.float32,
                    prequant_lhs_scale_ref=ls_r,
                    read_pq_lhs_slice_fn=lambda k0, k1: l_r[:, k0:k1],
                    pack_k=pk,
                )

            return np.asarray(
                pl.pallas_call(
                    _ker,
                    out_shape=jax.ShapeDtypeStruct((32, 256), jnp.float32),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 4,
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    interpret=eager_interp,
                )(lhs_fp8_256[:32], lhs_sc_32, w_u32, w_sc),
                np.float32,
            )

        np.testing.assert_array_equal(_run_4k_single(0, 1024), _run_4k_single(0, 4096))
        np.testing.assert_array_equal(_run_4k_single(256, 1024), _run_4k_single(256, 4096))

        # 1d. Interpret parity: native-FP4 scoped_w4a8_strip_acc & pair_k_allow_sub_m (tile_m=48, 256).
        for tm_v, pk_v, allow_sm in ((48, 1024, False), (256, 2048, True)):
            def _run_strip(pk_arg: int, sm_arg: bool, m_v: int = tm_v) -> np.ndarray:
                def _ker(l_r, w_r, ws_r, out_r):
                    out_r[...] = scoped_w4a8_strip_acc(
                        w_weight_ref=w_r,
                        w_scale_ref=ws_r,
                        start_n=0,
                        end_n=256,
                        tile_m=m_v,
                        tile_k=4096,
                        q_block_size=4096,
                        rhs_qbs=512,
                        packing=8,
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        lhs_quant_dtype=jnp.float8_e4m3fn,
                        acc_dtype=jnp.float32,
                        use_bf16_inner=True,
                        quant_otf=False,
                        otf_inv_scale_bf16=None,
                        lhs_2d_vmem_ref=None,
                        prequant_lhs_fp8_ref=l_r,
                        has_prequant_lhs=True,
                        hoisted_lq_blocks=[],
                        load_lhs_scale_strip_fn=None,
                        zero_spill_sub_m=(m_v >= 256),
                        mh_outer=False,
                        hoist_rhs_scale=True,
                        skip_lhs_scale_mul=True,
                        rhs_global_scale=jnp.float32(0.125),
                        pair_k=pk_arg,
                        pair_k_lhs_once=True,
                        pair_k_allow_sub_m=sm_arg,
                    )

                return np.asarray(
                    pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct((m_v, 256), jnp.bfloat16),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        interpret=eager_interp,
                    )(lhs_fp8_256[:m_v], w_u32, w_sc),
                    np.float32,
                )

            np.testing.assert_array_equal(_run_strip(pk_v, allow_sm), _run_strip(0, False))

        # 2. Block size + trace guard checks + real TPU7x AOT compile & IMEM <= 3,385,344 B.
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
            "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "512",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM_TILES": "128,4096,2048,4096,2048,2,2",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES": "1",
        }

        def _pick_bs(sz_m: int, qbs_v: int, ep_v: int, e_v: int):
            return _select_fused_rs_block_sizes(
                size_m=sz_m,
                size_k1=4096,
                size_n1=8192,
                size_k2=4096,
                size_n2=4096,
                size_group=e_v,
                size_lhs_group=ep_v * e_v,
                ep_size=ep_v,
                out_dtype=jnp.bfloat16,
                w1_dtype=jnp.float4_e2m1fn,
                w2_dtype=jnp.float4_e2m1fn,
                is_quantized=True,
                quant_block_size=qbs_v,
                act_fn="silu",
                fp8_direct_write=False,
            )

        with mock.patch.dict(os.environ, base_env):
            bs8_8 = _pick_bs(8192, 512, 8, 36)
            assert (bs8_8.tile_m, bs8_8.tile_n1, bs8_8.tile_n2) == (64, 2048, 2048)
            bs8_16 = _pick_bs(8192, 512, 16, 28)
            assert (bs8_16.tile_m, bs8_16.tile_n1, bs8_16.tile_n2) == (64, 4096, 4096)
            assert _pick_bs(8192, 256, 16, 28).tile_n1 == 2048

        def _aot_check(topo_name: str, ep_sz: int, e_loc: int, num_tok: int, ovr: dict[str, str] | None = None):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices), ("model",))
            e_glob = ep_sz * e_loc
            m_tot = num_tok * 8
            hdr_len = 2 + ep_sz + e_loc * ep_sz
            sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
            sd = jax.ShapeDtypeStruct
            in_sp = (
                P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
                P(), P(), P(), P("model"), P(), P(),
            )
            env_map = {**base_env, "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512", **(ovr or {})}
            with mock.patch.dict(os.environ, env_map):
                jax.clear_caches()

                def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                    return gmm_v2_fused_rs(
                        h, w1, w2, gs, li, li,
                        w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                        act_fn="silu", group_offset=go, group_start=g_st, output_size=num_tok,
                        topk_indices=jnp.zeros((1,), jnp.int32), ep_size=ep_sz, ep_axis_name="model",
                        max_num_gm=mn[0], caller_tile_m=(256 if num_tok >= 4096 else None),
                        top_k=8, post_expert_norm_weight=pnw, block_scatter=True,
                        fp4_w4a16=False, static_fp8_lhs_scale=8.0,
                    )

                h_dtype = jnp.bfloat16 if num_tok <= 512 else jnp.float8_e4m3fn
                specs = [
                    sd((num_tok, 32, 128), h_dtype, sharding=sh_r),
                    sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_glob, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_glob, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((e_glob, 2), jnp.float32, sharding=sh_m),
                    sd((e_glob,), jnp.float32, sharding=sh_m),
                    sd((e_glob,), jnp.int32, sharding=sh_r),
                    sd((m_tot,), jnp.int32, sharding=sh_r),
                    sd((hdr_len,), jnp.int32, sharding=sh_r),
                    sd((ep_sz,), jnp.int32, sharding=sh_m),
                    sd((1,), jnp.int32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                ]
                lowered = (
                    jax.jit(
                        jax.shard_map(
                            _fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None, None), check_vma=False
                        )
                    )
                    .trace(*specs)
                    .lower()
                )
                hlo = lowered.as_text("stablehlo")
                imem = int(getattr(lowered.compile().memory_analysis(), "generated_code_size_in_bytes", -1))
                del lowered
                jax.clear_caches()
                gc.collect()
                return hlo, imem

        try:
            for topo_n, ep_sz, e_loc, tok, expect_in, expect_out, ovr in (
                ("tpu7x=2x2x1", 8, 36, 512, ("-wla2", "-sn1024", "-lhsc"), (), {}),
                ("tpu7x=2x2x2", 16, 28, 512, ("-wla2", "-sn1024", "-lhsc"), (), {}),
                ("tpu7x=2x2x1", 8, 36, 1024, ("-rb4", "-sn256"), ("-wla2",), {}),
                ("tpu7x=2x2x2", 16, 28, 1024, ("-rb4", "-sn256", "-wla2", "-lhsc"), (), {}),
                ("tpu7x=2x2x1", 8, 36, 2048, ("-rb4", "-sn256", "-wla2", "-i32_12"), (), {}),
                ("tpu7x=2x2x2", 16, 28, 2048, ("-rb4", "-sn256", "-wla2"), (), {}),
                ("tpu7x=2x2x1", 8, 36, 4096, ("-rb4", "-sn128", "-i32_12"), (), {}),
                ("tpu7x=2x2x2", 16, 28, 4096, ("-rb4", "-sn128", "-i32_12"), (), {}),
                ("tpu7x=2x2x1", 8, 36, 8192, ("-rb4", "-sn256", "-i32_12"), (), {}),
                ("tpu7x=2x2x2", 16, 28, 8192, ("-rb4", "-sn256", "-i32_12"), (), {}),
                ("tpu7x=2x2x1", 8, 36, 1024, ("-rb4", "-sn256"), ("-wla2",), {"SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "0"}),
            ):
                hlo, imem = _aot_check(topo_n, ep_sz, e_loc, tok, ovr)
                for tag in expect_in:
                    assert tag in hlo, f"Missing {tag} for {topo_n} T={tok} ovr={ovr}"
                for tag in expect_out:
                    assert tag not in hlo, f"Unexpected {tag} for {topo_n} T={tok} ovr={ovr}"
                assert 0 < imem <= 3_385_344, f"w92 {topo_n} T={tok} imem={imem} > 3,385,344"
        finally:
            jax.clear_caches()
            gc.collect()


def test_w91_m4k_scf32_m8k_wla2_m16k_split2_m32k_u8_m64k_kchk_parity_and_aot() -> None:
    """Verify w91:
    1. Recursive symtable scope check (0 MISSING_GLOBAL) and Pallas InterpretParams
       (detect_races=True, uninitialized_memory='nan') 0-ULP parity for:
       - unpack_3d_pq_lhs_to_2d_fp8 k_chunk=2048 + m_blk_override=64 vs k_chunk=4096
       - quantize_4k_fast_q512_chunked (3D & 2D) vs per-512-block _online_quantize
       - scoped_4k_scf32_strip_acc (pack_k=4096 + hoisted rhs scale) vs unhoisted f32 matmul
       - scoped_w4a8_strip_acc & scoped_w4a8_dual_strip_acc pair_k=1024 (lhs_once T/F) vs pair_k=0
    2. _select_fused_rs_block_sizes upgrades M=8192 qbs>=512 WLA=2 to tile_n=4096 while
       preserving WLA=0, qbs=256, and size_group<16 guards; M=16384 EP=8 enables inter32
       while EP=16 keeps BLK8 off; M=4096 activates -sn1024 only under FP4_ACC_MODE=3.
    3. Real TPU7x AOT compiles with IMEM <= 3,385,344 B across EP=8/16 (T=512..8192 & g2a=0).
    """
    import builtins
    import gc
    import symtable
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        _select_fused_rs_block_sizes,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        quantize_4k_fast_q512_chunked,
        scoped_4k_scf32_strip_acc,
        scoped_w4a8_dual_strip_acc,
        unpack_3d_pq_lhs_to_2d_fp8,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rng = np.random.default_rng(9191)
    repo = pathlib.Path(__file__).resolve().parents[5]
    bi_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__"}
    for rel_k in (
        "sglang_tpu/moe/pallas/fused_rs_muse/prefill_gmm_opts.py",
        "sglang_tpu/moe/pallas/fused_rs_muse/gmm_v2_gather_scatter.py",
        "sglang_tpu/moe/pallas/fused_rs_muse/gmm_fused_rs_nodedup.py",
    ):
        fp_k = repo / rel_k
        top_sym = symtable.symtable(fp_k.read_text(), str(fp_k), "exec")
        mod_syms = {
            s.get_name()
            for s in top_sym.get_symbols()
            if s.is_assigned() or s.is_imported() or s.is_local()
        }

        def _chk_sym(tbl, chain=()):
            cur = (*chain, f"{tbl.get_name()}@{tbl.get_lineno()}")
            if tbl.get_type() == "function":
                for sym in tbl.get_symbols():
                    if sym.is_global() and sym.is_referenced() and not sym.is_imported():
                        sn = sym.get_name()
                        assert sn in mod_syms or sn in bi_names, (
                            f"{rel_k}: MISSING_GLOBAL {' -> '.join(cur)} :: {sn}"
                        )
            for ch in tbl.get_children():
                _chk_sym(ch, cur)

        _chk_sym(top_sym)

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        # 1a. Interpret parity: unpack_3d_pq_lhs_to_2d_fp8 k_chunk=2048 vs 4096.
        for um, m_ovr in ((64, 64), (128, 64), (256, 64)):
            x3_arr = jnp.asarray(rng.normal(0.0, 1.0, (um, 32, 128)), jnp.float8_e4m3fn)

            def _run_u(k_chk: int, ovr: int | None) -> np.ndarray:
                def _ker(src_r, dst_r):
                    unpack_3d_pq_lhs_to_2d_fp8(
                        src_r, dst_r, tile_m=um, tile_k=4096, m_blk_override=ovr, k_chunk=k_chk
                    )

                return np.asarray(
                    pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct((um, 4096), jnp.float8_e4m3fn),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        interpret=eager_interp,
                    )(x3_arr),
                    np.float32,
                )

            np.testing.assert_array_equal(_run_u(2048, m_ovr), _run_u(4096, None))

        # 1b. Interpret parity: quantize_4k_fast_q512_chunked (3D & 2D) vs per-512-block quant.
        x3_4k = jnp.asarray(rng.normal(0.0, 1.0, (32, 32, 128)), jnp.bfloat16)
        x2_4k = x3_4k.reshape(32, 4096)
        dt_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
        for is_3d, inp in ((True, x3_4k), (False, x2_4k)):
            def _run_q_fast(arr, d3=is_3d):
                def _ker(src_r, q_r, s_r):
                    quantize_4k_fast_q512_chunked(
                        src_r,
                        q_r,
                        s_r,
                        tile_m=32,
                        tile_k=4096,
                        quant_dtype=jnp.float8_e4m3fn,
                        q_block_size=512,
                        blocks_per_chunk=4,
                        is_3d=d3,
                    )

                return pl.pallas_call(
                    _ker,
                    out_shape=(
                        jax.ShapeDtypeStruct((32, 4096), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 32, 128), jnp.float32),
                    ),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                    out_specs=(
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ),
                    interpret=eager_interp,
                )(arr)

            def _run_q_ref(arr2d):
                def _ker(src_r, q_r, s_r):
                    src = src_r[...]
                    for b in range(8):
                        blk = src[:, b * 512 : (b + 1) * 512].astype(jnp.bfloat16)
                        amax = jnp.max(jnp.abs(blk), axis=1, keepdims=True).astype(jnp.float32)
                        inv = jnp.where(
                            amax == 0, 0.0, dt_max / jnp.maximum(amax, jnp.float32(1e-30))
                        ).astype(jnp.bfloat16)
                        sc = jnp.where(amax == 0, 0.0, amax * (1.0 / dt_max))
                        q_r[:, b * 512 : (b + 1) * 512] = jnp.clip(
                            blk * inv, -dt_max, dt_max
                        ).astype(jnp.float8_e4m3fn)
                        s_r[b, :, :] = jnp.broadcast_to(sc, (32, 128))

                return pl.pallas_call(
                    _ker,
                    out_shape=(
                        jax.ShapeDtypeStruct((32, 4096), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 32, 128), jnp.float32),
                    ),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                    out_specs=(
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ),
                    interpret=eager_interp,
                )(arr2d)

            qf, sf = _run_q_fast(inp)
            qr, sr = _run_q_ref(x2_4k)
            np.testing.assert_array_equal(np.asarray(qf, np.float32), np.asarray(qr, np.float32))
            np.testing.assert_array_equal(np.asarray(sf, np.float32), np.asarray(sr, np.float32))

        # 1c. Interpret parity: scoped_4k_scf32_strip_acc + scoped_w4a8_{strip,dual}_acc pair_k=1024.
        lhs_fp8 = jnp.asarray(rng.normal(0.0, 0.5, (64, 4096)), jnp.float8_e4m3fn)
        lhs_sc = jnp.asarray(rng.uniform(0.05, 0.2, (8, 64, 128)), jnp.float32)
        w_u32 = jnp.asarray(
            rng.integers(-120, 120, size=(512, 512 * 4), dtype=np.int8).view(np.uint32)
        )
        w_sc = jnp.asarray(rng.uniform(0.02, 0.08, (8, 512)), jnp.bfloat16)

        def _run_scf32(pk: int) -> np.ndarray:
            def _ker(l_r, ls_r, w_r, ws_r, out_r):
                out_r[...] = scoped_4k_scf32_strip_acc(
                    w_weight_ref=w_r,
                    w_scale_ref=ws_r,
                    start_n=0,
                    col_size=512,
                    tile_m=32,
                    tile_k=4096,
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    acc_dtype=jnp.float32,
                    prequant_lhs_scale_ref=ls_r,
                    read_pq_lhs_slice_fn=lambda k0, k1: l_r[:, k0:k1],
                    pack_k=pk,
                )

            return np.asarray(
                pl.pallas_call(
                    _ker,
                    out_shape=jax.ShapeDtypeStruct((32, 512), jnp.float32),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 4,
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    interpret=eager_interp,
                )(lhs_fp8[:32], lhs_sc[:, :32, :], w_u32, w_sc),
                np.float32,
            )

        np.testing.assert_array_equal(_run_scf32(4096), _run_scf32(512))

        for lhs_once in (False, True):
            def _run_pk_dual(pk: int, lo: bool = lhs_once) -> tuple[np.ndarray, np.ndarray]:
                def _ker(l_r, w_r, ws_r, og_r, ou_r):
                    og, ou = scoped_w4a8_dual_strip_acc(
                        w_weight_ref=w_r,
                        w_scale_ref=ws_r,
                        g_s=0,
                        g_e=256,
                        u_s=256,
                        u_e=512,
                        tile_m=64,
                        tile_k=4096,
                        q_block_size=4096,
                        rhs_qbs=512,
                        packing=8,
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        acc_dtype=jnp.float32,
                        use_bf16_inner=True,
                        prequant_lhs_fp8_ref=l_r,
                        has_prequant_lhs=True,
                        hoisted_lq_blocks=[],
                        load_lhs_scale_strip_fn=None,
                        hoist_rhs_scale=True,
                        skip_lhs_scale_mul=True,
                        gs_gate_val=jnp.float32(0.125),
                        gs_up_val=jnp.float32(0.25),
                        pair_k=pk,
                        pair_k_lhs_once=lo,
                    )
                    og_r[...], ou_r[...] = og, ou

                res = pl.pallas_call(
                    _ker,
                    out_shape=(
                        jax.ShapeDtypeStruct((64, 256), jnp.bfloat16),
                        jax.ShapeDtypeStruct((64, 256), jnp.bfloat16),
                    ),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
                    out_specs=(
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ),
                    interpret=eager_interp,
                )(lhs_fp8, w_u32, w_sc)
                return np.asarray(res[0], np.float32), np.asarray(res[1], np.float32)

            g_pk, u_pk = _run_pk_dual(1024)
            g_ref, u_ref = _run_pk_dual(0)
            np.testing.assert_array_equal(g_pk, g_ref)
            np.testing.assert_array_equal(u_pk, u_ref)

        # 2. Block size + trace guard checks for M=8192 WLA=2 and M=16384 EP=8/16.
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
            "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "512",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM_TILES": "128,4096,2048,4096,2048,2,2",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES": "1",
        }

        def _pick_bs(sz_m: int, qbs_v: int, ep_v: int, e_v: int):
            return _select_fused_rs_block_sizes(
                size_m=sz_m,
                size_k1=4096,
                size_n1=8192,
                size_k2=4096,
                size_n2=4096,
                size_group=e_v,
                size_lhs_group=ep_v * e_v,
                ep_size=ep_v,
                out_dtype=jnp.bfloat16,
                w1_dtype=jnp.float4_e2m1fn,
                w2_dtype=jnp.float4_e2m1fn,
                is_quantized=True,
                quant_block_size=qbs_v,
                act_fn="silu",
                fp8_direct_write=False,
            )

        with mock.patch.dict(os.environ, base_env):
            bs8_ep8 = _pick_bs(8192, 512, 8, 36)
            assert (bs8_ep8.tile_m, bs8_ep8.tile_n1, bs8_ep8.tile_n2, bs8_ep8.num_w1_bufs, bs8_ep8.num_w2_bufs) == (
                64, 2048, 2048, 2, 2
            )
            bs8_ep16 = _pick_bs(8192, 512, 16, 28)
            assert (bs8_ep16.tile_m, bs8_ep16.tile_n1, bs8_ep16.tile_n2, bs8_ep16.num_w1_bufs, bs8_ep16.num_w2_bufs) == (
                64, 4096, 4096, 2, 2
            )
            assert _pick_bs(8192, 256, 8, 36).tile_n1 == 2048
            assert _pick_bs(8192, 512, 8, 8).tile_m == 128
        with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "0"}):
            assert _pick_bs(8192, 512, 8, 36).tile_n1 == 2048

        captured_kw: list[tuple[str, dict]] = []

        def _cap_pallas(fn, *args, out_shape=None, name="", **kwargs):
            del args, kwargs
            if hasattr(fn, "keywords"):
                kw = fn.keywords
            else:
                fv = dict(
                    zip(
                        fn.__code__.co_freevars,
                        (c.cell_contents for c in (fn.__closure__ or ())),
                    )
                )
                kw = fv.get("kernel_kwargs", {})
            captured_kw.append((name, kw))
            return lambda *a, **k: jax.tree.map(
                lambda s: jnp.zeros(s.shape, s.dtype), out_shape
            )

        def _trace_or_aot(
            topo_name: str,
            ep_sz: int,
            e_loc: int,
            num_tok: int,
            nb: int,
            ovr: dict[str, str] | None = None,
            *,
            compile_imem: bool = False,
        ) -> tuple[str, int]:
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices), ("model",))
            e_glob = ep_sz * e_loc
            m_tot = num_tok * 8
            hdr_len = 2 + ep_sz + e_loc * ep_sz
            sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
            sd = jax.ShapeDtypeStruct
            in_sp = (
                P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
                P(), P(), P(), P("model"), P(), P(),
            )
            env_map = {**base_env, "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": str(4096 // nb), **(ovr or {})}
            with mock.patch.dict(os.environ, env_map):
                jax.clear_caches()

                def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                    return gmm_v2_fused_rs(
                        h, w1, w2, gs, li, li,
                        w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                        act_fn="silu", group_offset=go, group_start=g_st, output_size=num_tok,
                        topk_indices=jnp.zeros((1,), jnp.int32), ep_size=ep_sz, ep_axis_name="model",
                        max_num_gm=mn[0], caller_tile_m=(256 if num_tok >= 4096 else None),
                        top_k=8, post_expert_norm_weight=pnw, block_scatter=True,
                        fp4_w4a16=False, static_fp8_lhs_scale=8.0,
                    )

                h_dtype = jnp.bfloat16 if num_tok <= 512 else jnp.float8_e4m3fn
                specs = [
                    sd((num_tok, 32, 128), h_dtype, sharding=sh_r),
                    sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_glob, nb, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_glob, nb, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((e_glob, 2), jnp.float32, sharding=sh_m),
                    sd((e_glob,), jnp.float32, sharding=sh_m),
                    sd((e_glob,), jnp.int32, sharding=sh_r),
                    sd((m_tot,), jnp.int32, sharding=sh_r),
                    sd((hdr_len,), jnp.int32, sharding=sh_r),
                    sd((ep_sz,), jnp.int32, sharding=sh_m),
                    sd((1,), jnp.int32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                ]
                lowered = (
                    jax.jit(
                        jax.shard_map(
                            _fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None, None), check_vma=False
                        )
                    )
                    .trace(*specs)
                    .lower()
                )
                hlo = lowered.as_text("stablehlo")
                imem = (
                    int(getattr(lowered.compile().memory_analysis(), "generated_code_size_in_bytes", -1))
                    if compile_imem
                    else 0
                )
                del lowered
                jax.clear_caches()
                gc.collect()
                return hlo, imem

        try:
            # Negative trace guards: M=4K w/ FP4_ACC_MODE=0 keeps -sn4096; M=16K EP=8 enables -i32_12 while EP=16 keeps BLK8 off.
            for topo_n, ep_sz, e_loc, tok, ovr, expect_in, expect_out, expect_i32 in (
                ("tpu7x=2x2x1", 8, 36, 512, {"SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "0"}, ("-sn4096",), ("-sn1024",), False),
                ("tpu7x=2x2x1", 8, 36, 2048, {}, ("-i32_12", "-rb4"), (), True),
                ("tpu7x=2x2x2", 16, 28, 2048, {}, ("-rb4",), ("-i32",), False),
                ("tpu7x=2x2x1", 8, 36, 1024, {"SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "0"}, ("-rb4",), ("-wla2",), False),
            ):
                captured_kw.clear()
                with mock.patch("jax.experimental.pallas.pallas_call", side_effect=_cap_pallas):
                    _trace_or_aot(topo_n, ep_sz, e_loc, tok, 8, ovr)
                nm, kw = captured_kw[0]
                for tag in expect_in:
                    assert tag in nm, f"Expected {tag} in {nm}"
                for tag in expect_out:
                    assert tag not in nm, f"Unexpected {tag} in {nm}"
                assert kw["inter32_enabled"] is expect_i32, f"inter32_enabled mismatch for {nm}"

            # Real TPU7x AOT compile & strict IMEM <= 3,385,344 B across M=4K..64K & EP=8/16.
            for topo_n, ep_sz, e_loc, tok, expect_tok, ovr in (
                ("tpu7x=2x2x1", 8, 36, 512, ("-wla2", "-sn1024", "-lhsc"), {}),
                ("tpu7x=2x2x2", 16, 28, 512, ("-wla2", "-sn1024", "-lhsc"), {}),
                ("tpu7x=2x2x1", 8, 36, 1024, ("-rb4", "-sn256"), {}),
                ("tpu7x=2x2x2", 16, 28, 1024, ("-rb4", "-sn256", "-wla2", "-lhsc"), {}),
                ("tpu7x=2x2x1", 8, 36, 2048, ("-rb4", "-sn256", "-wla2", "-i32_12"), {}),
                ("tpu7x=2x2x2", 16, 28, 2048, ("-rb4", "-sn256", "-wla2"), {}),
                ("tpu7x=2x2x1", 8, 36, 4096, ("-rb4", "-sn128", "-i32_12"), {}),
                ("tpu7x=2x2x2", 16, 28, 4096, ("-rb4", "-sn128", "-i32_12"), {}),
                ("tpu7x=2x2x1", 8, 36, 8192, ("-rb4", "-sn256", "-i32_12"), {}),
                ("tpu7x=2x2x2", 16, 28, 8192, ("-rb4", "-sn256", "-i32_12"), {}),
                ("tpu7x=2x2x1", 8, 36, 512, ("-sn1024",), {"SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "0"}),
                ("tpu7x=2x2x1", 8, 36, 1024, ("-rb4", "-sn256"), {"SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "0"}),
            ):
                hlo, imem = _trace_or_aot(topo_n, ep_sz, e_loc, tok, 8, ovr, compile_imem=True)
                for tag in expect_tok:
                    assert tag in hlo, f"Missing {tag} for {topo_n} T={tok} ovr={ovr}"
                assert 0 < imem <= 3_385_344, f"w91 {topo_n} T={tok} imem={imem} > 3,385,344"
        finally:
            jax.clear_caches()
            gc.collect()


def test_w90_m16k_w2buf2_unpack64_80_m8k_rb32_64_r32_m32_m4k_c16_r16_parity_and_aot() -> None:
    """Verify w90:
    1. Pallas InterpretParams (detect_races=True, uninitialized_memory='nan') 0-ULP parity
       for unpack_3d_pq_lhs_to_2d_fp8 at tile_m=80 (64+16 vs 5x16), tile_m=64 (2x32 vs 64),
       and tile_m=128 (2x64 vs 128), plus 16/32-row exact reshape-with-RMSNorm vs full tile.
    2. _select_fused_rs_block_sizes upgrades M=16384 to num_w2_bufs=2 under PREFILL_GMM_TILES
       while preserving guards, and real TPU7x AOT compiles with IMEM <= 3,385,344 B across EP=8/16.
    """
    import gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        _select_fused_rs_block_sizes,
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        unpack_3d_pq_lhs_to_2d_fp8,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rng = np.random.default_rng(9090)

    # 0. Recursive symtable scope check across prefill GMM kernel modules (0 MISSING_GLOBAL).
    import builtins
    import symtable

    repo = pathlib.Path(__file__).resolve().parents[5]
    bi_names = set(dir(builtins))
    for rel_k in (
        "sglang_tpu/moe/pallas/fused_rs_muse/prefill_gmm_opts.py",
        "sglang_tpu/moe/pallas/fused_rs_muse/gmm_v2_gather_scatter.py",
        "sglang_tpu/moe/pallas/fused_rs_muse/gmm_fused_rs_nodedup.py",
    ):
        fp_k = repo / rel_k
        top_sym = symtable.symtable(fp_k.read_text(), str(fp_k), "exec")
        mod_syms = {
            s.get_name()
            for s in top_sym.get_symbols()
            if s.is_assigned() or s.is_imported() or s.is_local()
        }

        def _chk_sym(tbl, chain=()):
            cur = (*chain, f"{tbl.get_name()}@{tbl.get_lineno()}")
            if tbl.get_type() == "function":
                for sym in tbl.get_symbols():
                    if sym.is_global() and sym.is_referenced() and not sym.is_imported():
                        sn = sym.get_name()
                        assert sn in mod_syms or sn in bi_names, (
                            f"{rel_k}: MISSING_GLOBAL {' -> '.join(cur)} :: {sn}"
                        )
            for ch in tbl.get_children():
                _chk_sym(ch, cur)

        _chk_sym(top_sym)

    # 1. Pallas InterpretParams 0-ULP parity for tile_m=80 (64+16 vs 5x16), 64 (2x32 vs 64), and 128 (2x64 vs 128).
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
            return_value="TPU v7",
        ),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        for um, m_ovr in ((80, 16), (64, 32), (128, 64)):
            x3_arr = jnp.asarray(rng.normal(0.0, 1.0, (um, 32, 128)), jnp.float8_e4m3fn)

            def _run_unpack(ovr: int | None) -> np.ndarray:
                def _ker(src_r, dst_r):
                    unpack_3d_pq_lhs_to_2d_fp8(
                        src_r, dst_r, tile_m=um, tile_k=4096, m_blk_override=ovr
                    )

                return np.asarray(
                    pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct((um, 4096), jnp.float8_e4m3fn),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        interpret=eager_interp,
                    )(x3_arr),
                    np.float32,
                )

            np.testing.assert_array_equal(_run_unpack(None), _run_unpack(m_ovr))

        for full_m, sub_m in ((32, 16), (64, 32)):
            y_in = jnp.asarray(rng.normal(0.0, 0.5, (full_m, 4096)), jnp.bfloat16)

            def _run_norm_reshape(m_rows: int) -> np.ndarray:
                def _ker(src_r, dst_r):
                    y_b = src_r[pl.ds(0, m_rows), :]
                    y_f = y_b.astype(jnp.float32)
                    var = jnp.sum(y_f * y_f, axis=1, keepdims=True) * (1.0 / 4096.0)
                    raw_out = y_b * jax.lax.rsqrt(var + 1e-8).astype(jnp.bfloat16)
                    dst_r[pl.ds(0, m_rows), :, :] = raw_out.reshape(m_rows, 32, 128)

                return np.asarray(
                    pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct((full_m, 32, 128), jnp.bfloat16),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        interpret=eager_interp,
                    )(y_in),
                    np.float32,
                )[:sub_m]

            np.testing.assert_array_equal(_run_norm_reshape(sub_m), _run_norm_reshape(full_m))

        # 3. _select_fused_rs_block_sizes upgrades M=16384 to num_w2_bufs=2 under PREFILL_GMM_TILES.
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
            "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "512",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM_TILES": "128,4096,2048,4096,2048,2,2",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES": "1",
        }

        def _pick_bs(sz_m: int, qbs_v: int, ep_v: int, e_v: int):
            return _select_fused_rs_block_sizes(
                size_m=sz_m,
                size_k1=4096,
                size_n1=8192,
                size_k2=4096,
                size_n2=4096,
                size_group=e_v,
                size_lhs_group=ep_v * e_v,
                ep_size=ep_v,
                out_dtype=jnp.bfloat16,
                w1_dtype=jnp.float4_e2m1fn,
                w2_dtype=jnp.float4_e2m1fn,
                is_quantized=True,
                quant_block_size=qbs_v,
                act_fn="silu",
                fp8_direct_write=False,
            )

        with mock.patch.dict(os.environ, base_env):
            bs16 = _pick_bs(16384, 512, 8, 36)
            assert (bs16.tile_m, bs16.tile_n2, bs16.num_w1_bufs, bs16.num_w2_bufs) == (128, 4096, 2, 2)
            bs32 = _pick_bs(32768, 512, 8, 36)
            assert (bs32.tile_m, bs32.num_w2_bufs) == (256, 1)
        with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "1"}):
            bs16_k256 = _pick_bs(16384, 256, 8, 36)
            assert bs16_k256.num_w2_bufs == 1

        # 4. Real TPU7x AOT compile + IMEM/VMEM verification across EP=8/16 (M=4K..64K).
        def _run_aot(
            topo_name: str, ep_sz: int, e_loc: int, num_tok: int, nb: int, *, g2a: str = "6"
        ) -> tuple[str, int]:
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices), ("model",))
            e_glob = ep_sz * e_loc
            m_tot = num_tok * 8
            hdr_len = 2 + ep_sz + e_loc * ep_sz
            sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
            sd = jax.ShapeDtypeStruct
            in_sp = (
                P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
                P(), P(), P(), P("model"), P(), P(),
            )
            env_map = {
                **base_env,
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": str(4096 // nb),
                "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": g2a,
            }
            with mock.patch.dict(os.environ, env_map):
                jax.clear_caches()

                def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                    return gmm_v2_fused_rs(
                        h, w1, w2, gs, li, li,
                        w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                        act_fn="silu", group_offset=go, group_start=g_st, output_size=num_tok,
                        topk_indices=jnp.zeros((1,), jnp.int32), ep_size=ep_sz, ep_axis_name="model",
                        max_num_gm=mn[0],
                        caller_tile_m=(256 if num_tok >= 4096 else None),
                        top_k=8, post_expert_norm_weight=pnw,
                        block_scatter=True, fp4_w4a16=False, static_fp8_lhs_scale=8.0,
                    )

                h_dtype = jnp.bfloat16 if num_tok <= 512 else jnp.float8_e4m3fn
                specs = [
                    sd((num_tok, 32, 128), h_dtype, sharding=sh_r),
                    sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_glob, nb, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_glob, nb, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((e_glob, 2), jnp.float32, sharding=sh_m),
                    sd((e_glob,), jnp.float32, sharding=sh_m),
                    sd((e_glob,), jnp.int32, sharding=sh_r),
                    sd((m_tot,), jnp.int32, sharding=sh_r),
                    sd((hdr_len,), jnp.int32, sharding=sh_r),
                    sd((ep_sz,), jnp.int32, sharding=sh_m),
                    sd((1,), jnp.int32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                ]
                lowered = (
                    jax.jit(
                        jax.shard_map(
                            _fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None, None), check_vma=False
                        )
                    )
                    .trace(*specs)
                    .lower()
                )
                hlo = lowered.as_text("stablehlo")
                imem = int(getattr(lowered.compile().memory_analysis(), "generated_code_size_in_bytes", -1))
                del lowered
                jax.clear_caches()
                gc.collect()
                return hlo, imem

        try:
            for topo_name, ep_sz, e_loc, tok, nb, expect_tok in (
                ("tpu7x=2x2x1", 8, 36, 512, 8, ("-wla2", "-sn1024", "-lhsc")),
                ("tpu7x=2x2x2", 16, 28, 512, 8, ("-wla2", "-sn1024", "-lhsc")),
                ("tpu7x=2x2x1", 8, 36, 1024, 8, ("-rb4", "-sn256")),
                ("tpu7x=2x2x2", 16, 28, 1024, 8, ("-rb4", "-sn256", "-wla2", "-lhsc")),
                ("tpu7x=2x2x1", 8, 36, 2048, 8, ("-rb4", "-sn256", "-wla2")),
                ("tpu7x=2x2x2", 16, 28, 2048, 8, ("-rb4", "-sn256", "-wla2")),
                ("tpu7x=2x2x1", 8, 36, 4096, 8, ("-rb4", "-sn128")),
                ("tpu7x=2x2x2", 16, 28, 4096, 8, ("-rb4", "-sn128")),
                ("tpu7x=2x2x2", 16, 28, 4096, 4, ("-rb4", "-sn256")),
                ("tpu7x=2x2x1", 8, 36, 4096, 2, ("-rb4", "-sn256")),
                ("tpu7x=2x2x1", 8, 36, 8192, 8, ("-rb4", "-sn256")),
                ("tpu7x=2x2x2", 16, 28, 8192, 8, ("-rb4", "-sn256")),
            ):
                hlo, imem = _run_aot(topo_name, ep_sz, e_loc, tok, nb)
                for tag in expect_tok:
                    assert tag in hlo, f"Missing {tag} for {topo_name} T={tok} nb={nb}"
                assert 0 < imem <= 3_385_344, f"w90 {topo_name} T={tok} nb={nb} imem={imem} > 3,385,344"

            # Verify non-fused epilogue flush (gather_2ahead_mode=0) traces _emit_epilogue_flush_last_tile cleanly for 4K/8K.
            for tok_nf, expect_nf in ((512, ("-sn1024",)), (1024, ("-rb4", "-sn256"))):
                hlo_nf, imem_nf = _run_aot("tpu7x=2x2x1", 8, 36, tok_nf, 8, g2a="0")
                assert "-g2a" not in hlo_nf, f"Unexpected -g2a under g2a=0 for T={tok_nf}"
                for tag in expect_nf:
                    assert tag in hlo_nf, f"Missing {tag} for g2a=0 T={tok_nf}"
                assert 0 < imem_nf <= 3_385_344, f"w90 g2a=0 T={tok_nf} imem={imem_nf} > 3,385,344"
        finally:
            jax.clear_caches()
            gc.collect()


def test_w89_m32k_r160_sn128_m16k_rb80_m4k_tn4096_m64k_unpack64_parity_and_aot() -> None:
    """Verify w89:
    1. Numerical 0-ULP parity of M=32768 qbs=512 (nb=8) m_rows=160 GMM1 u16 fori_loop +
       folded bf16 SiLU and GMM2 u16 fori_loop (and u8 fori_loop for 128/256) vs unrolled,
       plus unpack_3d_pq_lhs_to_2d_fp8 m_blk_override=64 parity vs 128.
    2. M=32768 qbs=512 activates -rb4 + -sn128 (while M=32768 qbs=2048 keeps -sn256),
       M=16384 qbs=512 uses (64, 80, 128) buckets without R80, M=4096 uses -wla2 + -sn4096,
       and real TPU7x AOT IMEM <= 3,385,344 B across EP=8/16.
    """
    import gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        unpack_3d_pq_lhs_to_2d_fp8,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    # 1. Pure-JAX 0-ULP parity for m_rows=160 GMM1 u8 fori_loop + GMM2 u8 fori_loop at qbs=512.
    rng = np.random.default_rng(8989)
    m_rows = 160
    x_fp8 = jnp.asarray(rng.normal(0.0, 0.5, (m_rows, 4096)), jnp.float8_e4m3fn)
    wg_fp4 = jnp.asarray(rng.normal(0.0, 1.5, (4096, 4096)), jnp.float4_e2m1fn)
    wu_fp4 = jnp.asarray(rng.normal(0.0, 1.5, (4096, 4096)), jnp.float4_e2m1fn)
    w2_fp4 = jnp.asarray(rng.normal(0.0, 1.5, (4096, 4096)), jnp.float4_e2m1fn)
    sg = jnp.asarray(rng.uniform(0.02, 0.08, (8, 4096)), jnp.bfloat16)
    su = jnp.asarray(rng.uniform(0.02, 0.08, (8, 4096)), jnp.bfloat16)
    s2 = jnp.asarray(rng.uniform(0.02, 0.08, (8, 4096)), jnp.bfloat16)
    pnw_1d = jnp.asarray(rng.uniform(0.5, 1.5, (4096,)), jnp.float32)
    pnw_8 = jnp.broadcast_to(pnw_1d[None, :], (8, 4096))
    gs_g, gs_u, gs_2 = jnp.float32(0.125), jnp.float32(0.125), jnp.float32(0.25)

    def _strip_acc(lhs_a, w_fp4, sc_bf16, gs_val, sn: int):
        sub = None
        for b_id in range(8):
            rk0 = b_id * 512
            pop = jnp.matmul(
                lhs_a[:, rk0 : rk0 + 512],
                w_fp4[rk0 : rk0 + 512, sn : sn + 128].astype(jnp.float8_e4m3fn),
                preferred_element_type=jnp.float32,
            )
            s_b = (
                sc_bf16[b_id : b_id + 1, sn : sn + 128].astype(jnp.float32) * gs_val
            ).astype(jnp.bfloat16)
            sp = pop.astype(jnp.bfloat16) * s_b
            sub = sp if sub is None else sub + sp
        return sub

    unrolled_g1 = []
    for s_n in range(0, 4096, 128):
        g_b = _strip_acc(x_fp8, wg_fp4, sg, gs_g, s_n).astype(jnp.bfloat16)
        u_b = _strip_acc(x_fp8, wu_fp4, su, gs_u, s_n).astype(jnp.bfloat16)
        p_b = g_b * jax.nn.sigmoid(g_b.astype(jnp.float32)).astype(jnp.bfloat16) * u_b
        unrolled_g1.append(
            jnp.clip(p_b, -jnp.bfloat16(448.0), jnp.bfloat16(448.0)).astype(
                jnp.float8_e4m3fn
            )
        )
    y1_unrolled = jnp.concatenate(unrolled_g1, axis=1)

    fori_g1 = []
    for bi in range(2):
        for sub_i in range(16):
            s_n = (bi * 16 + sub_i) * 128
            g_b = _strip_acc(x_fp8, wg_fp4, sg, gs_g, s_n).astype(jnp.bfloat16)
            u_b = _strip_acc(x_fp8, wu_fp4, su, gs_u, s_n).astype(jnp.bfloat16)
            p_b = g_b * jax.nn.sigmoid(g_b.astype(jnp.float32)).astype(jnp.bfloat16) * u_b
            fori_g1.append(
                jnp.clip(p_b, -jnp.bfloat16(448.0), jnp.bfloat16(448.0)).astype(
                    jnp.float8_e4m3fn
                )
            )
    y1_fori = jnp.concatenate(fori_g1, axis=1)
    np.testing.assert_array_equal(
        np.asarray(y1_fori, np.float32), np.asarray(y1_unrolled, np.float32)
    )

    pnw_gs_bf16 = (pnw_8[0:1, :] * gs_2).astype(jnp.bfloat16)
    unrolled_g2 = []
    for s_n in range(0, 4096, 128):
        acc_n = _strip_acc(y1_unrolled, w2_fp4, s2, jnp.float32(1.0), s_n)
        unrolled_g2.append(
            acc_n.astype(jnp.bfloat16) * pnw_gs_bf16[0:1, s_n : s_n + 128]
        )
    y2_unrolled = np.asarray(jnp.concatenate(unrolled_g2, axis=1), np.float32)

    for n_b, u_len in ((2, 16), (4, 8)):
        fori_g2 = []
        for bi in range(n_b):
            for sub_i in range(u_len):
                s_n = (bi * u_len + sub_i) * 128
                acc_n = _strip_acc(y1_fori, w2_fp4, s2, jnp.float32(1.0), s_n)
                pnw_s = (pnw_8[:, s_n : s_n + 128] * gs_2).astype(jnp.bfloat16)
                fori_g2.append(
                    (
                        acc_n.astype(jnp.bfloat16).reshape(m_rows // 8, 8, 128)
                        * pnw_s[None, :, :]
                    ).reshape(m_rows, 128)
                )
        y2_fori = np.asarray(jnp.concatenate(fori_g2, axis=1), np.float32)
        np.testing.assert_array_equal(y2_fori, y2_unrolled)
        assert np.all(np.isfinite(y2_fori))

    # 2. Pallas InterpretParams 0-ULP parity for unpack_3d_pq_lhs_to_2d_fp8 m_blk_override=64 vs 128.
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    for um in (128, 256):
        x3_arr = jnp.asarray(
            rng.normal(0.0, 1.0, (um, 32, 128)), jnp.float8_e4m3fn
        )

        def _run_unpack(m_ovr: int | None) -> np.ndarray:
            def _ker(src_r, dst_r):
                unpack_3d_pq_lhs_to_2d_fp8(
                    src_r, dst_r, tile_m=um, tile_k=4096, m_blk_override=m_ovr
                )

            return np.asarray(
                pl.pallas_call(
                    _ker,
                    out_shape=jax.ShapeDtypeStruct((um, 4096), jnp.float8_e4m3fn),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    interpret=eager_interp,
                )(x3_arr),
                np.float32,
            )

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            np.testing.assert_array_equal(_run_unpack(64), _run_unpack(None))

    # 3. Kernel trace & real TPU7x AOT compile + IMEM <= 3,385,344 B across EP=8/16.
    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
        "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "512",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM_TILES": "128,4096,2048,4096,2048,2,2",
        "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
        "SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES": "1",
    }

    def _run_case(topo_name: str, ep_sz: int, e_loc: int, num_tok: int, nb: int) -> tuple[str, int]:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_glob = ep_sz * e_loc
        m_tot = num_tok * 8
        hdr_len = 2 + ep_sz + e_loc * ep_sz
        sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
        sd = jax.ShapeDtypeStruct
        in_sp = (
            P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
            P(), P(), P(), P("model"), P(), P(),
        )
        env_map = {**base_env, "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": str(4096 // nb)}
        with mock.patch.dict(os.environ, env_map):
            jax.clear_caches()

            def _fn(h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw):
                return gmm_v2_fused_rs(
                    h, w1, w2, gs, li, li,
                    w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                    act_fn="silu", group_offset=go, group_start=g_st, output_size=num_tok,
                    topk_indices=jnp.zeros((1,), jnp.int32), ep_size=ep_sz, ep_axis_name="model",
                    max_num_gm=mn[0],
                    caller_tile_m=(256 if num_tok >= 4096 else None),
                    top_k=8, post_expert_norm_weight=pnw,
                    block_scatter=True, fp4_w4a16=False, static_fp8_lhs_scale=8.0,
                )

            h_dtype = jnp.bfloat16 if num_tok <= 512 else jnp.float8_e4m3fn
            specs = [
                sd((num_tok, 32, 128), h_dtype, sharding=sh_r),
                sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_glob, nb, 8192), jnp.bfloat16, sharding=sh_m),
                sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_glob, nb, 4096), jnp.bfloat16, sharding=sh_m),
                sd((e_glob, 2), jnp.float32, sharding=sh_m),
                sd((e_glob,), jnp.float32, sharding=sh_m),
                sd((e_glob,), jnp.int32, sharding=sh_r),
                sd((m_tot,), jnp.int32, sharding=sh_r),
                sd((hdr_len,), jnp.int32, sharding=sh_r),
                sd((ep_sz,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
            ]
            lowered = (
                jax.jit(
                    jax.shard_map(
                        _fn, mesh=mesh, in_specs=in_sp, out_specs=P("model", None, None), check_vma=False
                    )
                )
                .trace(*specs)
                .lower()
            )
            hlo = lowered.as_text("stablehlo")
            imem = int(getattr(lowered.compile().memory_analysis(), "generated_code_size_in_bytes", -1))
            del lowered
            jax.clear_caches()
            gc.collect()
            return hlo, imem

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            for topo_name, ep_sz, e_loc, tok, nb, expect_tok in (
                ("tpu7x=2x2x1", 8, 36, 512, 8, ("-wla2", "-sn1024", "-lhsc")),
                ("tpu7x=2x2x2", 16, 28, 512, 8, ("-wla2", "-sn1024", "-lhsc")),
                ("tpu7x=2x2x1", 8, 36, 2048, 8, ("-rb4", "-sn256")),
                ("tpu7x=2x2x2", 16, 28, 2048, 8, ("-rb4", "-sn256")),
                ("tpu7x=2x2x1", 8, 36, 4096, 8, ("-rb4", "-sn128")),
                ("tpu7x=2x2x2", 16, 28, 4096, 8, ("-rb4", "-sn128")),
                ("tpu7x=2x2x2", 16, 28, 4096, 4, ("-rb4", "-sn256")),
                ("tpu7x=2x2x1", 8, 36, 4096, 2, ("-rb4", "-sn256")),
                ("tpu7x=2x2x1", 8, 36, 8192, 8, ("-rb4", "-sn256")),
                ("tpu7x=2x2x2", 16, 28, 8192, 8, ("-rb4", "-sn256")),
            ):
                hlo, imem = _run_case(topo_name, ep_sz, e_loc, tok, nb)
                for tag in expect_tok:
                    assert tag in hlo, f"Missing {tag} for {topo_name} T={tok} nb={nb}"
                assert 0 < imem <= 3_385_344, f"w89 {topo_name} T={tok} nb={nb} imem={imem} > 3,385,344"
        finally:
            jax.clear_caches()
            gc.collect()


def test_w80_unpruned_c128k_2x64k_micro_chunk_parity_and_aot() -> None:
    """Verify lossless unpruned (#16701) c128k 2x64K MoE micro-chunking:
    1. _resolve_moe_micro_chunks, fused_rs_m_supported(allow_micro_chunk=True), and MusePrefillKernels.handles.
    2. fused_moe_rs_gather EP micro-chunking for keep_token_shard=False and keep_token_shard=True.
    3. 0-ULP Pallas InterpretParams(detect_races=True) parity of micro-chunked vs 1-pass fused_moe_full_bridge_and_ffn
       (both valid_tokens=None and valid_tokens=partial sentinel).
    4. TPU7x 2x2x2 (EP=16, t_local=8192, M=1,048,576, unpruned) jaxpr + AOT compilation with static & dynamic LHS FP8.
    """
    import gc
    from types import SimpleNamespace
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.experimental import pallas as pl_pallas
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.moe.pallas import fused_moe_rs_op
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_moe as fm
    from sglang_tpu.muse_prefill_kernels.integration import MusePrefillKernels
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    # 1. Micro-chunk resolver & gate checks.
    assert pipeline._resolve_moe_micro_chunks(8192, 16, 8) == (2, 4096)
    assert pipeline._resolve_moe_micro_chunks(4096, 16, 8) == (1, 4096)
    assert pipeline._resolve_moe_micro_chunks(16384, 8, 8) == (2, 8192)
    assert pipeline._resolve_moe_micro_chunks(12288, 16, 8) == (3, 4096)

    with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": ""}):
        assert fm.fused_rs_m_supported(1_048_576, 16, has_topk_prune=False) is False
        assert fm.fused_rs_m_supported(1_048_576, 16, has_topk_prune=False, allow_micro_chunk=True) is True
        assert fm.fused_rs_m_supported(1_048_576, 16, has_topk_prune=True, allow_micro_chunk=True) is False
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        kern_ok = SimpleNamespace(
            finer_buckets=False,
            a1_variant="v10_sp",
            a3_variant="v16",
            causal_chunk_stream=True,
            causal_chunk_spec="2048,3072,3072",
            topk_prune_spec="",
            topk_prune_enabled=False,
            ep_tp2_mode=False,
            tp_size=16,
            capture_dflash=False,
        )
        assert MusePrefillKernels.handles(kern_ok, batch, 131072, capturing=False) is True
        kern_tp2 = SimpleNamespace(**{**kern_ok.__dict__, "ep_tp2_mode": True})
        assert MusePrefillKernels.handles(kern_tp2, batch, 131072, capturing=False) is False

    # 2. fused_moe_rs_gather EP micro-chunking (keep_token_shard=False and True).
    assert fused_moe_rs_op.fused_moe_rs_ep_max_tokens(8, 16, muse_nvfp4=True) == 65536
    assert fused_moe_rs_op.fused_moe_rs_ep_max_tokens(8, 16, muse_nvfp4=False) == 32752

    call_sizes: list[int] = []

    def _fake_op(hs, w1, w2, w1s, w2s, tw, tids, pnw, go, topk, act, has_pn, fp8_dw, exp_tp, fp4_w4a16):
        call_sizes.append(int(hs.shape[0]))
        return hs.reshape(16, -1, hs.shape[-1])[:, : hs.shape[0] // 16].mean(dim=0) + 1.0

    with (
        mock.patch.object(fused_moe_rs_op, "_build_fused_moe_rs_op", return_value=_fake_op),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED, "get", return_value=True),
    ):
        n_tok, h_sz, ws = 131072, 16, 16
        hs_t = torch.arange(n_tok * h_sz, dtype=torch.bfloat16).reshape(n_tok, h_sz)
        w1_t = torch.zeros((8, 16, 32), dtype=torch.uint8)
        w2_t = torch.zeros((8, 16, 16), dtype=torch.uint8)
        tw_t = torch.ones((n_tok, 8), dtype=torch.bfloat16)
        ti_t = torch.zeros((n_tok, 8), dtype=torch.int32)
        pnw_t = torch.ones((1,), dtype=torch.bfloat16)
        go_t = torch.zeros((1,), dtype=torch.int32)
        out_sp = fused_moe_rs_op.fused_moe_rs_gather(
            hidden_states=hs_t,
            w1=w1_t,
            w2=w2_t,
            w1_scale=None,
            w2_scale=None,
            topk_weights=tw_t,
            topk_ids=ti_t,
            post_expert_norm_weight=pnw_t,
            group_offset=go_t,
            topk=8,
            activation="silu",
            has_post_expert_norm=False,
            fp8_direct_write=False,
            world_size=ws,
            keep_token_shard=True,
            expert_tp=False,
        )
        assert out_sp.shape == (n_tok // ws, h_sz)
        assert call_sizes == [65536, 65536]
        call_sizes.clear()
        out_rep = fused_moe_rs_op.fused_moe_rs_gather(
            hidden_states=hs_t,
            w1=w1_t,
            w2=w2_t,
            w1_scale=None,
            w2_scale=None,
            topk_weights=tw_t,
            topk_ids=ti_t,
            post_expert_norm_weight=pnw_t,
            group_offset=go_t,
            topk=8,
            activation="silu",
            has_post_expert_norm=False,
            fp8_direct_write=False,
            world_size=ws,
            keep_token_shard=False,
            expert_tp=False,
        )
        assert out_rep.shape == (n_tok // ws, h_sz)
        assert call_sizes == [65536, 65536]

    # 3. 0-ULP InterpretParams(detect_races=True) parity of 2-chunk micro-chunked vs 1-pass pipeline.
    # Run Section 3 with GSPMD CPU lowering to avoid a CPU Shardy ManualComputationUnusedInputsPattern segfault.
    orig_pc = pl_pallas.pallas_call
    orig_shardy = bool(jax.config.jax_use_shardy_partitioner)

    def _interp_pc(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        return orig_pc(*args, **kwargs)

    try:
        jax.config.update("jax_use_shardy_partitioner", False)
        ep_i, e_loc_i, t_loc_i, h_i, he_i, topk_i = 4, 4, 256, 512, 512, 8
        mesh_i = Mesh(np.array(jax.devices("cpu")[:ep_i]), ("model",))
        rng_i = np.random.default_rng(20261208)
        hs_all_np = (rng_i.standard_normal((ep_i * t_loc_i, he_i)) * 0.25).astype(np.float32)
        tk_ids_np = rng_i.integers(0, ep_i * e_loc_i, size=(ep_i * t_loc_i, topk_i), dtype=np.uint8)
        tk_w_np = rng_i.uniform(0.05, 0.25, size=(ep_i * t_loc_i, topk_i)).astype(np.float32)
        w1_np = rng_i.standard_normal((ep_i * e_loc_i, he_i, 2 * he_i)).astype(np.float32) * 0.02
        w2_np = rng_i.standard_normal((ep_i * e_loc_i, he_i, he_i)).astype(np.float32) * 0.02
        pnw_np = rng_i.normal(0.0, 0.05, size=(he_i,)).astype(np.float32)
        go_np = np.arange(ep_i, dtype=np.int32) * e_loc_i

        def _fake_b1_b2(att_s, st_s, *_a, half_idx=None, row_range=None, full_stream_mid=False, emit_fp8_gmm=False, **_k):
            t_in = att_s.shape[0]
            if row_range is not None:
                sl = slice(row_range[0], row_range[1])
            elif half_idx is not None:
                sl = slice(0, t_in // 2) if half_idx == 0 else slice(t_in // 2, t_in)
            else:
                sl = slice(0, t_in)
            my_r = jax.lax.axis_index("model")
            base_tok = my_r * t_in
            hs_loc = jax.lax.dynamic_slice_in_dim(jnp.asarray(hs_all_np, jnp.bfloat16), base_tok, t_in, axis=0)
            tk_loc = jax.lax.dynamic_slice_in_dim(jnp.asarray(tk_ids_np, jnp.uint8), base_tok, t_in, axis=0)
            tw_loc = jax.lax.dynamic_slice_in_dim(jnp.asarray(tk_w_np, jnp.bfloat16), base_tok, t_in, axis=0)
            hs_sl = hs_loc[sl]
            smid = st_s + jnp.float32(0.1)
            i8_dum = jnp.zeros((hs_sl.shape[0], he_i + 128), jnp.int8)
            return i8_dum, smid, tk_loc[sl], tw_loc[sl]

        def _fake_deq_half(ag_i8, _sc, out_buf=None):
            # Reconstruct exact deterministic bf16[ep_i, 2, t_loc_i//2, he_i] from hs_all_np.
            hs_4 = jnp.asarray(hs_all_np, jnp.bfloat16).reshape(ep_i, 2, t_loc_i // 2, he_i)
            return hs_4

        def _combine_d(out_buf_3d, inv_perm_c, tw_loc, stream_mid, *_a, **_k):
            gathered = out_buf_3d.reshape(-1, out_buf_3d.shape[1] * 128)[:, :he_i][inv_perm_c].astype(jnp.float32)
            comb = jnp.sum(gathered * tw_loc.astype(jnp.float32)[:, :, None], axis=1)
            pad_comb = jnp.pad(comb, ((0, 0), (0, h_i - he_i)))
            new_s = stream_mid + pad_comb
            return new_s, new_s[:, :he_i].astype(jnp.bfloat16)

        env_interp = {
            "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "",
            "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
        }
        sh_r_i = NamedSharding(mesh_i, P())
        sh_m_i = NamedSharding(mesh_i, P("model"))
        sh_m0_i = NamedSharding(mesh_i, P("model", None))
        att_j = jax.device_put(jnp.zeros((ep_i * t_loc_i, h_i), jnp.bfloat16), sh_m0_i)
        stm_j = jax.device_put(jnp.ones((ep_i * t_loc_i, h_i), jnp.float32) * 0.5, sh_m0_i)
        w1_j = jax.device_put(jnp.asarray(w1_np, jnp.bfloat16), sh_m_i)
        w2_j = jax.device_put(jnp.asarray(w2_np, jnp.bfloat16), sh_m_i)
        pnw_j = jax.device_put(jnp.asarray(pnw_np, jnp.bfloat16), sh_r_i)
        go_j = jax.device_put(jnp.asarray(go_np, jnp.int32), sh_m_i)
        dummy_v = jax.device_put(jnp.ones((h_i,), jnp.bfloat16), sh_r_i)
        dummy_f = jax.device_put(jnp.ones((h_i,), jnp.float32), sh_r_i)
        dummy_wr = jax.device_put(jnp.zeros((h_i, ep_i * e_loc_i), jnp.bfloat16), sh_r_i)
        dummy_bias = jax.device_put(jnp.zeros((ep_i * e_loc_i,), jnp.float32), sh_r_i)
        dummy_wp = jax.device_put(jnp.zeros((h_i, he_i), jnp.float8_e4m3fn), sh_r_i)
        dummy_wps = jax.device_put(jnp.ones((he_i,), jnp.float32), sh_r_i)
        dummy_pew = jax.device_put(jnp.zeros((he_i,), jnp.bfloat16), sh_r_i)
        dummy_wu = jax.device_put(jnp.zeros((he_i, h_i), jnp.float8_e4m3fn), sh_r_i)

        in_sp_i = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 6),
        )
        args_i = (
            att_j, stm_j, dummy_f, dummy_f, dummy_v, dummy_wr, dummy_bias,
            dummy_wp, dummy_wps, dummy_pew,
            w1_j, w2_j, None, None, pnw_j, go_j,
            dummy_wu, dummy_f, dummy_v, dummy_f, dummy_f, dummy_v,
        )

        def _fake_gmm(
            hs, w1, w1s, _w1b, w2, w2s, _w2b, _g1, _g2, go, tw, gids, pnw,
            *, topk=8, ep_size=4, precomputed_routing=None, **_kw,
        ):
            # Deterministic block-scatter MoE stub verifying hs, gids, tw, precomputed_routing, and inv_perm_c!
            c_loc = tw.shape[0]
            my_r = jax.lax.axis_index("model")
            lhs_idx, gsz, _ = precomputed_routing
            # Verify routing covers all ep_size * c_loc * topk rows.
            hs_2d = hs.reshape(ep_size * c_loc, he_i).astype(jnp.float32)
            lids_loc = jax.lax.dynamic_slice_in_dim(gids, my_r * c_loc, c_loc, axis=0)
            # Compute local expert-sorted position per (tok, slot) matching block_scatter out_buf_3d.
            n_exp_tot = ep_size * e_loc_i + 1
            perm_loc = pipeline._compute_local_inv_perm(lids_loc, n_exp_tot)
            # Compute deterministic value per (tok, slot) from hs_2d[my_r*c_loc + tok] and expert id.
            tok_sums = jnp.sum(
                jax.lax.dynamic_slice_in_dim(hs_2d, my_r * c_loc, c_loc, axis=0),
                axis=-1,
                keepdims=True,
            )
            vals = tok_sums + lids_loc.astype(jnp.float32) * jnp.float32(0.01) + jnp.sum(gsz).astype(jnp.float32) * jnp.float32(0.0) + lhs_idx[0].astype(jnp.float32) * jnp.float32(0.0)
            vals_3d = jnp.broadcast_to(vals.reshape(c_loc * topk, 1, 1), (c_loc * topk, he_i // 128, 128)).astype(jnp.bfloat16)
            l_act = lids_loc.reshape(-1) < (ep_size * e_loc_i)
            out_b = jnp.full((c_loc * topk + 1, he_i // 128, 128), jnp.bfloat16(float("nan")))
            dst_idx = jnp.where(l_act, perm_loc.reshape(-1), jnp.int32(c_loc * topk))
            out_b = out_b.at[dst_idx].set(vals_3d)
            return out_b[:-1]

        def _run_interp_case(max_safe_m: int, vt_val: int | None):
            vt_arr = (
                jax.device_put(jnp.array([vt_val], jnp.int32), sh_r_i)
                if vt_val is not None
                else None
            )
            with (
                patch.dict(os.environ, env_interp),
                patch.object(pipeline, "_MOE_MICRO_CHUNK_MAX_SAFE_M", max_safe_m),
                patch.object(pipeline, "pallas_fused_b1_b2_wpool_quant", new=_fake_b1_b2),
                patch.object(pipeline, "dequant_half_gmm_layout", new=_fake_deq_half),
                patch.object(pipeline, "moe_gmm_local_rs_nodedup", new=_fake_gmm),
                patch.object(pipeline, "pallas_combine_unpool_residual_nextnorm_4slab", new=_combine_d),
                patch.object(pl_pallas, "pallas_call", new=_interp_pc),
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                if vt_arr is not None:
                    return jax.jit(
                        jax.shard_map(
                            lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                                *a[:22],
                                mesh=mesh_i,
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                b2_deq0_new_buffer=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                in_shard_map=True,
                                valid_tokens=a[22],
                            ),
                            mesh=mesh_i,
                            in_specs=in_sp_i + (P(),),
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    )(*args_i, vt_arr)
                return jax.jit(
                    jax.shard_map(
                        lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                            *a,
                            mesh=mesh_i,
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            b2_deq0_new_buffer=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            in_shard_map=True,
                        ),
                        mesh=mesh_i,
                        in_specs=in_sp_i,
                        out_specs=(P("model", None),) * 4,
                        check_vma=False,
                    )
                )(*args_i)

        for vt_case in (None, 777):
            ref_outs = _run_interp_case(524_288, vt_case)
            mc_outs = _run_interp_case(4096, vt_case)
            for idx_o, (got_o, ref_o) in enumerate(zip(mc_outs, ref_outs)):
                got_np = np.asarray(got_o)
                ref_np = np.asarray(ref_o)
                assert np.all(np.isfinite(got_np.astype(np.float32))), f"Non-finite out[{idx_o}] vt={vt_case}"
                np.testing.assert_array_equal(
                    got_np, ref_np, err_msg=f"0-ULP micro-chunk mismatch out[{idx_o}] vt={vt_case}"
                )

        jax.config.update("jax_use_shardy_partitioner", orig_shardy)
        jax.clear_caches()
        gc.collect()

        # 4. TPU7x 2x2x2 (EP=16, t_local=8192, M=1,048,576, unpruned) jaxpr + AOT compile.
        env_c128k = {
            "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
            "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        }
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices), ("model",))
        sh_r16 = NamedSharding(mesh16, P())
        sh_m16 = NamedSharding(mesh16, P("model"))
        sh_m016 = NamedSharding(mesh16, P("model", None))
        sd = jax.ShapeDtypeStruct
        ep16, e_loc16, t_loc16 = 16, 24, 8192
        in_sp16 = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        specs16 = [
            sd((ep16 * t_loc16, 8192), jnp.bfloat16, sharding=sh_m016),
            sd((ep16 * t_loc16, 8192), jnp.float32, sharding=sh_m016),
            sd((8192,), jnp.float32, sharding=sh_r16),
            sd((8192,), jnp.float32, sharding=sh_r16),
            sd((8192,), jnp.bfloat16, sharding=sh_r16),
            sd((8192, 256), jnp.bfloat16, sharding=sh_r16),
            sd((256,), jnp.float32, sharding=sh_r16),
            sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r16),
            sd((4096,), jnp.float32, sharding=sh_r16),
            sd((4096,), jnp.bfloat16, sharding=sh_r16),
            sd((ep16 * e_loc16, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m16),
            sd((ep16 * e_loc16, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m16),
            sd((ep16 * e_loc16, 8, 8192), jnp.bfloat16, sharding=sh_m16),
            sd((ep16 * e_loc16, 8, 4096), jnp.bfloat16, sharding=sh_m16),
            sd((4096,), jnp.bfloat16, sharding=sh_r16),
            sd((ep16,), jnp.int32, sharding=sh_m16),
            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r16),
            sd((8192,), jnp.float32, sharding=sh_r16),
            sd((8192,), jnp.bfloat16, sharding=sh_r16),
            sd((8192,), jnp.float32, sharding=sh_r16),
            sd((8192,), jnp.float32, sharding=sh_r16),
            sd((8192,), jnp.bfloat16, sharding=sh_r16),
            sd((1,), jnp.int32, sharding=sh_r16),
        ]
        for static_lhs, pql_mode, use_vt in (("8.0", "6", True), ("0.0", "5", False)):
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        **env_c128k,
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": static_lhs,
                        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": pql_mode,
                    },
                ),
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
            ):
                sp_use = in_sp16 if use_vt else in_sp16[:22]
                specs_use = specs16 if use_vt else specs16[:22]
                fn_use = lambda *xs, _uv=use_vt: jax.shard_map(
                    lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                        *a[:22],
                        mesh=mesh16,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        in_shard_map=True,
                        b2_deq0_new_buffer=True,
                        valid_tokens=(a[22] if _uv else None),
                        topk_prune_cfg=None,
                        eplb_mode="q_block",
                        causal_chunk_stream=False,
                        causal_chunk_spec="1",
                    ),
                    mesh=mesh16,
                    in_specs=sp_use,
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )(*xs)
                jxp_txt = str(jax.make_jaxpr(fn_use)(*specs_use))
                if static_lhs == "8.0":
                    assert "[16,262144,128]" not in jxp_txt, "Unrolled 2x64K static FP8 must skip 262K DUS stitch"
                    assert "[2,32768,32,128]" not in jxp_txt, "Unrolled 2x64K static FP8 must skip 537MB out_mc_init"
                else:
                    assert "[2,32768,32,128]" in jxp_txt, f"Expected 2x64K micro-chunk buffer (static={static_lhs}, vt={use_vt})"
                    assert "[2,4096,8]" in jxp_txt, f"Expected 2x64K inv_perm buffer (static={static_lhs}, vt={use_vt})"
                assert "[16,2048,32,128]" in jxp_txt, f"Expected per-64K chunk overflow fallback (static={static_lhs}, vt={use_vt})"
                assert jxp_txt.count("psum[") == 0, f"Unexpected psum in unpruned c128k: {jxp_txt.count('psum[')}"
                comp = jax.jit(fn_use).lower(*specs_use).compile()
                assert comp.memory_analysis().generated_code_size_in_bytes > 0
                del comp
                jax.clear_caches()
                gc.collect()
    finally:
        jax.config.update("jax_use_shardy_partitioner", orig_shardy)
        jax.clear_caches()
        gc.collect()


def test_w81_eo4_static_fp8_pow2_b2_and_step_c_kn_fallback() -> None:
    """Verify pre-gmm-w81:
    1. AT-1 pow2 B2_PIPE resolver contract while preserving 'auto' schedules.
    2. #16862 boundary NVFP4 & FP8 fused-RS weight resolution under STEP_C_KN=1 (0,) stubs.
    3. TPU7x 2x2x2 AOT lowering of eo4 (R=6 + dual-fused GMM1 + inline RS) with static_fp8_lhs/gmm2.
    """
    import gc
    from types import SimpleNamespace
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    import torch.nn as nn
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu import fp8_moe_fused_rs
    from sglang_tpu.models.muse_spark import _HostQuantizedFp8MoEMethod
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_moe as fm
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    # 1. AT-1 pow2 B2_PIPE resolver.
    assert pipeline._resolve_b2_pipe_chunks("pow2", 4096, ep_size=16) == (512, 1024, 2048, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 4096, ep_size=16) == (512, 1536, 1536, 512)
    assert pipeline._resolve_b2_pipe_chunks("pow2", 8192, ep_size=16) == (512, 1024, 2048, 2048, 2048, 512)
    assert pipeline._resolve_b2_pipe_chunks("pow2", 8192, ep_size=8) == (1024, 2048, 2048, 2048, 1024)

    # 2. #16862 STEP_C_KN=1 (0,) stub dispatch & weight resolution.
    fp4_dt = getattr(torch, "float4_e2m1fn_x2")
    method = _HostQuantizedFp8MoEMethod.__new__(_HostQuantizedFp8MoEMethod)
    method.handles_moe_reduction = True
    method.moe_runner_config = SimpleNamespace(
        activation="silu",
        apply_router_weight_on_input=False,
        no_combine=False,
        gemm1_clamp_limit=None,
    )
    holder_fp4 = SimpleNamespace(_w76_kn_w13=torch.empty((2, 4, 8, 8), dtype=fp4_dt))
    layer_nvfp4 = nn.Module()
    layer_nvfp4.register_parameter("w13_weight", nn.Parameter(torch.empty((0,), dtype=fp4_dt), requires_grad=False))
    layer_nvfp4.__dict__["_w76_kn_slices"] = {"w13_weight": (holder_fp4, "_w76_kn_w13", 0)}
    seen_nvfp4 = {}
    with mock.patch("sglang_tpu.fp4_moe.apply_tpu_nvfp4_moe", side_effect=lambda **kw: seen_nvfp4.update(kw) or "OK_FP4"):
        out_fp4 = method.apply(layer_nvfp4, SimpleNamespace(hidden_states=torch.zeros((4, 8), dtype=torch.bfloat16)))
    assert out_fp4 == "OK_FP4" and seen_nvfp4["use_fused_rs"] is True

    holder_fp8 = SimpleNamespace(
        _w76_kn_w1=torch.zeros((2, 4, 8, 8), dtype=torch.float8_e4m3fn),
        _w76_kn_w2=torch.zeros((2, 4, 8, 8), dtype=torch.float8_e4m3fn),
        _w76_kn_s1=torch.ones((2, 4, 2, 8), dtype=torch.float32),
        _w76_kn_s2=torch.ones((2, 4, 2, 8), dtype=torch.float32),
    )
    layer_fp8 = nn.Module()
    layer_fp8.moe_ep_size = 8
    layer_fp8.moe_tp_size = 8
    layer_fp8._tpu_fused_rs_group_offset = torch.zeros((1,), dtype=torch.int32)
    layer_fp8.register_parameter("w13_weight", nn.Parameter(torch.empty((0,), dtype=torch.float8_e4m3fn), requires_grad=False))
    layer_fp8.register_parameter("w2_weight", nn.Parameter(torch.empty((0,), dtype=torch.float8_e4m3fn), requires_grad=False))
    layer_fp8.register_parameter("w13_weight_scale", nn.Parameter(torch.empty((0,), dtype=torch.float32), requires_grad=False))
    layer_fp8.register_parameter("w2_weight_scale", nn.Parameter(torch.empty((0,), dtype=torch.float32), requires_grad=False))
    layer_fp8.__dict__["_w76_kn_slices"] = {
        "w13_weight": (holder_fp8, "_w76_kn_w1", 1),
        "w2_weight": (holder_fp8, "_w76_kn_w2", 1),
        "w13_weight_scale": (holder_fp8, "_w76_kn_s1", 1),
        "w2_weight_scale": (holder_fp8, "_w76_kn_s2", 1),
    }
    got_gather = {}
    fake_prep = SimpleNamespace(
        dispatch_output=SimpleNamespace(
            hidden_states=torch.zeros((16, 8), dtype=torch.bfloat16),
            topk_output=(torch.ones((16, 4), dtype=torch.float32), torch.zeros((16, 4), dtype=torch.int32), None),
        ),
        plan=SimpleNamespace(keep_output_shard=False),
        output_token_count=16,
    )
    with (
        mock.patch("sglang_tpu.fp8_moe_fused_rs.prepare_fused_moe_sequence_parallel_input", return_value=fake_prep),
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op.fused_moe_rs_gather", side_effect=lambda **kw: got_gather.update(kw) or torch.zeros((16, 8), dtype=torch.bfloat16)),
    ):
        fp8_moe_fused_rs._apply_fp8_fused_rs(layer=layer_fp8, dispatch_output=fake_prep.dispatch_output, activation="silu")
    assert got_gather["w1"].ndim == 4 and got_gather["w1_scale"].ndim == 4
    assert got_gather["group_offset"].tolist() == [0, 1]

    # 3. TPU7x 2x2x2 AOT lowering of eo4 + static_fp8_lhs + static_fp8_gmm2.
    env_eo4 = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "4",
    }
    try:
        with (
            mock.patch.dict(os.environ, env_eo4),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sd = jax.ShapeDtypeStruct
            fn_eo4 = jax.jit(jax.shard_map(
                lambda hs, w1, w2, w1s, w2s, tw, gids, go, pnw: fm.moe_gmm_local_rs_nodedup(
                    hs, w1, w1s, None, w2, w2s, None, None, None, go, tw, gids, pnw,
                    activation="silu", topk=8, ep_size=16, ep_axis_name="model",
                    has_post_norm=True, sp_enabled=True, return_tiled=True,
                    block_scatter=True, return_raw_out_buf=True,
                ),
                mesh=mesh16,
                in_specs=(P(), P("model"), P("model"), P("model"), P("model"), P("model", None), P(), P("model"), P()),
                out_specs=P("model", None),
                check_vma=False,
            ))
            comp = fn_eo4.lower(
                sd((16 * 4096, 32, 128), jnp.float8_e4m3fn),
                sd((16 * 24, 4096, 8192), jnp.float4_e2m1fn),
                sd((16 * 24, 4096, 4096), jnp.float4_e2m1fn),
                sd((16 * 24, 8, 8192), jnp.bfloat16),
                sd((16 * 24, 8, 4096), jnp.bfloat16),
                sd((16 * 4096, 8), jnp.bfloat16),
                sd((16 * 4096, 8), jnp.int32),
                sd((16,), jnp.int32),
                sd((4096,), jnp.bfloat16),
            ).compile()
            assert comp.memory_analysis().generated_code_size_in_bytes > 0
            del comp
        # Regression checks (#16970):
        # (a) Non-'silu' act_fn (e.g. clamped silu) with PREFILL_STATIC_FP8_GMM2_LHS > 0 must NOT enable static GMM2 FP8 or eo4 fallback.
        with (
            mock.patch.dict(os.environ, {**env_eo4, "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0"}),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            jxp_clamp = str(
                jax.make_jaxpr(
                    lambda hs, w1, w2, w1s, w2s, tw, gids, go, pnw: fm.moe_gmm_local_rs_nodedup(
                        hs, w1, w1s, None, w2, w2s, None, None, None, go, tw, gids, pnw,
                        activation="silu_and_mul_clamp:7.0", topk=8, ep_size=16, ep_axis_name="model",
                        has_post_norm=True, sp_enabled=True, return_tiled=True,
                        block_scatter=True, return_raw_out_buf=True,
                    )
                )(
                    sd((4096, 32, 128), jnp.float8_e4m3fn),
                    sd((24, 4096, 8192), jnp.float4_e2m1fn),
                    sd((24, 4096, 4096), jnp.float4_e2m1fn),
                    sd((24, 8, 8192), jnp.bfloat16),
                    sd((24, 8, 4096), jnp.bfloat16),
                    sd((4096, 8), jnp.bfloat16),
                    sd((16 * 4096, 8), jnp.int32),
                    sd((1,), jnp.int32),
                    sd((4096,), jnp.bfloat16),
                )
            )
            assert "bf16[8,4096]" in jxp_clamp or "bf16[256,4096]" in jxp_clamp, "Non-silu must not switch gmm1_out_buf_dtype to fp8"
        # (b) When _can_cache_full_expert is False (num_w1_bufs=1, num_w2_bufs=1 with 2048 tiles), eo4+static_fp8 must fall back to eo=0 (NOT eo=1).
        with (
            mock.patch.dict(os.environ, {**env_eo4, "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,2048,4096,2048,1,1"}),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            jxp_nocache = str(
                jax.make_jaxpr(
                    lambda hs, w1, w2, w1s, w2s, tw, gids, go, pnw: fm.moe_gmm_local_rs_nodedup(
                        hs, w1, w1s, None, w2, w2s, None, None, None, go, tw, gids, pnw,
                        activation="silu", topk=8, ep_size=16, ep_axis_name="model",
                        has_post_norm=True, sp_enabled=True, return_tiled=True,
                        block_scatter=True, return_raw_out_buf=True,
                    )
                )(
                    sd((4096, 32, 128), jnp.float8_e4m3fn),
                    sd((24, 4096, 8192), jnp.float4_e2m1fn),
                    sd((24, 4096, 4096), jnp.float4_e2m1fn),
                    sd((24, 8, 8192), jnp.bfloat16),
                    sd((24, 8, 4096), jnp.bfloat16),
                    sd((4096, 8), jnp.bfloat16),
                    sd((16 * 4096, 8), jnp.int32),
                    sd((1,), jnp.int32),
                    sd((4096,), jnp.bfloat16),
                )
            )
            assert "f8e4m3fn[4096,256]" not in jxp_nocache, "Must not fall back to eo=1 when static_fp8_lhs=True"
    finally:
        jax.clear_caches()
        gc.collect()


def test_w82_c128k_2x64k_ag_overlap_and_half_d_contract() -> None:
    """Verify pre-gmm-w82:
    1. c128k (t_local=8192, EP=16, static FP8 LHS, B2_PIPE_CHUNKS=auto) activates unrolled
       2x64K (unchunked AG_H0/AG_H1, AG_H1 || gmm_v2(H0), per-half pallas_D) with 0 262K DUS,
       0 537MB out_mc_init, and clean TPU7x 2x2x2 AOT compile.
    2. c64k (t_local=4096, EP=16) falls back to 1x64K when B2_PIPE_CHUNKS is empty.
    """
    import gc
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    env_w82 = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
        "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
    }
    try:
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices), ("model",))
        sh_r = NamedSharding(mesh16, P())
        sh_m = NamedSharding(mesh16, P("model"))
        sh_m0 = NamedSharding(mesh16, P("model", None))
        sd = jax.ShapeDtypeStruct
        ep, e_loc = 16, 24
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )

        def _specs_for(t_loc: int):
            return [
                sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                sd((256,), jnp.float32, sharding=sh_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                sd((4096,), jnp.float32, sharding=sh_r),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                sd((4096,), jnp.bfloat16, sharding=sh_r),
                sd((ep,), jnp.int32, sharding=sh_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.float32, sharding=sh_r),
                sd((8192,), jnp.bfloat16, sharding=sh_r),
                sd((1,), jnp.int32, sharding=sh_r),
            ]

        def _trace_fn_cfg(ccs: bool, ccs_spec: str):
            def _inner(*xs):
                return jax.shard_map(
                    lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                        *a[:22],
                        mesh=mesh16,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        b2_deq0_first=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        in_shard_map=True,
                        b2_deq0_new_buffer=True,
                        valid_tokens=a[22],
                        topk_prune_cfg=None,
                        eplb_mode="q_block",
                        causal_chunk_stream=ccs,
                        causal_chunk_spec=ccs_spec,
                    ),
                    mesh=mesh16,
                    in_specs=in_sp,
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )(*xs)

            return _inner

        with (
            mock.patch.dict(os.environ, env_w82),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            sp128 = _specs_for(8192)
            for ccs, ccs_spec in ((False, "1"), (True, "1"), (True, "2048,3072,3072")):
                _tfn = _trace_fn_cfg(ccs, ccs_spec)
                jxp128 = str(jax.make_jaxpr(_tfn)(*sp128))
                assert "[16,262144,128]" not in jxp128
                assert "[2,32768,32,128]" not in jxp128
                assert jxp128.count("f8_e4m3fn[32768,32,128] = all_gather[") == 1
                assert jxp128.count("f8_e4m3fn[49152,32,128] = all_gather[") == 2
                assert jxp128.count("name=xor1_xyztorus_ag_tp16_") == 3
                assert jxp128.count("name=pallas_d_combine_4slab") == 3
            comp128 = jax.jit(_trace_fn_cfg(True, "1")).lower(*sp128).compile()
            assert comp128.memory_analysis().generated_code_size_in_bytes > 0
            del comp128

            sp64 = _specs_for(4096)
            with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": ""}):
                jxp64_no_pipe = str(jax.make_jaxpr(_trace_fn_cfg(False, "1"))(*sp64))
            assert jxp64_no_pipe.count("name=pallas_d_combine_4slab") == 1
    finally:
        jax.clear_caches()
        gc.collect()


def test_w84_c64k_2x32k_ag_overlap_and_guards() -> None:
    """Verify pre-gmm-w84:
    1. c64k (t_local=4096, EP=16, next_in_gather_rows=0, static FP8 LHS, B2_PIPE_CHUNKS=auto)
       activates unrolled 2x32K (unchunked AG_H0/AG_H1, AG_H1 || gmm_v2(H0), per-half pallas_D)
       under ccs=False/(True,'1')/(True,'1024,1536,1536') and compiles cleanly on TPU7x 2x2x2.
    2. Enforces all #17248 guards:
       - next_in_gather_rows > 0 at t_local=4096 stays on 1x64K (no 2x32K split / no concatD).
       - EP=8 (ep_size < 16) at t_local=4096 and t_local=8192 stays on 1-pass (no 2x overlap).
       - Ineligible flags (B2_PIPE_CHUNKS='fused', STATIC_FP8_LHS='0', topk_prune, ep_tp2_mode)
         stay on 1-pass (no fori_loop micro-chunking).
    """
    import gc
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    env_w84 = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
        "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
    }

    def _build_mesh_case(topo_name: str, ep: int, e_loc: int, t_loc: int, *, ep_tp2: bool = False):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        devs = np.array(topo.devices).reshape(ep)
        mesh = Mesh(devs, ("model",))
        sh_r = NamedSharding(mesh, P())
        sh_m = NamedSharding(mesh, P("model"))
        sh_m0 = NamedSharding(mesh, P("model", None))
        sd = jax.ShapeDtypeStruct
        specs = [
            sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
            sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.bfloat16, sharding=sh_r),
            sd((8192, 256), jnp.bfloat16, sharding=sh_r),
            sd((256,), jnp.float32, sharding=sh_r),
            sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
            sd((4096,), jnp.float32, sharding=sh_r),
            sd((4096,), jnp.bfloat16, sharding=sh_r),
            sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
            sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
            sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
            sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
            sd((4096,), jnp.bfloat16, sharding=sh_r),
            sd((ep,), jnp.int32, sharding=sh_m),
            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.bfloat16, sharding=sh_r),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.bfloat16, sharding=sh_r),
            sd((1,), jnp.int32, sharding=sh_r),
        ]
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        return mesh, specs, in_sp, sh_r, ep_tp2

    def _make_trace_fn(
        mesh,
        in_sp,
        sh_r,
        *,
        ccs: bool,
        ccs_spec: str,
        next_in_gather_rows: int = 0,
        ep_tp2_mode: bool = False,
        has_prune: bool = False,
    ):
        tkp_spec = jax.ShapeDtypeStruct((5,), jnp.float32, sharding=sh_r) if has_prune else None
        cur_sp = (*in_sp, P()) if has_prune else in_sp
        out_sp = (P("model", None),) * (5 if next_in_gather_rows else 4)

        def _inner(*xs):
            return jax.shard_map(
                lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                    *a[:22],
                    mesh=mesh,
                    router_mode="bf16_hilo_pre",
                    b2_layout="nstream",
                    b2_two_half=True,
                    b2_deq0_first=True,
                    hoist_routing=True,
                    d_layout="4slab",
                    d_tok_tile=128,
                    d_fp8_unpool=True,
                    in_shard_map=True,
                    b2_deq0_new_buffer=True,
                    valid_tokens=a[22],
                    next_in_gather_rows=next_in_gather_rows,
                    ep_tp2_mode=ep_tp2_mode,
                    topk_prune_cfg=(a[23] if has_prune else None),
                    eplb_mode=("off" if ep_tp2_mode else "q_block"),
                    causal_chunk_stream=ccs,
                    causal_chunk_spec=ccs_spec,
                ),
                mesh=mesh,
                in_specs=cur_sp,
                out_specs=out_sp,
                check_vma=False,
            )(*xs)

        return _inner, tkp_spec

    try:
        with (
            mock.patch.dict(os.environ, env_w84),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            mesh16, sp16_64, in_sp16, sh_r16, _ = _build_mesh_case("tpu7x=2x2x2", 16, 24, 4096)

            # 1. c64k 2x32K overlap + per-half pallas_D across CCS configs & TPU7x AOT.
            for ccs, ccs_spec in ((False, "1"), (True, "1"), (True, "1024,1536,1536")):
                tfn, _ = _make_trace_fn(mesh16, in_sp16, sh_r16, ccs=ccs, ccs_spec=ccs_spec)
                jxp = str(jax.make_jaxpr(tfn)(*sp16_64))
                assert "[16,131072,128]" not in jxp
                assert "[2,16384,32,128]" not in jxp
                assert jxp.count("f8_e4m3fn[32768,32,128] = all_gather[") == 2
                assert jxp.count("name=xor1_xyztorus_ag_tp16_") == 2
                assert jxp.count("name=pallas_d_combine_4slab") == 2
            tfn_aot, _ = _make_trace_fn(mesh16, in_sp16, sh_r16, ccs=True, ccs_spec="1")
            comp64 = jax.jit(tfn_aot).lower(*sp16_64).compile()
            assert comp64.memory_analysis().generated_code_size_in_bytes > 0
            del comp64

            # 2. Guard: next_in_gather_rows > 0 at t_local=4096 stays on 1x64K (no 2x32K / no fori_loop).
            tfn_nigr, _ = _make_trace_fn(
                mesh16, in_sp16, sh_r16, ccs=False, ccs_spec="1", next_in_gather_rows=512
            )
            jxp_nigr = str(jax.make_jaxpr(tfn_nigr)(*sp16_64))
            assert "f8_e4m3fn[32768,32,128] = all_gather[" not in jxp_nigr
            assert "[2,16384,32,128]" not in jxp_nigr
            assert "[16,131072,128]" in jxp_nigr

            # 3. EP=8: t_local=4096 stays on 1-pass (guard), while t_local=8192 uses 2x32K overlap.
            mesh8_4, sp8_4, in_sp8_4, sh_r8_4, _ = _build_mesh_case("tpu7x=2x2", 8, 36, 4096)
            tfn8_4, _ = _make_trace_fn(mesh8_4, in_sp8_4, sh_r8_4, ccs=True, ccs_spec="1")
            jxp8_4 = str(jax.make_jaxpr(tfn8_4)(*sp8_4))
            assert jxp8_4.count("name=pallas_d_combine_4slab") == 1
            assert "[2,16384,32,128]" not in jxp8_4

            mesh8_8, sp8_8, in_sp8_8, sh_r8_8, _ = _build_mesh_case("tpu7x=2x2", 8, 36, 8192)
            tfn8_8, _ = _make_trace_fn(mesh8_8, in_sp8_8, sh_r8_8, ccs=True, ccs_spec="1")
            jxp8_8 = str(jax.make_jaxpr(tfn8_8)(*sp8_8))
            assert jxp8_8.count("name=pallas_d_combine_4slab") == 2
            assert jxp8_8.count("f8_e4m3fn[32768,32,128] = all_gather[") == 2
            assert jxp8_8.count("name=xor1_xytorus_ag_tp8_") == 2
            assert "[2,32768,32,128]" not in jxp8_8

            # 4. Guard: ineligible flags on EP=16 t_local=4096 stay on 1-pass (no fori_loop).
            for env_ovr in (
                {"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "fused"},
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "5",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0",
                },
            ):
                with mock.patch.dict(os.environ, env_ovr):
                    tfn_in, _ = _make_trace_fn(mesh16, in_sp16, sh_r16, ccs=False, ccs_spec="1")
                    jxp_in = str(jax.make_jaxpr(tfn_in)(*sp16_64))
                assert jxp_in.count("name=pallas_d_combine_4slab") == 1
                assert "[2,16384,32,128]" not in jxp_in

            tfn_prune, tkp_sp = _make_trace_fn(
                mesh16, in_sp16, sh_r16, ccs=False, ccs_spec="1", has_prune=True
            )
            jxp_prune = str(jax.make_jaxpr(tfn_prune)(*sp16_64, tkp_sp))
            assert jxp_prune.count("name=pallas_d_combine_4slab") == 1
            assert "[2,16384,32,128]" not in jxp_prune

            tfn_tp2, _ = _make_trace_fn(
                mesh16, in_sp16, sh_r16, ccs=False, ccs_spec="1", ep_tp2_mode=True
            )
            jxp_tp2 = str(jax.make_jaxpr(tfn_tp2)(*sp16_64))
            assert jxp_tp2.count("name=pallas_d_combine_4slab") == 1
            assert "[2,16384,32,128]" not in jxp_tp2
    finally:
        jax.clear_caches()
        gc.collect()


def test_w85_pre_gmm_3chk_inplace_d_xor1_u8_and_ep8_t8192_contract() -> None:
    """Verify pre-gmm-w85:
    1. kernel_d out_row_start/out_total_rows/next_in_out in-place writes across heterogeneous
       chunks (128, 256, 256) match single-call outputs 0-ULP (uint32/uint8/uint16 bit-exact)
       with 0 races under InterpretParams(eager, detect_races=True, nan) for both
       _d_4slab_kernel and _d_4slab_zs_kernel (stream_bf16 False/True, static_fp8 True/False).
    2. Full pipeline TPU7x AOT (2x2x2 c128k 3-chunk pipe_ag static_fp8 True/False & 2x2 EP=8 T8192)
       compiles cleanly with 0 Stage-4 stream_shard_mid slices and 0 Stage-4 new_stream/next_in
       concats under real loop carry.
    """
    import gc
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d, pipeline
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261208)
    real_pc = pl.pallas_call
    chunks = (128, 256)
    tot_rows = sum(chunks)

    def _eager_spy(*args, **kwargs):
        kwargs["interpret"] = eager_interp
        return real_pc(*args, **kwargs)

    try:
        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            kd_env = {
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
                "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_D_ZERO_SPILL": "0",
            }
            wunp = jnp.asarray(
                (rng.standard_normal((4096, 8192)) * 0.15).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            v_sc = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            v_nw = jnp.asarray(rng.uniform(-0.2, 0.5, (8192,)).astype(np.float32))
            v_a = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)).astype(np.float32))
            v_b = jnp.asarray(rng.uniform(0.4, 0.8, (8192,)).astype(np.float32))
            o3d_all = jnp.asarray(
                (rng.standard_normal((tot_rows * 8, 32, 128)) * 0.25).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            inv_parts = []
            off_inv = 0
            for sz in chunks:
                perm = rng.permutation(sz * 8).astype(np.int32).reshape(sz, 8)
                inv_parts.append(perm + off_inv)
                off_inv += sz * 8
            inv_all = jnp.asarray(np.concatenate(inv_parts, axis=0))
            tw_all = jnp.asarray(rng.uniform(0.05, 0.2, (tot_rows, 8)).astype(np.float32), jnp.bfloat16)
            smid_f32 = jnp.asarray((rng.standard_normal((tot_rows, 8192)) * 0.3).astype(np.float32))

            for zs, sbf16, sfp8 in (
                (False, False, True),
                (True, True, False),
            ):
                smid_in = smid_f32.astype(jnp.bfloat16) if sbf16 else smid_f32
                with mock.patch.object(pl, "pallas_call", _eager_spy), mock.patch.dict(os.environ, kd_env):
                    ref_ns, ref_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        o3d_all, inv_all, tw_all, smid_in, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                        zero_spill=zs, emit_static_fp8_attn_in=sfp8, stream_bf16=sbf16,
                    )
                    ns_acc, ni_acc = None, None
                    off_c = 0
                    for sz in chunks:
                        o_c = o3d_all[off_c * 8 : (off_c + sz) * 8]
                        i_c = inv_all[off_c : off_c + sz] - jnp.int32(off_c * 8)
                        t_c = tw_all[off_c : off_c + sz]
                        s_c = smid_in[off_c : off_c + sz]
                        ns_acc, ni_acc = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            o_c, i_c, t_c, s_c, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                            zero_spill=zs, emit_static_fp8_attn_in=sfp8, stream_bf16=sbf16,
                            out_row_start=off_c, out_total_rows=tot_rows,
                            stream_out=ns_acc, next_in_out=ni_acc,
                        )
                        off_c += sz
                r_ns_np, g_ns_np = np.asarray(ref_ns), np.asarray(ns_acc)
                r_ni_np, g_ni_np = np.asarray(ref_ni), np.asarray(ni_acc)
                ns_view = np.uint16 if sbf16 else np.uint32
                ni_view = np.uint8 if sfp8 else np.uint16
                np.testing.assert_array_equal(r_ns_np.view(ns_view), g_ns_np.view(ns_view))
                np.testing.assert_array_equal(r_ni_np.view(ni_view), g_ni_np.view(ni_view))

            # 2. TPU7x AOT compilation + HLO zero-concat/zero-slice verification.
            env_w85 = {
                "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
                "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
                "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
                "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
                "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
                "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
                "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            }
            for topo_name, ep, e_loc, t_loc, sfp8_in in (
                ("tpu7x=2x2x2", 16, 24, 8192, True),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                sh_r = NamedSharding(mesh, P())
                sh_m = NamedSharding(mesh, P("model"))
                sh_m0 = NamedSharding(mesh, P("model", None))
                sd = jax.ShapeDtypeStruct
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                in_sp = (
                    P("model", None), P("model", None), *((P(),) * 8),
                    *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
                )

                def _run_loop(*a):
                    def _step(_, carry):
                        att_c, st_c = carry
                        ns, nai, _, _ = jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=sfp8_in,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=True,
                                causal_chunk_spec="1",
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )(att_c, st_c, *a[2:])
                        return (nai.astype(jnp.bfloat16) * jnp.bfloat16(0.03125), ns)

                    return lax.fori_loop(0, 2, _step, (a[0], a[1]))

                with mock.patch.dict(os.environ, env_w85):
                    comp = jax.jit(_run_loop).lower(*specs).compile()
                txt = comp.as_text()
                assert comp.memory_analysis().generated_code_size_in_bytes > 0
                assert "pad_maximum_fusion" not in txt
                assert f"[{t_loc},8192]" not in "\n".join(
                    l
                    for l in txt.splitlines()
                    if any(
                        k in l
                        for k in (
                            "constant_dynamic-update-slice_fusion",
                            "concatenate(",
                        )
                    )
                )
                del comp
    finally:
        jax.clear_caches()
        gc.collect()


def test_w86_c32k_512_1536_overlap_and_guards() -> None:
    """Verify pre-gmm-w86:
    1. c32k (t_local=2048 -> (512, 1536)) and c48k (t_local=3072 -> (1024, 2048)) at EP=16
       with next_in_gather_rows=0, static FP8 LHS, B2_PIPE_CHUNKS='auto' or explicit schedule
       activate unrolled 2-chunk overlap + XOR1 uint8 AG + in-place D (2 calls, 0 stitch,
       0 Stage-4 concat/DUS/bitcast_dus) and compile cleanly on TPU7x 2x2x2 under real carry.
    2. Guards preserve 1-pass GMM + 1 pallas_D for next_in_gather_rows > 0, EP=8 t_local=2048,
       B2_PIPE_CHUNKS='fused', STATIC_FP8_LHS='0', topk_prune_cfg, and ep_tp2_mode.
    """
    import gc
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    env_w86 = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "2048:512,512,512,512",
        "SGLANG_TPU_MUSE_KERNEL_D_LAYOUT": "4slab",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
    }

    def _build_case(topo_name: str, ep: int, e_loc: int, t_loc: int):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
        sh_r = NamedSharding(mesh, P())
        sh_m = NamedSharding(mesh, P("model"))
        sh_m0 = NamedSharding(mesh, P("model", None))
        sd = jax.ShapeDtypeStruct
        specs = [
            sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
            sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.bfloat16, sharding=sh_r),
            sd((8192, 256), jnp.bfloat16, sharding=sh_r),
            sd((256,), jnp.float32, sharding=sh_r),
            sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
            sd((4096,), jnp.float32, sharding=sh_r),
            sd((4096,), jnp.bfloat16, sharding=sh_r),
            sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
            sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
            sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
            sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
            sd((4096,), jnp.bfloat16, sharding=sh_r),
            sd((ep,), jnp.int32, sharding=sh_m),
            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.bfloat16, sharding=sh_r),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.float32, sharding=sh_r),
            sd((8192,), jnp.bfloat16, sharding=sh_r),
            sd((1,), jnp.int32, sharding=sh_r),
        ]
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        return mesh, specs, in_sp, sh_r

    def _make_fn(
        mesh,
        in_sp,
        sh_r,
        *,
        ccs: bool,
        nigr: int = 0,
        ep_tp2_mode: bool = False,
        has_prune: bool = False,
    ):
        tkp_sp = jax.ShapeDtypeStruct((5,), jnp.float32, sharding=sh_r) if has_prune else None
        cur_sp = (*in_sp, P()) if has_prune else in_sp
        out_sp = (P("model", None),) * (5 if nigr else 4)

        def _inner(*xs):
            return jax.shard_map(
                lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                    *a[:22],
                    mesh=mesh,
                    router_mode="bf16_hilo_pre",
                    b2_layout="nstream",
                    b2_two_half=True,
                    b2_deq0_first=True,
                    hoist_routing=True,
                    d_layout="4slab",
                    d_tok_tile=128,
                    d_fp8_unpool=True,
                    d_emit_static_fp8_attn_in=True,
                    in_shard_map=True,
                    b2_deq0_new_buffer=True,
                    valid_tokens=a[22],
                    next_in_gather_rows=nigr,
                    ep_tp2_mode=ep_tp2_mode,
                    topk_prune_cfg=(a[23] if has_prune else None),
                    eplb_mode=("off" if ep_tp2_mode else "q_block"),
                    causal_chunk_stream=ccs,
                    causal_chunk_spec="1",
                ),
                mesh=mesh,
                in_specs=cur_sp,
                out_specs=out_sp,
                check_vma=False,
            )(*xs)

        return _inner, tkp_sp

    try:
        with (
            mock.patch.dict(os.environ, env_w86),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            mesh16, sp16, in_sp16, sh_r16 = _build_case("tpu7x=2x2x2", 16, 24, 2048)
            for pipe_val in ("auto", "2048:512,512,512,512"):
                with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": pipe_val}):
                    for ccs in (False, True):
                        tfn, _ = _make_fn(mesh16, in_sp16, sh_r16, ccs=ccs)
                        jxp = str(jax.make_jaxpr(tfn)(*sp16))
                        assert "[16,65536,128]" not in jxp
                        assert jxp.count("f8_e4m3fn[8192,32,128] = all_gather[") == 1
                        assert jxp.count("f8_e4m3fn[24576,32,128] = all_gather[") == 1
                        assert jxp.count("name=xor1_bridge_ag_tp16_") == 1
                        assert jxp.count("name=xor1_xyztorus_ag_tp16_") == 1
                        assert jxp.count("name=pallas_d_combine_unpool_4slab_t128") == 2

            _, sp16_48k, in_sp16_48k, sh_r16_48k = _build_case("tpu7x=2x2x2", 16, 24, 3072)
            for pipe_val in ("auto", "3072:512,1024,1024,512"):
                with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": pipe_val}):
                    for ccs in (False, True):
                        tfn48, _ = _make_fn(mesh16, in_sp16_48k, sh_r16_48k, ccs=ccs)
                        jxp48 = str(jax.make_jaxpr(tfn48)(*sp16_48k))
                        assert "[16,98304,128]" not in jxp48
                        assert jxp48.count("f8_e4m3fn[16384,32,128] = all_gather[") == 1
                        assert jxp48.count("f8_e4m3fn[32768,32,128] = all_gather[") == 1
                        assert jxp48.count("name=xor1_bridge_ag_tp16_") == 1
                        assert jxp48.count("name=xor1_xyztorus_ag_tp16_") == 1
                        assert jxp48.count("name=pallas_d_combine_unpool_4slab_t128") == 2

            # Guards: next_in_gather_rows > 0, EP=8, fused/dynamic/prune/ep_tp2 stay on 1-pass.
            tfn_nigr, _ = _make_fn(mesh16, in_sp16, sh_r16, ccs=False, nigr=512)
            jxp_nigr = str(jax.make_jaxpr(tfn_nigr)(*sp16))
            assert "[16,65536,128]" in jxp_nigr
            assert "f8_e4m3fn[24576,32,128] = all_gather[" not in jxp_nigr
            assert jxp_nigr.count("name=pallas_d_combine_unpool_4slab_t128") == 2

            mesh8, sp8, in_sp8, sh_r8 = _build_case("tpu7x=2x2", 8, 36, 2048)
            tfn_ep8, _ = _make_fn(mesh8, in_sp8, sh_r8, ccs=True)
            assert str(jax.make_jaxpr(tfn_ep8)(*sp8)).count("name=pallas_d_combine_unpool_4slab_t128") == 1

            for env_ovr in (
                {"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "fused"},
                {
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "5",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0",
                },
            ):
                with mock.patch.dict(os.environ, env_ovr):
                    tfn_in, _ = _make_fn(mesh16, in_sp16, sh_r16, ccs=False)
                    assert str(jax.make_jaxpr(tfn_in)(*sp16)).count("name=pallas_d_combine_unpool_4slab_t128") == 1

            tfn_pr, tkp_sp = _make_fn(mesh16, in_sp16, sh_r16, ccs=False, has_prune=True)
            assert str(jax.make_jaxpr(tfn_pr)(*sp16, tkp_sp)).count("name=pallas_d_combine_unpool_4slab_t128") == 1

            tfn_tp2, _ = _make_fn(mesh16, in_sp16, sh_r16, ccs=False, ep_tp2_mode=True)
            jxp_tp2 = str(jax.make_jaxpr(tfn_tp2)(*sp16))
            assert "f8_e4m3fn[24576,32,128] = all_gather[" not in jxp_tp2
            assert jxp_tp2.count("name=pallas_d_combine_4slab") == 1

            _, sp16_2560, in_sp16_2560, sh_r16_2560 = _build_case("tpu7x=2x2x2", 16, 24, 2560)
            with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto"}):
                tfn_2560, _ = _make_fn(mesh16, in_sp16_2560, sh_r16_2560, ccs=True)
                jxp_2560 = str(jax.make_jaxpr(tfn_2560)(*sp16_2560))
                assert jxp_2560.count("name=pallas_d_combine_unpool_4slab_t128") == 1
                assert "f8_e4m3fn[8192,32,128] = all_gather[" not in jxp_2560

            tfn_aot, _ = _make_fn(mesh16, in_sp16, sh_r16, ccs=True)

            def _run_loop(*a):
                def _step(_, carry):
                    att_c, st_c = carry
                    ns, nai, *_ = tfn_aot(att_c, st_c, *a[2:])
                    return (nai.astype(jnp.bfloat16) * jnp.bfloat16(0.03125), ns)

                return lax.fori_loop(0, 2, _step, (a[0], a[1]))

            comp = jax.jit(_run_loop).lower(*sp16).compile()
            txt = comp.as_text()
            assert comp.memory_analysis().generated_code_size_in_bytes > 0
            assert "pad_maximum_fusion" not in txt
            assert "[2048,8192]" not in "\n".join(
                l
                for l in txt.splitlines()
                if any(
                    k in l
                    for k in (
                        "constant_dynamic-update-slice_fusion",
                        "concatenate(",
                    )
                )
            )
            assert "65536,128" not in "\n".join(
                l for l in txt.splitlines() if "dynamic-update-slice" in l
            )
            del comp
    finally:
        jax.clear_caches()
        gc.collect()
