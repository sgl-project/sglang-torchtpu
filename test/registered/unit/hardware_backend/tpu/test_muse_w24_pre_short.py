# SPDX-License-Identifier: Apache-2.0
"""Wave-24 pre-short-w2 unit, CPU-interpret, and TPU7x AOT tests for kernel_a1 Ulysses 2D-grid orthogonal A2A."""

from __future__ import annotations

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, PartitionSpec as P

from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1, kernel_a3
from sglang_tpu.pallas_export import tpu_info_for_cpu_export


class TestMuseW24PreShort(unittest.TestCase):
    def test_w24_ulysses_grid2d_orthogonal_aot_tp16_and_tp8(self):
        """TPU7x AOT compile & name verification across TP=16 (2x2x2) and TP=8 (2x2x1)."""
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        k_dim, q_size, kv_cols, n_dim = 8192, 512, 128, 8192
        qkv_cols = q_size + kv_cols

        expected_tp16 = [
            (512, "pallas_a1_ulysses_qkvg_async_a2a_c512_q512_kv128_tb512_ns16"),
            (1024, "pallas_a1_ulysses_qkvg_async_a2a_c1024_q512_kv128_tb1024_ns16"),
            (1536, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb1536_ns8"),
            (2048, "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb2048_ns8"),
            (3072, "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb768_ns16"),
            (4096, "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb2048_ns8"),
        ]
        for c_k, exp_name in expected_tp16:
            with self.subTest(tp=16, c_k=c_k):
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _fn(x, wq, wqs, wg, wgs, cs, sn):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0],
                            sn[0],
                            h_q_local=8,
                            h_kv_local=1,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _fn,
                            mesh=mesh16,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 16, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 16, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((16, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 1, n_dim), jnp.float32),
                        jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, lowered.as_text("stablehlo"))
                    self.assertIsNotNone(lowered.compile())

        # Also verify TP=8 (2x2x1) orthogonal path compiles cleanly for h_kv_local in (1, 2).
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        for h_kv in (1, 2):
            with self.subTest(tp=8, h_kv=h_kv):
                kv_c = 2 * h_kv * 64
                qkv_c = 512 + kv_c
                c_k = 1024
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _fn8(x, wq, wqs, wg, wgs, cs, sn, _hkv=h_kv):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0],
                            sn[0],
                            h_q_local=8,
                            h_kv_local=_hkv,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered8 = jax.jit(
                        jax.shard_map(
                            _fn8,
                            mesh=mesh8,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, k_dim, qkv_c), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, 1, qkv_c), jnp.float32),
                        jax.ShapeDtypeStruct((8, k_dim, 8 * 512), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 1, 8 * 512), jnp.float32),
                        jax.ShapeDtypeStruct((8, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((8, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(
                        f"pallas_a1_ulysses_qkvg_async_a2a_c{c_k}_q512_kv{kv_c}_tb1024_ns8",
                        lowered8.as_text("stablehlo"),
                    )
                    self.assertIsNotNone(lowered8.compile())

    def test_w24_ulysses_grid2d_orthogonal_cpu_interpret_parity(self):
        """Race-detect eager CPU interpret 0-ULP parity across TP=16, TP=8, multi-block, and slot recycling."""
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16, "Need >=16 host CPU devices for TP=16 interpret test")
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )

        cases = [
            ("tp16_c256_ns8", 16, 256, 2, 1, 128, 8),
            ("tp16_c256_ns16", 16, 256, 2, 1, 128, 16),
            ("tp8_c256_hkv2_ns4", 8, 256, 2, 2, 128, 4),
            ("tp2_c1536_2blk_ns1", 2, 1536, 2, 2, 128, 1),
        ]
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        for label, tp_deg, c_k, h_q, h_kv, k_dim, max_q_slots in cases:
            with self.subTest(case=label):
                mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size

                key = jax.random.PRNGKey(2400 + tp_deg * 17 + max_q_slots)
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (tp_deg * c_k, k_dim), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (tp_deg, k_dim, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (k_dim, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                cs, sn = jnp.cos(ang), jnp.sin(ang)

                in_sp = (
                    P("model", None),
                    P(None, None, None),
                    P(None, None, None),
                    P(None, None),
                    P(None, None),
                    P("model", None),
                    P("model", None),
                )
                out_sp = (P("model", None, None), P("model", None, None), P("model", None))

                def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_, sn_, h_q_local=h_q, h_kv_local=h_kv
                    )
                    q_a2a = lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return q_a2a, kv_a2a, g_loc

                def _cand(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_,
                        wq_,
                        wqs_,
                        wg_,
                        wgs_,
                        cs_,
                        sn_,
                        h_q_local=h_q,
                        h_kv_local=h_kv,
                        tp_axis="model",
                        max_q_slots=max_q_slots,
                    )

                try:
                    pl.pallas_call = _interp_pallas_call
                    q0, kv0, g0 = jax.shard_map(
                        _ref, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(float(jnp.max(jnp.abs(q0.astype(jnp.float32) - q1.astype(jnp.float32)))), 0.0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)

    def test_w24_1way_hkv1_single_f8code_and_ulysses_2blk_2048_parity(self):
        """Race-detect CPU interpret 0-ULP parity for 1-way h_kv=1 single-_f8_code_u32 & 2-blk t_blk=2048 Ulysses."""
        devs = jax.devices("cpu")
        interp_ul = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_1way_pc(*args, **kwargs):
            kwargs["interpret"] = True
            return orig_pallas_call(*args, **kwargs)

        def _interp_ul_pc(*args, **kwargs):
            kwargs.setdefault("interpret", interp_ul)
            return orig_pallas_call(*args, **kwargs)

        # 1. pallas_a1_chunk_1way h_kv_local=1 rpa_layout={True, False} with unit and non-unit k_scale/v_scale
        for rpa_layout in (True, False):
            for k_sc, v_sc in ((1.0, 1.0), (0.5, 0.25)):
                with self.subTest(oneway_rpa=rpa_layout, k_sc=k_sc, v_sc=v_sc):
                    tp_deg, h_sub, k_dim, h_q, h_kv = 2, 128, 128, 4, 1
                    n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(2491 + int(rpa_layout)), 3)
                    x = (jax.random.normal(k1, (tp_deg, h_sub, k_dim), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                    w = (jax.random.normal(k2, (k_dim, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wsc = jnp.ones((1, n_dim), jnp.float32) * 0.05
                    ang = jax.random.uniform(k3, (tp_deg, h_sub, 128), jnp.float32) * 3.14
                    cs, sn = jnp.cos(ang), jnp.sin(ang)

                    def _ref(x_, w_, s_, c_, si_):
                        return kernel_a1.pallas_a1_chunk_1way(
                            x_, w_, s_, c_, si_, (jnp.empty((tp_deg, h_sub, h_q // 2, 2, 128) if rpa_layout else (tp_deg, h_sub, h_q * 64), jnp.bfloat16),
                                                   jnp.empty((tp_deg, h_sub, h_q * 64), jnp.bfloat16),
                                                   jnp.empty((tp_deg, h_sub, 4, 128) if rpa_layout else (tp_deg, h_sub, 2 * h_kv * 64), jnp.float8_e4m3fn)),
                            t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv,
                            rpa_layout=rpa_layout, mode="all", k_scale=k_sc, v_scale=v_sc, tm=128,
                        )

                    def _cand(x_, w_, s_, c_, si_):
                        return kernel_a1.pallas_a1_chunk_1way(
                            x_, w_, s_, c_, si_, None,
                            t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv,
                            rpa_layout=rpa_layout, mode="all", k_scale=k_sc, v_scale=v_sc, tm=128,
                        )

                    try:
                        pl.pallas_call = _interp_1way_pc
                        with mock.patch(
                            "jax.experimental.pallas.tpu.roll",
                            side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
                        ):
                            q0, g0, kv0 = _ref(x, w, wsc, cs, sn)
                            q1, g1, kv1 = _cand(x, w, wsc, cs, sn)
                    finally:
                        pl.pallas_call = orig_pallas_call

                    self.assertEqual(float(jnp.max(jnp.abs(q0.astype(jnp.float32) - q1.astype(jnp.float32)))), 0.0)
                    self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
                    self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)

        # 2. Multi-block t_blk=2048 (c_k=4096 -> num_blk=2) and use_native_x (c_k=3072 -> t_blk=768, num_blk=4) CPU interpret 0-ULP parity
        for tp_deg, c_k, max_q_slots in ((2, 4096, 2), (4, 3072, 4)):
            with self.subTest(multi_blk_c_k=c_k, tp=tp_deg):
                h_q, h_kv, k_dim = 2, 1, 128
                mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
                k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(2499 + c_k), 4)
                x = (jax.random.normal(k1, (tp_deg * c_k, k_dim), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (tp_deg, k_dim, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (k_dim, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                cs, sn = jnp.cos(ang), jnp.sin(ang)
                in_sp = (P("model", None), P(None, None, None), P(None, None, None), P(None, None), P(None, None), P("model", None), P("model", None))
                out_sp = (P("model", None, None), P("model", None, None), P("model", None))

                def _ref_mb(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_, sn_, h_q_local=h_q, h_kv_local=h_kv
                    )
                    return (
                        lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False),
                        lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False),
                        kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_),
                    )

                try:
                    pl.pallas_call = _interp_ul_pc
                    q0, kv0, g0 = jax.shard_map(
                        _ref_mb, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        lambda x_, wq_, wqs_, wg_, wgs_, cs_, sn_: kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x_, wq_, wqs_, wg_, wgs_, cs_, sn_, h_q_local=h_q, h_kv_local=h_kv, tp_axis="model", max_q_slots=max_q_slots,
                        ),
                        mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call
                self.assertEqual(float(jnp.max(jnp.abs(q0.astype(jnp.float32) - q1.astype(jnp.float32)))), 0.0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)

    def test_w25_kernel_a3_tp8_and_ulysses_aot(self):
        """TPU7x AOT compile & name verification for pre-short-w5 kernel_a3 optimizations."""
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for t_sh, exp_tag in (
                (1024, "pallas_a3_wo_v16_opt_bn2048"),
                (2048, "pallas_a3_wo_v16_opt_bn2048"),
                (3072, "pallas_a3_wo_v16_opt_bn2048_r2"),
                (4096, "pallas_a3_wo_v16_opt_bn1024_r2"),
            ):
                with self.subTest(tp8_t_shard=t_sh):
                    jax.clear_caches()
                    sm = jax.shard_map(
                        lambda q, w, s: kernel_a3.pallas_option3d_zero_copy9_persrc_async_a2a_wo_3d_static_fp8(
                            q.squeeze(0), w.squeeze(0), s.squeeze(0),
                            tp_axis="model", opt_wo=True, vmem_limit_mb=63,
                        ),
                        mesh=mesh8,
                        in_specs=(P("model"), P("model"), P("model")),
                        out_specs=P("model", None),
                        check_vma=False,
                    )
                    lowered = jax.jit(sm).trace(
                        jax.ShapeDtypeStruct((8, 8, t_sh, 1024), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, 1024, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 1, 8192), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, lowered.as_text("stablehlo"))
                    lowered.compile()

            for chunks, exp_tag in (
                ((1024, 1024), "pallas_a3_wo_2chunk_c1024_1024_bn2048"),
                ((1024, 2048), "pallas_a3_wo_2chunk_c1024_2048_bn2048_r2"),
            ):
                with self.subTest(tp8_2chunk=chunks):
                    jax.clear_caches()
                    sm_2c = jax.shard_map(
                        lambda q0, q1, w, s: kernel_a3.pallas_option3d_2chunk_async_a2a_wo_3d_static_fp8(
                            q0.squeeze(0), q1.squeeze(0), w.squeeze(0), s.squeeze(0),
                            tp_axis="model", vmem_limit_mb=63,
                        ),
                        mesh=mesh8,
                        in_specs=(P("model"),) * 4,
                        out_specs=P("model", None),
                        check_vma=False,
                    )
                    lowered = jax.jit(sm_2c).trace(
                        jax.ShapeDtypeStruct((8, 8, chunks[0], 1024), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, chunks[1], 1024), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, 1024, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 1, 8192), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, lowered.as_text("stablehlo"))
                    lowered.compile()

            jax.clear_caches()
            low_norm = jax.jit(
                jax.shard_map(
                    lambda r: kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(r[0])[None],
                    mesh=mesh16,
                    in_specs=(P("model"),),
                    out_specs=P("model"),
                    check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((16, 24576, 512), jnp.bfloat16)
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_ulysses_norm_fp8_c24576_q512_tm2048", low_norm.as_text("stablehlo"))
            low_norm.compile()

            for ck in (1024, 1536, 2048):
                with self.subTest(ulysses_gate_wo_ck=ck):
                    jax.clear_caches()
                    low_gw = jax.jit(
                        jax.shard_map(
                            lambda a, g, w, s: kernel_a3.pallas_ulysses_gate_fuse_wo(a[0], g[0], w[0], s[0])[None],
                            mesh=mesh16,
                            in_specs=(P("model"),) * 4,
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, 16, ck, 512), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, ck, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(f"pallas_ulysses_gate_wo_c{ck}_q512_bn1024", low_gw.as_text("stablehlo"))
                    low_gw.compile()

    def test_w25_kernel_a3_race_detect_interpret_parity(self):
        """Race-detect CPU interpret 0-ULP parity for pre-short-w5 kernel_a3 optimizations."""
        cpus = jax.devices("cpu")
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pc = pl.pallas_call

        def _interp_pc(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pc(*args, **kwargs)

        try:
            pl.pallas_call = _interp_pc

            # 1. pallas_ulysses_norm_fp8_for_rev_a2a tm=2048 vs tm=512
            k1, k2, k3 = jax.random.split(jax.random.PRNGKey(2501), 3)
            raw = jax.random.normal(k1, (2048, 256), jnp.bfloat16)
            n_ref = kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(raw, tm=512)
            n_cand = kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(raw)
            self.assertEqual(int(jnp.sum(n_ref.view(jnp.uint8) != n_cand.view(jnp.uint8))), 0)

            raw_3d = jax.random.normal(k2, (2, 4096, 256), jnp.bfloat16)
            r_ref = kernel_a3.pallas_ulysses_norm_fp8_range(raw_3d, 0, 2048, tm=512)
            r_cand = kernel_a3.pallas_ulysses_norm_fp8_range(raw_3d, 0, 2048)
            self.assertEqual(int(jnp.sum(r_ref.view(jnp.uint8) != r_cand.view(jnp.uint8))), 0)

            # 2. pallas_ulysses_gate_fuse_wo (j=0 overlap + eff_bm_w) across n_tiles_w in (1, 2) and n_tiles_g in (1, 2)
            for ck, n_dim in ((128, 256), (512, 256), (512, 512)):
                with self.subTest(gate_wo_ck=ck, n_dim=n_dim):
                    tp_d, q_loc = 2, 128
                    k_dim = tp_d * q_loc
                    a_3d = (jax.random.normal(k1, (tp_d, ck, q_loc), jnp.float32) * 1.5).astype(jnp.float8_e4m3fn)
                    g_2d = jax.random.normal(k2, (ck, k_dim), jnp.bfloat16)
                    w_2d = (jax.random.normal(k3, (k_dim, n_dim), jnp.float32) * 0.2).astype(jnp.float8_e4m3fn)
                    ws_2d = jax.random.uniform(k1, (1, n_dim), jnp.float32, 0.02, 0.05)

                    qf_ref = kernel_a3.pallas_ulysses_gate_fuse(a_3d, g_2d, input_is_prescaled=True)
                    o_ref = kernel_a3.pallas_ulysses_wo_local(qf_ref, w_2d, ws_2d, bm=256, bn=256)
                    o_wo512 = kernel_a3.pallas_ulysses_wo_local(qf_ref, w_2d, ws_2d, bn=256)
                    o_gw = kernel_a3.pallas_ulysses_gate_fuse_wo(a_3d, g_2d, w_2d, ws_2d, bm_g=256, bn=256)
                    self.assertEqual(float(jnp.max(jnp.abs(o_wo512.astype(jnp.float32) - o_ref.astype(jnp.float32)))), 0.0)
                    self.assertEqual(float(jnp.max(jnp.abs(o_gw.astype(jnp.float32) - o_ref.astype(jnp.float32)))), 0.0)

            # 3. TP=4 num_t_half=2 (t_shard=2048) defer_half1_step vs explicit stage_sends_mode=0 (zero_copy9 & 2chunk)
            if len(cpus) >= 4:
                mesh4 = Mesh(np.array(cpus[:4]), ("model",))
                q4 = (jax.random.normal(k1, (4, 4, 2048, 128), jnp.float32) * 1.5).astype(jnp.float8_e4m3fn)
                w4 = (jax.random.normal(k2, (4, 4, 128, 256), jnp.float32) * 0.2).astype(jnp.float8_e4m3fn)
                ws4 = jax.random.uniform(k3, (1, 256), jnp.float32, 0.02, 0.05)
                in_sp = (P("model", None, None, None), P("model", None, None, None), P(None, None))
                out_sp = P("model", None)

                o_ref = jax.shard_map(
                    lambda q_, w_, s_: kernel_a3.pallas_option3d_zero_copy9_persrc_async_a2a_wo_3d_static_fp8(
                        q_[0], w_[0], s_, tp_axis="model", bn=256, opt_wo=True, stage_sends_mode=0
                    )[None],
                    mesh=mesh4, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )(q4, w4, ws4)
                o_cand = jax.shard_map(
                    lambda q_, w_, s_: kernel_a3.pallas_option3d_zero_copy9_persrc_async_a2a_wo_3d_static_fp8(
                        q_[0], w_[0], s_, tp_axis="model", bn=256, opt_wo=True
                    )[None],
                    mesh=mesh4, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )(q4, w4, ws4)
                self.assertEqual(float(jnp.max(jnp.abs(o_cand.astype(jnp.float32) - o_ref.astype(jnp.float32)))), 0.0)

                q4a, q4b = q4[:, :, :1024, :], q4[:, :, 1024:, :]
                o_2c = jax.shard_map(
                    lambda qa_, qb_, w_, s_: kernel_a3.pallas_option3d_2chunk_async_a2a_wo_3d_static_fp8(
                        qa_[0], qb_[0], w_[0], s_, tp_axis="model", bn=256
                    )[None],
                    mesh=mesh4,
                    in_specs=(P("model", None, None, None), P("model", None, None, None), P("model", None, None, None), P(None, None)),
                    out_specs=out_sp, check_vma=False,
                )(q4a, q4b, w4, ws4)
                self.assertEqual(float(jnp.max(jnp.abs(o_2c.astype(jnp.float32) - o_ref.astype(jnp.float32)))), 0.0)
        finally:
            pl.pallas_call = orig_pc

    def test_w61_tp8_ulysses_q1024_aot_and_cpu_interpret_parity(self):
        """TPU7x 2x2x1 AOT and 8-device race-detected CPU interpret 0-ULP parity for TP=8 q_size=1024."""
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        k_dim, q_size, kv_cols, n_dim = 8192, 1024, 256, 8192
        qkv_cols = q_size + kv_cols

        expected_tp8_q1024 = [
            (512, "pallas_a1_ulysses_qkvg_async_a2a_c512_q1024_kv256_tb512_ns8"),
            (1024, "pallas_a1_ulysses_qkvg_async_a2a_c1024_q1024_kv256_tb512_ns8"),
            (1536, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q1024_kv256_tb768_ns8"),
            (2048, "pallas_a1_ulysses_qkvg_async_a2a_c2048_q1024_kv256_tb512_ns8"),
            (3072, "pallas_a1_ulysses_qkvg_async_a2a_c3072_q1024_kv256_tb768_ns8"),
            (4096, "pallas_a1_ulysses_qkvg_async_a2a_c4096_q1024_kv256_tb512_ns8"),
        ]
        for c_k, exp_name in expected_tp8_q1024:
            with self.subTest(tp8_q1024_aot_ck=c_k):
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _fn8(x, wq, wqs, wg, wgs, cs, sn):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0],
                            sn[0],
                            h_q_local=16,
                            h_kv_local=2,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered8 = jax.jit(
                        jax.shard_map(
                            _fn8,
                            mesh=mesh8,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((8, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 1, n_dim), jnp.float32),
                        jax.ShapeDtypeStruct((8, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((8, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, lowered8.as_text("stablehlo"))
                    self.assertIsNotNone(lowered8.compile())

        # Reject q_size=1024 on tp_deg != 8.
        with self.assertRaises(AssertionError):
            kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                jax.ShapeDtypeStruct((512, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 128, qkv_cols), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 1, qkv_cols), jnp.float32),
                jax.ShapeDtypeStruct((128, 16 * q_size), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1, 16 * q_size), jnp.float32),
                jax.ShapeDtypeStruct((512, 128), jnp.float32),
                jax.ShapeDtypeStruct((512, 128), jnp.float32),
                h_q_local=16,
                h_kv_local=2,
            )

        # 8-device race-detected CPU interpret 0-ULP parity across multi-block + slot recycling.
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8, "Need >=8 host CPU devices for TP=8 interpret test")
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pc(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        mesh_cpu = Mesh(np.array(devs[:8]), ("model",))
        for c_k, max_q_slots in ((256, 8), (1024, 8), (1536, 4)):
            with self.subTest(tp8_q1024_cpu_ck=c_k, slots=max_q_slots):
                k1, k2, k3, k4 = jax.random.split(
                    jax.random.PRNGKey(6100 + c_k + max_q_slots), 4
                )
                x = (jax.random.normal(k1, (8 * c_k, 128), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (8, 128, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((8, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (128, 8 * q_size), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, 8 * q_size), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (8 * c_k, 128), jnp.float32) * 3.14
                cs, sn = jnp.cos(ang), jnp.sin(ang)

                in_sp = (
                    P("model", None),
                    P(None, None, None),
                    P(None, None, None),
                    P(None, None),
                    P(None, None),
                    P("model", None),
                    P("model", None),
                )
                out_sp = (P("model", None, None), P("model", None, None), P("model", None))

                def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_, sn_, h_q_local=16, h_kv_local=2
                    )
                    q_a2a = lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return q_a2a, kv_a2a, g_loc

                def _cand(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_,
                        wq_,
                        wqs_,
                        wg_,
                        wgs_,
                        cs_,
                        sn_,
                        h_q_local=16,
                        h_kv_local=2,
                        tp_axis="model",
                        max_q_slots=max_q_slots,
                    )

                try:
                    pl.pallas_call = _interp_pc
                    q0, kv0, g0 = jax.shard_map(
                        _ref, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(float(jnp.max(jnp.abs(q0.astype(jnp.float32) - q1.astype(jnp.float32)))), 0.0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)


if __name__ == "__main__":
    unittest.main()
