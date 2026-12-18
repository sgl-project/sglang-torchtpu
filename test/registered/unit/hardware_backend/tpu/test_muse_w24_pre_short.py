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
            (1024, "pallas_a1_ulysses_qkvg_async_a2a_c1024_q512_kv128_tb512_ns16"),
            (1536, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb512_ns16"),
            (2048, "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb1024_ns16"),
            (3072, "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb1024_ns16"),
            (4096, "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb1024_ns16"),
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
            (512, "pallas_a1_ulysses_qkvg_async_a2a_c512_q1024_kv256_tb256_ns16"),
            (1024, "pallas_a1_ulysses_qkvg_async_a2a_c1024_q1024_kv256_tb512_ns12_snq512_sng512_co_gco_wg1_wq1"),
            (1536, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q1024_kv256_tb384_ns12_snq512_sng512_wg1_wq1"),
            (2048, "pallas_a1_ulysses_qkvg_async_a2a_c2048_q1024_kv256_tb512_ns12_snq512_sng512_co_gco_wg1"),
            (3072, "pallas_a1_ulysses_qkvg_async_a2a_c3072_q1024_kv256_tb512_ns8_snq512_sng512_co_gco_wg1"),
            (4096, "pallas_a1_ulysses_qkvg_async_a2a_c4096_q1024_kv256_tb512_ns8_snq512_sng512_co_gco_wg1_wq1"),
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
        for c_k, max_q_slots in ((256, 8), (1024, 12), (1536, 4)):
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

    def test_w10_1p_prefill_free_bf16_and_fp8_fallback(self):
        """1P idle BF16 dense-weight release frees all 5 weights and preserves FP8 fallback."""
        import torch
        import types
        from sglang_tpu.models.muse_spark import (
            MuseSparkAttention,
            MuseSparkForConditionalGeneration,
            MuseSparkMoE,
        )
        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3
        from sglang_tpu.muse_prefill_kernels.integration import _fp8_k_major

        torch.manual_seed(9684)
        tp_size, tp_rank = 2, 1
        h_dim, q_loc, kv_loc, pre_tot = 128, 64, 64, 96
        pre_loc, post_loc = pre_tot // tp_size, h_dim // tp_size

        def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
            af, bf = a.float().reshape(-1), b.float().reshape(-1)
            return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))

        for a1_var in ("v10_sp", "v6"):
            with self.subTest(a1_variant=a1_var):
                # Build synthetic BF16 sharded weights + matching FP8 _LayerWeights
                wqkv_all = torch.randn(tp_size, q_loc + 2 * kv_loc, h_dim, dtype=torch.bfloat16) * 0.2
                wgate_all = torch.randn(tp_size, q_loc, h_dim, dtype=torch.bfloat16) * 0.2
                wo_all = torch.randn(h_dim, tp_size * q_loc, dtype=torch.bfloat16) * 0.2
                wpre_all = torch.randn(tp_size, pre_loc, h_dim, dtype=torch.bfloat16) * 0.2
                wpost_all = torch.randn(tp_size, post_loc, pre_tot, dtype=torch.bfloat16) * 0.2

                qkv_w = wqkv_all[tp_rank]
                gate_w = wgate_all[tp_rank]
                o_w = wo_all[:, tp_rank * q_loc : (tp_rank + 1) * q_loc]
                pre_w = wpre_all[tp_rank]
                post_w = wpost_all[tp_rank]

                if a1_var == "v10_sp":
                    wq_list, sq_list = zip(*[_fp8_k_major(wqkv_all[r]) for r in range(tp_size)])
                    wg_list, sg_list = zip(*[_fp8_k_major(wgate_all[r]) for r in range(tp_size)])
                    wqkvg = torch.stack(wq_list, dim=0)
                    wqkvg_scale = torch.stack(sq_list, dim=0)
                    w_gate = torch.cat(wg_list, dim=1)
                    w_gate_scale = torch.cat(sg_list, dim=0)
                    wo, wo_scale = _fp8_k_major(wo_all)
                else:
                    q_l, k_l, v_l = qkv_w.split([q_loc, kv_loc, kv_loc], dim=0)
                    wqkvg, wqkvg_scale = _fp8_k_major(torch.cat([q_l, gate_w, k_l, v_l], dim=0))
                    w_gate = w_gate_scale = None
                    order = [kernel_a3.a3_v16_step_peer(tp_rank, d, tp_size) for d in range(tp_size)]
                    w_kn = wo_all.t().view(tp_size, q_loc, h_dim).index_select(0, torch.tensor(order))
                    wo, wo_scale = _fp8_k_major(w_kn.reshape(-1, h_dim).t())
                    wo = wo.view(tp_size, q_loc, h_dim)

                wpool, wpool_scale = _fp8_k_major(wpre_all.reshape(-1, h_dim))
                wunpool, wunpool_scale = _fp8_k_major(wpost_all.reshape(-1, pre_tot))

                def _lin(w_t: torch.Tensor, **extra):
                    m = torch.nn.Module()
                    m.weight = torch.nn.Parameter(w_t.clone(), requires_grad=False)
                    m.bias = None
                    for k, v in extra.items():
                        setattr(m, k, v)
                    return m

                attn = MuseSparkAttention.__new__(MuseSparkAttention)
                torch.nn.Module.__init__(attn)
                attn.head_dim = 64
                attn.num_heads = 1
                attn.num_kv_heads = 1
                attn.q_size = q_loc
                attn.kv_size = kv_loc
                attn.norm_eps = 1e-5
                attn.query_scale = 1.0
                attn.decode_qkv_epilogue = False
                attn.decode_attn_gate_fuse = False
                attn.rotary_emb = None
                attn.qkv_proj = _lin(qkv_w)
                attn.gate_proj = _lin(gate_w)
                attn.o_proj = _lin(o_w, reduce_results=False)
                attn.register_buffer("_qkvg_weight", None, persistent=False)
                attn.register_buffer("_qkvg_w8k", None, persistent=False)
                attn.register_buffer("_qkvg_scale", None, persistent=False)
                attn.register_buffer("_o_proj_wk", None, persistent=False)
                attn.register_buffer("_o_proj_w8k", None, persistent=False)
                attn.register_buffer("_o_proj_scale", None, persistent=False)
                attn.attn = lambda q, k, v, fb: q
                attn.forward = types.MethodType(MuseSparkAttention.forward, attn)

                mlp = MuseSparkMoE.__new__(MuseSparkMoE)
                torch.nn.Module.__init__(mlp)
                mlp.tp_size = tp_size
                mlp.oneshot_gather = False
                mlp._manual_post_gather = False
                mlp.pre_expert_proj = _lin(pre_w, gather_output=False)
                mlp.post_expert_proj = _lin(post_w, gather_output=False)

                pk_w = types.SimpleNamespace(
                    wqkvg=wqkvg, wqkvg_scale=wqkvg_scale, w_gate=w_gate, w_gate_scale=w_gate_scale,
                    wo=wo, wo_scale=wo_scale, wpool=wpool, wpool_scale=wpool_scale,
                    wunpool=wunpool, wunpool_scale=wunpool_scale,
                )
                layer = types.SimpleNamespace(self_attn=attn, mlp=mlp)
                pk = types.SimpleNamespace(
                    start=0, end=1, a1_variant=a1_var, a3_variant="v16",
                    tp_size=tp_size, tp_rank=tp_rank, tp16_owner_a1=False,
                    ep_tp2_mode=False, weights=[pk_w],
                )
                model_obj = types.SimpleNamespace(
                    model=types.SimpleNamespace(prefill_kernels=pk, layers=[layer])
                )

                x = torch.randn(4, h_dim, dtype=torch.bfloat16)
                ref_qkv = x @ qkv_w.t()
                ref_gate = x @ gate_w.t()
                g_in = torch.randn(4, q_loc, dtype=torch.bfloat16)
                ref_o = g_in @ o_w.t()
                ref_pre = x @ pre_w.t()
                po_in = torch.randn(4, pre_tot, dtype=torch.bfloat16)
                ref_post = po_in @ post_w.t()

                expected_freed = sum(t.numel() * t.element_size() for t in (qkv_w, gate_w, o_w, pre_w, post_w))
                with mock.patch("sglang_tpu.muse_prefill_kernels.attn_kernels.kernel_a3.a3_v16_step_peer", side_effect=kernel_a3.a3_v16_step_peer):
                    freed = MuseSparkForConditionalGeneration._release_prefill_bf16_dense_weights(model_obj)
                self.assertEqual(freed, expected_freed)
                for p in (attn.qkv_proj.weight, attn.gate_proj.weight, attn.o_proj.weight, mlp.pre_expert_proj.weight, mlp.post_expert_proj.weight):
                    self.assertEqual(p.shape[0], 0)

                # Verify fallback FP8 paths produce high-cosine outputs via MuseSparkAttention methods.
                fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: False))
                with mock.patch("sglang_tpu.models.muse_spark._layer_tp_size", return_value=1):
                    out_attn, out_gate = attn(None, x, fb, return_attn_and_gate=True)
                    out_o = attn._forward_o_proj(g_in, fb, skip_o_proj_all_reduce=True)
                self.assertGreater(_cos(out_attn, attn._per_head_normalize(ref_qkv[:, :q_loc])), 0.998)
                self.assertGreater(_cos(out_gate, ref_gate), 0.998)
                self.assertGreater(_cos(out_o, ref_o), 0.998)

                # Verify MoE pre/post FP8 fallback slice parity against BF16.
                pk_w_ctx = mlp.__dict__["_pk_pre_ctx"]
                c0 = pk_w_ctx[2] * pre_loc
                out_pre = (torch.matmul(x, pk_w_ctx[0].wpool[:, c0 : c0 + pre_loc].to(x.dtype)).float() * pk_w_ctx[0].wpool_scale[c0 : c0 + pre_loc]).to(x.dtype)
                pk_po_ctx = mlp.__dict__["_pk_post_ctx"]
                p0 = pk_po_ctx[2] * post_loc
                out_post = (torch.matmul(po_in, pk_po_ctx[0].wunpool[:, p0 : p0 + post_loc].to(po_in.dtype)).float() * pk_po_ctx[0].wunpool_scale[p0 : p0 + post_loc]).to(po_in.dtype)
                self.assertGreater(_cos(out_pre, ref_pre), 0.998)
                self.assertGreater(_cos(out_post, ref_post), 0.998)

    def test_w10_kernel_b1_fp8_bm256_aot_and_cpu_interpret_parity(self):
        """Kernel B1 fp8 bm=256 auto-selection compiles on TPU7x and matches bm=128 at 0-ULP."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b1

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            def _b1_aot(a, s, aa, ba, pw, wr, bs):
                return tuple(
                    o[None]
                    for o in kernel_b1.pallas_postattn_res_prenorm_router_topk_fp8(
                        a[0], s[0], aa[0], ba[0], pw[0], wr[0], bs[0]
                    )
                )

            lowered = jax.jit(
                jax.shard_map(
                    _b1_aot,
                    mesh=mesh8,
                    in_specs=(P("model"),) * 7,
                    out_specs=(P("model"),) * 5,
                    check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((8, 2048, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 2048, 8192), jnp.float32),
                jax.ShapeDtypeStruct((8, 8192), jnp.float32),
                jax.ShapeDtypeStruct((8, 8192), jnp.float32),
                jax.ShapeDtypeStruct((8, 8192), jnp.float32),
                jax.ShapeDtypeStruct((8, 8192, 256), jnp.float32),
                jax.ShapeDtypeStruct((8, 256), jnp.float32),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_b1_fp8_postattn_router_bf16_hilo_bm256", lowered.as_text("stablehlo"))
            self.assertIsNotNone(lowered.compile())

        # CPU race-detect interpret 0-ULP parity between explicit bm=128 and bm=256 (t_local=2048).
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pc = pl.pallas_call
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(1010), 3)
        a_in = (jax.random.normal(k1, (2048, 8192), jnp.float32) * 0.4).astype(jnp.bfloat16)
        s_in = jax.random.normal(k2, (2048, 8192), jnp.float32) * 0.4
        aa_in = jax.random.uniform(k1, (8192,), jnp.float32, 0.8, 1.2)
        ba_in = jax.random.uniform(k2, (8192,), jnp.float32, 0.8, 1.2)
        pw_in = jax.random.normal(k3, (8192,), jnp.float32) * 0.1
        wr_in = jax.random.normal(k1, (8192, 256), jnp.float32) * 0.05
        bs_in = jax.random.normal(k2, (256,), jnp.float32) * 0.05
        try:
            pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp})
            ref = kernel_b1.pallas_postattn_res_prenorm_router_topk_fp8(
                a_in, s_in, aa_in, ba_in, pw_in, wr_in, bs_in, bm=128
            )
            cand = kernel_b1.pallas_postattn_res_prenorm_router_topk_fp8(
                a_in, s_in, aa_in, ba_in, pw_in, wr_in, bs_in
            )
        finally:
            pl.pallas_call = orig_pc
        self.assertEqual(int(jnp.sum(ref[0].view(jnp.uint8) != cand[0].view(jnp.uint8))), 0)
        self.assertEqual(int(jnp.sum(ref[3] != cand[3])), 0)

    def test_w11_release_prefill_bf16_dense_weights_skips_mocked_prefill_kernels(self):
        """Guard _release_prefill_bf16_dense_weights when prefill_kernels is mocked (e.g. 'ok')."""
        from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration

        dummy_self = type("_DummyMuse", (), {"model": type("_M", (), {"prefill_kernels": "ok"})()})()
        self.assertEqual(
            MuseSparkForConditionalGeneration._release_prefill_bf16_dense_weights(dummy_self),
            0,
        )
        dummy_self.model.prefill_kernels = None
        self.assertEqual(
            MuseSparkForConditionalGeneration._release_prefill_bf16_dense_weights(dummy_self),
            0,
        )

    def test_w14_a1_ulysses_fp8_q_interpret_parity_and_aot(self):
        """Opt-in FP8 Q on Ulysses A1 kernels compiles on TPU7x and matches post-RoPE BF16->FP8 at 0-ULP."""
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            FP8_MAX,
            LOG2E,
            SM_SCALE,
        )

        # 1. TPU7x AOT compilation & kernel naming for opt-in FP8 Q vs default BF16 Q.
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        aot_cases = [
            (
                "tp8_c1024_fp8",
                mesh8,
                8,
                1024,
                16,
                2,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c1024_q1024_kv256_tb1024_ns8_fq8_io_snq256_sng256_wg1",
                True,
            ),
            (
                "tp8_c3072_fp8",
                mesh8,
                8,
                3072,
                16,
                2,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q1024_kv256_tb1024_ns8_fq8_io_snq512_sng512_co_gco_tg1024_wg1",
                True,
            ),
            (
                "tp8_c1024_bf16_wg1_wq1_ns12",
                mesh8,
                8,
                1024,
                16,
                2,
                jnp.bfloat16,
                None,
                "pallas_a1_ulysses_qkvg_async_a2a_c1024_q1024_kv256_tb512_ns12_snq512_sng512_co_gco_wg1_wq1",
                False,
            ),
            (
                "tp16_c2048_fp8",
                mesh16,
                16,
                2048,
                8,
                1,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb2048_ns16_fq8_snq256_sng0_co_tg1024_wg1",
                True,
            ),
            (
                "tp16_c3072_fp8",
                mesh16,
                16,
                3072,
                8,
                1,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb3072_ns4_fq8_snq256_sng0_co_tg1024",
                True,
            ),
        ]
        k_dim = 8192
        for (
            label,
            mesh,
            tp_deg,
            c_k,
            h_q,
            h_kv,
            q_dt,
            q_es,
            exp_name,
            expect_fq8,
        ) in aot_cases:
            with self.subTest(aot=label):
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0],
                            sn[0],
                            h_q_local=_hq,
                            h_kv_local=_hkv,
                            q_out_dtype=_qdt,
                            q_exp_scale=_qes,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    if not expect_fq8:
                        self.assertNotIn("_fq8", hlo)
                    self.assertIsNotNone(lowered.compile())

        # Verify pallas_a1_ulysses_qkv_local AOT lowering with q_out_dtype=fp8.
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            def _aot_local(x, wq, wqs, cs, sn):
                q3, kv3 = kernel_a1.pallas_a1_ulysses_qkv_local(
                    x[0],
                    wq[0],
                    wqs[0],
                    cs[0],
                    sn[0],
                    h_q_local=16,
                    h_kv_local=2,
                    q_out_dtype=jnp.float8_e4m3fn,
                    q_exp_scale=0.18033688,
                )
                return q3[None], kv3[None]

            lowered_loc = jax.jit(
                jax.shard_map(
                    _aot_local,
                    mesh=mesh8,
                    in_specs=(P("model"),) * 5,
                    out_specs=(P("model"),) * 2,
                    check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((8, 1024, k_dim), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8, 8, k_dim, 1280), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8, 8, 1, 1280), jnp.float32),
                jax.ShapeDtypeStruct((8, 1024, 128), jnp.float32),
                jax.ShapeDtypeStruct((8, 1024, 128), jnp.float32),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn(
                "pallas_a1_ulysses_qkv_c1024_q1024_kv256_tb1024_tm128_fq8",
                lowered_loc.as_text("stablehlo"),
            )
            self.assertIsNotNone(lowered_loc.compile())

        # 2. Race-detect eager CPU interpret 0-ULP parity across local & async_a2a paths.
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16, "Need >=16 host CPU devices for TP=16 interpret test")
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        interp_cases = [
            ("tp8_c512_hkv2_default_scale", 8, 512, 2, 2, 128, None, 0),
            ("tp8_c1024_hkv2_explicit_scale_subn", 8, 1024, 2, 2, 128, 0.18033688, 128),
            ("tp16_c512_hkv1_explicit_scale", 16, 512, 2, 1, 128, 0.25, 0),
        ]
        for label, tp_deg, c_k, h_q, h_kv, dim_k, q_es, loc_sub_n in interp_cases:
            with self.subTest(interp=label):
                mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                exp_sc = float(SM_SCALE * 1.0 * LOG2E if q_es is None else q_es)

                key = jax.random.PRNGKey(1400 + tp_deg * 13 + c_k)
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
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

                def _ref_bf16_q(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_, sn_, h_q_local=h_q, h_kv_local=h_kv
                    )
                    q_a2a = lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    q_q8 = jnp.clip(
                        q_a2a.astype(jnp.float32) * jnp.float32(exp_sc),
                        -FP8_MAX,
                        FP8_MAX,
                    ).astype(jnp.float8_e4m3fn)
                    return q_q8, kv_a2a, g_loc

                def _cand_local_fp8(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_,
                        wq_,
                        wqs_,
                        cs_,
                        sn_,
                        h_q_local=h_q,
                        h_kv_local=h_kv,
                        q_out_dtype=jnp.float8_e4m3fn,
                        q_exp_scale=q_es,
                        sub_n=loc_sub_n,
                    )
                    q_a2a = lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return q_a2a, kv_a2a, g_loc

                def _cand_async_fp8(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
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
                        q_out_dtype=jnp.float8_e4m3fn,
                        q_exp_scale=q_es,
                        tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pallas_call
                    q0, kv0, g0 = jax.shard_map(
                        _ref_bf16_q, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand_local_fp8, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q2, kv2, g2 = jax.shard_map(
                        _cand_async_fp8, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(q1.dtype, jnp.float8_e4m3fn)
                self.assertEqual(q2.dtype, jnp.float8_e4m3fn)
                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q2.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv2.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g2.astype(jnp.float32)))), 0.0)

    def test_w15_a1_ulysses_fp8_q_w15_blocking_and_subn(self):
        """Verify pre-short-w15 peer-outer TP=8 + tb1024/1536/2048 sub_n=256 TP=16 schedules."""
        import jax
        import jax.numpy as jnp
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental import topologies
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            FP8_MAX,
            LOG2E,
            SM_SCALE,
        )

        # 1. TPU7x AOT compilation for w15 TP=8 & TP=16 schedules (and bf16 unchanged).
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        aot_cases = [
            (
                "tp8_c2048_fp8_io",
                mesh8,
                8,
                2048,
                16,
                2,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q1024_kv256_tb2048_ns6_fq8_io_snq512_sng512_co_gco_tg1024_wg1_wq1",
            ),
            (
                "tp8_c4096_fp8_blk_outer",
                mesh8,
                8,
                4096,
                16,
                2,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q1024_kv256_tb1024_ns8_fq8_snq512_sng512_co_gco_tg1024_wg1",
            ),
            (
                "tp8_c2048_bf16_wg1_ns12",
                mesh8,
                8,
                2048,
                16,
                2,
                jnp.bfloat16,
                None,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q1024_kv256_tb512_ns12_snq512_sng512_co_gco_wg1",
            ),
            (
                "tp16_c1024_fp8_tb1024_subn",
                mesh16,
                16,
                1024,
                8,
                1,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c1024_q512_kv128_tb1024_ns16_fq8_snq512_sng0_co_tg1024_wg1",
            ),
            (
                "tp16_c4096_fp8_tb1024_subn",
                mesh16,
                16,
                4096,
                8,
                1,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb2048_ns8_fq8_snq512_sng0_co_tg1024_wg1_wq1",
            ),
        ]
        k_dim = 8192
        for label, mesh, tp_deg, c_k, h_q, h_kv, q_dt, q_es, exp_name in aot_cases:
            with self.subTest(aot=label):
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0],
                            sn[0],
                            h_q_local=_hq,
                            h_kv_local=_hkv,
                            q_out_dtype=_qdt,
                            q_exp_scale=_qes,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    self.assertIsNotNone(lowered.compile())

        # 2. Race-detected eager CPU InterpretParams 0-ULP parity for w15 peer-outer & sub_n paths.
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16, "Need >=16 host CPU devices")
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        interp_cases = [
            ("tp8_c1536_peer_outer_io", 8, 1536, 10, 2, 128, 0.18033688),
            ("tp16_c1024_subn256_tm128", 16, 1024, 4, 1, 128, 0.18033688),
            ("tp16_c2048_tb2048_nx0_subn256", 16, 2048, 4, 1, 128, 0.18033688),
        ]
        for label, tp_deg, c_k, h_q, h_kv, dim_k, q_es in interp_cases:
            with self.subTest(interp=label):
                mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                exp_sc = float(SM_SCALE * 1.0 * LOG2E if q_es is None else q_es)

                key = jax.random.PRNGKey(1500 + tp_deg * 17 + c_k)
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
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

                def _ref_local(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_,
                        wq_,
                        wqs_,
                        cs_,
                        sn_,
                        h_q_local=h_q,
                        h_kv_local=h_kv,
                        q_out_dtype=jnp.float8_e4m3fn,
                        q_exp_scale=exp_sc,
                    )
                    q_a2a = lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return q_a2a, kv_a2a, g_loc

                def _cand_w15(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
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
                        q_out_dtype=jnp.float8_e4m3fn,
                        q_exp_scale=exp_sc,
                        tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pallas_call
                    q0, kv0, g0 = jax.shard_map(
                        _ref_local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand_w15, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)

    def test_w27_b2_pipe_chunks_8192_tp8_tp16_auto_and_aot(self):
        """Verify pre-short-w27 TP=8 & TP=16 t_local=8192 B2_PIPE_CHUNKS auto schedules and _use_fused_b2_ag gate."""
        import gc
        import os
        import re
        from jax.sharding import NamedSharding
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as pipe_mod

        self.assertEqual(
            pipe_mod._resolve_b2_pipe_chunks("auto", 8192, ep_size=8),
            (1024, 2048, 2048, 2048, 1024),
        )
        self.assertEqual(
            pipe_mod._resolve_b2_pipe_chunks("auto", 8192, ep_size=16),
            (512, 1536, 3072, 2560, 512),
        )
        self.assertEqual(
            pipe_mod._resolve_b2_pipe_chunks("legacy", 8192, ep_size=8),
            (512, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 512),
        )
        self.assertEqual(
            pipe_mod._resolve_b2_pipe_chunks("legacy", 8192, ep_size=16),
            (512, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 512),
        )
        for ep in (8, 16):
            self.assertEqual(
                pipe_mod._resolve_b2_pipe_chunks("auto", 4096, ep_size=ep),
                (512, 1536, 1536, 512),
            )

        base_env = dict(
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
            SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE="0-61=0.36:0:2:8:1@snap:1.05:64:0.15:0.03:1:2",
            SGLANG_TPU_MUSE_L61_PRUNE="1",
        )

        def _compile_moe(topo_name: str, ep: int, e_loc: int, spec: str, t_loc: int = 8192) -> str:
            env = dict(base_env, SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS=spec)
            sd = jax.ShapeDtypeStruct
            in_sp = (
                P("model", None), P("model", None), *((P(),) * 8),
                *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
            )
            try:
                with (
                    mock.patch.dict(os.environ, env),
                    mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                    tpu_info_for_cpu_export(),
                    jax.default_device(jax.devices("cpu")[0]),
                ):
                    topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                    mesh = Mesh(np.array(topo.devices), ("model",))
                    sh_r = NamedSharding(mesh, P())
                    sh_m = NamedSharding(mesh, P("model"))
                    sh_m0 = NamedSharding(mesh, P("model", None))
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
                            lambda *a: pipe_mod.fused_moe_full_bridge_and_ffn(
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
                    return comp.as_text()
            finally:
                jax.clear_caches()
                gc.collect()

        def _chunk_tags(hlo_txt: str) -> set[str]:
            return set(re.findall(r'pallas_fused_b1_b2_[^"\s,)]*(_r\d+_\d+_)', hlo_txt))

        hlo8 = _compile_moe("tpu7x=2x2x1", 8, 40, "auto", 8192)
        self.assertEqual(
            _chunk_tags(hlo8),
            {"_r0_1024_", "_r1024_3072_", "_r3072_5120_", "_r5120_7168_", "_r7168_8192_"},
        )

        hlo16 = _compile_moe("tpu7x=2x2x2", 16, 24, "auto", 8192)
        self.assertEqual(
            _chunk_tags(hlo16),
            {"_r0_512_", "_r512_2048_", "_r2048_5120_", "_r5120_7680_", "_r7680_8192_"},
        )

        hlo16_fused = _compile_moe("tpu7x=2x2x2", 16, 24, "fused", 8192)
        self.assertEqual(_chunk_tags(hlo16_fused), set())
        self.assertIn("pallas_fused_b1_b2_", hlo16_fused)

        # pre-gmm-w78 restricted _use_fused_b2_ag "auto" to t_local < 4096, so
        # t_local == 4096 falls through to the 4-chunk pipe schedule (512, 1536, 1536, 512).
        hlo16_4k = _compile_moe("tpu7x=2x2x2", 16, 24, "auto", 4096)
        self.assertEqual(
            _chunk_tags(hlo16_4k),
            {"_r0_512_", "_r512_2048_", "_r2048_3584_", "_r3584_4096_"},
        )
        self.assertIn("pallas_fused_b1_b2_", hlo16_4k)

    def test_w16_a1_ulysses_tp8_inline_gate_aot_and_interpret(self):
        """Verify pre-short-w16 TP=8 inline Gate+VPU MXU overlap (0-ULP, TP=16 & bf16 unchanged)."""
        import jax
        import jax.numpy as jnp
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental import topologies
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        k_dim = 8192
        for c_k, exp_name, expect_ig in [
            (1024, "pallas_a1_ulysses_qkvg_async_a2a_c1024_q1024_kv256_tb1024_ns8_fq8_io_snq256_sng256_wg1", False),
            (3072, "pallas_a1_ulysses_qkvg_async_a2a_c3072_q1024_kv256_tb1024_ns8_fq8_io_snq512_sng512_co_gco_tg1024_wg1", False),
            (4096, "pallas_a1_ulysses_qkvg_async_a2a_c4096_q1024_kv256_tb1024_ns8_fq8_snq512_sng512_co_gco_tg1024_wg1", False),
        ]:
            with self.subTest(aot=f"tp8_c{c_k}"):
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, cs, sn):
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
                            q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=0.18033688,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh8,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, k_dim, 1280), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, 1, 1280), jnp.float32),
                        jax.ShapeDtypeStruct((8, k_dim, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 1, 8192), jnp.float32),
                        jax.ShapeDtypeStruct((8, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((8, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    if not expect_ig:
                        self.assertNotIn("_ig", hlo)
                    self.assertIsNotNone(lowered.compile())

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh = Mesh(np.array(devs[:8]), ("model",))
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        h_q, h_kv, dim_k = 10, 2, 128
        q_size, kv_cols = h_q * 64, 2 * h_kv * 64
        qkv_cols, n_dim = q_size + kv_cols, 8 * q_size
        exp_sc = float(SM_SCALE * LOG2E)
        c_k = 1024
        key = jax.random.PRNGKey(1600 + c_k)
        k1, k2, k3, k4 = jax.random.split(key, 4)
        x = (jax.random.normal(k1, (8 * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
        wq = (jax.random.normal(k2, (8, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
        wqs = jnp.ones((8, 1, qkv_cols), jnp.float32) * 0.05
        wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
        wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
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

        def _ref_local(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
            q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                x_, wq_, wqs_, cs_, sn_,
                h_q_local=h_q, h_kv_local=h_kv,
                q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc,
            )
            q_a2a = lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
            kv_a2a = lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
            g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
            return q_a2a, kv_a2a, g_loc

        def _cand_w16(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
            return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                x_, wq_, wqs_, wg_, wgs_, cs_, sn_,
                h_q_local=h_q, h_kv_local=h_kv,
                q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc, tp_axis="model",
            )

        try:
            pl.pallas_call = _interp_pallas_call
            q0, kv0, g0 = jax.shard_map(
                _ref_local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
            )(x, wq, wqs, wg, wgs, cs, sn)
            q1, kv1, g1 = jax.shard_map(
                _cand_w16, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
            )(x, wq, wqs, wg, wgs, cs, sn)
        finally:
            pl.pallas_call = orig_pallas_call

        self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
        self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
        self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)

    def test_w17_a1_ulysses_tp8_tb1024_wg1_aot_and_interpret(self):
        """Verify pre-short-w17 TP=8 1-buf w_gate + sub_n=512 unlocking tb=1024 (0-ULP)."""
        import jax
        import jax.numpy as jnp
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental import topologies
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        k_dim = 8192
        aot_cases = [
            (
                "tp8_c1536_wg1_tb768",
                mesh8,
                8,
                1536,
                16,
                2,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c1536_q1024_kv256_tb1536_ns6_fq8_io_snq512_sng512_co_gco_wg1",
            ),
            (
                "tp8_c2048_wg1_tb1024",
                mesh8,
                8,
                2048,
                16,
                2,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q1024_kv256_tb2048_ns6_fq8_io_snq512_sng512_co_gco_tg1024_wg1_wq1",
            ),
            (
                "tp8_c3072_wg1_tb1024",
                mesh8,
                8,
                3072,
                16,
                2,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q1024_kv256_tb1024_ns8_fq8_io_snq512_sng512_co_gco_tg1024_wg1",
            ),
            (
                "tp8_c4096_wg1_tb1024",
                mesh8,
                8,
                4096,
                16,
                2,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q1024_kv256_tb1024_ns8_fq8_snq512_sng512_co_gco_tg1024_wg1",
            ),
            (
                "tp8_c4096_bf16_wg1_wq1_ns8",
                mesh8,
                8,
                4096,
                16,
                2,
                jnp.bfloat16,
                None,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q1024_kv256_tb512_ns8_snq512_sng512_co_gco_wg1_wq1",
            ),
            (
                "tp16_c3072_unchanged",
                mesh16,
                16,
                3072,
                8,
                1,
                jnp.float8_e4m3fn,
                0.18033688,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb3072_ns4_fq8_snq256_sng0_co_tg1024",
            ),
        ]
        for label, mesh, tp_deg, c_k, h_q, h_kv, q_dt, q_es, exp_name in aot_cases:
            with self.subTest(aot=label):
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0],
                            sn[0],
                            h_q_local=_hq,
                            h_kv_local=_hkv,
                            q_out_dtype=_qdt,
                            q_exp_scale=_qes,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    self.assertIsNotNone(lowered.compile())

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh = Mesh(np.array(devs[:8]), ("model",))
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        h_q, h_kv, dim_k = 16, 2, 128
        q_size, kv_cols = h_q * 64, 2 * h_kv * 64
        qkv_cols, n_dim = q_size + kv_cols, 8 * q_size
        exp_sc = float(SM_SCALE * LOG2E)
        c_k = 2048
        key = jax.random.PRNGKey(1700 + c_k)
        k1, k2, k3, k4 = jax.random.split(key, 4)
        x = (jax.random.normal(k1, (8 * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
        wq = (jax.random.normal(k2, (8, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
        wqs = jnp.ones((8, 1, qkv_cols), jnp.float32) * 0.05
        wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
        wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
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

        def _ref_local(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
            q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                x_, wq_, wqs_, cs_, sn_,
                h_q_local=h_q, h_kv_local=h_kv,
                q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc,
            )
            q_a2a = lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
            kv_a2a = lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
            g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
            return q_a2a, kv_a2a, g_loc

        def _cand_w17(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
            return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                x_, wq_, wqs_, wg_, wgs_, cs_, sn_,
                h_q_local=h_q, h_kv_local=h_kv,
                q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc, tp_axis="model",
            )

        try:
            pl.pallas_call = _interp_pallas_call
            q0, kv0, g0 = jax.shard_map(
                _ref_local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
            )(x, wq, wqs, wg, wgs, cs, sn)
            q1, kv1, g1 = jax.shard_map(
                _cand_w17, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
            )(x, wq, wqs, wg, wgs, cs, sn)
        finally:
            pl.pallas_call = orig_pallas_call

        self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
        self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
        self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)

    def test_w18_a1_ulysses_nope_aot_and_interpret(self):
        """Verify pre-short-w18 has_rope=False NoPE fast path on A1 Ulysses (0-ULP)."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental import topologies
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        k_dim = 8192
        aot_cases = [
            (
                "tp8_c2048_nope",
                mesh8,
                8,
                2048,
                16,
                2,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q1024_kv256_tb1024_ns8_fq8_io_snq512_sng512_co_gco_tg1024_wg1_nope",
            ),
            (
                "tp8_c3072_nope",
                mesh8,
                8,
                3072,
                16,
                2,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q1024_kv256_tb1024_ns8_fq8_io_snq512_sng512_co_gco_tg1024_wg1_nope",
            ),
            (
                "tp16_c1024_nope",
                mesh16,
                16,
                1024,
                8,
                1,
                "pallas_a1_ulysses_qkvg_async_a2a_c1024_q512_kv128_tb1024_ns16_fq8_snq512_sng0_co_tg1024_nope",
            ),
            (
                "tp16_c2048_nope_nx0",
                mesh16,
                16,
                2048,
                8,
                1,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb2048_ns16_fq8_snq256_sng0_co_tg1024_wg1_nope",
            ),
            (
                "tp16_c3072_nope",
                mesh16,
                16,
                3072,
                8,
                1,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb3072_ns6_fq8_snq256_sng0_co_tg1024_nope",
            ),
        ]
        for label, mesh, tp_deg, c_k, h_q, h_kv, exp_name in aot_cases:
            with self.subTest(aot=label):
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, _hq=h_q, _hkv=h_kv):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            h_q_local=_hq,
                            h_kv_local=_hkv,
                            q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=0.18033688,
                            has_rope=False,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh,
                            in_specs=(P("model"),) * 5,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    self.assertIsNotNone(lowered.compile())

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        exp_sc = float(SM_SCALE * LOG2E)
        in_sp_rope = (
            P("model", None),
            P(None, None, None),
            P(None, None, None),
            P(None, None),
            P(None, None),
            P("model", None),
            P("model", None),
        )
        in_sp_nope = in_sp_rope[:5]
        out_sp = (P("model", None, None), P("model", None, None), P("model", None))
        for label, tp_deg, c_k, h_q, h_kv, dim_k in [
            ("tp8_c2048_wg1_nope", 8, 2048, 16, 2, 128),
            ("tp16_c2048_nx0_nope", 16, 2048, 4, 1, 128),
        ]:
            with self.subTest(interp=label):
                mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
                key = jax.random.PRNGKey(1800 + tp_deg * 17 + c_k)
                k1, k2, k3 = jax.random.split(key, 3)
                x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                cs = jnp.ones((tp_deg * c_k, 128), jnp.float32)
                sn = jnp.zeros((tp_deg * c_k, 128), jnp.float32)

                def _ref_rope(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_, wq_, wqs_, wg_, wgs_, cs_, sn_,
                        h_q_local=h_q, h_kv_local=h_kv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc,
                        has_rope=True, tp_axis="model",
                    )

                def _cand_nope(x_, wq_, wqs_, wg_, wgs_):
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_, wq_, wqs_, wg_, wgs_,
                        h_q_local=h_q, h_kv_local=h_kv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc,
                        has_rope=False, tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pallas_call
                    q0, kv0, g0 = jax.shard_map(
                        _ref_rope, mesh=mesh, in_specs=in_sp_rope, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand_nope, mesh=mesh, in_specs=in_sp_nope, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs)
                    ql0, kvl0 = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x[:c_k], wq, wqs, cs[:c_k], sn[:c_k],
                        h_q_local=h_q, h_kv_local=h_kv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc, has_rope=True,
                    )
                    ql1, kvl1 = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x[:c_k], wq, wqs,
                        h_q_local=h_q, h_kv_local=h_kv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc, has_rope=False,
                    )
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
                self.assertEqual(int(jnp.sum(ql0.view(jnp.uint8) != ql1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kvl0.view(jnp.uint8) != kvl1.view(jnp.uint8))), 0)

    def test_w19_a1_ulysses_tp16_c64k_tb3072_and_precomputed_peers(self):
        """Verify pre-short-w19 TP=16 c64k tb=2048, c3072 tb=3072, c2048 nx1, and hoisted peers_1d."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental import topologies
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )

        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        k_dim = 8192
        aot_cases = [
            (
                "tp16_c4096_rope_tb2048",
                4096,
                True,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb2048_ns8_fq8_snq512_sng0_co_tg1024_wg1_wq1",
            ),
            (
                "tp16_c4096_nope_tb2048",
                4096,
                False,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb2048_ns6_fq8_snq512_sng0_co_tg1024_wg1_nope",
            ),
            (
                "tp16_c3072_rope_tb3072_ns4",
                3072,
                True,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb3072_ns4_fq8_snq256_sng0_co_tg1024",
            ),
            (
                "tp16_c3072_nope_tb3072_ns6",
                3072,
                False,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb3072_ns6_fq8_snq256_sng0_co_tg1024_nope",
            ),
            (
                "tp16_c2048_rope_nx1_hoisted_peers",
                2048,
                True,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb2048_ns16_fq8_snq256_sng0_co_tg1024_wg1",
            ),
        ]
        for label, c_k, has_rope, pass_peers, exp_name in aot_cases:
            with self.subTest(aot=label):
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, cs, sn, peers, _hr=has_rope, _pp=pass_peers):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0] if _hr else None,
                            sn[0] if _hr else None,
                            h_q_local=8,
                            h_kv_local=1,
                            q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=0.18033688,
                            has_rope=_hr,
                            peers_1d=peers[0] if _pp else None,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh16,
                            in_specs=(P("model"),) * 8,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 16, k_dim, 640), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 16, 1, 640), jnp.float32),
                        jax.ShapeDtypeStruct((16, k_dim, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32),
                        jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((16, 16), jnp.int32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    if pass_peers:
                        self.assertNotIn("pallas_axis_index_model", hlo)
                    self.assertIsNotNone(lowered.compile())

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        mesh = Mesh(np.array(devs[:16]), ("model",))
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        exp_sc = float(SM_SCALE * LOG2E)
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
        h_q, h_kv, dim_k = 4, 1, 128
        q_size, kv_cols = h_q * 64, 2 * h_kv * 64
        qkv_cols, n_dim = q_size + kv_cols, 16 * q_size
        for label, c_k, has_rope in [
            ("tp16_c3072_tb3072_ns4_rope", 3072, True),
            ("tp16_c3072_tb3072_ns6_nope", 3072, False),
        ]:
            with self.subTest(interp=label):
                key = jax.random.PRNGKey(1900 + c_k + (1 if has_rope else 0))
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (16 * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (16, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((16, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (16 * c_k, 128), jnp.float32) * 3.14
                cs = jnp.cos(ang) if has_rope else jnp.ones((16 * c_k, 128), jnp.float32)
                sn = jnp.sin(ang) if has_rope else jnp.zeros((16 * c_k, 128), jnp.float32)

                def _ref_local(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hr=has_rope):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=h_q, h_kv_local=h_kv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc, has_rope=_hr,
                    )
                    q_a2a = jax.lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = jax.lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return q_a2a, kv_a2a, g_loc

                def _cand_w19(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hr=has_rope):
                    peers = kernel_a1.build_a1_ulysses_peers(16, tp_axis="model")
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_, wq_, wqs_, wg_, wgs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=h_q, h_kv_local=h_kv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc,
                        has_rope=_hr, peers_1d=peers, tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pallas_call
                    q0, kv0, g0 = jax.shard_map(
                        _ref_local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand_w19, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)

    def test_w20_a1_ulysses_c24k_tp8_short_and_c64k_ns12(self):
        """AOT + race-detected Interpret 0-ULP parity for w20 TP=16 c24k/c512/c64k and TP=8 c512/c1536."""
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        k_dim = 8192
        aot_cases = [
            (
                "tp8_c512_fp8_tb512",
                mesh8,
                8,
                512,
                16,
                2,
                jnp.float8_e4m3fn,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c512_q1024_kv256_tb512_ns8_fq8_io_snq512_sng512_co_gco_wg1_wq1",
            ),
            (
                "tp8_c1536_fp8_tb768_wg1",
                mesh8,
                8,
                1536,
                16,
                2,
                jnp.float8_e4m3fn,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c1536_q1024_kv256_tb1536_ns6_fq8_io_snq512_sng512_co_gco_wg1",
            ),
            (
                "tp8_c512_bf16_unchanged",
                mesh8,
                8,
                512,
                16,
                2,
                jnp.bfloat16,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c512_q1024_kv256_tb256_ns16",
            ),
            (
                "tp16_c512_fp8_ig",
                mesh16,
                16,
                512,
                8,
                1,
                jnp.float8_e4m3fn,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c512_q512_kv128_tb512_ns16_fq8_ig",
            ),
            (
                "tp16_c1536_fp8_tb1536_rope",
                mesh16,
                16,
                1536,
                8,
                1,
                jnp.float8_e4m3fn,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb1536_ns16_fq8_snq256_sng0_co_wg1",
            ),
            (
                "tp16_c1536_fp8_tb1536_nope",
                mesh16,
                16,
                1536,
                8,
                1,
                jnp.float8_e4m3fn,
                False,
                "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb1536_ns16_fq8_snq256_sng0_co_wg1_nope",
            ),
            (
                "tp16_c1536_bf16_unchanged",
                mesh16,
                16,
                1536,
                8,
                1,
                jnp.bfloat16,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb512_ns16",
            ),
            (
                "tp16_c4096_fp8_tb2048_ns12",
                mesh16,
                16,
                4096,
                8,
                1,
                jnp.float8_e4m3fn,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb2048_ns8_fq8_snq512_sng0_co_tg1024_wg1_wq1",
            ),
        ]
        for label, mesh, tp_deg, c_k, h_q, h_kv, q_dt, has_rope, exp_name in aot_cases:
            with self.subTest(aot=label):
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, cs, sn, peers, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _hr=has_rope):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0] if _hr else None,
                            sn[0] if _hr else None,
                            h_q_local=_hq,
                            h_kv_local=_hkv,
                            q_out_dtype=_qdt,
                            q_exp_scale=0.18033688,
                            has_rope=_hr,
                            peers_1d=peers[0],
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh,
                            in_specs=(P("model"),) * 8,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg), jnp.int32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    self.assertIsNotNone(lowered.compile())

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        exp_sc = float(SM_SCALE * LOG2E)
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
        for label, tp_deg, c_k, h_q, h_kv, has_rope in [
            ("tp8_c512_tb512_sn512", 8, 512, 16, 2, True),
            ("tp8_c1536_tb768_wg1_sn512", 8, 1536, 16, 2, True),
            ("tp16_c1536_tb1536_ns16_rope", 16, 1536, 4, 1, True),
            ("tp16_c1536_tb1536_ns16_nope", 16, 1536, 4, 1, False),
        ]:
            with self.subTest(interp=label):
                mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                dim_k = 128
                q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
                key = jax.random.PRNGKey(2000 + tp_deg * 31 + c_k + (1 if has_rope else 0))
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                cs = jnp.cos(ang) if has_rope else jnp.ones((tp_deg * c_k, 128), jnp.float32)
                sn = jnp.sin(ang) if has_rope else jnp.zeros((tp_deg * c_k, 128), jnp.float32)

                def _ref_local(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hq=h_q, _hkv=h_kv, _hr=has_rope):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=_hq, h_kv_local=_hkv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc, has_rope=_hr,
                    )
                    q_a2a = jax.lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = jax.lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return q_a2a, kv_a2a, g_loc

                def _cand_w20(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _tp=tp_deg, _hq=h_q, _hkv=h_kv, _hr=has_rope):
                    peers = kernel_a1.build_a1_ulysses_peers(_tp, tp_axis="model")
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_, wq_, wqs_, wg_, wgs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=_hq, h_kv_local=_hkv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc,
                        has_rope=_hr, peers_1d=peers, tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pallas_call
                    q0, kv0, g0 = jax.shard_map(
                        _ref_local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand_w20, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)

    def test_w21_a1_ulysses_col_outer_qkv_and_gate_512(self):
        """AOT + race-detected Interpret 0-ULP parity for w21 column-outer QKV (tm=256) and 512-row Gate."""
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        k_dim = 8192
        aot_cases = [
            (
                "tp16_c2048_rope_co",
                mesh16,
                16,
                2048,
                8,
                1,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb2048_ns16_fq8_snq256_sng0_co_tg1024_wg1",
            ),
            (
                "tp16_c2048_nope_co",
                mesh16,
                16,
                2048,
                8,
                1,
                False,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb2048_ns16_fq8_snq256_sng0_co_tg1024_wg1_nope",
            ),
            (
                "tp16_c3072_rope_co",
                mesh16,
                16,
                3072,
                8,
                1,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb3072_ns4_fq8_snq256_sng0_co_tg1024",
            ),
            (
                "tp8_c3072_rope_co",
                mesh8,
                8,
                3072,
                16,
                2,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c3072_q1024_kv256_tb1024_ns8_fq8_io_snq512_sng512_co_gco_tg1024_wg1",
            ),
        ]
        for label, mesh, tp_deg, c_k, h_q, h_kv, has_rope, exp_name in aot_cases:
            with self.subTest(aot=label):
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, cs, sn, peers, _hq=h_q, _hkv=h_kv, _hr=has_rope):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0] if _hr else None,
                            sn[0] if _hr else None,
                            h_q_local=_hq,
                            h_kv_local=_hkv,
                            q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=0.18033688,
                            has_rope=_hr,
                            peers_1d=peers[0],
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh,
                            in_specs=(P("model"),) * 8,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg), jnp.int32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    self.assertIsNotNone(lowered.compile())

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        exp_sc = float(SM_SCALE * LOG2E)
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
        for label, tp_deg, c_k, h_q, h_kv, has_rope in [
            ("tp16_c2048_co_rope", 16, 2048, 4, 1, True),
            ("tp16_c2048_co_nope", 16, 2048, 4, 1, False),
            ("tp8_c2048_co_wg1_rope", 8, 2048, 16, 2, True),
        ]:
            with self.subTest(interp=label):
                mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                dim_k = 128
                q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
                key = jax.random.PRNGKey(2100 + tp_deg * 31 + c_k + (1 if has_rope else 0))
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                cs = jnp.cos(ang) if has_rope else jnp.ones((tp_deg * c_k, 128), jnp.float32)
                sn = jnp.sin(ang) if has_rope else jnp.zeros((tp_deg * c_k, 128), jnp.float32)

                def _ref_local(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hq=h_q, _hkv=h_kv, _hr=has_rope):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=_hq, h_kv_local=_hkv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc, has_rope=_hr,
                    )
                    q_a2a = jax.lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = jax.lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return q_a2a, kv_a2a, g_loc

                def _cand_w21(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _tp=tp_deg, _hq=h_q, _hkv=h_kv, _hr=has_rope):
                    peers = kernel_a1.build_a1_ulysses_peers(_tp, tp_axis="model")
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_, wq_, wqs_, wg_, wgs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=_hq, h_kv_local=_hkv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc,
                        has_rope=_hr, peers_1d=peers, tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pallas_call
                    q0, kv0, g0 = jax.shard_map(
                        _ref_local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand_w21, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)

    def test_w22_a1_ulysses_gate_col_outer_and_tg1024(self):
        """AOT + race-detected Interpret 0-ULP parity for w22 1024-row Gate and TP=8 gate_col_outer."""
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        k_dim = 8192
        aot_cases = [
            (
                "tp8_c1024_gco_tg1024",
                mesh8,
                8,
                1024,
                16,
                2,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c1024_q1024_kv256_tb1024_ns8_fq8_io_snq256_sng256_wg1",
            ),
            (
                "tp8_c2048_gco_tg1024",
                mesh8,
                8,
                2048,
                16,
                2,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q1024_kv256_tb2048_ns6_fq8_io_snq512_sng512_co_gco_tg1024_wg1_wq1",
            ),
            (
                "tp16_c2048_tg1024",
                mesh16,
                16,
                2048,
                8,
                1,
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb2048_ns16_fq8_snq256_sng0_co_tg1024_wg1",
            ),
            (
                "tp16_c4096_nope_tg1024",
                mesh16,
                16,
                4096,
                8,
                1,
                False,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb2048_ns6_fq8_snq512_sng0_co_tg1024_wg1_nope",
            ),
        ]
        for label, mesh, tp_deg, c_k, h_q, h_kv, has_rope, exp_name in aot_cases:
            with self.subTest(aot=label):
                q_size = h_q * 64
                kv_cols = 2 * h_kv * 64
                qkv_cols = q_size + kv_cols
                n_dim = tp_deg * q_size
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_fn(x, wq, wqs, wg, wgs, cs, sn, peers, _hq=h_q, _hkv=h_kv, _hr=has_rope):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq[0],
                            wqs[0],
                            wg[0],
                            wgs[0],
                            cs[0] if _hr else None,
                            sn[0] if _hr else None,
                            h_q_local=_hq,
                            h_kv_local=_hkv,
                            q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=0.18033688,
                            has_rope=_hr,
                            peers_1d=peers[0],
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh,
                            in_specs=(P("model"),) * 8,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, k_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, k_dim, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, k_dim, n_dim), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg), jnp.int32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    self.assertIsNotNone(lowered.compile())

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        exp_sc = float(SM_SCALE * LOG2E)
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
        for label, tp_deg, c_k, h_q, h_kv, has_rope in [
            ("tp8_c1024_gco_tg1024", 8, 1024, 16, 2, True),
            ("tp8_c1536_gco_tg256_wg1", 8, 1536, 16, 2, True),
            ("tp16_c1024_tg1024", 16, 1024, 4, 1, True),
        ]:
            with self.subTest(interp=label):
                mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                dim_k = 128
                q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
                key = jax.random.PRNGKey(2200 + tp_deg * 31 + c_k + (1 if has_rope else 0))
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                cs = jnp.cos(ang) if has_rope else jnp.ones((tp_deg * c_k, 128), jnp.float32)
                sn = jnp.sin(ang) if has_rope else jnp.zeros((tp_deg * c_k, 128), jnp.float32)

                def _ref_local(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hq=h_q, _hkv=h_kv, _hr=has_rope):
                    q_loc, kv_loc = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=_hq, h_kv_local=_hkv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc, has_rope=_hr,
                    )
                    q_a2a = jax.lax.all_to_all(q_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    kv_a2a = jax.lax.all_to_all(kv_loc, "model", split_axis=0, concat_axis=0, tiled=False)
                    g_loc = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return q_a2a, kv_a2a, g_loc

                def _cand_w22(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _tp=tp_deg, _hq=h_q, _hkv=h_kv, _hr=has_rope):
                    peers = kernel_a1.build_a1_ulysses_peers(_tp, tp_axis="model")
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_, wq_, wqs_, wg_, wgs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=_hq, h_kv_local=_hkv,
                        q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=exp_sc,
                        has_rope=_hr, peers_1d=peers, tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pallas_call
                    q0, kv0, g0 = jax.shard_map(
                        _ref_local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(
                        _cand_w22, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pallas_call

                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)

    def test_w23_a1_tp16_natx_wg1_and_a3_yz_ortho(self):
        """Verify pre-short-w23 TP=16 A1 native-X wg1 (c_k>=4096) and A3 core-orthogonal Y/Z torus."""
        import jax
        import jax.numpy as jnp
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.kernels.xor1_bridge_all_gather import (
            pallas_ulysses_xor_a2a_gate_wo,
        )
        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import LOG2E, SM_SCALE

        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        sh16 = NamedSharding(mesh16, P("model"))

        # 1. A1 TP=16 c_k=4096 RoPE (ns=4, wg1) & NoPE (ns=6, wg1) TPU7x AOT + IMEM check.
        for has_rope, exp_name in (
            (
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb2048_ns8_fq8_snq512_sng0_co_tg1024_wg1_wq1",
            ),
            (
                False,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q512_kv128_tb2048_ns6_fq8_snq512_sng0_co_tg1024_wg1_nope",
            ),
        ):
            with self.subTest(a1_aot_rope=has_rope):
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_a1(x, wq, wqs, wg, wgs, cs, sn, peers, _hr=has_rope):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0], wq[0], wqs[0], wg[0], wgs[0],
                            cs[0] if _hr else None, sn[0] if _hr else None,
                            h_q_local=8, h_kv_local=1, q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=0.18033688, has_rope=_hr,
                            peers_1d=peers[0], tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_a1, mesh=mesh16, in_specs=(P("model"),) * 8,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, 4096, 8192), jnp.float8_e4m3fn, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 16, 8192, 640), jnp.float8_e4m3fn, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 16, 1, 640), jnp.float32, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 4096, 128), jnp.float32, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 4096, 128), jnp.float32, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 16), jnp.int32, sharding=sh16),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, lowered.as_text("stablehlo"))
                    comp = lowered.compile()
                    self.assertLess(comp.memory_analysis().generated_code_size_in_bytes, 2_800_000)

        # 2. A3 TP=16 core-orthogonal Y/Z & XY/XZ TPU7x AOT + IMEM check (ck=1024..4096).
        for ck_val in (1024, 2048, 3072, 4096):
            with self.subTest(a3_aot_ck=ck_val):
                with jax.set_mesh(mesh16):
                    lowered_a3 = jax.jit(
                        jax.shard_map(
                            lambda q, g, w, ws: pallas_ulysses_xor_a2a_gate_wo(
                                q[0], g[0], w[0], ws[0], tp_axis="model", act_scale=1.0 / 32.0
                            )[None],
                            mesh=mesh16, in_specs=(P("model"),) * 4,
                            out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, 16, ck_val, 512), jnp.float8_e4m3fn, sharding=sh16),
                        jax.ShapeDtypeStruct((16, ck_val, 8192), jnp.bfloat16, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32, sharding=sh16),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(
                        f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_val}_bn8192",
                        lowered_a3.as_text("stablehlo"),
                    )
                    comp_a3 = lowered_a3.compile()
                    self.assertLess(comp_a3.memory_analysis().generated_code_size_in_bytes, 1_650_000)

        # 3. Race-detected CPU Interpret 0-ULP parity for A1 TP=16 c_k=4096 non-io wg_one_buf (RoPE & NoPE).
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        mesh_cpu = Mesh(np.array(devs[:16]), ("model",))
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        orig_pc = pl.pallas_call

        def _interp_pc(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pc(*args, **kwargs)

        exp_sc = float(SM_SCALE * LOG2E)
        in_sp = (
            P("model", None), P(None, None, None), P(None, None, None),
            P(None, None), P(None, None), P("model", None), P("model", None),
        )
        out_sp = (P("model", None, None), P("model", None, None), P("model", None))
        for has_rope in (True, False):
            with self.subTest(a1_interp_rope=has_rope):
                c_k, dim_k, h_q, h_kv = 4096, 128, 2, 1
                q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                qkv_cols, n_dim = q_size + kv_cols, 16 * q_size
                key = jax.random.PRNGKey(2300 + (1 if has_rope else 0))
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (16 * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (16, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((16, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (16 * c_k, 128), jnp.float32) * 3.14
                cs = jnp.cos(ang) if has_rope else jnp.ones((16 * c_k, 128), jnp.float32)
                sn = jnp.sin(ang) if has_rope else jnp.zeros((16 * c_k, 128), jnp.float32)

                def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hr=has_rope):
                    ql, kvl = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn,
                        q_exp_scale=exp_sc, has_rope=_hr,
                    )
                    qa = lax.all_to_all(ql, "model", split_axis=0, concat_axis=0, tiled=False)
                    kva = lax.all_to_all(kvl, "model", split_axis=0, concat_axis=0, tiled=False)
                    gl = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return qa, kva, gl

                def _cand(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hr=has_rope):
                    peers = kernel_a1.build_a1_ulysses_peers(16, tp_axis="model")
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_, wq_, wqs_, wg_, wgs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn,
                        q_exp_scale=exp_sc, has_rope=_hr, peers_1d=peers, tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pc
                    q0, kv0, g0 = jax.shard_map(_ref, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(_cand, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pc
                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)


    def test_w24_tp8_c4096_blk_outer_and_interp(self):
        """Verify pre-short-w24 TP=8 A1 c_k>=4096 blk_outer (non-io) TPU7x AOT + Interpret 0-ULP."""
        import jax
        import jax.numpy as jnp
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import LOG2E, SM_SCALE

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        sh8 = NamedSharding(mesh8, P("model"))

        for has_rope, exp_name in (
            (
                True,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q1024_kv256_tb1024_ns8_fq8_snq512_sng512_co_gco_tg1024_wg1",
            ),
            (
                False,
                "pallas_a1_ulysses_qkvg_async_a2a_c4096_q1024_kv256_tb1024_ns12_fq8_snq512_sng512_co_gco_tg1024_wg1_wq1_nope",
            ),
        ):
            with self.subTest(a1_tp8_aot_rope=has_rope):
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_a1(x, wq, wqs, wg, wgs, cs, sn, peers, _hr=has_rope):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0], wq[0], wqs[0], wg[0], wgs[0],
                            cs[0] if _hr else None, sn[0] if _hr else None,
                            h_q_local=16, h_kv_local=2, q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=0.18033688, has_rope=_hr,
                            peers_1d=peers[0], tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_a1, mesh=mesh8, in_specs=(P("model"),) * 8,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, 4096, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8, 8192, 1280), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8, 1, 1280), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8192, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1, 8192), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 4096, 128), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 4096, 128), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8), jnp.int32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    self.assertNotIn("_fq8_io_", hlo)
                    comp = lowered.compile()
                    self.assertLess(comp.memory_analysis().generated_code_size_in_bytes, 2_800_000)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh_cpu = Mesh(np.array(devs[:8]), ("model",))
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        orig_pc = pl.pallas_call

        def _interp_pc(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pc(*args, **kwargs)

        exp_sc = float(SM_SCALE * LOG2E)
        in_sp = (
            P("model", None), P(None, None, None), P(None, None, None),
            P(None, None), P(None, None), P("model", None), P("model", None),
        )
        out_sp = (P("model", None, None), P("model", None, None), P("model", None))
        for has_rope in (True, False):
            with self.subTest(a1_tp8_interp_rope=has_rope):
                c_k, dim_k, h_q, h_kv = 4096, 128, 16, 2
                q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                qkv_cols, n_dim = q_size + kv_cols, 8 * q_size
                key = jax.random.PRNGKey(2400 + (1 if has_rope else 0))
                k1, k2, k3, k4 = jax.random.split(key, 4)
                x = (jax.random.normal(k1, (8 * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                wq = (jax.random.normal(k2, (8, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wqs = jnp.ones((8, 1, qkv_cols), jnp.float32) * 0.05
                wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                ang = jax.random.uniform(k4, (8 * c_k, 128), jnp.float32) * 3.14
                cs = jnp.cos(ang) if has_rope else jnp.ones((8 * c_k, 128), jnp.float32)
                sn = jnp.sin(ang) if has_rope else jnp.zeros((8 * c_k, 128), jnp.float32)

                def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hr=has_rope):
                    ql, kvl = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, wq_, wqs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn,
                        q_exp_scale=exp_sc, has_rope=_hr,
                    )
                    qa = lax.all_to_all(ql, "model", split_axis=0, concat_axis=0, tiled=False)
                    kva = lax.all_to_all(kvl, "model", split_axis=0, concat_axis=0, tiled=False)
                    gl = kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_)
                    return qa, kva, gl

                def _cand(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hr=has_rope):
                    peers = kernel_a1.build_a1_ulysses_peers(8, tp_axis="model")
                    return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                        x_, wq_, wqs_, wg_, wgs_, cs_ if _hr else None, sn_ if _hr else None,
                        h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn,
                        q_exp_scale=exp_sc, has_rope=_hr, peers_1d=peers, tp_axis="model",
                    )

                try:
                    pl.pallas_call = _interp_pc
                    q0, kv0, g0 = jax.shard_map(_ref, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(_cand, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                finally:
                    pl.pallas_call = orig_pc
                self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)

    def test_w25_l61_kv_only_and_qg_128_interpret_and_aot(self):
        """Verify pre-short-w25 L61 KV-only + QG-128 TPU7x AOT & race-free 0-ULP Interpret parity."""
        import jax
        import jax.numpy as jnp
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1

        # 1. TPU7x AOT IMEM + VMEM check across TP=8 and TP=16 (ck=4096, 8192, RoPE & NoPE).
        for topo_name, tp_deg, h_q, h_kv in (
            ("tpu7x=2x2x1", 8, 16, 2),
            ("tpu7x=2x2x2", 16, 8, 1),
        ):
            q_size, kv_cols = h_q * 64, 2 * h_kv * 64
            qkv_cols = q_size + kv_cols
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(tp_deg), ("model",))
            sh_t = NamedSharding(mesh_t, P("model"))
            for ck_val in (4096, 8192):
                for has_rope in (True, False):
                    with (
                        self.subTest(aot_tp=tp_deg, ck=ck_val, has_rope=has_rope),
                        mock.patch(
                            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                            return_value="TPU v7",
                        ),
                        tpu_info_for_cpu_export(),
                    ):
                        def _aot_kv(x, wq, wqs, cs, sn, peers, _hr=has_rope):
                            kv_3d = kernel_a1.pallas_a1_l61_kv_only(
                                x[0], wq[0], wqs[0],
                                cs[0] if _hr else None, sn[0] if _hr else None,
                                h_q_local=h_q, h_kv_local=h_kv,
                                has_rope=_hr, peers_1d=peers[0], tp_axis="model",
                            )
                            c_tok = tp_deg * ck_val
                            kv_p = kernel_a1.pallas_pack_ulysses_kv_for_rpa(
                                kv_3d.reshape(c_tok, kv_cols), h_kv_local=h_kv, tm=512
                            )
                            return kv_p[None]

                        comp_kv = jax.jit(
                            jax.shard_map(
                                _aot_kv, mesh=mesh_t, in_specs=(P("model"),) * 6,
                                out_specs=P("model"), check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((tp_deg, ck_val, 8192), jnp.float8_e4m3fn, sharding=sh_t),
                            jax.ShapeDtypeStruct((tp_deg, tp_deg, 8192, qkv_cols), jnp.float8_e4m3fn, sharding=sh_t),
                            jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32, sharding=sh_t),
                            jax.ShapeDtypeStruct((tp_deg, ck_val, 128), jnp.float32, sharding=sh_t),
                            jax.ShapeDtypeStruct((tp_deg, ck_val, 128), jnp.float32, sharding=sh_t),
                            jax.ShapeDtypeStruct((tp_deg, tp_deg), jnp.int32, sharding=sh_t),
                        ).lower(lowering_platforms=("tpu",)).compile()
                        self.assertLess(comp_kv.memory_analysis().generated_code_size_in_bytes, 900_000)

                        if ck_val == 4096:
                            def _aot_qg(x, wq, wqs, wg, wgs, cs, sn, _hr=has_rope):
                                q5, g2 = kernel_a1.pallas_a1_l61_qg_128(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0],
                                    cs[0] if _hr else None, sn[0] if _hr else None,
                                    h_q_local=h_q, h_kv_local=h_kv, has_rope=_hr,
                                    sub_n_q=256 if h_kv == 1 else 512,
                                )
                                return q5[None], g2[None]

                            comp_qg = jax.jit(
                                jax.shard_map(
                                    _aot_qg, mesh=mesh_t, in_specs=(P("model"),) * 7,
                                    out_specs=(P("model"),) * 2, check_vma=False,
                                )
                            ).trace(
                                jax.ShapeDtypeStruct((tp_deg, 128, 8192), jnp.float8_e4m3fn, sharding=sh_t),
                                jax.ShapeDtypeStruct((tp_deg, 8192, q_size), jnp.float8_e4m3fn, sharding=sh_t),
                                jax.ShapeDtypeStruct((tp_deg, 1, q_size), jnp.float32, sharding=sh_t),
                                jax.ShapeDtypeStruct((tp_deg, 8192, q_size), jnp.float8_e4m3fn, sharding=sh_t),
                                jax.ShapeDtypeStruct((tp_deg, 1, q_size), jnp.float32, sharding=sh_t),
                                jax.ShapeDtypeStruct((tp_deg, 128, 128), jnp.float32, sharding=sh_t),
                                jax.ShapeDtypeStruct((tp_deg, 128, 128), jnp.float32, sharding=sh_t),
                            ).lower(lowering_platforms=("tpu",)).compile()
                            self.assertLess(comp_qg.memory_analysis().generated_code_size_in_bytes, 600_000)

        # 2. Race-free Interpret 0-ULP parity vs full A1 + pack across h_kv=2 (tp=8) & h_kv=1 (tp=4).
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        orig_pc = pl.pallas_call

        def _interp_dma(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pc(*args, **kwargs)

        def _interp_true(*args, **kwargs):
            kwargs.setdefault("interpret", True)
            return orig_pc(*args, **kwargs)

        for tp_deg, h_q, h_kv in ((8, 16, 2), (4, 8, 1)):
            mesh_cpu = Mesh(np.array(devs[:tp_deg]), ("model",))
            q_size, kv_cols = h_q * 64, 2 * h_kv * 64
            qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
            c_k = 512 if h_kv == 2 else 128
            dim_k = 128
            in_sp = (
                P("model", None), P(None, None, None), P(None, None, None),
                P(None, None), P(None, None), P("model", None), P("model", None),
            )
            out_sp_ref = (P("model", None, None), P("model", None, None), P("model", None))
            for has_rope in (True, False):
                with self.subTest(interp_tp=tp_deg, has_rope=has_rope):
                    key = jax.random.PRNGKey(2500 + tp_deg * 10 + (1 if has_rope else 0))
                    k1, k2, k3, k4 = jax.random.split(key, 4)
                    x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                    wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                    wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                    ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                    cs = jnp.cos(ang) if has_rope else jnp.ones((tp_deg * c_k, 128), jnp.float32)
                    sn = jnp.sin(ang) if has_rope else jnp.zeros((tp_deg * c_k, 128), jnp.float32)
                    idx_128 = jnp.arange(128, dtype=jnp.int32) * tp_deg % (tp_deg * c_k)

                    def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _hr=has_rope):
                        return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x_, wq_, wqs_, wg_, wgs_, cs_ if _hr else None, sn_ if _hr else None,
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.bfloat16,
                            has_rope=_hr, tp_axis="model",
                        )

                    def _cand_kv(x_, wq_, wqs_, cs_, sn_, _hr=has_rope):
                        return kernel_a1.pallas_a1_l61_kv_only(
                            x_, wq_, wqs_, cs_ if _hr else None, sn_ if _hr else None,
                            h_q_local=h_q, h_kv_local=h_kv, has_rope=_hr, tp_axis="model",
                        )

                    try:
                        pl.pallas_call = _interp_dma
                        q0, kv0, g0 = jax.shard_map(_ref, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp_ref, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                        kv1 = jax.shard_map(
                            _cand_kv, mesh=mesh_cpu,
                            in_specs=(P("model", None), P(None, None, None), P(None, None, None), P("model", None), P("model", None)),
                            out_specs=P("model", None, None), check_vma=False,
                        )(x, wq, wqs, cs, sn)
                    finally:
                        pl.pallas_call = orig_pc
                    self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)

                    # Single-device bitcast pack & QG-128 parity (avoiding shard_map BitcastTransform).
                    with jax.default_device(devs[0]):
                        c_tok = tp_deg * c_k
                        x_128 = jax.device_put(x[idx_128], devs[0])
                        cs_128 = jax.device_put(cs[idx_128], devs[0]) if has_rope else None
                        sn_128 = jax.device_put(sn[idx_128], devs[0]) if has_rope else None
                        try:
                            pl.pallas_call = _interp_true
                            q0_by_r = q0.reshape(tp_deg, tp_deg, c_k, q_size)
                            kv0_by_r = kv0.reshape(tp_deg, tp_deg, c_k, kv_cols)
                            for r in range(min(2, tp_deg)):
                                q3_r = jax.device_put(q0_by_r[r].reshape(c_tok, q_size), devs[0])
                                kv3_r = jax.device_put(kv0_by_r[r].reshape(c_tok, kv_cols), devs[0])
                                q5_ref, kv4_ref = kernel_a1.pallas_pack_ulysses_qkv_for_rpa(
                                    q3_r, kv3_r, h_q_local=h_q, h_kv_local=h_kv, tm=512,
                                )
                                kv4_cand = kernel_a1.pallas_pack_ulysses_kv_for_rpa(
                                    kv3_r, h_kv_local=h_kv, tm=512,
                                )
                                self.assertEqual(int(jnp.sum(kv4_ref.view(jnp.uint8) != kv4_cand.view(jnp.uint8))), 0)
                                wq_r = jax.device_put(wq[r, :, :q_size], devs[0])
                                wqs_r = jax.device_put(wqs[r, :, :q_size], devs[0])
                                wg_r = jax.device_put(wg[:, r * q_size : (r + 1) * q_size], devs[0])
                                wgs_r = jax.device_put(wgs[:, r * q_size : (r + 1) * q_size], devs[0])
                                q5_128, g2_128 = kernel_a1.pallas_a1_l61_qg_128(
                                    x_128, wq_r, wqs_r, wg_r, wgs_r, cs_128, sn_128,
                                    h_q_local=h_q, h_kv_local=h_kv, has_rope=has_rope,
                                    sub_n_q=256 if h_kv == 1 else 512,
                                )
                                self.assertEqual(
                                    int(jnp.sum(q5_ref[:, idx_128].view(jnp.uint16) != q5_128.view(jnp.uint16))),
                                    0,
                                )
                                g_ref_r = np.asarray(g0[idx_128, r * q_size : (r + 1) * q_size], dtype=np.float32)
                                self.assertEqual(
                                    float(np.max(np.abs(g_ref_r - np.asarray(g2_128, dtype=np.float32)))),
                                    0.0,
                                )
                        finally:
                            pl.pallas_call = orig_pc

    def test_w25_l61_pruned_v10_sp_routing_and_parity(self):
        """Verify integration._l61_pruned_ulysses_v10_attn_inputs routing & fallback."""
        import types
        import torch
        from sglang_tpu.muse_prefill_kernels import integration

        _TP, _CK, _H, _QLOC = 8, 128, 128, 1024
        full_kv = torch.arange(_TP * _CK * 4 * 128, dtype=torch.uint8).reshape(_TP * _CK, 1, 4, 128)
        full_q = torch.randn((1, _TP * _CK, _QLOC // 128, 2, 128), dtype=torch.bfloat16)
        full_gate = torch.randn((_CK, _TP * _QLOC), dtype=torch.bfloat16)

        calls = {"kv": 0, "qg": 0, "kv_nope": 0, "qg_nope": 0, "full": 0}

        def _fake_kv(x, wq, wqs, cs, sn, nope=False):
            calls["kv_nope" if nope else "kv"] += 1
            return full_kv

        def _fake_qg(x128, wq, wqs, wg, wgs, cs128, sn128, nope=False):
            calls["qg_nope" if nope else "qg"] += 1
            return full_q[:, :128], full_gate[:128, :_QLOC]

        def _fake_full(x, wq, wqs, wg, wgs, cs, sn):
            calls["full"] += 1
            return full_q, full_kv, full_gate

        be_fake = types.SimpleNamespace(write_kv_only=lambda *a, **kw: None)
        dummy = types.SimpleNamespace(
            tp_size=_TP,
            tp_rank=2,
            ops=types.SimpleNamespace(
                a1_ulysses_l61_kv_only=lambda *a: _fake_kv(*a, nope=False),
                a1_ulysses_l61_kv_only_nope=lambda *a: _fake_kv(*a, nope=True),
                a1_ulysses_l61_qg_128=lambda *a: _fake_qg(*a, nope=False),
                a1_ulysses_l61_qg_128_nope=lambda *a: _fake_qg(*a, nope=True),
                a1_ulysses_full=_fake_full,
                a1_ulysses_full_nope=_fake_full,
                sum_stream=lambda x: x,
            ),
            _prepare_ulysses_chunks=integration.MusePrefillKernels._prepare_ulysses_chunks.__get__(
                types.SimpleNamespace()
            ),
            _can_use_a1_ulysses_full_chunks=lambda eff_chunks, trap_ctx: True,
        )
        dummy._prepare_ulysses_chunks = integration.MusePrefillKernels._prepare_ulysses_chunks.__get__(dummy)
        dummy._l61_pruned_ulysses_v10_attn_inputs = integration.MusePrefillKernels._l61_pruned_ulysses_v10_attn_inputs.__get__(dummy)

        lw = types.SimpleNamespace(
            wqkvg=torch.ones((_TP, _H, _QLOC + 256), dtype=torch.float8_e4m3fn),
            wqkvg_scale_3d=torch.ones((_TP, 1, _QLOC + 256)),
            w_gate=(torch.randn((_H, _TP * _QLOC)) * 0.1).to(torch.float8_e4m3fn),
            w_gate_scale_2d=torch.ones((1, _TP * _QLOC)),
        )
        x_in = torch.ones((_CK, _H), dtype=torch.bfloat16)
        rope_own = (torch.ones((_CK, 128)), torch.zeros((_CK, 128)))
        rope_full = (torch.ones((_TP * _CK, 128)), torch.zeros((_TP * _CK, 128)))
        idx_128 = torch.zeros((128,), dtype=torch.long)
        eff_idx = torch.tensor([2 * _CK + 5, 0], dtype=torch.long)
        idx_128[:2] = eff_idx
        active = torch.tensor([True, False])
        rope_attn = types.SimpleNamespace(attn="m", rotary_emb=object())
        nope_attn = types.SimpleNamespace(attn="m", rotary_emb=None)

        qp, gp, kvp = dummy._l61_pruned_ulysses_v10_attn_inputs(
            weights=lw, attn_in=x_in, rope=rope_own, chunks=None, rope_chunks=None,
            chunk_metas=None, forward_batch=None, attn=rope_attn, be=be_fake,
            idx_128=idx_128, eff_idx=eff_idx, active=active, bs=2, q_size=_QLOC,
            t_shard=_CK, inv_cm_perm=None,
        )
        self.assertEqual(calls["kv"], 1)
        self.assertEqual(calls["qg"], 1)
        self.assertEqual(calls["full"], 0)
        self.assertEqual(qp.shape, (1, 128, _QLOC // 128, 2, 128))
        self.assertEqual(gp.shape, (128, _QLOC))
        self.assertEqual(kvp.shape, (128, 1, 4, 128))
        self.assertEqual(float(gp[1:].abs().max()), 0.0)

        dummy._l61_pruned_ulysses_v10_attn_inputs(
            weights=lw, attn_in=x_in, rope=rope_full, chunks=None, rope_chunks=None,
            chunk_metas=None, forward_batch=None, attn=nope_attn, be=be_fake,
            idx_128=idx_128, eff_idx=eff_idx, active=active, bs=2, q_size=_QLOC,
            t_shard=_CK, inv_cm_perm=None,
        )
        self.assertEqual(calls["kv_nope"], 1)
        self.assertEqual(calls["qg_nope"], 1)

        # Fallback when inv_cm_perm is provided or pad_bs > 128 -> stock cand72 fallback.
        dummy_stock = types.SimpleNamespace(
            tp_size=dummy.tp_size,
            tp_rank=dummy.tp_rank,
            ops=types.SimpleNamespace(
                a1_ulysses_l61_kv_only=None,
                a1_ulysses_l61_kv_only_nope=None,
                a1_ulysses_l61_qg_128=None,
                a1_ulysses_l61_qg_128_nope=None,
                a1_ulysses_full=_fake_full,
                a1_ulysses_full_nope=_fake_full,
                sum_stream=lambda x: x,
            ),
            _prepare_ulysses_chunks=dummy._prepare_ulysses_chunks,
            _can_use_a1_ulysses_full_chunks=dummy._can_use_a1_ulysses_full_chunks,
        )
        dummy_stock._l61_pruned_ulysses_v10_attn_inputs = (
            integration.MusePrefillKernels._l61_pruned_ulysses_v10_attn_inputs.__get__(
                dummy_stock
            )
        )

        # 1) bs = 160 (128 < bs <= 256, pad_bs = 256) must take the 256-row fallback.
        bs_160 = 160
        eff_160 = torch.tensor([(i * 5) % (_TP * _CK) for i in range(bs_160)], dtype=torch.long)
        idx_256 = torch.nn.functional.pad(eff_160, (0, 256 - bs_160))
        active_160 = torch.tensor([i < 150 for i in range(bs_160)], dtype=torch.bool)
        calls_before = dict(calls)
        qp_256, gp_256, kvp_256 = dummy._l61_pruned_ulysses_v10_attn_inputs(
            weights=lw, attn_in=x_in, rope=rope_own, chunks=None, rope_chunks=None,
            chunk_metas=None, forward_batch=None, attn=rope_attn, be=be_fake,
            idx_128=idx_256, eff_idx=eff_160, active=active_160, bs=bs_160,
            q_size=_QLOC, t_shard=_CK, inv_cm_perm=None, pad_bs=256,
        )
        self.assertEqual(calls["kv"], calls_before["kv"])
        self.assertEqual(calls["qg"], calls_before["qg"])
        self.assertEqual(calls["full"], calls_before["full"] + 1)
        qp_ref_256, gp_ref_256, kvp_ref_256 = dummy_stock._l61_pruned_ulysses_v10_attn_inputs(
            weights=lw, attn_in=x_in, rope=rope_own, chunks=None, rope_chunks=None,
            chunk_metas=None, forward_batch=None, attn=rope_attn, be=be_fake,
            idx_128=idx_256, eff_idx=eff_160, active=active_160, bs=bs_160,
            q_size=_QLOC, t_shard=_CK, inv_cm_perm=None, pad_bs=256,
        )
        self.assertEqual(qp_256.shape, (1, 256, _QLOC // 128, 2, 128))
        self.assertEqual(gp_256.shape, (256, _QLOC))
        self.assertEqual(kvp_256.shape, (256, 1, 4, 128))
        self.assertTrue(torch.equal(qp_256, qp_ref_256))
        self.assertTrue(torch.equal(gp_256, gp_ref_256))
        self.assertTrue(torch.equal(kvp_256.view(torch.uint8), kvp_ref_256.view(torch.uint8)))

        # 2) Multi-chunk CCS=1 (chunks=(128, 256, 128), inv_cm_perm != None) exact 8-rank parity.
        from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import to_chunk_major_perm

        ccs_chunks = (128, 256, 128)
        t_sh_ccs = sum(ccs_chunks)
        t_tot_ccs = _TP * t_sh_ccs
        perm_cm = torch.tensor(to_chunk_major_perm(_TP, ccs_chunks), dtype=torch.long)
        inv_cm = torch.empty_like(perm_cm)
        inv_cm[perm_cm] = torch.arange(t_tot_ccs, dtype=torch.long)
        x_global = torch.randn((t_tot_ccs, _H), dtype=torch.bfloat16)
        cos_global = torch.randn((t_tot_ccs, 128), dtype=torch.float32)
        sin_global = torch.randn((t_tot_ccs, 128), dtype=torch.float32)
        kv_global = torch.arange(t_tot_ccs * 4 * 128, dtype=torch.uint8).reshape(t_tot_ccs, 1, 4, 128)

        x_cm_all = x_global.index_select(0, perm_cm).reshape(_TP, t_sh_ccs, _H)
        chunk_offs = []
        c_cursor = 0
        for c_k in ccs_chunks:
            chunk_offs.append((c_cursor, c_cursor + _TP * c_k))
            c_cursor += _TP * c_k

        cos_own_all = cos_global.index_select(0, perm_cm).reshape(_TP, t_sh_ccs, 128)
        sin_own_all = sin_global.index_select(0, perm_cm).reshape(_TP, t_sh_ccs, 128)

        bs_ccs = 10
        eff_ccs = torch.tensor([0, 128, 260, 1500, 2200, 3071, 3500, 4095, 0, 0], dtype=torch.long)
        active_ccs = torch.tensor([True] * 8 + [False, False], dtype=torch.bool)
        idx_ccs_128 = torch.nn.functional.pad(eff_ccs, (0, 128 - bs_ccs))

        def _build_args(r, rope_own_flag):
            x_r = x_cm_all[r]
            x_parts = []
            r_off = 0
            for c_k in ccs_chunks:
                x_parts.append(x_r[r_off : r_off + c_k])
                r_off += c_k
            if rope_own_flag:
                rp_parts = []
                r_off = 0
                for c_k in ccs_chunks:
                    rp_parts.append((cos_own_all[r, r_off : r_off + c_k], sin_own_all[r, r_off : r_off + c_k]))
                    r_off += c_k
            else:
                rp_parts = [(cos_global[s0:s1], sin_global[s0:s1]) for s0, s1 in chunk_offs]
            return x_r, x_parts, rp_parts

        for rope_own_flag, is_nope_flag in ((True, False), (False, False), (True, True)):
            attn_obj = nope_attn if is_nope_flag else rope_attn
            per_rank = [_build_args(r, rope_own_flag) for r in range(_TP)]

            def _run_ccs(rank_id, use_fast):
                x_r, x_parts, rp_parts = per_rank[rank_id]
                cm_128 = torch.nn.functional.pad(inv_cm.index_select(0, eff_ccs), (0, 128 - bs_ccs))
                act_128 = torch.nn.functional.pad(active_ccs, (0, 128 - bs_ccs))

                def _row_gate(x_rows, c_rows):
                    base = x_rows[:, :1].repeat(1, _TP * _QLOC)
                    if not is_nope_flag:
                        base = base + c_rows[:, :1].to(torch.bfloat16)
                    return base

                def _sum_stream_sim(local_tensor):
                    if local_tensor.shape[0] == bs_ccs:
                        acc = torch.zeros_like(local_tensor)
                        cm_bs = inv_cm.index_select(0, eff_ccs)
                        for rr in range(_TP):
                            xr_rr, _, _ = per_rank[rr]
                            t_st = rr * t_sh_ccs
                            in_r = (cm_bs >= t_st) & (cm_bs < t_st + t_sh_ccs) & active_ccs
                            loc_i = (cm_bs - t_st).clamp(0, t_sh_ccs - 1)
                            g_rr = _row_gate(xr_rr, cos_own_all[rr])
                            acc = acc + torch.where(in_r.unsqueeze(1), g_rr.index_select(0, loc_i), 0.0)
                        return acc
                    acc = torch.zeros_like(local_tensor)
                    r_lo, r_hi = rank_id * t_sh_ccs, (rank_id + 1) * t_sh_ccs
                    in_self = (cm_128 >= r_lo) & (cm_128 < r_hi) & act_128
                    loc_self = (cm_128 - r_lo).clamp(0, t_sh_ccs - 1)
                    is_x = local_tensor.dtype == torch.bfloat16
                    is_cos = (not is_x) and torch.equal(
                        local_tensor,
                        torch.where(in_self.unsqueeze(1), cos_own_all[rank_id].index_select(0, loc_self), cos_own_all[rank_id].new_zeros(())),
                    )
                    for rr in range(_TP):
                        xr_rr, _, _ = per_rank[rr]
                        t_st = rr * t_sh_ccs
                        in_r = (cm_128 >= t_st) & (cm_128 < t_st + t_sh_ccs) & act_128
                        loc_i = (cm_128 - t_st).clamp(0, t_sh_ccs - 1)
                        src = xr_rr if is_x else (cos_own_all[rr] if is_cos else sin_own_all[rr])
                        acc = acc + torch.where(in_r.unsqueeze(1), src.index_select(0, loc_i), src.new_zeros(()))
                    return acc

                def _kv_fn(xs, wq, wqs, cs, sn):
                    calls["kv_nope" if is_nope_flag else "kv"] += 1
                    k = next(i for i, xp in enumerate(x_parts) if torch.equal(xs, xp))
                    s0, s1 = chunk_offs[k]
                    return kv_global[s0:s1]

                def _full_fn(xs, wq, wqs, wg, wgs, cs, sn):
                    calls["full"] += 1
                    k = next(i for i, xp in enumerate(x_parts) if torch.equal(xs, xp))
                    s0, s1 = chunk_offs[k]
                    c_k = ccs_chunks[k]
                    c_off_r = sum(ccs_chunks[:k])
                    g_k = _row_gate(xs, cos_own_all[rank_id, c_off_r : c_off_r + c_k])
                    q_k = x_global[s0:s1, :128].reshape(1, _TP * c_k, 1, 1, 128).repeat(1, 1, _QLOC // 128, 2, 128)
                    return q_k, kv_global[s0:s1], g_k

                def _qg_fn(x128, wq, wqs, wg, wgs, cs128, sn128):
                    calls["qg_nope" if is_nope_flag else "qg"] += 1
                    self.assertTrue(torch.equal(x128[:8], x_global[eff_ccs[:8]]))
                    if not is_nope_flag:
                        self.assertTrue(torch.equal(cs128[:8], cos_global[eff_ccs[:8]]))
                        self.assertTrue(torch.equal(sn128[:8], sin_global[eff_ccs[:8]]))
                    q_128 = x128[:, :128].reshape(1, 128, 1, 1, 128).repeat(1, 1, _QLOC // 128, 2, 128)
                    g_128 = _row_gate(x128, cs128)[:, rank_id * _QLOC : (rank_id + 1) * _QLOC]
                    return q_128, g_128

                be_rec = []
                be_obj = types.SimpleNamespace(
                    write_kv_only=lambda kv, *a, **kw: be_rec.append(kv.view(torch.uint8).clone())
                )
                pk = types.SimpleNamespace(
                    tp_size=_TP,
                    tp_rank=rank_id,
                    ops=types.SimpleNamespace(
                        a1_ulysses_l61_kv_only=_kv_fn if use_fast else None,
                        a1_ulysses_l61_kv_only_nope=_kv_fn if use_fast else None,
                        a1_ulysses_l61_qg_128=_qg_fn if use_fast else None,
                        a1_ulysses_l61_qg_128_nope=_qg_fn if use_fast else None,
                        a1_ulysses_full=_full_fn,
                        a1_ulysses_full_nope=_full_fn,
                        sum_stream=_sum_stream_sim,
                    ),
                    _can_use_a1_ulysses_full_chunks=lambda ec, tc: True,
                )
                pk._prepare_ulysses_chunks = integration.MusePrefillKernels._prepare_ulysses_chunks.__get__(pk)
                pk._l61_pruned_ulysses_v10_attn_inputs = integration.MusePrefillKernels._l61_pruned_ulysses_v10_attn_inputs.__get__(pk)
                res = pk._l61_pruned_ulysses_v10_attn_inputs(
                    weights=lw,
                    attn_in=x_r,
                    rope=(cos_global, sin_global),
                    chunks=ccs_chunks,
                    rope_chunks=tuple(rp_parts),
                    chunk_metas=("m0", "m1", "m2"),
                    forward_batch=None,
                    attn=attn_obj,
                    be=be_obj,
                    idx_128=idx_ccs_128,
                    eff_idx=eff_ccs,
                    active=active_ccs,
                    bs=bs_ccs,
                    q_size=_QLOC,
                    t_shard=t_sh_ccs,
                    inv_cm_perm=inv_cm,
                    pad_bs=128,
                )
                return res, be_rec

            cb = dict(calls)
            (qp_f, gp_f, kvp_f), be_f = _run_ccs(rank_id=2, use_fast=True)
            self.assertEqual(calls["full"], cb["full"])
            self.assertEqual(len(be_f), 3)
            (qp_s, gp_s, kvp_s), be_s = _run_ccs(rank_id=2, use_fast=False)
            self.assertEqual(len(be_s), 3)
            for kf, ks in zip(be_f, be_s):
                self.assertTrue(torch.equal(kf, ks))
            self.assertTrue(torch.equal(qp_f[:, :8], qp_s[:, :8]))
            self.assertTrue(torch.equal(gp_f, gp_s))
            self.assertTrue(torch.equal(kvp_f.view(torch.uint8)[:8], kvp_s.view(torch.uint8)[:8]))
            self.assertEqual(float(gp_f[8:].abs().max()), 0.0)

        # 3) Real integration._ops.__wrapped__ CPU StableHLO lowering for L61 ops (shard_map in_specs check).
        import jax
        from jax.experimental import topologies
        from jax.sharding import Mesh
        import numpy as np
        from unittest import mock
        from sglang_tpu import pallas_jax_op
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        captured_exports = {}

        def _capture_export(name, fn, *, mesh=None, input_partition_specs=None, output_partition_specs=None, donate_argnums=None):
            captured_exports[name] = (fn, mesh, tuple(input_partition_specs or ()), tuple(output_partition_specs or ()))
            return name

        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        with (
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh16),
            mock.patch.object(pallas_jax_op, "cpu_export_jax_op", side_effect=_capture_export),
        ):
            ops_l61 = integration._ops.__wrapped__(
                8, 1, "v10_sp", "v16", False, 1e-6,
                a1_rpa_layout=True, causal_chunk_stream=True, l61_prune=True,
            )
        import inspect
        for exp_name, (exp_fn, _, _, _) in captured_exports.items():
            with self.subTest(verify_sig=exp_name):
                pallas_jax_op.pallas_impl._verify_signature(
                    inspect.signature(exp_fn, follow_wrapped=False)
                )
        self.assertIsNotNone(ops_l61.a1_ulysses_l61_kv_only)
        self.assertIsNotNone(ops_l61.a1_ulysses_l61_qg_128)
        for op_key in (
            ops_l61.a1_ulysses_l61_kv_only,
            ops_l61.a1_ulysses_l61_kv_only_nope,
            ops_l61.a1_ulysses_l61_qg_128,
            ops_l61.a1_ulysses_l61_qg_128_nope,
        ):
            fn, mesh, in_sp, out_sp = captured_exports[op_key]
            is_qg = "qg128" in op_key
            n_row = 128 if is_qg else 512
            t_args = [
                torch.empty((n_row, 8192), dtype=torch.bfloat16),
                torch.empty((16, 8192, 640), dtype=torch.float8_e4m3fn),
                torch.empty((16, 1, 640), dtype=torch.float32),
            ]
            if is_qg:
                t_args.extend([
                    torch.empty((8192, 8192), dtype=torch.float8_e4m3fn),
                    torch.empty((1, 8192), dtype=torch.float32),
                ])
            t_args.extend([
                torch.empty((n_row, 128), dtype=torch.float32),
                torch.empty((n_row, 128), dtype=torch.float32),
            ])
            j_args = pallas_jax_op._jax_placeholders(t_args, mesh=mesh, partition_specs=in_sp)
            with tpu_info_for_cpu_export(), jax._src.config.export_ignore_forward_compatibility(True):
                jitted = jax.jit(
                    fn,
                    out_shardings=(
                        jax.sharding.NamedSharding(mesh, out_sp[0])
                        if len(out_sp) == 1
                        else tuple(jax.sharding.NamedSharding(mesh, s) for s in out_sp)
                    ),
                )
                lowered = jitted.lower(*j_args)
                out_avals = jax.eval_shape(fn, *j_args)
            self.assertIn("stablehlo", str(lowered.compiler_ir("stablehlo"))[:200])
            if is_qg:
                self.assertEqual(tuple(out_avals[0].shape), (16, 128, 4, 2, 128))
                self.assertEqual(tuple(out_avals[1].shape), (16 * 128, 512))
            else:
                self.assertEqual(tuple(out_avals.shape), (16 * 16 * 512, 1, 4, 128))

    def test_w25b_l61_real_cpu_export_jax_op_and_verify_signature(self):
        """Regression test for integration.py:2554-2584: invoke real cpu_export_jax_op (no mock) with l61_prune=True."""
        import jax
        from jax.experimental import topologies
        from jax.sharding import Mesh
        import numpy as np
        import torch
        from unittest import mock

        from sglang_tpu.muse_prefill_kernels import integration

        for topo_name, tp_deg, h_q, h_kv in (
            ("tpu7x=2x2x2", 16, 8, 1),
            ("tpu7x=2x2x1", 8, 16, 2),
        ):
            with self.subTest(real_cpu_export_tp=tp_deg):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(tp_deg), ("model",))
                with mock.patch(
                    "sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh
                ):
                    ops_real = integration._ops.__wrapped__(
                        h_q,
                        h_kv,
                        "v10_sp",
                        "v16",
                        False,
                        1e-6,
                        a1_rpa_layout=True,
                        causal_chunk_stream=True,
                        l61_prune=True,
                    )
                for attr in (
                    "a1_ulysses_l61_kv_only",
                    "a1_ulysses_l61_kv_only_nope",
                    "a1_ulysses_l61_qg_128",
                    "a1_ulysses_l61_qg_128_nope",
                ):
                    op = getattr(ops_real, attr)
                    self.assertIsNotNone(op, msg=attr)
                    self.assertTrue(callable(op), msg=attr)

    def test_w28_entry_fused_gather_a2a_norm_parity_and_aot(self):
        """Verify pre-short-w28 AI-2 fused gather+A2A+RMSNorm: chunk helper, 8/16-dev Interpret, and TPU7x AOT."""
        import gc
        import os
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from unittest import mock

        from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        self.assertEqual(entry_exit._resolve_fused_gather_chunk_t(65536, 16), 65536)
        self.assertEqual(entry_exit._resolve_fused_gather_chunk_t(98304, 16), 49152)
        self.assertEqual(entry_exit._resolve_fused_gather_chunk_t(131072, 16), 65536)
        self.assertEqual(entry_exit._resolve_fused_gather_chunk_t(262144, 16), 65536)
        self.assertEqual(entry_exit._resolve_fused_gather_chunk_t(131072, 8), 65536)
        self.assertEqual(entry_exit._resolve_fused_gather_chunk_t(2048, 16), 2048)
        self.assertIsNone(entry_exit._resolve_fused_gather_chunk_t(1024, 16))
        self.assertIsNone(entry_exit._resolve_fused_gather_chunk_t(512, 8))

        cpu_devs = jax.devices("cpu")
        ip = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        try:
            self.assertGreaterEqual(len(cpu_devs), 8)
            rng = np.random.default_rng(2808)
            # Cover fused gather (`v_rows >= 1024`) across tm=64/s0=False (sp_entry_col_a2a default g_batch)
            # and tm=128/s0=True (direct g_batch=16 for fast Interpret), plus fallback paths (`t_shard < 128`
            # and non-16-aligned `v_rows=20`).
            interp_cases = [
                (8, 1024, 1000, 1024, False, None),
                (4, 1024, 1000, 1024, True, 16),
                (8, 1024, 1000, 512, True, None),
                (8, 20, 20, 2048, True, None),
            ]
            for tp_n, vocab, org_vocab, t_tot, s0, gb_ov in interp_cases:
                mesh_cpu = Mesh(np.array(cpu_devs[:tp_n]), ("model",))
                emb_col = jnp.asarray(
                    (rng.standard_normal((vocab, 8192)) * 0.25).astype(np.float32),
                    jnp.bfloat16,
                )
                ids_np = rng.integers(0, org_vocab, size=(t_tot,), dtype=np.int32)
                ids_np[0] = -1
                ids_np[7] = -99
                ids_np[-1] = org_vocab + 3
                ids = jnp.asarray(ids_np)
                with self.subTest(tp=tp_n, vocab=vocab, t=t_tot, start_is_zero=s0, gb=gb_ov):
                    out_sp = P("model", None) if s0 else P()
                    with mock.patch.dict(
                        os.environ, {"SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1"}
                    ):
                        with pltpu.force_tpu_interpret_mode(ip):
                            def _run_cand(x, e, _tp=tp_n, _ov=org_vocab, _s0=s0, _gb=gb_ov):
                                if _gb is None:
                                    return entry_exit.sp_entry_col_a2a(
                                        x, e, org_vocab_size=_ov, start_is_zero=_s0, tp_axis="model"
                                    )
                                nrm = entry_exit.pallas_entry_fused_gather_a2a_norm(
                                    x,
                                    e,
                                    org_vocab_size=_ov,
                                    tp_deg=_tp,
                                    tp_axis="model",
                                    out_dtype=jnp.float32 if _s0 else jnp.bfloat16,
                                    g_batch=_gb,
                                )
                                return nrm.reshape(x.shape[0], e.shape[1]) if _s0 else nrm

                            got = jax.jit(
                                jax.shard_map(
                                    _run_cand,
                                    mesh=mesh_cpu,
                                    in_specs=(P(), P(None, "model")),
                                    out_specs=out_sp,
                                    check_vma=False,
                                )
                            )(ids, emb_col)
                    with mock.patch.dict(
                        os.environ, {"SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "0"}
                    ):
                        ref = jax.jit(
                            jax.shard_map(
                                lambda x, e: entry_exit.sp_entry_col_a2a(
                                    x,
                                    e,
                                    org_vocab_size=org_vocab,
                                    start_is_zero=s0,
                                    tp_axis="model",
                                ),
                                mesh=mesh_cpu,
                                in_specs=(P(), P(None, "model")),
                                out_specs=out_sp,
                                check_vma=False,
                            )
                        )(ids, emb_col)
                    diff = float(
                        np.max(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32)))
                    )
                    self.assertEqual(diff, 0.0)

            for topo_name, tp_ws, t_list in (
                ("tpu7x=2x2x1", 8, (8192, 32768, 65536, 131072)),
                ("tpu7x=2x2x2", 16, (16384, 65536, 131072)),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices[:tp_ws]), ("model",))
                sh_r = NamedSharding(mesh, P())
                sh_emb = NamedSharding(mesh, P(None, "model"))
                with (
                    mock.patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                    jax.default_device(jax.devices("cpu")[0]),
                ):
                    for t_tot in t_list:
                        with self.subTest(aot_topo=topo_name, t=t_tot):
                            with mock.patch.dict(
                                os.environ, {"SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1"}
                            ):
                                low = (
                                    jax.jit(
                                        jax.shard_map(
                                            lambda x, e: entry_exit.sp_entry_col_a2a(
                                                x,
                                                e,
                                                org_vocab_size=130000,
                                                start_is_zero=True,
                                                tp_axis="model",
                                            ),
                                            mesh=mesh,
                                            in_specs=(P(), P(None, "model")),
                                            out_specs=P("model", None),
                                            check_vma=False,
                                        )
                                    )
                                    .trace(
                                        jax.ShapeDtypeStruct((t_tot,), jnp.int32, sharding=sh_r),
                                        jax.ShapeDtypeStruct(
                                            (131072, 8192), jnp.bfloat16, sharding=sh_emb
                                        ),
                                    )
                                    .lower(lowering_platforms=("tpu",))
                                )
                            hlo = low.as_text("stablehlo")
                            self.assertIn("pallas_embed_rmsnorm_bf16_a2a_tm128", hlo)
                            self.assertNotIn("pallas_embed_rmsnorm_bf16_a2a_tm128_gather", hlo)
                            max_imem = 2_500_000
                            comp = low.compile()
                            imem = int(
                                getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1)
                            )
                            self.assertGreater(imem, 0)
                            self.assertLessEqual(
                                imem, max_imem, f"{topo_name} T={t_tot} imem={imem}"
                            )
        finally:
            jax.clear_caches()
            gc.collect()

    def test_w29_ak1_ak3_b2_static_fp8_and_bf16_router(self):
        """Verify AK-1 (static FP8 wpool LHS) and AK-3 (pure bf16 router) parity, race-safety, and AOT."""
        import gc
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        import torch

        from sglang_tpu.envs import envs
        from sglang_tpu.muse_prefill_kernels import eplb, integration
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
            kernel_b1,
            kernel_b2,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from sglang_tpu.pallas_jax_op import _jax_placeholders

        def _cos(a, b):
            af = np.asarray(a, dtype=np.float64).ravel()
            bf = np.asarray(b, dtype=np.float64).ravel()
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))

        rng = np.random.default_rng(292026)
        t_loc, h_dim, he_dim, n_exp = 256, 8192, 4096, 256
        attn = jnp.asarray((rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32), jnp.bfloat16)
        stream = jnp.asarray(rng.standard_normal((t_loc, h_dim)) * 0.30, jnp.float32)
        v8k = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        wr_f32 = jnp.asarray(rng.standard_normal((h_dim, n_exp)) * 0.05, jnp.float32)
        wr_hi = wr_f32.astype(jnp.bfloat16)
        wr_pre = jnp.concatenate([wr_hi, jnp.zeros_like(wr_hi)], axis=0)
        eb = jnp.zeros((n_exp,), jnp.float32)
        wp = jnp.asarray((rng.standard_normal((h_dim, he_dim)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)
        v4k = jnp.asarray(rng.uniform(0.5, 1.5, (he_dim,)), jnp.float32)
        pe_w = jnp.asarray(rng.uniform(-0.8, 3.6, (he_dim,)), jnp.bfloat16)

        with jax.default_device(jax.devices("cpu")[0]):
            for bad_s in (-0.5, 64.0):
                with self.assertRaises(ValueError):
                    kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=bad_s,
                    )

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        real_pc = pl.pallas_call

        def _interp_pc(*a, **kw):
            kw.setdefault("interpret", interp)
            return real_pc(*a, **kw)

        try:
            with (
                envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True),
                mock.patch.object(pl, "pallas_call", side_effect=_interp_pc),
            ):
                base = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                    router_mode="bf16_hilo_pre", fp8_wpool=True, emit_fp8_gmm=True,
                    static_fp8_scale=8.0, static_wpool_fp8_scale=0.0,
                )
                with self.subTest("ak3_bf16_pre_and_unsplit"):
                    r_bf16_pre = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=0.0,
                    )
                    r_bf16_raw = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream, v8k, v8k, v8k, wr_f32, eb, wp, v4k, pe_w,
                        router_mode="bf16", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=0.0,
                    )
                    np.testing.assert_array_equal(np.asarray(r_bf16_pre[0].astype(jnp.float32)), np.asarray(r_bf16_raw[0].astype(jnp.float32)))
                    np.testing.assert_array_equal(np.asarray(r_bf16_pre[2]), np.asarray(base[2]))
                    np.testing.assert_array_equal(np.asarray(r_bf16_pre[3]), np.asarray(r_bf16_raw[3]))
                    self.assertGreater(_cos(r_bf16_pre[0].astype(jnp.float32), base[0].astype(jnp.float32)), 0.9999)
                    self.assertGreater(_cos(r_bf16_pre[4].astype(jnp.float32), base[4].astype(jnp.float32)), 0.995)

                with self.subTest("ak1_static_wpool_fp8_dbl_bm128_and_bm256"):
                    for dbl_flag in (True, False):
                        with envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(dbl_flag):
                            r_ak1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                                attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                                router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                                static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                            )
                        np.testing.assert_array_equal(np.asarray(r_ak1[2]), np.asarray(base[2]))
                        self.assertGreater(_cos(r_ak1[0].astype(jnp.float32), base[0].astype(jnp.float32)), 0.998)
                        self.assertGreater(_cos(r_ak1[4].astype(jnp.float32), base[4].astype(jnp.float32)), 0.995)

                with self.subTest("ak1_row_range_b2_vecs_prescaled_pipe_chunks"):
                    b1_v, bias_p, w_hi_p, _ = kernel_b1.prepare_b1_static_inputs(
                        v8k, v8k, v8k, eb, wr_pre, router_mode="bf16_hilo_pre"
                    )
                    b2_v = kernel_b2.prepare_b2_static_inputs(v4k, pe_w)
                    b2_v = b2_v.at[1].set((b2_v[1].astype(jnp.float32) * 8.0).astype(b2_v.dtype))
                    c0 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream, b1_v, v8k, v8k, w_hi_p, bias_p, wp, b2_v, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, row_range=(0, 128),
                        full_stream_mid=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, b2_vecs_prescaled=True,
                        static_wpool_fp8_scale=4.0,
                    )
                    c1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream, b1_v, v8k, v8k, w_hi_p, bias_p, wp, b2_v, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, row_range=(128, 256),
                        stream_mid_prev=c0[2], emit_fp8_gmm=True,
                        static_fp8_scale=8.0, b2_vecs_prescaled=True,
                        static_wpool_fp8_scale=4.0,
                    )
                    full_ak1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(jnp.concatenate([c0[0], c1[0]], axis=0).astype(jnp.float32)),
                        np.asarray(full_ak1[0].astype(jnp.float32)),
                    )
                    np.testing.assert_array_equal(np.asarray(c1[2]), np.asarray(full_ak1[2]))
                    np.testing.assert_array_equal(
                        np.asarray(jnp.concatenate([c0[3], c1[3]], axis=0)),
                        np.asarray(full_ak1[3]),
                    )

                with self.subTest("kernel_b1_bf16_pre"):
                    b1_r = kernel_b1.pallas_postattn_res_prenorm_router_topk(
                        attn, stream, v8k, v8k, v8k, wr_pre, eb, router_mode="bf16_pre"
                    )
                    b1_raw = kernel_b1.pallas_postattn_res_prenorm_router_topk(
                        attn, stream, v8k, v8k, v8k, wr_f32, eb, router_mode="bf16"
                    )
                    np.testing.assert_array_equal(np.asarray(b1_r[0]), np.asarray(b1_raw[0]))
                    np.testing.assert_array_equal(np.asarray(b1_r[2]), np.asarray(b1_raw[2]))

            with self.subTest("integration_eplb_aot_and_mlir"):
                for topo_name, tp_ws in (("tpu7x=2x2x1", 8), ("tpu7x=2x2x2", 16)):
                    topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                    mesh = Mesh(np.array(topo.devices).reshape(tp_ws), ("model",))
                    integration._ops.cache_clear()
                    with (
                        envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2.override(4),
                        envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                        envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True),
                        envs.SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE.override(True),
                        envs.SGLANG_TPU_MUSE_KERNEL_ROUTER_BF16.override(True),
                        envs.SGLANG_TPU_MUSE_KERNEL_B2_STATIC_FP8_WPOOL.override(4.0),
                        envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8.override(6),
                        envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS.override(8.0),
                        envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS.override("1024:512,512"),
                        envs.SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT.override(True),
                        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh),
                        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
                        tpu_info_for_cpu_export(),
                    ):
                        ops_ak = integration._ops(
                            8 if tp_ws == 16 else 16,
                            1,
                            "v10_sp",
                            "v16",
                            True,
                            1e-8,
                            a1_rpa_layout=True,
                            router_hilo_pre=True,
                            gmm_layout_deq=True,
                            fp8_layers=True,
                            b1_b2_fast=True,
                            causal_chunk_stream=True,
                            causal_chunk_spec="1",
                            router_bf16=True,
                            b2_static_fp8_wpool=4.0,
                        )
                        eplb_op = eplb.build_eplb_moe_op(
                            h_q_local=8 if tp_ws == 16 else 16,
                            h_kv_local=1,
                            fused_glue=True,
                            eplb_mode="q_block",
                            eplb_calib=False,
                            router_hilo_pre=True,
                            router_bf16=True,
                            op_extra_tag="_rbf16_wps4",
                        )
                        self.assertIn("_rbf16_wps4", ops_ak.moe_fp8._init_fn.name)
                        self.assertIn("_rbf16_wps4", eplb_op._init_fn.name)
                        n_loc = 256 // tp_ws
                        moe_t_args = (
                            torch.empty((1024, 8192), dtype=torch.bfloat16),
                            torch.empty((1024, 8192), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((16384, 256), dtype=torch.bfloat16),
                            torch.empty((256,), dtype=torch.float32),
                            torch.empty((8192, 4096), dtype=torch.float8_e4m3fn),
                            torch.empty((4096,), dtype=torch.float32),
                            torch.empty((4096,), dtype=torch.bfloat16),
                            torch.empty((n_loc, 4096, 8192), dtype=torch.float8_e4m3fn),
                            torch.empty((n_loc, 4096, 4096), dtype=torch.float8_e4m3fn),
                            torch.empty((n_loc, 8, 8192), dtype=torch.float32),
                            torch.empty((n_loc, 8, 4096), dtype=torch.float32),
                            torch.empty((4096,), dtype=torch.bfloat16),
                            torch.empty((1,), dtype=torch.int32),
                            torch.empty((4096, 8192), dtype=torch.float8_e4m3fn),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.bfloat16),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                        )
                        for fn_obj in (ops_ak.moe_fp8._init_fn, eplb_op._init_fn):
                            jm = _jax_placeholders(
                                moe_t_args, mesh=fn_obj.mesh, partition_specs=fn_obj.input_partition_specs
                            )
                            with jax._src.config.export_ignore_forward_compatibility(True):
                                mlir_m = fn_obj.exported(*jm).mlir_module()
                            self.assertIn("pallas_fused_b1_b2_bf16_pre_fp8", mlir_m)
                            self.assertIn("_wps4", mlir_m)
        finally:
            integration._ops.cache_clear()
            jax.clear_caches()
            gc.collect()

    def test_w30_b2_pass3_rb128_sw512_parity_and_aot(self):
        """Verify Pass 3 row_blk=128 strip_w=512 under bf16/bf16_pre (bm=128 & bm=256) race-safety & AOT."""
        import gc
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.envs import envs
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
            kernel_b1,
            kernel_b2,
        )

        rng = np.random.default_rng(302026)
        t_loc, h_dim, he_dim, n_exp = 256, 8192, 4096, 256
        attn = jnp.asarray((rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32), jnp.bfloat16)
        stream = jnp.asarray(rng.standard_normal((t_loc, h_dim)) * 0.30, jnp.float32)
        v8k = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        wr_hi = jnp.asarray((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32), jnp.bfloat16)
        wr_pre = jnp.concatenate([wr_hi, jnp.zeros_like(wr_hi)], axis=0)
        eb = jnp.zeros((n_exp,), jnp.float32)
        wp = jnp.asarray((rng.standard_normal((h_dim, he_dim)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)
        v4k = jnp.asarray(rng.uniform(0.5, 1.5, (he_dim,)), jnp.float32)
        pe_w = jnp.asarray(rng.uniform(-0.8, 3.6, (he_dim,)), jnp.bfloat16)

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        real_pc = pl.pallas_call

        def _interp_pc(*a, **kw):
            kw.setdefault("interpret", interp)
            return real_pc(*a, **kw)

        try:
            with (
                envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                mock.patch.object(pl, "pallas_call", side_effect=_interp_pc),
            ):
                with envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True):
                    r_bm128 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                    )
                with envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(False):
                    r_bm256 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                    )
                np.testing.assert_array_equal(
                    np.asarray(r_bm128[0].astype(jnp.float32)),
                    np.asarray(r_bm256[0].astype(jnp.float32)),
                )
                np.testing.assert_array_equal(np.asarray(r_bm128[2]), np.asarray(r_bm256[2]))
                np.testing.assert_array_equal(np.asarray(r_bm128[3]), np.asarray(r_bm256[3]))
                np.testing.assert_array_equal(
                    np.asarray(r_bm128[4].astype(jnp.float32)),
                    np.asarray(r_bm256[4].astype(jnp.float32)),
                )
                # Verify Pass 3 fp32 matmul equivalence against standalone kernel_b1 bf16_pre
                b1_ref = kernel_b1.pallas_postattn_res_prenorm_router_topk(
                    attn, stream, v8k, v8k, v8k, wr_pre, eb, router_mode="bf16_pre"
                )
                np.testing.assert_array_equal(np.asarray(r_bm128[2]), np.asarray(b1_ref[1]))
                self.assertEqual(float(np.mean(np.asarray(r_bm128[3]) == np.asarray(b1_ref[2][:, :8]))), 1.0)

            for topo_name, tp_ws, ck, ag_ax in (
                ("tpu7x=2x2x1", 8, 8192, None),
                ("tpu7x=2x2x2", 16, 4096, None),
                ("tpu7x=2x2x2", 16, 4096, "model"),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(tp_ws), ("model",))
                in_sp = (P("model"), P("model"), P(), P(), P(), P(), P(), P(), P(), P())
                sh_tok = NamedSharding(mesh, P("model"))
                sh_rep = NamedSharding(mesh, P())
                with (
                    envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                    envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True),
                ):
                    comp = (
                        jax.jit(
                            jax.shard_map(
                                lambda oa, st, a, b, pf, wr_, eb_, wp_, wps, pew: kernel_b2.pallas_fused_b1_b2_wpool_quant(
                                    oa, st, a, b, pf, wr_, eb_, wp_, wps, pew,
                                    router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                                    static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                                    ag_axis_name=ag_ax,
                                ),
                                mesh=mesh,
                                in_specs=in_sp,
                                out_specs=P("model"),
                                check_vma=False,
                            )
                        )
                        .trace(
                            jax.ShapeDtypeStruct((tp_ws * ck, h_dim), jnp.bfloat16, sharding=sh_tok),
                            jax.ShapeDtypeStruct((tp_ws * ck, h_dim), jnp.float32, sharding=sh_tok),
                            jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                            jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                            jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                            jax.ShapeDtypeStruct((2 * h_dim, n_exp), jnp.bfloat16, sharding=sh_rep),
                            jax.ShapeDtypeStruct((n_exp,), jnp.float32, sharding=sh_rep),
                            jax.ShapeDtypeStruct((h_dim, he_dim), jnp.float8_e4m3fn, sharding=sh_rep),
                            jax.ShapeDtypeStruct((he_dim,), jnp.float32, sharding=sh_rep),
                            jax.ShapeDtypeStruct((he_dim,), jnp.bfloat16, sharding=sh_rep),
                        )
                        .lower(lowering_platforms=("tpu",))
                        .compile()
                    )
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                self.assertGreater(imem, 0)
                self.assertLess(imem, 2_000_000, f"{topo_name} ck={ck} ag={ag_ax} imem={imem}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_w31_nvfp4_static_e2m1_emitter_and_aot(self):
        """Verify Wave-AM static e2m1 int8-packed B2 emitter guards, shapes, and TPU7x AOT."""
        import gc
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.envs import envs
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2

        rng = np.random.default_rng(312026)
        t_loc, h_dim, he_dim, n_exp = 256, 8192, 4096, 256
        attn = jnp.asarray((rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32), jnp.bfloat16)
        stream = jnp.asarray(rng.standard_normal((t_loc, h_dim)) * 0.30, jnp.float32)
        v8k = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        wr_hi = jnp.asarray((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32), jnp.bfloat16)
        wr_pre = jnp.concatenate([wr_hi, jnp.zeros_like(wr_hi)], axis=0)
        eb = jnp.zeros((n_exp,), jnp.float32)
        wp = jnp.asarray((rng.standard_normal((h_dim, he_dim)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)
        v4k = jnp.asarray(rng.uniform(0.5, 1.5, (he_dim,)), jnp.float32)
        pe_w = jnp.asarray(rng.uniform(-0.8, 3.6, (he_dim,)), jnp.bfloat16)

        for bad_kw in (
            dict(emit_fp8_gmm=True, static_fp8_scale=8.0, emit_nvfp4_static_scale=-0.1),
            dict(emit_fp8_gmm=True, static_fp8_scale=8.0, emit_nvfp4_static_scale=6.5),
            dict(emit_fp8_gmm=False, static_fp8_scale=8.0, emit_nvfp4_static_scale=1.5),
            dict(emit_fp8_gmm=True, static_fp8_scale=0.0, emit_nvfp4_static_scale=1.5),
        ):
            with self.assertRaises(ValueError):
                kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                    router_mode="bf16_pre", fp8_wpool=True, static_wpool_fp8_scale=4.0,
                    **bad_kw,
                )

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        real_pc = pl.pallas_call

        def _interp_pc(*a, **kw):
            kw.setdefault("interpret", interp)
            return real_pc(*a, **kw)

        try:
            with (
                envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True),
                mock.patch.object(pl, "pallas_call", side_effect=_interp_pc),
            ):
                out_def = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                    router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                    static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                )
                out_zero = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    attn, stream, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                    router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                    static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                    emit_nvfp4_static_scale=0.0,
                )
                self.assertEqual(out_def[0].shape, (t_loc, 32, 128))
                self.assertEqual(out_def[0].dtype, jnp.float8_e4m3fn)
                np.testing.assert_array_equal(
                    np.asarray(out_def[0].astype(jnp.float32)),
                    np.asarray(out_zero[0].astype(jnp.float32)),
                )
                np.testing.assert_array_equal(np.asarray(out_def[2]), np.asarray(out_zero[2]))
                np.testing.assert_array_equal(np.asarray(out_def[3]), np.asarray(out_zero[3]))

            for topo_name, tp_ws, ck, ag_ax, dbl in (
                ("tpu7x=2x2x1", 8, 1024, None, True),
                ("tpu7x=2x2x1", 8, 1024, None, False),
                ("tpu7x=2x2x1", 8, 8192, "model", True),
                ("tpu7x=2x2x2", 16, 4096, None, True),
                ("tpu7x=2x2x2", 16, 4096, "model", True),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(tp_ws), ("model",))
                in_sp = (P("model"), P("model"), P(), P(), P(), P(), P(), P(), P(), P())
                sh_tok = NamedSharding(mesh, P("model"))
                sh_rep = NamedSharding(mesh, P())
                with (
                    envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                    envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(dbl),
                ):
                    traced = jax.jit(
                        jax.shard_map(
                            lambda oa, st, a, b, pf, wr_, eb_, wp_, wps, pew: kernel_b2.pallas_fused_b1_b2_wpool_quant(
                                oa, st, a, b, pf, wr_, eb_, wp_, wps, pew,
                                router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                                static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                                ag_axis_name=ag_ax, emit_nvfp4_static_scale=1.50,
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_ws * ck, h_dim), jnp.bfloat16, sharding=sh_tok),
                        jax.ShapeDtypeStruct((tp_ws * ck, h_dim), jnp.float32, sharding=sh_tok),
                        jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((2 * h_dim, n_exp), jnp.bfloat16, sharding=sh_rep),
                        jax.ShapeDtypeStruct((n_exp,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((h_dim, he_dim), jnp.float8_e4m3fn, sharding=sh_rep),
                        jax.ShapeDtypeStruct((he_dim,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((he_dim,), jnp.bfloat16, sharding=sh_rep),
                    )
                    exp_rows = (tp_ws * tp_ws * ck) if ag_ax is not None else (tp_ws * ck)
                    self.assertEqual(traced.out_info[0].shape, (exp_rows, 16, 128))
                    self.assertEqual(traced.out_info[0].dtype, jnp.int8)
                    lowered = traced.lower(lowering_platforms=("tpu",))
                    comp = lowered.compile()
                    self.assertIn("_nv4i8s150", comp.as_text())
                    imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                    self.assertGreater(imem, 0)
                    self.assertLess(imem, 2_000_000, f"{topo_name} ck={ck} ag={ag_ax} dbl={dbl} imem={imem}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_w32_ap1_stream_bf16_kernels_and_aot(self):
        """Verify AP-1 opt-in native bfloat16 stream_shard across kernel_b2 and kernel_d."""
        import gc
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.envs import envs
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
            kernel_b2,
            kernel_d,
        )

        rng = np.random.default_rng(322026)
        t_loc, h_dim, he_dim, n_exp = 256, 8192, 4096, 256
        attn = jnp.asarray((rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32), jnp.bfloat16)
        stream_bf16 = jnp.asarray((rng.standard_normal((t_loc, h_dim)) * 0.30).astype(np.float32), jnp.bfloat16)
        stream_f32 = stream_bf16.astype(jnp.float32)
        v8k = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        wr_hi = jnp.asarray((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32), jnp.bfloat16)
        wr_pre = jnp.concatenate([wr_hi, jnp.zeros_like(wr_hi)], axis=0)
        eb = jnp.zeros((n_exp,), jnp.float32)
        wp = jnp.asarray((rng.standard_normal((h_dim, he_dim)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)
        v4k = jnp.asarray(rng.uniform(0.5, 1.5, (he_dim,)), jnp.float32)
        pe_w = jnp.asarray(rng.uniform(0.5, 1.5, (he_dim,)), jnp.bfloat16)

        with self.assertRaises(ValueError):
            kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn, stream_f32, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                static_fp8_scale=8.0, static_wpool_fp8_scale=4.0, stream_bf16=True,
            )
        with self.assertRaises(ValueError):
            kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn, stream_bf16, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                static_fp8_scale=8.0, static_wpool_fp8_scale=4.0, stream_bf16=False,
            )

        m_rows = t_loc * 8 + 64
        o3d = jnp.asarray((rng.standard_normal((m_rows, 32, 128)) * 0.25).astype(np.float32), jnp.float8_e4m3fn)
        invp = jnp.asarray(rng.integers(0, m_rows, size=(t_loc, 8), dtype=np.int32))
        tw = jnp.asarray(rng.uniform(0.05, 0.5, size=(t_loc, 8)).astype(np.float32), jnp.bfloat16)
        wunp = jnp.asarray((rng.standard_normal((4096, 8192)) * 0.03).astype(np.float32), jnp.float8_e4m3fn)
        with self.assertRaises(ValueError):
            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                o3d, invp, tw, stream_f32, wunp, v8k, v8k, v8k, v8k, v8k, stream_bf16=True,
            )
        with self.assertRaises(ValueError):
            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                o3d, invp, tw, stream_bf16, wunp, v8k, v8k, v8k, v8k, v8k, stream_bf16=False,
            )

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        real_pc = pl.pallas_call

        def _interp_pc(*a, **kw):
            kw.setdefault("interpret", interp)
            return real_pc(*a, **kw)

        try:
            with (
                envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                mock.patch.object(pl, "pallas_call", side_effect=_interp_pc),
            ):
                with envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True):
                    b2_ref = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream_f32, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                    )
                    b2_bf16_dbl = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream_bf16, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                        stream_bf16=True,
                    )
                with envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(False):
                    b2_bf16_bm256 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        attn, stream_bf16, v8k, v8k, v8k, wr_pre, eb, wp, v4k, pe_w,
                        router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                        static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                        stream_bf16=True,
                    )
                for b2_out in (b2_bf16_dbl, b2_bf16_bm256):
                    self.assertEqual(b2_out[2].dtype, jnp.bfloat16)
                    self.assertTrue(bool(jnp.all(jnp.isfinite(b2_out[2].astype(jnp.float32)))))
                np.testing.assert_array_equal(
                    np.asarray(b2_bf16_dbl[2].astype(jnp.float32)),
                    np.asarray(b2_bf16_bm256[2].astype(jnp.float32)),
                )
                np.testing.assert_array_equal(
                    np.asarray(b2_bf16_dbl[0].astype(jnp.float32)),
                    np.asarray(b2_bf16_bm256[0].astype(jnp.float32)),
                )
                smid_ref_bf16 = np.asarray(b2_ref[2].astype(jnp.bfloat16).astype(jnp.float32))
                smid_got_f32 = np.asarray(b2_bf16_dbl[2].astype(jnp.float32))
                np.testing.assert_array_equal(smid_got_f32, smid_ref_bf16)

            with (
                envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE.override(True),
                envs.SGLANG_TPU_MUSE_KERNEL_D_OPT.override(3),
                envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP.override(True),
                envs.SGLANG_TPU_MUSE_KERNEL_D_T64_C16.override(True),
                envs.SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS.override(True),
                envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS.override("6.0"),
                mock.patch.object(pl, "pallas_call", side_effect=_interp_pc),
            ):
                for label, t128, qbs, use_zs, row_st, n_rows in (
                    ("t128_4096_4slab", True, 4096, False, 0, None),
                    ("t64_512_4slab", False, 512, False, 0, None),
                    ("t128_4096_zs", True, 4096, True, 0, None),
                    ("t64_4096_zs_partial", False, 4096, True, 128, 128),
                ):
                    with self.subTest(d_case=label):
                        with (
                            envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST.override(t128),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL.override(qbs),
                        ):
                            so_f32 = jnp.zeros((t_loc, h_dim), jnp.float32) if n_rows is not None else None
                            so_bf16 = jnp.zeros((t_loc, h_dim), jnp.bfloat16) if n_rows is not None else None
                            ns_ref, ni_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                o3d, invp, tw, stream_f32, wunp, v8k, v8k, v8k, v8k, v8k,
                                zero_spill=use_zs,
                                emit_static_fp8_attn_in=True,
                                row_start=row_st,
                                num_rows=n_rows,
                                stream_out=so_f32,
                                scrub_mxu_nan=False,
                            )
                            ns_got, ni_got = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                o3d, invp, tw, stream_bf16, wunp, v8k, v8k, v8k, v8k, v8k,
                                zero_spill=use_zs,
                                emit_static_fp8_attn_in=True,
                                row_start=row_st,
                                num_rows=n_rows,
                                stream_out=so_bf16,
                                scrub_mxu_nan=False,
                                stream_bf16=True,
                            )
                            self.assertEqual(ns_got.dtype, jnp.bfloat16)
                            self.assertEqual(ni_got.dtype, jnp.float8_e4m3fn)
                            sl = slice(row_st, row_st + (t_loc if n_rows is None else n_rows))
                            ns_r = np.asarray(ns_ref.astype(jnp.bfloat16).astype(jnp.float32))[sl]
                            ns_g = np.asarray(ns_got.astype(jnp.float32))[sl]
                            self.assertTrue(bool(np.all(np.isfinite(ns_g))))
                            np.testing.assert_array_equal(ns_g, ns_r)
                            np.testing.assert_allclose(
                                np.asarray(ni_got.astype(jnp.float32)),
                                np.asarray(ni_ref.astype(jnp.float32)),
                                atol=1e-6,
                                rtol=0.0,
                            )

            for topo_name, tp_ws, ck, ag_ax, nv4_s in (
                ("tpu7x=2x2x1", 8, 4096, None, 0.0),
                ("tpu7x=2x2x1", 8, 4096, None, 1.50),
                ("tpu7x=2x2x2", 16, 4096, "model", 1.50),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(tp_ws), ("model",))
                in_sp = (P("model"), P("model"), P(), P(), P(), P(), P(), P(), P(), P())
                sh_tok = NamedSharding(mesh, P("model"))
                sh_rep = NamedSharding(mesh, P())
                with (
                    envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                    envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True),
                ):
                    traced_b2 = jax.jit(
                        jax.shard_map(
                            lambda oa, st, a, b, pf, wr_, eb_, wp_, wps, pew, _nv4=nv4_s: kernel_b2.pallas_fused_b1_b2_wpool_quant(
                                oa, st, a, b, pf, wr_, eb_, wp_, wps, pew,
                                router_mode="bf16_pre", fp8_wpool=True, emit_fp8_gmm=True,
                                static_fp8_scale=8.0, static_wpool_fp8_scale=4.0,
                                ag_axis_name=ag_ax, emit_nvfp4_static_scale=_nv4,
                                stream_bf16=True,
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_ws * ck, h_dim), jnp.bfloat16, sharding=sh_tok),
                        jax.ShapeDtypeStruct((tp_ws * ck, h_dim), jnp.bfloat16, sharding=sh_tok),
                        jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((2 * h_dim, n_exp), jnp.bfloat16, sharding=sh_rep),
                        jax.ShapeDtypeStruct((n_exp,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((h_dim, he_dim), jnp.float8_e4m3fn, sharding=sh_rep),
                        jax.ShapeDtypeStruct((he_dim,), jnp.float32, sharding=sh_rep),
                        jax.ShapeDtypeStruct((he_dim,), jnp.bfloat16, sharding=sh_rep),
                    )
                    self.assertEqual(traced_b2.out_info[2].dtype, jnp.bfloat16)
                    comp_b2 = traced_b2.lower(lowering_platforms=("tpu",)).compile()
                    self.assertIn("_sbf16", comp_b2.as_text())
                    imem_b2 = int(getattr(comp_b2.memory_analysis(), "generated_code_size_in_bytes", -1))
                    self.assertGreater(imem_b2, 0)
                    self.assertLess(imem_b2, 2_000_000)

            sd = jax.ShapeDtypeStruct
            topo_d = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            shd_d = jax.sharding.SingleDeviceSharding(topo_d.devices[0])
            for d_lbl, t_loc_d, t128_d, qbs_d, use_zs_d in (
                ("4slab_t128_4096", 1024, True, 4096, False),
                ("4slab_t64_512", 512, False, 512, False),
                ("zs_t128_4096", 1024, True, 4096, True),
            ):
                with self.subTest(d_aot=d_lbl):
                    with (
                        envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST.override(t128_d),
                        envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE.override(True),
                        envs.SGLANG_TPU_MUSE_KERNEL_D_OPT.override(3),
                        envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL.override(qbs_d),
                        envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP.override(True),
                        envs.SGLANG_TPU_MUSE_KERNEL_D_T64_C16.override(True),
                        envs.SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS.override(True),
                        envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS.override("6.0"),
                    ):
                        traced_d = jax.jit(
                            lambda ob, ip_c, tw_in, sm, wu, sc, nw, a, b, nin, _zs=use_zs_d: kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                ob, ip_c, tw_in, sm, wu, sc, nw, a, b, nin,
                                zero_spill=_zs,
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=True,
                                scrub_mxu_nan=False,
                                stream_bf16=True,
                            )
                        ).trace(
                            sd((t_loc_d * 8 + 128, 32, 128), jnp.float8_e4m3fn, sharding=shd_d),
                            sd((t_loc_d, 8), jnp.int32, sharding=shd_d),
                            sd((t_loc_d, 8), jnp.bfloat16, sharding=shd_d),
                            sd((t_loc_d, h_dim), jnp.bfloat16, sharding=shd_d),
                            sd((he_dim, h_dim), jnp.float8_e4m3fn, sharding=shd_d),
                            sd((h_dim,), jnp.float32, sharding=shd_d),
                            sd((h_dim,), jnp.float32, sharding=shd_d),
                            sd((h_dim,), jnp.float32, sharding=shd_d),
                            sd((h_dim,), jnp.float32, sharding=shd_d),
                            sd((h_dim,), jnp.float32, sharding=shd_d),
                        )
                        self.assertEqual(traced_d.out_info[0].dtype, jnp.bfloat16)
                        comp_d = traced_d.lower(lowering_platforms=("tpu",)).compile()
                        self.assertIn("_sbf16", comp_d.as_text())
                        imem_d = int(getattr(comp_d.memory_analysis(), "generated_code_size_in_bytes", -1))
                        self.assertGreater(imem_d, 0)
                        self.assertLess(imem_d, 2_000_000, f"{d_lbl} imem={imem_d}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_w34_at2_prefill_stream_bf16_e2e_wiring(self):
        """Verify AT-2 (PREFILL_STREAM_BF16) E2E wiring: entry_exit, pipeline, eplb, integration."""
        import contextlib
        import gc
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        import torch

        from sglang_tpu.envs import envs
        from sglang_tpu.muse_prefill_kernels import eplb, integration
        from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from sglang_tpu.pallas_jax_op import _jax_placeholders

        self.assertFalse(envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16.get())

        cpu_devs = jax.devices("cpu")
        ip = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        try:
            # 1. entry_exit.sp_entry_col_a2a stream_bf16=True Interpret parity + AOT
            self.assertGreaterEqual(len(cpu_devs), 8)
            mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
            rng = np.random.default_rng(3402)
            emb_col = jnp.asarray(
                (rng.standard_normal((1024, 8192)) * 0.25).astype(np.float32),
                jnp.bfloat16,
            )
            ids_np = rng.integers(0, 1000, size=(512,), dtype=np.int32)
            ids_np[0] = -1
            ids_np[-1] = 1005
            ids = jnp.asarray(ids_np)
            for aa2a in (True, False):
                for s0 in (True, False):
                    out_sp = P("model", None) if s0 else P()
                    with self.subTest(entry_interp_aa2a=aa2a, start_is_zero=s0):
                        with pltpu.force_tpu_interpret_mode(ip):
                            got = jax.jit(
                                jax.shard_map(
                                    lambda x, e, _a=aa2a, _s=s0: entry_exit.sp_entry_col_a2a(
                                        x,
                                        e,
                                        org_vocab_size=1000,
                                        start_is_zero=_s,
                                        tp_axis="model",
                                        async_a2a=_a,
                                        stream_bf16=True,
                                    ),
                                    mesh=mesh_cpu,
                                    in_specs=(P(), P(None, "model")),
                                    out_specs=out_sp,
                                    check_vma=False,
                                )
                            )(ids, emb_col)
                            ref = jax.jit(
                                jax.shard_map(
                                    lambda x, e, _a=aa2a, _s=s0: entry_exit.sp_entry_col_a2a(
                                        x,
                                        e,
                                        org_vocab_size=1000,
                                        start_is_zero=_s,
                                        tp_axis="model",
                                        async_a2a=_a,
                                        stream_bf16=False,
                                    ),
                                    mesh=mesh_cpu,
                                    in_specs=(P(), P(None, "model")),
                                    out_specs=out_sp,
                                    check_vma=False,
                                )
                            )(ids, emb_col)
                        expected_dt = jnp.bfloat16 if s0 else jnp.float32
                        self.assertEqual(got.dtype, expected_dt)
                        ref_cmp = ref.astype(jnp.bfloat16) if s0 else ref
                        np.testing.assert_array_equal(
                            np.asarray(got, np.float32),
                            np.asarray(ref_cmp, np.float32),
                        )

            # 2. integration._build_entry_op + integration._ops + eplb.build_eplb_moe_op
            for topo_name, tp_ws, pipe_str in (
                ("tpu7x=2x2x1", 8, "1024:512,512"),
                ("tpu7x=2x2x2", 16, "auto"),
            ):
                with self.subTest(integration_topo=topo_name):
                    topo = topologies.get_topology_desc(
                        platform="tpu", topology_name=topo_name
                    )
                    mesh = Mesh(np.array(topo.devices).reshape(tp_ws), ("model",))
                    integration._ops.cache_clear()
                    integration._build_entry_op.cache_clear()
                    with contextlib.ExitStack() as stack:
                        for ctx in (
                            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2.override(4),
                            envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_ROUTER_BF16.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_B2_STATIC_FP8_WPOOL.override(4.0),
                            envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8.override(6),
                            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS.override(8.0),
                            envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS.override(pipe_str),
                            envs.SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_OPT.override(3),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL.override(4096),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_T64_C16.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS.override("6.0"),
                            mock.patch(
                                "sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh",
                                return_value=mesh,
                            ),
                            mock.patch(
                                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                                return_value="TPU v7",
                            ),
                            mock.patch(
                                "sglang_tpu.attention.pallas.util.get_tpu_version",
                                return_value=7,
                            ),
                            tpu_info_for_cpu_export(),
                        ):
                            stack.enter_context(ctx)
                        entry_op = integration._build_entry_op(
                            130000,
                            start_is_zero=True,
                            async_a2a=True,
                            stream_bf16=True,
                        )
                        self.assertIn("_sbf16", entry_op._init_fn.name)
                        entry_jm = _jax_placeholders(
                            (
                                torch.empty((16384,), dtype=torch.int32),
                                torch.empty((131072, 8192 // tp_ws), dtype=torch.bfloat16),
                            ),
                            mesh=entry_op._init_fn.mesh,
                            partition_specs=entry_op._init_fn.input_partition_specs,
                        )
                        with jax._src.config.export_ignore_forward_compatibility(True):
                            entry_exp = entry_op._init_fn.exported(*entry_jm)
                        self.assertEqual(
                            entry_exp.out_avals[0].dtype, jnp.bfloat16
                        )

                        ops_sbf = integration._ops(
                            8 if tp_ws == 16 else 16,
                            1,
                            "v10_sp",
                            "v16",
                            True,
                            1e-8,
                            a1_rpa_layout=True,
                            router_hilo_pre=True,
                            gmm_layout_deq=True,
                            fp8_layers=True,
                            d_tok_tile=128,
                            d_prepack_vecs=True,
                            d_fp8_unpool=4096,
                            b1_b2_fast=True,
                            causal_chunk_stream=True,
                            causal_chunk_spec="1",
                            d_opt=3,
                            d_mxu_combine=True,
                            router_bf16=True,
                            b2_static_fp8_wpool=4.0,
                            stream_bf16=True,
                        )
                        eplb_op = eplb.build_eplb_moe_op(
                            h_q_local=8 if tp_ws == 16 else 16,
                            h_kv_local=1,
                            fused_glue=True,
                            eplb_mode="q_block",
                            eplb_calib=False,
                            router_hilo_pre=True,
                            router_bf16=True,
                            d_tok_tile=128,
                            op_extra_tag="_rbf16_wps4",
                            causal_chunk_stream=True,
                            causal_chunk_spec="1",
                            stream_bf16=True,
                        )
                        self.assertIn("_sbf16", ops_sbf.moe_fp8._init_fn.name)
                        self.assertIn("_sbf16", eplb_op._init_fn.name)

                        n_loc = 256 // tp_ws
                        moe_t_args = (
                            torch.empty((1024, 8192), dtype=torch.bfloat16),
                            torch.empty((1024, 8192), dtype=torch.bfloat16),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((16384, 256), dtype=torch.bfloat16),
                            torch.empty((256,), dtype=torch.float32),
                            torch.empty((8192, 4096), dtype=torch.float8_e4m3fn),
                            torch.empty((4096,), dtype=torch.float32),
                            torch.empty((4096,), dtype=torch.bfloat16),
                            torch.empty((n_loc, 4096, 8192), dtype=torch.float8_e4m3fn),
                            torch.empty((n_loc, 4096, 4096), dtype=torch.float8_e4m3fn),
                            torch.empty((n_loc, 8, 8192), dtype=torch.float32),
                            torch.empty((n_loc, 8, 4096), dtype=torch.float32),
                            torch.empty((4096,), dtype=torch.bfloat16),
                            torch.empty((1,), dtype=torch.int32),
                            torch.empty((4096, 8192), dtype=torch.float8_e4m3fn),
                            torch.empty((8, 8192), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                            torch.empty((8192,), dtype=torch.float32),
                        )
                        for fn_obj in (ops_sbf.moe_fp8._init_fn, eplb_op._init_fn):
                            jm = _jax_placeholders(
                                moe_t_args,
                                mesh=fn_obj.mesh,
                                partition_specs=fn_obj.input_partition_specs,
                            )
                            with jax._src.config.export_ignore_forward_compatibility(True):
                                exp_m = fn_obj.exported(*jm)
                            self.assertEqual(exp_m.out_avals[0].dtype, jnp.bfloat16)
                            mlir_m = exp_m.mlir_module()
                            self.assertIn("_sbf16", mlir_m)

            # 3. pipeline.fused_moe_full_bridge_and_ffn fallback paths (1pass, 2half, next_in_gather, w4_wunpool)
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sd = jax.ShapeDtypeStruct
            sh_tok8 = NamedSharding(mesh8, P("model"))
            sh_rep8 = NamedSharding(mesh8, P())
            sh_exp8 = NamedSharding(mesh8, P("model"))
            for p_lbl, t_loc_p, pipe_p, next_g_p, w4_wu_p in (
                ("1pass_t256", 256, "", 0, 0),
                ("2half_nextg", 1024, "", 256, 0),
                ("w4_wunpool_cast", 1024, "1024:512,512", 0, 256),
            ):
                with self.subTest(pipe_case=p_lbl):
                    wu_dt = jnp.float4_e2m1fn if w4_wu_p > 0 else jnp.float8_e4m3fn
                    wu_sc_shape = (16, 8192) if w4_wu_p > 0 else (8, 8192)
                    with contextlib.ExitStack() as stack:
                        for ctx in (
                            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2.override(4),
                            envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_ROUTER_BF16.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_B2_STATIC_FP8_WPOOL.override(4.0),
                            envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8.override(6),
                            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS.override(8.0),
                            envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS.override(pipe_p),
                            envs.SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_OPT.override(3),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL.override(4096),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_T64_C16.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS.override(True),
                            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS.override("6.0"),
                            envs.SGLANG_TPU_MUSE_KERNEL_W4_WUNPOOL.override(w4_wu_p),
                            mock.patch(
                                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                                return_value="TPU v7",
                            ),
                            mock.patch(
                                "sglang_tpu.attention.pallas.util.get_tpu_version",
                                return_value=7,
                            ),
                            tpu_info_for_cpu_export(),
                        ):
                            stack.enter_context(ctx)
                        def _call_pipe(
                            *xs,
                            _m=mesh8,
                            _ng=next_g_p,
                        ):
                            return pipeline.fused_moe_full_bridge_and_ffn(
                                *xs,
                                mesh=_m,
                                router_mode="bf16_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                next_in_gather_rows=_ng,
                                next_in_gather_static_fp8=True,
                                stream_bf16=True,
                            )

                        traced_p = jax.jit(
                            jax.shard_map(
                                _call_pipe,
                                mesh=mesh8,
                                in_specs=(
                                    P("model"),
                                    P("model"),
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
                                ),
                                out_specs=(
                                    (P("model"), P("model"), P("model"), P("model"), P())
                                    if next_g_p > 0
                                    else (P("model"), P("model"), P("model"), P("model"))
                                ),
                                check_vma=False,
                            )
                        ).trace(
                            sd((8 * t_loc_p, 8192), jnp.bfloat16, sharding=sh_tok8),
                            sd((8 * t_loc_p, 8192), jnp.bfloat16, sharding=sh_tok8),
                            sd((8192,), jnp.float32, sharding=sh_rep8),
                            sd((8192,), jnp.float32, sharding=sh_rep8),
                            sd((8192,), jnp.float32, sharding=sh_rep8),
                            sd((16384, 256), jnp.bfloat16, sharding=sh_rep8),
                            sd((256,), jnp.float32, sharding=sh_rep8),
                            sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_rep8),
                            sd((4096,), jnp.float32, sharding=sh_rep8),
                            sd((4096,), jnp.bfloat16, sharding=sh_rep8),
                            sd((256, 4096, 8192), jnp.float8_e4m3fn, sharding=sh_exp8),
                            sd((256, 4096, 4096), jnp.float8_e4m3fn, sharding=sh_exp8),
                            sd((256, 8, 8192), jnp.float32, sharding=sh_exp8),
                            sd((256, 8, 4096), jnp.float32, sharding=sh_exp8),
                            sd((4096,), jnp.bfloat16, sharding=sh_rep8),
                            sd((8,), jnp.int32, sharding=sh_exp8),
                            sd((4096, 8192), wu_dt, sharding=sh_rep8),
                            sd(wu_sc_shape, jnp.float32, sharding=sh_rep8),
                            sd((8192,), jnp.float32, sharding=sh_rep8),
                            sd((8192,), jnp.float32, sharding=sh_rep8),
                            sd((8192,), jnp.float32, sharding=sh_rep8),
                            sd((8192,), jnp.float32, sharding=sh_rep8),
                        )
                        self.assertEqual(traced_p.out_info[0].dtype, jnp.bfloat16)
                        hlo_p = traced_p.lower(lowering_platforms=("tpu",)).as_text("stablehlo")
                        if w4_wu_p == 0:
                            self.assertIn("_sbf16", hlo_p)
                        else:
                            self.assertIn("pallas_d_rad_4slab", hlo_p)

            # 4. torch.where zero-fill preserves bfloat16 dtype (exit/l61_prune)
            st_bf16 = torch.ones((4, 8), dtype=torch.bfloat16)
            mask = torch.tensor([True, False, True, False]).unsqueeze(1)
            masked = torch.where(mask, st_bf16, st_bf16.new_zeros(()))
            self.assertEqual(masked.dtype, torch.bfloat16)
        finally:
            integration._ops.cache_clear()
            integration._build_entry_op.cache_clear()
            jax.clear_caches()
            gc.collect()

    def test_w35_a1_pallas_dyn_quant_vpu_1rsqrt_and_tp16_schedule_parity(self):
        """Verify Pallas quant_a1_dyn_fp8_packed, 1-rsqrt VPU, and TP=16 c128..c8192 schedules."""
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            FP8_MAX,
            LOG2E,
            SM_SCALE,
        )

        # 1. TPU7x AOT HLO check for quant_a1_dyn_fp8_packed (Pallas for rows>=2048, XLA fallback otherwise).
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            for rows, k_dim, exp_sub in (
                (768, 8192, "pallas_quant_a1_dyn_fp8_packed_r768_tm128"),
                (1024, 8192, "pallas_quant_a1_dyn_fp8_packed_r1024_tm256"),
                (1280, 8192, "pallas_quant_a1_dyn_fp8_packed_r1280_tm128"),
                (2048, 8192, "pallas_quant_a1_dyn_fp8_packed_r2048_tm256"),
                (2176, 8192, "pallas_quant_a1_dyn_fp8_packed_r2176_tm128"),
                (3072, 8192, "pallas_quant_a1_dyn_fp8_packed_r3072_tm512"),
                (4096, 8192, "pallas_quant_a1_dyn_fp8_packed_r4096_tm512"),
                (8192, 8192, "pallas_quant_a1_dyn_fp8_packed_r8192_tm512"),
                (512, 8192, None),
                (1536, 8192, None),
                (2048, 128, None),
            ):
                with self.subTest(quant_aot=(rows, k_dim)):
                    hlo = jax.jit(kernel_a1.quant_a1_dyn_fp8_packed).trace(
                        jax.ShapeDtypeStruct((rows, k_dim), jnp.bfloat16)
                    ).lower(lowering_platforms=("tpu",)).as_text("stablehlo")
                    if exp_sub is None:
                        self.assertNotIn("pallas_quant_a1_dyn_fp8_packed", hlo)
                    else:
                        self.assertIn(exp_sub, hlo)

            # 2. TPU7x AOT HLO check for TP=16 short/long & bf16 preservation.
            for c_k, q_dt, has_rope, exp_name in (
                (128, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkvg_async_a2a_c128_q512_kv128_tb128_ns8_fq8_ig"),
                (128, jnp.bfloat16, True, "pallas_a1_ulysses_qkvg_async_a2a_c128_q512_kv128_tb128_ns16_ig"),
                (512, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkvg_async_a2a_c512_q512_kv128_tb512_ns16_fq8_ig"),
                (512, jnp.bfloat16, True, "pallas_a1_ulysses_qkvg_async_a2a_c512_q512_kv128_tb512_ns16"),
                (1024, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkvg_async_a2a_c1024_q512_kv128_tb1024_ns16_fq8_ig"),
                (2048, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkvg_async_a2a_c2048_q512_kv128_tb2048_ns8_fq8_snq256_sng0_co_tg1024_wg1"),
                (8192, jnp.float8_e4m3fn, False, "pallas_a1_ulysses_qkvg_async_a2a_c8192_q512_kv128_tb2048_ns8_fq8_snq512_sng0_co_tg1024_wg1_wq1_nope"),
            ):
                with self.subTest(tp16_aot=(c_k, str(q_dt), has_rope)):
                    q_es = 0.18033688 if q_dt == jnp.float8_e4m3fn else None

                    def _aot_tp16(x, wq, wqs, wg, wgs, cs, sn, _qdt=q_dt, _qes=q_es, _hr=has_rope):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0], wq[0], wqs[0], wg[0], wgs[0],
                            cs[0] if _hr else None, sn[0] if _hr else None,
                            h_q_local=8, h_kv_local=1, q_out_dtype=_qdt,
                            q_exp_scale=_qes, has_rope=_hr, tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_tp16,
                            mesh=mesh16,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, c_k, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 16, 8192, 640), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 16, 1, 640), jnp.float32),
                        jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32),
                        jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    if q_dt == jnp.bfloat16 and c_k == 512:
                        self.assertNotIn("_ig", hlo)
                    self.assertIsNotNone(lowered.compile())

        # 3. CPU eager+race+NaN Interpret 0-ULP parity for Pallas dyn quant & async_a2a schedules.
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        def _xla_ref_dyn_fp8(x_bf16):
            rows = x_bf16.shape[0]
            xf = x_bf16.astype(jnp.float32)
            row_amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
            row_sc = jnp.where(row_amax == 0.0, 0.0, row_amax * jnp.float32(1.0 / FP8_MAX))
            inv_sc = jnp.where(row_amax == 0.0, 0.0, jnp.float32(FP8_MAX) / jnp.maximum(row_amax, 1e-12))
            x_f8 = jnp.clip(xf * inv_sc, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
            s_scaled = jnp.clip(row_sc * jnp.float32(kernel_a1.A1_DYN_FP8_SCALE_PACK), 0.0, FP8_MAX)
            s_hi = s_scaled.astype(jnp.float8_e4m3fn)
            s_lo = jnp.clip((s_scaled - s_hi.astype(jnp.float32)) * jnp.float32(16.0), -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
            lane = lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
            s_pack = jnp.where(lane < 64, jnp.broadcast_to(s_hi, (rows, 128)), jnp.broadcast_to(s_lo, (rows, 128)))
            return jnp.concatenate([x_f8, s_pack], axis=1)

        try:
            pl.pallas_call = _interp_pallas_call
            rng = np.random.default_rng(3501)
            for rows in (2048, 2176):
                x_np = (rng.standard_normal((rows, 8192)) * 2.0).astype(np.float16)
                x_np[0, :] = 0.0
                x_bf16 = jnp.asarray(x_np).astype(jnp.bfloat16)
                ref_u8 = _xla_ref_dyn_fp8(x_bf16).view(jnp.uint8)
                got_u8 = kernel_a1.quant_a1_dyn_fp8_packed(x_bf16).view(jnp.uint8)
                self.assertEqual(int(jnp.sum(ref_u8 != got_u8)), 0)

            for label, tp_deg, c_k, h_q, h_kv, q_dt, has_rope in (
                ("tp16_c128_fp8_ig_ns8", 16, 128, 8, 1, jnp.float8_e4m3fn, True),
                ("tp16_c128_bf16_ig", 16, 128, 8, 1, jnp.bfloat16, True),
                ("tp16_c1024_fp8_sn512_tm128", 16, 1024, 8, 1, jnp.float8_e4m3fn, False),
                ("tp8_c512_fp8_vpu1rsqrt", 8, 512, 8, 2, jnp.float8_e4m3fn, True),
            ):
                with self.subTest(interp=label):
                    mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                    q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                    qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
                    dim_k = 128
                    key = jax.random.PRNGKey(3510 + tp_deg * 17 + c_k)
                    k1, k2, k3, k4 = jax.random.split(key, 4)
                    x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                    wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                    wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                    ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                    cs, sn = jnp.cos(ang), jnp.sin(ang)
                    in_sp = (P("model", None), P(None, None, None), P(None, None, None), P(None, None), P(None, None), P("model", None), P("model", None))
                    out_sp = (P("model", None, None), P("model", None, None), P("model", None))
                    q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None

                    def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                        q_l, kv_l = kernel_a1.pallas_a1_ulysses_qkv_local(
                            x_, wq_, wqs_, cs_ if has_rope else None, sn_ if has_rope else None,
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=q_dt, q_exp_scale=q_es, has_rope=has_rope,
                        )
                        return (
                            lax.all_to_all(q_l, "model", split_axis=0, concat_axis=0, tiled=False),
                            lax.all_to_all(kv_l, "model", split_axis=0, concat_axis=0, tiled=False),
                            kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_),
                        )

                    def _cand(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                        return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x_, wq_, wqs_, wg_, wgs_, cs_ if has_rope else None, sn_ if has_rope else None,
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=q_dt, q_exp_scale=q_es, has_rope=has_rope, tp_axis="model",
                        )

                    q0, kv0, g0 = jax.shard_map(_ref, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(_cand, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q_view = jnp.uint8 if q_dt == jnp.float8_e4m3fn else jnp.uint16
                    self.assertEqual(int(jnp.sum(q0.view(q_view) != q1.view(q_view))), 0)
                    self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                    self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
        finally:
            pl.pallas_call = orig_pallas_call

    def test_w36_a1_tp16_edge_schedules_and_qkv_local_parity(self):
        """Verify w2 TP=16 c256/384/768/1536 schedules & qkv_local tm=128+vpu_1rsqrt 0-ULP parity."""
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            for c_k, q_dt, has_rope, exp_name in (
                (256, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkvg_async_a2a_c256_q512_kv128_tb256_ns16_fq8_ig"),
                (256, jnp.float8_e4m3fn, False, "pallas_a1_ulysses_qkvg_async_a2a_c256_q512_kv128_tb256_ns16_fq8_ig_nope"),
                (256, jnp.bfloat16, True, "pallas_a1_ulysses_qkvg_async_a2a_c256_q512_kv128_tb256_ns16_ig"),
                (384, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkvg_async_a2a_c384_q512_kv128_tb384_ns16_fq8_ig"),
                (384, jnp.float8_e4m3fn, False, "pallas_a1_ulysses_qkvg_async_a2a_c384_q512_kv128_tb384_ns16_fq8_ig_nope"),
                (384, jnp.bfloat16, True, "pallas_a1_ulysses_qkvg_async_a2a_c384_q512_kv128_tb384_ns16"),
                (768, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkvg_async_a2a_c768_q512_kv128_tb768_ns8_fq8_ig"),
                (768, jnp.float8_e4m3fn, False, "pallas_a1_ulysses_qkvg_async_a2a_c768_q512_kv128_tb768_ns8_fq8_ig_nope"),
                (1536, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb1536_ns16_fq8_snq256_sng0_co_wg1"),
                (1536, jnp.float8_e4m3fn, False, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb1536_ns16_fq8_snq256_sng0_co_wg1_nope"),
            ):
                with self.subTest(tp16_edge_aot=(c_k, str(q_dt), has_rope)):
                    q_es = 0.18033688 if q_dt == jnp.float8_e4m3fn else None

                    def _aot_tp16(x, wq, wqs, wg, wgs, cs, sn, _qdt=q_dt, _qes=q_es, _hr=has_rope):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0], wq[0], wqs[0], wg[0], wgs[0],
                            cs[0] if _hr else None, sn[0] if _hr else None,
                            h_q_local=8, h_kv_local=1, q_out_dtype=_qdt,
                            q_exp_scale=_qes, has_rope=_hr, tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    lowered = jax.jit(
                        jax.shard_map(
                            _aot_tp16, mesh=mesh16, in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, c_k, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 16, 8192, 640), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 16, 1, 640), jnp.float32),
                        jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32),
                        jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = lowered.as_text("stablehlo")
                    self.assertIn(exp_name, hlo)
                    if q_dt == jnp.bfloat16 and c_k == 384:
                        self.assertNotIn("_ig", hlo)
                    self.assertIsNotNone(lowered.compile())

            for label, mesh_q, tp_deg, c_k, h_q, h_kv, exp_q in (
                ("tp16_c512", mesh16, 16, 512, 8, 1, "pallas_a1_ulysses_qkv_c512_q512_kv128_tb512_tm128_fq8"),
                ("tp16_c1024", mesh16, 16, 1024, 8, 1, "pallas_a1_ulysses_qkv_c1024_q512_kv128_tb1024_tm128_fq8"),
                ("tp8_c512", mesh8, 8, 512, 16, 2, "pallas_a1_ulysses_qkv_c512_q1024_kv256_tb512_tm128_fq8"),
                ("tp8_c1024_tm128", mesh8, 8, 1024, 16, 2, "pallas_a1_ulysses_qkv_c1024_q1024_kv256_tb1024_tm128_fq8"),
            ):
                with self.subTest(qlocal_aot=label):
                    qkv_cols = h_q * 64 + 2 * h_kv * 64

                    def _aot_ql(x, wq, wqs, cs, sn, _hq=h_q, _hkv=h_kv):
                        q3, kv3 = kernel_a1.pallas_a1_ulysses_qkv_local(
                            x[0], wq[0], wqs[0], cs[0], sn[0],
                            h_q_local=_hq, h_kv_local=_hkv,
                            q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=0.18033688,
                        )
                        return q3[None], kv3[None]

                    lowered_ql = jax.jit(
                        jax.shard_map(
                            _aot_ql, mesh=mesh_q, in_specs=(P("model"),) * 5,
                            out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 8192, qkv_cols), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_q, lowered_ql.as_text("stablehlo"))
                    self.assertIsNotNone(lowered_ql.compile())

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call

        def _interp_pallas_call(*args, **kwargs):
            kwargs.setdefault("interpret", interp)
            return orig_pallas_call(*args, **kwargs)

        try:
            pl.pallas_call = _interp_pallas_call
            q_es = float(SM_SCALE * LOG2E)
            for label, tp_deg, c_k, h_q, h_kv, has_rope in (
                ("tp16_c256_r", 16, 256, 8, 1, True),
                ("tp16_c256_n", 16, 256, 8, 1, False),
                ("tp16_c384_r", 16, 384, 8, 1, True),
                ("tp16_c768_n", 16, 768, 8, 1, False),
                ("tp16_c512_ql_r", 16, 512, 8, 1, True),
                ("tp8_c512_ql_n", 8, 512, 16, 2, False),
            ):
                with self.subTest(interp=label):
                    mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                    q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                    qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
                    dim_k = 128
                    key = jax.random.PRNGKey(3600 + tp_deg * 19 + c_k + (1 if has_rope else 0))
                    k1, k2, k3, k4 = jax.random.split(key, 4)
                    x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                    wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                    wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                    ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                    cs, sn = jnp.cos(ang), jnp.sin(ang)
                    in_sp = (P("model", None), P(None, None, None), P(None, None, None), P(None, None), P(None, None), P("model", None), P("model", None))
                    out_sp = (P("model", None, None), P("model", None, None), P("model", None))

                    def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                        q_l, kv_l = kernel_a1.pallas_a1_ulysses_qkv_local(
                            x_, wq_, wqs_, cs_ if has_rope else None, sn_ if has_rope else None,
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=q_es, has_rope=has_rope, tm=256,
                        )
                        return (
                            lax.all_to_all(q_l, "model", split_axis=0, concat_axis=0, tiled=False),
                            lax.all_to_all(kv_l, "model", split_axis=0, concat_axis=0, tiled=False),
                            kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_),
                        )

                    def _cand(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                        if "ql_" in label:
                            q_l, kv_l = kernel_a1.pallas_a1_ulysses_qkv_local(
                                x_, wq_, wqs_, cs_ if has_rope else None, sn_ if has_rope else None,
                                h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn,
                                q_exp_scale=q_es, has_rope=has_rope,
                            )
                            return (
                                lax.all_to_all(q_l, "model", split_axis=0, concat_axis=0, tiled=False),
                                lax.all_to_all(kv_l, "model", split_axis=0, concat_axis=0, tiled=False),
                                kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_),
                            )
                        return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x_, wq_, wqs_, wg_, wgs_, cs_ if has_rope else None, sn_ if has_rope else None,
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=q_es, has_rope=has_rope, tp_axis="model",
                        )

                    q0, kv0, g0 = jax.shard_map(_ref, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(_cand, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    self.assertEqual(int(jnp.sum(q0.view(jnp.uint8) != q1.view(jnp.uint8))), 0)
                    self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                    self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
        finally:
            pl.pallas_call = orig_pallas_call

    def test_w37_a1_tight_vmem_and_pack_u32_parity(self):
        """Verify w37 tight-VMEM async_a2a/l61_kv AOT and pack_qkv u32/sub_tm/tm2048 0-ULP parity."""
        import jax
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import LOG2E, SM_SCALE

        # 1. TPU7x AOT compile & name checks across tight-VMEM async_a2a, l61_kv_only, and pack_qkv.
        for topo_name, tp_deg, h_q, h_kv, ck_list in (
            ("tpu7x=2x2x2", 16, 8, 1, (128, 384, 512, 1536, 2048)),
            ("tpu7x=2x2x1", 8, 16, 2, (128, 256, 512)),
        ):
            q_size, kv_cols = h_q * 64, 2 * h_kv * 64
            qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices).reshape(tp_deg), ("model",))
            sh = NamedSharding(mesh, P("model"))
            for c_k in ck_list:
                with (
                    self.subTest(aot_tp=tp_deg, ck=c_k),
                    mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                    tpu_info_for_cpu_export(),
                ):
                    def _aot_a2a(x, wq, wqs, wg, wgs, cs, sn, peers):
                        q3, kv3, g2 = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn,
                            q_exp_scale=float(SM_SCALE * LOG2E), has_rope=True,
                            peers_1d=peers[0], tp_axis="model",
                        )
                        return q3[None], kv3[None], g2[None]

                    comp = jax.jit(
                        jax.shard_map(
                            _aot_a2a, mesh=mesh, in_specs=(P("model"),) * 8,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 8192, qkv_cols), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_cols), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp_deg, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg), jnp.int32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",)).compile()
                    self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0)

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16 = NamedSharding(mesh16, P("model"))
            for c_tok, exp_tm in ((8192, 2048), (24576, 4096), (32768, 4096)):
                c_pack = jax.jit(
                    jax.shard_map(
                        lambda q2, kv2: tuple(
                            x[None]
                            for x in kernel_a1.pallas_pack_ulysses_qkv_for_rpa(
                                q2[0], kv2[0], h_q_local=8, h_kv_local=1,
                                tm=1024 if c_tok >= 16384 else 512,
                            )
                        ),
                        mesh=mesh16, in_specs=(P("model"), P("model")),
                        out_specs=(P("model"), P("model")), check_vma=False,
                    )
                ).trace(
                    jax.ShapeDtypeStruct((16, c_tok, 512), jnp.bfloat16, sharding=sh16),
                    jax.ShapeDtypeStruct((16, c_tok, 128), jnp.float8_e4m3fn, sharding=sh16),
                ).lower(lowering_platforms=("tpu",))
                self.assertIn(f"pallas_pack_ulysses_rpa_c{c_tok}_q512_kv128_tm{exp_tm}", c_pack.as_text())
                self.assertGreater(c_pack.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for c_k in (128, 1024, 4096):
                c_l61 = jax.jit(
                    jax.shard_map(
                        lambda x, wq, wqs, cs, sn, peers: kernel_a1.pallas_a1_l61_kv_only(
                            x[0], wq[0], wqs[0], cs[0], sn[0],
                            h_q_local=8, h_kv_local=1, has_rope=True,
                            peers_1d=peers[0], tp_axis="model",
                        )[None],
                        mesh=mesh16, in_specs=(P("model"),) * 6,
                        out_specs=P("model"), check_vma=False,
                    )
                ).trace(
                    jax.ShapeDtypeStruct((16, c_k, 8192), jnp.float8_e4m3fn, sharding=sh16),
                    jax.ShapeDtypeStruct((16, 16, 8192, 640), jnp.float8_e4m3fn, sharding=sh16),
                    jax.ShapeDtypeStruct((16, 16, 1, 640), jnp.float32, sharding=sh16),
                    jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32, sharding=sh16),
                    jax.ShapeDtypeStruct((16, c_k, 128), jnp.float32, sharding=sh16),
                    jax.ShapeDtypeStruct((16, 16), jnp.int32, sharding=sh16),
                ).lower(lowering_platforms=("tpu",)).compile()
                self.assertGreater(c_l61.memory_analysis().generated_code_size_in_bytes, 0)

        # 2. CPU Interpret 0-ULP parity for pack_qkv (-0.0 & subnormal fp8, sub_tm < tm_eff).
        orig_pallas_call = pl.pallas_call
        try:
            def _interp_pc(*args, **kwargs):
                kwargs["interpret"] = True
                return orig_pallas_call(*args, **kwargs)
            pl.pallas_call = _interp_pc

            rng = np.random.default_rng(3701)
            for h_q, h_kv, c_tok, tm_in in ((8, 1, 1024, 512), (16, 2, 512, 512)):
                q_np = (rng.standard_normal((c_tok, h_q * 64)) * 1.5).astype(np.float32)
                q_np[0, :64] = -0.0
                q_np[1, 64:128] = -0.0
                q_np[2, :] = 0.0
                kv_np = (rng.standard_normal((c_tok, 2 * h_kv * 64)) * 0.5).astype(np.float32)
                kv_np[0, :64] = 2.0 ** -8
                kv_np[1, :64] = -(2.0 ** -9)
                kv_np[2, :] = 0.0
                q_arr = jnp.asarray(q_np, dtype=jnp.bfloat16)
                kv_arr = jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn)
                q_out, kv_out = kernel_a1.pallas_pack_ulysses_qkv_for_rpa(
                    q_arr, kv_arr, h_q_local=h_q, h_kv_local=h_kv, tm=tm_in,
                )
                # Bit-exact check against reference _rpa_q_word & _pack_rpa_kv_word semantics.
                q_f32 = q_arr.astype(jnp.float32)
                kv_u8_ref = []
                for s in range(h_q // 2):
                    sl = q_f32[:, s * 128 : (s + 1) * 128]
                    kv_head0 = (h_kv == 1) or (s < (h_q // 4))
                    m = (
                        np.where(np.arange(128) < 64, np.float32(1.0), np.float32(0.0))
                        if kv_head0
                        else np.where(np.arange(128) >= 64, np.float32(1.0), np.float32(0.0))
                    )
                    sl_np = np.asarray(sl)
                    sl_r = np.roll(sl_np, -64, axis=1)
                    even = np.where(np.arange(128) < 64, sl_np, sl_r) * m
                    odd = np.where(np.arange(128) < 64, sl_r, sl_np) * m
                    got0 = np.asarray(q_out[0, :, s, 0, :].view(jnp.uint16))
                    got1 = np.asarray(q_out[0, :, s, 1, :].view(jnp.uint16))
                    exp0 = (even.view(np.uint32) >> 16).astype(np.uint16)
                    exp1 = (odd.view(np.uint32) >> 16).astype(np.uint16)
                    self.assertTrue(np.array_equal(got0, exp0))
                    self.assertTrue(np.array_equal(got1, exp1))
                kv_out_u8 = np.asarray(kv_out[:, 0, :, :].view(jnp.uint8))
                kv_in_u8 = np.asarray(kv_arr.view(jnp.uint8))
                if h_kv == 1:
                    self.assertTrue(np.array_equal(kv_out_u8[:, 0, :64], kv_in_u8[:, :64]))
                    self.assertTrue(np.array_equal(kv_out_u8[:, 1, :64], kv_in_u8[:, 64:128]))
                    self.assertTrue(np.all(kv_out_u8[:, 0:2, 64:128] == 0))
                else:
                    self.assertTrue(np.array_equal(kv_out_u8[:, 0, :], kv_in_u8[:, :128]))
                    self.assertTrue(np.array_equal(kv_out_u8[:, 1, :], kv_in_u8[:, 128:256]))
                self.assertTrue(np.all(kv_out_u8[:, 2:4, :] == 0))
        finally:
            pl.pallas_call = orig_pallas_call

    def test_w38_a1_w4_chunk1way_nonpow2_and_ulysses_schedules(self):
        """Verify w4 chunk_1way non-pow2/u32+1rsqrt, async_a2a, qkv_local, and pack_qkv AOT + 0-ULP parity."""
        import jax
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import LOG2E, SM_SCALE

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        sh8 = NamedSharding(mesh8, P("model"))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        sh16 = NamedSharding(mesh16, P("model"))

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            # 1. chunk_1way non-pow2 tm_eff/sm promotion across TP=16 and TP=8
            for mesh_c, sh_c, tp_deg, h_q, h_kv, h_sub, exp_name in (
                (mesh16, sh16, 16, 8, 1, 192, "pallas_a1_1way_all_off0_h192_tm192_rpal"),
                (mesh16, sh16, 16, 8, 1, 320, "pallas_a1_1way_all_off0_h320_tm320_sm160_rpal"),
                (mesh16, sh16, 16, 8, 1, 640, "pallas_a1_1way_all_off0_h640_tm640_sm128_rpal"),
                (mesh16, sh16, 16, 8, 1, 1280, "pallas_a1_1way_all_off0_h1280_tm1280_sm256_rpal"),
                (mesh16, sh16, 16, 8, 1, 1536, "pallas_a1_1way_all_off0_h1536_tm1536_sm256_rpal"),
                (mesh16, sh16, 16, 8, 1, 1792, "pallas_a1_1way_all_off0_h1792_tm896_sm128_rpal"),
                (mesh16, sh16, 16, 8, 1, 2560, "pallas_a1_1way_all_off0_h2560_tm1280_sm256_rpal"),
                (mesh8, sh8, 8, 16, 2, 192, "pallas_a1_1way_all_off0_h192_tm192_rpal"),
                (mesh8, sh8, 8, 16, 2, 320, "pallas_a1_1way_all_off0_h320_tm320_sm160_rpal"),
                (mesh8, sh8, 8, 16, 2, 640, "pallas_a1_1way_all_off0_h640_tm640_sm128_rpal"),
                (mesh8, sh8, 8, 16, 2, 1536, "pallas_a1_1way_all_off0_h1536_tm768_sm128_rpal"),
                (mesh8, sh8, 8, 16, 2, 2560, "pallas_a1_1way_all_off0_h2560_tm1280_sm128_rpal"),
            ):
                with self.subTest(oneway_aot=(tp_deg, h_sub)):
                    n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                    tm_in = 256 if h_sub % 256 == 0 else 128

                    def _aot_1way(x, w, wsc, cs, sn, _hs=h_sub, _hq=h_q, _hkv=h_kv, _tm=tm_in):
                        q, g, kv = kernel_a1.pallas_a1_chunk_1way(
                            x[0], w[0], wsc[0], cs[0], sn[0], None,
                            t_shard=_hs, row_off=0, h_q_local=_hq, h_kv_local=_hkv,
                            rpa_layout=True, mode="all", tm=_tm,
                        )
                        return q[None], g[None], kv[None]

                    low = jax.jit(
                        jax.shard_map(
                            _aot_1way, mesh=mesh_c, in_specs=(P("model"),) * 5,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh_c),
                        jax.ShapeDtypeStruct((tp_deg, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh_c),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32, sharding=sh_c),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, h_sub, 128), jnp.float32, sharding=sh_c),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, h_sub, 128), jnp.float32, sharding=sh_c),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. async_a2a new non-pow2 & wg1 schedules (preserving bf16 c1024/c1536)
            for mesh_a, sh_a, tp_deg, h_q, h_kv, c_k, q_dt, exp_name in (
                (mesh16, sh16, 16, 8, 1, 640, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c640_q512_kv128_tb640_ns8_fq8_ig"),
                (mesh16, sh16, 16, 8, 1, 1280, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c1280_q512_kv128_tb1280_ns16_fq8_snq512_sng0_co_wg1"),
                (mesh16, sh16, 16, 8, 1, 1792, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c1792_q512_kv128_tb1792_ns16_fq8_snq512_sng0_co_wg1"),
                (mesh16, sh16, 16, 8, 1, 768, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c768_q512_kv128_tb768_ns16_wg1"),
                (mesh8, sh8, 8, 16, 2, 640, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c640_q1024_kv256_tb640_ns8_fq8_io_snq512_sng512_wg1"),
                (mesh8, sh8, 8, 16, 2, 768, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c768_q1024_kv256_tb768_ns8_fq8_io_snq512_sng512_co_gco_wg1"),
                (mesh8, sh8, 8, 16, 2, 1280, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c1280_q1024_kv256_tb1280_ns8_fq8_io_snq512_sng512_co_gco_wg1"),
            ):
                with self.subTest(a2a_aot=(tp_deg, c_k, str(q_dt))):
                    q_sz, kv_c = h_q * 64, 2 * h_kv * 64
                    qkv_c, n_dim = q_sz + kv_c, tp_deg * q_sz
                    q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None

                    def _aot_a2a(x, wq, wqs, wg, wgs, cs, sn, peers, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es):
                        q3, kv3, g2 = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                            h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt,
                            q_exp_scale=_qes, has_rope=True, peers_1d=peers[0], tp_axis="model",
                        )
                        return q3[None], kv3[None], g2[None]

                    low = jax.jit(
                        jax.shard_map(
                            _aot_a2a, mesh=mesh_a, in_specs=(P("model"),) * 8,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, 8192), jnp.float8_e4m3fn, sharding=sh_a),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh_a),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_c), jnp.float32, sharding=sh_a),
                        jax.ShapeDtypeStruct((tp_deg, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh_a),
                        jax.ShapeDtypeStruct((tp_deg, 1, n_dim), jnp.float32, sharding=sh_a),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32, sharding=sh_a),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32, sharding=sh_a),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg), jnp.int32, sharding=sh_a),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. qkv_local tb=1280/1536/2048 & pack_qkv tm2048/tm4096
            for mesh_q, sh_q, tp_deg, h_q, h_kv, c_k, exp_name in (
                (mesh16, sh16, 16, 8, 1, 1536, "pallas_a1_ulysses_qkv_c1536_q512_kv128_tb1536_tm128_fq8"),
                (mesh16, sh16, 16, 8, 1, 2048, "pallas_a1_ulysses_qkv_c2048_q512_kv128_tb2048_tm128_fq8"),
                (mesh8, sh8, 8, 16, 2, 1536, "pallas_a1_ulysses_qkv_c1536_q1024_kv256_tb1536_tm128_fq8"),
                (mesh8, sh8, 8, 16, 2, 2048, "pallas_a1_ulysses_qkv_c2048_q1024_kv256_tb2048_tm128_fq8"),
            ):
                with self.subTest(qlocal_aot=(tp_deg, c_k)):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, cs, sn, _hq=h_q, _hkv=h_kv: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x[0], wq[0], wqs[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv,
                                    q_out_dtype=jnp.float8_e4m3fn,
                                    q_exp_scale=float(SM_SCALE * LOG2E),
                                )
                            ),
                            mesh=mesh_q, in_specs=(P("model"),) * 5,
                            out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_k, 8192), jnp.float8_e4m3fn, sharding=sh_q),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh_q),
                        jax.ShapeDtypeStruct((tp_deg, tp_deg, 1, qkv_c), jnp.float32, sharding=sh_q),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32, sharding=sh_q),
                        jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32, sharding=sh_q),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for mesh_p, sh_p, tp_deg, h_q, h_kv, c_tok, exp_tm in (
                (mesh16, sh16, 16, 8, 1, 16384, 2048),
                (mesh16, sh16, 16, 8, 1, 65536, 4096),
                (mesh8, sh8, 8, 16, 2, 32768, 2048),
                (mesh8, sh8, 8, 16, 2, 65536, 2048),
            ):
                with self.subTest(pack_aot=(tp_deg, c_tok)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda q2, kv2, _hq=h_q, _hkv=h_kv: tuple(
                                r[None]
                                for r in kernel_a1.pallas_pack_ulysses_qkv_for_rpa(
                                    q2[0], kv2[0], h_q_local=_hq, h_kv_local=_hkv, tm=1024,
                                )
                            ),
                            mesh=mesh_p, in_specs=(P("model"), P("model")),
                            out_specs=(P("model"), P("model")), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_deg, c_tok, h_q * 64), jnp.bfloat16, sharding=sh_p),
                        jax.ShapeDtypeStruct((tp_deg, c_tok, 2 * h_kv * 64), jnp.float8_e4m3fn, sharding=sh_p),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(
                        f"pallas_pack_ulysses_rpa_c{c_tok}_q{h_q * 64}_kv{2 * h_kv * 64}_tm{exp_tm}",
                        low.as_text("stablehlo"),
                    )
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 4. CPU Interpret 0-ULP parity for chunk_1way (h_sub=192,320 u32+1rsqrt) & async_a2a
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pallas_call = pl.pallas_call
        try:
            def _interp_1way(*args, **kwargs):
                kwargs["interpret"] = True
                return orig_pallas_call(*args, **kwargs)

            pl.pallas_call = _interp_1way
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                for h_q, h_kv, h_sub in ((8, 1, 192), (16, 2, 192), (8, 1, 320), (16, 2, 320)):
                    with self.subTest(oneway_interp=(h_kv, h_sub)):
                        tp_d, k_dim = 2, 128
                        n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(3800 + h_kv * 1000 + h_sub), 3)
                        x3 = (jax.random.normal(k1, (tp_d, h_sub, k_dim), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                        w = (jax.random.normal(k2, (k_dim, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                        wsc = jnp.ones((1, n_dim), jnp.float32) * 0.05
                        ang = jax.random.uniform(k3, (tp_d, h_sub, 128), jnp.float32) * 3.14
                        cs, sn = jnp.cos(ang), jnp.sin(ang)
                        pre_outs = (
                            jnp.zeros((tp_d, h_sub, h_q // 2, 2, 128), jnp.bfloat16),
                            jnp.zeros((tp_d, h_sub, h_q * 64), jnp.bfloat16),
                            jnp.zeros((tp_d, h_sub, 4, 128), jnp.float8_e4m3fn),
                        )
                        q0, g0, kv0 = kernel_a1.pallas_a1_chunk_1way(
                            x3, w, wsc, cs, sn, pre_outs,
                            t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv,
                            rpa_layout=True, mode="all", tm=128,
                        )
                        q1, g1, kv1 = kernel_a1.pallas_a1_chunk_1way(
                            x3, w, wsc, cs, sn, None,
                            t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv,
                            rpa_layout=True, mode="all", tm=128,
                        )
                        self.assertEqual(int(jnp.sum(q0.view(jnp.uint16) != q1.view(jnp.uint16))), 0)
                        self.assertEqual(int(jnp.sum(g0.view(jnp.uint16) != g1.view(jnp.uint16))), 0)
                        self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)

            def _interp_race(*args, **kwargs):
                kwargs.setdefault("interpret", interp)
                return orig_pallas_call(*args, **kwargs)

            pl.pallas_call = _interp_race
            q_es = float(SM_SCALE * LOG2E)
            for label, tp_deg, c_k, h_q, h_kv, q_dt in (
                ("tp16_c640_fp8", 16, 640, 8, 1, jnp.float8_e4m3fn),
                ("tp16_c768_bf16", 16, 768, 8, 1, jnp.bfloat16),
                ("tp8_c640_fp8", 8, 640, 16, 2, jnp.float8_e4m3fn),
                ("tp8_c1024_fp8", 8, 1024, 16, 2, jnp.float8_e4m3fn),
            ):
                with self.subTest(a2a_interp=label):
                    mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                    q_sz, kv_c = h_q * 64, 2 * h_kv * 64
                    qkv_c, n_dim = q_sz + kv_c, tp_deg * q_sz
                    dim_k = 128
                    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(3850 + tp_deg * 17 + c_k), 4)
                    x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                    wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_c), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wqs = jnp.ones((tp_deg, 1, qkv_c), jnp.float32) * 0.05
                    wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                    ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                    cs, sn = jnp.cos(ang), jnp.sin(ang)
                    in_sp = (P("model", None), P(None, None, None), P(None, None, None), P(None, None), P(None, None), P("model", None), P("model", None))
                    out_sp = (P("model", None, None), P("model", None, None), P("model", None))
                    es_v = q_es if q_dt == jnp.float8_e4m3fn else None

                    def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                        q_l, kv_l = kernel_a1.pallas_a1_ulysses_qkv_local(
                            x_, wq_, wqs_, cs_, sn_, h_q_local=h_q, h_kv_local=h_kv,
                            q_out_dtype=q_dt, q_exp_scale=es_v, has_rope=True,
                        )
                        return (
                            lax.all_to_all(q_l, "model", split_axis=0, concat_axis=0, tiled=False),
                            lax.all_to_all(kv_l, "model", split_axis=0, concat_axis=0, tiled=False),
                            kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_),
                        )

                    def _cand(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                        return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x_, wq_, wqs_, wg_, wgs_, cs_, sn_,
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=q_dt,
                            q_exp_scale=es_v, has_rope=True, tp_axis="model",
                        )

                    q0, kv0, g0 = jax.shard_map(_ref, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(_cand, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q_v = jnp.uint8 if q_dt == jnp.float8_e4m3fn else jnp.uint16
                    self.assertEqual(int(jnp.sum(q0.view(q_v) != q1.view(q_v))), 0)
                    self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                    self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
        finally:
            pl.pallas_call = orig_pallas_call

    def test_w39_a1_w5_quant_1way_zc_and_l61kv_parity(self):
        """Verify w5 quant_a1_dyn_fp8_packed, chunk_1way_zc non-pow2/sm/u32/1rsqrt, and l61_kv_only AOT + 0-ULP."""
        import jax
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import FP8_MAX

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        sh8 = NamedSharding(mesh8, P("model"))
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        sh16 = NamedSharding(mesh16, P("model"))

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            # 1. quant_a1_dyn_fp8_packed Pallas vs XLA routing
            for rows, exp_sub in (
                (512, None),
                (768, "pallas_quant_a1_dyn_fp8_packed_r768_tm128"),
                (1024, "pallas_quant_a1_dyn_fp8_packed_r1024_tm256"),
                (1280, "pallas_quant_a1_dyn_fp8_packed_r1280_tm128"),
                (1536, None),
                (1792, None),
                (2048, "pallas_quant_a1_dyn_fp8_packed_r2048_tm256"),
                (3072, "pallas_quant_a1_dyn_fp8_packed_r3072_tm512"),
                (4096, "pallas_quant_a1_dyn_fp8_packed_r4096_tm512"),
                (6144, "pallas_quant_a1_dyn_fp8_packed_r6144_tm512"),
                (8192, "pallas_quant_a1_dyn_fp8_packed_r8192_tm512"),
            ):
                with self.subTest(quant_w5_aot=rows):
                    hlo = jax.jit(kernel_a1.quant_a1_dyn_fp8_packed).trace(
                        jax.ShapeDtypeStruct((rows, 8192), jnp.bfloat16)
                    ).lower(lowering_platforms=("tpu",)).as_text("stablehlo")
                    if exp_sub is None:
                        self.assertNotIn("pallas_quant_a1_dyn_fp8_packed", hlo)
                    else:
                        self.assertIn(exp_sub, hlo)

            # 2. pallas_a1_chunk_1way_zc AOT across h_sub/t_shard/row_off/has_skip/rpa_layout
            for h_sub, t_shard, row_off, rpa_l, has_skip, exp_name in (
                (64, 1024, 0, True, False, "pallas_a1_1way_zc_off0_h64_tm64"),
                (128, 1024, 0, True, False, "pallas_a1_1way_zc_off0_h128_tm128"),
                (192, 768, 192, True, False, "pallas_a1_1way_zc_off192_h192_tm192"),
                (192, 1024, 0, True, False, "pallas_a1_1way_zc_off0_h192_tm192"),
                (256, 1024, 256, True, False, "pallas_a1_1way_zc_off256_h256_tm256_sm128"),
                (384, 768, 384, True, False, "pallas_a1_1way_zc_off384_h384_tm384_sm192"),
                (384, 768, 0, True, True, "pallas_a1_1way_zc_off0_h384_tm384_sm192_skip"),
                (512, 1024, 0, True, False, "pallas_a1_1way_zc_off0_h512_tm512_sm128"),
                (640, 1280, 0, True, False, "pallas_a1_1way_zc_off0_h640_tm640_sm160"),
                (768, 768, 0, True, False, "pallas_a1_1way_zc_off0_h768_tm768_sm128"),
                (1024, 1024, 0, True, False, "pallas_a1_1way_zc_off0_h1024_tm1024_sm128"),
                (384, 768, 0, False, False, "pallas_a1_1way_zc_off0_h384_tm384_sm192"),
            ):
                with self.subTest(zc_aot=(h_sub, t_shard, row_off, rpa_l, has_skip)):
                    n_dim = 2 * 1024 + 256
                    if has_skip:
                        low = jax.jit(
                            jax.shard_map(
                                lambda ag, w, wsc, cs, sn, vt, _hs=h_sub, _ts=t_shard, _ro=row_off, _rl=rpa_l: tuple(
                                    r[None]
                                    for r in kernel_a1.pallas_a1_chunk_1way_zc(
                                        ag[0], w[0], wsc[0], cs[0], sn[0], None,
                                        valid_tokens_1d=vt[0], tp_deg=8, t_shard=_ts,
                                        row_off=_ro, h_q_local=16, h_kv_local=2, rpa_layout=_rl,
                                    )
                                ),
                                mesh=mesh8, in_specs=(P("model"),) * 6,
                                out_specs=(P("model"),) * 3, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((8, 8 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 1, n_dim), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8 * t_shard, 128), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8 * t_shard, 128), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 1), jnp.int32, sharding=sh8),
                        ).lower(lowering_platforms=("tpu",))
                    else:
                        low = jax.jit(
                            jax.shard_map(
                                lambda ag, w, wsc, cs, sn, _hs=h_sub, _ts=t_shard, _ro=row_off, _rl=rpa_l: tuple(
                                    r[None]
                                    for r in kernel_a1.pallas_a1_chunk_1way_zc(
                                        ag[0], w[0], wsc[0], cs[0], sn[0], None,
                                        tp_deg=8, t_shard=_ts, row_off=_ro,
                                        h_q_local=16, h_kv_local=2, rpa_layout=_rl,
                                    )
                                ),
                                mesh=mesh8, in_specs=(P("model"),) * 5,
                                out_specs=(P("model"),) * 3, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((8, 8 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 1, n_dim), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8 * t_shard, 128), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8 * t_shard, 128), jnp.float32, sharding=sh8),
                        ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. pallas_a1_l61_kv_only TP=8 c2048 -> tb1024 vs TP=16 c2048 -> tb2048
            for mesh_k, sh_k, tp_d, h_q, h_kv, c_k, exp_name in (
                (mesh8, sh8, 8, 16, 2, 2048, "pallas_a1_l61_kv_only_c2048_kv256_tb1024_ns8"),
                (mesh16, sh16, 16, 8, 1, 2048, "pallas_a1_l61_kv_only_c2048_kv128_tb2048_ns16"),
                (mesh16, sh16, 16, 8, 1, 256, "pallas_a1_l61_kv_only_c256_kv128_tb256_ns16"),
            ):
                with self.subTest(l61_kv_aot=(tp_d, c_k)):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, cs, sn, peers, _hq=h_q, _hkv=h_kv: kernel_a1.pallas_a1_l61_kv_only(
                                x[0], wq[0], wqs[0], cs[0], sn[0],
                                h_q_local=_hq, h_kv_local=_hkv, has_rope=True,
                                peers_1d=peers[0], tp_axis="model",
                            )[None],
                            mesh=mesh_k, in_specs=(P("model"),) * 6,
                            out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp_d, c_k, 8192), jnp.float8_e4m3fn, sharding=sh_k),
                        jax.ShapeDtypeStruct((tp_d, tp_d, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh_k),
                        jax.ShapeDtypeStruct((tp_d, tp_d, 1, qkv_c), jnp.float32, sharding=sh_k),
                        jax.ShapeDtypeStruct((tp_d, c_k, 128), jnp.float32, sharding=sh_k),
                        jax.ShapeDtypeStruct((tp_d, c_k, 128), jnp.float32, sharding=sh_k),
                        jax.ShapeDtypeStruct((tp_d, tp_d), jnp.int32, sharding=sh_k),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 4. CPU Interpret 0-ULP parity for quant_a1_dyn_fp8_packed (<2048 & tm512) & chunk_1way_zc
        def _xla_ref_dyn_fp8(x_bf16):
            rows = x_bf16.shape[0]
            xf = x_bf16.astype(jnp.float32)
            row_amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
            row_sc = jnp.where(row_amax == 0.0, 0.0, row_amax * jnp.float32(1.0 / FP8_MAX))
            inv_sc = jnp.where(row_amax == 0.0, 0.0, jnp.float32(FP8_MAX) / jnp.maximum(row_amax, 1e-12))
            x_f8 = jnp.clip(xf * inv_sc, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
            s_scaled = jnp.clip(row_sc * jnp.float32(kernel_a1.A1_DYN_FP8_SCALE_PACK), 0.0, FP8_MAX)
            s_hi = s_scaled.astype(jnp.float8_e4m3fn)
            s_lo = jnp.clip((s_scaled - s_hi.astype(jnp.float32)) * jnp.float32(16.0), -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
            lane = lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
            s_pack = jnp.where(lane < 64, jnp.broadcast_to(s_hi, (rows, 128)), jnp.broadcast_to(s_lo, (rows, 128)))
            return jnp.concatenate([x_f8, s_pack], axis=1)

        orig_pc = pl.pallas_call
        try:
            def _interp_true(*args, **kwargs):
                kwargs["interpret"] = True
                return orig_pc(*args, **kwargs)

            pl.pallas_call = _interp_true
            rng = np.random.default_rng(3901)
            for rows in (768, 1024, 1280, 4096):
                with self.subTest(quant_interp=rows):
                    x_np = (rng.standard_normal((rows, 8192)) * 1.5).astype(np.float16)
                    x_np[0, :] = 0.0
                    x_np[1, :64] = -0.0
                    x_np[2, :] = 1e-4
                    x_bf16 = jnp.asarray(x_np).astype(jnp.bfloat16)
                    ref_u8 = _xla_ref_dyn_fp8(x_bf16).view(jnp.uint8)
                    got_u8 = kernel_a1.quant_a1_dyn_fp8_packed(x_bf16).view(jnp.uint8)
                    self.assertEqual(int(jnp.sum(ref_u8 != got_u8)), 0)

            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                for h_sub, t_shard, row_off, rpa_l, use_skip in (
                    (192, 384, 192, True, False),
                    (384, 384, 0, True, False),
                    (384, 384, 0, False, False),
                    (384, 768, 0, True, True),
                ):
                    with self.subTest(zc_interp=(h_sub, t_shard, row_off, rpa_l, use_skip)):
                        tp_d, k_dim = 2, 128
                        n_dim = 2 * 1024 + 256
                        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(3950 + h_sub + row_off), 3)
                        ag_2d = (jax.random.normal(k1, (tp_d * h_sub, k_dim), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                        w = (jax.random.normal(k2, (k_dim, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                        wsc = jnp.ones((1, n_dim), jnp.float32) * 0.05
                        ang = jax.random.uniform(k3, (tp_d * t_shard, 128), jnp.float32) * 3.14
                        cs2, sn2 = jnp.cos(ang), jnp.sin(ang)
                        x_3d = ag_2d.reshape(tp_d, h_sub, k_dim)
                        cs_3d = cs2.reshape(tp_d, t_shard, 128)[:, row_off : row_off + h_sub, :]
                        sn_3d = sn2.reshape(tp_d, t_shard, 128)[:, row_off : row_off + h_sub, :]
                        q_ref, g_ref, kv_ref = kernel_a1.pallas_a1_chunk_1way(
                            x_3d, w, wsc, cs_3d, sn_3d, None,
                            t_shard=h_sub, row_off=0, h_q_local=16, h_kv_local=2,
                            rpa_layout=rpa_l, mode="all", tm=64,
                        )
                        vt = jnp.array([t_shard], dtype=jnp.int32) if use_skip else None
                        q_got, g_got, kv_got = kernel_a1.pallas_a1_chunk_1way_zc(
                            ag_2d, w, wsc, cs2, sn2, None,
                            valid_tokens_1d=vt, tp_deg=tp_d, t_shard=t_shard,
                            row_off=row_off, h_q_local=16, h_kv_local=2,
                            rpa_layout=rpa_l,
                        )
                        q_got_3d = q_got.reshape(tp_d, t_shard, *q_got.shape[1:])[:, row_off : row_off + h_sub]
                        g_got_3d = g_got.reshape(tp_d, t_shard, g_got.shape[-1])[:, row_off : row_off + h_sub]
                        kv_got_3d = kv_got.reshape(tp_d, t_shard, *kv_got.shape[1:])[:, row_off : row_off + h_sub]
                        if rpa_l:
                            kv_got_3d = kv_got_3d[:, :, 0]
                        if use_skip:
                            # Rank 0 (rows 0..383 < 768) computed; rank 1 (rows 768..1151 >= 768) zeroed.
                            self.assertEqual(int(jnp.sum(q_ref[0].view(jnp.uint16) != q_got_3d[0].view(jnp.uint16))), 0)
                            self.assertEqual(int(jnp.sum(g_ref[0].view(jnp.uint16) != g_got_3d[0].view(jnp.uint16))), 0)
                            self.assertEqual(int(jnp.sum(kv_ref[0].view(jnp.uint8) != kv_got_3d[0].view(jnp.uint8))), 0)
                            self.assertEqual(int(jnp.sum(q_got_3d[1].view(jnp.uint16))), 0)
                            self.assertEqual(int(jnp.sum(g_got_3d[1].view(jnp.uint16))), 0)
                            self.assertEqual(int(jnp.sum(kv_got_3d[1].view(jnp.uint8))), 0)
                        else:
                            self.assertEqual(int(jnp.sum(q_ref.view(jnp.uint16) != q_got_3d.view(jnp.uint16))), 0)
                            self.assertEqual(int(jnp.sum(g_ref.view(jnp.uint16) != g_got_3d.view(jnp.uint16))), 0)
                            self.assertEqual(int(jnp.sum(kv_ref.view(jnp.uint8) != kv_got_3d.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w40_a1_w6_pack_kv_zc_1024_quant_3k_and_l61kv_parity(self):
        """Verify Wave-11 w6 pack_ulysses_kv (tm2048..8192+u32_fast), chunk_1way_zc tm1024, quant r3072, and l61_kv 1-rsqrt."""
        from unittest import mock

        import jax
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            # 1. pallas_pack_ulysses_kv_for_rpa TPU7x AOT contracts
            for c_tok, h_kv, tm_arg, exp_name in (
                (4096, 1, 512, "pallas_pack_ulysses_kv_rpa_c4096_kv128_tm4096"),
                (8192, 1, 512, "pallas_pack_ulysses_kv_rpa_c8192_kv128_tm4096"),
                (32768, 1, 1024, "pallas_pack_ulysses_kv_rpa_c32768_kv128_tm8192"),
                (65536, 1, 1024, "pallas_pack_ulysses_kv_rpa_c65536_kv128_tm8192"),
                (131072, 1, 1024, "pallas_pack_ulysses_kv_rpa_c131072_kv128_tm8192"),
                (8192, 2, 512, "pallas_pack_ulysses_kv_rpa_c8192_kv256_tm4096"),
                (32768, 2, 1024, "pallas_pack_ulysses_kv_rpa_c32768_kv256_tm4096"),
                (65536, 2, 1024, "pallas_pack_ulysses_kv_rpa_c65536_kv256_tm4096"),
                (2048, 1, 512, "pallas_pack_ulysses_kv_rpa_c2048_kv128_tm2048"),
            ):
                with self.subTest(pack_kv_aot=(c_tok, h_kv, tm_arg)):
                    hlo = jax.jit(
                        lambda kv, _hkv=h_kv, _tm=tm_arg: kernel_a1.pallas_pack_ulysses_kv_for_rpa(
                            kv, h_kv_local=_hkv, tm=_tm
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c_tok, 2 * h_kv * 64), jnp.float8_e4m3fn)
                    ).lower(lowering_platforms=("tpu",)).as_text("stablehlo")
                    self.assertIn(exp_name, hlo)

            # 2. chunk_1way_zc tm1024 + skip AOT
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            n_dim = 2 * 1024 + 256
            low = jax.jit(
                jax.shard_map(
                    lambda ag, w, wsc, cs, sn, vt: tuple(
                        r[None]
                        for r in kernel_a1.pallas_a1_chunk_1way_zc(
                            ag[0], w[0], wsc[0], cs[0], sn[0], None,
                            valid_tokens_1d=vt[0], tp_deg=8, t_shard=1024,
                            row_off=0, h_q_local=16, h_kv_local=2, rpa_layout=True,
                        )
                    ),
                    mesh=mesh8, in_specs=(P("model"),) * 6,
                    out_specs=(P("model"),) * 3, check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((8, 8 * 1024, 8192), jnp.float8_e4m3fn, sharding=sh8),
                jax.ShapeDtypeStruct((8, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh8),
                jax.ShapeDtypeStruct((8, 1, n_dim), jnp.float32, sharding=sh8),
                jax.ShapeDtypeStruct((8, 8 * 1024, 128), jnp.float32, sharding=sh8),
                jax.ShapeDtypeStruct((8, 8 * 1024, 128), jnp.float32, sharding=sh8),
                jax.ShapeDtypeStruct((8, 1), jnp.int32, sharding=sh8),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_a1_1way_zc_off0_h1024_tm1024_sm128_skip", low.as_text("stablehlo"))
            self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 3. CPU DetectRaces 0-ULP parity for pallas_pack_ulysses_kv_for_rpa (u32_fast + sub_tm)
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pc = pl.pallas_call
        try:
            def _interp_race(*args, **kwargs):
                kwargs["interpret"] = interp_race
                return orig_pc(*args, **kwargs)

            def _interp_true(*args, **kwargs):
                kwargs["interpret"] = True
                return orig_pc(*args, **kwargs)

            rng = np.random.default_rng(4006)
            for c_tok, h_kv, tm_arg in ((4096, 1, 512), (8192, 2, 512)):
                with self.subTest(pack_kv_interp=(c_tok, h_kv)):
                    x_np = (rng.standard_normal((c_tok, 2 * h_kv * 64)) * 0.45).astype(np.float16)
                    x_np[0, :] = 0.0
                    x_np[1, :64] = -0.0
                    x_np[2, :] = 1e-4
                    kv_in = jnp.asarray(x_np).astype(jnp.float8_e4m3fn)
                    pl.pallas_call = _interp_true
                    ref = kernel_a1.pallas_pack_ulysses_kv_for_rpa(
                        kv_in, h_kv_local=h_kv, tm=256
                    )
                    got = kernel_a1.pallas_pack_ulysses_kv_for_rpa(
                        kv_in, h_kv_local=h_kv, tm=tm_arg
                    )
                    self.assertEqual(int(jnp.sum(ref.view(jnp.uint8) != got.view(jnp.uint8))), 0)

            # 4. Race-detect parity for quant r3072
            pl.pallas_call = _interp_race
            x_np = (rng.standard_normal((3072, 8192)) * 1.3).astype(np.float16)
            x_np[0, :] = 0.0
            x_np[1, :64] = -0.0
            x_bf16 = jnp.asarray(x_np).astype(jnp.bfloat16)
            got_q = kernel_a1.quant_a1_dyn_fp8_packed(x_bf16).view(jnp.uint8)
            xf = x_bf16.astype(jnp.float32)
            row_amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
            row_sc = jnp.where(row_amax == 0.0, 0.0, row_amax * jnp.float32(1.0 / 448.0))
            inv_sc = jnp.where(row_amax == 0.0, 0.0, jnp.float32(448.0) / jnp.maximum(row_amax, 1e-12))
            x_f8 = jnp.clip(xf * inv_sc, -448.0, 448.0).astype(jnp.float8_e4m3fn)
            s_scaled = jnp.clip(row_sc * jnp.float32(kernel_a1.A1_DYN_FP8_SCALE_PACK), 0.0, 448.0)
            s_hi = s_scaled.astype(jnp.float8_e4m3fn)
            s_lo = jnp.clip((s_scaled - s_hi.astype(jnp.float32)) * jnp.float32(16.0), -448.0, 448.0).astype(jnp.float8_e4m3fn)
            lane = lax.broadcasted_iota(jnp.int32, (3072, 128), 1)
            s_pack = jnp.where(lane < 64, jnp.broadcast_to(s_hi, (3072, 128)), jnp.broadcast_to(s_lo, (3072, 128)))
            ref_q = jnp.concatenate([x_f8, s_pack], axis=1).view(jnp.uint8)
            self.assertEqual(int(jnp.sum(ref_q != got_q)), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w41_a1_w7_non_outspec_fkvq_qg1way_and_ulysses_vmem(self):
        """Verify Wave-12 w7 non-outspec 1way VMEM/tm128, fkvq/qg_1way u32(tm<=128)+VMEM, ulysses_local_gate/qkv_local/l61_qg VMEM."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. non-outspec pallas_a1_chunk_1way AOT contracts (local, remote, all+next_ag_in)
            for mesh, sh, tp, h_q, h_kv, h_sub, mode_arg, use_inag, exp_name in (
                (mesh8, sh8, 8, 16, 2, 256, "local", False, "pallas_a1_1way_local_off0_h256_tm256_rpal"),
                (mesh8, sh8, 8, 16, 2, 512, "remote", False, "pallas_a1_1way_remote_off512_h512_tm512_sm256_rpal"),
                (mesh8, sh8, 8, 16, 2, 256, "all", True, "pallas_a1_1way_all_off0_h256_tm128_rpal_inag_"),
                (mesh8, sh8, 8, 16, 2, 512, "all", True, "pallas_a1_1way_all_off0_h512_tm256_rpal_inag_"),
                (mesh16, sh16, 16, 8, 1, 256, "local", False, "pallas_a1_1way_local_off0_h256_tm256_rpal"),
                (mesh16, sh16, 16, 8, 1, 256, "all", True, "pallas_a1_1way_all_off0_h256_tm256_rpal_inag_"),
            ):
                with self.subTest(nonos_aot=(tp, h_sub, mode_arg, use_inag)):
                    n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                    x_rows = 1 if mode_arg == "local" else tp
                    t_sh = 2 * h_sub if mode_arg == "remote" else h_sub
                    r_off = h_sub if mode_arg == "remote" else 0
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, wsc, cs, sn, na: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_chunk_1way(
                                    x[0], w[0], wsc[0], cs[0], sn[0], None,
                                    t_shard=t_sh, row_off=r_off,
                                    h_q_local=h_q, h_kv_local=h_kv,
                                    rpa_layout=True, mode=mode_arg,
                                    next_ag_in=(na[0] if use_inag else None),
                                )[:3]
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 6,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, x_rows, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, h_sub, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, h_sub, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. pallas_ulysses_local_gate tight VMEM (k_dim<=8192) & bn1024 AOT contracts
            for ck, exp_gate in (
                (512, "pallas_ulysses_gate_c512_n8192_tb512_bn1024"),
                (1024, "pallas_ulysses_gate_c1024_n8192_tb1024_bn1024"),
                (8192, "pallas_ulysses_gate_c8192_n8192_tb1024_bn1024"),
            ):
                with self.subTest(gate_aot=ck):
                    low_g = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws: kernel_a1.pallas_ulysses_local_gate(x[0], w[0], ws[0])[None],
                            mesh=mesh8, in_specs=(P("model"),) * 3,
                            out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, ck, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8192, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1, 8192), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_gate, low_g.as_text("stablehlo"))
                    self.assertGreater(low_g.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. pallas_a1_ulysses_qkv_local c2048/c3072/c4096 (fp8 + bf16 guard) + pallas_a1_l61_qg_128 AOT
            for mesh, sh, tp, h_q, h_kv, ck, q_dt in (
                (mesh8, sh8, 8, 16, 2, 3072, jnp.float8_e4m3fn),
                (mesh8, sh8, 8, 16, 2, 3072, jnp.bfloat16),
                (mesh16, sh16, 16, 8, 1, 2048, jnp.bfloat16),
                (mesh16, sh16, 16, 8, 1, 4096, jnp.float8_e4m3fn),
            ):
                with self.subTest(qloc_aot=(tp, ck, str(q_dt))):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    low_ql = jax.jit(
                        jax.shard_map(
                            lambda x, w, wsc, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x[0], w[0], wsc[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv,
                                    q_out_dtype=_qdt, q_exp_scale=0.18033688,
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5,
                            out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    tb_exp = (
                        2048
                        if (tp == 16 and ck in (2048, 4096))
                        else (1536 if (tp == 8 and ck == 3072) else 1024)
                    )
                    fq8_sfx = "_fq8" if q_dt == jnp.float8_e4m3fn else ""
                    self.assertIn(f"pallas_a1_ulysses_qkv_c{ck}_q{h_q*64}_kv{2*h_kv*64}_tb{tb_exp}_tm128{fq8_sfx}", low_ql.as_text("stablehlo"))
                    self.assertGreater(low_ql.compile().memory_analysis().generated_code_size_in_bytes, 0)

            low_l61 = jax.jit(
                jax.shard_map(
                    lambda x, wq, wqs, wg, wgs, cs, sn: tuple(
                        r[None]
                        for r in kernel_a1.pallas_a1_l61_qg_128(
                            x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                            h_q_local=8, h_kv_local=1,
                        )
                    ),
                    mesh=mesh16, in_specs=(P("model"),) * 7,
                    out_specs=(P("model"),) * 2, check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((16, 64, 8192), jnp.float8_e4m3fn, sharding=sh16),
                jax.ShapeDtypeStruct((16, 8192, 512), jnp.float8_e4m3fn, sharding=sh16),
                jax.ShapeDtypeStruct((16, 1, 512), jnp.float32, sharding=sh16),
                jax.ShapeDtypeStruct((16, 8192, 512), jnp.float8_e4m3fn, sharding=sh16),
                jax.ShapeDtypeStruct((16, 1, 512), jnp.float32, sharding=sh16),
                jax.ShapeDtypeStruct((16, 64, 128), jnp.float32, sharding=sh16),
                jax.ShapeDtypeStruct((16, 64, 128), jnp.float32, sharding=sh16),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_a1_l61_qg_n64_q512_snq512", low_l61.as_text("stablehlo"))
            self.assertGreater(low_l61.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 4. pallas_sp_kv_local_bf16_fkvq (t_shard=512..3072, qs8=T/F, tm=128/256) + pallas_a1_qg_1way_fkv_zc AOT
            for t_sh_fkvq, qs8_fkvq, tm_fkvq in (
                (512, True, 128),
                (1536, True, 128),
                (2048, True, 128),
                (3072, True, 128),
                (2048, True, 256),
                (2048, False, 256),
            ):
                with self.subTest(fkvq_aot=(t_sh_fkvq, qs8_fkvq, tm_fkvq)):
                    low_fkvq = jax.jit(
                        jax.shard_map(
                            lambda x, w, wsc, cs, sn, ig, _qs=qs8_fkvq, _tm=tm_fkvq: tuple(
                                r[None]
                                for r in kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                                    x[0], w[0], wsc[0], cs[0], sn[0],
                                    ig[0] if _qs else None,
                                    quant_s8=_qs, tm=_tm,
                                )
                                if r is not None
                            ),
                            mesh=mesh8, in_specs=(P("model"),) * 6,
                            out_specs=(P("model"),) * (2 if qs8_fkvq else 1), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, t_sh_fkvq, 8192), jnp.bfloat16, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8, 8192, 256), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8, 1, 256), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8 * t_sh_fkvq, 128), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8 * t_sh_fkvq, 128), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1, 8192), jnp.bfloat16, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    exp_fkvq_nm = (
                        "pallas_sp_kv_local_bf16_fkvq_s8str128_rpal"
                        if qs8_fkvq
                        else "pallas_sp_kv_local_bf16_zc_rpal"
                    )
                    self.assertIn(exp_fkvq_nm, low_fkvq.as_text("stablehlo"))
                    self.assertGreater(low_fkvq.compile().memory_analysis().generated_code_size_in_bytes, 0)

            low_qg1 = jax.jit(
                jax.shard_map(
                    lambda ag, gn, w, wsc, cs, sn: tuple(
                        r[None]
                        for r in kernel_a1.pallas_a1_qg_1way_fkv_zc(
                            ag[0], gn[0], w[0], wsc[0], cs[0], sn[0], None,
                            tp_deg=8, t_shard=256, row_off=0, h_q_local=16, mode="all",
                        )[0]
                    ),
                    mesh=mesh8, in_specs=(P("model"),) * 6,
                    out_specs=(P("model"),) * 2, check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((8, 8 * 256, 8192 + 128), jnp.int8, sharding=sh8),
                jax.ShapeDtypeStruct((8, 1, 8192), jnp.bfloat16, sharding=sh8),
                jax.ShapeDtypeStruct((8, 8192, 2048), jnp.float8_e4m3fn, sharding=sh8),
                jax.ShapeDtypeStruct((8, 1, 2048), jnp.float32, sharding=sh8),
                jax.ShapeDtypeStruct((8, 8 * 256, 128), jnp.float32, sharding=sh8),
                jax.ShapeDtypeStruct((8, 8 * 256, 128), jnp.float32, sharding=sh8),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_a1_zc_s8str128_all_off0_h256_tm256", low_qg1.as_text("stablehlo"))
            self.assertGreater(low_qg1.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 5. CPU Interpret (bitcast-safe interpret=True for rpa_layout=True + detect_races=True for non-bitcast)
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pc = pl.pallas_call
        try:
            def _interp_true(*args, **kwargs):
                kwargs["interpret"] = True
                return orig_pc(*args, **kwargs)

            def _interp_race(*args, **kwargs):
                kwargs["interpret"] = interp_race
                return orig_pc(*args, **kwargs)

            rng = np.random.default_rng(4107)
            mesh1 = Mesh(np.array([jax.devices("cpu")[0]]), ("model",))

            # fkvq: rpa_layout=True (interpret=True for ref.bitcast) + rpa_layout=False (detect_races=True)
            x_bf = jnp.asarray((rng.standard_normal((128, 256)) * 0.45), dtype=jnp.bfloat16)
            w_kv = jnp.asarray((rng.standard_normal((1, 256, 256)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
            w_kv_sc = jnp.ones((1, 1, 256), dtype=jnp.float32) * 0.05
            ang = rng.uniform(0.0, 3.14159, size=(128, 128)).astype(np.float32)
            cs1, sn1 = jnp.cos(ang), jnp.sin(ang)
            ig1 = jnp.ones((1, 256), dtype=jnp.bfloat16) * 0.8
            pl.pallas_call = _interp_true
            kv_got, s8_got = jax.shard_map(
                lambda a, b, c_, d, e, f_: kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                    a, b, c_, d, e, f_, quant_s8=True, tm=128
                ),
                mesh=mesh1, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
            )(x_bf, w_kv, w_kv_sc, cs1, sn1, ig1)
            kv_ref = kernel_a1.pallas_sp_kv_local_bf16_rpal(
                x_bf, w_kv, w_kv_sc, cs1, sn1, h_kv_local=2, rpa_layout=True
            )
            self.assertEqual(int(jnp.sum(kv_got.view(jnp.uint8) != kv_ref[:, :, None].view(jnp.uint8))), 0)
            self.assertEqual(s8_got.shape, (128, 256 + 128))

            pl.pallas_call = _interp_race
            kv_nr, s8_nr = jax.shard_map(
                lambda a, b, c_, d, e, f_: kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                    a, b, c_, d, e, f_, quant_s8=True, rpa_layout=False, tm=128
                ),
                mesh=mesh1, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
            )(x_bf, w_kv, w_kv_sc, cs1, sn1, ig1)
            self.assertEqual(int(jnp.sum(s8_nr.view(jnp.uint8) != s8_got.view(jnp.uint8))), 0)
            kv_nr_ref = kernel_a1.pallas_sp_kv_local_bf16_rpal(
                x_bf, w_kv, w_kv_sc, cs1, sn1, h_kv_local=2, rpa_layout=False
            )
            self.assertEqual(int(jnp.sum(kv_nr.view(jnp.uint8) != kv_nr_ref.view(jnp.uint8))), 0)

            # qg_1way_fkv_zc u32_vpu parity: rpa_layout=True (interpret=True) vs rpa_layout=False (detect_races=True)
            x_f8 = jnp.asarray((rng.standard_normal((128, 256)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wqg = jnp.asarray((rng.standard_normal((256, 512)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wqg_sc = jnp.ones((1, 512), dtype=jnp.float32) * 0.05
            pl.pallas_call = _interp_true
            q_rpa, g_rpa = jax.shard_map(
                lambda xf_, wq_, wqs_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                    xf_, None, wq_, wqs_, cs_, sn_, None,
                    s8_packed=False, tp_deg=1, t_shard=128, row_off=0,
                    h_q_local=4, rpa_layout=True, mode="all", tm=128,
                )[0],
                mesh=mesh1, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
            )(x_f8, wqg, wqg_sc, cs1, sn1)
            pl.pallas_call = _interp_race
            q_plain, g_plain = jax.shard_map(
                lambda xf_, wq_, wqs_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                    xf_, None, wq_, wqs_, cs_, sn_, None,
                    s8_packed=False, tp_deg=1, t_shard=128, row_off=0,
                    h_q_local=4, rpa_layout=False, mode="all", tm=128,
                )[0],
                mesh=mesh1, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
            )(x_f8, wqg, wqg_sc, cs1, sn1)
            self.assertEqual(int(jnp.sum(g_rpa.view(jnp.uint16) != g_plain.view(jnp.uint16))), 0)
            # Reconstruct expected 5D RPA layout from q_plain [128, 256] (4 heads x 64)
            q_h = q_plain.reshape(128, 2, 2, 64)
            q_exp_0 = jnp.concatenate([q_h[:, 0:1, :, :], q_h[:, 0:1, :, :] * jnp.bfloat16(0.0)], axis=3)
            q_exp_1 = jnp.concatenate([q_h[:, 1:2, :, :] * jnp.bfloat16(0.0), q_h[:, 1:2, :, :]], axis=3)
            q_exp = jnp.concatenate([q_exp_0, q_exp_1], axis=1)
            self.assertEqual(int(jnp.sum(q_rpa.view(jnp.uint16) != q_exp.view(jnp.uint16))), 0)

            # ulysses_local_gate bn=2048 vs bn=1024 parity (detect_races=True)
            xg = jnp.asarray((rng.standard_normal((128, 256)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wg = jnp.asarray((rng.standard_normal((256, 4096)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wgs = jnp.ones((1, 4096), dtype=jnp.float32) * 0.05
            g_1k = kernel_a1.pallas_ulysses_local_gate(xg, wg, wgs, bn=1024, tm=128)
            g_2k = kernel_a1.pallas_ulysses_local_gate(xg, wg, wgs, bn=2048, tm=128)
            self.assertEqual(int(jnp.sum(g_1k.view(jnp.uint16) != g_2k.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w42_a1_w8_v1_fp8_1way_fkvq_a2a_and_l61kv(self):
        """Verify w8 Wave-14..18 v1 FP8 tm=512 (BF16 tm=256 guard), 1way h384 tm192+u32, qg1way st1024, async_a2a, pack, and l61_kv_only."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. v1 pallas_qkvg_qk_rope_kv: FP8 tm=512 vs BF16 tm=256 guard (#16701)
            for tp, mesh, sh, h_q, h_kv, t_len, is_f8, exp_tm in (
                (16, mesh16, sh16, 8, 1, 4096, True, 512),
                (16, mesh16, sh16, 8, 1, 4096, False, 256),
                (8, mesh8, sh8, 16, 2, 4096, True, 256),
                (8, mesh8, sh8, 16, 2, 8192, True, 512),
                (8, mesh8, sh8, 16, 2, 4096, False, 256),
            ):
                with self.subTest(v1_aot=(tp, t_len, is_f8)):
                    n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                    x_dt = jnp.float8_e4m3fn if is_f8 else jnp.bfloat16
                    seen_tm = []
                    _orig_pc_v1 = pl.pallas_call
                    def _spy_pc_v1(*a, **kw):
                        in_sp = kw.get("in_specs") or (a[2] if len(a) > 2 else None)
                        if in_sp:
                            seen_tm.append(in_sp[0].block_shape[0])
                        return _orig_pc_v1(*a, **kw)
                    pl.pallas_call = _spy_pc_v1
                    try:
                        low = jax.jit(
                            jax.shard_map(
                                lambda x, w, ws, cs, sn, xs, _hq=h_q, _hkv=h_kv, _f8=is_f8: tuple(
                                    r[None]
                                    for r in kernel_a1.pallas_qkvg_qk_rope_kv(
                                        x[0], w[0], ws[0], cs[0], sn[0],
                                        h_q_local=_hq, h_kv_local=_hkv,
                                        x_scale_128=(xs[0] if _f8 else None),
                                    )
                                ),
                                mesh=mesh, in_specs=(P("model"),) * 6,
                                out_specs=(P("model"),) * 3, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((tp, t_len, 8192), x_dt, sharding=sh),
                            jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                            jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                            jax.ShapeDtypeStruct((tp, t_len, 128), jnp.float32, sharding=sh),
                            jax.ShapeDtypeStruct((tp, t_len, 128), jnp.float32, sharding=sh),
                            jax.ShapeDtypeStruct((tp, t_len, 128), jnp.float32, sharding=sh),
                        ).lower(lowering_platforms=("tpu",))
                    finally:
                        pl.pallas_call = _orig_pc_v1
                    self.assertEqual(seen_tm, [exp_tm])
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. chunk_1way (s8_packed h384 tm384_sm192 + non-outspec h640/h1024) & qg_1way_fkv_zc (tm512/tm384)
            for tp, mesh, sh, h_q, h_kv, h_sub, is_s8, exp_tag in (
                (16, mesh16, sh16, 8, 1, 384, True, "pallas_a1_1way_all_off0_h384_tm384_sm192_rpal"),
                (8, mesh8, sh8, 16, 2, 384, True, "pallas_a1_1way_all_off0_h384_tm384_sm192_rpal"),
                (8, mesh8, sh8, 16, 2, 640, False, "pallas_a1_1way_all_off0_h640_tm640_sm128_rpal"),
                (16, mesh16, sh16, 8, 1, 1024, False, "pallas_a1_1way_all_off0_h1024_tm1024_sm256_rpal"),
            ):
                with self.subTest(c1w_aot=(tp, h_sub, is_s8)):
                    n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                    x_c = 8192 + 128 if is_s8 else 8192
                    x_dt = jnp.int8 if is_s8 else jnp.float8_e4m3fn
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hs=h_sub, _hq=h_q, _hkv=h_kv: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_chunk_1way(
                                    x[0], w[0], ws[0], cs[0], sn[0], None,
                                    t_shard=_hs, row_off=0,
                                    h_q_local=_hq, h_kv_local=_hkv,
                                    rpa_layout=True, mode="all",
                                )[:3]
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, tp, h_sub, x_c), x_dt, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, h_sub, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, h_sub, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for tp, mesh, sh, h_q, mode_arg, s8p, h_sub, exp_tag in (
                (16, mesh16, sh16, 8, "all", True, 512, "pallas_a1_zc_s8str128_all_off0_h512_tm512"),
                (16, mesh16, sh16, 8, "remote", True, 384, "pallas_a1_zc_s8str128_remote_off384_h384_tm384"),
                (8, mesh8, sh8, 16, "local", True, 512, "pallas_a1_zc_s8str128_local_off0_h512_tm512"),
                (8, mesh8, sh8, 16, "remote", False, 512, "pallas_a1_zc_fp8_remote_off512_h512_tm512"),
            ):
                with self.subTest(qg1_aot=(tp, mode_arg, s8p, h_sub)):
                    t_sh = 2 * h_sub if mode_arg == "remote" else h_sub
                    r_off = h_sub if mode_arg == "remote" else 0
                    ag_rows = h_sub if mode_arg == "local" else tp * h_sub
                    in_c = 8192 + 128 if s8p else 8192
                    in_dt = jnp.int8 if s8p else jnp.float8_e4m3fn
                    q_dim = h_q * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda ag, gn, w, ws, cs, sn, _tp=tp, _tsh=t_sh, _roff=r_off, _hq=h_q, _m=mode_arg, _s8=s8p: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                    ag[0], gn[0] if _s8 else None, w[0], ws[0], cs[0], sn[0], None,
                                    s8_packed=_s8, tp_deg=_tp, t_shard=_tsh, row_off=_roff,
                                    h_q_local=_hq, mode=_m,
                                )[0]
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 6,
                            out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ag_rows, in_c), in_dt, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, 8192), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, 2 * q_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, 2 * q_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp * t_sh, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp * t_sh, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. async_a2a FP8 Q + l61_kv_only (incl. c4608 untouched guard) + pack_{kv,qkv} AOT
            for tp, mesh, sh, h_q, h_kv, ck, exp_tag in (
                (16, mesh16, sh16, 8, 1, 2560, "pallas_a1_ulysses_qkvg_async_a2a_c2560_q512_kv128_tb2560_ns4"),
                (16, mesh16, sh16, 8, 1, 5120, "pallas_a1_ulysses_qkvg_async_a2a_c5120_q512_kv128_tb1280_ns8"),
                (16, mesh16, sh16, 8, 1, 9216, "pallas_a1_ulysses_qkvg_async_a2a_c9216_q512_kv128_tb1536_ns8"),
                (8, mesh8, sh8, 16, 2, 1920, "pallas_a1_ulysses_qkvg_async_a2a_c1920_q1024_kv256_tb640_ns8"),
                (8, mesh8, sh8, 16, 2, 6400, "pallas_a1_ulysses_qkvg_async_a2a_c6400_q1024_kv256_tb1280_ns4"),
                (8, mesh8, sh8, 16, 2, 7680, "pallas_a1_ulysses_qkvg_async_a2a_c7680_q1024_kv256_tb1536_ns4"),
            ):
                with self.subTest(a2a_aot=(tp, ck)):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    n_dim = tp * h_q * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv,
                                    q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=0.18033688, tp_axis="model",
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for tp, mesh, sh, h_q, h_kv, ck, has_rope, exp_tag in (
                (16, mesh16, sh16, 8, 1, 9216, True, "pallas_a1_l61_kv_only_c9216_kv128_tb3072_ns4"),
                (16, mesh16, sh16, 8, 1, 10240, True, "pallas_a1_l61_kv_only_c10240_kv128_tb2560_ns8"),
                (8, mesh8, sh8, 16, 2, 4096, False, "pallas_a1_l61_kv_only_c4096_kv256_tb1024_ns8_nope"),
                (8, mesh8, sh8, 16, 2, 4608, True, "pallas_a1_l61_kv_only_c4608_kv256_tb1536_ns16"),
                (8, mesh8, sh8, 16, 2, 6400, True, "pallas_a1_l61_kv_only_c6400_kv256_tb1280_ns8"),
            ):
                with self.subTest(l61kv_aot=(tp, ck, has_rope)):
                    kv_c = 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hq=h_q, _hkv=h_kv, _hr=has_rope: kernel_a1.pallas_a1_l61_kv_only(
                                x[0], w[0], ws[0], cs[0] if _hr else None, sn[0] if _hr else None,
                                h_q_local=_hq, h_kv_local=_hkv, has_rope=_hr, tp_axis="model",
                            )[None],
                            mesh=mesh, in_specs=(P("model"),) * 5,
                            out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, kv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, kv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            low_pkv = jax.jit(
                jax.shard_map(
                    lambda kv: kernel_a1.pallas_pack_ulysses_kv_for_rpa(kv[0], h_kv_local=1, tm=1024)[None],
                    mesh=mesh16, in_specs=P("model"), out_specs=P("model"), check_vma=False,
                )
            ).trace(jax.ShapeDtypeStruct((16, 16384, 128), jnp.float8_e4m3fn, sharding=sh16)).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_pack_ulysses_kv_rpa_c16384_kv128_tm8192", low_pkv.as_text("stablehlo"))
            self.assertGreater(low_pkv.compile().memory_analysis().generated_code_size_in_bytes, 0)

            low_pqkv = jax.jit(
                jax.shard_map(
                    lambda q, kv: tuple(r[None] for r in kernel_a1.pallas_pack_ulysses_qkv_for_rpa(q[0], kv[0], h_q_local=8, h_kv_local=1, tm=512)),
                    mesh=mesh16, in_specs=(P("model"), P("model")), out_specs=(P("model"), P("model")), check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((16, 20480, 512), jnp.bfloat16, sharding=sh16),
                jax.ShapeDtypeStruct((16, 20480, 128), jnp.float8_e4m3fn, sharding=sh16),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_pack_ulysses_rpa_c20480_q512_kv128_tm4096", low_pqkv.as_text("stablehlo"))
            self.assertGreater(low_pqkv.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for ck, exp_tag in (
                (3072, "pallas_a1_ulysses_qkv_c3072_q1024_kv256_tb1536_tm128"),
                (4096, "pallas_a1_ulysses_qkv_c4096_q1024_kv256_tb1024_tm128"),
            ):
                with self.subTest(qloc_tp8_aot=ck):
                    low_qloc = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x[0], w[0], ws[0], cs[0], sn[0],
                                    h_q_local=16, h_kv_local=2,
                                    q_out_dtype=jnp.float8_e4m3fn, q_exp_scale=0.18033688,
                                )
                            ),
                            mesh=mesh8, in_specs=(P("model"),) * 5,
                            out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, ck, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8, 8192, 1280), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8, 1, 1280), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, ck, 128), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, ck, 128), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low_qloc.as_text("stablehlo"))
                    self.assertGreater(low_qloc.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 4. Race-detected CPU interpret (0-ULP) parity for w8 kernels
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        orig_pc = pl.pallas_call
        try:
            def _interp_race(*args, **kwargs):
                kwargs["interpret"] = interp_race
                return orig_pc(*args, **kwargs)

            def _interp_true(*args, **kwargs):
                kwargs["interpret"] = True
                return orig_pc(*args, **kwargs)

            rng = np.random.default_rng(4208)
            mesh1 = Mesh(np.array([jax.devices("cpu")[0]]), ("model",))

            # quant_chunk0_s8_unsliced s_step=256 vs reference
            pl.pallas_call = _interp_race
            xb = jnp.asarray(rng.standard_normal((128, 512)) * 1.1, dtype=jnp.bfloat16)
            ig = jnp.ones((1, 512), dtype=jnp.bfloat16) * 0.8
            s8_fast = kernel_a1.pallas_quant_chunk0_s8_unsliced(xb, ig, c0_rows=128)
            s8_ref = kernel_a1.pallas_quant_chunk0_s8_unsliced(xb, ig, c0_rows=128, vmem_limit_mb=8)
            self.assertEqual(int(jnp.sum(s8_fast.view(jnp.uint8) != s8_ref.view(jnp.uint8))), 0)

            # v1 qkvg FP8 tm=512 vs tm=256 + BF16 tm=256 (detect_races=True)
            ang5 = rng.uniform(0.0, 3.14159, size=(512, 128)).astype(np.float32)
            cs5, sn5 = jnp.cos(ang5), jnp.sin(ang5)
            wv1 = jnp.asarray((rng.standard_normal((256, 1280)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wsv1 = jnp.ones((1, 1280), dtype=jnp.float32) * 0.05
            xf8 = jnp.asarray((rng.standard_normal((512, 256)) * 0.45), dtype=jnp.float8_e4m3fn)
            xsf8 = jnp.ones((512, 128), dtype=jnp.float32) * 0.1
            q_256, g_256, kv_256 = kernel_a1.pallas_qkvg_qk_rope_kv(
                xf8, wv1, wsv1, cs5, sn5, h_q_local=8, h_kv_local=1, x_scale_128=xsf8, tm=256, vmem_limit_mb=58
            )
            q_512, g_512, kv_512 = kernel_a1.pallas_qkvg_qk_rope_kv(
                xf8, wv1, wsv1, cs5, sn5, h_q_local=8, h_kv_local=1, x_scale_128=xsf8, tm=512, vmem_limit_mb=58
            )
            self.assertEqual(int(jnp.sum(q_256.view(jnp.uint16) != q_512.view(jnp.uint16))), 0)
            self.assertEqual(int(jnp.sum(g_256.view(jnp.uint16) != g_512.view(jnp.uint16))), 0)
            self.assertEqual(int(jnp.sum(kv_256.view(jnp.uint8) != kv_512.view(jnp.uint8))), 0)

            # fkvq s_step=512 parity (interpret=True for bitcast)
            pl.pallas_call = _interp_true
            wkv = jnp.asarray((rng.standard_normal((1, 512, 256)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wsc = jnp.ones((1, 1, 256), dtype=jnp.float32) * 0.05
            ang1 = rng.uniform(0.0, 3.14159, size=(128, 128)).astype(np.float32)
            cs1, sn1 = jnp.cos(ang1), jnp.sin(ang1)
            k0, s0 = jax.shard_map(
                lambda a, b, c_, d, e, f_: kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                    a, b, c_, d, e, f_, quant_s8=True, strided_128=True, tm=128
                ),
                mesh=mesh1, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
            )(xb, wkv, wsc, cs1, sn1, ig)
            k1, s1 = jax.shard_map(
                lambda a, b, c_, d, e, f_: kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                    a, b, c_, d, e, f_, quant_s8=True, strided_128=True, tm=128, vmem_limit_mb=16
                ),
                mesh=mesh1, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
            )(xb, wkv, wsc, cs1, sn1, ig)
            self.assertEqual(int(jnp.sum(k0.view(jnp.uint8) != k1.view(jnp.uint8))), 0)
            self.assertEqual(int(jnp.sum(s0.view(jnp.uint8) != s1.view(jnp.uint8))), 0)

            # chunk_1way s8_packed tm=192 + u32 parity (interpret=True for bitcast)
            xs8_b = jnp.asarray(rng.integers(-64, 64, size=(1, 384, 256)), dtype=jnp.int8)
            xs8_s = jax.lax.bitcast_convert_type(jnp.ones((1, 384, 128), dtype=jnp.float8_e4m3fn) * 0.5, jnp.int8)
            xs8 = jnp.concatenate([xs8_b, xs8_s], axis=2)
            wc1 = jnp.asarray((rng.standard_normal((256, 1280)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wsc1 = jnp.ones((1, 1280), dtype=jnp.float32) * 0.05
            ang3 = rng.uniform(0.0, 3.14159, size=(1, 384, 128)).astype(np.float32)
            cs3, sn3 = jnp.cos(ang3), jnp.sin(ang3)
            q_s8, g_s8, kv_s8 = jax.shard_map(
                lambda x, w, ws, c_, s_: kernel_a1.pallas_a1_chunk_1way(
                    x, w, ws, c_, s_, None, t_shard=384, row_off=0,
                    h_q_local=8, h_kv_local=1, rpa_layout=True, mode="all",
                ),
                mesh=mesh1, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
            )(xs8, wc1, wsc1, cs3, sn3)
            q_ref_s8, g_ref_s8, kv_ref_s8 = jax.shard_map(
                lambda x, w, ws, c_, s_: kernel_a1.pallas_a1_chunk_1way(
                    x, w, ws, c_, s_, None, t_shard=384, row_off=0,
                    h_q_local=8, h_kv_local=1, rpa_layout=True, mode="all", vmem_limit_mb=58,
                ),
                mesh=mesh1, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
            )(xs8, wc1, wsc1, cs3, sn3)
            self.assertEqual(int(jnp.sum(q_s8.view(jnp.uint16) != q_ref_s8.view(jnp.uint16))), 0)
            self.assertEqual(int(jnp.sum(g_s8.view(jnp.uint16) != g_ref_s8.view(jnp.uint16))), 0)
            self.assertEqual(int(jnp.sum(kv_s8.view(jnp.uint8) != kv_ref_s8.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w43_a1_w9_ulysses_gate_qloc_a2a_l61kv_1way_v1(self):
        """Verify w9 Wave-23..26d schedules across ul_gate, qloc, async_a2a, l61_kv_only, 1way/qg1way, fkvq, and v1 FP8 (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. ulysses_local_gate (Wave-23..26d: 5760/9600/11520/13440/17280/19200)
            for tp, mesh, sh, n_dim, ck, exp_tb, exp_bn in (
                (16, mesh16, sh16, 4096, 5760, 640, 1024),
                (16, mesh16, sh16, 4096, 13440, 640, 4096),
                (16, mesh16, sh16, 4096, 17280, 640, 4096),
                (16, mesh16, sh16, 4096, 19200, 768, 4096),
                (8, mesh8, sh8, 8192, 5760, 640, 2048),
                (8, mesh8, sh8, 8192, 11520, 768, 2048),
                (8, mesh8, sh8, 8192, 19200, 768, 4096),
            ):
                with self.subTest(ul_gate=(tp, ck)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws: kernel_a1.pallas_ulysses_local_gate(x[0], w[0], ws[0])[None],
                            mesh=mesh, in_specs=(P("model"),) * 3, out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(f"_tb{exp_tb}_bn{exp_bn}", low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. ulysses_qkv_local (TP=16 c11520/20480, TP=8 c11520/15360)
            for tp, mesh, sh, h_q, h_kv, ck, is_f8 in (
                (16, mesh16, sh16, 8, 1, 11520, True),
                (16, mesh16, sh16, 8, 1, 20480, True),
                (16, mesh16, sh16, 8, 1, 20480, False),
                (8, mesh8, sh8, 16, 2, 11520, True),
                (8, mesh8, sh8, 16, 2, 15360, True),
            ):
                with self.subTest(qloc=(tp, ck, is_f8)):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    q_dt = jnp.float8_e4m3fn if is_f8 else jnp.bfloat16
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x[0], w[0], ws[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt, q_exp_scale=0.18033688,
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. async_a2a FP8 Q TP=16 (11520/14336/15360 + 3840 NoPE) & l61_kv_only (11520/15360; c4608 untouched)
            for ck, has_rope in ((11520, True), (14336, True), (15360, True), (3840, False)):
                with self.subTest(a2a_tp16=(ck, has_rope)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, wg, wgs, cs, sn, _hr=has_rope: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0],
                                    cs[0] if _hr else None, sn[0] if _hr else None,
                                    h_q_local=8, h_kv_local=1, q_out_dtype=jnp.float8_e4m3fn,
                                    q_exp_scale=0.18033688, has_rope=_hr, tp_axis="model",
                                )
                            ),
                            mesh=mesh16, in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, ck, 8192), jnp.float8_e4m3fn, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 16, 8192, 640), jnp.float8_e4m3fn, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 16, 1, 640), jnp.float32, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn, sharding=sh16),
                        jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32, sharding=sh16),
                        jax.ShapeDtypeStruct((16, ck, 128), jnp.float32, sharding=sh16),
                        jax.ShapeDtypeStruct((16, ck, 128), jnp.float32, sharding=sh16),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for tp, mesh, sh, h_q, h_kv, ck in (
                (16, mesh16, sh16, 8, 1, 11520),
                (16, mesh16, sh16, 8, 1, 15360),
                (8, mesh8, sh8, 16, 2, 11520),
                (8, mesh8, sh8, 16, 2, 18432),
            ):
                with self.subTest(l61kv=(tp, ck)):
                    kv_c = 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hq=h_q, _hkv=h_kv: kernel_a1.pallas_a1_l61_kv_only(
                                x[0], w[0], ws[0], cs[0], sn[0], h_q_local=_hq, h_kv_local=_hkv, tp_axis="model"
                            )[None],
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, kv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, kv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 4. chunk_1way remote h896 tm224+u32 (TP=8/16), v1 FP8 bk4096 + t3840 tm384 (BF16 tm=256 untouched)
            for tp, mesh, sh, h_q, h_kv in (
                (16, mesh16, sh16, 8, 1),
                (8, mesh8, sh8, 16, 2),
            ):
                with self.subTest(c1w_rem_h896=tp):
                    n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hq=h_q, _hkv=h_kv: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_chunk_1way(
                                    x[0], w[0], ws[0], cs[0], sn[0], None,
                                    t_shard=1792, row_off=896, h_q_local=_hq, h_kv_local=_hkv,
                                    rpa_layout=True, mode="remote",
                                )[:3]
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, tp, 896, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 896, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 896, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn("_tm448_sm224_", low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for tp, mesh, sh, h_q, h_kv, t_len, is_f8, exp_tm in (
                (16, mesh16, sh16, 8, 1, 3840, True, 384),
                (16, mesh16, sh16, 8, 1, 12288, True, 512),
                (8, mesh8, sh8, 16, 2, 12288, True, 512),
                (16, mesh16, sh16, 8, 1, 4096, False, 256),
            ):
                with self.subTest(v1_w9=(tp, t_len, is_f8)):
                    n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                    x_dt = jnp.float8_e4m3fn if is_f8 else jnp.bfloat16
                    seen_tm = []
                    _orig_pc_v1 = pl.pallas_call
                    def _spy_pc_v1(*a, **kw):
                        in_sp = kw.get("in_specs") or (a[2] if len(a) > 2 else None)
                        if in_sp:
                            seen_tm.append(in_sp[0].block_shape[0])
                        return _orig_pc_v1(*a, **kw)
                    pl.pallas_call = _spy_pc_v1
                    try:
                        low = jax.jit(
                            jax.shard_map(
                                lambda x, w, ws, cs, sn, xs, _hq=h_q, _hkv=h_kv, _f8=is_f8: tuple(
                                    r[None]
                                    for r in kernel_a1.pallas_qkvg_qk_rope_kv(
                                        x[0], w[0], ws[0], cs[0], sn[0],
                                        h_q_local=_hq, h_kv_local=_hkv, x_scale_128=(xs[0] if _f8 else None),
                                    )
                                ),
                                mesh=mesh, in_specs=(P("model"),) * 6, out_specs=(P("model"),) * 3, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((tp, t_len, 8192), x_dt, sharding=sh),
                            jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                            jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                            jax.ShapeDtypeStruct((tp, t_len, 128), jnp.float32, sharding=sh),
                            jax.ShapeDtypeStruct((tp, t_len, 128), jnp.float32, sharding=sh),
                            jax.ShapeDtypeStruct((tp, t_len, 128), jnp.float32, sharding=sh),
                        ).lower(lowering_platforms=("tpu",))
                    finally:
                        pl.pallas_call = _orig_pc_v1
                    self.assertEqual(seen_tm, [exp_tm])
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 5. CPU Interpret 0-ULP parity (detect_races=True) on ul_gate + v1 FP8 bk4096
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20264301)
        try:
            pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
            xg = jnp.asarray((rng.standard_normal((1920, 256)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wg = jnp.asarray((rng.standard_normal((256, 512)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wgs = jnp.ones((1, 512), dtype=jnp.float32) * 0.05
            g_def = kernel_a1.pallas_ulysses_local_gate(xg, wg, wgs)
            g_ref = kernel_a1.pallas_ulysses_local_gate(xg, wg, wgs, vmem_limit_mb=46)
            self.assertEqual(int(jnp.sum(g_def.view(jnp.uint16) != g_ref.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w44_a1_w17_prime_and_zc_slice(self):
        """Verify w17 prime-factor 128*prime rescue and chunk_1way_zc row_off-decoupled AOT + 0-ULP."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. chunk_1way_zc row_off-decoupled AOT (including skip_pad_tokens)
            for h_sub, t_shard, row_off, has_skip, exp_name in (
                (192, 1024, 640, False, "pallas_a1_1way_zc_off640_h192_tm192"),
                (256, 1024, 384, False, "pallas_a1_1way_zc_off384_h256_tm256_sm128"),
                (384, 1024, 0, True, "pallas_a1_1way_zc_off0_h384_tm384_sm192_skip"),
                (640, 1024, 384, False, "pallas_a1_1way_zc_off384_h640_tm640_sm160"),
            ):
                with self.subTest(zc_w17=(h_sub, t_shard, row_off, has_skip)):
                    n_dim = 2 * 1024 + 256
                    if has_skip:
                        low = jax.jit(
                            jax.shard_map(
                                lambda ag, w, wsc, cs, sn, vt, _hs=h_sub, _ts=t_shard, _ro=row_off: tuple(
                                    r[None]
                                    for r in kernel_a1.pallas_a1_chunk_1way_zc(
                                        ag[0], w[0], wsc[0], cs[0], sn[0], None,
                                        valid_tokens_1d=vt[0], tp_deg=8, t_shard=_ts,
                                        row_off=_ro, h_q_local=16, h_kv_local=2,
                                    )
                                ),
                                mesh=mesh8, in_specs=(P("model"),) * 6,
                                out_specs=(P("model"),) * 3, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((8, 8 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 1, n_dim), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8 * t_shard, 128), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8 * t_shard, 128), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 1), jnp.int32, sharding=sh8),
                        ).lower(lowering_platforms=("tpu",))
                    else:
                        low = jax.jit(
                            jax.shard_map(
                                lambda ag, w, wsc, cs, sn, _hs=h_sub, _ts=t_shard, _ro=row_off: tuple(
                                    r[None]
                                    for r in kernel_a1.pallas_a1_chunk_1way_zc(
                                        ag[0], w[0], wsc[0], cs[0], sn[0], None,
                                        tp_deg=8, t_shard=_ts, row_off=_ro,
                                        h_q_local=16, h_kv_local=2,
                                    )
                                ),
                                mesh=mesh8, in_specs=(P("model"),) * 5,
                                out_specs=(P("model"),) * 3, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((8, 8 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 1, n_dim), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8 * t_shard, 128), jnp.float32, sharding=sh8),
                            jax.ShapeDtypeStruct((8, 8 * t_shard, 128), jnp.float32, sharding=sh8),
                        ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_name, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. Prime-factor async_a2a / qloc / l61_kv_only / ul_gate AOT (TP=16 and TP=8)
            for tp, mesh, sh, h_q, h_kv, ck, q_dt, exp_sub in (
                (16, mesh16, sh16, 8, 1, 2176, jnp.float8_e4m3fn, "c2176_q512_kv128_tb2176_ns4"),
                (16, mesh16, sh16, 8, 1, 2944, jnp.float8_e4m3fn, "c2944_q512_kv128_tb2944_ns4"),
                (16, mesh16, sh16, 8, 1, 3968, jnp.float8_e4m3fn, "c4096_q512_kv128_tb2048"),
                (16, mesh16, sh16, 8, 1, 4736, jnp.float8_e4m3fn, "c4992_q512_kv128_tb1664"),
                (16, mesh16, sh16, 8, 1, 3968, jnp.bfloat16, "c4096_q512_kv128_tb1024"),
                (8, mesh8, sh8, 16, 2, 2176, jnp.float8_e4m3fn, "c2304_q1024_kv256_tb1152"),
                (8, mesh8, sh8, 16, 2, 5248, jnp.float8_e4m3fn, "c5632_q1024_kv256_tb1408"),
                (8, mesh8, sh8, 16, 2, 3968, jnp.bfloat16, "c4096_q1024_kv256_tb512"),
            ):
                with self.subTest(a2a_prime=(tp, ck, q_dt)):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    n_dim = tp * h_q * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt,
                                    q_exp_scale=0.18033688, has_rope=True, tp_axis="model",
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_sub, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for tp, mesh, sh, h_q, h_kv, ck, exp_sub in (
                (16, mesh16, sh16, 8, 1, 2176, "tb2176"),
                (16, mesh16, sh16, 8, 1, 5248, "tb1792"),
                (8, mesh8, sh8, 16, 2, 2944, "tb2944"),
                (8, mesh8, sh8, 16, 2, 3968, "c4224_q1024_kv256_tb1408"),
            ):
                with self.subTest(qloc_prime=(tp, ck)):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hq=h_q, _hkv=h_kv: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x[0], w[0], ws[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=jnp.float8_e4m3fn,
                                    q_exp_scale=0.18033688,
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_sub, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for tp, mesh, sh, h_q, h_kv, ck, exp_sub in (
                (16, mesh16, sh16, 8, 1, 3968, "tb3968_ns4"),
                (16, mesh16, sh16, 8, 1, 5248, "c5376_kv128_tb2688_ns4"),
                (8, mesh8, sh8, 16, 2, 4736, "tb4736_ns4"),
            ):
                with self.subTest(l61_prime=(tp, ck)):
                    kv_c = 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hq=h_q, _hkv=h_kv: kernel_a1.pallas_a1_l61_kv_only(
                                x[0], w[0], ws[0], cs[0], sn[0], h_q_local=_hq, h_kv_local=_hkv, tp_axis="model"
                            )[None],
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, kv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, kv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_sub, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for tp, mesh, sh, n_dim, ck, exp_tb in (
                (16, mesh16, sh16, 4096, 3712, 768),
                (8, mesh8, sh8, 8192, 3968, 1024),
            ):
                with self.subTest(ul_gate_prime=(tp, ck)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws: kernel_a1.pallas_ulysses_local_gate(x[0], w[0], ws[0])[None],
                            mesh=mesh, in_specs=(P("model"),) * 3, out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(f"_tb{exp_tb}_", low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 3. CPU Interpret 0-ULP parity for chunk_1way_zc slice_rope (rpa_layout=True + detect_races=True rpa_layout=False)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20264401)
        try:
            ag = jnp.asarray((rng.standard_normal((2 * 192, 256)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn)
            w = jnp.asarray((rng.standard_normal((256, 2304)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
            wsc = jnp.ones((1, 2304), dtype=jnp.float32) * 0.05
            ang = rng.uniform(0.0, 3.14159, size=(2 * 384, 128)).astype(np.float32)
            cs = jnp.cos(ang)
            sn = jnp.sin(ang)
            vt = jnp.asarray([384], dtype=jnp.int32)
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": True})
                q_sl, g_sl, kv_sl = kernel_a1.pallas_a1_chunk_1way_zc(
                    ag, w, wsc, cs, sn, None, valid_tokens_1d=vt, tp_deg=2, t_shard=384, row_off=128, h_q_local=16, h_kv_local=2,
                )
                q_rf, g_rf, kv_rf = kernel_a1.pallas_a1_chunk_1way_zc(
                    ag, w, wsc, cs, sn, None, valid_tokens_1d=vt, tp_deg=2, t_shard=384, row_off=128, h_q_local=16, h_kv_local=2, tm=64,
                )
                self.assertEqual(int(jnp.sum(q_sl[128:320].view(jnp.uint16) != q_rf[128:320].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_sl[128:320].view(jnp.uint16) != g_rf[128:320].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kv_sl[128:320].view(jnp.uint8) != kv_rf[128:320].view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(q_sl[512:704].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_sl[512:704].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kv_sl[512:704].view(jnp.uint8))), 0)

                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                q_sl2, g_sl2, kv_sl2 = kernel_a1.pallas_a1_chunk_1way_zc(
                    ag, w, wsc, cs, sn, None, valid_tokens_1d=vt, tp_deg=2, t_shard=384, row_off=128, h_q_local=16, h_kv_local=2, rpa_layout=False,
                )
                q_rf2, g_rf2, kv_rf2 = kernel_a1.pallas_a1_chunk_1way_zc(
                    ag, w, wsc, cs, sn, None, valid_tokens_1d=vt, tp_deg=2, t_shard=384, row_off=128, h_q_local=16, h_kv_local=2, rpa_layout=False, tm=64,
                )
                self.assertEqual(int(jnp.sum(q_sl2[128:320].view(jnp.uint16) != q_rf2[128:320].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_sl2[128:320].view(jnp.uint16) != g_rf2[128:320].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kv_sl2[128:320].view(jnp.uint8) != kv_rf2[128:320].view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(q_sl2[512:704].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_sl2[512:704].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kv_sl2[512:704].view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w45_a1_w18_l61_qg1_a2a_pack_c1w(self):
        """Verify w18: l61_kv_only c384/640/1920, qg_1way_fkv_zc row_off-decoupled slicing & tm192 u32, async_a2a TP16/TP8 E2E schedules, pack_kv c49152, and chunk_1way h2048."""
        from unittest import mock

        import jax
        from jax import lax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. l61_kv_only single-block 384/640/1920 + c4608 guard
            for tp, mesh, sh, h_q, h_kv, ck, exp_sub in (
                (16, mesh16, sh16, 8, 1, 384, "tb384_ns4"),
                (16, mesh16, sh16, 8, 1, 640, "tb640_ns4"),
                (16, mesh16, sh16, 8, 1, 1920, "tb1920_ns4"),
                (8, mesh8, sh8, 16, 2, 384, "tb384_ns4"),
                (8, mesh8, sh8, 16, 2, 640, "tb640_ns4"),
                (8, mesh8, sh8, 16, 2, 1920, "tb1920_ns4"),
                (8, mesh8, sh8, 16, 2, 4608, "tb1536_ns16"),
            ):
                with self.subTest(l61_w18=(tp, ck)):
                    kv_c = 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hq=h_q, _hkv=h_kv: kernel_a1.pallas_a1_l61_kv_only(
                                x[0], w[0], ws[0], cs[0], sn[0], h_q_local=_hq, h_kv_local=_hkv, tp_axis="model"
                            )[None],
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, kv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, kv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_sub, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. async_a2a TP16 & TP8 E2E schedules + BF16/TP8 guards
            for tp, mesh, sh, h_q, h_kv, ck, q_dt, hr, exp_sub, forbid_ig in (
                (16, mesh16, sh16, 8, 1, 896, jnp.float8_e4m3fn, True, "tb896_ns8_fq8_ig", False),
                (16, mesh16, sh16, 8, 1, 1024, jnp.float8_e4m3fn, False, "tb1024_ns16_fq8_ig_nope", False),
                (16, mesh16, sh16, 8, 1, 256, jnp.bfloat16, True, "tb256_ns16_ig", False),
                (16, mesh16, sh16, 8, 1, 768, jnp.bfloat16, True, "tb768_ns16_wg1", True),
                (8, mesh8, sh8, 16, 2, 128, jnp.float8_e4m3fn, True, "tb128_ns8_fq8_io_ig", False),
                (8, mesh8, sh8, 16, 2, 256, jnp.float8_e4m3fn, True, "tb256_ns8_fq8_ig", False),
                (8, mesh8, sh8, 16, 2, 384, jnp.float8_e4m3fn, True, "tb384_ns8_fq8_io_ig", False),
                (8, mesh8, sh8, 16, 2, 384, jnp.float8_e4m3fn, False, "tb384_ns8_fq8_io_ig_nope", False),
                (8, mesh8, sh8, 16, 2, 1536, jnp.float8_e4m3fn, False, "tb1536_ns6_fq8_io_snq512_sng512_co_gco_wg1_nope", False),
                (8, mesh8, sh8, 16, 2, 512, jnp.float8_e4m3fn, True, "tb512_ns8_fq8_io_snq512_sng512_co_gco_wg1_wq1", True),
            ):
                with self.subTest(a2a_w18=(tp, ck, str(q_dt), hr)):
                    q_sz, kv_c = h_q * 64, 2 * h_kv * 64
                    qkv_c, n_dim = q_sz + kv_c, tp * q_sz
                    q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es, _hr=hr: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0],
                                    cs[0] if _hr else None, sn[0] if _hr else None,
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt, q_exp_scale=_qes,
                                    has_rope=_hr, tp_axis="model",
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = low.as_text("stablehlo")
                    self.assertIn(exp_sub, hlo)
                    if forbid_ig:
                        self.assertNotIn("_ig", hlo)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. pack_ulysses_kv_for_rpa c49152 & chunk_1way h2048
            low_pkv = jax.jit(
                jax.shard_map(
                    lambda kv: kernel_a1.pallas_pack_ulysses_kv_for_rpa(kv[0], h_kv_local=1, tm=1024)[None],
                    mesh=mesh16, in_specs=P("model"), out_specs=P("model"), check_vma=False,
                )
            ).trace(jax.ShapeDtypeStruct((16, 49152, 128), jnp.float8_e4m3fn, sharding=sh16)).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_pack_ulysses_kv_rpa_c49152_kv128_tm8192", low_pkv.as_text("stablehlo"))
            self.assertGreater(low_pkv.compile().memory_analysis().generated_code_size_in_bytes, 0)

            low_c1w = jax.jit(
                jax.shard_map(
                    lambda x, w, ws, cs, sn: tuple(
                        r[None]
                        for r in kernel_a1.pallas_a1_chunk_1way(
                            x[0], w[0], ws[0], cs[0], sn[0], None,
                            t_shard=2048, row_off=0, h_q_local=8, h_kv_local=1, rpa_layout=True, mode="all", tm=256,
                        )[:3]
                    ),
                    mesh=mesh16, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 3, check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((16, 16, 2048, 8192), jnp.float8_e4m3fn, sharding=sh16),
                jax.ShapeDtypeStruct((16, 8192, 1152), jnp.float8_e4m3fn, sharding=sh16),
                jax.ShapeDtypeStruct((16, 1, 1152), jnp.float32, sharding=sh16),
                jax.ShapeDtypeStruct((16, 16, 2048, 128), jnp.float32, sharding=sh16),
                jax.ShapeDtypeStruct((16, 16, 2048, 128), jnp.float32, sharding=sh16),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_a1_1way_all_off0_h2048_tm2048_sm256_rpal", low_c1w.as_text("stablehlo"))
            self.assertGreater(low_c1w.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 4. qg_1way_fkv_zc row_off-decoupled uneven chunks AOT
            for tp, mesh, sh, h_q, s8p, mode_arg, h_sub, t_sh, r_off, exp_tag in (
                (8, mesh8, sh8, 16, True, "remote", 192, 1024, 640, "pallas_a1_zc_s8str128_remote_off640_h192_tm192"),
                (8, mesh8, sh8, 16, True, "remote", 256, 1024, 192, "pallas_a1_zc_s8str128_remote_off192_h256_tm256"),
                (8, mesh8, sh8, 16, True, "remote", 640, 1024, 384, "pallas_a1_zc_s8str128_remote_off384_h640_tm640_sm160"),
                (8, mesh8, sh8, 16, False, "remote", 192, 1024, 640, "pallas_a1_zc_fp8_remote_off640_h192_tm192"),
                (16, mesh16, sh16, 8, True, "all", 384, 1024, 256, "pallas_a1_zc_s8str128_all_off256_h384_tm384_sm192"),
            ):
                with self.subTest(qg1_w18=(tp, s8p, h_sub, r_off)):
                    in_c = 8192 + 128 if s8p else 8192
                    in_dt = jnp.int8 if s8p else jnp.float8_e4m3fn
                    q_dim = h_q * 64
                    low_qg1 = jax.jit(
                        jax.shard_map(
                            lambda ag, gn, w, ws, cs, sn, _tp=tp, _tsh=t_sh, _roff=r_off, _hq=h_q, _m=mode_arg, _s8=s8p: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                    ag[0], gn[0] if _s8 else None, w[0], ws[0], cs[0], sn[0], None,
                                    s8_packed=_s8, tp_deg=_tp, t_shard=_tsh, row_off=_roff,
                                    h_q_local=_hq, mode=_m,
                                )[0]
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 6, out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, tp * h_sub, in_c), in_dt, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, 8192), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, 2 * q_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, 2 * q_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp * t_sh, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp * t_sh, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low_qg1.as_text("stablehlo"))
                    self.assertGreater(low_qg1.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 5. CPU Interpret 0-ULP parity (qg_1way_fkv_zc slice_rope + tm192 u32 + async_a2a TP16/TP8)
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20264501)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                ag = jnp.asarray((rng.standard_normal((2 * 192, 256)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn)
                w = jnp.asarray((rng.standard_normal((256, 2048)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
                wsc = jnp.ones((1, 2048), dtype=jnp.float32) * 0.05
                ang = rng.uniform(0.0, 3.14159, size=(2 * 384, 128)).astype(np.float32)
                cs, sn = jnp.cos(ang), jnp.sin(ang)
                vt = jnp.asarray([384], dtype=jnp.int32)
                mesh2 = Mesh(np.array(devs[:2]), ("model",))
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": True})
                (q_sl, g_sl) = jax.shard_map(
                    lambda ag_, w_, wsc_, cs_, sn_, vt_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        ag_, None, w_, wsc_, cs_, sn_, None, s8_packed=False, valid_tokens_1d=vt_, tp_deg=2, t_shard=384, row_off=128, h_q_local=16, mode="all",
                    )[0],
                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
                )(ag, w, wsc, cs, sn, vt)
                (q_rf, g_rf) = jax.shard_map(
                    lambda ag_, w_, wsc_, cs_, sn_, vt_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        ag_, None, w_, wsc_, cs_, sn_, None, s8_packed=False, valid_tokens_1d=vt_, tp_deg=2, t_shard=384, row_off=128, h_q_local=16, mode="all", tm=64,
                    )[0],
                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
                )(ag, w, wsc, cs, sn, vt)
                self.assertEqual(int(jnp.sum(q_sl[128:320].view(jnp.uint16) != q_rf[128:320].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_sl[128:320].view(jnp.uint16) != g_rf[128:320].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(q_sl[512:704].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_sl[512:704].view(jnp.uint16))), 0)

                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                (q_sl2, g_sl2) = jax.shard_map(
                    lambda ag_, w_, wsc_, cs_, sn_, vt_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        ag_, None, w_, wsc_, cs_, sn_, None, s8_packed=False, valid_tokens_1d=vt_, tp_deg=2, t_shard=384, row_off=128, h_q_local=16, rpa_layout=False, mode="all",
                    )[0],
                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
                )(ag, w, wsc, cs, sn, vt)
                (q_rf2, g_rf2) = jax.shard_map(
                    lambda ag_, w_, wsc_, cs_, sn_, vt_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        ag_, None, w_, wsc_, cs_, sn_, None, s8_packed=False, valid_tokens_1d=vt_, tp_deg=2, t_shard=384, row_off=128, h_q_local=16, rpa_layout=False, mode="all", tm=64,
                    )[0],
                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
                )(ag, w, wsc, cs, sn, vt)
                self.assertEqual(int(jnp.sum(q_sl2[128:320].view(jnp.uint16) != q_rf2[128:320].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_sl2[128:320].view(jnp.uint16) != g_rf2[128:320].view(jnp.uint16))), 0)

            pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
            for label, tp_deg, c_k, h_q, h_kv, q_dt, has_rope in (
                ("tp16_c256_bf16_ig", 16, 256, 8, 1, jnp.bfloat16, True),
                ("tp8_c128_fp8_ig_io", 8, 128, 16, 2, jnp.float8_e4m3fn, True),
                ("tp8_c256_fp8_ig", 8, 256, 16, 2, jnp.float8_e4m3fn, True),
                ("tp8_c384_fp8_ig_io", 8, 384, 16, 2, jnp.float8_e4m3fn, False),
            ):
                with self.subTest(interp_a2a=label):
                    mesh = Mesh(np.array(devs[:tp_deg]), ("model",))
                    q_size, kv_cols = h_q * 64, 2 * h_kv * 64
                    qkv_cols, n_dim = q_size + kv_cols, tp_deg * q_size
                    dim_k = 128
                    key = jax.random.PRNGKey(4510 + tp_deg * 17 + c_k)
                    k1, k2, k3, k4 = jax.random.split(key, 4)
                    x = (jax.random.normal(k1, (tp_deg * c_k, dim_k), jnp.float32) * 0.4).astype(jnp.float8_e4m3fn)
                    wq = (jax.random.normal(k2, (tp_deg, dim_k, qkv_cols), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wqs = jnp.ones((tp_deg, 1, qkv_cols), jnp.float32) * 0.05
                    wg = (jax.random.normal(k3, (dim_k, n_dim), jnp.float32) * 0.1).astype(jnp.float8_e4m3fn)
                    wgs = jnp.ones((1, n_dim), jnp.float32) * 0.05
                    ang = jax.random.uniform(k4, (tp_deg * c_k, 128), jnp.float32) * 3.14
                    cs, sn = jnp.cos(ang), jnp.sin(ang)
                    in_sp = (P("model", None), P(None, None, None), P(None, None, None), P(None, None), P(None, None), P("model", None), P("model", None))
                    out_sp = (P("model", None, None), P("model", None, None), P("model", None))
                    q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None

                    def _ref(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                        q_l, kv_l = kernel_a1.pallas_a1_ulysses_qkv_local(
                            x_, wq_, wqs_, cs_ if has_rope else None, sn_ if has_rope else None,
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=q_dt, q_exp_scale=q_es, has_rope=has_rope,
                        )
                        return (
                            lax.all_to_all(q_l, "model", split_axis=0, concat_axis=0, tiled=False),
                            lax.all_to_all(kv_l, "model", split_axis=0, concat_axis=0, tiled=False),
                            kernel_a1.pallas_ulysses_local_gate(x_, wg_, wgs_),
                        )

                    def _cand(x_, wq_, wqs_, wg_, wgs_, cs_, sn_):
                        return kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x_, wq_, wqs_, wg_, wgs_, cs_ if has_rope else None, sn_ if has_rope else None,
                            h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=q_dt, q_exp_scale=q_es, has_rope=has_rope, tp_axis="model",
                        )

                    q0, kv0, g0 = jax.shard_map(_ref, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q1, kv1, g1 = jax.shard_map(_cand, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)(x, wq, wqs, wg, wgs, cs, sn)
                    q_view = jnp.uint8 if q_dt == jnp.float8_e4m3fn else jnp.uint16
                    self.assertEqual(int(jnp.sum(q0.view(q_view) != q1.view(q_view))), 0)
                    self.assertEqual(int(jnp.sum(kv0.view(jnp.uint8) != kv1.view(jnp.uint8))), 0)
                    self.assertEqual(float(jnp.max(jnp.abs(g0.astype(jnp.float32) - g1.astype(jnp.float32)))), 0.0)
        finally:
            pl.pallas_call = orig_pc

    def test_w46_a1_w19_qloc_qgfkv_c1w_uneven_aot_and_interpret(self):
        """Verify w19: qkv_local c3072/c768/c384/c256, qg_1way_fkv row_off-decoupled tm<=512+u32, and chunk_1way uneven sm sub-tiling (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. pallas_a1_ulysses_qkv_local AOT contracts
            for tp, mesh, sh, h_q, h_kv, ck, q_dt, exp_sub in (
                (16, mesh16, sh16, 8, 1, 3072, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkv_c3072_q512_kv128_tb3072_tm128_fq8"),
                (16, mesh16, sh16, 8, 1, 3072, jnp.bfloat16, "pallas_a1_ulysses_qkv_c3072_q512_kv128_tb3072_tm128"),
                (16, mesh16, sh16, 8, 1, 768, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkv_c768_q512_kv128_tb768_tm128_sn256_fq8"),
                (16, mesh16, sh16, 8, 1, 384, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkv_c384_q512_kv128_tb384_tm128_sn512_fq8"),
                (16, mesh16, sh16, 8, 1, 256, jnp.bfloat16, "pallas_a1_ulysses_qkv_c256_q512_kv128_tb256_tm128"),
                (8, mesh8, sh8, 16, 2, 384, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkv_c384_q1024_kv256_tb384_tm128_sn256_fq8"),
                (8, mesh8, sh8, 16, 2, 256, jnp.bfloat16, "pallas_a1_ulysses_qkv_c256_q1024_kv256_tb256_tm128"),
            ):
                with self.subTest(qloc_w19=(tp, ck, str(q_dt))):
                    q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x[0], w[0], ws[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt, q_exp_scale=_qes,
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_sub, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. pallas_a1_qg_1way_fkv row_off-decoupled tm<=512 AOT contracts
            for tp, mesh, sh, h_q, s8p, pg128, h_sub, t_sh, r_off, exp_tag in (
                (8, mesh8, sh8, 16, True, False, 384, 1024, 640, "pallas_a1_s8row_remote_off640_h384_tm384_rpal"),
                (8, mesh8, sh8, 16, True, False, 512, 1024, 512, "pallas_a1_s8row_remote_off512_h512_tm512_rpal"),
                (8, mesh8, sh8, 16, True, True, 512, 1024, 512, "pallas_a1_s8grp128_remote_off512_h512_tm256_rpal"),
                (16, mesh16, sh16, 8, False, False, 512, 1024, 512, "pallas_a1_fp8_remote_off512_h512_tm512_rpal"),
            ):
                with self.subTest(qgfkv_w19=(tp, s8p, pg128, h_sub, r_off)):
                    in_c = 8192 + 128 if s8p else 8192
                    in_dt = jnp.int8 if s8p else jnp.float8_e4m3fn
                    n_dim = 2 * h_q * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda ag, gn, w, ws, cs, sn, _s8=s8p, _pg=pg128, _ts=t_sh, _ro=r_off, _hq=h_q: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_qg_1way_fkv(
                                    ag[0], gn[0] if _s8 else None, w[0], ws[0], cs[0], sn[0], None,
                                    s8_packed=_s8, per_group_128=_pg, t_shard=_ts, row_off=_ro,
                                    h_q_local=_hq, rpa_layout=True, mode="remote", tp_axis="model",
                                )[0]
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 6, out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, tp, h_sub, in_c), in_dt, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, 8192), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, t_sh, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, t_sh, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. pallas_a1_chunk_1way uneven row_off-decoupled + sm sub-tiling AOT contracts
            for tp, mesh, sh, h_q, h_kv, h_sub, t_sh, r_off, mode_arg, cos_full, exp_tag in (
                (8, mesh8, sh8, 16, 2, 192, 1024, 832, "remote", True, "pallas_a1_1way_remote_off832_h192_tm192_rpal"),
                (8, mesh8, sh8, 16, 2, 384, 1024, 640, "remote", True, "pallas_a1_1way_remote_off640_h384_tm384_sm192_rpal"),
                (8, mesh8, sh8, 16, 2, 640, 1024, 384, "remote", True, "pallas_a1_1way_remote_off384_h640_tm320_sm160_rpal"),
                (8, mesh8, sh8, 16, 2, 768, 1024, 256, "all", False, "pallas_a1_1way_all_off256_h768_tm768_sm256_rpal"),
                (16, mesh16, sh16, 8, 1, 896, 1024, 128, "remote", True, "pallas_a1_1way_remote_off128_h896_tm448_sm224_rpal"),
                (16, mesh16, sh16, 8, 1, 1536, 2048, 512, "all", False, "pallas_a1_1way_all_off512_h1536_tm768_sm256_rpal"),
            ):
                with self.subTest(c1w_uneven_w19=(tp, h_sub, r_off, mode_arg)):
                    n_dim = 2 * h_q * 64 + 2 * h_kv * 64
                    cos_rows = t_sh if cos_full else h_sub
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _ts=t_sh, _ro=r_off, _hq=h_q, _hkv=h_kv, _m=mode_arg: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_chunk_1way(
                                    x[0], w[0], ws[0], cs[0], sn[0], None,
                                    t_shard=_ts, row_off=_ro, h_q_local=_hq, h_kv_local=_hkv,
                                    rpa_layout=True, mode=_m, tp_axis="model",
                                )[:3]
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, tp, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, cos_rows, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, cos_rows, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 4. Race-detected CPU Interpret 0-ULP parity for w19 kernels
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20264601)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                mesh2 = Mesh(np.array(devs[:2]), ("model",))

                # 4a. chunk_1way uneven row_off + sm sub-tiling vs tm=64 baseline (rpa_layout=True interpret=True, rpa_layout=False race-detected)
                x_c = jnp.asarray((rng.standard_normal((2, 384, 128)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn)
                w_c = jnp.asarray((rng.standard_normal((128, 2304)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
                wsc_c = jnp.ones((1, 2304), dtype=jnp.float32) * 0.05
                ang_c = rng.uniform(0.0, 3.14159, size=(2, 1024, 128)).astype(np.float32)
                cs_c, sn_c = jnp.cos(ang_c), jnp.sin(ang_c)
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": True})
                q_c, g_c, kv_c = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_chunk_1way(
                        x_, w_, ws_, cs_, sn_, None, t_shard=1024, row_off=640, h_q_local=16, h_kv_local=2, rpa_layout=True, mode="all",
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(), P(), P()), check_vma=False,
                )(x_c, w_c, wsc_c, cs_c, sn_c)
                qr_c, gr_c, kvr_c = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_chunk_1way(
                        x_, w_, ws_, cs_, sn_, None, t_shard=1024, row_off=640, h_q_local=16, h_kv_local=2, rpa_layout=True, mode="all", tm=64,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(), P(), P()), check_vma=False,
                )(x_c, w_c, wsc_c, cs_c, sn_c)
                self.assertEqual(int(jnp.sum(q_c[:, 640:1024].view(jnp.uint16) != qr_c[:, 640:1024].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_c[:, 640:1024].view(jnp.uint16) != gr_c[:, 640:1024].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kv_c[:, 640:1024].view(jnp.uint8) != kvr_c[:, 640:1024].view(jnp.uint8))), 0)

                # 4b. qg_1way_fkv u32 + row_off-decoupled slicing vs tm=64 baseline (rpa_layout=True interpret=True)
                w_qg = jnp.asarray((rng.standard_normal((128, 2048)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
                wsc_qg = jnp.ones((1, 2048), dtype=jnp.float32) * 0.05
                (q_qf, g_qf), _ = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv(
                        x_, None, w_, ws_, cs_, sn_, None, s8_packed=False, t_shard=1024, row_off=640, h_q_local=16, rpa_layout=True, mode="all",
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=((P(), P()), None), check_vma=False,
                )(x_c, w_qg, wsc_qg, cs_c, sn_c)
                (qr_qf, gr_qf), _ = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv(
                        x_, None, w_, ws_, cs_, sn_, None, s8_packed=False, t_shard=1024, row_off=640, h_q_local=16, rpa_layout=True, mode="all", tm=64,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=((P(), P()), None), check_vma=False,
                )(x_c, w_qg, wsc_qg, cs_c, sn_c)
                self.assertEqual(int(jnp.sum(q_qf[:, 640:1024].view(jnp.uint16) != qr_qf[:, 640:1024].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_qf[:, 640:1024].view(jnp.uint16) != gr_qf[:, 640:1024].view(jnp.uint16))), 0)

                # Race-detected (detect_races=True, uninitialized_memory='nan') parity for rpa_layout=False
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                q_c2, g_c2, kv_c2 = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_chunk_1way(
                        x_, w_, ws_, cs_, sn_, None, t_shard=1024, row_off=640, h_q_local=16, h_kv_local=2, rpa_layout=False, mode="all",
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(), P(), P()), check_vma=False,
                )(x_c, w_c, wsc_c, cs_c, sn_c)
                qr_c2, gr_c2, kvr_c2 = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_chunk_1way(
                        x_, w_, ws_, cs_, sn_, None, t_shard=1024, row_off=640, h_q_local=16, h_kv_local=2, rpa_layout=False, mode="all", tm=64,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(), P(), P()), check_vma=False,
                )(x_c, w_c, wsc_c, cs_c, sn_c)
                self.assertEqual(int(jnp.sum(q_c2[:, 640:1024].view(jnp.uint16) != qr_c2[:, 640:1024].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_c2[:, 640:1024].view(jnp.uint16) != gr_c2[:, 640:1024].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kv_c2[:, 640:1024].view(jnp.uint8) != kvr_c2[:, 640:1024].view(jnp.uint8))), 0)

                (q_qf2, g_qf2), _ = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv(
                        x_, None, w_, ws_, cs_, sn_, None, s8_packed=False, t_shard=1024, row_off=640, h_q_local=16, rpa_layout=False, mode="all",
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=((P(), P()), None), check_vma=False,
                )(x_c, w_qg, wsc_qg, cs_c, sn_c)
                (qr_qf2, gr_qf2), _ = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv(
                        x_, None, w_, ws_, cs_, sn_, None, s8_packed=False, t_shard=1024, row_off=640, h_q_local=16, rpa_layout=False, mode="all", tm=64,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=((P(), P()), None), check_vma=False,
                )(x_c, w_qg, wsc_qg, cs_c, sn_c)
                self.assertEqual(int(jnp.sum(q_qf2[:, 640:1024].view(jnp.uint16) != qr_qf2[:, 640:1024].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_qf2[:, 640:1024].view(jnp.uint16) != gr_qf2[:, 640:1024].view(jnp.uint16))), 0)

                # 4c. ulysses_qkv_local sub_n + vpu_1rsqrt 0-ULP parity
                x_ql = jnp.asarray((rng.standard_normal((256, 128)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn)
                w_ql = jnp.asarray((rng.standard_normal((2, 128, 640)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
                ws_ql = jnp.ones((2, 1, 640), dtype=jnp.float32) * 0.05
                ang_ql = rng.uniform(0.0, 3.14159, size=(256, 128)).astype(np.float32)
                cs_ql, sn_ql = jnp.cos(ang_ql), jnp.sin(ang_ql)
                q_ql, kv_ql = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, w_, ws_, cs_, sn_, h_q_local=8, h_kv_local=1, q_out_dtype=jnp.bfloat16, sub_n=512,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
                )(x_ql, w_ql, ws_ql, cs_ql, sn_ql)
                qr_ql, kvr_ql = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_ulysses_qkv_local(
                        x_, w_, ws_, cs_, sn_, h_q_local=8, h_kv_local=1, q_out_dtype=jnp.bfloat16, sub_n=0,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
                )(x_ql, w_ql, ws_ql, cs_ql, sn_ql)
                self.assertEqual(int(jnp.sum(q_ql.view(jnp.uint16) != qr_ql.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kv_ql.view(jnp.uint8) != kvr_ql.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w47_a1_w20_zc_c1w_rpal_qg1zc_a2a_aot_and_interpret(self):
        """Verify w20: chunk_1way_zc uneven/sm, chunk_1way pkf8/q_gate_only nos_sm, sp_kv_local_bf16_rpal, qg_1way_fkv_zc sm_qg+u32, and async_a2a c_k gaps (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. chunk_1way_zc uneven + sm AOT contracts
            for tp, mesh, sh, h_q, h_sub, t_sh, r_off, exp_tag in (
                (16, mesh16, sh16, 8, 416, 1024, 608, "pallas_a1_1way_zc_off608_h416_tm416_sm208"),
                (16, mesh16, sh16, 8, 832, 1024, 192, "pallas_a1_1way_zc_off192_h832_tm832_sm208"),
                (16, mesh16, sh16, 8, 768, 1024, 256, "pallas_a1_1way_zc_off256_h768_tm768_sm256"),
                (8, mesh8, sh8, 16, 448, 1024, 576, "pallas_a1_1way_zc_off576_h448_tm448_sm224"),
            ):
                with self.subTest(zc_w20=(tp, h_sub, r_off)):
                    n_dim = 2 * h_q * 64 + 256
                    low = jax.jit(
                        jax.shard_map(
                            lambda ag, w, ws, cs, sn, _tp=tp, _ts=t_sh, _ro=r_off, _hq=h_q: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_chunk_1way_zc(
                                    ag[0], w[0], ws[0], cs[0], sn[0], None,
                                    tp_deg=_tp, t_shard=_ts, row_off=_ro, h_q_local=_hq, h_kv_local=2, rpa_layout=True,
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, tp * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp * t_sh, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp * t_sh, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. chunk_1way has_packed_f8_sc & q_gate_only nos_sm AOT contracts
            for tp, mesh, sh, h_q, h_kv, h_sub, t_sh, r_off, md, qgo, pkf, exp_tag in (
                (16, mesh16, sh16, 8, 1, 192, 1024, 832, "all", False, True, "pallas_a1_1way_all_off832_h192_tm192_rpal"),
                (16, mesh16, sh16, 8, 1, 640, 1024, 384, "remote", True, False, "pallas_a1_1way_remote_off384_h640_tm320_sm160_rpal"),
                (8, mesh8, sh8, 16, 2, 640, 1024, 384, "all", False, True, "pallas_a1_1way_all_off384_h640_tm320_sm160_rpal"),
            ):
                with self.subTest(c1w_w20=(tp, h_sub, r_off, qgo, pkf)):
                    x_cols = 8192 + (128 if pkf else 0)
                    n_dim = 2 * h_q * 64 + (0 if qgo else 2 * h_kv * 64)
                    n_out = 2 if qgo else 3
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _ts=t_sh, _ro=r_off, _hq=h_q, _hkv=h_kv, _m=md, _qg=qgo: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_chunk_1way(
                                    x[0], w[0], ws[0], cs[0], sn[0], None,
                                    t_shard=_ts, row_off=_ro, h_q_local=_hq, h_kv_local=_hkv,
                                    rpa_layout=True, mode=_m, q_gate_only=_qg, tp_axis="model",
                                )[: (2 if _qg else 3)]
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * n_out, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, tp, h_sub, x_cols), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, t_sh, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, t_sh, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. qg_1way_fkv_zc sm_qg + bf16_local TP8 + s8_all_fkv AOT contracts
            for tp, mesh, sh, h_q, s8p, md, h_sub, t_sh, r_off, fkv, exp_tag in (
                (16, mesh16, sh16, 8, True, "all", 896, 896, 0, True, "pallas_a1_zc_s8str128_all_off0_h896_tm448_sm224_fkv"),
                (16, mesh16, sh16, 8, True, "remote", 832, 1024, 192, False, "pallas_a1_zc_s8str128_remote_off192_h832_tm832_sm208"),
                (8, mesh8, sh8, 16, False, "local", 640, 640, 0, False, "pallas_a1_zc_bf16_local_off0_h640_tm640_sm160"),
            ):
                with self.subTest(qg1_w20=(tp, md, h_sub, r_off)):
                    in_c = 8192 + 128 if s8p else 8192
                    in_dt = jnp.int8 if s8p else jnp.bfloat16
                    n_ranks = 1 if md == "local" else tp
                    n_dim = 2 * h_q * 64
                    in_sp = (P("model"), P("model") if s8p else None, P("model"), P("model"), P("model"), P("model"), P("model") if fkv else None)
                    out_sp = (P("model"),) * (3 if fkv else 2)
                    low = jax.jit(
                        jax.shard_map(
                            lambda ag, gn, w, ws, cs, sn, kvl, _tp=tp, _ts=t_sh, _ro=r_off, _hq=h_q, _m=md, _s8=s8p, _fkv=fkv: (
                                lambda res: (res[0][0][None], res[0][1][None], res[1][None]) if _fkv else (res[0][0][None], res[0][1][None])
                            )(
                                kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                    ag[0], gn[0] if _s8 else None, w[0], ws[0], cs[0], sn[0], None,
                                    kv_local=kvl[0] if _fkv else None, s8_packed=_s8, strided_128=True,
                                    tp_deg=_tp, t_shard=_ts, row_off=_ro, h_q_local=_hq, mode=_m,
                                )
                            ),
                            mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, n_ranks * h_sub, in_c), in_dt, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, 8192), jnp.bfloat16, sharding=sh) if s8p else None,
                        jax.ShapeDtypeStruct((tp, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp * t_sh, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp * t_sh, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, t_sh, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh) if fkv else None,
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 4. async_a2a c_k gap + OOM rescue AOT contracts
            for tp, mesh, sh, h_q, h_kv, ck, q_dt, exp_tag in (
                (8, mesh8, sh8, 16, 2, 1664, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c1664_q1024_kv256_tb1664_ns2_fq8"),
                (8, mesh8, sh8, 16, 2, 16384, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c16384_q1024_kv256_tb1024_ns12_fq8_snq512_sng512_co_gco_tg1024_wg1_wq1"),
                (8, mesh8, sh8, 16, 2, 1408, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c1408_q1024_kv256_tb1408_ns4_snq512_sng512_wg1_wq1"),
                (16, mesh16, sh16, 8, 1, 1408, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c1408_q512_kv128_tb1408_ns4_wg1"),
            ):
                with self.subTest(a2a_w20=(tp, ck, str(q_dt))):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    q_tot = tp * h_q * 64
                    q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt, q_exp_scale=_qes, tp_axis="model",
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, q_tot), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, q_tot), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 5. Race-detected CPU Interpret 0-ULP parity for w20 kernels
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20264701)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                mesh2 = Mesh(np.array(devs[:2]), ("model",))

                # 5a. pallas_sp_kv_local_bf16_rpal (rpa_layout=True interpret=True, rpa_layout=False race-detected)
                x_kv = jnp.asarray(rng.standard_normal((256, 128)) * 0.45, dtype=jnp.bfloat16)
                w_kv = jnp.asarray((rng.standard_normal((2, 128, 256)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
                ws_kv = jnp.ones((2, 1, 256), dtype=jnp.float32) * 0.05
                ang_kv = rng.uniform(0.0, 3.14159, size=(256, 128)).astype(np.float32)
                cs_kv, sn_kv = jnp.cos(ang_kv), jnp.sin(ang_kv)
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": True})
                kv_got = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_sp_kv_local_bf16_rpal(
                        x_, w_, ws_, cs_, sn_, h_kv_local=2, rpa_layout=True, tm=256,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=P(), check_vma=False,
                )(x_kv, w_kv, ws_kv, cs_kv, sn_kv)
                kv_ref = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_sp_kv_local_bf16_rpal(
                        x_, w_, ws_, cs_, sn_, h_kv_local=2, rpa_layout=True, tm=128,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=P(), check_vma=False,
                )(x_kv, w_kv, ws_kv, cs_kv, sn_kv)
                self.assertEqual(int(jnp.sum(kv_got.view(jnp.uint8) != kv_ref.view(jnp.uint8))), 0)

                # 5b. qg_1way_fkv_zc sm_qg + u32 vs tm=64 baseline (rpa_layout=False race-detected, rpa_layout=True interpret=True)
                x_qg = jnp.asarray((rng.standard_normal((2 * 384, 128)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn)
                w_qg = jnp.asarray((rng.standard_normal((128, 2048)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
                ws_qg = jnp.ones((1, 2048), dtype=jnp.float32) * 0.05
                ang_qg = rng.uniform(0.0, 3.14159, size=(2 * 512, 128)).astype(np.float32)
                cs_qg, sn_qg = jnp.cos(ang_qg), jnp.sin(ang_qg)
                (q_z, g_z), _ = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        x_, None, w_, ws_, cs_, sn_, None, s8_packed=False, tp_deg=2, t_shard=512, row_off=128, h_q_local=16, rpa_layout=True, mode="all",
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=((P(), P()), None), check_vma=False,
                )(x_qg, w_qg, ws_qg, cs_qg, sn_qg)
                (qr_z, gr_z), _ = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        x_, None, w_, ws_, cs_, sn_, None, s8_packed=False, tp_deg=2, t_shard=512, row_off=128, h_q_local=16, rpa_layout=True, mode="all", tm=64,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=((P(), P()), None), check_vma=False,
                )(x_qg, w_qg, ws_qg, cs_qg, sn_qg)
                for r in range(2):
                    r0, r1 = r * 512 + 128, r * 512 + 512
                    self.assertEqual(int(jnp.sum(q_z[r0:r1].view(jnp.uint16) != qr_z[r0:r1].view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(g_z[r0:r1].view(jnp.uint16) != gr_z[r0:r1].view(jnp.uint16))), 0)

                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                (q_z2, g_z2), _ = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        x_, None, w_, ws_, cs_, sn_, None, s8_packed=False, tp_deg=2, t_shard=512, row_off=128, h_q_local=16, rpa_layout=False, mode="all",
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=((P(), P()), None), check_vma=False,
                )(x_qg, w_qg, ws_qg, cs_qg, sn_qg)
                (qr_z2, gr_z2), _ = jax.shard_map(
                    lambda x_, w_, ws_, cs_, sn_: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        x_, None, w_, ws_, cs_, sn_, None, s8_packed=False, tp_deg=2, t_shard=512, row_off=128, h_q_local=16, rpa_layout=False, mode="all", tm=64,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=((P(), P()), None), check_vma=False,
                )(x_qg, w_qg, ws_qg, cs_qg, sn_qg)
                for r in range(2):
                    r0, r1 = r * 512 + 128, r * 512 + 512
                    self.assertEqual(int(jnp.sum(q_z2[r0:r1].view(jnp.uint16) != qr_z2[r0:r1].view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(g_z2[r0:r1].view(jnp.uint16) != gr_z2[r0:r1].view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w48_a1_w21_a2a_ck64_and_tp8_aot_and_interpret(self):
        """Verify w21: c_k % 128 == 64 XLA-to-Pallas async_a2a + TP=8 ns12_wq1/bf16_tb1024 (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import (
            LOG2E,
            SM_SCALE,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. TPU7x AOT contracts for w21
            aot_cases = (
                (16, mesh16, sh16, 8, 1, 64, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c64_q512_kv128_tb64_ns16_fq8_ig"),
                (16, mesh16, sh16, 8, 1, 64, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c64_q512_kv128_tb64_ns16_ig"),
                (16, mesh16, sh16, 8, 1, 192, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c192_q512_kv128_tb192_ns16_fq8_ig"),
                (16, mesh16, sh16, 8, 1, 192, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c192_q512_kv128_tb192_ns16_ig"),
                (16, mesh16, sh16, 8, 1, 448, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c448_q512_kv128_tb448_ns8_fq8_ig"),
                (16, mesh16, sh16, 8, 1, 576, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c576_q512_kv128_tb576_ns8_fq8_snq512_sng0_co_wg1_wq1"),
                (16, mesh16, sh16, 8, 1, 704, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c768_q512_kv128_tb768_ns8_fq8_ig"),
                (16, mesh16, sh16, 8, 1, 1216, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c1280_q512_kv128_tb1280_ns16_fq8_snq512_sng0_co_wg1"),
                (16, mesh16, sh16, 8, 1, 2112, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c2304_q512_kv128_tb1152_ns8_fq8_snq512_sng0_co_wg1"),
                (8, mesh8, sh8, 16, 2, 192, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c192_q1024_kv256_tb192_ns8_snq512_sng512_co_gco_wg1_wq1"),
                (8, mesh8, sh8, 16, 2, 576, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c576_q1024_kv256_tb576_ns4_fq8_snq512_sng512_co_gco_wg1_wq1"),
                (8, mesh8, sh8, 16, 2, 32768, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c32768_q1024_kv256_tb1024_ns12_fq8_snq512_sng512_co_gco_tg1024_wg1_wq1_1dr"),
            )
            for tp, mesh, sh, h_q, h_kv, ck, q_dt, exp_tag in aot_cases:
                with self.subTest(w21_aot=(tp, ck, str(q_dt))):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    q_tot = tp * h_q * 64
                    q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt, q_exp_scale=_qes, tp_axis="model",
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, q_tot), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, q_tot), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 2. Race-detected CPU Interpret 0-ULP parity vs 3-op reference for c_k % 128 == 64
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20264801)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                mesh2 = Mesh(np.array(devs[:2]), ("model",))
                sh2 = NamedSharding(mesh2, P("model"))
                k_dim, h_q, h_kv = 256, 2, 1
                q_size = h_q * 64
                kv_c = 2 * h_kv * 64
                qkv_c = q_size + kv_c
                q_tot = 2 * q_size

                def _ref_3op(x, wq, wqs, wg, wgs, cs, sn, q_dt, q_es):
                    q_l, kv_l = kernel_a1.pallas_a1_ulysses_qkv_local(
                        x, wq, wqs, cs, sn, h_q_local=h_q, h_kv_local=h_kv,
                        q_out_dtype=q_dt, q_exp_scale=q_es,
                    )
                    q_a = jax.lax.all_to_all(q_l, "model", split_axis=0, concat_axis=0, tiled=True)
                    kv_a = jax.lax.all_to_all(kv_l, "model", split_axis=0, concat_axis=0, tiled=True)
                    g_l = kernel_a1.pallas_ulysses_local_gate(x, wg, wgs)
                    return q_a, kv_a, g_l

                for ck, q_dt, allow_pad in (
                    (64, jnp.float8_e4m3fn, False),
                    (64, jnp.bfloat16, True),
                    (192, jnp.float8_e4m3fn, False),
                ):
                    with self.subTest(w21_interp=(ck, str(q_dt), allow_pad)):
                        x = jax.device_put(jnp.asarray((rng.standard_normal((2, ck, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2)
                        wq = jax.device_put(jnp.asarray((rng.standard_normal((2, 2, k_dim, qkv_c)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2)
                        wqs = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (2, 2, 1, qkv_c)).astype(np.float32)), sh2)
                        wg = jax.device_put(jnp.asarray((rng.standard_normal((2, k_dim, q_tot)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2)
                        wgs = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (2, 1, q_tot)).astype(np.float32)), sh2)
                        ang = rng.uniform(0.0, 3.14159, (2, ck, 128)).astype(np.float32)
                        cs = jax.device_put(jnp.cos(ang), sh2)
                        sn = jax.device_put(jnp.sin(ang), sh2)
                        q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None
                        q_ref, kv_ref, g_ref = jax.shard_map(
                            lambda x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _qdt=q_dt, _qes=q_es: tuple(
                                r[None] for r in _ref_3op(x_[0], wq_[0], wqs_[0], wg_[0], wgs_[0], cs_[0], sn_[0], _qdt, _qes)
                            ),
                            mesh=mesh2, in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3, check_vma=False,
                        )(x, wq, wqs, wg, wgs, cs, sn)
                        q_got, kv_got, g_got = jax.shard_map(
                            lambda x_, wq_, wqs_, wg_, wgs_, cs_, sn_, _qdt=q_dt, _qes=q_es, _ap=allow_pad: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                    x_[0], wq_[0], wqs_[0], wg_[0], wgs_[0], cs_[0], sn_[0],
                                    h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=_qdt, q_exp_scale=_qes, tp_axis="model",
                                    _allow_pad=_ap,
                                )
                            ),
                            mesh=mesh2, in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3, check_vma=False,
                        )(x, wq, wqs, wg, wgs, cs, sn)
                        q_view = jnp.uint8 if q_dt == jnp.float8_e4m3fn else jnp.uint16
                        self.assertEqual(int(jnp.sum(q_got.view(q_view) != q_ref.view(q_view))), 0)
                        self.assertEqual(int(jnp.sum(kv_got.view(jnp.uint8) != kv_ref.view(jnp.uint8))), 0)
                        self.assertEqual(int(jnp.sum(g_got.view(jnp.uint16) != g_ref.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w49_a1_w22_l61_ck64_qg_a2a_pkv_aot_and_interpret(self):
        """Verify w22: l61_kv_only c_k%128==64, l61_qg n=32/96 u32, TP=8 c512/4096_nope, pkv u32_fast (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. l61_kv_only c_k % 128 == 64 TPU7x AOT contracts (RoPE & NoPE)
            l61_aot = (
                (16, mesh16, sh16, 8, 1, 64, True, "pallas_a1_l61_kv_only_c64_kv128_tb64_ns16"),
                (16, mesh16, sh16, 8, 1, 192, True, "pallas_a1_l61_kv_only_c192_kv128_tb192_ns16"),
                (16, mesh16, sh16, 8, 1, 704, True, "pallas_a1_l61_kv_only_c704_kv128_tb704_ns8"),
                (16, mesh16, sh16, 8, 1, 1216, True, "pallas_a1_l61_kv_only_c1280_kv128_tb1280_ns8"),
                (16, mesh16, sh16, 8, 1, 2112, True, "pallas_a1_l61_kv_only_c2304_kv128_tb1152_ns8"),
                (8, mesh8, sh8, 16, 2, 64, False, "pallas_a1_l61_kv_only_c64_kv256_tb64_ns8_nope"),
                (8, mesh8, sh8, 16, 2, 192, True, "pallas_a1_l61_kv_only_c192_kv256_tb192_ns8"),
                (8, mesh8, sh8, 16, 2, 960, True, "pallas_a1_l61_kv_only_c960_kv256_tb960_ns8"),
                (8, mesh8, sh8, 16, 2, 1984, True, "pallas_a1_l61_kv_only_c2048_kv256_tb1024_ns8"),
                (8, mesh8, sh8, 16, 2, 3904, True, "pallas_a1_l61_kv_only_c4224_kv256_tb1408_ns8"),
            )
            for tp, mesh, sh, h_q, h_kv, ck, hr, exp_tag in l61_aot:
                with self.subTest(w22_l61_aot=(tp, ck, hr)):
                    kv_c = 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wkv, wkvs, cs, sn, _hq=h_q, _hkv=h_kv, _hr=hr: kernel_a1.pallas_a1_l61_kv_only(
                                x[0], wkv[0], wkvs[0], cs[0] if _hr else None, sn[0] if _hr else None,
                                h_q_local=_hq, h_kv_local=_hkv, has_rope=_hr, tp_axis="model",
                            )[None],
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, kv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, kv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. l61_qg_128 TP=8 n=32/96 AOT
            for n_tok, exp_qg in (
                (32, "pallas_a1_l61_qg_n32_q1024_snq1024"),
                (96, "pallas_a1_l61_qg_n96_q1024_snq512"),
            ):
                with self.subTest(w22_qg_aot=n_tok):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, wg, wgs, cs, sn: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_l61_qg_128(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                                    h_q_local=16, h_kv_local=2,
                                )
                            ),
                            mesh=mesh8,
                            in_specs=(P("model"),) * 7,
                            out_specs=(P("model"),) * 2,
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, n_tok, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8192, 1024), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1, 1024), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8192, 1024), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1, 1024), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, n_tok, 128), jnp.float32, sharding=sh8),
                        jax.ShapeDtypeStruct((8, n_tok, 128), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_qg, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 3. Race-detected CPU Interpret 0-ULP parity
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20264901)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                mesh2 = Mesh(np.array(devs[:2]), ("model",))
                sh2 = NamedSharding(mesh2, P("model"))
                k_dim, h_q, h_kv = 256, 2, 1
                q_size = h_q * 64
                kv_c = 2 * h_kv * 64

                # 3a. l61_kv_only c_k % 128 == 64 (native c64/c192 & padded c1088) vs qkv_local+a2a
                for ck, allow_pad, has_rope in (
                    (64, False, True),
                    (64, True, False),
                    (192, False, True),
                ):
                    with self.subTest(w22_l61_interp=(ck, allow_pad, has_rope)):
                        x = jax.device_put(jnp.asarray((rng.standard_normal((2, ck, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2)
                        wq = jax.device_put(jnp.asarray((rng.standard_normal((2, 2, k_dim, q_size + kv_c)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2)
                        wqs = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (2, 2, 1, q_size + kv_c)).astype(np.float32)), sh2)
                        ang = rng.uniform(0.0, 3.14159, (2, ck, 128)).astype(np.float32)
                        cs = jax.device_put(jnp.cos(ang), sh2)
                        sn = jax.device_put(jnp.sin(ang), sh2)
                        kv_ref = jax.shard_map(
                            lambda x_, wq_, wqs_, cs_, sn_, _hr=has_rope: jax.lax.all_to_all(
                                kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x_[0], wq_[0], wqs_[0], cs_[0] if _hr else None, sn_[0] if _hr else None,
                                    h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn, has_rope=_hr,
                                )[1],
                                "model", split_axis=0, concat_axis=0, tiled=True,
                            )[None],
                            mesh=mesh2, in_specs=(P("model"),) * 5, out_specs=P("model"), check_vma=False,
                        )(x, wq, wqs, cs, sn)
                        kv_got = jax.shard_map(
                            lambda x_, wq_, wqs_, cs_, sn_, _ap=allow_pad, _hr=has_rope: kernel_a1.pallas_a1_l61_kv_only(
                                x_[0], wq_[0], wqs_[0], cs_[0] if _hr else None, sn_[0] if _hr else None,
                                h_q_local=h_q, h_kv_local=h_kv, has_rope=_hr, tp_axis="model", _allow_pad=_ap,
                            )[None],
                            mesh=mesh2, in_specs=(P("model"),) * 5, out_specs=P("model"), check_vma=False,
                        )(x, wq, wqs, cs, sn)
                        self.assertEqual(int(jnp.sum(kv_got.view(jnp.uint8) != kv_ref.view(jnp.uint8))), 0)

                # 3b/3c. l61_qg_128 TP=8 shape (n_tok=32) & pack_ulysses_kv_for_rpa u32_fast (c_tok=512)
                # (out_ref.bitcast(uint32) hits JAX BitcastTransform bug under detect_races=True)
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": True})
                x_qg = jax.device_put(jnp.asarray((rng.standard_normal((32, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), devs[0])
                wq_qg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, 1024)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), devs[0])
                wqs_qg = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, 1024)).astype(np.float32)), devs[0])
                wg_qg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, 1024)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), devs[0])
                wgs_qg = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, 1024)).astype(np.float32)), devs[0])
                ang_qg = rng.uniform(0.0, 3.14159, (32, 128)).astype(np.float32)
                cs_qg, sn_qg = jax.device_put(jnp.cos(ang_qg), devs[0]), jax.device_put(jnp.sin(ang_qg), devs[0])
                q_g, g_g = kernel_a1.pallas_a1_l61_qg_128(x_qg, wq_qg, wqs_qg, wg_qg, wgs_qg, cs_qg, sn_qg, h_q_local=16, h_kv_local=2)
                q_r, g_r = kernel_a1.pallas_a1_l61_qg_128(x_qg, wq_qg, wqs_qg, wg_qg, wgs_qg, cs_qg, sn_qg, h_q_local=16, h_kv_local=2, sub_n_q=256)
                self.assertEqual(int(jnp.sum(q_g.view(jnp.uint16) != q_r.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(g_g.view(jnp.uint16) != g_r.view(jnp.uint16))), 0)

                # 3c. pallas_pack_ulysses_kv_for_rpa u32_fast=True at c_tok=512
                kv_in = jax.device_put(jnp.asarray((rng.standard_normal((512, 256)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), devs[0])
                pkv_got = kernel_a1.pallas_pack_ulysses_kv_for_rpa(kv_in, h_kv_local=2, tm=512)
                pkv_ref = kernel_a1.pallas_pack_ulysses_kv_for_rpa(kv_in, h_kv_local=2, tm=256)
                self.assertEqual(int(jnp.sum(pkv_got.view(jnp.uint8) != pkv_ref.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w50_a1_w23_qloc_lgate_aot_and_interpret(self):
        """Verify w23: ulysses_qkv_local & ulysses_local_gate c_k%128==64 + lgate prime padding (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model"))
            sh16 = NamedSharding(mesh16, P("model"))

            # 1. ulysses_qkv_local c_k % 128 == 64 TPU7x AOT contracts & c64/c192 guards
            qloc_aot = (
                (16, mesh16, sh16, 8, 1, 64, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c64_q512_kv128_tb64_tm64"),
                (16, mesh16, sh16, 8, 1, 192, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c192_q512_kv128_tb192_tm64"),
                (16, mesh16, sh16, 8, 1, 320, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c384_q512_kv128_tb384_tm128_sn512"),
                (16, mesh16, sh16, 8, 1, 1088, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c1152_q512_kv128_tb1152_tm128"),
                (16, mesh16, sh16, 8, 1, 1472, jnp.float8_e4m3fn, False, "pallas_a1_ulysses_qkv_c1536_q512_kv128_tb1536_tm128"),
                (16, mesh16, sh16, 8, 1, 2112, jnp.bfloat16, True, "pallas_a1_ulysses_qkv_c2304_q512_kv128_tb1152_tm128"),
                (16, mesh16, sh16, 8, 1, 3904, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c4224_q512_kv128_tb1408_tm128_fq8"),
                (8, mesh8, sh8, 16, 2, 64, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c64_q1024_kv256_tb64_tm64"),
                (8, mesh8, sh8, 16, 2, 192, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c256_q1024_kv256_tb256_tm256_fq8"),
                (8, mesh8, sh8, 16, 2, 1088, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c1280_q1024_kv256_tb1280_tm128"),
                (8, mesh8, sh8, 16, 2, 3008, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c3072_q1024_kv256_tb1536_tm128"),
                (8, mesh8, sh8, 16, 2, 8256, jnp.float8_e4m3fn, True, "pallas_a1_ulysses_qkv_c8320_q1024_kv256_tb1664_tm128"),
            )
            for tp, mesh, sh, h_q, h_kv, ck, q_dt, hr, exp_tag in qloc_aot:
                with self.subTest(w23_qloc_aot=(tp, ck, str(q_dt), hr)):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _hr=hr: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x[0], wq[0], wqs[0], cs[0] if _hr else None, sn[0] if _hr else None,
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt, has_rope=_hr,
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. ulysses_local_gate c_k % 128 == 64 & prime padding TPU7x AOT contracts + c64/c4096 guards
            lgate_aot = (
                (64, 8192, "pallas_ulysses_gate_c64_n8192_tb64_bn1024"),
                (192, 8192, "pallas_ulysses_gate_c256_n8192_tb256_bn1024"),
                (1088, 8192, "pallas_ulysses_gate_c1152_n8192_tb384_bn2048"),
                (1344, 8192, "pallas_ulysses_gate_c1536_n8192_tb768_bn1024"),
                (1600, 8192, "pallas_ulysses_gate_c1792_n8192_tb896_bn1024"),
                (3392, 8192, "pallas_ulysses_gate_c3584_n8192_tb512_bn2048"),
                (3456, 8192, "pallas_ulysses_gate_c3840_n8192_tb768_bn2048"),
                (4160, 8192, "pallas_ulysses_gate_c4480_n8192_tb896_bn1024"),
                (5184, 8192, "pallas_ulysses_gate_c5376_n8192_tb896_bn1024"),
                (1856, 4096, "pallas_ulysses_gate_c1920_n4096_tb640_bn1024"),
                (4096, 8192, "pallas_ulysses_gate_c4096_n8192_tb1024_bn1024"),
            )
            for ck, n_dim, exp_tag in lgate_aot:
                with self.subTest(w23_lgate_aot=(ck, n_dim)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wg, wgs: kernel_a1.pallas_ulysses_local_gate(x[0], wg[0], wgs[0])[None],
                            mesh=mesh8, in_specs=(P("model"),) * 3, out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, ck, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1, n_dim), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 3. Race-detected CPU Interpret 0-ULP parity (_allow_pad=True vs False)
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265001)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                mesh8_cpu = Mesh(np.array(devs[:8]), ("model",))
                sh8_cpu = NamedSharding(mesh8_cpu, P("model"))
                k_dim, h_q, h_kv = 128, 2, 2
                qkv_c = h_q * 64 + 2 * h_kv * 64
                for ck, has_rope in ((192, True), (320, False)):
                    with self.subTest(w23_qloc_interp=(ck, has_rope)):
                        x = jax.device_put(jnp.asarray((rng.standard_normal((8, ck, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8_cpu)
                        wq = jax.device_put(jnp.asarray((rng.standard_normal((8, 8, k_dim, qkv_c)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8_cpu)
                        wqs = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (8, 8, 1, qkv_c)).astype(np.float32)), sh8_cpu)
                        ang = rng.uniform(0.0, 3.14159, (8, ck, 128)).astype(np.float32)
                        cs, sn = jax.device_put(jnp.cos(ang), sh8_cpu), jax.device_put(jnp.sin(ang), sh8_cpu)
                        q_p, kv_p = jax.shard_map(
                            lambda x_, wq_, wqs_, cs_, sn_, _hr=has_rope: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x_[0], wq_[0], wqs_[0], cs_[0] if _hr else None, sn_[0] if _hr else None,
                                    h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn, has_rope=_hr, _allow_pad=True,
                                )
                            ),
                            mesh=mesh8_cpu, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 2, check_vma=False,
                        )(x, wq, wqs, cs, sn)
                        q_r, kv_r = jax.shard_map(
                            lambda x_, wq_, wqs_, cs_, sn_, _hr=has_rope: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_local(
                                    x_[0], wq_[0], wqs_[0], cs_[0] if _hr else None, sn_[0] if _hr else None,
                                    h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.float8_e4m3fn, has_rope=_hr, _allow_pad=False,
                                )
                            ),
                            mesh=mesh8_cpu, in_specs=(P("model"),) * 5, out_specs=(P("model"),) * 2, check_vma=False,
                        )(x, wq, wqs, cs, sn)
                        self.assertEqual(int(jnp.sum(q_p.view(jnp.uint8) != q_r.view(jnp.uint8))), 0)
                        self.assertEqual(int(jnp.sum(kv_p.view(jnp.uint8) != kv_r.view(jnp.uint8))), 0)

                for ck in (192, 1344):
                    with self.subTest(w23_lgate_interp=ck):
                        xg = jax.device_put(jnp.asarray((rng.standard_normal((ck, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), devs[0])
                        wg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, 4096)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), devs[0])
                        wgs = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, 4096)).astype(np.float32)), devs[0])
                        gp = kernel_a1.pallas_ulysses_local_gate(xg, wg, wgs, _allow_pad=True)
                        gr = kernel_a1.pallas_ulysses_local_gate(xg, wg, wgs, _allow_pad=False)
                        self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w51_a1_w24_c1w_zc_qgf_qc0_aot_and_interpret(self):
        """Verify w24: chunk_1way{_zc}, qg_1way_fkv{_zc}, quant_chunk0_s8_unsliced padding + tiles (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())

            # 1. pallas_a1_chunk_1way_zc (TP=8): missing native tiles + %128==64 pad + guards
            c1wzc_aot = (
                (288, "pallas_a1_1way_zc_off0_h288_tm288_sm144"),
                (352, "pallas_a1_1way_zc_off0_h352_tm352_sm176"),
                (480, "pallas_a1_1way_zc_off0_h480_tm480_sm160"),
                (576, "pallas_a1_1way_zc_off0_h576_tm576_sm192"),
                (704, "pallas_a1_1way_zc_off0_h704_tm704_sm176"),
                (960, "pallas_a1_1way_zc_off0_h960_tm960_sm192"),
                (1408, "pallas_a1_1way_zc_off0_h1408_tm704_sm176"),
                (1088, "pallas_a1_1way_zc_off0_h1152_tm576_sm192"),
                (1472, "pallas_a1_1way_zc_off0_h1536_tm768"),
                (3904, "pallas_a1_1way_zc_off0_h4096_tm1024"),
                (256, "pallas_a1_1way_zc_off0_h256_tm256"),
                (1344, "pallas_a1_1way_zc_off0_h1344_tm448_sm224"),
                (4096, "pallas_a1_1way_zc_off0_h4096_tm1024"),
            )
            for h_sub, exp_tag in c1wzc_aot:
                with self.subTest(w24_c1wzc_aot=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda ag, w, ws, cs, sn, _h=h_sub: kernel_a1.pallas_a1_chunk_1way_zc(
                                ag, w, ws, cs, sn, None, tp_deg=8, t_shard=_h, row_off=0, h_q_local=16, h_kv_local=2, rpa_layout=True,
                            ),
                            mesh=mesh8, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8192, 2304), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, 2304), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * h_sub, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * h_sub, 128), jnp.float32, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. pallas_a1_chunk_1way (TP=16 + TP=8): %128==64 pad + 1088/2112/4096 guards
            c1w_aot = (
                (16, mesh16, sh16_rep, 8, 1, 1216, "pallas_a1_1way_all_off0_h1280_tm1280"),
                (16, mesh16, sh16_rep, 8, 1, 1472, "pallas_a1_1way_all_off0_h1536_tm1536"),
                (16, mesh16, sh16_rep, 8, 1, 3904, "pallas_a1_1way_all_off0_h4096_"),
                (16, mesh16, sh16_rep, 8, 1, 1088, "pallas_a1_1way_all_off0_h1088_tm1088"),
                (16, mesh16, sh16_rep, 8, 1, 2112, "pallas_a1_1way_all_off0_h2112_tm192"),
                (8, mesh8, sh8_rep, 16, 2, 1088, "pallas_a1_1way_all_off0_h1152_"),
            )
            for tp, mesh, sh, h_q, h_kv, h_sub, exp_tag in c1w_aot:
                with self.subTest(w24_c1w_aot=(tp, h_sub)):
                    n_dim = 2 * h_q * 64 + h_kv * 128
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _h=h_sub, _hq=h_q, _hkv=h_kv: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, cs, sn, None, t_shard=_h, row_off=0, h_q_local=_hq, h_kv_local=_hkv, rpa_layout=True,
                            ),
                            mesh=mesh, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((8192, n_dim), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1, n_dim), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, h_sub, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, h_sub, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3. pallas_a1_qg_1way_fkv_zc & pallas_a1_qg_1way_fkv: fp8 wins + s8_packed/576/960/2112 guards
            qg_aot = (
                (704, False, "pallas_a1_zc_fp8_all_off0_h768_tm768", "pallas_a1_fp8_all_off0_h768_tm384"),
                (1472, False, "pallas_a1_zc_fp8_all_off0_h1536_tm768_sm256", "pallas_a1_fp8_all_off0_h1536_tm512"),
                (3904, False, "pallas_a1_zc_fp8_all_off0_h4096_tm512", "pallas_a1_fp8_all_off0_h4096_tm512"),
                (576, False, "pallas_a1_zc_fp8_all_off0_h576_tm192", "pallas_a1_fp8_all_off0_h576_tm192"),
                (960, False, "pallas_a1_zc_fp8_all_off0_h960_tm320", "pallas_a1_fp8_all_off0_h960_tm320"),
                (2112, False, "pallas_a1_zc_fp8_all_off0_h2112_tm192", "pallas_a1_fp8_all_off0_h2112_tm192"),
                (1472, True, "pallas_a1_zc_s8str128_all_off0_h1472_tm64", "pallas_a1_s8row_all_off0_h1472_tm64"),
            )
            for h_sub, s8p, tag_zc, tag_3d in qg_aot:
                with self.subTest(w24_qg_aot=(h_sub, s8p)):
                    in_c = 8320 if s8p else 8192
                    dt = jnp.int8 if s8p else jnp.float8_e4m3fn
                    low_zc = jax.jit(
                        jax.shard_map(
                            lambda ag, w, ws, cs, sn, _h=h_sub, _s8=s8p: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                ag, None, w, ws, cs, sn, None, s8_packed=_s8, tp_deg=16, t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode="all",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16 * h_sub, in_c), dt, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(tag_zc, low_zc.as_text("stablehlo"))
                    self.assertGreater(low_zc.compile().memory_analysis().generated_code_size_in_bytes, 0)

                    low_3d = jax.jit(
                        jax.shard_map(
                            lambda x3, w, ws, cs, sn, _h=h_sub, _s8=s8p: kernel_a1.pallas_a1_qg_1way_fkv(
                                x3, None, w, ws, cs, sn, None, s8_packed=_s8, t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode="all",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, in_c), dt, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(tag_3d, low_3d.as_text("stablehlo"))
                    self.assertGreater(low_3d.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 4. pallas_quant_chunk0_s8_unsliced AOT contracts & guards
            qc0_aot = (
                (704, "pallas_quant_c0_s8str128_h768_tm256"),
                (1088, "pallas_quant_c0_s8str128_h1280_tm256"),
                (1472, "pallas_quant_c0_s8str128_h1536_tm256"),
                (3008, "pallas_quant_c0_s8str128_h3072_tm256"),
                (512, "pallas_quant_c0_s8str128_h512_tm256"),
                (1024, "pallas_quant_c0_s8str128_h1024_tm256"),
            )
            for c0, exp_tag in qc0_aot:
                with self.subTest(w24_qc0_aot=c0):
                    low = jax.jit(
                        jax.shard_map(
                            lambda xf, ig, _c0=c0: kernel_a1.pallas_quant_chunk0_s8_unsliced(xf, ig, c0_rows=_c0),
                            mesh=mesh8, in_specs=(P(), P()), out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c0 * 2, 8192), jnp.bfloat16, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, 8192), jnp.bfloat16, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 5. Race-detected CPU Interpret 0-ULP parity (_allow_pad=True vs False)
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265101)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                d0 = devs[0]
                tp, k_dim, h_q, h_kv = 2, 128, 2, 2
                mesh_cpu = Mesh(np.array(devs[:tp]), ("model",))
                sh_cpu_rep = NamedSharding(mesh_cpu, P())
                q_size = h_q * 64
                n_full = 2 * q_size + 256
                h_sub = 1088
                x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), d0)
                w_full = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_full)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), d0)
                ws_full = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_full)).astype(np.float32)), d0)
                ang = rng.uniform(0.0, 3.14159, (tp, h_sub, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), d0), jax.device_put(jnp.sin(ang), d0)
                h_qg = 704
                x3_q = jax.device_put(x3[:, :h_qg], sh_cpu_rep)
                c3_q = jax.device_put(c3[:, :h_qg], sh_cpu_rep)
                s3_q = jax.device_put(s3[:, :h_qg], sh_cpu_rep)
                w_qg = jax.device_put(w_full[:, : 2 * q_size], sh_cpu_rep)
                ws_qg = jax.device_put(ws_full[:, : 2 * q_size], sh_cpu_rep)

                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                for _noop in (0,):
                    rpa = False
                    q_p, g_p, kv_p = kernel_a1.pallas_a1_chunk_1way(
                        x3, w_full, ws_full, c3, s3, None, t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv, rpa_layout=rpa, _allow_pad=True,
                    )
                    q_r, g_r, kv_r = kernel_a1.pallas_a1_chunk_1way(
                        x3, w_full, ws_full, c3, s3, None, t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv, rpa_layout=rpa, _allow_pad=False,
                    )
                    self.assertEqual(int(jnp.sum(q_p.view(jnp.uint16) != q_r.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(g_p.view(jnp.uint16) != g_r.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(kv_p.view(jnp.uint8) != kv_r.view(jnp.uint8))), 0)

                    qz_p, gz_p, kvz_p = kernel_a1.pallas_a1_chunk_1way_zc(
                        x3.reshape(tp * h_sub, k_dim), w_full, ws_full, c3.reshape(tp * h_sub, 128), s3.reshape(tp * h_sub, 128), None,
                        tp_deg=tp, t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv, rpa_layout=rpa, _allow_pad=True,
                    )
                    qz_r, gz_r, kvz_r = kernel_a1.pallas_a1_chunk_1way_zc(
                        x3.reshape(tp * h_sub, k_dim), w_full, ws_full, c3.reshape(tp * h_sub, 128), s3.reshape(tp * h_sub, 128), None,
                        tp_deg=tp, t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv, rpa_layout=rpa, _allow_pad=False,
                    )
                    self.assertEqual(int(jnp.sum(qz_p.view(jnp.uint16) != qz_r.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gz_p.view(jnp.uint16) != gz_r.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(kvz_p.view(jnp.uint8) != kvz_r.view(jnp.uint8))), 0)

                    def _run_qgzc(pad_on: bool):
                        return jax.shard_map(
                            lambda x_, w_, ws_, c_, s_, _p=pad_on, _r=rpa: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                x_.reshape(tp * h_qg, k_dim), None, w_, ws_, c_.reshape(tp * h_qg, 128), s_.reshape(tp * h_qg, 128), None,
                                s8_packed=False, tp_deg=tp, t_shard=h_qg, row_off=0, h_q_local=h_q, rpa_layout=_r, mode="all", _allow_pad=_p,
                            )[0],
                            mesh=mesh_cpu, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )(x3_q, w_qg, ws_qg, c3_q, s3_q)

                    qg_p, gg_p = _run_qgzc(True)
                    qg_r, gg_r = _run_qgzc(False)
                    self.assertEqual(int(jnp.sum(qg_p.view(jnp.uint16) != qg_r.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gg_p.view(jnp.uint16) != gg_r.view(jnp.uint16))), 0)

                    def _run_qgf(pad_on: bool):
                        return jax.shard_map(
                            lambda x_, w_, ws_, c_, s_, _p=pad_on, _r=rpa: kernel_a1.pallas_a1_qg_1way_fkv(
                                x_, None, w_, ws_, c_, s_, None,
                                s8_packed=False, t_shard=h_qg, row_off=0, h_q_local=h_q, rpa_layout=_r, mode="all", _allow_pad=_p,
                            )[0],
                            mesh=mesh_cpu, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )(x3_q, w_qg, ws_qg, c3_q, s3_q)

                    qf_p, gf_p = _run_qgf(True)
                    qf_r, gf_r = _run_qgf(False)
                    self.assertEqual(int(jnp.sum(qf_p.view(jnp.uint16) != qf_r.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gf_p.view(jnp.uint16) != gf_r.view(jnp.uint16))), 0)

                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                xf = jax.device_put(jnp.asarray(rng.standard_normal((1536, k_dim)).astype(np.float32), dtype=jnp.bfloat16), d0)
                ig = jax.device_put(jnp.asarray(rng.uniform(0.5, 1.5, (1, k_dim)).astype(np.float32), dtype=jnp.bfloat16), d0)
                for s128 in (True, False):
                    q0_p = kernel_a1.pallas_quant_chunk0_s8_unsliced(xf, ig, c0_rows=704, strided_128=s128, _allow_pad=True)
                    q0_r = kernel_a1.pallas_quant_chunk0_s8_unsliced(xf, ig, c0_rows=704, strided_128=s128, _allow_pad=False)
                    self.assertEqual(int(jnp.sum(q0_p.view(jnp.uint8) != q0_r.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w52_a1_w25_c1w_qg_tm128_pk_inag_aot_and_interpret(self):
        """Verify w25: chunk_1way q_gate_only, tm=128, packed_f8_sc, next_ag_in padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            sh16_m = NamedSharding(mesh16, P("model", None))

            # 1. q_gate_only=True wins + negative guards
            qg_aot = (
                (288, "pallas_a1_1way_all_off0_h384_tm384"),
                (448, "pallas_a1_1way_all_off0_h512_tm512"),
                (704, "pallas_a1_1way_all_off0_h768_tm768"),
                (1472, "pallas_a1_1way_all_off0_h1536_tm1536"),
                (3904, "pallas_a1_1way_all_off0_h4096_"),
                (320, "pallas_a1_1way_all_off0_h320_tm320_sm160"),
                (576, "pallas_a1_1way_all_off0_h576_tm192"),
                (960, "pallas_a1_1way_all_off0_h960_tm320_sm160"),
                (2112, "pallas_a1_1way_all_off0_h2112_tm192"),
            )
            for h_sub, exp_tag in qg_aot:
                with self.subTest(w25_qg_aot=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, cs, sn, None, t_shard=_h, row_off=0, h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=True,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2. tm=128 + has_packed_f8_sc=True + next_ag_in != None contracts + guards
            c1w_tm128_aot = (
                (704, "pallas_a1_1way_all_off0_h704_tm704"),
                (1088, "pallas_a1_1way_all_off0_h1088_tm1088"),
                (1472, "pallas_a1_1way_all_off0_h1536_tm1536"),
                (3904, "pallas_a1_1way_all_off0_h4096_"),
                (2112, "pallas_a1_1way_all_off0_h2112_tm192"),
            )
            for h_sub, exp_tag in c1w_tm128_aot:
                with self.subTest(w25_tm128_aot=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, cs, sn, None, t_shard=_h, row_off=0, h_q_local=8, h_kv_local=1, rpa_layout=True, tm=128,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            pk_aot = (
                (704, "pallas_a1_1way_all_off0_h768_tm768_sm256"),
                (1472, "pallas_a1_1way_all_off0_h1536_tm768_sm256"),
                (3008, "pallas_a1_1way_all_off0_h3072_tm768_sm256"),
                (384, "pallas_a1_1way_all_off0_h384_tm384_sm192"),
                (2112, "pallas_a1_1way_all_off0_h2112_tm192"),
            )
            for h_sub, exp_tag in pk_aot:
                with self.subTest(w25_pk_aot=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, cs, sn, None, t_shard=_h, row_off=0, h_q_local=8, h_kv_local=1, rpa_layout=True,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8320), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            inag_aot = (
                (704, "pallas_a1_1way_all_off0_h768_tm256_rpal_inag_"),
                (1472, "pallas_a1_1way_all_off0_h1536_tm256_rpal_inag_"),
                (3008, "pallas_a1_1way_all_off0_h3072_tm256_rpal_inag_"),
                (2112, "pallas_a1_1way_all_off0_h2304_tm256_rpal_inag_"),
            )
            for h_sub, exp_tag in inag_aot:
                with self.subTest(w25_inag_aot=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, nx, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, cs, sn, None, t_shard=_h, row_off=0, h_q_local=8, h_kv_local=1, rpa_layout=True, tm=128, next_ag_in=nx,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5 + (P("model"),), out_specs=(P(),) * 4, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * 512, 8192), jnp.float8_e4m3fn, sharding=sh16_m),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        # 3. CPU Interpret 0-ULP parity (_allow_pad=True vs False)
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 1)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265201)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                d0 = devs[0]
                tp, k_dim, h_q, h_kv = 2, 128, 2, 2
                q_size = h_q * 64
                n_full = 2 * q_size + 256
                n_qg = 2 * q_size
                for h_sub, tm_v, qg_o, pk_sc in (
                    (288, 256, True, False),
                    (704, 128, False, False),
                    (704, 256, False, True),
                ):
                    with self.subTest(w25_interp=(h_sub, tm_v, qg_o, pk_sc)):
                        in_c = k_dim + 128 if pk_sc else k_dim
                        n_c = n_qg if qg_o else n_full
                        x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, in_c)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), d0)
                        w = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_c)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), d0)
                        ws = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_c)).astype(np.float32)), d0)
                        ang = rng.uniform(0.0, 3.14159, (tp, h_sub, 128)).astype(np.float32)
                        c3, s3 = jax.device_put(jnp.cos(ang), d0), jax.device_put(jnp.sin(ang), d0)
                        for rpa in (False,):
                            rp = kernel_a1.pallas_a1_chunk_1way(
                                x3, w, ws, c3, s3, None, t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv,
                                rpa_layout=rpa, q_gate_only=qg_o, tm=tm_v, _allow_pad=True,
                            )
                            rr = kernel_a1.pallas_a1_chunk_1way(
                                x3, w, ws, c3, s3, None, t_shard=h_sub, row_off=0, h_q_local=h_q, h_kv_local=h_kv,
                                rpa_layout=rpa, q_gate_only=qg_o, tm=tm_v, _allow_pad=False,
                            )
                            self.assertEqual(int(jnp.sum(rp[0].view(jnp.uint16) != rr[0].view(jnp.uint16))), 0)
                            self.assertEqual(int(jnp.sum(rp[1].view(jnp.uint16) != rr[1].view(jnp.uint16))), 0)
                            if not qg_o:
                                self.assertEqual(int(jnp.sum(rp[2].view(jnp.uint8) != rr[2].view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w53_a1_w26_remote_pad_aot_and_interpret(self):
        """Verify w26 mode='remote' outs=None padding for chunk_1way, qg_1way_fkv, qg_1way_fkv_zc + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            c1w_aot = (
                (704, False, "pallas_a1_1way_remote_off0_h768_tm"),
                (1088, False, "pallas_a1_1way_remote_off0_h1152_tm"),
                (1472, False, "pallas_a1_1way_remote_off0_h1536_tm"),
                (3008, False, "pallas_a1_1way_remote_off0_h3072_tm"),
                (576, False, "pallas_a1_1way_remote_off576_h576_tm"),
                (960, False, "pallas_a1_1way_remote_off960_h960_tm"),
                (2112, False, "pallas_a1_1way_remote_off2112_h2112_tm"),
                (1088, True, "pallas_a1_1way_remote_off0_h1152_tm"),
            )
            for h_sub, use_outs, exp_tag in c1w_aot:
                with self.subTest(w26_c1w_rem=(h_sub, use_outs)):
                    def _call(x, w, ws, cs, sn, *o, _h=h_sub, _uo=use_outs):
                        return kernel_a1.pallas_a1_chunk_1way(
                            x, w, ws, cs, sn, o if _uo else None,
                            t_shard=2 * _h, row_off=_h, h_q_local=8, h_kv_local=1,
                            rpa_layout=True, mode="remote",
                        )
                    in_s = (
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    )
                    if use_outs:
                        in_s = in_s + (
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 4, 2, 128), jnp.bfloat16, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 512), jnp.bfloat16, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 4, 128), jnp.float8_e4m3fn, sharding=sh16_rep),
                        )
                    low = jax.jit(
                        jax.shard_map(
                            _call, mesh=mesh16, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(*in_s).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            qg_aot = (
                (704, False, "pallas_a1_fp8_remote_off0_h768_tm", "pallas_a1_zc_fp8_remote_off0_h768_tm"),
                (1472, False, "pallas_a1_fp8_remote_off0_h1536_tm", "pallas_a1_zc_fp8_remote_off0_h1536_tm"),
                (3008, False, "pallas_a1_fp8_remote_off0_h3072_tm", "pallas_a1_zc_fp8_remote_off0_h3072_tm"),
                (576, False, "pallas_a1_fp8_remote_off576_h576_tm", "pallas_a1_zc_fp8_remote_off576_h576_tm"),
                (960, False, "pallas_a1_fp8_remote_off960_h960_tm", "pallas_a1_zc_fp8_remote_off960_h960_tm"),
                (2112, False, "pallas_a1_fp8_remote_off2112_h2112_tm", "pallas_a1_zc_fp8_remote_off2112_h2112_tm"),
                (1472, True, "pallas_a1_s8row_remote_off1472_h1472_tm", "pallas_a1_zc_s8str128_remote_off1472_h1472_tm"),
            )
            for h_sub, is_s8, exp_qgf, exp_qgz in qg_aot:
                in_c = 8320 if is_s8 else 8192
                x_dt = jnp.int8 if is_s8 else jnp.float8_e4m3fn
                with self.subTest(w26_qg_rem=(h_sub, is_s8)):
                    low_f = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _h=h_sub, _s=is_s8: kernel_a1.pallas_a1_qg_1way_fkv(
                                x, None, w, ws, cs, sn, None, s8_packed=_s,
                                t_shard=2 * _h, row_off=_h, h_q_local=8, rpa_layout=True, mode="remote",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, in_c), x_dt, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_qgf, low_f.as_text("stablehlo"))
                    self.assertGreater(low_f.compile().memory_analysis().generated_code_size_in_bytes, 0)

                    low_z = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _h=h_sub, _s=is_s8: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                x, None, w, ws, cs, sn, None, s8_packed=_s, tp_deg=16,
                                t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode="remote",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16 * h_sub, in_c), x_dt, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_qgz.replace(f"_off{h_sub}_", "_off0_"), low_z.as_text("stablehlo"))
                    self.assertGreater(low_z.compile().memory_analysis().generated_code_size_in_bytes, 0)

            low_z2x = jax.jit(
                jax.shard_map(
                    lambda x, w, ws, cs, sn: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                        x, None, w, ws, cs, sn, None, s8_packed=False, tp_deg=16,
                        t_shard=2 * 704, row_off=704, h_q_local=8, rpa_layout=True, mode="remote",
                    )[0],
                    mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((16 * 704, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                jax.ShapeDtypeStruct((16 * 2 * 704, 128), jnp.float32, sharding=sh16_rep),
                jax.ShapeDtypeStruct((16 * 2 * 704, 128), jnp.float32, sharding=sh16_rep),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("pallas_a1_zc_fp8_remote_off0_h768_tm", low_z2x.as_text("stablehlo"))

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265301)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 2, 128, 2, 2, 704
                mesh_cpu = Mesh(np.array(devs[:tp]), ("model",))
                sh_cpu_rep = NamedSharding(mesh_cpu, P())
                q_size = h_q * 64
                n_full, n_qg = 2 * q_size + 256, 2 * q_size
                x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                w_full = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_full)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                ws_full = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_full)).astype(np.float32)), sh_cpu_rep)
                w_qg, ws_qg = jax.device_put(w_full[:, :n_qg], sh_cpu_rep), jax.device_put(ws_full[:, :n_qg], sh_cpu_rep)
                for two_x in (True, False):
                    t_sh = 2 * h_sub if two_x else h_sub
                    r_off = h_sub if two_x else 0
                    ang = rng.uniform(0.0, 3.14159, (tp, t_sh, 128)).astype(np.float32)
                    c3, s3 = jax.device_put(jnp.cos(ang), sh_cpu_rep), jax.device_put(jnp.sin(ang), sh_cpu_rep)

                    def _mask_remote(arr, _r=r_off):
                        me = jax.lax.axis_index("model")
                        m = (jnp.arange(tp) != me)[:, None, None]
                        sl = arr[:, _r : _r + h_sub]
                        return jnp.where(m, sl, jnp.zeros_like(sl))

                    def _run_c1w(pad_on: bool):
                        return jax.shard_map(
                            lambda x, w, ws, c, s, _p=pad_on: tuple(
                                _mask_remote(a) for a in kernel_a1.pallas_a1_chunk_1way(
                                    x, w, ws, c, s, None, t_shard=t_sh, row_off=r_off,
                                    h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, mode="remote", _allow_pad=_p,
                                )
                            ),
                            mesh=mesh_cpu, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )(x3, w_full, ws_full, c3, s3)

                    qp, gp, kvp = _run_c1w(True)
                    qr, gr, kvr = _run_c1w(False)
                    self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(kvp.view(jnp.uint8) != kvr.view(jnp.uint8))), 0)

                    def _run_qgf(pad_on: bool):
                        return jax.shard_map(
                            lambda x, w, ws, c, s, _p=pad_on: tuple(
                                _mask_remote(a) for a in kernel_a1.pallas_a1_qg_1way_fkv(
                                    x, None, w, ws, c, s, None, s8_packed=False,
                                    t_shard=t_sh, row_off=r_off, h_q_local=h_q, rpa_layout=False, mode="remote", _allow_pad=_p,
                                )[0]
                            ),
                            mesh=mesh_cpu, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )(x3, w_qg, ws_qg, c3, s3)

                    qfp, gfp = _run_qgf(True)
                    qfr, gfr = _run_qgf(False)
                    self.assertEqual(int(jnp.sum(qfp.view(jnp.uint16) != qfr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gfp.view(jnp.uint16) != gfr.view(jnp.uint16))), 0)

                    def _run_qgz(pad_on: bool):
                        return jax.shard_map(
                            lambda x, w, ws, c, s, _p=pad_on: tuple(
                                _mask_remote(a.reshape(tp, t_sh, q_size)) for a in kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                    x.reshape(tp * h_sub, k_dim), None, w, ws,
                                    c.reshape(tp * t_sh, 128), s.reshape(tp * t_sh, 128), None,
                                    s8_packed=False, tp_deg=tp, t_shard=t_sh, row_off=r_off,
                                    h_q_local=h_q, rpa_layout=False, mode="remote", _allow_pad=_p,
                                )[0]
                            ),
                            mesh=mesh_cpu, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )(x3, w_qg, ws_qg, c3, s3)

                    qzp, gzp = _run_qgz(True)
                    qzr, gzr = _run_qgz(False)
                    self.assertEqual(int(jnp.sum(qzp.view(jnp.uint16) != qzr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gzp.view(jnp.uint16) != gzr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w54_a1_w27_outs_qgrem_aot_and_interpret(self):
        """Verify w27 outs!=None (c1w, qgf) and c1w q_gate_only mode='remote' padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())

            for mode_s in ("remote", "all"):
                for h_sub, exp_c1w, exp_qgf in (
                    (704, f"pallas_a1_1way_{mode_s}_off0_h768_tm", f"pallas_a1_fp8_{mode_s}_off0_h768_tm"),
                    (1472, f"pallas_a1_1way_{mode_s}_off0_h1536_tm", f"pallas_a1_fp8_{mode_s}_off0_h1536_tm"),
                    (576, f"pallas_a1_1way_{mode_s}_off576_h576_tm", f"pallas_a1_fp8_{mode_s}_off576_h576_tm"),
                    (2112, f"pallas_a1_1way_{mode_s}_off2112_h2112_tm", f"pallas_a1_fp8_{mode_s}_off2112_h2112_tm"),
                ):
                    with self.subTest(w27_outs=(mode_s, h_sub)):
                        low_c = jax.jit(
                            jax.shard_map(
                                lambda x, w, ws, c, s, oq, og, okv, _h=h_sub, _m=mode_s: kernel_a1.pallas_a1_chunk_1way(
                                    x, w, ws, c, s, (oq, og, okv), t_shard=2 * _h, row_off=_h,
                                    h_q_local=8, h_kv_local=1, rpa_layout=True, mode=_m,
                                ),
                                mesh=mesh16, in_specs=(P(),) * 8, out_specs=(P(),) * 3, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 4, 2, 128), jnp.bfloat16, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 512), jnp.bfloat16, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 4, 128), jnp.float8_e4m3fn, sharding=sh16_rep),
                        ).lower(lowering_platforms=("tpu",))
                        self.assertIn(exp_c1w, low_c.as_text("stablehlo"))
                        self.assertGreater(low_c.compile().memory_analysis().generated_code_size_in_bytes, 0)

                        low_f = jax.jit(
                            jax.shard_map(
                                lambda x, w, ws, c, s, oq, og, _h=h_sub, _m=mode_s: kernel_a1.pallas_a1_qg_1way_fkv(
                                    x, None, w, ws, c, s, (oq, og), s8_packed=False, t_shard=2 * _h, row_off=_h,
                                    h_q_local=8, rpa_layout=True, mode=_m,
                                )[0],
                                mesh=mesh16, in_specs=(P(),) * 7, out_specs=(P(),) * 2, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 4, 2, 128), jnp.bfloat16, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 512), jnp.bfloat16, sharding=sh16_rep),
                        ).lower(lowering_platforms=("tpu",))
                        self.assertIn(exp_qgf, low_f.as_text("stablehlo"))
                        self.assertGreater(low_f.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for h_sub, exp_tag in (
                (288, "pallas_a1_1way_remote_off0_h384_tm"),
                (704, "pallas_a1_1way_remote_off0_h768_tm"),
                (448, "pallas_a1_1way_remote_off448_h448_tm"),
                (320, "pallas_a1_1way_remote_off320_h320_tm"),
                (960, "pallas_a1_1way_remote_off960_h960_tm"),
            ):
                with self.subTest(w27_qgrem=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=2 * _h, row_off=_h,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=True, mode="remote",
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265401)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 2, 128, 2, 2, 704
                mesh_cpu = Mesh(np.array(devs[:tp]), ("model",))
                sh_cpu_rep = NamedSharding(mesh_cpu, P())
                q_size = h_q * 64
                n_full, n_qg = 2 * q_size + 256, 2 * q_size
                x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                w_full = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_full)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                ws_full = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_full)).astype(np.float32)), sh_cpu_rep)
                w_qg, ws_qg = jax.device_put(w_full[:, :n_qg], sh_cpu_rep), jax.device_put(ws_full[:, :n_qg], sh_cpu_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, 2 * h_sub, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh_cpu_rep), jax.device_put(jnp.sin(ang), sh_cpu_rep)
                oq_i = jax.device_put(jnp.ones((tp, 2 * h_sub, q_size), jnp.bfloat16) * jnp.bfloat16(0.25), sh_cpu_rep)
                og_i = jax.device_put(jnp.ones((tp, 2 * h_sub, q_size), jnp.bfloat16) * jnp.bfloat16(0.5), sh_cpu_rep)
                okv_i = jax.device_put(jnp.ones((tp, 2 * h_sub, 2 * h_kv * 64), jnp.float8_e4m3fn), sh_cpu_rep)

                for mode_s in ("remote", "all"):
                    def _run_c1w_outs(pad_on: bool, _m=mode_s):
                        return jax.shard_map(
                            lambda x, w, ws, c, s, oq, og, okv, _p=pad_on: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, (oq, og, okv), t_shard=2 * h_sub, row_off=h_sub,
                                h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, mode=_m, _allow_pad=_p,
                            ),
                            mesh=mesh_cpu, in_specs=(P(),) * 8, out_specs=(P(),) * 3, check_vma=False,
                        )(x3, w_full, ws_full, c3, s3, oq_i, og_i, okv_i)

                    qp, gp, kvp = _run_c1w_outs(True)
                    qr, gr, kvr = _run_c1w_outs(False)
                    self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(kvp.view(jnp.uint8) != kvr.view(jnp.uint8))), 0)

                    def _run_qgf_outs(pad_on: bool, _m=mode_s):
                        return jax.shard_map(
                            lambda x, w, ws, c, s, oq, og, _p=pad_on: kernel_a1.pallas_a1_qg_1way_fkv(
                                x, None, w, ws, c, s, (oq, og), s8_packed=False, t_shard=2 * h_sub, row_off=h_sub,
                                h_q_local=h_q, rpa_layout=False, mode=_m, _allow_pad=_p,
                            )[0],
                            mesh=mesh_cpu, in_specs=(P(),) * 7, out_specs=(P(),) * 2, check_vma=False,
                        )(x3, w_qg, ws_qg, c3, s3, oq_i, og_i)

                    qfp, gfp = _run_qgf_outs(True)
                    qfr, gfr = _run_qgf_outs(False)
                    self.assertEqual(int(jnp.sum(qfp.view(jnp.uint16) != qfr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gfp.view(jnp.uint16) != gfr.view(jnp.uint16))), 0)

                def _run_qgrem(pad_on: bool):
                    def _mask_rem(a):
                        me = jax.lax.axis_index("model")
                        m = (jnp.arange(tp) != me)[:, None, None]
                        sl = a[:, h_sub:]
                        return jnp.where(m, sl, jnp.zeros_like(sl))
                    return jax.shard_map(
                        lambda x, w, ws, c, s, _p=pad_on: tuple(
                            _mask_rem(a) for a in kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=2 * h_sub, row_off=h_sub,
                                h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, q_gate_only=True, mode="remote", _allow_pad=_p,
                            )
                        ),
                        mesh=mesh_cpu, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                    )(x3, w_qg, ws_qg, c3, s3)

                qgp, ggp = _run_qgrem(True)
                qgr, ggr = _run_qgrem(False)
                self.assertEqual(int(jnp.sum(qgp.view(jnp.uint16) != qgr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(ggp.view(jnp.uint16) != ggr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w55_a1_w28_qgf_fkv_aot_and_interpret(self):
        """Verify w28 qg_1way_fkv kv_local!=None padding (outs=None and outs!=None) + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())

            for mode_s in ("remote", "all"):
                for h_sub, use_outs, is_s8, exp_tag in (
                    (704, False, False, f"pallas_a1_fp8_{mode_s}_off0_h768_tm"),
                    (1472, False, False, f"pallas_a1_fp8_{mode_s}_off0_h1536_tm"),
                    (3008, True, False, f"pallas_a1_fp8_{mode_s}_off0_h3072_tm"),
                    (576, False, False, f"pallas_a1_fp8_{mode_s}_off0_h576_tm"),
                    (960, True, False, f"pallas_a1_fp8_{mode_s}_off960_h960_tm"),
                    (2112, False, False, f"pallas_a1_fp8_{mode_s}_off0_h2112_tm"),
                    (1472, False, True, f"pallas_a1_s8row_{mode_s}_off0_h1472_tm"),
                ):
                    in_c = 8320 if is_s8 else 8192
                    x_dt = jnp.int8 if is_s8 else jnp.float8_e4m3fn
                    t_sh = 2 * h_sub if use_outs else h_sub
                    r_off = h_sub if use_outs else 0
                    with self.subTest(w28_qgf_fkv=(mode_s, h_sub, use_outs, is_s8)):
                        def _call(x, w, ws, cs, sn, kvl, *o, _h=h_sub, _ts=t_sh, _ro=r_off, _m=mode_s, _uo=use_outs, _s8=is_s8):
                            (q, g), kv_out = kernel_a1.pallas_a1_qg_1way_fkv(
                                x, None, w, ws, cs, sn, o if _uo else None,
                                kv_local=kvl, s8_packed=_s8, t_shard=_ts, row_off=_ro,
                                h_q_local=8, rpa_layout=True, mode=_m,
                            )
                            return q, g, kv_out
                        in_s = (
                            jax.ShapeDtypeStruct((16, h_sub, in_c), x_dt, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, t_sh, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, t_sh, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, h_sub, 4, 128), jnp.float8_e4m3fn, sharding=sh16_rep),
                        )
                        if use_outs:
                            in_s = in_s + (
                                jax.ShapeDtypeStruct((16, t_sh, 4, 2, 128), jnp.bfloat16, sharding=sh16_rep),
                                jax.ShapeDtypeStruct((16, t_sh, 512), jnp.bfloat16, sharding=sh16_rep),
                            )
                        low = jax.jit(
                            jax.shard_map(
                                _call, mesh=mesh16, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 3, check_vma=False,
                            )
                        ).trace(*in_s).lower(lowering_platforms=("tpu",))
                        hlo = low.as_text("stablehlo")
                        self.assertIn(exp_tag, hlo)
                        self.assertIn("_fkv_rpal", hlo)
                        self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265501)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 2, 128, 2, 2, 704
                mesh_cpu = Mesh(np.array(devs[:tp]), ("model",))
                sh_cpu_rep = NamedSharding(mesh_cpu, P())
                q_size = h_q * 64
                n_qg = 2 * q_size
                x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                kvl = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, 2 * h_kv * 64)) * 0.25).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                w_qg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_qg)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                ws_qg = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_qg)).astype(np.float32)), sh_cpu_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, 2 * h_sub, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh_cpu_rep), jax.device_put(jnp.sin(ang), sh_cpu_rep)
                oq_i = jax.device_put(jnp.ones((tp, 2 * h_sub, q_size), jnp.bfloat16) * jnp.bfloat16(0.25), sh_cpu_rep)
                og_i = jax.device_put(jnp.ones((tp, 2 * h_sub, q_size), jnp.bfloat16) * jnp.bfloat16(0.5), sh_cpu_rep)

                def _run_fkv(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, kv_in, oq, og, _p=pad_on: (
                            lambda r: (r[0][0], r[0][1], r[1])
                        )(
                            kernel_a1.pallas_a1_qg_1way_fkv(
                                x, None, w, ws, c, s, (oq, og), kv_local=kv_in, s8_packed=False,
                                t_shard=2 * h_sub, row_off=h_sub, h_q_local=h_q, rpa_layout=False, mode="remote", _allow_pad=_p,
                            )
                        ),
                        mesh=mesh_cpu, in_specs=(P(),) * 8, out_specs=(P(),) * 3, check_vma=False,
                    )(x3, w_qg, ws_qg, c3, s3, kvl, oq_i, og_i)

                qp, gp, kvp = _run_fkv(True)
                qr, gr, kvr = _run_fkv(False)
                self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kvp.view(jnp.uint8) != kvr.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w56_a1_w29_qg1_fkv_aot_and_interpret(self):
        """Verify w29 qg_1way_fkv_zc kv_local!=None 1x padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())

            for mode_s in ("remote", "all"):
                for h_sub, is_s8, exp_tag in (
                    (704, False, f"pallas_a1_zc_fp8_{mode_s}_off0_h768_tm"),
                    (1472, False, f"pallas_a1_zc_fp8_{mode_s}_off0_h1536_tm"),
                    (3008, False, f"pallas_a1_zc_fp8_{mode_s}_off0_h3072_tm"),
                    (576, False, f"pallas_a1_zc_fp8_{mode_s}_off0_h576_tm"),
                    (960, False, f"pallas_a1_zc_fp8_{mode_s}_off0_h960_tm"),
                    (2112, False, f"pallas_a1_zc_fp8_{mode_s}_off0_h2112_tm"),
                    (1472, True, f"pallas_a1_zc_s8str128_{mode_s}_off0_h1472_tm"),
                ):
                    in_c = 8320 if is_s8 else 8192
                    x_dt = jnp.int8 if is_s8 else jnp.float8_e4m3fn
                    with self.subTest(w29_qg1_fkv=(mode_s, h_sub, is_s8)):
                        def _call(x, w, ws, cs, sn, kvl, _h=h_sub, _m=mode_s, _s8=is_s8):
                            (q, g), kv_out = kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                x, None, w, ws, cs, sn, None, kv_local=kvl, s8_packed=_s8,
                                tp_deg=16, t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode=_m,
                            )
                            return q, g, kv_out
                        low = jax.jit(
                            jax.shard_map(
                                _call, mesh=mesh16, in_specs=(P(),) * 6, out_specs=(P(),) * 3, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((16 * h_sub, in_c), x_dt, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, h_sub, 4, 128), jnp.float8_e4m3fn, sharding=sh16_rep),
                        ).lower(lowering_platforms=("tpu",))
                        hlo = low.as_text("stablehlo")
                        self.assertIn(exp_tag, hlo)
                        self.assertIn("_fkv", hlo)
                        self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265601)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 2, 128, 2, 2, 704
                mesh_cpu = Mesh(np.array(devs[:tp]), ("model",))
                sh_cpu_rep = NamedSharding(mesh_cpu, P())
                q_size = h_q * 64
                n_qg = 2 * q_size
                x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                kvl = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, 2 * h_kv * 64)) * 0.25).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                w_qg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_qg)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                ws_qg = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_qg)).astype(np.float32)), sh_cpu_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, h_sub, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh_cpu_rep), jax.device_put(jnp.sin(ang), sh_cpu_rep)

                def _run_fkv_zc(pad_on: bool):
                    def _mask_rem(a):
                        me = jax.lax.axis_index("model")
                        m = (jnp.arange(tp) != me)[:, None, None]
                        return jnp.where(m, a.reshape(tp, h_sub, q_size), jnp.zeros((tp, h_sub, q_size), a.dtype))
                    return jax.shard_map(
                        lambda x, w, ws, c, s, kv_in, _p=pad_on: (
                            lambda r: (_mask_rem(r[0][0]), _mask_rem(r[0][1]), r[1])
                        )(
                            kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                x.reshape(tp * h_sub, k_dim), None, w, ws,
                                c.reshape(tp * h_sub, 128), s.reshape(tp * h_sub, 128), None,
                                kv_local=kv_in, s8_packed=False, tp_deg=tp, t_shard=h_sub, row_off=0,
                                h_q_local=h_q, rpa_layout=False, mode="remote", _allow_pad=_p,
                            )
                        ),
                        mesh=mesh_cpu, in_specs=(P(),) * 6, out_specs=(P(),) * 3, check_vma=False,
                    )(x3, w_qg, ws_qg, c3, s3, kvl)

                qp, gp, kvp = _run_fkv_zc(True)
                qr, gr, kvr = _run_fkv_zc(False)
                self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kvp.view(jnp.uint8) != kvr.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w57_a1_w30_c1wqg_outs_aot_and_interpret(self):
        """Verify w30 chunk_1way q_gate_only=True outs!=None padding (all/remote) + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())

            for mode_s in ("remote", "all"):
                for h_sub, exp_tag in (
                    (288, f"pallas_a1_1way_{mode_s}_off0_h384_tm"),
                    (704, f"pallas_a1_1way_{mode_s}_off0_h768_tm"),
                    (1472, f"pallas_a1_1way_{mode_s}_off0_h1536_tm"),
                    (320, f"pallas_a1_1way_{mode_s}_off320_h320_tm"),
                    (448, f"pallas_a1_1way_{mode_s}_off448_h448_tm"),
                    (960, f"pallas_a1_1way_{mode_s}_off960_h960_tm"),
                    (2112, f"pallas_a1_1way_{mode_s}_off2112_h2112_tm"),
                ):
                    with self.subTest(w30_qg_outs=(mode_s, h_sub)):
                        low = jax.jit(
                            jax.shard_map(
                                lambda x, w, ws, c, s, oq, og, _h=h_sub, _m=mode_s: kernel_a1.pallas_a1_chunk_1way(
                                    x, w, ws, c, s, (oq, og), t_shard=2 * _h, row_off=_h,
                                    h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=True, mode=_m,
                                ),
                                mesh=mesh16, in_specs=(P(),) * 7, out_specs=(P(),) * 2, check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 4, 2, 128), jnp.bfloat16, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16, 2 * h_sub, 512), jnp.bfloat16, sharding=sh16_rep),
                        ).lower(lowering_platforms=("tpu",))
                        self.assertIn(exp_tag, low.as_text("stablehlo"))
                        self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265701)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 2, 128, 2, 2, 704
                mesh_cpu = Mesh(np.array(devs[:tp]), ("model",))
                sh_cpu_rep = NamedSharding(mesh_cpu, P())
                q_size = h_q * 64
                n_qg = 2 * q_size
                x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                w_qg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_qg)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                ws_qg = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_qg)).astype(np.float32)), sh_cpu_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, 2 * h_sub, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh_cpu_rep), jax.device_put(jnp.sin(ang), sh_cpu_rep)
                oq_i = jax.device_put(jnp.ones((tp, 2 * h_sub, q_size), jnp.bfloat16) * jnp.bfloat16(0.25), sh_cpu_rep)
                og_i = jax.device_put(jnp.ones((tp, 2 * h_sub, q_size), jnp.bfloat16) * jnp.bfloat16(0.5), sh_cpu_rep)
                for mode_s in ("remote", "all"):
                    def _run_qg(pad_on: bool, _m=mode_s):
                        return jax.shard_map(
                            lambda x, w, ws, c, s, oq, og, _p=pad_on: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, (oq, og), t_shard=2 * h_sub, row_off=h_sub,
                                h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, q_gate_only=True, mode=_m, _allow_pad=_p,
                            ),
                            mesh=mesh_cpu, in_specs=(P(),) * 7, out_specs=(P(),) * 2, check_vma=False,
                        )(x3, w_qg, ws_qg, c3, s3, oq_i, og_i)

                    qp, gp = _run_qg(True)
                    qr, gr = _run_qg(False)
                    self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w58_a1_w31_all2x_aot_and_interpret(self):
        """Verify w31 mode='all' row_off!=0/2x outs=None padding (c1w, c1wqg, qgf, qgf_fkv) + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())

            for h_sub, exp_c1w, exp_qgf in (
                (704, "pallas_a1_1way_all_off0_h768_tm", "pallas_a1_fp8_all_off0_h768_tm"),
                (1472, "pallas_a1_1way_all_off0_h1536_tm", "pallas_a1_fp8_all_off0_h1536_tm"),
                (576, "pallas_a1_1way_all_off576_h576_tm", "pallas_a1_fp8_all_off576_h576_tm"),
                (2112, "pallas_a1_1way_all_off2112_h2112_tm", "pallas_a1_fp8_all_off2112_h2112_tm"),
            ):
                with self.subTest(w31_all2x=h_sub):
                    low_c = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=2 * _h, row_off=_h,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, mode="all",
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_c1w, low_c.as_text("stablehlo"))
                    self.assertGreater(low_c.compile().memory_analysis().generated_code_size_in_bytes, 0)

                    low_f = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, kvl, _h=h_sub: (
                                lambda r: (r[0][0], r[0][1], r[1])
                            )(
                                kernel_a1.pallas_a1_qg_1way_fkv(
                                    x, None, w, ws, c, s, None, kv_local=kvl, s8_packed=False,
                                    t_shard=2 * _h, row_off=_h, h_q_local=8, rpa_layout=True, mode="all",
                                )
                            ),
                            mesh=mesh16, in_specs=(P(),) * 6, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 4, 128), jnp.float8_e4m3fn, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_qgf, low_f.as_text("stablehlo"))
                    self.assertGreater(low_f.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265801)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 2, 128, 2, 2, 704
                mesh_cpu = Mesh(np.array(devs[:tp]), ("model",))
                sh_cpu_rep = NamedSharding(mesh_cpu, P())
                q_size = h_q * 64
                n_full, n_qg = 2 * q_size + 256, 2 * q_size
                x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                kvl = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, 2 * h_kv * 64)) * 0.25).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                w_full = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_full)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_rep)
                ws_full = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_full)).astype(np.float32)), sh_cpu_rep)
                w_qg, ws_qg = jax.device_put(w_full[:, :n_qg], sh_cpu_rep), jax.device_put(ws_full[:, :n_qg], sh_cpu_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, 2 * h_sub, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh_cpu_rep), jax.device_put(jnp.sin(ang), sh_cpu_rep)

                for qg_o in (False, True):
                    w_u, ws_u = (w_qg, ws_qg) if qg_o else (w_full, ws_full)
                    n_o = 2 if qg_o else 3
                    def _run_c(pad_on: bool, _qo=qg_o):
                        return jax.shard_map(
                            lambda x, w, ws, c, s, _p=pad_on: tuple(
                                a[:, h_sub:] for a in kernel_a1.pallas_a1_chunk_1way(
                                    x, w, ws, c, s, None, t_shard=2 * h_sub, row_off=h_sub,
                                    h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, q_gate_only=_qo, mode="all", _allow_pad=_p,
                                )
                            ),
                            mesh=mesh_cpu, in_specs=(P(),) * 5, out_specs=(P(),) * n_o, check_vma=False,
                        )(x3, w_u, ws_u, c3, s3)
                    rp = _run_c(True)
                    rr = _run_c(False)
                    self.assertEqual(int(jnp.sum(rp[0].view(jnp.uint16) != rr[0].view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(rp[1].view(jnp.uint16) != rr[1].view(jnp.uint16))), 0)
                    if not qg_o:
                        self.assertEqual(int(jnp.sum(rp[2].view(jnp.uint8) != rr[2].view(jnp.uint8))), 0)

                def _run_f(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, kv_in, _p=pad_on: (
                            lambda r: (r[0][0][:, h_sub:], r[0][1][:, h_sub:], r[1])
                        )(
                            kernel_a1.pallas_a1_qg_1way_fkv(
                                x, None, w, ws, c, s, None, kv_local=kv_in, s8_packed=False,
                                t_shard=2 * h_sub, row_off=h_sub, h_q_local=h_q, rpa_layout=False, mode="all", _allow_pad=_p,
                            )
                        ),
                        mesh=mesh_cpu, in_specs=(P(),) * 6, out_specs=(P(),) * 3, check_vma=False,
                    )(x3, w_qg, ws_qg, c3, s3, kvl)

                qfp, gfp, kvfp = _run_f(True)
                qfr, gfr, kvfr = _run_f(False)
                self.assertEqual(int(jnp.sum(qfp.view(jnp.uint16) != qfr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gfp.view(jnp.uint16) != gfr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kvfp.view(jnp.uint8) != kvfr.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w59_a1_w32_qg_pk_inag_c1wzc2x_aot_and_interpret(self):
        """Verify w32 c1w qg+pk_sc, c1w qg+next_ag_in, and c1wzc 2x outs=None padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            sh16_m = NamedSharding(mesh16, P("model", None))
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())

            for h_sub, exp_tag in (
                (288, "pallas_a1_1way_all_off0_h384_tm"),
                (704, "pallas_a1_1way_all_off0_h768_tm"),
                (1472, "pallas_a1_1way_all_off0_h1536_tm"),
                (448, "pallas_a1_1way_all_off0_h448_tm"),
                (960, "pallas_a1_1way_all_off0_h960_tm"),
            ):
                with self.subTest(w32_qg_pk=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=True,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8320), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for h_sub, exp_tag in (
                (1216, "pallas_a1_1way_all_off0_h1280_tm256_rpal_inag_"),
                (1472, "pallas_a1_1way_all_off0_h1536_tm256_rpal_inag_"),
                (3008, "pallas_a1_1way_all_off0_h3072_tm256_rpal_inag_"),
                (704, "pallas_a1_1way_all_off0_h704_tm64_rpal_inag_"),
                (1088, "pallas_a1_1way_all_off0_h1088_tm64_rpal_inag_"),
            ):
                with self.subTest(w32_qg_inag=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, nx, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=True, next_ag_in=nx,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5 + (P("model"),), out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * 512, 8192), jnp.float8_e4m3fn, sharding=sh16_m),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for h_sub, exp_tag in (
                (1088, "pallas_a1_1way_zc_off0_h1152_tm"),
                (1472, "pallas_a1_1way_zc_off0_h1536_tm"),
                (3008, "pallas_a1_1way_zc_off0_h3072_tm"),
                (704, "pallas_a1_1way_zc_off704_h704_tm704"),
            ):
                with self.subTest(w32_c1wzc2x=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_chunk_1way_zc(
                                x, w, ws, c, s, None, valid_tokens_1d=None, tp_deg=8,
                                t_shard=2 * _h, row_off=_h, h_q_local=16, h_kv_local=2, rpa_layout=True,
                            ),
                            mesh=mesh8, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8192, 2304), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, 2304), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * 2 * h_sub, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * 2 * h_sub, 128), jnp.float32, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 4)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20265901)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                k_dim, h_q, h_kv = 128, 2, 2
                q_size = h_q * 64
                n_full, n_qg = 2 * q_size + 256, 2 * q_size

                # 1) c1w q_gate_only=True + has_packed_f8_sc=True (tp=2, h_sub=288)
                mesh2 = Mesh(np.array(devs[:2]), ("model",))
                sh2_rep = NamedSharding(mesh2, P())
                h_pk = 288
                x_pk = jax.device_put(
                    jnp.concatenate([
                        jnp.asarray((rng.standard_normal((2, h_pk, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn),
                        jnp.full((2, h_pk, 128), 0.25, dtype=jnp.float8_e4m3fn),
                    ], axis=2),
                    sh2_rep,
                )
                w_qg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_qg)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                ws_qg = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_qg)).astype(np.float32)), sh2_rep)
                ang_pk = rng.uniform(0.0, 3.14159, (2, h_pk, 128)).astype(np.float32)
                c_pk, s_pk = jax.device_put(jnp.cos(ang_pk), sh2_rep), jax.device_put(jnp.sin(ang_pk), sh2_rep)

                def _run_qg_pk(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, _p=pad_on: kernel_a1.pallas_a1_chunk_1way(
                            x, w, ws, c, s, None, t_shard=h_pk, row_off=0,
                            h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, q_gate_only=True, _allow_pad=_p,
                        ),
                        mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                    )(x_pk, w_qg, ws_qg, c_pk, s_pk)

                qp, gp = _run_qg_pk(True)
                qr, gr = _run_qg_pk(False)
                self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)

                # 2) c1wzc 2x outs=None (tp=2, h_sub=1088)
                h_zc = 1088
                x_zc = jax.device_put(jnp.asarray((rng.standard_normal((2 * h_zc, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                w_full = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_full)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                ws_full = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_full)).astype(np.float32)), sh2_rep)
                ang_zc = rng.uniform(0.0, 3.14159, (2 * 2 * h_zc, 128)).astype(np.float32)
                c_zc, s_zc = jax.device_put(jnp.cos(ang_zc), sh2_rep), jax.device_put(jnp.sin(ang_zc), sh2_rep)

                def _run_zc2x(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, _p=pad_on: tuple(
                            a.reshape(2, 2 * h_zc, *a.shape[1:])[:, h_zc:]
                            for a in kernel_a1.pallas_a1_chunk_1way_zc(
                                x, w, ws, c, s, None, valid_tokens_1d=None, tp_deg=2,
                                t_shard=2 * h_zc, row_off=h_zc, h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, _allow_pad=_p,
                            )
                        ),
                        mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                    )(x_zc, w_full, ws_full, c_zc, s_zc)

                qzp, gzp, kvzp = _run_zc2x(True)
                qzr, gzr, kvzr = _run_zc2x(False)
                self.assertEqual(int(jnp.sum(qzp.view(jnp.uint16) != qzr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gzp.view(jnp.uint16) != gzr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kvzp.view(jnp.uint8) != kvzr.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w60_a1_w33_h288_qgf_h448_aot_and_interpret(self):
        """Verify w33 h_sub=288 (c1w, qgf, qg1zc) and qgf h_sub=448 padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            sh16_m = NamedSharding(mesh16, P("model", None))

            # 1) c1w (not q_gate_only): h288 pk, remote, all2x, inag->384; guard h448 native
            for h_sub, pk, two_x, exp_tag in (
                (288, True, False, "pallas_a1_1way_all_off0_h384_tm"),
                (288, False, True, "pallas_a1_1way_all_off0_h384_tm"),
                (448, True, False, "pallas_a1_1way_all_off0_h448_tm"),
            ):
                in_c = 8320 if pk else 8192
                t_sh = 2 * h_sub if two_x else h_sub
                r_off = h_sub if two_x else 0
                with self.subTest(w33_c1w=(h_sub, pk, two_x)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub, _ts=t_sh, _ro=r_off: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_ts, row_off=_ro,
                                h_q_local=8, h_kv_local=1, rpa_layout=True,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, in_c), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, t_sh, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, t_sh, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for qgo, h_sub, exp_tag in (
                (False, 288, "pallas_a1_1way_all_off0_h384_tm192_rpal_inag_"),
                (True, 288, "pallas_a1_1way_all_off0_h384_tm192_rpal_inag_"),
                (True, 448, "pallas_a1_1way_all_off0_h448_tm64_rpal_inag_"),
            ):
                n_w = 1024 if qgo else 1152
                n_o = 3 if qgo else 4
                with self.subTest(w33_inag=(qgo, h_sub)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, nx, _h=h_sub, _qo=qgo: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=_qo, next_ag_in=nx,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5 + (P("model"),), out_specs=(P(),) * n_o, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, n_w), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, n_w), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * 512, 8192), jnp.float8_e4m3fn, sharding=sh16_m),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2) qgf h288->384, h448->512 & qg1zc h288->384 (guard h448 native on qg1zc)
            for h_sub, exp_qgf, exp_qgz in (
                (288, "pallas_a1_fp8_remote_off0_h384_tm", "pallas_a1_zc_fp8_remote_off0_h384_tm"),
                (448, "pallas_a1_fp8_remote_off0_h512_tm", "pallas_a1_zc_fp8_remote_off0_h448_tm"),
            ):
                with self.subTest(w33_qg=(h_sub,)):
                    low_f = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, kvl, _h=h_sub: (
                                lambda r: (r[0][0], r[0][1], r[1])
                            )(
                                kernel_a1.pallas_a1_qg_1way_fkv(
                                    x, None, w, ws, c, s, None, kv_local=kvl, s8_packed=False,
                                    t_shard=2 * _h, row_off=_h, h_q_local=8, rpa_layout=True, mode="remote",
                                )
                            ),
                            mesh=mesh16, in_specs=(P(),) * 6, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 2 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 4, 128), jnp.float8_e4m3fn, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_qgf, low_f.as_text("stablehlo"))
                    self.assertGreater(low_f.compile().memory_analysis().generated_code_size_in_bytes, 0)

                    low_z = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                x, None, w, ws, c, s, None, s8_packed=False, tp_deg=16,
                                t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode="remote",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_qgz, low_z.as_text("stablehlo"))
                    self.assertGreater(low_z.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20266001)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv = 2, 128, 2, 2
                mesh2 = Mesh(np.array(devs[:tp]), ("model",))
                sh2_rep = NamedSharding(mesh2, P())
                q_size = h_q * 64
                n_full, n_qg = 2 * q_size + 256, 2 * q_size
                for h_sub in (288, 448):
                    x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                    w_full = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_full)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                    ws_full = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_full)).astype(np.float32)), sh2_rep)
                    w_qg, ws_qg = jax.device_put(w_full[:, :n_qg], sh2_rep), jax.device_put(ws_full[:, :n_qg], sh2_rep)
                    ang = rng.uniform(0.0, 3.14159, (tp, h_sub, 128)).astype(np.float32)
                    c3, s3 = jax.device_put(jnp.cos(ang), sh2_rep), jax.device_put(jnp.sin(ang), sh2_rep)

                    def _run_qgf(pad_on: bool):
                        return jax.shard_map(
                            lambda x, w, ws, c, s, _p=pad_on, _h=h_sub: kernel_a1.pallas_a1_qg_1way_fkv(
                                x, None, w, ws, c, s, None, s8_packed=False,
                                t_shard=_h, row_off=0, h_q_local=h_q, rpa_layout=False, mode="all", _allow_pad=_p,
                            )[0],
                            mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )(x3, w_qg, ws_qg, c3, s3)

                    qp, gp = _run_qgf(True)
                    qr, gr = _run_qgf(False)
                    self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                    self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)

                    if h_sub == 288:
                        def _run_c1w(pad_on: bool):
                            return jax.shard_map(
                                lambda x, w, ws, c, s, _p=pad_on: kernel_a1.pallas_a1_chunk_1way(
                                    x, w, ws, c, s, None, t_shard=2 * 288, row_off=288,
                                    h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, mode="all", _allow_pad=_p,
                                ),
                                mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                            )(x3, w_full, ws_full, jnp.concatenate([c3, c3], axis=1), jnp.concatenate([s3, s3], axis=1))

                        cp, gp_c, kvp = _run_c1w(True)
                        cr, gr_c, kvr = _run_c1w(False)
                        self.assertEqual(int(jnp.sum(cp[:, 288:].view(jnp.uint16) != cr[:, 288:].view(jnp.uint16))), 0)
                        self.assertEqual(int(jnp.sum(gp_c[:, 288:].view(jnp.uint16) != gr_c[:, 288:].view(jnp.uint16))), 0)
                        self.assertEqual(int(jnp.sum(kvp[:, 288:].view(jnp.uint8) != kvr[:, 288:].view(jnp.uint8))), 0)

                        def _run_qg1zc(pad_on: bool):
                            return jax.shard_map(
                                lambda x, w, ws, c, s, _p=pad_on: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                    x.reshape(tp * 288, k_dim), None, w, ws,
                                    c.reshape(tp * 288, 128), s.reshape(tp * 288, 128), None,
                                    s8_packed=False, tp_deg=tp, t_shard=288, row_off=0,
                                    h_q_local=h_q, rpa_layout=False, mode="all", _allow_pad=_p,
                                )[0],
                                mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                            )(x3, w_qg, ws_qg, c3, s3)

                        zp, gzp = _run_qg1zc(True)
                        zr, gzr = _run_qg1zc(False)
                        self.assertEqual(int(jnp.sum(zp.view(jnp.uint16) != zr.view(jnp.uint16))), 0)
                        self.assertEqual(int(jnp.sum(gzp.view(jnp.uint16) != gzr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w61_a1_w34_pad32_832_unified_aot_and_interpret(self):
        """Verify w34 unified tm_eff < 128 padding across %64==32 and h_sub=832 + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())

            # 1) c1w pk + guards (352->384, 416->448, 544->576, 736->768, 832->896, 1504->1536; guards 480/672/800/1120/1440)
            for h_sub, exp_tag in (
                (352, "pallas_a1_1way_all_off0_h384_tm"),
                (416, "pallas_a1_1way_all_off0_h448_tm"),
                (544, "pallas_a1_1way_all_off0_h576_tm"),
                (736, "pallas_a1_1way_all_off0_h768_tm"),
                (832, "pallas_a1_1way_all_off0_h896_tm"),
                (1504, "pallas_a1_1way_all_off0_h1536_tm"),
                (480, "pallas_a1_1way_all_off0_h480_tm160"),
                (672, "pallas_a1_1way_all_off0_h672_tm224"),
                (800, "pallas_a1_1way_all_off0_h800_tm160"),
                (1440, "pallas_a1_1way_all_off0_h1440_tm160"),
            ):
                with self.subTest(w34_c1w_pk=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8320), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 2) c1w qg 1x & TP=8 c1w 1x
            for h_sub, exp_tag in (
                (352, "pallas_a1_1way_all_off0_h384_tm384"),
                (736, "pallas_a1_1way_all_off0_h768_tm768"),
                (832, "pallas_a1_1way_all_off0_h896_tm896"),
                (1504, "pallas_a1_1way_all_off0_h1536_tm1536"),
            ):
                with self.subTest(w34_qg1x=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=True,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for h_sub, exp_tag in (
                (544, "pallas_a1_1way_all_off0_h576_tm576"),
                (1504, "pallas_a1_1way_all_off0_h1536_tm"),
            ):
                with self.subTest(w34_tp8_1x=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=16, h_kv_local=2, rpa_layout=True,
                            ),
                            mesh=mesh8, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8192, 2304), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, 2304), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8, h_sub, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8, h_sub, 128), jnp.float32, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            # 3) qgf & qg1zc (%64==32 + 832 + guards)
            for h_sub, exp_qgf, exp_qgz in (
                (352, "pallas_a1_fp8_all_off0_h384_tm", "pallas_a1_zc_fp8_all_off0_h384_tm"),
                (480, "pallas_a1_fp8_all_off0_h512_tm", "pallas_a1_zc_fp8_all_off0_h480_tm"),
                (800, "pallas_a1_fp8_all_off0_h896_tm", "pallas_a1_zc_fp8_all_off0_h800_tm"),
                (832, "pallas_a1_fp8_all_off0_h1024_tm", "pallas_a1_zc_fp8_all_off0_h832_tm"),
                (1504, "pallas_a1_fp8_all_off0_h1536_tm", "pallas_a1_zc_fp8_all_off0_h1536_tm"),
            ):
                with self.subTest(w34_qg=h_sub):
                    low_f = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_qg_1way_fkv(
                                x, None, w, ws, c, s, None, s8_packed=False,
                                t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode="all",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_qgf, low_f.as_text("stablehlo"))
                    self.assertGreater(low_f.compile().memory_analysis().generated_code_size_in_bytes, 0)

                    low_z = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                x, None, w, ws, c, s, None, s8_packed=False, tp_deg=16,
                                t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode="all",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_qgz, low_z.as_text("stablehlo"))
                    self.assertGreater(low_z.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20266101)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 2, 128, 2, 2, 352
                mesh2 = Mesh(np.array(devs[:tp]), ("model",))
                sh2_rep = NamedSharding(mesh2, P())
                q_size = h_q * 64
                n_full, n_qg = 2 * q_size + 256, 2 * q_size
                x3 = jax.device_put(jnp.asarray((rng.standard_normal((tp, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                w_full = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_full)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                ws_full = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_full)).astype(np.float32)), sh2_rep)
                w_qg, ws_qg = jax.device_put(w_full[:, :n_qg], sh2_rep), jax.device_put(ws_full[:, :n_qg], sh2_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, h_sub, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh2_rep), jax.device_put(jnp.sin(ang), sh2_rep)

                def _run_c1w(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, _p=pad_on: kernel_a1.pallas_a1_chunk_1way(
                            x, w, ws, c, s, None, t_shard=2 * h_sub, row_off=h_sub,
                            h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, mode="all", _allow_pad=_p,
                        ),
                        mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                    )(x3, w_full, ws_full, jnp.concatenate([c3, c3], axis=1), jnp.concatenate([s3, s3], axis=1))

                cp, gp_c, kvp = _run_c1w(True)
                cr, gr_c, kvr = _run_c1w(False)
                self.assertEqual(int(jnp.sum(cp[:, h_sub:].view(jnp.uint16) != cr[:, h_sub:].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gp_c[:, h_sub:].view(jnp.uint16) != gr_c[:, h_sub:].view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kvp[:, h_sub:].view(jnp.uint8) != kvr[:, h_sub:].view(jnp.uint8))), 0)

                def _run_qgf(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, _p=pad_on: kernel_a1.pallas_a1_qg_1way_fkv(
                            x, None, w, ws, c, s, None, s8_packed=False,
                            t_shard=h_sub, row_off=0, h_q_local=h_q, rpa_layout=False, mode="all", _allow_pad=_p,
                        )[0],
                        mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                    )(x3, w_qg, ws_qg, c3, s3)

                fp, gfp = _run_qgf(True)
                fr, gfr = _run_qgf(False)
                self.assertEqual(int(jnp.sum(fp.view(jnp.uint16) != fr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gfp.view(jnp.uint16) != gfr.view(jnp.uint16))), 0)

                def _run_qg1zc(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, _p=pad_on: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                            x.reshape(tp * h_sub, k_dim), None, w, ws,
                            c.reshape(tp * h_sub, 128), s.reshape(tp * h_sub, 128), None,
                            s8_packed=False, tp_deg=tp, t_shard=h_sub, row_off=0,
                            h_q_local=h_q, rpa_layout=False, mode="all", _allow_pad=_p,
                        )[0],
                        mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                    )(x3, w_qg, ws_qg, c3, s3)

                zp, gzp = _run_qg1zc(True)
                zr, gzr = _run_qg1zc(False)
                self.assertEqual(int(jnp.sum(zp.view(jnp.uint16) != zr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gzp.view(jnp.uint16) != gzr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w62_a1_w35_inag_pad32_832_aot(self):
        """Verify w35 next_ag_in %64==32 (q_gate_only=False/True) and h_sub=832 (qgo=False) padding + guards."""
        from unittest import mock

        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            sh16_m = NamedSharding(mesh16, P("model", None))

            cases = (
                (False, 352, "pallas_a1_1way_all_off0_h384_tm192_rpal_inag_"),
                (True, 352, "pallas_a1_1way_all_off0_h384_tm192_rpal_inag_"),
                (False, 480, "pallas_a1_1way_all_off0_h512_tm256_rpal_inag_"),
                (True, 480, "pallas_a1_1way_all_off0_h512_tm256_rpal_inag_"),
                (False, 736, "pallas_a1_1way_all_off0_h768_tm256_rpal_inag_"),
                (True, 736, "pallas_a1_1way_all_off0_h768_tm256_rpal_inag_"),
                (False, 832, "pallas_a1_1way_all_off0_h896_tm224_rpal_inag_"),
                (True, 832, "pallas_a1_1way_all_off0_h832_tm64_rpal_inag_"),
                (False, 1440, "pallas_a1_1way_all_off0_h1536_tm256_rpal_inag_"),
                (True, 1440, "pallas_a1_1way_all_off0_h1536_tm256_rpal_inag_"),
                (True, 1088, "pallas_a1_1way_all_off0_h1088_tm64_rpal_inag_"),
                (False, 2112, "pallas_a1_1way_all_off0_h2304_"),
            )
            for qgo, h_sub, exp_tag in cases:
                n_w = 1024 if qgo else 1152
                n_o = 3 if qgo else 4
                with self.subTest(w35_inag=(qgo, h_sub)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, nx, _h=h_sub, _qo=qgo: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=_qo, next_ag_in=nx,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5 + (P("model"),), out_specs=(P(),) * n_o, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, n_w), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, n_w), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * 512, 8192), jnp.float8_e4m3fn, sharding=sh16_m),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w63_a1_w36_c1wzc_pad32_qginag_aot(self):
        """Verify w36 c1wzc %64==32 (1x/2x + vt/tm>=128 guards) and c1w q_gate_only+next_ag_in h>=1600 %256==64."""
        from unittest import mock

        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())

            zc_cases = (
                (544, 0, 544, False, "pallas_a1_1way_zc_off0_h576_"),
                (608, 0, 608, False, "pallas_a1_1way_zc_off0_h640_"),
                (736, 0, 736, False, "pallas_a1_1way_zc_off0_h768_"),
                (736, 736, 1472, False, "pallas_a1_1way_zc_off0_h768_"),
                (928, 0, 928, False, "pallas_a1_1way_zc_off0_h960_"),
                (992, 0, 992, False, "pallas_a1_1way_zc_off0_h1024_"),
                (1184, 0, 1184, False, "pallas_a1_1way_zc_off0_h1280_"),
                (1376, 0, 1376, False, "pallas_a1_1way_zc_off0_h1408_"),
                (1504, 0, 1504, False, "pallas_a1_1way_zc_off0_h1536_"),
                (288, 0, 288, False, "pallas_a1_1way_zc_off0_h288_tm288"),
                (352, 0, 352, False, "pallas_a1_1way_zc_off0_h352_tm352"),
                (480, 0, 480, False, "pallas_a1_1way_zc_off0_h480_tm480"),
                (672, 0, 672, False, "pallas_a1_1way_zc_off0_h672_tm224"),
                (1056, 0, 1056, False, "pallas_a1_1way_zc_off0_h1056_tm352"),
                (736, 0, 736, True, "pallas_a1_1way_zc_off0_h736_tm32_skip"),
            )
            for h_sub, row_off, t_sh, use_vt, exp_tag in zc_cases:
                with self.subTest(w36_zc=(h_sub, row_off, use_vt)):
                    vt_arg = (
                        (jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh8_rep),)
                        if use_vt
                        else ()
                    )
                    low = jax.jit(
                        jax.shard_map(
                            lambda ag, w, ws, c, s, *vt_rest, _hs=h_sub, _ro=row_off, _ts=t_sh, _uv=use_vt: kernel_a1.pallas_a1_chunk_1way_zc(
                                ag, w, ws, c, s, None,
                                valid_tokens_1d=(vt_rest[0] if _uv else None),
                                tp_deg=8, t_shard=_ts, row_off=_ro,
                                h_q_local=16, h_kv_local=2, rpa_layout=True,
                            ),
                            mesh=mesh8, in_specs=(P(),) * (5 + (1 if use_vt else 0)), out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8192, 2304), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, 2304), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 128), jnp.float32, sharding=sh8_rep),
                        *vt_arg,
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            sh16_m = NamedSharding(mesh16, P("model", None))
            inag_cases = (
                (1600, "pallas_a1_1way_all_off0_h1664_"),
                (1856, "pallas_a1_1way_all_off0_h2048_"),
                (2112, "pallas_a1_1way_all_off0_h2304_"),
                (2368, "pallas_a1_1way_all_off0_h2560_"),
                (1088, "pallas_a1_1way_all_off0_h1088_tm64_rpal_inag_"),
                (1344, "pallas_a1_1way_all_off0_h1344_tm64_rpal_inag_"),
                (1152, "pallas_a1_1way_all_off0_h1152_tm128_rpal_inag_"),
                (1920, "pallas_a1_1way_all_off0_h1920_tm128_rpal_inag_"),
            )
            for h_sub, exp_tag in inag_cases:
                with self.subTest(w36_qginag=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, nx, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=True, next_ag_in=nx,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5 + (P("model"),), out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * 512, 8192), jnp.float8_e4m3fn, sharding=sh16_m),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w64_a1_w37_c1w_inag_h192mul_aot(self):
        """Verify w37 c1w(q_gate_only=False, next_ag_in!=None) %192==0 tm_eff<128 padding + guards."""
        from unittest import mock

        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            sh16_m = NamedSharding(mesh16, P("model", None))

            for h_sub, exp_tag in (
                (960, "pallas_a1_1way_all_off0_h1024_"),
                (1728, "pallas_a1_1way_all_off0_h1792_"),
                (2112, "pallas_a1_1way_all_off0_h2304_"),
                (2496, "pallas_a1_1way_all_off0_h2560_"),
                (576, "pallas_a1_1way_all_off0_h576_tm64_rpal_inag_"),
                (1152, "pallas_a1_1way_all_off0_h1152_tm128_rpal_inag_"),
            ):
                with self.subTest(w37_inag=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, nx, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=False, next_ag_in=nx,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5 + (P("model"),), out_specs=(P(),) * 4, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * 512, 8192), jnp.float8_e4m3fn, sharding=sh16_m),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            with self.subTest(w37_pk_guard=2112):
                low_pk = jax.jit(
                    jax.shard_map(
                        lambda x, w, ws, c, s: kernel_a1.pallas_a1_chunk_1way(
                            x, w, ws, c, s, None, t_shard=2112, row_off=0,
                            h_q_local=8, h_kv_local=1, rpa_layout=True, q_gate_only=False,
                        ),
                        mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                    )
                ).trace(
                    jax.ShapeDtypeStruct((16, 2112, 8320), jnp.float8_e4m3fn, sharding=sh16_rep),
                    jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                    jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                    jax.ShapeDtypeStruct((16, 2112, 128), jnp.float32, sharding=sh16_rep),
                    jax.ShapeDtypeStruct((16, 2112, 128), jnp.float32, sharding=sh16_rep),
                ).lower(lowering_platforms=("tpu",))
                self.assertIn("pallas_a1_1way_all_off0_h2112_tm192_rpal", low_pk.as_text("stablehlo"))
                self.assertGreater(low_pk.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w65_a1_w38_qloc_pad32_aot(self):
        """Verify w38 pallas_a1_ulysses_qkv_local %64==32 padding across bf16/fp8 q + TP=8/16 + guards."""
        from unittest import mock

        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            tp16_cases = (
                (jnp.bfloat16, 96, "_c128_"),
                (jnp.bfloat16, 160, "_c256_"),
                (jnp.bfloat16, 288, "_c384_"),
                (jnp.bfloat16, 736, "_c768_"),
                (jnp.bfloat16, 1056, "_c1152_"),
                (jnp.bfloat16, 1504, "_c1536_"),
                (jnp.bfloat16, 2144, "_c2304_"),
                (jnp.bfloat16, 2400, "_c2560_"),
                (jnp.bfloat16, 4896, "_c4992_"),
                (jnp.float8_e4m3fn, 3744, "_c3840_"),
                (jnp.float8_e4m3fn, 4128, "_c4224_"),
                (jnp.bfloat16, 64, "_c64_"),
                (jnp.bfloat16, 192, "_c192_"),
                (jnp.float8_e4m3fn, 2176, "_c2176_"),
            )
            for qdt, c_k, exp_tag in tp16_cases:
                with self.subTest(w38_tp16=(qdt, c_k)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda xo, w3, ws3, co, so, _dt=qdt: kernel_a1.pallas_a1_ulysses_qkv_local(
                                xo, w3, ws3, co, so, h_q_local=8, h_kv_local=1, q_out_dtype=_dt, has_rope=True,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c_k, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 8192, 640), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 1, 640), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((c_k, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((c_k, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())
            tp8_cases = (
                (jnp.bfloat16, 288, "_c384_"),
                (jnp.bfloat16, 1056, "_c1280_"),
                (jnp.bfloat16, 2144, "_c2304_"),
                (jnp.float8_e4m3fn, 2976, "_c3072_"),
                (jnp.float8_e4m3fn, 3360, "_c3456_"),
                (jnp.bfloat16, 64, "_c64_"),
            )
            for qdt, c_k, exp_tag in tp8_cases:
                with self.subTest(w38_tp8=(qdt, c_k)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda xo, w3, ws3, co, so, _dt=qdt: kernel_a1.pallas_a1_ulysses_qkv_local(
                                xo, w3, ws3, co, so, h_q_local=16, h_kv_local=2, q_out_dtype=_dt, has_rope=True,
                            ),
                            mesh=mesh8, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c_k, 8192), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8, 8192, 1280), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8, 1, 1280), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((c_k, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((c_k, 128), jnp.float32, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w66_a1_w39_lgate_pad32_aot(self):
        """Verify w39 pallas_ulysses_local_gate %64==32 padding across n_dim=4096/8192 + guards."""
        from unittest import mock

        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            cases = (
                (8192, 96, "_c128_"),
                (8192, 160, "_c256_"),
                (8192, 288, "_c384_"),
                (8192, 736, "_c768_"),
                (8192, 992, "_c1024_"),
                (8192, 1056, "_c1280_"),
                (8192, 1312, "_c1536_"),
                (8192, 1504, "_c1536_"),
                (8192, 1568, "_c1920_"),
                (8192, 2144, "_c2304_"),
                (8192, 2400, "_c2560_"),
                (8192, 4896, "_c5120_"),
                (4096, 160, "_c256_"),
                (4096, 1056, "_c1280_"),
                (4096, 4896, "_c5120_"),
                (8192, 64, "_c64_"),
                (8192, 1280, "_c1280_"),
            )
            for n_dim, c_k, exp_tag in cases:
                with self.subTest(w39_lgate=(n_dim, c_k)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wg, wgs: kernel_a1.pallas_ulysses_local_gate(x, wg, wgs),
                            mesh=mesh16, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c_k, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, n_dim), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, n_dim), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w67_a1_w40_zc_outs_2x_aot_and_interpret(self):
        """Verify w40 qg1zc (outs!=None / remote+kv_local / 2x) and c1wzc (outs!=None) AOT + 0-ULP Interpret."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            for h_sub, ro, t_sh, mode_s, use_outs, exp_tag in (
                (352, 0, 352, "remote", True, "pallas_a1_zc_fp8_remote_off0_h384_"),
                (704, 0, 704, "remote", True, "pallas_a1_zc_fp8_remote_off0_h768_"),
                (736, 736, 1472, "all", True, "pallas_a1_zc_fp8_all_off0_h768_"),
                (1088, 1088, 2176, "all", False, "pallas_a1_zc_fp8_all_off0_h1152_"),
                (1184, 1184, 2368, "all", True, "pallas_a1_zc_fp8_all_off0_h1280_"),
                (448, 0, 448, "remote", True, "pallas_a1_zc_fp8_remote_off0_h448_"),
                (832, 0, 832, "remote", True, "pallas_a1_zc_fp8_remote_off0_h832_"),
            ):
                with self.subTest(w40_qg1zc=(h_sub, ro, use_outs)):
                    o_args = (
                        (
                            jax.ShapeDtypeStruct((16 * t_sh, 4, 2, 128), jnp.bfloat16, sharding=sh16_rep),
                            jax.ShapeDtypeStruct((16 * t_sh, 512), jnp.bfloat16, sharding=sh16_rep),
                        )
                        if use_outs
                        else ()
                    )
                    low = jax.jit(
                        jax.shard_map(
                            lambda ag, w, ws, c, s, kvl, *oa, _hs=h_sub, _ro=ro, _ts=t_sh, _m=mode_s, _uo=use_outs: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                ag, None, w, ws, c, s, (oa[:2] if _uo else None), kv_local=kvl, s8_packed=False,
                                tp_deg=16, t_shard=_ts, row_off=_ro, h_q_local=8, rpa_layout=True, mode=_m,
                            ),
                            mesh=mesh16, in_specs=(P(),) * (6 + (2 if use_outs else 0)), out_specs=((P(), P()), P()), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * t_sh, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * t_sh, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh16_rep),
                        *o_args,
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())
            for h_sub, exp_tag in (
                (736, "pallas_a1_1way_zc_off0_h768_"),
                (1088, "pallas_a1_1way_zc_off0_h1152_"),
                (1504, "pallas_a1_1way_zc_off0_h1536_"),
                (704, "pallas_a1_1way_zc_off704_h704_tm704_"),
            ):
                t_sh = 2 * h_sub
                with self.subTest(w40_c1wzc_outs=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda ag, w, ws, c, s, oq, og, okv, _hs=h_sub, _ts=t_sh: kernel_a1.pallas_a1_chunk_1way_zc(
                                ag, w, ws, c, s, (oq, og, okv), tp_deg=8, t_shard=_ts, row_off=_hs,
                                h_q_local=16, h_kv_local=2, rpa_layout=True,
                            ),
                            mesh=mesh8, in_specs=(P(),) * 8, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8 * h_sub, 8192), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8192, 2304), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, 2304), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 8, 2, 128), jnp.bfloat16, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 1024), jnp.bfloat16, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20266701)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 2, 128, 2, 2, 352
                mesh2 = Mesh(np.array(devs[:tp]), ("model",))
                sh2_rep = NamedSharding(mesh2, P())
                q_size = h_q * 64
                n_qg = 2 * q_size
                x2 = jax.device_put(jnp.asarray((rng.standard_normal((tp * h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                w_qg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_qg)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                ws_qg = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_qg)).astype(np.float32)), sh2_rep)
                ang = rng.uniform(0.0, 3.14159, (tp * 2 * h_sub, 128)).astype(np.float32)
                c2, s2 = jax.device_put(jnp.cos(ang), sh2_rep), jax.device_put(jnp.sin(ang), sh2_rep)
                oq_i = jax.device_put(jnp.ones((tp * 2 * h_sub, q_size), jnp.bfloat16) * jnp.bfloat16(0.25), sh2_rep)
                og_i = jax.device_put(jnp.ones((tp * 2 * h_sub, q_size), jnp.bfloat16) * jnp.bfloat16(0.5), sh2_rep)

                def _run_qg(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, oq, og, _p=pad_on: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                            x, None, w, ws, c, s, (oq, og), s8_packed=False, tp_deg=tp, t_shard=2 * h_sub,
                            row_off=h_sub, h_q_local=h_q, rpa_layout=False, mode="all", _allow_pad=_p,
                        )[0],
                        mesh=mesh2, in_specs=(P(),) * 7, out_specs=(P(),) * 2, check_vma=False,
                    )(x2, w_qg, ws_qg, c2, s2, oq_i, og_i)

                qp, gp = _run_qg(True)
                qr, gr = _run_qg(False)
                self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)

                h_zc = 544
                x_zc = jax.device_put(jnp.asarray((rng.standard_normal((tp * h_zc, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                w_full = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_qg + 256)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                ws_full = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_qg + 256)).astype(np.float32)), sh2_rep)
                ang_zc = rng.uniform(0.0, 3.14159, (tp * 2 * h_zc, 128)).astype(np.float32)
                c_zc, s_zc = jax.device_put(jnp.cos(ang_zc), sh2_rep), jax.device_put(jnp.sin(ang_zc), sh2_rep)
                oq_z = jax.device_put(jnp.ones((tp * 2 * h_zc, q_size), jnp.bfloat16) * jnp.bfloat16(0.25), sh2_rep)
                og_z = jax.device_put(jnp.ones((tp * 2 * h_zc, q_size), jnp.bfloat16) * jnp.bfloat16(0.5), sh2_rep)
                okv_z = jax.device_put(jnp.zeros((tp * 2 * h_zc, 256), jnp.float8_e4m3fn), sh2_rep)

                def _run_c1wzc(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, oq, og, okv, _p=pad_on: kernel_a1.pallas_a1_chunk_1way_zc(
                            x, w, ws, c, s, (oq, og, okv), tp_deg=tp, t_shard=2 * h_zc, row_off=h_zc,
                            h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, _allow_pad=_p,
                        ),
                        mesh=mesh2, in_specs=(P(),) * 8, out_specs=(P(),) * 3, check_vma=False,
                    )(x_zc, w_full, ws_full, c_zc, s_zc, oq_z, og_z, okv_z)

                qz_p, gz_p, kvz_p = _run_c1wzc(True)
                qz_r, gz_r, kvz_r = _run_c1wzc(False)
                self.assertEqual(int(jnp.sum(qz_p.view(jnp.uint16) != qz_r.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gz_p.view(jnp.uint16) != gz_r.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kvz_p.view(jnp.uint8) != kvz_r.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w68_a1_w41_use_native_sm64_aot(self):
        """Verify w41 use_native_outspec sm<64 padding (544,608,736,928,992,1632,1824) + 352/448/704/832/1088 guards."""
        from unittest import mock

        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            for h_sub, exp_tag in (
                (544, "pallas_a1_1way_all_off0_h576_"),
                (608, "pallas_a1_1way_all_off0_h640_"),
                (736, "pallas_a1_1way_all_off0_h768_"),
                (928, "pallas_a1_1way_all_off0_h960_"),
                (992, "pallas_a1_1way_all_off0_h1024_"),
                (1632, "pallas_a1_1way_all_off0_h1664_"),
                (1824, "pallas_a1_1way_all_off0_h1920_"),
                (352, "pallas_a1_1way_all_off0_h352_tm352"),
                (448, "pallas_a1_1way_all_off0_h448_tm448"),
                (704, "pallas_a1_1way_all_off0_h704_tm704"),
                (832, "pallas_a1_1way_all_off0_h832_tm832"),
                (1088, "pallas_a1_1way_all_off0_h1088_tm1088"),
            ):
                with self.subTest(w41_tm128=h_sub):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _h=h_sub: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, cs, sn, None, t_shard=_h, row_off=0,
                                h_q_local=8, h_kv_local=1, rpa_layout=True, mode="all", tm=128,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1152), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1152), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)


    def test_w69_a1_w42_lgate_and_a2a_pad_aot_and_interpret(self):
        """Verify w42 lgate (1600/1728->1792) and async_a2a tp16 bf16 (1344->1536, 1600/1664->1792) + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import LOG2E, SM_SCALE
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16 = NamedSharding(mesh16, P("model"))
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P("model"))

            for ck, n_dim, exp_tag in (
                (1600, 8192, "pallas_ulysses_gate_c1792_n8192_tb896_bn1024"),
                (1600, 4096, "pallas_ulysses_gate_c1920_n4096_tb640_bn1024"),
                (1728, 8192, "pallas_ulysses_gate_c1792_n8192_tb896_bn1024"),
                (1728, 4096, "pallas_ulysses_gate_c1792_n4096_tb896_bn1024"),
            ):
                with self.subTest(w42_lgate=(ck, n_dim)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wg, wgs: kernel_a1.pallas_ulysses_local_gate(x[0], wg[0], wgs[0])[None],
                            mesh=mesh8, in_specs=(P("model"),) * 3, out_specs=P("model"), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, ck, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 8192, n_dim), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1, n_dim), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for tp, mesh, sh, h_q, h_kv, ck, q_dt, exp_tag in (
                (16, mesh16, sh16, 8, 1, 1344, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb512_"),
                (16, mesh16, sh16, 8, 1, 1600, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c1792_q512_kv128_tb896_"),
                (16, mesh16, sh16, 8, 1, 1664, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c1792_q512_kv128_tb896_"),
                (16, mesh16, sh16, 8, 1, 1344, jnp.float8_e4m3fn, "pallas_a1_ulysses_qkvg_async_a2a_c1408_q512_kv128_tb1408_"),
                (8, mesh8, sh8, 16, 2, 1664, jnp.bfloat16, "pallas_a1_ulysses_qkvg_async_a2a_c1664_q1024_kv256_"),
            ):
                with self.subTest(w42_a2a=(tp, ck, str(q_dt))):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    q_tot = tp * h_q * 64
                    q_es = float(SM_SCALE * LOG2E) if q_dt == jnp.float8_e4m3fn else None
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wq, wqs, wg, wgs, cs, sn, _hq=h_q, _hkv=h_kv, _qdt=q_dt, _qes=q_es: tuple(
                                r[None]
                                for r in kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                    x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                                    h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_qdt, q_exp_scale=_qes, tp_axis="model",
                                )
                            ),
                            mesh=mesh, in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((tp, ck, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, q_tot), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, q_tot), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, ck, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20266901)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                k_dim = 128
                for ck, n_dim in ((1600, 4096), (1728, 4096)):
                    with self.subTest(w42_lgate_interp=(ck, n_dim)):
                        xg = jax.device_put(jnp.asarray((rng.standard_normal((ck, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), devs[0])
                        wg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_dim)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), devs[0])
                        wgs = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_dim)).astype(np.float32)), devs[0])
                        gp = kernel_a1.pallas_ulysses_local_gate(xg, wg, wgs, _allow_pad=True)
                        gr = kernel_a1.pallas_ulysses_local_gate(xg, wg, wgs, _allow_pad=False)
                        self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)

                tp, h_q, h_kv = 16, 2, 1
                mesh_cpu = Mesh(np.array(devs[:tp]), ("model",))
                sh_cpu_m = NamedSharding(mesh_cpu, P("model"))
                sh_cpu_r = NamedSharding(mesh_cpu, P())
                qkv_c = h_q * 64 + 2 * h_kv * 64
                q_tot = tp * h_q * 64
                for ck in (1344, 1664):
                    with self.subTest(w42_a2a_interp=ck):
                        xa = jax.device_put(jnp.asarray((rng.standard_normal((tp, ck, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_m)
                        wqa = jax.device_put(jnp.asarray((rng.standard_normal((tp, k_dim, qkv_c)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_r)
                        wqsa = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (tp, 1, qkv_c)).astype(np.float32)), sh_cpu_r)
                        wga = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, q_tot)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh_cpu_r)
                        wgsa = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, q_tot)).astype(np.float32)), sh_cpu_r)
                        anga = rng.uniform(0.0, 3.14159, (tp, ck, 128)).astype(np.float32)
                        csa = jax.device_put(jnp.cos(anga), sh_cpu_m)
                        sna = jax.device_put(jnp.sin(anga), sh_cpu_m)
                        def _run_a2a(pad_on: bool):
                            return jax.shard_map(
                                lambda x, wq, wqs, wg, wgs, cs, sn, _p=pad_on: (
                                    lambda r: (r[0], r[1], r[2][None])
                                )(
                                    kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                        x[0], wq, wqs, wg, wgs, cs[0], sn[0],
                                        h_q_local=h_q, h_kv_local=h_kv, q_out_dtype=jnp.bfloat16, tp_axis="model", _allow_pad=_p,
                                    )
                                ),
                                mesh=mesh_cpu,
                                in_specs=(P("model"), P(), P(), P(), P(), P("model"), P("model")),
                                out_specs=(P("model"), P("model"), P("model")),
                                check_vma=False,
                            )(xa, wqa, wqsa, wga, wgsa, csa, sna)
                        qp, kvp, gp = _run_a2a(True)
                        qr, kvr, gr = _run_a2a(False)
                        self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                        self.assertEqual(int(jnp.sum(kvp.view(jnp.uint8) != kvr.view(jnp.uint8))), 0)
                        self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc


    def test_w70_a1_w43_c1w_local_pad_aot_and_interpret(self):
        """Verify w43 chunk_1way mode='local' tp8 (608,736,992,>=1632 %64==32) padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())

            for tp, mesh, sh, h_q, h_kv, h_sub, exp_tag in (
                (8, mesh8, sh8_rep, 16, 2, 608, "pallas_a1_1way_local_off0_h640_tm"),
                (8, mesh8, sh8_rep, 16, 2, 736, "pallas_a1_1way_local_off0_h768_tm"),
                (8, mesh8, sh8_rep, 16, 2, 992, "pallas_a1_1way_local_off0_h1024_tm"),
                (8, mesh8, sh8_rep, 16, 2, 1632, "pallas_a1_1way_local_off0_h1664_tm"),
                (8, mesh8, sh8_rep, 16, 2, 1824, "pallas_a1_1way_local_off0_h1920_tm"),
                (8, mesh8, sh8_rep, 16, 2, 544, "pallas_a1_1way_local_off0_h544_tm32"),
                (8, mesh8, sh8_rep, 16, 2, 704, "pallas_a1_1way_local_off0_h704_tm64"),
                (8, mesh8, sh8_rep, 16, 2, 960, "pallas_a1_1way_local_off0_h960_tm64"),
                (16, mesh16, sh16_rep, 8, 1, 736, "pallas_a1_1way_local_off0_h736_tm32"),
                (16, mesh16, sh16_rep, 8, 1, 1632, "pallas_a1_1way_local_off0_h1632_tm32"),
            ):
                with self.subTest(w43_loc_aot=(tp, h_sub)):
                    n_full = 2 * h_q * 64 + 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, cs, sn, _hs=h_sub, _hq=h_q, _hkv=h_kv: kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, cs, sn, None, t_shard=_hs, row_off=0,
                                h_q_local=_hq, h_kv_local=_hkv, rpa_layout=True, mode="local",
                            ),
                            mesh=mesh, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((1, h_sub, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((8192, n_full), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1, n_full), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, h_sub, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((tp, h_sub, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 1)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267001)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_kv, h_sub = 8, 128, 2, 2, 608
                mesh1_c = Mesh(np.array(devs[:1]), ("model",))
                sh1_c = NamedSharding(mesh1_c, P())
                n_full = 2 * h_q * 64 + 2 * h_kv * 64
                x1 = jax.device_put(jnp.asarray((rng.standard_normal((1, h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.float8_e4m3fn), sh1_c)
                wf = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_full)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh1_c)
                wsf = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_full)).astype(np.float32)), sh1_c)
                ang = rng.uniform(0.0, 3.14159, (tp, h_sub, 128)).astype(np.float32)
                c1, s1 = jax.device_put(jnp.cos(ang), sh1_c), jax.device_put(jnp.sin(ang), sh1_c)

                def _run_loc(pad_on: bool):
                    return jax.shard_map(
                        lambda x, w, ws, c, s, _p=pad_on: tuple(
                            a[:1] for a in kernel_a1.pallas_a1_chunk_1way(
                                x, w, ws, c, s, None, t_shard=h_sub, row_off=0,
                                h_q_local=h_q, h_kv_local=h_kv, rpa_layout=False, mode="local", _allow_pad=_p,
                            )
                        ),
                        mesh=mesh1_c, in_specs=(P(),) * 5, out_specs=(P(),) * 3, check_vma=False,
                    )(x1, wf, wsf, c1, s1)

                qp, gp, kvp = _run_loc(True)
                qr, gr, kvr = _run_loc(False)
                self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
                self.assertEqual(int(jnp.sum(kvp.view(jnp.uint8) != kvr.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc


    def test_w71_a1_w44_s8_packed_pad32_aot_and_interpret(self):
        """Verify w44 s8_packed=True %64==32 padding in qg_1way_fkv{_zc} + %128==64 guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())

            for h_sub, strided, exp_tag in (
                (288, True, "pallas_a1_zc_s8str128_all_off0_h384_tm"),
                (544, True, "pallas_a1_zc_s8str128_all_off0_h576_tm"),
                (736, True, "pallas_a1_zc_s8str128_all_off0_h768_tm"),
                (992, False, "pallas_a1_zc_s8row_all_off0_h1024_tm"),
                (1632, False, "pallas_a1_zc_s8row_all_off0_h1664_tm"),
                (704, True, "pallas_a1_zc_s8str128_all_off0_h704_tm64"),
                (1472, True, "pallas_a1_zc_s8str128_all_off0_h1472_tm64"),
            ):
                with self.subTest(w44_qg1zc_s8=(h_sub, strided)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub, _st=strided: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                x, None, w, ws, c, s, None, s8_packed=True, strided_128=_st,
                                tp_deg=16, t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode="all",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16 * h_sub, 8320), jnp.int8, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for h_sub, pg128, exp_tag in (
                (288, False, "pallas_a1_s8row_all_off0_h384_tm"),
                (736, False, "pallas_a1_s8row_all_off0_h768_tm"),
                (992, True, "pallas_a1_s8grp128_all_off0_h1024_tm"),
                (704, False, "pallas_a1_s8row_all_off0_h704_tm64"),
            ):
                with self.subTest(w44_qgf_s8=(h_sub, pg128)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, _h=h_sub, _pg=pg128: kernel_a1.pallas_a1_qg_1way_fkv(
                                x, None, w, ws, c, s, None, s8_packed=True, per_group_128=_pg,
                                t_shard=_h, row_off=0, h_q_local=8, rpa_layout=True, mode="all",
                            )[0],
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=(P(),) * 2, check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((16, h_sub, 8320), jnp.int8, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 1024), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, h_sub, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267101)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, h_q, h_sub = 2, 128, 2, 544
                mesh2 = Mesh(np.array(devs[:tp]), ("model",))
                sh2_rep = NamedSharding(mesh2, P())
                q_size = h_q * 64
                n_qg = 2 * q_size
                inv_g = jax.device_put(jnp.asarray(rng.uniform(0.8, 1.2, (1, k_dim)).astype(np.float32), dtype=jnp.bfloat16), sh2_rep)
                gain = jax.device_put(jnp.asarray((1.0 / np.asarray(inv_g, dtype=np.float32)), dtype=jnp.bfloat16), sh2_rep)
                x_bf = jax.device_put(jnp.asarray((rng.standard_normal((tp * h_sub, k_dim)) * 0.45).astype(np.float32), dtype=jnp.bfloat16), sh2_rep)
                w_qg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_qg)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                ws_qg = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (1, n_qg)).astype(np.float32)), sh2_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, h_sub, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh2_rep), jax.device_put(jnp.sin(ang), sh2_rep)

                for pg in (False, True):
                    with self.subTest(w44_interp_pg=pg):
                        ag_s8 = jax.device_put(kernel_a1.quant_chunk_s8_packed(x_bf, inv_g, per_group_128=False), sh2_rep)
                        def _run_zc(pad_on: bool, _pg=pg):
                            return jax.shard_map(
                                lambda a, g, w, ws, c, s, _p=pad_on: kernel_a1.pallas_a1_qg_1way_fkv_zc(
                                    a, g, w, ws, c.reshape(tp * h_sub, 128), s.reshape(tp * h_sub, 128), None,
                                    s8_packed=True, strided_128=not _pg, tp_deg=tp, t_shard=h_sub, row_off=0,
                                    h_q_local=h_q, rpa_layout=False, mode="all", _allow_pad=_p,
                                )[0],
                                mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(),) * 2, check_vma=False,
                            )(ag_s8, gain, w_qg, ws_qg, c3, s3)
                        qp, gp = _run_zc(True)
                        qr, gr = _run_zc(False)
                        self.assertEqual(int(jnp.sum(qp.view(jnp.uint16) != qr.view(jnp.uint16))), 0)
                        self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)

                        if not pg:
                            ag3 = ag_s8.reshape(tp, h_sub, k_dim + 128)
                            def _run_f(pad_on: bool, _pg=pg):
                                return jax.shard_map(
                                    lambda a, g, w, ws, c, s, _p=pad_on: kernel_a1.pallas_a1_qg_1way_fkv(
                                        a, g, w, ws, c, s, None, s8_packed=True, per_group_128=_pg,
                                        t_shard=h_sub, row_off=0, h_q_local=h_q, rpa_layout=False, mode="all", _allow_pad=_p,
                                    )[0],
                                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(),) * 2, check_vma=False,
                                )(ag3, gain, w_qg, ws_qg, c3, s3)
                            qfp, gfp = _run_f(True)
                            qfr, gfr = _run_f(False)
                            self.assertEqual(int(jnp.sum(qfp.view(jnp.uint16) != qfr.view(jnp.uint16))), 0)
                            self.assertEqual(int(jnp.sum(gfp.view(jnp.uint16) != gfr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc


    def test_w72_a1_w45_sp_kv_local_pad32_aot_and_interpret(self):
        """Verify w45 sp_kv_local_bf16_rpal (>=288 %64==32) and fkvq (>=352 %64==32) padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())

            for t_sh, exp_dim in ((288, "384"), (352, "384"), (544, "640"), (736, "768"), (992, "1024"), (704, "704")):
                with self.subTest(w45_rpal_aot=t_sh):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s: kernel_a1.pallas_sp_kv_local_bf16_rpal(
                                x, w, ws, c, s, h_kv_local=2, rpa_layout=True,
                            ),
                            mesh=mesh8, in_specs=(P(),) * 5, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((t_sh, 8192), jnp.bfloat16, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8, 8192, 256), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8, 1, 256), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((t_sh, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((t_sh, 128), jnp.float32, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    txt = low.as_text("stablehlo")
                    self.assertIn("pallas_sp_kv_local_bf16_rpal", txt)
                    self.assertIn(f"tensor<{exp_dim}x8192xbf16>", txt)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for t_sh, qs8, exp_dim in ((288, True, "288"), (352, True, "384"), (608, True, "640"), (736, False, "768"), (704, True, "704")):
                with self.subTest(w45_fkvq_aot=(t_sh, qs8)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, ig, _qs=qs8: tuple(
                                r[None] for r in kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                                    x, w, ws, c, s, ig if _qs else None, quant_s8=_qs, strided_128=True, h_kv_local=2, rpa_layout=True,
                                ) if r is not None
                            ),
                            mesh=mesh8, in_specs=(P(),) * 6, out_specs=(P(),) * (2 if qs8 else 1), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((t_sh, 8192), jnp.bfloat16, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8, 8192, 256), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8, 1, 256), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8 * t_sh, 128), jnp.float32, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, 8192), jnp.bfloat16, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    txt = low.as_text("stablehlo")
                    self.assertIn("pallas_sp_kv_local_bf16_" + ("fkvq_s8str128_rpal" if qs8 else "zc_rpal"), txt)
                    self.assertIn(f"tensor<{exp_dim}x8192xbf16>", txt)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267202)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim, t_sh = 2, 128, 352
                mesh2 = Mesh(np.array(devs[:tp]), ("model",))
                sh2_rep = NamedSharding(mesh2, P())
                x_bf = jax.device_put(jnp.asarray(rng.standard_normal((t_sh, k_dim)) * 0.45, dtype=jnp.bfloat16), sh2_rep)
                w_kv = jax.device_put(jnp.asarray((rng.standard_normal((tp, k_dim, 256)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                ws_kv = jax.device_put(jnp.ones((tp, 1, 256), dtype=jnp.float32) * 0.05, sh2_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, t_sh, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh2_rep), jax.device_put(jnp.sin(ang), sh2_rep)
                inv_g = jax.device_put(jnp.asarray(rng.uniform(0.8, 1.2, (1, k_dim)).astype(np.float32), dtype=jnp.bfloat16), sh2_rep)

                kr_p = jax.shard_map(
                    lambda x, w, ws, c, s: kernel_a1.pallas_sp_kv_local_bf16_rpal(x, w, ws, c, s, h_kv_local=2, rpa_layout=False, _allow_pad=True),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=P(), check_vma=False,
                )(x_bf, w_kv, ws_kv, c3[0], s3[0])
                kr_r = jax.shard_map(
                    lambda x, w, ws, c, s: kernel_a1.pallas_sp_kv_local_bf16_rpal(x, w, ws, c, s, h_kv_local=2, rpa_layout=False, _allow_pad=False),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=P(), check_vma=False,
                )(x_bf, w_kv, ws_kv, c3[0], s3[0])
                self.assertEqual(int(jnp.sum(kr_p.view(jnp.uint8) != kr_r.view(jnp.uint8))), 0)

                kf_p, s8_p = jax.shard_map(
                    lambda x, w, ws, c, s, ig: kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                        x, w, ws, c.reshape(tp * t_sh, 128), s.reshape(tp * t_sh, 128), ig, quant_s8=True, strided_128=True, h_kv_local=2, rpa_layout=False, _allow_pad=True,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
                )(x_bf, w_kv, ws_kv, c3, s3, inv_g)
                kf_r, s8_r = jax.shard_map(
                    lambda x, w, ws, c, s, ig: kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                        x, w, ws, c.reshape(tp * t_sh, 128), s.reshape(tp * t_sh, 128), ig, quant_s8=True, strided_128=True, h_kv_local=2, rpa_layout=False, _allow_pad=False,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
                )(x_bf, w_kv, ws_kv, c3, s3, inv_g)
                self.assertEqual(int(jnp.sum(kf_p.view(jnp.uint8) != kf_r.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(s8_p.view(jnp.uint8) != s8_r.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w73_a1_w46_tp16_kv_local_and_qc0_pad32_aot_and_interpret(self):
        """Verify w46 TP=16 sp_kv_local_bf16_{rpal,fkvq} (>=224 %64==32) and quant_chunk0_s8_unsliced (>=704 %64==32) padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())

            for t_sh, exp_dim in ((160, "160"), (224, "256"), (288, "384"), (352, "384"), (736, "768"), (1632, "1664"), (704, "704")):
                with self.subTest(w46_tp16_rpal_aot=t_sh):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s: kernel_a1.pallas_sp_kv_local_bf16_rpal(
                                x, w, ws, c, s, h_kv_local=2, rpa_layout=True,
                            ),
                            mesh=mesh16, in_specs=(P(),) * 5, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((t_sh, 8192), jnp.bfloat16, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 8192, 256), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 1, 256), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((t_sh, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((t_sh, 128), jnp.float32, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    txt = low.as_text("stablehlo")
                    self.assertIn("pallas_sp_kv_local_bf16_rpal", txt)
                    self.assertIn(f"tensor<{exp_dim}x8192xbf16>", txt)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for t_sh, qs8, exp_dim in ((160, True, "160"), (224, True, "256"), (288, True, "384"), (608, True, "640"), (736, False, "768"), (1632, True, "1664"), (704, True, "704")):
                with self.subTest(w46_tp16_fkvq_aot=(t_sh, qs8)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, w, ws, c, s, ig, _qs=qs8: tuple(
                                r[None] for r in kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                                    x, w, ws, c, s, ig if _qs else None, quant_s8=_qs, strided_128=True, h_kv_local=2, rpa_layout=True,
                                ) if r is not None
                            ),
                            mesh=mesh16, in_specs=(P(),) * 6, out_specs=(P(),) * (2 if qs8 else 1), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((t_sh, 8192), jnp.bfloat16, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 8192, 256), jnp.float8_e4m3fn, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16, 1, 256), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * t_sh, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((16 * t_sh, 128), jnp.float32, sharding=sh16_rep),
                        jax.ShapeDtypeStruct((1, 8192), jnp.bfloat16, sharding=sh16_rep),
                    ).lower(lowering_platforms=("tpu",))
                    txt = low.as_text("stablehlo")
                    self.assertIn("pallas_sp_kv_local_bf16_" + ("fkvq_s8str128_rpal" if qs8 else "zc_rpal"), txt)
                    self.assertIn(f"tensor<{exp_dim}x8192xbf16>", txt)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())
            for c0, t_sh, s128, exp_c in (
                (608, 1632, True, "608"),
                (736, 1632, True, "768"),
                (992, 2176, True, "1024"),
                (992, 992, False, "1024"),
                (1632, 3264, True, "1792"),
            ):
                with self.subTest(w46_qc0_aot=(c0, t_sh, s128)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, ig, _c0=c0, _s128=s128: kernel_a1.pallas_quant_chunk0_s8_unsliced(
                                x, ig, c0_rows=_c0, strided_128=_s128,
                            )[None],
                            mesh=mesh8, in_specs=(P(),) * 2, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((t_sh, 8192), jnp.bfloat16, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, 8192), jnp.bfloat16, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    txt = low.as_text("stablehlo")
                    self.assertIn(f"pallas_quant_c0_{'s8str128' if s128 else 's8row'}_h{exp_c}_tm", txt)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 4)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267303)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                k_dim = 128
                # 1. quant_chunk0_s8_unsliced (c0=736 -> 768, both t_sh>=c_pad and t_sh==c0, strided_128=True/False)
                mesh2 = Mesh(np.array(devs[:2]), ("model",))
                sh2_rep = NamedSharding(mesh2, P())
                for c0, t_sh, s128 in ((736, 1024, True), (736, 736, False)):
                    with self.subTest(w46_qc0_interp=(c0, t_sh, s128)):
                        x_bf = jax.device_put(jnp.asarray(rng.standard_normal((t_sh, k_dim)) * 0.45, dtype=jnp.bfloat16), sh2_rep)
                        inv_g = jax.device_put(jnp.asarray(rng.uniform(0.8, 1.2, (1, k_dim)).astype(np.float32), dtype=jnp.bfloat16), sh2_rep)
                        q_p = jax.shard_map(
                            lambda x, ig, _c0=c0, _s=s128: kernel_a1.pallas_quant_chunk0_s8_unsliced(
                                x, ig, c0_rows=_c0, strided_128=_s, _allow_pad=True,
                            )[None],
                            mesh=mesh2, in_specs=(P(), P()), out_specs=P(), check_vma=False,
                        )(x_bf, inv_g)
                        q_r = jax.shard_map(
                            lambda x, ig, _c0=c0, _s=s128: kernel_a1.pallas_quant_chunk0_s8_unsliced(
                                x, ig, c0_rows=_c0, strided_128=_s, _allow_pad=False,
                            )[None],
                            mesh=mesh2, in_specs=(P(), P()), out_specs=P(), check_vma=False,
                        )(x_bf, inv_g)
                        self.assertEqual(int(jnp.sum(q_p.view(jnp.uint8) != q_r.view(jnp.uint8))), 0)

                # 2. sp_kv_local_bf16_{rpal,fkvq} 0-ULP race-detected interpret check for t_sh=224
                t_sh = 224
                tp = 2
                x_bf2 = jax.device_put(jnp.asarray(rng.standard_normal((t_sh, k_dim)) * 0.45, dtype=jnp.bfloat16), sh2_rep)
                w_kv = jax.device_put(jnp.asarray((rng.standard_normal((tp, k_dim, 256)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                ws_kv = jax.device_put(jnp.ones((tp, 1, 256), dtype=jnp.float32) * 0.05, sh2_rep)
                ang = rng.uniform(0.0, 3.14159, (tp, t_sh, 128)).astype(np.float32)
                c3, s3 = jax.device_put(jnp.cos(ang), sh2_rep), jax.device_put(jnp.sin(ang), sh2_rep)
                inv_g2 = jax.device_put(jnp.asarray(rng.uniform(0.8, 1.2, (1, k_dim)).astype(np.float32), dtype=jnp.bfloat16), sh2_rep)
                kr_p = jax.shard_map(
                    lambda x, w, ws, c, s: kernel_a1.pallas_sp_kv_local_bf16_rpal(x, w, ws, c, s, h_kv_local=2, rpa_layout=False, _allow_pad=True),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=P(), check_vma=False,
                )(x_bf2, w_kv, ws_kv, c3[0], s3[0])
                kr_r = jax.shard_map(
                    lambda x, w, ws, c, s: kernel_a1.pallas_sp_kv_local_bf16_rpal(x, w, ws, c, s, h_kv_local=2, rpa_layout=False, _allow_pad=False),
                    mesh=mesh2, in_specs=(P(),) * 5, out_specs=P(), check_vma=False,
                )(x_bf2, w_kv, ws_kv, c3[0], s3[0])
                self.assertEqual(int(jnp.sum(kr_p.view(jnp.uint8) != kr_r.view(jnp.uint8))), 0)
                kf_p, s8_p = jax.shard_map(
                    lambda x, w, ws, c, s, ig: kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                        x, w, ws, c.reshape(tp * t_sh, 128), s.reshape(tp * t_sh, 128), ig, quant_s8=True, strided_128=True, h_kv_local=2, rpa_layout=False, _allow_pad=True,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
                )(x_bf2, w_kv, ws_kv, c3, s3, inv_g2)
                kf_r, s8_r = jax.shard_map(
                    lambda x, w, ws, c, s, ig: kernel_a1.pallas_sp_kv_local_bf16_fkvq(
                        x, w, ws, c.reshape(tp * t_sh, 128), s.reshape(tp * t_sh, 128), ig, quant_s8=True, strided_128=True, h_kv_local=2, rpa_layout=False, _allow_pad=False,
                    ),
                    mesh=mesh2, in_specs=(P(),) * 6, out_specs=(P(), P()), check_vma=False,
                )(x_bf2, w_kv, ws_kv, c3, s3, inv_g2)
                self.assertEqual(int(jnp.sum(kf_p.view(jnp.uint8) != kf_r.view(jnp.uint8))), 0)
                self.assertEqual(int(jnp.sum(s8_p.view(jnp.uint8) != s8_r.view(jnp.uint8))), 0)
        finally:
            pl.pallas_call = orig_pc

    def test_w74_a1_w47_qloc_lgate_pad16_aot_and_interpret(self):
        """Verify w47 qloc (>=72 %8==0 %128!=0) and lgate (48, >=72 %8==0 %128!=0) padding + guards (0-ULP)."""
        from unittest import mock

        import jax
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16_rep = NamedSharding(mesh16, P())
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8_rep = NamedSharding(mesh8, P())

            for tp, mesh, sh, h_q, h_kv, qdt, c_k, exp_tag in (
                (16, mesh16, sh16_rep, 8, 1, jnp.float8_e4m3fn, 48, "_c48_"),
                (16, mesh16, sh16_rep, 8, 1, jnp.float8_e4m3fn, 72, "_c128_"),
                (16, mesh16, sh16_rep, 8, 1, jnp.bfloat16, 80, "_c128_"),
                (16, mesh16, sh16_rep, 8, 1, jnp.float8_e4m3fn, 144, "_c256_"),
                (16, mesh16, sh16_rep, 8, 1, jnp.bfloat16, 432, "_c512_"),
                (16, mesh16, sh16_rep, 8, 1, jnp.float8_e4m3fn, 1072, "_c1152_"),
                (16, mesh16, sh16_rep, 8, 1, jnp.float8_e4m3fn, 2224, "_c2304_"),
                (8, mesh8, sh8_rep, 16, 2, jnp.float8_e4m3fn, 48, "_c48_"),
                (8, mesh8, sh8_rep, 16, 2, jnp.bfloat16, 80, "_c128_"),
                (8, mesh8, sh8_rep, 16, 2, jnp.float8_e4m3fn, 136, "_c256_"),
                (8, mesh8, sh8_rep, 16, 2, jnp.bfloat16, 1072, "_c1152_"),
                (8, mesh8, sh8_rep, 16, 2, jnp.float8_e4m3fn, 2224, "_c2304_"),
            ):
                with self.subTest(w47_qloc_aot=(tp, qdt, c_k)):
                    qkv_c = h_q * 64 + 2 * h_kv * 64
                    low = jax.jit(
                        jax.shard_map(
                            lambda xo, w3, ws3, co, so, _hq=h_q, _hkv=h_kv, _dt=qdt: kernel_a1.pallas_a1_ulysses_qkv_local(
                                xo, w3, ws3, co, so, h_q_local=_hq, h_kv_local=_hkv, q_out_dtype=_dt, has_rope=True,
                            ),
                            mesh=mesh, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c_k, 8192), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 8192, qkv_c), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tp, 1, qkv_c), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((c_k, 128), jnp.float32, sharding=sh),
                        jax.ShapeDtypeStruct((c_k, 128), jnp.float32, sharding=sh),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for n_dim, c_k, exp_tag in (
                (4096, 48, "_c64_"),
                (8192, 48, "_c64_"),
                (4096, 64, "_c64_"),
                (8192, 72, "_c128_"),
                (4096, 80, "_c128_"),
                (8192, 144, "_c256_"),
                (4096, 432, "_c512_"),
                (8192, 1072, "_c1152_"),
                (4096, 2096, "_c2304_"),
            ):
                with self.subTest(w47_lgate_aot=(n_dim, c_k)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, wg, wgs: kernel_a1.pallas_ulysses_local_gate(x, wg, wgs),
                            mesh=mesh8, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c_k, 8192), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((8192, n_dim), jnp.float8_e4m3fn, sharding=sh8_rep),
                        jax.ShapeDtypeStruct((1, n_dim), jnp.float32, sharding=sh8_rep),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 2)
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267403)
        try:
            with mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ):
                pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
                tp, k_dim = 8, 128
                mesh2 = Mesh(np.array(devs[:2]), ("model",))
                sh2_rep = NamedSharding(mesh2, P())
                for c_k in (72, 80, 48):
                    with self.subTest(w47_interp_ck=c_k):
                        x = jax.device_put(jnp.asarray((rng.standard_normal((c_k, k_dim)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                        wq = jax.device_put(jnp.asarray((rng.standard_normal((tp, k_dim, 1280)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                        wqs = jax.device_put(jnp.ones((tp, 1, 1280), dtype=jnp.float32) * 0.05, sh2_rep)
                        wg = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, 4096)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh2_rep)
                        wgs = jax.device_put(jnp.ones((1, 4096), dtype=jnp.float32) * 0.05, sh2_rep)
                        ang = rng.uniform(0.0, 3.14159, (c_k, 128)).astype(np.float32)
                        cs, sn = jax.device_put(jnp.cos(ang), sh2_rep), jax.device_put(jnp.sin(ang), sh2_rep)

                        if c_k in (72, 80):
                            qp, kvp = jax.shard_map(
                                lambda xo, w3, ws3, c, s: kernel_a1.pallas_a1_ulysses_qkv_local(
                                    xo, w3, ws3, c, s, h_q_local=16, h_kv_local=2, q_out_dtype=jnp.float8_e4m3fn, has_rope=True, _allow_pad=True,
                                ),
                                mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
                            )(x, wq, wqs, cs, sn)
                            qr, kvr = jax.shard_map(
                                lambda xo, w3, ws3, c, s: kernel_a1.pallas_a1_ulysses_qkv_local(
                                    xo, w3, ws3, c, s, h_q_local=16, h_kv_local=2, q_out_dtype=jnp.float8_e4m3fn, has_rope=True, _allow_pad=False,
                                ),
                                mesh=mesh2, in_specs=(P(),) * 5, out_specs=(P(), P()), check_vma=False,
                            )(x, wq, wqs, cs, sn)
                            self.assertEqual(int(jnp.sum(qp.view(jnp.uint8) != qr.view(jnp.uint8))), 0)
                            self.assertEqual(int(jnp.sum(kvp.view(jnp.uint8) != kvr.view(jnp.uint8))), 0)

                        gp = jax.shard_map(
                            lambda xo, w, ws: kernel_a1.pallas_ulysses_local_gate(xo, w, ws, _allow_pad=True),
                            mesh=mesh2, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                        )(x, wg, wgs)
                        gr = jax.shard_map(
                            lambda xo, w, ws: kernel_a1.pallas_ulysses_local_gate(xo, w, ws, _allow_pad=False),
                            mesh=mesh2, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                        )(x, wg, wgs)
                        self.assertEqual(int(jnp.sum(gp.view(jnp.uint16) != gr.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc


if __name__ == "__main__":
    unittest.main()
