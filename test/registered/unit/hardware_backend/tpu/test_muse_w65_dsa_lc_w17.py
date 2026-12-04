"""Wave-65 Muse LC Prefill `dsa-lc-w17` unit tests.

Covers `w9-k-pre-dsa-lc-w17`:
1. `#11470` `use_static_sink_only` boundary (`tail_bkv_start` subtracting
   `tail_local`) and empty-tail guard (`s_tail_lo_ss < loc_hi` skipping
   `_zero_empty`) verified via CPU `InterpretParams(detect_races=True,
   uninitialized_memory="nan")` across `bkv_sz` boundaries & `tq >= tail_local`.
2. `ptk=2` (`256`-token sparse top-k) dispatch + CPU `InterpretParams` parity
   and `NaN == 120.0` unwritten-cache poison invariance.
3. TPU v7 (`tpu7x=2x2x1` / `2x2x2`) AOT IMEM (`<= 3,266 KB`) covering `w17`
   `K1+S2` optimizations (`w_cols=512`, `@pl.loop` `r_off` IMEM shrink,
   contiguous MXU K1 pooling, `ptk=2/8`, `kpool=2/8`).
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


def _to_f32(arr: jnp.ndarray) -> np.ndarray:
    return np.asarray(arr.astype(jnp.float32))


class MuseW65DsaLcW17Test(unittest.TestCase):
    """Unit tests for Wave-65 `dsa-lc-w17` fixes and `K1+S2` speedups."""

    def test_w17_ptk2_parse_and_dispatch(self):
        """PREFILL_TOPK_PER_LAYER accepts 2 (while keeping 6 invalid) and dispatches ptk2."""
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3

        with patch.dict(
            os.environ,
            {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER": "2,2,8,-4,0"},
            clear=False,
        ):
            self.assertEqual(
                attn_v3._parse_prefill_topk_per_layer(), (2, 2, 8, -4, 0)
            )

        with patch.dict(
            os.environ,
            {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER": "4,6,4"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                attn_v3._parse_prefill_topk_per_layer()

        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        m_q = type("_Q", (), {"shape": (1, 24576, 8, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
        m_k = type("_K", (), {"shape": (24576, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
        m_kvc = type("_KVC", (), {"shape": (544, 256, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
        m_pi = type("_PI", (), {"shape": (64 * 544,), "dtype": jnp.int32})()
        m_kl = type("_KL", (), {"shape": (64,), "dtype": jnp.int32})()
        m_cq = type("_CQ", (), {"shape": (65,), "dtype": jnp.int32})()
        m_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bkv8192,kpool8",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "32",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_TAIL_LOCAL": "2048",
            },
            clear=False,
        ):
            attn_v3._invoke_v3_kernel(
                _fake_rpa,
                queries=m_q,
                keys=m_k,
                values=None,
                kv_cache_fused=m_kvc,
                kv_lens=m_kl,
                page_indices=m_pi,
                cu_q_lens=m_cq,
                cu_kv_lens=m_cq,
                distribution=m_dist,
                attention_sink=None,
                sm_scale=0.125,
                sliding_window=None,
                soft_cap=None,
                k_scale=1.0,
                v_scale=1.0,
                prepared_inputs=True,
                skip_decode=True,
                a3_out_layout=2,
            )
            self.assertEqual(cap["_prefill_topk_slices"], 2)
            self.assertEqual(cap["_prefill_topk_tail_local"], 2048)

    def test_w17_static_sink_boundary_and_empty_tail_interpret(self):
        """#11470: tail_bkv_start preserves tail_local across bkv boundaries and skips _zero_empty."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(6517)
        opts_i = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "prefix_fast",
            "staged_qo",
            "gqa8",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })
        sq_h = 2
        bkv_sz = 1024
        bq_sz = 512
        tail_local = 256
        sk = 4
        pps = 66
        n_slots = 4
        tot_pgs = 32
        # seq0: kv_q_gap = 2048 (`2 * bkv_sz`), q_len = 512, kv_len = 2560
        #   - Bug 1 before fix: processed_q_len=2048 gave tail_bkv_start=2 -> dropped bkv=1 [1792:2048)!
        #   - Fixed: tail_bkv_start = (2048 - 256) // 1024 = 1.
        #   - Bug 2 before fix: on tq=1 (q_first=2304), s_tail_lo_ss = 4 == loc_hi = 4 on bkv=1 -> _zero_empty wiped sink!
        seqs = [(512, 2560)]
        q_tot = 512
        raw_q_np = np.asarray(jnp.asarray(rng.normal(0, 0.35, (q_tot, 512 * sq_h)), jnp.bfloat16))
        raw_kv_np = np.asarray(jnp.asarray(rng.normal(0, 0.30, (q_tot, 128 * sq_h)), jnp.float8_e4m3fn))

        kl = np.zeros((n_slots,), np.int32)
        pg = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
        cq = np.full((n_slots + 1,), q_tot, np.int32)
        cq[0] = 0
        ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)
        kl[0] = 2560
        pg[:5] = np.arange(5, dtype=np.int32)  # pages 0..3 cached [0:2048), page 4 unwritten

        base_kvc = rng.normal(0, 0.25, (tot_pgs + 2, 256, 1, 4, 128)).astype(np.float32)
        kvc_nan_np = np.asarray(
            jnp.asarray(base_kvc, jnp.float8_e4m3fn).at[4:].set(jnp.float8_e4m3fn(np.nan))
        )
        kvc_garb_np = np.asarray(
            jnp.asarray(base_kvc, jnp.float8_e4m3fn).at[4:].set(jnp.float8_e4m3fn(120.0))
        )

        kl_j, pg_j, cq_j, ckv_j = jnp.asarray(kl), jnp.asarray(pg), jnp.asarray(cq), jnp.asarray(ckv)
        dist_j = jnp.array([0, 0, 1], np.int32)

        def _run(kvc_np_in, ssink_slices):
            return rpa_v3_mod.ragged_paged_attention(
                jnp.array(raw_q_np, copy=True),
                jnp.array(raw_kv_np, copy=True),
                None,
                jnp.array(kvc_np_in, copy=True),
                kl_j,
                pg_j,
                cq_j,
                ckv_j,
                dist_j,
                None,
                None,
                sm_scale=0.125,
                sliding_window=None,
                m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                _prefill_opts=opts_i,
                _fused_out_pack=sq_h,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _kv_pack_dense2=True,
                _kv_pack_bd4=False,
                _interpret=interp,
                _prefill_topk_static_sink_slices=ssink_slices,
                _prefill_topk_tail_local=tail_local,
            )

        out_nan, kvc_upd = _run(kvc_nan_np, sk)
        out_garb, _ = _run(kvc_garb_np, sk)
        o_nan_np = _to_f32(out_nan[:q_tot])
        o_garb_np = _to_f32(out_garb[:q_tot])
        self.assertTrue(np.all(np.isfinite(o_nan_np)))
        self.assertTrue(np.array_equal(o_nan_np, o_garb_np))
        self.assertTrue(np.all(np.isfinite(_to_f32(np.asarray(kvc_upd)[4]))))

        # Reference on sequence with cached sink page 0 [0:512) + new [2048:2560) (`kv_q_gap=512, q_len=512`).
        # For tq1 [256:512) (q_first=2304, tail_local=256), attended tokens are [0:512) U [2048:q] ONLY (MUST NOT be 0/NaN!).
        keep_tq1 = sk * 128 + 512
        pg_t1 = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
        pg_t1[0] = 0   # cached page 0: sink [0:512)
        pg_t1[1] = 31  # page 31: written with raw_kv_np [0:512)
        out_t1_ref, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.array(raw_q_np, copy=True),
            jnp.array(raw_kv_np, copy=True),
            None,
            jnp.array(kvc_nan_np, copy=True),
            jnp.array([keep_tq1, 0, 0, 0], np.int32),
            jnp.asarray(pg_t1),
            jnp.array([0, 512, 512, 512, 512], np.int32),
            ckv_j,
            jnp.array([0, 0, 1], np.int32),
            None,
            None,
            sm_scale=0.125,
            sliding_window=None,
            m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_i,
            _fused_out_pack=sq_h,
            _prepared_inputs=True,
            _skip_decode=True,
            _a3_out_layout=True,
            _kv_pack_dense2=True,
            _kv_pack_bd4=False,
            _interpret=interp,
        )
        # Check tq1 [256:512) matches sink [0:512) U new [2048:q] (Bug 2 before fix wiped sink to 0/NaN!).
        got_tq1 = o_nan_np[256:512]
        ref_tq1 = _to_f32(out_t1_ref[256:512])
        cos_tq1 = float(
            np.dot(got_tq1.ravel(), ref_tq1.ravel())
            / (np.linalg.norm(got_tq1) * np.linalg.norm(ref_tq1) + 1e-12)
        )
        self.assertGreater(cos_tq1, 0.99999, f"tq1 empty-tail guard failed: cos={cos_tq1}")
        np.testing.assert_allclose(got_tq1, ref_tq1, atol=0.02, rtol=0.02)

        # Check tq0 [0:256) (q_first=2048) received [1792:2048) from bkv=1 (Bug 1 before fix skipped bkv=1!).
        ref_tq0_nosink1 = _to_f32(out_t1_ref[:256])
        self.assertGreater(float(np.max(np.abs(o_nan_np[:256] - ref_tq0_nosink1))), 0.02)

    def test_w17_ptk2_interpret_and_aot_imem(self):
        """ptk=2 passes InterpretParams K1+S2 parity, and w17 TPU7x AOT stays well below 3266 KB."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(6518)
        opts_i = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "prefix_fast",
            "staged_qo",
            "gqa8",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })
        sq_h = 2
        bkv_sz = 1024
        bq_sz = 512
        pps = 66
        n_slots = 4
        tot_pgs = 32
        seqs = [(1024, 3072)]
        q_tot = 1024
        raw_q_np = np.asarray(jnp.asarray(rng.normal(0, 0.35, (q_tot, 512 * sq_h)), jnp.bfloat16))
        raw_kv_np = np.asarray(jnp.asarray(rng.normal(0, 0.30, (q_tot, 128 * sq_h)), jnp.float8_e4m3fn))
        kl = np.zeros((n_slots,), np.int32)
        kl[0] = 3072
        pg = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
        pg[:6] = np.arange(6, dtype=np.int32)  # pages 0..3 written [0:2048), 4..5 unwritten
        cq = jnp.array([0, q_tot, q_tot, q_tot, q_tot], np.int32)
        ckv = jnp.arange(n_slots + 1, dtype=np.int32) * (pps * 512)
        base_kvc = rng.normal(0, 0.25, (tot_pgs + 2, 256, 1, 4, 128)).astype(np.float32)
        kvc_nan_np = np.asarray(jnp.asarray(base_kvc, jnp.float8_e4m3fn).at[4:].set(jnp.float8_e4m3fn(np.nan)))
        kvc_garb_np = np.asarray(jnp.asarray(base_kvc, jnp.float8_e4m3fn).at[4:].set(jnp.float8_e4m3fn(120.0)))

        def _run_ptk2(kvc_in):
            return rpa_v3_mod.ragged_paged_attention(
                jnp.array(raw_q_np, copy=True),
                jnp.array(raw_kv_np, copy=True),
                None,
                jnp.array(kvc_in, copy=True),
                jnp.asarray(kl),
                jnp.asarray(pg),
                cq,
                ckv,
                jnp.array([0, 0, 1], np.int32),
                None,
                None,
                sm_scale=0.125,
                sliding_window=None,
                m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                _prefill_opts=opts_i,
                _fused_out_pack=sq_h,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _kv_pack_dense2=True,
                _kv_pack_bd4=False,
                _interpret=interp,
                _prefill_topk_slices=2,
                _prefill_topk_qstride=32,
                _prefill_topk_in_kernel=True,
                _prefill_topk_gqa_batch=8,
                _prefill_topk_k_pair=32,
                _prefill_topk_k1_bq=1024,
                _prefill_topk_sink_slices=2,
                _prefill_topk_tail_local=512,
                _prefill_topk_kpool=4,
            )

        out_p2_nan, kvc_p2 = _run_ptk2(kvc_nan_np)
        out_p2_garb, _ = _run_ptk2(kvc_garb_np)
        o2_nan = _to_f32(out_p2_nan[:q_tot])
        o2_garb = _to_f32(out_p2_garb[:q_tot])
        self.assertTrue(np.all(np.isfinite(o2_nan)))
        self.assertTrue(np.array_equal(o2_nan, o2_garb))
        self.assertTrue(np.all(np.isfinite(_to_f32(np.asarray(kvc_p2)[4:6]))))

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT check unavailable: {exc}")

        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))

            def _w(*ca):
                s_args = jax.tree_util.tree_map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh)
                    if hasattr(x, "shape")
                    else x,
                    ca,
                )
                cap_pcs.append((kname, c, s_args))
                return c(*ca)

            return _w

        for label, sq_h_a, t_aot, bkv_a, sk_a, ptk_a, kp_a, bd4_a in (
            ("tp8_c24k_ptk8_kp8", 2, 24576, 8192, 0, 8, 8, False),
            ("tp8_c24k_ptk2_kp8", 2, 24576, 8192, 0, 2, 8, False),
            ("tp16_32k_ptk8_kp8", 1, 32768, 32768, 0, 8, 8, True),
            ("tp8_c24k_ssink4_tl2k", 2, 24576, 8192, 4, 0, 1, False),
        ):
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
                tpu_info_for_cpu_export(),
                self.subTest(aot=label),
            ):
                pps_a = 544
                n_s_a = 64
                phys_ps = 128 if bd4_a else 256
                specs = [
                    jax.ShapeDtypeStruct((t_aot, 512 * sq_h_a), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct((t_aot, 128 * sq_h_a), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a * pps_a,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                ]
                cap_pcs.clear()
                opts_cur = opts_i | ({"tp16_sq", "w9"} if sq_h_a == 1 else set())

                def _run_aot(q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_):
                    kw_a = dict(
                        sm_scale=0.125,
                        sliding_window=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        m_block_sizes=(4096, bkv_a, 256, 512),
                        _prefill_opts=opts_cur,
                        _fused_out_pack=sq_h_a,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5,
                        _a3_out_fp8_mult=32.0,
                        _kv_pack_dense2=not bd4_a,
                        _kv_pack_bd4=bd4_a,
                        _prefill_topk_tail_local=2048,
                    )
                    if ptk_a > 0:
                        kw_a.update(
                            _prefill_topk_slices=ptk_a,
                            _prefill_topk_qstride=32,
                            _prefill_topk_in_kernel=True,
                            _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=64 if (ptk_a == 8 and bkv_a >= 32768) else 32,
                            _prefill_topk_k1_bq=t_aot,
                            _prefill_topk_sink_slices=2,
                            _prefill_topk_kpool=kp_a,
                        )
                    else:
                        kw_a["_prefill_topk_static_sink_slices"] = sk_a
                    return rpa_v3_mod.ragged_paged_attention(
                        q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None, **kw_a
                    )

                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    jax.jit(_run_aot).lower(*specs)
                self.assertEqual(len(cap_pcs), 1 if sk_a > 0 else 2)
                for kname, pc_call, pc_args in cap_pcs:
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[IMEM] {label} {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)


if __name__ == "__main__":
    unittest.main()
