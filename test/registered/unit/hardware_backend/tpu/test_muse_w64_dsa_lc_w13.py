"""Wave-64 Muse LC Prefill `dsa-lc-w13` unit tests.

Covers `w9-k-pre-dsa-lc-w13`:
1. Opt-in `TOPK_QSTRIDE=64` routing and host downshift (`TP=8` `qs=64 -> 32` to protect
   `S2` `acc_scratch` VMEM, `TP=16` `bq >= 8192` `qs=64`).
2. CPU `InterpretParams(detect_races=True, uninitialized_memory="nan")` numerical
   parity between BF16 Q and compact 2D FP8 Q in K1+S2 with ragged `lead_q=17`
   (`32`-row align) and `tail_thresh = 1 * topk_slices`.
3. TPU v7 (`tpu7x=2x2x1`) AOT IMEM (`< 3266 KB`) across `FP8 Q` + `qs=64/32`.
"""

from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


class MuseW64DsaLcW13Test(unittest.TestCase):
    """Unit tests for Wave-64 `dsa-lc-w13` features."""

    def test_w13_fp8_q_qs64_tail_thresh16_parity_and_aot(self):
        """Wave-64 dsa-lc-w13: FP8 Q inside K1+S2, qs=64 opt-in/downshift, tail_thresh=1*ptk, AOT IMEM."""
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        for label, sq_h, bd4, exp_k1b in (
            ("tp16_qs64_optin", 1, True, 49152),
            ("tp8_qs64_optin", 2, False, 24576),
        ):
            with self.subTest(qs64_routing=label):
                phys_pps = 128 if bd4 else 256
                pps = 544
                m_q = type(
                    "_Q", (), {"shape": (1, 24576, 4 * sq_h, 2, 128), "dtype": jnp.bfloat16, "ndim": 5}
                )()
                m_k = type("_K", (), {"shape": (24576, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
                m_kvc = type("_KVC", (), {"shape": (pps, phys_pps, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
                m_pi = type("_PI", (), {"shape": (64 * pps,), "dtype": jnp.int32})()
                m_kl = type("_KL", (), {"shape": (64,), "dtype": jnp.int32})()
                m_cq = type("_CQ", (), {"shape": (65,), "dtype": jnp.int32})()
                m_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
                env_map = {
                    "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                    "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                    "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                    "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bkv32768",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "64",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
                }
                with patch.dict(os.environ, env_map, clear=False):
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
                        a3_out_layout=sq_h if sq_h == 2 else 2,
                        kv_pack_bd4=bd4,
                    )
                self.assertEqual(cap["_prefill_topk_qstride"], 64)
                self.assertEqual(cap["_prefill_topk_gqa_batch"], 8)
                self.assertEqual(cap["_prefill_topk_k_pair"], 32)
                self.assertEqual(cap["_prefill_topk_k1_bq"], exp_k1b)

        for r_tag, q_dt, exp_bq in (
            ("tp16_bf16_bq8k_clamped", jnp.bfloat16, 4096),
            ("tp16_fp8q_bq8k_allowed", jnp.float8_e4m3fn, 8192),
        ):
            with self.subTest(bq8k_gate=r_tag):
                m_q = type("_Q", (), {"shape": (1, 24576, 4, 2, 128), "dtype": q_dt, "ndim": 5})()
                m_k = type("_K", (), {"shape": (24576, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
                m_kvc = type("_KVC", (), {"shape": (544, 128, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
                m_pi = type("_PI", (), {"shape": (64 * 544,), "dtype": jnp.int32})()
                m_kl = type("_KL", (), {"shape": (64,), "dtype": jnp.int32})()
                m_cq = type("_CQ", (), {"shape": (65,), "dtype": jnp.int32})()
                m_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
                with patch.dict(
                    os.environ,
                    {
                        "SGLANG_TPU_KV_PACK_DENSE2": "0",
                        "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                        "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                        "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                        "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768",
                        "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                        "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "64",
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
                        kv_pack_bd4=True,
                    )
                self.assertEqual(cap["m_block_sizes"], (exp_bq, 32768, 256, 512))

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(6413)
        opts_base = frozenset({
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
        sm_scale = 0.125
        exp_scale = sm_scale * math.log2(math.e)
        for tag, sq_h, d2, bd4, bq_i, qs_i, seqs, t_buf in (
            ("tp16_bd4_fp8q_qs16_lead17", 1, False, True, 2048, 16, [(1041, 3073), (39, 2561)], 1120),
            ("tp8_d2_fp8q_qs16_lead17", 2, True, False, 2048, 16, [(1041, 3073), (39, 2561)], 1120),
        ):
            with self.subTest(fp8q_interp=tag):
                phys_pps = 128 if bd4 else 256
                pps = 16
                raw_q = jnp.asarray(rng.normal(0, 0.35, (t_buf, 512 * sq_h)), jnp.bfloat16)
                q_f8 = jnp.clip(raw_q.astype(jnp.float32) * exp_scale, -448.0, 448.0).astype(jnp.float8_e4m3fn)
                q_bf = (q_f8.astype(jnp.float32) / exp_scale).astype(jnp.bfloat16)
                kv2_np = rng.normal(0, 0.30, (t_buf, 128 * sq_h)).astype(np.float32)
                n_slots = 8
                tot_pgs = n_slots * pps
                kvc_np = rng.normal(0, 0.25, (tot_pgs + 2, phys_pps, 1, 4, 128)).astype(np.float32)
                kl = np.zeros((n_slots,), np.int32)
                pg = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
                q_tot = sum(ql for ql, _ in seqs)
                cq = np.full((n_slots + 1,), q_tot, np.int32)
                cq[0] = 0
                ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)
                p_off, q_off = 0, 0
                for si, (ql, kvl) in enumerate(seqs):
                    kl[si] = kvl
                    np_s = (kvl + 511) // 512
                    pg[si * pps : si * pps + np_s] = np.arange(p_off, p_off + np_s, dtype=np.int32)
                    p_off += np_s
                    q_off += ql
                    cq[si + 1] = q_off
                opts_i = opts_base | ({"tp16_sq"} if sq_h == 1 else set())
                dist_j = jnp.array([0, 0, len(seqs)], np.int32)
                kl_j, pg_j, cq_j, ckv_j = (
                    jnp.asarray(kl),
                    jnp.asarray(pg),
                    jnp.asarray(cq),
                    jnp.asarray(ckv),
                )
                out_bf, _ = rpa_v3_mod.ragged_paged_attention(
                    q_bf,
                    jnp.asarray(kv2_np, jnp.float8_e4m3fn),
                    None,
                    jnp.asarray(kvc_np, jnp.float8_e4m3fn),
                    kl_j,
                    pg_j,
                    cq_j,
                    ckv_j,
                    dist_j,
                    None,
                    None,
                    sm_scale=sm_scale,
                    sliding_window=None,
                    m_block_sizes=(bq_i, 2048, 256, 512),
                    _prefill_opts=opts_i,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5,
                    _a3_out_fp8_mult=32.0,
                    _kv_pack_dense2=d2,
                    _kv_pack_bd4=bd4,
                    _interpret=interp,
                    _prefill_topk_slices=4,
                    _prefill_topk_qstride=qs_i,
                    _prefill_topk_in_kernel=True,
                    _prefill_topk_gqa_batch=8,
                    _prefill_topk_k_pair=32,
                    _prefill_topk_k1_bq=bq_i,
                    _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=256,
                    _prefill_topk_kpool=4,
                )
                out_f8, _ = rpa_v3_mod.ragged_paged_attention(
                    q_f8,
                    jnp.asarray(kv2_np, jnp.float8_e4m3fn),
                    None,
                    jnp.asarray(kvc_np, jnp.float8_e4m3fn),
                    kl_j,
                    pg_j,
                    cq_j,
                    ckv_j,
                    dist_j,
                    None,
                    None,
                    sm_scale=sm_scale,
                    sliding_window=None,
                    m_block_sizes=(bq_i, 2048, 256, 512),
                    _prefill_opts=opts_i,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5,
                    _a3_out_fp8_mult=32.0,
                    _kv_pack_dense2=d2,
                    _kv_pack_bd4=bd4,
                    _interpret=interp,
                    _prefill_topk_slices=4,
                    _prefill_topk_qstride=qs_i,
                    _prefill_topk_in_kernel=True,
                    _prefill_topk_gqa_batch=8,
                    _prefill_topk_k_pair=32,
                    _prefill_topk_k1_bq=bq_i,
                    _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=256,
                    _prefill_topk_kpool=4,
                )
                r0 = np.asarray(out_bf[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_f8[:q_tot], dtype=np.float32)
                self.assertEqual(out_f8.dtype, jnp.float8_e4m3fn)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(np.dot(r0.ravel(), r1.ravel()) / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12))
                self.assertGreaterEqual(cos_v, 0.9999)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT IMEM check unavailable: {exc}")

        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap_w13(fn, *args, **kwargs):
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

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_w13),
            tpu_info_for_cpu_export(),
        ):
            aot_cases = (
                ("tp16_24k_bq8k_qs64_fp8q", 1, 24576, 8192, 49152, False, True, jnp.float8_e4m3fn, 64, "-ptk16_qs64"),
                ("tp16_24k_bq8k_qs32_fp8q", 1, 24576, 8192, 49152, False, True, jnp.float8_e4m3fn, 32, "-ptk16_qs32"),
                ("tp8_24k_bq4k_qs64_fp8q_downshift", 2, 24576, 4096, 24576, True, False, jnp.float8_e4m3fn, 64, "-ptk16_qs32"),
                ("tp8_24k_bq4k_qs64_bf16_downshift", 2, 24576, 4096, 24576, True, False, jnp.bfloat16, 64, "-ptk16_qs32"),
            )
            for tag, sq_h, q_l, bq_v, k1b_v, d2_a, bd4_a, q_dt, qs_v, exp_tok in aot_cases:
                with self.subTest(aot_w13=tag):
                    opts_a = opts_base | ({"tp16_sq"} if sq_h == 1 else set())
                    phys_pps = 128 if bd4_a else 256
                    specs = [
                        jax.ShapeDtypeStruct((q_l, 512 * sq_h), q_dt, sharding=sh),
                        jax.ShapeDtypeStruct((q_l, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((2048, phys_pps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 544,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    ]
                    cap_pcs.clear()

                    def _run_w13(
                        q_i,
                        kv_i,
                        kvc_i,
                        kl_i,
                        pg_i,
                        cq_i,
                        ckv_i,
                        d_i,
                        sq_h=sq_h,
                        bq_v=bq_v,
                        k1b_v=k1b_v,
                        d2_a=d2_a,
                        bd4_a=bd4_a,
                        qs_v=qs_v,
                        opts_a=opts_a,
                    ):
                        return rpa_v3_mod.ragged_paged_attention(
                            q_i,
                            kv_i,
                            None,
                            kvc_i,
                            kl_i,
                            pg_i,
                            cq_i,
                            ckv_i,
                            d_i,
                            None,
                            None,
                            sm_scale=0.125,
                            sliding_window=None,
                            k_scale=1.0,
                            v_scale=1.0,
                            m_block_sizes=(bq_v, 32768, 256, 512),
                            _prefill_opts=opts_a,
                            _fused_out_pack=sq_h,
                            _prepared_inputs=True,
                            _skip_decode=True,
                            _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5,
                            _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a,
                            _kv_pack_bd4=bd4_a,
                            _prefill_topk_slices=16,
                            _prefill_topk_qstride=qs_v,
                            _prefill_topk_in_kernel=True,
                            _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=32,
                            _prefill_topk_k1_bq=k1b_v,
                            _prefill_topk_sink_slices=6,
                            _prefill_topk_tail_local=2048,
                            _prefill_topk_kpool=4,
                        )

                    lowered = jax.jit(_run_w13, in_shardings=(sh,) * 8, out_shardings=sh).lower(*specs)
                    hlo_txt = lowered.as_text()
                    self.assertIn(exp_tok, hlo_txt)
                    self.assertEqual(len(cap_pcs), 2)
                    for kname, cfn, s_args in cap_pcs:
                        kc = (
                            jax.jit(
                                lambda *a, f=cfn: f(*a),
                                in_shardings=(sh,) * len(s_args),
                                out_shardings=sh,
                            )
                            .lower(*s_args)
                            .compile()
                        )
                        code_bytes = int(kc.memory_analysis().generated_code_size_in_bytes)
                        self.assertLess(
                            code_bytes,
                            3266 * 1024,
                            f"{tag} {kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3266 KB",
                        )


if __name__ == "__main__":
    unittest.main()
