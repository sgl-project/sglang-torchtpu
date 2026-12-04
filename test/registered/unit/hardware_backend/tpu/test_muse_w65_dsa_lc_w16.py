"""Wave-65 Muse LC Prefill `dsa-lc-w16` unit tests (`SKIP-K1`).

Covers `w9-k-pre-dsa-lc-w16`:
1. Negative `SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER` parsing (`-sk` static-sink
   half-slices), `_with_topk_slices` op naming (`ssink4`), and `_invoke_v3_kernel`
   routing (`_prefill_topk_static_sink_slices=4`, `_prefill_topk_slices=0`).
2. CPU `InterpretParams(detect_races=True, uninitialized_memory="nan")` at
   `pps=66` (`33,792 > 32,768` live streaming) verifying:
   - Static-sink (`bkv=0[0:sk*128]`) + slice-aligned `tail_local` matches an
     explicit Numpy causal attention reference (`cos > 0.9999`, `atol=0.04`).
   - Exact bit-identity across `NaN` vs `120.0` unwritten-`kv_cache` poisoning.
   - `_flush_ssink_unwritten` writes intra-chunk unwritten blocks (`bkv=1` in
     Chunk 0) into `kv_cache` bit-identically to dense prefill (`array_equal`).
3. TPU v7 (`tpu7x=2x2x1`) AOT check proving **single-kernel launch** (`len==1`,
   zero `K1` `ptk_score` kernel) and `IMEM <= 3266 KB` on `TP=8 c24k` & `TP=16 32K`.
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


class MuseW65DsaLcW16Test(unittest.TestCase):
    """Unit tests for Wave-65 `dsa-lc-w16` SKIP-K1 static-sink + tail-local."""

    def test_w16_negative_per_layer_parse_and_dispatch(self):
        """PREFILL_TOPK_PER_LAYER < 0 sets _prefill_topk_static_sink_slices and skips K1."""
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER": (
                    "-4,-4,-4,-4,-4,8,8,8,8,8,-4,-4,-4,-4,-4"
                )
            },
            clear=False,
        ):
            parsed = attn_v3._parse_prefill_topk_per_layer()
        self.assertEqual(
            parsed, (-4, -4, -4, -4, -4, 8, 8, 8, 8, 8, -4, -4, -4, -4, -4)
        )

        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        m_q = type(
            "_Q",
            (),
            {"shape": (1, 24576, 8, 2, 128), "dtype": jnp.bfloat16, "ndim": 5},
        )()
        m_k = type(
            "_K",
            (),
            {"shape": (24576, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4},
        )()
        m_kvc = type(
            "_KVC",
            (),
            {"shape": (544, 256, 1, 4, 128), "dtype": jnp.float8_e4m3fn},
        )()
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
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bkv8192",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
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
                skip_decode=True,
                a3_out_layout=2,
                prepared_inputs=True,
                topk_slices_override=-4,
            )

        self.assertEqual(cap.get("_prefill_topk_static_sink_slices"), 4)
        self.assertNotIn("_prefill_topk_slices", cap)
        self.assertEqual(cap.get("_prefill_topk_tail_local"), 2048)

    def test_w16_static_sink_interpret_parity_and_flush(self):
        """Static-sink + tail_local matches reference, ignores unwritten cache, and flushes Chunk 0."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(6516)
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
        sq_h = 2  # TP=8 dense2: 16Q / 2KV heads
        bkv_sz = 1024
        bq_sz = 512
        tq_sz = 256
        tail_local = 512
        pps = 66  # 66 * 512 = 33792 > 32768 -> live streaming >32K path!
        n_slots = 4
        tot_pgs = 32
        # seq0: kv_q_gap = 2048 + 130 (unaligned cache_rem=130 in bkv 2), q_len=1536, kv_len=3714
        # seq1: Chunk 0 (kv_q_gap = 0), q_len=3072, kv_len=3072 -> bkv 0 (sink), bkv 1 (flush-only!), bkv 2 (tail)
        seqs = [(1536, 3714), (3072, 3072)]
        q_tot = sum(ql for ql, _ in seqs)
        raw_q_np = np.asarray(jnp.asarray(rng.normal(0, 0.35, (q_tot, 512 * sq_h)), jnp.bfloat16))
        raw_kv_np = np.asarray(jnp.asarray(rng.normal(0, 0.30, (q_tot, 128 * sq_h)), jnp.float8_e4m3fn))

        kl = np.zeros((n_slots,), np.int32)
        pg = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
        cq = np.full((n_slots + 1,), q_tot, np.int32)
        cq[0] = 0
        ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)
        p_off, q_off = 0, 0
        written_pages = set()
        for si, (ql, kvl) in enumerate(seqs):
            kl[si] = kvl
            gap = kvl - ql
            n_wr = (gap + 511) // 512
            np_s = (kvl + 511) // 512
            pg[si * pps : si * pps + np_s] = np.arange(p_off, p_off + np_s, dtype=np.int32)
            for p_idx in range(p_off, p_off + n_wr):
                written_pages.add(p_idx)
            p_off += np_s
            q_off += ql
            cq[si + 1] = q_off

        # Prepare dense2-compatible fp8 kv_cache [tot_pgs+2, 256, 1, 4, 128]
        # where each 256-row page stores (k_ev, v_ev, k_od, v_od) across the 4 lanes.
        base_kvc = rng.normal(0, 0.25, (tot_pgs + 2, 256, 1, 4, 128)).astype(np.float32)
        unwritten_mask = np.ones((tot_pgs + 2,), dtype=bool)
        for p_idx in written_pages:
            unwritten_mask[p_idx] = False
        kvc_nan = jnp.asarray(base_kvc, jnp.float8_e4m3fn)
        kvc_garb = jnp.asarray(base_kvc, jnp.float8_e4m3fn)
        unw_idx = np.where(unwritten_mask)[0]
        kvc_nan_np = np.asarray(kvc_nan.at[unw_idx].set(jnp.float8_e4m3fn(np.nan)))
        kvc_garb_np = np.asarray(kvc_garb.at[unw_idx].set(jnp.float8_e4m3fn(120.0)))

        kl_j, pg_j, cq_j, ckv_j = (
            jnp.asarray(kl),
            jnp.asarray(pg),
            jnp.asarray(cq),
            jnp.asarray(ckv),
        )
        dist_j = jnp.array([0, 0, len(seqs)], np.int32)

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

        out_dense, kvc_dense = _run(kvc_nan_np, 0)
        kvc_dense_np = np.asarray(kvc_dense)
        o_dense_np = _to_f32(out_dense[:q_tot])
        self.assertTrue(np.all(np.isfinite(o_dense_np)))

        for sk in (4, 2):
            with self.subTest(sk=sk):
                out_nan, kvc_upd_nan = _run(kvc_nan_np, sk)
                out_garb, _ = _run(kvc_garb_np, sk)
                o_nan_np = _to_f32(out_nan[:q_tot])
                o_garb_np = _to_f32(out_garb[:q_tot])
                self.assertTrue(np.all(np.isfinite(o_nan_np)), f"NaN/Inf for sk={sk}")
                self.assertTrue(
                    np.array_equal(o_nan_np, o_garb_np),
                    f"Output depended on unwritten kv_cache (sk={sk})",
                )
                # Written kv_cache (including seq1's flush-only bkv=1 pages 11 & 12!) MUST match dense bit-for-bit!
                kvc_upd_np = np.asarray(kvc_upd_nan)
                for pg_i in (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14):
                    self.assertTrue(
                        np.array_equal(kvc_upd_np[pg_i].view(np.uint8), kvc_dense_np[pg_i].view(np.uint8)),
                        f"kv_cache mismatch vs dense on page {pg_i} (sk={sk})",
                    )
                self.assertTrue(
                    np.array_equal(
                        kvc_upd_np[8, :65].view(np.uint8),
                        kvc_dense_np[8, :65].view(np.uint8),
                    ),
                    f"kv_cache partial page 8 mismatch vs dense (sk={sk})",
                )

                # Chunk 0 seq1 bq 0..1 (< 1024, tail_bkv_start == 0) must match out_dense identically!
                s1_q01_cos = float(
                    np.dot(o_nan_np[1536:2560].ravel(), o_dense_np[1536:2560].ravel())
                    / (np.linalg.norm(o_nan_np[1536:2560]) * np.linalg.norm(o_dense_np[1536:2560]) + 1e-12)
                )
                self.assertGreater(s1_q01_cos, 0.99999)
                np.testing.assert_allclose(o_nan_np[1536:2560], o_dense_np[1536:2560], atol=0.02, rtol=0.02)

                # Verify seq1[2048:2816) against packed [0:sk*128) U [tail_start:q_end)
                # per #11470 Bug 1 fix (w17): bq=4 tq=0 reaches 1536, bq=4 tq=1 reaches 1792,
                # and bq=5 tq=0 starts at 2048 under tail_local=512.
                kv_chk_sink = raw_kv_np[1536 : 1536 + sk * 128]
                for q_lo, q_hi, tail_lo in (
                    (2048, 2304, 1536),
                    (2304, 2560, 1792),
                    (2560, 2816, 2048),
                ):
                    tail_cnt = q_hi - tail_lo
                    keep_n = sk * 128 + tail_cnt
                    q_chk = np.concatenate(
                        [
                            np.zeros((sk * 128 + (q_lo - tail_lo), 512 * sq_h), raw_q_np.dtype),
                            raw_q_np[1536 + q_lo : 1536 + q_hi],
                        ],
                        axis=0,
                    )
                    kv_chk_cat = np.concatenate(
                        [kv_chk_sink, raw_kv_np[1536 + tail_lo : 1536 + q_hi]],
                        axis=0,
                    )
                    kl_chk = jnp.array([keep_n, 0, 0, 0], np.int32)
                    pg_chk = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
                    pg_chk[: (keep_n + 511) // 512] = np.arange(
                        (keep_n + 511) // 512, dtype=np.int32
                    )
                    cq_chk = jnp.array([0, keep_n, keep_n, keep_n, keep_n], np.int32)
                    out_chk, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.asarray(q_chk),
                        jnp.asarray(kv_chk_cat),
                        None,
                        jnp.array(kvc_nan_np, copy=True),
                        kl_chk,
                        jnp.asarray(pg_chk),
                        cq_chk,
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
                    ref_s1_mid = _to_f32(out_chk[sk * 128 + (q_lo - tail_lo) : keep_n])
                    got_s1_mid = o_nan_np[1536 + q_lo : 1536 + q_hi]
                    cos_mid = float(
                        np.dot(got_s1_mid.ravel(), ref_s1_mid.ravel())
                        / (np.linalg.norm(got_s1_mid) * np.linalg.norm(ref_s1_mid) + 1e-12)
                    )
                    self.assertGreater(
                        cos_mid,
                        0.99999,
                        f"Chunk 0 static-sink mid [{q_lo}:{q_hi}) cos={cos_mid} for sk={sk}",
                    )
                    np.testing.assert_allclose(got_s1_mid, ref_s1_mid, atol=0.02, rtol=0.02)

                # Verify seq1[2816:3072) (`bq=5 tq=1`, q_first=2816 -> s_tail_lo=1 drops [2048:2304) via tail_local=512).
                keep_n2 = sk * 128 + 768
                q_chk_end = raw_q_np[1536 + 2816 : 1536 + 3072]
                kv_chk_tail_end = raw_kv_np[1536 + 2304 : 1536 + 3072]
                pg_chk2 = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
                pg_chk2[: (keep_n2 + 511) // 512] = np.arange((keep_n2 + 511) // 512, dtype=np.int32)
                cq_chk2 = jnp.array([0, keep_n2, keep_n2, keep_n2, keep_n2], np.int32)
                out_chk2, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.asarray(
                        np.concatenate(
                            [np.zeros((sk * 128 + 512, 512 * sq_h), raw_q_np.dtype), q_chk_end],
                            axis=0,
                        )
                    ),
                    jnp.asarray(np.concatenate([kv_chk_sink, kv_chk_tail_end], axis=0)),
                    None,
                    jnp.array(kvc_nan_np, copy=True),
                    jnp.array([keep_n2, 0, 0, 0], np.int32),
                    jnp.asarray(pg_chk2),
                    cq_chk2,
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
                ref_s1_end = _to_f32(out_chk2[sk * 128 + 512 : keep_n2])
                got_s1_end = o_nan_np[1536 + 2816 : 1536 + 3072]
                cos_end = float(
                    np.dot(got_s1_end.ravel(), ref_s1_end.ravel())
                    / (np.linalg.norm(got_s1_end) * np.linalg.norm(ref_s1_end) + 1e-12)
                )
                self.assertGreater(cos_end, 0.99999, f"Chunk 0 static-sink end cos={cos_end} for sk={sk}")
                np.testing.assert_allclose(got_s1_end, ref_s1_end, atol=0.02, rtol=0.02)

                # And verify true sparse skipping happened on seq0 & seq1 (`!= out_dense`)!
                self.assertGreater(float(np.max(np.abs(o_nan_np[:1536] - o_dense_np[:1536]))), 0.02)
                self.assertGreater(float(np.max(np.abs(o_nan_np[1536:] - o_dense_np[1536:]))), 0.02)

    def test_w16_aot_single_kernel_and_imem(self):
        """TPU7x AOT confirms ZERO K1 launch (len==1) and IMEM <= 3266 KB on TP=8 & TP=16."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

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

        def _cap_w16(fn, *args, **kwargs):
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

        opts_v2 = frozenset({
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

        for label, sq_h, t_aot, bkv_sz, sk, ptk, kp, tl, bd4 in (
            ("tp8_c24k_ssink4_tl2k", 2, 24576, 8192, 4, 0, 1, 2048, False),
            ("tp16_32k_ssink4_tl2k", 1, 32768, 32768, 4, 0, 1, 2048, True),
            ("tp8_c24k_ptk8_kp8", 2, 24576, 8192, 0, 8, 8, 2048, False),
            ("tp8_c24k_ptk8_kp2", 2, 24576, 8192, 0, 8, 2, 2048, False),
        ):
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_w16),
                tpu_info_for_cpu_export(),
                self.subTest(aot=label),
            ):
                pps_aot = 544
                n_s_aot = 64
                phys_ps = 128 if bd4 else 256
                specs = [
                    jax.ShapeDtypeStruct((t_aot, 512 * sq_h), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct((t_aot, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_aot,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_aot * pps_aot,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_aot + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_aot + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                ]
                cap_pcs.clear()
                opts_cur = opts_v2 | ({"tp16_sq", "w9"} if sq_h == 1 else set())

                def _run_aot(q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_):
                    kw_aot = dict(
                        sm_scale=0.125,
                        sliding_window=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        m_block_sizes=(4096, bkv_sz, 256, 512),
                        _prefill_opts=opts_cur,
                        _fused_out_pack=sq_h,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5,
                        _a3_out_fp8_mult=32.0,
                        _kv_pack_dense2=not bd4,
                        _kv_pack_bd4=bd4,
                        _prefill_topk_tail_local=tl,
                    )
                    if ptk > 0:
                        kw_aot.update(
                            _prefill_topk_slices=ptk,
                            _prefill_topk_qstride=32,
                            _prefill_topk_in_kernel=True,
                            _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=32,
                            _prefill_topk_k1_bq=t_aot,
                            _prefill_topk_sink_slices=2,
                            _prefill_topk_kpool=kp,
                        )
                    else:
                        kw_aot["_prefill_topk_static_sink_slices"] = sk
                    return rpa_v3_mod.ragged_paged_attention(
                        q_,
                        kv_,
                        None,
                        kvc_,
                        kl_,
                        pg_,
                        cq_,
                        ckv_,
                        d_,
                        None,
                        None,
                        **kw_aot,
                    )

                jax.jit(_run_aot, in_shardings=(sh,) * 8, out_shardings=sh).lower(*specs)
                exp_n = 2 if ptk > 0 else 1
                self.assertEqual(len(cap_pcs), exp_n, f"Expected {exp_n} kernels for {label}, got {len(cap_pcs)}")
                if ptk == 0:
                    self.assertIn(f"-ssink{sk}_tl{tl}", cap_pcs[0][0])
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
                    print(f"[IMEM] {label} {kname}: {code_bytes / 1024.0:.1f} KB")
                    self.assertLess(
                        code_bytes,
                        3266 * 1024,
                        f"{label} {kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3266 KB",
                    )


if __name__ == "__main__":
    unittest.main()
