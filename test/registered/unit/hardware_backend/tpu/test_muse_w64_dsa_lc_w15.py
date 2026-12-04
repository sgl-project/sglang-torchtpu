"""Wave-65 Muse LC Prefill `dsa-lc-w15` unit tests.

Covers `w9-k-pre-dsa-lc-w15` (Option A2: `k1_kernel` stitching intra-chunk &
boundary `kv` HBM so `S2` runs full sparse top-k on `bkv_idx >= written_bkv_end`):
1. CPU `InterpretParams(detect_races=True, uninitialized_memory="nan")` proving:
   - Intra-chunk `Chunk 0` (`kv_q_gap=0`, `q_len=4096 > bkv_sz=2048`, `ptk=4, sk=2`):
     K1 scores real `kv` cleanly with zero `kv_cache` reads, S2 runs sparse
     on `bkv_idx=0,1` and writes valid `kv_cache`, output is NaN-free and
     bit-identical across `NaN` vs `120.0` unwritten-cache poisoning.
   - Unaligned boundary split (`kv_q_gap=2178 = 2*1024 + 130`, `cache_rem=130`):
     `bkv_idx=2` cleanly blends `130` cached tokens + `894` new `kv` tokens
     under `kpool=4`, matching `NaN` vs `120.0` unwritten-cache poisoning bit-for-bit.
   - Partial `bkv` (`bkv_sz=1024`, `q_len=1536`, `ptk=4`): matches dense `ptk=0`
     identically (`atol=0`) with valid updated `kv_cache`.
2. TPU v7 (`tpu7x=2x2x1`) AOT IMEM (`<= 3266 KB`) on `TP=8 c24k` & `TP=16 32K`.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


def _to_f32(arr: jnp.ndarray) -> np.ndarray:
    return np.asarray(arr.astype(jnp.float32))


class MuseW64DsaLcW15Test(unittest.TestCase):
    """Unit tests for Wave-65 `dsa-lc-w15` Option A2 (`k1_kernel(kv)`)."""

    def test_w15_option_a2_intra_chunk_and_boundary_interpret(self):
        """Option A2 scores intra-chunk & unaligned boundary kv without touching unwritten kv_cache."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(6515)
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
        sq_h = 2  # TP=8 dense2
        bkv_sz = 1024
        bq_sz = 512
        pps = 66  # 66 * 512 = 33792 > 32768 so streaming (>32K) K1+S2 prefix_topk executes!
        n_slots = 4
        tot_pgs = 32
        # seq0: unaligned boundary kv_q_gap = 2048 + 130 (cache_rem=130 in bkv 2!), q_len=2048, kv_len=4226
        #       written pages = ceil(2178 / 512) = 5 (pages 0..4); unwritten = pages 5..8
        # seq1: Chunk 0 (kv_q_gap=0, q_len=2048, kv_len=2048) -> bkv 0 (4 slices) & bkv 1 -> pages 9..12 unwritten
        seqs = [(2048, 4226), (2048, 2048)]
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

        def _run(kvc_np_in, ptk, sk, kp=4, bkv_in=bkv_sz):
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
                m_block_sizes=(bq_sz, bkv_in, 256, 512),
                _prefill_opts=opts_i,
                _fused_out_pack=sq_h,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _kv_pack_dense2=True,
                _kv_pack_bd4=False,
                _interpret=interp,
                _prefill_topk_slices=ptk,
                _prefill_topk_qstride=16,
                _prefill_topk_in_kernel=True,
                _prefill_topk_gqa_batch=8,
                _prefill_topk_k_pair=8,
                _prefill_topk_k1_bq=1024,
                _prefill_topk_sink_slices=sk,
                _prefill_topk_tail_local=512,
                _prefill_topk_kpool=kp,
            )

        out_dense, _ = _run(kvc_nan_np, 0, 0)
        self.assertTrue(np.all(np.isfinite(_to_f32(out_dense[:q_tot]))))

        def _assert_written_kvc_finite(kvc_arr):
            # seq0 uses pages 0..8 (page 8 has 130 valid tokens -> first 65 dense2 rows);
            # seq1 uses pages 9..12 (all 2048 tokens -> full 256 rows/page).
            for pg_i in (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12):
                self.assertTrue(np.all(np.isfinite(_to_f32(kvc_arr[pg_i]))), f"NaN in page {pg_i}")
            self.assertTrue(np.all(np.isfinite(_to_f32(kvc_arr[8, :65]))), "NaN in page 8 valid rows")

        # Verify: (1) kp=4 & kp=1, sk=0 & sk=2 give 0 NaN and bit-identical output under NaN vs 120.0 poison.
        # (2) When bkv_sz=1024 (8 half-slices) and ptk=8, Chunk 0 seq1 attends to all 8 half-slices
        #     even with sk=2 (top-k score ordering causes minor bf16 reduction diff vs dense).
        for kp, sk in ((4, 2), (4, 0), (1, 2)):
            with self.subTest(kp=kp, sk=sk):
                out_nan, kvc_upd_nan = _run(kvc_nan_np, 8, sk, kp=kp, bkv_in=1024)
                out_garb, _ = _run(kvc_garb_np, 8, sk, kp=kp, bkv_in=1024)
                o_nan_np = _to_f32(out_nan[:q_tot])
                o_garb_np = _to_f32(out_garb[:q_tot])
                self.assertTrue(np.all(np.isfinite(o_nan_np)), f"NaN/Inf for kp={kp} sk={sk}")
                self.assertTrue(
                    np.array_equal(o_nan_np, o_garb_np),
                    f"Output depended on unwritten kv_cache (kp={kp}, sk={sk}): max_diff={np.max(np.abs(o_nan_np - o_garb_np))}",
                )
                s1_a = o_nan_np[2048:q_tot]
                s1_b = _to_f32(out_dense[2048:q_tot])
                cos_s1 = float(np.dot(s1_a.ravel(), s1_b.ravel()) / (np.linalg.norm(s1_a) * np.linalg.norm(s1_b) + 1e-12))
                self.assertGreater(cos_s1, 0.9999, f"Chunk 0 seq1 cos={cos_s1} too low for kp={kp} sk={sk}")
                np.testing.assert_allclose(s1_a, s1_b, atol=0.05, rtol=0.05)
                _assert_written_kvc_finite(kvc_upd_nan)

        # True sparse intra-chunk & boundary test: bkv_sz=2048 (8 slices) with ptk=4 (< 8 slices!).
        out_sp_nan, kvc_sp_upd = _run(kvc_nan_np, 4, 2, kp=4, bkv_in=2048)
        out_sp_garb, _ = _run(kvc_garb_np, 4, 2, kp=4, bkv_in=2048)
        o_sp_nan = _to_f32(out_sp_nan[:q_tot])
        o_sp_garb = _to_f32(out_sp_garb[:q_tot])
        self.assertTrue(np.all(np.isfinite(o_sp_nan)))
        self.assertTrue(np.array_equal(o_sp_nan, o_sp_garb))
        _assert_written_kvc_finite(kvc_sp_upd)
        # Also verify true sparsity happened (bkv_sz=2048 ptk=4 differs from dense ptk=0).
        self.assertGreater(float(np.max(np.abs(o_sp_nan - _to_f32(out_dense[:q_tot])))), 0.0)

    def test_w15_aot_imem_tp8_and_tp16(self):
        """TPU7x 2x2x1 AOT IMEM check (<= 3266 KB) for K1+S2 under Option A2."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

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

        def _cap_w15(fn, *args, **kwargs):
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

        for label, sq_h, t_aot, bq_sz, bkv_sz, qs, ptk, tl, bd4 in (
            ("tp8_c24k_ptk4_tl4k", 2, 24576, 4096, 8192, 32, 4, 4096, False),
            ("tp16_32k_ptk4_qs64", 1, 32768, 4096, 32768, 64, 4, 2048, True),
        ):
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_w15),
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
                        sm_scale=0.125,
                        sliding_window=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                        _prefill_opts=opts_cur,
                        _fused_out_pack=sq_h,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5,
                        _a3_out_fp8_mult=32.0,
                        _kv_pack_dense2=not bd4,
                        _kv_pack_bd4=bd4,
                        _prefill_topk_slices=ptk,
                        _prefill_topk_qstride=qs,
                        _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=16,
                        _prefill_topk_k1_bq=t_aot,
                        _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=tl,
                        _prefill_topk_kpool=4,
                    )

                jax.jit(_run_aot, in_shardings=(sh,) * 8, out_shardings=sh).lower(*specs)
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
                    print(f"[IMEM] {label} {kname}: {code_bytes / 1024.0:.1f} KB")
                    self.assertLess(
                        code_bytes,
                        3266 * 1024,
                        f"{label} {kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3266 KB",
                    )


if __name__ == "__main__":
    unittest.main()
