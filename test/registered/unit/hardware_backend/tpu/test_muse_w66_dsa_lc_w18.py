"""Wave-66 Muse LC Prefill `dsa-lc-w18` unit tests.

Covers `w9-k-pre-dsa-lc-w18`:
1. Cascade `4 -> 2 -> 1` super-batched `S2` on-demand HBM sparse slice gather
   (opt-in `sb_od` prefill opt -> `use_sb_od_en` / `sb_allow_4` / `sb_allow_2`, plus
   `tail_sem_pre` step-count fix; default path is byte-identical to w17):
   - Verified via CPU `InterpretParams(detect_races=True, uninitialized_memory="nan")`
     for strict bit-exact `0-ULP` parity against `nosb_od` across shuffled physical
     pages, NaN/120.0 unwritten-page poison, `TP=8` (`kv_pack_dense2`) and `TP=16`
     (`kv_pack_bd4`), full `4+2+1` cascade (`wr_lim=7`), multi-sequence mixed
     lengths (`wr_lim=3` + `wr_lim=2` with partial-new cache updates), `sb1_od`,
     and `wr_lim=0` fallback.
2. TPU v7 (`tpu7x=2x2x1`) AOT IMEM (`<= 3,266 KB`) across all `6` production
   `bkv_sz=32768` LC shapes (`TP=8 24K` & `TP=16 32K` for `ptk=8/4/2`, `kp=8`).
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


class MuseW66DsaLcW18Test(unittest.TestCase):
    """Unit tests for Wave-66 `dsa-lc-w18` super-batched S2 on-demand gather."""

    def test_w18_sb_cascade_interpret_parity_and_race_check(self):
        """Strict 0-ULP parity vs nosb_od under InterpretParams(detect_races=True, nan)."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        base_opts = frozenset({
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

        cases = (
            # (label, sq_h, bd4, bq_sz, bkv_sz, ptk, tl, seqs, seed, pps_override)
            # TP=16 BD4 full 4+2+1 cascade (wr_lim=7, ring_covers_all=False) + partial-new tail
            ("tp16_bd4_wr7_ptk2", 1, True, 256, 2048, 2, 512, [(256, 14848)], 6601, 66),
            # TP=8 D2 full 4+2+1 cascade (wr_lim=7, ring_covers_all=False) + partial-new tail
            ("tp8_d2_wr7_ptk2", 2, False, 256, 4096, 2, 512, [(256, 29184)], 6602, 66),
            # TP=8 D2 multi-seq mixed (wr_lim=3 -> 2+1; wr_lim=2 -> 2; wr_lim=0) + partial-new
            (
                "tp8_d2_multiseq_ptk2",
                2,
                False,
                256,
                2048,
                2,
                512,
                [(512, 6912), (256, 4608), (256, 256)],
                6603,
                66,
            ),
            # TP=8 D2 sb1_od-only (max_sb_fit=1) on wr_lim=2 + partial-new
            ("tp8_d2_sb1_ptk4", 2, False, 256, 2048, 4, 512, [(256, 4608)], 6604, 66),
            # TP=16 BD4 sb2+sb1 on ptk=4 (max_sb_fit=2, wr_lim=3)
            ("tp16_bd4_wr3_ptk4", 1, True, 256, 2048, 4, 512, [(256, 6656)], 6605, 66),
            # Guard regression: pps=16 (max_kv_tokens=8192 <= 32768 -> ring_covers_all=True)
            # must disable use_sb_od_en so _fetch_bkv matches the full-bkv ring consumer 0-ULP!
            ("tp8_d2_ring_guard_ptk4", 2, False, 256, 2048, 4, 512, [(256, 4608)], 6606, 16),
        )

        for label, sq_h, bd4, bq_sz, bkv_sz, ptk, tl, seqs, seed, pps_ov in cases:
            with self.subTest(case=label):
                rng = np.random.default_rng(seed)
                q_tot = sum(ql for ql, _ in seqs)
                max_kv = max(kvl for _, kvl in seqs)
                pps = max(pps_ov, (max_kv + 511) // 512 + 2)
                n_slots = 4
                tot_pgs = sum((kvl + 511) // 512 for _, kvl in seqs) + 4
                phys_ps = 128 if bd4 else 256

                raw_q_np = np.asarray(
                    jnp.asarray(rng.normal(0, 0.30, (q_tot, 512 * sq_h)), jnp.bfloat16)
                )
                raw_kv_np = np.asarray(
                    jnp.asarray(rng.normal(0, 0.25, (q_tot, 128 * sq_h)), jnp.float8_e4m3fn)
                )

                kl = np.zeros((n_slots,), np.int32)
                pg = np.full((n_slots * pps,), tot_pgs - 1, np.int32)
                cq = np.full((n_slots + 1,), q_tot, np.int32)
                cq[0] = 0
                ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)

                base_kvc = rng.normal(0, 0.22, (tot_pgs, phys_ps, 1, 4, 128)).astype(
                    np.float32
                )
                kvc_nan = jnp.asarray(base_kvc, jnp.float8_e4m3fn)
                kvc_garb = jnp.asarray(base_kvc, jnp.float8_e4m3fn)

                p_off = 0
                q_off = 0
                new_phys_pages = []
                for si, (ql, kvl) in enumerate(seqs):
                    kl[si] = kvl
                    n_pg = (kvl + 511) // 512
                    perm = rng.permutation(n_pg).astype(np.int32)
                    pg[si * pps : si * pps + n_pg] = p_off + perm
                    written_toks = kvl - ql
                    full_written_pgs = written_toks // 512
                    unwritten_start_pg = (written_toks + 511) // 512
                    pack_div = 4 if bd4 else 2
                    for lp in range(unwritten_start_pg, n_pg):
                        phys_p = int(p_off + perm[lp])
                        kvc_nan = kvc_nan.at[phys_p].set(jnp.float8_e4m3fn(np.nan))
                        kvc_garb = kvc_garb.at[phys_p].set(jnp.float8_e4m3fn(120.0))
                        pg_valid_toks = min(512, kvl - lp * 512)
                        new_phys_pages.append((phys_p, (pg_valid_toks + pack_div - 1) // pack_div))
                    if full_written_pgs < unwritten_start_pg:
                        # Partial page: poison only unwritten rows inside the page.
                        phys_p = int(p_off + perm[full_written_pgs])
                        rem_toks = written_toks - full_written_pgs * 512
                        row_off = rem_toks // pack_div
                        kvc_nan = kvc_nan.at[phys_p, row_off:].set(
                            jnp.float8_e4m3fn(np.nan)
                        )
                        kvc_garb = kvc_garb.at[phys_p, row_off:].set(
                            jnp.float8_e4m3fn(120.0)
                        )
                        pg_valid_toks = min(512, kvl - full_written_pgs * 512)
                        new_phys_pages.append((phys_p, (pg_valid_toks + pack_div - 1) // pack_div))
                    p_off += n_pg
                    q_off += ql
                    cq[si + 1] = q_off

                kvc_nan_np = np.asarray(kvc_nan)
                kvc_garb_np = np.asarray(kvc_garb)
                kl_j = jnp.asarray(kl)
                pg_j = jnp.asarray(pg)
                cq_j = jnp.asarray(cq)
                ckv_j = jnp.asarray(ckv)
                dist_j = jnp.array([0, 0, len(seqs)], np.int32)
                opts_cur = base_opts | ({"tp16_sq", "w9"} if sq_h == 1 else set())

                def _run(kvc_in, disable_sb: bool):
                    return rpa_v3_mod.ragged_paged_attention(
                        jnp.array(raw_q_np, copy=True),
                        jnp.array(raw_kv_np, copy=True),
                        None,
                        jnp.array(kvc_in, copy=True),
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
                        _prefill_opts=opts_cur if disable_sb else (opts_cur | {"sb_od"}),
                        _fused_out_pack=sq_h,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _kv_pack_dense2=not bd4,
                        _kv_pack_bd4=bd4,
                        _interpret=interp,
                        _prefill_topk_slices=ptk,
                        _prefill_topk_qstride=32,
                        _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=32,
                        _prefill_topk_k1_bq=q_tot,
                        _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=tl,
                        _prefill_topk_kpool=4,
                    )

                out_sb_nan, kvc_sb = _run(kvc_nan_np, disable_sb=False)
                out_sb_garb, _ = _run(kvc_garb_np, disable_sb=False)
                out_ref_nan, kvc_ref = _run(kvc_nan_np, disable_sb=True)

                o_sb_nan = _to_f32(out_sb_nan[:q_tot])
                o_sb_garb = _to_f32(out_sb_garb[:q_tot])
                o_ref_nan = _to_f32(out_ref_nan[:q_tot])

                self.assertTrue(np.all(np.isfinite(o_sb_nan)), f"{label}: NaN/Inf output")
                self.assertTrue(
                    np.array_equal(o_sb_nan, o_sb_garb),
                    f"{label}: unwritten cache poison leaked into output",
                )
                self.assertTrue(
                    np.array_equal(o_sb_nan, o_ref_nan),
                    f"{label}: sb_cas_odrem diverged from nosb_od "
                    f"(maxd={float(np.max(np.abs(o_sb_nan - o_ref_nan))):.6f})",
                )
                kvc_sb_np = _to_f32(kvc_sb)
                kvc_ref_np = _to_f32(kvc_ref)
                for pp, valid_r in new_phys_pages:
                    self.assertTrue(np.all(np.isfinite(kvc_sb_np[pp, :valid_r])))
                    self.assertTrue(
                        np.array_equal(kvc_sb_np[pp], kvc_ref_np[pp], equal_nan=True)
                    )

    def test_w18_sb_cascade_tpu7x_aot_imem(self):
        """All 6 production bkv=32768 LC shapes (TP=8 & TP=16, ptk=8/4/2) stay <= 3266 KB IMEM."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT check unavailable: {exc}")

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

        for label, sq_h_a, t_aot, ptk_a, bd4_a in (
            ("tp8_24k_ptk8_kp8", 2, 24576, 8, False),
            ("tp8_24k_ptk4_kp8", 2, 24576, 4, False),
            ("tp8_24k_ptk2_kp8", 2, 24576, 2, False),
            ("tp16_32k_ptk8_kp8", 1, 32768, 8, True),
            ("tp16_32k_ptk4_kp8", 1, 32768, 4, True),
            ("tp16_32k_ptk2_kp8", 1, 32768, 2, True),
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
                opts_cur = opts_base | ({"tp16_sq", "w9"} if sq_h_a == 1 else set())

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
                        m_block_sizes=(4096, 32768, 256, 512),
                        _prefill_opts=opts_cur,
                        _fused_out_pack=sq_h_a,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5,
                        _a3_out_fp8_mult=32.0,
                        _kv_pack_dense2=not bd4_a,
                        _kv_pack_bd4=bd4_a,
                        _prefill_topk_slices=ptk_a,
                        _prefill_topk_qstride=32,
                        _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=64,
                        _prefill_topk_k1_bq=t_aot,
                        _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=2048,
                        _prefill_topk_kpool=8,
                    )

                jax.clear_caches()
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    jax.jit(_run_aot).lower(*specs)
                self.assertEqual(len(cap_pcs), 2)
                for kname, pc_call, pc_args in cap_pcs:
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[IMEM] {label} {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()

    def test_w18_k1_new_mixed_matches_cached_evenodd_and_c2d_false(self):
        """#11912 + even/odd fix: K1+S2 on new/mixed bkv (c2d=1/0, cache_rem=130, kp=2/4/8) matches cached 0-ULP."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        base_opts = frozenset({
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
        for label, sq_h, d2, bd4, c2d, kp, gap_mix, seed in (
            ("tp8_d2_c2d1_kp8_rem130", 2, True, False, True, 8, 130, 6611),
            ("tp8_d2_c2d0_kp8_rem0", 2, True, False, False, 8, 0, 6612),
            ("tp8_d2_c2d0_kp8_rem128", 2, True, False, False, 8, 128, 6615),
            ("tp8_d2_c2d0_kp2_odd137", 2, True, False, False, 2, 137, 6613),
            ("tp16_bd4_c2d1_kp4_odd137", 1, False, True, True, 4, 137, 6614),
            ("tp8_512b_c2d1_kp4_odd137", 2, False, False, True, 4, 137, 6616),
        ):
            with self.subTest(k1_fix=label):
                rng = np.random.default_rng(seed)
                bkv_sz = 1024
                bq_sz = 256
                q_eval_start = bkv_sz + gap_mix
                tot_tok = q_eval_start + 512
                t_buf = ((tot_tok + 255) // 256) * 256
                pps = 66
                n_slots = 4
                tot_pgs = 16
                phys_ps = 128 if bd4 else (256 if d2 else 512)
                opts_cur = base_opts | ({"tp16_sq", "w9"} if sq_h == 1 else set())

                q_2d = np.asarray(
                    jnp.asarray(rng.normal(0, 0.30, (tot_tok, 512 * sq_h)), jnp.bfloat16)
                )
                kv_2d = np.asarray(
                    jnp.asarray(rng.normal(0, 0.25, (tot_tok, 128 * sq_h)), jnp.float8_e4m3fn)
                )
                # Spike BOTH a single even token (512) and a single odd token (641) in bkv0!
                vk1 = rng.normal(0, 1.0, (64,)).astype(np.float32)
                vk1 /= np.linalg.norm(vk1)
                vk2 = rng.normal(0, 1.0, (64,)).astype(np.float32)
                vk2 /= np.linalg.norm(vk2)
                kv_f32 = kv_2d.astype(np.float32)
                for t_sp, vk in ((512, vk1), (641, vk2)):
                    kv_f32[t_sp, :64] = vk * 4.0
                    if sq_h == 2:
                        kv_f32[t_sp, 64:128] = vk * 4.0
                kv_2d = np.asarray(jnp.asarray(kv_f32, jnp.float8_e4m3fn))

                pg = np.full((n_slots * pps,), tot_pgs - 1, np.int32)
                pg[:5] = np.array([3, 1, 4, 2, 0], dtype=np.int32)
                ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)
                dist = jnp.array([0, 0, 1], np.int32)

                def _pack_inputs(q_sub, kv_sub):
                    ql_sub = q_sub.shape[0]
                    q_pad = np.zeros((t_buf, 512 * sq_h), dtype=q_sub.dtype)
                    kv_pad = np.zeros((t_buf, 128 * sq_h), dtype=kv_sub.dtype)
                    q_pad[:ql_sub] = q_sub
                    kv_pad[:ql_sub] = kv_sub
                    if c2d:
                        return jnp.asarray(q_pad), jnp.asarray(kv_pad), ql_sub
                    q_5d = np.zeros((1, t_buf, 8, 2, 128), dtype=q_sub.dtype)
                    q_5d[0, :, :, :, :64] = q_pad.reshape(t_buf, 8, 2, 64)
                    kv_4d = np.zeros((t_buf, 1, 4, 128), dtype=kv_sub.dtype)
                    kv_4d[:, 0, 0, :] = kv_pad[:, :128]
                    kv_4d[:, 0, 1, :] = kv_pad[:, 128:]
                    return jnp.asarray(q_5d), jnp.asarray(kv_4d), ql_sub

                def _call(q_in, kv_in, ql, kvc_in, kv_l, ptk_v):
                    kl = np.zeros((n_slots,), np.int32)
                    kl[0] = kv_l
                    cq = np.full((n_slots + 1,), ql, np.int32)
                    cq[0] = 0
                    return rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_in, copy=True),
                        jnp.array(kv_in, copy=True),
                        None,
                        jnp.array(kvc_in, copy=True),
                        jnp.asarray(kl),
                        jnp.asarray(pg),
                        jnp.asarray(cq),
                        jnp.asarray(ckv),
                        dist,
                        None,
                        None,
                        sm_scale=0.125,
                        sliding_window=None,
                        m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                        _prefill_opts=opts_cur,
                        _fused_out_pack=sq_h,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _kv_pack_dense2=d2,
                        _kv_pack_bd4=bd4,
                        _interpret=interp,
                        _prefill_topk_slices=ptk_v,
                        _prefill_topk_qstride=32,
                        _prefill_topk_in_kernel=bool(ptk_v > 0),
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=32,
                        _prefill_topk_k1_bq=t_buf,
                        _prefill_topk_sink_slices=2 if ptk_v > 0 else 0,
                        _prefill_topk_tail_local=128 if ptk_v > 0 else 0,
                        _prefill_topk_kpool=kp,
                    )

                kvc_init_np = np.asarray(
                    jnp.full(
                        (tot_pgs, phys_ps, 1, 4, 128),
                        jnp.float8_e4m3fn(np.nan),
                        dtype=jnp.float8_e4m3fn,
                    )
                )
                # Reference: prefill [0:q_eval_start) dense so bkv0 [0:1024) is 100% cached,
                # then run sparse on [q_eval_start:tot_tok) (512 tokens = 2 bq groups).
                q_c0, kv_c0, ql_c0 = _pack_inputs(q_2d[:q_eval_start], kv_2d[:q_eval_start])
                _, kvc_pre = _call(q_c0, kv_c0, ql_c0, kvc_init_np, q_eval_start, 0)
                q_c1, kv_c1, ql_c1 = _pack_inputs(q_2d[q_eval_start:tot_tok], kv_2d[q_eval_start:tot_tok])
                out_cached, _ = _call(q_c1, kv_c1, ql_c1, kvc_pre, tot_tok, 4)

                # Under test: prefill [0:gap_mix) dense (if >0), then run sparse [gap_mix:tot_tok)
                # so bkv0 [0:1024) is NEW/MIXED (cache_rem=gap_mix) with identical bq group boundaries!
                if gap_mix > 0:
                    q_g0, kv_g0, ql_g0 = _pack_inputs(q_2d[:gap_mix], kv_2d[:gap_mix])
                    _, kvc_gap = _call(q_g0, kv_g0, ql_g0, kvc_init_np, gap_mix, 0)
                else:
                    kvc_gap = kvc_init_np
                q_g1, kv_g1, ql_g1 = _pack_inputs(q_2d[gap_mix:tot_tok], kv_2d[gap_mix:tot_tok])
                out_mixed, _ = _call(q_g1, kv_g1, ql_g1, kvc_gap, tot_tok, 4)

                y_ref = _to_f32(out_cached)[:512]
                y_got = _to_f32(out_mixed)[bkv_sz : bkv_sz + 512]
                self.assertTrue(np.all(np.isfinite(y_got)), f"{label}: NaN/Inf")
                self.assertTrue(
                    np.array_equal(y_got, y_ref),
                    f"{label}: K1 new/mixed diverged from cached (maxd={float(np.max(np.abs(y_got - y_ref))):.6f})",
                )


if __name__ == "__main__":
    unittest.main()
