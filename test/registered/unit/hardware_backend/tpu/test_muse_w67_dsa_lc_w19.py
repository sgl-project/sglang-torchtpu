"""Wave-67 Muse LC Prefill `dsa-lc-w19` unit tests.

Covers `w9-k-pre-dsa-lc-w19`:
1. Wrapper/env wiring:
   - `SGLANG_TPU_RPA_V3_PREFILL_TOPK_GLOBAL_K` defaults to 0 (disabled) and
     forwards `_prefill_topk_global_k` when enabled on `prefix_fast` LC Full.
   - `w9` LC preset keeps `"sb_od"` opt-in (fast statically unrolled
     4->2->1 super-batch cascade, IMEM-guarded for TP=8 ptk=8).
2. Global Cross-`bkv` Top-`K_global` (`_prefill_topk_global_k > 0`):
   - Verified via CPU `InterpretParams(detect_races=True, uninitialized_memory="nan")`
     across shuffled physical pages, NaN/120.0 unwritten-page poison, `TP=8`
     (`kv_pack_dense2`) & `TP=16` (`kv_pack_bd4`), multi-seq mixed lengths
     (`wr_lim > 0` + `wr_lim == 0`), partial-new tail, `ring_covers_all` fallback,
     and concentrated orthogonal-V multi-needle recall (`global_k=8` vs dense).
3. TPU v7 (`tpu7x=2x2x1`) AOT IMEM (`<= 3,266 KB`) across unrolled `sb_od`
   (6 `bkv=32768` production shapes) and `global_k` (8/12/16 across TP=8 & TP=16).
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


def _build_nan_garb_batch(
    sq_h: int,
    bd4: bool,
    seqs: list[tuple[int, int]],
    seed: int,
    pps_override: int,
):
    rng = np.random.default_rng(seed)
    q_tot = sum(ql for ql, _ in seqs)
    max_kv = max(kvl for _, kvl in seqs)
    pps = max(pps_override, (max_kv + 511) // 512 + 2)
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

    base_kvc = rng.normal(0, 0.22, (tot_pgs, phys_ps, 1, 4, 128)).astype(np.float32)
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
            phys_p = int(p_off + perm[full_written_pgs])
            rem_toks = written_toks - full_written_pgs * 512
            row_off = rem_toks // pack_div
            kvc_nan = kvc_nan.at[phys_p, row_off:].set(jnp.float8_e4m3fn(np.nan))
            kvc_garb = kvc_garb.at[phys_p, row_off:].set(jnp.float8_e4m3fn(120.0))
            pg_valid_toks = min(512, kvl - full_written_pgs * 512)
            new_phys_pages.append((phys_p, (pg_valid_toks + pack_div - 1) // pack_div))
        p_off += n_pg
        q_off += ql
        cq[si + 1] = q_off

    return (
        raw_q_np,
        raw_kv_np,
        np.asarray(kvc_nan),
        np.asarray(kvc_garb),
        jnp.asarray(kl),
        jnp.asarray(pg),
        jnp.asarray(cq),
        jnp.asarray(ckv),
        jnp.array([0, 0, len(seqs)], np.int32),
        new_phys_pages,
        q_tot,
    )


class MuseW67DsaLcW19Test(unittest.TestCase):
    """Unit tests for Wave-67 `dsa-lc-w19` unrolled sb_od + Global Top-K."""

    def test_w19_env_defaults_and_wrapper_wiring(self):
        """PREFILL_TOPK_GLOBAL_K defaults to 0 and w9 LC preset enables sb_od unless nosb_od."""
        from sglang_tpu import attention_pallas_rpa_v3 as wrap_mod
        from sglang_tpu.envs import envs

        self.assertEqual(int(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_GLOBAL_K.get()), 0)

        def _invoke_with_cap(*, tp16_sq: bool, w7_opts: str, global_k: int):
            cap = {}

            def _fake_rpa(*args, **kwargs):
                cap.update(kwargs)
                return args[0], args[3]

            sq_h = 1 if tp16_sq else 2
            phys_ps = 128 if tp16_sq else 256
            q_in = jnp.zeros((2048, 512 * sq_h), jnp.bfloat16)
            kv_in = jnp.zeros((2048, 128 * sq_h), jnp.float8_e4m3fn)
            kvc_in = jnp.zeros((1024, phys_ps, 1, 4, 128), jnp.float8_e4m3fn)
            kl_in = jnp.array([262144], jnp.int32)
            pg_in = jnp.zeros((1024,), jnp.int32)
            cq_in = jnp.array([0, 2048], jnp.int32)
            ckv_in = jnp.array([0, 262144], jnp.int32)
            dist_in = jnp.array([0, 0, 1], jnp.int32)

            with (
                envs.SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE.override("m0_ring_fuse"),
                envs.SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS.override(w7_opts),
                envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES.override(8),
                envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES.override(2),
                envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_GLOBAL_K.override(global_k),
            ):
                wrap_mod._invoke_v3_kernel(
                    _fake_rpa,
                    queries=q_in,
                    keys=kv_in,
                    values=None,
                    kv_cache_fused=kvc_in,
                    kv_lens=kl_in,
                    page_indices=pg_in,
                    cu_q_lens=cq_in,
                    cu_kv_lens=ckv_in,
                    distribution=dist_in,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=True,
                    kv_pack_dense2=not tp16_sq,
                    kv_pack_bd4=tp16_sq,
                )
            return cap

        cap_on = _invoke_with_cap(tp16_sq=False, w7_opts="w9,lc_prefill,sb_od", global_k=12)
        self.assertIn("sb_od", cap_on["_prefill_opts"])
        self.assertEqual(cap_on["_prefill_topk_global_k"], 12)

        cap_def = _invoke_with_cap(tp16_sq=True, w7_opts="w9,lc_prefill", global_k=0)
        self.assertNotIn("sb_od", cap_def["_prefill_opts"])
        self.assertNotIn("_prefill_topk_global_k", cap_def)

        cap_no = _invoke_with_cap(tp16_sq=True, w7_opts="w9,lc_prefill,nosb_od", global_k=0)
        self.assertNotIn("sb_od", cap_no["_prefill_opts"])
        self.assertNotIn("_prefill_topk_global_k", cap_no)

    def test_w19_global_topk_interpret_race_and_nan_isolation(self):
        """Global Top-K handles multi-seq, mixed wr_lim, NaN isolation, and needle recall."""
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
            # TP=8 D2 multi-seq mixed (wr_lim=3, wr_lim=2, wr_lim=0) w/ glob_k=8
            ("tp8_d2_multiseq_gk8", 2, False, 256, 2048, 4, 8, 512, [(512, 6912), (256, 4608), (256, 256)], 6701, 66),
            # TP=16 BD4 wr_lim=3 w/ glob_k=12 (> ptk=4)
            ("tp16_bd4_wr3_gk12", 1, True, 256, 2048, 4, 12, 512, [(256, 6656)], 6702, 66),
            # Ring-covered guard (pps=16 -> <=32K ring_covers_all=True): global_k disables cleanly
            ("tp8_d2_ring_guard_gk8", 2, False, 256, 2048, 4, 8, 512, [(256, 4608)], 6703, 16),
        )

        for label, sq_h, bd4, bq_sz, bkv_sz, ptk, gk, tl, seqs, seed, pps_ov in cases:
            with self.subTest(case=label):
                (
                    raw_q_np,
                    raw_kv_np,
                    kvc_nan_np,
                    kvc_garb_np,
                    kl_j,
                    pg_j,
                    cq_j,
                    ckv_j,
                    dist_j,
                    new_phys_pages,
                    q_tot,
                ) = _build_nan_garb_batch(sq_h, bd4, seqs, seed, pps_ov)
                opts_cur = base_opts | ({"tp16_sq", "w9"} if sq_h == 1 else set())

                def _run(kvc_in, gk_val: int):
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
                        _prefill_opts=opts_cur,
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
                        _prefill_topk_global_k=gk_val,
                    )

                jax.clear_caches()
                out_gk_nan, kvc_gk = _run(kvc_nan_np, gk)
                out_gk_garb, _ = _run(kvc_garb_np, gk)
                o_nan = _to_f32(out_gk_nan[:q_tot])
                o_garb = _to_f32(out_gk_garb[:q_tot])
                self.assertTrue(np.all(np.isfinite(o_nan)), f"{label}: non-finite output")
                self.assertTrue(
                    np.array_equal(o_nan, o_garb),
                    f"{label}: unwritten cache poison leaked under global_k={gk}",
                )
                kvc_gk_np = _to_f32(kvc_gk)
                for pp, valid_r in new_phys_pages:
                    self.assertTrue(np.all(np.isfinite(kvc_gk_np[pp, :valid_r])))

                if pps_ov == 16:
                    # Ring-covered guard: global_k must produce identical 0-ULP output to gk=0.
                    out_ref, _ = _run(kvc_nan_np, 0)
                    self.assertTrue(np.array_equal(o_nan, _to_f32(out_ref[:q_tot])))

        # Concentrated orthogonal-V needle test under InterpretParams:
        # 5 needles clustered in bkv=1 + 1 needle in bkv=2 (bkv_sz=4096, wr_lim=3, ptk=2 vs gk=8 vs dense).
        rng = np.random.default_rng(6709)
        bkv_sz_n, bq_sz_n = 4096, 256
        seqs_n = [(256, 12544)]
        (
            raw_q_np,
            raw_kv_np,
            kvc_np,
            _,
            kl_j,
            pg_j,
            cq_j,
            ckv_j,
            dist_j,
            _,
            q_tot_n,
        ) = _build_nan_garb_batch(2, False, seqs_n, 6709, 66)
        sig = rng.normal(0.0, 1.0, (2, 64)).astype(np.float32)
        sig /= np.linalg.norm(sig, axis=-1, keepdims=True)
        q_f = _to_f32(jnp.asarray(raw_q_np)).reshape(q_tot_n, 16, 64).copy()
        for h in range(2):
            q_f[:, h * 8 : (h + 1) * 8, :] = 10.0 * sig[h] + rng.normal(0.0, 0.05, (q_tot_n, 8, 64))
        q_needle = np.asarray(jnp.asarray(q_f.reshape(q_tot_n, 1024), jnp.bfloat16))
        pg_np = np.asarray(pg_j)
        kvc_u8 = kvc_np.view(np.uint8).copy()
        # Plant 4 distinct-slice needles in bkv=1 (tokens 4096..8191) and 1 in bkv=2 (token 8292)
        needle_toks = [4096 + 40, 4096 + 300, 4096 + 700, 4096 + 1100, 8192 + 100]
        k_vec = np.concatenate([10.0 * sig[0], 10.0 * sig[1]])
        k_bytes = np.asarray(jnp.asarray(k_vec, jnp.float8_e4m3fn).view(jnp.uint8))
        for ni, pos in enumerate(needle_toks):
            phys_p = int(pg_np[pos // 512])
            row = (pos % 512) // 2
            is_od = pos & 1
            v_vec = np.zeros(128, np.float32)
            v_vec[(ni * 8) : (ni * 8 + 8)] = 2.0
            v_vec[64 + (ni * 8) : 64 + (ni * 8 + 8)] = 2.0
            v_bytes = np.asarray(jnp.asarray(v_vec, jnp.float8_e4m3fn).view(jnp.uint8))
            kvc_u8[phys_p, row, 0, 2 * is_od, :] = k_bytes
            kvc_u8[phys_p, row, 0, 2 * is_od + 1, :] = v_bytes
        kvc_needle = kvc_u8.view(kvc_np.dtype)

        def _eval_n(ptk_v: int, gk_v: int):
            return _to_f32(
                rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_needle, copy=True),
                    jnp.array(raw_kv_np, copy=True),
                    None,
                    jnp.array(kvc_needle, copy=True),
                    kl_j,
                    pg_j,
                    cq_j,
                    ckv_j,
                    dist_j,
                    None,
                    None,
                    sm_scale=0.125,
                    sliding_window=None,
                    m_block_sizes=(bq_sz_n, bkv_sz_n, 256, 512),
                    _prefill_opts=base_opts,
                    _fused_out_pack=2,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=True,
                    _kv_pack_bd4=False,
                    _interpret=interp,
                    _prefill_topk_slices=ptk_v,
                    _prefill_topk_qstride=32,
                    _prefill_topk_in_kernel=True,
                    _prefill_topk_gqa_batch=8,
                    _prefill_topk_k_pair=32,
                    _prefill_topk_k1_bq=q_tot_n,
                    _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=512,
                    _prefill_topk_kpool=(4 if ptk_v > 0 else 1),
                    _prefill_topk_global_k=gk_v,
                )[0][:q_tot_n]
            )

        jax.clear_caches()
        y_dense = _eval_n(0, 0)
        y_ptk2 = _eval_n(2, 0)
        y_gk8 = _eval_n(4, 8)
        cos_ptk2 = float(
            np.dot(y_dense.ravel(), y_ptk2.ravel())
            / (np.linalg.norm(y_dense) * np.linalg.norm(y_ptk2) + 1e-12)
        )
        cos_gk8 = float(
            np.dot(y_dense.ravel(), y_gk8.ravel())
            / (np.linalg.norm(y_dense) * np.linalg.norm(y_gk8) + 1e-12)
        )
        self.assertGreater(cos_gk8, 0.999)
        self.assertGreater(cos_gk8, cos_ptk2 + 0.05)
        jax.clear_caches()

    def test_w19_sb_od_chunked_tail_local_and_odd_wr_lim_interpret_parity(self):
        """Chunked tl>0 (wr_lim=1, sb2_lim=0) and odd wr_lim=3 (sb2_lim=2) match nosb_od."""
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
            ("tp8_tl1k_wr1", 2, (512, 8704), 1024, 31),
            ("tp8_tl1k_wr3", 2, (512, 14848), 1024, 37),
            ("tp16_bd4_tl1k_wr1", 1, (512, 8704), 1024, 41),
            ("tp16_bd4_tl1k_wr3", 1, (512, 14848), 1024, 43),
        )
        for lbl, sq_h, seq_pair, tl_v, seed in cases:
            with self.subTest(case=lbl):
                q, kv, kvc_nan, _, kl, pg, cq, ckv, dist, _, q_tot = _build_nan_garb_batch(
                    sq_h=sq_h,
                    bd4=(sq_h == 1),
                    seqs=[seq_pair],
                    seed=seed,
                    pps_override=32,
                )
                opts_no = base_opts | ({"tp16_sq", "w9"} if sq_h == 1 else set())
                opts_sb = opts_no | {"sb_od"}

                def _run(opts_v, gk_v=0):
                    return rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, jnp.asarray(kvc_nan), kl, pg, cq, ckv, dist, None, None,
                        sm_scale=0.125,
                        m_block_sizes=(512, 4096, 256, 512),
                        _prefill_opts=opts_v,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _prepared_inputs=True,
                        _kv_pack_dense2=(sq_h == 2),
                        _kv_pack_bd4=(sq_h == 1),
                        _prefill_topk_slices=4,
                        _prefill_topk_qstride=32,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=64,
                        _prefill_topk_k1_bq=512,
                        _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=tl_v,
                        _prefill_topk_kpool=8,
                        _prefill_topk_global_k=gk_v,
                        _interpret=interp,
                    )

                out_no, kvc_no = _run(opts_no, 0)
                out_sb, kvc_sb = _run(opts_sb, 0)
                y_no = np.asarray(out_no[:q_tot], dtype=np.float32)
                y_sb = np.asarray(out_sb[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(y_sb)))
                maxd = float(np.max(np.abs(y_no - y_sb)))
                self.assertEqual(maxd, 0.0, f"{lbl} maxd={maxd}")
                self.assertTrue(
                    np.array_equal(
                        np.asarray(kvc_no, dtype=np.uint8),
                        np.asarray(kvc_sb, dtype=np.uint8),
                    )
                )
                out_gk, kvc_gk = _run(opts_sb, 4)
                y_gk = np.asarray(out_gk[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(y_gk)))
                self.assertTrue(
                    np.array_equal(
                        np.asarray(kvc_no, dtype=np.uint8),
                        np.asarray(kvc_gk, dtype=np.uint8),
                    )
                )
                if "wr1" in lbl:
                    self.assertEqual(float(np.max(np.abs(y_no - y_gk))), 0.0)
                jax.clear_caches()

    def test_w19_unrolled_sb_and_global_topk_tpu7x_aot_imem(self):
        """All 6 unrolled sb_od shapes and global_k=8/12/16 fit TPU7x <= 3266 KB IMEM."""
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
            "sb_od",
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

        aot_cases = (
            ("tp8_24k_ptk8_sb", 2, 24576, 8, False, 0),
            ("tp8_24k_ptk4_sb", 2, 24576, 4, False, 0),
            ("tp8_24k_ptk2_sb", 2, 24576, 2, False, 0),
            ("tp16_32k_ptk8_sb", 1, 32768, 8, True, 0),
            ("tp16_32k_ptk4_sb", 1, 32768, 4, True, 0),
            ("tp16_32k_ptk2_sb", 1, 32768, 2, True, 0),
            ("tp8_24k_ptk8_gk8", 2, 24576, 8, False, 8),
            ("tp8_24k_ptk8_gk12", 2, 24576, 8, False, 12),
            ("tp8_24k_ptk8_gk16", 2, 24576, 8, False, 16),
            ("tp16_32k_ptk8_gk12", 1, 32768, 8, True, 12),
            ("tp16_32k_ptk4_gk16", 1, 32768, 4, True, 16),
        )
        for label, sq_h_a, t_aot, ptk_a, bd4_a, gk_a in aot_cases:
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
                        _prefill_topk_global_k=gk_a,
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

    def test_w20_global_topk_28_32_interpret(self):
        """Race-checked CPU Interpret for gk=28,32 across TP=8 D2, TP=16 BD4, and bkv capacity guard."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            detect_races=True,
            uninitialized_memory="nan",
        )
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
            # (label, sq_h, bd4, bkv_sz, n_bkv_pref, pps_min, gk, expect_enabled, seed)
            ("tp8_bkv16k_gk32", 2, False, 16384, 1, 66, 32, True, 7001),
            ("tp16_bkv16k_gk32_wr2", 1, True, 16384, 2, 66, 32, True, 7002),
            ("tp16_bkv8k_gk28_wr2", 1, True, 8192, 2, 66, 28, True, 7003),
            ("tp8_bkv8k_gk32_cap_fallback", 2, False, 8192, 1, 66, 32, False, 7004),
            ("tp16_bkv8k_gk28_ring2_fallback", 1, True, 8192, 1, 32, 28, False, 7005),
        )
        orig_pc = rpa_v3_mod.pl.pallas_call

        for label, sq_h, bd4, bkv_sz, n_bkv_pref, pps_min, gk, expect_en, seed in cases:
            with self.subTest(case=label):
                bq_sz = 256
                kv_len = n_bkv_pref * bkv_sz + bq_sz
                pps_ov = max(pps_min, (kv_len + 511) // 512 + 2)
                (
                    raw_q_np,
                    raw_kv_np,
                    kvc_nan_np,
                    kvc_garb_np,
                    kl_j,
                    pg_j,
                    cq_j,
                    ckv_j,
                    dist_j,
                    new_phys_pages,
                    q_tot,
                ) = _build_nan_garb_batch(sq_h, bd4, [(bq_sz, kv_len)], seed, pps_ov)
                opts = base_opts | ({"tp16_sq", "w9"} if bd4 else set())
                seen_names: list[str] = []

                def _spy(fn, *a, **kw):
                    seen_names.append(str(kw.get("name", "")))
                    return orig_pc(fn, *a, **kw)

                def _run(kvc_in_np, gk_val: int):
                    seen_names.clear()
                    with patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_spy):
                        return rpa_v3_mod.ragged_paged_attention(
                            jnp.array(raw_q_np, copy=True),
                            jnp.array(raw_kv_np, copy=True),
                            None,
                            jnp.array(kvc_in_np, copy=True),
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
                            _prefill_opts=opts,
                            _fused_out_pack=sq_h,
                            _prepared_inputs=True,
                            _skip_decode=True,
                            _a3_out_layout=True,
                            _kv_pack_dense2=not bd4,
                            _kv_pack_bd4=bd4,
                            _interpret=interp,
                            _prefill_topk_slices=8,
                            _prefill_topk_qstride=2,
                            _prefill_topk_in_kernel=True,
                            _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=16 if bd4 else 32,
                            _prefill_topk_k1_bq=q_tot,
                            _prefill_topk_sink_slices=2,
                            _prefill_topk_tail_local=0,
                            _prefill_topk_kpool=4,
                            _prefill_topk_global_k=gk_val,
                        )

                jax.clear_caches()
                out_nan, kvc_out = _run(kvc_nan_np, gk)
                has_gk_tag = any(f"_gk{gk}" in nm for nm in seen_names)
                self.assertEqual(
                    has_gk_tag,
                    expect_en,
                    f"{label}: expected _gk{gk} enabled={expect_en}, names={seen_names}",
                )
                out_garb, _ = _run(kvc_garb_np, gk)
                o_nan = _to_f32(out_nan[:q_tot])
                o_garb = _to_f32(out_garb[:q_tot])
                self.assertTrue(np.all(np.isfinite(o_nan)), f"{label}: non-finite output")
                self.assertTrue(
                    np.array_equal(o_nan, o_garb),
                    f"{label}: unwritten cache poison leaked under gk={gk}",
                )
                kvc_np_out = _to_f32(kvc_out)
                for pp, valid_r in new_phys_pages:
                    self.assertTrue(np.all(np.isfinite(kvc_np_out[pp, :valid_r])))
                if not expect_en:
                    out_ref, _ = _run(kvc_nan_np, 0)
                    self.assertTrue(np.array_equal(o_nan, _to_f32(out_ref[:q_tot])))
        jax.clear_caches()

    def test_w20_global_topk_28_32_tpu7x_aot_imem(self):
        """Production bkv=16K/32K gk=28,32 kernels emit _gk28/_gk32 and fit TPU7x <= 3266 KB IMEM."""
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

        aot_cases = (
            ("tp8_24k_bkv16k_ptk8_gk28", 2, 24576, 16384, 8, False, 28),
            ("tp8_24k_bkv16k_ptk8_gk32", 2, 24576, 16384, 8, False, 32),
            ("tp8_24k_bkv32k_ptk8_gk32", 2, 24576, 32768, 8, False, 32),
            ("tp16_32k_bkv16k_ptk8_gk28", 1, 32768, 16384, 8, True, 28),
            ("tp16_32k_bkv16k_ptk8_gk32", 1, 32768, 16384, 8, True, 32),
            ("tp16_32k_bkv32k_ptk8_gk32", 1, 32768, 32768, 8, True, 32),
        )
        for label, sq_h_a, t_aot, bkv_a, ptk_a, bd4_a, gk_a in aot_cases:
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
                        _prefill_topk_slices=ptk_a,
                        _prefill_topk_qstride=32,
                        _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=16 if bd4_a else 32,
                        _prefill_topk_k1_bq=t_aot,
                        _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=2048,
                        _prefill_topk_kpool=4,
                        _prefill_topk_global_k=gk_a,
                    )

                jax.clear_caches()
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    jax.jit(_run_aot).lower(*specs)
                self.assertEqual(len(cap_pcs), 2)
                self.assertTrue(
                    any(f"_gk{gk_a}" in kn for kn, _, _ in cap_pcs),
                    f"{label}: missing _gk{gk_a} in {[kn for kn, _, _ in cap_pcs]}",
                )
                for kname, pc_call, pc_args in cap_pcs:
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[IMEM] {label} {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()


if __name__ == "__main__":
    unittest.main()
