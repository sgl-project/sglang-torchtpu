"""Wave-64 Muse LC Prefill `dsa-lc-w14` unit tests.

Covers `w9-k-pre-dsa-lc-w14`:
1. `SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER` EnvStr parsing/validation (`0` or
   multiples of `4`), `_with_topk_slices`, `_invoke_v3_kernel` `topk_slices_override`,
   and `SWAKVPool.layers_mapping` dispatch in `_layer_topk_slices`.
2. Option A1 P0 unwritten-KV clamp (`written_bkv_end = kv_q_gap // bkv_sz`):
   CPU `InterpretParams(detect_races=True, uninitialized_memory="nan")` proving
   that inside `q_len > bkv_sz` chunks (`Chunk 0` `kv_q_gap=0` and `Chunk 2`
   `kv_q_gap=2048`), poisoning unwritten `kv_cache` slots with `NaN` / sentinels
   produces ZERO NaNs, matches dense `ptk=0` cleanly on `Chunk 0`, and yields
   bit-identical results independent of unwritten `kv_cache` contents.
3. TPU v7 (`tpu7x=2x2x1`) AOT IMEM (`<= 3266 KB`) for `c24k` (`q_len=24576 > bkv_sz=8192`).
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


def _fp8_f16_bits(arr: jnp.ndarray) -> np.ndarray:
    """Decode `bfloat16`/`float32` array outputs cleanly to numpy float32."""
    return np.asarray(arr.astype(jnp.float32))


class MuseW64DsaLcW14Test(unittest.TestCase):
    """Unit tests for Wave-64 `dsa-lc-w14` features."""

    def test_w14_topk_per_layer_env_and_dispatch(self):
        """PREFILL_TOPK_PER_LAYER validates % 4 and dispatches Full layers only."""
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3

        with patch.dict(
            os.environ, {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER": ""}, clear=False
        ):
            self.assertEqual(attn_v3._parse_prefill_topk_per_layer(), ())

        with patch.dict(
            os.environ,
            {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER": "4,4,16,0,8"},
            clear=False,
        ):
            self.assertEqual(attn_v3._parse_prefill_topk_per_layer(), (4, 4, 16, 0, 8))

        with patch.dict(
            os.environ,
            {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER": "4,6,4"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                attn_v3._parse_prefill_topk_per_layer()

        # Verify _layer_topk_slices with hybrid SWAKVPool.layers_mapping.
        dummy_backend = attn_v3.TpuPallasRpaV3AttnBackend.__new__(
            attn_v3.TpuPallasRpaV3AttnBackend
        )
        dummy_backend._prefill_topk_per_layer = (4, 16, 8)
        dummy_backend.token_to_kv_pool = type(
            "_Pool",
            (),
            {
                "layers_mapping": {
                    0: (0, True),   # SWA
                    1: (0, False),  # Full 0 -> 4
                    2: (1, True),   # SWA
                    3: (1, False),  # Full 1 -> 16
                    4: (2, False),  # Full 2 -> 8
                    5: (3, False),  # Full 3 (out of sched) -> None
                }
            },
        )()
        for lid, expected in ((0, None), (1, 4), (2, None), (3, 16), (4, 8), (5, None)):
            layer = type("_Layer", (), {"layer_id": lid})()
            self.assertEqual(dummy_backend._layer_topk_slices(layer), expected)

        # Verify _invoke_v3_kernel topk_slices_override takes precedence over global env.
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
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bkv8192",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "32",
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
                topk_slices_override=4,
            )
            self.assertEqual(cap["_prefill_topk_slices"], 4)

    def test_w14_unwritten_kv_cache_clamp_interpret_and_aot(self):
        """Option A1 clamps K1/S2 sparse prefix to written kv_cache (q_len > bkv_sz)."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(6414)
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
        pps = 16
        n_slots = 4
        tot_pgs = n_slots * pps
        # seq0: Chunk 2 (kv_q_gap=2048, q_len=2048, kv_len=4096) -> bkv 0,1 written; 2,3 unwritten
        # seq1: Chunk 0 (kv_q_gap=0, q_len=1536, kv_len=1536)    -> bkv 0,1 unwritten
        seqs = [(2048, 4096), (1536, 1536)]
        q_tot = sum(ql for ql, _ in seqs)
        raw_q_np = np.asarray(jnp.asarray(rng.normal(0, 0.35, (q_tot, 512 * sq_h)), jnp.bfloat16))
        raw_kv_np = np.asarray(jnp.asarray(rng.normal(0, 0.30, (q_tot, 128 * sq_h)), jnp.float8_e4m3fn))

        kl = np.zeros((n_slots,), np.int32)
        pg = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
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

        # Build two caches identical on written prefix pages (seq0 bkv 0..1 = pages 0..3),
        # but different poison values (NaN vs finite garbage) on ALL unwritten intra-chunk
        # pages (seq0 pages 4..7, seq1 pages 8..10).
        base_kvc = rng.normal(0, 0.25, (tot_pgs + 2, 256, 1, 4, 128)).astype(np.float32)
        kvc_nan_np = np.asarray(jnp.asarray(base_kvc, jnp.float8_e4m3fn).at[4:].set(jnp.float8_e4m3fn(np.nan)))
        kvc_garb_np = np.asarray(jnp.asarray(base_kvc, jnp.float8_e4m3fn).at[4:].set(jnp.float8_e4m3fn(120.0)))

        kl_j, pg_j, cq_j, ckv_j = (
            jnp.asarray(kl),
            jnp.asarray(pg),
            jnp.asarray(cq),
            jnp.asarray(ckv),
        )
        dist_j = jnp.array([0, 0, len(seqs)], np.int32)

        def _run(kvc_np_in, ptk, sk):
            # Pass fresh buffers because ragged_paged_attention donates (q, k, v, kv_cache).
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
                _prefill_topk_slices=ptk,
                _prefill_topk_qstride=16,
                _prefill_topk_in_kernel=True,
                _prefill_topk_gqa_batch=8,
                _prefill_topk_k_pair=8,
                _prefill_topk_k1_bq=1024,
                _prefill_topk_sink_slices=sk,
                _prefill_topk_tail_local=512,
            )

        out_dense, _ = _run(kvc_nan_np, 0, 0)
        dense_seq1 = _fp8_f16_bits(out_dense[2048:q_tot])
        self.assertTrue(np.all(np.isfinite(_fp8_f16_bits(out_dense[:q_tot]))))

        for sk in (0, 2):
            with self.subTest(written_bkv_clamp_sk=sk):
                out_nan, kvc_upd_nan = _run(kvc_nan_np, 4, sk)
                out_garb, _ = _run(kvc_garb_np, 4, sk)
                o_nan_np = _fp8_f16_bits(out_nan[:q_tot])
                o_garb_np = _fp8_f16_bits(out_garb[:q_tot])
                self.assertTrue(np.all(np.isfinite(o_nan_np)), f"NaN/Inf found for sk={sk}")
                # Unwritten kv_cache slots must never influence K1 or S2 output!
                self.assertTrue(
                    np.array_equal(o_nan_np, o_garb_np),
                    f"Output depended on unwritten kv_cache for sk={sk}: max_diff={np.max(np.abs(o_nan_np - o_garb_np))}",
                )
                # Chunk 0 (seq1, written_bkv_end=0) must match dense ptk=0 identically!
                np.testing.assert_allclose(o_nan_np[2048:q_tot], dense_seq1, atol=0.0, rtol=0.0)
                # New KV written to pages 4..10 must be free of NaN.
                self.assertTrue(np.all(np.isfinite(_fp8_f16_bits(kvc_upd_nan[:11]))))

        # TPU7x 2x2x1 AOT IMEM check for c24k (q_len=24576 > bkv_sz=8192)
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

        def _cap_w14(fn, *args, **kwargs):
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
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_w14),
            tpu_info_for_cpu_export(),
            self.subTest(aot="tp8_c24k_sk2_ptk4_tl4k"),
        ):
            pps_aot = 544
            n_s_aot = 64
            t_aot = 24576
            specs = [
                jax.ShapeDtypeStruct((t_aot, 1024), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((t_aot, 256), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((2048, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((n_s_aot,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((n_s_aot * pps_aot,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((n_s_aot + 1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((n_s_aot + 1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            ]
            cap_pcs.clear()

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
                    m_block_sizes=(4096, 8192, 256, 512),
                    _prefill_opts=opts_i,
                    _fused_out_pack=2,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5,
                    _a3_out_fp8_mult=32.0,
                    _kv_pack_dense2=True,
                    _kv_pack_bd4=False,
                    _prefill_topk_slices=4,
                    _prefill_topk_qstride=32,
                    _prefill_topk_in_kernel=True,
                    _prefill_topk_gqa_batch=8,
                    _prefill_topk_k_pair=16,
                    _prefill_topk_k1_bq=24576,
                    _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=4096,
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
                self.assertLess(
                    code_bytes,
                    3266 * 1024,
                    f"{kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3266 KB",
                )
