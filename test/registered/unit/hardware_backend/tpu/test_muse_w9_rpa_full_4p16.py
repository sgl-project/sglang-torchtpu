import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
from jax import lax
from jax.experimental.pallas import tpu as pltpu
from jax.experimental import topologies
from jax.sharding import SingleDeviceSharding
import jax.numpy as jnp
import numpy as np

from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap
from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod


class TestMuseW9RpaFull4p16(unittest.TestCase):
    """Verify W9=0 TP=16 <=32K Full-Attn 4p16 routing, 0-ULP parity, and AOT IMEM."""

    def test_w9_off_tp16_full_4p16_scoping_and_kill_switches(self):
        def _cap(q_tok, qh, pps, *, sw=None, w9="0", w7_opts="", d2=False, bd4=True):
            captured = {}

            def _fake(*args, **kwargs):
                captured.update(kwargs)
                return ("o", "c")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": w9,
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap._invoke_v3_kernel(
                    _fake,
                    queries=SimpleNamespace(ndim=5, shape=(1, q_tok, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(q_tok, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(
                        shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"
                    ),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-1 if bd4 else -2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        # TP=16 W9=0 <=32K dense Full-Attn tiers: <=8K->4p12, <=16K->4p16, <=32K->4p24
        opts_8k = _cap(8192, 4, 16)["_prefill_opts"]
        self.assertIn("nomk_full_4p12", opts_8k)
        self.assertNotIn("nomk_full_4p16", opts_8k)
        self.assertNotIn("nomk_full_4p24", opts_8k)

        opts_16k = _cap(8192, 4, 32)["_prefill_opts"]
        self.assertIn("nomk_full_4p16", opts_16k)
        self.assertNotIn("nomk_full_4p12", opts_16k)
        self.assertNotIn("nomk_full_4p24", opts_16k)

        for pps_long in (48, 64):
            opts_s = _cap(8192, 4, pps_long)["_prefill_opts"]
            self.assertIn("nomk_full_4p24", opts_s)
            self.assertNotIn("nomk_full_4p16", opts_s)
            self.assertNotIn("nomk_full_4p12", opts_s)

        # TP=8, SWA, >32K LC, W9=1 stay OFF for 4p12, 4p16, and 4p24
        for kw_off in (
            dict(d2=True, bd4=False),
            dict(sw=2048),
            dict(pps=128),
            dict(w9="1"),
        ):
            pps_i = kw_off.pop("pps", 16)
            opts_off = _cap(8192, 4 if "d2" not in kw_off else 8, pps_i, **kw_off)["_prefill_opts"]
            self.assertNotIn("nomk_full_4p24", opts_off)
            self.assertNotIn("nomk_full_4p16", opts_off)
            self.assertNotIn("nomk_full_4p12", opts_off)
        for tok in ("nonomk_full_4p24", "nofull_nomk_4p24", "nomk_full_4p16"):
            opts_fb = _cap(8192, 4, 64, w7_opts=tok)["_prefill_opts"]
            self.assertNotIn("nomk_full_4p24", opts_fb)
            self.assertIn("nomk_full_4p16", opts_fb)
        for tok in ("nonomk_full_4p12", "nofull_nomk_4p12"):
            opts_fb12 = _cap(8192, 4, 16, w7_opts=tok)["_prefill_opts"]
            self.assertNotIn("nomk_full_4p12", opts_fb12)
            self.assertIn("nomk_full_4p16", opts_fb12)
        with patch.object(rpa_wrap, "_ENABLE_W9_OFF_TP16_FULL_4P12", False):
            self.assertIn("nomk_full_4p16", _cap(8192, 4, 16)["_prefill_opts"])
        with patch.object(rpa_wrap, "_ENABLE_W9_OFF_TP16_FULL_4P24", False):
            opts_k24 = _cap(8192, 4, 64)["_prefill_opts"]
            self.assertNotIn("nomk_full_4p24", opts_k24)
            self.assertIn("nomk_full_4p16", opts_k24)
            for tok in ("nonomk_full_4p16", "nofull_nomk_4p16"):
                self.assertNotIn("nomk_full_4p16", _cap(8192, 4, 32, w7_opts=tok)["_prefill_opts"])
            with patch.object(rpa_wrap, "_ENABLE_W9_OFF_TP16_FULL_4P16", False):
                self.assertNotIn("nomk_full_4p16", _cap(8192, 4, 32)["_prefill_opts"])
                self.assertIn("nomk_full_4p12", _cap(8192, 4, 32)["_prefill_opts"])
                with patch.object(rpa_wrap, "_ENABLE_W9_OFF_TP16_FULL_4P12", False):
                    self.assertNotIn("nomk_full_4p12", _cap(8192, 4, 32)["_prefill_opts"])

    def test_w9_off_tp16_full_4p16_interpret_0ulp_and_aot(self):
        rng = np.random.default_rng(28834)
        page_sz = 512
        phys_pg = 64
        max_q = 4608
        q_np = rng.normal(0.0, 0.5, (max_q, 512)).astype(np.float16)
        kv_np = rng.normal(0.0, 0.2, (max_q, 128)).astype(np.float16)
        kc_np = rng.normal(0.0, 0.2, (phys_pg, 128, 1, 4, 128)).astype(np.float16)

        base_opts = (
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "bkv_full_unroll",
            "tp16_sq",
        )
        opts_4p12 = (*base_opts, "nomk_full_4p12")
        opts_4p16 = (*base_opts, "nomk_full_4p16")
        opts_4p24 = (*base_opts, "nomk_full_4p24")
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        for seqs, norm_eps, label in (
            ([(2560, 512)], None, "tp16_aligned_2k"),
            ([(2048, 256), (2560, 257)], None, "tp16_unalign_2seq"),
            ([(512, 257)], None, "tp16_r255_tail1"),
            ([(128, 128)], None, "tp16_short_q128"),
            ([(512, 512)], 1e-6, "tp16_a3_norm"),
            ([(6912, 257)], None, "tp16_gt24s_27"),
        ):
            total_q = sum(ql for _, ql in seqs)
            pad_q = max(512, ((total_q + 31) // 32) * 32)
            q_a = jnp.asarray(q_np[:pad_q], jnp.bfloat16)
            q_b = jnp.asarray(q_np[:pad_q], jnp.bfloat16)
            q_c = jnp.asarray(q_np[:pad_q], jnp.bfloat16)
            q_d = jnp.asarray(q_np[:pad_q], jnp.bfloat16)
            kv_a = jnp.asarray(kv_np[:pad_q], jnp.float8_e4m3fn)
            kv_b = jnp.asarray(kv_np[:pad_q], jnp.float8_e4m3fn)
            kv_c = jnp.asarray(kv_np[:pad_q], jnp.float8_e4m3fn)
            kv_d = jnp.asarray(kv_np[:pad_q], jnp.float8_e4m3fn)
            kc_a = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_c = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_d = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            pps_i = (max(kl for kl, _ in seqs) + page_sz - 1) // page_sz
            kl_i = jnp.array([kl for kl, _ in seqs], dtype=jnp.int32)
            pi_i = jnp.arange(len(seqs) * pps_i, dtype=jnp.int32) % phys_pg
            cq_vals = [0]
            for _, ql in seqs:
                cq_vals.append(cq_vals[-1] + ql)
            cq_i = jnp.array(cq_vals, dtype=jnp.int32)
            ckv_i = jnp.array(
                [i * pps_i * page_sz for i in range(len(seqs) + 1)], dtype=jnp.int32
            )
            dist = jnp.array([0, 0, len(seqs)], dtype=jnp.int32)
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                o_old, _ = rpa_v3_mod.ragged_paged_attention(
                    q_a, kv_a, None, kc_a, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=base_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=norm_eps,
                    _a3_out_fp8_mult=None, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp,
                )
                o_12, _ = rpa_v3_mod.ragged_paged_attention(
                    q_d, kv_d, None, kc_d, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts_4p12,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=norm_eps,
                    _a3_out_fp8_mult=None, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp,
                )
                o_16, _ = rpa_v3_mod.ragged_paged_attention(
                    q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts_4p16,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=norm_eps,
                    _a3_out_fp8_mult=None, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp,
                )
                o_24, _ = rpa_v3_mod.ragged_paged_attention(
                    q_c, kv_c, None, kc_c, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts_4p24,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=norm_eps,
                    _a3_out_fp8_mult=None, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp,
                )
            u_old = np.asarray(lax.bitcast_convert_type(o_old[:total_q], jnp.uint16))
            u_12 = np.asarray(lax.bitcast_convert_type(o_12[:total_q], jnp.uint16))
            u_16 = np.asarray(lax.bitcast_convert_type(o_16[:total_q], jnp.uint16))
            u_24 = np.asarray(lax.bitcast_convert_type(o_24[:total_q], jnp.uint16))
            self.assertEqual(
                int(np.count_nonzero(u_old != u_12)), 0, f"{label} 4p12 broke 0-ULP"
            )
            self.assertEqual(
                int(np.count_nonzero(u_old != u_16)), 0, f"{label} 4p16 broke 0-ULP"
            )
            self.assertEqual(
                int(np.count_nonzero(u_old != u_24)), 0, f"{label} 4p24 broke 0-ULP"
            )

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        for is_5d, opt_set, bkv_sz, cap_kb, tag in (
            (False, opts_4p12, 4096, 1800.0, "4p12_2d_b4k"),
            (False, opts_4p16, 2048, 2100.0, "4p16_2d_b2k"),
            (False, opts_4p24, 4096, 3100.0, "4p24_2d_b4k"),
            (True, opts_4p24, 4096, 3100.0, "4p24_5d_b4k"),
        ):
            q_sh = (1, 1024, 4, 2, 128) if is_5d else (1024, 512)
            kv_sh = (1024, 1, 4, 128) if is_5d else (1024, 128)
            avals = (
                jax.ShapeDtypeStruct(q_sh, jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct(kv_sh, jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((512, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            )
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                comp = jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d, o=opt_set, bkv=bkv_sz: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, bkv, 256, 512), _prefill_opts=o,
                        _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=False, _kv_pack_bd4=True,
                    ),
                    donate_argnums=(2,),
                ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                self.assertLessEqual(imem_kb, cap_kb, f"{tag} IMEM {imem_kb:.1f}KB > {cap_kb}KB")


if __name__ == "__main__":
    unittest.main()
