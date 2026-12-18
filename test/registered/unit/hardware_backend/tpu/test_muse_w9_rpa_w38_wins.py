"""Tests for W9=0 TP=16 W38 wins: SWA-2048 sw_short_v2 + s2 + >8K bkv1024 and Full-Attn 4p12/16/24."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
from jax import lax
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import SingleDeviceSharding
import jax.numpy as jnp
import numpy as np

from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod


def _capture_opts(
    q_tok: int,
    qh: int,
    pps: int,
    *,
    sw: int | None = 2048,
    d2: bool = False,
    bd4: bool = True,
    w9: str = "0",
    w7_opts: str = "sw_w8,nosw_unalign_fuse,nosw_tail_clamp",
) -> dict:
    captured: dict = {}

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
        rpa_wrap_mod._invoke_v3_kernel(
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
            a3_out_layout=-2,
            kv_pack_dense2=d2,
            kv_pack_bd4=bd4,
        )
    return captured


class TestMuseW9RpaW38Wins(unittest.TestCase):
    def test_swa_w9_off_scoping_and_kill_switches(self):
        # <=8K SWA (pps=16 -> 8192): sw_short_v2 ON, mixed_s3 OFF (s2), bkv=2048
        c_8k = _capture_opts(4096, 4, 16)
        self.assertEqual(c_8k["m_block_sizes"], (256, 2048, 256, 512))
        self.assertIn("nomk_sw10", c_8k["_prefill_opts"])
        self.assertIn("sw_short_v2", c_8k["_prefill_opts"])
        self.assertNotIn("mixed_s3", c_8k["_prefill_opts"])

        # >8K SWA (pps=32 -> 16384, pps=48 -> 24576): bkv=1024 + sw_short_v2 + s2
        for pps in (32, 48):
            c_long = _capture_opts(8192, 4, pps)
            self.assertEqual(c_long["m_block_sizes"], (256, 1024, 256, 512))
            self.assertIn("sw_short_v2", c_long["_prefill_opts"])
            self.assertNotIn("mixed_s3", c_long["_prefill_opts"])

        # Opt-outs and kill switches
        c_no_sh = _capture_opts(8192, 4, 32, w7_opts="sw_w8,nosw_short_v2")
        self.assertNotIn("sw_short_v2", c_no_sh["_prefill_opts"])
        for tok in ("nosw_s2", "sw_s3", "s3", "mixed_s3", "nos2"):
            c_s3 = _capture_opts(8192, 4, 32, w7_opts=f"sw_w8,{tok}")
            self.assertIn("mixed_s3", c_s3["_prefill_opts"], tok)
        for tok in ("nosw_bkv1k", "nosw_bkv1024", "sw_bkv2048", "sw_bkv2k"):
            c_b2k = _capture_opts(8192, 4, 32, w7_opts=f"sw_w8,{tok}")
            self.assertEqual(c_b2k["m_block_sizes"], (256, 2048, 256, 512), tok)

        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_SWA_SHORT_V2", False):
            self.assertNotIn("sw_short_v2", _capture_opts(8192, 4, 32)["_prefill_opts"])
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_SWA_S2", False):
            self.assertIn("mixed_s3", _capture_opts(8192, 4, 32)["_prefill_opts"])
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_SWA_BKV1024", False):
            self.assertEqual(
                _capture_opts(8192, 4, 32)["m_block_sizes"], (256, 2048, 256, 512)
            )

        # TP=8 dense2 isolation: nomk_sw10 / sw_short_v2 / s2 / bkv1024 stay OFF,
        # and explicit manual nomk_sw10 on TP=8 does not trigger sw_short_v2 / s2 / bkv1024.
        for tp8_w7 in ("sw_w8,nosw_unalign_fuse,nosw_tail_clamp", "sw_w8,nomk_sw10"):
            c_tp8 = _capture_opts(8192, 8, 32, d2=True, bd4=False, w7_opts=tp8_w7)
            self.assertEqual(c_tp8["m_block_sizes"], (256, 2048, 256, 512), tp8_w7)
            self.assertEqual(c_tp8["m_block_sizes"][1], 2048, tp8_w7)
            self.assertNotIn("sw_short_v2", c_tp8["_prefill_opts"], tp8_w7)
            self.assertIn("mixed_s3", c_tp8["_prefill_opts"], tp8_w7)

    def test_swa_w38_interpret_0ulp_and_aot(self):
        rng = np.random.default_rng(38038)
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
            "tp16_sq",
            "sw2048_fuse",
            "nomk_sw10",
        )
        win_opts = (
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "tp16_sq",
            "sw2048_fuse",
            "nomk_sw10",
            "sw_short_fuse",
            "sw_short_v2",
        )
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            out_of_bounds_reads="raise",
            uninitialized_memory="nan",
        )

        for seqs, bkv_sz, norm_eps, label in (
            ([(2560, 2560)], 2048, None, "swa_full_2560"),
            ([(1024, 1024), (2560, 2560)], 1024, None, "swa_b1k_multi"),
            ([(2560, 512)], 1024, 1e-6, "swa_b1k_a3norm"),
        ):
            total_q = sum(ql for _, ql in seqs)
            pad_q = max(512, ((total_q + 31) // 32) * 32)
            q_a = jnp.asarray(q_np[:pad_q], jnp.bfloat16)
            q_b = jnp.asarray(q_np[:pad_q], jnp.bfloat16)
            kv_a = jnp.asarray(kv_np[:pad_q], jnp.float8_e4m3fn)
            kv_b = jnp.asarray(kv_np[:pad_q], jnp.float8_e4m3fn)
            kc_a = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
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
                o_base, _ = rpa_v3_mod.ragged_paged_attention(
                    q_a, kv_a, None, kc_a, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=base_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=norm_eps,
                    _a3_out_fp8_mult=None, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp,
                )
                o_win, _ = rpa_v3_mod.ragged_paged_attention(
                    q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, bkv_sz, 256, 512), _prefill_opts=win_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=norm_eps,
                    _a3_out_fp8_mult=None, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp,
                )
            u_base = np.asarray(lax.bitcast_convert_type(o_base[:total_q], jnp.uint16))
            u_win = np.asarray(lax.bitcast_convert_type(o_win[:total_q], jnp.uint16))
            self.assertEqual(
                int(np.count_nonzero(u_base != u_win)), 0, f"{label} broke 0-ULP"
            )

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        avals = (
            jax.ShapeDtypeStruct((1, 4096, 4, 2, 128), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((4096, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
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
                lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                    q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 1024, 256, 512), _prefill_opts=win_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True,
                ),
                donate_argnums=(2,),
            ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
            self.assertLessEqual(imem_kb, 2600.0, f"swa_w38 IMEM {imem_kb:.1f}KB")


if __name__ == "__main__":
    unittest.main()
