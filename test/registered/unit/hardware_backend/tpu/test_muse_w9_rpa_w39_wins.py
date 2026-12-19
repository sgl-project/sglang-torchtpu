"""Tests for W9=0 TP=16 SWA-2048 `sw10_1p_vreg` and `bkv=2048` preservation (Wave 39 wins)."""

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
from sglang_tpu.pallas_export import tpu_info_for_cpu_export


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
    sw_blocks: str = "",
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
        "SGLANG_TPU_RPA_V3_PREFILL_W9": w9,
        "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
        "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
        "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW": sw_blocks,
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


class TestMuseW9RpaW39Wins(unittest.TestCase):
    def test_wrapper_scoping_opt_outs_and_kill_switch(self):
        for pps in (16, 32, 48):
            c_sw = _capture_opts(8192, 4, pps)
            self.assertIn("nomk_sw10", c_sw["_prefill_opts"])
            self.assertIn("sw10_1p_vreg", c_sw["_prefill_opts"])
            self.assertEqual(c_sw["m_block_sizes"], (256, 2048, 256, 512))

        for off_tok in ("nosw10_1p_vreg", "nosw10_1pvreg", "nonomk_sw10", "nosw2048_fuse"):
            c_off = _capture_opts(8192, 4, 32, w7_opts=f"sw_w8,{off_tok}")
            self.assertNotIn("sw10_1p_vreg", c_off["_prefill_opts"], off_tok)

        for tok in ("fp8_qk", "fp8_qk_dyn"):
            c_f8 = _capture_opts(8192, 4, 16, w7_opts=f"sw_w8,{tok}")
            self.assertNotIn("sw10_1p_vreg", c_f8["_prefill_opts"], tok)

        self.assertNotIn("sw10_1p_vreg", _capture_opts(8192, 4, 16, sw=None)["_prefill_opts"])
        self.assertNotIn("sw10_1p_vreg", _capture_opts(8192, 4, 16, w9="1")["_prefill_opts"])

        tp8_opts = _capture_opts(8192, 8, 16, d2=True, bd4=False)["_prefill_opts"]
        self.assertNotIn("sw10_1p_vreg", tp8_opts)
        self.assertNotIn(
            "sw10_1p_vreg",
            _capture_opts(8192, 8, 16, d2=True, bd4=False, w7_opts="sw_w8,nomk_sw10")[
                "_prefill_opts"
            ],
        )
        self.assertNotIn(
            "sw10_1p_vreg",
            _capture_opts(
                8192, 8, 16, d2=True, bd4=False, w7_opts="sw_w8,nomk_sw10,sw10_1p_vreg"
            )["_prefill_opts"],
        )
        c_sw_explicit = _capture_opts(8192, 4, 16, sw_blocks="256,1024,256,512")
        self.assertIn("sw10_1p_vreg", c_sw_explicit["_prefill_opts"])
        self.assertEqual(c_sw_explicit["m_block_sizes"], (256, 1024, 256, 512))

        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_SWA_1P_VREG", False):
            c_ks = _capture_opts(8192, 4, 16)
            self.assertIn("nomk_sw10", c_ks["_prefill_opts"])
            self.assertNotIn("sw10_1p_vreg", c_ks["_prefill_opts"])

    def test_interpret_0ulp_and_race_free(self):
        rng = np.random.default_rng(39017)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            out_of_bounds_reads="raise",
            uninitialized_memory="nan",
        )
        base_opts = frozenset(
            ("stationary_q_m0_ring_fuse", "skip_empty_cdma", "sw2048_fuse", "tp16_sq", "nomk_sw10")
        )
        win_opts = base_opts | frozenset(("sw10_1p_vreg",))
        phys_pg, page_sz = 48, 512
        max_tok = 4096
        q_np = rng.standard_normal((max_tok, 512)) * 0.25
        kv_np = np.clip(rng.standard_normal((max_tok, 128)) * 0.25, -4.0, 4.0)
        kc_np = np.clip(rng.standard_normal((phys_pg, 128, 1, 4, 128)) * 0.25, -4.0, 4.0)

        cases = (
            ([(2560, 384)], None, "tp16_bd4_ns10_384"),
            ([(2368, 320)], None, "tp16_bd4_ns9_320"),
            ([(2432, 256)], None, "tp16_bd4_ns8_256"),
            ([(2304, 1)], None, "tp16_bd4_r255_tail1"),
            ([(2560, 384), (2304, 256)], 1e-6, "tp16_bd4_2seq_a3norm"),
            ([(3072, 2560)], None, "tp16_bd4_short_plus_sw10"),
        )
        for seqs, norm_eps, label in cases:
            total_q = sum(ql for _, ql in seqs)
            pad_q = max(512, ((total_q + 31) // 32) * 32)
            pps_i = (max(kl for kl, _ in seqs) + page_sz - 1) // page_sz
            kl_i = jnp.array([kl for kl, _ in seqs], dtype=jnp.int32)
            pi_i = jnp.arange(len(seqs) * pps_i, dtype=jnp.int32) % phys_pg
            cq_vals = [0]
            for _, ql in seqs:
                cq_vals.append(cq_vals[-1] + ql)
            cq_i = jnp.array(cq_vals, dtype=jnp.int32)
            ckv_i = jnp.array([i * pps_i * page_sz for i in range(len(seqs) + 1)], dtype=jnp.int32)
            dist = jnp.array([0, 0, len(seqs)], dtype=jnp.int32)

            q_a = jnp.asarray(q_np[:pad_q], jnp.bfloat16)
            q_b = jnp.asarray(q_np[:pad_q], jnp.bfloat16)
            kv_a = jnp.asarray(kv_np[:pad_q], jnp.float8_e4m3fn)
            kv_b = jnp.asarray(kv_np[:pad_q], jnp.float8_e4m3fn)
            kc_a = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                o_base, _ = rpa_v3_mod.ragged_paged_attention(
                    q_a, kv_a, None, kc_a, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=base_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=norm_eps, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
                )
                o_win, _ = rpa_v3_mod.ragged_paged_attention(
                    q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=win_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=norm_eps, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
                )
            u_base = np.asarray(lax.bitcast_convert_type(o_base[:total_q], jnp.uint16))
            u_win = np.asarray(lax.bitcast_convert_type(o_win[:total_q], jnp.uint16))
            self.assertEqual(int(np.count_nonzero(u_base != u_win)), 0, f"{label} broke 0-ULP")

        # Guard: TP=8 D2 (sq_kv_heads=2) nomk_sw10 + sw10_1p_vreg must not raise TracerBoolConversionError.
        tp8_kl = jnp.array([2560], dtype=jnp.int32)
        tp8_pi = jnp.arange(5, dtype=jnp.int32)
        tp8_cq = jnp.array([0, 384], dtype=jnp.int32)
        tp8_ckv = jnp.array([0, 2560], dtype=jnp.int32)
        tp8_dist = jnp.array([0, 0, 1], dtype=jnp.int32)
        tp8_q_np = rng.standard_normal((512, 1024)) * 0.25
        tp8_kv_np = np.clip(rng.standard_normal((512, 256)) * 0.25, -4.0, 4.0)
        tp8_kc_np = np.clip(rng.standard_normal((8, 256, 1, 4, 128)) * 0.25, -4.0, 4.0)
        tp8_q_a = jnp.asarray(tp8_q_np, jnp.bfloat16)
        tp8_q_b = jnp.asarray(tp8_q_np, jnp.bfloat16)
        tp8_kv_a = jnp.asarray(tp8_kv_np, jnp.float8_e4m3fn)
        tp8_kv_b = jnp.asarray(tp8_kv_np, jnp.float8_e4m3fn)
        tp8_kc_a = jnp.asarray(tp8_kc_np, jnp.float8_e4m3fn)
        tp8_kc_b = jnp.asarray(tp8_kc_np, jnp.float8_e4m3fn)
        tp8_base_opts = frozenset(
            ("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "sw2048_fuse", "nomk_sw10")
        )
        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            o8_base, _ = rpa_v3_mod.ragged_paged_attention(
                tp8_q_a, tp8_kv_a, None, tp8_kc_a, tp8_kl, tp8_pi, tp8_cq, tp8_ckv, tp8_dist, None, None,
                sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(256, 2048, 256, 512), _prefill_opts=tp8_base_opts,
                _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
            )
            o8_win, _ = rpa_v3_mod.ragged_paged_attention(
                tp8_q_b, tp8_kv_b, None, tp8_kc_b, tp8_kl, tp8_pi, tp8_cq, tp8_ckv, tp8_dist, None, None,
                sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(256, 2048, 256, 512), _prefill_opts=tp8_base_opts | frozenset(("sw10_1p_vreg",)),
                _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
            )
        u8_b = np.asarray(lax.bitcast_convert_type(o8_base[:384], jnp.uint16))
        u8_w = np.asarray(lax.bitcast_convert_type(o8_win[:384], jnp.uint16))
        self.assertEqual(int(np.count_nonzero(u8_b != u8_w)), 0, "tp8_d2_nomk_sw10_1p_vreg broke 0-ULP")

    def test_tpu7x_aot_and_isolation(self):
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")

        def _compile(topo_name: str, is_d2: bool, q_w: int, kv_w: int, mb: tuple[int, int, int, int], opts: frozenset[str]):
            dev = topologies.get_topology_desc(topo_name, platform="tpu").devices[0]
            sh = SingleDeviceSharding(dev)
            avals = (
                jax.ShapeDtypeStruct((1024, q_w), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((1024, kv_w), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((512, kv_w, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((32,), jnp.int32, sharding=sh),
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
                        m_block_sizes=mb, _prefill_opts=opts,
                        _fused_out_pack=2 if is_d2 else 1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=is_d2, _kv_pack_bd4=not is_d2,
                    ),
                    donate_argnums=(2,),
                ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                ma = comp.memory_analysis()
                return (
                    int(getattr(ma, "generated_code_size_in_bytes", 0)),
                    int(getattr(ma, "temp_size_in_bytes", 0)),
                )

        tp16_base = frozenset(
            ("stationary_q_m0_ring_fuse", "skip_empty_cdma", "sw2048_fuse", "tp16_sq", "nomk_sw10")
        )
        tp16_win = tp16_base | frozenset(("sw10_1p_vreg",))
        im_b, hbm_b = _compile("tpu7x:2x2x2", False, 512, 128, (256, 2048, 256, 512), tp16_base)
        im_w, hbm_w = _compile("tpu7x:2x2x2", False, 512, 128, (256, 2048, 256, 512), tp16_win)
        self.assertLessEqual(im_w, 2_800_000, f"IMEM too large: {im_w}")
        self.assertLessEqual(hbm_w, hbm_b, f"HBM temp regressed: {hbm_w} > {hbm_b}")

        # Guard: TP=8 (sq_kv_heads=2) and bq=1024 stay untouched (+0 B IMEM/HBM).
        im_1k_b, hbm_1k_b = _compile("tpu7x:2x2x2", False, 512, 128, (1024, 2048, 256, 512), tp16_base)
        im_1k_w, hbm_1k_w = _compile("tpu7x:2x2x2", False, 512, 128, (1024, 2048, 256, 512), tp16_win)
        self.assertEqual((im_1k_w, hbm_1k_w), (im_1k_b, hbm_1k_b))

        tp8_base = frozenset(
            ("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "sw2048_fuse", "nomk_sw10")
        )
        im_t8_b, hbm_t8_b = _compile("tpu7x:2x2x1", True, 1024, 256, (256, 2048, 256, 512), tp8_base)
        im_t8_w, hbm_t8_w = _compile(
            "tpu7x:2x2x1", True, 1024, 256, (256, 2048, 256, 512), tp8_base | frozenset(("sw10_1p_vreg",))
        )
        self.assertEqual((im_t8_w, hbm_t8_w), (im_t8_b, hbm_t8_b))


if __name__ == "__main__":
    unittest.main()
