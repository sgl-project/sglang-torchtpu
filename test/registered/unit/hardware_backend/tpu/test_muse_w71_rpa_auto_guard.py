"""Wave-71 Prefill RPA `pre-rpa-w71` unit tests.

Covers:
1. Wrapper routing (`attention_pallas_rpa_v3._invoke_v3_kernel`):
   - `bkv=16384` auto-selects `topk_kpool=8` (`k_pair=64`) on `TP=16 BD4` (with or
     without `quest_intra`) and on `TP=8 D2` outside `quest + quest_intra`.
   - Preserves `topk_kpool=4` on `TP=8 D2` `quest + quest_intra` (`bkv=16384`) so
     `pre-rpa-w70` `_auto_tp8_bkv8k_p0` remains active, and preserves `bkv=32768`
     (`kpool=4`), explicit `kpool*`/`nokpool` opt-outs, and `TOPK_SLICES=0` (`0-ULP`).
2. Kernel `quest_common_ok` (`ragged_paged_attention_v3`):
   - Unlocks `_prefill_topk_slices in (12, 16)` with `quest + quest_intra +
     global_k=16` for both `InterpretParams(detect_races=True,
     uninitialized_memory="nan")` parity (`gap >= bkv` Quest branch AND `p0`
     fallback branch) and TPU v7 AOT IMEM (`<= 3266 KB`).
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


class TestMuseW71RpaAutoGuard(unittest.TestCase):
    def test_w71_bkv16k_auto_kpool8_and_tp8_qintra_guard(self):
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3

        cap = {}

        def _fake_rpa(*_args, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        def _run(sq_h: int, pps: int, bd4: bool, extra_env: dict[str, str]):
            phys_ps = 512 // (4 if bd4 else 2)
            m_q = type("_Q", (), {"shape": (16384, 512 * sq_h), "dtype": jnp.bfloat16, "ndim": 2})()
            m_k = type("_K", (), {"shape": (16384, 128 * sq_h), "dtype": jnp.float8_e4m3fn, "ndim": 2})()
            m_kvc = type("_KVC", (), {"shape": (256, phys_ps, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
            m_kl = type("_KL", (), {"shape": (64,), "dtype": jnp.int32})()
            m_pi = type("_PI", (), {"shape": (64 * pps,), "dtype": jnp.int32})()
            m_cq = type("_CQ", (), {"shape": (65,), "dtype": jnp.int32})()
            m_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
            base_env = {
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv16384",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "8",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "32",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST_INTRA": "0",
            }
            base_env.update(extra_env)
            with patch.dict(os.environ, base_env, clear=False):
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

        q_on = {
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST_INTRA": "0",
        }
        qi_on = {
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST_INTRA": "1",
        }
        cases = (
            ("tp16_bkv16k_lc_kp8", 1, 256, True, {}, 8, 64),
            ("tp16_bkv16k_qintra_kp8", 1, 544, True, qi_on, 8, 64),
            ("tp16_bkv16k_64k_qintra_kp8", 1, 128, True, qi_on, 8, 64),
            ("tp8_bkv16k_lc_kp8", 2, 256, False, {}, 8, 64),
            ("tp8_bkv16k_quest_only_kp8", 2, 544, False, q_on, 8, 64),
            ("tp8_bkv16k_qintra_keeps_kp4", 2, 544, False, qi_on, 4, 32),
            ("tp16_bkv32k_keeps_kp4", 1, 544, True, {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv32768"}, 4, 16),
            ("tp16_bkv16k_optout_kp4", 1, 544, True, {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv16384,kpool4"}, 4, 16),
            ("tp16_bkv16k_optout_kp1", 1, 544, True, {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv16384,kpool1"}, None, 8),
        )
        for label, sq_h, pps, bd4, extra_env, exp_kp, exp_kpair in cases:
            with self.subTest(routing=label):
                _run(sq_h, pps, bd4, extra_env)
                self.assertEqual(cap.get("_prefill_topk_kpool"), exp_kp)
                self.assertEqual(cap.get("_prefill_topk_k_pair"), exp_kpair)

        with self.subTest(routing="default_ptk0_0ulp"):
            _run(1, 544, True, {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0"})
            self.assertNotIn("_prefill_topk_slices", cap)
            self.assertNotIn("_prefill_topk_kpool", cap)

    def test_w71_ptk12_ptk16_quest_common_ok_interpret_and_aot_imem(self):
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(7171)
        opts_bd4 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "unroll_up", "prefix_fast", "staged_qo",
            "gqa8", "sb_od", "tp16_sq", "w9",
        })

        # 1. Interpret parity for gap >= bkv (Quest K1 with use_sb_od_en / _sb_ring_covers_all=False
        #    at bkv=8192) AND p0 (gap=0) with ptk in (8, 12, 16).
        pps = 24  # 24 * 512 = 12288 (> 8192 bkv)
        n_slots = 4
        max_pgs = 96
        q_raw = jnp.asarray((rng.normal(0.0, 0.35, (1024, 512)) * 0.5).astype(np.float32), jnp.bfloat16)
        kv_raw = jnp.asarray((rng.normal(0.0, 0.35, (1024, 128)) * 0.5).astype(np.float32), jnp.float8_e4m3fn)
        kvc_init = jnp.zeros((max_pgs, 128, 1, 4, 128), jnp.float8_e4m3fn)
        ks_init = jnp.zeros((max_pgs, 4, 256), jnp.float8_e4m3fn)
        pg = np.arange(n_slots * pps, dtype=np.int32)
        ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)

        # Seed 8704 tokens (>= bkv=8192) via write_kv_only_rpa_v3, then query 512 tokens (gap=8704 >= bkv).
        seed_kv = jnp.asarray((rng.normal(0.0, 0.35, (8704, 128)) * 0.5).astype(np.float32), jnp.float8_e4m3fn)
        kvc_gap, ks_gap = rpa_v3_mod.write_kv_only_rpa_v3(
            seed_kv, kvc_init,
            jnp.array([8704, 0, 0, 0], jnp.int32),
            jnp.array(pg, jnp.int32),
            jnp.array([0, 8704, 8704, 8704, 8704], jnp.int32),
            jnp.array(ckv, jnp.int32),
            jnp.array([0, 0, 1], jnp.int32),
            interpret=interp, kv_pack_dense2=False, kv_pack_bd4=True, k_summary=ks_init,
        )
        for branch_lbl, kl_arr, cq_arr, bkv_t, ptk_list in (
            ("quest_gap_bkv", [9216, 0, 0, 0], [0, 512, 512, 512, 512], 8192, (8, 12, 16)),
            ("p0_intra", [8704, 0, 0, 0], [0, 1024, 1024, 1024, 1024], 4096, (12, 16)),
        ):
            q_sl = q_raw[: int(cq_arr[1])]
            kv_sl = kv_raw[: int(cq_arr[1])]
            ref_u16 = None
            for ptk_v in ptk_list:
                with self.subTest(interpret=f"{branch_lbl}_ptk{ptk_v}"):
                    out_s, _, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_sl, copy=True), jnp.array(kv_sl, copy=True),
                        None, jnp.array(kvc_gap, copy=True),
                        jnp.array(kl_arr, jnp.int32),
                        jnp.array(pg, jnp.int32),
                        jnp.array(cq_arr, jnp.int32),
                        jnp.array(ckv, jnp.int32),
                        jnp.array([0, 0, 1], jnp.int32),
                        None, None, sm_scale=0.125,
                        m_block_sizes=(512, bkv_t, 256, 512),
                        _prefill_opts=opts_bd4, _fused_out_pack=1,
                        _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=False, _kv_pack_bd4=True,
                        _prefill_topk_slices=ptk_v, _prefill_topk_qstride=16,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=64, _prefill_topk_k1_bq=16384,
                        _prefill_topk_sink_slices=2, _prefill_topk_tail_local=512,
                        _prefill_topk_kpool=8, _prefill_topk_global_k=8,
                        _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                        k_summary=jnp.array(ks_gap, copy=True), _interpret=interp,
                    )
                    out_np = np.asarray(out_s, np.float32)
                    self.assertTrue(bool(np.all(np.isfinite(out_np))))
                    self.assertGreater(float(np.linalg.norm(out_np)), 0.0)
                    if branch_lbl == "quest_gap_bkv":
                        cur_u16 = np.asarray(jax.lax.bitcast_convert_type(out_s, jnp.uint16))
                        if ref_u16 is None:
                            ref_u16 = cur_u16
                        else:
                            self.assertEqual(int(np.sum(ref_u16 != cur_u16)), 0)

        # 2. TPU v7 AOT verification with bkv=16384, kpool=8, gk=16, ptk=12 & 16:
        #    Confirm both -ptk_quest_n4 and -ptk_score emit (quest_common_ok=True)
        #    and every kernel stays <= 3266 KB IMEM.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))

            def _w(*ca):
                s_args = jax.tree_util.tree_map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh) if hasattr(x, "shape") else x,
                    ca,
                )
                cap_pcs.append((kname, c, s_args))
                return c(*ca)

            return _w

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
            tpu_info_for_cpu_export(),
        ):
            for ptk_v in (12, 16):
                cap_pcs.clear()
                jax.clear_caches()
                specs_aot = [
                    jax.ShapeDtypeStruct((65536, 512), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct((65536, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((4,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((4 * 544,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((5,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((5,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((2048, 4, 256), jnp.float8_e4m3fn, sharding=sh),
                ]
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    _ = jax.jit(
                        lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_, _ptk=ptk_v: rpa_v3_mod.ragged_paged_attention(
                            q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                            sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                            _prefill_opts=opts_bd4, _fused_out_pack=1, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _kv_pack_dense2=False, _kv_pack_bd4=True,
                            _prefill_topk_slices=_ptk, _prefill_topk_qstride=32,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=64, _prefill_topk_k1_bq=49152,
                            _prefill_topk_sink_slices=2, _prefill_topk_tail_local=2048,
                            _prefill_topk_kpool=8, _prefill_topk_global_k=16,
                            _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                            k_summary=ks_,
                        )
                    ).lower(*specs_aot)
                knames = {kn for kn, _, _ in cap_pcs}
                self.assertTrue(any("ptk_quest_n4" in kn for kn in knames), knames)
                self.assertTrue(any("ptk_score" in kn for kn in knames), knames)
                seen_k = set()
                for kname, pc_call, pc_args in cap_pcs:
                    if kname in seen_k:
                        continue
                    seen_k.add(kname)
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[W71_IMEM:ptk{ptk_v}] {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()


if __name__ == "__main__":
    unittest.main()
