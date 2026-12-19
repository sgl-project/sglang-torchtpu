"""Unit, 0-ULP Interpret parity, and TPU7x AOT tests for TP=16 bd4_up4 bounded-unroll unpack."""

from __future__ import annotations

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


class TestMuseW9RpaBd4Up4(unittest.TestCase):
    """Verifies TP=16 bd4_up4 routing, 0-ULP Interpret parity, and TPU7x AOT IMEM."""

    def test_routing_opt_outs_and_kill_switch(self) -> None:
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        def _cap(
            num_q: int,
            kv_h: int,
            pps: int,
            *,
            sw: int | None = None,
            d2: bool = False,
            bd4: bool = True,
            w9: str = "0",
            w7_opts: str = "",
            lc_opts: str = "",
            bkv_full: str = "",
        ):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env_patch = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": w9,
                "SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": lc_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_BLOCK_SIZES": bkv_full,
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            qh = 8 if kv_h == 1 else 16
            with patch.dict(os.environ, env_patch, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=SimpleNamespace(ndim=5, shape=(1, num_q, qh // 2, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(num_q, 1, 4, 128), dtype="float8_e4m3fn"),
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

        # Active on W9=0 TP=16 bd4 Full-Attn with bkv >= 4096 (LC and <=32K >18432 cap).
        self.assertIn("bd4_up4", _cap(8192, 1, 128)["_prefill_opts"])
        self.assertIn("bd4_up4", _cap(8192, 1, 48)["_prefill_opts"])
        self.assertIn("bd4_up4", _cap(8192, 1, 32, w7_opts="full_bkv4k")["_prefill_opts"])
        # Inactive on bkv=2048 (4K cap), SWA, TP=8 d2, bd4=False, W9=1, or opt-outs.
        self.assertNotIn("bd4_up4", _cap(1024, 1, 8)["_prefill_opts"])
        self.assertNotIn("bd4_up4", _cap(8192, 1, 16, sw=2048)["_prefill_opts"])
        self.assertNotIn("bd4_up4", _cap(8192, 2, 128, d2=True, bd4=False)["_prefill_opts"])
        self.assertNotIn("bd4_up4", _cap(8192, 1, 128, bd4=False)["_prefill_opts"])
        self.assertNotIn("bd4_up4", _cap(8192, 1, 128, w9="1")["_prefill_opts"])
        for tok in ("nobd4_up4", "nofull_bd4_up4", "full_nobd4_up4"):
            self.assertNotIn("bd4_up4", _cap(8192, 1, 128, w7_opts=tok)["_prefill_opts"])
        opts_u8 = _cap(8192, 1, 128, w7_opts="bd4_up8")["_prefill_opts"]
        self.assertIn("bd4_up8", opts_u8)
        self.assertNotIn("bd4_up4", opts_u8)
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP16_BD4_UP4", False):
            self.assertNotIn("bd4_up4", _cap(8192, 1, 128)["_prefill_opts"])

    def test_bd4_up4_0ulp_interpret_and_aot_imem(self) -> None:
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(30315)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        phys_pg, page_sz = 20, 512
        q_np = rng.standard_normal((1024, 512)) * 0.25
        kv_np = np.clip(rng.standard_normal((1024, 128)) * 0.25, -4.0, 4.0)
        kc_np = np.clip(rng.standard_normal((phys_pg, 128, 1, 4, 128)) * 0.25, -4.0, 4.0)

        for seqs, mb, extra_opts, label in (
            ([(4096, 512), (4096, 512)], (256, 4096, 256, 512), ("nomk_full_4p16",), "tp16_4k_b4k"),
            ([(8192, 1024)], (512, 8192, 256, 512), ("staged_qo",), "tp16_8k_b8k"),
        ):
            total_q = sum(ql for _, ql in seqs)
            pps = max((kv + page_sz - 1) // page_sz for kv, _ in seqs)
            n_seq = len(seqs)
            pi_arr = jnp.asarray(np.arange(n_seq * pps, dtype=np.int32) % phys_pg, dtype=jnp.int32)
            kl_arr = jnp.asarray([kv for kv, _ in seqs], dtype=jnp.int32)
            cu_q = [0]
            for _, ql in seqs:
                cu_q.append(cu_q[-1] + ql)
            cq_arr = jnp.asarray(cu_q, dtype=jnp.int32)
            ckv_arr = jnp.asarray([i * pps * page_sz for i in range(n_seq + 1)], dtype=jnp.int32)
            dist = jnp.array([0, 0, n_seq], dtype=jnp.int32)
            base_opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll", "tp16_sq", *extra_opts))
            outs = []
            for opts in (base_opts, base_opts | frozenset(("bd4_up4",)), base_opts | frozenset(("bd4_up8",))):
                o_arr, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.asarray(q_np, jnp.bfloat16),
                    jnp.asarray(kv_np, jnp.float8_e4m3fn),
                    None,
                    jnp.asarray(kc_np, jnp.float8_e4m3fn),
                    kl_arr, pi_arr, cq_arr, ckv_arr, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=mb, _prefill_opts=opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
                )
                outs.append(np.asarray(lax.bitcast_convert_type(o_arr[:total_q], jnp.uint16)))
            self.assertEqual(int(np.count_nonzero(outs[0] != outs[1])), 0, f"{label} bd4_up4 broke 0-ULP")
            self.assertEqual(int(np.count_nonzero(outs[0] != outs[2])), 0, f"{label} bd4_up8 broke 0-ULP")

        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t222)
        for mb, opts, imem_lim, label in (
            ((256, 4096, 256, 512), frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll", "tp16_sq", "nomk_full_4p16", "bd4_up4")), 2100.0, "4p16_b4k_up4"),
            ((8192, 8192, 256, 512), frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll", "tp16_sq", "staged_qo", "bd4_up4")), 2950.0, "lc_b8k_up4"),
        ):
            q_rows = mb[0]
            avals = (
                jax.ShapeDtypeStruct((q_rows, 512), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((q_rows, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((64, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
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
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d, _mb=mb, _o=opts: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=_mb, _prefill_opts=_o,
                        _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=False, _kv_pack_bd4=True,
                    ),
                    donate_argnums=(2,),
                ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                self.assertGreater(imem_kb, 0.0)
                self.assertLessEqual(imem_kb, imem_lim, f"{label} IMEM {imem_kb:.1f}KB > {imem_lim}KB")


if __name__ == "__main__":
    unittest.main()
