"""Tests for W9=0 TP=16 SWA-2048 `sw10_vmem` mask staging (`mask_ut_ref[1:7]`)."""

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


class TestMuseW9RpaSw10Vmem(unittest.TestCase):
    def test_wrapper_scoping_and_kill_switch(self):
        tp16_opts = _capture_opts(8192, 4, 16)["_prefill_opts"]
        self.assertIn("nomk_sw10", tp16_opts)
        self.assertIn("sw10_vmem", tp16_opts)

        self.assertNotIn(
            "sw10_vmem",
            _capture_opts(8192, 4, 16, w7_opts="sw_w8,nosw10_vmem")["_prefill_opts"],
        )
        self.assertIn(
            "nomk_sw10",
            _capture_opts(8192, 4, 16, w7_opts="sw_w8,nosw10_vmem")["_prefill_opts"],
        )
        self.assertNotIn(
            "sw10_vmem",
            _capture_opts(8192, 4, 16, w7_opts="sw_w8,nonomk_sw10")["_prefill_opts"],
        )
        self.assertNotIn(
            "sw10_vmem",
            _capture_opts(8192, 4, 16, w7_opts="sw_w8,nosw2048_fuse")["_prefill_opts"],
        )
        self.assertNotIn("sw10_vmem", _capture_opts(8192, 4, 16, sw=None)["_prefill_opts"])
        self.assertNotIn("sw10_vmem", _capture_opts(8192, 4, 16, w9="1")["_prefill_opts"])

        tp8_opts = _capture_opts(8192, 8, 16, d2=True, bd4=False)["_prefill_opts"]
        self.assertNotIn("nomk_sw10", tp8_opts)
        self.assertNotIn("sw10_vmem", tp8_opts)
        self.assertNotIn(
            "sw10_vmem",
            _capture_opts(8192, 8, 16, d2=True, bd4=False, w7_opts="sw_w8,nomk_sw10")[
                "_prefill_opts"
            ],
        )

        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_SWA_NOMK_SW10_VMEM", False):
            opts_ks = _capture_opts(8192, 4, 16)["_prefill_opts"]
            self.assertIn("nomk_sw10", opts_ks)
            self.assertNotIn("sw10_vmem", opts_ks)

    def test_interpret_0ulp_and_race_free(self):
        rng = np.random.default_rng(36015)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        base_opts = frozenset(
            ("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "sw2048_fuse", "tp16_sq", "nomk_sw10")
        )
        vmem_opts = base_opts | frozenset(("sw10_vmem",))
        phys_pg, page_sz = 48, 512
        max_tok = 4096
        q_np = rng.standard_normal((max_tok, 512)) * 0.25
        kv_np = np.clip(rng.standard_normal((max_tok, 128)) * 0.25, -4.0, 4.0)
        kc_np = np.clip(rng.standard_normal((phys_pg, 128, 1, 4, 128)) * 0.25, -4.0, 4.0)

        cases = (
            ([(2560, 384)], "tp16_bd4_ns10_384"),
            ([(2368, 320)], "tp16_bd4_ns9_320"),
            ([(2432, 256)], "tp16_bd4_ns8_256"),
            ([(2304, 1)], "tp16_bd4_r255_tail1"),
            ([(2560, 384), (2304, 256)], "tp16_bd4_2seq_unalign_align"),
            ([(3072, 2560)], "tp16_bd4_short_plus_sw10"),
        )
        for seqs, label in cases:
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
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
                )
                o_vmem, _ = rpa_v3_mod.ragged_paged_attention(
                    q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=vmem_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
                )
            u_base = np.asarray(lax.bitcast_convert_type(o_base[:total_q], jnp.uint16))
            u_vmem = np.asarray(lax.bitcast_convert_type(o_vmem[:total_q], jnp.uint16))
            self.assertEqual(int(np.count_nonzero(u_base != u_vmem)), 0, f"{label} broke 0-ULP")

    def test_tpu7x_aot_imem_vmem(self):
        from jax._src import tpu_info as _tpu_info  # noqa: F401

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
            vmem_bytes = [0]
            orig_gs = pltpu.PrefetchScalarGridSpec

            def _spy_gs(*args, **kwargs):
                for s in kwargs.get("scratch_shapes") or ():
                    if s is not None and getattr(s, "memory_space", None) == pltpu.VMEM:
                        vmem_bytes[0] += int(np.prod(s.shape)) * jnp.dtype(s.dtype).itemsize
                return orig_gs(*args, **kwargs)

            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
                patch.object(pltpu, "PrefetchScalarGridSpec", side_effect=_spy_gs),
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
                    vmem_bytes[0],
                )

        tp16_base = frozenset(
            ("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "sw2048_fuse", "tp16_sq", "nomk_sw10")
        )
        tp16_vmem = tp16_base | frozenset(("sw10_vmem",))
        for mb in ((256, 2048, 256, 512), (256, 1024, 256, 512)):
            im_b, hbm_b, vm_b = _compile("tpu7x:2x2x2", False, 512, 128, mb, tp16_base)
            im_v, hbm_v, vm_v = _compile("tpu7x:2x2x2", False, 512, 128, mb, tp16_vmem)
            self.assertLessEqual(im_v, im_b, f"{mb} IMEM regressed: {im_v} > {im_b}")
            self.assertLessEqual(hbm_v, hbm_b, f"{mb} HBM temp regressed: {hbm_v} > {hbm_b}")
            self.assertEqual(vm_v - vm_b, 6 * 256 * 256 * 2, f"{mb} VMEM delta {vm_v - vm_b}")

        # Guard: bq=1024 never reaches nomk_sw10 so VMEM/IMEM/HBM must remain +0 B.
        im_b1k, hbm_b1k, vm_b1k = _compile("tpu7x:2x2x2", False, 512, 128, (1024, 2048, 256, 512), tp16_base)
        im_v1k, hbm_v1k, vm_v1k = _compile("tpu7x:2x2x2", False, 512, 128, (1024, 2048, 256, 512), tp16_vmem)
        self.assertEqual(im_v1k, im_b1k)
        self.assertEqual(hbm_v1k, hbm_b1k)
        self.assertEqual(vm_v1k, vm_b1k)

        # Guard: TP=8 (sq_kv_heads=2) remains untouched (+0 B IMEM, HBM, VMEM).
        tp8_base = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "sw2048_fuse"))
        im_t8b, hbm_t8b, vm_t8b = _compile("tpu7x:2x2x1", True, 1024, 256, (256, 2048, 256, 512), tp8_base)
        im_t8v, hbm_t8v, vm_t8v = _compile(
            "tpu7x:2x2x1", True, 1024, 256, (256, 2048, 256, 512), tp8_base | frozenset(("sw10_vmem",))
        )
        self.assertEqual(im_t8v, im_t8b)
        self.assertEqual(hbm_t8v, hbm_t8b)
        self.assertEqual(vm_t8v, vm_t8b)


if __name__ == "__main__":
    unittest.main()
