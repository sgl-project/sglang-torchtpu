# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for Kernel D _Tree2048Acc 0-ULP Phase-3 reduction."""

from __future__ import annotations

import gc
import os
import unittest
from unittest.mock import patch

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


class TestMuseW9KdTree2048(unittest.TestCase):
    def test_tree2048_acc_matches_2048_vpu_tree_sum_0ulp(self) -> None:
        """Verify _Tree2048Acc matches 2048-col vpu_tree_sum_128 bit-for-bit across col_step."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b1 import (
            vpu_tree_sum_128,
        )
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_d import (
            _Tree2048Acc,
        )

        rng = np.random.default_rng(20261217)
        x = jnp.asarray(rng.uniform(0.0, 2.0, (16, 8192)).astype(np.float32))
        ref = jnp.zeros((16, 128), dtype=jnp.float32)
        for c0 in range(0, 8192, 2048):
            ref = ref + vpu_tree_sum_128(x[:, c0 : c0 + 2048])
        ref_u32 = np.asarray(ref).view(np.uint32)

        for col_step in (128, 256, 512, 1024, 2048):
            acc = _Tree2048Acc(16, col_step)
            for c0 in range(0, 8192, col_step):
                acc.add(x[:, c0 : c0 + col_step])
            got_u32 = np.asarray(acc.finish()).view(np.uint32)
            self.assertEqual(
                int(np.count_nonzero(got_u32 != ref_u32)),
                0,
                f"col_step={col_step} mismatch",
            )

    def test_kernel_d_do1_zs_and_t128_0ulp_parity_against_do4_t64(self) -> None:
        """Verify D_OPT=1 + D_T128_FAST=1 (zero_spill & 4slab) matches D_OPT=4 t64 bit-for-bit."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t_tok, topk, n2, lanes, h_dim, he_dim = 256, 8, 32, 128, 8192, 4096
        rng = np.random.default_rng(123)
        out_fp8 = jnp.asarray(
            rng.normal(0.0, 0.5, (t_tok * topk, n2, lanes)).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        inv_p = jnp.asarray(
            np.argsort(
                rng.integers(0, 32, size=(t_tok, topk), dtype=np.int32).reshape(-1),
                kind="stable",
            )
            .argsort()
            .astype(np.int32)
            .reshape(t_tok, topk)
        )
        tw = jnp.asarray(
            rng.uniform(0.05, 0.3, (t_tok, topk)).astype(np.float32), jnp.bfloat16
        )
        smid_f32 = jnp.asarray(rng.normal(0.0, 1.0, (t_tok, h_dim)).astype(np.float32))
        smid_bf16 = smid_f32.astype(jnp.bfloat16)
        wu = jnp.asarray(
            rng.normal(0.0, 0.5, (he_dim, h_dim)).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        wusc = jnp.asarray(rng.uniform(0.01, 0.1, (h_dim,)).astype(np.float32))
        pf = jnp.asarray(rng.normal(0.0, 0.1, (h_dim,)).astype(np.float32))
        af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
        bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
        ni = jnp.asarray(rng.normal(0.0, 0.1, (h_dim,)).astype(np.float32))

        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        }
        env_do4 = dict(
            base_env, SGLANG_TPU_MUSE_KERNEL_D_OPT="4", SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="0"
        )
        env_do1_t128 = dict(
            base_env, SGLANG_TPU_MUSE_KERNEL_D_OPT="1", SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="1"
        )

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _interp_spy(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                patch.object(pl, "pallas_call", _interp_spy),
            ):
                for sbf16, smid_in in ((False, smid_f32), (True, smid_bf16)):
                    with patch.dict(os.environ, env_do4, clear=False):
                        ref_ns, ref_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8, inv_p, tw, smid_in, wu, wusc, pf, af, bf, ni,
                            tok_tile=64, zero_spill=False, fp8_unpool=True,
                            emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                    with patch.dict(os.environ, env_do1_t128, clear=False):
                        seen_names.clear()
                        zs_ns, zs_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8, inv_p, tw, smid_in, wu, wusc, pf, af, bf, ni,
                            tok_tile=128, zero_spill=True, unroll_dma=True, fp8_unpool=True,
                            emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn("pallas_d_combine_4slab_v3_t128", seen_names[0])

                        seen_names.clear()
                        w6_ns, w6_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8, inv_p, tw, smid_in, wu, wusc, pf, af, bf, ni,
                            tok_tile=128, zero_spill=False, fp8_unpool=True,
                            emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn("pallas_d_combine_unpool_4slab_t128", seen_names[0])

                        seen_names.clear()
                        t64_ns, t64_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8, inv_p, tw, smid_in, wu, wusc, pf, af, bf, ni,
                            tok_tile=64, zero_spill=False, fp8_unpool=True,
                            emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        self.assertEqual(len(seen_names), 1)

                    for label, got_pair in (("zs_t128", (zs_ns, zs_ni)), ("w6_t128", (w6_ns, w6_ni)), ("t64_do1", (t64_ns, t64_ni))):
                        for idx, (g, r) in enumerate(zip(got_pair, (ref_ns, ref_ni))):
                            ga = np.ascontiguousarray(np.asarray(g))
                            ra = np.ascontiguousarray(np.asarray(r))
                            neq = int(np.count_nonzero(ga.view(np.uint8) != ra.view(np.uint8)))
                            self.assertEqual(neq, 0, f"sbf16={sbf16} {label} out[{idx}] neq={neq}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_kernel_d_do1_t128_tpu7x_aot_lowering(self) -> None:
        """Verify D_OPT=1 + D_T128_FAST=1 (zero_spill & 4slab) compiles cleanly on TPU7x AOT."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        sd = jax.ShapeDtypeStruct
        env_do1 = {
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        }
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                patch.dict(os.environ, env_do1, clear=False),
            ):
                for zs in (True, False):
                    low = (
                        jax.jit(
                            lambda a, b, c, d, e, f, g, h, i, j, _zs=zs: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    a, b, c, d, e, f, g, h, i, j,
                                    tok_tile=128,
                                    zero_spill=_zs,
                                    unroll_dma=True,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=True,
                                    scrub_mxu_nan=False,
                                )
                            )
                        )
                        .trace(
                            sd((3072 * 8, 32, 128), jnp.float8_e4m3fn, sharding=shd0),
                            sd((3072, 8), jnp.int32, sharding=shd0),
                            sd((3072, 8), jnp.bfloat16, sharding=shd0),
                            sd((3072, 8192), jnp.float32, sharding=shd0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0)
                    del low
                    jax.clear_caches()
                    gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
