# SPDX-License-Identifier: Apache-2.0
"""Wave-9 pre-gmm-w99 tests for negative FP4_LHS_QBS op export, W4A16 scaling parity, and TPU7x HLO."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import jax
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import torch


class TestMuseW9PrefillGmmW99(unittest.TestCase):
    def test_w99_fp4_lhs_qbs_op_name_sanitize_and_custom_op_export(self) -> None:
        """Verify negative FP4_LHS_QBS sanitizes '-' -> 'm' in custom-op names."""
        from sglang_tpu.muse_prefill_kernels import integration
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh = Mesh(np.array(devs[:8]), ("model",))

        expected_tags = {
            "-1": "_fq4_m1_",
            "4096": "_fq4_4096_",
            "0": None,
        }
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                patch(
                    "sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh",
                    return_value=mesh,
                ),
            ):
                for qbs_val, expected_sub in expected_tags.items():
                    integration._ops.cache_clear()
                    with patch.dict(
                        os.environ,
                        {"SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": qbs_val},
                        clear=False,
                    ):
                        ops = integration._ops(
                            h_q_local=8,
                            h_kv_local=1,
                            a1_variant="v6",
                            a3_variant="v16",
                            fused_glue=True,
                            head_norm_eps=1e-6,
                            a1_ag_under_d=True,
                        )
                    moe_qual = ops.moe_agd._qualname
                    self.assertNotIn("-", moe_qual)
                    if expected_sub is None:
                        self.assertNotIn("_fq4_", moe_qual)
                    else:
                        self.assertIn(expected_sub, moe_qual)
                    ns, op_name = moe_qual.split("::", 1)
                    self.assertTrue(hasattr(getattr(torch.ops, ns), op_name))
        finally:
            integration._ops.cache_clear()

    def test_w99_append_scaled_rhs_64_chunk_0ulp(self) -> None:
        """Verify _append_scaled_rhs_64_chunk matches jnp.repeat scaling bit-for-bit."""
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
            _append_scaled_rhs_64_chunk,
        )

        rng = np.random.default_rng(20261216)
        k_len, n_len = 512, 256
        rhs_bf16 = jnp.asarray(
            rng.normal(0, 1.0, (k_len, n_len)).astype(np.float16), jnp.bfloat16
        )
        for rhs_qbs in (16, 32, 64, 128, 256, 512):
            blk_scale = jnp.asarray(
                rng.uniform(0.05, 0.25, (k_len // rhs_qbs, n_len)).astype(np.float16),
                jnp.bfloat16,
            )
            slices: list[jax.Array] = []
            for c in range(k_len // 64):
                _append_scaled_rhs_64_chunk(
                    slices,
                    rhs_bf16[c * 64 : (c + 1) * 64],
                    blk_scale,
                    c,
                    rhs_qbs,
                )
            got = np.asarray(jnp.concatenate(slices, axis=0).astype(jnp.float32))
            ref = np.asarray(
                (rhs_bf16 * jnp.repeat(blk_scale, rhs_qbs, axis=0)).astype(jnp.float32)
            )
            self.assertEqual(int(np.isnan(got).sum()), 0)
            self.assertEqual(int((got.view(np.uint32) != ref.view(np.uint32)).sum()), 0)

    def test_w99_fp4_lhs_qbs_neg1_tpu7x_aot_w4a16_lowering(self) -> None:
        """Verify FP4_LHS_QBS=-1 with VECTORIZED_DEQUANT=0/1 lowers bf16-LHS W4A16 on TPU7x."""
        from sglang_tpu.moe.pallas.fused_rs_muse import gmm_fused_rs_nodedup
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        sd = jax.ShapeDtypeStruct

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            topo = topologies.get_topology_desc(
                platform="tpu", topology_name="tpu7x=2x2x1"
            )
            mesh = Mesh(np.array(topo.devices), ("model",))
            ep, e_loc, t_loc, hid, inter = 8, 32, 1024, 8192, 4096
            e_tot, t_tot = ep * e_loc, ep * t_loc
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            sh_t = NamedSharding(mesh, P("model", None))

            p_specs_base = [
                sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
                sd((t_tot, hid), jnp.float32, sharding=sh_t),
                sd((hid,), jnp.float32, sharding=sh_r),
                sd((hid,), jnp.float32, sharding=sh_r),
                sd((hid,), jnp.bfloat16, sharding=sh_r),
                sd((hid, e_tot), jnp.float32, sharding=sh_r),
                sd((e_tot,), jnp.float32, sharding=sh_r),
                sd((hid, inter), jnp.float8_e4m3fn, sharding=sh_r),
                sd((inter,), jnp.float32, sharding=sh_r),
                sd((inter,), jnp.bfloat16, sharding=sh_r),
                sd((e_tot, inter, inter * 2), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_tot, inter, inter), jnp.float4_e2m1fn, sharding=sh_m),
            ]
            p_specs_tail = [
                sd((inter,), jnp.bfloat16, sharding=sh_r),
                sd((ep,), jnp.int32, sharding=sh_m),
                sd((inter, hid), jnp.float8_e4m3fn, sharding=sh_r),
                sd((hid,), jnp.float32, sharding=sh_r),
                sd((hid,), jnp.bfloat16, sharding=sh_r),
                sd((hid,), jnp.float32, sharding=sh_r),
                sd((hid,), jnp.float32, sharding=sh_r),
                sd((hid,), jnp.bfloat16, sharding=sh_r),
                sd((1,), jnp.int32, sharding=sh_r),
            ]
            in_sp = (
                P("model", None),
                P("model", None),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P(),
                P("model"),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
                P(),
            )
            seen_quant_dtypes: list[tuple[object, object]] = []
            orig_inner_kernel = gmm_fused_rs_nodedup.inner_kernel

            def _spy_inner_kernel(*args, **kwargs):
                cfgs = kwargs.get("cfgs")
                if cfgs is not None:
                    seen_quant_dtypes.append(
                        (cfgs.lhs_cfgs.quant_dtype, cfgs.rhs_cfgs.quant_dtype)
                    )
                return orig_inner_kernel(*args, **kwargs)

            with patch.object(gmm_fused_rs_nodedup, "inner_kernel", _spy_inner_kernel):
                for vec_deq, scale_4d in (("0", False), ("0", True), ("1", True)):
                    jax.clear_caches()
                    seen_quant_dtypes.clear()
                    sc_shapes = (
                        ((e_tot, 8, 1, inter * 2), (e_tot, 8, 1, inter))
                        if scale_4d
                        else ((e_tot, 8, inter * 2), (e_tot, 8, inter))
                    )
                    p_specs = (
                        p_specs_base
                        + [
                            sd(sc_shapes[0], jnp.bfloat16, sharding=sh_m),
                            sd(sc_shapes[1], jnp.bfloat16, sharding=sh_m),
                        ]
                        + p_specs_tail
                    )
                    env_m = {
                        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
                        "SGLANG_TPU_MUSE_KERNEL_A1_VARIANT": "v6",
                        "SGLANG_TPU_MUSE_KERNEL_A3_VARIANT": "v16",
                        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
                        "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "0",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "0",
                        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "-1",
                        "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": vec_deq,
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0",
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "0.0",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
                        "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
                        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
                    }
                    with patch.dict(os.environ, env_m, clear=False):
                        lowered = jax.jit(
                            jax.shard_map(
                                lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                                    *a[:22],
                                    valid_tokens=a[22],
                                    mesh=mesh,
                                    router_mode="bf16_pre",
                                    b2_layout="nstream",
                                    hoist_routing=True,
                                    d_layout="4slab",
                                    d_tok_tile=128,
                                    in_shard_map=True,
                                ),
                                mesh=mesh,
                                in_specs=in_sp,
                                out_specs=(
                                    P("model", None),
                                    P("model", None),
                                    P("model", None),
                                    P("model", None),
                                ),
                                check_vma=False,
                            )
                        ).lower(*p_specs)
                        hlo = lowered.as_text()
                    self.assertGreaterEqual(len(seen_quant_dtypes), 2)
                    for lhs_qd, rhs_qd in seen_quant_dtypes:
                        self.assertIsNone(lhs_qd)
                        self.assertEqual(rhs_qd, jnp.float4_e2m1fn)
                    self.assertIn("pallas", hlo)


if __name__ == "__main__":
    unittest.main()
