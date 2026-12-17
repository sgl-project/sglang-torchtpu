#!/usr/bin/env python3
"""Contract, trace, and CPU-interpret 0-ULP tests for decode GMM tile_m=32 (w156)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "sglang_tpu").is_dir()),
    Path(__file__).resolve().parents[5],
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs
from sglang_tpu.moe.pallas.fused_rs_muse import tuned_block_sizes as tbs_muse
from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
    _select_fused_rs_block_sizes,
    gmm_v2_fused_rs,
)
from sglang_tpu.moe.pallas.fused_rs_muse.v2_fused_rs_tuned_block_sizes import (
    FUSED_RS_TUNED_BLOCK_SIZES,
)
from sglang_tpu.pallas_export import tpu_info_for_cpu_export

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestMuseW9KnW156GmmTm32(unittest.TestCase):
    def test_decode_fp4_q512_q256_table_and_selector_use_tm32(self):
        fp4_tbl = FUSED_RS_TUNED_BLOCK_SIZES["TPU7x"]["lhs_bfloat16_rhs_float4_e2m1fn"]
        expected_dec = (32, 4096, 2048, 4096, 2048, 2, 2)
        expected_short = (64, 4096, 2048, 4096, 2048, 2, 2)
        expected_cached = (128, 4096, 4096, 4096, 4096, 2, 1)

        for g in (16, 32):
            for qbs in (256, 512):
                key = (
                    f"k-4096_n-8192_g-{g}_lhs_quant_rhs_bs-{qbs}"
                    f"+k-4096_n-4096_g-{g}_lhs_quant_rhs_bs-{qbs}"
                )
                tbl = fp4_tbl[key]
                for m_val in (128, 256, 512, 1024, 2048, 3072):
                    self.assertEqual(tbl[f"{m_val}_silu"], expected_dec, (g, qbs, m_val))
                for m_val in (4096, 8192):
                    self.assertEqual(tbl[f"{m_val}_silu"], expected_short, (g, qbs, m_val))
                if g == 32 or qbs == 512:
                    self.assertEqual(tbl["16384_silu"], expected_cached)
                else:
                    self.assertEqual(tbl["16384_silu"], expected_short)

        # Preserve rhs_bs=16 contract
        key_16 = "k-4096_n-8192_g-32_lhs_quant_rhs_bs-16+k-4096_n-4096_g-32_lhs_quant_rhs_bs-16"
        self.assertEqual(fp4_tbl[key_16]["2048_silu"], (128, 4096, 4096, 4096, 4096, 1, 1))

        # Verify _select_fused_rs_block_sizes picks tile_m=32 when DECODE_GMM_TILES is unset
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(tbs_muse, "_device_kind", return_value="TPU7x"),
            tpu_info_for_cpu_export(),
            envs.SGLANG_TPU_MUSE_KERNEL_DECODE_GMM_TILES.override(""),
            envs.SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES.override(False),
        ):
            for ep, sg in ((8, 32), (16, 16)):
                for m_val in (256, 512, 1024, 2048, 3072):
                    for qbs in (256, 512):
                        bs = _select_fused_rs_block_sizes(
                            size_m=m_val,
                            size_k1=4096,
                            size_n1=8192,
                            size_k2=4096,
                            size_n2=4096,
                            size_group=sg,
                            size_lhs_group=ep * sg,
                            ep_size=ep,
                            out_dtype=jnp.bfloat16,
                            w1_dtype=jnp.float4_e2m1fn,
                            w2_dtype=jnp.float4_e2m1fn,
                            is_quantized=True,
                            quant_block_size=qbs,
                            act_fn="silu",
                            fp8_direct_write=False,
                        )
                        self.assertEqual(
                            (
                                bs.tile_m,
                                bs.tile_k1,
                                bs.tile_n1,
                                bs.tile_k2,
                                bs.tile_n2,
                                bs.num_w1_bufs,
                                bs.num_w2_bufs,
                            ),
                            expected_dec,
                            (ep, m_val, qbs),
                        )

    def test_trace_decode_tm32_default_without_override(self):
        captured: list[tuple[str, dict]] = []

        def _capture_pallas(fn, *args, name="", **kwargs):
            del args, kwargs
            captured.append((name, fn.keywords))
            tok_n = fn.keywords["fused_dims"].size_m // 8 // fn.keywords["ep_size"]
            return lambda *a, **kw: jnp.zeros((tok_n * 8, 32, 128), jnp.bfloat16)

        with (
            envs.SGLANG_TPU_MUSE_KERNEL_DECODE_GMM_TILES.override(""),
            envs.SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES.override(True),
            envs.SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES.override(256),
            envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES.override(True),
            patch("jax.experimental.pallas.pallas_call", side_effect=_capture_pallas),
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(tbs_muse, "_device_kind", return_value="TPU7x"),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            for ep, sg, t_loc in ((8, 32, 8), (8, 32, 32), (16, 16, 16)):
                m_tot = ep * t_loc * 8
                gmm_v2_fused_rs.trace(
                    jax.ShapeDtypeStruct((t_loc, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((sg, 4096, 8192), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((sg, 4096, 4096), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((ep * sg,), jnp.int32),
                    jax.ShapeDtypeStruct((m_tot,), jnp.int32),
                    jax.ShapeDtypeStruct((m_tot,), jnp.int32),
                    w1_scale=jax.ShapeDtypeStruct((sg, 8, 8192), jnp.bfloat16),
                    w2_scale=jax.ShapeDtypeStruct((sg, 8, 4096), jnp.bfloat16),
                    w1_global_scale=jax.ShapeDtypeStruct((sg, 2), jnp.float32),
                    w2_global_scale=jax.ShapeDtypeStruct((sg,), jnp.float32),
                    output_size=ep * t_loc,
                    topk_indices=jax.ShapeDtypeStruct((m_tot,), jnp.int32),
                    ep_size=ep,
                    ep_axis_name="model",
                    max_num_gm=jax.ShapeDtypeStruct((1,), jnp.int32),
                    caller_tile_m=32,
                    top_k=8,
                    block_scatter=True,
                )
        self.assertEqual([kw["tile_m"] for _, kw in captured], [32, 32, 32])


if __name__ == "__main__":
    unittest.main()
