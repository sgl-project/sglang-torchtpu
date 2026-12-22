"""Unit tests for FP8 KV clamping in `sglang_tpu.kv_fused_rope_write` (CPU)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import importlib.util
import unittest

import torch

from sglang.test.test_utils import CustomTestCase

_HAS_JAX = importlib.util.find_spec("jax") is not None


@unittest.skipUnless(_HAS_JAX, "sglang_tpu.kv_fused_rope_write requires JAX")
class TestFusedRopeWriteKvFp8Clamp(CustomTestCase):
    def test_fp8_e4m3fn_clamps_out_of_range_values_to_finite_bounds(self):
        """Values outside [-448, 448] clamp to finite fp8_e4m3fn extrema instead of NaN."""
        from sglang_tpu.kv_fused_rope_write import fused_rope_write_kv_ref

        num_layers, num_tokens, heads, head_dim = 1, 4, 2, 8
        packing = 4  # 32-bit packing for 1-byte fp8
        packed = (2 * heads + packing - 1) // packing
        buf = torch.zeros((2, 4, packed, packing, head_dim), dtype=torch.float8_e4m3fn)

        # cos=1, sin=0 -> rotated == k; inject values well beyond +/-448.
        k = torch.full(
            (num_layers, num_tokens, heads, head_dim), 1000.0, dtype=torch.bfloat16
        )
        v = torch.full(
            (num_layers, num_tokens, heads, head_dim), -1000.0, dtype=torch.bfloat16
        )
        cos = torch.ones((num_tokens, head_dim // 2), dtype=torch.bfloat16)
        sin = torch.zeros((num_tokens, head_dim // 2), dtype=torch.bfloat16)
        loc = torch.arange(num_tokens, dtype=torch.int64)

        fused_rope_write_kv_ref(loc=loc, k=k, v=v, cos=cos, sin=sin, kv_bufs=[buf])

        written = buf.flatten(0, 1)[loc].float()
        finfo = torch.finfo(torch.float8_e4m3fn)
        self.assertTrue(bool(torch.all(torch.isfinite(written))))
        self.assertEqual(float(written.max()), finfo.max)
        self.assertEqual(float(written.min()), finfo.min)


if __name__ == "__main__":
    unittest.main()
