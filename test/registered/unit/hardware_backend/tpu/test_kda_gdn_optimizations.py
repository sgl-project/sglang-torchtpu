# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for KDA layout packing, aligned qkvbfg split hook, and
small-M FP8 linear eligibility bounds."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.kda_weights import enable_aligned_glm5_next_qkvbfg_split
from sglang_tpu.kda_layout import kda_packed_weights_shape, pack_kda_weights

try:
    from sglang_tpu.kernels import fp8_linear_small_m

    _HAS_JAX = True
except Exception:
    _HAS_JAX = False

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestKdaLayoutAndHook(CustomTestCase):
    def test_enable_aligned_qkvbfg_split_sets_attribute(self):
        mod = SimpleNamespace()
        args, kwargs = enable_aligned_glm5_next_qkvbfg_split(mod, 1, x=2)
        self.assertTrue(mod._avoid_unaligned_qkvbfg_fusion)
        self.assertEqual(args, (mod, 1))
        self.assertEqual(kwargs, {"x": 2})

    def test_pack_kda_weights_with_and_without_onorm(self):
        num_v_heads = 8
        head_k_dim = 128
        conv_dim = 3 * num_v_heads * head_k_dim
        conv_w = torch.randn(conv_dim, 1, 4, dtype=torch.bfloat16)
        dt_bias = torch.randn(num_v_heads * head_k_dim, dtype=torch.float32)
        a_log = torch.randn(num_v_heads, dtype=torch.float32)
        onorm_w = torch.randn(head_k_dim, dtype=torch.float32)

        plain = pack_kda_weights(conv_w, dt_bias, a_log, num_v_heads, head_k_dim)
        fused = pack_kda_weights(
            conv_w, dt_bias, a_log, num_v_heads, head_k_dim, onorm_weight=onorm_w
        )
        self.assertEqual(
            tuple(plain.shape),
            kda_packed_weights_shape(
                conv_dim, 4, num_v_heads, head_k_dim, has_onorm=False
            ),
        )
        self.assertEqual(
            tuple(fused.shape),
            kda_packed_weights_shape(
                conv_dim, 4, num_v_heads, head_k_dim, has_onorm=True
            ),
        )
        self.assertEqual(plain.dtype, torch.float32)
        self.assertEqual(fused.dtype, torch.float32)


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class TestFp8LinearSmallM(CustomTestCase):
    def test_supports_token_cap_and_alignment(self):
        self.assertTrue(fp8_linear_small_m.supports(1, 4096, 512))
        self.assertTrue(
            fp8_linear_small_m.supports(fp8_linear_small_m.MAX_TOKENS, 4096, 512)
        )
        self.assertFalse(
            fp8_linear_small_m.supports(fp8_linear_small_m.MAX_TOKENS + 1, 4096, 512)
        )
        self.assertFalse(fp8_linear_small_m.supports(0, 4096, 512))
        self.assertFalse(fp8_linear_small_m.supports(8, 100, 512))


if __name__ == "__main__":
    unittest.main()
