"""The TPU compressed-KV FP4 replacement equals the reference bit for bit.

E2M1 midpoint ties must go to the even code, small negatives to -0. Pure CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest

import torch

from sglang.kernels.ops.quantization.fp4_fake_quant import (
    fake_quant_compressed_kv as reference,
)
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.fp4_kv_exact import fake_quant_compressed_kv


def _random_rows() -> torch.Tensor:
    """bf16 rows whose 16-wide blocks span the E4M3 scale clamps."""
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(512, 512, generator=generator)
    exponents = torch.randint(-12, 6, (512, 32, 1), generator=generator)
    values = (values.unflatten(-1, (-1, 16)) * 10.0**exponents).flatten(-2)
    values[0] = 0
    return values.to(torch.bfloat16)


def _tie_rows() -> torch.Tensor:
    """Every E2M1 midpoint times its block's E4M3 scale, both signs."""
    scales = torch.tensor([2.0**-9, 0.0390625, 0.875, 1.25, 3.25, 13.0, 104.0, 448.0])
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    pattern = torch.cat([torch.tensor([6.0]), midpoints, -midpoints, torch.zeros(1)])
    return (scales[:, None] * pattern).reshape(1, -1).to(torch.bfloat16)


class TestFp4KvExact(CustomTestCase):
    def test_matches_reference_bitwise(self):
        for name, rows in (("random", _random_rows()), ("ties", _tie_rows())):
            with self.subTest(rows=name):
                expected = reference(rows)
                actual = fake_quant_compressed_kv(rows)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )

    def test_ties_round_to_even(self):
        rows = torch.tensor([[6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] * 2])
        expected = [6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0] * 2
        self.assertEqual(fake_quant_compressed_kv(rows)[0].tolist(), expected)


if __name__ == "__main__":
    unittest.main()
