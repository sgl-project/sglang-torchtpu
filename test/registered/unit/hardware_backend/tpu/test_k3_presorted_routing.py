"""The decode router's presorted top-16 (decode_megakernel._presorted_route_selections):
its seven-input sorting network must sort every input (the 0-1 principle: all
128 binary inputs)."""

import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

# Needs jax (the decode megakernel module), which the CPU runners do not
# install: the TPU nightly runs it.
register_tpu_ci(
    est_time=30,
    suite="nightly-tpu-4-v7",
    nightly=True,
    chips=1,
    labels=["singlehost", "kimi-k3", "k3-programs"],
)


class TestSortingNetwork(CustomTestCase):
    def test_sorts_every_binary_input(self):
        from sglang_tpu.k3_programs.kimi_k3.kernels import decode_megakernel as dmk

        for word in range(128):
            values = [(word >> bit) & 1 for bit in range(7)]
            for first, second in dmk.SORT_SEVEN:
                if values[second] > values[first]:
                    values[first], values[second] = values[second], values[first]
            self.assertEqual(values, sorted(values, reverse=True), word)


if __name__ == "__main__":
    unittest.main()
