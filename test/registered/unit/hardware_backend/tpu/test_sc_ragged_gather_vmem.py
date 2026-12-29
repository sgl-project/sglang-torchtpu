"""CPU unit tests for SparseCore ragged-gather VMEM tile sizing across TPU gens."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_tpu_info(generation: int, num_lanes: int, vmem_kib: int):
    return SimpleNamespace(
        generation=generation,
        sparse_core=SimpleNamespace(
            num_lanes=num_lanes,
            vmem_capacity_bytes=vmem_kib * 1024,
        ),
    )


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestSparseCoreRaggedGatherVmem(CustomTestCase):
    def test_ragged_gather_v2_col_size_by_generation(self):
        from sglang_tpu.moe.pallas.sparse_core import ragged_gather_v2 as mod

        cases = [
            # (generation, num_lanes, vmem_kib, hidden_size, packing, expected_col)
            (5, 8, 512, 8192, 2, 1024),
            (6, 8, 256, 8192, 2, 2048),
            (7, 16, 512, 8192, 2, 2048),
            (8, 16, 256, 8192, 2, 1024),
            (8, 16, 512, 8192, 2, 2048),
            (9, 16, 256, 8192, 2, 512),  # unmapped generation falls back to 128 KiB
        ]
        for gen, lanes, vmem_kib, hidden, packing, expected in cases:
            with (
                self.subTest(gen=gen, vmem_kib=vmem_kib),
                mock.patch.object(
                    mod.pltpu,
                    "get_tpu_info",
                    return_value=_fake_tpu_info(gen, lanes, vmem_kib),
                ),
            ):
                self.assertEqual(mod.calculate_col_size(hidden, packing), expected)

    def test_ragged_gather_reduce_v2_col_chunk_size_by_generation(self):
        from sglang_tpu.moe.pallas.sparse_core import ragged_gather_reduce_v2 as mod

        cases = [
            # (generation, num_lanes, vmem_kib, col_size, expected_chunk)
            (5, 8, 512, 2048, 1024),
            (6, 8, 256, 2048, 1024),
            (7, 16, 512, 2048, 1024),
            (8, 16, 128, 2048, 512),
            (8, 16, 256, 2048, 1024),
            (8, 16, 512, 2048, 1024),
            (9, 16, 256, 2048, 512),  # unmapped generation falls back to 128 KiB
        ]
        for gen, lanes, vmem_kib, col_size, expected in cases:
            with (
                self.subTest(gen=gen, vmem_kib=vmem_kib),
                mock.patch.object(
                    mod.pltpu,
                    "get_tpu_info",
                    return_value=_fake_tpu_info(gen, lanes, vmem_kib),
                ),
            ):
                self.assertEqual(
                    mod._calculate_col_chunk_size(col_size, lanes), expected
                )


if __name__ == "__main__":
    unittest.main()
