"""Per-executable XLA options of the K3 decode steps (DecodeOps._compiler_options)."""

import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

# Needs jax and torch_tpu, which the CPU runners do not install; the TPU unit
# stage's time budget is spent, so test_k3_programs_nightly.py runs it in the
# TPU nightly.
register_tpu_ci(
    est_time=20,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

from sglang_tpu.k3_programs.kimi_k3.decode_ops import DecodeOps  # noqa: E402


class TestDecodeCompilerOptions(CustomTestCase):
    def test_eight_and_sixteen_row_steps(self):
        want = {
            "xla_tpu_enable_deduplicated_calls": "DISABLED",
            "xla_tpu_enable_sparse_core_collective_offload_all_reduce": "false",
        }
        for rows in (8, 16):
            self.assertEqual(DecodeOps._compiler_options(rows), want, rows)
        for rows in (1, 2, 4):
            self.assertEqual(DecodeOps._compiler_options(rows), {}, rows)


if __name__ == "__main__":
    unittest.main()
