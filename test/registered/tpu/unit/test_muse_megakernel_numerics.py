# SPDX-License-Identifier: Apache-2.0

"""TP8 numerics of the Muse Spark megakernel against a teacher-forced CPU reference.

The worker (test/manual/tpu/test_muse_megakernel_numerics.py) runs the compiled op on random
serving-layout weights over fused-bf16, SAL-bf16 and SAL-fp8 KV pools, decode and verify
steps, short, 20k and 70k (past the KV ring) contexts, and checks every layer's residual
stream, the KV rows the step writes, the final norm, routing (near-ties excepted) and that
exact-by-construction MKConfig flags leave the outputs bit-identical.
"""

import os
import shlex
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.testing.utils.streamed_run import run_streamed

register_tpu_ci(est_time=420, suite="nightly-tpu-4-v7", nightly=True, chips=4)


class TestMuseMegakernelNumerics(CustomTestCase):
    def test_kernel_matches_reference_decoder(self):
        repo_root = Path(__file__).resolve().parents[4]
        worker = repo_root / "test/manual/tpu/test_muse_megakernel_numerics.py"
        command = "\n".join(
            (
                "eval $(python3 -m torch.tpu.distributed)",
                "export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE",
                f'torchrun --nproc_per_node="$WORLD_SIZE" {shlex.quote(str(worker))}',
            )
        )
        env = os.environ.copy()
        for name in ("RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE"):
            env.pop(name, None)
        # The inductor/AOT cache key misses Pallas kernel bodies: a cached executable of an
        # older kernel would be replayed.
        env.pop("SGLANG_CACHE_DIR", None)
        env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
        # Streamed: a CI deadline that kills the pod still leaves the progress in the log.
        returncode, output = run_streamed(
            ["bash", "-lc", command], cwd=repo_root, env=env, timeout=1500
        )
        report = "\n".join(
            line for line in output.splitlines() if "MK_NUMERICS" in line
        )
        self.assertIsNotNone(
            returncode, f"Muse megakernel numerics timed out:\n{report}"
        )
        self.assertEqual(returncode, 0, f"worker failed:\n{report}")
        self.assertIn("MK_NUMERICS_PASS", report, report)
        self.assertEqual(report.count("MK_NUMERICS_DONE"), 8, report)


if __name__ == "__main__":
    unittest.main()
