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
import signal
import subprocess
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

# The reference run took 423 s on the 2026-12-09 nightly; ~120 s more estimated for the NaN run.
register_tpu_ci(est_time=540, suite="nightly-tpu-4-v7", nightly=True, chips=4)


def _stop(proc: subprocess.Popen) -> str:
    """Stops a timed-out worker run (a session leader) and returns its output."""
    # SIGTERM, not SIGKILL: torchrun then stops its workers, each in a session of its own,
    # which would otherwise outlive it and keep the TPU.
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        return proc.communicate(timeout=60)[0]
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        return proc.communicate()[0]


class TestMuseMegakernelNumerics(CustomTestCase):
    def _run_worker(self, args: tuple, timeout: int) -> None:
        repo_root = Path(__file__).resolve().parents[4]
        worker = repo_root / "test/manual/tpu/test_muse_megakernel_numerics.py"
        command = "\n".join(
            (
                "eval $(python3 -m torch.tpu.distributed)",
                "export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE",
                f'torchrun --nproc_per_node="$WORLD_SIZE" '
                f"{shlex.join((str(worker), *args))}",
            )
        )
        env = os.environ.copy()
        for name in ("RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE"):
            env.pop(name, None)
        # The inductor/AOT cache key misses Pallas kernel bodies: a cached executable of an
        # older kernel would be replayed.
        env.pop("SGLANG_CACHE_DIR", None)
        env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
        proc = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=repo_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            out = proc.communicate(timeout=timeout)[0]
        except subprocess.TimeoutExpired:
            out = _stop(proc)
            self.fail(
                f"Muse megakernel numerics timed out after {timeout} s:\n{out[-5000:]}"
            )
        report = "\n".join(line for line in out.splitlines() if "MK_NUMERICS" in line)
        self.assertEqual(proc.returncode, 0, f"worker failed:\n{report}\n{out[-5000:]}")
        self.assertIn("MK_NUMERICS_PASS", report, report)
        self.assertEqual(report.count("MK_NUMERICS_DONE"), 8, report)

    def test_kernel_matches_reference_decoder(self):
        self._run_worker((), timeout=1500)

    def test_step_without_valid_expert_finishes(self):
        """A step whose live rows are all NaN (no layer has a valid expert) must finish,
        with those rows NaN and the ranks identical."""
        self._run_worker(("--cases", "--nan"), timeout=300)


if __name__ == "__main__":
    unittest.main()
