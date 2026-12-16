"""Verify PSA-restricted JobSet rendering and guardrails for --fork mode."""

import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
FORK_IMAGE = (
    "us-central1-docker.pkg.dev/sglang-torchtpu/"
    "sglang-torchtpu-ci-fork/sglang-tpu@sha256:" + "a" * 64
)


class TestRenderJobsetFork(unittest.TestCase):
    def _run_renderer(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                ".github/tpu-ci/render_jobset.py",
                "--tests-dir",
                ".github/tpu-ci/tests",
                *args,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    def test_renders_psa_restricted_fork_jobset(self):
        res = self._run_renderer(
            "--fork",
            "--image",
            FORK_IMAGE,
            "--suite",
            "stage-b-test-tpu-4-v7",
            "--platform",
            "tpu_oot",
            "--tpu-chip-workers",
            "4",
            "--execution-budget-minutes",
            "35",
            "--persistent-tier3",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("${", res.stdout)

        doc = yaml.safe_load(res.stdout)
        self.assertEqual(doc["metadata"]["namespace"], "tpu-ci-fork")
        self.assertEqual(
            doc["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "tpu-fork-1h"
        )

        job_spec = doc["spec"]["replicatedJobs"][0]["template"]["spec"]
        self.assertLessEqual(job_spec["activeDeadlineSeconds"], 5400)

        pod_spec = job_spec["template"]["spec"]
        self.assertIs(pod_spec["automountServiceAccountToken"], False)
        self.assertEqual(pod_spec["serviceAccountName"], "fork-runner")
        self.assertIs(pod_spec["securityContext"]["runAsNonRoot"], True)
        self.assertEqual(pod_spec["securityContext"]["runAsUser"], 1000)

        ctr = pod_spec["containers"][0]
        self.assertEqual(ctr["image"], FORK_IMAGE)
        self.assertIs(ctr["securityContext"]["privileged"], False)
        self.assertIs(ctr["securityContext"]["allowPrivilegeEscalation"], False)
        self.assertEqual(ctr["securityContext"]["capabilities"]["drop"], ["ALL"])
        self.assertNotIn("env", ctr)

    def test_rejects_non_fork_image_and_multihost_modes(self):
        bad_img = FORK_IMAGE.replace("-ci-fork/", "-ci/")
        res = self._run_renderer(
            "--fork", "--image", bad_img, "--suite", "stage-a-test-tpu-unit"
        )
        self.assertNotEqual(res.returncode, 0)

        res_mh = self._run_renderer(
            "--fork",
            "--image",
            FORK_IMAGE,
            "--launch-script",
            "foo.sh",
            "--files",
            "a.py",
            "--hosts",
            "2",
        )
        self.assertNotEqual(res_mh.returncode, 0)


if __name__ == "__main__":
    unittest.main()
