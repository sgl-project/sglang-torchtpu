"""Every rendered TPU CI JobSet must default to Mode B (SGLANG_PLATFORM=tpu_oot)."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SETTING = "SGLANG_PLATFORM"


class TestPlatformMode(unittest.TestCase):
    def pod_platforms(self, renderer, *args):
        result = subprocess.run(
            [sys.executable, str(ROOT / renderer), "--image", "test:image", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        document = yaml.safe_load(result.stdout)
        values = []
        for role in document["spec"]["replicatedJobs"]:
            pod = role["template"]["spec"]["template"]["spec"]
            script = pod["containers"][0]["args"][0]
            exports = "\n".join(
                line
                for line in script.splitlines()
                if line.strip().startswith("export ") and SETTING in line
            )
            env = dict(os.environ)
            env.pop(SETTING, None)
            output = subprocess.check_output(
                ["bash", "-uc", exports + '\nprintf "%s" "${' + SETTING + ':-}"'],
                env=env,
                text=True,
            )
            values.append(output)
        return values

    def test_in_project_modes_default_to_tpu_oot_and_honor_override(self):
        renderer = ".github/tpu-ci/render_jobset.py"
        modes = (
            ("--suite", "nightly-tpu-4-v7"),
            ("--launch-script", "recipe/test.sh", "--files", "test.py", "--hosts", "2"),
            (
                "--exec",
                "true",
                "--files",
                "test.py",
                "--pd-prefill-hosts",
                "1",
                "--pd-decode-hosts",
                "1",
            ),
        )
        for mode in modes:
            expected_roles = 2 if "--exec" in mode else 1
            with self.subTest(mode=mode, platform="default"):
                self.assertEqual(
                    self.pod_platforms(renderer, *mode), ["tpu_oot"] * expected_roles
                )
            with self.subTest(mode=mode, platform="tpu"):
                self.assertEqual(
                    self.pod_platforms(renderer, *mode, "--platform", "tpu"),
                    ["tpu"] * expected_roles,
                )

    def test_external_modes_default_to_tpu_oot_and_honor_override(self):
        renderer = ".github/tpu-ci/external/render_external_jobset.py"
        for mode in ("self", "launch", "exec", "pd"):
            group = {
                "suite": "external-nightly-1host"
                if mode == "self"
                else "external-nightly-2x2x2",
                "mode": mode,
                "run_name": "platform-mode-test",
                "files": "test.py",
                "timeout_per_file": 3600,
                "launch_script": "recipe/test.sh",
                "prefill_hosts": 1,
                "decode_hosts": 1,
            }
            expected_roles = 2 if mode == "pd" else 1
            base_args = ("--nodepool", "test-pool", "--group", json.dumps(group))
            with self.subTest(mode=mode, platform="default"):
                self.assertEqual(
                    self.pod_platforms(renderer, *base_args),
                    ["tpu_oot"] * expected_roles,
                )
            with self.subTest(mode=mode, platform="tpu"):
                self.assertEqual(
                    self.pod_platforms(renderer, *base_args, "--platform", "tpu"),
                    ["tpu"] * expected_roles,
                )


if __name__ == "__main__":
    unittest.main()
