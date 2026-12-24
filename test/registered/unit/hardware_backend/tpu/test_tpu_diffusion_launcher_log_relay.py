"""benchmark/tpu/diffusion/launch.sh gives the server a pipe when its log is a file.

Each video request starts an ffmpeg child that closes the stdout and stderr it
inherits. On GCS FUSE every close of the log file uploads the whole file again,
so the launcher hands a file-backed stdout or stderr to a relay process.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from sglang.test.test_utils import CustomTestCase

LAUNCH = Path(__file__).resolve().parents[5] / "benchmark/tpu/diffusion/launch.sh"

# Stands in for python3: records what its stdout and stderr are, then writes to both.
FAKE_PYTHON = """#!/usr/bin/env bash
printf '%s %s\\n' "$(readlink /proc/$$/fd/1)" "$(readlink /proc/$$/fd/2)" > "$PROBE_OUT"
echo server-out
echo server-err >&2
"""


class TestDiffusionLauncherLogRelay(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        fake = self.dir / "python3"
        fake.write_text(FAKE_PYTHON)
        fake.chmod(0o755)
        self.probe = self.dir / "probe"
        self.env = {
            **os.environ,
            "PATH": f"{self.dir}:{os.environ['PATH']}",
            "MODEL": "dummy",
            "PROBE_OUT": str(self.probe),
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _wait_for(self, path: Path, *lines: str) -> str:
        # The relay exits on its own once the server's last writer closes the pipe.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            text = path.read_text()
            if all(line in text for line in lines):
                return text
            time.sleep(0.05)
        self.fail(f"{path} never got {lines}: {path.read_text()!r}")

    def test_one_relay_for_a_shared_log_file(self):
        log = self.dir / "server.log"
        with open(log, "w") as f:
            subprocess.run(
                ["bash", str(LAUNCH)],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=self.env,
                check=True,
            )
        out, err = self.probe.read_text().split()
        self.assertTrue(out.startswith("pipe:"), out)
        self.assertEqual(out, err)
        self.assertEqual(
            self._wait_for(log, "server-out", "server-err"),
            "server-out\nserver-err\n",
        )

    def test_a_pipe_is_left_alone(self):
        log = self.dir / "server.err"
        with open(log, "w") as f:
            proc = subprocess.Popen(
                ["bash", str(LAUNCH)],
                stdout=subprocess.PIPE,
                stderr=f,
                env=self.env,
            )
            pipe = f"pipe:[{os.fstat(proc.stdout.fileno()).st_ino}]"
            stdout, _ = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 0)
        out, err = self.probe.read_text().split()
        self.assertEqual(out, pipe)
        self.assertTrue(err.startswith("pipe:"), err)
        self.assertNotEqual(err, pipe)
        self.assertEqual(stdout, b"server-out\n")
        self.assertEqual(self._wait_for(log, "server-err"), "server-err\n")


if __name__ == "__main__":
    unittest.main()
