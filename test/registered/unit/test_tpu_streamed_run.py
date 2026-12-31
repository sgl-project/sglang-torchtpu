"""Unit tests for run_streamed, through which TPU nightly wrappers run their workers.

* a line reaches stdout while the worker is still running, so a CI deadline that kills
  the pod leaves the worker's progress in the log;
* at its timeout the whole worker tree dies, grandchildren included, and the output
  printed so far is still returned;
* bytes that are not UTF-8 do not stop the echo, which would leave the worker blocked
  on a full pipe.
"""

import contextlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest

import psutil

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.testing.utils.streamed_run import run_streamed

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _is_running(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class TestRunStreamed(CustomTestCase):
    def test_line_is_echoed_before_the_worker_exits(self):
        with tempfile.TemporaryDirectory() as tmp:
            release = os.path.join(tmp, "release")
            # The worker prints, then waits until the test has seen that line.
            script = (
                f"echo first; while [ ! -e {release} ]; do sleep 0.05; done; "
                "echo second"
            )
            echoed = io.StringIO()
            result = []
            with contextlib.redirect_stdout(echoed):
                runner = threading.Thread(
                    target=lambda: result.append(
                        run_streamed(
                            ["bash", "-c", script],
                            cwd=tmp,
                            env=dict(os.environ),
                            timeout=20,
                        )
                    )
                )
                runner.start()
                deadline = time.monotonic() + 15
                while "first" not in echoed.getvalue() and time.monotonic() < deadline:
                    time.sleep(0.05)
                seen_while_running = "first" in echoed.getvalue()
                open(release, "w").close()
                runner.join()
        self.assertTrue(seen_while_running, echoed.getvalue())
        self.assertEqual(result, [(0, "first\nsecond\n")])

    def test_timeout_kills_the_worker_tree_and_keeps_its_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "grandchild.pid")
            spawn = (
                "import subprocess, sys; "
                "p = subprocess.Popen(['sleep', '300']); "
                f"open({pid_file!r}, 'w').write(str(p.pid)); "
                "print('spawned', flush=True); p.wait()"
            )
            script = f'echo started; {sys.executable} -c "{spawn}"; echo never'
            returncode, output = run_streamed(
                ["bash", "-c", script], cwd=tmp, env=dict(os.environ), timeout=3
            )
            with open(pid_file) as f:
                grandchild = int(f.read())
        self.assertIsNone(returncode)
        self.assertIn("started", output)
        self.assertIn("spawned", output)
        self.assertNotIn("never", output)
        self.assertFalse(_is_running(grandchild), f"{grandchild} outlived the timeout")

    def test_invalid_utf8_does_not_stall_the_worker(self):
        # 1 MiB after the bad bytes overflows the pipe if the echo stops reading.
        script = (
            r"printf 'bad \xff\xfe\n'; "
            r"head -c 1048576 /dev/zero | tr '\0' x; echo; echo END"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            returncode, output = run_streamed(
                ["bash", "-c", script], cwd="/", env=dict(os.environ), timeout=30
            )
        self.assertEqual(returncode, 0)
        self.assertTrue(output.endswith("END\n"), output[-80:])


if __name__ == "__main__":
    unittest.main()
