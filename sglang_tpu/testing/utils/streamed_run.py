"""Run a test's worker subprocess and echo its output while it runs."""

import subprocess
import sys
import threading
from pathlib import Path

from sglang.srt.utils import kill_process_tree

# Bounded, so a descendant that survives the kill and keeps the pipe open cannot hang us.
_READER_JOIN_TIMEOUT_S = 60


def run_streamed(
    argv: list[str], *, cwd: Path | str, env: dict[str, str], timeout: float
) -> tuple[int | None, str]:
    """Run argv with stderr merged into stdout, echoing each line as it arrives.

    Returns the exit code (None if killed at `timeout` seconds) and the whole output.
    """
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # A decode error would end the reader, leaving the worker blocked on a full pipe.
        errors="replace",
    )
    lines = []

    def _echo():
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)

    reader = threading.Thread(target=_echo, daemon=True)
    reader.start()
    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_process_tree(process.pid)
        process.wait()
        returncode = None
    reader.join(timeout=_READER_JOIN_TIMEOUT_S)
    # Closing the pipe under a still-blocked reader would wait on that read.
    if not reader.is_alive():
        process.stdout.close()
    return returncode, "".join(lines)
