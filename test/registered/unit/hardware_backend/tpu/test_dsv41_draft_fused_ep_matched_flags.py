# SPDX-License-Identifier: Apache-2.0
"""The matched draft MoE's precision-sensitive CPU tests under controlled XLA
flags: each file runs in a fresh process with the default flags (any
--xla_allow_excess_precision setting stripped from the inherited XLA_FLAGS) and
again with --xla_allow_excess_precision=false, so neither collection order nor
an inherited environment can collapse the two configurations into one. Every
run must pass with nothing skipped. (The expert-body file turns excess precision
off itself in both: the body is a Mosaic kernel on the TPU, whose BF16 converts
are explicit.)

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=600, suite="stage-a-test-tpu-unit", chips=1)

HERE = Path(__file__).resolve().parent
FILES = (
    "test_dsv41_draft_fused_ep_matched_precision.py",
    "test_dsv41_draft_moe_matched_ref.py",
    "test_dsv41_draft_fused_ep_matched_body.py",
    "test_dsv41_draft_fused_ep_matched_op.py",
)
FLAG = "--xla_allow_excess_precision"
CONFIGS = {"default": None, "excess_precision_off": f"{FLAG}=false"}


def _xla_flags(extra):
    inherited = os.environ.get("XLA_FLAGS", "")
    kept = [f for f in inherited.split() if not f.startswith(FLAG)]
    return " ".join(kept + ([extra] if extra else []))


@pytest.mark.parametrize("config", sorted(CONFIGS))
@pytest.mark.parametrize("name", FILES)
def test_file_under_flags(name, config):
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS=_xla_flags(CONFIGS[config]))
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(HERE / name)],
        cwd=HERE,
        env=env,
        capture_output=True,
        text=True,
        timeout=1500,
    )  # fmt: skip
    tail = run.stdout[-3000:] + run.stderr[-1500:]
    assert run.returncode == 0, tail
    summary = run.stdout.strip().splitlines()[-1]
    assert re.search(r"\d+ passed", summary), tail
    assert "skipped" not in summary and "deselected" not in summary, summary


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
