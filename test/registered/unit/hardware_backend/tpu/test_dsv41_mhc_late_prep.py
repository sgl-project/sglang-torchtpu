"""SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE: mHC seam calls of >= 2048 rows skip early
gate preparation; smaller calls and the flag-off default keep it."""

import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as seam

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV = "SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE"


@pytest.mark.parametrize("rows", [16, 128, 1024, 2047, 2048, 4096])
def test_off_always_prepares_early(monkeypatch, rows):
    monkeypatch.delenv(ENV, raising=False)
    assert seam._early_prep(rows)


@pytest.mark.parametrize(
    "rows, early",
    [(128, True), (1024, True), (2047, True), (2048, False), (4096, False)],
)
def test_on_skips_early_prep_from_2048_rows(monkeypatch, rows, early):
    monkeypatch.setenv(ENV, "1")
    assert seam._early_prep(rows) is early


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
