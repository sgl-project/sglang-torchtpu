"""SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND: extend-sized planned publishes take the SC pack
(up to SC_PACK_EXTEND_MAX_ROWS rows) only with SWA_SC_PACK; off, the 128-row gate."""

import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41.kernels import paged_swa

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "pack, extend, rows, used",
    [
        (True, False, 128, True),
        (True, False, 1024, False),
        (True, True, 1024, True),
        (True, True, 4096, True),
        (True, True, 4097, False),
        (False, True, 1024, False),
    ],
)
def test_sc_pack_gate(monkeypatch, pack, extend, rows, used):
    monkeypatch.setenv("SGLANG_TPU_DSV41_SWA_SC_PACK", "1" if pack else "0")
    monkeypatch.setenv("SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND", "1" if extend else "0")
    assert paged_swa._sc_pack(rows) is used


def test_extend_flag_default_off(monkeypatch):
    monkeypatch.delenv("SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND", raising=False)
    assert not paged_swa._sc_pack_extend()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
