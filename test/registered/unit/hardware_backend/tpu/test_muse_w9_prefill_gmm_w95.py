"""Unit test for pre-gmm-w95: M=64K bounded 16,384-row SMEM window."""
from __future__ import annotations

import os
from unittest import mock

from sglang_tpu.moe.pallas.fused_rs_muse import gmm_fused_rs_nodedup as gfr


def test_w95_smem16384_m64k() -> None:
    """Verify w95 caps size_m == 65_536 at 16,384 SMEM rows when ep>=8."""
    env_w95 = {
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
    }
    with mock.patch.dict(os.environ, env_w95, clear=False):
        for ep in (8, 16):
            assert gfr.fused_rs_smem_rows(65_536, ep, False) == 16_384
        # M<=32K unchanged.
        assert gfr.fused_rs_smem_rows(32_768, 8, False) == 32_768
        assert gfr.fused_rs_smem_rows(32_768, 16, False) == 32_768
        assert gfr.fused_rs_smem_rows(16_384, 8, False) == 16_384
        # Larger M keeps existing formula.
        assert gfr.fused_rs_smem_rows(524_288, 16, False) == 98_304

    # Explicit override still takes precedence.
    with mock.patch.dict(
        os.environ,
        {**env_w95, "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "8192"},
        clear=False,
    ):
        assert gfr.fused_rs_smem_rows(65_536, 16, False) == 8_192


if __name__ == "__main__":
    test_w95_smem16384_m64k()
    print("PASS test_w95_smem16384_m64k")
