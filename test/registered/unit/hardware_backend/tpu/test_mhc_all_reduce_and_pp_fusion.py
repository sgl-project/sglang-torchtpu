# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for fused TP8 all-reduce + mHC eligibility, ExitPolicy fused
reduce_and_update fallback, and PP intra-stage cross-layer mHC fusion."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.models.glm5_next import (
    Glm5NextDecoderLayer,
    _can_pp_intra_stage_mhc_fuse,
    _defer_pp_mhc_ffn_post,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kernels.mhc_all_reduce import (
    MHC_AR_TP8_MAX_ROWS,
    MHC_AR_TP8_MIN_ROWS,
    can_use_mhc_ar_tp8,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMhcAllReduceAndPpFusion(CustomTestCase):
    def test_can_use_mhc_ar_tp8_bounds(self):
        self.assertTrue(can_use_mhc_ar_tp8(MHC_AR_TP8_MIN_ROWS, 4096, 2, 4))
        self.assertTrue(can_use_mhc_ar_tp8(MHC_AR_TP8_MAX_ROWS, 4096, 2, 4))
        self.assertFalse(can_use_mhc_ar_tp8(MHC_AR_TP8_MIN_ROWS - 1, 4096, 2, 4))
        self.assertFalse(can_use_mhc_ar_tp8(MHC_AR_TP8_MAX_ROWS + 1, 4096, 2, 4))
        self.assertFalse(can_use_mhc_ar_tp8(16, 384, 2, 4))
        self.assertFalse(can_use_mhc_ar_tp8(16, 4096, 4, 4))
        self.assertFalse(can_use_mhc_ar_tp8(16, 4096, 2, 2))

    def test_pp_intra_stage_mhc_fusion_guards_and_stage_ends(self):
        cfg = SimpleNamespace(mhc=True, num_hidden_layers=16)
        pure_pp = SimpleNamespace(
            pp_size=4, tp_size=1, attn_dp_size=1, attn_cp_size=1
        )
        tp_decode = SimpleNamespace(
            pp_size=1, tp_size=8, attn_dp_size=1, attn_cp_size=1
        )

        orig_fn = getattr(Glm5NextDecoderLayer, "_pp_intra_stage_mhc_fusion_fn", None)
        try:
            # Unbound hook keeps PP intra-stage fusion off.
            Glm5NextDecoderLayer._pp_intra_stage_mhc_fusion_fn = None
            with patch(
                "sglang.srt.models.glm5_next.get_parallel", return_value=pure_pp
            ):
                self.assertFalse(_can_pp_intra_stage_mhc_fuse(cfg))

            # Bound hook enables on pure PP non-NextN, keeps off on TP decode / NextN.
            Glm5NextDecoderLayer._pp_intra_stage_mhc_fusion_fn = lambda: True
            with patch(
                "sglang.srt.models.glm5_next.get_parallel", return_value=tp_decode
            ):
                self.assertFalse(_can_pp_intra_stage_mhc_fuse(cfg))

            with patch(
                "sglang.srt.models.glm5_next.get_parallel", return_value=pure_pp
            ):
                self.assertTrue(_can_pp_intra_stage_mhc_fuse(cfg))
                self.assertFalse(_can_pp_intra_stage_mhc_fuse(cfg, is_nextn=True))
                # 16 layers across 4 PP stages -> ends at 3, 7, 11, 15 must flush.
                for layer_id in (3, 7, 11, 15):
                    self.assertFalse(_defer_pp_mhc_ffn_post(cfg, layer_id))
                for layer_id in (0, 1, 2, 4, 8, 14):
                    self.assertTrue(_defer_pp_mhc_ffn_post(cfg, layer_id))
        finally:
            Glm5NextDecoderLayer._pp_intra_stage_mhc_fusion_fn = orig_fn


if __name__ == "__main__":
    unittest.main()
