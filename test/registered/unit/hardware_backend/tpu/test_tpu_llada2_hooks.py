# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the TPU LLaDA2 MoE hooks."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.llada2 import hook_specs, llada2_moe_apply_routed_scaling

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _moe(scale: float | None, fused: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        routed_scaling_factor=scale,
        topk=SimpleNamespace(
            topk_config=SimpleNamespace(apply_routed_scaling_factor_on_output=False)
        ),
        experts=SimpleNamespace(should_fuse_routed_scaling_factor_in_topk=fused),
    )


class TestTpuLLaDA2Hooks(CustomTestCase):
    def test_registers_after_sparse_moe_block_init(self):
        self.assertEqual(
            [(target, fn) for target, fn, _ in hook_specs()],
            [
                (
                    "sglang.srt.models.llada2.LLaDA2MoeSparseMoeBlock.__init__",
                    llada2_moe_apply_routed_scaling,
                )
            ],
        )

    def test_folds_non_unit_scale_into_topk(self):
        moe = _moe(2.5)
        self.assertIsNone(llada2_moe_apply_routed_scaling(None, moe))
        self.assertTrue(moe.topk.topk_config.apply_routed_scaling_factor_on_output)
        self.assertTrue(moe.experts.should_fuse_routed_scaling_factor_in_topk)

    def test_leaves_unit_or_missing_scale_alone(self):
        for scale in (1.0, None):
            with self.subTest(scale=scale):
                moe = _moe(scale)
                llada2_moe_apply_routed_scaling(None, moe)
                self.assertFalse(
                    moe.topk.topk_config.apply_routed_scaling_factor_on_output
                )
                self.assertFalse(moe.experts.should_fuse_routed_scaling_factor_in_topk)

    def test_does_not_rescale_when_runner_already_fuses(self):
        moe = _moe(2.5, fused=True)
        llada2_moe_apply_routed_scaling(None, moe)
        self.assertFalse(moe.topk.topk_config.apply_routed_scaling_factor_on_output)


if __name__ == "__main__":
    unittest.main()
