# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS with the DSpark draft's shared experts
TP-sharded (SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP): each rank holds other shared
expert scales, and a target program that runs the draft stages (the tail writer)
compiles once for all ranks, so baking them makes the ranks' binding digests
differ ("Shared TPU input binding changed"). With the switch on they stay inputs."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import baked_constants
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import bake_small_constants as bsc

NAME = "draft.layers.0.mlp.shared_experts.down_proj.weight_scale"


def _rank_digest(rank: int) -> str:
    """The baked-constant digest one rank would bind: a shard's scale differs."""
    scale = torch.full((64,), 0.01 * (rank + 1), dtype=torch.float32)
    baked = []
    if bsc.select([NAME], scale) is not None:
        baked.append(baked_constants.bake(0, NAME, "shared_expert_scale", scale, ()))
    return baked_constants.constants_digest(baked)


class TestShardedDraftSharedExpertScales(CustomTestCase):
    def setUp(self):
        baked_constants.reset()
        self.addCleanup(baked_constants.reset)

    def test_digests_differ_when_baked_and_agree_when_kept_inputs(self):
        with patch.object(bsc, "DEVICE_TYPE", "cpu"):
            with tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(False):
                # The failure mode: rank 3's digest vs rank 7's.
                self.assertNotEqual(_rank_digest(3), _rank_digest(7))
            with tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(True):
                self.assertEqual(_rank_digest(3), _rank_digest(7))

    def test_only_shared_expert_scales_are_held_back(self):
        t = torch.ones(64, dtype=torch.float32)
        with (
            patch.object(bsc, "DEVICE_TYPE", "cpu"),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(True),
        ):
            rule, why = bsc.explain([NAME], t)
            self.assertIsNone(rule)
            self.assertIn("TP-sharded", why)
            self.assertEqual(
                bsc.select(["model.layers.0.self_attn.q_norm.weight"], t),
                "norm_weight",
            )
            self.assertEqual(
                bsc.select(["model.layers.3.mlp.gate.e_score_correction_bias"], t),
                "router_bias",
            )


if __name__ == "__main__":
    unittest.main()
