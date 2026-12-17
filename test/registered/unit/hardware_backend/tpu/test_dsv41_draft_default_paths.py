# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the DSpark draft's default MoE paths (draft_default_paths):
SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE keeps the draft's routed MoE off the local expert
loop, and SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP builds the draft's shared experts
TP-sharded while SGLANG_SHARED_EXPERT_TP1 keeps the target's replicated."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import inspect
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import draft_default_paths as ddp
from sglang_tpu.models.deepseek_v41 import hooks as dsv41_hooks


class _Moe(torch.nn.Module):
    """What init_draft_moe touches of DeepseekV2MoE: the original builds the shared
    experts replicated exactly when SGLANG_SHARED_EXPERT_TP1 is on."""


def _core_init(moe, config=None, *, is_nextn=False, layer_id=0, **_):
    moe.layer_id = layer_id
    moe.is_nextn = is_nextn
    moe.experts = torch.nn.Module()
    moe.shared_experts = torch.nn.Module()
    moe._shared_expert_tp1 = bool(envs.SGLANG_SHARED_EXPERT_TP1.get())


def _build(is_nextn):
    moe = _Moe()
    ddp.init_draft_moe(_core_init, moe, None, is_nextn=is_nextn, layer_id=7)
    return moe


class TestDraftSharedExpertTp(CustomTestCase):
    def test_draft_shared_experts_tp_sharded_target_replicated(self):
        with (
            envs.SGLANG_SHARED_EXPERT_TP1.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(True),
        ):
            draft, target = _build(True), _build(False)
            # The process setting is restored after the draft's build.
            self.assertTrue(envs.SGLANG_SHARED_EXPERT_TP1.get())
        self.assertFalse(draft._shared_expert_tp1)
        self.assertTrue(target._shared_expert_tp1)

    def test_off_leaves_the_draft_replicated(self):
        with (
            envs.SGLANG_SHARED_EXPERT_TP1.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(False),
        ):
            draft = _build(True)
        self.assertTrue(draft._shared_expert_tp1)

    def test_a_forced_replicated_build_raises(self):
        def forced(moe, *a, **k):
            _core_init(moe, *a, **k)
            moe._shared_expert_tp1 = True

        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(True):
            with self.assertRaisesRegex(RuntimeError, "still built replicated"):
                ddp.init_draft_moe(forced, _Moe(), None, is_nextn=True)

    def test_refused_with_the_draft_fused_ep(self):
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP.override(True),
        ):
            with self.assertRaisesRegex(ValueError, "DRAFT_FUSED_EP"):
                ddp.hook_specs()


class TestDraftDefaultMoe(CustomTestCase):
    def test_only_marked_draft_experts_skip_the_local_loop(self):
        draft, target = _build(True), _build(False)
        self.assertTrue(ddp.is_draft_experts(draft.experts))
        self.assertFalse(ddp.is_draft_experts(target.experts))
        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(True):
            self.assertTrue(ddp.skips_local_expert_moe(draft.experts))
            self.assertFalse(ddp.skips_local_expert_moe(target.experts))
        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(False):
            self.assertFalse(ddp.skips_local_expert_moe(draft.experts))

    def test_moe_preparation_keeps_the_draft_on_gmm_v2(self):
        """prepare_tpu_fp8_moe_weights: with the local loop on, target layers are
        converted and a marked draft layer is not (its forward then takes gmm_v2,
        which runs whenever the layer carries no local-loop READY flag)."""
        from sglang_tpu import fp8_moe
        from sglang_tpu.models.deepseek_v41 import local_expert_moe

        draft, target = _build(True), _build(False)
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(True),
            patch.object(local_expert_moe, "is_enabled", return_value=True),
            patch.object(local_expert_moe, "prepare_layer") as prepare,
            patch("sglang_tpu.dsv4_mxfp4_moe.prepare_tpu_dsv4_mxfp4_moe_weights"),
            patch("sglang_tpu.dsv4_mxfp4_k32z.defer_to_fused_ep", return_value=False),
            patch.object(fp8_moe, "get_parallel"),
            patch.object(fp8_moe, "get_exec"),
        ):
            for layer in (draft.experts, target.experts):
                fp8_moe.prepare_tpu_fp8_moe_weights(
                    layer,
                    block_quant=True,
                    weight_block_size=None,
                    use_mxfp8=False,
                    is_fp4_expert=True,
                )
        prepared = [c.args[0] for c in prepare.call_args_list]
        self.assertEqual(prepared, [target.experts])
        self.assertFalse(getattr(draft.experts, local_expert_moe.READY_ATTR, False))


class TestHookRegistration(CustomTestCase):
    def test_registered_only_with_a_switch(self):
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(False),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(False),
        ):
            self.assertEqual(dsv41_hooks._draft_default_paths_hook_specs(), [])
        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(True):
            (spec,) = dsv41_hooks._draft_default_paths_hook_specs()
        self.assertEqual(
            spec[0], "sglang.srt.models.deepseek_v2.DeepseekV2MoE.__init__"
        )
        self.assertIs(spec[1], ddp.init_draft_moe)

    def test_hook_target_contract(self):
        """The hook keys on the is_nextn keyword and the replicated choice read at
        build time from SGLANG_SHARED_EXPERT_TP1 into _shared_expert_tp1."""
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        self.assertIn("is_nextn", inspect.signature(DeepseekV2MoE.__init__).parameters)
        src = inspect.getsource(DeepseekV2MoE.__init__)
        self.assertIn("envs.SGLANG_SHARED_EXPERT_TP1.get()", src)
        self.assertIn("self._shared_expert_tp1 = _shared_expert_use_tp1", src)


if __name__ == "__main__":
    unittest.main()
