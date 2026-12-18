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
                ddp.check_env()
            # The refusal runs in the platform's startup checks, not at plugin
            # load (where the loader would swallow it and drop the TPU hooks).
            self.assertEqual(len(ddp.hook_specs()), 1)

    def test_default_moe_refused_with_the_whole_draft_megakernel(self):
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.override(True),
        ):
            with self.assertRaisesRegex(ValueError, "L2_DRAFT_MK"):
                ddp.check_env()
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.override(False),
        ):
            ddp.check_env()

    def test_matched_refused_with_the_routing_metadata_prologue(self):
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS.override(True),
        ):
            with self.assertRaisesRegex(ValueError, "ROUTING_META_PALLAS"):
                ddp.check_env()

    def test_platform_startup_runs_the_check(self):
        import sglang_tpu.tpu_platform as tp

        src = inspect.getsource(tp)
        self.assertIn("check_draft_default_paths_env()", src)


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


class _Draft(torch.nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)


class TestCheckEngaged(CustomTestCase):
    def test_passes_when_every_draft_layer_took_the_default_paths(self):
        with (
            envs.SGLANG_SHARED_EXPERT_TP1.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(True),
        ):
            ddp.check_engaged(_Draft(_build(True), _build(True)))

    def test_catches_a_missing_hook_and_each_wrong_path(self):
        from sglang_tpu.models.deepseek_v41 import fused_ep_op, local_expert_moe

        def unhooked():
            moe = _Moe()
            _core_init(moe, is_nextn=True)
            return moe

        with (
            envs.SGLANG_SHARED_EXPERT_TP1.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(True),
        ):
            from sglang_tpu import dsv4_mxfp4_k32z as k32z

            for why, make in (
                ("not marked", unhooked),
                ("local expert loop", lambda: _build(True)),
                ("fused EP", lambda: _build(True)),
                ("checkpoint layout", lambda: _build(True)),
            ):
                moe = make()
                if why == "local expert loop":
                    setattr(moe.experts, local_expert_moe.READY_ATTR, True)
                if why == "fused EP":
                    setattr(moe, fused_ep_op.READY_ATTR, True)
                if why == "checkpoint layout":
                    setattr(moe.experts, k32z.PENDING_ATTR, True)
                with self.subTest(why=why):
                    with self.assertRaisesRegex(RuntimeError, why):
                        ddp.check_engaged(_Draft(moe))
            with self.assertRaisesRegex(RuntimeError, "no NextN MoE layer"):
                ddp.check_engaged(_Draft(_build(False)))

    def test_dp8_alone_checks_the_gmm_layout(self):
        """DP8 sets only DRAFT_SHARED_EXPERT_TP: a draft layer whose K32Z deferral
        was not finished as K512 still fails."""
        from sglang_tpu import dsv4_mxfp4_k32z as k32z

        with (
            envs.SGLANG_SHARED_EXPERT_TP1.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(False),
        ):
            moe = _build(True)
            ddp.check_engaged(_Draft(moe))
            setattr(moe.experts, k32z.PENDING_ATTR, True)
            with self.assertRaisesRegex(RuntimeError, "checkpoint layout"):
                ddp.check_engaged(_Draft(moe))

    def test_no_check_when_both_switches_are_off(self):
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.override(False),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.override(False),
        ):
            ddp.check_engaged(_Draft())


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
