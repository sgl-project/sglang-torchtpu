# SPDX-License-Identifier: Apache-2.0
"""CPU unit and TPU7x MLIR export tests for ``fused_moe_v2_op``."""

import sys
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import fused_moe_v2 as fused_hooks
from sglang_tpu.moe.pallas import fused_moe_v2_op as op_mod

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeGroup:
    def __init__(self, world_size: int = 4, rank_in_group: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank_in_group
        self.calls = 0

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return tensor * 2.0


class _FakeBoundary:
    def __init__(self, row_transport=None):
        self.declaration = SimpleNamespace(row_transport=row_transport)
        self.last_summed_by_compute = None

    def exit(self, forward_batch, *, update_context=None, summed_by_compute=False):
        del forward_batch, update_context
        self.last_summed_by_compute = summed_by_compute
        return summed_by_compute

    def complete_now(
        self,
        hidden_states,
        forward_batch,
        *,
        update_context=None,
        summed_by_compute=False,
    ):
        del hidden_states, forward_batch, update_context
        self.last_summed_by_compute = summed_by_compute
        return summed_by_compute


class Qwen2MoeSparseMoeBlock(nn.Module):
    """Minimal duck-typed stand-in matching ``qwen2_moe.Qwen2MoeSparseMoeBlock``."""

    def __init__(
        self,
        *,
        layer_id: int = 0,
        num_experts: int = 16,
        ep: int = 4,
        hidden: int = 128,
        inter: int = 128,
        topk: int = 4,
        renormalize: bool = True,
        reduce_results: bool = False,
        scale_dtype: torch.dtype = torch.bfloat16,
        weight_block_size=None,
        shared_tp_size: int = 4,
        shared_reduce_results: bool = False,
        with_shared: bool = True,
        is_nextn: bool = False,
        scoring_func: str = "softmax",
        routed_scaling_factor=None,
        activation: str = "silu",
        handles_moe_reduction: bool = False,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.num_experts = num_experts
        self.reduce_results = reduce_results
        self.enable_shared_expert_fusion = False
        self.num_fused_shared_experts = 0
        self.is_nextn = is_nextn

        e_local = num_experts // ep
        experts = nn.Module()
        experts.w13_weight = nn.Parameter(
            torch.zeros((e_local, hidden, 2 * inter), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        experts.w2_weight = nn.Parameter(
            torch.zeros((e_local, inter, hidden), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        experts.w13_weight_scale = nn.Parameter(
            torch.full((e_local, 1, 1, 2 * inter), 0.25, dtype=scale_dtype),
            requires_grad=False,
        )
        experts.w2_weight_scale = nn.Parameter(
            torch.full((e_local, 1, 1, hidden), 0.5, dtype=scale_dtype),
            requires_grad=False,
        )
        experts.weight_block_size = weight_block_size
        experts.handles_moe_reduction = handles_moe_reduction
        experts.moe_runner_config = SimpleNamespace(
            is_gated=True,
            activation=activation,
            apply_router_weight_on_input=False,
            no_combine=False,
            swiglu_limit=None,
        )
        self.experts = experts

        self.gate = lambda x: (
            torch.ones((x.shape[0], num_experts), dtype=x.dtype, device=x.device),
            None,
        )
        self.topk = SimpleNamespace(
            topk_config=SimpleNamespace(
                top_k=topk,
                renormalize=renormalize,
                custom_routing_function=None,
                use_grouped_topk=False,
                num_expert_group=None,
                topk_group=None,
                scoring_func=scoring_func,
                correction_bias=None,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=False,
            )
        )
        if with_shared:
            # Match real RowParallelLinear: retains `tp_group` (None when
            # replicated), `input_size`, and `input_size_per_partition`, with
            # NO `tp_size` attribute.
            tp_group = None if shared_tp_size <= 1 else _FakeGroup(shared_tp_size)
            down_proj = SimpleNamespace(
                reduce_results=shared_reduce_results,
                tp_group=tp_group,
                input_size=inter,
                input_size_per_partition=inter // max(shared_tp_size, 1),
            )
            self.shared_expert = SimpleNamespace(down_proj=down_proj)
        else:
            self.shared_expert = None

    def _forward_shared_experts(self, hidden_states, apply_gate: bool = True):
        del apply_gate
        if self.shared_expert is None:
            return None
        return torch.ones_like(hidden_states) * 3.0


class _FakeDecoderLayer(nn.Module):
    def __init__(self, mlp: Qwen2MoeSparseMoeBlock, boundary: _FakeBoundary):
        super().__init__()
        self.mlp = mlp
        self.ffn_boundary = boundary


def _fake_parallel(
    *,
    ep: int = 4,
    tp: int = 4,
    world: int = 4,
    pp: int = 1,
    attn_dp: int = 1,
    attn_dp_enabled: bool = False,
    attn_cp: int = 1,
    dcp: int = 4,
    layernorm_sp: bool = False,
    ep_rank: int = 1,
):
    return SimpleNamespace(
        moe_ep_size=ep,
        moe_ep_rank=ep_rank,
        tp_size=tp,
        attn_tp_size=tp // attn_dp,
        world_group=SimpleNamespace(world_size=world),
        pp_size=pp,
        attn_dp_size=attn_dp,
        attn_dp_enabled=attn_dp_enabled,
        attn_cp_size=attn_cp,
        dcp_size=dcp,
        enable_layernorm_sp=layernorm_sp,
    )


def _fake_exec_ctx(
    *,
    enable_eplb: bool = False,
    redundant: int = 0,
    init_expert_location: str = "trivial",
    return_routed: bool = False,
    recorder_mode=None,
):
    return SimpleNamespace(
        moe=SimpleNamespace(
            enable_eplb=enable_eplb,
            ep_num_redundant_experts=redundant,
            init_expert_location=init_expert_location,
            expert_distribution_recorder_mode=recorder_mode,
        ),
        features=SimpleNamespace(enable_return_routed_experts=return_routed),
    )


@contextmanager
def _mock_op_builder():
    built: list[tuple] = []
    calls: list[tuple] = []

    def fake_build(*key):
        built.append(key)

        def fake_op(x, w1, w2, w1_scale, w2_scale, gating, rank):
            calls.append((key, x, w1, w2, w1_scale, w2_scale, gating, rank))
            return x + 1.0

        return fake_op

    saved_ops = dict(op_mod._OPS)
    saved_traced = op_mod._TRACED_RANK
    op_mod._OPS.clear()
    try:
        with patch.object(op_mod, "_build_op", side_effect=fake_build):
            yield built, calls
    finally:
        op_mod._OPS.clear()
        op_mod._OPS.update(saved_ops)
        op_mod._TRACED_RANK = saved_traced


class TestFusedEpMoeV2Op(CustomTestCase):
    def test_hook_specs_gated_on_env(self):
        self.assertEqual(fused_hooks._READY_ATTR, op_mod.READY_ATTR)
        self.assertEqual(fused_hooks._SUMMED_ATTR, op_mod.SUMMED_ATTR)
        self.assertEqual(fused_hooks._MIN_TOKENS_ATTR, op_mod.MIN_TOKENS_ATTR)
        with tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.override(False):
            self.assertEqual(fused_hooks.hook_specs(), [])
        with tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.override(True):
            specs = fused_hooks.hook_specs()
            targets = [t for t, _, _ in specs]
            self.assertEqual(
                targets,
                [
                    "sglang.srt.model_loader.get_model",
                    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
                    "sglang.srt.layers.layer_boundary.stage.StageBoundary.exit",
                    "sglang.srt.layers.layer_boundary.stage.StageBoundary.complete_now",
                ],
            )

    def test_global_requirements_allow_dcp_and_refuse_unsupported_modes(self):
        self.assertEqual(
            op_mod.unmet_global_requirements(
                _fake_parallel(ep=32, tp=32, world=32, dcp=8),
                _fake_exec_ctx(),
                MoeA2ABackend.NONE,
            ),
            [],
        )
        self.assertTrue(
            any(
                "attention DP" in r
                for r in op_mod.unmet_global_requirements(
                    _fake_parallel(
                        ep=32, tp=32, world=32, attn_dp=8, attn_dp_enabled=True
                    ),
                    _fake_exec_ctx(),
                    MoeA2ABackend.NONE,
                )
            )
        )
        self.assertTrue(
            any(
                "layernorm sequence parallelism" in r
                for r in op_mod.unmet_global_requirements(
                    _fake_parallel(layernorm_sp=True),
                    _fake_exec_ctx(),
                    MoeA2ABackend.NONE,
                )
            )
        )
        self.assertTrue(
            any(
                "expert parallel size > 1" in r
                for r in op_mod.unmet_global_requirements(
                    _fake_parallel(ep=1, tp=1, world=1),
                    _fake_exec_ctx(),
                    MoeA2ABackend.NONE,
                )
            )
        )
        self.assertTrue(
            any(
                "return-routed-experts" in r
                for r in op_mod.unmet_global_requirements(
                    _fake_parallel(),
                    _fake_exec_ctx(return_routed=True),
                    MoeA2ABackend.NONE,
                )
            )
        )

    def test_layer_requirements_refuse_incompatible_configs(self):
        boundary = _FakeBoundary()
        # Blockwise scale rejected.
        block_moe = Qwen2MoeSparseMoeBlock(weight_block_size=[128, 128])
        self.assertTrue(
            any(
                "channelwise" in r
                for r in op_mod.unmet_layer_requirements(
                    block_moe,
                    ep=4,
                    boundary=boundary,
                    capacity=128,
                    dispatch="all_gather",
                )
            )
        )
        # Missing boundary when reduce_results=False rejected.
        unreduced = Qwen2MoeSparseMoeBlock(reduce_results=False)
        self.assertTrue(
            any(
                "StageBoundary" in r
                for r in op_mod.unmet_layer_requirements(
                    unreduced, ep=4, boundary=None, capacity=128, dispatch="all_gather"
                )
            )
        )
        # Boundary with row_transport rejected.
        self.assertTrue(
            any(
                "row_transport" in r
                for r in op_mod.unmet_layer_requirements(
                    unreduced,
                    ep=4,
                    boundary=_FakeBoundary(row_transport=object()),
                    capacity=128,
                    dispatch="all_gather",
                )
            )
        )
        # Already claimed by fused-RS rejected with CLI hint.
        rs_moe = Qwen2MoeSparseMoeBlock(handles_moe_reduction=True)
        self.assertTrue(
            any(
                "pallas_tpu" in r
                for r in op_mod.unmet_layer_requirements(
                    rs_moe, ep=4, boundary=boundary, capacity=128, dispatch="all_gather"
                )
            )
        )
        # SMEM overflow rejected.
        ok_moe = Qwen2MoeSparseMoeBlock()
        self.assertTrue(
            any(
                "SMEM" in r
                for r in op_mod.unmet_layer_requirements(
                    ok_moe,
                    ep=4,
                    boundary=boundary,
                    capacity=128,
                    dispatch="all_gather",
                    smem_bytes=128 * 1024,
                )
            )
        )
        # Partitioned shared_expert.down_proj with missing/singleton tp_group rejected.
        bad_shared = Qwen2MoeSparseMoeBlock(shared_tp_size=4)
        bad_shared.shared_expert.down_proj.tp_group = None
        self.assertTrue(
            any(
                "partitioned input" in r
                for r in op_mod.unmet_layer_requirements(
                    bad_shared,
                    ep=4,
                    boundary=boundary,
                    capacity=128,
                    dispatch="all_gather",
                )
            )
        )
        bad_shared.shared_expert.down_proj.tp_group = _FakeGroup(world_size=1)
        self.assertTrue(
            any(
                "partitioned input" in r
                for r in op_mod.unmet_layer_requirements(
                    bad_shared,
                    ep=4,
                    boundary=boundary,
                    capacity=128,
                    dispatch="all_gather",
                )
            )
        )

    def test_prepare_and_forward_reuses_op_masks_padding_and_reduces_shared(self):
        b0, b1, b_unarmed = _FakeBoundary(), _FakeBoundary(), _FakeBoundary()
        m0 = Qwen2MoeSparseMoeBlock(layer_id=0, scale_dtype=torch.bfloat16)
        m1 = Qwen2MoeSparseMoeBlock(layer_id=1, scale_dtype=torch.float32)
        m_nextn = Qwen2MoeSparseMoeBlock(layer_id=2, is_nextn=True)
        model = nn.ModuleList(
            [
                _FakeDecoderLayer(m0, b0),
                _FakeDecoderLayer(m1, b1),
                _FakeDecoderLayer(m_nextn, b_unarmed),
            ]
        )
        with ExitStack() as stack:
            built, calls = stack.enter_context(_mock_op_builder())
            stack.enter_context(tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.override(True))
            stack.enter_context(
                tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_SHARDED_PLAN.override(True)
            )
            stack.enter_context(
                tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_AGQ_MIN_LOCAL_TOKENS.override(2048)
            )
            stack.enter_context(
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=_fake_parallel(ep=4, tp=4, world=4, ep_rank=2),
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=_fake_exec_ctx(),
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.layers.moe.get_moe_a2a_backend",
                    return_value=MoeA2ABackend.NONE,
                )
            )
            stack.enter_context(
                patch.object(op_mod, "_resolve_traced_rank", return_value=None)
            )
            armed = op_mod.prepare_model_for_fused_ep_moe_v2(model)

        self.assertEqual(armed, 2)
        # Both target layers share one cached custom op; NextN layer skipped.
        self.assertEqual(len(built), 1)
        self.assertTrue(getattr(m0, op_mod.READY_ATTR, False))
        self.assertTrue(getattr(m1, op_mod.READY_ATTR, False))
        self.assertFalse(getattr(m_nextn, op_mod.READY_ATTR, False))
        self.assertTrue(getattr(b0, op_mod.SUMMED_ATTR, False))
        self.assertTrue(getattr(b1, op_mod.SUMMED_ATTR, False))
        self.assertFalse(getattr(b_unarmed, op_mod.SUMMED_ATTR, False))

        # Scales are owned 2-D fp32 buffers, and 4-D param views share storage.
        s1 = getattr(m0.experts, op_mod.W1_SCALE_BUF)
        s2 = getattr(m0.experts, op_mod.W2_SCALE_BUF)
        self.assertEqual((s1.dtype, tuple(s1.shape)), (torch.float32, (4, 256)))
        self.assertEqual((s2.dtype, tuple(s2.shape)), (torch.float32, (4, 128)))
        self.assertEqual(tuple(m0.experts.w13_weight_scale.shape), (4, 1, 1, 256))
        self.assertEqual(m0.experts.w13_weight_scale.data_ptr(), s1.data_ptr())
        rank_buf = getattr(m0.experts, op_mod.RANK_BUF)
        self.assertEqual((rank_buf.dtype, tuple(rank_buf.shape)), (torch.int32, (1, 1)))
        self.assertEqual(int(rank_buf.item()), 2)

        # StageBoundary hook sets summed_by_compute=True only on armed boundaries.
        self.assertTrue(
            fused_hooks.mark_fused_ep_moe_v2_summed(_FakeBoundary.exit, b0, None)
        )
        self.assertTrue(
            fused_hooks.mark_fused_ep_moe_v2_summed(
                _FakeBoundary.complete_now, b1, None, None
            )
        )
        self.assertFalse(
            fused_hooks.mark_fused_ep_moe_v2_summed(_FakeBoundary.exit, b_unarmed, None)
        )

        # Empty input short-circuits without calling the op.
        with _mock_op_builder() as (_, fwd_calls):
            empty = op_mod.forward_fused_ep_moe_v2(
                m0, torch.empty((0, 128), dtype=torch.bfloat16)
            )
            self.assertEqual(tuple(empty.shape), (0, 128))
            self.assertEqual(len(fwd_calls), 0)

    def test_armed_layer_blocks_online_weight_updates(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        m_target = Qwen2MoeSparseMoeBlock(layer_id=0, reduce_results=True)
        m_nextn = Qwen2MoeSparseMoeBlock(layer_id=1, is_nextn=True, reduce_results=True)
        nextn_only = nn.ModuleList([m_nextn])
        model = nn.ModuleList([m_target, m_nextn])

        self.assertIsNone(_unsupported_derived_weight_cache_error(model))
        with _mock_op_builder():
            self.assertFalse(
                op_mod.prepare_moe_layer_for_fused_ep_v2(
                    m_nextn, ep=4, ep_rank=0, attn_tp_size=4
                )
            )
            self.assertIsNone(_unsupported_derived_weight_cache_error(nextn_only))
            self.assertTrue(
                op_mod.prepare_moe_layer_for_fused_ep_v2(
                    m_target, ep=4, ep_rank=0, attn_tp_size=4, min_tokens=16
                )
            )
        err = _unsupported_derived_weight_cache_error(model)
        self.assertIsNotNone(err)
        self.assertIn("SGLANG_TPU_USE_FUSED_EP_MOE_V2", err)

    def test_unarmed_non_nextn_fails_loudly_while_nextn_delegates(self):
        x = torch.zeros((2, 128), dtype=torch.bfloat16)
        unarmed_target = SimpleNamespace(layer_id=3, is_nextn=False, tp_size=4)
        with self.assertRaisesRegex(RuntimeError, "never prepared for fused_ep_moe_v2"):
            fused_hooks.forward_qwen_fused_ep_moe_v2(
                lambda *_a, **_kw: self.fail("stock forward must not run"),
                unarmed_target,
                x,
            )

        unarmed_nextn = SimpleNamespace(layer_id=4, is_nextn=True, tp_size=4)
        out = fused_hooks.forward_qwen_fused_ep_moe_v2(
            lambda _m, inp, **_kw: inp + 7.0,
            unarmed_nextn,
            x,
        )
        self.assertTrue(torch.allclose(out, torch.full_like(x, 7.0)))

    def test_replicated_shared_expert_skips_all_reduce_and_traced_rank_used(self):
        moe = Qwen2MoeSparseMoeBlock(
            reduce_results=True, shared_tp_size=1, shared_reduce_results=False
        )
        with _mock_op_builder() as (_, calls):
            op_mod.prepare_moe_layer_for_fused_ep_v2(
                moe, ep=4, ep_rank=3, attn_tp_size=4
            )
            lifted = torch.tensor([1], dtype=torch.int64)
            with patch.object(op_mod, "_TRACED_RANK", return_value=lifted):
                x = torch.zeros((2, 128), dtype=torch.bfloat16)
                out = op_mod.forward_fused_ep_moe_v2(moe, x)
            # routed = 1, shared = 3 (no *2 all_reduce when tp_group is None) -> 4.
            self.assertTrue(torch.allclose(out, torch.full_like(x, 4.0)))
            self.assertIsNone(moe.shared_expert.down_proj.tp_group)
            self.assertFalse(hasattr(moe.shared_expert.down_proj, "tp_size"))
            rank_passed = calls[0][7]
            self.assertEqual(
                (rank_passed.dtype, tuple(rank_passed.shape)), (torch.int32, (1, 1))
            )
            self.assertEqual(int(rank_passed.item()), 1)

    def test_min_tokens_keeps_forward_and_boundary_in_lockstep(self):
        boundary = _FakeBoundary()
        moe = Qwen2MoeSparseMoeBlock(reduce_results=False, shared_tp_size=4)
        self.assertFalse(hasattr(moe.shared_expert.down_proj, "tp_size"))
        with _mock_op_builder() as (_, calls):
            op_mod.prepare_moe_layer_for_fused_ep_v2(
                moe, ep=4, ep_rank=0, attn_tp_size=4, boundary=boundary, min_tokens=16
            )
            # Hybrid mode keeps an independent 4-D scale buffer for gmm_v2 fallback.
            s1 = getattr(moe.experts, op_mod.W1_SCALE_BUF)
            self.assertNotEqual(moe.experts.w13_weight_scale.data_ptr(), s1.data_ptr())

            orig_calls = []

            def fake_orig(
                _moe, hidden_states, forward_batch=None, defer_finalize=False
            ):
                del _moe, forward_batch, defer_finalize
                orig_calls.append(hidden_states.shape[0])
                return hidden_states + 10.0

            # Below threshold (8 < 16): falls back to original and keeps summed_by_compute=False.
            x_small = torch.zeros((8, 128), dtype=torch.bfloat16)
            fb_small = SimpleNamespace(input_ids=torch.zeros((8,), dtype=torch.int32))
            self.assertFalse(
                fused_hooks.mark_fused_ep_moe_v2_summed(
                    _FakeBoundary.exit, boundary, fb_small
                )
            )
            self.assertFalse(
                fused_hooks.mark_fused_ep_moe_v2_summed(
                    _FakeBoundary.complete_now, boundary, x_small, fb_small
                )
            )
            out_small = fused_hooks.forward_qwen_fused_ep_moe_v2(
                fake_orig, moe, x_small, fb_small
            )
            self.assertEqual(orig_calls, [8])
            self.assertEqual(len(calls), 0)
            self.assertTrue(torch.allclose(out_small, torch.full_like(x_small, 10.0)))

            # At threshold (16 >= 16): uses fused_ep_moe_v2 and sets summed_by_compute=True.
            x_big = torch.zeros((16, 128), dtype=torch.bfloat16)
            fb_big = SimpleNamespace(input_ids=torch.zeros((16,), dtype=torch.int32))
            self.assertTrue(
                fused_hooks.mark_fused_ep_moe_v2_summed(
                    _FakeBoundary.exit, boundary, fb_big
                )
            )
            self.assertTrue(
                fused_hooks.mark_fused_ep_moe_v2_summed(
                    _FakeBoundary.complete_now, boundary, x_big, fb_big
                )
            )
            out_big = fused_hooks.forward_qwen_fused_ep_moe_v2(
                fake_orig, moe, x_big, fb_big
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(moe.shared_expert.down_proj.tp_group.calls, 1)
            # routed = 0 + 1 = 1; shared = 3 * 2 (all_reduce) = 6 -> 7.
            self.assertTrue(torch.allclose(out_big, torch.full_like(x_big, 7.0)))

            # Row mismatch fails loudly rather than disagreeing with StageBoundary.exit.
            with self.assertRaisesRegex(RuntimeError, "summed_by_compute"):
                fused_hooks.forward_qwen_fused_ep_moe_v2(
                    fake_orig, moe, x_big, fb_small
                )

    def test_hook_registry_resolves_and_wraps_all_targets(self):
        import pkgutil

        with tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.override(True):
            with tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT.override(
                False
            ):
                specs = fused_hooks.hook_specs()
            self.assertEqual(len(specs), 4)
            with tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT.override(
                True
            ):
                rep_specs = fused_hooks.hook_specs()
            self.assertEqual(len(rep_specs), 6)
        for target, _hook, _kind in rep_specs:
            resolved = pkgutil.resolve_name(target)
            self.assertTrue(callable(resolved), f"{target} is not callable")

    def test_replicate_shared_expert_init_hooks_scope_and_guards(self):
        recorded: list[tuple[str, object]] = []

        def fake_mlp_init(
            _mlp,
            hidden_size,
            intermediate_size,
            hidden_act,
            quant_config=None,
            reduce_results=True,
            prefix="",
            *,
            parallel_group="tp",
        ):
            del hidden_size, intermediate_size, hidden_act, quant_config, reduce_results
            recorded.append((prefix, parallel_group))

        def fake_moe_init(
            moe,
            layer_id,
            config,
            quant_config=None,
            alt_stream=None,
            prefix="",
            is_nextn=False,
        ):
            del layer_id, config, quant_config, alt_stream
            moe.is_nextn = is_nextn
            shared_prefix = f"{prefix}.shared_expert" if prefix else "shared_expert"
            fused_hooks.replicate_qwen_shared_expert_mlp(
                fake_mlp_init, object(), 128, 128, "silu", prefix=shared_prefix
            )
            fused_hooks.replicate_qwen_shared_expert_mlp(
                fake_mlp_init, object(), 128, 128, "silu", prefix=f"{prefix}.other"
            )

        # Dense MLP outside Qwen2MoeSparseMoeBlock.__init__ stays TP-sharded.
        fused_hooks.replicate_qwen_shared_expert_mlp(
            fake_mlp_init, object(), 128, 128, "silu", prefix="model.layers.0.mlp"
        )
        self.assertEqual(recorded[-1], ("model.layers.0.mlp", "tp"))

        # Target MoE layer with dotted prefix replicates shared_expert only.
        moe_dotted = SimpleNamespace()
        fused_hooks.scope_qwen_replicated_shared_expert(
            fake_moe_init, moe_dotted, 0, None, prefix="model.layers.0.mlp"
        )
        self.assertTrue(getattr(moe_dotted, op_mod.REPLICATED_SHARED_ATTR, False))
        self.assertEqual(
            recorded[-2:],
            [
                ("model.layers.0.mlp.shared_expert", "replicated"),
                ("model.layers.0.mlp.other", "tp"),
            ],
        )

        # Target MoE layer with empty prefix replicates bare "shared_expert".
        moe_bare = SimpleNamespace()
        fused_hooks.scope_qwen_replicated_shared_expert(
            fake_moe_init, moe_bare, 0, None
        )
        self.assertTrue(getattr(moe_bare, op_mod.REPLICATED_SHARED_ATTR, False))
        self.assertEqual(recorded[-2], ("shared_expert", "replicated"))

        # NextN draft layers stay TP-sharded (keyword and positional forms).
        moe_nextn_kw = SimpleNamespace()
        fused_hooks.scope_qwen_replicated_shared_expert(
            fake_moe_init,
            moe_nextn_kw,
            0,
            None,
            prefix="mtp.mlp",
            is_nextn=True,
        )
        self.assertFalse(getattr(moe_nextn_kw, op_mod.REPLICATED_SHARED_ATTR, False))
        self.assertEqual(recorded[-2], ("mtp.mlp.shared_expert", "tp"))

        moe_nextn_pos = SimpleNamespace()
        fused_hooks.scope_qwen_replicated_shared_expert(
            fake_moe_init, moe_nextn_pos, 0, None, None, None, "mtp.mlp", True
        )
        self.assertFalse(getattr(moe_nextn_pos, op_mod.REPLICATED_SHARED_ATTR, False))
        self.assertEqual(recorded[-2], ("mtp.mlp.shared_expert", "tp"))

        # Unexpected explicit parallel_group inside scope fails loudly.
        def bad_parallel_moe_init(moe, *_args, **_kwargs):
            moe.is_nextn = False
            fused_hooks.replicate_qwen_shared_expert_mlp(
                fake_mlp_init,
                object(),
                128,
                128,
                "silu",
                prefix="shared_expert",
                parallel_group="attn_tp",
            )

        with self.assertRaisesRegex(ValueError, "parallel_group"):
            fused_hooks.scope_qwen_replicated_shared_expert(
                bad_parallel_moe_init, SimpleNamespace(), 0, None
            )

        # Unarmed layer with replicated shared_expert fails loudly at TP > 1.
        unarmed = SimpleNamespace(tp_size=4)
        setattr(unarmed, op_mod.REPLICATED_SHARED_ATTR, True)
        with self.assertRaisesRegex(RuntimeError, "never prepared"):
            fused_hooks.forward_qwen_fused_ep_moe_v2(
                lambda *_a, **_kw: None,
                unarmed,
                torch.zeros((2, 128), dtype=torch.bfloat16),
            )

    def test_replicated_shared_expert_min_tokens_decode_shards_exact_sum(self):
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        torch.manual_seed(0)
        ep, hidden, inter = 4, 128, 128
        w_gu = torch.randn((2 * inter, hidden), dtype=torch.float32) * 0.1
        w_dn = torch.randn((hidden, inter), dtype=torch.float32) * 0.1
        w_gate = torch.randn((1, hidden), dtype=torch.float32) * 0.1
        x_small = torch.randn((8, hidden), dtype=torch.float32)
        fb_small = SimpleNamespace(input_ids=torch.zeros((8,), dtype=torch.int32))
        routed_partials = [
            torch.randn((8, hidden), dtype=torch.float32) for _ in range(ep)
        ]

        def _silu_and_mul(t: torch.Tensor) -> torch.Tensor:
            d = t.shape[-1] // 2
            return torch.nn.functional.silu(t[..., :d]) * t[..., d:]

        def _make_rank_moe(rank: int):
            moe = Qwen2MoeSparseMoeBlock(
                ep=ep,
                hidden=hidden,
                inter=inter,
                reduce_results=False,
                shared_tp_size=1,
                shared_reduce_results=False,
            )
            mlp = nn.Module()
            gu = nn.Module()
            gu.weight = nn.Parameter(w_gu.clone(), requires_grad=False)
            gu.bias = None
            gu.quant_method = UnquantizedLinearMethod()
            gu.output_sizes = [inter, inter]
            dn = nn.Module()
            dn.weight = nn.Parameter(w_dn.clone(), requires_grad=False)
            dn.bias = None
            dn.quant_method = UnquantizedLinearMethod()
            dn.reduce_results = False
            dn.tp_group = None
            dn.input_size = inter
            dn.input_size_per_partition = inter
            mlp.gate_up_proj = gu
            mlp.down_proj = dn
            mlp.act_fn = _silu_and_mul
            moe.shared_expert = mlp

            gate = nn.Linear(hidden, 1, bias=False, dtype=torch.float32)
            gate.weight.data.copy_(w_gate)
            moe.shared_expert_gate = gate

            def _fwd_shared(inp, apply_gate: bool = True):
                out = torch.nn.functional.linear(
                    _silu_and_mul(torch.nn.functional.linear(inp, gu.weight)), dn.weight
                )
                if apply_gate:
                    out = torch.sigmoid(gate(inp)) * out
                return out

            moe._forward_shared_experts = _fwd_shared
            moe._forward_router_experts = lambda inp, defer_finalize=False, r=rank: (
                routed_partials[r]
            )
            return moe

        ref_shared = torch.sigmoid(torch.nn.functional.linear(x_small, w_gate)) * (
            torch.nn.functional.linear(
                _silu_and_mul(torch.nn.functional.linear(x_small, w_gu)), w_dn
            )
        )
        expected_sum = sum(routed_partials) + ref_shared

        with _mock_op_builder() as (_, calls):
            # min_tokens=0 allocates no decode shards.
            moe_no_hybrid = _make_rank_moe(0)
            op_mod.prepare_moe_layer_for_fused_ep_v2(
                moe_no_hybrid,
                ep=ep,
                ep_rank=0,
                attn_tp_size=ep,
                boundary=_FakeBoundary(),
                min_tokens=0,
                replicate_shared_expert=True,
            )
            self.assertFalse(
                hasattr(moe_no_hybrid.shared_expert, op_mod.SHARED_GATE_UP_SHARD_BUF)
            )

            # min_tokens=16 stages owned 1/EP shards; summing ranks matches ref once.
            rank_outputs = []
            for r in range(ep):
                moe = _make_rank_moe(r)
                op_mod.prepare_moe_layer_for_fused_ep_v2(
                    moe,
                    ep=ep,
                    ep_rank=r,
                    attn_tp_size=ep,
                    boundary=_FakeBoundary(),
                    min_tokens=16,
                    replicate_shared_expert=True,
                )
                gu_buf = getattr(moe.shared_expert, op_mod.SHARED_GATE_UP_SHARD_BUF)
                dn_buf = getattr(moe.shared_expert, op_mod.SHARED_DOWN_SHARD_BUF)
                self.assertEqual(tuple(gu_buf.shape), (2 * (inter // ep), hidden))
                self.assertEqual(tuple(dn_buf.shape), (hidden, inter // ep))
                self.assertNotEqual(
                    gu_buf.data_ptr(), moe.shared_expert.gate_up_proj.weight.data_ptr()
                )
                self.assertNotEqual(
                    dn_buf.data_ptr(), moe.shared_expert.down_proj.weight.data_ptr()
                )
                out = fused_hooks.forward_qwen_fused_ep_moe_v2(
                    lambda *_a, **_kw: self.fail("stock forward must not run"),
                    moe,
                    x_small,
                    fb_small,
                )
                rank_outputs.append(out)
            self.assertEqual(len(calls), 0)
            self.assertTrue(
                torch.allclose(sum(rank_outputs), expected_sum, atol=1e-5, rtol=1e-5)
            )

            # Empty input delegates to original (matching stock M=0 handling).
            orig_empty = []
            empty_x = torch.empty((0, hidden), dtype=torch.float32)
            empty_fb = SimpleNamespace(input_ids=torch.empty((0,), dtype=torch.int32))
            fused_hooks.forward_qwen_fused_ep_moe_v2(
                lambda _m, inp, **_kw: orig_empty.append(inp.shape[0]) or inp,
                moe,
                empty_x,
                empty_fb,
            )
            self.assertEqual(orig_empty, [0])

            # Above threshold (>= 16): fused path runs with full shared_expert, no AR.
            x_big = torch.randn((16, hidden), dtype=torch.float32)
            fb_big = SimpleNamespace(input_ids=torch.zeros((16,), dtype=torch.int32))
            out_big = fused_hooks.forward_qwen_fused_ep_moe_v2(
                lambda *_a, **_kw: self.fail("stock forward must not run"),
                moe,
                x_big,
                fb_big,
            )
            ref_big_shared = moe._forward_shared_experts(x_big, apply_gate=True)
            self.assertEqual(len(calls), 1)
            self.assertTrue(
                torch.allclose(
                    out_big, (x_big + 1.0) + ref_big_shared, atol=1e-5, rtol=1e-5
                )
            )

    def test_replicated_shared_expert_min_tokens_rank0_mask_and_traced_rank(self):
        ep, hidden = 4, 128
        x_small = torch.zeros((8, hidden), dtype=torch.bfloat16)
        fb_small = SimpleNamespace(input_ids=torch.zeros((8,), dtype=torch.int32))
        routed_partials = [
            torch.full((8, hidden), float(r + 1), dtype=torch.bfloat16)
            for r in range(ep)
        ]

        with _mock_op_builder():
            # SimpleNamespace shared_expert has no UnquantizedLinearMethod weights,
            # so prepare falls back to the direct-compile-safe rank-0 mask.
            moes = []
            for r in range(ep):
                moe = Qwen2MoeSparseMoeBlock(
                    ep=ep,
                    hidden=hidden,
                    reduce_results=False,
                    shared_tp_size=1,
                    shared_reduce_results=False,
                )
                moe._forward_router_experts = lambda _inp, defer_finalize=False, r=r: (
                    routed_partials[r]
                )
                op_mod.prepare_moe_layer_for_fused_ep_v2(
                    moe,
                    ep=ep,
                    ep_rank=r,
                    attn_tp_size=ep,
                    boundary=_FakeBoundary(),
                    min_tokens=16,
                    replicate_shared_expert=True,
                )
                self.assertFalse(
                    hasattr(moe.shared_expert, op_mod.SHARED_GATE_UP_SHARD_BUF)
                )
                moes.append(moe)

            # Sum across ranks: routed (1+2+3+4=10) + shared (3, added ONCE) = 13.
            outs = [
                fused_hooks.forward_qwen_fused_ep_moe_v2(
                    lambda *_a, **_kw: self.fail("stock forward must not run"),
                    m,
                    x_small,
                    fb_small,
                )
                for m in moes
            ]
            self.assertTrue(torch.allclose(outs[0], torch.full_like(x_small, 4.0)))
            self.assertTrue(torch.allclose(outs[1], torch.full_like(x_small, 2.0)))
            self.assertTrue(torch.allclose(sum(outs), torch.full_like(x_small, 13.0)))

            # Under direct compile, traced_rank overrides static ep_rank buffer.
            with patch.object(
                op_mod,
                "_TRACED_RANK",
                return_value=torch.tensor([2], dtype=torch.int64),
            ):
                out_r0_as_r2 = fused_hooks.forward_qwen_fused_ep_moe_v2(
                    lambda *_a, **_kw: self.fail("stock forward must not run"),
                    moes[0],
                    x_small,
                    fb_small,
                )
            self.assertTrue(torch.allclose(out_r0_as_r2, torch.full_like(x_small, 1.0)))

            with patch.object(
                op_mod,
                "_TRACED_RANK",
                return_value=torch.tensor([0], dtype=torch.int64),
            ):
                out_r2_as_r0 = fused_hooks.forward_qwen_fused_ep_moe_v2(
                    lambda *_a, **_kw: self.fail("stock forward must not run"),
                    moes[2],
                    x_small,
                    fb_small,
                )
            self.assertTrue(torch.allclose(out_r2_as_r0, torch.full_like(x_small, 6.0)))

            with self.assertRaisesRegex(RuntimeError, "defer_finalize"):
                fused_hooks.forward_qwen_fused_ep_moe_v2(
                    lambda *_a, **_kw: None,
                    moes[0],
                    x_small,
                    fb_small,
                    defer_finalize=True,
                )

            # reduce_results=True runs reduce_moe_output once after masking.
            moe_red = Qwen2MoeSparseMoeBlock(
                ep=ep,
                hidden=hidden,
                reduce_results=True,
                shared_tp_size=1,
                shared_reduce_results=False,
            )
            moe_red._forward_router_experts = lambda _inp, defer_finalize=False: (
                torch.full((8, hidden), 2.0, dtype=torch.bfloat16)
            )
            op_mod.prepare_moe_layer_for_fused_ep_v2(
                moe_red,
                ep=ep,
                ep_rank=0,
                attn_tp_size=ep,
                min_tokens=16,
                replicate_shared_expert=True,
            )
            with patch(
                "sglang.srt.layers.moe.utils.reduce_moe_output",
                side_effect=lambda t: t * 10.0,
            ) as mock_red:
                out_red = fused_hooks.forward_qwen_fused_ep_moe_v2(
                    lambda *_a, **_kw: None, moe_red, x_small, fb_small
                )
            mock_red.assert_called_once()
            self.assertTrue(torch.allclose(out_red, torch.full_like(x_small, 50.0)))

    def test_op_names_distinct_across_knobs(self):
        rg = op_mod.replica_groups_for_tp_dp(32, 32)
        base = op_mod._op_name(
            32, 10, True, "silu", "softmax", 1.0, 128, False, "all_gather", 1024, rg
        )
        sp = op_mod._op_name(
            32, 10, True, "silu", "softmax", 1.0, 128, True, "all_gather", 1024, rg
        )
        push = op_mod._op_name(
            32, 10, True, "silu", "softmax", 1.0, 128, False, "push", 0, rg
        )
        cap256 = op_mod._op_name(
            32, 10, True, "silu", "softmax", 1.0, 256, False, "all_gather", 1024, rg
        )
        agq512 = op_mod._op_name(
            32, 10, True, "silu", "softmax", 1.0, 128, False, "all_gather", 512, rg
        )
        self.assertEqual(len({base, sp, push, cap256, agq512}), 5)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((), id="scalar_num_real"),
        pytest.param((1,), id="1d_num_real"),
    ],
)
def test_forward_masks_padding_rows_and_reduces_shared(shape):
    moe = Qwen2MoeSparseMoeBlock(layer_id=0, reduce_results=True)
    with _mock_op_builder() as (_, fwd_calls):
        op_mod.prepare_moe_layer_for_fused_ep_v2(moe, ep=4, ep_rank=2, attn_tp_size=4)
        x = torch.full((4, 128), 5.0, dtype=torch.bfloat16)
        num_real = torch.full(shape, 2, dtype=torch.int32)
        fb = SimpleNamespace(moe_num_token_non_padded=lambda t=num_real: t)
        out = op_mod.forward_fused_ep_moe_v2(moe, x, fb)
        # routed = x + 1 = 6; shared = 3, all_reduced (*2) = 6 -> total 12.
        assert torch.allclose(out, torch.full_like(x, 12.0))
        gating = fwd_calls[-1][6]
        assert gating.dtype == torch.float32
        assert torch.all(gating[:2] == 1.0)
        assert torch.all(torch.isneginf(gating[2:]))
        assert moe.shared_expert.down_proj.tp_group.calls == 1


@pytest.mark.parametrize(
    "use_oot",
    [
        pytest.param(False, id="in_tree_platform"),
        pytest.param(True, id="oot_platform"),
    ],
)
def test_platform_post_load_model_arms_all_loaders(use_oot):
    from sglang_tpu.platform import TpuOOTPlatform
    from sglang_tpu.tpu_platform import TpuSRTPlatform

    platform = TpuOOTPlatform() if use_oot else TpuSRTPlatform()
    b0 = _FakeBoundary()
    m0 = Qwen2MoeSparseMoeBlock(layer_id=0, reduce_results=False)
    model = nn.ModuleList([_FakeDecoderLayer(m0, b0)])

    # Disabled by default: post_load_model is a no-op.
    with tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.override(False):
        platform.post_load_model(model)
    assert not getattr(m0, op_mod.READY_ATTR, False)

    # Enabled: arms any loaded model (including dummy/presharded/sharded-state).
    with ExitStack() as stack:
        stack.enter_context(_mock_op_builder())
        stack.enter_context(tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.override(True))
        stack.enter_context(
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=_fake_parallel(ep=4, tp=4, world=4, ep_rank=0),
            )
        )
        stack.enter_context(
            patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=_fake_exec_ctx(),
            )
        )
        stack.enter_context(
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=MoeA2ABackend.NONE,
            )
        )
        stack.enter_context(
            patch.object(op_mod, "_resolve_traced_rank", return_value=None)
        )
        platform.post_load_model(model)
    assert getattr(m0, op_mod.READY_ATTR, False)
    assert getattr(b0, op_mod.SUMMED_ATTR, False)


@pytest.mark.parametrize(
    ("device", "should_arm"),
    [
        pytest.param("tpu", True, id="tpu_str_device"),
        pytest.param(SimpleNamespace(type="tpu"), True, id="tpu_torch_device"),
        pytest.param("cpu", False, id="cpu_device"),
    ],
)
def test_get_model_after_hook_respects_device_and_is_idempotent(device, should_arm):
    b0 = _FakeBoundary()
    m0 = Qwen2MoeSparseMoeBlock(layer_id=0, reduce_results=False)
    model = nn.ModuleList([_FakeDecoderLayer(m0, b0)])
    with ExitStack() as stack:
        built, _ = stack.enter_context(_mock_op_builder())
        stack.enter_context(tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.override(True))
        stack.enter_context(
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=_fake_parallel(ep=4, tp=4, world=4, ep_rank=0),
            )
        )
        stack.enter_context(
            patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=_fake_exec_ctx(),
            )
        )
        stack.enter_context(
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=MoeA2ABackend.NONE,
            )
        )
        stack.enter_context(
            patch.object(op_mod, "_resolve_traced_rank", return_value=None)
        )
        ret = fused_hooks.prepare_tpu_fused_ep_moe_v2(
            model, device_config=SimpleNamespace(device=device)
        )
        assert ret is model
        if should_arm:
            # Calling again (e.g. post_load_model after get_model) is a no-op.
            op_mod.prepare_model_for_fused_ep_moe_v2(model)
    assert getattr(m0, op_mod.READY_ATTR, False) is should_arm
    assert len(built) == (1 if should_arm else 0)


@pytest.mark.parametrize(
    ("with_shared", "shared_tp_size", "shared_reduce_results", "expect_reject"),
    [
        pytest.param(True, 4, False, True, id="sharded_reduce_false"),
        pytest.param(True, 4, True, True, id="sharded_reduce_true"),
        pytest.param(True, 1, False, False, id="replicated"),
        pytest.param(False, 1, False, False, id="no_shared"),
    ],
)
def test_replicate_shared_expert_requirement(
    with_shared, shared_tp_size, shared_reduce_results, expect_reject
):
    boundary = _FakeBoundary()
    moe = Qwen2MoeSparseMoeBlock(
        reduce_results=False,
        with_shared=with_shared,
        shared_tp_size=shared_tp_size,
        shared_reduce_results=shared_reduce_results,
    )
    reasons = op_mod.unmet_layer_requirements(
        moe,
        ep=4,
        boundary=boundary,
        capacity=128,
        dispatch="all_gather",
        smem_bytes=1024 * 1024,
        replicate_shared_expert=True,
    )
    if expect_reject:
        assert any("replicated shared_expert" in r for r in reasons), reasons
    else:
        assert reasons == []


@pytest.mark.parametrize("t_in", [1, 16, 64])
def test_fp8_tp_replicated_mlir_export_when_jax_installed(t_in):
    try:
        import jax
        import jax.numpy as jnp
        from jax import export
        from jax.sharding import (
            AbstractDevice,
            AbstractMesh,
            NamedSharding,
        )
        from jax.sharding import PartitionSpec as P
        from jax.sharding import (
            use_abstract_mesh,
        )
    except ImportError:
        pytest.skip("jax not installed in CPU-only environment")

    from sglang_tpu.moe.pallas.fused_moe_v2 import (
        AXIS,
        WeightFormat,
        fused_ep_moe_v2,
    )

    ep, g_local, hidden, inter, topk = 4, 4, 256, 256, 4
    e_total = ep * g_local
    groups = op_mod.replica_groups_for_tp_dp(ep, ep)
    abstract_mesh = AbstractMesh(
        (ep,),
        (AXIS,),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    sharded = NamedSharding(abstract_mesh, P(AXIS))

    args = (
        jax.ShapeDtypeStruct((ep * t_in, hidden), jnp.bfloat16, sharding=sharded),
        jax.ShapeDtypeStruct(
            (e_total, hidden, 2 * inter), jnp.float8_e4m3fn, sharding=sharded
        ),
        jax.ShapeDtypeStruct(
            (e_total, inter, hidden), jnp.float8_e4m3fn, sharding=sharded
        ),
        jax.ShapeDtypeStruct((e_total, 2 * inter), jnp.float32, sharding=sharded),
        jax.ShapeDtypeStruct((e_total, hidden), jnp.float32, sharding=sharded),
        jax.ShapeDtypeStruct((ep * t_in, e_total), jnp.float32, sharding=sharded),
        jax.ShapeDtypeStruct((ep, 1), jnp.int32, sharding=sharded),
    )
    with use_abstract_mesh(abstract_mesh):
        fn = jax.jit(
            lambda x, w1, w2, w1s, w2s, g, r: fused_ep_moe_v2(
                x,
                w1,
                w2,
                w1s,
                w2s,
                g,
                rank=r,
                topk=topk,
                renormalize=True,
                mesh=abstract_mesh,
                capacity=128,
                weight_format=WeightFormat.FP8,
                act_fn="silu",
                scoring_fn="softmax",
                sharded_plan=True,
                token_replica_groups=groups,
                agq_min_local_tokens=1024,
            ),
            out_shardings=sharded,
        )
        exported = export.export(fn, platforms=("tpu",))(*args)
    assert "tpu_custom_call" in exported.mlir_module()
    assert exported.out_avals[0].shape == (ep * t_in, hidden)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
