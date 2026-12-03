# SPDX-License-Identifier: Apache-2.0
"""CPU unit and TPU7x MLIR export tests for ``fused_moe_v2_op``."""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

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
                    "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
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

        # Forward with scalar and 1-D num_token_non_padded masks trailing rows to -inf.
        with _mock_op_builder() as (_, fwd_calls):
            x = torch.full((4, 128), 5.0, dtype=torch.bfloat16)
            for num_real in (
                torch.tensor(2, dtype=torch.int32),
                torch.tensor([2], dtype=torch.int32),
            ):
                fb = SimpleNamespace(moe_num_token_non_padded=lambda t=num_real: t)
                out = op_mod.forward_fused_ep_moe_v2(m0, x, fb)
                # routed = x + 1 = 6; shared = 3, all_reduced (*2) = 6 -> total 12.
                self.assertTrue(torch.allclose(out, torch.full_like(x, 12.0)))
                gating = fwd_calls[-1][6]
                self.assertEqual(gating.dtype, torch.float32)
                self.assertTrue(torch.all(gating[:2] == 1.0))
                self.assertTrue(torch.all(torch.isneginf(gating[2:])))
            self.assertEqual(m0.shared_expert.down_proj.tp_group.calls, 2)

            # Empty input short-circuits without calling the op.
            prev_calls = len(fwd_calls)
            empty = op_mod.forward_fused_ep_moe_v2(
                m0, torch.empty((0, 128), dtype=torch.bfloat16)
            )
            self.assertEqual(tuple(empty.shape), (0, 128))
            self.assertEqual(len(fwd_calls), prev_calls)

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
            specs = fused_hooks.hook_specs()
        self.assertEqual(len(specs), 4)
        for target, _hook, _kind in specs:
            resolved = pkgutil.resolve_name(target)
            self.assertTrue(callable(resolved), f"{target} is not callable")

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

    def test_fp8_tp_replicated_mlir_export_when_jax_installed(self):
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
            self.skipTest("jax not installed in CPU-only environment")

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

        for t_in in (1, 16, 64):
            args = (
                jax.ShapeDtypeStruct(
                    (ep * t_in, hidden), jnp.bfloat16, sharding=sharded
                ),
                jax.ShapeDtypeStruct(
                    (e_total, hidden, 2 * inter), jnp.float8_e4m3fn, sharding=sharded
                ),
                jax.ShapeDtypeStruct(
                    (e_total, inter, hidden), jnp.float8_e4m3fn, sharding=sharded
                ),
                jax.ShapeDtypeStruct(
                    (e_total, 2 * inter), jnp.float32, sharding=sharded
                ),
                jax.ShapeDtypeStruct((e_total, hidden), jnp.float32, sharding=sharded),
                jax.ShapeDtypeStruct(
                    (ep * t_in, e_total), jnp.float32, sharding=sharded
                ),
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
            self.assertIn("tpu_custom_call", exported.mlir_module())
            self.assertEqual(exported.out_avals[0].shape, (ep * t_in, hidden))


if __name__ == "__main__":
    unittest.main()
