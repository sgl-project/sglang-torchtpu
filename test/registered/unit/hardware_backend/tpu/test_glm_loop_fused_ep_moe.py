"""GLM LoopLM fused EP MoE under SP prefill and under attention DP
(sglang_tpu/glm_loop_fused_ep_moe.py), host side.

The kernel itself is a TPU program (test/registered/tpu/kernels/moe/
test_glm_loop_fused_ep_moe.py checks its numbers). Here: an SP slot that takes the
route hands its rows straight to the next slot (no second reduce-scatter) and the
final rows still equal the all-reduce path; a layer the route cannot take is
refused loudly; the torch half passes the kernel its operands and adds the replicated shared
expert; which forwards take it; and the replicated shared expert's weights.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

import sglang_tpu.glm_loop_fused_ep_moe as fused
import sglang_tpu.glm_loop_prefill_sp as sp
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import glm_loop
from sglang.srt.plugins.hook_registry import HookType
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import HOOKS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_glm_loop_prefill_sp as base  # noqa: E402  (the SP toy stack)

WORLD, HIDDEN = base.WORLD, base.HIDDEN


class _FakeFusedRoute:
    """A fused route in the thread harness: this rank's rows of the full MoE sum
    (every rank's expert over every row)."""

    def __init__(self, ranks):
        self.ranks, self.calls = ranks, []

    def forward(self, mlp, rows):
        self.calls.append((mlp.layer_id, tuple(rows.shape)))
        every_row = self.ranks.all_gather(rows)
        weights, ids = base._route_rows(every_row, mlp.w_gate)
        mine = (weights * (ids == mlp.rank)).sum(-1, keepdim=True)
        return self.ranks.reduce_scatter(
            mine * torch.tanh(every_row @ mlp.w_experts[mlp.rank])
        )


def _run_sp_stack():
    rows = 8
    tokens = WORLD * rows
    weights = base._weights(seed=7)
    input_ids = torch.randint(
        0, 64, (tokens,), generator=torch.Generator().manual_seed(2)
    )
    expected = base._all_reduce_path(weights, input_ids)
    ranks = base._Ranks()
    ctxs = [base._AttnCtx() for _ in range(WORLD)]
    route = _FakeFusedRoute(ranks)
    plan = ranks.plan(rows)._replace(fused_moe=route)

    def rank_forward(rank):
        model = base._model(weights, rank, ctxs[rank])
        for layer in model.layers:
            layer.mlp.layer_id = layer.layer_id
        out = sp.forward_model(
            model,
            plan=plan,
            input_ids=input_ids,
            positions=torch.arange(tokens),
            forward_batch=SimpleNamespace(),
            input_embeds=None,
        )
        return out, model

    with base._sp_rank_context(ranks, ctxs):
        results = ranks.run(rank_forward)
    return expected, results, route, rows


class TestSpStackWithFusedMoe(CustomTestCase):
    def test_final_rows_equal_all_reduce_path(self):
        """A fused slot's output is already this rank's rows: the next slot adds it
        without another reduce-scatter (a second one would change the shapes and
        the sum), through the region-entry folds and the exit."""
        expected, results, route, rows = _run_sp_stack()
        for out, model in results:
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
            # The fused slots never routed through the SP route's gathered routes.
            self.assertEqual(model.routed_by_caller, [])
        moe_slots = base._NUM_SLOTS - 1
        self.assertEqual(
            sorted(set(route.calls)), [(i, (rows, HIDDEN)) for i in range(1, 5)]
        )
        self.assertEqual(len(route.calls), WORLD * moe_slots)


class _FakeOp:
    def __init__(self, rows=4):
        self.rows, self.operands = rows, None

    def __call__(self, *operands):
        self.operands = operands
        return torch.full((self.rows, HIDDEN), 1.0)


def _linear(k, n):
    return SimpleNamespace(
        weight=torch.zeros(k, n, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(n, 1),
    )


class _Gate:
    def __init__(self):
        self.e_score_correction_bias = torch.zeros(4, dtype=torch.bfloat16)
        self.e_score_correction_bias_vl = None

    def __call__(self, rows):
        return rows[:, :4] * 2


def _mlp(layer_id=5, **overrides):
    """A DeepseekV2MoE as the route reads it: GLM's routing and fp8 EP16 experts."""
    experts = SimpleNamespace(
        moe_runner_config=SimpleNamespace(activation="silu", swiglu_limit=None),
        w13_weight=torch.zeros(2, HIDDEN, 8, dtype=torch.float8_e4m3fn),
        w2_weight=torch.zeros(2, 4, HIDDEN, dtype=torch.float8_e4m3fn),
        w13_weight_scale=torch.ones(2, 1, 1, 8),
        w2_weight_scale=torch.ones(2, 1, 1, HIDDEN),
        weight_block_size=None,
    )
    mlp = SimpleNamespace(
        layer_id=layer_id,
        is_hash=False,
        gate=_Gate(),
        topk=SimpleNamespace(
            topk_config=SimpleNamespace(
                scoring_func="sigmoid",
                renormalize=True,
                custom_routing_function=None,
                num_expert_group=1,
                topk_group=1,
            )
        ),
        experts=experts,
        num_fused_shared_experts=0,
        _shared_expert_tp1=False,
        shared_experts=SimpleNamespace(
            gate_up_proj=_linear(HIDDEN, 8), down_proj=_linear(4, HIDDEN)
        ),
        _expert_location_dispatch_info=lambda: None,
    )
    for key, value in overrides.items():
        setattr(mlp, key, value)
    return mlp


class TestFusedMoeForward(CustomTestCase):
    def _forward(self, shared, mlp):
        op = _FakeOp()
        route = fused.GlmLoopFusedMoe(min_tokens=2048, shared=shared, op=op)
        rows = torch.randn(4, HIDDEN)
        with mock.patch(
            "sglang.srt.layers.dp_attention._rank_tensor",
            return_value=torch.tensor(3),
        ):
            out = route.forward(mlp, rows)
        return out, op.operands, rows

    def test_tp_shared_operands(self):
        mlp = _mlp()
        out, operands, rows = self._forward(fused.SHARED_TP, mlp)
        torch.testing.assert_close(out, torch.ones(4, HIDDEN))
        self.assertEqual(len(operands), 12)
        torch.testing.assert_close(operands[0], rows)
        torch.testing.assert_close(operands[1], rows[:, :4] * 2)
        self.assertIs(operands[2], mlp.experts.w13_weight)
        self.assertIs(operands[5], mlp.experts.w2_weight_scale)
        self.assertEqual(operands[6].dtype, torch.float32)
        self.assertEqual(operands[7].tolist(), [[3]])
        self.assertEqual(operands[7].dtype, torch.int32)
        self.assertIs(operands[8], mlp.shared_experts.gate_up_proj.weight)
        self.assertIs(operands[10], mlp.shared_experts.down_proj.weight)

    def test_replicated_shared_expert_is_added(self):
        mlp = _mlp()
        setattr(mlp, fused.REPLICATED_SHARED_ATTR, lambda rows: rows * 0 + 2)
        out, operands, _ = self._forward(fused.SHARED_REPLICATED, mlp)
        self.assertEqual(len(operands), 8)
        torch.testing.assert_close(out, torch.full((4, HIDDEN), 3.0))

    def test_unsupported_layers_are_refused(self):
        """An opted-in route must not fall back silently: the A/B would measure
        the wrong graph."""
        cases = {
            "hash": dict(is_hash=True),
            "fused shared": dict(num_fused_shared_experts=1),
            "tp1 shared": dict(_shared_expert_tp1=True),
            "remap": dict(_expert_location_dispatch_info=lambda: object()),
        }
        for name, overrides in cases.items():
            with self.subTest(name):
                mlp = _mlp(**overrides)
                route = fused.GlmLoopFusedMoe(
                    min_tokens=2048, shared=fused.SHARED_TP, op=_FakeOp()
                )
                with self.assertRaisesRegex(RuntimeError, "cannot take the fused"):
                    route.forward(mlp, torch.randn(4, HIDDEN))
        mlp = _mlp()
        mlp.experts.w13_weight_scale = torch.ones(2, 8, dtype=torch.bfloat16)
        self.assertIn("f32", fused._unsupported_reason(mlp))
        mlp = _mlp()
        mlp.experts.weight_block_size = [128, 128]
        self.assertIn("block", fused._unsupported_reason(mlp))


class TestWhichForwardsTakeFused(CustomTestCase):
    def test_min_tokens(self):
        route = fused.GlmLoopFusedMoe(min_tokens=4096, shared="tp", op=None)
        switch = sp.GlmLoopPrefillSp(
            min_tokens=2048,
            world=16,
            all_gather=None,
            reduce_scatter=None,
            fused_moe=route,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, can_run_tbo=False)
        got = {
            tokens: switch.plan_for(fb, num_tokens=tokens, captures_aux=False).fused_moe
            for tokens in (2048, 4096, 8192)
        }
        self.assertEqual(got, {2048: None, 4096: route, 8192: route})

    def test_off_and_bad_plan(self):
        self.assertIsNone(fused.build_fused_moe(None, world=16))
        with (
            tpu_envs.SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS.override(2048),
            tpu_envs.SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED.override("both"),
        ):
            with self.assertRaises(ValueError):
                fused.build_fused_moe(None, world=16)


class _Stub(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.w = nn.Parameter(torch.zeros(1))


class _MoeSlot(nn.Module):
    def __init__(self, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.mlp = nn.Module()
        self.mlp.shared_experts = SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                input_size=HIDDEN, quant_method=SimpleNamespace(quant_config="fp8")
            ),
            down_proj=SimpleNamespace(input_size=4),
        )


class TestReplicatedSharedWeights(CustomTestCase):
    def test_stream_repeats_shared_expert_tensors(self):
        stream = [
            ("model.language_model.layers.5.mlp.shared_experts.gate_proj.weight", 1),
            ("model.language_model.layers.5.mlp.experts.3.up_proj.weight", 2),
            (
                "model.language_model.layers.5.mlp.shared_experts.down_proj.weight_scale_inv",
                3,
            ),
        ]
        out = list(fused.with_replicated_shared_weights(iter(stream)))
        self.assertEqual(
            out,
            [
                stream[0],
                (
                    "model.language_model.layers.5.mlp.shared_experts_replicated.gate_proj.weight",
                    1,
                ),
                stream[1],
                stream[2],
                (
                    "model.language_model.layers.5.mlp.shared_experts_replicated.down_proj.weight_scale_inv",
                    3,
                ),
            ],
        )

    def test_alias_slots_share_the_source_copy(self):
        """Only the slots whose weights the checkpoint supplies own (register) a
        copy; later loop cycles read their cycle-0 slot's copy."""
        layers = [_MoeSlot(i) for i in range(4)]
        model = SimpleNamespace(
            layers=layers, loop_layout=SimpleNamespace(alias_pairs=((3, 1),))
        )
        with mock.patch.object(
            fused, "_moe_slots", side_effect=lambda m: ((l.layer_id, l) for l in layers)
        ):
            with mock.patch("sglang.srt.models.deepseek_v2.DeepseekV2MLP", _Stub):
                fused.attach_replicated_shared_experts(model)
        attr = fused.REPLICATED_SHARED_ATTR
        copies = [getattr(l.mlp, attr) for l in layers]
        self.assertIs(copies[3], copies[1])
        self.assertEqual(len({id(c) for c in copies}), 3)
        self.assertIn(attr, dict(layers[1].mlp.named_children()))
        self.assertNotIn(attr, dict(layers[3].mlp.named_children()))
        self.assertEqual(
            copies[0].kwargs,
            dict(
                hidden_size=HIDDEN,
                intermediate_size=4,
                hidden_act="silu",
                quant_config="fp8",
                reduce_results=False,
                prefix=f"model.layers.0.mlp.{attr}",
                tp_rank=0,
                tp_size=1,
            ),
        )

    def test_load_weights_hook(self):
        targets = {target: (fn, kind) for target, fn, kind in HOOKS}
        fn, kind = targets[
            "sglang.srt.models.glm_loop.GlmLoopForConditionalGeneration.load_weights"
        ]
        self.assertIs(kind, HookType.AROUND)
        self.assertTrue(callable(glm_loop.GlmLoopForConditionalGeneration.load_weights))
        stream = [("model.layers.1.mlp.shared_experts.up_proj.weight", 0)]

        def loaded(prefill_sp, token_local_moe=None):
            causal_lm = SimpleNamespace(
                model=SimpleNamespace(
                    prefill_sp=prefill_sp, token_local_moe=token_local_moe
                )
            )
            return fn(lambda lm, w: [n for n, _ in w], causal_lm, iter(stream))

        replicated = SimpleNamespace(fused_moe=SimpleNamespace(shared="replicated"))
        tp = SimpleNamespace(fused_moe=SimpleNamespace(shared="tp"))
        self.assertEqual(len(loaded(None)), 1)
        self.assertEqual(len(loaded(SimpleNamespace(fused_moe=None))), 1)
        self.assertEqual(len(loaded(tp)), 1)
        self.assertEqual(len(loaded(replicated)), 2)
        # The attention-DP route loads the copies too.
        self.assertEqual(len(loaded(None, SimpleNamespace(shared="tp"))), 1)
        self.assertEqual(len(loaded(None, SimpleNamespace(shared="replicated"))), 2)


class TestAttentionDpRoute(CustomTestCase):
    """The same kernel on each rank's own tokens under attention DP
    (SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS)."""

    def _route(self, op=None):
        return fused.GlmLoopDpFusedMoe(
            min_tokens=1024, shared=fused.SHARED_TP, op=op, rank_axis="attn_dp"
        )

    def test_which_forwards(self):
        route = self._route()

        def applies(mode=ForwardMode.EXTEND, tokens=2048, tbo=False):
            fb = SimpleNamespace(
                forward_mode=mode, can_run_tbo=tbo, input_ids=torch.zeros(tokens)
            )
            return route.applies(fb)

        self.assertTrue(applies())
        self.assertTrue(applies(tokens=1024))
        self.assertFalse(applies(tokens=512))
        self.assertFalse(applies(mode=ForwardMode.DECODE))
        self.assertFalse(applies(mode=ForwardMode.TARGET_VERIFY))
        self.assertFalse(applies(tbo=True))
        with mock.patch(
            "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
            return_value=object(),
        ):
            self.assertFalse(applies())

    def test_rank_operand_is_the_dp_rank(self):
        op = _FakeOp()
        with mock.patch(
            "sglang.srt.layers.dp_attention._rank_tensor",
            side_effect=lambda axis, device: torch.tensor(
                {"attn_tp": 0, "attn_dp": 11}[axis]
            ),
        ):
            self._route(op).forward(_mlp(), torch.randn(4, HIDDEN))
        self.assertEqual(op.operands[7].tolist(), [[11]])
        self.assertEqual(op.operands[7].dtype, torch.int32)

    def test_off_and_layouts(self):
        self.assertIsNone(fused.build_dp_fused_moe(None))

        def reason(**layout):
            parallel = SimpleNamespace(
                **{
                    **dict(
                        tp_size=16,
                        attn_dp_size=16,
                        attn_tp_size=1,
                        attn_dp_rank=3,
                        pp_size=1,
                    ),
                    **layout,
                }
            )
            with (
                mock.patch(
                    "sglang.srt.runtime_context.get_parallel", return_value=parallel
                ),
                mock.patch("torch.distributed.get_world_size", return_value=16),
                mock.patch("torch.distributed.get_rank", return_value=3),
                mock.patch.object(fused, "_ineligible_reason", return_value=None),
            ):
                return fused._dp_ineligible_reason(None)

        self.assertIsNone(reason())
        self.assertIsNone(
            reason(attn_dp_size=8, attn_tp_size=2, attn_dp_rank=1, attn_tp_rank=1)
        )
        self.assertIn("attention DP 8", reason(attn_dp_size=8, attn_tp_size=1))
        self.assertIn("pipeline", reason(pp_size=2))
        self.assertIn("rank order", reason(attn_dp_rank=4))

    def test_seam_hook(self):
        targets = {target: (fn, kind) for target, fn, kind in HOOKS}
        fn, kind = targets["sglang.srt.models.glm_loop.build_glm_loop_token_local_moe"]
        self.assertIs(kind, HookType.AROUND)
        self.assertIsNone(glm_loop.build_glm_loop_token_local_moe(None))
        # Flag off: core's answer.
        self.assertEqual(fn(lambda model: "core", None), "core")


if __name__ == "__main__":
    unittest.main()
