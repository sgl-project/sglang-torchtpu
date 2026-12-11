"""SGLANG_TPU_DSV41_L2_VERIFY_MK (l2_verify_mk, l2_mk_program, kernels/l2_mk_writer,
kernels/l2_mk_unfused): off by default with no hook registered; engages only under
the planner's conditions; splits the 40 layers into the 9 plain segments between
the index layers; runs a segment at its first layer and closes it with the serving
MoE post at its last; its local writer updates the SWA pages bit for bit as the
unfused publish; and its program exports for TPU on 8 CPU devices with the
unfused-chain stub."""

import importlib.util
import logging
import os
import re
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import torch

from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog
from sglang_tpu.models.deepseek_v41 import l2_verify_mk as l2
from sglang_tpu.models.deepseek_v41.kernels import l2_mk_writer, paged_swa

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

# A-333 section 3: DSv4.1 Flash's index layers and the plain segments between them.
INDEX_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
A333_SEGMENTS = (
    (0, 1),
    (3, 4, 5, 6, 7),
    (9, 10, 11, 12, 13),
    (15, 16, 17, 18, 19),
    (21, 22, 23),
    (25, 26, 27),
    (29, 30, 31),
    (33, 34, 35),
    (37, 38, 39),
)
# kernels/l2_mk_segment.LAYER_WEIGHTS / EXPERT_TABLES (mk/dsv41-l2-rung2, 3189fc19d8)
# without "swa": the names the integration must hand the kernel.
KERNEL_LAYER_WEIGHTS = (
    "attn_mix", "attn_scale", "attn_base", "attn_norm", "qa_w", "qa_s", "q_norm",
    "kv_norm", "wq_b", "wq_b_s", "sink", "wo_a", "wo_a_s", "wo_b", "wo_b_s",
    "ffn_mix", "ffn_scale", "ffn_base", "ffn_norm", "gate_w", "gate_bias",
    "sh_w13", "sh_s13", "sh_w2", "sh_s2",
)  # fmt: skip
KERNEL_EXPERT_TABLES = ("w1", "w2", "s1", "s2")


def _kernel_contract(
    y, residual, post, comb, pre, positions, rope_table, inv_rope, starts, swa_meta,
    main_words, main_scales, main_counts, layers, experts, rank, *, layer_kinds=None,
    route_bias=None, swa_overlay=True, sm_scale=512**-0.5, rms_eps=1e-6, hc_eps=1e-6,
    sinkhorn=20, norm_eps=1e-6, qa_eps=1e-6, cfg=None, interpret=None,
):  # fmt: skip
    """kernels/l2_mk_segment.segment_call's signature at 3189fc19d8."""


_GOOD_BOOT = dict(
    mode="segment",
    attn_tp=8,
    attn_dp=1,
    tp=8,
    pp=1,
    ep=4,
    local_expert_moe=True,
    loop_max_rows=64,
    fused_ep=False,
    tp8_layout=True,
    device_kind="TPU7x",
)


def _plan(mode="segment", allowed=None):
    return l2.Plan(
        mode=mode,
        kernel="stub",
        writer="xla",
        segments=prog.plain_segments(40, INDEX_LAYERS),
        allowed=allowed,
        loop_max_rows=64,
        topk=6,
        moe_tp=2,
    )


class _Isolated(CustomTestCase):
    """Each case starts from an unprepared process."""

    def setUp(self):
        for table in (l2._PLAN, l2._MODEL):
            table.clear()
        for table in (l2._STAND_INS, l2._STATICS, l2._SEGMENT_REASON):
            table.clear()
        l2._LOGGED.clear()


# --------------------------------------------------------------------------- #
# Flag and gates.
# --------------------------------------------------------------------------- #
class TestFlagAndGates(_Isolated):
    def test_off_by_default_registers_no_hook(self):
        from sglang_tpu.models.deepseek_v41 import hooks

        self.assertEqual(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.get(), "off")
        self.assertEqual(l2.hook_specs(), [])
        self.assertFalse(
            any(spec[1] is l2.forward_layer for spec in hooks.hook_specs())
        )
        for value in ("layer", "segment"):
            with tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override(value):
                targets = [spec[0] for spec in hooks.hook_specs()]
            # The targets must exist in core: a rename would disable the hook.
            for target in (
                "sglang.srt.models.deepseek_v4_platform_stage.NonCudaDecoderMixin"
                ".forward_hc_pre_from_prev",
                "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            ):
                self.assertIn(target, targets)
                module, cls, attr = target.rsplit(".", 2)
                self.assertTrue(
                    hasattr(getattr(importlib.import_module(module), cls), attr)
                )
        with tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("on"):
            with self.assertRaisesRegex(ValueError, "off', 'layer', 'segment"):
                l2.hook_specs()

    def test_boot_gate_is_the_planner_conditions(self):
        self.assertIsNone(prog.boot_reason(**_GOOD_BOOT))
        for change, why in (
            (dict(mode="off"), "mode=off"),
            (dict(attn_tp=4), "attn_tp=4"),
            (dict(attn_dp=2), "attn_dp=2"),
            (dict(tp8_layout=False), "tp8_layout_off"),
            (dict(local_expert_moe=False), "local_expert_moe_off"),
            (dict(fused_ep=True), "local_expert_moe_off"),
            (dict(ep=8), "ep=8"),
            (dict(loop_max_rows=16), "expert_loop_max_rows=16"),
            (dict(device_kind="TPU v6 lite"), "device=TPU v6 lite"),
        ):
            self.assertEqual(prog.boot_reason(**{**_GOOD_BOOT, **change}), why)

    def test_boot_gate_reads_the_attention_layout(self):
        """attn_tp / attn_dp come from the attention fields, and the kernel's
        EP rank (mesh rank // moe-TP) must be this rank's."""
        parallel = SimpleNamespace(
            attn_tp_size=8, attn_dp_size=1, tp_size=8, pp_size=1, moe_ep_size=4,
            moe_ep_rank=1, attn_tp_rank=3,
        )  # fmt: skip
        patches = (
            mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            mock.patch("sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled", return_value=True),
            mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe.is_enabled", return_value=True),
            mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._loop_max_rows", return_value=64),
            mock.patch("sglang_tpu.models.deepseek_v41.fused_ep_op.is_dsv41_fused_ep_enabled", return_value=False),
            mock.patch("sglang_tpu.pallas_export.get_pallas_tpu_device_kind", return_value="TPU7x"),
        )  # fmt: skip
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        with mock.patch.object(prog, "kernel_available", return_value=False):
            self.assertEqual(l2._boot_reason("segment"), "no_kernel")
            with tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB.override(True):
                self.assertIsNone(l2._boot_reason("segment"))
        with mock.patch.object(prog, "kernel_available", return_value=True):
            self.assertIsNone(l2._boot_reason("layer"))
            parallel.moe_ep_rank = 0
            self.assertEqual(l2._boot_reason("layer"), "moe_ep_rank=0@tp_rank=3")
            parallel.moe_ep_rank, parallel.attn_tp_size = 1, 4
            self.assertEqual(l2._boot_reason("layer"), "attn_tp=4")

    def test_verify_rows(self):
        for rows in prog.VERIFY_ROWS:
            self.assertIsNone(prog.rows_reason(rows, 64))
        for rows in (1, 8, 30, 48):
            self.assertEqual(prog.rows_reason(rows, 64), f"rows={rows}")
        self.assertIsNone(prog.rows_reason(12, 12))
        self.assertEqual(prog.rows_reason(18, 12), "rows=18>expert_loop_max_rows=12")

    def test_prepare_logs_the_boot_decision(self):
        class DeepseekV4ForCausalLM(SimpleNamespace):
            pass

        class Decoder(SimpleNamespace):  # weakly referenced by the plan
            pass

        config = SimpleNamespace(
            num_hidden_layers=40,
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=list(INDEX_LAYERS),
            num_experts_per_tok=6,
        )
        model = DeepseekV4ForCausalLM(model=Decoder(config=config))
        tpu = SimpleNamespace(type="tpu")
        self.assertIs(l2.prepare("r", SimpleNamespace(), tpu), "r")  # not the target
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"),
            mock.patch.object(l2, "_boot_reason", return_value="attn_dp=8"),
            self.assertLogs(l2.logger, logging.INFO) as logs,
        ):
            self.assertIs(l2.prepare("r", model, tpu), "r")
        self.assertIn("used=False mode=segment why=attn_dp=8", logs.output[0])
        self.assertEqual(l2._PLAN, [])
        parallel = SimpleNamespace(tp_size=8, moe_ep_size=4)
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"),
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS.override("3-7,21-23"),
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB.override(True),
            mock.patch.object(l2, "_boot_reason", return_value=None),
            mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._loop_max_rows", return_value=64),
            mock.patch("sglang_tpu.twoshot_all_reduce._mesh_rank") as mesh_rank,
            mock.patch("sglang_tpu.twoshot_all_reduce._ensure_rank_tensors"),
            self.assertLogs(l2.logger, logging.INFO) as logs,
        ):  # fmt: skip
            l2.prepare("r", model, tpu)
        mesh_rank.assert_called_once_with(8)
        self.assertIn(
            "used=True mode=segment kernel=stub writer=xla segments=3-7,21-23",
            logs.output[0],
        )
        self.assertEqual(l2._PLAN[0].segments, A333_SEGMENTS)
        self.assertEqual(l2._PLAN[0].moe_tp, 2)


# --------------------------------------------------------------------------- #
# Segments.
# --------------------------------------------------------------------------- #
class TestSegments(CustomTestCase):
    def test_nine_plain_segments_between_the_index_layers(self):
        config = SimpleNamespace(
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=list(INDEX_LAYERS),
        )
        index = l2.index_layers(config)
        self.assertEqual(index, INDEX_LAYERS)
        segments = prog.plain_segments(40, index)
        self.assertEqual(segments, A333_SEGMENTS)
        self.assertFalse(set(INDEX_LAYERS) & {i for s in segments for i in s})
        self.assertEqual(
            sorted({i for s in segments for i in s} | set(index)), list(range(40))
        )
        self.assertEqual(prog.calls((3, 4, 5), "segment"), ((3, 4, 5),))
        self.assertEqual(prog.calls((3, 4, 5), "layer"), ((3,), (4,), (5,)))

    def test_segment_filter(self):
        self.assertIsNone(prog.parse_segment_filter(""))
        self.assertEqual(
            prog.parse_segment_filter("3-7, 21-23,9"), {(3, 7), (21, 23), (9, 9)}
        )
        with self.assertRaisesRegex(ValueError, "first-last"):
            prog.parse_segment_filter("3..7")
        plan = _plan(allowed=frozenset({(3, 7)}))
        self.assertTrue(l2._allowed(plan, (3, 4, 5, 6, 7)))
        self.assertFalse(l2._allowed(plan, (9, 10, 11, 12, 13)))


# --------------------------------------------------------------------------- #
# Layer structure and weights.
# --------------------------------------------------------------------------- #
def _meta(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def _fake_layer(layer_id, *, engram=None, ratio=2, compressor=None, table=None):
    """A plain decoder layer with the serving tensor forms (meta tensors)."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe, tp8_wo_a
    from sglang_tpu.models.deepseek_v41.attention_tp import SINK_ROW
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

    bf, f32, fp8, fp4 = (
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.float4_e2m1fn_x2,
    )

    def norm(width, mixed=False):
        out = SimpleNamespace(weight=_meta((width,), bf), variance_epsilon=1e-6)
        if mixed:
            setattr(out, _PACKED, _meta((20480, 128), bf))
        return out

    def linear(k, n):
        return SimpleNamespace(
            weight=_meta((k, n), fp8), weight_scale=_meta((n, 1), f32)
        )

    attn_mqa = SimpleNamespace(scaling=512**-0.5)
    setattr(attn_mqa, SINK_ROW, _meta((1, 8), f32))
    attn = SimpleNamespace(
        compress_ratio=ratio, compressor=compressor, indexer=None,
        use_mega_attention=False, fuse_wqa_wkv=True, eps=1e-6,
        wqkv_a=linear(5120, 1792), q_norm=norm(1280), kv_norm=norm(512),
        wq_b=linear(1280, 4096), attn_mqa=attn_mqa,
        dsv41_tp8_wa=_meta((4096, 1024), fp8), dsv41_tp8_sa=_meta((1024,), f32),
        wo_b=linear(1024, 5120), freqs_cis=table if table is not None else _meta((8, 128), f32),
    )  # fmt: skip
    setattr(attn, tp8_wo_a._ATTR, True)
    experts = SimpleNamespace(
        _local_expert_w1=_meta((4, 64, 32), fp4),
        _local_expert_w2=_meta((4, 32, 32), fp4),
        _local_expert_w1_scale=_meta((32, 64), f32),
        _local_expert_w2_scale=_meta((16, 64), f32),
    )
    setattr(experts, local_expert_moe.READY_ATTR, True)
    setattr(experts, local_expert_moe._KEY_ATTR, (96, 1152))
    mlp = SimpleNamespace(
        gate=SimpleNamespace(weight=_meta((384, 5120), bf), e_score_correction_bias=_meta((384,), f32)),
        shared_experts=SimpleNamespace(gate_up_proj=linear(5120, 576), down_proj=linear(288, 5120)),
        experts=experts, routed_scaling_factor=1.5, tp_size=8,
    )  # fmt: skip
    return SimpleNamespace(
        layer_id=layer_id, engram=engram, self_attn=attn, mlp=mlp,
        hc_cfg=mhc.HcConfig(mult=4, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-6, hidden=5120,
                            pre_from_prev=True, cp_prefill=False),
        input_layernorm=norm(5120, True), post_attention_layernorm=norm(5120, True),
        hc_attn_scale=_meta((3,), f32), hc_attn_base=_meta((24,), f32),
        hc_ffn_scale=_meta((3,), f32), hc_ffn_base=_meta((24,), f32),
    )  # fmt: skip


class TestLayerStructure(CustomTestCase):
    def test_operands_match_the_kernel_contract(self):
        self.assertEqual(prog.LAYER_WEIGHTS, KERNEL_LAYER_WEIGHTS)
        self.assertEqual(prog.EXPERT_TABLES, KERNEL_EXPERT_TABLES)
        if importlib.util.find_spec(
            "sglang_tpu.models.deepseek_v41.kernels.l2_mk_segment"
        ):
            from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment

            self.assertEqual(
                tuple(n for n in l2_mk_segment.LAYER_WEIGHTS if n != "swa"),
                prog.LAYER_WEIGHTS,
            )
            self.assertEqual(l2_mk_segment.EXPERT_TABLES, prog.EXPERT_TABLES)
        self.assertEqual(set(l2._FORMS), set(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES))
        # Every [N, 1] serving scale is flattened for the kernel, and only those.
        self.assertEqual(
            {n for n, (_, rank) in l2._FORMS.items() if rank is None},
            set(prog._FLAT_SCALES),
        )
        weights = l2.layer_weights(_fake_layer(3))
        self.assertEqual(len(weights), len(l2._FORMS))
        self.assertEqual(
            prog.to_contract("wq_b_s", jnp.zeros((4096, 1))).shape, (4096,)
        )
        self.assertEqual(
            prog.to_contract("gate_w", jnp.zeros((384, 5120))).shape, (5120, 384)
        )

    def test_program_calls_the_kernel_as_its_contract(self):
        """The program body must call segment_call with arguments the kernel
        takes (the real module once present, else its contract), each layer's
        weights plus its pool under ``swa``."""
        import inspect

        target = _kernel_contract
        if importlib.util.find_spec(
            "sglang_tpu.models.deepseek_v41.kernels.l2_mk_segment"
        ):
            from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment

            target = l2_mk_segment.segment_call

        class Bound(Exception):
            pass

        def bind(*args, **kwargs):
            raise Bound(inspect.signature(target).bind(*args, **kwargs))

        layers = (3, 4, 5)
        static = prog.SegmentStatic(
            layers=layers, kinds=(2,) * 3, sm_scale=0.04, rms_eps=1e-6, hc_eps=1e-6,
            sinkhorn=20, norm_eps=1e-6, qa_eps=1e-6, logical_inter=1152, topk=6,
            routed_scale=1.5, moe_tp=2, kernel="l2_mk_segment", writer="xla",
        )  # fmt: skip
        operands = [
            np.full((2, 2), i, np.float32) for i in range(len(prog.operand_names(3)))
        ]
        with mock.patch.object(prog, "resolve_kernel", return_value=(bind, False)):
            with self.assertRaises(Bound) as raised:
                prog.build_body(static)(*operands)
        arguments = raised.exception.args[0].arguments
        self.assertEqual(arguments["layer_kinds"], (2, 2, 2))
        self.assertEqual(len(arguments["layers"]), 3)
        self.assertEqual(len(arguments["experts"]), 3)
        names = prog.operand_names(3)
        pool = names.index("l1.swa")
        self.assertEqual(arguments["layers"][1]["swa"][0, 0], pool)
        self.assertEqual(set(arguments["layers"][1]), set(prog.LAYER_WEIGHTS) | {"swa"})

    def test_layer_gate(self):
        from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

        self.assertIsNone(l2._layer_reason(_fake_layer(3)))
        self.assertEqual(
            l2._layer_reason(_fake_layer(2, compressor=object())), "index_layer"
        )
        self.assertEqual(l2._layer_reason(_fake_layer(1, ratio=0)), "ratio=0")
        unpacked = _fake_layer(3)
        delattr(unpacked.post_attention_layernorm, _PACKED)
        self.assertEqual(l2._layer_reason(unpacked), "missing:ffn_mix")
        bf16_wo_b = _fake_layer(3)
        bf16_wo_b.self_attn.wo_b.weight = _meta((1024, 5120), torch.bfloat16)
        self.assertEqual(l2._layer_reason(bf16_wo_b), "dtype:wo_b=torch.bfloat16")
        hashed = _fake_layer(3)
        hashed.mlp.gate.e_score_correction_bias = None
        self.assertEqual(l2._layer_reason(hashed), "router")

    def test_engram_only_on_a_first_layer(self):
        """The loop adds Engram to the residual before a layer's call: fine at a
        segment's first layer, wrong inside one (segment [0-1] has Engram L1)."""
        table = _meta((8, 128), torch.float32)
        layers = [_fake_layer(i, table=table) for i in range(8)]
        model = SimpleNamespace(layers=layers)
        layers[3].engram = object()
        self.assertIsNone(l2._structural_reason(model, (3, 4, 5, 6, 7)))
        layers[5].engram = object()
        self.assertEqual(l2._structural_reason(model, (3, 4, 5, 6, 7)), "engram@5")
        mixed = [
            _fake_layer(i, table=table, ratio=1 if i == 4 else 2) for i in range(8)
        ]
        self.assertEqual(
            l2._structural_reason(SimpleNamespace(layers=mixed), (3, 4, 5)),
            "ratios=[1, 2]",
        )


# --------------------------------------------------------------------------- #
# The hook: entry, stand-ins, close.
# --------------------------------------------------------------------------- #
class _FakeOp:
    """Records each call; returns the seam + 1 and fresh pools."""

    def __init__(self):
        self.calls = []

    def __call__(self, step, weights, pools, layers):
        self.calls.append((list(step), list(layers)))
        by_name = dict(zip(prog.STEP_OPERANDS, step))
        seam = [by_name[n] + 1 for n in prog.OUTPUTS]
        return seam + [p + 7 for p in pools]


class TestHookFlow(_Isolated):
    T = 6

    def _drive(self, mode, start, end):
        layers = [SimpleNamespace(layer_id=i) for i in range(40)]
        for layer in layers:
            layer._init_boundaries = mock.Mock()
            layer.ffn_hc = f"ffn_hc{layer.layer_id}"
            layer.next_boundary = f"boundary{layer.layer_id + 1}"
            layer.mlp = SimpleNamespace(tp_size=8)
        model = SimpleNamespace(layers=layers)
        l2._PLAN[:] = [_plan(mode)]
        l2._MODEL[:] = [lambda: model]
        pages = {i: torch.zeros(2, 64, 512, dtype=torch.bfloat16) for i in range(40)}
        pool = SimpleNamespace(get_swa_pages=lambda i: pages[i])
        shared = {n: torch.full((1,), i) for i, n in enumerate(prog.STEP_OPERANDS)}
        fake_op = _FakeOp()
        closed = mock.Mock(
            side_effect=lambda hc, y, r, **kw: mhc.HcState(
                r + 100, kw["precomputed"][0]
            )
        )
        unfused = []  # (residual, pre) each unfused layer returned

        def run_unfused(layer, **kw):
            unfused.append((kw["state"].residual + 1, torch.rand(self.T, 4)))
            return mhc.HcState(*unfused[-1])

        original = mock.Mock(side_effect=run_unfused)
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True)
        )
        state = mhc.HcState(
            torch.arange(self.T * 4 * 5120, dtype=torch.float32)
            .reshape(self.T, 4, 5120)
            .bfloat16(),
            torch.rand(self.T, 4),
        )
        seen = []
        with (
            mock.patch.object(l2, "_call_reason", return_value=None),
            mock.patch.object(l2, "_step_inputs", return_value=(shared, pool)),
            mock.patch.object(l2, "_static", return_value=None),
            mock.patch.object(l2, "layer_weights", side_effect=lambda layer: [torch.ones(1) * layer.layer_id]),
            mock.patch.object(l2, "_op", return_value=fake_op),
            mock.patch.object(mhc, "run_moe_post", closed),
        ):  # fmt: skip
            for i in range(start, end):
                state = l2.forward_layer(
                    original, layers[i], positions=None, state=state, input_ids=None,
                    forward_batch=forward_batch, input_ids_global=None,
                )  # fmt: skip
                seen.append(state)
        return SimpleNamespace(
            seen=seen, op=fake_op, closed=closed, original=original, pages=pages,
            layers=layers, unfused=unfused,
        )  # fmt: skip

    def test_segment_mode_runs_once_and_closes_at_the_last_layer(self):
        run = self._drive("segment", 2, 9)
        # Index layers 2 and 8 run unfused; 3-7 is one call.
        self.assertEqual(
            [c.args[0].layer_id for c in run.original.call_args_list], [2, 8]
        )
        self.assertEqual([layers for _, layers in run.op.calls], [[3, 4, 5, 6, 7]])
        step = dict(zip(prog.STEP_OPERANDS, run.op.calls[0][0]))
        # The entry seam folds nothing into the incoming residual.
        self.assertTrue((step["y"] == 0).all() and (step["post"] == 0).all())
        self.assertTrue(torch.equal(step["comb"][0], torch.eye(4)))
        residual, pre = run.unfused[0]  # layer 2's output feeds layer 3
        self.assertTrue(torch.equal(step["residual"], residual.flatten(1)))
        self.assertIs(step["pre"], pre)
        self.assertIsNone(run.seen[0].streams)  # released, as the original does
        # Layers 3-6 hand on a stand-in with no residual; layer 7 closes.
        for stand_in in run.seen[1:5]:
            self.assertIsNone(stand_in.streams)
        run.closed.assert_called_once()
        hc, y, residual = run.closed.call_args.args
        kw = run.closed.call_args.kwargs
        self.assertEqual((hc, kw["next"]), ("ffn_hc7", "boundary8"))
        self.assertTrue(torch.equal(y, step["y"] + 1))
        self.assertEqual(tuple(residual.shape), (self.T, 4, 5120))
        pre, post, comb = kw["precomputed"]
        self.assertTrue(torch.equal(post, step["post"] + 1))
        self.assertTrue(torch.equal(comb, step["comb"] + 1))
        self.assertTrue(torch.equal(pre, step["pre"] + 1))
        run.layers[7]._init_boundaries.assert_called_once()
        # The writer's new pages were copied back into the pool.
        for i in range(3, 8):
            self.assertTrue((run.pages[i] == 7).all())
        self.assertTrue((run.pages[8] == 0).all())
        self.assertEqual(l2._STAND_INS, {})

    def test_layer_mode_chains_the_pending_state(self):
        run = self._drive("layer", 2, 9)
        self.assertEqual(
            [layers for _, layers in run.op.calls], [[3], [4], [5], [6], [7]]
        )
        for (prev, _), (step, _) in zip(run.op.calls, run.op.calls[1:]):
            prev, step = (
                dict(zip(prog.STEP_OPERANDS, prev)),
                dict(zip(prog.STEP_OPERANDS, step)),
            )
            for name in prog.OUTPUTS:
                self.assertTrue(torch.equal(step[name], prev[name] + 1), name)
        run.closed.assert_called_once()

    def test_a_stand_in_reaching_another_layer_fails_loudly(self):
        run = self._drive("segment", 2, 4)  # layer 3 ran the segment
        with self.assertRaisesRegex(RuntimeError, "meant for layer 4"):
            l2.forward_layer(mock.Mock(), run.layers[9], state=run.seen[-1])

    def test_without_a_plan_every_layer_runs_the_original(self):
        original = mock.Mock(return_value="unfused")
        layer = SimpleNamespace(layer_id=3)
        state = mhc.HcState(torch.zeros(6, 4, 8), torch.zeros(6, 4))
        self.assertEqual(
            l2.forward_layer(original, layer, None, state, None, "fb", None), "unfused"
        )
        original.assert_called_once_with(layer, None, state, None, "fb", None)


# --------------------------------------------------------------------------- #
# The op's fake shapes and the compile-cache key.
# --------------------------------------------------------------------------- #
class TestOpAndCacheKey(CustomTestCase):
    def test_fake_outputs(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        l2._register_op()
        t = 12
        shapes = {
            "rank": ((1,), torch.int32), "y": ((t, 5120), torch.bfloat16),
            "residual": ((t, 20480), torch.bfloat16), "post": ((t, 4), torch.float32),
            "comb": ((t, 4, 4), torch.float32), "pre": ((t, 4), torch.float32),
        }  # fmt: skip
        with FakeTensorMode():
            step = []
            for name in prog.STEP_OPERANDS:
                shape, dtype = shapes.get(name, ((t,), torch.int32))
                step.append(torch.empty(shape, dtype=dtype))
            pools = [torch.empty(9, 64, 512, dtype=torch.bfloat16) for _ in range(3)]
            outs = torch.ops.sglang_tpu_pallas.dsv41_l2_verify_mk(
                step, [], pools, [3, 4, 5]
            )
        expected = [shapes[n] for n in prog.OUTPUTS] + [
            ((9, 64, 512), torch.bfloat16)
        ] * 3
        self.assertEqual([(tuple(o.shape), o.dtype) for o in outs], expected)

    def test_kernel_flags_are_in_the_compile_cache_key(self):
        """F-0086: flags read while lowering must key the compile cache: envs reads
        in sglang_tpu are keyed, raw os.environ reads are not."""
        from sglang_tpu import compile_cache

        _, fields = compile_cache._scan_kernel_sources(
            compile_cache.kernel_source_roots()
        )
        for name in (
            "SGLANG_TPU_DSV41_L2_VERIFY_MK",
            "SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS",
            "SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB",
            "SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER",
        ):
            self.assertIn(name, fields)
            self.assertNotIn(name, compile_cache._ENV_FIELDS_NOT_KEYED)
        root = Path(prog.__file__).parent
        sources = sorted(root.glob("l2_*.py")) + sorted(root.glob("kernels/l2_mk_*.py"))
        self.assertGreaterEqual(len(sources), 4)
        for path in sources:
            self.assertIsNone(
                re.search(r"os\.(environ|getenv)", path.read_text()),
                f"{path.name} reads the environment outside envs (not keyed)",
            )


# --------------------------------------------------------------------------- #
# The local writer vs the unfused publish.
# --------------------------------------------------------------------------- #
PAGE = 64


def _bits(pages) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(pages, jnp.uint16))


def _unfused_publish(pages, records, values) -> np.ndarray:
    """write_swa_pages's update of one bank (uint16 [P, 64, 512]): the production
    prepare's writer inputs applied to the pages' packed word rows, as the
    SparseCore kernel does (it cannot run on CPU)."""
    num_pages = pages.shape[0]
    destinations, masks, words = (
        np.asarray(a)
        for a in paged_swa._native_prepare(
            records,
            values,
            base=0,
            capacity=num_pages * PAGE,
            page_size=PAGE,
            lanes_cores=256,
        )
    )
    bits = _bits(pages).astype(np.uint32)
    # The kernel's int32 view of a BF16 page: row 2k in the low half, 2k + 1 high.
    cache = (bits[:, 0::2, :] | (bits[:, 1::2, :] << 16)).reshape(-1, 512)
    for dst, mask, word in zip(destinations, masks, words):
        if dst < 0:
            continue
        mask, word = mask.astype(np.uint32), word.astype(np.uint32)
        old = cache[dst] if mask[0] != 0xFFFFFFFF else np.zeros_like(cache[dst])
        cache[dst] = (old & ~mask) | word
    cache = cache.reshape(num_pages, PAGE // 2, 512)
    out = np.empty(bits.shape, np.uint16)
    out[:, 0::2, :] = cache & 0xFFFF
    out[:, 1::2, :] = cache >> 16
    return out


def _random_bf16(rng, shape):
    bits = rng.integers(0, 2**16, size=shape, dtype=np.uint16)
    return jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.bfloat16)


def _records(rng, rows, num_pages, *, runs: bool):
    """Unique valid slots plus null-page, padding (-1) and out-of-range rows.
    ``runs``: verify-like runs of 3 consecutive slots, some starting on an odd
    slot (both halves of a word row, and lone halves); else scattered slots."""
    capacity = num_pages * PAGE
    invalid = np.array([-1, 5, capacity + 3, -1], np.int32)
    n = rows - invalid.size
    if runs:
        starts = rng.choice(
            np.arange(PAGE, capacity - 8, 9), size=-(-n // 3), replace=False
        )
        valid = np.concatenate([s + (s % 2) + np.arange(3) for s in starts])[:n]
    else:
        valid = rng.choice(np.arange(PAGE, capacity), size=n, replace=False)
    out = np.concatenate([valid, invalid]).astype(np.int32)
    rng.shuffle(out)
    return jnp.asarray(out)


class TestLocalWriter(CustomTestCase):
    def test_one_layer_matches_the_unfused_publish(self):
        rng = np.random.default_rng(0)
        for rows in prog.VERIFY_ROWS:
            for runs in (True, False):
                pages = _random_bf16(rng, (9, PAGE, 512))
                records = _records(rng, rows, 9, runs=runs)
                values = _random_bf16(rng, (rows, 512))
                np.testing.assert_array_equal(
                    _bits(l2_mk_writer.write_swa_rows(pages, records, values)),
                    _unfused_publish(pages, records, values),
                    err_msg=f"rows={rows} runs={runs}",
                )

    def test_segment_writes_every_layer_like_its_own_publish(self):
        rng = np.random.default_rng(1)
        layers, rows = 5, 24
        pools = [_random_bf16(rng, (17, PAGE, 512)) for _ in range(layers)]
        records = _records(rng, rows, 17, runs=True)
        values = _random_bf16(rng, (layers, rows, 512))
        got = jax.jit(
            lambda p, r, v: l2_mk_writer.write_segment_rows(p, r, v, impl="xla")
        )(pools, records, values)
        for layer in range(layers):
            np.testing.assert_array_equal(
                _bits(got[layer]),
                _unfused_publish(pools[layer], records, values[layer]),
                err_msg=f"layer={layer}",
            )
        with self.assertRaisesRegex(ValueError, "5 pools for 4 layers"):
            l2_mk_writer.write_segment_rows(pools, records, values[:4], impl="xla")
        with self.assertRaisesRegex(ValueError, "unknown SWA row writer"):
            l2_mk_writer.write_segment_rows(pools, records, values, impl="dma")


# --------------------------------------------------------------------------- #
# Export for TPU on 8 CPU devices with the stub.
# --------------------------------------------------------------------------- #
_EXPORT = textwrap.dedent(
    """
    import importlib.util, json, os, re, sys, types
    os.environ["JAX_PLATFORMS"] = "cpu"
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split()
             if not f.startswith("--xla_force_host_platform_device_count")]
    os.environ["XLA_FLAGS"] = " ".join(flags + ["--xla_force_host_platform_device_count=8"])
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    # sglang_tpu.moe's __init__ imports torch_tpu; the expert loop needs only submodules.
    for name in ("sglang_tpu.moe", "sglang_tpu.moe.pallas", "sglang_tpu.moe.pallas.fused_moe_v2"):
        pkg = types.ModuleType(name)
        pkg.__path__ = list(importlib.util.find_spec(name).submodule_search_locations)
        sys.modules[name] = pkg
    from sglang_tpu import pallas_export as pe
    pe.get_pallas_tpu_device_kind = lambda: "TPU7x"
    from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog

    BF, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
    FP8, FP4 = jnp.float8_e4m3fn, jnp.float4_e2m1fn
    # Local (per-rank) serving forms at c0573d5a94.
    LAYER = {
        "attn_mix": ((20480, 128), BF), "attn_scale": ((3,), F32), "attn_base": ((24,), F32),
        "attn_norm": ((5120,), BF), "qa_w": ((5120, 1792), FP8), "qa_s": ((1792, 1), F32),
        "q_norm": ((1280,), BF), "kv_norm": ((512,), BF), "wq_b": ((1280, 4096), FP8),
        "wq_b_s": ((4096, 1), F32), "sink": ((1, 8), F32), "wo_a": ((4096, 1024), FP8),
        "wo_a_s": ((1024,), F32), "wo_b": ((1024, 5120), FP8), "wo_b_s": ((5120, 1), F32),
        "ffn_mix": ((20480, 128), BF), "ffn_scale": ((3,), F32), "ffn_base": ((24,), F32),
        "ffn_norm": ((5120,), BF), "gate_w": ((384, 5120), BF), "gate_bias": ((384,), F32),
        "sh_w13": ((5120, 576), FP8), "sh_s13": ((576, 1), F32), "sh_w2": ((288, 5120), FP8),
        "sh_s2": ((5120, 1), F32), "w1": ((96, 5120, 3072), FP4), "w2": ((96, 1536, 5120), FP4),
        "s1": ((1536, 3072), F32), "s2": ((768, 5120), F32),
    }
    mesh = Mesh(np.array(jax.devices()[:8]), ("model",))
    results = []
    for case in json.loads(sys.argv[1]):
        t, n_layers, writer = case
        b = t // 6
        cols = (t + 128 + 63) // 64 + 1  # ops/csa2.swa_metadata_columns
        pages = 1 + b * cols
        step = {
            "rank": ((1,), I32), "y": ((t, 5120), BF), "residual": ((t, 20480), BF),
            "post": ((t, 4), F32), "comb": ((t, 4, 4), F32), "pre": ((t, 4), F32),
            "positions": ((t,), I32), "rope_table": ((16896, 128), F32),
            "inv_rope": ((t, 2, 128), F32), "starts": ((b + 1,), I32),
            "swa_meta": ((b, 2 + cols), I32), "main_words": ((t, 512, 128), I32),
            "main_scales": ((t, 512), F32), "main_counts": ((t,), I32), "swa_records": ((t,), I32),
        }
        static = prog.SegmentStatic(
            layers=tuple(range(3, 3 + n_layers)), kinds=(2,) * n_layers, sm_scale=512**-0.5,
            rms_eps=1e-6, hc_eps=1e-6, sinkhorn=20, norm_eps=1e-6, qa_eps=1e-6,
            logical_inter=1152, topk=6, routed_scale=1.5, moe_tp=2, kernel="stub", writer=writer,
        )
        avals = []
        for name in prog.operand_names(n_layers):
            if name.endswith(".swa"):
                shape, dt = (pages, 64, 512), BF
            else:
                shape, dt = LAYER[name.split(".", 1)[1]] if "." in name else step[name]
            avals.append(jax.ShapeDtypeStruct((8 * shape[0],) + shape[1:], dt,
                                              sharding=NamedSharding(mesh, P("model"))))
        jit_fn, n_args, donate, _ = prog.build_program(static, mesh)
        with pe.tpu_info_for_cpu_export(), jax._src.config.export_ignore_forward_compatibility(True):
            exported = jax.export.export(jit_fn, platforms=["tpu"])(*avals)
        text = exported.mlir_module()
        main = re.search(r"func.func public @main\\((.*?)\\) ->", text, re.S).group(1)
        results.append(dict(
            case=case, n_args=n_args, inputs=main.count("%arg"),
            donated=main.count("jax.buffer_donor") + main.count("tf.aliasing_output"),
            outs=[[a.shape[0] // 8, *a.shape[1:], str(a.dtype)] for a in exported.out_avals],
            kernels=sorted(set(re.findall(r'kernel_name = "([a-z0-9_]+)', text))),
        ))
    print("RESULTS" + json.dumps(results))
    """
)


class TestExport(CustomTestCase):
    def test_program_exports_for_tpu_with_the_stub(self):
        """Rows 6/12/24 as one-layer calls (layer mode), a 5-layer segment, and the
        SparseCore writer: TPU lowering of the whole program, pools donated, local
        output shapes as the op's fake declares."""
        cases = [
            [6, 1, "xla"],
            [12, 1, "xla"],
            [24, 1, "xla"],
            [24, 5, "xla"],
            [12, 3, "sparsecore"],
        ]
        root = Path(prog.__file__).resolve().parents[3]
        env = dict(os.environ, PYTHONPATH=f"{root / 'python'}{os.pathsep}{root}")
        proc = subprocess.run(
            [sys.executable, "-c", _EXPORT, __import__("json").dumps(cases)],
            capture_output=True, text=True, env=env, timeout=900,
        )  # fmt: skip
        self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])
        results = __import__("json").loads(proc.stdout.split("RESULTS", 1)[1])
        for result in results:
            t, n_layers, writer = result["case"]
            pages = 1 + (t // 6) * ((t + 128 + 63) // 64 + 1)
            self.assertEqual(result["inputs"], result["n_args"])  # keep_unused
            self.assertEqual(result["donated"], n_layers)
            self.assertEqual(
                result["outs"],
                [[t, 5120, "bfloat16"], [t, 20480, "bfloat16"], [t, 4, "float32"],
                 [t, 4, 4, "float32"], [t, 4, "float32"]]
                + [[pages, 64, 512, "bfloat16"]] * n_layers,
            )  # fmt: skip
            loop = f"dsv41_local_expert_loop_t{t + (-t % 8)}_g96_i1152_d3"
            for kernel in (
                "csa2",
                loop,
                "twoshot_all_reduce_ri_tp8",
                "router_topk_6_of_384_choice",
            ):
                self.assertIn(kernel, result["kernels"], result["case"])
            self.assertEqual(
                "write_swa_owned_pages" in result["kernels"], writer == "sparsecore"
            )


if __name__ == "__main__":
    unittest.main()
