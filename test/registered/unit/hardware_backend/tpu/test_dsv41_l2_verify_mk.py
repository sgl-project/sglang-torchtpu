"""SGLANG_TPU_DSV41_L2_VERIFY_MK (l2_verify_mk, l2_mk_program, kernels/l2_mk_writer,
kernels/l2_mk_unfused, kernels/l2_mk_segment): off by default with no hook
registered; engages only under the planner's conditions; splits the 40 layers into
the 9 plain segments between the index layers; builds the load-time slab and
stacked expert tables after the hooks that rewrite weights; runs a segment at its
first layer (after the boundary's qa epilogue, else through the identity seam) and
closes it with the serving MoE post at its last; its local writer updates the SWA
pages bit for bit as the unfused publish; its program exports for TPU on 8 CPU
devices with the stub and with the segment kernel (segment 3-7, rows 6 to 48); and
through the op on 8 interpreted CPU devices the segment kernel matches the stub
within the FP8-requantization rel-L2 bounds (dsv41_l2_mk_cpu_numerics.py)."""

import contextlib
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
import msgspec
import numpy as np
import torch

from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import trace_notes
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import l2_mk_l01, l2_mk_replicas
from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog
from sglang_tpu.models.deepseek_v41 import l2_verify_mk as l2
from sglang_tpu.models.deepseek_v41.kernels import l2_mk_writer, paged_swa
from sglang_tpu.models.deepseek_v41.layer_split import SplitHeadDone

register_cpu_ci(est_time=340, suite="base-a-test-cpu")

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


def _resolve(target: str):
    """The object a hook target names (module path, then attributes)."""
    parts = target.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for attr in parts[cut:]:
            obj = getattr(obj, attr, None)
        return obj
    return None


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
        for table in (l2._PLAN, l2._MODEL, l2._BUILT):
            table.clear()
        for table in (l2._STAND_INS, l2._STATICS, l2._SEGMENT_REASON):
            table.clear()
        l2._LOGGED.clear()
        for table in (l2._EXPECT, l2._PLAN_WHY, l2._ENGAGED, l2._EXITS):
            table.clear()
        l2._DEFERRED.clear()
        l2._FLUSHED.clear()
        l2._HASH_IDS.clear()
        l2._ENGRAM_DONE.clear()
        l2._L01_SEEN.clear()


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
        for target in l2.REFRESH_TARGETS:
            self.assertIsNotNone(_resolve(target), target)
        with tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("on"):
            with self.assertRaisesRegex(ValueError, "off', 'layer', 'segment"):
                l2.hook_specs()

    def test_engram_exit_hooks_only_with_its_flag(self):
        """ENGRAM_EXIT off (default): r4's hooks exactly; on: the hash-id stash
        and the Engram pass-through, on targets that exist in core."""
        engram_targets = {
            "sglang.srt.layers.engram.EngramHasher.forward": l2.stash_hash_ids,
            "sglang.srt.layers.engram.Engram.forward": l2.skip_applied_engram,
        }
        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT.get())
        with tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"):
            off = l2.hook_specs()
            with tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT.override(True):
                on = l2.hook_specs()
        self.assertFalse({t for t, *_ in off} & set(engram_targets))
        self.assertEqual(on[: len(off)], off)
        self.assertEqual({t: h for t, h, _ in on[len(off) :]}, engram_targets)
        for target in engram_targets:
            self.assertIsNotNone(_resolve(target), target)

    def test_prepare_runs_after_the_weight_rewriting_hooks(self):
        """AFTER hooks run in registration order; prepare copies the router
        bias, sinks and scales into the slab, so it must come after the hooks
        that rewrite them after postprocess_weights (the expert-layout router
        permutation, the attention TP sink rows)."""
        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.models.deepseek_v41 import hooks

        target = "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights"

        def permute(result, *args):
            return result

        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"),
            mock.patch.object(
                hooks,
                "local_expert_layout_hook_specs",
                return_value=[(target, permute, HookType.AFTER)],
            ),
        ):
            hooks_after = [spec[1] for spec in hooks.hook_specs() if spec[0] == target]
        self.assertIn(permute, hooks_after)
        self.assertIs(hooks_after[-1], l2.prepare)

    def test_boot_gate_is_the_planner_conditions(self):
        self.assertIsNone(prog.boot_reason(**_GOOD_BOOT))
        # A 24-row expert loop still serves the buckets up to 24 rows.
        self.assertIsNone(prog.boot_reason(**{**_GOOD_BOOT, "loop_max_rows": 24}))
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
            self.assertIsNone(prog.rows_reason(rows, 64, 48))
        for rows in (1, 8, 30, 54):
            self.assertEqual(prog.rows_reason(rows, 64, 48), f"rows={rows}")
        # 36 and 48 rows are opt-in, and need an expert loop that takes them.
        self.assertEqual(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS.default, 24)
        for rows in (36, 48):
            self.assertEqual(prog.rows_reason(rows, 64), f"rows={rows}")
            self.assertEqual(
                prog.rows_reason(rows, 24, 48), f"rows={rows}>expert_loop_max_rows=24"
            )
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
        # The expected-engagement check would fail these boots: TestExpectedEngagement.
        no_check = tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT.override("none")
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"),
            no_check,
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
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT.override("none"),
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS.override(48),
            mock.patch.object(l2, "_boot_reason", return_value=None),
            mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._loop_max_rows", return_value=64),
            mock.patch("sglang_tpu.twoshot_all_reduce._mesh_rank") as mesh_rank,
            mock.patch("sglang_tpu.twoshot_all_reduce._ensure_rank_tensors"),
            mock.patch.object(l2, "build_buffers", return_value=([(3, 4, 5, 6, 7)], 5 * 2**30)) as build,
            self.assertLogs(l2.logger, logging.INFO) as logs,
        ):  # fmt: skip
            l2.prepare("r", model, tpu)
        mesh_rank.assert_called_once_with(8)
        build.assert_called_once_with(model.model, l2._PLAN[0])
        self.assertIn(
            "used=True mode=segment kernel=stub writer=xla segments=3-7,21-23 "
            "buffers=3-7 stacked_experts_gib=5.00",
            logs.output[0],
        )
        self.assertEqual(l2._PLAN[0].segments, A333_SEGMENTS)
        self.assertEqual(l2._PLAN[0].moe_tp, 2)
        self.assertEqual(l2._PLAN[0].max_rows, 48)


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

    def test_index_layers_lead_the_runs_after_them(self):
        """SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX: each run after an index layer
        starts at that layer (A-622 design B); 0-1 has none before it."""
        self.assertEqual(
            prog.index_segments(A333_SEGMENTS, INDEX_LAYERS),
            (
                (0, 1),
                (2, 3, 4, 5, 6, 7),
                (8, 9, 10, 11, 12, 13),
                (14, 15, 16, 17, 18, 19),
                (20, 21, 22, 23),
                (24, 25, 26, 27),
                (28, 29, 30, 31),
                (32, 33, 34, 35),
                (36, 37, 38, 39),
            ),
        )
        self.assertEqual(prog.parse_index(None), "off")
        self.assertEqual(prog.parse_index(" Split "), "split")
        with self.assertRaisesRegex(ValueError, "_INDEX="):
            prog.parse_index("pre")

    def test_kernel_knobs(self):
        from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk

        self.assertEqual(set(prog.KNOBS), set(mk.DEFAULT_CFG))
        self.assertEqual(prog.parse_knobs(""), ())
        self.assertEqual(
            prog.parse_knobs("mk_vmem_mib=62, mk_strided=0"),
            (("mk_strided", 0), ("mk_vmem_mib", 62)),
        )
        for bad in ("mk_shared=0", "mk_strided", "mk_strided=off"):
            with self.assertRaisesRegex(ValueError, "name=int"):
                prog.parse_knobs(bad)

    def test_knobs_per_call_length_replace_the_global_set(self):
        """A 3-layer call runs its own set whole (V-280's rec_bufs 6, not the
        5-layer calls' 12, and no global knob leaks into it); other lengths keep
        the global set."""
        by_layers = prog.parse_knobs_by_layers(
            "3:mk_rec_bufs=6,mk_combine1=1; 1:mk_strided=0"
        )
        self.assertEqual(
            by_layers,
            ((1, (("mk_strided", 0),)), (3, (("mk_combine1", 1), ("mk_rec_bufs", 6)))),
        )
        knobs = prog.parse_knobs("mk_layer_loop=0,mk_rec_bufs=12")
        self.assertEqual(
            prog.call_knobs(knobs, by_layers, 3),
            (("mk_combine1", 1), ("mk_rec_bufs", 6)),
        )
        self.assertEqual(prog.call_knobs(knobs, by_layers, 5), knobs)
        self.assertEqual(prog.call_knobs(knobs, (), 3), knobs)
        self.assertEqual(prog.parse_knobs_by_layers(""), ())
        for bad in ("mk_rec_bufs=6", "x:mk_rec_bufs=6", "0:mk_rec_bufs=6"):
            with self.assertRaisesRegex(ValueError, "layers:name=int"):
                prog.parse_knobs_by_layers(bad)
        with self.assertRaisesRegex(ValueError, "name=int"):
            prog.parse_knobs_by_layers("3:mk_shared=0")

    def test_trow_flag_adds_its_knob_to_every_kernel_call(self):
        """SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS: off by default; on, every
        l2_mk_segment call's knob set (global or per length) gains mk_trow_in=1,
        the stub's stays empty, and each call logs site=l2_mk_trow_operands."""
        with mock.patch.dict(os.environ):
            os.environ.pop("SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS", None)
            self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS.get())
        knobs = prog.parse_knobs("mk_layer_loop=0,mk_rec_bufs=12")
        by_layers = prog.parse_knobs_by_layers("4:mk_rec_bufs=6")
        plan = l2.Plan(
            mode="segment", kernel=l2._KERNEL, writer="xla", segments=(), allowed=None,
            loop_max_rows=64, topk=6, moe_tp=2, knobs=knobs, knobs_by_layers=by_layers,
        )  # fmt: skip
        self.assertEqual(l2._call_knobs(plan, (2, 3, 4, 5, 6, 7)), knobs)
        on = msgspec.structs.replace(plan, trow=True)
        self.assertEqual(
            l2._call_knobs(on, (2, 3, 4, 5, 6, 7)),
            (("mk_layer_loop", 0), ("mk_rec_bufs", 12), ("mk_trow_in", 1)),
        )
        self.assertEqual(
            l2._call_knobs(on, (24, 25, 26, 27)),
            (("mk_rec_bufs", 6), ("mk_trow_in", 1)),
        )
        self.assertEqual(
            l2._call_knobs(msgspec.structs.replace(on, kernel="stub"), (2, 3)), ()
        )
        l2._LOGGED.discard(("trow", (2, 3, 4, 5, 6, 7), 12, None))
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            l2._log_trow((2, 3, 4, 5, 6, 7), 12, None)
        self.assertIn(
            "site=l2_mk_trow_operands segment=2-7 rows=12 used=True", logs.output[0]
        )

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
    # As local_expert_moe.prepare_layer leaves it (4 local experts here).
    setattr(experts, local_expert_moe.READY_ATTR, True)
    setattr(experts, local_expert_moe._KEY_ATTR, (4, 1152))
    setattr(experts, local_expert_moe.STACK_BASE, None)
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
        from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk

        self.assertEqual(prog.LAYER_WEIGHTS, KERNEL_LAYER_WEIGHTS)
        self.assertEqual(prog.EXPERT_TABLES, KERNEL_EXPERT_TABLES)
        self.assertEqual(
            tuple(n for n in mk.LAYER_WEIGHTS if n != "swa"), prog.LAYER_WEIGHTS
        )
        self.assertEqual(mk.EXPERT_TABLES, prog.EXPERT_TABLES)
        # The op's per-layer operands are the kernel's streamed weights; the
        # rest travel in the load-time slab, in the kernel's own layout.
        self.assertEqual(tuple(n for n in mk._BIG if n != "swa"), prog.BIG_WEIGHTS)
        self.assertEqual(prog.SMALL_WEIGHTS, mk._SMALL)
        self.assertEqual(prog.SMALL_LAYOUT, mk.SMALL_LAYOUT)
        self.assertEqual(prog.SMALL_LANES, mk.SMALL_LANES)
        small = {n for n, _ in prog.SMALL_WEIGHTS}
        self.assertEqual(small | set(prog.BIG_WEIGHTS), set(prog.LAYER_WEIGHTS))
        self.assertFalse(small & set(prog.BIG_WEIGHTS))
        self.assertEqual(set(l2._FORMS), set(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES))
        # Every [N] / [N, 1] serving scale is a slab entry.
        self.assertLessEqual(
            {n for n, (_, rank) in l2._FORMS.items() if rank is None}, small
        )
        layer = _fake_layer(3)
        self.assertEqual(len(l2.layer_weights(layer)), len(l2._FORMS))
        big = l2.big_weights(layer)
        self.assertEqual(len(big), len(prog.BIG_WEIGHTS))
        # The router weight goes in as serving's nn.Linear [384, 5120].
        self.assertIs(big[prog.BIG_WEIGHTS.index("gate_w")], layer.mlp.gate.weight)
        self.assertEqual(
            prog.operand_names(2, "residual")[: len(prog.STEP_OPERANDS) + 2],
            prog.STEP_OPERANDS + ("q_lora", "kv"),
        )
        self.assertEqual(
            prog.operand_names(2, "pending_y")[len(prog.STEP_OPERANDS)], "y"
        )
        self.assertEqual(
            prog.operand_names(2)[-7:],
            ("slab", "w1", "w2", "s1", "s2", "l0.swa", "l1.swa"),
        )
        n = len(prog.operand_names(2))
        self.assertEqual(prog.pool_argnums(2), (n - 2, n - 1))

    def test_program_calls_the_kernel_as_its_contract(self):
        """The program body calls segment_call with arguments the kernel takes:
        the serving entry, the step prepared once, the slab, the stacked tables,
        each layer's large weights plus its pool under ``swa``; the stub binds
        the same call with its own keywords."""
        import inspect

        from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk
        from sglang_tpu.models.deepseek_v41.kernels import l2_mk_unfused

        class Bound(Exception):
            pass

        def binder(target):
            def bind(*args, **kwargs):
                raise Bound(inspect.signature(target).bind(*args, **kwargs))

            return bind

        layers = (3, 4, 5)
        for kernel, target in (
            ("l2_mk_segment", mk.segment_call),
            ("stub", l2_mk_unfused.segment_call),
        ):
            for enter in prog.ENTRIES:
                static = prog.SegmentStatic(
                    layers=layers, kinds=(2,) * 3, sm_scale=0.04, rms_eps=1e-6,
                    hc_eps=1e-6, sinkhorn=20, norm_eps=1e-6, qa_eps=1e-6,
                    logical_inter=1152, topk=6, routed_scale=1.5, moe_tp=2,
                    kernel=kernel, writer="xla", enter=enter, stacked=True,
                )  # fmt: skip
                names = prog.operand_names(3, enter)
                operands = [np.full((2, 2), i, np.float32) for i in range(len(names))]
                with (
                    mock.patch.object(
                        prog,
                        "resolve_kernel",
                        return_value=(binder(target), kernel == "stub"),
                    ),
                    mock.patch.object(mk, "prepare_step", return_value="STEP") as prep,
                    self.assertRaises(Bound) as raised,
                ):
                    prog.build_body(static)(*operands)
                arguments = raised.exception.args[0].arguments
                kwargs = {**arguments, **arguments.get("kwargs", {})}
                self.assertEqual(kwargs["layer_kinds"], (2, 2, 2))
                self.assertTrue(kwargs["experts_stacked"])
                self.assertEqual(kwargs["enter"], enter)
                self.assertEqual(
                    [int(t[0, 0]) for t in kwargs["experts"]],
                    [names.index(n) for n in prog.EXPERT_TABLES],
                )
                self.assertEqual(kwargs["slab"][0, 0], names.index("slab"))
                self.assertEqual(len(kwargs["layers"]), 3)
                self.assertEqual(
                    kwargs["layers"][1]["swa"][0, 0], names.index("l1.swa")
                )
                self.assertEqual(
                    set(kwargs["layers"][1]), set(prog.BIG_WEIGHTS) | {"swa"}
                )
                if enter == "residual":
                    self.assertIsNone(kwargs["y"])
                    self.assertEqual(kwargs["kv"][0, 0], names.index("kv"))
                elif enter == "attention":
                    self.assertIsNone(kwargs["y"])
                    self.assertEqual(kwargs["q"][0, 0], names.index("q"))
                    self.assertEqual(kwargs["kv"][0, 0], names.index("kv"))
                else:
                    self.assertEqual(kwargs["y"][0, 0], names.index("y"))
                n_live = names.index("n_live")
                if kernel == "stub":
                    self.assertEqual(kwargs["n_live"][0, 0], n_live)
                    self.assertNotIn("cfg", kwargs)
                    prep.assert_not_called()
                else:
                    self.assertEqual(kwargs["step"], "STEP")
                    self.assertEqual(prep.call_args.kwargs["n_live"][0, 0], n_live)
                    self.assertEqual(kwargs["cfg"], {})
        # The knobs flag reaches the kernel's cfg (and names the program).
        static = static._replace(kernel="l2_mk_segment", knobs=(("mk_strided", 0),))
        self.assertTrue(static.tag.endswith("_mk_strided0"))
        operands = [
            np.full((2, 2), i, np.float32)
            for i in range(len(prog.operand_names(3, static.enter)))
        ]
        with (
            mock.patch.object(prog, "resolve_kernel", return_value=(binder(mk.segment_call), False)),
            mock.patch.object(mk, "prepare_step", return_value="STEP"),
            self.assertRaises(Bound) as raised,
        ):  # fmt: skip
            prog.build_body(static)(*operands)
        self.assertEqual(raised.exception.args[0].arguments["cfg"], {"mk_strided": 0})
        # Entered at an index layer's attention with the next index layer's K-9 at
        # the exit: q / kv and that layer's two streamed weights reach the kernel,
        # and its q_lora / kv come back after the shifted state, before the pools.
        static = static._replace(enter="attention", exit_layer=8, knobs=())
        self.assertTrue(static.tag.endswith("_att_pre8"))
        self.assertEqual(static.outputs, prog.OUTPUTS + prog.EXIT_OUTPUTS)
        names = prog.operand_names(3, "attention", exit_pre=True)
        self.assertEqual(
            names[names.index("l2.sh_w2") + 1 :][:3], ("x.attn_mix", "x.qa_w", "slab")
        )
        n = len(names)
        self.assertEqual(prog.pool_argnums(3, "attention", True), (n - 3, n - 2, n - 1))
        operands = [np.full((2, 2), i, np.float32) for i in range(n)]
        with (
            mock.patch.object(prog, "resolve_kernel", return_value=(binder(mk.segment_call), False)),
            mock.patch.object(mk, "prepare_step", return_value="STEP"),
            self.assertRaises(Bound) as raised,
        ):  # fmt: skip
            prog.build_body(static)(*operands)
        kwargs = raised.exception.args[0].arguments
        self.assertEqual(
            {k: int(v[0, 0]) for k, v in kwargs["exit_layer"].items()},
            {"attn_mix": names.index("x.attn_mix"), "qa_w": names.index("x.qa_w")},
        )
        self.assertEqual(kwargs["q"][0, 0], names.index("q"))
        fields = mk.SegmentOut._fields
        out = mk.SegmentOut(*(np.full((1,), i) for i in range(len(fields))))
        with (
            mock.patch.object(prog, "resolve_kernel", return_value=(lambda *a, **k: out, False)),
            mock.patch.object(mk, "prepare_step", return_value="STEP"),
            mock.patch.object(l2_mk_writer, "write_segment_rows", return_value=["p0", "p1", "p2"]),
        ):  # fmt: skip
            got = prog.build_body(static)(*operands)
        order = ("y", "residual", "post", "comb", "pre", "exit_q_lora", "exit_kv")
        self.assertEqual([int(g[0]) for g in got[:7]], [fields.index(f) for f in order])
        self.assertEqual(list(got[7:]), ["p0", "p1", "p2"])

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
# Load-time buffers: the slab and the stacked expert tables.
# --------------------------------------------------------------------------- #
def _materialize_small(layer, seed):
    """Real CPU tensors for the layer's slab entries and expert tables (the
    large weights stay meta: the buffers never read them)."""
    gen = torch.Generator().manual_seed(seed)
    named = dict(zip(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES, l2.layer_weights(layer)))
    small = {n for n, _ in prog.SMALL_WEIGHTS} | set(prog.EXPERT_TABLES)
    real = {}
    for name in small:
        meta = named[name]
        if meta.dtype == torch.float4_e2m1fn_x2:
            bits = torch.randint(0, 256, meta.shape, generator=gen, dtype=torch.uint8)
            real[name] = bits.view(torch.float4_e2m1fn_x2)
        else:
            real[name] = torch.randn(meta.shape, generator=gen).to(meta.dtype)
    attn, mlp = layer.self_attn, layer.mlp
    from sglang_tpu.models.deepseek_v41.attention_tp import SINK_ROW

    layer.hc_attn_scale, layer.hc_attn_base = real["attn_scale"], real["attn_base"]
    layer.hc_ffn_scale, layer.hc_ffn_base = real["ffn_scale"], real["ffn_base"]
    layer.input_layernorm.weight = real["attn_norm"]
    layer.post_attention_layernorm.weight = real["ffn_norm"]
    attn.wqkv_a.weight_scale, attn.wq_b.weight_scale = real["qa_s"], real["wq_b_s"]
    attn.q_norm.weight, attn.kv_norm.weight = real["q_norm"], real["kv_norm"]
    setattr(attn.attn_mqa, SINK_ROW, real["sink"])
    attn.dsv41_tp8_sa, attn.wo_b.weight_scale = real["wo_a_s"], real["wo_b_s"]
    mlp.gate.e_score_correction_bias = real["gate_bias"]
    mlp.shared_experts.gate_up_proj.weight_scale = real["sh_s13"]
    mlp.shared_experts.down_proj.weight_scale = real["sh_s2"]
    experts = mlp.experts
    experts._local_expert_w1, experts._local_expert_w2 = real["w1"], real["w2"]
    experts._local_expert_w1_scale = real["s1"]
    experts._local_expert_w2_scale = real["s2"]
    return layer


def _bits8(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == torch.float4_e2m1fn_x2 else t


def _real_model(n=40):
    table = _meta((8, 128), torch.float32)
    layers = []
    for i in range(n):
        layer = _fake_layer(
            i, table=table, compressor=object() if i in INDEX_LAYERS else None
        )
        layers.append(_materialize_small(layer, i) if i not in INDEX_LAYERS else layer)
    return SimpleNamespace(layers=layers)


class TestLoadBuffers(_Isolated):
    def setUp(self):
        super().setUp()
        # The stacked layers' unfused MoE op (built at load; needs the TPU mesh).
        patcher = mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._get_op")
        self.get_op = patcher.start()
        self.addCleanup(patcher.stop)

    def test_slab_is_the_kernels_small_slab(self):
        """Built in torch at load from the serving forms ([N, 1] scales, bf16
        norms, the (1, 8) sink row), the slab equals the kernel's own
        small_slab of the same tensors, and the stub unpacks it back exactly."""
        import ml_dtypes

        from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk
        from sglang_tpu.models.deepseek_v41.kernels.l2_mk_unfused import unpack_slab

        layers = [_materialize_small(_fake_layer(i), i) for i in (3, 4, 5)]
        host = l2.slab_rows(layers)
        self.assertEqual(tuple(host.shape), (3, prog.SMALL_LANES))

        def jax_of(t):
            if t.dtype == torch.bfloat16:
                return jnp.asarray(t.view(torch.int16).numpy().view(ml_dtypes.bfloat16))
            return jnp.asarray(t.numpy())

        named = [
            dict(zip(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES, l2.layer_weights(x)))
            for x in layers
        ]
        want = mk.small_slab(
            [{n: jax_of(w[n]) for n, _ in prog.SMALL_WEIGHTS} for w in named]
        )
        np.testing.assert_array_equal(host.numpy(), np.asarray(want))
        for row, weights in zip(host, named):
            back = unpack_slab(jnp.asarray(row.numpy()))
            for name, _ in prog.SMALL_WEIGHTS:
                original = jax_of(weights[name])
                self.assertEqual(back[name].dtype, original.dtype, name)
                np.testing.assert_array_equal(
                    np.asarray(back[name]).reshape(-1),
                    np.asarray(original).reshape(-1),
                    err_msg=name,
                )
            self.assertEqual(back["sink"].shape, (1, 8))

    def test_stacked_tables_put_layer_l_at_rows_l_times_n(self):
        """stack_layers moves the layers' tables into one stack per table, layer
        l's experts at rows l * n (the kernel's experts_stacked): every layer's
        tables then are that stack, its base is l * n, and its own buffers are
        freed."""
        from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

        layers = [_materialize_small(_fake_layer(i), i) for i in (21, 22, 23)]
        experts = [x.mlp.experts for x in layers]
        own = [[getattr(e, name) for name in lem.TABLES] for e in experts]
        want = [torch.cat([_bits8(o[k]).clone() for o in own]) for k in range(4)]
        stacks = lem.stack_layers(experts)
        for k, (stack, name) in enumerate(zip(stacks, lem.TABLES, strict=True)):
            self.assertEqual(stack.dtype, own[0][k].dtype, name)
            self.assertTrue(torch.equal(_bits8(stack), want[k]), name)
            for e in experts:
                self.assertIs(getattr(e, name), stack)
        for i, e in enumerate(experts):
            self.assertEqual(getattr(e, lem.STACK_BASE).tolist(), [4 * i])
            self.assertTrue(all(t.untyped_storage().nbytes() == 0 for t in own[i]))
        self.assertTrue(lem.stacked_together(experts))
        self.assertFalse(lem.stacked_together(experts[:2]))
        # Their unfused MoE op exists before the first trace.
        self.get_op.assert_called_once_with(4, 1152, stacked=True)
        with self.assertRaisesRegex(ValueError, "already a stack"):
            lem.stack_layers(experts)

    def test_build_buffers_per_call(self):
        from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

        model = _real_model()
        model.layers[26].engram = object()  # [25-27] fails its gate
        plan = _plan("segment", allowed=frozenset({(3, 7), (21, 23), (25, 27)}))
        experts = model.layers[4].mlp.experts
        per_layer = sum(
            _bits8(getattr(experts, n)).numel()
            * _bits8(getattr(experts, n)).element_size()
            for n in lem.TABLES
        )
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            built, stacked = l2.build_buffers(model, plan)
        self.assertIn("segment=25-27 buffers=False why=engram@26", logs.output[0])
        self.assertEqual(built, [(3, 4, 5, 6, 7), (21, 22, 23)])
        self.assertEqual(
            l2._BUILT,
            [((3, 4, 5, 6, 7), (3, 4, 5, 6, 7)), ((21, 22, 23), (21, 22, 23))],
        )
        self.assertEqual(stacked, 8 * per_layer)
        slab = getattr(model.layers[3], l2._SLAB_ATTR)
        self.assertEqual(tuple(slab.shape), (5, prog.SMALL_LANES))
        self.assertTrue(torch.equal(slab, l2.slab_rows(model.layers[3:8])))
        self.assertFalse(hasattr(model.layers[4], l2._SLAB_ATTR))
        # Every fused layer: the shared w13 padded to 640 columns, zeros past 576.
        for i in (3, 4, 5, 6, 7, 21, 22, 23):
            layer = model.layers[i]
            w13 = layer.mlp.shared_experts.gate_up_proj.weight
            padded = getattr(layer, l2._SH13_ATTR)
            self.assertEqual(tuple(padded.shape), (w13.shape[0], l2.SH13_COLS))
            self.assertIs(
                l2.big_weights(layer)[prog.BIG_WEIGHTS.index("sh_w13")], padded
            )
        self.assertFalse(hasattr(model.layers[25], l2._SH13_ATTR))
        buffers = l2.call_buffers(model, (21, 22, 23))
        self.assertIs(buffers[0], getattr(model.layers[21], l2._SLAB_ATTR))
        self.assertIs(buffers[1], model.layers[23].mlp.experts._local_expert_w1)
        self.assertEqual(buffers[1].shape[0], 3 * 4)
        self.assertIsNone(l2._buffers_reason(plan, model, (3, 4, 5, 6, 7)))
        self.assertEqual(l2._buffers_reason(plan, model, (25, 26, 27)), "no_buffers@25")
        self.assertIsNone(model.layers[25].mlp.experts._local_expert_stack_base)
        # Layer mode: one-layer calls, their own tables, a [1, lanes] slab each.
        model = _real_model()
        built, stacked = l2.build_buffers(
            model, _plan("layer", allowed=frozenset({(3, 7)}))
        )
        self.assertEqual((built, stacked), ([(3, 4, 5, 6, 7)], 0))
        for i in range(3, 8):
            self.assertEqual(
                tuple(getattr(model.layers[i], l2._SLAB_ATTR).shape),
                (1, prog.SMALL_LANES),
            )
            self.assertIsNone(getattr(model.layers[i].mlp.experts, lem.STACK_BASE))
        own = l2.call_buffers(model, (4,))
        self.assertIs(own[1], model.layers[4].mlp.experts._local_expert_w1)
        self.assertEqual(own[1].shape[0], 4)

    def test_expert_tables_are_one_copy_with_the_flag_on(self):
        """Device bytes of the layers' tensors (distinct storages of every tensor
        attribute of a plain layer and of its experts module: the routed-expert
        tables and anything a load-time buffer adds besides the slab) with the
        flag on in segment mode equal those with the flag off, for segment 3-7
        and for every segment: the stacks replace the per-layer tables, nothing
        is copied. Only the per-layer stack bases (one i32 each) are added."""
        from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

        def table_bytes(model) -> tuple:
            storages, bases = {}, 0
            for layer in model.layers:
                if layer.layer_id in INDEX_LAYERS:
                    continue  # meta tensors, never stacked
                tensors = [*vars(layer).items(), *vars(layer.mlp.experts).items()]
                for name, t in tensors:
                    if not isinstance(t, torch.Tensor) or name in (
                        l2._SLAB_ATTR,
                        l2._SH13_ATTR,
                    ):
                        continue
                    if name == lem.STACK_BASE:
                        bases += t.numel() * t.element_size()
                        continue
                    storage = t.untyped_storage()
                    if storage.nbytes():
                        storages[storage.data_ptr()] = storage.nbytes()
            return sum(storages.values()), bases

        model = _real_model()
        experts = model.layers[4].mlp.experts
        per_layer = sum(
            _bits8(getattr(experts, n)).numel()
            * _bits8(getattr(experts, n)).element_size()
            for n in lem.TABLES
        )
        off, no_bases = table_bytes(model)
        self.assertEqual(no_bases, 0)
        for allowed, stacked_layers in ((frozenset({(3, 7)}), 5), (None, 32)):
            model = _real_model()
            _, stacked = l2.build_buffers(model, _plan("segment", allowed=allowed))
            self.assertEqual(stacked, stacked_layers * per_layer)
            self.assertEqual(table_bytes(model), (off, 4 * stacked_layers))

    def test_prepare_builds_the_buffers_before_the_backend_binds_the_sinks(self):
        """In serving, postprocess_weights (prepare) runs before the attention
        backend's init binds the attention-TP sink rows. prepare must still build
        every segment's buffers with this rank's sinks in the slab, and the
        backend's later bind must keep those buffers and their values."""
        from torch import nn

        from sglang.srt.models.deepseek_v4 import MqaAttentionBase
        from sglang_tpu import attn_tp_runtime
        from sglang_tpu.models.deepseek_v41.attention_tp import (
            SINK_ROW,
            bind_local_attn_sinks,
        )

        rank, local = 5, 8
        decoder = _real_model()
        attns = []
        for layer in decoder.layers:
            if layer.layer_id in INDEX_LAYERS:
                continue
            # Core's attention module as load leaves it: no sink row yet.
            attn = object.__new__(MqaAttentionBase)
            nn.Module.__init__(attn)
            for name, value in vars(layer.self_attn).items():
                if name != "attn_mqa":
                    setattr(attn, name, value)
            attn.attn_mqa = nn.Module()
            attn.attn_mqa.scaling = layer.self_attn.attn_mqa.scaling
            attn.attn_tp_size, attn.attn_tp_rank = 8, rank
            attn.n_heads, attn.n_local_heads = 64, local
            attn.attn_sink = nn.Parameter(torch.randn(64))
            attn._attn_sink_local = None
            layer.self_attn = attn
            attns.append(attn)

        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers, self.attns = decoder.layers, nn.ModuleList(attns)
                self.config = SimpleNamespace(
                    num_hidden_layers=40,
                    kv_source_layer_ids=[2, 8, 14, 20],
                    index_source_layer_ids=list(INDEX_LAYERS),
                    num_experts_per_tok=6,
                )

        class DeepseekV4ForCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Decoder()

        model = DeepseekV4ForCausalLM()
        self.assertIsNone(getattr(attns[0].attn_mqa, SINK_ROW, None))
        parallel = SimpleNamespace(tp_size=8, moe_ep_size=4)
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"),
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB.override(True),
            tpu_envs.SGLANG_TPU_DSV41_ATTN_SINK_ROW.override(True),
            mock.patch.object(attn_tp_runtime, "dsv41_tp8_layout_enabled", return_value=True),
            mock.patch.object(l2, "_boot_reason", return_value=None),
            mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._loop_max_rows", return_value=64),
            mock.patch("sglang_tpu.twoshot_all_reduce._mesh_rank"),
            mock.patch("sglang_tpu.twoshot_all_reduce._ensure_rank_tensors"),
            self.assertLogs(l2.logger, logging.INFO) as logs,
        ):  # fmt: skip
            l2.prepare("r", model, SimpleNamespace(type="tpu"))
            rows = [a.attn_mqa._buffers.get(SINK_ROW) for a in attns]
            ptrs = [None if row is None else row.data_ptr() for row in rows]
            # The attention backend's init, after load.
            self.assertEqual(bind_local_attn_sinks(model), len(attns))
        # No "buffers=False why=missing:sink@N" line: only the boot line.
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn(
            "buffers=0-1,3-7,9-13,15-19,21-23,25-27,29-31,33-35,37-39", logs.output[0]
        )
        plan = l2._PLAN[0]
        offset, n = prog.SMALL_LAYOUT["sink"]
        heads = slice(rank * local, (rank + 1) * local)
        for segment in plan.segments:
            self.assertIsNone(l2._buffers_reason(plan, decoder, segment), segment)
            layers = [decoder.layers[i] for i in segment]
            slab = getattr(layers[0], l2._SLAB_ATTR)
            self.assertTrue(torch.equal(slab, l2.slab_rows(layers)), segment)
            for row, layer in enumerate(layers):
                want = layer.self_attn.attn_sink.detach()[heads]
                self.assertTrue(torch.equal(slab[row, offset : offset + n], want))
        # The backend's bind re-copied the rows into the same buffers.
        for attn, row, ptr in zip(attns, rows, ptrs, strict=True):
            self.assertIs(attn.attn_mqa._buffers.get(SINK_ROW), row)
            self.assertEqual(row.data_ptr(), ptr)

    def test_refresh_rewrites_the_slab_in_place(self):
        model = _real_model()
        l2.build_buffers(model, _plan("segment", allowed=frozenset({(21, 23)})))
        l2._MODEL[:] = [lambda: model]
        slab = getattr(model.layers[21], l2._SLAB_ATTR)
        model.layers[22].mlp.gate.e_score_correction_bias.add_(1.0)
        l2.refresh_buffers("result", "updater")
        self.assertIs(getattr(model.layers[21], l2._SLAB_ATTR), slab)
        self.assertTrue(torch.equal(slab, l2.slab_rows(model.layers[21:24])))


def _index_plan(index, mode="segment"):
    """_plan with SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX=index, before resolve_index."""
    plan = _plan(mode)
    segments = plan.segments
    if index != "off":
        segments = prog.index_segments(segments, INDEX_LAYERS)
    return msgspec.structs.replace(
        plan, segments=segments, index=index, index_layers=INDEX_LAYERS
    )


class TestIndexPlan(_Isolated):
    def setUp(self):
        super().setUp()
        patcher = mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._get_op")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _model(self):
        model = _real_model()
        for i in INDEX_LAYERS:
            _materialize_small(model.layers[i], i)
        model.layers[1].engram = object()
        model.layers[14].engram = object()
        return model

    def test_flag_off_keeps_the_plain_plan(self):
        """Off by default: the segments between the index layers and no exits,
        the plan b4-mk2-cov boots."""
        with mock.patch.dict(os.environ):
            os.environ.pop("SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX", None)
            self.assertEqual(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX.get(), "off")
        plan = _index_plan("off")
        self.assertIs(l2.resolve_index(self._model(), plan), plan)
        self.assertEqual(plan.segments, A333_SEGMENTS)
        self.assertEqual(plan.exits, ())

    def test_split_exits_before_every_index_layer_but_engram_ones(self):
        """The call before an index layer runs its K-9 unless Engram sits between
        (14) or no call precedes it (2: segment 0-1 never builds); 36-39 ends the
        model. "post" takes no exits."""
        model = self._model()
        plan = l2.resolve_index(model, _index_plan("split"))
        self.assertEqual(
            plan.segments, prog.index_segments(A333_SEGMENTS, INDEX_LAYERS)
        )
        self.assertEqual(
            plan.exits,
            (
                ((2, 7), 8),
                ((14, 19), 20),
                ((20, 23), 24),
                ((24, 27), 28),
                ((28, 31), 32),
                ((32, 35), 36),
            ),
        )
        self.assertEqual(l2.resolve_index(model, _index_plan("post")).exits, ())
        # The exit layer's small tensors are the call's slab row after its own.
        built, _ = l2.build_buffers(model, plan)
        self.assertIn((2, 3, 4, 5, 6, 7), built)
        slab = getattr(model.layers[2], l2._SLAB_ATTR)
        self.assertTrue(torch.equal(slab, l2.slab_rows(model.layers[2:9])))
        self.assertIn(((2, 3, 4, 5, 6, 7), (2, 3, 4, 5, 6, 7, 8)), l2._BUILT)
        # Layer 8 leads its own call: its slab, stacked tables and padded w13.
        self.assertEqual(getattr(model.layers[8], l2._SLAB_ATTR).shape[0], 6)
        self.assertIsNotNone(model.layers[8].mlp.experts._local_expert_stack_base)

    def test_engram_exit_takes_14_only_with_the_flag_and_the_kernel(self):
        """ENGRAM_EXIT: 8-13 > 14 joins the exits, but only for the segment
        kernel (the stub has no Engram gate); otherwise 14 stays refused, logged."""
        model = self._model()
        model.layers[14].engram = SimpleNamespace(
            image_token_id=None, q_weight=torch.ones(4, 5120)
        )
        base = msgspec.structs.replace(_index_plan("split"), kernel=l2._KERNEL)
        off = l2.resolve_index(model, base)
        self.assertNotIn(14, dict(off.exits).values())
        on = l2.resolve_index(model, msgspec.structs.replace(base, engram_exit=True))
        self.assertEqual(dict(on.exits)[(8, 13)], 14)
        self.assertEqual(set(on.exits) - set(off.exits), {((8, 13), 14)})
        plan = msgspec.structs.replace(base, kernel="stub", engram_exit=True)
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            refused = l2.resolve_index(model, plan)
        self.assertNotIn(14, dict(refused.exits).values())
        self.assertTrue(
            any(
                "segment=8-13 exit=14 used=False why=engram_kernel=stub" in m
                for m in logs.output
            ),
            logs.output,
        )

    def test_engram_exit_follows_the_boot_not_the_load_time_image_token(self):
        """T-326: DSv4.1-Flash's config has vision layers, so at load (when the
        plan is built) layer 14's Engram holds image_token_id, which a text-only
        boot's attention backend clears at its init, before any forward. A
        text-only boot takes 8-13 > 14 (after the clear the model's gate runs
        unmasked, as the kernel's); a multimodal boot keeps 14 refused."""
        from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

        model = self._model()
        model.config = SimpleNamespace(vision_n_layers=2)
        model.layers[1].engram = SimpleNamespace(image_token_id=7)
        engram = SimpleNamespace(image_token_id=7, q_weight=torch.ones(4, 5120))
        model.layers[14].engram = engram
        plan = msgspec.structs.replace(
            _index_plan("split"), kernel=l2._KERNEL, engram_exit=True
        )
        for multimodal in (False, True):
            with self.subTest(multimodal=multimodal):
                engram.image_token_id = 7
                boot = SimpleNamespace(is_multimodal=multimodal)
                with (
                    mock.patch(
                        "sglang.srt.runtime_context.process_model_config",
                        return_value=boot,
                    ),
                    self.assertLogs(l2.logger, logging.INFO) as logs,
                ):
                    resolved = l2.resolve_index(model, plan)
                    l2.logger.info(
                        "end of resolve_index"
                    )  # assertLogs needs one record
                refusal = "segment=8-13 exit=14 used=False why=engram_image_tokens"
                self.assertEqual(any(refusal in m for m in logs.output), multimodal)
                self.assertEqual(
                    dict(resolved.exits).get((8, 13)), None if multimodal else 14
                )
                runner = SimpleNamespace(
                    model=SimpleNamespace(model=model), model_config=boot
                )
                DSV41TPUAttnBackend._drop_text_only_image_mask(runner)
                self.assertEqual(engram.image_token_id, 7 if multimodal else None)

    def test_an_index_layer_the_kernel_cannot_run_keeps_its_plain_run(self):
        model = self._model()
        model.layers[24].mlp.gate.e_score_correction_bias = None
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            plan = l2.resolve_index(model, _index_plan("split"))
        self.assertIn((25, 26, 27), plan.segments)
        self.assertNotIn((24, 25, 26, 27), plan.segments)
        exits = dict(plan.exits)
        self.assertNotIn((20, 23), exits)  # no K-9 of layer 24 either
        self.assertEqual(exits[(25, 27)], 28)
        self.assertTrue(
            any("segment=24-27 index=False why=router" in m for m in logs.output)
        )
        self.assertTrue(
            any("segment=20-23 exit=24 used=False why=router" in m for m in logs.output)
        )

    def test_segments_filter_picks_per_index_layer(self):
        """_SEGMENTS names either form of a run: "3-7" keeps index layer 2
        unfused before it, "8-13" fuses layer 8's attention onward."""
        plan = msgspec.structs.replace(
            _index_plan("split"), allowed=frozenset({(3, 7), (8, 13)})
        )
        plan = l2.resolve_index(self._model(), plan)
        self.assertIn((3, 4, 5, 6, 7), plan.segments)
        self.assertIn((8, 9, 10, 11, 12, 13), plan.segments)
        self.assertEqual(plan.exits, (((3, 7), 8),))


# --------------------------------------------------------------------------- #
# Expected engagement in the real load order.
# --------------------------------------------------------------------------- #
# T-242 / T-243 (INDEX=split) and A-620's list of T-244 / T-245 (INDEX=off).
SPLIT_SEGMENTS = "2-7,8-13,14-19,20-23,24-27,28-31,32-35,36-39"
OFF_SEGMENTS = "3-7,9-13,15-19,21-23,25-27,29-31,33-35,37-39"
SPLIT_EXITS = "2-7>8,14-19>20,20-23>24,24-27>28,28-31>32,32-35>36"


class TestExpectedEngagement(_Isolated):
    """Design B's boot in serving order: load leaves every attention layer, the
    index layers included, without its sink row; postprocess_weights runs
    prepare (boot gate, sinks, plan, buffers); the attention backend's init
    binds the rows again; warmup traces each verify rows bucket through the
    hook; TpuGraphRunner._finish_warmup runs the check. T-242 / T-243 booted
    8b9fad8db8, whose prepare resolved the plan before binding the sinks."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._get_op")
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _serving_model():
        from torch import nn

        from sglang.srt.models.deepseek_v4 import MqaAttentionBase

        decoder = _real_model()
        for i in INDEX_LAYERS:
            _materialize_small(decoder.layers[i], i)
        decoder.layers[1].engram = object()  # DSv4.1-Flash's Engram layers
        decoder.layers[14].engram = object()
        attns = []
        for layer in decoder.layers:
            attn = object.__new__(MqaAttentionBase)
            nn.Module.__init__(attn)
            for name, value in vars(layer.self_attn).items():
                if name != "attn_mqa":
                    setattr(attn, name, value)
            attn.attn_mqa = nn.Module()
            attn.attn_mqa.scaling = layer.self_attn.attn_mqa.scaling
            attn.attn_tp_size, attn.attn_tp_rank = 8, 5
            attn.n_heads, attn.n_local_heads = 64, 8
            seed = torch.Generator().manual_seed(layer.layer_id)
            attn.attn_sink = nn.Parameter(torch.randn(64, generator=seed))
            attn._attn_sink_local = None
            layer.self_attn = attn
            attns.append(attn)

        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers, self.attns = decoder.layers, nn.ModuleList(attns)
                self.config = SimpleNamespace(
                    num_hidden_layers=40,
                    kv_source_layer_ids=[2, 8, 14, 20],
                    index_source_layer_ids=list(INDEX_LAYERS),
                    num_experts_per_tok=6,
                )

        class DeepseekV4ForCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Decoder()

        return DeepseekV4ForCausalLM()

    @contextlib.contextmanager
    def _env(self, index, segments="", expect=None, old_order=False, boot_why=None):
        from sglang_tpu import attn_tp_runtime
        from sglang_tpu.models.deepseek_v41 import attention_tp

        parallel = SimpleNamespace(tp_size=8, moe_ep_size=4)
        with contextlib.ExitStack() as stack:
            for cm in (
                tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"),
                tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX.override(index),
                tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS.override(segments),
                tpu_envs.SGLANG_TPU_DSV41_ATTN_SINK_ROW.override(True),
                mock.patch.object(attn_tp_runtime, "dsv41_tp8_layout_enabled", return_value=True),
                mock.patch.object(l2, "_boot_reason", return_value=boot_why),
                mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._loop_max_rows", return_value=64),
                mock.patch("sglang_tpu.twoshot_all_reduce._mesh_rank"),
                mock.patch("sglang_tpu.twoshot_all_reduce._ensure_rank_tensors"),
            ):  # fmt: skip
                stack.enter_context(cm)
            if expect is not None:
                stack.enter_context(
                    tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT.override(expect)
                )
            if old_order:
                # 8b9fad8db8's prepare: resolve_index, then bind, then build_buffers.
                bind, build = attention_tp.bind_local_attn_sinks, l2.build_buffers
                stack.enter_context(
                    mock.patch.object(
                        attention_tp, "bind_local_attn_sinks", lambda m: 0
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        l2,
                        "build_buffers",
                        lambda d, p: (bind(model_of[0]), build(d, p))[1],
                    )
                )
            model_of = []
            yield model_of

    def _boot(
        self, model, index, segments="", expect=None, old_order=False, boot_why=None
    ):
        """postprocess_weights' prepare, then the backend's bind. Returns the logs."""
        from sglang_tpu.models.deepseek_v41.attention_tp import bind_local_attn_sinks

        with (
            self._env(index, segments, expect, old_order, boot_why) as model_of,
            self.assertLogs(l2.logger, logging.INFO) as logs,
        ):
            model_of.append(model)
            try:
                l2.prepare("r", model, SimpleNamespace(type="tpu"))
            finally:
                self.boot_logs = logs.output
            bind_local_attn_sinks(model)
        return logs.output

    def _warmup(self, model, rows_buckets=(6, 12, 24), loop_max_rows=64):
        """The verify buckets' traces through forward_layer at every layer: the
        hook's own segment lookup and decision with the load-time gates (layer
        structure, buffers); the TPU-only forward gates pass."""
        decoder = model.model
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True)
        )

        def call_reason(plan, segment, state, fb, rows):
            leads = l2._leads(plan, segment)
            return (
                prog.rows_reason(rows, loop_max_rows)
                or l2._buffer_reason(decoder, segment, index_ok=leads)
                or l2._buffers_reason(plan, decoder, segment)
            )

        with (
            mock.patch.object(l2, "_call_reason", side_effect=call_reason),
            mock.patch.object(l2, "_exit_of", side_effect=lambda p, s, fb, rows: l2._exit_layer(p, s)),
            mock.patch.object(l2, "_index_entry", side_effect=lambda la, st, pos, fb: (st.residual, {})),
            mock.patch.object(l2, "_entry", return_value=("pending_y", {})),
            mock.patch.object(l2, "_run", return_value="fused"),
        ):  # fmt: skip
            for rows in rows_buckets:
                for layer in decoder.layers:
                    state = mhc.HcState(torch.zeros(rows, 4, 8), torch.zeros(rows, 4))
                    l2.forward_layer(
                        mock.Mock(return_value="unfused"), layer,
                        positions=None, state=state, input_ids=None,
                        forward_batch=forward_batch, input_ids_global=None,
                    )  # fmt: skip

    def _finish_warmup(self, model):
        runner = SimpleNamespace(model=model)
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            try:
                self.assertIsNone(l2.after_warmup(None, runner, []))
            finally:
                self.warmup_logs = logs.output
        return logs.output

    def _assert_complete(self, index, segments, exits):
        model = self._serving_model()
        logs = self._boot(model, index, segments)
        plan = l2._PLAN[0]
        names = segments.split(",")
        self.assertEqual(
            [prog.segment_name(s) for s in plan.segments if l2._allowed(plan, s)],
            names,
        )
        self.assertEqual([prog.segment_name(u) for u, _ in l2._BUILT], names)
        self.assertIn(f"segments={segments} buffers={segments} ", logs[-1])
        self.assertIn(f"index={index} exits={exits}", logs[-1])
        self.assertFalse(
            [m for m in logs if "index=False" in m or "buffers=False" in m]
        )
        self._warmup(model)
        line = self._finish_warmup(model)[-1]
        engaged = segments
        if index == "split":
            engaged = ",".join(
                n
                + (
                    f">{dict(e.split('>') for e in exits.split(','))[n]}"
                    if n in exits
                    else ""
                )
                for n in names
            )
        self.assertIn(
            f"engaged rows=6:{engaged};12:{engaged};24:{engaged} "
            f"expect=SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS: {segments} missing=none",
            line,
        )

    def test_split_plan_is_complete_in_the_real_load_order(self):
        self._assert_complete("split", SPLIT_SEGMENTS, SPLIT_EXITS)

    def test_off_plan_is_complete_in_the_real_load_order(self):
        self._assert_complete("off", OFF_SEGMENTS, "none")

    def test_old_load_order_fails_at_boot_naming_each_segment(self):
        """8b9fad8db8's order (T-242 / T-243): every index-led segment falls back
        with why=missing:sink, the plan is empty and the boot fails at load."""
        with self.assertRaises(RuntimeError) as caught:
            self._boot(self._serving_model(), "split", SPLIT_SEGMENTS, old_order=True)
        message = str(caught.exception)
        self.assertIn("boot plan does not engage", message)
        for name in SPLIT_SEGMENTS.split(","):
            self.assertIn(f"{name} why=index:missing:sink", message)
        self.assertIn("SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT=none", message)
        # The boot line is still logged first, with the empty plan T-242 showed.
        self.assertIn("segments= buffers=none", self.boot_logs[-1])

    def test_old_load_order_boots_with_the_check_off(self):
        logs = self._boot(
            self._serving_model(),
            "split",
            SPLIT_SEGMENTS,
            expect="none",
            old_order=True,
        )
        self.assertIn("segments= buffers=none", logs[-1])
        self.assertEqual(l2._EXPECT, [])

    def test_a_rows_bucket_that_stays_unfused_fails_after_warmup(self):
        """The plan is complete, but the 24-row bucket is over the expert loop's
        rows: every rank fails after warmup, naming each segment at 24 rows."""
        model = self._serving_model()
        self._boot(model, "off", OFF_SEGMENTS)
        self._warmup(model, loop_max_rows=12)
        with self.assertRaises(RuntimeError) as caught:
            self._finish_warmup(model)
        message = str(caught.exception)
        self.assertIn("warmup does not engage", message)
        for name in OFF_SEGMENTS.split(","):
            self.assertIn(
                f"rows=24 {name} why=rows=24>expert_loop_max_rows=12", message
            )
            self.assertNotIn(f"rows=12 {name}", message)
        self.assertIn(
            f"engaged rows=6:{OFF_SEGMENTS};12:{OFF_SEGMENTS};24:none",
            self.warmup_logs[-1],
        )

    def test_expect_list_count_and_default(self):
        model = self._serving_model()
        # An explicit list overrides _SEGMENTS: 2-7 is not a segment at INDEX=off.
        with self.assertRaises(RuntimeError) as caught:
            self._boot(model, "off", OFF_SEGMENTS, expect="2-7,3-7")
        self.assertIn("2-7 why=no_such_segment@index=off", str(caught.exception))
        self.assertNotIn("3-7 why", str(caught.exception))
        # A count: at least N engaged per bucket.
        self.setUp()
        model = self._serving_model()
        self._boot(model, "off", "3-7,9-13", expect="2")
        self._warmup(model)
        self.assertIn("missing=none", self._finish_warmup(model)[-1])
        self.setUp()
        with self.assertRaises(RuntimeError) as caught:
            self._boot(self._serving_model(), "off", "3-7,9-13", expect="3")
        self.assertIn("built=2<3", str(caught.exception))
        # Default without _SEGMENTS: every planned segment the kernel covers
        # (0-1 holds Engram layer 1 after its first layer: never a call).
        self.setUp()
        model = self._serving_model()
        self._boot(model, "split")
        want = tuple(sorted(prog.parse_segment_filter(SPLIT_SEGMENTS)))
        self.assertEqual(l2._EXPECT[0], l2.Expect("default", want))
        with self.assertRaises(ValueError):
            self._boot(self._serving_model(), "off", expect="3-x")

    def test_boot_gate_refusal_fails_unless_the_check_is_off(self):
        with self.assertRaises(RuntimeError) as caught:
            self._boot(self._serving_model(), "off", OFF_SEGMENTS, boot_why="attn_dp=8")
        self.assertIn("3-7 why=attn_dp=8", str(caught.exception))
        self.assertEqual(l2._PLAN, [])

    def test_the_draft_runners_warmup_is_not_checked(self):
        model = self._serving_model()
        self._boot(model, "off", OFF_SEGMENTS)
        draft = SimpleNamespace(model=SimpleNamespace(model=object()))
        self.assertIsNone(l2.after_warmup(None, draft, []))  # no trace yet, no raise

    def _store_hit_boot(self, notes):
        """A boot whose verify graphs come from the lowered-graph store: the
        same prepare, no verify trace, then direct_compile replays each stored
        graph's notes."""
        model = self._serving_model()
        self._boot(model, "split", SPLIT_SEGMENTS)
        trace_notes.replay(notes)
        return model

    def test_a_store_hit_boot_checks_the_traced_engagement(self):
        """Verify graphs loaded from the lowered-graph store skip the trace, so
        every rank failed the warmup check with no_verify_trace_reached_the_hook
        (h2 B2, 2026-12-14). Their traces' notes now replay."""
        traced = self._serving_model()
        self._boot(traced, "split", SPLIT_SEGMENTS)
        with trace_notes.collect() as notes:
            self._warmup(traced)
        traced_line = self._finish_warmup(traced)[-1]

        self.setUp()
        model = self._store_hit_boot(())
        with self.assertRaises(RuntimeError) as caught:
            self._finish_warmup(model)
        message = str(caught.exception)
        self.assertIn("verify why=no_verify_trace_reached_the_hook", message)

        self.setUp()
        model = self._store_hit_boot(tuple(notes))
        self.assertEqual(self._finish_warmup(model)[-1], traced_line)

    def test_a_store_hit_boot_keeps_a_traced_miss(self):
        """Replay applies misses too: a bucket its trace left unfused still fails."""
        traced = self._serving_model()
        self._boot(traced, "split", SPLIT_SEGMENTS)
        with trace_notes.collect() as notes:
            self._warmup(traced, loop_max_rows=12)
        self.setUp()
        model = self._store_hit_boot(tuple(notes))
        with self.assertRaises(RuntimeError) as caught:
            self._finish_warmup(model)
        self.assertIn("rows=24 ", str(caught.exception))
        self.assertNotIn("rows=12 ", str(caught.exception))

    def test_the_check_runs_after_tpu_graph_runner_warmup(self):
        with tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"):
            specs = {target: (hook, kind) for target, hook, kind in l2.hook_specs()}
        target = (
            "sglang_tpu.graph_runner.tpu_graph_runner.TpuGraphRunner._finish_warmup"
        )
        self.assertIsNotNone(_resolve(target))
        from sglang.srt.plugins.hook_registry import HookType

        self.assertEqual(specs[target], (l2.after_warmup, HookType.AFTER))


# --------------------------------------------------------------------------- #
# The hook: entry, stand-ins, close.
# --------------------------------------------------------------------------- #
class _FakeOp:
    """Records each call; returns the seam + 1 (y: the incoming one, else 0),
    a random bf16 capture per listed capture layer and fresh pools (``deferred``:
    the call's rows [L, T, 512], each layer's filled with its id)."""

    def __init__(self, deferred=False):
        self.calls = []
        self.captures = []  # (layer ids, captures, the capture output)
        self.deferred = deferred

    def __call__(self, step, weights, pools, layers, enter, captures, exit_layer):
        self.calls.append((list(step), list(layers), enter, list(weights), exit_layer))
        by_name = dict(zip(prog.step_names(enter), step, strict=True))
        y = by_name["y"] if "y" in by_name else torch.zeros_like(by_name["post"])
        seam = [y + 1] + [by_name[n] + 1 for n in prog.OUTPUTS[1:]]
        extra = []
        rows = by_name["residual"].shape[0]
        if captures:
            capture = (torch.randn(rows, len(captures) * 5120) * 64).bfloat16()
            capture[:, :8] = 0.0
            self.captures.append((list(layers), list(captures), capture))
            extra = [capture]
        if exit_layer != l2._NO_EXIT:  # the exit layer's q_lora and kv
            extra += [torch.full((rows, 1280), 3.0), torch.full((rows, 512), 4.0)]
        if self.deferred:
            ids = torch.tensor(layers, dtype=torch.float32)[:, None, None]
            return seam + extra + [ids.expand(len(layers), rows, 512).bfloat16()]
        return seam + extra + [p + 7 for p in pools]


def _step(call) -> dict:
    """A recorded op call's step operands by name."""
    return dict(zip(prog.step_names(call[2]), call[0], strict=True))


def _fake_static(
    plan, model, layer_ids, enter, captures=(), exit_layer=None, exit_engram=None, l01=None
):
    # Which calls take replica operands is the real knobs' decision.
    assert not plan.replicas, "a replica plan drives the real l2._static"
    exits = prog.EXIT_OUTPUTS if exit_layer is not None else ()
    deferred = plan.writer in prog.DEFERRED_WRITERS
    return SimpleNamespace(
        outputs=prog.OUTPUTS
        + ((prog.CAPTURE,) if captures else ())
        + exits
        + ((prog.KV_ROWS,) if deferred else ()),
        deferred=deferred,
        replicas=False,
    )


class TestHookFlow(_Isolated):
    T = 6

    def _drive(
        self, mode, start, end, state=None, captured=None, before=None, plan=None,
        setup=None, backend=None, flush=None, forward_batch=None, engram_block=None,
        static=_fake_static, head_done=False,
    ):  # fmt: skip
        """forward_layer over layers start..end-1 as the model loop runs them;
        ``before(i, state)`` runs first at each layer (the loop's DSpark read);
        ``engram_block(i, state) -> state`` then (the loop's Engram block);
        ``setup(layers)`` before the loop; ``backend`` the attention backend;
        ``flush`` the deferred writer's flush op, the loop then runs inside
        flush_after_layers; ``static`` stands for l2._static; ``head_done``: the
        loop ends as a split head's does (layer_split.SplitHeadDone), which must
        leave flush_after_layers."""
        layers = [SimpleNamespace(layer_id=i, engram=None) for i in range(40)]
        for layer in layers:
            layer._init_boundaries = mock.Mock()
            layer.ffn_hc = f"ffn_hc{layer.layer_id}"
            layer.next_boundary = f"boundary{layer.layer_id + 1}"
            layer.mlp = SimpleNamespace(tp_size=8)
        if setup is not None:
            setup(layers)
        model = SimpleNamespace(
            layers=layers, dspark_layers_to_capture=captured, end_layer=40
        )
        if backend is None:
            backend = SimpleNamespace(decoder_stop_layer=None)
        l2._MODEL[:] = [lambda: model]
        pages = {i: torch.zeros(2, 64, 512, dtype=torch.bfloat16) for i in range(40)}
        pool = SimpleNamespace(get_swa_pages=lambda i: pages[i])
        shared = {n: torch.full((1,), i) for i, n in enumerate(prog.STEP_OPERANDS)}
        plan = plan or _plan(mode)
        l2._PLAN[:] = [plan]
        fake_op = _FakeOp(deferred=plan.writer in prog.DEFERRED_WRITERS)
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
        if forward_batch is None:
            forward_batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_target_verify=lambda: True)
            )
        if state is None:
            state = mhc.HcState(self._residual(), torch.rand(self.T, 4))
        seen = []
        with (
            mock.patch.object(l2, "_call_reason", return_value=None),
            mock.patch.object(l2, "_step_inputs", return_value=(shared, pool)),
            mock.patch.object(l2, "_static", side_effect=static),
            mock.patch.object(l2, "big_weights", side_effect=lambda layer: [torch.ones(1) * layer.layer_id]),
            mock.patch.object(l2, "call_buffers", side_effect=lambda model, ids: [torch.full((1,), -ids[0])]),
            mock.patch.object(l2, "_op", return_value=fake_op),
            mock.patch.object(l2, "_flush_op", return_value=flush),
            mock.patch.object(mhc, "run_moe_post", closed),
            mock.patch.object(l2, "exit_weights", side_effect=lambda layer: [torch.ones(1) * -100]),
            mock.patch.object(l2, "_exit_structure_reason", return_value=None),
            mock.patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ),
        ):  # fmt: skip

            def loop(_model):
                nonlocal state
                for i in range(start, end):
                    if before is not None:
                        before(i, state)
                    if engram_block is not None:
                        state = engram_block(i, state)
                    state = l2.forward_layer(
                        original, layers[i], positions="POS", state=state, input_ids=None,
                        forward_batch=forward_batch, input_ids_global=None,
                    )  # fmt: skip
                    seen.append(state)
                if head_done:
                    raise SplitHeadDone(None)
                return state

            if flush is None:
                loop(model)
            elif head_done:
                with self.assertRaises(SplitHeadDone):
                    l2.flush_after_layers(loop, model)
            else:
                l2.flush_after_layers(loop, model)
        return SimpleNamespace(
            seen=seen, op=fake_op, closed=closed, original=original, pages=pages,
            layers=layers, unfused=unfused,
        )  # fmt: skip

    def _residual(self):
        return (
            torch.arange(self.T * 4 * 5120, dtype=torch.float32)
            .reshape(self.T, 4, 5120)
            .bfloat16()
        )

    def test_segment_mode_runs_once_and_closes_at_the_last_layer(self):
        run = self._drive("segment", 2, 9)
        # Index layers 2 and 8 run unfused; 3-7 is one call.
        self.assertEqual(
            [c.args[0].layer_id for c in run.original.call_args_list], [2, 8]
        )
        self.assertEqual([c[1] for c in run.op.calls], [[3, 4, 5, 6, 7]])
        # Layer 2's unfused boundary left no qa results: the identity entry.
        self.assertEqual(run.op.calls[0][2], "pending_y")
        step = _step(run.op.calls[0])
        # Per layer its large weights, then the call's buffers.
        self.assertEqual([int(w[0]) for w in run.op.calls[0][3]], [3, 4, 5, 6, 7, -3])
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
        self.assertEqual([c[1] for c in run.op.calls], [[3], [4], [5], [6], [7]])
        for prev, call in zip(run.op.calls, run.op.calls[1:]):
            prev, step = _step(prev), _step(call)
            for name in prog.OUTPUTS:
                self.assertTrue(torch.equal(step[name], prev[name] + 1), name)
        run.closed.assert_called_once()

    def _boundary_state(self, roped=True):
        """What qa_chain_op.try_boundary_qa hands the next layer: the residual
        after the seam, the old pre, the normed input and this layer's gate
        triplet, with (q_lora, kv) stashed under the normed input."""
        from sglang_tpu.models.deepseek_v41 import qa_chain_op

        t = self.T
        normed = torch.rand(t, 5120).bfloat16()
        stats = (torch.rand(t, 4), torch.rand(t, 4), torch.rand(t, 4, 4))
        q_lora, kv = torch.rand(t, 1280).bfloat16(), torch.rand(t, 512).bfloat16()
        qa_chain_op.stash(normed, q_lora, kv, roped=roped)
        state = mhc.HcState(
            self._residual(), torch.rand(t, 4), mhc.HcNormed(normed), stats
        )
        return state, normed, stats, q_lora, kv

    def test_segment_enters_after_the_boundary_qa_epilogue(self):
        from sglang_tpu.models.deepseek_v41 import qa_chain_op

        state, normed, (pre, post, comb), q_lora, kv = self._boundary_state()
        residual = state.residual
        run = self._drive("segment", 3, 8, state=state)
        self.assertEqual(len(run.op.calls), 1)
        self.assertEqual(run.op.calls[0][2], "residual")
        step = _step(run.op.calls[0])
        for name, value in (
            ("post", post), ("comb", comb), ("pre", pre), ("q_lora", q_lora), ("kv", kv),
        ):  # fmt: skip
            self.assertIs(step[name], value, name)
        self.assertTrue(torch.equal(step["residual"], residual.flatten(1)))
        self.assertNotIn("y", step)
        # The stash was taken, not left for an attention that never runs.
        self.assertIsNone(qa_chain_op.take_precomputed(normed))
        kw = run.closed.call_args.kwargs
        self.assertTrue(torch.equal(kw["precomputed"][1], post + 1))

    def test_layer_mode_enters_once_after_the_boundary(self):
        state, *_ = self._boundary_state()
        run = self._drive("layer", 3, 8, state=state)
        self.assertEqual([c[2] for c in run.op.calls], ["residual"] + ["pending_y"] * 4)
        # The second call's pending y is the first call's output.
        self.assertTrue(torch.equal(_step(run.op.calls[1])["y"], torch.ones(6, 4)))

    def test_unroped_or_missing_qa_results_take_the_identity_entry(self):
        from sglang_tpu.models.deepseek_v41 import qa_chain_op

        state, normed, *_ = self._boundary_state(roped=False)
        run = self._drive("segment", 3, 8, state=state)
        self.assertEqual(run.op.calls[0][2], "pending_y")
        self.assertTrue((_step(run.op.calls[0])["y"] == 0).all())
        self.assertIsNone(qa_chain_op.take_precomputed(normed))
        state, normed, *_ = self._boundary_state()
        state.stats = None  # a boundary that carried no gate triplet
        run = self._drive("segment", 3, 8, state=state)
        self.assertEqual(run.op.calls[0][2], "pending_y")

    def test_a_stand_in_reaching_another_layer_fails_loudly(self):
        run = self._drive("segment", 2, 4)  # layer 3 ran the segment
        with self.assertRaisesRegex(RuntimeError, "meant for layer 4"):
            l2.forward_layer(mock.Mock(), run.layers[9], state=run.seen[-1])

    def _drive_capture(self, mode):
        """Layers 36-39 with DSpark capturing 37-39, the model loop's capture
        read (mhc_stream_mean of state.residual) before each captured layer."""
        from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

        read = {}

        def before(i, state):
            if i in (37, 38, 39):
                read[i] = mhc_stream_mean(state.residual)

        run = self._drive("segment" if mode == "segment" else "layer", 36, 40,
                          captured=[37, 38, 39], before=before)  # fmt: skip
        return run, read

    def test_capture_layers_inside_a_segment_read_the_kernels_capture(self):
        """The model loop reads layers 38 and 39's attention-input residual for
        DSpark, which only the kernel has: their stand-ins hand the loop the
        kernel's capture bit for bit (the call lists them), and layer 37's
        capture still comes from the real residual entering the segment."""
        for mode, expected in (
            ("segment", [([37, 38, 39], [1, 2])]),
            ("layer", [([38], [0]), ([39], [0])]),
        ):
            with self.subTest(mode=mode):
                l2._STAND_INS.clear()
                run, read = self._drive_capture(mode)
                self.assertEqual([c[:2] for c in run.op.captures], expected)
                residual, _ = run.unfused[0]  # layer 36's output enters the segment
                self.assertTrue(torch.equal(read[37], residual.mean(dim=1)))
                got = {}
                for layers, captures, capture in run.op.captures:
                    for k, local in enumerate(captures):
                        got[layers[local]] = capture[:, k * 5120 : (k + 1) * 5120]
                for layer in (38, 39):
                    self.assertTrue(
                        torch.equal(read[layer].view(torch.int16), got[layer].contiguous().view(torch.int16)),
                        (mode, layer),
                    )  # fmt: skip
                run.closed.assert_called_once()
                self.assertEqual(l2._STAND_INS, {})

    def test_capture_streams_mean_is_the_capture_in_any_order(self):
        """The stand-in's streams for a captured layer average to the capture
        bit for bit whatever order or precision the mean sums in (f32, or bf16
        one stream at a time), so the TPU lowering of x.mean(dim=1) cannot
        perturb what the draft reads."""
        capture = (torch.randn(24, 5120) * 1000).bfloat16()
        capture[0, :16] = 0.0
        streams = l2._capture_streams(capture)
        self.assertEqual(tuple(streams.shape), (24, 4, 5120))

        def bits(t):
            return t.contiguous().view(torch.int16)

        for order in ((0, 1, 2, 3), (3, 2, 1, 0), (1, 0, 3, 2), (2, 3, 0, 1)):
            acc = streams[:, order[0]]
            for j in order[1:]:
                acc = (acc + streams[:, j]).bfloat16()
            self.assertTrue(
                torch.equal(bits((acc / 4).bfloat16()), bits(capture)), order
            )
        f32 = (streams.float().sum(dim=1) / 4).bfloat16()
        self.assertTrue(torch.equal(bits(f32), bits(capture)))
        self.assertTrue(torch.equal(bits(streams.mean(dim=1)), bits(capture)))

    def _index_layer(self, layers, layer_id, q, kv, order):
        """``layers[layer_id]`` as an index layer: its attention module's
        ``_forward_prepare`` returns (q, kv) and records its call in ``order``."""

        def prepare(x, positions, forward_batch, backend):
            order.append(("prepare", x, positions, backend))
            return q, kv

        layers[layer_id].self_attn = SimpleNamespace(
            _forward_prepare=prepare,
            compress_ratio=2,
            maybe_use_decode_attn_tp=lambda fb: contextlib.nullcontext(),
        )
        layers[layer_id].attn_hc = f"attn_hc{layer_id}"

    def test_index_layer_leads_its_call_at_its_attention(self):
        """INDEX=post: the index layer runs its own pre-attention path (its
        attention module's _forward_prepare on the boundary's normed input),
        then its group's record gather, then one call over it and its run enters
        at its attention with that q / kv and the boundary's gate triplet."""
        state, normed, (pre, post, comb), _, _ = self._boundary_state()
        residual = state.residual
        q = torch.rand(self.T, 8, 512).bfloat16()
        kv = torch.rand(self.T, 512).bfloat16()
        order = []
        backend = SimpleNamespace(
            decoder_stop_layer=None,
            gather_main_group=lambda **kw: order.append(("gather", kw)),
        )
        run = self._drive(
            None, 8, 14, state=state, plan=_index_plan("post"), backend=backend,
            setup=lambda layers: self._index_layer(layers, 8, q, kv, order),
        )  # fmt: skip
        run.original.assert_not_called()
        self.assertEqual(
            [c[1:3] for c in run.op.calls], [([8, 9, 10, 11, 12, 13], "attention")]
        )
        self.assertEqual(run.op.calls[0][4], l2._NO_EXIT)
        self.assertEqual([o[0] for o in order], ["prepare", "gather"])
        self.assertIs(order[0][1], normed)
        self.assertEqual(order[0][2], "POS")
        self.assertIs(order[0][3], backend)
        self.assertEqual(
            order[1][1], dict(layer_id=8, compress_ratio=2, forward_batch=mock.ANY)
        )
        step = _step(run.op.calls[0])
        self.assertTrue(torch.equal(step["q"], q.reshape(self.T, 4096)))
        self.assertTrue(torch.equal(step["kv"], kv))
        for name, value in (("post", post), ("comb", comb), ("pre", pre)):
            self.assertTrue(torch.equal(step[name], value), name)
        self.assertTrue(torch.equal(step["residual"], residual.flatten(1)))
        self.assertIsNone(run.seen[0].streams)  # released, as the original does
        run.closed.assert_called_once()  # 13 closes: Engram layer 14 follows
        self.assertEqual(run.closed.call_args.kwargs["next"], "boundary14")

    def test_engram_index_layer_computes_its_own_input_and_gates(self):
        """Layer 14 follows Engram: no boundary ran its seam, so the entry takes
        the combine and the mix statistics the unfused layer computes."""
        state = mhc.HcState(self._residual(), torch.rand(self.T, 4))
        x = torch.rand(self.T, 5120).bfloat16()
        stats = (
            torch.rand(self.T, 4),
            torch.rand(self.T, 4, 1),
            torch.rand(self.T, 4, 4),
        )
        order = []
        backend = SimpleNamespace(
            decoder_stop_layer=None,
            gather_main_group=lambda **kw: order.append(("gather", kw)),
        )
        q, kv = torch.rand(self.T, 8, 512), torch.rand(self.T, 512)
        with (
            mock.patch.object(mhc, "combine", return_value=x) as combine,
            mock.patch.object(mhc, "mix_stats", return_value=stats) as mix,
        ):
            run = self._drive(
                None, 14, 15, state=state, plan=_index_plan("post"), backend=backend,
                setup=lambda layers: self._index_layer(layers, 14, q, kv, order),
            )  # fmt: skip
        self.assertEqual(combine.call_args.args[0], "attn_hc14")
        self.assertEqual(mix.call_args.args[0], "attn_hc14")
        self.assertIs(order[0][1], x)
        step = _step(run.op.calls[0])
        self.assertTrue(torch.equal(step["post"], stats[1].reshape(self.T, 4)))
        self.assertTrue(torch.equal(step["pre"], stats[0]))

    def test_split_exit_hands_the_next_index_layer_its_boundary_state(self):
        """INDEX=split: the call runs the exit layer's K-9 and the segment closes
        with what try_boundary_qa would return into it (no MoE post): the residual
        after the seam, the normed input with (q_lora, kv) stashed under it, the
        gate triplet; the exit layer, unfused here, takes that state. When decoder
        replay stops before the exit layer, the segment closes as before."""
        from sglang_tpu.models.deepseek_v41 import qa_chain_op

        plan = msgspec.structs.replace(
            _plan(), index="split", index_layers=INDEX_LAYERS, exits=(((3, 7), 8),)
        )
        run = self._drive(None, 3, 9, plan=plan)
        call = run.op.calls[0]
        self.assertEqual((call[1], call[4]), ([3, 4, 5, 6, 7], 8))
        # The exit layer's streamed weights follow the call's, before its buffers.
        self.assertEqual([int(w[0]) for w in call[3]], [3, 4, 5, 6, 7, -100, -3])
        run.closed.assert_not_called()
        handed = run.original.call_args.kwargs["state"]
        self.assertEqual(run.original.call_args.args[0].layer_id, 8)
        step = _step(call)
        self.assertTrue(torch.equal(handed.residual.flatten(1), step["residual"] + 1))
        self.assertTrue(torch.equal(handed.input.rows, step["y"] + 1))
        pre, post, comb = handed.stats
        for got, name in ((pre, "pre"), (post, "post"), (comb, "comb")):
            self.assertTrue(torch.equal(got, step[name] + 1), name)
        q_lora, kv, roped = qa_chain_op.take_precomputed(
            handed.input.rows, with_rope=True
        )
        self.assertTrue(roped)
        self.assertTrue((q_lora == 3).all() and (kv == 4).all())
        self.assertEqual(l2._STAND_INS, {})
        l2._STAND_INS.clear()
        stopped = self._drive(
            None, 3, 8, plan=plan, backend=SimpleNamespace(decoder_stop_layer=8)
        )
        self.assertEqual(stopped.op.calls[0][4], l2._NO_EXIT)
        stopped.closed.assert_called_once()

    def _engram_exit_drive(self, rows, engram_block=None, image_token_id=None):
        """8-13 > 14 (INDEX=split, ENGRAM_EXIT) over layers 8..14 at ``rows``
        verify rows: layer 14 has Engram, whose wkv returns this rank's TP8 split
        slice; 14-19 is not in the plan, so layer 14 runs the original."""
        from sglang_tpu.models.deepseek_v41 import qa_chain_op

        self.T = rows
        plan = msgspec.structs.replace(
            _plan(allowed=frozenset({(8, 13)})), kernel=l2._KERNEL, index="split",
            index_layers=INDEX_LAYERS, segments=prog.index_segments(A333_SEGMENTS, INDEX_LAYERS),
            exits=(((8, 13), 14),), engram_exit=True,
        )  # fmt: skip
        hash_ids = torch.arange(rows * 3, dtype=torch.int32).reshape(rows, 3)
        kv_slice = torch.rand(rows, 5 * 640).bfloat16()
        looked_up = []
        engram = SimpleNamespace(
            layer_hash_index=2, eps=1e-6, clamp_value=1e-6, image_token_id=image_token_id,
            q_weight=torch.full((4, 5120), 2.0), k_weight=torch.full((4, 5120), 3.0),
            embed_rows=lambda ids, fb, cp: looked_up.append((ids, fb, cp)) or torch.ones(rows, 3, 8),
            wkv=lambda x: (kv_slice, None),
        )  # fmt: skip
        fb = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True)
        )
        loop_engram = mock.Mock(side_effect=lambda e, x, *a, **k: x + 1000)

        def block(i, state):  # deepseek_v4's Engram block before layer i
            if i != 14:
                return state
            if engram_block is not None:
                return engram_block(state)
            x = l2.skip_applied_engram(
                loop_engram, engram, state.residual, hash_ids[:, 2], fb
            )
            return state.with_residual(x)

        def setup(layers):
            layers[14].engram = engram
            self._index_layer(
                layers, 8, torch.rand(rows, 8, 512), torch.rand(rows, 512), []
            )

        backend = SimpleNamespace(
            decoder_stop_layer=None, gather_main_group=lambda **kw: None
        )
        l2.stash_hash_ids(hash_ids, None, None, fb)  # the forward's hasher ran first
        state, *_ = self._boundary_state()
        qa_chain_op.take_precomputed(state.input.rows)  # layer 8 leads: its own path
        run = self._drive(
            None, 8, 15, state=state, plan=plan, setup=setup, backend=backend,
            forward_batch=fb, engram_block=block,
        )  # fmt: skip
        return SimpleNamespace(
            run=run, hash_ids=hash_ids, kv_slice=kv_slice, looked_up=looked_up,
            loop_engram=loop_engram, fb=fb,
        )  # fmt: skip

    def test_engram_exit_gates_in_the_call_and_the_loop_passes_it_through(self):
        """ENGRAM_EXIT at <= 12 rows: the call takes layer 14's Engram operands
        after the exit weights (its lookup of the forward's hash ids, the wkv's
        TP8 slice, q * k in f32); the model loop's Engram on 14 passes the call's
        residual through (it must not apply twice), and layer 14 gets the exit's
        state (normed input with the qa stash, gate triplet) back."""
        from sglang_tpu.models.deepseek_v41 import qa_chain_op

        for rows in (6, 12):
            with self.subTest(rows=rows):
                l2._STAND_INS.clear()
                e = self._engram_exit_drive(rows)
                call = e.run.op.calls[0]
                self.assertEqual(
                    (call[1], call[2], call[4]),
                    ([8, 9, 10, 11, 12, 13], "attention", 14),
                )
                weights = call[3]
                self.assertEqual(
                    [int(w[0]) for w in weights[:7]], [8, 9, 10, 11, 12, 13, -100]
                )
                self.assertIs(weights[7], e.kv_slice)
                self.assertTrue(torch.equal(weights[8], torch.full((4, 5120), 6.0)))
                self.assertEqual(weights[8].dtype, torch.float32)
                self.assertEqual(int(weights[9][0]), -8)  # the call's buffers last
                ids, fb, cp = e.looked_up[0]
                self.assertTrue(torch.equal(ids, e.hash_ids[:, 2]))
                self.assertIs(fb, e.fb)
                self.assertFalse(cp)
                e.loop_engram.assert_not_called()
                e.run.closed.assert_not_called()
                handed = e.run.original.call_args.kwargs["state"]
                self.assertEqual(e.run.original.call_args.args[0].layer_id, 14)
                step = _step(call)
                self.assertTrue(
                    torch.equal(handed.residual.flatten(1), step["residual"] + 1)
                )
                self.assertTrue(
                    (handed.input.rows == 1).all()
                )  # the call's y (no y in)
                self.assertTrue(torch.equal(handed.stats[1], step["post"] + 1))
                q_lora, kv, roped = qa_chain_op.take_precomputed(
                    handed.input.rows, with_rope=True
                )
                self.assertTrue(roped and (q_lora == 3).all() and (kv == 4).all())
                self.assertEqual(l2._ENGRAM_DONE, [])

    def test_engram_exit_fails_loudly_when_the_loop_rewrites_the_residual(self):
        """The loop's Engram block must hand the call's residual through: a new
        residual means layer 14's Engram ran on top of the call's (twice)."""
        with self.assertRaisesRegex(RuntimeError, "Engram ran in the call"):
            self._engram_exit_drive(
                6, engram_block=lambda state: state.with_residual(state.residual + 0)
            )

    def test_engram_exit_closes_before_14_while_the_gate_masks_image_tokens(self):
        """The plan takes 8-13 > 14 at load for a text-only boot, whose attention
        backend clears layer 14's image_token_id before any forward. A verify
        that still finds it set must not gate in the call (the kernel's gate
        would gate image rows the model leaves ungated): the call closes before
        14, logged, and the loop's Engram runs."""
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            e = self._engram_exit_drive(6, image_token_id=7)
        self.assertEqual(e.run.op.calls[0][4], l2._NO_EXIT)
        self.assertEqual(len(e.run.op.calls[0][3]), 7)  # no exit or Engram operands
        self.assertEqual(e.looked_up, [])
        e.run.closed.assert_called_once()
        e.loop_engram.assert_called_once()
        self.assertTrue(
            any(
                "segment=8-13 exit=14 rows=6 used=False why=engram_image_tokens" in m
                for m in logs.output
            ),
            logs.output,
        )

    def test_engram_exit_keeps_r4s_path_above_12_rows(self):
        """18 / 24 rows: the kernel's Engram kv tile holds 12 rows, so the call
        closes before layer 14 (r4's plain post) and the loop applies its Engram."""
        e = self._engram_exit_drive(18)
        self.assertEqual(e.run.op.calls[0][4], l2._NO_EXIT)
        self.assertEqual(len(e.run.op.calls[0][3]), 7)  # no exit or Engram operands
        self.assertEqual(e.looked_up, [])
        e.run.closed.assert_called_once()
        e.loop_engram.assert_called_once()

    def test_deferred_writer_flushes_every_call_once_after_the_layer_loop(self):
        """WRITER=pallas_rmw_once: no call copies a pool back; after the loop one
        flush op takes the forward's records, each call's rows in layer order and
        those layers' pools, and its new pools are copied back. A loop that never
        reaches the flush fails the after-warmup check instead of serving stale
        SWA rows."""
        plan = msgspec.structs.replace(_plan(), writer="pallas_rmw_once")
        flushed = []

        def flush(records, rows, pools):
            flushed.append((records, rows, pools))
            return [p + 9 for p in pools]

        run = self._drive(None, 2, 15, plan=plan, flush=flush)
        self.assertEqual(
            [c[1] for c in run.op.calls], [[3, 4, 5, 6, 7], [9, 10, 11, 12, 13]]
        )
        records, rows, pools = flushed.pop()
        self.assertEqual(flushed, [])
        self.assertIs(records, _step(run.op.calls[0])["swa_records"])
        self.assertEqual(
            [r[:, 0, 0].tolist() for r in rows], [[3, 4, 5, 6, 7], [9, 10, 11, 12, 13]]
        )
        layers = [3, 4, 5, 6, 7, 9, 10, 11, 12, 13]
        self.assertEqual(len(pools), len(layers))
        for i in range(40):
            self.assertTrue((run.pages[i] == (9 if i in layers else 0)).all(), i)
        self.assertEqual(l2._DEFERRED, [])
        l2._FLUSHED.clear()
        l2.check_writer()  # nothing deferred, nothing to flush
        l2._FLUSHED[int(records.shape[0])] = [2, 2]  # the shared records' rows: 1
        l2.check_writer()
        stale = self._drive(None, 2, 9, plan=plan)  # no flush_after_layers around it
        self.assertEqual(len(stale.op.calls), 1)
        self.assertTrue((stale.pages[3] == 0).all())
        with self.assertRaisesRegex(RuntimeError, r"rows=1 calls=3 flushed=2"):
            l2.check_writer()

    def test_deferred_writer_flushes_a_split_head_before_it_ends(self):
        """ENGRAM_SPLIT_CUT + WRITER=pallas_rmw_once: the head program's loop
        (layers up to the cut) ends by raising SplitHeadDone through the flush
        hook. Its calls' rows are flushed in the head; else the tail clears them
        and those layers' SWA rows are never written (check_writer fails)."""
        plan = msgspec.structs.replace(_plan(), writer="pallas_rmw_once")
        flushed = []

        def flush(records, rows, pools):
            flushed.append(rows)
            return [p + 9 for p in pools]

        l2._FLUSHED.clear()
        run = self._drive(None, 2, 14, plan=plan, flush=flush, head_done=True)
        self.assertEqual(
            [c[1] for c in run.op.calls], [[3, 4, 5, 6, 7], [9, 10, 11, 12, 13]]
        )
        self.assertEqual(len(flushed), 1)
        layers = [3, 4, 5, 6, 7, 9, 10, 11, 12, 13]
        for i in range(40):
            self.assertTrue((run.pages[i] == (9 if i in layers else 0)).all(), i)
        self.assertEqual(l2._DEFERRED, [])
        l2.check_writer()  # every deferred call was flushed

    def test_deferred_writer_counts_replay_for_store_hits(self):
        """A verify graph bound without tracing (lowered-graph store) still
        reaches check_writer: with no counts, an unflushed call would pass."""
        plan = msgspec.structs.replace(_plan(), writer="pallas_rmw_once")
        with trace_notes.collect() as notes:
            self._drive(None, 2, 9, plan=plan)  # no flush_after_layers around it
        traced = {rows: list(counts) for rows, counts in l2._FLUSHED.items()}
        l2._FLUSHED.clear()
        trace_notes.replay(tuple(notes))
        self.assertEqual(l2._FLUSHED, traced)
        with self.assertRaisesRegex(RuntimeError, r"rows=1 calls=1 flushed=0"):
            l2.check_writer()

    def _drive_fill(self, rows, value, sparsecore=True):
        """Layers 2-39 (INDEX=post, writer pallas_rmw_once) at ``rows`` verify
        rows, TOPK_FILL=``value``. Each consumer's (24, 28, 32, 36) selection
        takes the armed fill as the attention backend does: on the SparseCore
        top-k it runs the fill with a fenced select that records the pool it
        fences, on the fused top-k it refuses. The fake flush adds each layer's
        id (its rows) to its pool."""
        from sglang_tpu.models.deepseek_v41 import topk_fill

        self.T = rows
        plan = msgspec.structs.replace(_index_plan("post"), writer="pallas_rmw_once")
        flushed, fenced = [], []

        def flush(records, row_blocks, pools):
            ids = [r[i, 0, 0] for r in row_blocks for i in range(r.shape[0])]
            flushed.append([int(i) for i in ids])
            return [p + i for p, i in zip(pools, ids, strict=True)]

        def consumer(layer_id, prepare):
            def run(x, positions, forward_batch, backend):
                fill = topk_fill.take()
                if fill is not None and sparsecore:
                    fill.run(lambda p: fenced.append((layer_id, p)) or ("ids", p))
                elif fill is not None:
                    fill.refuse("fused_topk")
                return prepare(x, positions, forward_batch, backend)

            return run

        def setup(layers):
            for i in INDEX_LAYERS:
                q, kv = torch.rand(rows, 8, 512), torch.rand(rows, 512)
                self._index_layer(layers, i, q, kv, [])
                if i >= 24:
                    attn = layers[i].self_attn
                    attn._forward_prepare = consumer(i, attn._forward_prepare)

        stats = (torch.rand(rows, 4), torch.rand(rows, 4, 1), torch.rand(rows, 4, 4))
        backend = SimpleNamespace(
            decoder_stop_layer=None, gather_main_group=lambda **kw: None
        )
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL.override(value),
            mock.patch.object(mhc, "combine", return_value=torch.rand(rows, 5120)),
            mock.patch.object(mhc, "mix_stats", return_value=stats),
        ):
            run = self._drive(
                None, 2, 40, plan=plan, setup=setup, backend=backend, flush=flush
            )
        l2.check_writer()  # every deferred call flushed once
        l2._FLUSHED.clear()
        return run, flushed, fenced

    def test_topk_fill_flushes_the_pending_calls_under_each_consumers_top_k(self):
        """TOPK_FILL=all: each consumer-led call (24, 28, 32, 36) whose selection
        runs the SparseCore top-k flushes the calls before it there, its first
        new pool through the fenced select; the last call flushes after the
        loop. A layer list fills only there ("36": 2-35 in one flush). Every
        pool ends as with the one flush after the loop. The fused TensorCore
        top-k (6 rows) refuses: one flush, as with the flag off."""
        layers = list(range(2, 40))
        want = {i: (i if i in layers else 0) for i in range(40)}
        off, off_flushed, _ = self._drive_fill(12, "")
        self.assertEqual(off_flushed, [layers])
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            on, on_flushed, fenced = self._drive_fill(12, "all")
        self.assertEqual(
            on_flushed,
            [list(range(2, 24)), [24, 25, 26, 27], [28, 29, 30, 31], [32, 33, 34, 35],
             [36, 37, 38, 39]],
        )  # fmt: skip
        # The fenced pool is each partial flush's first new pool.
        self.assertEqual([(i, int(p.flatten()[0])) for i, p in fenced],
                         [(24, 2), (28, 24), (32, 28), (36, 32)])  # fmt: skip
        fused, fused_flushed, fused_fenced = self._drive_fill(
            6, "all", sparsecore=False
        )
        self.assertEqual((fused_flushed, fused_fenced), ([layers], []))
        one, one_flushed, one_fenced = self._drive_fill(12, "36")
        self.assertEqual(one_flushed, [list(range(2, 36)), [36, 37, 38, 39]])
        self.assertEqual([(i, int(p.flatten()[0])) for i, p in one_fenced], [(36, 2)])
        two, two_flushed, _ = self._drive_fill(12, "24,36")
        self.assertEqual(
            two_flushed, [list(range(2, 24)), list(range(24, 36)), [36, 37, 38, 39]]
        )
        with self.assertRaisesRegex(ValueError, "comma-separated layer ids"):
            self._drive_fill(12, "24;36")
        for table in (l2._DEFERRED, l2._FLUSHED, l2._STAND_INS):
            table.clear()
        for run in (off, on, fused, one, two):
            for i in range(40):
                self.assertTrue((run.pages[i] == want[i]).all(), i)
        lines = [m.split("[dsv41] ", 1)[1] for m in logs.output if "topk_fill" in m]
        self.assertIn(
            "site=l2_verify_mk_topk_fill segment=24-27 rows=12 used=True", lines
        )
        self.assertIn(
            "site=l2_verify_mk_topk_fill segment=8-13 rows=12 used=False"
            " why=no_prepared_select",
            lines,
        )

    def test_without_a_plan_every_layer_runs_the_original(self):
        original = mock.Mock(return_value="unfused")
        layer = SimpleNamespace(layer_id=3)
        state = mhc.HcState(torch.zeros(6, 4, 8), torch.zeros(6, 4))
        self.assertEqual(
            l2.forward_layer(original, layer, None, state, None, "fb", None), "unfused"
        )
        original.assert_called_once_with(layer, None, state, None, "fb", None)


    def _l01_drive(self, l01: bool, rows: int = 6, engram_block=None, replicas: int = 0):
        """forward_layer over layers 0..2 as the model loop runs them (layer 1 has
        Engram, whose model-loop forward adds 1000); the plain segments stay off.
        ``replicas``: the plan's slots as prepare sets them from
        SGLANG_TPU_DSV41_L2_MK_REPLICAS; segment 3-7 then runs too (layers 0..7),
        with build_replicas' tables on its first layer and the real l2._static."""
        self.T = rows
        allowed, end, static = frozenset(), 3, _fake_static
        if replicas:
            allowed, end, static = frozenset({(3, 7)}), 8, l2._static
        plan = msgspec.structs.replace(
            _plan(allowed=allowed), kernel=l2._KERNEL, writer="pallas_rmw_once", l01=l01,
            replicas=replicas,
        )  # fmt: skip
        engram = SimpleNamespace(eps=1e-6, clamp_value=1e-6, image_token_id=None)
        loop_engram = mock.Mock(side_effect=lambda e, x, *a, **k: x + 1000)
        rows_words = torch.full((rows * 816,), 5, dtype=torch.int32)
        operands = l2_mk_l01.Operands(
            (1e-6, 1e-6),
            (rows_words, torch.full((4, 5120), 6.0), torch.full((3200,), 7.0), torch.full((30720, 640), 8.0)),
        )

        def block(i, state):  # deepseek_v4's Engram block before layer i
            if i != 1:
                return state
            if engram_block is not None:
                return engram_block(state)
            return state.with_residual(l2.skip_applied_engram(loop_engram, engram, state.residual))

        def setup(layers):
            layers[1].engram = engram
            for layer in layers:  # what the real l2._static reads besides _constants
                layer.self_attn = SimpleNamespace(compress_ratio=0 if layer.layer_id < 2 else 2)
                layer.mlp.routed_scaling_factor = 1.5
            if replicas:  # build_replicas: a built segment call's first layer only
                for k, name in enumerate(l2_mk_replicas.ATTRS):
                    setattr(layers[3], name, torch.full((1,), 300.0 + k))

        shared = {n: torch.full((1,), i) for i, n in enumerate(prog.STEP_OPERANDS)}
        pool = SimpleNamespace(get_swa_pages=lambda i: torch.zeros(2, 64, 512))
        streams = self._residual()  # hc_broadcast's [T, 4, H] (stream 0: the embedding rows)
        state = mhc.HcState(streams)
        constants = (512**-0.5, 1e-6, 1e-6, 20, 1e-6, 1e-6, 3072)
        with (
            mock.patch.object(l2, "_l01_reason", return_value=None),
            mock.patch.object(l2, "_l01_step_inputs", return_value=(shared, pool)),
            mock.patch.object(l2_mk_l01, "forward_operands", return_value=(operands, None)),
            mock.patch.object(l2, "_engram_gate_weight", return_value=torch.ones(4, 5120)),
            mock.patch.object(l2, "_constants", return_value=constants),
        ):  # fmt: skip
            run = self._drive(
                None, 0, end, state=state, plan=plan, setup=setup, engram_block=block,
                flush=mock.Mock(side_effect=lambda records, rows_, pages: [p + 1 for p in pages]),
                static=static,
            )  # fmt: skip
        return SimpleNamespace(run=run, loop_engram=loop_engram, operands=operands, streams=streams)

    def test_flag_on_runs_layers_0_and_1_as_one_call(self):
        """At layer 0 one op over (0, 1) from the embedding rows, with layer 1's
        Engram operands after both layers' weights; the loop's Engram on layer 1
        passes the stand-in through, layer 1 closes with its serving boundary into
        layer 2, which runs unfused on the closed state; the call's SWA rows go to
        the deferred flush."""
        for rows in (6, 12, 24):
            with self.subTest(rows=rows):
                l2._STAND_INS.clear()
                l2._ENGRAM_DONE.clear()
                e = self._l01_drive(True, rows)
                self.assertEqual(len(e.run.op.calls), 1)
                step_, layers, enter, weights, exit_layer = e.run.op.calls[0]
                self.assertEqual((layers, enter, exit_layer), ([0, 1], "pending_y", l2._NO_EXIT))
                self.assertEqual([int(w[0]) for w in weights[:2]], [0, 1])
                self.assertEqual(list(weights[2:6]), list(e.operands.engram))
                self.assertEqual(int(weights[6][0]), 0)  # the call's buffers last
                step = _step(e.run.op.calls[0])
                self.assertTrue(torch.equal(step["y"], e.streams[:, 0]))
                self.assertTrue(torch.equal(step["residual"], e.streams.flatten(1)))
                e.loop_engram.assert_not_called()
                e.run.closed.assert_called_once()
                args, kw = e.run.closed.call_args
                self.assertEqual(args[0], "ffn_hc1")
                self.assertEqual(kw["next"], "boundary2")
                self.assertTrue(torch.equal(args[1], step["y"] + 1))  # the call's y
                # layer 2 alone ran the original, on the closed state
                self.assertEqual([c.args[0].layer_id for c in e.run.original.call_args_list], [2])
                self.assertEqual(l2._ENGRAM_DONE, [])
                self.assertIsNone(l2._L01_SEEN[rows])  # the engagement note: used

    def test_flag_off_keeps_layers_0_and_1_unfused(self):
        """The mutant check: without the flag no call runs, the loop's Engram
        applies on layer 1, and layers 0..2 all run the original."""
        e = self._l01_drive(False)
        self.assertEqual(e.run.op.calls, [])
        e.loop_engram.assert_called_once()
        self.assertEqual([c.args[0].layer_id for c in e.run.original.call_args_list], [0, 1, 2])

    def test_loop_engram_rewrite_fails_loudly(self):
        """The loop's Engram on layer 1 must hand the stand-in through: a new
        residual means it ran on top of the call's."""
        with self.assertRaisesRegex(RuntimeError, "Engram ran in the call"):
            self._l01_drive(True, engram_block=lambda state: state.with_residual(state.residual + 0))

    def test_replica_plan_hands_the_l01_call_no_replica_operands(self):
        """With SGLANG_TPU_DSV41_L2_MK_REPLICAS and L01 both on, the L0 + L1 call
        (L01_KNOBS: no mk_replicas; layer 0 holds no replica tables) gets only
        tensors and no replica operands, else the op's dispatch fails at the first
        verify trace; the plain call 3-7 still takes its first layer's five."""
        for rows in (6, 12, 24):
            with self.subTest(rows=rows):
                l2._STAND_INS.clear()
                l2._ENGRAM_DONE.clear()
                e = self._l01_drive(True, rows, replicas=16)
                weights = {tuple(call[1]): call[3] for call in e.run.op.calls}
                self.assertEqual(sorted(weights), [(0, 1), (3, 4, 5, 6, 7)])
                l01 = weights[(0, 1)]
                self.assertTrue(all(isinstance(w, torch.Tensor) for w in l01), l01)
                # both layers' weights, layer 1's Engram, the call's buffers
                self.assertEqual(len(l01), 2 + len(prog.L01_ENGRAM) + 1)
                tail = weights[(3, 4, 5, 6, 7)][-len(prog.REPLICA_OPERANDS) :]
                self.assertEqual([float(w[0]) for w in tail], [300.0, 301.0, 302.0, 303.0, 304.0])


class TestRatioOneSegments(_Isolated):
    """T-191 refused segments 21-23, 25-27, 29-31 and 33-35 in every verify
    (why=gather_groups): decoder replay's split of the gather groups at the tail
    start (layer 20) reached the verify forward. A verify reads the backend's full
    groups, so each runs on its index layer's kept gather and releases it."""

    RATIO1_SEGMENTS = ((21, 22, 23), (25, 26, 27), (29, 30, 31), (33, 34, 35))

    def _backend(self):
        from sglang_tpu.models.deepseek_v41 import attention_backend as ab

        ratios = [0, 0] + [2] * 18 + [1] * 20
        full = ab.main_gather_groups(
            compress_ratios=ratios,
            index_source_layer_ids=INDEX_LAYERS,
            source_layer_of=lambda i: (
                20 if ratios[i] == 1 else max(s for s in (2, 8, 14) if s <= i)
            ),
            layer_ids=range(40),
        )
        backend = object.__new__(ab.DSV41TPUAttnBackend)
        backend.gather_groups = full
        # The L2 verify MK recipes set SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD.
        backend.gather_groups_per_forward = True
        # As T-191 boots: decoder replay with the tail at the source (layer 20).
        _, backend.replay_gather_groups = ab._decoder_tail_sets(
            low_ratios=(1, 2), compress_ratios=ratios, num_hidden_layers=40,
            gather_groups=full, late=20, decoder_replay=True,
        )  # fmt: skip
        backend.token_to_kv_pool = "pool"
        backend._swa_metadata = lambda md: None
        backend._attention_cos_sin = lambda table, md: "inv_rope"
        return backend

    @staticmethod
    def _metadata(rows, first, tail_rows=None):
        gathered = (
            torch.full((rows, 512, 128), first, dtype=torch.int32),
            torch.ones(rows, 512),
            torch.full((rows,), 512, dtype=torch.int32),
        )
        return SimpleNamespace(
            tail_rows=tail_rows,
            swa_window_plan=None,
            positions=torch.arange(rows),
            query_start_loc=torch.tensor([0, rows]),
            swa_meta=torch.zeros(1, 8, dtype=torch.int32),
            swa_write_records=torch.zeros(rows, dtype=torch.int32),
            gathered_main={first: gathered},
        )

    def _drive(self, backend, segment, rows):
        """forward_layer at the segment's first layer of a verify forward, its
        forward gates real, the device and buffer gates (TPU-only) passed."""
        layers = [SimpleNamespace(layer_id=i) for i in range(40)]
        model = SimpleNamespace(
            layers=layers, end_layer=40, dspark_layers_to_capture=[37, 38, 39]
        )
        l2._PLAN[:] = [_plan()]
        l2._MODEL[:] = [lambda: model]
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True)
        )
        state = mhc.HcState(torch.zeros(rows, 4, 8), torch.zeros(rows, 4))
        ran = mock.Mock(return_value="fused")
        with (
            mock.patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ),
            mock.patch.object(
                l2, "_call_reason",
                side_effect=lambda plan, seg, st, fb, n: l2._forward_reason(model, seg, fb, n),
            ),
            mock.patch.object(l2, "_run", ran),
            self.assertLogs(l2.logger, level="INFO") as logs,
        ):  # fmt: skip
            out = l2.forward_layer(
                mock.Mock(return_value="unfused"), layers[segment[0]],
                positions=None, state=state, input_ids=None,
                forward_batch=forward_batch, input_ids_global=None,
            )  # fmt: skip
        return out, logs.output, forward_batch

    def test_verify_engages_the_ratio_one_segments(self):
        backend = self._backend()
        for segment in self.RATIO1_SEGMENTS:
            for rows in (6, 12, 24):
                with self.subTest(segment=segment, rows=rows):
                    l2._LOGGED.clear()
                    first = segment[0] - 1
                    md = backend.forward_metadata = self._metadata(rows, first)
                    out, logs, fb = self._drive(backend, segment, rows)
                    name = prog.segment_name(segment)
                    self.assertEqual(out, "fused")
                    self.assertIn(f"segment={name} rows={rows} used=True", logs[0])
                    with (
                        mock.patch(
                            "sglang.srt.model_executor.forward_context.get_attn_backend",
                            return_value=backend,
                        ),
                        mock.patch.object(l2, "_rope_table", return_value="table"),
                        mock.patch(
                            "sglang_tpu.twoshot_all_reduce._rank_tensor",
                            return_value=torch.zeros(1, dtype=torch.int32),
                        ),
                        mock.patch(
                            "sglang_tpu.models.deepseek_v41.local_expert_moe._moe_row_bound",
                            return_value=None,
                        ),
                    ):  # fmt: skip
                        words = md.gathered_main[first][0]
                        step, _ = l2._step_inputs(
                            SimpleNamespace(layers=[None] * 40), segment, fb
                        )
                    # The segment attends its index layer's gather, its group's
                    # last reader, and releases it.
                    self.assertIs(step["main_words"], words)
                    self.assertEqual(md.gathered_main, {})

    def test_verify_engages_the_capture_segment(self):
        """Segment 37-39 holds DSpark capture layers 38 and 39 (the call returns
        their captures); it engages on index layer 36's gather like the others
        instead of refusing with why=dspark_capture."""
        backend = self._backend()
        for rows in (6, 12, 24):
            with self.subTest(rows=rows):
                l2._LOGGED.clear()
                backend.forward_metadata = self._metadata(rows, 36)
                out, logs, _ = self._drive(backend, (37, 38, 39), rows)
                self.assertEqual(out, "fused")
                self.assertIn(f"segment=37-39 rows={rows} used=True", logs[0])

    def test_an_index_layer_leads_its_own_group(self):
        """INDEX post / split: a segment led by its index layer is that layer's
        whole gather group and runs before anything gathered it (the hook does);
        a run whose layers span two groups is refused."""
        backend = self._backend()
        model = SimpleNamespace(end_layer=40, dspark_layers_to_capture=None)
        for segment in prog.index_segments(A333_SEGMENTS, INDEX_LAYERS)[1:]:
            backend.forward_metadata = self._metadata(6, segment[0])
            backend.forward_metadata.gathered_main.clear()
            with (
                self.subTest(segment=segment),
                mock.patch(
                    "sglang.srt.model_executor.forward_context.get_attn_backend",
                    return_value=backend,
                ),
            ):
                self.assertIsNone(
                    l2._forward_reason(model, segment, SimpleNamespace(), 6, leads=True)
                )
                # The previous group's last layer too.
                spanning = (segment[0] - 1,) + segment
                why = l2._forward_reason(model, spanning, None, 6, leads=True)
                self.assertRegex(why, rf"^gather_groups=\[\d+, {segment[0]}\]$")

    def test_decoder_replay_extend_keeps_the_split_groups(self):
        backend = self._backend()
        fb = SimpleNamespace()
        for tail_rows in (0, 128):
            backend.forward_metadata = self._metadata(6, 20, tail_rows)
            model = SimpleNamespace(end_layer=40, dspark_layers_to_capture=None)
            with mock.patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ):
                why = l2._forward_reason(model, (21, 22, 23), fb, 6)
            self.assertEqual(why, "gather_groups=[21, 22, 23]")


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
        shapes["q_lora"] = ((t, 1280), torch.bfloat16)
        shapes["kv"] = ((t, 512), torch.bfloat16)
        shapes["q"] = ((t, 4096), torch.bfloat16)
        expected = [shapes[n] for n in prog.OUTPUTS] + [
            ((9, 64, 512), torch.bfloat16)
        ] * 3
        for enter in prog.ENTRIES:
            with FakeTensorMode():
                step = []
                for name in prog.step_names(enter):
                    shape, dtype = shapes.get(name, ((t,), torch.int32))
                    step.append(torch.empty(shape, dtype=dtype))
                pools = [
                    torch.empty(9, 64, 512, dtype=torch.bfloat16) for _ in range(3)
                ]
                outs = torch.ops.sglang_tpu_pallas.dsv41_l2_verify_mk(
                    step, [], pools, [3, 4, 5], enter, [], l2._NO_EXIT
                )
                captured = torch.ops.sglang_tpu_pallas.dsv41_l2_verify_mk(
                    step, [], pools, [37, 38, 39], enter, [1, 2], l2._NO_EXIT
                )
                exited = torch.ops.sglang_tpu_pallas.dsv41_l2_verify_mk(
                    step, [], pools, [33, 34, 35], enter, [], 36
                )
            self.assertEqual([(tuple(o.shape), o.dtype) for o in outs], expected, enter)
            # The capture output sits between the shifted state and the pools.
            with_capture = (
                expected[:5] + [((t, 2 * 5120), torch.bfloat16)] + expected[5:]
            )
            self.assertEqual(
                [(tuple(o.shape), o.dtype) for o in captured], with_capture, enter
            )
            # So do the exit layer's q_lora and kv.
            with_exit = expected[:5] + [shapes["q_lora"], shapes["kv"]] + expected[5:]
            self.assertEqual(
                [(tuple(o.shape), o.dtype) for o in exited], with_exit, enter
            )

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
            "SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS",
            "SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS_BY_LAYERS",
            "SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX",
            "SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT",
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


def _verify_records(rng, rows, num_pages, *, pad_requests=0, pad_rows=0, starts=None):
    """csa2.swa_metadata's records for a verify of rows // 6 requests, 6 rows
    each: token p of a request at slot table[(p // 64) % C] * 64 + p % 64 of its
    distinct pages; ``pad_requests`` trailing requests on the null page (records
    < 64), ``pad_rows`` trailing rows of the last live one -1 (not valid).
    ``starts``: each request's first position (else random)."""
    b, cols = rows // 6, 3
    pages = rng.choice(np.arange(1, num_pages), size=(b, cols), replace=False)
    pages[b - pad_requests :] = 0
    if starts is None:
        starts = rng.integers(0, 4096, size=b)
    out = []
    for req in range(b):
        pos = int(starts[req]) + np.arange(6)
        out.append(pages[req, (pos // PAGE) % cols] * PAGE + pos % PAGE)
    out = np.concatenate(out).astype(np.int32)
    live = rows - 6 * pad_requests
    out[live - pad_rows : live] = -1
    return jnp.asarray(out)


class TestPallasRmwWriter(CustomTestCase):
    """SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER=pallas_rmw (Perf Lab A-738's tile
    read-modify-write kernel, interpreted on CPU) writes the same pools as the
    xla writer, bit for bit, call after call."""

    def _chain(self, layers, rows, num_pages, calls):
        rng = np.random.default_rng(layers * 100 + rows)
        pools = [_random_bf16(rng, (num_pages, PAGE, 512)) for _ in range(layers)]

        def step(impl):
            return jax.jit(
                lambda p, r, v: l2_mk_writer.write_segment_rows(
                    p, r, v, impl=impl, interpret=impl == "pallas_rmw"
                )
            )

        rmw, xla = step("pallas_rmw"), step("xla")
        got, want = pools, pools
        for i, records in enumerate(calls):
            values = _random_bf16(rng, (layers, rows, 512))
            got, want = rmw(got, records, values), xla(want, records, values)
            for layer in range(layers):
                np.testing.assert_array_equal(
                    _bits(got[layer]), _bits(want[layer]),
                    err_msg=f"L{layers} rows={rows} call={i} layer={layer} {records}",
                )  # fmt: skip

    def test_verify_records_match_xla_at_every_bucket(self):
        """Serving's record layout at every verify bucket for the split forms'
        writers: 6 layers (2-7 > 8, 8-13 with its exit refused) and 4 (20-23 >
        24, 36-39): page crossings 61-63 -> 0-2, tile crossings 14-15 -> 16,
        null-page padding requests, -1 padding rows, then a call that wraps a
        request onto the slots the previous one wrote."""
        num_pages = 28  # 8 requests x 3 pages + the null page
        for layers in (6, 4):
            for rows in prog.VERIFY_ROWS:
                b = rows // 6
                rng = np.random.default_rng(rows)
                calls = [
                    _verify_records(rng, rows, num_pages, starts=[61 + 64 * i for i in range(b)]),
                    _verify_records(rng, rows, num_pages, starts=[11 + 16 * i for i in range(b)],
                                    pad_rows=2),
                    _verify_records(rng, rows, num_pages, pad_requests=b - 1, pad_rows=3),
                    _verify_records(rng, rows, num_pages),
                ]  # fmt: skip
                self._chain(layers, rows, num_pages, calls)

    def test_edge_records_match_xla(self):
        """A-738's edge records: tile boundaries 79|80 and 127|128, the last
        page's last tiles, every row in one tile, two interleaved rows per tile,
        unsorted rows, null-page (< 64), negative and past-the-pool rows, and a
        call that drops every row."""
        num_pages = 12
        cap = num_pages * PAGE
        calls = [
            [79, 80, 127, 128, cap - 17, cap - 16, cap - 1, 64, -1, 5, cap, cap + 3],
            list(range(96, 108)),
            [200, 210, 201, 211, 202, 212, 203, 213, 204, 214, 205, 215],
            [-1, 0, 63, cap, cap + 1, -7, -1, 1, 2, 3, cap + 64, 10**6],
            [400, 66, 655, 130, 129, 300, 640, 703, 641, 77, 78, 76],
        ]
        records = [jnp.asarray(np.array(c, np.int32)) for c in calls]
        self._chain(6, 12, num_pages, records)
        self._chain(4, 6, num_pages, [r[:6] for r in records])

    def _stack_chain(self, blocks, rows, num_pages, calls):
        """pallas_rmw_once: one stack writer per verify over calls of ``blocks``
        layers vs one pallas_rmw call per block, bit for bit, call after call."""
        n = sum(blocks)
        rng = np.random.default_rng(n * 100 + rows)
        pools = [_random_bf16(rng, (num_pages, PAGE, 512)) for _ in range(n)]
        bounds = [sum(blocks[:b]) for b in range(len(blocks) + 1)]

        @jax.jit
        def per_call(p, r, v):
            p = list(p)
            for a, b in zip(bounds[:-1], bounds[1:]):
                p[a:b] = l2_mk_writer.write_segment_rows(
                    p[a:b], r, v[a:b], impl="pallas_rmw", interpret=True
                )
            return p

        @jax.jit
        def stack(p, r, v):
            blocks_ = [v[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
            return l2_mk_writer.write_stack_rows(p, r, blocks_, interpret=True)

        got, want = pools, pools
        for i, records in enumerate(calls):
            values = _random_bf16(rng, (n, rows, 512))
            got, want = stack(got, records, values), per_call(want, records, values)
            for layer in range(n):
                np.testing.assert_array_equal(
                    _bits(got[layer]), _bits(want[layer]),
                    err_msg=f"blocks={blocks} rows={rows} call={i} layer={layer} {records}",
                )  # fmt: skip

    def test_topk_fill_split_flushes_match_the_one_flush(self):
        """TOPK_FILL writes the c4 stack as 2-23 (under L24's top-k), 24-27,
        28-31, 32-35 (under L28-36's) and 36-39 (after the loop), each first
        new pool through a barrier with stand-in top-k IDs: the pools the one
        flush writes, bit for bit, at 6/12/24 rows over serving's verify records
        (page and tile crossings, null-page padding, -1 rows, random contexts)."""
        blocks = (6, 6, 6, 4, 4, 4, 4, 4)
        splits = ((0, 4), (4, 5), (5, 6), (6, 7), (7, 8))
        n, num_pages = sum(blocks), 20
        bounds = [sum(blocks[:b]) for b in range(len(blocks) + 1)]

        @jax.jit
        def one(p, r, v, ids):
            rows = [v[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
            return l2_mk_writer.write_stack_rows(p, r, rows, interpret=True)

        @jax.jit
        def split(p, r, v, ids):
            out = []
            for first, last in splits:
                lo, hi = bounds[first], bounds[last]
                ends = zip(bounds[first:last], bounds[first + 1 : last + 1])
                rows = [v[a:b] for a, b in ends]
                new = l2_mk_writer.write_stack_rows(p[lo:hi], r, rows, interpret=True)
                ids, new[0] = jax.lax.optimization_barrier((ids + 1, new[0]))
                out += new
            return out

        for rows in (6, 12, 24):
            b = rows // 6
            rng = np.random.default_rng(rows + 7)
            pools = [_random_bf16(rng, (num_pages, PAGE, 512)) for _ in range(n)]
            ids = jnp.zeros((rows, 512), jnp.int32)
            records = [
                _verify_records(rng, rows, num_pages, starts=[61 + 64 * i for i in range(b)]),
                _verify_records(rng, rows, num_pages, starts=[11 + 16 * i for i in range(b)],
                                pad_rows=2),
                _verify_records(rng, rows, num_pages, pad_requests=b - 1, pad_rows=3),
                _verify_records(rng, rows, num_pages),
            ]  # fmt: skip
            got, want = pools, pools
            for i, r in enumerate(records):
                values = _random_bf16(rng, (n, rows, 512))
                got, want = split(got, r, values, ids), one(want, r, values, ids)
                for layer in range(n):
                    np.testing.assert_array_equal(
                        _bits(got[layer]), _bits(want[layer]),
                        err_msg=f"rows={rows} call={i} layer={layer}",
                    )  # fmt: skip

    def test_stack_writer_matches_the_per_call_writers(self):
        """The stack writer (rows of every call as their own operand, one Mosaic
        call) is the per-call pallas_rmw writers bit for bit: the serving c4 stack
        (2-7, 8-13, 14-19 six layers, 20-23 ... 36-39 four) at 6 rows, unequal
        blocks at every bucket over serving's verify records, and A-738's edge
        records; layer mode's one-layer blocks."""
        num_pages = 12
        self._stack_chain(
            (6, 6, 6, 4, 4, 4, 4, 4),
            6,
            num_pages,
            [_verify_records(np.random.default_rng(0), 6, num_pages)],
        )
        for rows in prog.VERIFY_ROWS:
            b = rows // 6
            rng = np.random.default_rng(rows)
            calls = [
                _verify_records(rng, rows, 28, starts=[61 + 64 * i for i in range(b)]),
                _verify_records(rng, rows, 28, pad_requests=b - 1, pad_rows=3),
            ]  # fmt: skip
            self._stack_chain((6, 4, 1), rows, 28, calls)
        cap = num_pages * PAGE
        edges = [
            [79, 80, 127, 128, cap - 17, cap - 16, cap - 1, 64, -1, 5, cap, cap + 3],
            [200, 210, 201, 211, 202, 212, 203, 213, 204, 214, 205, 215],
            [-1, 0, 63, cap, cap + 1, -7, -1, 1, 2, 3, cap + 64, 10**6],
        ]
        records = [jnp.asarray(np.array(c, np.int32)) for c in edges]
        self._stack_chain((4, 6), 12, num_pages, records)
        self._stack_chain((1, 1, 1), 6, num_pages, [r[:6] for r in records])
        with self.assertRaisesRegex(ValueError, "3 pools for 4 layers"):
            l2_mk_writer.write_stack_rows(
                [jnp.zeros((4, PAGE, 512), jnp.bfloat16)] * 3,
                jnp.zeros((6,), jnp.int32),
                [jnp.zeros((4, 6, 512), jnp.bfloat16)],
                interpret=True,
            )

    def test_flag_value_and_errors(self):
        self.assertEqual(prog.parse_writer(" Pallas_RMW "), "pallas_rmw")
        self.assertEqual(prog.parse_writer("pallas_rmw_once"), "pallas_rmw_once")
        self.assertIn("pallas_rmw", prog.WRITERS)
        self.assertEqual(prog.parse_writer(None), "xla")
        with self.assertRaisesRegex(ValueError, "pallas_rmw writes"):
            l2_mk_writer.write_segment_rows(
                [jnp.zeros((4, PAGE, 512), jnp.float32)],
                jnp.zeros((6,), jnp.int32),
                jnp.zeros((1, 6, 512), jnp.float32),
                impl="pallas_rmw",
                interpret=True,
            )

    def test_pallas_rmw_and_stack_writer_gate_above_64_rows(self):
        """Guard 3(c): pallas_rmw_once (write_stack_rows) and pallas_rmw
        (write_segment_rows) engage Pallas only for T <= 64 and fall back
        cleanly to the bit-exact XLA scatter above T > 64 (preventing O(T^2)
        Python trace unroll and VMEM blowup on large batches)."""
        self.assertEqual(l2_mk_writer.PALLAS_RMW_MAX_ROWS, 64)
        num_pages = 8
        cap = num_pages * PAGE
        rng = np.random.default_rng(2402)

        # T == 64: Pallas kernel engages (boundary check; stubbed so CPU tests
        # avoid interpreting the 64x63/2 Python-unrolled loop).
        pallas_calls = []

        def fake_pallas_call(*args, **kwargs):
            pallas_calls.append(kwargs.get("name", ""))
            return lambda *call_args: tuple(call_args[-2:])

        pools_64 = [_random_bf16(rng, (num_pages, PAGE, 512)) for _ in range(2)]
        recs_64 = jnp.asarray(np.arange(64, 128, dtype=np.int32))
        vals_64 = _random_bf16(rng, (2, 64, 512))
        with mock.patch.object(l2_mk_writer.pl, "pallas_call", side_effect=fake_pallas_call):
            l2_mk_writer.write_stack_rows(
                pools_64, recs_64, [vals_64[:1], vals_64[1:]], interpret=True
            )
            l2_mk_writer.write_segment_rows(
                pools_64, recs_64, vals_64, impl="pallas_rmw", interpret=True
            )
        self.assertEqual(len(pallas_calls), 2, pallas_calls)
        self.assertTrue(all("_t64" in name for name in pallas_calls), pallas_calls)

        # T > 64 (T = 65 and T = 128): must NOT call pl.pallas_call; falls back
        # cleanly to XLA scatter bit-for-bit across collisions, null-page, -1, OOB.
        for t_big in (65, 128):
            blocks = (2, 3)
            n_layers = sum(blocks)
            pools = [_random_bf16(rng, (num_pages, PAGE, 512)) for _ in range(n_layers)]
            recs = np.arange(64, 64 + t_big, dtype=np.int32)
            recs[0] = -1  # negative pad
            recs[1] = 5  # null page (< 64)
            recs[2] = cap + 3  # OOB
            recs_j = jnp.asarray(recs)
            vals = _random_bf16(rng, (n_layers, t_big, 512))
            row_blocks = [vals[: blocks[0]], vals[blocks[0] :]]
            with mock.patch.object(
                l2_mk_writer.pl,
                "pallas_call",
                side_effect=AssertionError(f"pallas_call must not run at T={t_big}"),
            ):
                got_stack = jax.jit(
                    lambda p, r, b: l2_mk_writer.write_stack_rows(p, r, b)
                )(pools, recs_j, row_blocks)
                got_seg = jax.jit(
                    lambda p, r, v: l2_mk_writer.write_segment_rows(
                        p, r, v, impl="pallas_rmw"
                    )
                )(pools, recs_j, vals)
            want = l2_mk_writer.write_segment_rows(pools, recs_j, vals, impl="xla")
            for layer in range(n_layers):
                np.testing.assert_array_equal(
                    _bits(got_stack[layer]), _bits(want[layer]), err_msg=f"stack T={t_big} L={layer}"
                )
                np.testing.assert_array_equal(
                    _bits(got_seg[layer]), _bits(want[layer]), err_msg=f"seg T={t_big} L={layer}"
                )


# --------------------------------------------------------------------------- #
# Export for TPU on 8 CPU devices: the stub and the segment kernel.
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
    # Local (per-rank) serving forms at c0573d5a94; the slab and the tables per call.
    BIG = {
        "attn_mix": ((20480, 128), BF), "qa_w": ((5120, 1792), FP8),
        "wq_b": ((1280, 4096), FP8), "wo_a": ((4096, 1024), FP8),
        "wo_b": ((1024, 5120), FP8), "ffn_mix": ((20480, 128), BF),
        "gate_w": ((384, 5120), BF), "sh_w13": ((5120, 640), FP8),
        "sh_w2": ((288, 5120), FP8),
    }
    TABLES = {
        "w1": ((96, 5120, 3072), FP4), "w2": ((96, 1536, 5120), FP4),
        "s1": ((1536, 3072), F32), "s2": ((768, 5120), F32),
    }
    # mk_replicas: the replica tables in the tables' forms, R expert rows per layer.
    REPLICA_FORMS = {"rw1": "w1", "rw2": "w2", "rs1": "s1", "rs2": "s2"}

    def mosaic_calls(text):
        out = []
        for m in re.finditer(r'backend_config = "((?:[^"\\\\]|\\\\.)*)"(?:, kernel_name = "([^"]*)")?', text):
            raw = re.sub(r"\\\\([0-9A-Fa-f]{2})", lambda h: chr(int(h.group(1), 16)), m.group(1))
            try:
                outer = json.loads(raw)
                cfg = outer["custom_call_config"]
            except (ValueError, KeyError, TypeError):
                continue
            vmem = [c.get("size") for c in outer.get("scoped_memory_configs", [])
                    if c.get("memory_space") == 1]
            out.append([m.group(2), cfg.get("collective_id"),
                        round(vmem[0] / 2**20, 1) if vmem else None])
        return out

    def misaligned_lane_slices(text):
        # libtpu's Mosaic refuses a slice of a lane-tiled HBM / VMEM ref that is neither whole 128-lane tiles
        # nor ends at the ref's last lane; jaxlib on CPU does not check it, so it is repeated here.
        import base64
        from jax._src.interpreters import mlir as jmlir
        from jax._src.lib import tpu
        from jaxlib.mlir import ir
        from jaxlib.mlir.passmanager import PassManager
        bad = []
        for m in re.finditer(r'backend_config = "((?:[^"\\\\]|\\\\.)*)"', text):
            raw = re.sub(r"\\\\([0-9A-Fa-f]{2})", lambda h: chr(int(h.group(1), 16)), m.group(1))
            try:
                body = base64.b64decode(json.loads(raw)["custom_call_config"]["body"])
            except (ValueError, KeyError, TypeError):
                continue
            ctx = jmlir.make_ir_context()
            tpu.register_dialect(ctx)
            with ctx, ir.Location.unknown():
                ctx.allow_unregistered_dialects = True
                module = ir.Module.parse(body)
                PassManager.parse("builtin.module(mosaic-serde{serialize=false})").run(module.operation)
                stack = [module.operation]
                while stack:
                    op = stack.pop()
                    stack += [c.operation for r in op.regions for b in r.blocks for c in b.operations]
                    if op.name != "tpu.memref_slice":
                        continue
                    src, dst = ir.MemRefType(op.operands[0].type), ir.MemRefType(op.results[0].type)
                    if len(src.shape) < 2 or "semaphore" in str(src) or "smem" in str(src):
                        continue
                    size, full = dst.shape[-1], src.shape[-1]
                    base = op.operands[len(src.shape)].owner  # the lane dim's base index
                    start = (ir.IntegerAttr(base.attributes["value"]).value
                             if not isinstance(base, ir.Block) and base.name == "arith.constant" else None)
                    if size % 128 and size != full and (start is None or start + size != full):
                        bad.append([str(src), str(dst), start])
        return sorted(set(map(tuple, bad)))

    mesh = Mesh(np.array(jax.devices()[:8]), ("model",))
    results = []
    for case in json.loads(sys.argv[1]):
        if case[0] == "flush":  # ["flush", rows, blocks]: the deferred writer's flush program
            _, t, blocks = case
            pages = 1 + (t // 6) * ((t + 128 + 63) // 64 + 1)
            shard = NamedSharding(mesh, P("model"))
            avals = [jax.ShapeDtypeStruct((8 * t,), I32, sharding=shard)]
            avals += [jax.ShapeDtypeStruct((8 * n, t, 512), BF, sharding=shard) for n in blocks]
            avals += [jax.ShapeDtypeStruct((8 * pages, 64, 512), BF, sharding=shard)] * sum(blocks)
            jit_fn, n_args, donate, _ = prog.build_flush_program(tuple(blocks), mesh)
            with pe.tpu_info_for_cpu_export(), jax._src.config.export_ignore_forward_compatibility(True):
                exported = jax.export.export(jit_fn, platforms=["tpu"])(*avals)
            text = exported.mlir_module()
            main = re.search(r"func.func public @main\\((.*?)\\) ->", text, re.S).group(1)
            results.append(dict(
                case=case, n_args=n_args, donate=list(donate),
                donated=main.count("jax.buffer_donor") + main.count("tf.aliasing_output"),
                outs=[[a.shape[0] // 8, *a.shape[1:], str(a.dtype)] for a in exported.out_avals],
                mosaic=mosaic_calls(text), misaligned=misaligned_lane_slices(text),
            ))
            continue
        t, layers, writer, kernel, enter, *extra = case
        extra = extra[0] if extra else {}  # kinds, knobs ("name=int,..."), captures, exit_layer
        n_layers = len(layers)
        exit_pre = extra.get("exit_layer") is not None
        b = t // 6
        cols = (t + 128 + 63) // 64 + 1  # ops/csa2.swa_metadata_columns
        pages = 1 + b * cols
        step = {
            "rank": ((1,), I32), "y": ((t, 5120), BF), "residual": ((t, 20480), BF),
            "post": ((t, 4), F32), "comb": ((t, 4, 4), F32), "pre": ((t, 4), F32),
            "positions": ((t,), I32), "rope_table": ((16896, 128), F32),
            "inv_rope": ((t, 2, 128), F32), "starts": ((b + 1,), I32),
            "swa_meta": ((b, 2 + cols), I32), "main_words": ((t, 512, 128), I32),
            "main_scales": ((t, 512), F32), "main_counts": ((t,), I32),
            "swa_records": ((t,), I32), "n_live": ((1,), I32),
            "q_lora": ((t, 1280), BF), "kv": ((t, 512), BF), "q": ((t, 4096), BF),
            "slab": ((n_layers + exit_pre, prog.SMALL_LANES), F32),
        }
        static = prog.SegmentStatic(
            layers=tuple(layers), kinds=tuple(extra.get("kinds", (2,) * n_layers)),
            sm_scale=512**-0.5, rms_eps=1e-6, hc_eps=1e-6, sinkhorn=20, norm_eps=1e-6,
            qa_eps=1e-6, logical_inter=1152, topk=6, routed_scale=1.5, moe_tp=2,
            kernel=kernel, writer=writer, enter=enter, stacked=n_layers > 1,
            knobs=prog.parse_knobs(extra.get("knobs", "")),
            captures=tuple(extra.get("captures", ())), exit_layer=extra.get("exit_layer"),
            exit_engram=tuple(extra["exit_engram"]) if extra.get("exit_engram") else None,
        )
        if extra.get("l01"):  # the L0 + L1 call: V-534's knobs (or FP8 mk_l01=2), layer 1's Engram operands
            l01_desc = tuple(extra["l01"])
            static = static._replace(
                knobs=prog.l01_knobs(
                    l01_desc,
                    parity=bool(extra.get("l01_parity")),
                    trow=bool(extra.get("l01_trow")),
                ),
                l01=l01_desc,
            )
            step["main_words"] = ((1, 8, 128), I32)
        avals = []
        reps = dict(static.knobs).get("mk_replicas", 0)
        eg_fused = prog.exit_engram_mode(static.exit_engram) > 0
        names = prog.operand_names(
            n_layers, enter, exit_pre, static.exit_engram is not None, static.replicas,
            static.l01 is not None, static.stack_96r, eg_fused,
        )
        for name in names:
            if name in REPLICA_FORMS:  # R = reps / 4 expert rows per layer
                (rows, *rest), dt = TABLES[REPLICA_FORMS[name]]
                shape = (n_layers * reps // 4 * (rows // 96), *rest)
            elif name == "rflex":
                shape, dt = (n_layers * reps,), I32
            elif name == "x.engram_kv":  # whole rows, or the rank's TP8 split slice
                shape, dt = (t, 25600 // static.exit_engram[2]), BF
            elif name == "x.engram_w":
                shape, dt = (4, 5120), F32
            elif name in ("x.eg_rows", "x.eg_w", "x.eg_s", "x.eg_k"):
                fp8_eg = (
                    prog.exit_engram_mode(static.exit_engram) == 2
                    if eg_fused
                    else prog.l01_is_fp8(static.l01)
                )
                row_words = 1584 if fp8_eg else 816
                shape, dt = {"x.eg_rows": ((t * row_words,), I32), "x.eg_w": ((4, 5120), F32),
                             "x.eg_s": ((3200,), F32), "x.eg_k": ((30720, 640), FP8)}[name]
            elif name.endswith(".swa"):
                shape, dt = (pages, 64, 512), BF
            elif "." in name:
                shape, dt = BIG[name.split(".", 1)[1]]
            elif name in TABLES:
                shape, dt = TABLES[name]
                if static.stack_96r:
                    stride = 96 + reps // 4
                    shape = (n_layers * stride * (shape[0] // 96),) + shape[1:]
                else:
                    shape = (n_layers * shape[0],) + shape[1:]  # stacked per call
            else:
                shape, dt = step[name]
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
            mosaic=mosaic_calls(text), all_to_all=text.count("stablehlo.all_to_all"),
            partition_id="partition_id" in text, pads=text.count("stablehlo.pad"),
        ))
        if kernel == "l2_mk_segment":
            from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk
            cfg = prog.wide_cfg({**mk.DEFAULT_CFG, **dict(static.knobs)}, t)
            budget = mk.vmem_budget(t, n_layers, cols, enter, int(cfg["expert_loop_depth"]),
                                    int(cfg.get("mk_rec_bufs", mk.REC_BUFS)), int(cfg.get("mk_combine1", 0)),
                                    int(cfg.get("mk_dedup_vec", 0)), 640,
                                    "index_pre" if exit_pre else "pending_y",
                                    l01=int(cfg.get("mk_l01", 0)))
            results[-1].update(collective_id=mk.COLLECTIVE_ID,
                               limit_mib=round(budget["limit"] / 2**20, 1),
                               declared_mib=round(budget["declared"] / 2**20, 2),
                               misaligned=misaligned_lane_slices(text))
    print("RESULTS" + json.dumps(results))
    """
)


# The unfused MoE op of a layer whose tables are a stack (local_expert_moe's
# _stacked op), exported for TPU on the serving (rank 8, ep 1) mesh. Per case:
# the Mosaic kernels and the ops of every line that carries a stack type.
_EXPORT_STACKED_MOE = textwrap.dedent(
    """
    import importlib.util, json, os, re, sys, types
    os.environ["JAX_PLATFORMS"] = "cpu"
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split()
             if not f.startswith("--xla_force_host_platform_device_count")]
    os.environ["XLA_FLAGS"] = " ".join(flags + ["--xla_force_host_platform_device_count=8"])
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    # sglang_tpu.moe's __init__ imports torch_tpu, and the push modules its
    # jax_op at module level (never called here).
    for name in ("sglang_tpu.moe", "sglang_tpu.moe.pallas"):
        pkg = types.ModuleType(name)
        pkg.__path__ = list(importlib.util.find_spec(name).submodule_search_locations)
        sys.modules[name] = pkg
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None
    from sglang_tpu import pallas_export as pe
    pe.get_pallas_tpu_device_kind = lambda: "TPU7x"
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import fused_ep as fe, local_expert_moe as lem

    n, layers, hidden, inter, logical, topk = 96, 5, 5120, 1536, 1152, 6
    r1 = fe.fp4_scale_rows(hidden, 512, padded=True)
    r2 = fe.fp4_scale_rows(inter, 512, padded=True)
    e = layers * n
    stack_types = [f"tensor<{t}>" for t in (
        f"{e}x{hidden}x{2 * inter}xf4E2M1FN", f"{e}x{inter}x{hidden}xf4E2M1FN",
        f"{e * r1}x{2 * inter}xf32", f"{e * r2}x{hidden}xf32",
        f"{e}x{r1}x{2 * inter}xf32", f"{e}x{r2}x{hidden}xf32")]
    # local_expert_moe._program_mesh: the program's devices as (rank, ep = 1).
    mesh = Mesh(np.array(jax.devices()[:8]).reshape(8, 1), ("rank", "ep"))
    shard = NamedSharding(mesh, P("ep"))
    results = []
    for rows in json.loads(sys.argv[1]):
        avals = [jax.ShapeDtypeStruct(shape, dt, sharding=shard) for shape, dt in (
            ((rows, hidden), jnp.bfloat16), ((e, hidden, 2 * inter), jnp.float4_e2m1fn),
            ((e, inter, hidden), jnp.float4_e2m1fn), ((e * r1, 2 * inter), jnp.float32),
            ((e * r2, hidden), jnp.float32), ((1,), jnp.int32),
            ((rows, topk), jnp.int32), ((rows, topk), jnp.float32))]
        with tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS.override(64), \\
                pe.tpu_info_for_cpu_export(), \\
                jax._src.config.export_ignore_forward_compatibility(True):
            fn, _, _ = lem._make_jax_fn(mesh, n, logical, stacked=True)
            exported = jax.export.export(jax.jit(fn), platforms=["tpu"])(*avals)
        text = exported.mlir_module()
        ops = set()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("func.func") or not stripped.startswith("%"):
                continue  # the signature, region ends
            if any(t in line for t in stack_types):
                op = re.search(r" = (?:\\(.*?\\) )?([a-z_]+\\.[a-z_]+)(?: @([A-Za-z_]+))?", line)
                ops.add(op.group(1) + ("@" + op.group(2) if op.group(2) else ""))
        results.append(dict(
            rows=rows, outs=[list(a.shape) for a in exported.out_avals], stack_ops=sorted(ops),
            kernels=sorted(set(re.findall(r'kernel_name = "([A-Za-z0-9_]+)', text)))))
    print("RESULTS" + json.dumps(results))
    """
)


# l2_mk_program.gather_engram_kv in the program's shard_map on 8 CPU devices: each
# rank's engram_tp8_split slice in, whole kv rows on every rank out.
_GATHER = textwrap.dedent(
    """
    import json, os, sys
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import engram_tp8_split as es
    from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog

    mesh = Mesh(np.array(jax.devices()[:8]), ("model",))
    f = jax.jit(jax.shard_map(lambda k: prog.gather_engram_kv(k, 8), mesh=mesh,
                              in_specs=P("model"), out_specs=P("model"), check_vma=False))
    results = []
    for rows in json.loads(sys.argv[1]):
        kv = jnp.asarray(np.random.default_rng(rows).standard_normal((rows, 25600)), jnp.bfloat16)
        slices = [jnp.concatenate([kv[:, c] for c in es.split_columns(25600, 5120, r, 8)], 1)
                  for r in range(8)]
        got = np.asarray(f(jnp.concatenate(slices)).astype(jnp.float32)).reshape(8, rows, 25600)
        bad = np.asarray(f(jnp.concatenate(slices[::-1])).astype(jnp.float32)).reshape(8, rows, 25600)
        want = np.asarray(kv.astype(jnp.float32))
        results.append(dict(rows=rows, equal=[bool(np.array_equal(g, want)) for g in got],
                            reversed_equal=bool(np.array_equal(bad[0], want))))
    print("RESULTS" + json.dumps(results))
    """
)


def _run_export(cases, script=_EXPORT) -> list:
    root = Path(prog.__file__).resolve().parents[3]
    env = dict(os.environ, PYTHONPATH=f"{root / 'python'}{os.pathsep}{root}")
    proc = subprocess.run(
        [sys.executable, "-c", script, __import__("json").dumps(cases)],
        capture_output=True, text=True, env=env, timeout=1800,
    )  # fmt: skip
    if proc.returncode != 0:
        raise AssertionError(proc.stderr[-4000:])
    return __import__("json").loads(proc.stdout.split("RESULTS", 1)[1])


def _expected_outs(t, n_layers):
    pages = 1 + (t // 6) * ((t + 128 + 63) // 64 + 1)
    return [
        [t, 5120, "bfloat16"], [t, 20480, "bfloat16"], [t, 4, "float32"],
        [t, 4, 4, "float32"], [t, 4, "float32"],
    ] + [[pages, 64, 512, "bfloat16"]] * n_layers  # fmt: skip


class TestExport(CustomTestCase):
    def test_program_exports_for_tpu_with_the_stub(self):
        """Rows 6/12/24 as one-layer calls (layer mode), a 5-layer segment with
        stacked tables, both entries, and the SparseCore writer: TPU lowering of
        the whole program, pools donated, local output shapes as the op's fake
        declares."""
        cases = [
            [6, [3], "xla", "stub", "residual"],
            [12, [4], "xla", "stub", "pending_y"],
            [24, [3], "xla", "stub", "residual"],
            [24, [3, 4, 5, 6, 7], "xla", "stub", "residual"],
            [12, [21, 22, 23], "sparsecore", "stub", "pending_y"],
        ]
        for result in _run_export(cases):
            t, layers, writer, _, enter = result["case"]
            n_layers = len(layers)
            self.assertEqual(result["inputs"], result["n_args"])  # keep_unused
            self.assertEqual(result["donated"], n_layers)
            self.assertEqual(result["outs"], _expected_outs(t, n_layers))
            loop = f"dsv41_local_expert_loop_t{t + (-t % 8)}_g96_i1152_d3"
            for kernel in (
                "csa2",
                loop,
                "twoshot_all_reduce_ri_tp8",
                "router_topk_6_of_384_choice",
            ):
                self.assertIn(kernel, result["kernels"], result["case"])
            # Two mHC seam calls (K-9, K-10) per layer; the residual entry
            # skips the first layer's K-9 (the boundary ran it).
            seams = sum(name == "kernel" for name, *_ in result["mosaic"])
            self.assertEqual(
                seams, 2 * n_layers - (enter == "residual"), result["case"]
            )
            self.assertEqual(
                "write_swa_owned_pages" in result["kernels"], writer == "sparsecore"
            )

    def test_segment_kernel_exports_for_tpu_on_segment_3_7(self):
        """The c4 path with the real kernel: segment 3-7 entered after the
        boundary's qa epilogue, serving forms, rows 6 to 48. One Mosaic call (the
        segment kernel, collective id 21, its declared VMEM + 12 MiB) besides the
        local writer's XLA scatter; the 5 pools donated, nothing else aliased."""
        cases = [
            [t, [3, 4, 5, 6, 7], "xla", "l2_mk_segment", "residual"]
            for t in (6, 12, 24, 36, 48)
        ]
        for result in _run_export(cases):
            t = result["case"][0]
            self.assertEqual(result["inputs"], result["n_args"])
            self.assertEqual(result["donated"], 5)
            self.assertEqual(result["outs"], _expected_outs(t, 5))
            self.assertEqual(result["collective_id"], 21)
            # The PB-megakernel declared-VMEM rule (<= 48-52 MiB) up to 24 rows.
            self.assertLessEqual(result["declared_mib"], 48 if t <= 24 else 56)
            self.assertEqual(
                result["mosaic"],
                [[f"dsv41_l2_mk_segment_L5_t{t}_res", 21, result["limit_mib"]]],
                result["case"],
            )
            # Regression (T-206): the padded [5120, 640] shared w13's 64-lane
            # tail slice failed libtpu's Mosaic compile at boot.
            self.assertEqual(result["misaligned"], [], result["case"])

    def test_segment_kernel_exports_the_three_layer_and_capture_segments(self):
        """Segments 21-23 (ratio 1) and 37-39 with DSpark capture layers 38 and
        39, at the 3-layer knob set (V-280's: rec_bufs 6, entry prefetch, K-9
        de-replication, 1-level combine, the v11 trio): one Mosaic call each,
        37-39's capture [T, 2 * 5120] bf16 after the shifted state, no lane
        slice Mosaic refuses, and the scoped VMEM limit under the 62 MiB cap."""
        knobs = (
            "mk_layer_loop=0,mk_rec_bufs=6,mk_combine1=1,mk_dedup_vec=1,mk_router_dots=1,"
            "mk_shared_after_dedup=1,mk_entry_prefetch=1,mk_k9_derep=1"
        )
        cases = [
            [24, [21, 22, 23], "xla", "l2_mk_segment", "residual",
             {"kinds": [1, 1, 1], "knobs": knobs}],
            [6, [37, 38, 39], "xla", "l2_mk_segment", "residual",
             {"kinds": [1, 1, 1], "knobs": knobs, "captures": [1, 2]}],
            [24, [37, 38, 39], "xla", "l2_mk_segment", "residual",
             {"kinds": [1, 1, 1], "knobs": knobs, "captures": [1, 2]}],
        ]  # fmt: skip
        for result in _run_export(cases):
            t, _, _, _, _, extra = result["case"]
            captures = extra.get("captures", [])
            expected = _expected_outs(t, 3)
            if captures:
                expected = expected[:5] + [[t, 2 * 5120, "bfloat16"]] + expected[5:]
            self.assertEqual(result["outs"], expected, result["case"])
            self.assertEqual(result["donated"], 3)
            name = f"dsv41_l2_mk_segment_L3_t{t}_res" + "".join(
                f"_cap{i}" for i in captures
            )
            self.assertEqual(result["mosaic"], [[name, 21, result["limit_mib"]]])
            self.assertEqual(result["misaligned"], [], result["case"])
            self.assertLessEqual(result["limit_mib"], 62)

    def test_segment_kernel_exports_the_index_split_forms(self):
        """INDEX=split's calls: entered at an index layer's attention (20-23,
        2-7, 36-39 with its DSpark captures) and ending with the next index
        layer's K-9 (20-23 > 24, 2-7 > 8), at their knob sets (4-layer calls the
        3-layer set, 6-layer calls the 5-layer one): one Mosaic call each, the
        exit's q_lora / kv after the shifted state and captures, no lane slice
        Mosaic refuses, the scoped VMEM limit under the 62 MiB cap at 24 rows."""
        knobs5 = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1"
        )
        cases = [
            [6, [20, 21, 22, 23], "xla", "l2_mk_segment", "attention",
             {"kinds": [1] * 4, "knobs": _KNOBS_3, "exit_layer": 24}],
            [24, [20, 21, 22, 23], "xla", "l2_mk_segment", "attention",
             {"kinds": [1] * 4, "knobs": _KNOBS_3, "exit_layer": 24}],
            [24, [2, 3, 4, 5, 6, 7], "xla", "l2_mk_segment", "attention",
             {"knobs": knobs5, "exit_layer": 8}],
            [24, [36, 37, 38, 39], "xla", "l2_mk_segment", "attention",
             {"kinds": [1] * 4, "knobs": _KNOBS_3, "captures": [1, 2, 3]}],
        ]  # fmt: skip
        for result in _run_export(cases):
            t, layers, _, _, _, extra = result["case"]
            n = len(layers)
            captures = extra.get("captures", [])
            expected = _expected_outs(t, n)
            tail = [[t, len(captures) * 5120, "bfloat16"]] if captures else []
            if extra.get("exit_layer") is not None:
                tail += [[t, 1280, "bfloat16"], [t, 512, "bfloat16"]]
            self.assertEqual(
                result["outs"], expected[:5] + tail + expected[5:], result["case"]
            )
            self.assertEqual(result["donated"], n)
            name = (f"dsv41_l2_mk_segment_L{n}_t{t}_att" + "".join(f"_cap{i}" for i in captures)
                    + ("_xpre" if extra.get("exit_layer") is not None else ""))  # fmt: skip
            self.assertEqual(result["mosaic"], [[name, 21, result["limit_mib"]]])
            self.assertEqual(result["misaligned"], [], result["case"])
            self.assertLessEqual(result["limit_mib"], 62)

    def test_wide_rows_export_with_three_record_buffers(self):
        """36 and 48 rows with the serving knobs' 12 record buffers: the program
        hands the kernel 3 (12 would pass the 62 MiB cap, which the kernel refuses),
        for a 6-layer and a 4-layer index-led call."""
        cases = [
            [t, layers, "pallas_rmw_once", "l2_mk_segment", "attention",
             {"kinds": [kind] * len(layers), "knobs": _KNOBS_C4, "exit_layer": exit_layer}]
            for t in (36, 48)
            for layers, kind, exit_layer in (
                ([2, 3, 4, 5, 6, 7], 2, 8), ([20, 21, 22, 23], 1, 24),
            )
        ]  # fmt: skip
        for result in _run_export(cases):
            t, layers = result["case"][:2]
            [(name, cid, limit)] = result["mosaic"]
            prefix = f"dsv41_l2_mk_segment_L{len(layers)}_t{t}_att_xpre"
            self.assertTrue(name.startswith(prefix), name)
            self.assertEqual((cid, limit), (21, result["limit_mib"]))
            self.assertLessEqual(limit, 62)
            self.assertEqual(result["misaligned"], [], result["case"])
            self.assertLessEqual(result["declared_mib"], 56)

    def test_engram_kv_gather_rebuilds_whole_rows_on_every_rank(self):
        """The program's gather of the TP8 split kv slices (ENGRAM_EXIT with
        SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT) is the replicated wkv's kv bit for bit
        on every rank; ranks out of order break it (positive control)."""
        for result in _run_export([6, 12], script=_GATHER):
            self.assertEqual(result["equal"], [True] * 8, result["rows"])
            self.assertFalse(result["reversed_equal"], result["rows"])

    def test_engram_exit_exports_the_8_13_call_at_6_and_12_rows(self):
        """ENGRAM_EXIT's serving form: 8-13 > 14 at the r4 knobs with layer 14's
        Engram (TP8 split kv slice): one Mosaic call (the _eg kernel, collective
        id 21), the gather as one XLA all-to-all and no partition-id (refused by
        the serving SPMD compile), the exit outputs, no lane slice Mosaic refuses."""
        knobs = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1,mk_combine1=1,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,"
            "mk_stage_par=1"
        )
        cases = [
            [t, [8, 9, 10, 11, 12, 13], "pallas_rmw_once", "l2_mk_segment", "attention",
             {"knobs": knobs, "exit_layer": 14, "exit_engram": [1e-6, 1e-6, 8]}]
            for t in (6, 12)
        ]  # fmt: skip
        for result in _run_export(cases):
            t = result["case"][0]
            name = f"dsv41_l2_mk_segment_L6_t{t}_att_xpre_gl_ap_nb_sp_eg"
            self.assertEqual(result["mosaic"], [[name, 21, result["mosaic"][0][2]]])
            self.assertEqual(result["all_to_all"], 1, result["case"])
            self.assertFalse(result["partition_id"], result["case"])
            self.assertEqual(result["misaligned"], [], result["case"])
            self.assertEqual(
                result["outs"][:7],
                _expected_outs(t, 0) + [[t, 1280, "bfloat16"], [t, 512, "bfloat16"]],
            )
            self.assertLessEqual(result["mosaic"][0][2], 62)

    def test_stage_par_keeps_the_vmem_headroom(self):
        """mk_stage_par's extra staging buffers must not take the kernel's 12 MiB
        VMEM headroom: with rec_bufs 12, gates_late and att_pipe they would at 24
        rows (build_call then refuses the call at boot), so there 2-7 > 8 keeps
        the 2-slot ring and its name has no _sp; at 12 rows it engages."""
        knobs = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1,mk_combine1=1,mk_gates_late=3,mk_att_pipe=1,mk_stage_par=1"
        )
        cases = [
            [t, [2, 3, 4, 5, 6, 7], "pallas_rmw_once", "l2_mk_segment", "attention",
             {"knobs": knobs, "exit_layer": 8}]
            for t in (12, 24)
        ]  # fmt: skip
        for result in _run_export(cases):
            t = result["case"][0]
            name = f"dsv41_l2_mk_segment_L6_t{t}_att_xpre_gl_ap" + (
                "_sp" if t == 12 else ""
            )
            self.assertEqual(result["mosaic"], [[name, 21, result["mosaic"][0][2]]])
            self.assertEqual(result["misaligned"], [], result["case"])
            self.assertLessEqual(result["mosaic"][0][2], 62)

    def test_pallas_rmw_writer_exports_with_the_split_forms(self):
        """WRITER=pallas_rmw: the split calls 2-7 > 8 (6 rows) and 8-13 with its
        exit refused (12 rows), and 20-23 > 24 at 12 rows, lower for TPU with
        two Mosaic calls (the segment kernel, then one local writer that aliases
        only the pools and needs no collective) and the pools donated."""
        knobs5 = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1"
        )
        cases = [
            [6, [2, 3, 4, 5, 6, 7], "pallas_rmw", "l2_mk_segment", "attention",
             {"knobs": knobs5, "exit_layer": 8}],
            [12, [8, 9, 10, 11, 12, 13], "pallas_rmw", "l2_mk_segment", "attention",
             {"knobs": knobs5}],
            [12, [20, 21, 22, 23], "pallas_rmw", "l2_mk_segment", "attention",
             {"kinds": [1] * 4, "knobs": _KNOBS_3, "exit_layer": 24}],
        ]  # fmt: skip
        for result in _run_export(cases):
            t, layers, _, _, _, extra = result["case"]
            n = len(layers)
            self.assertEqual(result["donated"], n, result["case"])
            exit_pre = extra.get("exit_layer") is not None
            name = f"dsv41_l2_mk_segment_L{n}_t{t}_att" + ("_xpre" if exit_pre else "")
            self.assertEqual(
                [m[:2] for m in result["mosaic"]],
                [[name, 21], [f"dsv41_l2_mk_swa_rmw_writer_L{n}_t{t}", None]],
                result["case"],
            )
            self.assertEqual(result["misaligned"], [], result["case"])

    def test_deferred_writer_exports_the_calls_and_one_flush(self):
        """WRITER=pallas_rmw_once: the split call 2-7 > 8 lowers for TPU with the
        segment kernel alone, nothing donated, its rows [6, 6, 512] the last
        output; the flush of the c4 stack (6/6/6/4/4/4/4/4) at rows 6 and 24 is
        one Mosaic writer that donates the 38 pools and returns them."""
        knobs5 = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1"
        )
        blocks = [6, 6, 6, 4, 4, 4, 4, 4]
        cases = [
            [6, [2, 3, 4, 5, 6, 7], "pallas_rmw_once", "l2_mk_segment", "attention",
             {"knobs": knobs5, "exit_layer": 8}],
            ["flush", 6, blocks],
            ["flush", 24, blocks],
        ]  # fmt: skip
        call, *flushes = _run_export(cases)
        self.assertEqual(call["donated"], 0)
        self.assertEqual(
            [m[:2] for m in call["mosaic"]],
            [["dsv41_l2_mk_segment_L6_t6_att_xpre", 21]],
        )
        self.assertEqual(call["outs"][-1], [6, 6, 512, "bfloat16"])
        self.assertEqual(len(call["outs"]), 5 + 2 + 1)
        for result in flushes:
            _, t, _ = result["case"]
            pages = 1 + (t // 6) * ((t + 128 + 63) // 64 + 1)
            self.assertEqual(result["donated"], 38, result["case"])
            self.assertEqual(result["donate"], list(range(9, 47)))
            self.assertEqual(result["outs"], [[pages, 64, 512, "bfloat16"]] * 38)
            self.assertEqual(
                [m[:2] for m in result["mosaic"]],
                [[f"dsv41_l2_mk_swa_stack_writer_L38_b8_t{t}", None]],
            )
            self.assertEqual(result["misaligned"], [], result["case"])

    def test_unfused_moe_reads_the_stack_in_place_for_tpu(self):
        """A stacked layer's unfused MoE (prefill, non-engaged verifies) exports
        for TPU on the serving (rank 8, ep 1) mesh: the expert loop at rows
        6/12/24 and the push op at 256 take the whole stack and the layer's
        base, and nothing but the shard_map, the Mosaic calls and the scale
        tables' per-expert view (a bitcast reshape) touches it: no slice,
        gather or copy of the layer's rows."""
        results = _run_export([6, 12, 24, 256], script=_EXPORT_STACKED_MOE)
        for result in results:
            rows = result["rows"]
            self.assertEqual(result["outs"], [[rows, 5120]])
            loop = rows <= 64
            if loop:
                name = f"dsv41_local_expert_loop_t{rows + -rows % 8}_g96_i1152_d3_stk"
                self.assertEqual(result["kernels"], [name])
            else:
                pushed = [
                    k for k in result["kernels"] if k.startswith("push_fused_moe")
                ]
                self.assertEqual(len(pushed), 1)
                self.assertTrue(pushed[0].endswith("_wo"), pushed)
            allowed = {
                "sdy.manual_computation",
                "stablehlo.custom_call@tpu_custom_call",
            }
            if loop:  # the _stk loop's tables pinned to HBM in one jit with it
                allowed.add("func.call@call_pinned")
            self.assertLessEqual(
                set(result["stack_ops"]), allowed | {"stablehlo.reshape"}
            )
            self.assertEqual("stablehlo.reshape" in result["stack_ops"], not loop)
            self.assertIn("stablehlo.custom_call@tpu_custom_call", result["stack_ops"])


# --------------------------------------------------------------------------- #
# The segment kernel vs the stub through the op, 8 interpreted CPU devices.
# --------------------------------------------------------------------------- #
# rel L2 bounds, segment kernel vs stub (the unfused chain), the real rows of a
# 3-layer segment. Not elementwise: every activation is requantized to FP8 per
# row (wq_b, wo_a, wo_b, shared expert, expert FFN), so one bf16 ulp flips FP8
# codes downstream (agent-tasks/reports/dsv41-mk-rung2.md, rung-2 NOTES §5-6):
# the unfused reference against ITSELF with one ulp on one input element moves
# y 3.4e-3 in one layer and that row's y / residual / kv 1.1e-1 / 6.3e-2 /
# 3.9e-2 after 3 layers; the kernel vs that reference at L = 3 measured y
# 8.2-9.9e-2, residual 4.0-5.4e-2, kv 2.9-3.7e-2, gates <= 2e-2, with 0.2-5% of
# elements outside the pack's elementwise 5e-2 after one layer and most of y
# after three. Measured here (segment 21-23, rows 6 / 12 / 12 with a padding
# request, both entries): y 9.3e-2..9.8e-2, residual 5.0e-2..5.8e-2, kv
# 2.1e-2..6.0e-2, pre / post / comb <= 1.9e-2. A wrong integration (the stacked
# tables in reverse layer order) gives y 1.35, residual 1.1, kv 0.94-1.1, gates
# 0.15-0.39. The bounds sit ~2x above the correct runs and 3-10x below that
# control.
NUMERICS_REL_L2 = {
    "y": 0.2,
    "residual": 0.12,
    "kv": 0.12,
    "pre": 0.05,
    "post": 0.05,
    "comb": 0.05,
    # INDEX=split's exit: 0.092-0.094 measured (A-661); the exit K-9 on another
    # layer's slab row gave 0.23, its gates 0.15-0.66.
    "exit_q_lora": 0.15,
    "exit_kv": 0.15,
}


class TestTrowOperands(CustomTestCase):
    def test_trow_calls_export_without_the_per_call_pads(self):
        """mk_trow_in: an index-led call (20-23 > 24, serving's c4 r4 knobs) at rows
        6 / 12 / 24 lowers for TPU as one Mosaic call named _tr, with three
        stablehlo.pad fewer than the knob off (q, kv and the record scales), and
        no lane slice Mosaic refuses."""
        knobs = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1,mk_combine1=1,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,"
            "mk_stage_par=1"
        )
        cases = [
            [t, [20, 21, 22, 23], "xla", "l2_mk_segment", "attention",
             {"kinds": [1] * 4, "knobs": knobs + trow, "exit_layer": 24}]
            for t in (6, 12, 24) for trow in ("", ",mk_trow_in=1")
        ]  # fmt: skip
        results = _run_export(cases)
        for off, on in zip(results[0::2], results[1::2]):
            t = on["case"][0]
            ((name, _, _),) = on["mosaic"]
            self.assertEqual(name, off["mosaic"][0][0] + "_tr", t)
            self.assertEqual(off["pads"] - on["pads"], 3, t)
            self.assertEqual(on["outs"], off["outs"], t)
            self.assertEqual(on["misaligned"], [], t)


_KNOBS_C4 = (
    "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
    "mk_dedup_vec=1,mk_combine1=1,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,"
    "mk_stage_par=1,mk_trow_in=1"
)


class TestReplicas(_Isolated):
    """SGLANG_TPU_DSV41_L2_MK_REPLICAS (l2_mk_replicas, kernel mk_replicas)."""

    def test_packaged_hot_set_maps_every_mk_layer_under_its_layout(self):
        """The c4 hot set names logical experts: under the c4 layout each maps to
        a local slot of its EP rank (the kernel's flexible slots); under another
        layout (here none: contiguous) the boot refuses it instead of replicating
        the wrong experts."""
        from sglang_tpu.models.deepseek_v41 import expert_layout, l2_mk_replicas

        path = str(expert_layout.PACKAGED_DIR / "dsv41_flash_ep4_c4_replicas_r4.json")
        layout = expert_layout._read(
            str(expert_layout.PACKAGED_DIR / "dsv41_flash_ep4_c4_covisit.json")
        )
        layers = list(range(2, 40))
        hot = l2_mk_replicas.load(path, layers, layout)
        self.assertEqual((hot.per_rank, hot.slots), (4, 16))
        raw = __import__("json").loads(Path(path).read_text())["layers"]
        for layer in layers:
            for h, slots in enumerate(hot.flex[layer]):
                self.assertEqual(
                    [layout[layer][h][s] for s in slots], raw[str(layer)][h]
                )
        table = l2_mk_replicas.flex_table(hot, (20, 21))
        self.assertEqual(table.shape, (2 * 4 * 4,))
        self.assertEqual(int(table[(1 * 4 + 3) * 4 + 2]), hot.flex[21][3][2])
        with self.assertRaisesRegex(ValueError, "not on EP rank"):
            l2_mk_replicas.load(path, layers, None)
        with self.assertRaisesRegex(ValueError, "no hot set for layer 1"):
            l2_mk_replicas.load(path, [1], layout)

    def test_replica_rows_hold_the_previous_ep_ranks_flexible_experts(self):
        """Rank 2h + c's replica slot k of call layer l holds EP rank h - 1's k-th
        flexible expert of that layer, its own moe-TP half c (ranks 2h - 2 + c),
        as the kernel's plan reads it; every table in its dtype (FP4 bytes, f32
        scales with their rows per expert)."""
        from sglang_tpu.models.deepseek_v41 import l2_mk_replicas as rep

        n_layers, n_local, per = 2, 6, 3
        flex = {
            10: ((5, 1, 0, 2), (3, 4, 0, 1), (1, 2, 3, 4), (0, 5, 4, 3)),
            11: ((0, 1, 2, 3), (2, 0, 5, 1), (4, 3, 2, 1), (5, 4, 3, 2)),
        }
        hot = rep.HotSet(4, flex, "test", "")
        g = torch.Generator().manual_seed(0)
        ranks = []
        for _ in range(8):
            w1 = torch.randint(
                0, 256, (n_layers * n_local, 4, 8), dtype=torch.uint8, generator=g
            )
            s1 = torch.randn(n_layers * n_local * per, 4, generator=g)
            ranks.append([w1.view(torch.float4_e2m1fn_x2), s1])
        own = [
            [
                rep.words(p)
                for p in rep.own_rows(tables, [flex[l][r // 2] for l in flex])
            ]
            for r, tables in enumerate(ranks)
        ]
        for me, tables in enumerate(ranks):
            asked = []

            def gather(words, src):
                asked.append(src)
                return own[src][len(asked) - 1]

            rows = rep.replica_rows(tables, (10, 11), hot, me, gather)
            w1, s1 = rep.as_tables(rows, tables)
            src = 2 * ((me // 2 - 1) % 4) + me % 2
            self.assertEqual(asked, [src, src])
            self.assertEqual(
                (w1.dtype, s1.dtype), (torch.float4_e2m1fn_x2, torch.float32)
            )
            for l, layer in enumerate((10, 11)):
                for k, slot in enumerate(flex[layer][(me // 2 - 1) % 4]):
                    e = l * n_local + slot
                    self.assertTrue(torch.equal(
                        w1[l * 4 + k].view(torch.uint8), ranks[src][0][e].view(torch.uint8)
                    ))  # fmt: skip
                    self.assertTrue(torch.equal(
                        s1[(l * 4 + k) * per : (l * 4 + k + 1) * per],
                        ranks[src][1][e * per : (e + 1) * per],
                    ))  # fmt: skip

    def test_flag_sets_mk_replicas_on_every_kernel_call_and_refuses_bad_plans(self):
        """Off by default and keyed. On: every l2_mk_segment call's knobs gain
        mk_replicas (the stub's stay empty) and each segment logs
        site=l2_mk_replicas; the boot refuses the stub, the knob in the knob
        strings (its operands come only with the flag) and a call without the
        vector dedup (the replica slots are its lanes)."""
        from sglang_tpu import compile_cache

        flag = tpu_envs.SGLANG_TPU_DSV41_L2_MK_REPLICAS
        self.assertEqual(flag.default, "")
        _, fields = compile_cache._scan_kernel_sources(
            compile_cache.kernel_source_roots()
        )
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)
        plan = l2.Plan(
            mode="segment", kernel=l2._KERNEL, writer="xla",
            segments=prog.index_segments(prog.plain_segments(40, INDEX_LAYERS), INDEX_LAYERS),
            allowed=None, loop_max_rows=64, topk=6, moe_tp=2,
            knobs=prog.parse_knobs(_KNOBS_C4), index="split", index_layers=INDEX_LAYERS,
        )  # fmt: skip
        units = [
            segment for segment in plan.segments if segment[0] >= 2
        ]  # 0-1 is never built
        with flag.override(""):
            self.assertIsNone(l2.replica_hot_set(plan, units))
        on = msgspec.structs.replace(plan, replicas=16)
        for unit in ((2, 3, 4, 5, 6, 7), (36, 37, 38, 39)):
            self.assertEqual(dict(l2._call_knobs(on, unit))["mk_replicas"], 16)
        self.assertNotIn("mk_replicas", dict(l2._call_knobs(plan, (2, 3))))
        self.assertEqual(
            l2._call_knobs(msgspec.structs.replace(on, kernel="stub"), (2, 3)), ()
        )
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            l2._log_replicas((2, 3, 4, 5, 6, 7), 12, 16)
        self.assertIn(
            "site=l2_mk_replicas segment=2-7 rows=12 used=True slots=16", logs.output[0]
        )
        with flag.override("dsv41_flash_ep4_c4_replicas_r4.json"):
            with (
                mock.patch(
                    "sglang_tpu.models.deepseek_v41.expert_layout.active_layout",
                    return_value=None,
                ),
                self.assertRaisesRegex(ValueError, "not on EP rank"),
            ):
                l2.replica_hot_set(plan, units)
            covisit = __import__(
                "sglang_tpu.models.deepseek_v41.expert_layout", fromlist=["_read"]
            )
            with mock.patch.object(
                covisit, "active_layout",
                return_value=covisit._read(str(covisit.PACKAGED_DIR / "dsv41_flash_ep4_c4_covisit.json")),
            ):  # fmt: skip
                hot = l2.replica_hot_set(plan, units)
            self.assertEqual((hot.slots, sorted(hot.flex)), (16, list(range(2, 40))))
            for bad, why in (
                (msgspec.structs.replace(plan, kernel="stub"), "not stub"),
                (msgspec.structs.replace(plan, knobs=prog.parse_knobs(_KNOBS_C4 + ",mk_replicas=16")),
                 "not the knob strings"),
                (msgspec.structs.replace(plan, knobs=prog.parse_knobs(_KNOBS_C4.replace("mk_dedup_vec=1", "mk_dedup_vec=0"))),
                 "needs mk_dedup_vec=1"),
            ):  # fmt: skip
                with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                    l2.replica_hot_set(bad, units)

    def test_replica_calls_export_for_tpu(self):
        """mk_replicas 16 on an index-led c4 call (20-23 > 24, rows 6 / 12 / 24)
        lowers for TPU as one Mosaic call named _rep16v taking the five replica
        operands, with the knob-off call's outputs and no lane slice Mosaic refuses;
        the probe lowers too (_rep16p)."""
        cases = [
            [t, [20, 21, 22, 23], "pallas_rmw_once", "l2_mk_segment", "attention",
             {"kinds": [1] * 4, "knobs": _KNOBS_C4 + rep, "exit_layer": 24}]
            for t in (6, 12, 24)
            for rep in ("", ",mk_replicas=16", ",mk_replicas=16,mk_rep_probe=1")
        ]  # fmt: skip
        results = _run_export(cases)
        for off, on, probe in zip(results[0::3], results[1::3], results[2::3]):
            t = on["case"][0]
            ((name, _, _),) = off["mosaic"]
            self.assertEqual([m[0] for m in on["mosaic"]], [name + "_rep16v"], t)
            self.assertEqual([m[0] for m in probe["mosaic"]], [name + "_rep16p"], t)
            for got in (on, probe):
                self.assertEqual(got["n_args"], off["n_args"] + 5, t)
                self.assertEqual(got["outs"], off["outs"], t)
                self.assertEqual(got["misaligned"], [], t)


_KNOBS_3 = (
    "mk_layer_loop=0,mk_rec_bufs=6,mk_combine1=1,mk_dedup_vec=1,"
    "mk_router_dots=1,mk_shared_after_dedup=1,mk_entry_prefetch=1,mk_k9_derep=1"
)
_NUMERICS = Path(__file__).resolve().with_name("dsv41_l2_mk_cpu_numerics.py")
# The helper peaks at ~9 GB host memory (8 ranks' weights, their device copies
# and interpret-mode memory): skip rather than get the suite OOM-killed.
_NUMERICS_MIN_RAM = 16 << 30


def _host_ram() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


@unittest.skipIf(
    _host_ram() < _NUMERICS_MIN_RAM, "needs >= 16 GiB host memory (peaks ~9 GiB)"
)
class TestSegmentNumerics(CustomTestCase):
    """Segment 21-23 through l2_verify_mk.forward_layer -> the op -> the
    program on 8 interpreted CPU devices (dsv41_l2_mk_cpu_numerics.py): the
    real segment kernel against the unfused-chain stub, each entered after the
    boundary's qa epilogue as c4 serves it, with the serving router weight,
    the load-time slab, stacked expert tables and n_live."""

    def _run(self, rows, runs, pad_requests=0, segment=(21, 22, 23), **extra) -> dict:
        root = Path(prog.__file__).resolve().parents[3]
        env = dict(os.environ, PYTHONPATH=f"{root / 'python'}{os.pathsep}{root}")
        args = dict(
            segment=list(segment), rows=rows, pad_requests=pad_requests, runs=runs,
            **extra,
        )  # fmt: skip
        proc = subprocess.run(
            [sys.executable, str(_NUMERICS), __import__("json").dumps(args)],
            capture_output=True, text=True, env=env, timeout=1800,
        )  # fmt: skip
        self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])
        report = __import__("json").loads(proc.stdout.split("RESULTS", 1)[1])
        (case,) = report.values()
        for name in case["rank_spread"]:
            # Replicated outputs are bit-identical on every rank; the writer
            # touched only this step's rows.
            self.assertEqual(case["rank_spread"][name], 0.0, name)
            self.assertEqual(case["pool_rest_changed"][name], 0.0, name)
        return case

    def test_engram_exit_matches_the_tp8_split_gate(self):
        """ENGRAM_EXIT at 12 rows (8-13 > 14, r4 knobs): the serving wiring (the
        hook's lookup and TP8 split wkv slice, the program's gather, the kernel's
        gate in the exit K-9) against serving's TP8 split gate on the same folded
        residual: identical on every rank, within the split gate's own tolerance
        vs the stock gate (1e-2 of the largest value). Measured: 1 of 245,760
        elements 1 bf16 ulp apart (the gate's f32 sums run in another order)."""
        root = Path(prog.__file__).resolve().parents[3]
        env = dict(os.environ, PYTHONPATH=f"{root / 'python'}{os.pathsep}{root}")
        knobs = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1,mk_combine1=1,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,"
            "mk_stage_par=1"
        )
        args = dict(
            engram_exit=True, segment=[8, 9, 10, 11, 12, 13], index="split", exit=14,
            rows=12, knobs=knobs,
        )  # fmt: skip
        proc = subprocess.run(
            [sys.executable, str(_NUMERICS), __import__("json").dumps(args)],
            capture_output=True, text=True, env=env, timeout=1800,
        )  # fmt: skip
        self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])
        r = __import__("json").loads(proc.stdout.split("RESULTS", 1)[1])
        (tag, exit_engram), *_ = r["statics"]
        self.assertTrue(tag.endswith("_pre14_eg8"), tag)
        self.assertEqual(exit_engram, [1e-6, 1e-6, 8])
        self.assertEqual(r["engram_done"], [[14, False]])  # set for the loop's skip
        self.assertEqual(r["rank_spread"], 0.0)
        self.assertGreater(r["moved"], r["of"] // 4)  # the gate moved the residual
        self.assertLessEqual(r["max_abs"], 1e-2 * r["scale"], r)
        self.assertLessEqual(r["max_ulp"], 1, r)

    def _assert_close(self, outputs, what, residual_entry=True, first=21):
        for key, stats in outputs.items():
            name = "kv" if key.startswith("kv") else key
            bound = NUMERICS_REL_L2["residual" if key.startswith("cap") else name]
            self.assertLess(stats["rel_l2"], bound, f"{what}: {key} {stats}")
        if residual_entry:
            # The first layer's kv is the boundary's, written as is by both
            # (the identity entry recomputes it in the kernel's K-9).
            self.assertEqual(outputs[f"kv{first}"]["max_abs"], 0.0, what)

    def test_rows_6_both_entries(self):
        case = self._run(
            6,
            [
                ["stub", "stub", "residual", None],
                ["kernel", "l2_mk_segment", "residual", None],
                # No qa results from the boundary: the identity seam, the
                # kernel recomputing the first K-9.
                ["kernel_identity", "l2_mk_segment", "pending_y", None],
            ],
        )
        self._assert_close(case["kernel"], "kernel")
        self._assert_close(
            case["kernel_identity"], "kernel, identity entry", residual_entry=False
        )

    def test_rows_12_and_the_tolerance_catches_a_wrong_integration(self):
        case = self._run(
            12,
            [
                ["stub", "stub", "residual", None],
                ["kernel", "l2_mk_segment", "residual", None],
                ["wrong_tables", "stub", "residual", "reversed"],
            ],
        )
        self._assert_close(case["kernel"], "kernel")
        for key, stats in case["wrong_tables"].items():
            if key != "kv21":
                bound = NUMERICS_REL_L2["kv" if key.startswith("kv") else key]
                self.assertGreater(stats["rel_l2"], 2 * bound, f"control: {key}")

    def test_rows_12_with_a_padding_request(self):
        """One real request in the 12-row bucket: n_live = 6, the padding
        request's rows route no expert and attend nothing."""
        case = self._run(
            12,
            [
                ["stub", "stub", "residual", None],
                ["kernel", "l2_mk_segment", "residual", None],
            ],
            pad_requests=1,
        )
        self._assert_close(case["kernel"], "kernel")

    def test_capture_segment_at_the_three_layer_knobs(self):
        """Segment 37-39 with DSpark capturing 37-39, the 3-layer serving knob
        set: the loop's reads of layers 38 and 39 (the kernel's capture through
        the stand-in) match the stub's stream mean of its K-9 residual within
        the residual's bound, and layer 37's read is the entering residual's."""
        case = self._run(
            6,
            [
                ["stub", "stub", "residual", None],
                ["kernel", "l2_mk_segment", "residual", None],
            ],
            segment=(37, 38, 39),
            captured=[37, 38, 39],
            knobs=_KNOBS_3,
        )
        self._assert_close(case["kernel"], "kernel", first=37)
        self.assertEqual(case["kernel"]["cap37"]["max_abs"], 0.0)

    def test_index_split_call_and_exit(self):
        """INDEX=split: a call led by its index layer, entered at that layer's
        attention with the q / kv its own path made, ending with the next index
        layer's K-9 seam + qa epilogue; the state handed to that layer (input,
        residual, gates, stashed q_lora / kv) matches the stub's boundary into it.
        20-23 > 24 at rows 6 with the 3-layer knobs (the exit's qy all-gather,
        mk_k9_derep), 14-19 > 20 at rows 12 with a padding request and the
        5-layer knobs (its plain K-9)."""
        runs = [
            ["stub", "stub", "attention", None],
            ["kernel", "l2_mk_segment", "attention", None],
        ]
        cases = (
            (6, 0, (20, 21, 22, 23), 24, _KNOBS_3),
            (12, 1, (14, 15, 16, 17, 18, 19), 20, "mk_layer_loop=0,mk_rec_bufs=12,"
             "mk_shared_after_dedup=1,mk_router_dots=1,mk_dedup_vec=1"),
        )  # fmt: skip
        for rows, pad, segment, exit_layer, knobs in cases:
            with self.subTest(segment=segment, rows=rows):
                case = self._run(
                    rows, runs, pad_requests=pad, segment=segment, index="split",
                    exit=exit_layer, knobs=knobs,
                )  # fmt: skip
                self._assert_close(case["kernel"], "kernel", first=segment[0])

    def test_wide_rows_match_the_stub(self):
        """The 6- and 8-request buckets (36 rows with a padding request, 48 rows):
        20-23 > 24 with the serving knobs, whose 12 record buffers become 3 here."""
        runs = [
            ["stub", "stub", "attention", None],
            ["kernel", "l2_mk_segment", "attention", None],
        ]
        for rows, pad in ((36, 1), (48, 0)):
            with self.subTest(rows=rows, pad=pad):
                case = self._run(
                    rows, runs, pad_requests=pad, segment=(20, 21, 22, 23), index="split",
                    exit=24, knobs=_KNOBS_C4,
                )  # fmt: skip
                self._assert_close(case["kernel"], "kernel", first=20)

    def test_trow_operands_are_bitwise(self):
        """SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS: index-led calls with mk_trow_in=1
        against the same calls without it (serving's c4 r4 knobs): every output and
        the written pool rows bit-identical, at 6 rows (20-23 > 24) and at 12 rows
        with a padding request (24-27 > 28)."""
        knobs = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1,mk_combine1=1,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,"
            "mk_stage_par=1"
        )
        runs = [
            ["kernel", "l2_mk_segment", "attention", None],
            ["trow", "l2_mk_segment", "attention", None, knobs + ",mk_trow_in=1"],
        ]
        for rows, pad, segment, exit_layer in ((6, 0, (20, 21, 22, 23), 24),
                                               (12, 1, (24, 25, 26, 27), 28)):  # fmt: skip
            with self.subTest(rows=rows, pad=pad):
                case = self._run(
                    rows, runs, pad_requests=pad, segment=segment, index="split",
                    exit=exit_layer, knobs=knobs, ref="kernel",
                )  # fmt: skip
                for name, diff in case["trow"].items():
                    self.assertEqual(diff["max_abs"], 0.0, name)

    def test_replicas_move_experts_within_the_kernels_tolerance(self):
        """SGLANG_TPU_DSV41_L2_MK_REPLICAS on an index-led c4 call (20-23 > 24,
        6 rows, serving's c4 knobs), replica operands built by build_replicas:
        where nothing moves (the default routing) every output is bit-identical
        to the knob off; with EP rank 0 holding 4 of a layer's 6 experts the plan
        moves 2 to rank 1, and the outputs differ only within the kernel's own
        tolerance (each moved term sits in another rank's bf16 partial), the
        first layer's kv untouched. The probe (plan computed, never taken) is
        bit-identical; replica tables from the wrong ring neighbour are not."""
        runs = [
            ["off", "l2_mk_segment", "attention", None],
            ["rep", "l2_mk_segment", "attention", None],
            [
                "probe",
                "l2_mk_segment",
                "attention",
                None,
                _KNOBS_C4 + ",mk_rep_probe=1",
            ],
        ]
        common = dict(
            segment=(20, 21, 22, 23), index="split", exit=24, knobs=_KNOBS_C4,
            local_experts=4, ref="off", replica_runs=["rep", "probe"],
        )  # fmt: skip
        balanced = self._run(6, runs, **common)
        for name in ("rep", "probe"):
            for key, diff in balanced[name].items():
                self.assertEqual(diff["max_abs"], 0.0, f"balanced {name} {key}")
        skew = self._run(6, runs, route="skew", **common)
        for key, diff in skew["probe"].items():
            self.assertEqual(diff["max_abs"], 0.0, f"skew probe {key}")
        self._assert_close(skew["rep"], "replicas", first=20)
        self.assertGreater(skew["rep"]["y"]["max_abs"], 0.0)  # experts moved
        wrong = self._run(6, runs[:2], route="skew", replica_shift=2, **common)
        self.assertGreater(wrong["rep"]["y"]["rel_l2"], 2 * NUMERICS_REL_L2["y"])


# --------------------------------------------------------------------------- #
# SGLANG_TPU_DSV41_L2_VERIFY_MK_L01: layers 0 + 1 as one call (l2_mk_l01).
# --------------------------------------------------------------------------- #
class TestL01(_Isolated):
    def test_flag_is_off_by_default_and_keyed(self):
        """Default off; read through envs in l2_verify_mk, so the compile cache keys
        it (F-0086); the plan carries it."""
        from sglang_tpu import compile_cache

        flag = tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_L01
        self.assertFalse(flag.default)
        _, fields = compile_cache._scan_kernel_sources(compile_cache.kernel_source_roots())
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)
        self.assertFalse(_plan().l01)

    def test_l01_stays_unfused_above_24_rows(self):
        """Layers 0 + 1 hold the Engram buffers too, so their call keeps the 24-row
        limit while the plain calls take 36 and 48 rows."""

        class _OnTpu(torch.Tensor):
            device = SimpleNamespace(type="tpu")

        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True)
        )
        plan = msgspec.structs.replace(_plan(), l01=True, max_rows=48)
        streams = torch.zeros(1, dtype=torch.bfloat16).expand(
            48, prog.MULT, prog.HIDDEN
        )
        state = mhc.HcState(streams.as_subclass(_OnTpu))
        for rows in (36, 48):
            self.assertIsNone(prog.rows_reason(rows, plan.loop_max_rows, plan.max_rows))
            self.assertEqual(
                l2._l01_reason(plan, None, state, forward_batch, rows), f"rows={rows}"
            )
        with mock.patch(
            "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            self.assertEqual(
                l2._l01_reason(plan, None, state, forward_batch, 24), "batch_invariant"
            )

    def test_static_tag_and_operands(self):
        """The L0 + L1 call's program is its own (tag _l01eg, V-534's knobs), with the
        four Engram operands after the layers' weights; a plain call's are unchanged."""
        common = dict(
            kinds=(0, 0), sm_scale=0.04, rms_eps=1e-6, hc_eps=1e-6, sinkhorn=20, norm_eps=1e-6,
            qa_eps=1e-6, logical_inter=1152, topk=6, routed_scale=1.5, moe_tp=2,
            kernel="l2_mk_segment", writer="pallas_rmw_once", enter="pending_y", stacked=True,
        )  # fmt: skip
        plain = prog.SegmentStatic(layers=(0, 1), **common)
        l01 = prog.SegmentStatic(layers=(0, 1), knobs=prog.L01_KNOBS, l01=(1e-6, 1e-6), **common)
        self.assertFalse(plain.tag.endswith("_l01eg"))
        self.assertTrue(l01.tag.endswith("_l01eg"))
        self.assertIn("_mk_l011_mk_l01_eg_at1_", l01.tag)
        self.assertEqual(dict(prog.L01_KNOBS)["mk_rec_bufs"], 1)
        names = prog.operand_names(2, "pending_y", False, False, False, True)
        weights = prog.weight_names(2, l01=True)
        self.assertEqual(weights[18:22], ("x.eg_rows", "x.eg_w", "x.eg_s", "x.eg_k"))
        self.assertEqual(weights[22:], ("slab",) + prog.EXPERT_TABLES)
        self.assertEqual(len(names), len(prog.operand_names(2, "pending_y")) + 4)
        with self.assertRaisesRegex(ValueError, "L0 \\+ L1 call"):
            prog.build_body(l01._replace(layers=(2, 3)))

    def test_wkv_layout_is_the_kernels_k_order(self):
        """Chunk c of the laid-out slice holds block c's 640 columns, row K' the
        wkv row 256 c' + 8 w + j of K' = 768 j + 32 c' + w (exact byte copies)."""
        from sglang_tpu.models.deepseek_v41 import l2_mk_l01

        order = l2_mk_l01.k_order()
        self.assertEqual(sorted(order.tolist()), list(range(6144)))
        self.assertEqual(int(order[768 * 3 + 32 * 5 + 7]), 256 * 5 + 8 * 7 + 3)
        raw = torch.randint(0, 255, (6144, 3200), dtype=torch.uint8)
        out = l2_mk_l01.wkv_layout(raw.view(torch.float8_e4m3fn)).view(torch.uint8)
        self.assertEqual(tuple(out.shape), (5 * 6144, 640))
        for c in (0, 4):
            self.assertTrue(torch.equal(out[c * 6144 : (c + 1) * 6144], raw[order, c * 640 : (c + 1) * 640]))

    def test_engagement_lines(self):
        """One line per rows bucket and reason, replayed for store hits; the
        after-warmup line lists each bucket."""
        l2._PLAN[:] = [msgspec.structs.replace(_plan(), l01=True)]
        with self.assertLogs(l2.logger, logging.INFO) as logs:
            l2._note_l01(6, None)
            l2._note_l01(6, None)
            l2._log_l01(24, "rows=24>expert_loop_max_rows=16")
            l2._check_l01()
        self.assertEqual(len(logs.output), 3)
        self.assertIn("site=l2_mk_l01 rows=6 used=True", logs.output[0])
        self.assertIn("site=l2_mk_l01 rows=24 used=False why=rows=24", logs.output[1])
        self.assertIn("site=l2_mk_l01 warm rows=6:used,24:rows=24", logs.output[2])

    def test_program_exports_the_l01_kernel_at_the_c4_buckets(self):
        """The L0 + L1 program for TPU at 6 / 12 / 24 rows: one Mosaic call, the
        segment kernel with mk_l01 (name _l01e1 for MXFP4, _l01fe1 for FP8), no
        misaligned lane slices, the shifted state and [2, T, 512] SWA rows out,
        nothing donated."""
        for l01_desc, suffix in (([1e-6, 1e-6], "_l01e1"), ([1e-6, 1e-6, "fp8"], "_l01fe1")):
            cases = [[t, [0, 1], "pallas_rmw_once", "l2_mk_segment", "pending_y",
                      {"kinds": [0, 0], "l01": l01_desc}] for t in (6, 12, 24)]  # fmt: skip
            for result in _run_export(cases):
                t = result["case"][0]
                self.assertEqual(result["donated"], 0)
                self.assertEqual(result["outs"][-1], [2, t, 512, "bfloat16"])
                [(name, cid, limit)] = result["mosaic"]
                self.assertTrue(name.startswith(f"dsv41_l2_mk_segment_L2_t{t}_") and name.endswith(suffix), name)
                self.assertEqual(cid, 21)
                self.assertLessEqual(limit, 62.0)
                self.assertEqual(result["misaligned"], [], result["case"])

    def test_fp8_engram_tag_k_order_and_reason(self):
        """FP8 Engram L01 uses mk_l01=2, tag _l01eg_fp8, 4-slab K' order, and passes engram_reason."""
        from types import SimpleNamespace
        from sglang_tpu.models.deepseek_v41 import l2_mk_l01

        common = dict(
            kinds=(0, 0), sm_scale=0.04, rms_eps=1e-6, hc_eps=1e-6, sinkhorn=20, norm_eps=1e-6,
            qa_eps=1e-6, logical_inter=1152, topk=6, routed_scale=1.5, moe_tp=2,
            kernel="l2_mk_segment", writer="pallas_rmw_once", enter="pending_y", stacked=True,
        )  # fmt: skip
        fp8 = prog.SegmentStatic(layers=(0, 1), knobs=prog.L01_KNOBS_FP8, l01=(1e-6, 1e-6, "fp8"), **common)
        self.assertTrue(fp8.tag.endswith("_l01eg_fp8"))
        self.assertIn("_mk_l012_mk_l01_eg_at1_", fp8.tag)
        self.assertEqual(prog.l01_knobs((1e-6, 1e-6, "fp8")), prog.L01_KNOBS_FP8)
        self.assertEqual(prog.l01_knobs((1e-6, 1e-6)), prog.L01_KNOBS)

        order = l2_mk_l01.k_order(False)
        self.assertEqual(sorted(order.tolist()), list(range(6144)))
        self.assertEqual(int(order[1536 * 3 + 64 * 5 + 7]), 256 * 5 + 4 * 7 + 3)
        raw = torch.randint(0, 255, (6144, 3200), dtype=torch.uint8)
        out = l2_mk_l01.wkv_layout(raw.view(torch.float8_e4m3fn), mxfp4=False).view(torch.uint8)
        self.assertEqual(tuple(out.shape), (5 * 6144, 640))
        for c in (0, 4):
            self.assertTrue(torch.equal(out[c * 6144 : (c + 1) * 6144], raw[order, c * 640 : (c + 1) * 640]))

        def _fake_engram(mxfp4=False, dim=256, has_hbm=True):
            return SimpleNamespace(
                wkv=SimpleNamespace(
                    split_weight=torch.zeros((6144, 3200), dtype=torch.float8_e4m3fn),
                    split_scale=torch.ones((3200,), dtype=torch.float32),
                ),
                q_weight=torch.ones((4, 5120), dtype=torch.float32),
                embed=SimpleNamespace(mxfp4=mxfp4, dim=dim, tpu_hbm_op=(object() if has_hbm else None)),
                image_token_id=None,
            )

        self.assertIsNone(l2_mk_l01.engram_reason(_fake_engram(mxfp4=False), False))
        self.assertIsNone(l2_mk_l01.engram_reason(_fake_engram(mxfp4=True), False))
        self.assertEqual(l2_mk_l01.engram_reason(_fake_engram(dim=128), False), "engram_dim=128")
        self.assertEqual(l2_mk_l01.engram_reason(_fake_engram(has_hbm=False), False), "engram_not_hbm")

    def test_l01_parity_flag_knobs_and_l2_exit_export(self):
        """L01_PARITY is default-off, keyed in compile_cache, drops dead dec2
        (mk_att_pipe=0) to keep stage_par=1 at r12, and exports with L2 _xpre
        within <= 62 MiB VMEM and zero misaligned lanes."""
        from sglang_tpu import compile_cache
        from sglang_tpu.envs import envs as tpu_envs

        flag = tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY
        self.assertFalse(flag.default)
        _, fields = compile_cache._scan_kernel_sources(compile_cache.kernel_source_roots())
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)
        self.assertFalse(_plan().l01_parity)

        knobs_fp8 = dict(prog.l01_knobs((1e-6, 1e-6, "fp8"), parity=True, trow=True))
        self.assertEqual(knobs_fp8["mk_l01"], 2)
        self.assertEqual(knobs_fp8["mk_att_pipe"], 0)
        for k in (
            "mk_slab_split", "mk_ar1_topo", "mk_c1_bf16", "mk_trow_out",
            "mk_drop_shw13t", "mk_hide_cmeta", "mk_hoist_cs", "mk_att_flat_u32",
            "mk_trow_in", "mk_stage_par",
        ):
            self.assertEqual(knobs_fp8[k], 1, k)

        weights = prog.weight_names(2, exit_pre=True, l01=True)
        self.assertEqual(weights[18:20], ("x.attn_mix", "x.qa_w"))
        self.assertEqual(weights[20:24], ("x.eg_rows", "x.eg_w", "x.eg_s", "x.eg_k"))
        self.assertEqual(weights[24:], ("slab",) + prog.EXPERT_TABLES)

        cases = [
            [
                t, [0, 1], "pallas_rmw_once", "l2_mk_segment", "pending_y",
                {"kinds": [0, 0], "l01": [1e-6, 1e-6, "fp8"], "exit_layer": 2,
                 "l01_parity": True, "l01_trow": True},
            ]
            for t in (6, 12)
        ]
        for result in _run_export(cases):
            t = result["case"][0]
            self.assertEqual(result["donated"], 0)
            [(name, cid, limit)] = result["mosaic"]
            self.assertIn("_xpre", name)
            self.assertIn("_sp", name)
            self.assertIn("_l01fe1", name)
            self.assertNotIn("_ap", name)
            self.assertEqual(cid, 21)
            self.assertLessEqual(limit, 62.0)
            self.assertEqual(result["misaligned"], [], result["case"])

    def test_fused_engram_exit_flag_operands_and_l8_13_export(self):
        """SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED is default-off, keyed
        in compile_cache, independent of ENGRAM_EXIT=0, and exports L8-13>14 with
        piece-streamed FP8 Engram decode + RS-hidden wkv GEMV + TP8 AG under 62 MiB."""
        from types import SimpleNamespace
        from sglang_tpu import compile_cache
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import l2_mk_l01

        flag = tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED
        self.assertFalse(flag.default)
        _, fields = compile_cache._scan_kernel_sources(compile_cache.kernel_source_roots())
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)
        self.assertFalse(_plan().engram_exit_fused)

        self.assertEqual(prog.exit_engram_mode(None), 0)
        self.assertEqual(prog.exit_engram_mode((1e-6, 1e-6, 8)), 0)
        self.assertEqual(prog.exit_engram_mode((1e-6, 1e-6, "mxfp4")), 1)
        self.assertEqual(prog.exit_engram_mode((1e-6, 1e-6, "fp8")), 2)

        weights = prog.weight_names(
            6, exit_pre=True, exit_engram=True, replicas=True, stack_96r=True, exit_engram_fused=True
        )
        self.assertEqual(weights[54:56], ("x.attn_mix", "x.qa_w"))
        self.assertEqual(weights[56:60], ("x.eg_rows", "x.eg_w", "x.eg_s", "x.eg_k"))
        self.assertEqual(weights[60:], ("slab",) + prog.EXPERT_TABLES + ("rflex",))

        host_engram = SimpleNamespace(
            wkv=SimpleNamespace(
                split_weight=torch.zeros((6144, 3200), dtype=torch.float8_e4m3fn),
                split_scale=torch.ones((3200,), dtype=torch.float32),
            ),
            q_weight=torch.ones((4, 5120), dtype=torch.float32),
            embed=SimpleNamespace(mxfp4=False, dim=256, tpu_hbm_op=None),
            image_token_id=None,
        )
        self.assertIsNone(l2_mk_l01.engram_reason(host_engram, False, require_hbm=False))

        knobs = (
            "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
            "mk_dedup_vec=1,mk_combine1=1,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,"
            "mk_stage_par=1,mk_trow_in=1,mk_slab_split=1,mk_att_entry_order=1,"
            "mk_ar1_topo=1,mk_c1_bf16=1,mk_trow_out=1,mk_drop_shw13t=1,mk_hide_cmeta=1,"
            "mk_hoist_cs=1,mk_att_vreg_opt=1,mk_att_flat_u32=1,mk_replicas=16,"
            "mk_att_stack_96r=1,mk_exit_engram=2"
        )
        cases = [
            [
                t, [8, 9, 10, 11, 12, 13], "pallas_rmw_once", "l2_mk_segment", "attention",
                {"kinds": [2] * 6, "exit_layer": 14, "exit_engram": [1e-6, 1e-6, "fp8"], "knobs": knobs},
            ]
            for t in (6, 12)
        ]
        for result in _run_export(cases):
            [(name, cid, limit)] = result["mosaic"]
            self.assertIn("_xpre", name)
            self.assertIn("_sp", name)
            self.assertIn("_s96", name)
            self.assertIn("_xegf", name)
            self.assertEqual(cid, 21)
            self.assertLessEqual(limit, 62.0)
            self.assertEqual(result["misaligned"], [], result["case"])


if __name__ == "__main__":
    unittest.main()
