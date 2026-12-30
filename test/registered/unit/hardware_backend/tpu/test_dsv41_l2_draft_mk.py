# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_L2_DRAFT_MK (l2_draft_mk, l2_draft_mk_program, kernels/l2_mk_draft):
- off by default with zero hooks registered and compile-cache keyed when on (F-0086);
- pure-Python VMEM/SMEM budgets <= 48 MiB up to bs=6 (T=30), <= 52 MiB at bs=8 (T=40);
- clean tpu7x AOT export at bs=1,2,4,6,8 with full DSv4.1-Flash shapes (vocab=129280,
  shard=16160, BF16 wo_a, 3 stages, pallas_rmw local writer), zero misaligned lane
  slices, zero partition_id, COLLECTIVE_ID=25, 3 donated SWA pools;
- 8-device CPU interpret numerics vs independent unfused DSpark oracle across
  bs=1,2,4,6,8, skewed routing + empty EP ranks (F-0236), padding requests, full
  16-chunk vocab=129280 overlay, and race detection (detect_races=True);
- serving hook load order, buffer prepare/refresh, engagement logging, and fail-fast
  warmup gate."""

import importlib
import json
import logging
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import trace_notes
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import l2_draft_mk as dmk
from sglang_tpu.models.deepseek_v41 import l2_draft_mk_program as prog
from sglang_tpu.models.deepseek_v41.kernels import l2_mk_draft as mk

register_cpu_ci(est_time=380, suite="base-a-test-cpu")

_GOOD_BOOT = dict(
    enabled=True,
    attn_tp=8,
    attn_dp=1,
    tp=8,
    pp=1,
    ep=4,
    local_expert_moe=True,
    fused_ep=False,
    tp8_layout=True,
    device_kind="TPU7x",
)


def _resolve(target: str):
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


class _Isolated(CustomTestCase):
    def setUp(self):
        for table in (dmk._PLAN, dmk._MODEL, dmk._STATIC):
            table.clear()
        dmk._LOGGED.clear()
        dmk._ENGAGED.clear()


# --------------------------------------------------------------------------- #
# 1. VMEM / SMEM budgets & Collective ID hygiene.
# --------------------------------------------------------------------------- #
class TestDraftMkBudgets(CustomTestCase):
    def test_vmem_and_smem_budgets(self):
        for head_dtype in mk.HEAD_DTYPES:
            for bs in prog.DRAFT_BATCH_SIZES:
                for sh13 in mk.SH13_FORMS:
                    b = mk.vmem_budget(
                        bs, swa_cols=4, sh13_cols=sh13, shard=16160, head_dtype=head_dtype
                    )
                    self.assertEqual(b["rows"], bs * 5)
                    self.assertLessEqual(
                        b["declared"],
                        (48 if bs <= 6 else 52) << 20,
                        f"head={head_dtype} bs={bs} sh13={sh13}: declared {b['declared'] / 2**20:.2f} MiB",
                    )
                    self.assertLessEqual(b["limit"], mk.VMEM_CAP)
                    self.assertLessEqual(b["smem"], 512 << 10)
                    # Markov overlay adds < 0.5 MiB dedicated scratch (w2, lm_w, base overlaid).
                    self.assertLess(b["markov_extra"], 512 << 10)
                    if head_dtype == "bf16":
                        self.assertNotIn("lm_scale", b["io"])

    def test_collective_id_is_fresh(self):
        from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment

        self.assertEqual(mk.COLLECTIVE_ID, 25)
        self.assertGreaterEqual(mk.COLLECTIVE_ID, 19)
        self.assertNotEqual(mk.COLLECTIVE_ID, l2_mk_segment.COLLECTIVE_ID)
        self.assertNotEqual(mk.COLLECTIVE_ID, 24)  # Rung-1 markov_walk


# --------------------------------------------------------------------------- #
# 2. Flags, compile-cache keying, hooks, load order, engagement gate & plumbing.
# --------------------------------------------------------------------------- #
class TestDraftMkFlagsAndHooks(_Isolated):
    def test_off_by_default_registers_no_hook(self):
        from sglang_tpu.models.deepseek_v41 import hooks

        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.get())
        self.assertEqual(dmk.hook_specs(), [])
        self.assertFalse(any(spec[1] is dmk.prepare for spec in hooks.hook_specs()))
        with tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.override(True):
            specs = dmk.hook_specs()
            targets = [s[0] for s in specs]
        self.assertIn(
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            targets,
        )
        self.assertIn(
            "sglang_tpu.graph_runner.tpu_graph_runner.TpuGraphRunner._finish_warmup",
            targets,
        )
        for target in dmk.REFRESH_TARGETS:
            self.assertIsNotNone(_resolve(target), target)

    def test_flags_are_in_compile_cache_key(self):
        from sglang_tpu import compile_cache

        for name in (
            "SGLANG_TPU_DSV41_L2_DRAFT_MK",
            "SGLANG_TPU_DSV41_L2_DRAFT_MK_WRITER",
            "SGLANG_TPU_DSV41_L2_DRAFT_MK_BF16_HEAD",
        ):
            self.assertTrue(hasattr(tpu_envs, name))
            self.assertNotIn(name, compile_cache._ENV_FIELDS_NOT_KEYED)

    def test_head_dtype_auto_selects_bf16_when_markov_fp8_off(self):
        with (
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(False),
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK_BF16_HEAD.override(False),
        ):
            self.assertEqual(dmk.head_dtype(), "bf16")
        with (
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK_BF16_HEAD.override(False),
        ):
            self.assertEqual(dmk.head_dtype(), "fp8")
        with (
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK_BF16_HEAD.override(True),
        ):
            self.assertEqual(dmk.head_dtype(), "bf16")

    def test_prepare_runs_last_after_weight_rewriting_hooks(self):
        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.models.deepseek_v41 import hooks

        target = "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights"

        def permute(result, *args):
            return result

        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.override(True),
            mock.patch.object(
                hooks,
                "local_expert_layout_hook_specs",
                return_value=[(target, permute, HookType.AFTER)],
            ),
        ):
            hooks_after = [spec[1] for spec in hooks.hook_specs() if spec[0] == target]
        self.assertIn(permute, hooks_after)
        self.assertIs(hooks_after[-1], dmk.prepare)

    def test_boot_and_bs_gates(self):
        self.assertIsNone(prog.boot_reason(**_GOOD_BOOT))
        for change, why in (
            (dict(enabled=False), "flag_off"),
            (dict(attn_tp=4), "attn_tp=4"),
            (dict(attn_dp=2), "attn_dp=2"),
            (dict(tp8_layout=False), "tp8_layout_off"),
            (dict(local_expert_moe=False), "local_expert_moe_off"),
            (dict(fused_ep=True), "local_expert_moe_off"),
            (dict(ep=8), "ep=8"),
            (dict(device_kind="TPU v6 lite"), "device=TPU v6 lite"),
        ):
            self.assertEqual(prog.boot_reason(**{**_GOOD_BOOT, **change}), why)
        for bs in prog.DRAFT_BATCH_SIZES:
            self.assertIsNone(prog.bs_reason(bs, 5))
        self.assertEqual(prog.bs_reason(16, 5), "bs=16")
        self.assertEqual(prog.bs_reason(1, 6), "width=6")

    def test_fail_loud_when_flag_on_and_unengaged_after_warmup(self):
        with tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.override(True):
            with self.assertRaisesRegex(RuntimeError, "prepare\\(\\) never built a plan"):
                dmk.check_engagement()
            dmk._PLAN.append(dmk.Plan(writer="pallas_rmw", moe_tp=2, n_stages=3))
            with self.assertRaisesRegex(RuntimeError, "no_draft_trace_reached"):
                dmk.check_engagement()
            dmk._note_engagement(1, 5, "no_fp8_lm_head")
            with self.assertRaisesRegex(RuntimeError, "bs=1 why=no_fp8_lm_head"):
                dmk.check_engagement()
            dmk._ENGAGED.clear()
            with trace_notes.collect() as notes:
                dmk._note_engagement(1, 5, None)
            self.assertEqual(len(notes), 1)
            dmk.check_engagement()
            # Replay into a fresh state succeeds too (shared compile path).
            dmk._ENGAGED.clear()
            trace_notes.replay(notes)
            dmk.check_engagement()

    def test_flag_off_dspark_forward_does_not_touch_draft_mk(self):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang_tpu.models.deepseek_v41 import dspark

        dummy_out = LogitsProcessorOutput(
            next_token_logits=None, hidden_states=torch.zeros((5, 5120))
        )
        original = mock.MagicMock(return_value=dummy_out)
        fb = SimpleNamespace(
            spec_info=SimpleNamespace(draft_token_num=5),
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        )
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.override(False),
            mock.patch.object(dmk, "try_draft_forward") as try_mk,
            mock.patch.object(
                dspark, "greedy_markov_drafts", return_value=torch.zeros((1, 5), dtype=torch.int32)
            ) as greedy,
        ):
            out = dspark.dspark_forward(
                original, SimpleNamespace(), torch.zeros((5,), dtype=torch.int32),
                torch.arange(5, dtype=torch.int32), fb,
            )
        try_mk.assert_not_called()
        original.assert_called_once()
        greedy.assert_called_once()
        self.assertEqual(tuple(out.next_draft_tokens.shape), (1, 5))

    def test_serving_prepare_refresh_and_forward_plumbing(self):
        """End-to-end mock serving plumbing: prepare (packs Stage 0 attn_mix,
        builds 4-row slab, pads sh_w13 to 640, stacks expert tables), refresh_buffers,
        dspark_forward + draft_verify_tokens.attach."""
        from sglang_tpu.models.deepseek_v41 import dspark, local_expert_moe as lem
        from sglang_tpu.models.deepseek_v41.attention_tp import SINK_ROW
        from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED
        from sglang_tpu.models.deepseek_v41.vocab_parallel_head import VocabParallelLMHead

        class _Norm(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
                self.variance_epsilon = 1e-6

        class _Radix(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scaling = 512**-0.5
                self.register_buffer(SINK_ROW, torch.zeros((1, 8), dtype=torch.float32))

        def make_stage(idx, freqs):
            s = SimpleNamespace()
            s.hc_cfg = SimpleNamespace(
                pre_from_prev=True, mult=4, hidden=5120, rms_eps=1e-6, eps=1e-6, sinkhorn_iters=20
            )
            s.input_layernorm = _Norm(5120)
            s.post_attention_layernorm = _Norm(5120)
            # Stages 1,2 have _PACKED on input_layernorm; Stage 0 does NOT (prepare packs it).
            if idx > 0:
                s.input_layernorm.register_buffer(
                    _PACKED, torch.zeros((20480, 128), dtype=torch.bfloat16)
                )
            s.post_attention_layernorm.register_buffer(
                _PACKED, torch.zeros((20480, 128), dtype=torch.bfloat16)
            )
            s.hc_attn_fn = torch.zeros((24, 20480), dtype=torch.float32)
            s.hc_ffn_fn = torch.zeros((24, 20480), dtype=torch.float32)
            s.hc_attn_scale = torch.full((3,), 0.5, dtype=torch.float32)
            s.hc_attn_base = torch.zeros((24,), dtype=torch.float32)
            s.hc_ffn_scale = torch.full((3,), 0.5, dtype=torch.float32)
            s.hc_ffn_base = torch.zeros((24,), dtype=torch.float32)
            s.norm = _Norm(5120)
            fp8 = torch.float8_e4m3fn
            s.self_attn = SimpleNamespace(
                layer_id=idx,
                compress_ratio=0,
                eps=1e-6,
                freqs_cis=freqs,
                attn=_Radix(),
                wq_a=SimpleNamespace(
                    weight=torch.zeros((5120, 1280), dtype=fp8),
                    weight_scale=torch.ones((1280, 1), dtype=torch.float32),
                ),
                wkv=SimpleNamespace(
                    weight=torch.zeros((5120, 512), dtype=fp8),
                    weight_scale=torch.ones((512, 1), dtype=torch.float32),
                ),
                q_norm=_Norm(1280),
                kv_norm=_Norm(512),
                wq_b=SimpleNamespace(
                    weight=torch.zeros((1280, 4096), dtype=fp8),
                    weight_scale=torch.ones((4096, 1), dtype=torch.float32),
                ),
                wo_a=SimpleNamespace(weight=torch.zeros((1024, 4096), dtype=torch.bfloat16)),
                wo_b=SimpleNamespace(
                    weight=torch.zeros((1024, 5120), dtype=fp8),
                    weight_scale=torch.ones((5120, 1), dtype=torch.float32),
                ),
            )
            exp = SimpleNamespace(
                _local_expert_w1=torch.zeros((2, 1, 1), dtype=torch.float4_e2m1fn_x2)
                if hasattr(torch, "float4_e2m1fn_x2")
                else torch.zeros((2, 1, 1), dtype=torch.uint8),
                _local_expert_w2=torch.zeros((2, 1, 1), dtype=torch.float4_e2m1fn_x2)
                if hasattr(torch, "float4_e2m1fn_x2")
                else torch.zeros((2, 1, 1), dtype=torch.uint8),
                _local_expert_w1_scale=torch.ones((2, 1), dtype=torch.float32),
                _local_expert_w2_scale=torch.ones((2, 1), dtype=torch.float32),
            )
            setattr(exp, lem.READY_ATTR, True)
            setattr(exp, lem._KEY_ATTR, (2, 1152))
            setattr(exp, lem.STACK_BASE, None)
            s.mlp = SimpleNamespace(
                routed_scaling_factor=1.5,
                gate=SimpleNamespace(
                    weight=torch.zeros((128, 5120), dtype=torch.bfloat16),
                    e_score_correction_bias=torch.zeros((128,), dtype=torch.float32),
                ),
                shared_experts=SimpleNamespace(
                    gate_up_proj=SimpleNamespace(
                        weight=torch.zeros((5120, 576), dtype=fp8),
                        weight_scale=torch.ones((576, 1), dtype=torch.float32),
                    ),
                    down_proj=SimpleNamespace(
                        weight=torch.zeros((288, 5120), dtype=fp8),
                        weight_scale=torch.ones((5120, 1), dtype=torch.float32),
                    ),
                ),
                experts=exp,
            )
            return s

        freqs = torch.zeros((64, 64), dtype=torch.float32)

        class DeepseekV4ForCausalLMDSpark(SimpleNamespace):
            pass

        head = SimpleNamespace(
            vocab_size=129280,
            markov_w1=SimpleNamespace(weight=torch.zeros((129280, 256), dtype=torch.bfloat16)),
            _tpu_markov_w2_slice=torch.zeros((16160, 256), dtype=torch.bfloat16),
            _tpu_markov_fewer=True,
        )
        lm_head = object.__new__(VocabParallelLMHead)
        lm_head.weight = torch.zeros((16160, 5120), dtype=torch.bfloat16)
        lm_head.head_op = object()
        lm_head.weight_fp8 = None
        lm_head.weight_fp8_scale = None
        model = DeepseekV4ForCausalLMDSpark(
            stages=[make_stage(i, freqs) for i in range(3)],
            gamma=5,
            sample_from_anchor=True,
            hc_pre_from_prev_sublayer=True,
            _use_fp32_lm_head=False,
            enable_confidence_head=False,
            markov_head=head,
            lm_head=lm_head,
            embed_tokens=lambda ids: torch.zeros((ids.shape[0], 5120), dtype=torch.bfloat16),
        )
        tpu = SimpleNamespace(type="tpu")
        parallel = SimpleNamespace(tp_size=8, moe_ep_size=4)
        fake_tables = [
            torch.zeros((6, 1, 1), dtype=torch.uint8),
            torch.zeros((6, 1, 1), dtype=torch.uint8),
            torch.ones((6, 1), dtype=torch.float32),
            torch.ones((6, 1), dtype=torch.float32),
        ]

        def fake_stack(exps):
            for i, e in enumerate(exps):
                for n, t in zip(lem.TABLES, fake_tables):
                    setattr(e, n, t)
                setattr(e, lem.STACK_BASE, torch.tensor([i * 2], dtype=torch.int32))
            return fake_tables

        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(False),
            mock.patch.object(dmk, "_boot_reason", return_value=None),
            mock.patch.object(dmk, "_rope_table", return_value=freqs),
            mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            mock.patch("sglang_tpu.twoshot_all_reduce._mesh_rank"),
            mock.patch("sglang_tpu.twoshot_all_reduce._ensure_rank_tensors"),
            mock.patch("sglang_tpu.models.deepseek_v41.attention_tp.bind_local_attn_sinks"),
            mock.patch.object(lem, "stack_layers", side_effect=fake_stack),
            mock.patch.object(lem, "stacked_together", return_value=True),
            self.assertLogs(dmk.logger, logging.INFO) as logs,
        ):
            dmk.prepare("r", model, tpu)
            self.assertEqual(dmk._PLAN[0].head_dtype, "bf16")
            self.assertEqual(dmk._STATIC[0].head_dtype, "bf16")
            self.assertIsNotNone(getattr(model.stages[0].input_layernorm, dmk._ATTN_MIX0_ATTR))
            self.assertEqual(tuple(getattr(model.stages[0], dmk._SLAB_ATTR).shape), (4, prog.SMALL_LANES))
            self.assertEqual(tuple(getattr(model.stages[0], dmk._SH13_ATTR).shape), (5120, 640))
            dmk.refresh_buffers()

            # Test try_draft_forward through dspark_forward (mocking the custom op).
            pools = [torch.zeros((4, 64, 512), dtype=torch.bfloat16) for _ in range(3)]
            new_pools = [torch.ones((4, 64, 512), dtype=torch.bfloat16) * (i + 1) for i in range(3)]
            fake_drafts = torch.tensor([[11, 22, 33, 44, 55]], dtype=torch.int32)
            md = SimpleNamespace(
                positions=torch.arange(5, dtype=torch.int32),
                query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
                swa_meta=torch.zeros((1, 6), dtype=torch.int32),
                swa_bounds=torch.tensor([[0, 5]], dtype=torch.int32),
                swa_write_records=torch.arange(64, 69, dtype=torch.int32),
                swa_window_plan=None,
            )
            backend = SimpleNamespace(
                get_or_create_metadata=lambda fb: md,
                _swa_metadata=lambda m: None,
                _attention_cos_sin=lambda tbl, m: torch.zeros((5, 2, 128), dtype=torch.float32),
                token_to_kv_pool=SimpleNamespace(get_swa_pages=lambda lid: pools[lid]),
            )
            fb = SimpleNamespace(
                spec_info=SimpleNamespace(draft_token_num=5),
                forward_mode=SimpleNamespace(is_target_verify=lambda: True, name="TARGET_VERIFY"),
            )
            seen_weights = []

            def fake_op(step, weights, p):
                seen_weights.append(weights)
                return [fake_drafts, *new_pools]

            with (
                mock.patch("sglang.srt.model_executor.forward_context.get_attn_backend", return_value=backend),
                mock.patch("sglang_tpu.twoshot_all_reduce._rank_tensor", return_value=torch.tensor([0], dtype=torch.int32)),
                mock.patch.object(lem, "_moe_row_bound", return_value=None),
                mock.patch.object(dmk, "_op", return_value=fake_op),
            ):
                orig = mock.MagicMock()
                out = dspark.dspark_forward(
                    orig, model, torch.tensor([7, 0, 0, 0, 0], dtype=torch.int32),
                    torch.arange(5, dtype=torch.int32), fb,
                )
                # bs=16 (c16 bucket) cleanly falls back without crashing.
                fallback_bs16 = dmk.try_draft_forward(
                    model, torch.zeros((80,), dtype=torch.int32),
                    torch.arange(80, dtype=torch.int32), fb,
                )
                self.assertIsNone(fallback_bs16)
                # Dropped BF16 slice is cleanly refused.
                lm_head.head_op = None
                self.assertEqual(
                    dmk._forward_reason(model, torch.zeros((5,), dtype=torch.int32), fb, None, 5, 1),
                    "bf16_lm_head_dropped",
                )
                lm_head.head_op = object()
            orig.assert_not_called()
            self.assertEqual(len(seen_weights), 1)
            self.assertEqual(len(seen_weights[0]), len(prog.weight_names(3, head_dtype="bf16")))
            self.assertIs(seen_weights[0][-3], lm_head.weight)
            self.assertTrue(torch.equal(out.next_draft_tokens.to(torch.int32), fake_drafts))
            for i in range(3):
                self.assertTrue(torch.equal(pools[i], new_pools[i]))
            dmk.check_engagement()
        self.assertTrue(any("site=l2_draft_mk used=True" in m and "head_dtype=bf16" in m for m in logs.output))


# --------------------------------------------------------------------------- #
# 3. TPU AOT Export (tpu7x Mosaic lowering at bs=1, 2, 4).
# --------------------------------------------------------------------------- #
_EXPORT_SCRIPT = textwrap.dedent(
    """
    import base64, importlib.util, json, os, re, sys, types
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8 --xla_allow_excess_precision=false"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    for name in ("sglang_tpu.moe", "sglang_tpu.moe.pallas", "sglang_tpu.moe.pallas.fused_moe_v2"):
        pkg = types.ModuleType(name)
        pkg.__path__ = list(importlib.util.find_spec(name).submodule_search_locations)
        sys.modules[name] = pkg
    from sglang_tpu import pallas_export as pe
    pe.get_pallas_tpu_device_kind = lambda: "TPU7x"
    from sglang_tpu.models.deepseek_v41 import l2_draft_mk_program as prog
    from sglang_tpu.models.deepseek_v41.kernels import l2_mk_draft as mk

    def mosaic_calls(text):
        out = []
        for m in re.finditer(r'backend_config = "((?:[^"\\\\]|\\\\.)*)"(?:, kernel_name = "([^"]*)")?', text):
            raw = re.sub(r'\\\\([0-9A-Fa-f]{2})', lambda h: chr(int(h.group(1), 16)), m.group(1))
            try:
                outer = json.loads(raw)
                cfg = outer["custom_call_config"]
            except (ValueError, KeyError, TypeError):
                continue
            vmem = [c.get("size") for c in outer.get("scoped_memory_configs", []) if c.get("memory_space") == 1]
            out.append([m.group(2), cfg.get("collective_id"), round(vmem[0] / 2**20, 2) if vmem else None])
        return out

    def misaligned_lane_slices(text):
        from jax._src.interpreters import mlir as jmlir
        from jax._src.lib import tpu
        from jaxlib.mlir import ir
        from jaxlib.mlir.passmanager import PassManager
        bad = []
        for m in re.finditer(r'backend_config = "((?:[^"\\\\]|\\\\.)*)"', text):
            raw = re.sub(r'\\\\([0-9A-Fa-f]{2})', lambda h: chr(int(h.group(1), 16)), m.group(1))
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
                    base = op.operands[len(src.shape)].owner
                    start = (ir.IntegerAttr(base.attributes["value"]).value
                             if not isinstance(base, ir.Block) and base.name == "arith.constant" else None)
                    if size % 128 and size != full and (start is None or start + size != full):
                        bad.append([str(src), str(dst), start])
        return sorted(set(map(tuple, bad)))

    mesh = Mesh(np.array(jax.devices()[:8]), ("model",))
    BF, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
    FP8, FP4 = jnp.float8_e4m3fn, jnp.float4_e2m1fn
    BIG = {
        "attn_mix": ((20480, 128), BF), "wq_a": ((5120, 1280), FP8), "wkv": ((5120, 512), FP8),
        "wq_b": ((1280, 4096), FP8), "wo_a": ((1024, 4096), BF), "wo_b": ((1024, 5120), FP8),
        "ffn_mix": ((20480, 128), BF), "gate_w": ((128, 5120), BF),
        "sh_w13": ((5120, 640), FP8), "sh_w2": ((288, 5120), FP8),
    }
    TABLES = {
        "w1": ((96, 5120, 3072), FP4), "w2": ((96, 1536, 5120), FP4),
        "s1": ((96 * 16, 3072), F32), "s2": ((96 * 8, 5120), F32),
    }
    HEAD_FP8 = {
        "lm_w": ((16160, 5120), FP8), "lm_scale": ((16160,), F32),
        "mk_w2": ((16160, 256), BF), "mk_w1_full": ((129280, 256), BF),
    }
    HEAD_BF16 = {
        "lm_w": ((16160, 5120), BF),
        "mk_w2": ((16160, 256), BF), "mk_w1_full": ((129280, 256), BF),
    }
    results = []
    for item in json.loads(sys.argv[1]):
        bs, writer = item[0], item[1]
        head_dtype = item[2] if len(item) > 2 else "fp8"
        HEAD = HEAD_BF16 if head_dtype == "bf16" else HEAD_FP8
        t = bs * 5
        cols = (t + 128 + 63) // 64 + 1
        pages = 1 + bs * cols
        step = {
            "rank": ((1,), I32), "embeds": ((t, 5120), BF), "prev": ((bs,), I32),
            "positions": ((t,), I32), "rope_table": ((16896, 128), F32),
            "inv_rope": ((t, 2, 128), F32), "starts": ((bs + 1,), I32),
            "swa_meta": ((bs, 2 + cols), I32), "swa_bounds": ((bs, 2), I32),
            "swa_records": ((t,), I32), "n_live": ((1,), I32),
            "slab": ((4, prog.SMALL_LANES), F32),
        }
        static = prog.DraftStatic(
            n_stages=3, sm_scale=512**-0.5, routed_scale=1.5, rms_eps=1e-6, hc_eps=1e-6,
            sinkhorn=20, norm_eps=1e-6, qa_eps=1e-6, final_norm_eps=1e-6, writer=writer,
            head_dtype=head_dtype,
        )
        avals = []
        for name in prog.operand_names(3, head_dtype=head_dtype):
            if name.endswith(".swa"):
                shape, dt = (pages, 64, 512), BF
            elif "." in name:
                shape, dt = BIG[name.split(".", 1)[1]]
            elif name in TABLES:
                shape, dt = TABLES[name]
            elif name in HEAD:
                shape, dt = HEAD[name]
            else:
                shape, dt = step[name]
            avals.append(jax.ShapeDtypeStruct((8 * shape[0],) + shape[1:], dt, sharding=NamedSharding(mesh, P("model"))))
        jit_fn, n_args, donate, _ = prog.build_program(static, mesh)
        with pe.tpu_info_for_cpu_export(), jax._src.config.export_ignore_forward_compatibility(True):
            exported = jax.export.export(jit_fn, platforms=["tpu"])(*avals)
        text = exported.mlir_module()
        main = re.search(r"func.func public @main\\((.*?)\\) ->", text, re.S).group(1)
        budget = mk.vmem_budget(bs, swa_cols=cols, shard=16160, head_dtype=head_dtype)
        results.append(dict(
            bs=bs, rows=t, writer=writer, head_dtype=head_dtype, n_args=n_args,
            donated=main.count("jax.buffer_donor") + main.count("tf.aliasing_output"),
            outs=[[a.shape[0] // 8, *a.shape[1:], str(a.dtype)] for a in exported.out_avals],
            mosaic=mosaic_calls(text),
            partition_id="partition_id" in text,
            misaligned=misaligned_lane_slices(text),
            declared_mib=round(budget["declared"] / 2**20, 2),
            limit_mib=round(budget["limit"] / 2**20, 2),
        ))
    print("RESULTS" + json.dumps(results))
    """
)


# --------------------------------------------------------------------------- #
# 4. 8-Device CPU Interpret Numerics vs Independent Unfused DSpark Oracle.
# --------------------------------------------------------------------------- #
_NUMERICS_SCRIPT = textwrap.dedent(
    """
    import importlib.util, json, math, os, sys, types
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8 --xla_allow_excess_precision=false"
    import jax, jax.numpy as jnp, ml_dtypes, numpy as np
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    for name in ("sglang_tpu.moe", "sglang_tpu.moe.pallas", "sglang_tpu.moe.pallas.fused_moe_v2"):
        pkg = types.ModuleType(name)
        pkg.__path__ = list(importlib.util.find_spec(name).submodule_search_locations)
        sys.modules[name] = pkg
    from sglang_tpu import pallas_export as pe
    pe.get_pallas_tpu_device_kind = lambda: "TPU7x"
    from sglang_tpu.dsv4.rope import cos_sin_rows, _cos_sin_lanes, _rotate_gptj
    from sglang_tpu.models.deepseek_v41 import l2_draft_mk_program as prog
    from sglang_tpu.models.deepseek_v41.kernels import l2_mk_draft as mk
    from sglang_tpu.models.deepseek_v41.kernels.l2_mk_writer import write_swa_rows
    from sglang_tpu.models.deepseek_v41.ops.csa2 import _inverse_rope
    from sglang_tpu.moe.pallas.fused_moe_v2.host import PACK4, fp4_scale_rows
    from sglang_tpu.moe.pallas.fused_moe_v2.kernel import rowquant_fp8, silu_and_mul_with_clamp

    W, HID, MULT = 8, 5120, 4
    BF, FP8, FP4 = ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn, ml_dtypes.float4_e2m1fn
    MESH = Mesh(np.array(jax.devices()[:W]), ("model",))

    def normal(rng, shape, std, dtype):
        return (rng.standard_normal(shape, dtype=np.float32) * std).astype(dtype)

    def pack_mix(fn):
        def trunc(v):
            return (v.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
        hi = trunc(fn)
        mid = trunc((fn - hi).astype(np.float32))
        lo = (fn - hi - mid).astype(np.float32)
        parts = np.concatenate([hi, mid, lo]).astype(BF)
        out = np.zeros((fn.shape[1], 128), BF)
        out[:, :parts.shape[0]] = parts.T
        return out

    def u32_bitcast(a):
        return np.asarray(jax.jit(lambda v: pltpu.bitcast(v, jnp.uint32))(jnp.asarray(a)))

    # ---- Independent Unfused DSpark Reference Oracle (pure JAX, 8 ranks) ----
    def ref_rms_norm(x, w, eps):
        xf = x.astype(jnp.float32)
        inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
        return (xf * inv * w.astype(jnp.float32)).astype(jnp.bfloat16)

    def ref_mix_stats(res_flat, fn_f32, scale, base, rms_eps, hc_eps, sinkhorn):
        xf = res_flat.astype(jnp.float32)
        inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + rms_eps)
        mixed = (xf @ fn_f32.T) * inv  # [T, 24]
        pre = jax.nn.sigmoid(mixed[:, :4] * scale[0] + base[:4]) + hc_eps
        post = jax.nn.sigmoid(mixed[:, 4:8] * scale[1] + base[4:8]) * 2.0
        comb_logits = (mixed[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4)
        comb = jax.nn.softmax(comb_logits, axis=2) + hc_eps
        comb = comb / (jnp.sum(comb, axis=1, keepdims=True) + hc_eps)
        for _ in range(sinkhorn - 1):
            comb = comb / (jnp.sum(comb, axis=2, keepdims=True) + hc_eps)
            comb = comb / (jnp.sum(comb, axis=1, keepdims=True) + hc_eps)
        return pre, post, comb

    def ref_hc_post(y, res, post, comb):
        # res: [T, 4, H], y: [T, H], post: [T, 4], comb: [T, 4, 4]
        rmix = jnp.einsum("tij,tih->tjh", comb, res.astype(jnp.float32))
        return (post[:, :, None] * y.astype(jnp.float32)[:, None, :] + rmix).astype(jnp.bfloat16)

    def ref_fp8_linear_kn(x, w_fp8, s_f32):
        xf = x.astype(jnp.float32)
        xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True) / 448.0, 1e-12)
        xq = (xf / xsc).astype(jnp.float8_e4m3fn).astype(jnp.float32)
        acc = jnp.dot(xq, w_fp8.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
        return (acc * xsc * s_f32.reshape(1, -1)).astype(jnp.bfloat16)

    def ref_rope_apply(x_bf16, cs_rows):
        tail = x_bf16[..., -128:].astype(jnp.float32)
        cos, sin = _cos_sin_lanes(cs_rows, rotary_dim=cs_rows.shape[-1], inverse=False)
        if x_bf16.ndim == 3:
            cos, sin = cos[:, None, :], sin[:, None, :]
        rot = (tail * cos + _rotate_gptj(tail) * sin).astype(jnp.bfloat16)
        return jnp.concatenate([x_bf16[..., :-128], rot], axis=-1)

    def ref_swa_non_causal(q, swa, starts, positions, sink, inv_rope, meta, bounds, sm_scale):
        f32, bf16 = jnp.float32, jnp.bfloat16
        t = q.shape[0]
        log2e = float(np.log2(np.e))
        hp = jax.lax.Precision.HIGHEST
        rows = []
        n_cols = meta.shape[1] - 2
        for b in range(t // 5):
            uniform = (starts[b] == 5 * b) & (starts[b + 1] == 5 * b + 5)
            left_raw, right_raw = bounds[b, 0], bounds[b, 1]
            anchor = (left_raw // 64) * 64
            left = jnp.maximum(left_raw, meta[b, 1])
            right = jnp.where(uniform, right_raw, left)
            pages = []
            for p in range(4):
                col = jnp.clip((anchor + 64 * p - meta[b, 0]) // 64, 0, n_cols - 1)
                pages.append(swa[jnp.clip(meta[b, 2 + col], 0, swa.shape[0] - 1)])
            win = jnp.concatenate(pages, axis=0)
            kpos = anchor + jnp.arange(256)
            win = jnp.where(((kpos >= left) & (kpos < right))[:, None], win, 0).astype(f32)
            for i in range(5):
                r = 5 * b + i
                qi = q[r].astype(f32)  # [8, 512]
                s = jnp.dot(qi, win.T, precision=hp)
                s = jnp.where(((kpos >= left) & (kpos < right))[None, :], s * (sm_scale * log2e), -jnp.inf)
                sk = sink.reshape(-1)[:, None].astype(f32) * log2e
                mx = jnp.maximum(sk, jnp.max(s, axis=1, keepdims=True))
                e = jnp.exp2(s - mx)
                den = jnp.exp2(sk - mx) + jnp.sum(e, axis=1, keepdims=True)
                ps = e.astype(bf16).astype(f32)
                o = jnp.dot(ps, win, precision=hp) * (1.0 / den)
                tail = o[:, 384:]
                rot = tail * inv_rope[r, 0][None, :] + tail[:, jnp.arange(128) ^ 1] * inv_rope[r, 1][None, :]
                o = jnp.concatenate([o[:, :384], rot], axis=1)
                rows.append(jnp.where(uniform & (r < starts[-1]), o, 0.0).astype(bf16))
        return jnp.stack(rows)

    def ref_expert_ffn(x_bf16, w1_fp4, w2_fp4, s1, s2):
        # Independent reference matching local_expert_moe / fused_moe_v2 (QB=512,
        # INTER_HALF=1152, rowquant_fp8, silu_and_mul_with_clamp).
        f32 = jnp.float32
        hp = jax.lax.Precision.HIGHEST
        xq, xsc = rowquant_fp8(x_bf16)
        xq_f = xq.astype(f32)
        gate = jnp.zeros((x_bf16.shape[0], 1152), f32)
        up = jnp.zeros((x_bf16.shape[0], 1152), f32)
        for b in range(10):
            xb = xq_f[:, b * 512 : (b + 1) * 512]
            wg = w1_fp4[b * 512 : (b + 1) * 512, :1152].astype(f32)
            wu = w1_fp4[b * 512 : (b + 1) * 512, 1536 : 1536 + 1152].astype(f32)
            gate = gate + jnp.dot(xb, wg, precision=hp) * s1[b, :1152][None, :]
            up = up + jnp.dot(xb, wu, precision=hp) * s1[b, 1536 : 1536 + 1152][None, :]
        mid = silu_and_mul_with_clamp(gate * xsc, up * xsc).astype(jnp.bfloat16)
        mq, msc = rowquant_fp8(mid)
        mq_f = mq.astype(f32)
        out = jnp.zeros((x_bf16.shape[0], 5120), f32)
        for b in range(3):
            lo, hi = b * 512, min((b + 1) * 512, 1152)
            mb = mq_f[:, lo:hi]
            w2b = w2_fp4[lo:hi, :].astype(f32)
            out = out + jnp.dot(mb, w2b, precision=hp) * s2[b, :][None, :]
        return out * msc

    def run_reference(data):
        # Runs full 8-rank DSpark reference on CPU.
        bs = data["bs"]
        t = bs * 5
        embeds = jnp.asarray(data["embeds"])
        positions = jnp.asarray(data["positions"])
        rope_table = jnp.asarray(data["rope_table"])
        cs_rows = cos_sin_rows(rope_table, positions).astype(jnp.float32)
        inv_rope = jnp.asarray(data["inv_rope"])
        starts = jnp.asarray(data["starts"])
        swa_meta = jnp.asarray(data["swa_meta"])
        swa_bounds = jnp.asarray(data["swa_bounds"])
        swa_records = jnp.asarray(data["swa_records"])
        n_live = int(data["n_live"][0])
        rbias = jnp.asarray(data["rbias"])
        sm_scale, routed_scale = 512**-0.5, 1.5
        rms_eps = hc_eps = norm_eps = qa_eps = 1e-6
        sinkhorn = 20

        res = jnp.repeat(embeds[:, None, :], MULT, axis=1)  # [T, 4, 5120]
        pre = None
        stats = None
        kvs_ref = []
        pools_ref = [jnp.asarray(data["swa_init"][li]) for li in range(3)]

        for li in range(3):
            st = data["stages_rep"][li]
            # mHC attention input
            if pre is None:
                x = ref_rms_norm(res[:, 0, :], jnp.asarray(st["attn_norm"]), norm_eps)
                stats = ref_mix_stats(
                    res.reshape(t, -1), jnp.asarray(st["attn_fn"]),
                    jnp.asarray(st["attn_scale"]), jnp.asarray(st["attn_base"]),
                    rms_eps, hc_eps, sinkhorn,
                )
            else:
                x = jnp.sum(pre[:, :, None] * res.astype(jnp.float32), axis=1).astype(jnp.bfloat16)
                x = ref_rms_norm(x, jnp.asarray(st["attn_norm"]), norm_eps)
                stats = ref_mix_stats(
                    res.reshape(t, -1), jnp.asarray(st["attn_fn"]),
                    jnp.asarray(st["attn_scale"]), jnp.asarray(st["attn_base"]),
                    rms_eps, hc_eps, sinkhorn,
                )
            # Separate wq_a & wkv
            ql = ref_rms_norm(ref_fp8_linear_kn(x, jnp.asarray(st["wq_a"]), jnp.asarray(st["wq_a_s"])),
                              jnp.asarray(st["q_norm"]), qa_eps)
            kv = ref_rms_norm(ref_fp8_linear_kn(x, jnp.asarray(st["wkv"]), jnp.asarray(st["wkv_s"])),
                              jnp.asarray(st["kv_norm"]), qa_eps)
            kv = ref_rope_apply(kv, cs_rows)
            kvs_ref.append(kv)
            pools_ref[li] = write_swa_rows(pools_ref[li], swa_records, kv)

            # TP8 attention + BF16 wo_a + FP8 wo_b + AR
            attn_sum = jnp.zeros((t, HID), jnp.float32)
            for r in range(W):
                sh = data["stages_rank"][li][r]
                q = ref_fp8_linear_kn(ql, jnp.asarray(sh["wq_b"]), jnp.asarray(sh["wq_b_s"])).reshape(t, 8, 512)
                q = ref_rope_apply(q, cs_rows)
                o = ref_swa_non_causal(q, pools_ref[li], starts, positions, jnp.asarray(sh["sink"]),
                                       inv_rope, swa_meta, swa_bounds, sm_scale)
                # BF16 wo_a: [T, 4096] @ [1024, 4096]^T
                oa = jnp.dot(o.reshape(t, 4096).astype(jnp.float32),
                             jnp.asarray(sh["wo_a"]).astype(jnp.float32).T,
                             precision=jax.lax.Precision.HIGHEST).astype(jnp.bfloat16)
                ob = ref_fp8_linear_kn(oa, jnp.asarray(sh["wo_b"]), jnp.asarray(sh["wo_b_s"]))
                attn_sum = attn_sum + ob.astype(jnp.float32)
            attn_out = attn_sum.astype(jnp.bfloat16)

            # K-10: attn -> ffn seam
            pre_a, post_a, comb_a = stats
            res = ref_hc_post(attn_out, res, post_a, comb_a)
            x_ffn = jnp.sum(pre_a[:, :, None] * res.astype(jnp.float32), axis=1).astype(jnp.bfloat16)
            x_ffn = ref_rms_norm(x_ffn, jnp.asarray(st["ffn_norm"]), norm_eps)
            pre, post_f, comb_f = ref_mix_stats(
                res.reshape(t, -1), jnp.asarray(st["ffn_fn"]),
                jnp.asarray(st["ffn_scale"]), jnp.asarray(st["ffn_base"]),
                rms_eps, hc_eps, sinkhorn,
            )

            # Router (128, top-3 sqrtsoftplus)
            logits = jnp.dot(x_ffn.astype(jnp.float32), jnp.asarray(st["gate_w"]).astype(jnp.float32).T,
                             precision=jax.lax.Precision.HIGHEST)
            scores = jnp.sqrt(jax.nn.softplus(logits))
            choice = scores + jnp.asarray(st["gate_bias"])[None, :] + rbias
            top_v, top_i = jax.lax.top_k(choice, 3)
            wsel = jnp.take_along_axis(scores, top_i, axis=-1)
            wsel = wsel / (jnp.sum(wsel, axis=-1, keepdims=True) + 1e-20) * routed_scale

            # EP4xTP2 local experts + TP8 shared expert + AR
            moe_sum = jnp.zeros((t, HID), jnp.float32)
            for r in range(W):
                sh = data["stages_rank"][li][r]
                # Shared expert
                gu = ref_fp8_linear_kn(x_ffn, jnp.asarray(sh["sh_w13"][:, :576]),
                                       jnp.asarray(sh["sh_s13"])).astype(jnp.float32)
                sh_mid = (jnp.minimum(jax.nn.silu(gu[:, :288]), 10.0) * jnp.clip(gu[:, 288:], -10.0, 10.0)).astype(jnp.bfloat16)
                sh_out = ref_fp8_linear_kn(sh_mid, jnp.asarray(sh["sh_w2"]), jnp.asarray(sh["sh_s2"]))
                # Routed experts on chip = r // 2
                chip = r // 2
                loc = top_i - chip * 32
                live_mask = (jnp.arange(t)[:, None] < n_live)
                ok = (loc >= 0) & (loc < 32) & live_mask
                acc = jnp.zeros((t, HID), jnp.float32)
                for e in range(data["e_local"]):
                    hit = ok & (loc == e)
                    if bool(jnp.any(hit)):
                        w_e = jnp.sum(jnp.where(hit, wsel, 0.0), axis=-1, keepdims=True)
                        ey = ref_expert_ffn(
                            x_ffn,
                            jnp.asarray(sh["exp_w1"][e]),
                            jnp.asarray(sh["exp_w2"][e]),
                            jnp.asarray(sh["exp_s1"][e]),
                            jnp.asarray(sh["exp_s2"][e]),
                        )
                        acc = acc + ey * w_e
                partial = (acc.astype(jnp.bfloat16).astype(jnp.float32) + sh_out.astype(jnp.float32)).astype(jnp.bfloat16)
                moe_sum = moe_sum + partial.astype(jnp.float32)
            y_moe = moe_sum.astype(jnp.bfloat16)
            res = ref_hc_post(y_moe, res, post_f, comb_f)

        # Final exit: mhc_combine + stages[-1].norm
        collapsed = jnp.sum(pre[:, :, None] * res.astype(jnp.float32), axis=1).astype(jnp.bfloat16)
        normed = ref_rms_norm(collapsed, jnp.asarray(data["final_norm"]), norm_eps)  # [T, 5120]

        # LM head (BF16 or FP8) + 5-step Markov walk across 8 ranks
        shard = data["shard"]
        vocab = W * shard
        head_dtype = data["head_dtype"]
        bases = []
        if head_dtype == "bf16":
            xf = normed.astype(jnp.float32)
            for r in range(W):
                lw = jnp.asarray(data["lm_w"][r]).astype(jnp.float32)
                b_r = jnp.dot(xf, lw.T, precision=jax.lax.Precision.HIGHEST).astype(jnp.bfloat16).astype(jnp.float32)
                bases.append(b_r.reshape(bs, 5, shard))
        else:
            xf = normed.astype(jnp.float32)
            xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True) / 448.0, 1e-12)
            xq = (xf / xsc).astype(jnp.float8_e4m3fn).astype(jnp.float32)
            for r in range(W):
                lw = jnp.asarray(data["lm_w"][r]).astype(jnp.float32)
                ls = jnp.asarray(data["lm_scale"][r])
                b_r = (jnp.dot(xq, lw.T, precision=jax.lax.Precision.HIGHEST) * xsc * ls[None, :]).astype(jnp.bfloat16).astype(jnp.float32)
                bases.append(b_r.reshape(bs, 5, shard))
        w1_full = jnp.asarray(data["mk_w1_full"])
        prev = jnp.asarray(data["prev"])
        drafts = []
        for s in range(5):
            valid = (prev >= 0) & (prev < vocab)
            lat = jnp.where(valid[:, None], jnp.take(w1_full, jnp.clip(prev, 0, vocab - 1), axis=0), 0.0)
            vals, ids = [], []
            for r in range(W):
                bias = jnp.dot(lat.astype(jnp.float32), jnp.asarray(data["mk_w2"][r]).astype(jnp.float32).T,
                               precision=jax.lax.Precision.HIGHEST).astype(jnp.bfloat16).astype(jnp.float32)
                sc = bases[r][:, s, :] + bias
                vals.append(jnp.max(sc, axis=-1))
                ids.append(jnp.argmax(sc, axis=-1).astype(jnp.int32) + r * shard)
            all_v = jnp.stack(vals, axis=0)
            all_i = jnp.stack(ids, axis=0)
            best = jnp.argmax(all_v, axis=0)
            prev = jnp.take_along_axis(all_i, best[None, :], axis=0)[0]
            drafts.append(prev)
        return dict(
            drafts=np.asarray(jnp.stack(drafts, axis=1)),
            kvs=np.asarray(jnp.stack(kvs_ref, axis=0)),
            pools=[np.asarray(p) for p in pools_ref],
            normed=np.asarray(normed),
        )

    def make_case_data(cfg):
        rng = np.random.default_rng(cfg["seed"])
        bs = cfg["bs"]
        t = bs * 5
        shard = cfg["shard"]
        vocab = W * shard
        e_local = cfg["e_local"]
        pad_reqs = cfg.get("pad_reqs", 0)
        live_reqs = bs - pad_reqs
        cols = (t + 128 + 63) // 64 + 1
        pages = 1 + bs * cols

        # Positions & SWA metadata
        positions = np.zeros((t,), np.int32)
        starts = np.zeros((bs + 1,), np.int32)
        swa_meta = np.zeros((bs, 2 + cols), np.int32)
        swa_bounds = np.zeros((bs, 2), np.int32)
        swa_records = np.full((t,), -1, np.int32)
        cur = 0
        for b in range(bs):
            starts[b] = cur
            if b < live_reqs:
                # Multi-page history + new block overlay; 8 requests stay inside the 256-row RoPE table.
                base_pos = 140 + b * 13
                positions[cur : cur + 5] = np.arange(base_pos, base_pos + 5, dtype=np.int32)
                left = max(base_pos - 128, 0)
                right = base_pos + 5
                swa_bounds[b] = [left, right]
                first_page = left // 64
                swa_meta[b, 0] = first_page * 64
                swa_meta[b, 1] = 0
                for c in range(cols):
                    swa_meta[b, 2 + c] = 1 + b * cols + c
                for i in range(5):
                    pos_i = base_pos + i
                    col = pos_i // 64 - first_page
                    phys_page = 1 + b * cols + col
                    swa_records[cur + i] = phys_page * 64 + (pos_i % 64)
                cur += 5
        starts[bs] = cur
        n_live = np.array([cur], np.int32)

        # RoPE table (plain [256, 64] f32)
        angles = rng.uniform(-math.pi, math.pi, size=(256, 32)).astype(np.float32)
        rope_table = np.concatenate([np.cos(angles), np.sin(angles)], axis=1)
        inv_rope = np.asarray(_inverse_rope(jnp.asarray(rope_table), jnp.asarray(positions)))

        embeds = normal(rng, (t, HID), 0.5, BF)
        prev = rng.integers(0, vocab, size=(bs,), dtype=np.int32)
        if cfg.get("oob_prev"):
            prev[-1] = -1  # test out-of-range anchor -> zero latent

        # Pin routing to local experts < e_local (and optionally all on EP rank 0 -> empty EP ranks 1,2,3!)
        rbias = np.zeros((t, 128), np.float32)
        s1_rows = fp4_scale_rows(HID, 512, padded=True)
        s2_rows = fp4_scale_rows(1536, 512, padded=True)

        stages_rep, stages_rank = [], []
        swa_init = [normal(rng, (pages, 64, 512), 0.25, BF) for _ in range(3)]
        for li in range(3):
            attn_fn = normal(rng, (24, 20480), 1.0 / math.sqrt(20480), np.float32)
            ffn_fn = normal(rng, (24, 20480), 1.0 / math.sqrt(20480), np.float32)
            bias = normal(rng, (128,), 0.01, np.float32)
            if cfg.get("route") == "empty_ranks" or (cfg.get("route") == "skew_last" and li == 2):
                # Pin ALL 3 experts onto EP rank 0 -> EP ranks 1, 2, 3 have n_u == 0! (F-0236)
                picks = [0, 1, 2]
            else:
                picks = [0, 32 + (li % e_local), 64 + ((li + 1) % e_local)]
            bias[picks] += np.array([1000.0, 900.0, 800.0], np.float32)
            rep = dict(
                attn_fn=attn_fn, attn_mix=pack_mix(attn_fn),
                attn_scale=np.full((3,), 0.5, np.float32), attn_base=normal(rng, (24,), 0.2, np.float32),
                attn_norm=(1.0 + normal(rng, (HID,), 0.1, np.float32)).astype(BF),
                wq_a=normal(rng, (HID, 1280), 0.8, FP8), wq_a_s=np.full((1280, 1), 1.0 / math.sqrt(HID), np.float32),
                wkv=normal(rng, (HID, 512), 0.8, FP8), wkv_s=np.full((512, 1), 1.0 / math.sqrt(HID), np.float32),
                q_norm=(1.0 + normal(rng, (1280,), 0.1, np.float32)).astype(BF),
                kv_norm=(1.0 + normal(rng, (512,), 0.1, np.float32)).astype(BF),
                ffn_fn=ffn_fn, ffn_mix=pack_mix(ffn_fn),
                ffn_scale=np.full((3,), 0.5, np.float32), ffn_base=normal(rng, (24,), 0.2, np.float32),
                ffn_norm=(1.0 + normal(rng, (HID,), 0.1, np.float32)).astype(BF),
                gate_w=normal(rng, (128, HID), 1.0 / math.sqrt(HID), BF), gate_bias=bias,
            )
            stages_rep.append(rep)
            # Share half-chip large weights to keep CPU memory modest, vary sinks & scales per rank.
            halves = []
            for h in range(2):
                sh13 = np.zeros((HID, 640), FP8)
                sh13[:, :576] = normal(rng, (HID, 576), 0.8, FP8)
                ew1 = normal(rng, (e_local, HID, 3072), 1.0, FP4)
                ew2 = normal(rng, (e_local, 1536, HID), 1.0, FP4)
                es1 = np.zeros((e_local, s1_rows, 3072), np.float32)
                es1[:, :10, :] = np.abs(rng.standard_normal((e_local, 10, 3072), np.float32)) * 0.01 + 0.02
                es2 = np.zeros((e_local, s2_rows, HID), np.float32)
                es2[:, :3, :] = np.abs(rng.standard_normal((e_local, 3, HID), np.float32)) * 0.01 + 0.02
                halves.append(dict(
                    wq_b=normal(rng, (1280, 4096), 0.8, FP8),
                    wq_b_s=np.full((4096, 1), 1.0 / math.sqrt(1280), np.float32),
                    wo_a=normal(rng, (1024, 4096), 1.0 / math.sqrt(4096), BF),
                    wo_b=normal(rng, (1024, HID), 0.8, FP8),
                    wo_b_s=np.full((HID, 1), 1.0 / math.sqrt(8192), np.float32),
                    sh_w13=sh13, sh_s13=np.full((576, 1), 1.0 / math.sqrt(HID), np.float32),
                    sh_w2=normal(rng, (288, HID), 0.8, FP8),
                    sh_s2=np.full((HID, 1), 1.0 / math.sqrt(2304), np.float32),
                    exp_w1=ew1, exp_w2=ew2, exp_s1=es1, exp_s2=es2,
                ))
            ranks = []
            for r in range(W):
                d_r = dict(halves[r % 2])
                d_r["sink"] = normal(rng, (1, 8), 0.5, np.float32)
                ranks.append(d_r)
            stages_rank.append(ranks)

        final_norm = (1.0 + normal(rng, (HID,), 0.1, np.float32)).astype(BF)
        # LM head + Markov tables: add a clear transition signal rotating across all
        # 8 ranks and alternating between low chunks (w1r[2]) and high/tail chunks
        # (mixb for shard=16160) so 1-ULP FP8 drift across 3 stages cannot flip
        # random Gaussian near-ties across 129,280 vocab entries while every step
        # exercises cross-rank remote-DMA exchange and both w2 VMEM overlays.
        head_dtype = cfg.get("head_dtype", "fp8")
        if head_dtype == "bf16":
            lm_w = [normal(rng, (shard, HID), 0.015, BF) for _ in range(W)]
            lm_scale = None
        else:
            lm_w = [normal(rng, (shard, HID), 0.6, FP8) for _ in range(W)]
            lm_scale = [np.full((shard,), 0.02, np.float32) for _ in range(W)]
        mk_w1_full = normal(rng, (vocab, 256), 0.3, BF)
        mk_w2 = [normal(rng, (shard, 256), 0.3, BF) for _ in range(W)]
        w1_f = mk_w1_full.astype(np.float32)
        for k in range(W):
            sl = slice(32 * k, 32 * (k + 1))
            w1_f[k::W, sl] += 0.6
            base_idx = (17 * k + 5) if (k % 2 == 0) else (shard - 24 - 17 * k)
            base_idx = max(0, min(shard - 8, base_idx))
            # Pick offset so global id = k * shard + idx advances (id % W) to (k + 1) % W.
            idx = base_idx + ((k + 1 - (k * shard + base_idx)) % W)
            w2_f = mk_w2[k].astype(np.float32)
            w2_f[idx, sl] += 1.5
            mk_w2[k] = w2_f.astype(BF)
        mk_w1_full = w1_f.astype(BF)

        return dict(
            bs=bs, shard=shard, vocab=vocab, e_local=e_local, head_dtype=head_dtype,
            embeds=embeds, prev=prev, positions=positions, rope_table=rope_table,
            inv_rope=inv_rope, starts=starts, swa_meta=swa_meta, swa_bounds=swa_bounds,
            swa_records=swa_records, n_live=n_live, rbias=rbias,
            swa_init=swa_init, stages_rep=stages_rep, stages_rank=stages_rank,
            final_norm=final_norm, lm_w=lm_w, lm_scale=lm_scale,
            mk_w2=mk_w2, mk_w1_full=mk_w1_full,
        )

    def run_mk(data, *, writer="pallas_rmw", detect_races=False):
        # Assemble stacked [8 * ...] operands with u32 bitcast views for interpret mode.
        sharding = NamedSharding(MESH, P("model"))

        def put_rep(arr):
            return jax.device_put(np.concatenate([arr] * W, axis=0), sharding)

        def put_per_rank(arrs):
            return jax.device_put(np.concatenate(arrs, axis=0), sharding)

        # Build slab per rank (sink differs per rank!)
        slabs = []
        for r in range(W):
            stage_dicts = []
            for li in range(3):
                rep, sh = data["stages_rep"][li], data["stages_rank"][li][r]
                stage_dicts.append({**rep, **sh})
            slabs.append(np.asarray(mk.small_slab(stage_dicts, data["final_norm"])))

        # Stack 3 stages' expert tables per rank as u32 views
        e_local = data["e_local"]
        w1_ranks, w2_ranks, s1_ranks, s2_ranks = [], [], [], []
        for r in range(W):
            w1_ranks.append(np.concatenate([u32_bitcast(data["stages_rank"][li][r]["exp_w1"]) for li in range(3)], axis=0))
            w2_ranks.append(np.concatenate([u32_bitcast(data["stages_rank"][li][r]["exp_w2"]) for li in range(3)], axis=0))
            s1_ranks.append(np.concatenate([data["stages_rank"][li][r]["exp_s1"].reshape(e_local * 16, 3072) for li in range(3)], axis=0))
            s2_ranks.append(np.concatenate([data["stages_rank"][li][r]["exp_s2"].reshape(e_local * 8, HID) for li in range(3)], axis=0))

        ops = {
            "rank": put_per_rank([np.array([r], np.int32) for r in range(W)]),
            "embeds": put_rep(data["embeds"]),
            "prev": put_rep(data["prev"]),
            "positions": put_rep(data["positions"]),
            "rope_table": put_rep(data["rope_table"]),
            "inv_rope": put_rep(data["inv_rope"]),
            "starts": put_rep(data["starts"]),
            "swa_meta": put_rep(data["swa_meta"]),
            "swa_bounds": put_rep(data["swa_bounds"]),
            "swa_records": put_rep(data["swa_records"]),
            "n_live": put_rep(data["n_live"]),
            "slab": put_per_rank(slabs),
            "w1": put_per_rank(w1_ranks),
            "w2": put_per_rank(w2_ranks),
            "s1": put_per_rank(s1_ranks),
            "s2": put_per_rank(s2_ranks),
            "lm_w": put_per_rank([u32_bitcast(data["lm_w"][r]) for r in range(W)]),
            "mk_w2": put_per_rank([u32_bitcast(data["mk_w2"][r]) for r in range(W)]),
            "mk_w1_full": put_rep(data["mk_w1_full"]),
        }
        head_dtype = data["head_dtype"]
        if head_dtype == "fp8":
            ops["lm_scale"] = put_per_rank(data["lm_scale"])
        for li in range(3):
            rep = data["stages_rep"][li]
            for name in ("attn_mix", "wq_a", "wkv", "ffn_mix", "gate_w"):
                ops[f"s{li}.{name}"] = put_rep(u32_bitcast(rep[name]))
            for name in ("wq_b", "wo_a", "wo_b", "sh_w13", "sh_w2"):
                ops[f"s{li}.{name}"] = put_per_rank([u32_bitcast(data["stages_rank"][li][r][name]) for r in range(W)])
            ops[f"s{li}.swa"] = put_rep(data["swa_init"][li])

        static = prog.DraftStatic(
            n_stages=3, sm_scale=512**-0.5, routed_scale=1.5, rms_eps=1e-6, hc_eps=1e-6,
            sinkhorn=20, norm_eps=1e-6, qa_eps=1e-6, final_norm_eps=1e-6, writer=writer,
            head_dtype=head_dtype,
        )
        jit_fn, _, _, _ = prog.build_program(static, MESH, interpret=True)
        xs = [ops[n] for n in prog.operand_names(3, head_dtype=head_dtype)]
        interp = (
            pltpu.InterpretParams(detect_races=True, dma_execution_mode="eager")
            if detect_races
            else pltpu.InterpretParams()
        )
        with pltpu.force_tpu_interpret_mode(interp):
            outs = jax.block_until_ready(jit_fn(*xs))
        drafts_all = np.asarray(outs[0]).reshape(W, data["bs"], 5)
        pools_all = [np.asarray(outs[1 + li]).reshape(W, *data["swa_init"][li].shape) for li in range(3)]
        return drafts_all, pools_all

    def rel_l2(a, b):
        a, b = a.astype(np.float64), b.astype(np.float64)
        den = np.linalg.norm(b)
        return float(np.linalg.norm(a - b) / (den if den > 0 else 1.0))

    results = []
    for cfg in json.loads(sys.argv[1]):
        data = make_case_data(cfg)
        ref = run_reference(data)
        drafts_all, pools_all = run_mk(
            data, writer=cfg.get("writer", "pallas_rmw"), detect_races=cfg.get("detect_races", False)
        )
        # Check rank agreement across all 8 ranks
        draft_rank_spread = int(np.max(np.abs(drafts_all - drafts_all[0:1])))
        pool_rank_spread = max(
            float(np.max(np.abs(p.astype(np.float32) - p[0:1].astype(np.float32))))
            for p in pools_all
        )
        live_reqs = cfg["bs"] - cfg.get("pad_reqs", 0)
        drafts_match = bool(np.array_equal(drafts_all[0, :live_reqs], ref["drafts"][:live_reqs]))
        # Per-stage SWA pool check (written rows vs ref, untouched rows bit-exact vs init)
        stage_kv_rel_l2 = []
        stage_kv_max_abs = []
        untouched_changed = False
        recs = data["swa_records"]
        valid_recs = [int(r) for r in recs if r >= 64]
        for li in range(3):
            p_mk = pools_all[li][0]
            p_ref = ref["pools"][li]
            p_init = data["swa_init"][li]
            flat_mk = p_mk.reshape(-1, 512)
            flat_ref = p_ref.reshape(-1, 512)
            flat_init = p_init.reshape(-1, 512)
            stage_kv_rel_l2.append(round(rel_l2(flat_mk[valid_recs], flat_ref[valid_recs]), 6))
            stage_kv_max_abs.append(round(float(np.max(np.abs(flat_mk[valid_recs].astype(np.float32) - flat_ref[valid_recs].astype(np.float32)))), 6))
            mask = np.ones((flat_init.shape[0],), dtype=bool)
            mask[valid_recs] = False
            if not np.array_equal(flat_mk[mask].view(np.uint16), flat_init[mask].view(np.uint16)):
                untouched_changed = True
        results.append(dict(
            name=cfg["name"], bs=cfg["bs"], shard=cfg["shard"],
            detect_races=cfg.get("detect_races", False),
            drafts_match=drafts_match,
            drafts_mk=drafts_all[0, :live_reqs].tolist(),
            drafts_ref=ref["drafts"][:live_reqs].tolist(),
            draft_rank_spread=draft_rank_spread,
            pool_rank_spread=pool_rank_spread,
            stage_kv_rel_l2=stage_kv_rel_l2,
            stage_kv_max_abs=stage_kv_max_abs,
            untouched_changed=untouched_changed,
        ))
    print("RESULTS" + json.dumps(results))
    """
)


def _run_subprocess(script: str, payload) -> list:
    proc = subprocess.run(
        [sys.executable, "-c", script, json.dumps(payload)],
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ),
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULTS"):
            return json.loads(line[len("RESULTS") :])
    raise AssertionError(f"no RESULTS line:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


class TestDraftMkTpuExport(CustomTestCase):
    def test_tpu7x_aot_export(self):
        cases = [
            [1, "pallas_rmw", "bf16"],
            [2, "pallas_rmw", "bf16"],
            [4, "pallas_rmw", "bf16"],
            [6, "pallas_rmw", "bf16"],
            [8, "pallas_rmw", "bf16"],
            [1, "pallas_rmw", "fp8"],
            [2, "pallas_rmw", "fp8"],
            [4, "pallas_rmw", "fp8"],
            [6, "pallas_rmw", "fp8"],
            [8, "pallas_rmw", "fp8"],
            [1, "xla", "bf16"],
        ]
        results = _run_subprocess(_EXPORT_SCRIPT, cases)
        for res in results:
            bs, t, writer, hd = res["bs"], res["rows"], res["writer"], res["head_dtype"]
            self.assertFalse(res["partition_id"], f"head={hd} bs={bs} lowered partition_id")
            self.assertEqual(res["misaligned"], [], f"head={hd} bs={bs} misaligned lane slices: {res['misaligned']}")
            self.assertEqual(res["donated"], 3, f"head={hd} bs={bs} expected 3 donated SWA pools")
            self.assertEqual(res["outs"][0], [bs, 5, "int32"])
            self.assertEqual(len(res["outs"]), 4)
            # Check Mosaic calls: remote-DMA draft MK has collective_id=25, local writer has None.
            cids = [m[1] for m in res["mosaic"]]
            self.assertIn(25, cids, f"head={hd} bs={bs} missing COLLECTIVE_ID=25 in {res['mosaic']}")
            if writer == "pallas_rmw":
                self.assertEqual(len(res["mosaic"]), 2, res["mosaic"])
                self.assertIn(None, cids, f"head={hd} bs={bs} local writer must not carry collective_id")
            self.assertLessEqual(res["declared_mib"], 48.0 if bs <= 6 else 52.0)
            self.assertLessEqual(res["limit_mib"], 62.0)


class TestDraftMkCpuNumerics(CustomTestCase):
    def test_8device_cpu_interpret_numerics_and_races(self):
        cases = [
            # BF16 head (default when MARKOV_FP8_HEAD=0):
            # Case 1: bs=1 (T=5), odd 512-row tail shard=3520 (7 BF16 chunks < 2*4), race detector ON!
            dict(name="bf16_bs1_tail_racecheck", bs=1, shard=3520, e_local=3, seed=111,
                 head_dtype="bf16", detect_races=True),
            # Case 2: bs=2 (T=10), empty EP ranks 1,2,3 (F-0236), 1 padding request, OOB anchor
            dict(name="bf16_bs2_empty_ranks_pad", bs=2, shard=2048, e_local=3, seed=212,
                 head_dtype="bf16", route="empty_ranks", pad_reqs=1, oob_prev=True),
            # Case 3: bs=4 (T=20), 4-request SWA double-buffer, skewed last stage
            dict(name="bf16_bs4_multi_req_skew", bs=4, shard=2048, e_local=3, seed=313,
                 head_dtype="bf16", route="skew_last"),
            # bs=6 / bs=8 (T=30 / 40): the widest draft buckets, all requests live and with padding
            dict(name="bf16_bs6_empty_ranks_pad", bs=6, shard=2048, e_local=3, seed=626,
                 head_dtype="bf16", route="empty_ranks", pad_reqs=1, oob_prev=True),
            dict(name="bf16_bs8", bs=8, shard=2048, e_local=3, seed=818, head_dtype="bf16"),
            # Case 4: bs=1 (T=5), FULL production vocab=129280 (shard=16160 -> 32 BF16 LM chunks)!
            dict(name="bf16_bs1_full_vocab_129280", bs=1, shard=16160, e_local=3, seed=414,
                 head_dtype="bf16"),
            # Legacy FP8 head parity:
            dict(name="fp8_bs1_tail_racecheck", bs=1, shard=3520, e_local=3, seed=101,
                 head_dtype="fp8", detect_races=True),
            dict(name="fp8_bs2_empty_ranks_pad", bs=2, shard=2048, e_local=3, seed=202,
                 head_dtype="fp8", route="empty_ranks", pad_reqs=1, oob_prev=True),
        ]
        results = _run_subprocess(_NUMERICS_SCRIPT, cases)
        # Per-stage rel L2 bounds (see test_dsv41_l2_verify_mk.py:3500-3518):
        # Stage 0 kv runs before any multi-rank FP8 chain (bit-exact ~0.0);
        # Stages 1 and 2 follow 5 and 10 chained row-wise FP8 quantizations
        # (wq_b, wo_b, shared expert, expert FFN x2, wkv) where 1 bf16 ULP flips
        # FP8 codes (~2-6e-2 measured vs verify MK's 0.12 bound, >10x below a
        # miswired control).
        stage_bounds = (1e-3, 6e-2, 1e-1)
        for res in results:
            tag = res["name"]
            self.assertEqual(res["draft_rank_spread"], 0, f"{tag}: rank spread on drafts")
            self.assertEqual(res["pool_rank_spread"], 0.0, f"{tag}: rank spread on SWA pools")
            self.assertFalse(res["untouched_changed"], f"{tag}: untouched SWA pool rows mutated")
            self.assertTrue(
                res["drafts_match"],
                f"{tag}: drafts mismatch mk={res['drafts_mk']} ref={res['drafts_ref']}",
            )
            for li, rl2 in enumerate(res["stage_kv_rel_l2"]):
                self.assertLess(rl2, stage_bounds[li], f"{tag} stage {li} kv rel_l2={rl2}")


class TestBlockSpecWorkerNoneHidden(CustomTestCase):
    """Verify TpuBlockSpecWorker._forward_draft_block accepts hidden_states=None
    when not self._sampled_drafts (whole-draft MK) and still guards when
    self._sampled_drafts is True or next_draft_tokens is None."""

    def _run_forward_draft_block(
        self,
        *,
        sampled_drafts: bool,
        hidden_states,
        next_draft_tokens,
    ):
        import contextlib
        from types import SimpleNamespace
        from unittest import mock

        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang_tpu.experimental.speculative import block_spec_worker as bsw

        padded_bs, width = 2, 5
        rows = object()
        state = SimpleNamespace(
            seq_lens=torch.zeros((padded_bs,), dtype=torch.int32),
            req_pool_indices=torch.zeros((padded_bs,), dtype=torch.int32),
            bonus_tokens=torch.zeros((padded_bs,), dtype=torch.int32),
        )
        verify_input = SimpleNamespace(
            req_pool_indices_cpu=torch.zeros((padded_bs,), dtype=torch.int32),
        )
        worker = object.__new__(bsw.TpuBlockSpecWorker)
        worker._draft_block_width = width
        worker._step_start = SimpleNamespace(rows=rows, draft_inputs=object())
        worker._slot_kv_len_bound = lambda _vi: 16
        worker._draft_runner = SimpleNamespace(attn_backend=object())
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=object())
        )
        worker._step_host_rows = None
        worker._lean_draft = False
        worker._block_draft_worker = SimpleNamespace(
            draft_context=contextlib.nullcontext
        )
        worker._spec_algorithm = object()
        worker._draft_block_spec_info = object()
        worker._sampled_drafts = sampled_drafts
        worker._emits_verify_tokens = lambda: False

        logits_out = LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=hidden_states,
            next_draft_tokens=next_draft_tokens,
        )
        with (
            mock.patch.object(
                bsw.slot_metadata, "shared_validation", contextlib.nullcontext
            ),
            mock.patch.object(bsw.slot_metadata, "prepare"),
            mock.patch.object(bsw.packed_result, "issue_pending_reads"),
            mock.patch.object(bsw, "forward_draft_rows", return_value=logits_out),
        ):
            return worker._forward_draft_block(
                state=state,
                live_mask=torch.ones((padded_bs,), dtype=torch.bool),
                rows=rows,
                verify_input=verify_input,
            )

    def test_none_hidden_allowed_when_not_sampled_drafts(self):
        drafts = torch.arange(10, dtype=torch.int32).view(2, 5)
        hidden, out_drafts, lattice, verify_tokens = self._run_forward_draft_block(
            sampled_drafts=False,
            hidden_states=None,
            next_draft_tokens=drafts,
        )
        self.assertIsNone(hidden)
        self.assertIs(out_drafts, drafts)
        self.assertIsNone(lattice)
        self.assertIsNone(verify_tokens)

    def test_none_hidden_still_raises_when_sampled_drafts(self):
        drafts = torch.arange(10, dtype=torch.int32).view(2, 5)
        with self.assertRaisesRegex(RuntimeError, "no hidden or draft tokens"):
            self._run_forward_draft_block(
                sampled_drafts=True,
                hidden_states=None,
                next_draft_tokens=drafts,
            )

    def test_none_draft_tokens_still_raises(self):
        hidden_in = torch.zeros((10, 16), dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "no hidden or draft tokens"):
            self._run_forward_draft_block(
                sampled_drafts=False,
                hidden_states=hidden_in,
                next_draft_tokens=None,
            )

    def test_present_hidden_reshaped_unchanged(self):
        hidden_in = torch.arange(160, dtype=torch.bfloat16).view(10, 16)
        drafts = torch.arange(10, dtype=torch.int32).view(2, 5)
        hidden, out_drafts, _, _ = self._run_forward_draft_block(
            sampled_drafts=False,
            hidden_states=hidden_in,
            next_draft_tokens=drafts,
        )
        self.assertEqual(tuple(hidden.shape), (2, 5, 16))
        self.assertTrue(torch.equal(hidden, hidden_in.view(2, 5, 16)))
        self.assertIs(out_drafts, drafts)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
