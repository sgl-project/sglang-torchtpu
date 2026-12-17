# SPDX-License-Identifier: Apache-2.0
"""Unit tests for zero-recompile batch-dependent Step (c) K=N replica cutoff."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import torch


class TestMuseW9KnBatchR(unittest.TestCase):
    def test_r0_min_tokens_policy_and_zero_bare_environ(self) -> None:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models import muse_spark as ms_mod

        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS.default, -1)
        with mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS, "get", return_value=-1
        ):
            self.assertEqual(ms_mod._step_c_kn_r0_min_tokens(16), 384)
            self.assertEqual(ms_mod._step_c_kn_r0_min_tokens(8), 0)
        with mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS, "get", return_value=0
        ):
            self.assertEqual(ms_mod._step_c_kn_r0_min_tokens(16), 0)
            self.assertEqual(ms_mod._step_c_kn_r0_min_tokens(8), 0)
        with mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS, "get", return_value=256
        ):
            self.assertEqual(ms_mod._step_c_kn_r0_min_tokens(16), 256)
            self.assertEqual(ms_mod._step_c_kn_r0_min_tokens(8), 256)

        repo_root = Path(ms_mod.__file__).resolve().parents[2]
        src_envs = (repo_root / "sglang_tpu/envs.py").read_text(encoding="utf-8")
        self.assertIn("SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS", src_envs)
        src_ms = (repo_root / "sglang_tpu/models/muse_spark.py").read_text(encoding="utf-8")
        tree_ms = ast.parse(src_ms)
        target_fns = {
            "_step_c_kn_r0_min_tokens",
            "_resolve_step_c_kn_plan",
            "_execute_step_c_kn_plan",
        }
        for node in ast.walk(tree_ms):
            if isinstance(node, ast.FunctionDef) and node.name in target_fns:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == "os"
                        and sub.attr in ("environ", "getenv")
                    ):
                        self.fail(f"Found bare os.{sub.attr} in {node.name}")

    def test_execute_step_c_kn_plan_batch_dependent_r0_and_super_cfgs_prewarm(self) -> None:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models import muse_spark as ms_mod

        rep_tensors = (
            torch.ones((2, 4), dtype=torch.float32),
            torch.ones((2, 4), dtype=torch.float32) * 2,
            torch.ones((2, 4), dtype=torch.float32) * 3,
            torch.ones((2, 4), dtype=torch.float32) * 4,
            torch.ones((2, 4), dtype=torch.int32),
        )
        t_zero = torch.zeros((4,), dtype=torch.float32)
        kn_state = dict(
            tp=16,
            start_layer=0,
            k_layers=4,
            rank=t_zero,
            layer_meta_i32=t_zero.to(torch.int32),
            expected_meta_rows=(),
            wo_stack=t_zero,
            wo_tp2_stack=t_zero,
            w_pre_stack=t_zero,
            w_rtr_stack=t_zero,
            w1_stack=t_zero,
            s1_stack=t_zero,
            w2_stack=t_zero,
            s2_stack=t_zero,
            w_post_stack=t_zero,
            w_qkv_stack=t_zero,
            w_gate_stack=t_zero,
            vecs_stack=t_zero,
            rep_tail=rep_tensors,
            spec_slot_stack=None,
            fp_stacks_by_b={},
            bf16_router=True,
            num_replicas=4,
            has_spec_slot=False,
            replica_cost_mode="tiles",
            has_free_params=False,
            has_rope_any=False,
            swa_has_rope=False,
            ful_has_rope=False,
            sw_swa=0,
            rm_swa="tp16,d2",
            rm_ful_opts=("tp16,d2",),
            scalar_cfg=(1e-5,) * 13,
            k_scale=1.0,
            v_scale=1.0,
            final_norm_only_last=True,
            final_eps=1e-5,
            final_scale_input=False,
        )
        ctx0 = dict(
            kv_lens=t_zero.to(torch.int32),
            page_indices=t_zero.to(torch.int32),
            cu_q_lens=t_zero.to(torch.int32),
            cu_kv_lens=t_zero.to(torch.int32),
            distribution=t_zero.to(torch.int32),
            rpa_mode_str="tp16,d2",
            dense2=True,
            bd4=False,
        )

        recorded_calls: list[tuple[int, int]] = []

        def _fake_get_op(tp: int, **kw):
            n_rep = int(kw["num_replicas"])

            def _op(*args):
                recorded_calls.append((n_rep, len(args)))
                return t_zero, t_zero

            return _op

        model = object.__new__(ms_mod.MuseSparkTextModel)
        base_plan = dict(
            kn_state=kn_state,
            tp=16,
            kn_k=4,
            is_fn_last=True,
            l0_first=True,
            allow_lb=True,
            wo_stack=t_zero,
            kv_swa_bundle=t_zero,
            kv_full_bundle=t_zero,
            ctxs=[ctx0],
            next_attns=[SimpleNamespace()],
            ref_swa=ctx0,
            ref_ful=ctx0,
            fp_stack=None,
            k_sum_bundle=None,
            lmh_cfg=None,
            lmh_tail=(),
        )
        with (
            mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op",
                side_effect=_fake_get_op,
            ),
            mock.patch.object(ms_mod.MuseSparkDecoderLayer, "_enqueue_or_write_step_c_kv"),
        ):
            # B=256 uses base R=4 and passes all 5 rep_tail tensors.
            plan_256 = {**base_plan, "num_replicas": 4}
            model._execute_step_c_kn_plan(
                plan_256,
                stream=t_zero,
                carried_gated=None,
                cos_sin_step=None,
                pending_step_c_kv_writes=[],
            )
            # B=384 drops to R=0 and omits rep_tail tensors (5 fewer args).
            plan_384 = {**base_plan, "num_replicas": 0}
            model._execute_step_c_kn_plan(
                plan_384,
                stream=t_zero,
                carried_gated=None,
                cos_sin_step=None,
                pending_step_c_kv_writes=[],
            )

        self.assertEqual(len(recorded_calls), 2)
        self.assertEqual(recorded_calls[0][0], 4)
        self.assertEqual(recorded_calls[1][0], 0)
        self.assertEqual(recorded_calls[0][1] - recorded_calls[1][1], len(rep_tensors))

        # Verify super_cfgs prewarm adds (0, ...) alongside (num_rep, ...) when cutoff > 0.
        super_cfgs = {(4, False, "tiles", True)}
        with mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS, "get", return_value=-1
        ):
            if ms_mod._step_c_kn_r0_min_tokens(16) > 0:
                super_cfgs.update(
                    (0, has_spec, cost_mode, bf16_rtr)
                    for num_rep, has_spec, cost_mode, bf16_rtr in list(super_cfgs)
                    if num_rep > 0
                )
        self.assertEqual(super_cfgs, {(4, False, "tiles", True), (0, False, "tiles", True)})

    def test_resolve_step_c_kn_plan_selects_num_replicas_per_bucket(self) -> None:
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool
        from sglang_tpu.models import muse_spark as ms_mod

        t_zero = torch.zeros((4,), dtype=torch.float32)
        kv_pool = object.__new__(TpuLayerMajorMHATokenToKVPool)
        kv_pool.start_layer = 0
        kv_pool.layer_num = 1
        kv_pool.num_blocks = 1
        kv_pool.kv_layer_flat = None
        kv_pool.kv_layer_bundle = t_zero

        swa_pool = object.__new__(SWAKVPool)
        swa_pool.swa_kv_pool = kv_pool
        swa_pool.full_kv_pool = kv_pool
        swa_pool.layers_mapping = {0: (0, True), 1: (0, True)}

        ctx_swa = dict(
            kv_lens=t_zero.to(torch.int32),
            page_indices=t_zero.to(torch.int32),
            cu_q_lens=t_zero.to(torch.int32),
            cu_kv_lens=t_zero.to(torch.int32),
            distribution=t_zero.to(torch.int32),
            rpa_mode_str="tp16,d2",
            sw=2048,
            dense2=True,
            bd4=False,
        )
        attn0 = SimpleNamespace(
            attn=SimpleNamespace(layer_id=0),
            rotary_emb=None,
            decode_attn_gate_fuse=True,
        )
        attn1 = SimpleNamespace(
            attn=SimpleNamespace(layer_id=1),
            rotary_emb=None,
            decode_attn_gate_fuse=True,
        )
        lyr0 = SimpleNamespace(
            self_attn=attn0,
            _w8_bridge_qkv_epi=True,
            _resolve_step_c_rpa_context=lambda *_a, **_kw: ctx_swa,
            _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
        )
        lyr1 = SimpleNamespace(
            self_attn=attn1,
            _w8_bridge_qkv_epi=True,
            _resolve_step_c_rpa_context=lambda *_a, **_kw: ctx_swa,
            _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
        )

        kn_state = dict(
            tp=16,
            start_layer=0,
            k_layers=2,
            num_replicas=4,
            l0_attn_first=True,
            final_norm_only_last=True,
            final_eps=1e-5,
            final_scale_input=False,
            has_rope_any=False,
            has_free_params=False,
            wo_stack=t_zero,
            wo_tp2_stack=t_zero,
            expected_meta_rows=((0, 0, 0, 0), (0, 0, 0, 0)),
            rm_swa="tp16,d2",
            rm_ful_opts=("tp16,d2",),
        )
        model = object.__new__(ms_mod.MuseSparkTextModel)
        model.__dict__["_w75_step_c_kn_state"] = kn_state
        model.__dict__["_w75_step_c_kn_ready"] = True
        model._capture_slots_by_layer = {}
        model.layers = [lyr0, lyr1]
        fb = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: True),
            capture_hidden_mode=None,
        )

        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B512, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS, "get", return_value=-1),
            mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
            mock.patch(
                "sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend",
                return_value=SimpleNamespace(token_to_kv_pool=swa_pool),
            ),
        ):
            p256 = model._resolve_step_c_kn_plan(
                layer_idx=0, forward_batch=fb, cos_sin_step=None, n_tok=256, require_l0_first=True
            )
            p384 = model._resolve_step_c_kn_plan(
                layer_idx=0, forward_batch=fb, cos_sin_step=None, n_tok=384, require_l0_first=True
            )
            p512 = model._resolve_step_c_kn_plan(
                layer_idx=0, forward_batch=fb, cos_sin_step=None, n_tok=512, require_l0_first=True
            )
            self.assertIsNotNone(p256)
            self.assertIsNotNone(p384)
            self.assertIsNotNone(p512)
            self.assertEqual(p256["num_replicas"], 4)
            self.assertEqual(p384["num_replicas"], 0)
            self.assertEqual(p512["num_replicas"], 0)

            kn_state["tp"] = 8
            p384_tp8_def = model._resolve_step_c_kn_plan(
                layer_idx=0, forward_batch=fb, cos_sin_step=None, n_tok=384, require_l0_first=True
            )
            self.assertIsNotNone(p384_tp8_def)
            self.assertEqual(p384_tp8_def["num_replicas"], 4)

            with mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS, "get", return_value=384
            ):
                p384_tp8_cut = model._resolve_step_c_kn_plan(
                    layer_idx=0, forward_batch=fb, cos_sin_step=None, n_tok=384, require_l0_first=True
                )
            self.assertIsNotNone(p384_tp8_cut)
            self.assertEqual(p384_tp8_cut["num_replicas"], 0)


if __name__ == "__main__":
    unittest.main()
