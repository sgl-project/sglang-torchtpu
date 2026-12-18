# SPDX-License-Identifier: Apache-2.0
"""Unit tests for PR #8: prune TP=8 B=64 2-scope LM-head fusion on pps>2 and sh32."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock


class TestMuseW9KnLmhB64Prune(unittest.TestCase):
    def test_zero_bare_environ_and_b64_routing_matrix(self) -> None:
        from sglang_tpu.models import muse_spark as ms_mod
        from sglang_tpu.models.muse_spark import _select_kn_fused_lm_head_tn

        repo_root = Path(ms_mod.__file__).resolve().parents[2]
        tree = ast.parse(
            (repo_root / "sglang_tpu/models/muse_spark.py").read_text(encoding="utf-8")
        )
        fn_nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_select_kn_fused_lm_head_tn"
        ]
        self.assertEqual(len(fn_nodes), 1)
        for sub in ast.walk(fn_nodes[0]):
            if (
                isinstance(sub, ast.Attribute)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == "os"
                and sub.attr in ("environ", "getenv")
            ):
                self.fail(f"Found bare os.{sub.attr} in _select_kn_fused_lm_head_tn")

        # TP=8 B=64 non-shared: only 0 < pps_ful <= 2 uses 2-scope tn=1024; pps_ful > 2 falls back to standalone.
        self.assertIsNone(_select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=0, is_shared_ful=False))
        for pps_keep in (1, 2):
            self.assertEqual(
                _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_keep, is_shared_ful=False),
                1024,
            )
        for pps_drop in (3, 4, 5, 6, 8, 18, 36, 128, 544):
            self.assertIsNone(
                _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_drop, is_shared_ful=False)
            )

        # TP=8 B=64 shared: sh32 drops to standalone (None); sh64/sh128/default-0 keep tn=1024.
        for pps_sh in (4, 68, 544):
            self.assertIsNone(
                _select_kn_fused_lm_head_tn(
                    tp=8, n_tok=64, pps_ful=pps_sh, is_shared_ful=True, sh_grp_ful=32
                )
            )
            for sg_keep in (0, 64, 128, 256):
                self.assertEqual(
                    _select_kn_fused_lm_head_tn(
                        tp=8, n_tok=64, pps_ful=pps_sh, is_shared_ful=True, sh_grp_ful=sg_keep
                    ),
                    1024,
                )

        # B=32, B=128, B>=256, and TP=16 remain untouched.
        self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=4, is_shared_ful=False), 256)
        self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=16, is_shared_ful=False), 1024)
        self.assertEqual(
            _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=544, is_shared_ful=True, sh_grp_ful=32),
            512,
        )
        self.assertIsNone(_select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=4, is_shared_ful=False))
        self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=8, is_shared_ful=False), 1024)
        self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=16, is_shared_ful=False), 512)
        self.assertIsNone(_select_kn_fused_lm_head_tn(tp=16, n_tok=64, pps_ful=1, is_shared_ful=False))

    def test_resolve_step_c_kn_plan_b64_pruning(self) -> None:
        import torch
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool
        from sglang_tpu.models import muse_spark as ms_mod
        from sglang_tpu.models.muse_spark import MuseSparkTextModel

        t_zero = torch.zeros((1,), dtype=torch.float32)
        kv_pool = object.__new__(TpuLayerMajorMHATokenToKVPool)
        kv_pool.start_layer = 0
        kv_pool.layer_num = 2
        kv_pool.num_blocks = 4
        kv_pool.kv_layer_flat = None
        kv_pool.kv_layer_bundle = t_zero
        swa_pool = object.__new__(SWAKVPool)
        swa_pool.swa_kv_pool = kv_pool
        swa_pool.full_kv_pool = kv_pool
        swa_pool.layers_mapping = {0: (0, True), 1: (0, False)}

        def _mk_attn(lid: int):
            return SimpleNamespace(attn=SimpleNamespace(layer_id=lid), rotary_emb=None, decode_attn_gate_fuse=True)

        for pps_f, sh_grp, exp_lmh_tn in (
            (1, 0, 1024),
            (2, 0, 1024),
            (3, 0, None),
            (16, 0, None),
            (544, 32, None),
            (544, 64, 1024),
        ):
            rm_f = f"tp8,d2,shared{sh_grp}" if sh_grp else "tp8,d2"
            dist_f = torch.zeros((3 + (64 // sh_grp) if sh_grp else 3,), dtype=torch.int32)
            ctx_swa = dict(
                kv_lens=torch.zeros((64,), dtype=torch.int32),
                page_indices=torch.zeros((64 * 4,), dtype=torch.int32),
                cu_q_lens=t_zero.to(torch.int32),
                cu_kv_lens=t_zero.to(torch.int32),
                distribution=torch.zeros((3,), dtype=torch.int32),
                rpa_mode_str="tp8,d2",
                sw=2048,
                dense2=True,
                bd4=False,
            )
            ctx_ful = dict(
                kv_lens=torch.zeros((64,), dtype=torch.int32),
                page_indices=torch.zeros((64 * pps_f,), dtype=torch.int32),
                cu_q_lens=t_zero.to(torch.int32),
                cu_kv_lens=t_zero.to(torch.int32),
                distribution=dist_f,
                rpa_mode_str=rm_f,
                sw=None,
                dense2=True,
                bd4=False,
            )
            m = object.__new__(MuseSparkTextModel)
            torch.nn.Module.__init__(m)
            m.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
            m._capture_slots_by_layer = {}
            m._w75_step_c_kn_ready = True
            m.layers = [
                SimpleNamespace(
                    self_attn=_mk_attn(lid),
                    _w8_bridge_qkv_epi=True,
                    _resolve_step_c_rpa_context=lambda am, _fb, **_kw: ctx_swa if am.attn.layer_id == 0 else ctx_ful,
                    _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
                )
                for lid in (0, 1)
            ]
            m._w75_step_c_kn_state = dict(
                tp=8,
                start_layer=0,
                k_layers=2,
                num_replicas=0,
                l0_attn_first=True,
                final_norm_only_last=True,
                final_eps=1e-5,
                final_scale_input=False,
                has_rope_any=False,
                has_free_params=False,
                wo_stack=t_zero,
                wo_tp2_stack=t_zero,
                expected_meta_rows=((0, 0, 0, 0), (1, 0, 0, 0)),
                rm_swa="tp8,d2",
                rm_ful_opts=(rm_f,),
            )
            fake_backend = SimpleNamespace(token_to_kv_pool=swa_pool)
            fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, capture_hidden_mode=None)
            lmh_ctx = {
                "world_size": 8,
                "local_width": 25256,
                "org_vocab_size": 202048,
                "global_vocab_size": 202048,
                "org_vocab_padded_count": 25256,
                "logit_scale": 0.5,
                "w8k": t_zero,
                "scale": t_zero,
            }
            with (
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
                mock.patch.object(ms_mod, "_decode_max_tokens", return_value=512),
                mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
                mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=fake_backend),
            ):
                plan = m._resolve_step_c_kn_plan(
                    layer_idx=0,
                    forward_batch=fb,
                    cos_sin_step=None,
                    n_tok=64,
                    fused_lm_head_ctx=lmh_ctx,
                    require_l0_first=True,
                )
            self.assertIsNotNone(plan)
            if exp_lmh_tn is None:
                self.assertIsNone(plan["lmh_cfg"], (pps_f, sh_grp, plan))
                self.assertEqual(plan["lmh_tail"], (), (pps_f, sh_grp, plan))
            else:
                self.assertIsNotNone(plan["lmh_cfg"], (pps_f, sh_grp, plan))
                self.assertEqual(plan["lmh_cfg"][5], exp_lmh_tn)
                self.assertEqual(len(plan["lmh_tail"]), 2)


if __name__ == "__main__":
    unittest.main()
