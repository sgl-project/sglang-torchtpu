# SPDX-License-Identifier: Apache-2.0
"""Unit and race-checked CPU Interpret 0-ULP tests for Muse softcapping + fused kn LM head."""

from __future__ import annotations

import gc
import io
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


class TestMuseW9KnLmhSoftcap(unittest.TestCase):
    """Verify fused kn_k62_fnorm -> fp8_lm_head_argmax works with final_logit_softcapping."""

    def test_softcap_ctx_prewarm_and_forward_0ulp(self):
        import torch
        from sglang.srt.configs.muse_spark import MuseSparkTextConfig
        from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode, LogitsOutputMode
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models import muse_spark as ms_mod
        from sglang_tpu.models.muse_spark import (
            MuseSparkForConditionalGeneration,
            MuseSparkTextModel,
            _FusedGreedyLogits,
        )

        # MuseSparkTextConfig default has final_logit_softcapping=20.0.
        self.assertEqual(MuseSparkTextConfig().final_logit_softcapping, 20.0)

        gen = object.__new__(MuseSparkForConditionalGeneration)
        torch.nn.Module.__init__(gen)
        m = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(m)
        m.layers_to_capture = []
        m._w75_step_c_kn_ready = True
        m._w75_step_c_kn_state = {"l0_attn_first": False}
        gen.model = m
        gen.capture_aux_hidden_states = False
        gen.pp_group = SimpleNamespace(is_last_rank=True)
        gen.text_config = SimpleNamespace(hidden_size=8192)
        gen.lm_head = SimpleNamespace(
            bias=None,
            fp8_w8k=torch.zeros((8192, 25600), dtype=torch.int8),
            fp8_scale=torch.ones((25600,), dtype=torch.float32),
        )

        class _FakeLP:
            def __init__(self, softcap):
                self.logit_scale = 0.5
                self.final_logit_softcapping = softcap
                self.use_attn_tp_group = False
                self.compute_input_logprobs = False
                self.expected_aux_hidden_states = None

        fake_shard = SimpleNamespace(
            width=25256,
            org_vocab_size=202048,
            global_vocab_size=202048,
            org_vocab_padded_count=25256,
        )
        fake_group = SimpleNamespace(world_size=8, rank_in_group=0)
        fb_ok = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            logits_output_mode=LogitsOutputMode.DISTRIBUTED_GREEDY,
            draft_extend_select_index=None,
            token_indices_to_pool=None,
            multi_item_delimiter_indices=None,
            return_logprob=False,
            return_hidden_states=False,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            mm_input_embeds=None,
        )

        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK, "get", return_value=True),
            mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_group=fake_group, attn_tp_group=fake_group)),
            mock.patch("sglang_tpu.sampler.distributed_top_k_candidate_width", return_value=64),
            mock.patch("sglang_tpu.top_k.TpuVocabShard.from_lm_head", return_value=fake_shard),
            mock.patch("sglang_tpu.top_k._group_spans_world", return_value=True),
            mock.patch("sglang_tpu.top_k._is_canonical_pallas_shard", return_value=True),
            mock.patch("sglang_tpu.top_k._pallas_shards_cover_vocab", return_value=True),
            mock.patch("sglang.srt.layers.layernorm_sp.runs_sp", return_value=False),
        ):
            for good_sc in (20.0, 0.0, None):
                gen.logits_processor = _FakeLP(good_sc)
                ctx = gen._resolve_fused_kn_lm_head_ctx(fb_ok, 128)
                self.assertIsNotNone(ctx, good_sc)
                self.assertEqual(ctx["world_size"], 8)
                self.assertEqual(ctx["logit_scale"], 0.5)

            for bad_sc in (-1.0, float("nan"), float("inf")):
                gen.logits_processor = _FakeLP(bad_sc)
                self.assertIsNone(gen._resolve_fused_kn_lm_head_ctx(fb_ok, 128), bad_sc)

            # Verify prewarm registers lmh ops when final_logit_softcapping=20.0
            gen.logits_processor = _FakeLP(20.0)
            gen._w131_kn_lmh_pw_meta = (
                8,
                [(0, False, "tiles", True)],
                False,
                [("v", "v", True, True, 2048, False, True, False, True, (1e-5, 1e-8, 0.3, 1.0), True, 1e-5, False)],
                0.0,
            )
            seen_lmh_cfgs = []
            with mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op",
                side_effect=lambda *_a, **kw: seen_lmh_cfgs.append(kw.get("lm_head_argmax_cfg")),
            ):
                gen._prewarm_step_c_kn_lm_head_ops()
            self.assertEqual(len(seen_lmh_cfgs), 3)
            self.assertEqual(tuple(c[5] for c in seen_lmh_cfgs), (1024, 512, 256))

            # Verify forward applies exact 20.0 * tanh(x / 20.0) parity with LogitsProcessor
            tv = torch.tensor([[-35.0], [-1.25], [0.0], [3.5], [19.75], [42.0]], dtype=torch.float32)
            ti = torch.arange(6, dtype=torch.int32).reshape(6, 1)

            class _FakeModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layers_to_capture = []
                    self._w75_step_c_kn_ready = True

                def forward(self, _ids, _pos, _fb, input_embeds=None, pp_proxy_tensors=None, fused_lm_head_ctx=None):
                    return _FusedGreedyLogits(tv, ti)

            gen.model = _FakeModel()
            gen._megakernel = None
            out = gen.forward(torch.zeros((6,), dtype=torch.int32), torch.zeros((6,), dtype=torch.int32), fb_ok)
            self.assertIsInstance(out, LogitsProcessorOutput)
            expected_lp = 20.0 * torch.tanh(tv.float() / 20.0)
            self.assertTrue(
                torch.equal(
                    out.next_token_global_top_k_logits.view(torch.int32),
                    expected_lp.view(torch.int32),
                )
            )
            self.assertTrue(torch.equal(out.next_token_global_top_k_token_ids, ti.to(torch.int64)))

            # Verify softcap=0.0 leaves logits untouched (0-ULP)
            gen.logits_processor = _FakeLP(0.0)
            out0 = gen.forward(torch.zeros((6,), dtype=torch.int32), torch.zeros((6,), dtype=torch.int32), fb_ok)
            self.assertTrue(torch.equal(out0.next_token_global_top_k_logits.view(torch.int32), tv.view(torch.int32)))

    def test_kn_lmh_softcap_interpret_race_and_0ulp_parity(self):
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P

        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kn_kernel import _run_fused_lmh_epilogue

        ws, h_dim, local_width, vp = 8, 128, 1024, 1024
        org_v = ws * local_width
        cpus = jax.devices("cpu")
        if len(cpus) < ws:
            self.skipTest("Requires >=8 CPU devices")
        mesh = Mesh(np.array(cpus[:ws]), ("model",))
        rng = np.random.default_rng(262001)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        w_full = jnp.asarray((rng.standard_normal((h_dim, ws * vp)) * 0.25).astype(np.float32), jnp.float8_e4m3fn)
        sc_full = jnp.asarray(rng.uniform(0.05, 0.2, size=(1, ws * vp)).astype(np.float32))
        orig_pc = pl.pallas_call

        def _pc_interp(fn, *a, **kw):
            kw = dict(kw)
            cp = kw.get("compiler_params")
            cid = getattr(cp, "collective_id", 0) if cp is not None else 0
            kw["compiler_params"] = pltpu.CompilerParams(collective_id=(0 if cid is None else cid))
            kw["interpret"] = ip
            return orig_pc(fn, *a, **kw)

        softcap = 20.0
        with mesh:
            for b_pad, tn in ((32, 256), (32, 512), (64, 256)):
                x = jnp.asarray((rng.standard_normal((b_pad, h_dim)) * 0.4).astype(np.float32), jnp.bfloat16)
                with mock.patch.object(pl, "pallas_call", side_effect=_pc_interp):
                    ref_v, ref_i = jax.shard_map(
                        lambda xr, wr, sr: lmh_mod.fp8_lm_head_argmax_jax(
                            xr, wr, sr,
                            world_size=ws,
                            local_width=local_width,
                            org_vocab_size=org_v,
                            global_vocab_size=org_v,
                            org_vocab_padded_count=local_width,
                            logit_scale=0.17677669529663687,
                            tn=tn,
                            fp8_act=False,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )(x, w_full, sc_full)

                eff_tn, bm_mxu, use_vreg, v_shapes, s_shapes = lmh_mod.fp8_lm_head_argmax_scratch_shapes(
                    b_pad=b_pad, h=h_dim, vp=vp, world_size=ws, tn=tn, include_scale_vmem=True
                )
                pack_rows = lmh_mod.fp8_lm_head_argmax_pack_rows(b_pad)
                v_shapes_t = tuple(v_shapes)
                s_shapes_t = tuple(s_shapes)

                def _run_epi(xr, wr, sr):
                    def _kern(x_ref, w_hbm, sc_hbm, ov_ref, oi_ref):
                        _run_fused_lmh_epilogue(
                            x_ref, w_hbm, sc_hbm, ov_ref, oi_ref,
                            world_size=ws,
                            local_width=local_width,
                            org_vocab_size=org_v,
                            global_vocab_size=org_v,
                            org_vocab_padded_count=local_width,
                            logit_scale=0.17677669529663687,
                            tn=eff_tn,
                            bm_mxu=bm_mxu,
                            use_vreg_carry=use_vreg,
                            vmem_shapes=v_shapes_t,
                            sem_shapes=s_shapes_t,
                            compact_imem=True,
                        )

                    pv, pi = pl.pallas_call(
                        _kern,
                        out_shape=(
                            jax.ShapeDtypeStruct((pack_rows, 128), jnp.float32),
                            jax.ShapeDtypeStruct((pack_rows, 128), jnp.int32),
                        ),
                        in_specs=(
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                        ),
                        out_specs=(
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                        ),
                        compiler_params=pltpu.CompilerParams(collective_id=1),
                        interpret=ip,
                    )(xr, wr, sr)
                    return pv[0, :b_pad].reshape(b_pad, 1), pi[0, :b_pad].reshape(b_pad, 1)

                buf = io.StringIO()
                with mock.patch.object(pl, "pallas_call", side_effect=_pc_interp), redirect_stdout(buf), redirect_stderr(buf):
                    got_v, got_i = jax.shard_map(
                        _run_epi,
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )(x, w_full, sc_full)
                self.assertNotIn("race", buf.getvalue().lower(), buf.getvalue())
                ref_sc = softcap * np.tanh(np.asarray(ref_v, dtype=np.float32) / softcap)
                got_sc = softcap * np.tanh(np.asarray(got_v, dtype=np.float32) / softcap)
                self.assertTrue(np.all(np.isfinite(got_sc)))
                np.testing.assert_array_equal(ref_sc.view(np.uint32), got_sc.view(np.uint32))
                np.testing.assert_array_equal(
                    np.asarray(ref_i, dtype=np.int32),
                    np.asarray(got_i, dtype=np.int32),
                )
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
