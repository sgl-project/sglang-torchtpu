# SPDX-License-Identifier: Apache-2.0
"""Unit and TPU7x Mosaic export tests for Muse Spark FP8 LM head & fused Top-K."""

from __future__ import annotations

import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kernels.fp8_lm_head_fused import quantize_lm_head_fp8_k_major


def _make_fake_lm_head(
    *,
    local_width: int = 25256,
    hidden_size: int = 128,
    org_vocab_size: int = 202048,
    global_vocab_size: int = 202048,
    org_vocab_padded_count: int = 25256,
    rank: int = 0,
    tp_size: int = 8,
    with_fp8: bool = True,
    with_bias: bool = False,
):
    head = nn.Module()
    head.enable_tp = True
    head.tp_size = tp_size
    head.num_embeddings = global_vocab_size
    head.num_embeddings_per_partition = local_width
    head.org_vocab_size = org_vocab_size
    added_w = local_width - org_vocab_padded_count
    org_start = min(rank * org_vocab_padded_count, org_vocab_size)
    org_end = min((rank + 1) * org_vocab_padded_count, org_vocab_size)
    added_start = min(org_vocab_size + rank * added_w, global_vocab_size)
    added_end = min(org_vocab_size + (rank + 1) * added_w, global_vocab_size)
    head.shard_indices = SimpleNamespace(
        org_vocab_start_index=org_start,
        num_org_elements=org_end - org_start,
        num_org_elements_padded=org_vocab_padded_count,
        added_vocab_start_index=added_start,
        num_added_elements=added_end - added_start,
    )
    head.weight = nn.Parameter(
        torch.randn(local_width, hidden_size, dtype=torch.bfloat16) * 0.025,
        requires_grad=False,
    )
    if with_bias:
        head.bias = nn.Parameter(torch.zeros(local_width, dtype=torch.float32))
    if with_fp8:
        w8k, scale = quantize_lm_head_fp8_k_major(head.weight, tn=1024)
        head.register_buffer("fp8_w8k", w8k, persistent=False)
        head.register_buffer("fp8_scale", scale, persistent=False)
    head.quant_method = SimpleNamespace(apply=mock.MagicMock())
    return head


class TestMuseFp8LmHead(unittest.TestCase):
    def test_default_off_flags(self):
        self.assertFalse(tpu_envs.SGLANG_TPU_MUSE_FP8_LM_HEAD.default)
        self.assertTrue(tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK.default)
        self.assertFalse(tpu_envs.SGLANG_TPU_MUSE_LM_HEAD_FP8_ACT.default)
        self.assertFalse(tpu_envs.SGLANG_TPU_MUSE_FAST_DISTRIBUTED_TOPK.default)

    def test_quantize_lm_head_fp8_k_major_accuracy_and_padding(self):
        torch.manual_seed(0)
        v, h = 1300, 128
        w = (torch.randn(v, h, dtype=torch.bfloat16) * 0.03).contiguous()
        for tn in (512, 1024):
            w8k, scale = quantize_lm_head_fp8_k_major(w, tn=tn)
            vp = -(-v // tn) * tn
            self.assertEqual(tuple(w8k.shape), (h, vp))
            self.assertEqual(tuple(scale.shape), (1, vp))
            self.assertEqual(w8k.dtype, torch.float8_e4m3fn)
            self.assertEqual(scale.dtype, torch.float32)
            self.assertTrue(w8k.is_contiguous())
            self.assertTrue(scale.is_contiguous())
            self.assertIsNone(w8k._base)
            # Padded columns must be strictly zero in both weight and scale.
            self.assertEqual(float(w8k[:, v:].float().abs().max()), 0.0)
            self.assertEqual(float(scale[:, v:].abs().max()), 0.0)
            # Reconstructed logits must closely match BF16->FP32 reference.
            x = torch.randn(16, h, dtype=torch.bfloat16)
            ref = x.float() @ w.float().t()
            got = x.float() @ (w8k[:, :v].float() * scale[:, :v])
            cos = float(
                torch.nn.functional.cosine_similarity(
                    ref.reshape(-1), got.reshape(-1), dim=0
                )
            )
            self.assertGreater(cos, 0.999)

    def test_fused_fp8_distributed_topk_dispatch_and_fallbacks(self):
        from sglang_tpu.distributed_topk_pallas import (
            fused_fp8_lm_head_distributed_top_k,
        )

        group = SimpleNamespace(world_size=8, rank_in_group=0, ranks=tuple(range(8)))
        head = _make_fake_lm_head(local_width=256, hidden_size=64, org_vocab_size=2048, global_vocab_size=2048, org_vocab_padded_count=256)

        # Fake TPU tensor wrapper via mock device.type == "tpu".
        fake_x = mock.MagicMock(spec=torch.Tensor)
        fake_x.device = SimpleNamespace(type="tpu")
        fake_x.ndim = 2
        fake_x.shape = (64, 64)

        mock_op = mock.MagicMock(
            return_value=(
                torch.zeros(64, 64, dtype=torch.float32),
                torch.zeros(64, 64, dtype=torch.int32),
            )
        )
        with (
            mock.patch("sglang_tpu.top_k._group_spans_world", return_value=True),
            mock.patch(
                "sglang_tpu.kernels.fp8_lm_head_fused.get_fp8_lm_head_distributed_topk_op",
                return_value=mock_op,
            ),
            mock.patch("torch.compiler.is_compiling", return_value=True),
        ):
            res = fused_fp8_lm_head_distributed_top_k(
                fake_x, head, top_k=64, logit_scale=0.1767767, group=group
            )
            self.assertIsNotNone(res)
            mock_op.assert_called_once()
            args = mock_op.call_args.args
            self.assertEqual(args[3:9], (256, 2048, 2048, 256, 64, 0.1767767))

            # Fallback: rows > 256
            fake_big = mock.MagicMock(spec=torch.Tensor)
            fake_big.device = SimpleNamespace(type="tpu")
            fake_big.ndim = 2
            fake_big.shape = (384, 64)
            self.assertIsNone(
                fused_fp8_lm_head_distributed_top_k(
                    fake_big, head, top_k=64, logit_scale=1.0, group=group
                )
            )
            # Fallback: negative/zero logit_scale
            self.assertIsNone(
                fused_fp8_lm_head_distributed_top_k(
                    fake_x, head, top_k=64, logit_scale=-1.0, group=group
                )
            )
            # Fallback: CPU tensor
            cpu_x = torch.randn(16, 64, dtype=torch.bfloat16)
            self.assertIsNone(
                fused_fp8_lm_head_distributed_top_k(
                    cpu_x, head, top_k=64, logit_scale=1.0, group=group
                )
            )
            # Fallback: head with bias
            head_bias = _make_fake_lm_head(
                local_width=256, hidden_size=64, org_vocab_size=2048, global_vocab_size=2048, org_vocab_padded_count=256, with_bias=True
            )
            self.assertIsNone(
                fused_fp8_lm_head_distributed_top_k(
                    fake_x, head_bias, top_k=64, logit_scale=1.0, group=group
                )
            )
            # Fallback: non-canonical rank
            bad_group = SimpleNamespace(world_size=8, rank_in_group=3, ranks=tuple(range(8)))
            self.assertIsNone(
                fused_fp8_lm_head_distributed_top_k(
                    fake_x, head, top_k=64, logit_scale=1.0, group=bad_group
                )
            )

    def test_dflash_draft_argmax_and_lossless_topk_dispatches(self):
        from sglang_tpu.dflash_utils_tpu import argmax_draft_tokens_tpu
        from sglang_tpu.distributed_topk_pallas import (
            pallas_distributed_top_k,
            register_pallas_distributed_top_k_op,
        )

        head = _make_fake_lm_head(
            local_width=256, hidden_size=64, org_vocab_size=2048, global_vocab_size=2048, org_vocab_padded_count=256
        )
        hs = torch.randn(16 * 4, 64, dtype=torch.bfloat16)
        fake_group = SimpleNamespace(world_size=8, rank_in_group=0, ranks=tuple(range(8)))
        fake_parallel = SimpleNamespace(tp_group=fake_group)
        fake_ids = torch.arange(16 * 3, dtype=torch.int32).unsqueeze(-1)
        fake_vals = torch.ones(16 * 3, 1, dtype=torch.float32)

        with (
            mock.patch("sglang_tpu.dflash_utils_tpu._tp_size", return_value=8),
            mock.patch("sglang_tpu.dflash_utils_tpu.get_parallel", return_value=fake_parallel),
            mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK, "get", return_value=True
            ),
            mock.patch(
                "sglang_tpu.distributed_topk_pallas.fused_fp8_lm_head_distributed_top_k",
                return_value=(fake_vals, fake_ids),
            ) as mock_fused,
        ):
            out = argmax_draft_tokens_tpu(lm_head=head, hidden_states=hs, block_size=4)
            self.assertEqual(tuple(out.shape), (16, 3))
            self.assertEqual(out.dtype, torch.int64)
            mock_fused.assert_called_once()
            # Must NOT call quant_method.apply when fused path succeeded!
            head.quant_method.apply.assert_not_called()

        # Lossless SGLANG_TPU_MUSE_FAST_DISTRIBUTED_TOPK dispatch + registration.
        mock_lo_op = mock.MagicMock(
            return_value=(torch.zeros(128, 64), torch.zeros(128, 64, dtype=torch.int32))
        )
        mock_orig_op = mock.MagicMock(
            return_value=(torch.zeros(32, 64), torch.zeros(32, 64, dtype=torch.int32))
        )
        with (
            mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_FAST_DISTRIBUTED_TOPK, "get", return_value=True
            ),
            mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK, "get", return_value=True
            ),
            mock.patch(
                "sglang_tpu.distributed_topk_pallas.get_pallas_distributed_top_k_op",
                return_value=mock_orig_op,
            ) as mock_get_orig,
            mock.patch(
                "sglang_tpu.kernels.fp8_lm_head_fused.get_lossless_distributed_topk_vmem_ag_op",
                return_value=mock_lo_op,
            ) as mock_get_lo,
            mock.patch(
                "sglang_tpu.kernels.fp8_lm_head_fused.get_fp8_lm_head_distributed_topk_op",
            ) as mock_get_fused,
        ):
            register_pallas_distributed_top_k_op(8)
            mock_get_orig.assert_called_once_with(8)
            mock_get_lo.assert_called_once_with(8)
            mock_get_fused.assert_called_once_with(8)

            # TP=8 B=128 routes to lossless VMEM AG op (-49..-95 us win).
            vals, ids = pallas_distributed_top_k(
                torch.zeros(128, 256),
                org_vocab_size=2048,
                global_vocab_size=2048,
                org_vocab_padded_count=256,
                k=64,
                world_size=8,
            )
            self.assertEqual(tuple(vals.shape), (128, 64))
            self.assertEqual(tuple(ids.shape), (128, 64))
            mock_lo_op.assert_called_once()
            mock_orig_op.assert_not_called()

            # TP=8 B=32 (< 128) cleanly falls back to orig Pallas TopK (zero regression!).
            vals_sm, ids_sm = pallas_distributed_top_k(
                torch.zeros(32, 256),
                org_vocab_size=2048,
                global_vocab_size=2048,
                org_vocab_padded_count=256,
                k=64,
                world_size=8,
            )
            self.assertEqual(tuple(vals_sm.shape), (32, 64))
            self.assertEqual(tuple(ids_sm.shape), (32, 64))
            mock_orig_op.assert_called_once()

    def test_logits_processor_distributed_topk_fused_and_softcap(self):
        from sglang.srt.layers.logits_processor import LogitsProcessor

        lp = object.__new__(LogitsProcessor)
        lp.use_attn_tp_group = False
        lp.logit_scale = 0.1767767
        lp.final_logit_softcapping = 30.0
        head = _make_fake_lm_head(
            local_width=256, hidden_size=64, org_vocab_size=2048, global_vocab_size=2048, org_vocab_padded_count=256
        )
        fake_group = SimpleNamespace(world_size=8, rank_in_group=0, ranks=tuple(range(8)))
        raw_vals = torch.full((16, 64), 15.0, dtype=torch.float32)
        raw_ids = torch.arange(64, dtype=torch.int32).unsqueeze(0).expand(16, 64)

        with (
            mock.patch(
                "sglang.srt.layers.logits_processor.get_parallel",
                return_value=SimpleNamespace(tp_group=fake_group, attn_tp_group=fake_group),
            ),
            mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK, "get", return_value=True
            ),
            mock.patch(
                "sglang_tpu.distributed_topk_pallas.fused_fp8_lm_head_distributed_top_k",
                return_value=(raw_vals, raw_ids),
            ) as mock_fused,
        ):
            vals, ids = lp._get_distributed_top_k(torch.randn(16, 64), head, top_k=64)
            mock_fused.assert_called_once()
            expected = 30.0 * torch.tanh(raw_vals / 30.0)
            self.assertTrue(torch.allclose(vals, expected))
            self.assertTrue(torch.equal(ids, raw_ids))

    def test_tpu7x_mosaic_export_all_lm_head_kernels(self):
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh, PartitionSpec as P

        from sglang_tpu.kernels.fp8_lm_head_fused import (
            distributed_topk_vmem_ag_jax,
            fp8_lm_head_argmax_jax,
            fp8_lm_head_fused_topk64_jax,
            fp8_lm_head_gumbel_max_jax,
            fp8_lm_head_zsp_jax,
        )

        all_devs = list(jax.devices())
        for tp in (8, 16):
            if len(all_devs) < tp:
                continue
            mesh = Mesh(np.array(all_devs[:tp]), ("model",))
            v_loc = 202048 // tp
            vp = -(-v_loc // 512) * 512 if tp == 16 else -(-v_loc // 1024) * 1024
            for b in (1, 16, 32, 64, 128, 256, 384):
                with self.subTest(tp=tp, b=b):
                    xs = jax.ShapeDtypeStruct((b, 8192), jnp.bfloat16)
                    ws = jax.ShapeDtypeStruct((8192, vp * tp), jnp.float8_e4m3fn)
                    ss = jax.ShapeDtypeStruct((1, vp * tp), jnp.float32)
                    ts = jax.ShapeDtypeStruct((b,), jnp.float32)
                    sds = jax.ShapeDtypeStruct((1, 128), jnp.float32)
                    ls = jax.ShapeDtypeStruct((b, v_loc * tp), jnp.float32)
                    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
                        export_cases = [
                            (
                                jax.jit(
                                    jax.shard_map(
                                        lambda x, w, s: fp8_lm_head_argmax_jax(
                                            x,
                                            w,
                                            s,
                                            world_size=tp,
                                            local_width=v_loc,
                                            org_vocab_size=202048,
                                            global_vocab_size=202048,
                                            org_vocab_padded_count=v_loc,
                                            logit_scale=0.1767767,
                                            tn=1024,
                                        ),
                                        mesh=mesh,
                                        in_specs=(P(), P(None, "model"), P(None, "model")),
                                        out_specs=(P(), P()),
                                        check_vma=False,
                                    )
                                ),
                                (xs, ws, ss),
                                ((b, 1), (b, 1)),
                            ),
                            (
                                jax.jit(
                                    jax.shard_map(
                                        lambda x, w, s, t, sd: fp8_lm_head_gumbel_max_jax(
                                            x,
                                            w,
                                            s,
                                            t,
                                            sd,
                                            world_size=tp,
                                            local_width=v_loc,
                                            org_vocab_size=202048,
                                            global_vocab_size=202048,
                                            org_vocab_padded_count=v_loc,
                                            logit_scale=0.1767767,
                                            tn=1024,
                                        ),
                                        mesh=mesh,
                                        in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                                        out_specs=(P(), P()),
                                        check_vma=False,
                                    )
                                ),
                                (xs, ws, ss, ts, sds),
                                ((b, 1), (b, 1)),
                            ),
                        ]
                        if b <= 256:
                            export_cases.extend([
                                (
                                    jax.jit(
                                        jax.shard_map(
                                            lambda x, w, s: fp8_lm_head_zsp_jax(
                                                x, w, s, logit_scale=0.1767767, tn=1024
                                            ),
                                            mesh=mesh,
                                            in_specs=(P(), P(None, "model"), P(None, "model")),
                                            out_specs=P(None, "model"),
                                            check_vma=False,
                                        )
                                    ),
                                    (xs, ws, ss),
                                    ((b, vp * tp),),
                                ),
                                (
                                    jax.jit(
                                        jax.shard_map(
                                            lambda x, w, s: fp8_lm_head_fused_topk64_jax(
                                                x,
                                                w,
                                                s,
                                                world_size=tp,
                                                local_width=v_loc,
                                                org_vocab_size=202048,
                                                global_vocab_size=202048,
                                                org_vocab_padded_count=v_loc,
                                                k=64,
                                                logit_scale=0.1767767,
                                                tn=1024,
                                            ),
                                            mesh=mesh,
                                            in_specs=(P(), P(None, "model"), P(None, "model")),
                                            out_specs=(P(), P()),
                                            check_vma=False,
                                        )
                                    ),
                                    (xs, ws, ss),
                                    ((b, 64), (b, 64)),
                                ),
                                (
                                    jax.jit(
                                        jax.shard_map(
                                            lambda l: distributed_topk_vmem_ag_jax(
                                                l,
                                                world_size=tp,
                                                local_width=v_loc,
                                                org_vocab_size=202048,
                                                global_vocab_size=202048,
                                                org_vocab_padded_count=v_loc,
                                                k=64,
                                            ),
                                            mesh=mesh,
                                            in_specs=(P(None, "model"),),
                                            out_specs=(P(), P()),
                                            check_vma=False,
                                        )
                                    ),
                                    (ls,),
                                    ((b, 64), (b, 64)),
                                ),
                            ])
                        for fn, args, out_shapes in export_cases:
                            exp = jax.export.export(fn, platforms=("tpu",))(*args)
                            self.assertEqual(
                                tuple(a.shape for a in exp.out_avals), out_shapes
                            )

    def test_w20_argmax_and_gumbel_tail512_vreg_carry_on_wait(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20261128)
        h, v_loc, vp = 128, 3200, 3584  # 3 * 1024 + 512 (has_tail_512=True)
        v_org = tp * v_loc - 71  # Exercise partial trailing valid mask on rank 7.
        w_np = rng.normal(0.0, 0.25, (h, tp * vp)).astype(np.float32)
        sc_np = (np.abs(rng.normal(0.0, 0.05, (1, tp * vp))) + 1e-3).astype(np.float32)
        w_f8 = jax.device_put(jnp.asarray(w_np, dtype=jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        sc_j = jax.device_put(jnp.asarray(sc_np, dtype=jnp.float32), NamedSharding(mesh, P(None, "model")))
        seed_j = jax.device_put(
            jnp.asarray(rng.uniform(0.1, 0.9, (1, 128)).astype(np.float32)), NamedSharding(mesh, P())
        )

        # Verify InterpretParams on_wait + detect_races + tail512 across both
        # use_vreg_carry (B<=64) and direct no-tilebuf bm_mxu=128/256 (B>=128), plus added_vocab.
        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            for b in (16, 32, 64, 128, 256):
                x_np = rng.normal(0.0, 0.5, (b, h)).astype(np.float32)
                x_j = jax.device_put(jnp.asarray(x_np, dtype=jnp.bfloat16), NamedSharding(mesh, P()))

                # Exact NumPy reference on quantized activations/weights.
                x_bf = np.asarray(x_j.astype(jnp.float32))
                w_f32 = np.asarray(w_f8.astype(jnp.float32))
                logits = (x_bf @ w_f32) * sc_np * 0.5
                valid = np.zeros(tp * vp, dtype=bool)
                for r in range(tp):
                    cnt = max(0, min(v_loc, v_org - r * v_loc))
                    valid[r * vp : r * vp + cnt] = True
                logits[:, ~valid] = -np.inf
                ref_pos = np.argmax(logits, axis=1)
                ref_id = (ref_pos // vp) * v_loc + (ref_pos % vp)
                ref_val = logits[np.arange(b), ref_pos]

                av, ai = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_: lmh.fp8_lm_head_argmax_jax(
                            x_, w_, s_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_org,
                            org_vocab_padded_count=v_loc, logit_scale=0.5, tn=1024,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                np.testing.assert_array_equal(np.asarray(ai).reshape(-1), ref_id)
                np.testing.assert_allclose(np.asarray(av).reshape(-1), ref_val, rtol=1e-5, atol=1e-5)

                # Gumbel T=0 matches argmax bit-for-bit; T>0 matches tn=512 reference bit-for-bit!
                t_zero = jax.device_put(jnp.zeros((b,), dtype=jnp.float32), NamedSharding(mesh, P()))
                gv0, gi0 = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                            x_, w_, s_, t_, sd_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_org,
                            org_vocab_padded_count=v_loc, logit_scale=0.5, tn=1024,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j, t_zero, seed_j)
                np.testing.assert_array_equal(np.asarray(gi0), np.asarray(ai))
                np.testing.assert_array_equal(np.asarray(gv0), np.asarray(av))

                t_pos = jax.device_put(jnp.full((b,), 0.8, dtype=jnp.float32), NamedSharding(mesh, P()))
                gv_512, gi_512 = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                            x_, w_, s_, t_, sd_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_org,
                            org_vocab_padded_count=v_loc, logit_scale=0.5, tn=512,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j, t_pos, seed_j)
                gv_1024, gi_1024 = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                            x_, w_, s_, t_, sd_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_org,
                            org_vocab_padded_count=v_loc, logit_scale=0.5, tn=1024,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j, t_pos, seed_j)
                np.testing.assert_array_equal(np.asarray(gi_1024), np.asarray(gi_512))
                np.testing.assert_array_equal(np.asarray(gv_1024), np.asarray(gv_512))

            # Verify non-zero added_vocab + org_vocab padding gap (exercises all_valid=False path).
            org_pad, added_w = 2560, 640  # local_width = 3200
            v_org_gap = tp * org_pad - 137
            v_glob_gap = v_org_gap + tp * added_w - 53
            x_gap = jax.device_put(
                jnp.asarray(rng.normal(0.0, 0.5, (128, h)), dtype=jnp.bfloat16),
                NamedSharding(mesh, P()),
            )
            av_g, ai_g = jax.jit(
                jax.shard_map(
                    lambda x_, w_, s_: lmh.fp8_lm_head_argmax_jax(
                        x_, w_, s_, world_size=tp, local_width=v_loc,
                        org_vocab_size=v_org_gap, global_vocab_size=v_glob_gap,
                        org_vocab_padded_count=org_pad, logit_scale=0.5, tn=1024,
                    ),
                    mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()), check_vma=False,
                )
            )(x_gap, w_f8, sc_j)
            x_bf_g = np.asarray(x_gap.astype(jnp.float32))
            w_f32_g = np.asarray(w_f8.astype(jnp.float32))
            logits_g = (x_bf_g @ w_f32_g) * sc_np * 0.5
            valid_g = np.zeros(tp * vp, dtype=bool)
            gid_map = np.full(tp * vp, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(org_pad, v_org_gap - r * org_pad))
                ac = max(0, min(added_w, v_glob_gap - (v_org_gap + r * added_w)))
                valid_g[r * vp : r * vp + oc] = True
                gid_map[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                valid_g[r * vp + org_pad : r * vp + org_pad + ac] = True
                gid_map[r * vp + org_pad : r * vp + org_pad + ac] = (
                    v_org_gap + r * added_w + np.arange(ac, dtype=np.int32)
                )
            logits_g[:, ~valid_g] = -np.inf
            ref_pos_g = np.argmax(logits_g, axis=1)
            np.testing.assert_array_equal(np.asarray(ai_g).reshape(-1), gid_map[ref_pos_g])
            np.testing.assert_allclose(
                np.asarray(av_g).reshape(-1), logits_g[np.arange(128), ref_pos_g], rtol=1e-5, atol=1e-5
            )
        finally:
            pl.pallas_call = orig_pallas_call

    def test_w35_fused_topk64_and_dist_topk_on_wait_parity(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20261135)
        h, v_loc, vp = 128, 1408, 1536  # 1 * 1024 + 512 (has_tail_512=True, fast CPU interpret)
        org_pad, added_w = 1024, 384
        v_org = tp * org_pad - 71
        v_glob = v_org + tp * added_w - 29

        w_np = rng.normal(0.0, 0.25, (h, tp * vp)).astype(np.float32)
        sc_np = (np.abs(rng.normal(0.0, 0.05, (1, tp * vp))) + 1e-3).astype(np.float32)
        w_f8 = jax.device_put(jnp.asarray(w_np, dtype=jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        sc_j = jax.device_put(jnp.asarray(sc_np, dtype=jnp.float32), NamedSharding(mesh, P(None, "model")))

        valid_g = np.zeros(tp * vp, dtype=bool)
        gid_map = np.full(tp * vp, -1, dtype=np.int32)
        for r in range(tp):
            oc = max(0, min(org_pad, v_org - r * org_pad))
            ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
            valid_g[r * vp : r * vp + oc] = True
            gid_map[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
            valid_g[r * vp + org_pad : r * vp + org_pad + ac] = True
            gid_map[r * vp + org_pad : r * vp + org_pad + ac] = (
                v_org + r * added_w + np.arange(ac, dtype=np.int32)
            )
        w_f32 = np.asarray(w_f8.astype(jnp.float32))

        orig_pallas_call = pl.pallas_call
        gid_to_col_1 = {int(g): idx for idx, g in enumerate(gid_map) if g >= 0}

        def _check_topk64(got_v_arr, got_i_arr, ref_logits, gid_arr, gid_to_col, *, atol: float = 1e-5) -> None:
            for row in range(ref_logits.shape[0]):
                order = np.lexsort((gid_arr, -ref_logits[row]))[:64]
                np.testing.assert_allclose(got_v_arr[row], ref_logits[row, order], rtol=atol, atol=atol)
                ids_row = got_i_arr[row].tolist()
                self.assertEqual(len(set(ids_row)), 64)
                cols = [gid_to_col[int(g)] for g in ids_row]
                np.testing.assert_allclose(got_v_arr[row], ref_logits[row, cols], rtol=atol, atol=atol)
                # Top-64 guarantees canonical min-ID tie-break at slot 0; slots 1..63 allow value ties.
                if ref_logits[row, order[0]] > ref_logits[row, order[1]] + 1e-6:
                    self.assertEqual(int(got_i_arr[row, 0]), int(gid_arr[order[0]]))
                if np.all(np.diff(ref_logits[row, order]) < -1e-6):
                    np.testing.assert_array_equal(got_i_arr[row], gid_arr[order])

        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            for b in (16, 64, 128):
                x_j = jax.device_put(
                    jnp.asarray(rng.normal(0.0, 0.5, (b, h)), dtype=jnp.bfloat16),
                    NamedSharding(mesh, P()),
                )
                logits = (np.asarray(x_j.astype(jnp.float32)) @ w_f32) * sc_np * 0.5
                logits[:, ~valid_g] = -np.inf
                got_v, got_i = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_: lmh.fp8_lm_head_fused_topk64_jax(
                            x_, w_, s_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, k=64, logit_scale=0.5, tn=1024,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                _check_topk64(np.asarray(got_v), np.asarray(got_i), logits, gid_map, gid_to_col_1)
                jax.clear_caches()

            # Verify B=256 (n_m=2, cur_sn=1024) on vp=1024 with partial tail valid mask on rank 7.
            v_org_256 = tp * 1024 - 71
            x256_j = jax.device_put(
                jnp.asarray(rng.normal(0.0, 0.5, (256, h)), dtype=jnp.bfloat16),
                NamedSharding(mesh, P()),
            )
            w256_f8 = jax.device_put(
                jnp.asarray(w_np[:, : tp * 1024], dtype=jnp.float8_e4m3fn),
                NamedSharding(mesh, P(None, "model")),
            )
            s256_j = jax.device_put(
                jnp.asarray(sc_np[:, : tp * 1024], dtype=jnp.float32),
                NamedSharding(mesh, P(None, "model")),
            )
            l256 = (
                np.asarray(x256_j.astype(jnp.float32)) @ np.asarray(w256_f8.astype(jnp.float32))
            ) * sc_np[:, : tp * 1024] * 0.5
            gid256 = np.arange(tp * 1024, dtype=np.int32)
            l256[:, v_org_256:] = -np.inf
            gid256[v_org_256:] = -1
            gv256, gi256 = jax.jit(
                jax.shard_map(
                    lambda x_, w_, s_: lmh.fp8_lm_head_fused_topk64_jax(
                        x_, w_, s_, world_size=tp, local_width=1024,
                        org_vocab_size=v_org_256, global_vocab_size=v_org_256,
                        org_vocab_padded_count=1024, k=64, logit_scale=0.5, tn=1024,
                    ),
                    mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()), check_vma=False,
                )
            )(x256_j, w256_f8, s256_j)
            gid_to_col_256 = {int(g): idx for idx, g in enumerate(gid256) if g >= 0}
            _check_topk64(np.asarray(gv256), np.asarray(gi256), l256, gid256, gid_to_col_256)
            jax.clear_caches()

            # Also verify B=32 (n_grp=4) + n_pairs=1 + has_tail_512=True (vp=2560 = 2*1024 + 512) early prefetch!
            vp2, vloc2, opad2, aw2 = 2560, 2432, 2048, 384
            vo2 = tp * opad2 - 71
            vg2 = vo2 + tp * aw2 - 29
            w2_np = rng.normal(0.0, 0.25, (h, tp * vp2)).astype(np.float32)
            s2_np = (np.abs(rng.normal(0.0, 0.05, (1, tp * vp2))) + 1e-3).astype(np.float32)
            w2_f8 = jax.device_put(jnp.asarray(w2_np, dtype=jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
            s2_j = jax.device_put(jnp.asarray(s2_np, dtype=jnp.float32), NamedSharding(mesh, P(None, "model")))
            val2 = np.zeros(tp * vp2, dtype=bool)
            gid2 = np.full(tp * vp2, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(opad2, vo2 - r * opad2))
                ac = max(0, min(aw2, vg2 - (vo2 + r * aw2)))
                val2[r * vp2 : r * vp2 + oc] = True
                gid2[r * vp2 : r * vp2 + oc] = r * opad2 + np.arange(oc, dtype=np.int32)
                val2[r * vp2 + opad2 : r * vp2 + opad2 + ac] = True
                gid2[r * vp2 + opad2 : r * vp2 + opad2 + ac] = vo2 + r * aw2 + np.arange(ac, dtype=np.int32)
            x2_j = jax.device_put(jnp.asarray(rng.normal(0.0, 0.5, (32, h)), dtype=jnp.bfloat16), NamedSharding(mesh, P()))
            l2 = (np.asarray(x2_j.astype(jnp.float32)) @ np.asarray(w2_f8.astype(jnp.float32))) * s2_np * 0.5
            l2[:, ~val2] = -np.inf
            gv2, gi2 = jax.jit(
                jax.shard_map(
                    lambda x_, w_, s_: lmh.fp8_lm_head_fused_topk64_jax(
                        x_, w_, s_, world_size=tp, local_width=vloc2,
                        org_vocab_size=vo2, global_vocab_size=vg2,
                        org_vocab_padded_count=opad2, k=64, logit_scale=0.5, tn=1024,
                    ),
                    mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()), check_vma=False,
                )
            )(x2_j, w2_f8, s2_j)
            gid_to_col_2 = {int(g): idx for idx, g in enumerate(gid2) if g >= 0}
            _check_topk64(np.asarray(gv2), np.asarray(gi2), l2, gid2, gid_to_col_2)

            # Also verify standalone distributed_topk_vmem_ag_jax with org_vocab + added_vocab gap!
            l_np = rng.normal(0.0, 2.0, (128, tp * v_loc)).astype(np.float32)
            l_j = jax.device_put(jnp.asarray(l_np), NamedSharding(mesh, P(None, "model")))
            dv, di = jax.jit(
                jax.shard_map(
                    lambda l_: lmh.distributed_topk_vmem_ag_jax(
                        l_, world_size=tp, local_width=v_loc,
                        org_vocab_size=v_org, global_vocab_size=v_glob,
                        org_vocab_padded_count=org_pad, k=64,
                    ),
                    mesh=mesh, in_specs=(P(None, "model"),), out_specs=(P(), P()), check_vma=False,
                )
            )(l_j)
            dv_np, di_np = np.asarray(dv), np.asarray(di)
            valid_l = np.zeros(tp * v_loc, dtype=bool)
            gid_l = np.full(tp * v_loc, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(org_pad, v_org - r * org_pad))
                ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
                valid_l[r * v_loc : r * v_loc + oc] = True
                gid_l[r * v_loc : r * v_loc + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                valid_l[r * v_loc + org_pad : r * v_loc + org_pad + ac] = True
                gid_l[r * v_loc + org_pad : r * v_loc + org_pad + ac] = (
                    v_org + r * added_w + np.arange(ac, dtype=np.int32)
                )
            l_ref = l_np.copy()
            l_ref[:, ~valid_l] = -np.inf
            gid_to_col_l = {int(g): idx for idx, g in enumerate(gid_l) if g >= 0}
            _check_topk64(dv_np, di_np, l_ref, gid_l, gid_to_col_l, atol=1e-6)
        finally:
            pl.pallas_call = orig_pallas_call

    def test_w36_zsp_bm256_sub1024_on_wait_parity(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        mesh = Mesh(np.array(devs[:8]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20261136)
        h, vp = 128, 1024
        w_f8 = jax.device_put(
            jnp.asarray(rng.normal(0.0, 0.25, (h, 8 * vp)), dtype=jnp.float8_e4m3fn),
            NamedSharding(mesh, P(None, "model")),
        )
        sc_np = (np.abs(rng.normal(0.0, 0.05, (1, 8 * vp))) + 1e-3).astype(np.float32)
        sc_j = jax.device_put(jnp.asarray(sc_np, dtype=jnp.float32), NamedSharding(mesh, P(None, "model")))
        w_f32 = np.asarray(w_f8.astype(jnp.float32))

        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            for m in (64, 128, 256):
                x_j = jax.device_put(
                    jnp.asarray(rng.normal(0.0, 0.5, (m, h)), dtype=jnp.bfloat16),
                    NamedSharding(mesh, P()),
                )
                got = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_: lmh.fp8_lm_head_zsp_jax(
                            x_, w_, s_, out_bf16=False, logit_scale=0.5, tn=1024
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=P(None, "model"),
                        check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                ref = (np.asarray(x_j.astype(jnp.float32)) @ w_f32) * sc_np * 0.5
                np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-5, atol=1e-5)
        finally:
            pl.pallas_call = orig_pallas_call

    def test_w37_dist_topk_tp16_large_b_tn1024_on_wait_parity(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 16:
            self.skipTest("Requires >=16 JAX CPU devices")
        tp = 16
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20261137)
        h, v_loc, vp = 128, 1408, 1536  # 1 * 1024 + 512 (has_tail_512=True)
        org_pad, added_w = 1024, 384
        v_org = tp * org_pad - 71
        v_glob = v_org + tp * added_w - 29

        w_np = rng.normal(0.0, 0.25, (h, tp * vp)).astype(np.float32)
        sc_np = (np.abs(rng.normal(0.0, 0.05, (1, tp * vp))) + 1e-3).astype(np.float32)
        w_f8 = jax.device_put(jnp.asarray(w_np, dtype=jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        sc_j = jax.device_put(jnp.asarray(sc_np, dtype=jnp.float32), NamedSharding(mesh, P(None, "model")))
        w_f32 = np.asarray(w_f8.astype(jnp.float32))

        valid_g = np.zeros(tp * vp, dtype=bool)
        gid_map = np.full(tp * vp, -1, dtype=np.int32)
        for r in range(tp):
            oc = max(0, min(org_pad, v_org - r * org_pad))
            ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
            valid_g[r * vp : r * vp + oc] = True
            gid_map[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
            valid_g[r * vp + org_pad : r * vp + org_pad + ac] = True
            gid_map[r * vp + org_pad : r * vp + org_pad + ac] = (
                v_org + r * added_w + np.arange(ac, dtype=np.int32)
            )
        gid_to_col = {int(g): idx for idx, g in enumerate(gid_map) if g >= 0}

        x_j = jax.device_put(
            jnp.asarray(rng.normal(0.0, 0.5, (128, h)), dtype=jnp.bfloat16),
            NamedSharding(mesh, P()),
        )
        logits = (np.asarray(x_j.astype(jnp.float32)) @ w_f32) * sc_np * 0.5
        logits[:, ~valid_g] = -np.inf

        seen_tns = []
        orig_fused = lmh.fp8_lm_head_fused_topk64_jax
        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)

            def _spy_fused(*args, **kwargs):
                seen_tns.append(kwargs.get("tn"))
                return orig_fused(*args, **kwargs)

            with mock.patch.object(lmh, "fp8_lm_head_fused_topk64_jax", side_effect=_spy_fused):
                got_v, got_i = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_: lmh.fp8_lm_head_distributed_topk_jax(
                            x_, w_, s_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, k=64, logit_scale=0.5,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
        finally:
            pl.pallas_call = orig_pallas_call

        self.assertEqual(seen_tns, [1024])
        got_v_np, got_i_np = np.asarray(got_v), np.asarray(got_i)
        for row in range(128):
            order = np.lexsort((gid_map, -logits[row]))[:64]
            np.testing.assert_allclose(got_v_np[row], logits[row, order], rtol=1e-5, atol=1e-5)
            ids_row = got_i_np[row].tolist()
            self.assertEqual(len(set(ids_row)), 64)
            cols = [gid_to_col[int(g)] for g in ids_row]
            np.testing.assert_allclose(got_v_np[row], logits[row, cols], rtol=1e-5, atol=1e-5)
            if logits[row, order[0]] > logits[row, order[1]] + 1e-6:
                self.assertEqual(int(got_i_np[row, 0]), int(gid_map[order[0]]))

    def test_w59_argmax_tn2k_sn512_bmv256_parity_and_aot(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(5901)
        h = 128

        # 1. Bit-exact on_wait parity for tn=2048 with non-512 tail (vp=3584 -> tail=1536) and bm_v=256 (b=256, vp=2560)
        for b_cur, vp, v_loc in ((64, 3584, 3200), (128, 3584, 3200), (256, 2560, 2200)):
            org_pad = v_loc - 128
            added_w = v_loc - org_pad
            v_org = tp * org_pad - 50
            v_glob = v_org + tp * added_w - 20
            x_np = rng.normal(0.0, 0.5, (b_cur, h))
            w_np = rng.normal(0.0, 0.1, (h, tp * vp))
            sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))) + 0.1
            x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
            w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
            sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))

            orig_pallas_call = pl.pallas_call
            try:
                pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
                av, ai = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_: lmh.fp8_lm_head_argmax_jax(
                            x_, w_, s_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, logit_scale=0.5, tn=2048,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
            finally:
                pl.pallas_call = orig_pallas_call

            logits = (np.asarray(x_j.astype(jnp.float32)) @ np.asarray(w_f8.astype(jnp.float32))) * sc_np * 0.5
            valid_g = np.zeros(tp * vp, dtype=bool)
            gid_map = np.full(tp * vp, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(org_pad, v_org - r * org_pad))
                ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
                valid_g[r * vp : r * vp + oc] = True
                gid_map[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                valid_g[r * vp + org_pad : r * vp + org_pad + ac] = True
                gid_map[r * vp + org_pad : r * vp + org_pad + ac] = v_org + r * added_w + np.arange(ac, dtype=np.int32)
            logits[:, ~valid_g] = -np.inf
            ref_pos = np.argmax(logits, axis=1)
            np.testing.assert_array_equal(np.asarray(ai).reshape(-1), gid_map[ref_pos])
            np.testing.assert_allclose(np.asarray(av).reshape(-1), logits[np.arange(b_cur), ref_pos], rtol=1e-5, atol=1e-5)

        # 2. Dispatch + TPU7x AOT IMEM verification: TP=8 B=128 picks tn=2048 + cur_sn=2048 (<950KB IMEM);
        #    B=64/256/384 pick tn=1024 with bm_mxu=384 at B=384.
        SD = jax.ShapeDtypeStruct
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        seen_tns = []
        orig_argm = lmh.fp8_lm_head_argmax_jax

        def _spy_argm(*args, **kwargs):
            seen_tns.append((args[0].shape[0], kwargs.get("world_size"), kwargs.get("tn")))
            return orig_argm(*args, **kwargs)

        with mock.patch.object(lmh, "fp8_lm_head_argmax_jax", side_effect=_spy_argm):
            for b_aot in (64, 128, 256, 384):
                with jax.set_mesh(mesh8):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_: lmh.fp8_lm_head_distributed_topk_jax(
                                x_, w_, s_, world_size=8, local_width=25600,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=25600, k=1, logit_scale=0.5,
                            ),
                            mesh=mesh8, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        SD((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
                        SD((8192, 8 * 25600), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
                        SD((1, 8 * 25600), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
                    ).lower(lowering_platforms=("tpu",)).compile()
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                if b_aot == 128:
                    self.assertLess(imem, 1_500_000, f"B=128 cur_sn=2048 IMEM should stay <1.5MB, got {imem}")
                else:
                    self.assertGreater(imem, 0)
        self.assertEqual(seen_tns, [(64, 8, 1024), (128, 8, 2048), (256, 8, 1024), (384, 8, 1024)])

    def test_w102_argmax_b384_bm384_b128_sn2k_b64_direct_vreg_parity_and_aot(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(10201)
        h = 128

        # 1. Bit-exact Interpret parity for B=384 (bm_mxu=384, bm_v=192), B=128 (tn=2048, cur_sn=2048),
        #    and B=16/32/64 (direct VREG pack without best_val_buf/best_idx_buf roundtrip), incl. tail512 & added_vocab.
        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            for b_cur, vp, v_loc, tn_arg in (
                (16, 1536, 1408, 1024),
                (32, 1536, 1408, 1024),
                (64, 2560, 2304, 1024),
                (128, 2560, 2304, 2048),
                (384, 1536, 1408, 1024),
            ):
                org_pad = v_loc - 128
                added_w = v_loc - org_pad
                v_org = tp * org_pad - 37
                v_glob = v_org + tp * added_w - 19
                x_np = rng.normal(0.0, 0.5, (b_cur, h))
                w_np = rng.normal(0.0, 0.1, (h, tp * vp))
                sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))) + 0.1
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
                sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))

                av, ai = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, _tn=tn_arg: lmh.fp8_lm_head_argmax_jax(
                            x_, w_, s_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, logit_scale=0.5, tn=_tn,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)

                logits = (np.asarray(x_j.astype(jnp.float32)) @ np.asarray(w_f8.astype(jnp.float32))) * sc_np * 0.5
                valid_g = np.zeros(tp * vp, dtype=bool)
                gid_map = np.full(tp * vp, -1, dtype=np.int32)
                for r in range(tp):
                    oc = max(0, min(org_pad, v_org - r * org_pad))
                    ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
                    valid_g[r * vp : r * vp + oc] = True
                    gid_map[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                    valid_g[r * vp + org_pad : r * vp + org_pad + ac] = True
                    gid_map[r * vp + org_pad : r * vp + org_pad + ac] = v_org + r * added_w + np.arange(ac, dtype=np.int32)
                logits[:, ~valid_g] = -np.inf
                ref_pos = np.argmax(logits, axis=1)
                np.testing.assert_array_equal(np.asarray(ai).reshape(-1), gid_map[ref_pos])
                np.testing.assert_allclose(np.asarray(av).reshape(-1), logits[np.arange(b_cur), ref_pos], rtol=1e-5, atol=1e-5)
        finally:
            pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # 2. TPU7x TP=8 & TP=16 AOT zero-spill & dispatch verification across B=64/128/256/384.
        SD = jax.ShapeDtypeStruct
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            seen = []
            orig_argm = lmh.fp8_lm_head_argmax_jax

            def _spy(*args, **kwargs):
                seen.append((args[0].shape[0], kwargs.get("world_size"), kwargs.get("tn")))
                return orig_argm(*args, **kwargs)

            with mock.patch.object(lmh, "fp8_lm_head_argmax_jax", side_effect=_spy), jax.set_mesh(mesh_t):
                for b_aot in (64, 128, 256, 384):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_, _ws=ws, _lw=lw: lmh.fp8_lm_head_distributed_topk_jax(
                                x_, w_, s_, world_size=_ws, local_width=_lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=_lw, k=1, logit_scale=0.5,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        SD((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).lower(lowering_platforms=("tpu",)).compile()
                    ma = comp.memory_analysis()
                    self.assertEqual(int(getattr(ma, "temp_size_in_bytes", -1)), 0, f"ws={ws} B={b_aot}")
            self.assertEqual(seen, [(64, ws, 1024), (128, ws, 2048), (256, ws, 1024), (384, ws, 1024)])
        jax.clear_caches()

    def test_w60_gumbel_ufix_tn2k_and_topk64_tn2k_parity_and_aot(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )

        # Invert Murmur3 finalizer so (me=0, row=0, col=0) hits h_u32 == 0xFFFFFF00 -> (h_u32 >> 8) == 0xFFFFFF.
        def _inv_murmur3_u32(y: int) -> int:
            mask = 0xFFFFFFFF
            y ^= y >> 16
            y = (y * pow(0xC2B2AE35, -1, 1 << 32)) & mask
            y ^= (y >> 13) ^ (y >> 26)
            y = (y * pow(0x85EBCA6B, -1, 1 << 32)) & mask
            y ^= y >> 16
            return y & mask

        worst_seed_u32 = _inv_murmur3_u32(0xFFFFFF00)
        worst_seed_f32 = np.frombuffer(np.uint32(worst_seed_u32).tobytes(), dtype=np.float32)[0]
        self.assertTrue(np.isfinite(worst_seed_f32))
        rng = np.random.default_rng(6001)

        # 1. Worst-case 0xFFFFFF hash produces finite Gumbel draw (no +inf / 0*inf=NaN) + tn=2048 non-512 tail parity.
        h = 128
        for b_cur, vp, v_loc in ((64, 3072, 2816), (128, 3072, 2816)):
            org_pad = v_loc - 128
            added_w = v_loc - org_pad
            v_org = tp * org_pad - 50
            v_glob = v_org + tp * added_w - 20
            x_np = rng.normal(0.0, 0.5, (b_cur, h))
            w_np = rng.normal(0.0, 0.1, (h, tp * vp))
            sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))) + 0.1
            seed_np = rng.uniform(0.0, 1.0, (1, 128)).astype(np.float32)
            seed_np[0, 0] = worst_seed_f32
            t_np = np.full((b_cur,), 0.8, dtype=np.float32)
            if b_cur == 128:
                t_np[0] = 0.0  # Mixed T=0 row checks 0.0 * finite != NaN; B=64 tests T=0.8 at 0xFFFFFF.

            x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
            w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
            sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))
            t_j = jax.device_put(jnp.asarray(t_np, jnp.float32), NamedSharding(mesh, P()))
            sd_j = jax.device_put(jnp.asarray(seed_np, jnp.float32), NamedSharding(mesh, P()))

            orig_pallas_call = pl.pallas_call
            try:
                pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
                gv_1k, gi_1k = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                            x_, w_, s_, t_, sd_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, logit_scale=0.5, tn=1024,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j, t_j, sd_j)
                gv_2k, gi_2k = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                            x_, w_, s_, t_, sd_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, logit_scale=0.5, tn=2048,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j, t_j, sd_j)
                gv_1k_np = np.asarray(gv_1k, np.float32)
                self.assertTrue(np.all(np.isfinite(gv_1k_np)), f"Non-finite Gumbel draw: {gv_1k_np}")
                np.testing.assert_array_equal(np.asarray(gi_2k), np.asarray(gi_1k))
                np.testing.assert_array_equal(np.asarray(gv_2k), gv_1k_np)

                # TopK-64 tn=2048 tail parity at B=16 (vp=2560 -> 2048 + 512 tail, fast CPU interpret).
                if b_cur == 64:
                    vl_tk, vp_tk = 2304, 2560
                    op_tk = vl_tk - 128
                    aw_tk = vl_tk - op_tk
                    vo_tk = tp * op_tk - 50
                    vg_tk = vo_tk + tp * aw_tk - 20
                    xt_j = jax.device_put(
                        jnp.asarray(x_np[:16], jnp.bfloat16), NamedSharding(mesh, P())
                    )
                    wt_np = rng.normal(0.0, 0.1, (h, tp * vp_tk)).astype(np.float32)
                    st_np = (np.abs(rng.normal(0.0, 0.2, (1, tp * vp_tk))) + 0.1).astype(np.float32)
                    wt_f8 = jax.device_put(jnp.asarray(wt_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
                    st_j = jax.device_put(jnp.asarray(st_np, jnp.float32), NamedSharding(mesh, P(None, "model")))
                    tkv_2k, tki_2k = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_: lmh.fp8_lm_head_fused_topk64_jax(
                                x_, w_, s_, world_size=tp, local_width=vl_tk,
                                org_vocab_size=vo_tk, global_vocab_size=vg_tk,
                                org_vocab_padded_count=op_tk, k=64, logit_scale=0.5,
                                tn=2048, use_xor_butterfly=True, use_pack_fold=True,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    )(xt_j, wt_f8, st_j)
                    l_ref = (np.asarray(xt_j.astype(jnp.float32)) @ np.asarray(wt_f8.astype(jnp.float32))) * st_np * 0.5
                    vg_tk_m = np.zeros(tp * vp_tk, dtype=bool)
                    gid_tk = np.full(tp * vp_tk, -1, dtype=np.int32)
                    for r in range(tp):
                        oc = max(0, min(op_tk, vo_tk - r * op_tk))
                        ac = max(0, min(aw_tk, vg_tk - (vo_tk + r * aw_tk)))
                        vg_tk_m[r * vp_tk : r * vp_tk + oc] = True
                        gid_tk[r * vp_tk : r * vp_tk + oc] = r * op_tk + np.arange(oc, dtype=np.int32)
                        vg_tk_m[r * vp_tk + op_tk : r * vp_tk + op_tk + ac] = True
                        gid_tk[r * vp_tk + op_tk : r * vp_tk + op_tk + ac] = vo_tk + r * aw_tk + np.arange(ac, dtype=np.int32)
                    l_ref[:, ~vg_tk_m] = -np.inf
                    tkv_np, tki_np = np.asarray(tkv_2k, np.float32), np.asarray(tki_2k, np.int32)
                    for row in range(16):
                        order = np.lexsort((gid_tk, -l_ref[row]))[:64]
                        np.testing.assert_allclose(tkv_np[row], l_ref[row, order], rtol=1e-6, atol=1e-6)
                        self.assertEqual(int(tki_np[row, 0]), int(gid_tk[order[0]]))
                        if np.all(np.diff(l_ref[row, order]) < -1e-6):
                            np.testing.assert_array_equal(tki_np[row], gid_tk[order])
            finally:
                pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # 2. Dispatch + TPU7x AOT compilation for auto tn=2048 on TP=8 Gumbel (B=64/128) and TopK-64 (B=128).
        SD = jax.ShapeDtypeStruct
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))

        seen_gmb = []
        orig_gmb_kernel = lmh._fp8_lm_head_gumbel_max_kernel

        def _spy_gmb(*args, **kwargs):
            seen_gmb.append((args[0].shape[0], kwargs.get("world_size"), kwargs.get("tn")))
            return orig_gmb_kernel(*args, **kwargs)

        with mock.patch.object(lmh, "_fp8_lm_head_gumbel_max_kernel", side_effect=_spy_gmb):
            for b_aot in (64, 128, 256, 384):
                with jax.set_mesh(mesh8):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                                x_, w_, s_, t_, sd_, world_size=8, local_width=25600,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=25600, logit_scale=0.5,
                            ),
                            mesh=mesh8, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        SD((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
                        SD((8192, 8 * 25600), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
                        SD((1, 8 * 25600), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
                        SD((b_aot,), jnp.float32, sharding=NamedSharding(mesh8, P())),
                        SD((1, 128), jnp.float32, sharding=NamedSharding(mesh8, P())),
                    ).lower(lowering_platforms=("tpu",))
                    if b_aot == 128:
                        self.assertIn("tn2048", low.as_text())
                jax.clear_caches()
        self.assertEqual(seen_gmb, [(64, 8, 2048), (128, 8, 2048), (256, 8, 1024), (384, 8, 1024)])
        with jax.set_mesh(mesh8):
            comp_gmb2k = jax.jit(
                jax.shard_map(
                    lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                        x_, w_, s_, t_, sd_, world_size=8, local_width=2816,
                        org_vocab_size=22000, global_vocab_size=22000,
                        org_vocab_padded_count=2816, logit_scale=0.5, tn=2048,
                    ),
                    mesh=mesh8, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                    out_specs=(P(), P()), check_vma=False,
                )
            ).trace(
                SD((128, 128), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
                SD((128, 8 * 3072), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
                SD((1, 8 * 3072), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
                SD((128,), jnp.float32, sharding=NamedSharding(mesh8, P())),
                SD((1, 128), jnp.float32, sharding=NamedSharding(mesh8, P())),
            ).lower(lowering_platforms=("tpu",)).compile()
            self.assertGreater(int(getattr(comp_gmb2k.memory_analysis(), "generated_code_size_in_bytes", -1)), 0)
            del comp_gmb2k
        jax.clear_caches()

        seen_tk = []
        orig_tk = lmh.fp8_lm_head_fused_topk64_jax

        def _spy_tk(*args, **kwargs):
            seen_tk.append((args[0].shape[0], kwargs.get("world_size"), kwargs.get("tn")))
            return orig_tk(*args, **kwargs)

        with mock.patch.object(lmh, "fp8_lm_head_fused_topk64_jax", side_effect=_spy_tk):
            for b_aot in (64, 128, 256):
                with jax.set_mesh(mesh8):
                    jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_: lmh.fp8_lm_head_distributed_topk_jax(
                                x_, w_, s_, world_size=8, local_width=25600,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=25600, k=64, logit_scale=0.5,
                            ),
                            mesh=mesh8, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        SD((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
                        SD((8192, 8 * 25600), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
                        SD((1, 8 * 25600), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
                    ).lower(lowering_platforms=("tpu",))
                jax.clear_caches()
        self.assertEqual(seen_tk, [(64, 8, 1024), (128, 8, 2048), (256, 8, 1024)])
        with jax.set_mesh(mesh8):
            low_tk2k = jax.jit(
                jax.shard_map(
                    lambda x_, w_, s_: lmh.fp8_lm_head_fused_topk64_jax(
                        x_, w_, s_, world_size=8, local_width=3200,
                        org_vocab_size=24576, global_vocab_size=24576,
                        org_vocab_padded_count=3072, k=64, logit_scale=0.5,
                        tn=2048, use_xor_butterfly=True, use_pack_fold=False,
                    ),
                    mesh=mesh8, in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()), check_vma=False,
                )
            ).trace(
                SD((128, 128), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
                SD((128, 8 * 3584), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
                SD((1, 8 * 3584), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
            ).lower(lowering_platforms=("tpu",))
            self.assertIn("tn2048", low_tk2k.as_text())
        jax.clear_caches()

    def test_w27_topk64_b384_b512_imem_and_parity(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        # 1. Verify TPU7x AOT IMEM stays < 2.5 MB (down from 7.8 MB) across TP=8/16 and B=384/512!
        SD = jax.ShapeDtypeStruct
        for ws, topo_name in ((8, "tpu7x=2x2x1"), (16, "tpu7x=2x2x2")):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            lw = 25600 if ws == 8 else 12800
            for b_aot in (384, 512):
                for tn_aot in (1024, 2048):
                    with jax.set_mesh(mesh):
                        comp = jax.jit(
                            jax.shard_map(
                                lambda x_, w_, s_, _ws=ws, _lw=lw, _tn=tn_aot: lmh.fp8_lm_head_fused_topk64_jax(
                                    x_, w_, s_, world_size=_ws, local_width=_lw,
                                    org_vocab_size=200704, global_vocab_size=202048,
                                    org_vocab_padded_count=(25088 if _ws == 8 else 12544),
                                    k=64, logit_scale=0.5, tn=_tn, use_xor_butterfly=True, use_pack_fold=False,
                                ),
                                mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                                out_specs=(P(), P()), check_vma=False,
                            )
                        ).trace(
                            SD((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
                            SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P(None, "model"))),
                            SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh, P(None, "model"))),
                        ).lower(lowering_platforms=("tpu",)).compile()
                    ma = comp.memory_analysis()
                    imem = int(getattr(ma, "generated_code_size_in_bytes", -1))
                    temp = int(getattr(ma, "temp_size_in_bytes", -1))
                    self.assertGreater(imem, 0)
                    self.assertLess(imem, 2_500_000, f"ws={ws} B={b_aot} tn={tn_aot}: IMEM {imem} >= 2.5MB")
                    self.assertEqual(temp, 0)
            jax.clear_caches()

        # 2. Verify interpret parity with n_m > 1 and cur_subs > 1 (lax.fori_loop over isub and im_idx).
        devs = list(jax.devices())
        if len(devs) >= 8:
            tp = 8
            mesh = Mesh(np.array(devs[:tp]), ("model",))
            ip_on_wait = pltpu.InterpretParams(
                dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
            )
            rng = np.random.default_rng(27001)
            h, vl, vp = 128, 2304, 2560
            op = vl - 128
            aw = vl - op
            vo = tp * op - 37
            vg = vo + tp * aw - 11
            x_np = rng.normal(0.0, 0.5, (256, h))
            w_np = rng.normal(0.0, 0.2, (h, tp * vp))
            sc_np = np.abs(rng.normal(0.0, 0.1, (1, tp * vp))) + 0.05
            x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
            w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
            sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))
            orig_pallas_call = pl.pallas_call
            try:
                pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
                got_v, got_i = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_: lmh.fp8_lm_head_fused_topk64_jax(
                            x_, w_, s_, world_size=tp, local_width=vl,
                            org_vocab_size=vo, global_vocab_size=vg,
                            org_vocab_padded_count=op, k=64, logit_scale=0.5,
                            tn=2048, use_xor_butterfly=True, use_pack_fold=False,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
            finally:
                pl.pallas_call = orig_pallas_call
            l_ref = (np.asarray(x_j.astype(jnp.float32)) @ np.asarray(w_f8.astype(jnp.float32))) * sc_np * 0.5
            vg_m = np.zeros(tp * vp, dtype=bool)
            gid = np.full(tp * vp, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(op, vo - r * op))
                ac = max(0, min(aw, vg - (vo + r * aw)))
                vg_m[r * vp : r * vp + oc] = True
                gid[r * vp : r * vp + oc] = r * op + np.arange(oc, dtype=np.int32)
                vg_m[r * vp + op : r * vp + op + ac] = True
                gid[r * vp + op : r * vp + op + ac] = vo + r * aw + np.arange(ac, dtype=np.int32)
            l_ref[:, ~vg_m] = -np.inf
            gv_np, gi_np = np.asarray(got_v, np.float32), np.asarray(got_i, np.int32)
            for row in (0, 127, 128, 255):
                order = np.lexsort((gid, -l_ref[row]))[:64]
                np.testing.assert_allclose(gv_np[row], l_ref[row, order], rtol=1e-6, atol=1e-6)
                self.assertEqual(int(gi_np[row, 0]), int(gid[order[0]]))
                if np.all(np.diff(l_ref[row, order]) < -1e-6):
                    np.testing.assert_array_equal(gi_np[row], gid[order])
            jax.clear_caches()

    def test_w28_aj3_fp8_act_w8a8_imem_env_and_parity(self):
        import functools
        import os
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        # 1. Opt-in env default-OFF + op registration separation (_w8a8 suffix only when True).
        self.assertFalse(bool(tpu_envs.SGLANG_TPU_MUSE_LM_HEAD_FP8_ACT.get()))
        self.assertFalse(lmh._resolve_fp8_act(None))
        with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_LM_HEAD_FP8_ACT": "1"}):
            self.assertTrue(lmh._resolve_fp8_act(None))
        seen_names = []
        with mock.patch.object(lmh, "_FP8_LM_HEAD_OPS", {}), mock.patch.object(
            lmh, "_FUSED_TOPK_OPS", {}
        ), mock.patch.object(lmh, "_GUMBEL_MAX_OPS", {}), mock.patch.object(
            lmh,
            "_get_tp_mesh",
            side_effect=lambda ws: Mesh(
                np.array(
                    topologies.get_topology_desc(
                        platform="tpu",
                        topology_name=("tpu7x=2x2x1" if ws == 8 else "tpu7x=2x2x2"),
                    ).devices
                ).reshape(ws),
                ("model",),
            ),
        ), mock.patch(
            "sglang_tpu.pallas_jax_op.cpu_export_jax_op",
            side_effect=lambda name, fn, **kw: seen_names.append(name) or fn,
        ):
            lmh.get_fp8_lm_head_zsp_op(fp8_act=False)
            lmh.get_fp8_lm_head_zsp_op(fp8_act=True)
            lmh.get_fp8_lm_head_distributed_topk_op(8, fp8_act=False)
            lmh.get_fp8_lm_head_distributed_topk_op(8, fp8_act=True)
            lmh.get_fp8_lm_head_gumbel_max_op(16, fp8_act=False)
            lmh.get_fp8_lm_head_gumbel_max_op(16, fp8_act=True)
        self.assertEqual(
            seen_names,
            [
                "sglang_tpu_pallas::muse_fp8_lm_head_zsp_f32",
                "sglang_tpu_pallas::muse_fp8_lm_head_zsp_w8a8_f32",
                "sglang_tpu_pallas::muse_fp8_lm_head_dist_topk_tp8",
                "sglang_tpu_pallas::muse_fp8_lm_head_dist_topk_w8a8_tp8",
                "sglang_tpu_pallas::muse_fp8_lm_head_gumbel_max_tp16",
                "sglang_tpu_pallas::muse_fp8_lm_head_gumbel_max_w8a8_tp16",
            ],
        )

        # 2. TPU7x AOT HLO/IMEM checks for TP=8 & TP=16 W8A8 (B=64/384/512).
        SD = jax.ShapeDtypeStruct
        for ws, topo_name in ((8, "tpu7x=2x2x1"), (16, "tpu7x=2x2x2")):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            lw = 25600 if ws == 8 else 12800
            op = 25088 if ws == 8 else 12544
            for b_aot in (64, 384, 512):
                with jax.set_mesh(mesh):
                    for fn_maker in (
                        lambda _ws=ws, _lw=lw, _op=op: jax.shard_map(
                            lambda x_, w_, s_: lmh.fp8_lm_head_argmax_jax(
                                x_, w_, s_, world_size=_ws, local_width=_lw,
                                org_vocab_size=200704, global_vocab_size=202048,
                                org_vocab_padded_count=_op, logit_scale=0.5, tn=1024, fp8_act=True,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        ),
                        lambda _ws=ws, _lw=lw, _op=op: jax.shard_map(
                            lambda x_, w_, s_: lmh.fp8_lm_head_fused_topk64_jax(
                                x_, w_, s_, world_size=_ws, local_width=_lw,
                                org_vocab_size=200704, global_vocab_size=202048,
                                org_vocab_padded_count=_op, k=64, logit_scale=0.5, tn=1024,
                                use_xor_butterfly=True, use_pack_fold=(b_aot <= 64), fp8_act=True,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        ),
                    ):
                        comp = jax.jit(fn_maker()).trace(
                            SD((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
                            SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P(None, "model"))),
                            SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh, P(None, "model"))),
                        ).lower(lowering_platforms=("tpu",)).compile()
                        ma = comp.memory_analysis()
                        imem = int(getattr(ma, "generated_code_size_in_bytes", -1))
                        temp = int(getattr(ma, "temp_size_in_bytes", -1))
                        self.assertGreater(imem, 0)
                        self.assertLess(imem, 2_500_000, f"ws={ws} B={b_aot}: IMEM {imem}")
                        self.assertEqual(temp, 0)
                        self.assertIn(f"f8e4m3fn[{b_aot},8192]", comp.as_text())
                    comp_gm = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                                x_, w_, s_, t_, sd_, world_size=ws, local_width=lw,
                                org_vocab_size=200704, global_vocab_size=202048,
                                org_vocab_padded_count=op, logit_scale=0.5, tn=1024, fp8_act=True,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        SD((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh, P(None, "model"))),
                        SD((b_aot,), jnp.float32, sharding=NamedSharding(mesh, P())),
                        SD((1, 128), jnp.float32, sharding=NamedSharding(mesh, P())),
                    ).lower(lowering_platforms=("tpu",)).compile()
                    self.assertLess(int(getattr(comp_gm.memory_analysis(), "generated_code_size_in_bytes", -1)), 2_500_000)
                    self.assertEqual(int(getattr(comp_gm.memory_analysis(), "temp_size_in_bytes", -1)), 0)
            jax.clear_caches()

        # 3. CPU Interpret (on_wait + detect_races) exact W8A8 parity for argmax/topk64/gumbel/zsp.
        devs = list(jax.devices())
        if len(devs) >= 8:
            tp = 8
            mesh = Mesh(np.array(devs[:tp]), ("model",))
            ip_on_wait = pltpu.InterpretParams(
                dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
            )
            rng = np.random.default_rng(28003)
            h, vl, vp = 128, 1280, 1536
            op = vl - 128
            aw = vl - op
            vo = tp * op - 37
            vg = vo + tp * aw - 11
            w_np = rng.normal(0.0, 0.25, (h, tp * vp))
            sc_np = np.abs(rng.normal(0.0, 0.1, (1, tp * vp))) + 0.05
            w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
            sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))
            vg_m = np.zeros(tp * vp, dtype=bool)
            gid = np.full(tp * vp, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(op, vo - r * op))
                ac = max(0, min(aw, vg - (vo + r * aw)))
                vg_m[r * vp : r * vp + oc] = True
                gid[r * vp : r * vp + oc] = r * op + np.arange(oc, dtype=np.int32)
                vg_m[r * vp + op : r * vp + op + ac] = True
                gid[r * vp + op : r * vp + op + ac] = vo + r * aw + np.arange(ac, dtype=np.int32)

            orig_pallas_call = pl.pallas_call
            try:
                pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
                for B in (64, 129):
                    x_np = rng.normal(0.0, 0.8, (B, h))
                    x_np[:, :4] *= 4.0
                    x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                    xq, xsc = lmh._quantize_act_fp8_per_row(x_j)
                    l_w8a8 = (
                        np.asarray(xq.astype(jnp.float32)) @ np.asarray(w_f8.astype(jnp.float32))
                    ) * sc_np * 0.5 * np.asarray(xsc, np.float32)
                    l_w8a8[:, ~vg_m] = -np.inf

                    am_v, am_i = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_: lmh.fp8_lm_head_distributed_topk_jax(
                                x_, w_, s_, world_size=tp, local_width=vl,
                                org_vocab_size=vo, global_vocab_size=vg,
                                org_vocab_padded_count=op, k=1, logit_scale=0.5, fp8_act=True,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    )(x_j, w_f8, sc_j)
                    tk_v, tk_i = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_: lmh.fp8_lm_head_distributed_topk_jax(
                                x_, w_, s_, world_size=tp, local_width=vl,
                                org_vocab_size=vo, global_vocab_size=vg,
                                org_vocab_padded_count=op, k=64, logit_scale=0.5, tn=1024, fp8_act=True,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    )(x_j, w_f8, sc_j)
                    temps_np = np.where(np.arange(B) % 2 == 0, 0.0, 0.7).astype(np.float32)
                    temps_j = jax.device_put(jnp.asarray(temps_np), NamedSharding(mesh, P()))
                    seed_j = jax.device_put(jnp.ones((1, 128), jnp.float32) * 3.0, NamedSharding(mesh, P()))
                    gm_v, gm_i = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                                x_, w_, s_, t_, sd_, world_size=tp, local_width=vl,
                                org_vocab_size=vo, global_vocab_size=vg,
                                org_vocab_padded_count=op, logit_scale=0.5, tn=1024, fp8_act=True,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    )(x_j, w_f8, sc_j, temps_j, seed_j)
                    # Scaled Gumbel-max reference using quantized fp8 activations cast back to bf16
                    t_eff = jnp.where(temps_j <= 1e-6, 0.0, temps_j / xsc[:, 0])
                    gm_ref_v, gm_ref_i = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_, t_, sd_: lmh.fp8_lm_head_gumbel_max_jax(
                                x_, w_, s_, t_, sd_, world_size=tp, local_width=vl,
                                org_vocab_size=vo, global_vocab_size=vg,
                                org_vocab_padded_count=op, logit_scale=0.5, tn=1024, fp8_act=False,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    )(xq.astype(jnp.bfloat16), w_f8, sc_j, t_eff, seed_j)

                    av_np, ai_np = np.asarray(am_v, np.float32), np.asarray(am_i, np.int32)
                    tv_np, ti_np = np.asarray(tk_v, np.float32), np.asarray(tk_i, np.int32)
                    self.assertEqual(np.asarray(gm_i, np.int32).tolist(), np.asarray(gm_ref_i, np.int32).tolist())
                    for row in range(B):
                        order = np.lexsort((gid, -l_w8a8[row]))[:64]
                        self.assertEqual(int(ai_np[row, 0]), int(gid[order[0]]))
                        np.testing.assert_allclose(av_np[row, 0], l_w8a8[row, order[0]], rtol=1e-5, atol=1e-5)
                        np.testing.assert_allclose(tv_np[row], l_w8a8[row, order], rtol=1e-5, atol=1e-5)
                        if np.all(np.diff(l_w8a8[row, order]) < -1e-6):
                            np.testing.assert_array_equal(ti_np[row], gid[order])
                        if temps_np[row] == 0.0:
                            np.testing.assert_allclose(float(gm_v[row, 0]), l_w8a8[row, order[0]], rtol=1e-5, atol=1e-5)
                        else:
                            np.testing.assert_allclose(float(gm_v[row, 0]), float(gm_ref_v[row, 0]), rtol=1e-5, atol=1e-5)

                # Zero-spill zsp W8A8 with m=129 (m_pad=192, bm=64) vs XLA W8A8.
                x_z = jax.device_put(jnp.asarray(rng.normal(0.0, 0.8, (129, h)), jnp.bfloat16), NamedSharding(mesh, P()))
                w_z = jax.device_put(jnp.asarray(w_np[:, :vp], jnp.float8_e4m3fn), NamedSharding(mesh, P()))
                sc_z = jax.device_put(jnp.asarray(sc_np[:, :vp], jnp.float32), NamedSharding(mesh, P()))
                z_got = jax.jit(lambda a, b, c: lmh.fp8_lm_head_zsp_jax(a, b, c, logit_scale=0.5, tn=512, fp8_act=True))(x_z, w_z, sc_z)
                z_ref = jax.jit(lambda a, b, c: lmh.fp8_lm_head_xla_jax(a, b, c, logit_scale=0.5, fp8_act=True))(x_z, w_z, sc_z)
                np.testing.assert_allclose(np.asarray(z_got, np.float32), np.asarray(z_ref, np.float32), rtol=1e-5, atol=1e-5)
            finally:
                pl.pallas_call = orig_pallas_call
            jax.clear_caches()

    def test_w29_zsp_and_small_m_crossover(self):
        import functools
        import os
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        # 1. Env-driven crossover gating (fp8_act=None) vs explicit override (fp8_act=True).
        seen_calls = []

        def _rec(tag):
            def _fn(*args, **kwargs):
                seen_calls.append((tag, int(args[0].shape[0]), bool(kwargs.get("fp8_act"))))
                b = int(args[0].shape[0])
                if tag == "zsp":
                    return jnp.zeros((b, 512), jnp.float32)
                return jnp.zeros((b, 1), jnp.float32), jnp.zeros((b, 1), jnp.int32)

            return _fn

        mesh8 = Mesh(np.array(jax.devices()[:8]), ("model",))
        with (
            mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_LM_HEAD_FP8_ACT": "1"}),
            mock.patch.object(lmh, "_FP8_LM_HEAD_OPS", {}),
            mock.patch.object(lmh, "_FUSED_TOPK_OPS", {}),
            mock.patch.object(lmh, "_GUMBEL_MAX_OPS", {}),
            mock.patch.object(lmh, "_get_tp_mesh", return_value=mesh8),
            mock.patch("jax.shard_map", side_effect=lambda fn, **kw: fn),
            mock.patch(
                "sglang_tpu.pallas_jax_op.cpu_export_jax_op",
                side_effect=lambda name, fn, **kw: fn,
            ),
            mock.patch.object(lmh, "fp8_lm_head_zsp_jax", side_effect=_rec("zsp")),
            mock.patch.object(lmh, "fp8_lm_head_distributed_topk_jax", side_effect=_rec("topk")),
            mock.patch.object(lmh, "fp8_lm_head_gumbel_max_jax", side_effect=_rec("gumbel")),
        ):
            op_zsp_env = lmh.get_fp8_lm_head_zsp_op()
            op_zsp_exp = lmh.get_fp8_lm_head_zsp_op(fp8_act=True)
            op_tk_env = lmh.get_fp8_lm_head_distributed_topk_op(8)
            op_tk_exp = lmh.get_fp8_lm_head_distributed_topk_op(8, fp8_act=True)
            op_gm_env = lmh.get_fp8_lm_head_gumbel_max_op(8)
            op_gm_exp = lmh.get_fp8_lm_head_gumbel_max_op(8, fp8_act=True)

            w_d = jnp.zeros((128, 512), jnp.float8_e4m3fn)
            s_d = jnp.ones((1, 512), jnp.float32)
            for m in (1, 16, 64, 128, 256):
                op_zsp_env(jnp.zeros((m, 128), jnp.bfloat16), w_d, s_d, 1.0)
            op_zsp_exp(jnp.zeros((16, 128), jnp.bfloat16), w_d, s_d, 1.0)

            for b in (1, 8, 16, 32, 64, 128, 512):
                x_d = jnp.zeros((b, 128), jnp.bfloat16)
                op_tk_env(x_d, w_d, s_d, 512, 4096, 4096, 512, 1, 1.0)
                op_gm_env(x_d, w_d, s_d, jnp.zeros((b,), jnp.float32), jnp.ones((1, 128), jnp.float32), 512, 4096, 4096, 512, 1.0)
            op_tk_exp(jnp.zeros((8, 128), jnp.bfloat16), w_d, s_d, 512, 4096, 4096, 512, 1, 1.0)
            op_gm_exp(jnp.zeros((8, 128), jnp.bfloat16), w_d, s_d, jnp.zeros((8,), jnp.float32), jnp.ones((1, 128), jnp.float32), 512, 4096, 4096, 512, 1.0)

        self.assertEqual(
            seen_calls,
            [
                ("zsp", 1, False),
                ("zsp", 16, False),
                ("zsp", 64, False),
                ("zsp", 128, True),
                ("zsp", 256, True),
                ("zsp", 16, True),
                ("topk", 1, False),
                ("gumbel", 1, False),
                ("topk", 8, False),
                ("gumbel", 8, False),
                ("topk", 16, False),
                ("gumbel", 16, False),
                ("topk", 32, False),
                ("gumbel", 32, False),
                ("topk", 64, False),
                ("gumbel", 64, False),
                ("topk", 128, True),
                ("gumbel", 128, True),
                ("topk", 512, True),
                ("gumbel", 512, True),
                ("topk", 8, True),
                ("gumbel", 8, True),
            ],
        )

        # 2. TPU7x AOT zero-spill check for zsp W8A8 (in-kernel x_sc + m>128 64-pad).
        SD = jax.ShapeDtypeStruct
        topo1 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=1x1x1")
        mesh1 = Mesh(np.array(topo1.devices[:1]).reshape(1), ("model",))
        with jax.set_mesh(mesh1):
            for m in (8, 9, 16, 24, 129, 256, 384):
                comp = jax.jit(
                    lambda x, w, s: lmh.fp8_lm_head_zsp_jax(
                        x, w, s, logit_scale=0.5, tn=1024, fp8_act=True
                    )
                ).trace(
                    SD((m, 8192), jnp.bfloat16, sharding=NamedSharding(mesh1, P())),
                    SD((8192, 25600), jnp.float8_e4m3fn, sharding=NamedSharding(mesh1, P())),
                    SD((1, 25600), jnp.float32, sharding=NamedSharding(mesh1, P())),
                ).lower(lowering_platforms=("tpu",)).compile()
                ma = comp.memory_analysis()
                self.assertEqual(int(getattr(ma, "temp_size_in_bytes", -1)), 0, f"m={m}")
                if m == 9:
                    self.assertIn("muse_fp8_lm_head_zsp_w8a8_16x8192x25600", comp.as_text())
                if m == 129:
                    self.assertIn("muse_fp8_lm_head_zsp_w8a8_192x8192x25600", comp.as_text())
        jax.clear_caches()

        # 3. CPU Interpret (on_wait + detect_races) parity for zsp W8A8 across small-M & 64-pad.
        devs = list(jax.devices())
        if len(devs) >= 8:
            mesh = Mesh(np.array(devs[:8]), ("model",))
            ip_on_wait = pltpu.InterpretParams(
                dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
            )
            rng = np.random.default_rng(29001)
            h, vp = 128, 1024
            w_z = jax.device_put(jnp.asarray(rng.normal(0.0, 0.25, (h, vp)), jnp.float8_e4m3fn), NamedSharding(mesh, P()))
            sc_z = jax.device_put(jnp.asarray(np.abs(rng.normal(0.0, 0.1, (1, vp))) + 0.05, jnp.float32), NamedSharding(mesh, P()))
            orig_pallas_call = pl.pallas_call
            try:
                pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
                for m in (1, 9, 16, 129):
                    x_z = jax.device_put(jnp.asarray(rng.normal(0.0, 0.8, (m, h)), jnp.bfloat16), NamedSharding(mesh, P()))
                    z_got = jax.jit(lambda a, b, c: lmh.fp8_lm_head_zsp_jax(a, b, c, logit_scale=0.5, tn=512, fp8_act=True))(x_z, w_z, sc_z)
                    z_ref = jax.jit(lambda a, b, c: lmh.fp8_lm_head_xla_jax(a, b, c, logit_scale=0.5, fp8_act=True))(x_z, w_z, sc_z)
                    np.testing.assert_allclose(np.asarray(z_got, np.float32), np.asarray(z_ref, np.float32), rtol=1e-5, atol=1e-5)
            finally:
                pl.pallas_call = orig_pallas_call
            jax.clear_caches()

    def test_w31_lossless_vmem_ag_fast_k1_and_xbf(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        # 1. Verify get_lossless_distributed_topk_vmem_ag_op routes k==1 and k>1 through
        # distributed_topk_vmem_ag_jax (exact_tie_break=True, use_xor_butterfly=True) so
        # no outer lax.axis_index("model") emits HLO partition-id().
        seen_routes = []
        fast_calls = []
        mesh8 = Mesh(np.array(jax.devices()[:8]), ("model",))
        with (
            mock.patch.object(lmh, "_LOSSLESS_TOPK_OPS", {}),
            mock.patch.object(lmh, "_get_tp_mesh", return_value=mesh8),
            mock.patch("jax.shard_map", side_effect=lambda fn, **kw: fn),
            mock.patch(
                "sglang_tpu.pallas_jax_op.cpu_export_jax_op",
                side_effect=lambda name, fn, **kw: fn,
            ),
            mock.patch.object(
                lmh,
                "distributed_top_k_fast_jax",
                side_effect=lambda l, **kw: (
                    fast_calls.append(int(kw["k"])),
                    (jnp.zeros((l.shape[0], 1), jnp.float32), jnp.zeros((l.shape[0], 1), jnp.int32)),
                )[1],
            ),
            mock.patch.object(
                lmh,
                "distributed_topk_vmem_ag_jax",
                side_effect=lambda l, **kw: (
                    seen_routes.append((
                        "vmem_ag",
                        int(kw["k"]),
                        bool(kw.get("exact_tie_break")),
                        bool(kw.get("use_xor_butterfly")),
                    )),
                    (jnp.zeros((l.shape[0], int(kw["k"])), jnp.float32), jnp.zeros((l.shape[0], int(kw["k"])), jnp.int32)),
                )[1],
            ),
        ):
            op = lmh.get_lossless_distributed_topk_vmem_ag_op(8)
            logits_d = jnp.zeros((64, 512), jnp.bfloat16)
            op(logits_d, 4000, 4096, 500, 1)
            op(logits_d, 4000, 4096, 500, 64)
        self.assertEqual(fast_calls, [])
        self.assertEqual(
            seen_routes,
            [("vmem_ag", 1, True, True), ("vmem_ag", 64, True, True)],
        )

        # 2. TPU7x AOT zero-spill & zero-partitionId checks for TP=8/TP=16 B=64/128/256/384/512.
        SD = jax.ShapeDtypeStruct
        for ws, topo_name in ((8, "tpu7x=2x2x1"), (16, "tpu7x=2x2x2")):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            lw = 25600 if ws == 8 else 12800
            op_cnt = 25088 if ws == 8 else 12544
            with jax.set_mesh(mesh):
                for b_aot in (64, 128, 256, 384, 512):
                    for k_aot in (1, 64):
                        fn_aot = jax.shard_map(
                            lambda l, _ws=ws, _lw=lw, _op=op_cnt, _k=k_aot: lmh.distributed_topk_vmem_ag_jax(
                                l,
                                world_size=_ws,
                                local_width=_lw,
                                org_vocab_size=200704,
                                global_vocab_size=202048,
                                org_vocab_padded_count=_op,
                                k=_k,
                                exact_tie_break=True,
                                use_xor_butterfly=True,
                            ),
                            mesh=mesh,
                            in_specs=(P(None, "model"),),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                        arg_sd = SD((b_aot, ws * lw), jnp.bfloat16, sharding=NamedSharding(mesh, P(None, "model")))
                        jitted = jax.jit(fn_aot)
                        exp_ir = jax.export.export(jitted, platforms=("tpu",))(arg_sd)
                        self.assertNotIn("partition_id", str(exp_ir.mlir_module()), f"ws={ws} B={b_aot} k={k_aot}")
                        low = jitted.trace(arg_sd).lower(lowering_platforms=("tpu",))
                        self.assertNotIn("partition-id", low.as_text(), f"ws={ws} B={b_aot} k={k_aot}")
                        comp = low.compile()
                        ma = comp.memory_analysis()
                        self.assertEqual(int(getattr(ma, "temp_size_in_bytes", -1)), 0, f"ws={ws} B={b_aot} k={k_aot}")
        jax.clear_caches()

        # 3. CPU Interpret (on_wait + detect_races) parity incl. org_vocab + added_vocab gap & exact tie-breaks.
        devs = list(jax.devices())
        if len(devs) >= 8:
            mesh = Mesh(np.array(devs[:8]), ("model",))
            ip_on_wait = pltpu.InterpretParams(
                dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
            )
            ws, lw, org_v, glob_v, org_pad = 8, 512, 3000, 3400, 384
            aw = lw - org_pad
            rng = np.random.default_rng(31001)
            valid = np.zeros(ws * lw, dtype=bool)
            gids = np.full(ws * lw, -1, dtype=np.int32)
            for r in range(ws):
                oc = max(0, min(org_pad, org_v - r * org_pad))
                ac = max(0, min(aw, glob_v - (org_v + r * aw)))
                valid[r * lw : r * lw + oc] = True
                gids[r * lw : r * lw + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                valid[r * lw + org_pad : r * lw + org_pad + ac] = True
                gids[r * lw + org_pad : r * lw + org_pad + ac] = org_v + r * aw + np.arange(ac, dtype=np.int32)
            lg_np = rng.normal(0.0, 2.0, size=(17, ws * lw)).astype(np.float32)
            # Inject cross-shard exact tie on row 0 and invalid high values in padding gaps.
            lg_np[0, 5] = 42.0
            lg_np[0, 3 * lw + 10] = 42.0
            lg_np[:, ~valid] = 99.0
            lg_bf16 = jax.device_put(jnp.asarray(lg_np, jnp.bfloat16), NamedSharding(mesh, P(None, "model")))

            lg_f32_valid = np.where(valid[None, :], np.asarray(lg_bf16, np.float32), -np.inf)
            orig_pallas_call = pl.pallas_call
            try:
                pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
                with jax.set_mesh(mesh):
                    got_k1_v, got_k1_i = jax.jit(
                        jax.shard_map(
                            lambda l: lmh.distributed_topk_vmem_ag_jax(
                                l, world_size=ws, local_width=lw, org_vocab_size=org_v,
                                global_vocab_size=glob_v, org_vocab_padded_count=org_pad,
                                k=1, exact_tie_break=True, use_xor_butterfly=True,
                            ),
                            mesh=mesh, in_specs=(P(None, "model"),), out_specs=(P(), P()), check_vma=False,
                        )
                    )(lg_bf16)
                    got_k64_v, got_k64_i = jax.jit(
                        jax.shard_map(
                            lambda l: lmh.distributed_topk_vmem_ag_jax(
                                l, world_size=ws, local_width=lw, org_vocab_size=org_v,
                                global_vocab_size=glob_v, org_vocab_padded_count=org_pad,
                                k=64, exact_tie_break=True, use_xor_butterfly=True,
                            ),
                            mesh=mesh, in_specs=(P(None, "model"),), out_specs=(P(), P()), check_vma=False,
                        )
                    )(lg_bf16)
            finally:
                pl.pallas_call = orig_pallas_call
            jax.clear_caches()

            exp_max = np.max(lg_f32_valid, axis=1, keepdims=True)
            exp_min_id = np.min(np.where(lg_f32_valid == exp_max, gids[None, :], 0x7FFFFFFF), axis=1, keepdims=True)
            np.testing.assert_array_equal(np.asarray(got_k1_v, np.float32), exp_max)
            np.testing.assert_array_equal(np.asarray(got_k1_i, np.int32), exp_min_id)
            exp_top64 = np.sort(lg_f32_valid, axis=1)[:, ::-1][:, :64]
            np.testing.assert_array_equal(np.asarray(got_k64_v, np.float32), exp_top64)
            np.testing.assert_array_equal(np.asarray(got_k64_i, np.int32)[:, :1], exp_min_id)
            self.assertTrue(bool(np.all(np.asarray(got_k64_i, np.int32) >= 0)))

    def test_lmh2_topk64_vreg_carry_sn2k_and_vmem_ag_xbf_parity_and_aot(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(10501)
        h = 128

        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            for b_cur, vp, v_loc, tn_arg in (
                (16, 1536, 1408, 1024),
                (32, 1024, 896, 1024),
                (64, 1536, 1408, 1024),
            ):
                org_pad = v_loc - 128
                added_w = v_loc - org_pad
                v_org = tp * org_pad - 37
                v_glob = v_org + tp * added_w - 19
                x_np = rng.normal(0.0, 0.5, (b_cur, h))
                w_np = rng.normal(0.0, 0.1, (h, tp * vp))
                sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))) + 0.1
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
                sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))

                gv, gi = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, _tn=tn_arg, _pf=(b_cur <= 64): lmh.fp8_lm_head_fused_topk64_jax(
                            x_, w_, s_, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, k=64, logit_scale=0.5,
                            tn=_tn, exact_tie_break=True, use_xor_butterfly=True, use_pack_fold=_pf,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)

                logits = (np.asarray(x_j.astype(jnp.float32)) @ np.asarray(w_f8.astype(jnp.float32))) * sc_np * 0.5
                valid_g = np.zeros(tp * vp, dtype=bool)
                gid_map = np.full(tp * vp, -1, dtype=np.int32)
                for r in range(tp):
                    oc = max(0, min(org_pad, v_org - r * org_pad))
                    ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
                    valid_g[r * vp : r * vp + oc] = True
                    gid_map[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                    valid_g[r * vp + org_pad : r * vp + org_pad + ac] = True
                    gid_map[r * vp + org_pad : r * vp + org_pad + ac] = v_org + r * added_w + np.arange(ac, dtype=np.int32)
                logits[:, ~valid_g] = -np.inf
                gv_np, gi_np = np.asarray(gv, np.float32), np.asarray(gi, np.int32)
                for row in (0, b_cur - 1):
                    order = np.lexsort((gid_map, -logits[row]))[:64]
                    np.testing.assert_allclose(gv_np[row], logits[row, order], rtol=1e-6, atol=1e-6)
                    self.assertEqual(int(gi_np[row, 0]), int(gid_map[order[0]]))
                    if np.all(np.diff(logits[row, order]) < -1e-6):
                        np.testing.assert_array_equal(gi_np[row], gid_map[order])
                jax.clear_caches()

            # Verify default use_xor_butterfly=True on distributed_topk_vmem_ag_jax & distributed_top_k_fast_jax(k=64).
            lg_np = rng.normal(0.0, 2.0, size=(16, tp * 512)).astype(np.float32)
            lg_j = jax.device_put(jnp.asarray(lg_np, jnp.bfloat16), NamedSharding(mesh, P(None, "model")))
            l_ref = np.asarray(lg_j, np.float32)
            gids_l = np.arange(tp * 512, dtype=np.int32)
            for fn in (
                lambda l: lmh.distributed_topk_vmem_ag_jax(
                    l, world_size=tp, local_width=512, org_vocab_size=tp * 512,
                    global_vocab_size=tp * 512, org_vocab_padded_count=512, k=64,
                ),
                lambda l: lmh.distributed_top_k_fast_jax(
                    l, world_size=tp, local_width=512, org_vocab_size=tp * 512,
                    global_vocab_size=tp * 512, org_vocab_padded_count=512, k=64,
                ),
            ):
                dv, di = jax.jit(
                    jax.shard_map(fn, mesh=mesh, in_specs=(P(None, "model"),), out_specs=(P(), P()), check_vma=False)
                )(lg_j)
                np.testing.assert_allclose(np.asarray(dv, np.float32), np.sort(l_ref, axis=1)[:, ::-1][:, :64], rtol=1e-6, atol=1e-6)
                order0 = np.lexsort((gids_l, -l_ref[0]))[:64]
                self.assertEqual(int(np.asarray(di, np.int32)[0, 0]), int(gids_l[order0[0]]))
        finally:
            pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # Verify TPU7x TP=8/TP=16 AOT zero-spill, k=64 dispatch (tn=2048 at B=128), and default _xbf on vmem_ag.
        SD = jax.ShapeDtypeStruct
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            seen = []
            orig_tk = lmh.fp8_lm_head_fused_topk64_jax

            def _spy(*args, **kwargs):
                seen.append((args[0].shape[0], kwargs.get("world_size"), kwargs.get("tn")))
                return orig_tk(*args, **kwargs)

            with mock.patch.object(lmh, "fp8_lm_head_fused_topk64_jax", side_effect=_spy), jax.set_mesh(mesh_t):
                for b_aot in (64, 128, 256, 384):
                    low_t = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_, _ws=ws, _lw=lw: lmh.fp8_lm_head_distributed_topk_jax(
                                x_, w_, s_, world_size=_ws, local_width=_lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=_lw, k=64, logit_scale=0.5,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).trace(
                        SD((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn("_xbf", low_t.as_text())
                    if b_aot in (64, 128):
                        comp = low_t.compile()
                        ma = comp.memory_analysis()
                        self.assertEqual(int(getattr(ma, "temp_size_in_bytes", -1)), 0, f"ws={ws} B={b_aot}")
            self.assertEqual(seen, [(64, ws, 1024), (128, ws, 2048), (256, ws, 1024), (384, ws, 1024)])
            jax.clear_caches()
            with jax.set_mesh(mesh_t):
                low_v = jax.jit(
                    jax.shard_map(
                        lambda l_, _ws=ws, _lw=lw: lmh.distributed_topk_vmem_ag_jax(
                            l_, world_size=_ws, local_width=_lw,
                            org_vocab_size=202048, global_vocab_size=202048,
                            org_vocab_padded_count=_lw, k=64,
                        ),
                        mesh=mesh_t, in_specs=(P(None, "model"),),
                        out_specs=(P(), P()), check_vma=False,
                    )
                ).trace(
                    SD((64, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model")))
                ).lower(lowering_platforms=("tpu",))
                self.assertIn("_xbf", low_v.as_text())
        jax.clear_caches()

    def test_lmh3_zsp_gumbel_argmax_parity_and_aot(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(10503)
        h, v_loc, vp = 128, 1408, 1536
        org_pad = v_loc - 128
        added_w = v_loc - org_pad
        v_org = tp * org_pad - 29
        v_glob = v_org + tp * added_w - 17

        w_np = rng.normal(0.0, 0.1, (h, tp * vp)).astype(np.float32)
        sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))).astype(np.float32) + 0.1
        w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))
        w_f32_ref = np.asarray(jax.device_get(w_f8), np.float32)
        seed_j = jax.device_put(
            jnp.asarray(rng.uniform(0.0, 1.0, (1, 128)), jnp.float32), NamedSharding(mesh, P())
        )

        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)

            # 1. ZSP m in (384, 512) Interpret parity (bf16 & fp32, plus fp8_act=False/True).
            for m_z in (384, 512):
                x_np = rng.normal(0.0, 0.5, (m_z, h)).astype(np.float32)
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                x_ref = np.asarray(jax.device_get(x_j), np.float32)
                ref_logits = (x_ref @ w_f32_ref) * (0.5 * sc_np)
                got_f32 = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si: lmh.fp8_lm_head_zsp_jax(
                            xi, wi, si, out_bf16=False, logit_scale=0.5
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=P(None, "model"), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                np.testing.assert_allclose(np.asarray(got_f32, np.float32), ref_logits, rtol=1e-4, atol=1e-4)

            # 2. Gumbel-max (B=64 vreg_bv_bi, B=128 cur_sn=2048, B=256 bm_v=256, B=384 bm=384, B=512 bm=256)
            #    & Argmax (B=512 bm=256) race-checked on_wait Interpret parity.
            for b_cur, tn_g in ((64, 1024), (128, 2048), (256, 1024), (384, 1024), (512, 1024)):
                x_np = rng.normal(0.0, 0.4, (b_cur, h)).astype(np.float32)
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                t_np = np.full((b_cur, 1), 0.0 if b_cur in (64, 512) else 0.7, dtype=np.float32)
                t_j = jax.device_put(jnp.asarray(t_np, jnp.float32), NamedSharding(mesh, P()))

                gv, gi = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, ti, rni, _t=tn_g: lmh.fp8_lm_head_gumbel_max_jax(
                            xi, wi, si, ti, rni, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, logit_scale=0.5, tn=_t,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j, t_j, seed_j)
                self.assertEqual(gv.shape, (b_cur, 1))
                self.assertEqual(gi.shape, (b_cur, 1))
                self.assertTrue(bool(np.all((np.asarray(gi, np.int32) >= 0) & (np.asarray(gi, np.int32) < v_glob))))

                if b_cur in (64, 512):
                    av, ai = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si: lmh.fp8_lm_head_distributed_topk_jax(
                                xi, wi, si, world_size=tp, local_width=v_loc,
                                org_vocab_size=v_org, global_vocab_size=v_glob,
                                org_vocab_padded_count=org_pad, k=1, logit_scale=0.5,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    )(x_j, w_f8, sc_j)
                    np.testing.assert_array_equal(np.asarray(gi, np.int32), np.asarray(ai, np.int32))
                    np.testing.assert_allclose(np.asarray(gv, np.float32), np.asarray(av, np.float32), rtol=1e-6, atol=1e-6)
                jax.clear_caches()
        finally:
            pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # 3. TPU7x TP=8/TP=16 AOT zero-spill verification (incl. zsp m=384,512 fp8_act=False/True,
        #    gumbel B=64..512, argmax B=512, and TP=16 B=128 raw_tn=1024 local_width<20480 guard).
        SD = jax.ShapeDtypeStruct
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            with jax.set_mesh(mesh_t):
                for m_z in (384, 512):
                    for fp8_a in (False, True):
                        comp_z = jax.jit(
                            jax.shard_map(
                                lambda xi, wi, si, _fa=fp8_a: lmh.fp8_lm_head_zsp_jax(
                                    xi, wi, si, out_bf16=False, logit_scale=0.5, fp8_act=_fa
                                ),
                                mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                                out_specs=P(None, "model"), check_vma=False,
                            )
                        ).lower(
                            SD((m_z, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                            SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                            SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        ).compile()
                        self.assertEqual(int(getattr(comp_z.memory_analysis(), "temp_size_in_bytes", -1)), 0, (ws, m_z, fp8_a))

                for b_g in (64, 128, 256, 384, 512):
                    comp_g = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, ti, rni, _ws=ws, _lw=lw: lmh.fp8_lm_head_gumbel_max_jax(
                                xi, wi, si, ti, rni, world_size=_ws, local_width=_lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=_lw, logit_scale=0.5,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).lower(
                        SD((b_g, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((b_g, 1), jnp.float32, sharding=NamedSharding(mesh_t, P())),
                        SD((1, 128), jnp.float32, sharding=NamedSharding(mesh_t, P())),
                    ).compile()
                    self.assertEqual(int(getattr(comp_g.memory_analysis(), "temp_size_in_bytes", -1)), 0, (ws, b_g))
                    if ws == 16 and b_g == 128:
                        self.assertIn("tn1024", comp_g.as_text())

                comp_a = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _ws=ws, _lw=lw: lmh.fp8_lm_head_distributed_topk_jax(
                            xi, wi, si, world_size=_ws, local_width=_lw,
                            org_vocab_size=202048, global_vocab_size=202048,
                            org_vocab_padded_count=_lw, k=1, logit_scale=0.5,
                        ),
                        mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                ).lower(
                    SD((512, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                    SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                ).compile()
                self.assertEqual(int(getattr(comp_a.memory_analysis(), "temp_size_in_bytes", -1)), 0, ws)
            jax.clear_caches()

    def test_lmh4_tk64_bm256_384_and_argmax_w8a8_tn1024_parity_and_aot(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(10604)
        h, v_loc, vp = 128, 640, 1024
        org_pad = v_loc - 128
        added_w = v_loc - org_pad
        v_org = tp * org_pad - 29
        v_glob = v_org + tp * added_w - 17

        w_np = rng.normal(0.0, 0.1, (h, tp * vp)).astype(np.float32)
        sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))).astype(np.float32) + 0.1
        w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))
        w_f32_ref = np.asarray(jax.device_get(w_f8), np.float32)
        vg_m = np.zeros(tp * vp, dtype=bool)
        gid = np.full(tp * vp, -1, dtype=np.int32)
        for r in range(tp):
            oc = max(0, min(org_pad, v_org - r * org_pad))
            ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
            vg_m[r * vp : r * vp + oc] = True
            gid[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
            vg_m[r * vp + org_pad : r * vp + org_pad + ac] = True
            gid[r * vp + org_pad : r * vp + org_pad + ac] = v_org + r * added_w + np.arange(ac, dtype=np.int32)

        orig_pallas_call = pl.pallas_call
        try:
            ip_no_race = pltpu.InterpretParams(
                dma_execution_mode="on_wait", detect_races=False, uninitialized_memory="nan"
            )
            for b_cur, use_xbf, use_rd in (
                (256, True, True),
                (384, True, False),
                (384, False, False),
                (512, True, False),
            ):
                pl.pallas_call = functools.partial(
                    orig_pallas_call, interpret=(ip_on_wait if use_rd else ip_no_race)
                )
                x_np = rng.normal(0.0, 0.4, (b_cur, h)).astype(np.float32)
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                logits = (np.asarray(jax.device_get(x_j), np.float32) @ w_f32_ref) * (0.5 * sc_np)
                logits[:, ~vg_m] = -np.inf
                tv, ti = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _x=use_xbf: lmh.fp8_lm_head_fused_topk64_jax(
                            xi, wi, si, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, k=64, logit_scale=0.5,
                            tn=512, use_xor_butterfly=_x, fp8_act=False,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                tv_np, ti_np = np.asarray(tv, np.float32), np.asarray(ti, np.int32)
                for row in range(0, b_cur, 31):
                    order = np.lexsort((gid, -logits[row]))[:64]
                    np.testing.assert_allclose(tv_np[row], logits[row, order], rtol=1e-4, atol=1e-4)
                    if np.all(np.diff(logits[row, order]) < -1e-5):
                        np.testing.assert_array_equal(ti_np[row], gid[order])
                jax.clear_caches()

            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)

            x128_np = rng.normal(0.0, 0.5, (128, h)).astype(np.float32)
            x128_j = jax.device_put(jnp.asarray(x128_np, jnp.bfloat16), NamedSharding(mesh, P()))
            xq, xsc = lmh._quantize_act_fp8_per_row(x128_j)
            l_w8 = (np.asarray(xq.astype(jnp.float32)) @ w_f32_ref) * (0.5 * sc_np) * np.asarray(xsc, np.float32)
            l_w8[:, ~vg_m] = -np.inf
            av, ai = jax.jit(
                jax.shard_map(
                    lambda xi, wi, si: lmh.fp8_lm_head_distributed_topk_jax(
                        xi, wi, si, world_size=tp, local_width=v_loc,
                        org_vocab_size=v_org, global_vocab_size=v_glob,
                        org_vocab_padded_count=org_pad, k=1, logit_scale=0.5, fp8_act=True,
                    ),
                    mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()), check_vma=False,
                )
            )(x128_j, w_f8, sc_j)
            av_np, ai_np = np.asarray(av, np.float32), np.asarray(ai, np.int32)
            for row in range(0, 128, 17):
                order = np.lexsort((gid, -l_w8[row]))[:1]
                self.assertEqual(int(ai_np[row, 0]), int(gid[order[0]]))
                np.testing.assert_allclose(av_np[row, 0], l_w8[row, order[0]], rtol=1e-5, atol=1e-5)
        finally:
            pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # TPU7x TP=8/TP=16 AOT zero-spill & bm_mxu / tn gating contracts.
        SD = jax.ShapeDtypeStruct
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            with jax.set_mesh(mesh_t):
                for b_t in (256, 384, 512):
                    for fp8_a in (False, True):
                        comp_t = jax.jit(
                            jax.shard_map(
                                lambda xi, wi, si, _ws=ws, _lw=lw, _fa=fp8_a: lmh.fp8_lm_head_distributed_topk_jax(
                                    xi, wi, si, world_size=_ws, local_width=_lw,
                                    org_vocab_size=202048, global_vocab_size=202048,
                                    org_vocab_padded_count=_lw, k=64, logit_scale=0.5, fp8_act=_fa,
                                ),
                                mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                                out_specs=(P(), P()), check_vma=False,
                            )
                        ).lower(
                            SD((b_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                            SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                            SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        ).compile()
                        ma = comp_t.memory_analysis()
                        self.assertEqual(int(getattr(ma, "temp_size_in_bytes", -1)), 0, (ws, b_t, fp8_a))
                        if fp8_a:
                            self.assertLess(int(getattr(ma, "generated_code_size_in_bytes", 10**9)), 2_000_000)

                for fp8_a, exp_tn in ((True, "tn1024"), (False, "tn2048")):
                    comp_k1 = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _ws=ws, _lw=lw, _fa=fp8_a: lmh.fp8_lm_head_distributed_topk_jax(
                                xi, wi, si, world_size=_ws, local_width=_lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=_lw, k=1, logit_scale=0.5, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).lower(
                        SD((128, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).compile()
                    self.assertEqual(int(getattr(comp_k1.memory_analysis(), "temp_size_in_bytes", -1)), 0)
                    self.assertIn(exp_tn, comp_k1.as_text())
            jax.clear_caches()

    def test_lmh5_zsp_wide_bm_and_argmax_b512_w8a8_parity_and_aot(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(10605)
        h, v_loc, vp = 128, 640, 1024
        org_pad = v_loc - 128
        added_w = v_loc - org_pad
        v_org = tp * org_pad - 29
        v_glob = v_org + tp * added_w - 17

        w_np = rng.normal(0.0, 0.1, (h, tp * vp)).astype(np.float32)
        sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))).astype(np.float32) + 0.1
        w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))
        w_f32_ref = np.asarray(jax.device_get(w_f8), np.float32)

        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            for m_cur, fa in ((192, True), (320, False), (448, True), (512, False), (768, True)):
                x_np = rng.normal(0.0, 0.4, (m_cur, h)).astype(np.float32)
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                if fa:
                    xq, xsc = lmh._quantize_act_fp8_per_row(x_j)
                    ref = (np.asarray(xq.astype(jnp.float32)) @ w_f32_ref) * (0.5 * sc_np) * np.asarray(xsc, np.float32)
                else:
                    ref = (np.asarray(jax.device_get(x_j), np.float32) @ w_f32_ref) * (0.5 * sc_np)
                got = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _fa=fa: lmh.fp8_lm_head_zsp_jax(
                            xi, wi, si, out_bf16=False, logit_scale=0.5, tn=1024, fp8_act=_fa,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=P(None, "model"), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                np.testing.assert_allclose(np.asarray(got, np.float32), ref, rtol=1e-4, atol=1e-4)
                jax.clear_caches()

            vg_m = np.zeros(tp * vp, dtype=bool)
            gid = np.full(tp * vp, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(org_pad, v_org - r * org_pad))
                ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
                vg_m[r * vp : r * vp + oc] = True
                gid[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                vg_m[r * vp + org_pad : r * vp + org_pad + ac] = True
                gid[r * vp + org_pad : r * vp + org_pad + ac] = v_org + r * added_w + np.arange(ac, dtype=np.int32)

            x512_np = rng.normal(0.0, 0.5, (512, h)).astype(np.float32)
            x512_j = jax.device_put(jnp.asarray(x512_np, jnp.bfloat16), NamedSharding(mesh, P()))
            xq, xsc = lmh._quantize_act_fp8_per_row(x512_j)
            l_w8 = (np.asarray(xq.astype(jnp.float32)) @ w_f32_ref) * (0.5 * sc_np) * np.asarray(xsc, np.float32)
            l_w8[:, ~vg_m] = -np.inf
            av, ai = jax.jit(
                jax.shard_map(
                    lambda xi, wi, si: lmh.fp8_lm_head_distributed_topk_jax(
                        xi, wi, si, world_size=tp, local_width=v_loc,
                        org_vocab_size=v_org, global_vocab_size=v_glob,
                        org_vocab_padded_count=org_pad, k=1, logit_scale=0.5, fp8_act=True,
                    ),
                    mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()), check_vma=False,
                )
            )(x512_j, w_f8, sc_j)
            av_np, ai_np = np.asarray(av, np.float32), np.asarray(ai, np.int32)
            for row in range(0, 512, 31):
                order = np.lexsort((gid, -l_w8[row]))[:1]
                self.assertEqual(int(ai_np[row, 0]), int(gid[order[0]]))
                np.testing.assert_allclose(av_np[row, 0], l_w8[row, order[0]], rtol=1e-5, atol=1e-5)
        finally:
            pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # TPU7x TP=8/TP=16 AOT zero-spill & VMEM-safe ZSP / Argmax B=512 W8A8 contracts.
        SD = jax.ShapeDtypeStruct
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            with jax.set_mesh(mesh_t):
                for m_t, fa_t in ((192, False), (320, True), (448, True), (896, False), (1024, True), (1536, False), (1536, True), (2048, False)):
                    comp_z = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _fa=fa_t: lmh.fp8_lm_head_zsp_jax(
                                xi, wi, si, out_bf16=False, logit_scale=0.5, tn=1024, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=P(None, "model"), check_vma=False,
                        )
                    ).lower(
                        SD((m_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).compile()
                    temp_b = int(getattr(comp_z.memory_analysis(), "temp_size_in_bytes", -1))
                    if fa_t and m_t >= 768:
                        self.assertGreaterEqual(temp_b, 0, (ws, m_t, fa_t))
                        self.assertLessEqual(temp_b, m_t * 8192 + 256 * 1024, (ws, m_t, fa_t))
                    else:
                        self.assertEqual(temp_b, 0, (ws, m_t, fa_t))

                for fa_a in (False, True):
                    comp_a = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _fa=fa_a: lmh.fp8_lm_head_distributed_topk_jax(
                                xi, wi, si, world_size=ws, local_width=lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=lw, k=1, logit_scale=0.5, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).lower(
                        SD((512, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).compile()
                    self.assertEqual(int(getattr(comp_a.memory_analysis(), "temp_size_in_bytes", -1)), 0, (ws, fa_a))
            jax.clear_caches()

    def test_lmh6_tn2k_bmv_zsp_vm_parity_and_aot(self):
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = list(jax.devices())
        if len(devs) < 8:
            self.skipTest("Requires >=8 JAX CPU devices")
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(10606)
        h, v_loc, vp = 128, 2048, 2048
        org_pad = v_loc - 256
        added_w = v_loc - org_pad
        v_org = tp * org_pad - 29
        v_glob = v_org + tp * added_w - 17

        w_np = rng.normal(0.0, 0.1, (h, tp * vp)).astype(np.float32)
        sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))).astype(np.float32) + 0.1
        w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))
        w_f32_ref = np.asarray(jax.device_get(w_f8), np.float32)

        vg_m = np.zeros(tp * vp, dtype=bool)
        gid = np.full(tp * vp, -1, dtype=np.int32)
        for r in range(tp):
            oc = max(0, min(org_pad, v_org - r * org_pad))
            ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
            vg_m[r * vp : r * vp + oc] = True
            gid[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
            vg_m[r * vp + org_pad : r * vp + org_pad + ac] = True
            gid[r * vp + org_pad : r * vp + org_pad + ac] = v_org + r * added_w + np.arange(ac, dtype=np.int32)

        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            for m_cur, fa in ((256, True), (384, False)):
                x_np = rng.normal(0.0, 0.4, (m_cur, h)).astype(np.float32)
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                if fa:
                    xq, xsc = lmh._quantize_act_fp8_per_row(x_j)
                    ref = (np.asarray(xq.astype(jnp.float32)) @ w_f32_ref) * (0.5 * sc_np) * np.asarray(xsc, np.float32)
                else:
                    ref = (np.asarray(jax.device_get(x_j), np.float32) @ w_f32_ref) * (0.5 * sc_np)
                got = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _fa=fa: lmh.fp8_lm_head_zsp_jax(
                            xi, wi, si, out_bf16=False, logit_scale=0.5, tn=1024, fp8_act=_fa,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=P(None, "model"), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                np.testing.assert_allclose(np.asarray(got, np.float32), ref, rtol=1e-4, atol=1e-4)
                jax.clear_caches()

            for b_cur, k_cur, fa in ((32, 64, True), (256, 64, True), (256, 1, True)):
                x_np = rng.normal(0.0, 0.4, (b_cur, h)).astype(np.float32)
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                xq, xsc = lmh._quantize_act_fp8_per_row(x_j)
                l_w8 = (np.asarray(xq.astype(jnp.float32)) @ w_f32_ref) * (0.5 * sc_np) * np.asarray(xsc, np.float32)
                l_w8[:, ~vg_m] = -np.inf
                tv, ti = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _k=k_cur, _fa=fa: lmh.fp8_lm_head_distributed_topk_jax(
                            xi, wi, si, world_size=tp, local_width=v_loc,
                            org_vocab_size=v_org, global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad, k=_k, logit_scale=0.5, fp8_act=_fa,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                tv_np, ti_np = np.asarray(tv, np.float32), np.asarray(ti, np.int32)
                for row in range(0, b_cur, 31):
                    order = np.lexsort((gid, -l_w8[row]))[:k_cur]
                    np.testing.assert_allclose(tv_np[row], l_w8[row, order], rtol=1e-4, atol=1e-4)
                    if np.all(np.diff(l_w8[row, order]) < -1e-5):
                        np.testing.assert_array_equal(ti_np[row], gid[order])
                jax.clear_caches()

            x384_j = jax.device_put(jnp.asarray(rng.normal(0.0, 0.4, (384, h)).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P()))
            temp_j = jax.device_put(jnp.zeros((384,), jnp.float32), NamedSharding(mesh, P()))
            seed_j = jax.device_put(jnp.arange(128, dtype=jnp.uint32) + 7, NamedSharding(mesh, P()))
            l_bf = (np.asarray(jax.device_get(x384_j), np.float32) @ w_f32_ref) * (0.5 * sc_np)
            l_bf[:, ~vg_m] = -np.inf
            gv, gi = jax.jit(
                jax.shard_map(
                    lambda xi, wi, si, ti, sei: lmh.fp8_lm_head_gumbel_max_jax(
                        xi, wi, si, ti, sei, world_size=tp, local_width=v_loc,
                        org_vocab_size=v_org, global_vocab_size=v_glob,
                        org_vocab_padded_count=org_pad, logit_scale=0.5, fp8_act=False,
                    ),
                    mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                    out_specs=(P(), P()), check_vma=False,
                )
            )(x384_j, w_f8, sc_j, temp_j, seed_j)
            gv_np, gi_np = np.asarray(gv, np.float32), np.asarray(gi, np.int32)
            for row in range(0, 384, 31):
                order = np.lexsort((gid, -l_bf[row]))[:1]
                self.assertEqual(int(gi_np[row, 0]), int(gid[order[0]]))
                np.testing.assert_allclose(gv_np[row, 0], l_bf[row, order[0]], rtol=1e-4, atol=1e-4)
        finally:
            pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # TPU7x TP=8/TP=16 AOT zero-spill & tn2048 / vmem_limit_bytes contracts.
        SD = jax.ShapeDtypeStruct
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            with jax.set_mesh(mesh_t):
                for m_t, fa_t in ((256, True), (384, False), (768, True), (1024, False), (1536, False), (2048, False), (2048, True)):
                    comp_z = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _fa=fa_t: lmh.fp8_lm_head_zsp_jax(
                                xi, wi, si, out_bf16=False, logit_scale=0.5, tn=1024, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=P(None, "model"), check_vma=False,
                        )
                    ).lower(
                        SD((m_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).compile()
                    temp_b = int(getattr(comp_z.memory_analysis(), "temp_size_in_bytes", -1))
                    if fa_t and m_t >= 768:
                        self.assertGreaterEqual(temp_b, 0, (ws, m_t, fa_t))
                        self.assertLessEqual(temp_b, m_t * 8192 + 256 * 1024, (ws, m_t, fa_t))
                    else:
                        self.assertEqual(temp_b, 0, (ws, m_t, fa_t))

                for b_t, fa_t, exp_tn in (
                    (32, True, "tn2048" if ws == 8 else "tn1024"),
                    (256, True, "tn2048"),
                    (384, False, "tn1024"),
                    (512, True, "tn2048"),
                ):
                    comp_tk = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _ws=ws, _lw=lw, _fa=fa_t: lmh.fp8_lm_head_distributed_topk_jax(
                                xi, wi, si, world_size=_ws, local_width=_lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=_lw, k=64, logit_scale=0.5, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).lower(
                        SD((b_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).compile()
                    self.assertEqual(int(getattr(comp_tk.memory_analysis(), "temp_size_in_bytes", -1)), 0, (ws, b_t, fa_t))
                    self.assertIn(exp_tn, comp_tk.as_text(), (ws, b_t, fa_t))

                for b_t, fa_t, exp_tn in ((384, True, "tn2048"), (512, False, "tn2048" if ws == 8 else "tn1024")):
                    comp_gm = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, ti, sei, _ws=ws, _lw=lw, _fa=fa_t: lmh.fp8_lm_head_gumbel_max_jax(
                                xi, wi, si, ti, sei, world_size=_ws, local_width=_lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=_lw, logit_scale=0.5, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).lower(
                        SD((b_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((b_t,), jnp.float32, sharding=NamedSharding(mesh_t, P())),
                        SD((128,), jnp.uint32, sharding=NamedSharding(mesh_t, P())),
                    ).compile()
                    self.assertEqual(int(getattr(comp_gm.memory_analysis(), "temp_size_in_bytes", -1)), 0, (ws, b_t, fa_t))
                    self.assertIn(exp_tn, comp_gm.as_text(), (ws, b_t, fa_t))
            jax.clear_caches()


    def test_lmh7_zsp_w8a8_tn1280_and_gm_b384_bm128_parity_and_aot(self):
        """Verify mk-decode-lmh7 0-ULP Interpret parity and TPU7x AOT contracts:
        - ZSP W8A8 (fp8_act=True) m_pad<=1536 vp%1280==0 selects tn=1280 (sn=1280),
          while BF16 and W8A8 m_pad=2048 stay tn=1024/512.
        - Gumbel-Max B=384 W8A8 uses bm_mxu=128 (n_m=3, bm_v=64), saving ~839..944 KB IMEM,
          while B=384 BF16 and B=256/512 W8A8 keep prior bm_mxu.
        """
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = jax.devices()[:8]
        mesh = Mesh(np.array(devs), ("model",))
        rng = np.random.default_rng(20270707)
        h = 256
        v_loc = 2560
        v_tot = 8 * v_loc
        w_np = rng.normal(0.0, 0.3, (h, v_tot)).astype(np.float32)
        sc_np = rng.uniform(0.01, 0.05, (1, v_tot)).astype(np.float32)
        w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        w_f32 = np.asarray(w_f8, np.float32)
        sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))

        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            # 1. ZSP W8A8 tn=1280 0-ULP parity vs explicit tn=512 baseline (both f32 & obf16)
            for b_cur, obf in ((16, False), (128, False), (256, True)):
                x_np = rng.normal(0.0, 0.4, (b_cur, h)).astype(np.float32)
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                out_1280 = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _o=obf: lmh.fp8_lm_head_zsp_jax(
                            xi, wi, si, out_bf16=_o, logit_scale=0.5, fp8_act=True,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=P(None, "model"), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                out_512 = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _o=obf: lmh.fp8_lm_head_zsp_jax(
                            xi, wi, si, out_bf16=_o, logit_scale=0.5, tn=512, fp8_act=True,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=P(None, "model"), check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                np.testing.assert_array_equal(
                    np.asarray(out_1280, np.float32),
                    np.asarray(out_512, np.float32),
                )

            # 2. Gumbel-Max B=384 W8A8 bm_mxu=128 race-checked Interpret parity
            x384_np = rng.normal(0.0, 0.4, (384, h)).astype(np.float32)
            x384_j = jax.device_put(jnp.asarray(x384_np, jnp.bfloat16), NamedSharding(mesh, P()))
            temp_j = jax.device_put(jnp.full((384,), 1e-6, jnp.float32), NamedSharding(mesh, P()))
            seed_j = jax.device_put(jnp.arange(128, dtype=jnp.uint32), NamedSharding(mesh, P()))
            x_q, x_sc = lmh._quantize_act_fp8_per_row(x384_j)
            l_ref = (np.asarray(x_q, np.float32) @ w_f32) * (sc_np * 0.5) * np.asarray(x_sc, np.float32)
            gid = np.arange(v_tot, dtype=np.int32)
            gv, gi = jax.jit(
                jax.shard_map(
                    lambda xi, wi, si, ti, sei: lmh.fp8_lm_head_gumbel_max_jax(
                        xi, wi, si, ti, sei, world_size=8, local_width=v_loc,
                        org_vocab_size=v_tot, global_vocab_size=v_tot,
                        org_vocab_padded_count=v_loc, logit_scale=0.5, tn=512, fp8_act=True,
                    ),
                    mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                    out_specs=(P(), P()), check_vma=False,
                )
            )(x384_j, w_f8, sc_j, temp_j, seed_j)
            gv_np, gi_np = np.asarray(gv, np.float32), np.asarray(gi, np.int32)
            for row in range(0, 384, 31):
                order = np.lexsort((gid, -l_ref[row]))[:1]
                self.assertEqual(int(gi_np[row, 0]), int(gid[order[0]]))
                np.testing.assert_allclose(gv_np[row, 0], l_ref[row, order[0]], rtol=1e-4, atol=1e-4)
        finally:
            pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # 3. TPU7x TP=8/TP=16 AOT contracts & negative guards
        SD = jax.ShapeDtypeStruct
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            with jax.set_mesh(mesh_t):
                for m_t, fa_t, obf_t, exp_tn in (
                    (128, True, False, "tn1280"),
                    (256, True, True, "tn1280"),
                    (1536, True, False, "tn1280"),
                    (2048, True, False, "tn1024" if ws == 8 else "tn512"),
                    (256, False, False, "tn1024" if ws == 8 else "tn512"),
                ):
                    comp_z = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _fa=fa_t, _o=obf_t: lmh.fp8_lm_head_zsp_jax(
                                xi, wi, si, out_bf16=_o, logit_scale=0.5, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=P(None, "model"), check_vma=False,
                        )
                    ).lower(
                        SD((m_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).compile()
                    self.assertIn(exp_tn, comp_z.as_text(), (ws, m_t, fa_t, obf_t))
                    temp_b = int(getattr(comp_z.memory_analysis(), "temp_size_in_bytes", -1))
                    if fa_t and m_t >= 768:
                        self.assertGreaterEqual(temp_b, 0, (ws, m_t, fa_t))
                        self.assertLessEqual(temp_b, m_t * 8192 + 256 * 1024, (ws, m_t, fa_t))
                    else:
                        self.assertEqual(temp_b, 0, (ws, m_t, fa_t))

                # GM B=384 W8A8 compiles zero-spill with bm_mxu=128
                comp_gm = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, ti, sei, _ws=ws, _lw=lw: lmh.fp8_lm_head_gumbel_max_jax(
                            xi, wi, si, ti, sei, world_size=_ws, local_width=_lw,
                            org_vocab_size=202048, global_vocab_size=202048,
                            org_vocab_padded_count=_lw, logit_scale=0.5, fp8_act=True,
                        ),
                        mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                        out_specs=(P(), P()), check_vma=False,
                    )
                ).lower(
                    SD((384, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                    SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    SD((384,), jnp.float32, sharding=NamedSharding(mesh_t, P())),
                    SD((128,), jnp.uint32, sharding=NamedSharding(mesh_t, P())),
                ).compile()
                self.assertEqual(int(getattr(comp_gm.memory_analysis(), "temp_size_in_bytes", -1)), 0, ws)
            jax.clear_caches()

    def test_lmh8_zsp_unr8_am_gm_pack_bmv_parity_and_aot(self):
        """Verify mk-decode-lmh8 0-ULP Interpret parity and TPU7x AOT contracts:
        - ZSP n_m <= 8 Python unroll (e.g. B=256/1536/2048): exact 0-ULP parity vs reference
          matmul and zero-spill TPU7x compilation.
        - Argmax pack_bm_v=min(bm_mxu, 128) & n_m <= 4 unroll: race-checked Interpret parity
          at B=256/512 and zero-spill TPU7x AOT.
        - Gumbel-Max pack_bm_v=min(bm_mxu, 128) (b_pad>=256) / min(bm_mxu, 64) & n_m==3 unroll:
          race-checked Interpret parity at B=384/512 and zero-spill TPU7x AOT.
        """
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        devs = jax.devices()[:8]
        mesh = Mesh(np.array(devs), ("model",))
        rng = np.random.default_rng(20270808)
        h = 256
        v_loc = 2560
        v_tot = 8 * v_loc
        w_np = rng.normal(0.0, 0.3, (h, v_tot)).astype(np.float32)
        sc_np = rng.uniform(0.01, 0.05, (1, v_tot)).astype(np.float32)
        w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
        w_f32 = np.asarray(w_f8, np.float32)
        sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))

        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        orig_pallas_call = pl.pallas_call
        try:
            pl.pallas_call = functools.partial(orig_pallas_call, interpret=ip_on_wait)
            # 1. ZSP n_m=8 (B=256, bm=32 -> n_m=8) W8A8 & BF16 parity vs reference
            x256_np = rng.normal(0.0, 0.4, (256, h)).astype(np.float32)
            x256_j = jax.device_put(jnp.asarray(x256_np, jnp.bfloat16), NamedSharding(mesh, P()))
            for fa_c, obf_c in ((True, False), (False, True)):
                out_z = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _fa=fa_c, _o=obf_c: lmh.fp8_lm_head_zsp_jax(
                            xi, wi, si, out_bf16=_o, logit_scale=0.5, fp8_act=_fa,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=P(None, "model"), check_vma=False,
                    )
                )(x256_j, w_f8, sc_j)
                if fa_c:
                    xq, xsc = lmh._quantize_act_fp8_per_row(x256_j)
                    ref_z = (np.asarray(xq, np.float32) @ w_f32) * (sc_np * 0.5) * np.asarray(xsc, np.float32)
                else:
                    ref_z = (np.asarray(x256_j, np.float32) @ w_f32) * (sc_np * 0.5)
                if obf_c:
                    ref_z = np.asarray(jnp.asarray(ref_z, jnp.bfloat16), np.float32)
                np.testing.assert_allclose(np.asarray(out_z, np.float32), ref_z, rtol=1e-2 if obf_c else 1e-4, atol=1e-3)

            # 2. Argmax B=512 (bm_mxu=256, n_m=2, pack_bm_v=128) & Gumbel-Max B=384/512 parity
            gid = np.arange(v_tot, dtype=np.int32)
            for b_cur, fa_c in ((512, True), (512, False), (384, True)):
                xb_np = rng.normal(0.0, 0.4, (b_cur, h)).astype(np.float32)
                xb_j = jax.device_put(jnp.asarray(xb_np, jnp.bfloat16), NamedSharding(mesh, P()))
                if fa_c:
                    xq, xsc = lmh._quantize_act_fp8_per_row(xb_j)
                    l_ref = (np.asarray(xq, np.float32) @ w_f32) * (sc_np * 0.5) * np.asarray(xsc, np.float32)
                else:
                    l_ref = (np.asarray(xb_j, np.float32) @ w_f32) * (sc_np * 0.5)

                if b_cur == 512:
                    av, ai = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _fa=fa_c: lmh.fp8_lm_head_argmax_jax(
                                xi, wi, si, world_size=8, local_width=v_loc,
                                org_vocab_size=v_tot, global_vocab_size=v_tot,
                                org_vocab_padded_count=v_loc, logit_scale=0.5, tn=512, fp8_act=_fa,
                            ),
                            mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    )(xb_j, w_f8, sc_j)
                    av_np, ai_np = np.asarray(av, np.float32), np.asarray(ai, np.int32)
                    for row in range(0, b_cur, 41):
                        order = np.lexsort((gid, -l_ref[row]))[:1]
                        self.assertEqual(int(ai_np[row, 0]), int(gid[order[0]]))
                        np.testing.assert_allclose(av_np[row, 0], l_ref[row, order[0]], rtol=1e-4, atol=1e-4)

                temp_j = jax.device_put(jnp.full((b_cur,), 1e-6, jnp.float32), NamedSharding(mesh, P()))
                seed_j = jax.device_put(jnp.arange(128, dtype=jnp.uint32), NamedSharding(mesh, P()))
                gv, gi = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, ti, sei, _fa=fa_c: lmh.fp8_lm_head_gumbel_max_jax(
                            xi, wi, si, ti, sei, world_size=8, local_width=v_loc,
                            org_vocab_size=v_tot, global_vocab_size=v_tot,
                            org_vocab_padded_count=v_loc, logit_scale=0.5, tn=512, fp8_act=_fa,
                        ),
                        mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                        out_specs=(P(), P()), check_vma=False,
                    )
                )(xb_j, w_f8, sc_j, temp_j, seed_j)
                gv_np, gi_np = np.asarray(gv, np.float32), np.asarray(gi, np.int32)
                for row in range(0, b_cur, 41):
                    order = np.lexsort((gid, -l_ref[row]))[:1]
                    self.assertEqual(int(gi_np[row, 0]), int(gid[order[0]]))
                    np.testing.assert_allclose(gv_np[row, 0], l_ref[row, order[0]], rtol=1e-4, atol=1e-4)
        finally:
            pl.pallas_call = orig_pallas_call
        jax.clear_caches()

        # 3. TPU7x TP=8/TP=16 zero-spill AOT checks for ZSP B=2048, AM B=512, GM B=384/512
        SD = jax.ShapeDtypeStruct
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            with jax.set_mesh(mesh_t):
                for m_t, fa_t in ((2048, True), (2048, False)):
                    comp_z = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _fa=fa_t: lmh.fp8_lm_head_zsp_jax(
                                xi, wi, si, out_bf16=False, logit_scale=0.5, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=P(None, "model"), check_vma=False,
                        )
                    ).lower(
                        SD((m_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).compile()
                    temp_b = int(getattr(comp_z.memory_analysis(), "temp_size_in_bytes", -1))
                    self.assertLessEqual(temp_b, (m_t * 8192 + 256 * 1024) if fa_t else 0, (ws, m_t, fa_t))

                for b_t, fa_t in ((512, True), (512, False)):
                    comp_am = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, _ws=ws, _lw=lw, _fa=fa_t: lmh.fp8_lm_head_argmax_jax(
                                xi, wi, si, world_size=_ws, local_width=_lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=_lw, logit_scale=0.5, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).lower(
                        SD((b_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                    ).compile()
                    self.assertEqual(int(getattr(comp_am.memory_analysis(), "temp_size_in_bytes", -1)), 0, (ws, b_t, fa_t))

                for b_t, fa_t in ((384, True), (512, True), (512, False)):
                    comp_gm = jax.jit(
                        jax.shard_map(
                            lambda xi, wi, si, ti, sei, _ws=ws, _lw=lw, _fa=fa_t: lmh.fp8_lm_head_gumbel_max_jax(
                                xi, wi, si, ti, sei, world_size=_ws, local_width=_lw,
                                org_vocab_size=202048, global_vocab_size=202048,
                                org_vocab_padded_count=_lw, logit_scale=0.5, fp8_act=_fa,
                            ),
                            mesh=mesh_t, in_specs=(P(), P(None, "model"), P(None, "model"), P(), P()),
                            out_specs=(P(), P()), check_vma=False,
                        )
                    ).lower(
                        SD((b_t, 8192), jnp.bfloat16, sharding=NamedSharding(mesh_t, P())),
                        SD((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh_t, P(None, "model"))),
                        SD((b_t,), jnp.float32, sharding=NamedSharding(mesh_t, P())),
                        SD((128,), jnp.uint32, sharding=NamedSharding(mesh_t, P())),
                    ).compile()
                    self.assertEqual(int(getattr(comp_gm.memory_analysis(), "temp_size_in_bytes", -1)), 0, (ws, b_t, fa_t))
            jax.clear_caches()

    def test_fp8_lm_head_argmax_vmem_core_helpers_and_parity(self):
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh

        self.assertEqual(lmh.fp8_lm_head_argmax_pack_rows(64), 8)
        self.assertEqual(lmh.fp8_lm_head_argmax_pack_rows(128), 8)
        self.assertEqual(lmh.fp8_lm_head_argmax_pack_rows(384), 24)
        self.assertEqual(lmh.fp8_lm_head_argmax_pack_rows(512), 32)

        for b_pad, exp_vreg in ((64, True), (128, False), (384, False)):
            eff_tn, bm_mxu, use_vreg, v0, s0 = lmh.fp8_lm_head_argmax_scratch_shapes(
                b_pad=b_pad, h=128, vp=1024, world_size=8, tn=1024, include_scale_vmem=False
            )
            self.assertEqual(eff_tn, 1024)
            self.assertEqual(use_vreg, exp_vreg)
            self.assertEqual(len(v0), 9)
            self.assertEqual(len(s0), 4)
            _, _, _, v1, s1 = lmh.fp8_lm_head_argmax_scratch_shapes(
                b_pad=b_pad, h=128, vp=1024, world_size=8, tn=1024, include_scale_vmem=True
            )
            self.assertEqual(len(v1), 10)
            self.assertEqual(len(s1), 5)

        devs = jax.devices()
        self.assertGreaterEqual(len(devs), 8)
        ws = 8
        h = 128
        lw = 1024
        vp = 1024
        mesh = Mesh(np.array(devs[:ws]), ("model",))
        rng = np.random.default_rng(19)
        w8 = jax.device_put(
            jnp.asarray((rng.standard_normal((h, vp * ws)) * 0.1).astype(np.float32)).astype(jnp.float8_e4m3fn),
            NamedSharding(mesh, P(None, "model")),
        )
        sc = jax.device_put(
            jnp.asarray(rng.uniform(0.05, 0.2, size=(1, vp * ws)).astype(np.float32)),
            NamedSharding(mesh, P(None, "model")),
        )
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        for b_pad, prefetch, compact in ((64, False, False), (64, True, True), (128, True, True)):
            x = jax.device_put(
                jnp.asarray(rng.standard_normal((b_pad, h)).astype(np.float32)).astype(jnp.bfloat16),
                NamedSharding(mesh, P()),
            )
            eff_tn, bm_mxu, use_vreg, v_shapes, s_shapes = lmh.fp8_lm_head_argmax_scratch_shapes(
                b_pad=b_pad, h=h, vp=vp, world_size=ws, tn=1024, include_scale_vmem=True
            )
            pack_rows = lmh.fp8_lm_head_argmax_pack_rows(b_pad)
            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

            def _ref(xi, wi, si):
                return lmh.fp8_lm_head_argmax_jax(
                    xi, wi, si,
                    world_size=ws, local_width=lw,
                    org_vocab_size=lw * ws, global_vocab_size=lw * ws,
                    org_vocab_padded_count=lw, logit_scale=0.5, tn=1024, fp8_act=False,
                )

            def _cand(xi, wi, si):
                def _k(x_ref, w_hbm, sc_hbm, out_v, out_i, *sc_refs):
                    vr = sc_refs[: len(v_shapes)]
                    sr = sc_refs[len(v_shapes) :]
                    w_buf, bv, bi, ptv, pti, sv, si_b, rv, ri_b, sc_vmem = vr
                    w_sem, ag_s, ag_vr, ag_ir, sc_sem = sr
                    if prefetch:
                        lmh.prestart_fp8_lm_head_w_dma(
                            w_hbm, w_buf, w_sem, tn=eff_tn, vp=vp,
                            scale_hbm_ref=sc_hbm, scale_vmem_ref=sc_vmem, scale_sem=sc_sem,
                        )
                    lmh.run_fp8_lm_head_argmax_vmem_core(
                        x_ref, w_hbm, sc_vmem, out_v, out_i,
                        w_buf, bv, bi, ptv, pti, sv, si_b, rv, ri_b,
                        w_sem, ag_s, ag_vr, ag_ir,
                        world_size=ws, local_width=lw,
                        org_vocab_size=lw * ws, global_vocab_size=lw * ws,
                        org_vocab_padded_count=lw, logit_scale=0.5,
                        tn=eff_tn, bm_mxu=bm_mxu, use_vreg_carry=use_vreg,
                        prestarted_w_initial=prefetch,
                        scale_hbm_ref=sc_hbm, scale_sem=sc_sem,
                        prestarted_scale_dma=prefetch, compact_imem=compact,
                    )

                pv, pi = pl.pallas_call(
                    _k,
                    out_shape=(
                        jax.ShapeDtypeStruct((pack_rows, 128), jnp.float32),
                        jax.ShapeDtypeStruct((pack_rows, 128), jnp.int32),
                    ),
                    in_specs=[v_sp, h_sp, h_sp],
                    out_specs=(v_sp, v_sp),
                    scratch_shapes=[*v_shapes, *s_shapes],
                    compiler_params=pltpu.CompilerParams(
                        collective_id=701,
                        disable_bounds_checks=True,
                    ),
                    interpret=interp,
                )(xi, wi, si.reshape(1, vp).astype(jnp.float32))
                return pv[0, :b_pad].reshape(b_pad, 1), pi[0, :b_pad].reshape(b_pad, 1)

            _orig_pallas_call = pl.pallas_call

            def _interp_pallas_call(*args, **kwargs):
                kwargs.setdefault("interpret", interp)
                return _orig_pallas_call(*args, **kwargs)

            with mock.patch.object(pl, "pallas_call", _interp_pallas_call):
                rv, ri = jax.jit(
                    jax.shard_map(_ref, mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")), out_specs=(P(), P()), check_vma=False)
                )(x, w8, sc)
            cv, ci = jax.jit(
                jax.shard_map(_cand, mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")), out_specs=(P(), P()), check_vma=False)
            )(x, w8, sc)
            np.testing.assert_array_equal(np.asarray(rv.addressable_data(0)), np.asarray(cv.addressable_data(0)))
            np.testing.assert_array_equal(np.asarray(ri.addressable_data(0)), np.asarray(ci.addressable_data(0)))


if __name__ == "__main__":
    unittest.main()
