# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8: the FP8 vocab-parallel head.

- quantize_slice_fp8: per-row FP32 scales; dequantized rows within FP8 e4m3 error;
- make_head_fp8 (one-rank mesh on CPU, through the shard_map head): logits close to
  the BF16 head's (FP8 operands on both sides) and their per-row argmax agrees on
  well-separated rows;
- vocab_parallel_logits dispatches to the FP8 op only when the slice was quantized;
- the BF16 and FP8 heads over 8 and 16 ranks (EP8 host, EP16 2x2x2) give the one-rank
  head's logits, in a subprocess with 16 host devices."""

import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_WORLD_CHECK = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=16"]
    )
    import jax, jax.numpy as jnp, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

    vocab, width, t = 16 * 32, 128, 4
    rng = np.random.default_rng(2)
    w = rng.standard_normal((vocab, width)).astype(np.float32) * 0.05
    w8, scale = vph.quantize_slice_fp8(torch.from_numpy(w).bfloat16())
    w8 = jnp.asarray(w8.float().numpy()).astype(jnp.float8_e4m3fn)
    scale, wb = jnp.asarray(scale.numpy()), jnp.asarray(w, jnp.bfloat16)

    def heads(world, x):
        mesh = Mesh(np.array(jax.devices()[:world]), (vph._AXIS,))
        put = lambda a, *s: jax.device_put(a, NamedSharding(mesh, P(*s)))
        xs = put(x, vph._AXIS, None)
        bf16 = jax.jit(vph.make_head(mesh, world, vocab))(xs, put(wb, vph._AXIS, None))
        fp8 = jax.jit(vph.make_head_fp8(mesh, world, vocab))(
            xs, put(w8, vph._AXIS, None), put(scale, vph._AXIS)
        )
        return np.asarray(bf16, np.float32), np.asarray(fp8, np.float32)

    for world in (8, 16):
        x = jnp.asarray(rng.standard_normal((world * t, width)), jnp.bfloat16)
        got, ref = heads(world, x), heads(1, x)
        for g, r in zip(got, ref):
            assert g.shape == (world * t, vocab), g.shape
            np.testing.assert_array_equal(g, r)  # each logit is one rank's full-width dot
    print("VOCAB_HEAD_WORLDS_OK")
    """
)


class TestVocabParallelFp8(CustomTestCase):
    def test_slice_quantization(self):
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        g = torch.Generator().manual_seed(0)
        w = (
            torch.randn(64, 256, generator=g) * torch.rand(64, 1, generator=g)
        ).bfloat16()
        w[3] = 0  # an all-zero row keeps a positive scale
        w8, scale = vph.quantize_slice_fp8(w)
        self.assertEqual(w8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(scale.shape), (64,))
        self.assertTrue(bool((scale > 0).all()))
        back = w8.float() * scale[:, None]
        rel = (back - w.float()).abs().amax(dim=-1) / w.float().abs().amax(
            dim=-1
        ).clamp_min(1e-6)
        self.assertLess(float(rel.max()), 0.07)  # e4m3: 3 mantissa bits

    def test_fp8_head_matches_bf16_head(self):
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), (vph._AXIS,))
        vocab, width, rows = 512, 256, 8
        rng = np.random.default_rng(1)
        w = rng.standard_normal((vocab, width)).astype(np.float32) * 0.05
        x = rng.standard_normal((rows, width)).astype(np.float32)
        # Make each row's argmax clear: plant a strongly aligned vocab row.
        for r in range(rows):
            w[r * 37] = x[r] / np.linalg.norm(x[r]) * 2.0
        w8, scale = vph.quantize_slice_fp8(torch.from_numpy(w).bfloat16())
        bf16 = vph.make_head(mesh, 1, vocab)(
            jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16)
        )
        fp8 = vph.make_head_fp8(mesh, 1, vocab)(
            jnp.asarray(x, jnp.bfloat16),
            jnp.asarray(w8.float().numpy()).astype(jnp.float8_e4m3fn),
            jnp.asarray(scale.numpy()),
        )
        bf16, fp8 = np.asarray(bf16, np.float32), np.asarray(fp8, np.float32)
        self.assertEqual(fp8.shape, (rows, vocab))
        # FP8 operands on both sides: error scales with each row's logit range.
        rel = np.abs(fp8 - bf16).max(-1) / np.abs(bf16).max(-1)
        self.assertLess(float(rel.max()), 0.03)
        np.testing.assert_array_equal(fp8.argmax(-1), bf16.argmax(-1))
        np.testing.assert_array_equal(fp8.argmax(-1), np.arange(rows) * 37)

    def test_heads_over_8_and_16_ranks_match_one_rank(self):
        proc = subprocess.run(
            [sys.executable, "-c", _WORLD_CHECK],
            capture_output=True,
            text=True,
            timeout=600,
            stdin=subprocess.DEVNULL,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("VOCAB_HEAD_WORLDS_OK", proc.stdout, proc.stderr[-3000:])

    def test_dispatch(self):
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        calls = []
        head = SimpleNamespace(
            head_op=lambda x, w: calls.append("bf16") or x,
            weight=torch.zeros(2, 4),
        )
        vph.vocab_parallel_logits(head, torch.zeros(3, 4))
        head.head_op_fp8 = lambda x, w, s: calls.append("fp8") or x
        head.weight_fp8 = torch.zeros(2, 4)
        head.weight_fp8_scale = torch.ones(2)
        vph.vocab_parallel_logits(head, torch.zeros(3, 4))
        self.assertEqual(calls, ["bf16", "fp8"])

    def test_weight_updates_are_refused_with_the_fp8_copy(self):
        """The FP8 copy is derived from the BF16 slice once: online updates must
        be refused, through the updater's derived-cache check."""
        from unittest import mock

        from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        world, vocab, width = 8, 8 * 16, 64

        def model():
            head = ParallelLMHead.__new__(ParallelLMHead)
            torch.nn.Module.__init__(head)
            head.weight = torch.nn.Parameter(
                torch.randn(vocab, width).to(torch.bfloat16), requires_grad=False
            )
            head.bias = None
            head.tp_size = 1
            head.org_vocab_size = vocab
            head.quant_method = UnquantizedEmbeddingMethod()
            return SimpleNamespace(
                lm_head=head,
                model=SimpleNamespace(embed_tokens=object()),
                logits_processor=SimpleNamespace(use_fp32_lm_head=False),
                modules=lambda: [head],
            )

        parallel = SimpleNamespace(
            attn_dp_size=world, attn_tp_size=1, tp_size=world, pp_size=1
        )
        for fp8 in (False, True):
            m = model()
            with (
                tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.override(fp8),
                mock.patch("torch.distributed.get_world_size", return_value=world),
                mock.patch("torch.distributed.get_rank", return_value=1),
                mock.patch(
                    "sglang.srt.runtime_context.get_parallel", return_value=parallel
                ),
                mock.patch.object(vph, "_build_head_op", return_value=object()),
                mock.patch.object(vph, "_build_head_op_fp8", return_value=object()),
                mock.patch.object(
                    vph, "_build_head_op_fp8_top1", return_value=object()
                ),
            ):
                self.assertTrue(vph.shard_lm_head(m))
            reason = _unsupported_derived_weight_cache_error(m)
            if fp8:
                self.assertIn("SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8", reason)
            else:
                self.assertIsNone(reason)

    def test_drop_bf16_refused_with_draft_bf16_logits(self):
        """DRAFT_BF16_LOGITS reads the BF16 slice: dropping it is refused."""
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        with (
            tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(True),
        ):
            with tpu_envs.SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS.override(False):
                self.assertTrue(vph._drop_bf16_slice())
            with tpu_envs.SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS.override(True):
                with self.assertRaisesRegex(ValueError, "DRAFT_BF16_LOGITS"):
                    vph._drop_bf16_slice()

    def test_drop_bf16_slice_only_with_the_markov_fp8_head(self):
        """VOCAB_PARALLEL_FP8_DROP_BF16 frees the BF16 slice (1-row placeholder, width kept)
        only when MARKOV_FP8_HEAD moves its last reader to the FP8 slice; the FP8
        slice and scales are built either way; one log line per state."""
        from unittest import mock

        from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        world, vocab, width = 8, 8 * 16, 64

        def model():
            head = ParallelLMHead.__new__(ParallelLMHead)
            torch.nn.Module.__init__(head)
            head.weight = torch.nn.Parameter(
                torch.randn(vocab, width).to(torch.bfloat16), requires_grad=False
            )
            head.bias = None
            head.tp_size = 1
            head.org_vocab_size = vocab
            head.quant_method = UnquantizedEmbeddingMethod()
            return SimpleNamespace(
                lm_head=head,
                model=SimpleNamespace(embed_tokens=object()),
                logits_processor=SimpleNamespace(use_fp32_lm_head=False),
                modules=lambda: [head],
            )

        parallel = SimpleNamespace(
            attn_dp_size=world, attn_tp_size=1, tp_size=world, pp_size=1
        )
        vph._LOGGED_DROP.clear()
        self.addCleanup(vph._LOGGED_DROP.clear)
        cases = (
            # (fp8, drop, markov) -> (rows kept, log why or None)
            ((True, False, True), vocab // world, "flag_off"),
            ((True, True, False), vocab // world, "markov_reads_bf16"),
            ((True, True, True), 1, "markov_fp8_head"),  # 1-row placeholder
            ((False, True, True), vocab // world, None),  # no FP8 slice: never asked
        )
        for (fp8, drop, markov), rows, why in cases:
            # A fresh log state per case, so an accidental helper call shows up.
            vph._LOGGED_DROP.clear()
            with self.subTest(fp8=fp8, drop=drop, markov=markov):
                m = model()
                with (
                    tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.override(fp8),
                    tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16.override(
                        drop
                    ),
                    tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(markov),
                    mock.patch("torch.distributed.get_world_size", return_value=world),
                    mock.patch("torch.distributed.get_rank", return_value=1),
                    mock.patch(
                        "sglang.srt.runtime_context.get_parallel", return_value=parallel
                    ),
                    mock.patch.object(
                        vph, "_build_head_op", return_value=object()
                    ) as build_bf16,
                    mock.patch.object(vph, "_build_head_op_fp8", return_value=object()),
                    mock.patch.object(
                        vph, "_build_head_op_fp8_top1", return_value=object()
                    ),
                    self.assertLogs(vph.logger, "INFO") as logs,
                ):
                    self.assertTrue(vph.shard_lm_head(m))
                head = m.lm_head
                self.assertEqual(tuple(head.weight.shape), (rows, width))
                self.assertEqual(head.weight.dtype, torch.bfloat16)
                if fp8:
                    self.assertEqual(
                        tuple(head.weight_fp8.shape), (vocab // world, width)
                    )
                lines = [l for l in logs.output if "vocab_fp8_drop_bf16 used=" in l]
                if why is None:
                    self.assertEqual(lines, [])
                else:
                    self.assertEqual(len(lines), 1)
                    self.assertIn(f"why={why}", lines[0])
                freed = [l for l in logs.output if "freed_mb=" in l]
                self.assertEqual(len(freed), 1 if rows == 1 else 0)
                if fp8:
                    self.assertEqual(
                        tuple(head.weight_fp8_scale.shape), (vocab // world,)
                    )
                export = getattr(head, "_weight_export_error", None)
                # The BF16 op is built only while its slice stays.
                self.assertEqual(build_bf16.called, rows != 1)
                if rows == 1:
                    # Never 0 rows: a 0-element rank-2 tensor breaks TPU compile.
                    self.assertGreater(head.weight.numel(), 0)
                    self.assertIsNone(head.head_op)
                    self.assertIn("DROP_BF16", export)
                    with self.assertRaisesRegex(RuntimeError, "DROP_BF16"):
                        vph.vocab_parallel_logits(
                            SimpleNamespace(head_op=None, weight=head.weight),
                            torch.zeros(2, width),
                        )
                else:
                    self.assertIsNone(export)


if __name__ == "__main__":
    unittest.main()
