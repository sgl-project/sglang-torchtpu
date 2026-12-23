# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_EMBED_ROWS: token embeddings gathered inside the compiled
DeepSeek-V4.1 graphs by an exact row-DMA kernel. Here: the id clamp, the module
patch (idempotent, CPU ids keep the original forward, sharded tables refused)
and the policy wiring. The kernel and the DP8 serving path are checked on TPU."""

import inspect
import unittest

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)


class _Embedding(torch.nn.Module):
    def __init__(self, tp_size=1):
        super().__init__()
        self.tp_size = tp_size
        self.weight = torch.nn.Parameter(torch.arange(40.0).reshape(10, 4))

    def forward(self, input_):
        return torch.nn.functional.embedding(input_, self.weight)


class TestEmbedRows(CustomTestCase):
    def test_gather_signature_passes_the_export_check(self):
        """cpu_export_jax_op refuses string annotations (torch_tpu
        _verify_signature: only jax.Array / POD types); a module-level
        `from __future__ import annotations` turned them into strings and the
        op failed at server boot. Mimic that check."""
        import inspect as _inspect

        import jax

        from sglang_tpu.models.deepseek_v41 import embed_rows_in_graph as m

        sig = _inspect.signature(m._make_gather(), follow_wrapped=False)
        for name, param in sig.parameters.items():
            self.assertIs(param.annotation, jax.Array, name)
        self.assertIs(sig.return_annotation, jax.Array)
        try:
            from torch_tpu._internal.pallas import pallas as pallas_impl
        except ImportError:
            return
        pallas_impl._verify_signature(sig)

    def test_safe_ids_match_the_eager_clamp(self):
        from sglang_tpu.models.deepseek_v41.embed_rows_in_graph import safe_ids

        ids = torch.tensor([0, 5, -1, 9, 1000, 999, 10], dtype=torch.int64)
        got = safe_ids(ids, fallback_id=7, sentinel_from=1000, vocab=10)
        self.assertEqual(got.dtype, torch.int32)
        # 999 and 10 are past the 10-row table: XLA's gather reads the last row.
        self.assertEqual(got.tolist(), [0, 5, 7, 9, 7, 9, 9])
        got32 = safe_ids(
            ids.to(torch.int32), fallback_id=7, sentinel_from=1000, vocab=10
        )
        self.assertEqual(got32.tolist(), got.tolist())

    def test_install_is_idempotent_and_keeps_cpu_ids_on_the_original(self):
        from sglang_tpu.models.deepseek_v41 import embed_rows_in_graph as m

        emb = _Embedding()
        sentinel = object()
        original_op = m._op
        m._op = sentinel  # never called for CPU ids
        try:
            self.assertTrue(m.install(emb, 0, 1000))
            patched = emb.forward
            self.assertTrue(m.install(emb, 0, 1000))
            self.assertIs(emb.forward, patched)
            ids = torch.tensor([[1, 2], [3, 9]])
            torch.testing.assert_close(
                emb(ids), torch.nn.functional.embedding(ids, emb.weight)
            )
            # The kernel only runs while compiling; eager calls stay original.
            self.assertIn("torch.compiler.is_compiling()", inspect.getsource(m.install))
        finally:
            m._op = original_op

    def test_patched_forward_has_no_logging_inside_capture(self):
        import inspect as _inspect

        from sglang_tpu.models.deepseek_v41 import embed_rows_in_graph as m

        src = _inspect.getsource(m.install)
        body = src[src.index("def forward(") : src.index("embedding.forward = forward")]
        self.assertNotIn("logger", body)
        self.assertNotIn("_log", body)

    def test_install_refuses_sharded_or_missing_tables(self):
        from sglang_tpu.models.deepseek_v41 import embed_rows_in_graph as m

        self.assertFalse(m.install(_Embedding(tp_size=2), 0, 1000))
        self.assertFalse(m.install(None, 0, 1000))

    def test_policy_skips_the_eager_embedding_when_installed(self):
        from sglang_tpu.models.deepseek_v41 import compile_policy

        src = inspect.getsource(
            compile_policy.DeepseekV4DecoderTpuCompilePolicy.__init__
        )
        self.assertIn("SGLANG_TPU_DSV41_EMBED_ROWS", src)
        self.assertIn("SGLANG_TPU_DSV41_EMBED_ROWS_MAX_TOKENS", src)
        skip = inspect.getsource(
            compile_policy.DeepseekV4DecoderTpuCompilePolicy._embed_outside_graph
        )
        self.assertIn("<= self._embed_rows_max_tokens", skip)
        clamp = inspect.getsource(
            compile_policy.DeepseekV4DecoderTpuCompilePolicy._embed_clamp
        )
        self.assertIn("_MM_PAD_SHIFT_VALUE", clamp)


if __name__ == "__main__":
    unittest.main()
