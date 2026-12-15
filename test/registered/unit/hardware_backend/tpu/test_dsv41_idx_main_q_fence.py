"""SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE: at an index layer of at most 24 rows the main
wq_b reads q_lora through the fence while the indexer keeps the original q_lora, and
the q is the same bits; other layers, larger row counts and the flag off pass q_lora
itself (no fence op). The fence op is the identity and lowers for TPU."""

import os
import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_EXPORT = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax, jax.numpy as jnp, numpy as np
    fn = jax.jit(lambda x: jax.lax.optimization_barrier(x))
    x = jnp.asarray(np.random.default_rng(0).standard_normal((12, 1280)), jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(fn(x)).view(np.uint16), np.asarray(x).view(np.uint16))
    for rows in (6, 12, 18, 24):
        aval = jax.ShapeDtypeStruct((rows, 1280), jnp.bfloat16)
        text = jax.export.export(fn, platforms=["tpu"])(aval).mlir_module()
        assert "optimization_barrier" in text, rows
    print("MAIN_Q_FENCE_EXPORT_OK")
    """
)


class IdxMainQFenceTest(unittest.TestCase):
    def _prepare(self, *, flag, indexer, rows):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import attention_backend as ab
        from sglang_tpu.models.deepseek_v41 import main_q_fence

        seen = []
        weight = torch.randn(8, 2 * 4, dtype=torch.float32)

        def wq_b(x):
            seen.append(x)
            return (x.float() @ weight).to(x.dtype), None

        layer = SimpleNamespace(
            layer_id=24,
            q_head_norm=False,
            q_norm=lambda x: x,
            wq_b=wq_b,
            n_local_heads=2,
            head_dim=4,
            q_lora_rank=8,
            freqs_cis=None,
            kv_norm=lambda x: x,
            wkv=lambda x: (x[:, :4], None),
            indexer=indexer,
        )
        backend = object.__new__(ab.DSV41TPUAttnBackend)
        backend.rope_owners = {}
        backend.qb_rope_op = None
        q_lora = torch.randn(rows, 8, dtype=torch.bfloat16)
        x_linear = torch.randn(rows, 8, dtype=torch.bfloat16)
        positions = torch.arange(rows)
        fenced = []

        def fence(x):
            fenced.append(x)
            return x.clone()

        with (
            tpu_envs.SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE.override(flag),
            mock.patch.object(ab, "take_precomputed", return_value=None),
            mock.patch.object(ab, "rope_table", side_effect=lambda f: f),
            mock.patch.object(ab, "apply_rope", side_effect=lambda x, p, t: x),
            mock.patch.object(main_q_fence, "fence", side_effect=fence),
        ):
            out_q_lora, q, _ = backend.prepare_mqa_qkv(
                layer, x_linear, q_lora, None, positions
            )
        return q_lora, out_q_lora, q, seen, fenced

    def test_index_layer_main_q_reads_the_fenced_q_lora(self):
        q_lora, out, q, seen, fenced = self._prepare(
            flag=True, indexer=object(), rows=12
        )
        self.assertEqual(len(fenced), 1)
        self.assertIs(fenced[0], q_lora)
        self.assertIsNot(seen[0], q_lora)
        self.assertTrue(torch.equal(seen[0], q_lora))
        # The indexer gets the original q_lora, so only the main chain is fenced.
        self.assertIs(out, q_lora)
        torch.manual_seed(0)
        _, _, q_on, _, _ = self._prepare(flag=True, indexer=object(), rows=12)
        torch.manual_seed(0)
        _, _, q_off, _, _ = self._prepare(flag=False, indexer=object(), rows=12)
        self.assertTrue(torch.equal(q_on.view(torch.int16), q_off.view(torch.int16)))

    def test_no_fence_off_flag_other_layers_and_rows(self):
        for flag, indexer, rows in (
            (False, object(), 12),
            (True, None, 12),
            (True, object(), 48),
        ):
            q_lora, out, _, seen, fenced = self._prepare(
                flag=flag, indexer=indexer, rows=rows
            )
            self.assertEqual(fenced, [], (flag, indexer, rows))
            self.assertIs(seen[0], q_lora)
            self.assertIs(out, q_lora)

    def test_fence_is_identity_off_tpu_and_lowers_for_tpu(self):
        from sglang_tpu.models.deepseek_v41 import main_q_fence

        x = torch.randn(12, 8, dtype=torch.bfloat16)
        self.assertIs(main_q_fence.fence(x), x)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))
        proc = subprocess.run(
            [sys.executable, "-c", _EXPORT],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=root,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("MAIN_Q_FENCE_EXPORT_OK", proc.stdout)


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
