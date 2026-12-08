# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_CSA2_SHARED_ROPE_ROWS: the attention ops get the inverse-RoPE
rotation built once per forward and RoPE table, and use it as is.

- ops/csa2._inverse_rope returns a [T, 2, 128] rotation unchanged, and the
  rotation built from the table equals the one each op built itself (bitwise);
- the backend builds it once per (forward metadata, table), and only with the
  flag (otherwise the ops get the table, as before)."""

import unittest
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)


class TestSharedRopeRows(CustomTestCase):
    def test_precomputed_rotation_passes_through_bitwise(self):
        from sglang_tpu.models.deepseek_v41.ops import csa2 as ops

        rng = np.random.default_rng(0)
        table = jnp.asarray(rng.standard_normal((512, 128)).astype(np.float32))
        positions = jnp.asarray(rng.integers(0, 1100, 24).astype(np.int32))
        built = ops._inverse_rope(table, positions)
        self.assertEqual(built.shape, (24, 2, 128))
        again = ops._inverse_rope(built, positions)
        np.testing.assert_array_equal(
            np.asarray(again).view(np.uint32), np.asarray(built).view(np.uint32)
        )

    def test_backend_builds_once_per_table_and_only_with_the_flag(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.attention_backend import (
            DSV41TPUAttnBackend,
        )

        calls = []

        def inverse_rope(table, positions):
            calls.append((id(table), id(positions)))
            return torch.zeros(positions.shape[0], 2, 128)

        backend = SimpleNamespace(csa2_ops=SimpleNamespace(inverse_rope=inverse_rope))
        cos_sin = DSV41TPUAttnBackend._attention_cos_sin
        metadata = SimpleNamespace(positions=torch.arange(6), inverse_rope={})
        t1, t2 = torch.zeros(4, 128), torch.ones(4, 128)
        with tpu_envs.SGLANG_TPU_DSV41_CSA2_SHARED_ROPE_ROWS.override(False):
            self.assertIs(cos_sin(backend, t1, metadata), t1)
        self.assertEqual(calls, [])
        with tpu_envs.SGLANG_TPU_DSV41_CSA2_SHARED_ROPE_ROWS.override(True):
            a = cos_sin(backend, t1, metadata)
            b = cos_sin(backend, t1, metadata)
            c = cos_sin(backend, t2, metadata)
        self.assertIs(a, b)
        self.assertIsNot(a, c)
        self.assertEqual(len(calls), 2)
        self.assertEqual(tuple(a.shape), (6, 2, 128))

    def test_public_attention_accepts_the_rotation(self):
        """The public ``attention`` wrapper takes the [T, 2, 128] rotation (and
        still the tables), and rejects a rotation built for other positions."""
        from unittest import mock

        from sglang_tpu.models.deepseek_v41.ops import csa2 as ops

        seen = []

        def op(name):
            def call(*args):
                seen.append((name, tuple(args[5].shape)))
                return args[0]

            return call

        t = 6
        q = torch.zeros(t, 8, 512, dtype=torch.bfloat16)
        args = dict(
            q=q,
            swa_pages=torch.zeros(1),
            swa_meta=torch.zeros(t, 4, dtype=torch.int32),
            swa_bounds=None,
            query_start_loc=torch.tensor([0, t], dtype=torch.int32),
            positions=torch.arange(t, dtype=torch.int32),
            sink=torch.zeros(8),
            compress_ratio=0,
            scale=1.0,
        )
        with mock.patch.object(ops, "_op", op):
            for cos_sin in (
                torch.zeros(t, 2, 128),
                torch.zeros(64, 64),
                torch.zeros(32, 128),
            ):
                ops.attention(cos_sin=cos_sin, **args)
            with self.assertRaises(ValueError):
                ops.attention(cos_sin=torch.zeros(t + 1, 2, 128), **args)
        self.assertEqual(
            seen,
            [
                ("attend_swa", (t, 2, 128)),
                ("attend_swa", (64, 64)),
                ("attend_swa", (32, 128)),
            ],
        )


if __name__ == "__main__":
    unittest.main()
