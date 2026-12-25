# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for DCP8 hierarchical reduce-scatter topology/padding helpers,
zero-rope ragged MLA VMEM sizing, and local-DCP kpool expansion signatures."""

import inspect
import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kernels.dcp_hier_reduce_scatter import (
    DEFAULT_TP8_ICI_PEER_OFFSETS,
    _resolve_tp8_ici_peer_offsets,
    padded_tokens,
)

try:
    import jax.numpy as jnp

    from sglang_tpu.attention.pallas.mla_sparse import ragged
    from sglang_tpu.attention.pallas.mla_sparse_dcp import sparse_mla_attention_dcp

    _HAS_JAX = True
except Exception:
    _HAS_JAX = False

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeFlat:
    def __init__(self, devices):
        self.flat = devices


class TestDcpHierReduceScatterHelpers(CustomTestCase):
    def test_padded_tokens_rounds_to_even(self):
        self.assertEqual(padded_tokens(1), 2)
        self.assertEqual(padded_tokens(2), 2)
        self.assertEqual(padded_tokens(3), 4)
        self.assertEqual(padded_tokens(48), 48)

    def test_resolve_tp8_ici_peer_offsets_standalone(self):
        gray_coords = [
            (0, 0, 0),
            (0, 0, 0),
            (0, 1, 0),
            (0, 1, 0),
            (1, 1, 0),
            (1, 1, 0),
            (1, 0, 0),
            (1, 0, 0),
        ]
        mesh = SimpleNamespace(
            devices=_FakeFlat(
                [SimpleNamespace(id=i, coords=c) for i, c in enumerate(gray_coords)]
            )
        )
        self.assertEqual(_resolve_tp8_ici_peer_offsets(mesh), (2, 6))
        self.assertEqual(
            _resolve_tp8_ici_peer_offsets(SimpleNamespace(devices=None)),
            DEFAULT_TP8_ICI_PEER_OFFSETS,
        )


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class TestRaggedZeroRopeAndLocalTopk(CustomTestCase):
    def test_infer_bucketed_vmem_limit_drops_rope_budget_when_none(self):
        with_rope = ragged._infer_bucketed_vmem_limit(
            max_blocks_per_dma=32,
            nope_shape=(64, 512, 128),
            nope_dtype=jnp.uint8,
            rope_shape=(64, 128, 128),
            rope_dtype=jnp.uint8,
            num_heads=64,
            head_dim=640,
            q_dtype=jnp.bfloat16,
        )
        without_rope = ragged._infer_bucketed_vmem_limit(
            max_blocks_per_dma=32,
            nope_shape=(64, 512, 128),
            nope_dtype=jnp.uint8,
            rope_shape=None,
            rope_dtype=None,
            num_heads=64,
            head_dim=512,
            q_dtype=jnp.bfloat16,
        )
        self.assertLess(without_rope, with_rope)
        self.assertGreaterEqual(without_rope, 16 << 20)
        self.assertLessEqual(with_rope, 60 << 20)

    def test_sparse_mla_attention_dcp_accepts_topk_is_local(self):
        sig = inspect.signature(sparse_mla_attention_dcp)
        self.assertIn("topk_is_local", sig.parameters)
        self.assertIs(sig.parameters["topk_is_local"].default, False)


if __name__ == "__main__":
    unittest.main()
