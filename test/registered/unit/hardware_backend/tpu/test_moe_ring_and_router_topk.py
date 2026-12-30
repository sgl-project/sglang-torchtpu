# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for moe_ring tile-narrowing / slot selection and fused TPU
router gate+topk guards."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.router_topk import _bind_router_gate_topk_weights
from sglang_tpu.moe.router_topk_tpu import (
    FUSED_ROUTER_GATE_MAX_TOKENS,
    VALIDATED_NUM_EXPERTS,
    maybe_fused_router_gate_topk,
)

try:
    from sglang_tpu.moe.pallas import moe_ring

    _HAS_JAX = True
except Exception:
    _HAS_JAX = False

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRouterTopkGuards(CustomTestCase):
    def test_bind_router_gate_topk_weights_declines_non_tpu_or_unvalidated(self):
        # CPU weights must be declined cleanly without modifying the gate.
        gate = torch.nn.Linear(256, 288, bias=False).to(torch.bfloat16)
        moe = SimpleNamespace(gate=gate, topk=object())
        self.assertFalse(_bind_router_gate_topk_weights(moe, VALIDATED_NUM_EXPERTS))
        self.assertFalse(hasattr(gate, "_tpu_router_wk"))

        # Unvalidated expert count declines cleanly.
        gate_bad = torch.nn.Linear(256, 64, bias=False).to(torch.bfloat16)
        moe_bad = SimpleNamespace(gate=gate_bad, topk=object())
        self.assertFalse(_bind_router_gate_topk_weights(moe_bad, VALIDATED_NUM_EXPERTS))

    def test_maybe_fused_router_gate_topk_returns_none_when_ineligible(self):
        gate = torch.nn.Linear(256, 288, bias=False).to(torch.bfloat16)
        x = torch.zeros((FUSED_ROUTER_GATE_MAX_TOKENS + 1, 256), dtype=torch.bfloat16)
        self.assertIsNone(maybe_fused_router_gate_topk(x, gate, SimpleNamespace()))


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class TestMoeRingHelpers(CustomTestCase):
    def test_narrow_tile_rows(self):
        self.assertEqual(moe_ring._narrow_tile_rows((8, 16, 32), 1), (8,))
        self.assertEqual(moe_ring._narrow_tile_rows((8, 16, 32), 8), (8,))
        self.assertEqual(moe_ring._narrow_tile_rows((8, 16, 32), 12), (8, 16))
        self.assertEqual(moe_ring._narrow_tile_rows((8, 16, 32), 32), (8, 16, 32))
        self.assertEqual(moe_ring._narrow_tile_rows((8, 16, 32), 128), (8, 16, 32))

    def test_ring_slots_does_not_downgrade_dense_kernel(self):
        info = moe_ring._Tpu7xInfo()
        with (
            patch.object(moe_ring.pltpu, "get_tpu_info", return_value=info),
            patch.object(moe_ring, "fit_moe_ring", return_value=True),
            patch.object(
                moe_ring,
                "_dense",
                side_effect=lambda t, k, e, h, n, slots, *_: slots == moe_ring._SLOTS,
            ),
        ):
            self.assertEqual(
                moe_ring._ring_slots(
                    64, 4096, 512, topk=8, num_experts=288, global_num_experts=288
                ),
                moe_ring._SLOTS,
            )


if __name__ == "__main__":
    unittest.main()
