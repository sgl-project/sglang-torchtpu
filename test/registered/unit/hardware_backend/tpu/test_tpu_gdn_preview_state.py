# SPDX-License-Identifier: Apache-2.0
"""TpuGDNAttnBackend.read_preview_state: TPU pool layout and padding rule."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_gdn_pallas import TpuGDNAttnBackend

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTpuGdnPreviewState(CustomTestCase):
    def test_canonical_layout_padding_and_no_writes(self):
        slots, channels, width, heads, dk, dv = 5, 6, 4, 2, 3, 5
        # TpuMambaPool layouts: conv [slots, K - 1, 1, C], ssm [slots, H, d_k, d_v].
        conv = torch.randn(slots, width - 1, 1, channels)
        ssm = torch.randn(slots, heads, dk, dv)
        conv_before, ssm_before = conv.clone(), ssm.clone()

        backend = object.__new__(TpuGDNAttnBackend)
        backend._layer_state = lambda layer_id: SimpleNamespace(
            conv=[conv], temporal=ssm
        )
        backend._state_indices = torch.tensor([3, 0, -1, 1], dtype=torch.int32)
        backend._seq_lens = torch.tensor([64, 0, 0, 33], dtype=torch.int32)

        state = backend.read_preview_state(0, forward_batch=None)

        self.assertEqual(tuple(state.conv.shape), (4, channels, width - 1))
        self.assertEqual(tuple(state.ssm.shape), (4, heads, dv, dk))
        torch.testing.assert_close(state.conv[0], conv[3, :, 0, :].T)
        torch.testing.assert_close(state.ssm[3], ssm[1].transpose(-1, -2))
        # Slot 0 is the reserved padding row, and -1 also marks padding.
        self.assertEqual(state.slot_valid.tolist(), [True, False, False, True])
        self.assertIs(state.seq_lens, backend._seq_lens)
        torch.testing.assert_close(conv, conv_before)
        torch.testing.assert_close(ssm, ssm_before)


if __name__ == "__main__":
    unittest.main()
