# SPDX-License-Identifier: Apache-2.0
"""CPU tests: under the TP8 layout the CSA2 attention entry refuses a query head
count other than the layer's local heads (a lost _kernel_num_heads hook would
pad q back to 64 heads and silently run at TP1 cost); off the policy it does
not check."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend
from sglang_tpu.models.deepseek_v41.attention_tp import check_local_heads


class _Reached(Exception):
    pass


def _backend(tp8):
    backend = object.__new__(DSV41TPUAttnBackend)
    backend._attn_tp8 = tp8

    def metadata(_):
        raise _Reached  # the head check passed (or did not run)

    backend.get_or_create_metadata = metadata
    return backend


class TestAttentionTpHeads(CustomTestCase):
    def test_check_local_heads(self):
        check_local_heads(8, 8, "x")
        with self.assertRaisesRegex(RuntimeError, "expected the 8 local heads"):
            check_local_heads(64, 8, "x")

    def test_attention_entry(self):
        layer = SimpleNamespace(tp_q_head_num=8, v_head_dim=512)
        padded = torch.zeros(6, 64, 512, dtype=torch.bfloat16)
        local = torch.zeros(6, 8, 512, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "CSA2 attention got 64 query heads"):
            _backend(True)._attention(q=padded, k=None, layer=layer, forward_batch=None)
        with self.assertRaises(_Reached):
            _backend(True)._attention(q=local, k=None, layer=layer, forward_batch=None)
        # Off the policy: no check (DP8 runs 64 local heads, 64 == tp_q_head_num).
        with self.assertRaises(_Reached):
            _backend(False)._attention(
                q=padded, k=None, layer=layer, forward_batch=None
            )


if __name__ == "__main__":
    unittest.main()
