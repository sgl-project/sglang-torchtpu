# SPDX-License-Identifier: Apache-2.0
"""CPU tests for DeepSeek-V4.1 attention-TP sink binding (attention_tp, the TP8
layout): each
rank's sink slice is a registered buffer built outside any trace, core's lazy
path returns it, and refreshes (post-load and direct update) keep its storage."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from unittest import mock

import torch
from torch import nn

from sglang.test.test_utils import CustomTestCase
from sglang_tpu import attn_tp_runtime
from sglang_tpu.models.deepseek_v41 import attention_tp

HEADS = 64
TP = 8
LOCAL = HEADS // TP


def _attn(rank, attn_tp=TP):
    from sglang.srt.models.deepseek_v4 import MqaAttentionBase

    m = object.__new__(MqaAttentionBase)
    nn.Module.__init__(m)
    m.attn_tp_size, m.attn_tp_rank = attn_tp, rank
    m.n_heads, m.n_local_heads = HEADS, HEADS // attn_tp
    m.attn_sink = nn.Parameter(torch.arange(HEADS, dtype=torch.float32) + 1)
    m._attn_sink_local = None
    return m


class _Model(nn.Module):
    def __init__(self, rank, attn_tp=TP):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in self.layers:
            layer.attn = _attn(rank, attn_tp)


def _on(enabled=True):
    return mock.patch.object(
        attn_tp_runtime, "dsv41_tp8_layout_enabled", return_value=enabled
    )


class TestAttentionTpSinks(CustomTestCase):
    def test_bound_buffer_holds_this_ranks_slice(self):
        for rank in (0, 3, 7):
            model = _Model(rank)
            with _on():
                self.assertEqual(attention_tp.bind_local_attn_sinks(model), 2)
            attn = model.layers[0].attn
            self.assertIn("_attn_sink_local", dict(attn.named_buffers()))
            want = torch.zeros(HEADS)
            want[:LOCAL] = (
                torch.arange(LOCAL * rank, LOCAL * rank + LOCAL, dtype=torch.float32)
                + 1
            )
            self.assertTrue(torch.equal(attn._attn_sink_local, want))
            # Core's lazy path now returns a view of the bound buffer.
            got = attn._local_attn_sink(kernel_num_heads=LOCAL)
            self.assertEqual(got.data_ptr(), attn._attn_sink_local.data_ptr())
            self.assertTrue(torch.equal(got, want[:LOCAL]))

    def test_refreshes_keep_the_storage(self):
        model = _Model(1)
        with _on():
            attention_tp.bind_local_attn_sinks(model)
        attn = model.layers[1].attn
        ptr = attn._attn_sink_local.data_ptr()
        with torch.no_grad():
            attn.attn_sink.mul_(10)
        attn.refresh_attn_sink_cache()  # core's post-load refresh
        self.assertEqual(attn._attn_sink_local.data_ptr(), ptr)
        self.assertTrue(
            torch.equal(
                attn._attn_sink_local[:LOCAL],
                attn.attn_sink.detach()[LOCAL : 2 * LOCAL],
            )
        )
        # The direct-update path (no post-load hooks): only modules it wrote.
        with torch.no_grad():
            attn.attn_sink.add_(1)
            model.layers[0].attn.attn_sink.add_(1)
        before0 = model.layers[0].attn._attn_sink_local.clone()
        attention_tp.refresh_local_attn_sinks_after_direct_update(
            None, model, [("layers.1.attn.attn_sink", None)]
        )
        self.assertEqual(attn._attn_sink_local.data_ptr(), ptr)
        self.assertTrue(
            torch.equal(
                attn._attn_sink_local[:LOCAL],
                attn.attn_sink.detach()[LOCAL : 2 * LOCAL],
            )
        )
        self.assertTrue(torch.equal(model.layers[0].attn._attn_sink_local, before0))

    def test_rebind_keeps_the_storage(self):
        model = _Model(0)
        with _on():
            attention_tp.bind_local_attn_sinks(model)
            ptr = model.layers[0].attn._attn_sink_local.data_ptr()
            attention_tp.bind_local_attn_sinks(model)
        self.assertEqual(model.layers[0].attn._attn_sink_local.data_ptr(), ptr)

    def test_inert_off_policy_and_at_attn_tp_1(self):
        model = _Model(1)
        with _on(False):
            self.assertEqual(attention_tp.bind_local_attn_sinks(model), 0)
        self.assertIsNone(model.layers[0].attn._attn_sink_local)
        tp1 = _Model(0, attn_tp=1)
        with _on():
            self.assertEqual(attention_tp.bind_local_attn_sinks(tp1), 0)
        self.assertIs(
            tp1.layers[0].attn._local_attn_sink(), tp1.layers[0].attn.attn_sink
        )

    def test_hook_registered_only_with_the_switch(self):
        from sglang_tpu.envs import envs as tpu_envs

        with tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(False):
            self.assertEqual(attention_tp.hook_specs(), [])
        with tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(True):
            self.assertEqual(len(attention_tp.hook_specs()), 1)


if __name__ == "__main__":
    unittest.main()
