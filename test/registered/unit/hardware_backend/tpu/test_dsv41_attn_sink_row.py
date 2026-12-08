"""SGLANG_TPU_DSV41_ATTN_SINK_ROW (the TP8 layout), on CPU: each
attention layer's local sink is also bound as an f32 (1, heads) buffer on its
RadixAttention, refreshed with the sink, and csa2 takes it as is: the lowered TPU
program loses the per-call sink reshape and feeds the kernel the row."""

import re
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import attn_tp_runtime
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import attention_tp

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

HEADS = 64


def _attn(rank, attn_tp):
    from sglang.srt.models.deepseek_v4 import MqaAttentionBase

    m = object.__new__(MqaAttentionBase)
    nn.Module.__init__(m)
    m.attn_tp_size, m.attn_tp_rank = attn_tp, rank
    m.n_heads, m.n_local_heads = HEADS, HEADS // attn_tp
    m.attn_sink = nn.Parameter(torch.arange(HEADS, dtype=torch.float32) + 1)
    m._attn_sink_local = None
    m.attn_mqa = nn.Module()  # the RadixAttention the backend gets as `layer`
    return m


class _Model(nn.Module):
    def __init__(self, rank, attn_tp):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in self.layers:
            layer.self_attn = _attn(rank, attn_tp)


def _bind(model, on=True):
    with (
        mock.patch.object(
            attn_tp_runtime, "dsv41_tp8_layout_enabled", return_value=True
        ),
        tpu_envs.SGLANG_TPU_DSV41_ATTN_SINK_ROW.override(on),
    ):
        return attention_tp.bind_local_attn_sinks(model)


def _row(attn):
    return attn.attn_mqa._buffers.get(attention_tp.SINK_ROW)


class TestAttnSinkRow(CustomTestCase):
    def test_row_holds_this_ranks_heads(self):
        for attn_tp, rank in ((8, 0), (8, 5)):
            with self.subTest(attn_tp=attn_tp, rank=rank):
                model = _Model(rank, attn_tp)
                self.assertEqual(_bind(model), 2)
                attn = model.layers[1].self_attn
                heads = HEADS // attn_tp
                row = _row(attn)
                self.assertEqual(tuple(row.shape), (1, heads))
                self.assertEqual(row.dtype, torch.float32)
                self.assertTrue(torch.equal(row[0], attn._attn_sink_local[:heads]))
                self.assertTrue(row.is_contiguous())
                self.assertIn(
                    f"attn_mqa.{attention_tp.SINK_ROW}",
                    dict(attn.named_buffers()),
                )

    def test_off_binds_no_row(self):
        model = _Model(1, 8)
        self.assertEqual(_bind(model, on=False), 2)
        self.assertIsNone(_row(model.layers[0].self_attn))

    def test_refresh_follows_the_sink_in_place(self):
        model = _Model(1, 8)
        _bind(model)
        attn = model.layers[0].self_attn
        row = _row(attn)
        ptr = row.data_ptr()
        with torch.no_grad():
            attn.attn_sink.mul_(3)
        attn.refresh_attn_sink_cache()
        with tpu_envs.SGLANG_TPU_DSV41_ATTN_SINK_ROW.override(True):
            attention_tp.refresh_sink_row(None, attn)
        self.assertEqual(_row(attn).data_ptr(), ptr)
        self.assertTrue(torch.equal(row[0], attn.attn_sink.detach()[8:16]))
        # A module without a row (DP8, or the switch off) is left alone.
        plain = _attn(0, 1)
        attention_tp.refresh_sink_row(None, plain)
        self.assertIsNone(_row(plain))

    def test_row_is_never_baked(self):
        """A TP rank's row must stay a graph input (a program shared across
        ranks would carry rank 0's row); BAKE_SMALL_CONSTANTS excludes it by name,
        whatever else matches."""
        from sglang_tpu.models.deepseek_v41 import bake_small_constants as bake

        name = f"model.layers.3.self_attn.attn_mqa.{attention_tp.SINK_ROW}"
        rule, reason = bake.explain([name], torch.zeros(1, 8))
        self.assertIsNone(rule)
        self.assertTrue(reason.startswith("excluded"), reason)

    def test_refresh_hook_registered_only_with_the_switch(self):
        target = (
            "sglang.srt.models.deepseek_v4.MqaAttentionBase.refresh_attn_sink_cache"
        )
        for on in (False, True):
            with (
                tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(True),
                tpu_envs.SGLANG_TPU_DSV41_ATTN_SINK_ROW.override(on),
            ):
                targets = [spec[0] for spec in attention_tp.hook_specs()]
            self.assertEqual(target in targets, on)


@unittest.skipUnless(hasattr(pltpu, "ACC"), "CSA2 lowers on JAX with pltpu.ACC only")
class TestCsa2TakesTheRow(CustomTestCase):
    def _lowered(self, sink_shape):
        from test_dsv41_csa2_stream_metadata import _inputs, _tpu7x_info

        from sglang_tpu.models.deepseek_v41.ops import csa2 as ops_csa2

        a = _inputs(16, has_main=False)
        a["sink"] = jnp.zeros(sink_shape, jnp.float32)
        args = (a["q"], a["swa"], a["starts"], a["positions"], a["sink"])
        rest = (a["cos_sin"], a["metadata"])
        specs = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in args + rest]
        with _tpu7x_info():
            traced = jax.jit(lambda *xs: ops_csa2._attend_swa(*xs, 0.1)).trace(*specs)
            return traced.lower(lowering_platforms=("tpu",)).as_text()

    def test_row_drops_the_reshape_and_reaches_the_kernel(self):
        heads = 8
        flat = self._lowered((heads,))
        row = self._lowered((1, heads))
        reshape = f"tensor<{heads}xf32>) -> tensor<{heads}x1xf32>"
        self.assertIn(reshape, flat)
        self.assertNotIn(reshape, row)
        self.assertNotIn(f"tensor<{heads}x1xf32>", row)
        call = re.compile(r"tpu_custom_call.*")
        self.assertTrue(
            any(f"tensor<1x{heads}xf32>" in line for line in call.findall(row))
        )


if __name__ == "__main__":
    unittest.main()
