"""DeepseekV4Model._forward_layers_hc_pre_from_prev(initial_state=...): a run of
layers [0, k) followed by a run of [k, n) resumed from its mHC state equals one
run of [0, n); without the argument the loop starts from the embedding."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Layer(torch.nn.Module):
    """Reads the incoming pre-mix (None only at layer 0) and hands a new one on."""

    engram = None
    hc_boundary_fused = False
    hc_cfg = mhc.HcConfig(2, 4, 1e-5, 1e-6, 4, True, False)

    def __init__(self, index):
        super().__init__()
        self.index = index
        self.seen_pre = []

    def forward_hc_pre_from_prev(self, *, positions, state, **_):
        self.seen_pre.append(state.pre)
        pre = torch.ones(3, 2) if state.pre is None else state.pre
        residual = state.residual * pre.sum(-1)[:, None, None] + self.index
        return mhc.HcState(residual, pre * (self.index + 2))


def _model(num_layers):
    model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
    torch.nn.Module.__init__(model)
    model.layers = torch.nn.ModuleList([_Layer(i) for i in range(num_layers)])
    model.start_layer, model.end_layer = 0, num_layers
    model.pp_group = SimpleNamespace(world_size=1)
    model.engram_hasher = model.late_layer_start = None
    model.decoder_replay_tail = None
    model.dspark_layers_to_capture = None
    return model


class TestInitialStateSeam(unittest.TestCase):
    def setUp(self):
        recorder = SimpleNamespace(with_current_layer=lambda _: nullcontext())
        # A non-CUDA, non-HIP platform: the plain per-layer path of the loop.
        self._patches = [
            patch.object(deepseek_v4, "_is_cuda", False),
            patch.object(deepseek_v4, "_is_hip", False),
            patch.object(deepseek_v4, "is_cp_active", return_value=False),
            patch.object(deepseek_v4, "check_cuda_graph_backend", return_value=False),
            patch.object(
                deepseek_v4,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch.object(
                deepseek_v4,
                "get_forward",
                return_value=SimpleNamespace(sp_active=False),
            ),
        ]
        for p in self._patches:
            p.start()
        self.positions = torch.arange(3)
        self.batch = SimpleNamespace(
            positions=self.positions,
            input_ids=self.positions,
            forward_mode=ForwardMode.DECODE,
        )
        self.source = torch.arange(24.0).reshape(3, 2, 4)

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()

    def _run(self, model, **kwargs):
        p = self.positions
        return model._forward_layers_hc_pre_from_prev(
            p, self.source, self.batch, p, p, False, None, **kwargs
        )

    def test_default_starts_from_hidden_states(self):
        model = _model(3)
        residual, pre, tail = self._run(model)
        self.assertIsNone(model.layers[0].seen_pre[0])
        self.assertIsNone(tail)
        torch.testing.assert_close(pre, torch.ones(3, 2) * 2 * 3 * 4)
        self.assertEqual(residual.shape, self.source.shape)

    def test_head_then_tail_equals_whole_run(self):
        whole = self._run(_model(4))

        model = _model(4)
        model.end_layer = 2
        head_residual, head_pre, _ = self._run(model)
        model.start_layer, model.end_layer = 2, 4
        residual, pre, tail = self._run(
            model, initial_state=mhc.HcState(head_residual, head_pre)
        )
        torch.testing.assert_close(residual, whole[0])
        torch.testing.assert_close(pre, whole[1])
        self.assertIsNone(tail)
        # The tail's first layer read the head's pre-mix, not the None start.
        self.assertIs(model.layers[2].seen_pre[-1], head_pre)


if __name__ == "__main__":
    unittest.main()
