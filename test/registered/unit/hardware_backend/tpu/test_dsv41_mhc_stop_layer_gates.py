# SPDX-License-Identifier: Apache-2.0
"""Decoder replay bucket 0: the layer loop stops before ``late_layer_start``, so the
last fused boundary's gates for that layer's attention are never read. The fused
boundaries pass in-trace constants for that layer's gate scale / base instead of
its parameters: an unread parameter is dropped by lowering and direct_compile
then retains every model input."""

import sys

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from types import SimpleNamespace
from unittest import mock
from weakref import ref

import pytest
import torch

from sglang.srt.model_executor import forward_context as fc
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang_tpu.models.deepseek_v41 import decoder_replay
from sglang_tpu.models.deepseek_v41.ops import mhc as tpu_mhc

STOP = 20


class _Layer:
    def __init__(self, layer_id):
        self.layer_id = layer_id


def _boundary(layer, name="attn_hc"):
    norm = SimpleNamespace()
    setattr(norm, tpu_mhc._OWNER, (ref(layer), name))
    return SimpleNamespace(norm=norm)


def _hc():
    return SimpleNamespace(
        scale=torch.nn.Parameter(torch.full((3,), 0.5)),
        base=torch.nn.Parameter(torch.full((24,), 0.25)),
    )


def _gates(boundary, hc, stop):
    with forward_context(
        ForwardContext(attn_backend=SimpleNamespace(decoder_stop_layer=stop))
    ):
        return tpu_mhc.gate_params(boundary, hc)


def test_outside_a_forward_the_parameters_pass():
    layer, hc = _Layer(STOP), _hc()
    assert fc._current is None
    scale, base = tpu_mhc.gate_params(_boundary(layer), hc)
    assert scale is hc.scale and base is hc.base


@pytest.mark.parametrize(
    "stop, layer_id, name",
    [(None, STOP, "attn_hc"), (STOP, STOP - 1, "attn_hc"), (STOP, STOP, "ffn_hc")],
)
def test_other_boundaries_pass_the_parameters(stop, layer_id, name):
    layer, hc = _Layer(layer_id), _hc()
    scale, base = _gates(_boundary(layer, name), hc, stop)
    assert scale is hc.scale and base is hc.base


def test_a_draft_stage_with_the_same_layer_id_keeps_its_parameters():
    stage, hc = _Layer(STOP), _hc()
    stage.stage_id = STOP
    scale, base = _gates(_boundary(stage), hc, STOP)
    assert scale is hc.scale and base is hc.base


def test_the_stop_layers_attention_gates_are_constants():
    layer, hc = _Layer(STOP), _hc()
    scale, base = _gates(_boundary(layer), hc, STOP)
    for const, param in ((scale, hc.scale), (base, hc.base)):
        assert not isinstance(const, torch.nn.Parameter)
        assert const.shape == param.shape and const.dtype == torch.float32
        assert const.device == param.device
        assert torch.isfinite(const).all()


def test_fused_boundary_hands_the_kernel_the_constants(monkeypatch):
    layer, hc = _Layer(STOP), _hc()
    hc.cfg = SimpleNamespace(
        rms_eps=1e-6, eps=1e-6, sinkhorn_iters=20, mult=4, hidden=8
    )
    hc.norm = SimpleNamespace(**{tpu_mhc._PACKED: "packed"})
    boundary = _boundary(layer)
    boundary.norm_fusable = True
    boundary.norm.weight = "w"
    boundary.norm.variance_epsilon = 1e-6
    seen = []

    def op(y, flat, post, comb, packed, scale, base, *rest):
        seen.append((scale, base))
        return flat, post, comb, y, post.squeeze(-1)

    monkeypatch.setattr(tpu_mhc, "_shifted_op", op)
    monkeypatch.setattr(
        "sglang_tpu.models.deepseek_v41.kernels.mhc.shifted_post_pre_rms.is_supported_shape",
        lambda *a: True,
    )
    t = 16
    y = SimpleNamespace(
        device=SimpleNamespace(type="tpu"), dtype=torch.bfloat16, shape=(t, 8)
    )
    residual = torch.zeros((t, 4, 8), dtype=torch.bfloat16)
    coefficients = tuple(
        torch.zeros(s, dtype=torch.float32) for s in ((t, 4), (t, 4, 1), (t, 4, 4))
    )
    for stop, constant in ((None, False), (STOP, True)):
        with forward_context(
            ForwardContext(attn_backend=SimpleNamespace(decoder_stop_layer=stop))
        ):
            state = tpu_mhc.fused_boundary(hc, y, residual, coefficients, boundary, hc)
        assert state is not None
        scale, base = seen[-1]
        assert (scale is not hc.scale) == constant
        assert (base is not hc.base) == constant


def _model(start, end):
    return SimpleNamespace(late_layer_start=start, end_layer=end)


@pytest.mark.parametrize("raises", [False, True])
def test_skip_empty_decoder_arms_the_stop_layer_around_the_loop(raises):
    backend = SimpleNamespace(skips_decoder=True, decoder_stop_layer=None)
    model = _model(STOP, 43)
    inside = []

    def original(m, *args):
        inside.append((backend.decoder_stop_layer, m.end_layer))
        if raises:
            raise RuntimeError("loop")
        return "out"

    with mock.patch.object(fc, "get_attn_backend", lambda: backend):
        if raises:
            with pytest.raises(RuntimeError):
                decoder_replay.skip_empty_decoder(original, model, *(None,) * 7)
        else:
            out = decoder_replay.skip_empty_decoder(
                original, model, None, None, None, None, None, False, None
            )
            assert out == "out"
    assert inside == [(STOP, STOP)]
    assert backend.decoder_stop_layer is None and model.end_layer == 43


def test_an_outer_marker_is_restored():
    backend = SimpleNamespace(skips_decoder=True, decoder_stop_layer=7)
    with mock.patch.object(fc, "get_attn_backend", lambda: backend):
        decoder_replay.skip_empty_decoder(
            lambda m, *a: None, _model(STOP, 43), *(None,) * 5, False, None
        )
    assert backend.decoder_stop_layer == 7


def test_no_stop_layer_when_the_rank_ends_before_the_tail():
    backend = SimpleNamespace(skips_decoder=True, decoder_stop_layer=None)
    model = _model(STOP, STOP)
    inside = []

    def original(m, *args):
        inside.append(backend.decoder_stop_layer)

    with mock.patch.object(fc, "get_attn_backend", lambda: backend):
        decoder_replay.skip_empty_decoder(
            original, model, None, None, None, None, None, False, None
        )
    assert inside == [None]


def test_decoder_running_buckets_leave_the_marker_unset():
    backend = SimpleNamespace(skips_decoder=False, decoder_stop_layer=None)
    inside = []

    def original(m, *args):
        inside.append(backend.decoder_stop_layer)

    with mock.patch.object(fc, "get_attn_backend", lambda: backend):
        decoder_replay.skip_empty_decoder(
            original, _model(STOP, 43), None, None, None, None, None, False, None
        )
    assert inside == [None]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
