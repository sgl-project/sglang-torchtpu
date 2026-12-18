"""SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE, on CPU: the fused prefill gate kernel (Pallas
interpret mode) matches the stock gate hook within tolerance on whole rows and
keeps the sign of -0 in signed_sqrt; the hook routes only prefill-sized BF16
forwards to it, keeps image tokens, and leaves everything else on the stock path."""

import sys
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41 import engram_prefill_gate as epg

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

HC, DIM, EPS, CLAMP = 4, 256, 1e-6, 1e-6


def _inputs(rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, HC, DIM, generator=g).bfloat16()
    kv = torch.randn(rows, (HC + 1) * DIM, generator=g).bfloat16()
    qw = torch.rand(HC, DIM, generator=g) + 0.5
    kw = torch.rand(HC, DIM, generator=g) + 0.5
    return x, kv, qw, kw


def _stock(x, kv, qw, kw, input_ids=None, image_token_id=None):
    from sglang_tpu.models.deepseek_v41 import hooks

    with mock.patch.object(hooks, "_ENGRAM_PREFILL_GATE", [False]):
        return hooks.tpu_dsv41_engram_gate(
            None, x, kv, qw, kw, EPS, CLAMP, input_ids, image_token_id
        )


def test_kernel_matches_the_stock_gate():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np

    for rows in (32, 96):
        x, kv, qw, kw = _inputs(rows, rows)
        want = _stock(x, kv, qw, kw).float().numpy()
        to_j = lambda t: jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)  # noqa: E731
        got = epg.prefill_gate(
            to_j(x),
            to_j(kv),
            jnp.asarray((qw * kw).numpy()),
            eps=EPS,
            clamp_value=CLAMP,
            interpret=True,
        )
        got = np.asarray(jax.device_get(got).astype(jnp.float32))
        scale = np.abs(want).max()
        assert np.abs(got - want).max() <= 1e-2 * scale, rows
        # Most elements are bitwise equal (only reduction order differs).
        assert (got == want).mean() > 0.99, rows
        # Positive control: a wrong weight breaks it.
        bad = epg.prefill_gate(
            to_j(x),
            to_j(kv),
            jnp.asarray((qw * kw).numpy()[::-1].copy()),
            eps=EPS,
            clamp_value=CLAMP,
            interpret=True,
        )
        bad = np.asarray(jax.device_get(bad).astype(jnp.float32))
        assert np.abs(bad - want).max() > 1e-2 * scale, rows


def test_signed_sqrt_keeps_negative_zero():
    pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np

    out = np.asarray(epg._signed_sqrt(jnp.array([-0.0, 0.0, -4.0, 9.0]), 1e-6))
    assert np.signbit(out[0]) and not np.signbit(out[1])
    np.testing.assert_allclose(out[2:], [-2.0, 3.0])


def _routed(monkeypatch, min_rows=64):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import hooks

    monkeypatch.setenv(
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE_MIN_ROWS.name, str(min_rows)
    )
    monkeypatch.setattr(hooks, "_ENGRAM_PREFILL_GATE", [True])
    monkeypatch.setattr(epg, "_DISABLED", [False])
    calls = []

    def fake_op(x, kv, weight):
        calls.append(tuple(x.shape))
        return torch.ones_like(x)

    monkeypatch.setattr(epg, "_OPS", {(HC, DIM, EPS, CLAMP, False): fake_op})
    return hooks, calls


def test_hook_routes_prefill_rows_and_keeps_image_tokens(monkeypatch):
    hooks, calls = _routed(monkeypatch)
    x, kv, qw, kw = _inputs(64)
    ids = torch.full((64,), 5)
    ids[7] = 99
    out = hooks.tpu_dsv41_engram_gate(None, x, kv, qw, kw, EPS, CLAMP, ids, 99)
    assert calls == [(64, HC, DIM)]
    assert torch.equal(out[7], x[7]) and torch.equal(out[0], torch.ones_like(x[0]))


@pytest.mark.parametrize(
    "rows,dtype",
    [(32, torch.bfloat16), (80, torch.bfloat16), (64, torch.float32)],
)
def test_hook_keeps_the_stock_gate_otherwise(monkeypatch, rows, dtype):
    """Below MIN_ROWS, rows not a multiple of 32, or non-BF16: the stock gate."""
    hooks, calls = _routed(monkeypatch)
    x, kv, qw, kw = _inputs(rows)
    x, kv = x.to(dtype), kv.to(dtype)
    out = hooks.tpu_dsv41_engram_gate(None, x, kv, qw, kw, EPS, CLAMP)
    assert calls == []
    assert torch.equal(out, _stock(x, kv, qw, kw))


def test_hook_off_and_disabled_keep_the_stock_gate(monkeypatch):
    hooks, calls = _routed(monkeypatch)
    x, kv, qw, kw = _inputs(64)
    monkeypatch.setattr(epg, "_DISABLED", [True])
    hooks.tpu_dsv41_engram_gate(None, x, kv, qw, kw, EPS, CLAMP)
    monkeypatch.setattr(epg, "_DISABLED", [False])
    monkeypatch.setattr(hooks, "_ENGRAM_PREFILL_GATE", [False])
    hooks.tpu_dsv41_engram_gate(None, x, kv, qw, kw, EPS, CLAMP)
    assert calls == []


def test_hook_specs_only_with_env(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import hooks

    monkeypatch.setattr(hooks, "_ENGRAM_PREFILL_GATE", [False])
    monkeypatch.delenv(
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE.name, raising=False
    )
    assert hooks.engram_prefill_gate_hook_specs() == []
    assert hooks._ENGRAM_PREFILL_GATE == [False]
    monkeypatch.setenv(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE.name, "1")
    specs = hooks.engram_prefill_gate_hook_specs()
    assert len(specs) == 1 and hooks._ENGRAM_PREFILL_GATE == [True]


def test_op_name_is_an_identifier():
    for eps, clamp in ((1e-6, 1e-6), (1e-5, 1e20), (1e-6, float("inf"))):
        assert epg._op_name(4, 5120, eps, clamp).split("::")[1].isidentifier()


def test_unprepared_constants_keep_the_stock_gate(monkeypatch):
    """No op built at load for these constants: nothing is built in the forward."""
    hooks, calls = _routed(monkeypatch)
    monkeypatch.setattr(epg, "_OPS", {})
    built = []
    monkeypatch.setattr(epg, "_gate_op", lambda *a: built.append(a))
    x, kv, qw, kw = _inputs(64)
    out = hooks.tpu_dsv41_engram_gate(None, x, kv, qw, kw, EPS, CLAMP)
    assert calls == [] and built == []
    assert torch.equal(out, _stock(x, kv, qw, kw))


def test_dispatch_survives_dynamo_fullgraph(monkeypatch):
    """The forward path only reads the prepared-op dict: fullgraph capture works."""
    hooks, calls = _routed(monkeypatch)
    x, kv, qw, kw = _inputs(64)
    w = qw * kw

    @torch.compile(fullgraph=True, backend="eager")
    def f(x, kv, w):
        return epg.gate(x, kv, w, EPS, CLAMP)

    out = f(x, kv, w)
    assert out.shape == x.shape


# SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT: the op takes and returns flat rows.


def test_flat_kernel_is_the_same_kernel():
    """prefill_gate_flat on [T, hc * dim] rows is bitwise the 3-D form, reshaped."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np

    rows = 64
    x, kv, qw, kw = _inputs(rows, 3)
    to_j = lambda t: jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)  # noqa: E731
    w = jnp.asarray((qw * kw).numpy())
    three_d = epg.prefill_gate(
        to_j(x), to_j(kv), w, eps=EPS, clamp_value=CLAMP, interpret=True
    )
    flat = epg.prefill_gate_flat(
        to_j(x).reshape(rows, HC * DIM),
        to_j(kv),
        w,
        eps=EPS,
        clamp_value=CLAMP,
        interpret=True,
    )
    bits = lambda a: np.asarray(jax.device_get(a)).view(np.uint16)  # noqa: E731
    assert flat.shape == (rows, HC * DIM)
    np.testing.assert_array_equal(bits(flat), bits(three_d).reshape(rows, HC * DIM))


def test_no_relayout_routes_flat_rows_and_views_them(monkeypatch):
    hooks, calls = _routed(monkeypatch)
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setenv(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT.name, "1")
    flat_calls = []

    def fake_flat_op(x, kv, weight):
        flat_calls.append(tuple(x.shape))
        return torch.arange(x.numel(), dtype=torch.float32).view(x.shape).bfloat16()

    monkeypatch.setitem(epg._OPS, (HC, DIM, EPS, CLAMP, True), fake_flat_op)
    x, kv, qw, kw = _inputs(64)
    ids = torch.full((64,), 5)
    ids[3] = 99
    out = hooks.tpu_dsv41_engram_gate(None, x, kv, qw, kw, EPS, CLAMP, ids, 99)
    assert calls == [] and flat_calls == [(64, HC * DIM)]
    assert out.shape == (64, HC, DIM)
    want = torch.arange(64 * HC * DIM, dtype=torch.float32).view(64, HC, DIM)
    want = want.bfloat16()
    want[3] = x[3]
    assert torch.equal(out, want)


def test_no_relayout_without_the_flat_op_keeps_the_stock_gate(monkeypatch):
    """Flag on but only the 3-D op prepared (load ran with the flag off)."""
    hooks, calls = _routed(monkeypatch)
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setenv(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT.name, "1")
    x, kv, qw, kw = _inputs(64)
    out = hooks.tpu_dsv41_engram_gate(None, x, kv, qw, kw, EPS, CLAMP)
    assert calls == []
    assert torch.equal(out, _stock(x, kv, qw, kw))


def test_flat_op_name_differs():
    flat = epg._op_name(4, 5120, 1e-6, 1e-6, flat=True)
    assert flat != epg._op_name(4, 5120, 1e-6, 1e-6)
    assert flat.split("::")[1].isidentifier()


@pytest.mark.parametrize("on", [False, True])
def test_prepare_builds_the_form_of_the_flag(monkeypatch, on):
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setenv(
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT.name, "1" if on else "0"
    )
    built = []
    monkeypatch.setattr(epg, "_gate_op", lambda *a: built.append(a))
    monkeypatch.setattr(epg, "_DISABLED", [False])

    class FakeEngram(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_weight = torch.nn.Parameter(torch.ones(HC, DIM))
            self.eps, self.clamp_value = EPS, CLAMP

    from sglang.srt.layers import engram

    monkeypatch.setattr(engram, "Engram", FakeEngram)
    model = torch.nn.Sequential(FakeEngram(), FakeEngram())
    assert epg.prepare_model(model) == 2
    assert built == [(HC, DIM, EPS, CLAMP, on)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
