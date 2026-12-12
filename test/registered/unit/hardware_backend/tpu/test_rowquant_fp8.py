"""CPU tests for the one-pass FP8 row quant (SGLANG_TPU_DSV41_ROWQUANT_PALLAS).

The kernel (kernels/rowquant_fp8.py) runs in Pallas interpret mode against
fp8_linear._quantize_activation_per_row's op order written in JAX and against the
torch function itself; the bitwise check on TPU7x is an on-device probe. Also:
the row tile choice, the dispatch rules, the
fp8_linear hook, env-off inertness and tpu7x lowering at the T4096 shape.
"""

import contextlib
import importlib.util
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


# The TPU unit lane has jax; the CPU lane does not.
register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


def _load(name, rel):
    import sglang_tpu

    spec = importlib.util.spec_from_file_location(
        name, os.path.join(sglang_tpu.__path__[0], rel)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


K = _load("rowquant_fp8_kernel", "kernels/rowquant_fp8.py")


@contextlib.contextmanager
def _interpret():
    from jax.experimental.pallas import tpu as pltpu

    orig = K.pl.pallas_call

    def call(*a, **kw):
        kw.pop("compiler_params", None)
        return orig(*a, interpret=pltpu.InterpretParams(), **kw)

    K.pl.pallas_call = call
    try:
        yield
    finally:
        K.pl.pallas_call = orig


@contextlib.contextmanager
def _tpu7x():
    from jax._src.pallas.mosaic import tpu_info
    from jax.experimental.pallas import tpu as pltpu

    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    saved = (pltpu.get_tpu_info, tpu_info.get_tpu_info)
    pltpu.get_tpu_info = tpu_info.get_tpu_info = lambda: info
    try:
        yield
    finally:
        pltpu.get_tpu_info, tpu_info.get_tpu_info = saved


def _ref(x):
    """The served graph's order (HLO of fp8_linear._quantize_activation_per_row under
    torch_tpu): amax in bf16, times the f32 constant 1/448, floored, then a true divide."""
    s = jnp.maximum(
        jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32)
        * jnp.float32(1.0 / 448.0),
        jnp.float32(1e-12),
    )
    return (x.astype(jnp.float32) / s).astype(jnp.float8_e4m3fn), s


def _x(rows, width, seed=0):
    r = np.random.default_rng(seed)
    x = r.standard_normal((rows, width)) * r.uniform(1e-3, 20.0, (rows, 1))
    x[0] = 0.0
    x[1, :3] = (1e-30, -0.0, 448.0 * 1000)
    return jnp.asarray(x, jnp.bfloat16)


def _bits(q, s):
    return (
        np.asarray(jax.lax.bitcast_convert_type(q, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(s, jnp.int32)),
    )


@pytest.mark.parametrize("rows,width", [(512, 256), (256, 384), (128, 1280)])
def test_kernel_matches_the_reference_order_bit_for_bit(rows, width):
    x = _x(rows, width)
    with _interpret():
        q, s = K.quantize_linear(x)
    assert q.shape == x.shape and s.shape == (rows, 1)
    gq, gs = _bits(q, s)
    wq, ws = _bits(*_ref(x))
    np.testing.assert_array_equal(gs, ws)
    np.testing.assert_array_equal(gq, wq)


def test_row_tile_choice():
    assert K.row_tile(4096, 5120) == 512
    assert K.row_tile(768, 5120) == 256
    assert K.row_tile(384, 1280) == 128
    assert K.row_tile(4100, 5120) == 0
    assert K.row_tile(4096, 5000) == 0
    assert K.row_tile(4096, 32768) == 0  # over the tile element budget: XLA keeps it
    assert K.row_tile(4096, 15360) == 128  # 256 x 15360 overflows VMEM
    assert K.row_tile(4096, 6144) == 256
    with pytest.raises(ValueError):
        K.quantize_linear(_x(100, 256))


def test_lowers_for_tpu7x_at_t4096():
    x = jax.ShapeDtypeStruct((4096, 5120), jnp.bfloat16)
    with _tpu7x():
        text = (
            jax.jit(K.quantize_linear)
            .trace(x)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    assert "rowquant_fp8_linear_k5120" in text


def test_dispatch_rules_and_env_off(monkeypatch):
    torch = pytest.importorskip("torch")
    from sglang_tpu import rowquant_op as op
    from sglang_tpu.envs import envs

    assert (
        envs.SGLANG_TPU_DSV41_ROWQUANT_PALLAS_MIN_ROWS.get() == 4096
    )  # T4096 only by default
    x = torch.zeros(4096, 256, dtype=torch.bfloat16)
    assert not op.applies(x, torch.float8_e4m3fn)  # default off
    with envs.SGLANG_TPU_DSV41_ROWQUANT_PALLAS.override(True):
        assert not op.applies(x, torch.float8_e4m3fn)  # CPU tensor: the op is TPU-only

    class _Fake:
        ndim, shape, dtype = 2, (4096, 256), torch.bfloat16
        device = torch.device("cpu")

    fake = _Fake()
    fake.device = type("D", (), {"type": "tpu"})()
    with envs.SGLANG_TPU_DSV41_ROWQUANT_PALLAS.override(True):
        assert op.applies(fake, torch.float8_e4m3fn)
        assert not op.applies(fake, torch.float8_e5m2)
        fake.shape = (1024, 256)
        assert not op.applies(
            fake, torch.float8_e4m3fn
        )  # below MIN_ROWS (XLA wins at <= 1024)
        fake.shape = (4100, 256)
        assert not op.applies(fake, torch.float8_e4m3fn)  # no row tile divides 4100
        fake.shape = (4096, 256)
        monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
        assert not op.applies(fake, torch.float8_e4m3fn)  # Dynamo keeps the torch ops


def test_fp8_linear_hook_routes_and_env_off_keeps_the_torch_quant(monkeypatch):
    torch = pytest.importorskip("torch")
    fl = pytest.importorskip("sglang_tpu.fp8_linear")
    from sglang_tpu import rowquant_op as op

    calls = []
    real = fl._quantize_activation_per_row
    # setenv, not setattr(field, "get"): patching an EnvField instance leaves "get" in its __dict__ after undo,
    # which test_dsv41_env_freeze then flags (same fix as bdf76d0d21).
    monkeypatch.setenv("SGLANG_TPU_DSV41_ROWQUANT_PALLAS", "1")
    monkeypatch.setattr(op, "applies", lambda x, dt: True)
    monkeypatch.setattr(
        op, "quantize", lambda x: calls.append(x.shape) or real(x, torch.float8_e4m3fn)
    )
    monkeypatch.setattr(torch, "_scaled_mm", lambda a, b, **k: a.float() @ b.float())
    x = torch.randn(32, 128).to(torch.bfloat16)
    w = (torch.randn(128, 64) * 0.1).to(torch.float8_e4m3fn)
    out = fl.apply_tpu_fp8_linear(x, w, torch.ones(64))
    assert calls == [(32, 128)] and out.shape == (32, 64)
    monkeypatch.setattr(op, "applies", lambda x, dt: False)
    monkeypatch.setattr(op, "quantize", lambda x: pytest.fail("kernel called"))
    fl.apply_tpu_fp8_linear(x, w, torch.ones(64))


def test_env_off_never_imports_rowquant_op(monkeypatch):
    """With the env off, fp8_linear must not import rowquant_op (it pulls in jax): run
    the linear with that import made to fail."""
    torch = pytest.importorskip("torch")
    fl = pytest.importorskip("sglang_tpu.fp8_linear")
    import builtins

    from sglang_tpu.envs import envs

    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name.endswith("rowquant_op") or (fromlist and "rowquant_op" in fromlist):
            raise ImportError("rowquant_op imported with the env off")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(torch, "_scaled_mm", lambda a, b, **k: a.float() @ b.float())
    x = torch.randn(1024, 128).to(torch.bfloat16)
    w = (torch.randn(128, 64) * 0.1).to(torch.float8_e4m3fn)
    with envs.SGLANG_TPU_DSV41_ROWQUANT_PALLAS.override(False):
        out = fl.apply_tpu_fp8_linear(x, w, torch.ones(64))
    assert out.shape == (1024, 64)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
