"""SGLANG_TPU_DSV41_MHC_EXACT_POST: the exact mHC post is hooked only with the flag,
binds its op once, and serves only admitted calls (TPU, served shapes and dtypes,
measured row counts); everything else runs the original torch post."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import hooks
from sglang_tpu.models.deepseek_v41.kernels.mhc import exact_post as kernel
from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as ops

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV = tpu_envs.SGLANG_TPU_DSV41_MHC_EXACT_POST.name
CFG = SimpleNamespace(mult=4, hidden=5120)


def test_hook_specs_follow_the_flag(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert hooks.exact_post_hook_specs() == []
    monkeypatch.setenv(ENV, "1")
    specs = {
        (target, fn, kind.name) for target, fn, kind in hooks.exact_post_hook_specs()
    }
    assert specs == {
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.post_load_weights",
            ops.register_after_load,
            "AFTER",
        ),
        (
            "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark"
            ".post_load_weights",
            ops.register_after_load,
            "AFTER",
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc.post",
            ops.tpu_dsv41_mhc_exact_post,
            "AROUND",
        ),
    }


def test_hooked_post_signature():
    """The AROUND hook forwards (cfg, x, residual, post_mix, comb) positionally."""
    import inspect

    from sglang.srt.models import deepseek_v4_mhc

    params = list(inspect.signature(deepseek_v4_mhc.post).parameters)
    assert params == ["cfg", "x", "residual", "post_mix", "comb"]


def test_sum_order_table():
    assert not kernel.PAIR_ROWS & kernel.SEQ_ROWS
    assert [kernel.sum_order(t) for t in (48, 96, 144, 240)] == ["pair"] * 4
    assert [kernel.sum_order(t) for t in (64, 192, 1024, 4096)] == ["seq"] * 4
    # Not measured: not served.
    for rows in (0, 3, 120, 408, 640, 2560, 8200):
        assert kernel.sum_order(rows) is None
        assert not kernel.is_supported_shape(rows, 4, 5120)
    assert kernel.is_supported_shape(96, 4, 5120)
    assert not kernel.is_supported_shape(96, 2, 5120)
    assert not kernel.is_supported_shape(96, 4, 4096)


def test_register_binds_once(monkeypatch):
    exported = []

    class _Op:
        def register_fake(self, fake):
            self.fake = fake

    def cpu_export_jax_op(name, fn):
        exported.append((name, fn))
        return _Op()

    stub = ModuleType("sglang_tpu.pallas_jax_op")
    stub.cpu_export_jax_op = cpu_export_jax_op
    monkeypatch.setitem(sys.modules, "sglang_tpu.pallas_jax_op", stub)
    monkeypatch.setattr(ops, "_exact_post_op", None)
    ops.register_exact_post_op()
    ops.register_exact_post_op()
    assert exported == [
        ("sglang_tpu_pallas::dsv41_mhc_exact_post", kernel.exact_post_jax)
    ]
    residual = torch.empty(8, 4 * 5120, dtype=torch.bfloat16, device="meta")
    out = ops._exact_post_op.fake(None, residual, None, None)
    assert out.shape == residual.shape and out.dtype == residual.dtype


def test_register_after_load_skips_cpu_models(monkeypatch):
    monkeypatch.setattr(ops, "_exact_post_op", None)
    monkeypatch.setattr(
        ops, "register_exact_post_op", lambda: pytest.fail("must not bind")
    )
    ops.register_after_load(None, torch.nn.Linear(2, 2))
    ops.register_after_load(None, torch.nn.Module())


def _args(rows=96, device="tpu", dtype=torch.bfloat16, gate=torch.float32):
    def tensor(shape, dt):
        return SimpleNamespace(shape=shape, dtype=dt, device=torch.device("meta"))

    x = tensor((rows, 5120), dtype)
    x.device = SimpleNamespace(type=device)
    return (
        x,
        tensor((rows, 4, 5120), dtype),
        tensor((rows, 4), gate),
        tensor((rows, 4, 4), gate),
    )


def test_admits_only_served_calls(monkeypatch):
    monkeypatch.setattr(ops, "_exact_post_op", None)
    assert not ops.admits(CFG, *_args())
    monkeypatch.setattr(ops, "_exact_post_op", object())
    assert ops.admits(CFG, *_args())
    assert ops.admits(CFG, *_args(rows=4096))
    assert not ops.admits(CFG, *_args(device="cpu"))
    assert not ops.admits(CFG, *_args(rows=120))  # order not measured
    assert not ops.admits(CFG, *_args(rows=48))  # under MIN_ROWS
    assert not ops.admits(CFG, *_args(dtype=torch.float32))
    assert not ops.admits(CFG, *_args(gate=torch.bfloat16))
    assert not ops.admits(SimpleNamespace(mult=4, hidden=4096), *_args())
    x, residual, post, comb = _args()
    residual.shape = (96, 2, 5120)
    assert not ops.admits(CFG, x, residual, post, comb)


def test_hook_dispatch(monkeypatch):
    x = torch.randn(48, 5120).bfloat16()
    residual = torch.randn(48, 4, 5120).bfloat16()
    post, comb = torch.rand(48, 4), torch.rand(48, 4, 4)
    calls = []

    def original(*args):
        calls.append("original")
        return "torch"

    def op(*args):
        calls.append(args)
        return torch.zeros(48, 4 * 5120, dtype=torch.bfloat16)

    monkeypatch.setattr(ops, "_exact_post_op", op)
    # A CPU tensor is not admitted: the original runs.
    assert (
        ops.tpu_dsv41_mhc_exact_post(original, CFG, x, residual, post, comb) == "torch"
    )
    assert calls == ["original"]
    calls.clear()
    monkeypatch.setattr(ops, "admits", lambda *args: True)
    out = ops.tpu_dsv41_mhc_exact_post(original, CFG, x, residual, post, comb)
    assert out.shape == residual.shape and len(calls) == 1
    got_x, got_residual, got_post, got_comb = calls[0]
    assert got_x is x and got_post is post and got_comb is comb
    assert got_residual.shape == (48, 4 * 5120)
    assert torch.equal(got_residual, residual.flatten(1))


def test_engagement_logged_once_per_rows(monkeypatch, caplog):
    """The hook logs one '[dsv41] site=mhc_exact_post used=... rows=...' line per
    (rows, used) bucket."""
    import logging

    from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as ops

    monkeypatch.setattr(ops, "_LOGGED", set())
    monkeypatch.setattr(ops, "admits", lambda *a: False)
    cfg = object()
    x = torch.zeros(96, 8)
    with caplog.at_level(logging.INFO, logger=ops.__name__):
        for _ in range(3):
            ops.tpu_dsv41_mhc_exact_post(lambda *a: "orig", cfg, x, None, None, None)
        ops.tpu_dsv41_mhc_exact_post(
            lambda *a: "orig", cfg, torch.zeros(144, 8), None, None, None
        )
    lines = [
        r.getMessage() for r in caplog.records if "mhc_exact_post" in r.getMessage()
    ]
    assert lines == [
        "[dsv41] site=mhc_exact_post used=False rows=96",
        "[dsv41] site=mhc_exact_post used=False rows=144",
    ]


def test_min_rows_env(monkeypatch):
    """SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS raises the engagement floor (never
    below MIN_ROWS); unset keeps MIN_ROWS."""
    from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as ops

    monkeypatch.delenv("SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS", raising=False)
    assert ops.min_rows() == ops.MIN_ROWS == 96
    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS", "1024")
    assert ops.min_rows() == 1024
    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS", "8")
    assert ops.min_rows() == 96


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
