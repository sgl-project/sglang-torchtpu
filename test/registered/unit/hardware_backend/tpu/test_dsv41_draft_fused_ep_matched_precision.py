# SPDX-License-Identifier: Apache-2.0
"""The matched draft MoE's XLA arithmetic keeps every BF16 rounding of the
default path under any XLA flags.

XLA allows excess precision by default (xla_allow_excess_precision): it may keep
f32 between BF16 ops and drop a BF16 convert. The served matched op is exported
through torch_tpu without that flag cleared, so every BF16 rounding the matched
path relies on outside Pallas (router scores, BF16 router weights, the XLA
combine fold with the routed scale, the shared expert's activation and partials)
goes through lax.reduce_precision. Each function is jitted (so XLA may fuse) and
compared bitwise with an independent numpy oracle (each BF16 op computed in f32
and rounded with ml_dtypes). This file runs as is (default flags) and once more
in a subprocess with --xla_allow_excess_precision=false; both must hold.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import os
import subprocess
import sys
import types

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
ml_dtypes = pytest.importorskip("ml_dtypes")


def _stub_torch_tpu():
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return
    except ImportError:
        pass
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None


_stub_torch_tpu()

import jax.numpy as jnp  # noqa: E402

from sglang_tpu import fp8_swiglu_mlp as fsm  # noqa: E402
from sglang_tpu.models.deepseek_v41 import draft_moe_matched_ref as mref  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import (  # noqa: E402
    layer_k512,
)

STRICT = "--xla_allow_excess_precision=false"
E = 8
# The two router fixtures: (logit A, logit B, bias A) for the last of three slots
# behind two higher experts; the default path picks A (expert 2).
FIXTURES = {
    "s3_bias0005": (0.0, 0.00390625, 0.0005),
    "codex_bias001": (0.7421875, 0.75, 0.001),
}


def _bf16(a):
    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _oracle_scores(logits):
    x = _bf16(logits)
    with np.errstate(over="ignore"):
        sp = np.where(x > 20.0, x, _bf16(np.log1p(_bf16(np.exp(x)))))
    return _bf16(np.sqrt(sp))


def _oracle_route(logits, bias, topk):
    scores = _oracle_scores(logits)
    ids = np.argsort(-(scores + bias[None, :]), axis=-1, kind="stable")[:, :topk]
    w = np.take_along_axis(scores, ids, axis=-1)
    w = w / (w.sum(-1, keepdims=True, dtype=np.float32) + np.float32(1e-20))
    return ids, w.astype(np.float32)


def _fixture(a, b, bias_a, rows=8):
    g = np.full((rows, E), -5.0, np.float32)
    g[:, 0], g[:, 1], g[:, 2], g[:, 3] = 5.0, 4.0, a, b
    bias = np.zeros(E, np.float32)
    bias[2] = bias_a
    return g, bias


def _random_logits(rows=64, seed=0):
    rng = np.random.default_rng(seed)
    g = _bf16(rng.normal(0, 3, (rows, E)))
    g[0, 0] = 25.0  # passthrough
    g[1, 1] = 20.0  # at the threshold: softplus
    return g


_scores = jax.jit(lambda x: layer_k512.bq_router_scores(x, "sqrtsoftplus"))


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_router_fixtures_bitwise(name):
    """bq_router_scores (jitted) equals the oracle bitwise and the default path's
    pick follows, on both fixtures."""
    g, bias = _fixture(*FIXTURES[name])
    got = np.asarray(_scores(jnp.asarray(g)))
    np.testing.assert_array_equal(got, _oracle_scores(g))
    ids = np.argsort(-(got + bias), axis=-1, kind="stable")[:, :3]
    assert sorted(ids[0].tolist()) == [0, 1, 2]
    # The BF16 router weights select_local passes the combine (renormalized,
    # bf16_round): the oracle's, rounded.
    w = np.take_along_axis(got, ids, axis=-1)
    w = w / (w.sum(-1, keepdims=True, dtype=np.float32) + np.float32(1e-20))
    rounded = np.asarray(jax.jit(layer_k512.bf16_round)(jnp.asarray(w)))
    np.testing.assert_array_equal(rounded, _bf16(_oracle_route(g, bias, 3)[1]))


def test_router_random_bitwise():
    g = _random_logits()
    np.testing.assert_array_equal(
        np.asarray(_scores(jnp.asarray(g))), _oracle_scores(g)
    )


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_reference_router_bitwise(name):
    g, bias = _fixture(*FIXTURES[name])
    route = jax.jit(lambda x, b: mref.fallback_route(x, b, topk=3))
    w, ids = route(jnp.asarray(g), jnp.asarray(bias))
    o_ids, o_w = _oracle_route(g, bias, 3)
    np.testing.assert_array_equal(np.asarray(ids), o_ids)
    # Weights: the BF16 values the combine reads (the f32 division by a
    # broadcast denominator is a reciprocal multiply on CPU XLA).
    np.testing.assert_array_equal(_bf16(np.asarray(w)), _bf16(o_w))


def _oracle_fold(outs, weights, addend, scale):
    """Per row: f32 sum over k (slot order) of BF16 outputs times BF16 weights,
    rounded; times the BF16 routed scale, rounded; plus the BF16 shared output,
    rounded."""
    t, k, h = outs.shape
    total = np.zeros((t, h), np.float32)
    w = _bf16(weights)
    for j in range(k):
        total = (total + _bf16(outs[:, j]) * w[:, j : j + 1]).astype(np.float32)
    routed = _bf16(_bf16(total) * np.float32(_bf16(scale)))
    return _bf16(_bf16(addend) + routed)


def test_combine_fold_bitwise():
    """The XLA combine epilogue with the strict fold (jitted) equals the oracle."""
    rng = np.random.default_rng(3)
    t, k, h = 16, 3, 256
    outs = _bf16(rng.normal(0, 2, (t, k, h)))
    weights = _bf16(rng.uniform(0, 1, (t, k)))
    weights[0] = _bf16(np.float32(1.0 / 3.0))
    outs[0] = _bf16([[2.046875], [3.34375], [-3.3125]])
    addend = _bf16(rng.normal(0, 2, (t, h)))
    arrivals = jnp.asarray(outs.reshape(t * k, h // 128, 128), jnp.bfloat16)
    pos = jnp.arange(t * k, dtype=jnp.int32).reshape(t, k)

    @jax.jit
    def fold(arrivals, weights, addend):
        return layer_k512._combine_arrivals_fs(
            arrivals,
            jnp.ones((8, 128), jnp.float32),
            pos,
            jnp.zeros_like(pos),
            weights,
            jnp.bfloat16,
            decode=False,
            fold=(jnp.ones((t,), bool), addend, 1.5),
            strict_bf16=True,
        )

    got = np.asarray(
        fold(arrivals, jnp.asarray(weights), jnp.asarray(addend, jnp.bfloat16)),
        np.float32,
    )
    np.testing.assert_array_equal(got, _oracle_fold(outs, weights, addend, 1.5))


def test_routed_partial_bitwise():
    rng = np.random.default_rng(4)
    outs = _bf16(rng.normal(0, 2, (16, 3, 128)))
    weights = rng.uniform(0, 1, (16, 3)).astype(np.float32)
    weights[0] = [0.3, 0.0, 0.0]
    outs[0, 0] = 1.0
    got = jax.jit(lambda o, w: mref.routed_partial(o, w, 1.5))(
        jnp.asarray(outs, jnp.bfloat16), jnp.asarray(weights)
    )
    got = np.asarray(got, np.float32)
    want = _oracle_fold(outs, weights, np.zeros((16, 128), np.float32), 1.5)
    np.testing.assert_array_equal(got, want)
    assert got[0, 0] == 0.451171875


def _oracle_swiglu(gate, up, limit=10.0):
    g = np.minimum(_bf16(gate), np.float32(limit))
    u = np.clip(_bf16(up), -limit, limit).astype(np.float32)
    silu = _bf16(g / (np.float32(1.0) + np.exp(-g)))
    return _bf16(silu * u)


def test_shared_activation_bitwise():
    rng = np.random.default_rng(5)
    gate = _bf16(rng.normal(0, 6, (32, 256)))
    up = _bf16(rng.normal(0, 6, (32, 256)))
    gate[0, 0], up[0, 0] = 1.3125, 1.5
    want = _oracle_swiglu(gate, up)
    for fn in (
        lambda g, u: fsm.silu_and_mul_with_clamp_torch_tpu(g, u, 10.0),
        lambda g, u: mref.shared_swiglu(g, u),
    ):
        got = np.asarray(
            jax.jit(fn)(jnp.asarray(gate, jnp.bfloat16), jnp.asarray(up, jnp.bfloat16)),
            np.float32,
        )
        np.testing.assert_array_equal(got, want)
        assert got[0, 0] == 1.546875


def test_shared_k_shards_match_the_reference():
    """fp8_swiglu_mlp_k_shards (jitted) equals the reference's TP ranks from the
    same codes, bitwise, both with explicit roundings."""
    rng = np.random.default_rng(6)
    h, inter, tp = 256, 256, 4
    x = jnp.asarray(rng.normal(0, 1, (16, h)), jnp.bfloat16)
    w13 = jnp.asarray(rng.normal(0, 40, (h, 2 * inter)), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    s13 = jnp.asarray(rng.uniform(1e-3, 2e-3, (2 * inter,)), jnp.float32)
    w2 = jnp.asarray(rng.normal(0, 40, (inter, h)), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    s2 = jnp.asarray(rng.uniform(1e-3, 2e-3, (tp, h)), jnp.float32)
    got = jax.jit(
        lambda *a: fsm.fp8_swiglu_mlp_k_shards(*a, limit=10.0, scale_floor=1e-12)
    )(x, w13, s13, w2, s2)
    parts = jax.jit(
        lambda *a: mref.fallback_reduce(
            jnp.stack(mref.shared_partials_from_codes(*a, tp=tp))
        )
    )(x, w13, s13, w2, s2)
    np.testing.assert_array_equal(
        np.asarray(got, np.float32), np.asarray(parts, np.float32)
    )


def test_again_without_excess_precision():
    """The same tests with XLA's excess precision off (a subprocess: the flag
    is read when JAX initializes)."""
    if STRICT in os.environ.get("XLA_FLAGS", ""):
        pytest.skip("this run already has excess precision off")
    env = dict(os.environ)
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + STRICT).strip()
    env["JAX_PLATFORMS"] = "cpu"
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__,
         "-k", "not test_again_without_excess_precision"],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]
