"""CPU checks for SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD: which push (K512)
decode steps the fused-fold staging combine serves (only where the combine would
fall through to the XLA epilogue + _fold), and that the kernel (Pallas interpret
mode) does the served program's arithmetic (torch_tpu keeps every bf16 cast):
the k-ordered sum rounded to bf16, zeroed where not keep, times the bf16-rounded
scale rounded to bf16, plus the addend, rounded (within XLA:CPU's FMA
contraction). Bitwise vs the served program on TPU (compiled without excess
precision): test_decode_vmem_fold_matches_xla_epilogue_and_fold.
"""

import os
import sys
import types
from unittest import mock

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pytest

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_cpu_ci(*_args, **_kwargs):
        return None


register_cpu_ci(est_time=20, suite="base-a-test-cpu")

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402


def _stub_torch_tpu():
    """The push modules import torch_tpu's jax_op at module level (through
    fused_moe_op); nothing here calls it."""
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return
    except ImportError:
        pass
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None


_stub_torch_tpu()

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import kernel as K  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402

FP8 = jnp.float8_e4m3fn


def _shapes(t_local, lane_blocks=40, mirror_lanes=128, wire=FP8):
    arrivals = jax.ShapeDtypeStruct(
        (-(-(t_local * 6 + 384) // 2) * 2, lane_blocks, 128), wire
    )
    scales = jax.ShapeDtypeStruct((773, mirror_lanes), jnp.float32)
    return arrivals, scales


def test_env_gate_and_buckets():
    fold = ("keep", "addend", 2.0)

    def applies(t, out=jnp.bfloat16, f=fold, **kw):
        return layer_k512.decode_vmem_fold_applies(t, *_shapes(t, **kw), out, f)

    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD.override(False):
        assert not applies(96)
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD.override(True):
        got = {t: applies(t) for t in (48, 64, 96, 144)}
        assert got == {48: False, 64: False, 96: True, 144: False}
        assert not applies(96, f=None)  # no fold: nothing to fuse
        assert not applies(96, out=jnp.float32)
        assert not applies(96, mirror_lanes=64)
        assert not applies(96, lane_blocks=40 * 8, wire=jnp.bfloat16)  # VMEM budget
    # Every served bucket falls through to the XLA epilogue today.
    assert not any(K.decode_combine_applies(t) for t in K.DECODE_VMEM_FOLD_TOKENS)


def test_fold_vmem_bytes():
    kw = dict(
        t_local=96,
        recv_rows=960,
        lane_blocks=40,
        sublanes=773,
        mirror_lanes=128,
        wire_dtype=FP8,
        out_dtype=jnp.bfloat16,
    )
    plain = K.decode_vmem_bytes(**kw)
    fold = K.decode_vmem_bytes(**kw, fold=True)
    # The bf16 addend ((16, 128) tiles: 48 lane blocks) and the int32 keep mask.
    assert fold - plain == 96 * 48 * 128 * 2 + 96 * 128 * 4
    assert fold <= K.DECODE_VMEM_MAX_BYTES


def _case(t_local, topk, recv_rows, lane_blocks, sublanes, seed):
    rng = np.random.default_rng(seed)
    arrivals = jnp.asarray(
        rng.normal(0, 4, (recv_rows, lane_blocks, 128)), jnp.float32
    ).astype(FP8)
    scales = rng.uniform(0.01, 2, (sublanes, 128)).astype(np.float32)
    pos = rng.integers(0, recv_rows, (t_local, topk), dtype=np.int32)
    scl = rng.integers(0, sublanes * 128, (t_local, topk), dtype=np.int32)
    weights = rng.uniform(0, 1, (t_local, topk)).astype(np.float32)
    keep = rng.uniform(size=t_local) > 0.2
    addend = jnp.asarray(rng.normal(0, 1, (t_local, lane_blocks * 128)), jnp.bfloat16)
    return (
        arrivals,
        jnp.asarray(scales),
        jnp.asarray(scl),
        jnp.asarray(weights),
        jnp.asarray(pos),
        jnp.asarray(keep),
        addend,
    )


def _reference(arrivals, scales, scl, weights, pos, keep, addend, scale):
    """The served program's fold in numpy (no FMA contraction): the k-ordered f32
    sum rounded to bf16, zeroed where not keep, times bf16(scale), rounded to
    bf16, plus the addend in f32, rounded to bf16."""
    arr = np.asarray(arrivals.astype(jnp.float32))
    coef = (
        np.asarray(scales).reshape(-1)[np.asarray(scl)] * np.asarray(weights)
    ).astype(np.float32)
    p = np.asarray(pos)
    acc = None
    for k in range(p.shape[1]):
        term = (arr[p[:, k]] * coef[:, k][:, None, None]).astype(np.float32)
        acc = term if acc is None else (acc + term).astype(np.float32)
    # Served rounding (torch_tpu keeps every bf16 cast): the sum rounded first.
    acc = np.asarray(
        jnp.asarray(acc.reshape(p.shape[0], -1))
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    acc = np.where(np.asarray(keep)[:, None], acc, np.float32(0))
    s = np.float32(jnp.asarray(scale, jnp.bfloat16).astype(jnp.float32))
    product = jnp.asarray((acc * s).astype(np.float32)).astype(jnp.bfloat16)
    total = np.asarray(addend.astype(jnp.float32)) + np.asarray(
        product.astype(jnp.float32)
    )
    return jnp.asarray(total.astype(np.float32)).astype(jnp.bfloat16)


def _excess_precision_fold(arrivals, scales, scl, weights, pos, keep, addend, scale):
    """The fold with the sum kept f32 (what plain jax.jit, excess precision on,
    computes for the XLA epilogue + _fold): NOT the served bits."""
    arr = np.asarray(arrivals.astype(jnp.float32))
    coef = (
        np.asarray(scales).reshape(-1)[np.asarray(scl)] * np.asarray(weights)
    ).astype(np.float32)
    p = np.asarray(pos)
    acc = None
    for k in range(p.shape[1]):
        term = (arr[p[:, k]] * coef[:, k][:, None, None]).astype(np.float32)
        acc = term if acc is None else (acc + term).astype(np.float32)
    acc = np.where(
        np.asarray(keep)[:, None], acc.reshape(p.shape[0], -1), np.float32(0)
    )
    s = np.float32(jnp.asarray(scale, jnp.bfloat16).astype(jnp.float32))
    product = (
        jnp.asarray((acc * s).astype(np.float32))
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    return (jnp.asarray(addend).astype(jnp.float32) + product).astype(jnp.bfloat16)


def test_kernel_is_the_served_fold_arithmetic():
    t_local, topk, scale = 96, 6, 2.5
    recv_rows = -(-(t_local * topk + 384) // 2) * 2
    args = _case(t_local, topk, recv_rows, 4, 9, 96)
    fn = K._build_combine_decode_vmem_kernel(
        t_local=t_local,
        topk=topk,
        mirror_lanes=128,
        lane_blocks=4,
        wire_dtype=FP8,
        out_dtype=jnp.bfloat16,
        fold=True,
        interpret=True,
    )
    got = np.asarray(fn(*args, scale)).view(np.uint16)
    want = np.asarray(_reference(*args, scale)).view(np.uint16)
    # XLA:CPU may contract a product and the running sum into an FMA, so a rare
    # element may sit one bf16 ulp off; bit-exactness is the TPU test's.
    diff = np.abs(got.astype(np.int32) - want.astype(np.int32))
    assert diff.max() <= 1 and (diff > 0).mean() < 1e-3
    # Dropped tokens are _fold's addend + (+0 * scale), as served: a -0.0 addend
    # comes back +0.0 there too (not the addend passed through).
    keep = np.asarray(args[5])
    np.testing.assert_array_equal(got[~keep], want[~keep])
    arr, scales, scl, w, pos, keep_j, addend = args
    neg_zero = jnp.where(keep_j[:, None], addend, jnp.asarray(-0.0, jnp.bfloat16))
    signed = np.asarray(fn(arr, scales, scl, w, pos, keep_j, neg_zero, scale))
    served = np.asarray(
        layer_k512._fold(jnp.zeros_like(neg_zero), keep_j, neg_zero, scale)
    )
    np.testing.assert_array_equal(
        signed.view(np.uint16)[~keep], served.view(np.uint16)[~keep]
    )
    # The fold as written on the plain combine's bf16 output is the same bits
    # (eager, every cast kept), and the excess-precision form (f32 sum) differs.
    plain = K._build_combine_decode_vmem_kernel(
        t_local=t_local,
        topk=topk,
        mirror_lanes=128,
        lane_blocks=4,
        wire_dtype=FP8,
        out_dtype=jnp.bfloat16,
        interpret=True,
    )(arr, scales, scl, w, pos)
    as_written = layer_k512._fold(plain, keep_j, addend, scale)
    np.testing.assert_array_equal(np.asarray(as_written).view(np.uint16), got)
    excess = np.asarray(_excess_precision_fold(*args, scale)).view(np.uint16)
    assert not np.array_equal(excess, got)


def test_layer_routes_only_the_xla_fallback():
    """_combine_arrivals_fs at t 96 with a fold builds the fused-fold kernel with
    the env on; env off or without a fold it keeps the XLA epilogue."""
    t_local, topk = 96, 6
    arrivals = jnp.zeros((t_local * topk + 384, 40, 128), FP8)
    scales = jnp.ones((773, 128), jnp.float32)
    pos = jnp.zeros((t_local, topk), jnp.int32)
    w = jnp.zeros((t_local, topk), jnp.float32)
    fold = (
        jnp.ones((t_local,), jnp.bool_),
        jnp.zeros((t_local, 40 * 128), jnp.bfloat16),
        2.0,
    )
    built = []

    def build(**kw):
        built.append(kw.get("fold"))
        return lambda *a, **k: jnp.zeros((t_local, 40 * 128), jnp.bfloat16)

    with mock.patch.object(layer_k512, "build_combine_decode_vmem_kernel", build):
        for env, f, want in ((True, fold, [True]), (False, fold, []), (True, None, [])):
            built.clear()
            with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD.override(env):
                layer_k512._combine_arrivals_fs(
                    arrivals, scales, pos, pos, w, jnp.bfloat16, decode=True, fold=f
                )
            assert built == want, (env, f is not None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
