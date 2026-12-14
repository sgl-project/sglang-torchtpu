"""CPU checks for SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM: which push (K512) decode
steps the VMEM-staging combine serves, that the env-off build is unchanged, and
that the kernel (Pallas interpret mode) does the one-pass combine's arithmetic:
the mirror element by bit select (NaN payload, -0.0, denormal), the f32
coefficient, the k-ordered sum and one cast (within XLA:CPU's FMA contraction). The TPU bitwise test vs v2's XLA
epilogue is test_decode_vmem_combine_matches_xla_epilogue
(test/registered/tpu/kernels/moe/test_fused_ep_moe_push.py).

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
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
    def applies(t, **kw):
        return layer_k512.decode_vmem_applies(t, *_shapes(t, **kw), jnp.bfloat16)

    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM.override(False):
        assert not any(applies(t) for t in (16, 48, 64))
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM.override(True):
        got = {t: applies(t) for t in (16, 32, 48, 64, 96)}
        assert got == {16: False, 32: False, 48: True, 64: True, 96: False}
        assert not applies(48, mirror_lanes=64)  # only the served 128-lane mirror row
        # A receive buffer past the VMEM budget keeps the one-pass combine.
        assert not applies(64, lane_blocks=40 * 8, wire=jnp.bfloat16)
    # Every served bucket is a one-pass decode combine size.
    assert all(K.decode_combine_applies(t) for t in K.DECODE_VMEM_TOKENS)


def test_vmem_bytes_count_tiled_buffers():
    """(32 / itemsize, 128) row tiles and the (8, 128)-tiled f32 mirror."""
    got = K.decode_vmem_bytes(
        t_local=48,
        recv_rows=672,
        lane_blocks=40,
        sublanes=773,
        mirror_lanes=128,
        wire_dtype=FP8,
        out_dtype=jnp.bfloat16,
    )
    want = 672 * 64 * 128 * 1 + 776 * 128 * 4 + 2 * 48 * 48 * 128 * 2 + (4 << 20)
    assert got == want and got <= K.DECODE_VMEM_MAX_BYTES


def _case(t_local, topk, recv_rows, lane_blocks, sublanes, seed):
    rng = np.random.default_rng(seed)
    arrivals = jnp.asarray(
        rng.normal(0, 4, (recv_rows, lane_blocks, 128)), jnp.float32
    ).astype(FP8)
    scales = rng.uniform(0.01, 2, (sublanes, 128)).astype(np.float32)
    pos = rng.integers(0, recv_rows, (t_local, topk), dtype=np.int32)
    scl = rng.integers(0, sublanes * 128, (t_local, topk), dtype=np.int32)
    raw = scales.view(np.uint32)
    flat = raw.reshape(-1)
    # Exceptional picked values: a NaN payload, -0.0, the smallest denormal.
    flat[scl[0, 0]] = 0x7FC01234
    flat[scl[0, 1]] = 0x80000000
    flat[scl[1, 0]] = 0x00000001
    weights = rng.uniform(0, 1, (t_local, topk)).astype(np.float32)
    return (
        arrivals,
        jnp.asarray(scales),
        jnp.asarray(scl),
        jnp.asarray(weights),
        jnp.asarray(pos),
    )


def _reference(arrivals, scales, scl, weights, pos, out_dtype):
    """The one-pass combine's arithmetic in numpy f32 (no contraction into fused
    multiply-adds, which XLA:CPU may apply): exact element pick, f32
    coefficient, k-ordered f32 sum, one cast."""
    arr = np.asarray(arrivals.astype(jnp.float32))
    picked = np.asarray(scales).reshape(-1)[np.asarray(scl)]
    coef = (picked * np.asarray(weights)).astype(np.float32)
    p = np.asarray(pos)
    acc = None
    for k in range(p.shape[1]):
        term = (arr[p[:, k]] * coef[:, k][:, None, None]).astype(np.float32)
        acc = term if acc is None else (acc + term).astype(np.float32)
    return jnp.asarray(acc).astype(out_dtype).reshape(p.shape[0], -1)


@pytest.mark.parametrize("t_local,topk", [(48, 6), (64, 6), (48, 3)])
def test_kernel_is_the_one_pass_arithmetic_bit_for_bit(t_local, topk):
    recv_rows = -(-(t_local * topk + 384) // 2) * 2
    args = _case(t_local, topk, recv_rows, 4, 9, t_local + topk)
    fn = K._build_combine_decode_vmem_kernel(
        t_local=t_local,
        topk=topk,
        mirror_lanes=128,
        lane_blocks=4,
        wire_dtype=FP8,
        out_dtype=jnp.bfloat16,
        interpret=True,
    )
    got = np.asarray(fn(*args)).view(np.uint16)
    want = np.asarray(_reference(*args, jnp.bfloat16)).view(np.uint16)
    # Interpret mode runs on XLA:CPU, which may contract a product and the running
    # sum into one fused multiply-add, so a rare element may sit one bf16 ulp off
    # the unfused reference. Bit-exactness is the TPU test's.
    # Here: the token whose picks are the NaN payload / -0.0 / denormal comes out
    # exactly, and no element is more than one ulp away.
    np.testing.assert_array_equal(got[0], want[0])
    diff = np.abs(got.astype(np.int32) - want.astype(np.int32))
    assert diff.max() <= 1 and (diff > 0).mean() < 1e-3
    # Positive control: a one-ulp change in one picked scale changes the output.
    arr, scales, scl, w, pos = args
    flat = np.asarray(scales).copy().view(np.uint32).reshape(-1)
    i = int(np.asarray(scl)[2, 0])
    flat[i] ^= 1 << 12
    bumped = jnp.asarray(flat.view(np.float32).reshape(np.asarray(scales).shape))
    assert not np.array_equal(
        np.asarray(fn(arr, bumped, scl, w, pos)).view(np.uint16), got
    )


def test_layer_takes_the_vmem_kernel_only_when_enabled_and_untrimmed():
    """_combine_arrivals_fs at t_local 48 builds the VMEM kernel with the env on
    and no decode trims; env off or with the unrouted-row skip it builds the
    one-pass kernel."""
    t_local, topk = 48, 6
    arrivals = jnp.zeros((t_local * topk + 384, 40, 128), FP8)
    scales = jnp.ones((773, 128), jnp.float32)
    pos = jnp.zeros((t_local, topk), jnp.int32)
    w = jnp.zeros((t_local, topk), jnp.float32)
    calls = []

    def fake(name):
        def build(**kw):
            calls.append(name)
            return lambda *a, **k: jnp.zeros((t_local, 40 * 128), jnp.bfloat16)

        return build

    with (
        mock.patch.object(layer_k512, "build_combine_decode_vmem_kernel", fake("vmem")),
        mock.patch.object(layer_k512, "build_combine_decode_kernel", fake("one_pass")),
    ):
        for env, skip, want in (
            (True, False, "vmem"),
            (False, False, "one_pass"),
            (True, True, "one_pass"),
        ):
            calls.clear()
            with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM.override(env):
                layer_k512._combine_arrivals_fs(
                    arrivals,
                    scales,
                    pos,
                    pos,
                    w,
                    jnp.bfloat16,
                    decode=True,
                    **(
                        {"skip_unrouted": True, "routes": jnp.ones((t_local,), bool)}
                        if skip
                        else {}
                    ),
                )
            assert calls[-1] == want, (env, skip, calls)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
