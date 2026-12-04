# SPDX-License-Identifier: Apache-2.0
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: tests/kernels/test_fused_add_rmsnorm.py
"""CPU unit tests for the one-pass Pallas (fused add +) RMSNorm kernel and bridge.

Covers:
- Interpret-mode numerics against both a host float64/float32 oracle and
  ``RMSNorm.forward_native`` (bit-identical residual, output within 2 bf16 ULP
  on <= 0.1% of elements) for both ``cast_x_before_out_mul`` modes.
- Tiling alignment, VMEM headroom budgeting, unified ``vmem_limit_bytes``
  derivation, chip-free ``supports()`` / ``select_block_rows()`` tracing safety,
  and input validation.
- ``sglang_tpu.fused_add_rmsnorm`` dispatch, fallback, and registration guards.
"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.layers.layernorm import RMSNorm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import fused_add_rmsnorm as bridge
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kernels import fused_add_rmsnorm as K

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

try:
    import jax
    import jax.numpy as jnp
    import ml_dtypes
except ImportError:  # pragma: no cover - CPU runners without JAX
    jax = None
    jnp = None
    ml_dtypes = None

EPS = 1e-5
MAX_ULP_FRACTION = 1e-3


def _inputs(rows, hidden, seed=0, res_scale=4.0):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    x = (jax.random.normal(k1, (rows, hidden), jnp.float32) * 0.7).astype(jnp.bfloat16)
    r = (jax.random.normal(k2, (rows, hidden), jnp.float32) * res_scale).astype(
        jnp.bfloat16
    )
    w = (1 + 0.2 * jax.random.normal(k3, (hidden,), jnp.float32)).astype(jnp.bfloat16)
    return x, r, w


def _oracle(x, r, w, *, eps=EPS, cast_x_before_out_mul=False):
    """Host reference matching ``RMSNorm.forward_native`` with exact bf16 rounding."""
    bf = ml_dtypes.bfloat16
    s = np.asarray(x, np.float32)
    if r is not None:
        s = s + np.asarray(r, np.float32)
    var = np.mean(s.astype(np.float64) ** 2, axis=-1, keepdims=True).astype(np.float32)
    inv = (1.0 / np.sqrt(var + np.float32(eps))).astype(np.float32)
    w_f32 = np.asarray(w, np.float32)
    if cast_x_before_out_mul:
        normed = (s * inv).astype(bf)
        y = (normed.astype(np.float32) * w_f32).astype(bf)
    else:
        y = (s * inv * w_f32).astype(bf)
    return (y, s.astype(bf)) if r is not None else y


def _ulp_diff(a, b):
    ai = np.asarray(a).view(np.int16).astype(np.int32)
    bi = np.asarray(b).view(np.int16).astype(np.int32)
    return np.abs(ai - bi)


def _check_contract(y, y_ref, res=None, res_ref=None):
    if res is not None and not np.array_equal(
        np.asarray(res).view(np.int16), np.asarray(res_ref).view(np.int16)
    ):
        return False
    d = _ulp_diff(y, y_ref)
    return bool(d.max() <= 2 and (d > 0).mean() <= MAX_ULP_FRACTION)


def _jax_bf16_to_torch(arr) -> torch.Tensor:
    return torch.from_numpy(np.asarray(arr).view(np.uint16).copy()).view(torch.bfloat16)


def _skip_if_no_cpu_jax():
    if jax is None or ml_dtypes is None:
        pytest.skip("requires jax and ml_dtypes")
    if jax.devices()[0].platform == "tpu":
        pytest.skip("interpret mode is a host-only check")


class _FakeTpuTensor:
    """Thin tensor proxy exposing ``device.type == 'tpu'`` for CPU bridge tests."""

    def __init__(self, data: torch.Tensor, device_type: str = "tpu"):
        self._data = data
        self.device = SimpleNamespace(type=device_type)

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def shape(self):
        return self._data.shape

    @property
    def ndim(self):
        return self._data.ndim

    def dim(self):
        return self._data.dim()

    def numel(self):
        return self._data.numel()

    def element_size(self):
        return self._data.element_size()

    def is_contiguous(self):
        return self._data.is_contiguous()

    def reshape(self, *shape):
        return _FakeTpuTensor(self._data.reshape(*shape), self.device.type)


@pytest.mark.parametrize("has_res", [True, False])
@pytest.mark.parametrize("cast_before_mul", [False, True])
@pytest.mark.parametrize("rows,hidden,block", [(256, 512, 64), (384, 1024, 128)])
def test_interpret_matches_native_oracle_and_torch(
    has_res, cast_before_mul, rows, hidden, block
):
    _skip_if_no_cpu_jax()
    x, r, w = _inputs(rows, hidden, seed=rows + int(cast_before_mul))
    r_in = r if has_res else None
    got = K.fused_add_rms_norm(
        x,
        r_in,
        w,
        eps=EPS,
        block_rows=block,
        cast_x_before_out_mul=cast_before_mul,
        interpret=True,
    )
    ref = _oracle(x, r_in, w, cast_x_before_out_mul=cast_before_mul)
    if has_res:
        assert _check_contract(got[0], ref[0], got[1], ref[1])
    else:
        assert _check_contract(got, ref)

    # Also verify exact contract against SGLang's RMSNorm.forward_native.
    norm = RMSNorm(hidden, eps=EPS, cast_x_before_out_mul=cast_before_mul)
    with torch.no_grad():
        norm.weight = torch.nn.Parameter(_jax_bf16_to_torch(w))
    tx = _jax_bf16_to_torch(x)
    tr = _jax_bf16_to_torch(r) if has_res else None
    torch_ref = norm.forward_native(tx, tr)
    if has_res:
        ty = torch_ref[0].view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        tres = torch_ref[1].view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        assert _check_contract(got[0], ty, got[1], tres)
    else:
        ty = torch_ref.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        assert _check_contract(got, ty)


def test_interpret_large_magnitude_residual():
    """Late-layer residual magnitudes (~1500) must preserve bit-identical fp32 sum."""
    _skip_if_no_cpu_jax()
    x, r, w = _inputs(256, 512, seed=7, res_scale=1500.0)
    got_y, got_r = K.fused_add_rms_norm(x, r, w, eps=EPS, block_rows=64, interpret=True)
    ref_y, ref_r = _oracle(x, r, w)
    assert _check_contract(got_y, ref_y, got_r, ref_r)


@pytest.mark.parametrize(
    "num_rows,hidden,block_rows,has_residual,expected",
    [
        (4096, 6144, 256, True, True),
        (4096, 7168, 256, True, True),
        # 8192 * 256 bf16 with residual is 64 MiB, leaving 0 headroom on v7x;
        # rejected at 256 rows and admitted at 128 rows (32 MiB).
        (4096, 8192, 256, True, False),
        (4096, 8192, 128, True, True),
        # Without residual, 8192 * 256 bf16 is 48 MiB <= 60 MiB.
        (4096, 8192, 256, False, True),
        (4096, 16384, 256, True, False),
        (16, 6144, 256, True, False),
        (4096 + 8, 6144, 256, True, False),
        (4096, 6100, 256, True, False),
        # block_rows must be a multiple of 8 or equal num_rows.
        (24, 6144, 12, True, False),
        (12, 6144, 12, True, True),
        (0, 6144, 256, True, False),
    ],
)
def test_supports_alignment_and_vmem_headroom(
    num_rows, hidden, block_rows, has_residual, expected
):
    assert (
        K.supports(num_rows, hidden, block_rows=block_rows, has_residual=has_residual)
        is expected
    )


@pytest.mark.parametrize(
    "num_rows,hidden,has_residual,expected",
    [
        (4096, 6144, True, 256),
        (4096, 7168, True, 256),
        # Off the 256-row grid: must not silently downgrade to slower 128-row tile.
        (4384, 6144, True, None),
        # Wider hidden sizes step down to 128-row tiles to keep VMEM headroom.
        (4096, 8192, True, 128),
        (4096, 8192, False, 256),
        (4096, 16384, True, None),
    ],
)
def test_select_block_rows_policy(num_rows, hidden, has_residual, expected):
    assert K.select_block_rows(num_rows, hidden, has_residual=has_residual) == expected


def test_vmem_limit_uses_working_set_plus_headroom_and_caps_at_capacity():
    mib = 1 << 20
    cap_v7x = 64 * mib
    need_6144 = K._vmem_working_set_bytes(256, 6144, 2, has_residual=True)
    need_7168 = K._vmem_working_set_bytes(256, 7168, 2, has_residual=True)
    need_small = K._vmem_working_set_bytes(16, 4096, 2, has_residual=True)

    assert need_6144 == 48 * mib
    assert need_7168 == 56 * mib
    assert K._vmem_limit_bytes(need_6144, cap_v7x) == 52 * mib
    assert K._vmem_limit_bytes(need_7168, cap_v7x) == 60 * mib
    assert K._vmem_limit_bytes(need_small, cap_v7x) == 16 * mib
    assert K._vmem_limit_bytes(62 * mib, cap_v7x) == cap_v7x


def test_supports_and_select_do_not_query_chip(monkeypatch):
    """supports() and select_block_rows() run inside torch.compile traces and
    must never call pltpu.get_tpu_info()."""

    def fail():
        raise AssertionError("queried chip VMEM capacity during trace")

    monkeypatch.setattr(K, "_vmem_capacity_bytes", fail)
    assert K.supports(4096, 6144)
    assert not K.supports(4096, 8192)
    assert K.select_block_rows(4096, 8192) == 128


@pytest.mark.parametrize(
    "case,match",
    [
        ("3d_x", "2-D"),
        ("rows_mod", "multiple of block_rows"),
        ("hidden_mod", "multiple of 128"),
        ("block_mod8", "multiple of 8"),
        ("weight_shape", "weight shape"),
        ("weight_dtype", "weight dtype"),
        ("res_shape", "residual shape"),
        ("res_dtype", "residual dtype"),
    ],
)
def test_kernel_rejects_invalid_inputs(case, match):
    _skip_if_no_cpu_jax()
    x, r, w = _inputs(64, 512)
    block_rows = 64
    if case == "3d_x":
        x = x.reshape(2, 32, 512)
        r = None
    elif case == "rows_mod":
        x, r, w = _inputs(192, 512)
        block_rows = 128
    elif case == "hidden_mod":
        x, r, w = _inputs(64, 200)
    elif case == "block_mod8":
        x, r, w = _inputs(24, 512)
        block_rows = 12
    elif case == "weight_shape":
        w = w[:256]
    elif case == "weight_dtype":
        w = w.astype(jnp.float32)
    elif case == "res_shape":
        r = r[:32]
    elif case == "res_dtype":
        r = r.astype(jnp.float32)

    with pytest.raises(ValueError, match=match):
        K.fused_add_rms_norm(x, r, w, eps=EPS, block_rows=block_rows, interpret=True)


def test_kernel_rejects_block_exceeding_chip_vmem(monkeypatch):
    _skip_if_no_cpu_jax()
    monkeypatch.setattr(K, "_vmem_capacity_bytes", lambda: 1024 * 1024)
    x, r, w = _inputs(256, 1024)
    with pytest.raises(ValueError, match="bytes of VMEM"):
        K.fused_add_rms_norm(x, r, w, eps=EPS, block_rows=256, interpret=False)


@pytest.mark.parametrize(
    "shape,has_res,cast_before_mul,expected_block",
    [
        ((1024, 6144), True, False, 256),
        ((1024, 6144), False, True, 256),
        ((1024, 8192), True, False, 128),
        ((2, 512, 6144), True, True, 256),
    ],
)
def test_bridge_routes_eligible_2d_and_3d_calls(
    monkeypatch, shape, has_res, cast_before_mul, expected_block
):
    hidden = shape[-1]
    norm = RMSNorm(hidden, eps=EPS, cast_x_before_out_mul=cast_before_mul)
    norm.weight = torch.nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
    calls = []

    def fake_res(x, residual, weight, eps, block_rows, cast_flag):
        calls.append(("res", x.shape, residual.shape, eps, block_rows, cast_flag))
        return x, residual

    def fake_nores(x, weight, eps, block_rows, cast_flag):
        calls.append(("nores", x.shape, None, eps, block_rows, cast_flag))
        return x

    monkeypatch.setattr(bridge, "_OPS", (fake_res, fake_nores))
    monkeypatch.setattr(bridge, "_MIN_TOKENS", 512)

    x = _FakeTpuTensor(torch.zeros(shape, dtype=torch.bfloat16))
    r = _FakeTpuTensor(torch.zeros(shape, dtype=torch.bfloat16)) if has_res else None
    out = bridge.rms_norm_tpu_forward(norm, x, r)

    assert len(calls) == 1
    kind, x_shape, r_shape, eps, block_rows, cast_flag = calls[0]
    expected_2d = (x.numel() // hidden, hidden)
    assert kind == ("res" if has_res else "nores")
    assert x_shape == expected_2d
    assert r_shape == (expected_2d if has_res else None)
    assert eps == pytest.approx(EPS)
    assert block_rows == expected_block
    assert cast_flag is cast_before_mul
    if has_res:
        assert out[0].shape == shape and out[1].shape == shape
    else:
        assert out.shape == shape


@pytest.mark.parametrize(
    "case",
    [
        "min_tokens_zero",
        "below_min_tokens",
        "off_tile_grid",
        "narrow_hidden",
        "non_contiguous_x",
        "non_contiguous_residual",
        "mismatched_residual_dtype",
        "mismatched_residual_device",
        "post_residual_addition",
        "fp32_residual",
        "variance_size_override",
        "override_orig_dtype",
        "no_weight",
        "non_bf16_x",
        "cpu_device",
    ],
)
def test_bridge_ineligible_calls_fall_back_to_forward_native(monkeypatch, case):
    hidden = 2048 if case == "narrow_hidden" else 6144
    norm = RMSNorm(
        hidden,
        eps=EPS,
        var_hidden_size=4096 if case == "variance_size_override" else None,
        fp32_residual=(case == "fp32_residual"),
        has_weight=(case != "no_weight"),
        override_orig_dtype=(torch.float32 if case == "override_orig_dtype" else None),
    )
    if norm.has_weight:
        norm.weight = torch.nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))

    def fail_op(*_args):
        raise AssertionError("Pallas op should not be invoked on fallback case")

    native_calls = []
    monkeypatch.setattr(bridge, "_OPS", (fail_op, fail_op))
    monkeypatch.setattr(bridge, "_MIN_TOKENS", 0 if case == "min_tokens_zero" else 512)
    monkeypatch.setattr(
        norm, "forward_native", lambda *a: native_calls.append(a) or "native"
    )

    rows = (
        256
        if case == "below_min_tokens"
        else (4384 if case == "off_tile_grid" else 1024)
    )
    dtype = torch.float32 if case == "non_bf16_x" else torch.bfloat16
    device_type = "cpu" if case == "cpu_device" else "tpu"
    if case == "non_contiguous_x":
        x = _FakeTpuTensor(
            torch.zeros(rows, hidden + 128, dtype=dtype)[:, :hidden], device_type
        )
    else:
        x = _FakeTpuTensor(torch.zeros(rows, hidden, dtype=dtype), device_type)

    r = _FakeTpuTensor(torch.zeros(rows, hidden, dtype=torch.bfloat16), device_type)
    if case == "non_contiguous_residual":
        r = _FakeTpuTensor(
            torch.zeros(rows, hidden + 128, dtype=torch.bfloat16)[:, :hidden],
            device_type,
        )
    elif case == "mismatched_residual_dtype":
        r = _FakeTpuTensor(torch.zeros(rows, hidden, dtype=torch.float32), device_type)
    elif case == "mismatched_residual_device":
        r = _FakeTpuTensor(torch.zeros(rows, hidden, dtype=torch.bfloat16), "cpu")

    post_add = (
        _FakeTpuTensor(torch.zeros(rows, hidden, dtype=torch.bfloat16), device_type)
        if case == "post_residual_addition"
        else None
    )

    assert bridge.rms_norm_tpu_forward(norm, x, r, post_add) == "native"
    assert len(native_calls) == 1


def test_register_fused_add_rmsnorm_gating_and_true_on_policy_guard(monkeypatch):
    orig_oot = dict(BaseFusedOp._oot_forward_registry.get("tpu", {}))
    orig_compile = dict(BaseFusedOp._oot_compile_forward_registry.get("tpu", {}))
    orig_min = bridge._MIN_TOKENS
    BaseFusedOp._oot_forward_registry.get("tpu", {}).pop(RMSNorm, None)
    BaseFusedOp._oot_compile_forward_registry.get("tpu", {}).pop(RMSNorm, None)

    try:
        with (
            tpu_envs.SGLANG_TPU_FUSED_ADD_RMSNORM_MIN_TOKENS.override(0),
            tpu_envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.override(False),
        ):
            assert not bridge.register_fused_add_rmsnorm()
            assert RMSNorm not in BaseFusedOp._oot_forward_registry.get("tpu", {})

        with (
            tpu_envs.SGLANG_TPU_FUSED_ADD_RMSNORM_MIN_TOKENS.override(512),
            tpu_envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.override(True),
        ):
            assert not bridge.register_fused_add_rmsnorm()
            assert RMSNorm not in BaseFusedOp._oot_forward_registry.get("tpu", {})

        monkeypatch.setattr(bridge, "_register_ops", lambda: (object(), object()))
        with (
            tpu_envs.SGLANG_TPU_FUSED_ADD_RMSNORM_MIN_TOKENS.override(1024),
            tpu_envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.override(False),
        ):
            assert bridge.register_fused_add_rmsnorm()
            assert bridge._MIN_TOKENS == 1024
            assert (
                BaseFusedOp._oot_forward_registry["tpu"][RMSNorm]
                is bridge.rms_norm_tpu_forward
            )
            assert (
                BaseFusedOp._oot_compile_forward_registry["tpu"][RMSNorm]
                is bridge.rms_norm_tpu_forward
            )
            # force_native=True pins an instance to forward_native regardless of
            # OOT registration, and CPU tensors fall back to exact native math.
            pinned = RMSNorm(6144, eps=EPS, force_native=True)
            assert pinned._forward_method == pinned.forward_native
            cpu_x = torch.randn(4, 6144, dtype=torch.bfloat16)
            cpu_r = torch.randn(4, 6144, dtype=torch.bfloat16)
            norm = RMSNorm(6144, eps=EPS)
            norm.weight = torch.nn.Parameter(torch.ones(6144, dtype=torch.bfloat16))
            got_y, got_r = bridge.rms_norm_tpu_forward(norm, cpu_x, cpu_r)
            ref_y, ref_r = norm.forward_native(cpu_x, cpu_r)
            assert torch.equal(got_y, ref_y) and torch.equal(got_r, ref_r)
    finally:
        bridge._MIN_TOKENS = orig_min
        BaseFusedOp._oot_forward_registry["tpu"] = orig_oot
        BaseFusedOp._oot_compile_forward_registry["tpu"] = orig_compile


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
