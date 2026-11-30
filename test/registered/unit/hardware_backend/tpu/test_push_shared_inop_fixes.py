"""CPU checks for the shared expert inside the push op
(SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP) fixes on top of the original port:

- the unfolded fs combine is the pre-fold kernel (out_scale=None builds
  _build_combine_fs_kernel, whose source is the one before the fold existed);
- the in-op shared expert quantizes activations with the serving dense FP8
  linear's floored per-row scale (fp8_linear._quantize_activation_per_row),
  while the default (scale_floor=None) keeps today's rule.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import inspect
import os
import subprocess
import sys
import types

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")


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
import numpy as np  # noqa: E402

from sglang_tpu import fp8_swiglu_mlp as mlp  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import kernel  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402

BASE = "1569c4cdf3"


def test_unfolded_fs_combine_is_the_pre_fold_kernel():
    """_build_combine_fs_kernel's source equals the base tree's, and the front
    door only builds the fold kernel when out_scale is given."""
    here = os.path.dirname(os.path.abspath(kernel.__file__))
    rel = "sglang_tpu/moe/pallas/fused_moe_v2/push_fused_moe/kernel.py"
    try:
        base = subprocess.run(
            ["git", "-C", here, "show", f"{BASE}:{rel}"],
            capture_output=True,
            text=True,
            check=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip("base tree not available")
    ns = {}
    start = base.index("def _build_combine_fs_kernel(")
    end = base.index("\ndef ", start + 1)
    want = base[start:end]
    want = want[: want.index("\n    return fn\n") + len("\n    return fn")]
    got = inspect.getsource(kernel._build_combine_fs_kernel).rstrip()
    assert got == want
    built = []
    orig = (kernel._build_combine_fs_kernel, kernel._build_combine_fs_fold_kernel)
    try:
        kernel._build_combine_fs_kernel = lambda **kw: built.append(("base", kw)) or 1
        kernel._build_combine_fs_fold_kernel = lambda **kw: (
            built.append(("fold", kw)) or 2
        )
        common = dict(
            t_local=999,
            topk=6,
            hidden=5120,
            lane_blocks=40,
            wire_dtype="f8",
            out_dtype="bf16",
        )
        kernel._COMBINE_CACHE.clear()
        # The front door wraps the build in the scalar-memory guard; built objects
        # are reached through it (combine_smem_guard tests cover the routing).
        kernel.build_combine_fs_kernel(**common, out_scale=None)
        kernel.build_combine_fs_kernel(**common, out_scale=1.0)
        assert built[0] == ("base", common)
        assert built[1][0] == "fold" and built[1][1]["out_scale"] == 1.0
    finally:
        kernel._build_combine_fs_kernel, kernel._build_combine_fs_fold_kernel = orig
        kernel._COMBINE_CACHE.clear()
    del ns


def _serving_quant(x):
    """fp8_linear._quantize_activation_per_row's formula in float32 with true
    division, as XLA lowers it on the TPU (CPU torch's vectorized divide can
    differ by an ulp, so the torch op itself is not the reference here)."""
    x = jnp.asarray(x, jnp.float32)
    s = jnp.maximum(
        jnp.max(jnp.abs(x), axis=1, keepdims=True) / jnp.float32(448.0),
        jnp.float32(1e-12),
    )
    q = (x / s).astype(jnp.float8_e4m3fn).astype(jnp.float32)
    return np.asarray(q), np.asarray(s)


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e-12, 1e-13, 0.0])
def test_floored_activation_scale_matches_serving(scale):
    """With scale_floor=1e-12 the in-op quantizer gives the serving linear's
    scale and FP8 codes, tiny and zero rows included; without it, today's rule
    (zero rows scale 1, no floor) is unchanged."""
    rng = np.random.default_rng(int(abs(np.log10(scale + 1e-30)) * 7))
    x = (rng.standard_normal((8, 256)) * scale).astype(np.float32)
    x[3] = 0.0
    q, s = mlp._quantize_block(jnp.asarray(x), -1, jnp.float8_e4m3fn, scale_floor=1e-12)
    want_q, want_s = _serving_quant(x)
    np.testing.assert_array_equal(np.asarray(s), want_s)
    np.testing.assert_array_equal(np.asarray(q.astype(jnp.float32)), want_q)
    q0, s0 = mlp._quantize_block(jnp.asarray(x), -1, jnp.float8_e4m3fn)
    amax = np.asarray(
        jnp.max(jnp.abs(jnp.asarray(x)), axis=1, keepdims=True) / jnp.float32(448.0)
    )
    np.testing.assert_array_equal(np.asarray(s0), np.where(amax == 0, 1.0, amax))


def test_row_scale_floor_form():
    m = jnp.asarray([[0.0], [1e-15], [448.0]], jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(mlp._row_scale(m, 1e-12)),
        np.asarray(jnp.maximum(m / jnp.float32(448.0), jnp.float32(1e-12))),
    )
    np.testing.assert_array_equal(
        np.asarray(mlp._row_scale(m)),
        np.asarray(jnp.where(m == 0, 1.0, m * jnp.float32(1.0 / 448.0)), jnp.float32),
    )


def test_floor_only_on_the_folded_path():
    src = inspect.getsource(layer_k512.fused_ep_moe_push)
    assert "SERVING_ACT_SCALE_FLOOR if shared_output_scale is not None else None" in src
    assert layer_k512.SERVING_ACT_SCALE_FLOOR == 1e-12


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
