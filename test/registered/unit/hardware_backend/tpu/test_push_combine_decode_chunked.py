"""CPU checks for SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED: which push (K512)
combine steps the chunked one-pass decode combine serves, and that the env-off
build is unchanged. The kernel's bit-exactness vs v2's XLA epilogue is the TPU
test test_chunked_decode_combine_matches_xla_epilogue
(test/registered/tpu/kernels/moe/test_fused_ep_moe_push.py).

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import os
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
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.kernel import (  # noqa: E402
    COMBINE_TOKENS,
    DECODE_CHUNK_TOKENS,
    decode_chunk_tokens,
    decode_combine_applies,
)


def test_chunked_decode_combine_shapes():
    """Whole bf16 tiles strictly between the one-pass cap (64) and the
    pipelined floor (256) -- the DSV4.1 c256 verify bucket (96) included -- in
    chunks of at most 32 tokens that divide the step; nowhere else."""
    got = {
        t: decode_chunk_tokens(t)
        for t in (6, 16, 48, 64, 72, 80, 96, 112, 128, 144, 240, 256, 320, 1024)
    }
    assert got == {
        6: 0, 16: 0, 48: 0, 64: 0, 72: 0,
        80: 16, 96: 32, 112: 16, 128: 32, 144: 16, 240: 16,
        256: 0, 320: 0, 1024: 0,
    }  # fmt: skip
    for t, ch in got.items():
        assert not (ch and decode_combine_applies(t))
        assert not ch or (t % ch == 0 and ch % 16 == 0 and ch <= DECODE_CHUNK_TOKENS)
    # Two chunks in flight hold no more rows than the one-pass kernel at its cap.
    assert 2 * DECODE_CHUNK_TOKENS <= COMBINE_TOKENS


def test_chunked_decode_combine_env_gate():
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(False):
        assert layer_k512.decode_chunked_combine() is False
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        assert layer_k512.decode_chunked_combine() is True


# jaxpr hashes of _combine_arrivals_fs with the env off, recorded on the base
# tree 1569c4cdf3 (jax 0.11.2, CPU tracing); the chunked option must not move them.
BASE_JAXPR_SHA = {
    6: "5b76540b32f8e6d5",
    48: "4f6af366ee7c7003",
    96: "f2c0787680042776",
    128: "83e892bcd4f3e3f6",
    240: "3b915da77a419e10",
}


def _combine_args(t):
    import jax.numpy as jnp
    import numpy as np

    k, rows, lb = 6, t * 6 + 97, 40
    return (
        jnp.zeros((rows, lb, 128), jnp.float8_e4m3fn),
        jnp.ones((8, 128), jnp.float32),
        jnp.asarray(np.arange(t * k).reshape(t, k) % rows, jnp.int32),
        jnp.asarray(np.arange(t * k).reshape(t, k) % 1024, jnp.int32),
        jnp.ones((t, k), jnp.float32),
    )


def _combine_jaxpr(t):
    import jax.numpy as jnp

    return str(
        jax.make_jaxpr(lambda *a: layer_k512._combine_arrivals_fs(*a, jnp.bfloat16))(
            *_combine_args(t)
        )
    )


@pytest.mark.parametrize("t", sorted(BASE_JAXPR_SHA))
def test_env_off_combine_trace_is_the_base_trace(t):
    """With the env off the combine at every bucket traces exactly the base
    tree's program (pinned jaxpr hash); with it on, the chunked kernel replaces
    it where it applies and nowhere else."""
    import hashlib

    if not jax.__version__.startswith("0.11.2"):
        pytest.skip(f"hashes recorded with jax 0.11.2, have {jax.__version__}")
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(False):
        off = _combine_jaxpr(t)
    assert hashlib.sha256(off.encode()).hexdigest()[:16] == BASE_JAXPR_SHA[t]
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        on = _combine_jaxpr(t)
        chunked = layer_k512.decode_chunked_applies(t)
    if chunked:
        assert f"moe_combine_decode_chunked_t{t}_" in on
    else:
        assert on == off


def test_chunked_decode_combine_row_floor():
    """SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS (default 128): with the
    env on, the c256 verify step (96 rows a shard) keeps today's XLA epilogue;
    128 and 240 take the chunked kernel; a lower floor re-admits 96."""
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        assert layer_k512.decode_chunked_min_rows() == 128
        assert not layer_k512.decode_chunked_applies(96)
        assert not layer_k512.decode_chunked_applies(80)
        assert layer_k512.decode_chunked_applies(128)
        assert layer_k512.decode_chunked_applies(240)
        assert not layer_k512.decode_chunked_applies(256)
        with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS.override(64):
            assert layer_k512.decode_chunked_applies(96)
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(False):
        assert not layer_k512.decode_chunked_applies(128)


def test_env_on_96_rows_traces_the_base_program():
    """With the env on and the default floor, the 96-row combine traces exactly
    the base tree's program (today's path); 128 rows does not."""
    import hashlib

    if not jax.__version__.startswith("0.11.2"):
        pytest.skip(f"hashes recorded with jax 0.11.2, have {jax.__version__}")

    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        h96 = hashlib.sha256(_combine_jaxpr(96).encode()).hexdigest()[:16]
        h128 = hashlib.sha256(_combine_jaxpr(128).encode()).hexdigest()[:16]
    assert h96 == BASE_JAXPR_SHA[96]
    assert h128 != BASE_JAXPR_SHA[128]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
