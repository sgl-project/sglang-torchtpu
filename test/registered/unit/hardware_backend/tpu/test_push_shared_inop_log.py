"""CPU checks for the in-op shared expert's engagement line
(SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP): "[dsv41] site=fused_ep_shared_inop
rows=<t> used=True kernel=<pallas|xla> split=<bool>", once per shape, logged
where the push op builds its shared_fn.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import inspect
import logging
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


register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")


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

from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh():
    layer_k512._SHARED_INOP_LOGGED.clear()
    yield
    layer_k512._SHARED_INOP_LOGGED.clear()


def _lines(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if "fused_ep_shared_inop" in r.getMessage()
    ]


def test_logs_once_per_shape(caplog):
    caplog.set_level(logging.INFO, logger=layer_k512.logger.name)
    layer_k512._log_shared_inop(96, "xla", False)
    layer_k512._log_shared_inop(96, "xla", False)
    layer_k512._log_shared_inop(288, "pallas", False)
    assert [
        l.split("] ", 1)[-1] if l.startswith("[TPU]") else l for l in _lines(caplog)
    ] == [
        "[dsv41] site=fused_ep_shared_inop rows=96 used=True kernel=xla split=False",
        "[dsv41] site=fused_ep_shared_inop rows=288 used=True kernel=pallas split=False",
    ]


def test_logged_where_the_shared_fn_is_built():
    # The line sits on the in-op branch (shared_l is not None) before shared_fn,
    # with the same kernel test fp8_swiglu_mlp dispatches on.
    src = inspect.getsource(layer_k512.fused_ep_moe_push)
    branch = src.index("if shared_l is not None:")
    log = src.index("_log_shared_inop(", branch)
    build = src.index("shared_fn = functools.partial(", branch)
    assert branch < log < build
    assert '"pallas" if shared_expert_fused(x_l, *shared_l) else "xla"' in src


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
