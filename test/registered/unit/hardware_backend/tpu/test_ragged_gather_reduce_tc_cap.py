"""SGLANG_TPU_RAGGED_GATHER_REDUCE_TC_MAX_BYTES: the byte cap that chooses between
ragged_gather_reduce's TensorCore XLA fallback and its SparseCore kernel.

CPU only: pltpu.get_tpu_info() is replaced by a TPU7x-shaped stand-in (SparseCore
16 lanes, 2 cores x 16 subcores; 64 MiB VMEM), and programs are traced with
jax.make_jaxpr, never run. The SparseCore kernel's numerics are a TPU check.
"""

import hashlib
import importlib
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


register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

HIDDEN = 5120
GROUP = 3
VMEM = 64 * 1024 * 1024
ENV = "SGLANG_TPU_RAGGED_GATHER_REDUCE_TC_MAX_BYTES"


@pytest.fixture
def rgr(monkeypatch):
    """The module, imported without sglang_tpu.moe.pallas's package __init__ (which
    needs torch_tpu), with a TPU7x-shaped get_tpu_info."""
    import sglang_tpu.moe as moe_pkg

    pallas_dir = os.path.join(os.path.dirname(moe_pkg.__file__), "pallas")
    if "sglang_tpu.moe.pallas" not in sys.modules:
        pkg = types.ModuleType("sglang_tpu.moe.pallas")
        pkg.__path__ = [pallas_dir]
        monkeypatch.setitem(sys.modules, "sglang_tpu.moe.pallas", pkg)
    mod = importlib.import_module(
        "sglang_tpu.moe.pallas.sparse_core.ragged_gather_reduce_v2"
    )
    from jax.experimental.pallas import tpu as pltpu

    info = types.SimpleNamespace(
        sparse_core=types.SimpleNamespace(num_lanes=16, num_cores=2, num_subcores=16),
        vmem_capacity_bytes=VMEM,
        num_lanes=128,
        generation=7,
    )
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.delenv(ENV, raising=False)

    def kernel(*_a, **_k):
        raise _SparseCore()

    monkeypatch.setattr(mod.core_map_helper, "kernel", kernel)
    # The kernel's mesh is the first TPU-only object the SparseCore path builds.
    monkeypatch.setattr(mod.plsc, "VectorSubcoreMesh", kernel)
    mod._ENGAGED.clear()
    return mod


def _args(rows):
    return (
        jax.ShapeDtypeStruct((rows, HIDDEN), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows,), jnp.int32),
        jax.ShapeDtypeStruct((rows,), jnp.float32),
        jax.ShapeDtypeStruct((rows,), jnp.bool_),
    )


def _jaxpr(fn, rows):
    # The public function is jitted with a static group size; trace a fresh
    # closure so each env setting is traced, not served from jit's cache.
    return str(jax.make_jaxpr(lambda *a: fn(*a, reduce_group_size=GROUP))(*_args(rows)))


class _SparseCore(Exception):
    """Raised by the stand-in SparseCore kernel launch: tracing reached the kernel."""


def _program(rgr, rows):
    return _jaxpr(rgr.ragged_gather_reduce.__wrapped__, rows)


def _fallback(rgr, rows):
    return _jaxpr(rgr._fallback_implementation, rows)


def _path(rgr, rows):
    """ "tc" if the traced program is exactly the fallback's, "sc" if tracing
    reached the SparseCore kernel launch (stubbed: CPU cannot trace it)."""
    try:
        program = _program(rgr, rows)
    except _SparseCore:
        return "sc"
    assert program == _fallback(rgr, rows), rows
    return "tc"


def _uses_tc(rgr, rows):
    return _path(rgr, rows) == "tc"


def _io_bytes(rows):
    return rows * HIDDEN * 2 * 2


# Draft combine rows at c4 / c32 / c64 / c128-c256, plus one past the built-in rule.
ROWS = (144, 480, 960, 1920, 3840)


def test_default_is_the_built_in_vmem_rule(rgr):
    for rows in ROWS:
        assert _uses_tc(rgr, rows) == (_io_bytes(rows) < VMEM * 0.6), rows
    assert _uses_tc(rgr, 1920) and not _uses_tc(rgr, 3840)


def test_default_equals_the_cap_at_the_rule(rgr, monkeypatch):
    """Unset vs a cap equal to the built-in threshold: the same path at every
    shape, and the same traced program where it is the fallback."""
    unset = {rows: _path(rgr, rows) for rows in ROWS}
    tc_programs = {rows: _program(rgr, rows) for rows in ROWS if unset[rows] == "tc"}
    monkeypatch.setenv(ENV, str(int(VMEM * 0.6)))
    for rows in ROWS:
        assert _path(rgr, rows) == unset[rows], rows
    for rows, program in tc_programs.items():
        assert _program(rgr, rows) == program, rows


def test_default_matches_the_base_commit(rgr):
    """Unset: the fallback programs hash as recorded from the base commit
    1569c4cdf3 (jax 0.11.2, this test's stand-in get_tpu_info)."""
    if jax.__version__ != "0.11.2":
        pytest.skip(f"hashes recorded with jax 0.11.2, have {jax.__version__}")
    assert BASE_HASHES
    for rows, want in BASE_HASHES.items():
        got = hashlib.sha256(_program(rgr, rows).encode()).hexdigest()[:16]
        assert got == want, rows
    assert _path(rgr, 3840) == "sc"  # the base sent it to the kernel too


def test_cap_sends_draft_shapes_to_sparsecore(rgr, monkeypatch):
    monkeypatch.setenv(ENV, str(4 * 1024 * 1024))
    assert _uses_tc(rgr, 144)  # 2.9 MB: below the cap
    for rows in (480, 960, 1920, 3840):
        assert not _uses_tc(rgr, rows), rows


def test_cap_zero_sends_everything_to_sparsecore(rgr, monkeypatch):
    monkeypatch.setenv(ENV, "0")
    for rows in ROWS:
        assert not _uses_tc(rgr, rows), rows


def _path_of(rgr, shape, rows, dtype=jnp.bfloat16):
    args = (
        jax.ShapeDtypeStruct(shape, dtype),
        jax.ShapeDtypeStruct((rows,), jnp.int32),
        jax.ShapeDtypeStruct((rows,), jnp.float32),
        jax.ShapeDtypeStruct((rows,), jnp.bool_),
    )
    try:
        jax.make_jaxpr(
            lambda *a: rgr.ragged_gather_reduce.__wrapped__(*a, reduce_group_size=GROUP)
        )(*args)
    except _SparseCore:
        return "sc"
    return "tc"


def test_cap_keeps_the_fallback_where_the_kernel_grid_does_not_fit(rgr, monkeypatch):
    """hidden 512, 12 rows: one column partition, 32 row partitions > 16 lanes.
    The built-in rule never reached it; a set cap must not either."""
    monkeypatch.setenv(ENV, "0")
    assert rgr._calculate_num_column_partitions(512, 12, 32, 128, 16) == 1
    assert _path_of(rgr, (12, 512), 12) == "tc"


def test_cap_keeps_the_fallback_on_kernel_preconditions(rgr, monkeypatch):
    monkeypatch.setenv(ENV, "0")
    sc = types.SimpleNamespace(num_lanes=16, num_cores=2, num_subcores=16)
    assert _path_of(rgr, (210, HIDDEN), 210) == "tc"  # 210 % (4 x 3): padded slots
    assert _path_of(rgr, (207, HIDDEN), 207) == "tc"  # odd bf16 row count
    assert _path_of(rgr, (480, HIDDEN), 480, jnp.float32) == "tc"  # f32 features
    # Incomplete reduce group (the fallback rejects it too): not kernel-eligible.
    assert not rgr._sc_eligible((482, HIDDEN), jnp.bfloat16, 482, GROUP, sc)
    assert not rgr._sc_eligible((0, HIDDEN), jnp.bfloat16, 0, GROUP, sc)  # empty
    assert not rgr._sc_eligible((24, HIDDEN), jnp.bfloat16, 24, GROUP, sc)  # < 32 rows
    assert not rgr._sc_eligible((48, HIDDEN), jnp.bfloat16, 12, GROUP, sc)  # < 16 ids
    assert _path_of(rgr, (480, HIDDEN), 480) == "sc"  # the control


def test_engagement_logged_once_per_shape_and_path(rgr, monkeypatch, caplog):
    import logging

    monkeypatch.setenv(ENV, str(4 * 1024 * 1024))
    with caplog.at_level(logging.INFO):
        for _ in range(2):
            assert _path(rgr, 144) == "tc"
            assert _path(rgr, 1920) == "sc"
    lines = [r.getMessage() for r in caplog.records if ENV in r.getMessage()]
    assert len(lines) == 2, lines
    assert any("rows=144" in m and "path=tc" in m for m in lines)
    assert any("rows=1920" in m and "path=sc" in m for m in lines)


def test_no_engagement_log_when_unset(rgr, caplog):
    import logging

    with caplog.at_level(logging.INFO):
        _path(rgr, 1920)
    assert not [r for r in caplog.records if ENV in r.getMessage()]


BASE_HASHES = {
    144: "eeb3c12366044dc9",
    480: "b963deb3f21f3b78",
    960: "b32e9fd993d712da",
    1920: "52865295f21b63d7",
}


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
