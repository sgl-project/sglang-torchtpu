"""CPU tests for the fs combine's SparseCore pre-gather (SGLANG_TPU_FUSED_EP_COMBINE_SC_PREGATHER).

Over the scalar-memory budget the fs combine pre-gathers each slot's arrival scale
(scales[scl]); at c256 T4096 that XLA gather stays on the TensorCore (served
--xla_tpu_offload_gather_to_sparsecore=false) on every layer. With the env the same
gather is placed on the SparseCore for that op only (jax compute_on "tpu_sparsecore"). These
tests check the values, that env-off / untargeted paths trace the old program, and that the
env-on lowering carries the SparseCore placement on the gather and nowhere else.
"""

import contextlib
import importlib
import os
import sys
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


# The TPU unit lane has jax; the CPU lane does not.
register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


def _kernel():
    """Import the kernel module without running the package __init__s, through
    placeholder packages that are removed again (with the kernel module) so later
    tests in the same process import the real packages."""
    name = "sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.kernel"
    added = []
    for pkg, sub in (
        ("sglang_tpu.moe", "moe"),
        ("sglang_tpu.moe.pallas", "moe/pallas"),
        ("sglang_tpu.moe.pallas.fused_moe_v2", "moe/pallas/fused_moe_v2"),
        (
            "sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe",
            "moe/pallas/fused_moe_v2/push_fused_moe",
        ),
    ):
        if pkg not in sys.modules:
            import sglang_tpu

            m = types.ModuleType(pkg)
            m.__path__ = [os.path.join(sglang_tpu.__path__[0], sub)]
            sys.modules[pkg] = m
            added.append(pkg)
    before = set(sys.modules)
    try:
        return importlib.import_module(name)
    finally:
        if added:
            # Drop the placeholders and every module first imported under them
            # (the kernel and any sibling it pulled in).
            prefixes = tuple(f"{pkg}." for pkg in added)
            for mod in set(sys.modules) - before:
                if mod.startswith(prefixes):
                    sys.modules.pop(mod, None)
            for pkg in added:
                sys.modules.pop(pkg, None)


K = _kernel()


@contextlib.contextmanager
def _tpu7x():
    """Pallas TPU metadata on a CPU host (lowering / interpret)."""
    from jax._src.pallas.mosaic import tpu_info
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info as core_tpu_info

        modules = (tpu_info, core_tpu_info)
    except ImportError:
        modules = (tpu_info,)
    names = ("get_tpu_info", "get_device_kind", "is_tpu_device")
    saved = [{n: getattr(m, n) for n in names if hasattr(m, n)} for m in modules]
    public = pltpu.get_tpu_info
    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    pltpu.get_tpu_info = lambda: info
    for m in modules:
        m.get_tpu_info = lambda: info
        m.get_device_kind = lambda: "TPU7x"
        m.is_tpu_device = lambda: True
    try:
        yield
    finally:
        pltpu.get_tpu_info = public
        for m, s in zip(modules, saved):
            for n, v in s.items():
                setattr(m, n, v)


def _mirror(rows=965, seed=0):
    rng = np.random.default_rng(seed)
    sc = rng.uniform(0.001, 0.05, (rows * 128,)).astype(np.float32)
    sc[3] = -0.0
    sc[5] = np.nan
    sc[7] = np.inf
    sc[9] = np.int32(0x7FC01234).view(np.float32)  # a non-canonical NaN payload
    sc[11] = np.int32(-0x3FEDCBA).view(np.float32)  # a negative NaN
    return jnp.asarray(sc)


def _slots(size, t=4096, topk=6, seed=1):
    rng = np.random.default_rng(seed)
    scl = rng.integers(0, size, (t, topk)).astype(np.int32)
    scl[0, :5] = (3, 5, 7, 9, 11)
    return jnp.asarray(scl)


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.int32))


def test_untargeted_cpu_takes_the_xla_gather_even_with_the_env():
    from sglang_tpu.envs import envs

    sc = _mirror(rows=32)
    scl = _slots(sc.size, t=64)
    with envs.SGLANG_TPU_FUSED_EP_COMBINE_SC_PREGATHER.override(True):
        got = K.pregather_scales(sc, scl)
    assert got.shape == scl.shape
    np.testing.assert_array_equal(_bits(got), _bits(sc[scl]))


def test_env_off_traces_the_old_gather():
    sc = _mirror(rows=8)
    scl = _slots(sc.size, t=32)
    with _tpu7x():
        got = str(jax.make_jaxpr(K.pregather_scales)(sc, scl))
    want = str(jax.make_jaxpr(lambda s, i: s[i.astype(jnp.int32)])(sc, scl))
    assert got == want


def _tpu_text(f, *args):
    return jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()


def test_env_on_places_only_the_gather_on_the_sparse_core():
    from sglang_tpu.envs import envs

    sc = _mirror()
    scl = _slots(sc.size)

    def program():  # a fresh function per trace: jit's trace cache does not key on the env
        return lambda s, i: (
            K.pregather_scales(s * 2.0, i) + 1.0
        )  # neighbours stay on the TensorCore

    with _tpu7x(), envs.SGLANG_TPU_FUSED_EP_COMBINE_SC_PREGATHER.override(True):
        on = _tpu_text(program(), sc, scl)
    with _tpu7x():
        off = _tpu_text(program(), sc, scl)
    placed = [l for l in on.splitlines() if "_xla_compute_type" in l]
    assert placed and all("sparse" in l for l in placed)
    assert any("gather" in l for l in placed)
    # only the gather and its int32 index normalisation: no f32 arithmetic from the neighbours
    assert not any(
        "stablehlo.multiply" in l or ("stablehlo.add" in l and "xf32>" in l)
        for l in placed
    )
    assert any(
        "stablehlo.multiply" in l for l in on.splitlines()
    )  # the neighbours exist, unplaced
    assert "_xla_compute_type" not in off


def test_env_on_values_match_the_plain_gather_on_cpu_execution():
    """compute_on is a placement annotation: executing the traced program on the CPU
    (no SparseCore) gives scales[scl] bit for bit, including -0.0 and NaN payloads."""
    sc = _mirror(rows=16)
    scl = _slots(sc.size, t=64)
    # _on_sparse_core directly: pregather_scales keeps the plain gather on an untargeted CPU.
    got = K._on_sparse_core(lambda s, i: s[i])(sc, scl)
    np.testing.assert_array_equal(_bits(got), _bits(sc[scl]))


def test_placement_survives_jax_export_serialization():
    """The served op is exported (cpu_export_jax_op -> jax.export) and re-imported by
    torch_tpu: the SparseCore compute-type attribute has to be in the serialized
    module, on the gather."""
    from jax import export as jex

    from sglang_tpu.envs import envs

    sc = _mirror()
    scl = _slots(sc.size)
    with _tpu7x(), envs.SGLANG_TPU_FUSED_EP_COMBINE_SC_PREGATHER.override(True):
        exp = jex.export(
            jax.jit(lambda s, i: K.pregather_scales(s, i)), platforms=["tpu"]
        )(sc, scl)
    text = exp.mlir_module()
    assert any("gather" in l and "sparseoffload" in l for l in text.splitlines())
    pytest.importorskip("flatbuffers")  # jax's serialization dependency
    text = jex.deserialize(exp.serialize()).mlir_module()
    assert "sparseoffload" in text
    assert any("gather" in l and "sparseoffload" in l for l in text.splitlines())


def test_compute_on_branch_matches_the_installed_jax():
    """The served image runs jax 0.11.2 (compute_on is a transform with
    out_memory_spaces); jax 0.10.x (and 0.11.0) have the context-manager form. Pin which branch
    _on_sparse_core takes so a jax bump that changes the API fails here."""
    import inspect

    from jax.experimental.compute_on import compute_on

    transform = "out_memory_spaces" in inspect.signature(compute_on).parameters
    version = tuple(int(x) for x in jax.__version__.split(".")[:3])
    if version >= (0, 11, 2):  # the served image's jax and later
        assert transform
    elif version < (0, 11, 0):
        assert not transform


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
