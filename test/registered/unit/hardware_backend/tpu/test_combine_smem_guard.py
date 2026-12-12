"""CPU tests for the fs combine's scalar-memory guard (SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET).

The T4096 `_fs_add` combine was two orders of magnitude slower than expected: its whole scale
mirror (f32[123520]) rode scalar prefetch and the scalar-memory footprint crossed a cliff
(~616-633 KB on tpu7x). Over the budget the call now takes a pre-gathered-scale build (the
slot's scale staged per block like the weights). These tests check that build is bitwise
(Pallas interpret mode), that the guard routes by footprint, and that an under-budget call
lowers to exactly the program it lowered to before.
"""

import contextlib
import functools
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
register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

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


@contextlib.contextmanager
def _interpret():
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    orig = K.pl.pallas_call
    K.pl.pallas_call = functools.partial(orig, interpret=pltpu.InterpretParams())
    try:
        yield
    finally:
        K.pl.pallas_call = orig
        assert pl.pallas_call is orig


T, TOPK, HIDDEN = 128, 6, 512
LB = HIDDEN // 128
KW = dict(
    t_local=T,
    topk=TOPK,
    hidden=HIDDEN,
    lane_blocks=LB,
    wire_dtype=jnp.float8_e4m3fn,
    out_dtype=jnp.bfloat16,
)


def _operands(mirror_rows=40, t=T):
    rng = np.random.default_rng(t)
    rr = t * TOPK
    arr = jnp.asarray(rng.standard_normal((rr, LB, 128)).astype(np.float32)).astype(
        jnp.float8_e4m3fn
    )
    sc = jnp.asarray(rng.uniform(0.001, 0.05, (mirror_rows, 128)).astype(np.float32))
    pos = jnp.asarray(rng.permutation(rr).astype(np.int32).reshape(t, TOPK))
    scl = jnp.asarray(
        rng.choice(mirror_rows * 128, rr, replace=False)
        .astype(np.int32)
        .reshape(t, TOPK)
    )
    w = jnp.asarray(rng.dirichlet(np.ones(TOPK), t).astype(np.float32))
    keep = jnp.asarray(rng.random(t) > 0.1)
    add = jnp.asarray(rng.standard_normal((t, HIDDEN)).astype(np.float32)).astype(
        jnp.bfloat16
    )
    return arr, sc, scl, w, pos, keep, add


def _bits(x):
    return np.asarray(x.view(jnp.uint16))


# 512 (4 blocks: the block-pair loop runs) passed too, but takes ~20 min in interpret mode;
# set SGLANG_TPU_SLOW_INTERPRET_TESTS=1 to include it.
@pytest.mark.parametrize(
    "t", [128] + ([512] if os.environ.get("SGLANG_TPU_SLOW_INTERPRET_TESTS") else [])
)
def test_pregather_build_is_bitwise_with_and_without_the_fold(t):
    kw = dict(KW, t_local=t)
    arr, sc, scl, w, pos, keep, add = _operands(mirror_rows=64, t=t)
    with _tpu7x(), _interpret():
        a = K._build_combine_fs_fold_kernel(**kw, out_scale=1.5)(
            arr, sc, scl, w, pos, keep, add
        )
        b = K._build_combine_fs_fold_kernel(**kw, out_scale=1.5, pregather=True)(
            arr, sc, scl, w, pos, keep, add
        )
        c = K._build_combine_fs_kernel(**kw)(arr, sc, scl, w, pos)
        d = K._build_combine_fs_fold_kernel(**kw, out_scale=None, pregather=True)(
            arr, sc, scl, w, pos
        )
    np.testing.assert_array_equal(_bits(a), _bits(b))
    np.testing.assert_array_equal(_bits(c), _bits(d))


def test_footprint_matches_the_served_t4096_cliff():
    """Served operand sizes from the HLO dump: mirror f32[123520] at t4096
    (483 x 128 at t2048). The fold build is over the 512 KiB default, t2048 is far under."""
    kw = dict(KW, t_local=4096, hidden=5120, lane_blocks=40)
    with _tpu7x():
        fold = K._build_combine_fs_fold_kernel(**kw, out_scale=1.5)
        fold2k = K._build_combine_fs_fold_kernel(
            **dict(kw, t_local=2048), out_scale=1.5
        )
    assert 600_000 < fold.smem_bytes(123520) < 660_000
    assert fold2k.smem_bytes(483 * 128) < 512 * 1024
    assert K.combine_smem_budget_bytes() == 512 * 1024


@pytest.mark.parametrize("out_scale", [None, 1.5])
def test_guard_routes_by_footprint(out_scale, monkeypatch):
    from sglang_tpu.envs import envs

    calls = []
    primary = lambda *a: calls.append("primary") or "p"  # noqa: E731
    primary.smem_bytes = lambda size: 4 * size
    monkeypatch.setattr(
        K,
        "_build_combine_fs_fold_kernel",
        lambda **kw: lambda *a: calls.append(("safe", kw["pregather"])) or "s",
    )
    base = {k: v for k, v in KW.items()}
    fn = K._guarded_combine(base, out_scale, primary)
    small = jnp.zeros((10, 128), jnp.float32)  # 5 KB
    big = jnp.zeros((2000, 128), jnp.float32)  # 1 MB
    assert fn(None, small, None, None, None, None, None) == "p"
    assert fn(None, big, None, None, None, None, None) == "s"
    with envs.SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET.override(0):
        assert fn(None, big, None, None, None, None, None) == "p"  # guard off
    assert calls == ["primary", ("safe", True), "primary"]


def test_under_budget_call_lowers_to_the_unguarded_program():
    """The guard is Python-side only: an under-budget call lowers byte-identically."""
    arr, sc, scl, w, pos, keep, add = _operands()
    with _tpu7x():
        primary = K._build_combine_fs_fold_kernel(**KW, out_scale=1.5)
        guarded = K._guarded_combine(dict(KW), 1.5, primary)
        args = (arr, sc, scl, w, pos, keep, add)

        def tpu_text(f):
            return jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()

        want = tpu_text(lambda *a: primary(*a))
        got = tpu_text(lambda *a: guarded(*a))
        assert "moe_v2_combine" in want
    assert got == want


def test_non_fold_footprint_formula_and_the_budget_edge(monkeypatch):
    """The unfolded build has no smem_bytes: whole pos + mirror in scalar prefetch plus
    2 x n_pos + 4 x n_tab staging words. Exactly at the budget stays on the primary."""
    from sglang_tpu.envs import envs

    kw = dict(KW, t_local=4096, hidden=5120, lane_blocks=40)
    prim = object()
    ch = K.fs_combine_chunk(4096, TOPK)
    n_tab = TOPK * K.FS_COMBINE_RING * ch
    want = 4 * (4096 * TOPK + 123520 + 2 * (n_tab + K._TABLE_TILE) + 4 * n_tab)
    assert K.primary_smem_bytes(prim, kw, None, 123520) == want
    assert 600_000 < want < 620_000
    calls = []
    primary = lambda *a: calls.append("p")  # noqa: E731
    primary.smem_bytes = lambda size: 1000
    monkeypatch.setattr(
        K, "_build_combine_fs_fold_kernel", lambda **k: lambda *a: calls.append("s")
    )
    fn = K._guarded_combine(dict(KW), None, primary)
    with envs.SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET.override(1000):
        fn(None, jnp.zeros((1,)), None, None, None)
    with envs.SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET.override(999):
        fn(None, jnp.zeros((1,)), None, None, None)
    assert calls == ["p", "s"]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
