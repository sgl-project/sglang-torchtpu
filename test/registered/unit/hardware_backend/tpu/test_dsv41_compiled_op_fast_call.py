# SPDX-License-Identifier: Apache-2.0
"""CPU tests: SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL, compiled_op's serving-call
fast path (sglang_tpu/compilation/compiled_op_fast_call.py).

Every op is a real ``@compiled_op`` wrapper, built fresh per test, over a real
direct_compile ``CompiledFunction`` whose ``_compile`` is replaced by a stand-in
artifact: it records the key it was compiled for and the arguments each launch
receives, and runs the op eagerly, returning fresh output buffers (as a TPU launch
does). ``_get_artifact`` (key, cache, fail_on_recompile, cache stores) is the real
one. The same seeded call sequence runs with the seam off and on; the launches
(key, arguments leaf by leaf including which caller tensor or a clone, outputs),
the compile list and the cache keys must be identical.
"""

from __future__ import annotations

import collections
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import os
import random
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.utils._pytree import tree_flatten, tree_map

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.compilation import compiled_op as co
from sglang.srt.compilation.compiled_op import compiled_op, warmup_compiled_op
from sglang.srt.environ import envs as core_envs
from sglang_tpu.compilation import compiled_op_fast_call as cof

_DC = "sglang_tpu.compilation.direct_compile"
_CHILD_ENV = "SGLANG_TEST_COP_FAST_CALL_CHILD"
# direct_compile imports torch_tpu, which CPU hosts lack: the tests run in a child
# interpreter that stubs it (as test_direct_compile_fast_runner.py does), so no
# stub, stub-backed module or JAX pytree registration leaks into this process.
_CHILD = os.environ.get(_CHILD_ENV) == "1"


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch_tpu" or fullname.startswith("torch_tpu."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = MagicMock(name=spec.name)
        module.__path__ = []
        module.__spec__ = spec
        return module

    def exec_module(self, module):
        pass


if _CHILD:
    # Always the stub, also on a TPU host (the artifacts are stand-ins).
    sys.meta_path.insert(0, _StubFinder())
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.modules["zstandard"] = MagicMock(name="zstandard")
    if "tpu" not in torch._dynamo.list_backends():
        torch._dynamo.register_backend(name="tpu")(lambda gm, ex: gm.forward)
    dc = importlib.import_module(_DC)
else:
    dc = SimpleNamespace(CompiledFunction=object)

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

# Held outside a module attribute too: HookRegistry's _propagate_patch rebinds
# every module attribute that is the original.
_SEAM = (co.compiled_op_fast_call,)
_ORIGINAL_SEAM = _SEAM[0]
_GRAPH = type("G", (), {"graph": type("T", (), {"tpu_compile_tracer": "direct"})()})()


# --- stand-ins ---------------------------------------------------------------


class _Art:
    """A compiled artifact stand-in: records each launch, runs the op eagerly."""

    def __init__(self, fn, key, world):
        self.fn, self.key, self.world = fn, key, world
        self.launch_label = None

    def wait_for_compile(self):
        pass

    def __call__(self, call):
        args, kwargs = call
        self.world.launch(self, args, kwargs)
        out = self.fn(*args, **kwargs)
        return tree_map(lambda t: t.clone() if isinstance(t, torch.Tensor) else t, out)


class _CF(dc.CompiledFunction):
    """The real CompiledFunction with a recording ``_compile``."""

    world = None

    def _compile(self, args, kwargs, **_):
        key = self.specialization_key(*args, **kwargs)
        self.world.compiles.append((self._label_name, key))
        return _Art(self.fn, key, self.world)


class _World:
    def __init__(self):
        self.compiles = []
        self.launches = []
        self.raw = ()

    def direct(self, fn, **kw):
        cf = _CF(fn, **kw)
        cf.world = self
        return cf

    def launch(self, art, args, kwargs):
        self.launches.append((art.key, _describe((args, kwargs), self.raw)))


def _tensor_desc(t, raw):
    src = next((i for i, r in enumerate(raw) if r is t), "clone")
    vals = None if t.device.type == "meta" else t.tolist()
    return (
        tuple(t.shape),
        t.stride(),
        t.storage_offset(),
        t.dtype,
        str(t.device),
        t._base is None,
        src,
        vals,
    )


def _describe(tree, raw=()):
    leaves, spec = tree_flatten(tree)
    return (
        str(spec),
        [
            _tensor_desc(v, raw) if isinstance(v, torch.Tensor) else (type(v), v)
            for v in leaves
        ],
    )


@contextlib.contextmanager
def _world(fast: bool, *, stride_cache: bool = False):
    world = _World()
    cof.reset_stats()
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(co, "is_tpu", lambda: True))
        stack.enter_context(patch.object(co, "get_exec", lambda: _GRAPH))
        stack.enter_context(patch.object(co, "direct_compile", world.direct))
        stack.enter_context(patch.object(co, "current_warmup_queue", lambda: None))
        stack.enter_context(
            patch.object(dc, "current_lowered_graph_store", lambda: None)
        )
        stack.enter_context(
            patch.object(
                co,
                "compiled_op_fast_call",
                cof.installed_fast_call if fast else _ORIGINAL_SEAM,
            )
        )
        stack.enter_context(core_envs.SGLANG_ENABLE_TORCH_COMPILE.override(True))
        stack.enter_context(
            core_envs.SGLANG_OPT_COMPILED_OP_STRIDE_CACHE.override(stride_cache)
        )
        stack.enter_context(core_envs.SGLANG_DIRECT_COMPILE_ASYNC.override(False))
        yield world


# --- ops (fresh wrappers per world: a wrapper keeps its first CompiledFunction) ---


def _make_ops():
    @compiled_op()
    def pos(x, y, scale=2):
        return x * scale + y.sum()

    @compiled_op()
    def kw(window, seq_lens, *, bonus, live_mask=None, flag=False):
        out = window.sum(-1) + seq_lens + bonus
        if live_mask is not None:
            out = out * live_mask
        return (out, out + 1) if flag else {"a": out, "b": window[..., 0]}

    @compiled_op()
    def rows(positions, locs, buffers, layout):
        base = positions.sum() + locs.sum() + len(layout)
        return tuple(b + base for b in buffers)

    @compiled_op()
    def nested(x, cfg, items, mode="a"):
        out = x + cfg["a"] * cfg["b"]
        for t in items:
            out = out + t.sum()
        return out if mode == "a" else out * 2

    @compiled_op(spmd_safe=True)
    def shared(x, n):
        return x * n

    @compiled_op()
    def var(*xs, **named):
        out = sum(x.sum() for x in xs)
        for k in sorted(named):
            out = out + named[k].sum()
        return out

    @compiled_op()
    def named(r, k):
        return r[0] + r[1] * k

    return {f.__name__: f for f in (pos, kw, rows, nested, shared, var, named)}


# --- seeded call specs ---------------------------------------------------------

_DTYPES = (torch.int32, torch.int64, torch.float32)
Rows = collections.namedtuple("Rows", "a b")
Rows2 = collections.namedtuple("Rows2", "a b")


class T:
    """A tensor spec: materialised per world from a seed."""

    def __init__(self, shape, dtype=torch.int64, form="own", device="cpu"):
        self.shape, self.dtype, self.form, self.device = (
            tuple(shape),
            dtype,
            form,
            device,
        )

    def make(self, gen):
        def rand(shape):
            if self.dtype.is_floating_point:
                v = torch.randn(shape, generator=gen)
            else:
                v = torch.randint(0, 7, shape, generator=gen)
            return v.to(self.dtype)

        s = self.shape
        if self.form == "own":
            t = rand(s)
        elif self.form == "view0":  # a canonical view: offset 0, contiguous
            t = rand((s[0] + 3, *s[1:]))[: s[0]]
        elif self.form == "offset":  # a view at offset 1: the generic path clones
            t = rand((s[0] + 3, *s[1:]))[1 : 1 + s[0]]
        elif self.form == "transposed":
            t = rand(tuple(reversed(s))).t()
        elif self.form == "expand":
            t = rand((1, *s[1:])).expand(s)
        else:
            raise AssertionError(self.form)
        return t.to("meta") if self.device == "meta" else t


def _materialise(spec, seed):
    gen = torch.Generator().manual_seed(seed)

    def m(v):
        if isinstance(v, T):
            return v.make(gen)
        if type(v) is tuple:
            return tuple(m(x) for x in v)
        if type(v) in (Rows, Rows2):
            return type(v)(*(m(x) for x in v))
        if type(v) is list:
            return [m(x) for x in v]
        if type(v) is dict:
            return {k: m(x) for k, x in v.items()}
        return v

    args, kwargs = spec
    return tuple(m(a) for a in args), {k: m(v) for k, v in kwargs.items()}


def _pool(rng: random.Random):
    """Per op, call specs differing in each fingerprint component."""
    sq = (3, 3)
    pos = [
        ((T((4,)), T((2,))), {}),
        ((T((4,)), T((2,)), 2), {}),
        ((T((4,)),), {"y": T((2,))}),
        ((T((4,)), T((2,))), {"scale": 3}),
        ((T((4,)), T((2,))), {"scale": 2.0}),
        ((T((4,)), T((2,))), {"scale": 2}),
        ((T((4,)), T((2,))), {"scale": 1}),
        ((T((4,)), T((2,))), {"scale": True}),
        ((T((5,)), T((2,))), {}),
        ((T((4,), torch.int32), T((2,))), {}),
        ((T((4,), torch.float32), T((2,))), {}),
        ((T((4,), form="view0"), T((2,))), {}),
        ((T((4,), form="offset"), T((2,))), {}),
        ((T((4,), device="meta"), T((2,), device="meta")), {}),
        ((T(sq), T((2,))), {}),
        ((T(sq, form="transposed"), T((2,))), {}),
        ((T(sq, form="expand"), T((2,))), {}),
        ((T(sq, form="view0"), T((2,))), {}),
    ]
    kw = []
    for live in (None, T((2,), torch.int64)):
        for flag in (False, True):
            k = {"bonus": T((2,)), "flag": flag}
            if live is not None:
                k["live_mask"] = live
            kw.append(((T((2, 6)), T((2,))), k))
            kw.append(((T((2, 6)), T((2,))), dict(reversed(list(k.items())))))
    kw.append(((T((2, 6), form="offset"), T((2,))), {"bonus": T((2,))}))
    kw.append(((T((2, 6), torch.int32), T((2,))), {"bonus": T((2,))}))
    kw.append(((), {"window": T((2, 6)), "seq_lens": T((2,)), "bonus": T((2,))}))
    kw.append(((T((2, 6), torch.float32), T((2,))), {"bonus": T((2,))}))
    kw.append(((T((2, 7)), T((2,))), {"bonus": T((2,))}))
    bufs = tuple(T((4 + i,), torch.int32) for i in range(3))
    rows = [
        ((T((6,)), T((6,)), bufs, "L6:abc"), {}),
        ((T((6,)), T((6,)), bufs, "L6:xyz"), {}),
        ((T((6,)), T((6,)), list(bufs), "L6:abc"), {}),
        ((T((6,)), T((6,)), bufs[:2], "L6:abc"), {}),
        ((T((6,)), T((6,)), (bufs[0], T((4,), torch.int64), bufs[2]), "L6:abc"), {}),
        ((T((6,)), T((6,)), (bufs[0], T((4,), form="offset"), bufs[2]), "L6:abc"), {}),
        ((T((6,)), T((6,))), {"buffers": bufs, "layout": "L6:abc"}),
        ((T((12,)), T((12,)), bufs, "L6:abc"), {}),
    ]
    nested = [
        ((T((3,)), {"a": T((3,)), "b": 2}, [T((2,))]), {}),
        ((T((3,)), {"b": 2, "a": T((3,))}, [T((2,))]), {}),
        ((T((3,)), {"a": T((3,)), "b": 3}, [T((2,))]), {}),
        ((T((3,)), {"a": T((3,)), "c": 2}, [T((2,))]), {}),
        ((T((3,)), {"a": T((3,)), "b": 2}, [T((2,)), T((2,))]), {}),
        ((T((3,)), {"a": T((3,)), "b": 2}, (T((2,)),)), {}),
        ((T((3,)), {"a": T((3,)), "b": 2}, [T((2,))]), {"mode": "b"}),
        ((T((3,)), {"a": T((3,), form="offset"), "b": 2}, [T((2,))]), {}),
    ]
    # "nested" with "c" instead of "b" would KeyError in the op: give it "b" too.
    nested[3] = ((T((3,)), {"a": T((3,)), "b": 2, "c": 2}, [T((2,))]), {})
    # Same values under other key names.
    nested.append(((T((3,)), {"a": T((3,)), "b": 2, "y": 1}, [T((2,))]), {}))
    nested.append(((T((3,)), {"a": T((3,)), "b": 2, "z": 1}, [T((2,))]), {}))
    shared = [
        ((T((4,)), 2), {}),
        ((T((4,)), 3), {}),
        ((T((4,)),), {"n": 2}),
        ((T((8,)), 2), {}),
        ((T((4,), torch.float32), 2), {}),
    ]
    var = [
        ((T((2,)), T((2,))), {}),
        ((T((2,)),), {"b": T((2,))}),
        ((T((2,)),), {"a": T((2,))}),
        ((T((2,)), T((3,))), {}),
        ((), {"a": T((2,)), "b": T((2,))}),
        ((), {"b": T((2,)), "a": T((2,))}),
    ]
    named = [
        ((Rows(T((3,)), T((3,))), 2), {}),
        ((Rows2(T((3,)), T((3,))), 2), {}),
        (((T((3,)), T((3,))), 2), {}),
        ((Rows(T((3,), form="offset"), T((3,))), 2), {}),
        ((Rows(T((3,)), T((3,), torch.int32)), 2), {}),
    ]
    return {
        "named": named,
        "pos": pos,
        "kw": kw,
        "rows": rows,
        "nested": nested,
        "shared": shared,
        "var": var,
    }


def _sequence(seed: int, n: int = 300):
    rng = random.Random(seed)
    pools = _pool(rng)
    seq = []
    for i in range(n):
        name = rng.choice(sorted(pools))
        seq.append((name, rng.randrange(len(pools[name])), i))
    return pools, seq


def _run(fast: bool, seed: int, *, stride_cache: bool = False):
    pools, seq = _sequence(seed)
    ops = _make_ops()
    results = []
    with _world(fast, stride_cache=stride_cache) as world:
        for name, index, i in seq:
            args, kwargs = _materialise(pools[name][index], seed * 1000 + i)
            world.raw = tuple(
                v
                for v in tree_flatten((args, kwargs))[0]
                if isinstance(v, torch.Tensor)
            )
            out = ops[name](*args, **kwargs)
            results.append((name, index, _describe(out)))
        caches = {
            name: [repr(k) for k in _compiled_fn(op).cache]
            for name, op in ops.items()
            if _compiled_fn(op) is not None
        }
        stats = dict(cof.STATS)
    return {
        "results": results,
        "launches": world.launches,
        "compiles": world.compiles,
        "caches": caches,
    }, stats


def _assert_runs_equal(a, b):
    assert a["compiles"] == b["compiles"]
    assert a["caches"] == b["caches"]
    assert len(a["launches"]) == len(b["launches"])
    for i, (x, y) in enumerate(zip(a["launches"], b["launches"])):
        assert x == y, f"launch {i}: {x} != {y}"
    for i, (x, y) in enumerate(zip(a["results"], b["results"])):
        assert x == y, f"result {i}: {x} != {y}"


@pytest.fixture(autouse=True)
def _clean(request):
    if (request.node.name == "test_in_child_interpreter") == _CHILD:
        pytest.skip("runs in the child interpreter" if not _CHILD else "parent only")
    cof.reset_stats()
    yield
    cof.reset_stats()
    assert co.compiled_op_fast_call is _SEAM[0] and _ORIGINAL_SEAM is _SEAM[0]


# --- tests ---------------------------------------------------------------------


def test_in_child_interpreter():
    """Runs every other test of this file in a child interpreter with torch_tpu
    stubbed; its summary line is printed."""
    env = dict(os.environ, **{_CHILD_ENV: "1"})
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-q",
            "-s",
            __file__,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=1200,
    )
    tail = "\n".join(proc.stdout.splitlines()[-40:])
    print(tail)
    assert proc.returncode == 0, tail + proc.stderr[-4000:]


def test_seam_default_is_off():
    assert co.compiled_op_fast_call() is None


def test_flag_off_never_touches_the_fast_path():
    with (
        patch.object(cof, "call", side_effect=AssertionError("call")),
        patch.object(cof, "learn", side_effect=AssertionError("learn")),
        patch.object(cof, "fingerprint", side_effect=AssertionError("fp")),
    ):
        run, stats = _run(False, seed=1)
    assert not any(stats.values())
    assert run["launches"]


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_on_matches_off_over_randomized_calls(seed):
    off, _ = _run(False, seed)
    on, stats = _run(True, seed)
    _assert_runs_equal(off, on)
    assert stats["hit"] > 40, stats
    assert stats["learned"] > 10, stats
    assert stats["uncacheable"] > 0, stats  # the offset / transposed / expand forms


def test_stride_cache_env_does_not_matter():
    off, _ = _run(False, 5, stride_cache=False)
    on, stats = _run(True, 5, stride_cache=True)
    _assert_runs_equal(off, on)
    assert stats["hit"] > 0


def test_learned_key_is_the_slow_key_and_artifact_is_cached():
    ops = _make_ops()
    with _world(True) as world:
        x, y = torch.arange(4), torch.arange(2)
        for _ in range(3):
            ops["pos"](x, y)
        cf = _compiled_fn(ops["pos"])
        state = getattr(cf, cof._ATTR)
        assert state.artifacts
        ((fp, (plan, art, key)),) = state.entries.items()
        bound = co.inspect.signature(cf.fn).bind(x, y)
        bound.apply_defaults()
        assert key == cf.specialization_key(*bound.args, **bound.kwargs)
        assert cf.cache[key] is art
        assert plan is not None  # the default scale is appended
        assert cof.STATS["hit"] == 1 and len(world.compiles) == 1


def _compiled_fn(op):
    cell = dict(zip(op.__code__.co_freevars, op.__closure__))["compiled_fn"]
    return cell.cell_contents


def test_miss_falls_back_and_never_compiles_on_the_fast_path():
    ops = _make_ops()
    with _world(True) as world:
        ops["pos"](torch.arange(4), torch.arange(2))
        ops["pos"](torch.arange(4), torch.arange(2))  # learns
        assert cof.STATS["learned"] == 1
        ops["pos"](torch.arange(5), torch.arange(2))  # new shape: generic path
        assert len(world.compiles) == 2
        assert cof.STATS["hit"] == 0


def test_new_specialization_invalidates_then_relearns():
    ops = _make_ops()
    with _world(True) as world:
        a = (torch.arange(4), torch.arange(2))
        ops["pos"](*a)
        ops["pos"](*a)  # learn
        ops["pos"](*a)  # hit
        assert cof.STATS["hit"] == 1
        warmup_compiled_op(ops["pos"], torch.arange(9), torch.arange(2))  # a store
        assert len(world.compiles) == 2
        ops["pos"](*a)  # stale snapshot: generic, relearn
        assert cof.STATS["hit"] == 1 and cof.STATS["reset"] == 1
        ops["pos"](*a)
        assert cof.STATS["hit"] == 2


def test_replaced_artifact_at_the_same_key_is_used():
    """A store replacing a key's artifact (a shared warmup's, or any other) bumps
    the cache's mutation count: the fast path drops the old artifact."""
    ops = _make_ops()
    with _world(True) as world:
        a = (torch.arange(4), torch.arange(2))
        ops["pos"](*a)
        ops["pos"](*a)
        cf = _compiled_fn(ops["pos"])
        (key,) = cf.cache
        new = _Art(cf.fn, key, world)
        cf.cache[key] = new  # any store counts (as _get_artifact's does)
        n = len(world.launches)
        ops["pos"](*a)
        ops["pos"](*a)
        assert cof.STATS["hit"] == 1
        # Both launches went to the new artifact (the stand-in records its key).
        assert [world.launches[i][0] for i in (n, n + 1)] == [key, key]
        assert getattr(cf, cof._ATTR).entries.popitem()[1][1] is new


@pytest.mark.parametrize("how", ["clear", "replace"])
def test_cleared_or_replaced_cache_invalidates(how):
    ops = _make_ops()
    with _world(True) as world:
        a = (torch.arange(4), torch.arange(2))
        ops["pos"](*a)
        ops["pos"](*a)
        cf = _compiled_fn(ops["pos"])
        if how == "clear":
            cf.cache.clear()
        else:
            cf.cache = {}
        ops["pos"](*a)  # must compile again through the generic path
        assert len(world.compiles) == 2
        assert cof.STATS["hit"] == 0


def test_torch_compile_env_off_runs_eagerly_despite_learned_entries():
    ops = _make_ops()
    with _world(True) as world:
        a = (torch.arange(4), torch.arange(2))
        ops["pos"](*a)
        ops["pos"](*a)
        n = len(world.launches)
        with core_envs.SGLANG_ENABLE_TORCH_COMPILE.override(False):
            out = ops["pos"](*a)
        assert len(world.launches) == n and cof.STATS["hit"] == 0
        assert torch.equal(out, a[0] * 2 + a[1].sum())


def _census(fast: bool):
    ops = _make_ops()
    warm = [
        ("pos", (torch.arange(4), torch.arange(2)), {}),
        ("pos", (torch.arange(8), torch.arange(2)), {}),
        (
            "kw",
            (torch.ones(2, 6, dtype=torch.long), torch.arange(2)),
            {"bonus": torch.arange(2)},
        ),
        (
            "rows",
            (
                torch.arange(6),
                torch.arange(6),
                (torch.zeros(4, dtype=torch.int32),),
                "L",
            ),
            {},
        ),
        ("shared", (torch.arange(4), 2), {}),
    ]
    with _world(fast) as world:
        for name, args, kwargs in warm:
            warmup_compiled_op(ops[name], *args, **kwargs)
        warm_compiles = list(world.compiles)
        rng = random.Random(7)
        with torch.compiler.set_stance("fail_on_recompile"):
            for i in range(120):
                name, args, kwargs = rng.choice(warm)
                if i % 5 == 0:  # an offset view of the same shape: cloned, same key
                    big = torch.cat([args[0][:1], args[0]])
                    args = (big[1:],) + args[1:]
                ops[name](*args, **kwargs)
            serving_compiles = world.compiles[len(warm_compiles) :]
            with pytest.raises(RuntimeError, match="Detected recompile"):
                ops["pos"](torch.arange(16), torch.arange(2))
            with pytest.raises(RuntimeError, match="Detected recompile"):
                ops["shared"](torch.arange(4), 5)
        keys = {
            n: sorted(map(repr, _compiled_fn(op).cache))
            for n, op in ops.items()
            if _compiled_fn(op) is not None
        }
        return warm_compiles, serving_compiles, keys, world.launches, dict(cof.STATS)


def test_census_after_warmup_and_freeze_matches_off():
    w0, s0, k0, l0, _ = _census(False)
    w1, s1, k1, l1, stats = _census(True)
    assert w0 == w1 and len(w0) == 5
    assert s0 == s1 == []
    assert k0 == k1
    assert l0 == l1
    assert stats["hit"] > 50, stats


def test_spmd_safe_keys_have_no_structure_and_match():
    ops = _make_ops()
    with _world(True) as world:
        for _ in range(3):
            ops["shared"](torch.arange(4), 2)
        cf = _compiled_fn(ops["shared"])
        (key,) = cf.cache
        assert key == (((4,), torch.int64, "cpu"), ("int", 2))
        assert cf._name.endswith(".shared")
        assert cof.STATS["hit"] == 1 and len(world.compiles) == 1


def test_non_compiled_function_stand_in_skips_only_the_binding():
    """A direct_compile stand-in that is not a CompiledFunction (the census suites'
    _FakeDirect): the fast path calls it with the bound, canonical arguments."""
    seen = []

    class Stand:
        def __init__(self, fn, *, specialization_key, **_):
            self.fn, self.key = fn, specialization_key
            self.cache = {}

        def __call__(self, *args, **kwargs):
            seen.append(self.key(*args, **kwargs))
            return self.fn(*args, **kwargs)

    ops = _make_ops()
    with _world(True):
        with patch.object(co, "direct_compile", Stand):
            for _ in range(3):
                ops["kw"](
                    torch.ones(2, 6, dtype=torch.long),
                    torch.arange(2),
                    flag=True,
                    bonus=torch.arange(2),
                )
    assert len(seen) == 3 and seen[0] == seen[1] == seen[2]
    assert cof.STATS["hit"] == 1
    state = getattr(_compiled_fn(ops["kw"]), cof._ATTR)
    assert not state.artifacts


def test_hook_spec_follows_the_env():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.hooks import compiled_op_fast_call as hook

    with tpu_envs.SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL.override(False):
        assert hook.hook_specs() == []
    with tpu_envs.SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL.override(True):
        ((target, fn, kind),) = hook.hook_specs()
    assert target == "sglang.srt.compilation.compiled_op.compiled_op_fast_call"
    assert kind is HookType.REPLACE and fn is cof.installed_fast_call
    original = _SEAM[0]
    try:
        HookRegistry._apply_target(target, [(kind, fn, None)])
        assert co.compiled_op_fast_call() is cof.FAST_CALL
    finally:
        # Undo the patch and its propagation (e.g. this module's _ORIGINAL_SEAM).
        wrapped = co.compiled_op_fast_call
        for module in list(sys.modules.values()):
            for name, value in list(getattr(module, "__dict__", {}).items()):
                if value is wrapped and wrapped is not original:
                    setattr(module, name, original)
    assert co.compiled_op_fast_call is original and _ORIGINAL_SEAM is original


def test_uncacheable_nodes_take_the_generic_path():
    @compiled_op()
    def f(p, s):
        return p[0] + p[1]

    with _world(True) as world:
        for _ in range(3):
            f((torch.arange(2), torch.arange(2)), torch.device("cpu"))
        for _ in range(3):
            f((torch.arange(2), torch.arange(2)), float("nan"))
    # The first call builds the compiled function (no fast path yet): 2 + 3.
    assert cof.STATS["hit"] == 0 and cof.STATS["uncacheable"] == 5
    assert len(world.compiles) >= 2


# --- mutation check: drop one fingerprint component -> the differential fails ---


def _leaf_without(drop):
    real = cof._leaf

    def leaf(x):
        t = type(x)
        if t is torch.Tensor:
            fields = {
                "shape": x.shape,
                "stride": x.stride(),
                "offset": x.storage_offset(),
                "dtype": x.dtype,
                "device": x.device,
                "form": x._base is None,
            }
            fields.pop(drop, None)
            return tuple(fields.values())
        if t in cof._SCALARS:
            if drop == "scalar_type":
                return ("s", x)
            if drop == "scalar_value":
                return (t,)
            return real(x)
        if t is tuple or t is list:
            head = "seq" if drop == "container_type" else t
            return (head, tuple([leaf(v) for v in x]))
        if t is dict:
            out = ["d"]
            for k, v in x.items():
                if drop != "dict_keys":
                    out.append(k)
                out.append(leaf(v))
            return tuple(out)
        raise cof._Uncacheable

    return leaf


def _fingerprint_without_names(args, kwargs):
    return tuple([cof._leaf(v) for v in args] + [cof._leaf(v) for v in kwargs.values()])


@pytest.mark.parametrize(
    "drop",
    [
        "shape",
        "stride",
        "offset",
        "dtype",
        "device",
        "scalar_type",
        "scalar_value",
        "container_type",
        "dict_keys",
        "kw_names",
    ],
)
def test_mutation_dropping_a_fingerprint_component_is_caught(drop):
    """Every fingerprint component but the form is load-bearing for some call in
    the pool. (The form is a guard only: neither the key nor the canonical rule
    reads it, so no observable launch differs without it.)"""
    detected = False
    for seed in (1, 2, 3, 4):
        off, _ = _run(False, seed)
        try:
            if drop == "kw_names":
                ctx = patch.object(cof, "fingerprint", _fingerprint_without_names)
            else:
                ctx = patch.object(cof, "_leaf", _leaf_without(drop))
            with ctx:
                on, _ = _run(True, seed)
            _assert_runs_equal(off, on)
        except Exception:  # a differing launch, or a crash on a wrong plan
            detected = True
            break
    assert detected, drop


# --- microbench (prints; no timing assert) ---------------------------------------


def test_microbench_per_call_us(capsys):
    """Per-call host cost of the compiled_op wrapper + direct_compile lookup, seam
    off vs on, interleaved blocks; the artifact returns prebuilt outputs (on TPU
    the call is a launch). c4 leaf structures: row_fields (2 + 8 buffers + str,
    12 outputs) and step_start (2 positional + 3 keyword tensors, 8 outputs)."""
    outs12 = tuple(torch.zeros(2) for _ in range(12))
    outs8 = tuple(torch.zeros(2) for _ in range(8))

    class Art:
        launch_label = None

        def __init__(self, out):
            self.out = out

        def wait_for_compile(self):
            pass

        def __call__(self, call):
            return self.out

    class CF(dc.CompiledFunction):
        def _compile(self, args, kwargs, **_):
            return Art(outs12 if self.fn.__name__ == "row_fields" else outs8)

    @compiled_op()
    def row_fields(positions, out_cache_loc, buffers, layout):
        raise AssertionError

    @compiled_op()
    def step_start(window, seq_lens, *, bonus_tokens, live_mask, req_pool_indices):
        raise AssertionError

    rf_args = (
        torch.zeros(6, dtype=torch.int64),
        torch.zeros(6, dtype=torch.int64),
        tuple(torch.zeros(4 + i, dtype=torch.int32) for i in range(8)),
        "L6:abc",
    )
    ss_args = (torch.zeros(1, 24, dtype=torch.int64), torch.zeros(1, dtype=torch.int64))
    ss_kw = dict(
        bonus_tokens=torch.zeros(1, dtype=torch.int64),
        live_mask=torch.ones(1, dtype=torch.bool),
        req_pool_indices=torch.ones(1, dtype=torch.int64),
    )
    calls = {
        "row_fields": lambda: row_fields(*rf_args),
        "step_start": lambda: step_start(*ss_args, **ss_kw),
    }
    times = {(n, m): [] for n in calls for m in (False, True)}
    with _world(False):
        with patch.object(co, "direct_compile", lambda fn, **kw: CF(fn, **kw)):
            for f in calls.values():
                f()
            for block in range(40):
                for fast in (False, True) if block % 2 else (True, False):
                    seam = cof.installed_fast_call if fast else _ORIGINAL_SEAM
                    with patch.object(co, "compiled_op_fast_call", seam):
                        for name, f in calls.items():
                            f()
                            t0 = time.perf_counter_ns()
                            for _ in range(100):
                                f()
                            times[(name, fast)].append(
                                (time.perf_counter_ns() - t0) / 100 / 1e3
                            )
    with capsys.disabled():
        for name in calls:
            off = statistics.median(times[(name, False)])
            on = statistics.median(times[(name, True)])
            print(
                f"\n[cop_fast_call bench] {name}: off {off:.1f} us, on {on:.1f} us, "
                f"saved {off - on:.1f} us/call"
            )
    assert cof.STATS["hit"] > 0


def test_cloned_leaf_or_tensor_default_is_remembered_as_not_learnable():
    """A call whose tensor the generic path clones (offset view), or an op with a
    tensor default, is checked once, then kept as a negative entry: every call
    takes the generic path (same launches as off), the check is not repeated."""
    default = torch.arange(2)

    def calls(fast):
        @compiled_op()
        def g(x, y=default):
            return x + y.sum()

        with _world(fast) as world:
            base = torch.arange(8)
            for _ in range(4):
                world.raw = (base,)
                g(base[1:5])  # offset 1: cloned
            for _ in range(4):
                x = torch.arange(4)
                world.raw = (x,)
                g(x)  # canonical, but the default is a tensor
            cf = _compiled_fn(g)
            entries = dict(getattr(cf, cof._ATTR).entries) if fast else {}
            return world.launches, world.compiles, entries, dict(cof.STATS)

    l0, c0, _, _ = calls(False)
    l1, c1, entries, stats = calls(True)
    assert l0 == l1 and c0 == c1
    assert stats["hit"] == 0 and stats["learned"] == 0
    assert stats["uncacheable"] == 2, stats
    assert list(entries.values()) == [None, None]


def test_tensor_subclass_leaf_is_fingerprinted_with_its_type():
    class Sub(torch.Tensor):
        pass

    def calls(fast):
        @compiled_op()
        def h(x, y):
            return x + y

        with _world(fast) as world:
            for i in range(6):
                x = torch.arange(3)
                x = x.as_subclass(Sub) if i % 2 else x
                y = torch.ones(3, dtype=torch.long)
                world.raw = (x, y)
                h(x, y)
            return world.launches, world.compiles, dict(cof.STATS)

    l0, c0, _ = calls(False)
    l1, c1, stats = calls(True)
    assert c0 == c1 and len(c0) == 1  # the key ignores the subclass
    assert l0 == l1
    assert stats["learned"] == 2 and stats["hit"] == 3, stats
    assert cof._leaf(torch.arange(3).as_subclass(Sub))[0] is Sub


def test_custom_namedtuple_constructor_is_not_fingerprinted():
    """The generic path rebuilds namedtuples through their constructor; a custom
    __new__ (here: clone when requires_grad) may transform the leaves, so such a
    type is never learned."""

    class R(collections.namedtuple("RBase", "x")):
        def __new__(cls, x):
            return super().__new__(cls, x.clone() if x.requires_grad else x)

    def calls(fast):
        @compiled_op()
        def f(r):
            return r[0] * 2

        with _world(fast) as world:
            x = torch.ones(3)
            r = R(x)
            for i in range(4):
                if i == 3:
                    x.requires_grad_(True)
                world.raw = (x,)
                with torch.no_grad():
                    f(r)
            return world.launches, dict(cof.STATS)

    l0, _ = calls(False)
    l1, stats = calls(True)
    assert l0 == l1 and l0[-1][1][1][0][6] == "clone"
    assert stats["hit"] == 0 and stats["learned"] == 0
    assert cof._plain_namedtuple(Rows) and not cof._plain_namedtuple(R)


def test_str_subclass_keyword_names_take_the_generic_path():
    class K(str):
        pass

    def calls(fast):
        @compiled_op()
        def f(x=0, **kw):
            return torch.zeros(1)

        with _world(fast) as world:
            for name in ("y", "y", "y", K("y"), K("y")):
                f(**{name: 1})
            return [k for k, _ in world.launches], dict(cof.STATS)

    k0, _ = calls(False)
    k1, stats = calls(True)
    assert k0 == k1
    assert stats["hit"] == 1  # the third plain call only: K names never hit
    with pytest.raises(cof._Uncacheable):
        cof.fingerprint((), {K("y"): 1})


def test_artifact_cache_counts_every_mutation_path():
    cache = dc._ArtifactCache()
    seen = [cache.generation]
    for mutate in (
        lambda c: c.__setitem__("a", 1),
        lambda c: c.update(b=2),
        lambda c: c.__ior__({"c": 3}),
        lambda c: c.setdefault("d", 4),
        lambda c: c.pop("d"),
        lambda c: c.popitem(),
        lambda c: c.__delitem__("a"),
        lambda c: c.clear(),
        lambda c: c.__init__({"e": 5}),
    ):
        mutate(cache)
        assert cache.generation > seen[-1]
        seen.append(cache.generation)
    assert dict(cache) == {"e": 5} and cache.get("e") == 5


def test_namedtuple_with_a_metaclass_is_not_fingerprinted():
    class Meta(type):
        def __call__(cls, *values):
            return super().__call__(*values)

    base = collections.namedtuple("MBase", "x")
    M = Meta("M", (base,), {})
    assert not cof._plain_namedtuple(M) and cof._plain_namedtuple(base)


def test_artifact_cache_generations_are_unique_and_increasing():
    """Generations come from one process-wide counter: concurrent mutators can
    never set a cache's count back to a value a reader saw."""
    import threading

    caches = [dc._ArtifactCache() for _ in range(4)]
    seen = []

    def worker(c):
        for i in range(500):
            c[i % 7] = i
            seen.append(c.generation)

    threads = [threading.Thread(target=worker, args=(c,)) for c in caches]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(set(seen)) == len(seen)  # each post-mutation value is fresh
    c = caches[0]
    before = c.generation
    c[0] = "x"
    assert c.generation > before


def test_non_strided_conj_neg_and_strideless_tensors_never_raise():
    """Sparse / conj / neg tensors and a subclass whose stride() raises are not
    fingerprinted; call() and learn() never raise for them."""

    class NoStride(torch.Tensor):
        def stride(self, *a):
            raise NotImplementedError

    sparse = torch.eye(3).to_sparse()
    conj = torch.ones(3, dtype=torch.complex64).conj()
    neg = torch.ones(3, dtype=torch.complex64).conj().imag  # a neg view
    nostride = torch.arange(3).as_subclass(NoStride)
    assert conj.is_conj() and neg.is_neg()
    for x in (sparse, conj, neg, nostride):
        with pytest.raises(cof._Uncacheable):
            cof.fingerprint((x,), {})

    class Stand:
        cache = {}

        def __call__(self, *a, **k):
            raise AssertionError

    cf = Stand()
    sig = co.inspect.signature(lambda x: None)
    setattr(cf, cof._ATTR, cof._State(cf, False))
    for x in (sparse, conj, neg, nostride):
        assert cof.call(cf, (x,), {}) is cof.MISS
        cof.learn(cf, sig, ((x,), {}), ((x,), {}))  # no raise
    # learn() swallows anything else too (it runs after a successful call).
    with patch.object(cof, "_learn", side_effect=RuntimeError("boom")):
        cof.learn(cf, sig, ((torch.arange(2),), {}), ((torch.arange(2),), {}))
    cof.forget(cf)
    cof.forget(cf)  # idempotent


def test_signed_zero_scalars_are_fingerprinted_apart():
    assert cof._leaf(-0.0) != cof._leaf(0.0)
    assert not cof._same(-0.0, 0.0) and cof._same(0.0, 0.0)

    def calls(fast):
        @compiled_op()
        def f(x, s):
            return x * s

        with _world(fast) as world:
            x = torch.ones(2)
            for s in (0.0, 0.0, 0.0, -0.0, -0.0, -0.0):
                world.raw = (x,)
                f(x, s)
            return world.launches, dict(cof.STATS)

    l0, _ = calls(False)
    l1, stats = calls(True)
    assert l0 == l1 and stats["learned"] == 2 and stats["hit"] == 3, stats


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
