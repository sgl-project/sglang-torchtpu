# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST (launch input assembly).

- ``lift_bases`` returns ``lift_views``'s bases (the same objects, in order) on
  randomized field values: 1-D base views (contiguous or strided), 2-D base views,
  plain tensors, None, dicts, NamedTuples, carried-whole objects, shared bases.
- The launch's tensor inputs through ``_shared_prefix_program`` are the per-leaf
  getters' (``is``, in order) on randomized nested calls; a missing, reshaped or
  non-tensor leaf fails both.

direct_compile imports torch_tpu, which CPU hosts lack: those checks run in a child
interpreter that stubs it (as test_direct_compile_prefix_cache does).
"""

import json
import os
import random
import subprocess
import sys
import textwrap
from typing import NamedTuple

import pytest
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)


class _Pair(NamedTuple):
    a: object
    b: object


class _Whole:
    carried_whole = True

    def __init__(self, t):
        self.t = t


def _random_value(rng, bases):
    kind = rng.randrange(9)
    if kind == 0:
        return None
    base = rng.choice(bases)
    if kind == 1:
        return torch.zeros(rng.randrange(1, 4))
    if kind in (2, 3):
        # A contiguous view of a 1-D base (lifted).
        start = rng.randrange(0, 8)
        n = rng.randrange(1, 8)
        view = base[start : start + n]
        return view.view(1, n) if kind == 3 else view
    if kind == 4:
        # Strided: not contiguous, kept.
        return base[rng.randrange(0, 4) :: 2]
    if kind == 5:
        # A view of a 2-D base: kept.
        return torch.zeros(4, 4)[1]
    if kind == 6:
        return {r: _Pair(_random_value(rng, bases), None) for r in (4, 16)}
    if kind == 7:
        return (_random_value(rng, bases), _random_value(rng, bases))
    return _Whole(base[0:2])


def test_lift_bases_matches_lift_views_on_random_values():
    from sglang_tpu.models.deepseek_v41.metadata_pack import lift_bases, lift_views

    rng = random.Random(0)
    lifted_some = 0
    for _ in range(400):
        bases = [torch.arange(32, dtype=torch.int32) for _ in range(3)]
        values = [_random_value(rng, bases) for _ in range(rng.randrange(1, 18))]
        want = lift_views(values)[1]
        got = lift_bases(values)
        assert len(got) == len(want)
        assert all(a is b for a, b in zip(got, want))
        lifted_some += bool(want)
    assert lifted_some > 100


_CHILD = textwrap.dedent(
    r"""
    import importlib.abc, importlib.machinery, json, random, sys
    from unittest import mock

    class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "torch_tpu" or fullname.startswith("torch_tpu."):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None
        def create_module(self, spec):
            module = mock.MagicMock(name=spec.name)
            module.__path__ = []
            module.__spec__ = spec
            return module
        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _StubFinder())
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.modules["zstandard"] = mock.MagicMock(name="zstandard")

    import torch
    from jax import tree_util

    # The stubbed torch_tpu makes sglang pick the "tpu" compile backend at import;
    # a CPU host has none, and nothing here compiles.
    if "tpu" not in torch._dynamo.list_backends(exclude_tags=()):
        torch._dynamo.register_backend(name="tpu")(lambda gm, example_inputs: gm)
    from sglang.test.test_utils import maybe_stub_sgl_kernel
    maybe_stub_sgl_kernel()
    from sglang_tpu.compilation import direct_compile as dc

    dc._is_tpu_tensor = lambda v: isinstance(v, torch.Tensor)
    Art = dc._CompiledArtifact
    result = {"random": [], "fail": []}

    def tensor_paths(call):
        return [
            (p, tuple(v.shape))
            for p, v in tree_util.tree_flatten_with_path(call)[0]
            if isinstance(v, torch.Tensor)
        ]

    def both(call, leaves):
        paths = tuple(p for p, _ in leaves)
        shapes = tuple(s for _, s in leaves)
        planned = tuple(zip(map(dc._leaf_getter, paths), shapes))
        program = dc._shared_prefix_program(paths) + (shapes,)
        return Art._planned_tensor_inputs(call, planned), Art._shared_tensor_inputs(
            call, program
        ), program

    def same(a, b):
        if a is None or b is None:
            return a is None and b is None
        return len(a) == len(b) and all(x is y for x, y in zip(a, b))

    # Randomized nested calls: tuples, lists, dicts, objects (GetAttr), shared
    # prefixes; then a missing, a reshaped and a non-tensor leaf.
    class Node:
        pass
    tree_util.register_pytree_with_keys(
        Node,
        lambda n: (tuple((tree_util.GetAttrKey(k), v) for k, v in sorted(vars(n).items())), tuple(sorted(vars(n)))),
        lambda aux, ch: _node(dict(zip(aux, ch))),
    )
    def _node(d):
        n = Node()
        for k, v in d.items():
            setattr(n, k, v)
        return n
    rng = random.Random(0)
    def rand(depth):
        k = rng.randrange(5 if depth < 4 else 1)
        if k == 0:
            return torch.zeros(rng.randrange(1, 4), rng.randrange(1, 3))
        if k == 1:
            return tuple(rand(depth + 1) for _ in range(rng.randrange(1, 4)))
        if k == 2:
            return [rand(depth + 1) for _ in range(rng.randrange(1, 4))]
        if k == 3:
            keys = rng.choice((["a", "b", "c"], [0, 1, 2]))
            return {rng.choice(keys): rand(depth + 1) for _ in range(3)}
        return _node({f"f{i}": rand(depth + 1) for i in range(rng.randrange(1, 4))})
    for i in range(300):
        call = ((rand(0), rand(0)), {"kw": rand(0)})
        leaves = tensor_paths(call)
        if not leaves:
            continue
        plain, fast, program = both(call, leaves)
        result["random"].append(dict(same=same(plain, fast) and plain is not None,
                                     steps=len(program[0]),
                                     getter_steps=sum(len(p) for p, _ in leaves)))
        # Break one leaf: both fail.
        path, shape = leaves[rng.randrange(len(leaves))]
        parent = dc._get_path(call, path[:-1])
        key = path[-1]
        for how in ("shape", "type", "missing"):
            if how == "missing" and not isinstance(parent, (dict, Node)):
                continue
            if isinstance(parent, tuple):
                continue
            old = dc._get_path(call, path)
            new = (torch.zeros(*shape, 2) if how == "shape" else 3)
            if isinstance(parent, Node):
                if how == "missing":
                    delattr(parent, key.name)
                else:
                    setattr(parent, key.name, new)
            else:
                idx = key.idx if isinstance(key, tree_util.SequenceKey) else key.key
                if how == "missing":
                    del parent[idx]
                else:
                    parent[idx] = new
            plain, fast, _ = both(call, leaves)
            result["fail"].append(dict(how=how, plain_none=plain is None,
                                       fast_none=fast is None))
            if isinstance(parent, Node):
                setattr(parent, key.name, old)
            else:
                idx = key.idx if isinstance(key, tree_util.SequenceKey) else key.key
                parent[idx] = old
    print("RESULT " + json.dumps(result))
    """
)


def _run_child():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p and os.path.isdir(p))
    env["HARNESS_DIR"] = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    for line in proc.stdout.splitlines():
        if proc.returncode == 0 and line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise AssertionError(
        f"child failed rc={proc.returncode}\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    )


_RESULT: dict = {}


def _child_result():
    if not _RESULT:
        _RESULT.update(_run_child())
    return _RESULT


def test_shared_prefix_launch_inputs_match_on_random_calls():
    result = _child_result()
    assert len(result["random"]) > 200
    assert all(r["same"] for r in result["random"])
    assert result["fail"] and all(
        r["plain_none"] and r["fast_none"] for r in result["fail"]
    ), [r for r in result["fail"] if not (r["plain_none"] and r["fast_none"])][:3]
    assert {r["how"] for r in result["fail"]} == {"shape", "type", "missing"}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
