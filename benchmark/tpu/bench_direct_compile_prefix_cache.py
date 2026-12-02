# SPDX-License-Identifier: Apache-2.0
"""CPU microbench for SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE: microseconds per
direct_compile launch from `_CompiledArtifact.__call__` entry to the runner
receiving its input tuple, flag off vs on, at the DSV4.1 c4 verify arity (1222
model inputs, 55 KV, 32 per-call leaves) and draft arity (135, 3, 27).

The real __call__ runs with every check it does today (leaf type and shape
checks included); the stub runner raises right after it receives the inputs,
so the KV handback and output handling are not timed. torch_tpu is stubbed
(CPU host); the pool's get_state is the same in both arms. CPU stand-ins only:
the TPU host's speed differs. Timing only, no assertions.

    PYTHONPATH=$PWD:$PWD/python python benchmark/tpu/bench_direct_compile_prefix_cache.py
"""

import importlib.abc
import importlib.machinery
import statistics
import sys
import time
from types import SimpleNamespace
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

import torch  # noqa: E402
from jax import tree_util  # noqa: E402

from sglang_tpu.compilation import direct_compile as dc  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402

# Same semantics as today's check (a tensor on the expected device type), CPU here.
dc._is_tpu_tensor = lambda v: isinstance(v, torch.Tensor) and v.device.type == "cpu"


class _Loaded:
    pass


class _Launched(Exception):
    pass


def _runner(inputs):
    raise _Launched


dc.tpu_torch_compile.LoadedExecutableWithMetadata = _Loaded
dc.tpu_torch_compile.make_compiled_runner = lambda *args: _runner


class _Pool:
    def __init__(self, n):
        self.buffers = [torch.empty(1) for _ in range(n)]

    def get_state(self):
        return list(self.buffers)

    def set_state(self, state):
        self.buffers = list(state)


def _case(model, kv, leaves):
    """Leaves spread like the verify's: forward_batch attributes, a nested
    spec-info attribute, and keyword dict entries (depth 2-4)."""
    spec = SimpleNamespace()
    batch = SimpleNamespace(spec_info=spec)
    extra = {}
    paths, shapes = [], []
    for i in range(leaves):
        kind = i % 3
        if kind == 0:
            setattr(batch, f"f{i}", torch.empty(6))
            path = (
                tree_util.SequenceKey(0),
                tree_util.SequenceKey(0),
                tree_util.GetAttrKey(f"f{i}"),
            )
        elif kind == 1:
            setattr(spec, f"s{i}", torch.empty(6))
            path = (
                tree_util.SequenceKey(0),
                tree_util.SequenceKey(0),
                tree_util.GetAttrKey("spec_info"),
                tree_util.GetAttrKey(f"s{i}"),
            )
        else:
            extra[f"k{i}"] = torch.empty(6)
            path = (tree_util.SequenceKey(1), tree_util.DictKey(f"k{i}"))
        paths.append(path)
        shapes.append((6,))
    call = ((batch,), extra)
    return (
        tuple(torch.empty(1) for _ in range(model)),
        _Pool(kv),
        tuple(paths),
        tuple(shapes),
        call,
    )


def _artifact(case, flag):
    model_inputs, pool, paths, shapes, _ = case
    with (
        tpu_envs.SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE.override(flag),
        tpu_envs.SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER.override(True),
        tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_SWAP.override(False),
    ):
        return dc._CompiledArtifact(
            executable=_Loaded(),
            model_inputs=model_inputs,
            kv_pool=pool,
            tensor_inputs_key_paths=paths,
            tensor_inputs_traced_shapes=shapes,
            output_treespec=tree_util.tree_structure(0),
            output_count=1,
            rebind_kv=False,
        )


def _bench(artifact, call, n=3000, reps=7):
    def once():
        try:
            artifact(call)
        except _Launched:
            pass

    for _ in range(300):
        once()
    times = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        for _ in range(n):
            once()
        times.append((time.perf_counter_ns() - start) / n / 1e3)
    return statistics.median(times), min(times)


def main():
    dc.logger.disabled = True
    for name, arity in (("verify", (1222, 55, 32)), ("draft", (135, 3, 27))):
        case = _case(*arity)
        call = case[4]
        rows = {}
        # Alternate the arms to spread drift across both.
        for flag in (False, True, False, True):
            median, best = _bench(_artifact(case, flag), call)
            rows.setdefault(flag, []).append((median, best))
        off = statistics.median(m for m, _ in rows[False])
        on = statistics.median(m for m, _ in rows[True])
        print(
            f"{name} (model={arity[0]} kv={arity[1]} leaves={arity[2]}): "
            f"off {off:6.1f} us  on {on:6.1f} us  saved {off - on:5.1f} us "
            f"(x{off / on:.2f}); best off/on "
            f"{min(b for _, b in rows[False]):.1f}/{min(b for _, b in rows[True]):.1f}"
        )


if __name__ == "__main__":
    main()
