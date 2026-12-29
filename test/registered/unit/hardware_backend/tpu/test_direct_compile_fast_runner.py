# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER (direct_compile launch dispatch).

Off, every launch goes through tpu_torch_compile.execute. On, a LoadedExecutableWithMetadata
launches through one pre-bound runner per executable (built at the first launch, rebuilt
only if the executable changes); any other executable, and RNG-updating graphs, keep
execute. One engagement line per process and outcome.

direct_compile imports torch_tpu, which CPU hosts lack. The checks run in a child
interpreter that stubs it, so no stub can leak into other tests in this process. The
bitwise identity against execute on a real TPU is TestFastRunner in test_direct_compile.py.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

import json
import os
import subprocess
import sys
import textwrap
import unittest

from sglang.test.test_utils import CustomTestCase

_CHILD = textwrap.dedent(
    r"""
    import importlib.abc, importlib.machinery, json, logging, sys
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

    # Always the stub, also on a TPU host: the checks replace torch_tpu's launch API.
    sys.meta_path.insert(0, _StubFinder())
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.modules["zstandard"] = mock.MagicMock(name="zstandard")

    import torch
    if "tpu" not in torch._dynamo.list_backends():
        torch._dynamo.register_backend(name="tpu")(lambda gm, ex: gm.forward)
    from jax import tree_util
    from sglang_tpu.compilation import direct_compile as dc
    from sglang_tpu.envs import envs as tpu_envs

    lines = []
    class _Capture(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "site=fast_runner" in msg:
                lines.append(msg)
    dc.logger.addHandler(_Capture())
    dc.logger.setLevel(logging.INFO)
    dc._is_tpu_tensor = lambda v: isinstance(v, torch.Tensor)

    class Loaded:  # stands in for tpu_torch_compile.LoadedExecutableWithMetadata
        pass
    ttc = dc.tpu_torch_compile
    ttc.LoadedExecutableWithMetadata = Loaded

    OUTS = [torch.ones(1)]
    built = []
    def make_runner(executable, shapes, reconstruct, rng):
        calls = []
        def runner(inputs):
            calls.append(len(inputs))
            return list(OUTS)
        runner.calls = calls
        built.append((executable, tuple(shapes), reconstruct, rng, runner))
        return runner
    ttc.make_compiled_runner = make_runner

    def artifact(executable, fast):
        with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER.override(fast):
            return dc._CompiledArtifact(
                executable=executable,
                model_inputs=(torch.zeros(1), torch.zeros(1)),
                kv_pool=None,
                tensor_inputs_key_paths=((tree_util.SequenceKey(0), tree_util.SequenceKey(0)),),
                tensor_inputs_traced_shapes=((3,),),
                output_treespec=tree_util.tree_structure(0),
                output_count=1,
            )

    def run(a, times):
        call = ((torch.zeros(3),), {})
        with mock.patch.object(ttc, "execute", return_value=list(OUTS)) as execute:
            got = [a(call) for _ in range(times)]
        return execute.call_count, [float(g) for g in got]

    result = {}
    # 1. Off: execute every launch, no runner built.
    a = artifact(Loaded(), False)
    result["off"] = list(run(a, 3)) + [len(built), list(lines)]
    lines.clear(); built.clear()
    # 2. On: one runner per executable, every launch through it, with all inputs.
    exe = Loaded()
    a = artifact(exe, True)
    n_exec, outs = run(a, 4)
    b = built[0]
    result["on"] = [n_exec, outs, len(built), b[0] is exe, list(b[1]), b[2], b[3],
                    list(b[4].calls), list(lines)]
    lines.clear(); built.clear()
    # 3. On, but not a LoadedExecutableWithMetadata: execute, used=False once.
    a = artifact(object(), True)
    result["fallback"] = list(run(a, 2)) + [len(built), list(lines)]
    a2 = artifact(object(), True)
    run(a2, 1)
    result["fallback_lines_after_second"] = len(lines)
    lines.clear(); built.clear()
    # 4. Late resolution: the executable changes (async / shared compile); the runner follows.
    a = artifact(None, True)
    a.executable = Loaded()
    run(a, 1)
    first = built[-1][0]
    a.executable = Loaded()
    run(a, 2)
    result["late"] = [len(built), built[-1][0] is a.executable, first is not a.executable]
    built.clear()
    # 5. RNG-updating graphs keep execute.
    a = artifact(Loaded(), True)
    a.rng_device = torch.device("cpu")
    gen = mock.MagicMock()
    with mock.patch.object(torch, "tpu", mock.MagicMock(default_generators=[gen]), create=True), \
         mock.patch.object(ttc, "execute", return_value=list(OUTS) + [torch.zeros(1)]) as execute:
        a(((torch.zeros(3),), {}))
    result["rng"] = [execute.call_count, len(built)]
    # 6. The bound-leaves entry (SGLANG_TPU_DSV41_LEAN_VERIFY): the runner gets the
    # same inputs as from the call, prefix cache on and off, and a mutated input
    # is written back into the given leaf.
    seen = []
    def recording_runner(executable, shapes, reconstruct, rng):
        def runner(inputs):
            seen.append(inputs)
            return [torch.ones(1), torch.full((3,), 7.0)]
        return runner
    ttc.make_compiled_runner = recording_runner
    path = (tree_util.SequenceKey(0), tree_util.SequenceKey(0))
    model = (torch.zeros(1), torch.zeros(1))
    leaves_result = []
    for prefix in (True, False):
        with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER.override(True):
            a = dc._CompiledArtifact(
                executable=Loaded(),
                model_inputs=model,
                kv_pool=None,
                tensor_inputs_key_paths=(path,),
                tensor_inputs_traced_shapes=((3,),),
                output_treespec=tree_util.tree_structure(0),
                output_count=1,
                mutated_input_paths=(path,),
                use_prefix_cache=prefix,
            )
        leaf, given = torch.zeros(3), torch.zeros(3)
        a(((leaf,), {}))
        via_call = seen[-1]
        out = a(None, leaves=[given])
        via_leaves = seen[-1]
        leaves_result.append([
            len(via_call), len(via_leaves),
            via_call[0] is model[0] and via_leaves[0] is model[0],
            via_call[2] is leaf, via_leaves[2] is given,
            float(leaf.sum()), float(given.sum()), float(out),
        ])
    result["leaves"] = leaves_result
    print("RESULT " + json.dumps(result))
    """
)


def _run_child():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p and os.path.isdir(p))
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        timeout=600,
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


class TestFastRunnerDispatch(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.result = _run_child()

    def test_off_uses_execute_and_builds_nothing(self):
        n_exec, outs, built, lines = self.result["off"]
        self.assertEqual((n_exec, built, lines), (3, 0, []))
        self.assertEqual(outs, [1.0, 1.0, 1.0])

    def test_on_launches_through_one_prebound_runner(self):
        n_exec, outs, built, same, shapes, reconstruct, rng, calls, lines = self.result[
            "on"
        ]
        self.assertEqual(n_exec, 0)
        self.assertEqual(outs, [1.0] * 4)
        self.assertEqual(built, 1)
        self.assertTrue(same)
        self.assertEqual((shapes, reconstruct, rng), ([], None, False))
        self.assertEqual(calls, [3] * 4)  # 2 model inputs + 1 tensor leaf, every launch
        self.assertEqual(len(lines), 1)
        self.assertIn("site=fast_runner executable=Loaded used=True", lines[0])

    def test_other_executables_fall_back_to_execute(self):
        n_exec, outs, built, lines = self.result["fallback"]
        self.assertEqual((n_exec, built), (2, 0))
        self.assertEqual(len(lines), 1)
        self.assertIn("used=False", lines[0])
        self.assertEqual(self.result["fallback_lines_after_second"], 1)

    def test_runner_follows_a_late_resolved_executable(self):
        built, current, changed = self.result["late"]
        self.assertEqual(built, 2)
        self.assertTrue(current)
        self.assertTrue(changed)

    def test_rng_graphs_keep_execute(self):
        self.assertEqual(self.result["rng"], [1, 0])

    def test_bound_leaves_launch_the_inputs_the_call_binds(self):
        """SGLANG_TPU_DSV41_LEAN_VERIFY's entry: leaves bound by the caller take the
        place of the call's walk (prefix cache on, then off), and a mutated input
        is copied back into the given leaf, not looked up in a call."""
        self.assertEqual(
            self.result["leaves"], [[3, 3, True, True, True, 21.0, 21.0, 1.0]] * 2
        )


if __name__ == "__main__":
    unittest.main()
