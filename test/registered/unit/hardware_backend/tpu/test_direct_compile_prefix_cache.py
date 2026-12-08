# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE (direct_compile launch plan).

Two artifacts of one CompiledFunction share a model and a KV pool: one with the flag
off, one with it on. Every step calls both through CompiledFunction's public call
with the same arguments and compares the input sequences the executable receives,
element by element (`is`), through the pre-bound runner and through execute:
- KV pool tensors replaced between calls (the handback swap) are picked up;
- a parameter rebind followed by refresh_model_inputs, and release then refresh,
  invalidate the cached plan;
- an in-place `.data` swap (the placeholder -> real weight path) needs no
  invalidation;
- a bad leaf raises the same error with the flag on.
Off logs nothing; on logs one engagement line per executable and outcome.

direct_compile imports torch_tpu, which CPU hosts lack. The checks run in a child
interpreter that stubs it, so no stub can leak into other tests in this process.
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

    # Always the stub, also on a TPU host: the checks replace torch_tpu's launch API.
    sys.meta_path.insert(0, _StubFinder())
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.modules["zstandard"] = mock.MagicMock(name="zstandard")

    import torch
    import torch._dynamo
    from torch import nn

    # The real torch_tpu registers the "tpu" torch.compile backend; the stub does not.
    # On a TPU host sglang still selects the TPU platform and names that backend in
    # import-time @torch.compile decorators (disabled on TPU, but looked up anyway),
    # so register a placeholder for those lookups.
    if "tpu" not in torch._dynamo.list_backends(exclude_tags=()):
        torch._dynamo.register_backend(name="tpu")(lambda gm, example_inputs: gm.forward)

    from jax import tree_util
    from sglang_tpu.compilation import direct_compile as dc
    from sglang_tpu.envs import envs as tpu_envs

    lines = []
    class _Capture(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "site=direct_prefix_cache" in msg:
                lines.append(msg)
    dc.logger.addHandler(_Capture())
    dc.logger.setLevel(logging.INFO)
    dc._is_tpu_tensor = lambda v: isinstance(v, torch.Tensor)

    class Loaded:  # stands in for tpu_torch_compile.LoadedExecutableWithMetadata
        pass
    ttc = dc.tpu_torch_compile
    ttc.LoadedExecutableWithMetadata = Loaded

    seen = []  # (arm, container type, list of inputs) per launch
    def make_runner(executable, shapes, reconstruct, rng):
        def runner(inputs):
            seen.append((executable.arm, type(inputs).__name__, list(inputs)))
            return outputs_for(inputs)
        return runner
    ttc.make_compiled_runner = make_runner

    def execute(executable, inputs):
        seen.append((executable.arm, type(inputs).__name__, list(inputs)))
        return outputs_for(inputs)

    class _Pool:
        def __init__(self, n):
            self.buffers = [torch.full((4,), float(i)) for i in range(n)]
        def get_state(self):
            return list(self.buffers)
        def set_state(self, state):
            self.buffers = list(state)

    model = nn.Module()
    model.lin = nn.Linear(4, 4, bias=False)
    model.register_buffer("scale", torch.ones(4))
    helper = SimpleNamespace(table=torch.zeros(3))
    rank = torch.tensor([0], dtype=torch.int32)
    pool = _Pool(3)

    def outputs_for(inputs):
        return [torch.ones(1)] + [torch.zeros(4) for _ in pool.buffers]

    # Leaves: a positional nested attribute and a keyword dict entry.
    batch_cls = type("Batch", (), {})
    PATHS = (
        (tree_util.SequenceKey(0), tree_util.SequenceKey(0), tree_util.GetAttrKey("ids")),
        (tree_util.SequenceKey(1), tree_util.DictKey("extra"), tree_util.DictKey("pos")),
    )
    SHAPES = ((6,), (2, 3))

    def make_call(bad=False):
        batch = batch_cls()
        batch.ids = torch.zeros(7 if bad else 6)
        return (batch,), {"extra": {"pos": torch.zeros(2, 3)}}

    def artifact(arm, flag, fast, rng=False):
        exe = Loaded()
        exe.arm = arm
        with tpu_envs.SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE.override(flag), \
             tpu_envs.SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER.override(fast), \
             tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_SWAP.override(False):
            a = dc._CompiledArtifact(
                executable=exe,
                model_inputs=(model.lin.weight, model.scale, helper.table, rank),
                kv_pool=pool,
                tensor_inputs_key_paths=PATHS,
                tensor_inputs_traced_shapes=SHAPES,
                output_treespec=tree_util.tree_structure(0),
                output_count=1,
                model_input_sources=(
                    ("module", "lin.weight"), ("module", "scale"),
                    ("attr", helper, "table"), ("keep",),
                ),
                rebind_kv=False,
            )
        a.launch_label = arm
        if rng:
            a.rng_device = torch.device("cpu")
        return a

    fn = dc.CompiledFunction.__new__(dc.CompiledFunction)
    fn._model = model
    fn._kv_pool = pool
    current = {"key": None}
    fn.specialization_key = lambda *args, **kwargs: current["key"]
    fn.cache = {}

    def call_arm(key, call):
        current["key"] = key
        args, kwargs = call
        with mock.patch.object(ttc, "execute", new=execute):
            return fn(*args, **kwargs)

    result = {"steps": [], "errors": {}}

    def step(label, off_key, on_key):
        call = make_call()
        seen.clear()
        call_arm(off_key, call)
        call_arm(on_key, call)
        (arm_a, type_a, got_a), (arm_b, type_b, got_b) = seen
        result["steps"].append({
            "label": label,
            "arms": [arm_a, arm_b],
            "types": [type_a, type_b],
            "len": [len(got_a), len(got_b)],
            "same": len(got_a) == len(got_b) and all(x is y for x, y in zip(got_a, got_b)),
            "weight_is_model": got_b[0] is model.lin.weight,
            "kv_is_pool": all(x is y for x, y in zip(got_b[4:7], pool.buffers)),
            "leaves_are_call": got_b[7] is call[0][0].ids and got_b[8] is call[1]["extra"]["pos"],
        })

    for fast in (True, False):
        tag = "runner" if fast else "execute"
        off, on = f"off-{tag}", f"on-{tag}"
        fn.cache[off] = artifact(off, False, fast)
        fn.cache[on] = artifact(on, True, fast)
        step(f"{tag}:first", off, on)
        plan0 = fn.cache[on].launch_plan
        step(f"{tag}:second", off, on)
        result[f"{tag}_plan_reused"] = fn.cache[on].launch_plan is plan0
        # The handback swap installs new pool tensors: re-read every call.
        pool.buffers[1] = torch.full((4,), 9.0)
        pool.set_state([*pool.buffers[:2], torch.full((4,), 8.0)])
        step(f"{tag}:kv_swapped", off, on)
        # Rebind a parameter and a buffer, then refresh: the plan follows.
        model.lin.weight = nn.Parameter(torch.full((4, 4), 2.0))
        model.scale = torch.full((4,), 3.0)
        result[f"{tag}_refreshed"] = fn.refresh_model_inputs()
        step(f"{tag}:refreshed", off, on)
        # The plan holds only leaf paths and shapes, so a refresh keeps it while
        # the launch (checked by step) still takes the new model inputs.
        result[f"{tag}_plan_rebuilt"] = fn.cache[on].launch_plan is plan0 and not any(
            isinstance(x, torch.Tensor) for x in fn.cache[on].launch_plan[:2]
        )
        # Release after a launch: no plan may keep the released weight alive.
        import gc, weakref
        old_weight = weakref.ref(model.lin.weight)
        fn.release_model_inputs()
        model.lin.weight = nn.Parameter(torch.full((4, 4), 4.0))
        seen.clear()  # the recorded launches hold the old inputs too
        gc.collect()
        result[f"{tag}_release_frees_weight"] = old_weight() is None
        fn.refresh_model_inputs()
        step(f"{tag}:released_refreshed_0", off, on)
        # Release, rebuild the parameters, refresh.
        fn.release_model_inputs()
        model.lin.weight = nn.Parameter(torch.full((4, 4), 5.0))
        helper.table = torch.ones(3)
        fn.refresh_model_inputs()
        step(f"{tag}:released_refreshed", off, on)
        # Placeholder -> real weights in place: same Parameter object, new data.
        model.lin.weight.data = torch.full((4, 4), 7.0)
        step(f"{tag}:data_swap", off, on)
        # A bad leaf: the same error with the flag on.
        errs = []
        for key in (off, on):
            try:
                call_arm(key, make_call(bad=True))
                errs.append(None)
            except Exception as exc:
                errs.append(f"{type(exc).__name__}: {exc}")
        result["errors"][tag] = errs
        del fn.cache[off], fn.cache[on]

    # Engagement lines so far: one per on-artifact.
    result["lines"] = list(lines)
    lines.clear()

    # RNG-updating graphs keep the list path and say why.
    a = artifact("rng", True, True, rng=True)
    gen = mock.MagicMock()
    rng_out = outputs_for(()) + [torch.zeros(1)]
    with mock.patch.object(torch, "tpu", mock.MagicMock(default_generators=[gen]), create=True), \
         mock.patch.object(ttc, "execute", return_value=rng_out) as rng_execute:
        a(make_call())
        a(make_call())
    result["rng"] = [rng_execute.call_count, type(rng_execute.call_args[0][1]).__name__, list(lines)]
    lines.clear()

    # A launch while the model inputs are released: list path, said once.
    a = artifact("released", True, True)
    fn.cache = {"released": a}
    fn.release_model_inputs()
    seen.clear()
    call_arm("released", make_call())
    call_arm("released", make_call())
    result["released"] = [seen[0][1], list(lines)]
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


class TestDirectPrefixCache(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.result = _run_child()

    def test_flag_on_passes_the_identical_input_sequence(self):
        steps = self.result["steps"]
        self.assertEqual(len(steps), 14)
        for s in steps:
            with self.subTest(step=s["label"]):
                self.assertTrue(s["same"], s)
                self.assertEqual(s["len"], [9, 9])  # 4 model + 3 KV + 2 leaves
                self.assertTrue(s["leaves_are_call"])
                self.assertTrue(s["kv_is_pool"])
                self.assertTrue(s["weight_is_model"])

    def test_argument_form_per_launch_path_is_unchanged(self):
        for s in self.result["steps"]:
            want = "tuple" if s["label"].startswith("runner") else "list"
            self.assertEqual(s["types"], [want, want], s["label"])

    def test_plan_reused_then_invalidated_by_refresh(self):
        for tag in ("runner", "execute"):
            self.assertTrue(self.result[f"{tag}_plan_reused"])
            self.assertTrue(self.result[f"{tag}_plan_rebuilt"])
            # The plan must never pin released model inputs.
            self.assertTrue(self.result[f"{tag}_release_frees_weight"])
        # Each tag rebinds the weight and the scale buffer, seen by both artifacts.
        self.assertEqual(self.result["runner_refreshed"], 4)
        self.assertEqual(self.result["execute_refreshed"], 4)

    def test_bad_leaf_raises_the_same_error(self):
        for tag, (off, on) in self.result["errors"].items():
            self.assertIsNotNone(off, tag)
            self.assertIn("changed shape at runtime", off)
            self.assertEqual(off, on, tag)

    def test_one_engagement_line_per_on_executable(self):
        lines = self.result["lines"]
        self.assertEqual(len(lines), 2, lines)
        for line, arm in zip(lines, ("on-runner", "on-execute")):
            self.assertIn("[dsv41] site=direct_prefix_cache used=True", line)
            self.assertIn("inputs=4/9", line)
            self.assertIn(f"graph={arm}", line)
        self.assertFalse(any("graph=off" in line for line in lines))

    def test_rng_graphs_keep_the_list_path(self):
        calls, arg_type, lines = self.result["rng"]
        self.assertEqual((calls, arg_type), (2, "list"))
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("used=False why=rng_graph inputs=4/9", lines[0])

    def test_released_inputs_keep_the_list_path(self):
        arg_type, lines = self.result["released"]
        self.assertEqual(arg_type, "tuple")  # the runner's form; built from the list
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("used=False why=model_inputs_released", lines[0])


if __name__ == "__main__":
    unittest.main()
