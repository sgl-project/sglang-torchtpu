# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the direct_compile launch-input census line.

Each compiled executable logs "[direct_compile] launch inputs ..." once, at its
first execute: flat (traced inputs before prune_unused_inputs), the model / KV /
tensor-leaf counts, bound (what execute receives) and dead = flat - bound. Later
executes log nothing.

direct_compile imports torch_tpu, which CPU hosts lack. The checks run in a
child interpreter that stubs it, so no stub (or module bound to one) can leak
into other tests in this process.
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

    try:
        import torch_tpu  # noqa: F401
    except ImportError:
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

    lines = []
    empties = []
    class _Capture(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if msg.startswith("[direct_compile] empty "):
                empties.append(msg)
            if "launch inputs" in msg:
                assert record.levelno == logging.INFO, record.levelno
                lines.append(msg)
    dc.logger.addHandler(_Capture())
    dc.logger.setLevel(logging.INFO)
    # CPU tensors stand in for TPU tensors as explicit inputs.
    dc._is_tpu_tensor = lambda v: isinstance(v, torch.Tensor)

    class _KV:
        def __init__(self, n):
            self.t = [torch.zeros(2) for _ in range(n)]
        def get_state(self):
            return list(self.t)

    def artifact(label, traced, model, kv, tensors):
        a = dc._CompiledArtifact(
            executable=object(),
            model_inputs=tuple(torch.zeros(1) for _ in range(model)),
            kv_pool=_KV(kv) if kv else None,
            tensor_inputs_key_paths=tuple(
                (tree_util.SequenceKey(0), tree_util.SequenceKey(0),
                 tree_util.SequenceKey(i))
                for i in range(tensors)
            ),
            tensor_inputs_traced_shapes=tuple((3,) for _ in range(tensors)),
            output_treespec=tree_util.tree_structure(0),
            output_count=1,
            traced_input_count=traced,
        )
        a.launch_label = label
        return a

    def run(a, kv, tensors, times):
        outs = [torch.ones(1)] + [torch.zeros(2) for _ in range(kv)]
        call = ((tuple(torch.zeros(3) for _ in range(tensors)),), {})
        with mock.patch.object(dc.tpu_torch_compile, "execute", return_value=outs):
            for _ in range(times):
                a(call)

    result = {}
    # 1. Once across executes; 7 model inputs traced, 3 survive the prune.
    a = artifact("verify ('TARGET_VERIFY', 6)", 7 + 2 + 2, 3, 2, 2)
    run(a, 2, 2, 4)
    result["once"] = list(lines); lines.clear()
    result["no_empty"] = list(empties); empties.clear()
    # 2. Unknown traced count.
    run(artifact("x", None, 2, 0, 0), 0, 0, 2)
    result["unknown"] = list(lines); lines.clear()
    # 3. Each executable logs its own line.
    run(artifact("draft ('DRAFT', 5)", 4, 1, 2, 0), 2, 0, 3)
    run(artifact("verify ('TARGET_VERIFY', 12)", 5, 3, 2, 0), 2, 0, 2)
    result["two"] = list(lines); lines.clear()
    # 4. _get_artifact labels the artifact _compile returned, keeping its count.
    made = artifact("", 6, 2, 0, 0)
    fn = SimpleNamespace(
        specialization_key=lambda *a, **k: ("TARGET_VERIFY", 6),
        _spmd_safe=False, cache={}, _name="DeepseekV4ForCausalLM",
        _label_name="DeepseekV4ForCausalLM",
        _lowered_graph_store=lambda spmd: None,
        _compile=lambda *a, **k: made,
    )
    got = dc.CompiledFunction._get_artifact(fn, (), {})
    result["label"] = [got is made, got.launch_label, got.traced_input_count]
    # 5. Without name= the label falls back to the traced function (was "None").
    class Net:
        def forward(self, x):
            return x
    def helper(x):
        return x
    net = Net()
    import functools
    result["fnlabel"] = [
        dc._fn_label(net.forward, None),
        dc._fn_label(Net.forward, net),
        dc._fn_label(helper, None),
    ]
    result["fnlabel2"] = [
        dc._fn_label(helper, net),  # model prefix branch
        dc._fn_label(functools.partial(helper), None),  # partial unwrapped
        dc._fn_label(net, net),  # fn is the model: no duplicate prefix
    ]
    cf = dc.CompiledFunction(helper, specialization_key=lambda *a, **k: 0)
    result["init"] = [cf._name, cf._label_name]
    # 6. Zero-element inputs and outputs: named once per executable.
    class _Experts:
        pass
    owner = _Experts()
    e = artifact("verify ('TARGET_VERIFY', 8)", 6, 3, 2, 2)
    e.model_inputs = (
        torch.empty(0, dtype=torch.uint8),
        torch.zeros(1),
        torch.empty(0, dtype=torch.bfloat16),
    )
    e.model_input_sources = (
        ("module", "layers.3.mlp.experts.w13_weight"),
        ("module", "layers.3.norm.weight"),
        ("attr", owner, "wo_a_bf16"),
    )
    e.kv_pool.t[1] = torch.empty(0, dtype=torch.float32)
    outs = [torch.empty(0, dtype=torch.float32), torch.zeros(2), torch.empty(0)]
    e.tensor_inputs_traced_shapes = ((3,), (0,))
    call = ((tuple([torch.zeros(3), torch.empty(0, dtype=torch.int32)]),), {})
    with mock.patch.object(dc.tpu_torch_compile, "execute", return_value=outs):
        for _ in range(3):
            e(call)
    result["empty"] = list(empties); empties.clear(); lines.clear()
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


class TestLaunchCensus(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.result = _run_child()

    def test_logged_once_across_executes_with_counts(self):
        lines = self.result["once"]
        self.assertEqual(len(lines), 1, lines)
        self.assertIn(
            "graph=verify ('TARGET_VERIFY', 6) flat=11 model=3 kv=2 tensors=2 "
            "bound=7 dead=4",
            lines[0],
        )

    def test_no_empty_line_without_zero_element_tensors(self):
        self.assertEqual(self.result["no_empty"], [])

    def test_empty_inputs_and_outputs_named_once(self):
        lines = self.result["empty"]
        self.assertEqual(len(lines), 2, lines)
        inputs, outputs = lines
        self.assertIn("empty inputs graph=verify ('TARGET_VERIFY', 8)", inputs)
        self.assertIn("count=4/7", inputs)
        self.assertIn("'int32': 1", inputs)
        self.assertIn("'leaf:[0][0][1]'", inputs)
        self.assertIn("'uint8': 1", inputs)
        self.assertIn("'bfloat16': 1", inputs)
        self.assertIn("'float32': 1", inputs)
        self.assertIn(
            "['model:layers.3.mlp.experts.w13_weight', "
            "'attr:_Experts.wo_a_bf16', 'kv[1]', 'leaf:[0][0][1]']",
            inputs,
        )
        self.assertIn("empty outputs graph=verify ('TARGET_VERIFY', 8)", outputs)
        self.assertIn("count=2/3 dtypes={'float32': 2} first=['#0', '#2']", outputs)

    def test_unknown_traced_count(self):
        lines = self.result["unknown"]
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("flat=unknown", lines[0])
        self.assertIn("bound=2 dead=unknown", lines[0])

    def test_each_executable_logs_its_own_line(self):
        lines = self.result["two"]
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("graph=draft ('DRAFT', 5) flat=4 model=1 kv=2", lines[0])
        self.assertIn("bound=3 dead=1", lines[0])
        self.assertIn("bound=5 dead=0", lines[1])

    def test_get_artifact_labels_and_keeps_traced_count(self):
        same, label, traced = self.result["label"]
        self.assertTrue(same)
        self.assertEqual(label, "DeepseekV4ForCausalLM ('TARGET_VERIFY', 6)")
        self.assertEqual(traced, 6)

    def test_label_without_name_uses_the_function(self):
        bound, with_model, plain = self.result["fnlabel"]
        self.assertTrue(bound.endswith("Net.forward"), bound)
        self.assertTrue(with_model.endswith("Net.forward"), with_model)
        self.assertNotIn("None", bound + with_model + plain)
        self.assertTrue(plain.endswith("helper"), plain)

    def test_label_model_prefix_partial_and_init(self):
        prefixed, partial, module = self.result["fnlabel2"]
        self.assertEqual(prefixed, "Net.helper")
        self.assertEqual(partial, "helper")
        self.assertEqual(module, "Net")
        name, label = self.result["init"]
        self.assertIsNone(name)  # graph identity / store keys still see no name
        self.assertEqual(label, "helper")


if __name__ == "__main__":
    unittest.main()
