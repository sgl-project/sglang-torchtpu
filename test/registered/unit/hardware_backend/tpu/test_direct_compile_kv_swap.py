# SPDX-License-Identifier: Apache-2.0
"""CPU check of SGLANG_TPU_DIRECT_COMPILE_KV_SWAP through _CompiledArtifact's public
call: KV outputs reach the pool by reference swap for tensors only the pool
holds (the real caller's reference structure, not a unit fake), copy_ for an
outside holder, and the pool values equal the copy_ path's after several
steps. Runs in a child interpreter that stubs torch_tpu (see the launch-census
test for why).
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
    from sglang_tpu.envs import envs as tpu_envs

    dc._is_tpu_tensor = lambda v: isinstance(v, torch.Tensor)

    class _Pool:
        supports_kv_swap = True

        def __init__(self, n):
            self.buffers = [torch.full((4,), float(i)) for i in range(n)]
            self.sets = 0
        def get_state(self):
            return list(self.buffers)
        def set_state(self, state):
            self.sets += 1
            self.buffers = list(state)

    def artifact(pool, swap):
        with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_SWAP.override(swap):
            return dc._CompiledArtifact(
                executable=object(),
                model_inputs=(torch.zeros(1),),
                kv_pool=pool,
                tensor_inputs_key_paths=((tree_util.SequenceKey(0), tree_util.SequenceKey(0)),),
                tensor_inputs_traced_shapes=((3,),),
                output_treespec=tree_util.tree_structure(0),
                output_count=1,
            )

    def step(a, pool, k):
        def execute(executable, inputs):
            kv = inputs[1:1 + len(pool.buffers)]
            # Fresh outputs, as a donated executable returns.
            return [torch.ones(1) * k] + [t.clone() * 2 + k for t in kv]
        # A plain function: a MagicMock would keep the inputs alive in call_args.
        with mock.patch.object(dc.tpu_torch_compile, "execute", new=execute):
            return a(((torch.zeros(3),), {}))

    result = {}
    for swap in (False, True):
        pool = _Pool(6)
        holder = pool.buffers[2]          # an outside holder: must keep seeing updates
        a = artifact(pool, swap)
        for k in range(5):
            step(a, pool, k)
        result[str(swap)] = {
            "values": [t.tolist() for t in pool.buffers],
            "holder": holder.tolist(),
            "holder_is_pool": holder is pool.buffers[2],
            "sets": pool.sets,
            "handback": None if a.kv_handback is None else
                [a.kv_handback.swapped, a.kv_handback.copied],
        }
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


class TestDirectCompileKVSwap(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.result = _run_child()

    def test_swap_matches_copy_values(self):
        off, on = self.result["False"], self.result["True"]
        self.assertEqual(on["values"], off["values"])
        self.assertEqual(on["holder"], off["holder"])

    def test_swap_engages_through_the_public_call(self):
        on = self.result["True"]
        # 5 steps x 6 tensors: the held one copies, the rest swap.
        self.assertEqual(on["handback"], [25, 5])
        self.assertEqual(on["sets"], 5)
        self.assertTrue(on["holder_is_pool"])

    def test_off_keeps_the_copy_path(self):
        off = self.result["False"]
        self.assertIsNone(off["handback"])
        self.assertEqual(off["sets"], 0)


if __name__ == "__main__":
    unittest.main()
