"""SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR: the sharded DSpark Markov drafts scored in
(step, row) order are bitwise equal to the default (row, step) order on CPU, for
every op form (default, fewer collectives, fewer + dropped w1 slice) and both heads
(BF16 slice, FP8 slice), at several bucket sizes including ties; the step-major
program differs from the default one (the permute is in the graph); the op name
gains ``_sm``; and the public entry passes the flag to the op it builds."""

import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_CHECK = textwrap.dedent(
    """
    import os, sys
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=16"]
    )
    import importlib.util
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    sys.modules["torch"] = type(sys)("torch")  # the module only needs torch at call sites
    sys.modules["torch"].Tensor = object
    spec.loader.exec_module(ms)

    W, V, D, R, G = int(sys.argv[2]), 64, 32, 16, 3
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    shard = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    rng = np.random.default_rng(5)
    checked = 0
    for fewer, drop in ((False, False), (True, False), (True, True)):
        for fp8 in (False, True):
            off = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8))
            on = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, step_major=True))
            for bs, case in ((1, ""), (2, ""), (5, ""), (4, "tie")):
                x = jnp.asarray(rng.standard_normal((W * bs * G, D)), jnp.bfloat16)
                w = jnp.asarray(rng.standard_normal((V, D)) * 0.1, jnp.bfloat16)
                w1 = jnp.asarray(rng.standard_normal((V, R)), jnp.bfloat16)
                w2 = jnp.asarray(rng.standard_normal((V, R)) * 0.1, jnp.float32)
                prev = jnp.asarray(rng.integers(0, V, W * bs), jnp.int32)
                if case == "tie":
                    # Equal scores everywhere: the lowest vocab id must win on both.
                    w = jnp.zeros_like(w)
                    w2 = jnp.zeros_like(w2)
                head = (shard(w, P("model", None)),)
                if fp8:
                    w8, ws = ms._rows_fp8(w)
                    head = ((shard(w8, P("model", None)), shard(ws, P("model"))),)
                tail = (shard(w1, P("model", None)), shard(w2, P("model", None)))
                if fewer:
                    tail = tail + (shard(w1, P()),)
                if drop:
                    tail = tail[1:]
                args = (shard(x, P("model", None)), shard(prev, P("model")),
                        shard(jnp.arange(W, dtype=jnp.int32), P("model"))) + head + tail
                want = np.asarray(off(*args))
                got = np.asarray(on(*args))
                np.testing.assert_array_equal(got, want, err_msg=f"{fewer} {drop} {fp8} {bs} {case}")
                if case == "tie":
                    assert (got == 0).all(), got
                checked += 1
            # Engagement: the step-major program is a different graph.
            assert on.lower(*args).as_text() != off.lower(*args).as_text()
    print("MARKOV_STEP_MAJOR_OK", checked)
    """
)


_NAMES = textwrap.dedent(
    """
    import sys, types, importlib.util
    torch = types.ModuleType("torch"); torch.Tensor = object
    sys.modules["torch"] = torch
    names = []
    export = types.ModuleType("sglang_tpu.pallas_jax_op")
    export.cpu_export_jax_op = lambda name, fn, **kw: names.append(name) or (lambda *a: None)
    pallas = types.ModuleType("torch_tpu._internal.pallas")
    mesh_obj = object()
    pallas.get_pallas_mesh = lambda *a: mesh_obj
    checked = []
    mesh_check = types.ModuleType("sglang_tpu.models.deepseek_v41.fused_ep_mesh_check")
    # Same keyword-only signature as the real check; records (exports so far, mesh, site, chips).
    mesh_check.check_pallas_mesh = lambda mesh, *, site, whole_chips: checked.append(
        (len(names), mesh, site, whole_chips)
    )
    for mod in ("sglang_tpu", "sglang_tpu.models", "sglang_tpu.models.deepseek_v41",
                "torch_tpu", "torch_tpu._internal"):
        sys.modules[mod] = types.ModuleType(mod)
    sys.modules["sglang_tpu.pallas_jax_op"] = export
    sys.modules[mesh_check.__name__] = mesh_check
    sys.modules["sglang_tpu.models.deepseek_v41"].fused_ep_mesh_check = mesh_check
    sys.modules["torch_tpu._internal.pallas"] = pallas
    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    built = []
    real = ms.make_markov
    ms.make_markov = lambda *a, **k: built.append(a[7]) or real(*a, **k)
    for fp8 in (False, True):
        for sm in (False, True):
            ms._build_op(8, 64, 32, 16, 3, True, False, fp8, sm)
    assert built == [False, True, False, True], built
    assert ["_sm" in n for n in names] == [False, True, False, True], names
    assert len(set(names)) == 4, names
    # One check per built op, on its mesh, before that op's export.
    assert checked == [(i, mesh_obj, "markov", False) for i in range(len(names))], checked
    print("MARKOV_STEP_MAJOR_NAMES_OK")
    """
)


def _module_path():
    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            *([".."] * 5),
            "sglang_tpu",
            "models",
            "deepseek_v41",
            "markov_shard.py",
        )
    )


class MarkovStepMajorTest(unittest.TestCase):
    def test_bitwise_equal_to_row_major_drafts(self):
        for world in (8, 16):  # EP8 (one host) and EP16 (2x2x2) ranks
            with self.subTest(world=world):
                proc = subprocess.run(
                    [sys.executable, "-c", _CHECK, _module_path(), str(world)],
                    capture_output=True,
                    text=True,
                    timeout=600,
                    stdin=subprocess.DEVNULL,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
                self.assertIn(
                    "MARKOV_STEP_MAJOR_OK 24", proc.stdout, proc.stderr[-3000:]
                )

    def test_op_name_and_entry_carry_the_flag(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR
        with flag.override(False):
            self.assertFalse(ms._step_major())
        with flag.override(True):
            self.assertTrue(ms._step_major())
        # The op build stubs the export and mesh modules: run it in its own process.
        proc = subprocess.run(
            [sys.executable, "-c", _NAMES, _module_path()],
            capture_output=True,
            text=True,
            timeout=300,
            stdin=subprocess.DEVNULL,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("MARKOV_STEP_MAJOR_NAMES_OK", proc.stdout, proc.stderr[-3000:])

    def test_public_entry_appends_the_flag_only_when_on(self):
        import torch

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        keys = []

        def build(*key):
            keys.append(key)
            return lambda *a: torch.zeros(2, 3, dtype=torch.int32)

        head = mock.Mock(vocab_size=64)
        setattr(head, ms._FEWER, False)
        setattr(head, ms._W1, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._W2, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._RANK, torch.zeros(1, dtype=torch.int32))
        model = mock.Mock(markov_head=head, gamma=3)
        model.lm_head.weight = torch.zeros(8, 6, dtype=torch.bfloat16)
        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR
        with (
            mock.patch.object(ms, "_build_op", side_effect=build),
            mock.patch.object(ms, "_fp8_head", return_value=False),
            mock.patch("torch.distributed.get_world_size", return_value=8),
        ):
            for on in (False, True):
                with flag.override(on):
                    ms.sharded_drafts(
                        model, torch.zeros(6, 6), torch.zeros(2, dtype=torch.int32)
                    )
        self.assertEqual(keys[0], (8, 64, 6, 4, 3, False, False, False))
        self.assertEqual(keys[1], keys[0] + (True,))


if __name__ == "__main__":
    unittest.main()
