"""SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER / _ROW_ALL_GATHER: the sharded DSpark
Markov drafts with the rows quantized to FP8 before the row gather, and with the
row gather as one all_gather, are bitwise equal to the default drafts on CPU at 8
and 16 ranks, for every op form (default, fewer collectives, fewer + dropped w1
slice), both row orders, with and without MARKOV_LIVE_ROWS (both branches), and
with ties; the variants are different programs; op names gain ``_pq`` (FP8 head
only) / ``_ag``; and the public entry passes the keywords only when on."""

import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=200, suite="base-a-test-cpu")

_CHECK = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=16"
    import importlib.util
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    sys.modules["torch"] = type(sys)("torch")
    sys.modules["torch"].Tensor = object
    spec.loader.exec_module(ms)

    V, D, R, G = 64, 32, 16, 3
    rng = np.random.default_rng(13)
    checked = 0
    for W in (8, 16):
        mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
        shard = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
        rank = shard(jnp.arange(W, dtype=jnp.int32), P("model"))
        for fewer, drop in ((False, False), (True, False), (True, True)):
            for fp8 in (False, True):
                for sm in (False, True):
                    for lr in (False, True):
                        base = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, lr))
                        arms = {
                            "ag": jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, lr, False, True)),
                        }
                        if fp8:
                            arms["pq"] = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, lr, True, False))
                            arms["pq_ag"] = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, lr, True, True))
                        for bs, case in ((1, ""), (16, "compact"), (16, "full"), (2, "tie")):
                            x = jnp.asarray(rng.standard_normal((W * bs * G, D)), jnp.bfloat16)
                            w = jnp.asarray(rng.standard_normal((V, D)) * 0.1, jnp.bfloat16)
                            w1 = jnp.asarray(rng.standard_normal((V, R)), jnp.bfloat16)
                            w2 = jnp.asarray(rng.standard_normal((V, R)) * 0.1, jnp.float32)
                            prev = rng.integers(0, V, W * bs).astype(np.int32)
                            if case == "tie":
                                w = jnp.zeros_like(w); w2 = jnp.zeros_like(w2)
                            if lr and case == "compact":
                                # Interleaved dead rows (fits the half cap): the
                                # selection is not a prefix, so tuple leaves move.
                                prev[1::2] = -1
                                prev[0] = -1
                            head = (shard(w, P("model", None)),)
                            if fp8:
                                w8, ws = ms._rows_fp8(w)
                                head = ((shard(w8, P("model", None)), shard(ws, P("model"))),)
                            tail = (shard(w1, P("model", None)), shard(w2, P("model", None)))
                            if fewer:
                                tail = tail + (shard(w1, P()),)
                            if drop:
                                tail = tail[1:]
                            args = (shard(x, P("model", None)), shard(jnp.asarray(prev), P("model")), rank) + head + tail
                            if bs == 16:
                                args16 = args
                            want = np.asarray(base(*args))
                            for name, fn in arms.items():
                                got = np.asarray(fn(*args))
                                np.testing.assert_array_equal(got, want, err_msg=f"{W} {fewer} {drop} {fp8} {sm} {lr} {bs} {case} {name}")
                                checked += 1
                        for name, fn in arms.items():
                            assert fn.lower(*args16).as_text() != base.lower(*args16).as_text(), name
                        if fp8:
                            # Below a 16-request bucket pre-gather is the default program.
                            small = (shard(jnp.zeros((W * 2 * G, D), jnp.bfloat16), P("model", None)),
                                     shard(jnp.zeros((W * 2,), jnp.int32), P("model")), rank) + head + tail
                            assert arms["pq"].lower(*small).as_text() == base.lower(*small).as_text()
    print("MARKOV_ROW_GATHER_OK", checked)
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
    pallas.get_pallas_mesh = lambda *a: None
    check = types.ModuleType("sglang_tpu.models.deepseek_v41.fused_ep_mesh_check")
    check.check_pallas_mesh = lambda *a, **k: None
    for mod in ("sglang_tpu", "torch_tpu", "torch_tpu._internal", "sglang_tpu.models", "sglang_tpu.models.deepseek_v41"):
        sys.modules[mod] = types.ModuleType(mod)
    sys.modules["sglang_tpu.pallas_jax_op"] = export
    sys.modules["torch_tpu._internal.pallas"] = pallas
    sys.modules["sglang_tpu.models.deepseek_v41.fused_ep_mesh_check"] = check
    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    ms.make_markov = lambda *a, **k: (lambda *x: None)
    for fp8 in (False, True):
        ms._build_op(8, 64, 32, 16, 3, True, False, fp8, True)
        ms._build_op(8, 64, 32, 16, 3, True, False, fp8, True, fp8_pre_gather=True)
        ms._build_op(8, 64, 32, 16, 3, True, False, fp8, True, row_all_gather=True)
    # BF16 head: _pq never appears (the flag needs the FP8 head).
    assert ["_pq" in n for n in names] == [False, False, False, False, True, False], names
    assert ["_ag" in n for n in names] == [False, False, True, False, False, True], names
    assert names[0] == names[1], names  # pre-gather without the FP8 head is the default op
    print("MARKOV_ROW_GATHER_NAMES_OK")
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


def _run(code):
    return subprocess.run(
        [sys.executable, "-c", code, _module_path()],
        capture_output=True,
        text=True,
        timeout=1500,
        stdin=subprocess.DEVNULL,
    )


class MarkovRowGatherTest(unittest.TestCase):
    def test_variants_bitwise_equal_at_8_and_16_ranks(self):
        proc = _run(_CHECK)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("MARKOV_ROW_GATHER_OK", proc.stdout, proc.stderr[-3000:])

    def test_op_names(self):
        proc = _run(_NAMES)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("MARKOV_ROW_GATHER_NAMES_OK", proc.stdout, proc.stderr[-3000:])

    def test_public_entry_keywords(self):
        import torch

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        seen = []

        def build(*key, **kw):
            seen.append(kw)
            return lambda x, prev, *rest: torch.zeros(
                prev.shape[0], 3, dtype=torch.int32
            )

        head = mock.Mock(vocab_size=64)
        setattr(head, ms._FEWER, False)
        setattr(head, ms._W1, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._W2, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._RANK, torch.zeros(1, dtype=torch.int32))
        model = mock.Mock(markov_head=head, gamma=3)
        model.lm_head.weight = torch.zeros(8, 6, dtype=torch.bfloat16)
        model.lm_head.weight_fp8 = torch.zeros(8, 6)
        model.lm_head.weight_fp8_scale = torch.zeros(8)
        pre = tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER
        ag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER
        with (
            mock.patch.object(ms, "_build_op", side_effect=build),
            mock.patch("torch.distributed.get_world_size", return_value=8),
        ):
            for fp8 in (False, True):
                with mock.patch.object(ms, "_fp8_head", return_value=fp8):
                    for p_on, a_on in (
                        (False, False),
                        (True, False),
                        (False, True),
                        (True, True),
                    ):
                        with pre.override(p_on), ag.override(a_on):
                            ms.sharded_drafts(
                                model,
                                torch.zeros(6, 6),
                                torch.zeros(2, dtype=torch.int32),
                            )
        self.assertEqual(
            seen,
            [
                {},
                {},  # pre-gather needs the FP8 head
                {"row_all_gather": True},
                {"row_all_gather": True},
                {},
                {"fp8_pre_gather": True},
                {"row_all_gather": True},
                {"fp8_pre_gather": True, "row_all_gather": True},
            ],
        )


if __name__ == "__main__":
    unittest.main()
