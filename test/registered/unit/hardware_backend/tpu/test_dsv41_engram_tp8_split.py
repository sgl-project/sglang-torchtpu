"""SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT, on CPU: each TP8 rank's per-block d-slice of
the Engram kv, the gate's two reductions as partial sums exchanged by one
all-to-all, and every rank's whole-row gate match the stock gate (tolerance: the
sums are split over ranks) and agree bitwise across ranks; the hook takes the
split only for a sliced kv. The 8-device check reruns in a subprocess on 8
forced CPU devices."""

import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41 import engram_tp8_split as es

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

W, HC, DIM, EPS, CLAMP = 8, 4, 1024, 1e-6, 1e-6


def check_split_gate_matches_stock() -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh

    from sglang_tpu.models.deepseek_v41.hooks import tpu_dsv41_engram_gate

    mesh = Mesh(np.array(jax.devices()[:W]), (es._AXIS,))
    g = torch.Generator().manual_seed(0)
    for rows in (6, 12, 24):
        x = (torch.randn(rows, HC, DIM, generator=g)).bfloat16()
        kv = (torch.randn(rows, (HC + 1) * DIM, generator=g)).bfloat16()
        qw = torch.rand(HC, DIM, generator=g) + 0.5
        kw = torch.rand(HC, DIM, generator=g) + 0.5
        want = tpu_dsv41_engram_gate(None, x, kv, qw, kw, EPS, CLAMP).float()
        slices = [
            torch.cat([kv[:, c] for c in es.split_columns(kv.shape[1], DIM, r, W)], 1)
            for r in range(W)
        ]
        weight = (qw.float() * kw.float()).numpy()
        f = jax.jit(es.sharded_gate(mesh, W, EPS, CLAMP))  # the op's program
        ranks = jnp.arange(W, dtype=jnp.int32)
        to_j = lambda t: jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)  # noqa: E731
        got = f(
            jnp.concatenate([to_j(x)] * W),
            jnp.concatenate([to_j(s) for s in slices]),
            jnp.concatenate([jnp.asarray(weight)] * W),
            ranks,
        )
        got = np.asarray(got.astype(jnp.float32)).reshape(W, rows, HC, DIM)
        for r in range(1, W):  # every rank: the same bits
            assert np.array_equal(got[r], got[0]), (rows, r)
        diff = np.abs(got[0] - want.numpy())
        scale = np.abs(want.numpy()).max()
        assert diff.max() <= 1e-2 * scale, (rows, diff.max(), scale)
        # A wrong slice order breaks it (positive control).
        bad = f(
            jnp.concatenate([to_j(x)] * W),
            jnp.concatenate([to_j(s) for s in reversed(slices)]),
            jnp.concatenate([jnp.asarray(weight)] * W),
            ranks,
        )
        bad = np.asarray(bad.astype(jnp.float32)).reshape(W, rows, HC, DIM)[0]
        assert np.abs(bad - want.numpy()).max() > 1e-2 * scale, rows


def check_program_has_no_partition_id() -> None:
    """The serving SPMD compile refuses partition-id (what lax.axis_index lowers
    to; seen at the TARGET_VERIFY precompile), so the op's program must take
    the rank as data. Positive control: an axis_index form does lower to it."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:W]), (es._AXIS,))
    rows = 12
    args = (
        jax.ShapeDtypeStruct((W * rows, HC, DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((W * rows, (HC + 1) * DIM // W), jnp.bfloat16),
        jax.ShapeDtypeStruct((W * HC, DIM), jnp.float32),
        jax.ShapeDtypeStruct((W,), jnp.int32),
    )
    text = jax.jit(es.sharded_gate(mesh, W, EPS, CLAMP)).lower(*args).as_text()
    assert "all_to_all" in text, "the exchange is missing"
    assert "partition_id" not in text, "the split gate lowers to partition-id"
    control = jax.shard_map(
        lambda x: x + jax.lax.axis_index(es._AXIS),
        mesh=mesh,
        in_specs=P(es._AXIS),
        out_specs=P(es._AXIS),
        check_vma=False,
    )
    ctext = jax.jit(control).lower(jax.ShapeDtypeStruct((W,), jnp.int32)).as_text()
    assert "partition_id" in ctext, "control: axis_index no longer lowers to it"


def _run_on_8_devices(test, name):
    code = (
        "import importlib.util;"
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r});"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        f"m.{name}()"
    )
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=900,
    )
    test.assertEqual(
        result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:]
    )


class EngramTp8SplitTest(CustomTestCase):
    def test_split_columns_cover_every_block(self):
        cols = [es.split_columns(5 * DIM, DIM, r, W) for r in range(W)]
        owned = sorted(i for rank in cols for s in rank for i in range(s.start, s.stop))
        self.assertEqual(owned, list(range(5 * DIM)))
        self.assertEqual([s.stop - s.start for s in cols[3]], [DIM // W] * 5)
        self.assertEqual(cols[1][4].start, 4 * DIM + DIM // W)  # value slice of rank 1

    def test_split_gate_matches_the_stock_gate(self):
        _run_on_8_devices(self, "check_split_gate_matches_stock")

    def test_split_gate_program_takes_its_rank_as_data(self):
        _run_on_8_devices(self, "check_program_has_no_partition_id")

    def test_gate_takes_only_a_sliced_kv(self):
        x = torch.zeros(6, HC, DIM).bfloat16()
        q = k = torch.ones(HC, DIM)
        op = mock.Mock(return_value=torch.ones(6, HC, DIM).bfloat16())
        rank = torch.zeros(1, dtype=torch.int32)
        with (
            mock.patch.object(es, "_OPS", {(W, EPS, CLAMP, HC, DIM): op}),
            mock.patch.object(es, "_rank_tensor", return_value=rank),
        ):
            full = torch.zeros(6, (HC + 1) * DIM).bfloat16()
            sliced = torch.zeros(6, (HC + 1) * DIM // W).bfloat16()
            self.assertIsNone(es.gate(x, full, q, k, EPS, CLAMP))
            self.assertIsNone(es.gate(x, sliced.float(), q, k, EPS, CLAMP))  # dtype
            self.assertIsNone(es.gate(x, sliced[:5], q, k, EPS, CLAMP))  # rows
            self.assertIsNone(es.gate(x, sliced[None], q, k, EPS, CLAMP))  # rank
            self.assertFalse(op.called)
            out = es.gate(x, sliced, q, k, EPS, CLAMP)
        self.assertTrue(op.called)
        self.assertIs(op.call_args.args[3], rank)  # the rank goes in as data
        self.assertEqual(tuple(out.shape), (6, HC, DIM))

    def test_op_name_is_an_identifier_for_any_float_constants(self):
        names = set()
        for eps, clamp in (
            (1e-6, 30.0),
            (1e-5, 30.0),
            (1e-6, 1e20),
            (1e-6, -0.5),
            (1e-6, float("inf")),
            (3.3895313892515355e38, 1e-30),
        ):
            name = es._op_name(8, 4, 5120, eps, clamp)
            ns, op = name.split("::")
            self.assertTrue(op.isidentifier(), name)
            names.add(name)
        self.assertEqual(len(names), 6)

    def test_wkv_takes_the_slice_only_for_small_2d_bf16_rows(self):
        """The slice GEMV runs for 2-D bf16 inputs of 1..MAX_SPLIT_ROWS rows; a 3-D
        input (which the gate would refuse), fp32, or a prefill keeps the full wkv."""
        wkv = object.__new__(es.Tp8SplitWkv)
        torch.nn.Module.__init__(wkv)
        wkv.split_weight = torch.zeros(4, 4)
        wkv.split_scale = torch.ones(4)
        full = (torch.full((1,), 7.0), None)
        sliced = torch.full((1,), 3.0)
        with (
            mock.patch.object(es.ReplicatedLinear, "forward", return_value=full),
            mock.patch(
                "sglang_tpu.fp8_linear.apply_tpu_fp8_linear", return_value=sliced
            ),
        ):
            bf = torch.bfloat16
            self.assertIs(wkv(torch.zeros(6, 4, dtype=bf))[0], sliced)
            self.assertIs(wkv(torch.zeros(es.MAX_SPLIT_ROWS, 4, dtype=bf))[0], sliced)
            self.assertIs(wkv(torch.zeros(es.MAX_SPLIT_ROWS + 1, 4, dtype=bf)), full)
            self.assertIs(wkv(torch.zeros(2, 3, 4, dtype=bf)), full)
            self.assertIs(wkv(torch.zeros(6, 4)), full)


class EngramGateHookTest(CustomTestCase):
    def test_hook_routes_a_sliced_kv_to_the_split_gate(self):
        """Through the gate hook (the model's engram_gate): with the switch on, a kv of
        an eighth of the width takes the split gate, image tokens keep x; a full kv
        and the switch off keep the stock gate."""
        from sglang_tpu.models.deepseek_v41 import hooks

        x = torch.randn(6, HC, DIM).bfloat16()
        q = k = torch.ones(HC, DIM)
        split = torch.ones(6, HC, DIM).bfloat16()
        ids = torch.tensor([1, 99, 1, 1, 1, 1])
        with mock.patch.object(
            es,
            "gate",
            side_effect=lambda x, kv, *a, **kw: (
                split if kv.shape[-1] * W == (HC + 1) * DIM else None
            ),
        ):
            with mock.patch.object(hooks, "_ENGRAM_TP8_SPLIT", [True]):
                got = hooks.tpu_dsv41_engram_gate(
                    None,
                    x,
                    torch.zeros(6, (HC + 1) * DIM // W).bfloat16(),
                    q,
                    k,
                    EPS,
                    CLAMP,
                    ids,
                    99,
                )
                self.assertTrue(torch.equal(got[0], split[0]))
                self.assertTrue(torch.equal(got[1], x[1]))  # image token keeps x
                full = hooks.tpu_dsv41_engram_gate(
                    None, x, torch.zeros(6, (HC + 1) * DIM).bfloat16(), q, k, EPS, CLAMP
                )
                self.assertFalse(torch.equal(full, split))
            with mock.patch.object(hooks, "_ENGRAM_TP8_SPLIT", [False]):
                off = hooks.tpu_dsv41_engram_gate(
                    None, x, torch.zeros(6, (HC + 1) * DIM).bfloat16(), q, k, EPS, CLAMP
                )
            self.assertTrue(torch.equal(off, full))


if __name__ == "__main__":
    unittest.main()


class EngramGateOpBuildTest(CustomTestCase):
    def test_forward_never_builds_the_op(self):
        """gate() only reads the load-time dict (Dynamo inlines functools.cache and
        would trace an op build); a missing op is a wiring error, not a rebuild."""
        x = torch.zeros(6, HC, DIM).bfloat16()
        q = k = torch.ones(HC, DIM)
        sliced = torch.zeros(6, (HC + 1) * DIM // W).bfloat16()
        built = []
        with (
            mock.patch.object(es, "_OPS", {}),
            mock.patch.object(es, "_gate_op", side_effect=lambda *a: built.append(a)),
            mock.patch.object(es, "_rank_tensor", return_value=torch.zeros(1)),
        ):
            with self.assertRaises(RuntimeError):
                es.gate(x, sliced, q, k, EPS, CLAMP)
        self.assertEqual(built, [])
