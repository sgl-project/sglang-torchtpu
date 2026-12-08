# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL: the Engram wkv projection split over
each chip's ranks (models/deepseek_v41/engram_columns.py).

- the SPMD op over a CPU mesh of 2-rank "chips" equals, bit for bit, the
  replicated per-channel FP8 projection (apply_tpu_fp8_linear's arithmetic)
  at decode row counts, with row scales that differ on every rank, on data
  whose dot is exact in any order (accumulation order is a TPU question);
- the chip groups come from (chip, core) locations;
- the layer runs the op for 1..32 BF16 rows and the replicated projection
  otherwise; eligibility refuses what the op cannot reproduce."""

import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

_MESH_SCRIPT = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"  # the 8 fake devices are host CPU devices
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import engram_columns as ec

    W, K, N = 8, 256, 1024
    groups = ((0, 1), (2, 3), (4, 5), (6, 7))
    mesh = Mesh(np.array(jax.devices()[:W]), (ec._AXIS,))
    rows_spec = NamedSharding(mesh, P(ec._AXIS, None))
    rng = np.random.default_rng(0)
    # Small integer weights and rows of small integers times a power of two
    # whose amax quantizes to 448: every FP8 value and every partial sum is
    # exact, so the dot is order-independent and only the plumbing (rows,
    # slices, row and column scales) can make the split differ. Whether TPU
    # accumulates the slice dot in the replicated order is shown on TPU.
    w = jnp.asarray(rng.integers(-2, 3, (K, N)), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    s = jnp.asarray(rng.uniform(1e-4, 1e-2, (1, N)), jnp.float32)

    def replicated(x):
        # apply_tpu_fp8_linear on the full weight.
        x_q, x_scale = ec._quantize_rows(x, w.dtype)
        out = jax.lax.dot_general(
            x_q, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        return (out * x_scale * s).astype(x.dtype)

    project = jax.jit(ec.make_projection(mesh, groups))
    for t in (1, 6, 16, 32):
        base = rng.integers(-16, 17, (W * t, K)).astype(np.float32)
        base[np.arange(W * t), rng.integers(0, K, W * t)] = 448.0
        x = base * 2.0 ** rng.integers(-6, 7, (W * t, 1))
        x = jnp.asarray(x, jnp.bfloat16)
        shard = N // 2
        w_cols = jnp.concatenate(
            [w[:, (r % 2) * shard : (r % 2 + 1) * shard] for r in range(W)]
        )
        s_cols = jnp.concatenate(
            [s[:, (r % 2) * shard : (r % 2 + 1) * shard] for r in range(W)]
        )
        out = project(
            jax.device_put(x, rows_spec),
            jax.device_put(w_cols, rows_spec),
            jax.device_put(s_cols, rows_spec),
        )
        ref = replicated(x)
        assert out.shape == (W * t, N), out.shape
        np.testing.assert_array_equal(
            np.asarray(out).view(np.uint16), np.asarray(ref).view(np.uint16)
        )
        # Positive control: each rank holding its partner's slice must show.
        swapped = project(
            jax.device_put(x, rows_spec),
            jax.device_put(jnp.roll(w_cols, K, axis=0), rows_spec),
            jax.device_put(jnp.roll(s_cols, 1, axis=0), rows_spec),
        )
        assert not np.array_equal(np.asarray(swapped), np.asarray(ref))
    # Non-contiguous, mixed-order chips on 8 ranks, with an all-zero row (the
    # 1e-12 scale floor): group member i holds column slice i.
    groups8 = ((0, 4), (5, 1), (2, 6), (7, 3))
    project8 = jax.jit(ec.make_projection(mesh, groups8))
    slot = {r: g.index(r) for g in groups8 for r in g}
    t = 6
    base = rng.integers(-16, 17, (W * t, K)).astype(np.float32)
    base[np.arange(W * t), rng.integers(0, K, W * t)] = 448.0
    base[3] = 0.0
    x = jnp.asarray(base * 2.0 ** rng.integers(-6, 7, (W * t, 1)), jnp.bfloat16)
    shard = N // 2
    w_cols = jnp.concatenate(
        [w[:, slot[r] * shard : (slot[r] + 1) * shard] for r in range(W)]
    )
    s_cols = jnp.concatenate(
        [s[:, slot[r] * shard : (slot[r] + 1) * shard] for r in range(W)]
    )
    out = project8(
        jax.device_put(x, rows_spec),
        jax.device_put(w_cols, rows_spec),
        jax.device_put(s_cols, rows_spec),
    )
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), np.asarray(replicated(x)).view(np.uint16)
    )
    assert not np.asarray(out[3]).astype(np.float32).any()
    # One chip whose cores are reversed in rank order: rank 1 holds the
    # first column half, rank 0 the second.
    mesh2 = Mesh(np.array(jax.devices()[:2]), (ec._AXIS,))
    spec2 = NamedSharding(mesh2, P(ec._AXIS, None))
    project2 = jax.jit(ec.make_projection(mesh2, ((1, 0),)))
    t = 6
    base = rng.integers(-16, 17, (2 * t, K)).astype(np.float32)
    base[np.arange(2 * t), rng.integers(0, K, 2 * t)] = 448.0
    x = jnp.asarray(base * 2.0 ** rng.integers(-6, 7, (2 * t, 1)), jnp.bfloat16)
    shard = N // 2
    w_cols = jnp.concatenate([w[:, shard:], w[:, :shard]])
    s_cols = jnp.concatenate([s[:, shard:], s[:, :shard]])
    out = project2(
        jax.device_put(x, spec2),
        jax.device_put(w_cols, spec2),
        jax.device_put(s_cols, spec2),
    )
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), np.asarray(replicated(x)).view(np.uint16)
    )
    print("OK")
    """
)


def _fp8_method():
    """A channelwise Fp8LinearMethod (no Marlin, no MXFP8), as the TPU path uses."""
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    method.use_marlin = False
    method.use_mxfp8 = False
    return method


class TestEngramColumns(CustomTestCase):
    def test_spmd_split_matches_replicated_bitwise(self):
        proc = subprocess.run(
            [sys.executable, "-c", _MESH_SCRIPT],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])
        self.assertIn("OK", proc.stdout)

    def test_op_function_annotations_are_types(self):
        """TorchTPU's signature check rejects string annotations (the module
        uses postponed annotations): build the real op with its JAX pieces."""
        import inspect
        import sys
        import types
        from unittest import mock

        import jax

        from sglang_tpu.models.deepseek_v41 import engram_columns as ec

        captured = {}

        def export(name, function, **kwargs):
            captured["function"] = function
            return mock.MagicMock()

        # No TorchTPU on CPU CI: stand-ins for the mesh and the exporter.
        pallas = types.ModuleType("torch_tpu._internal.pallas")
        pallas.get_pallas_mesh = lambda *args: mock.MagicMock()
        jax_op = types.ModuleType("sglang_tpu.pallas_jax_op")
        jax_op.cpu_export_jax_op = export
        stubs = {
            "torch_tpu": types.ModuleType("torch_tpu"),
            "torch_tpu._internal": types.ModuleType("torch_tpu._internal"),
            "torch_tpu._internal.pallas": pallas,
            "sglang_tpu.pallas_jax_op": jax_op,
        }
        with (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.object(ec, "make_projection", return_value=lambda *a: None),
        ):
            ec._projection_op.__wrapped__(2, ((0, 1),), 128, 512)
        signature = inspect.signature(captured["function"])
        for parameter in signature.parameters.values():
            self.assertIs(parameter.annotation, jax.Array)
        self.assertIs(signature.return_annotation, jax.Array)

    def test_chip_groups(self):
        from sglang_tpu.models.deepseek_v41.engram_columns import chip_groups

        # Ranks 0/2 and 1/3 share chips, core order inverted on one chip.
        self.assertEqual(
            chip_groups([("a", 0), ("b", 1), ("a", 1), ("b", 0)]),
            ((0, 2), (3, 1)),
        )
        with self.assertRaises(ValueError):
            chip_groups([("a", 0), ("b", 0)])
        with self.assertRaises(ValueError):
            chip_groups([("a", 0), ("a", 1), ("b", 0)])

    def test_layer_routes_decode_rows_to_the_op(self):
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang_tpu.models.deepseek_v41 import engram_columns as ec

        calls = []

        class Replicated:
            def apply(self, layer, x, bias):
                calls.append(("replicated", x.shape[0]))
                return torch.zeros(x.shape[0], 8, dtype=x.dtype)

        def op(x, w, s):
            calls.append(("op", x.shape[0]))
            return torch.ones(x.shape[0], 8, dtype=x.dtype)

        wkv = ReplicatedLinear(16, 8, bias=False)
        wkv.quant_method = Replicated()
        wkv.__class__ = ec.ColumnSplitWkv
        wkv.column_op = op
        wkv.register_buffer("column_weight", torch.zeros(1), persistent=False)
        wkv.register_buffer("column_scale", torch.zeros(1), persistent=False)
        for rows in (1, 32):
            out, bias = wkv(torch.zeros(rows, 16, dtype=torch.bfloat16))
            self.assertEqual(tuple(out.shape), (rows, 8))
            self.assertIsNone(bias)
        wkv(torch.zeros(33, 16, dtype=torch.bfloat16))
        wkv(torch.zeros(4, 16, dtype=torch.float32))
        self.assertEqual(
            calls, [("op", 1), ("op", 32), ("replicated", 33), ("replicated", 4)]
        )

    def test_engagement_logged_under_the_direct_tracer(self):
        """direct_compile sets torch.compiler's is_compiling flag while it traces
        the forward: the engagement line must still print there (only Dynamo
        skips it), and a decode-sized fallback logs why."""
        from unittest import mock

        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang_tpu.models.deepseek_v41 import engram_columns as ec

        class Replicated:
            def apply(self, layer, x, bias):
                return torch.zeros(x.shape[0], 8, dtype=x.dtype)

        wkv = ReplicatedLinear(16, 8, bias=False)
        wkv.quant_method = Replicated()
        wkv.__class__ = ec.ColumnSplitWkv
        wkv.column_op = lambda x, w, s: torch.ones(x.shape[0], 8, dtype=x.dtype)
        wkv.register_buffer("column_weight", torch.zeros(1), persistent=False)
        wkv.register_buffer("column_scale", torch.zeros(1), persistent=False)
        ec._log_engaged_once.cache_clear()
        lines = []
        with (
            mock.patch.object(ec.logger, "info", lambda *a: lines.append(a[0] % a[1:])),
            mock.patch.object(torch.compiler, "_is_compiling_flag", True),
        ):
            self.assertTrue(torch.compiler.is_compiling())
            wkv(torch.zeros(7, 16, dtype=torch.bfloat16))
            wkv(torch.zeros(5, 16, dtype=torch.float32))
            wkv(torch.zeros(40, 16, dtype=torch.bfloat16))
        self.assertEqual(
            lines,
            [
                "[dsv41] site=engram_column_wkv used=True rows=7",
                "[dsv41] site=engram_column_wkv used=False rows=5 "
                "reason=dtype torch.float32",
            ],
        )

    def test_eligibility(self):
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang_tpu.models.deepseek_v41.engram_columns import column_split_reason

        dp = SimpleNamespace(attn_dp_size=8, attn_tp_size=1, pp_size=1)
        wkv = ReplicatedLinear(256, 1024, bias=False)
        wkv.quant_method = _fp8_method()
        wkv.weight = torch.nn.Parameter(
            torch.zeros(256, 1024, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        wkv.weight_scale = torch.nn.Parameter(torch.ones(1024, 1), requires_grad=False)
        self.assertIsNone(column_split_reason(wkv, dp, 8))
        self.assertIsNotNone(
            column_split_reason(
                wkv, SimpleNamespace(**{**vars(dp), "attn_dp_size": 4}), 8
            )
        )
        self.assertIsNotNone(
            column_split_reason(
                wkv, SimpleNamespace(**{**vars(dp), "attn_tp_size": 2}), 8
            )
        )
        for bad in (
            dict(weight_block_size=[128, 128]),
            dict(quant_method=object()),
        ):
            with self.subTest(bad=list(bad)):
                saved = {name: getattr(wkv, name, None) for name in bad}
                for name, value in bad.items():
                    setattr(wkv, name, value)
                self.assertIsNotNone(column_split_reason(wkv, dp, 8))
                for name, value in saved.items():
                    setattr(wkv, name, value)
        marlin = _fp8_method()
        marlin.use_marlin = True
        wkv.quant_method = marlin
        self.assertIsNotNone(column_split_reason(wkv, dp, 8))
        wkv.quant_method = _fp8_method()
        # A transposed [N, K] weight is not the layout apply_tpu_fp8_linear reads.
        wkv.weight = torch.nn.Parameter(
            torch.zeros(1024, 256, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        self.assertIsNotNone(column_split_reason(wkv, dp, 8))

    def test_hooks_registered_only_with_the_flag(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.hooks import engram_columns_hook_specs

        flag = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL
        with flag.override(False):
            self.assertEqual(engram_columns_hook_specs(), [])
        with flag.override(True):
            specs = engram_columns_hook_specs()
        self.assertEqual(len(specs), 1)
        self.assertTrue(specs[0][0].endswith("DefaultModelLoader.postprocess_weights"))

    def test_prepare_installs_slices_and_refuses_weight_updates(self):
        """prepare_model copies this rank's column slice (by its core on the
        chip) and declares the derived cache, so online updates are refused."""
        from unittest import mock

        from sglang.srt.layers.engram import Engram
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )
        from sglang_tpu.models.deepseek_v41 import engram_columns as ec

        k, n = 128, 512
        engram = Engram.__new__(Engram)
        torch.nn.Module.__init__(engram)
        wkv = ReplicatedLinear(k, n, bias=False)
        wkv.quant_method = _fp8_method()
        weight = torch.randn(k, n).to(torch.float8_e4m3fn)
        scale = torch.rand(n, 1) + 0.5
        wkv.weight = torch.nn.Parameter(weight, requires_grad=False)
        wkv.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        engram.wkv = wkv
        model = torch.nn.Module()
        model.engram = engram
        parallel = SimpleNamespace(attn_dp_size=4, attn_tp_size=1, pp_size=1)
        # Rank 2 is core 0 of chip "b": it holds the first half of the columns.
        locations = [("a", 1), ("b", 1), ("b", 0), ("a", 0)]
        self.assertIsNone(_unsupported_derived_weight_cache_error(model))
        with (
            mock.patch("torch.distributed.get_world_size", return_value=4),
            mock.patch("torch.distributed.get_rank", return_value=2),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=parallel
            ),
            mock.patch.object(ec, "_rank_locations", return_value=locations),
            mock.patch.object(ec, "_projection_op", return_value=object()),
        ):
            self.assertEqual(ec.prepare_model(model), 1)
        self.assertIsInstance(wkv, ec.ColumnSplitWkv)
        self.assertEqual(
            wkv.column_weight.view(torch.uint8).tolist(),
            weight[:, : n // 2].view(torch.uint8).tolist(),
        )
        torch.testing.assert_close(
            wkv.column_scale, scale.reshape(1, -1)[:, : n // 2], rtol=0, atol=0
        )
        # Owned storage, not views of the parameters (a lifted view becomes a
        # deferred as_strided under DEFER_AND_FUSE).
        for buffer, param in (
            (wkv.column_weight, wkv.weight),
            (wkv.column_scale, wkv.weight_scale),
        ):
            self.assertIsNone(buffer._base)
            self.assertNotEqual(
                buffer.untyped_storage().data_ptr(),
                param.untyped_storage().data_ptr(),
            )
        self.assertIn(
            "SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL",
            _unsupported_derived_weight_cache_error(model),
        )


if __name__ == "__main__":
    unittest.main()
