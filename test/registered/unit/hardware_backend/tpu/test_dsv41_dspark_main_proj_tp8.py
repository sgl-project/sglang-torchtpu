"""SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8, on CPU: column-sharding DSpark
stage-0 main_proj across TP8 produces bit-identical BF16 outputs to the
replicated FP8 and BF16 projections across all 8 ranks, lowers without
partition_id (SPMD-safe), preserves prefill fallback (> MAX_SPLIT_ROWS),
and registers zero hooks when the flag is off."""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41 import dspark_main_proj_tp8 as mp

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

W = 8
K_DIM = 3 * 512  # scaled down 10x from 15360 for fast CPU tests
N_DIM = 1024  # multiple of W * 128 = 1024 (mirrors 5120 = 5 * 1024)


def _cpu_fp8_linear(
    x: torch.Tensor, weight_kn: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    """CPU reference matching sglang_tpu.fp8_linear.apply_tpu_fp8_linear:
    dynamic per-row activation quantization, FP8xFP8 dot accumulated in FP32,
    per-row and per-column dequantization, cast once to x.dtype."""
    from sglang_tpu.fp8_linear import _quantize_activation_per_row

    x_q, x_scale = _quantize_activation_per_row(x, weight_kn.dtype)
    dot = torch.mm(x_q.float(), weight_kn.float())
    out = dot * x_scale * weight_scale.reshape(1, -1).float()
    return out.to(x.dtype)


def check_sharded_fp8_and_bf16_bitwise_match() -> None:
    """8-device JAX CPU shard_map parity: FP8 and BF16 column-parallel
    main_proj + all-to-all gather match replicated main_proj bitwise on every
    rank, and wrong rank order fails (positive control)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh

    from sglang_tpu.fp8_linear import _set_channelwise_fp8_weight

    mesh = Mesh(np.array(jax.devices()[:W]), (mp._AXIS,))
    gather_fn = jax.jit(mp.sharded_gather(mesh, W))
    to_j = lambda t: jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)  # noqa: E731

    g = torch.Generator().manual_seed(42)
    raw_w = torch.randn(N_DIM, K_DIM, generator=g).bfloat16()
    dummy = torch.nn.Module()
    _set_channelwise_fp8_weight(dummy, raw_w, torch.float8_e4m3fn)
    fp8_w = dummy.weight.data  # [K, N]
    fp8_s = dummy.weight_scale.data.reshape(-1)  # [N]

    for rows in (1, 6, 12, 24, 64):
        x = torch.randn(rows, K_DIM, generator=g).bfloat16()

        # 1. FP8 channelwise path: exact bit-for-bit match
        want_fp8 = _cpu_fp8_linear(x, fp8_w, fp8_s)
        local_fp8 = []
        for r in range(W):
            cols = mp.split_column_slice(N_DIM, r, W)
            local_fp8.append(
                _cpu_fp8_linear(x, fp8_w[:, cols].contiguous(), fp8_s[cols].contiguous())
            )
        got_fp8 = gather_fn(jnp.concatenate([to_j(t) for t in local_fp8]))
        got_fp8_u16 = np.asarray(got_fp8).view(np.uint16).reshape(W, rows, N_DIM)
        want_fp8_u16 = want_fp8.view(torch.uint16).numpy()
        for r in range(W):
            assert np.array_equal(got_fp8_u16[r], want_fp8_u16), (
                f"FP8 mismatch at rows={rows}, rank={r}"
            )

        # Positive control: reversed rank slices must NOT match
        bad_fp8 = gather_fn(jnp.concatenate([to_j(t) for t in reversed(local_fp8)]))
        bad_fp8_u16 = np.asarray(bad_fp8).view(np.uint16).reshape(W, rows, N_DIM)[0]
        assert not np.array_equal(bad_fp8_u16, want_fp8_u16), rows

        # 2. BF16 unquantized path: exact bit-for-bit match
        want_bf16 = torch.nn.functional.linear(x, raw_w)
        local_bf16 = []
        for r in range(W):
            cols = mp.split_column_slice(N_DIM, r, W)
            local_bf16.append(
                torch.nn.functional.linear(x, raw_w[cols, :].contiguous())
            )
        got_bf16 = gather_fn(jnp.concatenate([to_j(t) for t in local_bf16]))
        got_bf16_u16 = np.asarray(got_bf16).view(np.uint16).reshape(W, rows, N_DIM)
        want_bf16_u16 = want_bf16.view(torch.uint16).numpy()
        for r in range(W):
            assert np.array_equal(got_bf16_u16[r], want_bf16_u16), (
                f"BF16 mismatch at rows={rows}, rank={r}"
            )


def check_program_has_no_partition_id_and_lowers_tpu() -> None:
    """Shared SPMD compilation rejects partition_id; verify all_to_all is
    emitted with zero partition_id and exports cleanly for TPU."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:W]), (mp._AXIS,))
    for rows in (6, 12, 24):
        aval = jax.ShapeDtypeStruct((W * rows, 5120 // W), jnp.bfloat16)
        text = jax.jit(mp.sharded_gather(mesh, W)).lower(aval).as_text()
        assert "all_to_all" in text, rows
        assert "partition_id" not in text, rows

    # Positive control: axis_index lowers to partition_id
    control = jax.shard_map(
        lambda x: x + jax.lax.axis_index(mp._AXIS),
        mesh=mesh,
        in_specs=P(mp._AXIS),
        out_specs=P(mp._AXIS),
        check_vma=False,
    )
    ctext = jax.jit(control).lower(jax.ShapeDtypeStruct((W,), jnp.int32)).as_text()
    assert "partition_id" in ctext


def _run_on_8_devices(test, name: str) -> None:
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


class DSparkMainProjTp8Test(unittest.TestCase):
    def test_split_column_slices_partition_output_dim(self):
        slices = [mp.split_column_slice(5120, r, W) for r in range(W)]
        covered = [i for s in slices for i in range(s.start, s.stop)]
        self.assertEqual(covered, list(range(5120)))
        self.assertEqual([s.stop - s.start for s in slices], [640] * W)

    def test_sharded_fp8_and_bf16_bitwise_match_on_8_devices(self):
        _run_on_8_devices(self, "check_sharded_fp8_and_bf16_bitwise_match")

    def test_program_has_no_partition_id(self):
        _run_on_8_devices(self, "check_program_has_no_partition_id_and_lowers_tpu")

    def test_flag_off_zero_diff_invariance(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import hooks

        with tpu_envs.SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8.override(False):
            self.assertEqual(hooks.dspark_main_proj_tp8_hook_specs(), [])
        with tpu_envs.SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8.override(True):
            specs = hooks.dspark_main_proj_tp8_hook_specs()
            self.assertEqual(len(specs), 1)
            self.assertIn("postprocess_weights", specs[0][0])

    def test_forward_gates_on_row_count_and_dtype(self):
        proj = object.__new__(mp.Tp8SplitMainProj)
        torch.nn.Module.__init__(proj)
        proj.split_weight = torch.zeros(16, 128, dtype=torch.float8_e4m3fn)
        proj.split_scale = torch.ones(128, dtype=torch.float32)
        proj.split_width = 128
        proj.split_is_fp8 = True
        proj.split_world = W

        full_ret = (torch.full((1,), 7.0), None)
        local_ret = torch.full((6, 128), 3.0, dtype=torch.bfloat16)
        gathered_ret = torch.full((6, 1024), 5.0, dtype=torch.bfloat16)
        with (
            mock.patch.object(mp.ReplicatedLinear, "forward", return_value=full_ret),
            mock.patch(
                "sglang_tpu.fp8_linear.apply_tpu_fp8_linear", return_value=local_ret
            ),
            mock.patch.object(mp, "gather_columns", return_value=gathered_ret) as gmock,
        ):
            bf = torch.bfloat16
            self.assertIs(proj(torch.zeros(6, 16, dtype=bf))[0], gathered_ret)
            self.assertIs(
                proj(torch.zeros(mp.MAX_SPLIT_ROWS, 16, dtype=bf))[0], gathered_ret
            )
            self.assertEqual(gmock.call_count, 2)
            # Prefill rows (> MAX_SPLIT_ROWS), 3-D, and non-bf16 stay replicated
            self.assertIs(
                proj(torch.zeros(mp.MAX_SPLIT_ROWS + 1, 16, dtype=bf)), full_ret
            )
            self.assertIs(proj(torch.zeros(2, 3, 16, dtype=bf)), full_ret)
            self.assertIs(proj(torch.zeros(6, 16, dtype=torch.float32)), full_ret)
            self.assertEqual(gmock.call_count, 2)

    def test_gather_never_builds_op_at_forward_time(self):
        built = []
        with (
            mock.patch.object(mp, "_OPS", {}),
            mock.patch.object(mp, "_gather_op", side_effect=lambda *a: built.append(a)),
        ):
            with self.assertRaises(RuntimeError):
                mp.gather_columns(torch.zeros(6, 640, dtype=torch.bfloat16))
        self.assertEqual(built, [])

    def test_prepare_model_slices_checkpoint_loaded_fp8_weights(self):
        """prepare_model slices standard post-load FP8 weights without any
        offline checkpoint conversion and preserves .input_size."""
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
        from sglang_tpu.fp8_linear import _set_channelwise_fp8_weight

        main_proj = object.__new__(mp.ReplicatedLinear)
        torch.nn.Module.__init__(main_proj)
        main_proj.input_size = K_DIM
        main_proj.output_size = N_DIM
        main_proj.bias = None
        main_proj.weight_block_size = None
        main_proj.quant_method = object.__new__(Fp8LinearMethod)
        main_proj.quant_method.use_marlin = False
        main_proj.quant_method.use_mxfp8 = False
        g = torch.Generator().manual_seed(7)
        raw_w = torch.randn(N_DIM, K_DIM, generator=g).bfloat16()
        _set_channelwise_fp8_weight(main_proj, raw_w, torch.float8_e4m3fn)

        model = object.__new__(DeepseekV4ForCausalLMDSpark)
        torch.nn.Module.__init__(model)
        model.stages = [SimpleNamespace(main_proj=main_proj)]

        rank = 3
        fake_parallel = SimpleNamespace(attn_tp_size=W, attn_tp_rank=rank)
        with (
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                return_value=True,
            ),
            mock.patch("torch.distributed.get_world_size", return_value=W),
            mock.patch("torch.distributed.get_rank", return_value=rank),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=fake_parallel
            ),
            mock.patch.object(mp, "_gather_op", return_value=mock.Mock()) as op_mock,
        ):
            prepared = mp.prepare_model(model)

        self.assertEqual(prepared, 1)
        self.assertIsInstance(main_proj, mp.Tp8SplitMainProj)
        self.assertEqual(int(main_proj.input_size), K_DIM)
        self.assertEqual(main_proj.split_width, N_DIM // W)
        self.assertTrue(main_proj.split_is_fp8)
        cols = mp.split_column_slice(N_DIM, rank, W)
        self.assertTrue(
            torch.equal(main_proj.split_weight, main_proj.weight.data[:, cols])
        )
        self.assertTrue(
            torch.equal(
                main_proj.split_scale, main_proj.weight_scale.data.reshape(-1)[cols]
            )
        )
        op_mock.assert_called_once_with(W, N_DIM)


if __name__ == "__main__":
    unittest.main()
