"""Qwen-Image 2.1's target attention fused with its Ulysses exchange.

The kernel runs in Pallas's TPU interpret mode over 4 host devices, in a child
process (remote copies, semaphores and the barrier included, data races
watched), against a float64 softmax. libtpu compiles it for tpu7x, without a
device, at the largest row count the dispatch lets in. The dispatch tests run on
the host with the op replaced: what takes the kernel, that everything else keeps
the all-to-alls and the two steps, and that the ranks agree on it.

    python3 -m pytest test/registered/tpu/unit/test_diffusion_tpu_qwen_image21_ulysses_attention.py
"""

import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs
from sglang_tpu.multimodal_gen import tpu_splash_attn
from sglang_tpu.multimodal_gen.qwen_image21 import patches as qwen_image21
from sglang_tpu.multimodal_gen.qwen_image21.kernels import lazy_attention
from sglang_tpu.multimodal_gen.qwen_image21.kernels import ulysses_attention as fused

register_tpu_ci(est_time=150, suite="stage-a-test-tpu-unit", chips=1)

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
_RANKS, _HEADS, _DIM, _SCALE = 4, 8, 128, 128**-0.5
_HAS_LIBTPU = importlib.util.find_spec("libtpu") is not None


def _supported(rows):
    reason = fused.unsupported_reason(
        rows=rows,
        prompt_keys=fused.PREFIX_MAX_KEYS,
        heads=32,
        head_dim=_DIM,
        dtype=torch.bfloat16,
        scale=_SCALE,
    )
    return reason is None


def _child_run(
    rows, prefix, prefix_real, target_real, block_q=None, key_step=None, calls=1
):
    """One case in interpret mode; returns its error against float64 over the
    peak, and the race detector's count. Padding keys are NaN. ``key_step`` scales
    the target keys from a row on, so a K/V block overflows its offset and is
    redone exactly. ``calls``: back to back, each on new inputs (the last one is
    checked), so rows left in a landing buffer by the call before show."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    pallas_call = pl.pallas_call
    params = pltpu.InterpretParams(detect_races=True)
    info = types.SimpleNamespace(vmem_capacity_bytes=64 << 20)
    seq, bf16 = _RANKS * rows, jnp.bfloat16
    rng = np.random.default_rng(rows + prefix)
    gain = np.exp(rng.uniform(np.log(0.5), np.log(4.0), (2, _DIM)))
    draws = []
    for _ in range(calls):
        q, k, v = (rng.standard_normal((seq, _HEADS, _DIM)) for _ in range(3))
        kp, vp = (
            rng.standard_normal((_RANKS, _HEADS // _RANKS, prefix, _DIM))
            for _ in range(2)
        )
        q, k, kp = q * gain[0], k * gain[1], kp * gain[1]
        if key_step is not None:
            k[key_step[0] :] *= key_step[1]
        # float64 arrays holding bf16 values, what the kernel reads.
        draws.append(
            [np.asarray(jnp.asarray(a, bf16), np.float64) for a in (q, k, v, kp, vp)]
        )
    q, k, v, kp, vp = draws[-1]
    heads = (_HEADS, prefix, _DIM)
    keys = np.concatenate(
        (kp.reshape(heads)[:, :prefix_real], k[:target_real].transpose(1, 0, 2)), 1
    )
    values = np.concatenate(
        (vp.reshape(heads)[:, :prefix_real], v[:target_real].transpose(1, 0, 2)), 1
    )
    scores = np.einsum("shd,htd->sht", q, keys) * _SCALE
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    want = np.einsum("sht,htd->shd", probs / probs.sum(-1, keepdims=True), values)
    for draw in draws:
        draw[1][target_real:] = draw[2][target_real:] = np.nan
        draw[3][:, :, prefix_real:] = draw[4][:, :, prefix_real:] = np.nan

    def run(q, k, v, kp, vp, counts):
        outs = [
            fused.fused_attention(
                q[c], k[c], v[c], kp[c], vp[c], counts, devices=_RANKS, scale=_SCALE
            )
            for c in range(calls)
        ]
        return outs[-1]

    mesh = Mesh(np.asarray(jax.devices()[:_RANKS]), (fused.AXIS,))
    row_spec = P(None, fused.AXIS)
    args = [jnp.asarray(np.stack(a), bf16) for a in zip(*draws)]
    with (
        patch.object(
            pl, "pallas_call", lambda *a, **kw: pallas_call(*a, interpret=params, **kw)
        ),
        patch.object(pltpu, "get_tpu_info", lambda: info),
        patch.object(fused, "MAX_BLOCK_Q", block_q or fused.MAX_BLOCK_Q),
    ):
        got = jax.jit(
            jax.shard_map(
                run,
                mesh=mesh,
                in_specs=(row_spec,) * 3 + (P(),) * 3,
                out_specs=P(fused.AXIS),
                check_vma=False,
            )
        )(*args, jnp.asarray([prefix_real, target_real], jnp.int32))
        got = np.asarray(got.astype(jnp.float32))
    # Rows past the target's end are padding too.
    err = np.abs(got - want)[:target_real]
    return {
        "err": float(err.max() / np.abs(want).max()),
        # The detector records a race on the kernel it last ran, it never raises.
        "races": bool(ipc.races is None or ipc.races.races_found),
        "groups": fused.query_blocks(rows, _RANKS)[0],
    }


def _child_compile(rows, prefix):
    """Compile the kernel for the 8 cores of a tpu7x host, with the model's 32
    heads; a kernel that does not fit VMEM raises."""
    import jax
    import jax.numpy as jnp
    from jax._src import tpu_info as core_info
    from jax._src.pallas.mosaic import tpu_info as mosaic_info
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = topologies.get_topology_desc("tpu7x:2x2x1", "tpu").devices
    mesh = Mesh(np.asarray(devices), (fused.AXIS,))
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    ranks, row = fused.DEVICES, P(fused.AXIS)

    def spec(shape, part, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, part))

    call = jax.shard_map(
        lambda *args: fused.fused_attention(*args, scale=fused.SCALE),
        mesh=mesh,
        in_specs=(row,) * 3 + (P(),) * 3,
        out_specs=row,
        check_vma=False,
    )
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(pltpu, "get_tpu_info", lambda: info))
        for module in (core_info, mosaic_info):
            for name, value in {
                "get_tpu_info": info,
                "get_device_kind": "TPU7x",
                "is_tpu_device": True,
            }.items():
                stack.enter_context(
                    patch.object(module, name, lambda value=value: value)
                )
        jax.jit(call).lower(
            *(spec((ranks * rows, 32, _DIM), row) for _ in range(3)),
            *(spec((ranks, 32 // ranks, prefix, _DIM), P()) for _ in range(2)),
            spec((2,), P(), jnp.int32),
        ).compile()
    return True


def _in_child(function, runs: list, platform="cpu") -> list:
    """``function(**run)`` for each run in a child process with one host device
    a rank (the device count is fixed when JAX starts)."""
    script = textwrap.dedent(f"""
        import json, os, sys
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={_RANKS}"
        os.environ["JAX_PLATFORMS"] = {platform!r}
        # A compile-only libtpu client beside other processes using libtpu.
        os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "1"
        sys.path.insert(0, {_REPO_ROOT!r})
        sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
        import test_diffusion_tpu_qwen_image21_ulysses_attention as t
        runs = json.loads(sys.argv[1])
        print("RESULT " + json.dumps([t.{function.__name__}(**r) for r in runs]))
    """)
    out = subprocess.run(
        [sys.executable, "-c", script, json.dumps(runs)],
        capture_output=True,
        text=True,
        timeout=1200,
    )
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise AssertionError(out.stdout[-2000:] + out.stderr[-4000:])


class TestFusedKernel(CustomTestCase):
    """The kernel over 4 ranks in interpret mode; a wait nobody signals raises in
    the child."""

    CASES = {
        # Whole 16-row tiles a rank, one query and one K/V block, three calls.
        "aligned": dict(
            rows=144, prefix=256, prefix_real=200, target_real=576, calls=3
        ),
        # Rows no multiple of 16 (the 2400x1792 and 2528x1696 tiers), two query
        # blocks of two ranks, a short last K/V block, padding on the last rank.
        "ragged": dict(
            rows=562, prefix=512, prefix_real=1, target_real=2245, block_q=1200, calls=2
        ),
        # Keys 60x as large from the middle of the first K/V block on.
        "overflow": dict(
            rows=560, prefix=128, prefix_real=90, target_real=2240, key_step=(900, 60.0)
        ),
    }

    @classmethod
    def setUpClass(cls):
        cls.results = dict(
            zip(cls.CASES, _in_child(_child_run, list(cls.CASES.values())))
        )

    def test_matches_float64(self):
        for name, result in self.results.items():
            with self.subTest(name):
                # bf16 output and probabilities: 2^-7 of the peak. NaN fails.
                self.assertLessEqual(result["err"], 2**-7)
                self.assertFalse(result["races"])

    def test_query_blocks_are_whole_ranks(self):
        self.assertEqual(self.results["ragged"]["groups"], 4)
        # (ranks a block, row stride, block rows) at the 2K tiers and 1024x1024.
        for rows, want in {
            2048: (2, 2048, 4096),
            2100: (2, 2112, 4224),
            2094: (2, 2096, 4224),
            2064: (2, 2064, 4224),
            512: (8, 512, 4096),
        }.items():
            self.assertEqual(fused.query_blocks(rows, 8), want)

    @unittest.skipUnless(_HAS_LIBTPU, "libtpu's compile-only tpu7x topology")
    def test_largest_target_fits_vmem(self):
        # The largest query block, with whole 16-row tiles and without, under the
        # longest prompt. Past the limit the kernel outgrows VMEM.
        tiled = max(rows for rows in range(0, 16384, 16) if _supported(rows))
        ragged = max(
            rows for rows in range(2, 16384, 2) if rows % 16 and _supported(rows)
        )
        prefix = fused.PREFIX_MAX_KEYS
        runs = [dict(rows=rows, prefix=prefix) for rows in (tiled, ragged)]
        self.assertEqual(_in_child(_child_compile, runs, platform=""), [True, True])


class TestDispatch(CustomTestCase):
    """``_target_attention`` under Ulysses 8, on the host with the ops replaced."""

    ROWS = fused.MIN_ROWS

    def _run(
        self,
        *,
        prefix_rows=512,
        rows=ROWS,
        device="tpu",
        scale=_SCALE,
        registered=True,
    ):
        """Which path ran (``"fused"`` or ``"steps"``) and the fused op's arguments."""
        q, k, v = (torch.zeros(1, rows, 32, 128, dtype=torch.bfloat16) for _ in "qkv")
        kp, vp = (
            torch.zeros(1, 32, prefix_rows, 128, dtype=torch.bfloat16) for _ in "kv"
        )
        layout = {
            "prefix_keys": torch.tensor([3, 300], dtype=torch.int32),
            "target_keys": torch.tensor([0, 4090], dtype=torch.int32),
        }
        usp = SimpleNamespace(
            skip_sequence_parallel=False,
            sp_attention_mode="ulysses",
            attn_impl=SimpleNamespace(softmax_scale=scale),
        )
        op = Mock(side_effect=lambda q, *_: q)
        exchange_in = Mock(
            side_effect=lambda t, head_dim: t.new_zeros(1, rows * 8, 4, 128)
        )
        steps = Mock(side_effect=lambda q, *_: q)
        tpu = SimpleNamespace(type=device)
        with (
            patch.object(qwen_image21, "get_sp_world_size", return_value=8),
            patch.object(qwen_image21, "get_ring_parallel_world_size", return_value=1),
            patch.object(qwen_image21, "_usp_input_all_to_all", exchange_in),
            patch.object(
                qwen_image21,
                "_usp_output_all_to_all",
                side_effect=lambda t, head_dim: q,
            ),
            patch.object(qwen_image21, "_uses_kernel", return_value=True),
            patch.object(lazy_attention, "target_attention", steps),
            patch.object(torch.Tensor, "device", tpu, create=True)
            if device == "tpu"
            else contextlib.nullcontext(),
            patch.object(fused, "_OP", op if registered else None),
            patch.object(fused, "_AGREED", registered),
        ):
            out = qwen_image21._target_attention(usp, q, k, v, kp, vp, layout)
            self.assertEqual(out.shape, q.shape)
        self.assertEqual((op.call_count, steps.call_count).count(1), 1)
        self.assertEqual(exchange_in.call_count, 0 if op.call_count else 3)
        return ("fused" if op.call_count else "steps"), op.call_args

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        envs.SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX.clear()
        envs.SGLANG_TPU_OPT_QWEN_IMAGE21_ULYSSES_ATTENTION.clear()

    def test_default_runs_one_kernel_without_all_to_alls(self):
        path, call = self._run()
        self.assertEqual(path, "fused")
        q, _, _, kp, _, info = call.args
        self.assertEqual(tuple(q.shape), (self.ROWS, 32, 128))
        # The prompt K/V as one head shard a rank; the counts without the rank,
        # which would make the program differ between ranks.
        self.assertEqual(tuple(kp.shape), (8, 4, 512, 128))
        self.assertEqual(info.tolist(), [300, 4090])

    def test_without_the_op_keeps_the_exchange(self):
        self.assertEqual(self._run(registered=False)[0], "steps")

    def test_unsupported_inputs_keep_the_exchange(self):
        for name, case in {
            "edit prompt": dict(prefix_rows=fused.PREFIX_MAX_KEYS + 512),
            "short target": dict(rows=self.ROWS - 8),
            "odd rows": dict(rows=self.ROWS + 1),
            "another softmax scale": dict(scale=1.0),
            "no softmax scale": dict(scale=float("nan")),
            "host tensors": dict(device="cpu"),
        }.items():
            with self.subTest(name):
                self.assertEqual(self._run(**case)[0], "steps")
        self.assertEqual(self._run(prefix_rows=fused.PREFIX_MAX_KEYS)[0], "fused")
        # The scale of a float32 attribute, not exactly SCALE.
        self.assertEqual(self._run(scale=float(np.float32(_SCALE)))[0], "fused")

    def test_rows_past_the_largest_query_block_keep_the_exchange(self):
        # 4,352 rows a rank fill a query block; 4096x4096 has 8,192.
        for rows, want in {
            fused.MAX_BLOCK_Q - 2: "fused",
            fused.MAX_BLOCK_Q: "fused",
            fused.MAX_BLOCK_Q + 2: "steps",
            8192: "steps",
        }.items():
            with self.subTest(rows=rows):
                self.assertEqual(self._run(rows=rows)[0], want)


class TestRegister(CustomTestCase):
    """``_dit_call`` registers the op and the ranks agree on it, once."""

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        state = "sglang.multimodal_gen.runtime.distributed.parallel_state."
        self.sizes = {
            "get_ulysses_parallel_world_size": 8,
            "get_world_size": 8,
            "get_ring_parallel_world_size": 1,
            "get_tp_world_size": 1,
        }
        for name in self.sizes:
            stack.enter_context(
                patch(state + name, side_effect=lambda name=name: self.sizes[name])
            )
        stack.enter_context(patch.dict(os.environ))
        envs.SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX.clear()
        envs.SGLANG_TPU_OPT_QWEN_IMAGE21_ULYSSES_ATTENTION.clear()
        self.peers, self.gather_ranks = [None] * 7, fused._gather
        self.gather = stack.enter_context(
            patch.object(fused, "_gather", side_effect=lambda own: [own, *self.peers])
        )
        self.create = stack.enter_context(patch.object(fused, "_create_op"))
        stack.enter_context(patch.object(fused, "_AGREED", None))
        stack.enter_context(patch.object(lazy_attention, "register_ops"))
        stack.enter_context(patch.object(tpu_splash_attn, "_FLASH_OP", Mock()))
        self.log = stack.enter_context(patch.object(fused, "logger"))

    def _call(self, calls=1):
        """Whether the DiT's calls leave the kernel registered."""
        for _ in range(calls):
            with patch.object(torch.nn.Module, "__call__"):
                qwen_image21._dit_call(Mock())
        return fused.registered()

    def test_every_rank_ready(self):
        self.assertTrue(self._call(calls=3))
        # One vote a process, not one a step.
        self.gather.assert_called_once_with(None)
        self.create.assert_called_once_with()

    def test_one_rank_out_takes_every_rank_off(self):
        self.peers[4] = "attention does not run on the TPU splash kernels"
        self.assertFalse(self._call())
        (text, reason, count, ranks, first), kwargs = self.log.warning.call_args
        self.assertEqual((reason, count, ranks, first), (self.peers[4], 1, 8, 5))
        # Every rank logs it, not only the main process.
        self.assertFalse(kwargs["main_process_only"])
        self.assertFalse(kwargs["local_main_process_only"])

    def test_this_rank_out_still_votes(self):
        def no_splash():
            return patch.object(tpu_splash_attn, "_FLASH_OP", None)

        def op_fails():
            return patch.object(fused, "_create_op", side_effect=RuntimeError("no"))

        for name, broken in {"no splash": no_splash, "op": op_fails}.items():
            with self.subTest(name), broken(), patch.object(fused, "_AGREED", None):
                self.gather.reset_mock()
                self.assertFalse(self._call())
                self.gather.assert_called_once()
                self.assertTrue(self.gather.call_args.args[0])

    def test_either_switch_off(self):
        for switch in (
            envs.SGLANG_TPU_OPT_QWEN_IMAGE21_ULYSSES_ATTENTION,
            envs.SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX,
        ):
            with (
                self.subTest(switch.name),
                switch.override(False),
                patch.object(fused, "_AGREED", None),
            ):
                self.assertFalse(self._call())
                self.assertIn(switch.name, self.gather.call_args.args[0])
        self.create.assert_not_called()

    def test_unsupported_ranks_do_not_vote(self):
        for sizes in (
            {"get_ulysses_parallel_world_size": 4, "get_world_size": 4},
            {"get_world_size": 16},  # CFG parallel
            {"get_ring_parallel_world_size": 2},
            {"get_tp_world_size": 2},
        ):
            with (
                self.subTest(sizes),
                patch.dict(self.sizes, sizes),
                patch.object(fused, "_AGREED", None),
            ):
                self.assertFalse(self._call())
        self.gather.assert_not_called()

    def test_gather_reads_every_rank(self):
        group = SimpleNamespace(world_size=3, cpu_group=object())

        def all_gather_object(values, value, group):
            values[:] = [value, "b", "c"]

        state = "sglang.multimodal_gen.runtime.distributed.parallel_state."
        with (
            patch(state + "get_world_group", return_value=group),
            patch("torch.distributed.all_gather_object", all_gather_object),
        ):
            self.assertEqual(self.gather_ranks("a"), ["a", "b", "c"])

    def test_a_request_outside_the_kernel_logs_why_once(self):
        usp = SimpleNamespace(attn_impl=SimpleNamespace(softmax_scale=_SCALE))
        attn = Mock(spec=qwen_image21.dit.QwenImage21Attention)
        attn.heads, attn.head_dim, attn.target_attn = 32, 128, usp
        model = Mock()
        model.modules.side_effect = lambda: iter([model, attn])
        with (
            patch.object(qwen_image21, "get_sp_world_size", return_value=8),
            patch.object(qwen_image21, "logger") as log,
        ):
            for tokens, keys, want in (
                (4096, 512, None),
                (4096, 1536, "1536 prompt keys"),
                (65536, 512, "8192 rows a rank, more than 4352"),
            ):
                log.reset_mock()
                hidden = torch.zeros(1, tokens, 1, dtype=torch.bfloat16)
                layout = {"prefix_rope": torch.zeros(keys, 1)}
                qwen_image21._log_fused_kernel_fallback(model, hidden, [layout])
                if want is None:
                    log.info_once.assert_not_called()
                else:
                    self.assertIn(want, log.info_once.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
