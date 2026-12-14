# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image 2.1's lazy-offset attention steps (qwen_image21/kernels/lazy_attention.py).

``TestLazySteps`` runs the kernels in Pallas interpret mode on the host CPU
against float64 attention, ``TestLazyTargetAttention`` the compiled ops on
tpu7x, ``TestLazySoftmaxSwitch`` the env that turns them off. Each kernel case
is the production pair: a prefix step over this rank's heads of a replicated
head stack, then the target step resumed from its carry, checked over [real
prefix keys | real target keys]. Keys past the real counts hold NaN, so a key
that leaks into the softmax fails the case.
"""

import importlib.util
import os
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Host-CPU tests: in the TPU image JAX would otherwise select the TPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import torch
from absl.testing import parameterized
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs
from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa
from sglang_tpu.multimodal_gen.qwen_image21 import patches as qwen_image21
from sglang_tpu.multimodal_gen.qwen_image21.kernels import lazy_attention

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)

_PALLAS_CALL = pl.pallas_call
_HEADS, _RANK, _SCALE = 4, 1, 128**-0.5


def _interpret_call(*args, **kwargs):
    return _PALLAS_CALL(*args, interpret=True, **kwargs)


def _inputs(
    seq, prefix, target_kv, *, seed, key_ramp=None, key_step=None, prefix_ramp=None
):
    """q ``[1, H, seq, 128]``, a two-rank prefix stack ``[2, H, prefix, 128]``
    and target k/v ``[1, H, target_kv, 128]``, float32 holding bf16 values.

    q and k take per-dim gains in [0.5, 6.5], the spread of the model's
    QK-norm weights; ``key_ramp`` (``prefix_ramp``) scales the target (prefix)
    keys from its first to its second value along the sequence, so later keys
    dominate; ``key_step = (row, gain)`` scales the target keys from ``row`` on.
    """
    rng = np.random.default_rng(seed)
    gain = np.exp(rng.uniform(np.log(0.5), np.log(6.5), (2, 128)))
    q = rng.standard_normal((1, _HEADS, seq, 128)) * gain[0]
    kp = rng.standard_normal((2, _HEADS, prefix, 128)) * gain[1]
    vp = rng.standard_normal((2, _HEADS, prefix, 128))
    k = rng.standard_normal((1, _HEADS, target_kv, 128)) * gain[1]
    v = rng.standard_normal((1, _HEADS, target_kv, 128))
    if key_ramp is not None:
        k = k * np.linspace(*key_ramp, target_kv)[:, None]
    if key_step is not None:
        row, step_gain = key_step
        k[:, :, row:] *= step_gain
    if prefix_ramp is not None:
        kp = kp * np.linspace(*prefix_ramp, prefix)[:, None]
    bf16 = lambda a: np.asarray(jnp.asarray(a, jnp.bfloat16), np.float32)  # noqa: E731
    return tuple(map(bf16, (q, kp, vp, k, v)))


def _reference(q, kp, vp, k, v, prefix_real, target_real):
    keys = np.concatenate((kp[_RANK, :, :prefix_real], k[0, :, :target_real]), 1)
    values = np.concatenate((vp[_RANK, :, :prefix_real], v[0, :, :target_real]), 1)
    scores = np.einsum("hsd,htd->hst", q[0].astype(np.float64), keys) * _SCALE
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    return np.einsum("hst,htd->hsd", probs, values)[None]


def _pair(ring_step, q, kp, vp, k, v, prefix_real, target_real):
    """bf16 output of the prefix step then the resumed target step."""
    as_bf16 = lambda a: jnp.asarray(a, jnp.bfloat16)  # noqa: E731
    q, kp, vp, k, v = map(as_bf16, (q, kp, vp, k, v))
    prefix_info = jnp.array([_RANK * _HEADS, prefix_real], jnp.int32)
    target_info = jnp.array([0, target_real], jnp.int32)
    with jax.default_device(jax.devices("cpu")[0]):
        out, lse = ring_step(q, kp, vp, prefix_info, None, None, _SCALE)
        out, _ = ring_step(q, k, v, target_info, out, lse, _SCALE)
    return np.asarray(out.astype(jnp.bfloat16).astype(jnp.float32))


class TestLazySteps(CustomTestCase):
    def setUp(self):
        tpu_info = types.SimpleNamespace(vmem_capacity_bytes=64 << 20)
        for target in (
            patch.object(pl, "pallas_call", _interpret_call),
            patch.object(pltpu, "get_tpu_info", lambda: tpu_info),
        ):
            target.start()
            self.addCleanup(target.stop)

    def _check(
        self,
        *,
        seq,
        prefix,
        prefix_real,
        target_kv,
        target_real,
        rtol=4e-3,
        nan_padding=True,
        **kw,
    ):
        """The lazy pair's error against float64 is within ``rtol * |ref| +
        rtol * max|ref|`` and at most 1.5x the running-max pair's (plus a bf16
        rounding step), so a lazier but sloppier softmax fails."""
        q, kp, vp, k, v = _inputs(seq, prefix, target_kv, seed=seq + prefix, **kw)
        if nan_padding:
            kp[:, :, prefix_real:] = vp[:, :, prefix_real:] = np.nan
            k[:, :, target_real:] = v[:, :, target_real:] = np.nan
        args = (q, kp, vp, k, v, prefix_real, target_real)
        want = _reference(*args)
        got = _pair(lazy_attention.ring_step, *args)
        running_max = _pair(tsa._flash_attention_ring, *args)
        self.assertFalse(np.isnan(got).any())
        peak = np.abs(want).max()
        err, ring_err = np.abs(got - want), np.abs(running_max - want)
        outside = err > rtol * np.abs(want) + rtol * peak
        self.assertEqual(int(outside.sum()), 0, f"max error {err.max():.3e}")
        self.assertLessEqual(err.max(), 1.5 * ring_err.max() + 2**-8 * peak)
        return err.max() / peak

    def test_prompt_prefix_and_static_target_tail(self):
        # 512 prefix keys: the prefix kernel's carry resumes the target step;
        # target 2048 + 256 keys, all real (the static edge tile).
        self._check(
            seq=2304, prefix=512, prefix_real=300, target_kv=2304, target_real=2304
        )

    def test_lazy_prefix_and_padded_target_edge_block(self):
        # 1024 prefix keys; 4 padding keys past the target's real count in
        # its last block (the static edge tile).
        self._check(
            seq=2304, prefix=1024, prefix_real=700, target_kv=2304, target_real=2300
        )

    def test_finite_padding_keys_are_masked(self):
        # Finite keys past the real counts (NaN ones would also send a
        # column to the exact redo, which masks them itself).
        self._check(
            seq=2304,
            prefix=1024,
            prefix_real=700,
            target_kv=2304,
            target_real=2300,
            nan_padding=False,
        )

    def test_long_ragged_target_block_in_sub_chunks(self):
        # A last block of 768 keys (past the edge tile's 512): rolled
        # sub-chunks over its 762 real keys.
        self._check(
            seq=2816, prefix=512, prefix_real=300, target_kv=2816, target_real=2810
        )

    def test_image_prefix_over_three_kv_blocks(self):
        # An edit's text + condition-image prefix (4608 keys).
        self._check(
            seq=1152, prefix=4608, prefix_real=4500, target_kv=1152, target_real=1152
        )

    def test_ragged_query_block_keeps_the_one_pass_prefix(self):
        # The last query block reads stale rows past the sequence (NaN in
        # interpret mode); they must not send it to the exact loop. The one pass
        # leaves the offset above every real row's log-sum-exp, the loop (offset
        # = running max) at or below it.
        info = jnp.array([_RANK * _HEADS, 300], jnp.int32)
        # 1000: one 1024-row block; 6896 (1328x1328): one of 6912; 16752
        # (2528x1696): three of 5632.
        for seq in (1000, 6896, 16752):
            with self.subTest(seq=seq):
                q, kp, vp, _, _ = (
                    jnp.asarray(a, jnp.bfloat16)
                    for a in _inputs(seq, 512, 1, seed=seq + 512)
                )
                with jax.default_device(jax.devices("cpu")[0]):
                    _, (carry, _) = lazy_attention.ring_step(
                        q, kp, vp, info, None, None, _SCALE
                    )
                lse, offset = np.asarray(carry[0, :, 0]), np.asarray(carry[0, :, 1])
                self.assertGreater((offset - lse).min(), 0.0)

    def test_every_fast_block_redone_exactly(self):
        # Any positive chunk sum overflows: the prefix kernel redoes every
        # column, every fast block or sub-chunk of the target step is redone
        # by the exact step and the query block stays exact.
        with (
            patch.object(lazy_attention, "SUM_LIMIT", 0.0),
            patch.object(lazy_attention, "PREFIX_SUM_LIMIT", 0.0),
        ):
            self._check(
                seq=2304, prefix=1024, prefix_real=700, target_kv=2304, target_real=2300
            )

    def test_growing_prefix_logits_overflow_its_offset(self):
        # Prefix keys growing 1x -> 8x: later keys pass the first 128 keys'
        # max by more than the offset's headroom, so the prefix kernel takes
        # its exact running-max loop.
        q, kp, _, _, _ = _inputs(
            2304, 1024, 2304, seed=2304 + 1024, prefix_ramp=(1.0, 8.0)
        )
        scores = np.einsum("hsd,htd->hst", q[0], kp[_RANK, :, :700]) * (
            _SCALE * np.log2(np.e)
        )
        offset = scores[:, :, :128].max(-1) + lazy_attention.PREFIX_HEADROOM
        # The case reaches the redo (some column's sum passes the limit).
        self.assertGreater((scores.max(-1) - offset).max(), 100)
        self._check(
            seq=2304,
            prefix=1024,
            prefix_real=700,
            target_kv=2304,
            target_real=2300,
            rtol=1e-2,
            prefix_ramp=(1.0, 8.0),
        )

    def test_growing_logits_overflow_the_offset(self):
        # Target keys growing 1x -> 8x along the sequence: later blocks
        # overflow the offset set by earlier ones and take the redo path.
        self._check(
            seq=2304,
            prefix=1024,
            prefix_real=700,
            target_kv=2304,
            target_real=2300,
            rtol=1e-2,
            key_ramp=(1.0, 8.0),
        )

    def test_overflow_past_the_first_sub_chunk(self):
        # Keys 8x larger from the ragged block's second sub-chunk on: only
        # sub-chunks after the first overflow and are redone.
        self._check(
            seq=2816,
            prefix=512,
            prefix_real=300,
            target_kv=2816,
            target_real=2810,
            rtol=1e-2,
            key_step=(2048 + 512, 8.0),
        )


def _ring_op(q, k, v, kv_info, out_prev, lse_prev, scale):
    """The running-max ring op's contract in float64: the softmax over the real
    keys of this rank's rows, continued from ``(out_prev, lse_prev)``."""
    offset, real = kv_info.tolist()
    k, v = (t.flatten(0, 1)[offset : offset + _HEADS, :real].double() for t in (k, v))
    scores = q[0].double() @ k.transpose(1, 2) * scale
    if out_prev is not None:
        scores = torch.cat((lse_prev[0, :, 0, :, None].double(), scores), -1)
    probs, lse = scores.softmax(-1), scores.logsumexp(-1)
    if out_prev is not None:
        out = probs[..., :1] * out_prev[0].double() + probs[..., 1:] @ v
    else:
        out = probs @ v
    return out[None].float(), lse[None, :, None].expand(-1, -1, 8, -1).float()


class TestLazySoftmaxSwitch(CustomTestCase):
    """SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX, on the host with the ops replaced."""

    def _run(self, *, prefix_rows):
        """``_target_attention`` at softmax scale 1; returns its output, inputs
        and the (running-max ring, lazy prefix, lazy step) op stand-ins."""
        gen = torch.Generator().manual_seed(0)
        rows = lambda *shape: torch.randn(*shape, generator=gen).bfloat16()  # noqa: E731
        q, k, v = (rows(1, 16, _HEADS, 8) for _ in range(3))
        # Two ranks' heads of the replicated prefix K/V.
        kp, vp = (rows(1, 2 * _HEADS, prefix_rows, 8) for _ in range(2))
        layout = {
            "prefix_keys": torch.tensor([_RANK, 5], dtype=torch.int32),
            "target_keys": torch.tensor([0, 14], dtype=torch.int32),
        }
        impl = SimpleNamespace(softmax_scale=1.0)
        usp = SimpleNamespace(skip_sequence_parallel=True, attn_impl=impl)
        ring = Mock(side_effect=_ring_op)
        prefix = Mock(return_value=tuple(torch.zeros(3, 1)))
        step = Mock(side_effect=lambda q, *_: (q.float(), torch.zeros(1)))
        with (
            patch.object(qwen_image21, "_uses_kernel", return_value=True),
            patch.object(tsa, "_ring_kernel_fallback_reason", return_value=None),
            patch.object(tsa, "_register_ops"),
            patch.object(tsa, "_FLASH_RING_OP", ring),
            patch.object(lazy_attention, "register_ops"),
            patch.object(lazy_attention, "_PREFIX_OP", prefix),
            patch.object(lazy_attention, "_STEP_OP", step),
        ):
            out = qwen_image21._target_attention(usp, q, k, v, kp, vp, layout)
        return out, (q, k, v, kp, vp), (ring, prefix, step)

    def test_off_runs_the_running_max_ring_steps(self):
        with envs.SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX.override(False):
            out, (q, k, v, kp, vp), ops = self._run(prefix_rows=8)
        self.assertEqual(tuple(op.call_count for op in ops), (2, 0, 0))
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        rank = slice(_RANK * _HEADS, (_RANK + 1) * _HEADS)
        want = torch.nn.functional.scaled_dot_product_attention(
            q.double(),
            torch.cat((kp[:, rank, :5], k[:, :, :14]), 2).double(),
            torch.cat((vp[:, rank, :5], v[:, :, :14]), 2).double(),
            scale=1.0,
        ).transpose(1, 2)
        self.assertLess((out.double() - want).abs().max().item(), 2**-7)

    def test_default_resumes_the_lazy_steps(self):
        # Up to PREFIX_MAX_KEYS the prefix kernel hands its split queries to the
        # target step; a longer (edit) prefix runs the carry-less step.
        limit = lazy_attention.PREFIX_MAX_KEYS
        with patch.dict(os.environ):
            envs.SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX.clear()
            for prefix_rows, calls in ((limit, (0, 1, 1)), (limit + 512, (0, 0, 2))):
                with self.subTest(prefix_rows=prefix_rows):
                    _, _, ops = self._run(prefix_rows=prefix_rows)
                    self.assertEqual(tuple(op.call_count for op in ops), calls)
                    split_queries = ops[2].call_args.args[6]
                    self.assertEqual(split_queries is None, prefix_rows > limit)


@unittest.skipIf(importlib.util.find_spec("torch_tpu") is None, "torch_tpu not found")
class TestLazyTargetAttention(CustomTestCase, parameterized.TestCase):
    def setUp(self):
        import torch_tpu  # noqa: F401

        try:
            chip = torch.tpu.get_device_properties().name
        except RuntimeError as e:
            self.skipTest(f"No recognized TPU attached: {e}")
        if "7" not in chip:
            self.skipTest(f"Pallas kernels are TPU7x-only, this chip is {chip!r}")

    # (prefix keys, real ones, target keys, real ones, calls of the prefix op
    # and the step op)
    @parameterized.named_parameters(
        ("static_ragged_tail", 512, 300, 4352, 4352, (1, 1)),
        ("padded_edge_tile", 1024, 700, 4352, 4348, (1, 1)),
        ("image_prefix", 4608, 4500, 4096, 4096, (0, 2)),
        ("ragged_sub_chunks", 512, 300, 2816, 2810, (1, 1)),
    )
    def test_matches_the_running_max_steps(
        self, prefix, prefix_real, target, target_real, calls
    ):
        arrays = _inputs(target, prefix, target, seed=target + prefix)
        want = torch.from_numpy(_reference(*arrays, prefix_real, target_real))
        q, kp, vp, k, v = (torch.from_numpy(a.copy()).bfloat16() for a in arrays)
        kp[:, :, prefix_real:], vp[:, :, prefix_real:] = float("nan"), float("nan")
        k[:, :, target_real:], v[:, :, target_real:] = float("nan"), float("nan")
        q, kp, vp, k, v = (t.to("tpu") for t in (q, kp, vp, k, v))
        prefix_keys, target_keys = (
            torch.tensor(info, dtype=torch.int32).to("tpu")
            for info in ([_RANK * _HEADS, prefix_real], [0, target_real])
        )
        lazy_attention.register_ops()
        prefix_op, step_op = lazy_attention._PREFIX_OP, lazy_attention._STEP_OP
        with (
            patch.object(lazy_attention, "_PREFIX_OP", wraps=prefix_op) as prefix_spy,
            patch.object(lazy_attention, "_STEP_OP", wraps=step_op) as step_spy,
        ):
            got = lazy_attention.target_attention(
                q, kp, vp, prefix_keys, k, v, target_keys, _SCALE
            )
        self.assertEqual((prefix_spy.call_count, step_spy.call_count), calls)
        tsa._register_ops()
        _, carry = tsa.tpu_ring_attention_step(q, kp, vp, prefix_keys, None, _SCALE)
        ring, _ = tsa.tpu_ring_attention_step(q, k, v, target_keys, carry, _SCALE)
        err, ring_err = (
            (out.cpu().double() - want).abs().max().item() for out in (got, ring)
        )
        peak = want.abs().max().item()
        print(f"max error / peak {err / peak:.2e}, running max {ring_err / peak:.2e}")
        # bf16 output: one rounding step of slack over the running max. NaN fails.
        self.assertLessEqual(err, 1.5 * ring_err + 2**-8 * peak)


if __name__ == "__main__":
    unittest.main()
