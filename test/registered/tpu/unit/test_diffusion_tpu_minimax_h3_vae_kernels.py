# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-H3 VAE's Pallas kernels (minimax_h3/kernels/vae_linear.py's
pieces, vae_attention.py) in Pallas interpret mode on the host CPU, against
their PyTorch references (minimax_h3_vae_reference) and float64."""

import functools
import os
import sys
import unittest

# Host-CPU tests: in the TPU image JAX would otherwise select the TPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
# sglang_tpu from the checkout where it is not installed.
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

import minimax_h3_vae_reference as ref  # noqa: E402

from sglang_tpu.multimodal_gen.minimax_h3.kernels import (  # noqa: E402
    vae_attention as fa,
)
from sglang_tpu.multimodal_gen.minimax_h3.kernels import vae_linear as vl  # noqa: E402

CPU = jax.devices("cpu")[0]


def _all_fp16() -> torch.Tensor:
    """Every fp16 bit pattern."""
    return (
        torch.arange(-(2**15), 2**15, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.float16)
    )


def _rel_l2(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def _jax(t: torch.Tensor):
    """A torch tensor as a JAX array on the CPU (bf16 crosses as f32)."""
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


def _torch(a) -> torch.Tensor:
    if a.dtype == jnp.bfloat16:
        return torch.from_numpy(np.asarray(a.astype(jnp.float32))).bfloat16()
    return torch.from_numpy(np.asarray(a))


def _interpret(fn, *args, **kwargs):
    """``fn`` in Pallas interpret mode on torch tensors (others as they are)."""
    args = [_jax(a) if isinstance(a, torch.Tensor) else a for a in args]
    with jax.default_device(CPU):
        out = fn(*args, interpret=True, **kwargs)
    return tuple(map(_torch, out)) if isinstance(out, tuple) else _torch(out)


def _host_bits(out) -> list[np.ndarray]:
    return [
        np.asarray(o).view({2: np.uint16, 4: np.uint32}[o.dtype.itemsize])
        for o in jax.tree.leaves(out)
    ]


def _qkv(batch=1, tokens=1797, heads=4, seed=0):
    """fp16 q/k/v [batch, tokens, heads * 64]: seed 0 at the default shape
    draws the TPU precision probe's plain normal inputs; other seeds draw
    decoder-like ones (q/k RMS-normalized per head, as the H3 decoder's
    parameter-free RMSNorm leaves them, correlated across heads)."""
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    if seed == 0:
        randn(512, 2048), randn(1024, 2048), randn(1024)
        q, k, v = (randn(batch, tokens, heads, 64).half() for _ in range(3))
    else:

        def rms(t):
            return (t / t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()).half()

        shared = randn(1, tokens, 1, 64) * 2
        q = rms(randn(batch, tokens, heads, 64) * 3 + shared)
        k = rms(randn(batch, tokens, heads, 64) * 3 + shared)
        v = (randn(batch, tokens, heads, 64) * 0.5).half()
    return [t.reshape(batch, tokens, heads * 64) for t in (q, k, v)]


def _parts(*tensors):
    """fp16 tensors -> their bf16 parts (hi, lo, hi, lo, ...)."""
    return [p.bfloat16() for t in tensors for p in ref.bf16_parts(t.float())]


def _exact_attention(q, k, v, heads):
    """float64 softmax(q k^T / 8) v in the [batch, tokens, heads * 64] layout."""
    batch, tokens, _ = q.shape
    q, k, v = (
        t.double().view(batch, tokens, heads, 64).transpose(1, 2) for t in (q, k, v)
    )
    out = torch.softmax(q @ k.transpose(-1, -2) / 8.0, -1) @ v
    return out.transpose(1, 2).reshape(batch, tokens, heads * 64)


def _tpu_fp16_attention(q, k, v, heads):
    """torch_tpu's fp16 SDPA (math path) as its roundings: scores to fp16,
    s - max to fp16, float32 exp and sum, P to fp16, P V to fp16. Reproduces
    the TPU precision probe's 6.63e-4 on _qkv's seed-0 inputs."""

    def r16(t):
        return t.half().double()

    batch, tokens, _ = q.shape
    q, k, v = (
        t.double().view(batch, tokens, heads, 64).transpose(1, 2) for t in (q, k, v)
    )
    s = r16(q @ k.transpose(-1, -2) / 8.0)
    e = torch.exp(r16(s - s.amax(-1, keepdim=True)))
    out = r16(r16(e / e.sum(-1, keepdim=True)) @ v)
    return out.transpose(1, 2).reshape(batch, tokens, heads * 64)


class TestCodecAndSplit(CustomTestCase):
    def test_codec_is_exact(self):
        everything = _all_fp16()
        bits = jnp.asarray(everything.view(torch.int16).numpy()).astype(jnp.int32)
        decoded = torch.from_numpy(np.asarray(jax.jit(vl.decode_fp16)(bits)))
        same = decoded.view(torch.int32) == everything.float().view(torch.int32)
        self.assertTrue(bool((same | (decoded.isnan() & everything.isnan())).all()))
        finite = everything[torch.isfinite(everything)].float().unique()
        mid = (finite[:-1].double() + finite[1:].double()).div(2).float()
        values = torch.cat(
            [
                finite,
                mid,
                torch.nextafter(mid, torch.tensor(float("inf"))),
                torch.nextafter(mid, torch.tensor(float("-inf"))),
                torch.tensor([65519.996, 65520.0, 1e30, float("inf"), 2.0**-25]),
                -torch.tensor([65520.0, float("inf"), 2.0**-25, 3 * 2.0**-26]),
            ]
        )
        encoded = np.asarray(jax.jit(vl.encode_fp16)(jnp.asarray(values.numpy())))
        expected = values.half().view(torch.int16).numpy().astype(np.int32) & 0xFFFF
        np.testing.assert_array_equal(encoded & 0xFFFF, expected)
        nan = np.asarray(jax.jit(vl.encode_fp16)(jnp.asarray([np.nan], jnp.float32)))
        self.assertEqual(int(nan[0]) & 0x7E00, 0x7E00)

    def test_split_is_exact_for_every_fp16_value(self):
        everything = _all_fp16()
        finite = torch.isfinite(everything)
        jhi, jlo = jax.jit(vl.split_bf16)(jnp.asarray(everything.float().numpy()))
        jhi = torch.from_numpy(np.asarray(jhi.astype(jnp.float32)))
        jlo = torch.from_numpy(np.asarray(jlo.astype(jnp.float32)))
        hi, lo = ref.bf16_parts(everything.float())
        # The kernels' split and the references' agree bit for bit; hi + lo is
        # the value (subnormals included), hi its bf16 rounding.
        self.assertTrue(torch.equal(jhi[finite], hi[finite]))
        self.assertTrue(torch.equal(jlo[finite], lo[finite]))
        self.assertTrue(torch.equal((jhi + jlo)[finite], everything.float()[finite]))
        self.assertTrue(torch.equal(jhi[finite], everything[finite].bfloat16().float()))
        subnormal = finite & (everything != 0) & (everything.abs() < 2.0**-14)
        self.assertGreater(int(jlo[subnormal].count_nonzero()), 0)
        # A non-finite value keeps a non-finite high part.
        self.assertFalse(bool(torch.isfinite(jhi[~finite]).any()))


class TestFlashAttention(CustomTestCase):
    def setUp(self):
        torch.set_num_threads(4)

    def test_matches_the_reference_arithmetic(self):
        # Odd token counts: padded key rows and a ragged last query block.
        for batch, tokens, heads, seed, blocks in (
            (2, 300, 4, 3, 1),
            (1, 1797, 4, 0, 2),
            (1, 1797, 2, 4, 3),
        ):
            q, k, v = _qkv(batch, tokens, heads, seed)
            parts = _parts(q, k, v)
            call = functools.partial(
                fa.flash_call, batch, tokens, heads, rows=tokens, blocks=blocks
            )
            kernel = _interpret(
                lambda *p, interpret: call(interpret=interpret)(*p), *parts
            )
            want = ref.flash_parts(*parts)
            self.assertTrue(bool(torch.isfinite(kernel).all()))
            # Differences are float32 summation order: one fp16 step at most
            # once rounded, or float32 noise next to zero.
            ours, theirs = kernel.half().float(), want.half().float()
            self.assertGreater(float((ours == theirs).float().mean()), 0.98)
            step = (torch.finfo(torch.float16).eps * theirs.abs()).clamp_min(1e-5)
            self.assertTrue(bool(((ours - theirs).abs() <= step).all()))
            exact = _exact_attention(q, k, v, heads)
            # One fp16 rounding of the exact result, up to float32 sums.
            self.assertLess(
                _rel_l2(kernel.half(), exact), 1.002 * _rel_l2(exact.half(), exact)
            )
            if seed == 0:
                # torch_tpu's fp16 SDPA rounds scores and probabilities.
                tpu = _rel_l2(_tpu_fp16_attention(q, k, v, heads), exact)
                self.assertAlmostEqual(tpu, 6.63e-4, delta=0.01e-4)
                self.assertLess(_rel_l2(kernel.half(), exact), 0.4 * tpu)

    def test_query_blocks_move_no_bit(self):
        keys = iter(jax.random.split(jax.random.PRNGKey(7), 8))
        with jax.default_device(CPU):
            parts = [
                jax.random.normal(next(keys), (2, 64, 256), jnp.float32).astype(
                    jnp.bfloat16
                )
                for _ in range(6)
            ]
            outs = [
                _host_bits(
                    fa.flash_call(2, 60, 4, rows=64, blocks=b, interpret=True)(*parts)
                )
                for b in (1, 2, 4)
            ]
        self.assertTrue(all(np.array_equal(o[0], outs[0][0]) for o in outs))

    def test_ignores_what_padding_holds(self):
        q, k, v = _qkv(1, 200, 2, 5)
        parts = [_jax(p) for p in _parts(q, k, v)]
        # 200 tokens in 256 rows, NaN in the rows past them (queries and
        # keys), as a unit's 1,797 tokens sit in 1,800 rows; the second query
        # block holds tokens and padding.
        padded = [
            jnp.pad(
                p.astype(jnp.float32), ((0, 0), (0, 56), (0, 0)), constant_values=np.nan
            ).astype(jnp.bfloat16)
            for p in parts
        ]
        with jax.default_device(CPU):
            call = fa.flash_call(1, 200, 2, rows=200, blocks=2, interpret=True)
            out = np.asarray(call(*parts))
            call = fa.flash_call(1, 200, 2, rows=256, blocks=2, interpret=True)
            out_nan = np.asarray(call(*padded))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_array_equal(out_nan[:, :200], out)
        exact = _exact_attention(q, k, v, 2).numpy()
        self.assertLess(np.abs(out - exact).max(), 2e-3)


if __name__ == "__main__":
    unittest.main()
