# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-H3 VAE's Pallas kernels (minimax_h3/kernels/vae_{linear,attention,fused}.py)
in Pallas interpret mode on the host CPU, against their PyTorch references
(minimax_h3_vae_reference) and float64."""

import functools
import os
import sys
import unittest
from unittest.mock import patch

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
from sglang_tpu.multimodal_gen.minimax_h3.kernels import vae_fused as vf  # noqa: E402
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


def _tables(tokens, rows, rot=48, seed=0):
    """The qkv kernel's [2, rows, 128] tables, two 64-wide heads a row: cos, 1
    past the rotary lanes; sin with rotate_half's sign (-sin below rot / 2,
    sin up to rot), 0 past them; rows past the tokens 0."""
    angles = (
        torch.randn(tokens, rot // 2, generator=torch.Generator().manual_seed(seed)) * 3
    )
    angles = torch.cat([angles] * 2, -1)
    c, s = torch.cos(angles), torch.sin(angles)
    pad = 64 - rot
    c = torch.cat([c, c.new_ones(tokens, pad)], 1)
    s = torch.cat([-s[:, : rot // 2], s[:, rot // 2 :], s.new_zeros(tokens, pad)], 1)
    tables = torch.stack([c, s]).repeat(1, 1, 2)
    return torch.nn.functional.pad(tables, (0, 0, 0, rows - tokens))


def _bits(t):
    return t.half().contiguous().view(torch.int16)


def _block_operands(tokens=300, rows=304, batch=2, heads=4, ffn=512, seed=60):
    """A 256-wide (4 heads of 64) decoder block's fused operands: an f32
    residual (garbage past the tokens), norm weights, fp16 weights and biases
    as bits (qkv bias as rows q, k, v, 0...) and NeoX tables."""
    g = torch.Generator().manual_seed(seed)
    width = heads * 64

    def randn(*shape):
        return torch.randn(*shape, generator=g)

    h = torch.cat(
        [
            randn(batch, tokens, width) * 3,
            torch.full((batch, rows - tokens, width), 1e4),
        ],
        1,
    )
    qkv_bias = (
        (randn(3 * width) * 0.1)
        .half()
        .view(heads, 3, -1)
        .transpose(0, 1)
        .reshape(3, -1)
    )
    return dict(
        h=h,
        norm1=1 + 0.2 * randn(width),
        norm2=1 + 0.2 * randn(width),
        w_qkv=_bits(randn(3 * width, width) * 0.05),
        b_qkv=torch.cat([qkv_bias, qkv_bias.new_zeros(5, width)]).view(torch.int16),
        w_out=_bits(randn(width, width) * 0.05),
        b_out=_bits(randn(1, width) * 0.1),
        w1=_bits(randn(2 * ffn, width) * 0.05),
        b1=_bits(randn(1, 2 * ffn) * 0.1),
        w2=_bits(randn(width, ffn) * 0.05),
        b2=_bits(randn(1, width) * 0.1),
        scale=0.3 + 0.1 * randn(width),
        tables=_tables(tokens, rows, seed=seed),
    )


class TestFusedKernels(CustomTestCase):
    def setUp(self):
        torch.set_num_threads(4)

    def _close(self, got, want, tol, tokens=300):
        got, want = got[:, :tokens].double(), want[:, :tokens].double()
        self.assertTrue(bool(torch.isfinite(got).all()))
        self.assertLess(float((got - want).norm() / want.norm()), tol)

    def test_held_split_is_the_reference_split(self):
        everything = _all_fp16()
        finite = torch.isfinite(everything)
        bits = everything.view(torch.int16)[finite].reshape(-1, 256)
        held = _interpret(vf.split_weight, bits)
        self.assertTrue(torch.equal(held, ref.split_weight(bits)))

    @torch.no_grad()
    def test_kernels_match_the_reference_arithmetic(self):
        o = _block_operands()
        h, tokens = o["h"], 300
        qkv = (h, o["norm1"], o["w_qkv"], o["b_qkv"], o["tables"])
        parts = ref.fused_qkv(*qkv, 1e-5, 1e-5, 24)
        got = _interpret(vf.fused_qkv, *qkv, 1e-5, 1e-5, 24)
        # Held split weights (split_weight) give the kernels' own results bit
        # for bit; the split is the reference's.
        held_qkv, held_w1, held_w2 = (
            _interpret(vf.split_weight, o[name]) for name in ("w_qkv", "w1", "w2")
        )
        self.assertTrue(torch.equal(held_qkv, ref.split_weight(o["w_qkv"])))
        split_qkv = _interpret(
            vf.fused_qkv, *qkv[:2], held_qkv, *qkv[3:], 1e-5, 1e-5, 24
        )
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(split_qkv, got)))
        for i in (0, 2, 4):  # q, k, v: f32 summation order and the rsqrt differ
            self._close(
                got[i].float() + got[i + 1].float(),
                parts[i].float() + parts[i + 1].float(),
                3e-6,
            )

        attention = _interpret(vf.flash_parts, *parts, tokens)
        self._close(attention, ref.flash_parts(*parts, seq=tokens), 1e-5)
        residual = (o["w_out"], o["b_out"], o["scale"], h)
        out = _interpret(vf.fused_residual, attention, *residual)
        self._close(out - h, ref.fused_residual(attention, *residual) - h, 1e-5)

        gate = (h, o["norm2"], o["w1"], o["b1"], 1e-5)
        bits = _interpret(vf.fused_gate, *gate)
        split_gate = _interpret(vf.fused_gate, h, o["norm2"], held_w1, o["b1"], 1e-5)
        self.assertTrue(torch.equal(split_gate, bits))
        want = ref.fused_gate(*gate).view(torch.float16)[:, :tokens].float()
        diff = (bits.view(torch.float16)[:, :tokens].float() - want).abs()
        # One fp16 step, plus the f32 summation-order difference near zero
        # (torch's CPU kernels sum in an order that depends on the vector width).
        self.assertTrue(bool((diff <= want.abs() * 2.0**-10 + 4e-6).all()))
        w2 = (o["w2"], o["b2"], o["scale"], h)
        out = _interpret(vf.fused_residual, bits, *w2)
        self._close(out - h, ref.fused_residual(bits, *w2) - h, 1e-5)
        held = _interpret(vf.fused_residual, bits, held_w2, *w2[1:])
        self.assertTrue(torch.equal(held, out))

    def test_tuned_grids_give_the_default_bits(self):
        """The grid choices tuned on tpu7x move no output bit: the gate's one
        row piece against the default four, and qkv without DMA bounds checks
        (the flash kernel's query blocks: test_query_blocks_move_no_bit)."""
        keys = iter(jax.random.split(jax.random.PRNGKey(7), 64))

        def normal(*shape, scale=1.0):
            return scale * jax.random.normal(next(keys), shape, jnp.float32)

        def bits(*shape, scale=0.02):
            return jax.lax.bitcast_convert_type(
                normal(*shape, scale=scale).astype(jnp.float16), jnp.int16
            )

        with jax.default_device(CPU):
            x, nw = normal(2, 64, 512), 1 + normal(512, scale=0.1)
            gate = (x, nw, bits(2048, 512), bits(1, 2048), 1e-6)
            tuned = _host_bits(vf.fused_gate(*gate, interpret=True))
            with patch.object(vf, "GATE_PIECES", None):
                default = _host_bits(vf.fused_gate(*gate, interpret=True))
            self.assertTrue(np.array_equal(tuned[0], default[0]))

            tables = jnp.stack([jnp.cos(normal(64, 128)), jnp.sin(normal(64, 128))])
            qkv = (x[:1], nw, bits(1536, 512), bits(8, 512), tables, 1e-6, 1e-6, 24)
            checked = _host_bits(vf.fused_qkv(*qkv, interpret=True))
            unchecked = _host_bits(
                vf.fused_qkv(*qkv, bounds_checks=False, interpret=True)
            )
            self.assertTrue(
                all(np.array_equal(a, b) for a, b in zip(checked, unchecked))
            )

    def test_ops_register_with_their_schemas(self):
        try:
            schemas = [str(op._opoverload._schema) for op in vf.ops()]
        except ImportError:
            self.skipTest("torch_tpu is not installed")
        tensors = "(" + ", ".join(["Tensor"] * 6) + ")"
        self.assertTrue(schemas[0].endswith(f"float q, SymInt half) -> {tensors}"))
        self.assertTrue(schemas[1].endswith("Tensor scale, Tensor h) -> Tensor"))
        self.assertTrue(schemas[2].endswith("float eps) -> Tensor"))
        self.assertTrue(schemas[3].endswith("SymInt seq) -> Tensor"))
        self.assertTrue(schemas[4].endswith("(Tensor bits) -> Tensor"))


if __name__ == "__main__":
    unittest.main()
