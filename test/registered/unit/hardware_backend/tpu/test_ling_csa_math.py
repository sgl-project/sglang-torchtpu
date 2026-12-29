# SPDX-License-Identifier: Apache-2.0
"""Ling CSA numerical and raw-ring invariants, using CPU Pallas interpretation."""

import unittest
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
from parameterized import parameterized

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention.pallas.dsa_kpool_topk import quantize_ue8m0, round_bf16_exact
from sglang_tpu.attention.pallas.ling_csa import index_rotary, store_ling_keys

# This CPU test needs the TPU unit lane's pinned JAX and Pallas interpreter.
register_tpu_ci(est_time=25, suite="stage-a-test-tpu-unit", chips=1)


def _torch_rotary(x, coords, inv_freq):
    """Bailing's [T,H,W] VideoRoPE, adjacent input to split-half output."""
    angles = coords.T.float().unsqueeze(-1) * inv_freq
    time, height, width = angles.unbind(1)
    hw = torch.stack((height[:, :24:2], width[:, 1:24:2]), -1).flatten(1)
    phase = torch.cat((hw, time[:, 24:]), -1)
    pairs = x.float()[..., :64].unflatten(-1, (-1, 2))
    rotated = torch.view_as_complex(pairs) * torch.polar(torch.ones_like(phase), phase)
    return torch.cat((rotated.real, rotated.imag, x[..., 64:]), dim=-1).bfloat16()


def _torch_records(key, gate, ape, weight, bias, coords, inv_freq):
    # Upstream Ling: wk is raw. LayerNorm follows (not precedes) pooling.
    weights = (gate.float().view(-1, 4, 128) + ape).softmax(1)
    pooled = (key.float().view(-1, 4, 128) * weights).sum(1).bfloat16()
    norm = torch.nn.functional.layer_norm(pooled.float(), (128,), weight, bias, 1e-6)
    x = _torch_rotary(norm.bfloat16(), coords[:, ::4], inv_freq).float()
    # Butterfly rather than the kernel's dense Sylvester matrix.
    span = 1
    while span < 128:
        a, b = x.reshape(x.shape[0], -1, 2, span).unbind(2)
        x = torch.stack((a + b, a - b), 2).flatten(1)
        span *= 2
    x = (x / 128**0.5).bfloat16().float()
    exp = (x.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448).log2().ceil()
    k = (x / exp.exp2()).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat((k, (exp + 127).byte()), -1).numpy()


class TestLingCSAMath(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(jax.default_device(jax.devices("cpu")[0]))
        generator = torch.Generator().manual_seed(137)
        self.key = torch.randn(48, 128, generator=generator).bfloat16()
        self.gate = torch.randn(48, 128, generator=generator).bfloat16()
        self.ape = torch.randn(4, 128, generator=generator)
        self.weight = torch.randn(128, generator=generator)
        self.bias = torch.randn(128, generator=generator)
        # H/W are signed and need not advance with text positions.
        self.coords = torch.randint(
            -8192, 8192, (3, 48), generator=generator, dtype=torch.int32
        )
        self.coords[0] = torch.arange(48) + 1_000_013
        self.inv = 1.0 / (20_000_000 ** (torch.arange(32).float() / 32))

    def test_bf16_midpoints(self):
        # Even/odd significands, either sign, and a carry into the exponent.
        x = torch.tensor([1 + 1 / 256, 1 + 3 / 256, 2 - 1 / 256])
        x = torch.cat((x, -x))
        rounded = jax.jit(round_bf16_exact)(jnp.asarray(x.numpy()))
        np.testing.assert_array_equal(rounded, x.bfloat16().float().numpy())

    def test_exact_scale_at_fp8_limit(self):
        # log2/exp2 can round up 448 * 2**-15 to the next exponent.
        x = jnp.array([[0.0], [448 * 2**-15], [449 * 2**-15]], jnp.float32)
        values, scales, exponents = jax.jit(partial(quantize_ue8m0, exact_scale=True))(
            x
        )
        np.testing.assert_array_equal(exponents[:, 0], [105, 112, 113])
        np.testing.assert_array_equal(scales[:, 0], [2**-22, 2**-15, 2**-14])
        np.testing.assert_array_equal(values[:, 0].astype(jnp.float32), [0, 448, 224])

    def test_query_rotary(self):
        expected = _torch_rotary(self.key, self.coords, self.inv)
        actual = index_rotary(
            jnp.asarray(self.key.float().numpy()),
            jnp.asarray(self.coords.numpy()),
            jnp.asarray(self.inv.numpy()),
        )
        np.testing.assert_array_equal(np.asarray(actual), expected.float().numpy())

    def test_ragged_paged_prefill(self):
        # Two ragged requests, four touched quads, four unused records, and
        # sentinel data in the padding page. Exercise DMA slot reuse (>2).
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with (
            use_abstract_mesh(mesh),
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()),
        ):
            pages = jnp.array([4, 1, 3, 2], jnp.int32)
            run = jax.jit(partial(store_ling_keys, norm_eps=1e-6, raw_ring_pages_cnt=0))
            _, cache = run(
                jnp.asarray(self.key.float().numpy(), jnp.bfloat16),
                jnp.asarray(self.gate.float().numpy(), jnp.bfloat16),
                *(
                    jnp.asarray(x.numpy())
                    for x in (self.ape, self.weight, self.bias, self.inv, self.coords)
                ),
                jnp.zeros((5, 16, 256), jnp.bfloat16),
                jnp.full((5, 1, 4, 256), 153, jnp.uint8),
                jnp.array([20, 28]),
                pages,
                jnp.array([0, 20, 48]),
                jnp.array([0, 0, 2]),
                jnp.array([0, 0]),
            )
            rows = np.asarray(cache)[[4, 1, 3, 2]].reshape(-1, 256)
            np.testing.assert_array_equal(np.asarray(cache)[0], 153)
            np.testing.assert_array_equal(rows[[5, 6, 7, 15]], 153)
            expected = _torch_records(
                self.key,
                self.gate,
                self.ape,
                self.weight,
                self.bias,
                self.coords,
                self.inv,
            )
            np.testing.assert_array_equal(
                np.concatenate((rows[:5], rows[8:15]))[:, :129], expected
            )

    @parameterized.expand([(1,), (2,), (3,)])
    def test_reclose_across_ring_wrap(self, carry):
        # Keep one padded shape for every call, including idle. Page ids are
        # deliberately nonconsecutive. Page 3 maps to raw ring page 0 again.
        pages = jnp.array([2, 1, 3], jnp.int32)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with (
            use_abstract_mesh(mesh),
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()),
        ):
            raw = jnp.zeros((2, 16, 256), jnp.bfloat16)
            cache = jnp.zeros((4, 1, 4, 256), jnp.uint8)
            run = jax.jit(partial(store_ling_keys, norm_eps=1e-6, raw_ring_pages_cnt=2))

            def step(start, end, reject=False):
                nonlocal raw, cache
                region = slice(start, end)
                x = self.key[region]
                if reject:
                    x = -x
                pad = 24 - len(x)
                values = [
                    torch.nn.functional.pad(y.float(), (0, 0, 0, pad))
                    for y in (x, self.gate[region])
                ]
                coords = torch.nn.functional.pad(self.coords[:, region], (0, pad))
                raw, cache = run(
                    *(jnp.asarray(v.numpy(), jnp.bfloat16) for v in values),
                    *(
                        jnp.asarray(v.numpy())
                        for v in (self.ape, self.weight, self.bias, self.inv, coords)
                    ),
                    raw,
                    cache,
                    jnp.array([end]),
                    pages,
                    jnp.array([0, end - start]),
                    jnp.array([0, 0, int(end > start)]),
                    jnp.array([0]),
                )

            step(0, 16)
            step(16, 28 + carry)
            step(28 + carry, 35, reject=True)
            step(28 + carry, 48)
            step(48, 48)
            records = np.asarray(cache)[[2, 1, 3]].reshape(-1, 256)
            np.testing.assert_array_equal(np.asarray(cache)[0], 0)
            np.testing.assert_array_equal(
                records[:, -12:].copy().view(np.int32), self.coords[:, ::4].T.numpy()
            )
            expected = _torch_records(
                self.key,
                self.gate,
                self.ape,
                self.weight,
                self.bias,
                self.coords,
                self.inv,
            )
            np.testing.assert_array_equal(records[:, :129], expected)


if __name__ == "__main__":
    unittest.main()
