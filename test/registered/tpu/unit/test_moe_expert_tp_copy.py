# SPDX-License-Identifier: Apache-2.0
"""The expert-TP copy of EP-sharded FP8 experts must give the EP path's MoE output.

sglang_tpu/moe/small_batch_expert_tp.py serves a call from every rank's slice of
every expert instead of the rank's own whole experts; the TP group's sum then
completes either. On one device this sums the production fused-MoE call over the
simulated ranks of both layouts, at a decode size (moe_ring on the copy) and a
prefill size (gmm_v2 and the combine on the copy), and checks that a copy built
with the ranks' slices swapped is caught.
"""

import unittest

import torch
from parameterized import parameterized

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.moe.pallas import fused_moe_op  # noqa: F401  (needs torch_tpu)

    _HAS_TPU = any(d.platform == "tpu" for d in jax.devices())
except Exception:  # pragma: no cover - host without the TPU stack
    _HAS_TPU = False

register_tpu_ci(est_time=240, suite="stage-a-test-tpu-unit", chips=1)

# 8 ranks of 4 experts; each rank's expert-TP slice is 2048 / 8 = 256 wide.
WORLD, E_LOCAL, HIDDEN, INTER, TOPK, LIMIT = 8, 4, 1024, 2048, 8, 10.0
E = WORLD * E_LOCAL


def _to_jax(t: torch.Tensor):
    if t.dtype == torch.float8_e4m3fn:
        raw = jnp.asarray(t.view(torch.uint8).numpy())
        return jax.lax.bitcast_convert_type(raw, jnp.float8_e4m3fn)
    return jnp.asarray(t.numpy())


def _experts():
    g = torch.Generator().manual_seed(0)
    w13 = (torch.randn(E, HIDDEN, 2 * INTER, generator=g) * 0.5).to(torch.float8_e4m3fn)
    w2 = (torch.randn(E, INTER, HIDDEN, generator=g) * 0.5).to(torch.float8_e4m3fn)
    s13 = torch.rand(E, 1, 1, 2 * INTER, generator=g) * 9e-3 + 1e-3
    s2 = torch.rand(E, 1, 1, HIDDEN, generator=g) * 9e-3 + 1e-3
    return w13, s13, w2, s2


def _copy(experts, rank, slice_rank=None):
    """Rank ``rank``'s copy, built as the server builds it from the gathered EP
    tensors; ``slice_rank`` overrides which slice it takes (a fault)."""
    from sglang_tpu.moe import small_batch_expert_tp as etp

    layer = torch.nn.Module()
    w13, s13, w2, s2 = experts
    window = slice(rank * E_LOCAL, (rank + 1) * E_LOCAL)
    for name, t in zip(etp._EP_NAMES, (w13, s13, w2, s2)):
        setattr(layer, name, torch.nn.Parameter(t[window], requires_grad=False))
    where = {
        t[i].view(torch.uint8).numpy().tobytes(): (name, i)
        for name, t in zip(etp._EP_NAMES, (w13, s13, w2, s2))
        for i in range(rank * E_LOCAL, (rank + 1) * E_LOCAL)
    }
    full = dict(zip(etp._EP_NAMES, experts))

    def gather(local):
        """Finds the tensor and rows ``local`` holds by its first row's bytes."""
        name, i = where[local[0].contiguous().view(torch.uint8).numpy().tobytes()]
        c0 = i - rank * E_LOCAL
        p = full[name]
        blocks = p.view(WORLD, E_LOCAL, *p.shape[1:])[:, c0 : c0 + local.shape[0]]
        return blocks.reshape(-1, *p.shape[1:])

    return etp.build_expert_tp_copy(
        layer, gather, rank if slice_rank is None else slice_rank, WORLD, 1 << 26
    )


def _moe(x, ids, wts, w13, s13, w2, s2, **kw):
    from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

    out = _fused_moe_jax(
        x,
        w13,
        w2,
        wts,
        ids,
        s13,
        s2,
        None,
        None,
        topk=TOPK,
        activation_name=f"silu_and_mul_clamp:{LIMIT}",
        permute_dense_threshold=512,
        **kw,
    )
    return np.asarray(out, np.float32)


@unittest.skipUnless(_HAS_TPU, "requires a JAX TPU backend")
class TestExpertTpCopyMatchesEp(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.experts = _experts()
        cls.ep = [
            [_to_jax(t[r * E_LOCAL : (r + 1) * E_LOCAL]) for t in cls.experts]
            for r in range(WORLD)
        ]
        cls.tp = [[_to_jax(t) for t in _copy(cls.experts, r)] for r in range(WORLD)]

    def _batch(self, tokens):
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(tokens), 3)
        x = (jax.random.normal(k1, (tokens, HIDDEN)) * 3).astype(jnp.bfloat16)
        ids = jnp.stack(
            [jax.random.permutation(k, E)[:TOPK] for k in jax.random.split(k2, tokens)]
        ).astype(jnp.int32)
        wts = jax.nn.softmax(jax.random.normal(k3, (tokens, TOPK))).astype(jnp.bfloat16)
        return x, ids, wts

    def _ep_sum(self, x, ids, wts):
        return sum(
            _moe(
                x,
                ids,
                wts,
                *self.ep[r],
                global_num_experts=E,
                expert_group_offset=r * E_LOCAL,
            )
            for r in range(WORLD)
        )

    @staticmethod
    def _rel(got, want):
        return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))

    # 16 tokens: moe_ring on the copy; 1024: gmm_v2 and the combine.
    @parameterized.expand([(16,), (1024,)])
    def test_rank_sum_matches_ep(self, tokens):
        x, ids, wts = self._batch(tokens)
        want = self._ep_sum(x, ids, wts)
        got = sum(_moe(x, ids, wts, *self.tp[r]) for r in range(WORLD))
        # fp8 requantization of gemm2's input over the rank's 256-column slice
        # instead of 512 columns of the whole intermediate, and bf16 partials.
        self.assertLess(self._rel(got, want), 0.05)

    @parameterized.expand([(16,), (1024,)])
    def test_swapped_slices_are_caught(self, tokens):
        x, ids, wts = self._batch(tokens)
        want = self._ep_sum(x, ids, wts)
        swapped = [_copy(self.experts, r, slice_rank=(r + 1) % WORLD) for r in (0, 1)]
        got = sum(_moe(x, ids, wts, *self.tp[r]) for r in range(2, WORLD))
        got = got + sum(_moe(x, ids, wts, *[_to_jax(t) for t in c]) for c in swapped)
        self.assertGreater(self._rel(got, want), 0.2)


if __name__ == "__main__":
    unittest.main()
