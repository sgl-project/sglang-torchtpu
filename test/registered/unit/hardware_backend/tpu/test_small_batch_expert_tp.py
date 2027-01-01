"""CPU contract for the expert-TP copy of EP-sharded routed experts.

sglang_tpu/moe/small_batch_expert_tp.py builds, on every rank of an EP == TP
group, the expert-TP slices of every expert from the ranks' EP shards. These
tests simulate the group on CPU and check that each rank's copy is the FusedMoE
TP layout of the global experts, that the ranks' partial MoE outputs sum to the
same result through either layout, and that a wrong all-gather block is caught.
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from parameterized import parameterized

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.moe import small_batch_expert_tp as etp

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

WORLD, E_LOCAL, K, N, H = 4, 3, 16, 8, 12


def _global_experts(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    e = WORLD * E_LOCAL
    return SimpleNamespace(
        w13=torch.randn(e, K, 2 * N, generator=g, dtype=torch.float64),
        w13_scale=torch.rand(e, 1, 1, 2 * N, generator=g, dtype=torch.float64) + 0.5,
        w2=torch.randn(e, N, H, generator=g, dtype=torch.float64),
        w2_scale=torch.rand(e, 1, 1, H, generator=g, dtype=torch.float64) + 0.5,
    )


def _ep_layer(experts, rank: int):
    window = slice(rank * E_LOCAL, (rank + 1) * E_LOCAL)
    return SimpleNamespace(
        w13_weight=experts.w13[window],
        w13_weight_scale=experts.w13_scale[window],
        w2_weight=experts.w2[window],
        w2_weight_scale=experts.w2_scale[window],
    )


def _row_key(row: torch.Tensor) -> bytes:
    return row.contiguous().view(torch.uint8).numpy().tobytes()


def _gather_from(layers, rank):
    """A gather over the simulated ranks: finds which tensor and expert rows of
    ``layers[rank]`` the chunk ``local`` holds (by its first row's bytes), and
    concatenates those rows of every rank."""
    where = {
        _row_key(t[i]): (name, i)
        for name, t in vars(layers[rank]).items()
        for i in range(t.shape[0])
    }

    def gather(local):
        name, c0 = where[_row_key(local[0])]
        c1 = c0 + local.shape[0]
        return torch.cat([getattr(l, name)[c0:c1] for l in layers], dim=0)

    return gather


def _copies(experts, chunk_bytes=etp._GATHER_CHUNK_BYTES):
    layers = [_ep_layer(experts, r) for r in range(WORLD)]
    copies = []
    for r, layer in enumerate(layers):
        gather = _gather_from(layers, r)
        copies.append(etp.build_expert_tp_copy(layer, gather, r, WORLD, chunk_bytes))
    return layers, copies


# Gathered bytes per chunk: one expert of w13 per chunk, two, and the whole layer.
_W13_EXPERT_BYTES = WORLD * K * 2 * N * 8
_CHUNKS = [(1,), (2 * _W13_EXPERT_BYTES,), (1 << 30,)]


def _moe(x, ids, weights, w13, w13_scale, w2, w2_scale, first_expert: int):
    """sum_k weights[t,k] * down(silu(gate) * up) over the pairs whose expert is in
    [first_expert, first_expert + len(w13)), with channelwise scales."""
    out = torch.zeros(x.shape[0], w2.shape[-1], dtype=x.dtype)
    n = w13.shape[-1] // 2
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k]) - first_expert
            if not 0 <= e < w13.shape[0]:
                continue
            h = x[t] @ w13[e] * w13_scale[e, 0, 0]
            a = F.silu(h[:n]) * h[n:]
            out[t] += weights[t, k] * (a @ w2[e] * w2_scale[e, 0, 0])
    return out


class TestExpertTpCopy(CustomTestCase):
    @parameterized.expand(
        [(rank, chunk) for rank in range(WORLD) for (chunk,) in _CHUNKS]
    )
    def test_copy_is_the_fused_moe_tp_layout(self, rank, chunk_bytes):
        experts = _global_experts()
        copy = _copies(experts, chunk_bytes)[1][rank]
        s = N // WORLD
        cols = list(range(rank * s, (rank + 1) * s))
        cols += [N + c for c in cols]
        torch.testing.assert_close(copy.w13, experts.w13[..., cols], rtol=0, atol=0)
        torch.testing.assert_close(
            copy.w13_scale, experts.w13_scale[..., cols], rtol=0, atol=0
        )
        torch.testing.assert_close(
            copy.w2, experts.w2[:, rank * s : (rank + 1) * s], rtol=0, atol=0
        )
        torch.testing.assert_close(copy.w2_scale, experts.w2_scale, rtol=0, atol=0)

    @parameterized.expand(_CHUNKS)
    def test_rank_sums_match_the_ep_rank_sums(self, chunk_bytes):
        experts = _global_experts(1)
        layers, copies = _copies(experts, chunk_bytes)
        g = torch.Generator().manual_seed(2)
        x = torch.randn(5, K, generator=g, dtype=torch.float64)
        ids = torch.stack(
            [torch.randperm(WORLD * E_LOCAL, generator=g)[:4] for _ in range(5)]
        )
        weights = torch.rand(5, 4, generator=g, dtype=torch.float64)
        ep = sum(
            _moe(
                x,
                ids,
                weights,
                l.w13_weight,
                l.w13_weight_scale,
                l.w2_weight,
                l.w2_weight_scale,
                r * E_LOCAL,
            )
            for r, l in enumerate(layers)
        )
        tp = sum(_moe(x, ids, weights, *c, 0) for c in copies)
        torch.testing.assert_close(tp, ep, rtol=1e-12, atol=1e-12)


class _Group:
    """One rank of a simulated group: all_reduce sums every rank's own table row."""

    def __init__(self, locals_, rank):
        self._locals = locals_
        self.world_size = len(locals_)
        self.rank_in_group = rank

    def all_reduce(self, table):
        total = torch.zeros_like(table)
        for r, local in enumerate(self._locals):
            total[r] = etp._fingerprint(local)
        return total


class TestGatherCheck(CustomTestCase):
    def _locals(self):
        g = torch.Generator().manual_seed(3)
        return [
            (torch.randn(E_LOCAL, 64, 96, generator=g) * 100).to(torch.float8_e4m3fn)
            for _ in range(WORLD)
        ]

    @parameterized.expand([(rank,) for rank in range(WORLD)])
    def test_correct_gather_passes(self, rank):
        locals_ = self._locals()
        gathered = torch.cat(locals_, dim=0)
        etp._check_gathered(_Group(locals_, rank), locals_[rank], gathered)

    def test_wrong_block_is_caught(self):
        locals_ = self._locals()
        blocks = list(locals_)
        # A peer's block replaced by this rank's own, as a broken gather returns.
        blocks[2] = locals_[0]
        gathered = torch.cat(blocks, dim=0)
        with self.assertRaisesRegex(RuntimeError, r"ranks \[2\]"):
            etp._check_gathered(_Group(locals_, 0), locals_[0], gathered)


class TestSelection(CustomTestCase):
    def test_small_calls_take_the_copy_and_large_keep_ep(self):
        layer = torch.nn.Module()
        self.assertIsNone(etp.expert_tp_weights_for(layer, 8))
        for name in etp._COPY_ATTRS:
            layer.register_buffer(name, torch.zeros(1), persistent=False)
        limit = etp.envs.SGLANG_TPU_MOE_EXPERT_TP_COPY_MAX_TOKENS.get()
        self.assertIsNotNone(etp.expert_tp_weights_for(layer, limit))
        self.assertIsNone(etp.expert_tp_weights_for(layer, limit + 1))
        self.assertNotIn(etp._COPY_ATTRS[0], layer.state_dict())

    def test_expert_tp_only_layers_take_it_for_every_call(self):
        layer = torch.nn.Module()
        for name in etp._COPY_ATTRS:
            layer.register_buffer(name, torch.zeros(1), persistent=False)
        layer.tpu_expert_tp_only = True
        self.assertIsNotNone(etp.expert_tp_weights_for(layer, 1 << 20))


if __name__ == "__main__":
    unittest.main()
