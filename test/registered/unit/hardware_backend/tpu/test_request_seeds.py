"""Per-request sampling seeds: the seeded race, the batch hooks, the TPU sampler
and the spec worker's seeded acceptance, on CPU."""

import ast
import os
import pkgutil
import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.layers.sampler import Sampler
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.experimental.sampling.sampling_batch_info import (
    HostPaddedSamplingInfo,
)
from sglang_tpu.experimental.speculative import spec_ops
from sglang_tpu.experimental.speculative.chain_verifier import ChainVerifier, SpecOps
from sglang_tpu.experimental.speculative.spec_types import BucketState, SpecState
from sglang_tpu.hooks import request_seeds as hooks
from sglang_tpu.sampler import TpuSampler, sample_seeded_rows
from sglang_tpu.sampling.request_seeds import (
    filter_probs_reference,
    seeded_exponential_race,
    seeded_uniforms,
    unseeded_row_seed,
    user_seed,
)

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

V = 80


def _cpu_filter(probs, top_ks, top_ps, min_ps, **_):
    return filter_probs_reference(probs, top_ks, top_ps, min_ps)


def _info(rows, seeds=None, cls=SamplingBatchInfo, **extra):
    return cls(
        temperatures=torch.ones(rows, 1),
        top_ps=torch.ones(rows),
        top_ks=torch.full((rows,), TOP_K_ALL, dtype=torch.int32),
        min_ps=torch.zeros(rows),
        sampling_seed=seeds,
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=V,
        device="cpu",
        penalizer_orchestrator=MagicMock(is_required=False),
        **extra,
    )


def _req(rid, seed=None):
    return SimpleNamespace(rid=rid, sampling_params=SimpleNamespace(sampling_seed=seed))


def _batch(*reqs, spec=False):
    return SimpleNamespace(
        reqs=list(reqs), spec_algorithm=SimpleNamespace(is_none=lambda: not spec)
    )


def _from_batch(cls, batch, vocab_size, *, sampling_params_on_cpu=False):
    return _info(len(batch.reqs))


def _host_padded(live, seeds=None):
    info = _info(
        4,
        cls=HostPaddedSamplingInfo,
        host_pad_bs=lambda n: 4 if n <= 4 else 8,
        real_batch_size=live,
    )
    if seeds is not None:
        info.set_row_seeds(torch.tensor(seeds))
    return info


class TestSeededRace(unittest.TestCase):
    def test_draws_follow_the_probabilities(self):
        p = torch.tensor([0.5, 0.3, 0.15, 0.05, 0.0])
        n = 40000
        for name, seeds, positions in (
            ("over seeds", torch.arange(n), torch.full((n,), 7)),
            ("over positions", torch.full((n,), 7), torch.arange(n)),
        ):
            with self.subTest(name):
                draws = seeded_exponential_race(p.expand(n, -1), seeds, positions)
                freq = torch.bincount(draws, minlength=5).float() / n
                torch.testing.assert_close(freq[:4], p[:4], atol=0.012, rtol=0)
                self.assertEqual(int(freq[4] * n), 0)

    def test_a_row_depends_only_on_its_seed_position_and_probs(self):
        torch.manual_seed(0)
        probs = torch.softmax(torch.randn(6, V), dim=-1)
        seeds = torch.tensor([3, 3, -9, 2**62, 0, 3])
        positions = torch.tensor([11, 12, 11, 5, 0, 11])
        draws = seeded_exponential_race(probs, seeds, positions)
        order = torch.tensor([5, 2, 0, 4, 1, 3])
        permuted = seeded_exponential_race(probs[order], seeds[order], positions[order])
        self.assertEqual(permuted.tolist(), draws[order].tolist())
        alone = seeded_exponential_race(probs[3:4], seeds[3:4], positions[3:4])
        self.assertEqual(alone.tolist(), draws[3:4].tolist())
        # Another seed or position is another stream.
        streams = {
            tuple(
                seeded_uniforms(torch.tensor([s]), torch.tensor([q]), torch.arange(V))[
                    0
                ].tolist()
            )
            for s, q in ((3, 11), (4, 11), (3, 12), (-3, 11))
        }
        self.assertEqual(len(streams), 4)

    def test_uniforms_stay_inside_the_open_interval(self):
        seeds = torch.tensor([0, -1, 2**63 - 1, -(2**63), user_seed(-5)])
        u = seeded_uniforms(seeds, torch.arange(5), torch.arange(4096))
        self.assertGreater(float(u.min()), 0.0)
        self.assertLess(float(u.max()), 1.0)
        self.assertGreaterEqual(user_seed(-5), 0)

    def test_a_filtered_token_never_wins(self):
        """Seed 7 at these positions hashes one id below Kimi-K3.1's vocabulary
        size into the top uniform bucket; the race still draws a kept token."""
        vocab = 163840
        seeds, positions = torch.full((3,), 7), torch.tensor([102, 219, 394])
        u = seeded_uniforms(seeds, positions, torch.arange(vocab))
        self.assertLess(float(u.max()), 1.0)
        weights = torch.zeros(3, vocab)
        weights[:, 100:120] = torch.linspace(0.1, 1.0, 20)
        draws = seeded_exponential_race(weights, seeds, positions)
        self.assertTrue(((draws >= 100) & (draws < 120)).all(), draws.tolist())

    def test_racing_candidates_by_token_id_draws_the_full_race(self):
        torch.manual_seed(1)
        probs = torch.softmax(torch.randn(8, V) * 2, dim=-1)
        top_p, top_ids = probs.topk(10, dim=-1)
        kept = torch.zeros_like(probs).scatter(1, top_ids, top_p)
        seeds, positions = torch.arange(8) * 977, torch.arange(8) + 40
        full = seeded_exponential_race(kept, seeds, positions)
        chosen = seeded_exponential_race(top_p, seeds, positions, token_ids=top_ids)
        self.assertEqual(
            top_ids.gather(1, chosen[:, None])[:, 0].tolist(), full.tolist()
        )


class TestSeedHooks(unittest.TestCase):
    def test_attaches_seeds_only_to_batches_with_a_seeded_request(self):
        attach = hooks.attach_request_seeds
        info = attach(_from_batch, SamplingBatchInfo, _batch(_req("a"), _req("b")), V)
        self.assertIsNone(info.sampling_seed)
        batch = _batch(_req("a"), _req("b", -5), _req("c", 7))
        seeds = attach(_from_batch, SamplingBatchInfo, batch, V).sampling_seed
        self.assertEqual(seeds.dtype, torch.int64)
        self.assertEqual(int(seeds[0]), unseeded_row_seed("a"))
        self.assertLess(int(seeds[0]), 0)
        self.assertEqual(seeds[1:].tolist(), [user_seed(-5), 7])
        info = attach(
            _from_batch, SamplingBatchInfo, _batch(_req("a", 7), spec=True), V
        )
        self.assertEqual(info.sampling_seed.tolist(), [7])

    def test_merge_fills_and_filter_drops_for_both_info_classes(self):
        for name, make in (
            ("core", lambda live, seeds=None: _info(live, seeds)),
            ("host padded", _host_padded),
        ):
            with self.subTest(name):
                seeded = make(2, torch.tensor([5, 6]) if name == "core" else [5, 6])
                plain = make(1)
                hooks.merge_request_seeds(
                    lambda batch, other: batch.sampling_info.merge_batch(
                        other.sampling_info
                    ),
                    SimpleNamespace(sampling_info=plain, reqs=[_req("running")]),
                    SimpleNamespace(
                        sampling_info=seeded, reqs=[_req("x", 5), _req("y", 6)]
                    ),
                )
                self.assertEqual(len(plain), 3)
                live = plain.sampling_seed[:3]
                self.assertEqual(int(live[0]), unseeded_row_seed("running"))
                self.assertEqual(live[1:].tolist(), [5, 6])
                hooks.filter_request_seeds(
                    SamplingBatchInfo.filter_batch, plain, [0, 2], torch.tensor([0, 2])
                )
                self.assertEqual(plain.sampling_seed[1].item(), 6)
                hooks.filter_request_seeds(
                    SamplingBatchInfo.filter_batch, plain, [0], torch.tensor([0])
                )
                self.assertIsNone(plain.sampling_seed)

    def test_every_rank_gives_an_unseeded_row_the_same_seed(self):
        # Each tensor-parallel rank's scheduler attaches seeds in its own process
        # and draws the row's token on its own; seeds that differ between ranks
        # part their tokens, and a spec worker's accept lengths, which hang them.
        script = textwrap.dedent(
            """
            import sys

            sys.path.insert(0, sys.argv[1])
            from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
            from sglang_tpu.hooks import request_seeds as hooks
            import test_request_seeds as t

            batch = t._batch(t._req("a"), t._req("b", 7), t._req("c"))
            info = hooks.attach_request_seeds(t._from_batch, SamplingBatchInfo, batch, t.V)
            print(info.sampling_seed.tolist())
            """
        )
        here = os.path.dirname(os.path.abspath(__file__))
        ranks = [
            subprocess.run(
                [sys.executable, "-c", script, here],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            for _ in range(2)
        ]
        self.assertEqual(ranks[0], ranks[1])
        seeds = ast.literal_eval(ranks[0])
        self.assertEqual(seeds[1], 7)
        self.assertNotEqual(seeds[0], seeds[2])
        self.assertTrue(seeds[0] < 0 and seeds[2] < 0)

    def test_hook_targets_exist(self):
        for target, _, _ in hooks.hook_specs():
            self.assertTrue(callable(pkgutil.resolve_name(target)), target)


class TestTpuSamplerSeeded(unittest.TestCase):
    def test_tokens_follow_the_row_and_respect_its_filters(self):
        torch.manual_seed(2)
        probs = torch.softmax(torch.randn(4, V) * 2, dim=-1)
        info = _info(4, torch.tensor([11, 12, 11, 13]))
        info.top_ks = torch.tensor([TOP_K_ALL, 3, TOP_K_ALL, 1], dtype=torch.int32)
        info.top_ps = torch.tensor([1.0, 1.0, 0.5, 1.0])
        sampler = object.__new__(TpuSampler)
        # Live-row positions pad to the sampled rows.
        ids, _ = sampler._sample_from_probs(probs, info, torch.tensor([7, 7, 7]), True)
        self.assertEqual(ids.dtype, torch.int32)
        self.assertIn(int(ids[1]), probs[1].topk(3).indices.tolist())
        self.assertEqual(int(ids[3]), int(probs[3].argmax()))
        sorted_p, order = probs[2].sort(descending=True)
        nucleus = order[: int((sorted_p.cumsum(0) - sorted_p < 0.5).sum())]
        self.assertIn(int(ids[2]), nucleus.tolist())
        swapped = _info(2, torch.tensor([12, 11]))
        swapped.top_ks = torch.tensor([3, TOP_K_ALL], dtype=torch.int32)
        again, _ = sampler._sample_from_probs(
            probs[[1, 0]], swapped, torch.tensor([7, 7]), True
        )
        self.assertEqual(again.tolist(), ids[[1, 0]].tolist())

    def test_core_samplers_draw_seeded_rows_as_the_tpu_sampler(self):
        probs = torch.softmax(torch.randn(3, V), dim=-1)
        info = _info(3, torch.tensor([5, 6, 5]))
        positions = torch.tensor([4, 4, 9])
        core = object.__new__(Sampler)
        ids, _ = hooks.sample_seeded_batches(
            Sampler._sample_from_probs, core, probs, info, positions, True
        )
        tpu = object.__new__(TpuSampler)
        want, _ = tpu._sample_from_probs(probs, info, positions, True)
        self.assertEqual(ids.tolist(), want.tolist())
        info.sampling_seed = None
        original = Mock(return_value="unseeded")
        self.assertEqual(
            hooks.sample_seeded_batches(original, core, probs, info, positions, True),
            "unseeded",
        )


class TestSeededAccept(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.bs, self.n = 3, 4
        self.logits = torch.randn(self.bs * (self.n + 1), V) * 3
        self.temps = torch.tensor([0.7, 1.0, 1.3])
        self.top_ks = torch.tensor([TOP_K_ALL, 8, 1], dtype=torch.int32)
        self.top_ps = torch.tensor([0.9, 1.0, 1.0])
        self.min_ps = torch.zeros(3)
        self.seeds = torch.tensor([5, 2**62, -7])
        self.seq_lens = torch.tensor([10, 3, 7])
        patcher = patch.object(spec_ops, "tpu_filter_probs", _cpu_filter)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _targets(self):
        """Each verify row's draw by the TPU sampler at its position."""
        rows = self.bs * (self.n + 1)
        expand = lambda t: t.repeat_interleave(self.n + 1)  # noqa: E731
        info = _info(rows, expand(self.seeds))
        info.top_ks, info.top_ps = expand(self.top_ks), expand(self.top_ps)
        probs = torch.softmax(self.logits / expand(self.temps)[:, None], dim=-1)
        positions = (self.seq_lens[:, None] + torch.arange(self.n + 1)).reshape(-1)
        ids, _ = sample_seeded_rows(probs, info, positions, None)
        return ids.view(self.bs, self.n + 1).long()

    def _accept(self, drafts):
        return spec_ops.accept_drafts_seeded(
            self.logits,
            drafts,
            torch.full((self.bs,), self.n, dtype=torch.int32),
            self.temps,
            self.top_ks,
            self.top_ps,
            self.min_ps,
            self.seeds,
            self.seq_lens,
        )

    def test_emits_the_samplers_draws_whatever_the_drafts(self):
        target = self._targets()
        num_correct, bonus = self._accept(target[:, : self.n])
        self.assertEqual(num_correct.tolist(), [self.n] * self.bs)
        self.assertEqual(bonus.tolist(), target[:, self.n].tolist())
        for miss in range(self.n):
            drafts = target[:, : self.n].clone()
            drafts[:, miss] = (drafts[:, miss] + 1) % V
            num_correct, bonus = self._accept(drafts)
            self.assertEqual(num_correct.tolist(), [miss] * self.bs)
            self.assertEqual(bonus.tolist(), target[:, miss].tolist())

    def test_top_k_candidates_draw_the_full_vocabulary_rule(self):
        self.top_ks = torch.tensor([5, 64, 1], dtype=torch.int32)
        self.top_ps = torch.ones(3)
        drafts = self._targets()[:, : self.n]
        drafts[0, 2] = -1
        top_logits, top_ids = self.logits.topk(spec_ops.TARGET_CANDIDATES, dim=-1)
        expected = self._accept(drafts)
        got = spec_ops.accept_drafts_seeded_top_k(
            top_logits,
            top_ids.to(torch.int32),
            drafts,
            torch.full((self.bs,), self.n, dtype=torch.int32),
            self.temps,
            self.top_ks,
            self.seeds,
            self.seq_lens,
        )
        self.assertEqual([t.tolist() for t in got], [t.tolist() for t in expected])
        self.assertEqual(expected[0][0].item(), 2)

    def test_verifier_routes_seeded_buckets(self):
        rows = self.bs * (self.n + 1)
        ops = SpecOps(
            accept_seeded_step=Mock(return_value=("seeded", None)),
            accept_sampled_step=Mock(return_value=("sampled", None)),
            accept_seeded_top_k_step=Mock(return_value=("seeded top-k", None)),
        )
        draft = SimpleNamespace(
            draft_tokens=torch.zeros(self.bs, self.n, dtype=torch.int64),
            draft_logits=torch.zeros(self.bs, self.n, V),
            num_verify_drafts=torch.full((self.bs,), self.n, dtype=torch.int32),
            draft_candidates=None,
        )
        full = SimpleNamespace(
            has_next_token_global_top_k=False, next_token_logits=self.logits
        )
        top_k = SimpleNamespace(
            has_next_token_global_top_k=True,
            next_token_global_top_k_logits=torch.zeros(
                rows, spec_ops.TARGET_CANDIDATES
            ),
            next_token_global_top_k_token_ids=torch.zeros(
                rows, spec_ops.TARGET_CANDIDATES, dtype=torch.int32
            ),
        )
        for name, output, seeds, expected in (
            ("seeded", full, self.seeds, "seeded"),
            ("unseeded", full, None, "sampled"),
            ("seeded top-k", top_k, self.seeds, "seeded top-k"),
        ):
            with self.subTest(name):
                bucket = BucketState(
                    key=None,
                    state=SpecState(None, self.seq_lens, None, None),
                    live_mask=torch.ones(self.bs, dtype=torch.bool),
                    temperatures=self.temps,
                    top_ks=self.top_ks,
                    top_ps=self.top_ps,
                    min_ps=self.min_ps,
                    sampling_seeds=seeds,
                )
                accept, _ = ChainVerifier(ops=ops).accept(
                    logits_output=output,
                    draft_result=draft,
                    bucket=bucket,
                    num_verify_rows=self.n + 1,
                    rng_step=torch.zeros(1, dtype=torch.int64),
                    threshold_single=1.0,
                    threshold_acc=1.0,
                    block_verification=False,
                )
                self.assertEqual(accept, expected)

    def test_spec_worker_accepts_seeded_batches(self):
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        worker = object.__new__(TpuBlockSpecWorker)
        worker._bsearch_filtering = True
        info = SimpleNamespace(
            logit_bias=None,
            acc_additive_penalties=None,
            acc_scaling_penalties=None,
            penalizer_orchestrator=None,
            has_custom_logit_processor=False,
            sampling_seed=torch.tensor([7, -3]),
        )
        batch = SimpleNamespace(
            has_grammar=False, return_logprob=False, sampling_info=info
        )
        worker._check_supported(batch=batch, pp_proxy_tensors=None)


if __name__ == "__main__":
    unittest.main()
