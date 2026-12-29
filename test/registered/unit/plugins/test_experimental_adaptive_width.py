"""CPU contracts for the chain spec worker's batch-size-routed verify width (spec off at large batches)."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import attention_pallas_rpa_base
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.compilation.chain_compile_policy import (
    TpuChainSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.speculative import (
    adaptive_width,
    base_spec_worker,
    chain_spec_worker,
    spec_ops,
)
from sglang_tpu.experimental.speculative.adaptive_width import AdaptiveVerifyWidth
from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
from sglang_tpu.experimental.speculative.chain_spec_worker import TpuChainSpecWorker
from sglang_tpu.experimental.speculative.spec_ops import (
    TARGET_CANDIDATES,
    accept_bonus_greedy_step,
    accept_bonus_greedy_top_k_step,
    accept_bonus_target_only_step,
    accept_greedy_step,
    accept_greedy_top_k_step,
    accept_target_only_step,
    finalize_accept,
    finalize_bonus,
)
from sglang_tpu.experimental.speculative.spec_types import (
    BucketState,
    CommitResult,
    SpecState,
    TpuSpecVerifyInput,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BUCKETS = (1, 2, 4, 8, 16, 32, 48, 64)


def _config(slots: dict[str, list[int]]) -> str:
    """A core adaptive config file with the given candidate steps per batch-size slot."""
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump({bs: {"candidate_steps": steps} for bs, steps in slots.items()}, f)
    return path


def _router(slots: dict[str, list[int]], num_drafts: int = 5) -> AdaptiveVerifyWidth:
    return AdaptiveVerifyWidth(
        buckets=BUCKETS, num_drafts=num_drafts, cfg_path=_config(slots)
    )


def _chain_worker(router: AdaptiveVerifyWidth | None) -> TpuChainSpecWorker:
    """A TpuChainSpecWorker carrying only the attributes the tested methods read."""
    worker = object.__new__(TpuChainSpecWorker)
    worker.device = "cpu"
    worker.num_drafts = 5
    worker.num_verify_rows = 6
    worker._adaptive_width = router
    return worker


def _joint_filter(probs, top_ks, top_ps, min_ps, **need):
    """tpu_filter_probs for top_k only: keep the top_k largest of each row."""
    del top_ps, min_ps, need
    ranks = probs.argsort(dim=-1, descending=True).argsort(dim=-1)
    return torch.where(ranks < top_ks[:, None], probs, 0.0)


def _fail_on_empty(name, fn):
    def call(*args, **kwargs):
        for value in (*args, *kwargs.values()):
            if isinstance(value, torch.Tensor) and value.numel() == 0:
                raise AssertionError(f"{name} got a zero-sized {tuple(value.shape)}")
        return fn(*args, **kwargs)

    return call


def _verify_input(seq_lens: list[int], padded_bs: int) -> TpuSpecVerifyInput:
    live = torch.tensor(seq_lens, dtype=torch.int64)
    pool_rows = torch.arange(1, len(seq_lens) + 1, dtype=torch.int64)
    window = 12
    # Slot of position p in pool row r: 100 * r + p.
    candidates = (
        pool_rows[:, None] * 100 + live[:, None] + torch.arange(window)[None, :]
    )
    candidates_pad = torch.nn.functional.pad(
        candidates, (0, 0, 0, padded_bs - len(seq_lens))
    )
    committed_pad = torch.nn.functional.pad(live, (0, padded_bs - len(seq_lens)))
    return TpuSpecVerifyInput(
        verify_plan=torch.cat([candidates_pad, committed_pad[:, None]], dim=1),
        verify_cache_candidates_cpu=candidates,
        req_pool_indices=torch.nn.functional.pad(
            pool_rows, (0, padded_bs - len(seq_lens))
        ),
        req_pool_indices_cpu=torch.nn.functional.pad(
            pool_rows, (0, padded_bs - len(seq_lens))
        ),
        seq_lens_cpu=live,
        host_len_slack=6,
        future_indices=None,
    )


class TestAdaptiveVerifyWidth(CustomTestCase):
    def test_buckets_above_the_threshold_verify_only_the_bonus_row(self):
        """MTP up to 4 requests, none from the bucket 5-8 pads to; each bucket
        warms only the width it runs."""
        router = _router({"1": [5], "5": [0]})
        self.assertEqual(
            router.widths_by_bucket,
            {
                1: (6,),
                2: (6,),
                4: (6,),
                8: (1,),
                16: (1,),
                32: (1,),
                48: (1,),
                64: (1,),
            },
        )
        self.assertEqual(router.widths, (1, 6))
        self.assertEqual([router.width(pbs) for pbs in BUCKETS], [6] * 3 + [1] * 5)

    def test_slot_with_two_candidates_warms_both_widths(self):
        router = _router({"1": [5], "8": [0, 5], "16": [0]})
        self.assertEqual(router.widths_by_bucket[8], (1, 6))
        self.assertEqual(router.widths_by_bucket[16], (1,))
        self.assertIn(router.width(8), (1, 6))

    def test_intermediate_draft_counts_route_by_bucket(self):
        """The fused draft chain compiles per (bucket, width): fewer drafts at
        larger buckets, none past the last slot."""
        router = _router({"1": [5], "3": [2], "5": [1], "33": [0]})
        self.assertEqual(
            [router.widths_by_bucket[pbs] for pbs in BUCKETS],
            [(6,), (6,), (3,), (2,), (2,), (2,), (1,), (1,)],
        )
        self.assertEqual(router.widths, (1, 2, 3, 6))
        self.assertEqual(
            [router.width(pbs) for pbs in BUCKETS], [6, 6, 3, 2, 2, 2, 1, 1]
        )

    def test_draft_counts_past_num_drafts_are_rejected(self):
        with self.assertRaises(NotImplementedError):
            _router({"1": [5], "8": [6]})

    def test_off_without_speculative_adaptive(self):
        spec = SimpleNamespace(speculative_adaptive=False)
        with patch.object(adaptive_width, "get_spec", return_value=spec):
            self.assertIsNone(
                adaptive_width.adaptive_verify_width(buckets=BUCKETS, num_drafts=5)
            )

    def test_compile_policy_warms_each_bucket_at_its_widths(self):
        """Target verify and draft rows compile per (bucket, width); the fused
        draft chain only where the bucket drafts."""
        policy = object.__new__(TpuChainSpecDecodeCompilePolicyMixin)
        policy.b_bucketer = SimpleNamespace(buckets=list(BUCKETS))
        policy.draft_token_num = 6
        policy._widths_by_bucket = None
        spec = SimpleNamespace(
            speculative_adaptive=True,
            speculative_adaptive_config=_config({"1": [5], "5": [0]}),
        )
        with patch.object(adaptive_width, "get_spec", return_value=spec):
            self.assertEqual(
                [(bs, policy.verify_widths_at(bs)) for bs in BUCKETS],
                [(bs, (6,) if bs <= 4 else (1,)) for bs in BUCKETS],
            )
        warmed = []
        policy.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(name="EAGLE"), device="cpu"
        )
        policy._precompile_shapes = lambda desc, items, run: warmed.extend(items)
        policy._precompile_fused_draft(lambda bs, sampled, width: None)
        self.assertEqual(
            warmed, [(bs, 6, s) for bs in (1, 2, 4) for s in (False, True)]
        )
        warmed.clear()
        policy._precompile_draft_rows(
            None, target_feature_size=8, dsa_seed_topk_width=None
        )
        self.assertEqual(warmed, [(bs, 6 if bs <= 4 else 1) for bs in BUCKETS])
        info = policy.verify_spec_info_at(1)
        self.assertEqual((info.draft_token_num, info.num_tokens_per_req), (1, 1))

    def test_one_row_verify_plans_attention_as_decode(self):
        def batch(width):
            return SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=SimpleNamespace(num_tokens_per_req=width),
            )

        self.assertTrue(attention_pallas_rpa_base._is_single_row_verify(batch(1)))
        self.assertFalse(attention_pallas_rpa_base._is_single_row_verify(batch(6)))


class TestChainStepWithoutDrafts(CustomTestCase):
    def test_worker_routes_each_bucket_and_warms_only_its_width(self):
        worker = _chain_worker(_router({"1": [5], "5": [0]}))
        self.assertEqual(worker.verify_cases([4, 8]), [(6, 4), (1, 8)])
        self.assertEqual(worker.step_verify_width(4), 6)
        self.assertEqual(worker.step_verify_width(8), 1)
        self.assertEqual(worker.verify_widths(), (1, 6))
        fixed = _chain_worker(None)
        self.assertEqual(fixed.step_verify_width(64), 6)
        self.assertEqual(fixed.verify_cases([4, 8]), [(6, 4), (6, 8)])

    def test_step_across_the_threshold_keeps_positions_slots_and_draft_rows(self):
        """At bucket 8 the step verifies [r] at position n into its first window
        slot, commits it to the draft, and the scheduler reads stride 1."""
        worker = _chain_worker(_router({"1": [5], "5": [0]}))
        worker._target_has_linear_attn = False
        seen = {}
        vocab = 11
        seq_lens = [7, 30, 2, 5, 9]
        verify_input = _verify_input(seq_lens, padded_bs=8)
        bonus = torch.tensor([3, 4, 5, 6, 7, 0, 0, 0])
        state = SpecState(
            bonus_tokens=bonus,
            seq_lens=torch.nn.functional.pad(torch.tensor(seq_lens), (0, 3)),
            req_pool_indices=verify_input.req_pool_indices,
        )
        bucket = BucketState(
            key=state.req_pool_indices,
            state=state,
            live_mask=state.req_pool_indices != 0,
            temperatures=None,
            top_ks=None,
        )

        def forward_target_verify(**kwargs):
            seen["verify_tokens"] = kwargs["verify_tokens"]
            seen["verify_rows"] = kwargs["rows"]
            seen["draft_token_num"] = kwargs["spec_info"].draft_token_num
            # Row i's target argmax is token 10 - i.
            logits = torch.zeros((8, vocab))
            logits[torch.arange(8), 10 - torch.arange(8)] = 1.0
            return LogitsProcessorOutput(
                next_token_logits=logits, hidden_states=torch.zeros((8, 4))
            )

        def commit(batch, state, rows, verify_input, logits_output, accept):
            seen["commit_rows"] = rows
            seen["window_tokens"] = accept.window_tokens
            next_state = SpecState(
                bonus_tokens=accept.bonus_tokens,
                seq_lens=accept.next_seq_lens,
                req_pool_indices=state.req_pool_indices,
            )
            return CommitResult(state=next_state, kv_fence_tail=accept.next_seq_lens)

        worker._forward_target_verify = forward_target_verify
        worker._verify_top_k_width = None
        worker._simulate_acc_len = 0
        worker._rank_check_interval = 0
        worker.make_verify_input = lambda **kw: TpuChainSpecWorker.make_verify_input(
            worker, **kw
        )
        worker.commit = commit
        batch = SimpleNamespace(seq_lens_cpu=torch.tensor(seq_lens))
        committed, logits_output, accept = TpuSpecWorker.step(
            worker, batch, bucket, verify_input
        )
        rows = seen["verify_rows"]
        self.assertEqual(seen["draft_token_num"], 1)
        self.assertIs(seen["verify_tokens"], bonus)
        self.assertEqual(rows.positions[:, 0].tolist(), seq_lens + [0, 0, 0])
        self.assertEqual(
            rows.cache_locs[:5, 0].tolist(),
            [100 * (i + 1) + n for i, n in enumerate(seq_lens)],
        )
        self.assertIs(seen["commit_rows"], rows)
        self.assertEqual(accept.accept_lens.tolist(), [1] * 5 + [0] * 3)
        self.assertEqual(accept.bonus_tokens.tolist(), [10, 9, 8, 7, 6, 5, 4, 3])
        self.assertEqual(
            committed.state.seq_lens.tolist(), [n + 1 for n in seq_lens] + [0] * 3
        )
        # The draft commit reads (target hidden of r, accepted token) on the one row.
        self.assertEqual(seen["window_tokens"].tolist(), [10, 9, 8, 7, 6, 5, 4, 3])
        logits_output.hidden_states = None
        with patch.object(
            base_spec_worker,
            "live_result_rows",
            side_effect=lambda tokens, lens, bs: (tokens[:bs].reshape(-1), lens[:bs]),
        ):
            result = worker._pack_decode_result(
                bs=5,
                next_state=committed.state,
                logits_output=logits_output,
                accept=accept,
            )
        self.assertEqual(result.speculative_num_draft_tokens, 1)
        self.assertEqual(result.next_token_ids.tolist(), [10, 9, 8, 7, 6])

    def test_no_draft_ops_accept_as_the_generic_ops_at_zero_drafts(self):
        """The no-draft ops take no [pbs, 0] tensor (XLA rejects one under direct
        compile) yet return what the generic accept returns at zero drafts on CPU."""
        logits = torch.tensor([[0.0, 3.0, 2.9, -9.0], [5.0, 0.0, 0.0, 0.0]])
        no_drafts = (
            torch.zeros((2, 0), dtype=torch.int64),
            torch.zeros((2,), dtype=torch.int32),
        )
        tail = (torch.tensor([4, 0]), torch.tensor([True, False]))
        top_ids = logits.topk(2, dim=-1).indices.to(torch.int32)
        pairs = [
            (
                finalize_bonus(torch.tensor([1, 0]), *tail),
                finalize_accept(
                    no_drafts[0],
                    torch.zeros(2, dtype=torch.int64),
                    torch.tensor([1, 0]),
                    *tail,
                ),
            ),
            (
                accept_bonus_greedy_step(logits, *tail),
                accept_greedy_step(logits, *no_drafts, *tail),
            ),
            (
                accept_bonus_greedy_top_k_step(top_ids, *tail),
                accept_greedy_top_k_step(top_ids, *no_drafts, *tail),
            ),
        ]
        sampling = (
            torch.ones(2),
            torch.tensor([2, 1], dtype=torch.int32),
            torch.ones(2),
            torch.zeros(2),
        )
        with patch.object(spec_ops, "tpu_filter_probs", _joint_filter):
            for step in range(8):
                rng_step = torch.tensor([step])
                bonus, next_rng = accept_bonus_target_only_step(
                    logits, *sampling, *tail, rng_step
                )
                generic, _ = accept_target_only_step(
                    logits, *no_drafts, *sampling, 1.0, 1.0, *tail, rng_step
                )
                self.assertIn(bonus.bonus_tokens[0].item(), (1, 2))
                self.assertEqual(next_rng.item(), step + 1)
                pairs.append((bonus, generic))
        self.assertEqual(pairs[1][0].accept_tokens.tolist(), [[1], [0]])
        self.assertEqual(pairs[1][0].last_steps.tolist(), [0, -1])
        for dedicated, generic in pairs:
            for name, a, b in zip(dedicated._fields, dedicated, generic):
                self.assertTrue(torch.equal(a, b), (name, a, b))
                self.assertEqual(a.dtype, b.dtype, name)

    def test_width_one_paths_pass_no_zero_sized_tensor(self):
        """Bucket 8 runs without drafts: neither its warmups nor its accept may
        hand a spec op a zero-sized tensor."""
        worker = _chain_worker(_router({"1": [5], "5": [0]}))
        worker._b_bucketer = lambda: SimpleNamespace(buckets=list(BUCKETS))
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model_config=SimpleNamespace(vocab_size=11))
        )
        worker._sampled_drafts = False
        worker._accept_threshold_single = worker._accept_threshold_acc = 1.0
        worker._rng_step = torch.zeros(1, dtype=torch.int64)
        worker._simulate_acc_len = 0
        names = [
            name
            for name in vars(base_spec_worker)
            if name.startswith(("accept_", "finalize_", "warmup_compiled_op"))
        ]
        for name in names:
            spy = _fail_on_empty(name, vars(base_spec_worker)[name])
            self.enterContext(patch.object(base_spec_worker, name, spy))
        state = SpecState(
            bonus_tokens=torch.arange(8),
            seq_lens=torch.arange(8),
            req_pool_indices=torch.arange(8),
        )
        rows = spec_ops.select_verify_rows(
            torch.zeros((8, 13), dtype=torch.int64),
            state.seq_lens,
            1,
        )
        for top_k_verify in (None, TARGET_CANDIDATES):
            worker._verify_top_k_width = top_k_verify
            TpuSpecWorker._warmup_no_draft_accept(worker)
            TpuSpecWorker._warmup_target_only_accept(worker)
        self.assertEqual(
            tuple(TpuSpecWorker._warmup_accept(worker, 8, 1).accept_tokens.shape),
            (8, 1),
        )
        logits = torch.zeros((8, 11))
        for sampling in (None, torch.ones(8)):
            bucket = BucketState(
                key=state.req_pool_indices,
                state=state,
                live_mask=state.req_pool_indices != 0,
                temperatures=sampling,
                top_ks=None if sampling is None else torch.ones(8, dtype=torch.int32),
                top_ps=sampling,
                min_ps=None if sampling is None else torch.zeros(8),
            )
            draft_result = worker.draft(None, bucket, rows, None)
            with patch.object(spec_ops, "tpu_filter_probs", _joint_filter):
                accept = TpuSpecWorker._accept(
                    worker,
                    bucket,
                    draft_result,
                    LogitsProcessorOutput(next_token_logits=logits),
                )
            self.assertEqual(accept.accept_lens.tolist(), [0] + [1] * 7)

    def test_no_draft_step_skips_the_draft_chain(self):
        worker = _chain_worker(_router({"1": [5], "5": [0]}))
        state = SpecState(
            bonus_tokens=torch.arange(8),
            seq_lens=torch.zeros(8, dtype=torch.int64),
            req_pool_indices=torch.zeros(8, dtype=torch.int64),
        )
        rows = spec_ops.select_verify_rows(
            torch.zeros((8, 13), dtype=torch.int64),
            state.seq_lens,
            1,
        )
        worker._draft_chain = lambda **kw: self.fail("drafted at width 1")
        bucket = SimpleNamespace(state=state)
        result = worker.draft(None, bucket, rows, None)
        self.assertIsNone(result.draft_tokens)
        self.assertIsNone(result.num_verify_drafts)
        self.assertIsNone(result.draft_logits)
        self.assertIs(result.verify_tokens, state.bonus_tokens)


class TestSkipCommitWithoutDrafts(CustomTestCase):
    """SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS: steps without drafts at buckets
    >= the bound skip commit's draft forward; drafting steps never skip."""

    def test_only_width_one_at_or_above_the_bound_skips(self):
        skips = adaptive_width.skips_draft_commit
        self.assertFalse(skips(64, 1))  # off by default
        with tpu_envs.SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS.override(16):
            self.assertEqual(
                [(bs, w) for bs in BUCKETS for w in (1, 6) if skips(bs, w)],
                [(16, 1), (32, 1), (48, 1), (64, 1)],
            )

    def test_compile_policy_skips_the_draft_rows_of_skipped_steps(self):
        policy = object.__new__(TpuChainSpecDecodeCompilePolicyMixin)
        policy.b_bucketer = SimpleNamespace(buckets=list(BUCKETS))
        policy.draft_token_num = 6
        policy._widths_by_bucket = {bs: (6,) if bs <= 4 else (1,) for bs in BUCKETS}
        policy.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(name="EAGLE"), device="cpu"
        )
        warmed = []
        policy._precompile_shapes = lambda desc, items, run: warmed.extend(items)
        with tpu_envs.SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS.override(16):
            policy._precompile_draft_rows(
                None, target_feature_size=8, dsa_seed_topk_width=None
            )
        self.assertEqual(warmed, [(1, 6), (2, 6), (4, 6), (8, 1)])

    def _commit(self, padded_bs: int, width: int):
        worker = _chain_worker(_router({"1": [5], "5": [0]}))
        worker._chain_draft_worker = SimpleNamespace(
            dsa_seed_topk_width=None, draft_context=contextlib.nullcontext
        )
        worker._draft_runner = worker._spec_algorithm = None
        seq_lens = torch.arange(padded_bs, dtype=torch.int64) + 100
        state = SpecState(
            bonus_tokens=torch.zeros(padded_bs, dtype=torch.int64),
            seq_lens=seq_lens,
            req_pool_indices=torch.arange(padded_bs, dtype=torch.int64),
        )
        live = torch.ones(padded_bs, dtype=torch.bool)
        accept = finalize_bonus(torch.arange(padded_bs) + 7, seq_lens, live)
        logits_output = LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=torch.zeros(padded_bs * width, 8),
        )
        return TpuChainSpecWorker.commit(
            worker, None, state, None, None, logits_output, accept
        ), accept

    def test_skipped_commit_runs_no_draft_forward(self):
        class DraftForward(Exception):
            pass

        def draft_forward(**kwargs):
            raise DraftForward

        with (
            tpu_envs.SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS.override(8),
            patch.object(chain_spec_worker, "forward_draft_rows", draft_forward),
            patch.object(
                chain_spec_worker, "build_chain_block_inputs", lambda *a: None
            ),
            patch.object(
                chain_spec_worker, "chain_draft_forward_input", lambda **kw: None
            ),
        ):
            committed, accept = self._commit(8, 1)
            self.assertEqual(committed.state.seq_lens.tolist(), list(range(101, 109)))
            self.assertIs(committed.state.bonus_tokens, accept.bonus_tokens)
            # The fence is an output computed after the verify's KV write.
            self.assertIs(committed.kv_fence_tail, accept.accept_lens)
        # Below the bound (and with it off) a step without drafts still commits.
        for bound in (16, 0):
            with (
                tpu_envs.SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS.override(bound),
                patch.object(chain_spec_worker, "forward_draft_rows", draft_forward),
                patch.object(
                    chain_spec_worker, "build_chain_block_inputs", lambda *a: None
                ),
                patch.object(
                    chain_spec_worker, "chain_draft_forward_input", lambda **kw: None
                ),
            ):
                with self.subTest(bound=bound), self.assertRaises(DraftForward):
                    self._commit(8, 1)


if __name__ == "__main__":
    unittest.main()
