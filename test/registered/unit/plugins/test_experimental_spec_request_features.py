"""CPU contracts for the chain spec worker's request features (SGLANG_TPU_SPEC_REQUEST_FEATURES):
grammar masks over the draft chain, logprobs at the accepted rows, per-token penalty
state, logit bias and their warmed shapes."""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardMode, LogitsOutputMode
from sglang.srt.sampling import penaltylib
from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.sampling import device_penalties, sampling_batch_info
from sglang_tpu.experimental.sampling.device_penalties import (
    DevicePenaltyTable,
    device_penalty_table_shape,
    entry_values,
    row_snapshots,
)
from sglang_tpu.experimental.sampling.host_penalties import (
    cumulate_token_rows,
    host_penalty_snapshots,
    new_output_tokens,
)
from sglang_tpu.experimental.sampling.sampling_batch_info import (
    HostPaddedSamplingInfo,
)
from sglang_tpu.experimental.speculative import request_features
from sglang_tpu.experimental.speculative.chain_spec_worker import (
    TpuChainSpecWorker,
    TpuChainSpecWorkerWithRequestFeatures,
)
from sglang_tpu.experimental.speculative.request_feature_ops import (
    VerifyLogitModifiers,
    apply_logit_modifiers,
    apply_token_bitmask,
    row_logprobs,
    token_logprobs,
)
from sglang_tpu.experimental.speculative.request_features import (
    REQUEST_CAPABILITIES,
    TopLogprobBlocks,
    attach_token_logprobs,
    logit_adjustments,
    logprob_rows,
    warmup_penalized_verify,
    warmup_request_features,
)
from sglang_tpu.experimental.speculative.spec_ops import (
    accept_greedy_step,
    accept_sampled_step,
)
from sglang_tpu.hooks import experimental_spec, host_padding

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

VOCAB = 40


class _CountingGrammar:
    """Allows exactly one next token: the last accepted token + 1."""

    def __init__(self, last: int):
        self.tokens = [last]
        self.finished = False

    def allocate_vocab_mask(self, vocab_size, batch_size, device):
        return torch.full((batch_size, (vocab_size + 31) // 32), -1, dtype=torch.int32)

    def fill_vocab_mask(self, vocab_mask, idx):
        allowed = self.tokens[-1] + 1
        vocab_mask[idx] = 0
        word = vocab_mask[idx, allowed // 32].item() | (1 << (allowed % 32))
        vocab_mask[idx, allowed // 32] = word - (1 << 32) if word >= 1 << 31 else word

    def accept_token(self, token):
        self.tokens.append(token)

    def rollback(self, k):
        del self.tokens[-k:]

    def is_terminated(self):
        return False


def _host_info(rows: int, *, temperatures=None) -> HostPaddedSamplingInfo:
    temps = torch.ones((rows, 1)) if temperatures is None else temperatures
    return HostPaddedSamplingInfo(
        temperatures=temps,
        top_ps=torch.ones(rows),
        top_ks=torch.ones(rows, dtype=torch.int32),
        min_ps=torch.zeros(rows),
        is_all_greedy=True,
        is_any_greedy=True,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=VOCAB,
        device="cpu",
        host_pad_bs=lambda bs: 1 << max(bs - 1, 0).bit_length(),
        real_batch_size=rows,
    )


class TestRequestFeatureOps(CustomTestCase):
    def test_token_bitmask_follows_the_xgrammar_bit_rule(self):
        torch.manual_seed(0)
        logits = torch.randn(3, 70)
        bitmask = torch.randint(-(1 << 31), (1 << 31) - 1, (3, 2), dtype=torch.int32)
        masked = apply_token_bitmask(logits, bitmask)
        for row in range(3):
            for token in range(70):
                if token >= 64:
                    # Past the bitmask's 64 bits: unchanged.
                    self.assertEqual(masked[row, token], logits[row, token])
                    continue
                word = int(bitmask[row, token // 32]) & 0xFFFFFFFF
                allowed = (word >> (token % 32)) & 1
                expected = logits[row, token] if allowed else float("-inf")
                self.assertEqual(masked[row, token].item(), float(expected))

    def test_modifiers_match_the_sampler_on_each_verify_row(self):
        """Each request's penalty and bias rows apply to its width rows, in the
        sampler's order; padded requests carry neutral rows."""
        torch.manual_seed(1)
        pbs, width = 2, 3
        logits = torch.randn(pbs * width, VOCAB)
        additive = torch.randn(pbs, VOCAB)
        scaling = 1 + torch.rand(pbs, VOCAB)
        bias = torch.randn(pbs, VOCAB)
        out = logits
        for name, value in (
            ("additive", additive),
            ("scaling", scaling),
            ("logit_bias", bias),
        ):
            out = apply_logit_modifiers(
                out, VerifyLogitModifiers(**{name: value}), width
            )
        expected = logits + additive.repeat_interleave(width, 0)
        getattr(apply_scaling_penalties, "__wrapped__", apply_scaling_penalties)(
            expected, scaling.repeat_interleave(width, 0)
        )
        expected = expected + bias.repeat_interleave(width, 0)
        torch.testing.assert_close(out, expected)

    def test_token_logprobs_gather_the_accepted_rows(self):
        torch.manual_seed(2)
        pbs, width = 2, 3
        logits = torch.randn(pbs * width, VOCAB)
        temperatures = torch.tensor([0.5, 2.0])
        tokens = torch.tensor([[4, 7, -1], [1, 2, 3]])
        got = token_logprobs(row_logprobs(logits, temperatures, width), tokens)
        ref = torch.log_softmax(
            logits / temperatures.repeat_interleave(width)[:, None], dim=-1
        )
        for row in range(pbs):
            for j in range(width):
                token = max(int(tokens[row, j]), 0)
                self.assertAlmostEqual(
                    got[row, j].item(), ref[row * width + j, token].item(), places=5
                )


class TestGrammarVerify(CustomTestCase):
    def _verify(self, drafts: list[int], grammar_start: int):
        """Mask one request's verify rows over [bonus, drafts] and accept greedily."""
        width = len(drafts) + 1
        req = SimpleNamespace(grammar=_CountingGrammar(grammar_start))
        info = _host_info(1)
        verify_tokens = torch.tensor([[grammar_start] + drafts])
        adjustments = logit_adjustments(
            reqs=[req],
            sampling_info=info,
            rows=1,
            verify_tokens=verify_tokens,
            has_grammar=True,
        )
        # The target prefers token 0 everywhere; only the grammar steers it.
        logits = torch.zeros(width, VOCAB)
        logits[:, 0] = 10.0
        barrier_calls = []
        masked = adjustments.apply(
            logits, width=width, grammar_barrier=lambda: barrier_calls.append(1)
        )
        self.assertEqual(barrier_calls, [1])
        accept = accept_greedy_step(
            masked,
            torch.tensor([drafts]),
            torch.tensor([len(drafts)], dtype=torch.int32),
            torch.tensor([10]),
            torch.tensor([True]),
        )
        # Traversal rolls the grammar back to the committed state.
        self.assertEqual(req.grammar.tokens, [grammar_start])
        return masked, accept

    def test_rejects_at_the_first_draft_the_grammar_forbids(self):
        # Root 5 committed; the grammar then allows 6, 7, 8, ...
        masked, accept = self._verify([6, 7, 9, 10], grammar_start=5)
        self.assertEqual(accept.num_correct_drafts.tolist(), [2])
        # The bonus replaces the violating draft with the grammar's token.
        self.assertEqual(accept.accept_tokens.tolist(), [[6, 7, 8, -1, -1]])
        # Each row allows only the grammar's next token.
        for row, allowed in enumerate((6, 7, 8)):
            finite = torch.isfinite(masked[row]).nonzero().view(-1).tolist()
            self.assertEqual(finite, [allowed])

    def test_sampled_accept_never_takes_a_masked_draft(self):
        """Lossless sampled acceptance gives a masked draft p = 0, rejected at every coin."""
        drafts = [6, 9, 10]
        masked, _ = self._verify(drafts, grammar_start=5)
        draft_logits = torch.zeros(1, len(drafts), VOCAB)
        for j, token in enumerate(drafts):
            draft_logits[0, j, token] = 20.0
        for step in range(8):
            accept, _ = accept_sampled_step(
                masked,
                torch.tensor([drafts]),
                torch.tensor([len(drafts)], dtype=torch.int32),
                draft_logits,
                torch.ones(1),
                torch.full((1,), 1 << 30, dtype=torch.int32),
                torch.tensor([10]),
                torch.tensor([True]),
                torch.tensor([step]),
            )
            self.assertEqual(accept.num_correct_drafts.tolist(), [1])
            self.assertEqual(accept.accept_tokens[0, :2].tolist(), [6, 7])

    def test_prefill_masks_each_requests_first_token(self):
        info = _host_info(2)
        info.grammars = [_CountingGrammar(2), None]
        adjustments = logit_adjustments(
            reqs=None, sampling_info=info, rows=4, verify_tokens=None, has_grammar=True
        )
        masked = adjustments.apply(torch.zeros(4, VOCAB), width=1)
        self.assertEqual(torch.isfinite(masked[0]).nonzero().view(-1).tolist(), [3])
        # Unconstrained and padded rows keep every token.
        self.assertTrue(torch.isfinite(masked[1:]).all())

    def test_no_feature_means_no_adjustment(self):
        self.assertIsNone(
            logit_adjustments(
                reqs=[SimpleNamespace(grammar=None)],
                sampling_info=_host_info(1),
                rows=1,
                verify_tokens=torch.zeros((1, 3), dtype=torch.int64),
                has_grammar=False,
            )
        )


class TestLogprobs(CustomTestCase):
    def _decode_logprobs(self, logits, tokens, nums, temperatures=None):
        out = LogitsProcessorOutput(next_token_logits=logits)
        width = tokens.shape[1]
        logprobs = logprob_rows(
            logits_output=out,
            logits=logits,
            temperatures=(
                torch.ones(tokens.shape[0]) if temperatures is None else temperatures
            ),
            width=width,
            top_logprobs_nums=nums,
            token_ids_logprobs=None,
        )
        attach_token_logprobs(logits_output=out, logprobs=logprobs, tokens=tokens)
        return out

    def test_top_logprobs_wait_for_the_result_copy_then_cut_per_request(self):
        """Top logprobs stay on device until the result copy, which copies them
        under copy_done and cuts row i * width + j to request i's count."""
        torch.manual_seed(3)
        pbs, width = 4, 2
        logits = torch.randn(pbs * width, VOCAB)
        out = self._decode_logprobs(
            logits, torch.tensor([[1, 2], [3, -1], [0, 0], [0, 0]]), [3, 0]
        )
        self.assertEqual(tuple(out.next_token_logprobs.shape), (pbs, width))
        self.assertIsInstance(out.next_token_top_logprobs_val, TopLogprobBlocks)
        copied = []
        result = SimpleNamespace(logits_output=out)

        def async_d2h(tensor):
            copied.append(tuple(tensor.shape))
            return tensor.clone()

        with patch.object(request_features, "async_d2h", async_d2h):
            host_padding.copy_result_to_cpu(lambda result: None, result)
        # Both whole blocks, copied in the result copy.
        self.assertEqual(copied, [(pbs * width, 20), (pbs * width, 20)])
        ref = torch.log_softmax(logits, dim=-1)
        values = out.next_token_top_logprobs_val
        ids = out.next_token_top_logprobs_idx
        self.assertEqual(len(values), 2 * width)
        for i, num in enumerate((3, 0)):
            for j in range(width):
                row = i * width + j
                expected_vals, expected_ids = ref[row].topk(num)
                self.assertEqual(ids[row].tolist(), expected_ids.tolist())
                torch.testing.assert_close(values[row], expected_vals)

    def test_original_logprob_flag_ignores_temperature(self):
        logits = torch.randn(2, VOCAB)
        with patch.object(
            request_features.envs.SGLANG_RETURN_ORIGINAL_LOGPROB,
            "get",
            return_value=True,
        ):
            out = self._decode_logprobs(
                logits, torch.tensor([[5], [6]]), None, torch.tensor([0.25, 4.0])
            )
        ref = torch.log_softmax(logits, dim=-1)
        torch.testing.assert_close(
            out.next_token_logprobs.view(-1), torch.stack([ref[0, 5], ref[1, 6]])
        )


class _OpRecorder(TorchDispatchMode):
    """Every aten op with its tensor arguments' shapes."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        shapes = tuple(
            tuple(value.shape)
            for value in torch.utils._pytree.tree_leaves((args, kwargs))
            if isinstance(value, torch.Tensor)
        )
        self.ops.append((str(func), shapes))
        return func(*args, **(kwargs or {}))


class _Admitted:
    """An admitted request: the device table holds it weakly, like a Req."""

    def __init__(self, rid: str):
        self.rid = rid


class _Batch:
    """The orchestrator's weakly referenced batch: its requests and device."""

    def __init__(self, reqs, device):
        self.reqs, self.device = reqs, device


def _orchestrator(params: list[dict], device="cpu"):
    reqs = []
    for kwargs in params:
        sampling = SamplingParams(**kwargs)
        reqs.append(
            SimpleNamespace(
                sampling_params=sampling,
                eos_token_ids={1},
                tokenizer=SimpleNamespace(
                    additional_stop_token_ids=None, eos_token_id=1
                ),
            )
        )
    batch = _Batch(reqs, device)
    return penaltylib.BatchedPenalizerOrchestrator(
        vocab_size=VOCAB,
        batch=batch,
        device="cpu",
        penalizers={
            penaltylib.BatchedFrequencyPenalizer,
            penaltylib.BatchedMinNewTokensPenalizer,
            penaltylib.BatchedPresencePenalizer,
            penaltylib.BatchedRepetitionPenalizer,
        },
    ), batch


class TestHostPenalties(CustomTestCase):
    PARAMS = [
        dict(frequency_penalty=0.5, presence_penalty=0.25, min_new_tokens=4),
        dict(repetition_penalty=1.5),
        dict(),
    ]

    def _state(self, orchestrator):
        additive = torch.zeros(3, VOCAB)
        orchestrator.accumulate_additive_penalties(additive)
        return additive, orchestrator.accumulate_scaling_penalties()

    def test_every_committed_token_is_counted_once_as_plain_decode_would(self):
        """Spec steps commit several tokens; the host state takes each of them,
        the same as feeding them one step at a time."""
        steps = [[[5, 5], [7], []], [[5, 9, 2], [7, 8], [3]], [[], [8], []]]
        ours, batch = _orchestrator(self.PARAMS)
        reference, reference_batch = _orchestrator(self.PARAMS)
        outputs = [[], [], []]
        cumulated = [0, 0, 0]
        for step in steps:
            for row, tokens in enumerate(step):
                outputs[row].extend(tokens)
            rows, tokens = new_output_tokens(
                output_ids=outputs, cumulated_lens=cumulated
            )
            cumulate_token_rows(ours, rows=rows, tokens=tokens)
            # Reference: one plain-decode cumulation per token of each row.
            for row, ids in zip(rows, tokens):
                for token in ids:
                    for penalizer in reference.penalizers.values():
                        if not penalizer.is_prepared():
                            continue
                        _feed_one_row(penalizer, row=row, token=token)
            self.assertEqual(cumulated, [len(ids) for ids in outputs])
            for got, expected in zip(self._state(ours), self._state(reference)):
                torch.testing.assert_close(got, expected)
        additive, scaling = self._state(ours)
        # Row 0: token 5 three times (frequency 0.5 each) plus presence 0.25.
        self.assertAlmostEqual(additive[0, 5].item(), -1.75)
        self.assertEqual(scaling[1, 7].item(), 1.5)
        # min_new_tokens: 6 tokens >= 4, so the stop token is allowed again.
        self.assertEqual(additive[0, 1].item(), 0.0)

    def test_host_info_snapshots_and_uploads_padded_rows(self):
        orchestrator, batch = _orchestrator(self.PARAMS)
        info = _host_info(3)
        info.penalizer_orchestrator = orchestrator
        info.penalty_output_lens = [0, 0, 0]
        with tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(True):
            self.assertTrue(info.host_penalizers)
            info.cumulate_output_tokens(
                [[4, 4], [6], []],
                reqs=[_Admitted("a"), _Admitted("b"), _Admitted("c")],
                slots=[1, 2, 3],
            )
            info.update_penalties()
        additive, scaling = info.device_penalties(4)
        self.assertEqual(tuple(additive.shape), (4, VOCAB))
        self.assertAlmostEqual(additive[0, 4].item(), -1.25)
        self.assertEqual(scaling[1, 6].item(), 1.5)
        # The padded request row is neutral.
        self.assertTrue(torch.equal(additive[3], torch.zeros(VOCAB)))
        self.assertTrue(torch.equal(scaling[3], torch.ones(VOCAB)))
        # Filter keeps each surviving row's cumulated count.
        info.penalty_output_lens = [2, 1, 0]
        info.adjusted_filter_batch([0, 2], None)
        self.assertEqual(info.penalty_output_lens, [2, 0])

    def test_decode_penalties_come_from_the_device_table(self):
        """Decode steps gather each request's penalty rows from the device table,
        updated per committed token, instead of a host snapshot per step; the
        table equals the host snapshot rows across joins, slot reuse and a
        min_new_tokens row reaching its minimum."""
        table = DevicePenaltyTable(num_slots=8, vocab_size=VOCAB, device="cpu")
        orchestrator, batch = _orchestrator(self.PARAMS)
        info = _host_info(3)
        info.penalizer_orchestrator = orchestrator
        info.penalty_output_lens = [0, 0, 0]
        info.decoding = True
        slots = [5, 2, 7]
        reqs = [_Admitted("a"), _Admitted("b"), _Admitted("c")]
        outputs = [[], [], []]
        # A stale row from an earlier request in slot 7.
        table.scaling[7, 3] = 9.0
        with (
            tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(True),
            patch.object(sampling_batch_info, "device_penalty_table", lambda: table),
        ):
            for step in ([[4, 4], [6, 3], [1]], [[9, 4, 1], [3], [2]], [[1], [], []]):
                for row, tokens in enumerate(step):
                    outputs[row].extend(tokens)
                info.cumulate_output_tokens(outputs, reqs=reqs, slots=slots)
                info.update_penalties()
                # No per-step host snapshot.
                self.assertIsNone(info.acc_additive_penalties)
                self.assertIsNone(info.acc_scaling_penalties)
                additive, scaling = info.device_penalties(4, torch.tensor(slots + [0]))
                reference = host_penalty_snapshots(
                    orchestrator, rows=3, vocab_size=VOCAB
                )
                torch.testing.assert_close(additive[:3], reference[0])
                torch.testing.assert_close(scaling[:3], reference[1])
                # Slot 0 pads the bucket and stays neutral.
                self.assertTrue(torch.equal(additive[3], torch.zeros(VOCAB)))
                self.assertTrue(torch.equal(scaling[3], torch.ones(VOCAB)))

    def test_a_new_request_in_a_used_slot_gets_its_own_row(self):
        """Slot ownership follows the admitted request, not its rid: a client may
        reuse a finished request's rid, and the new request must not inherit the
        old penalty row of the slot it lands in."""
        table = DevicePenaltyTable(num_slots=8, vocab_size=VOCAB, device="cpu")
        with (
            tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(True),
            patch.object(sampling_batch_info, "device_penalty_table", lambda: table),
        ):
            first, first_batch = _orchestrator([dict(frequency_penalty=0.5)])
            info = _host_info(1)
            info.penalizer_orchestrator = first
            info.penalty_output_lens = [0]
            info.decoding = True
            old = _Admitted("x")
            info.cumulate_output_tokens([[4, 4]], reqs=[old], slots=[5])
            # A new request with the same rid in slot 5, beside a penalized one.
            second, second_batch = _orchestrator([dict(), dict(presence_penalty=0.5)])
            info2 = _host_info(2)
            info2.penalizer_orchestrator = second
            info2.penalty_output_lens = [0, 0]
            info2.decoding = True
            info2.cumulate_output_tokens(
                [[9], [2]], reqs=[_Admitted("x"), _Admitted("y")], slots=[5, 3]
            )
            info2.update_penalties()
            additive, _ = info2.device_penalties(2, torch.tensor([5, 3]))
        reference, _ = host_penalty_snapshots(second, rows=2, vocab_size=VOCAB)
        torch.testing.assert_close(additive, reference)
        del old

    def test_table_writes_run_the_programs_the_warmup_compiled(self):
        """The first serving row write compiled a program on TPU: an in-place
        index_copy_ ran as another program than the warmup's own write. Writes
        are functional compiled ops; serving must call them only at warmed shapes."""
        table = DevicePenaltyTable(num_slots=8, vocab_size=VOCAB, device="cpu")
        warmed, served = set(), []

        def shapes(*args):
            return tuple(tuple(arg.shape) for arg in args)

        with patch.object(
            device_penalties,
            "warmup_compiled_op",
            side_effect=lambda op, *args: warmed.add((op.__name__, shapes(*args))),
        ):
            table.warmup(buckets=[1, 2])
        orchestrator, batch = _orchestrator(self.PARAMS)
        real = {
            name: getattr(device_penalties, name)
            for name in ("write_penalty_rows", "write_penalty_entries")
        }

        def spy(name):
            def call(*args):
                served.append((name, shapes(*args)))
                return real[name](*args)

            return call

        reqs = [_Admitted("a"), _Admitted("b"), _Admitted("c")]
        before = table.additive
        with (
            patch.object(
                device_penalties, "write_penalty_rows", spy("write_penalty_rows")
            ),
            patch.object(
                device_penalties, "write_penalty_entries", spy("write_penalty_entries")
            ),
        ):
            # Joins (row writes), then a step (entry writes).
            for tokens in ([[4]] * 3, [[9]] * 3):
                rows = [0, 1, 2]
                cumulate_token_rows(orchestrator, rows=rows, tokens=tokens)
                table.sync(
                    orchestrator=orchestrator,
                    reqs=reqs,
                    slots=[1, 2, 3],
                    new_tokens=dict(zip(rows, tokens)),
                    crossed_min=set(),
                )
        self.assertEqual({name for name, _ in served}, set(real))
        for call in served:
            self.assertIn(call, warmed)
        # Functional: the table is a new buffer, not written in place.
        self.assertIsNot(table.additive, before)

    def test_step_entries_equal_the_full_row_at_those_tokens(self):
        """A step writes only its new tokens' entries; their values must be the
        full host row's values there, every penalizer included."""
        orchestrator, batch = _orchestrator(self.PARAMS)
        cumulate_token_rows(orchestrator, rows=[0, 1], tokens=[[4, 4, 9], [3]])
        ids = torch.tensor([1, 3, 4, 9])
        for row in (0, 1, 2):
            additive, scaling = row_snapshots(orchestrator, row)
            entries = entry_values(orchestrator, row, ids)
            torch.testing.assert_close(entries[0], additive[ids])
            torch.testing.assert_close(entries[1], scaling[ids])

    def test_the_table_needs_a_running_request_cap(self):
        """The req pool, and so the table, has thousands of slots without a cap."""
        with self.assertRaisesRegex(ValueError, "--max-running-requests"):
            device_penalty_table_shape(
                max_running_requests=None, pool_rows=4097, vocab_size=VOCAB
            )
        self.assertEqual(
            device_penalty_table_shape(
                max_running_requests=64, pool_rows=65, vocab_size=VOCAB
            ),
            (65, VOCAB),
        )

    def test_flag_off_keeps_penalizers_on_the_batch_device(self):
        batch = SimpleNamespace(device="tpu")
        with tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(False):
            self.assertEqual(HostPaddedSamplingInfo.penalizer_device(batch), "tpu")
        with tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(True):
            self.assertEqual(HostPaddedSamplingInfo.penalizer_device(batch), "cpu")
        self.assertEqual(SamplingBatchInfo.penalizer_device(batch), "tpu")


def _feed_one_row(penalizer, *, row: int, token: int) -> None:
    """Core's per-step cumulation for one row: the other rows get no token."""
    if isinstance(penalizer, penaltylib.BatchedFrequencyPenalizer):
        penalizer.cumulated_frequency_penalties[row, token] += (
            penalizer.frequency_penalties[row, 0]
        )
    elif isinstance(penalizer, penaltylib.BatchedPresencePenalizer):
        penalizer.cumulated_presence_penalties[row, token] = (
            penalizer.presence_penalties[row, 0]
        )
    elif isinstance(penalizer, penaltylib.BatchedRepetitionPenalizer):
        penalizer.cumulated_repetition_penalties[row, token] = (
            penalizer.repetition_penalties[row, 0]
        )
    else:
        penalizer.len_output_tokens[row, 0] += 1


class TestWorkerWiring(CustomTestCase):
    def test_feature_class_answers_every_capability(self):
        for name in REQUEST_CAPABILITIES:
            self.assertFalse(getattr(TpuChainSpecWorker, name))
            # Custom logit processors are not a request feature here.
            self.assertIs(
                getattr(TpuChainSpecWorkerWithRequestFeatures, name),
                name != "supports_custom_logit_processor",
            )
        self.assertFalse(TpuChainSpecWorker.request_features_enabled)
        self.assertTrue(TpuChainSpecWorkerWithRequestFeatures.request_features_enabled)

    def _verify_worker(self, enabled: bool):
        cls = TpuChainSpecWorkerWithRequestFeatures if enabled else TpuChainSpecWorker
        worker = object.__new__(cls)
        seen = {}
        forward_batch = SimpleNamespace(
            spec_info=SimpleNamespace(keep_outputs_padded=False)
        )

        def forward(**kwargs):
            seen["mode"] = kwargs["forward_batch"].logits_output_mode
            return SimpleNamespace(
                logits_output=LogitsProcessorOutput(
                    next_token_logits=torch.zeros(2 * 3, VOCAB)
                )
            )

        worker._target_worker = SimpleNamespace(forward_batch_generation=forward)
        worker._build_verify_batch = lambda **kwargs: forward_batch
        return worker, seen

    def test_verify_applies_the_bias_on_full_vocabulary_logits(self):
        info = _host_info(1)
        info.logit_bias = torch.zeros(1, VOCAB)
        info.logit_bias[0, 9] = 5.0
        batch = SimpleNamespace(
            reqs=[SimpleNamespace(grammar=None)],
            sampling_info=info,
            has_grammar=False,
            return_logprob=False,
        )
        for enabled in (False, True):
            worker, seen = self._verify_worker(enabled)
            out = worker._forward_target_verify(
                batch=batch,
                bucket_state=SimpleNamespace(
                    seq_lens=torch.zeros(2), req_pool_indices=torch.tensor([1, 0])
                ),
                verify_tokens=torch.zeros(6, dtype=torch.int64),
                rows=None,
                verify_input=None,
                spec_info=None,
                logits_output_mode=LogitsOutputMode.DISTRIBUTED_TOP_K,
            )
            biased = out.next_token_logits[:3, 9]
            if enabled:
                self.assertEqual(seen["mode"], LogitsOutputMode.FULL_VOCAB)
                self.assertEqual(biased.tolist(), [5.0, 5.0, 5.0])
                # The padded request's rows keep their logits.
                self.assertEqual(out.next_token_logits[3:].abs().sum().item(), 0.0)
            else:
                self.assertEqual(seen["mode"], LogitsOutputMode.DISTRIBUTED_TOP_K)
                self.assertEqual(biased.tolist(), [0.0, 0.0, 0.0])

    def test_penalized_verify_is_warmed_on_gathered_rows(self):
        """The first penalized decode compiled 3 programs on TPU: its gathers and
        modifier programs run on the table's gathered rows, which the warmup must
        produce the same way, per verify case and penalty kind."""
        table = DevicePenaltyTable(num_slots=4, vocab_size=VOCAB, device="cpu")
        gathered, warmed = [], []
        real_gather = table.gather

        def gather(slots, *, additive, scaling):
            rows = real_gather(slots, additive=additive, scaling=scaling)
            gathered.append((slots.shape[0], additive, scaling))
            warmed_inputs.update(id(value) for value in rows if value is not None)
            return rows

        warmed_inputs: set[int] = set()

        def record(op, logits, modifiers, width):
            (kind,) = [
                name for name, value in modifiers._asdict().items() if value is not None
            ]
            self.assertIn(id(getattr(modifiers, kind)), warmed_inputs)
            warmed.append((tuple(logits.shape), kind, width))

        @contextlib.contextmanager
        def no_stream_join():
            yield lambda value: None

        with (
            patch.object(table, "gather", gather),
            patch.object(request_features, "warmup_compiled_op", side_effect=record),
            patch.object(request_features, "eager_warmup", no_stream_join),
        ):
            warmup_penalized_verify(
                table=table, device=torch.device("cpu"), verify_cases=[(6, 2), (1, 8)]
            )
        self.assertEqual(gathered, [(2, True, True), (8, True, True)])
        self.assertEqual(
            warmed,
            [
                ((12, VOCAB), "additive", 6),
                ((12, VOCAB), "scaling", 6),
                ((8, VOCAB), "additive", 1),
                ((8, VOCAB), "scaling", 1),
            ],
        )

    def test_warmup_covers_every_case_and_op(self):
        calls, chains, synced, view_calls, modifier_rows = [], [], [], [], []

        def record(op, *args):
            calls.append((op, args[0].shape))
            if op is apply_logit_modifiers:
                (uploaded,) = [value for value in args[1] if value is not None]
                modifier_rows.append((tuple(args[0].shape), uploaded.shape[0]))
            view_calls.append((op, (tuple(args[0].shape), args[0]._base is not None)))

        @contextlib.contextmanager
        def no_stream_join():
            yield lambda value: None

        def chain_copy(tokens):
            chains.append(tuple(tokens.shape))
            return SimpleNamespace(resolve=lambda: None)

        with (
            patch.object(request_features, "warmup_compiled_op", side_effect=record),
            patch.object(request_features, "eager_warmup", no_stream_join),
            patch.object(
                request_features.GrammarTree,
                "from_linear_chain",
                side_effect=chain_copy,
            ),
        ):
            warmup_request_features(
                device=torch.device("cpu"),
                vocab_size=VOCAB,
                verify_cases=[(6, 2), (1, 8)],
                extend_rows=[2, 16],
                extend_cap=16,
                grammar=True,
                sync_tokens=lambda tokens: synced.append(tuple(tokens.shape)),
            )

        def ops_at(shape):
            return [op for op, seen in calls if tuple(seen) == shape]

        for width, pbs in ((6, 2), (1, 8)):
            ops = ops_at((pbs * width, VOCAB))
            self.assertEqual(ops.count(apply_logit_modifiers), 3)
            self.assertIn(apply_token_bitmask, ops)
            self.assertIn(row_logprobs, ops)
            self.assertIn(token_logprobs, ops)
            self.assertIn(request_features.top_logprobs, ops)
        # Prefill adjusts the whole extend-cap buffer with request rows uploaded at
        # each batch bucket (not at the cap) ...
        ops = ops_at((16, VOCAB))
        self.assertIn(apply_token_bitmask, ops)
        self.assertIn(((16, VOCAB), 2), modifier_rows)
        self.assertIn(((16, VOCAB), 16), modifier_rows)
        # ... and an eager outer processor's padded [rows, V] logits at their bucket.
        self.assertIn(((2, VOCAB), 2), modifier_rows)
        # ... and takes logprobs of the whole buffer, never of a view of it.
        views = [args for op, args in view_calls if op is row_logprobs]
        self.assertIn(((16, VOCAB), False), views)
        self.assertFalse(any(is_view for _, is_view in views))
        # Every verify width copies its chain for the grammar walk, width 1 too.
        self.assertEqual(chains, [(2, 6), (8, 1)])
        # Prefill's grammar token sync at each extend row count.
        self.assertEqual(synced, [(2,), (16,)])


class TestPrefillSampling(CustomTestCase):
    def _prefill(self, *, grammar: bool):
        """One featured prefill of 2 requests at T = 0.7 through the hook."""
        info = _host_info(2, temperatures=torch.tensor([[0.7], [0.7]]))
        info.is_all_greedy = False
        info.grammars = [_CountingGrammar(10) if grammar else None, None]
        info.logit_bias = torch.zeros(2, VOCAB)
        info.logit_bias[1, 20] = 1.0
        torch.manual_seed(0)
        raw = torch.randn(2, VOCAB)
        # The forward's buffer: a view of the extend cap's rows, as served.
        buffer = raw.clone().repeat(2, 1)[:2]
        logits_output = LogitsProcessorOutput(next_token_logits=buffer)
        forward_batch = SimpleNamespace(
            sampling_info=info,
            forward_mode=ForwardMode.EXTEND,
            return_logprob=True,
            top_logprobs_nums=[2, 0],
            token_ids_logprobs=None,
        )
        seen = {"synced": []}

        def original(model_runner, output, batch):
            seen["info"] = batch.sampling_info
            seen["return_logprob"] = batch.return_logprob
            seen["logits"] = output.next_token_logits
            seen["values"] = output.next_token_logits.clone()
            # Core Sampler.forward's non-greedy path: in place, logits -> probs.
            logits = output.next_token_logits
            logits.div_(batch.sampling_info.temperatures.view(-1, 1))
            logits[:] = torch.softmax(logits, dim=-1)
            return torch.argmax(logits, dim=-1)

        model_runner = SimpleNamespace(
            sampler=SimpleNamespace(
                _sync_token_ids_across_tp=lambda ids, sampling_info: seen[
                    "synced"
                ].append((ids.tolist(), sampling_info))
            )
        )
        real_modifiers = request_features.apply_logit_modifiers
        uploaded_rows = []

        def modifiers(logits, mods, width):
            uploaded_rows.extend(v.shape[0] for v in mods if v is not None)
            return real_modifiers(logits, mods, width)

        with (
            tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(True),
            patch.object(request_features, "apply_logit_modifiers", modifiers),
        ):
            ids = experimental_spec.sample_host_padded_grammar(
                original, model_runner, logits_output, forward_batch
            )
        seen["uploaded_rows"] = uploaded_rows
        adjusted = raw.clone()
        adjusted[1, 20] += 1.0
        if grammar:
            adjusted[0, :11] = adjusted[0, 12:] = float("-inf")
        return SimpleNamespace(
            adjusted=adjusted,
            ids=ids,
            out=logits_output,
            seen=seen,
            info=info,
            buffer=buffer,
            batch=forward_batch,
            expected=torch.log_softmax(adjusted / 0.7, dim=-1),
        )

    def test_prefill_logprobs_are_one_per_request_from_the_adjusted_logits(self):
        """The scheduler stores next_token_logprobs[i] as request i's first logprob:
        a float, from the adjusted logits, not from what the sampler left in them."""
        run = self._prefill(grammar=False)
        logprobs = run.out.next_token_logprobs
        self.assertEqual(tuple(logprobs.shape), (2,))
        self.assertIsInstance(logprobs.tolist()[0], float)
        expected = run.expected.gather(1, run.ids.view(-1, 1)).view(-1)
        torch.testing.assert_close(logprobs, expected)
        result = SimpleNamespace(logits_output=run.out)
        host_padding.copy_result_to_cpu(lambda result: None, result)
        torch.testing.assert_close(
            run.out.next_token_top_logprobs_val[0], run.expected[0].topk(2).values
        )

    def test_sampler_gets_the_forward_buffer_with_plain_rows(self):
        run = self._prefill(grammar=True)
        # Rows of an extend-cap buffer holding the adjusted logits, as warmed.
        sampled = run.seen["logits"]
        self.assertEqual(tuple(sampled.shape), (2, VOCAB))
        self.assertEqual(tuple(sampled._base.shape), (4, VOCAB))
        self.assertIsNot(sampled._base, run.buffer._base)
        torch.testing.assert_close(run.seen["values"], run.adjusted)
        self.assertIsNone(run.seen["info"].grammars)
        self.assertIsNone(run.seen["info"].logit_bias)
        self.assertFalse(run.seen["return_logprob"])
        self.assertIs(run.batch.sampling_info, run.info)
        self.assertTrue(run.batch.return_logprob)
        self.assertEqual(run.ids[0].item(), 11)
        # The bias uploaded at the batch bucket (2 rows), not the buffer's 4.
        self.assertEqual(run.seen["uploaded_rows"], [2])
        # A grammar batch syncs its samples across TP ranks, as core does.
        self.assertEqual(run.seen["synced"], [(run.ids.tolist(), run.info)])
        self.assertAlmostEqual(run.out.next_token_logprobs[0].item(), 0.0, places=5)

    def test_logprob_prefill_ops_depend_only_on_the_bucket(self):
        """Every op of a logprobs prefill (temperature upload, logprob matrix, top
        logprobs, gather) is warmed per batch bucket, so live counts sharing a
        bucket must run the same ops on the same shapes; a live-sized one
        compiled a program per new live request count on TPU."""

        def ops_at(live: int, bucket: int) -> list:
            info = _host_info(live, temperatures=torch.full((live, 1), 0.7))
            info.is_all_greedy = False
            info.host_pad_bs = lambda bs: bucket
            info._store_host_params(info._live_host_params(), live)
            logits_output = LogitsProcessorOutput(
                next_token_logits=torch.randn(16, VOCAB)[:bucket]
            )
            forward_batch = SimpleNamespace(
                sampling_info=info,
                forward_mode=ForwardMode.EXTEND,
                return_logprob=True,
                top_logprobs_nums=[5] * live,
                token_ids_logprobs=None,
            )
            recorder = _OpRecorder()
            real_row_logprobs = request_features.row_logprobs

            def row_logprobs(logits, temperatures, width):
                # Whole buffers only: a view's layout is part of the program.
                recorder.ops.append(("row_logprobs", logits._base is None))
                return real_row_logprobs(logits, temperatures, width)

            with (
                tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(True),
                patch.object(request_features, "row_logprobs", row_logprobs),
                recorder,
            ):
                experimental_spec.sample_host_padded_grammar(
                    lambda runner, output, batch: torch.argmax(
                        output.next_token_logits, dim=-1
                    ),
                    None,
                    logits_output,
                    forward_batch,
                )
            return recorder.ops

        for bucket, lives in ((4, (3, 4)), (8, (5, 6, 8))):
            reference = ops_at(lives[0], bucket)
            self.assertIn(("row_logprobs", True), reference)
            for live in lives[1:]:
                with self.subTest(bucket=bucket, live=live):
                    self.assertEqual(ops_at(live, bucket), reference)

    def test_no_grammar_no_extra_token_sync(self):
        self.assertEqual(self._prefill(grammar=False).seen["synced"], [])


if __name__ == "__main__":
    unittest.main()
