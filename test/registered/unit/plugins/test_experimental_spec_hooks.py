"""CPU contracts for plugin-owned host padding and scheduler composition."""

from __future__ import annotations

import pkgutil
import subprocess
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.plugins.hook_registry import HookRegistry, _propagate_patch
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import spec_prepare_for_decode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope
from sglang_tpu.eagle_worker_tpu import TpuEagleWorker
from sglang_tpu.envs import envs
from sglang_tpu.experimental import register_host_batch_padder, uses_host_batch
from sglang_tpu.experimental.sampling.sampling_batch_info import HostPaddedSamplingInfo
from sglang_tpu.experimental.speculative import base_spec_worker, draft_info, spec_types
from sglang_tpu.experimental.speculative.block_info import (
    HostPaddedBlockDraftInput,
)
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.chain_info import HostPaddedChainDraftInput
from sglang_tpu.experimental.speculative.chain_verifier import ChainVerifier, SpecOps
from sglang_tpu.experimental.speculative.spec_types import (
    DraftResult,
    TpuSpecVerifyInput,
)
from sglang_tpu.hooks.experimental_spec import (
    alloc_extend,
    hook_specs,
    initialize_host_batch,
    kimi_spec_defaults,
)
from sglang_tpu.hooks.host_padding import hook_specs as host_padding_hooks

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_WORKER_SELECTION = "sglang_tpu.experimental.speculative.worker_selection"


class _LogprobBlockSpecWorker(TpuBlockSpecWorker):
    supports_logprobs = True


class _GrammarBlockSpecWorker(TpuBlockSpecWorker):
    supports_grammar = True


def _pad(bs):
    return 4 if bs <= 4 else 8


def _module_init(self):
    # Sampler.__init__ needs the TP group.
    torch.nn.Module.__init__(self)


def _tpu_sampler():
    from sglang.srt.layers.sampler import Sampler
    from sglang_tpu.sampler import TpuSampler

    with patch.object(Sampler, "__init__", _module_init):
        return TpuSampler()


def _req(temperature=0.5):
    return SimpleNamespace(
        sampling_params=SamplingParams(temperature=temperature),
        eos_token_ids=None,
        tokenizer=SimpleNamespace(eos_token_id=None, additional_stop_token_ids=None),
        custom_logit_processor=None,
        return_sampling_mask=False,
        return_logprob=False,
        return_hidden_states=False,
        return_hidden_states_mode=CaptureHiddenMode.NULL,
        grammar=None,
        is_prefill_only=False,
    )


def _state(rows):
    bs = len(rows)
    return HostPaddedBlockDraftInput(
        bonus_tokens=torch.ones(bs, dtype=torch.int64),
        new_seq_lens=torch.arange(bs),
        future_indices=torch.tensor(rows),
        nxt_kv_lens_cpu=torch.arange(bs) + 10,
        tpu_host_seq_lens_is_committed=True,
        tpu_verify_cache_candidates=torch.zeros(_pad(bs), 8, dtype=torch.int64),
        tpu_committed_lens=torch.zeros(_pad(bs), dtype=torch.int64),
        tpu_req_pool_indices=torch.zeros(_pad(bs), dtype=torch.int64),
    )


def _select_worker(algorithm, *, last_pp_stage=True):
    """The TPU platform's worker for algorithm on a PP stage, or None for core's own."""
    from sglang_tpu.tpu_platform import TpuSRTPlatform

    stage = SimpleNamespace(pp_group=SimpleNamespace(is_last_rank=last_pp_stage))
    with (
        patch(f"{_WORKER_SELECTION}.model_parallel_is_initialized", return_value=True),
        patch(f"{_WORKER_SELECTION}.get_parallel", return_value=stage),
    ):
        return TpuSRTPlatform().get_speculative_worker_cls(algorithm.name)


class TestExperimentalSpecHooks(CustomTestCase):
    def test_bucket_view_builds_host_bounds_only_when_requested(self):
        original = dict(
            multimodal_inputs=None,
            seq_lens=torch.tensor([5]),
            seq_lens_cpu=torch.tensor([5]),
            seq_lens_sum=5,
            orig_seq_lens=torch.tensor([5]),
            req_pool_indices=torch.tensor([1]),
            req_pool_indices_cpu=torch.tensor([1]),
        )
        state = SimpleNamespace(
            seq_lens=torch.tensor([6, 0]), req_pool_indices=torch.tensor([1, 0])
        )
        bounds = torch.tensor([10, 0])
        for host_kv_rows, overrides in (
            (4, {}),
            (4, {"seq_lens_cpu": None}),
            (None, {}),
        ):
            with self.subTest(host_kv_rows=host_kv_rows, overrides=overrides):
                batch = SimpleNamespace(**original)
                addressing = SimpleNamespace(
                    req_pool_indices_cpu=torch.tensor([1, 0]),
                    padded_kv_lens_after_rows=MagicMock(return_value=(bounds, 10)),
                )
                with base_spec_worker.TpuSpecWorker._bucket_view(
                    batch,
                    bucket_state=state,
                    verify_input=addressing,
                    host_kv_rows=host_kv_rows,
                    **overrides,
                ):
                    self.assertIs(
                        batch.seq_lens_cpu,
                        overrides.get(
                            "seq_lens_cpu", bounds if host_kv_rows is not None else None
                        ),
                    )
                    self.assertEqual(
                        batch.seq_lens_sum, 10 if host_kv_rows is not None else None
                    )
                    self.assertIs(batch.req_pool_indices, state.req_pool_indices)
                for name, value in original.items():
                    self.assertIs(getattr(batch, name), value)
                if host_kv_rows is None:
                    addressing.padded_kv_lens_after_rows.assert_not_called()
                else:
                    addressing.padded_kv_lens_after_rows.assert_called_once_with(4)

    def test_step_selects_rows_before_drafting_and_commits_after_verification(self):
        worker = object.__new__(TpuBlockSpecWorker)
        worker.num_verify_rows = 8
        worker._target_has_linear_attn = True
        worker._block_draft_worker = SimpleNamespace(kv_ring=object())
        batch, rows, drafts, logits, accept, committed = [object() for _ in range(6)]
        bucket = SimpleNamespace(state=SimpleNamespace(seq_lens=object()))
        addressing = SimpleNamespace(verify_plan=object())
        grammar_barrier = MagicMock()
        calls = MagicMock()
        calls.select.return_value = rows
        calls.draft.return_value = drafts
        calls.verify.return_value = logits, accept
        calls.commit.return_value = committed
        with (
            patch.object(base_spec_worker, "select_verify_rows", calls.select),
            patch.object(worker, "draft", calls.draft),
            patch.object(worker, "verify", calls.verify),
            patch.object(worker, "_commit_linear_attn_states", calls.linear),
            patch.object(worker, "commit", calls.commit),
        ):
            result = worker.step(
                batch, bucket, addressing, grammar_barrier=grammar_barrier
            )
        self.assertEqual(result, (committed, logits, accept))
        self.assertEqual(
            [entry[0] for entry in calls.mock_calls],
            ["select", "draft", "verify", "linear", "commit"],
        )
        calls.select.assert_called_once_with(
            addressing.verify_plan, bucket.state.seq_lens, 8
        )
        calls.draft.assert_called_once_with(batch, bucket, rows, addressing)
        calls.verify.assert_called_once_with(
            batch, bucket, rows, drafts, addressing, grammar_barrier=grammar_barrier
        )
        calls.linear.assert_called_once_with(
            batch=batch,
            accept=accept,
            pre_verify_lens=bucket.state.seq_lens,
            verify_input=addressing,
        )
        calls.commit.assert_called_once_with(
            batch, bucket.state, rows, addressing, logits, accept
        )

    def test_grammar_barrier_precedes_mixed_prefill_sampling(self):
        worker = object.__new__(_GrammarBlockSpecWorker)
        events = []
        batch = SimpleNamespace(
            has_grammar=True,
            return_logprob=False,
            sampling_info=None,
            forward_mode=ForwardMode.MIXED,
            is_extend_in_batch=True,
            reqs=[object()],
        )
        draft_input = _state([1])
        draft_input.kv_fence_tail = torch.zeros(1)
        result = SimpleNamespace(next_draft_input=draft_input)

        def extend(*args, **kwargs):
            self.assertEqual(events, ["grammar"])
            events.append("sample")
            return result

        with patch.object(worker, "extend", side_effect=extend):
            actual = worker.forward_batch_generation(
                batch, grammar_barrier=lambda: events.append("grammar")
            )
        self.assertIs(actual, result)
        self.assertEqual(events, ["grammar", "sample"])

    def test_verify_passes_current_draft_metadata_to_target(self):
        worker = object.__new__(TpuBlockSpecWorker)
        worker.num_verify_rows = 2
        worker._simulate_acc_len = 0
        worker._tp_sync = MagicMock()
        worker._verify_top_k_width = None
        worker._verify_argmax_only = False
        worker._rank_check_interval = 0
        worker._rng_step = torch.zeros(1, dtype=torch.int64)
        worker._accept_threshold_single = worker._accept_threshold_acc = 1.0
        worker._block_verification = False
        logits = SimpleNamespace(
            next_token_logits=torch.zeros(2, 4), has_next_token_global_top_k=False
        )
        worker._target_worker = SimpleNamespace(
            forward_batch_generation=MagicMock(
                return_value=SimpleNamespace(logits_output=logits)
            )
        )
        draft = DraftResult(
            torch.tensor([[1]]), None, torch.tensor([1]), torch.tensor([0, 1])
        )
        bucket = SimpleNamespace(
            state=SimpleNamespace(seq_lens=torch.tensor([4])),
            live_mask=torch.tensor([True]),
            temperatures=None,
            top_ks=None,
        )
        metadata = SimpleNamespace()
        accepted = object()
        batch, rows, addressing = object(), object(), object()
        with (
            patch.object(worker, "make_verify_input", return_value=metadata) as make,
            patch.object(
                worker,
                "_build_verify_batch",
                return_value=SimpleNamespace(spec_info=metadata),
            ) as build,
            patch.object(
                worker,
                "verifier",
                ChainVerifier(
                    ops=SpecOps(accept_greedy_step=MagicMock(return_value=accepted))
                ),
            ),
        ):
            result = worker.verify(batch, bucket, rows, draft, addressing)
        make.assert_called_once_with(
            batch=batch,
            verify_tokens=draft.verify_tokens,
            rows=rows,
        )
        self.assertIs(build.call_args.kwargs["spec_info"], metadata)
        self.assertTrue(metadata.keep_outputs_padded)
        self.assertEqual(result, (logits, accepted))
        target = worker.target_worker.forward_batch_generation.call_args.kwargs
        self.assertIs(target["forward_batch"].spec_info, metadata)
        self.assertTrue(target["is_verify"])

    def setUp(self):
        super().setUp()
        # enterContext is 3.11+; CI runs 3.10.
        stack = enter_scope(self, ExitStack())
        context = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            features=SimpleNamespace(
                enable_custom_logit_processor=False, enable_watermark=False
            ),
        )
        stack.enter_context(
            patch(
                "sglang.srt.sampling.sampling_batch_info.get_exec", return_value=context
            )
        )
        stack.enter_context(
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True)
        )
        stack.enter_context(patch("sglang_tpu.experimental._host_batch_padder", None))
        register_host_batch_padder(_pad)
        # Exercise the real registry's descriptor handling and import propagation,
        # then restore every patched binding so this test cannot affect other tests.
        hooks = hook_specs()
        hooks.extend(
            spec
            for spec in host_padding_hooks()
            if spec[0].endswith("._extend_metadata_device")
        )
        for target, hook, kind in hooks:
            owner_path, name = target.rsplit(".", 1)
            owner = pkgutil.resolve_name(owner_path)
            raw = vars(owner).get(name)
            original = getattr(owner, name)
            HookRegistry._apply_target(target, [(kind, hook, None)])
            wrapped = getattr(owner, name)

            def restore(
                owner=owner, name=name, raw=raw, original=original, wrapped=wrapped
            ):
                if raw is None:
                    delattr(owner, name)
                else:
                    setattr(owner, name, raw)
                _propagate_patch(wrapped, original, owner)

            stack.callback(restore)

    def batch(self, rows, spec_algorithm=SpeculativeAlgorithm.DSPARK, overlap=True):
        batch = ScheduleBatch.init_new(
            [_req(0.1 * (i + 1)) for i in range(len(rows))],
            SimpleNamespace(device="cpu"),
            None,
            None,
            SimpleNamespace(
                is_encoder_decoder=False, vocab_size=32, token_id_vocab_size=32
            ),
            enable_overlap=overlap,
            spec_algorithm=spec_algorithm,
        )
        batch.req_pool_indices_cpu = torch.tensor(rows)
        batch.req_pool_indices = torch.tensor(rows)
        batch.seq_lens = torch.arange(len(rows)) + 10
        batch.orig_seq_lens = batch.seq_lens.clone()
        batch.seq_lens_cpu = batch.seq_lens.clone()
        batch.sampling_info = SamplingBatchInfo.from_schedule_batch(batch, 32)
        if uses_host_batch(batch):
            batch.spec_info = _state(rows)
        return batch

    def test_filter_merge_and_snapshot_keep_live_rows_and_relay_identity(self):
        batch = self.batch([2, 5, 8])
        self.assertIsInstance(batch.sampling_info, HostPaddedSamplingInfo)
        self.assertEqual(batch.sampling_info.temperatures.shape, (4, 1))
        snapshot = batch.copy()
        original_rows = snapshot.req_pool_indices
        # No device gather should be attempted: the authoritative rows are on host.
        batch.seq_lens = batch.orig_seq_lens = None
        batch.filter_batch(keep_indices=[0, 2])
        self.assertEqual(batch.req_pool_indices.tolist(), [2, 8])
        self.assertIs(batch.spec_info.future_indices, batch.req_pool_indices)
        self.assertIsNone(batch.spec_info.tpu_verify_cache_candidates)
        self.assertIsNone(batch.seq_lens)
        torch.testing.assert_close(
            batch.sampling_info.temperatures[:, 0], torch.tensor([0.1, 0.3, 1.0, 1.0])
        )
        self.assertIs(snapshot.host_pad_bs, batch.host_pad_bs)
        self.assertEqual(original_rows.tolist(), [2, 5, 8])
        other = self.batch([3, 4, 6])
        batch.merge_batch(other)
        self.assertEqual(batch.req_pool_indices.tolist(), [2, 8, 3, 4, 6])
        self.assertIs(batch.spec_info.future_indices, batch.req_pool_indices)
        self.assertEqual(batch.spec_info.nxt_kv_lens_cpu.tolist(), [10, 12, 10, 11, 12])
        self.assertEqual(len(batch.sampling_info), 5)
        torch.testing.assert_close(
            batch.sampling_info.temperatures[:, 0],
            torch.tensor([0.1, 0.3, 0.1, 0.2, 0.3, 1.0, 1.0, 1.0]),
        )
        forwarded = batch.sampling_info.copy_for_forward()
        self.assertIsInstance(forwarded, HostPaddedSamplingInfo)
        self.assertEqual(len(forwarded), 5)
        self.assertIsNone(forwarded.penalizer_orchestrator)
        self.assertEqual(forwarded.on_device().temperatures.shape, (8, 1))

    def test_host_sampling_params_repack_after_filter(self):
        batch = self.batch([2, 5])
        info = batch.sampling_info
        info.top_ks = torch.tensor([8, 16, 1, 1], dtype=torch.int32)
        info.top_ps = torch.tensor([0.8, 0.9, 1.0, 1.0])
        info.min_ps = torch.tensor([0.1, 0.2, 0.0, 0.0])
        info.sampling_seed = torch.tensor([31, 37, 0, 0], dtype=torch.int64)
        batch.filter_batch(keep_indices=[1])
        expected = {
            "temperatures": (0.2, 1.0),
            "top_ps": (0.9, 1.0),
            "top_ks": (16, 1),
            "min_ps": (0.2, 0.0),
            "sampling_seed": (37, 0),
        }
        for rows in (1, 4, 8):
            with self.subTest(rows=rows):
                params = info.host_params_at(rows)
                for name, (live, fill) in expected.items():
                    value = params[name]
                    self.assertEqual(value.shape[0], rows)
                    self.assertEqual(value.dtype, getattr(info, name).dtype)
                    padded = torch.full_like(value, fill)
                    padded[0] = live
                    self.assertTrue(torch.equal(value, padded), name)
        self.assertEqual(info.top_ks.shape, (4,))
        self.assertIs(info.host_params_at(4)["top_ks"], info.top_ks)

    def test_host_sampling_params_live_row_boundaries(self):
        info = self.batch([2]).sampling_info
        with self.assertRaisesRegex(ValueError, "live batch"):
            info.host_params_at(0)
        info.real_batch_size = 0
        params = info.host_params_at(0)
        self.assertNotIn("sampling_seed", params)
        for value in params.values():
            self.assertEqual(value.shape[0], 0)
        with self.assertRaisesRegex(ValueError, "live batch"):
            info.host_params_at(-1)

    def test_pd_prefill_without_overlap_filters_core_rows(self):
        """A PP PD prefill filters its chunked extend batch without overlap; FutureMap
        owns no rows there, so the filter must keep core's rows and the seed's."""
        with patch(
            "sglang_tpu.hooks.experimental_spec.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode="prefill"),
        ):
            batch = self.batch([2, 5, 8], overlap=False)
        batch.spec_info = HostPaddedBlockDraftInput(
            bonus_tokens=torch.tensor([7, 8, 9]), new_seq_lens=batch.seq_lens
        )
        batch.filter_batch(keep_indices=[0, 2])
        self.assertEqual(batch.req_pool_indices.tolist(), [2, 8])
        self.assertEqual(batch.seq_lens.tolist(), [10, 12])
        self.assertEqual(batch.spec_info.bonus_tokens.tolist(), [7, 9])
        self.assertEqual(batch.spec_info.new_seq_lens.tolist(), [10, 12])

    def test_host_padding_follows_the_worker_not_the_algorithm(self):
        """Without a TpuSpecWorker (no registered padder) batches keep core's rows;
        with one, every algorithm's batches are host padded."""
        with patch("sglang_tpu.experimental._host_batch_padder", None):
            batch = self.batch([2, 5, 8])
        self.assertIs(type(batch.sampling_info), SamplingBatchInfo)
        self.assertFalse(hasattr(batch, "host_pad_bs"))
        batch.input_ids = torch.tensor([20, 50, 80])
        batch.filter_batch(keep_indices=[0, 2])
        self.assertEqual(batch.seq_lens.tolist(), [10, 12])
        self.assertEqual(batch.input_ids.tolist(), [20, 80])
        self.assertEqual(batch.sampling_info.temperatures.shape, (2, 1))
        for algorithm in (SpeculativeAlgorithm.EAGLE, SpeculativeAlgorithm.EAGLE3):
            served = self.batch([1], spec_algorithm=algorithm)
            self.assertIs(served.host_pad_bs, _pad)
            self.assertIsInstance(served.sampling_info, HostPaddedSamplingInfo)

    def test_prefill_staging_and_allocation_remain_on_host(self):
        from sglang.srt.managers.overlap_utils import resolve_forward_inputs
        from sglang.srt.model_executor.forward_batch_info import _extend_metadata_device

        batch = self.batch([2])
        prompt = batch.prefill_input_ids_cpu = torch.tensor([4, 5, 6])
        batch.device = (
            "meta"  # An accidental upload is observable without TPU hardware.
        )
        resolve_forward_inputs(
            batch,
            SimpleNamespace(
                _resolve_spec_extras=lambda batch: None,
                takes_deferred_relay=lambda batch: False,
                flush_deferred_relay=lambda: None,
                prepare_prefill_inputs=lambda batch: None,
            ),
        )
        self.assertIs(batch.input_ids, prompt)
        self.assertIsNone(batch.prefill_input_ids_cpu)
        self.assertEqual(_extend_metadata_device(batch, "meta"), "cpu")
        with patch("sglang_tpu.experimental._host_batch_padder", None):
            plain = self.batch([2])
        self.assertEqual(_extend_metadata_device(plain, "meta"), "meta")
        captured = {}

        def allocate(**kwargs):
            captured.update(kwargs)
            return kwargs["out_cache_loc_host"]

        slots = alloc_extend(
            allocate, None, None, None, None, None, None, 3, batch=batch
        )
        self.assertEqual(slots.device.type, "cpu")
        self.assertEqual(slots.shape, (3,))
        self.assertIsNone(
            alloc_extend(allocate, None, None, None, None, None, None, 3, batch=plain)
        )
        batch.prefill_input_ids_cpu = torch.tensor([1])
        batch.mix_running_indices = torch.tensor([0])
        with self.assertRaisesRegex(AssertionError, "mixed chunks"):
            resolve_forward_inputs(
                batch,
                SimpleNamespace(
                    _resolve_spec_extras=lambda batch: None,
                    takes_deferred_relay=lambda batch: False,
                    flush_deferred_relay=lambda: None,
                    prepare_prefill_inputs=lambda batch: None,
                ),
            )

    def test_worker_publishes_plugin_owned_draft_state(self):
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )
        from sglang_tpu.experimental.speculative.spec_types import SpecState

        state = SpecState(
            torch.tensor([4, 5]), torch.tensor([10, 20]), torch.tensor([1, 2])
        )
        draft = TpuBlockSpecWorker.state_to_spec_info(None, state)
        self.assertIsInstance(draft, HostPaddedBlockDraftInput)
        torch.testing.assert_close(draft.bonus_tokens, state.bonus_tokens)
        torch.testing.assert_close(draft.new_seq_lens, state.seq_lens)

    def test_model_hook_uses_anchor_width_without_changing_parent(self):
        from sglang.srt.models.dflash import DFlashDraftModel
        from sglang.srt.models.dspark import DSparkDraftModel
        from sglang_tpu.hooks.experimental_spec import sample_draft_tokens

        self.assertIsNot(
            DSparkDraftModel.sample_draft_tokens_tpu,
            DFlashDraftModel.sample_draft_tokens_tpu,
        )
        for anchor in (True, False):
            width = 2 if anchor else 3
            hidden = torch.arange(2 * width * 4, dtype=torch.float32).view(-1, 4)
            tokens = torch.arange(2 * width).view(-1)

            expected = hidden.view(2, width, 4)
            if not anchor:
                expected = expected[:, 1:]
            seen = []

            def step_bias(prev_tokens, *, hidden_states, state):
                seen.append((prev_tokens, hidden_states))
                return torch.zeros(()), state

            model = SimpleNamespace(
                gamma=2,
                sample_from_anchor=anchor,
                compute_base_logits=lambda values: (values, None),
                markov_head=SimpleNamespace(
                    init_state=lambda hidden_states: None,
                    step_bias=step_bias,
                    step_logits_dtype=lambda dtype: dtype,
                ),
            )
            result, lattice = DSparkDraftModel.sample_draft_tokens_tpu(
                model, hidden, tokens
            )
            torch.testing.assert_close(result, torch.full((2, 2), 3, dtype=torch.int64))
            self.assertIsNone(lattice)
            torch.testing.assert_close(seen[0][0], torch.tensor([0, width]))
            torch.testing.assert_close(seen[1][0], torch.full((2,), 3))
            for step, (_, step_hidden) in enumerate(seen):
                torch.testing.assert_close(step_hidden, expected[:, step])
        with (
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            sentinel = object()
            self.assertIs(
                sample_draft_tokens(lambda *args: sentinel, None, None, None), sentinel
            )

    def test_markov_walk_matches_the_vanilla_step_rule(self):
        from sglang.srt.models.dspark import VanillaMarkov
        from sglang_tpu.experimental.models.dspark import markov_walk

        torch.manual_seed(0)
        head = VanillaMarkov(vocab_size=6, markov_rank=3)
        base = torch.randn(2, 3, 6)
        anchor = torch.tensor([1, 4])
        hidden = torch.zeros(2, 3, 1)
        greedy = lambda logits, step: logits.argmax(dim=-1)
        tokens, logits = markov_walk(
            head,
            base,
            first_prev_tokens=anchor,
            hidden_states=hidden,
            sampler=greedy,
            collect_corrected=True,
        )
        prev = anchor
        for step in range(3):
            expected = base[:, step] + head.markov_w2(head.markov_w1(prev))
            torch.testing.assert_close(logits[:, step], expected)
            prev = expected.argmax(dim=-1)
            torch.testing.assert_close(tokens[:, step], prev)

        head.step_softcap, head.step_vocab_limit = 2.0, 4
        _, capped = markov_walk(
            head,
            base,
            first_prev_tokens=anchor,
            hidden_states=hidden,
            sampler=greedy,
            collect_corrected=True,
        )
        self.assertTrue(torch.isinf(capped[..., 4:]).all())
        torch.testing.assert_close(
            capped[:, 0, :4], torch.tanh(logits[:, 0, :4] / 2) * 2
        )

    def test_sampled_block_is_a_pure_function_of_rng_step(self):
        """Every TP rank compiles the walk alone and never syncs it: the same
        rng_step must give the same drafts, and greedy rows the argmax of q."""
        from sglang.srt.models.dspark import VanillaMarkov
        from sglang_tpu.experimental.speculative.dspark.dspark_draft_worker import (
            sample_block_drafts,
        )

        torch.manual_seed(0)
        vocab, hidden, gamma = 32, 8, 3
        proj = torch.randn(hidden, vocab)
        model = SimpleNamespace(
            sample_from_anchor=False,
            markov_head=VanillaMarkov(vocab_size=vocab, markov_rank=4),
            compute_base_logits=lambda h: (h @ proj, None),
        )
        block = torch.randn(4, gamma + 1, hidden)
        bonus = torch.tensor([1, 2, 3, 4])
        temperatures = torch.ones(4)
        # Row 0 greedy (top_k 1); the rest sample the full softmax.
        top_ks = torch.tensor([1, vocab, vocab, vocab], dtype=torch.int32)

        def draw(step):
            return sample_block_drafts(
                model, block, bonus, temperatures, top_ks, torch.tensor([step])
            )

        tokens, q, verify = draw(5)
        again, _, _ = draw(5)
        torch.testing.assert_close(tokens, again)
        self.assertEqual(q.dtype, torch.float32)
        self.assertEqual(tuple(q.shape), (4, gamma, vocab))
        torch.testing.assert_close(tokens[0], q[0].argmax(dim=-1))
        torch.testing.assert_close(verify.view(4, -1)[:, 0], bonus)
        torch.testing.assert_close(verify.view(4, -1)[:, 1:], tokens)
        draws = torch.stack([draw(step)[0][1:] for step in range(16)])
        self.assertGreater(len(torch.unique(draws.view(16, -1), dim=0)), 1)

    def test_mixed_window_block_draft_keeps_one_full_pool(self):
        from sglang_tpu.experimental.speculative.block_draft_worker import (
            TpuBlockDraftWorker,
        )

        def config(swa, full):
            return SimpleNamespace(
                is_hybrid_swa=True,
                is_layer_types_hybrid_swa=False,
                swa_attention_layer_ids=swa,
                full_attention_layer_ids=full,
            )

        mixed = TpuBlockDraftWorker._draft_model_config(None, config([0, 1], [2]))
        self.assertFalse(mixed.is_hybrid_swa or mixed.is_layer_types_hybrid_swa)
        self.assertIsNone(mixed.swa_attention_layer_ids)
        self.assertIsNone(mixed.full_attention_layer_ids)
        window_only = TpuBlockDraftWorker._draft_model_config(None, config([0, 1], []))
        self.assertTrue(window_only.is_hybrid_swa)
        self.assertEqual(window_only.swa_attention_layer_ids, [0, 1])

    def test_draft_without_fc_takes_the_raw_target_features(self):
        from torch import nn

        from sglang.srt.models.dflash import DFlashDraftModel
        from sglang_tpu.compilation.spec_decode_compile_policy_dflash import (
            DFlashSpecDecodeCompilePolicyMixin,
        )

        draft = DFlashDraftModel.__new__(DFlashDraftModel)
        nn.Module.__init__(draft)
        draft.fc, draft.num_context_features = None, 3
        policy = SimpleNamespace(
            model_runner=SimpleNamespace(model=draft), dflash_hidden_size=16
        )
        self.assertEqual(
            DFlashSpecDecodeCompilePolicyMixin._infer_dflash_target_hidden_size(policy),
            48,
        )

    def test_extend_seeds_each_request_from_its_last_prompt_row(self):
        seeds = []
        worker = object.__new__(TpuBlockSpecWorker)
        worker.device = "cpu"
        worker._bucket_sizes = lambda: (4, 8)
        worker._block_draft_worker = SimpleNamespace(
            seed_draft_state=lambda **kwargs: seeds.append(kwargs)
        )
        batch = SimpleNamespace(
            reqs=[None, None],
            extend_lens=[3, 5],
            req_pool_indices_cpu=torch.tensor([7, 2, 0]),
        )
        hidden = torch.zeros(16, 4)
        worker._seed_after_extend(batch, hidden)
        (seed,) = seeds
        self.assertIs(seed["target_hidden"], hidden)
        self.assertEqual(seed["stride"], 0)
        self.assertEqual(seed["last_rows"].tolist(), [2, 7, 0, 0, 0, 0, 0, 0])
        self.assertEqual(seed["req_pool_indices"].tolist(), [7, 2, 0, 0, 0, 0, 0, 0])

    def test_either_flag_enables_the_experimental_worker(self):
        from sglang_tpu.experimental import (
            is_experimental_mtp,
            is_experimental_spec_worker,
        )

        for experimental, no_d2h in ((True, False), (False, True), (False, False)):
            with (
                envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(experimental),
                envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(no_d2h),
            ):
                for algo in (SpeculativeAlgorithm.DFLASH, SpeculativeAlgorithm.DSPARK):
                    self.assertEqual(
                        is_experimental_spec_worker(algo), experimental or no_d2h
                    )
                self.assertEqual(
                    is_experimental_mtp(SpeculativeAlgorithm.EAGLE),
                    experimental or no_d2h,
                )

    def test_overlap_utils_tpu_imports_without_the_hook_package(self):
        """Core overlap_utils imports overlap_utils_tpu while the scheduler module
        is still initializing; pulling in sglang_tpu.hooks there (whose PP hooks
        import Scheduler) killed every TPU scheduler with a circular import."""
        code = (
            "import sys, sglang_tpu.overlap_utils_tpu; "
            "sys.exit(int(any(m.startswith('sglang_tpu.hooks') for m in sys.modules)))"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode()[-2000:])

    def test_hot_path_hooks_register_only_with_the_flag_on(self):
        """With both flags off the default spec path must run no extra wrappers."""
        hot = {
            "sglang.srt.speculative.spec_utils.spec_prepare_for_decode",
            "sglang.srt.speculative.eagle_disaggregation.build_eagle_disagg_draft_input",
            "sglang.srt.speculative.dflash_disaggregation.build_dflash_disagg_draft_input",
            "sglang.srt.speculative.dspark_disaggregation.build_dspark_disagg_draft_input",
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch."
            "post_forward_mlp_sync_batch",
        }
        with (
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            off = {target for target, _, _ in hook_specs()}
        on = {target for target, _, _ in hook_specs()}
        self.assertFalse(hot & off)
        self.assertEqual(hot & on, hot)

    def test_chain_draft_prompt_reads_the_next_token_of_each_row(self):
        from sglang_tpu.experimental.speculative.chain_spec_worker import (
            fill_sampled_tails,
            shift_prompt_tokens,
        )

        # Request 0 finishes its prompt; request 1 is a chunk followed by token 22.
        shifted, row_reqs, is_sampled = shift_prompt_tokens(
            torch.tensor([10, 11, 12, 20, 21]),
            extend_lens=[3, 2],
            padded_tokens=8,
            chunked_row=1,
            next_prompt_token=22,
            vocab_size=100,
        )
        torch.testing.assert_close(row_reqs, torch.tensor([0, 0, 0, 1, 1, 0, 0, 0]))
        self.assertEqual(is_sampled.nonzero().view(-1).tolist(), [2])
        draft_ids = fill_sampled_tails(
            shifted, row_reqs, is_sampled, torch.tensor([7, 8, 0, 0])
        )
        torch.testing.assert_close(draft_ids[:5], torch.tensor([11, 12, 7, 21, 22]))

    def test_chain_draft_rows_hand_rpa_the_pre_row_length(self):
        """TARGET_VERIFY RPA adds the row width itself; a post-row length let draft
        steps attend stale draft KV and cut chain acceptance by ~13%."""
        from sglang_tpu.experimental.speculative.spec_ops import (
            build_chain_block_inputs,
            build_draft_block_inputs,
        )
        from sglang_tpu.experimental.speculative.spec_types import VerifyRows

        seq_lens = torch.tensor([10, 20, 0])
        live = torch.tensor([True, True, False])
        positions = seq_lens[:, None] + torch.arange(4)
        rows = VerifyRows(
            positions=positions,
            cache_locs=positions,
            flat_positions=positions.reshape(-1),
            flat_cache_locs=positions.reshape(-1),
            first_cache_locs=positions[:, 0],
        )
        step = build_chain_block_inputs(
            torch.tensor([1, 2, 3]), rows, seq_lens, live, 2
        )
        self.assertEqual(step.seq_lens.tolist(), [12, 22, 0])
        self.assertEqual(step.positions.tolist(), [12, 22, 2])
        extend = build_chain_block_inputs(
            torch.zeros((3, 4), dtype=torch.int64), rows, seq_lens, live, 0
        )
        self.assertEqual(extend.seq_lens.tolist(), [10, 20, 0])
        block = build_draft_block_inputs(
            torch.tensor([1, 2, 3]), rows, seq_lens, live, 0, 4
        )
        self.assertEqual(block.seq_lens.tolist(), [14, 24, 0])

    def test_mtp_takes_the_chain_paths_only_when_enabled(self):
        from sglang_tpu.experimental import is_experimental_spec_worker
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )
        from sglang_tpu.experimental.speculative.chain_spec_worker import (
            TpuChainSpecWorker,
        )
        from sglang_tpu.hooks.experimental_spec import (
            need_topk,
            prepare_spec_decode,
            spec_need_hidden_states,
            supports_kv_free_fence,
            supports_tpu_direct_compile,
        )

        mtp = SpeculativeAlgorithm.from_string("NEXTN")
        spec_args = SimpleNamespace(speculative_algorithm="NEXTN")
        prepared = []
        draft_input = MagicMock(spec=HostPaddedChainDraftInput)
        draft_input.prepare_for_decode.side_effect = prepared.append
        batch = SimpleNamespace(
            spec_algorithm=mtp, host_pad_bs=lambda bs: bs, spec_info=draft_input
        )
        core_batch = SimpleNamespace(spec_algorithm=mtp, spec_info=draft_input)
        core_prepare = lambda batch: prepared.append("core")  # noqa: E731
        core_fence = lambda algo, *, copies_draft_tail: True  # noqa: E731
        with envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True):
            self.assertFalse(is_experimental_spec_worker(SpeculativeAlgorithm.EAGLE3))
            self.assertIs(_select_worker(mtp), TpuChainSpecWorker)
            self.assertIs(
                _select_worker(SpeculativeAlgorithm.DFLASH), TpuBlockSpecWorker
            )
            prepare_spec_decode(core_prepare, batch)
            # commit writes KV after the accept outputs; only the copied
            # kv_fence_tail lets the fence cover it, for every family.
            for algo in (mtp, SpeculativeAlgorithm.DFLASH, SpeculativeAlgorithm.EAGLE3):
                for copies_draft_tail in (True, False):
                    self.assertEqual(
                        supports_kv_free_fence(
                            core_fence, algo, copies_draft_tail=copies_draft_tail
                        ),
                        copies_draft_tail,
                    )
            self.assertFalse(need_topk(lambda algo: True, mtp))
            self.assertTrue(supports_tpu_direct_compile(lambda algo: False, mtp))
            with patch(
                "sglang_tpu.hooks.experimental_spec.get_spec", return_value=spec_args
            ):
                # The carry stays in the draft's table, so FutureMap relays no hidden.
                self.assertFalse(spec_need_hidden_states(lambda: True))
        self.assertEqual(prepared, [batch])
        with (
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            self.assertIs(_select_worker(mtp), TpuEagleWorker)
            # Off the flag, init_new never sets host_pad_bs, so core prepares.
            prepare_spec_decode(core_prepare, core_batch)
            self.assertTrue(
                supports_kv_free_fence(core_fence, mtp, copies_draft_tail=True)
            )
            self.assertTrue(need_topk(lambda algo: True, mtp))
            self.assertFalse(supports_tpu_direct_compile(lambda algo: False, mtp))
            with patch(
                "sglang_tpu.hooks.experimental_spec.get_spec", return_value=spec_args
            ):
                self.assertTrue(spec_need_hidden_states(lambda: True))
        self.assertEqual(prepared, [batch, "core"])

    def test_experimental_block_drafts_opt_into_the_pd_decode_swa_hicache(self):
        """DSpark joins DFlash under the PD decode SWA HiCache on the experimental worker."""
        from sglang_tpu.hooks.experimental_spec import supports_pd_decode_swa_hicache

        def core(algo):
            return algo.supports_pd_decode_swa_hicache()

        with envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True):
            self.assertTrue(
                supports_pd_decode_swa_hicache(core, SpeculativeAlgorithm.DSPARK)
            )
            self.assertTrue(
                supports_pd_decode_swa_hicache(core, SpeculativeAlgorithm.EAGLE3)
            )
        with (
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            self.assertFalse(
                supports_pd_decode_swa_hicache(core, SpeculativeAlgorithm.DSPARK)
            )

    def test_host_relayed_draft_state_filters_with_host_indices(self):
        """A PP PD prefill keeps the relayed EAGLE draft state on host; filtering
        it with device indices would compile per batch on the device."""
        from sglang.srt.speculative.eagle_info import EagleDraftInput
        from sglang_tpu.hooks.experimental_spec import filter_spec_input

        spec_info = EagleDraftInput(
            topk_p=torch.ones(3, 1),
            topk_index=torch.zeros(3, 1, dtype=torch.int64),
            hidden_states=torch.zeros(3, 4),
            bonus_tokens=torch.arange(3),
        )
        batch = SimpleNamespace(spec_info=spec_info, enable_overlap=False)
        seen = []
        filter_spec_input(
            lambda b, keep, keep_device: seen.append(keep_device),
            batch,
            [0, 2],
            "device-indices",
        )
        self.assertEqual(seen[0].tolist(), [0, 2])
        batch.spec_info = None
        filter_spec_input(
            lambda b, keep, keep_device: seen.append(keep_device),
            batch,
            [0],
            "device-indices",
        )
        self.assertEqual(seen[1], "device-indices")

    def test_host_relayed_dflash_draft_state_filters_with_host_indices(self):
        """DFlash's relayed draft state stays on host too; device indices can't index it."""
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
        from sglang_tpu.hooks.experimental_spec import filter_spec_input

        spec_info = DFlashDraftInputV2(
            topk_p=torch.ones(3, 1),
            topk_index=torch.zeros(3, 1, dtype=torch.int64),
            bonus_tokens=torch.arange(3),
            new_seq_lens=torch.arange(3),
            hidden_states=torch.zeros(3, 4),
        )
        batch = SimpleNamespace(spec_info=spec_info, enable_overlap=False)
        seen = []
        filter_spec_input(
            lambda b, keep, keep_device: seen.append(keep_device),
            batch,
            [1, 2],
            "device-indices",
        )
        self.assertEqual(seen[0].tolist(), [1, 2])

    def test_dflash_kv_fence_tail_reads_layer_buffers_of_any_rank(self):
        """A plugin's pool (_mha_kv_pool_cls) may give its layer buffers another rank than 5."""
        from sglang_tpu.experimental.speculative import block_draft_worker
        from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

        class PluginPool(TpuFusedMHATokenToKVPool):
            def __init__(self, shape):
                self.kv_buffer = [torch.zeros(shape), torch.zeros(shape)]

        def write_draft_kv(*, kv_pool, **_):
            kv_pool.kv_buffer[-1].fill_(1)

        for shape in ((3, 2, 4, 8, 16), (3, 2, 4, 32)):
            pool = PluginPool(shape)
            worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    token_to_kv_pool=pool, req_to_token_pool=SimpleNamespace(size=2)
                ),
                _draft_model=lambda: SimpleNamespace(project_target_hidden=lambda h: h),
            )
            with patch.object(
                block_draft_worker, "dflash_write_draft_kv", write_draft_kv
            ):
                tail = block_draft_worker.TpuBlockDraftWorker._write_draft_kv_eager(
                    worker,
                    target_hidden=torch.zeros(2, 8),
                    cache_loc=torch.arange(2),
                    positions=torch.arange(2),
                )
            # The last layer's first row, read after the write.
            torch.testing.assert_close(tail, torch.ones(shape)[0, 0].sum().reshape(1))

    def test_pp_stages_before_the_last_get_no_draft(self):
        """Under PP only the last stage hosts the draft; an earlier stage building one
        would bind the target embedding or lm_head its stage does not hold."""
        from sglang_tpu.experimental.speculative.pipeline_stage_worker import (
            TpuPipelineStageWorker,
        )

        algorithms = (
            SpeculativeAlgorithm.EAGLE3,
            SpeculativeAlgorithm.DFLASH,
            SpeculativeAlgorithm.DSPARK,
        )
        with envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True):
            for algorithm in algorithms:
                self.assertIs(
                    _select_worker(algorithm, last_pp_stage=False),
                    TpuPipelineStageWorker,
                )
        with (
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            # Core's PP-aware driver builds no draft on an earlier stage.
            self.assertIs(
                _select_worker(SpeculativeAlgorithm.EAGLE3, last_pp_stage=False),
                TpuEagleWorker,
            )
            for algorithm in algorithms[1:]:
                self.assertIsNone(_select_worker(algorithm, last_pp_stage=False))

    def test_only_a_pd_prefill_host_pads_without_overlap(self):
        """PP runs a PD prefill without overlap; decode relays through FutureMap,
        so a non-overlap decode must still refuse host padding."""
        batch = SimpleNamespace(enable_overlap=False)
        with patch("sglang_tpu.experimental._host_batch_padder", _pad):
            for mode, allowed in (
                ("prefill", True),
                ("decode", False),
                ("null", False),
            ):
                with patch(
                    "sglang_tpu.hooks.experimental_spec.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode=mode),
                ):
                    if allowed:
                        self.assertIs(initialize_host_batch(batch).host_pad_bs, _pad)
                    else:
                        with self.assertRaisesRegex(ValueError, "overlap"):
                            initialize_host_batch(SimpleNamespace(enable_overlap=False))

    def test_kimi_spec_defaults_yield_only_to_experimental_block_spec(self):
        def original(server_args):
            raise ValueError("core refused")

        for algo, experimental, passes in (
            ("DSPARK", True, True),
            ("DSPARK", False, False),
            ("DFLASH", True, True),
            ("DFLASH", False, False),
            ("EAGLE", True, False),
        ):
            args = SimpleNamespace(speculative_algorithm=algo)
            with (
                self.subTest(algo=algo, experimental=experimental),
                envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(experimental),
                envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(experimental),
                patch(
                    "sglang.srt.arg_groups.overrides.resolving_view",
                    side_effect=lambda server_args: server_args,
                ),
            ):
                if passes:
                    self.assertIsNone(kimi_spec_defaults(original, args))
                else:
                    with self.assertRaisesRegex(ValueError, "core refused"):
                        kimi_spec_defaults(original, args)

    def test_draft_merge_preserves_right_hand_length_metadata(self):
        left, right = _state([1]), _state([2, 3])
        left.nxt_kv_lens_cpu = left.nxt_kv_lens_sum = None
        right.nxt_kv_lens_sum = int(right.nxt_kv_lens_cpu.sum())
        merged_rows = torch.tensor([1, 2, 3])
        left.merge_batch(right, future_indices=merged_rows)
        self.assertIs(left.nxt_kv_lens_cpu, right.nxt_kv_lens_cpu)
        self.assertEqual(left.nxt_kv_lens_sum, right.nxt_kv_lens_sum)
        self.assertTrue(left.tpu_host_seq_lens_is_committed)
        self.assertIs(left.future_indices, merged_rows)

    def test_sampler_samples_live_logits_at_the_host_bucket(self):
        """An outer logits processor emits 3 live rows; HOST_PADDED sampling
        params sit at bucket 4, and sampling still returns the bucket rows."""
        from sglang_tpu.sampler import TpuSampler

        sampler = _tpu_sampler()
        info = HostPaddedSamplingInfo(
            temperatures=torch.ones((4, 1)),
            top_ps=torch.ones(4),
            top_ks=torch.ones(4, dtype=torch.int32),
            min_ps=torch.zeros(4),
            is_all_greedy=True,
            is_any_greedy=True,
            need_top_p_sampling=False,
            need_top_k_sampling=True,
            need_min_p_sampling=False,
            vocab_size=8,
            device="cpu",
            host_pad_bs=_pad,
            real_batch_size=3,
        )
        logits = torch.randn(3, 8)
        tokens = sampler(
            LogitsProcessorOutput(next_token_logits=logits),
            info,
            False,
            None,
            None,
            torch.zeros(4, dtype=torch.int64),
        )
        self.assertIsInstance(sampler, TpuSampler)
        self.assertEqual(tokens.shape, (4,))
        self.assertEqual(tokens[:3].tolist(), logits.argmax(-1).tolist())

    def test_worker_installs_the_tpu_sampler(self):
        """A plain Sampler (--sampling-backend pytorch) cannot read HOST_PADDED
        host params, so the worker swaps in TpuSampler."""
        from sglang.srt.layers.sampler import Sampler
        from sglang_tpu.experimental.speculative import base_spec_worker
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )
        from sglang_tpu.sampler import TpuSampler

        class _Stop(Exception):
            pass

        def init(custom_processors):
            runner = SimpleNamespace(sampler=object.__new__(Sampler))
            worker = object.__new__(TpuBlockSpecWorker)
            with (
                patch.object(
                    base_spec_worker,
                    "get_parallel",
                    return_value=SimpleNamespace(pp_size=1),
                ),
                patch.object(Sampler, "__init__", _module_init),
                # Stop right after the sampler is installed.
                patch.object(base_spec_worker, "get_dp_tp_group", side_effect=_Stop),
            ):
                with self.assertRaises(_Stop):
                    base_spec_worker.TpuSpecWorker.__init__(
                        worker,
                        SimpleNamespace(model_runner=runner, device="cpu"),
                        None,
                        3,
                    )
            return runner

        self.assertIsInstance(init(False).sampler, TpuSampler)
        # Enabling the server feature alone must not stop startup.
        self.assertIsInstance(init(True).sampler, TpuSampler)

    def test_worker_rejects_mixed_phase_dp_steps(self):
        """Under DP attention, prefill coordination lets one rank prefill while
        another decodes; the worker must refuse, not desync."""
        from sglang.srt.environ import envs as srt_envs
        from sglang_tpu.experimental.speculative import base_spec_worker
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        class _Stop(Exception):
            pass

        class _Parallel:
            pp_size = 1

            @property
            def attn_tp_size(self):
                # Reached only past the mixed-phase check.
                raise _Stop

        def init(*, dp_attention, coordination=False):
            runner = SimpleNamespace(sampler=_tpu_sampler())
            worker = object.__new__(TpuBlockSpecWorker)
            with (
                patch.object(
                    base_spec_worker, "get_parallel", return_value=_Parallel()
                ),
                patch.object(base_spec_worker, "get_dp_tp_group", return_value=None),
                patch.object(base_spec_worker, "SpecTpSync", lambda group: None),
                patch.object(
                    base_spec_worker,
                    "is_dp_attention_enabled",
                    return_value=dp_attention,
                ),
                srt_envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(
                    coordination
                ),
            ):
                base_spec_worker.TpuSpecWorker.__init__(
                    worker,
                    SimpleNamespace(model_runner=runner, device="cpu"),
                    None,
                    3,
                )

        with self.assertRaisesRegex(NotImplementedError, "mixed prefill/decode"):
            init(dp_attention=True, coordination=True)
        with self.assertRaises(_Stop):
            init(dp_attention=False, coordination=True)
        with self.assertRaises(_Stop):
            init(dp_attention=True)

    def test_idle_dp_rank_mirrors_the_whole_step(self):
        """An idle DP rank runs the active step's forwards and syncs in order (the
        greedy draft, verify, commit) on all-padding rows; a skipped one leaves
        its peers hanging in the collective."""
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )
        from sglang_tpu.experimental.speculative.spec_types import (
            DraftResult,
            SpecState,
        )
        from sglang_tpu.host_metadata_cache import HostMetadataCache

        worker = object.__new__(TpuBlockSpecWorker)
        worker._host_metadata_cache = HostMetadataCache()
        calls = []
        drafts = torch.zeros((4, 2), dtype=torch.int64)

        def draft(batch, bucket, rows, verify_input):
            calls.append(("draft", bucket.temperatures, bucket.live_mask.any().item()))
            return DraftResult(
                draft_tokens=drafts, draft_logits=None, num_verify_drafts=None
            )

        worker.draft = draft
        worker._forward_idle_verify = lambda **kwargs: (
            calls.append(("verify", kwargs["verify_tokens"].shape)) or "out"
        )
        worker.commit = lambda *args: calls.append(
            ("commit", args[4], args[5].accept_lens.tolist())
        )
        worker._device_zeros = lambda rows: torch.zeros((rows,), dtype=torch.int64)
        zeros = torch.zeros((4,), dtype=torch.int64)
        state = SpecState(bonus_tokens=zeros, seq_lens=zeros, req_pool_indices=zeros)
        worker._forward_idle_step(batch=None, state=state, rows=None, verify_input=None)
        self.assertEqual(
            calls,
            [
                ("draft", None, False),
                # Flat [pbs * (gamma + 1)] verify rows.
                ("verify", torch.Size([12])),
                ("commit", "out", [0, 0, 0, 0]),
            ],
        )

    def test_target_token_sync_has_one_shape_on_every_dp_rank(self):
        """Every DP rank must issue extend's target-token sync at one shape; an idle
        rank (no rows) syncing a different shape than its peers hangs them."""
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        worker = object.__new__(TpuBlockSpecWorker)
        synced = []
        worker._tp_sync = SimpleNamespace(
            sync=lambda site, values: synced.append(tuple(values.shape)) or values
        )
        worker._compile_policy = lambda: SimpleNamespace(_extend_compile_cap=lambda: 8)
        tokens = torch.tensor([5, 6, 7])
        worker._dp_attention = True
        self.assertEqual(worker.sync_target_tokens(tokens).tolist(), [5, 6, 7])
        self.assertEqual(worker.sync_target_tokens(tokens[:0]).tolist(), [])
        self.assertEqual(synced, [(8,), (8,)])
        worker._dp_attention = False
        self.assertIs(worker.sync_target_tokens(tokens), tokens)

    def test_idle_draft_prefill_runs_the_peers_token_bucket(self):
        """An idle DP rank's draft prefill pads to the token bucket its peers run;
        the synced live counts would pick other attention collectives and hang."""
        from sglang_tpu.experimental.speculative import chain_spec_worker
        from sglang_tpu.experimental.speculative.chain_spec_worker import (
            TpuChainSpecWorker,
        )

        worker = object.__new__(TpuChainSpecWorker)
        worker.device = "cpu"
        forwarded = []
        worker._draft_runner = SimpleNamespace(forward=forwarded.append)
        worker._chain_draft_worker = SimpleNamespace(
            draft_context=ExitStack, dsa_seed_topk_width=None
        )
        idle_batch = SimpleNamespace(global_num_tokens_cpu=[780, 0])
        target_hidden = torch.zeros((8192, 4))
        with patch.object(
            chain_spec_worker.ForwardBatch, "init_new", return_value=idle_batch
        ):
            worker._forward_idle_draft_prefill(None, target_hidden=target_hidden)
        (forward_batch,) = forwarded
        self.assertEqual(forward_batch.global_num_tokens_cpu, [8192, 8192])
        self.assertEqual(forward_batch.global_num_tokens_gpu.tolist(), [8192, 8192])
        # Core's DP unpadding of the relabeled idle rank reads this backup.
        self.assertEqual(tuple(forward_batch.hidden_states_backup.shape), (0, 4))

    def test_dp_attention_rejects_a_draft_head_sharded_over_full_tp(self):
        """A draft sharing a target head sharded over the full TP group drafts from one
        shard inside its attention-TP group: acceptance collapses with no error. A
        head sharded over the draft's own group (built in its scope) is fine."""
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
        from sglang_tpu.experimental.speculative.base_spec_worker import (
            _check_draft_lm_head_group,
        )

        def head(*, use_attn_tp_group, tp_size):
            lm_head = object.__new__(VocabParallelEmbedding)
            lm_head.__dict__.update(
                enable_tp=True, use_attn_tp_group=use_attn_tp_group, tp_size=tp_size
            )
            return lm_head

        def check(lm_head, attn_tp_size):
            _check_draft_lm_head_group(
                SimpleNamespace(lm_head=lm_head), attn_tp_size=attn_tp_size
            )

        for attn_tp_size in (1, 4):
            with self.assertRaisesRegex(ValueError, "--enable-dp-lm-head"):
                check(head(use_attn_tp_group=False, tp_size=8), attn_tp_size)
        # Target head under --enable-dp-lm-head; a draft head built in the draft's
        # scope, where the narrowed group reports use_attn_tp_group False.
        check(head(use_attn_tp_group=True, tp_size=4), 4)
        check(head(use_attn_tp_group=False, tp_size=4), 4)
        check(head(use_attn_tp_group=False, tp_size=1), 1)
        check(None, 4)

    def test_block_dp_attention_drafts_greedy(self):
        """Under DP attention the block draft never samples: peers and idle ranks
        must issue the same draft sync, and sampled requests take target-only accept."""
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        worker = object.__new__(TpuBlockSpecWorker)
        worker._block_draft_worker = SimpleNamespace(kv_ring=None)
        greedy = torch.ones((4, 2), dtype=torch.int64)
        worker._forward_draft_block = lambda **kwargs: (None, greedy, None)
        worker._sync_greedy_drafts = lambda tokens: tokens
        worker._sample_draft_block = lambda *args, **kwargs: SimpleNamespace(
            draft_tokens="sampled",
            draft_logits="logits",
            verify_tokens=None,
            draft_candidates=None,
        )
        worker._all_drafts = {4: None}
        bucket = SimpleNamespace(
            state=SimpleNamespace(
                seq_lens=torch.zeros(4), bonus_tokens=None, req_pool_indices=None
            ),
            live_mask=None,
            temperatures=torch.ones(4),
            top_ks=torch.ones(4),
            target_candidates=False,
        )
        results = {}
        for sampled in (True, False):
            worker._sampled_drafts = sampled
            results[sampled] = worker.draft(None, bucket, None, None)
        self.assertEqual(results[True].draft_tokens, "sampled")
        self.assertIs(results[False].draft_tokens, greedy)
        self.assertIsNone(results[False].draft_logits)

    def test_tpu_opts_experimental_spec_into_dp_attention(self):
        """Core rejects DFLASH with DP attention unless the platform opts in; every
        experimental worker serves DP attention, core's DFlash worker does not."""
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        platform = TpuSRTPlatform()
        for enabled in (True, False):
            with (
                envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(enabled),
                envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(enabled),
            ):
                for algorithm in ("DFLASH", "DSPARK", "EAGLE3", "NEXTN"):
                    with self.subTest(algorithm=algorithm, enabled=enabled):
                        self.assertEqual(
                            platform.supports_speculative_dp_attention(algorithm),
                            enabled,
                        )

    def test_pd_seeds_reach_decode_as_host_padded_inputs(self):
        """A PD decode server's prebuilt batch must carry the experimental input
        type (decode prep and filter/merge reject core's), built on host: core's
        device-side seed ops compile once per live bs."""
        from sglang_tpu.experimental.speculative.chain_info import (
            HostPaddedChainDraftInput,
        )
        from sglang_tpu.hooks.experimental_spec import (
            build_disagg_block_input,
            build_disagg_eagle_input,
        )

        def core(*args):
            raise AssertionError("core seed builder must not run")

        reqs = [
            SimpleNamespace(
                output_topk_p=torch.tensor([0.5]),
                output_topk_index=torch.tensor([7]),
                hidden_states_tensor=torch.full((4,), float(i)),
                output_dsa_topk_indices=torch.tensor([i, 9], dtype=torch.int32),
            )
            for i in range(2)
        ]
        rows = torch.tensor([3, 5])

        def batch(algorithm):
            return SimpleNamespace(
                host_pad_bs=_pad,
                enable_overlap=True,
                device="cpu",
                reqs=reqs,
                spec_algorithm=algorithm,
                seq_lens=torch.tensor([11, 21], dtype=torch.int32),
                req_pool_indices=rows,
                req_pool_indices_cpu=rows,
                req_to_token_pool=None,
            )

        future_map = MagicMock()
        bonus = torch.tensor([7, 9])

        def check_relayed(draft):
            self.assertIs(draft.future_indices, rows)
            self.assertEqual(draft.new_seq_lens.tolist(), [11, 21])
            self.assertEqual(draft.new_seq_lens.dtype, torch.int64)
            self.assertFalse(draft.tpu_host_seq_lens_is_committed)
            future_map.publish.assert_called_once()
            payload = future_map.stash.call_args.args[1]
            self.assertIs(payload.bonus_tokens, bonus)
            future_map.reset_mock()
            return payload

        # MTP (core resolves NEXTN to EAGLE) and EAGLE3 both keep the seed in the
        # chain carry table.
        for algorithm in (SpeculativeAlgorithm.EAGLE, SpeculativeAlgorithm.EAGLE3):
            seeded = []
            with patch(
                "sglang_tpu.experimental._pd_carry_seeder",
                lambda *args: seeded.append(args),
            ):
                chain = build_disagg_eagle_input(
                    core, batch(algorithm), bonus, future_map
                )
            self.assertIsInstance(chain, HostPaddedChainDraftInput)
            check_relayed(chain)
            ((indices, hidden, dsa_topk),) = seeded
            self.assertIs(indices, rows)
            self.assertEqual(hidden[:, 0].tolist(), [0.0, 1.0])
            # With index sharing the prefill's DSA top-k rides along.
            self.assertEqual(dsa_topk.tolist(), [[0, 9], [1, 9]])

        for algorithm in (SpeculativeAlgorithm.DFLASH, SpeculativeAlgorithm.DSPARK):
            block = build_disagg_block_input(core, batch(algorithm), bonus, future_map)
            self.assertIsInstance(block, HostPaddedBlockDraftInput)
            check_relayed(block)

        plain = batch(SpeculativeAlgorithm.EAGLE3)
        plain.host_pad_bs = None
        sentinel = object()
        self.assertIs(
            build_disagg_eagle_input(lambda *a: sentinel, plain, bonus, future_map),
            sentinel,
        )
        self.assertIs(
            build_disagg_block_input(lambda *a: sentinel, plain, bonus, future_map),
            sentinel,
        )

    def test_pd_seed_resets_reused_gdn_checkpoint_offsets(self):
        """A reused decode slot keeps its previous occupant's verify read offset;
        the transferred GDN state sits in checkpoint row 0, so the seed resets it."""
        from sglang.srt.configs.mamba_utils import (
            Mamba2CacheParams,
            Mamba2StateDType,
            Mamba2StateShape,
        )
        from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
        from sglang_tpu.hooks.experimental_spec import _reset_pd_checkpoints
        from sglang_tpu.mamba_pool import TpuMambaPool

        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=8,
            n_groups=1,
            num_heads=2,
            head_dim=4,
            state_size=4,
            conv_kernel=4,
        )
        mamba_pool = TpuMambaPool(
            size=3,
            spec_state_size=3,
            cache_params=Mamba2CacheParams(
                dtype=Mamba2StateDType(conv=torch.float32, temporal=torch.float32),
                layers=[0],
                shape=shape,
            ),
            mamba_layer_ids=[0],
            device="cpu",
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=1,
        )
        mamba_pool.checkpoint_read_offsets.fill_(2)
        pool = MagicMock(spec=HybridReqToTokenPool)
        pool.mamba_pool = mamba_pool
        reqs = [
            # Allocation stores a 0-d slot tensor.
            SimpleNamespace(kv=SimpleNamespace(mamba_pool_idx=torch.tensor(i)))
            for i in (1, 3)
        ]
        _reset_pd_checkpoints(SimpleNamespace(req_to_token_pool=pool, reqs=reqs))
        self.assertEqual(mamba_pool.checkpoint_read_offsets.tolist(), [2, -1, 2, -1])

    def test_pd_carry_seed_writes_at_the_batch_bucket(self):
        """The decode-side carry write must keep the warmed bucket shape; padded
        rows land on the reserved pool row 0."""
        from sglang_tpu.experimental.speculative.chain_spec_worker import (
            TpuChainSpecWorker,
        )

        worker = object.__new__(TpuChainSpecWorker)
        worker.device = "cpu"
        worker._pad_bs = _pad
        worker._draft_runner = SimpleNamespace(dtype=torch.float32)
        carry = torch.zeros((8, 2))
        seed_table = torch.full((8, 5), 7, dtype=torch.int32)
        worker._chain_draft_worker = SimpleNamespace(
            carry=MagicMock(wraps=carry), dsa_seed_topk_table=seed_table
        )
        seeds = torch.tensor([[4, 5, 6], [8, 9, -1]], dtype=torch.int32)
        worker._seed_carry(torch.tensor([3, 5]), torch.ones((2, 2)), seeds)
        (dim, rows, hidden), _ = worker._chain_draft_worker.carry.index_copy_.call_args
        self.assertEqual(rows.tolist(), [3, 5, 0, 0])
        self.assertEqual(hidden.shape, (4, 2))
        self.assertEqual(carry[3].tolist(), [1.0, 1.0])
        self.assertEqual(carry[0].tolist(), [0.0, 0.0])
        # With index sharing the DSA seed rows are padded with -1 to the table width.
        self.assertEqual(seed_table[3].tolist(), [4, 5, 6, -1, -1])
        self.assertEqual(seed_table[1].tolist(), [7] * 5)

    def _retraction_worker(self, draft_pool, *, mode="decode", backup="cpu_tensor"):
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        worker = object.__new__(TpuBlockSpecWorker)
        worker._draft_worker = SimpleNamespace(
            draft_runners=(SimpleNamespace(token_to_kv_pool=draft_pool),)
        )
        disagg = SimpleNamespace(
            disaggregation_mode=mode, disaggregation_decode_retraction_backup=backup
        )
        get_disagg = patch(
            "sglang_tpu.experimental.speculative.base_spec_worker.get_disagg",
            return_value=disagg,
        )
        return worker, get_disagg

    def test_cpu_retraction_restores_draft_kv_at_resumed_slots(self):
        """A PD decode request retracted with a CPU backup must resume with its
        own draft KV, not whatever its newly allocated slots hold."""
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        draft_pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=2,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        old_slots, new_slots = torch.tensor([3, 4, 5]), torch.tensor([9, 10, 11])
        draft_pool.k_buffer[0][old_slots] = 7.0
        draft_pool.v_buffer[0][old_slots] = 8.0
        req_to_token = torch.zeros((4, 8), dtype=torch.int64)
        req_to_token[1, :3] = old_slots
        req_to_token[2, :3] = new_slots
        req = object.__new__(Req)
        req.origin_input_ids = [1, 2, 3]
        req.output_ids = [4]
        req.kv = SimpleNamespace(req_pool_idx=1, mamba_pool_idx=None, holds_mamba=False)
        target_allocator = MagicMock()
        target_allocator.get_kvcache.return_value.cpu_copy_carries_mamba = True
        req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)

        worker, get_disagg = self._retraction_worker(draft_pool)
        with get_disagg:
            draft_kv_pools = worker.retraction_draft_kv_pools
        req.offload_kv_cache(
            req_to_token_pool, target_allocator, draft_kv_pools=draft_kv_pools
        )
        # Resume lands on another req pool row whose slots held other KV.
        req.kv.req_pool_idx = 2
        draft_pool.k_buffer[0][new_slots] = -1.0
        draft_pool.v_buffer[0][new_slots] = -1.0
        req.load_kv_cache(req_to_token_pool, target_allocator)
        self.assertTrue(bool((draft_pool.k_buffer[0][new_slots] == 7.0).all()))
        self.assertTrue(bool((draft_pool.v_buffer[0][new_slots] == 8.0).all()))

    def test_unbackable_draft_pool_refuses_cpu_retraction_at_startup(self):
        """A draft pool without a CPU copy must fail when the scheduler reads the
        pools at startup, not resume requests over stale draft KV."""
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        mla_pool = object.__new__(MLATokenToKVPool)
        worker, get_disagg = self._retraction_worker(mla_pool)
        with get_disagg, self.assertRaisesRegex(NotImplementedError, "draft KV"):
            worker.retraction_draft_kv_pools
        # No CPU backup is taken off a decode server or with another backend.
        for mode, backup in (("prefill", "cpu_tensor"), ("decode", "none")):
            worker, get_disagg = self._retraction_worker(
                mla_pool, mode=mode, backup=backup
            )
            with get_disagg:
                self.assertEqual(worker.retraction_draft_kv_pools, (mla_pool,))

    def test_per_batch_checks_refuse_only_unsupported_requests(self):
        """Filtered sampling needs the sort-free filter (the sort-based target
        keeps different boundary ties), but greedy rows (top_k = 1) do not; custom
        logit processors are refused per batch, not at startup."""
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        worker = object.__new__(TpuBlockSpecWorker)
        worker._bsearch_filtering = False

        def batch(top_k=1, top_p=1.0, custom=False):
            sampling_info = SimpleNamespace(
                logit_bias=None,
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                penalizer_orchestrator=None,
                sampling_seed=None,
                has_custom_logit_processor=custom,
                vocab_size=32,
                top_ks=torch.tensor([1, top_k], dtype=torch.int32),
                top_ps=torch.tensor([1.0, top_p]),
                min_ps=torch.zeros(2),
            )
            return SimpleNamespace(
                has_grammar=False, return_logprob=False, sampling_info=sampling_info
            )

        check = worker._check_supported
        check(batch=batch(), pp_proxy_tensors=None)
        # Temperature-only sampled row: no filter needed.
        check(batch=batch(top_k=1 << 30), pp_proxy_tensors=None)
        with self.assertRaisesRegex(NotImplementedError, "BSEARCH"):
            check(batch=batch(top_k=1 << 30, top_p=0.9), pp_proxy_tensors=None)
        with self.assertRaisesRegex(NotImplementedError, "custom logit processors"):
            check(batch=batch(custom=True), pp_proxy_tensors=None)
        worker._bsearch_filtering = True
        with patch(
            "sglang_tpu.experimental.speculative.base_spec_worker._sampled_row_filters",
            side_effect=AssertionError("bsearch path must skip host filter reductions"),
        ):
            check(batch=batch(top_k=1 << 30, top_p=0.9), pp_proxy_tensors=None)

        penalized = batch(top_k=1 << 30, top_p=0.9)
        penalized.sampling_info.acc_additive_penalties = torch.full((2, 32), -0.5)
        with self.assertRaisesRegex(NotImplementedError, "penalties"):
            check(batch=penalized, pp_proxy_tensors=None)
        worker.supports_additive_penalties = True
        check(batch=penalized, pp_proxy_tensors=None)
        for name, value in (
            ("acc_scaling_penalties", torch.ones(2, 32)),
            ("logit_bias", torch.zeros(2, 32)),
            ("penalizer_orchestrator", SimpleNamespace(is_required=True)),
        ):
            with self.subTest(unsupported=name):
                with patch.object(penalized.sampling_info, name, value):
                    with self.assertRaisesRegex(NotImplementedError, "penalties"):
                        check(batch=penalized, pp_proxy_tensors=None)

    def test_block_draft_input_relays_through_the_future_map(self):
        """RelayPayload.from_draft_input reads the EAGLE seed slots of every draft
        input; the block input left them out and every DFlash/DSpark startup died."""
        from sglang.srt.managers.overlap_utils import RelayPayload

        payload = RelayPayload.from_draft_input(_state([1, 2]))
        self.assertEqual(payload.bonus_tokens.tolist(), [1, 1])
        self.assertIsNone(payload.topk_p)
        self.assertIsNone(payload.hidden_states)

    def test_decode_prep_accumulates_penalties_before_forward_snapshot(self):
        batch = self.batch([0, 1], spec_algorithm=SpeculativeAlgorithm.EAGLE)
        for req in batch.reqs:
            req.origin_input_ids = [1]
            req.output_ids = []
            req.kv = SimpleNamespace(kv_committed_len=4, kv_allocated_len=32)
            req.decode_batch_idx = 0
        batch.reqs[0].sampling_params.presence_penalty = 0.5
        batch.reqs[0].sampling_params.frequency_penalty = 0.25
        batch.reqs[0].sampling_params.top_p = 0.9
        batch.sampling_info = SamplingBatchInfo.from_schedule_batch(batch, 32)
        batch.req_to_token_pool = SimpleNamespace(host_resident=True)
        batch.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
        snapshots = []
        with (
            patch.object(batch, "maybe_evict_swa"),
            patch.object(
                draft_info, "max_speculative_num_draft_tokens", return_value=4
            ),
            patch.object(draft_info.HostPaddedDraftInput, "_plan_verify_window"),
        ):
            for tokens, repeated_penalty in (([2], -0.75), ([2], -1.0), ([4, 5], -1.0)):
                batch.reqs[0].output_ids.extend(tokens)
                batch.reqs[1].output_ids.extend(tokens)
                spec_prepare_for_decode(batch)
                expected = torch.zeros(2, 32)
                expected[0, 2] = repeated_penalty
                if tokens == [4, 5]:
                    # Match EAGLE's relaxed policy: only the last emitted token
                    # is accumulated for each speculative decode preparation.
                    expected[0, 5] = -0.75
                accumulated = torch.zeros_like(expected)
                batch.sampling_info.penalizer_orchestrator.accumulate_additive_penalties(
                    accumulated
                )
                self.assertTrue(torch.equal(accumulated, expected))
                snapshot = batch.sampling_info.copy_for_forward()
                self.assertTrue(torch.equal(snapshot.acc_additive_penalties, expected))
                self.assertIsNone(snapshot.penalizer_orchestrator)
                snapshots.append(snapshot)
        self.assertEqual(snapshots[0].acc_additive_penalties[0, 2].item(), -0.75)
        self.assertEqual(snapshots[0].acc_additive_penalties[0, 5].item(), 0.0)

    def test_decode_prep_reserves_two_windows_and_keeps_committed_host_lengths(self):
        """prepare_for_decode reserves 2 * N tokens past the committed length,
        plans the verify window on host from the committed lengths, and refuses
        a device-resident pool."""
        page_size, num_draft_tokens = 4, 3
        worker_factory = MagicMock(return_value=TpuBlockSpecWorker)
        reqs = [
            SimpleNamespace(
                kv=SimpleNamespace(kv_committed_len=c, kv_allocated_len=a),
                decode_batch_idx=0,
                lora_id=None,
            )
            for c, a in ((5, 8), (10, 20))
        ]
        batch = SimpleNamespace(
            reqs=reqs,
            batch_size=lambda: len(reqs),
            maybe_evict_swa=lambda: None,
            req_to_token_pool=SimpleNamespace(
                host_resident=True,
                req_to_token=torch.arange(3 * 32).reshape(3, 32),
            ),
            token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
            tree_cache=None,
            req_pool_indices=torch.tensor([1, 2]),
            req_pool_indices_cpu=torch.tensor([1, 2]),
            device="cpu",
            enable_overlap=True,
            return_logprob=False,
            has_grammar=False,
            sampling_info=self.batch([1, 2]).sampling_info,
            spec_algorithm=SimpleNamespace(create_worker=worker_factory),
        )
        allocations = []
        spec = SimpleNamespace(
            speculative_num_draft_tokens=2,
            speculative_draft_window_size=None,
        )
        draft = HostPaddedBlockDraftInput(
            bonus_tokens=torch.zeros(2, dtype=torch.int64),
            new_seq_lens=torch.zeros(2, dtype=torch.int64),
        )
        server_args = object()
        with (
            patch.object(draft_info, "get_spec", return_value=spec),
            patch.object(draft_info, "get_server_args", return_value=server_args),
            patch.object(
                draft_info,
                "max_speculative_num_draft_tokens",
                return_value=num_draft_tokens,
            ),
            patch.object(
                draft_info,
                "allocate_and_assign_decode_cache",
                lambda **kwargs: allocations.append(kwargs),
            ),
        ):
            draft.prepare_for_decode(batch)
            # Committed 5 + 6 rounds up to 12; 20 already covers 10 + 6.
            self.assertEqual(allocations[0]["nxt_kv_lens_cpu"].tolist(), [12, 20])
            self.assertEqual(allocations[0]["num_needed_tokens"], 4)
            self.assertEqual([r.kv.kv_allocated_len for r in reqs], [12, 20])
            self.assertEqual([r.decode_batch_idx for r in reqs], [1, 1])
            self.assertEqual(batch.seq_lens_cpu.tolist(), [5, 10])
            self.assertEqual(batch.seq_lens_sum, 15)
            self.assertTrue(draft.tpu_host_seq_lens_is_committed)
            # Window [committed, committed + 2N) of each request's pool row.
            self.assertEqual(
                draft.tpu_verify_cache_candidates.tolist(),
                [list(range(32 + 5, 32 + 11)), list(range(64 + 10, 64 + 16))],
            )
            self.assertEqual(draft.tpu_committed_lens.tolist(), [5, 10])
            self.assertEqual(draft.tpu_req_pool_indices.tolist(), [1, 2])

            # A shorter active step still trails a preceding full-width commit.
            batch.spec_info = draft
            for padded_bs in (2, 4):
                with self.subTest(padded_bs=padded_bs):
                    plan = TpuSpecVerifyInput.from_batch(
                        batch, num_verify_rows=2, padded_bs=padded_bs
                    )
                    self.assertEqual(plan.host_len_slack, num_draft_tokens)
                    # A hybrid-SWA draft maps the live host rows to its SWA slots.
                    self.assertIs(
                        plan.verify_cache_candidates_cpu,
                        draft.tpu_verify_cache_candidates,
                    )
                    # One upload: each row's window slots, then its committed base.
                    self.assertEqual(
                        plan.verify_plan.tolist(),
                        [list(range(37, 43)) + [5], list(range(74, 80)) + [10]]
                        + [[0] * 7] * (padded_bs - 2),
                    )
                    self.assertEqual(
                        plan.req_pool_indices.tolist(), [1, 2] + [0] * (padded_bs - 2)
                    )
                    if padded_bs == 2:
                        self.assertIs(plan.req_pool_indices, batch.req_pool_indices)
            with self.assertRaisesRegex(ValueError, "reserved KV window"):
                TpuSpecVerifyInput.from_batch(batch, num_verify_rows=4, padded_bs=4)

            # Page-addressed attention still reserves both windows and keeps
            # the host slack, but has no token-slot gather or device addressing.
            with (
                patch.object(
                    HostPaddedBlockDraftInput, "needs_verify_cache_locs", False
                ),
                patch.object(
                    draft_info,
                    "gather_dflash_candidate_window",
                    side_effect=AssertionError("unused token-slot gather"),
                ),
                patch.object(
                    spec_types,
                    "padded_h2d",
                    side_effect=AssertionError("unused addressing upload"),
                ),
            ):
                draft.prepare_for_decode(batch)
                plan = TpuSpecVerifyInput.from_batch(
                    batch, num_verify_rows=2, padded_bs=2
                )
                self.assertIsNone(plan.verify_plan)
                self.assertIs(plan.req_pool_indices, batch.req_pool_indices)
                self.assertEqual(plan.host_len_slack, num_draft_tokens)
                self.assertEqual(plan.seq_lens_cpu.tolist(), [5, 10])
                self.assertEqual([r.kv.kv_allocated_len for r in reqs], [12, 20])
                self.assertTrue(draft.tpu_host_seq_lens_is_committed)
                self.assertEqual(len(allocations), 1)

            # Request validation and KV planning use the selected worker's
            # capability, including an input constructed outside the worker.
            batch.return_logprob = True
            worker = object.__new__(TpuBlockSpecWorker)
            with self.assertRaisesRegex(NotImplementedError, "logprobs"):
                worker._check_supported(batch=batch, pp_proxy_tensors=None)
            draft.prepare_for_decode(batch)
            self.assertFalse(draft.tpu_host_seq_lens_is_committed)
            self.assertIsNone(draft.tpu_verify_cache_candidates)
            # Scoring can use the same window when the algorithm keeps the
            # ordinary N + 1 token commit bound.
            worker_factory.return_value = _LogprobBlockSpecWorker
            worker = object.__new__(_LogprobBlockSpecWorker)
            worker._bsearch_filtering = True
            worker._check_supported(batch=batch, pp_proxy_tensors=None)
            draft.prepare_for_decode(batch)
            self.assertTrue(draft.tpu_host_seq_lens_is_committed)
            self.assertEqual(draft.tpu_verify_cache_candidates.shape, (2, 6))
            worker_factory.assert_called_with(server_args)

            batch.return_logprob = False
            batch.has_grammar = True
            with self.assertRaisesRegex(NotImplementedError, "grammar"):
                worker._check_supported(batch=batch, pp_proxy_tensors=None)
            draft.prepare_for_decode(batch)
            self.assertIsNone(draft.tpu_verify_cache_candidates)
            worker_factory.return_value = _GrammarBlockSpecWorker
            worker = object.__new__(_GrammarBlockSpecWorker)
            worker._bsearch_filtering = True
            worker._check_supported(batch=batch, pp_proxy_tensors=None)
            draft.prepare_for_decode(batch)
            plan = TpuSpecVerifyInput.from_batch(batch, num_verify_rows=2, padded_bs=4)
            self.assertEqual(plan.host_len_slack, num_draft_tokens)
            self.assertEqual(plan.verify_plan.shape, (4, 7))

            batch.req_to_token_pool.host_resident = False
            with self.assertRaisesRegex(RuntimeError, "host-resident"):
                draft.prepare_for_decode(batch)

    def test_block_spec_worker_init_cuda_graphs_skips_decode_warmups_only_on_pp_non_decode(
        self,
    ):
        from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker

        all_warmups = ["base", "block", "sampling", "extend", "snapshot"]
        cases = (
            (1, "null", all_warmups),
            (1, "prefill", all_warmups),
            (1, "decode", all_warmups),
            (8, "prefill", ["base", "extend", "snapshot"]),
            (8, "null", ["base", "extend", "snapshot"]),
            (8, "decode", all_warmups),
        )
        for pp_size, mode, expected in cases:
            with self.subTest(pp_size=pp_size, mode=mode):
                calls: list[str] = []
                worker = object.__new__(TpuBlockSpecWorker)
                worker._sampled_drafts = True
                worker._block_draft_worker = SimpleNamespace(seeds_draft_state=False)
                worker._warmup_draft_block_inputs = lambda c=calls: c.append("block")
                worker._warmup_draft_sampling = lambda c=calls: c.append("sampling")
                worker._warmup_extend_draft_inputs = lambda c=calls: c.append("extend")
                with (
                    patch.object(
                        TpuSpecWorker,
                        "init_cuda_graphs",
                        side_effect=lambda c=calls: c.append("base"),
                    ),
                    patch(
                        "sglang_tpu.experimental.speculative.block_spec_worker.get_parallel",
                        return_value=SimpleNamespace(pp_size=pp_size),
                    ),
                    patch(
                        "sglang_tpu.experimental.speculative.block_spec_worker.get_disagg",
                        return_value=SimpleNamespace(disaggregation_mode=mode),
                    ),
                    patch(
                        "sglang_tpu.experimental.speculative.block_spec_worker.snapshot_recompilation_baseline",
                        side_effect=lambda c=calls: c.append("snapshot"),
                    ),
                ):
                    worker.init_cuda_graphs()
                self.assertEqual(calls, expected)

    def test_draft_context_patches_the_pp_group_only_under_pp(self):
        from contextlib import contextmanager

        from sglang_tpu.experimental.speculative import draft_worker as dw
        from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
            TpuDflashDraftWorker,
        )

        events: list[str] = []

        @contextmanager
        def rec(name: str):
            events.append(name)
            yield

        for has_pp, expected in ((False, ["tp"]), (True, ["pp", "tp"])):
            events.clear()
            worker = object.__new__(TpuDflashDraftWorker)
            worker._has_pp = has_pp
            worker.parallel_layout = object()
            with (
                patch.object(dw, "draft_tp_context", side_effect=lambda _: rec("tp")),
                patch.object(dw, "draft_pp_context", side_effect=lambda: rec("pp")),
            ):
                with worker.draft_context():
                    pass
            self.assertEqual(events, expected)

    def test_select_block_step_matches_the_unfused_ops_on_every_plan_map(self):
        from sglang_tpu.experimental.speculative.spec_ops import (
            build_draft_block_inputs,
            select_block_step,
            select_verify_rows,
        )

        # Two packed maps: target slots [bs, 8] + SWA slots [bs, 8] + base [bs, 1].
        target_cands = torch.arange(24, dtype=torch.int64).reshape(3, 8) + 10
        swa_cands = torch.arange(24, dtype=torch.int64).reshape(3, 8) + 100
        committed = torch.tensor([20, 30, 0], dtype=torch.int64)
        seq_lens = torch.tensor([22, 31, 0], dtype=torch.int64)
        bonus_tokens = torch.tensor([7, 8, 0], dtype=torch.int64)
        live_mask = torch.tensor([True, True, False])
        rng_step = torch.tensor([5], dtype=torch.int64)
        plan = torch.cat((target_cands, swa_cands, committed[:, None]), dim=1)

        step = select_block_step(
            plan, 2, seq_lens, 4, bonus_tokens, live_mask, 99, 4, rng_step
        )
        expected_target = select_verify_rows(
            torch.cat((target_cands, committed[:, None]), dim=1), seq_lens, 4
        )
        expected_swa = select_verify_rows(
            torch.cat((swa_cands, committed[:, None]), dim=1), seq_lens, 4
        )
        expected_inputs = build_draft_block_inputs(
            bonus_tokens, expected_target, seq_lens, live_mask, 99, 4
        )
        self.assertEqual(len(step.rows), 2)
        for got, exp in zip(step.rows[0], expected_target):
            torch.testing.assert_close(got, exp)
        for got, exp in zip(step.rows[1], expected_swa):
            torch.testing.assert_close(got, exp)
        for got, exp in zip(step.draft_inputs, expected_inputs):
            torch.testing.assert_close(got, exp)
        torch.testing.assert_close(
            step.next_rng_step, torch.tensor([6], dtype=torch.int64)
        )

    def test_block_worker_advances_rng_step_under_real_draft_token_simulation(self):
        """Real-draft-token simulation skips verifier.accept; commit must still
        advance _rng_step so sampled block drafts vary across decode steps."""
        from contextlib import nullcontext

        from sglang_tpu.experimental.speculative.spec_types import (
            AcceptResult,
            BucketState,
            SpecState,
        )

        for sim_len, sim_real, use_kv_ring, expected_step in (
            (3, True, False, 1),
            (3, True, True, 1),
            (0, False, False, 0),
        ):
            with self.subTest(
                sim_len=sim_len, sim_real=sim_real, use_kv_ring=use_kv_ring
            ):
                worker = object.__new__(TpuBlockSpecWorker)
                worker.num_verify_rows = 4
                worker._draft_block_width = 4
                worker._mask_token_id = 99
                worker._simulate_acc_len = sim_len
                worker._simulate_real_tokens = sim_real
                worker._rng_step = torch.zeros((1,), dtype=torch.int64)
                worker._block_draft_worker = SimpleNamespace(
                    full_to_swa=None,
                    swa_ring_pool=None,
                    kv_ring=object() if use_kv_ring else None,
                    seeds_draft_state=False,
                    draft_context=nullcontext,
                    write_draft_kv=lambda **kw: torch.zeros(1),
                )
                worker._target_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(
                        ngram_embedding_manager=SimpleNamespace(engram_hasher=None)
                    )
                )
                plan = torch.zeros((2, 9), dtype=torch.int64)
                state = SpecState(
                    bonus_tokens=torch.tensor([5, 0], dtype=torch.int64),
                    seq_lens=torch.tensor([10, 0], dtype=torch.int64),
                    req_pool_indices=torch.tensor([1, 0], dtype=torch.int64),
                )
                bucket = BucketState(
                    key=state.req_pool_indices,
                    state=state,
                    live_mask=torch.tensor([True, False]),
                    temperatures=None,
                    top_ks=None,
                )
                verify_input = TpuSpecVerifyInput(
                    verify_plan=plan,
                    verify_cache_candidates_cpu=None,
                    req_pool_indices=state.req_pool_indices,
                    req_pool_indices_cpu=state.req_pool_indices,
                    seq_lens_cpu=torch.tensor([10]),
                    host_len_slack=0,
                    future_indices=None,
                    verify_plan_maps=1,
                )
                rows = worker.select_step_rows(bucket, verify_input)
                # Before commit (during draft), _rng_step stays at 0 so step 0 uses 0.
                self.assertEqual(int(worker._rng_step.item()), 0)
                if use_kv_ring:
                    worker._draft_kv_rows = lambda r, _vi, _sl: r
                accept = AcceptResult(
                    num_correct_drafts=torch.tensor([2, 0]),
                    bonus_tokens=torch.tensor([6, 0]),
                    accept_tokens=torch.zeros((2, 4), dtype=torch.int64),
                    accept_lens=torch.tensor([3, 0], dtype=torch.int32),
                    next_seq_lens=torch.tensor([13, 0], dtype=torch.int64),
                    window_tokens=torch.zeros((8,), dtype=torch.int64),
                    window_seq_lens=torch.tensor([14, 0], dtype=torch.int64),
                    live_mask=bucket.live_mask,
                    last_steps=torch.tensor([2, -1], dtype=torch.int64),
                )
                logits_output = SimpleNamespace(hidden_states=torch.zeros((8, 4)))
                worker.commit(None, state, rows, verify_input, logits_output, accept)
                self.assertEqual(int(worker._rng_step.item()), expected_step)

    def test_forward_idle_step_uses_passed_idle_bucket_live_mask(self):
        from sglang_tpu.experimental.speculative.spec_types import (
            BucketState,
            DraftResult,
            SpecState,
        )

        # Bug regression: _forward_idle_decode passes idle_bucket into
        # _forward_idle_step, which must read idle_bucket.live_mask instead of
        # an unbound local variable.
        worker = object.__new__(TpuBlockSpecWorker)
        seen_masks = []
        worker.verifier = SimpleNamespace(
            ops=SimpleNamespace(
                finalize_accept=lambda _d, _z, _b, _s, mask: (
                    seen_masks.append(mask) or "accept"
                )
            )
        )
        worker._device_zeros = lambda n: torch.zeros(n, dtype=torch.int64)
        state = SpecState(
            bonus_tokens=torch.zeros(2, dtype=torch.int64),
            seq_lens=torch.zeros(2, dtype=torch.int64),
            req_pool_indices=torch.zeros(2, dtype=torch.int64),
        )
        live_mask = torch.zeros(2, dtype=torch.bool)
        idle_bucket = BucketState(
            key=state.req_pool_indices,
            state=state,
            live_mask=live_mask,
            temperatures=None,
            top_ks=None,
        )
        draft_result = DraftResult(
            draft_tokens=torch.zeros((2, 3), dtype=torch.int64),
            draft_logits=None,
            num_verify_drafts=torch.zeros(2, dtype=torch.int32),
            verify_tokens=torch.zeros(8, dtype=torch.int64),
        )
        committed = []
        with (
            patch.object(worker, "draft", return_value=draft_result),
            patch.object(worker, "_forward_idle_verify", return_value="logits"),
            patch.object(worker, "commit", side_effect=lambda *a: committed.append(a)),
        ):
            worker._forward_idle_step(
                batch=object(),
                state=state,
                rows=object(),
                verify_input=object(),
                idle_bucket=idle_bucket,
            )
        self.assertEqual(len(seen_masks), 1)
        self.assertIs(seen_masks[0], live_mask)
        self.assertEqual(len(committed), 1)


if __name__ == "__main__":
    unittest.main()
