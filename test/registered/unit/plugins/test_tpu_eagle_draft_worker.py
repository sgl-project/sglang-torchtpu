"""TPU draft execution for core's EAGLE driver: TpuEagleDraftWorker and TpuEagleWorker.

Core's EagleDraftWorker leaves three things to the platform: a fresh copy of each
eager step's cache locations, the compiled multi-step draft loop, and the fused
draft-extend row selection with top-1. These cases moved here from the shared
EAGLE draft-worker tests, which AMD CI also runs without the TPU plugin.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_flags
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker, EAGLEWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation.compiled_forward_shim import (
    CompiledForwardShim,
    in_model_forward_active,
)
from sglang_tpu.compilation.spec_decode_compile_policy_eagle3 import (
    SpecDecoderTpuCompilePolicy,
)
from sglang_tpu.eagle_worker_tpu import (
    TpuEagleDraftWorker,
    TpuEagleWorker,
)

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_DRAFT_WORKER = "sglang_tpu.eagle_worker_tpu"
_CORE = "sglang.srt.speculative.eagle_worker_v2"


def _fake_server_args(**fields):
    """server_args stand-in: carries fields and the override() entry point."""
    ns = SimpleNamespace(**fields)

    def _override(source, **updates):
        for key, value in updates.items():
            setattr(ns, key, value)

    ns.override = _override
    return ns


def _make_worker(cls, *, num_steps: int, num_draft_tokens: int):
    worker = object.__new__(cls)
    worker.topk = 1
    worker.device = "cpu"
    worker.speculative_num_steps = num_steps
    worker.speculative_num_draft_tokens = num_draft_tokens
    worker.server_args = _fake_server_args(
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=8)),
        max_running_requests=8,
    )
    return worker


def _torch_compile(enabled: bool):
    return patch(
        f"{_DRAFT_WORKER}.get_flags",
        return_value=SimpleNamespace(
            capture=SimpleNamespace(enable_torch_compile=enabled)
        ),
    )


class TestTpuEagleDraftStepCacheLoc(CustomTestCase):
    def setUp(self):
        # _rebuild_topk1_chain_buffers sizes its preallocation from the
        # published max_running_requests.
        override = get_context().override_server_args(max_running_requests=8)
        override.install()
        self.addCleanup(override.restore)

    def _draft_step_cache_locs(self, cls):
        worker = _make_worker(cls, num_steps=3, num_draft_tokens=4)
        worker.hot_token_id = None
        worker.index_share_for_mtp_iteration = False
        worker.seed_dsa_topk_from_draft_extend = False
        worker.draft_attn_backend = SimpleNamespace(attn_backends=[None, None])
        worker._rebuild_topk1_chain_buffers()

        observed_cache_locs = []

        def draft_forward(forward_batch):
            observed_cache_locs.append(forward_batch.out_cache_loc)
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=torch.zeros((1, 2)),
                    hidden_states=forward_batch.spec_info.hidden_states,
                )
            )

        worker.draft_runner = SimpleNamespace(
            canary_manager=None,
            forward=draft_forward,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["GptOssForCausalLM"]),
                model_is_mrope=False,
            ),
        )
        forward_batch = SimpleNamespace(
            # an idle draft decode batch routes to _draft_forward_idle before touching KV.
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            input_ids=None,
            out_cache_loc=torch.arange(3),
            positions=torch.zeros(1, dtype=torch.long),
            draft_step_fold=None,
            moe_num_token_non_padded=None,
            spec_info=SimpleNamespace(
                topk_p=torch.ones((1, 1)),
                topk_index=torch.zeros((1, 1), dtype=torch.long),
                hidden_states=torch.zeros((1, 2)),
            ),
        )
        worker.draft_forward(forward_batch)
        return observed_cache_locs

    def test_tpu_draft_owns_per_step_cache_loc(self):
        # A compiled graph input must not change its storage offset between calls.
        locs = self._draft_step_cache_locs(TpuEagleDraftWorker)
        self.assertEqual([loc.item() for loc in locs], [0, 1])
        self.assertTrue(all(loc._base is None for loc in locs))

    def test_core_draft_keeps_the_step_slice(self):
        locs = self._draft_step_cache_locs(EagleDraftWorker)
        self.assertEqual([loc.item() for loc in locs], [0, 1])
        self.assertTrue(all(loc._base is not None for loc in locs))


class TestTpuEagleFusedDraft(CustomTestCase):
    def test_fused_steps_support_both_compile_tracers(self):
        worker = _make_worker(TpuEagleDraftWorker, num_steps=3, num_draft_tokens=4)
        with _torch_compile(True):
            worker.server_args.tpu_compile_tracer = "dynamo"
            self.assertTrue(worker._should_fuse_draft_steps())

            worker.server_args.tpu_compile_tracer = "direct"
            self.assertTrue(worker._should_fuse_draft_steps())

    def test_eager_tpu_does_not_enter_compiled_draft_loop(self):
        """Eager MTP must not call methods missing from NoopCompilePolicy."""
        worker = _make_worker(TpuEagleDraftWorker, num_steps=3, num_draft_tokens=4)
        with _torch_compile(False):
            self.assertFalse(worker._should_fuse_draft_steps())
        single_step = _make_worker(TpuEagleDraftWorker, num_steps=1, num_draft_tokens=2)
        with _torch_compile(True):
            self.assertFalse(single_step._should_fuse_draft_steps())

    def test_core_worker_never_fuses_draft_steps(self):
        worker = _make_worker(EagleDraftWorker, num_steps=3, num_draft_tokens=4)
        with get_flags().capture.override(enable_torch_compile=True):
            self.assertFalse(worker._should_fuse_draft_steps())
        with self.assertRaises(NotImplementedError):
            worker._fused_draft_forward(SimpleNamespace())

    def test_fused_steps_thread_per_step_inputs(self):
        worker = _make_worker(TpuEagleDraftWorker, num_steps=3, num_draft_tokens=4)
        worker.hot_token_id = None

        calls = []

        def model_forward(input_ids, positions, forward_batch):
            calls.append(
                (
                    input_ids.clone(),
                    forward_batch.input_ids.clone(),
                    forward_batch.spec_info.rpa_draft_kv_lens.clone(),
                    forward_batch.spec_info.hidden_states.clone(),
                    forward_batch.out_cache_loc.clone(),
                    positions.clone(),
                )
            )
            return SimpleNamespace(
                next_token_logits=torch.tensor([[0.0, 1.0]]),
                hidden_states=forward_batch.spec_info.hidden_states + 10,
            )

        # The rebind-vs-copy branch reads the draft policy's tracer, so the
        # fixture must carry the policy the fused loop is compiled by.
        worker.draft_runner = SimpleNamespace(
            model=SimpleNamespace(forward=model_forward),
            compile_policy=SimpleNamespace(tracer="direct"),
        )
        forward_batch = SimpleNamespace(
            input_ids=None,
            positions=torch.tensor([5]),
            out_cache_loc=None,
            spec_info=SimpleNamespace(
                hidden_states=torch.zeros((1, 2)),
                rpa_draft_kv_lens=None,
            ),
        )
        out_cache_loc = torch.tensor([[20], [21]])

        def select_step(i, topk_p, topk_index, hidden_states, scores, topk):
            del topk_p, topk_index, scores, topk
            token = torch.tensor([[100 + i]])
            return token, hidden_states + 1, None, (None, token, None)

        with patch(f"{_DRAFT_WORKER}.select_top_k_tokens", side_effect=select_step):
            tree = worker._fused_draft_steps(
                forward_batch,
                torch.ones((1, 1)),
                torch.zeros((1, 1), dtype=torch.long),
                torch.zeros((1, 2)),
                out_cache_loc,
                None,
                torch.tensor([99], dtype=torch.long),
                torch.tensor([5], dtype=torch.long),
            )

        self.assertEqual(tree[-1].tolist(), [[99, 100, 101, 102]])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0].tolist(), calls[0][1].tolist())
        self.assertEqual(calls[1][0].tolist(), calls[1][1].tolist())
        # KV lengths are derived in-graph as seq_lens + step + 1.
        self.assertEqual(calls[0][2].item(), 6)
        self.assertEqual(calls[1][2].item(), 7)
        self.assertEqual(calls[0][3].tolist(), [[1.0, 1.0]])
        self.assertEqual(calls[1][3].tolist(), [[12.0, 12.0]])
        self.assertEqual(calls[0][4].item(), 20)
        self.assertEqual(calls[1][4].item(), 21)
        self.assertEqual(calls[0][5].item(), 5)
        self.assertEqual(calls[1][5].item(), 6)

    def test_fused_draft_compiles_as_one_graph(self):
        # Observe the context outside the traced Python, without adding a graph break.
        captures = []
        executions = []

        def backend(graph, example_inputs):
            captures.append(in_model_forward_active())

            def run(*args):
                executions.append(in_model_forward_active())
                return graph(*args)

            return run

        def model_forward(input_ids, positions, forward_batch):
            # Flip each binary token, so the last proposal depends on both forwards.
            return LogitsProcessorOutput(
                next_token_logits=torch.stack(
                    (input_ids, 1 - input_ids), dim=1
                ).float(),
                hidden_states=forward_batch.spec_info.hidden_states + 1,
            )

        worker = _make_worker(TpuEagleDraftWorker, num_steps=3, num_draft_tokens=4)
        worker.hot_token_id = None
        worker.draft_attn_backend = SimpleNamespace(
            attn_backends=[SimpleNamespace(speculative_step_id=i) for i in range(2)]
        )
        policy = object.__new__(SpecDecoderTpuCompilePolicy)
        policy.tracer = "dynamo"
        policy.backend = backend
        worker.draft_runner = policy.model_runner = SimpleNamespace(
            compile_policy=policy,
            is_draft_worker=True,
            token_to_kv_pool=SimpleNamespace(layer_transfer_counter=None),
        )
        policy.compiled_forward_shim = CompiledForwardShim(model_forward, policy=policy)
        worker.draft_runner.model = SimpleNamespace(
            forward=policy.compiled_forward_shim
        )
        spec = EagleDraftInput(
            topk_p=torch.ones(2, 1),
            topk_index=torch.tensor([[0], [1]]),
            hidden_states=torch.zeros(2, 2),
            bonus_tokens=torch.tensor([7, 8]),
        )
        spec.keep_outputs_padded = True
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            input_ids=spec.bonus_tokens,
            req_pool_indices=torch.arange(2),
            seq_lens=torch.tensor([5, 10]),
            seq_lens_sum=15,
            positions=torch.tensor([5, 10]),
            out_cache_loc=torch.arange(6),
            spec_info=spec,
        )
        self.assertFalse(in_model_forward_active())
        tree = worker._fused_draft_forward(batch)
        self.assertFalse(in_model_forward_active())
        expected = (
            torch.empty(0, dtype=torch.bool),
            torch.tensor([[5, 6, 7, 8], [10, 11, 12, 13]]),
            torch.arange(8).view(2, 4),
            torch.tensor([[1, 2, 3, -1]] * 2),
            torch.full((2, 4), -1),
            torch.tensor([[7, 0, 1, 0], [8, 1, 0, 1]]),
        )
        torch.testing.assert_close(tree, expected, rtol=0, atol=0)
        self.assertEqual(len(captures), 1)
        self.assertEqual(captures, [True])
        self.assertEqual(executions, [True])

    def test_fused_forward_builds_topk1_chain(self):
        worker = _make_worker(TpuEagleDraftWorker, num_steps=3, num_draft_tokens=4)
        worker._topk1_parents_prealloc = torch.tensor(
            [-1, 0, 1], dtype=torch.long
        ).repeat(2, 1)
        worker._topk1_score_indices_prealloc = torch.arange(3, dtype=torch.long).repeat(
            2, 1
        )
        worker.hot_token_id = None
        tokens = torch.cat(
            tuple(torch.full((2, 1), i, dtype=torch.long) for i in range(3)),
            dim=1,
        )
        observed_prefill_only = []

        def compiled_fused_steps(*args):
            observed_prefill_only.append(args[0].is_prefill_only)
            return (
                torch.empty((0,), dtype=torch.bool),
                torch.tensor([[5, 6, 7, 8], [10, 11, 12, 13]]),
                torch.arange(8).view(2, 4),
                torch.tensor([[1, 2, 3, -1]] * 2),
                torch.full((2, 4), -1),
                torch.cat((torch.tensor([[7], [8]]), tokens), dim=1),
            )

        reload_gate = MagicMock()
        compile_policy = SimpleNamespace(
            compile_fused_draft_steps=MagicMock(return_value=compiled_fused_steps),
            compiled_forward_shim=reload_gate,
        )
        worker.draft_runner = SimpleNamespace(compile_policy=compile_policy)
        # The fused loop derives each step's KV lengths in-graph; the backends
        # only need to carry the step id the loop asserts against.
        worker.draft_attn_backend = SimpleNamespace(
            attn_backends=[SimpleNamespace(speculative_step_id=i) for i in range(2)]
        )
        spec_info = SimpleNamespace(
            topk_p=torch.ones((2, 1)),
            topk_index=torch.zeros((2, 1), dtype=torch.long),
            hidden_states=torch.zeros((2, 2)),
            bonus_tokens=torch.tensor([7, 8]),
            rpa_draft_kv_lens=torch.tensor([-1]),
        )
        forward_batch = SimpleNamespace(
            spec_info=spec_info,
            out_cache_loc=torch.arange(6),
            batch_size=2,
            seq_lens=torch.tensor([5, 10]),
            is_prefill_only=True,
        )
        per_step_cache = torch.arange(4).reshape(2, 2)

        with (
            patch(
                f"{_DRAFT_WORKER}.per_step_draft_out_cache_loc",
                return_value=per_step_cache,
            ),
            patch(
                f"{_DRAFT_WORKER}.forward_context",
                return_value=contextlib.nullcontext(),
            ),
        ):
            tree = worker._fused_draft_forward(forward_batch)
            # The compiled loop is built once per worker.
            worker._fused_draft_forward(forward_batch)

        self.assertEqual(tree[-1].tolist(), [[7, 0, 1, 2], [8, 0, 1, 2]])
        self.assertIsNone(spec_info.rpa_draft_kv_lens)
        self.assertEqual(observed_prefill_only, [False, False])
        self.assertTrue(forward_batch.is_prefill_only)
        self.assertEqual(reload_gate.wait_for_hicache_reload.call_count, 2)
        compile_policy.compile_fused_draft_steps.assert_called_once_with(
            worker._fused_draft_steps
        )

    def test_fused_draft_unpads_verify_tree_to_logical_batch(self):
        worker = _make_worker(TpuEagleDraftWorker, num_steps=3, num_draft_tokens=4)
        worker.req_to_token_pool = None
        worker.cuda_graph_runner = None
        worker.seed_dsa_topk_from_draft_extend = False
        worker.tree_mask_mode = None
        worker.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(runner_ids=None)
        )
        worker._prepare_draft_forward_batch = MagicMock()

        physical_bs = 16
        logical_bs = 1
        physical_tree = (
            torch.empty((0,), dtype=torch.bool),
            torch.arange(physical_bs * 4).view(physical_bs, 4),
            torch.arange(physical_bs * 4).view(physical_bs, 4),
            torch.tensor([[1, 2, 3, -1]] * physical_bs),
            torch.full((physical_bs, 4), -1),
            torch.arange(physical_bs * 4).view(physical_bs, 4),
        )
        worker._fused_draft_forward = MagicMock(return_value=physical_tree)
        worker.draft_runner = SimpleNamespace(
            canary_manager=None,
            compile_policy=SimpleNamespace(
                prepare_spec_draft_input=lambda *_args: None,
                finalize_spec_forward_batch=lambda *, outputs, forward_batch: outputs,
            ),
        )

        draft_input = SimpleNamespace(
            padding_state=SimpleNamespace(
                physical_batch_size=physical_bs,
                logical_batch_size=logical_bs,
            ),
            dsa_topk_indices=None,
        )
        batch = SimpleNamespace(
            spec_info=draft_input,
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.ones(logical_bs, dtype=torch.int32),
        )
        forward_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        with (
            _torch_compile(True),
            patch(
                f"{_CORE}.prepare_for_draft",
                return_value=(forward_batch, False, None),
            ),
        ):
            verify_input = worker.draft(batch)

        worker._fused_draft_forward.assert_called_once_with(forward_batch)
        self.assertEqual(verify_input.draft_token.shape, (logical_bs * 4,))
        self.assertEqual(verify_input.positions.shape, (logical_bs * 4,))
        self.assertEqual(verify_input.retrieve_index.shape, (logical_bs, 4))
        self.assertEqual(verify_input.draft_token[-1].item(), logical_bs * 4 - 1)


class TestTpuEagleDraftExtendSelection(CustomTestCase):
    def _worker(self, cls, *, seed_dsa: bool):
        worker = _make_worker(cls, num_steps=3, num_draft_tokens=4)
        worker.seed_dsa_topk_from_draft_extend = seed_dsa
        worker.cuda_graph_runner_for_draft_extend = None
        worker.draft_runner = SimpleNamespace(
            compile_policy=SimpleNamespace(
                finalize_spec_forward_batch=lambda *, outputs, forward_batch: outputs
            )
        )
        return worker

    def test_tpu_and_core_select_the_same_partial_accept_rows(self):
        """A greedy next draft from each request's last accepted row, whichever path."""
        accept = torch.tensor([1, 4, 2])
        logits = torch.arange(84, dtype=torch.float32).reshape(12, 7).remainder(11)
        hidden = torch.arange(36, dtype=torch.float32).reshape(12, 3)
        expected_rows = torch.tensor([0, 7, 9])
        batch = SimpleNamespace(seq_lens=torch.ones(3, dtype=torch.int64))
        with get_context().override_server_args(
            speculative_use_rejection_sampling=False
        ):
            for cls in (EagleDraftWorker, TpuEagleDraftWorker):
                with self.subTest(worker=cls.__name__):
                    worker = self._worker(cls, seed_dsa=False)
                    output = LogitsProcessorOutput(
                        next_token_logits=logits.clone(), hidden_states=hidden.clone()
                    )
                    probs, topk_p, tokens = worker._select_draft_extend_tokens(
                        output,
                        batch=batch,
                        batch_result=SimpleNamespace(),
                        forward_batch=SimpleNamespace(
                            spec_info=SimpleNamespace(num_accept_tokens=accept)
                        ),
                        select_index=worker._draft_extend_select_index(batch, accept),
                        can_run_decode_cuda_graph=False,
                    )
                    self.assertIsNone(probs)
                    torch.testing.assert_close(
                        tokens[:, 0], logits[expected_rows].argmax(-1)
                    )
                    torch.testing.assert_close(topk_p, torch.ones(3, 1))
                    torch.testing.assert_close(
                        output.next_token_logits, logits[expected_rows]
                    )
                    torch.testing.assert_close(
                        output.hidden_states, hidden[expected_rows]
                    )

    def test_tpu_builds_the_eager_index_only_for_the_dsa_seed(self):
        accept = torch.tensor([1, 4, 2])
        batch = SimpleNamespace(seq_lens=torch.ones(3, dtype=torch.int64))
        expected_rows = torch.tensor([0, 7, 9])
        core = self._worker(EagleDraftWorker, seed_dsa=False)
        torch.testing.assert_close(
            core._draft_extend_select_index(batch, accept), expected_rows
        )
        tpu = self._worker(TpuEagleDraftWorker, seed_dsa=False)
        self.assertIsNone(tpu._draft_extend_select_index(batch, accept))
        tpu.seed_dsa_topk_from_draft_extend = True
        torch.testing.assert_close(
            tpu._draft_extend_select_index(batch, accept), expected_rows
        )

    def test_tpu_draft_extend_drafts_through_the_fused_selection(self):
        """_draft_extend_for_decode on the TPU worker reaches its overrides: no eager
        index (unless the DSA seed reads it), one fused select through the compile
        policy, and no eager draft-runtime sampling. A core call site that reverts to
        the generic selection serves the same tokens, so only this case catches it."""
        accept = torch.tensor([1, 4, 2])
        expected_rows = torch.tensor([0, 7, 9])
        logits = torch.arange(84, dtype=torch.float32).reshape(12, 7).remainder(11)
        hidden = torch.arange(36, dtype=torch.float32).reshape(12, 3)
        seeds = torch.arange(24, dtype=torch.int32).reshape(12, 2)
        for seed_dsa in (False, True):
            with self.subTest(seed_dsa=seed_dsa):
                worker = self._worker(TpuEagleDraftWorker, seed_dsa=seed_dsa)
                worker.dsa_extend_topk_buf = None
                worker.dsa_seed_topk_width = 2
                worker.plan_stream = None
                worker.plan_stream_ctx = contextlib.nullcontext()
                worker.draft_runtime = MagicMock()
                finalize = MagicMock(
                    side_effect=lambda *, outputs, forward_batch: outputs
                )

                def runner_forward(forward_batch):
                    if seed_dsa:
                        forward_batch.spec_info.dsa_seed_topk_capture.copy_(seeds)
                    return SimpleNamespace(
                        logits_output=LogitsProcessorOutput(
                            next_token_logits=logits.clone(),
                            hidden_states=hidden.clone(),
                        )
                    )

                worker.draft_runner = SimpleNamespace(
                    canary_manager=None,
                    forward=runner_forward,
                    compile_policy=SimpleNamespace(
                        finalize_spec_forward_batch=finalize
                    ),
                )
                forward_batch = SimpleNamespace(
                    input_ids=torch.zeros(12, dtype=torch.long),
                    spec_info=SimpleNamespace(num_accept_tokens=accept),
                )
                next_draft_input = SimpleNamespace()
                batch_result = SimpleNamespace(
                    prepared_draft_extend_inputs=None,
                    accept_lens=accept,
                    next_token_ids=torch.arange(12),
                    logits_output=SimpleNamespace(hidden_states=hidden),
                    next_draft_input=next_draft_input,
                    new_seq_lens=torch.tensor([3, 4, 5]),
                )
                batch = SimpleNamespace(seq_lens=torch.ones(3, dtype=torch.int64))
                indices = []
                select_index = worker._draft_extend_select_index

                def record_select_index(*args, **kwargs):
                    indices.append(select_index(*args, **kwargs))
                    return indices[-1]

                worker._draft_extend_select_index = record_select_index
                with (
                    patch(
                        f"{_CORE}.prepare_for_draft_extend", return_value=forward_batch
                    ),
                    get_context().override_server_args(
                        speculative_use_rejection_sampling=False
                    ),
                ):
                    worker._draft_extend_for_decode(batch, batch_result)

                self.assertEqual(len(indices), 1)
                self.assertEqual(indices[0] is None, not seed_dsa)
                finalize.assert_called_once()
                worker.draft_runtime.extend_tokens.assert_not_called()
                torch.testing.assert_close(
                    next_draft_input.topk_index[:, 0],
                    logits[expected_rows].argmax(-1),
                )
                torch.testing.assert_close(
                    next_draft_input.hidden_states, hidden[expected_rows]
                )
                if seed_dsa:
                    torch.testing.assert_close(
                        next_draft_input.dsa_topk_indices, seeds[expected_rows]
                    )


class TestTpuEagleWorker(CustomTestCase):
    def test_builds_the_tpu_draft_worker_on_the_draft_stage(self):
        self.assertIs(EAGLEWorkerV2.draft_worker_cls, EagleDraftWorker)
        for last_stage in (True, False):
            with (
                self.subTest(last_stage=last_stage),
                get_context().override_server_args(
                    speculative_algorithm="EAGLE",
                    speculative_num_steps=3,
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=4,
                ),
                patch(
                    f"{_CORE}.get_parallel",
                    return_value=SimpleNamespace(
                        pp_group=SimpleNamespace(is_last_rank=last_stage)
                    ),
                ),
                patch.object(
                    TpuEagleDraftWorker, "__init__", return_value=None
                ) as draft_init,
            ):
                target = SimpleNamespace()
                worker = TpuEagleWorker(
                    server_args=SimpleNamespace(),
                    gpu_id=0,
                    nccl_port=1234,
                    target_worker=target,
                )
                if last_stage:
                    self.assertIsInstance(worker._draft_worker, TpuEagleDraftWorker)
                    draft_init.assert_called_once()
                else:
                    self.assertIsNone(worker._draft_worker)
                    draft_init.assert_not_called()


if __name__ == "__main__":
    unittest.main()
