"""SGLANG_OPT_STREAM_BEFORE_RETIRE: a decode step sends its outputs before it
releases the requests it finished. Over a real allocator, Full + SWA radix cache
and output streamer on CPU, the flag only moves the send ahead of the releases:
the same payloads, the same releases in row order, and the same tree, pages and
rows afterwards, so the next request admitted matches the same prefix and is
given the same row and pages."""

import logging
import unittest
from array import array
from dataclasses import MISSING, fields
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import batch_result_processor
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, published_topology
from sglang.test.tree_slots import storage_tree_slots
from sglang.test.unified_allocator_fixtures import build_test_unified_pools

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE = 4
# Verify rows per request: DSpark's draft block plus the bonus token.
STRIDE = 4
STOP = 2
PROMPT = 16
WINDOW = 8

# One verify step's accepted runs (drafts + bonus): r0 accepts its stop token
# with two over-accepted tokens after it, r1 decodes on, r2 reaches its
# max_new_tokens of 6.
STOP_RUN = [[52, STOP, 53, 54], [61, 62], [73, 74, 75]]
MAX_NEW_TOKENS = (64, 64, 6)
ALL_SENT = ("send", ["r0", "r1", "r2"])


def _full_swa_cache():
    """A Full + SWA radix cache over its pool's own request table, with two
    filler entries in the tree. Returns (allocator, cache)."""
    bundle = build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        page_size=PAGE,
        start_layer=0,
        end_layer=2,
        full_attention_layer_ids=[0],
        swa_attention_layer_ids=[1],
        full_max_total_num_tokens=100 * PAGE,
        swa_max_total_num_tokens=100 * PAGE,
        total_bytes=100 * PAGE * 2 * 32,
        model_context_len=64 * PAGE,
        max_num_reqs=4,
    )
    allocator = bundle.token_to_kv_pool_allocator
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=bundle.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=PAGE,
            sliding_window_size=WINDOW,
            tree_slots=storage_tree_slots(
                allocator.storage,
                window=WINDOW,
                components=(ComponentType.FULL, ComponentType.SWA),
            ),
        )
    )
    for i in range(2):
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", range(i * 100, i * 100 + PAGE))),
                value=allocator.alloc(PAGE),
            )
        )
    return allocator, cache


def _decoding_req(cache, rid, base, *, outputs, max_new_tokens):
    """A streaming request past its prefill, its prompt published to the tree and
    locked, whose earlier verify steps committed every output but the last; this
    step's verify rows are allocated."""
    params = SamplingParams(
        temperature=0, max_new_tokens=max_new_tokens, stop_token_ids=[STOP]
    )
    params.normalize(None)
    prompt = array("q", range(base, base + PROMPT))
    req = Req(rid, "", prompt, params, stream=True)
    pool, allocator = cache.req_to_token_pool, cache.token_to_kv_pool_allocator
    acquire_rows(pool, getattr(pool, "state", None), [req])
    pool.write((req.kv.req_pool_idx, slice(0, PROMPT)), allocator.alloc(PROMPT))
    req.kv.kv_committed_len = req.kv.kv_allocated_len = PROMPT
    req.full_untruncated_fill_ids = array("q", prompt)
    req.extend_end = PROMPT
    req.last_node = cache.root_node_handle()
    checkpoint_kv_cache(req, cache)

    req.output_ids = array("q", outputs)
    committed = PROMPT + len(outputs) - 1
    allocated = -(-(committed + STRIDE) // PAGE) * PAGE
    pool.write(
        (req.kv.req_pool_idx, slice(PROMPT, allocated)),
        allocator.alloc(allocated - PROMPT),
    )
    req.kv.kv_committed_len = committed
    req.kv.kv_allocated_len = allocated
    return req


def _verify_result(accepted):
    ids = torch.zeros(len(accepted) * STRIDE, dtype=torch.int64)
    for i, run in enumerate(accepted):
        ids[i * STRIDE : i * STRIDE + len(run)] = torch.tensor(run)
    return GenerationBatchResult(
        logits_output=LogitsProcessorOutput(next_token_logits=None),
        next_token_ids=ids,
        accept_lens=torch.tensor([len(run) for run in accepted], dtype=torch.int32),
        speculative_output_stride=STRIDE,
        num_non_draft_tokens_per_req=1,
    )


def _processor_kwargs(**kwargs):
    """The processor's required fields, None or a mock but for ``kwargs``."""
    fixed = dict.fromkeys(
        f.name for f in fields(SchedulerBatchResultProcessor) if f.default is MISSING
    )
    fixed.update(
        is_generation=True,
        disaggregation_mode=DisaggregationMode.NULL,
        model_config=SimpleNamespace(
            self_opened_think_start_ids=None, think_end_ids=None
        ),
        metrics_reporter=Mock(num_generated_tokens=0, forward_ct_decode=0),
        metrics_collector=Mock(),
        model_worker=Mock(),
        draft_worker=Mock(),
        beam_coordinator=Mock(),
        logprob_result_processor=Mock(),
        still_in_batch=lambda req: True,
    )
    fixed.update(kwargs)
    return fixed


def _payload_state(payload):
    return (
        list(payload.rids),
        list(payload.finished_reasons),
        list(payload.output_ids_flat),
        list(payload.output_ids_offsets),
        list(payload.completion_tokens),
        list(payload.spec_verify_ct),
        list(payload.spec_num_correct_drafts),
    )


def _req_state(req):
    return (
        req.rid,
        list(req.output_ids),
        req.finished_len,
        None if req.finished_reason is None else req.finished_reason.to_json(),
        req.finished_output,
        req.send_token_offset,
        req.kv.kv_committed_len,
        req.kv.holds_kv,
    )


def _listed(value):
    return value.tolist() if torch.is_tensor(value) else value


def _cache_state(cache, allocator, keys):
    """What the tree serves for each key (matched length and KV ids), its sizes,
    and each band's free ids, page table and free pages in order."""
    matches = []
    for key in keys:
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", key))))
        node_ids = cache.path_device_indices(match.last_device_node)
        matches.append((match.device_prefix_len, node_ids.tolist()))
    bands = [
        [
            _listed(value)
            for value in (
                band.free_virtual_ids,
                None if band.ids is None else band.ids.virtual_to_physical,
                band._free_phys_pages,
                band._free_pages,
            )
        ]
        for band in allocator.bands
    ]
    return SimpleNamespace(
        matches=matches,
        bands=bands,
        sizes=(cache.evictable_size(), cache.protected_size()),
        free_rows=list(cache.req_to_token_pool.free_slots),
    )


def _admit_next_turn(cache, allocator, prev):
    """Admit the client's next turn after ``prev``: its prompt, the output the
    client got, and four new tokens. Returns the matched length and KV ids, the
    row taken and the pages its extend is given."""
    tokens = array(
        "q", [*prev.origin_input_ids, *prev.output_ids_through_stop, 90, 91, 92, 93]
    )
    params = SamplingParams(temperature=0, max_new_tokens=8)
    params.normalize(None)
    req = Req("next", "", tokens, params)
    match = cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens), req=req))
    pool = cache.req_to_token_pool
    acquire_rows(pool, getattr(pool, "state", None), [req])
    extend = -(-(len(tokens) - match.device_prefix_len) // PAGE) * PAGE
    return (
        match.device_prefix_len,
        cache.path_device_indices(match.last_device_node).tolist(),
        req.kv.req_pool_idx,
        allocator.alloc(extend).tolist(),
    )


def _run(*, flag, accepted, abort_rows=()):
    """Process one verify step of three decoding requests with the stream-first
    flag ``flag``, then admit r0's next turn."""
    with published_topology(device="cpu"):
        return _run_step(flag=flag, accepted=accepted, abort_rows=abort_rows)


def _run_step(*, flag, accepted, abort_rows):
    allocator, cache = _full_swa_cache()
    outputs = [[50, 51], [60], [70, 71, 72]]
    reqs = [
        _decoding_req(cache, f"r{i}", 1000 * (i + 10), outputs=out, max_new_tokens=n)
        for i, (out, n) in enumerate(zip(outputs, MAX_NEW_TOKENS))
    ]
    for i in abort_rows:
        reqs[i].request_finish(FINISH_ABORT("client went away"))

    log, payloads = [], []

    def send_output(payload):
        log.append(("send", list(payload.rids)))
        payloads.append(_payload_state(payload))

    retirer = release_only_retirer(tree_cache=cache)
    release = retirer.release

    def logged_release(req, *, checkpoint, **kwargs):
        log.append(("release", req.rid, checkpoint))
        release(req, checkpoint=checkpoint, **kwargs)

    retirer.release = logged_release
    end_group = allocator.free_group_end

    def logged_free_group_end():
        log.append("free_group_end")
        end_group()

    streamer = SchedulerOutputStreamer(
        send_to_detokenizer=SimpleNamespace(send_output=send_output),
        tree_cache=cache,
        server_args=SimpleNamespace(enable_lmcache=False),
        is_generation=True,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        disaggregation_mode=DisaggregationMode.NULL,
        skip_tokenizer_init=False,
        enable_hicache_storage=lambda: False,
    )
    processor = SchedulerBatchResultProcessor(
        **_processor_kwargs(
            token_to_kv_pool_allocator=allocator,
            tree_cache=cache,
            req_to_token_pool=cache.req_to_token_pool,
            output_streamer=streamer,
            request_retirer=retirer,
            stream_before_retire=flag,
        )
    )
    batch = ScheduleBatch(reqs=reqs, spec_algorithm=SpeculativeAlgorithm.DSPARK)
    # The server runs DSpark: a verify step's accepted run may pass the stop.
    spec = SimpleNamespace(speculative_algorithm="DSPARK")
    with (
        patch.object(allocator, "free_group_end", logged_free_group_end),
        patch("sglang.srt.mem_cache.common.get_spec", return_value=spec),
    ):
        processor.process_batch_result_decode(batch, _verify_result(accepted))

    keys = [[*req.origin_input_ids, *req.output_ids_through_stop] for req in reqs]
    return SimpleNamespace(
        log=log,
        payloads=payloads,
        reqs=[_req_state(req) for req in reqs],
        cache=_cache_state(cache, allocator, keys),
        next_turn=_admit_next_turn(cache, allocator, reqs[0]),
    )


class TestStreamBeforeRetire(CustomTestCase):
    def assert_same_outcome(self, off, on):
        self.assertEqual(off.payloads, on.payloads)
        self.assertEqual(off.reqs, on.reqs)
        self.assertEqual(vars(off.cache), vars(on.cache))
        self.assertEqual(off.next_turn, on.next_turn)

    def test_finished_requests_are_released_after_the_send_with_the_same_outcome(self):
        off = _run(flag=False, accepted=STOP_RUN)
        on = _run(flag=True, accepted=STOP_RUN)
        releases = [("release", "r0", True), ("release", "r2", True)]
        self.assertEqual(off.log, [*releases, ALL_SENT, "free_group_end"])
        self.assertEqual(on.log, [ALL_SENT, *releases, "free_group_end"])
        self.assert_same_outcome(off, on)
        # The client got r0's tokens through its stop, the tree keeps every whole
        # page of them, and the next turn matches all of those.
        self.assertEqual(on.reqs[0][2], 4)
        self.assertEqual(on.next_turn[0], (PROMPT + 4) // PAGE * PAGE)
        self.assertEqual([req[-1] for req in on.reqs], [False, True, False])

    def test_an_abort_is_released_before_the_send_after_the_rows_before_it(self):
        """An abort's release detaches what the send reports, and a finish
        without a finished_len would have it filled by the send before its
        release reads it: such a release runs in its row, after the ones queued
        before it, so the releases keep row order."""
        off = _run(flag=False, accepted=STOP_RUN, abort_rows=(1,))
        on = _run(flag=True, accepted=STOP_RUN, abort_rows=(1,))
        in_rows = [("release", "r0", True), ("release", "r1", True)]
        last = ("release", "r2", True)
        self.assertEqual(off.log, [*in_rows, last, ALL_SENT, "free_group_end"])
        self.assertEqual(on.log, [*in_rows, ALL_SENT, last, "free_group_end"])
        self.assert_same_outcome(off, on)


class TestWhichStepsDefer(CustomTestCase):
    """Steps where the rest of the step reads what a release changes keep the
    releases in their rows."""

    def _defers(self, *, flag=True, defer_outputs=False, mamba_mask=None, **attrs):
        params = SamplingParams(max_new_tokens=4)
        params.normalize(None)
        req = Req("r", "", array("q", [1, 2, 3]), params)
        for name, value in attrs.items():
            setattr(req, name, value)
        batch = ScheduleBatch(reqs=[req], spec_algorithm=SpeculativeAlgorithm.DSPARK)
        batch.mamba_track_mask_cpu = mamba_mask
        processor = SchedulerBatchResultProcessor(
            **_processor_kwargs(
                output_streamer=SimpleNamespace(defer_outputs=defer_outputs),
                stream_before_retire=flag,
            )
        )
        disagg = SimpleNamespace(disaggregation_decode_enable_offload_kvcache=False)
        with patch.object(batch_result_processor, "get_disagg", return_value=disagg):
            return processor._defers_finished_releases(batch)

    def test_plain_rows_defer_with_the_flag_only(self):
        self.assertTrue(self._defers())
        self.assertFalse(self._defers(flag=False))

    def test_rows_read_after_a_release_keep_it_in_the_row(self):
        self.assertFalse(self._defers(return_sampling_mask=True))
        self.assertFalse(self._defers(beam_group=object()))
        self.assertFalse(self._defers(mamba_mask=[False]))
        # A held response is deferred after its release, unsent.
        self.assertFalse(self._defers(defer_outputs=True))


class TestEngagement(CustomTestCase):
    def test_the_scheduler_passes_the_flag(self):
        captured = {}
        for value in (False, True):
            with (
                envs.SGLANG_OPT_STREAM_BEFORE_RETIRE.override(value),
                patch(
                    "sglang.srt.managers.scheduler.SchedulerBatchResultProcessor",
                    lambda **kwargs: captured.update(kwargs),
                ),
            ):
                Scheduler.init_batch_result_processor(Mock())
            self.assertIs(captured["stream_before_retire"], value)

    def test_the_boot_line_and_the_default(self):
        self.assertFalse(envs.SGLANG_OPT_STREAM_BEFORE_RETIRE.get())
        with self.assertNoLogs(batch_result_processor.logger, logging.INFO):
            SchedulerBatchResultProcessor(**_processor_kwargs())
        with self.assertLogs(batch_result_processor.logger, logging.INFO) as logs:
            SchedulerBatchResultProcessor(
                **_processor_kwargs(stream_before_retire=True)
            )
        self.assertIn("site=stream_before_retire used=True", logs.output[0])


if __name__ == "__main__":
    unittest.main()
