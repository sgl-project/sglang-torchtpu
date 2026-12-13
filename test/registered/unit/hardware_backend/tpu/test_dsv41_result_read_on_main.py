"""SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN: the scheduler thread reads a packed
DSpark result itself (result_copy_worker.MainThreadRead) instead of waiting on
the result-copy thread's Future.

Through the public entries on CPU, as test_dsv41_packed_result_d2h runs them:
TpuSpecWorker._forward_decode around the real commit and writer, then
TPUAsyncCopyWorker.submit, the draft launch's packed_result.issue_pending_reads
and copy_done.synchronize in the scheduler's order. Every mode gives the copy
thread's host values bitwise over a scripted 6 / 12 / 6-row run; packed results
never reach the copy thread; "early" issues a non_blocking D2H on the worker's
main-thread stream at the next draft launch, else at the next submit, else when
processed; "check" repairs and logs a mismatching early read; flag off is inert.
"""

import contextlib
import random
import threading
import types
import unittest
from contextlib import contextmanager
from unittest import mock

import torch

from sglang.srt.managers import utils as manager_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import result_copy_worker as rcw
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import packed_result as pr
from sglang_tpu.kv_free_fence import KVFreeFence

from test_dsv41_packed_result_d2h import (  # noqa: E402  (same directory)
    FLAG as PACK_FLAG,
)
from test_dsv41_packed_result_d2h import (
    _accept,
    _assert_same,
    _decode,
    _host_fields,
    _worker,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FLAG = tpu_envs.SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN
WIDTH = 6
# Live requests per step (6 / 12 / 6 verify rows at width 6), with the bucket.
SCRIPT = [1] * 8 + [2] * 8 + [1] * 8


class _Device:
    """The TPU device module and D2H as the worker sees them on CPU: every D2H
    (thread, kind, non_blocking, stream) and a fresh host tensor; a stream
    context that records which stream is current; events that count records."""

    def __init__(self):
        self.d2h = []
        self.current = [None]
        self.streams = []

    def stream_ctor(self, device=None):
        s = types.SimpleNamespace(name=f"stream{len(self.streams)}")
        self.streams.append(s)
        return s

    @contextmanager
    def stream(self, value):
        self.current.append(value)
        try:
            yield
        finally:
            self.current.pop()

    @contextmanager
    def patch(self, corrupt_early=False):
        real_to = torch.Tensor.to

        def to(t, *args, **kwargs):
            if args and args[0] == "cpu":
                nb = bool(kwargs.get("non_blocking", False))
                self.d2h.append(
                    (threading.get_ident(), "to", nb, self.current[-1], t.numel())
                )
                out = t.clone()
                if nb and corrupt_early:
                    out[0] += 1
                return out
            return real_to(t, *args, **kwargs)

        def async_d2h(t):
            self.d2h.append(
                (threading.get_ident(), "async_d2h", False, self.current[-1], t.numel())
            )
            return t.clone()

        device_module = types.SimpleNamespace(
            Stream=self.stream_ctor, stream=self.stream
        )
        with (
            mock.patch.object(manager_utils, "_async_d2h", async_d2h),
            mock.patch.object(rcw, "_async_d2h", async_d2h),
            mock.patch.object(torch.Tensor, "to", to),
            mock.patch.object(
                torch, "get_device_module", mock.Mock(return_value=device_module)
            ),
            mock.patch.object(torch.accelerator, "current_device_index", lambda: 0),
            mock.patch.object(
                torch.accelerator, "device_index", lambda v: contextlib.nullcontext()
            ),
        ):
            yield self


class _Event:
    def __init__(self):
        self.records = 0
        self.syncs = 0

    def record(self):
        self.records += 1

    def synchronize(self):
        self.syncs += 1

    def query(self):
        return True


def _results(script, *, seed, fence=True):
    """One packed decode result per step of ``script`` (live requests), each on
    the smallest bucket that holds it, with fresh copy_done events."""
    out = []
    with PACK_FLAG.override(True):
        worker, _ = _worker(width=WIDTH)
    for i, bs in enumerate(script):
        pbs = 1 if bs == 1 else 2
        accept = _accept(
            torch.Generator().manual_seed(seed * 1000 + i), pbs=pbs, bs=bs, width=WIDTH
        )
        result = _decode(worker, accept, bs=bs)
        assert result._tpu_packed_result is not None
        result.copy_done = _Event()
        out.append(result)
    return out


def _thread_path(results, *, fence=True):
    """The flag-off reference: each result through the copy thread."""
    dev = _Device()
    with dev.patch(), PACK_FLAG.override(True), FLAG.override(""):
        worker = rcw.TPUAsyncCopyWorker(copy_draft_tail=fence)
        try:
            for r in results:
                worker.submit(r, return_logprob=False, return_hidden_states=False)
                r.copy_done.synchronize()
        finally:
            worker.close()
    return [_host_fields(r) for r in results]


def _serve(results, mode, *, hook_every=1, fence=True, corrupt_early=False):
    """The scheduler's order per step N: draft launch (the hook issues N-1's
    read), submit(N), then process_result(N-1): synchronize. ``hook_every``
    skips the draft hook on some steps (an extend step has none)."""
    dev = _Device()
    with (
        dev.patch(corrupt_early=corrupt_early),
        PACK_FLAG.override(True),
        FLAG.override(mode),
    ):
        worker = rcw.TPUAsyncCopyWorker(copy_draft_tail=fence)
        submitted = mock.patch.object(
            worker.executor, "submit", wraps=worker.executor.submit
        )
        try:
            with submitted as thread_submits:
                prev = None
                for i, r in enumerate(results):
                    if hook_every and i % hook_every == 0:
                        pr.issue_pending_reads()
                    worker.submit(r, return_logprob=False, return_hidden_states=False)
                    if prev is not None:
                        prev.copy_done.synchronize()
                    prev = r
                prev.copy_done.synchronize()
            counts = dict(worker._read_counts)
            main_stream = worker.main_stream
        finally:
            worker.close()
    return dev, thread_submits.call_count, counts, main_stream


class ResultReadOnMainTest(CustomTestCase):
    def setUp(self):
        rcw._READ_ON_MAIN_LOGGED.clear()
        pr._LOGGED.clear()

    def test_every_mode_reads_the_thread_paths_values_bitwise(self):
        for seed in range(3):
            want = _thread_path(_results(SCRIPT, seed=seed))
            for mode in ("sync", "early", "check"):
                for hook_every in (1, 3, 0):
                    results = _results(SCRIPT, seed=seed)
                    dev, thread_submits, counts, _ = _serve(
                        results, mode, hook_every=hook_every
                    )
                    got = [_host_fields(r) for r in results]
                    self.assertEqual(len(got), 24)
                    for i, (g, w) in enumerate(zip(got, want)):
                        _assert_same(self, g, w, (seed, mode, hook_every, i))
                    # Packed results never reach the copy thread.
                    self.assertEqual(thread_submits, 0, (mode, hook_every))
                    self.assertEqual(
                        counts.get("draft", 0)
                        + counts.get("submit", 0)
                        + counts.get("synchronize", 0),
                        24,
                    )
                    if mode == "check":
                        self.assertEqual(counts["checked"], 24)
                        self.assertEqual(counts.get("mismatch", 0), 0)

    def test_where_each_mode_issues_its_read(self):
        main = threading.get_ident()
        results = _results(SCRIPT, seed=7)
        dev, _, counts, main_stream = _serve(results, "early")
        # Steps 1..23 issue the previous read at the draft launch; the last one
        # is processed with no later draft (issued when synchronized).
        self.assertEqual(counts, {"draft": 23, "synchronize": 1})
        self.assertEqual(len(dev.d2h), 24)
        for thread, kind, non_blocking, stream, _ in dev.d2h:
            self.assertEqual((thread, kind, non_blocking), (main, "to", True))
            self.assertIs(stream, main_stream)
        # Without draft hooks, the next submit issues it.
        dev, _, counts, _ = _serve(_results(SCRIPT, seed=7), "early", hook_every=0)
        self.assertEqual(counts, {"submit": 23, "synchronize": 1})
        # "sync": the blocking D2H when the result is processed.
        dev, _, counts, main_stream = _serve(_results(SCRIPT, seed=7), "sync")
        self.assertEqual(counts, {"synchronize": 24})
        self.assertTrue(
            all(
                (t, nb, s) == (main, False, main_stream)
                for t, _, nb, s, _ in dev.d2h
            )
        )

    def test_event_recorded_once_and_waited_on(self):
        results = _results(SCRIPT[:4], seed=3)
        _serve(results, "early")
        for r in results:
            self.assertIsInstance(r.copy_done, rcw.MainThreadRead)
            self.assertEqual(r.copy_done.event.records, 1)
            self.assertGreaterEqual(r.copy_done.event.syncs, 1)
            self.assertIsNone(r.copy_done._packed)  # released once read

    def test_query_is_false_until_issued(self):
        dev = _Device()
        (result,) = _results([1], seed=1)
        with dev.patch(), PACK_FLAG.override(True), FLAG.override("early"):
            worker = rcw.TPUAsyncCopyWorker(copy_draft_tail=True)
            try:
                worker.submit(result, return_logprob=False, return_hidden_states=False)
                self.assertFalse(result.copy_done.query())
                self.assertEqual(dev.d2h, [])
                pr.issue_pending_reads()
                self.assertTrue(result.copy_done.query())
                self.assertEqual(len(dev.d2h), 1)
                pr.issue_pending_reads()  # nothing pending: no second read
                result.copy_done.synchronize()
                self.assertEqual(len(dev.d2h), 1)
            finally:
                worker.close()
        self.assertIsNone(pr.MAIN_THREAD_READER[0])

    def test_check_mode_repairs_and_logs_a_mismatch(self):
        want = _thread_path(_results(SCRIPT[:6], seed=5))
        results = _results(SCRIPT[:6], seed=5)
        with self.assertLogs(rcw.logger, "ERROR") as logs:
            _, _, counts, _ = _serve(results, "check", corrupt_early=True)
        self.assertEqual((counts["checked"], counts["mismatch"]), (6, 6))
        self.assertEqual(len([m for m in logs.output if "mismatch" in m]), 6)
        for i, r in enumerate(results):
            _assert_same(self, _host_fields(r), want[i], i)

    def test_kv_free_fence_synchronizes_the_main_read(self):
        dev = _Device()
        (result,) = _results([2], seed=2)
        with dev.patch(), PACK_FLAG.override(True), FLAG.override("early"):
            worker = rcw.TPUAsyncCopyWorker(copy_draft_tail=True)
            try:
                worker.submit(result, return_logprob=False, return_hidden_states=False)
                from collections import deque

                fence = types.SimpleNamespace(
                    _in_flight=deque([(1, None, result)]),
                    _release=mock.Mock(),
                    _maybe_log_stats=mock.Mock(),
                    _formed=1,
                )
                KVFreeFence.on_forward_done(fence, result)
                fence._release.assert_called_once()
                self.assertTrue(result.copy_done.issued)
                self.assertEqual(result.copy_done.event.syncs, 1)
            finally:
                worker.close()

    def test_unpacked_results_keep_the_copy_thread(self):
        """Fields the pack lacks (logprobs): the thread path, unchanged."""
        dev = _Device()
        (result,) = _results([1], seed=4)
        result.logits_output = types.SimpleNamespace(
            next_token_logprobs=torch.zeros(1)
        )
        result.copy_to_cpu = lambda *a: result.copy_done.record()
        with dev.patch(), PACK_FLAG.override(True), FLAG.override("early"):
            worker = rcw.TPUAsyncCopyWorker(copy_draft_tail=True)
            try:
                worker.submit(result, return_logprob=True, return_hidden_states=False)
                self.assertIsInstance(result.copy_done, rcw.TpuAsyncCopyEvent)
                result.copy_done.synchronize()
                self.assertFalse(worker._pending_reads)
            finally:
                worker.close()

    def test_flag_off_is_inert_and_values_are_checked(self):
        dev = _Device()
        with dev.patch(), PACK_FLAG.override(True), FLAG.override(""):
            with self.assertNoLogs(rcw.logger, "INFO"):
                worker = rcw.TPUAsyncCopyWorker(copy_draft_tail=True)
            try:
                self.assertIsNone(worker.read_on_main)
                self.assertIsNone(worker.main_stream)
                self.assertEqual(len(dev.streams), 1)  # the copy thread's only
                self.assertIsNone(pr.MAIN_THREAD_READER[0])
                (result,) = _results([1], seed=1)
                worker.submit(result, return_logprob=False, return_hidden_states=False)
                self.assertIsInstance(result.copy_done, rcw.TpuAsyncCopyEvent)
                result.copy_done.synchronize()
            finally:
                worker.close()
        with FLAG.override("eager"), self.assertRaises(ValueError):
            rcw._read_on_main_mode(True, False)

    def test_decision_logged_once_per_outcome(self):
        with self.assertLogs(rcw.logger, "INFO") as logs:
            with FLAG.override("early"):
                self.assertEqual(rcw._read_on_main_mode(True, False), "early")
                self.assertEqual(rcw._read_on_main_mode(True, False), "early")
                # A blocking tail copy keeps the blocking read.
                self.assertEqual(rcw._read_on_main_mode(True, True), "sync")
                # Nothing is packed without SGLANG_TPU_DSV41_PACKED_RESULT_D2H.
                self.assertIsNone(rcw._read_on_main_mode(False, False))
        self.assertEqual(
            [m.split("site=result_read_on_main ")[1] for m in logs.output],
            [
                "used=True mode=early why=packed_result_d2h",
                "used=True mode=sync why=sync_draft_tail_d2h requested=early",
                "used=False mode=None why=packed_result_d2h_off",
            ],
        )

    def test_randomized_buckets_and_widths(self):
        rng = random.Random(11)
        for trial in range(12):
            script = [rng.choice((1, 2)) for _ in range(rng.randrange(2, 9))]
            want = _thread_path(_results(script, seed=100 + trial))
            for mode in ("early", "sync"):
                results = _results(script, seed=100 + trial)
                _serve(results, mode, hook_every=rng.choice((0, 1, 2)))
                for i, r in enumerate(results):
                    _assert_same(self, _host_fields(r), want[i], (trial, mode, i))


if __name__ == "__main__":
    unittest.main()
