import sys
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import result_copy_worker
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.hooks import cpu_pinning
from sglang_tpu.result_copy_worker import (
    TpuAsyncCopyEvent,
    TPUAsyncCopyWorker,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class DelayedCopyEvent:
    def __init__(self):
        self.recorded = Event()
        self.waiting = Event()
        self.transferred = Event()

    def record(self):
        self.recorded.set()

    def synchronize(self):
        assert self.recorded.is_set(), "consumer waited on an unrecorded event"
        self.waiting.set()
        assert self.transferred.wait(timeout=5)

    def query(self):
        # Like a device event, an unrecorded event reports done.
        return not self.recorded.is_set() or self.transferred.is_set()


def test_consumer_waits_for_submission_and_transfer():
    event = DelayedCopyEvent()
    submitted = Future()
    completion = TpuAsyncCopyEvent(event, submitted)
    consumer_started = Event()

    def consume():
        consumer_started.set()
        completion.synchronize()

    with ThreadPoolExecutor(max_workers=1) as pool:
        consumer = pool.submit(consume)
        try:
            assert consumer_started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                consumer.result(timeout=0.05)
            assert not event.waiting.is_set()
            completion.record()
            submitted.set_result(None)
            assert event.waiting.wait(timeout=5)
            assert not consumer.done()
            event.transferred.set()
            consumer.result(timeout=5)
        finally:
            if not submitted.done():
                submitted.set_exception(RuntimeError("test cleanup"))
            event.transferred.set()


def test_query_tracks_submission_then_transfer():
    """The prefill's continuous input polling calls query() on copy_done."""
    event = DelayedCopyEvent()
    submitted = Future()
    completion = TpuAsyncCopyEvent(event, submitted)

    # Not submitted yet: the device event would report done, query must not.
    assert not completion.query()
    event.record()
    assert not completion.query()
    submitted.set_result(None)
    assert not completion.query()
    event.transferred.set()
    assert completion.query()
    assert not event.waiting.is_set()


def test_query_reports_failed_submission_as_done():
    event = DelayedCopyEvent()
    submitted = Future()
    submitted.set_exception(RuntimeError("copy submission failed"))
    completion = TpuAsyncCopyEvent(event, submitted)

    assert completion.query()
    with pytest.raises(RuntimeError, match="copy submission failed"):
        completion.synchronize()
    assert not event.waiting.is_set()


def test_worker_preserves_context_and_serializes_copies(monkeypatch):
    scheduler_thread = get_ident()
    private_stream = object()
    contexts = []
    first_started = Event()
    release_first = Event()
    second_started = Event()

    @contextmanager
    def context(kind, value):
        contexts.append((kind, value))
        try:
            yield
        finally:
            contexts.pop()

    device_module = SimpleNamespace(
        current_device=lambda: 3,
        Stream=Mock(return_value=private_stream),
        device=lambda value: context("device", value),
        stream=lambda value: context("stream", value),
    )

    get_device_module = Mock(return_value=device_module)
    monkeypatch.setattr(torch, "get_device_module", get_device_module)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 3)
    monkeypatch.setattr(
        torch.accelerator, "device_index", lambda value: context("device", value)
    )

    def make_result(first):
        event = DelayedCopyEvent()
        event.transferred.set()
        logits_output = SimpleNamespace(
            next_token_top_logprobs_val=None,
            next_token_top_logprobs_idx=None,
            next_token_token_ids_logprobs_val=None,
        )
        result = SimpleNamespace(
            copy_done=event, next_draft_input=None, logits_output=logits_output
        )

        def copy_to_cpu(return_logprob, return_hidden_states):
            assert get_ident() != scheduler_thread
            assert torch.is_inference_mode_enabled()
            assert contexts == [("device", 3), ("stream", private_stream)]
            assert (return_logprob, return_hidden_states) == (True, False)
            if first:
                first_started.set()
                assert release_first.wait(timeout=5)
            else:
                second_started.set()
            result.copy_done.record()

        result.copy_to_cpu = copy_to_cpu
        return result, event

    first, first_event = make_result(True)
    second, second_event = make_result(False)
    worker = TPUAsyncCopyWorker()
    try:
        get_device_module.assert_called_once_with("tpu")
        device_module.Stream.assert_called_once_with(device=3)
        worker.submit(first, return_logprob=True, return_hidden_states=False)
        assert first_started.wait(timeout=5)
        assert not first_event.recorded.is_set()
        worker.submit(second, return_logprob=True, return_hidden_states=False)
        assert not second_started.is_set()
        release_first.set()
        first.copy_done.synchronize()
        second.copy_done.synchronize()
        assert first_event.waiting.is_set()
        assert second_event.waiting.is_set()
    finally:
        release_first.set()
        worker.close()
    assert contexts == []


@pytest.mark.parametrize("host_padded", [False, True])
@pytest.mark.parametrize("copy_draft_tail", [True, False])
def test_copy_done_covers_spec_draft_extend(monkeypatch, copy_draft_tail, host_padded):
    """Draft-extend writes draft KV after the verify outputs are produced, so
    under the KV free fence copy_done must also wait for one of its outputs;
    otherwise the extra copy would only delay result processing."""
    device_module = SimpleNamespace(
        Stream=Mock(),
        stream=lambda value: contextmanager(lambda: (yield))(),
    )
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=device_module))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.accelerator,
        "device_index",
        lambda value: contextmanager(lambda: (yield))(),
    )
    issued = []
    draft_tail = object()
    # An independent output, as the tail producers return (not a view of a pool).
    topk_index = Mock(_base=None)
    topk_index.to.side_effect = lambda *args, **kwargs: (
        issued.append("draft") or draft_tail
    )
    event = Mock()
    event.record.side_effect = lambda: issued.append("record")
    if host_padded:
        # The experimental worker's commit writes draft KV; kv_fence_tail reads it.
        draft_input = HostPaddedBlockDraftInput(
            bonus_tokens=torch.zeros(1), new_seq_lens=torch.zeros(1)
        )
        draft_input.kv_fence_tail = topk_index
    else:
        draft_input = EagleDraftInput(topk_index=topk_index)
    result = SimpleNamespace(copy_done=event, next_draft_input=draft_input)
    result.copy_to_cpu = lambda *args: (
        issued.append("copy"),
        result.copy_done.record(),
    )

    worker = TPUAsyncCopyWorker(copy_draft_tail=copy_draft_tail)
    try:
        worker.submit(result, return_logprob=False, return_hidden_states=False)
        tail = result.copy_done.submitted.result(timeout=5)
    finally:
        worker.close()
    if copy_draft_tail:
        assert tail is draft_tail
        assert issued == ["draft", "copy", "record"]
    else:
        assert tail is None
        assert issued == ["copy", "record"]


def test_view_tail_is_cloned_on_the_submitting_thread(monkeypatch):
    """A tail that views a pool the next step donates is cloned in submit(), on the
    scheduler thread ahead of that step; the copy thread only reads the clone."""
    device_module = SimpleNamespace(
        Stream=Mock(),
        stream=lambda value: contextmanager(lambda: (yield))(),
    )
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=device_module))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.accelerator,
        "device_index",
        lambda value: contextmanager(lambda: (yield))(),
    )
    clone_threads = []
    cloned = Mock(_base=None)
    cloned.to.return_value = draft_tail = object()
    view_tail = Mock(_base=object())
    view_tail.clone.side_effect = lambda: (
        clone_threads.append(threading.current_thread()) or cloned
    )
    draft_input = HostPaddedBlockDraftInput(
        bonus_tokens=torch.zeros(1), new_seq_lens=torch.zeros(1)
    )
    draft_input.kv_fence_tail = view_tail
    result = SimpleNamespace(copy_done=Mock(), next_draft_input=draft_input)
    result.copy_to_cpu = lambda *args: result.copy_done.record()

    worker = TPUAsyncCopyWorker(copy_draft_tail=True)
    try:
        worker.submit(result, return_logprob=False, return_hidden_states=False)
        tail = result.copy_done.submitted.result(timeout=5)
    finally:
        worker.close()
    assert clone_threads == [threading.current_thread()]
    view_tail.to.assert_not_called()
    assert tail is draft_tail


def test_copy_to_host_resolves_after_the_transfer_lands(monkeypatch):
    """A single-tensor copy is issued on the worker's stream and resolves only
    once its event has synchronized. A view is copied as it is: a device clone
    would add an eager program per step at the live batch shape. The worker
    thread, started after the scheduler pinned its main thread, leaves that core."""
    steps = []
    placed = []
    monkeypatch.setattr(cpu_pinning, "_other_cpus", {7})
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda pid, cpus: placed.append((get_ident(), pid, set(cpus))),
        raising=False,
    )
    private_stream = object()
    landed = Event()

    @contextmanager
    def on_stream(value):
        steps.append(("enter", value))
        yield
        steps.append(("leave", value))

    class CopyEvent:
        def record(self, stream):
            steps.append(("record", stream))

        def synchronize(self):
            assert landed.wait(timeout=5)
            steps.append("synchronized")

    device_module = SimpleNamespace(
        Stream=Mock(return_value=private_stream), stream=on_stream, Event=CopyEvent
    )
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=device_module))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.accelerator,
        "device_index",
        lambda value: contextmanager(lambda: (yield))(),
    )
    host = object()
    view = Mock(_base=object())
    view.to.side_effect = lambda *args, **kwargs: steps.append("copy") or host

    worker = TPUAsyncCopyWorker()
    try:
        copy = worker.copy_to_host(view)
        with pytest.raises(TimeoutError):
            copy.result(timeout=0.05)
        landed.set()
        assert copy.result(timeout=5) is host
    finally:
        landed.set()
        worker.close()
    view.clone.assert_not_called()
    view.to.assert_called_once_with("cpu", non_blocking=True)
    [(thread, pid, cpus)] = placed
    assert thread != get_ident() and (pid, cpus) == (0, {7})
    assert steps == [
        ("enter", private_stream),
        "copy",
        ("record", private_stream),
        ("leave", private_stream),
        "synchronized",
    ]


def _fake_tpu_device(monkeypatch):
    device_module = SimpleNamespace(
        Stream=Mock(),
        stream=lambda value: contextmanager(lambda: (yield))(),
    )
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=device_module))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.accelerator,
        "device_index",
        lambda value: contextmanager(lambda: (yield))(),
    )


class _BoolEvent:
    """A device event with real bool query(): unrecorded reports done, as on TPU."""

    def __init__(self):
        self.records = 0

    def record(self):
        self.records += 1

    def synchronize(self):
        pass

    def query(self):
        return True


def _tail_result(tail):
    draft_input = HostPaddedBlockDraftInput(
        bonus_tokens=torch.zeros(1), new_seq_lens=torch.zeros(1)
    )
    draft_input.kv_fence_tail = tail
    result = SimpleNamespace(copy_done=_BoolEvent(), next_draft_input=draft_input)
    result.copy_to_cpu = lambda *args: result.copy_done.record()
    return result


@pytest.mark.parametrize("sync", [False, True])
def test_sync_draft_tail_env_selects_the_tail_copy_mode(monkeypatch, sync):
    """SGLANG_TPU_SYNC_DRAFT_TAIL_D2H: the tail copy blocks the copy thread
    (non_blocking=False); unset keeps the non_blocking copy. Through submit()."""
    _fake_tpu_device(monkeypatch)
    tail = Mock(_base=None)
    tail.to.return_value = host = object()
    result = _tail_result(tail)
    with tpu_envs.SGLANG_TPU_SYNC_DRAFT_TAIL_D2H.override(sync):
        worker = TPUAsyncCopyWorker(copy_draft_tail=True)
    try:
        worker.submit(result, return_logprob=False, return_hidden_states=False)
        assert result.copy_done.submitted.result(timeout=5) is host
    finally:
        worker.close()
    tail.to.assert_called_once_with("cpu", non_blocking=not sync)
    assert result.copy_done.event.records == 1
    assert result.copy_done.query() is True


def test_sync_draft_tail_failure_reaches_the_consumer(monkeypatch):
    """A failed synchronous tail copy fails copy_done (query done, synchronize
    raises) instead of letting the record cover an unconfirmed KV write."""
    _fake_tpu_device(monkeypatch)
    tail = Mock(_base=None)
    tail.to.side_effect = RuntimeError("D2H failed")
    result = _tail_result(tail)
    with tpu_envs.SGLANG_TPU_SYNC_DRAFT_TAIL_D2H.override(True):
        worker = TPUAsyncCopyWorker(copy_draft_tail=True)
    try:
        worker.submit(result, return_logprob=False, return_hidden_states=False)
        done = result.copy_done
        with pytest.raises(RuntimeError, match="D2H failed"):
            done.submitted.result(timeout=5)
        # query() reports the failed submission as done (a bool) so the caller
        # synchronizes, which raises; the event was never recorded.
        assert done.query() is True
        with pytest.raises(RuntimeError, match="D2H failed"):
            done.synchronize()
        assert done.event.records == 0
    finally:
        worker.close()


def test_failed_tail_copy_holds_pages_in_the_kv_free_fence(monkeypatch):
    """The KV free fence's on_forward_done synchronizes copy_done before releasing,
    so a failed synchronous tail copy raises there instead of freeing pages."""
    from sglang_tpu.kv_free_fence import KVFreeFence

    _fake_tpu_device(monkeypatch)
    tail = Mock(_base=None)
    tail.to.side_effect = RuntimeError("D2H failed")
    result = _tail_result(tail)
    with tpu_envs.SGLANG_TPU_SYNC_DRAFT_TAIL_D2H.override(True):
        worker = TPUAsyncCopyWorker(copy_draft_tail=True)
    try:
        worker.submit(result, return_logprob=False, return_hidden_states=False)
        fence = SimpleNamespace(
            _in_flight=deque([(1, None, result)]),
            _release=Mock(),
            _maybe_log_stats=Mock(),
            _formed=1,
        )
        with pytest.raises(RuntimeError, match="D2H failed"):
            KVFreeFence.on_forward_done(fence, result)
        fence._release.assert_not_called()
    finally:
        worker.close()


def test_sync_draft_tail_needs_copy_draft_tail(monkeypatch):
    _fake_tpu_device(monkeypatch)
    with tpu_envs.SGLANG_TPU_SYNC_DRAFT_TAIL_D2H.override(True):
        worker = TPUAsyncCopyWorker(copy_draft_tail=False)
    try:
        assert worker.sync_draft_tail is False
    finally:
        worker.close()


def _packed_result():
    """A result carrying a packed D2H (SGLANG_TPU_DSV41_PACKED_RESULT_D2H)."""
    result = SimpleNamespace(copy_done=_BoolEvent(), next_draft_input=None)
    result._tpu_packed_result = SimpleNamespace(tensor=Mock(_base=None))
    result.copy_to_cpu = lambda *args: result.copy_done.record()
    return result


@pytest.mark.parametrize("sync", [False, True])
def test_packed_result_copy_honours_sync_draft_tail(monkeypatch, sync):
    """The packed tensor is the KV-fence tail when a result is packed, so under
    SGLANG_TPU_SYNC_DRAFT_TAIL_D2H it is copied with the blocking D2H, like the
    unpacked tail; unset keeps the non-blocking one."""
    import sglang_tpu.result_copy_worker as rcw

    _fake_tpu_device(monkeypatch)
    used = {}

    def fake_copy_packed(result, packed, return_logprob, return_hidden_states, d2h):
        used["d2h"] = d2h
        host = d2h(packed.tensor)
        result.copy_done.record()
        return host

    monkeypatch.setattr(rcw, "copy_packed_result", fake_copy_packed)
    result = _packed_result()
    tensor = result._tpu_packed_result.tensor
    tensor.to.return_value = host = object()
    monkeypatch.setattr(rcw, "_async_d2h", lambda t: t.to("cpu", non_blocking=True))
    with tpu_envs.SGLANG_TPU_SYNC_DRAFT_TAIL_D2H.override(sync):
        worker = TPUAsyncCopyWorker(copy_draft_tail=True)
    try:
        worker.submit(result, return_logprob=False, return_hidden_states=False)
        assert result.copy_done.submitted.result(timeout=5) is host
    finally:
        worker.close()
    assert (used["d2h"] is rcw._sync_d2h) == sync
    tensor.to.assert_called_once_with("cpu", non_blocking=not sync)
    assert result.copy_done.event.records == 1


def test_packed_sync_copy_failure_reaches_the_consumer(monkeypatch):
    """A failed synchronous packed copy fails copy_done, as the tail copy does."""
    _fake_tpu_device(monkeypatch)
    result = _packed_result()
    result._tpu_packed_result.tensor.to.side_effect = RuntimeError("D2H failed")
    with tpu_envs.SGLANG_TPU_SYNC_DRAFT_TAIL_D2H.override(True):
        worker = TPUAsyncCopyWorker(copy_draft_tail=True)
    try:
        worker.submit(result, return_logprob=False, return_hidden_states=False)
        with pytest.raises(RuntimeError, match="D2H failed"):
            result.copy_done.submitted.result(timeout=5)
        assert result.copy_done.query() is True
        with pytest.raises(RuntimeError, match="D2H failed"):
            result.copy_done.synchronize()
    finally:
        worker.close()
    assert result.copy_done.event.records == 0  # never recorded over the failure


@pytest.mark.parametrize("copy_draft_tail", [False, True])
@pytest.mark.parametrize("sync", [False, True])
def test_packed_fallback_copies_the_tail_with_the_sync_policy(
    monkeypatch, copy_draft_tail, sync
):
    """Fields the pack lacks (logprobs): the result is copied unpacked and the
    packed tensor goes as the tail, blocking iff the sync policy is on; with no
    fence the tail is not copied."""
    _fake_tpu_device(monkeypatch)
    result = _packed_result()
    result.logits_output = SimpleNamespace(
        next_token_logprobs=torch.zeros(1),
        next_token_top_logprobs_val=None,
        next_token_top_logprobs_idx=None,
        next_token_token_ids_logprobs_val=None,
    )
    tensor = result._tpu_packed_result.tensor
    tensor.to.return_value = host = object()
    with tpu_envs.SGLANG_TPU_SYNC_DRAFT_TAIL_D2H.override(sync):
        worker = TPUAsyncCopyWorker(copy_draft_tail=copy_draft_tail)
    try:
        worker.submit(result, return_logprob=True, return_hidden_states=False)
        got = result.copy_done.submitted.result(timeout=5)
    finally:
        worker.close()
    if copy_draft_tail:
        assert got is host
        tensor.to.assert_called_once_with("cpu", non_blocking=not sync)
    else:
        assert got is None
        tensor.to.assert_not_called()
    assert result.copy_done.event.records == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_logprob_rows_reach_host_in_one_copy(monkeypatch):
    """Decode top-k rows are views of one [bs, max_k] tensor; one copy must move them all,
    since each TPU copy blocks. Rows that are not views of one tensor stay for copy_to_cpu."""
    values = torch.arange(12, dtype=torch.float32).reshape(4, 3).clone()
    rows = [values[i][:k] for i, k in enumerate([3, 0, 1, 2])]
    copies = []
    real_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        copies.append(tuple(self.shape))
        return real_to(self, *args, **kwargs).clone()

    monkeypatch.setattr(torch.Tensor, "to", to)
    host_rows = result_copy_worker._rows_to_host(rows)

    assert copies == [(4, 3)]
    for row, host_row in zip(rows, host_rows, strict=True):
        assert torch.equal(row, host_row)

    copies.clear()
    host_rows = result_copy_worker._rows_to_host([values[0][:2], None, values[3]])
    assert copies == [(4, 3)]
    assert host_rows[1] is None
    assert torch.equal(host_rows[2], values[3])

    copies.clear()
    separate = [torch.ones(2), torch.ones(3)]
    advanced = [values[0, [0, 2]], values[1, [1]]]
    for unchanged in (separate, advanced, [], [None]):
        assert result_copy_worker._rows_to_host(unchanged) is unchanged
    assert copies == []
