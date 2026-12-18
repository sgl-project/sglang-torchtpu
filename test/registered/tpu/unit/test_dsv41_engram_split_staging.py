"""engram_split_staging: host staging of the DeepSeek-V4.1 split's Engram layer.

- Rows: valid ids give exactly engram_host.pack_rows's bytes; -1, past-table
  and negative ids, and tokens past T, are zero payload + 255 scales (FP8 and
  MXFP4, several buckets, 1 to 4 gather threads, early on and off), also
  through a raw-transfer slot padded to the physical tile words.
- Double buffer: two tickets per bucket in flight, a third raises; a slot is
  reused only after its consumer (an event, or output tensors) is recorded,
  and its next upload waits for it; the same device tensor every other step.
- Failures: a partial chunk submission waits for the submitted writers before
  releasing the slot (a retry on that slot is correct); a writer that does not
  stop quarantines the slot; H2D submit / wait and ids-copy failures; abort();
  a released host table raises at begin(), rows() and mid-gather.
- Concurrency: concurrent begin() calls get distinct slots; rows() / abort()
  on a ticket in progress raise.
- Early gather: used when the ids event can be waited off-thread; falls back
  to rows() (reason in stats) when it cannot; Event.query() is optional.
- prefault() maps every page of both host arrays; timestamps are monotonic;
  the gather pool never runs more than ``threads``.
"""

import logging
import mmap
import os
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41 import engram_split_staging as ess
from sglang_tpu.models.deepseek_v41.engram_host import pack_rows

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

HEADS, DIM, BLOCK, ROWS = 24, 256, 32, 3000


def _embedding(mxfp4=False, rows=ROWS, seed=0):
    rng = np.random.default_rng(seed)
    payload = DIM // 2 if mxfp4 else DIM
    weight = torch.from_numpy(rng.integers(0, 256, (rows, payload), dtype=np.uint8))
    scale = torch.from_numpy(rng.integers(0, 255, (rows, DIM // BLOCK), dtype=np.uint8))
    return SimpleNamespace(
        weight=weight if mxfp4 else weight.view(torch.float8_e4m3fn),
        scale=scale.view(torch.float8_e8m0fnu),
        dim=DIM,
        mxfp4=mxfp4,
        _shared=True,
    )


def _ids(tokens, rows=ROWS, seed=1, invalid=True):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, rows, (tokens, HEADS))
    if tokens and invalid:
        flat = ids.reshape(-1)
        cells = rng.permutation(flat.size)[: max(3, flat.size // 6)]
        flat[cells[0::3]] = -1
        flat[cells[1::3]] = rows + 7
        flat[cells[2::3]] = -(rows + 3)
        ids[0, 0], ids[-1, -1] = 0, rows - 1
    return torch.from_numpy(ids.astype(np.int32))


def _reference(emb, ids, padded):
    """pack_rows's words, with the payload of -1 / out-of-table ids zeroed (the
    canonical padding; pack_rows already gives them 255 scales)."""
    words = pack_rows(
        emb.weight,
        emb.scale,
        ids.to(torch.int64),
        row_start=0,
        padded_tokens=padded,
        mxfp4=emb.mxfp4,
    )
    payload = emb.weight.shape[1]
    packed = words.view(torch.uint8).view(padded, -1)
    rows = emb.weight.shape[0]
    for t, h in zip(*np.nonzero((ids.numpy() < 0) | (ids.numpy() >= rows))):
        packed[t, h * payload : (h + 1) * payload] = 0
    return words


class Event:
    """Device event double: counts calls; the copy is pending at the first
    query() unless ``ready``; ``fail_off_thread`` makes a wait from a worker
    raise; ``fail`` makes every wait raise."""

    made = []

    def __init__(self, ready=False, fail_off_thread=False, fail=False):
        self.recorded = self.synced = 0
        self.ready, self.fail_off_thread, self.fail = ready, fail_off_thread, fail
        Event.made.append(self)

    def record(self):
        self.recorded += 1

    def query(self):
        # Not ready at the first poll (unless ``ready``), done from then on.
        ready, self.ready = self.ready, True
        return ready

    def synchronize(self):
        if self.fail or (
            self.fail_off_thread
            and threading.current_thread() is not threading.main_thread()
        ):
            raise RuntimeError("event wait failed")
        self.synced += 1


def _event_cls(**kwargs):
    return lambda: Event(**kwargs)


class _FakeBatchTransfer:
    """batch_transfer double: the device tensor is a CPU tensor; the host buffer
    is longer (padded to the physical tile). Fault injection for H2D."""

    def __init__(self):
        self.h2d_calls = 0
        self.fail_submit = self.fail_wait = False

    def batch_transfer_d2h_sync(self, devices, hosts):
        for d, h in zip(devices, hosts):
            h[: d.numel()].copy_(d)

    def batch_transfer_h2d(self, hosts, devices):
        if self.fail_submit:
            raise RuntimeError("h2d submit failed")
        self.h2d_calls += 1
        fail = self.fail_wait

        def wait():
            if fail:
                raise RuntimeError("h2d wait failed")
            for h, d in zip(hosts, devices):
                d.copy_(h[: d.numel()])

        return SimpleNamespace(wait=wait)


class _FakeLayout:
    TILE = 1024

    def get_device_layout_if_materialized(self, tensor):
        return ([0], [[self.TILE]], 32)


class _SyncLog:
    def __init__(self):
        self.calls = []

    def __call__(self, tensors, wait=False):
        self.calls.append((list(tensors), wait))


def _staging(emb, *, raw=False, event=True, **kwargs):
    kwargs.setdefault("heads", HEADS)
    if event:
        kwargs.setdefault("event_cls", _event_cls())
    if raw:
        kwargs.setdefault("batch_transfer_mod", _FakeBatchTransfer())
        kwargs.setdefault("layout_mod", _FakeLayout())
        kwargs.setdefault("sync_fn", _SyncLog())
    return ess.SplitStaging(emb, device="cpu", **kwargs)


def _consume(staging, ticket):
    event = staging.make_consumer_event()
    ticket.record_consumer(event)
    return event


@pytest.mark.parametrize("mxfp4", [False, True])
@pytest.mark.parametrize("threads", [1, 2, 4])
@pytest.mark.parametrize("early", [False, True])
def test_rows_match_pack_rows_with_canonical_padding(mxfp4, threads, early):
    emb = _embedding(mxfp4)
    staging = _staging(emb, buckets=(8, 64, 200), threads=threads, early=early)
    for i, tokens in enumerate((0, 1, 8, 9, 63, 64, 130, 200)):
        ids = _ids(tokens, seed=i)
        ticket = staging.begin(ids.reshape(-1))
        padded = staging.bucket_for(tokens)
        assert ticket.padded_tokens == padded
        got = ticket.rows()
        assert got.dtype == torch.int32 and got.shape == (padded * staging.row_words,)
        assert torch.equal(got, _reference(emb, ids, padded)), (tokens, padded)
        _consume(staging, ticket)
    if early:
        assert staging.stats.early_used == 8
    staging.close()


def test_valid_rows_bitwise_pack_rows():
    emb = _embedding()
    staging = _staging(emb, buckets=(96,), threads=3)
    ids = _ids(80, invalid=False)
    ticket = staging.begin(ids.reshape(-1))
    want = pack_rows(emb.weight, emb.scale, ids.long(), row_start=0, padded_tokens=96)
    assert torch.equal(ticket.rows(), want)
    _consume(staging, ticket)
    staging.close()


@pytest.mark.parametrize("mxfp4", [False, True])
def test_padding_and_invalid_ids_are_zero_payload_invalid_scales(mxfp4):
    emb = _embedding(mxfp4)
    staging = _staging(emb, buckets=(64,), threads=2)
    ids = torch.tensor(
        [-1, ROWS, ROWS + 100, -(2**31), 2**31 - 1] * 24, dtype=torch.int32
    )
    ticket = staging.begin(ids[: 4 * HEADS])  # 4 tokens of invalid ids, 60 padded
    packed = ticket.rows().view(torch.uint8).view(64, -1)
    raw_bytes = HEADS * emb.weight.shape[1]
    assert (packed[:, :raw_bytes] == 0).all()
    assert (packed[:, raw_bytes:] == 255).all()
    _consume(staging, ticket)
    staging.close()


def test_forced_bucket_padded_slot_and_validation():
    emb = _embedding()
    staging = _staging(emb, raw=True, buckets=(16, 48), threads=3)
    ids = _ids(5)
    ticket = staging.begin(ids.reshape(-1), padded_tokens=48)
    got = ticket.rows()
    assert torch.equal(got, _reference(emb, ids, 48))
    slot = (
        staging._slots[48][0] if staging._slots[48][0].owner else staging._slots[48][1]
    )
    upload = slot.upload
    # The host buffer is padded to whole physical tiles past the packed words.
    assert upload.host_buffer.numel() % _FakeLayout.TILE == 0
    assert upload.host_buffer.numel() > got.numel()
    assert torch.equal(upload.host_buffer[: got.numel()], got)
    # The ids landed in the slot's own host ids buffer (pinned on a device).
    assert slot.ids_host.numel() == 48 * HEADS and not slot.ids_host.is_pinned()
    assert torch.equal(slot.ids_host[: ids.numel()], ids.reshape(-1))
    _consume(staging, ticket)
    for bad in (16, 32):
        with pytest.raises(ValueError):
            staging.begin(_ids(20).reshape(-1), padded_tokens=bad)
    with pytest.raises(ValueError):
        staging.begin(_ids(49).reshape(-1))
    with pytest.raises(ValueError):
        staging.begin(_ids(4).reshape(-1).to(torch.int64))
    with pytest.raises(ValueError):
        staging.begin(torch.zeros(HEADS + 1, dtype=torch.int32))
    staging.close()


def test_rejects_unshared_table():
    emb = _embedding()
    emb._shared = False
    with pytest.raises(ValueError):
        ess.SplitStaging(emb, buckets=(8,), device="cpu", threads=1)


def test_released_table_raises():
    emb = _embedding()
    emb.tpu_host_released = True
    with pytest.raises(RuntimeError, match="released"):
        ess.SplitStaging(emb, buckets=(8,), device="cpu", threads=1)
    emb = _embedding()
    staging = _staging(emb, buckets=(8,), threads=1)
    pending = staging.begin(_ids(8).reshape(-1))
    emb.tpu_host_released = True
    with pytest.raises(RuntimeError, match="released"):
        staging.begin(_ids(8).reshape(-1))
    with pytest.raises(RuntimeError, match="released"):
        pending.rows()
    pending.abort()
    # Released while the gather runs: rows() raises instead of staging zeros.
    emb.tpu_host_released = False
    real_gather = staging._gather

    def release_mid_gather(*args):
        real_gather(*args)
        emb.tpu_host_released = True

    staging._gather = release_mid_gather
    ticket = staging.begin(_ids(8).reshape(-1))
    with pytest.raises(RuntimeError, match="released"):
        ticket.rows()
    assert ticket.done and staging.stats.quarantined == 0
    staging.close()


def test_double_buffer_requires_and_waits_for_consumer_event():
    emb = _embedding()
    staging = _staging(emb, raw=True, buckets=(32,), threads=2)
    ids = [_ids(32, seed=s) for s in range(4)]
    t0 = staging.begin(ids[0].reshape(-1))
    t1 = staging.begin(ids[1].reshape(-1))
    with pytest.raises(RuntimeError, match="record the consumer"):
        staging.begin(ids[2].reshape(-1))
    d0 = t0.rows()
    d1 = t1.rows()
    assert d0 is not d1
    snap0 = d0.clone()
    with pytest.raises(ValueError):
        t1.record_consumer([])  # no consumer
    with pytest.raises(RuntimeError, match="record the consumer"):
        staging.begin(ids[2].reshape(-1))
    consumer0 = _consume(staging, t0)
    assert consumer0.recorded == 1
    assert torch.equal(d0, snap0)  # untouched until its slot is reused
    t2 = staging.begin(ids[2].reshape(-1))
    d2 = t2.rows()
    assert consumer0.synced == 1  # waited for before the slot's upload
    assert d2 is d0  # same slot, same device tensor
    assert torch.equal(d2, _reference(emb, ids[2], 32))
    assert torch.equal(d1, _reference(emb, ids[1], 32))
    with pytest.raises(RuntimeError):
        t0.record_consumer(staging.make_consumer_event())  # already recorded
    _consume(staging, t1)
    _consume(staging, t2)
    staging.close()


def test_consumer_tensors_are_waited_for():
    emb = _embedding()
    sync = _SyncLog()
    staging = _staging(emb, raw=True, sync_fn=sync, buckets=(8,), threads=1)
    t0 = staging.begin(_ids(8).reshape(-1))
    t0.rows()
    out = torch.ones(3)
    t0.record_consumer({"logits": out})
    t1 = staging.begin(_ids(8).reshape(-1))
    t1.rows()
    _consume(staging, t1)
    t2 = staging.begin(_ids(8).reshape(-1))
    sync.calls.clear()
    t2.rows()
    assert sync.calls == [([out], True)]
    _consume(staging, t2)
    staging.close()


def test_query_is_optional_and_guarded():
    emb = _embedding()

    class NoQuery:
        def record(self):
            pass

        def synchronize(self):
            pass

    class BadQuery(NoQuery):
        def query(self):
            raise RuntimeError("no query on this device")

    for cls, errors in ((NoQuery, 0), (BadQuery, 1)):
        staging = _staging(emb, event_cls=cls, buckets=(8,), threads=1)
        ticket = staging.begin(_ids(8).reshape(-1))
        ticket.rows()
        assert staging.stats.ids_late == 0 and staging.stats.query_errors == errors
        _consume(staging, ticket)
        staging.close()
    staging = _staging(emb, buckets=(8,), threads=1)
    t0 = staging.begin(_ids(8).reshape(-1))  # Event(ready=False)
    t0.rows()
    assert staging.stats.ids_late == 1
    _consume(staging, t0)
    assert "rows=1" in staging.stats.summary()
    staging.close()


def test_abort_releases_slot():
    emb = _embedding()
    staging = _staging(emb, buckets=(16,), threads=2)
    ids = _ids(16)
    t0 = staging.begin(ids.reshape(-1))
    t1 = staging.begin(ids.reshape(-1))
    t0.abort()
    t0.abort()  # idempotent
    assert t0.done and t0.state == ess.Ticket.ABORTED
    with pytest.raises(RuntimeError):
        t0.rows()
    with pytest.raises(RuntimeError):
        t0.record_consumer(staging.make_consumer_event())
    t2 = staging.begin(ids.reshape(-1))
    t2.rows()
    t2.abort()  # rows() returned, B not queued
    t1.rows()
    _consume(staging, t1)
    t1.abort()  # no-op once the consumer is recorded
    t3 = staging.begin(ids.reshape(-1))
    assert torch.equal(t3.rows(), _reference(emb, ids, 16))
    _consume(staging, t3)
    assert staging.stats.aborts == 2 and staging.stats.quarantined == 0
    staging.close()


def _slow(fn, delay, done):
    def slow(lo, hi):
        time.sleep(delay)
        try:
            return fn(lo, hi)
        finally:
            done.set()

    return slow


def _slow_submit(staging, *, delay, fail_at):
    """Wrap the pool's submit: the first chunk sleeps ``delay`` s before
    writing; submit number ``fail_at`` raises before queuing anything."""
    real_submit = staging._pool.submit
    state = {"n": 0, "writer_done": threading.Event()}

    def submit(fn, lo, hi):
        state["n"] += 1
        if state["n"] == fail_at:
            raise RuntimeError("submit failed")
        if state["n"] == 1:
            return real_submit(_slow(fn, delay, state["writer_done"]), lo, hi)
        return real_submit(fn, lo, hi)

    staging._pool.submit = submit
    return real_submit, state


def _other_slot(staging, bucket, slot):
    (other,) = [s for s in staging._slots[bucket] if s is not slot]
    return other


def test_submit_failure_drains_tracked_writers_and_quarantines():
    emb = _embedding()
    staging = _staging(emb, buckets=(256,), threads=4)
    ticket = staging.begin(_ids(256, seed=8).reshape(-1))
    slot = ticket._slot
    real_submit, state = _slow_submit(staging, delay=0.3, fail_at=2)
    with pytest.raises(ess.SlotQuarantinedError) as info:
        ticket.rows()
    assert "submit failed" in str(info.value.__cause__)
    # The tracked writer still stopped before rows() returned.
    assert state["writer_done"].is_set()
    assert ticket.done and slot.quarantined and staging.stats.quarantined == 1
    assert slot.owner is None
    staging._pool.submit = real_submit
    ids = _ids(256, seed=9)
    retry = staging.begin(ids.reshape(-1))
    assert retry._slot is _other_slot(staging, 256, slot)
    assert torch.equal(retry.rows(), _reference(emb, ids, 256))
    _consume(staging, retry)
    staging.close()


def test_submit_failure_after_enqueue_quarantines():
    """ThreadPoolExecutor queues the work item before it starts a thread; a
    failure there leaves a writer with no future to wait for."""
    emb = _embedding()
    staging = _staging(emb, buckets=(256,), threads=4)
    real_pool = staging._pool
    writer_done = threading.Event()

    class EnqueueThenRaise:
        def submit(self, fn, lo, hi):
            real_pool.submit(_slow(fn, 0.3, writer_done), lo, hi)
            raise RuntimeError("can't start new thread")

    staging._pool = EnqueueThenRaise()
    ticket = staging.begin(_ids(256, seed=8).reshape(-1))
    slot = ticket._slot
    with pytest.raises(ess.SlotQuarantinedError):
        ticket.rows()
    assert slot.quarantined and slot.owner is None
    assert not writer_done.is_set()  # the untracked writer is still pending
    staging._pool = real_pool
    ids = _ids(256, seed=9)
    retry = staging.begin(ids.reshape(-1))
    assert retry._slot is _other_slot(staging, 256, slot)
    got = retry.rows()
    assert writer_done.wait(5)  # it wrote into the quarantined slot only
    assert torch.equal(got, _reference(emb, ids, 256))
    _consume(staging, retry)
    staging.close()


def test_writer_that_does_not_stop_quarantines_slot(monkeypatch):
    emb = _embedding()
    staging = _staging(emb, buckets=(256,), threads=4)
    staging.drain_timeout_s = 0.05
    real_submit = staging._pool.submit
    writer_done = threading.Event()
    real_take = np.take

    def submit(fn, lo, hi):
        return real_submit(_slow(fn, 0.6, writer_done), lo, hi)

    def take(*args, **kwargs):
        if threading.current_thread() is threading.main_thread():
            raise RuntimeError("caller chunk failed")
        return real_take(*args, **kwargs)

    staging._pool.submit = submit
    monkeypatch.setattr(ess.np, "take", take)
    ticket = staging.begin(_ids(256, seed=8).reshape(-1))
    slot = ticket._slot
    with pytest.raises(ess.SlotQuarantinedError) as info:
        ticket.rows()
    assert "caller chunk failed" in str(info.value.__cause__)
    assert slot.quarantined and staging.stats.failures == 1
    monkeypatch.setattr(ess.np, "take", real_take)
    staging._pool.submit = real_submit
    staging.drain_timeout_s = 30.0
    # Only the other slot is used, while the stuck writers are still writing.
    for seed in range(3):
        ids = _ids(256, seed=20 + seed)
        retry = staging.begin(ids.reshape(-1))
        assert retry._slot is _other_slot(staging, 256, slot)
        assert torch.equal(retry.rows(), _reference(emb, ids, 256))
        _consume(staging, retry)
    writer_done.wait(5)
    staging.close()


def test_worker_failure_raises_and_frees_slot(monkeypatch):
    emb = _embedding()
    staging = _staging(emb, buckets=(256,), threads=4)
    real_take = np.take

    def failing_take(*args, **kwargs):
        if threading.current_thread().name.startswith("engram-split"):
            raise MemoryError("worker gather failed")
        return real_take(*args, **kwargs)

    held = staging.begin(_ids(256, seed=5).reshape(-1))
    ticket = staging.begin(_ids(256).reshape(-1))
    monkeypatch.setattr(ess.np, "take", failing_take)
    with pytest.raises(MemoryError):
        ticket.rows()
    monkeypatch.setattr(ess.np, "take", real_take)
    assert ticket.done and staging.stats.failures == 1
    ticket.abort()  # no-op after a failed rows()
    assert staging.stats.aborts == 0 and staging.stats.quarantined == 0
    ids = _ids(256, seed=9)
    retry = staging.begin(ids.reshape(-1))
    assert torch.equal(retry.rows(), _reference(emb, ids, 256))
    _consume(staging, retry)
    held.abort()
    staging.close()


@pytest.mark.parametrize("interrupt", [False, True])
def test_caller_chunk_failure_waits_for_workers(monkeypatch, interrupt):
    emb = _embedding()
    staging = _staging(emb, buckets=(256,), threads=3)
    real_take = np.take
    active = []
    error = KeyboardInterrupt if interrupt else RuntimeError

    def take(*args, **kwargs):
        if threading.current_thread() is threading.main_thread():
            raise error("caller chunk failed")
        active.append(1)
        time.sleep(0.05)
        out = real_take(*args, **kwargs)
        active.pop()
        return out

    monkeypatch.setattr(ess.np, "take", take)
    ticket = staging.begin(_ids(256).reshape(-1))
    with pytest.raises(error, match="caller chunk failed"):
        ticket.rows()
    assert not active  # no worker still writing into the released slot
    # Every writer is proven stopped: released, not quarantined.
    assert ticket.done and staging.stats.quarantined == 0
    staging.close()


@pytest.mark.parametrize("phase", ["submit", "wait"])
def test_h2d_failure_quarantines(phase):
    emb = _embedding()
    transfer = _FakeBatchTransfer()
    staging = _staging(
        emb, raw=True, batch_transfer_mod=transfer, buckets=(8,), threads=1
    )
    setattr(transfer, f"fail_{phase}", True)
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    with pytest.raises(ess.SlotQuarantinedError) as info:
        ticket.rows()
    assert f"h2d {phase} failed" in str(info.value.__cause__)
    assert slot.quarantined and slot.owner is None
    assert staging.stats.quarantined == 1 and staging.stats.failures == 1
    setattr(transfer, f"fail_{phase}", False)
    for seed in range(2):
        ids = _ids(8, seed=seed)
        ticket = staging.begin(ids.reshape(-1))
        assert ticket._slot is _other_slot(staging, 8, slot)
        assert torch.equal(ticket.rows(), _reference(emb, ids, 8))
        _consume(staging, ticket)
    staging.close()


class _InterruptOnce:
    """Future proxy whose first result() raises ``error`` (a signal handler
    raising while rows() waits)."""

    def __init__(self, future, error=KeyboardInterrupt):
        self.future, self.error, self.calls = future, error, 0

    def done(self):
        return self.future.done()

    def cancel(self):
        return self.future.cancel()

    def cancelled(self):
        return self.future.cancelled()

    def exception(self, timeout=None):
        return self.future.exception(timeout)

    def result(self, timeout=None):
        self.calls += 1
        if self.calls == 1:
            raise self.error
        return self.future.result(timeout)


class _Gate(Event):
    """An ids copy that completes only when ``gate`` opens; waits never time
    out by themselves, so any bound comes from the module."""

    gate = None
    with_query = True

    def query(self):
        if not type(self).with_query:
            raise AttributeError("query")
        return type(self).gate.is_set()

    def synchronize(self):
        type(self).gate.wait()
        self.synced += 1


@pytest.mark.parametrize("copy_lands", [False, True])
def test_early_wait_interrupted(copy_lands):
    class Copy(_Gate):
        gate = threading.Event()

    emb = _embedding()
    staging = _staging(emb, event_cls=Copy, buckets=(64,), threads=2, early=True)
    staging.drain_timeout_s = 5.0 if copy_lands else 0.1
    ticket = staging.begin(_ids(64, seed=1).reshape(-1))
    slot = ticket._slot
    ticket._early = _InterruptOnce(ticket._early)
    if copy_lands:
        threading.Timer(0.1, Copy.gate.set).start()
    with pytest.raises(KeyboardInterrupt):
        ticket.rows()
    assert ticket.done and slot.owner is None
    if copy_lands:
        # The copy and the early gather completed during cleanup: released.
        assert not slot.quarantined and staging.stats.quarantined == 0
    else:
        # The copy is still pending: the slot must never be reused, and the
        # stuck early worker turns early mode off.
        assert slot.quarantined and staging.stats.quarantined == 1
        assert staging.stats.early_disabled == 1
        Copy.gate.set()
    for seed in range(3):
        ids = _ids(64, seed=10 + seed)
        retry = staging.begin(ids.reshape(-1))
        if not copy_lands:
            assert retry._slot is _other_slot(staging, 64, slot)
        assert torch.equal(retry.rows(), _reference(emb, ids, 64))
        _consume(staging, retry)
    staging.close()


def test_early_interrupt_while_gather_still_writes(monkeypatch):
    """The ids landed (the event is done) but the early gather is still writing
    the slot when rows() is interrupted: the slot must not be released."""
    emb = _embedding()
    staging = _staging(
        emb, event_cls=_event_cls(ready=True), buckets=(64,), threads=1, early=True
    )
    staging.drain_timeout_s = 0.1
    real_take = np.take
    writing = threading.Event()

    def slow_take(*args, **kwargs):
        if threading.current_thread().name.startswith("engram-split-early"):
            writing.set()
            time.sleep(0.5)
        return real_take(*args, **kwargs)

    monkeypatch.setattr(ess.np, "take", slow_take)
    ticket = staging.begin(_ids(64, seed=1).reshape(-1))
    slot = ticket._slot
    assert writing.wait(5)
    ticket._early = _InterruptOnce(ticket._early)
    with pytest.raises(KeyboardInterrupt):
        ticket.rows()
    assert slot.quarantined and slot.owner is None and ticket.done
    monkeypatch.setattr(ess.np, "take", real_take)
    ids = _ids(64, seed=3)
    retry = staging.begin(ids.reshape(-1))
    assert retry._slot is _other_slot(staging, 64, slot)
    assert torch.equal(retry.rows(), _reference(emb, ids, 64))
    _consume(staging, retry)
    staging.close()


def test_early_timeout_error_while_gather_runs(monkeypatch):
    """An ordinary exception (TimeoutError from a SIGALRM handler) during the
    early future's wait is not completion: the running gather quarantines."""
    emb = _embedding()
    staging = _staging(
        emb, event_cls=_event_cls(ready=True), buckets=(64,), threads=1, early=True
    )
    staging.drain_timeout_s = 0.1
    real_take = np.take
    writing, release = threading.Event(), threading.Event()

    def slow_take(*args, **kwargs):
        if threading.current_thread().name.startswith("engram-split-early"):
            writing.set()
            release.wait(5)
        return real_take(*args, **kwargs)

    monkeypatch.setattr(ess.np, "take", slow_take)
    ticket = staging.begin(_ids(64, seed=1).reshape(-1))
    slot = ticket._slot
    assert writing.wait(5)
    ticket._early = _InterruptOnce(ticket._early, TimeoutError("alarm"))
    with pytest.raises(TimeoutError, match="alarm"):
        ticket.rows()
    assert slot.quarantined and slot.owner is None and ticket.done
    assert staging.stats.early_disabled == 1
    release.set()
    staging.close()


@pytest.mark.parametrize("with_query", [True, False])
def test_abort_is_bounded_with_a_pending_ids_event(with_query):
    class Stuck(_Gate):
        gate = threading.Event()

    Stuck.with_query = with_query
    emb = _embedding()
    staging = _staging(emb, event_cls=Stuck, buckets=(8,), threads=1)
    staging.drain_timeout_s = 0.2
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    t0 = time.monotonic()
    ticket.abort()
    assert time.monotonic() - t0 < 2.0
    assert ticket.state == ess.Ticket.ABORTED
    assert slot.quarantined and slot.owner is None
    Stuck.gate.set()  # free the helper thread
    staging.close()


def test_stuck_early_worker_does_not_stall_healthy_slot():
    gate = threading.Event()

    class FirstStuck(Event):
        # The first ticket's ids copy never lands on its own; later ones do.
        def query(self):
            return self is not Event.made[first] or gate.is_set()

        def synchronize(self):
            if self is Event.made[first]:
                gate.wait()
            self.synced += 1

    first = len(Event.made)
    emb = _embedding()
    staging = _staging(emb, event_cls=FirstStuck, buckets=(64,), threads=2, early=True)
    staging.drain_timeout_s = 0.2
    stuck = staging.begin(_ids(64, seed=1).reshape(-1))  # slot 0, worker stuck
    stuck_slot = stuck._slot
    ids = _ids(64, seed=2)
    queued = staging.begin(ids.reshape(-1))  # slot 1, queued behind it
    t0 = time.monotonic()
    stuck.abort()
    assert time.monotonic() - t0 < 2.0
    assert stuck_slot.quarantined and stuck.state == ess.Ticket.ABORTED
    assert staging.stats.early_disabled == 1
    assert "did not finish" in staging.stats.early_disabled_reason
    # The queued early gather was cancelled: rows() gathers here, correctly.
    assert torch.equal(queued.rows(), _reference(emb, ids, 64))
    assert staging.stats.early_fallbacks == 1
    _consume(staging, queued)
    for seed in range(2):
        ids = _ids(64, seed=10 + seed)
        ticket = staging.begin(ids.reshape(-1))
        assert ticket._early is None and ticket._slot is not stuck_slot
        assert torch.equal(ticket.rows(), _reference(emb, ids, 64))
        _consume(staging, ticket)
    ticket = staging.begin(_ids(64).reshape(-1))
    ticket.abort()  # not rejected
    assert ticket.state == ess.Ticket.ABORTED and staging.stats.quarantined == 1
    gate.set()
    staging.close()


def test_interrupted_ids_wait_quarantines():
    class Interrupting(Event):
        def synchronize(self):
            raise KeyboardInterrupt

    emb = _embedding()
    staging = _staging(emb, event_cls=Interrupting, buckets=(8,), threads=1)
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    with pytest.raises(KeyboardInterrupt):
        ticket.rows()
    assert slot.quarantined and slot.owner is None and ticket.done
    staging.close()


def test_early_submit_rejection_quarantines_without_leaking():
    emb = _embedding()
    staging = _staging(emb, buckets=(8,), threads=1, early=True)

    def reject(*args, **kwargs):
        raise RuntimeError("early submit rejected")

    staging._early_pool.submit = reject
    for n in (1, 2):
        with pytest.raises(RuntimeError, match="early submit rejected"):
            staging.begin(_ids(8).reshape(-1))
        assert staging.stats.quarantined == n
        assert all(s.owner is None for s in staging._slots[8])
    with pytest.raises(RuntimeError, match=r"no usable slot .*0 held, 2 quarantined"):
        staging.begin(_ids(8).reshape(-1))
    staging.close()
    # A closed staging refuses begin() before reserving a slot.
    staging = _staging(emb, buckets=(8,), threads=1, early=True)
    staging.close()
    with pytest.raises(RuntimeError, match="closed"):
        staging.begin(_ids(8).reshape(-1))
    assert staging.stats.quarantined == 0


def test_ids_wait_and_event_record_failures():
    emb = _embedding()
    staging = _staging(emb, event_cls=_event_cls(fail=True), buckets=(8,), threads=1)
    ticket = staging.begin(_ids(8).reshape(-1))
    with pytest.raises(ess.SlotQuarantinedError):
        ticket.rows()
    assert staging.stats.quarantined == 1
    staging.close()

    class BadRecord(Event):
        def record(self):
            raise RuntimeError("record failed")

    staging = _staging(emb, event_cls=BadRecord, buckets=(8,), threads=1)
    with pytest.raises(RuntimeError, match="record failed"):
        staging.begin(_ids(8).reshape(-1))
    # CPU ids copy synchronously, so the slot is released, not quarantined.
    assert staging.stats.quarantined == 0
    assert all(s.owner is None for s in staging._slots[8])
    staging.close()


def test_concurrent_begin_gets_distinct_slots():
    emb = _embedding()
    staging = _staging(emb, buckets=(8,), threads=1)
    for _ in range(30):
        barrier = threading.Barrier(2)
        got = [None, None]

        def run(i):
            barrier.wait()
            got[i] = staging.begin(_ids(8, seed=i).reshape(-1))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert got[0]._slot is not got[1]._slot
        for ticket in got:
            ticket.abort()
    staging.close()


def test_rows_or_abort_in_progress_raise():
    emb = _embedding()
    staging = _staging(emb, buckets=(8,), threads=1)
    entered, release = threading.Event(), threading.Event()
    real_gather = staging._gather

    def blocking_gather(*args):
        entered.set()
        release.wait(5)
        real_gather(*args)

    staging._gather = blocking_gather
    ids = _ids(8)
    ticket = staging.begin(ids.reshape(-1))
    result = {}
    worker = threading.Thread(target=lambda: result.update(rows=ticket.rows()))
    worker.start()
    assert entered.wait(5)
    assert ticket.state == ess.Ticket.IN_PROGRESS
    with pytest.raises(RuntimeError, match="in progress"):
        ticket.rows()
    with pytest.raises(RuntimeError, match="in progress"):
        ticket.abort()
    release.set()
    worker.join()
    assert torch.equal(result["rows"], _reference(emb, ids, 8))
    _consume(staging, ticket)
    staging.close()


def test_early_gather_falls_back_when_off_thread_wait_fails():
    emb = _embedding()
    staging = _staging(
        emb,
        event_cls=_event_cls(fail_off_thread=True),
        buckets=(64,),
        threads=2,
        early=True,
    )
    ids = _ids(64)
    ticket = staging.begin(ids.reshape(-1))
    assert torch.equal(ticket.rows(), _reference(emb, ids, 64))
    stats = staging.stats
    assert stats.early_fallbacks == 1 and stats.early_used == 0
    assert "event wait failed" in stats.early_fallback_reason
    _consume(staging, ticket)
    staging.close()


def test_early_gather_used_failure_and_abort(monkeypatch):
    emb = _embedding()
    staging = _staging(emb, buckets=(256,), threads=2, early=True)
    ids = _ids(256)
    ticket = staging.begin(ids.reshape(-1))
    ticket._early.result(5)  # landed before rows()
    assert torch.equal(ticket.rows(), _reference(emb, ids, 256))
    assert staging.stats.early_used == 1 and staging.stats.early_late == 0
    _consume(staging, ticket)
    # Abort while the early gather may still run: it waits for it.
    ticket = staging.begin(ids.reshape(-1))
    ticket.abort()
    assert ticket.done and staging.stats.quarantined == 0
    # An early gather error surfaces from rows() and frees the slot.
    real_take = np.take

    def failing_take(*args, **kwargs):
        raise MemoryError("early gather failed")

    monkeypatch.setattr(ess.np, "take", failing_take)
    ticket = staging.begin(ids.reshape(-1))
    with pytest.raises(MemoryError):
        ticket.rows()
    monkeypatch.setattr(ess.np, "take", real_take)
    assert ticket.done and staging.stats.quarantined == 0
    staging.close()


def test_two_buckets_tickets_in_flight():
    emb = _embedding()
    staging = _staging(emb, buckets=(8, 128), threads=2)
    cases = [
        (tokens, _ids(tokens, seed=s)) for s, tokens in enumerate((8, 100, 3, 128))
    ]
    tickets = [staging.begin(ids.reshape(-1)) for _, ids in cases]
    results = {}
    for i in reversed(range(len(tickets))):
        results[i] = tickets[i].rows()
    for i, (tokens, ids) in enumerate(cases):
        padded = staging.bucket_for(tokens)
        assert torch.equal(results[i], _reference(emb, ids, padded))
    for ticket in tickets:
        _consume(staging, ticket)
    staging.close()


@pytest.mark.parametrize("early", [False, True])
def test_timestamps_monotonic(early):
    emb = _embedding()
    staging = _staging(emb, buckets=(64,), threads=2, early=early)
    ticket = staging.begin(_ids(64).reshape(-1))
    ticket.rows()
    ts = [ticket.timestamps[k] for k in ("begin", "ids_ready", "gathered", "h2d_done")]
    assert all(isinstance(t, int) for t in ts)
    assert ts == sorted(ts)
    _consume(staging, ticket)
    staging.close()


def test_gather_pool_bounded(monkeypatch):
    emb = _embedding()
    threads = 3
    staging = _staging(emb, buckets=(4096,), threads=threads)
    assert staging._pool._max_workers == threads - 1
    assert staging._early_pool is None
    real_take = np.take
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "threads": set()}

    def take(*args, **kwargs):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            state["threads"].add(threading.get_ident())
        try:
            return real_take(*args, **kwargs)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(ess.np, "take", take)
    for _ in range(3):
        ticket = staging.begin(_ids(4096).reshape(-1))
        ticket.rows()
        _consume(staging, ticket)
    assert 1 < state["peak"] <= threads
    assert len(state["threads"]) <= threads
    staging.close()
    single = _staging(emb, buckets=(8,), threads=1)
    assert single._pool is None


def _rss_kib(address):
    with open("/proc/self/smaps") as f:
        lines = f.read().splitlines()
    for i, line in enumerate(lines):
        head = line.split()[0]
        if "-" in head and not head.endswith(":"):
            lo, hi = (int(x, 16) for x in head.split("-"))
            if lo <= address < hi:
                for entry in lines[i + 1 :]:
                    if entry.startswith("Rss:"):
                        return int(entry.split()[1])
    raise LookupError(hex(address))


@pytest.mark.skipif(not os.path.exists("/proc/self/smaps"), reason="needs Linux smaps")
def test_prefault_maps_every_page():
    rows, page = 4099, mmap.PAGESIZE
    w_bytes, s_bytes = rows * DIM, rows * (DIM // BLOCK)
    fd = os.memfd_create("split_staging_test", 0)
    try:
        # Written through the fd: in the page cache, not mapped by the mapping below.
        os.write(fd, np.full(w_bytes + s_bytes, 7, np.uint8).tobytes())
        mm = mmap.mmap(
            fd, w_bytes + s_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
        )
        raw = torch.frombuffer(mm, dtype=torch.uint8)
        emb = SimpleNamespace(
            weight=raw[:w_bytes].view(torch.float8_e4m3fn).view(rows, DIM),
            scale=raw[w_bytes:].view(torch.float8_e8m0fnu).view(rows, DIM // BLOCK),
            dim=DIM,
            mxfp4=False,
            _shared=True,
        )
        staging = ess.SplitStaging(emb, buckets=(8,), device="cpu", threads=4)
        address = raw.data_ptr()
        assert _rss_kib(address) == 0
        assert staging.prefault() >= 0
        pages = -(-(w_bytes + s_bytes) // page)
        assert _rss_kib(address) * 1024 >= pages * page
        staging.close()
        del emb, raw, staging
        mm.close()
    finally:
        os.close(fd)


def test_touch_pages_reads_full_extent():
    emb = _embedding(rows=1)
    staging = ess.SplitStaging(emb, buckets=(8,), device="cpu", threads=4)
    seen = []

    class Recorder(np.ndarray):
        def __getitem__(self, key):
            seen.append(key)
            return np.ndarray.__getitem__(self, key)

    n = 10 * mmap.PAGESIZE + 17
    pages = staging._touch_pages(np.zeros(n, np.uint8).view(Recorder))
    assert pages == 11
    touched = set()
    for key in seen:
        if isinstance(key, slice):
            touched.update(range(*key.indices(n)))
        else:
            touched.add(key % n)
    assert {i // mmap.PAGESIZE for i in touched} == set(range(11))
    assert n - 1 in touched
    staging.close()


# rows(deadline_s=...) ------------------------------------------------------


def _release_later(gate, after_s=5.0):
    timer = threading.Timer(after_s, gate.set)
    timer.daemon = True
    timer.start()


@pytest.mark.parametrize("with_query", [True, False])
def test_deadline_on_a_stuck_ids_copy_quarantines_in_time(with_query, request):
    class Stuck(_Gate):
        gate = threading.Event()

    request.addfinalizer(Stuck.gate.set)  # never leave a helper blocked
    _release_later(Stuck.gate)  # an unbounded wait fails the timing assert, not hang

    Stuck.with_query = with_query
    emb = _embedding()
    staging = _staging(emb, event_cls=Stuck, buckets=(8,), threads=1)
    staging.drain_timeout_s = 0.2
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    t0 = time.monotonic()
    with pytest.raises(ess.StagingDeadlineError):
        ticket.rows(deadline_s=0.2)
    assert time.monotonic() - t0 < 2.0
    assert isinstance(ess.StagingDeadlineError("x"), ess.SlotQuarantinedError)
    assert ticket.state == ess.Ticket.FAILED and ticket.done
    assert slot.quarantined and slot.owner is None
    s = staging.stats
    assert (s.deadlines, s.failures, s.quarantined) == (1, 1, 1)
    assert "deadlines=1" in s.summary()
    assert ticket.timestamps["rows_called"] is not None
    Stuck.gate.set()  # free the helper thread
    # The other slot still serves, with a deadline that is met.
    ids = _ids(8, seed=3)
    ok = staging.begin(ids.reshape(-1))
    assert ok._slot is _other_slot(staging, 8, slot)
    assert torch.equal(ok.rows(deadline_s=30.0), _reference(emb, ids, 8))
    _consume(staging, ok)
    assert staging.stats.deadlines == 1
    staging.close()


def test_deadline_on_a_stuck_h2d_quarantines_in_time(request):
    class StuckTransfer(_FakeBatchTransfer):
        gate = threading.Event()
        stuck = True

        def batch_transfer_h2d(self, hosts, devices):
            handle = super().batch_transfer_h2d(hosts, devices)
            if not type(self).stuck:
                return handle
            gate, inner = type(self).gate, handle.wait

            def wait():  # never completes on its own, no timeout of its own
                gate.wait()
                inner()

            return SimpleNamespace(wait=wait)

    request.addfinalizer(StuckTransfer.gate.set)
    _release_later(
        StuckTransfer.gate
    )  # an unbounded wait fails the timing assert, not hang
    emb = _embedding()
    transfer = StuckTransfer()
    staging = _staging(
        emb, raw=True, batch_transfer_mod=transfer, buckets=(8,), threads=1
    )
    staging.drain_timeout_s = 0.2
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    t0 = time.monotonic()
    with pytest.raises(ess.StagingDeadlineError, match="H2D"):
        ticket.rows(deadline_s=0.2)
    assert time.monotonic() - t0 < 2.0
    assert ticket.state == ess.Ticket.FAILED and ticket.done
    assert slot.quarantined and slot.owner is None
    assert staging.stats.deadlines == 1 and staging.stats.quarantined == 1
    assert ticket.timestamps["gathered"] is not None
    assert ticket.timestamps["h2d_done"] is None
    StuckTransfer.stuck = False
    StuckTransfer.gate.set()
    ids = _ids(8, seed=4)
    ok = staging.begin(ids.reshape(-1))
    assert ok._slot is _other_slot(staging, 8, slot)
    assert torch.equal(ok.rows(deadline_s=30.0), _reference(emb, ids, 8))
    _consume(staging, ok)
    staging.close()


def test_deadline_on_a_stuck_early_gather_disables_early_mode(request):
    class Stuck(_Gate):
        gate = threading.Event()

    request.addfinalizer(Stuck.gate.set)
    _release_later(Stuck.gate)  # an unbounded wait fails the timing assert, not hang

    emb = _embedding()
    staging = _staging(emb, event_cls=Stuck, buckets=(64,), threads=2, early=True)
    staging.drain_timeout_s = 0.2
    ticket = staging.begin(_ids(64, seed=1).reshape(-1))
    slot = ticket._slot
    assert ticket._early is not None
    t0 = time.monotonic()
    with pytest.raises(ess.StagingDeadlineError, match="early gather"):
        ticket.rows(deadline_s=0.2)
    assert time.monotonic() - t0 < 2.0
    assert slot.quarantined and ticket.state == ess.Ticket.FAILED
    assert staging.stats.early_disabled == 1
    assert "deadline" in staging.stats.early_disabled_reason
    assert staging.stats.deadlines == 1
    Stuck.gate.set()
    staging.close()


@pytest.mark.parametrize("early", [False, True])
def test_met_deadline_is_identical_to_no_deadline(early):
    emb = _embedding()
    staging = _staging(emb, buckets=(64,), threads=2, early=early)
    for seed in range(4):
        ids = _ids(64, seed=seed)
        ticket = staging.begin(ids.reshape(-1))
        rows = ticket.rows(deadline_s=30.0 if seed % 2 else None)
        assert torch.equal(rows, _reference(emb, ids, 64))
        ts = ticket.timestamps
        assert ts["begin"] <= ts["rows_called"] <= ts["h2d_done"]
        _consume(staging, ticket)
    assert staging.stats.deadlines == 0 and staging.stats.quarantined == 0
    staging.close()


def test_deadline_executor_is_reused_and_replaced_after_a_stuck_call(request):
    class StuckTransfer(_FakeBatchTransfer):
        gate = threading.Event()
        stuck = True

        def batch_transfer_h2d(self, hosts, devices):
            handle = super().batch_transfer_h2d(hosts, devices)
            if not type(self).stuck:
                return handle
            gate, inner = type(self).gate, handle.wait

            def wait():
                gate.wait()
                inner()

            return SimpleNamespace(wait=wait)

    request.addfinalizer(StuckTransfer.gate.set)
    emb = _embedding()
    staging = _staging(
        emb, raw=True, batch_transfer_mod=StuckTransfer(), buckets=(8,), threads=1
    )
    staging.drain_timeout_s = 0.2
    StuckTransfer.stuck = False
    ok = staging.begin(_ids(8, seed=1).reshape(-1))
    ok.rows(deadline_s=30.0)
    pool = staging._deadline
    assert pool is not None
    _consume(staging, ok)
    StuckTransfer.stuck = True
    stuck = staging.begin(_ids(8, seed=2).reshape(-1))
    with pytest.raises(ess.StagingDeadlineError):
        stuck.rows(deadline_s=0.2)
    assert staging.stats.deadline_executors_replaced == 1
    assert staging._deadline is None  # the stuck worker is abandoned
    # A later bounded call gets a fresh worker, not the stuck one.
    StuckTransfer.stuck = False
    ids = _ids(8, seed=3)
    again = staging.begin(ids.reshape(-1))
    assert torch.equal(again.rows(deadline_s=30.0), _reference(emb, ids, 8))
    assert staging._deadline is not None and staging._deadline is not pool
    _consume(staging, again)
    staging.close()


def test_deadline_worker_started_at_warmup_serves_the_first_bounded_rows():
    emb = _embedding()
    staging = _staging(emb, raw=True, buckets=(8,), threads=1)
    assert staging._deadline is None
    staging.start_deadline_worker()
    worker = staging._deadline
    assert worker is not None and worker._thread.is_alive()
    ids = _ids(8)
    ticket = staging.begin(ids.reshape(-1))
    assert torch.equal(ticket.rows(deadline_s=30.0), _reference(emb, ids, 8))
    assert staging._deadline is worker  # no new worker at the first step
    _consume(staging, ticket)
    staging.close()


def test_passed_deadline_raises_without_starting_the_call():
    calls = []
    staging = SimpleNamespace(
        _deadline_worker=lambda: calls.append("worker"),
    )
    with pytest.raises(ess.StagingDeadlineError):
        ess._bounded(lambda: calls.append("fn"), time.monotonic() - 1.0, "x", staging)
    assert calls == []


def test_deadline_misses_are_rate_limited_in_the_log(caplog):
    staging = _staging(_embedding(), buckets=(8,), threads=1)
    with caplog.at_level(logging.ERROR):
        for _ in range(1000):
            staging._log_deadline(8, 0.1, "late")
    msgs = [r for r in caplog.records if "passed its" in r.getMessage()]
    assert len(msgs) == 11  # first 10 + the 1000th
    staging.close()


def test_deadline_ids_wait_failure_is_not_a_deadline():
    class Failing(Event):
        def query(self):
            raise AttributeError("no query")

        def synchronize(self):
            raise RuntimeError("sync failed")

    emb = _embedding()
    staging = _staging(emb, event_cls=Failing, buckets=(8,), threads=1)
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    t0 = time.monotonic()
    with pytest.raises(ess.SlotQuarantinedError) as info:
        ticket.rows(deadline_s=30.0)
    assert time.monotonic() - t0 < 5.0
    assert not isinstance(info.value, ess.StagingDeadlineError)
    assert "sync failed" in str(info.value.__cause__)
    assert staging.stats.deadlines == 0 and staging.stats.failures == 1
    assert slot.quarantined and ticket.state == ess.Ticket.FAILED
    staging.close()


def test_interrupt_during_the_bounded_ids_wait_quarantines(request):
    class Stuck(_Gate):
        gate = threading.Event()

    Stuck.with_query = False
    request.addfinalizer(Stuck.gate.set)
    emb = _embedding()
    staging = _staging(emb, event_cls=Stuck, buckets=(8,), threads=1)
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    real_join = threading.Thread.join

    def interrupting_join(self, timeout=None):
        if self.name == "engram-split-ids-wait":
            raise KeyboardInterrupt
        return real_join(self, timeout)

    threading.Thread.join = interrupting_join
    try:
        with pytest.raises(KeyboardInterrupt):
            ticket.rows(deadline_s=30.0)
    finally:
        threading.Thread.join = real_join
    assert ticket.state == ess.Ticket.FAILED and ticket.done
    assert slot.quarantined and slot.owner is None
    ticket.abort()  # a no-op, not "in progress"
    staging.close()


def test_bounded_reraises_fns_own_timeout_error():
    staging = _staging(_embedding(), buckets=(8,), threads=1)

    def fn():
        raise TimeoutError("fn's own")

    with pytest.raises(TimeoutError, match="fn's own"):
        ess._bounded(fn, time.monotonic() + 30.0, "x", staging)
    assert staging.stats.deadline_executors_replaced == 0
    staging.close()


def test_budget_spent_in_the_gather_raises_before_the_upload(monkeypatch):
    emb = _embedding()
    transfer = _FakeBatchTransfer()
    staging = _staging(
        emb, raw=True, batch_transfer_mod=transfer, buckets=(8,), threads=1
    )
    real = staging._gather

    def slow_gather(*args, **kwargs):
        time.sleep(0.05)
        return real(*args, **kwargs)

    monkeypatch.setattr(staging, "_gather", slow_gather)
    ticket = staging.begin(_ids(8).reshape(-1))
    with pytest.raises(ess.StagingDeadlineError):
        ticket.rows(deadline_s=0.01)
    assert transfer.h2d_calls == 0  # no submit into a slot about to be quarantined
    assert staging.stats.deadlines == 1 and ticket.state == ess.Ticket.FAILED
    staging.close()


# null_rows ---------------------------------------------------------------------


@pytest.mark.parametrize("mxfp4", [False, True])
def test_null_rows_equal_all_padding_rows_and_are_cached(mxfp4):
    emb = _embedding(mxfp4=mxfp4)
    staging = _staging(emb, buckets=(8, 64), threads=2)
    null = staging.null_rows(64)
    assert null.dtype == torch.int32 and null.shape == (staging.num_words(64),)
    # Identical to staging nothing but -1 ids through the slot path.
    ids = torch.full((64, HEADS), -1, dtype=torch.int32)
    ticket = staging.begin(ids.reshape(-1))
    assert torch.equal(ticket.rows(), null)
    assert torch.equal(null, _reference(emb, ids, 64))
    _consume(staging, ticket)
    assert staging.null_rows(64) is null  # built once
    assert staging.null_rows(8) is not null and staging.null_rows(
        8
    ).numel() == staging.num_words(8)
    with pytest.raises(ValueError):
        staging.null_rows(20)
    # Not one of the double-buffer slots: never overwritten by later uploads.
    assert all(null is not slot.upload.device for slot in staging._slots[64])
    staging.close()


def test_null_rows_use_the_slot_allocation_and_transfer_path():
    """Raw (TPU-like) transfer: null_rows goes through PreparedEngramUpload like
    a slot (same layout probe, same H2D), not a plain host.to(device) copy."""
    emb = _embedding()
    transfer = _FakeBatchTransfer()
    staging = _staging(
        emb, raw=True, batch_transfer_mod=transfer, buckets=(8,), threads=1
    )
    calls = transfer.h2d_calls
    null = staging.null_rows(8)
    assert transfer.h2d_calls == calls + 1  # one raw H2D, at build time
    upload = staging._null_uploads[8]
    assert (
        upload.device is null and upload.pending is None and not upload.needs_consumer
    )
    ids = torch.full((8, HEADS), -1, dtype=torch.int32)
    assert torch.equal(null, _reference(emb, ids, 8))
    assert staging.null_rows(8) is null and transfer.h2d_calls == calls + 1
    staging.close()


def test_late_completion_is_a_deadline_miss_but_the_slot_is_released(monkeypatch):
    """The upload finishes after the deadline (the caller observes it late):
    a deadline miss, not a success; its writes are complete, so the slot is
    released, not quarantined, owing no consumer (B never read it), and
    later healthy steps reuse it."""
    emb = _embedding()
    transfer = _FakeBatchTransfer()
    staging = _staging(
        emb, raw=True, batch_transfer_mod=transfer, buckets=(8,), threads=1
    )
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    real_wait = threading.Event.wait

    def late_wait(self, timeout=None):
        # The worker finishes, but the waiting caller wakes only past the deadline.
        out = real_wait(self, None)
        time.sleep(0.05)
        return out

    monkeypatch.setattr(threading.Event, "wait", late_wait)
    real_submit = ess._DeadlineWorker.submit

    def slow_fn_submit(self, fn):
        def slow():
            time.sleep(0.05)
            return fn()

        return real_submit(self, slow)

    monkeypatch.setattr(ess._DeadlineWorker, "submit", slow_fn_submit)
    with pytest.raises(ess.StagingDeadlineError, match="finished past"):
        ticket.rows(deadline_s=0.02)
    monkeypatch.undo()
    assert ticket.state == ess.Ticket.FAILED and ticket.done
    assert not slot.quarantined and slot.owner is None
    assert staging.stats.deadlines == 1 and staging.stats.quarantined == 0
    # No program read the late rows: the slot owes no consumer.
    assert not slot.upload.needs_consumer
    ticket.abort()  # the guard's abort after a failed rows(): a no-op
    # Later healthy steps on the bucket reuse the late slot (both slots cycle).
    used = []
    for seed in range(2, 5):
        ids = _ids(8, seed=seed)
        healthy = staging.begin(ids.reshape(-1))
        used.append(healthy._slot)
        assert torch.equal(healthy.rows(deadline_s=30.0), _reference(emb, ids, 8))
        _consume(staging, healthy)
    assert slot in used
    assert staging.stats.quarantined == 0 and staging.stats.deadlines == 1
    staging.close()


def test_late_completion_through_the_guard_then_healthy_steps_reuse_the_slot(
    monkeypatch,
):
    """Through SplitStepGuard: a late-completed upload binds the null rows and
    poisons the step; the following healthy steps on that bucket get their
    staged rows on both slots (the late one included), nothing quarantined."""
    from sglang_tpu.models.deepseek_v41 import engram_split_guard as g

    emb = _embedding()
    staging = _staging(emb, raw=True, buckets=(8,), threads=1)
    guard = g.SplitStepGuard(
        null_rows=staging.null_rows, persistent_after=3, deadline_s=0.02
    )
    null = staging.null_rows(8)
    ticket = staging.begin(_ids(8).reshape(-1))
    late_slot = ticket._slot
    real_wait = threading.Event.wait
    real_submit = ess._DeadlineWorker.submit

    def late_wait(self, timeout=None):
        out = real_wait(self, None)
        time.sleep(0.05)
        return out

    def slow_fn_submit(self, fn):
        return real_submit(self, lambda: (time.sleep(0.05), fn())[1])

    monkeypatch.setattr(threading.Event, "wait", late_wait)
    monkeypatch.setattr(ess._DeadlineWorker, "submit", slow_fn_submit)
    rows, ok = guard.rows(ticket, step=1, padded_tokens=8, rids=["r0"])
    monkeypatch.undo()
    g.take_step_failure()
    assert not ok and rows is null and guard.take_poisoned() == {"r0": g.REQUEUE}
    guard.deadline_s = 30.0
    used = []
    for step, seed in enumerate(range(2, 5), start=2):
        ids = _ids(8, seed=seed)
        healthy = staging.begin(ids.reshape(-1))
        used.append(healthy._slot)
        rows, ok = guard.rows(healthy, step=step, padded_tokens=8, rids=["r1"])
        assert ok and torch.equal(rows, _reference(emb, ids, 8))
        _consume(staging, healthy)
    assert late_slot in used
    assert staging.stats.quarantined == 0 and not guard.should_shutdown()
    staging.close()


def test_a_stale_timeout_does_not_drop_the_new_worker():
    staging = _staging(_embedding(), buckets=(8,), threads=1)
    old = staging._deadline_worker()
    staging._abandon_deadline_worker(old)
    new = staging._deadline_worker()
    assert new is not old
    staging._abandon_deadline_worker(old)  # a late timeout on the old worker
    assert staging._deadline is new
    assert staging.stats.deadline_executors_replaced == 1
    staging.close()


def test_hand_over_failure_quarantines(monkeypatch):
    emb = _embedding()
    transfer = _FakeBatchTransfer()
    staging = _staging(
        emb, raw=True, batch_transfer_mod=transfer, buckets=(8,), threads=1
    )
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot

    def failing_submit(self, fn):
        raise KeyboardInterrupt

    monkeypatch.setattr(ess._DeadlineWorker, "submit", failing_submit)
    with pytest.raises(KeyboardInterrupt):
        ticket.rows(deadline_s=5.0)
    assert slot.quarantined and ticket.state == ess.Ticket.FAILED
    staging.close()


def test_a_stuck_bounded_call_does_not_block_process_exit():
    code = textwrap.dedent(
        """
        import threading, time
        from sglang_tpu.models.deepseek_v41 import engram_split_staging as ess
        gate = threading.Event()
        w = ess._DeadlineWorker()
        w.submit(gate.wait)  # stuck forever
        time.sleep(0.1)
        w.stop()
        print("exiting")
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ},
    )
    assert out.returncode == 0 and "exiting" in out.stdout


def test_consumer_failed_releases_the_slot_quarantined():
    """Queuing program B raised after rows() returned: the slot is released
    quarantined (a partly queued program may read it); before rows() returned
    it is a no-op (abort() is the call there)."""
    emb = _embedding()
    staging = _staging(emb, buckets=(16,), threads=2)
    ids = _ids(16).reshape(-1)
    t0 = staging.begin(ids)
    t0.rows()
    t0.consumer_failed()
    t0.consumer_failed()  # no-op once released
    assert t0.state == ess.Ticket.FAILED and staging.stats.quarantined == 1
    assert t0._slot is None
    t1 = staging.begin(ids)  # the other, healthy slot
    t1.consumer_failed()
    assert t1.state == ess.Ticket.PENDING
    t1.abort()
    staging.close()


def test_a_bucket_with_every_slot_quarantined_is_exhausted():
    """begin() on a bucket whose slots are all quarantined raises
    BucketExhaustedError (the guard: persistent); a held slot keeps the plain
    RuntimeError (the caller still owes a consumer or an abort)."""
    emb = _embedding()
    staging = _staging(emb, buckets=(16,), threads=2)
    ids = _ids(16).reshape(-1)
    t0 = staging.begin(ids)
    t0.rows()
    t0.consumer_failed()
    t1 = staging.begin(ids)
    with pytest.raises(RuntimeError) as held:
        staging.begin(ids)
    assert not isinstance(held.value, ess.BucketExhaustedError)
    t1.rows()
    t1.consumer_failed()
    with pytest.raises(ess.BucketExhaustedError, match="0 held, 2 quarantined"):
        staging.begin(ids)
    staging.close()


def test_bucket_exhausted_reports_the_last_quarantine():
    """Ticket.bucket_exhausted(): true once every slot of the ticket's bucket is
    quarantined, including right after this ticket's own failure took the last
    usable one (the guard then marks the failure persistent in the same step)."""
    emb = _embedding()
    staging = _staging(emb, buckets=(16,), threads=2)
    ids = _ids(16).reshape(-1)
    t0 = staging.begin(ids)
    t0.rows()
    t0.consumer_failed()
    assert not t0.bucket_exhausted()  # one healthy slot left
    t1 = staging.begin(ids)
    t1.rows()
    t1.consumer_failed()
    assert t1.bucket_exhausted() and t0.bucket_exhausted()
    staging.close()


def test_a_failing_deadline_log_still_releases_the_slot(request, monkeypatch):
    """The deadline log line raising must not keep the ticket in progress with
    its slot owned: the slot is released (quarantined) first, the log failure is
    contained, and the deadline error itself propagates."""

    class Stuck(_Gate):
        gate = threading.Event()

    request.addfinalizer(Stuck.gate.set)
    _release_later(Stuck.gate)
    Stuck.with_query = True
    emb = _embedding()
    staging = _staging(emb, event_cls=Stuck, buckets=(8,), threads=1)
    staging.drain_timeout_s = 0.2

    def broken_log(*args, **kwargs):
        raise RuntimeError("log handler failed")

    monkeypatch.setattr(staging, "_log_deadline", broken_log)
    ticket = staging.begin(_ids(8).reshape(-1))
    slot = ticket._slot
    with pytest.raises(ess.StagingDeadlineError):
        ticket.rows(deadline_s=0.2)
    assert ticket.state == ess.Ticket.FAILED and ticket.done
    assert slot.quarantined and slot.owner is None
    assert staging.stats.deadlines == 1
    Stuck.gate.set()
    staging.close()


class _RaisingHandler(logging.Handler):
    def emit(self, record):
        raise RuntimeError("log handler failed")


def test_a_raising_log_handler_never_keeps_a_slot_owned():
    """Quarantine logging runs after the terminal transition: with a log handler
    that raises, consumer_failed() still releases the slot quarantined and the
    ticket is done; the original error of a failing caller is unaffected."""
    emb = _embedding()
    staging = _staging(emb, buckets=(16,), threads=2)
    ids = _ids(16).reshape(-1)
    handler = _RaisingHandler()
    handler.raiseExceptions = True
    log = logging.getLogger(ess.__name__)
    log.addHandler(handler)
    old_raise, logging.raiseExceptions = logging.raiseExceptions, True
    try:
        t0 = staging.begin(ids)
        t0.rows()
        t0.consumer_failed()
        assert t0.state == ess.Ticket.FAILED and t0.done
        assert staging.stats.quarantined == 1
        t1 = staging.begin(ids)  # the other slot is free and usable
        t1.abort()
    finally:
        log.removeHandler(handler)
        logging.raiseExceptions = old_raise
    staging.close()


def test_an_interrupt_at_the_start_of_rows_releases_the_slot(monkeypatch):
    """The first clock reads of rows() run inside its cleanup: an interrupt there
    releases the slot (nothing was started) and propagates unchanged."""
    emb = _embedding()
    staging = _staging(emb, buckets=(16,), threads=2)
    ticket = staging.begin(_ids(16).reshape(-1))
    slot = ticket._slot
    real = ess.time.monotonic_ns
    calls = []

    def interrupting():
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real()

    monkeypatch.setattr(ess.time, "monotonic_ns", interrupting)
    with pytest.raises(KeyboardInterrupt):
        ticket.rows()
    monkeypatch.setattr(ess.time, "monotonic_ns", real)
    assert ticket.done and ticket.state == ess.Ticket.FAILED
    assert slot.owner is None and not slot.quarantined
    staging.close()


@pytest.mark.parametrize("ok", [True, False])
def test_an_interrupt_racing_completion_keeps_the_outcome_class(ok):
    """_bounded(): a wait interrupted after the call completed propagates the
    interrupt; if the call itself failed (writes may be outstanding) the
    interrupt is marked unsettled so the slot is quarantined, never reused."""
    from types import SimpleNamespace

    class Done:
        def wait(self, timeout):
            raise KeyboardInterrupt

        def is_set(self):
            return True

    call = SimpleNamespace(done=Done(), ok=ok, value=None, finished_at=None)
    worker = SimpleNamespace(submit=lambda fn: call)
    abandoned = []
    staging = SimpleNamespace(
        _deadline_worker=lambda: worker,
        _abandon_deadline_worker=lambda w: abandoned.append(w),
    )
    with pytest.raises(KeyboardInterrupt) as info:
        ess._bounded(lambda: None, time.monotonic() + 30, "the H2D", staging)
    assert ess._is_unsettled(info.value) is (not ok)
    assert not abandoned  # the call finished: the worker is not abandoned

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
