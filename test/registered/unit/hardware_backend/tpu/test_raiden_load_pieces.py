"""A decode behind a pipeline prefill restores host-cached KV in bounded pieces.

RaidenKVTransfer.load cuts a host-to-device load longer than its piece size
into pieces, issued in order and one in flight at a time; the event it returns
is ready only when the last has landed, so whatever polls it (the load-back
gate that keeps a restored request out of the batch) holds as for one copy.
Anywhere else a load stays one copy. No TPU or tpu-sync.
"""

from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden import copy_bound, landing_log
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.raiden_transfer import (
    PiecewiseEvent,
    RaidenFutureEvent,
    RaidenKVTransfer,
)
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT, CombinedFutureEvent

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PIECE = 4


class Future:
    """A raiden future that lands when the test says so."""

    def __init__(self, error=None):
        self.landed, self.error = False, error

    def is_ready(self):
        return self.landed

    def ok(self):
        return self.error is None

    def error_message(self):
        return self.error or ""


class Manager:
    """Records every host-to-device copy, in the order issued."""

    def __init__(self):
        self.copies = []  # (host pages, device pages, counts, future)

    def h2d(self, host, device, counts):
        self.copies.append((list(host), list(device), list(counts), Future()))
        return self.copies[-1][3]

    def in_flight(self):
        return sum(not future.landed for *_, future in self.copies)

    def land(self, index=-1):
        self.copies[index][3].landed = True


def transfer(piece=PIECE):
    t = object.__new__(RaidenKVTransfer)
    t._mgr = Manager()
    if piece is not None:
        t._load_piece_pages = piece
    return t


def pages(n):
    return list(range(100, 100 + n)), list(range(500, 500 + n))


@pytest.mark.parametrize("n", [1, PIECE - 1, PIECE])
def test_a_load_within_one_piece_is_one_copy(n):
    t = transfer()
    host, device = pages(n)
    event = t.load(host, device)
    assert isinstance(event, RaidenFutureEvent)
    assert [copy[:3] for copy in t._mgr.copies] == [(host, device, [1] * n)]
    assert not event.query()
    t._mgr.land()
    assert event.query()


@pytest.mark.parametrize("n", [PIECE + 1, 2 * PIECE, 3 * PIECE + 2])
def test_a_long_load_moves_every_page_once_in_order_one_piece_at_a_time(n):
    t = transfer()
    host, device = pages(n)
    event = t.load(host, device)
    pieces = -(-n // PIECE)
    for issued in range(1, pieces + 1):
        # Polling without a landing issues nothing and the load is not ready.
        assert not event.query() and not event.query()
        assert len(t._mgr.copies) == issued and t._mgr.in_flight() == 1
        t._mgr.land()
    assert event.query() and event.query()
    assert len(t._mgr.copies) == pieces
    assert [len(copy[0]) for copy in t._mgr.copies] == [PIECE] * (n // PIECE) + (
        [n % PIECE] if n % PIECE else []
    )
    assert [page for copy in t._mgr.copies for page in copy[0]] == host
    assert [page for copy in t._mgr.copies for page in copy[1]] == device
    assert all(copy[2] == [1] * len(copy[0]) for copy in t._mgr.copies)


def test_a_later_piece_keeps_the_pages_the_load_was_given():
    """The caller may reuse its lists once load returns."""
    t = transfer()
    host, device = pages(2 * PIECE + 1)
    wanted = (list(host), list(device))
    event = t.load(host, device)
    host.clear()
    device.reverse()
    for _ in range(3):
        t._mgr.land()
        event.query()
    assert [page for copy in t._mgr.copies for page in copy[0]] == wanted[0]
    assert [page for copy in t._mgr.copies for page in copy[1]] == wanted[1]


def test_the_blocking_wait_moves_every_piece():
    """synchronize, the flush path, issues and waits out each piece in turn."""
    t = transfer()
    host, device = pages(3 * PIECE)
    h2d = t._mgr.h2d

    def lands_at_once(*args):
        future = h2d(*args)
        assert t._mgr.in_flight() == 1
        future.landed = True
        return future

    t._mgr.h2d = lands_at_once
    event = t.load(host, device)
    event.synchronize()
    assert len(t._mgr.copies) == 3
    assert [page for copy in t._mgr.copies for page in copy[0]] == host
    assert event.query()
    event.synchronize()  # again, as loading_check does after a ready poll
    assert len(t._mgr.copies) == 3


def test_a_failed_piece_raises_and_issues_nothing_after_it():
    t = transfer()
    event = t.load(*pages(3 * PIECE))
    t._mgr.land()
    assert not event.query()  # piece 1 issued
    t._mgr.copies[1][3].error = "no route"
    t._mgr.land()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="no route"):
            event.query()
    assert len(t._mgr.copies) == 2


def test_the_restore_gate_waits_for_the_last_piece_and_the_draft_copy():
    """As HostKVCache.load_all_layer: the target's load and the draft
    sidecar's are one event, which the load-back gate polls. It is ready only
    when every piece of both has landed."""
    target, draft = transfer(), transfer()
    host, device = pages(2 * PIECE)
    gate = CombinedFutureEvent((target.load(host, device), draft.load(host, device)))
    assert not gate.query()
    target._mgr.land()
    assert not gate.query()  # the target's second piece is in flight
    target._mgr.land()
    assert not gate.query()  # the target landed; the draft's first piece has not
    draft._mgr.land()
    assert not gate.query()
    draft._mgr.land()
    assert gate.query()
    assert len(target._mgr.copies) == len(draft._mgr.copies) == 2


def test_the_default_is_one_copy():
    t = transfer(piece=None)
    host, device = pages(1000)
    assert isinstance(t.load(host, device), RaidenFutureEvent)
    assert [copy[:3] for copy in t._mgr.copies] == [(host, device, [1] * 1000)]
    assert t.load([], []) is NOOP_EVENT
    t._mgr = None
    assert t.load(host, device) is NOOP_EVENT


def test_a_restore_is_counted_with_its_pieces(monkeypatch):
    counters = landing_log.LandingCounters()
    monkeypatch.setattr(landing_log, "COUNTERS", counters)

    def counted():
        return (
            counters.restores,
            counters.pieces,
            counters.restore_pages,
            counters.largest_piece,
        )

    t = transfer()
    t.load(*pages(3 * PIECE + 2))
    assert counted() == (1, 4, 3 * PIECE + 2, PIECE)
    t.load(*pages(PIECE - 1))  # within one piece
    assert counted() == (2, 5, 4 * PIECE + 1, PIECE)
    t.load([], [])  # nothing is issued
    assert counted() == (2, 5, 4 * PIECE + 1, PIECE)
    whole = transfer(piece=None)  # anywhere else: one copy
    whole.load(*pages(1000))
    assert counted() == (3, 6, 4 * PIECE + 1001, 1000)


def test_one_piece_event_is_its_piece():
    issued = []

    def issue(index):
        issued.append(Future())
        return RaidenFutureEvent(issued[-1])

    event = PiecewiseEvent(issue, 1)
    assert len(issued) == 1 and not event.query()
    issued[0].landed = True
    assert event.query() and len(issued) == 1
    assert event.record() is None and event.wait() is None


def test_only_a_decode_behind_a_pipeline_prefill_restores_in_pieces(monkeypatch):
    mib = 1024**2

    def role(mode):
        monkeypatch.setattr(
            copy_bound,
            "get_disagg",
            lambda: SimpleNamespace(disaggregation_mode=mode),
        )

    role("decode")
    assert copy_bound.decode_restore_pages(mib) == 0  # the pipeline mode is off
    with tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(True):
        assert copy_bound.decode_restore_pages(mib) == 256
        assert copy_bound.decode_restore_pages(mib) == copy_bound.copy_pages(mib)
        for mode in ("prefill", "null"):
            role(mode)
            assert copy_bound.decode_restore_pages(mib) == 0
        monkeypatch.undo()  # no server configuration published
        assert copy_bound.decode_restore_pages(mib) == 0
