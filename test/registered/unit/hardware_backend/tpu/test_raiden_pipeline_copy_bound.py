"""A pipeline transfer lands on a decode in copies of bounded size.

A decode behind a pipeline-parallel prefill names, in its request for a room's
KV, the pages it takes in one transfer (copy_bound.DECODE_COPY_BYTES of its own
pages). Each stage cuts the room's closing transfer into parts of that many,
and the decode takes them one after another, the closing transfer last. The
workers, pools, control messages and fake reshard stores are those of
test_raiden_pool_transfer_pp_tp.py (P: PP2 -> D: TP4). No TPU or tpu-sync.
"""

import importlib.util
import pathlib
import sys
import time

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden import copy_bound, landing_log
from sglang_tpu.disaggregation.raiden import pool_transfer as pl
from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission, slot_host_bytes

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).with_name(file)
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # the harness patches itself by module name
    spec.loader.exec_module(module)
    return module


ppt = _load("raiden_pool_transfer_pp_tp_harness", "test_raiden_pool_transfer_pp_tp.py")
harness, blocks_of, ROOM = ppt.harness, ppt.blocks_of, ppt.ROOM
unit_key = ppt.tp_test.unit_key

CAP = 4  # pages of one transfer in these worlds


def bounded_world(monkeypatch, *, ring=False, cap=CAP):
    """A world whose decode takes ``cap`` pages in one transfer, with every
    coordinated full-attention transfer recorded as (req_id, pages)."""
    w = ppt.make_world(False, ring)
    page_bytes = slot_host_bytes(w.decodes[0].tensors, 1)
    monkeypatch.setattr(copy_bound, "DECODE_COPY_BYTES", cap * page_bytes)
    assert all(d._copy_pages() == cap for d in w.decodes)
    w.calls = []
    coordinate = w.kv.coordinate

    def recorded(**kw):
        if not kw["req_id"].startswith("ring:"):
            w.calls.append((kw["req_id"], max(kw["dst_block_counts"])))
        return coordinate(**kw)

    w.kv.coordinate = recorded

    # As tpu-sync, a stage cancels its own unit's registration of a request;
    # the store's cancel drops every stage's at the first call, and the second
    # stage would then read its own as claimed.
    def cancel_own(store, unit):
        key = unit_key(unit)
        return lambda req_id, uuid: (
            store.registered.get(req_id, {}).pop(key, None) is not None
        )

    for s in w.stages:
        s.client.cancel_request_blocks_if_unclaimed = cancel_own(w.kv, s.unit)
        s.side.client.cancel_request_blocks_if_unclaimed = cancel_own(
            w.state, s.side.unit
        )
    return w


def ask(w, dst_pages, *, prefix_pages=0, ring_page=None):
    page = w.stages[0].manager.kv_args.page_size
    for d in w.decodes:
        d.register_decode(
            ROOM,
            list(dst_pages),
            [3],
            None,
            w.infos,
            ring_page=ring_page,
            prefix_len=prefix_pages * page,
        )
    w.pump()


def close(w, src_pages):
    for s in w.stages:
        with s.manager._state_lock:
            s.manager._prefill.send_blocks[ROOM] = list(src_pages)
            s.manager._prefill.send_state_rows[ROOM] = [2]
        assert s.finalize_send(ROOM, None)
    w.pump()


def step(w):
    """One scheduler pass of every worker: start what may start, then settle."""
    for d in w.decodes:
        d.maybe_start_pull(ROOM)
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    w.pump()


def run(w, rounds=12):
    for _ in range(rounds):
        step(w)


def part_ids(count):
    return [pl.part_req_id(ROOM, index) for index in range(count)] + [str(ROOM)]


def assert_landed(w, moved):
    """Every decode rank holds exactly the pages ``moved`` (source page,
    destination page) of every stage's pools, and of a last-page pool only the
    last pair."""
    for stage, s in enumerate(w.stages):
        for tag in (pool["tag"] for pool in s.pools):
            src = w.kv.units[("pkv", stage)][0][tag]
            for d in w.decodes:
                pool = next(p for p in d.pools if p["tag"] == tag)
                landed = d.tensors[d.pools.index(pool)]
                share = int(landed.shape[1])
                role = d.manager.attn_tp_rank % pool.get("shards", 1)
                pairs = moved[-1:] if pl.is_last_page_pool(tag) else moved
                expected = torch.zeros_like(landed)
                for src_page, dst_page in pairs:
                    expected[dst_page] = src[
                        src_page, role * share : (role + 1) * share
                    ]
                assert torch.equal(blocks_of(landed), blocks_of(expected)), (
                    tag,
                    d.rank,
                )


@pytest.mark.parametrize("prefix_pages", [0, 2], ids=["no-prefix", "decode-prefix"])
@pytest.mark.parametrize("pages", [CAP - 1, CAP, CAP + 1, 3 * CAP + 2])
@pytest.mark.parametrize("decode_asks_first", [True, False])
def test_parts_cover_every_page_once_in_order(
    monkeypatch, pages, prefix_pages, decode_asks_first
):
    """A request of ``pages`` pages past the decode's prefix moves as parts of
    CAP pages and a closing transfer of the rest, which is never empty: every
    page moves once, in order, in a transfer of at most CAP pages, and lands
    where the decode put it. A stage may close before the decode's request
    reaches it; it then cuts once it hears what the decode takes."""
    w = bounded_world(monkeypatch)
    src_pages = list(range(1, 1 + prefix_pages + pages))
    dst_pages = list(range(31, 31 - pages, -1))
    if decode_asks_first:
        ask(w, dst_pages, prefix_pages=prefix_pages)
        close(w, src_pages)
    else:
        close(w, src_pages)
        ask(w, dst_pages, prefix_pages=prefix_pages)
    sent = src_pages[prefix_pages:]
    count = (pages - 1) // CAP  # parts; the closing transfer keeps 1..CAP pages
    for s in w.stages:
        parts = s.early.get(ROOM, {}).get("parts", [])
        assert [(p["start"], p["full"]) for p in parts] == [
            (i * CAP, sent[i * CAP : (i + 1) * CAP]) for i in range(count)
        ]
        closing = s.sent[ROOM]
        assert (closing["start"], closing["full"]) == (count * CAP, sent[count * CAP :])
        assert 1 <= len(closing["full"]) <= CAP and closing["parts"] == count
        assert [page for p in parts for page in p["full"]] + closing["full"] == sent
    run(w)
    assert [req_id for req_id, _ in w.calls] == part_ids(count)
    assert [n for _, n in w.calls] == [CAP] * count + [pages - count * CAP]
    assert_landed(w, list(zip(sent, dst_pages)))
    for d in w.decodes:
        assert str(ROOM) in d.manager._completed_recv and not d.active(ROOM)
        assert len(d.admission) == 0 and d.admission.waiting is None
    for s in w.stages:
        assert str(ROOM) in s.manager._completed_send and not s.active(ROOM)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


def test_only_the_closing_transfer_carries_the_ring_and_state_halves(monkeypatch):
    """The raw rows' ring page and the state rows move once, with the closing
    transfer; the parts cut from it register full-attention pages only."""
    w = bounded_world(monkeypatch, ring=True)
    pages, ring_page = 2 * CAP + 1, 5
    src_pages, dst_pages = list(range(1, 1 + pages)), list(range(31, 31 - pages, -1))
    ask(w, dst_pages, ring_page=ring_page)
    close(w, src_pages)
    run(w)
    assert {r for r in w.kv.registered if r.startswith("ring:")} == {f"ring:{ROOM}"}
    assert w.state.registered and all(".p" not in r for r in w.state.registered)
    assert all(".p" not in r for r in w.ringkv.registered)
    for index in range(2):
        for unit, (_, spans) in w.kv.registered[pl.part_req_id(ROOM, index)].items():
            assert not any(pl.is_last_page_pool(entry.tag) for entry in spans), unit
    assert ppt.ring_pages_hold(w, src_pages[-1], ring_page)
    for d in w.decodes:
        assert str(ROOM) in d.manager._completed_recv and not d.active(ROOM)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


def test_a_room_keeps_one_transfer_in_flight(monkeypatch):
    """With staging for four transfers the decode still starts one piece of
    the room at a time: the next part when the one before it landed, and the
    closing transfer last. Polling again without a landing starts nothing."""
    w = bounded_world(monkeypatch)
    pages = 3 * CAP + 2
    ask(w, list(range(31, 31 - pages, -1)))
    close(w, list(range(1, 1 + pages)))
    expected = part_ids(3)
    for started in range(1, len(expected) + 1):
        for _ in range(2):  # a second pass before the landing is reported
            for d in w.decodes:
                d.maybe_start_pull(ROOM)
            assert [req_id for req_id, _ in w.calls] == expected[:started]
            for d in w.decodes:
                assert len(d.admission) == 1  # one staging slot, of four
        for t in (*w.stages, *w.decodes):
            harness.poll(t)
        w.pump()
    for d in w.decodes:
        assert str(ROOM) in d.manager._completed_recv
        assert len(d.admission) == 0 and d.admission.waiting is None


def test_fewer_slots_than_parts_still_progresses(monkeypatch):
    """Staging for one transfer, taken by another room at first: the room's
    first part waits in line, then every piece moves and gives its slot back."""
    w = bounded_world(monkeypatch)
    for d in w.decodes:
        d.admission = StagingAdmission(d.max_blocks, 1)
        assert d.admission.admit("other", d.max_blocks)
    pages = 3 * CAP + 2
    src_pages, dst_pages = list(range(1, 1 + pages)), list(range(31, 31 - pages, -1))
    ask(w, dst_pages)
    close(w, src_pages)
    run(w, rounds=3)
    assert w.calls == []
    for d in w.decodes:
        assert d.admission.waiting == (ROOM, "p", 0)
        d.admission.release("other")
    run(w)
    assert [req_id for req_id, _ in w.calls] == part_ids(3)
    assert_landed(w, list(zip(src_pages, dst_pages)))
    for d in w.decodes:
        assert str(ROOM) in d.manager._completed_recv
        assert len(d.admission) == 0 and d.admission.waiting is None
        assert d.admission.admit("next", d.max_blocks)


def test_a_failed_part_fails_the_room_and_frees_its_staging(monkeypatch):
    """Part 1 is claimed and fails natively: the room fails, part 2 and the
    closing transfer never start, every staging reservation is given back, and
    the stages cancel the part the decode never claimed and close the room's
    last registration."""
    w = bounded_world(monkeypatch)
    pages = 3 * CAP + 2
    ask(w, list(range(31, 31 - pages, -1)))
    close(w, list(range(1, 1 + pages)))
    w.kv.fail.add(pl.part_req_id(ROOM, 1))
    for _ in range(6):
        # As the receiver does: a failed room starts no further transfer.
        for d in w.decodes:
            if str(ROOM) not in d.manager._failed:
                d.maybe_start_pull(ROOM)
        for t in (*w.stages, *w.decodes):
            harness.poll(t)
        w.pump()
    assert [req_id for req_id, _ in w.calls] == part_ids(3)[:2]
    for d in w.decodes:
        assert str(ROOM) in d.manager._failed
        assert str(ROOM) not in d.manager._completed_recv
        assert len(d.admission) == 0 and d.admission.waiting is None
    for s in w.stages:
        assert ROOM in s.failed and not s.active(ROOM)
    # A decode holds the pages of a failed room while a push of a transfer it
    # claimed could still land in them: one native deadline, as before.
    late = time.monotonic() + w.decodes[0].manager._timeout_s + 1
    monkeypatch.setattr(pl.time, "monotonic", lambda: late)
    for d in w.decodes:
        harness.poll(d)
        assert not d.active(ROOM)
    assert not w.kv.registered[pl.part_req_id(ROOM, 2)]  # cancelled
    for s in w.stages:
        assert (str(ROOM), s.unit.data_replica_idx) in w.kv.completed


def test_an_abort_between_parts_frees_the_staging(monkeypatch):
    """The decode aborts the room while its first part is in flight: the part
    settles, no later piece starts, clearing the room gives back its staging,
    and the stages cancel what was never claimed."""
    w = bounded_world(monkeypatch)
    pages = 3 * CAP + 2
    ask(w, list(range(31, 31 - pages, -1)))
    close(w, list(range(1, 1 + pages)))
    for d in w.decodes:
        d.maybe_start_pull(ROOM)
    assert [req_id for req_id, _ in w.calls] == part_ids(3)[:1]
    for t in (*w.stages, *w.decodes):
        t.manager._aborted[ROOM] = time.time()
    for d in w.decodes:
        assert d.maybe_start_pull(ROOM) is False
        assert d.active(ROOM)  # the part in flight may still land in its pages
        d.clear(ROOM)
        assert ROOM in d.receives
    for _ in range(3):
        for t in (*w.stages, *w.decodes):
            harness.poll(t)
        w.pump()
    assert [req_id for req_id, _ in w.calls] == part_ids(3)[:1]
    for d in w.decodes:
        assert ROOM not in d.receives  # settled, so the clear went through
        assert len(d.admission) == 0 and d.admission.waiting is None
    for s in w.stages:
        assert not s.active(ROOM)


def test_a_landing_restarts_the_room_s_clocks(monkeypatch):
    """The decode claims a room's pieces one after another, so each has the
    native deadline from the landing before it: on the stages, whose unclaimed
    parts and closing transfer would otherwise expire together, and on the
    decode, where a rank above zero fails a room past its deadline."""
    w = bounded_world(monkeypatch)
    pages = 3 * CAP + 2
    ask(w, list(range(31, 31 - pages, -1)))
    close(w, list(range(1, 1 + pages)))
    timeout = w.stages[0].manager._timeout_s
    for s in w.stages:
        for part in s.early[ROOM]["parts"]:
            part["expires"] = time.monotonic() + 1
        s.sent[ROOM]["expires"] = time.monotonic() + 1
    for d in w.decodes:
        d.receives[ROOM].deadline = time.monotonic() + 1
    step(w)  # part 0 lands
    soon = time.monotonic() + timeout / 2
    for s in w.stages:
        parts = s.early[ROOM]["parts"]
        assert parts[0]["done"] and not parts[1]["done"]
        assert all(part["expires"] > soon for part in parts[1:])
        assert s.sent[ROOM]["expires"] > soon
    for d in w.decodes:
        assert d.receives[ROOM].deadline > soon
    # Past the old clocks, the room still completes.
    late = time.monotonic() + 2
    monkeypatch.setattr(pl.time, "monotonic", lambda: late)
    run(w)
    for d in w.decodes:
        assert str(ROOM) in d.manager._completed_recv
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


def test_the_decode_names_what_it_takes_in_one_transfer():
    """By default: DECODE_COPY_BYTES of the rank's own full-attention pages.
    These small pages never reach it, so nothing is cut."""
    w = ppt.make_world(False, False)
    page_bytes = slot_host_bytes(w.decodes[0].tensors, 1)
    named = copy_bound.DECODE_COPY_BYTES // page_bytes
    assert named > ppt.PAGES
    src_pages, dst_pages = list(range(1, 21)), list(range(31, 11, -1))
    ppt.request(w, src_pages, dst_pages)
    for s in w.stages:
        assert {m["max_transfer_pages"] for m in s.replies[ROOM].values()} == {named}
        assert ROOM not in s.early and s.sent[ROOM]["full"] == src_pages


def test_a_striped_decode_counts_the_pages_that_land_on_one_rank(monkeypatch):
    """With whole pages striped across the decode's ranks, one prefill page in
    TP lands on a rank: a copy of two of the rank's pages is a transfer of
    2 * TP prefill pages, cut on a stripe boundary."""
    w = ppt._make_dcp_sharded_world(ring=True)
    d = w.decodes[0]
    assert d._page_stripes() and all(p.get("stripes", 1) == ppt.TP for p in d.pools)
    rank_page = slot_host_bytes(d.tensors, 1)
    monkeypatch.setattr(copy_bound, "DECODE_COPY_BYTES", 2 * rank_page)
    assert all(t._copy_pages() == 2 * ppt.TP for t in w.decodes)
    blocks = []
    coordinate = w.kv.coordinate

    def recorded(**kw):
        if not kw["req_id"].startswith("ring:"):
            blocks.append((kw["req_id"], max(kw["dst_block_counts"])))
        return coordinate(**kw)

    w.kv.coordinate = recorded
    src_pages, dst_stripes = list(range(1, 11)), [15, 16, 17]
    ppt.request(w, src_pages, dst_stripes, ring_page=5)
    run(w, rounds=4)
    for s in w.stages:
        assert [p["full"] for p in s.early[ROOM]["parts"]] == [src_pages[:8]]
        assert s.sent[ROOM]["full"] == src_pages[8:]
    # Per transfer, on each rank: two of its pages, then the last one.
    assert blocks == [(pl.part_req_id(ROOM, 0), 2), (str(ROOM), 1)]
    assert all(str(ROOM) in t.manager._completed_recv for t in w.decodes)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


@pytest.fixture
def counters(monkeypatch):
    fresh = landing_log.LandingCounters()
    monkeypatch.setattr(landing_log, "COUNTERS", fresh)
    return fresh


def lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == landing_log.__name__]


def test_a_cut_room_counts_each_transfer_and_an_uncut_room_one(
    monkeypatch, counters, caplog
):
    """Rank 0 of the decode counts what landed and rank 0 of the first stage
    what it cut; each writes its line when one is due."""
    caplog.set_level("INFO", logger=landing_log.__name__)
    w = bounded_world(monkeypatch)
    pages = 3 * CAP + 2
    ask(w, list(range(31, 31 - pages, -1)))
    close(w, list(range(1, 1 + pages)))
    run(w)
    assert (counters.rooms, counters.multi) == (1, 1)
    assert (counters.transfers, counters.pages) == (3 + 1, pages)
    assert counters.largest == CAP
    assert (counters.closings, counters.cut, counters.parts) == (1, 1, 3)

    w = bounded_world(monkeypatch)  # a second room, short enough for one transfer
    ask(w, list(range(31, 31 - CAP, -1)))
    close(w, list(range(1, 1 + CAP)))
    run(w)
    assert (counters.rooms, counters.multi) == (2, 1)
    assert (counters.transfers, counters.pages) == (4 + 1, pages + CAP)
    assert counters.largest == CAP
    assert (counters.closings, counters.cut, counters.parts) == (2, 1, 3)
    assert lines(caplog) == []  # no line is due yet

    late = time.monotonic() + landing_log._INTERVAL_S + 1
    monkeypatch.setattr(landing_log.time, "monotonic", lambda: late)
    for d in w.decodes:
        harness.poll(d)
    assert lines(caplog) == [
        (
            "[raiden-landing] rooms=2 transfers=5 pages=18 largest=4 multi=1 | "
            "restores=0 pieces=0 pages=0 largest=0"
        )
    ]
    late += landing_log._INTERVAL_S + 1
    for s in w.stages:
        harness.poll(s)
    assert lines(caplog)[1:] == ["[raiden-cut] closings=2 cut=1 parts=3"]
    late += landing_log._INTERVAL_S + 1
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    assert len(lines(caplog)) == 2  # nothing landed since


def test_the_landing_line_is_written_once_an_interval_with_the_counts_since(
    monkeypatch, caplog
):
    caplog.set_level("INFO", logger=landing_log.__name__)
    now = [1000.0]
    monkeypatch.setattr(landing_log.time, "monotonic", lambda: now[0])
    counters = landing_log.LandingCounters()
    counters.transfer(7)
    counters.room(1)
    counters.log(producer=False)
    assert lines(caplog) == []  # not due
    now[0] += landing_log._INTERVAL_S
    counters.log(producer=True)
    assert lines(caplog) == []  # nothing to say for a prefill
    counters.log(producer=False)
    counters.restore(10, 4)
    counters.restore(3, 3)
    counters.log(producer=False)  # the line of this interval is written
    assert lines(caplog) == [
        (
            "[raiden-landing] rooms=1 transfers=1 pages=7 largest=7 multi=0 | "
            "restores=0 pieces=0 pages=0 largest=0"
        )
    ]
    now[0] += landing_log._INTERVAL_S
    counters.log(producer=False)
    assert lines(caplog)[1:] == [
        (
            "[raiden-landing] rooms=0 transfers=0 pages=0 largest=0 multi=0 | "
            "restores=2 pieces=4 pages=13 largest=4"
        )
    ]
    now[0] += 10 * landing_log._INTERVAL_S
    counters.log(producer=False)
    assert len(lines(caplog)) == 2


def test_copy_size_is_a_tunable(monkeypatch):
    """SGLANG_RAIDEN_DECODE_COPY_MIB sets the bytes of one copy when the engine
    starts; unset, a copy is 256 MiB."""
    import importlib

    from sglang_tpu.envs import envs

    mib = 1024**2
    assert envs.SGLANG_RAIDEN_DECODE_COPY_MIB.get() == 256
    try:
        with envs.SGLANG_RAIDEN_DECODE_COPY_MIB.override(64):
            importlib.reload(copy_bound)
            assert copy_bound.DECODE_COPY_BYTES == 64 * mib
            assert copy_bound.copy_pages(mib) == 64
        with envs.SGLANG_RAIDEN_DECODE_COPY_MIB.override(0):
            importlib.reload(copy_bound)
            assert copy_bound.DECODE_COPY_BYTES == mib  # never less than 1 MiB
    finally:
        importlib.reload(copy_bound)
    assert copy_bound.DECODE_COPY_BYTES == 256 * mib


def test_copy_pages():
    mib = 1024**2
    assert copy_bound.DECODE_COPY_BYTES == 256 * mib
    assert copy_bound.copy_pages(mib) == 256
    assert copy_bound.copy_pages(3 * mib) == 85
    assert copy_bound.copy_pages(1024 * mib) == 1  # a page larger than a copy
    assert copy_bound.copy_pages(0) == copy_bound.DECODE_COPY_BYTES


def consumer(**fields):
    return {
        "attn_tp_size": 8,
        "attn_tp_rank": 0,
        "page_shards": {},
        "prefix_len": 0,
    } | fields


def test_the_page_cap_keeps_the_copy_plan_limit_and_whole_stripes(monkeypatch):
    """The cap is the smallest of what the consumers name, the producer's own
    limit and tpu-sync's 2**20 copies (pages x pools x consumer ranks), rounded
    down to whole page stripes; nothing is cut before a consumer is heard."""
    stage = ppt.make_world(False, False).stages[0]
    assert stage._transfer_page_cap(ROOM) == 0  # no consumer yet
    stage.max_transfer_pages = 7
    assert stage._transfer_page_cap(ROOM) == 0  # nor on the producer's own limit
    stage.max_transfer_pages = 0

    def cap(**fields):
        stage.replies[ROOM] = {
            f"tcp://d{rank}:1": consumer(attn_tp_rank=rank, **fields)
            for rank in range(2)
        }
        return stage._transfer_page_cap(ROOM)

    # 16 pools x 8 ranks = 128 copies a page: 8192 pages fit one copy plan.
    assert cap(pool_count=16) == 8192  # a consumer that names nothing
    assert cap(pool_count=16, max_transfer_pages=256) == 256
    assert cap(pool_count=16, max_transfer_pages=9000) == 8192
    monkeypatch.setattr(pl, "_TPU_SYNC_MAX_TRANSFER_COPIES", 100 * 128)
    assert cap(pool_count=16, max_transfer_pages=256) == 100
    monkeypatch.undo()
    stage.max_transfer_pages = 50
    assert cap(pool_count=16, max_transfer_pages=256) == 50
    stage.max_transfer_pages = 0
    stripes = {"latent": 4}
    assert cap(pool_count=16, max_transfer_pages=10, page_stripes=stripes) == 8
    assert cap(pool_count=16, max_transfer_pages=3, page_stripes=stripes) == 4
    assert cap(pool_count=16, max_transfer_pages=256, page_stripes=stripes) == 256

    stage.replies[ROOM] = {
        "tcp://d0:1": consumer(pool_count=16, max_transfer_pages=256),
        "tcp://d1:1": consumer(pool_count=16, max_transfer_pages=128),
    }
    with pytest.raises(ValueError, match="disagree on the pages of one transfer"):
        stage._transfer_page_cap(ROOM)
