# SPDX-License-Identifier: Apache-2.0
"""CPU tests: SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK decides SLOT_TABLE_CACHE's
hit / stale with NumPy views of the host req_to_token rows instead of a torch
gather + torch.equal, with decisions identical to the torch check.

Equivalence is shown by lockstep replay: two backends share one host page table
(the same req_to_token tensor), one with the host check off (today's torch
check) and one with it on; every slot mutation the scheduler makes (append,
page added, free, slot reuse with other or identical pages, window slide,
retract / abort with a cleared tail, a remapped page, req-pool index reuse and
reordering, bucket padding, page-table swap, an in-place write on a cached
table) is applied once and both backends then prepare the same forward through
the public entry (slot_metadata.prepare, then init_forward_metadata). Per call
the hit / miss / stale / written decision, which cached object is returned and
the tables' values must match."""

import random

import pytest
import torch
from test_dsv41_slot_table_cache import (  # noqa: F401  (autouse fixture)
    MAX_CONTEXT,
    PAGE,
    ROWS,
    SLOTS,
    Pool,
    _assert_same_metadata,
    _assert_same_tables,
    _backend,
    _c4_flags,
    _fresh,
    _verify_batch,
)

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.compilation import slot_metadata
from sglang_tpu.models.deepseek_v41 import attention_backend as ab

register_tpu_ci(est_time=40, suite="stage-a-test-tpu-unit", chips=1)

# A stale or written entry also counts a miss (its rebuild): check those first.
DECISIONS = ("written", "stale", "hit", "miss", "bypass")


def _flags(host_check: bool):
    return _c4_flags(True, SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK=host_check)


class _Lockstep:
    """An old (torch check) and a new (host check) backend over one pool."""

    def __init__(self, pool: Pool, draft: bool):
        self.pool = pool
        self.old = _backend(pool, draft=draft)
        self.new = _backend(pool, draft=draft)
        # Shared presence-only inputs: the window / ring floors slide in both.
        self.new.request_window = self.old.request_window
        self.new.token_to_kv_pool = self.old.token_to_kv_pool
        self.returned = {"old": [], "new": []}
        self.decisions = []

    def _prepare(self, name, be, host_check, slots, bound):
        before = dict(ab._SLOT_TABLE_CACHE_STATS)
        with _flags(host_check):
            slot_metadata.prepare(
                be, torch.tensor(slots, dtype=torch.int64), kv_len_bound=bound
            )
            tables = be._slot_tables
            be.init_forward_metadata(_verify_batch(self.pool, self._lens, slots))
        after = ab._SLOT_TABLE_CACHE_STATS
        delta = {k: after[k] - before[k] for k in after if after[k] != before[k]}
        # Which earlier call's object came back (None: a new build).
        seen = self.returned[name]
        prior = next((i for i, t in enumerate(seen) if t is tables), None)
        seen.append(tables)
        return delta, prior, tables, be.forward_metadata

    def step(self, seq_lens, slots):
        self._lens = seq_lens
        bound = int(max(seq_lens)) + ROWS
        d_old, p_old, t_old, m_old = self._prepare("old", self.old, False, slots, bound)
        d_new, p_new, t_new, m_new = self._prepare("new", self.new, True, slots, bound)
        host = {
            k: d_new.pop(k) for k in ("host_checked", "host_fallback") if k in d_new
        }
        assert d_old == d_new, (slots, seq_lens, d_old, d_new)
        assert p_old == p_new, (slots, seq_lens, p_old, p_new)
        _assert_same_tables(t_old, t_new)
        _assert_same_metadata(m_old, m_new)
        # A host-check lookup is exactly a lookup that found an entry.
        found = d_old.get("hit", 0) + d_old.get("stale", 0) + d_old.get("written", 0)
        assert sum(host.values()) == found
        decision = next(k for k in DECISIONS if d_old.get(k)) if d_old else "reuse"
        self.decisions.append((decision, host))
        return decision, host


# --------------------------------------------------------------------------
# Scripted mutations: every kind, with the decision the torch check makes.
# --------------------------------------------------------------------------


def _admit(pool: Pool, slot: int, length: int):
    pool.free(slot)
    pool.grow(slot, length + ROWS)


@pytest.mark.parametrize("draft", [False, True])
def test_scripted_mutations_same_decisions(draft):
    pool = Pool(seed=3)
    ls = _Lockstep(pool, draft)
    for s, n in ((3, 1000), (5, 300)):
        _admit(pool, s, n)
    lens = {3: 1000, 5: 300}

    def step(slots=(3, 5)):
        for s in slots:
            if s:
                pool.grow(s, lens[s] + ROWS)
        return ls.step([lens.get(s, 0) for s in slots], list(slots))

    got = []
    got.append(("first", step()))
    got.append(("steady", step()))
    # Append inside the page: same gathered width, same starts.
    lens[3] += 3
    got.append(("append", step()))
    # Append across a page: a new page start inside the gathered columns.
    lens[5] = (lens[5] // PAGE + 1) * PAGE + 1
    got.append(("page_added", step()))
    got.append(("steady2", step()))
    # Window slide / ring floors: presence-only inputs, values move.
    if ls.old.request_window is not None:
        ls.old.request_window.workspace_first_page += 8
    else:
        ls.old.token_to_kv_pool.swa_valid_from += 512
    got.append(("window_slide", step()))
    # Abort + reuse of slot 5 by a new request with other pages.
    pool.free(5)
    pool.r2t[5].zero_()
    lens[5] = 40
    _admit(pool, 5, 40)
    got.append(("abort_reuse_other_pages", step()))
    # Reuse with the identical page starts (ABA): the values repeat, so the torch
    # check hits; a version / epoch counter would have rebuilt here.
    saved = pool.r2t[5].clone()
    pool.r2t[5].zero_()
    got.append(("aba_cleared", step()))
    pool.r2t[5].copy_(saved)
    got.append(("aba_restored", step()))
    # Retract: tail cleared beyond a position inside the gathered columns.
    pool.r2t[3, PAGE * 2 :].zero_()
    lens[3] = PAGE * 2 - 10
    got.append(("retract_tail_cleared", step()))
    # A remapped page start in the middle; then a write off the page starts.
    pool.r2t[3, PAGE] += 7
    got.append(("remap_page_start", step()))
    pool.r2t[3, PAGE + 1] += 7
    got.append(("write_off_page_start", step()))
    # Req-pool index reuse: the same slots reordered, a different slot, padding.
    got.append(("reorder", step((5, 3))))
    _admit(pool, 7, 300)
    lens[7] = 300
    got.append(("other_slot", step((3, 7))))
    got.append(("bucket_pad", step((3, 7, 0, 0))))
    got.append(("back_to_two", step((3, 7))))
    # An in-place write on a cached table (version moved, value equal).
    for be in (ls.old, ls.new):
        be._slot_table_cache[
            next(reversed(be._slot_table_cache))
        ].tables.full_pages.add_(0)
    got.append(("written", step((3, 7))))
    # The page table swapped for an equal copy, then for an int64 copy.
    for dtype in (torch.int32, torch.int64):
        pool.r2t = pool.r2t.to(dtype, copy=True)
        ls.old.req_to_token = ls.new.req_to_token = pool.r2t
        got.append((f"swap_{dtype}", step((3, 7))))

    decisions = {name: d for name, (d, _) in got}
    assert decisions == {
        "first": "miss",
        "steady": "hit",
        "append": "hit",
        "page_added": "stale",  # same key (bound set by slot 3), new page start
        "steady2": "hit",
        "window_slide": "hit",
        "abort_reuse_other_pages": "stale",
        "aba_cleared": "stale",
        "aba_restored": "stale",
        "retract_tail_cleared": "miss",
        "remap_page_start": "stale",
        "write_off_page_start": "hit",
        "reorder": "miss",
        "other_slot": "miss",
        "bucket_pad": "miss",
        "back_to_two": "hit",
        "written": "written",
        "swap_torch.int32": "hit",
        # torch.equal compares values across dtypes: still a hit.
        "swap_torch.int64": "hit",
    }, decisions
    host = {name: h for name, (_, h) in got}
    # The int64 page table no longer matches the cached int32 starts' dtype: the
    # torch check decides it.
    assert host["swap_torch.int64"] == {"host_fallback": 1}
    assert host["swap_torch.int32"] == {"host_checked": 1}
    assert host["first"] == {}


def test_aba_restored_hits_when_values_repeat():
    """Slot freed and handed to a request whose page starts equal the cached
    ones, with no lookup in between: a hit in both (the decision is a value
    comparison, never a write counter)."""
    pool = Pool(seed=4)
    ls = _Lockstep(pool, draft=False)
    _admit(pool, 3, 900)
    assert ls.step([900], [3])[0] == "miss"
    saved = pool.r2t[3].clone()
    pool.free(3)
    pool.r2t[3].zero_()
    pool.r2t[3].copy_(saved)
    assert ls.step([900], [3]) == ("hit", {"host_checked": 1})


# --------------------------------------------------------------------------
# Randomized lockstep.
# --------------------------------------------------------------------------


def _random_replay(seed, draft, steps=160):
    rng = random.Random(seed)
    pool = Pool(seed)
    ls = _Lockstep(pool, draft)
    lens: dict = {}
    free = list(range(1, SLOTS))
    rng.shuffle(free)
    for _ in range(steps):
        op = rng.choice(
            ["append"] * 6
            + ["admit", "finish", "retract", "remap", "remap_off", "slide", "aba"]
            + ["clear_free", "write_cached", "swap"]
        )
        if op == "admit" and free:
            s = free.pop()
            lens[s] = rng.randint(1, 6 * PAGE)
            _admit(pool, s, lens[s])
        elif op == "finish" and len(lens) > 1:
            s = rng.choice(sorted(lens))
            del lens[s]
            pool.free(s)  # stale values stay
            free.append(s)
        elif op == "clear_free" and free:
            pool.r2t[rng.choice(free)].zero_()
        elif op == "retract" and lens:
            s = rng.choice(sorted(lens))
            cut = rng.randint(1, lens[s])
            pool.r2t[s, cut:].zero_()
            pool.owned = {k for k in pool.owned if k[0] != s or k[1] * PAGE < cut}
            lens[s] = max(1, cut - ROWS)
        elif op in ("remap", "remap_off") and lens:
            s = rng.choice(sorted(lens))
            col = rng.randrange(0, lens[s] // PAGE + 1) * PAGE
            if op == "remap_off":
                col += rng.randint(1, PAGE - 1)
            pool.r2t[s, min(col, MAX_CONTEXT - 1)] += rng.choice([1, PAGE])
        elif op == "aba" and lens:
            s = rng.choice(sorted(lens))
            saved = pool.r2t[s].clone()
            pool.r2t[s].zero_()
            pool.r2t[s].copy_(saved)
        elif op == "slide":
            if ls.old.request_window is not None:
                ls.old.request_window.workspace_first_page += 1
            else:
                ls.old.token_to_kv_pool.swa_valid_from += 1
        elif op == "write_cached":
            for be in (ls.old, ls.new):
                cache = getattr(be, "_slot_table_cache", None)
                if cache:
                    next(iter(cache.values())).tables.full_pages.add_(0)
        elif op == "swap":
            pool.r2t = pool.r2t.clone()
            ls.old.req_to_token = ls.new.req_to_token = pool.r2t
        elif lens:  # append
            for s in lens:
                lens[s] += rng.choice([0, 1, 3, 4, 6])
        if not lens:
            continue
        slots = sorted(lens)
        rng.shuffle(slots)
        if rng.random() < 0.2:
            slots += [0] * (len(slots) % 2 + 1)  # bucket padding
        if rng.random() < 0.1 and free:
            slots[0] = free[-1]  # a freed req-pool index (stale row) in the batch
        seq = [lens.get(s, 0) for s in slots]
        for s in slots:
            if s in lens:
                pool.grow(s, lens[s] + ROWS)
        ls.step(seq, slots)
    return ls.decisions


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("draft", [False, True])
def test_randomized_lockstep_same_decisions(seed, draft):
    decisions = _random_replay(seed, draft)
    kinds = {d for d, _ in decisions}
    # The replay exercises hits, misses and stale entries.
    assert {"hit", "miss", "stale"} <= kinds, kinds
    checked = sum(h.get("host_checked", 0) for _, h in decisions)
    assert checked > 0


# --------------------------------------------------------------------------
# Function-level: the host check equals torch.equal of the gather.
# --------------------------------------------------------------------------


def _entry(starts):
    return ab._SlotTableEntry(starts, None, (), ab._starts_rows(starts))


def test_host_starts_equal_matches_torch_equal_randomized():
    rng = random.Random(0)
    for _ in range(400):
        rows, cols = rng.randint(1, 6), rng.choice([PAGE, 4 * PAGE, 9 * PAGE + 17])
        r2t = torch.randint(0, 5, (rows, cols), dtype=torch.int32)
        b = rng.randint(1, 4)
        slots = [rng.randrange(rows) for _ in range(b)]
        gathered = rng.randint(1, cols // PAGE + 2)
        idx = torch.tensor(slots, dtype=torch.int64)
        cached = ab._gather_starts(r2t, idx, gathered).clone()
        if rng.random() < 0.5:
            r2t[rng.randrange(rows), rng.randrange(cols)] += rng.randint(0, 1)
        want = torch.equal(cached, ab._gather_starts(r2t, idx, gathered))
        assert (
            ab._host_starts_equal(r2t, tuple(slots), gathered, _entry(cached)) is want
        )


def test_host_check_falls_back_when_it_cannot_alias():
    r2t = torch.arange(4 * 2 * PAGE, dtype=torch.int32).view(4, 2 * PAGE)
    idx = torch.tensor([1, 2])
    cached = ab._gather_starts(r2t, idx, 2)
    e = _entry(cached)
    assert ab._host_starts_equal(r2t, (1, 2), 2, e) is True
    # Out of range / negative slots: the torch gather's own semantics decide.
    assert ab._host_starts_equal(r2t, (1, 9), 2, e) is None
    assert ab._host_starts_equal(r2t, (-1, 2), 2, e) is None
    # Row count differs from the cached rows.
    assert ab._host_starts_equal(r2t, (1,), 2, e) is None
    # dtype differs; float tables; a tensor NumPy refuses (requires grad).
    assert ab._host_starts_equal(r2t.long(), (1, 2), 2, e) is None
    f = r2t.float()
    assert (
        ab._host_starts_equal(f, (1, 2), 2, _entry(ab._gather_starts(f, idx, 2)))
        is None
    )
    g = f.clone().requires_grad_()
    assert ab._host_starts_equal(g, (1, 2), 2, e) is None
    # No NumPy view of the cached starts.
    assert ab._host_starts_equal(r2t, (1, 2), 2, e._replace(starts_rows=None)) is None


def test_off_is_inert_and_engagement_line(caplog):
    import logging

    pool = Pool(seed=1)
    _admit(pool, 3, 500)
    be = _backend(pool, draft=False)
    with _c4_flags(True):
        for _ in range(3):
            slot_metadata.prepare(be, torch.tensor([3]), kv_len_bound=500 + ROWS)
    s = ab._SLOT_TABLE_CACHE_STATS
    assert s["host_checked"] == s["host_fallback"] == 0 and s["hit"] == 2
    assert all(e.starts_rows is None for e in be._slot_table_cache.values())
    be2 = _backend(pool, draft=False)
    with caplog.at_level(logging.INFO, logger=ab.logger.name), _flags(True):
        for k in s:
            s[k] = 0
        for _ in range(1000):
            slot_metadata.prepare(be2, torch.tensor([3]), kv_len_bound=500 + ROWS)
    assert s["host_checked"] == 999 and s["hit"] == 999
    assert "site=slot_table_host_check used=True checked=999 fallback=0" in caplog.text


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
