# SPDX-License-Identifier: Apache-2.0
"""CPU tests: SGLANG_TPU_DSV41_SLOT_TABLE_CACHE reuses a DSV4.1 backend's prebuilt
slot tables (host + upload) across spec steps while every value they are built
from repeats, and skips torch.unique for distinct host slots. Everything runs
through the public entries the spec worker uses (slot_metadata.prepare, then the
backend's init_forward_metadata) and is compared with the env off: bitwise
fields, the same in-forward aliasing, the same device-op stream minus uploads."""

import collections
import contextlib
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.compilation import host_input_mirror, slot_metadata
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import attention_backend as ab

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

SLOTS = 12
MAX_CONTEXT = 1 << 16  # 256 page columns
PAGE = ab.FULL_PAGE_TOKENS
ROWS = 6


class FB(SimpleNamespace):
    """A ForwardBatch stand-in; like the dataclass, weak-referenceable."""


def _env(name, value):
    return patch.object(tpu_envs, name, SimpleNamespace(get=lambda v=value: v))


def _c4_flags(cache: bool, **extra):
    """The c4 recipe's flags on this path, plus the cache under test."""
    values = dict(
        SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA=True,
        SGLANG_TPU_SPEC_DEVICE_ROWS=True,
        SGLANG_TPU_DSV41_PACKED_METADATA=True,
        SGLANG_TPU_DSV41_PACKED_ROW_UPLOAD=True,
        SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE=True,
        SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES=True,
        SGLANG_TPU_DSV41_VERIFY_SWA_RING=True,
        SGLANG_TPU_DSV41_DEVICE_RING_TABLE=True,
        SGLANG_TPU_DSV41_SLOT_TABLE_CACHE=cache,
    )
    values.update(extra)
    stack = contextlib.ExitStack()
    for k, v in values.items():
        stack.enter_context(_env(k, v))
    return stack


@pytest.fixture(autouse=True)
def _fresh():
    host_input_mirror.clear()
    ab._ROW_LAYOUTS.clear()
    for k in ab._SLOT_TABLE_CACHE_STATS:
        ab._SLOT_TABLE_CACHE_STATS[k] = 0
    yield
    host_input_mirror.clear()
    ab._ROW_LAYOUTS.clear()


class Pool:
    """A host req_to_token with page allocation; freed slots keep stale values."""

    def __init__(self, seed=0):
        self.r2t = torch.zeros(SLOTS, MAX_CONTEXT, dtype=torch.int32)
        self.next_page = 1
        self.rng = random.Random(seed)
        self.owned = set()

    def grow(self, slot: int, length: int) -> None:
        """Map every page holding tokens below ``length`` (+ one page) to a page."""
        for p in range(min(MAX_CONTEXT // PAGE, length // PAGE + 2)):
            if (slot, p) in self.owned:
                continue
            self.owned.add((slot, p))
            start = self.next_page * PAGE
            self.next_page += 1 + self.rng.randrange(3)
            self.r2t[slot, p * PAGE : (p + 1) * PAGE] = torch.arange(
                start, start + PAGE, dtype=torch.int32
            )

    def free(self, slot: int) -> None:
        # Stale values stay in the row (the next owner overwrites as it grows).
        self.owned = {k for k in self.owned if k[0] != slot}


def _backend(pool: Pool, *, draft: bool, device="cpu"):
    be = object.__new__(ab.DSV41TPUAttnBackend)
    be.device = torch.device(device)
    be.req_to_token = pool.r2t
    be.token_to_kv_pool = SimpleNamespace(
        full_to_swa_index_mapping=None,
        swa_valid_from=torch.zeros(SLOTS, dtype=torch.int64) if draft else None,
    )
    be.request_window = (
        None
        if draft
        else SimpleNamespace(workspace_first_page=4 + 4 * SLOTS, workspace_pages=64)
    )
    be.max_context_len = MAX_CONTEXT
    be.low_ratios = () if draft else ab.LOW_RATIOS
    be._slot_tables = None
    be._idle_metadata_inputs = {}
    be.forward_metadata = None
    be.decoder_replay = False
    be.decoder_low_ratios = ()
    return be


def _verify_batch(pool: Pool, seq_lens, slots, device="cpu"):
    seq = torch.tensor(seq_lens, dtype=torch.int64)
    positions = (seq[:, None] + torch.arange(ROWS)).reshape(-1)
    loc = torch.stack(
        [
            pool.r2t[s, int(L) : int(L) + ROWS].to(torch.int64)
            if s
            else torch.zeros(ROWS, dtype=torch.int64)
            for s, L in zip(slots, seq)
        ]
    ).reshape(-1)
    return FB(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=len(slots),
        positions=positions.to(device=device, dtype=torch.int32),
        out_cache_loc=loc.to(device=device, dtype=torch.int32),
        seq_lens_cpu=seq + ROWS,
        extend_seq_lens=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens_cpu=None,
        req_pool_indices=torch.tensor(slots, dtype=torch.int64, device=device),
        req_pool_indices_cpu=torch.tensor(slots, dtype=torch.int64),
        encoder_swa_row_floor=None,
        spec_info=SimpleNamespace(draft_token_num=ROWS),
    )


def _step(be, pool, seq_lens, slots, device="cpu"):
    """One spec forward as the worker runs it: prepare, then the metadata build."""
    bound = int(torch.tensor(seq_lens).max()) + ROWS
    slot_metadata.prepare(
        be, torch.tensor(slots, dtype=torch.int64), kv_len_bound=bound
    )
    tables = be._slot_tables
    be.init_forward_metadata(_verify_batch(pool, seq_lens, slots, device))
    return tables, be.forward_metadata


def _leaves(meta):
    out = {}
    for name in ab._METADATA_INPUT_FIELDS:
        v = getattr(meta, name)
        if isinstance(v, torch.Tensor):
            out[name] = v
        elif isinstance(v, dict):
            for r, lm in v.items():
                for f, t in zip(lm._fields, lm):
                    out[f"{name}.{r}.{f}"] = t
        elif v is not None and hasattr(v, "_fields"):
            for f, t in zip(v._fields, v):
                out[f"{name}.{f}"] = t
    return out


def _table_leaves(tables):
    out = {
        "req_pool_indices": tables.req_pool_indices,
        "full_pages": tables.full_pages,
        "full_pages_device": tables.full_pages_device,
    }
    if tables.swa_pages is not None:
        out["swa_pages"] = tables.swa_pages
    for r, t in tables.index_pages.items():
        out[f"index_pages.{r}"] = t
    return out


def _form(t):
    base = t._base
    return (
        t.dtype,
        tuple(t.shape),
        t.stride(),
        t.storage_offset(),
        t.device.type,
        None if base is None else (tuple(base.shape), base.dtype),
    )


def _alias_pattern(leaves):
    """Which leaves share storage with which (by name), within one forward."""
    names = sorted(leaves)
    ptr = {n: _storage_id(leaves[n]) for n in names}
    return {(a, b) for a in names for b in names if a < b and ptr[a] == ptr[b]}


def _assert_same_tables(a, b, values=True):
    la, lb = _table_leaves(a), _table_leaves(b)
    assert la.keys() == lb.keys()
    assert a.bound_tokens == b.bound_tokens
    for k in la:
        assert _form(la[k]) == _form(lb[k]), k
        if values:
            assert torch.equal(la[k], lb[k]), k
    assert _alias_pattern(la) == _alias_pattern(lb)


def _assert_same_metadata(a, b, values=True):
    la, lb = _leaves(a), _leaves(b)
    assert la.keys() == lb.keys()
    for k in la:
        assert _form(la[k]) == _form(lb[k]), k
        if values:
            assert torch.equal(la[k], lb[k]), k
    assert _alias_pattern(la) == _alias_pattern(lb)


# --------------------------------------------------------------------------
# Transitions: off vs on, bitwise, through the public entry
# --------------------------------------------------------------------------


def _scenario(name):
    """[(event, seq_lens, slots)] for a named transition, plus the pool edits."""
    steady = [([1000, 300], [3, 5])] * 3
    if name == "steady":
        return steady + [([1003, 303], [3, 5])] * 3
    if name == "composition":
        return steady + [([1003, 303, 50], [3, 5, 7]), ([1006, 306, 53], [3, 5, 7])]
    if name == "finish":
        return steady + [([1003], [3]), ([1006], [3])]
    if name == "abort_reuse":
        # Slot 5 aborted, then handed to a new request: same slot, other pages.
        return steady + [("free", 5), ([1003, 20], [3, 5]), ([1006, 23], [3, 5])]
    if name == "page_added":
        # Lengths cross a page: the gathered width moves and a page is allocated.
        return [([PAGE * 3 - 10, 300], [3, 5])] * 2 + [
            ([PAGE * 3 + 2, 303], [3, 5])
        ] * 2
    if name == "bucket_change":
        return (
            [([700], [3])] * 2
            + [([703, 0], [3, 0])] * 2
            + [([706, 0, 0, 0], [3, 0, 0, 0])] * 2
            + [([709], [3])]
        )
    if name == "extend_between":
        return steady + ["extend"] + steady
    if name == "idle_between":
        return steady + ["idle"] + steady
    raise KeyError(name)


SCENARIOS = [
    "steady",
    "composition",
    "finish",
    "abort_reuse",
    "page_added",
    "bucket_change",
    "extend_between",
    "idle_between",
]


def _extend_batch(pool, slot, prefix, n):
    positions = torch.arange(prefix, prefix + n, dtype=torch.int64)
    return FB(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        positions=positions,
        out_cache_loc=pool.r2t[slot, prefix : prefix + n].clone(),
        extend_seq_lens=torch.tensor([n], dtype=torch.int32),
        extend_seq_lens_cpu=[n],
        extend_prefix_lens_cpu=[prefix],
        req_pool_indices=torch.tensor([slot], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([slot], dtype=torch.int64),
        encoder_swa_row_floor=None,
        spec_info=None,
        seq_lens_cpu=torch.tensor([prefix + n]),
    )


def _run(events, *, cache: bool, draft: bool, device="cpu", seed=0):
    """Replay ``events`` on a fresh pool and backend; per step (tables, metadata)."""
    ab._ROW_LAYOUTS.clear()  # module-wide: each run starts cold
    pool = Pool(seed)
    be = _backend(pool, draft=draft, device=device)
    out = []
    with _c4_flags(cache):
        for ev in events:
            if ev == "extend":
                pool.grow(9, 64)
                be.init_forward_metadata(_extend_batch(pool, 9, 0, 64))
                out.append(("extend", None, be.forward_metadata))
                continue
            if ev == "idle":
                with patch.object(ab, "in_idle_step", return_value=True):
                    slot_metadata.prepare(
                        be, torch.zeros(1, dtype=torch.int64), kv_len_bound=ROWS
                    )
                    assert be._slot_tables is None
                    idle = _verify_batch(pool, [0], [0], device)
                    # An idle rank's rows are host-mirrored: the host build.
                    for name in ("positions", "out_cache_loc"):
                        t = getattr(idle, name)
                        host_input_mirror.record_upload(idle, name, t.clone(), t)
                    be.init_forward_metadata(idle)
                out.append(("idle", None, be.forward_metadata))
                continue
            if ev[0] == "free":
                pool.free(ev[1])
                continue
            seq_lens, slots = ev
            for s, L in zip(slots, seq_lens):
                if s:
                    pool.grow(s, L + ROWS)
            tables, meta = _step(be, pool, seq_lens, slots, device)
            out.append(("verify", tables, meta))
    return out


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
@pytest.mark.parametrize("name", SCENARIOS)
def test_transition_bitwise_off_vs_on(name, draft):
    events = _scenario(name)
    off = _run(events, cache=False, draft=draft)
    on = _run(events, cache=True, draft=draft)
    assert [k for k, _, _ in off] == [k for k, _, _ in on]
    for (kind, t_off, m_off), (_, t_on, m_on) in zip(off, on):
        if kind == "verify":
            _assert_same_tables(t_off, t_on)
        _assert_same_metadata(m_off, m_on)


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
@pytest.mark.parametrize(
    "name, hits, misses, stale",
    [
        ("steady", 5, 1, 0),  # lengths move inside the gathered pages
        ("composition", 3, 2, 0),
        ("finish", 3, 2, 0),
        ("abort_reuse", 3, 2, 1),  # same key, the new owner's pages: value check
        ("page_added", 2, 2, 0),  # the gathered width grows with a new page
        ("bucket_change", 4, 3, 0),  # back to bs 1: still cached
        ("extend_between", 5, 1, 0),
        ("idle_between", 5, 1, 0),
    ],
)
def test_transition_hit_miss_counts(name, draft, hits, misses, stale):
    _run(_scenario(name), cache=True, draft=draft)
    s = ab._SLOT_TABLE_CACHE_STATS
    assert (s["hit"], s["miss"], s["stale"]) == (hits, misses, stale), dict(s)
    assert s["written"] == 0 and s["bypass"] == 0


def test_page_added_rebuilds_on_the_value_check():
    """Same slots and widths, a new page mapped in a gathered column: the value
    check (not the key) catches it."""
    pool = Pool()
    be = _backend(pool, draft=False)
    with _c4_flags(True):
        pool.grow(3, 300)
        t1, _ = _step(be, pool, [300], [3])
        t2, _ = _step(be, pool, [300], [3])
        assert t2 is t1
        # The slack column gets its page (same key: gathered is bound-derived).
        gathered = ab._slot_table_columns(MAX_CONTEXT, 300 + ROWS)[1]
        col = (gathered - 1) * PAGE
        pool.r2t[3, col] = 77 * PAGE
        t3, _ = _step(be, pool, [300], [3])
    assert t3 is not t1
    assert ab._SLOT_TABLE_CACHE_STATS["stale"] == 1
    assert int(t3.full_pages[0, gathered - 1]) == 77


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
def test_randomized_differential(seed, draft):
    """Random admit / finish / abort-reuse / decode / extend / idle / bucket
    sequences; every forward's tables and metadata equal the env-off run."""
    rng = random.Random(seed)
    live = {3: 500}
    events = []
    for _ in range(30):
        r = rng.random()
        free = [s for s in range(1, SLOTS) if s not in live and s != 9]
        if r < 0.1 and free and len(live) < 4:
            live[rng.choice(free)] = rng.randrange(1, 3000)
        elif r < 0.17 and len(live) > 1:
            s = rng.choice(sorted(live))
            del live[s]
            events.append(("free", s))
        elif r < 0.22:
            events.append("extend")
        elif r < 0.26:
            events.append("idle")
        else:
            for s in live:
                live[s] += rng.randrange(1, ROWS + 1)
        slots = sorted(live)
        bucket = next(b for b in (1, 2, 4, 8) if b >= len(slots))
        if rng.random() < 0.2:
            bucket = min(8, bucket * 2)
        pad = bucket - len(slots)
        events.append(([live[s] for s in slots] + [0] * pad, slots + [0] * pad))
    off = _run(events, cache=False, draft=draft, seed=seed)
    on = _run(events, cache=True, draft=draft, seed=seed)
    for (kind, t_off, m_off), (_, t_on, m_on) in zip(off, on, strict=True):
        if kind == "verify":
            _assert_same_tables(t_off, t_on)
        _assert_same_metadata(m_off, m_on)
    assert ab._SLOT_TABLE_CACHE_STATS["hit"] > 0
    assert ab._SLOT_TABLE_CACHE_STATS["written"] == 0


# --------------------------------------------------------------------------
# Census: the device-op stream loses uploads (and their views) only
# --------------------------------------------------------------------------

_TRANSFER_AND_VIEW = {
    "aten._to_copy.default",
    "aten.slice.Tensor",
    "aten.view.default",
    "aten.alias.default",
    "aten._reshape_alias.default",
    "aten.as_strided.default",
}


def _storage_id(t: torch.Tensor) -> int:
    """The tensor's StorageImpl: shared by views, distinct per allocation, and
    meaningful on "meta" too (data_ptr is not)."""
    return t.untyped_storage()._cdata


class _DeviceOps(TorchDispatchMode):
    """Every aten op that touches a meta (stand-in device) tensor, as its name and
    its argument tree (args, kwargs, outputs) with each tensor replaced by its form
    (shape, dtype, device, stride, offset, base shape) plus a storage group number
    in first-seen order across the op's inputs and outputs (aliasing), and every
    non-tensor argument kept in place."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        groups: dict = {}
        touches = []

        def norm(x):
            if isinstance(x, torch.Tensor):
                touches.append(x.device.type == "meta")
                gid = groups.setdefault(_storage_id(x), len(groups))
                return (
                    "T",
                    gid,
                    tuple(x.shape),
                    str(x.dtype),
                    x.device.type,
                    x.stride(),
                    x.storage_offset(),
                    None if x._base is None else tuple(x._base.shape),
                )
            if isinstance(x, (list, tuple)):
                return (type(x).__name__, tuple(norm(y) for y in x))
            if isinstance(x, dict):
                return ("dict", tuple((k, norm(x[k])) for k in sorted(x)))
            return x if isinstance(x, (int, float, bool, str, type(None))) else repr(x)

        record = (str(func), norm(args), norm(kwargs), norm(out))
        if any(touches):
            self.ops.append(record)
        return out


def _census(events, cache, draft):
    """Per step: (prepare-phase ops, metadata-phase ops, tables, metadata)."""
    ab._ROW_LAYOUTS.clear()  # module-wide: each run starts cold
    pool = Pool()
    be = _backend(pool, draft=draft, device="meta")
    per_step = []
    with _c4_flags(cache):
        for seq_lens, slots in events:
            for s, L in zip(slots, seq_lens):
                if s:
                    pool.grow(s, L + ROWS)
            bound = int(torch.tensor(seq_lens).max()) + ROWS
            with _DeviceOps() as prep:
                slot_metadata.prepare(
                    be, torch.tensor(slots, dtype=torch.int64), kv_len_bound=bound
                )
            tables = be._slot_tables
            fb = _verify_batch(pool, seq_lens, slots, "meta")
            with _DeviceOps() as build:
                be.init_forward_metadata(fb)
            per_step.append((prep.ops, build.ops, tables, be.forward_metadata))
    return per_step


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
@pytest.mark.parametrize("name", ["steady", "composition", "bucket_change"])
def test_census_only_slot_table_uploads_removed(name, draft):
    """The metadata build's device-op stream is identical off vs on (no
    exemption). In the slot-table prepare, on only ever drops ops, and only the
    upload transfers and their views (provenance: the prepare phase); with those
    filtered the prepare streams are equal. Every field keeps its form."""
    events = [e for e in _scenario(name) if isinstance(e, tuple) and e[0] != "free"]
    off = _census(events, False, draft)
    on = _census(events, True, draft)
    dropped_steps = 0
    for (prep_off, build_off, t_off, m_off), (prep_on, build_on, t_on, m_on) in zip(
        off, on
    ):
        assert build_on == build_off
        keep_off = [o for o in prep_off if o[0] not in _TRANSFER_AND_VIEW]
        keep_on = [o for o in prep_on if o[0] not in _TRANSFER_AND_VIEW]
        assert keep_on == keep_off
        removed = collections.Counter(prep_off) - collections.Counter(prep_on)
        added = collections.Counter(prep_on) - collections.Counter(prep_off)
        assert not added, added
        assert all(op[0] in _TRANSFER_AND_VIEW for op in removed), removed
        if removed:
            dropped_steps += 1
            assert any(op[0] == "aten._to_copy.default" for op in removed)
        _assert_same_tables(t_off, t_on, values=False)
        _assert_same_metadata(m_off, m_on, values=False)
    assert dropped_steps > 0


# --------------------------------------------------------------------------
# Unit checks
# --------------------------------------------------------------------------


def _prep_kw(pool, **over):
    kw = dict(
        req_to_token=pool.r2t,
        full_to_swa_index_mapping=None,
        request_window=None,
        swa_ring_valid_from=None,
        max_context_len=MAX_CONTEXT,
        low_ratios=ab.LOW_RATIOS,
        device=torch.device("cpu"),
        kv_len_bound=1000,
    )
    kw.update(over)
    return kw


def test_key_moves_with_every_build_input():
    pool = Pool()
    for s in (1, 2):
        pool.grow(s, 2000)
    slots = torch.tensor([1, 2])
    window = SimpleNamespace(workspace_first_page=52, workspace_pages=64)
    variants = {
        "slots": dict(req_pool_indices=torch.tensor([2, 1])),
        "gathered": dict(kv_len_bound=1800),
        "columns": dict(max_context_len=MAX_CONTEXT // 2),
        "ratios": dict(low_ratios=(1,)),
        "window": dict(request_window=window),
        "mapping": dict(full_to_swa_index_mapping=torch.zeros(4, dtype=torch.int64)),
        "ring": dict(swa_ring_valid_from=torch.zeros(SLOTS, dtype=torch.int64)),
        "device": dict(device=torch.device("meta")),
    }
    with _c4_flags(True):
        for name, over in variants.items():
            cache = collections.OrderedDict()
            base = ab._cached_slot_tables(
                cache, req_pool_indices=slots, **_prep_kw(pool)
            )
            kw = _prep_kw(
                pool, **{k: v for k, v in over.items() if k != "req_pool_indices"}
            )
            other = ab._cached_slot_tables(
                cache, req_pool_indices=over.get("req_pool_indices", slots), **kw
            )
            assert other is not base, name
            reference = ab.build_slot_tables(
                req_pool_indices=over.get("req_pool_indices", slots), **kw
            )
            _assert_same_tables(other, reference, values=name != "device")


def test_in_place_write_rebuilds_and_logs(caplog):
    pool = Pool()
    pool.grow(1, 500)
    cache = collections.OrderedDict()
    with _c4_flags(True):
        t1 = ab._cached_slot_tables(
            cache, req_pool_indices=torch.tensor([1]), **_prep_kw(pool)
        )
        t1.full_pages_device.add_(0)  # an in-place write (same values)
        with caplog.at_level("ERROR"):
            t2 = ab._cached_slot_tables(
                cache, req_pool_indices=torch.tensor([1]), **_prep_kw(pool)
            )
    assert t2 is not t1
    assert ab._SLOT_TABLE_CACHE_STATS["written"] == 1
    assert "written in place" in caplog.text


def test_caller_slot_vector_mutation_does_not_leak():
    """The worker may reuse its slot vector in place: the cached tables keep a copy."""
    pool = Pool()
    pool.grow(1, 500)
    pool.grow(2, 500)
    cache = collections.OrderedDict()
    slots = torch.tensor([1])
    with _c4_flags(True):
        t1 = ab._cached_slot_tables(cache, req_pool_indices=slots, **_prep_kw(pool))
        slots[0] = 2
        assert int(t1.req_pool_indices[0]) == 1
        t2 = ab._cached_slot_tables(cache, req_pool_indices=slots, **_prep_kw(pool))
    assert t2 is not t1 and int(t2.req_pool_indices[0]) == 2


def test_device_page_table_bypasses_the_cache():
    """A device req_to_token would make the value check a device read: bypass."""
    pool = Pool()
    cache = collections.OrderedDict()
    sentinel = object()
    with _c4_flags(True), patch.object(ab, "build_slot_tables", return_value=sentinel):
        got = ab._cached_slot_tables(
            cache,
            req_pool_indices=torch.tensor([1]),
            **_prep_kw(pool, req_to_token=pool.r2t.to("meta")),
        )
    assert got is sentinel
    assert not cache and ab._SLOT_TABLE_CACHE_STATS["bypass"] == 1


def test_lru_bound():
    pool = Pool()
    cache = collections.OrderedDict()
    with _c4_flags(True):
        for s in range(1, SLOTS):
            pool.grow(s, 100)
            ab._cached_slot_tables(
                cache, req_pool_indices=torch.tensor([s]), **_prep_kw(pool)
            )
    assert len(cache) == ab._SLOT_TABLE_CACHE_CAPACITY


@pytest.mark.parametrize("seed", range(200))
def test_distinct_fast_path_agrees_with_torch_unique(seed):
    rng = random.Random(seed)
    n = rng.choice([0, 1, 2, 3, 4, 8, 64, 65, 100])
    values = [rng.randrange(0, max(2, n * rng.choice([1, 2, 8]))) for _ in range(n)]
    slots = torch.tensor(values, dtype=torch.int64)
    with _env("SGLANG_TPU_DSV41_SLOT_TABLE_CACHE", False):
        off = ab._unique_rows(slots)
    with _env("SGLANG_TPU_DSV41_SLOT_TABLE_CACHE", True):
        on = ab._unique_rows(slots)
    assert (off is None) == (on is None)
    if off is not None:
        assert all(torch.equal(a, b) for a, b in zip(off, on))


def test_distinct_fast_path_never_reads_a_device_vector():
    meta = torch.zeros(3, dtype=torch.int64, device="meta")
    assert not ab._distinct_host_slots(meta)
    assert ab._distinct_host_slots(torch.zeros(1, dtype=torch.int64, device="meta"))


def test_off_path_builds_every_time_and_keeps_no_cache():
    pool = Pool()
    pool.grow(3, 300)
    be = _backend(pool, draft=False)
    with _c4_flags(False):
        t1, _ = _step(be, pool, [300], [3])
        t2, _ = _step(be, pool, [300], [3])
    assert t1 is not t2
    assert getattr(be, "_slot_table_cache", None) is None
    assert sum(ab._SLOT_TABLE_CACHE_STATS.values()) == 0


def test_engagement_line(caplog):
    pool = Pool()
    pool.grow(3, 300)
    be = _backend(pool, draft=False)
    with caplog.at_level("INFO"), _c4_flags(True):
        _step(be, pool, [300], [3])
    assert "site=slot_table_cache used=False hits=0 misses=1" in caplog.text


def test_draft_and_target_backends_keep_separate_caches():
    pool = Pool()
    pool.grow(3, 300)
    target, draft = _backend(pool, draft=False), _backend(pool, draft=True)
    with _c4_flags(True):
        t, _ = _step(target, pool, [300], [3])
        d, _ = _step(draft, pool, [300], [3])
        t2, _ = _step(target, pool, [300], [3])
        d2, _ = _step(draft, pool, [300], [3])
    assert t2 is t and d2 is d and t is not d
    assert t.full_pages_device.untyped_storage().data_ptr() != (
        d.full_pages_device.untyped_storage().data_ptr()
    )


def test_full_to_swa_mapping_bypasses_the_cache():
    """A forward with a full_to_swa mapping is never cached: mutating the mapping
    under equal page starts can never hand back stale tables."""
    pool = Pool()
    pool.grow(1, 500)
    cache = collections.OrderedDict()
    mapping = torch.arange(4 * MAX_CONTEXT, dtype=torch.int64)
    kw = _prep_kw(pool, full_to_swa_index_mapping=mapping)
    with _c4_flags(True):
        t1 = ab._cached_slot_tables(cache, req_pool_indices=torch.tensor([1]), **kw)
        mapping.mul_(3).remainder_(1 << 20)  # an SWA remap / eviction, same starts
        t2 = ab._cached_slot_tables(cache, req_pool_indices=torch.tensor([1]), **kw)
        fresh = ab.build_slot_tables(req_pool_indices=torch.tensor([1]), **kw)
    assert t2 is not t1 and not cache
    assert ab._SLOT_TABLE_CACHE_STATS["bypass"] == 2
    _assert_same_tables(t2, fresh)


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
def test_window_and_ring_floor_values_are_not_table_inputs(draft):
    """The slot tables read the request window and the ring floors for their
    presence only: changing their values under equal page starts is a cache hit,
    and the hit equals a fresh build with the new values (bitwise)."""
    pool = Pool()
    pool.grow(1, 500)
    pool.grow(2, 900)
    cache = collections.OrderedDict()
    slots = torch.tensor([1, 2])
    if draft:
        kw1 = _prep_kw(pool, swa_ring_valid_from=torch.zeros(SLOTS, dtype=torch.int64))
        kw2 = _prep_kw(
            pool, swa_ring_valid_from=torch.arange(SLOTS, dtype=torch.int64) * 97
        )
    else:
        kw1 = _prep_kw(
            pool,
            request_window=SimpleNamespace(workspace_first_page=52, workspace_pages=64),
        )
        kw2 = _prep_kw(
            pool,
            request_window=SimpleNamespace(
                workspace_first_page=500, workspace_pages=8, plan_requests=1
            ),
        )
    with _c4_flags(True):
        t1 = ab._cached_slot_tables(cache, req_pool_indices=slots, **kw1)
        t2 = ab._cached_slot_tables(cache, req_pool_indices=slots, **kw2)
        fresh = ab.build_slot_tables(req_pool_indices=slots, **kw2)
    assert t2 is t1
    _assert_same_tables(t2, fresh)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
