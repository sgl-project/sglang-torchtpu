# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the slot-table cache reuses a DSV4.1 backend's prebuilt slot tables
(host + upload) across spec steps while every value they are built from repeats,
and skips torch.unique for distinct host slots. Everything runs through the
public entries the spec worker uses (slot_metadata.prepare, then the backend's
init_forward_metadata) and is compared with an uncached build (every step builds
its tables, torch.unique always runs): bitwise fields, the same in-forward
aliasing, the same device-op stream minus uploads."""

import collections
import contextlib
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation import host_input_mirror, slot_metadata
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import attention_backend as ab
from sglang_tpu.models.deepseek_v41 import extend_host_rows as ext

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _tensor_form(t):
    base = t._base
    return (
        t.dtype,
        tuple(t.shape),
        t.stride(),
        t.storage_offset(),
        None if base is None else (base.dtype, tuple(base.shape)),
    )


def _same_tree(name, a, b):
    """Leaf by leaf equality of two host build results, tensors in the same form."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        form = lambda t: (t.dtype, tuple(t.shape), t.stride(), t.storage_offset())
        assert (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and form(a) == form(b)
            and torch.equal(a, b)
        ), name
        return
    if isinstance(a, dict) or isinstance(b, dict):
        assert isinstance(a, dict) and isinstance(b, dict) and list(a) == list(b), name
        for k in a:
            _same_tree(f"{name}.{k}", a[k], b[k])
        return
    if isinstance(a, tuple):
        assert type(a) is type(b) and len(a) == len(b), name
        for i, (x, y) in enumerate(zip(a, b)):
            _same_tree(f"{name}[{i}]", x, y)
        return
    assert a == b, name


SLOTS = 12
MAX_CONTEXT = 1 << 16  # 256 page columns
PAGE = ab.FULL_PAGE_TOKENS
ROWS = 6


class FB(SimpleNamespace):
    """A ForwardBatch stand-in; like the dataclass, weak-referenceable."""


def _env(name, value):
    return patch.object(tpu_envs, name, SimpleNamespace(get=lambda v=value: v))


def _uncached(cache, *, req_pool_indices, **build):
    return ab.build_slot_tables(req_pool_indices=req_pool_indices, **build)


def _c4_flags(cache: bool, **extra):
    """The c4 recipe's flags on this path; without ``cache`` every step builds
    its tables (and torch.unique always runs)."""
    values = dict(
        SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA=True,
        SGLANG_TPU_SPEC_DEVICE_ROWS=True,
        SGLANG_TPU_DSV41_PACKED_METADATA=True,
        SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES=True,
        SGLANG_TPU_DSV41_VERIFY_SWA_RING=True,
        SGLANG_TPU_DSV41_DEVICE_RING_TABLE=True,
    )
    values.update(extra)
    stack = contextlib.ExitStack()
    for k, v in values.items():
        stack.enter_context(_env(k, v))
    if not cache:
        stack.enter_context(patch.object(ab, "_cached_slot_tables", _uncached))
        stack.enter_context(patch.object(ab, "_distinct_host_slots", lambda s: False))
    return stack


@pytest.fixture(autouse=True)
def _fresh():
    host_input_mirror.clear()
    ab._ROW_LAYOUTS.clear()
    ext.reset_for_tests()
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


def _census(events, cache, draft, **flags):
    """Per step: (prepare-phase ops, metadata-phase ops, tables, metadata)."""
    ab._ROW_LAYOUTS.clear()  # module-wide: each run starts cold
    pool = Pool()
    be = _backend(pool, draft=draft, device="meta")
    per_step = []
    with _c4_flags(cache, **flags):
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
    with patch.object(ab, "_distinct_host_slots", lambda s: False):
        off = ab._unique_rows(slots)
    on = ab._unique_rows(slots)
    assert (off is None) == (on is None)
    if off is not None:
        assert all(torch.equal(a, b) for a, b in zip(off, on))


def test_distinct_fast_path_never_reads_a_device_vector():
    meta = torch.zeros(3, dtype=torch.int64, device="meta")
    assert not ab._distinct_host_slots(meta)
    assert ab._distinct_host_slots(torch.zeros(1, dtype=torch.int64, device="meta"))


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


# --------------------------------------------------------------------------
# Slot-table mirrors (SLOT_TABLE_MIRROR) + one validation per step
# (SLOT_TABLE_REVALIDATE_MEMO): both runners, bitwise vs the plain miss build
# --------------------------------------------------------------------------

MIRROR_ON = dict(
    SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR=True,
    SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO=True,
)


class CtxPool(Pool):
    """Pool over a chosen context length (table width)."""

    def __init__(self, seed=0, context=MAX_CONTEXT):
        super().__init__(seed)
        self.context = context
        self.r2t = torch.zeros(SLOTS, context, dtype=torch.int32)

    def grow(self, slot: int, length: int) -> None:
        for p in range(min(self.context // PAGE, length // PAGE + 2)):
            if (slot, p) in self.owned:
                continue
            self.owned.add((slot, p))
            start = self.next_page * PAGE
            self.next_page += 1 + self.rng.randrange(3)
            self.r2t[slot, p * PAGE : (p + 1) * PAGE] = torch.arange(
                start, start + PAGE, dtype=torch.int32
            )


def _capture_uploads(log, raw=None):
    """Record every _upload_metadata call's fields as uploaded (after its int32
    cast): key order, form and values; ``raw``: the fields as passed in."""
    real = ab._upload_metadata
    raw = [] if raw is None else raw

    def wrapper(host, *, device, pack=True):
        raw.append([(k, tuple(t.shape), t.stride(), t.dtype) for k, t in host.items()])
        cast = [
            (k, t if t.dtype == torch.bool else t.to(torch.int32))
            for k, t in host.items()
        ]
        log.append(
            (
                pack,
                [
                    (k, _form(t), t.clone() if t.device.type == "cpu" else None)
                    for k, t in cast
                ],
            )
        )
        return real(host, device=device, pack=pack)

    return patch.object(ab, "_upload_metadata", wrapper)


def _pair_run(
    events,
    *,
    flags,
    seed=0,
    context=MAX_CONTEXT,
    pack_max=None,
    device="cpu",
    ops=False,
):
    """Replay ``events`` with a draft and a target backend over one pool, as
    _forward_draft_block runs them: both prepares in one validation scope, then
    each runner's metadata build. Per step: (draft tables, target tables, draft
    metadata, target metadata, uploads, device ops)."""
    ab._ROW_LAYOUTS.clear()
    for k in ab._SLOT_TABLE_CACHE_STATS:
        ab._SLOT_TABLE_CACHE_STATS[k] = 0
    pool = CtxPool(seed, context)
    draft = _backend(pool, draft=True, device=device)
    target = _backend(pool, draft=False, device=device)
    for be in (draft, target):
        be.max_context_len = context
        be.token_to_kv_pool.swa_valid_from = (
            torch.zeros(SLOTS, dtype=torch.int64) if be is draft else None
        )
    out = []
    stack = contextlib.ExitStack()
    if pack_max is not None:
        stack.enter_context(patch.object(ab, "_PACK_MAX_NUMEL", pack_max))
    with stack, _c4_flags(True, **flags):
        for ev in events:
            if ev[0] == "free":
                pool.free(ev[1])
                continue
            seq_lens, slots = ev
            for s, L in zip(slots, seq_lens):
                if s:
                    pool.grow(s, L + ROWS)
            bound = int(max(seq_lens)) + ROWS
            uploads, raw = [], []
            recorder = _DeviceOps() if ops else contextlib.nullcontext()
            with _capture_uploads(uploads, raw), recorder as rec:
                with slot_metadata.shared_validation():
                    for be in (draft, target):
                        slot_metadata.prepare(
                            be,
                            torch.tensor(slots, dtype=torch.int64),
                            kv_len_bound=bound,
                        )
                td, tt = draft._slot_tables, target._slot_tables
                draft.init_forward_metadata(
                    _verify_batch(pool, seq_lens, slots, device)
                )
                md = draft.forward_metadata
                target.init_forward_metadata(
                    _verify_batch(pool, seq_lens, slots, device)
                )
                mt = target.forward_metadata
            out.append((td, tt, md, mt, uploads, rec.ops if ops else None, raw))
    return out, dict(ab._SLOT_TABLE_CACHE_STATS)


def _random_events(seed, buckets, context=MAX_CONTEXT, steps=40):
    """Random join / leave / slot reuse / reorder / page crossing / gathered
    growth and shrink (the longest request leaving) / bucket moves."""
    rng = random.Random(seed)
    live = {3: 500}
    order = [3]
    events = []
    top = context - 8 * PAGE
    for _ in range(steps):
        r = rng.random()
        free = [s for s in range(1, SLOTS) if s not in live]
        if r < 0.15 and free:
            s = rng.choice(free)
            live[s] = rng.randrange(1, top // rng.choice([1, 4, 16]))
            order.insert(rng.randrange(len(order) + 1), s)
        elif r < 0.27 and len(live) > 1:
            # Often the longest: the gathered width shrinks.
            s = max(live, key=live.get) if rng.random() < 0.5 else rng.choice(order)
            del live[s]
            order.remove(s)
            events.append(("free", s))
        elif r < 0.35:
            rng.shuffle(order)
        elif r < 0.45:
            # One request crosses a page.
            s = rng.choice(order)
            live[s] = min(top, (live[s] // PAGE + 1) * PAGE + rng.randrange(3))
        else:
            for s in live:
                live[s] = min(top, live[s] + rng.randrange(1, ROWS + 1))
        fits = [b for b in buckets if b >= len(order)]
        bucket = rng.choice(fits[:2]) if fits else len(order)
        pad = bucket - len(order)
        events.append(([live[s] for s in order] + [0] * pad, order + [0] * pad))
    return events


def _assert_same_uploads(a, b):
    assert len(a) == len(b)
    for (pa, ua), (pb, ub) in zip(a, b):
        assert pa == pb
        assert [k for k, _, _ in ua] == [k for k, _, _ in ub]
        for (k, fa, va), (_, fb, vb) in zip(ua, ub):
            assert fa == fb, k
            if va is not None or vb is not None:
                assert torch.equal(va, vb), k


def _assert_same_pair_runs(off, on):
    assert len(off) == len(on)
    for step_off, step_on in zip(off, on):
        td0, tt0, md0, mt0, up0, ops0, raw0 = step_off
        td1, tt1, md1, mt1, up1, ops1, raw1 = step_on
        _assert_same_tables(td0, td1)
        _assert_same_tables(tt0, tt1)
        _assert_same_metadata(md0, md1)
        _assert_same_metadata(mt0, mt1)
        _assert_same_uploads(up0, up1)
        assert ops0 == ops1
        # As passed in: same keys, order, shapes, strides; the mirror hands
        # full_pages and the ring table over already as the int32 the upload
        # casts the plain build's int64 to (uploads equal, checked above).
        assert len(raw0) == len(raw1)
        for a, b in zip(raw0, raw1):
            assert [x[:3] for x in a] == [x[:3] for x in b]
            for (k, _, _, da), (_, _, _, db) in zip(a, b):
                assert da == db or (
                    k in ("full_pages", "swa_pages")
                    and (da, db)
                    in ((torch.int64, torch.int32), (torch.int32, torch.int32))
                ), (k, da, db)


@pytest.mark.parametrize("pack_max", [None, 0], ids=["packed", "unpacked"])
@pytest.mark.parametrize(
    "buckets", [(1, 2, 4, 8, 16), (24, 32)], ids=["small", "large"]
)
@pytest.mark.parametrize("seed", range(6))
def test_mirror_randomized_both_runners_bitwise(seed, buckets, pack_max):
    """Random sequences: every step's draft and target tables, metadata and
    upload dicts (key order, form, values) equal the plain miss build's."""
    events = _random_events(seed, buckets)
    off, s_off = _pair_run(events, flags={}, seed=seed, pack_max=pack_max)
    ext.reset_for_tests()
    on, s_on = _pair_run(events, flags=MIRROR_ON, seed=seed, pack_max=pack_max)
    _assert_same_pair_runs(off, on)
    # The memo decides exactly as the page-start check.
    assert (s_on["hit"], s_on["miss"], s_on["stale"]) == (
        s_off["hit"],
        s_off["miss"],
        s_off["stale"],
    )
    st = ext.STATS
    assert st["mirror_lookups"] > 0 and st["memo_skips"] > 0
    assert st["mirror_fallback"] == 0 and st["mirror_thread_fallback"] == 0


@pytest.mark.parametrize("bucket", [16, 24])
def test_mirror_real_width_bitwise(bucket):
    """The c256 table width (1 M context: 4096 columns): at 16 rows the full
    table packs (16 x 4096 = 65536 elements), at 24 it uploads on its own."""
    events = _random_events(7, (bucket,), context=1 << 20, steps=12)
    off, _ = _pair_run(events, flags={}, seed=7, context=1 << 20)
    ext.reset_for_tests()
    on, _ = _pair_run(events, flags=MIRROR_ON, seed=7, context=1 << 20)
    _assert_same_pair_runs(off, on)
    assert ext.STATS["mirror_columns"] > 0


def test_mirror_stale_and_width_paths():
    """A page crossing (stale: same key) and gathered growth / shrink recompute
    only the moved columns; each step stays bitwise."""
    events = [
        ([1000, 300], [3, 5]),
        ([1000, 300], [3, 5]),
        ([PAGE * 4 + 1, 300], [3, 5]),  # slot 3 crosses pages: wider gathered
        ([PAGE * 4 + 1, 300, 9 * PAGE], [3, 5, 7]),  # a longer join
        ("free", 7),
        ([PAGE * 4 + 2, 301], [3, 5]),  # the longest left: narrower
        ([PAGE * 4 + 2, 301], [5, 3]),  # reorder
        ([PAGE * 4 + 2, 301, 50], [5, 3, 8]),  # a short join: 5, 3 unchanged
    ]
    off, s_off = _pair_run(events, flags={})
    ext.reset_for_tests()
    on, s_on = _pair_run(events, flags=MIRROR_ON)
    _assert_same_pair_runs(off, on)
    st = ext.STATS
    assert st["mirror_width_moves"] > 0
    assert st["mirror_rows_patched"] > 0 and st["mirror_rows_hit"] > 0
    assert st["mirror_scope_skips"] > 0  # the target reused the draft's lookup
    decisions = ("hit", "miss", "stale", "written", "bypass")
    assert [s_on[k] for k in decisions] == [s_off[k] for k in decisions]


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
@pytest.mark.parametrize("name", SCENARIOS)
def test_mirror_transitions_single_backend(name, draft):
    """The existing transitions through the public entry, mirror on vs off
    (no validation scope: every lookup compares)."""
    events = _scenario(name)

    def run(flags):
        ab._ROW_LAYOUTS.clear()
        with patch.dict(globals(), _c4_flags=_flags_with(flags)):
            return _run(events, cache=True, draft=draft)

    off = run({})
    on = run({"SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": True})
    for (kind, t_off, m_off), (_, t_on, m_on) in zip(off, on, strict=True):
        if kind == "verify":
            _assert_same_tables(t_off, t_on)
        _assert_same_metadata(m_off, m_on)


_PLAIN_C4_FLAGS = _c4_flags


def _flags_with(flags):
    def f(cache, **extra):
        return _PLAIN_C4_FLAGS(cache, **{**flags, **extra})

    return f


def test_mirror_off_owner_thread_takes_the_plain_build():
    import threading

    pool = CtxPool()
    pool.grow(3, 3000)
    target = _backend(pool, draft=False)
    with _c4_flags(True, **MIRROR_ON):
        t1, _ = _step(target, pool, [3000], [3])
        assert ext.STATS["mirror_lookups"] == 1
        pool.grow(5, 100)
        box = {}

        def other():
            with _c4_flags(True, **MIRROR_ON):
                slot_metadata.prepare(
                    target, torch.tensor([3, 5]), kv_len_bound=3000 + ROWS
                )
                box["tables"] = target._slot_tables

        th = threading.Thread(target=other)
        th.start()
        th.join()
        ref = ab.build_slot_tables(
            req_pool_indices=torch.tensor([3, 5]),
            **_prep_kw(
                pool, request_window=target.request_window, kv_len_bound=3000 + ROWS
            ),
        )
    assert ext.STATS["mirror_thread_fallback"] == 1
    _assert_same_tables(box["tables"], ref)


def test_memo_scope_is_closed_outside_shared_validation():
    with _env("SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO", True):
        assert slot_metadata.validation_scope() is None
        with slot_metadata.shared_validation():
            a = slot_metadata.validation_scope()
            assert a is not None
        assert slot_metadata.validation_scope() is None
        with slot_metadata.shared_validation():
            assert slot_metadata.validation_scope()["token"] != a["token"]
    with slot_metadata.shared_validation():
        assert slot_metadata.validation_scope() is None  # env off


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
@pytest.mark.parametrize("name", ["steady", "composition", "bucket_change"])
def test_mirror_census_identical_device_ops(name, draft):
    """Mirror on vs off on a stand-in device: the prepare and metadata device-op
    streams are identical (same uploads, same forms, same aliasing)."""
    events = [e for e in _scenario(name) if isinstance(e, tuple) and e[0] != "free"]
    off = _census(events, True, draft)
    on = _census(events, True, draft, SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR=True)
    for (prep_off, build_off, t_off, m_off), (prep_on, build_on, t_on, m_on) in zip(
        off, on, strict=True
    ):
        assert prep_on == prep_off
        assert build_on == build_off
        _assert_same_tables(t_off, t_on, values=False)
        _assert_same_metadata(m_off, m_on, values=False)


@pytest.mark.parametrize("pack_max", [None, 0], ids=["packed", "unpacked"])
def test_mirror_census_both_runners(pack_max):
    """Both runners with the memo scope, stand-in device: identical device-op
    streams and upload dicts, flags on vs off."""
    events = _random_events(11, (2, 4, 24), steps=14)
    off, _ = _pair_run(events, flags={}, device="meta", ops=True, pack_max=pack_max)
    ext.reset_for_tests()
    on, _ = _pair_run(
        events, flags=MIRROR_ON, device="meta", ops=True, pack_max=pack_max
    )
    for step_off, step_on in zip(off, on, strict=True):
        assert step_on[5] == step_off[5]
        _assert_same_uploads(step_off[4], step_on[4])
        _assert_same_tables(step_off[0], step_on[0], values=False)
        _assert_same_tables(step_off[1], step_on[1], values=False)


@pytest.mark.parametrize("seed", range(8))
def test_mirror_direct_random_widths_and_starts(seed):
    """slot_mirror_tables alone over random widths (grow / shrink, the grouped
    path and the per-slot path), page-start edits and slot sets, with and
    without the caller's starts: equal to the plain host tables, every call."""
    rng = random.Random(seed)
    pool = CtxPool(seed)
    for s in range(1, SLOTS):
        pool.grow(s, rng.randrange(1, MAX_CONTEXT - 4 * PAGE))
    columns = MAX_CONTEXT // PAGE
    for _ in range(60):
        if rng.random() < 0.3:
            s = rng.randrange(1, SLOTS)
            col = rng.randrange(columns)
            pool.r2t[s, col * PAGE] = rng.randrange(1, 1 << 20) * PAGE
        n = rng.randrange(1, 9)
        slots = [rng.randrange(0, SLOTS) for _ in range(n)]
        gathered = rng.randrange(1, columns + 1)
        give = rng.random() < 0.5
        t = torch.tensor(slots, dtype=torch.int64)
        starts = ab._gather_starts(pool.r2t, t, gathered).numpy() if give else None
        out = ext.slot_mirror_tables(
            pool.r2t,
            slots,
            gathered=gathered,
            columns=columns,
            ratios=ab.LOW_RATIOS,
            page_records=ab.PAGE_RECORDS,
            ring_columns=4 * columns,
            starts=starts,
        )
        full = ab._full_page_table(pool.r2t, t, gathered)
        full = torch.nn.functional.pad(full, (0, columns - gathered))
        ref = (
            full,
            full.to(torch.int32),
            ab._index_tables(full, t, ab.LOW_RATIOS),
            ab.decode_window_pages(t, 4 * columns).to(torch.int32),
        )
        _same_tree("mirror", out, ref)
    assert ext.STATS["mirror_width_moves"] > 0
    assert ext.STATS["mirror_rows_patched"] > 0


def test_mirror_cold_worker_thread_never_makes_a_mirror():
    """The first lookup ever on a worker thread: no mirror is created or used."""
    import threading

    pool = CtxPool()
    pool.grow(3, 3000)
    target = _backend(pool, draft=False)
    box = {}

    def other():
        with _c4_flags(True, **MIRROR_ON):
            with slot_metadata.shared_validation():
                box["scope"] = slot_metadata.validation_scope()
                slot_metadata.prepare(target, torch.tensor([3]), kv_len_bound=3006)
            box["tables"] = target._slot_tables

    th = threading.Thread(target=other)
    th.start()
    th.join()
    assert not ext._MIRRORS and box["scope"] is None
    assert ext.STATS["mirror_thread_fallback"] == 1
    with _c4_flags(True):
        ref = ab.build_slot_tables(
            req_pool_indices=torch.tensor([3]),
            **_prep_kw(pool, request_window=target.request_window, kv_len_bound=3006),
        )
    _assert_same_tables(box["tables"], ref)


def test_memo_scope_not_nested_and_worker_cannot_close_it():
    import threading

    with _env("SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO", True):
        with slot_metadata.shared_validation():
            outer = slot_metadata.validation_scope()
            with slot_metadata.shared_validation():
                assert slot_metadata.validation_scope() is outer
            assert slot_metadata.validation_scope() is outer

            def other():
                with slot_metadata.shared_validation():
                    assert slot_metadata.validation_scope() is None

            th = threading.Thread(target=other)
            th.start()
            th.join()
            assert slot_metadata.validation_scope() is outer
        assert slot_metadata.validation_scope() is None


def test_aliased_table_views_never_share_memo_or_mirror():
    """Two views at one address and shape with other strides read other starts:
    neither the memo nor the mirror's scope skip may carry one over."""
    base = torch.zeros(8, 512, dtype=torch.int32)
    for r in range(8):
        base[r] = torch.arange(512, dtype=torch.int32) + 1000 * r * PAGE
    a = base[:4]  # strides (512, 1)
    b = base.as_strided((4, 512), (1024, 1))  # rows 0, 2, 4, 6
    assert a.data_ptr() == b.data_ptr() and a.shape == b.shape
    slots = torch.tensor([1])

    def tables(view, cache):
        return ab._cached_slot_tables(
            cache,
            req_pool_indices=slots,
            **_prep_kw(
                SimpleNamespace(r2t=view),
                max_context_len=512,
                kv_len_bound=500,
                request_window=SimpleNamespace(),
                low_ratios=ab.LOW_RATIOS,
            ),
        )

    for flags in ({}, MIRROR_ON):
        ext.reset_for_tests()
        ca, cb = collections.OrderedDict(), collections.OrderedDict()
        with _c4_flags(True, **flags):
            tables(a, ca), tables(b, cb)  # warm both caches
            for k in ab._SLOT_TABLE_CACHE_STATS:
                ab._SLOT_TABLE_CACHE_STATS[k] = 0
            with slot_metadata.shared_validation():
                tables(a, ca)
                tb = tables(b, cb)
            ref_b = ab.build_slot_tables(
                req_pool_indices=slots,
                **_prep_kw(
                    SimpleNamespace(r2t=b),
                    max_context_len=512,
                    kv_len_bound=500,
                    request_window=SimpleNamespace(),
                    low_ratios=ab.LOW_RATIOS,
                ),
            )
        _assert_same_tables(tb, ref_b)
        s = ab._SLOT_TABLE_CACHE_STATS
        assert (s["hit"], s["miss"], s["stale"]) == (2, 0, 0)
        ext.reset_for_tests()
        with _c4_flags(True, **flags), slot_metadata.shared_validation():
            # Cold caches in one scope: both build, from their own view.
            ta2 = tables(a, collections.OrderedDict())
            tb2 = tables(b, collections.OrderedDict())
        _assert_same_tables(tb2, ref_b)
        assert not torch.equal(ta2.full_pages, tb2.full_pages)


def test_mirror_short_table_width():
    """A table narrower than gathered * 256: the missing columns are page 0."""
    ext.reset_for_tests()
    r2t = torch.zeros(4, 1000, dtype=torch.int32)  # 4 page columns, last partial
    r2t[1] = torch.arange(1000, dtype=torch.int32) + 7 * PAGE
    t = torch.tensor([1, 0])
    for gathered in (2, 4, 6, 3, 8):
        out = ext.slot_mirror_tables(
            r2t,
            t.tolist(),
            gathered=gathered,
            columns=8,
            ratios=ab.LOW_RATIOS,
            page_records=ab.PAGE_RECORDS,
            ring_columns=32,
        )
        full = torch.nn.functional.pad(
            ab._full_page_table(r2t, t, gathered), (0, 8 - gathered)
        )
        _same_tree(
            "short",
            out,
            (
                full,
                full.to(torch.int32),
                ab._index_tables(full, t, ab.LOW_RATIOS),
                ab.decode_window_pages(t, 32).to(torch.int32),
            ),
        )


def test_mirror_outputs_never_alias_and_survive_later_updates():
    ext.reset_for_tests()
    pool = CtxPool()
    for s in (1, 2, 3):
        pool.grow(s, 4000)
    first = ext.slot_mirror_tables(
        pool.r2t,
        [1, 2, 0],
        gathered=20,
        columns=256,
        ratios=ab.LOW_RATIOS,
        page_records=ab.PAGE_RECORDS,
        ring_columns=1024,
    )
    keep = ext._clone(first)
    (mirror,) = ext._MIRRORS.values()
    arrays = [mirror.starts, mirror.full64, mirror.full32, *mirror.index.values()]
    flat = [first[0], first[1], *first[2].values(), first[3]]
    for t in flat:
        for arr in arrays:
            assert not np.shares_memory(t.numpy(), arr)
    for i, x in enumerate(flat):
        for y in flat[i + 1 :]:
            assert not np.shares_memory(x.numpy(), y.numpy())
    # Later lookups rewrite the mirrors (new pages, width moves): the first
    # outputs keep their values.
    pool.r2t[1, :PAGE] += 99 * PAGE
    for g in (40, 5, 30):
        ext.slot_mirror_tables(
            pool.r2t,
            [1, 3],
            gathered=g,
            columns=256,
            ratios=ab.LOW_RATIOS,
            page_records=ab.PAGE_RECORDS,
            ring_columns=1024,
        )
    _same_tree("retained", first, keep)


@pytest.mark.parametrize(
    "flags",
    [
        {"SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": True},
        {"SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": True},
    ],
    ids=["memo_only", "mirror_only"],
)
def test_each_flag_alone_bitwise(flags):
    events = _random_events(4, (2, 4, 24), steps=25)
    off, s_off = _pair_run(events, flags={})
    ext.reset_for_tests()
    on, s_on = _pair_run(events, flags=flags)
    _assert_same_pair_runs(off, on)
    decisions = ("hit", "miss", "stale", "written", "bypass")
    assert [s_on[k] for k in decisions] == [s_off[k] for k in decisions]
    if "SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR" in flags:
        assert ext.STATS["mirror_lookups"] > 0 and ext.STATS["memo_skips"] == 0
    else:
        assert ext.STATS["mirror_lookups"] == 0 and ext.STATS["memo_skips"] > 0


def test_memo_mixed_snapshot_dtypes_keep_decisions():
    """A cache entry from an older table dtype (equal values) is still a hit with
    the memo on: the bytes shortcut only compares snapshots of one dtype."""
    t32 = torch.zeros(4, 1024, dtype=torch.int32)
    t32[1] = torch.arange(1024, dtype=torch.int32) + 5 * PAGE
    t64 = t32.to(torch.int64)
    slots = torch.tensor([1])
    window = SimpleNamespace()

    def kw(table):
        return _prep_kw(
            SimpleNamespace(r2t=table),
            max_context_len=1024,
            kv_len_bound=900,
            request_window=window,
        )

    for flags in ({}, {"SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": True}):
        cd, ct = collections.OrderedDict(), collections.OrderedDict()
        with _c4_flags(True, **flags):
            ab._cached_slot_tables(cd, req_pool_indices=slots, **kw(t32))
            ab._cached_slot_tables(ct, req_pool_indices=slots, **kw(t64))
            for k in ab._SLOT_TABLE_CACHE_STATS:
                ab._SLOT_TABLE_CACHE_STATS[k] = 0
            with slot_metadata.shared_validation():
                ab._cached_slot_tables(cd, req_pool_indices=slots, **kw(t64))
                ab._cached_slot_tables(ct, req_pool_indices=slots, **kw(t64))
        s = ab._SLOT_TABLE_CACHE_STATS
        got = (s["hit"], s["miss"], s["stale"])
        if not flags:
            want = got
        assert got == want, (flags, got)


# -- Mirror / memo edge cases: widths, rings, dtypes --------------------------


def _plain_ref(r2t, t, gathered, columns, ring_columns):
    full = ab._full_page_table(r2t, t, gathered)
    full = torch.nn.functional.pad(full, (0, columns - gathered))
    ring = (
        None
        if ring_columns is None
        else ab.decode_window_pages(t, ring_columns).to(torch.int32)
    )
    return (full, full.to(torch.int32), ab._index_tables(full, t, ab.LOW_RATIOS), ring)


def test_mirror_starts_of_another_width_take_the_plain_build():
    """Caller starts whose shape is not req_to_token[slots, :gathered*256:256]'s
    (wider than the table columns, narrower than gathered, other batch): the
    mirror declines (plain build) without touching any mirror state."""
    r2t = torch.zeros(4, 8 * PAGE, dtype=torch.int32)
    r2t[1] = torch.arange(8 * PAGE, dtype=torch.int32) + 3 * PAGE
    slots = [1, 2]
    t = torch.tensor(slots)
    good = ab._gather_starts(r2t, t, 4).numpy()
    for bad in (
        np.zeros((2, 9), dtype=np.int32),  # wider than the 8 columns
        good[:, :3],  # narrower than gathered
        good[:1],  # another batch
        good.reshape(-1),  # not 2-D
    ):
        before = ext.STATS["mirror_fallback"]
        out = ext.slot_mirror_tables(
            r2t,
            slots,
            gathered=4,
            columns=8,
            ratios=ab.LOW_RATIOS,
            page_records=ab.PAGE_RECORDS,
            ring_columns=32,
            starts=bad,
        )
        assert out is None and ext.STATS["mirror_fallback"] == before + 1
        assert not ext._MIRRORS
    out = ext.slot_mirror_tables(
        r2t,
        slots,
        gathered=4,
        columns=8,
        ratios=ab.LOW_RATIOS,
        page_records=ab.PAGE_RECORDS,
        ring_columns=32,
        starts=good,
    )
    _same_tree("good", out, _plain_ref(r2t, t, 4, 8, 32))


@pytest.mark.parametrize("ring", [False, True])
def test_mirror_table_narrower_than_context_matches_plain_build(ring):
    """A table narrower than the context, end to end: req_to_token 4096 wide
    (16 page starts), max_context_len 4100 (17 columns, all gathered). The plain build pads the
    17th column with page 0 ((B, 17) tables); the mirror path gives the same."""
    r2t = torch.zeros(6, 4096, dtype=torch.int32)
    for s in (1, 2, 4):
        r2t[s] = torch.arange(4096, dtype=torch.int32) + (10 * s) * PAGE
    slots = torch.tensor([1, 2, 4, 0])
    kw = _prep_kw(
        SimpleNamespace(r2t=r2t),
        max_context_len=4100,
        kv_len_bound=None,
        request_window=None if ring else SimpleNamespace(),
        swa_ring_valid_from=torch.zeros(4, dtype=torch.int64) if ring else None,
    )
    with _c4_flags(True):
        plain = ab.build_slot_tables(req_pool_indices=slots, **kw)
    assert plain.full_pages.shape == (4, 17)
    with _c4_flags(True, **MIRROR_ON):
        with slot_metadata.shared_validation():
            got = ab._cached_slot_tables(
                collections.OrderedDict(), req_pool_indices=slots, **kw
            )
    assert ext.STATS["mirror_lookups"] == 1
    _assert_same_tables(got, plain)


def test_memo_key_none_for_meta_fake_and_device_tables():
    """The memo keys host tables NumPy can alias only (device type checked
    before data_ptr()); others fall through to the per-lookup check."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    host = torch.zeros(4, 1024, dtype=torch.int32)
    key = ab._memo_key(host, (1,), 2)
    assert key is not None and key[0] == "cpu" and key[1] == host.data_ptr()
    meta = torch.zeros(4, 1024, dtype=torch.int32, device="meta")
    assert ab._memo_key(meta, (1,), 2) is None
    with FakeTensorMode():
        fake = torch.zeros(4, 1024, dtype=torch.int32)
    assert fake.device.type == "cpu"
    assert ab._memo_key(fake, (1,), 2) is None

    class Dev:
        # A non-CPU tensor stand-in: data_ptr() must never be read.
        device = torch.device("meta")

        def dim(self):
            return 2

        def data_ptr(self):
            raise AssertionError("data_ptr read")

    assert ab._memo_key(Dev(), (1,), 2) is None
    # A meta table through the cache inside a scope: no data_ptr(), the bypass.
    calls = []
    with (
        _c4_flags(True, **MIRROR_ON),
        patch.object(ab, "build_slot_tables", lambda **k: calls.append(1)),
    ):
        with slot_metadata.shared_validation():
            ab._cached_slot_tables(
                collections.OrderedDict(),
                req_pool_indices=torch.tensor([1]),
                **_prep_kw(SimpleNamespace(r2t=meta), request_window=SimpleNamespace()),
            )
    assert calls == [1] and ab._SLOT_TABLE_CACHE_STATS["bypass"] == 1


def test_memo_never_stores_a_stale_dtype_snapshot():
    """An int64 entry that still hits an int32 table (equal values) must not
    leave int64 starts under the int32 memo key: the next backend's miss builds
    its entry from int32 starts."""
    t32 = torch.zeros(4, 1024, dtype=torch.int32)
    t32[1] = torch.arange(1024, dtype=torch.int32) + 5 * PAGE
    t64 = t32.to(torch.int64)
    slots = torch.tensor([1])
    kw = lambda table: _prep_kw(  # noqa: E731
        SimpleNamespace(r2t=table),
        max_context_len=1024,
        kv_len_bound=900,
        request_window=SimpleNamespace(),
    )
    cd, ct = collections.OrderedDict(), collections.OrderedDict()
    with _c4_flags(True, **MIRROR_ON):
        ab._cached_slot_tables(cd, req_pool_indices=slots, **kw(t64))
        with slot_metadata.shared_validation():
            ab._cached_slot_tables(cd, req_pool_indices=slots, **kw(t32))
            assert ab._SLOT_TABLE_CACHE_STATS["hit"] == 1
            memo = slot_metadata.validation_scope()
            stored = [v for k, v in memo.items() if isinstance(k, tuple)]
            assert stored and all(v[0].dtype == torch.int32 for v in stored)
            assert all(v[1][0] == np.dtype(np.int32) for v in stored)
            ab._cached_slot_tables(ct, req_pool_indices=slots, **kw(t32))
    (entry,) = ct.values()
    assert entry.starts.dtype == torch.int32
    assert entry.starts_rows[0] == np.dtype(np.int32)


def test_mirror_ring_zero_columns_and_none():
    """ring_columns 0 is a (B, 0) int32 ring table, as the plain build's
    decode_window_pages(slots, 0) upload; None is no ring table."""
    r2t = torch.zeros(4, 4 * PAGE, dtype=torch.int32)
    t = torch.tensor([2, 1])
    for ring_columns in (0, None):
        out = ext.slot_mirror_tables(
            r2t,
            t.tolist(),
            gathered=2,
            columns=4,
            ratios=ab.LOW_RATIOS,
            page_records=ab.PAGE_RECORDS,
            ring_columns=ring_columns,
        )
        _same_tree("ring0", out, _plain_ref(r2t, t, 2, 4, ring_columns))
    assert out[3] is None


def test_mirror_ring_int32_wrap_matches_plain_build():
    """Ring pages past int32 (here by a huge RING_PAGES): computed in int64 and
    cast, as decode_window_pages(...).to(torch.int32) does; no NumPy overflow."""
    from sglang_tpu.models.deepseek_v41 import request_window as rw

    huge = 1 << 28
    r2t = torch.zeros(SLOTS, 2 * PAGE, dtype=torch.int32)
    t = torch.tensor([3, 11, 9])
    with (
        patch.object(ext, "RING_PAGES", huge),
        patch.object(rw, "RING_PAGES", huge),
        patch.object(ext, "_RING_LANES", {}),
        np.errstate(all="raise"),
    ):
        out = ext.slot_mirror_tables(
            r2t,
            t.tolist(),
            gathered=2,
            columns=2,
            ratios=ab.LOW_RATIOS,
            page_records=ab.PAGE_RECORDS,
            ring_columns=8,
        )
        ref = _plain_ref(r2t, t, 2, 2, 8)
        assert int(ab.decode_window_pages(t, 8).max()) > np.iinfo(np.int32).max
    _same_tree("wrap", out, ref)


# --------------------------------------------------------------------------
# SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN
# --------------------------------------------------------------------------

LEAN_ON = dict(MIRROR_ON, SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN=True)
_DECISIONS = ("hit", "miss", "stale", "written", "bypass")


def _assert_same_uploads_lean(a, b):
    """The upload calls of a step, plain (``a``) vs lean (``b``): equal, except
    that a lean draft prepare which reused its ring table does not upload
    ``swa_pages`` again (every other field: same key order, form, values)."""
    assert len(a) == len(b)
    skipped = 0
    for (pa, ua), (pb, ub) in zip(a, b):
        assert pa == pb
        ka, kb = [k for k, _, _ in ua], [k for k, _, _ in ub]
        if ka != kb:
            assert [k for k in ka if k != "swa_pages"] == kb, (ka, kb)
            ua = [x for x in ua if x[0] != "swa_pages"]
            skipped += 1
        for (k, fa, va), (_, fb, vb) in zip(ua, ub):
            assert fa == fb, k
            if va is not None or vb is not None:
                assert torch.equal(va, vb), k
    return skipped


def _mirror_arrays():
    out = []
    for m in ext._MIRRORS.values():
        out += [m.starts, m.full64, m.full32, *m.index.values()]
    return out


def _assert_lean_pair_runs(off, on, *, device="cpu"):
    """Every step's draft and target tables and metadata bitwise and by form
    (per-runner aliasing included), compared after the whole run (earlier
    outputs kept their values); uploads equal but for reused ring tables,
    each of which is an earlier step's draft ring upload, unwritten."""
    assert len(off) == len(on)
    ring_seen = []
    skipped = 0
    for step_off, step_on in zip(off, on):
        td0, tt0, md0, mt0, up0, _, _ = step_off
        td1, tt1, md1, mt1, up1, _, _ = step_on
        _assert_same_tables(td0, td1)
        _assert_same_tables(tt0, tt1)
        _assert_same_metadata(md0, md1)
        _assert_same_metadata(mt0, mt1)
        n = _assert_same_uploads_lean(up0, up1)
        if n:
            assert any(td1.swa_pages is r for r in ring_seen)
        skipped += n
        if td1.swa_pages is not None:
            ring_seen.append(td1.swa_pages)
        if device == "cpu":
            # Host outputs never alias a mirror.
            leaves = [*_table_leaves(td1).values(), *_table_leaves(tt1).values()]
            for t in leaves:
                for arr in _mirror_arrays():
                    assert not np.shares_memory(t.numpy(), arr)
    return skipped


def _lean_vs_plain(events, *, seed=0, context=MAX_CONTEXT, pack_max=None, flags=None):
    off, s_off = _pair_run(
        events, flags={}, seed=seed, context=context, pack_max=pack_max
    )
    ext.reset_for_tests()
    on, s_on = _pair_run(
        events, flags=flags or LEAN_ON, seed=seed, context=context, pack_max=pack_max
    )
    skipped = _assert_lean_pair_runs(off, on)
    assert [s_on[k] for k in _DECISIONS] == [s_off[k] for k in _DECISIONS]
    return on, skipped


@pytest.mark.parametrize("pack_max", [None, 0], ids=["packed", "unpacked"])
@pytest.mark.parametrize(
    "buckets", [(1, 2, 4, 8, 16), (24, 32)], ids=["small", "large"]
)
@pytest.mark.parametrize("seed", range(6))
def test_lean_randomized_both_runners_bitwise(seed, buckets, pack_max):
    """Random join / leave / reuse / reorder / page-crossing / width sequences:
    lean equals the plain build per runner (tables, metadata, uploads), with
    the same hit / miss / stale decisions."""
    events = _random_events(seed, buckets)
    _, skipped = _lean_vs_plain(events, seed=seed, pack_max=pack_max)
    st = ext.STATS
    assert st["lean_reads"] > 0 and st["lean_checks"] > 0 and st["lean_shared"] > 0
    assert st["lean_fallback"] == 0
    assert skipped == st["lean_ring_reused"]
    if pack_max is None:
        # B x 1024 ring columns <= 65536: always packed, never reused.
        assert st["lean_ring_reused"] == 0


@pytest.mark.parametrize("bucket", [16, 24])
def test_lean_real_width_bitwise(bucket):
    """The c256 width (4096 columns, ring 16384): at 16 rows full_pages packs
    and the ring uploads on its own; at 24 both upload on their own."""
    events = _random_events(7, (bucket,), context=1 << 20, steps=12)
    _, skipped = _lean_vs_plain(events, seed=7, context=1 << 20)
    assert ext.STATS["lean_ring_reused"] > 0 and skipped > 0
    assert ext.STATS["lean_shared"] > 0


_LEAN_EVENTS = [
    ([1000, 300], [3, 5]),
    ([1000, 300], [3, 5]),  # hit
    ([PAGE * 4 + 1, 300], [3, 5]),  # wider gathered, same slots: ring reused
    ([PAGE * 4 + 1, 300], [3, 5]),  # hit
    # Slot 5 gets new pages below the gathered width: stale, reused.
    ([PAGE * 4 + 2, PAGE * 3 + 3], [3, 5]),
    ([PAGE * 4 + 2, PAGE * 3 + 3, 9 * PAGE], [3, 5, 7]),  # a join: ring built
    ("free", 7),
    # Back to (3, 5) one column wider: reused from the cached (3, 5) entry.
    ([PAGE * 5 + 1, PAGE * 3 + 4], [3, 5]),
    ([PAGE * 5 + 1, PAGE * 3 + 4], [5, 3]),  # reorder: other slots, built
]


def test_lean_ring_reuse_and_share_paths():
    on, skipped = _lean_vs_plain(_LEAN_EVENTS, pack_max=0)
    st = ext.STATS
    assert st["lean_ring_reused"] == skipped == 3, st
    assert st["lean_ring_built"] == 3, st
    # One output per verify step ("free" is not one): misses 0, 2, 4, 5, 6, 7.
    rings = [step[0].swa_pages for step in on]
    assert rings[2] is rings[0] and rings[4] is rings[0] and rings[6] is rings[0]
    assert rings[5] is not rings[0] and rings[7] is not rings[0]
    # The target reused the draft's two full_pages takes on every miss step
    # (each runner still uploads its own copy: test_lean_census_both_runners).
    for i in (0, 2, 4, 5, 6, 7):
        assert on[i][1].full_pages is on[i][0].full_pages
    assert st["lean_shared"] == 6


def test_lean_ring_not_reused_when_packed_or_written():
    # Packed ring (default width): never reused.
    _lean_vs_plain(_LEAN_EVENTS)
    assert ext.STATS["lean_ring_reused"] == 0
    assert ext.STATS["lean_ring_built"] > 0
    # A written upload is never reused (and the cache rebuilds it as written).
    ext.reset_for_tests()
    pool = CtxPool()
    draft = _backend(pool, draft=True)
    with _c4_flags(True, **LEAN_ON), patch.object(ab, "_PACK_MAX_NUMEL", 0):
        pool.grow(3, 1000)
        t1, _ = _step(draft, pool, [1000], [3])
        t1.swa_pages.add_(0)  # an in-place write: _version moves
        pool.grow(3, PAGE * 4 + 1)
        t2, _ = _step(draft, pool, [PAGE * 4 + 1], [3])
    assert t2.swa_pages is not t1.swa_pages
    assert ext.STATS["lean_ring_reused"] == 0


def test_lean_alone_bitwise_and_uploads_identical():
    """DRAFT_LEAN without the mirror: only the one-read starts; the uploads and
    device-op streams are those of the plain build."""
    events = _random_events(4, (2, 4, 24), steps=25)
    flags = {"SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN": True}
    off, s_off = _pair_run(events, flags={}, pack_max=0)
    ext.reset_for_tests()
    on, s_on = _pair_run(events, flags=flags, pack_max=0)
    _assert_same_pair_runs(off, on)
    assert [s_on[k] for k in _DECISIONS] == [s_off[k] for k in _DECISIONS]
    assert ext.STATS["lean_reads"] > 0 and ext.STATS["mirror_lookups"] == 0
    assert ext.STATS["lean_ring_reused"] == 0 and ext.STATS["lean_shared"] == 0


def test_lean_read_equals_torch_gather_and_falls_back():
    pool = CtxPool()
    for s in (1, 2, 3):
        pool.grow(s, 3000)
    slots = (1, 3, 0, 0)
    t = torch.tensor(slots)
    for g in (1, 7, 12, 256):
        got = ab._lean_read_starts(pool.r2t, t, slots, g)
        ref = ab._gather_starts(pool.r2t, t, g)
        assert _tensor_form(got) == _tensor_form(ref)
        assert torch.equal(got, ref)
        assert not np.shares_memory(got.numpy(), pool.r2t.numpy())
    # Out of range / a float table / an empty batch: the plain reads.
    assert ab._lean_read_starts(pool.r2t, t, (1, SLOTS), 3) is None
    assert ab._lean_read_starts(pool.r2t, t, (-1,), 3) is None
    assert ab._lean_read_starts(pool.r2t.float(), t, slots, 3) is None
    assert ab._lean_read_starts(pool.r2t, t, (), 3) is None
    assert ext.STATS["lean_fallback"] == 4


@pytest.mark.parametrize("pack_max", [None, 0], ids=["packed", "unpacked"])
def test_lean_census_both_runners(pack_max):
    """Stand-in device, both runners, lean vs mirror-only: the device-op stream
    loses only reused ring uploads (a _to_copy each, plus views), nothing else
    moves; the metadata builds' ops are part of the same stream."""
    events = _LEAN_EVENTS + _random_events(11, (2, 4, 24), steps=14)
    base, _ = _pair_run(
        events, flags=MIRROR_ON, device="meta", ops=True, pack_max=pack_max
    )
    ext.reset_for_tests()
    lean, _ = _pair_run(
        events, flags=LEAN_ON, device="meta", ops=True, pack_max=pack_max
    )
    dropped = 0
    for step_b, step_l in zip(base, lean, strict=True):
        ops_b, ops_l = step_b[5], step_l[5]
        keep_b = [o for o in ops_b if o[0] not in _TRANSFER_AND_VIEW]
        keep_l = [o for o in ops_l if o[0] not in _TRANSFER_AND_VIEW]
        assert keep_l == keep_b
        removed = collections.Counter(ops_b) - collections.Counter(ops_l)
        added = collections.Counter(ops_l) - collections.Counter(ops_b)
        assert not added, added
        assert all(op[0] in _TRANSFER_AND_VIEW for op in removed), removed
        copies = [op for op in removed if op[0] == "aten._to_copy.default"]
        # Only ring-shaped [B, 4 * columns] int32 uploads go.
        for op in copies:
            shape = op[3][2]
            assert shape[1] == 4 * (MAX_CONTEXT // PAGE), op
        dropped += len(copies)
        if not removed:
            assert ops_l == ops_b
        _assert_same_tables(step_b[0], step_l[0], values=False)
        _assert_same_tables(step_b[1], step_l[1], values=False)
        _assert_same_metadata(step_b[2], step_l[2], values=False)
        _assert_same_metadata(step_b[3], step_l[3], values=False)
    assert dropped == ext.STATS["lean_ring_reused"]
    assert (dropped > 0) == (pack_max == 0)


def test_lean_engagement_line(caplog):
    with caplog.at_level("INFO"):
        _pair_run(_LEAN_EVENTS, flags=LEAN_ON, pack_max=0)
    assert "site=slot_table_draft_lean used=True" in caplog.text


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
