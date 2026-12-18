"""CPU tests: lean decoder-replay tail metadata. The decoder-replay tail of an
extend reuses the main tables' index pages, and a rank whose tail keeps no row
serves its constant request-window SWA table and page moves from a per-shape
upload cache. Every metadata field, tail included, must equal the plain build
(tail tables rebuilt, window table built every time)."""

import contextlib
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.overrides import TorchFunctionMode

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import attention_backend as ab
from sglang_tpu.models.deepseek_v41 import request_window as rw
from sglang_tpu.models.deepseek_v41.decoder_replay import (
    decoder_rows_bucket,
    plan_decoder_rows,
)

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

NUM_SLOTS = 9
MAX_CTX = 1 << 18  # B = 64: SWA and index tables past the pack threshold; B = 4: packed
BS = 64
T = 2048
WINDOW = SimpleNamespace(
    workspace_first_page=rw.RESERVED_PAGES + rw.RING_PAGES * NUM_SLOTS,
    workspace_pages=rw._workspace_pages(
        num_slots=NUM_SLOTS, chunk_tokens=16384, batch_rows=BS
    ),
    plan_requests=NUM_SLOTS - 1,
)
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _serving_state():
    # The recipe's row rule (a mid-prompt chunk keeps no decoder row), and the
    # state after on_warmup_complete (freeze_compiled_rows), when the zero-row
    # cache serves. A clean cache and counters around every test.
    frozen = ab._COMPILED_ROWS_STATE[0]
    ab._COMPILED_ROWS_STATE[0] = True
    ab._reset_tail_metadata_lean()
    try:
        with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
            yield
    finally:
        ab._COMPILED_ROWS_STATE[0] = frozen
        ab._reset_tail_metadata_lean()


def _req_to_token():
    r2t = torch.zeros(NUM_SLOTS, MAX_CTX, dtype=torch.int32)
    for s in range(1, NUM_SLOTS):
        r2t[s] = torch.arange(MAX_CTX, dtype=torch.int32) + 256 * 1024 * s
    return r2t


R2T = _req_to_token()


def _batch(prefix, extend, kind, *, slot=3, bs=BS, num_tokens=T):
    """kind: pending | terminal | peer (pending; a DP peer is terminal, so the
    shared decoder bucket is 128 while this rank keeps no decoder row)."""
    end = prefix + extend
    fill = end if kind == "terminal" else end + 5000
    pos = torch.zeros(num_tokens, dtype=torch.int64)
    pos[:extend] = torch.arange(prefix, end)
    loc = torch.zeros(num_tokens, dtype=torch.int64)
    loc[:extend] = R2T[slot, prefix:end].to(torch.int64)
    slots = torch.zeros(bs, dtype=torch.int64)
    slots[0] = slot
    ext = [extend] + [0] * (bs - 1)
    plan = plan_decoder_rows(
        starts=[prefix], extend_lens=[extend], fill_lens=[fill], floors=[0]
    )
    bucket = decoder_rows_bucket(plan.num_rows, num_tokens)
    if kind == "peer":
        bucket = 128
    seq = torch.zeros(bs, dtype=torch.int64)
    seq[0] = end
    return SimpleNamespace(
        batch_size=bs,
        positions=pos,
        out_cache_loc=loc,
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=ext,
        extend_prefix_lens_cpu=[prefix] + [0] * (bs - 1),
        extend_seq_lens=torch.tensor(ext),
        req_pool_indices=slots,
        req_pool_indices_cpu=slots,
        seq_lens_cpu=seq,
        encoder_swa_row_floor=None,
        encoder_swa_compress_rows=None,
        decoder_fill_lens=[fill] + [0] * (bs - 1),
        decoder_rows_bucket=bucket,
        decoder_replay_warmup=False,
        spec_info=None,
    )


def _build(fb, *, low_ratios=ab.LOW_RATIOS, decoder_low_ratios=(1,), window=WINDOW):
    return ab.build_forward_metadata(
        fb,
        req_to_token=R2T,
        full_to_swa_index_mapping=None,
        request_window=window,
        swa_ring_valid_from=None,
        max_context_len=MAX_CTX,
        low_ratios=low_ratios,
        device=CPU,
        decoder_replay=True,
        decoder_low_ratios=decoder_low_ratios,
    )


@contextlib.contextmanager
def _lean(on: bool):
    """Off: the plain build (no index-page reuse, no zero-row window cache)."""
    with contextlib.ExitStack() as stack:
        if not on:
            stack.enter_context(
                patch.object(ab, "_tail_reuses_index_pages", lambda *a: False)
            )
            stack.enter_context(
                patch.object(ab, "_zero_row_window", lambda *a, **k: None)
            )
        ab._reset_tail_metadata_lean()
        try:
            yield
        finally:
            ab._reset_tail_metadata_lean()


def _leaves(md, prefix=""):
    out = []
    for name in ab._METADATA_INPUT_FIELDS:
        x = getattr(md, name, None)
        if isinstance(x, torch.Tensor):
            out.append((prefix + name, x))
        elif isinstance(x, dict):
            for r, meta in x.items():
                for fn, t in zip(meta._fields, meta):
                    out.append((f"{prefix}{name}.{r}.{fn}", t))
        elif isinstance(x, (ab.WindowPlan, ab.WindowPageMoves)):
            out.append((f"{prefix}{name}.kind={type(x).__name__}", None))
            for fn, t in zip(x._fields, x):
                out.append((f"{prefix}{name}.{fn}", t))
        elif isinstance(x, ab.DSV41TPUForwardMetadata):
            out += _leaves(x, prefix + name + ".")
        elif x is not None:
            out.append((f"{prefix}{name}={x!r}", None))
    out.append((f"{prefix}tail_rows={md.tail_rows!r}", None))
    return out


def _assert_same(a, b):
    la, lb = _leaves(a), _leaves(b)
    assert [n for n, _ in la] == [n for n, _ in lb]
    for (n, x), (_, y) in zip(la, lb):
        if x is None:
            continue
        assert x.dtype == y.dtype and x.shape == y.shape, n
        assert torch.equal(x, y), n


def _arms(seed, n=24):
    rng = random.Random(seed)
    arms = []
    for _ in range(n):
        prefix = rng.choice([0, 256 * rng.randrange(1, 300), rng.randrange(1, 70000)])
        extend = rng.choice([2048, 1792, 2000, 1800, rng.randrange(1, 2049)])
        extend = min(extend, MAX_CTX - prefix - 1)
        arms.append(
            (
                prefix,
                extend,
                rng.choice(["pending", "terminal", "peer"]),
                rng.randrange(1, NUM_SLOTS),
            )
        )
    # Every kind at an aligned and a ragged end.
    for kind in ("pending", "terminal", "peer"):
        arms += [(10240, 2048, kind, 2), (10240, 2000, kind, 5)]
    return arms


def test_flag_on_matches_off_bitwise():
    for moves in (False, True):
        for packed in (False, True):
            with (
                tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves),
                tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(packed),
            ):
                arms = _arms(seed=int(moves) * 2 + int(packed))
                with _lean(False):
                    ref = [_build(_batch(p, n, k, slot=s)) for p, n, k, s in arms]
                with _lean(True):
                    # Twice: the second pass serves the zero-row tails from the cache.
                    for _ in range(2):
                        for (p, n, k, s), want in zip(arms, ref):
                            _assert_same(want, _build(_batch(p, n, k, slot=s)))
                    stats = dict(ab._TAIL_LEAN_STATS)
                peers = sum(k == "peer" for *_, k, _s in arms)
                assert stats["tail_tables_reused"] == 2 * sum(
                    k != "pending" for _, _, k, _s in arms
                )
                assert stats["peer_zero_row_cache_hits"] == 2 * peers - 1
                assert stats["misses"] == 1


def test_small_table_keeps_the_packed_layout():
    """A table small enough to be a view of the packed upload is not cached."""
    small = SimpleNamespace(**{**vars(WINDOW)})
    with tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(True):
        with _lean(False):
            ref = _build(_batch(0, 100, "peer", bs=4, num_tokens=512), window=small)
        with _lean(True):
            got = _build(_batch(0, 100, "peer", bs=4, num_tokens=512), window=small)
            assert ab._TAIL_LEAN_STATS["bypass"] == 1
            assert ab._TAIL_LEAN_STATS["misses"] == 0
    _assert_same(ref, got)


def test_cache_invalidation_in_place_write_and_shape_change():
    with _lean(False):
        ref = _build(_batch(4096, 2048, "peer"))
    with _lean(True):
        first = _build(_batch(4096, 2048, "peer"))
        cached = first.tail.swa_pages
        assert _build(_batch(9000, 2000, "peer")).tail.swa_pages is cached
        assert ab._TAIL_LEAN_STATS["peer_zero_row_cache_hits"] == 1
        cached[0, 0] = 7  # an in-place write moves _version: the entry rebuilds
        got = _build(_batch(4096, 2048, "peer"))
        assert ab._TAIL_LEAN_STATS["stale"] == 1
        assert got.tail.swa_pages is not cached
        _assert_same(ref, got)
        _build(_batch(4096, 1000, "peer", bs=48))  # another batch shape: a miss
        assert ab._TAIL_LEAN_STATS["misses"] == 3


def test_decoder_ratio_missing_from_main_tables_rebuilds():
    with _lean(False):
        ref = _build(
            _batch(0, 2000, "terminal"), low_ratios=(2,), decoder_low_ratios=(1,)
        )
    with _lean(True):
        got = _build(
            _batch(0, 2000, "terminal"), low_ratios=(2,), decoder_low_ratios=(1,)
        )
        assert ab._TAIL_LEAN_STATS["tail_tables_rebuilt"] == 1
        assert ab._TAIL_LEAN_STATS["tail_tables_reused"] == 0
    _assert_same(ref, got)


def test_tail_shares_main_index_pages():
    with _lean(True):
        md = _build(_batch(0, 2000, "terminal"))
    assert md.tail.low_ratio[1].index_pages is md.low_ratio[1].index_pages
    assert md.tail.full_pages is md.full_pages


class _Uploads(TorchFunctionMode):
    """Host-to-device copies (``.to`` with a device), the CPU stand-in for H2D."""

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(func, "__name__", "") == "to" and (
            "device" in kwargs or any(isinstance(a, torch.device) for a in args[1:])
        ):
            self.n += 1
        return func(*args, **kwargs)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("lift", [False, True])
@pytest.mark.parametrize("bs", [64, 4])
def test_census_same_structure_fewer_uploads(packed, lift, bs):
    """Same pytree (lifted packed bases and view specs included), shapes and
    dtypes as flag off: the direct-compile specialization key. At B = 4 the
    tables are views of the packed upload, so neither lean path engages."""
    from jax import tree_util

    counts = {}
    shapes = {}
    stats = {}
    with (
        tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(packed),
        tpu_envs.SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS.override(lift),
    ):
        for on in (False, True):
            with _lean(on):
                for kind in ("terminal", "peer"):
                    _build(_batch(0, 2048, kind, bs=bs))  # fill the cache
                    mode = _Uploads()
                    with mode:
                        md = _build(_batch(256, 2000, kind, bs=bs))
                    counts[(on, kind)] = mode.n
                    leaves, tree = tree_util.tree_flatten(md)
                    shapes[(on, kind)] = (
                        str(tree),
                        [
                            (tuple(x.shape), x.dtype)
                            for x in leaves
                            if hasattr(x, "shape")
                        ],
                    )
                stats[on] = dict(ab._TAIL_LEAN_STATS)
    for kind in ("terminal", "peer"):
        assert shapes[(False, kind)] == shapes[(True, kind)], kind
        assert counts[(True, kind)] <= counts[(False, kind)], counts
    small_and_packed = packed and bs == 4
    if small_and_packed:
        assert stats[True]["tail_tables_reused"] == 0
        assert stats[True]["peer_zero_row_cache_hits"] == 0
        assert counts[(True, "peer")] == counts[(False, "peer")]
    else:
        assert stats[True]["tail_tables_reused"] == 4
        assert stats[True]["peer_zero_row_cache_hits"] == 1
        for kind in ("terminal", "peer"):
            assert counts[(True, kind)] < counts[(False, kind)], counts
        # Peer tails also skip the SWA table and the page-move uploads.
        assert counts[(True, "peer")] < counts[(True, "terminal")], counts


def test_cache_key_transitions_without_reset():
    """One cache across switches the cached value depends on: page moves, plan
    rows, int32 plan upload (SPEC_DEVICE_ROWS), workspace base page."""
    other_rows = SimpleNamespace(**{**vars(WINDOW), "plan_requests": 3})
    other_base = SimpleNamespace(**{**vars(WINDOW), "workspace_first_page": 80})
    steps = [
        (False, False, WINDOW),
        (True, False, WINDOW),
        (False, True, WINDOW),
        (False, False, other_rows),
        (True, False, other_rows),
        (False, False, other_base),
        (False, False, WINDOW),
    ]
    refs = []
    for moves, int32_plan, window in steps:
        with (
            tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves),
            tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.override(int32_plan),
            _lean(False),
        ):
            refs.append(_build(_batch(512, 2000, "peer"), window=window))
    with _lean(True):
        for (moves, int32_plan, window), ref in zip(steps, refs):
            with (
                tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves),
                tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.override(int32_plan),
            ):
                _assert_same(ref, _build(_batch(512, 2000, "peer"), window=window))
        assert ab._TAIL_LEAN_STATS["misses"] == 6
        assert ab._TAIL_LEAN_STATS["peer_zero_row_cache_hits"] == 1


@pytest.mark.parametrize("moves", [False, True])
def test_in_place_write_to_each_plan_tensor_rebuilds(moves):
    with tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves):
        with _lean(False):
            ref = _build(_batch(4096, 2048, "peer"))
        with _lean(True):
            plan = _build(_batch(4096, 2048, "peer")).tail.swa_window_plan
            for i, field in enumerate(plan._fields):
                served = _build(_batch(4096, 2048, "peer")).tail.swa_window_plan
                served[i].add_(5)  # values and _version move
                got = _build(_batch(4096, 2048, "peer"))
                _assert_same(ref, got)
            assert ab._TAIL_LEAN_STATS["stale"] == len(plan._fields)


def test_no_cross_step_aliasing():
    """A forward's inputs keep their values while later forwards build: the
    cached constants are never written, and no per-forward field is a view of
    them (TPU uploads are fresh buffers; on CPU the uploads alias host tensors)."""
    with _lean(True):
        md = _build(_batch(1024, 2048, "peer"))
        snap = [(n, None if t is None else t.clone()) for n, t in _leaves(md)]
        for p, n, k in ((0, 2000, "terminal"), (5000, 1800, "peer"), (300, 7, "peer")):
            _build(_batch(p, n, k))
        for (name, want), (_, t) in zip(snap, _leaves(md)):
            if want is not None:
                assert torch.equal(want, t), name
        cached = {
            md.tail.swa_pages.untyped_storage().data_ptr(),
            *(t.untyped_storage().data_ptr() for t in md.tail.swa_window_plan),
        }
        for name, t in _leaves(md):
            if t is None or name in (
                "tail.swa_pages",
                *(f"tail.swa_window_plan.{f}" for f in md.tail.swa_window_plan._fields),
            ):
                continue
            assert t.untyped_storage().data_ptr() not in cached, name


def _fails(test, **kw):
    try:
        test(**kw)
    except AssertionError:
        return True
    return False


def test_guard_mutation_is_caught():
    """Break the _version guard (all of it, or the plan part only): the in-place
    write tests must then fail."""
    orig = ab._zero_row_versions
    try:
        ab._zero_row_versions = lambda pages, plan: ()
        assert _fails(test_cache_invalidation_in_place_write_and_shape_change)
        ab._zero_row_versions = lambda pages, plan: (pages._version,)
        for moves in (False, True):
            assert _fails(test_in_place_write_to_each_plan_tensor_rebuilds, moves=moves)
    finally:
        ab._zero_row_versions = orig
        ab._reset_tail_metadata_lean()


def test_warmup_tail_is_not_cached():
    fb = _batch(0, 2048, "peer")
    fb.decoder_replay_warmup = True
    with _lean(False):
        ref = _build(fb)
    with _lean(True):
        got = _build(fb)
        assert ab._TAIL_LEAN_STATS["misses"] == 0
        assert ab._TAIL_LEAN_STATS["peer_zero_row_cache_hits"] == 0
    _assert_same(ref, got)


def test_window_plan_none_is_cached_without_plan():
    """A zero-row window whose host build returns no plan (the non-extend / ring
    branches of _window_swa_table) caches the table alone, versioned alone."""
    orig = ab._window_swa_table

    def no_plan(**kw):
        pages, _ = orig(**kw)
        return pages, None

    ab._window_swa_table = no_plan
    try:
        with _lean(False):
            ref = _build(_batch(2048, 2000, "peer"))
        with _lean(True):
            first = _build(_batch(2048, 2000, "peer"))
            second = _build(_batch(4096, 1800, "peer"))
            assert ab._TAIL_LEAN_STATS["misses"] == 1
            assert ab._TAIL_LEAN_STATS["peer_zero_row_cache_hits"] == 1
            assert second.tail.swa_window_plan is None
            assert second.tail.swa_pages is first.tail.swa_pages
            first.tail.swa_pages.add_(0)  # moves _version only
            _build(_batch(2048, 2000, "peer"))
            assert ab._TAIL_LEAN_STATS["stale"] == 1
    finally:
        ab._window_swa_table = orig
    _assert_same(ref, first)


def test_page_moves_off_bitwise_with_a_cache_hit():
    with tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(False):
        with _lean(False):
            refs = [_build(_batch(p, 2000, "peer")) for p in (0, 70000)]
        with _lean(True):
            got = [_build(_batch(p, 2000, "peer")) for p in (0, 70000)]
            assert ab._TAIL_LEAN_STATS["misses"] == 1
            assert ab._TAIL_LEAN_STATS["peer_zero_row_cache_hits"] == 1
    assert isinstance(got[1].tail.swa_window_plan, ab.WindowPlan)
    for want, have in zip(refs, got):
        _assert_same(want, have)


def test_startup_builds_bypass_the_cache():
    """Before on_warmup_complete (freeze_compiled_rows) every zero-row tail builds
    as with the env off: precompile, dummy and warmup batches never fill it."""
    ab._COMPILED_ROWS_STATE[0] = False
    with _lean(False):
        ref = _build(_batch(0, 2048, "peer"))
    with _lean(True):
        got = _build(_batch(0, 2048, "peer"))
        assert ab._TAIL_LEAN_STATS["warmup"] == 1
        assert ab._TAIL_LEAN_STATS["misses"] == 0
        assert not ab._ZERO_ROW_WINDOWS
        ab.freeze_compiled_rows()
        _build(_batch(0, 2048, "peer"))
        assert ab._TAIL_LEAN_STATS["misses"] == 1
    _assert_same(ref, got)


def test_first_counters_line_shows_the_window_miss(caplog):
    import logging

    with caplog.at_level(logging.INFO, logger=ab.logger.name), _lean(True):
        _build(_batch(0, 2048, "peer"))
    lines = [
        r.getMessage()
        for r in caplog.records
        if "tail_tables_reused=" in r.getMessage()
    ]
    assert lines and "misses=1" in lines[0], lines


@pytest.mark.parametrize("moves", [False, True])
@pytest.mark.parametrize("requests", [None, 5])
def test_zero_count_rows_are_constant(moves, requests):
    """extend_window_pages: a row with no count gets an all-zero table row, and
    with every count zero the table and the plan are the same whatever the slots,
    first positions and floors (the committed ring state is not an input)."""
    rng = torch.Generator().manual_seed(7)
    columns = 2048

    def draw(counts):
        b = counts.shape[0]
        return rw.extend_window_pages(
            slots=torch.randint(0, NUM_SLOTS, (b,), generator=rng),
            first=torch.randint(0, columns * 64 - 4096, (b,), generator=rng),
            counts=counts,
            minimum=torch.randint(0, 100000, (b,), generator=rng),
            columns=columns,
            base_page=WINDOW.workspace_first_page,
            capacity_pages=10**6,
            requests=requests,
        )

    with tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves):
        ref_pages, ref_plan = draw(torch.zeros(BS, dtype=torch.int64))
        assert not bool(ref_pages.any())
        for _ in range(20):
            pages, plan = draw(torch.zeros(BS, dtype=torch.int64))
            assert torch.equal(pages, ref_pages)
            assert type(plan) is type(ref_plan)
            for a, b in zip(plan, ref_plan):
                assert a.dtype == b.dtype and torch.equal(a, b)
        for _ in range(20):
            counts = torch.randint(0, 200, (BS,), generator=rng)
            counts[torch.rand(BS, generator=rng) < 0.5] = 0
            pages, _ = draw(counts)
            assert not bool(pages[counts == 0].any())


def test_ring_argument_changes_swa_pages_only():
    full = ab._full_page_table(
        R2T, torch.tensor([3, 0, 5, 0]), ab._full_page_columns(MAX_CTX)
    )
    kw = dict(
        req_pool_indices=torch.tensor([3, 0, 5, 0]),
        full_pages=full,
        full_pages_device=None,
        uses_window=True,
        full_to_swa_index_mapping=None,
        low_ratios=(1, 2),
        device=CPU,
    )
    ring, plain = ab._slot_tables(ring=True, **kw), ab._slot_tables(ring=False, **kw)
    assert list(ring.index_pages) == list(plain.index_pages) == [1, 2]
    for r in (1, 2):
        assert torch.equal(ring.index_pages[r], plain.index_pages[r])
    assert ring.swa_pages is not None and plain.swa_pages is None


def test_index_pages_keep_the_decoder_ratio_order():
    with _lean(False):
        ref = _build(
            _batch(0, 2000, "terminal"), low_ratios=(1, 2), decoder_low_ratios=(2, 1)
        )
    with _lean(True):
        got = _build(
            _batch(0, 2000, "terminal"), low_ratios=(1, 2), decoder_low_ratios=(2, 1)
        )
        assert ab._TAIL_LEAN_STATS["tail_tables_reused"] == 1
    assert list(ref.tail.low_ratio) == list(got.tail.low_ratio) == [2, 1]
    for r in (1, 2):
        assert got.tail.low_ratio[r].index_pages is got.low_ratio[r].index_pages
    _assert_same(ref, got)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
