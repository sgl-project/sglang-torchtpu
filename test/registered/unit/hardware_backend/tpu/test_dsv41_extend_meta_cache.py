"""CPU tests: DeepSeek-V4.1 extend host metadata (extend_host_rows.py).

SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE (A), _EXTEND_HOST_ROWS (B) and
_IDLE_EXTEND_METADATA (C) must give every metadata field (tail included) bitwise
equal to the plain build, on every chunk of simulated serving: multi-chunk
prompts, multi-request extends, retract / abort / slot reuse, prefix hits,
evicted and corrupted page starts, all-padding DP peers, page moves and packing
on and off, terminal chunks with decoder tails. The uploads (keys, dtypes,
shapes, packing) and the leaves' tensor forms must be the plain build's too: the
compiled programs key on them. This is CPU evidence only: TPU warmup ->
serving with each flag on is still needed to show no new compile."""

import collections
import contextlib
import random
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import attention_backend as ab
from sglang_tpu.models.deepseek_v41 import extend_host_rows as ext
from sglang_tpu.models.deepseek_v41 import memory_pool as mp
from sglang_tpu.models.deepseek_v41 import request_window as rw
from sglang_tpu.models.deepseek_v41.decoder_replay import (
    decoder_rows_bucket,
    plan_decoder_rows,
)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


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


CPU = torch.device("cpu")
PAGE = 256
FLAGS = (
    tpu_envs.SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE,
    tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_ROWS,
    tpu_envs.SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA,
)


@pytest.fixture(autouse=True)
def _serving_state():
    frozen = ab._COMPILED_ROWS_STATE[0]
    ab._COMPILED_ROWS_STATE[0] = True
    ab._reset_tail_metadata_lean()
    ext.reset_for_tests()
    try:
        with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
            yield
    finally:
        ab._COMPILED_ROWS_STATE[0] = frozen
        ab._reset_tail_metadata_lean()
        ext.reset_for_tests()


@contextlib.contextmanager
def _flags(a=False, b=False, c=False):
    with contextlib.ExitStack() as stack:
        for env, on in zip(FLAGS, (a, b, c)):
            stack.enter_context(env.override(on))
        yield


def test_constants_match_the_pool():
    assert ext.FULL_PAGE_TOKENS == mp.FULL_PAGE_TOKENS
    assert ext.SWA_PAGE_TOKENS == mp.SWA_PAGE_TOKENS == rw.SWA_PAGE_TOKENS
    assert ext.WINDOW_TOKENS == rw.WINDOW_TOKENS
    assert ext.RING_PAGES == rw.RING_PAGES
    assert ext.RESERVED_PAGES == rw.RESERVED_PAGES
    assert ext.PAGE_MOVES == rw.PAGE_MOVES


def test_flags_default_off():
    for env in FLAGS:
        assert env.get() is False


# -----------------------------------------------------------------------------
# A serving simulator: a page allocator writing req_to_token, requests, chunks.
# -----------------------------------------------------------------------------


class Sim:
    def __init__(self, *, slots=9, max_ctx=1 << 16, seed=0):
        self.rng = random.Random(seed)
        self.max_ctx = max_ctx
        self.slots = slots
        # Junk from "previous owners" everywhere: unwritten entries are not 0.
        g = torch.Generator().manual_seed(seed)
        self.r2t = torch.randint(0, 1 << 24, (slots, max_ctx), generator=g).to(
            torch.int32
        )
        self.r2t[0].zero_()  # the reserved padding row
        self.free_pages = list(range(1, slots * max_ctx // PAGE * 2))
        self.rng.shuffle(self.free_pages)
        self.reqs = {}
        self.next_id = 0

    def new_request(self, slot, prompt_len, donor=None, hit_pages=0):
        """A request in ``slot``; ``donor`` shares its first ``hit_pages`` pages
        (a radix prefix hit: same page ids)."""
        req = dict(id=self.next_id, slot=slot, prompt=prompt_len, done=0, pages=[])
        self.next_id += 1
        if donor is not None and hit_pages:
            req["pages"] = list(donor["pages"][:hit_pages])
            n = hit_pages * PAGE
            self.r2t[slot, :n] = self.r2t[donor["slot"], :n]
            req["done"] = n
        self.reqs[req["id"]] = req
        return req

    def alloc(self, req, n):
        slot, start = req["slot"], req["done"]
        for pos in range(start, start + n):
            p = pos // PAGE
            while p >= len(req["pages"]):
                req["pages"].append(self.free_pages.pop())
        pos = torch.arange(start, start + n)
        pages = torch.tensor(req["pages"], dtype=torch.int64)[pos // PAGE]
        self.r2t[slot, start : start + n] = (pages * PAGE + pos % PAGE).to(torch.int32)

    def batch(self, items, *, bs=4, num_tokens=1024, peer_bucket=None):
        """items: [(req, n)] in batch order; allocates each request's n rows."""
        pos = torch.zeros(num_tokens, dtype=torch.int64)
        loc = torch.zeros(num_tokens, dtype=torch.int64)
        slots = torch.zeros(bs, dtype=torch.int64)
        ext_lens, prefix, seq, fill = [0] * bs, [0] * bs, [0] * bs, [0] * bs
        off = 0
        starts, lens, fills = [], [], []
        for i, (req, n) in enumerate(items):
            self.alloc(req, n)
            p = req["done"]
            pos[off : off + n] = torch.arange(p, p + n)
            loc[off : off + n] = self.r2t[req["slot"], p : p + n].to(torch.int64)
            slots[i] = req["slot"]
            ext_lens[i], prefix[i], seq[i], fill[i] = n, p, p + n, req["prompt"]
            starts.append(p)
            lens.append(n)
            fills.append(req["prompt"])
            req["done"] += n
            off += n
        assert off <= num_tokens
        if items:
            plan = plan_decoder_rows(
                starts=starts, extend_lens=lens, fill_lens=fills, floors=[0] * len(lens)
            )
            bucket = decoder_rows_bucket(max(plan.num_rows, 0), num_tokens)
        else:
            bucket = 0
        if peer_bucket is not None:
            bucket = peer_bucket
        return SimpleNamespace(
            batch_size=bs,
            positions=pos,
            out_cache_loc=loc,
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=ext_lens,
            extend_prefix_lens_cpu=prefix,
            extend_seq_lens=torch.tensor(ext_lens),
            req_pool_indices=slots,
            req_pool_indices_cpu=slots,
            seq_lens_cpu=torch.tensor(seq, dtype=torch.int64),
            encoder_swa_row_floor=None,
            encoder_swa_compress_rows=None,
            decoder_fill_lens=fill,
            decoder_rows_bucket=bucket,
            decoder_replay_warmup=False,
            spec_info=None,
        )

    def peer_batch(self, live_tokens, *, bs=4, num_tokens=1024, bucket=0):
        """An idle DP rank's dummy extend (materialize_dp_idle_extend), padded:
        one request in pool row 0 spanning the busiest rank's live tokens."""
        pos = torch.zeros(num_tokens, dtype=torch.int64)
        pos[:live_tokens] = torch.arange(live_tokens)
        ext_lens = [live_tokens] + [0] * (bs - 1)
        return SimpleNamespace(
            batch_size=bs,
            positions=pos,
            out_cache_loc=torch.zeros(num_tokens, dtype=torch.int64),
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=ext_lens,
            extend_prefix_lens_cpu=[0] * bs,
            extend_seq_lens=torch.tensor(ext_lens),
            req_pool_indices=torch.zeros(bs, dtype=torch.int64),
            req_pool_indices_cpu=torch.zeros(bs, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(ext_lens, dtype=torch.int64),
            encoder_swa_row_floor=None,
            encoder_swa_compress_rows=None,
            decoder_fill_lens=[0] * bs,
            decoder_rows_bucket=bucket,
            decoder_replay_warmup=False,
            spec_info=None,
        )

    def window(self, *, num_tokens=1024, bs=4, trim=True):
        return SimpleNamespace(
            workspace_first_page=rw.RESERVED_PAGES + rw.RING_PAGES * self.slots,
            workspace_pages=rw._workspace_pages(
                num_slots=self.slots, chunk_tokens=num_tokens, batch_rows=bs
            ),
            plan_requests=(self.slots - 1) if trim else None,
        )


def _build(sim, fb, window, *, decoder_low_ratios=(1,), replay=True):
    return ab.build_forward_metadata(
        fb,
        req_to_token=sim.r2t,
        full_to_swa_index_mapping=None,
        request_window=window,
        swa_ring_valid_from=None,
        max_context_len=sim.max_ctx,
        low_ratios=ab.LOW_RATIOS,
        device=CPU,
        decoder_replay=replay,
        decoder_low_ratios=decoder_low_ratios,
    )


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


def _form(t):
    """What a compiled program keys a graph input on: dtype, shape, strides, and
    for a view of a packed upload its base buffer's shape and its offset."""
    base = t._base
    return (
        t.dtype,
        tuple(t.shape),
        t.stride(),
        t.storage_offset(),
        None if base is None else (base.dtype, tuple(base.shape)),
    )


def _forms_with_bases(md):
    """Leaf forms plus which leaves share one base buffer (by first-seen index):
    lift_views turns each distinct base into one program argument."""
    bases, out = {}, []
    for n, t in _leaves(md):
        if t is None:
            continue
        b = t._base if t._base is not None else t
        out.append((n, _form(t), bases.setdefault(id(b), len(bases))))
    return out


def _assert_same(want, got):
    lw, lg = _leaves(want), _leaves(got)
    assert [n for n, _ in lw] == [n for n, _ in lg]
    for (n, x), (_, y) in zip(lw, lg):
        if x is None:
            continue
        assert x.dtype == y.dtype and x.shape == y.shape, n
        assert torch.equal(x, y), n
        assert _form(x) == _form(y), n
    assert _forms_with_bases(want) == _forms_with_bases(got)


def _pair(sim, make_fb, window, flags, **kw):
    """The plain build and the flagged build of the same forward (the flagged
    build first: its caches carry state across forwards; the plain one does not
    touch them). ``make_fb`` builds the batch, allocating once."""
    fb = make_fb()
    with _flags(*flags):
        got = _build(sim, fb, window, **kw)
    with _flags():
        want = _build(sim, fb, window, **kw)
    _assert_same(want, got)
    return got


ALL = (True, True, True)
ARMS = [
    (True, False, False),
    (False, True, False),
    (False, False, True),
    ALL,
]


# -----------------------------------------------------------------------------
# End to end: every chunk bitwise
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("flags", ARMS)
@pytest.mark.parametrize("moves,packed", [(False, False), (True, True), (True, False)])
def test_multi_chunk_multi_request_serving(flags, moves, packed):
    with (
        tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves),
        tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(packed),
    ):
        sim = Sim(seed=int(moves) * 2 + int(packed))
        window = sim.window()
        rng = sim.rng
        # Prompts of several chunks (ragged ends), two running together.
        a = sim.new_request(1, 5000)
        b = sim.new_request(2, 2900)
        c = sim.new_request(3, 1700)
        steps = 0
        while any(r["done"] < r["prompt"] for r in (a, b, c)):
            live = [r for r in (a, b, c) if r["done"] < r["prompt"]]
            rng.shuffle(live)
            budget, items = 1024, []
            for r in live[: rng.choice([1, 2, 3])]:
                n = min(
                    r["prompt"] - r["done"], budget, rng.choice([1024, 600, 256, 77])
                )
                if n <= 0:
                    continue
                items.append((r, n))
                budget -= n
            _pair(sim, lambda: sim.batch(items), window, flags)
            steps += 1
            # A DP peer forward between chunks (all padding), both buckets.
            for bucket in (0, 128):
                _pair(
                    sim,
                    lambda: sim.peer_batch(rng.randrange(1, 1025), bucket=bucket),
                    window,
                    flags,
                )
        assert steps >= 5
        if flags[0]:
            assert ext.STATS["slot_rows_patched"] > 0 and ext.STATS["slot_rows_hit"] > 0
        if flags[1]:
            assert ext.STATS["host_rows"] > 0
        if flags[2]:
            assert ext.STATS["idle_hit"] > 0


@pytest.mark.parametrize("flags", ARMS)
def test_retract_abort_slot_reuse_prefix_hit(flags):
    sim = Sim(seed=7)
    window = sim.window()
    a = sim.new_request(4, 3000)
    _pair(sim, lambda: sim.batch([(a, 1024)]), window, flags)
    _pair(sim, lambda: sim.batch([(a, 1024)]), window, flags)
    # Retract a mid-prefill; slot 4 goes to a new request whose pages differ
    # (only its own prefix is rewritten; the rest of the row keeps a's stale
    # entries), a is re-admitted in slot 5 from scratch.
    del sim.reqs[a["id"]]
    b = sim.new_request(4, 2000)
    _pair(sim, lambda: sim.batch([(b, 700)]), window, flags)
    a2 = sim.new_request(5, 3000)
    _pair(sim, lambda: sim.batch([(a2, 1024), (b, 0)][:1]), window, flags)
    # Abort b; slot 4 reused by c with a radix prefix hit on a2's first 3 pages
    # (ragged first chunk after the hit), batched with a2's next chunk.
    del sim.reqs[b["id"]]
    c = sim.new_request(4, 2500, donor=a2, hit_pages=3)
    _pair(sim, lambda: sim.batch([(c, 333), (a2, 512)]), window, flags)
    _pair(sim, lambda: sim.batch([(a2, 1024)]), window, flags)
    _pair(sim, lambda: sim.batch([(c, 1024)]), window, flags)
    # Terminal chunks (decoder tails with rows).
    _pair(sim, lambda: sim.batch([(a2, a2["prompt"] - a2["done"])]), window, flags)
    _pair(sim, lambda: sim.batch([(c, c["prompt"] - c["done"])]), window, flags)


@pytest.mark.parametrize("flags", ARMS)
def test_evicted_and_corrupted_page_starts(flags):
    """A finished slot's entries rewritten by an eviction, and a running request's
    frozen page starts rewritten behind the cache's back (a missed invalidation):
    the per-lookup start comparison serves the new values."""
    sim = Sim(seed=11)
    window = sim.window()
    a = sim.new_request(2, 3600)
    d = sim.new_request(6, 600)
    for _ in range(2):
        _pair(sim, lambda: sim.batch([(a, 1024)]), window, flags)
    _pair(sim, lambda: sim.batch([(d, 600)]), window, flags)
    # Eviction of d's (finished) pages: its row is rewritten by the pool.
    sim.r2t[6, :1024] = torch.randint(0, 1 << 20, (1024,)).to(torch.int32)
    # Corruption of a's frozen columns (pages 0 and 3, a whole page and one start).
    sim.r2t[2, 0:PAGE] += 7 * PAGE
    sim.r2t[2, 3 * PAGE] += PAGE
    _pair(
        sim,
        lambda: sim.batch([(a, 600), (sim.new_request(6, 400), 400)]),
        window,
        flags,
    )
    _pair(sim, lambda: sim.batch([(a, a["prompt"] - a["done"])]), window, flags)


def test_missed_check_would_be_caught():
    """Mutation test of the test: with the start comparison disabled (a cache
    that trusts invalidation), the corrupted columns come back stale and the
    bitwise comparison fails."""
    sim = Sim(seed=13)
    window = sim.window()
    a = sim.new_request(3, 4000)
    _pair(sim, lambda: sim.batch([(a, 1024)]), window, ALL)
    real = ext._slot_row

    def trusting(table, key0, slot, stop, blocks):
        entry = ext._SLOT_ROWS.get(key0 + (slot,))
        return entry if entry is not None else real(table, key0, slot, stop, blocks)

    sim.r2t[3, 0:PAGE] += 9 * PAGE
    with patch.object(ext, "_slot_row", trusting):
        with pytest.raises(AssertionError):
            _pair(sim, lambda: sim.batch([(a, 1024)]), window, ALL)


@pytest.mark.parametrize("bucket", [0, 128])
def test_dp_peers_zero_row_memo(bucket):
    sim = Sim(seed=17)
    for trim in (True, False):
        window = sim.window(trim=trim)
        for live in (1, 512, 1024, 77, 1024):
            _pair(
                sim,
                lambda: sim.peer_batch(live, bucket=bucket),
                window,
                (False, False, True),
            )
    assert ext.STATS["idle_hit"] >= 6
    # Startup (precompile / warmup) builds never use or fill the memo.
    ext.reset_for_tests()
    ab._COMPILED_ROWS_STATE[0] = False
    _pair(
        sim,
        lambda: sim.peer_batch(5, bucket=bucket),
        sim.window(),
        (False, False, True),
    )
    assert ext.STATS["idle_hit"] == ext.STATS["idle_miss"] == 0


def test_wide_tables_unpacked_and_batch_64():
    """B = 64 and a 2^18 context: SWA / index tables above the pack threshold
    upload on their own; repeated padding slots."""
    sim = Sim(slots=9, max_ctx=1 << 18, seed=19)
    window = sim.window(num_tokens=2048, bs=64)
    with tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(True):
        a = sim.new_request(1, 6000)
        b = sim.new_request(8, 3000)
        for _ in range(3):
            items = [
                (r, min(1000, r["prompt"] - r["done"]))
                for r in (a, b)
                if r["done"] < r["prompt"]
            ]
            _pair(sim, lambda: sim.batch(items, bs=64, num_tokens=2048), window, ALL)
        _pair(
            sim,
            lambda: sim.peer_batch(2048, bs=64, num_tokens=2048, bucket=128),
            window,
            ALL,
        )


def test_not_engaged_off_extend_or_with_flags_off():
    sim = Sim(seed=31)
    window = sim.window()
    a = sim.new_request(1, 3000)
    with _flags():
        _build(sim, sim.batch([(a, 1000)]), window)
    assert all(v == 0 for v in ext.STATS.values())


# -----------------------------------------------------------------------------
# Compile census: identical uploads and graph-input forms
# -----------------------------------------------------------------------------


def _record_uploads():
    calls = []
    real_upload, real_plan = ab._upload_metadata, ab._upload_window_plan

    def upload(host, *, device, pack=True):
        calls.append(
            ("meta", pack, tuple((k, t.dtype, tuple(t.shape)) for k, t in host.items()))
        )
        return real_upload(host, device=device, pack=pack)

    def plan(p, device):
        calls.append(
            ("plan", type(p).__name__, tuple((t.dtype, tuple(t.shape)) for t in p))
        )
        return real_plan(p, device)

    return calls, patch.multiple(ab, _upload_metadata=upload, _upload_window_plan=plan)


def test_compile_census_same_uploads_and_forms():
    """Flags on vs off over the same serving sequence: the same upload calls
    (keys, dtypes, shapes, pack), and leaves of the same forms, so every
    compiled program sees the inputs it was warmed with (CPU-observable forms;
    TPU warmup -> serving validation still pending)."""
    for moves, packed in ((True, True), (False, True), (True, False)):
        with (
            tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves),
            tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(packed),
        ):
            logs, forms = {}, {}
            for arm, flags in (("off", (False, False, False)), ("on", ALL)):
                ext.reset_for_tests()
                ab._reset_tail_metadata_lean()
                sim = Sim(seed=37)
                window = sim.window()
                a = sim.new_request(1, 2500)
                b = sim.new_request(2, 1500)
                calls, patcher = _record_uploads()
                out = []
                with patcher, _flags(*flags):
                    for items in (
                        [(a, 1024)],
                        [(a, 1024), (b, 0)][:1],
                        [(b, 500), (a, 452)],
                        [(b, 800)],
                    ):
                        out.append(_build(sim, sim.batch(items), window))
                    for bucket in (0, 128, 128):
                        out.append(
                            _build(sim, sim.peer_batch(300, bucket=bucket), window)
                        )
                logs[arm] = calls
                forms[arm] = [_forms_with_bases(m) for m in out]
            assert logs["on"] == logs["off"]
            assert forms["on"] == forms["off"]


# -----------------------------------------------------------------------------
# Twins vs originals on random inputs
# -----------------------------------------------------------------------------


def test_twins_fuzz():
    rng = random.Random(41)
    for _ in range(300):
        bs = rng.choice([1, 2, 4, 7, 64])
        T = rng.choice([1, 16, 300, 1024])
        counts = [0] * bs
        left = T
        for i in range(bs):
            if left and rng.random() < 0.6:
                counts[i] = rng.randrange(0, left + 1)
                left -= counts[i]
        counts_t = torch.tensor(counts, dtype=torch.int64)
        slots = torch.tensor([rng.choice([0, 0, 1, 2, 3, 5, 8]) for _ in range(bs)])
        loc = torch.tensor(
            [rng.choice([0, rng.randrange(1, 1 << 20)]) for _ in range(T)]
        )
        got = ext.token_rows(counts_t, loc, slots, T)
        want = ab._token_rows(counts_t, loc, slots, T)
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and torch.equal(g, w)
        valid, req = want[1], want[2]
        pos_dtype = rng.choice([torch.int64, torch.int32])
        positions = torch.tensor(
            [rng.randrange(0, 1 << 18) for _ in range(T)], dtype=pos_dtype
        )
        cv = valid & torch.tensor([rng.random() < 0.8 for _ in range(T)])
        for ratio in (1, 2, 4, 128):
            g = ext.low_ratio_rows(
                ratio=ratio,
                positions=positions,
                out_cache_loc=loc,
                valid=valid,
                compress_valid=cv,
            )
            w = ab._low_ratio_rows(
                ratio=ratio,
                positions=positions,
                out_cache_loc=loc,
                valid=valid,
                compress_valid=cv,
            )
            for x, y in zip(g, w):
                assert x.dtype == y.dtype and torch.equal(x, y)
        # Window: first positions, counts, floors over a table of C columns.
        columns = rng.choice([64, 256, 1024])
        first = torch.tensor(
            [rng.randrange(0, columns * 64 - 1100) for _ in range(bs)],
            dtype=torch.int64,
        )
        cnt = torch.tensor(
            [rng.choice([0, 1, 63, 64, 65, 128, 129, 1000]) for _ in range(bs)]
        )
        cnt = torch.where(first + cnt > columns * 64, 0, cnt)
        minimum = torch.tensor(
            [rng.choice([0, 0, int(f) - rng.randrange(0, 200)]) for f in first]
        )
        cap = 10_000
        requests = rng.choice([None, 1, 3, 8, 100])
        for moves in (False, True):
            with tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves):
                w_pages, w_plan = rw.extend_window_pages(
                    slots=slots,
                    first=first,
                    counts=cnt,
                    minimum=minimum,
                    columns=columns,
                    base_page=37,
                    capacity_pages=cap,
                    requests=requests,
                )
            g_pages, g_plan = ext.extend_window_pages(
                slots=slots,
                first=first.numpy(),
                counts=cnt.numpy(),
                minimum=minimum,
                columns=columns,
                base_page=37,
                capacity_pages=cap,
                requests=requests,
                page_moves=moves,
            )
            assert g_pages.dtype == w_pages.dtype and torch.equal(g_pages, w_pages)
            assert type(g_plan) is type(w_plan)
            for x, y in zip(g_plan, w_plan):
                assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)


def test_window_errors_match():
    first = torch.tensor([60 * 64], dtype=torch.int64)
    cnt = torch.tensor([200])
    args = dict(minimum=torch.zeros(1, dtype=torch.int64), columns=62, base_page=4)
    with pytest.raises(RuntimeError, match="past the SWA table"):
        rw.extend_window_pages(
            slots=torch.tensor([1]), first=first, counts=cnt, capacity_pages=100, **args
        )
    with pytest.raises(RuntimeError, match="past the SWA table"):
        ext.extend_window_pages(
            slots=torch.tensor([1]),
            first=first.numpy(),
            counts=cnt.numpy(),
            capacity_pages=100,
            requests=None,
            page_moves=False,
            **args,
        )
    args["columns"] = 1024
    with pytest.raises(RuntimeError, match="workspace holds 2 pages"):
        ext.extend_window_pages(
            slots=torch.tensor([1]),
            first=first.numpy(),
            counts=cnt.numpy(),
            capacity_pages=2,
            requests=None,
            page_moves=True,
            **args,
        )


def test_slot_rows_match_full_build_with_bounds():
    """build_slot_tables with and without the row cache, bounded and unbounded,
    repeated slots, a short req_to_token row (pad), across page growth."""
    sim = Sim(seed=43)
    a = sim.new_request(1, 9000)
    for step in range(5):
        sim.alloc(a, 900)
        a["done"] += 900
        slots = torch.tensor([1, 0, 1, 3], dtype=torch.int64)
        for bound in (None, a["done"], 300):
            with tpu_envs.SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES.override(
                bound is not None
            ):
                kw = dict(
                    req_to_token=sim.r2t,
                    req_pool_indices=slots,
                    full_to_swa_index_mapping=None,
                    request_window=SimpleNamespace(),
                    swa_ring_valid_from=None,
                    max_context_len=sim.max_ctx + 1000,  # wider than the table rows
                    low_ratios=ab.LOW_RATIOS,
                    device=CPU,
                    kv_len_bound=bound,
                )
                want = ab.build_slot_tables(**kw)
                got = ab.build_slot_tables(row_cache=True, **kw)
            assert torch.equal(want.full_pages, got.full_pages)
            assert want.full_pages.dtype == got.full_pages.dtype
            assert want.bound_tokens == got.bound_tokens
            assert torch.equal(want.full_pages_device, got.full_pages_device)
            for r in ab.LOW_RATIOS:
                assert torch.equal(want.index_pages[r], got.index_pages[r])
                assert _form(want.index_pages[r]) == _form(got.index_pages[r])
    assert ext.STATS["slot_rows_patched"] > 0


class _ThreadRecordingRows(collections.OrderedDict):
    """_SLOT_ROWS stand-in recording which threads read or write it."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.threads = set()

    def _note(self):
        self.threads.add(threading.get_ident())

    def get(self, *a, **k):
        self._note()
        return super().get(*a, **k)

    def __setitem__(self, key, value):
        self._note()
        super().__setitem__(key, value)

    def move_to_end(self, *a, **k):
        self._note()
        super().move_to_end(*a, **k)

    def popitem(self, *a, **k):
        self._note()
        return super().popitem(*a, **k)


def test_slot_row_cache_refused_off_the_scheduler_thread(monkeypatch):
    """The row cache is unlocked module state: a build off the scheduler's
    thread must take the plain build without reading or promoting entries,
    while the scheduler thread fills and evicts the cache concurrently."""
    sim = Sim(seed=61)
    a = sim.new_request(1, 6000)
    sim.alloc(a, 3000)
    a["done"] = 3000
    rows = _ThreadRecordingRows()
    monkeypatch.setattr(ext, "_SLOT_ROWS", rows)
    monkeypatch.setattr(ext, "_SLOT_ROWS_CAPACITY", 2)
    kw = dict(
        req_to_token=sim.r2t,
        full_to_swa_index_mapping=None,
        request_window=SimpleNamespace(),
        swa_ring_valid_from=None,
        max_context_len=sim.max_ctx,
        low_ratios=ab.LOW_RATIOS,
        device=CPU,
    )
    slots = torch.tensor([1, 0, 1], dtype=torch.int64)
    ab.build_slot_tables(row_cache=True, req_pool_indices=slots, **kw)
    main_reads = len(rows.threads)
    assert main_reads == 1 and threading.get_ident() in rows.threads
    stop = threading.Event()
    box = {}

    def other():
        try:
            for _ in range(50):
                box["got"] = ab.build_slot_tables(
                    row_cache=True, req_pool_indices=slots, **kw
                )
        except BaseException as e:  # noqa: BLE001 - surfaced by the assert below
            box["error"] = e
        finally:
            stop.set()

    th = threading.Thread(target=other)
    th.start()
    churn = 0
    while not stop.is_set():
        # Scheduler-thread misses past the capacity: entries evicted meanwhile.
        ext.slot_page_rows(
            ext.table_view(sim.r2t),
            sim.r2t,
            [churn % sim.slots],
            gathered=8 + churn % 3,
            columns=16,
            ratios=(1,),
            page_records=128,
        )
        churn += 1
    th.join()
    assert "error" not in box, box.get("error")
    assert rows.threads == {threading.get_ident()}
    want = ab.build_slot_tables(row_cache=False, req_pool_indices=slots, **kw)
    got = box["got"]
    assert got.index_host is None
    assert torch.equal(want.full_pages, got.full_pages)
    for r in ab.LOW_RATIOS:
        assert torch.equal(want.index_pages[r], got.index_pages[r])


@pytest.mark.parametrize("packed", [False, True])
def test_empty_rows_keep_contiguous_forms(packed):
    """T = 0, B = 1, no request window, no decoder replay: empty NumPy results
    must come back with torch's contiguous strides."""
    sim = Sim(seed=47)
    fb = sim.batch([], bs=1, num_tokens=0)
    with tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(packed):
        with _flags(*ALL):
            got = _build(sim, fb, None, replay=False)
        with _flags():
            want = _build(sim, fb, None, replay=False)
    _assert_same(want, got)


def test_workspace_page_ids_wrap_like_torch():
    first = torch.tensor([128], dtype=torch.int64)
    cnt = torch.tensor([64])
    args = dict(
        minimum=torch.zeros(1, dtype=torch.int64),
        columns=4,
        base_page=2147483647,
        capacity_pages=3,
    )
    for moves in (False, True):
        with tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves):
            w_pages, w_plan = rw.extend_window_pages(
                slots=torch.tensor([1]), first=first, counts=cnt, requests=None, **args
            )
        g_pages, g_plan = ext.extend_window_pages(
            slots=torch.tensor([1]),
            first=first.numpy(),
            counts=cnt.numpy(),
            requests=None,
            page_moves=moves,
            **args,
        )
        assert torch.equal(g_pages, w_pages)
        for x, y in zip(g_plan, w_plan):
            assert x.dtype == y.dtype and torch.equal(x, y)


# -----------------------------------------------------------------------------
# Regressions: empty batches, slot rows, idle and zero-tail memos
# -----------------------------------------------------------------------------


def test_empty_batch_and_empty_rows_raise_like_torch():
    """bs = 0 with padded rows, and T = 0 with request rows: the twins fail the
    same way the plain torch builders do (neither shape reaches serving: the
    extend batch cap is >= 1 and a DP peer is materialized as one request)."""
    c = torch.zeros(0, dtype=torch.int64)
    loc = torch.zeros(8, dtype=torch.int64)
    s = torch.zeros(0, dtype=torch.int64)
    for fn in (ab._token_rows, ext.token_rows):
        with pytest.raises(IndexError):
            fn(c, loc, s, 8)
    window = SimpleNamespace(
        workspace_first_page=40, workspace_pages=100, plan_requests=None
    )
    args = dict(
        positions=torch.zeros(0, dtype=torch.int64),
        query_start_loc=torch.zeros(2, dtype=torch.int64),
        req_pool_indices=torch.tensor([1]),
        minimum=torch.zeros(1, dtype=torch.int64),
        columns=64,
        window=window,
    )
    with pytest.raises(IndexError):
        ab._window_swa_table(
            forward_batch=SimpleNamespace(forward_mode=ForwardMode.EXTEND), **args
        )
    with pytest.raises(IndexError):
        ext.window_swa_table(page_moves=False, **args)


def test_slot_rows_keyed_by_page_records():
    from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table

    sim = Sim(seed=59)
    table = ext.table_view(sim.r2t)
    for records in (128, 64, 128):
        full, index = ext.slot_page_rows(
            table,
            sim.r2t,
            [1, 2],
            gathered=64,
            columns=64,
            ratios=(1, 2),
            page_records=records,
        )
        for r in (1, 2):
            want = expand_index_page_table(
                full.to(torch.int32),
                full_page_size=256,
                compress_ratio=r,
                index_page_size=records,
            )
            assert torch.equal(index[r], want.to(torch.int32))


def test_idle_memo_copies_forms_or_refuses():
    dense = torch.arange(12).reshape(3, 4).reshape(-1)
    entry = {
        "window": (torch.zeros(2, 3, dtype=torch.int32), ext_plan(dense)),
        "low": {},
    }
    ext.idle_put(("k",), entry)
    got = ext.idle_get(("k",))
    x, y = got["window"][1][0], dense
    assert x._base is not None and _tensor_form(x) == _tensor_form(y)
    assert torch.equal(x, y) and x.data_ptr() != y.data_ptr()
    # A view of a non-dense base, and two tensors sharing a base: not memoised.
    sparse = torch.arange(24).reshape(4, 6)[:, ::2]
    ext.idle_put(
        ("sparse",),
        {"window": None, "low": {1: (sparse.reshape(-1)[:3], sparse.reshape(-1)[3:6])}},
    )
    shared = torch.arange(10)
    ext.idle_put(("shared",), {"window": None, "low": {1: (shared[:5], shared[5:])}})
    assert ext.idle_get(("sparse",)) is None and ext.idle_get(("shared",)) is None


def ext_plan(t):
    return rw.WindowPlan(t, t.to(torch.int32), t.clone(), t.to(torch.int32))


def test_zero_rows_entries_keyed_apart_and_gain_a_window():
    """A zero_rows=True row set (window from _zero_row_window, none memoised)
    must not shadow the window entry of a zero_rows=False one."""
    sim = Sim(seed=67)
    window = sim.window()
    kw = dict(
        positions=torch.zeros(1024, dtype=torch.int64),
        query_start_loc=torch.zeros(5, dtype=torch.int64),
        valid=torch.zeros(1024, dtype=torch.bool),
        compress_valid=torch.zeros(1024, dtype=torch.bool),
        out_cache_loc=torch.zeros(1024, dtype=torch.int64),
        swa_minimum=torch.zeros(4, dtype=torch.int64),
        tables=SimpleNamespace(
            req_pool_indices=torch.zeros(4, dtype=torch.int64),
            full_pages=torch.zeros(4, 256, dtype=torch.int64),
            index_pages={1: None, 2: None},
            swa_pages=None,
        ),
        request_window=window,
        device=CPU,
        forward_batch=SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, decoder_replay_warmup=False
        ),
    )
    with _flags(False, False, True):
        k0 = ab._idle_memo_key(zero_rows=False, **kw)
        k1 = ab._idle_memo_key(zero_rows=True, **kw)
    assert k0 is not None and k1 is not None and k0 != k1
    # End to end: a memo entry without a window gains one when it is built.
    ext.idle_put(k0, {"window": None, "low": {}})
    with _flags(False, False, True):
        for _ in range(2):
            _pair(
                sim, lambda: sim.peer_batch(5, bucket=0), window, (False, False, True)
            )
    assert any(e["window"] is not None for e in ext._IDLE_MEMO.values())


def test_window_twin_casts_first_and_counts():
    first = np.array([100, 5000], dtype=np.int32)
    cnt = np.array([300, 0], dtype=np.int32)
    args = dict(
        slots=torch.tensor([1, 2]),
        minimum=torch.zeros(2, dtype=torch.int64),
        columns=256,
        base_page=10,
        capacity_pages=1000,
        requests=None,
    )
    for moves in (False, True):
        a = ext.extend_window_pages(first=first, counts=cnt, page_moves=moves, **args)
        b = ext.extend_window_pages(
            first=first.astype(np.int64),
            counts=cnt.astype(np.int64),
            page_moves=moves,
            **args,
        )
        assert torch.equal(a[0], b[0])
        for x, y in zip(a[1], b[1]):
            assert x.dtype == y.dtype and torch.equal(x, y)


# -----------------------------------------------------------------------------
# All-padding extend leaves (SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES)
# -----------------------------------------------------------------------------

LEAVES = tpu_envs.SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES


@pytest.mark.parametrize("flags", [(False, False, False), ALL])
@pytest.mark.parametrize("moves,packed", [(True, True), (False, False), (True, False)])
def test_idle_leaves_bitwise_over_serving(flags, moves, packed):
    """DP peers between real chunks (which rewrite other slots' rows): every
    peer's metadata from the leaves memo equals the plain build, forms and
    base sharing included; positions change every forward."""
    with (
        tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves),
        tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(packed),
    ):
        sim = Sim(seed=79, max_ctx=1 << 18)
        for nt in (1024, 2048):
            window = sim.window(num_tokens=nt)
            a = sim.new_request(1, 9000)
            for step in range(4):
                _pair(sim, lambda: sim.batch([(a, 900)], num_tokens=nt), window, flags)
                for bucket in (0, 128):
                    live = 1 + (step * 331 + bucket) % nt
                    fb = sim.peer_batch(live, num_tokens=nt, bucket=bucket)
                    with _flags(*flags), LEAVES.override(True):
                        got = _build(sim, fb, window)
                    with _flags():
                        want = _build(sim, fb, window)
                    _assert_same(want, got)
                    assert got.positions.data_ptr() != want.positions.data_ptr()
    assert ext.STATS["leaves_hit"] > 0 and ext.STATS["leaves_bypass_rows"] == 0


def test_idle_leaves_slot_row_change_and_warmup():
    sim = Sim(seed=83)
    window = sim.window()
    with LEAVES.override(True):
        _build(sim, sim.peer_batch(5), window)
        _build(sim, sim.peer_batch(6), window)
        assert ext.STATS["leaves_hit"] == 1
        # The padding row's page starts change: the memo entry is stale.
        sim.r2t[0, ::PAGE] += 3
        fb = sim.peer_batch(7)
        got = _build(sim, fb, window)
        with LEAVES.override(False):
            want = _build(sim, fb, window)
        _assert_same(want, got)
        assert ext.STATS["leaves_stale"] == 1
        # Startup builds neither use nor fill the memo.
        ext.reset_for_tests()
        ab._COMPILED_ROWS_STATE[0] = False
        _build(sim, sim.peer_batch(5), window)
        _build(sim, sim.peer_batch(5), window)
        assert ext.STATS["leaves_hit"] == ext.STATS["leaves_miss"] == 0


def test_idle_counters_name_the_reason():
    sim = Sim(seed=97)
    window = sim.window()
    a = sim.new_request(1, 3000)
    with _flags(False, False, True):
        _build(sim, sim.batch([(a, 1000)]), window)
        _build(sim, sim.peer_batch(4), window)
        _build(sim, sim.peer_batch(4), window)
    assert ext.STATS["idle_bypass_rows"] >= 1 and ext.STATS["idle_bypass_clone"] == 0
    assert ext.STATS["idle_hit"] >= 1


# -----------------------------------------------------------------------------
# Zero-row decoder tail (SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES)
# -----------------------------------------------------------------------------

TAIL = tpu_envs.SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES


@pytest.mark.parametrize("flags", [(False, False, False), ALL])
@pytest.mark.parametrize("moves,packed", [(True, True), (False, False), (True, False)])
def test_zero_tail_bitwise_over_serving(flags, moves, packed):
    """Mid-prompt chunks while a peer keeps decoder rows (bucket 128), with new
    pages every chunk, plus peers: every forward's metadata (tail included)
    equals the plain build; terminal chunks (tail rows) bypass the memo."""
    with (
        tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves),
        tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(packed),
    ):
        sim = Sim(seed=101, max_ctx=1 << 18)
        for nt in (1024, 2048):
            window = sim.window(num_tokens=nt)
            a = sim.new_request(1, 4 * 600 + 333)
            b = sim.new_request(2, 2 * 400)
            for step in range(5):
                items = [
                    (r, min(n, r["prompt"] - r["done"]))
                    for r, n in ((a, 600), (b, 400))
                    if r["done"] < r["prompt"]
                ]
                if not items:
                    break
                fb = sim.batch(items, num_tokens=nt, peer_bucket=128)
                with _flags(*flags), TAIL.override(True):
                    got = _build(sim, fb, window)
                with _flags():
                    want = _build(sim, fb, window)
                _assert_same(want, got)
                fb = sim.peer_batch(1 + step * 97, num_tokens=nt, bucket=128)
                with _flags(*flags), TAIL.override(True), LEAVES.override(True):
                    got = _build(sim, fb, window)
                with _flags():
                    want = _build(sim, fb, window)
                _assert_same(want, got)
    assert ext.STATS["tail_hit"] > 0


def test_tail_index_from_slot_rows_matches():
    """Under the slot-row cache the tail's own indexer tables are copies of the
    main tables' host rows (not shared tensors): bitwise and form-equal."""
    with tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(False):
        sim = Sim(seed=107, max_ctx=1 << 18)
        window = sim.window(num_tokens=2048, bs=64)
        a = sim.new_request(1, 9000)
        for _ in range(3):
            _pair(
                sim,
                lambda: sim.batch([(a, 900)], bs=64, num_tokens=2048, peer_bucket=128),
                window,
                (True, False, False),
            )


def test_idle_leaves_template_is_not_the_returned_object():
    """Fields set on a returned metadata object later (the Engram stage's
    ``engram``, layer scratch) never reach the memo or later forwards."""
    sim = Sim(seed=109)
    window = sim.window()
    with LEAVES.override(True), TAIL.override(True):
        first = _build(sim, sim.peer_batch(5, bucket=128), window)
        first.engram = (torch.zeros(3), torch.ones(3))
        first.tail.engram = (torch.zeros(1),)
        second = _build(sim, sim.peer_batch(6, bucket=128), window)
    assert second.engram is None and second.tail.engram is None
    assert ext.STATS["leaves_hit"] == 1


class _FB(SimpleNamespace):
    """A weak-referenceable batch, so the host mirror can record it."""


def test_idle_leaves_check_keeps_the_host_mirror():
    """Mirrored positions (the compile policy's host copy) are authoritative."""
    from sglang_tpu.compilation import host_input_mirror

    sim = Sim(seed=113)
    window = sim.window()

    def batch():
        fb = _FB(**vars(sim.peer_batch(5)))
        fb.positions = torch.full((1024,), 17, dtype=torch.int64)
        host_input_mirror.record_upload(
            fb, "positions", fb.positions.clone(), fb.positions
        )
        return fb

    with LEAVES.override(True):
        _build(sim, batch(), window)
        got = _build(sim, batch(), window)
    want = _build(sim, batch(), window)
    _assert_same(want, got)
    assert int(got.positions[3]) == 17 and ext.STATS["leaves_hit"] == 1


def test_memos_with_nonzero_leading_positions():
    """A memo hit whose positions start past 0 (a mirrored dummy, a mid-prompt
    chunk) after a fill whose positions started at 0: the zero-row tail's
    positions are masked to 0 in the plain build, so the memoised tail equals
    it; the main positions are uploaded fresh."""
    from sglang_tpu.compilation import host_input_mirror

    sim = Sim(seed=139, max_ctx=1 << 18)
    window = sim.window()

    def peer(start):
        fb = _FB(**vars(sim.peer_batch(5, bucket=128)))
        fb.positions = torch.arange(start, start + 1024, dtype=torch.int64)
        host_input_mirror.record_upload(
            fb, "positions", fb.positions.clone(), fb.positions
        )
        return fb

    with LEAVES.override(True), TAIL.override(True):
        _build(sim, peer(0), window)
        got = _build(sim, peer(8192), window)
    want = _build(sim, peer(8192), window)  # a build releases the batch's mirror
    _assert_same(want, got)
    assert int(got.positions[0]) == 8192 and ext.STATS["leaves_hit"] == 1
    assert not got.tail.positions.any()

    a = sim.new_request(1, 9000)
    with TAIL.override(True):
        for _ in range(3):
            fb = sim.batch([(a, 900)], peer_bucket=128)
            got = _build(sim, fb, window)
            with _flags():
                want = _build(sim, fb, window)
            _assert_same(want, got)
    assert int(got.positions[0]) == 1800 and ext.STATS["tail_hit"] >= 1


def test_memos_refused_off_the_scheduler_thread():
    """The leaves and tail memos are unlocked module state: a build on another
    thread takes the plain build and leaves them untouched."""
    sim = Sim(seed=149)
    window = sim.window()
    box = {}

    def other():
        try:
            with LEAVES.override(True), TAIL.override(True):
                for n in (5, 6):
                    box[n] = _build(sim, sim.peer_batch(n, bucket=128), window)
        except BaseException as e:  # noqa: BLE001 - surfaced by the assert below
            box["error"] = e

    th = threading.Thread(target=other)
    th.start()
    th.join()
    assert "error" not in box, box.get("error")
    assert not ext._LEAVES and not ext._TAILS
    assert ext.STATS["leaves_hit"] == ext.STATS["leaves_miss"] == 0
    _assert_same(_build(sim, sim.peer_batch(6, bucket=128), window), box[6])


# -----------------------------------------------------------------------------
# Leaves / tail memo: per-hit cost, version guard, retention
# -----------------------------------------------------------------------------


def test_slot_start_bytes_once_per_distinct_slot():
    sim = Sim(seed=127)
    slots = torch.tensor([0] * 64)
    one = ext.slot_start_bytes(ext.table_view(sim.r2t), torch.tensor([0]), sim.max_ctx)
    assert ext.slot_start_bytes(ext.table_view(sim.r2t), slots, sim.max_ctx) == one
    mixed = torch.tensor([3, 0, 3, 0, 5])
    want = b"".join(
        ext.slot_start_bytes(ext.table_view(sim.r2t), torch.tensor([s]), sim.max_ctx)
        for s in (3, 0, 5)
    )
    assert ext.slot_start_bytes(ext.table_view(sim.r2t), mixed, sim.max_ctx) == want


def test_leaves_version_guard_rebuilds():
    """An in-place write to a stored leaf (a layer writing a metadata input)
    turns the entry into a miss: rebuilt, counted, still bitwise."""
    sim = Sim(seed=131)
    window = sim.window()
    with LEAVES.override(True), TAIL.override(True):
        _build(sim, sim.peer_batch(5, bucket=128), window)
        ((_rows, (template, _cap), _v),) = ext._LEAVES.values()
        template.valid.fill_(True)  # bumps _version
        fb = sim.peer_batch(6, bucket=128)
        got = _build(sim, fb, window)
    with _flags():
        want = _build(sim, fb, window)
    _assert_same(want, got)
    assert ext.STATS["leaves_written"] == 1 and ext.STATS["leaves_hit"] == 0


def test_tail_version_guard_rebuilds():
    sim = Sim(seed=137)
    window = sim.window()
    a = sim.new_request(1, 9000)
    with TAIL.override(True):
        _build(sim, sim.batch([(a, 900)], peer_bucket=128), window)
        (((tail, *_rest), _v),) = ext._TAILS.values()
        tail.swa_minimum.add_(1)
        fb = sim.batch([(a, 900)], peer_bucket=128)
        got = _build(sim, fb, window)
    with _flags():
        want = _build(sim, fb, window)
    _assert_same(want, got)
    assert ext.STATS["tail_written"] == 1


def test_same_positions_reuse_upload_and_change_reuploads():
    """Equal positions reuse the last upload (no copy), changed ones upload."""
    sim = Sim(seed=139)
    window = sim.window()
    with LEAVES.override(True):
        first = _build(sim, sim.peer_batch(7), window)
        again = _build(sim, sim.peer_batch(7), window)
        other = _build(sim, sim.peer_batch(9), window)
        back = _build(sim, sim.peer_batch(9), window)
    assert again.positions.data_ptr() == first.positions.data_ptr()
    assert other.positions.data_ptr() != first.positions.data_ptr()
    assert back.positions.data_ptr() == other.positions.data_ptr()
    assert ext.STATS["leaves_same_positions"] == 2 and ext.STATS["leaves_hit"] == 3
    for live, md in ((7, again), (9, back)):
        with _flags():
            want = _build(sim, sim.peer_batch(live), window)
        _assert_same(want, md)


def test_leaves_positions_fast_path_matches():
    """The leaves memo's positions equal _extend_positions on host-list batches
    (zero-count rows anywhere, prefixes, padding), and defer to it otherwise."""
    rng = random.Random(149)
    for _ in range(200):
        bs = rng.choice([1, 4, 64])
        T = rng.choice([16, 512, 2048])
        ext_lens, pre = [0] * bs, [0] * bs
        left = T
        for i in range(bs):
            if left and rng.random() < 0.3:
                ext_lens[i] = rng.randrange(0, left + 1)
                pre[i] = rng.randrange(0, 1 << 16)
                left -= ext_lens[i]
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            positions=torch.zeros(T, dtype=torch.int64),
            extend_prefix_lens_cpu=pre,
            extend_seq_lens_cpu=ext_lens,
            spec_info=None,
        )
        got = ab._leaves_positions(fb, T)
        want = ab._extend_positions(fb, T)
        assert got.dtype == want.dtype and torch.equal(got, want)


def test_tail_memo_holds_no_page_tables():
    """A zero-row tail entry keeps no reference to the filling forward's page
    tables (filled in per forward), so eviction frees everything it holds."""
    import gc
    import weakref

    sim = Sim(seed=151)
    window = sim.window()
    a = sim.new_request(1, 9000)
    with TAIL.override(True):
        md = _build(sim, sim.batch([(a, 900)], peer_bucket=128), window)
    refs = [weakref.ref(md.full_pages)] + [
        weakref.ref(m.index_pages) for m in md.low_ratio.values()
    ]
    refs += [weakref.ref(m.index_pages) for m in md.tail.low_ratio.values()]
    del md
    gc.collect()
    assert all(r() is None for r in refs), [r() is None for r in refs]
    assert len(ext._TAILS) == 1


def test_memo_capacities_are_bounded():
    assert ext._LEAVES_CAPACITY <= 8 and ext._TAILS_CAPACITY <= 8


def test_written_positions_upload_is_not_reused():
    sim = Sim(seed=157)
    window = sim.window()
    with LEAVES.override(True):
        _build(sim, sim.peer_batch(7), window)
        other = _build(sim, sim.peer_batch(9), window)
        other.positions.add_(0)  # an in-place write (bumps _version)
        back = _build(sim, sim.peer_batch(9), window)
    assert back.positions.data_ptr() != other.positions.data_ptr()
    with _flags():
        want = _build(sim, sim.peer_batch(9), window)
    _assert_same(want, back)


# -----------------------------------------------------------------------------
# Leaves / tail memos: upload capture
# -----------------------------------------------------------------------------


def test_leaves_capture_with_warm_zero_row_memo():
    """The zero-row memo (C) serving the main row set still uploads it through
    _upload_metadata, so the leaves capture records the main row set's positions
    (never the tail's), and later hits stay bitwise."""
    sim = Sim(seed=163)
    window = sim.window()
    with _flags(*ALL), TAIL.override(True):
        for live in (5, 6):  # warm C (and the zero-row tail) with LEAVES off
            _build(sim, sim.peer_batch(live, bucket=128), window)
        with LEAVES.override(True):
            for live in (7, 8, 8, 9):
                fb = sim.peer_batch(live, bucket=128)
                got = _build(sim, fb, window)
                with _flags(), LEAVES.override(False), TAIL.override(False):
                    want = _build(sim, fb, window)
                _assert_same(want, got)
    ((_rows, (_template, capture), _v),) = ext._LEAVES.values()
    assert capture["out"]["positions"].shape[0] == 1024
    assert ext.STATS["idle_hit"] > 0 and ext.STATS["leaves_hit"] == 3


def test_capture_ignores_non_main_uploads():
    capture = {"num_tokens": 1024}
    ab._IDLE_CAPTURE[0] = capture
    try:
        tail = {"positions": torch.zeros(128, dtype=torch.int32)}
        ab._capture_upload(tail, dict(tail), [])
        assert "out" not in capture
        main = {"positions": torch.zeros(1024, dtype=torch.int32)}
        ab._capture_upload(main, dict(main), [])
        assert capture["out"]["positions"].shape[0] == 1024
    finally:
        ab._IDLE_CAPTURE[0] = None


def test_capture_and_idle_memo_untouched_off_the_scheduler_thread():
    """A main-thread memo fill's capture and the idle-metadata memo are unlocked
    module state: another thread's upload neither writes the capture nor reads
    or fills the idle memo."""
    capture = {"num_tokens": 1024}
    ab._IDLE_CAPTURE[0] = capture
    sim = Sim(seed=151)
    window = sim.window()
    box = {}

    def other():
        try:
            main = {"positions": torch.zeros(1024, dtype=torch.int32)}
            ab._capture_upload(main, dict(main), [])
            with _flags(True, True, True):
                box["built"] = _build(sim, sim.peer_batch(5, bucket=128), window)
        except BaseException as e:  # noqa: BLE001 - surfaced by the assert below
            box["error"] = e

    try:
        th = threading.Thread(target=other)
        th.start()
        th.join()
    finally:
        ab._IDLE_CAPTURE[0] = None
    assert "error" not in box, box.get("error")
    assert "out" not in capture
    assert not ext._IDLE_MEMO
    assert ext.STATS["idle_hit"] == ext.STATS["idle_miss"] == 0


# -----------------------------------------------------------------------------
# SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR: the extend forward's own slot-table build
# -----------------------------------------------------------------------------


def _build_any(sim, fb, window, *, ring=False, replay=True):
    """The target backend's extend build (request window, ratios (1, 2)), or
    the DSpark draft's (ring SWA table, no ratios, no decoder tail)."""
    if not ring:
        return _build(sim, fb, window, replay=replay)
    return ab.build_forward_metadata(
        fb,
        req_to_token=sim.r2t,
        full_to_swa_index_mapping=None,
        request_window=None,
        swa_ring_valid_from=torch.zeros(sim.slots, dtype=torch.int64),
        max_context_len=sim.max_ctx,
        low_ratios=(),
        device=CPU,
        decoder_replay=False,
    )


def _upload_log():
    """Every _upload_metadata call as uploaded (after its int32 cast): pack,
    key order, form, values."""
    calls = []
    real = ab._upload_metadata

    def upload(host, *, device, pack=True):
        cast = [
            (k, t if t.dtype == torch.bool else t.to(torch.int32))
            for k, t in host.items()
        ]
        calls.append((pack, [(k, _form(t), t.clone()) for k, t in cast]))
        return real(host, device=device, pack=pack)

    return calls, patch.object(ab, "_upload_metadata", upload)


def _assert_same_upload_logs(a, b):
    assert len(a) == len(b)
    for (pa, ua), (pb, ub) in zip(a, b):
        assert pa == pb
        assert [k for k, _, _ in ua] == [k for k, _, _ in ub]
        for (k, fa, va), (_, fb, vb) in zip(ua, ub):
            assert fa == fb, k
            assert torch.equal(va, vb), k


def _mirror_pair(sim, make_fb, window, *, row_cache, host_rows, ring=False):
    """The mirror build (first: its state carries across forwards) against the
    same flags without the mirror: metadata (tail included) bitwise and by form,
    the same uploads, the same SlotTables (index_host included)."""
    fb = make_fb()
    seen = {}
    real_slot_tables = ab._extend_mirror_tables

    def spy(**kw):
        out = real_slot_tables(**kw)
        seen["tables"] = out
        return out

    flags = (row_cache, host_rows, False)
    up_on, patch_on = _upload_log()
    with (
        _flags(*flags),
        tpu_envs.SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR.override(True),
        patch_on,
        patch.object(ab, "_extend_mirror_tables", spy),
    ):
        got = _build_any(sim, fb, window, ring=ring)
    rows_state = dict(ext.STATS)
    up_off, patch_off = _upload_log()
    with _flags(*flags), patch_off:
        want = _build_any(sim, fb, window, ring=ring)
    # The plain arm's slot-row cache lookups must not count as the mirror's.
    for k in ("extend_mirror_builds", "extend_mirror_fallback"):
        assert ext.STATS[k] == rows_state[k]
    _assert_same(want, got)
    _assert_same_upload_logs(up_off, up_on)
    return got, seen.get("tables")


def _serve(sim, window, *, row_cache, host_rows, ring=False, bs=4, num_tokens=1024):
    """Multi-chunk prompts, multi-request extends, a slot reused by a new
    request with a prefix hit, all-padding DP peers."""
    rng = sim.rng
    a = sim.new_request(1, 5000)
    b = sim.new_request(2, 2900)
    c = sim.new_request(3, 1700)
    steps = 0
    tables = []
    while any(r["done"] < r["prompt"] for r in (a, b, c)):
        live = [r for r in (a, b, c) if r["done"] < r["prompt"]]
        rng.shuffle(live)
        budget, items = num_tokens, []
        for r in live[: rng.choice([1, 2, 3])]:
            n = min(r["prompt"] - r["done"], budget, rng.choice([1024, 600, 256, 77]))
            if n > 0:
                items.append((r, n))
                budget -= n
        if not items:
            continue
        _, t = _mirror_pair(
            sim,
            lambda: sim.batch(items, bs=bs, num_tokens=num_tokens),
            window,
            row_cache=row_cache,
            host_rows=host_rows,
            ring=ring,
        )
        tables.append(t)
        steps += 1
        if steps == 3:
            # Slot 3 handed to a new request sharing slot 1's first pages.
            c["done"] = c["prompt"]
            c2 = sim.new_request(3, 1500, donor=a, hit_pages=2)
            c.update(c2)
        _mirror_pair(
            sim,
            lambda: sim.peer_batch(
                rng.randrange(1, num_tokens + 1),
                bs=bs,
                num_tokens=num_tokens,
                bucket=128,
            ),
            window,
            row_cache=row_cache,
            host_rows=host_rows,
            ring=ring,
        )
    assert steps >= 4
    return tables


@pytest.mark.parametrize("ring", [False, True], ids=["target", "draft"])
@pytest.mark.parametrize("packed", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize(
    "row_cache,host_rows", [(True, True), (False, False), (True, False)]
)
def test_extend_mirror_serving_bitwise(row_cache, host_rows, packed, ring):
    with tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(packed):
        sim = Sim(seed=3 + int(packed))
        tables = _serve(
            sim, sim.window(), row_cache=row_cache, host_rows=host_rows, ring=ring
        )
    assert ext.STATS["extend_mirror_builds"] > 0
    assert ext.STATS["extend_mirror_fallback"] == 0
    assert ext.STATS["mirror_columns"] > 0 and ext.STATS["mirror_rows_hit"] > 0
    # index_host as build_slot_tables sets it: the slot-row cache's tables.
    for t in tables:
        assert t is not None
        if row_cache:
            assert t.index_host is not None
            assert list(t.index_host) == ([] if ring else list(ab.LOW_RATIOS))
        else:
            assert t.index_host is None


@pytest.mark.parametrize("bs", [16, 32])
def test_extend_mirror_real_width(bs):
    """The c256 width (2^20 context: 4096 page columns, ring 16384) at 16 and
    32 rows, both runners."""
    with tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(True):
        for ring in (False, True):
            sim = Sim(slots=6, max_ctx=1 << 20, seed=bs)
            window = sim.window(num_tokens=2048, bs=bs)
            reqs = [sim.new_request(s, 3000 + 700 * s) for s in range(1, 6)]
            for _ in range(3):
                items = [
                    (r, min(400, r["prompt"] - r["done"]))
                    for r in reqs
                    if r["done"] < r["prompt"]
                ]
                _mirror_pair(
                    sim,
                    lambda: sim.batch(items, bs=bs, num_tokens=2048),
                    window,
                    row_cache=True,
                    host_rows=True,
                    ring=ring,
                )
    assert ext.STATS["extend_mirror_builds"] == 6


def test_extend_mirror_keeps_spec_mirror_widths():
    """Extend lookups (all columns) use mirrors of their own: a spec lookup's
    bounded width never moves, and each kind validates its own cells."""
    sim = Sim(slots=6, seed=5)
    window = sim.window()
    a = sim.new_request(1, 3000)
    sim.alloc(a, 3000)
    spec = dict(
        gathered=6,
        columns=sim.max_ctx // PAGE,
        ratios=ab.LOW_RATIOS,
        page_records=ab.PAGE_RECORDS,
    )
    first = ext.slot_mirror_tables(sim.r2t, [1, 0], **spec)
    (spec_mirror,) = ext._MIRRORS.values()
    moves = ext.STATS["mirror_width_moves"]
    a["done"] = 0
    b = sim.new_request(2, 2000)
    _mirror_pair(
        sim, lambda: sim.batch([(b, 1000)]), window, row_cache=True, host_rows=True
    )
    kinds = sorted(k[-1] for k in ext._MIRRORS)
    assert kinds == ["extend", "spec"]
    assert int(spec_mirror.n[1]) == 6
    again = ext.slot_mirror_tables(sim.r2t, [1, 0], **spec)
    assert ext.STATS["mirror_width_moves"] == moves
    _same_tree("spec", first, again)


def test_extend_mirror_off_thread_and_flag_off_fall_back():
    import threading

    sim = Sim(seed=47)
    window = sim.window()
    a = sim.new_request(1, 3000)
    with _flags(True, True, False):
        _build(sim, sim.batch([(a, 500)]), window)
    assert ext.STATS["extend_mirror_builds"] == 0 and not ext._MIRRORS
    box = {}

    def other():
        with (
            _flags(True, True, False),
            tpu_envs.SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR.override(True),
        ):
            fb = sim.batch([(a, 500)])
            box["got"] = _build(sim, fb, window)
            with tpu_envs.SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR.override(False):
                box["want"] = _build(sim, fb, window)

    th = threading.Thread(target=other)
    th.start()
    th.join()
    _assert_same(box["want"], box["got"])
    assert ext.STATS["mirror_thread_fallback"] >= 1
    assert ext.STATS["extend_mirror_fallback"] >= 1 and not ext._MIRRORS


def test_extend_mirror_stats_dump(caplog):
    sim = Sim(seed=53)
    a = sim.new_request(1, 2000)
    with caplog.at_level("INFO"):
        _mirror_pair(
            sim,
            lambda: sim.batch([(a, 700)]),
            sim.window(),
            row_cache=True,
            host_rows=True,
        )
    assert "site=extend_slot_mirror used=True" in caplog.text


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
