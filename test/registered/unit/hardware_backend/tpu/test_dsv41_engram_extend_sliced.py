"""SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS: the extend hash + commit op
built from shifted slices (extend_hash_ids_sliced) gives the staged words and
the committed history of step_hash_ids bit for bit, at the same input and output
shapes, function level and through EngramDeviceHistory.stage, flag off vs on.

Runs the ops on JAX's CPU backend."""

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import engram_device_history as edh
from sglang_tpu.models.deepseek_v41 import engram_host
from sglang_tpu.models.deepseek_v41.engram_host import _MM_PAD_SHIFT_VALUE
from sglang_tpu.models.deepseek_v41.kernels.engram_hash import hash_tables

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

IMAGE = 7
PAD_ID = 3
VOCAB = 40
MM = _MM_PAD_SHIFT_VALUE


@pytest.fixture(autouse=True)
def _clear_device_histories():
    yield
    engram_host._DEVICE_HISTORIES.clear()


@functools.cache
def _tables(n: int, layers: int = 2, heads: int = 2):
    rng = np.random.default_rng(n)
    return tuple(
        jnp.asarray(t)
        for t in hash_tables(
            token_map=rng.integers(0, 30, VOCAB),
            multipliers=rng.integers(0, 2**40, (layers, n)),
            primes=rng.integers(1000, 5000, (layers, n - 1, heads)),
            offsets=np.cumsum(rng.integers(0, 5000, (layers, (n - 1) * heads)), 1),
            pad_id=PAD_ID,
        )
    )


@functools.cache
def _jitted(pad_row: int, image_token_id):
    static = dict(
        pad_row=pad_row,
        pad_id=PAD_ID,
        image_token_id=image_token_id,
        mm_pad_shift=MM,
    )
    return (
        jax.jit(functools.partial(edh.step_hash_ids, **static)),
        jax.jit(functools.partial(edh.extend_hash_ids_sliced, **static)),
    )


def _check(n, hist, req, rows, ids, pos, starts, lens, out, image_token_id=IMAGE):
    pad_row = hist.shape[0] - 1
    args = [
        jnp.asarray(np.asarray(x), dtype=jnp.int32)
        for x in (hist, req, rows, ids, pos, starts, lens, out)
    ]
    want, got = (f(*_tables(n), *args) for f in _jitted(pad_row, image_token_id))
    np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(want[0]))
    np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(want[1]))
    assert got[0].dtype == want[0].dtype and got[1].dtype == want[1].dtype
    return want


def _case(rng, n, T, bs, *, slots=10, max_len=9, shuffle=True, all_padding=False):
    """Disjoint live runs packed from token 0 (in a random request order), padded
    requests (start 0, length 0) mixed in, tail tokens past the last run."""
    lens = [] if all_padding else list(rng.integers(1, max_len + 1, bs))
    while sum(lens) > T:
        lens.pop()
    live = len(lens)
    order = rng.permutation(live) if shuffle else np.arange(live)
    starts = np.zeros(live, np.int64)
    at = 0
    for i in order:
        starts[i] = at
        at += lens[i]
    S = np.zeros(bs, np.int64)
    L = np.zeros(bs, np.int64)
    S[:live], L[:live] = starts, lens
    if shuffle:
        perm = rng.permutation(bs)
        S, L = S[perm], L[perm]
    ids = rng.integers(0, VOCAB + 5, T)
    ids[rng.random(T) < 0.1] = IMAGE
    ids[rng.random(T) < 0.05] = MM  # a clamped multimodal pad id
    ids[rng.random(T) < 0.03] = -1
    pos = rng.integers(0, 3 * n, T)
    out = rng.integers(1, 50, T)
    out[rng.random(T) < 0.15] = 0
    out[at:] = 0  # graph padding
    hist = rng.integers(0, VOCAB, (slots + 1, n - 1))
    req = rng.permutation(slots)[:bs] if bs <= slots else rng.integers(0, slots, bs)
    rows = rng.integers(0, VOCAB + 3, (bs, n - 1))
    rows[rng.random(rows.shape) < 0.1] = MM
    return hist, req, rows, ids, pos, S, L, out


@pytest.mark.parametrize("n", [2, 3, 4])
def test_fuzz_bitwise_words_and_history(n):
    rng = np.random.default_rng(1234 + n)
    for _ in range(40):
        T = int(rng.choice([1, 2, 5, 8, 16, 33, 64]))
        bs = int(rng.choice([1, 2, 4, 8]))
        _check(n, *_case(rng, n, T, bs, max_len=int(rng.integers(1, 12))))


def test_unsorted_runs_padded_requests_and_short_runs():
    n = 4
    T, bs = 16, 6
    # Runs of 1 and 2 tokens (shorter than n - 1: every shift past the run reads
    # the row), unsorted, padded requests at start 0 length 0 in between.
    starts = np.array([9, 0, 0, 3, 0, 4])
    lens = np.array([5, 0, 3, 1, 0, 2])
    rng = np.random.default_rng(0)
    hist, req, rows, ids, pos, _, _, out = _case(rng, n, T, bs)
    out[:14] = np.arange(1, 15)
    pos[:] = 10  # no sequence start: every window reads its row
    want = _check(n, hist, req, rows, ids, pos, starts, lens, out)
    # The runs' rows really feed the words (the case exercises the history path).
    rows2 = rows + 1
    other = _check(n, hist, req, rows2, ids, pos, starts, lens, out)
    assert not np.array_equal(np.asarray(want[0]), np.asarray(other[0]))


def test_out_loc_zero_inside_runs_and_on_last_tokens():
    n = 3
    rng = np.random.default_rng(1)
    hist, req, rows, ids, pos, starts, lens, out = _case(rng, n, 24, 4, shuffle=False)
    # Zero out_loc on every run's last token: those requests commit the pad row.
    last = np.clip(starts + lens - 1, 0, 23)
    out[last[lens > 0]] = 0
    _check(n, hist, req, rows, ids, pos, starts, lens, out)


def test_image_and_mm_pad_tokens_and_sequence_start():
    n = 4
    T, bs = 12, 3
    starts = np.array([0, 5, 8])
    lens = np.array([5, 3, 4])
    ids = np.array([IMAGE, 2, MM, 4, 5, -1, IMAGE, 8, MM + 0, 1, 2, IMAGE])
    pos = np.array([0, 1, 2, 3, 4, 0, 1, 2, 7, 8, 9, 10])  # request 1 at its start
    out = np.arange(1, T + 1)
    hist = np.full((5, n - 1), 9)
    req = np.array([0, 2, 1])
    rows = np.array([[1, 2, 3], [IMAGE, MM, 5], [MM, 6, IMAGE]])
    _check(n, hist, req, rows, ids, pos, starts, lens, out)
    _check(n, hist, req, rows, ids, pos, starts, lens, out, image_token_id=None)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_all_padding_extend_commits_the_same_pad_row(n):
    # Every request padded: each targets the pad row with the window of token 0,
    # which lies outside every run (row 0 in step_hash_ids).
    rng = np.random.default_rng(2 + n)
    for _ in range(5):
        case = list(_case(rng, n, 8, 4, all_padding=True))
        case[4][:] = rng.integers(0, 3 * n, 8)
        want = _check(n, *case)
        assert (np.asarray(want[0]) == -1).all()
    # A padded request beside a live run whose token 0 is outside it.
    hist, req, rows, ids, pos, _, _, out = _case(rng, n, 8, 3)
    starts, lens = np.array([0, 2, 0]), np.array([0, 4, 0])
    _check(n, hist, req, rows, ids, pos, starts, lens, out)


@pytest.mark.parametrize("T,bs", [(512, 8), (1024, 16), (2048, 64)])
def test_same_op_signature_at_bucket_shapes(T, bs):
    # Same input avals and output avals: the op is called where the extend op was,
    # at the same shapes, so the extend warmup compiles it at the same buckets.
    n, slots = 3, 128
    tables = _tables(n)
    spec = [
        jax.ShapeDtypeStruct(s, jnp.int32)
        for s in (
            (slots + 1, n - 1),
            (bs,),
            (bs, n - 1),
            (T,),
            (T,),
            (bs,),
            (bs,),
            (T,),
        )
    ]
    lowered = [f.lower(*tables, *spec) for f in _jitted(slots, IMAGE)]
    assert lowered[0].in_avals == lowered[1].in_avals
    assert jax.tree.leaves(lowered[0].out_info) == jax.tree.leaves(lowered[1].out_info)


def _hasher(n, slots=8):
    from sglang.srt.layers.engram import EngramHasher

    rng = np.random.default_rng(7)
    hasher = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = n
    hasher.pad_id = PAD_ID
    hasher.image_token_id = IMAGE
    tables = dict(
        token_map=rng.integers(0, 30, VOCAB),
        multipliers=rng.integers(0, 2**40, (2, n)),
        primes=rng.integers(1000, 5000, (2, n - 1, 2)),
        offsets=np.cumsum(rng.integers(0, 5000, (2, (n - 1) * 2)), 1),
    )
    for k, v in tables.items():
        hasher.register_buffer(k, torch.as_tensor(v, dtype=torch.int64))
    hasher.history = None
    hasher.init_history(num_req_slots=slots, device="cpu")
    return hasher


def _owner(n, sliced):
    hasher = _hasher(n)
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS.override(sliced),
    ):
        engram_host._attach_device_history(
            hasher, [(0, None), (1, None)], frozenset({0, 1}), "cpu"
        )
    owner = engram_host.device_history(hasher)
    assert owner._extend_sliced is sliced
    # The owner holds its hasher weakly.
    owner.test_hasher = hasher
    return owner


def _mode(kind):
    return SimpleNamespace(
        is_decode=lambda: kind == "decode",
        is_target_verify=lambda: kind == "verify",
        is_extend=lambda: kind == "extend",
        is_idle=lambda: False,
    )


def _extend_batch(rng, n, T, bs, *, rows, all_padding=False):
    _, req, row_vals, ids, pos, starts, lens, out = _case(
        rng, n, T, bs, slots=8, all_padding=all_padding
    )
    return SimpleNamespace(
        forward_mode=_mode("extend"),
        input_ids=torch.as_tensor(ids),
        positions=torch.as_tensor(pos),
        out_cache_loc=torch.as_tensor(out),
        req_pool_indices=torch.as_tensor(req),
        extend_start_loc=torch.as_tensor(starts),
        extend_seq_lens=torch.as_tensor(lens),
        # Scheduler rows cover the live requests only (padded on the device side).
        engram_history=torch.as_tensor(row_vals[: max(1, bs - 1)]) if rows else None,
    )


@pytest.mark.parametrize("n", [3, 4])
def test_public_stage_flag_off_vs_on(n):
    """Through EngramDeviceHistory.stage: the same staged words and history over a
    sequence of extends (scheduler rows, history rows, all-padding), interleaved
    with decodes that read the committed history."""
    off, on = _owner(n, False), _owner(n, True)
    seed = np.random.default_rng(n).integers(0, VOCAB, tuple(off.history.shape))
    for owner in (off, on):
        owner.history = torch.as_tensor(seed, dtype=torch.int32)
    rng = np.random.default_rng(99 + n)
    for step in range(12):
        kind = step % 4
        if kind == 3:
            bs = 4
            fb = SimpleNamespace(
                forward_mode=_mode("decode"),
                input_ids=torch.as_tensor(rng.integers(0, VOCAB, bs)),
                positions=torch.as_tensor(rng.integers(0, 20, bs)),
                out_cache_loc=torch.as_tensor(rng.integers(0, 3, bs)),
                req_pool_indices=torch.as_tensor(rng.permutation(8)[:bs]),
            )
        else:
            T, bs = [(16, 4), (32, 8), (8, 4)][kind]
            fb = _extend_batch(
                rng, n, T, bs, rows=kind != 1, all_padding=(kind == 2 and step > 4)
            )
        words = [owner.stage(fb.input_ids, fb) for owner in (off, on)]
        assert len(words[0]) == len(words[1]) == 2
        for a, b in zip(*words, strict=True):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert torch.equal(a, b), step
        assert torch.equal(off.history, on.history), step
        assert off.history.dtype == on.history.dtype == torch.int32


@pytest.mark.parametrize("sliced", [False, True])
def test_flag_dispatches_the_extend_to_the_sliced_op(sliced):
    # Spies on both functions: the staged extend traces exactly one of them.
    from unittest.mock import patch

    calls = {"step": 0, "sliced": 0}
    step, sliced_fn = edh.step_hash_ids, edh.extend_hash_ids_sliced

    def spy(name, fn):
        def wrapped(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)

        return wrapped

    with (
        patch.object(edh, "step_hash_ids", spy("step", step)),
        patch.object(edh, "extend_hash_ids_sliced", spy("sliced", sliced_fn)),
    ):
        owner = _owner(3, sliced)
        fb = _extend_batch(np.random.default_rng(5), 3, 16, 4, rows=True)
        owner.stage(fb.input_ids, fb)
    assert calls == ({"step": 0, "sliced": 1} if sliced else {"step": 1, "sliced": 0})
    others = set(owner._ops) - {"extend"}
    assert others == {"decode", "verify", "commit", "write"}


def test_flag_default_off():
    assert tpu_envs.SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS.get() is False


def test_overlapping_runs_are_outside_the_contract():
    # Pins the precondition: overlapping live runs (never built by
    # extend_start_loc / extend_seq_lens) are where the two ops part: the
    # reference takes the first run holding a token, the sliced op lets the
    # second run's head rows overwrite tokens 1-2.
    n = 3
    case = dict(
        hist=np.zeros((3, 2)),
        req=np.array([0, 1]),
        rows=np.array([[1, 2], [8, 9]]),
        ids=np.array([10, 11, 12, 13]),
        pos=np.full(4, 9),
        starts=np.array([0, 1]),
        lens=np.array([4, 2]),
        out=np.arange(1, 5),
    )
    args = [jnp.asarray(v, dtype=jnp.int32) for v in case.values()]
    want, got = (f(*_tables(n), *args) for f in _jitted(2, IMAGE))
    assert not np.array_equal(np.asarray(want[0]), np.asarray(got[0]))
    # Disjoint runs over the same tokens agree.
    disjoint = dict(case, starts=np.array([0, 3]), lens=np.array([3, 1]))
    _check(n, *disjoint.values())
    with pytest.raises(ValueError, match="overlap"):
        edh.check_extend_runs(case["starts"], case["lens"], 4)


@pytest.mark.parametrize(
    "starts,lens,why",
    [
        ([0, 1], [4, 2], "overlap"),
        ([2, 0], [3, 3], "overlap"),
        ([-1, 3], [2, 1], "leave"),
        ([6, 0], [3, 0], "leave"),
        ([0, 2], [2, -1], ">= 0"),
    ],
)
def test_check_extend_runs_rejects_out_of_contract_runs(starts, lens, why):
    with pytest.raises(ValueError, match=why):
        edh.check_extend_runs(np.array(starts), np.array(lens), 8)


def test_check_extend_runs_accepts_caller_layouts():
    # extend_start_loc / extend_seq_lens: the cumulative starts of the live
    # requests, padded with start 0 length 0; unsorted disjoint runs too.
    edh.check_extend_runs(np.array([0, 3, 7, 0, 0]), np.array([3, 4, 1, 0, 0]), 8)
    edh.check_extend_runs(np.array([5, 0, 0, 2]), np.array([3, 2, 0, 3]), 8)
    edh.check_extend_runs(np.array([0, 0]), np.array([0, 0]), 8)


def test_cpu_op_checks_every_staged_extend():
    # The CPU op holds every call's runs to the preconditions, so the existing
    # device-history suites run with the flag on (which drive stage() through
    # the real scheduler-row hooks) assert their runs are disjoint.
    owner = _owner(3, True)
    fb = _extend_batch(np.random.default_rng(6), 3, 16, 4, rows=True)
    fb.extend_start_loc = torch.tensor([0, 1, 0, 0])
    fb.extend_seq_lens = torch.tensor([4, 2, 0, 0])
    with pytest.raises(ValueError, match="overlap"):
        owner.stage(fb.input_ids, fb)


def test_tpu_op_set_keeps_the_extend_op_name():
    # _tpu_ops (decode / extend / verify / commit / write) is built as before; the
    # sliced op is registered under its own name, process-wide once.
    import inspect

    src = inspect.getsource(edh._tpu_ops)
    assert "extend_hash_ids_sliced" not in src
    assert "extend_sliced" in inspect.getsource(edh._tpu_extend_sliced_op)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
