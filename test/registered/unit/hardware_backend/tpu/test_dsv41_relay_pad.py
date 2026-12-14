"""SGLANG_TPU_DSV41_RELAY_PAD: the spec worker's FutureMap relay, its bucket-state
gather, the Engram commit and the live mask run at the batch bucket, never at the
live request count, with every request row bitwise as without the flag.

CPU only: these pin the shapes each op runs at and the values it writes. They do
not show TPU program equality; the TPU post-warm compile census is that gate."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.overrides import TorchFunctionMode

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs as core_envs
from sglang.srt.managers.overlap_utils import (
    FutureMap,
    FutureRelayBuffers,
    RelayPayload,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang_tpu import overlap_utils_tpu
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import base_spec_worker
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative import relay_pad
from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.experimental.speculative.spec_ops import pad_state_rows
from sglang_tpu.experimental.speculative.spec_types import (
    AcceptResult,
    SpecState,
    TpuSpecVerifyInput,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

POOL = 17  # request pool rows; row 0 is the reserved padding row
BUCKET = 8
CAP = 16
SCRATCH = CAP
SENTINEL = 7_777_777
_DSPARK = SimpleNamespace(
    is_none=lambda: False,
    is_some=lambda: True,
    is_ngram=lambda: False,
    is_eagle=lambda: False,
    is_eagle3=lambda: False,
    is_standalone=lambda: False,
    need_topk=lambda: False,
)


@pytest.fixture(autouse=True)
def _isolated():
    relay_pad._reset_for_tests()
    with patch(
        "sglang.srt.speculative.spec_utils.spec_need_hidden_states", lambda: False
    ):
        yield
    relay_pad._reset_for_tests()


def _pool():
    return SimpleNamespace(req_to_token=torch.zeros((POOL, 1), dtype=torch.int64))


def _tpu_fields(future_map):
    # TPU's FutureMap writes by index_copy_ and carries the direct-handoff fields.
    future_map._use_dynamic_index = True
    future_map.tpu_direct_handoff = None
    future_map.tpu_published_seq_lens = None
    return future_map


def _base_map():
    return _tpu_fields(FutureMap("cpu", _DSPARK, _pool(), needs_cpu_seq_lens=False))


def _padded_map(*, serve=True):
    return _tpu_fields(
        relay_pad.PaddedSpecFutureMap(
            "cpu",
            _DSPARK,
            _pool(),
            needs_cpu_seq_lens=False,
            scratch=SCRATCH,
            serve=serve,
        )
    )


def _seed(future_map, values):
    future_map.new_seq_lens_buf[:POOL] = values
    future_map.output_tokens_buf[:POOL] = values + 1000


class _IndexOpRecorder(TorchFunctionMode):
    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.index_copy_:
            index, source = args[2], args[3]
            self.calls.append(("index_copy", int(index.shape[0]), int(source.shape[0])))
        elif func is torch.Tensor.__getitem__:
            key = args[1]
            if isinstance(key, torch.Tensor) and key.dtype == torch.int64:
                self.calls.append(("index", int(key.shape[0])))
        return func(*args, **kwargs)


@contextlib.contextmanager
def _index_ops():
    """Records (op, index rows) of every index_copy_ and tensor gather by index.

    A TorchFunctionMode, not patch.object(torch.Tensor, "__getitem__"): setting and
    deleting that dunder on the class leaves CPython's sq_item slot filled, so every
    tensor then passes PySequence_Check and torch.tensor() of a list of 0-d tensors
    fails in later tests of the same process (test_native_mlp_sync_cache)."""
    calls = []
    with _IndexOpRecorder(calls):
        yield calls


def _live(k):
    # Distinct, non-zero pool rows, not in order.
    return torch.tensor([3, 16, 1, 9, 5, 12, 7, 2][:k], dtype=torch.int64)


def _decode_step(k, *, rows=BUCKET):
    """A decode step's [rows] bucket outputs and the live views the scheduler gets."""
    seq_lens = torch.arange(100, 100 + rows, dtype=torch.int64)
    bonus = torch.arange(500, 500 + rows, dtype=torch.int64)
    # Padded rows hold whatever accept left there; poison them.
    seq_lens[k:] = SENTINEL
    bonus[k:] = SENTINEL
    return seq_lens, bonus, seq_lens[:k], bonus[:k]


def _relay(future_map, live, live_seq_lens, live_bonus):
    future_map.publish(live, live_seq_lens)
    future_map.stash(live, RelayPayload(bonus_tokens=live_bonus))


def _signature(args):
    """A compiled op's specialization: tensor shapes / dtypes / devices and the
    non-tensor values (callables by name)."""
    out = []
    for value in args:
        if isinstance(value, torch.Tensor):
            out.append((tuple(value.shape), value.dtype, value.device.type))
        elif callable(value):
            out.append(getattr(value, "__name__", type(value).__name__))
        else:
            out.append(value)
    return tuple(out)


_RELAY_OPS = ("gather_bucket_rows", "scatter_bucket_rows")


def _direct_compile_static_types():
    """direct_compile's accepted non-tensor input types (_STATIC_INPUT_TYPES), read
    from its own source: the module imports TorchTPU at load."""
    import ast
    import enum
    import os

    import sglang_tpu.compilation as compilation

    path = os.path.join(os.path.dirname(compilation.__file__), "direct_compile.py")
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_STATIC_INPUT_TYPES"
            for t in node.targets
        ):
            return eval(
                compile(ast.Expression(node.value), path, "eval"), {"Enum": enum.Enum}
            )
    raise AssertionError("direct_compile._STATIC_INPUT_TYPES not found")


_STATIC_INPUT_TYPES = _direct_compile_static_types()


def _assert_direct_compile_inputs(name, args):
    """direct_compile's input rule (its leaf loop): every pytree leaf is a TPU
    tensor (any tensor here) or a static primitive; anything else raises
    "Unsupported direct_compile input type" at the op's first compile."""
    from jax import tree_util

    for path, leaf in tree_util.tree_flatten_with_path((args, {}))[0]:
        assert isinstance(leaf, torch.Tensor) or isinstance(
            leaf, _STATIC_INPUT_TYPES
        ), f"{name}: unsupported direct_compile input {type(leaf).__name__} at {path}"


@contextlib.contextmanager
def _compiled_ops(*, device="cpu"):
    """Serving calls and warmups of the relay compiled ops, by (op, signature).

    As on TPU, an op's outputs are fresh buffers (never views of its inputs), and
    every tensor it takes must already be on the device: a host tensor would
    compile its own program at serve time."""
    calls, warmed = [], []
    real = {name: getattr(relay_pad, name) for name in _RELAY_OPS}
    real_decode_op = relay_pad.decode_relay_op
    by_wrapper = {}

    def wrap(name, fn):
        def op(*args, **kwargs):
            assert not kwargs
            _assert_direct_compile_inputs(name, args)
            for value in args:
                if isinstance(value, torch.Tensor):
                    assert value.device.type == device, f"{name}: host tensor"
            calls.append((name, _signature(args)))
            out = fn(*args)
            return tuple(t.clone(memory_format=torch.contiguous_format) for t in out)

        by_wrapper[op] = name
        return op

    decode_ops = {}

    def decode_relay_op(commit, mm_pad_shift):
        key = (commit, mm_pad_shift)
        if key not in decode_ops:
            decode_ops[key] = wrap(
                "decode_relay_step", real_decode_op(commit, mm_pad_shift)
            )
        return decode_ops[key]

    def warmup(op, *args, **kwargs):
        assert not kwargs
        name = by_wrapper.get(op, getattr(op, "__name__", op))
        _assert_direct_compile_inputs(name, args)
        warmed.append((name, _signature(args)))

    with contextlib.ExitStack() as stack:
        for name in _RELAY_OPS:
            stack.enter_context(patch.object(relay_pad, name, wrap(name, real[name])))
        stack.enter_context(patch.object(relay_pad, "decode_relay_op", decode_relay_op))
        for module in (bsw, base_spec_worker):
            stack.enter_context(patch.object(module, "warmup_compiled_op", warmup))
        yield calls, warmed


# --- the padded map -------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 3, BUCKET - 1])
def test_bucket_scatter_keeps_every_request_row_and_publish_stash_skip_it(k):
    base, padded = _base_map(), _padded_map()
    seed = torch.arange(POOL, dtype=torch.int64) * 3
    _seed(base, seed)
    _seed(padded, seed)
    # Scratch rows poisoned: the padded scatter overwrites only them.
    padded.new_seq_lens_buf[POOL : POOL + SCRATCH] = SENTINEL
    padded.output_tokens_buf[POOL : POOL + SCRATCH] = SENTINEL
    seq_lens, bonus, live_seq_lens, live_bonus = _decode_step(k)
    live = _live(k)
    with _index_ops() as base_ops:
        _relay(base, live, live_seq_lens, live_bonus)
    with _index_ops() as ops, _compiled_ops() as (calls, _):
        padded.scatter_bucket(padded.write_index(live, BUCKET), seq_lens, bonus)
        padded.mark_written(live_seq_lens=live_seq_lens, live_bonus=live_bonus)
        _relay(padded, live, live_seq_lens, live_bonus)
    assert base_ops == [("index_copy", k, k)] * 2
    # One compiled op at the bucket; publish / stash of these tensors add nothing.
    buf = (POOL + SCRATCH + 1,)
    assert [c[0] for c in calls] == ["scatter_bucket_rows"]
    assert [s[0] for s in calls[0][1]] == [buf, buf, (BUCKET,), (BUCKET,), (BUCKET,)]
    assert ops == []
    for name in ("new_seq_lens_buf", "output_tokens_buf"):
        assert torch.equal(getattr(padded, name)[:POOL], getattr(base, name))
        # The zero row stays 0; padded values only reached the scratch rows.
        assert int(getattr(padded, name)[padded.zero_row]) == 0
        assert int((getattr(padded, name)[:POOL] == SENTINEL).sum()) == 0
    assert not padded._written_seq_lens_set and not padded._written_bonus_set


@pytest.mark.parametrize("k", [1, 3, BUCKET - 1])
def test_bucket_gather_equals_live_gather_then_zero_padding(k):
    base, padded = _base_map(), _padded_map()
    seed = torch.arange(POOL, dtype=torch.int64) * 3 + 1
    _seed(base, seed)
    _seed(padded, seed)
    padded.new_seq_lens_buf[POOL : POOL + SCRATCH] = SENTINEL
    padded.output_tokens_buf[POOL : POOL + SCRATCH] = SENTINEL
    live = _live(k)
    rpi = torch.zeros((BUCKET,), dtype=torch.int64)
    rpi[:k] = live
    want_bonus, want_seq, _ = pad_state_rows(
        base.output_tokens_buf[live], base.new_seq_lens_buf[live], None, BUCKET
    )
    with _compiled_ops() as (calls, _):
        seq, bonus, mask = padded.gather_bucket(padded.read_index(live, BUCKET), rpi)
    assert calls == [
        (
            "gather_bucket_rows",
            ((((POOL + SCRATCH + 1,), torch.int64, "cpu"),) * 2)
            + ((((BUCKET,), torch.int64, "cpu"),) * 2),
        )
    ]
    assert torch.equal(seq, want_seq) and torch.equal(bonus, want_bonus)
    assert seq.dtype == want_seq.dtype and bonus.dtype == want_bonus.dtype
    assert torch.equal(mask, rpi != 0)


def test_padded_indices_never_name_a_request_row():
    padded = _padded_map()
    live = _live(3)
    write = padded.write_index(live, CAP)
    read = padded.read_index(live, CAP)
    assert torch.equal(write[:3], live) and torch.equal(read[:3], live)
    pad_write = write[3:]
    assert int(pad_write.min()) >= POOL and int(pad_write.max()) < padded.zero_row
    assert len(set(pad_write.tolist())) == pad_write.numel()  # no duplicate scatter
    assert bool((read[3:] == padded.zero_row).all())
    with pytest.raises(ValueError):
        padded.write_index(live, 3 + SCRATCH + 1)


def test_skip_matches_only_the_marked_tensors_once():
    """Filter / merge / extend interleavings: a stale or replaced mark never
    swallows another tensor's store, and a mark is consumed once."""
    padded = _padded_map()
    live3 = _live(3)
    _, _, decode_seq, decode_bonus = _decode_step(3)
    padded.mark_written(live_seq_lens=decode_seq, live_bonus=decode_bonus)
    with _index_ops() as calls:
        # A filtered batch (other tensors, fewer rows) relays live: not swallowed.
        padded.publish(live3[:2], decode_seq[:2].clone())
        # An extend that fell back publishes its own tensor: not swallowed.
        padded.publish(live3, decode_seq.clone())
    assert calls == [("index_copy", 2, 2), ("index_copy", 3, 3)]
    # A later step's mark replaces the stale one; the old tensor relays live again.
    _, _, extend_seq, extend_bonus = _decode_step(3)
    padded.begin_step()
    padded.mark_written(live_seq_lens=extend_seq, live_bonus=extend_bonus)
    with _index_ops() as calls:
        padded.publish(live3, decode_seq)
        padded.publish(live3, extend_seq)  # skipped
        padded.publish(live3, extend_seq)  # consumed: relays live
        padded.stash(live3, RelayPayload(bonus_tokens=extend_bonus))  # skipped
    assert calls == [("index_copy", 3, 3), ("index_copy", 3, 3)]


def test_a_host_tensor_never_reaches_a_relay_compiled_op():
    """On a device relay (meta stands in for the TPU), every relay entry point
    rejects a host tensor before its compiled op, and the serving paths below
    pass device tensors only."""
    relay = relay_pad.PaddedSpecFutureMap(
        "meta", _DSPARK, _pool(), needs_cpu_seq_lens=False, scratch=SCRATCH, serve=False
    )
    host = torch.zeros((BUCKET,), dtype=torch.int64)
    dev = host.to("meta")
    with _compiled_ops(device="meta") as (calls, _):
        for args in ((host, dev, dev), (dev, host, dev), (dev, dev, host)):
            with pytest.raises(ValueError, match="host tensor"):
                relay.scatter_bucket(*args)
        with pytest.raises(ValueError, match="host tensor"):
            relay.gather_bucket(dev, host)
        with pytest.raises(ValueError, match="host tensor"):
            relay.decode_step(SimpleNamespace(), len, (dev, host))
        assert calls == []
        # The indices relay pad builds on the host are uploaded.
        assert relay.write_index(_live(3), BUCKET).device.type == "meta"
        assert relay.read_index(_live(3), BUCKET).device.type == "meta"
        relay.scatter_bucket(relay.write_index(_live(3), BUCKET), dev, dev)
        relay.gather_bucket(relay.read_index(_live(3), BUCKET), dev)
    assert [c[0] for c in calls] == ["scatter_bucket_rows", "gather_bucket_rows"]


def _host_batch(k, *, committed=True):
    spec_info = HostPaddedBlockDraftInput(
        bonus_tokens=torch.zeros((k,), dtype=torch.int64),
        new_seq_lens=torch.zeros((k,), dtype=torch.int64),
    )
    spec_info.future_indices = _live(k)
    spec_info.tpu_host_seq_lens_is_committed = committed
    return SimpleNamespace(
        spec_info=spec_info,
        host_pad_bs=lambda bs: BUCKET,
        seq_lens=torch.zeros((k,), dtype=torch.int64),
    )


def test_resolve_skips_the_live_count_gathers():
    padded = _padded_map()
    batch = _host_batch(3)
    with _index_ops() as calls:
        assert overlap_utils_tpu.resolve_device_accept_seq_lens_tpu(padded, batch)
        padded._resolve_spec_extras(batch)
    assert calls == []
    assert batch.seq_lens is None and batch.spec_info.bonus_tokens is None


def test_resolve_is_unchanged_on_the_base_map():
    base = _base_map()
    batch = _host_batch(3)
    with _index_ops() as calls:
        assert overlap_utils_tpu.resolve_device_accept_seq_lens_tpu(base, batch)
    assert calls == [("index", 3)]
    assert batch.seq_lens.shape == (3,)


# --- the worker's decode cycle --------------------------------------------------

WIDTH = 4  # verify rows (gamma + 1)
HISTORY = (POOL + 1, 3)  # Engram history rows: the pool, then its pad row


class _Bucketer:
    buckets = [1, 2, 4, BUCKET]
    max_val = BUCKET

    def next_bucket(self, n):
        return next(b for b in self.buckets if b >= n)


def _engram_commit():
    """The device history's own commit op on CPU (EngramDeviceHistory's CPU ops:
    commit_history_rows, with acceptance-length shifting and the pad row)."""
    from sglang_tpu.models.deepseek_v41 import engram_device_history

    return engram_device_history._cpu_ops(pad_row=POOL, pad_id=0, image_token_id=None)[
        "commit"
    ]


def _history_owner():
    history = torch.arange(HISTORY[0] * HISTORY[1], dtype=torch.int32).view(HISTORY)
    return SimpleNamespace(commit_op=_engram_commit(), history=history)


def _decode_worker(owner):
    worker = object.__new__(bsw.TpuBlockSpecWorker)
    worker._relay_pad = True
    worker._bucket = None
    worker._relay_write_index = None
    worker._dp_attention = False
    worker.num_verify_rows = WIDTH
    worker.device = "cpu"
    worker._b_bucketer = lambda: _Bucketer()
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            ngram_embedding_manager=SimpleNamespace(engram_hasher=owner)
        )
    )
    worker._block_draft_worker = SimpleNamespace(
        draft_context=contextlib.nullcontext,
        write_draft_kv=lambda **kw: torch.zeros(1),
        swa_ring_pool=None,
    )
    worker._draft_swa_candidates = lambda verify_input: None
    steps = []

    def step(batch, bucket, verify_input, *, grammar_barrier=None):
        state = bucket.state
        pbs = state.seq_lens.shape[0]
        steps.append(bucket)
        accept_lens = torch.where(bucket.live_mask, 2, 0).to(torch.int32)
        accept = AcceptResult(
            num_correct_drafts=accept_lens.to(torch.int64) - 1,
            bonus_tokens=torch.where(bucket.live_mask, state.bonus_tokens + 7, 99),
            accept_tokens=torch.arange(pbs * WIDTH, dtype=torch.int64).view(pbs, WIDTH),
            accept_lens=accept_lens,
            next_seq_lens=state.seq_lens + accept_lens,
            window_tokens=torch.zeros((pbs * WIDTH,), dtype=torch.int64),
            window_seq_lens=state.seq_lens + WIDTH,
            live_mask=bucket.live_mask,
            last_steps=accept_lens.to(torch.int64) - 1,
        )
        rows = SimpleNamespace(
            cache_locs=torch.zeros((pbs, WIDTH), dtype=torch.int64),
            flat_positions=torch.zeros((pbs * WIDTH,), dtype=torch.int64),
            flat_cache_locs=torch.zeros((pbs * WIDTH,), dtype=torch.int64),
        )
        logits = SimpleNamespace(
            hidden_states=torch.zeros((pbs * WIDTH, 2)),
            trim_next_token_outputs=lambda n: None,
        )
        committed = bsw.TpuBlockSpecWorker.commit(
            worker, batch, state, rows, verify_input, logits, accept
        )
        return committed, logits, accept

    worker.step = step
    return worker, steps


def _decode_batch(rows, *, committed_lens):
    k = rows.shape[0]
    spec_info = HostPaddedBlockDraftInput(
        bonus_tokens=None, new_seq_lens=torch.zeros((k,), dtype=torch.int64)
    )
    spec_info.tpu_verify_cache_candidates = torch.zeros(
        (k, 2 * WIDTH), dtype=torch.int64
    )
    spec_info.tpu_committed_lens = committed_lens
    spec_info.tpu_req_pool_indices = rows
    spec_info.tpu_verify_window_rows = WIDTH
    spec_info.tpu_host_seq_lens_is_committed = True
    batch = SimpleNamespace(
        spec_info=spec_info,
        reqs=[object()] * k,
        req_pool_indices=rows.clone(),  # the device rows: a fresh tensor per composition
        req_pool_indices_cpu=rows,
        seq_lens_cpu=committed_lens,
        seq_lens=None,  # the resolve left it unset
        sampling_info=SimpleNamespace(is_all_greedy=True),
        device="cpu",
    )
    batch.batch_size = lambda: k
    return batch


def _run_decode(worker, relay, batch, owner):
    """One scheduler cycle: resolve (skipped), forward, publish, stash."""
    batch.spec_info.future_indices = batch.req_pool_indices
    with (
        patch.object(base_spec_worker, "is_host_padded", lambda info: True),
        patch(
            "sglang_tpu.models.deepseek_v41.engram_host.device_history",
            lambda h: owner,
        ),
        patch.object(bsw, "_device_draft_ring_rows", lambda w: False),
        _index_ops() as ops,
        _compiled_ops() as (calls, _),
    ):
        result = TpuSpecWorker._forward_decode(worker, batch)
        relay.publish(batch.req_pool_indices, result.new_seq_lens)
        relay.stash(
            batch.req_pool_indices,
            RelayPayload.from_draft_input(result.next_draft_input),
        )
    next_spec = result.next_draft_input
    for name in (
        "tpu_verify_cache_candidates",
        "tpu_committed_lens",
        "tpu_req_pool_indices",
    ):
        setattr(next_spec, name, getattr(batch.spec_info, name))
    next_spec.tpu_verify_window_rows = WIDTH
    next_spec.tpu_host_seq_lens_is_committed = True
    batch.spec_info = next_spec
    return result, ops, calls


def _decode_signature(pbs):
    t = lambda *shape, dtype=torch.int64: (tuple(shape), dtype, "cpu")  # noqa: E731
    buf = t(POOL + SCRATCH + 1)
    return (
        t(*HISTORY, dtype=torch.int32),
        t(pbs),
        t(pbs, WIDTH),
        t(pbs),
        t(pbs, dtype=torch.int32),
        buf,
        buf,
        t(pbs),
        t(pbs),
        t(pbs),
    )


def test_decode_cycle_hit_miss_and_bucket_change_with_unset_seq_lens():
    relay = _padded_map()
    seed = torch.arange(POOL, dtype=torch.int64) + 20
    _seed(relay, seed)
    owner = _history_owner()
    worker, steps = _decode_worker(owner)
    rows = torch.tensor([3, 16, 1], dtype=torch.int64)
    batch = _decode_batch(rows, committed_lens=torch.tensor([5, 6, 7]))
    pbs = 4

    # Miss: the bucket gather, then the step's relay; nothing at the live count
    # (the only gathers are the compiled gather's, at the bucket).
    result, ops, calls = _run_decode(worker, relay, batch, owner)
    assert ops == [("index", pbs)] * 2
    assert [c[0] for c in calls] == ["gather_bucket_rows", "decode_relay_step"]
    assert calls[1][1] == _decode_signature(pbs)
    state = steps[-1].state
    assert torch.equal(state.seq_lens, torch.tensor([20 + 3, 20 + 16, 20 + 1, 0]))
    assert torch.equal(state.bonus_tokens, torch.tensor([1023, 1036, 1021, 0]))
    assert torch.equal(relay.new_seq_lens_buf[rows], state.seq_lens[:3] + 2)
    assert torch.equal(relay.output_tokens_buf[rows], state.bonus_tokens[:3] + 7)
    # The commit shifted the live rows' history; other request rows are untouched.
    untouched = torch.arange(HISTORY[0] * HISTORY[1], dtype=torch.int32).view(HISTORY)
    assert not torch.equal(owner.history[rows], untouched[rows])
    assert torch.equal(owner.history[[0, 2, 4]], untouched[[0, 2, 4]])
    assert result.new_seq_lens.shape == (3,)

    # Hit (same composition): the step's relay only.
    _, ops, calls = _run_decode(worker, relay, batch, owner)
    assert ops == [] and [c[0] for c in calls] == ["decode_relay_step"]
    assert torch.equal(relay.new_seq_lens_buf[rows], seed[rows] + 4)

    # Filter to 2 rows (a new composition, bucket 2), then merge to 5 (bucket 8).
    for keep, want in (
        (torch.tensor([3, 1]), 2),
        (torch.tensor([3, 1, 9, 5, 12]), BUCKET),
    ):
        before = relay.new_seq_lens_buf[keep].clone()
        batch = _decode_batch(keep, committed_lens=torch.arange(keep.shape[0]) + 5)
        _, ops, calls = _run_decode(worker, relay, batch, owner)
        assert ops == [("index", want)] * 2
        assert [c[0] for c in calls] == ["gather_bucket_rows", "decode_relay_step"]
        assert calls[1][1] == _decode_signature(want)
        live = keep.shape[0]
        state = steps[-1].state
        assert torch.equal(state.seq_lens[:live], before)
        assert int(state.seq_lens[live:].abs().sum()) == 0
        assert worker._relay_write_index[1].shape == (want,)
    # Scratch and zero rows never leaked into a request row.
    assert int(relay.new_seq_lens_buf[relay.zero_row]) == 0
    assert int(relay.output_tokens_buf[relay.zero_row]) == 0


def test_decode_relay_writes_what_the_eager_commit_and_relay_write():
    """Bitwise vs flag off: the compiled step (with the device history's real CPU
    commit op) leaves the history and the request rows as the host reference
    commit (engram_host.commit_engram_history: n - 1 shifting by acceptance
    length, multimodal clamp, pad row) followed by the live publish / stash."""
    from sglang_tpu.models.deepseek_v41 import engram_host

    k, pbs = 3, BUCKET
    seed = torch.arange(POOL, dtype=torch.int64) * 7
    base, relay = _base_map(), _padded_map()
    _seed(base, seed)
    _seed(relay, seed)
    relay.new_seq_lens_buf[POOL:] = SENTINEL  # scratch rows poisoned
    relay.new_seq_lens_buf[relay.zero_row] = 0
    history = torch.arange(HISTORY[0] * HISTORY[1], dtype=torch.int32).view(HISTORY)
    rpi = torch.zeros((pbs,), dtype=torch.int64)
    rpi[:k] = _live(k)
    prev = torch.tensor([2_000_000, 41, 42] + [SENTINEL] * (pbs - k))  # one clamps
    accept_tokens = torch.full((pbs, WIDTH), -1, dtype=torch.int64)
    accept_tokens[:k, :3] = torch.tensor([[5, 6, 7], [8, 9, 10], [11, 12, 13]])
    accept_tokens[k:] = SENTINEL
    lens = torch.zeros((pbs,), dtype=torch.int32)
    lens[:k] = torch.tensor([1, 2, 4], dtype=torch.int32)  # shift 1, 2 and 4 ids
    seq_lens, bonus, live_seq, live_bonus = _decode_step(k)
    reference = SimpleNamespace(
        history=history.clone(), max_ngram_size=HISTORY[1] + 1, pad_row=POOL
    )
    engram_host.commit_engram_history(
        reference,
        verify_ids_2d=bsw.committed_verify_ids(prev, accept_tokens),
        req_pool_indices=rpi,
        commit_lens=lens,
    )
    _relay(base, _live(k), live_seq, live_bonus)
    owner = SimpleNamespace(history=history.clone())
    with _compiled_ops() as (calls, _):
        relay.decode_step(
            owner,
            relay_pad.decode_relay_op(_engram_commit(), 1_000_000),
            (
                owner.history,
                prev,
                accept_tokens,
                rpi,
                lens,
                relay.new_seq_lens_buf,
                relay.output_tokens_buf,
                relay.write_index(_live(k), pbs),
                seq_lens,
                bonus,
            ),
        )
    assert [c[0] for c in calls] == ["decode_relay_step"]
    assert torch.equal(owner.history[:POOL], reference.history[:POOL])
    assert not torch.equal(owner.history[_live(k)], history[_live(k)])
    for name in ("new_seq_lens_buf", "output_tokens_buf"):
        assert torch.equal(getattr(relay, name)[:POOL], getattr(base, name))
        assert int(getattr(relay, name)[relay.zero_row]) == 0


def test_idle_rank_commit_runs_no_relay_and_touches_no_state():
    """An idle DP rank (no live rows) reaches commit through the idle step at a
    peer's bucket: under relay pad it relays nothing and leaves the history."""
    relay = _padded_map()
    _seed(relay, torch.arange(POOL, dtype=torch.int64))
    before = (relay.new_seq_lens_buf.clone(), relay.output_tokens_buf.clone())
    owner = _history_owner()
    history = owner.history.clone()
    worker, _ = _decode_worker(owner)
    pbs = 4
    verify_input = TpuSpecVerifyInput.idle(
        verify_window_rows=WIDTH, padded_bs=pbs, device="cpu"
    )
    zeros = torch.zeros((pbs,), dtype=torch.int64)
    state = SpecState(bonus_tokens=zeros, seq_lens=zeros, req_pool_indices=zeros)
    live = torch.zeros((pbs,), dtype=torch.bool)
    accept = AcceptResult(
        num_correct_drafts=zeros,
        bonus_tokens=zeros,
        accept_tokens=torch.zeros((pbs, WIDTH), dtype=torch.int64),
        accept_lens=zeros.to(torch.int32),
        next_seq_lens=zeros,
        window_tokens=torch.zeros((pbs * WIDTH,), dtype=torch.int64),
        window_seq_lens=zeros,
        live_mask=live,
        last_steps=zeros,
    )
    rows = SimpleNamespace(
        cache_locs=torch.zeros((pbs, WIDTH), dtype=torch.int64),
        flat_positions=torch.zeros((pbs * WIDTH,), dtype=torch.int64),
        flat_cache_locs=torch.zeros((pbs * WIDTH,), dtype=torch.int64),
    )
    logits = SimpleNamespace(hidden_states=torch.zeros((pbs * WIDTH, 2)))
    batch = SimpleNamespace(reqs=[], req_pool_indices=None, batch_size=lambda: 0)
    with (
        patch.object(bsw, "_device_draft_ring_rows", lambda w: False),
        _index_ops() as ops,
        _compiled_ops() as (calls, _),
    ):
        committed = bsw.TpuBlockSpecWorker.commit(
            worker, batch, state, rows, verify_input, logits, accept
        )
    assert calls == [] and ops == []
    assert committed.state.seq_lens.shape == (pbs,)
    assert torch.equal(owner.history, history)
    assert torch.equal(relay.new_seq_lens_buf, before[0])
    assert torch.equal(relay.output_tokens_buf, before[1])


# --- the extend relay ----------------------------------------------------------


def _extend_worker(relay_pad_on=True):
    worker = object.__new__(bsw.TpuBlockSpecWorker)
    worker.device = "cpu"
    worker._relay_pad = relay_pad_on
    worker._dp_attention = True  # attention DP: the target tokens sync at the cap
    worker._compile_policy = lambda: SimpleNamespace(_extend_compile_cap=lambda: CAP)
    worker._tp_sync = SimpleNamespace(sync=lambda site, t: t.clone())
    return worker


def _extend_batch(rows, lens, *, seq_sum=None):
    return SimpleNamespace(
        seq_lens=lens.clone(),  # the device tensor the scheduler uploaded
        seq_lens_cpu=lens,
        seq_lens_sum=int(lens.sum()) if seq_sum is None else seq_sum,
        req_pool_indices_cpu=rows,
        req_pool_indices=rows.clone(),
        reqs=[object()] * rows.shape[0],
    )


def _run_extend(worker, batch, sampled):
    """extend() with the target forward and the draft KV write stubbed."""
    logits = SimpleNamespace(
        hidden_states=torch.zeros((8, 2)), hidden_states_token_indices=None
    )
    result = GenerationBatchResult(logits_output=logits, next_token_ids=sampled)
    worker._target_worker = SimpleNamespace(
        forward_batch_generation=lambda batch, **kw: result
    )
    worker._write_extend_draft_kv = lambda batch, hidden: torch.zeros(1)
    return bsw.TpuBlockSpecWorker.extend(worker, batch, pp_proxy_tensors=None)


# A greedy extend samples int64 tokens at the batch bucket; a sampled one (or a
# folded replay's gathered rows) may sample all cap rows, as int32.
@pytest.mark.parametrize(
    "rows, dtype", [(4, torch.int64), (CAP, torch.int64), (4, torch.int32)]
)
@pytest.mark.parametrize("k", [1, 3])
def test_extend_relay_is_one_compiled_op_at_the_cap_and_keeps_rows(k, rows, dtype):
    base, relay = _base_map(), _padded_map()
    seed = torch.arange(POOL, dtype=torch.int64) * 5
    _seed(base, seed)
    _seed(relay, seed)
    relay.new_seq_lens_buf[POOL : POOL + SCRATCH] = SENTINEL
    live = torch.tensor([4, 11, 2], dtype=torch.int64)[:k]
    lens = torch.tensor([30, 31, 32], dtype=torch.int64)[:k]
    sampled = torch.full((rows,), SENTINEL, dtype=dtype)
    sampled[:k] = torch.tensor([60, 61, 62], dtype=dtype)[:k]
    with _index_ops() as ops, _compiled_ops() as (calls, _):
        result = _run_extend(_extend_worker(), _extend_batch(live, lens), sampled)
        _relay(relay, live, result.new_seq_lens, result.next_draft_input.bonus_tokens)
    off = _run_extend(
        _extend_worker(relay_pad_on=False), _extend_batch(live, lens), sampled
    )
    _relay(base, live, off.new_seq_lens, off.next_draft_input.bonus_tokens)
    # The same tokens; int64 under relay pad, cast at the cap (never at k).
    assert torch.equal(result.next_token_ids, off.next_token_ids.to(torch.int64))
    bonus = result.next_draft_input.bonus_tokens
    assert bonus.dtype == torch.int64 and bonus._base is not None
    assert bonus._base.shape == (CAP,)  # a view of the cap tokens: no live-bs cast
    assert ops == []
    buf = ((POOL + SCRATCH + 1,), torch.int64, "cpu")
    cap = ((CAP,), torch.int64, "cpu")
    assert calls == [("scatter_bucket_rows", (buf, buf, cap, cap, cap))]
    for name in ("new_seq_lens_buf", "output_tokens_buf"):
        assert torch.equal(getattr(relay, name)[:POOL], getattr(base, name))
        assert int(getattr(relay, name)[relay.zero_row]) == 0


@pytest.mark.parametrize("case", ["stale-sum", "no-host-rows"])
def test_extend_without_consistent_host_rows_keeps_the_live_relay(case):
    relay = _padded_map()
    rows = torch.tensor([4, 11], dtype=torch.int64)
    lens = torch.tensor([30, 31], dtype=torch.int64)
    batch = _extend_batch(rows, lens, seq_sum=1 if case == "stale-sum" else None)
    if case == "no-host-rows":
        batch.req_pool_indices_cpu = None
    sampled = torch.tensor([7, 8], dtype=torch.int64)
    with _index_ops() as ops, _compiled_ops() as (calls, _):
        result = _run_extend(_extend_worker(), batch, sampled)
        _relay(relay, rows, result.new_seq_lens, result.next_draft_input.bonus_tokens)
    assert calls == []
    assert [o for o in ops if o[0] == "index_copy"] == [("index_copy", 2, 2)] * 2
    assert torch.equal(relay.new_seq_lens_buf[rows], lens)
    assert torch.equal(relay.output_tokens_buf[rows], sampled)


# --- warmup = serving's compiled-op shapes -------------------------------------


def _warm_worker():
    runner = SimpleNamespace(spec_algorithm=_DSPARK, req_to_token_pool=_pool())
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=runner),
        device="cpu",
        _b_bucketer=lambda: SimpleNamespace(buckets=[1, 2, 4, BUCKET]),
        _compile_policy=lambda: SimpleNamespace(_extend_compile_cap=lambda: CAP),
    )
    worker._device_zeros = lambda rows: torch.zeros((rows,), dtype=torch.int64)
    worker._relay_warmup_map = lambda: TpuSpecWorker._relay_warmup_map(worker)
    return worker


def test_warmup_compiles_the_gather_and_extend_scatter_serving_calls():
    relay_pad.configure(SCRATCH)
    relay = _padded_map(serve=False)
    with _compiled_ops() as (served, warmed):
        TpuSpecWorker._warmup_relay_pad(_warm_worker())
        # Serving: a bucket miss and an extend at live counts 1, 3 and bucket - 1.
        for k in (1, 3, BUCKET - 1):
            pbs = _Bucketer().next_bucket(k)
            rpi = torch.zeros((pbs,), dtype=torch.int64)
            rpi[:k] = _live(k)
            relay.gather_bucket(relay.read_index(_live(k), pbs), rpi)
            relay.scatter_bucket(
                relay.write_index(_live(k), CAP),
                torch.zeros((CAP,), dtype=torch.int64),
                torch.zeros((CAP,), dtype=torch.int64),
            )
    assert set(served) <= set(warmed)
    assert len(warmed) == len(set(warmed)) == 4 + 1  # buckets, then the cap
    with pytest.raises(RuntimeError):
        relay_pad.served_map()  # the warmup map is a scratch map


def test_decode_step_warmup_compiles_the_serving_call_at_every_bucket():
    relay_pad.configure(SCRATCH)
    owner = _history_owner()
    worker, _ = _decode_worker(owner)
    worker.target_worker.model_runner.spec_algorithm = _DSPARK
    worker.target_worker.model_runner.req_to_token_pool = _pool()
    worker._bucket_sizes = lambda: tuple(_Bucketer.buckets)
    worker._sim_accept_compiled_enabled = lambda: False
    relay = _padded_map()
    _seed(relay, torch.arange(POOL, dtype=torch.int64))
    with (
        patch(
            "sglang_tpu.models.deepseek_v41.engram_host.device_history",
            lambda h: owner,
        ),
        _compiled_ops() as (_, warmed),
    ):
        bsw.TpuBlockSpecWorker._warmup_engram_commit_ids(worker)
    # Real accepts at WIDTH rows: the warmup's shapes and dtypes are serving's.
    assert warmed == [
        ("decode_relay_step", _decode_signature(b)) for b in _Bucketer.buckets
    ]
    # Serving at live counts 1, 3 and bucket - 1 hits these signatures.
    for k in (1, 3, BUCKET - 1):
        batch = _decode_batch(_live(k), committed_lens=torch.arange(k) + 5)
        _, _, calls = _run_decode(worker, relay, batch, owner)
        assert ("decode_relay_step", calls[-1][1]) in warmed


# --- engagement ---------------------------------------------------------------------


def _materialize(future_map, *, experimental=True):
    from sglang_tpu.hooks.experimental_spec import materialize_future_map

    with (
        patch(
            "sglang_tpu.hooks.experimental_spec.is_experimental_spec",
            lambda algo: experimental,
        ),
        patch(
            "sglang_tpu.compilation.recompilation_checker.snapshot_recompilation_baseline",
            lambda: None,
        ),
        patch.object(torch.accelerator, "synchronize", lambda: None),
    ):
        return materialize_future_map(future_map, _DSPARK, "cpu", _pool())


def test_flag_off_is_inert():
    assert tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD.get() is False
    assert TpuSpecWorker._relay_pad is False
    assert not relay_pad.enabled()
    out = _materialize(_base_map())
    assert type(out) is FutureMap and out.output_tokens_buf.shape == (POOL,)


def test_flag_on_then_flag_off_worker_in_one_process():
    """A flag-off worker after a flag-on one (same process) serves the plain map:
    every worker configures the relay at init, and the hook reads the flag."""
    with tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD.override(True):
        relay_pad.configure(SCRATCH)
        out = _materialize(_base_map())
        assert isinstance(out, relay_pad.PaddedSpecFutureMap)
        assert out.output_tokens_buf.shape == (POOL + SCRATCH + 1,)
        assert relay_pad.served_map() is out
    # The env off with a stale configuration: still the plain map.
    assert type(_materialize(_base_map())) is FutureMap
    # A flag-off worker's init configures it off: the served map is dropped too,
    # and the flag without a configuring worker is refused, not half-served.
    relay_pad.configure(None)
    with pytest.raises(RuntimeError):
        relay_pad.served_map()
    with (
        tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD.override(True),
        pytest.raises(ValueError, match="TPU spec worker"),
    ):
        _materialize(_base_map())


def test_refused_without_the_tpu_spec_worker():
    """The flag on a V4.1 server the TPU spec worker does not serve (core DSpark)
    is refused, and the map hook never hands that server a padded map."""
    from sglang_tpu.models.deepseek_v41 import compile_policy

    with tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD.override(True):
        relay_pad.configure(SCRATCH)  # even after a previous TpuSpecWorker
        with pytest.raises(ValueError, match="TPU spec worker"):
            _materialize(_base_map(), experimental=False)
        with (
            patch("sglang_tpu.experimental.is_experimental_spec", lambda a: False),
            pytest.raises(ValueError, match="TPU spec worker"),
        ):
            compile_policy._refuse_relay_pad_off_spec_worker(_DSPARK)
        with pytest.raises(ValueError, match="TPU spec worker"):
            compile_policy._refuse_relay_pad_off_spec_worker(None)
    compile_policy._refuse_relay_pad_off_spec_worker(None)  # flag off: nothing


def test_padded_map_refuses_a_static_verify_relay_or_a_confidence_relay():
    from sglang.srt.managers import overlap_utils

    relay = FutureRelayBuffers(req_pool_size=POOL, device="cpu")
    with (
        patch.object(overlap_utils, "_offered_relay", relay),
        pytest.raises(ValueError, match="POST_FOLD"),
    ):
        _padded_map()
    with (
        patch.object(overlap_utils, "ConfidenceRelay", lambda **kw: None),
        pytest.raises(ValueError, match="confidence"),
    ):
        relay_pad.PaddedSpecFutureMap(
            "cpu", _DSPARK, _pool(), needs_confidence_relay=True, scratch=SCRATCH
        )


def test_every_worker_init_configures_the_relay_off_first():
    configured = []

    class _Stop(Exception):
        pass

    def configure(rows):
        configured.append(rows)
        raise _Stop

    with patch.object(relay_pad, "configure", configure), pytest.raises(_Stop):
        TpuSpecWorker.__init__(
            object.__new__(bsw.TpuBlockSpecWorker), object(), object(), 4
        )
    # Off before anything else; init_cuda_graphs turns it on under the flag.
    assert configured == [None]


def _deployment(**over):
    from sglang_tpu.models.deepseek_v41 import compile_policy

    values = dict(
        tp=8,
        ep=8,
        pp=1,
        cp=1,
        dp=8,
        disagg="null",
        mixed=False,
        overlap_off=False,
        tracer="direct",
        history=True,
        hbm="all",
        tp_draws=True,
        post_fold=False,
        compile=True,
    )
    values.update(over)
    parallel = SimpleNamespace(
        tp_size=values["tp"],
        moe_ep_size=values["ep"],
        pp_size=values["pp"],
        attn_cp_size=values["cp"],
        attn_dp_size=values["dp"],
    )
    return [
        patch.object(compile_policy, "get_parallel", lambda: parallel),
        patch(
            "sglang.srt.layers.dp_attention.deployment_attn_dp_size",
            lambda: values["dp"],
        ),
        patch(
            "sglang.srt.runtime_context.get_disagg",
            lambda: SimpleNamespace(disaggregation_mode=values["disagg"]),
        ),
        patch(
            "sglang.srt.runtime_context.get_schedule",
            lambda: SimpleNamespace(
                enable_mixed_chunk=values["mixed"],
                disable_overlap_schedule=values["overlap_off"],
            ),
        ),
        patch(
            "sglang.srt.runtime_context.get_exec",
            lambda: SimpleNamespace(
                graph=SimpleNamespace(tpu_compile_tracer=values["tracer"])
            ),
        ),
        patch("sglang_tpu.experimental.is_experimental_spec", lambda algo: True),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(values["history"]),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override(values["hbm"]),
        tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.override(values["tp_draws"]),
        core_envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD.override(values["post_fold"]),
        core_envs.SGLANG_ENABLE_TORCH_COMPILE.override(values["compile"]),
    ]


def _runner(model_type="deepseek_v41", dspark=True):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        spec_algorithm=SimpleNamespace(is_dspark=lambda: dspark),
        is_draft_worker=False,
    )


def test_refused_outside_the_served_deployment():
    from sglang_tpu.models.deepseek_v41.compile_policy import check_relay_pad_config

    def check(runner=None, carries=False, **over):
        with contextlib.ExitStack() as stack:
            for p in _deployment(**over):
                stack.enter_context(p)
            check_relay_pad_config(
                model_runner=runner or _runner(), carries_draft_state=carries
            )

    check()  # the served deployment
    for runner, carries, over, reason in [
        (_runner(model_type="qwen3"), False, {}, "not DeepSeek-V4.1"),
        (_runner(dspark=False), False, {}, "not DSpark"),
        (None, True, {}, "per-request carry"),
        (None, False, {"dp": 4}, "attention is not DP 8"),
        # DP 16 admits the launch-prep flags, not the relay pad (unchecked there).
        (None, False, {"dp": 16, "tp": 16, "ep": 16}, "attention is not DP 8 with"),
        (None, False, {"overlap_off": True}, "overlap scheduling is off"),
        (None, False, {"mixed": True}, "mixed chunk"),
        (None, False, {"disagg": "decode"}, "disaggregated"),
        (None, False, {"tracer": "dynamo"}, "compile tracer"),
        (None, False, {"history": False}, "device history is off"),
        (None, False, {"post_fold": True}, "POST_FOLD"),
        (None, False, {"compile": False}, "torch compile is off"),
        (None, False, {"ep": 4}, "MoE is not EP 8"),
        (None, False, {"pp": 2}, "pipeline parallelism"),
        (None, False, {"cp": 2}, "context parallelism"),
    ]:
        with pytest.raises(ValueError, match=reason):
            check(runner, carries, **over)


@pytest.mark.parametrize(
    "history,hbm,admitted",
    [
        # Engram HBM + the device history (as layout 2 runs it): admitted.
        (True, "all", True),
        (True, "first", True),
        # Host Engram (ENGRAM_HBM off), with or without the history flag, or HBM
        # without the history: refused, the relay needs the device verify commit.
        (False, "off", False),
        (True, "off", False),
        (False, "all", False),
    ],
)
@pytest.mark.parametrize("ep", [4, 8])
def test_tp8_layout_relay_pad_needs_the_device_history(history, hbm, admitted, ep):
    """The shared whitelist (compile_policy._attn_tp_host_cut_layout) admits the
    TP8 layout (tp 8, attention DP 1) for the relay pad exactly when the Engram
    device history serves it (ENGRAM_HBM on and ENGRAM_HBM_DEVICE_HISTORY), at
    layout 2's EP 4 and at EP 8. With host Engram the relay pad stays refused
    with its own reason (its decode launch takes the device history's verify
    commit), and the deployment reasons as before; without the TP8 layout flag
    the TP8 shape is refused whatever the history."""
    from sglang_tpu import attn_tp_runtime
    from sglang_tpu.models.deepseek_v41 import compile_policy

    def check(tp8_layout=True):
        with contextlib.ExitStack() as stack:
            for p in _deployment(dp=1, tp=8, ep=ep, history=history, hbm=hbm):
                stack.enter_context(p)
            stack.enter_context(
                patch.object(
                    attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: tp8_layout
                )
            )
            compile_policy.check_relay_pad_config(
                model_runner=_runner(), carries_draft_state=False
            )

    if admitted:
        check()
    else:
        with pytest.raises(ValueError, match="need the relay pad") as refused:
            check()
        message = str(refused.value)
        assert "only with the Engram device history" in message
        assert "verify commit" in message and "EAGER_INT32_INPUTS" in message
        # The deployment rules refuse the layout too (as before this change).
        assert "attention is not DP 8" in message
        assert ("MoE is not EP 8" in message) is (ep == 4)
    with pytest.raises(ValueError, match="attention is not DP 8") as refused:
        check(tp8_layout=False)
    assert "only with the Engram device history" not in str(refused.value)


@pytest.mark.parametrize("ep", [4, 8])
def test_tp8_layout_relay_pad_needs_tp_draws(ep):
    """With the device history but without SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC
    the TP8 relay pad is refused (its extend relays the TP-deterministic draw's cap rows);
    DP8 never reads the TP-deterministic flag."""
    from sglang_tpu import attn_tp_runtime
    from sglang_tpu.models.deepseek_v41 import compile_policy

    with contextlib.ExitStack() as stack:
        for p in _deployment(dp=1, tp=8, ep=ep, tp_draws=False):
            stack.enter_context(p)
        stack.enter_context(
            patch.object(attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: True)
        )
        with pytest.raises(ValueError, match="TP-deterministic extend draws") as r:
            compile_policy.check_relay_pad_config(
                model_runner=_runner(), carries_draft_state=False
            )
    assert "attention is not DP" not in str(r.value)
    with contextlib.ExitStack() as stack:
        for p in _deployment(tp_draws=False):
            stack.enter_context(p)
        compile_policy.check_relay_pad_config(
            model_runner=_runner(), carries_draft_state=False
        )


def test_dp8_relay_admission_never_reads_the_tp8_history_predicate():
    """DP8 (attention TP 1) admits the relay pad without consulting the TP8 relay
    predicate (byte-identical DP8 admission)."""
    from sglang_tpu.models.deepseek_v41 import compile_policy

    with contextlib.ExitStack() as stack:
        for p in _deployment(hbm="off"):
            stack.enter_context(p)
        stack.enter_context(
            patch.object(
                compile_policy,
                "_tp8_engram_device_history",
                side_effect=AssertionError("consulted"),
            )
        )
        stack.enter_context(
            patch.object(
                compile_policy,
                "_attn_tp_host_cut_layout",
                side_effect=AssertionError("consulted"),
            )
        )
        compile_policy.check_relay_pad_config(
            model_runner=_runner(), carries_draft_state=False
        )


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))


def test_mixed_step_keeps_both_halves_pending():
    """SGLANG_TPU_DSV41_RELAY_PAD_MIXED: a MIXED step marks its verify half and
    its prompt half; both publishes / stashes skip their store (each consumed
    once), and the next step's first mark drops any left over."""
    padded = _padded_map()
    live3 = _live(3)
    _, _, v_seq, v_bonus = _decode_step(3)
    _, _, p_seq, p_bonus = _decode_step(3)
    padded.begin_step()
    padded.mark_written(live_seq_lens=v_seq, live_bonus=v_bonus)  # verify half
    padded.mark_written(live_seq_lens=p_seq, live_bonus=p_bonus)  # prompt half
    with _index_ops() as calls:
        padded.publish(live3, v_seq)
        padded.stash(live3, RelayPayload(bonus_tokens=v_bonus))
        padded.publish(live3, p_seq)
        padded.stash(live3, RelayPayload(bonus_tokens=p_bonus))
    assert calls == []  # all four stores skipped
    with _index_ops() as calls:
        padded.publish(live3, p_seq)  # consumed: relays live
    assert calls == [("index_copy", 3, 3)]
    # A leftover mark does not survive into the next step.
    padded.mark_written(live_seq_lens=v_seq, live_bonus=v_bonus)
    padded.begin_step()
    _, _, n_seq, n_bonus = _decode_step(3)
    padded.mark_written(live_seq_lens=n_seq, live_bonus=n_bonus)
    with _index_ops() as calls:
        padded.publish(live3, v_seq)
    assert calls == [("index_copy", 3, 3)]
    assert len(padded._written_seq_lens_set) == 1


@pytest.mark.parametrize(
    "mixed,relay,raises",
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_relay_pad_mixed_refuses_without_the_relay_pad(mixed, relay, raises):
    with tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD_MIXED.override(mixed):
        if raises:
            with pytest.raises(ValueError, match="needs SGLANG_TPU_DSV41_RELAY_PAD"):
                relay_pad.check_mixed_flag(relay)
        else:
            relay_pad.check_mixed_flag(relay)


def test_begin_step_drops_stale_marks_even_without_a_new_mark():
    """A mark left over from step K never skips a store in step K + 1, even when
    step K + 1 marks nothing (an eager fallback step): begin_step drops it."""
    padded = _padded_map()
    live3 = _live(3)
    _, _, seq, bonus = _decode_step(3)
    padded.begin_step()
    padded.mark_written(live_seq_lens=seq, live_bonus=bonus)  # never consumed
    padded.begin_step()  # step K + 1: no mark
    with _index_ops() as calls:
        padded.publish(live3, seq)
    assert calls == [("index_copy", 3, 3)]
    assert not padded._written_seq_lens_set and not padded._written_bonus_set


def test_module_begin_step_is_a_noop_without_a_served_map():
    relay_pad._reset_for_tests()
    relay_pad.begin_step()  # no padded map yet (e.g. before the scheduler built it)
