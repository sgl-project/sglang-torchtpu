"""Host cut set 1 on the TP8 layout's spec cycle, each flag on vs off on CPU.

- SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE (hooks/verify_scalar_cache.py): the real
  TpuSpecWorker._prepare_verify_forward_batch / ForwardBatch.init_new without
  attention DP, over >= 50 verifies at 6 rows (one request) and >= 50 at 12 rows
  (two), with a join and a leave between them. Every ForwardBatch field (tensors
  bitwise with dtype / shape / stride / device, and the alias pattern) and the
  ScheduleBatch view agree; on a stand-in device the eager op stream differs only
  by the removed per-verify uploads.
- SGLANG_TPU_DSV41_VERIFY_WINDOW_NUMPY_STAGE (spec_utils.padded_h2d_with_column):
  test_dsv41_relay_pad_c4's TP8 world (the scheduler's prepare / resolve, the real
  from_batch, draft / verify / accept / commit, the Engram history, draft KV writes)
  over the same join / leave script, EAGER_INT32_INPUTS on and off. Verify windows
  (bytes, dtype, shape), draft and verify inputs, draft KV rows, tokens, accept
  lengths, the KV pool and the history are identical at every step.
- Both flags together on that world.
- A CPU microbench of the host us each cut saves per step (``-k microbench -s``).
"""

from __future__ import annotations

import contextlib
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_relay_pad_c4 as RP  # noqa: E402
import test_native_mlp_sync_cache as NM  # noqa: E402

from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn  # noqa: E402
from sglang.srt.model_executor.cuda_graph_config import (  # noqa: E402
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import spec_types, spec_utils  # noqa: E402
from sglang_tpu.experimental.speculative.base_spec_worker import (  # noqa: E402
    TpuSpecWorker,
)
from sglang_tpu.hooks import mlp_sync_cache, verify_scalar_cache  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

ROWS = NM.ROWS
STEADY = 55  # verifies per phase (>= 50)
SCALAR = "SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE"
NUMPY_STAGE = "SGLANG_TPU_DSV41_VERIFY_WINDOW_NUMPY_STAGE"
INT32 = "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS"


@pytest.fixture(autouse=True)
def _reset():
    mlp_sync_cache.reset()
    verify_scalar_cache.reset()
    spec_utils._WINDOW_NUMPY_STAGE.clear()
    yield
    mlp_sync_cache.reset()
    verify_scalar_cache.reset()
    spec_utils._WINDOW_NUMPY_STAGE.clear()


# --- (a) the verify count scalar without attention DP ------------------------------


@pytest.fixture
def server_args():
    """test_native_mlp_sync_cache's published server args, for the verify build."""
    override = get_context().override_server_args(
        tp_size=NM.DP,
        attn_dp_size=NM.DP,
        cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=[])),
    )
    override.install()
    yield
    override.restore()


@contextlib.contextmanager
def _tp8_serving():
    """The TP8 layout's verify build: no attention DP; EP > 1, so the count is set."""
    with NM._serving(dp=False):
        yield


@contextlib.contextmanager
def _scalar_hooks(on: bool):
    if not on:
        yield
        return
    targets = [
        (
            TpuSpecWorker,
            "_prepare_verify_forward_batch",
            verify_scalar_cache.prepare_verify_forward_batch,
        ),
        (
            ForwardBatch,
            "_init_num_token_non_padded",
            verify_scalar_cache.init_num_token_non_padded,
        ),
    ]
    with contextlib.ExitStack() as stack:
        for owner, name, hook in targets:
            original = getattr(owner, name)
            stack.enter_context(
                patch.object(owner, name, _wrap_fn(original, hook, HookType.AROUND))
            )
        yield


def _tp8_view(seq_lens: list, device, *, extend_in_batch=False):
    """The bucket-padded verify view of a TP8 rank (no DP counts on the batch)."""
    step = NM._Step([0] * NM.DP, list(seq_lens), extend_in_batch=extend_in_batch)
    step.live[NM.RANK] = len(seq_lens)
    batch, spec = NM._verify_view(step, device)
    batch.global_num_tokens = None
    batch.global_num_tokens_for_logprob = None
    return batch, spec


def _join_leave_lens() -> list:
    """Committed lengths per verify: 1 request (6 rows), a second joins (12 rows),
    the first leaves (6 rows), then a third joins and an extend rides along."""
    lens = [[100 + 3 * i] for i in range(STEADY)]
    lens += [[265 + 3 * i, 40 + 2 * i] for i in range(STEADY)]
    lens += [[150 + 4 * i] for i in range(8)]
    lens += [[182 + 3 * i, 30 + i, 77 + i] for i in range(4)]  # bucket 4
    return lens


def _verify_sequence(*, on: bool, device="cpu", extend_at=()):
    rank = NM._Rank(torch.device(device))
    snaps = []
    with _tp8_serving(), _scalar_hooks(on):
        for i, lens in enumerate(_join_leave_lens()):
            batch, spec = _tp8_view(lens, rank.device, extend_in_batch=i in extend_at)
            verify = TpuSpecWorker._prepare_verify_forward_batch(
                rank.worker, batch, spec
            )
            snaps.append((NM._snapshot(verify), {}, NM._snapshot(batch)))
    return snaps


def test_scalar_cache_verify_batches_match_off(server_args):
    off, on = _verify_sequence(on=False), _verify_sequence(on=True)
    NM._assert_same(off, on)
    rows = [s[0]["global_num_token_non_padded_cpu"] for s in on]
    assert rows.count(ROWS) >= 50 and rows.count(2 * ROWS) >= 50
    c = verify_scalar_cache._counts
    assert c["scope"] == len(off) and c["cached"] == len(off)
    # The first lookup uploaded every bucket's count; every later one hit.
    assert mlp_sync_cache._counts["scalar_miss"] == len(NM.BUCKETS)
    assert mlp_sync_cache._counts["scalar_hit"] == len(off)


def test_scalar_cache_on_a_device_stand_in_and_extend_passes_through(server_args):
    off = _verify_sequence(on=False, device="meta", extend_at=(3,))
    on = _verify_sequence(on=True, device="meta", extend_at=(3,))
    NM._assert_same(off, on)
    assert verify_scalar_cache._counts["skip_extend"] == 1


def test_scalar_cache_passes_through_under_attention_dp(server_args):
    """With attention DP the MLP-sync cache owns the scalar; this hook is inert."""
    steps = NM.TRANSITIONS["composition_change"]
    rank = NM._Rank(torch.device("meta"))
    with NM._serving(), _scalar_hooks(True):
        for step in steps:
            NM._run_step(rank, step)
    assert verify_scalar_cache._counts["skip_dp"] == len(steps)
    assert verify_scalar_cache._counts["cached"] == 0


def _device_ops(*, on: bool):
    rank = NM._Rank(torch.device("meta"))
    per_step = []
    with _tp8_serving(), _scalar_hooks(on):
        for lens in _join_leave_lens():
            batch, spec = _tp8_view(lens, rank.device)
            with NM._DeviceOps() as rec:
                TpuSpecWorker._prepare_verify_forward_batch(rank.worker, batch, spec)
            per_step.append(rec.ops)
    return per_step


def test_scalar_cache_drops_one_upload_per_verify_and_nothing_else(server_args):
    off, on = _device_ops(on=False), _device_ops(on=True)
    for i, (a, b) in enumerate(zip(off, on)):
        assert [op for op in a if not NM._is_upload(op)] == [
            op for op in b if not NM._is_upload(op)
        ]
        ups_a = [op for op in a if NM._is_upload(op)]
        ups_b = [op for op in b if NM._is_upload(op)]
        # First verify: every bucket's count (len(BUCKETS)) in place of one.
        expect = len(ups_a) - 1 + (len(NM.BUCKETS) if i == 0 else 0)
        assert len(ups_b) == expect, (i, ups_a, ups_b)


def test_scalar_cache_registration_is_gated():
    with getattr(tpu_envs, SCALAR).override(False):
        assert verify_scalar_cache.hook_specs() == []
    with getattr(tpu_envs, SCALAR).override(True):
        specs = verify_scalar_cache.hook_specs()
    assert [kind for _, _, kind in specs] == [HookType.AROUND] * 2
    assert specs[0][0].endswith("TpuSpecWorker._prepare_verify_forward_batch")
    assert specs[1][0].endswith("ForwardBatch._init_num_token_non_padded")


# --- (b) the verify window's NumPy-staged upload -----------------------------------


def _join_leave_script():
    """RP's TP8 world: >= 50 decode steps at 6 rows, a join, >= 50 at 12 rows, a
    leave (retraction), 6 rows again, re-admission into a bucket of 4."""
    reqs = {i: RP._Req(i, prompt_len=40 + 9 * i, max_new=10_000) for i in (1, 2, 3)}
    steps = [("extend_first", lambda w: w.extend([reqs[1]]))]
    steps += [("decode_6rows", lambda w: w.decode())] * STEADY
    steps += [("join", lambda w: w.extend([reqs[2]]))]
    steps += [("decode_12rows", lambda w: w.decode())] * STEADY
    steps += [("leave", lambda w: w.decode(retracted=(reqs[1],)))]
    steps += [("decode_6rows_after_leave", lambda w: w.decode())] * 10
    steps += [("rejoin", lambda w: w.extend([reqs[1], reqs[3]]))]
    steps += [("decode_bucket4", lambda w: w.decode())] * 5
    return steps


def _world_run(*, numpy_stage: bool, int32: bool, scalar: bool = False):
    """One arm of RP's TP8 world with the c4 set, STEP_START_ROWS and relay pad on;
    returns (world log, snapshots, verify windows per step)."""
    flags = dict(RP.C4_SET)
    flags[INT32] = int32
    flags["SGLANG_TPU_DSV41_LEAN_VERIFY_WINDOW"] = True
    flags[NUMPY_STAGE] = numpy_stage
    flags[SCALAR] = scalar
    spec_utils._WINDOW_NUMPY_STAGE.clear()
    windows = []
    from_batch = spec_types.TpuSpecVerifyInput.from_batch.__func__

    def recording_from_batch(cls, batch, *args, **kwargs):
        out = from_batch(cls, batch, *args, **kwargs)
        packed = out.verify_window_packed
        windows.append(
            None
            if packed is None
            else (packed.dtype, tuple(packed.shape), packed.clone())
        )
        return out

    with patch.object(
        spec_types.TpuSpecVerifyInput,
        "from_batch",
        classmethod(recording_from_batch),
    ):
        world, _, snaps = RP._run(
            True,
            flags=flags,
            script=_join_leave_script(),
            step_start_rows=True,
            tp8=True,
        )
    return world.log, snaps, windows


def _assert_worlds_equal(off, on):
    (log_off, snaps_off, win_off), (log_on, snaps_on, win_on) = off, on
    assert log_off == log_on
    assert len(snaps_off) == len(snaps_on)
    for step, ((h_a, kv_a), (h_b, kv_b)) in enumerate(zip(snaps_off, snaps_on)):
        assert torch.equal(h_a, h_b), step
        assert torch.equal(kv_a, kv_b), step
    assert len(win_off) == len(win_on)
    for step, (a, b) in enumerate(zip(win_off, win_on)):
        assert (a is None) == (b is None), step
        if a is not None:
            assert a[:2] == b[:2] and torch.equal(a[2], b[2]), step


@pytest.mark.parametrize("int32", [True, False], ids=["int32", "int64"])
def test_numpy_stage_world_matches_off(int32):
    off = _world_run(numpy_stage=False, int32=int32)
    on = _world_run(numpy_stage=True, int32=int32)
    _assert_worlds_equal(off, on)
    log, snaps, windows = on
    decode_outs = [e for e in log if e[0] == "decode_out"]
    widths = [len(e[1]) for e in decode_outs]
    assert widths.count(1) >= 50 and widths.count(2) >= 50, widths
    assert len({n for e in decode_outs for n in e[3]}) > 2  # accept lengths vary
    assert all(w is not None for w in windows)
    assert {w[0] for w in windows} == {torch.int32 if int32 else torch.int64}
    # A window repeats only on the first decode after an admission (that decode's
    # predecessor result is still unread); in steady decode the committed base
    # moves every step, so reusing an unchanged window would never hit there.
    labels = [label for label, _ in _join_leave_script() if label != "join"]
    labels = [label for label in labels if label not in ("extend_first", "rejoin")]
    after_admit = {
        i
        for i, label in enumerate(labels[:-1])
        if labels[i + 1] == label and (i == 0 or labels[i - 1] != label)
    }
    repeats = {
        i
        for i, (a, b) in enumerate(zip(windows, windows[1:]))
        if a[1] == b[1] and torch.equal(a[2], b[2])
    }
    assert repeats and repeats <= after_admit, (repeats, after_admit)
    assert int(snaps[-1][1].abs().sum()) > 0  # draft KV was written


def test_both_flags_world_matches_off():
    off = _world_run(numpy_stage=False, int32=True, scalar=False)
    on = _world_run(numpy_stage=True, int32=True, scalar=True)
    _assert_worlds_equal(off, on)


def _stage_pair(rows, column, *, pbs, dtype):
    out = {}
    for on in (False, True):
        spec_utils._WINDOW_NUMPY_STAGE[:] = [on]
        out[on] = spec_utils.padded_h2d_with_column(
            rows, column, pbs, "cpu", dtype=dtype
        )
    return out[False], out[True]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_numpy_stage_bytes_match_randomized(dtype):
    gen = torch.Generator().manual_seed(7)
    for trial in range(200):
        bs = int(torch.randint(1, 9, (1,), generator=gen))
        pbs = next(b for b in (1, 2, 4, 8, 16) if b >= bs) * (1 + trial % 2)
        width = 2 * ROWS
        src_dtype = torch.int32 if trial % 3 == 0 else torch.int64
        rows = torch.randint(0, 1 << 30, (bs, width), generator=gen, dtype=src_dtype)
        if trial % 5 == 0:
            rows = rows.t().contiguous().t()  # a strided source
        column = torch.randint(0, 1 << 20, (bs,), generator=gen, dtype=torch.int64)
        a, b = _stage_pair(rows, column, pbs=pbs, dtype=dtype)
        assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
        assert torch.equal(a, b), trial


@pytest.mark.parametrize("bad", [1 << 31, -(1 << 31) - 1])
def test_numpy_stage_int32_range_check_raises_as_before(bad):
    rows = torch.zeros((1, 2 * ROWS), dtype=torch.int64)
    rows[0, 3] = bad
    column = torch.tensor([5])
    for on in (False, True):
        spec_utils._WINDOW_NUMPY_STAGE[:] = [on]
        with pytest.raises(ValueError, match="int32 upload out of range"):
            spec_utils.padded_h2d_with_column(rows, column, 2, "cpu", dtype=torch.int32)
        with pytest.raises(ValueError, match="int32 upload out of range"):
            spec_utils.padded_h2d_with_column(
                column.new_zeros((1, 2 * ROWS)),
                torch.tensor([bad]),
                2,
                "cpu",
                dtype=torch.int32,
            )


# --- microbench (CPU, Mac; not a TPU-host number) ----------------------------------


def _bench(fn, *, calls=3000, block=100):
    """Median us per call over interleaved blocks, first block dropped."""
    times = []
    for _ in range(calls // block):
        t0 = time.perf_counter_ns()
        for _ in range(block):
            fn()
        times.append((time.perf_counter_ns() - t0) / block / 1e3)
    return statistics.median(times[1:])


def test_microbench_host_us(server_args):
    """Host us per verify of each cut's glue on this CPU (Mac; not a TPU-host
    number). Here an upload to "cpu" is free, so neither number includes the
    torch_tpu transfer (a) removes; (b) keeps its transfer and drops only torch ops."""
    # (b): one request at 6 rows, int32 window [1, 13] (T-181's shape).
    rows = torch.arange(2 * ROWS, dtype=torch.int64)[None] + 1_000_000
    column = torch.tensor([123_456])
    stage = {}
    for on in (False, True):
        spec_utils._WINDOW_NUMPY_STAGE[:] = [on]
        stage[on] = _bench(
            lambda: spec_utils.padded_h2d_with_column(
                rows, column, 1, "cpu", dtype=torch.int32
            )
        )
    # (a): _init_num_token_non_padded alone, original vs the hooked cached lookup.
    batch, spec = _tp8_view([100], torch.device("cpu"))
    rank = NM._Rank(torch.device("cpu"))
    with _tp8_serving():
        fb = TpuSpecWorker._prepare_verify_forward_batch(rank.worker, batch, spec)
        original = ForwardBatch._init_num_token_non_padded
        hooked = _wrap_fn(
            original, verify_scalar_cache.init_num_token_non_padded, HookType.AROUND
        )
        scalar = {}
        for on, fn in ((False, original), (True, hooked)):
            verify_scalar_cache._state.worker = rank.worker if on else None
            try:
                scalar[on] = _bench(
                    lambda: fn(fb, device=torch.device("cpu"), is_draft_worker=False)
                )
            finally:
                verify_scalar_cache._state.worker = None
    print(
        f"\n[host_cut1 microbench] (b) window stage: off {stage[False]:.2f} us, "
        f"on {stage[True]:.2f} us, saved {stage[False] - stage[True]:.2f} us"
        f"\n[host_cut1 microbench] (a) count init: off {scalar[False]:.2f} us, "
        f"on {scalar[True]:.2f} us (CPU upload free here)"
    )
    assert stage[True] < stage[False]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
