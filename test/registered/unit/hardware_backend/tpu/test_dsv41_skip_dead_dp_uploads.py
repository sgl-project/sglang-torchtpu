"""SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS (hooks/skip_dead_dp_uploads.py): a spec
forward's prepare_mlp_sync_batch skips its two same-value DP-count uploads.

Through the public entries, with the hook off and on: the real verify build
(TpuSpecWorker._prepare_verify_forward_batch: ForwardBatch.init_new,
set_dp_attention_metadata) or the draft forward's batch, then
ModelRunner._prepare_eager_forward_batch (prepare_mlp_sync_batch) and the shim's
padding (_pad_forward_batch_inputs, both DP-count modes), which is what the
compiled forward reads:
- every ForwardBatch field (tensors bitwise, with dtype / shape / stride / device,
  and the identity of each DP-count tensor) and the published DP-attention state
  agree after the MLP-sync prep and after the padding;
- on a stand-in device ("meta"), the eager device op stream is the same except two
  fewer host-to-device count copies per forward;
- the skipped writes held exactly the cached tensors' values; every fallback runs
  the original upload; the engagement line is logged once per mode.
"""

import contextlib
import dataclasses
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.layers import dp_attention
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.compilation.bucketer import Bucketer
from sglang_tpu.compilation.compiled_forward_shim import _pad_forward_batch_inputs
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import draft_forward
from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
from sglang_tpu.hooks import mlp_sync_cache
from sglang_tpu.hooks import skip_dead_dp_uploads as hook

register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

DP = 8
ROWS = 6  # verify rows per request (DSpark block 5 + bonus)
DRAFT_ROWS = 5  # draft rows per request (sample_from_anchor)
BUCKETS = (1, 2, 4, 8, 16)
RANK = 4
_DP_FIELDS = ("global_num_tokens_gpu", "global_num_tokens_for_logprob_gpu")


@pytest.fixture(autouse=True)
def _reset():
    hook.reset()
    mlp_sync_cache.reset()
    yield
    hook.reset()
    mlp_sync_cache.reset()


@pytest.fixture(scope="module", autouse=True)
def _server_args():
    override = get_context().override_server_args(
        tp_size=DP,
        attn_dp_size=DP,
        cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=[])),
    )
    override.install()
    yield
    override.restore()


def _schedule_batch(**fields) -> ScheduleBatch:
    batch = ScheduleBatch.__new__(ScheduleBatch)
    for f in dataclasses.fields(ScheduleBatch):
        if f.default is not dataclasses.MISSING:
            value = f.default
        elif f.default_factory is not dataclasses.MISSING:
            value = f.default_factory()
        else:
            value = None
        object.__setattr__(batch, f.name, value)
    for name, value in fields.items():
        setattr(batch, name, value)
    return batch


def _runner(device, *, draft: bool):
    runner = MagicMock()
    runner.device = device
    runner.is_draft_worker = draft
    runner.ngram_embedding_manager.enabled = False
    runner.model_config.model_is_mrope = False
    runner.model_config.requires_mm_token_modalities = False
    runner.model_config.hf_config.mtp_hybrid_override_pattern = None
    runner.lora_manager = None
    runner.hisparse_coordinator = None
    runner.decode_cuda_graph_runner = None
    runner.attn_tp_sequence_sharded.return_value = False
    runner.attn_backend.get_cpu_graph_seq_len_fill_value.return_value = 1
    runner.attn_backend.get_cuda_graph_seq_len_fill_value.return_value = 1
    policy = DecoderTpuCompilePolicy.__new__(DecoderTpuCompilePolicy)
    policy._dp_counts = {}
    policy.model_runner = runner
    runner.compile_policy = policy
    return runner


class _Rank:
    """One DP rank: target runner + spec worker stand-in, and the draft runner."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.runner = _runner(self.device, draft=False)
        self.draft_runner = _runner(self.device, draft=True)
        self.worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=self.runner),
            num_verify_rows=ROWS,
            _b_bucketer=lambda: SimpleNamespace(buckets=list(BUCKETS)),
        )


@contextlib.contextmanager
def _serving(dp=True, count_cache=True, fused_counts=False, native_cache=False):
    """Attention DP 8 at attention TP 1 (the c4 recipe), CPU host answered as TPU."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(get_flags().dp.override(enabled=dp))
        stack.enter_context(
            get_parallel().override(
                moe_ep_size=DP,
                moe_tp_size=1,
                tp_rank=RANK,
                attn_tp_rank=0,
                attn_dp_rank=RANK,
                tp_group=SimpleNamespace(ca_comm=None),
            )
        )
        stack.enter_context(tpu_envs.SGLANG_TPU_DP_COUNT_CACHE.override(count_cache))
        stack.enter_context(tpu_envs.SGLANG_TPU_FUSED_DP_COUNTS.override(fused_counts))
        fbi = "sglang.srt.model_executor.forward_batch_info."
        stack.enter_context(patch(fbi + "_is_cpu", True))  # no pinned allocator
        stack.enter_context(patch(fbi + "_is_tpu", True))  # TPU runs both copies
        stack.enter_context(patch(fbi + "mambaish_config", lambda config: None))
        stack.enter_context(
            patch(
                "sglang.srt.layers.dp_attention._decode_sum_len_fits_custom_all_reduce",
                lambda counts: False,
            )
        )
        if native_cache:
            for owner, name, fn in (
                (
                    TpuSpecWorker,
                    "_prepare_verify_forward_batch",
                    mlp_sync_cache.prepare_verify_forward_batch,
                ),
                (
                    ForwardBatch,
                    "init_mlp_sync_metadata",
                    mlp_sync_cache.init_mlp_sync_metadata,
                ),
                (
                    forward_batch_info,
                    "mlp_sync_host_counts",
                    mlp_sync_cache.mlp_sync_host_counts,
                ),
            ):
                stack.enter_context(
                    patch.object(
                        owner, name, _wrap_fn(getattr(owner, name), fn, HookType.AROUND)
                    )
                )
        yield


@contextlib.contextmanager
def _hook(on: bool):
    """The hooks as the registry installs them (AROUND wrappers), or none."""
    if not on:
        yield
        return
    with contextlib.ExitStack() as stack:
        for owner, name, fn in (
            (DecoderTpuCompilePolicy, "_dp_count_tensor", hook.dp_count_tensor),
            (ForwardBatch, "prepare_mlp_sync_batch", hook.prepare_mlp_sync_batch),
        ):
            wrapped = _wrap_fn(getattr(owner, name), fn, HookType.AROUND)
            stack.enter_context(patch.object(owner, name, wrapped))
        yield


@dataclasses.dataclass
class _Step:
    live: list  # live requests per DP rank
    seq_lens: list  # this rank's committed lengths
    extend_in_batch: bool = False

    @property
    def bucket(self) -> int:
        need = max(max(self.live), 1)
        return next(b for b in BUCKETS if b >= need)


def _verify_batch(rank: _Rank, step: _Step) -> ForwardBatch:
    """The real verify build at the bucket (idle ranks: the all-padding bucket)."""
    device = rank.device
    bs, pbs = step.live[RANK], step.bucket
    seq = list(step.seq_lens[:bs]) + [0] * (pbs - bs)
    req = list(range(1, bs + 1)) + [0] * (pbs - bs)
    batch = _schedule_batch(
        # An idle rank's step overrides its batch to DECODE (_forward_idle_decode).
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor(req, device=device),
        seq_lens=torch.tensor(seq, device=device),
        seq_lens_cpu=torch.tensor(seq),
        out_cache_loc=torch.arange(pbs * ROWS, device=device) + 256,
        reqs=[],
        global_num_tokens=list(step.live),
        global_num_tokens_for_logprob=list(step.live),
        is_extend_in_batch=step.extend_in_batch,
    )
    spec = DFlashVerifyInput(
        draft_token=torch.arange(pbs * ROWS, device=device) + 7 * sum(seq),
        positions=(
            torch.arange(ROWS, device=device)
            + torch.tensor(seq, device=device)[:, None]
        ).reshape(-1),
        draft_token_num=ROWS,
        custom_mask=None,
        capture_hidden_mode=CaptureHiddenMode.FULL,
    )
    return TpuSpecWorker._prepare_verify_forward_batch(rank.worker, batch, spec)


def _draft_batch(rank: _Rank, step: _Step) -> ForwardBatch:
    """The draft forward's batch at the bucket (forward_draft_rows' DP part)."""
    pbs, device, width = step.bucket, rank.device, DRAFT_ROWS
    fb = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=pbs,
        input_ids=torch.zeros(pbs * width, dtype=torch.int64, device=device),
        req_pool_indices=torch.zeros(pbs, dtype=torch.int64, device=device),
        seq_lens=torch.ones(pbs, dtype=torch.int64, device=device),
        out_cache_loc=torch.zeros(pbs * width, dtype=torch.int64, device=device),
        seq_lens_sum=pbs,
        positions=torch.zeros(pbs * width, dtype=torch.int64, device=device),
        spec_info=DFlashVerifyInput(
            draft_token=torch.empty(0, dtype=torch.long, device=device),
            positions=torch.empty(0, dtype=torch.int64, device=device),
            draft_token_num=width,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        ),
    )
    draft_forward.set_bucket_dp_metadata(
        fb,
        runner=rank.draft_runner,
        num_tokens=pbs * width,
        bs=pbs,
        mode=ForwardMode.TARGET_VERIFY,
    )
    return fb


_T = Bucketer("t", sorted({b * r for b in BUCKETS for r in (1, DRAFT_ROWS, ROWS)}))
_B = Bucketer("b", list(BUCKETS))


def _forward_prep(runner, fb: ForwardBatch):
    """The runner's MLP-sync prep, then the shim's padding (the compiled forward's
    inputs); a snapshot after each."""
    ModelRunner._prepare_eager_forward_batch(runner, fb)
    after_sync = _snapshot(fb, runner)
    _pad_forward_batch_inputs(fb, _T, _B, extend_bs=_B.max_val)
    return after_sync, _snapshot(fb, runner)


def _run_step(rank: _Rank, step: _Step, prep=_forward_prep):
    draft = _draft_batch(rank, step)
    out = [prep(rank.draft_runner, draft)]
    verify = _verify_batch(rank, step)
    out.append(prep(rank.runner, verify))
    return out


def _describe(value):
    if isinstance(value, torch.Tensor):
        data = None if value.device.type == "meta" else value.cpu().tolist()
        return (
            "T",
            value.dtype,
            tuple(value.shape),
            value.stride(),
            value.device.type,
            data,
        )
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [_describe(v) for v in value])
    if value is None or isinstance(
        value, (bool, int, float, str, ForwardMode, CaptureHiddenMode)
    ):
        return value
    if isinstance(value, torch.dtype):
        return str(value)
    if hasattr(value, "name") and hasattr(value, "value"):
        return (type(value).__name__, value.name)
    return type(value).__name__


def _identity(tensor, runner):
    """Which cached DP-count tensor ``tensor`` is (its key), or 'fresh'."""
    if tensor is None:
        return None
    for key, cached in runner.compile_policy._dp_counts.items():
        if cached is tensor:
            return key
    return "fresh"


def _snapshot(fb, runner) -> dict:
    out = {f.name: _describe(getattr(fb, f.name)) for f in dataclasses.fields(fb)}
    out.update(
        {
            k: _describe(v)
            for k, v in vars(fb).items()
            if k not in out and not k.startswith("__")
        }
    )
    for name in _DP_FIELDS:
        out["id:" + name] = _identity(getattr(fb, name), runner)
    wrapper = dp_attention._DpGatheredBufferWrapper
    published = wrapper._global_num_tokens_gpu
    out["dp_state"] = (
        wrapper._global_dp_buffer_len,
        wrapper._local_dp_buffer_len,
        wrapper._dp_max_padding,
        _describe(wrapper._global_num_tokens),
        _describe(published),
        _identity(published, runner),
        any(published is getattr(fb, n) for n in _DP_FIELDS),
    )
    return out


def _assert_same(off, on):
    assert len(off) == len(on)
    for i, (a, b) in enumerate(zip(off, on)):
        for j, (x, y) in enumerate(zip(a, b)):
            for k, (p, q) in enumerate(zip(x, y)):
                diff = sorted(f for f in set(p) | set(q) if p.get(f) != q.get(f))
                assert not diff, (i, j, k, [(f, p.get(f), q.get(f)) for f in diff])


def _run(steps, *, on, device="cpu", **serving):
    rank = _Rank(device)
    with _serving(**serving), _hook(on):
        return [_run_step(rank, step) for step in steps]


TRANSITIONS = {
    "steady_1live": [_Step([0, 0, 0, 0, 1, 0, 0, 0], [100 + 6 * i]) for i in range(4)],
    "idle_rank": [
        _Step([1, 0, 0, 0, 0, 0, 0, 0], []),
        _Step([1, 0, 0, 0, 0, 0, 0, 0], []),
        _Step([1, 0, 0, 0, 1, 0, 0, 0], [30]),
    ],
    "bucket_change": [
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [100]),
        _Step([0, 0, 0, 0, 2, 0, 0, 0], [104, 50]),
        _Step([0, 3, 0, 0, 2, 0, 0, 0], [108, 54]),  # a peer moves the bucket
        _Step([9, 0, 0, 0, 5, 0, 0, 0], [2, 3, 4, 5, 6]),  # bucket 16
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [7]),
    ],
    "extend_in_batch": [
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [100]),
        _Step([1, 0, 0, 0, 1, 0, 0, 0], [104], extend_in_batch=True),
        _Step([1, 0, 0, 0, 1, 0, 0, 0], [108]),
    ],
}

_MODES = {
    "plain": {},
    "fused_counts": {"fused_counts": True},
    "native_cache": {"native_cache": True},
}


# --- exactness ---------------------------------------------------------------


@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("name", sorted(TRANSITIONS))
def test_forward_inputs_match_off(name, mode):
    steps = TRANSITIONS[name]
    off = _run(steps, on=False, **_MODES[mode])
    on = _run(steps, on=True, **_MODES[mode])
    _assert_same(off, on)


@pytest.mark.parametrize("name", sorted(TRANSITIONS))
def test_forward_inputs_match_off_on_device_stand_in(name):
    """On "meta" every field keeps its device: no host scratch reaches a forward."""
    steps = TRANSITIONS[name]
    _assert_same(
        _run(steps, on=False, device="meta"), _run(steps, on=True, device="meta")
    )


def test_flag_off_registers_nothing_and_on_resolves():
    import importlib

    env = tpu_envs.SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS
    with env.override(False):
        assert hook.hook_specs() == []
    with env.override(True):
        specs = hook.hook_specs()
    assert [fn for _, fn, _ in specs] == [
        hook.dp_count_tensor,
        hook.prepare_mlp_sync_batch,
    ]
    for target, fn, kind in specs:
        assert kind == HookType.AROUND
        module, cls, attr = target.rsplit(".", 2)
        assert callable(getattr(getattr(importlib.import_module(module), cls), attr))


def test_steady_cycle_skips_both_copies_of_both_forwards():
    _run(TRANSITIONS["steady_1live"], on=True)
    # 4 cycles x (draft + verify) x 2 counts
    assert hook._counts == {"skipped": 16, "fallback": 0, "mismatch": 0}


def test_skipped_writes_equal_the_cached_values(monkeypatch):
    """Where the skip applies, what the call wrote (and would have uploaded) equals
    the cached _dp_count_tensor's key and its contents."""
    seen = []
    real = hook.check_written

    def spy(entries, scratch):
        result = real(entries, scratch)
        for (_, key, tensor), (rkey, values, equal) in zip(entries, result):
            assert rkey == key
            seen.append((key, values, equal, tuple(tensor.tolist())))
        return result

    monkeypatch.setattr(hook, "check_written", spy)
    steps = TRANSITIONS["steady_1live"] + TRANSITIONS["bucket_change"]
    _run(steps, on=True)
    assert len(seen) == 2 * 2 * len(steps)
    for key, values, equal, contents in seen:
        assert equal and values == key[1] == contents


# --- host-to-device census ---------------------------------------------------


class _DeviceOps(TorchDispatchMode):
    """Every aten op touching the stand-in device, with its tensor signatures."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        flat = [*args, *kwargs.values()]
        flat += list(out) if isinstance(out, (tuple, list)) else [out]
        if any(isinstance(t, torch.Tensor) and t.device.type == "meta" for t in flat):
            sig = tuple(
                (a.device.type, a.dtype, tuple(a.shape), a.stride())
                if isinstance(a, torch.Tensor)
                else repr(a)
                for a in [*args, *kwargs.values()]
            )
            self.ops.append((str(func), sig))
        return out


def _is_h2d(op) -> bool:
    name, sig = op
    if name == "aten.copy_.default":  # copy_(device dst, host src)
        return sig[0][0] == "meta" and sig[1][0] == "cpu"
    return name == "aten._to_copy.default" and sig[0][0] == "cpu"


def _device_ops(steps, *, on, **serving):
    rank = _Rank("meta")
    per_forward = []

    def prep(runner, fb):
        with _DeviceOps() as rec:
            _forward_prep(runner, fb)
        per_forward.append(rec.ops)

    with _serving(**serving), _hook(on):
        for step in steps:
            _run_step(rank, step, prep=prep)
    return per_forward


@pytest.mark.parametrize("fused", [False, True])
def test_two_fewer_uploads_per_forward(fused):
    steps = TRANSITIONS["steady_1live"] + TRANSITIONS["idle_rank"]
    off = _device_ops(steps, on=False, fused_counts=fused)
    on = _device_ops(steps, on=True, fused_counts=fused)
    assert len(off) == len(on) == 2 * len(steps)
    for a, b in zip(off, on):
        # Every other eager device op: same sequence, signatures and arguments.
        assert [op for op in a if not _is_h2d(op)] == [
            op for op in b if not _is_h2d(op)
        ]
        h2d_a = [op for op in a if _is_h2d(op)]
        h2d_b = [op for op in b if _is_h2d(op)]
        assert len(h2d_a) - len(h2d_b) == 2
        removed = list(h2d_a)
        for op in h2d_b:
            removed.remove(op)
        # The removed transfers: the two s64[8] count copies into the device fields.
        assert [(name, sig[0]) for name, sig in removed] == [
            ("aten.copy_.default", ("meta", torch.int64, (DP,), (1,)))
        ] * 2


# --- fallbacks ---------------------------------------------------------------


def _lines(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if "skip_dead_dp_uploads" in r.getMessage()
    ]


def _extend_in_batch_verify(rank: _Rank) -> ForwardBatch:
    """A verify batch flagged extend-in-batch at the MLP-sync prep (the bucket DP
    metadata clears the flag on the spec path, so set it after the build)."""
    fb = _verify_batch(rank, TRANSITIONS["steady_1live"][0])
    fb.is_extend_in_batch = True
    return fb


def test_extend_in_batch_falls_back(caplog):
    rank = _Rank("cpu")
    with _serving(), _hook(True), caplog.at_level(logging.INFO, logger=hook.__name__):
        fb = _extend_in_batch_verify(rank)
        cached = [getattr(fb, n) for n in _DP_FIELDS]
        calls = []
        hook.prepare_mlp_sync_batch(lambda *a, **k: calls.append(a), fb, rank.runner)
        assert calls and [getattr(fb, n) for n in _DP_FIELDS] == cached
    assert any(
        "used=False why=extend_in_batch forward=target" in l for l in _lines(caplog)
    )
    assert hook._counts == {"skipped": 0, "fallback": 1, "mismatch": 0}


def test_without_count_cache_falls_back():
    steps = TRANSITIONS["steady_1live"][:2]
    _assert_same(
        _run(steps, on=False, count_cache=False),
        _run(steps, on=True, count_cache=False),
    )
    assert hook._counts["skipped"] == 0 and hook._counts["fallback"] == 4


@pytest.mark.parametrize(
    "forward_mode", [ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.IDLE]
)
def test_other_modes_fall_back(forward_mode, caplog):
    """A non-verify forward whose fields are cached tensors runs the original."""
    rank = _Rank("cpu")
    with _serving(), _hook(True), caplog.at_level(logging.INFO, logger=hook.__name__):
        fb = _draft_batch(rank, TRANSITIONS["steady_1live"][0])
        fb.forward_mode = forward_mode
        policy = rank.draft_runner.compile_policy
        assert hook._skip_reason(fb, policy, hook._cached_entries(fb, policy)) == "mode"
        calls = []
        hook.prepare_mlp_sync_batch(
            lambda *a, **k: calls.append(a), fb, rank.draft_runner
        )
        assert calls and hook._counts["fallback"] == 1
    assert any("why=mode forward=draft" in l for l in _lines(caplog))


def test_no_dp_and_kernel_fill_fall_back():
    rank = _Rank("cpu")
    with _serving(), _hook(True):
        fb = _draft_batch(rank, TRANSITIONS["steady_1live"][0])
        policy = rank.draft_runner.compile_policy
        entries = hook._cached_entries(fb, policy)
        assert len(entries) == 2 and hook._skip_reason(fb, policy, entries) is None
        with patch.object(
            forward_batch_info, "_kernel_writes_metadata", lambda d: True
        ):
            assert hook._skip_reason(fb, policy, entries) == "kernel_fill"
        with get_flags().dp.override(enabled=False):
            assert hook._skip_reason(fb, policy, entries) == "no_dp"
        assert hook._skip_reason(fb, object(), []) == "no_count_cache"


def _mismatching_counts(original):
    """get_dp_padded_token_counts padding to another value (as attention-TP
    alignment would)."""

    def padded(self, fb, runner, tokens, logprob, **kwargs):
        tokens, logprob = original(self, fb, runner, tokens, logprob, **kwargs)
        return [t + 1 for t in tokens], logprob

    return padded


def test_mismatch_uploads_and_evicts(caplog):
    """The guard: written values differ from the cached key -> the original upload,
    used=False why=mismatch, and the tensor leaves the cache."""
    steps = TRANSITIONS["steady_1live"][:3]
    original = DecoderTpuCompilePolicy.get_dp_padded_token_counts
    with patch.object(
        DecoderTpuCompilePolicy,
        "get_dp_padded_token_counts",
        _mismatching_counts(original),
    ):
        off = _run(steps, on=False)
        with caplog.at_level(logging.INFO, logger=hook.__name__):
            on = _run(steps, on=True)
    # Off writes the +1 counts into the cached tensors in place; on keeps them out
    # of the cache, so the cache identities differ by design. Values must not.
    for snaps in (off, on):
        for step in snaps:
            for forward in step:
                for snap in forward:
                    for name in _DP_FIELDS:
                        snap.pop("id:" + name)
                    snap["dp_state"] = snap["dp_state"][:5]
    _assert_same(off, on)
    assert hook._counts["mismatch"] == 6
    assert any("used=False why=mismatch" in l for l in _lines(caplog))


def test_mismatch_never_leaves_a_wrong_cached_tensor():
    rank = _Rank("cpu")
    step = TRANSITIONS["steady_1live"][0]
    original = DecoderTpuCompilePolicy.get_dp_padded_token_counts
    with _serving(), _hook(True):
        with patch.object(
            DecoderTpuCompilePolicy,
            "get_dp_padded_token_counts",
            _mismatching_counts(original),
        ):
            _run_step(rank, step)
        _run_step(rank, step)  # back to the normal counts
        for runner in (rank.runner, rank.draft_runner):
            for (tag, counts), tensor in runner.compile_policy._dp_counts.items():
                assert tuple(tensor.tolist()) == counts
    assert hook._counts["mismatch"] == 2 and hook._counts["skipped"] == 4


def test_written_in_place_falls_back_to_the_upload(caplog):
    """A cached tensor written since the hook last checked it: the next forward
    runs the original upload (which restores its values)."""
    rank = _Rank("cpu")
    step = TRANSITIONS["steady_1live"][0]
    with _serving(), _hook(True), caplog.at_level(logging.INFO, logger=hook.__name__):
        _run_step(rank, step)
        cached = next(
            t
            for (tag, _), t in rank.runner.compile_policy._dp_counts.items()
            if tag == "tokens"
        )
        cached.fill_(0)  # a writer the serving path does not have
        verify = _verify_batch(rank, step)
        ModelRunner._prepare_eager_forward_batch(rank.runner, verify)
        assert verify.global_num_tokens_gpu is cached
        assert cached.tolist() == [ROWS] * DP
        # It left the cache and trust; the next forward gets a fresh, trusted one.
        assert not _held(rank.runner.compile_policy, cached)
        verify = _verify_batch(rank, step)
        assert verify.global_num_tokens_gpu is not cached
        ModelRunner._prepare_eager_forward_batch(rank.runner, verify)
    assert any("used=False why=written forward=target" in l for l in _lines(caplog))
    assert hook._counts["skipped"] == 4 + 2


def test_exception_restores_the_cached_tensors():
    rank = _Rank("cpu")
    with _serving(), _hook(True):
        fb = _draft_batch(rank, TRANSITIONS["steady_1live"][0])
        before = [getattr(fb, n) for n in _DP_FIELDS]
        wrapper = dp_attention._DpGatheredBufferWrapper

        def boom(batch, runner):
            dp_attention.set_dp_buffer_len(1, 1, True, [1], batch.global_num_tokens_gpu)
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            hook.prepare_mlp_sync_batch(boom, fb, rank.draft_runner)
        assert [getattr(fb, n) for n in _DP_FIELDS] == before
        assert wrapper._global_num_tokens_gpu is before[0]
        assert not rank.draft_runner.compile_policy._dp_counts  # evicted


def test_engagement_line_once_per_mode(caplog):
    with caplog.at_level(logging.INFO, logger=hook.__name__):
        rank = _Rank("cpu")
        with _serving(), _hook(True):
            for step in TRANSITIONS["steady_1live"]:
                _run_step(rank, step)
            for _ in range(2):
                hook.prepare_mlp_sync_batch(
                    lambda *a, **k: None, _extend_in_batch_verify(rank), rank.runner
                )
    lines = _lines(caplog)
    assert sorted(lines) == sorted(
        [
            "[dsv41] site=skip_dead_dp_uploads used=True why=same_values forward=draft",
            "[dsv41] site=skip_dead_dp_uploads used=True why=same_values forward=target",
            "[dsv41] site=skip_dead_dp_uploads used=False why=extend_in_batch forward=target",
        ]
    )


# --- review fixes ------------------------------------------------------------


def _held(policy, tensor) -> bool:
    return any(t is tensor for t in policy._dp_counts.values())


def _trusted_draft(rank):
    fb = _draft_batch(rank, TRANSITIONS["steady_1live"][0])
    policy = rank.draft_runner.compile_policy
    entries = hook._cached_entries(fb, policy)
    assert len(entries) == 2 and hook._skip_reason(fb, policy, entries) is None
    return fb, policy, entries


def test_scratch_allocation_failure_leaves_the_batch_untouched():
    rank = _Rank("cpu")
    with _serving(), _hook(True):
        fb, policy, _ = _trusted_draft(rank)
        before = [getattr(fb, n) for n in _DP_FIELDS]
        real, calls = torch.tensor, []

        def flaky(*a, **k):
            calls.append(a)
            if len(calls) == 2:
                raise MemoryError("second scratch")
            return real(*a, **k)

        with patch.object(torch, "tensor", flaky), pytest.raises(MemoryError):
            hook.prepare_mlp_sync_batch(lambda *a, **k: None, fb, rank.draft_runner)
        assert [getattr(fb, n) for n in _DP_FIELDS] == before
        assert all(t.device.type == "cpu" and t.tolist() for t in before)


def test_mismatch_evicts_before_the_upload():
    """If the guard's upload raises, the tensor has already left the cache."""
    rank = _Rank("cpu")
    with _serving(), _hook(True):
        fb, policy, entries = _trusted_draft(rank)
        cached = fb.global_num_tokens_gpu

        def writes_other(batch, runner):
            batch.global_num_tokens_gpu.copy_(torch.full((DP,), 99))

        real = torch.Tensor.copy_

        def maybe_raise(dst, src, *a, **k):
            if dst is cached:
                assert not _held(policy, cached)  # evicted first
                raise RuntimeError("upload")
            return real(dst, src, *a, **k)

        with patch.object(torch.Tensor, "copy_", maybe_raise):
            with pytest.raises(RuntimeError, match="upload"):
                hook.prepare_mlp_sync_batch(writes_other, fb, rank.draft_runner)
        assert not _held(policy, cached)
        assert hook._trust_state(cached, entries[0][1]) == "untrusted"


@pytest.mark.parametrize("why", ["mode", "written"])
def test_fallback_never_re_trusts_a_written_tensor(why):
    """A fallback forward that writes other values into a cached tensor (host counts
    unchanged), or a why=written tensor the call leaves dirty: evicted, not
    trusted."""
    rank = _Rank("cpu")
    with _serving(), _hook(True):
        fb, policy, entries = _trusted_draft(rank)
        cached = fb.global_num_tokens_gpu
        if why == "mode":
            fb.forward_mode = ForwardMode.DECODE
            original = lambda b, r: b.global_num_tokens_gpu.copy_(torch.full((DP,), 7))
        else:
            cached.fill_(3)  # dirty; the call below writes nothing
            original = lambda b, r: None
        assert hook._skip_reason(fb, policy, entries) == why
        hook.prepare_mlp_sync_batch(original, fb, rank.draft_runner)
        assert not _held(policy, cached)
        assert hook._trust_state(cached, entries[0][1]) == "untrusted"
        # Every trusted tensor still holds its key.
        for key, tensor in policy._dp_counts.items():
            if hook._trust_state(tensor, key) is None:
                assert tuple(tensor.tolist()) == key[1]


def test_untrusted_cached_tensor_falls_back_and_is_replaced(caplog):
    """A cached tensor this hook did not see born from its key is never skipped."""
    rank = _Rank("cpu")
    step = TRANSITIONS["steady_1live"][0]
    with _serving():
        stale = _draft_batch(rank, step)  # cached without the birth hook
    stale_tensor = stale.global_num_tokens_gpu
    with _serving(), _hook(True), caplog.at_level(logging.INFO, logger=hook.__name__):
        fb = _draft_batch(rank, step)
        assert fb.global_num_tokens_gpu is stale_tensor
        ModelRunner._prepare_eager_forward_batch(rank.draft_runner, fb)
        assert not _held(rank.draft_runner.compile_policy, stale_tensor)
        fb = _draft_batch(rank, step)
        ModelRunner._prepare_eager_forward_batch(rank.draft_runner, fb)
    assert any("why=untrusted forward=draft" in l for l in _lines(caplog))
    assert hook._counts["skipped"] == 2


def test_trust_table_never_drops_live_entries(monkeypatch):
    monkeypatch.setattr(hook, "_PRUNE_AT", 4)
    live = [torch.zeros(DP, dtype=torch.int64) for _ in range(10)]
    for i, t in enumerate(live):
        hook._trust(t, ("tokens", (i,) * DP))
    for _ in range(10):
        hook._trust(torch.zeros(DP), ("tokens", (0,) * DP))  # dies at once
    for i, t in enumerate(live):
        assert hook._trust_state(t, ("tokens", (i,) * DP)) is None
    live[3].fill_(1)
    assert hook._trust_state(live[3], ("tokens", (3,) * DP)) == "written"


def test_inference_mode_keeps_engaging():
    """Tensors built under torch.inference_mode carry no version counter; the
    hook still skips every steady forward, exactly."""
    steps = TRANSITIONS["steady_1live"] + TRANSITIONS["bucket_change"]
    with torch.inference_mode():
        off = _run(steps, on=False)
        hook.reset()
        on = _run(steps, on=True)
    _assert_same(off, on)
    assert hook._counts == {
        "skipped": 2 * 2 * len(steps),
        "fallback": 0,
        "mismatch": 0,
    }


def test_inference_mode_fallback_evicts():
    rank = _Rank("cpu")
    with torch.inference_mode(), _serving(), _hook(True):
        fb, policy, entries = _trusted_draft(rank)
        assert hook._version(entries[0][2]) is None
        fb.forward_mode = ForwardMode.DECODE
        hook.prepare_mlp_sync_batch(lambda *a: None, fb, rank.draft_runner)
        assert not policy._dp_counts


def test_shape_and_alias_guards():
    rank = _Rank("cpu")
    with _serving(), _hook(True):
        fb, policy, entries = _trusted_draft(rank)
        name, key, tensor = entries[0]
        policy._dp_counts[key] = fb.global_num_tokens_gpu = tensor.reshape(2, DP // 2)
        assert (
            hook._skip_reason(fb, policy, hook._cached_entries(fb, policy)) == "shape"
        )
        fb, policy, entries = _trusted_draft(_Rank("cpu"))
        lkey = entries[1][1]
        policy._dp_counts[lkey] = fb.global_num_tokens_for_logprob_gpu = entries[0][2]
        assert (
            hook._skip_reason(fb, policy, hook._cached_entries(fb, policy)) == "aliased"
        )


def test_scratch_holds_the_key_during_the_call():
    """An early read inside the call sees the key's values, never a sentinel."""
    rank = _Rank("cpu")
    seen = []
    with _serving(), _hook(True):
        fb, _, entries = _trusted_draft(rank)
        hook.prepare_mlp_sync_batch(
            lambda b, r: seen.extend(getattr(b, n).tolist() for n in _DP_FIELDS),
            fb,
            rank.draft_runner,
        )
    assert seen == [list(key[1]) for _, key, _ in entries]


def test_persistent_mismatch_disables_per_policy(caplog):
    steps = [_Step([0, 0, 0, 0, 1, 0, 0, 0], [100 + 6 * i]) for i in range(6)]
    original = DecoderTpuCompilePolicy.get_dp_padded_token_counts
    with patch.object(
        DecoderTpuCompilePolicy,
        "get_dp_padded_token_counts",
        _mismatching_counts(original),
    ):
        off = _run(steps, on=False)
        with caplog.at_level(logging.INFO, logger=hook.__name__):
            on = _run(steps, on=True)
    for snaps in (off, on):
        for step in snaps:
            for forward in step:
                for snap in forward:
                    for name in _DP_FIELDS:
                        snap.pop("id:" + name)
                    snap["dp_state"] = snap["dp_state"][:5]
    _assert_same(off, on)
    # Draft and target policies: 3 mismatches each, then disabled.
    assert hook._counts["mismatch"] == 2 * hook._MAX_MISMATCHES
    assert hook._counts["fallback"] == 2 * (len(steps) - hook._MAX_MISMATCHES)
    assert any("why=disabled_mismatch" in l for l in _lines(caplog))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
