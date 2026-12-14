"""SGLANG_TPU_NATIVE_MLP_SYNC_CACHE (hooks/mlp_sync_cache.py): the spec verify
forward's MLP-sync / DP prep without redundant uploads.

The real TpuSpecWorker._prepare_verify_forward_batch, ForwardBatch.init_new,
DecoderTpuCompilePolicy.set_dp_attention_metadata and
ForwardBatch.prepare_mlp_sync_batch run with the hooks off and on:
- every ForwardBatch field (tensors bitwise, with dtype / shape / stride / device)
  and the ScheduleBatch view agree, over hand-picked transitions and randomized
  step sequences;
- on a stand-in device ("meta"), the eager op stream on the device is the same
  except the removed host-to-device transfers (the compile census proxy);
- the caches hit, miss and rebuild as designed.
"""

import contextlib
import dataclasses
import logging
import random
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import draft_forward
from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
from sglang_tpu.hooks import mlp_sync_cache
from sglang_tpu.hooks.fused_ep_live_rows import lower_local_count
from sglang_tpu.models.deepseek_v41.fused_ep_op import set_live_verify_rows

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

DP = 8
ROWS = 6  # verify rows per request (DSpark block 5 + bonus)
BUCKETS = (1, 2, 4, 8, 16)
RANK = 4


@pytest.fixture(autouse=True)
def _reset():
    mlp_sync_cache.reset()
    yield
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
    """A ScheduleBatch with its dataclass defaults and ``fields``."""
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


class _Rank:
    """One DP rank's target runner, compile policy and spec worker stand-in."""

    def __init__(self, device: torch.device):
        runner = MagicMock()
        runner.device = device
        runner.is_draft_worker = False
        runner.ngram_embedding_manager.enabled = False
        runner.model_config.model_is_mrope = False
        runner.model_config.requires_mm_token_modalities = False
        runner.lora_manager = None
        runner.decode_cuda_graph_runner = None
        runner.attn_tp_sequence_sharded.return_value = False
        runner.attn_backend.get_cpu_graph_seq_len_fill_value.return_value = 1
        runner.attn_backend.get_cuda_graph_seq_len_fill_value.return_value = 1
        policy = DecoderTpuCompilePolicy.__new__(DecoderTpuCompilePolicy)
        policy._dp_counts = {}
        policy.model_runner = runner
        runner.compile_policy = policy
        self.device = device
        self.runner = runner
        self.worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=runner),
            num_verify_rows=ROWS,
            _b_bucketer=lambda: SimpleNamespace(buckets=list(BUCKETS)),
        )


@contextlib.contextmanager
def _serving(dp: bool = True):
    """attention DP 8 / EP 8 at attention TP 1, as the c4 recipe runs, with the CPU
    host's pinned-memory and all-reduce probes answered as on TPU."""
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
        stack.enter_context(tpu_envs.SGLANG_TPU_DP_COUNT_CACHE.override(True))
        stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(True))
        stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True))
        fbi = "sglang.srt.model_executor.forward_batch_info."
        # No pinned allocator on a CPU host; TPU runs the logprob-count copy.
        stack.enter_context(patch(fbi + "_is_cpu", True))
        stack.enter_context(patch(fbi + "_is_tpu", True))
        stack.enter_context(patch(fbi + "mambaish_config", lambda config: None))
        stack.enter_context(
            patch(
                "sglang.srt.layers.dp_attention._decode_sum_len_fits_custom_all_reduce",
                lambda counts: False,  # a spec server never takes it
            )
        )
        yield


@contextlib.contextmanager
def _hooks(on: bool, scalar: bool = True, impl=mlp_sync_cache):
    """The hooks as the registry installs them (AROUND wrappers), or none;
    ``scalar``: SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE as well."""
    if not on:
        yield
        return
    targets = [
        (
            TpuSpecWorker,
            "_prepare_verify_forward_batch",
            impl.prepare_verify_forward_batch,
        ),
        (ForwardBatch, "init_mlp_sync_metadata", impl.init_mlp_sync_metadata),
        (forward_batch_info, "mlp_sync_host_counts", impl.mlp_sync_host_counts),
    ]
    if scalar:
        targets.append(
            (ForwardBatch, "_init_num_token_non_padded", impl.init_num_token_non_padded)
        )
    with contextlib.ExitStack() as stack:
        for owner, name, hook in targets:
            original = getattr(owner, name)
            stack.enter_context(
                patch.object(owner, name, _wrap_fn(original, hook, HookType.AROUND))
            )
        yield


@dataclasses.dataclass
class _Step:
    """One busy-rank spec cycle: the per-rank live requests and the agreed bucket."""

    live: list  # live requests per DP rank (this rank: live[RANK])
    seq_lens: list  # this rank's committed lengths
    extend_in_batch: bool = False
    mixed: bool = False
    # A MIXED step's gathered verify counts (upper bounds) when they differ from live.
    global_bs: list | None = None

    @property
    def bucket(self) -> int:
        need = max(max(self.global_bs or self.live), 1)
        return next(b for b in BUCKETS if b >= need)


def _verify_view(step: _Step, device) -> tuple[ScheduleBatch, DFlashVerifyInput]:
    """The bucket-padded ScheduleBatch view _build_verify_batch hands
    _prepare_verify_forward_batch, and the verify input."""
    bs, pbs = step.live[RANK], step.bucket
    seq = list(step.seq_lens[:bs]) + [0] * (pbs - bs)
    req = list(range(1, bs + 1)) + [0] * (pbs - bs)
    tokens = torch.arange(pbs * ROWS, device=device) + 7 * sum(seq)
    batch = _schedule_batch(
        forward_mode=ForwardMode.DECODE if bs else ForwardMode.IDLE,
        req_pool_indices=torch.tensor(req, device=device),
        seq_lens=torch.tensor(seq, device=device),
        seq_lens_cpu=torch.tensor(seq),
        out_cache_loc=torch.arange(pbs * ROWS, device=device) + 256,
        reqs=[],
        global_num_tokens=list(step.live),
        global_num_tokens_for_logprob=list(step.live),
        is_extend_in_batch=step.extend_in_batch,
    )
    if step.mixed:
        batch.mixed_verify = object()  # read only for presence by the scope guard
    spec = DFlashVerifyInput(
        draft_token=tokens,
        positions=(
            torch.arange(ROWS, device=device)
            + torch.tensor(seq, device=device)[:, None]
        ).reshape(-1),
        draft_token_num=ROWS,
        custom_mask=None,
        capture_hidden_mode=CaptureHiddenMode.FULL,
    )
    return batch, spec


def _draft_batch(rank: _Rank, step: _Step) -> ForwardBatch:
    """The draft forward's ForwardBatch at the bucket (forward_draft_rows' DP part)."""
    pbs, device = step.bucket, rank.device
    fb = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=pbs,
        input_ids=torch.zeros(pbs * ROWS, dtype=torch.int64, device=device),
        req_pool_indices=torch.zeros(pbs, dtype=torch.int64, device=device),
        seq_lens=torch.ones(pbs, dtype=torch.int64, device=device),
        out_cache_loc=torch.zeros(pbs * ROWS, dtype=torch.int64, device=device),
        seq_lens_sum=pbs,
        positions=torch.zeros(pbs * ROWS, dtype=torch.int64, device=device),
        spec_info=DFlashVerifyInput(
            draft_token=torch.empty(0, dtype=torch.long, device=device),
            positions=torch.empty(0, dtype=torch.int64, device=device),
            draft_token_num=ROWS,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        ),
    )
    draft_forward.set_bucket_dp_metadata(
        fb,
        runner=rank.runner,
        num_tokens=pbs * ROWS,
        bs=pbs,
        mode=ForwardMode.TARGET_VERIFY,
    )
    return fb


def _run_step(rank: _Rank, step: _Step):
    """The cycle's MLP-sync prep: verify build (init_new, set_bucket_dp_metadata),
    then each forward's prepare_mlp_sync_batch and local count, draft and verify."""
    batch, spec = _verify_view(step, rank.device)
    verify = TpuSpecWorker._prepare_verify_forward_batch(rank.worker, batch, spec)
    return (batch, *_finish_step(rank, step, verify))


def _finish_step(rank: _Rank, step: _Step, verify: ForwardBatch):
    # _build_verify_batch's fused-EP live-rows tag (SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS).
    set_live_verify_rows(verify, step.live[RANK] * ROWS)
    draft = _draft_batch(rank, step)
    for fb in (draft, verify):
        fb.prepare_mlp_sync_batch(rank.runner)
        if fb.global_num_token_non_padded is not None:
            # As registered: AROUND set_local_num_token_non_padded (live rows).
            lower_local_count(
                ForwardBatch.set_local_num_token_non_padded, fb, sharded=False
            )
    return verify, draft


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
    if hasattr(value, "name") and hasattr(value, "value"):  # enums
        return (type(value).__name__, value.name)
    return type(value).__name__


def _aliases(obj) -> list:
    """Which tensor fields share an object or storage (a compiled input's alias
    pattern; a 0-d reshape is a new object over the same storage)."""
    tensors = [
        (k, v) for k, v in sorted(vars(obj).items()) if isinstance(v, torch.Tensor)
    ]

    def shared(x, y):
        if x is y:
            return True
        if "meta" in (x.device.type, y.device.type) or not x.numel() or not y.numel():
            return False
        return x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()

    return [
        (a, b)
        for i, (a, x) in enumerate(tensors)
        for b, y in tensors[i + 1 :]
        if shared(x, y)
    ]


def _snapshot(obj) -> dict:
    out = {f.name: _describe(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    out["__aliases__"] = _aliases(obj)
    out.update(
        {
            k: _describe(v)
            for k, v in vars(obj).items()
            if k not in out and not k.startswith("__")
        }
    )
    return out


def _run_sequence(steps, *, on: bool, device="cpu", scalar: bool = True):
    rank = _Rank(torch.device(device))
    snaps = []
    with _serving(), _hooks(on, scalar=scalar):
        for step in steps:
            batch, verify, draft = _run_step(rank, step)
            snaps.append((_snapshot(verify), _snapshot(draft), _snapshot(batch)))
            if on:
                _assert_cache_invariants(verify, draft)
    return snaps


def _assert_cache_invariants(verify, draft):
    for tensor, version in mlp_sync_cache._scalars.values():
        assert tensor._version == version
    for tensor, version in mlp_sync_cache._host_counts.values():
        assert tensor._version == version
    cached = {id(t) for t, _ in mlp_sync_cache._scalars.values()}
    for fb in (verify, draft):
        fields = [
            getattr(fb, f.name)
            for f in dataclasses.fields(fb)
            if isinstance(getattr(fb, f.name), torch.Tensor)
            and f.name != "global_num_token_non_padded"
        ]
        # A cached scalar is the global count only; it never aliases another
        # input of the same forward.
        assert not any(id(t) in cached for t in fields)


def _assert_same(off, on):
    assert len(off) == len(on)
    for i, (a, b) in enumerate(zip(off, on)):
        for part, x, y in zip(("verify", "draft", "view"), a, b):
            diff = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
            assert not diff, (i, part, [(k, x.get(k), y.get(k)) for k in diff])


# --- transitions -------------------------------------------------------------


TRANSITIONS = {
    "steady_1live": [_Step([0, 0, 0, 0, 1, 0, 0, 0], [100 + 3 * i]) for i in range(4)],
    "composition_change": [
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [100]),
        _Step([0, 0, 0, 0, 2, 0, 0, 0], [104, 50]),  # admit (bucket 1 -> 2)
        _Step([0, 0, 0, 0, 2, 0, 0, 0], [108, 54]),
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [58]),  # finish / abort (2 -> 1)
    ],
    "extend_in_batch": [
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [100]),
        _Step([1, 0, 0, 0, 1, 0, 0, 0], [104], extend_in_batch=True),
        _Step([1, 0, 0, 0, 1, 0, 0, 0], [108]),
    ],
    "mixed": [
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [100]),
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [104], mixed=True),
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [108]),
    ],
    "idle_rank": [
        _Step([1, 0, 0, 0, 0, 0, 0, 0], []),
        _Step([1, 0, 0, 0, 0, 0, 0, 0], []),
        _Step([1, 0, 0, 0, 1, 0, 0, 0], [30]),
        _Step([0, 0, 0, 0, 0, 0, 2, 0], []),
    ],
    "dp_count_change": [
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [100]),
        _Step([0, 3, 0, 0, 1, 0, 0, 0], [104]),  # a peer's count moves the bucket
        _Step([0, 3, 0, 0, 1, 1, 0, 0], [108]),
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [112]),
    ],
    "bucket_change": [
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [100]),
        _Step([0, 0, 0, 0, 4, 0, 0, 0], [1, 2, 3, 4]),
        _Step([0, 0, 0, 0, 5, 0, 0, 0], [1, 2, 3, 4, 5]),  # bucket 8
        _Step([9, 0, 0, 0, 5, 0, 0, 0], [2, 3, 4, 5, 6]),  # bucket 16
        _Step([0, 0, 0, 0, 1, 0, 0, 0], [7]),
    ],
}


@pytest.mark.parametrize("name", sorted(TRANSITIONS))
def test_transitions_match_off(name):
    steps = TRANSITIONS[name]
    _assert_same(_run_sequence(steps, on=False), _run_sequence(steps, on=True))


@pytest.mark.parametrize("name", sorted(TRANSITIONS))
def test_transitions_match_off_without_scalar_cache(name):
    """SGLANG_TPU_NATIVE_MLP_SYNC_CACHE alone (no scalar cache)."""
    steps = TRANSITIONS[name]
    _assert_same(
        _run_sequence(steps, on=False), _run_sequence(steps, on=True, scalar=False)
    )
    assert not mlp_sync_cache._scalars


@pytest.mark.parametrize("name", sorted(TRANSITIONS))
def test_transitions_match_off_on_device_stand_in(name):
    """On "meta" (a non-host device), every field keeps its device, dtype, shape
    and stride: no host-built count reaches a forward."""
    steps = TRANSITIONS[name]
    _assert_same(
        _run_sequence(steps, on=False, device="meta"),
        _run_sequence(steps, on=True, device="meta"),
    )


def _random_steps(rng: random.Random, n: int) -> list:
    steps, seq = [], []
    for _ in range(n):
        live = [rng.choice((0, 0, 0, 1, 1, 2, 3, 4, 6, 9)) for _ in range(DP)]
        # Keep this rank's requests across steps unless the composition changes.
        bs = live[RANK]
        if len(seq) != bs or rng.random() < 0.3:
            seq = [rng.randint(1, 5000) for _ in range(bs)]
        else:
            seq = [s + rng.randint(1, ROWS) for s in seq]
        steps.append(
            _Step(
                live=live,
                seq_lens=list(seq),
                extend_in_batch=rng.random() < 0.1,
                mixed=rng.random() < 0.05,
            )
        )
    return steps


@pytest.mark.parametrize("seed", range(12))
def test_randomized_differential(seed):
    steps = _random_steps(random.Random(seed), 25)
    _assert_same(_run_sequence(steps, on=False), _run_sequence(steps, on=True))


def test_dp_off_runs_the_original_path():
    steps = TRANSITIONS["steady_1live"][:2]
    _assert_same(
        _run_sequence_no_dp(steps, on=False), _run_sequence_no_dp(steps, on=True)
    )
    assert mlp_sync_cache._counts["skip_no_dp"] == 2
    assert mlp_sync_cache._counts["scope"] == 0


def _run_sequence_no_dp(steps, *, on):
    """Without attention DP, only the verify build (no DP prep follows)."""
    rank = _Rank(torch.device("meta"))
    snaps = []
    with _serving(dp=False), _hooks(on):
        for step in steps:
            batch, spec = _verify_view(step, rank.device)
            verify = TpuSpecWorker._prepare_verify_forward_batch(
                rank.worker, batch, spec
            )
            snaps.append((_snapshot(verify), {}, _snapshot(batch)))
    return snaps


# --- cache behaviour ---------------------------------------------------------


def test_cache_hits_misses_and_scope_counts():
    steps = TRANSITIONS["composition_change"] + TRANSITIONS["extend_in_batch"]
    _run_sequence(steps, on=True)
    c = mlp_sync_cache._counts
    assert c["scope"] == 6 and c["skip_extend"] == 1
    # The first lookup uploads every bucket's count (bucket x 6 rows); every
    # verify then hits, so no bucket mixes a fresh upload and a cached buffer.
    assert c["scalar_miss"] == len(BUCKETS) and c["scalar_hit"] == 6
    assert {k[0] for k in mlp_sync_cache._scalars} == {b * ROWS for b in BUCKETS}
    # Host sources: per forward two copies (counts, logprob counts) of a few keys.
    assert c["host_miss"] + c["host_hit"] == 2 * 2 * len(steps)
    assert c["host_miss"] <= 8
    assert c["rebuilt"] == 0


def test_in_place_write_is_rebuilt_not_reused(caplog):
    device = torch.device("cpu")
    first = mlp_sync_cache.verify_count_scalar(6, torch.int32, device)
    assert mlp_sync_cache.verify_count_scalar(6, torch.int32, device) is first
    first.fill_(5)  # a writer the guarded paths do not have
    with caplog.at_level(logging.ERROR, logger=mlp_sync_cache.__name__):
        second = mlp_sync_cache.verify_count_scalar(6, torch.int32, device)
    assert second is not first and int(second) == 6
    assert mlp_sync_cache._counts["rebuilt"] == 1
    assert "written in place" in caplog.text


def test_host_counts_key_on_values_dtype_and_pin():
    built = []

    def original(values, dtype, pin_memory):
        built.append((tuple(values), dtype, pin_memory))
        return torch.tensor(values, dtype=dtype)

    f = mlp_sync_cache.mlp_sync_host_counts
    a = f(original, [6] * 8, None, False)
    assert f(original, [6] * 8, None, False) is a
    assert f(original, [6] * 8, torch.int32, False) is not a
    assert f(original, [6] * 8, None, True) is not a
    b = f(original, [12] * 8, None, False)
    assert b.tolist() == [12] * 8 and a.tolist() == [6] * 8
    assert len(built) == 4
    # Non-int entries (tensors, numpy ints) and ragged (SUM_LEN) lists bypass it.
    f(original, [torch.tensor(1)] * 8, None, False)
    f(original, [512, 137, 0, 0, 0, 0, 0, 0], None, False)
    assert mlp_sync_cache._counts["host_bypass"] == 2
    assert len(mlp_sync_cache._host_counts) == 4


def test_scalar_cache_keys_on_value_dtype_and_device():
    s = mlp_sync_cache.verify_count_scalar
    a = s(6, torch.int32, "cpu")
    assert s(6, torch.int32, torch.device("cpu")) is a
    assert s(12, torch.int32, "cpu") is not a
    assert s(6, torch.int64, "cpu") is not a
    assert s(6, torch.int32, "meta") is not a
    assert int(a) == 6 and a.shape == () and a.dtype == torch.int32


def test_dead_count_reaching_the_forward_raises():
    """If set_bucket_dp_metadata stopped replacing the host-built counts, the scope
    raises instead of letting a host tensor into the forward."""
    rank = _Rank(torch.device("meta"))
    step = TRANSITIONS["steady_1live"][0]
    with (
        _serving(),
        _hooks(True),
        patch.object(draft_forward, "set_bucket_dp_metadata", lambda *a, **k: None),
        patch(
            "sglang_tpu.experimental.speculative.base_spec_worker.set_bucket_dp_metadata",
            lambda *a, **k: None,
        ),
    ):
        batch, spec = _verify_view(step, rank.device)
        with pytest.raises(RuntimeError, match="host-built DP count"):
            TpuSpecWorker._prepare_verify_forward_batch(rank.worker, batch, spec)
    assert mlp_sync_cache._state.dead is None  # the scope closed


def test_engagement_line(caplog, monkeypatch):
    monkeypatch.setattr(mlp_sync_cache, "_LOG_EVERY", 2)
    with caplog.at_level(logging.INFO, logger=mlp_sync_cache.__name__):
        _run_sequence(TRANSITIONS["steady_1live"], on=True)
    lines = [r.getMessage() for r in caplog.records if "event=scope" in r.getMessage()]
    assert lines[0].startswith("[TPU] site=native_mlp_sync_cache event=scope used=True")
    assert len(lines) == 3  # calls 1, 2, 4


def test_registration_is_gated_and_targets_resolve():
    import importlib

    env, scalar = (
        tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_CACHE,
        tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE,
    )
    with env.override(False), scalar.override(True):
        assert mlp_sync_cache.hook_specs() == []
    with env.override(True), scalar.override(False):
        assert len(mlp_sync_cache.hook_specs()) == 3
        assert not any(
            "_init_num_token_non_padded" in t for t, _, _ in mlp_sync_cache.hook_specs()
        )
    with env.override(True), scalar.override(True):
        specs = mlp_sync_cache.hook_specs()
    assert len(specs) == 4
    for target, hook, kind in specs:
        assert kind == HookType.AROUND
        path = target.split(".")
        for i in range(len(path) - 1, 0, -1):
            try:
                obj = importlib.import_module(".".join(path[:i]))
            except ImportError:
                continue
            for attr in path[i:]:
                obj = getattr(obj, attr)
            assert callable(obj)
            break
        else:
            raise AssertionError(target)


# --- MIXED verify half (SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED) ----------------


@contextlib.contextmanager
def _mixed_flag(on: bool):
    """SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED, read afresh (it is read once per
    process: reset() drops the cached read)."""
    mlp_sync_cache.reset()
    with tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED.override(on):
        yield


@dataclasses.dataclass
class _MixedStep:
    """One MIXED step as this rank's verify half sees it.

    role "prompt": a prompt + verify rank; the verify part is the running batch
    hung on the prompt batch (scheduler: its own MLP-sync counts cleared).
    role "verify_only": the running batch is the step's batch, with the
    container's MLP-sync counts (prompt tokens) and is_extend_in_batch."""

    global_verify_bs: list  # gathered verify bounds per rank
    n_verify: int  # this rank's verify requests (<= its bound)
    seq_lens: list
    role: str
    global_prompt_rows: tuple = (0, 512, 0, 0, 0, 0, 0, 0)

    def step(self) -> _Step:
        live = list(self.global_verify_bs)
        live[RANK] = self.n_verify
        return _Step(live, self.seq_lens, global_bs=list(self.global_verify_bs))

    def plan(self):
        from sglang.srt.speculative.mixed_verify import MixedVerifyPlan

        return MixedVerifyPlan(
            n_prompt_rows=self.global_prompt_rows[RANK],
            n_verify=self.n_verify,
            num_verify_rows=ROWS,
            global_prompt_rows=tuple(self.global_prompt_rows),
            global_verify_bs=tuple(self.global_verify_bs),
        )


def _mixed_verify_view(ms: _MixedStep, device):
    batch, spec = _verify_view(ms.step(), device)
    batch.mixed_verify = ms.plan()
    if ms.role == "prompt":
        batch.global_num_tokens = None
        batch.global_num_tokens_for_logprob = None
        batch.is_extend_in_batch = False
    else:
        assert ms.role == "verify_only"
        batch.global_num_tokens = list(ms.global_prompt_rows)
        batch.global_num_tokens_for_logprob = list(ms.global_prompt_rows)
        batch.is_extend_in_batch = True
    return batch, spec


def _run_mixed_step(rank: _Rank, ms: _MixedStep):
    """_forward_mixed's verify half up to the forward: the build inside
    overridden_fields(verify, **verify_sync_fields(plan)) at _decode_bucket's
    bucket, then the cycle's MLP-sync prep as on a plain verify."""
    from sglang_tpu.experimental.speculative.mixed_step import verify_sync_fields
    from sglang_tpu.experimental.speculative.spec_utils import overridden_fields

    step = ms.step()
    batch, spec = _mixed_verify_view(ms, rank.device)
    bucketer = SimpleNamespace(
        next_bucket=lambda n: next(b for b in BUCKETS if b >= max(n, 1))
    )
    worker = SimpleNamespace(
        _dp_attention=True, _attn_tp_size=1, _pad_bs=bucketer.next_bucket
    )
    with overridden_fields(batch, **verify_sync_fields(batch.mixed_verify)) as view:
        # The verify bucket is a decode bucket (warmed scalar keys).
        assert TpuSpecWorker._decode_bucket(worker, view, ms.n_verify) == step.bucket
        assert step.bucket in BUCKETS
        verify = TpuSpecWorker._prepare_verify_forward_batch(rank.worker, view, spec)
    return (batch, *_finish_step(rank, step, verify))


MIXED_CASES = {
    "prompt_rank_1live": _MixedStep([1, 0, 0, 0, 1, 0, 0, 0], 1, [100], "prompt"),
    "verify_only_1live": _MixedStep([1, 0, 0, 0, 1, 0, 0, 0], 1, [100], "verify_only"),
    "prompt_rank_peer_bucket": _MixedStep(
        [0, 3, 0, 0, 2, 0, 0, 0], 2, [100, 40], "prompt"
    ),
    "verify_only_bound_above_live": _MixedStep(
        [0, 0, 0, 0, 5, 0, 1, 0], 4, [7, 8, 9, 10], "verify_only"
    ),
    "prompt_rank_bucket16": _MixedStep([9, 0, 0, 0, 2, 0, 0, 0], 2, [5, 6], "prompt"),
}


def _run_mixed_sequence(cases, *, on: bool, mixed: bool, device="cpu"):
    rank = _Rank(torch.device(device))
    snaps = []
    with _serving(), _mixed_flag(mixed), _hooks(on):
        for ms in cases:
            if isinstance(ms, _Step):
                batch, verify, draft = _run_step(rank, ms)
            else:
                batch, verify, draft = _run_mixed_step(rank, ms)
            snaps.append((_snapshot(verify), _snapshot(draft), _snapshot(batch)))
            if on:
                _assert_cache_invariants(verify, draft)
        counts = dict(mlp_sync_cache._counts)
    return snaps, counts


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("name", sorted(MIXED_CASES))
def test_mixed_verify_fields_match_with_flag(name, device):
    """Every ForwardBatch field reaching the verify forward (DP counts, logprob
    counts, num_token_non_padded, DP metadata) and the view: bitwise the same
    with no hooks, hooks with MIXED skipped, and hooks with MIXED in scope."""
    cases = [MIXED_CASES[name]] * 2
    off, _ = _run_mixed_sequence(cases, on=False, mixed=False, device=device)
    skip, c_skip = _run_mixed_sequence(cases, on=True, mixed=False, device=device)
    scoped, c_on = _run_mixed_sequence(cases, on=True, mixed=True, device=device)
    _assert_same(off, skip)
    _assert_same(off, scoped)
    assert c_skip["skip_mixed"] == 2 and c_skip["scope_mixed"] == 0
    assert c_on["scope_mixed"] == 2 and c_on["skip_mixed"] == 0
    assert c_on["scope"] == 0 and c_on["skip_extend"] == 0


def _all_mixed_with_plain():
    """MIXED verifies between plain verifies and an extend-in-batch step."""
    plain = TRANSITIONS["composition_change"]
    seq = []
    for i, ms in enumerate(sorted(MIXED_CASES)):
        seq += [plain[i % len(plain)], MIXED_CASES[ms]]
    return seq + TRANSITIONS["extend_in_batch"]


def test_mixed_in_sequence_matches_and_hits_warm_scalars():
    seq = _all_mixed_with_plain()
    off, _ = _run_mixed_sequence(seq, on=False, mixed=False)
    on, c = _run_mixed_sequence(seq, on=True, mixed=True)
    _assert_same(off, on)
    n_mixed = sum(isinstance(ms, _MixedStep) for ms in seq)
    assert c["scope_mixed"] == n_mixed and c["skip_mixed"] == 0
    assert c["skip_extend"] == 1
    # The only scalar misses are the startup prefill of every bucket; every MIXED
    # verify's count (bucket x rows) is one of them.
    assert c["scalar_miss"] == len(BUCKETS)
    assert c["scalar_hit"] == c["scope"] + c["scope_mixed"]
    assert {k[0] for k in mlp_sync_cache._scalars} == {b * ROWS for b in BUCKETS}
    assert {ms.step().bucket * ROWS for ms in seq if isinstance(ms, _MixedStep)} <= {
        b * ROWS for b in BUCKETS
    }
    assert c["rebuilt"] == 0


def test_mixed_flag_off_keeps_skipping():
    seq = _all_mixed_with_plain()
    off, _ = _run_mixed_sequence(seq, on=False, mixed=False)
    on, c = _run_mixed_sequence(seq, on=True, mixed=False)
    _assert_same(off, on)
    n_mixed = sum(isinstance(ms, _MixedStep) for ms in seq)
    assert c["skip_mixed"] == n_mixed and c["scope_mixed"] == 0
    assert c["scope"] == len(seq) - n_mixed - 1


@pytest.mark.parametrize("role", ["prompt", "verify_only"])
def test_mixed_dead_count_reaching_the_forward_raises(role):
    rank = _Rank(torch.device("meta"))
    ms = dataclasses.replace(MIXED_CASES["prompt_rank_1live"], role=role)
    with (
        _serving(),
        _mixed_flag(True),
        _hooks(True),
        patch(
            "sglang_tpu.experimental.speculative.base_spec_worker.set_bucket_dp_metadata",
            lambda *a, **k: None,
        ),
    ):
        with pytest.raises(RuntimeError, match="host-built DP count"):
            _run_mixed_step(rank, ms)
    assert mlp_sync_cache._state.dead is None


def test_mixed_flag_is_read_once_per_process():
    with tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED.override(True):
        assert mlp_sync_cache._scope_mixed() is True
    with tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED.override(False):
        assert mlp_sync_cache._scope_mixed() is True  # fixed after the first read
        mlp_sync_cache.reset()
        assert mlp_sync_cache._scope_mixed() is False
    assert tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED.get() is False  # default


def test_mixed_engagement_line(caplog):
    with caplog.at_level(logging.INFO, logger=mlp_sync_cache.__name__):
        _run_mixed_sequence([MIXED_CASES["verify_only_1live"]], on=True, mixed=True)
    lines = [
        r.getMessage() for r in caplog.records if "event=scope_mixed" in r.getMessage()
    ]
    assert lines and lines[0].startswith(
        "[TPU] site=native_mlp_sync_cache event=scope_mixed used=True"
    )


def _mixed_device_ops(cases, *, on: bool, mixed: bool):
    rank = _Rank(torch.device("meta"))
    per_step = []
    with _serving(), _mixed_flag(mixed), _hooks(on):
        for ms in cases:
            with _DeviceOps() as rec:
                _run_mixed_step(rank, ms)
            per_step.append(rec.ops)
    return per_step


@pytest.mark.parametrize("name", sorted(MIXED_CASES))
def test_mixed_device_ops_drop_three_uploads(name):
    """A MIXED verify half in scope: the same eager device ops except the two dead
    count uploads and the scalar upload (cached after the first build)."""
    cases = [MIXED_CASES[name]] * 3
    off = _mixed_device_ops(cases, on=False, mixed=False)
    skip = _mixed_device_ops(cases, on=True, mixed=False)
    on = _mixed_device_ops(cases, on=True, mixed=True)
    strip = lambda ops: [op for op in ops if not _is_upload(op)]
    assert [strip(a) for a in off] == [strip(b) for b in on]
    n = lambda run: [sum(map(_is_upload, ops)) for ops in run]
    assert n(skip) == n(off)  # flag off: MIXED unchanged
    assert [a - b for a, b in zip(n(off), n(on))] == [2 + 1 - len(BUCKETS), 3, 3]


# --- compile census proxy ----------------------------------------------------


class _DeviceOps(TorchDispatchMode):
    """Every aten op that touches the stand-in device, with its tensor signatures
    and non-tensor arguments (what a deferred program's fingerprint would see)."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        flat = [*args, *kwargs.values()]
        if isinstance(out, (tuple, list)):
            flat += list(out)
        else:
            flat.append(out)
        tensors = [t for t in flat if isinstance(t, torch.Tensor)]
        if any(t.device.type == "meta" for t in tensors):
            sig = tuple(
                (a.device.type, a.dtype, tuple(a.shape), a.stride())
                if isinstance(a, torch.Tensor)
                else repr(a)
                for a in [*args, *kwargs.values()]
            )
            self.ops.append((str(func), sig))
        return out


def _is_upload(op) -> bool:
    name, sig = op
    return (
        name == "aten._to_copy.default"
        and isinstance(sig[0], tuple)
        and sig[0][0] == "cpu"
    )


def _device_ops(steps, *, on: bool):
    rank = _Rank(torch.device("meta"))
    with _serving(), _hooks(on):
        per_step = []
        for step in steps:
            with _DeviceOps() as rec:
                _run_step(rank, step)
            per_step.append(rec.ops)
    return per_step


@pytest.mark.parametrize("name", sorted(TRANSITIONS))
def test_device_op_stream_differs_only_by_removed_uploads(name):
    steps = TRANSITIONS[name]
    off, on = _device_ops(steps, on=False), _device_ops(steps, on=True)
    for i, (step, a, b) in enumerate(zip(steps, off, on)):
        # Every eager device op other than an H2D transfer: same sequence, same
        # signatures and arguments.
        assert [op for op in a if not _is_upload(op)] == [
            op for op in b if not _is_upload(op)
        ]
        # The transfers on only gets fewer, except the one-time upload of the
        # other buckets' 0-d counts at the first scoped verify (step 0 here).
        ups_a = [op for op in a if _is_upload(op)]
        ups_b = [op for op in b if _is_upload(op)]
        assert len(ups_b) <= len(ups_a) + (len(BUCKETS) - 1 if i == 0 else 0)
        for op in ups_b:
            assert op in ups_a


def test_steady_cycle_drops_three_uploads():
    """A steady 1-live cycle: the verify build's two dead count uploads and its
    scalar upload are gone; the draft's and verify's copies all remain."""
    steps = TRANSITIONS["steady_1live"]
    off, on = _device_ops(steps, on=False), _device_ops(steps, on=True)
    n_off = [sum(map(_is_upload, ops)) for ops in off]
    n_on = [sum(map(_is_upload, ops)) for ops in on]
    # First cycle: all bucket scalars upload (5 in place of 1); later cycles hit.
    assert [a - b for a, b in zip(n_off, n_on)] == [2 + 1 - len(BUCKETS), 3, 3, 3]
    copies = lambda ops: [op for op in ops if op[0] == "aten.copy_.default"]
    assert [copies(a) for a in off] == [copies(b) for b in on]


def test_scalar_never_aliases_host_upload_device_scalar():
    """fused EP's live-rows local count (host_upload.device_scalar) can equal the
    global count (c4 1-live: 6 and 6); the two must stay separate tensors."""
    from sglang_tpu.host_upload import device_scalar

    ours = mlp_sync_cache.verify_count_scalar(6, torch.int32, "cpu")
    assert ours is not device_scalar(6, torch.int32, "cpu")


def test_prefill_counts_never_evict_a_recurring_decode_source():
    """MAX_LEN-padded prefill counts are uniform but arbitrary; LRU eviction keeps
    the verify/draft sources that recur every cycle."""
    f = mlp_sync_cache.mlp_sync_host_counts
    original = lambda values, dtype, pin_memory: torch.tensor(values, dtype=dtype)
    decode = f(original, [6] * 8, None, False)
    for n in range(1000, 1000 + 3 * mlp_sync_cache._MAX_HOST_COUNTS):
        f(original, [n] * 8, None, False)  # a prefill step's counts
        assert f(original, [6] * 8, None, False) is decode  # the next decode cycle
    assert len(mlp_sync_cache._host_counts) == mlp_sync_cache._MAX_HOST_COUNTS


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
