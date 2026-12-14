"""SGLANG_TPU_DSV41_MLP_SYNC_PYINTS (hooks/mlp_sync_pyints.py): the scheduler's
MLP-sync rows on Python ints.

Eight attention-DP ranks run as threads through the real
Scheduler.get_next_batch_to_run (spec + DP branch: two gathers per decode step),
SchedulerDPAttnAdapter, prepare_mlp_sync_batch_raw and MLPSyncBatchInfo.all_gather,
with the hook stack of a served DSV4.1 process (decoder_replay_sync's column hooks,
hooks/dp_sync_shm.py on exchange_sync_rows). The exchange is the real ShmRowExchange
over an in-process block (the test double of the shared-memory mapping). With the hook off and on:
- every gathered MLPSyncBatchInfo field, every synced batch field and every adapter
  callback agree (values, types, tensor dtype / shape / stride) over random batch
  compositions (busy, idle, extend, retraction, health checks, drain states,
  inactive ranks, DP metrics);
- each rank makes the same exchanges, in the same order, with the same widths;
- unsupported gathers run the original and log why, once.
test_dp_sync_shm.py checks the list rows on the real shared-memory block (gloo
processes) and their gloo fallback.
"""

import contextlib
import dataclasses
import logging
import os
import random
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import numpy as np
import pytest
import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components import dp_attn  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang_tpu import dp_sync_shm  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.hooks import dp_sync_shm as dp_sync_shm_hook  # noqa: E402
from sglang_tpu.hooks import mlp_sync_pyints  # noqa: E402
from sglang_tpu.models.deepseek_v41 import decoder_replay_sync  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

DP = 8
_GROUP = object()  # the TP CPU group (an opaque key for the exchange doubles)
_tl = threading.local()  # .rank: this thread's DP rank
_JOIN_S = 20.0


@pytest.fixture(autouse=True)
def _reset():
    mlp_sync_pyints.reset()
    yield
    mlp_sync_pyints.reset()


# --- exchange doubles ---------------------------------------------------------


def _row_exchange(rank, seq, rows, width):
    """The real ShmRowExchange (exchange / exchange_list / _wait_all) over an
    in-process block instead of a shared-memory mapping."""
    ex = dp_sync_shm.ShmRowExchange.__new__(dp_sync_shm.ShmRowExchange)
    ex._world, ex._rank, ex._width = seq.shape[1], rank, width
    ex._seq, ex._rows, ex._step = seq, rows, 0
    return ex


class _Registry:
    """ShmExchangeRegistry for thread ranks: one block per (width, dtype)."""

    def __init__(self, serve: bool = True):
        self.serve = serve
        self._lock = threading.Lock()
        self._blocks = {}
        self._exchanges = {}

    def get(self, *, group, local_row):
        return self.get_rows(
            group=group, width=local_row.numel(), dtype=local_row.dtype
        )

    def get_rows(self, *, group, width, dtype=torch.int64):
        assert group is _GROUP
        if not self.serve:
            return None
        with self._lock:
            block = self._blocks.setdefault(
                (width, dtype),
                (np.zeros((2, DP), np.int64), np.zeros((2, DP, width), np.int64)),
            )
            key = (_tl.rank, width, dtype)
            if key not in self._exchanges:
                self._exchanges[key] = _row_exchange(_tl.rank, *block, width)
            return self._exchanges[key]

    def serves(self, group):
        return self.serve

    def steps(self, rank):
        return {k[1:]: ex._step for k, ex in self._exchanges.items() if k[0] == rank}


class _ThreadGloo:
    """The stock exchange_sync_rows for thread ranks (a barrier all-gather)."""

    def __init__(self):
        self._barrier = threading.Barrier(DP, timeout=_JOIN_S)
        self._slots = [None] * DP

    def __call__(self, global_flat, local_row, group):
        self._slots[_tl.rank] = local_row.clone()
        self._barrier.wait()
        global_flat.copy_(torch.cat(self._slots))
        self._barrier.wait()


# --- one rank's scheduler -------------------------------------------------------


class _Batch:
    """The ScheduleBatch surface the MLP-sync path reads."""

    def __init__(self, mode, reqs, *, extend=None, logprob=False, spec_ok=True):
        self.forward_mode = mode
        self.reqs = list(reqs)
        self.return_logprob = logprob
        self.spec_info = (
            None if mode.is_idle() else SimpleNamespace(cuda_graph_compatible=spec_ok)
        )
        self.encoder_swa_reset = None
        self.mixed_verify = None
        self.multimodal_inputs = None
        self.seq_lens_cpu = None
        self.dp_balance_stats = None
        self.batch_is_full = False
        self.is_prefill_only = False
        if extend is not None:
            self.extend_lens, self.prefix_lens, self.extend_logprob_start_lens = extend
            self.extend_num_tokens = sum(self.extend_lens)

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, **_):
        pass


class _Tbo(dp_attn.TboDPAttentionPreparer):
    """TBO on, so compute_output reads its tp0_info_cpu columns for real."""

    def prepare_all_gather(self, local_batch):
        self.enable_two_batch_overlap = True
        self.local_tbo_split_seq_index = 1
        mode = self._compute_local_forward_mode(local_batch)
        can = local_batch is None or not local_batch.forward_mode.is_extend()
        return can, mode


class _Adapter(dp_attn.SchedulerDPAttnAdapter):
    def get_idle_batch(self):
        return _Batch(ForwardMode.IDLE, [])


class _Backend:
    decoder_replay = True
    folds_encoder_swa_replay = False

    def scheduled_decoder_rows(self, batch, *, folds):
        if batch is None or batch.forward_mode.is_idle():
            return 0
        if batch.forward_mode.is_extend():
            return 4 * batch.extend_num_tokens + 1
        return 6 * batch.batch_size()


def _req(rng, rid):
    return SimpleNamespace(rid=rid, seqlen=rng.randint(1, 4000))


def _plan(seed: int, steps: int, inactive=()):
    """Per step and rank: running requests, a prefill batch or None, retraction,
    drain state, draft-graph vote. A prefill joins the running requests after it.
    ``inactive`` ranks (elastic EP: out of the TP group) schedule nothing."""
    rng = random.Random(seed)
    running = [
        [_req(rng, f"r{r}-{i}") for i in range(rng.randint(0, 3))] for r in range(DP)
    ]
    plan, n = [], 0
    for _ in range(steps):
        step = []
        for r in range(DP):
            u = rng.random()
            prefill = None
            if u < 0.25:
                k = rng.randint(1, 3)
                n += 1
                hc = rng.random() < 0.2
                reqs = [
                    _req(rng, (HEALTH_CHECK_RID_PREFIX if hc else "p") + f"{n}-{i}")
                    for i in range(k)
                ]
                ext = [rng.randint(1, 60) for _ in range(k)]
                pre = [rng.randint(0, 200) for _ in range(k)]
                logprob = rng.random() < 0.3
                starts = [rng.randint(0, e) if logprob else e - 1 for e in ext]
                prefill = (reqs, (ext, pre, starts), logprob)
            elif u < 0.35:
                running[r] = []  # every request finished: an idle rank
            if r in inactive:
                running[r], prefill = [], None
            step.append(
                dict(
                    running=list(running[r]),
                    prefill=prefill,
                    retract=rng.random() < 0.2,
                    drain=rng.choice([0, 1, 3, dp_attn.DRAIN_STATE_NO_LISTENER]),
                    spec_ok=rng.random() > 0.1,
                )
            )
            if prefill is not None:
                running[r] = running[r] + [
                    req
                    for req in prefill[0]
                    if not req.rid.startswith(HEALTH_CHECK_RID_PREFIX)
                ]
            if step[-1]["retract"] and running[r]:
                running[r] = running[r][:-1]
        plan.append(step)
    return plan


def _describe(value):
    if isinstance(value, torch.Tensor):
        return ("T", value.dtype, tuple(value.shape), value.stride(), value.tolist())
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [_describe(v) for v in value])
    if isinstance(value, msgspec.Struct):
        fields = {f: getattr(value, f) for f in value.__struct_fields__}
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = dataclasses.asdict(value)
    else:
        fields = None
    if fields is not None:
        fields.pop("sync_wait_seconds", None)  # a wall time
        return (type(value).__name__, _describe(sorted(fields.items())))
    return (type(value).__name__, value)


_INFO_SKIP = {"sync_wait_seconds"}
_BATCH_FIELDS = (
    "forward_mode",
    "global_num_tokens",
    "global_num_tokens_for_logprob",
    "is_extend_in_batch",
    "is_tpu_mm_extend_in_batch",
    "tbo_split_seq_index",
    "global_forward_mode",
    "can_run_decode_cuda_graph",
    "can_run_dp_draft_cuda_graph",
    "can_run_dp_prefill_cuda_graph",
    "dp_prefill_cuda_graph_max_prefix_len",
    "dp_cooperation_info",
    "dp_balance_stats",
    "global_decoder_rows",
    "recv_skipper_forward_mode",
)


def _info_snapshot(info):
    out = {
        f.name: _describe(getattr(info, f.name))
        for f in dataclasses.fields(info)
        if f.name not in _INFO_SKIP
    }
    out["global_decoder_rows"] = _describe(
        getattr(info, "global_decoder_rows", "unset")
    )
    return out


def _batch_snapshot(batch):
    if batch is None:
        return None
    return {
        name: _describe(getattr(batch, name, "unset")) for name in _BATCH_FIELDS
    } | {"bs": batch.batch_size()}


def _rank_loop(rank, plan, out):
    _tl.rank = rank
    rng_rows = []
    peer_shutdowns = []
    step_box = [None]
    adapter = _Adapter(
        model_runner=SimpleNamespace(
            prefill_cuda_graph_runner=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            model_config=object(),
            attn_backend=_Backend(),
        ),
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        tree_cache=None,
        offload_tags=set(),
        model_config=None,
        enable_overlap=True,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        get_require_mlp_sync=lambda: True,
        get_drain_state=lambda: step_box[0]["drain"],
        on_drain_rows=rng_rows.append,
        on_peer_shutdown=lambda: peer_shutdowns.append(1),
    )
    batches = []
    for step in plan:
        mine = step[rank]
        step_box[0] = mine
        running = _Batch(ForwardMode.DECODE, mine["running"], spec_ok=mine["spec_ok"])
        prefill = None
        if mine["prefill"] is not None:
            reqs, extend, logprob = mine["prefill"]
            prefill = _Batch(ForwardMode.EXTEND, reqs, extend=extend, logprob=logprob)

        def update_running_batch(rb, mine=mine):
            reqs = rb.reqs[:-1] if mine["retract"] else rb.reqs
            return _Batch(ForwardMode.DECODE, reqs, spec_ok=mine["spec_ok"])

        sched = SimpleNamespace(
            scheduler_stage_metrics=None,
            process_pending_chunked_abort=lambda: None,
            _process_hicache_events=lambda: None,
            dllm_config=None,
            enable_mixed_verify=False,
            chunked_req=None,
            enable_hisparse=False,
            _should_defer_prefill=lambda rb: False,
            get_new_batch_prefill=lambda rb, p=prefill: SimpleNamespace(
                batch_to_run=p, running_batch=rb
            ),
            require_mlp_sync=True,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            dp_attn_adapter=adapter,
            update_running_batch=update_running_batch,
            _finish_next_batch=lambda ret, rb: SimpleNamespace(
                batch_to_run=ret, running_batch=rb
            ),
        )
        nb = Scheduler.get_next_batch_to_run(sched, running, None)
        batches.append(_batch_snapshot(nb.batch_to_run))
    out[rank] = dict(
        batches=batches, drain_rows=rng_rows, peer_shutdowns=peer_shutdowns
    )


@contextlib.contextmanager
def _stack(
    *,
    on,
    registry,
    gloo,
    active=None,
    metrics=False,
    probe=None,
    record=None,
    decoder_hooks=True,
    decoder_replay=True,
    exchange_extra=(),
):
    """The served hook stack, in registration order (later AROUND hooks wrap
    earlier ones), around the scheduler-side DP attention seams. ``exchange_extra``:
    more AROUND hooks on exchange_sync_rows (outside the shared-memory one), not
    added to the list-safe set."""
    info_cls = dp_attn.MLPSyncBatchInfo
    exchange_hooks = [
        (
            dp_attn,
            "exchange_sync_rows",
            dp_sync_shm_hook.exchange_sync_rows,
            HookType.AROUND,
        ),
    ] + [(dp_attn, "exchange_sync_rows", h, HookType.AROUND) for h in exchange_extra]
    decoder = [
        (
            dp_attn,
            "prepare_mlp_sync_batch_raw",
            decoder_replay_sync.sync_decoder_rows,
            HookType.AROUND,
        ),
        (
            info_cls,
            "_get_local_tensor",
            decoder_replay_sync.local_tensor_with_decoder_rows,
            HookType.AFTER,
        ),
        (
            info_cls,
            "_get_fallback_tensor",
            decoder_replay_sync.fallback_tensor_with_decoder_rows,
            HookType.AFTER,
        ),
        (
            info_cls,
            "all_gather",
            decoder_replay_sync.gathered_decoder_rows,
            HookType.AFTER,
        ),
        (
            dp_attn,
            "_update_gather_batch",
            decoder_replay_sync.batch_decoder_rows,
            HookType.AFTER,
        ),
    ]
    targets = exchange_hooks + (decoder if decoder_hooks else [])
    if on:
        hook = mlp_sync_pyints.all_gather if on is True else on
        targets.append((info_cls, "all_gather", hook, HookType.AROUND))
    safe = set(mlp_sync_pyints._LIST_SAFE_EXCHANGE_HOOKS)
    if record is not None:
        targets.append((dp_attn, "exchange_sync_rows", record, HookType.AROUND))
        safe.add(f"{record.__module__}.{record.__qualname__}")
    if probe is not None:
        targets.append((info_cls, "all_gather", probe, HookType.AROUND))
    parallel = SimpleNamespace(
        num_dp_ranks=DP,
        attn_tp_size=1,
        attn_cp_size=1,
        dwdp_size=1,
        tp_group=SimpleNamespace(
            cpu_group=_GROUP,
            device_group=object(),
            device="cpu",
            active_ranks_cpu=(
                torch.ones(DP, dtype=torch.int64) if active is None else active
            ),
        ),
    )
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(dp_attn, "exchange_sync_rows", gloo))
        stack.enter_context(patch.object(dp_sync_shm_hook, "_REGISTRY", registry))
        stack.enter_context(tpu_envs.SGLANG_TPU_DP_SYNC_SHM.override(True))
        stack.enter_context(patch.object(dp_attn, "_is_tpu", True))
        stack.enter_context(patch.object(dp_attn, "TboDPAttentionPreparer", _Tbo))
        stack.enter_context(
            patch.object(dp_attn, "world_dp_gather_enabled", lambda: False)
        )
        stack.enter_context(
            patch.object(dp_attn, "check_cuda_graph_backend", lambda *a: False)
        )
        stack.enter_context(
            patch.object(dp_attn, "cuda_graph_fully_disabled", lambda: False)
        )
        stack.enter_context(
            patch.object(dp_attn, "require_mlp_tp_gather", lambda **k: True)
        )
        stack.enter_context(patch.object(dp_attn, "get_parallel", lambda: parallel))
        stack.enter_context(
            patch.object(
                dp_attn,
                "get_schedule",
                lambda: SimpleNamespace(disable_overlap_schedule=False),
            )
        )
        stack.enter_context(
            patch.object(dp_attn, "_ENABLE_METRICS_DP_ATTENTION", metrics)
        )
        stack.enter_context(patch.object(dp_sync_shm, "_TIMEOUT_S", _JOIN_S))
        stack.enter_context(
            patch.object(mlp_sync_pyints, "_LIST_SAFE_EXCHANGE_HOOKS", frozenset(safe))
        )
        stack.enter_context(patch.object(_Backend, "decoder_replay", decoder_replay))
        stack.enter_context(
            patch.object(torch.distributed, "get_world_size", lambda group=None: DP)
        )
        for owner, name, hook, kind in targets:
            original = getattr(owner, name)
            stack.enter_context(
                patch.object(owner, name, _wrap_fn(original, hook, kind))
            )
        yield


def _run(plan, *, on, serve=True, active=None, metrics=False, **stack_kw):
    registry = _Registry(serve=serve)
    infos = {r: [] for r in range(DP)}
    exchanges = {r: [] for r in range(DP)}
    kinds = {r: set() for r in range(DP)}

    def probe(original, info, *args, **kwargs):
        result = original(info, *args, **kwargs)
        infos[_tl.rank].append(_info_snapshot(info))
        return result

    def record(original, global_flat, local_row, group):
        kind = "list" if isinstance(local_row, list) else "tensor"
        width = len(local_row) if kind == "list" else local_row.numel()
        exchanges[_tl.rank].append(width)
        kinds[_tl.rank].add(kind)
        return original(global_flat, local_row, group=group)

    out, errors = {}, []

    def body(rank):
        try:
            _rank_loop(rank, plan, out)
        except BaseException as e:  # noqa: BLE001 - surfaced below
            errors.append((rank, e))

    with _stack(
        on=on,
        registry=registry,
        gloo=_ThreadGloo(),
        active=active,
        metrics=metrics,
        probe=probe,
        record=record,
        **stack_kw,
    ):
        threads = [
            threading.Thread(target=body, args=(r,), daemon=True) for r in range(DP)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(_JOIN_S)
    if errors:
        raise errors[0][1]  # a failed rank leaves its peers waiting: report it
    assert not any(t.is_alive() for t in threads), "a rank thread hung"
    for r in range(DP):
        out[r]["infos"] = infos[r]
        out[r]["exchanges"] = exchanges[r]
        out[r]["kinds"] = kinds[r]
        out[r]["steps"] = registry.steps(r)
    return out


def _assert_same(off, on):
    for r in range(DP):
        a, b = off[r], on[r]
        assert a["exchanges"] == b["exchanges"], f"rank {r}: exchange order"
        assert a["steps"] == b["steps"], f"rank {r}: exchange steps"
        assert len(a["infos"]) == len(b["infos"]) == len(a["exchanges"])
        for i, (x, y) in enumerate(zip(a["infos"], b["infos"])):
            assert x == y, (
                f"rank {r} gather {i}: {[(k, x[k], y[k]) for k in x if x[k] != y[k]]}"
            )
        for i, (x, y) in enumerate(zip(a["batches"], b["batches"])):
            diff = x != y and [(k, x[k], y[k]) for k in x if x[k] != y[k]]
            assert not diff, f"rank {r} step {i}: {diff}"
        assert len(a["batches"]) == len(b["batches"])
        assert a["drain_rows"] == b["drain_rows"], f"rank {r}: drain rows"
        assert a["peer_shutdowns"] == b["peer_shutdowns"]


# --- tests ----------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_randomized_scheduler_steps_match_off(seed):
    plan = _plan(seed, steps=40)
    off = _run(plan, on=False)
    on = _run(plan, on=True)
    _assert_same(off, on)
    # The plan reaches the cases it is meant to.
    infos = [i for r in range(DP) for i in on[r]["infos"]]
    assert any(i["is_extend_in_batch"] == ("bool", True) for i in infos)
    assert any(i["any_health_check"] == ("bool", True) for i in infos)
    assert any(i["can_run_draft_cuda_graph"] == ("bool", False) for i in infos)
    # Two gathers on decode-only steps, one on prefill steps.
    assert len(on[0]["exchanges"]) > len(plan)
    # Every gather went through the list rows (one 15-wide exchange per rank).
    assert all(off[r]["kinds"] == {"tensor"} for r in range(DP))
    assert all(on[r]["kinds"] == {"list"} for r in range(DP))
    assert on[0]["steps"] == {(15, torch.int64): len(on[0]["exchanges"])}


def test_inactive_rank_and_dp_metrics_match_off():
    plan = _plan(7, steps=25, inactive=(3,))
    active = torch.ones(DP, dtype=torch.int64)
    active[3] = 0
    off = _run(plan, on=False, active=active, metrics=True)
    on = _run(plan, on=True, active=active, metrics=True)
    _assert_same(off, on)
    infos = on[0]["infos"]
    assert all(
        i["tp0_info_cpu"][4][3][12] == dp_attn.DRAIN_STATE_NO_LISTENER for i in infos
    )
    assert any(i["dp_cooperation_info"][0] == "DPCooperationInfo" for i in infos)


def test_gloo_fallback_without_shared_memory_matches_off(caplog):
    plan = _plan(3, steps=10)
    off = _run(plan, on=False, serve=False)
    with caplog.at_level(logging.INFO, logger=mlp_sync_pyints.__name__):
        on = _run(plan, on=True, serve=False)
    _assert_same(off, on)
    lines = [
        r.getMessage()
        for r in caplog.records
        if "site=mlp_sync_pyints" in r.getMessage()
    ]
    assert lines == ["[dsv41] site=mlp_sync_pyints used=False why=shm_ineligible"]


def test_engagement_line_once(caplog):
    with caplog.at_level(logging.INFO, logger=mlp_sync_pyints.__name__):
        _run(_plan(4, steps=6), on=True)
    lines = [
        r.getMessage()
        for r in caplog.records
        if "site=mlp_sync_pyints" in r.getMessage()
    ]
    assert lines == ["[dsv41] site=mlp_sync_pyints used=True why=shm_rows"]


def _info(**kw):
    fields = dict(
        num_dp_ranks=DP,
        tp_size=1,
        cp_size=1,
        num_tokens=1,
        num_tokens_for_logprob=1,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=False,
        is_extend_in_batch=False,
        local_can_run_tbo=False,
        local_forward_mode=ForwardMode.DECODE.value,
    )
    fields.update(kw)
    return dp_attn.MLPSyncBatchInfo(**fields)


@pytest.mark.parametrize(
    "why, kw",
    [
        ("world_all_reduce", dict(use_all_reduce=True)),
        ("device_group", dict(device=torch.device("meta"))),
        ("attn_tp", dict(info=dict(tp_size=2))),
        ("attn_cp", dict(info=dict(cp_size=2))),
        ("no_shm_transport", dict(shm=False)),
    ],
)
def test_unsupported_gathers_run_the_original(caplog, why, kw):
    calls = []

    def original(info, device, group, use_all_reduce=False):
        calls.append((device, group, use_all_reduce))

    info = _info(**kw.get("info", {}))
    device = kw.get("device", "cpu")
    with (
        tpu_envs.SGLANG_TPU_DP_SYNC_SHM.override(kw.get("shm", True)),
        caplog.at_level(logging.INFO, logger=mlp_sync_pyints.__name__),
        patch.object(dp_attn, "exchange_sync_rows", side_effect=AssertionError),
    ):
        for _ in range(3):
            mlp_sync_pyints.all_gather(
                original,
                info,
                device,
                _GROUP,
                use_all_reduce=kw.get("use_all_reduce", False),
            )
    assert calls == [(device, _GROUP, kw.get("use_all_reduce", False))] * 3
    lines = [
        r.getMessage()
        for r in caplog.records
        if "site=mlp_sync_pyints" in r.getMessage()
    ]
    assert lines == [f"[dsv41] site=mlp_sync_pyints used=False why={why}"]


class _EchoExchange:
    """A served exchange for one direct caller: every rank sent this row."""

    def __init__(self):
        self.calls = 0

    def exchange_list(self, row):
        self.calls += 1
        return [list(row) for _ in range(DP)]


class _EchoRegistry:
    def __init__(self):
        self.exchange = _EchoExchange()

    def get_rows(self, *, group, width, dtype=torch.int64):
        return self.exchange

    def serves(self, group):
        return True


def _lines(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if "site=mlp_sync_pyints" in r.getMessage()
    ]


@contextlib.contextmanager
def _direct(caplog, *, exchange_hooks=(dp_sync_shm_hook.exchange_sync_rows,)):
    """One caller of the hook: the served exchange chain over an echo exchange."""
    registry = _EchoRegistry()
    stock = Mock(side_effect=AssertionError("list row reached the stock exchange"))
    chain = stock
    for hook in exchange_hooks:
        chain = _wrap_fn(chain, hook, HookType.AROUND)
    parallel = SimpleNamespace(
        tp_group=SimpleNamespace(active_ranks_cpu=torch.ones(DP, dtype=torch.int64))
    )
    with (
        tpu_envs.SGLANG_TPU_DP_SYNC_SHM.override(True),
        caplog.at_level(logging.INFO, logger=mlp_sync_pyints.__name__),
        patch.object(dp_attn, "exchange_sync_rows", chain),
        patch.object(dp_sync_shm_hook, "_REGISTRY", registry),
        patch.object(dp_attn, "get_parallel", lambda: parallel),
    ):
        yield registry.exchange


def _original_calls():
    calls = []

    def original(info, device, group, use_all_reduce=False):
        calls.append(info.local_forward_mode)

    return original, calls


def test_unknown_row_column_falls_back(caplog):
    """A hook that changes the tensor rows (here: one more column) keeps the
    stock path for the process."""
    original, calls = _original_calls()
    widen = _wrap_fn(
        dp_attn.MLPSyncBatchInfo._get_local_tensor,
        lambda result, *a, **k: torch.cat([result, result.new_tensor([5])]),
        HookType.AFTER,
    )
    with (
        _direct(caplog) as ex,
        patch.object(dp_attn.MLPSyncBatchInfo, "_get_local_tensor", widen),
    ):
        for _ in range(2):
            mlp_sync_pyints.all_gather(original, _info(), "cpu", _GROUP)
    assert len(calls) == 2 and ex.calls == 0
    assert _lines(caplog) == [
        "[dsv41] site=mlp_sync_pyints used=False why=row_mismatch"
    ]


def test_non_int64_tensor_rows_fall_back(caplog):
    original, calls = _original_calls()
    narrow = _wrap_fn(
        dp_attn.MLPSyncBatchInfo._get_local_tensor,
        lambda result, *a, **k: result.to(torch.int32),
        HookType.AFTER,
    )
    with (
        _direct(caplog) as ex,
        patch.object(dp_attn.MLPSyncBatchInfo, "_get_local_tensor", narrow),
    ):
        mlp_sync_pyints.all_gather(original, _info(), "cpu", _GROUP)
    assert len(calls) == 1 and ex.calls == 0
    assert _lines(caplog) == [
        "[dsv41] site=mlp_sync_pyints used=False why=row_mismatch"
    ]


def test_rows_recheck_on_a_new_row_kind_and_periodically(caplog):
    """A tensor-row difference that only an extend row shows is caught at the
    first extend gather, not hidden by the decode gathers checked before it."""
    original, calls = _original_calls()
    built = []

    def odd_extend(result, info, *a, **k):
        built.append(1)
        if info.is_extend_in_batch:
            result = result.clone()
            result[0] += 1
        return result

    hooked = _wrap_fn(
        dp_attn.MLPSyncBatchInfo._get_local_tensor, odd_extend, HookType.AFTER
    )
    decode = _info()
    extend = _info(is_extend_in_batch=True, local_forward_mode=ForwardMode.EXTEND.value)
    with (
        _direct(caplog) as ex,
        patch.object(dp_attn.MLPSyncBatchInfo, "_get_local_tensor", hooked),
        patch.object(mlp_sync_pyints, "_CHECK_EVERY", 4),
    ):
        for _ in range(9):
            mlp_sync_pyints.all_gather(original, decode, "cpu", _GROUP)
        # First decode gather, then every 4th call (4, 8): 3 checks.
        assert len(built) == 3 and ex.calls == 9 and calls == []
        mlp_sync_pyints.all_gather(original, extend, "cpu", _GROUP)
        mlp_sync_pyints.all_gather(original, decode, "cpu", _GROUP)
    assert calls == [ForwardMode.EXTEND.value, ForwardMode.DECODE.value]
    assert ex.calls == 9
    assert _lines(caplog) == [
        "[dsv41] site=mlp_sync_pyints used=True why=shm_rows",
        "[dsv41] site=mlp_sync_pyints used=False why=row_mismatch",
    ]


def test_unknown_all_gather_hook_keeps_the_original(caplog):
    """This hook skips the original, so another hook inside it on all_gather
    would be skipped: keep the stock path."""
    original, calls = _original_calls()
    seen = []
    inner = _wrap_fn(original, lambda result, *a, **k: seen.append(1), HookType.AFTER)
    with _direct(caplog) as ex:
        mlp_sync_pyints.all_gather(inner, _info(), "cpu", _GROUP)
    assert len(calls) == 1 and seen == [1] and ex.calls == 0
    assert _lines(caplog) == [
        "[dsv41] site=mlp_sync_pyints used=False why=unknown_all_gather_hook"
    ]


def test_decoder_rows_hook_inside_is_replicated(caplog):
    original, calls = _original_calls()
    inner = _wrap_fn(
        original, decoder_replay_sync.gathered_decoder_rows, HookType.AFTER
    )
    info = _info()
    with _direct(caplog) as ex:
        mlp_sync_pyints.all_gather(inner, info, "cpu", _GROUP)
    assert calls == [] and ex.calls == 1
    assert info.global_decoder_rows is None  # no pending column: as the hook sets


@pytest.mark.parametrize(
    "why, hooks",
    [
        ("no_shm_hook", ()),
        (
            "unknown_exchange_hook",
            (
                dp_sync_shm_hook.exchange_sync_rows,
                lambda original, *a, **k: original(*a, **k),
            ),
        ),
    ],
)
def test_exchange_chain_must_take_list_rows(caplog, why, hooks):
    original, calls = _original_calls()
    with _direct(caplog, exchange_hooks=hooks) as ex:
        mlp_sync_pyints.all_gather(original, _info(), "cpu", _GROUP)
    assert len(calls) == 1 and ex.calls == 0
    lines = _lines(caplog)
    assert lines[-1] == f"[dsv41] site=mlp_sync_pyints used=False why={why}"
    if why == "unknown_exchange_hook":  # the unknown wrapper is named once
        assert lines[:-1] == [
            f"[dsv41] site=mlp_sync_pyints unknown_exchange_hooks={__name__}.<lambda>"
        ]
    else:
        assert lines[:-1] == []


def _served_cycle_spans_exchange_hooks():
    """The AROUND hooks cycle_spans registers on dp_attn.exchange_sync_rows at
    CYCLE_SPANS=3 with the glue stamps on, read from its own hook specs in a fresh
    interpreter (its glue fields are fixed at import), returned as this process's
    module functions of the same names."""
    import json
    import subprocess
    import sys

    cycle_spans = pytest.importorskip("sglang_tpu.hooks.cycle_spans")
    code = (
        "import json\n"
        "from unittest.mock import patch\n"
        "from sglang_tpu.hooks import cycle_spans as cs\n"
        "assert cs.GLUE_ON\n"
        "t = 'sglang.srt.managers.scheduler_components.dp_attn.exchange_sync_rows'\n"
        "with patch.object(cs, '_install_gc_callback', lambda: None):\n"
        "    specs = cs.hook_specs()\n"
        "print(json.dumps([(h.__module__, h.__qualname__) for x, h, k in specs"
        " if x == t and k.name == 'AROUND']))\n"
    )
    env = dict(
        os.environ,
        SGLANG_TPU_DSV41_CYCLE_SPANS="3",
        SGLANG_TPU_DSV41_CYCLE_SPANS_GLUE="1",
    )
    out = (
        subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    hooks = []
    for module, qualname in json.loads(out):
        assert module == cycle_spans.__name__, module
        hooks.append(getattr(cycle_spans, qualname))
    return hooks


def test_cycle_spans_timers_pass_list_rows_through_when_active():
    """Active (scheduler-thread) timers: one call of the original with the same
    arguments, and its result returned as is."""
    cycle_spans = pytest.importorskip("sglang_tpu.hooks.cycle_spans")
    state = SimpleNamespace(
        thread_id=1,
        cur=[0] * len(cycle_spans.FIELDS),
        t_window_perf=0,
        _disable=Mock(side_effect=AssertionError("timer disabled itself")),
    )
    gap = dict(cycle_spans._GAP, ge_row=None, in_gather=0)
    for hook in _served_cycle_spans_exchange_hooks():
        row, result, calls = [1, 2, 3], [[1, 2, 3]] * DP, []

        def original(*args, **kwargs):
            calls.append((args, kwargs))
            return result

        with (
            patch.object(cycle_spans, "_STATE", state),
            patch.object(cycle_spans, "_get_ident", lambda: 1),
            patch.dict(cycle_spans._GAP, gap),
        ):
            got = hook(original, None, row, group=_GROUP)
        assert got is result and len(calls) == 1
        assert calls[0][0][1] is row and calls[0][1] == {"group": _GROUP}


def test_served_cycle_spans_exchange_hooks_are_named_and_keep_the_stock_path(caplog):
    """CYCLE_SPANS-instrumented runs wrap exchange_sync_rows in cycle_spans' timers:
    the hook keeps the stock path and logs the hooks it does not know by name."""
    timers = _served_cycle_spans_exchange_hooks()
    names = sorted(f"{h.__module__}.{h.__qualname__}" for h in timers)
    original, calls = _original_calls()
    hooks = (dp_sync_shm_hook.exchange_sync_rows, *timers)
    with _direct(caplog, exchange_hooks=hooks) as ex:
        mlp_sync_pyints.all_gather(original, _info(), "cpu", _GROUP)
        assert len(calls) == 1 and ex.calls == 0
    lines = _lines(caplog)
    assert "[dsv41] site=mlp_sync_pyints used=False why=unknown_exchange_hook" in lines
    unknown = [ln for ln in lines if "unknown_exchange_hooks=" in ln]
    assert len(unknown) == 1
    assert sorted(unknown[0].split("unknown_exchange_hooks=", 1)[1].split(",")) == names


def test_cpu_device_object_engages(caplog):
    original, calls = _original_calls()
    with _direct(caplog) as ex:
        info = _info()
        with patch.object(
            dp_attn,
            "get_parallel",
            lambda: SimpleNamespace(
                tp_group=SimpleNamespace(active_ranks=torch.ones(DP, dtype=torch.int64))
            ),
        ):
            mlp_sync_pyints.all_gather(original, info, torch.device("cpu"), _GROUP)
    assert calls == [] and ex.calls == 1


def test_reused_group_id_is_not_aliased(caplog):
    """The per-group decisions compare the group object, not just its id."""
    original, calls = _original_calls()
    other = object()
    mlp_sync_pyints._ineligible_groups[id(_GROUP)] = other
    with _direct(caplog) as ex:
        mlp_sync_pyints.all_gather(original, _info(), "cpu", _GROUP)
    assert calls == [] and ex.calls == 1


@pytest.mark.parametrize("decoder_hooks", [True, False])
def test_fourteen_column_rows_match_off(decoder_hooks):
    """No decoder-replay backend (no 15th column), with decoder_replay_sync's hooks
    installed (global_decoder_rows None) or not (unset)."""
    plan = _plan(5, steps=15)
    kw = dict(decoder_replay=False, decoder_hooks=decoder_hooks)
    off = _run(plan, on=False, **kw)
    on = _run(plan, on=True, **kw)
    _assert_same(off, on)
    assert on[0]["steps"] == {(14, torch.int64): len(on[0]["exchanges"])}
    want = ("NoneType", None) if decoder_hooks else ("str", "unset")
    assert all(i["global_decoder_rows"] == want for i in on[0]["infos"])


def test_ranks_falling_back_while_peers_stay_on_lists_match_off():
    """Odd ranks run the stock tensor path, even ranks the list rows, on the same
    exchanges: the gathered results are those of every rank on the stock path
    (a rank that latches a fallback mid-run is this case)."""

    def per_rank(original, info, *args, **kwargs):
        if _tl.rank % 2:
            return original(info, *args, **kwargs)
        return mlp_sync_pyints.all_gather(original, info, *args, **kwargs)

    plan = _plan(6, steps=20)
    off = _run(plan, on=False)
    mixed = _run(plan, on=per_rank)
    _assert_same(off, mixed)
    assert all(
        mixed[r]["kinds"] == {"list" if r % 2 == 0 else "tensor"} for r in range(DP)
    )


def test_exchange_list_rejected_row_keeps_the_step():
    seq, rows = np.zeros((2, DP), np.int64), np.zeros((2, DP, 15), np.int64)
    ex = _row_exchange(0, seq, rows, 15)
    with pytest.raises(OverflowError):
        ex.exchange_list([1 << 70] + [0] * 14)
    assert ex._step == 0 and not seq.any()


def test_registration_is_gated_and_target_resolves():
    import importlib

    with tpu_envs.SGLANG_TPU_DSV41_MLP_SYNC_PYINTS.override(False):
        assert mlp_sync_pyints.hook_specs() == []
    with tpu_envs.SGLANG_TPU_DSV41_MLP_SYNC_PYINTS.override(True):
        specs = mlp_sync_pyints.hook_specs()
    assert len(specs) == 1
    target, hook, kind = specs[0]
    assert kind == HookType.AROUND and hook is mlp_sync_pyints.all_gather
    module, cls, attr = target.rsplit(".", 2)
    assert callable(getattr(getattr(importlib.import_module(module), cls), attr))


def _outer_exchange_wrapper(original, *args, **kwargs):
    return original(*args, **kwargs)


def test_chain_walk_reads_every_registry_wrapper():
    """Including the innermost wrapper over a base without __wrapped__ (or one
    whose __wrapped__ is None, as functools.wraps leaves on a None original)."""
    hook = dp_sync_shm_hook.exchange_sync_rows
    for base in (lambda *a: None, None):
        chain = _wrap_fn(
            _wrap_fn(base, hook, HookType.AROUND),
            _outer_exchange_wrapper,
            HookType.AROUND,
        )
        assert mlp_sync_pyints._chain_hooks(chain) == [
            f"{__name__}._outer_exchange_wrapper",
            "sglang_tpu.hooks.dp_sync_shm.exchange_sync_rows",
        ]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
