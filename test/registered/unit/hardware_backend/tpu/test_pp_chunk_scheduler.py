from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import logging
import math
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.managers.schedule_policy import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefResult,
    IncLockRefResult,
)
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.test_utils import published_topology
from sglang_tpu import pp_chunk_scheduler, pp_profile, scheduler_extension
from sglang_tpu.envs import envs
from sglang_tpu.pp_chunk_scheduler import TpuPipelinePrefillAdder, profile_cost_model
from sglang_tpu.pp_chunks import StepCostModel
from sglang_tpu.scheduler_extension import TpuSchedulerExtension


@pytest.fixture(autouse=True)
def pipeline_topology():
    # The scheduler reads its stage count from the published parallel config.
    with published_topology(pp_size=8):
        yield


def cost():
    return StepCostModel(
        [2048, 4096, 8192, 16384],
        {x: 10.0 for x in [2048, 4096, 8192, 16384]},
        0.0,
        11.0,
        2048,
    )


def req(tokens, prefix=0, rid="r"):
    return NS(
        rid=rid,
        origin_input_ids=[0] * tokens,
        output_ids=[],
        prefix_len=prefix,
        num_matched_prefix_tokens=0,
        full_untruncated_fill_ids=[0] * tokens,
        needs_host_load_back=lambda: False,
        extra_key=None,
        cache_salt=None,
        _compute_max_prefix_len=lambda length: max(length - 1, 0),
    )


class Cache:
    """Radix cache stand-in: every prompt hits ``matched`` device tokens and
    ``host`` host tokens; records each match's key limit."""

    def __init__(self, matched=0, host=0, tail=0):
        self.matched, self.host, self.tail = matched, host, tail
        self.limits = []

    def window_reprefill_tail_tokens(self, req):
        return self.tail

    def match_prefix(self, params):
        self.limits.append(params.key.limit)
        return NS(device_prefix_len=self.matched, host_hit_length=self.host)


def adder(model=None):
    obj = TpuPipelinePrefillAdder.__new__(TpuPipelinePrefillAdder)
    obj.cost = model or cost()
    obj.step_limit = 16384
    obj.step_tokens = obj.step_pairs = obj.step_squares = obj.step_schedule = 0
    obj.rem_chunk_tokens = 16384
    obj.page_size = 128
    obj.can_run_list = []
    obj.new_chunked_req = None
    obj.budget_state = lambda: (
        AddReqResult.CONTINUE if obj.rem_chunk_tokens > 0 else AddReqResult.OTHER
    )
    return obj


def scheduler(
    waiting,
    chunked=None,
    mbs=(),
    last_mbs=(),
    matched=0,
    host=0,
    tail=0,
    spread=1.0,
    chunk_cap=16384,
):
    """The scheduler and extension state pending_step_limit reads."""
    # Spread 1 (one step per stage), not the shipped default 2, unless a test passes it.
    return NS(
        chunk_cost=cost(),
        chunk_spread=spread,
        chunked_prefill_size=chunk_cap,
        waiting_queue=waiting,
        chunked_req=chunked,
        mbs=list(mbs),
        last_mbs=list(last_mbs),
        tree_cache=Cache(matched, host, tail),
        cached_prefix={},
    )


def pending_step_limit(sched):
    return pp_chunk_scheduler.pending_step_limit(
        cost=sched.chunk_cost,
        spread=sched.chunk_spread,
        chunked_prefill_size=sched.chunked_prefill_size,
        cached_prefix=sched.cached_prefix,
        waiting_queue=sched.waiting_queue,
        chunked_req=sched.chunked_req,
        mbs=sched.mbs,
        last_mbs=sched.last_mbs,
        tree_cache=sched.tree_cache,
    )


def batch(tokens, mode=ForwardMode.EXTEND, decoding_reqs=None):
    return NS(extend_num_tokens=tokens, forward_mode=mode, decoding_reqs=decoding_reqs)


def test_pending_work_splits_lone_prompt_and_preserves_busy_steps():
    sched = scheduler([req(32768)])
    assert pending_step_limit(sched) == 4096
    sched.waiting_queue = [req(32768, rid=str(i)) for i in range(8)]
    assert pending_step_limit(sched) == 16384


def test_spread_splits_light_load_over_more_steps():
    assert pending_step_limit(scheduler([req(32768)], spread=2.0)) == 2048
    # 8 stages x 16K top bucket = 128K; just below it the share is halved.
    below = [req(16384, rid=str(i)) for i in range(7)] + [req(16000, rid="7")]
    assert pending_step_limit(scheduler(below)) == 16384
    assert pending_step_limit(scheduler(below, spread=2.0)) == 8192
    assert pending_step_limit(scheduler(below, spread=1.5)) == 12288


def test_spread_one_keeps_one_step_per_stage():
    def one_step_per_stage(pending):
        share = -(-pending // 8)
        return min(16384, max(2048, -(-share // 2048) * 2048))

    for pending in [*range(0, 140000, 997), 131071, 131072, 131073]:
        sched = scheduler([req(pending)] if pending else [])
        assert pending_step_limit(sched) == one_step_per_stage(pending), pending


def test_spread_counts_chunks_in_flight_below_a_full_step_per_stage():
    in_flight = [batch(16384) for _ in range(4)]
    sched = scheduler([req(32768)], mbs=in_flight, last_mbs=[None] * 4, spread=2.0)
    assert pending_step_limit(sched) == 6144


def test_spread_keeps_the_largest_step_from_one_full_step_per_stage():
    """A pipeline with a full step of work per stage must keep its largest
    step whatever the spread, or saturated throughput drops."""
    at = [req(16384, rid=str(i)) for i in range(8)]
    deep = [req(32768, rid=str(i)) for i in range(16)]
    for spread in (1.0, 2.0, 4.0):
        assert pending_step_limit(scheduler(at, spread=spread)) == 16384
        assert pending_step_limit(scheduler(deep, spread=spread)) == 16384
    in_flight = [batch(16384) for _ in range(4)]
    sched = scheduler([req(65536)], mbs=in_flight, last_mbs=[None] * 4, spread=2.0)
    assert pending_step_limit(sched) == 16384


def test_full_step_is_the_admission_cap_not_a_padding_bucket():
    """A compile bucket above --chunked-prefill-size only pads; a full step of
    real work per stage must still keep the largest step under the spread."""
    at_cap = [req(12288, rid=str(i)) for i in range(8)]
    assert pending_step_limit(scheduler(at_cap, spread=2.0, chunk_cap=12288)) == 16384
    below = at_cap[:7] + [req(12000, rid="7")]
    assert pending_step_limit(scheduler(below, spread=2.0, chunk_cap=12288)) == 6144


def test_cached_prefix_of_a_waiting_request_is_not_pending_work():
    """A waiting request's cached prefix is not pending work;
    a 64K-cached + 4K prompt still splits one chunk per stage."""
    assert pending_step_limit(scheduler([req(65536)], matched=61440)) == 2048
    assert pending_step_limit(scheduler([req(65536)], matched=0)) == 8192


def test_pending_match_counts_the_cache_as_admission_does():
    """The estimate uses admission's match: a host-cache hit is cached work,
    and the SWA re-prefill tail limits the match."""
    sched = scheduler([req(65536)], matched=32768, host=28672, tail=4096)
    assert pending_step_limit(sched) == 2048
    assert sched.tree_cache.limits == [65536 - 4096]


def test_waiting_request_matches_are_capped_per_step():
    """Short questions behind a long cached prefix add little pending work
    each, so matching every queued request would walk the prefix hundreds of
    times per step; past the cap they count at full length."""
    waiting = [req(65536 + 256, rid=str(i)) for i in range(600)]
    sched = scheduler(waiting, matched=65536)
    assert pending_step_limit(sched) == 16384
    assert len(sched.tree_cache.limits) == WAITING_QUEUE_PREFIX_MATCH_MAX


def test_a_waiting_request_is_matched_once():
    """A match walks the whole cached prefix, so a waiting request keeps its
    first match on later steps; the entry goes when it leaves the queue."""
    sched = scheduler([req(65536 + 256)], matched=65536)
    assert pending_step_limit(sched) == 2048
    assert pending_step_limit(sched) == 2048
    assert len(sched.tree_cache.limits) == 1
    sched.waiting_queue = []
    pending_step_limit(sched)
    assert sched.cached_prefix == {}


def test_policy_match_counts_host_hits_without_rematching():
    """A request the policy matched counts its host hits as cached without a
    second match; a partial request counts the chunks computed past that match."""
    waiting = req(65536, prefix=32768)
    waiting.num_matched_prefix_tokens = 61440
    sched = scheduler([waiting])
    assert pending_step_limit(sched) == 2048
    assert sched.tree_cache.limits == []
    partial = req(32768, prefix=24576)
    partial.num_matched_prefix_tokens = 4096
    assert pending_step_limit(scheduler([], chunked=partial)) == 2048


def test_pending_continuation_counts_only_unscheduled_tokens_once():
    request = req(32768, 24576)
    assert pending_step_limit(scheduler([request], chunked=request)) == 2048


def test_chunks_in_flight_grow_the_next_chunk():
    request = req(16384)
    assert pending_step_limit(scheduler([request])) == 2048
    flying = [batch(4096) for _ in range(7)]
    sched = scheduler([request], mbs=flying + [None], last_mbs=[None] * 8)
    assert pending_step_limit(sched) == 6144
    sched = scheduler([request], mbs=[batch(16384)] * 7 + [None], last_mbs=[None] * 8)
    assert pending_step_limit(sched) == 16384


def test_processed_and_empty_slots_are_not_in_flight():
    request = req(16384)
    processed, flying = batch(16384), batch(16384)
    decode = batch(None, mode=ForwardMode.DECODE)
    sched = scheduler(
        [request],
        mbs=[processed, flying, None, decode],
        last_mbs=[processed, None, None, None],
    )
    assert pending_step_limit(sched) == 4096


def test_decode_rows_are_not_pending_prefill():
    """A decode batch keeps the token count of the prefill it was built from,
    and a mixed batch counts its decode rows; neither is prefill still in
    flight, so it must not grow the next chunk."""
    request = req(16384)
    stale = batch(16384, mode=ForwardMode.DECODE)
    mixed = batch(4096 + 64, mode=ForwardMode.MIXED, decoding_reqs=[None] * 64)
    sched = scheduler([request], mbs=[stale] * 7 + [mixed], last_mbs=[None] * 8)
    assert pending_step_limit(sched) == 4096


def test_finished_request_leaves_budget_for_next_request(monkeypatch):
    def admit(self, *, req, **_):
        tokens = len(req.full_untruncated_fill_ids)
        assert tokens <= self.rem_chunk_tokens
        req.extend_end, req.extend_len = req.prefix_len + tokens, tokens
        self.can_run_list.append(req)
        self.rem_chunk_tokens -= tokens
        return self.budget_state()

    monkeypatch.setattr(PrefillAdder, "add_one_req", admit)
    obj = adder()
    assert obj.add_one_req(req(4096), False, None) == AddReqResult.CONTINUE
    assert obj.rem_chunk_tokens == 12288
    assert obj.add_one_req(req(4096, rid="r2"), False, None) == AddReqResult.CONTINUE
    assert obj.step_tokens == 8192
    assert obj.rem_chunk_tokens == 8192


def test_rejected_request_does_not_charge_time_or_tokens(monkeypatch):
    monkeypatch.setattr(
        PrefillAdder, "add_one_req", lambda *args, **kwargs: AddReqResult.NO_TOKEN
    )
    obj = adder()
    assert obj.add_one_req(req(4096), False, None) == AddReqResult.NO_TOKEN
    assert obj.step_tokens == 0
    assert obj.rem_chunk_tokens == 16384


def test_minimum_progress_never_bypasses_schedule_capacity():
    model = cost()
    model.schedule = (1, 256, 256)
    obj = adder(model)
    with pytest.raises(ValueError, match="minimum pipeline chunk"):
        obj.add_chunked_req(req(32768, 16384))


def test_continuation_beside_decode_rows_still_progresses(monkeypatch):
    """Mixed decode rows can leave a fixed-target step a cap under one KV page;
    a continuation alone in the step must still be admitted at least a granule."""
    admitted = []

    def admit(self, request):
        admitted.append(self.rem_chunk_tokens)

    monkeypatch.setattr(PrefillAdder, "add_chunked_req", admit)
    model = cost()
    model.floor_counts_step = True
    model.attn_ms_per_token_pair = 1.0
    obj = adder(model)
    obj.step_tokens = model.buckets[-1] // 4 - 1
    request = req(32768, prefix=16384)
    assert 0 < model.chunk(16384, 16384, obj.step_tokens, 0.0, 0.0) < obj.page_size
    assert obj.add_chunked_req(request) is None
    assert admitted == [model.granularity]


def test_decode_rows_holding_schedule_capacity_defer_a_continuation(monkeypatch):
    """Mixed decode rows that hold the attention schedule's capacity defer a
    continuation to a later step instead of failing the minimum-chunk check."""
    monkeypatch.setattr(PrefillAdder, "add_chunked_req", lambda self, request: None)
    model = cost()
    model.schedule = (1024, 256, 256)
    obj = adder(model)
    obj.step_tokens = 100
    obj.step_schedule = model.schedule[0]
    request = req(32768, prefix=16384)
    assert obj.add_chunked_req(request) is request
    assert obj.rem_chunk_tokens == 16384


def test_host_prefix_is_included_before_chunk_is_sized():
    obj = adder()
    request = req(32768)
    request.host_hit_length = 16384
    request.needs_host_load_back = lambda: True
    seen = []
    obj.cost.chunk = lambda *args: seen.append(args[:2]) or 2048
    with obj._request_budget(request):
        pass
    assert seen == [(16384, 16384)]


def test_new_partial_request_stops_admission(monkeypatch):
    def admit(self, *, req, **_):
        req.extend_end = req.prefix_len + self.rem_chunk_tokens
        req.extend_len = self.rem_chunk_tokens
        self.can_run_list.append(req)
        self.new_chunked_req = req
        self.rem_chunk_tokens = 0
        return AddReqResult.OTHER

    monkeypatch.setattr(PrefillAdder, "add_one_req", admit)
    obj = adder()
    obj.step_limit = 2048
    assert obj.add_one_req(req(32768), False, None) == AddReqResult.OTHER
    assert obj.rem_chunk_tokens == 14336
    assert obj.new_chunked_req is not None


def test_existing_partial_request_cannot_be_replaced(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("A second partial request was admitted")

    monkeypatch.setattr(PrefillAdder, "add_one_req", unexpected)
    obj = adder()
    obj.step_limit = 2048
    assert obj.add_one_req(req(32768), True, None) == AddReqResult.OTHER
    assert not obj.can_run_list
    assert obj.step_tokens == 0


@pytest.mark.parametrize("tokens", [5, 129, 4095])
@pytest.mark.parametrize("has_chunked_req", [False, True])
def test_real_admission_finishes_unaligned_prompt(tokens, has_chunked_req):
    cache = MagicMock()
    cache.disable = False
    cache.supports_mamba.return_value = False
    cache.supports_prefix_sharing.return_value = False
    cache.evictable_size.return_value = 0
    cache.full_evictable_size.return_value = 0
    cache.inc_lock_ref.return_value = IncLockRefResult()
    cache.dec_lock_ref.return_value = DecLockRefResult()
    cache.buffer_pipeline = None
    cache.window_checkpoint_interval.return_value = 0
    allocator = MagicMock()
    allocator.page_size = 128
    allocator.available_size.return_value = 65536
    allocator.full_available_size.return_value = 65536
    allocator.swa_req_ring = False
    allocator.sub_pool_roles.return_value = ("kv", (), None)
    allocator.window_pool_names.return_value = ()
    allocator.request_allocators = ()
    allocator.mamba_allocator = None
    allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
        PrefillBudget(allocator, tree_cache, **kwargs)
    )
    obj = TpuPipelinePrefillAdder(
        page_size=128,
        tree_cache=cache,
        token_to_kv_pool_allocator=allocator,
        running_batch=None,
        new_token_ratio=1.0,
        rem_input_tokens=16384,
        rem_chunk_tokens=16384,
        cost=cost(),
        step_limit=16384,
    )
    request = MagicMock(spec=Req)
    request.kv = ReqKvInfo()
    request.rid = "r"
    request.cache_request_handle = CacheRequestHandle(request.rid, 0)
    request.origin_input_ids = [0] * tokens
    request.output_ids = []
    request.prefix_len = 0
    request.extend_end = None
    # Req.extend_len is a property the spec'd mock does not derive.
    type(request).extend_len = property(lambda r: r.extend_end - r.prefix_len)
    request.full_untruncated_fill_ids = [0] * tokens
    request.sampling_params = NS(ignore_eos=False, max_new_tokens=16)
    request.retracted_stain = False
    request.host_hit_length = request.mamba_host_hit_length = 0
    request.storage_hit_length = request.host_loaded_length = 0
    request.storage_hit_start = 0
    request.host_hit_is_storage = False
    request.materialized_host_hit_len.return_value = 0
    request.fulfilled_storage_hit_len.return_value = 0
    request.needs_host_load_back.return_value = False
    request.last_node = None
    # Called the way the scheduler calls every prefill adder.
    assert (
        obj.add_one_req(
            request,
            has_chunked_req=has_chunked_req,
            truncation_align_size=None,
            chunk_tokens_cap=None,
        )
        == AddReqResult.CONTINUE
    )
    assert obj.can_run_list == [request]
    assert obj.new_chunked_req is None
    assert request.extend_len == tokens
    assert obj.step_tokens == tokens
    assert obj.rem_chunk_tokens == 16384 - obj.ceil_paged_tokens(tokens)


def test_page_reservation_cannot_overrun_remaining_budget(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("A second partial request was admitted")

    monkeypatch.setattr(PrefillAdder, "add_one_req", unexpected)
    obj = adder()
    obj.rem_chunk_tokens = 129
    assert obj.add_one_req(req(129), True, None) == AddReqResult.OTHER
    assert obj.rem_chunk_tokens == 129
    assert obj.step_tokens == 0


def test_continuation_does_not_count_loaded_host_prefix_twice(monkeypatch):
    monkeypatch.setattr(PrefillAdder, "add_chunked_req", lambda self, request: request)
    obj = adder()
    request = req(32768, prefix=18432)
    request.host_hit_length = 16384
    request.needs_host_load_back = lambda: True
    seen = []
    obj.cost.chunk = lambda *args: seen.append(args[:2]) or 2048
    assert obj.add_chunked_req(request) is request
    assert seen == [(18432, 14336)]
    assert obj.rem_chunk_tokens == 16384


def test_profile_requires_resolved_compiler_setting(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_PP_DYNAMIC_CHUNKS", "1")
    monkeypatch.delenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", raising=False)
    with get_context().override_server_args(
        device="tpu",
        pp_size=8,
        disaggregation_mode="null",
        chunked_prefill_size=16384,
        enable_torch_compile=True,
    ) as raw:
        profile = dict(
            runner=NS(server_args=raw),
            page_size=256,
            chunked_prefill_size=4096,
            world_group=NS(world_size=2, cpu_group=(0, 1)),
        )
        monkeypatch.setattr(
            torch.distributed,
            "all_gather_object",
            lambda out, obj, group: out.__setitem__(slice(None), [obj] * len(out)),
        )
        assert not raw.enable_torch_compile
        get_context().override("test.no_compile", enable_torch_compile=False)
        with pytest.raises(ValueError, match="require --enable-torch-compile"):
            profile_cost_model(**profile)


def test_a_malformed_step_target_fails_startup(monkeypatch):
    """The env parser falls back to the default on a non-numeric value, which
    would silently keep the profiled target."""
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, group: out.__setitem__(slice(None), [obj] * len(out)),
    )
    group = NS(world_size=2, cpu_group=None)
    for raw, message in (("100ms", "not a valid float"), ("0", "not a positive")):
        monkeypatch.setenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", raw)
        with pytest.raises(ValueError, match=message):
            pp_chunk_scheduler._check_target_views(
                pp_chunk_scheduler._target_views(world_group=group)
            )
    # The env API's explicit unset and an empty value are not malformed.
    with envs.SGLANG_TPU_PP_CHUNK_TARGET_MS.override(None):
        assert (
            pp_chunk_scheduler._check_target_views(
                pp_chunk_scheduler._target_views(world_group=group)
            )
            is None
        )
    for raw in ("", "  "):
        monkeypatch.setenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", raw)
        assert (
            pp_chunk_scheduler._check_target_views(
                pp_chunk_scheduler._target_views(world_group=group)
            )
            is None
        )


def _profile_ms(rank, tokens, prefix):
    # Ranks 0, 1 form stage 0 and ranks 2, 3 stage 1; odd ranks time slower.
    return (1 + rank % 2) * (tokens / 100 + tokens * prefix * 1e-6)


def _install_profiled_models(
    monkeypatch, *, ms, spread=1.0, slack=0.1, target_views=None, profiles=True
):
    """Run profile_cost_model once per rank of a PP2 x TP2 world
    whose gathers return every rank's precomputed report and step-target view;
    with ``profiles=False`` any profiled forward fails the test."""
    points = [(2048, 0), (2048, 2048), (4096, 0), (4096, 4096)]
    env = {rank: (True, slack, spread) for rank in range(4)}
    reports = [
        (rank // 2, [(t, p, ms(rank, t, p)) for t, p in points], None)
        for rank in range(4)
    ]
    if target_views is None:
        monkeypatch.delenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", raising=False)
        target_views = [(None, None)] * 4
    current = {"rank": 0}

    def all_gather_object(out, obj, group):
        # Each rank sends its step-target view, then its env, then its own stage
        # and the times it measured.
        if isinstance(obj[0], bool):
            out[:] = [env[rank] for rank in group]
        elif len(obj) == 3:
            assert obj == reports[current["rank"]]
            out[:] = reports
        else:
            assert obj == target_views[current["rank"]]
            out[:] = target_views

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(pp_chunk_scheduler, "pipeline_prefill_is_chunked", lambda: True)
    monkeypatch.setattr(
        pp_chunk_scheduler, "get_exec", lambda: NS(graph=NS(enable_torch_compile=True))
    )
    monkeypatch.setattr(
        pp_chunk_scheduler, "attention_schedule_capacity", lambda runner, policy: None
    )
    monkeypatch.setattr(pp_chunk_scheduler, "profile_points", lambda *args: points)
    monkeypatch.setattr(
        pp_profile, "profile_cache", lambda policy, max_tokens: contextlib.nullcontext()
    )

    def run_one(rank, num_tokens, profile_prefix, **kw):
        assert profiles, "profiled before the step target was agreed"
        return ms(rank, num_tokens, profile_prefix)

    models = []
    for rank in range(4):
        current["rank"] = rank
        policy = NS(
            t_bucketer=NS(buckets=[2048, 4096]),
            _run_one=lambda rank=rank, **kw: run_one(rank, **kw),
        )
        runner = NS(compile_policy=policy, model_config=NS(context_len=32768))
        profile = dict(
            runner=runner,
            page_size=256,
            chunked_prefill_size=4096,
            world_group=NS(world_size=4, cpu_group=(0, 1, 2, 3)),
        )
        tp_rank = rank % 2
        with get_parallel().override(
            pp_size=2,
            pp_rank=rank // 2,
            tp_size=2,
            tp_rank=tp_rank,
            attn_tp_size=2,
            attn_tp_rank=tp_rank,
            moe_tp_size=2,
            moe_tp_rank=tp_rank,
        ):
            model, agreed_spread = profile_cost_model(**profile)
        models.append(model)
        assert agreed_spread == spread
    return NS(models=models, profile=profile, policy=policy, env=env)


def test_devices_of_a_stage_fit_one_cost_model(monkeypatch):
    """The devices of a multi-device stage must size chunks alike even when
    they time the profile differently; diverging sizes deadlock the stage."""
    models = _install_profiled_models(monkeypatch, ms=_profile_ms).models
    assert all(model == models[0] for model in models)


@pytest.mark.parametrize(
    "knobs, match",
    [
        ((-1.0, 1.0), "SLACK must be finite and nonnegative"),
        ((math.nan, 1.0), "SLACK must be finite and nonnegative"),
        ((math.inf, 1.0), "SLACK must be finite and nonnegative"),
        (("fast", 1.0), 'SLACK="fast" is not a number'),
        ((0.1, 0.5), "SPREAD must be finite and at least 1"),
        ((0.1, math.inf), "SPREAD must be finite and at least 1"),
        ((0.1, math.nan), "SPREAD must be finite and at least 1"),
        ((0.1, "two"), 'SPREAD="two" is not a number'),
        ((0.2, 1.0), "must be the same on every rank"),
        ((0.1, 2.0), "must be the same on every rank"),
    ],
)
def test_one_ranks_bad_chunk_env_fails_every_rank(monkeypatch, knobs, match):
    """One rank's bad, unparsable or differing value fails every rank after the
    gather, instead of leaving the others waiting in it."""
    run = _install_profiled_models(monkeypatch, ms=_profile_ms)
    calls = []
    run.policy._run_one = lambda **kw: calls.append(kw) or 1.0
    run.env[3] = (True, *knobs)
    with pytest.raises(ValueError, match=match):
        profile_cost_model(**run.profile)
    assert not calls


def _mock_profile(runner):
    """profile_cost_model arguments for one rank of a two-rank world."""
    return dict(
        runner=runner,
        page_size=256,
        chunked_prefill_size=4096,
        world_group=NS(world_size=2, cpu_group=(0, 1)),
    )


@pytest.mark.parametrize(
    "raw, expected",
    [(None, None), ("", None), ("None", None), ("3", 3.0), ("two", "two")],
)
def test_chunk_env_reads_unparsable_values_as_text(monkeypatch, raw, expected):
    """get() would warn and use the default for an unparsable value; the env
    check receives the text instead and fails startup on it."""
    if raw is None:
        monkeypatch.delenv("SGLANG_TPU_PP_CHUNK_SPREAD", raising=False)
    else:
        monkeypatch.setenv("SGLANG_TPU_PP_CHUNK_SPREAD", raw)
    field = envs.SGLANG_TPU_PP_CHUNK_SPREAD
    expected = field.default if expected is None else expected
    assert pp_chunk_scheduler._strict_float_env(field) == expected


@pytest.mark.parametrize(
    "name, raw, match",
    [
        ("SGLANG_TPU_PP_CHUNK_SLACK", "fast", 'SLACK="fast" is not a number'),
        ("SGLANG_TPU_PP_CHUNK_SPREAD", "two", 'SPREAD="two" is not a number'),
    ],
)
def test_an_unparsable_chunk_env_fails_startup(monkeypatch, name, raw, match):
    """The env this rank sends through the gather is read strictly, so an
    unparsable slack or spread fails startup instead of running the default;
    the bad rank still enters the gather, so a valid peer is not stranded."""
    sent = []

    def all_gather_object(out, obj, group):
        # This rank's step-target view or env, next to a valid peer's.
        sent.append(obj)
        peer = (True, 0.1, 2.0) if isinstance(obj[0], bool) else (None, None)
        out[:] = [obj, peer]

    monkeypatch.delenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", raising=False)
    monkeypatch.delenv("SGLANG_TPU_PP_CHUNK_SLACK", raising=False)
    monkeypatch.delenv("SGLANG_TPU_PP_CHUNK_SPREAD", raising=False)
    monkeypatch.setenv("SGLANG_TPU_PP_DYNAMIC_CHUNKS", "1")
    monkeypatch.setenv(name, raw)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(pp_chunk_scheduler, "pipeline_prefill_is_chunked", lambda: True)
    runner = MagicMock()
    with pytest.raises(ValueError, match=match):
        profile_cost_model(**_mock_profile(runner))
    assert raw in sent[-1]
    runner.compile_policy._run_one.assert_not_called()


def test_agreed_spread_is_installed(monkeypatch):
    """Every rank installs the spread the ranks agreed on, not the default."""
    _install_profiled_models(monkeypatch, ms=_profile_ms, spread=2.0)


@pytest.mark.parametrize("flags", [(True, False), (False, True)])
def test_dynamic_chunks_mismatch_fails_every_rank_before_profiling(monkeypatch, flags):
    """A rank with dynamic chunks off must not leave its peers waiting in a
    collective; every rank fails at startup instead."""
    sent = []

    def all_gather_object(out, obj, group):
        if len(obj) == 2:
            # The step-target view (unset on every rank) is agreed first.
            out[:] = [obj] * len(out)
            return
        sent.append(obj[0])
        out[:] = [(flag, *obj[1:]) for flag in flags]

    monkeypatch.delenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", raising=False)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(pp_chunk_scheduler, "pipeline_prefill_is_chunked", lambda: True)
    for rank, flag in enumerate(flags):
        monkeypatch.setenv("SGLANG_TPU_PP_DYNAMIC_CHUNKS", str(int(flag)))
        runner = MagicMock()
        with pytest.raises(ValueError, match="DYNAMIC_CHUNKS must be the same"):
            profile_cost_model(**_mock_profile(runner))
        runner.compile_policy._run_one.assert_not_called()
    assert sent == list(flags)


def test_dynamic_chunks_off_on_every_rank_skips_profiling(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_PP_DYNAMIC_CHUNKS", "0")
    monkeypatch.delenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", raising=False)
    gathered = []

    def all_gather_object(out, obj, group):
        gathered.append(obj)
        out[:] = [obj] * len(out)

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(pp_chunk_scheduler, "pipeline_prefill_is_chunked", lambda: True)
    runner = MagicMock()
    assert profile_cost_model(**_mock_profile(runner)) is None
    assert gathered[0] == (None, None)
    assert [env[0] for env in gathered[1:]] == [False]
    runner.compile_policy._run_one.assert_not_called()


def test_a_delayed_device_does_not_inflate_its_stage(monkeypatch):
    """A device of a stage timed slow on the host must not set the stage's
    cost: the devices of a stage run each step together."""

    def even(rank, tokens, prefix):
        return _profile_ms(rank - rank % 2, tokens, prefix)

    models = _install_profiled_models(monkeypatch, ms=_profile_ms).models
    assert models[0] == _install_profiled_models(monkeypatch, ms=even).models[0]


def test_a_slow_stage_still_sets_the_cost(monkeypatch):
    """Both devices of a slow stage time it slow, so that stage bounds the
    shared cost curve."""

    def slow_stage(rank, tokens, prefix):
        return (2 if rank >= 2 else 1) * _profile_ms(0, tokens, prefix)

    def stage_one(rank, tokens, prefix):
        return 2 * _profile_ms(0, tokens, prefix)

    models = _install_profiled_models(monkeypatch, ms=slow_stage).models
    assert models[0] == _install_profiled_models(monkeypatch, ms=stage_one).models[0]


def test_a_step_target_set_on_every_rank_reaches_the_fit(monkeypatch, caplog):
    """The agreed step target reaches every rank's stage-min fit; one below the
    modeled top-bucket step is raised to it with a warning, and a target that
    the ranks disagree on fails before profiling."""
    monkeypatch.setenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", "5000")
    models = _install_profiled_models(
        monkeypatch, ms=_profile_ms, target_views=[(5000.0, None)] * 4
    ).models
    assert all(model.target_ms == 5000.0 for model in models)
    monkeypatch.setenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", "1")
    with caplog.at_level(logging.WARNING, logger=pp_chunk_scheduler.logger.name):
        models = _install_profiled_models(
            monkeypatch, ms=_profile_ms, target_views=[(1.0, None)] * 4
        ).models
    assert all(model == models[0] and model.target_ms > 1.0 for model in models)
    assert "TARGET_MS=1.0 is below the modeled" in caplog.text
    with pytest.raises(ValueError, match="TARGET_MS differs"):
        _install_profiled_models(
            monkeypatch,
            ms=_profile_ms,
            target_views=[(1.0, None), (None, None), (1.0, None), (1.0, None)],
            profiles=False,
        )
    with pytest.raises(ValueError, match="not a positive number of ms"):
        _install_profiled_models(
            monkeypatch,
            ms=_profile_ms,
            target_views=[(1.0, None), (None, "not a positive number of ms")]
            + [(1.0, None)] * 2,
            profiles=False,
        )


@pytest.mark.parametrize(
    "env",
    [
        [(True, -1.0, 2.0)] * 2,
        [(True, 0.1, 2.0), (True, 0.5, 2.0)],
        [(True, "fast", 2.0)] * 2,
    ],
)
def test_a_step_target_accepts_any_slack(env):
    """A fixed step target ignores the slack, so a negative, differing or
    unparsable slack passes and none is returned."""
    target = [(100.0, None)] * 2
    assert pp_chunk_scheduler._check_chunk_env(env, target) == (None, 2.0, 100.0)


def test_a_step_target_ignores_the_slack(monkeypatch):
    """With a target set the spread is still checked and agreed; without one
    the slack is checked and agreed as before."""
    target = [(100.0, None)] * 2
    unset = [(None, None)] * 2
    with pytest.raises(ValueError, match='SPREAD="two" is not a number'):
        pp_chunk_scheduler._check_chunk_env([(True, 0.1, "two")] * 2, target)
    with pytest.raises(
        ValueError, match="^SGLANG_TPU_PP_CHUNK_SPREAD must be the same"
    ):
        pp_chunk_scheduler._check_chunk_env(
            [(True, 0.1, 2.0), (True, 0.1, 1.0)], target
        )
    with pytest.raises(ValueError, match="SPREAD must be finite and at least 1"):
        pp_chunk_scheduler._check_chunk_env([(True, 0.1, 0.5)] * 2, target)
    # Without a target the slack is checked and agreed as before.
    with pytest.raises(ValueError, match="SLACK must be finite and nonnegative"):
        pp_chunk_scheduler._check_chunk_env([(True, -1.0, 2.0)] * 2, unset)
    with pytest.raises(ValueError, match="SLACK and SGLANG_TPU_PP_CHUNK_SPREAD must"):
        pp_chunk_scheduler._check_chunk_env([(True, 0.1, 2.0), (True, 0.5, 2.0)], unset)


def test_a_step_target_with_a_negative_slack_profiles(monkeypatch):
    """End to end: with a target agreed on every rank, a negative slack on
    every rank starts the planner instead of failing."""
    monkeypatch.setenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", "5000")
    run = _install_profiled_models(
        monkeypatch,
        ms=_profile_ms,
        target_views=[(5000.0, None)] * 4,
        slack=-1.0,
    )
    assert all(model.target_ms == 5000.0 for model in run.models)


def test_dynamic_chunks_mismatch_fails_every_rank_with_a_step_target(monkeypatch):
    """A target set on every rank does not change the dynamic-chunks check: a
    rank with dynamic chunks off still fails every rank before profiling."""
    flags = (True, False)

    def all_gather_object(out, obj, group):
        if len(obj) == 2:
            out[:] = [(100.0, None)] * len(out)
            return
        out[:] = [(flag, *obj[1:]) for flag in flags]

    monkeypatch.setenv("SGLANG_TPU_PP_CHUNK_TARGET_MS", "100")
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(pp_chunk_scheduler, "pipeline_prefill_is_chunked", lambda: True)
    for flag in flags:
        monkeypatch.setenv("SGLANG_TPU_PP_DYNAMIC_CHUNKS", str(int(flag)))
        runner = MagicMock()
        with pytest.raises(ValueError, match="DYNAMIC_CHUNKS must be the same"):
            profile_cost_model(**_mock_profile(runner))
        runner.compile_policy._run_one.assert_not_called()


def test_dynamic_chunks_off_leaves_the_step_target_unchecked(monkeypatch):
    """With dynamic chunks off on every rank nothing reads the step target, so a
    malformed or rank-local value, or an unparsable slack or spread, does not
    fail startup; with them on it does."""
    bad = [(None, "not a valid float"), (100.0, None)]
    assert pp_chunk_scheduler._check_chunk_env([(False, 0.1, 2.0)] * 2, bad) is None
    unparsable = [(False, "fast", "two")] * 2
    assert pp_chunk_scheduler._check_chunk_env(unparsable, [(None, None)] * 2) is None
    with pytest.raises(ValueError, match="TARGET_MS: not a valid float"):
        pp_chunk_scheduler._check_chunk_env([(True, 0.1, 2.0)] * 2, bad)
    differing = [(100.0, None), (None, None)]
    assert (
        pp_chunk_scheduler._check_chunk_env([(False, 0.1, 2.0)] * 2, differing) is None
    )
    with pytest.raises(ValueError, match="TARGET_MS differs"):
        pp_chunk_scheduler._check_chunk_env([(True, 0.1, 2.0)] * 2, differing)


def test_extension_profiles_chunk_cost_only_for_pipelines(monkeypatch):
    calls = []

    def profile(**kwargs):
        calls.append(kwargs)
        return cost(), 2.0

    monkeypatch.setattr(pp_chunk_scheduler, "profile_cost_model", profile)
    args = dict(runner="runner", page_size=128, chunked_prefill_size=4096)
    single = TpuSchedulerExtension()
    monkeypatch.setattr(scheduler_extension, "get_parallel", lambda: NS(pp_size=1))
    single.init_chunked_prefill(world_group="world", **args)
    assert single.chunk_cost is None and calls == []
    pipeline = TpuSchedulerExtension()
    monkeypatch.setattr(scheduler_extension, "get_parallel", lambda: NS(pp_size=8))
    pipeline.init_chunked_prefill(world_group="world", **args)
    assert calls == [dict(world_group="world", **args)]
    assert isinstance(pipeline.chunk_cost, StepCostModel)
    assert pipeline.chunk_spread == 2.0 and pipeline.chunked_prefill_size == 4096


def test_extension_keeps_the_scheduler_adder_without_a_cost_model():
    adder_cls, options = TpuSchedulerExtension().prefill_adder_options(
        PrefillAdder,
        waiting_queue=[req(32768)],
        chunked_req=None,
        mbs=[],
        last_mbs=[],
        tree_cache=Cache(),
    )
    assert adder_cls is PrefillAdder and options == {}


def test_extension_sizes_pipeline_chunks_from_its_own_state():
    """The extension owns the cached-prefix matches across steps and sizes
    each chunk from the scheduler's in-flight micro-batch slots."""
    extension = TpuSchedulerExtension()
    extension.chunk_cost = cost()
    # Spread 1 (one step per stage), not the shipped default 2.
    extension.chunk_spread = 1.0
    extension.chunked_prefill_size = 16384
    request = req(65536 + 256)
    tree_cache = Cache(matched=65536)

    def options(waiting, mbs=(), last_mbs=()):
        return extension.prefill_adder_options(
            PrefillAdder,
            waiting_queue=waiting,
            chunked_req=None,
            mbs=list(mbs),
            last_mbs=list(last_mbs),
            tree_cache=tree_cache,
        )

    adder_cls, kwargs = options([request])
    assert adder_cls is TpuPipelinePrefillAdder
    assert kwargs == {"cost": extension.chunk_cost, "step_limit": 2048}
    assert options([request])[1]["step_limit"] == 2048
    assert len(tree_cache.limits) == 1
    assert set(extension.cached_prefix) == {request.rid}
    flying = [batch(16384) for _ in range(7)]
    in_flight = options([request], mbs=flying + [None], last_mbs=[None] * 8)
    assert in_flight[1]["step_limit"] == 16384
    processed = options([request], mbs=flying, last_mbs=flying)
    assert processed[1]["step_limit"] == 2048
    # The agreed spread splits the same in-flight work over twice the steps.
    extension.chunk_spread = 2.0
    in_flight = options([request], mbs=flying + [None], last_mbs=[None] * 8)
    assert in_flight[1]["step_limit"] == 8192
    options([])
    assert extension.cached_prefix == {}


def _muse_cost(schedule=(327932, 64, 512)):
    """Live-profiled Muse Spark PP8 tpu7x cost curve."""
    buckets = [1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192]
    linear_ms = {
        1024: 29.8,
        2048: 38.8,
        3072: 47.9,
        4096: 57.1,
        5120: 66.3,
        6144: 76.0,
        7168: 91.4,
        8192: 91.4,
    }
    attn = 1.687e-7
    full_step = linear_ms[8192] + attn * 8192 * 8192 / 2
    return StepCostModel(
        buckets=buckets,
        linear_ms=linear_ms,
        attn_ms_per_token_pair=attn,
        target_ms=full_step * 1.1,
        granularity=1024,
        schedule=schedule,
    )


def _real_adder(
    model,
    *,
    page_size=256,
    rem_chunk_tokens=8192,
    step_limit=8192,
    available_kv=2_000_000,
    running_batch=None,
    num_mixed_decode_tokens=0,
):
    cache = MagicMock()
    cache.disable = False
    cache.supports_mamba.return_value = False
    cache.supports_prefix_sharing.return_value = False
    cache.evictable_size.return_value = 0
    cache.full_evictable_size.return_value = 0
    cache.inc_lock_ref.return_value = IncLockRefResult()
    cache.dec_lock_ref.return_value = DecLockRefResult()
    cache.buffer_pipeline = None
    cache.window_checkpoint_interval.return_value = 0
    allocator = MagicMock()
    allocator.page_size = page_size
    allocator.pools_share_memory = False
    allocator.has_window_pool = False
    allocator.shard_spec = None
    allocator.available_size.return_value = available_kv
    allocator.full_available_size.return_value = available_kv
    allocator.request_slot_reserve.return_value = 0
    allocator.swa_req_ring = False
    allocator.sub_pool_roles.return_value = ("kv", (), None)
    allocator.window_pool_names.return_value = ()
    allocator.request_allocators = ()
    allocator.mamba_allocator = None
    allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
        PrefillBudget(allocator, tree_cache, **kwargs)
    )
    return TpuPipelinePrefillAdder(
        page_size=page_size,
        tree_cache=cache,
        token_to_kv_pool_allocator=allocator,
        running_batch=running_batch,
        new_token_ratio=1.0,
        rem_input_tokens=rem_chunk_tokens,
        rem_chunk_tokens=rem_chunk_tokens,
        num_mixed_decode_tokens=num_mixed_decode_tokens,
        cost=model,
        step_limit=step_limit,
    )


def _real_req(new_tokens, *, prefix=0, rid="r"):
    total = prefix + new_tokens
    request = MagicMock(spec=Req)
    request.kv = ReqKvInfo()
    request.rid = rid
    request.cache_request_handle = CacheRequestHandle(rid, 0)
    request.origin_input_ids = [0] * total
    request.output_ids = []
    request.prefix_len = prefix
    request.num_matched_prefix_tokens = 0
    request.extend_end = None
    type(request).extend_len = property(lambda r: r.extend_end - r.prefix_len)
    request.full_untruncated_fill_ids = [0] * total
    request.sampling_params = NS(ignore_eos=False, max_new_tokens=16)
    request.retracted_stain = False
    request.extra_key = None
    request.cache_salt = None
    request._compute_max_prefix_len = lambda length: max(length - 1, 0)
    request.host_hit_length = request.mamba_host_hit_length = 0
    request.storage_hit_length = request.host_loaded_length = 0
    request.storage_hit_start = 0
    request.host_hit_is_storage = False
    request.materialized_host_hit_len.return_value = 0
    request.fulfilled_storage_hit_len.return_value = 0
    request.needs_host_load_back.return_value = False
    request.last_node = None
    return request


def _extend_batch(prefix_lens, extend_lens, mode=ForwardMode.EXTEND):
    return NS(
        extend_num_tokens=sum(extend_lens),
        forward_mode=mode,
        decoding_reqs=None,
        prefix_lens=list(prefix_lens),
        extend_lens=list(extend_lens),
    )


@pytest.mark.parametrize("prefix", [400_000, 500_000, 650_000])
def test_chunk_sharing_at_long_prefix_admits_waiting_requests(prefix):
    """At long prefixes (>=400k), trimming chunked_req to 1024 tokens must
    transfer its yielded unshared step time so waiting short requests join
    instead of hitting negative spare and running chunked_req alone."""
    from sglang.srt.managers.scheduler_components.prefill_chunk_sharer import (
        PrefillChunkSharer,
    )

    model = _muse_cost()
    base_target = model.target_ms
    with published_topology(pp_size=8, prefill_chunk_share_min_tokens=1024):
        obj = _real_adder(model)
        chunked = _real_req(100_000, prefix=prefix, rid="cold")
        waiting = [_real_req(1000, prefix=200_000, rid=f"s{i}") for i in range(8)]
        sharer = PrefillChunkSharer(
            min_tokens=1024,
            tree_cache=obj.tree_cache,
            prefill_work=lambda r: len(r.full_untruncated_fill_ids) - r.prefix_len,
            scan_limit=64,
        )
        obj.chunked_req_limit = sharer.chunk_limit(
            chunked_req=chunked,
            waiting_queue=waiting,
            budget=obj.rem_chunk_tokens,
            page_size=256,
            prefix_matched=True,
        )
        assert obj.chunked_req_limit == 1024
        assert obj.add_chunked_req(chunked) is chunked
        assert chunked.extend_len == 1024
        # Base model stays immutable; this step's target reflects unshared 2048-tok ms.
        assert model.target_ms == base_target
        assert obj.cost.target_ms > base_target

        results = [
            obj.add_one_req(w, has_chunked_req=True, truncation_align_size=None)
            for w in waiting[:4]
        ]
        # At least the first two short requests join alongside the 1024-tok chunk.
        assert results[0] == AddReqResult.CONTINUE
        assert len(obj.can_run_list) >= 3
        assert obj.can_run_list[0] is chunked


@pytest.mark.parametrize(
    "prefix, wait_tokens, expected_chunk_tokens",
    [
        (150_000, 512, 1536),
        (100_000, 512, 2560),
    ],
)
def test_chunk_sharing_scales_small_reservation_against_dynamic_budget(
    prefix, wait_tokens, expected_chunk_tokens
):
    """When PrefillChunkSharer reserves a small slice out of static 8192 tokens,
    add_chunked_req scales that reservation against the dynamic unshared budget
    so the single waiting request joins in the same bucket."""
    model = _muse_cost()
    with published_topology(pp_size=8, prefill_chunk_share_min_tokens=1024):
        obj = _real_adder(model)
        chunked = _real_req(100_000, prefix=prefix, rid="cold")
        short = _real_req(wait_tokens, prefix=prefix, rid="short")
        # PrefillChunkSharer reserves 512 out of 8192 -> chunked_req_limit = 7680.
        obj.chunked_req_limit = 8192 - wait_tokens
        assert obj.add_chunked_req(chunked) is chunked
        assert chunked.extend_len == expected_chunk_tokens
        res = obj.add_one_req(short, has_chunked_req=True, truncation_align_size=None)
        assert res == AddReqResult.CONTINUE
        assert obj.can_run_list == [chunked, short]
        assert obj.step_tokens == expected_chunk_tokens + wait_tokens


@pytest.mark.parametrize(
    "step_limit, chunked_rem, chunked_limit, wait_prefix, wait_tokens",
    [
        # Heavy head waiting req (2000 @ 600k = 203ms) behind 500k chunk.
        (8192, 100_000, 3072, 600_000, 2000),
        # Low pending_step_limit tail (1024) with 1 waiting 512-tok req.
        (1024, 5000, 7680, 100_000, 512),
    ],
)
def test_chunk_sharing_first_sharer_guarantee_prevents_hol(
    step_limit, chunked_rem, chunked_limit, wait_prefix, wait_tokens
):
    """The first waiting sharer always makes progress when it fits rem_chunk_tokens
    and schedule capacity, while subsequent waiting requests remain budget-gated."""
    model = _muse_cost()
    with published_topology(pp_size=8, prefill_chunk_share_min_tokens=1024):
        obj = _real_adder(model, step_limit=step_limit)
        chunked = _real_req(chunked_rem, prefix=500_000, rid="cold")
        first = _real_req(wait_tokens, prefix=wait_prefix, rid="w1")
        second = _real_req(2000, prefix=600_000, rid="w2")
        obj.chunked_req_limit = chunked_limit
        assert obj.add_chunked_req(chunked) is chunked
        assert chunked.extend_len == 1024

        res1 = obj.add_one_req(first, has_chunked_req=True, truncation_align_size=None)
        assert res1 == AddReqResult.CONTINUE
        assert obj.can_run_list == [chunked, first]

        # Once one sharer has joined, a second heavy request is rejected by budget.
        res2 = obj.add_one_req(second, has_chunked_req=True, truncation_align_size=None)
        assert res2 == AddReqResult.OTHER
        assert obj.can_run_list == [chunked, first]


def test_chunk_sharing_first_sharer_respects_schedule_capacity():
    """The first-sharer progress guarantee must never exceed the attention
    kernel's static schedule pair capacity."""
    model = _muse_cost(schedule=(16_000, 64, 512))
    with published_topology(pp_size=8, prefill_chunk_share_min_tokens=1024):
        obj = _real_adder(model)
        chunked = _real_req(100_000, prefix=500_000, rid="cold")
        # 1024 @ 500k needs ~15,648 pairs; adding 2000 @ 600k exceeds 16,000 pairs.
        heavy = _real_req(2000, prefix=600_000, rid="heavy")
        obj.chunked_req_limit = 1024
        assert obj.add_chunked_req(chunked) is chunked
        res = obj.add_one_req(heavy, has_chunked_req=True, truncation_align_size=None)
        assert res == AddReqResult.OTHER
        assert obj.can_run_list == [chunked]


def test_chunk_sharing_first_sharer_propagates_kv_no_token():
    """KV pool exhaustion on the first sharer returns NO_TOKEN without corrupting
    step token accounting or consuming the first-sharer allowance."""
    model = _muse_cost()
    with published_topology(pp_size=8, prefill_chunk_share_min_tokens=1024):
        # Enough KV for the 1024-token continuation (+ 1 rounding page = 1280)
        # with one spare page left, but not enough for the 1024-token waiting req.
        obj = _real_adder(model, available_kv=1536)
        chunked = _real_req(100_000, prefix=500_000, rid="cold")
        waiting = _real_req(1024, prefix=200_000, rid="w1")
        obj.chunked_req_limit = 1024
        assert obj.add_chunked_req(chunked) is chunked
        assert obj.budget_state() == AddReqResult.CONTINUE
        rem_after_chunk = obj.rem_chunk_tokens

        res = obj.add_one_req(waiting, has_chunked_req=True, truncation_align_size=None)
        assert res == AddReqResult.NO_TOKEN
        assert obj.can_run_list == [chunked]
        assert obj.step_tokens == 1024
        assert obj.rem_chunk_tokens == rem_after_chunk
        assert obj._shared_waiting_admitted == 0


def test_chunk_sharing_does_not_split_finishing_chunked_tail():
    """A continuing chunk whose tail already fits within unshared_budget and
    chunked_req_limit must finish in one pass rather than splitting."""
    model = _muse_cost()
    with published_topology(pp_size=8, prefill_chunk_share_min_tokens=1024):
        obj = _real_adder(model)
        chunked = _real_req(1800, prefix=500_000, rid="tail")
        obj.chunked_req_limit = 7680
        assert obj.add_chunked_req(chunked) is None
        assert chunked.extend_len == 1800
        assert not obj._chunked_req_shared


def test_chunk_sharing_with_mixed_decode_rows_prices_unshared_step():
    """Mixed decode rows already accounted on the adder are included in the
    unshared step duration transferred to waiting sharers."""
    model = _muse_cost()
    decode_req = _real_req(0, prefix=300_000, rid="dec")
    decode_req.output_ids = [0]
    running = NS(reqs=[decode_req] * 4)
    with published_topology(pp_size=8, prefill_chunk_share_min_tokens=1024):
        obj = _real_adder(
            model,
            running_batch=running,
            num_mixed_decode_tokens=4,
        )
        chunked = _real_req(100_000, prefix=500_000, rid="cold")
        obj.chunked_req_limit = 1024
        # 4 mixed decode rows leave 2044 tokens inside the 2048-token granule,
        # which page-aligns down to 1792 tokens for the unshared chunk.
        expected_unshared_ms = obj._step_ms_with(1792, 500_000)
        decode_free_ms = model.batch_step_ms([500_000], [1792])
        assert obj.add_chunked_req(chunked) is chunked
        assert chunked.extend_len == 1024
        assert math.isclose(obj.cost.target_ms, expected_unshared_ms)
        assert obj.cost.target_ms > decode_free_ms


def test_wave_step_target_lifts_budget_and_unlocks_step_limit_for_heavy_inflight():
    """A heavy extend microbatch in flight raises the next step's target to
    _WAVE_TARGET_DECAY * inflight_ms, unlocks step_limit to the top bucket,
    leaves extension.chunk_cost immutable, and prunes stale cached_prefix."""
    extension = TpuSchedulerExtension()
    base = _muse_cost()
    extension.chunk_cost = base
    extension.chunk_spread = 2.0
    extension.chunked_prefill_size = 8192
    extension.cached_prefix = {"stale": 4096, "live": 8192}

    heavy = _extend_batch([650_000], [2048])
    heavy_ms = base.batch_step_ms([650_000], [2048])
    assert heavy_ms > base.target_ms / pp_chunk_scheduler._WAVE_TARGET_DECAY

    waiting = [req(10_000, rid="live")]
    adder_cls, kwargs = extension.prefill_adder_options(
        PrefillAdder,
        waiting_queue=waiting,
        chunked_req=None,
        mbs=[heavy] + [None] * 8,
        last_mbs=[None] * 9,
        tree_cache=Cache(),
    )
    assert adder_cls is TpuPipelinePrefillAdder
    assert kwargs["step_limit"] == 8192
    assert math.isclose(
        kwargs["cost"].target_ms, pp_chunk_scheduler._WAVE_TARGET_DECAY * heavy_ms
    )
    assert extension.chunk_cost is base
    assert extension.cached_prefix == {"live": 8192}


@pytest.mark.parametrize(
    "mbs, last_mbs, decay",
    [
        # Post-processed slot (batch is done).
        (
            [_extend_batch([650_000], [2048])],
            None,
            pp_chunk_scheduler._WAVE_TARGET_DECAY,
        ),
        # Decode batch carrying stale extend lengths.
        (
            [_extend_batch([650_000], [2048], mode=ForwardMode.DECODE)],
            [None],
            pp_chunk_scheduler._WAVE_TARGET_DECAY,
        ),
        # Target-verify batch.
        (
            [_extend_batch([650_000], [2048], mode=ForwardMode.TARGET_VERIFY)],
            [None],
            pp_chunk_scheduler._WAVE_TARGET_DECAY,
        ),
        # Stub batch without prefix_lens/extend_lens.
        ([batch(8192)], [None], pp_chunk_scheduler._WAVE_TARGET_DECAY),
        # Explicit decay=0 disables wave matching.
        ([_extend_batch([650_000], [2048])], [None], 0.0),
    ],
)
def test_wave_step_target_ignores_done_decode_verify_and_stub_batches(
    mbs, last_mbs, decay
):
    base = _muse_cost()
    done = mbs if last_mbs is None else last_mbs
    assert (
        pp_chunk_scheduler.wave_step_target_ms(
            cost=base, mbs=mbs, last_mbs=done, decay=decay
        )
        == base.target_ms
    )


@pytest.mark.parametrize(
    "floor_counts_step, overload_ceiling_ms",
    [
        # Strict target (explicit SGLANG_TPU_PP_CHUNK_TARGET_MS): zero floor
        # overshoot, so 0.90 decay converges to base_target even under overload.
        (True, 150.0),
        # Default quarter-step floor mode: decays monotonically off the ~700ms
        # spike to a bounded equilibrium (never latching at the spike), then
        # drops straight to base_target once demand subsides.
        (False, 370.0),
    ],
)
def test_wave_step_target_decays_after_spike_without_latching(
    floor_counts_step, overload_ceiling_ms
):
    """With pp_async_batch_depth=1 (pp_loop_size=9), a transient heavy spike
    decays monotonically cycle-over-cycle instead of latching across waves."""
    raw = _muse_cost()
    base = StepCostModel(
        raw.buckets,
        raw.linear_ms,
        raw.attn_ms_per_token_pair,
        raw.target_ms,
        raw.granularity,
        raw.schedule,
        floor_counts_step,
    )
    loop_size = 9  # pp_size=8 + pp_async_batch_depth=1
    spike = _extend_batch([500_000], [7168])
    spike_ms = base.batch_step_ms([500_000], [7168])
    mbs = [None] * loop_size
    last_mbs = [None] * loop_size
    mbs[0] = spike

    def run_step(step_idx: int, max_reqs: int) -> float:
        mb_id = step_idx % loop_size
        next_mb_id = (mb_id + 1) % loop_size
        target_ms = pp_chunk_scheduler.wave_step_target_ms(
            cost=base, mbs=mbs, last_mbs=last_mbs
        )
        step_cost = StepCostModel(
            base.buckets,
            base.linear_ms,
            base.attn_ms_per_token_pair,
            target_ms,
            base.granularity,
            base.schedule,
            base.floor_counts_step,
        )
        step_tokens = 0
        step_pairs = 0.0
        step_squares = 0.0
        plens, elens = [], []
        while len(elens) < max_reqs:
            cap = step_cost.chunk(
                300_000, 800, step_tokens, step_pairs, step_squares, 8192
            )
            if cap < 800:
                break
            plens.append(300_000)
            elens.append(800)
            step_tokens += 800
            step_pairs += 300_000 * 800
            step_squares += 800 * 800
        mbs[mb_id] = _extend_batch(plens, elens)
        if mbs[next_mb_id] is not None:
            last_mbs[next_mb_id] = mbs[next_mb_id]
        return base.batch_step_ms(plens, elens)

    cycle_peaks = []
    # Run 14 full pipeline cycles under heavy overload (12 short reqs/step).
    for step in range(1, 1 + 14 * loop_size):
        step_ms = run_step(step, max_reqs=12)
        if step % loop_size == 0:
            cycle_peaks.append(step_ms)

    assert spike_ms > 600.0
    assert cycle_peaks[0] < spike_ms
    assert cycle_peaks[0] > cycle_peaks[-1]
    assert all(a >= b for a, b in zip(cycle_peaks, cycle_peaks[1:]))
    assert cycle_peaks[-1] < overload_ceiling_ms

    # Once waiting demand subsides (1 short req/step for one pipeline cycle),
    # wave_step_target_ms immediately returns to base.target_ms.
    for step in range(1 + 14 * loop_size, 1 + 15 * loop_size):
        run_step(step, max_reqs=1)
    assert (
        pp_chunk_scheduler.wave_step_target_ms(cost=base, mbs=mbs, last_mbs=last_mbs)
        == base.target_ms
    )


@pytest.mark.parametrize("pp_rank", list(range(8)))
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_wave_target_and_chunk_sharing_are_identical_across_pp_and_tp_ranks(
    pp_rank, tp_rank
):
    """Every (pp_rank, tp_rank) given identical ring and queue inputs computes
    the exact same wave target, step limit, and admitted token counts."""
    base = _muse_cost()

    def run_on_rank(pr, tr):
        with published_topology(
            pp_size=8,
            tp_size=2,
            prefill_chunk_share_min_tokens=1024,
            ranks={"world_rank": pr * 2 + tr},
        ):
            with get_parallel().override(
                pp_size=8,
                pp_rank=pr,
                tp_size=2,
                tp_rank=tr,
                attn_tp_size=2,
                attn_tp_rank=tr,
                moe_tp_size=2,
                moe_tp_rank=tr,
            ):
                ext = TpuSchedulerExtension()
                ext.chunk_cost = base
                ext.chunk_spread = 2.0
                ext.chunked_prefill_size = 8192
                heavy = _extend_batch([650_000], [2048])
                done_old = _extend_batch([500_000], [4096])
                mbs = [done_old, heavy] + [None] * 7
                last_mbs = [done_old] + [None] * 8
                chunked = _real_req(100_000, prefix=500_000, rid="cold")
                waiting = [
                    _real_req(1000, prefix=200_000, rid=f"s{i}") for i in range(4)
                ]
                _, kwargs = ext.prefill_adder_options(
                    PrefillAdder,
                    waiting_queue=waiting,
                    chunked_req=chunked,
                    mbs=mbs,
                    last_mbs=last_mbs,
                    tree_cache=Cache(),
                )
                obj = _real_adder(kwargs["cost"], step_limit=kwargs["step_limit"])
                obj.chunked_req_limit = 1024
                obj.add_chunked_req(chunked)
                for w in waiting:
                    if (
                        obj.add_one_req(
                            w, has_chunked_req=True, truncation_align_size=None
                        )
                        != AddReqResult.CONTINUE
                    ):
                        break
                return (
                    kwargs["cost"].target_ms,
                    kwargs["step_limit"],
                    [r.extend_len for r in obj.can_run_list],
                )

    expected = run_on_rank(0, 0)
    assert run_on_rank(pp_rank, tp_rank) == expected


@pytest.mark.parametrize(
    "pending, expected_mult",
    [
        (0, 1.0),
        (32_768, 1.0),
        # Exactly one full pipeline fill (8 * 8192 = 65,536) stays at base 1.0x
        # so a lone 64K prompt keeps low fill/drain latency.
        (65_536, 1.0),
        (
            131_072,
            1.0 + (pp_chunk_scheduler._CONGESTION_TARGET_MAX_MULTIPLIER - 1.0) / 3.0,
        ),
        (
            196_608,
            1.0
            + (pp_chunk_scheduler._CONGESTION_TARGET_MAX_MULTIPLIER - 1.0) * 2.0 / 3.0,
        ),
        (262_144, pp_chunk_scheduler._CONGESTION_TARGET_MAX_MULTIPLIER),
        (2_800_000, pp_chunk_scheduler._CONGESTION_TARGET_MAX_MULTIPLIER),
    ],
)
def test_congestion_target_ramps_smoothly_across_pipeline_backlog(
    pending, expected_mult
):
    """Congestion target stays at 1.0x up to one pipeline fill, ramps linearly
    to _CONGESTION_TARGET_MAX_MULTIPLIER across _CONGESTION_RAMP_PIPELINES
    fills, and clamps above that ceiling."""
    base = _muse_cost()
    got = pp_chunk_scheduler.congestion_step_target_ms(
        cost=base,
        pending=pending,
        pp_size=8,
        chunked_prefill_size=8192,
    )
    assert math.isclose(got, base.target_ms * expected_mult)


def test_congestion_target_respects_explicit_fixed_target():
    """An explicit SGLANG_TPU_PP_CHUNK_TARGET_MS (floor_counts_step=True) is
    never overridden by backlog congestion."""
    raw = _muse_cost()
    fixed = StepCostModel(
        raw.buckets,
        raw.linear_ms,
        raw.attn_ms_per_token_pair,
        150.0,
        raw.granularity,
        raw.schedule,
        floor_counts_step=True,
    )
    assert (
        pp_chunk_scheduler.congestion_step_target_ms(
            cost=fixed,
            pending=2_800_000,
            pp_size=8,
            chunked_prefill_size=8192,
        )
        == 150.0
    )
    ext = TpuSchedulerExtension()
    ext.chunk_cost = fixed
    ext.chunk_spread = 2.0
    ext.chunked_prefill_size = 8192
    waiting = [req(200_000, rid=f"r{i}") for i in range(8)]
    _, kwargs = ext.prefill_adder_options(
        PrefillAdder,
        waiting_queue=waiting,
        chunked_req=None,
        mbs=[None] * 8,
        last_mbs=[None] * 8,
        tree_cache=Cache(),
    )
    assert kwargs["cost"] is fixed
    assert kwargs["step_limit"] == 8192


@pytest.mark.parametrize(
    "prefix, min_expected_chunk",
    [
        (150_000, 7168),
        (200_000, 6144),
        (300_000, 4096),
        (400_000, 3072),
        (500_000, 3072),
    ],
)
def test_congestion_target_eliminates_quarter_step_collapse_across_prefixes(
    prefix, min_expected_chunk
):
    """Under saturated backlog, deep-context continuations amortize linear and
    host step overhead with 3k-8k chunks instead of collapsing to 2048."""
    ext = TpuSchedulerExtension()
    base = _muse_cost()
    ext.chunk_cost = base
    ext.chunk_spread = 2.0
    ext.chunked_prefill_size = 8192

    chunked = _real_req(100_000, prefix=prefix, rid="cold")
    waiting = [_real_req(200_000, prefix=0, rid=f"q{i}") for i in range(5)]
    _, kwargs = ext.prefill_adder_options(
        PrefillAdder,
        waiting_queue=waiting,
        chunked_req=chunked,
        mbs=[None] * 8,
        last_mbs=[None] * 8,
        tree_cache=Cache(),
    )
    assert math.isclose(
        kwargs["cost"].target_ms,
        base.target_ms * pp_chunk_scheduler._CONGESTION_TARGET_MAX_MULTIPLIER,
    )
    assert kwargs["cost"].floor_counts_step is True
    assert ext.chunk_cost is base

    obj = _real_adder(kwargs["cost"], step_limit=kwargs["step_limit"])
    assert obj.add_chunked_req(chunked) is chunked
    assert chunked.extend_len >= min_expected_chunk


@pytest.mark.parametrize("with_chunked_req", [False, True])
def test_congestion_target_packs_multiple_waiting_short_requests(with_chunked_req):
    """Under pipeline saturation, multiple waiting short cached turns pack into
    one balanced microbatch (both standalone and beside a shared chunked_req)
    while floor_counts_step prevents heavy tail requests from overshooting."""
    ext = TpuSchedulerExtension()
    base = _muse_cost()
    ext.chunk_cost = base
    ext.chunk_spread = 2.0
    ext.chunked_prefill_size = 8192

    chunked = (
        _real_req(100_000, prefix=400_000, rid="cold") if with_chunked_req else None
    )
    short_turns = [_real_req(1000, prefix=200_000, rid=f"s{i}") for i in range(8)]
    # Backlog behind the short turns keeps the pipeline saturated (> 4 fills).
    backlog = [_real_req(150_000, prefix=0, rid=f"b{i}") for i in range(3)]
    waiting = short_turns + backlog

    with published_topology(pp_size=8, prefill_chunk_share_min_tokens=1024):
        _, kwargs = ext.prefill_adder_options(
            PrefillAdder,
            waiting_queue=waiting,
            chunked_req=chunked,
            mbs=[None] * 8,
            last_mbs=[None] * 8,
            tree_cache=Cache(),
        )
        obj = _real_adder(kwargs["cost"], step_limit=kwargs["step_limit"])
        if with_chunked_req:
            obj.chunked_req_limit = 1024
            assert obj.add_chunked_req(chunked) is chunked
            assert chunked.extend_len == 1024

        admitted_short = 0
        for turn in short_turns:
            res = obj.add_one_req(
                turn,
                has_chunked_req=with_chunked_req,
                truncation_align_size=None,
            )
            if res != AddReqResult.CONTINUE:
                break
            admitted_short += 1

        # At least 4 short turns pack into the lifted step, and the step stays
        # within the lifted target (no quarter-step floor overshoot).
        assert admitted_short >= 4
        step_ms = base.batch_step_ms(
            [r.prefix_len for r in obj.can_run_list],
            [r.extend_len for r in obj.can_run_list],
        )
        assert step_ms <= kwargs["cost"].target_ms + 1e-3


@pytest.mark.parametrize(
    "prompt_tokens, expected_step_limit",
    [
        (16_384, 1024),
        (32_768, 2048),
        (65_536, 8192),
    ],
)
def test_congestion_target_preserves_low_load_and_lone_prompt_spread(
    prompt_tokens, expected_step_limit
):
    """Lone prompts up to one full pipeline fill (<= 65,536 tokens on PP8) keep
    the unmodified base cost model and existing spread step limit."""
    ext = TpuSchedulerExtension()
    base = _muse_cost()
    ext.chunk_cost = base
    ext.chunk_spread = 2.0
    ext.chunked_prefill_size = 8192

    _, kwargs = ext.prefill_adder_options(
        PrefillAdder,
        waiting_queue=[req(prompt_tokens, rid="lone")],
        chunked_req=None,
        mbs=[None] * 8,
        last_mbs=[None] * 8,
        tree_cache=Cache(),
    )
    assert kwargs["cost"] is base
    assert kwargs["step_limit"] == expected_step_limit


@pytest.mark.parametrize(
    "inflight_prefix, inflight_tokens, expect_wave_dominant",
    [
        # Moderate in-flight wave (~207ms) under saturated queue (~320ms):
        # congestion target dominates while wave unlocks step_limit.
        (500_000, 2048, False),
        # Heavy in-flight wave (~627ms) exceeds the 3.0x congestion ceiling:
        # wave target dominates and skips waiting-queue prefix matching.
        (500_000, 7168, True),
    ],
)
def test_resolve_step_budget_combines_congestion_and_wave_shadow_dominance(
    inflight_prefix, inflight_tokens, expect_wave_dominant
):
    """resolve_step_budget takes max(base, congestion, wave), unlocks
    step_limit, prunes stale cached_prefix on both paths, and skips prefix
    matching when wave already meets or exceeds the congestion ceiling."""
    ext = TpuSchedulerExtension()
    base = _muse_cost()
    ext.chunk_cost = base
    ext.chunk_spread = 2.0
    ext.chunked_prefill_size = 8192
    ext.cached_prefix = {"stale": 4096}

    inflight = _extend_batch([inflight_prefix], [inflight_tokens])
    wave_ms = pp_chunk_scheduler._WAVE_TARGET_DECAY * base.batch_step_ms(
        [inflight_prefix], [inflight_tokens]
    )
    congestion_max_ms = (
        base.target_ms * pp_chunk_scheduler._CONGESTION_TARGET_MAX_MULTIPLIER
    )
    cache = Cache(matched=0)
    waiting = [req(100_000, rid=f"w{i}") for i in range(4)]

    _, kwargs = ext.prefill_adder_options(
        PrefillAdder,
        waiting_queue=waiting,
        chunked_req=None,
        mbs=[inflight] + [None] * 7,
        last_mbs=[None] * 8,
        tree_cache=cache,
    )
    assert kwargs["step_limit"] == 8192
    assert kwargs["cost"].floor_counts_step is True
    assert "stale" not in ext.cached_prefix
    if expect_wave_dominant:
        assert math.isclose(kwargs["cost"].target_ms, wave_ms)
        assert cache.limits == []
    else:
        assert math.isclose(kwargs["cost"].target_ms, congestion_max_ms)
        assert len(cache.limits) > 0


@pytest.mark.parametrize("pp_rank", list(range(8)))
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_congestion_budget_is_identical_across_pp_and_tp_ranks(pp_rank, tp_rank):
    """Every (pp_rank, tp_rank) resolves the exact same congestion-lifted
    budget and multi-request admission without collectives."""
    base = _muse_cost()

    def run_on_rank(pr, tr):
        with published_topology(
            pp_size=8,
            tp_size=2,
            prefill_chunk_share_min_tokens=1024,
            ranks={"world_rank": pr * 2 + tr},
        ):
            with get_parallel().override(
                pp_size=8,
                pp_rank=pr,
                tp_size=2,
                tp_rank=tr,
                attn_tp_size=2,
                attn_tp_rank=tr,
                moe_tp_size=2,
                moe_tp_rank=tr,
            ):
                ext = TpuSchedulerExtension()
                ext.chunk_cost = base
                ext.chunk_spread = 2.0
                ext.chunked_prefill_size = 8192
                chunked = _real_req(120_000, prefix=400_000, rid="cold")
                waiting = [
                    _real_req(1000, prefix=200_000, rid=f"s{i}") for i in range(6)
                ] + [_real_req(200_000, prefix=0, rid="b0")]
                _, kwargs = ext.prefill_adder_options(
                    PrefillAdder,
                    waiting_queue=waiting,
                    chunked_req=chunked,
                    mbs=[None] * 9,
                    last_mbs=[None] * 9,
                    tree_cache=Cache(),
                )
                obj = _real_adder(kwargs["cost"], step_limit=kwargs["step_limit"])
                obj.chunked_req_limit = 1024
                obj.add_chunked_req(chunked)
                for w in waiting[:6]:
                    if (
                        obj.add_one_req(
                            w, has_chunked_req=True, truncation_align_size=None
                        )
                        != AddReqResult.CONTINUE
                    ):
                        break
                return (
                    kwargs["cost"].target_ms,
                    kwargs["cost"].floor_counts_step,
                    kwargs["step_limit"],
                    [r.extend_len for r in obj.can_run_list],
                )

    assert run_on_rank(pp_rank, tp_rank) == run_on_rank(0, 0)


def _real_host_req(new_tokens, *, prefix=0, host_hit=0, rid="r"):
    r = _real_req(new_tokens + host_hit, prefix=prefix, rid=rid)
    r.host_hit_length = host_hit
    r.window_host_hit_lengths = {}
    r.best_match_node = object() if host_hit > 0 else None
    r.needs_host_load_back.return_value = host_hit > 0
    return r


@pytest.mark.parametrize(
    "cap, req_specs, expected_admitted, expected_deferred_at",
    [
        # Disabled (0): packs two huge 350k host-hit requests together.
        (0, [(0, 350_000, 1024), (0, 350_000, 1024)], ["r0", "r1"], None),
        # Solo huge request (400k > 262144 cap): NEVER blocked when batch empty.
        (262_144, [(0, 400_000, 1024)], ["r0"], None),
        # Two 350k host-hit requests: r0 runs solo, r1 deferred cleanly.
        (262_144, [(0, 350_000, 1024), (0, 350_000, 1024)], ["r0"], "r1"),
        # Two moderate 100k host-hit requests (200k <= 262144): both pack.
        (262_144, [(0, 100_000, 1024), (0, 100_000, 1024)], ["r0", "r1"], None),
        # Three 100k host-hit requests: r0+r1 pack (200k), r2 (300k > 262k) defers.
        (
            262_144,
            [(0, 100_000, 1024), (0, 100_000, 1024), (0, 100_000, 1024)],
            ["r0", "r1"],
            "r2",
        ),
        # HBM-warm (host=0) followed by huge 350k host-hit + 2nd 100k host-hit:
        # r1 is the first host-hit load in the step so it packs; r2 defers.
        (
            262_144,
            [(300_000, 0, 1024), (0, 350_000, 1024), (0, 100_000, 1024)],
            ["r0", "r1"],
            "r2",
        ),
        # Huge 350k host-hit followed by HBM-warm/cold (host=0): r1 still packs.
        (262_144, [(0, 350_000, 1024), (0, 0, 1024)], ["r0", "r1"], None),
    ],
    ids=[
        "disabled_zero_packs_both",
        "solo_above_cap_never_blocked",
        "two_huge_host_hits_split",
        "two_moderate_host_hits_pack",
        "third_host_hit_exceeds_cumulative_cap",
        "hbm_warm_packs_first_huge_host_hit_and_defers_second",
        "huge_host_hit_plus_cold_packs",
    ],
)
def test_prefill_adder_batch_host_hit_cap(
    cap, req_specs, expected_admitted, expected_deferred_at
):
    """SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS prevents packing multiple
    huge host-hit reloads into one microbatch without starving solo prompts."""
    # Generous target_ms ensures StepCostModel alone would admit every pair,
    # isolating the host-hit batch cap in both should_defer and add_one_req.
    model = StepCostModel(
        [1024, 2048, 4096, 8192],
        {1024: 10.0, 2048: 15.0, 4096: 20.0, 8192: 30.0},
        0.0,
        500.0,
        1024,
    )
    reqs = [
        _real_host_req(nt, prefix=pf, host_hit=hh, rid=f"r{i}")
        for i, (pf, hh, nt) in enumerate(req_specs)
    ]
    with envs.SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS.override(cap):
        obj = _real_adder(model, rem_chunk_tokens=8192, step_limit=8192)
        obj.tree_cache.init_load_back.side_effect = lambda params: (
            params.host_hit_length,
            params.best_match_node,
        )
        deferred_rid = None
        for r in reqs:
            if obj.should_defer(r):
                deferred_rid = r.rid
                # Direct add_one_req callers also enforce the same budget.
                assert (
                    obj.add_one_req(
                        r, has_chunked_req=False, truncation_align_size=None
                    )
                    == AddReqResult.OTHER
                )
                break
            res = obj.add_one_req(r, has_chunked_req=False, truncation_align_size=None)
            assert res == AddReqResult.CONTINUE
        assert [r.rid for r in obj.can_run_list] == expected_admitted
        assert deferred_rid == expected_deferred_at


def test_prefill_adder_host_hit_cap_allows_first_chunk_sharer_and_defers_second():
    """A continuing chunked_req contributes host_hit=0, so the first waiting
    sharer (even with host_hit > cap) must be admitted instead of deferring
    every tick into a chunked_req solo-crawl; a 2nd host-hit sharer still
    defers once step_host_hit_tokens + cand > cap."""
    from sglang.srt.managers.scheduler_components.prefill_chunk_sharer import (
        PrefillChunkSharer,
    )

    model = _muse_cost()
    chunked = _real_req(60_000, prefix=100_000, rid="chunked")
    sharer1 = _real_host_req(1024, prefix=0, host_hit=350_000, rid="huge_host_1")
    sharer2 = _real_host_req(1024, prefix=0, host_hit=100_000, rid="host_2")
    waiting_queue = [sharer1, sharer2]

    def _prefill_work(r):
        work = len(r.full_untruncated_fill_ids) - r.prefix_len
        if r.needs_host_load_back():
            work -= r.host_hit_length
        return work

    sharer_policy = PrefillChunkSharer(
        min_tokens=4096,
        tree_cache=None,
        prefill_work=_prefill_work,
        scan_limit=16,
    )

    with (
        published_topology(pp_size=8, prefill_chunk_share_min_tokens=4096),
        envs.SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS.override(262_144),
    ):
        # Step 1: PrefillChunkSharer trims chunked_req expecting waiting_queue
        # sharers to join. sharer1 (350k > 262k) MUST join (step_host_hit=0);
        # sharer2 (100k, cumulative 450k > 262k) MUST defer.
        obj1 = _real_adder(model, rem_chunk_tokens=8192, step_limit=8192)
        obj1.tree_cache.init_load_back.side_effect = lambda params: (
            params.host_hit_length,
            params.best_match_node,
        )
        obj1.chunked_req_limit = sharer_policy.chunk_limit(
            chunked_req=chunked,
            waiting_queue=waiting_queue,
            budget=obj1.rem_chunk_tokens,
            page_size=256,
            prefix_matched=True,
        )
        assert obj1.chunked_req_limit is not None
        assert obj1.add_chunked_req(chunked) is chunked
        assert obj1._chunked_req_shared is True
        assert obj1.step_host_hit_tokens == 0

        assert obj1.should_defer(sharer1) is False
        res1 = obj1.add_one_req(
            sharer1, has_chunked_req=True, truncation_align_size=None
        )
        assert res1 == AddReqResult.CONTINUE
        assert [r.rid for r in obj1.can_run_list] == ["chunked", "huge_host_1"]
        assert obj1.step_host_hit_tokens == 350_000

        # Second host-hit request exceeds cumulative cap and defers cleanly.
        assert obj1.should_defer(sharer2) is True
        assert (
            obj1.add_one_req(sharer2, has_chunked_req=True, truncation_align_size=None)
            == AddReqResult.OTHER
        )
        assert [r.rid for r in obj1.can_run_list] == ["chunked", "huge_host_1"]

        # Step 2: sharer1 drained; sharer2 is now first host-hit request
        # (step_host_hit_tokens == 0) and joins chunked cleanly (zero starvation).
        chunked.prefix_len += chunked.extend_len
        waiting_queue = [sharer2]
        obj2 = _real_adder(model, rem_chunk_tokens=8192, step_limit=8192)
        obj2.tree_cache.init_load_back.side_effect = lambda params: (
            params.host_hit_length,
            params.best_match_node,
        )
        obj2.chunked_req_limit = sharer_policy.chunk_limit(
            chunked_req=chunked,
            waiting_queue=waiting_queue,
            budget=obj2.rem_chunk_tokens,
            page_size=256,
            prefix_matched=True,
        )
        assert obj2.add_chunked_req(chunked) is chunked
        assert obj2.should_defer(sharer2) is False
        res2 = obj2.add_one_req(
            sharer2, has_chunked_req=True, truncation_align_size=None
        )
        assert res2 == AddReqResult.CONTINUE
        assert [r.rid for r in obj2.can_run_list] == ["chunked", "host_2"]
        assert obj2.step_host_hit_tokens == 100_000


def test_prefill_host_hit_cap_excluded_from_compile_cache_key():
    """Toggling SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS must not perturb
    the TPU compile cache digest (scheduler-only host knob)."""
    from sglang_tpu import compile_cache

    assert (
        "SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS"
        in compile_cache._ENV_FIELDS_NOT_KEYED
    )
    with envs.SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS.override(0):
        digest_off = compile_cache.tpu_kernel_inputs_digest()
    with envs.SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS.override(262_144):
        digest_262k = compile_cache.tpu_kernel_inputs_digest()
    assert digest_off == digest_262k


@pytest.mark.parametrize(
    ("env_decay", "expected_effective_decay"),
    [
        (-1.0, pp_chunk_scheduler._WAVE_TARGET_DECAY),
        (0.0, 0.0),
        (0.5, 0.5),
        (1.5, 1.0),
    ],
    ids=[
        "default_negative_preserves_090",
        "zero_disables_wave_target",
        "intermediate_050",
        "above_one_clamps_to_100",
    ],
)
def test_pp_wave_target_decay_env_override(env_decay, expected_effective_decay):
    """SGLANG_TPU_PP_WAVE_TARGET_DECAY defaults to _WAVE_TARGET_DECAY (0.90),
    disables wave-shadow inflation at 0.0, and clamps non-negative values."""
    base = _muse_cost()
    heavy = _extend_batch([500_000], [7168])
    heavy_ms = base.batch_step_ms([500_000], [7168])
    assert heavy_ms > base.target_ms * 4.0

    with envs.SGLANG_TPU_PP_WAVE_TARGET_DECAY.override(env_decay):
        expected_wave_ms = (
            base.target_ms
            if expected_effective_decay <= 0.0
            else max(base.target_ms, expected_effective_decay * heavy_ms)
        )
        assert math.isclose(
            pp_chunk_scheduler.wave_step_target_ms(
                cost=base, mbs=[heavy] + [None] * 7, last_mbs=[None] * 8
            ),
            expected_wave_ms,
        )

        # In resolve_step_budget with light pending work, decay=0.0 keeps the
        # base target and pending-spread step_limit instead of inflating to the
        # in-flight heavy microbatch's shadow.
        step_cost, step_limit = pp_chunk_scheduler.resolve_step_budget(
            cost=base,
            spread=2.0,
            chunked_prefill_size=8192,
            cached_prefix={},
            waiting_queue=[req(1024, rid="light")],
            chunked_req=None,
            mbs=[heavy] + [None] * 7,
            last_mbs=[None] * 8,
            tree_cache=Cache(matched=0),
        )
        if expected_effective_decay <= 0.0:
            assert math.isclose(step_cost.target_ms, base.target_ms)
            assert step_cost.floor_counts_step is False
            assert step_limit < 8192
        else:
            assert math.isclose(step_cost.target_ms, expected_wave_ms)
            assert step_cost.floor_counts_step is True
            assert step_limit == 8192


def test_pp_wave_target_decay_and_host_hit_cap_excluded_from_compile_cache_key():
    """Runtime PP wave-decay and host-hit batch cap knobs must not invalidate
    TPU compile-cache keys."""
    from sglang_tpu.compile_cache import tpu_kernel_inputs_digest

    with (
        envs.SGLANG_TPU_PP_WAVE_TARGET_DECAY.override(-1.0),
        envs.SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS.override(0),
    ):
        digest_default = tpu_kernel_inputs_digest()

    with (
        envs.SGLANG_TPU_PP_WAVE_TARGET_DECAY.override(0.0),
        envs.SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS.override(262_144),
    ):
        digest_overridden = tpu_kernel_inputs_digest()

    assert digest_overridden == digest_default


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
