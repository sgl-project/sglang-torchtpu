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
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.managers.scheduler_components.prefill_chunk_sharer import (
    PrefillChunkSharer,
)
from sglang_tpu.pp_chunk_scheduler import (
    PipelineChunkSharer,
    TpuPipelinePrefillAdder,
    profile_cost_model,
)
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


# ---- chunk sharing by step cost -------------------------------------------


def measured_cost():
    """The model a PP8 prefill fitted live (step target 182 ms)."""
    ladder = {
        1024: 29.8,
        2048: 38.5,
        3072: 47.9,
        4096: 57.1,
        5120: 66.4,
        6144: 75.8,
        7168: 91.3,
        8192: 91.9,
    }
    return StepCostModel(
        sorted(ladder), ladder, 1.614e-07, 182.0, 1024, floor_counts_step=True
    )


def turn(rid, cached, new):
    """A request with ``cached`` matched tokens and ``new`` tokens to prefill."""
    return NS(
        rid=rid,
        origin_input_ids=range(cached + new),
        output_ids=[],
        prefix_len=cached,
        num_matched_prefix_tokens=cached,
        full_untruncated_fill_ids=range(cached + new),
        needs_host_load_back=lambda: False,
    )


def token_sharer():
    return PrefillChunkSharer(
        min_tokens=1024,
        tree_cache=Cache(),
        prefill_work=lambda r: len(r.origin_input_ids) - r.num_matched_prefix_tokens,
        scan_limit=WAITING_QUEUE_PREFIX_MATCH_MAX,
    )


def cost_sharer(step_limit=8192):
    return PipelineChunkSharer(
        token_sharer(), cost=measured_cost(), step_limit=lambda: step_limit
    )


def limit_of(sharer, prompt, waiting):
    return sharer.chunk_limit(
        chunked_req=prompt,
        waiting_queue=waiting,
        budget=8192,
        page_size=256,
        prefix_matched=True,
    )


def shared_adder(monkeypatch, limit):
    """The real pipeline adder over a core stand-in that takes what the
    adder's budget and the continuing chunk's limit leave, as the core does."""

    def take(self, req, tokens):
        req.extend_len = tokens
        self.can_run_list.append(req)
        self.rem_chunk_tokens -= -(-tokens // self.page_size) * self.page_size

    def chunk(self, req):
        tokens = min(self.rem_chunk_tokens, self.chunked_req_limit or math.inf)
        take(self, req, tokens)
        return req

    def whole(self, *, req, **_):
        tokens = len(req.full_untruncated_fill_ids) - req.prefix_len
        assert -(-tokens // self.page_size) * self.page_size <= self.rem_chunk_tokens
        take(self, req, tokens)
        return AddReqResult.CONTINUE

    monkeypatch.setattr(PrefillAdder, "add_chunked_req", chunk)
    monkeypatch.setattr(PrefillAdder, "add_one_req", whole)
    obj = adder(measured_cost())
    obj.step_limit = obj.rem_chunk_tokens = 8192
    obj.page_size = 256
    obj.chunked_req_limit = limit
    return obj


def step_ms(obj):
    bucket = next(b for b in obj.cost.buckets if b >= obj.step_tokens)
    return obj.cost.step_ms(bucket, obj.step_pairs, obj.step_squares)


def test_behind_a_long_prefix_the_token_sharer_admits_no_one(monkeypatch):
    """What ran live: the token room it reserves is not what binds the step."""
    prompt, short = turn("p", 600_000, 100_000), turn("a", 100_000, 1000)
    limit = limit_of(token_sharer(), prompt, [short])
    obj = shared_adder(monkeypatch, limit)
    obj.add_chunked_req(prompt)
    # The quarter-step floor: two granules, past the target by themselves.
    assert prompt.extend_len == 2048 and step_ms(obj) > 182
    assert obj.add_one_req(short, True, None) == AddReqResult.OTHER
    assert obj.can_run_list == [prompt]


def test_the_chunk_is_cut_to_what_lets_short_turns_join(monkeypatch):
    prompt = turn("p", 600_000, 100_000)
    short, far, tiny = (
        turn("a", 100_000, 1000),
        # Costs more than the step by itself: it waits, and is passed over.
        turn("b", 500_000, 3000),
        turn("c", 20_000, 500),
    )
    sharer = cost_sharer()
    limit = limit_of(sharer, prompt, [short, far, tiny])
    assert limit == 1024
    joins = [sharer.can_join(req=r, rem_chunk_tokens=7168) for r in (short, far, tiny)]
    assert joins == [True, False, True]
    obj = shared_adder(monkeypatch, limit)
    obj.add_chunked_req(prompt)
    assert prompt.extend_len == 1024
    for req in (short, tiny):
        assert obj.add_one_req(req, True, None) == AddReqResult.CONTINUE
    assert obj.can_run_list == [prompt, short, tiny]
    # The prompt advanced, two turns were served, and the step kept its target.
    assert step_ms(obj) <= 182
    # The adder ends the pass at a request that does not fit, so the sharer
    # must not let it through.
    assert obj.add_one_req(far, True, None) == AddReqResult.OTHER


def test_the_prompt_gives_up_only_what_the_joiners_need(monkeypatch):
    prompt, short = turn("p", 0, 500_000), turn("a", 100_000, 1000)
    sharer = cost_sharer()
    assert measured_cost().chunk(0, 500_000, 0, 0.0, 0.0, 8192, 0) == 8192
    limit = limit_of(sharer, prompt, [short])
    # One granule of the pass's tokens for the turn's four pages.
    assert limit == 7168
    obj = shared_adder(monkeypatch, limit)
    obj.add_chunked_req(prompt)
    # Admitted, and with it the pass's token budget is spent.
    assert obj.add_one_req(short, True, None) == AddReqResult.OTHER
    assert obj.can_run_list == [prompt, short]
    assert obj.step_tokens == 8168 and step_ms(obj) <= 182


def test_a_chunk_is_not_cut_for_requests_that_cannot_join():
    prompt = turn("p", 600_000, 100_000)
    sharer = cost_sharer()
    waiting = [
        turn("b", 500_000, 3000),
        # As much left as the prompt: it keeps its queue place.
        turn("d", 0, 100_000),
    ]
    assert limit_of(sharer, prompt, waiting) is None
    assert not any(sharer.can_join(req=r, rem_chunk_tokens=8192) for r in waiting)
    assert limit_of(sharer, prompt, []) is None


def test_the_prompt_keeps_a_granule_of_every_step():
    """Short turns never stop the prompt: the least it keeps is the share
    the token sharer leaves it, in whole granules."""
    prompt = turn("p", 300_000, 100_000)
    waiting = [turn(f"r{i}", 20_000, 900) for i in range(40)]
    sharer = cost_sharer()
    limit = limit_of(sharer, prompt, waiting)
    assert limit == 1024
    joined = [r.rid for r in waiting if sharer.can_join(req=r, rem_chunk_tokens=0)]
    # In queue order, as many as the step target holds beside the granule.
    assert joined == [r.rid for r in waiting[: len(joined)]] and 1 < len(joined) < 8
    # A chunk that is a granule already is not shared out.
    assert limit_of(cost_sharer(step_limit=1024), prompt, waiting) is None


def test_joiners_of_one_pass_do_not_carry_over():
    prompt, short = turn("p", 600_000, 100_000), turn("a", 100_000, 1000)
    sharer = cost_sharer()
    assert limit_of(sharer, prompt, [short]) == 1024
    assert sharer.can_join(req=short, rem_chunk_tokens=7168)
    assert limit_of(sharer, prompt, []) is None
    assert not sharer.can_join(req=short, rem_chunk_tokens=7168)


def test_stages_cut_the_same_chunk():
    """Each stage decides from its own copy of the queue and the model."""
    prompt = turn("p", 450_000, 100_000)
    waiting = [turn(f"r{i}", 30_000 * i, 700 + 300 * i) for i in range(6)]
    views = []
    for _ in range(2):
        sharer = cost_sharer()
        limit = limit_of(sharer, prompt, list(waiting))
        views.append((limit, sorted(sharer._joining)))
    assert views[0] == views[1] and views[0][1]


def test_extension_shares_a_pipeline_step_by_cost():
    base = token_sharer()
    assert SchedulerExtension().prefill_chunk_sharer(base) is base
    extension = TpuSchedulerExtension()
    # No cost model (no pipeline, or fixed chunks): the scheduler's sharer.
    assert extension.prefill_chunk_sharer(base) is base
    extension.chunk_cost = measured_cost()
    # Chunk sharing off stays off.
    assert extension.prefill_chunk_sharer(None) is None
    sharer = extension.prefill_chunk_sharer(base)
    assert isinstance(sharer, PipelineChunkSharer)
    prompt, short = turn("p", 600_000, 100_000), turn("a", 100_000, 1000)
    # The sharer reads the step limit of the pass under way.
    extension.step_limit = 8192
    assert limit_of(sharer, prompt, [short]) == 1024
    extension.step_limit = 1024
    assert limit_of(sharer, prompt, [short]) is None


def test_the_schedule_policy_shares_through_the_pipeline_sharer(monkeypatch):
    """The scheduler's own calls, on a real policy: the cap of the continuing
    chunk, and which waiting requests may try to join the pass."""
    from sglang.srt.managers.schedule_policy import SchedulePolicy
    from sglang.srt.mem_cache.radix_cache import RadixCache
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        policy = SchedulePolicy(
            "fcfs",
            RadixCache.create_simulated(),
            False,
            False,
            False,
            prefill_chunk_share_min_tokens=1024,
        )
        extension = TpuSchedulerExtension()
        extension.chunk_cost, extension.step_limit = measured_cost(), 8192
        # As Scheduler.__init__ does once the policy exists.
        policy._chunk_sharer = extension.prefill_chunk_sharer(policy._chunk_sharer)
        # The policy matched the queue already (the tree's fast match).
        monkeypatch.setattr(policy, "waiting_queue_prefix_matched", lambda queue: True)
        prompt = turn("p", 600_000, 100_000)
        short, far = turn("a", 100_000, 1000), turn("b", 500_000, 3000)
        for req in (short, far):
            req.cache_request_handle = CacheRequestHandle(req.rid, 0)
        limit = policy.continuing_chunk_limit(
            prompt, [far, short], 8192, 256, processed_tokens=0
        )
        assert limit == 1024
        assert policy.fits_shared_chunk(short, 7168)
        assert not policy.fits_shared_chunk(far, 7168)
    finally:
        reset_context()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
