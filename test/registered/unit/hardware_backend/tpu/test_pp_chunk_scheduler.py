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
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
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
from sglang_tpu.pp_chunk_scheduler import (
    TpuPipelinePrefillAdder,
    inflight_max_step_ms,
    lap_record,
    lap_totals,
    launch_shape,
    modeled_ms,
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


class KVHeadroom:
    """Memory budget stand-in: ``tokens`` of KV headroom."""

    def __init__(self, tokens):
        self.tokens = tokens

    def available_chunk_tokens(self, chunk_limit):
        available = min(chunk_limit, self.tokens)
        return available if available > 0 else None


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


def adder(model=None, built=None):
    obj = built
    if obj is None:
        obj = TpuPipelinePrefillAdder.__new__(TpuPipelinePrefillAdder)
        obj.cost = model or cost()
        obj.step_limit = 16384
        obj.step_tokens = obj.step_pairs = obj.step_squares = obj.step_schedule = 0
    obj.rem_chunk_tokens = 16384
    obj.memory_budget = KVHeadroom(1 << 30)
    obj.page_size = 128
    obj.can_run_list = []
    obj.new_chunked_req = None
    obj.chunked_req_limit = None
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
    return NS(
        extend_num_tokens=tokens,
        forward_mode=mode,
        decoding_reqs=decoding_reqs,
        extend_lens=[tokens],
        prefix_lens=[0],
    )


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


def cliff_cost():
    # A 64K prompt with 58,880 tokens cached: at a 100 ms target its first chunk is
    # 5,120 tokens (86.9 ms modeled); 6,144 tokens would take 102.3 ms.
    buckets = [512] + list(range(1024, 8193, 1024))
    ladder = [15.6, 19.4, 28.8, 38.5, 48.6, 59.4, 69.0, 82.0, 91.8]
    return StepCostModel(buckets, dict(zip(buckets, ladder)), 8.755e-8, 100.0, 1024)


def extend_batch(extend_lens, prefix_lens, mode=ForwardMode.EXTEND):
    return NS(forward_mode=mode, extend_lens=extend_lens, prefix_lens=prefix_lens)


def test_inflight_maximum_is_the_slowest_unreturned_prefill_step():
    model = cliff_cost()
    slow = extend_batch([6144], [58880])
    fast = extend_batch([1024, 1024], [0, 0])
    done = extend_batch([7168], [58880])
    decode = extend_batch([1], [90000], mode=ForwardMode.DECODE)
    assert inflight_max_step_ms(
        cost=model,
        mbs=[fast, slow, done, decode, None],
        last_mbs=[None, None, done, None, None],
    ) == pytest.approx(model.step_ms(6144, 6144 * 58880.0, 6144.0**2))
    # The processed slot and the decode batch do not count; nothing in flight is 0.
    assert (
        inflight_max_step_ms(cost=model, mbs=[done, decode], last_mbs=[done, None])
        == 0.0
    )


def _admit_up_to_budget(self, *, req, **_):
    tokens = min(
        len(req.full_untruncated_fill_ids) - req.prefix_len, self.rem_chunk_tokens
    )
    req.extend_end, req.extend_len = req.prefix_len + tokens, tokens
    self.can_run_list.append(req)
    self.rem_chunk_tokens -= tokens
    if tokens < len(req.full_untruncated_fill_ids) - req.prefix_len:
        self.new_chunked_req = req
    return self.budget_state()


@pytest.mark.parametrize(
    "inflight_ms, chunk, filled",
    [(0.0, 5120, 0), (100.0, 5120, 0), (102.4, 6144, 1024)],
)
def test_admission_fills_a_chunk_up_to_the_slowest_step_in_flight(
    monkeypatch, caplog, inflight_ms, chunk, filled
):
    monkeypatch.setattr(PrefillAdder, "add_one_req", _admit_up_to_budget)
    obj = adder(cliff_cost())
    obj.step_limit = obj.rem_chunk_tokens = 8192
    obj.inflight_ms, obj.filled = inflight_ms, 0
    request = req(65536, prefix=58880)
    with caplog.at_level(logging.DEBUG, logger=pp_chunk_scheduler.logger.name):
        obj.add_one_req(request, False, None)
    assert request.extend_len == chunk
    assert obj.step_tokens == chunk
    assert obj.filled == filled
    (record,) = caplog.records
    # Only a filled step logs at INFO.
    assert record.levelno == (logging.INFO if filled else logging.DEBUG)
    assert f"{chunk} tokens" in caplog.text
    assert f"in-flight max {inflight_ms:.2f} ms, filled {filled} tokens" in caplog.text


@pytest.mark.parametrize("decode_tokens, inflight_ms", [(960, 125.0), (896, 118.0)])
def test_fill_never_replaces_the_minimum_progress_granule(
    monkeypatch, decode_tokens, inflight_ms
):
    monkeypatch.setattr(PrefillAdder, "add_one_req", _admit_up_to_budget)
    model = cliff_cost()
    obj = adder(model)
    obj.step_limit = obj.rem_chunk_tokens = 8192
    # Decode tokens already over the target: the planner gives nothing, and the
    # fill could add only 64 or 128 (one page) tokens to reach the next granule.
    obj.step_tokens = decode_tokens
    obj.step_pairs, obj.step_squares = decode_tokens * 1.2e6, float(decode_tokens)
    assert model.step_ms(1024, obj.step_pairs, obj.step_squares) > model.target_ms
    obj.inflight_ms, obj.filled = inflight_ms, 0
    grown = model.fill(
        0, 65536, decode_tokens, obj.step_pairs, obj.step_squares, 0, inflight_ms
    )
    assert grown == 1024 - decode_tokens
    request = req(65536, prefix=0)
    obj.add_one_req(request, False, None)
    assert request.extend_len == 1024
    assert obj.filled == 0


class Loop(SchedulerPPMixin):
    def _retract_batches(self, batches):
        pass


def launch_loop(pp_loop_size):
    loop = Loop()
    loop.pp_loop_size = pp_loop_size
    loop.mbs, loop.last_mbs = [None] * pp_loop_size, [None] * pp_loop_size
    loop.passes = 0
    return loop


def launch(loop, batch):
    """One loop pass: write the pass's slot, then process the next slot, as every
    PP loop does after its launch."""
    size = loop.pp_loop_size
    mb_id, loop.passes = loop.passes % size, loop.passes + 1
    loop.mbs[mb_id] = batch
    nxt = (mb_id + 1) % size
    if loop.mbs[nxt] is not None:
        loop.last_mbs[nxt] = loop.mbs[nxt]


def lap(loop):
    return lap_record(mbs=loop.mbs, last_mbs=loop.last_mbs)


def shape(tokens, prefix):
    return tokens, float(tokens * prefix), float(tokens * tokens)


def test_the_lap_holds_the_other_loop_slots_and_idles_other_passes():
    # pp 8 at async depth 2: ten loop slots, so the lap is the nine launches before this one.
    loop = launch_loop(10)
    for i in range(12):
        launch(loop, extend_batch([5120], [58880 + i]))
    assert sorted(lap(loop)) == [shape(5120, 58880 + i) for i in range(3, 12)]
    # A pass launching nothing and a decode batch are idle.
    launch(loop, None)
    launch(loop, extend_batch([1], [90000], mode=ForwardMode.DECODE))
    model = cliff_cost()
    assert lap_totals(lap(loop), model) == (
        7 * 5120,
        modeled_ms(model, shape(5120, 58880 + 11)),
    )


@pytest.mark.parametrize(
    "mode, priced",
    [
        (ForwardMode.EXTEND, True),
        (ForwardMode.MIXED, True),
        (ForwardMode.DLLM_EXTEND, True),
        (ForwardMode.DECODE, False),
        (ForwardMode.TARGET_VERIFY, False),
        (ForwardMode.IDLE, False),
    ],
)
def test_the_lap_prices_only_prefill_launches(mode, priced):
    # The modes a prefill admission batch carries; a speculative verify step is
    # not one of them, though forward_mode.is_extend() includes it.
    assert launch_shape(extend_batch([4096], [1000], mode=mode)) == (
        shape(4096, 1000) if priced else (0, 0.0, 0.0)
    )


def test_a_processed_batch_leaves_the_lap():
    # Its slot keeps it, still in extend mode, until the slot's next planning
    # filters it; by then it is the launch pp_loop_size passes back.
    loop = launch_loop(3)
    launched = extend_batch([5120], [58880])
    launch(loop, launched)
    launch(loop, None)
    assert lap(loop) == [shape(5120, 58880)]
    launch(loop, None)
    assert loop.last_mbs[0] is launched
    assert lap(loop) == []


def admitted_batch(obj, rows=(), mode=ForwardMode.EXTEND):
    """The batch prepare_for_extend builds from the admitted requests, with
    ``rows`` mixed in as mix_with_running adds them."""
    return NS(
        forward_mode=ForwardMode.MIXED if rows else mode,
        extend_lens=[r.extend_len for r in obj.can_run_list] + [1] * len(rows),
        prefix_lens=[r.prefix_len for r in obj.can_run_list]
        + [len(r.origin_input_ids) + len(r.output_ids) - 1 for r in rows],
    )


@pytest.mark.parametrize(
    "lap_tokens, chunk, filled", [(40960, 6144, 1024), (100000, 5120, 0)]
)
def test_admission_grows_past_the_in_flight_step_when_the_lap_gains(
    monkeypatch, caplog, lap_tokens, chunk, filled
):
    monkeypatch.setattr(PrefillAdder, "add_one_req", _admit_up_to_budget)
    obj = adder(cliff_cost())
    obj.step_limit = obj.rem_chunk_tokens = 8192
    obj.inflight_ms, obj.filled = 101.0, 0
    obj.lap_tokens, obj.lap_ms = lap_tokens, 101.0
    request = req(65536, prefix=58880)
    with caplog.at_level(logging.DEBUG, logger=pp_chunk_scheduler.logger.name):
        obj.add_one_req(request, False, None)
    assert request.extend_len == chunk
    assert obj.filled == filled
    assert (
        f"filled {filled} tokens, lap {lap_tokens} tokens, lap max 101.00 ms"
        in caplog.text
    )


def _continue_up_to_budget(self, req):
    tokens = min(
        len(req.full_untruncated_fill_ids) - req.prefix_len,
        self.rem_chunk_tokens,
        self.chunked_req_limit or self.rem_chunk_tokens,
    )
    req.extend_end, req.extend_len = req.prefix_len + tokens, tokens
    self.can_run_list.append(req)
    self.rem_chunk_tokens -= tokens
    return req if tokens < len(req.full_untruncated_fill_ids) - req.prefix_len else None


def test_lap_growth_of_a_continuation_stays_under_its_chunk_cap(monkeypatch):
    monkeypatch.setattr(PrefillAdder, "add_chunked_req", _continue_up_to_budget)
    obj = adder(cliff_cost())
    obj.step_limit = obj.rem_chunk_tokens = 8192
    obj.inflight_ms, obj.filled = 101.0, 0
    obj.lap_tokens, obj.lap_ms = 40960, 101.0
    # A cap for waiting requests between the fill's 5,120 and the lap's 6,144: growing
    # into it would be cut back to an unaligned, slower chunk, so the lap keeps 5,120.
    obj.chunked_req_limit = 5500
    request = req(65536, prefix=58880)
    obj.add_chunked_req(request)
    assert request.extend_len == 5120
    assert obj.filled == 0


def test_the_lap_and_the_log_price_the_decode_rows(monkeypatch, caplog):
    rows = [req(30001, rid="d0"), req(40001, rid="d1")]

    def parent_init(self, *args, **kwargs):
        self.running_batch = NS(reqs=rows)

    monkeypatch.setattr(PrefillAdder, "__init__", parent_init)
    monkeypatch.setattr(PrefillAdder, "add_one_req", _admit_up_to_budget)
    model = cliff_cost()
    # The adder reserves both running rows' decode tokens in the step.
    obj = adder(
        built=TpuPipelinePrefillAdder(
            num_mixed_decode_tokens=2, cost=model, step_limit=8192
        )
    )
    assert obj.step_tokens == 2
    obj.rem_chunk_tokens = 8192
    with caplog.at_level(logging.DEBUG, logger=pp_chunk_scheduler.logger.name):
        obj.add_one_req(req(65536, prefix=58880), False, None)
    # The log prices the step as admitted, with the reserved rows.
    tokens = obj.step_tokens
    ms = modeled_ms(model, (tokens, obj.step_pairs, obj.step_squares))
    assert f"TPU pipeline step: {tokens} tokens, modeled {ms:.2f} ms" in caplog.text
    chunk = tokens - 2
    # The lap prices the batch as launched: one left prefill-only (logprobs, no
    # decode memory) carries none of the rows; one that mixes a row in carries it.
    for mixed in ((), rows[:1]):
        loop = launch_loop(3)
        launch(loop, admitted_batch(obj, rows=mixed))
        ((lap_tokens, _, _),) = lap(loop)
        assert lap_tokens == chunk + len(mixed)
    alone = model.step_ms(
        next(b for b in model.buckets if b >= chunk), chunk * 58880.0, chunk**2.0
    )
    assert modeled_ms(model, launch_shape(admitted_batch(obj))) == pytest.approx(alone)


def _schedule_batch(bs, **fields):
    """A ScheduleBatch with every list and tensor field filled, as
    test_schedule_batch_out_of_place builds one for mix_with_running."""
    import dataclasses

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    batch = ScheduleBatch(reqs=fields.pop("reqs"))
    batch.spec_algorithm = SpeculativeAlgorithm.NONE
    for field in dataclasses.fields(ScheduleBatch):
        if field.name in fields or field.name == "reqs":
            continue
        annotation = str(field.type)
        if "List" in annotation or "list[" in annotation:
            setattr(batch, field.name, [f"{field.name}-{i}" for i in range(bs)])
        elif "Tensor" in annotation:
            setattr(batch, field.name, torch.arange(bs, dtype=torch.int64))
    for name, value in fields.items():
        setattr(batch, name, value)
    return batch


def test_a_real_mixed_batch_carries_decode_rows_as_the_adder_reserves_them():
    from unittest.mock import patch

    from sglang.srt.managers import schedule_batch

    class Row:
        rid = "d0"
        origin_input_ids = [0] * 30000
        output_ids = [0] * 17
        extend_end = None

        def refresh_fill_ids(self):
            pass

    row = Row()
    chunk = extend_batch([5120], [58880])
    batch = _schedule_batch(
        1,
        reqs=[NS(rid="r")],
        model_config=NS(is_encoder_decoder=False),
        sampling_info=MagicMock(),
        return_logprob=False,
        forward_mode=ForwardMode.EXTEND,
        enable_overlap=False,
        is_prefill_only=True,
        out_cache_loc=torch.arange(5120, dtype=torch.int64),
        prefix_lens=chunk.prefix_lens,
        extend_lens=chunk.extend_lens,
        extend_num_tokens=5120,
        extend_logprob_start_lens=[0],
    )
    running = _schedule_batch(
        1,
        reqs=[row],
        model_config=NS(is_encoder_decoder=False),
        sampling_info=MagicMock(),
        return_logprob=False,
        forward_mode=ForwardMode.DECODE,
        out_cache_loc=torch.arange(1, dtype=torch.int64),
        # prepare_for_decode ran: the row counts this step's token.
        seq_lens_cpu=torch.tensor([30017], dtype=torch.int64),
    )
    settings = NS(mamba=NS(enable_mamba_extra_buffer_lazy=False))
    with patch.object(schedule_batch, "get_exec", return_value=settings):
        batch.mix_with_running(running)
    # The adder reserves a decode row as one token at len(origin) + len(output) - 1.
    reserved = 30000 + 17 - 1
    assert launch_shape(batch) == (
        5121,
        5120.0 * 58880 + reserved,
        5120.0**2 + 1,
    )


def _admit_steps(monkeypatch, pp_rank):
    monkeypatch.setattr(
        pp_chunk_scheduler,
        "get_parallel",
        lambda: NS(pp_rank=pp_rank, tp_rank=0, pp_size=8),
    )

    def launched(tokens, prefix):
        batch = extend_batch([tokens], [prefix])
        batch.extend_num_tokens, batch.decoding_reqs = tokens, None
        return batch

    extension = TpuSchedulerExtension()
    extension.chunk_cost, extension.chunk_spread = cliff_cost(), 1.0
    extension.chunked_prefill_size = 16384
    # Another request's step, launched the pass before, stays in flight at about
    # 100.8 ms: over the target, below 6,144 tokens' 102.3 ms. A long waiting
    # prompt saturates the step limit.
    loop = launch_loop(9)
    loop.mbs[0], loop.passes = launched(6144, 56000), 1
    steps = []
    for step in range(4):
        adder_cls, kwargs = extension.prefill_adder_options(
            PrefillAdder,
            waiting_queue=[req(131072, rid="w")],
            chunked_req=None,
            mbs=loop.mbs,
            last_mbs=loop.last_mbs,
            tree_cache=Cache(),
        )
        if step == 2:
            launch(loop, None)  # a pass that launches nothing
            steps.append(None)
            continue
        obj = adder(built=adder_cls(**kwargs))
        obj.rem_chunk_tokens = 8192
        # The first request's shorter prefix lets the fill reach 6,144 tokens at the
        # in-flight step's time, which puts a second step that slow into the lap.
        prefix = 56000 if step == 0 else 58880
        request = req(65536, prefix=prefix)
        obj.add_one_req(request, False, None)
        steps.append(request.extend_len)
        launch(loop, launched(request.extend_len, prefix))
    return steps


def test_every_rank_grows_the_same_steps_from_the_same_launches(monkeypatch):
    monkeypatch.setattr(PrefillAdder, "add_one_req", _admit_up_to_budget)
    # A parent taking no arguments: a key the adder does not take raises.
    monkeypatch.setattr(
        PrefillAdder, "__init__", lambda self: setattr(self, "running_batch", None)
    )
    # For the 58,880-token prefix the fill keeps 5,120 under the in-flight step; with
    # the 6,144-token steps in the lap, the lap grows them to 6,144.
    assert _admit_steps(monkeypatch, 0) == [6144, 6144, None, 6144]
    assert _admit_steps(monkeypatch, 3) == [6144, 6144, None, 6144]


@pytest.mark.parametrize("clamp", ["chunk budget", "KV headroom"])
def test_lap_growth_stays_within_the_request_chunk_budget(monkeypatch, clamp):
    monkeypatch.setattr(PrefillAdder, "add_one_req", _admit_up_to_budget)
    # Buckets coarser than the granule: 5,120 tokens pay the 8,192 bucket.
    buckets = [1024, 2048, 4096, 8192]
    model = StepCostModel(
        buckets, dict(zip(buckets, [19.4, 28.8, 48.6, 91.8])), 8.755e-8, 100.0, 1024
    )
    obj = adder(model)
    obj.step_limit = 8192
    obj.inflight_ms, obj.filled = 100.5, 0
    obj.lap_tokens, obj.lap_ms = 28672, 100.5
    # Unclamped, the lap would take 8,192 tokens; a 5,120-token clamp would cut
    # that below the rate of the planner's 4,096, so the step keeps 4,096.
    assert model.lap_fill(24576, 60000, 0, 0.0, 0.0, 4096, 100.5, 28672, 100.5) == 8192
    if clamp == "chunk budget":
        obj.rem_chunk_tokens = 5120
    else:
        obj.rem_chunk_tokens = 8192
        obj.memory_budget = KVHeadroom(5120)
    request = req(65536, prefix=24576)
    obj.add_one_req(request, False, None)
    assert request.extend_len == 4096
    assert obj.filled == 0


def test_every_pp_loop_keeps_the_slots_the_lap_reads():
    # lap_record reads the slots: each loop plans, then writes the pass's batch
    # (None included) into its slot, then records the next slot as processed.
    # test_pp_lap_record_loop.py runs event_loop_pp; this covers the P/D loops.
    import inspect

    from sglang.srt.managers.scheduler import Scheduler

    for loop, plan in (
        (SchedulerPPMixin.event_loop_pp, "self.get_next_batch_to_run("),
        (SchedulerPPMixin.event_loop_pp_disagg_prefill, "self.get_new_batch_prefill("),
        (
            SchedulerPPMixin.event_loop_pp_disagg_decode,
            "self.get_next_disagg_decode_batch_to_run(",
        ),
    ):
        source = inspect.getsource(loop)
        order = [
            source.index(plan),
            source.index("self.mbs[mb_id] = batch"),
            source.index("self.last_mbs[next_mb_id] = self.mbs[next_mb_id]"),
        ]
        assert order == sorted(order), loop.__name__
        assert source.count("self.mbs[mb_id] = batch") == 1, loop.__name__
    # Admission hands the extension the slots the loops keep.
    admission = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
    assert "self.scheduler_extension.prefill_adder_options(" in admission
    assert "mbs=self.mbs if get_parallel().pp_size > 1" in admission
    assert "last_mbs=self.last_mbs if get_parallel().pp_size > 1" in admission
    assert "**adder_kwargs," in admission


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
    assert kwargs == {
        "cost": extension.chunk_cost,
        "step_limit": 2048,
        "inflight_ms": 0.0,
        "lap_tokens": 0,
        "lap_ms": 0.0,
    }
    assert options([request])[1]["step_limit"] == 2048
    assert len(tree_cache.limits) == 1
    assert set(extension.cached_prefix) == {request.rid}
    flying = [batch(16384) for _ in range(7)]
    in_flight = options([request], mbs=flying + [None], last_mbs=[None] * 8)
    assert in_flight[1]["step_limit"] == 16384
    # The fills read the same in-flight slots as the step limit.
    full_step = modeled_ms(extension.chunk_cost, launch_shape(flying[0]))
    assert in_flight[1]["inflight_ms"] == pytest.approx(full_step)
    assert in_flight[1]["lap_tokens"] == 7 * 16384
    assert in_flight[1]["lap_ms"] == pytest.approx(full_step)
    processed = options([request], mbs=flying, last_mbs=flying)
    assert processed[1]["step_limit"] == 2048
    assert processed[1]["inflight_ms"] == processed[1]["lap_tokens"] == 0
    # The agreed spread splits the same in-flight work over twice the steps.
    extension.chunk_spread = 2.0
    in_flight = options([request], mbs=flying + [None], last_mbs=[None] * 8)
    assert in_flight[1]["step_limit"] == 8192
    options([])
    assert extension.cached_prefix == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
