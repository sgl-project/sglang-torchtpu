"""Unit tests for the P/D prefill host-load deferral
(sglang_tpu/prefill_defer_host_loads.py, SGLANG_TPU_PREFILL_DEFER_HOST_LOADS).

A real ``UnifiedRadixCache`` on CPU with the write_back copy-ahead window and a fake
raiden controller whose D2H futures complete only when the test says so (the harness
of test_hicache_write_back_copy_ahead.py), a real ``PrefillBudget``, and for the
admission hook a real ``PrefillAdder`` and ``Req``. Covers: a load that must make
room is passed over and its room is made with no blocking wait and nothing leaving
the device before the reduced ack; a load whose room is free is not touched; the
bound on passes; the retry of a pass that admitted nothing; queue order of the room;
the counters; that nothing exists with the switch off; and the unified pool's
read-only room test against what its ``prepare_load_back`` then does.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator, swa
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    EvictResult,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of
from sglang_tpu import hicache_write_back_copy_ahead as copy_ahead_module
from sglang_tpu import prefill_defer_host_loads as defer_module
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hicache_write_back_copy_ahead import WriteBackCopyAhead
from sglang_tpu.prefill_defer_host_loads import (
    HostLoadDeferral,
    attach_host_load_deferral,
    deferral_unsupported_reason,
)
from sglang_tpu.raiden_transfer import NOOP_EVENT
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    TpuDMAHybridCacheController,
)
from sglang_tpu.unified_kv_pool import (
    AttnLayerSpec,
    TpuUnifiedSWAKVPool,
    TpuUnifiedSWATokenToKVPoolAllocator,
)

FULL = ComponentType.FULL
KV_SIZE = 64


class _FakeFuture:
    """A raiden D2H future: ready when the test says, and a blocking wait is counted."""

    def __init__(self, waits: list):
        self.ready = False
        self._waits = waits

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        if not self.ready:
            self._waits.append(self)
            self.ready = True


class _FakeFence:
    """The KV free fence surface a tree free and free-ahead touch."""

    def __init__(self):
        self.writes_running = True

    def no_running_forward_writes(self, write_horizon) -> bool:
        return not self.writes_running

    @contextmanager
    def freeing_values_written_before(self, write_horizon):
        yield

    @contextmanager
    def forward_write_target(self):
        yield


class _FakeHostPool:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.used = 0

    def available_size(self) -> int:
        return self.capacity - self.used

    def alloc(self, num_tokens: int):
        if num_tokens > self.available_size():
            return None
        indices = torch.arange(self.used, self.used + num_tokens, dtype=torch.int64)
        self.used += num_tokens
        return indices

    def free(self, indices) -> None:
        self.used -= len(indices)

    def clear(self) -> None:
        self.used = 0


class _FakeRaidenController(TpuDMAHybridCacheController):
    """The controller surface the cache's backup and ack paths touch."""

    def __init__(self, *, host_capacity: int):
        self.write_policy = "write_back"
        self.host = _FakeHostPool(host_capacity)
        self.mem_pool_host = SimpleNamespace(
            anchor_entry=SimpleNamespace(
                host_pool=SimpleNamespace(shared_allocation_domain=None),
                host_evict_fn=None,
            ),
            available_size=self.host.available_size,
            clear=self.host.clear,
        )
        self.write_queue: list = []
        self.ack_write_queue: list = []
        self.ack_load_queue: list = []
        self.extra_host_mem_release_queues: dict = {}
        self.waits: list = []

    def write(
        self, device_indices, priority=None, node_id=-1, extra_pools=None, flush=True
    ):
        host_indices = self.host.alloc(len(device_indices))
        if host_indices is None:
            return None
        self.write_queue.append((host_indices, device_indices, node_id))
        if flush:
            self.start_writing()
        return host_indices

    def start_writing(self) -> None:
        if not self.write_queue:
            return
        node_ids = [node_id for _, _, node_id in self.write_queue]
        num_tokens = sum(len(d) for _, d, _ in self.write_queue)
        self.write_queue.clear()
        self.ack_write_queue.append(
            HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=_FakeFuture(self.waits),
                node_ids=node_ids,
                num_tokens=num_tokens,
            )
        )

    def land_all(self) -> None:
        for ack in self.ack_write_queue:
            ack.finish_event.ready = True

    def reset(self) -> None:
        self.write_queue.clear()
        self.ack_write_queue.clear()


def _build_cache() -> tuple[UnifiedRadixCache, TokenToKVPoolAllocator]:
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=1))
    req_to_token_pool = ReqToTokenPool(
        size=8, max_context_len=128, device="cpu", enable_memory_saver=False
    )
    kv_pool = MHATokenToKVPool(
        size=KV_SIZE,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=KV_SIZE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=1,
        tree_slots=tree_slots_of((FULL,)),
        tree_core_backend="python",
    )
    return UnifiedRadixCache(params), allocator


def _attach_write_back(
    cache: UnifiedRadixCache, *, copy_ahead_tokens: int = 16
) -> _FakeRaidenController:
    controller = _FakeRaidenController(host_capacity=KV_SIZE)
    cache.cache_controller = controller
    # Host frees reach the fake pool, so host eviction makes room again.
    cache.components[FULL]._full_kv_pool_host = controller.host
    cache.host_pool_group = SimpleNamespace(
        free=lambda indices, pool=None: controller.host.free(indices),
        get_pool=lambda pool: controller.host if pool == PoolName.KV else None,
    )
    cache.tree_core.set_hicache_enabled()
    cache.tree_core.is_write_back = True
    cache.is_write_back = True
    cache._write_back_copy_ahead = WriteBackCopyAhead(
        cache=cache, copy_ahead_tokens=copy_ahead_tokens
    )
    return controller


def _insert(cache: UnifiedRadixCache, allocator, tokens: list[int]) -> int:
    value = allocator.alloc(len(tokens))
    assert value is not None
    cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=value))
    match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
    return match.last_device_node


def _node(cache: UnifiedRadixCache, node_id: int):
    return cache.tree_core.node_by_id(node_id)


def _install_copy_ahead(test: CustomTestCase) -> None:
    """The copy-ahead hooks on ``UnifiedRadixCache`` for one test."""
    names = (
        "init_hicache",
        "_evict",
        "check_hicache_events",
        "_finish_write_through_ack",
        "writing_check",
        "backup_node_for_write_back",
    )
    originals = {name: getattr(UnifiedRadixCache, name) for name in names}
    had_attr = "_write_back_copy_ahead" in vars(UnifiedRadixCache)
    had_poll = "poll_free_ahead_while_waiting" in vars(UnifiedRadixCache)

    def restore():
        for name, value in originals.items():
            setattr(UnifiedRadixCache, name, value)
        if not had_attr:
            del UnifiedRadixCache._write_back_copy_ahead
        if not had_poll:
            del UnifiedRadixCache.poll_free_ahead_while_waiting

    test.addCleanup(restore)
    copy_ahead_module.install(cache_cls=UnifiedRadixCache)


def _stub_adder(cache, allocator, *, can_run_list=None):
    """What ``should_defer_load`` reads of a ``PrefillAdder``, over a real budget."""
    return SimpleNamespace(
        memory_budget=PrefillBudget(allocator, cache),
        page_size=1,
        kv_shard_scratch_spec=None,
        prefill_delayer_single_pass=None,
        can_run_list=[] if can_run_list is None else can_run_list,
    )


def _req(rid: str):
    return SimpleNamespace(rid=rid)


# The budget the adder hands prepare_load_back; the pools-of-their-own path reads
# only the load's own tokens.
_BUDGET = dict(
    state_slots=0,
    request_rows=0,
    full_tokens=0,
    extend_input_len=4,
    max_new_tokens=1,
    window_host_hit_lengths={},
    chunk_limit=None,
)


class TestHostLoadDeferral(CustomTestCase):
    """A queued request whose host load must make room is passed over, and the room
    is made by the copy-ahead window and the free-ahead walk without a wait."""

    def setUp(self):
        _install_copy_ahead(self)

    def _full_device(self, *, free: int = 4, max_passes: int = 4):
        """Seven device-only leaves of 8 tokens and one that leaves ``free`` tokens
        free; no copy is issued yet."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache)
        nodes = [_insert(cache, allocator, [i + 1] * 8) for i in range(7)]
        if free < 8:
            nodes.append(_insert(cache, allocator, [9] * (8 - free)))
        self.assertEqual(allocator.available_size(), free)
        deferral = HostLoadDeferral(
            cache=cache,
            copy_ahead=cache._write_back_copy_ahead,
            max_passes=max_passes,
        )
        return cache, allocator, controller, nodes, deferral

    @staticmethod
    def _evicted(cache, nodes) -> list:
        return [n for n in nodes if _node(cache, n).evicted]

    def _defer(self, deferral, adder, req, *, tokens: int = 8) -> bool:
        return deferral.should_defer_load(
            adder, req, load_budget=dict(_BUDGET), host_load_tokens=tokens
        )

    def test_a_load_with_room_free_is_not_passed_over_and_nothing_moves(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=8)
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()

        self.assertFalse(self._defer(deferral, adder, _req("x")))

        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 0)
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())
        self.assertEqual(controller.ack_write_queue, [])
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(deferral.stats.ready, 1)

    def test_room_is_made_without_a_wait_and_only_after_the_reduced_ack(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        x = _req("x")

        # Pass 1: 8 tokens to load, 4 free, the next victims have no host copy.
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, x))
        self.assertTrue(deferral.take_deferred(x))
        self.assertFalse(deferral.take_deferred(x))
        deferral.end_pass([], [x])

        # Its room is asked for and the victims' copies are issued, unwaited; no
        # page left the device.
        self.assertEqual(copy_ahead.room_demand_tokens, 8)
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
        self.assertEqual(len(controller.ack_write_queue), 1)
        self.assertEqual(controller.waits, [])
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(allocator.available_size(), 4)

        # The copies land on this rank; without the poll's reduced count nothing
        # may leave (the walk itself reaps nothing).
        controller.land_all()
        self.assertEqual(copy_ahead.free_ahead(), 0)
        self.assertEqual(self._evicted(cache, nodes), [])

        # The next step's HiCache poll reaps the acks and demotes for the room, in
        # eviction order and no further than the room.
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), nodes[:1])
        self.assertEqual(allocator.available_size(), 12)
        for node_id in nodes[:1]:
            self.assertTrue(cache.tree_core.is_backuped(node_id))

        # Pass 2: the room is free, the request takes the unmodified path.
        deferral.begin_pass()
        self.assertEqual(copy_ahead.room_demand_tokens, 0)
        self.assertFalse(self._defer(deferral, adder, x))
        self.assertFalse(deferral.take_deferred(x))
        deferral.end_pass([x], [x])
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(controller.waits, [])
        stats = deferral.stats
        self.assertEqual((stats.requests, stats.deferrals, stats.admitted), (1, 1, 1))
        self.assertEqual((stats.admitted_passes, stats.admitted_batches), (1, 0))

    def test_acked_victims_leave_at_once_and_the_request_is_not_passed_over(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        # The window's copies were made and acknowledged in earlier steps.
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [])
        adder = _stub_adder(cache, allocator)

        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x")))

        self.assertEqual(self._evicted(cache, nodes), nodes[:1])
        self.assertEqual(deferral.stats.made_ready, 1)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(controller.waits, [])

    def test_a_locked_victim_and_one_the_fence_would_hold_stay(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        adder = _stub_adder(cache, allocator)

        # A running or queued request locks the first victim: the walk takes the
        # next one, never the locked node.
        lock = cache.inc_lock_ref(nodes[0]).to_dec_params()
        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x")))
        self.assertEqual(self._evicted(cache, nodes), nodes[1:2])
        cache.dec_lock_ref(nodes[0], lock)

        # A victim a running forward may still write stays, and the request waits.
        allocator.alloc(8)
        allocator.kv_free_fence = _FakeFence()
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, _req("y")))
        self.assertEqual(self._evicted(cache, nodes), nodes[1:2])
        self.assertEqual(controller.waits, [])

    def test_a_request_is_passed_over_in_at_most_max_passes_passes(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, max_passes=3
        )
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        passed_over = []
        # The copies never land: the room is never free.
        for _ in range(6):
            deferral.begin_pass()
            passed_over.append(self._defer(deferral, adder, x))
            deferral.take_deferred(x)
            deferral.end_pass([], [x])

        self.assertEqual(passed_over, [True, True, True, False, False, False])
        self.assertEqual(deferral.stats.expired, 1)
        self.assertEqual(deferral.stats.deferrals, 3)
        self.assertEqual(controller.waits, [])
        # Still queued: it stays known, so it is never passed over again.
        self.assertEqual(deferral.num_pending, 1)

    def test_max_passes_zero_never_passes_over(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, max_passes=0
        )
        deferral.begin_pass()
        self.assertFalse(
            self._defer(deferral, _stub_adder(cache, allocator), _req("x"))
        )
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())

    def test_a_pass_that_admits_nothing_takes_the_passed_over_requests_again(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x, y, z = _req("x"), _req("y"), _req("z")

        # The scheduler's admission loop: z needs no host load and is refused.
        deferral.begin_pass()
        seen = []
        for req in deferral.with_retry([x, y, z], adder):
            seen.append(req.rid)
            if req is z:
                continue
            if self._defer(deferral, adder, req):
                self.assertTrue(deferral.take_deferred(req))
                continue
            # The unmodified path (which may wait) admits it.
            adder.can_run_list.append(req)
        deferral.end_pass(adder.can_run_list, [x, y, z])

        # Nothing else could run, so x and y were taken again, in queue order,
        # and not passed over the second time.
        self.assertEqual(seen, ["x", "y", "z", "x", "y"])
        self.assertEqual(adder.can_run_list, [x, y])
        self.assertEqual(deferral.stats.retried, 1)
        self.assertEqual(deferral.num_pending, 0)

    def test_a_pass_that_admits_another_request_does_not_retry(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x, z = _req("x"), _req("z")

        deferral.begin_pass()
        seen = []
        for req in deferral.with_retry([x, z], adder):
            seen.append(req.rid)
            if req is x and self._defer(deferral, adder, req):
                self.assertTrue(deferral.take_deferred(req))
                continue
            adder.can_run_list.append(req)
        deferral.end_pass(adder.can_run_list, [x, z])

        # z ran in the batch x would have held; x stays queued, known and counted.
        self.assertEqual(seen, ["x", "z"])
        self.assertEqual(adder.can_run_list, [z])
        self.assertEqual(deferral.stats.retried, 0)
        self.assertEqual(deferral.num_pending, 1)
        self.assertEqual(deferral.stats.batches_while_pending, 1)

    def test_only_the_oldest_passed_over_request_asks_for_room(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)

        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, _req("x"), tokens=8))
        with patch.object(copy_ahead, "refill", wraps=copy_ahead.refill) as refill:
            self.assertTrue(self._defer(deferral, adder, _req("y"), tokens=24))
            refill.assert_not_called()

        # The room is x's; y's larger need does not widen it while x waits.
        self.assertEqual(copy_ahead.room_demand_tokens, 8)

    def test_the_room_is_dropped_when_the_request_is_not_passed_over_again(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, x))
        deferral.end_pass([], [x])
        self.assertEqual(copy_ahead.room_demand_tokens, 8)

        # x was aborted: the next pass does not reach it.
        deferral.begin_pass()
        deferral.end_pass([], [])

        self.assertEqual(copy_ahead.room_demand_tokens, 0)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(deferral.stats.left_queue, 1)
        # With no demand and no reserve the poll demotes nothing.
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [])

    def test_batches_formed_while_a_request_waits_are_counted(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x, z = _req("x"), _req("z")
        for _ in range(2):
            deferral.begin_pass()
            self.assertTrue(self._defer(deferral, adder, x))
            deferral.take_deferred(x)
            deferral.end_pass([z], [x, z])
        # A pass that forms no batch counts toward the bound, not as a batch.
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, x))
        deferral.end_pass([], [x])
        controller.land_all()
        cache.check_hicache_events()
        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, x))
        deferral.end_pass([x], [x])

        stats = deferral.stats
        self.assertEqual(stats.batches, 3)
        self.assertEqual(stats.batches_while_pending, 2)
        self.assertEqual((stats.admitted, stats.admitted_batches), (1, 2))
        self.assertEqual((stats.admitted_passes, stats.max_batches), (3, 2))

    def test_candidates_the_adder_has_already_recorded_are_not_passed_over(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        for field in ("kv_shard_scratch_spec", "prefill_delayer_single_pass"):
            adder = _stub_adder(cache, allocator)
            setattr(adder, field, object())
            deferral.begin_pass()
            self.assertFalse(self._defer(deferral, adder, _req(field)))
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())

    def test_a_budget_that_reclaims_by_its_own_rules_is_left_alone(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)

        class _OwnReclaim(PrefillBudget):
            def prepare_load_back(self, **kwargs) -> bool:
                return True

        adder = _stub_adder(cache, allocator)
        adder.memory_budget = _OwnReclaim(allocator, cache)
        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x")))
        self.assertEqual(deferral.stats.unsupported, 1)
        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 0)

    def test_the_diag_line_is_printed_on_the_log_rank_only(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        for on_log_rank in (False, True):
            deferral.begin_pass()
            self._defer(deferral, adder, x)
            deferral.stats.since -= 2 * defer_module._STATS_LOG_INTERVAL_S
            on_rank = patch.object(
                defer_module, "logs_on_this_rank", return_value=on_log_rank
            )
            with on_rank, patch.object(defer_module.logger, "info") as info:
                deferral.end_pass([], [x])
            self.assertEqual(info.call_count, int(on_log_rank))
            # The window restarts either way.
            self.assertEqual(deferral.stats.deferrals, 0)
        line = info.call_args.args[0] % info.call_args.args[1:]
        self.assertIn("Prefill defer diag over", line)
        self.assertIn("requests deferred 0 in 1 deferrals", line)
        self.assertIn("pending now 1", line)


class TestRoomDemandOnCopyAhead(CustomTestCase):
    """``WriteBackCopyAhead.room_demand_tokens``: a window and a free-ahead target
    for one request; 0 leaves both as they were."""

    def setUp(self):
        _install_copy_ahead(self)

    def _cache(self, *, copy_ahead_tokens: int):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, copy_ahead_tokens=copy_ahead_tokens)
        nodes = [_insert(cache, allocator, [i + 1] * 8) for i in range(7)]
        return cache, allocator, controller, nodes

    def test_the_window_covers_the_room_still_to_be_freed(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=8)
        copy_ahead = cache._write_back_copy_ahead
        # 8 free; a load that needs 32 has 24 still to free: three victims.
        copy_ahead.room_demand_tokens = 32

        cache.check_hicache_events()

        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:3]))
        self.assertEqual(controller.waits, [])
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual([n for n in nodes if _node(cache, n).evicted], nodes[:3])
        self.assertEqual(allocator.available_size(), 32)
        # The room is free: the window is its own size again.
        cache.check_hicache_events()
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[3:4]))

    def test_no_demand_keeps_the_window_and_demotes_nothing(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=8)
        copy_ahead = cache._write_back_copy_ahead
        self.assertEqual(copy_ahead.room_demand_tokens, 0)
        self.assertEqual(copy_ahead.free_target_tokens(), 0)

        with patch.object(
            copy_ahead, "free_ahead", wraps=copy_ahead.free_ahead
        ) as walk:
            cache.check_hicache_events()
            controller.land_all()
            cache.check_hicache_events()
        walk.assert_not_called()
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual([n for n in nodes if _node(cache, n).evicted], [])
        self.assertTrue(cache.tree_core.is_backuped(nodes[0]))
        self.assertFalse(cache.tree_core.is_backuped(nodes[1]))

    def test_the_larger_of_the_reserve_and_the_room_is_kept_free(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=16)
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.free_ahead_tokens = 16
        copy_ahead.room_demand_tokens = 12
        self.assertEqual(copy_ahead.free_target_tokens(), 16)
        copy_ahead.room_demand_tokens = 24
        self.assertEqual(copy_ahead.free_target_tokens(), 24)


class TestAdmissionHook(CustomTestCase):
    """``PrefillAdder.add_one_req`` asks the deferral just before the budget's
    ``prepare_load_back``, and a passed-over request has taken nothing."""

    def setUp(self):
        _install_copy_ahead(self)

    def _host_only_prefix(self):
        """A cache whose [1] * 8 prefix is on host only, and a request extending it."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache)
        prefix = _insert(cache, allocator, [1] * 8)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        cache.evict(EvictParams(num_tokens=8))
        self.assertTrue(_node(cache, prefix).evicted)
        req = Req(
            rid="host-hit",
            origin_input_text="",
            origin_input_ids=array("q", [1] * 8 + [7] * 4),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (0, 8))
        adder = PrefillAdder(
            page_size=1,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=100,
            rem_chunk_tokens=None,
        )
        return cache, allocator, controller, prefix, req, adder

    def test_without_a_deferral_the_adder_has_none(self):
        self.assertIsNone(PrefillAdder.host_load_deferral)

    def test_a_passed_over_request_takes_nothing_and_ends_no_pass(self):
        cache, allocator, controller, prefix, req, adder = self._host_only_prefix()
        free = allocator.available_size()
        deferral = Mock()
        deferral.should_defer_load.return_value = True
        adder.host_load_deferral = deferral

        with patch.object(
            adder.memory_budget, "prepare_load_back", return_value=False
        ) as prepare:
            result = adder.add_one_req(req, False, None)

        self.assertIs(result, AddReqResult.OTHER)
        prepare.assert_not_called()
        deferral.should_defer_load.assert_called_once()
        args, kwargs = deferral.should_defer_load.call_args
        self.assertEqual(args, (adder, req))
        self.assertEqual(kwargs["host_load_tokens"], 8)
        self.assertEqual(kwargs["load_budget"]["extend_input_len"], 4)
        # Nothing loaded, allocated, locked or admitted.
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(req.host_loaded_length, 0)
        self.assertEqual(req.prefix_len, 0)
        self.assertEqual(allocator.available_size(), free)
        self.assertEqual(cache.ongoing_load_back, {})
        self.assertTrue(_node(cache, prefix).evicted)
        self.assertTrue(
            all(cd.lock_ref == 0 for cd in _node(cache, prefix).component_data)
        )

    def test_a_request_not_passed_over_reaches_the_unmodified_path(self):
        cache, allocator, controller, prefix, req, adder = self._host_only_prefix()
        deferral = Mock()
        deferral.should_defer_load.return_value = False
        adder.host_load_deferral = deferral

        with patch.object(
            adder.memory_budget, "prepare_load_back", return_value=False
        ) as prepare:
            result = adder.add_one_req(req, False, None)

        deferral.should_defer_load.assert_called_once()
        prepare.assert_called_once()
        self.assertIs(result, AddReqResult.NO_TOKEN)

    def test_the_real_deferral_passes_over_a_load_that_must_evict(self):
        cache, allocator, controller, prefix, req, adder = self._host_only_prefix()
        # Fill the device: 4 tokens stay free, the load needs 8.
        nodes = [_insert(cache, allocator, [i + 2] * 8) for i in range(7)]
        nodes.append(_insert(cache, allocator, [9] * 4))
        self.assertEqual(allocator.available_size(), 4)
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (0, 8))
        deferral = HostLoadDeferral(
            cache=cache, copy_ahead=cache._write_back_copy_ahead, max_passes=4
        )
        deferral.begin_pass()
        adder.host_load_deferral = deferral

        with patch.object(
            adder.memory_budget, "prepare_load_back", return_value=False
        ) as prepare:
            result = adder.add_one_req(req, False, None)

        self.assertIs(result, AddReqResult.OTHER)
        prepare.assert_not_called()
        self.assertTrue(deferral.take_deferred(req))
        # The victims' copies are in flight, nobody waited, nothing left the device.
        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 8)
        self.assertEqual(len(cache._write_back_copy_ahead.pending_node_ids), 2)
        self.assertEqual(controller.waits, [])
        self.assertEqual([n for n in nodes if _node(cache, n).evicted], [])


class TestAttach(CustomTestCase):
    def _scheduler(self, *, copy_ahead=True, mode=DisaggregationMode.PREFILL):
        cache, allocator = _build_cache()
        _attach_write_back(cache)
        if not copy_ahead:
            cache._write_back_copy_ahead = None
        allocator.kv_free_fence = _FakeFence()
        return SimpleNamespace(disaggregation_mode=mode, tree_cache=cache)

    def test_switch_off_attaches_nothing_and_reads_nothing(self):
        with tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS.override(False):
            # An object with no attribute at all: off never looks at the scheduler.
            self.assertIsNone(attach_host_load_deferral(object()))
        self.assertFalse(tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS.get())

    def test_switch_on_attaches_with_the_bound_of_the_env_var(self):
        with tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS.override(True):
            deferral = attach_host_load_deferral(self._scheduler())
            self.assertIsInstance(deferral, HostLoadDeferral)
            self.assertEqual(deferral.max_passes, 4)
            with tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS_MAX_PASSES.override(2):
                self.assertEqual(
                    attach_host_load_deferral(self._scheduler()).max_passes, 2
                )

    def test_engines_it_does_not_support_get_none(self):
        with tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS.override(True):
            self.assertIsNone(
                attach_host_load_deferral(self._scheduler(copy_ahead=False))
            )
            self.assertIsNone(
                attach_host_load_deferral(
                    self._scheduler(mode=DisaggregationMode.DECODE)
                )
            )
            scheduler = self._scheduler()
            scheduler.tree_cache.token_to_kv_pool_allocator.kv_free_fence = None
            self.assertIn("KV free fence", deferral_unsupported_reason(scheduler))
            self.assertIsNone(attach_host_load_deferral(scheduler))


class _RecordingTree:
    """What the unified pool's reclaim and budget read of a tree cache."""

    sliding_window_size = 8

    def __init__(self):
        self.evictions = []

    def supports_prefix_sharing(self) -> bool:
        return True

    def evict(self, params):
        self.evictions.append(params)
        return EvictResult()


class TestUnifiedPoolLoadBackRoom(unittest.TestCase):
    """The unified pool's read-only room test says what its ``prepare_load_back``
    then does: no eviction when ready, an eviction when shared pages are short."""

    def setUp(self):
        for p in (
            patch.object(swa, "_is_tpu", True),
            patch.object(
                swa,
                "TpuPagedTokenToKVPoolAllocator",
                TpuPagedTokenToKVPoolAllocator,
                create=True,
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _allocator(self, total_pages: int = 24, page_size: int = 4):
        # 2 Full + 8 SWA layers: 4 SWA page ids per SWA page, 1 per Full page.
        size = total_pages * page_size
        pool = TpuUnifiedSWAKVPool(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            full=AttnLayerSpec(head_num=2, head_dim=256, layer_ids=(4, 9)),
            swa=AttnLayerSpec(
                head_num=2, head_dim=256, layer_ids=(0, 1, 2, 3, 5, 6, 7, 8)
            ),
            device="cpu",
        )
        return TpuUnifiedSWATokenToKVPoolAllocator(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=pool,
            need_sort=False,
        )

    def test_room_counts_shared_page_ids_and_free_pages_the_fence_does_not_hold(self):
        alloc = self._allocator()
        self.assertEqual(alloc._free_page_count(), 24)
        # 4 Full pages + 2 SWA pages: 4 + 4 * 2 = 12 page ids.
        room = alloc.load_back_room(16, 8, load_full_tokens=8, load_swa_tokens=4)
        self.assertEqual(room, (48, True))
        # More page ids than are free: the reclaim would evict.
        self.assertEqual(
            alloc.load_back_room(40, 16, load_full_tokens=8, load_swa_tokens=4),
            (104, False),
        )

        # 20 of the 24 pages were freed under a running forward: the reclaim sees
        # them as available, but the load's copy targets (2 + 4 page ids) may not
        # be taken from them.
        store = alloc._page_store
        held, store.free_pages = store.free_pages[:20], store.free_pages[20:]
        store.held_pages.push(1, held)
        self.assertEqual(alloc._free_page_count(), 24)
        self.assertEqual(store.unheld_free_pages(), 4)
        self.assertEqual(
            alloc.load_back_room(16, 8, load_full_tokens=8, load_swa_tokens=4),
            (48, False),
        )
        self.assertEqual(
            alloc.load_back_room(16, 8, load_full_tokens=8, load_swa_tokens=0),
            (48, True),
        )

    def test_the_budget_reads_what_its_prepare_load_back_reclaims_for(self):
        alloc = self._allocator()
        tree = _RecordingTree()
        budget = alloc.create_prefill_budget(tree, num_mixed_decode_tokens=0)
        load_budget = dict(
            state_slots=0,
            request_rows=0,
            full_tokens=16,
            extend_input_len=4,
            max_new_tokens=1,
            window_host_hit_lengths={},
            chunk_limit=None,
        )

        target, ready = budget.load_back_room(host_load_tokens=8, **load_budget)
        self.assertTrue(ready)
        self.assertLessEqual(target, alloc.full_available_size())
        self.assertTrue(budget.prepare_load_back(**load_budget))
        self.assertEqual(tree.evictions, [])

        # Take pages until the same demand is short of shared page ids.
        taken = alloc.full_attn_allocator.alloc(
            alloc.full_available_size() - target + alloc.page_size
        )
        self.assertIsNotNone(taken)
        self.assertEqual(
            budget.load_back_room(host_load_tokens=8, **load_budget), (target, False)
        )
        self.assertFalse(budget.prepare_load_back(**load_budget))
        self.assertNotEqual(tree.evictions, [])

        # Demand already admitted in the pass is part of the room.
        alloc.full_attn_allocator.free(taken)
        budget.total_offset += 4 * alloc.page_size
        self.assertEqual(
            budget.load_back_room(host_load_tokens=8, **load_budget)[0],
            target + 4 * alloc.page_size,
        )


if __name__ == "__main__":
    unittest.main()
