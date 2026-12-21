"""Unit tests for write_back copy-ahead (sglang_tpu/hicache_write_back_copy_ahead.py).

A real ``UnifiedRadixCache`` on CPU (FULL-only, FULL+SWA where SWA matters) with
a fake raiden controller whose D2H futures complete only when the test says so.
Covers the contracts the TPU e2e gate cannot isolate: which victims the window
copies and how many it keeps in flight, that an eviction waits for the window's
copies only when it would otherwise come up short, and that a victim past the
window still takes the synchronous backup without waiting for the window.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from collections import defaultdict
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of
from sglang_tpu import hicache_write_back_copy_ahead as copy_ahead_module
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hicache_write_back_copy_ahead import (
    WriteBackCopyAhead,
    attach_copy_ahead,
    resolve_copy_ahead_tokens,
    resolve_free_ahead_tokens,
)
from sglang_tpu.raiden_transfer import NOOP_EVENT
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    TpuDMAHybridCacheController,
)

FULL = ComponentType.FULL
SWA = ComponentType.SWA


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

    def __init__(
        self,
        *,
        host_capacity: int,
        swa_host_capacity: int = 0,
        write_policy: str = "write_back",
    ):
        self.write_policy = write_policy
        self.host = _FakeHostPool(host_capacity)
        self.swa_host = (
            _FakeHostPool(swa_host_capacity) if swa_host_capacity > 0 else None
        )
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
        allocated_extra = []
        for transfer in extra_pools or ():
            if (
                transfer.name == PoolName.SWA
                and transfer.host_indices is None
                and transfer.device_indices is not None
                and self.swa_host is not None
            ):
                swa_indices = self.swa_host.alloc(len(transfer.device_indices))
                if swa_indices is None:
                    for t, idx in allocated_extra:
                        self.swa_host.free(idx)
                        t.host_indices = None
                    self.host.free(host_indices)
                    return None
                transfer.host_indices = swa_indices
                allocated_extra.append((transfer, swa_indices))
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


def _build_cache(
    *,
    kv_size: int = 64,
    enable_session_radix_cache: bool = False,
    session_coverage_host_only: bool = False,
) -> tuple[UnifiedRadixCache, TokenToKVPoolAllocator]:
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=1))
    req_to_token_pool = ReqToTokenPool(
        size=8, max_context_len=128, device="cpu", enable_memory_saver=False
    )
    kv_pool = MHATokenToKVPool(
        size=kv_size,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=kv_size,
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
        enable_session_radix_cache=enable_session_radix_cache,
        session_coverage_host_only=session_coverage_host_only,
    )
    return UnifiedRadixCache(params), allocator


def _build_swa_cache(
    *, kv_size: int = 64, sliding_window_size: int = 16
) -> tuple[UnifiedRadixCache, SWATokenToKVPoolAllocator]:
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=1))
    req_to_token_pool = ReqToTokenPool(
        size=8, max_context_len=128, device="cpu", enable_memory_saver=False
    )
    kv_pool = SWAKVPool(
        size=kv_size,
        size_swa=kv_size,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    allocator = SWATokenToKVPoolAllocator(
        size=kv_size,
        size_swa=kv_size,
        page_size=1,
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
        sliding_window_size=sliding_window_size,
        tree_slots=tree_slots_of((FULL, SWA), window=sliding_window_size),
        tree_core_backend="python",
    )
    return UnifiedRadixCache(params), allocator


def _attach_write_back(
    cache: UnifiedRadixCache,
    *,
    host_capacity: int,
    copy_ahead_tokens: int,
    swa_host_capacity: int = 0,
) -> _FakeRaidenController:
    controller = _FakeRaidenController(
        host_capacity=host_capacity, swa_host_capacity=swa_host_capacity
    )
    cache.cache_controller = controller
    # Host frees reach the fake pool, so host eviction makes room again.
    cache.components[FULL]._full_kv_pool_host = controller.host
    if swa_host_capacity > 0 and SWA in cache.components:
        cache.components[SWA]._swa_kv_pool_host = controller.swa_host
        cache.tree_core.has_swa_host_pool = True

    def _free_host(indices, pool=None):
        if pool == PoolName.SWA and controller.swa_host is not None:
            return controller.swa_host.free(indices)
        return controller.host.free(indices)

    def _get_pool(pool):
        if pool == PoolName.SWA:
            return controller.swa_host
        if pool == PoolName.KV:
            return controller.host
        return None

    cache.host_pool_group = SimpleNamespace(free=_free_host, get_pool=_get_pool)
    cache.tree_core.set_hicache_enabled()
    cache.tree_core.is_write_back = True
    cache.is_write_back = True
    cache._write_back_copy_ahead = (
        WriteBackCopyAhead(cache=cache, copy_ahead_tokens=copy_ahead_tokens)
        if copy_ahead_tokens
        else None
    )
    return controller


def _insert(cache: UnifiedRadixCache, allocator, tokens: list[int]) -> int:
    value = allocator.alloc(len(tokens))
    assert value is not None
    cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=value))
    match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
    return match.last_device_node


def _evict_window(cache: UnifiedRadixCache, tokens: int):
    """Evict ``tokens`` of sliding-window KV from device (the window LRU walk)."""
    _, windows, _ = cache.token_to_kv_pool_allocator.sub_pool_roles()
    return cache.evict(
        EvictParams(window_num_tokens={name: tokens for name in windows})
    )


def _node(cache: UnifiedRadixCache, node_id: int):
    return cache.tree_core.node_by_id(node_id)


def _cover_by_session(
    cache: UnifiedRadixCache, *, node_id: int, tokens: list[int], session_id: str
) -> None:
    cache.session_refs.register_session_ref(
        SimpleNamespace(
            session_id=session_id,
            session_generation=cache.ensure_session_generation(session_id),
            session=None,
            origin_input_ids=array("q", tokens),
            output_ids=array("q"),
            extra_key=None,
        ),
        leaf=node_id,
    )


class TestWriteBackCopyAhead(CustomTestCase):
    def setUp(self):
        originals = {
            name: getattr(UnifiedRadixCache, name)
            for name in (
                "init_hicache",
                "_evict",
                "check_hicache_events",
                "_finish_write_through_ack",
                "writing_check",
                "backup_node_for_write_back",
            )
        }
        had_copy_ahead_attr = "_write_back_copy_ahead" in vars(UnifiedRadixCache)

        def restore():
            for name, value in originals.items():
                setattr(UnifiedRadixCache, name, value)
            if not had_copy_ahead_attr:
                del UnifiedRadixCache._write_back_copy_ahead

        self.addCleanup(restore)
        copy_ahead_module.install(cache_cls=UnifiedRadixCache)

    def test_window_copies_the_eviction_order_and_bounds_what_is_in_flight(self):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)
        c = _insert(cache, allocator, [3] * 8)

        cache.check_hicache_events()

        # The two oldest leaves fill the window; the third stays device-only.
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {a, b})
        self.assertEqual(controller.host.used, 16)
        self.assertFalse(cache.tree_core.is_backuped(c))
        for node_id in (a, b):
            self.assertTrue(cache.tree_core.is_backuped(node_id))
            self.assertGreater(_node(cache, node_id).component_data[FULL].lock_ref, 0)
        # In-flight copies count against the window: nothing more is issued.
        cache.check_hicache_events()
        self.assertEqual(controller.host.used, 16)
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {a, b})

        controller.land_all()
        cache.check_hicache_events()

        for node_id in (a, b):
            self.assertEqual(_node(cache, node_id).component_data[FULL].lock_ref, 0)
            self.assertIn(
                _node(cache, node_id), cache.tree_core.evictable_device_leaves
            )
        # Backed-up leaves still cover the window, so the third is left alone.
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())
        self.assertFalse(cache.tree_core.is_backuped(c))

    def test_eviction_demotes_acked_victims_and_waits_for_window_copies_only_when_short(
        self,
    ):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)
        c = _insert(cache, allocator, [3] * 8)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()

        result = cache.evict(EvictParams(num_tokens=16))

        self.assertEqual(result.num_tokens_evicted, 16)
        self.assertEqual(controller.waits, [])
        for node_id in (a, b):
            self.assertTrue(_node(cache, node_id).evicted)
            self.assertTrue(cache.tree_core.is_backuped(node_id))

        # The third leaf is now the frontier and its copy is in flight.
        cache.check_hicache_events()
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {c})
        # Nothing else is evictable; returning short would retract a request,
        # so the eviction waits for that copy once and demotes the victim.
        result = cache.evict(EvictParams(num_tokens=8))
        self.assertEqual(result.num_tokens_evicted, 8)
        self.assertEqual(len(controller.waits), 1)
        self.assertTrue(_node(cache, c).evicted)
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())

    def test_short_eviction_finishes_landed_window_copies_without_a_collective(self):
        """A copy that lands after the step's poll still locks its victim; an
        eviction that needs the victim finishes the landed ack itself, without
        a collective or a blocking wait."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        a = _insert(cache, allocator, [1] * 8)
        _insert(cache, allocator, [2] * 8)
        cache.check_hicache_events()
        # The forward in flight finishes during scheduling: both copies land.
        controller.land_all()

        with patch.object(cache, "_all_reduce", wraps=cache._all_reduce) as polls:
            result = cache.evict(EvictParams(num_tokens=8))

        self.assertEqual(polls.call_count, 0)
        self.assertEqual(result.num_tokens_evicted, 8)
        self.assertEqual(controller.waits, [])
        self.assertTrue(_node(cache, a).evicted)

    def test_a_victim_past_the_window_is_backed_up_synchronously(self):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=8)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()

        result = cache.evict(EvictParams(num_tokens=16))

        self.assertEqual(result.num_tokens_evicted, 16)
        # One blocking wait, for the copy of the leaf the window never reached.
        self.assertEqual(len(controller.waits), 1)
        for node_id in (a, b):
            self.assertTrue(_node(cache, node_id).evicted)
            self.assertTrue(cache.tree_core.is_backuped(node_id))
        self.assertEqual(controller.host.used, 16)

    def test_parent_joins_the_window_once_its_child_is_covered(self):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        parent = _insert(cache, allocator, [1] * 8)
        child = _insert(cache, allocator, [1] * 8 + [2] * 8)
        self.assertEqual(_node(cache, child).parent.id, parent)

        cache.check_hicache_events()
        # The child's lock covers its path, so the parent waits for the ack.
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {child})
        controller.land_all()
        cache.check_hicache_events()

        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {parent})
        self.assertTrue(cache.tree_core.is_backuped(parent))

    def test_window_copies_the_device_eviction_order_under_session_coverage(self):
        # Covered leaves go last on device by default; host-only coverage keeps
        # device eviction plain LRU, so the oldest leaf goes first even if covered.
        for host_only, first_victim in ((False, "active"), (True, "idle")):
            with self.subTest(session_coverage_host_only=host_only):
                cache, allocator = _build_cache(
                    enable_session_radix_cache=True,
                    session_coverage_host_only=host_only,
                )
                controller = _attach_write_back(
                    cache, host_capacity=64, copy_ahead_tokens=8
                )
                nodes = {"idle": _insert(cache, allocator, [1] * 8)}
                _cover_by_session(
                    cache, node_id=nodes["idle"], tokens=[1] * 8, session_id="idle"
                )
                nodes["active"] = _insert(cache, allocator, [2] * 8)
                cache.check_hicache_events()
                window = set(cache._write_back_copy_ahead.pending_node_ids)
                controller.land_all()
                cache.check_hicache_events()

                cache.evict(EvictParams(num_tokens=8))

                evicted = {n for n in nodes.values() if _node(cache, n).evicted}
                self.assertEqual(window, {nodes[first_victim]})
                self.assertEqual(evicted, window)
                self.assertEqual(controller.waits, [])

    def test_window_copy_ack_leaves_the_write_horizon_alone(self):
        """A request's lock release marks its path as just written; a window copy's
        release must not, or the demoted pages wait behind the in-flight
        forward and the next host reload syncs the device."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        parent = _insert(cache, allocator, [1] * 8)
        child = _insert(cache, allocator, [1] * 8 + [2] * 8)
        horizons = {n: _node(cache, n).write_horizon for n in (parent, child)}

        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()

        self.assertTrue(cache.tree_core.is_backuped(child))
        self.assertEqual(_node(cache, child).component_data[FULL].lock_ref, 0)
        for node_id, horizon in horizons.items():
            self.assertEqual(_node(cache, node_id).write_horizon, horizon)

    def test_host_pressure_does_not_reclaim_the_window_copies(self):
        """With the host full, a new window copy must not make room by reclaiming
        an earlier window copy; otherwise the two victims trade places every step
        and the same KV is copied again and again."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=16, copy_ahead_tokens=24)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)
        c = _insert(cache, allocator, [3] * 8)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()

        self.assertTrue(cache.tree_core.is_backuped(a))
        self.assertTrue(cache.tree_core.is_backuped(b))
        self.assertFalse(cache.tree_core.is_backuped(c))
        self.assertEqual(controller.host.used, 16)
        for node_id in (a, b):
            self.assertGreater(
                _node(cache, node_id).component_data[FULL].host_lock_ref, 0
            )

        # Once a victim leaves the device its copy is ordinary host content:
        # the next window copy takes its room.
        cache.evict(EvictParams(num_tokens=8))
        self.assertTrue(_node(cache, a).evicted)
        cache.check_hicache_events()
        self.assertNotIn(a, cache._write_back_copy_ahead._host_locks)
        self.assertTrue(cache.tree_core.is_backuped(c))
        self.assertEqual(controller.host.used, 16)

    def test_window_pins_exactly_the_copies_inside_it(self):
        """A copied node that is reused leaves the window while still on device;
        its host copy must become an ordinary duplicate again, or hot prefixes
        pin host capacity forever. Once the node ages back into the window its
        copy is pinned again, or host pressure reclaims it and it is recopied."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=8)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        self.assertGreater(_node(cache, a).component_data[FULL].host_lock_ref, 0)

        # A request reuses a: its insert moves a behind b in eviction order.
        _insert(cache, allocator, [1] * 8)
        cache.check_hicache_events()

        self.assertFalse(_node(cache, a).evicted)
        self.assertTrue(cache.tree_core.is_backuped(a))
        self.assertEqual(_node(cache, a).component_data[FULL].host_lock_ref, 0)
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {b})

        controller.land_all()
        cache.check_hicache_events()
        cache.evict(EvictParams(num_tokens=8))
        self.assertTrue(_node(cache, b).evicted)
        cache.check_hicache_events()

        self.assertGreater(_node(cache, a).component_data[FULL].host_lock_ref, 0)
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())
        self.assertEqual(cache._write_back_copy_ahead.num_backups, 2)

    def test_host_pressure_skips_the_copy_and_leaves_the_victim_evictable(self):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=8, copy_ahead_tokens=16)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)

        cache.check_hicache_events()

        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {a})
        self.assertEqual(controller.host.used, 8)
        self.assertFalse(cache.tree_core.is_backuped(b))
        self.assertEqual(_node(cache, b).component_data[FULL].lock_ref, 0)
        self.assertIn(_node(cache, b), cache.tree_core.evictable_device_leaves)

    def test_synchronous_backup_waits_for_its_own_ack_not_the_window(self):
        """A victim past the window is backed up synchronously; that wait must
        not also block on window copies still in flight."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=8)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)
        cache.check_hicache_events()
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {a})

        result = cache.evict(EvictParams(num_tokens=8))

        self.assertEqual(result.num_tokens_evicted, 8)
        self.assertTrue(_node(cache, b).evicted)
        self.assertEqual(len(controller.waits), 1)
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {a})
        self.assertEqual(len(controller.ack_write_queue), 1)
        self.assertEqual(controller.ack_write_queue[0].node_ids, [a])

    def test_barrier_backup_leaves_unrelated_window_copies_queued(self):
        """The barrier backup run before an internal-state tombstone waits for
        its own copy only; window copies elsewhere stay with the step's poll."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=8)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)
        cache.check_hicache_events()
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {a})

        self.assertTrue(cache.backup_node_for_write_back(b))

        self.assertTrue(cache.tree_core.is_backuped(b))
        self.assertEqual(len(controller.waits), 1)
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {a})
        self.assertEqual([ack.node_ids for ack in controller.ack_write_queue], [[a]])

    def test_each_order_keeps_its_copies_in_flight_within_its_share(self):
        """Copies in flight are locked, so neither walk sees them again; each
        order must subtract its own, or every step before the acks land adds
        another share and the window overflows."""
        cache, allocator = _build_swa_cache(sliding_window_size=4)
        _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        leaves = [_insert(cache, allocator, [k] * 4) for k in range(1, 7)]
        cache.tree_core.has_swa_host_pool = True
        copy_ahead = cache._write_back_copy_ahead

        # Full-only copies: the fake controller has no SWA host pool.
        with (
            patch.object(
                cache.components[SWA], "build_hicache_transfers", return_value=None
            ),
            patch.object(copy_ahead, "_reserve_swa_host"),
        ):
            copy_ahead.refill()
            copy_ahead.refill()

        self.assertEqual(copy_ahead.pending_node_ids, set(leaves[:4]))
        self.assertEqual(copy_ahead._inflight(swa=False), 12)
        self.assertEqual(copy_ahead._inflight(swa=True), 4)

    def test_victim_fitting_beside_copies_in_flight_is_copied(self):
        """A copy still in flight takes its share of the window once, not twice:
        a victim that fits in what is left is copied."""
        cache, allocator = _build_cache()
        _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=8)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)
        cache.check_hicache_events()
        copy_ahead = cache._write_back_copy_ahead
        self.assertEqual(copy_ahead.pending_node_ids, {a})

        copy_ahead.copy_ahead_tokens = 16
        cache.check_hicache_events()

        self.assertEqual(copy_ahead.pending_node_ids, {a, b})

    def test_victim_crossing_the_window_end_is_not_copied(self):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=12)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [2] * 8)

        cache.check_hicache_events()

        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, {a})
        self.assertEqual(controller.host.used, 8)
        self.assertFalse(cache.tree_core.is_backuped(b))

    def test_swa_order_is_copied_ahead_even_when_full_victims_fill_the_window(self):
        """SWA-driven evictions get their own share of the window, and only an
        internal node whose tombstone would need a synchronous backup (SWA and
        Full KV both device-only) is copied for it."""
        cache, allocator = _build_swa_cache(sliding_window_size=4)
        _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        parent = _insert(cache, allocator, [1] * 8)
        _insert(cache, allocator, [1] * 8 + [2] * 8)
        _insert(cache, allocator, [3] * 8)
        cache.tree_core.has_swa_host_pool = True
        copy_ahead = cache._write_back_copy_ahead

        def copied_for_swa():
            # Only the SWA order's choices are recorded.
            with (
                patch.object(copy_ahead, "_cover_full"),
                patch.object(copy_ahead, "_keep_copied") as keep,
                patch.object(copy_ahead_module, "_SWA_WINDOW_DIVISOR", 1),
            ):
                copy_ahead.refill()
            return {call.args[0].id for call in keep.call_args_list}

        self.assertIn(parent, copied_for_swa())

        # The Full order leaves the SWA share free for copies in flight.
        with (
            patch.object(copy_ahead, "_cover_full") as cover_full,
            patch.object(copy_ahead, "_keep_copied"),
        ):
            copy_ahead.refill()
        self.assertEqual(cover_full.call_args.kwargs["budget"], 12)

        # Its SWA already on host: the tombstone needs no backup, so no copy.
        _node(cache, parent).component_data[SWA].host_value = torch.arange(8)
        self.assertNotIn(parent, copied_for_swa())

    def test_swa_order_skips_a_window_demoted_as_stale(self):
        """A window demoted as stale is tombstoned without a host copy, so copying it
        ahead would only pin host SWA nothing reads; once a refresh moves it in the
        SWA LRU it is a live window and is copied again."""
        cache, allocator = _build_swa_cache(sliding_window_size=4)
        _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        parent = _insert(cache, allocator, [1] * 8)
        _insert(cache, allocator, [1] * 8 + [2] * 8)
        cache.tree_core.has_swa_host_pool = True
        copy_ahead = cache._write_back_copy_ahead

        def copied_for_swa():
            with (
                patch.object(copy_ahead, "_cover_full"),
                patch.object(copy_ahead, "_keep_copied") as keep,
                patch.object(copy_ahead_module, "_SWA_WINDOW_DIVISOR", 1),
            ):
                copy_ahead.refill()
            return {call.args[0].id for call in keep.call_args_list}

        lru = cache.tree_core.lru_lists[SWA]
        lru.reset_node_lru(_node(cache, parent), skip_host_backup=True)
        self.assertNotIn(parent, copied_for_swa())
        lru.reset_node_mru(_node(cache, parent))
        self.assertIn(parent, copied_for_swa())

    def test_no_copy_ahead_of_a_window_demoted_as_stale(self):
        """A stale window's backup copies no SWA, and eviction does not back up a
        backuped node again. Copied ahead, a window a match then revives would lose
        its SWA at eviction, so copy-ahead leaves stale windows to the eviction."""
        cache, allocator = _build_swa_cache(sliding_window_size=4)
        _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        _insert(cache, allocator, [1] * 8)
        leaf = _node(cache, _insert(cache, allocator, [1] * 8 + [2] * 8))
        cache.tree_core.has_swa_host_pool = True
        copy_ahead = cache._write_back_copy_ahead
        lru = cache.tree_core.lru_lists[SWA]
        lru.reset_node_lru(leaf, skip_host_backup=True)
        with (
            patch.object(
                cache.components[SWA], "build_hicache_transfers", return_value=None
            ),
            patch.object(copy_ahead, "_reserve_swa_host"),
        ):
            copy_ahead._keep_copied(leaf, swa=False)
            self.assertFalse(leaf.backuped)
            lru.reset_node_mru(leaf)
            copy_ahead._keep_copied(leaf, swa=False)
        self.assertTrue(leaf.backuped)

    def test_swa_order_copy_keeps_its_pin_after_it_lands(self):
        """Once the SWA order's copy of an internal node lands, the node is
        backed up but still inside the window; dropping its pin would let host
        pressure reclaim the copy and the node would be copied again."""
        cache, allocator = _build_swa_cache(sliding_window_size=4)
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=16)
        parent = _insert(cache, allocator, [1] * 8)
        _insert(cache, allocator, [1] * 8 + [2] * 8)
        cache.tree_core.has_swa_host_pool = True
        copy_ahead = cache._write_back_copy_ahead

        with (
            patch.object(copy_ahead, "_cover_full"),
            patch.object(copy_ahead_module, "_SWA_WINDOW_DIVISOR", 1),
            patch.object(
                cache.components[SWA], "build_hicache_transfers", return_value=None
            ),
            patch.object(copy_ahead, "_reserve_swa_host"),
        ):
            cache.check_hicache_events()
            self.assertIn(parent, copy_ahead.pending_node_ids)
            copied = copy_ahead.num_backups
            controller.land_all()
            cache.check_hicache_events()

        self.assertTrue(cache.tree_core.is_backuped(parent))
        self.assertGreater(_node(cache, parent).component_data[FULL].host_lock_ref, 0)
        self.assertEqual(copy_ahead.num_backups, copied)

    def test_window_pin_takes_no_swa_host_lock_on_the_path(self):
        """A window pin holds only the victim's Full host copy; its SWA window
        stays on the SWA host LRU."""
        cache, allocator = _build_swa_cache(sliding_window_size=16)
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=4)
        a = _insert(cache, allocator, [1] * 8)
        b = _insert(cache, allocator, [1] * 8 + [2] * 4)
        leaf = _node(cache, b)
        # Already on host, so the window pins it without a copy.
        leaf.component_data[FULL].host_value = controller.host.alloc(4)
        cache.tree_core._update_duplicate_tracking(leaf)
        copy_ahead = cache._write_back_copy_ahead

        copy_ahead.refill()

        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(leaf.component_data[FULL].host_lock_ref, 1)
        for node_id in (a, b):
            self.assertEqual(_node(cache, node_id).component_data[SWA].host_lock_ref, 0)

        # Leaving the window releases the receipt it took.
        copy_ahead.copy_ahead_tokens = 0
        copy_ahead.refill()
        self.assertEqual(leaf.component_data[FULL].host_lock_ref, 0)
        cache.sanity_check()

    def _make_backuped_full_device_only_swa_leaf(
        self, *, copy_ahead_tokens: int = 16, swa_host_capacity: int = 64
    ):
        """Return (cache, controller, prefix_id) where ``prefix_id`` is an
        8-token device leaf with Full KV already backed up on host and SWA on
        device only."""
        cache, allocator = _build_swa_cache(kv_size=64, sliding_window_size=4)
        controller = _attach_write_back(
            cache,
            host_capacity=64,
            swa_host_capacity=swa_host_capacity,
            copy_ahead_tokens=copy_ahead_tokens,
        )
        long_seq = [1] * 8 + [2] * 4
        value = allocator.alloc(len(long_seq))
        assert value is not None
        allocator.free_swa(value[:8])
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", long_seq)),
                value=value,
                component_evicted_seqlens={SWA: 8},
            )
        )
        cache.evict(EvictParams(num_tokens=len(long_seq)))

        # Revive [1]*8 on device (Full already on host, SWA device-only) under a
        # full-window branch, then evict the branch so [1]*8 becomes a D-leaf.
        branch_seq = [1] * 8 + [3] * 4
        branch_val = allocator.alloc(len(branch_seq))
        assert branch_val is not None
        cache.insert(
            InsertParams(key=RadixKey(array("q", branch_seq)), value=branch_val)
        )
        cache.evict(EvictParams(num_tokens=4))

        prefix = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", [1] * 8)))
        ).last_device_node
        self.assertTrue(cache.tree_core.is_backuped(prefix))
        self.assertTrue(cache.tree_core.needs_incremental_component_backup(prefix))
        self.assertIsNone(_node(cache, prefix).component_data[SWA].host_value)
        controller.waits.clear()
        return cache, controller, prefix

    def test_window_copies_ahead_device_only_swa_on_backuped_leaf(self):
        """A device leaf in the copy-ahead window whose Full KV is already
        backed up but whose SWA slice is device-only must have its SWA copied
        ahead asynchronously so eviction demotes it without blocking."""
        cache, controller, prefix = self._make_backuped_full_device_only_swa_leaf()
        copy_ahead = cache._write_back_copy_ahead
        full_used_before = controller.host.used
        swa_used_before = controller.swa_host.used

        cache.check_hicache_events()

        self.assertEqual(copy_ahead.pending_node_ids, {prefix})
        self.assertEqual(copy_ahead._inflight(swa=False), 8)
        self.assertEqual(controller.host.used, full_used_before)
        self.assertEqual(controller.swa_host.used, swa_used_before + 8)
        self.assertEqual(_node(cache, prefix).component_data[FULL].host_lock_ref, 1)
        self.assertGreater(_node(cache, prefix).component_data[FULL].lock_ref, 0)

        # Still in flight: no second backup is queued.
        backups = copy_ahead.num_backups
        cache.check_hicache_events()
        self.assertEqual(copy_ahead.pending_node_ids, {prefix})
        self.assertEqual(copy_ahead.num_backups, backups)

        controller.land_all()
        cache.check_hicache_events()

        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(copy_ahead._inflight(swa=False), 0)
        self.assertFalse(cache.tree_core.needs_incremental_component_backup(prefix))
        self.assertIsNotNone(_node(cache, prefix).component_data[SWA].host_value)
        self.assertEqual(copy_ahead.num_backups, backups)

        result = cache.evict(EvictParams(num_tokens=8))

        self.assertEqual(result.num_tokens_evicted, 8)
        self.assertEqual(controller.waits, [])
        self.assertTrue(_node(cache, prefix).evicted)
        self.assertIsNotNone(_node(cache, prefix).component_data[SWA].host_value)
        self.assertEqual(
            cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", [1] * 8)))
            ).host_hit_length,
            8,
        )
        cache.sanity_check()

    def test_window_copies_ahead_incremental_swa_on_already_pinned_leaf(self):
        """If incremental SWA copy-ahead is skipped under temporary SWA host
        pressure, the node keeps its Full host pin and retries the SWA copy on
        a later refill without double-pinning host_lock_ref."""
        cache, controller, prefix = self._make_backuped_full_device_only_swa_leaf(
            swa_host_capacity=8
        )
        # The two evicted 4-token tails occupy all 8 slots of swa_host; locking
        # both tails prevents _reserve_swa_host from reclaiming them.
        copy_ahead = cache._write_back_copy_ahead
        self.assertEqual(controller.swa_host.available_size(), 0)
        child_locks = [
            (child.id, cache.inc_host_lock_ref(child.id).to_dec_params())
            for child in _node(cache, prefix).children.values()
        ]

        cache.check_hicache_events()

        # SWA copy failed under pressure, but Full host copy stays pinned.
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(_node(cache, prefix).component_data[FULL].host_lock_ref, 1)
        self.assertTrue(cache.tree_core.needs_incremental_component_backup(prefix))

        # Release the child host locks so _reserve_swa_host can reclaim SWA space.
        for child_id, receipt in child_locks:
            cache.dec_host_lock_ref(child_id, receipt)

        cache.check_hicache_events()

        self.assertEqual(copy_ahead.pending_node_ids, {prefix})
        self.assertEqual(_node(cache, prefix).component_data[FULL].host_lock_ref, 1)

        controller.land_all()
        cache.check_hicache_events()
        result = cache.evict(EvictParams(num_tokens=8))

        self.assertEqual(result.num_tokens_evicted, 8)
        self.assertEqual(controller.waits, [])
        self.assertIsNotNone(_node(cache, prefix).component_data[SWA].host_value)
        cache.check_hicache_events()
        self.assertEqual(_node(cache, prefix).component_data[FULL].host_lock_ref, 0)
        cache.sanity_check()


    def _make_backed_parent_under_a_short_child(self, *, copy_ahead_tokens: int):
        """(cache, controller, parent, child): an 8-token node whose Full KV is on
        both tiers and whose window is on device only, under a 2-token device child
        whose 4-token window reaches into it."""
        cache, controller, parent = self._make_backuped_full_device_only_swa_leaf(
            copy_ahead_tokens=copy_ahead_tokens
        )
        child = _insert(cache, cache.token_to_kv_pool_allocator, [1] * 8 + [5] * 2)
        self.assertNotEqual(child, parent)
        self.assertIsNotNone(_node(cache, parent).component_data[SWA].value)
        self.assertIsNone(_node(cache, parent).component_data[SWA].host_value)
        self.assertTrue(cache.tree_core.is_backuped(parent))
        controller.waits.clear()
        return cache, controller, parent, child

    def _resumable_tokens(self, cache: UnifiedRadixCache) -> int:
        """Tokens of the child's path a match may reuse once everything is on host."""
        cache.evict(EvictParams(num_tokens=64))
        cache.check_hicache_events()
        match = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", [1] * 8 + [5] * 2)))
        )
        return match.device_prefix_len + match.host_hit_length

    def test_window_walk_drops_a_backed_parents_device_only_window_by_default(self):
        """The loss the switch removes: the window LRU walk meets the parent first
        (ancestors are older than their leaf), and a node with a Full host copy is
        tombstoned without a window backup, so no match can end at the child."""
        cache, controller, parent, _ = self._make_backed_parent_under_a_short_child(
            copy_ahead_tokens=0
        )

        _evict_window(cache, 8)

        self.assertIsNone(_node(cache, parent).component_data[SWA].value)
        self.assertIsNone(_node(cache, parent).component_data[SWA].host_value)
        self.assertLess(self._resumable_tokens(cache), 10)

    def test_window_walk_backs_up_a_backed_parents_device_only_window(self):
        """SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES: the walk backs the slice up
        before it drops the device copy, and the child's path stays resumable."""
        cache, controller, parent, _ = self._make_backed_parent_under_a_short_child(
            copy_ahead_tokens=0
        )
        cache.tree_core.swa_backup_backed_nodes = True
        full_used_before = controller.host.used

        _evict_window(cache, 8)

        self.assertIsNone(_node(cache, parent).component_data[SWA].value)
        self.assertIsNotNone(_node(cache, parent).component_data[SWA].host_value)
        # The window alone was copied: the Full host copy was already there.
        self.assertEqual(controller.host.used, full_used_before)
        self.assertEqual(self._resumable_tokens(cache), 10)
        cache.sanity_check()

    def test_window_order_copies_ahead_a_backed_parents_device_only_window(self):
        """With the switch the SWA order takes the parent at its window's size and
        copies that slice alone (the Full host copy is already there)."""
        cache, controller, parent, _ = self._make_backed_parent_under_a_short_child(
            copy_ahead_tokens=64
        )
        copy_ahead = cache._write_back_copy_ahead
        core = cache.tree_core
        copy_ahead._caps = {False: 0, True: 16}

        # A budget of the parent's slice, so the walk stops before the leaf (whose own
        # copy would carry the parent's slice with it).
        # Off: a node with a Full host copy is not a candidate of the SWA order.
        window: set = set()
        copy_ahead._cover_swa(core=core, budget=8, window=window)
        self.assertNotIn(parent, window)
        self.assertEqual(copy_ahead.pending_node_ids, set())

        core.swa_backup_backed_nodes = True
        full_used_before = controller.host.used
        swa_used_before = controller.swa_host.used
        copy_ahead._cover_swa(core=core, budget=8, window=window)

        self.assertIn(parent, window)
        self.assertIn(parent, copy_ahead.pending_node_ids)
        self.assertEqual(controller.host.used, full_used_before)
        self.assertEqual(controller.swa_host.used, swa_used_before + 8)

    def _make_host_chain(self):
        """(cache, parent, child): an 8-token node and its 2-token child on host
        only, the parent's window slice older than the child's in the host LRU (the
        window walk met the parent first, as it does: ancestors are older than
        their leaf)."""
        cache, allocator = _build_swa_cache(kv_size=64, sliding_window_size=4)
        _attach_write_back(
            cache, host_capacity=64, swa_host_capacity=64, copy_ahead_tokens=0
        )
        parent = _insert(cache, allocator, [1] * 8)
        child = _insert(cache, allocator, [1] * 8 + [5] * 2)
        _evict_window(cache, 8)
        self.assertIsNone(_node(cache, parent).component_data[SWA].value)
        self.assertIsNotNone(_node(cache, parent).component_data[SWA].host_value)
        cache.evict(EvictParams(num_tokens=64))
        cache.check_hicache_events()
        for node_id in (parent, child):
            self.assertTrue(_node(cache, node_id).evicted)
            self.assertIsNotNone(_node(cache, node_id).component_data[SWA].host_value)
        return cache, parent, child

    def _host_resumable_tokens(self, cache: UnifiedRadixCache) -> int:
        match = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", [1] * 8 + [5] * 2)))
        )
        return match.device_prefix_len + match.host_hit_length

    def test_window_host_pressure_breaks_a_short_childs_chain_by_default(self):
        """The loss the switch removes: host pressure on the window pool frees the
        parent's slice first, and the child's slice alone is shorter than a window,
        so nothing on the path can end a match although all Full KV is on host."""
        cache, parent, child = self._make_host_chain()

        cache.evict_host(8, SWA)

        self.assertIsNone(_node(cache, parent).component_data[SWA].host_value)
        self.assertIsNotNone(_node(cache, child).component_data[SWA].host_value)
        self.assertIsNotNone(_node(cache, parent).component_data[FULL].host_value)
        self.assertEqual(self._host_resumable_tokens(cache), 0)

    def test_window_host_pressure_keeps_a_slice_a_short_child_reaches_into(self):
        """SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED: the parent's slice is skipped while
        the short child holds its own, so pressure takes the child (a host leaf,
        whole) and the path stays resumable at the parent."""
        cache, parent, child = self._make_host_chain()
        cache.tree_core.swa_host_keep_chained = True

        cache.evict_host(8, SWA)

        self.assertIsNotNone(_node(cache, parent).component_data[SWA].host_value)
        self.assertEqual(self._host_resumable_tokens(cache), 8)
        cache.sanity_check()


    def test_window_host_pressure_takes_superseded_slices_before_a_needed_one(self):
        """Two paths on host, the older one a chain (a 2-token leaf under its parent's
        window), the newer one superseded (an 8-token leaf with a window of its own).
        Off, 8 tokens of pressure follow the LRU into the chain and break it; with
        the switch the first pass frees slices no boundary needs and both paths stay
        resumable to their last token."""
        chain = [1] * 8 + [5] * 2
        superseded = [2] * 8 + [6] * 8
        for keep in (False, True):
            with self.subTest(keep=keep):
                cache, allocator = _build_swa_cache(kv_size=64, sliding_window_size=4)
                _attach_write_back(
                    cache, host_capacity=64, swa_host_capacity=64, copy_ahead_tokens=0
                )
                cache.tree_core.swa_host_keep_chained = keep
                for seq in (chain, superseded):
                    _insert(cache, allocator, seq[:8])
                    _insert(cache, allocator, seq)
                    # The window walk meets the ancestors first, then all goes to host.
                    _evict_window(cache, 8)
                    cache.evict(EvictParams(num_tokens=64))
                    cache.check_hicache_events()

                self.assertEqual(cache.evict_host(8, SWA), 8)

                reusable = []
                for seq in (chain, superseded):
                    match = cache.match_prefix(
                        MatchPrefixParams(key=RadixKey(array("q", seq)))
                    )
                    reusable.append(match.device_prefix_len + match.host_hit_length)
                if keep:
                    self.assertEqual(reusable, [len(chain), len(superseded)])
                    cache.sanity_check()
                else:
                    self.assertLess(reusable[0], len(chain))


class TestResumePoints(CustomTestCase):
    """SGLANG_HICACHE_SWA_RESUME_STRIDE: a prompt that repeats a long one and changes
    part-way finds a window to resume from under window pool pressure (window of 4
    tokens, stretches of 16)."""

    PROMPT = list(range(100, 148))

    def _on_host(self, stride: int, ends) -> UnifiedRadixCache:
        """PROMPT inserted up to each of ``ends`` in turn (prefill chunks or turns),
        then moved to host, window walk first."""
        cache, allocator = _build_swa_cache(kv_size=256, sliding_window_size=4)
        _attach_write_back(
            cache, host_capacity=256, swa_host_capacity=256, copy_ahead_tokens=0
        )
        cache.tree_core.swa_host_keep_chained = True
        cache.tree_core.swa_resume_stride = stride
        for end in ends:
            _insert(cache, allocator, self.PROMPT[:end])
        _evict_window(cache, 256)
        cache.evict(EvictParams(num_tokens=256))
        cache.check_hicache_events()
        return cache

    @staticmethod
    def _squeeze(cache: UnifiedRadixCache) -> None:
        """Pressure until no superseded slice is left, as a busy window pool ends up."""
        swa = cache.components[SWA]
        tracker, device_frees, host_frees = {SWA: 0, FULL: 0}, defaultdict(list), defaultdict(list)
        swa._walk_host_lru(10**6, tracker, device_frees, host_frees, [], True)

    def _resumable(self, cache: UnifiedRadixCache, change_at: int) -> int:
        prompt = self.PROMPT[:change_at] + [7] * (len(self.PROMPT) - change_at)
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", prompt))))
        return match.device_prefix_len + match.host_hit_length

    def test_a_copy_that_changes_part_way_resumes_under_pressure(self):
        for ends in (range(8, 49, 8), range(8, 49, 4)):
            for stride in (0, 16):
                with self.subTest(ends=list(ends), stride=stride):
                    cache = self._on_host(stride, ends)
                    self._squeeze(cache)
                    resumed = self._resumable(cache, change_at=28)
                    if stride:
                        self.assertGreaterEqual(resumed, 28 - stride)
                    else:
                        self.assertEqual(resumed, 0)
                    cache.sanity_check()

    def test_the_conversation_itself_still_resumes_at_its_end(self):
        cache = self._on_host(16, range(8, 49, 8))
        self._squeeze(cache)
        self.assertEqual(self._resumable(cache, change_at=48), 48)

    def test_resume_points_do_not_block_a_demand(self):
        """Pressure past the superseded slices takes resume points too."""
        cache = self._on_host(16, range(8, 49, 8))
        used = cache.components[SWA]._swa_kv_pool_host.used
        self.assertGreaterEqual(cache.evict_host(used - 4, SWA), used - 4)
        cache.sanity_check()


class TestFreeAhead(CustomTestCase):
    """SGLANG_TPU_HICACHE_FREE_AHEAD: acked window victims are demoted early, in
    eviction order, to keep a reserve of free device tokens."""

    setUp = TestWriteBackCopyAhead.setUp

    def _cache(self, *, leaves: int = 6, copy_ahead_tokens: int = 16):
        cache, allocator = _build_cache()
        controller = _attach_write_back(
            cache, host_capacity=64, copy_ahead_tokens=copy_ahead_tokens
        )
        nodes = [_insert(cache, allocator, [i + 1] * 8) for i in range(leaves)]
        return cache, allocator, controller, nodes

    @staticmethod
    def _evicted(cache, nodes) -> list:
        return [n for n in nodes if _node(cache, n).evicted]

    def test_reserve_is_kept_across_steps_without_a_blocking_wait(self):
        cache, allocator, controller, nodes = self._cache()
        a, b, c, d, e, f = nodes
        copy_ahead = cache._write_back_copy_ahead
        reserve = allocator.available_size() + 16
        copy_ahead.free_ahead_tokens = reserve

        # Nothing is copied yet, so nothing can be demoted.
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(copy_ahead.pending_node_ids, {a, b})

        # The acked victims leave the device and the window moves on.
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [a, b])
        self.assertEqual(allocator.available_size(), reserve)
        self.assertEqual(copy_ahead.pending_node_ids, {c, d})

        # The reserve is full: the next acked victims stay on device.
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [a, b])
        self.assertEqual(copy_ahead.pending_node_ids, set())

        # An allocation takes from the reserve with no eviction; the next step
        # tops the reserve up from the victims already copied.
        self.assertIsNotNone(allocator.alloc(16))
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [a, b, c, d])
        self.assertEqual(allocator.available_size(), reserve)
        self.assertEqual(copy_ahead.pending_node_ids, {e, f})
        self.assertEqual(controller.waits, [])
        for node_id in (a, b, c, d):
            self.assertTrue(cache.tree_core.is_backuped(node_id))

    def test_nothing_is_demoted_before_the_poll_reaps_the_ack(self):
        cache, allocator, controller, nodes = self._cache()
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.free_ahead_tokens = allocator.available_size() + 16

        cache.check_hicache_events()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [])

        # Landed on this rank, but only the poll's reduced count finishes an
        # ack: the victims stay, and the walk copies nothing itself.
        controller.land_all()
        self.assertEqual(copy_ahead.free_ahead(), 0)
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
        self.assertFalse(cache.tree_core.is_backuped(nodes[2]))
        self.assertEqual(controller.waits, [])

    def test_a_locked_node_is_never_demoted(self):
        cache, allocator, controller, nodes = self._cache(leaves=2)
        a, b = nodes
        copy_ahead = cache._write_back_copy_ahead
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        lock = cache.inc_lock_ref(a).to_dec_params()
        copy_ahead.free_ahead_tokens = allocator.available_size() + 16

        self.assertEqual(copy_ahead.free_ahead(), 8)
        self.assertEqual(self._evicted(cache, nodes), [b])

        cache.dec_lock_ref(a, lock)
        self.assertEqual(copy_ahead.free_ahead(), 8)
        self.assertEqual(self._evicted(cache, nodes), [a, b])
        self.assertEqual(controller.waits, [])

    def test_a_victim_the_fence_would_hold_stays(self):
        cache, allocator, controller, nodes = self._cache(leaves=2)
        copy_ahead = cache._write_back_copy_ahead
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        fence = _FakeFence()
        allocator.kv_free_fence = fence
        copy_ahead.free_ahead_tokens = allocator.available_size() + 16

        self.assertEqual(copy_ahead.free_ahead(), 0)
        self.assertEqual(self._evicted(cache, nodes), [])

        fence.writes_running = False
        self.assertEqual(copy_ahead.free_ahead(), 16)
        self.assertEqual(self._evicted(cache, nodes), nodes)

    def test_switch_off_changes_nothing(self):
        with tpu_envs.SGLANG_TPU_HICACHE_FREE_AHEAD.override(None):
            self.assertEqual(resolve_free_ahead_tokens(page_size=4), 0)
        with tpu_envs.SGLANG_TPU_HICACHE_FREE_AHEAD.override(0):
            self.assertEqual(resolve_free_ahead_tokens(page_size=4), 0)
        with tpu_envs.SGLANG_TPU_HICACHE_FREE_AHEAD.override(10):
            self.assertEqual(resolve_free_ahead_tokens(page_size=4), 12)

        cache, allocator, controller, nodes = self._cache()
        copy_ahead = cache._write_back_copy_ahead
        self.assertEqual(copy_ahead.free_ahead_tokens, 0)
        free = allocator.available_size()

        with patch.object(
            copy_ahead, "free_ahead", wraps=copy_ahead.free_ahead
        ) as walk:
            cache.check_hicache_events()
            controller.land_all()
            # The result-wait poll does not even reap.
            cache.poll_free_ahead_while_waiting()
            self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
            cache.check_hicache_events()
        walk.assert_not_called()
        self.assertEqual(copy_ahead.free_ahead(), 0)
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(allocator.available_size(), free)
        self.assertEqual(copy_ahead.pending_node_ids, set())

    def _demote_order(self, *, free_ahead: bool) -> list:
        """Names of a parent, its child and two more leaves, all copied and acked,
        in the order they leave the device eight tokens at a time."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, host_capacity=64, copy_ahead_tokens=32)
        nodes = {"parent": _insert(cache, allocator, [1] * 8)}
        nodes["child"] = _insert(cache, allocator, [1] * 8 + [2] * 8)
        nodes["x"] = _insert(cache, allocator, [3] * 8)
        nodes["y"] = _insert(cache, allocator, [4] * 8)
        copy_ahead = cache._write_back_copy_ahead
        for _ in range(4):
            cache.check_hicache_events()
            controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(copy_ahead.pending_node_ids, set())
        for node_id in nodes.values():
            self.assertTrue(cache.tree_core.is_backuped(node_id))

        order = []
        for _ in nodes:
            if free_ahead:
                copy_ahead.free_ahead_tokens = allocator.available_size() + 8
                copy_ahead.free_ahead()
            else:
                cache.evict(EvictParams(num_tokens=8))
            order.extend(
                name
                for name, node_id in nodes.items()
                if _node(cache, node_id).evicted and name not in order
            )
        self.assertEqual(controller.waits, [])
        return order

    def test_victims_leave_in_the_eviction_order(self):
        evicted = self._demote_order(free_ahead=False)
        self.assertEqual(sorted(evicted), ["child", "parent", "x", "y"])
        self.assertEqual(self._demote_order(free_ahead=True), evicted)

    def test_result_wait_poll_reaps_demotes_and_walks_again_only_after_an_ack(self):
        cache, allocator, controller, nodes = self._cache()
        a, b, c, d = nodes[:4]
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.free_ahead_tokens = allocator.available_size() + 16
        # Batch formation; the copies then land while the forward runs.
        cache.check_hicache_events()
        controller.land_all()

        cache.poll_free_ahead_while_waiting()

        self.assertEqual(self._evicted(cache, nodes), [a, b])
        self.assertEqual(copy_ahead.pending_node_ids, {c, d})
        with patch.object(copy_ahead, "refill", wraps=copy_ahead.refill) as refill:
            # Nothing was acked since the last walk: the pass only polls.
            cache.poll_free_ahead_while_waiting()
            refill.assert_not_called()
            controller.land_all()
            cache.poll_free_ahead_while_waiting()
            refill.assert_called_once()
        # The reserve is full, so the newly acked victims stay.
        self.assertEqual(self._evicted(cache, nodes), [a, b])
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(controller.waits, [])


class TestWindowWalkSkipsSupersededBackups(CustomTestCase):
    """SGLANG_HICACHE_SWA_SKIP_SUPERSEDED_BACKUP: the device window walk backs up
    synchronously only the slices a boundary still needs."""

    def _cache(self, seq: list[int], *, skip: bool):
        cache, allocator = _build_swa_cache(kv_size=64, sliding_window_size=4)
        controller = _attach_write_back(
            cache, host_capacity=64, swa_host_capacity=64, copy_ahead_tokens=0
        )
        cache.tree_core.swa_skip_superseded_backup = skip
        _insert(cache, allocator, seq[:8])
        leaf = _node(cache, _insert(cache, allocator, seq))
        path = []
        node = leaf
        while node is not cache.tree_core.root_node:
            path.append(node)
            node = node.parent
        controller.waits.clear()
        return cache, controller, path[::-1]

    def _reusable(self, cache: UnifiedRadixCache, seq: list[int]) -> int:
        cache.evict(EvictParams(num_tokens=64))
        cache.check_hicache_events()
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", seq))))
        return match.device_prefix_len + match.host_hit_length

    def test_a_superseded_slice_is_dropped_without_a_backup(self):
        # The leaf is two windows long, so every slice above it is superseded.
        seq = [2] * 8 + [6] * 8
        for skip in (False, True):
            with self.subTest(skip=skip):
                cache, controller, path = self._cache(seq, skip=skip)
                top = path[0]
                slice_len = len(top.component_data[SWA].value)

                _evict_window(cache, slice_len)

                self.assertIsNone(top.component_data[SWA].value)
                if skip:
                    self.assertEqual(controller.waits, [])
                    self.assertIsNone(top.component_data[SWA].host_value)
                    self.assertFalse(cache.tree_core.is_backuped(top.id))
                else:
                    self.assertIsNotNone(top.component_data[SWA].host_value)
                    self.assertTrue(cache.tree_core.is_backuped(top.id))
                # Either way the whole path is resumable once it is on host.
                self.assertEqual(self._reusable(cache, seq), len(seq))

    def test_a_needed_slice_is_still_backed_up(self):
        # The 2-token leaf reaches into its parent's slice: that one is backed up.
        seq = [1] * 8 + [5] * 2
        cache, controller, path = self._cache(seq, skip=True)
        parent = path[-2]
        internal = sum(len(n.component_data[SWA].value) for n in path[:-1])

        _evict_window(cache, internal)

        self.assertIsNone(parent.component_data[SWA].value)
        self.assertIsNotNone(parent.component_data[SWA].host_value)
        self.assertEqual(self._reusable(cache, seq), len(seq))


class _FakeNode:
    """The fields SWAComponent._window_slice_needed reads of a tree node."""

    def __init__(self, key_len: int, *, swa: bool, full: bool = True, children=()):
        self.key = [0] * key_len
        self.component_data = {
            FULL: SimpleNamespace(value=None, host_value=object() if full else None),
            SWA: SimpleNamespace(value=None, host_value=object() if swa else None),
        }
        self.children = dict(enumerate(children))


class TestWindowSliceNeeded(CustomTestCase):
    """Which window slices host pressure may free (window of 4 tokens, pages of 1)."""

    def _needed(self, node: _FakeNode, *, host_leaves=()) -> bool:
        from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent

        comp = SimpleNamespace(
            tree_core=SimpleNamespace(
                evictable_host_leaves=set(host_leaves),
                page_size=1,
                swa_resume_stride=0,
            ),
            component_type=SWA,
            sliding_window_size=4,
            _SLICE_NEEDED_MAX_DEPTH=SWAComponent._SLICE_NEEDED_MAX_DEPTH,
        )
        comp._live_children = lambda n: SWAComponent._live_children(comp, n)
        comp._boundary_below = lambda n, held, depth, top=False: (
            SWAComponent._boundary_below(comp, n, held, depth, top)
        )
        comp._slice_reached_by_boundary = lambda n: (
            SWAComponent._slice_reached_by_boundary(comp, n)
        )
        comp._is_resume_point = lambda n: SWAComponent._is_resume_point(comp, n)
        return SWAComponent._window_slice_needed(comp, node)

    @staticmethod
    def _chunk(*, then=()) -> _FakeNode:
        """A prefill chunk below a checkpoint: a node without window KV, then the window."""
        return _FakeNode(4, swa=False, children=[_FakeNode(4, swa=True, children=then)])

    def test_a_chunk_checkpoint_is_superseded_by_the_next_one(self):
        # The next checkpoint is itself above a later node, so a match can end at it.
        later = _FakeNode(5, swa=True)
        self.assertFalse(self._needed(_FakeNode(4, swa=True, children=[self._chunk(then=[later])])))

    def test_the_last_page_of_a_leaf_does_not_count(self):
        # The next turn's match ends one page before the leaf's end.
        self.assertTrue(self._needed(_FakeNode(4, swa=True, children=[self._chunk()])))
        self.assertTrue(self._needed(_FakeNode(4, swa=True, children=[_FakeNode(4, swa=True)])))
        self.assertFalse(self._needed(_FakeNode(4, swa=True, children=[_FakeNode(5, swa=True)])))

    def test_the_last_checkpoint_before_a_node_without_window_kv_is_needed(self):
        node = _FakeNode(4, swa=True, children=[_FakeNode(3, swa=False)])
        self.assertTrue(self._needed(node))

    def test_a_short_child_reaches_into_the_slice(self):
        self.assertTrue(self._needed(_FakeNode(4, swa=True, children=[_FakeNode(2, swa=True)])))
        # ... even when a node below it would add up to a window with it.
        chained = _FakeNode(2, swa=True, children=[_FakeNode(6, swa=True)])
        self.assertTrue(self._needed(_FakeNode(4, swa=True, children=[chained])))

    def test_short_nodes_below_a_gap_count_from_the_gap(self):
        # Below a node without window KV, two short nodes and a later one add up.
        chain = _FakeNode(2, swa=True, children=[_FakeNode(2, swa=True, children=[_FakeNode(5, swa=True)])])
        self.assertFalse(
            self._needed(_FakeNode(4, swa=True, children=[_FakeNode(4, swa=False, children=[chain])]))
        )
        # A short leaf under the gap does not: the slice above is the last boundary.
        self.assertTrue(
            self._needed(
                _FakeNode(4, swa=True, children=[_FakeNode(4, swa=False, children=[_FakeNode(2, swa=True)])])
            )
        )
        # The measured shape: 2,304 without window KV, 1,792 with, then the last page.
        tail = _FakeNode(3, swa=True, children=[_FakeNode(1, swa=True)])
        self.assertTrue(
            self._needed(_FakeNode(4, swa=True, children=[_FakeNode(5, swa=False, children=[tail])]))
        )

    def test_one_dependent_path_keeps_the_slice(self):
        node = _FakeNode(
            4, swa=True, children=[_FakeNode(5, swa=True), _FakeNode(2, swa=True)]
        )
        self.assertTrue(self._needed(node))

    def test_dead_children_and_host_leaves(self):
        # Children without Full KV cannot be matched: the node ends its path.
        self.assertTrue(self._needed(_FakeNode(4, swa=True, children=[_FakeNode(5, swa=True, full=False)])))
        # A host leaf is evicted whole, never slice by slice.
        leaf = _FakeNode(4, swa=True)
        self.assertFalse(self._needed(leaf, host_leaves=[leaf]))

    def test_the_search_is_bounded(self):
        from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent

        node = _FakeNode(4, swa=True)
        tail = node
        for _ in range(SWAComponent._SLICE_NEEDED_MAX_DEPTH + 2):
            child = _FakeNode(4, swa=False)
            tail.children[0] = child
            tail = child
        tail.children[0] = _FakeNode(4, swa=True, children=[_FakeNode(5, swa=True)])
        # Too deep to prove superseded: kept.
        self.assertTrue(self._needed(node))


class TestCopyAheadSelection(CustomTestCase):
    def test_copy_ahead_tokens_follow_the_env_var_then_four_chunks(self):
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(None):
            self.assertEqual(
                resolve_copy_ahead_tokens(chunked_prefill_size=2048, page_size=64), 8192
            )
            # Chunked prefill off: the stand-in chunk sizes the window.
            self.assertEqual(
                resolve_copy_ahead_tokens(chunked_prefill_size=-1, page_size=64), 16384
            )
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(10):
            self.assertEqual(
                resolve_copy_ahead_tokens(chunked_prefill_size=2048, page_size=4), 12
            )
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(0):
            self.assertEqual(
                resolve_copy_ahead_tokens(chunked_prefill_size=2048, page_size=4), 0
            )

    def _cache_with(self, controller, *, pp_size: int = 1) -> UnifiedRadixCache:
        cache, _ = _build_cache()
        cache.cache_controller = controller
        cache.pp_size = pp_size
        return cache

    def test_only_raiden_write_back_single_pipeline_caches_copy_ahead(self):
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(None):
            cache = self._cache_with(_FakeRaidenController(host_capacity=8))
            attach_copy_ahead(cache=cache, chunked_prefill_size=2048)
            self.assertIsInstance(cache._write_back_copy_ahead, WriteBackCopyAhead)
            self.assertEqual(cache._write_back_copy_ahead.copy_ahead_tokens, 8192)

            cache = self._cache_with(
                _FakeRaidenController(host_capacity=8, write_policy="write_through")
            )
            attach_copy_ahead(cache=cache, chunked_prefill_size=2048)
            self.assertIsNone(cache._write_back_copy_ahead)

            generic = object.__new__(HybridCacheController)
            generic.write_policy = "write_back"
            cache = self._cache_with(generic)
            attach_copy_ahead(cache=cache, chunked_prefill_size=2048)
            self.assertIsNone(cache._write_back_copy_ahead)

            cache = self._cache_with(_FakeRaidenController(host_capacity=8), pp_size=2)
            attach_copy_ahead(cache=cache, chunked_prefill_size=2048)
            self.assertIsNone(cache._write_back_copy_ahead)

        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(0):
            cache = self._cache_with(_FakeRaidenController(host_capacity=8))
            attach_copy_ahead(cache=cache, chunked_prefill_size=2048)
            self.assertIsNone(cache._write_back_copy_ahead)

    def test_free_ahead_reserve_is_off_unless_the_env_var_sets_it(self):
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(None):
            with tpu_envs.SGLANG_TPU_HICACHE_FREE_AHEAD.override(None):
                cache = self._cache_with(_FakeRaidenController(host_capacity=8))
                attach_copy_ahead(cache=cache, chunked_prefill_size=2048)
                self.assertEqual(cache._write_back_copy_ahead.free_ahead_tokens, 0)
            with tpu_envs.SGLANG_TPU_HICACHE_FREE_AHEAD.override(100):
                cache = self._cache_with(_FakeRaidenController(host_capacity=8))
                attach_copy_ahead(cache=cache, chunked_prefill_size=2048)
                self.assertEqual(cache._write_back_copy_ahead.free_ahead_tokens, 100)


if __name__ == "__main__":
    unittest.main()
