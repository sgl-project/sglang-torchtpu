# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for deterministic HiCache lookahead async load-back."""

from __future__ import annotations

import pkgutil
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.cache_controller import CacheOperation, HiCacheAck
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hooks as tpu_hooks
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import hicache_dma_ordering, hicache_lookahead_load_back
from sglang_tpu.kv_free_fence import KVFreeFence, deferred_dma_read
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    _KV_PAGE_POOLS,
    BatchGateCounter,
    TpuDMAHybridCacheController,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _TrackedEvent:
    def __init__(self, name: str, *, done: bool = False, log: list[str] | None = None):
        self.name = name
        self.done = done
        self.sync_calls = 0
        self._log = log

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.done = True
        if self._log is not None:
            self._log.append(f"sync:{self.name}")


def _make_req(rid: str, tokens: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=list(tokens),
        output_ids=[],
        extra_key=None,
        cache_salt=None,
        to_finish=None,
        _compute_max_prefix_len=lambda total: total,
    )


class _FakeTreeCache:
    """Minimal deterministic stand-in for ``UnifiedRadixCache`` tracking locks,
    ``ongoing_load_back``, and host->device promotion."""

    def __init__(
        self,
        controller: TpuDMAHybridCacheController,
        *,
        full_available: int = 2048,
        full_evictable: int = 2048,
        page_size: int = 16,
        supports_mamba: bool = False,
        events_to_emit: list[_TrackedEvent] | None = None,
    ) -> None:
        self.cache_controller = controller
        self.page_size = page_size
        self._full_available = full_available
        self._full_evictable = full_evictable
        self._supports_mamba = supports_mamba
        self.buffer_pipeline = None
        self.linker = None
        self.ongoing_load_back: dict[int, tuple[int, int]] = {}
        self.device_lock_refs: dict[int, int] = {}
        self.host_lock_refs: dict[int, int] = {}
        self.host_nodes: dict[tuple[int, ...], tuple[int, int]] = {}
        self.device_nodes: set[int] = set()
        self.load_back_calls: list[tuple[int, int | None, object]] = []
        self._events = list(events_to_emit or [])
        self._pending_node_ids: list[int] = []
        self.token_to_kv_pool_allocator = SimpleNamespace(
            available_size=lambda: self._full_available,
            full_attn_allocator=SimpleNamespace(
                available_size=lambda: self._full_available,
                held_pages=object(),
            ),
            swa_attn_allocator=None,
        )

    def supports_mamba(self) -> bool:
        return self._supports_mamba

    def full_evictable_size(self) -> int:
        return self._full_evictable

    def window_evictable_size(self, _name: str) -> int:
        return 0

    def window_reprefill_tail_tokens(self, _req) -> int:
        return 0

    def match_prefix(self, params) -> MatchResult:
        toks = tuple(params.key.token_ids)
        entry = self.host_nodes.get(toks)
        if entry is None:
            return MatchResult(
                device_prefix_len=0,
                last_device_node=0,
                last_host_node=0,
                best_match_node=0,
                host_hit_length=0,
            )
        node_id, host_len = entry
        if node_id in self.device_nodes:
            # Already promoted to device HBM (device hit, host_hit_length == 0).
            return MatchResult(
                device_prefix_len=host_len,
                last_device_node=node_id,
                last_host_node=node_id,
                best_match_node=node_id,
                host_hit_length=0,
            )
        return MatchResult(
            device_prefix_len=0,
            last_device_node=0,
            last_host_node=node_id,
            best_match_node=node_id,
            host_hit_length=host_len,
        )

    def load_back(self, node_id: int, mem_quota: int | None = None, req=None) -> bool:
        self.load_back_calls.append((node_id, mem_quota, req))
        # Commit device presence and hold device + host locks on ongoing_load_back.
        self.device_nodes.add(node_id)
        self.device_lock_refs[node_id] = self.device_lock_refs.get(node_id, 0) + 1
        self.host_lock_refs[node_id] = self.host_lock_refs.get(node_id, 0) + 1
        self.ongoing_load_back[node_id] = (1, 1)
        self._pending_node_ids.append(node_id)
        self.cache_controller.load_queue.append(node_id)
        return True

    def ready_to_load_host_cache(self) -> int:
        if not self.cache_controller.load_queue:
            return -1
        node_ids = list(self._pending_node_ids)
        self._pending_node_ids.clear()
        self.cache_controller.load_queue.clear()
        counter: BatchGateCounter = self.cache_controller.layer_done_counter
        producer_id = counter.update_producer()
        event = self._events.pop(0) if self._events else _TrackedEvent("auto")
        counter.set_event(producer_id, event)
        counter.record_in_flight(event)
        self.cache_controller.ack_load_queue.append(
            HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=event,
                node_ids=node_ids,
                num_tokens=128,
            )
        )
        return producer_id

    def loading_check(self) -> None:
        while self.cache_controller.ack_load_queue:
            ack = self.cache_controller.ack_load_queue[0]
            if not ack.finish_event.query():
                break
            self.cache_controller.ack_load_queue.pop(0)
            for nid in ack.node_ids:
                receipt = self.ongoing_load_back.pop(nid, None)
                if receipt is not None:
                    dev_l, host_l = receipt
                    self.device_lock_refs[nid] -= dev_l
                    self.host_lock_refs[nid] -= host_l


def _make_controller(num_counters: int = 8) -> TpuDMAHybridCacheController:
    ctrl = object.__new__(TpuDMAHybridCacheController)
    ctrl.layer_done_counter = BatchGateCounter(num_counters=num_counters)
    ctrl.load_queue = []
    ctrl.ack_load_queue = []
    ctrl.write_queue = []
    ctrl.ack_write_queue = []
    ctrl.kv_free_fence = None
    return ctrl


class TestHiCacheLookaheadLoadBack(CustomTestCase):
    def test_disabled_by_default_is_noop(self):
        self.assertFalse(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK.get())
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl)
        req = _make_req("r1", [1, 2, 3, 4])
        tree.host_nodes[(1, 2, 3, 4)] = (10, 256)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req],
            chunked_prefill_size=64,
            disaggregation_mode=DisaggregationMode.NULL,
        )
        batch = SimpleNamespace(hicache_consumer_index=-1)
        plan = SimpleNamespace(batch_to_run=batch, running_batch=None)

        hicache_lookahead_load_back.record_pre_build_seq(scheduler)
        hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
            plan, scheduler
        )
        hicache_lookahead_load_back.gate_lookahead_before_run_batch(scheduler, batch)

        self.assertEqual(tree.load_back_calls, [])
        self.assertFalse(hasattr(batch, "_tpu_hicache_load_seq"))
        self.assertEqual(ctrl.layer_done_counter.latest_seq, 0)

    def test_read_before_dma_complete_wait_on_step_t_plus_1_with_zero_host_hit(self):
        ev1 = _TrackedEvent("lookahead_req1", done=False)
        ev2 = _TrackedEvent("lookahead_req2", done=False)
        ctrl = _make_controller()
        counter = ctrl.layer_done_counter
        tree = _FakeTreeCache(ctrl, events_to_emit=[ev1, ev2])
        req1 = _make_req("r1", [10, 11, 12, 13])
        req2 = _make_req("r2", [20, 21, 22, 23])
        tree.host_nodes[(10, 11, 12, 13)] = (101, 512)
        tree.host_nodes[(20, 21, 22, 23)] = (102, 512)

        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req1],
            chunked_prefill_size=128,
            disaggregation_mode=DisaggregationMode.NULL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            # Step t: batch_0 has no host hit; lookahead starts ev1 (seq=1) for req1.
            batch_0 = SimpleNamespace(hicache_consumer_index=-1)
            plan_0 = SimpleNamespace(batch_to_run=batch_0, running_batch=None)
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                plan_0, scheduler
            )
            self.assertEqual(batch_0._tpu_hicache_load_seq, 0)
            self.assertEqual(counter.latest_seq, 1)

            # Running batch_0 must NOT wait on ev1 (full overlap with batch_0 forward).
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, batch_0
            )
            counter.set_consumer(batch_0.hicache_consumer_index)
            counter.wait()
            self.assertEqual(ev1.sync_calls, 0)

            # Step t+1: req1 leaves waiting_queue and is admitted as an HBM hit
            # (host_hit_length == 0 -> hicache_consumer_index == -1), while req2
            # arrives in waiting_queue. Lookahead starts ev2 (seq=2) for req2.
            scheduler.waiting_queue[:] = [req2]
            batch_1 = SimpleNamespace(hicache_consumer_index=-1)
            plan_1 = SimpleNamespace(batch_to_run=batch_1, running_batch=None)
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                plan_1, scheduler
            )
            self.assertEqual(batch_1._tpu_hicache_pre_build_seq, 1)
            self.assertEqual(batch_1._tpu_hicache_load_seq, 1)
            self.assertEqual(counter.latest_seq, 2)

            # Running batch_1 MUST wait on ev1 inside CompiledForwardShim's
            # counter.wait() EVEN THOUGH consumer_index == -1, while NOT waiting
            # on step t+1's new lookahead ev2!
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, batch_1
            )
            counter.set_consumer(batch_1.hicache_consumer_index)
            counter.wait()
            self.assertEqual(ev1.sync_calls, 1)
            self.assertEqual(ev2.sync_calls, 0)

    def test_pd_prefill_waits_for_prior_lookahead_before_early_send(self):
        log: list[str] = []
        ev_prior = _TrackedEvent("prior_lookahead", done=False, log=log)
        ev_batch = _TrackedEvent("batch_own_load", done=False, log=log)
        ev_next = _TrackedEvent("next_lookahead", done=False, log=log)
        ctrl = _make_controller()
        counter = ctrl.layer_done_counter
        tree = _FakeTreeCache(ctrl, events_to_emit=[ev_prior, ev_batch, ev_next])
        req1 = _make_req("r1", [1, 2])
        req2 = _make_req("r2", [3, 4])
        tree.host_nodes[(1, 2)] = (201, 256)
        tree.host_nodes[(3, 4)] = (202, 256)

        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req1],
            chunked_prefill_size=64,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            # Step t: lookahead loads req1 (ev_prior, seq=1).
            batch_0 = SimpleNamespace(hicache_consumer_index=-1)
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=batch_0), scheduler
            )
            self.assertEqual(counter.latest_seq, 1)

            # Step t+1: req1 admitted alongside another req that triggers a fresh
            # batch load (ev_batch, seq=2), while req2 arrives in waiting_queue.
            # Lookahead loads req2 (ev_next, seq=3).
            scheduler.waiting_queue[:] = [req2]
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            tree.load_back(999, mem_quota=1024, req=None)
            batch_slot = tree.ready_to_load_host_cache()
            batch_1 = SimpleNamespace(hicache_consumer_index=batch_slot)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=batch_1), scheduler
            )
            self.assertEqual(batch_1._tpu_hicache_pre_build_seq, 1)
            self.assertEqual(batch_1._tpu_hicache_load_seq, 2)
            self.assertEqual(counter.latest_seq, 3)

            # BEFORE run_batch (ahead of maybe_send_cached_prefix_chunk):
            # must synchronize ev_prior (seq <= 1), NOT ev_batch (seq=2) and
            # NOT ev_next (seq=3).
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, batch_1
            )
            log.append("early_send")
            self.assertEqual(ev_prior.sync_calls, 1)
            self.assertEqual(ev_batch.sync_calls, 0)
            self.assertEqual(ev_next.sync_calls, 0)

            # Then CompiledForwardShim calls counter.wait(): synchronizes ev_batch
            # (seq=2) before forward, while ev_next (seq=3) continues overlapping.
            counter.set_consumer(batch_1.hicache_consumer_index)
            counter.wait()
            self.assertEqual(
                log, ["sync:prior_lookahead", "early_send", "sync:batch_own_load"]
            )
            self.assertEqual(ev_next.sync_calls, 0)

    def test_decode_batch_does_not_wait_on_waiting_queue_lookahead(self):
        ev = _TrackedEvent("lookahead", done=False)
        ctrl = _make_controller()
        counter = ctrl.layer_done_counter
        tree = _FakeTreeCache(ctrl, events_to_emit=[ev])
        req = _make_req("r1", [5, 6])
        tree.host_nodes[(5, 6)] = (301, 256)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req],
            chunked_prefill_size=64,
            disaggregation_mode=DisaggregationMode.NULL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            # Prefill returned None (running decode batch active); lookahead
            # still starts ev (seq=1) to overlap the decode forward.
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )
            self.assertEqual(counter.latest_seq, 1)

            # Decode batch carries no lookahead watermark -> does not wait.
            decode_batch = SimpleNamespace(
                hicache_consumer_index=-1, forward_mode=ForwardMode.DECODE
            )
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, decode_batch
            )
            counter.set_consumer(-1)
            counter.wait()
            self.assertEqual(ev.sync_calls, 0)

            # Even a decode batch promoted from a prior prefill ScheduleBatch
            # (carrying a stale _tpu_hicache_load_seq) must not wait.
            recycled_decode = SimpleNamespace(
                hicache_consumer_index=-1,
                forward_mode=ForwardMode.DECODE,
                _tpu_hicache_pre_build_seq=1,
                _tpu_hicache_load_seq=1,
            )
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, recycled_decode
            )
            counter.set_consumer(-1)
            counter.wait()
            self.assertEqual(ev.sync_calls, 0)

    def test_multi_step_overlap_depth_never_overwrites_or_drops_in_flight_future(self):
        counter = BatchGateCounter()
        self.assertGreaterEqual(counter.num_counters, 4)
        self.assertEqual(counter.num_counters, 16)

        events = [_TrackedEvent(f"ev{i}", done=False) for i in range(6)]
        seqs = []
        for ev in events:
            slot = counter.update_producer()
            counter.set_event(slot, ev)
            seqs.append(counter.record_in_flight(ev))

        self.assertEqual(seqs, [1, 2, 3, 4, 5, 6])
        self.assertTrue(all(ev.sync_calls == 0 for ev in events))
        self.assertTrue(counter.has_pending_up_to(3))

        # Wait up to seq 3: only ev0..ev2 synchronize; ev3..ev5 remain in-flight.
        counter.wait_up_to(3)
        self.assertEqual([ev.sync_calls for ev in events], [1, 1, 1, 0, 0, 0])
        self.assertFalse(counter.has_pending_up_to(3))
        self.assertTrue(counter.has_pending_up_to(6))

        # Fill remaining 10 ring slots (6..15), then wrap around to slot 0
        # (already synced), and continue to slot 3 (still unfinished) ->
        # update_producer must safely synchronize ev3 before reusing slot 3!
        for i in range(6, 20):
            ev = _TrackedEvent(f"ev{i}", done=False)
            slot = counter.update_producer()
            counter.set_event(slot, ev)
            counter.record_in_flight(ev)
        self.assertEqual(events[3].sync_calls, 1)

    def test_cancellation_cleanup_and_no_double_load_leave_zero_leaked_locks(self):
        ev = _TrackedEvent("lookahead", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, events_to_emit=[ev])
        req = _make_req("r_cancel", [42, 43, 44])
        tree.host_nodes[(42, 43, 44)] = (401, 256)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req],
            chunked_prefill_size=64,
            disaggregation_mode=DisaggregationMode.NULL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )
            self.assertEqual(len(tree.load_back_calls), 1)
            # Load-back MUST pass req=None so req owns zero lookahead locks.
            self.assertIsNone(tree.load_back_calls[0][2])
            self.assertEqual(tree.device_lock_refs[401], 1)
            self.assertEqual(tree.host_lock_refs[401], 1)

            # Second tick while req is still queued: MUST NOT double-load.
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )
            self.assertEqual(len(tree.load_back_calls), 1)

        # Client aborts req before admission; waiting_queue drops req.
        scheduler.waiting_queue.clear()

        # Once DMA lands, loading_check reaps ack and releases all locks cleanly.
        ev.done = True
        tree.loading_check()
        self.assertEqual(tree.device_lock_refs[401], 0)
        self.assertEqual(tree.host_lock_refs[401], 0)
        self.assertEqual(tree.ongoing_load_back, {})
        self.assertEqual(ctrl.ack_load_queue, [])

    def test_guards_skip_mamba_tight_capacity_and_order_h2d_before_d2h(self):
        # 1. Mamba skipped.
        ctrl = _make_controller()
        mamba_tree = _FakeTreeCache(ctrl, supports_mamba=True)
        req = _make_req("r1", [1, 2])
        mamba_tree.host_nodes[(1, 2)] = (501, 256)
        sched = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=mamba_tree,
            waiting_queue=[req],
            chunked_prefill_size=64,
            disaggregation_mode=DisaggregationMode.NULL,
        )
        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), sched
            )
        self.assertEqual(mamba_tree.load_back_calls, [])

        # 2. Insufficient headroom after reserving chunked_prefill_size skipped.
        tight_tree = _FakeTreeCache(ctrl, full_available=128, full_evictable=64)
        tight_tree.host_nodes[(1, 2)] = (502, 256)
        sched.tree_cache = tight_tree
        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), sched
            )
        self.assertEqual(tight_tree.load_back_calls, [])

        # 3. Lookahead H2D enters DMA FIFO before hicache_dma_ordering flushes D2H.
        fifo: list[str] = []
        fence = KVFreeFence(synchronize_device=lambda: None)
        fence.set_defer_after_callbacks(True)
        deferred_dma_read(fence, lambda: (fifo.append("d2h"), NOOP_EVENT)[1])

        ctrl2 = _make_controller()
        tree2 = _FakeTreeCache(
            ctrl2,
            events_to_emit=[_TrackedEvent("lookahead_h2d", done=False)],
        )
        orig_ready = tree2.ready_to_load_host_cache

        def tracked_ready():
            fifo.append("lookahead_h2d")
            return orig_ready()

        tree2.ready_to_load_host_cache = tracked_ready
        tree2.host_nodes[(1, 2)] = (503, 256)
        sched2 = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree2,
            waiting_queue=[req],
            chunked_prefill_size=64,
            kv_free_fence=fence,
            pp_kv_free_fence=None,
            disaggregation_mode=DisaggregationMode.NULL,
        )

        def inner_prefill(s):
            hicache_lookahead_load_back.record_pre_build_seq(s)
            plan = SimpleNamespace(batch_to_run=None, running_batch=None)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(plan, s)
            return plan

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_dma_ordering.flush_d2h_after_prefill_build(inner_prefill, sched2)
        self.assertEqual(fifo, ["lookahead_h2d", "d2h"])

    def test_multi_request_waiting_queue_packs_microbatch_into_single_merged_dma(self):
        ev = _TrackedEvent("merged_microbatch", done=False)
        ctrl = _make_controller()
        counter = ctrl.layer_done_counter
        tree = _FakeTreeCache(
            ctrl, full_available=4096, full_evictable=0, events_to_emit=[ev]
        )
        # Three warm requests with 40 new tokens each (120 >= chunk_size=100)
        # plus a 4th request that falls into the subsequent microbatch.
        r1 = _make_req("r1", list(range(0, 240)))
        r2 = _make_req("r2", list(range(1000, 1240)))
        r3 = _make_req("r3", list(range(2000, 2240)))
        r4 = _make_req("r4", list(range(3000, 3240)))
        tree.host_nodes[tuple(r1.origin_input_ids)] = (601, 200)
        tree.host_nodes[tuple(r2.origin_input_ids)] = (602, 200)
        tree.host_nodes[tuple(r3.origin_input_ids)] = (603, 200)
        tree.host_nodes[tuple(r4.origin_input_ids)] = (604, 200)

        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[r1, r2, r3, r4],
            chunked_prefill_size=100,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.NULL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )

        # r1..r3 loaded in ONE merged ready_to_load_host_cache() batch (1 seq),
        # while r4 waits for the next microbatch once new_tokens_accum >= 100.
        self.assertEqual([c[0] for c in tree.load_back_calls], [601, 602, 603])
        self.assertTrue(all(c[2] is None for c in tree.load_back_calls))
        self.assertEqual(counter.latest_seq, 1)
        self.assertEqual(len(ctrl.ack_load_queue), 1)
        self.assertEqual(ctrl.ack_load_queue[0].node_ids, [601, 602, 603])

    def test_pd_prefill_bootstrap_queue_lookahead_overlaps_bootstrap_wait(self):
        ev = _TrackedEvent("bootstrap_lookahead", done=False)
        ctrl = _make_controller()
        counter = ctrl.layer_done_counter
        # Headroom = 2048 + 0 - 128 = 1920 -> bootstrap budget = 960 tokens.
        tree = _FakeTreeCache(
            ctrl, full_available=2048, full_evictable=0, events_to_emit=[ev]
        )
        aborted = _make_req("r_abort", [1, 2, 3])
        aborted.to_finish = "ABORT"
        b1 = _make_req("b1", list(range(10, 40)))
        b2 = _make_req("b2", list(range(50, 80)))
        b3 = _make_req("b3", list(range(90, 120)))
        tree.host_nodes[tuple(aborted.origin_input_ids)] = (700, 200)
        tree.host_nodes[tuple(b1.origin_input_ids)] = (701, 500)
        tree.host_nodes[tuple(b2.origin_input_ids)] = (702, 400)
        # b3 (400) would push bootstrap total to 1300 > 960 cap -> stops cleanly.
        tree.host_nodes[tuple(b3.origin_input_ids)] = (703, 400)

        bootstrap_q = SimpleNamespace(queue=[aborted, b1, b2, b3])
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[],
            disagg_prefill_bootstrap_queue=bootstrap_q,
            chunked_prefill_size=128,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            # Step t (idle waiting for Decode bootstrap): loads b1 + b2 only,
            # skipping aborted req and respecting the 50% bootstrap cap.
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )
            self.assertEqual([c[0] for c in tree.load_back_calls], [701, 702])
            self.assertTrue(all(c[2] is None for c in tree.load_back_calls))
            self.assertEqual(counter.latest_seq, 1)

            # b2 fails bootstrap and is dropped; b1 completes bootstrap and is
            # admitted on step t+1 as an HBM hit. PD prefill must wait on seq=1
            # before early-send!
            bootstrap_q.queue.clear()
            batch_1 = SimpleNamespace(hicache_consumer_index=-1)
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=batch_1), scheduler
            )
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, batch_1
            )
            self.assertEqual(ev.sync_calls, 1)

        # Reaping the completed ack releases all locks (including dropped b2).
        ev.done = True
        tree.loading_check()
        self.assertEqual(tree.device_lock_refs[701], 0)
        self.assertEqual(tree.device_lock_refs[702], 0)
        self.assertEqual(tree.ongoing_load_back, {})

    def test_hook_targets_resolve_and_register_before_dma_ordering(self):
        for target, _hook, _hook_type in hicache_lookahead_load_back.hook_specs():
            obj_path, attr_name = target.rsplit(".", 1)
            obj = pkgutil.resolve_name(obj_path)
            self.assertTrue(
                hasattr(obj, attr_name), f"Hook target {target!r} does not exist"
            )

        lookahead_idx = [
            i
            for i, (t, fn, _) in enumerate(tpu_hooks.HOOKS)
            if t == "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill"
            and fn
            is hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build
        ]
        ordering_idx = [
            i
            for i, (t, fn, _) in enumerate(tpu_hooks.HOOKS)
            if t == "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill"
            and fn is hicache_dma_ordering.flush_d2h_after_prefill_build
        ]
        self.assertEqual(len(lookahead_idx), 1)
        self.assertEqual(len(ordering_idx), 1)
        self.assertLess(lookahead_idx[0], ordering_idx[0])

    def test_cold_prompts_ahead_of_warm_turns_do_not_block_lookahead(self):
        ev = _TrackedEvent("warm_behind_cold", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, full_available=4096, full_evictable=0, events_to_emit=[ev]
        )
        # 10 cold prompts (exceeding both chunk_size=100 and _MAX_LOOKAHEAD_REQS=8)
        # followed by two warm turns sitting in host DRAM.
        cold_reqs = [
            _make_req(f"cold_{i}", list(range(10000 + i * 500, 10000 + i * 500 + 300)))
            for i in range(10)
        ]
        warm1 = _make_req("warm_1", list(range(100, 340)))
        warm2 = _make_req("warm_2", list(range(500, 740)))
        tree.host_nodes[tuple(warm1.origin_input_ids)] = (801, 200)
        tree.host_nodes[tuple(warm2.origin_input_ids)] = (802, 200)

        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[*cold_reqs, warm1, warm2],
            chunked_prefill_size=100,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )

        self.assertEqual([c[0] for c in tree.load_back_calls], [801, 802])
        self.assertEqual(ctrl.layer_done_counter.latest_seq, 1)

    def test_already_hbm_resident_warm_turns_stop_ping_pong_thrashing(self):
        ctrl = _make_controller()
        # Tight HBM: 1000 reserve + 1600 tokens = room for 8 warm turns (200 each).
        # Once loaded and unlocked (evictable=1600, free=1000), subtracting
        # resident_tokens must prevent loading w_8..w_15 and evicting w_0..w_7.
        tree = _FakeTreeCache(ctrl, full_available=2600, full_evictable=0)
        reqs = [
            _make_req(f"w_{i}", list(range(i * 500, i * 500 + 220))) for i in range(16)
        ]
        for i, req in enumerate(reqs):
            tree.host_nodes[tuple(req.origin_input_ids)] = (900 + i, 200)

        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=reqs,
            chunked_prefill_size=1000,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            # Tick 1 loads at most _MAX_LOOKAHEAD_REQS (8) warm requests.
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )
            expected_first = [900 + i for i in range(8)]
            self.assertEqual([c[0] for c in tree.load_back_calls], expected_first)

            # Complete tick 1's H2D so nodes 900..907 are unlocked & resident in HBM
            # (occupying 1600 evictable tokens, leaving only full_reserve=1000 free).
            for ack in ctrl.ack_load_queue:
                ack.finish_event.done = True
            tree.loading_check()
            tree._full_available = 1000
            tree._full_evictable = 1600

            # Tick 2 while reqs[0..7] are still queued and resident in HBM:
            # subtracting resident_tokens (1600) from evictable HBM stops
            # ping-pong loading 908..915.
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )
            self.assertEqual([c[0] for c in tree.load_back_calls], expected_first)

    def test_bootstrap_queue_lookahead_never_evicts_live_hbm(self):
        ctrl = _make_controller()
        # Free HBM equals full_reserve (128); all remaining HBM is evictable
        # live radix cache (4096). Bootstrap lookahead must not evict it.
        tree = _FakeTreeCache(ctrl, full_available=128, full_evictable=4096)
        b1 = _make_req("b1", list(range(10, 40)))
        tree.host_nodes[tuple(b1.origin_input_ids)] = (950, 500)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[],
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[b1]),
            chunked_prefill_size=128,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )

        self.assertEqual(tree.load_back_calls, [])


class _FakeDraftSwaSidecar:
    def __init__(self, target_to_draft_page: dict[int, int], *, page_size: int = 16):
        self.page_size = page_size
        self.target_to_draft_page = torch.zeros(256, dtype=torch.int64)
        for target_p, draft_p in target_to_draft_page.items():
            self.target_to_draft_page[target_p] = draft_p
        self.mapping = torch.zeros(256 * page_size, dtype=torch.int64)

    def translate_pages(self, target_swa_pages: torch.Tensor) -> torch.Tensor:
        pages = target_swa_pages.to(device="cpu", dtype=torch.int64)
        return torch.where(
            pages > 0,
            self.target_to_draft_page[pages.clamp(min=0)],
            torch.zeros_like(pages),
        )

    def translate_page_list(self, pages: list[int]) -> list[int]:
        return self.translate_pages(torch.as_tensor(pages, dtype=torch.int64)).tolist()


class TestSelectivePageGatedLookaheadAndMultiChunk:
    @pytest.mark.parametrize(
        "entry_pages,consumer_pages,expect_sync",
        [
            (
                {PoolName.KV: frozenset({10, 11})},
                {
                    PoolName.KV: frozenset({11, 20}),
                    PoolName.SWA: frozenset(),
                    PoolName.DRAFT_SWA: frozenset(),
                },
                True,
            ),
            (
                {PoolName.KV: frozenset({10}), PoolName.SWA: frozenset({30})},
                {
                    PoolName.KV: frozenset({99}),
                    PoolName.SWA: frozenset({30}),
                    PoolName.DRAFT_SWA: frozenset(),
                },
                True,
            ),
            (
                {
                    PoolName.KV: frozenset({10}),
                    PoolName.SWA: frozenset({30}),
                    PoolName.DRAFT_SWA: frozenset({77}),
                },
                {
                    PoolName.KV: frozenset({99}),
                    PoolName.SWA: frozenset({88}),
                    PoolName.DRAFT_SWA: frozenset({77}),
                },
                True,
            ),
            (
                {PoolName.KV: frozenset({10}), PoolName.SWA: frozenset({30})},
                {pool: frozenset() for pool in _KV_PAGE_POOLS},
                False,
            ),
            (
                {
                    PoolName.KV: frozenset({10}),
                    PoolName.SWA: frozenset({30}),
                    PoolName.DRAFT_SWA: frozenset({77}),
                },
                {
                    PoolName.KV: frozenset({50}),
                    PoolName.SWA: frozenset({60}),
                    PoolName.DRAFT_SWA: frozenset({80}),
                },
                False,
            ),
            (
                None,
                {pool: frozenset() for pool in _KV_PAGE_POOLS},
                True,
            ),
            (
                {PoolName.KV: frozenset({10})},
                None,
                True,
            ),
            (
                {PoolName.DRAFT: frozenset({42})},
                {PoolName.KV: frozenset({99})},
                True,
            ),
        ],
        ids=[
            "full_hit",
            "swa_only_hit",
            "draft_swa_only_hit",
            "cold_batch_skips",
            "disjoint_warm_hbm_skips",
            "unscoped_entry_waits",
            "unscoped_consumer_waits",
            "missing_pool_key_waits",
        ],
    )
    def test_batch_gate_counter_selective_page_filtering(
        self, entry_pages, consumer_pages, expect_sync
    ):
        counter = BatchGateCounter()
        ev = _TrackedEvent("load_1", done=False)
        seq = counter.record_in_flight(ev, page_ids_by_pool=entry_pages)

        assert (
            counter.has_pending_up_to(seq, page_ids_by_pool=consumer_pages)
            is expect_sync
        )
        counter.wait_up_to(seq, page_ids_by_pool=consumer_pages)
        assert ev.sync_calls == (1 if expect_sync else 0)

        if not expect_sync:
            # Disjoint entry MUST remain in _in_flight so the actual reader
            # still synchronizes it on a later step.
            assert counter.has_pending_up_to(seq, page_ids_by_pool=entry_pages)
            counter.wait_up_to(seq, page_ids_by_pool=entry_pages)
            assert ev.sync_calls == 1

    @pytest.mark.parametrize(
        "extra_pool_name,expect_scoped",
        [
            (PoolName.DRAFT_SWA, True),
            (PoolName.MAMBA, False),
        ],
        ids=["kv_swa_draft_swa_scoped", "mamba_state_slot_unscoped"],
    )
    def test_controller_extract_load_page_ids_and_start_loading(
        self, extra_pool_name, expect_scoped
    ):
        page_size = 16
        sidecar = _FakeDraftSwaSidecar({5: 41, 6: 42}, page_size=page_size)
        ev = _TrackedEvent("dma", done=False)

        def _make_pool(translator=None):
            return SimpleNamespace(
                page_size=page_size,
                _device_page_translator=translator,
                load_all_layer=lambda *_a, **_kw: ev,
            )

        kv_entry = SimpleNamespace(
            name=PoolName.KV, host_pool=_make_pool(), device_pool=object()
        )
        swa_entry = SimpleNamespace(
            name=PoolName.SWA, host_pool=_make_pool(), device_pool=object()
        )
        extra_entry = SimpleNamespace(
            name=extra_pool_name,
            host_pool=_make_pool(
                sidecar.translate_page_list
                if extra_pool_name == PoolName.DRAFT_SWA
                else None
            ),
            device_pool=object(),
        )
        ctrl = _make_controller()
        ctrl.mem_pool_host = SimpleNamespace(
            anchor_entry=kv_entry,
            entry_map={
                PoolName.KV: kv_entry,
                PoolName.SWA: swa_entry,
                extra_pool_name: extra_entry,
            },
        )
        ctrl._num_tokens_by_pool = lambda _op: {}
        ctrl._transfer_num_bytes = lambda _op: 0

        op = CacheOperation(
            host_indices=torch.arange(16, 48, dtype=torch.int64),
            device_indices=torch.cat(
                [
                    torch.arange(10 * page_size, 11 * page_size, dtype=torch.int64),
                    torch.arange(12 * page_size, 13 * page_size, dtype=torch.int64),
                ]
            ),
            node_id=1,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.SWA,
                    host_indices=torch.arange(16, 48, dtype=torch.int64),
                    device_indices=torch.cat(
                        [
                            torch.arange(
                                5 * page_size, 6 * page_size, dtype=torch.int64
                            ),
                            torch.arange(
                                6 * page_size, 7 * page_size, dtype=torch.int64
                            ),
                        ]
                    ),
                ),
                PoolTransfer(
                    name=extra_pool_name,
                    host_indices=torch.arange(16, 48, dtype=torch.int64),
                    device_indices=torch.cat(
                        [
                            torch.arange(
                                5 * page_size, 6 * page_size, dtype=torch.int64
                            ),
                            torch.arange(
                                6 * page_size, 7 * page_size, dtype=torch.int64
                            ),
                        ]
                    ),
                ),
            ],
        )
        ctrl.load_queue.append(op)
        ctrl.start_loading()

        assert ctrl.layer_done_counter.latest_seq == 1
        _seq, _event, recorded_pages = ctrl.layer_done_counter._in_flight[0]
        if expect_scoped:
            assert recorded_pages == {
                PoolName.KV: frozenset({10, 12}),
                PoolName.SWA: frozenset({5, 6}),
                PoolName.DRAFT_SWA: frozenset({41, 42}),
            }
        else:
            assert recorded_pages is None

    @pytest.mark.parametrize(
        "mode,batch_kind,expect_sync",
        [
            (DisaggregationMode.PREFILL, "cold", False),
            (DisaggregationMode.PREFILL, "disjoint_warm_hbm", False),
            (DisaggregationMode.PREFILL, "overlap_kv", True),
            (DisaggregationMode.PREFILL, "overlap_swa", True),
            (DisaggregationMode.PREFILL, "overlap_draft_swa", True),
            (DisaggregationMode.PREFILL, "missing_req_to_token", True),
            (DisaggregationMode.NULL, "cold", False),
            (DisaggregationMode.NULL, "disjoint_warm_hbm", False),
            (DisaggregationMode.NULL, "overlap_kv", True),
        ],
        ids=[
            "pd_cold_skips",
            "pd_disjoint_warm_skips",
            "pd_overlap_kv_waits",
            "pd_overlap_swa_waits",
            "pd_overlap_draft_swa_waits",
            "pd_missing_metadata_waits",
            "null_cold_skips",
            "null_disjoint_warm_skips",
            "null_overlap_kv_waits",
        ],
    )
    def test_gate_lookahead_before_run_batch_selective_waits(
        self, mode, batch_kind, expect_sync
    ):
        page_size = 16
        ctrl = _make_controller()
        counter = ctrl.layer_done_counter
        ev_lookahead = _TrackedEvent("lookahead_A", done=False)
        counter.record_in_flight(
            ev_lookahead,
            page_ids_by_pool={
                PoolName.KV: frozenset({10}),
                PoolName.SWA: frozenset({20}),
                PoolName.DRAFT_SWA: frozenset({30}),
            },
        )

        # Build host-resident req_to_token + full_to_swa + draft_swa_sidecar.
        req_to_token = torch.zeros((4, 64), dtype=torch.int64)
        full_to_swa = torch.zeros(256 * page_size, dtype=torch.int64)
        sidecar = _FakeDraftSwaSidecar({20: 30, 21: 31, 22: 30}, page_size=page_size)

        if batch_kind == "disjoint_warm_hbm":
            # Full page 50 -> SWA page 21 -> DRAFT_SWA page 31 (all disjoint).
            req_to_token[0, :page_size] = torch.arange(50 * page_size, 51 * page_size)
            full_to_swa[50 * page_size : 51 * page_size] = torch.arange(
                21 * page_size, 22 * page_size
            )
            sidecar.mapping[50 * page_size : 51 * page_size] = torch.arange(
                31 * page_size, 32 * page_size
            )
        elif batch_kind == "overlap_kv":
            req_to_token[0, :page_size] = torch.arange(10 * page_size, 11 * page_size)
            full_to_swa[10 * page_size : 11 * page_size] = torch.arange(
                21 * page_size, 22 * page_size
            )
        elif batch_kind == "overlap_swa":
            req_to_token[0, :page_size] = torch.arange(50 * page_size, 51 * page_size)
            full_to_swa[50 * page_size : 51 * page_size] = torch.arange(
                20 * page_size, 21 * page_size
            )
        elif batch_kind == "overlap_draft_swa":
            # Full page 50 -> SWA page 22 (disjoint) -> DRAFT_SWA page 30 (overlap!).
            req_to_token[0, :page_size] = torch.arange(50 * page_size, 51 * page_size)
            full_to_swa[50 * page_size : 51 * page_size] = torch.arange(
                22 * page_size, 23 * page_size
            )
            sidecar.mapping[50 * page_size : 51 * page_size] = torch.arange(
                30 * page_size, 31 * page_size
            )

        tree = _FakeTreeCache(ctrl, page_size=page_size)
        tree.token_to_kv_pool_allocator = SimpleNamespace(
            full_attn_allocator=SimpleNamespace(page_size=page_size),
            swa_attn_allocator=SimpleNamespace(page_size=page_size),
            full_to_swa_index_mapping=full_to_swa,
            draft_swa_sidecar=sidecar,
        )
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0))
        batch = SimpleNamespace(
            hicache_consumer_index=-1,
            forward_mode=ForwardMode.EXTEND,
            reqs=[req],
            prefix_lens=[0 if batch_kind == "cold" else page_size],
            _tpu_hicache_pre_build_seq=1,
            _tpu_hicache_load_seq=1,
        )
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            disaggregation_mode=mode,
            req_to_token_pool=(
                None
                if batch_kind == "missing_req_to_token"
                else SimpleNamespace(req_to_token=req_to_token)
            ),
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, batch
            )
            if mode == DisaggregationMode.PREFILL:
                assert ev_lookahead.sync_calls == (1 if expect_sync else 0)
            counter.set_consumer(-1)
            counter.wait()
            assert ev_lookahead.sync_calls == (1 if expect_sync else 0)

            if not expect_sync:
                # Subsequent batch that ACTUALLY reads page 10 must still wait!
                req_to_token[1, :page_size] = torch.arange(
                    10 * page_size, 11 * page_size
                )
                req_b = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=1))
                batch_b = SimpleNamespace(
                    hicache_consumer_index=-1,
                    forward_mode=ForwardMode.EXTEND,
                    reqs=[req_b],
                    prefix_lens=[page_size],
                    _tpu_hicache_pre_build_seq=1,
                    _tpu_hicache_load_seq=1,
                )
                hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                    scheduler, batch_b
                )
                counter.set_consumer(-1)
                counter.wait()
                assert ev_lookahead.sync_calls == 1

    @pytest.mark.parametrize(
        "max_chunks,expected_count",
        [(1, 3), (4, 10)],
        ids=["default_1_chunk", "deep_4_chunks"],
    )
    def test_max_chunks_scales_multi_microbatch_lookahead_packing(
        self, max_chunks, expected_count
    ):
        ev = _TrackedEvent("deep_pack", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, full_available=16384, full_evictable=0, events_to_emit=[ev]
        )
        # 14 warm requests, each with 40 new tokens (chunk_size=100 -> 3 reqs/chunk).
        reqs = []
        for i in range(14):
            req = _make_req(f"r_{i}", list(range(i * 500, i * 500 + 240)))
            tree.host_nodes[tuple(req.origin_input_ids)] = (1000 + i, 200)
            reqs.append(req)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=reqs,
            chunked_prefill_size=100,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS,
                "get",
                return_value=max_chunks,
            ),
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )

        assert len(tree.load_back_calls) == expected_count
        assert ctrl.layer_done_counter.latest_seq == 1

    @pytest.mark.parametrize(
        "failure_mode",
        ["oversized_head", "load_back_returns_false"],
        ids=["skip_oversized_candidate", "skip_failed_load_back"],
    )
    def test_continue_past_unfit_or_failed_candidate(self, failure_mode):
        ev = _TrackedEvent("skip_head", done=False)
        ctrl = _make_controller()
        # Headroom = 1024 - 128 = 896 tokens.
        tree = _FakeTreeCache(
            ctrl, full_available=1024, full_evictable=0, events_to_emit=[ev]
        )
        r_head = _make_req("head", list(range(10, 50)))
        r_next = _make_req("next", list(range(100, 140)))
        if failure_mode == "oversized_head":
            tree.host_nodes[tuple(r_head.origin_input_ids)] = (1101, 2000)
        else:
            tree.host_nodes[tuple(r_head.origin_input_ids)] = (1101, 200)
            orig_load_back = tree.load_back

            def _fail_first(node_id, mem_quota=None, req=None):
                if node_id == 1101:
                    return False
                return orig_load_back(node_id, mem_quota=mem_quota, req=req)

            tree.load_back = _fail_first

        tree.host_nodes[tuple(r_next.origin_input_ids)] = (1102, 300)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[r_head, r_next],
            chunked_prefill_size=128,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )

        assert [c[0] for c in tree.load_back_calls] == [1102]
        assert ctrl.layer_done_counter.latest_seq == 1

    @pytest.mark.parametrize(
        "evict_frac,waiting_resident_tokens,expected_nodes",
        [
            (0.0, 0, []),
            (0.5, 0, [1201, 1202]),
            (0.5, 3600, []),
        ],
        ids=[
            "default_zero_evicts_nothing",
            "half_evict_loads_bootstrap_up_to_cap",
            "protects_waiting_queue_resident_prefixes",
        ],
    )
    def test_bootstrap_evict_fraction_reclaims_excess_and_protects_waiting_resident(
        self, evict_frac, waiting_resident_tokens, expected_nodes
    ):
        ev = _TrackedEvent("boot_evict", done=False)
        ctrl = _make_controller()
        # Free HBM == full_reserve (128), evictable == 4000.
        # At evict_frac=0.5, waiting_resident=0 -> cap = 2000 -> b1 (1000) + b2 (900) fit, b3 (500) skipped.
        # At evict_frac=0.5, waiting_resident=3600 -> excess=400, cap=200 -> b1 (1000) skipped!
        tree = _FakeTreeCache(
            ctrl, full_available=128, full_evictable=4000, events_to_emit=[ev]
        )
        waiting = []
        if waiting_resident_tokens > 0:
            w = _make_req("w_resident", list(range(1, 20)))
            tree.host_nodes[tuple(w.origin_input_ids)] = (1200, waiting_resident_tokens)
            tree.device_nodes.add(1200)
            waiting.append(w)

        b1 = _make_req("b1", list(range(100, 120)))
        b2 = _make_req("b2", list(range(200, 220)))
        b3 = _make_req("b3", list(range(300, 320)))
        tree.host_nodes[tuple(b1.origin_input_ids)] = (1201, 1000)
        tree.host_nodes[tuple(b2.origin_input_ids)] = (1202, 900)
        tree.host_nodes[tuple(b3.origin_input_ids)] = (1203, 500)

        bootstrap_q = SimpleNamespace(queue=[b1, b2, b3])
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=waiting,
            disagg_prefill_bootstrap_queue=bootstrap_q,
            chunked_prefill_size=128,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION,
                "get",
                return_value=evict_frac,
            ),
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )

        assert [c[0] for c in tree.load_back_calls] == expected_nodes
        assert all(c[2] is None for c in tree.load_back_calls)

        # Aborting all bootstrap requests before admission leaves zero leaked locks.
        bootstrap_q.queue.clear()
        ev.done = True
        tree.loading_check()
        for nid in expected_nodes:
            assert tree.device_lock_refs[nid] == 0
            assert tree.host_lock_refs[nid] == 0
        assert tree.ongoing_load_back == {}

    @pytest.mark.parametrize(
        "max_chunks, max_host_tokens, host_hits, expected_nodes",
        [
            # Disabled (0) with max_chunks=2: loads all 3 requests across 2 chunks.
            (2, 0, [350_000, 350_000, 350_000], [1301, 1302, 1303]),
            # Capped at 262144: solo head (350k > cap) still loads, 2nd stops FIFO.
            (2, 262_144, [350_000, 350_000, 100_000], [1301]),
            # Capped at 262144: two 100k requests pack (200k <= 262k), 3rd stops.
            (2, 262_144, [100_000, 100_000, 100_000], [1301, 1302]),
            # Capped at 262144: first 200k + second 200k (> 262k) -> strict FIFO stop.
            (2, 262_144, [200_000, 200_000, 50_000], [1301]),
        ],
        ids=[
            "uncapped_loads_all",
            "solo_huge_head_still_loads",
            "moderate_requests_pack_up_to_cap",
            "strict_fifo_stop_on_second_overflow",
        ],
    )
    def test_lookahead_max_host_tokens_bounds_multi_chunk_pcie_bursts(
        self, max_chunks, max_host_tokens, host_hits, expected_nodes
    ):
        ev = _TrackedEvent("host_cap", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, full_available=2_000_000, full_evictable=0, events_to_emit=[ev]
        )
        waiting = []
        for idx, hit in enumerate(host_hits):
            r = _make_req(f"r{idx}", list(range(idx * 100 + 1, idx * 100 + 65)))
            tree.host_nodes[tuple(r.origin_input_ids)] = (1301 + idx, hit)
            waiting.append(r)

        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=waiting,
            chunked_prefill_size=256,
            pp_max_micro_batch_size=16,
            disaggregation_mode=DisaggregationMode.NULL,
        )

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS,
                "get",
                return_value=max_chunks,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS,
                "get",
                return_value=max_host_tokens,
            ),
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None), scheduler
            )

        assert [c[0] for c in tree.load_back_calls] == expected_nodes


class _BaseDummyAdder:
    def __init__(
        self,
        *,
        tree_cache,
        running_batch,
        rem_chunk_tokens: int = 8192,
        kv_awaiting_transfer: bool = False,
        can_run_list=None,
    ):
        self.tree_cache = tree_cache
        self.running_batch = running_batch
        self.rem_chunk_tokens = rem_chunk_tokens
        self.kv_awaiting_transfer = kv_awaiting_transfer
        self.can_run_list = list(can_run_list or [])

    def should_defer(self, req) -> bool:
        del req
        return False


def _make_defer_req(
    rid: str,
    *,
    prefix_len: int = 0,
    host_hit_length: int = 0,
    window_host_hit_lengths: dict[str, int] | None = None,
    best_match_node: int | None = None,
    to_finish=None,
):
    win = dict(window_host_hit_lengths or {})
    return SimpleNamespace(
        rid=rid,
        prefix_len=prefix_len,
        host_hit_length=host_hit_length,
        window_host_hit_lengths=win,
        best_match_node=best_match_node,
        to_finish=to_finish,
        positional_embed_overrides=None,
        session=None,
        needs_host_load_back=lambda: (
            host_hit_length > 0 or any(v > 0 for v in win.values())
        ),
    )


class TestHiCacheReadinessDeferGate:
    @pytest.mark.parametrize(
        "inflight, prefix_len, host_hit, win_hits, running_bs, has_chunked, "
        "can_run_nonempty, start_step, cur_step, expect_defer, expect_load_started",
        [
            # Submit-time radix commit: host_hit==0, prefix_len>0 while ack in flight -> defer.
            (1, 512, 0, {}, 10, False, False, None, 10, True, False),
            # Purely cold prompt with ack in flight -> admit immediately (no dependency).
            (1, 0, 0, {}, 10, False, False, None, 10, False, False),
            # SWA-only host hit with ack in flight -> defer.
            (1, 0, 0, {"w": 256}, 10, False, False, None, 10, True, False),
            # Unstarted head with no ack in flight -> starts async load + flushes load_queue + defers.
            (0, 0, 512, {}, 10, False, False, None, 10, True, True),
            # Second req in non-empty batch needing host load -> splits pack without starting load yet.
            (0, 0, 512, {}, 10, False, True, None, 10, True, False),
            # Below min_running_bs (6) -> never defers so decode stays saturated.
            (1, 512, 0, {}, 4, False, False, None, 10, False, False),
            # Active chunked_req already in can_run_list -> never defer so
            # PrefillChunkSharer co-packing is preserved instead of stranding
            # tiny 1024-token micro-chunks.
            (0, 0, 512, {}, 10, True, True, None, 10, False, False),
            # Step-epoch cap (128) expired -> falls back to synchronous admission.
            (1, 512, 0, {}, 10, False, False, 10, 138, False, False),
        ],
        ids=[
            "inflight_defers_resident_prefix",
            "inflight_allows_cold_prompt",
            "inflight_defers_swa_only_hit",
            "unstarted_head_starts_and_flushes_load_queue",
            "second_req_splits_pack",
            "below_min_bs_bypasses_defer",
            "chunked_req_in_batch_preserves_copack",
            "step_cap_expires_to_fallback",
        ],
    )
    def test_defer_prefill_adder_cases(
        self,
        inflight,
        prefix_len,
        host_hit,
        win_hits,
        running_bs,
        has_chunked,
        can_run_nonempty,
        start_step,
        cur_step,
        expect_defer,
        expect_load_started,
    ):
        ev = _TrackedEvent("defer_ev", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, full_available=65536, full_evictable=0, events_to_emit=[ev]
        )
        tree._tpu_defer_step_epoch = cur_step
        for idx in range(inflight):
            ctrl.ack_load_queue.append(
                HiCacheAck(
                    start_event=NOOP_EVENT,
                    finish_event=_TrackedEvent(f"inflight_{idx}", done=False),
                    node_ids=[900 + idx],
                    num_tokens=128,
                )
            )
        req = _make_defer_req(
            "r_head",
            prefix_len=prefix_len,
            host_hit_length=host_hit,
            window_host_hit_lengths=win_hits,
            best_match_node=777,
        )
        if start_step is not None:
            req._tpu_defer_start_step = start_step

        defer_cls = hicache_lookahead_load_back.make_defer_prefill_adder_class(
            _BaseDummyAdder
        )
        adder = defer_cls(
            tree_cache=tree,
            running_batch=SimpleNamespace(reqs=[object()] * running_bs),
            rem_chunk_tokens=8192,
            can_run_list=[object()] if can_run_nonempty else [],
            tpu_chunked_req=object() if has_chunked else None,
        )
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS,
                "get",
                return_value=128,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS,
                "get",
                return_value=6,
            ),
        ):
            got = adder.should_defer(req)

        assert got is expect_defer
        if expect_load_started:
            assert [c[0] for c in tree.load_back_calls] == [777]
            assert tree.load_back_calls[0][2] is None
            # Critical: load_queue must be flushed immediately so empty prefill
            # pass never leaves it stranded.
            assert ctrl.load_queue == []
            assert len(ctrl.ack_load_queue) == 1
            assert req._tpu_defer_awaiting_ack is True
        else:
            assert tree.load_back_calls == []

    def test_defer_only_mode_still_gates_watermark_and_records_wait_stats(self):
        ev = _TrackedEvent("fallback_dma", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, full_available=65536, full_evictable=0, events_to_emit=[ev]
        )
        # Simulate an async load already recorded in BatchGateCounter.
        seq = ctrl.layer_done_counter.record_in_flight(
            ev, page_ids_by_pool={PoolName.KV: frozenset({3})}
        )
        assert seq == 1

        req_to_token = torch.zeros((4, 64), dtype=torch.int32)
        req_to_token[0, :16] = 3 * 16
        req = SimpleNamespace(rid="r0", prefix_len=16, req_pool_idx=0)
        batch = SimpleNamespace(
            reqs=[req],
            prefix_lens=[16],
            forward_mode=ForwardMode.EXTEND,
            hicache_consumer_index=-1,
        )
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[],
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
            disaggregation_mode=DisaggregationMode.NULL,
        )

        # Even with LOOKAHEAD_LOAD_BACK=False, DEFER_UNREADY_LOAD_BACK=True must
        # keep watermark stamping and BatchGateCounter waits unconditionally active.
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=False,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
        ):
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=batch, running_batch=None), scheduler
            )
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, batch
            )
            ctrl.layer_done_counter.wait()

        assert ev.sync_calls == 1
        assert ctrl.layer_done_counter.wait_watermark_sync_count == 1
        assert ctrl.layer_done_counter.wait_watermark_sync_time_s >= 0.0

    def test_fastpath_defer_short_circuits_and_releases_on_ack_drain_or_cap(self):
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, full_available=65536, full_evictable=0)
        tree._tpu_defer_step_epoch = 20
        ctrl.ack_load_queue.append(
            HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=_TrackedEvent("e1", done=False),
                node_ids=[1],
                num_tokens=128,
            )
        )
        head = _make_defer_req("r0", prefix_len=512)
        head._tpu_defer_start_step = 10
        head._tpu_defer_awaiting_ack = True

        running = SimpleNamespace(reqs=[object()] * 8, batch_is_full=False)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[head],
            chunked_req=None,
            enable_lora=False,
            enable_priority_scheduling=False,
            prefill_delayer=None,
            policy=SimpleNamespace(policy="fcfs"),
            grammar_manager=None,
            disaggregation_mode=DisaggregationMode.NULL,
            disagg_prefill_transfer_queue=[],
        )

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS,
                "get",
                return_value=128,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS,
                "get",
                return_value=6,
            ),
        ):
            # Active ack & within cap -> fast-path defers.
            assert (
                hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                    False, scheduler, running
                )
                is True
            )
            # Advance step epoch past cap -> releases fast-path.
            tree._tpu_defer_step_epoch = 138
            assert (
                hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                    False, scheduler, running
                )
                is None
            )
            # Back within cap, but aborted head -> releases fast-path.
            tree._tpu_defer_step_epoch = 25
            head.to_finish = "abort"
            assert (
                hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                    False, scheduler, running
                )
                is None
            )
            # Restored head, ack drained -> releases fast-path.
            head.to_finish = None
            ctrl.ack_load_queue.clear()
            assert (
                hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                    False, scheduler, running
                )
                is None
            )

    def test_lookahead_slot_headroom_inflight_cap_and_full_batch_skip(self):
        ev1 = _TrackedEvent("la1", done=False)
        ev2 = _TrackedEvent("la2", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, full_available=2_000_000, full_evictable=0, events_to_emit=[ev1, ev2]
        )
        waiting = []
        for idx in range(5):
            r = _make_req(f"w{idx}", list(range(idx * 100 + 1, idx * 100 + 33)))
            tree.host_nodes[tuple(r.origin_input_ids)] = (2100 + idx, 1024)
            waiting.append(r)

        running_full = SimpleNamespace(reqs=[object()] * 22, batch_is_full=True)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=waiting,
            chunked_prefill_size=8192,
            max_running_requests=22,
            pp_max_micro_batch_size=0,
            disaggregation_mode=DisaggregationMode.NULL,
        )

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT,
                "get",
                return_value=1,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_SLOT_HEADROOM,
                "get",
                return_value=2,
            ),
        ):
            # Running full (0 free slots) + headroom=2 -> caps to 2 requests max.
            hicache_lookahead_load_back.record_pre_build_seq(scheduler)
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(batch_to_run=None, running_batch=running_full),
                scheduler,
            )
            assert [c[0] for c in tree.load_back_calls] == [2100, 2101]
            assert len(ctrl.ack_load_queue) == 1

            # Second identical empty pass with batch_is_full=True skips rescanning.
            with patch.object(
                tree, "match_prefix", wraps=tree.match_prefix
            ) as match_spy:
                hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                    SimpleNamespace(batch_to_run=None, running_batch=running_full),
                    scheduler,
                )
                assert match_spy.call_count == 0

    @pytest.mark.parametrize(
        "on_defer_tick, expect_starts",
        [(False, []), (True, [3100])],
        ids=["defer_tick_off_by_default", "defer_tick_starts_during_pdi"],
    )
    def test_decode_tick_lookahead_fires_on_state_change_and_skips_unchanged_ticks(
        self, on_defer_tick, expect_starts
    ):
        ev1 = _TrackedEvent("dt1", done=False)
        ev2 = _TrackedEvent("dt2", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, full_available=2_000_000, full_evictable=0, events_to_emit=[ev1, ev2]
        )
        w0 = _make_req("w0", list(range(1, 33)))
        w1 = _make_req("w1", list(range(101, 133)))
        tree.host_nodes[tuple(w0.origin_input_ids)] = (3100, 1024)
        tree.host_nodes[tuple(w1.origin_input_ids)] = (3101, 1024)
        running = SimpleNamespace(reqs=[object()] * 16, batch_is_full=False)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[w0],
            chunked_req=None,
            chunked_prefill_size=8192,
            max_running_requests=22,
            pp_max_micro_batch_size=0,
            disaggregation_mode=DisaggregationMode.NULL,
            disagg_prefill_transfer_queue=[],
        )

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_ON_DEFER_TICK,
                "get",
                return_value=on_defer_tick,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT,
                "get",
                return_value=1,
            ),
        ):
            # Deferred decode tick (result=True from pdi): triggers lookahead once.
            assert (
                hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                    True, scheduler, running
                )
                is None
            )
            assert [c[0] for c in tree.load_back_calls] == expect_starts

            if on_defer_tick:
                # While ack_load_queue == max_inflight (1), no rescan occurs.
                with patch.object(
                    tree, "match_prefix", wraps=tree.match_prefix
                ) as match_spy:
                    hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                        True, scheduler, running
                    )
                    assert match_spy.call_count == 0

                # Ack drains and a second request arrives -> re-triggers and loads w1!
                ctrl.ack_load_queue.clear()
                scheduler.waiting_queue.append(w1)
                hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                    True, scheduler, running
                )
                assert [c[0] for c in tree.load_back_calls] == [3100, 3101]

                # Identical subsequent tick with ack drained -> skips rescan in O(1).
                ctrl.ack_load_queue.clear()
                hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                    True, scheduler, running
                )
                with patch.object(
                    tree, "match_prefix", wraps=tree.match_prefix
                ) as match_spy:
                    hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                        True, scheduler, running
                    )
                    assert match_spy.call_count == 0

    @pytest.mark.parametrize(
        "req_last_node, ack_spans, expect_defer",
        [
            # Disjoint branch sharing only already-resident system prompt (node 1, 0..2048):
            # W1 is loading node 3 (2048..50000) with start_depth=2048 -> W0 (node 2) admits!
            (2, ((3, 2048),), False),
            # Exact same loading node 3 -> defers!
            (3, ((3, 2048),), True),
            # Split ancestor node 30 (2048..20000) on W1's loading path -> defers!
            (30, ((3, 2048),), True),
            # Unscoped ack (no _tpu_loading_spans) -> conservatively defers!
            (2, None, True),
        ],
        ids=[
            "disjoint_branch_admits_over_shared_sysprompt",
            "same_loading_node_defers",
            "split_ancestor_past_start_depth_defers",
            "unscoped_ack_defers_conservatively",
        ],
    )
    def test_branch_disjoint_admission_and_specific_ack_release(
        self, req_last_node, ack_spans, expect_defer
    ):
        # Tree topology:
        #   node 1 (0..2048, shared system prompt)
        #     -> node 2 (2048..40000, W0 branch, resident)
        #     -> node 30 (2048..20000, W1 upper split) -> node 3 (20000..50000, W1 leaf)
        n1 = SimpleNamespace(node_id=1, path_start=0, path_end=2048)
        n2 = SimpleNamespace(node_id=2, path_start=2048, path_end=40000)
        n30 = SimpleNamespace(node_id=30, path_start=2048, path_end=20000)
        n3 = SimpleNamespace(node_id=3, path_start=20000, path_end=50000)
        path_map = {
            1: (n1,),
            2: (n1, n2),
            30: (n1, n30),
            3: (n1, n30, n3),
        }
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, full_available=65536, full_evictable=0)
        tree.tree_core = SimpleNamespace(
            collect_path_info=lambda ids: tuple(path_map[i] for i in ids)
        )
        tree._tpu_defer_step_epoch = 10

        ack = HiCacheAck(
            start_event=NOOP_EVENT,
            finish_event=_TrackedEvent("w1_load", done=False),
            node_ids=[3],
            num_tokens=47952,
        )
        ctrl.ack_load_queue.append(ack)
        if ack_spans is not None:
            hicache_lookahead_load_back._record_ack_loading_spans(ctrl, ack, ack_spans)

        req = _make_defer_req("r_test", prefix_len=40000)
        req.last_node = req_last_node

        defer_cls = hicache_lookahead_load_back.make_defer_prefill_adder_class(
            _BaseDummyAdder
        )
        adder = defer_cls(
            tree_cache=tree,
            running_batch=SimpleNamespace(reqs=[object()] * 10),
            rem_chunk_tokens=8192,
        )
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS,
                "get",
                return_value=128,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS,
                "get",
                return_value=6,
            ),
        ):
            got = adder.should_defer(req)

        assert got is expect_defer
        if expect_defer:
            assert req._tpu_defer_blocking_acks == (ack,)
            # Adding an unrelated second ack and popping the blocking ack must
            # immediately release fastpath_defer_unready_prefill!
            other_ack = HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=_TrackedEvent("w2_load", done=False),
                node_ids=[99],
                num_tokens=1024,
            )
            ctrl.ack_load_queue.append(other_ack)
            running = SimpleNamespace(reqs=[object()] * 10, batch_is_full=False)
            scheduler = SimpleNamespace(
                enable_hierarchical_cache=True,
                tree_cache=tree,
                waiting_queue=[req],
                chunked_req=None,
                enable_lora=False,
                enable_priority_scheduling=False,
                prefill_delayer=None,
                policy=SimpleNamespace(policy="fcfs"),
                grammar_manager=None,
                disaggregation_mode=DisaggregationMode.NULL,
                disagg_prefill_transfer_queue=[],
            )
            with (
                patch.object(
                    tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                    "get",
                    return_value=True,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS,
                    "get",
                    return_value=128,
                ),
                patch.object(
                    tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS,
                    "get",
                    return_value=6,
                ),
            ):
                # Blocking ack still present -> fastpath defers.
                assert (
                    hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                        False, scheduler, running
                    )
                    is True
                )
                # Pop blocking ack while other_ack remains -> fastpath releases!
                ctrl.ack_load_queue.pop(0)
                assert (
                    hicache_lookahead_load_back.fastpath_defer_unready_prefill(
                        False, scheduler, running
                    )
                    is None
                )

    def test_batch_gate_counter_consumes_slot_once_and_decode_clears_stale_index(self):
        ev = _TrackedEvent("sync_slot", done=False)
        ctrl = _make_controller()
        counter = ctrl.layer_done_counter
        counter.set_event(0, ev)
        counter.set_consumer(0)

        counter.wait()
        assert ev.sync_calls == 1
        assert counter.wait_sync_count == 1
        assert counter.consumer_index == -1

        # Repeated waits (e.g. speculative draft forwards) must not re-wait on
        # the already-consumed slot.
        counter.wait()
        assert ev.sync_calls == 1
        assert counter.wait_sync_count == 1

        # A decode ScheduleBatch promoted from prefill clears stale slot state.
        tree = _FakeTreeCache(ctrl)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            disaggregation_mode=DisaggregationMode.NULL,
        )
        counter.set_consumer(2)
        decode_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            hicache_consumer_index=2,
        )
        with patch.object(
            tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK, "get", return_value=True
        ):
            hicache_lookahead_load_back.gate_lookahead_before_run_batch(
                scheduler, decode_batch
            )
        assert counter.consumer_index == -1
        assert decode_batch.hicache_consumer_index == -1

    def test_filter_ready_copack_candidates_and_priority_iso_lookahead(self):
        ev1 = _TrackedEvent("priority_l2", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, events_to_emit=[ev1])

        # Huge HBM-resident head request at waiting_queue[0] that Iso skips,
        # plus a cold request and an L2-host request behind it.
        req_huge_hbm = _make_req("r_huge_hbm", [1] * 600)
        req_cold = _make_req("r_cold", [2] * 32)
        req_l2 = _make_req("r_l2", [3] * 64)
        tree.host_nodes[tuple(req_huge_hbm.origin_input_ids)] = (10, 512)
        tree.device_nodes.add(10)
        tree.host_nodes[tuple(req_l2.origin_input_ids)] = (20, 256)

        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req_huge_hbm, req_cold, req_l2],
            chunked_prefill_size=128,
            max_running_requests=22,
            disaggregation_mode=DisaggregationMode.NULL,
            disagg_prefill_transfer_queue=[],
        )
        tree._tpu_defer_step_epoch = 10

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS, "get", return_value=4
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS,
                "get",
                return_value=2,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=True,
            ),
        ):
            ready, deferred = (
                hicache_lookahead_load_back.filter_ready_copack_candidates(
                    scheduler, [req_cold, req_l2], running_bs=6
                )
            )
            assert [r.rid for r in ready] == ["r_cold"]
            assert [r.rid for r in deferred] == ["r_l2"]

            # Recording deferred L2 req on priority list lets lookahead prefetch
            # it ahead of the huge HBM-resident waiting_queue[0] request.
            scheduler._tpu_lookahead_priority_reqs = tuple(deferred)
            started = hicache_lookahead_load_back._maybe_start_lookahead_load_back(
                scheduler,
                tree,
                ctrl,
                ctrl.layer_done_counter,
                running_batch=SimpleNamespace(reqs=[object()] * 6),
            )
            assert started is True
            assert [c[0] for c in tree.load_back_calls] == [20]

            # Reaching DEFER_MAX_STEPS forces fallback into ready so no request
            # can starve indefinitely.
            tree.device_nodes.discard(20)
            ctrl.ack_load_queue.clear()
            tree._tpu_defer_step_epoch = 14
            ready2, deferred2 = (
                hicache_lookahead_load_back.filter_ready_copack_candidates(
                    scheduler, [req_l2], running_bs=6
                )
            )
            assert [r.rid for r in ready2] == ["r_l2"]
            assert deferred2 == []

    def test_passive_defer_chunked_bypass_and_no_ack_start_miss_counters(self):
        class _BaseAdder:
            def __init__(self, tree_cache, running_batch, chunked_req=None):
                self.tree_cache = tree_cache
                self.running_batch = running_batch
                self._tpu_chunked_req = chunked_req
                self.can_run_list = []
                self.rem_chunk_tokens = 8192
                self.kv_awaiting_transfer = False

            def should_defer(self, req) -> bool:
                return False

        ctrl = _make_controller()
        # Full available=0 triggers quota=None inside _try_start_head_async_load_back.
        tree = _FakeTreeCache(ctrl, full_available=0, full_evictable=0)
        running = SimpleNamespace(reqs=[object()] * 6)
        req = _make_req("r_need_load", list(range(1, 65)))
        req.host_hit_length = 4096
        req.best_match_node = SimpleNamespace(id=99)

        defer_cls = hicache_lookahead_load_back.make_defer_prefill_adder_class(
            _BaseAdder
        )
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS, "get", return_value=128
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS,
                "get",
                return_value=5,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT,
                "get",
                return_value=2,
            ),
        ):
            # 1. Active chunked_req -> returns False and counts defer_chunked_bypass.
            adder_chunked = defer_cls(tree, running, chunked_req=object())
            assert adder_chunked.should_defer(req) is False
            stats = hicache_lookahead_load_back._get_lookahead_stats(tree)
            assert stats.defer_chunked_bypass == 1
            assert stats.defer_no_ack_start_miss == 0

            # 2. No chunked_req, 0 inflight acks, quota=None -> returns False and
            # counts defer_no_ack_start_miss + defer_start_miss_quota.
            adder_no_chunk = defer_cls(tree, running, chunked_req=None)
            assert adder_no_chunk.should_defer(req) is False
            assert stats.defer_no_ack_start_miss == 1
            assert stats.defer_start_miss_quota == 1

            # 3. At max_inflight (2), skips starting a new head load, increments
            # defer_start_miss_inflight_cap, and defers on the in-flight acks.
            ctrl.ack_load_queue.extend([object(), object()])
            assert adder_no_chunk.should_defer(req) is True
            assert stats.defer_start_miss_inflight_cap == 1
            assert stats.defer_inflight == 1

    def test_stamp_and_lookahead_logs_stats_on_pd_prefill_path(self):
        """PD prefill loops call get_new_batch_prefill() without
        get_next_batch_to_run(); stamp_and_lookahead_after_prefill_build()
        must emit the periodic lookahead stats line on that path."""
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, full_available=0, full_evictable=0)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[],
            _tpu_hicache_pre_build_seq=-1,
        )
        batch = SimpleNamespace(hicache_consumer_index=0)
        plan = SimpleNamespace(batch_to_run=batch, running_batch=None)
        stats = hicache_lookahead_load_back._get_lookahead_stats(tree)
        stats.last_log_t = 0.0
        now_box = [100.0]

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                hicache_lookahead_load_back,
                "_is_tp0",
                return_value=True,
            ),
            patch.object(
                hicache_lookahead_load_back.time,
                "monotonic",
                side_effect=lambda: now_box[0],
            ),
            patch.object(hicache_lookahead_load_back.logger, "info") as mock_info,
        ):
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                plan, scheduler
            )
            assert mock_info.call_count == 1
            assert "TPU HiCache lookahead/defer:" in mock_info.call_args.args[0]

            # Immediate repeat within the 60s window is a no-op.
            now_box[0] = 105.0
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                plan, scheduler
            )
            assert mock_info.call_count == 1

    def test_iso_exact_caps_resident_multichunk_token_budget(self):
        ev1 = _TrackedEvent("iso_exact_l2", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, events_to_emit=[ev1], full_available=65536, full_evictable=0
        )
        # req_res is HBM-resident (dev=256) with 30,000 new tokens (> token_budget=16384).
        # req_l2 sits behind it with host_hit=4096.
        req_res = _make_req("r_res", [1] * 30256)
        req_l2 = _make_req("r_l2", [2] * 5000)
        tree.host_nodes[tuple(req_res.origin_input_ids)] = (10, 256)
        tree.device_nodes.add(10)
        tree.host_nodes[tuple(req_l2.origin_input_ids)] = (20, 4096)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req_res, req_l2],
            chunked_prefill_size=8192,
            max_running_requests=22,
            disaggregation_mode=DisaggregationMode.NULL,
            disagg_prefill_transfer_queue=[],
        )
        running = SimpleNamespace(
            reqs=[_make_req(f"d{i}", [i + 10] * 1000) for i in range(6)]
        )

        # With ISO_EXACT=False, req_res charges 30,000 >= 16,384 and aborts before req_l2.
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS, "get", return_value=15.8
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS, "get", return_value=2
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_ISO_EXACT,
                "get",
                return_value=False,
            ),
        ):
            started_legacy = (
                hicache_lookahead_load_back._maybe_start_lookahead_load_back(
                    scheduler,
                    tree,
                    ctrl,
                    ctrl.layer_done_counter,
                    running_batch=running,
                )
            )
            assert started_legacy is False
            assert (
                hicache_lookahead_load_back._get_lookahead_stats(tree).la_skip_budget
                == 1
            )

        # With ISO_EXACT=True (default) under Iso single-host pacing, req_res is
        # capped to chunk_size (8192 < 16384), so req_l2 is prefetched cleanly!
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS, "get", return_value=15.8
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS, "get", return_value=2
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_ISO_EXACT,
                "get",
                return_value=True,
            ),
        ):
            started_exact = (
                hicache_lookahead_load_back._maybe_start_lookahead_load_back(
                    scheduler,
                    tree,
                    ctrl,
                    ctrl.layer_done_counter,
                    running_batch=running,
                )
            )
            assert started_exact is True
            assert [c[0] for c in tree.load_back_calls] == [20]

    def test_whole_batch_park_and_decode_fastpath_and_safety_guards(self):
        ev1 = _TrackedEvent("wb_park_merged", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, events_to_emit=[ev1], full_available=65536, full_evictable=0
        )
        chunked = _make_req("chunk_active", [7] * 500)
        req_l2_a = _make_req("r_l2_a", [8] * 500)
        req_l2_b = _make_req("r_l2_b", [9] * 500)
        tree.host_nodes[tuple(req_l2_a.origin_input_ids)] = (101, 2048)
        tree.host_nodes[tuple(req_l2_b.origin_input_ids)] = (102, 2048)
        running = SimpleNamespace(reqs=[object()] * 6, batch_is_full=False)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req_l2_a, req_l2_b],
            chunked_req=chunked,
            chunked_prefill_size=8192,
            max_running_requests=22,
            disaggregation_mode=DisaggregationMode.NULL,
            disagg_prefill_transfer_queue=[],
        )
        tree._tpu_defer_step_epoch = 20

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH, "get", return_value=True
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS, "get", return_value=5
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS, "get", return_value=4
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT,
                "get",
                return_value=2,
            ),
        ):
            # 1. First pass launches ONE merged async load for [r_l2_a, r_l2_b]
            # and parks the whole pass while keeping chunked_req & queue order intact.
            parked = hicache_lookahead_load_back.maybe_park_batch_for_host_load(
                scheduler,
                [req_l2_a, req_l2_b],
                running_batch=running,
                running_bs=6,
                chunked_req=chunked,
            )
            assert parked is True
            assert scheduler.chunked_req is chunked
            assert [r.rid for r in scheduler.waiting_queue] == ["r_l2_a", "r_l2_b"]
            assert [c[0] for c in tree.load_back_calls] == [101, 102]
            assert len(ctrl.ack_load_queue) == 1

            # 2. Next decode step hits O(1) fast-path without any match_prefix calls.
            tree._tpu_defer_step_epoch = 21
            assert (
                hicache_lookahead_load_back.check_whole_batch_park_fastpath(
                    scheduler, running, running_bs=6
                )
                is True
            )

            # 3. Health-check arrival immediately exits fast-path.
            probe = _make_req("HEALTH_CHECK_99", [1, 2, 3])
            scheduler.waiting_queue.append(probe)
            assert (
                hicache_lookahead_load_back.check_whole_batch_park_fastpath(
                    scheduler, running, running_bs=6
                )
                is False
            )
            assert scheduler._tpu_whole_batch_park_state is None
            scheduler.waiting_queue.pop()

            # 4. Once ack completes (load_back already added 101 & 102 to device_nodes),
            # maybe_park returns False -> full (chunked + r_l2_a + r_l2_b) admits!
            ctrl.ack_load_queue.clear()
            assert (
                hicache_lookahead_load_back.maybe_park_batch_for_host_load(
                    scheduler,
                    [req_l2_a, req_l2_b],
                    running_batch=running,
                    running_bs=6,
                    chunked_req=chunked,
                )
                is False
            )

            # 5. Deadlock guard: 0 inflight acks and 0 headroom -> NEVER parks.
            tree_tight = _FakeTreeCache(ctrl, full_available=0, full_evictable=0)
            req_need = _make_req("r_tight", [11] * 500)
            tree_tight.host_nodes[tuple(req_need.origin_input_ids)] = (200, 4096)
            sched_tight = SimpleNamespace(
                enable_hierarchical_cache=True,
                tree_cache=tree_tight,
                waiting_queue=[req_need],
                chunked_req=None,
                chunked_prefill_size=8192,
                max_running_requests=22,
                disaggregation_mode=DisaggregationMode.NULL,
                disagg_prefill_transfer_queue=[],
            )
            assert (
                hicache_lookahead_load_back.maybe_park_batch_for_host_load(
                    sched_tight,
                    [req_need],
                    running_batch=running,
                    running_bs=6,
                    chunked_req=None,
                )
                is False
            )
            assert (
                hicache_lookahead_load_back._get_lookahead_stats(
                    tree_tight
                ).defer_no_ack_start_miss
                == 1
            )

        # 6. Turning DEFER_UNREADY_LOAD_BACK=False cleanly disables whole-batch park.
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=False,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH, "get", return_value=True
            ),
        ):
            assert hicache_lookahead_load_back.whole_batch_park_enabled() is False
            assert (
                hicache_lookahead_load_back.maybe_park_batch_for_host_load(
                    scheduler,
                    [req_l2_a],
                    running_batch=running,
                    running_bs=6,
                    chunked_req=None,
                )
                is False
            )

    def test_whole_batch_park_rematches_after_eviction_and_flushes_on_error(self):
        # P0-1 regression: when loading candidate A evicts candidate B's unpinned
        # host leaf, candidate B must be re-matched and cleanly skipped without
        # KeyError, AND A's queued load must still be flushed into an ack.
        ev1 = _TrackedEvent("wb_evict_a", done=False)
        ctrl = _make_controller()
        tree = _FakeTreeCache(
            ctrl, events_to_emit=[ev1], full_available=65536, full_evictable=0
        )
        req_a = _make_req("r_a", [1] * 64)
        req_b = _make_req("r_b", [2] * 64)
        tree.host_nodes[tuple(req_a.origin_input_ids)] = (301, 512)
        tree.host_nodes[tuple(req_b.origin_input_ids)] = (302, 512)

        orig_load_back = tree.load_back

        def _evicting_load_back(node_id, mem_quota=None, req=None):
            if node_id == 301:
                # Loading A evicts B's unpinned host leaf from the radix tree.
                tree.host_nodes.pop(tuple(req_b.origin_input_ids), None)
            elif node_id == 302:
                raise KeyError(f"evicted host node {node_id} passed to load_back")
            return orig_load_back(node_id, mem_quota=mem_quota, req=req)

        tree.load_back = _evicting_load_back
        running = SimpleNamespace(reqs=[object()] * 6, batch_is_full=False)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req_a, req_b],
            chunked_req=None,
            chunked_prefill_size=8192,
            max_running_requests=22,
            disaggregation_mode=DisaggregationMode.NULL,
            disagg_prefill_transfer_queue=[],
        )
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH, "get", return_value=True
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS, "get", return_value=4
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT,
                "get",
                return_value=2,
            ),
        ):
            parked = hicache_lookahead_load_back.maybe_park_batch_for_host_load(
                scheduler,
                [req_a, req_b],
                running_batch=running,
                running_bs=6,
                chunked_req=None,
            )
            assert parked is True
            assert [c[0] for c in tree.load_back_calls] == [301]
            assert len(ctrl.load_queue) == 0
            assert len(ctrl.ack_load_queue) == 1

    def test_ack_loading_spans_prunes_stale_ids_and_blocks_unscoped_ack(self):
        # P0-2 regression: retiring ack A and replacing it with unscoped ack B
        # must never confuse B with A's stale loading spans even under id reuse.
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, full_available=65536, full_evictable=0)
        tree.tree_core = SimpleNamespace(
            collect_path_info=lambda ids: [
                [SimpleNamespace(node_id=k, path_end=16)] for k in ids
            ]
        )
        req_r = _make_req("r_dev", [2] * 32)
        tree.host_nodes[tuple(req_r.origin_input_ids)] = (22, 16)
        tree.device_nodes.add(22)

        ack_a = HiCacheAck(NOOP_EVENT, _TrackedEvent("a", done=False), [11])
        ctrl.ack_load_queue.append(ack_a)
        hicache_lookahead_load_back._record_ack_loading_spans(ctrl, ack_a, [(11, 0)])
        ctrl.ack_load_queue.pop()

        # Unscoped synchronous ack B enters queue -> stale A entry is pruned and
        # B conservatively blocks req_r.
        ack_b = HiCacheAck(NOOP_EVENT, _TrackedEvent("b", done=False), [22])
        ctrl.ack_load_queue.append(ack_b)
        # Even if an adversarial stale dict entry collides on id(ack_b) with a
        # different ack object, identity check (entry[0] is ack) treats B as unscoped.
        ctrl._tpu_ack_loading_spans[id(ack_b)] = (ack_a, ((11, 0),))
        blocking = hicache_lookahead_load_back._overlapping_inflight_acks(
            tree, ctrl, req_r, last_node_override=22
        )
        assert blocking == (ack_b,)
        assert id(ack_b) not in ctrl._tpu_ack_loading_spans

    def test_whole_batch_park_skips_infeasible_chunk_sharer_copacker(self):
        # P1-1 regression: when chunked_req is active and a waiting L2 candidate's
        # post-load work exceeds PrefillChunkSharer's budget-keep cap, it cannot
        # join this pass and must NOT park chunked_req or issue H2D.
        from sglang.srt.managers.scheduler_components.prefill_chunk_sharer import (
            PrefillChunkSharer,
        )

        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, full_available=200_000, full_evictable=0)
        chunked = _make_req("chunk_big", [3] * 50_000)
        chunked.full_untruncated_fill_ids = chunked.origin_input_ids
        chunked.prefix_len = 8192
        req_unfit = _make_req("r_unfit", [2] * 18_000)
        tree.host_nodes[tuple(req_unfit.origin_input_ids)] = (401, 8192)
        sharer = PrefillChunkSharer(
            min_tokens=1024,
            tree_cache=tree,
            prefill_work=lambda _: 9808,
            scan_limit=128,
        )
        running = SimpleNamespace(reqs=[object()] * 8, batch_is_full=False)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[req_unfit],
            chunked_req=chunked,
            chunked_prefill_size=8192,
            max_running_requests=22,
            policy=SimpleNamespace(_chunk_sharer=sharer),
            disaggregation_mode=DisaggregationMode.NULL,
            disagg_prefill_transfer_queue=[],
        )
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH, "get", return_value=True
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS, "get", return_value=4
            ),
        ):
            parked = hicache_lookahead_load_back.maybe_park_batch_for_host_load(
                scheduler,
                [req_unfit],
                running_batch=running,
                running_bs=8,
                chunked_req=chunked,
            )
            assert parked is False
            assert tree.load_back_calls == []
            assert ctrl.ack_load_queue == []

    def test_whole_batch_park_global_cap_and_slot_exhaustion_wake(self):
        # P1-5 & P1-6 regressions:
        # (a) When MAX_INFLIGHT is full on unrelated acks, parking sets
        # awaiting_slot=True and wakes immediately once ONE slot opens.
        # (b) Global _tpu_whole_batch_first_park_step stops consecutive re-parks
        # across distinct requests once DEFER_MAX_STEPS has elapsed.
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, full_available=200_000, full_evictable=0)
        tree.tree_core = SimpleNamespace(
            collect_path_info=lambda ids: [
                [SimpleNamespace(node_id=k, path_end=16)] for k in ids
            ]
        )
        ack1 = HiCacheAck(NOOP_EVENT, _TrackedEvent("a1", done=False), [1])
        ack2 = HiCacheAck(NOOP_EVENT, _TrackedEvent("a2", done=False), [2])
        ctrl.ack_load_queue = [ack1, ack2]
        hicache_lookahead_load_back._record_ack_loading_spans(ctrl, ack1, [(1, 0)])
        hicache_lookahead_load_back._record_ack_loading_spans(ctrl, ack2, [(2, 0)])

        r_ready = _make_req("r_ready", [2] * 64)
        r_l2 = _make_req("r_l2", [3] * 64)
        tree.host_nodes[tuple(r_ready.origin_input_ids)] = (2, 16)
        tree.device_nodes.add(2)
        tree.host_nodes[tuple(r_l2.origin_input_ids)] = (3, 16)
        running = SimpleNamespace(reqs=[object()] * 8, batch_is_full=False)
        scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[r_ready, r_l2],
            chunked_req=None,
            chunked_prefill_size=8192,
            max_running_requests=22,
            disaggregation_mode=DisaggregationMode.NULL,
            disagg_prefill_transfer_queue=[],
        )
        tree._tpu_defer_step_epoch = 10

        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH, "get", return_value=True
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS, "get", return_value=5
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS, "get", return_value=4
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT,
                "get",
                return_value=2,
            ),
        ):
            assert (
                hicache_lookahead_load_back.maybe_park_batch_for_host_load(
                    scheduler,
                    [r_ready, r_l2],
                    running_batch=running,
                    running_bs=8,
                    chunked_req=None,
                )
                is True
            )
            assert scheduler._tpu_whole_batch_park_state.awaiting_slot is True
            assert scheduler._tpu_whole_batch_first_park_step == 10

            # Popping ONE unrelated ack frees a slot below MAX_INFLIGHT -> wakes!
            ctrl.ack_load_queue.pop(0)
            assert (
                hicache_lookahead_load_back.check_whole_batch_park_fastpath(
                    scheduler, running, running_bs=8
                )
                is False
            )

            # Advancing epoch past first_park + max_steps blocks re-parking even
            # for a brand-new unstarted request until a prefill is admitted.
            tree._tpu_defer_step_epoch = 15
            r_fresh = _make_req("r_fresh", [4] * 64)
            tree.host_nodes[tuple(r_fresh.origin_input_ids)] = (4, 16)
            assert (
                hicache_lookahead_load_back.maybe_park_batch_for_host_load(
                    scheduler,
                    [r_fresh],
                    running_batch=running,
                    running_bs=8,
                    chunked_req=None,
                )
                is False
            )

    def test_iso_exact_and_late_debt_do_not_alter_non_iso_pd_or_pp8(self):
        # P1-3 regression: ISO_EXACT one-chunk charge applies only when Iso
        # ranked the candidates, and post-build late-debt deferral applies only
        # to single-host non-PD (never PP>1).
        ctrl = _make_controller()
        tree = _FakeTreeCache(ctrl, full_available=200_000, full_evictable=0)
        a = _make_req("pd_a", [2] * 40_000)
        b = _make_req("pd_b", [3] * 8001)
        tree.host_nodes[tuple(a.origin_input_ids)] = (2, 8192)
        tree.device_nodes.add(2)
        tree.host_nodes[tuple(b.origin_input_ids)] = (3, 8000)
        sched_pd = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree,
            waiting_queue=[a, b],
            chunked_prefill_size=8192,
            max_running_requests=22,
            pp_size=8,
            disaggregation_mode=DisaggregationMode.PREFILL,
        )
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS, "get", return_value=2
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_ISO_EXACT,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS, "get", return_value=0.0
            ),
        ):
            assert (
                hicache_lookahead_load_back._maybe_start_lookahead_load_back(
                    sched_pd, tree, ctrl, ctrl.layer_done_counter
                )
                is False
            )

        # PP8 + Strategy Z must NOT skip post-build lookahead.
        ctrl2 = _make_controller()
        tree2 = _FakeTreeCache(ctrl2, full_available=200_000, full_evictable=0)
        r1 = _make_req("pp_r1", [1] * 1001)
        tree2.host_nodes[tuple(r1.origin_input_ids)] = (99, 1000)
        rb = SimpleNamespace(reqs=[_make_req(f"d{i}", [i] * 100) for i in range(8)])
        sched_pp8 = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree2,
            waiting_queue=[r1],
            chunked_prefill_size=8192,
            max_running_requests=22,
            pp_size=8,
            disaggregation_mode=DisaggregationMode.NULL,
        )
        with (
            patch.object(
                tpu_envs.SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U, "get", return_value=0.148
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK,
                "get",
                return_value=True,
            ),
            patch.object(
                tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_ON_DEFER_TICK,
                "get",
                return_value=True,
            ),
        ):
            hicache_lookahead_load_back.stamp_and_lookahead_after_prefill_build(
                SimpleNamespace(
                    batch_to_run=SimpleNamespace(prefix_lens=[0], extend_lens=[8192]),
                    running_batch=rb,
                ),
                sched_pp8,
            )
            assert (
                hicache_lookahead_load_back._get_lookahead_stats(
                    tree2
                ).la_late_debt_skips
                == 0
            )
            assert len(ctrl2.ack_load_queue) == 1


if __name__ == "__main__":
    unittest.main()
