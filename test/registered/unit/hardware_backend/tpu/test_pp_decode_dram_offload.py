"""CPU unit tests for PP -> TP (+ windowed draft sidecar) decode DRAM offload.

Covers:
- ``pp_lockstep.py``: async msgpack ZMQ ``PPDramUplinkStore``, non-blocking
  ``PPRankLockstep`` forward wave, write-once phase isolation across staggered
  PP steps, and local downstream failure recovery.
- ``pool_transfer.py`` / ``dram_offload_channel.py`` / ``sender.py`` / ``conn.py``:
  1-to-1 pipeline pairing with reversed ``infos``, ``pipeline_offload_refusal``,
  bootstrap gating until the paired decode rank's ``PIPELINE_REQ``, and active
  host-read lifetime tracking.
- ``pd_decode_swa_hicache.py`` / ``dram_offload_hooks.py`` /
  ``block_spec_worker.py``: ``decode_dram_offload_peer_pp_size``, opaque PP
  backing-store pool geometry (62-layer ``7,8,8,8,8,8,8,7`` partition,
  ``kv_pack_heads`` unpacking, rank-7 ``DRAFT_SWA``), empty decode HBM match,
  and DFlash2 megakernel sidecar exposure.
- ``DRAFT_SWA`` sidecar serde, channel registration/selective drop, recall, and
  victim push/receive round-trips.
"""

from __future__ import annotations

import copy
import json
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
import torch.distributed as dist
from parameterized import parameterized

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode, HiCacheDraftPlan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import pd_decode_swa_hicache
from sglang_tpu.disaggregation.decode_dram_offload import (
    dram_offload_hooks,
    pp_lockstep,
    prefill_dram_prefix_puller,
    prefill_dram_victim_pusher,
    radix_host_ops,
)
from sglang_tpu.disaggregation.decode_dram_offload.decode_dram_victim_receiver import (
    DecodeDramVictimReceiver,
)
from sglang_tpu.disaggregation.decode_dram_offload.pp_lockstep import (
    DRAM_OFFLOAD_PP_SYNC_TAG,
    PPDramUplinkStore,
    PPRankLockstep,
)
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_prefix_puller import (
    PrefillDramPrefixPuller,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
    RankLockstep,
    push_manifest,
)
from sglang_tpu.disaggregation.raiden import dram_offload_channel as raiden_offload
from sglang_tpu.disaggregation.raiden import pool_transfer
from sglang_tpu.disaggregation.raiden.dram_offload_channel import (
    PrefixRegistration,
)
from sglang_tpu.disaggregation.raiden.serde import (
    MessageTag,
    PrefixDrop,
    PrefixPull,
    PrefixReady,
    VictimPush,
    VictimTailPush,
)
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.testing.decode_dram_offload import (
    DECODE_ADDR,
    HYBRID_PAGE,
    PREFILL_ADDR,
    ROOM,
    SWITCH,
    FakeHostPool,
    decode_manager,
    hybrid_cache,
    prefill_manager,
    sent_frames,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------
# Threaded in-process PP group harness for testing PPRankLockstep & ZMQ uplink
# ---------------------------------------------------------------------------


class _ThreadPPGroup:
    """Minimal multi-threaded GroupCoordinator double for ``PPDramUplinkStore``
    and ``PPRankLockstep``: real ZMQ uplink sockets + queued P2P wave."""

    def __init__(self, pp_size: int) -> None:
        self.pp_size = pp_size
        self._bcast_ready = threading.Event()
        self._bcast_obj = None
        self._links = [queue.Queue() for _ in range(pp_size)]

    def for_rank(self, rank: int) -> _RankPPGroup:
        return _RankPPGroup(self, rank)


class _CompletedWork:
    def wait(self) -> None:
        return None


class _RankPPGroup:
    def __init__(self, shared: _ThreadPPGroup, rank: int) -> None:
        self._shared = shared
        self._rank = rank

    def broadcast_object(self, obj, src: int = 0):
        if self._rank == src:
            self._shared._bcast_obj = obj
            self._shared._bcast_ready.set()
            return obj
        assert self._shared._bcast_ready.wait(timeout=5.0)
        return self._shared._bcast_obj

    def send_object(self, obj, dst: int, async_send: bool = False, tag: int = 0):
        assert dst == self._rank + 1
        assert tag == DRAM_OFFLOAD_PP_SYNC_TAG
        # Deep-copy like Gloo serialization so caller mutations (e.g. del agreed[...])
        # cannot corrupt what the downstream rank receives.
        self._shared._links[dst].put(copy.deepcopy(obj))
        return [_CompletedWork()] if async_send else None

    def recv_object(self, src: int, tag: int = 0):
        assert src == self._rank - 1
        assert tag == DRAM_OFFLOAD_PP_SYNC_TAG
        return self._shared._links[self._rank].get(timeout=5.0)


class _FakeUplink:
    """In-memory deterministic uplink shared across simulated PP ranks."""

    def __init__(self, pp_size: int) -> None:
        self.pp_size = pp_size
        self.entries: dict[int, dict[tuple[str, int], list[int]]] = {}

    def view(self, rank: int) -> _FakeUplinkView:
        return _FakeUplinkView(self, rank)


class _FakeUplinkView:
    def __init__(self, store: _FakeUplink, rank: int) -> None:
        self._store = store
        self._rank = rank

    def report(self, key, values) -> None:
        if self._rank > 0:
            self._store.entries.setdefault(self._rank, {})[(key[0], int(key[1]))] = [
                int(v) for v in values
            ]

    def clear_report(self, key) -> None:
        norm = (key[0], int(key[1]))
        if self._rank == 0:
            for peer_map in self._store.entries.values():
                peer_map.pop(norm, None)
        else:
            self._store.entries.get(self._rank, {}).pop(norm, None)

    def collect_peers(self, key):
        norm = (key[0], int(key[1]))
        return [
            self._store.entries.get(r, {}).get(norm)
            for r in range(1, self._store.pp_size)
        ]

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. PP lockstep & async ZMQ uplink
# ---------------------------------------------------------------------------


class TestPPLockstep(CustomTestCase):
    @parameterized.expand([("pp2", 2), ("pp4", 4)])
    def test_real_zmq_uplink_and_forward_wave_agree_without_blocking(
        self, _name, pp_size
    ) -> None:
        """Real msgpack ZMQ PUSH->PULL uplink + PPSyncSendWindow forward wave."""
        shared = _ThreadPPGroup(pp_size)
        stores: list[PPDramUplinkStore | None] = [None] * pp_size
        locksteps: list[PPRankLockstep | None] = [None] * pp_size

        def init_rank(r: int) -> None:
            grp = shared.for_rank(r)
            with patch.object(
                pp_lockstep, "get_local_ip_auto", return_value="127.0.0.1"
            ):
                store = PPDramUplinkStore(pp_size, r, grp)
            stores[r] = store
            locksteps[r] = PPRankLockstep(
                pp_group=grp,
                pp_rank=r,
                pp_size=pp_size,
                pp_async_batch_depth=2,
                uplink=store,
            )

        threads = [
            threading.Thread(target=init_rank, args=(r,)) for r in range(pp_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            self.assertFalse(t.is_alive())

        try:
            # Stage r>0 reports ("offer", 77) with offer length 5, swa 2; rank 1
            # reports smaller ready value later to verify phase key isolation.
            for r in range(1, pp_size):
                locksteps[r].report(("offer", 77), [1, 5, -5, 2, -2])
                locksteps[r].report(("ready", 77), [2 if r > 1 else 1, 0, 0, 0, 0])

            # Wait until PP0 receives every peer's ZMQ uplink frame.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if all(p is not None for p in stores[0].collect_peers(("ready", 77))):
                    break
                time.sleep(0.01)

            # Run a forward wave across all ranks (PP0 enters first, downstream follow).
            results: list = [None] * pp_size

            def step_rank(r: int) -> None:
                results[r] = locksteps[r].reduce_keyed_min(
                    [
                        (("offer", 77), [1, 5, -5, 2, -2]),
                        (("ready", 77), [2, 0, 0, 0, 0]),
                        (None, [9 if r == 0 else 1, 0, 0, 0, 0]),
                    ]
                )

            step_threads = [
                threading.Thread(target=step_rank, args=(r,)) for r in range(pp_size)
            ]
            for t in step_threads:
                t.start()
            for t in step_threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())

            expected = [
                [1, 5, -5, 2, -2],
                [1, 0, 0, 0, 0],  # MIN across rank 0 (2), rank 1 (1), others (2)
                [9, 0, 0, 0, 0],  # key=None uses PP0's tree-deterministic row
            ]
            for r in range(pp_size):
                self.assertEqual(results[r], expected)

            # Deleting ("offer", 77) leaves ("ready", 77) intact (phase isolation).
            locksteps[0].clear_report(("offer", 77))
            self.assertTrue(
                all(p is None for p in stores[0].collect_peers(("offer", 77)))
            )
            self.assertTrue(
                all(p is not None for p in stores[0].collect_peers(("ready", 77)))
            )
        finally:
            for s in stores:
                if s is not None:
                    s.close()

    def test_pp_has_peer_failure_triggers_early_push_cancellation(self) -> None:
        """If PP rank > 0 fails a push locally, PP0 observes has_peer_failure."""
        shared = _ThreadPPGroup(2)
        uplink = _FakeUplink(2)
        ls0 = PPRankLockstep(
            pp_group=shared.for_rank(0), pp_rank=0, pp_size=2, uplink=uplink.view(0)
        )
        ls1 = PPRankLockstep(
            pp_group=shared.for_rank(1), pp_rank=1, pp_size=2, uplink=uplink.view(1)
        )
        self.assertFalse(ls0.has_peer_failure(("push_done", 1)))
        ls1.report(("push_done", 1), [1, 0, 0, 0])
        self.assertTrue(ls0.has_peer_failure(("push_done", 1)))
        ls0.clear_report(("push_done", 1))
        self.assertFalse(ls0.has_peer_failure(("push_done", 1)))

    def test_rank_lockstep_of_selects_pp_lockstep_for_pp_gt_1(self) -> None:
        """Production Scheduler exposes pp_group + RuntimeContext get_parallel(),
        not scheduler.pp_size / scheduler.pp_rank."""
        grp = _ThreadPPGroup(2).for_rank(0)
        scheduler = SimpleNamespace(
            attn_tp_cpu_group=None,
            pp_group=grp,
            server_args=SimpleNamespace(pp_async_batch_depth=0),
        )
        parallel = SimpleNamespace(pp_size=8, pp_rank=0, pp_async_batch_depth=1)
        with (
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=parallel,
            ),
            patch.object(
                pp_lockstep, "PPDramUplinkStore", return_value=_FakeUplink(8).view(0)
            ),
        ):
            lockstep = RankLockstep.of(scheduler)
        self.assertIsInstance(lockstep, PPRankLockstep)
        self.assertTrue(lockstep.is_pp)
        self.assertEqual(lockstep._pp_size, 8)
        self.assertEqual(lockstep._send_window.rounds, 9)

    def test_pp_begin_step_batches_many_broadcasts_within_one_round(self) -> None:
        """Regression for GPT-6.3 P0 #5: > (pp_size + async_depth) broadcasts
        within a single scheduler step must NOT stall PPSyncSendWindow waiting
        for PP1 before PP0 sends recv_reqs."""
        wait_calls = []

        class _BlockingWork:
            def wait(self) -> None:
                wait_calls.append(1)

        sent = []
        pp0_group = SimpleNamespace(
            send_object=lambda data, dst, async_send=False, tag=0: (
                sent.append(data),
                [_BlockingWork()],
            )[1]
        )
        ls0 = PPRankLockstep(
            pp_group=pp0_group,
            pp_rank=0,
            pp_size=2,
            pp_async_batch_depth=1,  # window rounds = 3
            uplink=_FakeUplink(2).view(0),
        )
        # Single scheduler iteration issuing 12 broadcasts (e.g. 3 hybrid READY rooms).
        ls0.begin_step()
        for i in range(12):
            ls0.reduce([[i]], dist.ReduceOp.MIN)
        # No send should have been waited on during this single step!
        self.assertEqual(len(wait_calls), 0)
        self.assertEqual(len(sent), 12)
        # Advancing 2 more steps stays within window=3; the 4th step drains step 1's 12 sends.
        ls0.begin_step()
        self.assertEqual(len(wait_calls), 0)
        ls0.begin_step()
        self.assertEqual(len(wait_calls), 0)
        ls0.begin_step()
        self.assertEqual(len(wait_calls), 12)

    def test_pp_covered_offer_abort_race_stays_in_lockstep(self) -> None:
        """Regression for GPT-6.3 P0 #6: if PP1 loses its local channel offer
        on abort after reporting it, PP1 still drops the covered offer via
        agreed row[1] <= covered without requesting an extra reduction wave."""
        shared = _ThreadPPGroup(2)
        uplink = _FakeUplink(2)
        ls0 = PPRankLockstep(
            pp_group=shared.for_rank(0), pp_rank=0, pp_size=2, uplink=uplink.view(0)
        )
        ls1 = PPRankLockstep(
            pp_group=shared.for_rank(1), pp_rank=1, pp_size=2, uplink=uplink.view(1)
        )
        # Both ranks already reported offer len=1 for ROOM; PP1 then lost its local offer.
        ls1.report(("offer", ROOM), [1, 1, -1, 0, 0])

        def _make_puller(rank: int, ls: PPRankLockstep, has_offer: bool):
            cache = SimpleNamespace(
                match_prefix=lambda _params: SimpleNamespace(
                    device_prefix_len=1, host_hit_length=0
                )
            )
            host_pool = FakeHostPool(16)
            ch = SimpleNamespace(
                filtered_offers=0,
                has_draft_swa=False,
                take_prefix_offer=lambda room: ([0], []) if has_offer else None,
                note_covered_prefix=lambda room, pages: None,
                resolve_prefix_pull=lambda room: None,
                forget_covered_prefix=lambda room: None,
                drain_host_reads=lambda: None,
            )
            ctx = DramOffloadWorkerContext(
                cache=cache,
                host_pool=host_pool,
                page_size=1,
                channel=ch,
                lockstep=ls,
            )
            return PrefillDramPrefixPuller(ctx)

        p0 = _make_puller(0, ls0, has_offer=True)
        p1 = _make_puller(1, ls1, has_offer=False)
        req = SimpleNamespace(
            bootstrap_room=ROOM,
            origin_input_ids=[1, 2, 3],
            extra_key=None,
            cache_salt=None,
        )
        errors = []

        def _run(puller, ls):
            try:
                ls.begin_step()
                puller.advance([req], waiting_reqs=[])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t0 = threading.Thread(target=_run, args=(p0, ls0))
        t1 = threading.Thread(target=_run, args=(p1, ls1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        self.assertEqual(errors, [])
        self.assertFalse(t0.is_alive())
        self.assertFalse(t1.is_alive())
        self.assertEqual(p0._plans, {})
        self.assertEqual(p1._plans, {})

    def test_pp_downstream_alloc_miss_enqueues_aligned_zombie_placeholder(
        self,
    ) -> None:
        """Regression for GPT-6.3 P0 #7: if PP0 reserves landing pages and PP1
        misses local allocation, both stages enqueue a zombie on discard and
        retire it cleanly in lockstep without leaking PP0's host pages."""
        shared = _ThreadPPGroup(2)
        uplink = _FakeUplink(2)
        ls0 = PPRankLockstep(
            pp_group=shared.for_rank(0), pp_rank=0, pp_size=2, uplink=uplink.view(0)
        )
        ls1 = PPRankLockstep(
            pp_group=shared.for_rank(1), pp_rank=1, pp_size=2, uplink=uplink.view(1)
        )

        def _make_puller(ls: PPRankLockstep, cap: int):
            pool = FakeHostPool(cap)
            cache = SimpleNamespace(
                evict_host=lambda n, comp: 0,
                dec_host_lock_ref=lambda *a: None,
            )
            ch = SimpleNamespace(
                has_draft_swa=False,
                filtered_offers=0,
                drain_host_reads=lambda: None,
                poll_host_reads=lambda rids: True if not rids else None,
                prefix_req_id=lambda room, swa=False, draft_swa=False: f"{room}#px",
                drop_prefix_pull=lambda *a, **kw: None,
                resolve_prefix_pull=lambda room: None,
            )
            ctx = DramOffloadWorkerContext(
                cache=cache,
                host_pool=pool,
                page_size=1,
                channel=ch,
                lockstep=ls,
            )
            puller = PrefillDramPrefixPuller(ctx)
            puller._plans[ROOM] = prefill_dram_prefix_puller.DramPrefixPullPlan(
                plan_id=1,
                first_page=0,
                num_pages=4,
                remote=[0, 1, 2, 3],
                have_indices=torch.empty(0, dtype=torch.int64),
                locks=[],
                decode_endpoint=None,
            )
            return puller, pool

        p0, pool0 = _make_puller(ls0, cap=16)
        p1, pool1 = _make_puller(ls1, cap=0)  # PP1 allocation misses

        def _reserve(puller, ls):
            ls.begin_step()
            ok = puller._reserve_host_landing(ROOM)
            self.assertTrue(ok)
            puller._discard_plan(ROOM, puller._plans.pop(ROOM))

        t0 = threading.Thread(target=_reserve, args=(p0, ls0))
        t1 = threading.Thread(target=_reserve, args=(p1, ls1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        self.assertEqual(len(p0._zombies), 1)
        self.assertEqual(len(p1._zombies), 1)
        self.assertIsNotNone(p0._zombies[0].new_indices)
        self.assertIsNone(p1._zombies[0].new_indices)
        self.assertEqual(pool0.used, 4)

        # Two steps: step 1 uplinks PP1's settled placeholder, step 2 frees both.
        for _ in range(2):
            t0 = threading.Thread(
                target=lambda: (ls0.begin_step(), p0.free_settled_host_landings())
            )
            t1 = threading.Thread(
                target=lambda: (ls1.begin_step(), p1.free_settled_host_landings())
            )
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
        self.assertEqual(p0._zombies, [])
        self.assertEqual(p1._zombies, [])
        self.assertEqual(pool0.used, 0)
        self.assertEqual(pool1.used, 0)

    def test_pp_victim_push_prep_prevents_registration_on_downstream_miss(
        self,
    ) -> None:
        """Regression for GPT-6.3 P1 pin-pressure: PP0 must NOT call
        register_host_read until PP1 reports push_prep ready=1, ok=1."""
        shared = _ThreadPPGroup(2)
        uplink = _FakeUplink(2)
        ls0 = PPRankLockstep(
            pp_group=shared.for_rank(0), pp_rank=0, pp_size=2, uplink=uplink.view(0)
        )
        ls1 = PPRankLockstep(
            pp_group=shared.for_rank(1), pp_rank=1, pp_size=2, uplink=uplink.view(1)
        )
        reg_calls = []

        def _make_pusher(rank: int, ls: PPRankLockstep):
            ch = SimpleNamespace(
                has_draft_swa=False,
                export_host_metadata=lambda pages, **kw: [b"" for _ in pages],
                register_host_read=lambda *a, **kw: (reg_calls.append(rank), True)[1],
                send_victim_push=lambda **kw: True,
                drain_host_reads=lambda: None,
                victim_reply=lambda seq: None,
                victim_prefix_missing=lambda seq: False,
                cancel_unposted_sources=lambda rids: None,
                poll_host_reads=lambda rids: True if not rids else None,
                forget_host_reads=lambda rids: None,
                forget_victim=lambda seq: None,
            )
            cache = SimpleNamespace(
                cache_controller=SimpleNamespace(
                    mem_pool_host=SimpleNamespace(available_size=lambda: 0)
                ),
                tree_core=SimpleNamespace(root_node=object()),
            )
            ctx = DramOffloadWorkerContext(
                cache=cache,
                host_pool=FakeHostPool(16),
                page_size=1,
                channel=ch,
                lockstep=ls,
            )
            return prefill_dram_victim_pusher.PrefillDramVictimPusher(ctx)

        pushers = [None, None]
        t0 = threading.Thread(
            target=lambda: pushers.__setitem__(0, _make_pusher(0, ls0))
        )
        t1 = threading.Thread(
            target=lambda: pushers.__setitem__(1, _make_pusher(1, ls1))
        )
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        p0, p1 = pushers

        class _WeakLeaf:
            def __init__(self, leaf_id: int) -> None:
                self.id = leaf_id
                self.key = SimpleNamespace(extra_key=None, cache_salt=None)
                self.parent = None

        fake_leaf = _WeakLeaf(1)
        p0._under_host_pressure = lambda: True
        p1._under_host_pressure = lambda: False
        p0._pick_coldest_host_leaf = lambda: (
            ("10.0.0.2", 31000),
            fake_leaf,
            [10, 11],
            [0, 1],
            [],
        )
        p1._pick_coldest_host_leaf = lambda: None
        p1._find_host_leaf_by_manifest = lambda *a: None

        with (
            patch.object(prefill_dram_victim_pusher, "lock_host_path", return_value=[]),
            patch.object(
                prefill_dram_victim_pusher, "unlock_host_path", return_value=None
            ),
        ):
            for step in range(3):
                if step > 0:
                    p0._under_host_pressure = lambda: False
                t0 = threading.Thread(
                    target=lambda: (ls0.begin_step(), p0.advance(serving=True))
                )
                t1 = threading.Thread(
                    target=lambda: (ls1.begin_step(), p1.advance(serving=True))
                )
                t0.start()
                t1.start()
                t0.join(timeout=5.0)
                t1.join(timeout=5.0)

        # Neither stage should have registered any Raiden source read!
        self.assertEqual(reg_calls, [])
        self.assertEqual(p0._pushes, {})
        self.assertEqual(p1._pushes, {})
        self.assertEqual(p0.stats["declined"], 1)
        self.assertEqual(p1.stats["declined"], 1)


# ---------------------------------------------------------------------------
# 2. Pipeline 1-to-1 pairing, refusal, bootstrap gating, active I/O
# ---------------------------------------------------------------------------


class TestPipelineOffloadPairingAndTransport(CustomTestCase):
    @parameterized.expand(
        [
            # CommonKVReceiver reverses pp_rank order inside each tp_rank.
            ("pp8_tp1_reversed_rank0", 8, 1, 0, 7),
            ("pp8_tp1_reversed_rank3", 8, 1, 3, 4),
            ("pp8_tp1_reversed_rank7", 8, 1, 7, 0),
            # PP4 x TP2 = 8 decode ranks, reversed pp order per tp rank.
            ("pp4_tp2_rank0_pp0_tp0", 4, 2, 0, 3),
            ("pp4_tp2_rank1_pp0_tp1", 4, 2, 1, 7),
            ("pp4_tp2_rank6_pp3_tp0", 4, 2, 6, 0),
            ("pp4_tp2_rank7_pp3_tp1", 4, 2, 7, 4),
        ]
    )
    def test_paired_info_index_handles_reversed_pp_order(
        self, _name, prefill_pp, prefill_tp, decode_rank, expected_idx
    ) -> None:
        infos = [
            {
                "pp_rank": pp,
                "attn_tp_rank": tp,
                "rank_ip": "10.0.0.1",
                "rank_port": 31000 + pp * prefill_tp + tp,
            }
            for tp in range(prefill_tp)
            for pp in reversed(range(prefill_pp))
        ]
        idx = pool_transfer._pipeline_offload_paired_info_index(
            infos,
            decode_attn_tp_rank=decode_rank,
            decode_attn_tp_size=prefill_pp * prefill_tp,
        )
        self.assertEqual(idx, expected_idx)
        info = infos[idx]
        worker_rank = info["pp_rank"] * prefill_tp + info["attn_tp_rank"]
        self.assertEqual(worker_rank, decode_rank)

    @parameterized.expand(
        [
            ("switch_both_off", False, False, 8, 8, 1, 8, None),
            (
                "switch_mismatch_prefill_on",
                True,
                False,
                8,
                8,
                8,
                8,
                "same value on both roles",
            ),
            (
                "switch_mismatch_decode_on",
                False,
                True,
                8,
                8,
                8,
                8,
                "same value on both roles",
            ),
            (
                "worker_count_mismatch",
                True,
                True,
                4,
                8,
                8,
                8,
                "1-to-1 host-pool pairing",
            ),
            ("peer_pp_mismatch", True, True, 8, 8, 4, 8, "peer_pp_size=4"),
            ("matched_pp8_tp8", True, True, 8, 8, 8, 8, None),
        ]
    )
    def test_pipeline_offload_refusal(
        self,
        _name,
        prefill_on,
        decode_on,
        decode_tp,
        prefill_workers,
        decode_peer_pp,
        prefill_pp,
        expected_substr,
    ) -> None:
        with SWITCH.override(prefill_on):
            reason = raiden_offload.pipeline_offload_refusal(
                decode_enabled=decode_on,
                decode_attn_tp=decode_tp,
                prefill_workers=prefill_workers,
                decode_peer_pp_size=decode_peer_pp,
                prefill_pp_size=prefill_pp,
            )
        if expected_substr is None:
            self.assertIsNone(reason)
        else:
            self.assertIsNotNone(reason)
            self.assertIn(expected_substr, reason)

    @parameterized.expand(
        [
            ("ipv4", "tcp://10.36.47.9:31005", ("10.36.47.9", 31005)),
            ("ipv6", "tcp://[2001:db8::1]:31005", ("2001:db8::1", 31005)),
        ]
    )
    def test_parse_tcp_endpoint(self, _name, endpoint, expected) -> None:
        self.assertEqual(pool_transfer._parse_tcp_endpoint(endpoint), expected)

    def test_pipeline_prefill_waits_for_paired_decode_and_resolves_on_recall_end(
        self,
    ) -> None:
        """Non-paired decode PIPELINE_REQ must not leave Bootstrapping; paired
        decode rank opens recall, and resolve_prefix_pull finishes bootstrap."""
        mgr = prefill_manager()
        mgr.pp_size = 8
        mgr.pp_rank = 3
        mgr._pipeline = SimpleNamespace(
            replies={ROOM: {"tcp://10.0.0.2:31000": {"attn_tp_rank": 0}}},
            active=lambda room: False,
        )
        # Non-paired decode rank has replied in pipeline.replies, NOT decode_addr.
        self.assertFalse(
            mgr.finish_bootstrap_if_decode_requested(ROOM, allow_create=True)
        )
        self.assertNotIn(ROOM, mgr.request_status)

        # Paired decode rank populates decode_addr and opens a prefix offer.
        accepted = []
        mgr.dram_offload_channel.set_on_offer_accepted(
            lambda room, blocks, swa: accepted.append((room, blocks, swa))
        )
        with mgr._state_lock:
            mgr._prefill.decode_addr[ROOM] = ("10.0.0.2", 31003)
            mgr.dram_offload_channel.accept_prefix_offer_locked(ROOM, [1, 2], [9])
        self.assertEqual(accepted, [(ROOM, [1, 2], [9])])

        # Recall is still open -> stays in Bootstrapping.
        self.assertFalse(
            mgr.finish_bootstrap_if_decode_requested(ROOM, allow_create=True)
        )
        self.assertNotIn(ROOM, mgr.request_status)

        # Resolving prefix pull automatically finishes PP bootstrap.
        mgr.dram_offload_channel.resolve_prefix_pull(ROOM)
        self.assertEqual(mgr.request_status.get(ROOM), KVPoll.WaitingForInput)

    def test_pipeline_active_io_includes_host_reads_pending(self) -> None:
        mgr = prefill_manager()
        mgr._pipeline = SimpleNamespace(active=lambda room: False)
        self.assertFalse(mgr.room_has_active_io(ROOM))
        self.assertFalse(mgr.sender_has_active_io(ROOM))
        with mgr._state_lock:
            mgr.dram_offload_channel._reads[f"{ROOM}#px"] = None
        self.assertTrue(mgr.room_has_active_io(ROOM))
        self.assertTrue(mgr.sender_has_active_io(ROOM))


# ---------------------------------------------------------------------------
# 3. Opaque PP decode backing store, peer_pp_size, hooks, DFlash2 megakernel
# ---------------------------------------------------------------------------


class TestOpaquePPDecodeAndDFlashExposure(CustomTestCase):
    @parameterized.expand(
        [
            ("offload_off", False, "1", "8", "7,8,8,8,8,8,8,7", 1),
            ("pipeline_off", True, "0", "8", "7,8,8,8,8,8,8,7", 1),
            ("explicit_peer_pp", True, "1", "8", "", 8),
            ("inferred_from_partition", True, "1", "0", "7,8,8,8,8,8,8,7", 8),
            ("default_single_stage", True, "1", "0", "", 1),
        ]
    )
    def test_decode_dram_offload_peer_pp_size(
        self, _name, switch_on, pipeline_env, peer_pp_env, partition_env, expected
    ) -> None:
        with (
            SWITCH.override(switch_on),
            patch.dict(
                "os.environ",
                {
                    "SGLANG_RAIDEN_PIPELINE_TRANSFER": pipeline_env,
                    "SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE": peer_pp_env,
                    "SGLANG_PP_LAYER_PARTITION": partition_env,
                },
            ),
        ):
            self.assertEqual(
                raiden_offload.decode_dram_offload_peer_pp_size(), expected
            )

    @parameterized.expand(
        [
            ("stage0_7layers_2full_5swa", 0, 0, 7, 2, 5, False),
            ("stage3_8layers_2full_6swa", 3, 23, 31, 2, 6, False),
            ("stage7_7layers_2full_5swa_plus_draft", 7, 55, 62, 2, 5, True),
        ]
    )
    def test_opaque_pp_stage_layer_partition_and_draft_placement(
        self,
        _name,
        decode_rank,
        exp_start,
        exp_end,
        exp_full_layers,
        exp_swa_layers,
        exp_has_draft,
    ) -> None:
        """Verify Muse Spark's 62-layer 7,8,8,8,8,8,8,7 partition maps Decode
        rank r to PP stage r with exact full/SWA counts and rank-7 DRAFT_SWA."""
        from sglang.srt.distributed.utils import get_pp_indices

        # Muse Spark full-attention global layers: 1, 5, 9, 13, ..., 61 (16 full, 46 SWA).
        full_layers = set(range(1, 62, 4))
        swa_layers = set(range(62)) - full_layers
        with patch.dict("os.environ", {"SGLANG_PP_LAYER_PARTITION": "7,8,8,8,8,8,8,7"}):
            start, end = get_pp_indices(62, decode_rank, 8)
        self.assertEqual((start, end), (exp_start, exp_end))
        self.assertEqual(
            len([l for l in full_layers if start <= l < end]), exp_full_layers
        )
        self.assertEqual(
            len([l for l in swa_layers if start <= l < end]), exp_swa_layers
        )
        self.assertEqual(decode_rank == 7, exp_has_draft)

    def test_build_opaque_peer_device_pool_unpacks_kv_pack_heads(self) -> None:
        """kv_pack_heads > 1 must divide packed head_dim back to logical head_dim."""
        created = []

        class _DummyPool:
            def __init__(self, **kwargs):
                created.append(kwargs)
                self.__dict__.update(kwargs)

        src = _DummyPool(
            page_size=256,
            store_dtype=torch.float8_e4m3fn,
            head_num=1,
            head_dim=128,  # packed 2x64
            v_head_dim=128,
            kv_pack_heads=2,
            device="cpu",
            allocation_label="full",
        )
        created.clear()
        pd_decode_swa_hicache._build_opaque_peer_device_pool(
            src, layer_num=2, start_layer=55, head_num=16
        )
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0]["size"], 0)
        self.assertEqual(created[0]["head_num"], 16)
        self.assertEqual(created[0]["head_dim"], 64)
        self.assertEqual(created[0]["v_head_dim"], 64)
        self.assertEqual(created[0]["layer_num"], 2)
        self.assertEqual(created[0]["start_layer"], 55)
        self.assertEqual(created[0]["end_layer"], 57)

    def test_extract_all_swa_draft_pool_accepts_only_all_swa_sidecars(self) -> None:
        swa_only = SimpleNamespace(layer_num=5, follows_target_swa_ids=True)
        plan_ok = HiCacheDraftPlan(
            mode=HiCacheDraftMode.SIDECAR, device_pools=(swa_only,)
        )
        self.assertIs(
            pd_decode_swa_hicache._extract_all_swa_draft_pool(plan_ok), swa_only
        )

        full_draft = SimpleNamespace(layer_num=1, follows_target_swa_ids=False)
        plan_full = HiCacheDraftPlan(
            mode=HiCacheDraftMode.SIDECAR, device_pools=(full_draft,)
        )
        self.assertIsNone(pd_decode_swa_hicache._extract_all_swa_draft_pool(plan_full))

        wrapped_swa = object.__new__(SWAKVPool)
        wrapped_swa.full_kv_pool = SimpleNamespace(layer_num=0)
        wrapped_swa.swa_kv_pool = SimpleNamespace(layer_num=5)
        plan_wrapped = HiCacheDraftPlan(
            mode=HiCacheDraftMode.SIDECAR, device_pools=(wrapped_swa,)
        )
        self.assertIs(
            pd_decode_swa_hicache._extract_all_swa_draft_pool(plan_wrapped),
            wrapped_swa.swa_kv_pool,
        )

    def test_opaque_decode_match_returns_empty_and_send_kv_metadata_still_offers(
        self,
    ) -> None:
        """Opaque peer decode never H2D-matches its host tree, yet still calls
        offer_host_prefix when decode_prefix_len == 0."""

        class _FakeCache:
            def lock(self, node):
                return ("lock", node)

        cache = _FakeCache()
        pd_decode_swa_hicache._opaque_peer_host_caches.add(cache)
        try:
            self.assertTrue(pd_decode_swa_hicache.uses_opaque_peer_host_cache(cache))
            match_res = SimpleNamespace(last_device_node="root")
            queue_obj = SimpleNamespace(
                tree_cache=cache,
                _build_decode_prefix_match=lambda req, res: (req.lock, res),
            )
            req = SimpleNamespace(origin_input_ids=[1, 2, 3, 4])
            with patch.object(
                pd_decode_swa_hicache, "match_kv_cache", return_value=match_res
            ) as m:
                out = pd_decode_swa_hicache._match_prefix_and_lock(
                    upstream=Mock(), queue=queue_obj, req=req
                )
            m.assert_called_once()
            self.assertEqual(m.call_args.args[2], [])
            self.assertEqual(out, (("lock", "root"), match_res))

            # dram_offload_hooks._send_kv_metadata calls offer_host_prefix even
            # with decode_prefix_len=0 for an opaque peer host cache.
            source = Mock()
            ext = SimpleNamespace(source=source)
            upstream = Mock(return_value="sent")
            with patch.object(dram_offload_hooks, "_extension", return_value=ext):
                res = dram_offload_hooks._send_kv_metadata(
                    upstream,
                    queue_obj,
                    "decode_req",
                    "kv_idx",
                    256,
                    decode_prefix_len=0,
                    destination=None,
                )
            self.assertEqual(res, "sent")
            source.offer_host_prefix.assert_called_once_with("decode_req")
        finally:
            pd_decode_swa_hicache._opaque_peer_host_caches.discard(cache)

    def test_decoupled_opaque_decode_caches_preserve_hbm_prefix_and_host_offload(
        self,
    ) -> None:
        """Decoupled opaque PP Decode routes HBM matching/inserts to main_cache
        and offload extension / reset / check_hicache_events to offload_cache."""

        class _FakeCache:
            def __init__(self, controller=None):
                self.cache_controller = controller

        ext = SimpleNamespace(
            landing=Mock(),
            source=Mock(),
        )
        offload_ctrl = Mock(
            spec=pd_decode_swa_hicache.TpuDMAHybridCacheController,
            decode_dram_extension=ext,
        )
        main_cache = _FakeCache(controller=None)
        offload_cache = _FakeCache(controller=offload_ctrl)

        pd_decode_swa_hicache._opaque_peer_host_caches.add(main_cache)
        pd_decode_swa_hicache._opaque_peer_host_caches.add(offload_cache)
        pd_decode_swa_hicache._opaque_offload_backing_caches[main_cache] = offload_cache
        try:
            self.assertTrue(
                pd_decode_swa_hicache.has_separate_opaque_offload_cache(main_cache)
            )
            self.assertIs(
                pd_decode_swa_hicache.opaque_offload_cache_of(main_cache),
                offload_cache,
            )
            self.assertIs(dram_offload_hooks._extension(main_cache), ext)

            # _decode_add does NOT suppress HBM radix cache inserts for decoupled caches.
            req = SimpleNamespace(skip_radix_cache_insert=False)
            queue_obj = SimpleNamespace(tree_cache=main_cache)
            upstream_add = Mock(return_value="added")
            self.assertEqual(
                dram_offload_hooks._decode_add(upstream_add, queue_obj, req), "added"
            )
            self.assertFalse(req.skip_radix_cache_insert)

            # _match_prefix_and_lock delegates directly to upstream HBM SWA matcher.
            upstream_match = Mock(return_value="hbm_match")
            self.assertEqual(
                pd_decode_swa_hicache._match_prefix_and_lock(
                    upstream_match, queue_obj, req
                ),
                "hbm_match",
            )
            upstream_match.assert_called_once_with(queue_obj, req)

            # _check_hicache_events and _process_hicache_local_restores are
            # no-ops on main_cache (no local L2/L3 HiCache DMA).
            upstream_check = Mock()
            pd_decode_swa_hicache._check_hicache_events(upstream_check, main_cache)
            upstream_check.assert_not_called()

            upstream_restore = Mock()
            pd_decode_swa_hicache._process_hicache_local_restores(
                upstream_restore, queue_obj, ["decode_req"]
            )
            upstream_restore.assert_not_called()

            # _log_hicache_stats reads host-pool stats from offload_cache and
            # restores scheduler.tree_cache to main_cache.
            offload_cache.token_to_kv_pool_host = SimpleNamespace(
                logical_size=1024, available_size=lambda: 256
            )
            reporter = SimpleNamespace(
                scheduler=SimpleNamespace(
                    enable_hierarchical_cache=True, tree_cache=main_cache
                ),
                stats=SimpleNamespace(),
            )
            seen_caches = []

            def _fake_upstream_log(rep):
                seen_caches.append(rep.scheduler.tree_cache)
                hp = getattr(rep.scheduler.tree_cache, "token_to_kv_pool_host", None)
                assert hp is not None
                rep.stats.hicache_host_used_tokens = (
                    hp.logical_size - hp.available_size()
                )
                rep.stats.hicache_host_total_tokens = hp.logical_size

            dram_offload_hooks._log_hicache_stats(_fake_upstream_log, reporter)
            self.assertEqual(seen_caches, [offload_cache])
            self.assertIs(reporter.scheduler.tree_cache, main_cache)
            self.assertEqual(reporter.stats.hicache_host_used_tokens, 768)
            self.assertEqual(reporter.stats.hicache_host_total_tokens, 1024)

            # _reset_cache releases extension and resets BOTH offload_cache and main_cache.
            reset_calls = []
            dram_offload_hooks._reset_cache(lambda c: reset_calls.append(c), main_cache)
            ext.landing.release_all.assert_called_once()
            ext.source.release_all.assert_called_once()
            self.assertEqual(reset_calls, [offload_cache, main_cache])
        finally:
            pd_decode_swa_hicache._opaque_offload_backing_caches.pop(main_cache, None)
            pd_decode_swa_hicache._opaque_peer_host_caches.discard(main_cache)
            pd_decode_swa_hicache._opaque_peer_host_caches.discard(offload_cache)

    @parameterized.expand(
        [
            ("decode_offload_on_exposes_sidecar", "decode", True, True),
            ("decode_offload_off_stays_none", "decode", False, False),
            ("prefill_offload_on_stays_none", "prefill", True, False),
        ]
    )
    def test_dflash2_megakernel_hicache_draft_plan_exposure(
        self, _name, mode, offload_on, expect_sidecar
    ) -> None:
        """Under PD Decode + DRAM offload, TpuBlockSpecWorker exposes its Raiden
        ingress draft KV pool as a SIDECAR even with dflash2_megakernel active."""
        worker = object.__new__(TpuBlockSpecWorker)
        worker._block_draft_worker = SimpleNamespace(
            kv_ring=None, dflash2_megakernel=object()
        )
        sentinel_plan = HiCacheDraftPlan(mode=HiCacheDraftMode.SIDECAR)
        with (
            SWITCH.override(offload_on),
            patch(
                "sglang_tpu.experimental.speculative.block_spec_worker.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=mode),
            ),
            patch(
                "sglang_tpu.experimental.speculative.base_spec_worker.TpuSpecWorker._build_hicache_draft_plan",
                return_value=sentinel_plan,
            ),
        ):
            plan = worker._build_hicache_draft_plan()
        if expect_sidecar:
            self.assertIs(plan, sentinel_plan)
        else:
            self.assertEqual(plan.mode, HiCacheDraftMode.NONE)


# ---------------------------------------------------------------------------
# 4. DRAFT_SWA serde, channel, recall, and victim push/receive round-trip
# ---------------------------------------------------------------------------


class TestDraftSwaOffloadRoundTrip(CustomTestCase):
    def test_serde_roundtrip_with_draft_swa_fields(self) -> None:
        ready = PrefixReady(
            room=ROOM,
            uuid=11,
            endpoint="10.0.0.2:7001",
            swa_uuid=12,
            swa_endpoint="10.0.0.2:7002",
            draft_swa_uuid=13,
            draft_swa_endpoint="10.0.0.2:7003",
            page_metadata=[b"f"],
            swa_page_metadata=[b"s"],
            draft_swa_page_metadata=[b"d"],
        )
        self.assertEqual(PrefixReady.from_frames(ready.to_frames()), ready)

        drop = PrefixDrop(room=ROOM, full=False, swa=False, draft_swa=True)
        self.assertEqual(PrefixDrop.from_frames(drop.to_frames()), drop)

        push = VictimPush(
            prefill="abc",
            seq=1,
            tokens=[10, 20],
            blocks=[0],
            address="10.0.0.1:7001",
            ack_endpoint=PREFILL_ADDR,
            uuid=99,
            swa_blocks=[0],
            swa_address="10.0.0.1:7002",
            draft_swa_address="10.0.0.1:7003",
            page_metadata=[b"f"],
            swa_page_metadata=[b"s"],
            draft_swa_page_metadata=[b"d"],
        )
        self.assertEqual(VictimPush.from_frames(push.to_frames()), push)

        tail = VictimTailPush(
            prefill="abc",
            seq=2,
            tokens=[10, 20, 30, 40],
            blocks=[1],
            address="10.0.0.1:7001",
            ack_endpoint=PREFILL_ADDR,
            uuid=100,
            swa_blocks=[1],
            swa_address="10.0.0.1:7002",
            draft_swa_address="10.0.0.1:7003",
            first_page=1,
        )
        self.assertEqual(VictimTailPush.from_frames(tail.to_frames()), tail)

    def test_decode_channel_registers_and_selectively_drops_draft_swa(self) -> None:
        """Rank 7 registers FULL + SWA + DRAFT_SWA under PrefixPull and
        selectively withdraws only DRAFT_SWA when PrefixDrop(full=False, swa=False, draft_swa=True)."""
        mgr = decode_manager()
        full = FakeHostPool(64)
        swa = FakeHostPool(64)
        draft_swa = FakeHostPool(64)
        full.transfer.host_control_address = lambda ip: f"{ip}:7001"
        swa.transfer.host_control_address = lambda ip: f"{ip}:7002"
        draft_swa.transfer.host_control_address = lambda ip: f"{ip}:7003"
        ch = mgr.dram_offload_channel
        ch.bind_host_pools(full, swa, draft_swa, retain_metadata=True)
        self.assertTrue(ch.has_draft_swa)

        ch.offer_resident_prefix(ROOM, [1, 2], [7, 8])
        ch.set_prefill_endpoint(ROOM, PREFILL_ADDR)
        mgr._dispatch(PrefixPull(room=ROOM, first_page=0, num_pages=2).to_frames())

        endpoint, frames = sent_frames(mgr)[-1]
        self.assertEqual(endpoint, PREFILL_ADDR)
        ready = PrefixReady.from_frames(frames)
        self.assertGreater(ready.uuid, 0)
        self.assertGreater(ready.swa_uuid, 0)
        self.assertGreater(ready.draft_swa_uuid, 0)
        self.assertEqual(ready.draft_swa_endpoint, "10.0.0.2:7003")
        self.assertIn(f"{ROOM}#px", full.transfer.registrations)
        self.assertIn(f"{ROOM}#pxs", swa.transfer.registrations)
        self.assertIn(f"{ROOM}#pxd", draft_swa.transfer.registrations)

        # Selective drop withdraws ONLY draft_swa.
        mgr._dispatch(
            PrefixDrop(room=ROOM, full=False, swa=False, draft_swa=True).to_frames()
        )
        self.assertNotIn(f"{ROOM}#px", full.transfer.withdrawn)
        self.assertNotIn(f"{ROOM}#pxs", swa.transfer.withdrawn)
        self.assertIn(f"{ROOM}#pxd", draft_swa.transfer.withdrawn)

    def test_draft_swa_host_pool_lookup_uses_real_host_pool_group_contract(
        self,
    ) -> None:
        """Regression for GPT-6.3 P0 #2: real HostPoolGroup.get_pool raises
        KeyError for absent pools; draft_swa_host_pool and startup_validation
        must check entry_map without raising."""
        from sglang.srt.mem_cache.pool_host.group import HostPoolGroup

        def _entry(name, pool):
            return SimpleNamespace(
                name=name,
                host_pool=pool,
                is_primary_index_anchor=(name == PoolName.KV),
            )

        kv_pool = SimpleNamespace(
            layout="page_first",
            page_size=256,
            device="cpu",
            size=256,
            logical_size=256,
            can_use_write_back_jit=False,
        )
        draft_pool = SimpleNamespace(
            layout="page_first",
            page_size=256,
            device="cpu",
            size=256,
            logical_size=256,
            can_use_write_back_jit=False,
        )
        group_without_draft = HostPoolGroup([_entry(PoolName.KV, kv_pool)])
        self.assertIsNone(
            radix_host_ops.draft_swa_host_pool(
                SimpleNamespace(host_pool_group=group_without_draft)
            )
        )
        group_with_draft_swa = HostPoolGroup(
            [_entry(PoolName.KV, kv_pool), _entry(PoolName.DRAFT_SWA, draft_pool)]
        )
        self.assertIs(
            radix_host_ops.draft_swa_host_pool(
                SimpleNamespace(host_pool_group=group_with_draft_swa)
            ),
            draft_pool,
        )
        self.assertIsNone(radix_host_ops.draft_swa_host_pool(SimpleNamespace()))

        # startup_validation._spec_allowed_on_raiden must not crash on missing PoolName.DRAFT.
        from sglang_tpu.disaggregation.decode_dram_offload import startup_validation

        sched = SimpleNamespace(
            spec_algorithm=SimpleNamespace(
                is_none=lambda: False, supports_pd_decode_swa_hicache=lambda: True
            ),
            draft_worker=SimpleNamespace(
                hicache_draft_plan=HiCacheDraftPlan(mode=HiCacheDraftMode.SIDECAR)
            ),
        )
        self.assertTrue(
            startup_validation._spec_allowed_on_raiden(
                scheduler=sched,
                tree_cache=SimpleNamespace(host_pool_group=group_with_draft_swa),
                hybrid_swa=True,
            )
        )

    def test_drain_host_reads_works_with_non_iterable_pp_consensus_store(self) -> None:
        """Regression for GPT-6.3 P0 #4: PPConsensusStore supports `in` but not
        iteration (`set(request_status)` raised KeyError(0))."""

        class _NonIterableStatusStore:
            def __init__(self, rooms):
                self._rooms = set(rooms)

            def __contains__(self, room):
                return room in self._rooms

            def __getitem__(self, room):
                if room not in self._rooms:
                    raise KeyError(room)
                return KVPoll.WaitingForInput

        mgr = prefill_manager()
        mgr.request_status = _NonIterableStatusStore({ROOM})
        full = FakeHostPool(16)
        mgr.dram_offload_channel.bind_host_pools(full)
        self.assertTrue(
            mgr.dram_offload_channel.register_host_read(f"{ROOM}#px", 1, [0])
        )
        full.transfer.complete("sent")
        mgr.dram_offload_channel.drain_host_reads()
        self.assertNotIn(f"{ROOM}#px", mgr.dram_offload_channel._reads)

    def test_pipeline_host_geometry_mismatch_and_cleared_room_rejected(self) -> None:
        """Regression for GPT-6.3 P1 geometry validation & cleared-room guard."""
        with SWITCH.override(True):
            refusal = raiden_offload.pipeline_offload_refusal(
                decode_enabled=True,
                decode_attn_tp=8,
                prefill_workers=8,
                decode_peer_pp_size=8,
                prefill_pp_size=8,
                decode_host_geometry=[
                    (256, 4096, "page_first"),
                    (256, 12288, "page_first"),
                ],
                prefill_host_geometry=[
                    (256, 4096, "page_first"),
                    (256, 10240, "page_first"),
                ],
            )
            self.assertIsNotNone(refusal)
            self.assertIn("geometry mismatch", refusal)

        # Cleared room must not recreate decode_addr or accept_prefix_offer.
        mgr = prefill_manager()
        mgr.pp_size = 8
        mgr._cleared_rooms = {ROOM: time.monotonic()}
        pre_pipe = object.__new__(pool_transfer.RaidenPoolTransfer)
        pre_pipe.manager = mgr
        pre_pipe.producer = True
        pre_pipe.rank = 0
        pre_pipe.workers = 8
        pre_pipe.replies = {}
        pre_pipe.sent = {}
        pre_pipe.early = {}
        pre_pipe.stage = {}
        pre_pipe.stripe = None
        pre_pipe._prefix_pages = lambda room: 0
        pre_pipe._reply = lambda room: None
        msg = [
            MessageTag.PIPELINE_REQ,
            str(ROOM).encode(),
            b"tcp://10.0.0.2:31000",
            json.dumps(
                {
                    "attn_tp_size": 8,
                    "attn_tp_rank": 0,
                    "kv_offload": True,
                    "offload_peer_pp_size": 8,
                    "prefix_blocks": [1, 2],
                    "prefix_swa_blocks": [3],
                }
            ).encode(),
        ]
        with SWITCH.override(True):
            pre_pipe._on_producer_message(ROOM, msg)
        self.assertNotIn(ROOM, mgr._prefill.decode_addr)
        self.assertIsNone(mgr.dram_offload_channel.take_prefix_offer(ROOM))

    def test_agentx_offload_recipe_passes_hicache_swa_fraction_validator(self) -> None:
        """Regression for GPT-6.3 P0 #1: default prefill recipe uses ratio-based
        HiCache without hicache_size and must pass validate_hicache_swa_fraction."""
        import importlib

        from sglang.srt.arg_groups.hicache_hook import validate_hicache_swa_fraction
        from sglang.srt.server_args import ServerArgs

        with patch.dict("os.environ", {"PREFILL_HICACHE_GB": ""}, clear=False):
            import benchmark.tpu.recipe.configs.muse_spark.pd_singlehost_pp8_agentx_dflash_offload as recipe

            importlib.reload(recipe)
            for cfg in (recipe.PREFILL_CONFIG, recipe.DECODE_CONFIG):
                args = cfg["server_args"]
                sa = ServerArgs(
                    model_path=args["model_path"],
                    enable_hierarchical_cache=args["enable_hierarchical_cache"],
                    hicache_ratio=args.get("hicache_ratio", 2.0),
                    hicache_size=args.get("hicache_size", 0),
                    hicache_swa_fraction=args.get("hicache_swa_fraction"),
                )
                validate_hicache_swa_fraction(sa)

    def test_rank7_victim_push_and_receive_transfer_draft_swa_with_same_manifest(
        self,
    ) -> None:
        """Rank 7 sends and receives the 3rd DRAFT_SWA read while sharing the
        exact same ``push_manifest`` as ranks 0..6 (no draft)."""
        # Verify manifest identity between rank 0 (no draft) and rank 7 (draft).
        tokens = list(range(HYBRID_PAGE * 2))
        m_rank0 = push_manifest(tokens, None, None, 2, 2, 0)
        m_rank7 = push_manifest(tokens, None, None, 2, 2, 0)
        self.assertEqual(m_rank0, m_rank7)

        # Decode receiver on rank 7 starts FULL + SWA + DRAFT_SWA host reads.
        cache, _alloc = hybrid_cache(window=HYBRID_PAGE * 2)
        full_pool = cache.cache_controller.host
        swa_pool = radix_host_ops.swa_host_pool(cache)
        ch = MagicMock()
        ch.has_draft_swa = True
        ch.start_host_read.return_value = True
        ch.poll_host_reads.return_value = True
        push = VictimPush(
            prefill="ns",
            seq=1,
            tokens=tokens,
            blocks=[10, 11],
            address="10.0.0.1:7001",
            ack_endpoint=PREFILL_ADDR,
            uuid=55,
            swa_blocks=[20, 21],
            swa_address="10.0.0.1:7002",
            draft_swa_address="10.0.0.1:7003",
            page_metadata=[b"f0", b"f1"],
            swa_page_metadata=[b"s0", b"s1"],
            draft_swa_page_metadata=[b"d0", b"d1"],
        )
        ch.received_pushes.return_value = {("ns", 1): push}
        ch.take_push.return_value = push

        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=full_pool,
            swa_host_pool=swa_pool,
            window_tokens=HYBRID_PAGE * 2,
            page_size=HYBRID_PAGE,
            channel=ch,
            lockstep=RankLockstep(None),
        )
        receiver = DecodeDramVictimReceiver(ctx)
        receiver._admit_agreed_pushes()
        # Sequential staging: admission starts FULL only (avoids simultaneous
        # Full+SWA+DRAFT_SWA RDMA contention against live prefill->decode KV).
        self.assertEqual(ch.start_host_read.call_count, 1)
        self.assertFalse(ch.start_host_read.call_args_list[0].kwargs.get("swa"))
        self.assertFalse(ch.start_host_read.call_args_list[0].kwargs.get("draft_swa"))

        # Stage 1: FULL finishes -> starts SWA.
        receiver.finish_agreed_landings()
        self.assertEqual(receiver.stats["landed"], 0)
        self.assertEqual(ch.start_host_read.call_count, 2)
        self.assertTrue(ch.start_host_read.call_args_list[1].kwargs.get("swa"))

        # Stage 2: SWA finishes -> starts DRAFT_SWA on rank 7.
        receiver.finish_agreed_landings()
        self.assertEqual(receiver.stats["landed"], 0)
        self.assertEqual(ch.start_host_read.call_count, 3)
        draft_call = ch.start_host_read.call_args_list[2]
        self.assertTrue(draft_call.kwargs.get("draft_swa"))
        self.assertEqual(draft_call.args[2], "10.0.0.1:7003")
        self.assertEqual(draft_call.args[3], [20, 21])

        # Stage 3: DRAFT_SWA finishes -> lands push, restores all 3 metadata pools, acks.
        receiver.finish_agreed_landings()
        self.assertEqual(receiver.stats["landed"], 1)
        # 3 metadata restores including draft_swa.
        self.assertEqual(ch.restore_host_metadata.call_count, 3)
        self.assertTrue(
            ch.restore_host_metadata.call_args_list[2].kwargs.get("draft_swa")
        )
        ch.send_victim_ack.assert_called_once_with(
            endpoint=PREFILL_ADDR, seq=1, stored=True, prefix_missing=False
        )

    def test_rank7_prefix_puller_starts_and_restores_draft_swa(self) -> None:
        """On rank 7 (has_draft_swa=True), PrefillDramPrefixPuller starts the
        3rd DRAFT_SWA read and restores draft_swa metadata."""
        cache, _alloc = hybrid_cache(window=HYBRID_PAGE * 2)
        full_pool = cache.cache_controller.host
        swa_pool = radix_host_ops.swa_host_pool(cache)
        ch = MagicMock()
        ch.has_draft_swa = True
        ch.filtered_offers = 0
        ch.taken = set()

        def take(room):
            if room in ch.taken:
                return None
            ch.taken.add(room)
            return [1, 2], [7, 8]

        ch.take_prefix_offer.side_effect = take
        ch.ask_prefix_pull.return_value = DECODE_ADDR
        ch.prefix_req_id.side_effect = lambda room, swa=False, draft_swa=False: (
            f"{room}#pxd" if draft_swa else (f"{room}#pxs" if swa else f"{room}#px")
        )
        ch.prefix_ready.return_value = PrefixRegistration(
            uuid=11,
            endpoint="10.0.0.2:7001",
            swa_uuid=12,
            swa_endpoint="10.0.0.2:7002",
            draft_swa_uuid=13,
            draft_swa_endpoint="10.0.0.2:7003",
            page_metadata=[b"f0", b"f1"],
            swa_page_metadata=[b"s0", b"s1"],
            draft_swa_page_metadata=[b"d0", b"d1"],
        )
        ch.start_host_read.return_value = True
        ch.poll_host_reads.return_value = True

        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=full_pool,
            swa_host_pool=swa_pool,
            window_tokens=HYBRID_PAGE * 2,
            page_size=HYBRID_PAGE,
            channel=ch,
            lockstep=RankLockstep(None),
        )
        puller = PrefillDramPrefixPuller(ctx)
        req = SimpleNamespace(
            bootstrap_room=ROOM,
            origin_input_ids=list(range(HYBRID_PAGE * 3)),
            extra_key=None,
            cache_salt=None,
        )
        # Step 1: take offer & ask; Step 2: receive READY & start 3 reads; Step 3: settle.
        puller.advance([req], waiting_reqs=[])
        puller.advance([req], waiting_reqs=[])
        self.assertEqual(ch.start_host_read.call_count, 3)
        self.assertTrue(ch.start_host_read.call_args_list[2].kwargs.get("draft_swa"))
        puller.advance([req], waiting_reqs=[])
        self.assertTrue(puller.insert_recalled_host_prefix(req))
        self.assertEqual(ch.restore_host_metadata.call_count, 3)
        self.assertTrue(
            ch.restore_host_metadata.call_args_list[2].kwargs.get("draft_swa")
        )

    @parameterized.expand(
        [
            ("arrives_after_20_fast_rounds_within_timeout", 20, 2.0, True),
            ("missing_rank_drops_after_timeout", 20, 20.0, False),
        ]
    )
    def test_decode_receiver_tolerates_pp_wave_skew_until_wall_timeout(
        self, _name, fast_rounds, elapsed_s, peer_arrives
    ):
        """PP prefill stages deliver VICTIM_PUSH staggered across pipeline wave
        latencies (0.5-5s), outlasting _MAX_UNAGREED_ROUNDS fast decode ticks.
        Decode must keep the push until the wall-clock timeout elapses."""
        from sglang_tpu.disaggregation.decode_dram_offload.decode_dram_victim_receiver import (
            _CADENCE,
            DecodeDramVictimReceiver,
        )
        from sglang_tpu.disaggregation.raiden.serde import VictimPush

        cache, _alloc = hybrid_cache(window=HYBRID_PAGE * 2)
        full_pool = cache.cache_controller.host
        swa_pool = radix_host_ops.swa_host_pool(cache)
        now = [100.0]
        push = VictimPush(
            prefill="ns-pp",
            seq=1,
            ack_endpoint="tcp://10.0.0.1:8000",
            tokens=list(range(HYBRID_PAGE * 2)),
            blocks=[0, 1],
            uuid=99,
            address="10.0.0.1:7001",
            swa_blocks=[0, 1],
            swa_address="10.0.0.1:7002",
        )
        pushes = {("ns-pp", 1): push}
        ch = MagicMock()
        ch.has_draft_swa = False
        ch.received_pushes.side_effect = lambda: dict(pushes)
        ch.take_push.side_effect = lambda k: pushes.pop(k, None)
        ch.start_host_read.return_value = True
        ch.poll_host_reads.return_value = None

        common_ready = [False]

        class _StaggeredLockstep(RankLockstep):
            def common_to_all_ranks(self, keys):
                return list(keys) if common_ready[0] else []

        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=full_pool,
            swa_host_pool=swa_pool,
            window_tokens=HYBRID_PAGE * 2,
            page_size=HYBRID_PAGE,
            channel=ch,
            lockstep=_StaggeredLockstep(None),
        )
        receiver = DecodeDramVictimReceiver(
            ctx, unagreed_timeout_s=15.0, monotonic=lambda: now[0]
        )
        # Advance many fast decode rounds (> _MAX_UNAGREED_ROUNDS) within 1s.
        dt = elapsed_s / fast_rounds
        for _ in range(fast_rounds):
            now[0] += dt
            for _ in range(_CADENCE):
                receiver.advance()

        if peer_arrives:
            # Push was NOT dropped prematurely; once PP7 arrives, it is granted.
            self.assertEqual(receiver.stats["dropped"], 0)
            common_ready[0] = True
            for _ in range(_CADENCE):
                receiver.advance()
            self.assertEqual(receiver.stats["granted"], 1)
            self.assertEqual(receiver.stats["dropped"], 0)
        else:
            # Missing peer past both round count and wall timeout drops cleanly.
            self.assertEqual(receiver.stats["dropped"], 1)
            self.assertEqual(receiver.stats["granted"], 0)

    @parameterized.expand(
        [
            ("zero_local_prefix", 0),
            ("one_page_local_prefix", HYBRID_PAGE),
        ]
    )
    def test_concurrent_identical_prefix_recalls_do_not_compare_tensors(
        self, _name, local_prefix_len
    ):
        """Two concurrent recalls sharing identical remote/SWA pages and
        have_indices tensors must not trigger structural tensor equality in
        _inflight_swa_tokens()."""
        from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_prefix_puller import (
            DramPrefixPullPlan,
        )

        cache, _alloc = hybrid_cache(window=HYBRID_PAGE * 2)
        full_pool = cache.cache_controller.host
        swa_pool = radix_host_ops.swa_host_pool(cache)
        ch = MagicMock()
        ch.has_draft_swa = False
        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=full_pool,
            swa_host_pool=swa_pool,
            window_tokens=HYBRID_PAGE * 2,
            page_size=HYBRID_PAGE,
            channel=ch,
            lockstep=RankLockstep(None),
        )
        puller = PrefillDramPrefixPuller(ctx)
        have_a = torch.arange(local_prefix_len, dtype=torch.int64)
        have_b = torch.arange(local_prefix_len, dtype=torch.int64)
        puller._plans[101] = DramPrefixPullPlan(
            plan_id=1,
            first_page=local_prefix_len // HYBRID_PAGE,
            num_pages=2,
            remote=[5, 6],
            have_indices=have_a,
            locks=[],
            swa_remote=[7, 8],
        )
        puller._plans[102] = DramPrefixPullPlan(
            plan_id=2,
            first_page=local_prefix_len // HYBRID_PAGE,
            num_pages=2,
            remote=[5, 6],
            have_indices=have_b,
            locks=[],
            swa_remote=[7, 8],
        )
        # Zombie with allocated swa_indices adds 2 more pages; zombie with None adds 0.
        puller._zombies.append(
            DramPrefixPullPlan(
                plan_id=3,
                first_page=0,
                num_pages=1,
                remote=[9],
                have_indices=have_a,
                locks=[],
                swa_remote=[10, 11],
                swa_indices=torch.arange(HYBRID_PAGE * 2, dtype=torch.int64),
            )
        )
        puller._zombies.append(
            DramPrefixPullPlan(
                plan_id=4,
                first_page=0,
                num_pages=1,
                remote=[12],
                have_indices=have_b,
                locks=[],
                swa_remote=[13, 14],
                swa_indices=None,
            )
        )
        self.assertEqual(puller._inflight_swa_tokens(), HYBRID_PAGE * 6)

    def test_pp_memory_release_skips_nested_settlement_loop(self):
        """On PP prefill, _release_memory_occupation_weights must not call
        _settle_host_transfers in a loop (which exhausts PPSyncSendWindow)."""
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks

        ext = dram_offload_hooks.PrefillDramOffloadExtension(
            recall=SimpleNamespace(
                _lockstep=SimpleNamespace(is_pp=True),
                holds_host_landing_pages=MagicMock(return_value=True),
            ),
            push=SimpleNamespace(
                has_pushes_in_flight=MagicMock(return_value=True),
                retire_settled_pushes=MagicMock(),
            ),
        )
        scheduler = SimpleNamespace(
            tree_cache="tree", disaggregation_mode=DisaggregationMode.PREFILL
        )
        updater = SimpleNamespace(scheduler=scheduler)
        upstream = MagicMock(return_value="busy_refused")
        with (
            patch.object(dram_offload_hooks, "_extension", return_value=ext),
            patch.object(dram_offload_hooks, "_settle_host_transfers") as settle,
        ):
            res = dram_offload_hooks._release_memory_occupation_weights(
                upstream, updater, "req"
            )
        self.assertEqual(res, "busy_refused")
        settle.assert_not_called()
        upstream.assert_called_once_with(updater, "req")

    def test_decode_receiver_caches_push_manifest_across_rounds(self):
        """push_manifest must be computed once per received push, not rehashed
        every _CADENCE decode iterations while waiting for PP stages."""
        from sglang_tpu.disaggregation.decode_dram_offload import (
            decode_dram_victim_receiver as receiver_mod,
        )
        from sglang_tpu.disaggregation.raiden.serde import VictimPush

        cache, _alloc = hybrid_cache(window=HYBRID_PAGE * 2)
        full_pool = cache.cache_controller.host
        swa_pool = radix_host_ops.swa_host_pool(cache)
        now = [100.0]
        push = VictimPush(
            prefill="ns-cache",
            seq=1,
            ack_endpoint="tcp://10.0.0.1:8000",
            tokens=list(range(HYBRID_PAGE * 2)),
            blocks=[0, 1],
            uuid=77,
            address="10.0.0.1:7001",
            swa_blocks=[0, 1],
            swa_address="10.0.0.1:7002",
        )
        pushes = {("ns-cache", 1): push}
        ch = MagicMock()
        ch.has_draft_swa = False
        ch.received_pushes.side_effect = lambda: dict(pushes)
        ch.take_push.side_effect = lambda k: pushes.pop(k, None)

        class _NeverReady(RankLockstep):
            def common_to_all_ranks(self, keys):
                return []

        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=full_pool,
            swa_host_pool=swa_pool,
            window_tokens=HYBRID_PAGE * 2,
            page_size=HYBRID_PAGE,
            channel=ch,
            lockstep=_NeverReady(None),
        )
        receiver = receiver_mod.DecodeDramVictimReceiver(
            ctx, unagreed_timeout_s=15.0, monotonic=lambda: now[0]
        )
        with patch.object(
            receiver_mod, "push_manifest", wraps=receiver_mod.push_manifest
        ) as spy:
            for _ in range(10):
                now[0] += 0.2
                for _ in range(receiver_mod._CADENCE):
                    receiver.advance()
        self.assertEqual(spy.call_count, 1)

    def test_partial_victim_registration_withdraws_unpublished_source(self):
        """If SWA registration fails after FULL succeeds, FULL is provably
        unpublished (VICTIM_PUSH is never sent) and withdrawn immediately."""
        from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_victim_pusher import (
            PrefillDramVictimPusher,
            _PushInFlight,
        )

        cache, _alloc = hybrid_cache(window=HYBRID_PAGE * 2)
        full_pool = cache.cache_controller.host
        swa_pool = radix_host_ops.swa_host_pool(cache)
        ch = MagicMock()
        ch.has_draft_swa = False
        ch.register_host_read.side_effect = [True, False]
        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=full_pool,
            swa_host_pool=swa_pool,
            window_tokens=HYBRID_PAGE * 2,
            page_size=HYBRID_PAGE,
            channel=ch,
            lockstep=RankLockstep(None),
        )
        pusher = PrefillDramVictimPusher(ctx)
        push = _PushInFlight(seq=5, leaf=None, locks=[], sent_at=0.0)
        ok = pusher._register_leaf_pages(push, uuid=42, pages=[1, 2], swa_pages=[3, 4])
        self.assertFalse(ok)
        ch.withdraw_unpublished_reads.assert_called_once()
        self.assertEqual(len(ch.withdraw_unpublished_reads.call_args[0][0]), 1)
        self.assertEqual(push.read_ids, [])

    def test_pp_ready_deadline_falls_back_immediately_for_late_offer(self):
        """An offer arriving near bootstrap_timeout (within headroom) must set
        ready_deadline_at == now_mono so PP READY falls back immediately instead
        of exceeding bootstrap_timeout."""
        import time as _time

        from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_prefix_puller import (
            _PullProposal,
        )

        cache, _alloc = hybrid_cache(window=HYBRID_PAGE * 2)
        full_pool = cache.cache_controller.host
        swa_pool = radix_host_ops.swa_host_pool(cache)
        ch = MagicMock()
        ch.has_draft_swa = False
        ch.ready_timeout_s = 0.0
        ch._mgr = SimpleNamespace(bootstrap_timeout=300.0)
        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=full_pool,
            swa_host_pool=swa_pool,
            window_tokens=HYBRID_PAGE * 2,
            page_size=HYBRID_PAGE,
            channel=ch,
            lockstep=RankLockstep(None),
        )
        puller = PrefillDramPrefixPuller(ctx)
        # Offer arrives 299.5s into a 300s bootstrap timeout.
        proposal = _PullProposal(
            blocks=[0, 1],
            swa_blocks=[0, 1],
            node=cache.tree_core.root_node,
            have_pages=0,
            have_indices=[],
            bootstrap_init_time=_time.time() - 299.5,
        )
        now_mono = 500.0
        deadline = puller._compute_ready_deadline(now_mono=now_mono, proposal=proposal)
        self.assertEqual(deadline, now_mono)

    def test_opaque_draft_heads_use_attached_draft_model_config(self):
        """A 4-KV-head draft replicated across TP8 (head_num=1 per decode rank)
        must size the PP7 opaque DRAFT_SWA pool to 4 heads via
        _draft_model_config, not 1 * 8 = 8."""
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.speculative.base_spec_worker import (
            HiCacheDraftMode,
            HiCacheDraftPlan,
        )

        draft_cfg = SimpleNamespace(get_num_kv_heads=lambda tp: max(1, 4 // tp))
        swa_dev = SimpleNamespace(
            layer_num=5,
            start_layer=0,
            head_num=1,
            head_dim=128,
            dtype=torch.bfloat16,
            page_size=256,
            _draft_model_config=draft_cfg,
        )
        wrapper = SWAKVPool.__new__(SWAKVPool)
        wrapper.full_kv_pool = SimpleNamespace(layer_num=0)
        wrapper.swa_kv_pool = swa_dev
        draft_plan = HiCacheDraftPlan(
            mode=HiCacheDraftMode.SIDECAR,
            device_pools=(wrapper,),
        )
        extracted = pd_decode_swa_hicache._extract_all_swa_draft_pool(draft_plan)
        self.assertIs(extracted, swa_dev)
        self.assertEqual(
            getattr(extracted, "_draft_model_config").get_num_kv_heads(1), 4
        )

    def test_unpaired_late_pipeline_req_on_cleared_room_does_not_leak_reply(self):
        """A late unpaired PIPELINE_REQ after room cleanup must be dropped
        before recreating self.replies[room]."""
        import json
        import threading

        from sglang_tpu.disaggregation.raiden.pool_transfer import RaidenPoolTransfer
        from sglang_tpu.disaggregation.raiden.serde import MessageTag

        mgr = SimpleNamespace(
            _state_lock=threading.Lock(),
            _aborted=set(),
            _cleared_rooms={77},
            _require_frames=lambda *_a, **_kw: None,
            pp_size=8,
            _prefill=SimpleNamespace(decode_addr={}),
            dram_offload_channel=SimpleNamespace(
                accept_prefix_offer_locked=MagicMock()
            ),
        )
        transfer = RaidenPoolTransfer.__new__(RaidenPoolTransfer)
        transfer.manager = mgr
        transfer.producer = True
        transfer.rank = 0
        transfer.workers = 8
        transfer.replies = {}
        transfer.sent = {}
        transfer.early = {}
        transfer.stage = {}
        transfer.stripe = None
        payload = json.dumps(
            {
                "kv_offload": False,
                "attn_tp_size": 8,
                "attn_tp_rank": 3,
                "offload_peer_pp_size": 1,
            }
        ).encode()
        transfer._on_producer_message(
            77,
            [MessageTag.PIPELINE_REQ, b"77", b"tcp://10.0.0.2:9000", payload],
        )
        self.assertNotIn(77, transfer.replies)


if __name__ == "__main__":
    unittest.main()
