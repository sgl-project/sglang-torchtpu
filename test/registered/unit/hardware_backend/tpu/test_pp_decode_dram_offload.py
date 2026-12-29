"""CPU unit tests for PP -> TP decode DRAM offload lockstep.

Covers ``pp_lockstep.py`` and ``rank_lockstep.py``: async msgpack ZMQ
``PPDramUplinkStore``, non-blocking ``PPRankLockstep`` forward wave,
write-once phase isolation across staggered PP steps, and step batching.
"""

from __future__ import annotations

import copy
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch.distributed as dist
from parameterized import parameterized

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import pp_lockstep
from sglang_tpu.disaggregation.decode_dram_offload.pp_lockstep import (
    DRAM_OFFLOAD_PP_SYNC_TAG,
    PPDramUplinkStore,
    PPRankLockstep,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import RankLockstep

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


if __name__ == "__main__":
    unittest.main()
