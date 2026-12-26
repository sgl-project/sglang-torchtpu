"""A pipeline-parallel prefill against a tensor-parallel decode, both ends of
the offload wired as the engines wire them (dram_offload_hooks.py): real radix
caches on every prefill stage, real workers, real raiden channels, and the
hooks the pipeline loop calls. The test moves the messages, runs the ring the
way scheduler_pp_mixin does, and completes the native transfers, which are
doubles."""

import unittest
from array import array
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import (
    decode_stage_branches,
    dram_offload_hooks,
    offload_trace,
    prefill_dram_victim_pusher,
    radix_host_ops,
    stage_pool_builder,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store import (
    StagePoolLayout,
)
from sglang_tpu.disaggregation.raiden.common import _tcp_endpoint
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    FULL,
    HYBRID_PAGE,
    FakeHostTransfer,
    decode_manager,
    full_cache,
    device_hit,
    host_hit,
    hybrid_cache,
    insert_tokens,
    offload_context,
    prefill_manager,
    pushed_req,
    root_node,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

STAGES = 2
LAG = 3
DECODE_PORT = 5555


def _layout(host_pool, *, stage, stages, window=False):
    return StagePoolLayout(stage, stages, (("bfloat16", (1, 2, 64)),), 1024, window)


class _Stage:
    """One stage of the prefill: its cache, manager, bootstrap queue and the
    scheduler surface the hooks read."""

    def __init__(self, index, cache_and_allocator=None, page_size=1):
        self.cache, self.allocator = cache_and_allocator or full_cache(
            kv_size=64, host_capacity=32
        )
        self.mgr = prefill_manager()
        self.mgr.pp_rank, self.mgr.pp_size = index, STAGES
        self.mgr.rank_port = 6000 + index
        self.channel = self.mgr.dram_offload_channel
        self.queue = SimpleNamespace(queue=[])
        self.scheduler = SimpleNamespace(
            tree_cache=self.cache,
            # The engine attaches the extension while it builds the queue.
            disagg_prefill_bootstrap_queue=None,
            waiting_queue=[],
            running_batch=SimpleNamespace(is_empty=lambda: True),
            token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
        )
        self.queue.scheduler = self.scheduler
        self.extension = dram_offload_hooks.attach_dram_offload_extension(
            cache=self.cache, channel=self.channel, scheduler=self.scheduler
        )
        self.scheduler.disagg_prefill_bootstrap_queue = self.queue
        self.host = self.extension.push._ctx.host_pool
        self.swa_host = self.extension.push._ctx.swa_host_pool
        self.draft = self.extension.push._draft_pool
        self.delivered = 0

    @property
    def endpoint(self):
        return _tcp_endpoint(ip=self.mgr.local_ip, port=self.mgr.rank_port)


class _Pair:
    def __init__(self, test, make_cache=None, page_size=1, draft=False):
        if draft:
            # Every stage runs draft layers: a sidecar pool that follows the
            # full-attention pool's page ids.
            patcher = patch.object(
                dram_offload_hooks,
                "draft_sidecar_host_pools",
                lambda cache: (SimpleNamespace(transfer=FakeHostTransfer()), None),
            )
            patcher.start()
            test.addCleanup(patcher.stop)
            allow = tpu_envs.SGLANG_PD_OFFLOAD_ALLOW_DRAFT.override(True)
            allow.__enter__()
            test.addCleanup(allow.__exit__, None, None, None)
        for target, value in (
            ("stage_pool_layout", _layout),
            ("build_stage_pool", lambda layout, pages, device: FakeHostTransfer()),
        ):
            patcher = patch.object(stage_pool_builder, target, value)
            patcher.start()
            test.addCleanup(patcher.stop)
        override = tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(True)
        override.__enter__()
        test.addCleanup(override.__exit__, None, None, None)

        self.stages = [
            _Stage(index, make_cache() if make_cache else None, page_size)
            for index in range(STAGES)
        ]
        self.decode = SimpleNamespace(mgr=decode_manager(), delivered=0)
        mgr = self.decode.mgr
        mgr.attn_tp_size, mgr.rank_port = 1, DECODE_PORT
        self.decode.endpoint = _tcp_endpoint(ip=mgr.local_ip, port=DECODE_PORT)
        self.decode.queue = SimpleNamespace(queue=[], _deferred_releases=[])
        own_pool = SimpleNamespace(
            transfer=SimpleNamespace(
                num_host_pages=64, _device_tensors=[[SimpleNamespace(device="cpu")]]
            )
        )
        self.decode.extension = dram_offload_hooks._stage_decode_extension(
            mgr.dram_offload_channel,
            SimpleNamespace(attn_tp_cpu_group=None),
            own_pool,
            page_size,
            self.decode.queue,
        )
        self.popped = []
        self._ring = deque([None] * LAG)

    # ----- transport -------------------------------------------------------------

    def deliver(self):
        """Hand every message sent since the last call to its endpoint."""
        ends = {stage.endpoint: stage for stage in self.stages}
        ends[self.decode.endpoint] = self.decode
        moved = True
        while moved:
            moved = False
            for end in list(ends.values()):
                calls = end.mgr._send_multipart_locked.call_args_list
                for call in calls[end.delivered :]:
                    ends[call.args[0]].mgr._dispatch(call.args[1])
                    moved = True
                end.delivered = len(calls)

    def decode_asks_for(self, room):
        """The decode's pipeline request for a room reaches every stage."""
        channel = self.decode.mgr.dram_offload_channel
        consumer = dict(
            attn_tp_size=1, attn_tp_rank=0, **channel.pipeline_consumer_fields(room)
        )
        for stage in self.stages:
            stage.channel.on_pipeline_request(room, self.decode.endpoint, consumer)

    # ----- the loops -------------------------------------------------------------

    def ring_step(self, n=1, ready=()):
        """Micro-batch slots of the prefill pipeline: every stage folds its
        ready and failed request ids, and the lists of ``LAG`` slots ago are
        applied by every stage. ``ready``: request ids whose transfer state
        would let them leave bootstrap."""
        for _ in range(n):
            good = bad = None
            for stage in self.stages:
                mine = dram_offload_hooks._get_rids(
                    lambda scheduler, queue: (
                        [
                            r.rid
                            for r in queue
                            if r.rid in ready and self._open(stage, r)
                        ],
                        [],
                    ),
                    stage.scheduler,
                    stage.queue.queue,
                )
                good = mine[0] if good is None else list(set(good) & set(mine[0]))
                bad = mine[1] if bad is None else list(set(bad) | set(mine[1]))
            self._ring.append([good, bad])
            consensus = self._ring.popleft()
            for stage in self.stages:
                if consensus is not None:
                    consensus = dram_offload_hooks._process_bootstrapped_queue(
                        lambda scheduler, rids, stage=stage: self._process(stage, rids),
                        stage.scheduler,
                        consensus,
                    )
            self.deliver()

    @staticmethod
    def _open(stage, req):
        with stage.channel._lock:
            return not stage.channel.prefix_pull_open_locked(req.bootstrap_room)

    def _process(self, stage, rids):
        """scheduler.process_bootstrapped_queue: pop by consensus, pass on
        the popped request ids."""

        def pop(queue, *, pp_good_rids, pp_bad_rids, return_failed_reqs=True):
            good = [r for r in queue.queue if r.rid in pp_good_rids]
            queue.queue[:] = [r for r in queue.queue if r.rid not in pp_good_rids]
            return good, []

        good, _ = dram_offload_hooks._pop_bootstrapped(
            pop, stage.queue, pp_good_rids=rids[0], pp_bad_rids=rids[1]
        )
        if good:
            self.popped.append((stage.mgr.pp_rank, [r.rid for r in good]))
        return [[r.rid for r in good], []]

    def decode_step(self, rounds=1):
        for _ in range(rounds * decode_stage_branches._CADENCE):
            self.decode.extension.source.settle_offers()
            self.decode.extension.landing.advance()
        self.deliver()

    # ----- shortcuts ---------------------------------------------------------------

    def request(self, room, tokens):
        reqs = []
        for stage in self.stages:
            req = pushed_req(room=room, tokens=tokens)
            req.rid = f"rid-{room}"
            stage.queue.queue.append(req)
            # As the request's sender does: the room is live on this stage.
            stage.mgr.request_status[room] = "bootstrapping"
            reqs.append(req)
        return reqs

    def stage_transfers(self, status):
        for stage in self.stages:
            stage.host.transfer.complete(status)
            if stage.swa_host is not None:
                stage.swa_host.transfer.complete(status)
            if stage.draft is not None:
                stage.draft.transfer.complete(status)

    def decode_transfers(self, status):
        for transfer in self.decode.extension.landing._pools._pools.values():
            transfer.complete(status)

    def holds(self):
        check = dram_offload_hooks._holds_host_pages_outside_tree
        return [check(s.extension) for s in self.stages], check(self.decode.extension)


class TestPipelinePrefillAgainstTensorParallelDecode(CustomTestCase):
    SESSION = list(range(100, 116))

    def _serve_and_push(self, pair):
        """The prefill serves the session to the decode, holds it in host
        RAM, and pushes it under host pressure."""
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        self.assertEqual(sorted(pair.popped), [(0, ["rid-1"]), (1, ["rid-1"])])
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=16))
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            stage.scheduler.waiting_queue.append("serving")
        # Every stage proposes the branch, then all begin the push.
        pair.ring_step(LAG + 2)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [1, 1]
        )
        pair.decode_step()

    def _serve_then_idle(self, pair):
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=16))
            self.assertFalse(stage.scheduler.waiting_queue)
            stage.scheduler.disagg_prefill_bootstrap_queue.queue.clear()
        pair.ring_step(LAG + 2)
        pair.decode_step()
        pair.ring_step(2)

    def test_an_idle_engine_pushes_what_the_load_left_in_host_ram(self):
        """The ring steps on an idle engine too. Pushed only while serving,
        what a full host pool holds when the load stops is pushed when the
        load comes back, as host eviction takes it."""
        pair = _Pair(self)
        self._serve_then_idle(pair)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [1, 1]
        )
        self.assertEqual(pair.holds(), ([True, True], True))
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        # Pushed once: the idle engine settles and can be flushed.
        pair.ring_step(2 * (LAG + 2))
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [1, 1]
        )
        self.assertFalse(any(s.extension.workers.busy() for s in pair.stages))

    def test_an_idle_engine_pushes_nothing_with_the_switch_off(self):
        with patch.dict("os.environ", {"SGLANG_PD_OFFLOAD_PUSH_WHILE_IDLE": "0"}):
            pair = _Pair(self)
        self._serve_then_idle(pair)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [0, 0]
        )

    def _serve_on_the_device_then_idle(self, pair):
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        for stage in pair.stages:
            stage.scheduler.disagg_prefill_bootstrap_queue.queue.clear()
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
        pair.ring_step(LAG + 2)
        pair.decode_step()

    def test_an_idle_engine_stages_a_device_session_and_pushes_it(self):
        """A session that is only on the device reaches host RAM when the
        load comes back, and is evicted from there before a push can begin
        (seen: within 0.2 s). Opt-in, an idle engine copies it to host RAM
        and pushes it."""
        name = "SGLANG_PD_OFFLOAD_STAGE_IDLE_DEVICE_SESSIONS"
        with patch.dict("os.environ", {name: "1"}):
            pair = _Pair(self)
        self._serve_on_the_device_then_idle(pair)
        for stage in pair.stages:
            self.assertEqual(stage.extension.push.stats["staged"], 1)
            self.assertEqual(stage.extension.workers.push.stats["started"], 1)
            # Copied, and still on the device.
            self.assertEqual(len(stage.host.transfer.registrations), 1)
            self.assertEqual(device_hit(stage.cache, self.SESSION), 16)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        self.assertEqual(pair.decode.extension.landing.store.used_pages, 16)
        pair.ring_step(2 * (LAG + 2))
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            self.assertEqual(stage.extension.push.stats["staged"], 1)
        self.assertEqual(pair.holds(), ([False, False], False))
        # Host eviction takes the copies; the session stays on the device.
        for stage in pair.stages:
            self.assertEqual(stage.cache.evict_host(16, FULL), 16)
            self.assertEqual(device_hit(stage.cache, self.SESSION), 16)
            stage.cache.evict(EvictParams(num_tokens=16))
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)

    def test_a_session_host_ram_has_no_room_for_is_not_staged_again(self):
        name = "SGLANG_PD_OFFLOAD_STAGE_IDLE_DEVICE_SESSIONS"
        with patch.dict("os.environ", {name: "1"}):
            pair = _Pair(self)
        for stage in pair.stages:
            stage.cache.backup_node_for_write_back = MagicMock(return_value=False)
        self._serve_on_the_device_then_idle(pair)
        pair.ring_step(3 * (LAG + 2))
        for stage in pair.stages:
            self.assertEqual(stage.extension.push.stats["staging_failed"], 1)
            self.assertEqual(stage.extension.workers.push.stats["started"], 1)
            self.assertEqual(stage.extension.workers.push.stats["declined"], 1)
            self.assertEqual(stage.host.transfer.registrations, {})
        self.assertEqual(pair.holds(), ([False, False], False))

    def test_a_device_session_stays_where_it_is_with_the_switch_off(self):
        name = "SGLANG_PD_OFFLOAD_STAGE_IDLE_DEVICE_SESSIONS"
        with patch.dict("os.environ", {name: "0"}):
            pair = _Pair(self)
        self._serve_on_the_device_then_idle(pair)
        for stage in pair.stages:
            self.assertEqual(stage.extension.push.stats["staged"], 0)
            self.assertEqual(stage.extension.workers.push.stats["started"], 0)
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)

    def test_a_serving_engine_stages_nothing(self):
        name = "SGLANG_PD_OFFLOAD_STAGE_IDLE_DEVICE_SESSIONS"
        with patch.dict("os.environ", {name: "1"}):
            pair = _Pair(self)
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        for stage in pair.stages:
            stage.scheduler.waiting_queue.append("serving")
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["started"], 0)

    def test_a_cold_branch_is_pushed_stage_by_stage_and_recalled(self):
        pair = _Pair(self)
        self._serve_and_push(pair)
        landing = pair.decode.extension.landing
        # One pool per stage, each reading that stage's pages into the same ids.
        self.assertEqual(
            sorted(landing._pools._pools), [(0, False, False), (1, False, False)]
        )
        for index, stage in enumerate(pair.stages):
            (read,) = landing._pools.transfer(index).reads.values()
            (registered,) = stage.host.transfer.registrations.values()
            self.assertEqual(read["remote_block_ids"], registered[1])
            self.assertEqual(read["local_block_ids"], list(range(16)))
        self.assertEqual(pair.holds(), ([True, True], True))

        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        self.assertEqual(landing.store.used_pages, 16)
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(16, FULL)
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
        self.assertEqual(pair.holds(), ([False, False], False))

        # The session returns. The decode matches it in the stage-layout
        # index and names the pages in its request to every stage.
        tokens = self.SESSION + [1, 2, 3, 4]
        reqs = pair.request(7, tokens)
        decode_req = SimpleNamespace(req=reqs[0])
        pair.decode.queue.queue.append(decode_req)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        # The room stays in bootstrap while the recall is open.
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertNotIn((0, ["rid-7"]), pair.popped)
        for index, stage in enumerate(pair.stages):
            (read,) = stage.host.transfer.reads.values()
            self.assertEqual(read["remote_block_ids"], list(range(16)))
            registered = landing._pools.transfer(index).registrations
            self.assertEqual([r[1] for r in registered.values()], [list(range(16))])
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            self.assertEqual(stage.extension.workers.recall.stats["pulled_pages"], 16)
        self.assertIn((0, ["rid-7"]), pair.popped)
        self.assertIn((1, ["rid-7"]), pair.popped)

        # The decode's pin goes once the request left its queues.
        self.assertTrue(pair.holds()[1])
        pair.decode.queue.queue.clear()
        pair.decode_step()
        self.assertEqual(pair.holds(), ([False, False], False))
        # What was just recalled is not pushed back at that length.
        pair.ring_step(LAG + 3)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [1, 1]
        )

    def test_the_decode_builds_its_stage_pools_at_the_first_request(self):
        # Staging off: an idle pair would push its session, a message too.
        name = "SGLANG_PD_OFFLOAD_STAGE_IDLE_DEVICE_SESSIONS"
        with patch.dict("os.environ", {name: "0"}):
            pair = _Pair(self)
        landing = pair.decode.extension.landing
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        self.assertIsNone(landing.store)
        pair.decode_step()
        # Before any push: every stage announced its layout.
        self.assertIsNotNone(landing.store)
        self.assertEqual(landing.stats["announced"], 1)
        self.assertEqual(
            sorted(landing._pools._pools), [(0, False, False), (1, False, False)]
        )
        self.assertEqual(pair.holds(), ([False, False], False))
        for stage in pair.stages:
            self.assertEqual(len(stage.extension.push._announced), 1)
            self.assertEqual(stage.extension.workers.push.stats["started"], 0)
        # A second request to the same decode announces nothing more.
        sent = [len(s.mgr._send_multipart_locked.call_args_list) for s in pair.stages]
        pair.request(2, list(range(200, 216)))
        pair.decode_asks_for(2)
        pair.ring_step(LAG + 2, ready={"rid-2"})
        pair.decode_step()
        self.assertEqual(landing.stats["announced"], 1)
        self.assertEqual(
            [len(s.mgr._send_multipart_locked.call_args_list) for s in pair.stages],
            sent,
        )

    def test_a_recall_waits_for_every_decode_rank_to_ask(self):
        """The offer comes with the first decode rank's request; each stage
        asks the rank that hosts its pool. Decided before that rank asked, a
        stage could not ask and the recall was given up on every stage."""
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            stage.cache.evict_host(16, FULL)
        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(2, tokens)
        channel = pair.decode.mgr.dram_offload_channel
        pair.decode.extension.source.offer_stage_prefix(
            room=2, tokens=tokens, scope=(None, None)
        )
        fields = channel.pipeline_consumer_fields(2)
        # A decode of two ranks: the first asks, with the offer.
        for stage in pair.stages:
            stage.channel.on_pipeline_request(
                2, pair.decode.endpoint, dict(attn_tp_size=2, attn_tp_rank=0, **fields)
            )
        pair.ring_step(2 * (LAG + 2))
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.recall.stats["offers"], 0)
        for stage in pair.stages:
            stage.channel.on_pipeline_request(
                2, pair.decode.endpoint, dict(attn_tp_size=2, attn_tp_rank=1, **fields)
            )
        pair.ring_step(2 * (LAG + 2))
        for stage in pair.stages:
            stats = stage.extension.workers.recall.stats
            self.assertEqual((stats["offers"], stats["failed"]), (1, 0))

    def test_a_recall_that_fails_on_one_stage_is_given_up_by_all(self):
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            stage.cache.evict_host(16, FULL)
        free = [stage.host.available_size() for stage in pair.stages]
        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        pair.stages[0].host.transfer.complete("received")
        pair.stages[1].host.transfer.complete("failed")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage, was_free in zip(pair.stages, free):
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
            self.assertEqual(stage.host.available_size(), was_free)
            self.assertEqual(stage.extension.workers.recall.stats["failed"], 1)
        # The prefill computes the prompt: the request leaves bootstrap.
        self.assertIn((0, ["rid-7"]), pair.popped)

    def _stored_then_returning(self, pair, *, evict=True):
        """The branch is stored on the decode; its session returns as room 7."""
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        if evict:
            for stage in pair.stages:
                stage.cache.evict_host(16, FULL)
        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)

    def test_a_request_that_leaves_during_its_recall_frees_the_landing(self):
        pair = _Pair(self)
        self._stored_then_returning(pair)
        free = [stage.host.available_size() for stage in pair.stages]
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertTrue(all(s.extension.recall._pulls for s in pair.stages))
        # The request is dropped on every stage in the same slot (an abort).
        for stage in pair.stages:
            stage.queue.queue.clear()
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4)
        for stage, was_free in zip(pair.stages, free):
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
            self.assertEqual(stage.host.available_size(), was_free)
            self.assertEqual(stage.extension.recall._pins, {})
        self.assertEqual(pair.holds()[0], [False, False])

    def test_no_stage_pulls_what_every_stage_still_holds(self):
        pair = _Pair(self)
        self._stored_then_returning(pair, evict=False)
        # Offer, then who lacks it, then the request's own bootstrap vote.
        pair.ring_step(3 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(stage.host.transfer.reads, {})
            self.assertEqual(stage.extension.workers.recall.stats["held"], 1)
        self.assertIn((0, ["rid-7"]), pair.popped)

    def test_the_decodes_answer_decides_a_push_whose_registration_went_unread(self):
        """The decode reads only the pages it does not hold yet. A stage's
        registration it had no use for ends at the native deadline, reported
        as failed, on a branch the decode stored (seen live on a hybrid model:
        three stored branches were counted as declined)."""
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("failed")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
        self.assertEqual(pair.decode.extension.landing.store.used_pages, 16)
        self.assertEqual(pair.holds(), ([False, False], False))

    def test_a_push_the_decode_cannot_store_is_declined_on_every_stage(self):
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("failed")
        pair.stage_transfers("failed")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["declined"], 1)
        self.assertEqual(pair.decode.extension.landing.store.used_pages, 0)
        self.assertEqual(pair.holds(), ([False, False], False))


class TestHybridWindowTravelsStageByStage(CustomTestCase):
    """A hybrid sliding-window model: every stage pushes and recalls the
    window that ends where the branch ends, through its own SWA host pool and
    the decode's window pool of that stage."""

    def test_an_idle_engine_stages_a_hybrid_device_session_with_its_windows(self):
        """Staged from the device, a hybrid branch is copied with the window
        at its end and those inside it, as a device eviction's write-back
        would copy them, and pushed with them."""
        page, window = HYBRID_PAGE, 2 * HYBRID_PAGE
        pair = _Pair(self, lambda: hybrid_cache(window=window), page_size=page)
        session = list(range(4 * page))
        for stage in pair.stages:
            stage.cache.insert(
                InsertParams(
                    key=RadixKey(array("q", session)),
                    value=torch.arange(1, 1 + len(session), dtype=torch.int64),
                )
            )
        pair.request(1, session)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        for stage in pair.stages:
            self.assertEqual(stage.host.used, 0)
            stage.scheduler.disagg_prefill_bootstrap_queue.queue.clear()
        pair.ring_step(2 * LAG + 4)
        pair.decode_step()
        for stage in pair.stages:
            self.assertEqual(stage.extension.push.stats["staged"], 1)
            self.assertEqual(stage.host.used, len(session))
            # Copied, and still on the device.
            self.assertEqual(device_hit(stage.cache, session), len(session))
        landing = pair.decode.extension.landing
        for index in range(STAGES):
            (full,) = landing._pools.transfer(index).reads.values()
            (swa,) = landing._pools.transfer(index, swa=True).reads.values()
            self.assertEqual(len(full["remote_block_ids"]), 4)
            self.assertEqual(len(swa["remote_block_ids"]), 2)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        self.assertEqual((landing.store.used_pages, landing.store.used_windows), (4, 1))
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
        self.assertEqual(pair.holds(), ([False, False], False))

    def test_a_hybrid_branch_is_pushed_and_recalled_with_its_window(self):
        page, window = HYBRID_PAGE, 2 * HYBRID_PAGE
        pair = _Pair(self, lambda: hybrid_cache(window=window), page_size=page)
        session = list(range(4 * page))
        for stage in pair.stages:
            radix_host_ops.insert_host_prefix(
                stage.cache,
                RadixKey(array("q", session)),
                stage.host.alloc(len(session)),
                page,
                swa_indices=stage.swa_host.alloc(window),
            )
            stage.scheduler.waiting_queue.append("serving")
        pair.request(1, session)
        pair.decode_asks_for(1)
        pair.ring_step(2 * LAG + 4, ready={"rid-1"})
        pair.decode_step()
        landing = pair.decode.extension.landing
        self.assertEqual(
            sorted(landing._pools._pools),
            [(0, False, False), (0, True, False), (1, False, False), (1, True, False)],
        )
        for index in range(STAGES):
            (full,) = landing._pools.transfer(index).reads.values()
            (swa,) = landing._pools.transfer(index, swa=True).reads.values()
            self.assertEqual(
                (len(full["remote_block_ids"]), len(swa["remote_block_ids"])), (4, 2)
            )
            self.assertEqual(
                (full["local_block_ids"], swa["local_block_ids"]),
                ([0, 1, 2, 3], [0, 1]),
            )
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        self.assertEqual((landing.store.used_pages, landing.store.used_windows), (4, 1))
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(len(session), FULL)
            self.assertEqual(stage.host.used, 0)

        # The session returns one page longer.
        tokens = session + list(range(1000, 1000 + page))
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[: 4 * page], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for index, stage in enumerate(pair.stages):
            self.assertEqual(
                sorted(stage.extension.recall._pulls[7].read_ids), ["7#px", "7#pxs"]
            )
            registered = landing._pools.transfer(index, swa=True).registrations
            self.assertEqual([r[1] for r in registered.values()], [[0, 1]])
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(
                (stage.host.used, stage.swa_host.used), (len(session), window)
            )
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 1)
        self.assertIn((1, ["rid-7"]), pair.popped)


class TestDraftSidecarTravelsWithTheBranch(CustomTestCase):
    """With a draft (opt-in), every stage moves its draft sidecar pool at the
    page ids of the full-attention pages it belongs to."""

    SESSION = list(range(100, 116))

    def _stored(self, pair):
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=16))
            stage.scheduler.waiting_queue.append("serving")
        pair.ring_step(LAG + 2)
        pair.decode_step()

    def test_push_and_recall_move_the_sidecar_at_the_same_page_ids(self):
        pair = _Pair(self, draft=True)
        self._stored(pair)
        landing = pair.decode.extension.landing
        self.assertEqual(
            sorted(landing._pools._pools),
            [(0, False, False), (0, False, True), (1, False, False), (1, False, True)],
        )
        for index, stage in enumerate(pair.stages):
            (full,) = stage.host.transfer.registrations.values()
            ((name, draft),) = stage.draft.transfer.registrations.items()
            self.assertTrue(name.endswith(":draft"))
            # Same UUID, same page ids as the full pages.
            self.assertEqual(draft, full)
            (read,) = landing._pools.transfer(index, draft=True).reads.values()
            (source,) = landing._pools.transfer(index).reads.values()
            self.assertEqual(read["remote_block_ids"], full[1])
            self.assertEqual(read["local_block_ids"], source["local_block_ids"])
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(16, FULL)

        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for index, stage in enumerate(pair.stages):
            (full,) = stage.host.transfer.reads.values()
            ((name, draft),) = stage.draft.transfer.reads.items()
            self.assertEqual(name, "7#pxd")
            # The sidecar lands at the host page ids of the landing itself.
            self.assertEqual(draft["local_block_ids"], full["local_block_ids"])
            self.assertEqual(draft["remote_block_ids"], full["remote_block_ids"])
            self.assertEqual(draft["uuid"], full["uuid"])
            registered = landing._pools.transfer(index, draft=True).registrations
            self.assertEqual([r[1] for r in registered.values()], [list(range(16))])
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 1)

    def test_a_sidecar_read_that_fails_gives_the_recall_up_on_all_stages(self):
        pair = _Pair(self, draft=True)
        self._stored(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            stage.cache.evict_host(16, FULL)
        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            stage.host.transfer.complete("received")
        pair.stages[0].draft.transfer.complete("received")
        pair.stages[1].draft.transfer.complete("failed")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
            self.assertEqual(stage.extension.workers.recall.stats["failed"], 1)

    def test_without_the_opt_in_no_sidecar_is_looked_up(self):
        with patch.object(
            dram_offload_hooks,
            "draft_sidecar_host_pools",
            side_effect=AssertionError("looked up without the opt-in"),
        ):
            pair = _Pair(self)
        self.assertIsNone(pair.stages[0].draft)


class TestPageByteCheck(CustomTestCase):
    """SGLANG_PD_OFFLOAD_VERIFY_PAGES: a recalled page must hold bytes the
    stage pushed for the same tokens."""

    @staticmethod
    def _pool(blocks, layers=2):
        """A host pool whose manager hands out block bytes."""
        manager = SimpleNamespace(
            read_block_bytes=lambda layer, page: blocks[page] + bytes([layer])
        )
        return SimpleNamespace(transfer=SimpleNamespace(_mgr=manager, layer_num=layers))

    def test_pushed_bytes_verify_and_other_bytes_do_not(self):
        from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
            PageByteCheck,
        )

        check = PageByteCheck(page_size=2)
        tokens = [1, 2, 3, 4, 5, 6]
        source = self._pool({10: b"a", 11: b"b", 12: b"c", 20: b"w"})
        check.record("s", tokens, source, [10, 11, 12], "full")
        check.record("s", tokens, source, [20], "window")
        # The same bytes land in other pages of the pool after a recall.
        landed = self._pool({0: b"a", 1: b"b", 2: b"c", 7: b"w"})
        self.assertEqual(check.verify("s", tokens, landed, [0, 1, 2], "full"), 0)
        self.assertEqual(check.verify("s", tokens, landed, [7], "window"), 0)
        # A shorter recall of the same branch: its first two pages.
        self.assertEqual(check.verify("s", tokens[:4], landed, [0, 1], "full"), 0)
        self.assertEqual(check.stats["verified_pages"], 6)
        # Pages in the wrong order, and a window read as full pages.
        self.assertEqual(check.verify("s", tokens, landed, [1, 0, 2], "full"), 2)
        self.assertEqual(check.verify("s", tokens, landed, [7], "full"), 1)
        self.assertEqual(check.stats["mismatched_pages"], 3)
        # Tokens this stage never pushed are unknown, not wrong.
        self.assertEqual(check.verify("s", [9, 9], landed, [0], "full"), 0)
        self.assertEqual(check.verify("other", tokens, landed, [0, 1, 2], "full"), 0)
        self.assertEqual(check.stats["unknown_pages"], 4)

    def test_the_same_prefix_pushed_twice_keeps_both_contents(self):
        """The decode keeps the first bytes it stored for a page; a later push
        of the same tokens computed in other chunks has other bytes."""
        from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
            PageByteCheck,
        )

        check = PageByteCheck(page_size=2)
        check.record("s", [1, 2], self._pool({0: b"first"}), [0], "full")
        check.record("s", [1, 2], self._pool({0: b"second"}), [0], "full")
        for content in (b"first", b"second"):
            self.assertEqual(
                check.verify("s", [1, 2], self._pool({5: content}), [5], "full"), 0
            )
        self.assertEqual(
            check.verify("s", [1, 2], self._pool({5: b"third"}), [5], "full"), 1
        )

    def test_a_pool_without_block_access_is_skipped(self):
        from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
            PageByteCheck,
        )

        check = PageByteCheck(page_size=2)
        pool = SimpleNamespace(transfer=FakeHostTransfer())
        check.record("s", [1, 2], pool, [0], "full")
        self.assertEqual(check.verify("s", [1, 2], pool, [0], "full"), 0)
        self.assertEqual(sum(check.stats.values()), 0)


class _StagePushOpsFixture:
    """One stage's push ops on a real tree that holds two sessions in host
    RAM, ``a`` colder than ``b``."""

    def setUp(self):
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        self.cache, self.allocator = full_cache(kv_size=64, host_capacity=32)
        self.host = self.cache.cache_controller.host
        channel = MagicMock()
        channel.stage_decode_peers.return_value = (1, {0: "tcp://d0"})
        with patch.object(stage_prefill_ops, "stage_pool_layout", _layout):
            self.ops = stage_prefill_ops.StagePushOps(
                offload_context(cache=self.cache, channel=channel),
                stage=0,
                stages=1,
                serving=lambda: True,
            )
        self.a, self.b = list(range(100, 108)), list(range(200, 208))
        for room, tokens in ((1, self.a), (2, self.b)):
            insert_tokens(self.cache, self.allocator, tokens)
            self.ops.note_decode_of(
                pushed_req(room=room, tokens=tokens), recalled=False
            )
        self.cache.evict(EvictParams(num_tokens=16))

    def _coldest(self):
        return self.ops.pick()[0]


class TestStagePushOps(_StagePushOpsFixture, CustomTestCase):
    """What one stage does to its tree for a push, on a real tree."""

    def test_a_push_that_began_is_not_begun_again_by_a_late_verdict(self):
        """A verdict that comes back after a gap is applied again; the tree
        says that the push of this length began."""
        key, candidate = self._coldest()
        self.assertIs(candidate.leaf, root_node(self.cache, self.a[0]))
        self.assertTrue(self.ops.still_pushable(candidate))
        self.assertTrue(self.ops.begin(candidate, 1))
        self.assertFalse(self.ops.still_pushable(candidate))
        self.ops.finish(1, True)
        self.assertFalse(self.ops.still_pushable(candidate))
        # After a cache reset the same branch is new.
        self.ops.release_all()
        self.assertEqual(len(self.ops._pushed_len), 0)


class TestStageDoesNotPushWhatTheDecodeWillNotRead(
    _StagePushOpsFixture, CustomTestCase
):
    """A registration the decode reads nothing of ends only at its native
    deadline, and the path stays host-locked until then."""

    def _two_node_session(self, *, recalled):
        longer = list(range(300, 308))
        insert_tokens(self.cache, self.allocator, longer[:4])
        # As a prefill chunk's checkpoint tracks the leaf of the moment.
        self.ops.note_decode_of(pushed_req(room=3, tokens=longer[:4]), recalled=False)
        insert_tokens(self.cache, self.allocator, longer)
        self.cache.evict(EvictParams(num_tokens=8))
        self.ops.note_decode_of(pushed_req(room=3, tokens=longer), recalled=recalled)
        return longer

    def _evict_the_older_sessions_and_the_end_of(self, longer):
        """Host eviction takes the two older sessions, then the last node of
        ``longer``: what is left of it is a host-backed leaf again."""
        self.cache.evict_host(20, FULL)
        self.assertEqual(host_hit(self.cache, longer), 4)

    def test_what_eviction_left_of_a_stored_branch_is_not_pushed(self):
        longer = self._two_node_session(recalled=False)
        for seq in (1, 2, 3):
            _, candidate = self._coldest()
            self.assertTrue(self.ops.begin(candidate, seq))
            self.ops.finish(seq, True)
        self.assertEqual(candidate.num_tokens, 8)
        self._evict_the_older_sessions_and_the_end_of(longer)
        self.assertEqual(self.ops.pick(), [])

    def test_what_eviction_left_of_a_recalled_branch_is_not_pushed(self):
        longer = self._two_node_session(recalled=True)
        self._evict_the_older_sessions_and_the_end_of(longer)
        self.assertEqual(self.ops.pick(), [])

    def test_what_eviction_left_of_an_unpushed_branch_is_pushed(self):
        longer = self._two_node_session(recalled=False)
        self._evict_the_older_sessions_and_the_end_of(longer)
        _, candidate = self._coldest()
        self.assertEqual(candidate.num_tokens, 4)

    def test_a_branch_waits_for_the_push_of_the_prefix_it_shares(self):
        """The decode declines a branch that meets a landing in flight."""
        for seq in (1, 2):
            _, candidate = self._coldest()
            self.assertTrue(self.ops.begin(candidate, seq))
            self.ops.finish(seq, True)
        shared = list(range(400, 404))
        first, second = shared + [1, 2, 3, 4], shared + [5, 6, 7, 8]
        for room, tokens in ((3, first), (4, second)):
            insert_tokens(self.cache, self.allocator, tokens)
            self.ops.note_decode_of(
                pushed_req(room=room, tokens=tokens), recalled=False
            )
        self.cache.evict(EvictParams(num_tokens=12))
        _, one = self._coldest()
        self.assertTrue(self.ops.begin(one, 3))
        # The other branch is host-backed and colder than nothing else, yet
        # the decode is still landing the prefix.
        self.assertEqual(self.ops.pick(), [])
        other = next(
            leaf
            for leaf in self.ops._routes
            if leaf is not one.leaf and leaf.parent is one.leaf.parent
        )
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        self.assertFalse(self.ops.has_room(stage_prefill_ops._Candidate(other, 8)))
        self.ops.finish(3, True)
        _, two = self._coldest()
        self.assertIs(two.leaf, other)
        # Once the decode holds the prefix, branches below it land together.
        self.assertTrue(self.ops.has_room(two))


class TestStagePushesAheadOfEviction(_StagePushOpsFixture, CustomTestCase):
    """Host eviction takes the coldest leaf next and a verdict comes a ring
    later. A stage proposes the leaves behind the coldest too, as many as
    pushes may begin, within the share of its host pool that pushes may keep
    locked."""

    def _leaves(self, picked):
        return [candidate.leaf for _, candidate in picked]

    def test_several_branches_are_proposed_coldest_first(self):
        a, b = root_node(self.cache, self.a[0]), root_node(self.cache, self.b[0])
        self.assertEqual(self.ops._max_pinned_tokens, 16)
        self.assertEqual(self._leaves(self.ops.pick(4)), [a, b])
        self.assertEqual(self._leaves(self.ops.pick(1)), [a])
        # Every stage names a branch by its content and length.
        (key_a, _), (key_b, _) = self.ops.pick(4)
        self.assertTrue(key_a.endswith(":8") and key_b.endswith(":8"))
        self.assertNotEqual(key_a, key_b)

    def test_pushes_in_flight_lock_a_bounded_share_of_the_host_pool(self):
        """With every host-backed session locked for a push, host eviction
        finds no victim and a write-back drops its subtree."""
        self.ops._max_pinned_tokens = 8
        ((_, first),) = self.ops.pick(4)
        self.assertTrue(self.ops.begin(first, 1))
        self.assertEqual(self.ops.pick(4), [])
        b = root_node(self.cache, self.b[0])
        other = type(first)(b, 8)
        self.assertFalse(self.ops.has_room(other))
        self.ops._max_pinned_tokens = 16
        self.assertTrue(self.ops.has_room(other))
        self.assertEqual(self._leaves(self.ops.pick(4)), [b])
        self.ops._max_pinned_tokens = 8
        self.ops.finish(1, True)
        self.assertEqual(self._leaves(self.ops.pick(4)), [b])

    def test_with_the_page_check_on_one_push_runs_at_a_time(self):
        """The check digests every pushed page at the begin, on every stage
        in turn: two pushes in the ring together reached the last stage after
        the decode had given up waiting for their parts (seen: 14 of 34)."""
        ((_, first),) = self.ops.pick(1)
        other = type(first)(root_node(self.cache, self.b[0]), 8)
        self.assertEqual(len(self.ops.pick(4)), 2)
        self.ops._byte_check = MagicMock()
        self.assertEqual(self._leaves(self.ops.pick(4)), [first.leaf])
        self.assertTrue(self.ops.begin(first, 1))
        self.assertFalse(self.ops.has_room(other))
        self.assertEqual(self.ops.pick(4), [])
        self.ops.finish(1, True)
        self.assertTrue(self.ops.has_room(other))
        self.assertEqual(self._leaves(self.ops.pick(4)), [other.leaf])

    def test_pushes_begin_while_a_share_of_the_pool_is_still_free(self):
        """Begun only once the pool is full, a push locks its path while
        eviction already needs room, and eviction takes the next session."""
        with patch.object(prefill_dram_victim_pusher, "_PUSH_FULL_FREE_TOKENS", 0):
            # Half of the 32-token pool is free.
            self.assertEqual(self.ops.pick(4), [])
            self.host.alloc(8)
            self.assertEqual(self.ops.pick(4), [])
            self.host.alloc(1)
            self.assertEqual(len(self.ops.pick(4)), 2)

    def test_one_push_may_run_whatever_its_size(self):
        self.ops._max_pinned_tokens = 0
        self.assertEqual(
            self._leaves(self.ops.pick(4)), [root_node(self.cache, self.a[0])]
        )

    def test_share_of_the_host_pool_is_configurable(self):
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        with (
            tpu_envs.SGLANG_PD_OFFLOAD_PUSH_PIN_FRACTION.override(0.25),
            patch.object(stage_prefill_ops, "stage_pool_layout", _layout),
        ):
            ops = stage_prefill_ops.StagePushOps(
                self.ops._ctx, stage=0, stages=1, serving=lambda: True
            )
        self.assertEqual(ops._max_pinned_tokens, 8)

    def test_content_is_hashed_once_per_branch_and_length(self):
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        with patch.object(
            stage_prefill_ops, "push_manifest", wraps=stage_prefill_ops.push_manifest
        ) as manifest:
            for _ in range(5):
                self.ops.pick(4)
        self.assertEqual(manifest.call_count, 2)

    def test_two_branches_under_one_unpushed_prefix_are_not_proposed_together(self):
        for seq in (1, 2):
            _, candidate = self._coldest()
            self.assertTrue(self.ops.begin(candidate, seq))
            self.ops.finish(seq, True)
        shared = list(range(400, 404))
        for room, tail in ((3, [1, 2, 3, 4]), (4, [5, 6, 7, 8])):
            insert_tokens(self.cache, self.allocator, shared + tail)
            self.ops.note_decode_of(
                pushed_req(room=room, tokens=shared + tail), recalled=False
            )
        self.cache.evict(EvictParams(num_tokens=12))
        self.assertEqual(len(self.ops.pick(4)), 1)


class TestStagePushesASharedPrefixByItself(_StagePushOpsFixture, CustomTestCase):
    """A hybrid sliding-window model resumes only where a window ends, and a
    pushed branch brings one window, at its end. Two requests that share a
    document and then differ could not resume from the other's branch: the
    decode held the document's pages without a window at its end (seen:
    "window_missing" on every second visit of a document). The prefix where
    branches part is pushed first, with its window."""

    def setUp(self):
        super().setUp()
        # The older sessions are stored and out of the way.
        for seq in (1, 2):
            _, candidate = self._coldest()
            self.assertTrue(self.ops.begin(candidate, seq))
            self.ops.finish(seq, True)
        self.shared = list(range(400, 404))
        self.visits = [self.shared + [1, 2, 3, 4], self.shared + [5, 6, 7, 8]]
        # As on a hybrid model; this tree has no window to bring.
        self.ops._push_forks = True

    def _visit(self, room, tokens):
        insert_tokens(self.cache, self.allocator, tokens)
        self.ops.note_decode_of(pushed_req(room=room, tokens=tokens), recalled=False)

    def _store(self, candidate, seq):
        self.assertTrue(self.ops.still_pushable(candidate))
        self.assertTrue(self.ops.begin(candidate, seq))
        self.ops.finish(seq, True)

    def test_prefix_goes_first_then_the_branches_together(self):
        for room, tokens in enumerate(self.visits, 3):
            self._visit(room, tokens)
        self.cache.evict(EvictParams(num_tokens=12))
        ((key, fork),) = self.ops.pick(4)
        self.assertEqual(fork.num_tokens, 4)
        self.assertEqual(len(fork.leaf.children), 2)
        self.assertTrue(key.endswith(":4"))
        self.assertTrue(self.ops.begin(fork, 3))
        sent = self.ops._ctx.channel.send_stage_push.call_args.kwargs
        self.assertEqual((sent["tokens"], len(sent["blocks"])), (self.shared, 4))
        self.assertEqual(sent["peers"], (1, {0: "tcp://d0"}))
        # The branches wait for the prefix they share.
        self.assertEqual(self.ops.pick(4), [])
        self.ops.finish(3, True)
        branches = self.ops.pick(4)
        self.assertEqual([c.num_tokens for _, c in branches], [8, 8])
        self.assertTrue(all(c.fork_peers is None for _, c in branches))

    def test_a_single_branch_is_pushed_whole(self):
        self._visit(3, self.visits[0])
        self.cache.evict(EvictParams(num_tokens=8))
        ((_, branch),) = self.ops.pick(4)
        self.assertEqual((branch.num_tokens, branch.fork_peers), (8, None))

    def test_a_prefix_the_decode_holds_is_not_pushed_again(self):
        self._visit(3, self.visits[0])
        self.cache.evict(EvictParams(num_tokens=8))
        self._store(self._coldest()[1], 3)
        self._visit(4, self.visits[1])
        self.cache.evict(EvictParams(num_tokens=8))
        ((_, branch),) = self.ops.pick(4)
        self.assertEqual((branch.num_tokens, branch.fork_peers), (8, None))

    def test_full_attention_model_pushes_no_prefix_by_itself(self):
        self.ops._push_forks = False
        for room, tokens in enumerate(self.visits, 3):
            self._visit(room, tokens)
        self.cache.evict(EvictParams(num_tokens=12))
        ((_, branch),) = self.ops.pick(4)
        self.assertEqual((branch.num_tokens, branch.fork_peers), (8, None))

    def test_fork_that_was_evicted_before_the_verdict_is_stale(self):
        for room, tokens in enumerate(self.visits, 3):
            self._visit(room, tokens)
        self.cache.evict(EvictParams(num_tokens=12))
        ((_, fork),) = self.ops.pick(4)
        self.assertTrue(self.ops.still_pushable(fork))
        self.cache.evict_host(28, FULL)
        self.assertEqual(host_hit(self.cache, self.visits[0]), 0)
        self.assertFalse(self.ops.still_pushable(fork))


class TestStagePushesTheWindowsInsideABranch(_StagePushOpsFixture, CustomTestCase):
    """A hybrid model resumes only where a window ends. The prefill keeps the
    window of every evicted node, so a push brings the windows that end
    inside its branch too, and a request that parts from the branch can
    resume at the last one it shares. This tree has no windows: the lookups
    of window pages are doubles."""

    def setUp(self):
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        super().setUp()
        self.module = stage_prefill_ops
        self.session = list(range(300, 312))
        for end in (4, 8, 12):
            insert_tokens(self.cache, self.allocator, self.session[:end])
        self.ops.note_decode_of(pushed_req(room=3, tokens=self.session), recalled=False)
        self.cache.evict(EvictParams(num_tokens=12))
        for seq in (1, 2):
            _, candidate = self._coldest()
            self.assertTrue(self.ops.begin(candidate, seq))
            self.ops.finish(seq, True)
        self.ops._window_checkpoints = True
        real = stage_prefill_ops.host_pages
        self.missing = set()

        def host_pages(cache, pool, node, *, component=FULL, tail_tokens=None):
            if component == FULL:
                return real(cache, pool, node)
            depth = len(radix_host_ops.path_tokens(cache, node))
            return None if depth in self.missing else [9000 + depth]

        for name, double in (
            ("host_pages", host_pages),
            ("window_host_pages", lambda *args, **kwargs: [7000]),
            ("_WINDOW_SPACING_TOKENS", 4),
        ):
            patcher = patch.object(stage_prefill_ops, name, double)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_push_brings_every_window_the_stage_holds(self):
        ((key, candidate),) = self.ops.pick(4)
        self.assertEqual(candidate.window_ends, (4, 8))
        self.assertIn(":w", key)
        self.assertTrue(self.ops.still_pushable(candidate))
        self.assertTrue(self.ops.begin(candidate, 3))
        sent = self.ops._ctx.channel.send_stage_push.call_args.kwargs
        self.assertEqual(sent["window_ends"], [4, 8, 12])
        self.assertEqual(sent["swa_blocks"], [9004, 9008, 7000])
        registered = [
            call.args[2]
            for call in self.ops._ctx.channel.register_host_read.call_args_list
            if call.kwargs.get("swa")
        ]
        self.assertEqual(registered[-1], [9004, 9008, 7000])

    def test_stages_agree_on_the_windows_through_the_key(self):
        ((with_both, _),) = self.ops.pick(4)
        self.missing.add(8)
        ((with_one, candidate),) = self.ops.pick(4)
        self.assertEqual(candidate.window_ends, (4,))
        self.assertNotEqual(with_both, with_one)

    def test_windows_that_changed_before_the_verdict_make_the_proposal_stale(self):
        ((_, candidate),) = self.ops.pick(4)
        self.missing.add(4)
        self.assertFalse(self.ops.still_pushable(candidate))

    def test_switched_off_the_push_brings_the_window_at_its_end(self):
        self.ops._window_checkpoints = False
        ((key, candidate),) = self.ops.pick(4)
        self.assertEqual(candidate.window_ends, ())
        self.assertNotIn(":w", key)
        self.assertTrue(self.ops.begin(candidate, 3))
        sent = self.ops._ctx.channel.send_stage_push.call_args.kwargs
        self.assertEqual((sent["window_ends"], sent["swa_blocks"]), ([], [7000]))

    def test_the_switch_is_read_at_start_and_needs_a_hybrid_model(self):
        self.assertFalse(
            self.module.StagePushOps.__init__.__defaults__ is None
            and tpu_envs.SGLANG_PD_OFFLOAD_WINDOW_CHECKPOINTS.get() is False
        )
        with patch.object(self.module, "stage_pool_layout", _layout):
            ops = self.module.StagePushOps(
                self.ops._ctx, stage=0, stages=1, serving=lambda: True
            )
        # A full-attention model has no window to bring.
        self.assertFalse(ops._window_checkpoints)
        self.assertFalse(ops._push_forks)


class TestTrace(CustomTestCase):
    """SGLANG_PD_OFFLOAD_TRACE: one line per event of a session's way to the
    decode and back, on stage zero and on the decode's rank zero."""

    SESSION = list(range(100, 116))
    LOGGER = offload_trace.logger.name

    def setUp(self):
        self.addCleanup(dram_offload_hooks._traced_prefills.clear)
        # A session is named by its first tokens: fewer than this one has.
        patcher = patch.object(offload_trace, "SID_TOKENS", 8)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _push_evict_and_recall(self):
        """The scenario of the pairing test above: a session is served,
        pushed, evicted from the prefill's host RAM, and recalled when it
        returns."""
        for owner, name, impl in dram_offload_hooks.trace_patch_targets():
            upstream = getattr(owner, name)
            patcher = patch.object(
                owner,
                name,
                lambda *args, _impl=impl, _upstream=upstream, **kwargs: _impl(
                    _upstream, *args, **kwargs
                ),
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        pair = _Pair(self)
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=16))
            stage.scheduler.waiting_queue.append("serving")
        pair.ring_step(LAG + 2)
        pair.decode_step()
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            stage.cache.evict_host(16, FULL)
        tokens = self.SESSION + [1, 2, 3, 4]
        reqs = pair.request(7, tokens)
        pair.decode.queue.queue.append(SimpleNamespace(req=reqs[0]))
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        return pair

    @staticmethod
    def _events(lines):
        events = []
        for line in lines:
            fields = dict(
                part.split("=", 1)
                for part in line.split(offload_trace.PREFIX)[1].split()
            )
            events.append(fields)
        return events

    def test_off_nothing_is_logged_and_the_recall_is_the_same(self):
        with self.assertNoLogs(self.LOGGER, "INFO"):
            pair = self._push_evict_and_recall()
        for stage in pair.stages:
            self.assertIsNone(stage.extension.push._tracer)
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            self.assertEqual(stage.extension.workers.recall.stats["pulled_pages"], 16)
        self.assertIsNone(pair.decode.extension.landing.tracer)
        self.assertEqual(dram_offload_hooks._traced_prefills, [])

    def test_on_a_session_is_followed_to_the_decode_and_back(self):
        with (
            tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True),
            self.assertLogs(self.LOGGER, "INFO") as logs,
        ):
            pair = self._push_evict_and_recall()
        # The trace changes nothing.
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            self.assertEqual(stage.extension.workers.recall.stats["pulled_pages"], 16)
        # Stage zero traces, stage one does not.
        self.assertIsNotNone(pair.stages[0].extension.push._tracer)
        self.assertIsNone(pair.stages[1].extension.push._tracer)
        events = self._events(logs.output)
        by_name = {}
        for event in events:
            by_name.setdefault(event["ev"], []).append(event)
        sid = offload_trace.sid(self.SESSION)
        first, returning = by_name["bootstrap"]
        self.assertEqual(
            (first["room"], first["sid"], first["prompt"], first["recalled"]),
            ("1", sid, "16", "0"),
        )
        (begun,) = by_name["push_begun"]
        self.assertEqual(
            (begun["sid"], begun["len"], begun["pages"]), (sid, "16", "16")
        )
        (done,) = by_name["push_done"]
        self.assertEqual((done["sid"], done["stored"]), (sid, "1"))
        # The decode's side of the push, under the same name.
        (landed,) = by_name["store_push"]
        self.assertEqual(
            (landed["sid"], landed["len"], landed["result"], landed["new_pages"]),
            (sid, "16", "stored", "16"),
        )
        # The prefill's host eviction of a session the decode holds.
        (evicted,) = by_name["host_evict"]
        self.assertEqual(
            (
                evicted["sid"],
                evicted["before"],
                evicted["after"],
                evicted["stored_len"],
            ),
            (sid, "16", "0", "16"),
        )
        # The return: offered by the decode, pulled by the prefill.
        (offer,) = by_name["store_offer"]
        self.assertEqual(
            (offer["room"], offer["sid"], offer["offered_pages"]), ("7", sid, "16")
        )
        self.assertEqual(by_name["recall_offer"][0]["pages"], "16")
        (evaluated,) = by_name["recall_eval"]
        self.assertEqual((evaluated["device"], evaluated["host"]), ("0", "0"))
        self.assertEqual(by_name["recall_decision"][0]["decision"], "pull")
        self.assertEqual(by_name["recall_done"][0]["pulled"], "1")
        self.assertEqual(
            (
                returning["room"],
                returning["sid"],
                returning["host"],
                returning["recalled"],
            ),
            ("7", sid, "16", "1"),
        )
        order = [e["ev"] for e in events]
        self.assertLess(order.index("push_done"), order.index("host_evict"))
        self.assertLess(order.index("host_evict"), order.index("recall_decision"))

    def test_admission_says_what_a_request_was_served_from(self):
        with tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True):
            pair = _Pair(self)
        stage = pair.stages[0]
        req = pushed_req(room=5, tokens=self.SESSION)
        req.cached_tokens_device, req.cached_tokens_host = 4, 8
        with self.assertLogs(self.LOGGER, "INFO") as logs:
            for _ in range(2):
                dram_offload_hooks._checkpoint(
                    lambda cache, req: None, stage.cache, req
                )
        (event,) = [e for e in self._events(logs.output) if e["ev"] == "admit"]
        self.assertEqual(
            (event["room"], event["prompt"], event["device"], event["host"]),
            ("5", "16", "4", "8"),
        )
        # Untraced stages and engines emit nothing.
        other = pushed_req(room=6, tokens=self.SESSION)
        with self.assertNoLogs(self.LOGGER, "INFO"):
            dram_offload_hooks._checkpoint(
                lambda cache, req: None, pair.stages[1].cache, other
            )

    def test_decode_says_why_it_offers_nothing(self):
        with tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True):
            pair = _Pair(self)
        source = pair.decode.extension.source
        with self.assertLogs(self.LOGGER, "INFO") as logs:
            source.offer_stage_prefix(room=3, tokens=self.SESSION, scope=(None, None))
        (event,) = self._events(logs.output)
        self.assertEqual(
            (event["ev"], event["room"], event["offered_pages"], event["reason"]),
            ("store_offer", "3", "0", "no_store"),
        )

    def test_only_rank_zero_traces(self):
        manager = SimpleNamespace(pp_rank=0, attn_tp_rank=0)
        self.assertIsNone(dram_offload_hooks._tracer_for(manager))
        with tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True):
            self.assertIsNotNone(dram_offload_hooks._tracer_for(manager))
            for name in ("pp_rank", "attn_tp_rank"):
                other = SimpleNamespace(**{"pp_rank": 0, "attn_tp_rank": 0, name: 1})
                self.assertIsNone(dram_offload_hooks._tracer_for(other))


if __name__ == "__main__":
    unittest.main()
