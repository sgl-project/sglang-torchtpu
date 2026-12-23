"""A pipeline-parallel prefill against a tensor-parallel decode, both ends of
the offload wired as the engines wire them (dram_offload_hooks.py): real radix
caches on every prefill stage, real workers, real raiden channels, and the
hooks the pipeline loop calls. The test moves the messages, runs the loop the
way scheduler_pp_mixin does, and completes the native transfers, which are
doubles."""

import threading
import time
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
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
from sglang_tpu.disaggregation.decode_dram_offload import (
    stage_prefill_workers as dram_offload_workers,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import RankLockstep
from sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store import (
    StagePoolLayout,
    hosting_rank,
)
from sglang_tpu.disaggregation.raiden.common import _tcp_endpoint
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.stage_votes import LaggedVoteStores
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
    # A pool with ``page`` (tensors of a page, its bytes) describes its own.
    tensors, page_bytes = getattr(
        host_pool, "page", ((("bfloat16", (1, 2, 64)),), 1024)
    )
    return StagePoolLayout(stage, stages, tensors, page_bytes, window)


class _Sidecar:
    """A host pool of which only the transfers matter: a draft sidecar's, or
    the decode's own."""

    def __init__(self, page=None):
        self.transfer = FakeHostTransfer()
        if page is not None:
            self.page = page


class _Hub:
    """Where the decode's rank threads meet: collective ``n`` of every rank
    sees what all ranks passed to their collective ``n``."""

    def __init__(self, ranks):
        self._barrier = threading.Barrier(ranks, timeout=20)
        self._values = [None] * ranks

    def exchange(self, rank, value):
        self._values[rank] = value
        self._barrier.wait()
        values = list(self._values)
        self._barrier.wait()
        return values


class _HubLockstep(RankLockstep):
    """RankLockstep with the hub as its group: the collectives are the real
    class's, reduced over the rank threads."""

    def __init__(self, hub, rank):
        super().__init__(None)
        self._hub, self._rank = hub, rank

    def reduce(self, rows, op):
        if not rows:
            return []
        pick = min if op == torch.distributed.ReduceOp.MIN else max
        tables = self._hub.exchange(self._rank, [list(row) for row in rows])
        return [[pick(column) for column in zip(*row)] for row in zip(*tables)]

    def common_to_all_ranks(self, keys):
        rows = self._hub.exchange(self._rank, sorted(keys)[:8])
        return sorted(set(rows[0]).intersection(*map(set, rows)))


class _Stage:
    """One stage of the prefill: its cache, manager, bootstrap queue and the
    scheduler surface the hooks read."""

    def __init__(self, index, cache_and_allocator=None, page_size=1, stages=STAGES):
        self.cache, self.allocator = cache_and_allocator or full_cache(
            kv_size=64, host_capacity=32
        )
        # For a per-stage draft_sidecar_host_pools (_Pair, ``drafts``).
        self.cache.stage_index = index
        self.mgr = prefill_manager()
        self.mgr.pp_rank, self.mgr.pp_size = index, stages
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
        self.draft_swa = self.extension.push._draft_swa_pool
        self.delivered = 0

    @property
    def endpoint(self):
        return _tcp_endpoint(ip=self.mgr.local_ip, port=self.mgr.rank_port)


class _Pair:
    """``stages`` prefill stages against a decode of ``ranks`` tensor-parallel
    ranks. ``drafts``: stage index -> that stage's (draft KV sidecar, draft
    window sidecar) host pools, None for each it does not have."""

    def __init__(
        self,
        test,
        make_cache=None,
        page_size=1,
        draft=False,
        *,
        stages=STAGES,
        ranks=1,
        drafts=None,
    ):
        if drafts is not None:
            pools = {}
            patcher = patch.object(
                dram_offload_hooks,
                "draft_sidecar_host_pools",
                lambda cache: pools.setdefault(
                    cache.stage_index, drafts(cache.stage_index)
                ),
            )
            patcher.start()
            test.addCleanup(patcher.stop)
        if draft:
            # Every stage runs draft layers: a sidecar pool that follows the
            # full-attention pool's page ids.
            patcher = patch.object(
                dram_offload_hooks,
                "draft_sidecar_host_pools",
                lambda cache: (_Sidecar(), None),
            )
            patcher.start()
            test.addCleanup(patcher.stop)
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

        self._votes = LaggedVoteStores(stages, LAG)
        patcher = patch.object(
            dram_offload_hooks,
            "_stage_votes",
            lambda manager: self._votes.store(manager.pp_rank),
        )
        patcher.start()
        test.addCleanup(patcher.stop)
        self.stages = [
            _Stage(index, make_cache() if make_cache else None, page_size, stages)
            for index in range(stages)
        ]
        # The ranks' queues hold the same requests.
        queue = SimpleNamespace(queue=[], _deferred_releases=[])
        hub = _Hub(ranks)
        self.decodes = [
            self._decode_rank(rank, ranks, hub, queue, page_size)
            for rank in range(ranks)
        ]
        self.decode = self.decodes[0]
        self.popped = []

    @staticmethod
    def _decode_rank(rank, ranks, hub, queue, page_size):
        decode = SimpleNamespace(mgr=decode_manager(), delivered=0, queue=queue)
        mgr = decode.mgr
        mgr.attn_tp_rank, mgr.attn_tp_size = rank, ranks
        mgr.rank_port = DECODE_PORT + rank
        decode.endpoint = _tcp_endpoint(ip=mgr.local_ip, port=mgr.rank_port)
        own_pool = _Sidecar()
        own_pool.transfer = SimpleNamespace(
            num_host_pages=64, _device_tensors=[[SimpleNamespace(device="cpu")]]
        )
        # The decode's own host cache keeps no windows: asked for one, it raises.
        own_cache = SimpleNamespace(
            supports_swa=lambda: False,
            cache_controller=SimpleNamespace(
                mem_pool_host=SimpleNamespace(
                    anchor_entry=SimpleNamespace(host_pool=own_pool)
                )
            ),
        )
        patches = [
            patch.object(
                dram_offload_hooks, "swa_host_pool", side_effect=KeyError("swa")
            )
        ]
        if ranks > 1:
            patches.append(
                patch.object(
                    RankLockstep,
                    "of",
                    classmethod(lambda cls, scheduler: _HubLockstep(hub, rank)),
                )
            )
        for patcher in patches:
            patcher.start()
        try:
            decode.extension = dram_offload_hooks.attach_dram_offload_extension(
                cache=own_cache,
                channel=mgr.dram_offload_channel,
                scheduler=SimpleNamespace(
                    attn_tp_cpu_group=None,
                    token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
                ),
                decode_queue=queue,
            )
        finally:
            for patcher in patches:
                patcher.stop()
        return decode

    def each_rank(self, call):
        """Run ``call(decode rank)`` on every rank at once, as the ranks of a
        tensor-parallel decode take a scheduler step."""
        if len(self.decodes) == 1:
            return call(self.decode)
        errors = []

        def run(decode):
            try:
                call(decode)
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append((decode.mgr.attn_tp_rank, exc))

        threads = [threading.Thread(target=run, args=(d,)) for d in self.decodes]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise AssertionError(f"rank {errors[0][0]} failed: {errors[0][1]!r}")

    # ----- transport -------------------------------------------------------------

    def deliver(self):
        """Hand every message sent since the last call to its endpoint."""
        ends = {stage.endpoint: stage for stage in self.stages}
        ends.update({decode.endpoint: decode for decode in self.decodes})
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
        for decode in self.decodes:
            mgr = decode.mgr
            consumer = dict(
                attn_tp_size=mgr.attn_tp_size,
                attn_tp_rank=mgr.attn_tp_rank,
                **mgr.dram_offload_channel.pipeline_consumer_fields(room),
            )
            for stage in self.stages:
                stage.channel.on_pipeline_request(room, decode.endpoint, consumer)

    # ----- the loops -------------------------------------------------------------

    def ring_step(self, n=1, ready=()):
        """Iterations of the prefill pipeline. ``ready``: request ids whose
        transfer state would let them leave bootstrap; stage zero decides which
        do from every stage, and all stages move them in that iteration."""
        for _ in range(n):
            leaving = [
                req.rid
                for req in self.stages[0].queue.queue
                if req.rid in ready
                and all(self._open(stage, req) for stage in self.stages)
            ]
            for stage in self.stages:
                self._move(stage, leaving)
            consensus = None
            for stage in self.stages:
                # Stage zero decides, the others receive.
                consensus = dram_offload_hooks._get_prefill_transferred_ids(
                    lambda scheduler, got=consensus: {} if got is None else got,
                    stage.scheduler,
                )
            self._votes.step()
            self.deliver()

    @staticmethod
    def _open(stage, req):
        with stage.channel._lock:
            return not stage.channel.prefix_pull_open_locked(req.bootstrap_room)

    def _move(self, stage, rids):
        """PrefillBootstrapQueue.move_bootstrapped, by stage zero's polls."""

        def move(queue):
            moved = [r for r in queue.queue if r.rid in rids]
            queue.queue[:] = [r for r in queue.queue if r.rid not in rids]
            return moved

        moved = dram_offload_hooks._move_bootstrapped(move, stage.queue)
        if moved:
            self.popped.append((stage.mgr.pp_rank, [r.rid for r in moved]))

    def decode_step(self, rounds=1):
        def step(decode):
            for _ in range(rounds * decode_stage_branches._CADENCE):
                decode.extension.source.settle_offers()
                decode.extension.landing.advance()

        self.each_rank(step)
        self.deliver()

    def decode_offers(self, room, tokens, scope=(None, None)):
        """Every decode rank matches the room's prompt in its index."""
        self.each_rank(
            lambda decode: decode.extension.source.offer_stage_prefix(
                room=room, tokens=tokens, scope=scope
            )
        )

    def decode_pool(self, stage, *, swa=False, draft=False):
        """The pool of a prefill stage, on the decode rank that hosts it."""
        rank = hosting_rank(stage, len(self.decodes))
        pools = self.decodes[rank].extension.landing._pools
        return pools.transfer(stage, swa=swa, draft=draft)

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
            for sidecar in (stage.draft, stage.draft_swa):
                if sidecar is not None:
                    sidecar.transfer.complete(status)

    def decode_transfers(self, status):
        for decode in self.decodes:
            for transfer in decode.extension.landing._pools._pools.values():
                transfer.complete(status)

    def holds(self):
        check = dram_offload_hooks._holds_host_pages_outside_tree
        return (
            [check(s.extension) for s in self.stages],
            any(check(decode.extension) for decode in self.decodes),
        )


class TestPipelinePrefillAgainstTensorParallelDecode(CustomTestCase):
    SESSION = list(range(100, 116))

    def _serve_and_push(self, pair):
        """The prefill serves the session to the decode, holds it in host
        RAM, and pushes it under host pressure."""
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(1, ready={"rid-1"})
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
        pair.ring_step(1, ready={"rid-1"})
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
        pair.ring_step(1, ready={"rid-1"})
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
        pair.ring_step(1, ready={"rid-1"})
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

        # The decode's pin goes once the request left its queues. (In host
        # pools this small the branch is at once the next to leave again:
        # the test below follows the stages' side.)
        self.assertTrue(pair.holds()[1])
        pair.decode.queue.queue.clear()
        pair.decode_step()
        self.assertFalse(pair.holds()[1])

    def test_a_recalled_branch_is_pushed_again_before_it_leaves(self):
        """The whole way round. The decode drops first what a request took
        back, so the prefill pushes the branch again once it is cold; the
        decode still has every page, reads none, and holds the only copy
        that is kept again."""
        pair = _Pair(self)
        self._stored_then_returning(pair)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        landing = pair.decode.extension.landing
        self.assertEqual(landing.store.stats["handed_back"], 1)
        (leaf,) = landing.store._leaves
        self.assertLess(leaf.stamp, 0)
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
        reads = [len(pair.decode_pool(i).reads) for i in range(len(pair.stages))]
        # The request left the stages: its branch is what host eviction takes
        # next. Proposed at the length it was pushed at before, it is a new
        # proposal, begun on every stage.
        pair.ring_step(LAG + 3)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [2, 2]
        )
        pair.decode_step()
        self.assertEqual(landing.stats["held"], 1)
        self.assertEqual(
            [len(pair.decode_pool(i).reads) for i in range(len(pair.stages))], reads
        )
        self.assertGreater(leaf.stamp, 0)
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 2)
        self.assertEqual(pair.holds(), ([False, False], False))
        # Stored, it is not proposed a third time.
        pair.ring_step(LAG + 3)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [2, 2]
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
        pair.ring_step(1, ready={"rid-1"})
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
        # No vote: every stage drops the covered offer in the room's first
        # slot, and the request leaves bootstrap in the next
        # (test_decode_dram_offload_stage_covered_offer.py).
        pair.ring_step(2, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(stage.host.transfer.reads, {})
            stats = stage.extension.workers.recall.stats
            self.assertEqual((stats["offers"], stats["held"]), (0, 0))
            self.assertEqual(stage.extension.recall.stats["filtered_offers"], 1)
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
        pair.ring_step(1, ready={"rid-1"})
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

    def test_a_sibling_prompt_resumes_where_the_turn_before_ended(self):
        """A conversation of two turns, the second two pages longer than the
        first, in every stage's host RAM as the engine leaves it: a node
        that ends where the first turn ended, with that turn's window, and
        the second turn's two pages below it. The branch is pushed, the
        prefill drops it, and a prompt comes that shares all but its last
        page: the next turn of the conversation, or a sibling call from the
        same context. It resumes where the first turn ended, from that
        turn's window (seen live with the window at the end alone: nothing
        offered, the whole prompt computed again)."""
        page, window = HYBRID_PAGE, 4 * HYBRID_PAGE
        # A store of more than the one window the fixture's decode pool buys.
        with tpu_envs.SGLANG_PD_OFFLOAD_STAGE_STORE_GB.override(1 / 1024):
            pair = _Pair(self, lambda: hybrid_cache(window=window), page_size=page)
        session = list(range(14 * page))
        for stage in pair.stages:
            for pages in (12, 14):
                radix_host_ops.insert_host_prefix(
                    stage.cache,
                    RadixKey(array("q", session[: pages * page])),
                    stage.host.alloc(pages * page),
                    page,
                    swa_indices=stage.swa_host.alloc(window),
                )
            stage.scheduler.waiting_queue.append("serving")
        # The window pages a stage holds, by the page of the branch: of the
        # first turn's window (pages 8 to 11), of the second's (10 to 13).
        leaf = pair.stages[0].cache.tree_core.node_by_id(
            pair.stages[0]
            .cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", session))))
            .best_match_node
        )
        swa = ComponentType.SWA
        held = {}
        for end, node in ((14, leaf), (12, leaf.parent)):
            pages = radix_host_ops.host_pages(
                pair.stages[0].cache,
                pair.stages[0].swa_host,
                node,
                component=swa,
                tail_tokens=window,
            )
            self.assertEqual(len(pages), 4)
            for at, host_page in zip(range(end - 4, end), pages):
                self.assertEqual(held.setdefault(at, host_page), host_page)
        self.assertEqual(sorted(held), [8, 9, 10, 11, 12, 13])

        pair.request(1, session)
        pair.decode_asks_for(1)
        pair.ring_step(2 * LAG + 4, ready={"rid-1"})
        pair.decode_step()
        landing = pair.decode.extension.landing
        for index, stage in enumerate(pair.stages):
            # One registration of the six window pages, each once.
            (pushed,) = [
                ids
                for name, (_, ids) in stage.swa_host.transfer.registrations.items()
                if name.startswith("victim:")
            ]
            self.assertEqual(pushed, [held[at] for at in range(8, 14)])
            (full,) = landing._pools.transfer(index).reads.values()
            (swa_read,) = landing._pools.transfer(index, swa=True).reads.values()
            self.assertEqual(full["local_block_ids"], list(range(14)))
            self.assertEqual(
                swa_read["remote_block_ids"], [held[at] for at in range(8, 14)]
            )
            # Pages 8 to 13 of the branch, at the store's window ids.
            self.assertEqual(swa_read["local_block_ids"], [4, 5, 0, 1, 2, 3])
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        store = landing.store
        self.assertEqual(store.used_pages, 14)
        self.assertEqual(store._windows.count - store._windows.free(), 6)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(len(session), FULL)
            self.assertEqual((stage.host.used, stage.swa_host.used), (0, 0))

        # The sibling: thirteen pages of the conversation, then its own.
        tokens = session[: 13 * page] + list(range(5000, 5000 + 2 * page))
        self.assertEqual(
            store.explain((None, None), tokens),
            dict(stored_pages=13, landing_pages=0, resumable_pages=12),
        )
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        self.assertEqual(store.stats["resumed_at_spare"], 1)
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for index, stage in enumerate(pair.stages):
            # The decode offers the first twelve pages and the window pages
            # of pages 8 to 11, and the stage reads exactly those.
            registered = landing._pools.transfer(index, swa=True).registrations
            self.assertEqual([r[1] for r in registered.values()], [[4, 5, 0, 1]])
            registered = landing._pools.transfer(index).registrations
            self.assertEqual([r[1] for r in registered.values()], [list(range(12))])
            reads = stage.swa_host.transfer.reads
            self.assertEqual(reads["7#pxs"]["remote_block_ids"], [4, 5, 0, 1])
            self.assertEqual(
                stage.host.transfer.reads["7#px"]["remote_block_ids"], list(range(12))
            )
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(
                (stage.host.used, stage.swa_host.used), (12 * page, window)
            )
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 1)
            self.assertEqual(host_hit(stage.cache, tokens), 12 * page)
        self.assertIn((1, ["rid-7"]), pair.popped)


class TestHybridModelWithAWindowedDraftBehindEightRanks(CustomTestCase):
    """Muse Spark's shape: a hybrid model on eight stages, a tensor-parallel
    decode of eight ranks that host one stage each, and a windowed draft
    whose KV is a window sidecar on the last stage only. The decode builds
    its pools from the stages' announcement, which brings no page, and every
    later push must fit them (seen live: every push declined for the sidecar
    the announcement had not named)."""

    STAGES = RANKS = 8
    LAST = STAGES - 1
    PAGE, WINDOW = HYBRID_PAGE, 2 * HYBRID_PAGE
    # A draft page is not a target page: its own tensors, its own bytes.
    DRAFT_PAGE = ((("bfloat16", (1, 1, 32)),), 512)
    SESSION = list(range(4 * HYBRID_PAGE))

    def _pair(self, drafts=None):
        def muse(index):
            sidecar = _Sidecar(self.DRAFT_PAGE) if index == self.LAST else None
            return (None, sidecar)

        return _Pair(
            self,
            lambda: hybrid_cache(window=self.WINDOW),
            page_size=self.PAGE,
            stages=self.STAGES,
            ranks=self.RANKS,
            drafts=drafts or muse,
        )

    def _announce(self, pair):
        """The first request: every stage holds the session in host RAM and
        tells the decode its layouts as the request leaves bootstrap."""
        for stage in pair.stages:
            radix_host_ops.insert_host_prefix(
                stage.cache,
                RadixKey(array("q", self.SESSION)),
                stage.host.alloc(len(self.SESSION)),
                self.PAGE,
                swa_indices=stage.swa_host.alloc(self.WINDOW),
            )
            stage.scheduler.waiting_queue.append("serving")
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(1, ready={"rid-1"})
        pair.decode_step()

    def _push(self, pair):
        pair.ring_step(2 * LAG + 4, ready={"rid-1"})
        pair.decode_step()

    def _store(self, pair):
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)

    def test_the_announcement_names_every_pool_a_stage_will_bring(self):
        pair = self._pair()
        self._announce(pair)
        for rank, decode in enumerate(pair.decodes):
            landing = decode.extension.landing
            self.assertEqual(landing.stats["announced"], 1)
            self.assertEqual(
                sorted(landing._pools._pools),
                [(rank, False, False), (rank, True, False)]
                + [(rank, True, True)] * (rank == self.LAST),
            )
            # Before any push.
            self.assertEqual(landing.stats["granted"], 0)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages],
            [0] * self.STAGES,
        )

    def test_a_branch_is_stored_and_recalled_with_the_draft_window(self):
        pair = self._pair()
        self._announce(pair)
        self._push(pair)
        for decode in pair.decodes:
            stats = decode.extension.landing.stats
            self.assertEqual((stats["layout"], stats["granted"]), (0, 1))
        for index in range(self.STAGES):
            (full,) = pair.decode_pool(index).reads.values()
            (swa,) = pair.decode_pool(index, swa=True).reads.values()
            self.assertEqual(
                (full["local_block_ids"], swa["local_block_ids"]),
                ([0, 1, 2, 3], [0, 1]),
            )
        # The draft's window follows the target's: same source ids, same
        # UUID, same ids in the decode's sidecar pool.
        last = pair.stages[self.LAST]
        (window,) = last.swa_host.transfer.registrations.values()
        ((name, sidecar),) = last.draft_swa.transfer.registrations.items()
        self.assertTrue(name.endswith(":draft"))
        self.assertEqual(sidecar, window)
        (swa,) = pair.decode_pool(self.LAST, swa=True).reads.values()
        (draft,) = pair.decode_pool(self.LAST, swa=True, draft=True).reads.values()
        self.assertEqual(draft["remote_block_ids"], window[1])
        self.assertEqual(draft["local_block_ids"], swa["local_block_ids"])
        self.assertEqual(draft["uuid"], swa["uuid"])

        self._store(pair)
        for decode in pair.decodes:
            store = decode.extension.landing.store
            self.assertEqual((store.used_pages, store.used_windows), (4, 1))
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(len(self.SESSION), FULL)
            self.assertEqual((stage.host.used, stage.swa_host.used), (0, 0))
        self.assertEqual(pair.holds(), ([False] * self.STAGES, False))

        # The session returns one page longer: every rank offers the same
        # pages, every stage pulls its share from the rank that hosts it.
        tokens = self.SESSION + list(range(1000, 1000 + self.PAGE))
        reqs = pair.request(7, tokens)
        pair.decode.queue.queue.append(SimpleNamespace(req=reqs[0]))
        pair.decode_offers(7, tokens[: len(self.SESSION)])
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertNotIn((0, ["rid-7"]), pair.popped)
        for index, stage in enumerate(pair.stages):
            self.assertEqual(
                sorted(stage.extension.recall._pulls[7].read_ids),
                sorted(["7#px", "7#pxs"] + ["7#pxd"] * (index == self.LAST)),
            )
            for swa, pages in ((False, [0, 1, 2, 3]), (True, [0, 1])):
                registered = pair.decode_pool(index, swa=swa).registrations
                self.assertEqual([r[1] for r in registered.values()], [pages])
        registered = pair.decode_pool(self.LAST, swa=True, draft=True).registrations
        self.assertEqual([r[1] for r in registered.values()], [[0, 1]])
        (swa,) = last.swa_host.transfer.reads.values()
        (draft,) = last.draft_swa.transfer.reads.values()
        for field in ("local_block_ids", "remote_block_ids", "uuid"):
            self.assertEqual(draft[field], swa[field])

        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for index, stage in enumerate(pair.stages):
            self.assertEqual(
                (stage.host.used, stage.swa_host.used),
                (len(self.SESSION), self.WINDOW),
            )
            stats = stage.extension.workers.recall.stats
            self.assertEqual((stats["pulls"], stats["failed"]), (1, 0))
            self.assertEqual(host_hit(stage.cache, self.SESSION), len(self.SESSION))
            self.assertIn((index, ["rid-7"]), pair.popped)
        # The decode's pin goes once the request left its queues.
        pair.decode.queue.queue.clear()
        pair.decode_step()
        self.assertFalse(pair.holds()[1])
        # The stages push the branch again (the pool is small enough for it to
        # be the next to leave); the decode has it and reads nothing.
        pair.ring_step(LAG + 2)
        landing = pair.decode.extension.landing
        self.assertEqual(landing.stats["held"], 1)
        self.assertEqual(pair.holds(), ([False] * self.STAGES, False))

    def test_every_draft_sidecar_a_stage_may_have_fits_its_announcement(self):
        """Whatever sidecars the stages have: a draft's own KV, its window,
        both, on one stage or on all."""
        both = lambda index: (_Sidecar(self.DRAFT_PAGE), _Sidecar(self.DRAFT_PAGE))
        only_kv = lambda index: (
            (_Sidecar(self.DRAFT_PAGE) if index % 2 else None),
            None,
        )
        for drafts in (both, only_kv):
            pair = self._pair(drafts)
            self._announce(pair)
            self._push(pair)
            self._store(pair)
            for decode in pair.decodes:
                landing = decode.extension.landing
                self.assertEqual(landing.stats["layout"], 0)
                self.assertEqual(landing.store.used_pages, 4)
            for stage in pair.stages:
                self.assertEqual(stage.extension.workers.push.stats["stored"], 1)


class TestWhereABranchCanBeLost(CustomTestCase):
    """The faults of the first live runs: branches pushed at lengths of no use,
    paths kept locked by a finished push, branches lost for good after one
    decline, and requests waiting for recalls slower than computing. The
    counters say at which step a branch was lost."""

    PAGE = HYBRID_PAGE
    WINDOW = 2 * HYBRID_PAGE

    def _pair(self):
        return _Pair(
            self, lambda: hybrid_cache(window=self.WINDOW), page_size=self.PAGE
        )

    def _insert(self, stage, tokens):
        """``tokens`` in host RAM with the window at their end, as a chunk's
        checkpoint leaves them; returns the node."""
        node, _ = radix_host_ops.insert_host_prefix(
            stage.cache,
            RadixKey(array("q", tokens)),
            stage.host.alloc(len(tokens)),
            self.PAGE,
            swa_indices=stage.swa_host.alloc(self.WINDOW),
        )
        return stage.cache.tree_core.node_by_id(node)

    def _finish_push(self, pair):
        pair.decode_step()
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)

    def _pushed(self, stage):
        return stage.extension.workers.push.stats

    def test_a_branch_is_pushed_at_its_final_length_not_while_it_grows(self):
        page = self.PAGE
        pair = self._pair()
        session = list(range(6 * page))
        locks = []
        for stage in pair.stages:
            node = self._insert(stage, session[: 2 * page])
            stage.scheduler.waiting_queue.append("serving")
            # The request that computes the prompt holds its path.
            locks.append(stage.cache.inc_lock_ref(node.id).to_dec_params())
        reqs = pair.request(1, session)
        pair.decode_asks_for(1)
        pair.ring_step(2 * LAG + 4, ready={"rid-1"})
        for stage in pair.stages:
            self.assertEqual(self._pushed(stage)["started"], 0)
            self.assertGreater(stage.extension.push.stats["skipped_in_use"], 0)
        # Its last chunk; then the request is released.
        for stage, lock, req in zip(pair.stages, locks, reqs):
            first = radix_host_ops.leaf_of(
                stage.cache,
                stage.cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", session[: 2 * page])))
                ).best_match_node,
            )
            self._insert(stage, session)
            stage.extension.push.track_host_leaf(req)
            stage.cache.dec_lock_ref(first.id, lock)
        pair.ring_step(LAG + 2)
        self._finish_push(pair)
        for stage in pair.stages:
            self.assertEqual(self._pushed(stage)["started"], 1)
            self.assertEqual(self._pushed(stage)["stored"], 1)
        store = pair.decode.extension.landing.store
        self.assertEqual(store.match((None, None), session).num_pages, 6)

    def test_a_branch_without_its_last_window_is_pushed_at_its_resume_point(self):
        """The window at the end left host RAM. The deepest length that still
        has one is worth a push: nothing of the branch was pushed before."""
        page = self.PAGE
        pair = self._pair()
        session = list(range(6 * page))
        leaves = []
        for stage in pair.stages:
            self._insert(stage, session[: 4 * page])
            leaf = self._insert(stage, session)
            data = leaf.component_data[ComponentType.SWA]
            stage.cache.components[ComponentType.SWA].free_host_values(
                [data.host_value]
            )
            data.host_value = None
            stage.scheduler.waiting_queue.append("serving")
            leaves.append(leaf)
        reqs = pair.request(1, session)
        pair.decode_asks_for(1)
        pair.ring_step(1, ready={"rid-1"})
        for stage, req, leaf in zip(pair.stages, reqs, leaves):
            # Its last chunk's checkpoint.
            req.last_node = leaf.id
            stage.extension.push.track_host_leaf(req)
        pair.ring_step(2 * LAG + 4)
        self._finish_push(pair)
        for stage in pair.stages:
            self.assertEqual(self._pushed(stage)["stored"], 1)
        store = pair.decode.extension.landing.store
        self.assertEqual(store.match((None, None), session).num_pages, 4)


class TestAPushedBranchIsNotLost(CustomTestCase):
    SESSION = list(range(100, 116))

    _serve_and_push = TestPipelinePrefillAgainstTensorParallelDecode._serve_and_push
    _stored_then_returning = (
        TestPipelinePrefillAgainstTensorParallelDecode._stored_then_returning
    )

    def test_an_answered_push_ends_with_the_answer(self):
        """The decode reads only the pages it lacks. A registration it had no
        use for settles at the native deadline, minutes later: until then the
        path stayed locked and the push took one of the four slots."""
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.decode_step()
        pair.ring_step(LAG + 2)  # no stage's native read ever reports
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            self.assertEqual(len(stage.host.transfer.withdrawn), 1)
            self.assertEqual(stage.cache.evict_host(16, FULL), 16)
        self.assertEqual(pair.holds(), ([False, False], False))

    def test_the_only_copy_stays_until_the_decode_holds_it(self):
        pair = _Pair(self)
        self._serve_and_push(pair)
        for stage in pair.stages:
            self.assertEqual(stage.cache.evict_host(16, FULL), 0)
        pair.decode_transfers("failed")
        pair.decode_step()
        pair.ring_step(LAG)
        for stage in pair.stages:
            # Declined: this engine still has the branch.
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)

    def test_a_declined_branch_is_pushed_again(self):
        """Once declined it was never proposed again at that length, and was
        lost at its eviction although the decode had room by then."""
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("failed")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for _ in range(dram_offload_workers._FORGET_AFTER + 2 * LAG):
            pair.ring_step()
        pair.decode_step()
        pair.decode_transfers("received")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            stats = stage.extension.workers.push.stats
            self.assertEqual((stats["declined"], stats["stored"]), (1, 1))
            self.assertEqual(stage.extension.push.stats["retried"], 1)

    def test_every_step_from_push_to_use_is_counted(self):
        pair = _Pair(self)
        with patch.object(
            UnifiedTreeCore,
            "_evict_host_leaf",
            lambda core, node, *a, _up=UnifiedTreeCore._evict_host_leaf, **k: (
                dram_offload_hooks._evict_host_leaf(_up, core, node, *a, **k)
            ),
        ):
            self._stored_then_returning(pair)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        reqs = [stage.queue.queue[0] for stage in pair.stages]
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage, req in zip(pair.stages, reqs):
            push, recall = stage.extension.push.stats, stage.extension.recall.stats
            self.assertEqual(push["stored_tokens"], 16)
            self.assertEqual(push["evicted_stored_tokens"], 16)
            self.assertEqual(push["evicted_unstored_tokens"], 0)
            req.cached_tokens_device, req.cached_tokens_host = 0, 12
            stage.extension.recall.note_admitted(req)
            self.assertEqual((recall["used_tokens"], recall["unused_tokens"]), (12, 4))
            self.assertGreater(recall["landed_max_ms"], 0)
        store = pair.decode.extension.landing.store
        self.assertEqual(store.stats["matched"], 1)
        store.match((None, None), [7] * 16)
        self.assertEqual(store.stats["miss_not_stored"], 1)

    def test_a_request_does_not_wait_longer_than_computing_takes(self):
        pair = _Pair(self)
        for stage in pair.stages:
            stage.scheduler.scheduler_extension = SimpleNamespace(
                chunk_cost=SimpleNamespace(
                    prefill_ms=lambda prefix, tokens, stages: 200
                )
            )
        self._stored_then_returning(pair)
        free = [stage.host.available_size() for stage in pair.stages]
        pair.ring_step(2 * LAG + 4)
        self.assertTrue(all(s.extension.recall._pulls for s in pair.stages))
        time.sleep(0.25)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        # Computing by now; the landing is still reserved.
        self.assertIn((0, ["rid-7"]), pair.popped)
        self.assertEqual(pair.holds()[0], [True, True])
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4)
        for stage, was_free in zip(pair.stages, free):
            self.assertEqual(stage.host.available_size(), was_free)
            self.assertEqual(stage.extension.workers.recall.stats["late"], 1)
        self.assertEqual(pair.holds()[0], [False, False])

    def test_a_long_branch_does_not_hold_the_launch_loop(self):
        """Pushing 400K tokens: proposing, beginning and sending together stay
        far below one step of the pipeline (about 180 ms)."""
        from sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store import (
            StageLayoutStore,
            pack_tokens,
            unpack_tokens,
        )

        tokens = list(range(400_000))
        started = time.perf_counter()
        packed = pack_tokens(tokens)
        for _ in range(8):
            bytes(bytearray(packed))
        self.assertLess(time.perf_counter() - started, 0.09)
        store = StageLayoutStore(page_size=256, pages=4096)
        branch = unpack_tokens(packed)
        started = time.perf_counter()
        store.holds((None, None), branch)
        self.assertIsNotNone(store.reserve((None, None), branch[: 1562 * 256]))
        self.assertLess(time.perf_counter() - started, 0.09)


class TestDraftSidecarTravelsWithTheBranch(CustomTestCase):
    """With a draft, a stage that runs it moves its draft sidecar pool at the
    page ids of the full-attention pages it belongs to."""

    SESSION = list(range(100, 116))

    def _stored(self, pair):
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(1, ready={"rid-1"})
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
            self.assertEqual(name, "7#pxf")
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

    # Tokens the chips and the host pool hold.
    KV_SIZE, HOST_CAPACITY = 64, 32

    def setUp(self):
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        self.cache, self.allocator = full_cache(
            kv_size=self.KV_SIZE, host_capacity=self.HOST_CAPACITY
        )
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

    def test_what_eviction_left_of_a_recalled_branch_is_pushed_again(self):
        """The decode drops first what it offered a request: the request
        took the branch back, and this host pool holds the only copy that is
        kept. A push of what the decode still has reads no page and ends
        with its answer."""
        longer = self._two_node_session(recalled=True)
        self._evict_the_older_sessions_and_the_end_of(longer)
        _, candidate = self._coldest()
        self.assertEqual(candidate.num_tokens, 4)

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
            # Half of the 32-token pool is free: the lead.
            self.assertEqual(self.ops.pick(4), [])
            self.host.alloc(1)
            # One session frees more than the token that is short.
            self.assertEqual(len(self.ops.pick(4)), 1)
            self.host.alloc(8)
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
            stage_prefill_ops,
            "path_token_array",
            wraps=stage_prefill_ops.path_token_array,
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


class TestStagePushesWhatIsAboutToLeave(_StagePushOpsFixture, CustomTestCase):
    """The decode's store extends the stage's host pool and is no copy of it.
    Pushed as soon as they were cold enough to be looked at, the sessions the
    prefill still held took the store (seen: 70% of the tokens it offered
    back were in the prefill's own pools). A stage pushes the cold end of its
    pool: what host eviction reaches before its lead is free (here 8 of the
    32 tokens)."""

    def setUp(self):
        super().setUp()
        lead = tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(8)
        lead.__enter__()
        self.addCleanup(lead.__exit__, None, None, None)
        self.a_leaf = root_node(self.cache, self.a[0])
        self.b_leaf = root_node(self.cache, self.b[0])
        patcher = patch.object(prefill_dram_victim_pusher, "_PUSH_FULL_FREE_TOKENS", 0)
        patcher.start()
        self.addCleanup(patcher.stop)
        # 7 of 32 tokens free: under the lead of 8.
        self.host.alloc(9)

    def _leaves(self, picked):
        return [candidate.leaf for _, candidate in picked]

    def _store(self, candidate, seq):
        self.assertTrue(self.ops.begin(candidate, seq))
        self.ops.finish(seq, True)

    def test_the_lead_is_half_of_a_pool_the_chips_can_fill(self):
        """What arrives between two pushes must fit it: at a quarter, eight
        prompts admitted together evicted finished ones not yet within it.
        Here the chips hold 64 tokens, twice the host pool."""
        with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(0):
            self.assertEqual(self.ops._lead()[0], 16)
            self.assertEqual(self._leaves(self.ops.pick(4)), [self.a_leaf, self.b_leaf])

    def test_the_warm_session_stays_here(self):
        # The coldest session frees the lead; the other is not about to leave.
        self.assertEqual(self._leaves(self.ops.pick(4)), [self.a_leaf])

    def test_what_the_decode_holds_of_the_cold_end_is_room(self):
        ((_, first),) = self.ops.pick(4)
        self._store(first, 1)
        self.assertEqual(self.ops.pick(4), [])
        # A push in flight counts as well: its session is leaving.
        self.ops._covered.clear()
        self.ops._pushed_len.clear()
        ((_, again),) = self.ops.pick(4)
        self.assertTrue(self.ops.begin(again, 2))
        self.assertEqual(self.ops.pick(4), [])

    def test_a_longer_lead_reaches_the_next_session(self):
        ((_, first),) = self.ops.pick(4)
        self._store(first, 1)
        with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(16):
            self.assertEqual(self._leaves(self.ops.pick(4)), [self.b_leaf])
        with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(15):
            self.assertEqual(self.ops.pick(4), [])

    def test_a_session_declined_for_good_is_not_room(self):
        ((_, first),) = self.ops.pick(4)
        self.assertTrue(self.ops.begin(first, 1))
        self.ops._declined[first.leaf] = 99
        self.ops.finish(1, False)
        # Eviction takes the first and no push made room of it: the next goes.
        self.assertEqual(self._leaves(self.ops.pick(4)), [self.b_leaf])

    def test_a_returning_request_takes_its_branch_back(self):
        """The decode drops first what it offered a request, so the stage
        no longer counts the branch as held there."""
        ((_, first),) = self.ops.pick(4)
        self._store(first, 1)
        self.assertIn(self.a_leaf, self.ops._covered)
        self.ops.note_decode_of(pushed_req(room=5, tokens=self.a), recalled=False)
        self.assertNotIn(self.a_leaf, self.ops._covered)
        self.assertNotIn(self.a_leaf, self.ops._pushed_len)
        # Used now, it is the warmer one: the other leaves first, and with
        # a lead that reaches both the branch is pushed again.
        self.assertEqual(self._leaves(self.ops.pick(4)), [self.b_leaf])
        with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(32):
            self.assertEqual(self._leaves(self.ops.pick(4)), [self.b_leaf, self.a_leaf])

    def test_a_recalled_branch_is_the_stages_again(self):
        self.ops.note_decode_of(pushed_req(room=5, tokens=self.a), recalled=True)
        self.assertNotIn(self.a_leaf, self.ops._covered)
        with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(32):
            self.assertIn(self.a_leaf, self._leaves(self.ops.pick(4)))


class TestTheLeadIsWhatTheChipsHold(_StagePushOpsFixture, CustomTestCase):
    """A session within the lead is in host RAM and on the decode at once,
    and with the lead at half of a large pool every finished turn was within
    it: the store held copies of what the prefill had and dropped them before
    the prefill did (seen: 99% of what it offered back was still here). What
    is written to host RAM between two pushes comes off the chips, so the
    lead is the chip pool (here 16 tokens, a quarter of the host pool)."""

    KV_SIZE, HOST_CAPACITY = 16, 64

    def setUp(self):
        super().setUp()
        self.a_leaf = root_node(self.cache, self.a[0])
        self.b_leaf = root_node(self.cache, self.b[0])
        patcher = patch.object(prefill_dram_victim_pusher, "_PUSH_FULL_FREE_TOKENS", 0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _leaves(self):
        return [candidate.leaf for _, candidate in self.ops.pick(4)]

    def test_the_lead_is_the_chip_pool_of_the_real_allocator(self):
        self.assertEqual(self.allocator.size_full, 16)
        self.assertEqual(self.ops._ctx.host_pool.size, 64)
        self.assertEqual(self.ops._lead(), (16, 0))

    def test_nothing_is_pushed_while_the_lead_is_free(self):
        # Two sessions of 8 tokens: 48 of 64 free.
        self.assertEqual(self._leaves(), [])
        self.host.alloc(32)
        self.assertEqual(self._leaves(), [])

    def test_only_the_cold_end_within_the_chip_pool_is_pushed(self):
        # 9 tokens free: the coldest session makes it 17, past the lead. At
        # half of the pool (32) the warm session went too.
        self.host.alloc(39)
        self.assertEqual(self._leaves(), [self.a_leaf])
        self.host.alloc(2)
        self.assertEqual(self._leaves(), [self.a_leaf, self.b_leaf])

    def test_a_pool_smaller_than_two_chip_pools_keeps_half_of_itself_warm(self):
        self.allocator.size = 48
        self.assertEqual(self.allocator.size_full, 48)
        self.assertEqual(self.ops._lead(), (32, 0))

    def test_the_chip_pool_is_read_when_asked(self):
        """The allocator can be resized after the stage was built."""
        self.allocator.size = 8
        self.assertEqual(self.ops._lead(), (8, 0))
        self.host.alloc(47)
        # One token free and 8 wanted: the coldest session is enough.
        self.assertEqual(self._leaves(), [self.a_leaf])

    def test_the_lead_can_still_be_set(self):
        with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(40):
            self.assertEqual(self.ops._lead(), (40, 0))

    def test_the_floor_holds_on_a_small_chip_pool(self):
        with patch.object(prefill_dram_victim_pusher, "_PUSH_FULL_FREE_TOKENS", 24):
            self.assertEqual(self.ops._lead(), (24, 0))


class TestTheLeadOnTheAllocatorOfATpuStage(CustomTestCase):
    """A hybrid model's device allocator has a full-attention pool and a
    smaller window pool: the lead is the tokens of the full one
    (``size_full``; ``size`` is the smaller of the two)."""

    def _allocator(self):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

        from sglang_tpu.tpu_platform import TpuSRTPlatform
        from sglang_tpu.unified_kv_pool import (
            AttnLayerSpec,
            TpuUnifiedSWAKVPool,
            TpuUnifiedSWATokenToKVPoolAllocator,
        )

        pool = TpuUnifiedSWAKVPool(
            size=128,
            page_size=4,
            dtype=torch.bfloat16,
            full=AttnLayerSpec(1, 128, [0, 3]),
            swa=AttnLayerSpec(1, 128, [1, 2]),
            device="cpu",
        )
        with patch(
            "sglang.srt.mem_cache.allocator.swa.current_platform", TpuSRTPlatform()
        ):
            allocator = TpuUnifiedSWATokenToKVPoolAllocator(
                size=128,
                page_size=4,
                dtype=torch.bfloat16,
                device="meta",
                kvcache=pool,
                need_sort=False,
            )
        self.assertIsInstance(allocator, SWATokenToKVPoolAllocator)
        return allocator

    def test_the_stage_reads_the_full_pool_of_the_real_allocator(self):
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        allocator = self._allocator()
        self.assertEqual(allocator.size_full, 128)
        cache, _ = full_cache(kv_size=64, host_capacity=512)
        # The tree's own attribute, as the stage reads it.
        self.assertTrue(hasattr(cache, "token_to_kv_pool_allocator"))
        cache.token_to_kv_pool_allocator = allocator
        with (
            patch.object(stage_prefill_ops, "stage_pool_layout", _layout),
            patch.object(prefill_dram_victim_pusher, "_PUSH_FULL_FREE_TOKENS", 0),
        ):
            ops = stage_prefill_ops.StagePushOps(
                offload_context(cache=cache, channel=MagicMock()),
                stage=0,
                stages=1,
                serving=lambda: True,
            )
            self.assertEqual(ops._lead(), (128, 0))
            # A window pool smaller than the full one: not the lead.
            allocator._size_swa = 32
            self.assertEqual((allocator.size, allocator.size_full), (32, 128))
            self.assertEqual(ops._lead(), (128, 0))

    def test_the_window_lead_is_the_same_share_of_the_window_pool(self):
        """The windows of what arrives: a lead of a quarter of the full pool
        keeps a quarter of the window pool free or on the decode, at most
        half of it."""
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        cache, allocator = hybrid_cache(window=2 * HYBRID_PAGE)
        with (
            patch.object(stage_prefill_ops, "stage_pool_layout", _layout),
            patch.object(prefill_dram_victim_pusher, "_PUSH_FULL_FREE_TOKENS", 0),
            patch.object(prefill_dram_victim_pusher, "_PUSH_SWA_FREE_WINDOWS", 0),
        ):
            ops = stage_prefill_ops.StagePushOps(
                offload_context(
                    cache=cache, channel=MagicMock(), page_size=HYBRID_PAGE
                ),
                stage=0,
                stages=1,
                serving=lambda: True,
            )
            ctx = ops._ctx
            window = ctx.window_tokens
            self.assertEqual((ctx.host_pool.size, ctx.swa_host_pool.size), (4096, 1024))
            allocator.size_full = 1024
            self.assertEqual(ops._lead(), (1024, 256 // window))
            allocator.size_full = 1 << 20
            self.assertEqual(ops._lead(), (2048, 512 // window))
            with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(4096):
                self.assertEqual(ops._lead(), (4096, 512 // window))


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
        self.assertEqual((list(sent["tokens"]), len(sent["blocks"])), (self.shared, 4))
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


class TestStageCopiesTheBeginningTheChipsStillHold(
    _StagePushOpsFixture, CustomTestCase
):
    """Under write_back a node has a host copy once it left the chips. The end
    of a cold branch is then in host RAM while the beginning a warmer branch
    shares is on the chips alone: not whole in host RAM, the branch would not
    be pushed and host eviction would take its end. The stage copies that
    beginning to host RAM without waiting and pushes the branch once it landed."""

    def setUp(self):
        super().setUp()
        # The older sessions are stored and out of the way.
        for seq in (1, 2):
            _, candidate = self._coldest()
            self.assertTrue(self.ops.begin(candidate, seq))
            self.ops.finish(seq, True)
        self.shared = list(range(400, 404))
        self.cold = self.shared + [1, 2, 3, 4]
        self.warm = self.shared + [5, 6, 7, 8]
        for room, tokens in ((3, self.cold), (4, self.warm)):
            insert_tokens(self.cache, self.allocator, tokens)
            self.ops.note_decode_of(
                pushed_req(room=room, tokens=tokens), recalled=False
            )
        # Only the end of the cold branch leaves the chips.
        self.cache.evict(EvictParams(num_tokens=4))
        self.fork = root_node(self.cache, self.shared[0])
        self.full = lambda node: node.component_data[ComponentType.FULL]

    def _acks_land(self):
        self.cache.check_hicache_events()

    def test_the_beginning_is_copied_then_the_branch_is_pushed_whole(self):
        self.assertIsNone(self.full(self.fork).host_value)
        self.assertIsNotNone(self.full(self.fork).value)
        used = self.host.used

        # Nothing to push yet: the copy was issued, and nothing waited for it.
        self.assertEqual(self.ops.pick(4), [])
        self.assertEqual(self.ops.stats["prefix_copies"], 1)
        self.assertEqual(self.host.used, used + len(self.shared))
        self.assertIsNotNone(self.fork.write_through_pending_id)
        # Asked again before the copy landed, it copies nothing more.
        self.assertEqual(self.ops.pick(4), [])
        self.assertEqual(self.ops.stats["prefix_copies"], 1)

        self._acks_land()
        self.assertIsNone(self.fork.write_through_pending_id)
        # Pinned: host eviction reclaims first what is on the chips too.
        self.assertGreater(self.full(self.fork).host_lock_ref, 0)
        # The room it asks for comes from an older session instead.
        self.assertGreater(self.cache.evict_host(len(self.shared)), 0)
        self.assertIsNotNone(self.full(self.fork).host_value)

        ((_, candidate),) = self.ops.pick(4)
        self.assertEqual(candidate.num_tokens, len(self.cold))
        self.assertFalse(candidate.staged)
        self.assertTrue(self.ops.still_pushable(candidate))
        self.assertTrue(self.ops.begin(candidate, 3))
        sent = self.ops._ctx.channel.send_stage_push.call_args.kwargs
        self.assertEqual(list(sent["tokens"]), self.cold)
        # The push holds the path; the stage's own pin is gone.
        self.assertEqual(self.ops._prefix_pins, {})
        self.ops.finish(3, True)
        self.assertEqual(self.full(self.fork).host_lock_ref, 0)
        # The beginning stays on the chips for the warmer branch.
        self.assertIsNotNone(self.full(self.fork).value)
        self.assertEqual(self.ops.stats["not_resumable"], 0)

    def test_the_pin_goes_with_the_leaf(self):
        self.assertEqual(self.ops.pick(4), [])
        self._acks_land()
        self.assertGreater(self.full(self.fork).host_lock_ref, 0)
        # A request takes the branch up again: no longer a leaf about to leave.
        self.ops._drop_prefix_pins(keep=())
        self.assertEqual(self.full(self.fork).host_lock_ref, 0)
        self.assertEqual(self.ops._prefix_pins, {})

    def test_nothing_is_copied_without_free_room_for_it(self):
        self.host.used = self.HOST_CAPACITY - len(self.shared) + 1
        self.assertEqual(self.ops.pick(4), [])
        self.assertEqual(self.ops.stats["prefix_copies"], 0)
        self.assertIsNone(self.full(self.fork).host_value)
        # As before: the branch cannot resume from host RAM.
        self.assertEqual(self.ops.stats["not_resumable"], 1)

    def test_a_write_through_tree_copies_nothing(self):
        self.cache.is_write_back = False
        self.assertEqual(self.ops.pick(4), [])
        self.assertEqual(self.ops.stats["prefix_copies"], 0)
        self.assertEqual(self.ops.stats["not_resumable"], 1)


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


class TestStagePushesTheWindowsInsideTheLastWindow(CustomTestCase):
    """The turn before the last ended inside the last window of the branch,
    and the next request leaves the branch there. On a real hybrid tree: a
    conversation's turns in host RAM, each with its window."""

    PAGE, WINDOW = HYBRID_PAGE, 4 * HYBRID_PAGE

    def _conversation(self, turns, stride_pages=16):
        """One stage's push ops and the leaf of a conversation whose turns
        ended after ``turns`` pages."""
        pair = _Pair(
            self, lambda: hybrid_cache(window=self.WINDOW), page_size=self.PAGE
        )
        stage = pair.stages[0]
        stage.cache.tree_core.swa_resume_stride = stride_pages * self.PAGE
        session = list(range(turns[-1] * self.PAGE))
        for pages in turns:
            radix_host_ops.insert_host_prefix(
                stage.cache,
                RadixKey(array("q", session[: pages * self.PAGE])),
                stage.host.alloc(pages * self.PAGE),
                self.PAGE,
                swa_indices=stage.swa_host.alloc(self.WINDOW),
            )
        match = stage.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", session)))
        )
        return stage, stage.cache.tree_core.node_by_id(match.best_match_node)

    def test_they_come_with_the_last_window_of_every_stride(self):
        stage, leaf = self._conversation([12, 20, 28, 30])
        inside = stage.extension.push._windows_inside(leaf)
        # After 12 and 20 pages: the last of a stride of 16. After 28: inside
        # the last window, in the stride of the end.
        self.assertEqual([end for end, _ in inside], [12, 20, 28])
        self.assertTrue(all(len(pages) == 4 for _, pages in inside))

    def test_every_one_inside_the_last_window_comes(self):
        stage, leaf = self._conversation([12, 27, 29, 30])
        inside = stage.extension.push._windows_inside(leaf)
        self.assertEqual([end for end, _ in inside], [12, 27, 29])
        # Together with the window at the end they cover seven pages.
        ops = stage.extension.push
        _, pages, last = ops._pages_of(leaf)
        laid_out = ops_module()._lay_out_windows(inside[1:] + [(len(pages), last)])
        self.assertEqual((len(laid_out), len(set(laid_out))), (7, 7))

    def test_without_a_stride_they_come_too(self):
        stage, leaf = self._conversation([12, 28, 30], stride_pages=0)
        inside = stage.extension.push._windows_inside(leaf)
        # After 12 pages: less than the spacing from the start.
        self.assertEqual([end for end, _ in inside], [28])

    def test_a_window_page_is_named_once_in_the_order_of_the_branch(self):
        lay_out = ops_module()._lay_out_windows
        # Apart: one window after the other.
        self.assertEqual(
            lay_out([(4, [40, 41]), (8, [80, 81]), (12, [70, 71])]),
            [40, 41, 80, 81, 70, 71],
        )
        # Pages 8 to 11 and 10 to 13: pages 10 and 11 once.
        self.assertEqual(
            lay_out([(12, [1, 2, 3, 4]), (14, [3, 4, 5, 6])]), [1, 2, 3, 4, 5, 6]
        )
        # A branch shorter than a window brings its own pages of it.
        self.assertEqual(lay_out([(2, [7, 8])]), [7, 8])
        self.assertEqual(lay_out([(5, [])]), [])
        # What the decode expects of a part: decode_stage_branches.StagePush.
        push = decode_stage_branches.StagePush(
            header=SimpleNamespace(
                tokens=[0] * 14, window_pages=4, window_ends=[12, 14]
            )
        )
        self.assertEqual(push.window_slots(1), {8: 0, 9: 1, 10: 2, 11: 3, 12: 4, 13: 5})
        self.assertEqual(push.window_len(1), 6)


def ops_module():
    from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

    return stage_prefill_ops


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
        pair.ring_step(1, ready={"rid-1"})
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
        # The recalled branch is proposed again at once in a pool this small:
        # the first of each is the push that stored it.
        begun = by_name["push_begun"][0]
        self.assertEqual(
            (begun["sid"], begun["len"], begun["pages"]), (sid, "16", "16")
        )
        done = by_name["push_done"][0]
        self.assertEqual((done["sid"], done["stored"]), (sid, "1"))
        # The decode's side of the push, under the same name.
        landed = by_name["store_push"][0]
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
