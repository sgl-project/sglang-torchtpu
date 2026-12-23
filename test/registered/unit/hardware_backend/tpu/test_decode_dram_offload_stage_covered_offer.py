"""A pipeline prefill drops, without a vote, the decode's offer of a prefix no
longer than what the request resumes from out of the prefill's own tiers, as
the tensor-parallel prefill does (stage_prefill_workers.StageRecallCore.votes,
stage_prefill_ops.StageRecallOps.covered, DramOffloadChannel).

Three levels: the decision on simulated stages, the channel alone, and a
pipeline prefill against a tensor-parallel decode through the real hooks,
trees and channels."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import (
    dram_offload_hooks,
    radix_host_ops,
)
from sglang_tpu.testing.decode_dram_offload import (
    FULL,
    HYBRID_PAGE,
    device_hit,
    host_hit,
    hybrid_cache,
    insert_tokens,
    prefill_manager,
)
from test_decode_dram_offload_stage_pair import LAG, _Pair
from test_decode_dram_offload_stage_prefill import _Ring

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOM = 1000


def _cast(ring):
    """The votes every stage has standing."""
    return [sorted(ballot._cast) for ballot in ring._ballots]


class TestTheDecisionOnSimulatedStages(unittest.TestCase):
    """The ring of test_decode_dram_offload_stage_prefill: votes reach stage
    zero some iterations late, the offer reaches each stage at its own time."""

    def _ring(self, *, covered, offered, stages=4, lag=3):
        ring = _Ring(stages=stages, lag=lag)
        for ops, pages in zip(ring.ops, covered):
            ops.coverage[ROOM] = pages
            ops.lacking.add(ROOM)
        return ring, offered

    def test_a_covered_offer_is_dropped_by_every_stage_without_a_vote(self):
        for offered in (5, 3):
            with self.subTest(offered=offered):
                ring, _ = self._ring(covered=[5] * 4, offered=offered)
                # The offer reaches the stages at different times.
                for stage in range(4):
                    ring.ops[stage].offers[ROOM] = offered
                    ring.step()
                    # Dropped in the iteration it is first seen in.
                    self.assertEqual(
                        [e[1:] for e in ring.ops[stage].log], [("decline", ROOM)]
                    )
                    self.assertEqual(_cast(ring), [[]] * 4)
                ring.step(12)
                for ops, stage in zip(ring.ops, ring.stages):
                    self.assertEqual([e[1:] for e in ops.log], [("decline", ROOM)])
                    self.assertEqual(stage.recall.open_rooms(), [])
                    self.assertFalse(stage.busy())
                    self.assertFalse(any(stage.recall.stats.values()))
                self.assertEqual(_cast(ring), [[]] * 4)

    def test_an_offer_one_page_longer_is_voted_on_as_before(self):
        ring, offered = self._ring(covered=[4] * 4, offered=5)
        for stage in range(4):
            ring.ops[stage].offers[ROOM] = offered
            ring.step(2)
        ring.step(8)
        self.assertEqual(
            [
                e[1:]
                for e in ring.same_on_every_stage(self, "decline", "lacks", "start")
            ],
            [("lacks", ROOM, 5), ("start", ROOM, 5)],
        )
        for ops in ring.ops:
            ops.read_outcomes[ROOM] = True
        ring.step(8)
        done = ring.same_on_every_stage(self, "commit", "abandon", "resolve")
        self.assertEqual([e[1] for e in done], ["commit", "resolve"])
        self.assertEqual([s.recall.stats["pulled_pages"] for s in ring.stages], [5] * 4)

    def test_coverage_is_asked_in_the_same_slot_on_every_stage_offer_or_not(self):
        """In the room's first slot in the queue, so that the stages match
        the same tree. The real ops match once and remember the answer while
        the room is queued (the pair tests); this double is asked every time."""
        ring = _Ring()
        asked = [[] for _ in ring.ops]
        for ops, log in zip(ring.ops, asked):
            ops.covered = lambda room, ops=ops, log=log: log.append(ring.slot) or 7
        ring.rooms = []
        ring.step(2)
        ring.rooms = [ROOM]
        ring.step()
        self.assertEqual([log[:1] for log in asked], [[2]] * 4)
        ring.ops[1].offers[ROOM] = 7
        ring.step()
        self.assertEqual([e[1:] for e in ring.ops[1].log], [("decline", ROOM)])

    def test_stages_that_disagree_on_coverage_pull_nothing(self):
        """Cannot happen while the stages' trees are in step, which every
        decision of the offload rests on. If it did: the stages that find the
        offer covered drop it, the others never get every stage's vote, so no
        stage pulls, inserts or pins anything, and the request computes the
        prompt once the bootstrap timeout lets the room go."""
        ring, offered = self._ring(covered=[5, 5, 3, 5], offered=5)
        for ops in ring.ops:
            ops.offers[ROOM] = offered
        ring.step(16)
        for index, (ops, stage) in enumerate(zip(ring.ops, ring.stages)):
            self.assertEqual(
                [e[1:] for e in ops.log], [] if index == 2 else [("decline", ROOM)]
            )
            self.assertEqual(stage.recall.open_rooms(), [])
            self.assertFalse(stage.busy())
        self.assertEqual(_cast(ring), [[], [], [f"recall?{ROOM}:5"], []])
        # The room leaves the queue (the channel's timeout): the vote goes too.
        ring.rooms = []
        ring.step(4)
        self.assertEqual(_cast(ring), [[]] * 4)
        self.assertEqual(ring.logs("lacks", "start", "commit"), [[], [], [], []])

    def test_any_ring_depth_and_stage_count_drop_alike(self):
        for stages, lag in ((1, 1), (2, 1), (8, 9), (8, 16)):
            with self.subTest(stages=stages, lag=lag):
                ring, offered = self._ring(
                    covered=[6] * stages, offered=6, stages=stages, lag=lag
                )
                for ops in ring.ops:
                    ops.offers[ROOM] = offered
                ring.step()
                declined = ring.same_on_every_stage(self, "decline")
                self.assertEqual(declined, [(0, "decline", ROOM)])
                ring.step(3 * lag + 6)
                self.assertEqual(
                    ring.logs("lacks", "start", "resolve"), [[] for _ in ring.ops]
                )


class TestTheChannel(CustomTestCase):
    """A stage's channel: what the listener thread does with an offer as it
    arrives, and what the stage's drop of an offer it already held leaves."""

    def setUp(self):
        self.mgr = prefill_manager()
        self.channel = self.mgr.dram_offload_channel
        # The room's request is queued on this stage and its decode asked.
        self.mgr.request_status[ROOM] = KVPoll.Bootstrapping
        self.mgr._prefill.decode_addr[ROOM] = ("10.0.0.3", 5555)

    def _asks(self, rank, pages, ranks=2):
        self.channel.on_pipeline_request(
            ROOM,
            f"tcp://10.0.0.3:{5555 + rank}",
            dict(
                attn_tp_size=ranks,
                attn_tp_rank=rank,
                offer=list(range(pages)),
                offer_window=[],
            ),
        )
        return self.mgr.finish_bootstrap_if_decode_requested(ROOM, allow_create=True)

    def test_an_offer_that_arrives_after_the_coverage_holds_no_room(self):
        self.channel.note_covered_prefix(ROOM, 8)
        self.assertTrue(self._asks(0, 8))
        self.assertEqual(self.mgr.request_status[ROOM], KVPoll.WaitingForInput)
        self.assertEqual(self.channel._recalls, {})
        self.assertIsNone(self.channel.take_prefix_offer(ROOM))
        # Every other decode rank names the same offer: dropped, counted once.
        self.assertTrue(self._asks(1, 8))
        self.assertEqual(self.channel.filtered_offers, 1)
        self.assertEqual(self.channel._recalls, {})
        # The decode ranks are known all the same: a push goes to them.
        self.assertEqual(len(self.channel.stage_decode_peers(ROOM)[1]), 2)

    def test_a_repeat_stays_dropped_after_the_request_left_the_queue(self):
        """The stage forgets the coverage as the request leaves bootstrap; a
        decode rank that asks only then must not open a recall nobody votes
        on."""
        self.channel.note_covered_prefix(ROOM, 8)
        self._asks(0, 8)
        self.channel.forget_covered_prefix(ROOM)
        self._asks(1, 8)
        self.assertEqual(self.channel._recalls, {})
        self.assertEqual(self.channel.filtered_offers, 1)

    def test_a_longer_offer_holds_the_room_as_before(self):
        self.channel.note_covered_prefix(ROOM, 8)
        self.assertFalse(self._asks(0, 9))
        self.assertEqual(self.mgr.request_status[ROOM], KVPoll.Bootstrapping)
        blocks, _ = self.channel.take_prefix_offer(ROOM)
        self.assertEqual(len(blocks), 9)
        self.assertEqual(self.channel.filtered_offers, 0)

    def test_the_stage_drops_an_offer_that_arrived_before_the_coverage(self):
        self.assertFalse(self._asks(0, 8))
        self.channel.note_covered_prefix(ROOM, 8)
        self.assertEqual(len(self.channel.take_prefix_offer(ROOM)[0]), 8)
        self.channel.decline_prefix_offer(ROOM)
        # Published at once, not at the next iteration's settle.
        self.assertEqual(self.mgr.request_status[ROOM], KVPoll.WaitingForInput)
        self.assertEqual(self.channel._recalls, {})
        self.assertEqual(self.channel.filtered_offers, 1)
        self.assertTrue(self._asks(1, 8))
        self.assertEqual(self.channel.filtered_offers, 1)
        # Nothing went to the decode.
        self.mgr._send_multipart_locked.assert_not_called()

    def test_a_drop_of_a_cleared_room_does_nothing(self):
        self._asks(0, 8)
        with self.mgr._state_lock:
            self.channel.forget_room_locked(ROOM)
        self.channel.decline_prefix_offer(ROOM)
        self.assertEqual(self.channel.filtered_offers, 0)
        self.assertEqual(self.channel._declined_offers, set())

    def test_clearing_the_room_leaves_nothing_of_a_dropped_offer(self):
        self.channel.note_covered_prefix(ROOM, 8)
        self._asks(0, 8)
        with self.mgr._state_lock:
            self.channel.forget_room_locked(ROOM)
        for table in (
            self.channel._recalls,
            self.channel._covered_pages,
            self.channel._declined_offers,
            self.channel._stage_peers,
        ):
            self.assertFalse(table)


SESSION = list(range(100, 116))


class _PairCase(CustomTestCase):
    """A session the decode's store holds, which returns four tokens longer
    as room 7."""

    RETURNING = SESSION + [1, 2, 3, 4]

    def _stored_on_the_decode(self, pair):
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, SESSION)
        pair.request(1, SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(1, ready={"rid-1"})
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=len(SESSION)))
            self.assertEqual(host_hit(stage.cache, SESSION), len(SESSION))
            stage.scheduler.waiting_queue.append("serving")
        pair.ring_step(LAG + 2)
        pair.decode_step()
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        self.assertEqual(
            [s.extension.workers.push.stats["stored"] for s in pair.stages],
            [1] * len(pair.stages),
        )

    def _returns(self, pair, room=7):
        """The request reaches every stage and the decode pins its offer; the
        decode's requests for KV are sent by the test."""
        pair.request(room, self.RETURNING)
        pair.decode.queue.queue.append(SimpleNamespace(bootstrap_room=room))
        pair.decode_offers(room, self.RETURNING[:-1])
        self.assertEqual(list(pair.decode.extension.source.offers), [room])

    @staticmethod
    def _asks(pair, room, stages, rank=0):
        mgr = pair.decodes[rank].mgr
        consumer = dict(
            attn_tp_size=mgr.attn_tp_size,
            attn_tp_rank=mgr.attn_tp_rank,
            **mgr.dram_offload_channel.pipeline_consumer_fields(room),
        )
        for stage in stages:
            stage.channel.on_pipeline_request(
                room, pair.decodes[rank].endpoint, consumer
            )

    @staticmethod
    def _held(pair, room=7):
        """Per stage, whether an open recall holds the room in bootstrap."""
        held = []
        for stage in pair.stages:
            with stage.channel._lock:
                held.append(stage.channel.prefix_pull_open_locked(room))
        return held

    @staticmethod
    def _recall_votes(pair):
        """The recall votes that stand, cast or published, on any stage."""
        cast = [name for s in pair.stages for name in s.extension.ballot._cast]
        published = [name for votes in pair._votes._maps for name in votes]
        return [name for name in cast + published if name.startswith("recall")]

    def _left_bootstrap(self, pair, room=7):
        for index in range(len(pair.stages)):
            self.assertIn((index, [f"rid-{room}"]), pair.popped)

    @staticmethod
    def _filtered(pair):
        return [s.channel.filtered_offers for s in pair.stages]

    def _nothing_left(self, pair, room=7, *, timed_out=()):
        """After the request left every queue: no recall record, offer, vote,
        landing page or pin of the dropped offer, on any stage or the decode.
        ``timed_out``: the stages that kept the offer until the channel gave
        the recall up, whose record stays, settled, until the room is cleared."""
        for index, stage in enumerate(pair.stages):
            recall = stage.extension.recall
            record = stage.channel._recalls.get(room)
            if index in timed_out:
                self.assertTrue(record.resolved)
                self.assertIsNone(record.ready)
            else:
                self.assertIsNone(record)
            self.assertNotIn(room, stage.channel._covered_pages)
            for table in (recall._offered, recall._covered_pages, recall._pulls):
                self.assertNotIn(room, table)
            self.assertNotIn(room, recall._pins)
            self.assertEqual(stage.extension.workers.recall.open_rooms(), [])
            self.assertEqual(stage.host.transfer.reads, {})
            with stage.mgr._state_lock:
                stage.channel.forget_room_locked(room)
            self.assertEqual(stage.channel._declined_offers, set())
            self.assertNotIn(room, stage.channel._recalls)
        self.assertEqual(self._recall_votes(pair), [])
        self.assertFalse(any(s.extension.recall._pulls for s in pair.stages))
        self.assertEqual(pair.decode.extension.source.offers, {})
        self.assertFalse(pair.decode.extension.landing.store.has_pins())

    def _leaves(self, pair, room=7):
        """The request leaves the prefill's and the decode's queues."""
        pair.ring_step(2, ready={f"rid-{room}"})
        self._left_bootstrap(pair, room)
        pair.decode.queue.queue.clear()
        pair.decode_step()
        pair.ring_step(2)


class TestAPipelinePrefillDropsACoveredOffer(_PairCase):
    def test_an_offer_that_arrives_first_is_dropped_in_the_rooms_first_slot(self):
        pair = _Pair(self)
        self._stored_on_the_decode(pair)
        used = [stage.host.used for stage in pair.stages]
        self._returns(pair)
        self._asks(pair, 7, pair.stages)
        self.assertEqual(self._held(pair), [True, True])
        pair.ring_step(1, ready={"rid-7"})
        # One iteration, no vote: the room is free to leave.
        self.assertEqual(self._held(pair), [False, False])
        self.assertEqual(self._filtered(pair), [1, 1])
        self.assertEqual(self._recall_votes(pair), [])
        pair.ring_step(1, ready={"rid-7"})
        self._left_bootstrap(pair)
        for stage, was in zip(pair.stages, used):
            stats = stage.extension.workers.recall.stats
            self.assertFalse(any(stats.values()), stats)
            # Nothing was evicted, reserved or read for it.
            self.assertEqual(stage.host.used, was)
            self.assertEqual(host_hit(stage.cache, SESSION), len(SESSION))
        self._leaves(pair)
        self._nothing_left(pair)

    def test_an_offer_that_arrives_later_never_holds_the_room(self):
        pair = _Pair(self)
        self._stored_on_the_decode(pair)
        self._returns(pair)
        # The request is queued for an iteration before the decode asks.
        pair.ring_step(1)
        self.assertEqual(
            [s.channel._covered_pages.get(7) for s in pair.stages], [16, 16]
        )
        self._asks(pair, 7, pair.stages)
        self.assertEqual(self._held(pair), [False, False])
        self.assertEqual(self._filtered(pair), [1, 1])
        self.assertEqual([s.channel._recalls for s in pair.stages], [{}, {}])
        self._leaves(pair)
        self._nothing_left(pair)

    def test_stages_the_offer_reaches_at_different_times_drop_it_alike(self):
        pair = _Pair(self)
        self._stored_on_the_decode(pair)
        self._returns(pair)
        self._asks(pair, 7, pair.stages[:1])
        pair.ring_step(1, ready={"rid-7"})
        self._asks(pair, 7, pair.stages[1:])
        self.assertEqual(self._held(pair), [False, False])
        self.assertEqual(self._filtered(pair), [1, 1])
        pair.ring_step(1, ready={"rid-7"})
        self._left_bootstrap(pair)
        for stage in pair.stages:
            self.assertFalse(any(stage.extension.workers.recall.stats.values()))
        self._leaves(pair)
        self._nothing_left(pair)

    def test_every_decode_rank_names_the_offer_and_it_is_counted_once(self):
        pair = _Pair(self, ranks=2)
        self._stored_on_the_decode(pair)
        self._returns(pair)
        self._asks(pair, 7, pair.stages, rank=0)
        pair.ring_step(1, ready={"rid-7"})
        # The room left bootstrap before the second rank asked.
        pair.ring_step(1, ready={"rid-7"})
        self._left_bootstrap(pair)
        self._asks(pair, 7, pair.stages, rank=1)
        self.assertEqual(self._held(pair), [False, False])
        self.assertEqual(self._filtered(pair), [1, 1])
        self.assertEqual([s.channel._recalls for s in pair.stages], [{}, {}])

    def test_the_tree_is_matched_once_per_request(self):
        pair = _Pair(self)
        self._stored_on_the_decode(pair)
        self._returns(pair)
        ops = ops_module()
        with patch.object(ops, "covered_pages", wraps=ops.covered_pages) as matched:
            pair.ring_step(4)
        self.assertEqual(matched.call_count, len(pair.stages))

    def test_the_count_is_in_the_stage_counters_line(self):
        pair = _Pair(self)
        self._stored_on_the_decode(pair)
        self._returns(pair)
        self._asks(pair, 7, pair.stages)
        with patch.object(dram_offload_hooks, "log_offload_stats") as logged:
            pair.ring_step(1)
        stats, what, _ = logged.call_args.args
        self.assertEqual((what, stats["recall_filtered_offers"]), ("stage", 1))
        self.assertEqual(stats["recall_offers"], 0)


class TestAnOfferThatAddsPagesIsStillRecalled(_PairCase):
    def _recalled(self, pair, pages):
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertEqual(self._filtered(pair), [0, 0])
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.recall.stats["offers"], 1)
            self.assertTrue(stage.extension.recall._pulls)
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            stats = stage.extension.workers.recall.stats
            self.assertEqual((stats["pulls"], stats["pulled_pages"]), (1, pages))
            self.assertEqual(
                device_hit(stage.cache, SESSION) + host_hit(stage.cache, SESSION),
                len(SESSION),
            )
        self.assertIn((1, ["rid-7"]), pair.popped)

    def test_a_prefix_the_prefill_lost_is_pulled(self):
        for early in (True, False):
            with self.subTest(offer_arrives_first=early):
                pair = _Pair(self)
                self._stored_on_the_decode(pair)
                for stage in pair.stages:
                    stage.cache.evict_host(len(SESSION), FULL)
                self._returns(pair)
                if not early:
                    pair.ring_step(1)
                    self.assertEqual(
                        [s.channel._covered_pages[7] for s in pair.stages], [0, 0]
                    )
                self._asks(pair, 7, pair.stages)
                self.assertEqual(self._held(pair), [True, True])
                self._recalled(pair, len(SESSION))

    def test_a_prefix_the_prefill_holds_half_of_is_pulled(self):
        """Covered to page 8, offered 16: the offer adds pages, so it goes
        through the votes as before the filter."""
        pair = _Pair(self)
        self._stored_on_the_decode(pair)
        for stage in pair.stages:
            stage.cache.evict_host(len(SESSION), FULL)
            insert_tokens(stage.cache, stage.allocator, SESSION[:8])
        self._returns(pair)
        pair.ring_step(1)
        self.assertEqual([s.channel._covered_pages[7] for s in pair.stages], [8, 8])
        self._asks(pair, 7, pair.stages)
        self.assertEqual(self._held(pair), [True, True])
        self._recalled(pair, len(SESSION))


class TestStagesWhoseTreesAreOutOfStep(_PairCase):
    def test_no_stage_pulls_and_the_timeout_lets_the_room_go(self):
        """Not a state the engine runs in: the stages' trees move in step.
        Forced here, the stage that lost the prefix keeps the offer and the
        other drops it; no vote completes, so nothing is pulled, inserted or
        pinned on either, and the room leaves at the channel's timeout."""
        pair = _Pair(self)
        self._stored_on_the_decode(pair)
        pair.stages[1].cache.evict_host(len(SESSION), FULL)
        used = [stage.host.used for stage in pair.stages]
        self._returns(pair)
        self._asks(pair, 7, pair.stages)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertEqual(self._held(pair), [False, True])
        self.assertEqual(self._filtered(pair), [1, 0])
        self.assertNotIn((0, ["rid-7"]), pair.popped)
        for stage, was in zip(pair.stages, used):
            stats = stage.extension.workers.recall.stats
            self.assertFalse(any(stats.values()), stats)
            self.assertEqual(stage.extension.recall._pulls, {})
            self.assertEqual(stage.host.used, was)
            self.assertEqual(stage.host.transfer.reads, {})
        # The recall's own timeout, as for any recall that makes no progress.
        pair.stages[1].mgr.bootstrap_timeout = 0
        self._leaves(pair)
        self._nothing_left(pair, timed_out=(1,))


class TestAHybridModel(_PairCase):
    """The offer of a hybrid model names the window that ends where it ends;
    a covered one is dropped whole and no window page moves."""

    PAGE = HYBRID_PAGE
    WINDOW = 2 * HYBRID_PAGE

    def _stored_and_returning(self):
        """A session of four pages, held in host RAM with the window at its
        end and stored on the decode, returns one page longer as room 7."""
        page, window = self.PAGE, self.WINDOW
        pair = _Pair(self, lambda: hybrid_cache(window=window), page_size=page)
        session = list(range(4 * page))
        leaves = []
        for stage in pair.stages:
            node, _ = radix_host_ops.insert_host_prefix(
                stage.cache,
                RadixKey(array("q", session)),
                stage.host.alloc(len(session)),
                page,
                swa_indices=stage.swa_host.alloc(window),
            )
            leaves.append(stage.cache.tree_core.node_by_id(node))
            stage.scheduler.waiting_queue.append("serving")
        pair.request(1, session)
        pair.decode_asks_for(1)
        pair.ring_step(2 * LAG + 4, ready={"rid-1"})
        pair.decode_step()
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        store = pair.decode.extension.landing.store
        self.assertEqual((store.used_pages, store.used_windows), (4, 1))
        tokens = session + list(range(1000, 1000 + page))
        pair.request(7, tokens)
        pair.decode.queue.queue.append(SimpleNamespace(bootstrap_room=7))
        pair.decode_offers(7, tokens[: 4 * page])
        fields = pair.decode.mgr.dram_offload_channel.pipeline_consumer_fields(7)
        self.assertEqual((len(fields["offer"]), len(fields["offer_window"])), (4, 2))
        return pair, leaves

    def test_a_covered_offer_with_its_window_is_dropped(self):
        pair, _ = self._stored_and_returning()
        landing = pair.decode.extension.landing
        used = [(stage.host.used, stage.swa_host.used) for stage in pair.stages]
        self._asks(pair, 7, pair.stages)
        pair.ring_step(1, ready={"rid-7"})
        self.assertEqual(self._held(pair), [False, False])
        self.assertEqual(self._filtered(pair), [1, 1])
        for index, (stage, was) in enumerate(zip(pair.stages, used)):
            self.assertEqual((stage.host.used, stage.swa_host.used), was)
            self.assertEqual(stage.swa_host.transfer.reads, {})
            # The decode registered no page for a pull.
            for swa in (False, True):
                pool = landing._pools.transfer(index, swa=swa)
                self.assertEqual(pool.registrations, {})
        self._leaves(pair)
        self._nothing_left(pair)
        self.assertEqual((landing.store.used_pages, landing.store.used_windows), (4, 1))

    def test_full_pages_without_their_window_do_not_cover_the_offer(self):
        """The prefill holds every full page of the offered prefix and lost
        the window that ends there: the request cannot resume at that length
        by itself, so the offer is not dropped and the recall brings the full
        pages and the window, as before."""
        pair, leaves = self._stored_and_returning()
        for stage, leaf in zip(pair.stages, leaves):
            data = leaf.component_data[ComponentType.SWA]
            stage.cache.components[ComponentType.SWA].free_host_values(
                [data.host_value]
            )
            data.host_value = None
        pair.ring_step(1)
        self.assertEqual([s.channel._covered_pages[7] for s in pair.stages], [0, 0])
        self._asks(pair, 7, pair.stages)
        self.assertEqual(self._held(pair), [True, True])
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertEqual(self._filtered(pair), [0, 0])
        for stage in pair.stages:
            self.assertEqual(
                sorted(stage.extension.recall._pulls[7].read_ids), ["7#px", "7#pxs"]
            )
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 1)
            self.assertEqual(stage.swa_host.used, self.WINDOW)
        self._left_bootstrap(pair)


def ops_module():
    from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

    return stage_prefill_ops


if __name__ == "__main__":
    unittest.main()
