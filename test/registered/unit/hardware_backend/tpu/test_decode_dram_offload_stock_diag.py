"""Unit tests for the offload's stock diagnostic (sglang/srt/disaggregation/dram_offload_diag.py).

The walk counts the Full-KV tokens of a cache tree by where they are held
(device only, host only, both) and, on a prefill, the tokens of paths a decode
also holds. Fake tree nodes: the walk reads ``children``, ``key.token_ids``,
``evicted``, ``backuped`` and ``last_access_time`` only.
"""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation import dram_offload_diag as diag
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import prefill_dram_prefix_puller
from sglang_tpu.testing.decode_dram_offload import (
    DecodeReceiverFixture,
    PrefillPusherFixture,
    root_node,
)

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_SWITCH = {"SGLANG_DRAM_OFFLOAD_STOCK_DIAG": "1"}


def _node(tokens, *, device, host, children=(), used_at=None):
    """``tokens``: the node's token ids, or how many it has."""
    return SimpleNamespace(
        key=SimpleNamespace(
            token_ids=[0] * tokens if isinstance(tokens, int) else tokens
        ),
        evicted=not device,
        backuped=host,
        last_access_time=used_at,
        children={i: child for i, child in enumerate(children)},
    )


def _root(*children):
    return SimpleNamespace(key=None, children=dict(enumerate(children)))


def _scheduler(cache, extension=None):
    cache.cache_controller.decode_dram_extension = extension
    return SimpleNamespace(tree_cache=cache)


def _plan(*, started):
    return prefill_dram_prefix_puller.DramPrefixPullPlan(
        first_page=0,
        num_pages=1,
        remote=[0],
        have_indices=None,
        locks=[],
        started=started,
    )


class TestTreeStock(CustomTestCase):
    def test_tokens_are_counted_by_where_they_are_held(self):
        leaf_host = _node(300, device=False, host=True)
        leaf_both = _node(50, device=True, host=True)
        trunk = _node(100, device=True, host=False, children=(leaf_host, leaf_both))
        dropped = _node(7, device=False, host=False)
        stock = diag.tree_stock(_root(trunk, dropped))
        self.assertEqual(
            stock,
            {
                "nodes": 4,
                "device_only": 100,
                "host_only": 300,
                "both": 50,
                "neither": 7,
            },
        )

    def test_paths_a_decode_holds_are_counted_per_kind(self):
        on_decode = _node(300, device=False, host=True)
        on_decode_too = _node(50, device=True, host=True)
        forgotten = _node(20, device=True, host=False)
        trunk = _node(100, device=True, host=False, children=(on_decode, on_decode_too))

        class _Held(dict):
            """Keyed by identity, as the pusher's weak dictionary is."""

            def get(self, node, default=None):
                return super().get(id(node), default)

        held_by = _Held(
            {
                id(trunk): {"decode-0": 100},
                id(on_decode): {"decode-0": 400},
                id(on_decode_too): {"decode-0": 150},
                id(forgotten): {},
            }
        )
        stock = diag.tree_stock(_root(trunk, forgotten), held_by)
        self.assertEqual(stock["device_only"], 120)
        self.assertEqual(stock["on_decode_device_only"], 100)
        self.assertEqual(stock["on_decode_host_only"], 300)
        self.assertEqual(stock["on_decode_both"], 50)
        self.assertEqual(stock["on_decode_neither"], 0)


class TestOnAPrefill(PrefillPusherFixture, CustomTestCase):
    """The fixture holds two sessions of eight tokens, evicted to host."""

    def _extension(self, plans=()):
        return SimpleNamespace(
            recall=SimpleNamespace(_plans=dict(enumerate(plans))), push=self.pusher
        )

    def test_the_walk_reads_a_real_tree_and_the_pushers_record(self):
        root = self.cache.tree_core.root_node
        stock = diag.tree_stock(root, self.pusher._held_by)
        self.assertEqual(stock["host_only"], 16)
        self.assertEqual(stock["device_only"] + stock["both"] + stock["neither"], 0)
        self.assertEqual(stock["on_decode_host_only"], 0)

        self.pusher._record_held(root_node(self.cache, self.a[0]), ("10.0.0.1", 5001))
        stock = diag.tree_stock(root, self.pusher._held_by)
        self.assertEqual(stock["host_only"], 16)
        self.assertEqual(stock["on_decode_host_only"], 8)

    def test_the_scheduler_loop_prints_the_stock_with_the_switch_on(self):
        scheduler = _scheduler(self.cache, self._extension())
        with patch.dict("os.environ", _SWITCH):
            with self.assertLogs(diag.logger, level="INFO") as logs:
                diag.log_dram_offload_diag(scheduler, diag._State())
        line = next(out for out in logs.output if "[dram-offload] stock" in out)
        self.assertIn(" host_only=16 ", line)
        self.assertIn(" on_decode_host_only=0 ", line)
        self.assertNotIn("failed", line)

    def test_recalls_and_pushes_in_flight_are_counted(self):
        extension = self._extension([_plan(started=True), _plan(started=False)])
        self.assertEqual(
            diag._in_flight(extension), {"pull": 2, "pull_read": 1, "push": 0}
        )
        self.offer_once()
        self.assertEqual(diag._in_flight(extension)["push"], 1)


class TestOnADecode(DecodeReceiverFixture, CustomTestCase):
    def test_landings_and_offers_in_flight_are_counted(self):
        extension = SimpleNamespace(
            landing=self.receiver, source=SimpleNamespace(offers={7: [], 8: []})
        )
        self.assertEqual(diag._in_flight(extension), {"landing": 0, "offer": 2})
        self.granted()
        self.assertEqual(diag._in_flight(extension), {"landing": 1, "offer": 2})

    def test_nothing_is_in_flight_without_the_offload(self):
        self.assertEqual(diag._in_flight(None), {})


class TestPageSample(CustomTestCase):
    def test_a_page_has_the_same_hash_however_the_path_is_split(self):
        tokens = list(range(48))
        whole = _root(_node(tokens, device=True, host=False))
        split = _root(
            _node(
                tokens[:16],
                device=True,
                host=True,
                children=(_node(tokens[16:], device=False, host=True),),
            )
        )
        one = diag.page_sample(whole, 16, 1)
        two = diag.page_sample(split, 16, 1)
        self.assertEqual([page[-2:] for page in one], ["d-", "d-", "d-"])
        self.assertEqual([page[-2:] for page in two], ["b-", "h-", "h-"])
        self.assertEqual([page[:-2] for page in one], [page[:-2] for page in two])
        self.assertEqual(len({page[:-2] for page in one}), 3)

    def test_pages_of_different_paths_differ_and_a_sample_is_a_subset(self):
        shared = list(range(16))
        root = _root(
            _node(
                shared,
                device=True,
                host=False,
                children=(
                    _node(list(range(100, 132)), device=True, host=False),
                    _node(list(range(200, 232)), device=False, host=True),
                ),
            )
        )
        pages = diag.page_sample(root, 16, 1)
        self.assertEqual(len(pages), 5)
        self.assertEqual(len({page[:-2] for page in pages}), 5)
        self.assertLessEqual(set(diag.page_sample(root, 16, 2)), set(pages))

    def test_a_node_that_ends_inside_a_page_carries_into_its_child(self):
        tokens = list(range(32))
        whole = _root(_node(tokens, device=True, host=False))
        ragged = _root(
            _node(
                tokens[:10],
                device=True,
                host=False,
                children=(_node(tokens[10:], device=True, host=False),),
            )
        )
        self.assertEqual(
            diag.page_sample(whole, 16, 1), diag.page_sample(ragged, 16, 1)
        )

    def test_a_page_carries_its_nodes_rank_in_the_order_of_last_use(self):
        # Ten nodes of one page each, stamped by a counter (any spacing), and
        # one marked as the next victim: the oldest is "9", the newest "0".
        stamps = (3.0, 4.0, 10.0, 11.0, 12.0, 500.0, 501.0, 502.0, 9000.0, 9001.0)
        root = _root(
            *(
                _node([i] * 16, device=False, host=True, used_at=stamp)
                for i, stamp in enumerate(stamps)
            ),
            _node([99] * 16, device=False, host=True, used_at=-1.0e15),
        )
        bounds = diag.recency_bounds(root)
        self.assertEqual(bounds, list(stamps[:9]))
        pages = diag.page_sample(root, 16, 1, bounds)
        self.assertEqual(
            sorted(page[-2:] for page in pages),
            ["h" + str(i) for i in range(10)] + ["hv"],
        )

    def test_the_rank_is_by_tokens_not_by_nodes(self):
        # The oldest node holds 80 of 100 tokens: it fills the eight oldest
        # tenths, so its pages are "9" and the two young nodes are "1" and "0".
        root = _root(
            _node([1] * 80, device=False, host=True, used_at=1.0),
            _node([2] * 10, device=False, host=True, used_at=2.0),
            _node([3] * 10, device=False, host=True, used_at=3.0),
        )
        bounds = diag.recency_bounds(root)
        self.assertEqual(bounds, [1.0] * 8 + [2.0])
        pages = diag.page_sample(root, 10, 1, bounds)
        self.assertEqual(sorted(page[-1] for page in pages), ["0", "1"] + ["9"] * 8)

    def test_a_tree_without_stamps_has_no_bounds_and_unknown_ranks(self):
        root = _root(_node(16, device=True, host=False))
        self.assertEqual(diag.recency_bounds(root), [])
        self.assertEqual([p[-1] for p in diag.page_sample(root, 16, 1)], ["-"])


class TestProcessMemory(CustomTestCase):
    def _status(self, text):
        handle = tempfile.NamedTemporaryFile("w", suffix=".status")
        self.addCleanup(handle.close)
        handle.write(text)
        handle.flush()
        return handle.name

    def test_the_resident_kinds_in_mib(self):
        path = self._status(
            "Name:\tpython\nVmRSS:\t 4096000 kB\nRssAnon:\t 2048000 kB\n"
            "RssFile:\t    1024 kB\nRssShmem:\t 3072000 kB\nThreads:\t8\n"
        )
        self.assertEqual(
            diag.process_memory_mb(path),
            {"rss_anon_mb": 2000, "rss_file_mb": 1, "rss_shmem_mb": 3000},
        )

    def test_a_missing_file_gives_nothing(self):
        self.assertEqual(diag.process_memory_mb("/nonexistent/status"), {})

    def test_a_line_without_a_number_gives_nothing(self):
        self.assertEqual(diag.process_memory_mb(self._status("RssAnon:\n")), {})


class TestLogDiag(CustomTestCase):
    def setUp(self):
        self.cache = SimpleNamespace(
            tree_core=SimpleNamespace(
                root_node=_root(_node(64, device=True, host=True)), page_size=16
            ),
            cache_controller=SimpleNamespace(
                mem_pool_host=SimpleNamespace(available_size=lambda: 4096)
            ),
        )
        self.scheduler = _scheduler(self.cache)
        self.state = diag._State()

    def _at(self, minute, seconds=0):
        return patch.object(diag.time, "time", return_value=minute * 60 + seconds)

    def _log(self):
        diag.log_dram_offload_diag(self.scheduler, self.state)

    def test_off_without_the_switch(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertNoLogs(diag.logger, level="INFO"):
                self._log()
        self.assertIsNone(self.state.at)

    def test_a_cache_without_a_host_tier_is_skipped(self):
        scheduler = SimpleNamespace(tree_cache=SimpleNamespace())
        with patch.dict("os.environ", _SWITCH):
            with self.assertNoLogs(diag.logger, level="INFO"):
                diag.log_dram_offload_diag(scheduler, self.state)
        self.assertTrue(self.state.enabled)

    def test_one_line_in_each_wall_clock_minute(self):
        with patch.dict("os.environ", _SWITCH):
            with self._at(1001), self.assertLogs(diag.logger, level="INFO") as logs:
                self._log()
            with self._at(1001, 59), self.assertNoLogs(diag.logger, level="INFO"):
                self._log()
            with self._at(1002), self.assertLogs(diag.logger, level="INFO"):
                self._log()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("[dram-offload] stock minute=1001 nodes=1 ", logs.output[0])
        self.assertIn(" both=64 ", logs.output[0])
        self.assertIn(" host_free=4096 ", logs.output[0])

    def test_the_stock_line_carries_the_process_memory(self):
        memory = {"rss_anon_mb": 7, "rss_shmem_mb": 9}
        with patch.dict("os.environ", _SWITCH):
            with patch.object(diag, "process_memory_mb", return_value=memory):
                with self._at(1001), self.assertLogs(diag.logger, "INFO") as logs:
                    self._log()
        self.assertTrue(logs.output[0].endswith(" rss_anon_mb=7 rss_shmem_mb=9"))

    def test_every_fifth_minute_also_prints_the_page_sample(self):
        with patch.dict("os.environ", _SWITCH):
            with patch.object(diag, "_PAGE_SAMPLE", 1), self._at(1000):
                with self.assertLogs(diag.logger, level="INFO") as logs:
                    self._log()
        self.assertEqual(len(logs.output), 2)
        pages = logs.output[1].split("[dram-offload] pages minute=1000 one_in=1 ")[1]
        self.assertEqual(pages.split()[1], "rank=tenths")
        self.assertEqual([page[-2] for page in pages.split()[2:]], ["b"] * 4)

    def test_the_time_transfers_are_in_flight_is_summed_between_calls(self):
        extension = SimpleNamespace(
            recall=SimpleNamespace(
                _plans={1: _plan(started=True), 2: _plan(started=False)}
            ),
            push=SimpleNamespace(_pushes={1: object()}, _held_by=None),
        )
        scheduler = _scheduler(self.cache, extension)
        now = [100.0]
        with patch.dict("os.environ", _SWITCH):
            with patch.object(diag.time, "monotonic", lambda: now[0]):
                with self._at(1001), self.assertLogs(diag.logger, level="INFO"):
                    diag.log_dram_offload_diag(scheduler, self.state)
                now[0] = 103.0
                with (
                    self._at(1002),
                    self.assertLogs(diag.logger, level="INFO") as logs,
                ):
                    diag.log_dram_offload_diag(scheduler, self.state)
        self.assertEqual(
            self.state.in_flight_s, {"pull": 6.0, "pull_read": 3.0, "push": 3.0}
        )
        self.assertIn(" pull_s=6 pull_read_s=3 push_s=3", logs.output[0])

    def test_a_failing_walk_turns_the_diagnostic_off(self):
        broken = SimpleNamespace(
            tree_cache=SimpleNamespace(tree_core=None, cache_controller=object())
        )
        with patch.dict("os.environ", _SWITCH):
            with self._at(1001), self.assertLogs(diag.logger, level="ERROR"):
                diag.log_dram_offload_diag(broken, self.state)
            self.assertFalse(self.state.enabled)
            with self._at(1002), self.assertNoLogs(diag.logger, level="INFO"):
                self._log()


if __name__ == "__main__":
    unittest.main()
