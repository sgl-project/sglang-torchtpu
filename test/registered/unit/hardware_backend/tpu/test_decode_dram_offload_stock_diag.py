"""Unit tests for the offload's stock diagnostic (decode_dram_offload/stock_diag.py).

The walk counts the Full-KV tokens of a cache tree by where they are held
(device only, host only, both) and, on a prefill, the tokens of paths a decode
also holds. Fake tree nodes: the walk reads ``children``, ``key.token_ids``,
``evicted`` and ``backuped`` only.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import stock_diag
from sglang_tpu.testing.decode_dram_offload import PrefillPusherFixture, root_node

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _node(tokens, *, device, host, children=()):
    """``tokens``: the node's token ids, or how many it has."""
    return SimpleNamespace(
        key=SimpleNamespace(
            token_ids=[0] * tokens if isinstance(tokens, int) else tokens
        ),
        evicted=not device,
        backuped=host,
        children={i: child for i, child in enumerate(children)},
    )


def _root(*children):
    return SimpleNamespace(key=None, children=dict(enumerate(children)))


class TestTreeStock(CustomTestCase):
    def test_tokens_are_counted_by_where_they_are_held(self):
        leaf_host = _node(300, device=False, host=True)
        leaf_both = _node(50, device=True, host=True)
        trunk = _node(100, device=True, host=False, children=(leaf_host, leaf_both))
        dropped = _node(7, device=False, host=False)
        stock = stock_diag.tree_stock(_root(trunk, dropped))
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
        stock = stock_diag.tree_stock(_root(trunk, forgotten), held_by)
        self.assertEqual(stock["device_only"], 120)
        self.assertEqual(stock["on_decode_device_only"], 100)
        self.assertEqual(stock["on_decode_host_only"], 300)
        self.assertEqual(stock["on_decode_both"], 50)
        self.assertEqual(stock["on_decode_neither"], 0)


class TestStockOfAUnifiedTree(PrefillPusherFixture, CustomTestCase):
    """The fixture holds two sessions of eight tokens, evicted to host."""

    def test_the_walk_reads_a_real_tree_and_the_pushers_record(self):
        root = self.cache.tree_core.root_node
        stock = stock_diag.tree_stock(root, self.pusher._held_by)
        self.assertEqual(stock["host_only"], 16)
        self.assertEqual(stock["device_only"] + stock["both"] + stock["neither"], 0)
        self.assertEqual(stock["on_decode_host_only"], 0)

        self.pusher._record_held(root_node(self.cache, self.a[0]), ("10.0.0.1", 5001))
        stock = stock_diag.tree_stock(root, self.pusher._held_by)
        self.assertEqual(stock["host_only"], 16)
        self.assertEqual(stock["on_decode_host_only"], 8)

    def test_the_push_loop_prints_the_stock_with_the_switch_on(self):
        with (
            patch.object(stock_diag, "_enabled", None),
            patch.dict("os.environ", {"SGLANG_DRAM_OFFLOAD_STOCK_DIAG": "1"}),
        ):
            with self.assertLogs(stock_diag.logger, level="INFO") as logs:
                self.pusher.advance(serving=False)
        line = next(out for out in logs.output if "[dram-offload] stock" in out)
        self.assertIn(" host_only=16 ", line)
        self.assertNotIn("failed", line)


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
        one = stock_diag.page_sample(whole, 16, one_in=1)
        two = stock_diag.page_sample(split, 16, one_in=1)
        self.assertEqual([page[-1] for page in one], ["d", "d", "d"])
        self.assertEqual([page[-1] for page in two], ["b", "h", "h"])
        self.assertEqual([page[:-1] for page in one], [page[:-1] for page in two])
        self.assertEqual(len({page[:-1] for page in one}), 3)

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
        pages = stock_diag.page_sample(root, 16, one_in=1)
        self.assertEqual(len(pages), 5)
        self.assertEqual(len({page[:-1] for page in pages}), 5)
        self.assertLessEqual(
            set(stock_diag.page_sample(root, 16, one_in=2)), set(pages)
        )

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
            stock_diag.page_sample(whole, 16, one_in=1),
            stock_diag.page_sample(ragged, 16, one_in=1),
        )


class TestLogStock(CustomTestCase):
    def setUp(self):
        self.cache = SimpleNamespace(
            tree_core=SimpleNamespace(
                root_node=_root(_node(64, device=True, host=True)), page_size=16
            ),
            cache_controller=SimpleNamespace(
                mem_pool_host=SimpleNamespace(available_size=lambda: 4096)
            ),
        )
        patcher = patch.object(stock_diag, "_enabled", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _at(self, minute, seconds=0):
        return patch.object(stock_diag.time, "time", return_value=minute * 60 + seconds)

    def test_off_without_the_switch(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertNoLogs(stock_diag.logger, level="INFO"):
                stock_diag.log_stock(self.cache, [0.0])

    def test_one_line_in_each_wall_clock_minute(self):
        last = [0.0]
        with patch.dict("os.environ", {"SGLANG_DRAM_OFFLOAD_STOCK_DIAG": "1"}):
            with (
                self._at(1001),
                self.assertLogs(stock_diag.logger, level="INFO") as logs,
            ):
                stock_diag.log_stock(self.cache, last)
            with self._at(1001, 59), self.assertNoLogs(stock_diag.logger, level="INFO"):
                stock_diag.log_stock(self.cache, last)
            with self._at(1002), self.assertLogs(stock_diag.logger, level="INFO"):
                stock_diag.log_stock(self.cache, last)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("[dram-offload] stock minute=1001 nodes=1 ", logs.output[0])
        self.assertIn(" both=64 ", logs.output[0])
        self.assertIn(" host_free=4096 ", logs.output[0])

    def test_every_fifth_minute_also_prints_the_page_sample(self):
        with patch.dict("os.environ", {"SGLANG_DRAM_OFFLOAD_STOCK_DIAG": "1"}):
            with patch.object(stock_diag, "_PAGE_SAMPLE", 1), self._at(1000):
                with self.assertLogs(stock_diag.logger, level="INFO") as logs:
                    stock_diag.log_stock(self.cache, [0.0])
        self.assertEqual(len(logs.output), 2)
        pages = logs.output[1].split("[dram-offload] pages minute=1000 one_in=1 ")[1]
        self.assertEqual([page[-1] for page in pages.split()[1:]], ["b"] * 4)

    def test_a_failing_walk_turns_the_diagnostic_off(self):
        broken = SimpleNamespace(tree_core=None, cache_controller=None)
        with patch.dict("os.environ", {"SGLANG_DRAM_OFFLOAD_STOCK_DIAG": "1"}):
            with self._at(1001), self.assertLogs(stock_diag.logger, level="ERROR"):
                stock_diag.log_stock(broken, [0.0])
            self.assertFalse(stock_diag._enabled)
            with self._at(1002), self.assertNoLogs(stock_diag.logger, level="INFO"):
                stock_diag.log_stock(self.cache, [0.0])


if __name__ == "__main__":
    unittest.main()
