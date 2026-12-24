"""Host pull-serve API and completion ownership at the native Raiden boundary."""

from __future__ import annotations

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from parameterized import parameterized

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import raiden_transfer
from sglang_tpu.raiden_transfer import RaidenKVTransfer
from sglang_tpu.testing.decode_dram_offload import (
    RaidenHostTransferFixture,
    native_report,
)

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestRaidenHostTransfer(RaidenHostTransferFixture, CustomTestCase):
    def test_host_domains_and_named_landings_reach_native_api(self) -> None:
        """The native API defaults to device DMA; the wrapper always names
        the host memory domain."""
        self.transfer.register_read("send", 11, [1, 3])
        self.assertEqual(self.native.registered, ("send", 11, [1, 3], "host"))
        self.transfer.start_read("recv", 12, "10.0.0.2:9000", [1, 3], [5, 6])
        self.assertEqual(
            self.native.started,
            ("recv", 12, "10.0.0.2:9000", [1, 3], [5, 6], "host", 4),
        )
        self.assertIsNone(self.transfer.poll_transfer("send"))
        self.assertIsNone(self.transfer.poll_transfer("recv"))

    def test_withdrawn_read_expires_without_a_failure_line(self) -> None:
        """A registration no peer will start expires at raiden's deadline; that
        report must not be logged as a failed transfer, while another read's
        failure in the same report still is."""
        self.transfer.register_read("7#px", 11, [1])
        self.transfer.register_read("8#px", 12, [2])
        self.transfer.withdraw_read("7#px")
        self.native.reports.append(native_report(failed=["7#px", "8#px"]))
        with self.assertLogs(raiden_transfer.logger, level="INFO") as logs:
            self.assertEqual(self.transfer.poll_transfer("8#px"), "failed")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("8#px", logs.output[0])
        self.assertNotIn("7#px", self.transfer._host_transfers)
        self.assertEqual(self.transfer._withdrawn, set())

    def test_withdrawn_read_the_peer_did_pull_is_logged(self) -> None:
        """A peer that reads pages it had given up may have read pages that
        were handed out again; the report is the only trace of it."""
        self.transfer.register_read("7#px", 11, [1])
        self.transfer.register_read("8#px", 12, [2])
        self.transfer.withdraw_read("7#px")
        self.native.reports.append(native_report(sent=["7#px"]))
        with self.assertLogs(raiden_transfer.logger, level="WARNING") as logs:
            self.assertIsNone(self.transfer.poll_transfer("8#px"))
        self.assertIn("7#px", logs.output[0])
        self.assertNotIn("7#px", self.transfer._host_transfers)

    def test_victim_listener_uses_existing_pool_and_positive_port(self) -> None:
        """Zero disables host pull-serve in the native Python constructor."""
        calls = []

        def manager_factory(caches, **kwargs):
            calls.append((caches, kwargs))
            return self.native

        native_module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        native_module.KVCacheManager = manager_factory
        buffer = SimpleNamespace(shape=(8, 4), nbytes=64)
        pool = SimpleNamespace(
            layer_num=1,
            start_layer=0,
            page_size=64,
            page_buffers=lambda: [buffer],
        )
        with (
            patch.dict(sys.modules, {native_module.__name__: native_module}),
            patch.dict(
                "os.environ", {"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "1"}
            ),
            patch(
                "sglang_tpu.raiden_transfer.host_control_port_candidates",
                lambda: iter([12345]),
            ),
        ):
            transfer = RaidenKVTransfer(pool, num_host_pages=8)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0][0][0], buffer)
        self.assertEqual(calls[0][1]["host_blocks_to_allocate"], 8)
        self.assertEqual(calls[0][1]["local_control_port"], 12345)
        self.assertEqual(calls[0][1]["parallelism"], 4)
        self.assertGreater(calls[0][1]["timeout_s"], 0)
        self.assertEqual(transfer.host_control_address("10.0.0.2"), "10.0.0.2:12345")

    def test_dram_offload_parallelism_env_overrides_host_transfer_only(self) -> None:
        """SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM caps host DRAM offload
        RDMA threads without throttling KVCacheManager local H2D/D2H transfers."""
        calls = []

        def manager_factory(caches, **kwargs):
            calls.append(kwargs)
            return self.native

        native_module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        native_module.KVCacheManager = manager_factory
        buffer = SimpleNamespace(shape=(8, 4), nbytes=64)
        pool = SimpleNamespace(
            layer_num=1,
            start_layer=0,
            page_size=64,
            page_buffers=lambda: [buffer],
        )
        with (
            patch.dict(sys.modules, {native_module.__name__: native_module}),
            patch.dict(
                "os.environ",
                {
                    "SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM": "8",
                    "SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM": "1",
                },
            ),
        ):
            transfer = RaidenKVTransfer(pool, num_host_pages=8)
            transfer.start_read("recv", 12, "10.0.0.2:9000", [1, 3], [5, 6])
        self.assertEqual(calls[0]["parallelism"], 8)
        self.assertEqual(
            self.native.started,
            ("recv", 12, "10.0.0.2:9000", [1, 3], [5, 6], "host", 1),
        )


class TestHostControlPortRace(RaidenHostTransferFixture, CustomTestCase):
    """The native constructor binds the host pool's control port; a port picked
    as free can be taken by then. The engine tries the next candidate instead
    of dying at start (seen live: StartControlServer failed to bind)."""

    def _build(self, candidates, taken=(), fail=None):
        calls = []
        taken = set(taken)

        def manager_factory(caches, **kwargs):
            port = kwargs["local_control_port"]
            calls.append(port)
            if port in taken:
                raise RuntimeError(
                    "INTERNAL: StartControlServer: Failed to bind gRPC control "
                    f"server on [::]:{port}"
                )
            if fail is not None and port == fail:
                raise RuntimeError("something else")
            return self.native

        native_module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        native_module.KVCacheManager = manager_factory
        buffer = SimpleNamespace(shape=(8, 4), nbytes=64)
        pool = SimpleNamespace(
            layer_num=1, start_layer=0, page_size=64, page_buffers=lambda: [buffer]
        )
        with (
            patch.dict(sys.modules, {native_module.__name__: native_module}),
            patch.dict(
                "os.environ", {"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "1"}
            ),
            patch(
                "sglang_tpu.raiden_transfer.host_control_port_candidates",
                lambda: iter(candidates),
            ),
        ):
            transfer = RaidenKVTransfer(pool, num_host_pages=8)
        return transfer, calls

    def test_a_taken_port_is_skipped_for_the_next_candidate(self) -> None:
        transfer, calls = self._build([31384, 40001], taken={31384})
        self.assertEqual(calls, [31384, 40001])
        self.assertEqual(transfer.host_control_address("10.0.0.2"), "10.0.0.2:40001")

    def test_every_candidate_taken_names_them(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"tried \[1, 2\]"):
            self._build([1, 2], taken={1, 2})

    def test_other_constructor_errors_propagate(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "something else"):
            self._build([1, 2], fail=1)

    def test_candidates_start_above_the_raiden_kv_ports_then_free_ports(self) -> None:
        with (
            patch(
                "sglang_tpu.raiden_transfer.get_free_port", side_effect=[50001, 50002]
            ),
            patch(
                "sglang_tpu.raiden_transfer.get_tensor_model_parallel_rank",
                return_value=3,
            ),
            patch.object(raiden_transfer, "_host_pools_built", 0),
        ):
            ports = list(raiden_transfer.host_control_port_candidates())
        base = 31000 + raiden_transfer.HOST_POOL_CONTROL_PORT_OFFSET
        stride = raiden_transfer.HOST_POOLS_PER_RANK
        self.assertEqual(stride, 3)
        self.assertEqual(ports, [base + 3 * stride, 50001, 50002])
        self.assertGreater(ports[0], 31000 + 8 * 6)
        self.assertLess(base + 7 * stride + (stride - 1), 32768)

    def test_each_host_pool_of_a_rank_gets_its_own_port(self) -> None:
        """The native server binds a port another manager of the process already
        serves; a hybrid model's full, window, and draft-window pools must not
        share one."""
        with (
            patch("sglang_tpu.raiden_transfer.get_free_port", return_value=50001),
            patch(
                "sglang_tpu.raiden_transfer.get_tensor_model_parallel_rank",
                return_value=1,
            ),
            patch.object(raiden_transfer, "_host_pools_built", 0),
        ):
            firsts = [
                next(raiden_transfer.host_control_port_candidates()) for _ in range(4)
            ]
        base = 31000 + raiden_transfer.HOST_POOL_CONTROL_PORT_OFFSET
        self.assertEqual(firsts, [base + 3, base + 4, base + 5, 50001])

    @parameterized.expand(
        [
            ("pp0_tp0", 0, 8, 0, 1, 0),
            ("pp3_tp0", 3, 8, 0, 1, 3),
            ("pp7_tp0", 7, 8, 0, 1, 7),
            ("pp2_tp1_tp2", 2, 4, 1, 2, 5),
        ]
    )
    def test_pp_stage_incorporates_pp_rank_in_worker_port(
        self, _name, pp_rank, pp_size, tp_rank, tp_size, expected_worker
    ) -> None:
        """Under PP>1, stages sharing tp_rank=0 receive disjoint host control ports."""
        parallel = SimpleNamespace(pp_rank=pp_rank, pp_size=pp_size, tp_size=tp_size)
        with (
            patch("sglang_tpu.raiden_transfer.get_free_port", return_value=50001),
            patch(
                "sglang_tpu.raiden_transfer.get_tensor_model_parallel_rank",
                return_value=tp_rank,
            ),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(raiden_transfer, "_host_pools_built", 0),
        ):
            port = next(raiden_transfer.host_control_port_candidates())
        base = 31000 + raiden_transfer.HOST_POOL_CONTROL_PORT_OFFSET
        self.assertEqual(
            port, base + expected_worker * raiden_transfer.HOST_POOLS_PER_RANK
        )


# ---- Lower-priority cases: less common paths, wire round trips, wording ----


class TestRaidenHostTransferExtra(RaidenHostTransferFixture, CustomTestCase):
    def test_poll_keeps_other_victims_terminal_reports(self) -> None:
        """Draining a manager for A must not steal B's one-shot completion."""
        self.transfer.register_read("a", 1, [1])
        self.transfer.start_read("b", 2, "peer:9000", [1], [2])
        self.native.reports.append(native_report(sent=["a"], received=["b"]))
        self.assertEqual(self.transfer.poll_transfer("a"), "sent")
        self.assertEqual(self.transfer.poll_transfer("b"), "received")
        self.assertEqual(self.transfer.poll_transfer("a"), "sent")
        self.transfer.forget_transfer("a")
        self.assertNotIn("a", self.transfer._host_transfers)
        self.assertEqual(self.transfer.poll_transfer("b"), "received")

    def test_control_address_uses_advertised_host_and_control_port(self) -> None:
        self.assertEqual(
            self.transfer.host_control_address("10.0.0.2"), "10.0.0.2:12345"
        )
        self.assertEqual(
            self.transfer.host_control_address("2001:db8::1"),
            "[2001:db8::1]:12345",
        )


if __name__ == "__main__":
    unittest.main()
