"""Unit tests for the TPU patch that returns freed host heap pages after warmup."""

import asyncio
import gc
import importlib.util
import logging
import os
import sys
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope
from sglang_tpu import host_heap_trim as tpu
from sglang_tpu import page_cache
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_tpu_ci(est_time=2, suite="stage-a-test-tpu-unit", chips=1)


class _Scheduler:
    def __init__(self, enable_hierarchical_cache=False):
        self.calls = []
        self.enable_hierarchical_cache = enable_hierarchical_cache

    def init_model_worker(self):
        self.init_all_cuda_graphs()
        self.calls.append("sampling warmup")
        return "initialized"

    def init_all_cuda_graphs(self):
        self.calls.append("graphs")
        return "graphs initialized"

    def get_init_info(self):
        self.calls.append("ready")
        return {"status": "ready"}

    def handle_freeze_gc(self, recv_req):
        # Like the core handler: freeze without collecting first.
        self.calls.append(recv_req)
        gc.freeze()
        return "forwarded"


class _Node:
    ref = None


class TestTrimHostHeap(CustomTestCase):
    def test_finds_glibc_and_the_preloaded_tcmalloc(self):
        expected = ["glibc"]
        if "tcmalloc" in os.environ.get("LD_PRELOAD", ""):
            expected = ["tcmalloc", "glibc"]
        self.assertEqual(
            [name for name, _ in tpu._find_releases(tpu._open_process())], expected
        )

    def test_every_release_runs_once_and_rss_is_reported(self):
        tc, libc = MagicMock(), MagicMock()
        with patch.object(tpu, "_RELEASES", (("tcmalloc", tc), ("glibc", libc))):
            result = tpu.trim_host_heap("test")
        tc.assert_called_once_with()
        libc.assert_called_once_with()
        self.assertEqual(result.releases, ("tcmalloc", "glibc"))
        self.assertGreater(result.rss_before, 0)
        self.assertGreater(result.rss_after, 0)
        self.assertGreaterEqual(result.seconds, 0.0)

    def test_property_setter_is_found_only_where_tcmalloc_exports_it(self):
        setter = MagicMock()
        found = tpu._find_set_numeric_property(
            MagicMock(MallocExtension_SetNumericProperty=setter)
        )
        self.assertIs(found, setter)
        self.assertEqual(setter.argtypes, [tpu.ctypes.c_char_p, tpu.ctypes.c_size_t])
        self.assertIs(setter.restype, tpu.ctypes.c_int)
        self.assertIsNone(tpu._find_set_numeric_property(MagicMock(spec=[])))
        self.assertIsNone(tpu._find_set_numeric_property(None))

    @unittest.skipUnless(
        "tcmalloc" in os.environ.get("LD_PRELOAD", ""), "needs a preloaded tcmalloc"
    )
    def test_preloaded_tcmalloc_accepts_the_property(self):
        process = tpu.ctypes.CDLL(None)
        get = process.MallocExtension_GetNumericProperty
        get.argtypes = [
            tpu.ctypes.c_char_p,
            tpu.ctypes.POINTER(tpu.ctypes.c_size_t),
        ]
        get.restype = tpu.ctypes.c_int
        value = tpu.ctypes.c_size_t()
        self.assertTrue(get(tpu._AGGRESSIVE_DECOMMIT, tpu.ctypes.byref(value)))
        original = value.value
        self.addCleanup(tpu._SET_NUMERIC_PROPERTY, tpu._AGGRESSIVE_DECOMMIT, original)
        self.assertTrue(tpu.enable_aggressive_decommit("test"))
        self.assertTrue(get(tpu._AGGRESSIVE_DECOMMIT, tpu.ctypes.byref(value)))
        self.assertEqual(value.value, 1)

    def _enable_with_setter_returning(self, returned):
        setter = MagicMock(return_value=returned)
        with patch.object(tpu, "_SET_NUMERIC_PROPERTY", setter):
            enabled = tpu.enable_aggressive_decommit("test")
        setter.assert_called_once_with(b"tcmalloc.aggressive_memory_decommit", 1)
        return enabled

    def test_aggressive_decommit_sets_the_tcmalloc_property(self):
        self.assertIs(self._enable_with_setter_returning(1), True)

    def test_aggressive_decommit_reports_a_refusal(self):
        self.assertIs(self._enable_with_setter_returning(0), False)

    def test_aggressive_decommit_skipped_without_tcmalloc(self):
        with patch.object(tpu, "_SET_NUMERIC_PROPERTY", None):
            self.assertFalse(tpu.enable_aggressive_decommit("test"))

    def test_skipped_when_the_process_has_no_release_call(self):
        with patch.object(tpu, "_RELEASES", ()):
            self.assertIsNone(tpu.trim_host_heap("test"))

    def test_memory_current_log(self):
        for content, level, message in (
            ("610000000000\n", logging.INFO, "memory.current=610000000000 bytes"),
            ("invalid", logging.WARNING, "memory.current unavailable"),
            (None, logging.WARNING, "memory.current unavailable"),
        ):
            with self.subTest(content=content), TemporaryDirectory() as directory:
                path = Path(directory) / "memory.current"
                if content is not None:
                    path.write_text(content)
                with (
                    patch.object(tpu, "_MEMORY_CURRENT", path),
                    self.assertLogs(tpu.logger, level=logging.INFO) as logs,
                ):
                    tpu.log_startup_memory()
                self.assertEqual(len(logs.records), 1)
                self.assertEqual(logs.records[0].levelno, level)
                self.assertIn(message, logs.records[0].getMessage())


class TestInstall(CustomTestCase):
    def setUp(self):
        self.jax = MagicMock()
        enter_scope(self, patch.dict(sys.modules, {"jax": self.jax}))
        enter_scope(self, patch.object(tpu, "_release_cpu_backend"))
        directory = enter_scope(self, TemporaryDirectory())
        self.directory = Path(directory)
        (self.directory / "weights.safetensors").write_bytes(b"payload")
        enter_scope(self, get_context().override_server_args(model_path=directory))
        self.group = MagicMock(local_rank=0)
        enter_scope(self, get_parallel().override(world_group=self.group))
        self.join_writers = enter_scope(
            self, patch.object(page_cache, "resolve_compilations", MagicMock())
        )
        enter_scope(self, patch.object(page_cache, "_checkpoint_release", None))
        self.advise = enter_scope(self, patch.object(page_cache.os, "posix_fadvise"))
        enter_scope(self, tpu_envs.SGLANG_TPU_RELEASE_COMPILE_ARTIFACTS.override(False))
        enter_scope(self, patch.dict(os.environ, {"LOCAL_RANK": "0"}))

        class Scheduler(_Scheduler):
            pass

        self.cls = Scheduler
        tpu.install(scheduler_cls=self.cls)
        self.clear = enter_scope(self, patch.object(tpu.CacheArtifactManager, "clear"))

    def tearDown(self):
        tpu._stop_periodic()
        gc.unfreeze()

    def test_trims_after_the_handler_and_keeps_the_forward(self):
        scheduler = self.cls()
        self.clear.side_effect = lambda: scheduler.calls.append("export records")
        with (
            patch.object(
                tpu.gc, "collect", side_effect=lambda: scheduler.calls.append("collect")
            ),
            patch.object(tpu, "trim_host_heap", side_effect=scheduler.calls.append),
            patch.object(
                self.jax,
                "clear_caches",
                side_effect=lambda: scheduler.calls.append("clear JAX"),
            ),
            patch.object(
                tpu,
                "_release_cpu_backend",
                side_effect=lambda: scheduler.calls.append("CPU backend"),
            ),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(True),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC.override(0),
        ):
            self.assertEqual(scheduler.handle_freeze_gc("req"), "forwarded")
        self.assertEqual(
            scheduler.calls,
            [
                "export records",
                "clear JAX",
                "CPU backend",
                "collect",
                "req",
                "after warmup",
            ],
        )
        self.assertIsNone(tpu._periodic_thread)

    def _freeze_calls(self, *, decommit_enabled):
        calls = []
        with (
            patch.object(tpu, "trim_host_heap", side_effect=calls.append),
            patch.object(
                tpu,
                "enable_aggressive_decommit",
                side_effect=lambda r: calls.append("decommit " + r),
            ),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(True),
            tpu_envs.SGLANG_TPU_MALLOC_DECOMMIT_AFTER_WARMUP_ENABLED.override(
                decommit_enabled
            ),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC.override(0),
        ):
            self.cls().handle_freeze_gc("req")
        gc.unfreeze()
        return calls

    def test_decommit_follows_the_after_warmup_trim_when_enabled(self):
        self.assertEqual(
            self._freeze_calls(decommit_enabled=True),
            ["after warmup", "decommit after warmup"],
        )

    def test_no_decommit_after_warmup_when_disabled(self):
        self.assertEqual(self._freeze_calls(decommit_enabled=False), ["after warmup"])

    def test_collects_cycles_before_the_handler_freezes_them(self):
        # A cycle still tracked when gc.freeze runs is never collected again.
        gc.disable()
        self.addCleanup(gc.enable)
        node = _Node()
        node.ref = node
        alive = weakref.ref(node)
        del node
        with (
            patch.object(tpu, "trim_host_heap"),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(True),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC.override(0),
        ):
            self.cls().handle_freeze_gc("req")
        self.assertIsNone(alive())

    def test_env_turns_startup_compiler_cleanup_and_trim_off(self):
        with (
            patch.object(tpu, "trim_host_heap") as trim,
            patch.object(self.jax, "clear_caches") as clear_jax,
            patch.object(tpu, "_release_cpu_backend") as release_cpu,
            patch.object(tpu.gc, "collect") as collect,
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(False),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC.override(0),
        ):
            scheduler = self.cls()
            scheduler.get_init_info()
            scheduler.handle_freeze_gc("req")
        trim.assert_not_called()
        self.clear.assert_not_called()
        clear_jax.assert_not_called()
        release_cpu.assert_not_called()
        collect.assert_not_called()
        self.advise.assert_called_once()

    def test_failed_cache_save_does_not_clear_records_or_freeze(self):
        scheduler = self.cls()
        with patch.object(
            page_cache,
            "resolve_compilations",
            side_effect=RuntimeError("cache save failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "cache save failed"):
                scheduler.handle_freeze_gc("req")
        self.clear.assert_not_called()
        self.assertEqual(scheduler.calls, [])

    def test_install_wraps_once(self):
        wrapped = self.cls.handle_freeze_gc
        wrapped_init_info = self.cls.get_init_info
        wrapped_graphs = self.cls.init_all_cuda_graphs
        wrapped_worker = self.cls.init_model_worker
        tpu.install(scheduler_cls=self.cls)
        self.assertIs(self.cls.handle_freeze_gc, wrapped)
        self.assertIs(self.cls.get_init_info, wrapped_init_info)
        self.assertIs(self.cls.init_all_cuda_graphs, wrapped_graphs)
        self.assertIs(self.cls.init_model_worker, wrapped_worker)

    def test_hicache_waits_for_cleanup_without_freezing_gc(self):
        scheduler = self.cls(enable_hierarchical_cache=True)
        gc.disable()
        self.addCleanup(gc.enable)
        node = _Node()
        node.ref = node
        alive = weakref.ref(node)
        del node
        self.group.barrier.side_effect = lambda: scheduler.calls.append("barrier")
        with (
            patch.object(tpu, "start_checkpoint_page_cache_release"),
            patch.object(
                tpu,
                "release_startup_page_cache",
                side_effect=lambda **_: scheduler.calls.append("files"),
            ) as release_files,
            patch.object(self.jax, "clear_caches"),
            patch.object(tpu, "trim_host_heap", side_effect=scheduler.calls.append),
            patch.object(tpu.gc, "freeze") as freeze,
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(True),
        ):
            self.assertEqual(scheduler.init_model_worker(), "initialized")
            scheduler.calls.append("allocate HiCache")
        self.assertIsNone(alive())
        freeze.assert_not_called()
        release_files.assert_called_once_with(
            include_checkpoints=True, synchronize=True
        )
        self.clear.assert_called_once_with()
        self.assertEqual(
            scheduler.calls,
            [
                "graphs",
                "sampling warmup",
                "files",
                "before HiCache",
                "barrier",
                "allocate HiCache",
            ],
        )

    def test_early_cleanup_only_runs_for_hicache_and_propagates_failures(self):
        with (
            patch.object(tpu, "start_checkpoint_page_cache_release"),
            patch.object(
                tpu,
                "release_before_hicache",
                side_effect=RuntimeError("cache save failed"),
            ) as cleanup,
        ):
            self.assertEqual(self.cls().init_model_worker(), "initialized")
            cleanup.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "cache save failed"):
                self.cls(enable_hierarchical_cache=True).init_model_worker()
        self.clear.assert_not_called()

    def test_freeze_world_barrier_only_when_ranks_get_the_freeze_together(self):
        # PP stages dispatch the freeze in different loop iterations; under
        # attention-DP local control broadcast each DP group gets its own.
        attn_dp = {"tp_size": 2, "attn_dp_size": 2, "moe_ep_size": 2}
        for overrides, synchronized in (
            ({}, True),
            (attn_dp, True),
            ({"enable_dp_attention_local_control_broadcast": True}, True),
            ({"pp_size": 2}, False),
            (
                {**attn_dp, "enable_dp_attention_local_control_broadcast": True},
                False,
            ),
            (
                {
                    **attn_dp,
                    "enable_dp_attention_local_control_broadcast": True,
                    "dwdp_size": 2,
                },
                True,
            ),
        ):
            with (
                self.subTest(**overrides),
                get_parallel().override(**overrides),
                patch.object(page_cache, "release_compile_artifacts") as release,
                patch.object(tpu, "trim_host_heap"),
                tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(False),
                tpu_envs.SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC.override(0),
            ):
                self.group.barrier.reset_mock()
                self.assertEqual(self.cls().handle_freeze_gc("req"), "forwarded")
                gc.unfreeze()
                # One barrier before file cleanup, one after the handler.
                self.assertEqual(self.group.barrier.call_count, 2 * synchronized)
                self.advise.assert_not_called()
                release.assert_called_once_with(native_only=not synchronized)

    def test_startup_releases_files_without_a_freeze_request(self):
        scheduler = self.cls()
        self.assertEqual(scheduler.get_init_info(), {"status": "ready"})
        self.advise.assert_called_once()
        self.assertEqual(scheduler.calls, ["ready"])

    def test_startup_phases_release_checkpoints_once(self):
        cache_root = self.directory / "compiler"
        active = cache_root / "active"
        active.mkdir(parents=True)
        artifact = active / "graph.bin"
        artifact.write_bytes(b"initial warmup")
        checkpoint_inode = (self.directory / "weights.safetensors").stat().st_ino
        for mode, hicache, pp_size in (
            ("serial", False, 1),
            ("overlap", False, 1),
            ("serial", True, 1),
            ("overlap", True, 1),
            ("serial", True, 2),
            ("overlap", True, 2),
        ):
            with (
                self.subTest(mode=mode, hicache=hicache, pp_size=pp_size),
                get_context().override_server_args(
                    model_path=str(self.directory), startup_weight_load_mode=mode
                ),
                get_parallel().override(pp_size=pp_size),
                tpu_envs.SGLANG_TPU_RELEASE_COMPILE_ARTIFACTS.override(True),
                tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(False),
                tpu_envs.SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC.override(0),
                patch.object(page_cache, "_CACHE_ROOT", cache_root),
                patch.object(page_cache, "_filesystem_type", return_value="ext4"),
                patch.dict(
                    os.environ,
                    {
                        "TORCH_TPU_TIER2_COMPILATION_CACHE": "active",
                        "TORCHINDUCTOR_CACHE_DIR": "",
                        "JAX_COMPILATION_CACHE_DIR": "",
                    },
                ),
            ):
                advised = []
                self.advise.side_effect = lambda fd, *_: advised.append(
                    os.fstat(fd).st_ino
                )
                self.join_writers.reset_mock()
                self.group.barrier.reset_mock()
                scheduler = self.cls(enable_hierarchical_cache=hicache)
                self.assertEqual(scheduler.init_model_worker(), "initialized")
                # Preserve checkpoint-reader and compiler-writer barriers;
                # only the final early-cleanup barrier is skipped under PP.
                self.assertEqual(
                    self.group.barrier.call_count,
                    1 + int(hicache) + int(hicache and pp_size == 1),
                )
                initial_cleanups = 2 if hicache else 1
                self.assertEqual(scheduler.get_init_info(), {"status": "ready"})
                self.assertEqual(advised.count(checkpoint_inode), 1)
                self.assertEqual(
                    advised.count(artifact.stat().st_ino), initial_cleanups
                )
                artifact.write_bytes(b"HTTP warmup")
                self.group.barrier.reset_mock()
                self.assertEqual(scheduler.handle_freeze_gc("req"), "forwarded")
                self.assertEqual(
                    self.group.barrier.call_count, 2 if pp_size == 1 else 0
                )
                self.assertEqual(advised.count(checkpoint_inode), 1)
                self.assertEqual(
                    advised.count(artifact.stat().st_ino), initial_cleanups + 1
                )
                self.assertEqual(self.join_writers.call_count, initial_cleanups + 1)
                self.assertEqual(
                    scheduler.calls, ["graphs", "sampling warmup", "ready", "req"]
                )
                self.assertIsNone(page_cache._checkpoint_release)
                gc.unfreeze()

    def test_ready_waits_for_background_checkpoint_advice_and_propagates_errors(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                entered, release, joining = (threading.Event() for _ in range(3))

                def advise(*_):
                    entered.set()
                    self.assertTrue(release.wait(5))
                    if fail:
                        raise OSError("checkpoint advice failed")

                self.advise.side_effect = advise
                self.join_writers.side_effect = lambda _: joining.set()
                scheduler = self.cls()
                scheduler.init_all_cuda_graphs()
                self.assertTrue(entered.wait(5))
                with ThreadPoolExecutor(1) as pool:
                    ready = pool.submit(scheduler.get_init_info)
                    try:
                        self.assertTrue(joining.wait(5))
                        self.assertFalse(ready.done())
                        self.assertEqual(scheduler.calls, ["graphs"])
                    finally:
                        release.set()
                    if fail:
                        with self.assertRaisesRegex(
                            OSError, "checkpoint advice failed"
                        ):
                            ready.result(timeout=5)
                        self.assertEqual(scheduler.calls, ["graphs"])
                    else:
                        self.assertEqual(ready.result(timeout=5), {"status": "ready"})

    def test_startup_cleanup_failure_prevents_ready_handshake(self):
        scheduler = self.cls()
        self.advise.side_effect = OSError("advice failed")
        with self.assertRaisesRegex(OSError, "advice failed"):
            scheduler.get_init_info()
        self.assertEqual(scheduler.calls, [])

    def test_periodic_trim_runs_on_the_configured_interval(self):
        trimmed = threading.Event()
        with (
            patch.object(
                tpu, "trim_host_heap", side_effect=lambda reason: trimmed.set()
            ),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(False),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC.override(0.01),
        ):
            self.cls().handle_freeze_gc("req")
            self.assertTrue(trimmed.wait(2.0))
        self.assertIsNotNone(tpu._periodic_thread)


class TestTokenizerManagerInstall(CustomTestCase):
    def _manager(self, calls):
        class Manager:
            async def freeze_gc(self):
                calls.append("freeze")
                return "frozen"

        return Manager

    def _assert_not_installed(self, *, decommit_enabled, workers):
        manager = self._manager([])
        original = manager.freeze_gc
        with tpu_envs.SGLANG_TPU_MALLOC_DECOMMIT_AFTER_WARMUP_ENABLED.override(
            decommit_enabled
        ):
            installed = tpu.install_tokenizer_manager(
                tokenizer_worker_num=workers, manager_cls=manager
            )
        self.assertFalse(installed)
        self.assertIs(manager.freeze_gc, original)

    # Each case changes one input from the installing one (decommit on, 1 worker).
    def test_not_installed_with_decommit_off(self):
        self._assert_not_installed(decommit_enabled=False, workers=1)

    def test_not_installed_with_several_tokenizer_workers(self):
        self._assert_not_installed(decommit_enabled=True, workers=2)

    def _release_calls(self, *, trim_enabled):
        calls = []
        manager = self._manager(calls)
        with (
            patch.object(tpu, "trim_host_heap", side_effect=calls.append),
            patch.object(
                tpu,
                "enable_aggressive_decommit",
                side_effect=lambda r: calls.append("decommit " + r),
            ),
            tpu_envs.SGLANG_TPU_MALLOC_DECOMMIT_AFTER_WARMUP_ENABLED.override(True),
            tpu_envs.SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED.override(trim_enabled),
        ):
            # Installed twice, the release still runs once per freeze.
            for _ in range(2):
                self.assertTrue(
                    tpu.install_tokenizer_manager(
                        tokenizer_worker_num=1, manager_cls=manager
                    )
                )
            self.assertEqual(asyncio.run(manager().freeze_gc()), "frozen")
        return calls

    def test_releases_after_the_freeze_and_wraps_once(self):
        reason = "tokenizer manager after warmup"
        self.assertEqual(
            self._release_calls(trim_enabled=True),
            ["freeze", reason, "decommit " + reason],
        )

    def test_decommits_without_trim_when_trim_is_off(self):
        self.assertEqual(
            self._release_calls(trim_enabled=False),
            ["freeze", "decommit tokenizer manager after warmup"],
        )

    def test_installed_wrapper_rechecks_the_switch(self):
        calls = []
        manager = self._manager(calls)
        with tpu_envs.SGLANG_TPU_MALLOC_DECOMMIT_AFTER_WARMUP_ENABLED.override(True):
            tpu.install_tokenizer_manager(tokenizer_worker_num=1, manager_cls=manager)
        with (
            patch.object(tpu, "_release_after_warmup") as release,
            tpu_envs.SGLANG_TPU_MALLOC_DECOMMIT_AFTER_WARMUP_ENABLED.override(False),
        ):
            self.assertEqual(asyncio.run(manager().freeze_gc()), "frozen")
        release.assert_not_called()
        self.assertEqual(calls, ["freeze"])


class _Backend:
    def __init__(self, platform):
        self.platform = platform


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestCpuBackendRelease(CustomTestCase):
    def setUp(self):
        from jax._src import xla_bridge

        self.bridge = xla_bridge
        self.tpu_backend = _Backend("tpu")
        enter_scope(
            self,
            patch.object(
                self.bridge,
                "_backends",
                {"cpu": _Backend("cpu"), "tpu": self.tpu_backend},
            ),
        )
        enter_scope(
            self, patch.object(self.bridge, "_default_backend", self.tpu_backend)
        )
        enter_scope(
            self,
            patch.object(
                self.bridge,
                "_get_backend_uncached",
                self.bridge._get_backend_uncached,
            ),
        )
        enter_scope(self, patch.object(tpu, "_jax_get_backend_uncached", None))
        enter_scope(self, self.bridge.config.jax_platforms("tpu,cpu"))
        self.init = enter_scope(
            self,
            patch.object(self.bridge, "_init_backend", side_effect=self.init_backend),
        )
        self.bridge.get_backend.cache_clear()
        self.addCleanup(self.bridge.get_backend.cache_clear)

    def init_backend(self, platform):
        return self.tpu_backend if platform == "tpu" else _Backend(platform)

    def test_release_preserves_tpu_and_recreates_cpu_once(self):
        cpu_ref = weakref.ref(self.bridge.get_backend("cpu"))
        self.assertTrue(tpu._release_cpu_backend())
        gc.collect()
        self.assertIsNone(cpu_ref())
        self.assertIs(self.bridge.get_backend(), self.tpu_backend)
        self.assertIs(self.bridge.get_backend("tpu"), self.tpu_backend)
        self.assertIs(self.bridge.get_backend(self.tpu_backend), self.tpu_backend)
        self.init.assert_not_called()

        cpu = self.bridge.get_backend("cpu")
        self.assertIs(self.bridge.get_backend("cpu"), cpu)
        self.init.assert_called_once_with("cpu")
        wrapper = self.bridge._get_backend_uncached
        self.assertTrue(tpu._release_cpu_backend())
        self.assertIs(self.bridge._get_backend_uncached, wrapper)
        self.assertIsNot(self.bridge.get_backend("cpu"), cpu)
        self.assertEqual(self.init.call_count, 2)

    def test_default_or_absent_cpu_is_preserved_without_initialization(self):
        wrapper = self.bridge._get_backend_uncached
        self.bridge._default_backend = self.bridge._backends["cpu"]
        self.assertFalse(tpu._release_cpu_backend())
        self.assertIs(self.bridge._backends["cpu"], self.bridge._default_backend)
        del self.bridge._backends["cpu"]
        self.assertFalse(tpu._release_cpu_backend())
        self.assertIs(self.bridge._get_backend_uncached, wrapper)
        self.init.assert_not_called()

    def test_empty_registry_uses_normal_backend_initialization(self):
        tpu._release_cpu_backend()
        self.bridge._backends.clear()
        self.bridge._default_backend = None
        self.bridge.get_backend.cache_clear()
        cpu = self.bridge.get_backend("cpu")
        self.assertIs(cpu, self.bridge._backends["cpu"])
        self.assertIs(self.bridge.get_backend(), self.tpu_backend)
        self.assertEqual(self.init.call_count, 2)

    def test_cpu_initialization_failure_propagates_without_losing_tpu(self):
        tpu._release_cpu_backend()
        self.init.side_effect = RuntimeError("CPU initialization failed")
        with self.assertRaisesRegex(RuntimeError, "CPU initialization failed"):
            self.bridge.get_backend("cpu")
        self.assertNotIn("cpu", self.bridge._backends)
        self.assertIs(self.bridge.get_backend("tpu"), self.tpu_backend)


if __name__ == "__main__":
    unittest.main()
