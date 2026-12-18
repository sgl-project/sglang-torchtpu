"""On a PD decode server, KV arriving from prefill is written into
preallocated pages by a DMA that is not ordered against the in-flight forward,
so preallocation must not hand out pages that forward may still write."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.decode import alloc_for_decode_prealloc
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope
from sglang_tpu.allocator_tpu import (
    TpuPagedTokenToKVPoolAllocator,
)
from sglang_tpu.kv_free_fence import install_kv_free_fence
from sglang_tpu.scheduler_extension import TpuSchedulerExtension

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE = 4


def _tpu_allocator(num_pages=4):
    return TpuPagedTokenToKVPoolAllocator(
        size=num_pages * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )


def _generic_allocator():
    return PagedTokenToKVPoolAllocator(
        size=4 * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )


def _pages(locs):
    return set((locs[::PAGE] // PAGE).tolist())


class TestPreallocUnderFence(CustomTestCase):
    def setUp(self):
        self.log = []
        self.allocator = _tpu_allocator()
        self.fence = install_kv_free_fence(
            self.allocator,
            synchronize_device=lambda: self.log.append("device"),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            copies_draft_tail=False,
        )

    def _launch(self):
        self.fence.on_batch_formed()
        self.fence.on_forward_launched(SimpleNamespace(copy_done=None))

    def _prealloc(self, num_pages):
        storage = kv_storage_of(
            ReqToTokenPool(
                size=1,
                max_context_len=4 * PAGE,
                device="cpu",
                enable_memory_saver=False,
            ),
            self.allocator,
        )
        return alloc_for_decode_prealloc(
            storage,
            self.allocator,
            req=SimpleNamespace(kv=ReqKvInfo()),
            fill_len=num_pages * PAGE,
            delta_len=num_pages * PAGE,
            prefix_len=0,
            total_prefix_len=0,
            prefix_indices=None,
            uses_swa_tail=False,
            window_tails={},
        )

    def test_prealloc_waits_for_the_in_flight_forward_before_taking_its_pages(self):
        """A request that finished at N-1 is freed while forward N still writes
        its last slot; prefill's KV pulled into that page could be overwritten."""
        busy = self.allocator.alloc(2 * PAGE)
        self._launch()
        self.allocator.free(busy)

        free_first = self._prealloc(2)
        self.assertEqual(self.log, [])
        self.assertFalse(_pages(free_first) & _pages(busy))

        after_wait = self._prealloc(1)
        self.assertEqual(self.log, ["device"])
        self.assertLessEqual(_pages(after_wait), _pages(busy))


_COPIES_DRAFT_TAIL = SimpleNamespace(copy_draft_tail=True)


def _scheduler(
    *, result_copier=_COPIES_DRAFT_TAIL, scheduler_extension=None, **overrides
):
    """A TPU scheduler whose extension holds ``result_copier``, unless the
    caller passes another platform's ``scheduler_extension``."""
    if scheduler_extension is None:
        scheduler_extension = TpuSchedulerExtension()
        scheduler_extension.result_copier = result_copier
    attrs = dict(
        scheduler_extension=scheduler_extension,
        enable_overlap=True,
        enable_hierarchical_cache=False,
        disaggregation_mode=DisaggregationMode.DECODE,
        kv_free_fence=None,
        device_module=SimpleNamespace(synchronize=lambda: None),
        token_to_kv_pool_allocator=_tpu_allocator(),
        spec_algorithm=SpeculativeAlgorithm.NONE,
        tree_cache=None,
    )
    attrs.update(overrides)
    scheduler = SimpleNamespace(**attrs)
    for name in (
        "_forward_may_outlive_scheduling",
        "maybe_init_kv_free_fence",
    ):
        setattr(scheduler, name, MethodType(getattr(Scheduler, name), scheduler))
    return scheduler


def _uses_dma_hicache():
    return patch(
        "sglang_tpu.scheduler_extension._uses_tpu_dma_hicache", return_value=True
    )


def _unfenceable_overrides():
    """(scheduler overrides, text the startup error must name) per case."""
    return (
        (
            dict(token_to_kv_pool_allocator=_generic_allocator()),
            "PagedTokenToKVPoolAllocator",
        ),
        (dict(spec_algorithm=SpeculativeAlgorithm.DFLASH), "DFLASH"),
        (
            dict(spec_algorithm=SpeculativeAlgorithm.EAGLE3, result_copier=None),
            "SGLANG_TPU_ASYNC_COPY_WORKER",
        ),
        (
            dict(spec_algorithm=CustomSpecAlgo("PLUGIN", factory=lambda _: None)),
            "PLUGIN",
        ),
    )


class TestPdDecodeFenceInstall(CustomTestCase):
    def setUp(self):
        super().setUp()
        # Single-stage servers; the PP gate is tested with the PP fence.
        enter_scope(self, get_parallel().override(pp_size=1))

    def test_pd_decode_installs_the_fence_without_hicache(self):
        scheduler = _scheduler()
        scheduler.maybe_init_kv_free_fence()
        self.assertIsNotNone(scheduler.kv_free_fence)
        self.assertIs(
            scheduler.token_to_kv_pool_allocator.kv_free_fence, scheduler.kv_free_fence
        )

    def test_pd_decode_with_eagle_installs_the_fence_when_the_draft_tail_is_copied(
        self,
    ):
        scheduler = _scheduler(
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            result_copier=SimpleNamespace(copy_draft_tail=True),
        )
        scheduler.maybe_init_kv_free_fence()
        self.assertIsNotNone(scheduler.kv_free_fence)

    def test_no_fence_without_overlap_or_off_decode(self):
        for overrides in (
            dict(enable_overlap=False),
            dict(scheduler_extension=SchedulerExtension()),
            dict(disaggregation_mode=DisaggregationMode.PREFILL),
            dict(disaggregation_mode=DisaggregationMode.NULL),
        ):
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                scheduler = _scheduler(**overrides)
                scheduler.maybe_init_kv_free_fence()
                self.assertIsNone(scheduler.kv_free_fence)

    def test_unfenceable_pd_decode_fails_startup(self):
        """Unfenced, a forward's write can land on a new request's received
        prefix with no error, so a PD decode server the fence cannot cover
        must not start."""
        for overrides, expected in _unfenceable_overrides():
            with self.subTest(expected=expected):
                scheduler = _scheduler(**overrides)
                with self.assertRaisesRegex(ValueError, "PD decode server") as ctx:
                    scheduler.maybe_init_kv_free_fence()
                self.assertIn(expected, str(ctx.exception))
                self.assertIn("--disable-overlap-schedule", str(ctx.exception))
                self.assertIsNone(scheduler.kv_free_fence)
                self.assertIsNone(scheduler.token_to_kv_pool_allocator.kv_free_fence)

    def test_unfenceable_pd_decode_starts_without_overlap(self):
        """--disable-overlap-schedule, the error's escape hatch, needs no fence."""
        for overrides, expected in _unfenceable_overrides():
            with self.subTest(expected=expected):
                scheduler = _scheduler(enable_overlap=False, **overrides)
                scheduler.maybe_init_kv_free_fence()
                self.assertIsNone(scheduler.kv_free_fence)

    def test_unfenceable_raiden_hicache_still_fails_startup(self):
        """raiden HiCache keeps failing startup when the fence cannot cover it."""
        generic = _generic_allocator()
        for overrides, mode in (
            (dict(token_to_kv_pool_allocator=generic), DisaggregationMode.NULL),
            (dict(spec_algorithm=SpeculativeAlgorithm.DFLASH), DisaggregationMode.NULL),
            (dict(token_to_kv_pool_allocator=generic), DisaggregationMode.DECODE),
            (
                dict(spec_algorithm=SpeculativeAlgorithm.EAGLE, result_copier=None),
                DisaggregationMode.DECODE,
            ),
        ):
            with self.subTest(
                mode=str(mode), **{k: str(v) for k, v in overrides.items()}
            ):
                scheduler = _scheduler(disaggregation_mode=mode, **overrides)
                enter_scope(self, _uses_dma_hicache())
                with (
                    get_context().override_server_args(hicache_io_backend="tpu-sync"),
                    self.assertRaisesRegex(ValueError, "--hicache-io-backend tpu-sync"),
                ):
                    scheduler.maybe_init_kv_free_fence()
                self.assertIsNone(scheduler.kv_free_fence)


class TestHicacheBackupFence(CustomTestCase):
    def setUp(self):
        super().setUp()
        # Single-stage servers; the PP gate is tested with the PP fence.
        enter_scope(self, get_parallel().override(pp_size=1))

    def test_backups_are_fenced_on_every_raiden_hicache_server(self):
        controller = object()
        for mode in (
            DisaggregationMode.NULL,
            DisaggregationMode.DECODE,
            DisaggregationMode.PREFILL,
        ):
            with self.subTest(mode=str(mode)):
                scheduler = _scheduler(
                    disaggregation_mode=mode,
                    tree_cache=SimpleNamespace(cache_controller=controller),
                )
                enter_scope(self, _uses_dma_hicache())
                with patch(
                    "sglang_tpu.kv_free_fence.fence_hicache_backups"
                ) as fence_backups:
                    scheduler.maybe_init_kv_free_fence()
                self.assertIsNotNone(scheduler.kv_free_fence)
                fence_backups.assert_called_once_with(
                    controller, scheduler.kv_free_fence
                )


if __name__ == "__main__":
    unittest.main()
