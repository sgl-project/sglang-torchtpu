"""TPU prefill early send never reads KV pages the in-flight forward writes.

Under overlap scheduling, ``run_batch`` for step n+1 runs while step n's
forward may still be executing on device. A chunked request's step-n chunk is
already in the radix tree by then (and any new request may have matched it),
so the cached-prefix early send would read pages that are still being written.
On TPU that forward has to finish before its KV cache can be read from HBM, so
the early send is clipped to the pages step n does not write, and the rest
goes out with the request's next send.

A HiCache load-back has the same problem within one batch, with or without
overlap: its pages enter the radix tree when it is queued, and a request
admitted later in the same pass matches them as device-resident. The batch's
forward waits for the load, but the early send runs before the forward, so it
stops at those pages too. Once the batch's load-backs have landed, the loaded
part goes out right after the forward launch.
"""

import contextlib
import sys
from types import SimpleNamespace
from typing import Dict, List, Optional, Set, Tuple
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.early_send_load_back import (
    hook_specs as early_send_load_back_hook_specs,
)
from sglang_tpu.hooks.early_send_load_back import (
    keep_early_send_during_load_back,
)
from sglang_tpu.hooks.early_send_loaded_prefix import (
    hook_specs as early_send_loaded_prefix_hook_specs,
)
from sglang_tpu.hooks.early_send_loaded_prefix import (
    send_loaded_prefix_after_launch,
)
from sglang_tpu.prefill_early_send import (
    _collect_prefill_write_page_ids,
    _find_safe_prefix_send_end,
    tpu_hicache_load_page_ids,
    tpu_update_inflight_kv_write_pages,
)
from sglang_tpu.scheduler_extension import TpuSchedulerExtension
from sglang_tpu.tpu_dma_cache_controller import TpuDMAHiCacheController
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

PAGE_SIZE = 4


class _StopLoop(Exception):
    pass


class _Device:
    """Models the TPU: pages written by the launched forward stay in flight
    until the scheduler processes that batch's result."""

    def __init__(self):
        self.inflight: Set[int] = set()

    def launch(self, pages: Set[int]) -> None:
        self.inflight = set(pages)

    def land(self) -> None:
        self.inflight = set()


class _Sender:
    """Records every KV send with the pages that were in flight at read time."""

    # No transfer worker: the transfer ledger has no peer to track.
    kv_mgr = None

    def __init__(
        self, device: _Device, rid: str, log: List[Tuple[str, List[int], Set[int]]]
    ):
        self.device, self.rid, self.log = device, rid, log

    def get_max_transfer_tokens(self) -> Optional[int]:
        return None

    def should_send_kv_chunk(self, num_pages: int, last_chunk: bool) -> bool:
        return num_pages > 0

    def send(self, page_indices, state_indices=None, num_kv_tokens=None):
        self.log.append(
            (self.rid, [int(p) for p in page_indices], set(self.device.inflight))
        )


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(
        self, *, enable_overlap: bool, num_slots: int = 64, is_tpu: bool = True
    ):
        self.enable_overlap = enable_overlap
        self.enable_staging = False
        self.gracefully_exit = False
        self.kv_checksum_computer = None
        self.kv_free_fence = None
        self._deferred_input_requests = []
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=PAGE_SIZE,
            translate_kv_indices_for_transfer=lambda kv: kv,
            # The transfer ledger is not under test.
            storage=MagicMock(),
        )
        # Non-TPU early sends record a forward-stream event for the sender.
        self.device_module = Mock()
        self.forward_stream = None
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.zeros((8, num_slots), dtype=torch.int32)
        )
        self.tree_cache = SimpleNamespace(supports_prefix_sharing=lambda: True)
        self.scheduler_extension = (
            TpuSchedulerExtension() if is_tpu else SchedulerExtension()
        )


def _req(rid: str, pool_idx: int, sender, input_len: int, prefix_len: int = 0):
    return SimpleNamespace(
        rid=rid,
        # The matched prefix is tree-owned from admission on.
        kv=SimpleNamespace(req_pool_idx=pool_idx, cache_protected_len=prefix_len),
        origin_input_ids=list(range(input_len)),
        prefix_len=prefix_len,
        host_hit_length=0,
        start_send_idx=0,
        pending_bootstrap=False,
        skip_radix_cache_insert=False,
        early_send_prefix_end=None,
        extend_end=None,
        disagg_kv_sender=sender,
    )


def _slots(pages: List[int]) -> torch.Tensor:
    return torch.tensor(
        [p * PAGE_SIZE + o for p in pages for o in range(PAGE_SIZE)], dtype=torch.int64
    )


class _Harness:
    """Drives the pieces of the overlap prefill loop that touch KV sends, in
    the loop's order:  run_batch (early send, forward launch)  ->
    process_batch_result of the previous batch (its regular chunk send)  ->
    tpu_update_inflight_kv_write_pages (TPU only)."""

    def __init__(self, scheduler: _Scheduler):
        self.s = scheduler
        self.device = _Device()
        self.log: List[Tuple[str, List[int], Set[int]]] = []
        # Requests of the launched batch and the end of the chunk each one is
        # computing: process_prefill_chunk records it as tmp_end_idx before the
        # next batch moves extend_end on.
        self.pending: List[Tuple[object, int]] = []

    def sender(self, rid: str) -> _Sender:
        return _Sender(self.device, rid, self.log)

    def write_chunk(self, req, start: int, end: int, pages: List[int]) -> None:
        """prepare_for_extend: allocate ``pages`` for positions [start, end)."""
        req.prefix_len, req.extend_end = start, end
        # A trailing partial page holds only the range's tokens.
        self.s.req_to_token_pool.req_to_token[req.kv.req_pool_idx, start:end] = _slots(
            pages
        )[: end - start].to(torch.int32)

    def step(self, batch_reqs: Optional[list]) -> None:
        batch = (
            None
            if batch_reqs is None
            else SimpleNamespace(reqs=batch_reqs, hicache_load_page_ids=None)
        )
        if batch is not None:
            # run_batch: early send while the previous forward is still
            # running, then this forward starts writing its own pages.
            for req in batch.reqs:
                self.s.maybe_send_cached_prefix_chunk(req, hicache_load_page_ids=None)
            pages = {
                int(p)
                for req in batch.reqs
                for p in (
                    self.s.req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx,
                        req.prefix_len : req.extend_end,
                    ]
                    // PAGE_SIZE
                ).tolist()
            }
            self.device.launch(pages)
        else:
            self.device.land()
        # process_batch_result of the previous batch: it has completed, and the
        # overlap loop sends each request's chunk from here. A final chunk is
        # modelled the same way, up to its last full page.
        for req, chunk_end in self.pending:
            self.s.send_kv_chunk(req, last_chunk=False, end_idx=chunk_end)
        self.pending = [] if batch is None else [(r, r.extend_end) for r in batch.reqs]
        self.s.scheduler_extension.update_early_send_inflight_writes(self.s, batch)

    def cache_chunk(self, req, upto: int) -> None:
        """process_prefill_chunk: the chunk just launched enters the radix tree
        (before its forward has finished)."""
        req.prefix_len = upto
        req.kv.cache_protected_len = upto

    def sends_of(self, rid: str) -> List[List[int]]:
        return [pages for r, pages, _ in self.log if r == rid]

    def inflight_reads(self) -> List[Tuple[str, List[int]]]:
        return [
            (r, sorted(set(pages) & inflight))
            for r, pages, inflight in self.log
            if set(pages) & inflight
        ]


def _scenario(harness: _Harness) -> Dict[str, object]:
    """Chunked request A shares its prefix with later arrivals B and C.

    step 0: A chunk0 [0,8)   -> pages 1,2
    step 1: A chunk1 [8,16)  -> pages 3,4 , B (prefix = A[0:8]) [8,12) -> page 6
    step 2: A chunk2 [16,20) -> page 7   , C (prefix = A[0:16]) [16,18) -> page 8
    step 3: nothing launched, the last results are processed
    """
    s = harness.s
    a = _req("A", 1, harness.sender("A"), input_len=20)
    harness.write_chunk(a, 0, 8, [1, 2])
    harness.step([a])

    harness.cache_chunk(a, 8)
    b = _req("B", 2, harness.sender("B"), input_len=12, prefix_len=8)
    s.req_to_token_pool.req_to_token[2, :8] = s.req_to_token_pool.req_to_token[1, :8]
    harness.write_chunk(a, 8, 16, [3, 4])
    harness.write_chunk(b, 8, 12, [6])
    n_before = len(harness.log)
    harness.step([a, b])
    step1 = [(r, p) for r, p, _ in harness.log[n_before:]]

    harness.cache_chunk(a, 16)
    harness.cache_chunk(b, 12)
    c = _req("C", 3, harness.sender("C"), input_len=18, prefix_len=16)
    s.req_to_token_pool.req_to_token[3, :16] = s.req_to_token_pool.req_to_token[1, :16]
    harness.write_chunk(a, 16, 20, [7])
    harness.write_chunk(c, 16, 18, [8])
    n_before = len(harness.log)
    harness.step([a, c])
    step2 = [(r, p) for r, p, _ in harness.log[n_before:]]

    harness.cache_chunk(a, 20)
    harness.cache_chunk(c, 18)
    n_before = len(harness.log)
    harness.step(None)
    step3 = [(r, p) for r, p, _ in harness.log[n_before:]]
    return {"step1": step1, "step2": step2, "step3": step3}


class TestEarlySendAvoidsInflightWrites(CustomTestCase):
    def _run(self, *, is_tpu: bool):
        scheduler = _Scheduler(enable_overlap=True, is_tpu=is_tpu)
        harness = _Harness(scheduler)
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            out = _scenario(harness)
        return harness, out

    def test_unclipped_early_send_reads_pages_the_forward_is_writing(self):
        # Negative control: without the TPU clip (the CUDA-style path, which
        # relies on a stream event) step 1's early send reads pages 1,2 while
        # step 0's forward is still writing them. This is the bug.
        harness, _ = self._run(is_tpu=False)
        self.assertEqual(harness.inflight_reads()[:2], [("A", [1, 2]), ("B", [1, 2])])

    def test_tpu_early_send_never_reads_inflight_pages(self):
        harness, _ = self._run(is_tpu=True)
        self.assertEqual(harness.inflight_reads(), [])

    def test_tpu_sends_the_ready_prefix_before_the_forward_starts(self):
        # Step 2: A's chunk1 (pages 3,4) is in flight, but pages 1,2 were
        # written at step 0. C's early send goes out for those before forward 2
        # launches, and stops there.
        _, out = self._run(is_tpu=True)
        self.assertEqual(out["step2"][0], ("C", [1, 2]))
        self.assertNotIn(("C", [3, 4]), out["step2"])

    def test_tpu_held_back_prefix_goes_with_the_next_send(self):
        # Step 1: everything B could send is still in flight, so nothing of B
        # goes out. Its prefix follows with its own chunk once that completes.
        # C's held-back pages 3,4 follow the same way after step 2.
        _, out = self._run(is_tpu=True)
        self.assertEqual(out["step1"], [("A", [1, 2])])
        self.assertIn(("B", [1, 2, 6]), out["step2"])
        self.assertIn(("C", [3, 4]), out["step3"])

    def test_every_page_is_sent_exactly_once_per_request(self):
        harness, _ = self._run(is_tpu=True)
        for rid, expected in (
            ("A", [1, 2, 3, 4, 7]),
            ("B", [1, 2, 6]),
            ("C", [1, 2, 3, 4]),
        ):
            sent = [p for pages in harness.sends_of(rid) for p in pages]
            self.assertEqual(sent, expected, rid)


class TestSendStaysWithinProtectedPrefix(CustomTestCase):
    """A non-final send stops at cache_protected_len: positions a checkpoint
    left unpublished can be freed by the next one while a transfer lists them."""

    def _scheduler(self, *, prefix_sharing: bool = True):
        s = _Scheduler(enable_overlap=True)
        s.tree_cache = SimpleNamespace(supports_prefix_sharing=lambda: prefix_sharing)
        return s

    def test_pages_past_the_protected_prefix_wait_for_the_next_send(self):
        s = self._scheduler()
        harness = _Harness(s)
        req = _req("A", 1, harness.sender("A"), input_len=24)
        harness.write_chunk(req, 0, 16, [1, 2, 3, 4])
        # The checkpoint of chunk [0, 16) published only [0, 8).
        harness.cache_chunk(req, 8)
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            s.send_kv_chunk(req, last_chunk=False, end_idx=16)
            self.assertEqual(harness.sends_of("A"), [[1, 2]])
            self.assertEqual(req.start_send_idx, 8)

            # Once the tree holds [0, 24), the rest goes with the next send.
            harness.write_chunk(req, 16, 24, [5, 6])
            harness.cache_chunk(req, 24)
            s.send_kv_chunk(req, last_chunk=False, end_idx=24)
            self.assertEqual(harness.sends_of("A"), [[1, 2], [3, 4, 5, 6]])
            self.assertEqual(req.start_send_idx, 24)

    def test_nothing_is_sent_while_the_protected_prefix_does_not_grow(self):
        s = self._scheduler()
        harness = _Harness(s)
        req = _req("A", 1, harness.sender("A"), input_len=16)
        harness.write_chunk(req, 0, 8, [1, 2])
        harness.cache_chunk(req, 8)
        harness.write_chunk(req, 8, 16, [3, 4])
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            s.send_kv_chunk(req, last_chunk=False, end_idx=8)
            s.send_kv_chunk(req, last_chunk=False, end_idx=16)
        self.assertEqual(harness.sends_of("A"), [[1, 2]])
        self.assertEqual(req.start_send_idx, 8)

    def test_final_send_and_unshared_trees_send_the_whole_range(self):
        for prefix_sharing, last_chunk in ((True, True), (False, False)):
            with self.subTest(prefix_sharing=prefix_sharing, last_chunk=last_chunk):
                s = self._scheduler(prefix_sharing=prefix_sharing)
                s.disagg_metadata_buffers = SimpleNamespace(set_buf=lambda req: None)
                s.disagg_prefill_bootstrap_queue = SimpleNamespace(
                    kv_manager=SimpleNamespace(
                        kv_args=SimpleNamespace(state_types=(), state_sub_pools=())
                    )
                )
                harness = _Harness(s)
                req = _req("A", 1, harness.sender("A"), input_len=16)
                harness.write_chunk(req, 0, 16, [1, 2, 3, 4])
                harness.cache_chunk(req, 8)
                with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
                    s.send_kv_chunk(req, last_chunk=last_chunk, end_idx=16)
                self.assertEqual(harness.sends_of("A"), [[1, 2, 3, 4]])


class TestFindSafePrefixSendEnd(CustomTestCase):
    def _safe_end(self, pages, candidate_send_end, *, inflight, start_send_idx=0):
        return _find_safe_prefix_send_end(
            prefix_indices=_slots(pages),
            start_send_idx=start_send_idx,
            candidate_send_end=candidate_send_end,
            inflight_write_page_ids=(
                None if inflight is None else torch.tensor(inflight)
            ),
            page_size=PAGE_SIZE,
        )

    def test_nothing_in_flight_keeps_the_end(self):
        self.assertEqual(self._safe_end([1, 2, 3], 12, inflight=None), 12)
        self.assertEqual(self._safe_end([1, 2, 3], 12, inflight=[]), 12)

    def test_stops_at_the_first_inflight_page(self):
        self.assertEqual(self._safe_end([1, 2, 3, 4], 16, inflight=[3, 9]), 8)
        self.assertEqual(self._safe_end([3, 1, 2], 12, inflight=[3, 9]), 0)
        self.assertEqual(self._safe_end([1, 2, 4], 12, inflight=[3, 9]), 12)

    def test_scans_from_the_page_holding_start_send_idx(self):
        # Page 1 lies before start_send_idx, so it is never read: no clip.
        self.assertEqual(
            self._safe_end([1, 2, 3], 12, inflight=[1], start_send_idx=4), 12
        )
        self.assertEqual(
            self._safe_end([1, 2, 3], 12, inflight=[2], start_send_idx=4), 4
        )


class TestCollectPrefillWritePageIds(CustomTestCase):
    def _write_page_ids(self, scheduler, reqs):
        return _collect_prefill_write_page_ids(
            reqs=reqs,
            req_to_token_table=scheduler.req_to_token_pool.req_to_token,
            page_size=PAGE_SIZE,
        )

    def test_covers_every_extend_range(self):
        s = _Scheduler(enable_overlap=True)
        r1 = SimpleNamespace(
            kv=SimpleNamespace(req_pool_idx=1), prefix_len=0, extend_end=8
        )
        r2 = SimpleNamespace(
            kv=SimpleNamespace(req_pool_idx=2), prefix_len=4, extend_end=6
        )
        r3 = SimpleNamespace(
            kv=SimpleNamespace(req_pool_idx=3), prefix_len=0, extend_end=None
        )
        s.req_to_token_pool.req_to_token[1, :8] = _slots([5, 7]).to(torch.int32)
        s.req_to_token_pool.req_to_token[2, 4:6] = torch.tensor(
            [9, 10], dtype=torch.int32
        )
        page_ids = self._write_page_ids(s, [r1, r2, r3])
        self.assertEqual(sorted(page_ids.tolist()), [2, 5, 7])
        self.assertEqual(self._write_page_ids(s, [r3]).numel(), 0)

    def test_covers_an_unaligned_first_page(self):
        # A chunk starting mid-page still writes that page.
        s = _Scheduler(enable_overlap=True)
        req = SimpleNamespace(
            kv=SimpleNamespace(req_pool_idx=1), prefix_len=2, extend_end=9
        )
        s.req_to_token_pool.req_to_token[1, :12] = _slots([3, 6, 8]).to(torch.int32)
        self.assertEqual(self._write_page_ids(s, [req]).tolist(), [3, 6, 8])


class TestHiCacheLoadPageIds(CustomTestCase):
    def test_uses_the_allocator_page_size(self):
        # DCP widens the allocator page beyond the radix page. Slots 0-15 are
        # pages 0-3 at the radix size 4 but pages 0-1 at the allocator size 8,
        # the unit the early-send clips compare against. The scheduler hands the
        # extension its allocator, so the radix page size cannot reach it.
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            page_ids = TpuSchedulerExtension().hicache_load_page_ids(
                disaggregation_mode=DisaggregationMode.PREFILL,
                load_indices=[torch.arange(0, 8), torch.arange(8, 16)],
                allocator=SimpleNamespace(page_size=8),
            )
        self.assertEqual(sorted(page_ids.tolist()), [0, 1])

    def test_deduplicates_page_ids(self):
        """Repeated page IDs must not enlarge every request's scan."""
        page_ids = tpu_hicache_load_page_ids(
            page_size=64, load_indices=[torch.arange(64, 192), torch.arange(192, 256)]
        )
        # Every slot of a page maps to the same page ID, so each ID repeats 64 times;
        # each physical page needs only one entry.
        self.assertEqual(sorted(page_ids.tolist()), [1, 2, 3])
        # The IDs stay unique even if a page's slots are not adjacent in a load.
        page_ids = tpu_hicache_load_page_ids(
            page_size=64, load_indices=[torch.tensor([0, 130, 1])]
        )
        self.assertEqual(sorted(page_ids.tolist()), [0, 2])


def _inflight_batch(s, hicache_load_page_ids=None):
    """A launched batch writing pages 5 and 7, whose load-backs use slot 0."""
    req = SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=1), prefix_len=0, extend_end=8
    )
    s.req_to_token_pool.req_to_token[1, :8] = _slots([5, 7]).to(torch.int32)
    return SimpleNamespace(
        reqs=[req],
        hicache_consumer_index=0,
        hicache_load_page_ids=hicache_load_page_ids,
    )


def _pd_prefill_scheduler(controller_cls, *, enable_staging=False):
    s = _Scheduler(enable_overlap=True)
    s.disaggregation_mode = DisaggregationMode.PREFILL
    s.enable_staging = enable_staging
    s.tree_cache = SimpleNamespace(cache_controller=object.__new__(controller_cls))
    return s


def _update_inflight_pages(s, batch, *, pp_size=1):
    with (
        envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(pp_size=pp_size),
        ),
    ):
        tpu_update_inflight_kv_write_pages(s, batch)
    return set(s.scheduler_extension._inflight_kv_write_page_ids.tolist())


class TestUpdateInflightKvWritePages(CustomTestCase):
    def _batch(self, s, hicache_load_page_ids=None):
        return _inflight_batch(s, hicache_load_page_ids)

    def test_tracks_the_launched_batch(self):
        s = _Scheduler(enable_overlap=True)
        s.scheduler_extension._inflight_kv_write_page_ids = torch.tensor([1])
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            tpu_update_inflight_kv_write_pages(s, self._batch(s))
        self.assertEqual(
            s.scheduler_extension._inflight_kv_write_page_ids.tolist(), [5, 7]
        )

    def test_tracks_the_launched_batch_hicache_load_pages(self):
        # A torch_tpu load scatters on device with the forward, so a later
        # batch must not send its pages before that forward finishes either.
        from sglang_tpu.tpu_cache_controller import TpuHiCacheController

        s = _pd_prefill_scheduler(TpuHiCacheController)
        batch = self._batch(s, hicache_load_page_ids=torch.tensor([3, 4]))
        self.assertEqual(_update_inflight_pages(s, batch), {3, 4, 5, 7})

    def test_no_inflight_batch_clears_the_write_page_ids(self):
        s = _Scheduler(enable_overlap=True)
        s.scheduler_extension._inflight_kv_write_page_ids = torch.tensor([1])
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            tpu_update_inflight_kv_write_pages(s, None)
        self.assertIsNone(s.scheduler_extension._inflight_kv_write_page_ids)


class TestUpdateInflightPagesAfterLandedLoads:
    """A DMA controller's load-backs land before the forward launch returns, so
    the next batch's early send need not avoid their pages."""

    @pytest.mark.parametrize(
        "controller_cls",
        [TpuDMAHiCacheController, TpuDMAHybridCacheController],
        ids=lambda cls: cls.__name__,
    )
    def test_landed_load_pages_are_not_held_back(self, controller_cls):
        s = _pd_prefill_scheduler(controller_cls)
        batch = _inflight_batch(s, hicache_load_page_ids=torch.tensor([3, 4]))
        assert _update_inflight_pages(s, batch) == {5, 7}

    @pytest.mark.parametrize("setup", ["staging", "pp", "linker"])
    def test_without_the_post_launch_wait_load_pages_stay_held_back(self, setup):
        s = _pd_prefill_scheduler(
            TpuDMAHiCacheController, enable_staging=setup == "staging"
        )
        if setup == "linker":
            linker_tree = object.__new__(UnifiedRadixCache)
            linker_tree.cache_controller = s.tree_cache.cache_controller
            linker_tree.linker = Mock()
            s.tree_cache = linker_tree
        batch = _inflight_batch(s, hicache_load_page_ids=torch.tensor([3, 4]))
        pp_size = 2 if setup == "pp" else 1
        assert _update_inflight_pages(s, batch, pp_size=pp_size) == {3, 4, 5, 7}


class TestMaybeSendCachedPrefixChunk(CustomTestCase):
    def _send(
        self,
        *,
        is_tpu,
        enable_overlap,
        inflight_write_page_ids,
        hicache_load_page_ids=None,
    ):
        scheduler = _Scheduler(enable_overlap=enable_overlap, is_tpu=is_tpu)
        if is_tpu:
            scheduler.scheduler_extension._inflight_kv_write_page_ids = (
                inflight_write_page_ids
            )
        scheduler.send_kv_chunk = Mock()
        scheduler.req_to_token_pool.req_to_token[1, : 2 * PAGE_SIZE] = _slots(
            [1, 2]
        ).to(torch.int32)
        req = SimpleNamespace(
            rid="r0",
            kv=SimpleNamespace(req_pool_idx=1),
            disagg_kv_sender=SimpleNamespace(),
            prefix_len=2 * PAGE_SIZE,
            host_hit_length=0,
            start_send_idx=0,
            pending_bootstrap=False,
            early_send_prefix_end=None,
        )
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            scheduler.maybe_send_cached_prefix_chunk(
                req, hicache_load_page_ids=hicache_load_page_ids
            )
        return scheduler.send_kv_chunk, req

    def test_tpu_overlap_skips_when_the_whole_prefix_is_in_flight(self):
        send, _ = self._send(
            is_tpu=True, enable_overlap=True, inflight_write_page_ids=torch.tensor([1])
        )
        send.assert_not_called()

    def test_tpu_overlap_sends_the_ready_part(self):
        send, req = self._send(
            is_tpu=True, enable_overlap=True, inflight_write_page_ids=torch.tensor([2])
        )
        send.assert_called_once_with(req, last_chunk=False, end_idx=PAGE_SIZE)

    def test_tpu_overlap_sends_everything_with_nothing_in_flight(self):
        send, req = self._send(
            is_tpu=True, enable_overlap=True, inflight_write_page_ids=None
        )
        send.assert_called_once_with(req, last_chunk=False, end_idx=2 * PAGE_SIZE)

    def test_tpu_without_overlap_does_not_clip(self):
        send, req = self._send(
            is_tpu=True, enable_overlap=False, inflight_write_page_ids=torch.tensor([1])
        )
        send.assert_called_once_with(req, last_chunk=False, end_idx=2 * PAGE_SIZE)

    def test_other_backends_do_not_clip(self):
        send, req = self._send(
            is_tpu=False,
            enable_overlap=True,
            inflight_write_page_ids=torch.tensor([1]),
            hicache_load_page_ids=torch.tensor([2]),
        )
        send.assert_called_once_with(req, last_chunk=False, end_idx=2 * PAGE_SIZE)


class TestOverlapLoopOrder(CustomTestCase):
    def _loop(self, batches, *, last_batch, early_send=True):
        """Run one loop iteration per entry of ``batches`` (None = nothing to
        launch) and stop at the end of the last one."""
        order = Mock()
        scheduler = _Scheduler(enable_overlap=True)
        scheduler.pause_state = SimpleNamespace(paused=False, may_launch=lambda: True)
        scheduler.waiting_queue = []
        scheduler.running_batch = None
        scheduler.last_batch = last_batch
        scheduler.chunked_req = None
        scheduler.ingest_requests = Mock()
        scheduler.increment_scheduler_iterations = Mock()
        scheduler.disagg_prefill_bootstrap_queue = Mock(
            move_bootstrapped=Mock(return_value=[])
        )
        scheduler.get_next_disagg_prefill_batch_to_run = Mock(
            side_effect=[
                SimpleNamespace(running_batch=None, batch_to_run=b) for b in batches
            ]
        )
        scheduler.ngram_embedding_manager = Mock(
            prepare_for_forward=Mock(side_effect=lambda b, **kw: b)
        )
        scheduler._apply_war_barrier = Mock()
        scheduler._war_barrier_is_coarse = Mock(return_value=False)
        scheduler.on_idle = Mock()
        scheduler.launch_batch_sample_if_needed = Mock()
        scheduler.invariant_checker = Mock()
        scheduler.run_batch = order.run_batch
        scheduler.process_batch_result = order.process_batch_result
        scheduler.process_disagg_prefill_transfer_queue = Mock(
            side_effect=[None] * (len(batches) - 1) + [_StopLoop]
        )
        order.update_write_pages.return_value = torch.tensor([5])
        with (
            patch(
                "sglang_tpu.prefill_early_send.tpu_compute_inflight_kv_write_pages",
                order.update_write_pages,
            ),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(early_send),
            self.assertRaises(_StopLoop),
        ):
            scheduler.event_loop_overlap_disagg_prefill()
        return order, scheduler

    def test_tpu_tracks_the_batch_after_launching_it(self):
        batch = Mock(reqs=[])
        batch.copy.return_value = batch
        order, scheduler = self._loop([batch], last_batch=Mock())
        calls = [c[0] for c in order.mock_calls]
        self.assertLess(calls.index("run_batch"), calls.index("update_write_pages"))
        self.assertIs(order.update_write_pages.call_args[0][1], batch)
        self.assertEqual(
            scheduler.scheduler_extension._inflight_kv_write_page_ids.tolist(), [5]
        )

    def test_tpu_tracks_nothing_with_early_send_off(self):
        batch = Mock(reqs=[])
        batch.copy.return_value = batch
        order, scheduler = self._loop([batch], last_batch=Mock(), early_send=False)
        order.update_write_pages.assert_not_called()
        self.assertIsNone(scheduler.scheduler_extension._inflight_kv_write_page_ids)

    def test_tpu_clears_the_tracking_when_nothing_is_launched(self):
        batch = Mock(reqs=[])
        batch.copy.return_value = batch
        order, scheduler = self._loop([batch, None], last_batch=None)
        self.assertEqual(order.update_write_pages.call_count, 1)
        self.assertIsNone(scheduler.scheduler_extension._inflight_kv_write_page_ids)


class _StopRunBatch(Exception):
    pass


class _RunBatchScheduler(_Scheduler):
    """Enough of a Scheduler to run ``run_batch`` up to the forward launch."""

    disaggregation_mode = DisaggregationMode.PREFILL
    forward_ct = 0
    processed_tokens_counter = 0
    scripted_scheduler_hook = None
    forward_sleep_time = None
    _sched_idled = False

    def __init__(self, *, enable_overlap: bool):
        super().__init__(enable_overlap=enable_overlap)
        self._on_step_launch = Mock()
        self.metrics_reporter = Mock()
        self.profiler_manager = Mock()
        self.scheduler_stage_metrics = MagicMock()

    @property
    def is_generation(self):
        # run_batch reads this right after the early sends, to pick the forward.
        raise _StopRunBatch


class TestEarlySendSkipsHiCacheLoadPages(CustomTestCase):
    """One batch admits A, then B:

    - A matched pages 1,2 on device and pages 3,4 on host only. Admitting A
      queues a load-back into device pages 3,4 and puts them in the radix
      tree. A computes [16, 20) into page 5.
    - B is matched after that, so it finds pages 1-4 all on device. B computes
      [16, 20) into page 6.

    run_batch early-sends before the forward; the load fills pages 3,4 once the
    forward starts waiting for it.
    """

    def _run(self, *, enable_overlap: bool, hicache_load_page_ids):
        s = _RunBatchScheduler(enable_overlap=enable_overlap)
        harness = _Harness(s)
        a = _req("A", 1, harness.sender("A"), input_len=20)
        b = _req("B", 2, harness.sender("B"), input_len=20)
        for req, own_page in ((a, 5), (b, 6)):
            harness.write_chunk(req, 16, 20, [own_page])
            s.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :16] = _slots(
                [1, 2, 3, 4]
            ).to(torch.int32)
            req.prefix_len = 16
            req.kv.cache_protected_len = 16
        a.host_hit_length = 2 * PAGE_SIZE
        batch = SimpleNamespace(
            reqs=[a, b],
            hicache_load_page_ids=hicache_load_page_ids,
            # No load-back submitted in this build is still pending.
            hicache_consumer_index=-1,
            extend_num_tokens=0,
            forward_mode=Mock(
                is_split_prefill=Mock(return_value=False),
                is_prebuilt=Mock(return_value=False),
            ),
        )
        harness.device.launch({3, 4})

        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            self.assertRaises(_StopRunBatch),
        ):
            Scheduler.run_batch(s, batch)
        early = [(r, p) for r, p, _ in harness.log]
        harness.device.land()
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            # Each request's checkpoint and send after its forward.
            for req in (a, b):
                harness.cache_chunk(req, 20)
                s.send_kv_chunk(req, last_chunk=False, end_idx=20)
        return harness, early

    def test_early_send_never_reads_pages_a_same_batch_load_fills(self):
        for enable_overlap in (False, True):
            harness, _ = self._run(
                enable_overlap=enable_overlap,
                hicache_load_page_ids=torch.tensor([3, 4]),
            )
            self.assertEqual(harness.inflight_reads(), [], enable_overlap)

    def test_device_resident_prefix_still_goes_early(self):
        for enable_overlap in (False, True):
            _, early = self._run(
                enable_overlap=enable_overlap,
                hicache_load_page_ids=torch.tensor([3, 4]),
            )
            self.assertEqual(early, [("A", [1, 2]), ("B", [1, 2])], enable_overlap)

    def test_every_page_is_sent_exactly_once_per_request(self):
        for enable_overlap in (False, True):
            harness, _ = self._run(
                enable_overlap=enable_overlap,
                hicache_load_page_ids=torch.tensor([3, 4]),
            )
            for rid, expected in (("A", [1, 2, 3, 4, 5]), ("B", [1, 2, 3, 4, 6])):
                sent = [p for pages in harness.sends_of(rid) for p in pages]
                self.assertEqual(sent, expected, (rid, enable_overlap))


class _ForwardLaunched(Exception):
    pass


class _LoadBackScheduler(SchedulerDisaggregationPrefillMixin):
    """Just enough Scheduler state for run_batch to reach the forward launch, with
    the plugin's early-send hook around maybe_send_cached_prefix_chunk."""

    _on_step_launch = Scheduler._on_step_launch

    def __init__(self):
        self.scheduler_stage_metrics = None
        self.metrics_reporter = SimpleNamespace(record_scheduler_active=Mock())
        self.invariant_checker = Mock()
        self.forward_ct = 0
        self._sched_idled = False
        self.processed_tokens_counter = 0
        self.scripted_scheduler_hook = None
        self.profiler_manager = SimpleNamespace(_profile_batch_predicate=Mock())
        self.forward_sleep_time = None
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.enable_staging = False
        self.enable_overlap = False
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=64)
        # Two 64-token prefix pages: slots 0-63 are page 0, slots 64-127 page 1.
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(128, dtype=torch.int64).unsqueeze(0)
        )
        self.scheduler_extension = TpuSchedulerExtension()
        self.send_kv_chunk = Mock()

    def maybe_send_cached_prefix_chunk(self, req, *args, **kwargs):
        return keep_early_send_during_load_back(
            SchedulerDisaggregationPrefillMixin.maybe_send_cached_prefix_chunk,
            self,
            req,
            *args,
            **kwargs,
        )

    @property
    def is_generation(self):
        raise _ForwardLaunched


class TestEarlySendDuringLoadBack(CustomTestCase):
    def _run_load_back_batch(self, *, hicache_load_page_ids, pp_size=1):
        scheduler = _LoadBackScheduler()
        req = SimpleNamespace(
            prefix_len=128,
            host_hit_length=0,
            start_send_idx=0,
            pending_bootstrap=False,
            early_send_prefix_end=None,
            kv=SimpleNamespace(req_pool_idx=0),
        )
        batch = SimpleNamespace(
            reqs=[req],
            add_inflight_step=Mock(),
            hicache_consumer_index=0,
            hicache_load_page_ids=hicache_load_page_ids,
            extend_num_tokens=32,
            forward_mode=SimpleNamespace(
                is_prebuilt=lambda: False, is_extend=lambda: True
            ),
            chunked_req=None,
        )
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(pp_size=pp_size),
            ),
        ):
            with self.assertRaises(_ForwardLaunched):
                Scheduler.run_batch(scheduler, batch)
        return scheduler, req

    def test_load_back_batch_early_sends_the_prefix_before_loading_pages(self):
        """A batch that starts a load-back keeps the early send, but it must stop
        before the first page a load-back is still filling (page 1 here)."""
        scheduler, req = self._run_load_back_batch(
            hicache_load_page_ids=torch.tensor([1], dtype=torch.int64)
        )
        scheduler.send_kv_chunk.assert_called_once_with(
            req, last_chunk=False, end_idx=64
        )

    def test_load_back_batch_without_load_page_list_does_not_early_send(self):
        """A load-back with no listed pages gives the clip nothing to stop at, so
        the batch keeps the skip."""
        scheduler, _ = self._run_load_back_batch(hicache_load_page_ids=None)
        scheduler.send_kv_chunk.assert_not_called()

    def test_pp_load_back_batch_does_not_early_send(self):
        """Under PP an earlier microbatch's forward may still write matched pages,
        which the load page list does not cover, so the batch keeps the skip."""
        scheduler, _ = self._run_load_back_batch(
            hicache_load_page_ids=torch.tensor([1], dtype=torch.int64), pp_size=2
        )
        scheduler.send_kv_chunk.assert_not_called()

    def test_positional_arguments_reach_the_original(self):
        """A caller that forwards the original's arguments positionally, as a
        subclass calling super() may, gets the same decision as a keyword call."""
        original = Mock()
        pages = torch.tensor([1], dtype=torch.int64)
        with patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(pp_size=1),
        ):
            keep_early_send_during_load_back(original, "sched", "req", pages, False)
        original.assert_called_once_with("sched", "req", pages, True)
        # A batch without a load-back keeps its send under PP too.
        original.reset_mock()
        with patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(pp_size=2),
        ):
            keep_early_send_during_load_back(original, "sched", "req", pages, True)
        original.assert_called_once_with("sched", "req", pages, True)

    def test_hook_is_registered_on_the_early_send_method(self):
        """The hook only takes effect while the plugin registers it on the method
        run_batch calls; a rename, a dropped registration or an override in
        Scheduler must fail here, not silently drop the hook."""
        import pkgutil

        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.hooks import HOOKS

        (spec,) = early_send_load_back_hook_specs()
        self.assertIn(spec, HOOKS)
        self.assertIs(spec[2], HookType.AROUND)
        self.assertIs(
            pkgutil.resolve_name(spec[0]),
            SchedulerDisaggregationPrefillMixin.maybe_send_cached_prefix_chunk,
        )
        self.assertIs(
            Scheduler.maybe_send_cached_prefix_chunk,
            SchedulerDisaggregationPrefillMixin.maybe_send_cached_prefix_chunk,
        )


class _ForwardingLoadBackScheduler(_LoadBackScheduler):
    """Runs run_batch through an embedding forward and logs each KV send, the
    forward and each wait on the load event, in order."""

    def __init__(self, *, cache_controller, log):
        super().__init__()
        self.future_map = None
        self.resolve_forward_inputs = Mock()
        self.enable_unified_cache_external_linker = False
        self._maybe_report_active_ranks = Mock()
        self.tree_cache = SimpleNamespace(cache_controller=cache_controller)
        # The overlap embedding path, without separate streams.
        self.record_batch_in_overlap = Mock()
        self.forward_stream_ctx = contextlib.nullcontext()
        self.use_overlap_streams = False
        self.enable_unified_memory = False

        def send_kv_chunk(req, last_chunk, end_idx):
            log.append(("send", end_idx))
            req.start_send_idx = end_idx

        self.send_kv_chunk = Mock(side_effect=send_kv_chunk)

        def forward(batch):
            log.append(("forward",))
            return SimpleNamespace(embeddings=[], pooled_hidden_states=None), False

        self.tp_worker = SimpleNamespace(forward_batch_embedding=forward)

    @property
    def is_generation(self):
        return False


def _controller(cls, log):
    """A controller of ``cls`` whose consumer slot 0 holds the batch's load event."""
    controller = object.__new__(cls)
    event = SimpleNamespace(synchronize=lambda: log.append(("loads landed",)))
    controller.layer_done_counter = SimpleNamespace(events=[event, None])
    return controller


class TestEarlySendLoadedPrefix:
    """Prefix pages 0 and 1 hold 64 tokens each; the build's load-back fills page
    1, so the early send before the forward stops at token 64."""

    def _run(
        self,
        *,
        controller_cls=None,
        prefix_len=128,
        pending_bootstrap=False,
        enable_staging=False,
        enable_overlap=False,
        inflight_page_ids=None,
        tree_cache=None,
        pp_size=1,
    ):
        log = []
        scheduler = _ForwardingLoadBackScheduler(
            cache_controller=_controller(
                controller_cls or TpuDMAHiCacheController, log
            ),
            log=log,
        )
        scheduler.enable_staging = enable_staging
        scheduler.enable_overlap = enable_overlap
        scheduler.scheduler_extension._inflight_kv_write_page_ids = inflight_page_ids
        if tree_cache is not None:
            scheduler.tree_cache = tree_cache
        req = SimpleNamespace(
            prefix_len=prefix_len,
            host_hit_length=64,
            start_send_idx=0,
            pending_bootstrap=pending_bootstrap,
            early_send_prefix_end=None,
            kv=SimpleNamespace(req_pool_idx=0),
        )
        batch = SimpleNamespace(
            reqs=[req],
            add_inflight_step=Mock(),
            hicache_consumer_index=0,
            hicache_load_page_ids=torch.tensor([1], dtype=torch.int64),
            extend_num_tokens=32,
            forward_mode=SimpleNamespace(
                is_prebuilt=lambda: False, is_extend=lambda: True
            ),
            chunked_req=None,
        )
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(pp_size=pp_size),
            ),
        ):
            send_loaded_prefix_after_launch(Scheduler.run_batch, scheduler, batch)
        return log

    @pytest.mark.parametrize(
        "controller_cls",
        [TpuDMAHiCacheController, TpuDMAHybridCacheController],
        ids=lambda cls: cls.__name__,
    )
    def test_loaded_prefix_goes_early_once_the_loads_land(self, controller_cls):
        """The loaded part is sent only after the forward launch and the wait on
        the build's load event, never before the copy can have landed."""
        assert self._run(controller_cls=controller_cls) == [
            ("send", 64),
            ("forward",),
            ("loads landed",),
            ("send", 128),
        ]

    def test_torch_tpu_controller_keeps_the_loaded_prefix_for_the_final_send(self):
        """The torch_tpu controller's load event fires before its deferred scatter
        writes the pages, so waiting on it does not make them safe to send."""
        from sglang_tpu.tpu_cache_controller import TpuHiCacheController

        assert self._run(controller_cls=TpuHiCacheController) == [
            ("send", 64),
            ("forward",),
        ]

    def test_declined_load_back_stops_at_the_device_prefix(self):
        """A declined load-back adds nothing to prefix_len, so the send after the
        forward covers the device prefix and never reaches into the host hit."""
        assert self._run(prefix_len=64) == [
            ("forward",),
            ("loads landed",),
            ("send", 64),
        ]

    def test_overlap_holds_back_pages_the_previous_forward_writes(self):
        """Under overlap the previous forward may still write a matched page; the
        send after the launch stops before it, like the send before the launch."""
        log = self._run(
            enable_overlap=True,
            inflight_page_ids=torch.tensor([1], dtype=torch.int64),
        )
        assert log == [("send", 64), ("forward",), ("loads landed",)]

    @pytest.mark.parametrize("setup", ["staging", "pp", "linker"])
    def test_unsupported_setups_do_not_wait_or_send_after_the_forward(self, setup):
        """Staging sends into slots fixed at the first batch, PP stages share no
        load ordering with this send, and a cache linker numbers its own loads;
        none of them waits on the controller or sends the loaded part early."""
        if setup == "staging":
            kwargs = {"enable_staging": True}
        elif setup == "pp":
            kwargs = {"pp_size": 2}
        else:
            linker_tree = object.__new__(UnifiedRadixCache)
            linker_tree.cache_controller = _controller(TpuDMAHiCacheController, [])
            linker_tree.linker = Mock()
            kwargs = {"tree_cache": linker_tree}
        log = self._run(**kwargs)
        assert ("loads landed",) not in log
        assert ("send", 128) not in log

    def test_request_awaiting_bootstrap_is_not_sent(self):
        """A request whose decode side has not bootstrapped has no transfer to
        send into yet, so it gets no send before or after the forward."""
        assert self._run(pending_bootstrap=True) == [("forward",), ("loads landed",)]

    def test_hook_is_registered_on_run_batch(self):
        """The hook only takes effect while the plugin registers it on the method
        the event loops call; a rename or a dropped registration must fail here."""
        import pkgutil

        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.hooks import HOOKS

        (spec,) = early_send_loaded_prefix_hook_specs()
        assert spec in HOOKS
        assert spec[2] is HookType.AROUND
        assert pkgutil.resolve_name(spec[0]) is Scheduler.run_batch


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
