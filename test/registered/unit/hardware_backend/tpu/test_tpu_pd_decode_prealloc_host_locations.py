"""A PD decode preallocation writes its KV locations into the request table.
When that table is host-resident (the TPU default) and the allocator computes
the locations on the host, it may take them on the host: a device copy would be
read straight back, and that read waits for the forward in flight. That wait
also kept the peer's KV behind the forward's last writes to freed memory, so it
goes only where the KV free fence covers all of that memory: pages, and state
entries the peer writes by page id."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    alloc_for_decode_prealloc,
)
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.allocator import swa as swa_allocator_mod
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.platforms import current_platform
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.kv_free_fence import install_kv_free_fence

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 4


def _table(*, host_resident: bool = True) -> ReqToTokenPool:
    table = ReqToTokenPool(
        size=1, max_context_len=8 * PAGE, device="cpu", enable_memory_saver=False
    )
    # A CPU pool is never host-resident by construction (that needs a tpu
    # device); set it as a TPU decode server's pool has it.
    table.host_resident = host_resident
    return table


def _fence(allocator) -> None:
    # As a PD decode server under overlap scheduling installs it.
    install_kv_free_fence(
        allocator,
        synchronize_device=lambda: None,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        copies_draft_tail=False,
    )


# The end-to-end cases build the allocator on the meta device: locations kept
# on the host come back as CPU tensors, uploaded ones as meta tensors, so the
# placement is observable without a TPU.
def _paged(
    *, fenced: bool = True, device: str = "cpu"
) -> TpuPagedTokenToKVPoolAllocator:
    allocator = TpuPagedTokenToKVPoolAllocator(
        size=8 * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device=device,
        kvcache=None,
        need_sort=False,
    )
    if fenced:
        _fence(allocator)
    return allocator


def _swa(
    *,
    ring_size=None,
    fenced: bool = True,
    device: str = "cpu",
    paged_allocator_cls=TpuPagedTokenToKVPoolAllocator,
) -> SWATokenToKVPoolAllocator:
    # Patch the platform boundary explicitly so the test selects the TPU (or
    # generic) paged sub-allocator and host/device SWA mapping on both
    # CPU-platform and TPU-platform runners.
    with (
        patch.object(
            current_platform,
            "get_paged_allocator_cls",
            return_value=paged_allocator_cls,
        ),
        patch.object(
            swa_allocator_mod,
            "_is_tpu",
            paged_allocator_cls is TpuPagedTokenToKVPoolAllocator,
        ),
    ):
        allocator = SWATokenToKVPoolAllocator(
            size=8 * PAGE,
            size_swa=4 * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device=device,
            kvcache=Mock(spec=BaseSWAKVPool, swa_req_ring_size=ring_size),
            need_sort=False,
            req_to_token_pool=_table(),
        )
    if fenced:
        _fence(allocator)
    return allocator


def _prealloc(allocator, table, *, swa_tail: bool = False, peer_state_types=()):
    """A three-page preallocation for one new request through ``allocator``."""
    return alloc_for_decode_prealloc(
        StaticKVStorage(table, allocator),
        allocator,
        req=SimpleNamespace(kv=ReqKvInfo()),
        fill_len=3 * PAGE,
        delta_len=3 * PAGE,
        prefix_len=0,
        total_prefix_len=0,
        prefix_indices=None,
        uses_swa_tail=swa_tail,
        window_tails=(
            dict.fromkeys(allocator.window_pool_names(), PAGE) if swa_tail else {}
        ),
        req_to_token_pool=table,
        peer_state_types=peer_state_types,
    )


class TestDecodePreallocHostLocations(CustomTestCase):
    def test_a_fenced_host_request_table_takes_host_locations(self):
        """Catches the paged preallocation uploading locations a fenced host
        request table takes on the host, or keeping them on the host for a
        device-resident table."""
        allocator = _paged(device="meta")
        kv_loc = _prealloc(allocator, _table())
        self.assertEqual(kv_loc.device.type, "cpu")
        self.assertTrue(torch.equal(kv_loc.long(), torch.arange(PAGE, 4 * PAGE)))
        allocator.clear()
        kv_loc = _prealloc(allocator, _table(host_resident=False))
        self.assertEqual(kv_loc.device.type, "meta")

    def test_the_swa_tail_hands_a_fenced_host_table_host_locations(self):
        """Catches the window-attention (SWA tail) path uploading the locations
        (StaticKVStorage.take_extend or alloc_extend_swa_tail dropping
        return_host), or keeping them on the host for unknown peer state."""
        for peer_state_types, device in (((StateType.SWA,), "cpu"), (None, "meta")):
            with self.subTest(peer_state_types=peer_state_types):
                table = _table()
                allocator = _swa(device="meta")
                kv_loc = _prealloc(
                    allocator, table, swa_tail=True, peer_state_types=peer_state_types
                )
                self.assertEqual(kv_loc.device.type, device)
                if device == "cpu":
                    self.assertTrue(
                        torch.equal(kv_loc.long(), torch.arange(PAGE, 4 * PAGE))
                    )

    def test_peer_state_written_by_request_row_keeps_the_upload(self):
        """Catches host locations taken while the peer writes state by request
        row (DeepSeek-V4 request state, a draft ring, recurrent state), which
        the fence does not hold, or for an unknown state list."""
        for peer_state_types in (
            None,
            (StateType.DSV4_REQUEST_STATE,),
            (StateType.SWA, StateType.REQUEST_ROW),
            (StateType.DRAFT_RING,),
            (StateType.MAMBA,),
            (StateType.SWA_RING,),
            (StateType.DSA_TAIL,),
        ):
            with self.subTest(peer_state_types=peer_state_types):
                kv_loc = _prealloc(
                    _paged(device="meta"), _table(), peer_state_types=peer_state_types
                )
                self.assertEqual(kv_loc.device.type, "meta")

    def test_peer_state_written_by_page_takes_host_locations(self):
        """Catches page-addressed peer state (which the fence holds) refused."""
        for peer_state_types in (
            (StateType.SWA,),
            (StateType.BLOCK_SCALE, StateType.BLOCK_SCALE_SWA),
            (StateType.DSA,),
        ):
            with self.subTest(peer_state_types=peer_state_types):
                kv_loc = _prealloc(
                    _paged(device="meta"), _table(), peer_state_types=peer_state_types
                )
                self.assertEqual(kv_loc.device.type, "cpu")

    def test_recurrent_state_slots_keep_the_upload(self):
        """Catches host locations taken by an allocator with recurrent state
        slots (a hybrid model's), which the fence does not hold, even when the
        peer reports only page-addressed state; the same allocator without
        them takes host locations."""
        for state, device in ((Mock(spec=StateStorage), "meta"), (None, "cpu")):
            with self.subTest(state=state):
                allocator = _paged(device="meta")
                # As KVCacheConfigurator wires a hybrid model's state pool.
                allocator.state = state
                kv_loc = _prealloc(
                    allocator, _table(), peer_state_types=(StateType.SWA,)
                )
                self.assertEqual(kv_loc.device.type, device)

    def test_without_the_kv_free_fence_the_locations_are_uploaded(self):
        """Catches host locations taken with nothing holding freed pages: the
        upload's read-back is what keeps the peer's KV behind the forward."""
        kv_loc = _prealloc(_paged(fenced=False, device="meta"), _table())
        self.assertEqual(kv_loc.device.type, "meta")

    def test_a_per_request_swa_ring_keeps_the_upload(self):
        """Catches host locations asked of a per-request SWA ring, whose rows the
        fence does not hold (the ring refuses them); the same allocator without a
        ring takes them."""
        for ring_size, device in ((2 * PAGE, "meta"), (None, "cpu")):
            with self.subTest(ring_size=ring_size):
                allocator = _swa(ring_size=ring_size, device="meta")
                kv_loc = _prealloc(
                    allocator,
                    _table(),
                    swa_tail=True,
                    peer_state_types=(StateType.SWA,),
                )
                self.assertEqual(kv_loc.device.type, device)

    def test_the_decode_queue_passes_the_peers_state_types(self):
        """Catches the decode queue not telling the preallocation what the peer
        writes (an unknown list keeps the upload): its preallocation of a
        page-addressed peer's request takes host locations."""
        table = _table()
        allocator = _paged(device="meta")
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.req_to_token_pool = table
        queue.tree_cache = None
        # The transfer engine's registration: what the peer writes.
        queue.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[StateType.SWA])
        )
        kv_loc = queue._alloc_for_decode_prealloc(
            allocator,
            req=SimpleNamespace(kv=ReqKvInfo()),
            fill_len=3 * PAGE,
            delta_len=3 * PAGE,
            prefix_len=0,
            total_prefix_len=0,
            prefix_indices=None,
            uses_swa_tail=False,
            window_tails={},
            req_to_token_pool=table,
        )
        self.assertEqual(kv_loc.device.type, "cpu")
        self.assertTrue(torch.equal(kv_loc.long(), torch.arange(PAGE, 4 * PAGE)))

    def test_a_per_request_swa_ring_refuses_host_locations(self):
        """Catches the ring allocator handing back host locations it cannot vouch for."""
        allocator = _swa(ring_size=2 * PAGE)
        lens = torch.tensor([0], dtype=torch.int64)
        seq = torch.tensor([2 * PAGE], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "per-request SWA ring"):
            allocator.alloc_extend_swa_tail(
                lens,
                lens,
                seq,
                seq,
                torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=2 * PAGE,
                swa_tail_len=PAGE,
                return_host=True,
            )

    def test_swa_tail_refuses_host_locations_it_does_not_compute(self):
        """Catches a device-computing allocator answering return_host with a
        read-back instead of failing (it has no host copy to hand back)."""
        # The platform boundary: a platform with the generic paged allocator
        # computes extend indices on the device (the SWA tail path needs pages,
        # so no token allocator stands in).
        allocator = _swa(fenced=False, paged_allocator_cls=PagedTokenToKVPoolAllocator)
        self.assertFalse(allocator.extend_indices_on_host)
        lens = torch.tensor([0], dtype=torch.int64)
        seq = torch.tensor([2 * PAGE], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "return_host"):
            allocator.alloc_extend_swa_tail(
                lens,
                lens,
                seq,
                seq,
                torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=2 * PAGE,
                swa_tail_len=PAGE,
                return_host=True,
            )


if __name__ == "__main__":
    unittest.main()
