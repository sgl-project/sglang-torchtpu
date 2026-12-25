"""CPU unit tests for the host copies a TPU P/D decode keeps of a retracted request.

A retracted Kimi-K3.1 request leaves its sparse-MLA pages (NoPE, RoPE and DSA
index keys) and its KDA conv and recurrent state on the host, and resumes on new
pages and a new state slot. The copies go through ``HybridLinearKVPool``, as
``Req.offload_kv_cache`` and ``Req.load_kv_cache`` call them.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from sglang.srt.mem_cache.common import retraction_needs_rebootstrap
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import kv_page_write
from sglang_tpu.kv_pool import TpuDcpSplitMLATokenToKVPool, TpuSplitMLATokenToKVPool
from sglang_tpu.mamba_pool import TpuMambaPool

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 16
NUM_PAGES = 8
MLA_LAYERS = [3, 7]
KDA_LAYERS = [0, 1, 2, 4, 5, 6]


def _split_pool(cls=TpuSplitMLATokenToKVPool, **kwargs):
    return cls(
        size=PAGE_SIZE * NUM_PAGES,
        page_size=PAGE_SIZE,
        dtype=torch.float8_e4m3fn,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        layer_num=len(MLA_LAYERS),
        device="cpu",
        enable_memory_saver=False,
        index_head_dim=128,
        # Kimi-K3.1: every MLA layer runs its own indexer.
        index_key_layers=[True] * len(MLA_LAYERS),
        **kwargs,
    )


def _mamba_pool(**kwargs):
    shape = KimiLinearStateShape.create(
        tp_world_size=1, num_heads=2, head_dim=8, conv_kernel_size=4
    )
    return TpuMambaPool(
        size=4,
        spec_state_size=4,
        cache_params=KimiLinearCacheParams(shape=shape, layers=KDA_LAYERS),
        mamba_layer_ids=KDA_LAYERS,
        device="cpu",
        **kwargs,
    )


def _hybrid_pool(full, mamba) -> HybridLinearKVPool:
    # Only what the host copies read; the real constructor needs a model config.
    pool = object.__new__(HybridLinearKVPool)
    pool.full_kv_pool = full
    pool.mamba_pool = mamba
    pool._mamba_translate = lambda ids: ids
    return pool


def _fill(tensors, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    for tensor in tensors:
        if tensor.dtype == torch.uint8:
            values = torch.randint(0, 256, tensor.shape, generator=generator)
        else:
            values = torch.randn(tensor.shape, generator=generator)
        tensor.copy_(values.to(tensor.dtype))


def _token_slots(pages: list[int], num_tokens: int) -> torch.Tensor:
    """A request's token slots: its tokens fill ``pages`` in order."""
    slots = [p * PAGE_SIZE + i for p in pages for i in range(PAGE_SIZE)]
    return torch.tensor(slots[:num_tokens])


class TestRetractionHostCopy(CustomTestCase):
    def setUp(self):
        self.full = _split_pool()
        self.mamba = _mamba_pool()
        self.pool = _hybrid_pool(self.full, self.mamba)
        self.pages = [buf for _, buf in self.full.transfer_page_buffers()]
        self.states = self.mamba.get_state()
        _fill(self.pages + self.states, seed=0)

    def test_request_resumes_on_new_pages_and_slot(self):
        # 20 tokens: all of page 3 and four slots of page 5; state slot 2.
        saved = self.pool.get_cpu_copy(
            _token_slots([3, 5], 20), mamba_indices=torch.tensor([2])
        )
        saved_pages = [buf[[3, 5]].clone() for buf in self.pages]
        saved_rows = [state[2].clone() for state in self.states]
        # Other requests reuse its memory while it waits.
        _fill(self.pages + self.states, seed=1)
        pages_before = [buf.clone() for buf in self.pages]
        states_before = [state.clone() for state in self.states]

        self.pool.load_cpu_copy(
            saved, _token_slots([7, 2], 20), mamba_indices=torch.tensor([4])
        )

        for buf, want, before in zip(self.pages, saved_pages, pages_before):
            self.assertTrue(torch.equal(buf[[7, 2]], want))
            others = [p for p in range(buf.shape[0]) if p not in (7, 2)]
            self.assertTrue(torch.equal(buf[others], before[others]))
        for state, want, before in zip(self.states, saved_rows, states_before):
            self.assertTrue(torch.equal(state[4], want))
            others = [r for r in range(state.shape[0]) if r != 4]
            self.assertTrue(torch.equal(state[others], before[others]))

    def test_copy_holds_every_buffer_a_transfer_moves(self):
        kv_cpu, _ = self.pool.get_cpu_copy(
            _token_slots([1, 6, 4], 40), mamba_indices=torch.tensor([1])
        )
        # NoPE, RoPE and index keys of both MLA layers.
        self.assertEqual(len(kv_cpu), 3 * len(MLA_LAYERS))
        for runs, buf in zip(kv_cpu, self.pages):
            self.assertTrue(all(host.device.type == "cpu" for host in runs))
            self.assertTrue(torch.equal(torch.cat(runs), buf[[1, 6, 4]]))

    def test_copies_take_power_of_two_page_counts(self):
        # Each device gather or page write of a new page count compiles a new
        # program, so every page count is copied in power-of-two runs.
        write_pages = kv_page_write.write_pages_torch
        for num_pages in range(1, NUM_PAGES):
            with self.subTest(num_pages=num_pages):
                old, new = list(range(num_pages)), list(range(num_pages))[::-1]
                num_tokens = num_pages * PAGE_SIZE - 3
                saved = self.full.get_cpu_copy(_token_slots(old, num_tokens))
                want = [buf[old].clone() for buf in self.pages]
                written = []

                def record(block_ids, pages, kv):
                    written.append(block_ids.numel())
                    write_pages(block_ids, pages, kv)

                with mock.patch.object(kv_page_write, "write_pages_torch", record):
                    self.full.load_cpu_copy(saved, _token_slots(new, num_tokens))

                gathered = [host.shape[0] for runs in saved for host in runs]
                for count in gathered + written:
                    self.assertEqual(count & (count - 1), 0, count)
                self.assertEqual(sum(written), num_pages * len(self.pages))
                for buf, pages in zip(self.pages, want):
                    self.assertTrue(torch.equal(buf[new], pages))

    def test_resume_on_another_page_count_is_refused(self):
        saved = self.pool.get_cpu_copy(
            _token_slots([3, 5], 20), mamba_indices=torch.tensor([2])
        )
        with self.assertRaises(ValueError):
            self.pool.load_cpu_copy(
                saved, _token_slots([7, 2, 1], 40), mamba_indices=torch.tensor([4])
            )


class TestUnsupportedHostCopies(CustomTestCase):
    def test_dcp_pool_refuses(self):
        # Under DCP a page id addresses this rank's stripe of the page.
        pool = _split_pool(TpuDcpSplitMLATokenToKVPool, index_dcp=1)
        with self.assertRaises(NotImplementedError):
            pool.get_cpu_copy(_token_slots([1], 4))
        with self.assertRaises(NotImplementedError):
            pool.load_cpu_copy([], _token_slots([1], 4))

    def test_state_with_checkpoint_windows_refuses(self):
        # With speculation a slot's committed state can sit in its window, so
        # a P/D decode has the prefill recompute a retracted request instead.
        pool = _mamba_pool(speculative_num_draft_tokens=2)
        with self.assertRaises(NotImplementedError):
            pool.get_cpu_copy(torch.tensor([1]))
        for mamba, copies in ((_mamba_pool(), True), (pool, False)):
            state = StateStorage.empty("mamba")
            state.pool = mamba
            allocator = SimpleNamespace(state=state, get_kvcache=lambda: object())
            self.assertEqual(mamba.copies_slots_to_host, copies)
            self.assertEqual(retraction_needs_rebootstrap(allocator), not copies)


if __name__ == "__main__":
    unittest.main()
