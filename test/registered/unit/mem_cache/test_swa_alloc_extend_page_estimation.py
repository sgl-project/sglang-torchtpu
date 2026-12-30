"""Regression for SWA alloc_extend page estimation.

Old gate in SWATokenToKVPoolAllocator.alloc_extend added one full page_size
per request unconditionally, refusing extends that fit inside the request's
last partial page. Fix replaces with get_num_new_pages-based gating.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _make_self(*, page_size: int, full_available: int, swa_available: int):
    full_indices = torch.tensor([10, 11], dtype=torch.int64)
    swa_indices = torch.tensor([20, 21], dtype=torch.int64)
    full_to_swa_index_mapping = torch.zeros(64, dtype=torch.int64)

    def new_pages_available(num_full_pages: int, num_swa_pages: int) -> bool:
        return (
            num_full_pages <= full_available // page_size
            and num_swa_pages <= swa_available // page_size
        )

    def set_full_to_swa_mapping(
        full_indices: torch.Tensor, swa_indices: torch.Tensor
    ) -> None:
        full_to_swa_index_mapping[full_indices] = swa_indices

    return SimpleNamespace(
        page_size=page_size,
        swa_page_size=page_size,
        # alloc_extend reads _swa_req_ring; pin the paged-SWA path.
        _swa_req_ring=False,
        full_attn_allocator=SimpleNamespace(
            available_size=lambda: full_available,
            alloc_extend=MagicMock(return_value=full_indices),
        ),
        swa_attn_allocator=SimpleNamespace(
            available_size=lambda: swa_available,
            alloc_extend=MagicMock(return_value=swa_indices),
        ),
        translate_loc_from_full_to_swa=lambda last_loc: last_loc,
        new_pages_available=new_pages_available,
        set_full_to_swa_mapping=set_full_to_swa_mapping,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
    )


def _call(stub, *, prefix_lens_cpu, seq_lens_cpu, extend_num_tokens):
    return SWATokenToKVPoolAllocator.alloc_extend(
        stub,
        prefix_lens=prefix_lens_cpu,
        prefix_lens_cpu=prefix_lens_cpu,
        seq_lens=seq_lens_cpu,
        seq_lens_cpu=seq_lens_cpu,
        last_loc=torch.tensor(
            [int(p) - 1 for p in prefix_lens_cpu.tolist()], dtype=torch.int64
        ),
        extend_num_tokens=extend_num_tokens,
    )


class TestSWAAllocExtendPageEstimation(CustomTestCase):
    def test_tpu_host_output_buffer_maps_from_host_copies(self):
        """With a caller host buffer, the mapping must be written from host
        indices: the buffer for full, a host return for SWA."""
        stub = _make_self(page_size=8, full_available=16, swa_available=16)
        prefix = torch.tensor([7, 7], dtype=torch.int64)
        seq = torch.tensor([8, 8], dtype=torch.int64)
        # The real full allocator fills this buffer; distinct values show which
        # tensor the mapping reads.
        out_indices_cpu = torch.tensor([12, 13], dtype=torch.int32)

        result = SWATokenToKVPoolAllocator.alloc_extend(
            stub,
            prefix_lens=prefix,
            prefix_lens_cpu=prefix,
            seq_lens=seq,
            seq_lens_cpu=seq,
            last_loc=prefix - 1,
            extend_num_tokens=2,
            out_indices_cpu=out_indices_cpu,
        )

        self.assertIsNotNone(result)
        self.assertIs(
            stub.full_attn_allocator.alloc_extend.call_args.kwargs["out_indices_cpu"],
            out_indices_cpu,
        )
        swa_kwargs = stub.swa_attn_allocator.alloc_extend.call_args.kwargs
        self.assertNotIn("out_indices_cpu", swa_kwargs)
        self.assertTrue(swa_kwargs["return_host"])
        self.assertEqual(stub.full_to_swa_index_mapping[[12, 13]].tolist(), [20, 21])
        self.assertEqual(stub.full_to_swa_index_mapping[[10, 11]].tolist(), [0, 0])

    def test_zero_new_pages_must_succeed(self):
        # Old: 2 + 2*8 = 18 > 16 -> would refuse.
        # New: prefix 5 -> 6 stays in page 0, 0 new pages.
        stub = _make_self(page_size=8, full_available=16, swa_available=16)
        result = _call(
            stub,
            prefix_lens_cpu=torch.tensor([5, 5], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([6, 6], dtype=torch.int64),
            extend_num_tokens=2,
        )
        self.assertIsNotNone(result)
        stub.full_attn_allocator.alloc_extend.assert_called_once()
        stub.swa_attn_allocator.alloc_extend.assert_called_once()

    def test_one_new_page_fits(self):
        # Old: 6 + 2*8 = 22 > 16. New: 2 new pages == 16 // 8.
        stub = _make_self(page_size=8, full_available=16, swa_available=16)
        result = _call(
            stub,
            prefix_lens_cpu=torch.tensor([7, 7], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([10, 10], dtype=torch.int64),
            extend_num_tokens=6,
        )
        self.assertIsNotNone(result)

    def test_swa_last_loc_translated_only_for_partial_pages(self):
        # Only a partial page makes the SWA allocator read last_loc, so the
        # full-to-SWA translate (a D2H read on TPU) must run exactly then.
        for prefix, seq, translated in (
            ([0, 8, 16], [3, 12, 20], False),
            ([8, 10], [12, 12], True),
        ):
            with self.subTest(prefix=prefix):
                stub = _make_self(page_size=8, full_available=64, swa_available=64)
                stub.translate_loc_from_full_to_swa = MagicMock(
                    side_effect=lambda last_loc: last_loc + 100
                )
                last_loc = torch.tensor([p - 1 for p in prefix], dtype=torch.int64)
                prefix_t = torch.tensor(prefix, dtype=torch.int64)
                seq_t = torch.tensor(seq, dtype=torch.int64)
                SWATokenToKVPoolAllocator.alloc_extend(
                    stub,
                    prefix_lens=prefix_t,
                    prefix_lens_cpu=prefix_t,
                    seq_lens=seq_t,
                    seq_lens_cpu=seq_t,
                    last_loc=last_loc,
                    extend_num_tokens=int((seq_t - prefix_t).sum()),
                )
                swa_last_loc = stub.swa_attn_allocator.alloc_extend.call_args.args[4]
                if translated:
                    stub.translate_loc_from_full_to_swa.assert_called_once_with(
                        last_loc
                    )
                    self.assertTrue(torch.equal(swa_last_loc, last_loc + 100))
                else:
                    stub.translate_loc_from_full_to_swa.assert_not_called()
                    self.assertIs(swa_last_loc, last_loc)

    def test_full_pool_genuinely_insufficient(self):
        stub = _make_self(page_size=8, full_available=8, swa_available=64)
        result = _call(
            stub,
            prefix_lens_cpu=torch.tensor([8, 8, 8, 8, 8], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([9, 9, 9, 9, 9], dtype=torch.int64),
            extend_num_tokens=5,
        )
        self.assertIsNone(result)
        stub.full_attn_allocator.alloc_extend.assert_not_called()

    def test_swa_pool_genuinely_insufficient(self):
        stub = _make_self(page_size=8, full_available=64, swa_available=8)
        result = _call(
            stub,
            prefix_lens_cpu=torch.tensor([8, 8, 8, 8, 8], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([9, 9, 9, 9, 9], dtype=torch.int64),
            extend_num_tokens=5,
        )
        self.assertIsNone(result)
        stub.swa_attn_allocator.alloc_extend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
