"""Unit tests for the P/D decode batch-change eager storm fixes."""

from __future__ import annotations

from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation import decode_schedule_batch_mixin
from sglang.srt.mem_cache.kv.state_storage import write_mamba_index_mapping
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_rpa_base import BaseTpuPallasRpaAttnBackend
from sglang_tpu.experimental.sampling.sampling_batch_info import HostPaddedSamplingInfo
from sglang_tpu.host_metadata_cache import HostMetadataCache
from sglang_tpu.mamba_pool import AT_SLOT


class TestRpaSharedPageIndicesCache(CustomTestCase):
    def test_shared_page_indices_cache_across_backends_and_invalidation(self):
        req_to_token = torch.zeros((8, 64), dtype=torch.int32)
        req_to_token[1, 0] = 16
        req_to_token[1, 16] = 32
        req_to_token[2, 0] = 48
        pool = SimpleNamespace(req_to_token=req_to_token)

        def make_backend():
            b = object.__new__(BaseTpuPallasRpaAttnBackend)
            b.req_to_token_pool = pool
            b._host_metadata_cache = HostMetadataCache()
            b._page_stride = 16
            b._host_page_cols = None
            return b

        target_b = make_backend()
        draft_b = make_backend()
        rows = torch.tensor([1, 2, 0, 0], dtype=torch.int64)
        device = torch.device("cpu")

        cpu1, dev1 = target_b._get_page_indices_metadata(
            req_to_token=req_to_token,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            device=device,
        )
        # Second backend on same pool gets exact same tensor without rebuilding.
        cpu2, dev2 = draft_b._get_page_indices_metadata(
            req_to_token=req_to_token,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            device=device,
        )
        self.assertIs(cpu1, cpu2)
        self.assertIs(dev1, dev2)
        self.assertEqual(cpu1[:8].tolist(), [1, 2, 0, 0, 3, 0, 0, 0])

        # Mutating req_to_token bumps _version and invalidates the shared cache.
        req_to_token[2, 16] = 64
        cpu3, dev3 = draft_b._get_page_indices_metadata(
            req_to_token=req_to_token,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            device=device,
        )
        self.assertEqual(cpu3[:8].tolist(), [1, 2, 0, 0, 3, 4, 0, 0])



if __name__ == "__main__":
    unittest.main()
