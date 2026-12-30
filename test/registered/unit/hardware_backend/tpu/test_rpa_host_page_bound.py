"""CPU coverage for bounded RPA page gathers and sliding-window translation."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.attention_pallas_rpa_base import (
    BaseTpuPallasRpaAttnBackend,
    _import_dcp_helpers,
)
from sglang_tpu.host_metadata_cache import HostMetadataCache

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _BoundedBackend(BaseTpuPallasRpaAttnBackend):
    def _host_used_pages(self, forward_batch, pages_per_seq):
        return forward_batch.page_limit


def _backend(cls, *, hybrid=True, dcp=1):
    backend = object.__new__(cls)
    backend.page_size = 4
    backend._dcp = dcp
    backend._dcp_rank = dcp - 1
    backend._dcp_rank_tensor = torch.tensor([dcp - 1], dtype=torch.int32)
    if dcp > 1:
        backend._get_dcp_lens = _import_dcp_helpers()
    stride = backend.page_size * dcp
    backend._page_stride = stride
    backend.max_context_len = 8 * stride
    backend.kernel_spec = SimpleNamespace(is_batched=True)
    backend.decode_query_size = 1
    backend._distribution_cache = {}
    backend._host_page_cols = None
    backend._host_metadata_cache = HostMetadataCache()
    backend._is_hybrid_swa = hybrid
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.arange(24 * stride, dtype=torch.int32).reshape(3, 8 * stride)
    )
    # Neither translation maps page zero to zero. Translating the padding
    # instead of skipping it would expose nonzero pages in the tail.
    backend.token_to_kv_pool = SimpleNamespace(
        full_to_swa_index_mapping=(torch.arange(24 * stride) + 1) * stride
    )
    backend._swa_group_pages = torch.arange(512, dtype=torch.int32).reshape(2, 256) + 1
    return backend


def _build(backend, limit, *, host_lengths=None):
    decode = backend._dcp > 1
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE if decode else ForwardMode.TARGET_VERIFY,
        spec_info=None if decode else SimpleNamespace(num_tokens_per_req=2),
        seq_lens=torch.tensor([2, 6], dtype=torch.int32),
        seq_lens_cpu=host_lengths,
        req_pool_indices_cpu=torch.tensor([2, 1]),
        page_limit=limit,
    )
    return backend._build_metadata(batch, non_empty_bs=2)


def _pages(used):
    # Request rows 2 and 1 own pages 16..23 and 8..15, respectively.
    pages = torch.arange(8, 24, dtype=torch.int32).view(2, 8).flip(0)
    pages[:, used:] = 0
    return pages.flatten()


def _check_translation(metadata, used, stride=4):
    pages = _pages(used)
    swa = torch.where(pages != 0, pages * stride + 1, 0)
    groups = torch.stack([swa + 1, swa + 257])
    groups[:, pages == 0] = 0
    torch.testing.assert_close(metadata.swa_page_indices, swa)
    torch.testing.assert_close(metadata.swa_group_page_indices, groups)


def test_host_bound_grows_and_shrinks_with_shared_page_cache():
    backend = _backend(_BoundedBackend)
    short = _build(backend, 2)
    torch.testing.assert_close(short.page_indices, _pages(2))
    _check_translation(short, 2)

    wider = _build(backend, 5)
    torch.testing.assert_close(wider.page_indices, _pages(5))
    _check_translation(wider, 5)

    # A wider gather is reusable, but its extra pages must not be translated.
    narrow = _build(backend, 2)
    assert narrow.page_indices is wider.page_indices
    _check_translation(narrow, 2)


@pytest.mark.parametrize("dcp", [1, 2])
def test_default_hybrid_lookup_keeps_every_page(dcp):
    backend = _backend(BaseTpuPallasRpaAttnBackend, dcp=dcp)
    metadata = _build(backend, 2, host_lengths=[2, 6])
    torch.testing.assert_close(metadata.page_indices, _pages(8))
    _check_translation(metadata, 8, stride=4 * dcp)


def test_uncached_swa_bound_uses_widened_dcp_stride_without_groups():
    backend = _backend(_BoundedBackend, dcp=2)
    backend._host_metadata_cache = None
    backend._swa_group_pages = None
    metadata = _build(backend, 1, host_lengths=[2, 6])
    torch.testing.assert_close(metadata.page_indices, _pages(1))
    assert metadata.swa_page_indices.tolist() == [129] + [0] * 7 + [65] + [0] * 7
    assert metadata.swa_group_page_indices is None


@pytest.mark.parametrize("limit,used", [(2, 2), (8, 6)])
def test_non_swa_uses_tighter_of_backend_and_host_length_bounds(limit, used):
    # Six tokens plus two verify tokens occupy two pages, with four spare.
    backend = _backend(_BoundedBackend, hybrid=False)
    metadata = _build(backend, limit, host_lengths=[2, 6])
    torch.testing.assert_close(metadata.page_indices, _pages(used))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
