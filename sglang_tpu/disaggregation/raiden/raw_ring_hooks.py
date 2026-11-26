"""Name a request's raw ring page on both Prefill and Decode for Raiden P/D.

The pooled DSA indexer's raw ring (SGLANG_TPU_DSA_KPOOL_RAW_RING) keeps a
request's raw key|gate rows by request slot, so a P/D transfer cannot land
them by page id. Only the open pool on the request's last prompt page is read
back during decode, so Prefill and Decode each name the ring page holding the
request's last prompt token (`len(origin_input_ids) - 1`).
"""

from __future__ import annotations

import functools
from typing import Any, Callable

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import pre_alloc_fill_len

_is_installed = False


def _kv_pool_of(owner: Any) -> Any:
    pool = getattr(owner, "token_to_kv_pool", None)
    if pool is None:
        alloc = getattr(owner, "token_to_kv_pool_allocator", None)
        if alloc is not None:
            pool = alloc.get_kvcache()
    return pool


def _send_kv_metadata(
    upstream: Callable, queue: DecodePreallocQueue, decode_req: Any, *args, **kwargs
) -> Any:
    from sglang_tpu.attention_pallas_mla_sparse import _split_pool

    pool = _split_pool(_kv_pool_of(queue))
    if getattr(pool, "raw_ring_pages_cnt", 0):
        rows = kwargs.get("receive_rows")
        fill_len = rows[1] if rows is not None else pre_alloc_fill_len(decode_req.req)
        if fill_len > 0:
            decode_req.kv_receiver.raw_ring_page = pool.raw_ring_page(
                int(decode_req.req.kv.req_pool_idx), int(fill_len) - 1
            )
    return upstream(queue, decode_req, *args, **kwargs)


def _send_kv_chunk(
    upstream: Callable,
    scheduler: Any,
    req: Any,
    last_chunk: bool = False,
    end_idx: Any = None,
) -> Any:
    if last_chunk and getattr(req, "disagg_kv_sender", None) is not None:
        from sglang_tpu.attention_pallas_mla_sparse import _split_pool

        pool = _split_pool(_kv_pool_of(scheduler))
        if getattr(pool, "raw_ring_pages_cnt", 0):
            seq_len = min(int(req.extend_end), len(req.origin_input_ids))
            if seq_len > 0:
                req.disagg_kv_sender.raw_ring_page = pool.raw_ring_page(
                    int(req.kv.req_pool_idx), seq_len - 1
                )
    return upstream(scheduler, req, last_chunk=last_chunk, end_idx=end_idx)


def install() -> None:
    global _is_installed
    if _is_installed:
        return
    _is_installed = True
    upstream_decode = DecodePreallocQueue._send_kv_metadata

    @functools.wraps(upstream_decode)
    def decode_wrapper(*args, **kwargs):
        return _send_kv_metadata(upstream_decode, *args, **kwargs)

    DecodePreallocQueue._send_kv_metadata = decode_wrapper

    upstream_prefill = SchedulerDisaggregationPrefillMixin._send_kv_chunk

    @functools.wraps(upstream_prefill)
    def prefill_wrapper(*args, **kwargs):
        return _send_kv_chunk(upstream_prefill, *args, **kwargs)

    SchedulerDisaggregationPrefillMixin._send_kv_chunk = prefill_wrapper
