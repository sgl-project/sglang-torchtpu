"""What fixes a KV page's bytes, so both roles move only pages they agree on."""

from __future__ import annotations

import hashlib
from typing import Any, Optional, Sequence

import numpy as np


def page_bytes(device_pool: Any) -> int:
    """Host bytes of one page of ``device_pool``: every page-major tensor's
    padded page, as raiden allocates it."""
    from sglang_tpu.tpu_dma_hicache import page_major_tensors

    return sum(
        int(np.prod(t.shape[1:])) * t.element_size()
        for t in page_major_tensors(device_pool)
    )


def format_tag(
    *, device_pools: Sequence[Optional[Any]], model_path: str, revision: Optional[str]
) -> str:
    """The model and the page layout of each pool (full, then sliding window):
    every page-major tensor's dtype and page dims. A page stored under another
    tag is never read. The model is part of it: the dims say nothing about the
    weights that produced the KV, so a rolling upgrade must not mix them."""
    from sglang_tpu.tpu_dma_hicache import page_major_tensors

    layout = [
        [(str(t.dtype), tuple(t.shape[1:])) for t in page_major_tensors(pool)]
        if pool is not None
        else None
        for pool in device_pools
    ]
    digest = hashlib.blake2b(repr(layout).encode(), digest_size=8).hexdigest()
    return f"{model_path}@{revision or ''}/{digest}"
