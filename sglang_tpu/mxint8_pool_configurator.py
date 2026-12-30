# SPDX-License-Identifier: Apache-2.0
"""MXINT8 KV pricing for the in-tree memory pool configurators.

The in-tree configurators size MXINT8 target and draft pools through
``MemoryPoolConfigurator.mxint8_bytes_per_token``, which only the platform
that stores MXINT8 KV can answer. ``TpuSRTPlatform.get_pool_configurator_cls``
returns the in-tree class chosen for the server with that one method added.
"""

from __future__ import annotations

import functools

from sglang.srt.model_executor.pool_configurator import MemoryPoolConfigurator
from sglang_tpu.kv_mxint8 import cache_bytes_per_token


def uses_mxint8_kv(kvc) -> bool:
    """Whether the target or the draft KV of ``kvc`` may be stored as MXINT8.

    A superset of the configurators' own test (a DFLASH draft served by FA4
    keeps an unquantized cache), which is safe: the added method is only
    called for MXINT8 pools.
    """
    from sglang.srt.runtime_context import get_spec

    return (
        kvc.kv_cache_dtype_str == "mxint8"
        or get_spec().speculative_draft_kv_cache_dtype == "mxint8"
    )


class _Mxint8Pricing:
    def mxint8_bytes_per_token(
        self,
        head_num: int,
        head_dim: int,
        page_size: int,
        *,
        group_size: int,
        layout: str,
    ) -> int:
        return cache_bytes_per_token(
            head_num, head_dim, page_size, group_size=group_size, layout=layout
        )


@functools.cache
def mxint8_pool_configurator_cls(
    default: type[MemoryPoolConfigurator],
) -> type[MemoryPoolConfigurator]:
    """``default`` with MXINT8 pricing; one class per in-tree configurator."""
    return type(
        f"Mxint8{default.__name__}",
        (_Mxint8Pricing, default),
        {"__module__": __name__, "__doc__": default.__doc__},
    )
