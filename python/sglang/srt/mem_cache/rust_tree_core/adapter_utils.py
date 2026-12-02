"""Cache-interface conversions shared by native tree adapters.

Keep this module independent of extension loaders so each backend loads only
its own native bindings.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.unified_cache.unified_tree_core import _placeholder_device

if TYPE_CHECKING:
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams


def tree_device(params: CacheInitParams) -> torch.device:
    """Follow the index table, which may live separately from the KV tensors."""
    device = torch.device(_placeholder_device(params))
    if device.type == "cpu" or device.index is not None:
        return device
    if device.type == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    accelerator = torch.accelerator.current_accelerator()
    if accelerator is None or accelerator.type != device.type:
        raise ValueError(
            f"the tree lives on {device} but this process's accelerator is "
            f"{accelerator}; the index table must name its device index"
        )
    return torch.device(device.type, torch.accelerator.current_device_index())
