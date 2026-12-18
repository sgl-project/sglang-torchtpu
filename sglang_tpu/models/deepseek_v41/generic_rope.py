# SPDX-License-Identifier: Apache-2.0
"""Free the generic RoPE wrappers of a DeepSeek-V4.1 TPU target
(SGLANG_TPU_DSV41_DROP_GENERIC_ROPE).

Every MQALayer builds ``self.rotary_emb`` through core's RoPE factory. At a 1M
context the two shared instances (SWA and compressed YaRN) hold [max_pos, 64] bf16
cos/sin caches plus a [max_pos, 128] TPU table: 0.5 GiB per rank. On TPU nothing
reads them. Attention, the KV writers, the DSpark draft and the verify megakernel
read the layer's ``freqs_cis``. The wrapper's readers are the ratio-4/128
compressor and indexer (absent at compress ratios 0, 1 and 2) and the NPU RoPE.

Freed after the weights are processed, before the KV pool is sized, so the bytes
go to the pool. Each layer keeps a DroppedRope in place of the wrapper: calling it
or reading its tables raises, so a reader added later fails at once instead of
reading freed tables.
"""

from __future__ import annotations

import gc
import logging
import weakref

import torch

logger = logging.getLogger(__name__)

# Compress ratios whose layers build no compressor or indexer reading the wrapper.
FREE_RATIOS = (0, 1, 2)
# Wrapper tables a reader would use (RotaryEmbedding and the TPU YaRN variant).
_TABLE_ATTRS = frozenset({"cos_sin_cache", "_tpu_cos_sin", "_tpu_rot"})


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_DROP_GENERIC_ROPE.get()


class DroppedRope(torch.nn.Module):
    """Stands in for a freed generic RoPE wrapper: holds no tensor, and calling it or
    reading one of its tables raises."""

    _MESSAGE = (
        "this DeepSeek-V4.1 layer's generic RoPE wrapper was freed "
        "(SGLANG_TPU_DSV41_DROP_GENERIC_ROPE); read the layer's freqs_cis instead"
    )

    def forward(self, *args, **kwargs):
        raise RuntimeError(self._MESSAGE)

    def __getattr__(self, name: str):
        if name in _TABLE_ATTRS:
            raise RuntimeError(f"{name}: {self._MESSAGE}")
        return super().__getattr__(name)


def _layers(model: torch.nn.Module) -> list:
    return [
        m
        for m in model.modules()
        if type(m).__name__ == "MQALayer"
        and isinstance(getattr(m, "rotary_emb", None), torch.nn.Module)
        and not isinstance(m.rotary_emb, DroppedRope)
    ]


def _inventory(ropes: list) -> tuple[int, list, list]:
    """(bytes of the distinct storages, weak references to the modules, weak
    references to the table storages). The storage references also see a
    surviving alias (``.data``, ``.detach()``, a view) that a tensor reference
    would miss."""
    from torch.multiprocessing.reductions import StorageWeakRef

    storages = {}
    for rope in ropes:
        for buf in rope.buffers():
            storage = buf.untyped_storage()
            if storage.data_ptr() not in storages:
                storages[storage.data_ptr()] = (
                    storage.nbytes(),
                    StorageWeakRef(storage),
                )
    freed = sum(nbytes for nbytes, _ in storages.values())
    modules = [weakref.ref(rope) for rope in ropes]
    return freed, modules, [ref for _, ref in storages.values()]


def drop_generic_rope(model: torch.nn.Module) -> int:
    """Replace every MQALayer's generic RoPE wrapper with a DroppedRope and free it;
    returns the bytes freed.

    Fails closed: a layer with a compressor or indexer (ratio 4 or 128) refuses
    before anything changes, and a wrapper or table still referenced after the
    swap (a reference nobody listed, including an alias of a table's storage)
    raises instead of leaving the memory in use."""
    from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT

    layers = _layers(model)
    if not layers:
        return 0
    readers = sorted(
        {
            int(getattr(m, "compress_ratio", 0) or 0)
            for m in layers
            if int(getattr(m, "compress_ratio", 0) or 0) not in FREE_RATIOS
        }
    )
    if readers:
        raise RuntimeError(
            f"SGLANG_TPU_DSV41_DROP_GENERIC_ROPE: layers at compress ratio {readers} "
            "build a compressor or indexer that reads the generic RoPE wrapper"
        )
    ropes = {id(m.rotary_emb): m.rotary_emb for m in layers}
    modules = len(ropes)
    freed, module_refs, storage_refs = _inventory(list(ropes.values()))
    sentinel = DroppedRope()
    for m in layers:
        m.rotary_emb = sentinel
    for key in [k for k, v in _ROPE_DICT.items() if id(v) in ropes]:
        del _ROPE_DICT[key]
    del ropes
    gc.collect()

    modules_alive = sum(r() is not None for r in module_refs)
    tables_alive = sum(not r.expired() for r in storage_refs)
    if modules_alive or tables_alive:
        raise RuntimeError(
            f"SGLANG_TPU_DSV41_DROP_GENERIC_ROPE: after the swap {modules_alive} of "
            f"{len(module_refs)} generic RoPE module(s) and {tables_alive} of "
            f"{len(storage_refs)} table storage(s) are still referenced, so their "
            "memory is not freed"
        )
    logger.info(
        "[dsv41] site=drop_generic_rope used=True layers=%d modules=%d freed_mb=%.1f",
        len(layers),
        modules,
        freed / 2**20,
    )
    return freed
