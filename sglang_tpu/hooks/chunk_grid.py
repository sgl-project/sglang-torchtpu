# SPDX-License-Identifier: Apache-2.0
"""Chunk cuts on SGLANG_TPU_CHUNK_GRID instead of the KV page (sglang_tpu/chunk_grid.py).

Why: a pass with work waiting loses up to a page of its chunk budget to the page
     floor of a new request's cut (and of the SPF hold-back limit).
How: AFTER PrefillAdder.__init__ and Scheduler.init_schedule_policy set core's
     chunk_cut_grid attributes; the TPU cut sites read sglang_tpu.chunk_grid.
     Recurrent-state (mamba) caches are refused: their checkpoints need cuts on
     the page or the kernel chunk grid.
Upstream PR or issue: none.
Remove when: core takes a platform chunk grid.
"""

from __future__ import annotations

import logging

from sglang_tpu.chunk_grid import chunk_grid, reserve_grid
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)


def set_adder_grid(result, adder, *args, **kwargs):
    adder.chunk_cut_grid = chunk_grid(adder.page_size)
    return result


def set_policy_grid(result, scheduler, *args, **kwargs):
    page = scheduler.page_size
    cut = chunk_grid(page)
    if cut != page and scheduler.tree_cache.supports_mamba():
        raise ValueError(
            "SGLANG_TPU_CHUNK_GRID does not support recurrent-state (mamba) caches"
        )
    reserve = reserve_grid(page)
    scheduler.policy.chunk_cut_grid = reserve
    logger.info(
        "[chunk_grid] site=chunk_grid used=True grid=%d reserve_grid=%d page=%d",
        cut,
        reserve,
        page,
    )
    return result


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType

    if not envs.SGLANG_TPU_CHUNK_GRID.get():
        return []
    adder = "sglang.srt.managers.schedule_policy.PrefillAdder"
    scheduler = "sglang.srt.managers.scheduler.Scheduler"
    return [
        (f"{adder}.__init__", set_adder_grid, HookType.AFTER),
        (f"{scheduler}.init_schedule_policy", set_policy_grid, HookType.AFTER),
    ]
