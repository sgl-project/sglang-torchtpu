# SPDX-License-Identifier: Apache-2.0
"""Install the shared-memory DP MLP-sync row exchange (sglang_tpu/dp_sync_shm.py).

Why: the scheduler's per-step DP metadata all-gather runs over gloo (loopback
     TCP) on every rank's serving thread before the forward can be sized.
How: AROUND dp_attn.exchange_sync_rows; pass-through unless
     SGLANG_TPU_DP_SYNC_SHM is set, or where the group is not on one x86 host
     (then the stock gloo exchange runs). The gathered values are identical.
     A row given as a list of Python ints (hooks/mlp_sync_pyints.py) returns the
     gathered rows as lists, through the same exchange object.
Upstream seam issue: not filed.
Remove when: the core DP sync exposes a pluggable host exchange.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.dp_sync_shm import ShmExchangeRegistry
from sglang_tpu.envs import envs as tpu_envs

_REGISTRY = ShmExchangeRegistry()


def exchange_sync_rows(original, global_flat, local_row, group):
    """AROUND dp_attn.exchange_sync_rows."""
    if isinstance(local_row, list):
        return _exchange_row_list(original, local_row, group)
    if tpu_envs.SGLANG_TPU_DP_SYNC_SHM.get():
        exchange = _REGISTRY.get(group=group, local_row=local_row)
        if exchange is not None:
            exchange.exchange(global_flat, local_row)
            return None
    return original(global_flat, local_row, group=group)


def _exchange_row_list(original, row, group):
    """A row of Python ints (hooks/mlp_sync_pyints.py): returns every rank's row as
    lists, in group-rank order. The same exchange object as the int64 tensor row
    of that width, so the step sequence is shared; without shared memory, the
    stock exchange on the equivalent tensors."""
    if tpu_envs.SGLANG_TPU_DP_SYNC_SHM.get():
        exchange = _REGISTRY.get_rows(group=group, width=len(row))
        if exchange is not None:
            return exchange.exchange_list(row)
    import torch

    world = torch.distributed.get_world_size(group)
    global_flat = torch.empty(world * len(row), dtype=torch.int64)
    original(global_flat, torch.tensor(row, dtype=torch.int64), group=group)
    return global_flat.view(world, len(row)).tolist()


def serves_rows(group) -> bool:
    """Whether the list rows of ``group`` go through shared memory."""
    return bool(tpu_envs.SGLANG_TPU_DP_SYNC_SHM.get() and _REGISTRY.serves(group))


def hook_specs():
    return [
        (
            "sglang.srt.managers.scheduler_components.dp_attn.exchange_sync_rows",
            exchange_sync_rows,
            HookType.AROUND,
        ),
    ]
