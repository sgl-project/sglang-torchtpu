# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 target forward as two compiled programs split at the host Engram
layer (SGLANG_TPU_DSV41_ENGRAM_SPLIT).

Under ENGRAM_HBM=first, hash index 0 (model Layer 1) is looked up in HBM and the
other Engram layer (Layer 14) is hashed and packed on the host every step. One
compiled forward has to wait for that pack and its H2D upload before it starts.
Split at the host layer:

- head = layers [0, split): embedding and the HBM Engram layer;
- tail = layers [split, n): the host Engram layer onward, the final mHC head,
  norm and logits, resumed from the head's (residual, pre) mHC state through the
  core seam ``DeepseekV4Model._forward_layers_hc_pre_from_prev(initial_state=)``.

The shim dispatches the head, then stages the host layer while the head runs,
then dispatches the tail. Every forward mode (extend, decode, TARGET_VERIFY,
IDLE) takes both programs over one bucket set.

This module holds the split plan and the configurations it refuses; it imports
no TPU runtime, so the plan is testable on CPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SplitPlan:
    """Where the target forward splits, and which Engram layers each side reads."""

    # First tail layer: the model layer id of the host-packed Engram layer.
    split_layer: int
    # Its Engram hash index (EngramHasher column, coordinator layer index).
    host_hash_index: int
    # Hash indices the head reads (all served from HBM).
    head_hash_indices: tuple[int, ...]
    num_layers: int

    @property
    def head_layers(self) -> range:
        return range(0, self.split_layer)

    @property
    def tail_layers(self) -> range:
        return range(self.split_layer, self.num_layers)


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT.get()


def plan_split(
    *,
    engram_layer_ids: Sequence[int],
    hbm_hash_indices: Iterable[int],
    num_layers: int,
    dspark_layers: Optional[Iterable[int]] = None,
    late_layer_start: Optional[int] = None,
) -> SplitPlan:
    """The split for a model whose Engram layer ``engram_layer_ids[k]`` has hash
    index ``k``, with ``hbm_hash_indices`` looked up in HBM.

    Refuses (ValueError) every layout the two programs do not carry:
    - exactly one Engram layer may be host-packed: it is the split point;
    - every Engram layer before it must be in HBM (the head has no host rows);
    - every DSpark capture layer must be in the tail: the head carries only the
      mHC state, not the aux packer;
    - a decoder replay tail must start in the tail: the head carries all rows.
    """
    hbm = frozenset(hbm_hash_indices)
    layer_ids = tuple(int(i) for i in engram_layer_ids)
    host = [k for k in range(len(layer_ids)) if k not in hbm]
    if len(host) != 1:
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_SPLIT needs exactly one host-packed Engram "
            f"layer (SGLANG_TPU_DSV41_ENGRAM_HBM=first); Engram layers {layer_ids} "
            f"with HBM hash indices {sorted(hbm)} leave {len(host)} on the host"
        )
    host_index = host[0]
    split = layer_ids[host_index]
    if not 0 < split < num_layers:
        raise ValueError(
            f"SGLANG_TPU_DSV41_ENGRAM_SPLIT: host Engram layer {split} is not inside "
            f"(0, {num_layers}); there is no head to overlap its upload with"
        )
    head = tuple(k for k in range(len(layer_ids)) if layer_ids[k] < split)
    if any(k not in hbm for k in head):
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_SPLIT: every Engram layer before the split "
            f"layer {split} must be served from HBM"
        )
    early_aux = sorted(i for i in (dspark_layers or ()) if i < split)
    if early_aux:
        raise ValueError(
            f"SGLANG_TPU_DSV41_ENGRAM_SPLIT: DSpark capture layers {early_aux} are "
            f"before the split layer {split}; the head carries no aux hidden states"
        )
    if late_layer_start is not None and late_layer_start < split:
        raise ValueError(
            f"SGLANG_TPU_DSV41_ENGRAM_SPLIT: the decoder replay tail starts at layer "
            f"{late_layer_start}, before the split layer {split}; the head carries "
            "every row"
        )
    return SplitPlan(
        split_layer=split,
        host_hash_index=host_index,
        head_hash_indices=head,
        num_layers=num_layers,
    )


def check_supported(
    *,
    hbm_mode: str,
    device_history: bool,
    pp_size: int,
    enable_two_batch_overlap: bool,
    cp_size: int,
) -> None:
    """Refuse the serving configurations the split forward does not run."""
    reasons = []
    if hbm_mode != "first":
        reasons.append(
            f"SGLANG_TPU_DSV41_ENGRAM_HBM={hbm_mode!r} (needs 'first': one HBM "
            "layer in the head, one host layer at the split)"
        )
    if device_history:
        reasons.append(
            "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY=1 (no host-packed layer to "
            "overlap)"
        )
    if pp_size > 1:
        reasons.append(f"pipeline parallel size {pp_size}")
    if enable_two_batch_overlap:
        reasons.append("two-batch overlap")
    if cp_size > 1:
        reasons.append(f"context parallel size {cp_size}")
    if reasons:
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_SPLIT does not support: " + "; ".join(reasons)
        )


def plan_for_model(model, server_args) -> SplitPlan:
    """The split of the target ``DeepseekV4ForCausalLM`` under the current env and
    ``server_args``; raises for every refused configuration."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.engram_hbm import (
        check_mode_from_env,
        hbm_hash_indices,
    )

    mode = check_mode_from_env()
    check_supported(
        hbm_mode=mode,
        device_history=tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get(),
        pp_size=int(getattr(server_args, "pp_size", 1) or 1),
        enable_two_batch_overlap=bool(
            getattr(server_args, "enable_two_batch_overlap", False)
        ),
        cp_size=int(getattr(server_args, "attn_cp_size", 1) or 1),
    )
    inner = getattr(model, "model", model)
    config = model.config
    layer_ids = tuple(getattr(config, "engram_layer_ids", None) or ())
    plan = plan_split(
        engram_layer_ids=layer_ids,
        hbm_hash_indices=hbm_hash_indices(mode, tuple(range(len(layer_ids)))),
        num_layers=int(inner.end_layer),
        dspark_layers=getattr(inner, "dspark_layers_to_capture", None),
        late_layer_start=getattr(inner, "late_layer_start", None),
    )
    logger.info(
        "[dsv41] site=engram_split split_layer=%d host_hash_index=%d head=%s tail=%s",
        plan.split_layer,
        plan.host_hash_index,
        plan.head_layers,
        plan.tail_layers,
    )
    return plan
