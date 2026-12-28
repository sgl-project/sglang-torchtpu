# SPDX-License-Identifier: Apache-2.0
"""Describe this runner's weights and bind them to the shared delta receiver."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import torch
from tpu_weight_sync.delta import adapters as transport

from sglang_tpu.rl.weight_sync.tpu_sync_receiver import (
    DEFAULT_TRANSFER_TIMEOUT_S,
    ReceiveSpec,
    _accepts_grouped_expert_keys,
    agree_across_tp,
    build_receive_spec,
    unroll_grouped_expert,
)

# Preserve the existing imports used by handlers and transport regression tests.
DEFAULT_H2D_CHUNK_BYTES = transport.DEFAULT_H2D_CHUNK_BYTES
EXPERT_LAYOUT_ROW_MAJOR = transport.EXPERT_LAYOUT_ROW_MAJOR
EXPERT_LAYOUT_TILED = transport.EXPERT_LAYOUT_TILED
_register_endpoint = transport.register_endpoint
_parse_host_port = transport.parse_host_port
_SliceCoverage = transport.SliceCoverage
_split_h2d_chunks = transport.split_h2d_chunks
_tensor_nbytes = transport.tensor_nbytes


def _resolve_pretiled_target(
    name: str,
    target: tuple[Any, str, bool],
    safety_check: Callable[..., bool],
    ep_size: int,
    ep_rank: int,
) -> torch.Tensor:
    """Check the current parameter after begin_weight_update restores the model."""
    moe_layer, param_suffix, is_gate_up = target
    param = getattr(moe_layer, param_suffix, None)
    if param is None or not safety_check(
        moe_layer,
        param,
        ep_size=ep_size,
        ep_rank=ep_rank,
        is_gate_up=is_gate_up,
        check_restored_layout=True,
    ):
        raise RuntimeError(
            f"Pretiled expert safety check failed for {name!r} "
            f"(tpu_gmm_pad={getattr(moe_layer, 'tpu_gmm_pad', None)!r}, "
            f"bf16_gmm={getattr(moe_layer, 'bf16_gmm_layout_applied', None)!r})"
        )
    return param.data


class TpuDeltaReceiver(transport.Receiver):
    """Keep the engine's existing constructor and model-specific layout checks."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        controller_address: str,
        job_name: str,
        stream_id: str,
        weight_shapes: Mapping[str, list[int]],
        weight_dtypes: Mapping[str, str],
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
        bind_ip: str,
        tp_device_group: Any = None,
        tp_cpu_group: Any = None,
        tp_shard_non_expert: bool = False,
        transfer_timeout_s: float = DEFAULT_TRANSFER_TIMEOUT_S,
        register_with_controller: bool = True,
        pretiled_experts: bool = False,
        pretiled_targets: Mapping[str, tuple[Any, str, bool]] | None = None,
        pretiled_safety_fn: Callable[..., bool] | None = None,
    ) -> None:
        unroll = not _accepts_grouped_expert_keys(model)
        specs = {}
        for name in sorted(weight_shapes):
            spec: ReceiveSpec = build_receive_spec(
                name,
                list(weight_shapes[name]),
                weight_dtypes[name],
                ep_size=ep_size,
                ep_rank=ep_rank,
                tp_size=tp_size if tp_shard_non_expert else 1,
                tp_rank=tp_rank if tp_shard_non_expert else 0,
                unroll_grouped_experts=unroll,
            )
            specs[name] = transport.ReceiveSpec(
                name=name,
                global_shape=spec.global_shape,
                local_shape=spec.local_shape,
                dtype=spec.dtype,
                first_expert=spec.first_expert,
                gather_on_tp=spec.gather_on_tp,
            )

        targets = {}
        if pretiled_experts:
            if pretiled_safety_fn is None:
                raise ValueError("pretiled_experts=True requires pretiled_safety_fn")
            for name, target in (pretiled_targets or {}).items():
                targets[name] = partial(
                    _resolve_pretiled_target,
                    name,
                    target,
                    pretiled_safety_fn,
                    ep_size,
                    ep_rank,
                )

        super().__init__(
            device=next(model.parameters()).device,
            specs=specs,
            controller_address=controller_address,
            job_name=job_name,
            stream_id=stream_id,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            bind_ip=bind_ip,
            tp_device_group=tp_device_group,
            tp_cpu_group=tp_cpu_group,
            tp_shard_non_expert=tp_shard_non_expert,
            transfer_timeout_s=transfer_timeout_s,
            register_with_controller=register_with_controller,
            pretiled_experts=pretiled_experts,
            pretiled_targets=targets,
            agree_across_tp=agree_across_tp,
            unroll_grouped_expert=unroll_grouped_expert,
            register_endpoint=_register_endpoint,
        )
