# SPDX-License-Identifier: Apache-2.0
"""Receive trainer weights over tpu-sync on sglang-torchtpu (#1866).

Design highlights:
  - Preserves exact per-tensor wire dtypes (e.g. float32 for Qwen3.5 GDN A_log /
    dt_bias alongside bfloat16 projection weights).
  - Supports 3D grouped MoE expert tensors (`.experts.gate_up_proj` /
    `.experts.down_proj`) with EP dim-0 sharding: each EP rank receives only its
    own `E // ep_size` local experts and unrolls them into per-expert HF names
    (`experts.{id}.{gate,up,down}_proj.weight`) for SGLang's online loader.
  - Zero resident HBM staging overhead during rollout generation: staging
    tensors are bound only during the active weight-sync window (so tpu-sync's
    ON_ARRIVAL / PRE_TILED tree broadcast has valid device layouts; see
    google/tpu-sync#1723), then immediately unbound & freed right after `h2d()`.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Mapping
from typing import Any

import msgspec
import torch

logger = logging.getLogger(__name__)

DEFAULT_TRANSFER_TIMEOUT_S = 300.0

_PER_EXPERT_PROJECTIONS: dict[str, tuple[str, ...]] = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "down_proj": ("down_proj",),
}
# TODO(syangx39): SGLang models define `fused_expert_params_mapping` locally in
# `load_weights()`; replace this regex once an upstream sglang seam exposes it.
_GROUPED_EXPERT_RE = re.compile(r"\.experts\.(gate_up_proj|down_proj)$")
_GROUPED_EXPERT_BIAS_RE = re.compile(r"\.experts\.(gate_up_proj_bias|down_proj_bias)$")


def _uses_fused_expert_loader(model: torch.nn.Module) -> bool:
    """True when the model's FusedMoE parameters expect fused grouped expert keys (e.g. GPT-OSS)."""
    for name, param in model.named_parameters():
        if name.endswith(".w13_weight"):
            loader = getattr(param, "weight_loader", None)
            if getattr(loader, "__name__", None) == "weight_loader_fused":
                return True
    return False


class ReceiveSpec(msgspec.Struct, frozen=True):
    """How this rank receives one HF weight tensor from tpu-sync."""

    name: str
    global_shape: list[int]
    local_shape: list[int]
    dtype: Any
    mesh_shape: list[int]
    sharding_spec: list[str]
    global_shard_indices: list[int]
    # Non-None for 3D grouped MoE blocks unrolled starting at `first_expert`.
    first_expert: int | None = None


def parse_dtype(dtype_name: str) -> torch.dtype:
    name = dtype_name.removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported wire dtype {dtype_name!r}")
    return dtype


def build_receive_spec(
    name: str,
    global_shape: list[int],
    dtype_name: str,
    *,
    ep_size: int,
    ep_rank: int,
    unroll_grouped_experts: bool = True,
) -> ReceiveSpec:
    """Describe the receive slice for `name` on this TP/EP rank."""
    dtype = parse_dtype(dtype_name)
    ndim = len(global_shape)
    is_grouped_weight = ndim == 3 and _GROUPED_EXPERT_RE.search(name) is not None
    is_grouped_bias = ndim == 2 and _GROUPED_EXPERT_BIAS_RE.search(name) is not None
    is_grouped_expert = is_grouped_weight or is_grouped_bias
    if is_grouped_expert and ep_size > 1:
        if global_shape[0] % ep_size != 0:
            raise ValueError(
                f"Grouped-expert tensor {name!r} has dim 0 = {global_shape[0]}, "
                f"not divisible by ep_size = {ep_size}"
            )
        local_experts = global_shape[0] // ep_size
        return ReceiveSpec(
            name=name,
            global_shape=list(global_shape),
            local_shape=[local_experts, *global_shape[1:]],
            dtype=dtype,
            mesh_shape=[ep_size, *([1] * (ndim - 1))],
            sharding_spec=["tp", *([""] * (ndim - 1))],
            global_shard_indices=[ep_rank],
            first_expert=(
                ep_rank * local_experts
                if (is_grouped_weight and unroll_grouped_experts)
                else None
            ),
        )
    first_expert = 0 if (is_grouped_weight and unroll_grouped_experts) else None
    # TODO(syangx39): Receive only this rank's TP slice for non-expert weights
    # using SGLang's param loader layouts so DCN bytes do not scale with TP.
    return ReceiveSpec(
        name=name,
        global_shape=list(global_shape),
        local_shape=list(global_shape),
        dtype=dtype,
        mesh_shape=[1] * ndim,
        sharding_spec=[""] * ndim,
        global_shard_indices=[],
        first_expert=first_expert,
    )


def unroll_grouped_expert(
    name: str, local_experts: torch.Tensor, *, first_expert: int
) -> list[tuple[str, torch.Tensor]]:
    """Split a local 3D grouped expert block [E_local, ...] into SGLang per-expert weights."""
    experts_prefix, layout = name.rsplit(".", 1)
    projections = _PER_EXPERT_PROJECTIONS[layout]
    out: list[tuple[str, torch.Tensor]] = []
    for offset, expert in enumerate(local_experts):
        if len(projections) == 1:
            out.append(
                (
                    f"{experts_prefix}.{first_expert + offset}.{projections[0]}.weight",
                    expert,
                )
            )
        else:
            for proj, weight in zip(
                projections, expert.chunk(len(projections), dim=0), strict=True
            ):
                out.append(
                    (f"{experts_prefix}.{first_expert + offset}.{proj}.weight", weight)
                )
    return out


class TpuSyncReceiver:
    """Per-rank tpu-sync receiver owned by SGLang's PluginWeightUpdateContext state."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        controller_address: str,
        job_name: str,
        weight_shapes: Mapping[str, list[int]],
        weight_dtypes: Mapping[str, str],
        parallelism: int,
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
        bind_ip: str,
        release_staging_hbm: bool = True,
        transfer_timeout_s: float = DEFAULT_TRANSFER_TIMEOUT_S,
    ) -> None:
        if transfer_timeout_s <= 0:
            raise ValueError(
                f"transfer_timeout_s must be positive, got {transfer_timeout_s}"
            )
        self._device = next(model.parameters()).device
        self._job_name = job_name
        self._tp_rank = tp_rank
        self._ep_rank = ep_rank
        self._ep_size = ep_size
        self._release_staging_hbm = release_staging_hbm
        self._transfer_timeout_s = float(transfer_timeout_s)
        self._active_wait_thread: threading.Thread | None = None
        self._synchronizer: Any = None
        self._staging: list[torch.Tensor] | None = None

        names = sorted(weight_shapes)
        unroll_grouped_experts = not _uses_fused_expert_loader(model)
        self._specs = [
            build_receive_spec(
                name,
                list(weight_shapes[name]),
                weight_dtypes[name],
                ep_size=ep_size,
                ep_rank=ep_rank,
                unroll_grouped_experts=unroll_grouped_experts,
            )
            for name in names
        ]

        # Keep staging bound across Sync #1 so ON_ARRIVAL / PRE_TILED tree
        # broadcast sees valid device layouts (google/tpu-sync#1723).
        self._staging = self._alloc_staging()
        self._sync_device()

        self._synchronizer = _new_weight_synchronizer(
            self._staging, parallelism=parallelism, bind_ip=bind_ip
        )
        data_addr = _pick_data_endpoint(self._synchronizer, bind_ip, tp_rank)
        ctrl_addr = f"{bind_ip}:{self._synchronizer.listener_port}"

        variables = [
            _variable_metadata(
                name=spec.name,
                shape=spec.global_shape,
                mesh_shape=spec.mesh_shape,
                layout=list(range(len(spec.local_shape) - 1, -1, -1)),
                item_size=self._staging[idx].element_size(),
                layer_idx=idx,
                sharding_spec=spec.sharding_spec,
                global_shard_indices=spec.global_shard_indices,
            )
            for idx, spec in enumerate(self._specs)
        ]

        _controller_client(controller_address).register_work_unit(
            _unit_id(job_name, str(tp_rank)),
            [data_addr],
            ctrl_addr,
            mesh_shape=[1, tp_size],
            variables=variables,
            mesh_axes=["fsdp", "tp"],
        )

        total_mb = sum(
            torch.Size(s.local_shape).numel() * s.dtype.itemsize for s in self._specs
        ) / (1024.0 * 1024.0)
        logger.info(
            "tpu-sync receiver %s/%d (ep=%d/%d) registered %d tensors (%.1f MiB, release_hbm=%s) "
            "at data=%s ctrl=%s -> %s",
            job_name,
            tp_rank,
            ep_rank,
            ep_size,
            len(self._specs),
            total_mb,
            self._release_staging_hbm,
            data_addr,
            ctrl_addr,
            controller_address,
        )

    @property
    def has_active_wait(self) -> bool:
        return (
            self._active_wait_thread is not None and self._active_wait_thread.is_alive()
        )

    def _sync_device(self) -> None:
        # Materialize deferred torch.empty staging buffers before bind_weights
        # and drain h2d() before exposing buffers to load_weights().
        if self._device.type != "cpu" and torch.accelerator.is_available():
            torch.accelerator.synchronize()

    def _alloc_staging(self) -> list[torch.Tensor]:
        return [
            torch.empty(spec.local_shape, dtype=spec.dtype, device=self._device)
            for spec in self._specs
        ]

    @torch.no_grad()
    def prepare_receive(self) -> None:
        """Re-bind transient HBM staging tensors before an incoming transfer."""
        if self._staging is not None:
            return
        t0 = time.perf_counter()
        staging = self._alloc_staging()
        self._sync_device()
        self._synchronizer.bind_weights([[t] for t in staging])
        self._staging = staging
        if self._tp_rank == 0:
            logger.info(
                "[tpu-sync] receiver %s/0 prepare_receive rebound %d staging tensors in %.3fs",
                self._job_name,
                len(staging),
                time.perf_counter() - t0,
            )

    def _wait_for_transfer_completion(
        self, sync_uuid: int, *, timeout_s: float
    ) -> None:
        if self.has_active_wait:
            raise RuntimeError(
                f"tpu-sync receiver {self._job_name}/{self._tp_rank} still has a "
                "blocked waiter thread from a prior timed-out transfer; retire the engine"
            )

        # WaitForTransferCompletion releases the GIL but has no C++ timeout; run
        # it on a daemon thread so a dead sender fails with TimeoutError. The
        # running thread closes over `synchronizer`, keeping it alive until the
        # C++ call returns.
        synchronizer = self._synchronizer
        error: list[BaseException] = []

        def _wait() -> None:
            try:
                synchronizer.wait_for_transfer_completion(sync_uuid)
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)

        thread = threading.Thread(
            target=_wait,
            name=f"tpu-sync-wait-{self._job_name}-{self._tp_rank}-{sync_uuid}",
            daemon=True,
        )
        self._active_wait_thread = thread
        try:
            thread.start()
        except BaseException:
            self._active_wait_thread = None
            raise

        thread.join(timeout=timeout_s)
        if thread.is_alive():
            raise TimeoutError(
                f"tpu-sync receiver {self._job_name}/{self._tp_rank} timed out after "
                f"{timeout_s:.1f}s waiting for transfer sync_uuid={sync_uuid}"
            )
        self._active_wait_thread = None
        if error:
            raise error[0]

    @torch.no_grad()
    def receive_weights(
        self,
        *,
        sync_uuid: int,
        timeout_s: float | None = None,
    ) -> list[tuple[str, torch.Tensor]]:
        """H2D transferred buffers, release C++ HBM holds, and return HF-named tensors."""
        if (
            isinstance(sync_uuid, bool)
            or not isinstance(sync_uuid, int)
            or sync_uuid < 1
        ):
            raise ValueError(f"sync_uuid must be an integer >= 1, got {sync_uuid!r}")
        deadline_s = self._transfer_timeout_s if timeout_s is None else float(timeout_s)
        if deadline_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {deadline_s}")
        t0 = time.perf_counter()
        self._wait_for_transfer_completion(sync_uuid, timeout_s=deadline_s)
        t_wait = time.perf_counter()

        if self._staging is None:
            raise RuntimeError(
                f"tpu-sync receiver {self._job_name}/{self._tp_rank} has no bound "
                "staging tensors; call tpu_sync.prepare_receive before the transfer"
            )
        staging = self._staging

        self._synchronizer.h2d()
        self._sync_device()
        t_h2d = time.perf_counter()

        if self._release_staging_hbm:
            # Release C++ HBM holds immediately; Python retains `staging` only
            # until SchedulerWeightUpdaterManager finishes load_weights().
            self._synchronizer.unbind_weights()
            self._staging = None

        weights: list[tuple[str, torch.Tensor]] = []
        for spec, tensor in zip(self._specs, staging, strict=True):
            if spec.first_expert is not None:
                weights.extend(
                    unroll_grouped_expert(
                        spec.name, tensor, first_expert=spec.first_expert
                    )
                )
            else:
                weights.append((spec.name, tensor))
        t_unroll = time.perf_counter()

        if self._tp_rank == 0:
            logger.info(
                "[tpu-sync] receiver %s/0 install staging: wait=%.3fs h2d=%.3fs "
                "unroll=%.3fs tensors=%d (released_hbm=%s)",
                self._job_name,
                t_wait - t0,
                t_h2d - t_wait,
                t_unroll - t_h2d,
                len(weights),
                self._release_staging_hbm,
            )
        return weights

    def shutdown(self) -> None:
        if self._synchronizer is not None:
            if self.has_active_wait:
                logger.warning(
                    "[tpu-sync] receiver %s/%d skipping C++ shutdown while a timed-out "
                    "wait_for_transfer_completion thread is still blocked",
                    self._job_name,
                    self._tp_rank,
                )
            else:
                try:
                    self._synchronizer.unbind_weights()
                except Exception:
                    pass
                try:
                    self._synchronizer.shutdown()
                except Exception:
                    pass
            self._synchronizer = None
        self._staging = None


def _pick_data_endpoint(ws, fallback_ip: str, rank: int) -> str:
    # Prefer jumbo-frame data NIC endpoints advertised by WeightSynchronizer.
    try:
        eps = ws.get_local_endpoints()
        endpoints = [ep["endpoint"] for ep in eps if ep.get("endpoint")]
        if endpoints:
            return endpoints[rank % len(endpoints)]
    except Exception:
        pass
    return f"{fallback_ip}:{ws.local_port}"


def _new_weight_synchronizer(
    tensors: list[torch.Tensor], *, parallelism: int, bind_ip: str
):
    from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

    return WeightSynchronizer(
        [[t] for t in tensors],
        local_port=0,
        parallelism=parallelism,
        listener_port=0,
        bind_ip=bind_ip,
        unsafe_skip_buffer_lock=True,
        auto_h2d=False,
    )


def _controller_client(address: str):
    from tpu_sync.rpc import raiden_controller

    return raiden_controller.RaidenControllerClientFacade(address, name_resolver=None)


def _unit_id(job_name: str, rank: str):
    from tpu_sync.api.common import RaidenId

    return RaidenId(job_name=job_name, job_replica_id=rank, data_name="weights")


def _variable_metadata(**fields):
    from tpu_sync.rpc import raiden_service_pb2

    return raiden_service_pb2.VariableMetadataProto(**fields)
