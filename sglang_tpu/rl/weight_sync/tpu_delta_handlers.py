# SPDX-License-Identifier: Apache-2.0
"""tpu-delta weight-update handlers served through /plugin_weight_update."""

from __future__ import annotations

import logging
import math
import os
import re
import time
from typing import Any

import torch

from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
)
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel
from sglang.srt.utils.network import get_local_ip_auto
from sglang_tpu.rl.weight_sync.tpu_delta_layered import (
    LAYERED_RELOAD_ENV,
    layered_reload_enabled,
    open_reload,
)
from sglang_tpu.rl.weight_sync.tpu_delta_receiver import (
    DEFAULT_H2D_CHUNK_BYTES,
    EXPERT_LAYOUT_ROW_MAJOR,
    TpuDeltaReceiver,
)
from sglang_tpu.rl.weight_sync.tpu_sync_receiver import (
    _PER_EXPERT_PROJECTIONS,
    DEFAULT_TRANSFER_TIMEOUT_S,
    _accepts_grouped_expert_keys,
    agree_across_tp,
    build_receive_spec,
    unroll_grouped_expert,
)

logger = logging.getLogger(__name__)

_DELTA_RECEIVER_KEY = "tpu_delta_receiver"
_DIRECT_EXPERTS_KEY = "tpu_delta_direct_experts"
_GROUPED_TO_PARAM_SUFFIX = {
    "gate_up_proj": "w13_weight",
    "down_proj": "w2_weight",
}
_GROUPED_EXPERT_NAME_RE = re.compile(r"^(.*\.experts)\.(gate_up_proj|down_proj)$")


def _pretiled_experts_enabled() -> bool:
    """Opt-in flag (default off): set TPU_DELTA_PRETILED_EXPERTS=1 to enable."""
    return os.environ.get("TPU_DELTA_PRETILED_EXPERTS", "0") == "1"


def _direct_expert_copy_enabled() -> bool:
    """Default on; set TPU_DELTA_DIRECT_EXPERT_COPY=0 to disable."""
    return os.environ.get("TPU_DELTA_DIRECT_EXPERT_COPY", "1") == "1"


def _resolve_layout_method(moe_layer: Any) -> Any:
    method = getattr(moe_layer, "weight_load_method", None) or getattr(
        moe_layer, "quant_method", None
    )
    if getattr(moe_layer, "scheme", None) is not None:
        method = moe_layer.scheme
    return method


def _is_direct_expert_copy_safe(
    moe_layer: Any,
    param: torch.nn.Parameter | None,
    *,
    ep_size: int,
    ep_rank: int,
    is_gate_up: bool,
    check_restored_layout: bool = True,
) -> bool:
    if (
        moe_layer is None
        or param is None
        or not hasattr(moe_layer, "moe_ep_rank")
        or not hasattr(moe_layer, "moe_ep_size")
        or not hasattr(moe_layer, "moe_tp_size")
    ):
        return False
    if (
        int(moe_layer.moe_tp_size) != 1
        or int(moe_layer.moe_ep_size) != ep_size
        or int(moe_layer.moe_ep_rank) != ep_rank
    ):
        return False
    if (
        getattr(moe_layer, "quant_config", None) is not None
        or (
            check_restored_layout
            and getattr(moe_layer, "tpu_gmm_pad", None) is not None
        )
        or (
            check_restored_layout
            and getattr(moe_layer, "bf16_gmm_layout_applied", False)
        )
        or getattr(moe_layer, "use_flashinfer_trtllm_moe", False)
        or getattr(moe_layer, "use_padded_loading", False)
        or getattr(moe_layer, "enable_shared_expert_fusion", False)
        or int(getattr(moe_layer, "num_fused_shared_experts", 0) or 0) != 0
        or (check_restored_layout and getattr(param, "is_transposed", False))
        or getattr(param, "_sglang_require_global_experts", False)
    ):
        return False
    if (
        getattr(moe_layer, "uses_expert_location", False)
        and get_global_expert_location_metadata() is not None
    ):
        return False
    method = _resolve_layout_method(moe_layer)
    if (
        method is None
        or method.__class__.__name__ == "KTEPWrapperMethod"
        or getattr(method, "load_up_proj_weight_first", False)
    ):
        return False
    if is_gate_up:
        cfg = getattr(moe_layer, "moe_runner_config", None)
        if cfg is None or not getattr(cfg, "is_gated", False):
            return False
    return True


def _build_direct_expert_targets(
    model: torch.nn.Module,
    weight_names: list[str],
    *,
    ep_size: int,
    ep_rank: int,
) -> dict[str, tuple[Any, str, bool]]:
    """Map grouped HF expert weight names to ``(moe_layer, param_attr, is_gate_up)``.

    Defers transient post-load layout checks (``tpu_gmm_pad``, ``bf16_gmm_layout_applied``,
    ``is_transposed``) and live ``Parameter`` lookup until copy time, because ``init_receiver``
    may run before ``begin_weight_update`` calls ``restore_weights_before_loading`` (which can
    also rebind ``w13_weight``/``w2_weight`` via ``copy_or_rebind_param``).
    """
    params_dict = dict(model.named_parameters(remove_duplicate=False))
    modules_dict = dict(model.named_modules())
    targets: dict[str, tuple[Any, str, bool]] = {}
    for name in weight_names:
        m = _GROUPED_EXPERT_NAME_RE.match(name)
        if m is None:
            continue
        experts_prefix, layout = m.group(1), m.group(2)
        if (
            layout not in _GROUPED_TO_PARAM_SUFFIX
            or layout not in _PER_EXPERT_PROJECTIONS
        ):
            continue
        norm_prefix = experts_prefix.replace("model.language_model.", "model.")
        param_suffix = _GROUPED_TO_PARAM_SUFFIX[layout]
        moe_layer = modules_dict.get(norm_prefix)
        param = params_dict.get(f"{norm_prefix}.{param_suffix}")
        is_gate_up = layout == "gate_up_proj"
        if not _is_direct_expert_copy_safe(
            moe_layer,
            param,
            ep_size=ep_size,
            ep_rank=ep_rank,
            is_gate_up=is_gate_up,
            check_restored_layout=False,
        ):
            continue
        targets[name] = (moe_layer, param_suffix, is_gate_up)
    return targets


def _direct_copy_grouped_experts(
    weights: list[tuple[str, torch.Tensor]],
    targets: dict[str, tuple[Any, str, bool]],
    *,
    specs: dict[str, Any],
    ep_size: int,
    ep_rank: int,
    allow_empty: bool,
) -> tuple[list[tuple[str, torch.Tensor]], int, int, float, float]:
    """Direct-copy eligible 3D grouped expert tensors into ``w13_weight``/``w2_weight``.

    When ``allow_empty`` is False (final chunk returned to ``plugin_weight_update``), keeps
    one grouped tensor (preferring ``down_proj``, fewest unrolled slices) unrolled in the
    returned list so ``plugin_weight_update`` observes a non-empty count and marks
    ``self._session.loaded_weights = True``.
    """
    t0 = time.perf_counter()
    remaining: list[tuple[str, torch.Tensor]] = []
    eligible: list[tuple[str, torch.Tensor, torch.nn.Parameter, int]] = []
    fallback_grouped = 0
    for name, tensor in weights:
        spec = specs.get(name)
        is_grouped_unrolled = (
            spec is not None
            and spec.first_expert is not None
            and tensor.dim() == 3
            and name in targets
        )
        if is_grouped_unrolled:
            moe_layer, param_suffix, is_gate_up = targets[name]
            param = getattr(moe_layer, param_suffix, None)
            expected_first = ep_rank * int(tensor.shape[0])
            if (
                param is not None
                and spec.first_expert == expected_first
                and _is_direct_expert_copy_safe(
                    moe_layer,
                    param,
                    ep_size=ep_size,
                    ep_rank=ep_rank,
                    is_gate_up=is_gate_up,
                    check_restored_layout=True,
                )
                and param.data.shape == tensor.shape
                and param.data.dtype == tensor.dtype
                and param.data.device == tensor.device
            ):
                eligible.append((name, tensor, param, spec.first_expert))
                continue
        if spec is not None and spec.first_expert is not None and tensor.dim() == 3:
            fallback_grouped += 1
            remaining.extend(
                unroll_grouped_expert(name, tensor, first_expert=spec.first_expert)
            )
        else:
            remaining.append((name, tensor))

    sentinel: tuple[str, torch.Tensor, int] | None = None
    if not allow_empty and not remaining and eligible:
        pick_idx = len(eligible) - 1
        for i in range(len(eligible) - 1, -1, -1):
            if eligible[i][0].endswith(".down_proj"):
                pick_idx = i
                break
        s_name, s_tensor, _s_param, s_first = eligible.pop(pick_idx)
        sentinel = (s_name, s_tensor, s_first)

    direct_count = 0
    for _name, tensor, param, _first in eligible:
        param.data.copy_(tensor)
        direct_count += 1
    eligible.clear()
    t_copy = time.perf_counter()

    if sentinel is not None:
        s_name, s_tensor, s_first = sentinel
        remaining.extend(unroll_grouped_expert(s_name, s_tensor, first_expert=s_first))
    t_end = time.perf_counter()
    return remaining, direct_count, fallback_grouped, t_copy - t0, t_end - t_copy


def _target_runner(context: PluginWeightUpdateContext):
    for role, runner in context.runners:
        if role == "target":
            return runner
    raise ValueError(
        f"tpu-delta expects a 'target' runner in PluginWeightUpdateContext, got {[r for r, _ in context.runners]}"
    )


def init_receiver(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    if any(role != "target" for role, _ in context.runners):
        raise ValueError(
            "tpu-delta weight sync does not cover speculative draft models"
        )

    parallel = get_parallel()
    pp_size = int(parallel.pp_size)
    if pp_size != 1:
        raise ValueError(
            f"tpu-delta weight sync does not support pipeline parallelism (pp_size={pp_size})"
        )
    attn_dp_size = int(getattr(parallel, "attn_dp_size", 1))
    if attn_dp_size != 1:
        raise ValueError(
            f"tpu-delta weight sync does not support DP attention (attn_dp_size={attn_dp_size})"
        )
    attn_cp_size = int(getattr(parallel, "attn_cp_size", 1))
    if attn_cp_size != 1:
        raise ValueError(
            f"tpu-delta weight sync does not support attention context parallelism (attn_cp_size={attn_cp_size})"
        )
    ep_size = int(parallel.moe_ep_size)
    ep_rank = int(parallel.moe_ep_rank)
    if ep_size not in (1, context.tp_size):
        raise ValueError(
            f"tpu-delta weight sync requires ep_size in (1, tp_size={context.tp_size}), got ep_size={ep_size}"
        )
    if get_exec().moe.ep_join_mode == "scale":
        raise ValueError(
            "tpu-delta weight sync does not support elastic EP scale-up join (ep_join_mode='scale')"
        )
    if ep_size > 1 and get_global_expert_location_metadata() is not None:
        raise ValueError(
            f"tpu-delta weight sync does not support EPLB / expert location metadata with ep_size={ep_size}"
        )

    runner = _target_runner(context)
    disagg_mode = getattr(
        getattr(runner, "server_args", None), "disaggregation_mode", None
    )
    if disagg_mode is None:
        try:
            disagg_mode = get_disagg().disaggregation_mode
        except (RuntimeError, ValueError):
            disagg_mode = None
    if disagg_mode not in (None, "", "null"):
        raise ValueError(
            f"tpu-delta weight sync does not support PD disaggregation (disaggregation_mode={disagg_mode!r})"
        )
    model_config = runner.model_config
    quantization = model_config.quantization
    if quantization is not None and not (
        quantization == "fp8" and layered_reload_enabled()
    ):
        raise ValueError(
            f"tpu-delta requires unquantized BF16 rollout engines, got quantization={quantization!r}; "
            f"FP8 engines need {LAYERED_RELOAD_ENV}=1"
        )
    # The wire also carries FP32 auxiliary tensors. Check the resolved model
    # dtype here, before tearing down a working receiver.
    if model_config.dtype != torch.bfloat16:
        raise ValueError(
            f"tpu-delta requires a BF16 rollout model, got dtype={model_config.dtype}"
        )
    controller_address = payload["controller_address"]
    job_name = payload["job_name"]
    stream_id = payload["stream_id"]
    weight_shapes = payload["weight_shapes"]
    weight_dtypes = payload["weight_dtypes"]
    tp_shard_non_expert = payload.get("tp_shard_non_expert", False)
    if not isinstance(tp_shard_non_expert, bool):
        raise ValueError(
            f"tp_shard_non_expert must be a bool, got {tp_shard_non_expert!r}"
        )
    if context.tp_size > 1 and not tp_shard_non_expert:
        logger.warning(
            "tpu-delta initialized with tp_shard_non_expert=False on tp_size=%d; "
            "each rank will pin a full host copy of non-expert weights "
            "(pass tp_shard_non_expert=True to shard across TP)",
            context.tp_size,
        )
    transfer_timeout_s = payload.get("transfer_timeout_s", DEFAULT_TRANSFER_TIMEOUT_S)
    if (
        isinstance(transfer_timeout_s, bool)
        or not isinstance(transfer_timeout_s, (int, float))
        or not math.isfinite(transfer_timeout_s)
        or transfer_timeout_s <= 0
    ):
        raise ValueError(
            f"transfer_timeout_s must be a finite positive number, got {transfer_timeout_s!r}"
        )
    tp_device_group = parallel.tp_group.device_group if context.tp_size > 1 else None
    tp_cpu_group = parallel.tp_group.cpu_group if context.tp_size > 1 else None
    if tp_shard_non_expert and context.tp_size > 1:
        if tp_device_group is None or tp_cpu_group is None:
            raise ValueError(
                "tp_shard_non_expert=True with tp_size > 1 requires both tp_device_group and tp_cpu_group"
            )
    unroll_grouped_experts = not _accepts_grouped_expert_keys(runner.model)
    for name in sorted(weight_shapes):
        build_receive_spec(
            name,
            list(weight_shapes[name]),
            weight_dtypes[name],
            ep_size=ep_size,
            ep_rank=ep_rank,
            tp_size=context.tp_size if tp_shard_non_expert else 1,
            tp_rank=context.tp_rank if tp_shard_non_expert else 0,
            unroll_grouped_experts=unroll_grouped_experts,
        )

    prev: TpuDeltaReceiver | None = context.state.pop(_DELTA_RECEIVER_KEY, None)
    if prev is not None:
        prev.shutdown()

    pretiled_enabled = _pretiled_experts_enabled()
    if pretiled_enabled and not unroll_grouped_experts:
        raise ValueError(
            "TPU_DELTA_PRETILED_EXPERTS=1 requires unroll_grouped_experts=True"
        )
    direct_targets: dict[str, tuple[Any, str, bool]] | None = None
    if unroll_grouped_experts and (pretiled_enabled or _direct_expert_copy_enabled()):
        direct_targets = _build_direct_expert_targets(
            runner.model,
            sorted(weight_shapes),
            ep_size=ep_size,
            ep_rank=ep_rank,
        )

    context.state[_DELTA_RECEIVER_KEY] = TpuDeltaReceiver(
        model=runner.model,
        controller_address=controller_address,
        job_name=job_name,
        stream_id=stream_id,
        weight_shapes=weight_shapes,
        weight_dtypes=weight_dtypes,
        tp_size=context.tp_size,
        tp_rank=context.tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        bind_ip=payload.get("bind_ip")
        or os.environ.get("POD_IP")
        or get_local_ip_auto(),
        tp_device_group=tp_device_group,
        tp_cpu_group=tp_cpu_group,
        tp_shard_non_expert=tp_shard_non_expert,
        transfer_timeout_s=transfer_timeout_s,
        pretiled_experts=pretiled_enabled,
        pretiled_targets=direct_targets if pretiled_enabled else None,
        pretiled_safety_fn=_is_direct_expert_copy_safe if pretiled_enabled else None,
    )
    if direct_targets is not None and not pretiled_enabled:
        context.state[_DIRECT_EXPERTS_KEY] = direct_targets
        logger.info(
            "[tpu-delta-direct] receiver %s/%d direct_expert_targets=%d",
            job_name,
            context.tp_rank,
            len(direct_targets),
        )
    else:
        context.state.pop(_DIRECT_EXPERTS_KEY, None)
    return []


def begin_receive(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    receiver: TpuDeltaReceiver | None = context.state.get(_DELTA_RECEIVER_KEY)
    target_version = payload.get("target_version")
    began = False
    local_exc: Exception | None = None
    try:
        if receiver is None:
            raise RuntimeError(
                "tpu_delta.begin_receive requires tpu_delta.init_receiver to run first"
            )
        relay_next_by_tp = payload.get("relay_next_by_tp")
        relay_next_addr = None
        if relay_next_by_tp is not None:
            if (
                not isinstance(relay_next_by_tp, list)
                or len(relay_next_by_tp) != context.tp_size
            ):
                raise ValueError(
                    f"relay_next_by_tp must be a list of length tp_size={context.tp_size}, "
                    f"got {relay_next_by_tp!r}"
                )
            # Validate syntax/bounds up front; peer self-loops roll back via agree_across_tp.
            for addr in relay_next_by_tp:
                receiver.validate_relay_next_addr(addr)
            relay_next_addr = relay_next_by_tp[context.tp_rank]
        receiver.begin_receive(
            stream_id=payload["stream_id"],
            base_version=payload["base_version"],
            target_version=payload["target_version"],
            is_full=payload["is_full"],
            expected_senders=payload["expected_senders"],
            relay_next_addr=relay_next_addr,
            expert_layout=payload.get("expert_layout", EXPERT_LAYOUT_ROW_MAJOR),
        )
        began = True
    except Exception as exc:  # noqa: BLE001 — agree across TP so peer ranks roll back
        local_exc = exc
    if context.tp_size > 1:
        try:
            agree_across_tp(
                get_parallel().tp_group.cpu_group,
                tp_size=context.tp_size,
                tp_rank=context.tp_rank,
                local_error=local_exc,
                action="tpu_delta.begin_receive",
            )
        except BaseException:
            if began and receiver is not None and type(target_version) is int:
                receiver.abort_receive(target_version=target_version)
            raise
    elif local_exc is not None:
        raise local_exc
    return []


def install(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    receiver: TpuDeltaReceiver | None = context.state.get(_DELTA_RECEIVER_KEY)
    runner = None
    target_version = None
    local_exc: Exception | None = None
    try:
        if receiver is None:
            raise RuntimeError(
                "tpu_delta.install requires tpu_delta.init_receiver to run first"
            )
        runner = _target_runner(context)
        target_version = payload["target_version"]
    except Exception as exc:  # noqa: BLE001 — agree across TP before entering receiver.install()
        local_exc = exc
    if context.tp_size > 1:
        # Sync before receiver.install() enters tp_cpu_group collectives so a missing
        # receiver or mismatched TP-sharding mode fails all ranks cleanly instead of hanging.
        counts = agree_across_tp(
            get_parallel().tp_group.cpu_group,
            tp_size=context.tp_size,
            tp_rank=context.tp_rank,
            local_error=local_exc,
            action="tpu_delta.install",
            state=-1 if receiver is None else receiver.tp_gathered_count,
        )
        if len(set(counts)) != 1:
            raise RuntimeError(
                "Skipping tpu_delta.install because TP ranks disagree on "
                f"tp_gathered_count: {counts}"
            )
    elif local_exc is not None:
        raise local_exc

    assert receiver is not None and runner is not None
    direct_targets = (
        None
        if receiver.pretiled_experts
        else (
            context.state.get(_DIRECT_EXPERTS_KEY)
            if _direct_expert_copy_enabled()
            else None
        )
    )
    emit_grouped = bool(direct_targets)
    prof = os.environ.get("TPU_DELTA_PROF", "0") == "1"
    direct_totals = [0, 0, 0.0, 0.0]

    def _load_chunk(chunk: list[tuple[str, Any]]) -> None:
        if emit_grouped and direct_targets is not None:
            chunk, d_cnt, fb_cnt, copy_s, unroll_s = _direct_copy_grouped_experts(
                chunk,
                direct_targets,
                specs=receiver.specs,
                ep_size=receiver.ep_size,
                ep_rank=receiver.ep_rank,
                allow_empty=True,
            )
            direct_totals[0] += d_cnt
            direct_totals[1] += fb_cnt
            direct_totals[2] += copy_s
            direct_totals[3] += unroll_s
            if not chunk:
                return
        ok, message = runner.weight_updater.load_weights_from_distributed(chunk)
        if not ok:
            raise RuntimeError(f"tpu-delta chunk load failed: {message}")

    unit_installer = None
    if layered_reload_enabled():
        # begin_weight_update skipped the global restore, so the layers must be restored here.
        unit_installer = open_reload(runner.model)
        if unit_installer is None:
            raise RuntimeError(
                f"{LAYERED_RELOAD_ENV}=1 but begin_weight_update opened no layered reload on this engine"
            )

    # Load intermediate chunks inline to bound transient HBM; return the final chunk so
    # plugin_weight_update marks the session as loaded and coordinates TP agreement.
    raw_chunk_bytes = payload.get("h2d_chunk_bytes")
    final_weights = receiver.install(
        target_version=target_version,
        timeout_s=payload.get("timeout_s"),
        load_chunk=_load_chunk,
        h2d_chunk_bytes=(
            DEFAULT_H2D_CHUNK_BYTES if raw_chunk_bytes is None else raw_chunk_bytes
        ),
        emit_grouped_experts=emit_grouped,
        unit_installer=unit_installer,
    )
    if emit_grouped and direct_targets is not None and final_weights:
        final_weights, d_cnt, fb_cnt, copy_s, unroll_s = _direct_copy_grouped_experts(
            final_weights,
            direct_targets,
            specs=receiver.specs,
            ep_size=receiver.ep_size,
            ep_rank=receiver.ep_rank,
            allow_empty=False,
        )
        direct_totals[0] += d_cnt
        direct_totals[1] += fb_cnt
        direct_totals[2] += copy_s
        direct_totals[3] += unroll_s
    if prof and emit_grouped and context.tp_rank in (0, context.tp_size - 1):
        logger.info(
            "[tpu-delta-direct] tp=%d v=%d direct=%d fb=%d rem=%d copy=%.3fs unroll=%.3fs",
            context.tp_rank,
            target_version,
            direct_totals[0],
            direct_totals[1],
            len(final_weights),
            direct_totals[2],
            direct_totals[3],
        )
    return final_weights


DELTA_WEIGHT_UPDATE_HANDLERS = {
    "tpu_delta.init_receiver": init_receiver,
    "tpu_delta.begin_receive": begin_receive,
    "tpu_delta.install": install,
}
