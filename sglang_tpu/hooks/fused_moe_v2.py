# SPDX-License-Identifier: Apache-2.0
"""Opt-in plugin hooks for serving FP8 Qwen MoE layers via ``fused_ep_moe_v2``.

Registered only when ``SGLANG_TPU_USE_FUSED_EP_MOE_V2=1``.

prepare_tpu_fused_ep_moe_v2
  Why: ``ModelRunner.load_model`` calls ``TpuSRTPlatform.post_load_model`` for
       every serving loader (default, dummy, presharded, sharded-state, Run:AI),
       but standalone callers of ``sglang.srt.model_loader.get_model`` bypass
       ``ModelRunner``.
  How: AFTER ``sglang.srt.model_loader.get_model`` prepares eligible
       ``Qwen2MoeSparseMoeBlock`` layers on TPU (idempotent with
       ``TpuSRTPlatform.post_load_model``).
  Upstream PR or issue: not filed (TPU-only kernel integration).
  Remove when: ``get_model`` calls ``current_platform.post_load_model`` directly.

forward_qwen_fused_ep_moe_v2
  Why: ``fused_ep_moe_v2`` scores router logits and runs top-k inside the
       kernel, so armed layers bypass ``self.topk`` and ``self.experts`` and
       separately reduce the TP-sharded ``shared_expert``.
  How: AROUND ``Qwen2MoeSparseMoeBlock.forward`` dispatches armed layers to
       ``sglang_tpu.moe.pallas.fused_moe_v2_op.forward_fused_ep_moe_v2`` and
       forwards unarmed layers to the original method unchanged.
  Upstream PR or issue: not filed.
  Remove when: ``Qwen2MoeSparseMoeBlock`` supports a logits-based fused EP
       runner backend directly.

mark_fused_ep_moe_v2_summed
  Why: ``Qwen3_5*DecoderLayer`` and ``Qwen3Next*DecoderLayer`` construct
       ``Qwen2MoeSparseMoeBlock(..., reduce_results=False)`` and call
       ``self.ffn_boundary.exit(forward_batch)`` / ``finish(...)`` without
       forwarding ``summed_by_compute``.
  How: AROUND ``StageBoundary.exit`` and ``StageBoundary.complete_now`` sets
       ``summed_by_compute=True`` only for boundaries tagged during preparation
       (``StageBoundary.finish`` delegates to ``exit``).
  Upstream PR or issue: not filed.
  Remove when: Qwen3.5 / Qwen3-Next decoder layers forward
       ``summed_by_compute`` from their MLP like ``qwen3_moe.py``.

scope_qwen_replicated_shared_expert
  Why: ``Qwen2MoeSparseMoeBlock`` constructs ``shared_expert`` as TP-sharded
       when no MoE A2A backend is active, forcing an exposed standalone TP
       all-reduce per layer alongside ``fused_ep_moe_v2``. Opt-in via
       ``SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT=1``.
  How: AROUND ``Qwen2MoeSparseMoeBlock.__init__`` opens a per-thread context
       for non-NextN layers so ``replicate_qwen_shared_expert_mlp`` only
       applies to ``shared_expert`` inside eligible MoE blocks, and tags the
       block for double-count-safe ``gmm_v2`` fallback.
  Upstream PR or issue: not filed.
  Remove when: ``Qwen2MoeSparseMoeBlock`` honors replicated ``shared_expert``
       (e.g. ``SGLANG_SHARED_EXPERT_TP1``) natively with rank-safe fallback.

replicate_qwen_shared_expert_mlp
  Why: Same as ``scope_qwen_replicated_shared_expert``; injects
       ``parallel_group="replicated"`` (TP=1) into ``shared_expert``'s
       ``Qwen2MoeMLP`` construction so every rank loads full weights with no
       post-shared-expert all-reduce.
  How: AROUND ``Qwen2MoeMLP.__init__`` sets ``parallel_group="replicated"``
       only while inside ``scope_qwen_replicated_shared_expert`` and when
       ``prefix`` ends with ``shared_expert``.
  Upstream PR or issue: not filed.
  Remove when: ``Qwen2MoeSparseMoeBlock`` honors replicated ``shared_expert``
       natively.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from sglang_tpu.envs import envs as tpu_envs

# Mirrored from `sglang_tpu.moe.pallas.fused_moe_v2_op` so importing
# `sglang_tpu.hooks` stays lightweight and does not eagerly import `torch`.
_READY_ATTR = "_tpu_fused_ep_v2_ready"
_SUMMED_ATTR = "_tpu_fused_ep_v2_summed"
_MIN_TOKENS_ATTR = "_tpu_fused_ep_v2_min_tokens"
_REPLICATED_SHARED_ATTR = "_tpu_fused_ep_v2_replicated_shared"

_REPLICATE_SHARED_STATE: ContextVar[list[bool] | None] = ContextVar(
    "tpu_fused_ep_v2_replicate_shared", default=None
)


def _tensor_row_count(tensor: Any) -> int | None:
    shape = getattr(tensor, "shape", None)
    if shape is None or len(shape) == 0:
        return None
    rows = 1
    for dim in shape[:-1]:
        rows *= int(dim)
    return rows


def _batch_row_count(forward_batch: Any) -> int | None:
    input_ids = getattr(forward_batch, "input_ids", None)
    shape = getattr(input_ids, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    return None


def scope_qwen_replicated_shared_expert(
    original: Any, moe: Any, *args: Any, **kwargs: Any
) -> Any:
    """AROUND ``Qwen2MoeSparseMoeBlock.__init__``."""
    is_nextn = bool(
        kwargs["is_nextn"]
        if "is_nextn" in kwargs
        else (args[5] if len(args) > 5 else False)
    )
    if is_nextn:
        token = _REPLICATE_SHARED_STATE.set(None)
        try:
            return original(moe, *args, **kwargs)
        finally:
            _REPLICATE_SHARED_STATE.reset(token)

    state = [False]
    token = _REPLICATE_SHARED_STATE.set(state)
    try:
        result = original(moe, *args, **kwargs)
    finally:
        _REPLICATE_SHARED_STATE.reset(token)
    if state[0]:
        if getattr(moe, "is_nextn", False):
            raise RuntimeError(
                "SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT replicated "
                "shared_expert on a NextN draft layer; update positional is_nextn "
                "inspection in scope_qwen_replicated_shared_expert"
            )
        setattr(moe, _REPLICATED_SHARED_ATTR, True)
    return result


def replicate_qwen_shared_expert_mlp(
    original: Any, mlp: Any, *args: Any, **kwargs: Any
) -> Any:
    """AROUND ``Qwen2MoeMLP.__init__``."""
    state = _REPLICATE_SHARED_STATE.get()
    if state is not None:
        prefix = kwargs.get("prefix", args[5] if len(args) > 5 else "")
        prefix_str = "" if prefix is None else str(prefix)
        if prefix_str == "shared_expert" or prefix_str.endswith(".shared_expert"):
            existing = kwargs.get("parallel_group")
            if existing not in (None, "tp", "replicated"):
                raise ValueError(
                    "SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT expected "
                    f"shared_expert parallel_group in (None, 'tp', 'replicated'), "
                    f"got {existing!r}"
                )
            kwargs["parallel_group"] = "replicated"
            state[0] = True
    return original(mlp, *args, **kwargs)


def prepare_tpu_fused_ep_moe_v2(result: Any, *args: Any, **kwargs: Any) -> Any:
    """AFTER ``sglang.srt.model_loader.get_model``."""
    del args
    device_config = kwargs.get("device_config")
    device = getattr(device_config, "device", None)
    if getattr(device, "type", device) == "tpu":
        from sglang_tpu.moe.pallas.fused_moe_v2_op import (
            prepare_model_for_fused_ep_moe_v2,
        )

        prepare_model_for_fused_ep_moe_v2(result)
    return result


def forward_qwen_fused_ep_moe_v2(
    original: Any,
    moe: Any,
    hidden_states: Any,
    forward_batch: Any = None,
    defer_finalize: bool = False,
) -> Any:
    """AROUND ``Qwen2MoeSparseMoeBlock.forward``."""
    if getattr(moe, _READY_ATTR, False):
        min_tokens = int(getattr(moe, _MIN_TOKENS_ATTR, 0))
        use_fused = True
        rows: int | None = None
        if min_tokens > 0:
            rows = _tensor_row_count(hidden_states)
            if rows is None:
                raise RuntimeError(
                    "SGLANG_TPU_FUSED_EP_MOE_V2_MIN_TOKENS requires tensor hidden_states"
                )
            batch_rows = (
                _batch_row_count(forward_batch) if forward_batch is not None else None
            )
            if batch_rows is not None and batch_rows != rows:
                raise RuntimeError(
                    "SGLANG_TPU_FUSED_EP_MOE_V2_MIN_TOKENS requires hidden_states rows "
                    f"({rows}) == forward_batch.input_ids rows ({batch_rows}) so "
                    "StageBoundary.exit and Qwen2MoeSparseMoeBlock.forward agree on "
                    "summed_by_compute"
                )
            use_fused = rows >= min_tokens
        if use_fused:
            from sglang_tpu.moe.pallas.fused_moe_v2_op import forward_fused_ep_moe_v2

            return forward_fused_ep_moe_v2(
                moe,
                hidden_states,
                forward_batch=forward_batch,
                defer_finalize=defer_finalize,
            )
        if getattr(moe, _REPLICATED_SHARED_ATTR, False) and (rows is None or rows > 0):
            from sglang_tpu.moe.pallas.fused_moe_v2_op import (
                forward_replicated_shared_fallback,
            )

            return forward_replicated_shared_fallback(
                moe,
                hidden_states,
                forward_batch=forward_batch,
                defer_finalize=defer_finalize,
            )
        return original(
            moe,
            hidden_states,
            forward_batch=forward_batch,
            defer_finalize=defer_finalize,
        )
    if getattr(moe, "is_nextn", False):
        return original(
            moe,
            hidden_states,
            forward_batch=forward_batch,
            defer_finalize=defer_finalize,
        )
    if (
        getattr(moe, _REPLICATED_SHARED_ATTR, False)
        and int(getattr(moe, "tp_size", 1)) > 1
    ):
        raise RuntimeError(
            "Qwen2MoeSparseMoeBlock has replicated shared_expert "
            "(SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT=1) but was never "
            "prepared for fused_ep_moe_v2; running the stock forward would "
            "multiply shared_expert by tp_size in the outer all-reduce"
        )
    raise RuntimeError(
        "Qwen2MoeSparseMoeBlock layer "
        f"{getattr(moe, 'layer_id', '?')} was never prepared for fused_ep_moe_v2 "
        "(SGLANG_TPU_USE_FUSED_EP_MOE_V2=1); ensure the model passed through "
        "current_platform.post_load_model(model) or "
        "prepare_model_for_fused_ep_moe_v2(model) before forward"
    )


def mark_fused_ep_moe_v2_summed(
    original: Any, boundary: Any, *args: Any, **kwargs: Any
) -> Any:
    """AROUND ``StageBoundary.exit`` / ``StageBoundary.complete_now``."""
    if getattr(boundary, _SUMMED_ATTR, False):
        min_tokens = int(getattr(boundary, _MIN_TOKENS_ATTR, 0))
        if min_tokens <= 0:
            kwargs["summed_by_compute"] = True
        else:
            if "hidden_states" in kwargs:
                rows = _tensor_row_count(kwargs["hidden_states"])
            elif args and hasattr(args[0], "shape"):
                rows = _tensor_row_count(args[0])
            else:
                fb = kwargs.get("forward_batch", args[0] if args else None)
                rows = _batch_row_count(fb)
            if rows is None:
                raise RuntimeError(
                    "SGLANG_TPU_FUSED_EP_MOE_V2_MIN_TOKENS could not determine token "
                    "count at StageBoundary exit"
                )
            if rows >= min_tokens:
                kwargs["summed_by_compute"] = True
    return original(boundary, *args, **kwargs)


def hook_specs() -> list[tuple]:
    """Return hook triples only when ``SGLANG_TPU_USE_FUSED_EP_MOE_V2=1``."""
    if not tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.get():
        return []
    from sglang.srt.plugins.hook_registry import HookType

    specs = [
        (
            "sglang.srt.model_loader.get_model",
            prepare_tpu_fused_ep_moe_v2,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
            forward_qwen_fused_ep_moe_v2,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.layer_boundary.stage.StageBoundary.exit",
            mark_fused_ep_moe_v2_summed,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.layer_boundary.stage.StageBoundary.complete_now",
            mark_fused_ep_moe_v2_summed,
            HookType.AROUND,
        ),
    ]
    if tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT.get():
        specs.extend(
            [
                (
                    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.__init__",
                    scope_qwen_replicated_shared_expert,
                    HookType.AROUND,
                ),
                (
                    "sglang.srt.models.qwen2_moe.Qwen2MoeMLP.__init__",
                    replicate_qwen_shared_expert_mlp,
                    HookType.AROUND,
                ),
            ]
        )
    return specs
