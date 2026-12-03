# SPDX-License-Identifier: Apache-2.0
"""Opt-in plugin hooks for serving FP8 Qwen MoE layers via ``fused_ep_moe_v2``.

Registered only when ``SGLANG_TPU_USE_FUSED_EP_MOE_V2=1``.

prepare_tpu_fused_ep_moe_v2
  Why: ``fused_ep_moe_v2`` consumes the 3-D channelwise FP8 expert weights that
       ``Fp8MoEMethod.process_weights_after_loading`` produces, needs their
       per-channel scales staged as owned 2-D ``float32`` base buffers, and
       must build/cache its custom op outside Dynamo compilation.
  How: AFTER ``DefaultModelLoader.postprocess_weights`` prepares eligible
       ``Qwen2MoeSparseMoeBlock`` layers and marks their owning
       ``ffn_boundary`` as pre-reduced.
  Upstream PR or issue: not filed (TPU-only kernel integration).
  Remove when: core exposes a post-quant-processing platform loader hook and a
       generic logits-taking MoE runner backend seam.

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
"""

from __future__ import annotations

from typing import Any

from sglang_tpu.envs import envs as tpu_envs

# Mirrored from `sglang_tpu.moe.pallas.fused_moe_v2_op` so importing
# `sglang_tpu.hooks` stays lightweight and does not eagerly import `torch`.
_READY_ATTR = "_tpu_fused_ep_v2_ready"
_SUMMED_ATTR = "_tpu_fused_ep_v2_summed"
_MIN_TOKENS_ATTR = "_tpu_fused_ep_v2_min_tokens"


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


def prepare_tpu_fused_ep_moe_v2(result: Any, model: Any, target_device: Any) -> Any:
    """AFTER ``DefaultModelLoader.postprocess_weights``."""
    if getattr(target_device, "type", None) == "tpu":
        from sglang.srt.model_loader.loader import QuantizedRLModelLoader

        if QuantizedRLModelLoader.is_reload_scenario(model):
            return result
        from sglang_tpu.moe.pallas.fused_moe_v2_op import (
            prepare_model_for_fused_ep_moe_v2,
        )

        prepare_model_for_fused_ep_moe_v2(model)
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
    return original(
        moe,
        hidden_states,
        forward_batch=forward_batch,
        defer_finalize=defer_finalize,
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

    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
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
