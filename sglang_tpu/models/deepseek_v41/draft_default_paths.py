# SPDX-License-Identifier: Apache-2.0
"""Keep the DeepSeek-V4.1 DSpark draft's MoE on the default paths while the target
uses its TPU-specific ones.

Two target settings also reach the draft, whose MoE layers are built by the same
DeepseekV2MoE class (``is_nextn=True``):

- ``SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE`` converts every FP4 MoE layer to the
  layout-2 local expert loop, which quantizes each whole row (and the expert
  intermediate) to FP8 instead of gmm_v2's one scale per 512 columns.
  ``SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE=1`` leaves the draft's layers on gmm_v2.
- ``SGLANG_SHARED_EXPERT_TP1`` replicates every shared expert (the fused EP kernel
  needs that for the target), so the FP8 scales of the shared down projection span
  all of K instead of K / TP. ``SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP=1`` builds the
  draft's shared experts TP-sharded, as core does by default.

Both switches default off (the draft follows the target as before) and log one
``site=`` line per draft layer when they apply.

``SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1`` (draft_fused_ep_matched) keeps the
draft on fused EP with the default paths' arithmetic instead: its shared experts
stay replicated (in the op), with the down projection quantized per K shard as
the TP-sharded layer quantizes it, which the hook below arranges before the
weights load. With it, :func:`check_engaged` requires every draft MoE layer on
the matched op.
"""

from __future__ import annotations

import logging

import torch

from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# Set on a DSpark draft MoE layer's experts module (FusedMoE), which does not know
# it belongs to the draft.
DRAFT_EXPERTS_ATTR = "_tpu_dsv41_draft_experts"


def default_moe_enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE.get())


def shared_expert_tp_enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP.get())


def matched_enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED.get())


def check_env() -> None:
    """Startup check (TPU platform server-args validation, so a refusal stops the
    server rather than the plugin load): the draft's fused EP needs the replicated
    shared expert; the default MoE path cannot feed the whole-draft megakernel;
    the matched op computes its own routing, which the routing-metadata prologue
    would replace."""
    if default_moe_enabled() and tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE=1 keeps the draft's routed experts "
            "on gmm_v2, but SGLANG_TPU_DSV41_L2_DRAFT_MK=1 needs them as local "
            "expert tables: unset one of them."
        )
    if matched_enabled() and tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1 routes with the default "
            "path's precision inside the fused op; "
            "SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS=1 would replace that "
            "routing: unset one of them."
        )
    if shared_expert_tp_enabled() and matched_enabled():
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1 runs the draft's shared "
            "experts replicated inside the fused op, with the TP-sharded layer's "
            "quantization; unset SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP."
        )
    if shared_expert_tp_enabled() and tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP=1 builds the draft's shared "
            "experts TP-sharded, which SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1 cannot run "
            "(it needs SGLANG_SHARED_EXPERT_TP1): unset one of them."
        )


def is_draft_experts(layer: torch.nn.Module) -> bool:
    return bool(getattr(layer, DRAFT_EXPERTS_ATTR, False))


def skips_local_expert_moe(layer: torch.nn.Module) -> bool:
    """Whether this FusedMoE layer keeps gmm_v2 although the local expert loop is on."""
    if not (default_moe_enabled() and is_draft_experts(layer)):
        return False
    logger.info(
        "[dsv41] site=draft_default_moe used=True layer=%s path=gmm_v2 "
        "(local expert loop skipped for the DSpark draft)",
        getattr(layer, "layer_id", "?"),
    )
    return True


def init_draft_moe(original, moe, *args, **kwargs) -> None:
    """AROUND DeepseekV2MoE.__init__: mark a draft (NextN) layer's experts and, with
    SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP=1, build its shared experts TP-sharded;
    with SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1, have its replicated shared down
    projection keep its weight quantized per K shard too."""
    from sglang.srt.environ import envs

    is_nextn = bool(kwargs.get("is_nextn", False))
    if is_nextn and shared_expert_tp_enabled():
        with envs.SGLANG_SHARED_EXPERT_TP1.override(False):
            original(moe, *args, **kwargs)
        if getattr(moe, "shared_experts", None) is not None:
            if moe._shared_expert_tp1:
                raise RuntimeError(
                    "SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP=1: the draft's shared "
                    "experts were still built replicated (an MoE backend forces it)"
                )
            logger.info(
                "[dsv41] site=draft_shared_expert_tp used=True layer=%s "
                "parallel_group=tp",
                getattr(moe, "layer_id", "?"),
            )
    else:
        original(moe, *args, **kwargs)
    if is_nextn and getattr(moe, "experts", None) is not None:
        setattr(moe.experts, DRAFT_EXPERTS_ATTR, True)
    if is_nextn and matched_enabled():
        from sglang_tpu.models.deepseek_v41 import draft_fused_ep_matched

        draft_fused_ep_matched.mark_shared_down(moe)


def check_engaged(draft_model: torch.nn.Module) -> None:
    """After the draft's weights are prepared: fail the drafter's startup unless every
    draft MoE layer took the default paths the switches ask for. A hook that was not
    installed (the registry logs and skips a failed install) leaves no draft layer
    marked, which this catches."""
    want_moe, want_tp = default_moe_enabled(), shared_expert_tp_enabled()
    want_matched = matched_enabled()
    if not (want_moe or want_tp or want_matched):
        return
    from sglang_tpu import dsv4_mxfp4_k32z as k32z
    from sglang_tpu.models.deepseek_v41 import fused_ep_op, local_expert_moe

    layers = [
        m
        for m in draft_model.modules()
        if getattr(m, "is_nextn", False) and getattr(m, "experts", None) is not None
    ]
    problems = []
    if not layers:
        problems.append("the draft model has no NextN MoE layer")
    for moe in layers:
        lid = getattr(moe, "layer_id", "?")
        if not is_draft_experts(moe.experts):
            problems.append(f"layer {lid}: experts not marked (hook not installed?)")
        if want_moe and getattr(moe.experts, local_expert_moe.READY_ATTR, False):
            problems.append(f"layer {lid}: runs the local expert loop")
        if want_matched:
            # The matched fused op instead of gmm_v2 (draft_fused_ep_matched).
            key = getattr(moe, fused_ep_op._KEY_ATTR, None)
            if not getattr(moe, fused_ep_op.READY_ATTR, False) or key is None:
                problems.append(f"layer {lid}: does not run fused EP")
            elif not fused_ep_op.key_matched(key):
                problems.append(f"layer {lid}: runs fused EP without the matched op")
        # Every requested default draft layer runs gmm_v2: not fused EP, and its
        # experts converted to the gmm layout (a K32Z deferral finished as K512).
        elif getattr(moe, fused_ep_op.READY_ATTR, False) or (
            getattr(moe, "dp_local_forward", None) is not None
        ):
            problems.append(f"layer {lid}: runs fused EP")
        if k32z.is_deferred(moe.experts):
            problems.append(f"layer {lid}: experts still in the checkpoint layout")
        if (
            want_tp
            and getattr(moe, "shared_experts", None) is not None
            and moe._shared_expert_tp1
        ):
            problems.append(f"layer {lid}: shared experts replicated")
    if problems:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE / DRAFT_SHARED_EXPERT_TP / "
            "DRAFT_FUSED_EP_MATCHED: the DSpark draft did not take the default "
            "paths: " + "; ".join(problems)
        )
    logger.info(
        "[dsv41] site=draft_default_paths_engaged layers=%d default_moe=%s "
        "shared_expert_tp=%s matched_fused_ep=%s",
        len(layers),
        want_moe,
        want_tp,
        want_matched,
    )


def hook_specs():
    """Registered when any switch is on; checks the combination at startup."""
    from sglang.srt.plugins.hook_registry import HookType

    if not (default_moe_enabled() or shared_expert_tp_enabled() or matched_enabled()):
        return []
    return [
        (
            "sglang.srt.models.deepseek_v2.DeepseekV2MoE.__init__",
            init_draft_moe,
            HookType.AROUND,
        )
    ]
