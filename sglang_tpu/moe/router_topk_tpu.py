# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas router top-k on TPU.

``biased_topk_impl`` (sigmoid scores + correction bias, then top-k) lowers on
TPU to an XLA sort over all experts plus a gather and reductions: 7 us per
MoE layer for Kimi-K3's top-16 of 896 at batch 1, 750 us at 4096 tokens.
This kernel does sigmoid, the biased choice, k rounds of argmax-and-mask, the
weight gather and the renormalization in VMEM, at every batch size
(sglang_tpu/kernels/router_topk.py); this module
registers it as an op and routes eligible ``biased_topk_impl`` calls to it.

Ties pick the lowest expert id, which ``torch.topk`` does not promise; the
selected set differs from the sort only on exactly tied scores.
"""

# PEP 563 must stay off so cpu_export_jax_op sees real jax.Array annotations.

from threading import Lock
from typing import Callable

import torch

# Expert counts validated against biased_topk_impl on TPU: Kimi-K3 (top-16 of
# 896) and GLM-5.3-Flash (top-8 of 288). Other sigmoid routers (e.g. Kimi-K2.x
# with 384) keep the sort until they are measured.
VALIDATED_NUM_EXPERTS = frozenset({288, 896})
# Decode/verify batch ceiling for the fused router gate GEMM + top-k kernel.
# The single-core fused kernel wins at small T (verify bs<=6 at nextn=3 -> T<=24,
# draft bs<=24) but its serial top-k loop overtakes the separate gate GEMM +
# tiled router_topk from T~32 upward, so larger verify/prefill chunks keep the
# separate path.
FUSED_ROUTER_GATE_MAX_TOKENS = 24

_OP: list = []
_FUSED_OP: list = []
_OP_LOCK = Lock()
# Plain bool: Dynamo traces the eligibility check.
_OP_READY = False


def _build_op() -> Callable:
    import jax  # noqa: F401  (force loud failure if JAX is missing)

    from sglang_tpu.kernels.router_topk import router_topk_jax
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _wrapped(
        logits: jax.Array,
        bias: jax.Array,
        k: int,
        renormalize: bool,
        eps: float,
        scale: float,
    ) -> tuple[jax.Array, jax.Array]:
        return router_topk_jax(logits, bias, k, renormalize, eps, scale)

    def _fake(logits, bias, k, renormalize, eps, scale):
        t = logits.shape[0]
        return (
            logits.new_empty((t, k), dtype=torch.float32),
            logits.new_empty((t, k), dtype=torch.int32),
        )

    op = cpu_export_jax_op("sglang_tpu_pallas::router_topk", _wrapped)
    op.register_fake(_fake)
    return op


def _build_fused_op() -> Callable:
    import jax  # noqa: F401  (force loud failure if JAX is missing)

    from sglang_tpu.kernels.router_topk import fused_router_gate_topk_jax
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _wrapped(
        x: jax.Array,
        w_k: jax.Array,
        bias: jax.Array,
        num_experts: int,
        k: int,
        renormalize: bool,
        eps: float,
        scale: float,
    ) -> tuple[jax.Array, jax.Array]:
        return fused_router_gate_topk_jax(
            x, w_k, bias, num_experts, k, renormalize, eps, scale
        )

    def _fake(x, w_k, bias, num_experts, k, renormalize, eps, scale):
        t = x.shape[0]
        return (
            x.new_empty((t, k), dtype=torch.float32),
            x.new_empty((t, k), dtype=torch.int32),
        )

    op = cpu_export_jax_op("sglang_tpu_pallas::fused_router_gate_topk", _wrapped)
    op.register_fake(_fake)
    return op


def register_router_topk_op() -> None:
    """Register the ops when enabled; must run before torch.compile traces the
    model. Left unregistered, every call keeps the generic top-k."""
    global _OP_READY
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_ENABLE_ROUTER_TOPK_KERNEL.get():
        return
    with _OP_LOCK:
        if not _OP:
            _OP.append(_build_op())
        if not _FUSED_OP:
            _FUSED_OP.append(_build_fused_op())
        _OP_READY = True


def router_topk_enabled() -> bool:
    """SGLANG_TPU_ENABLE_ROUTER_TOPK_KERNEL, as registered: gates every fast
    router path here, so turning it off restores the generic top-k."""
    return _OP_READY


def fits_sigmoid_router_topk(num_tokens: int) -> bool:
    """True when ``sigmoid_router_topk`` takes a batch of this many tokens."""
    return router_topk_enabled() and num_tokens > 0


def sigmoid_router_topk(
    logits: torch.Tensor, bias: torch.Tensor, k: int, eps: float, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """For models that route outside ``biased_topk_impl``: top-k of
    ``sigmoid(logits) + bias``, weights renormalized over the top-k and scaled.
    logits [T, E] f32, bias [E] f32; returns f32 weights and i32 ids, [T, k]."""
    return _OP[0](logits, bias, k, True, eps, scale)


def _eligible(gating_output, correction_bias, topk, num_fused_shared_experts) -> bool:
    return (
        _OP_READY
        and num_fused_shared_experts == 0
        and correction_bias is not None
        and correction_bias.dim() == 1
        # The kernel adds scores + bias in f32, as torch does for an f32 bias
        # (Kimi-K3 casts its bias to f32 post-load). A bf16 bias would round
        # the sum to bf16 in torch, so it keeps the sort.
        and correction_bias.dtype == torch.float32
        and gating_output.dim() == 2
        and gating_output.shape[0] > 0
        and gating_output.shape[1] in VALIDATED_NUM_EXPERTS
        and topk <= 128
    )


def _run(
    gating_output,
    correction_bias,
    topk,
    renormalize,
    routed_scaling_factor,
    apply_routed_scaling_factor_on_output,
):
    from sglang.srt.layers.moe.topk import _RENORMALIZE_SUM_EPSILON

    scale = (
        float(routed_scaling_factor)
        if renormalize
        and apply_routed_scaling_factor_on_output
        and routed_scaling_factor is not None
        else 1.0
    )
    return _OP[0](
        gating_output,
        correction_bias,
        topk,
        bool(renormalize),
        float(_RENORMALIZE_SUM_EPSILON),
        scale,
    )


def biased_topk_around(
    original,
    hidden_states,
    gating_output,
    correction_bias,
    topk,
    renormalize,
    scoring_func="sigmoid",
    num_fused_shared_experts=0,
    routed_scaling_factor=None,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
    apply_routed_scaling_factor_on_output=False,
):
    """AROUND hook for ``topk.biased_topk_impl``."""
    if not (
        scoring_func == "sigmoid"
        and expert_location_dispatch_info is None
        and _eligible(gating_output, correction_bias, topk, num_fused_shared_experts)
    ):
        return original(
            hidden_states,
            gating_output,
            correction_bias,
            topk,
            renormalize,
            scoring_func,
            num_fused_shared_experts,
            routed_scaling_factor,
            num_token_non_padded,
            expert_location_dispatch_info,
            apply_routed_scaling_factor_on_output,
        )
    return _run(
        gating_output,
        correction_bias,
        topk,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )


def biased_grouped_topk_around(
    original,
    hidden_states,
    gating_output,
    correction_bias,
    topk,
    renormalize,
    num_expert_group=None,
    topk_group=None,
    num_fused_shared_experts=0,
    routed_scaling_factor=None,
    apply_routed_scaling_factor_on_output=False,
):
    """AROUND hook for ``topk.biased_grouped_topk_impl``: with one expert group
    the group mask keeps every expert, so it is the plain biased top-k."""
    if not (
        num_expert_group in (None, 1)
        and topk_group in (None, 1)
        and _eligible(gating_output, correction_bias, topk, num_fused_shared_experts)
    ):
        return original(
            hidden_states,
            gating_output,
            correction_bias,
            topk,
            renormalize,
            num_expert_group,
            topk_group,
            num_fused_shared_experts,
            routed_scaling_factor,
            apply_routed_scaling_factor_on_output,
        )
    return _run(
        gating_output,
        correction_bias,
        topk,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )


def maybe_fused_router_gate_topk(
    hidden_states: torch.Tensor,
    gate,
    topk,
):
    """Run fused router gate GEMM + top-k on TPU for small decode/verify batches.

    Returns a ``StandardTopKOutput`` when eligible, or ``None`` to fall back to
    separate ``gate(hidden_states)`` + ``topk(hidden_states, router_logits)``.
    """
    if not _OP_READY or not _FUSED_OP:
        return None
    if (
        hidden_states.device.type != "tpu"
        or hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
    ):
        return None
    num_tokens, hidden = hidden_states.shape
    if num_tokens <= 0 or num_tokens > FUSED_ROUTER_GATE_MAX_TOKENS:
        return None
    w_k = getattr(gate, "_tpu_router_wk", None)
    if (
        w_k is None
        or w_k.dim() != 2
        or w_k.dtype != torch.bfloat16
        or w_k.shape[0] != hidden
        or w_k.shape[1] % 128 != 0
    ):
        return None
    if gate.weight.dtype != torch.bfloat16:
        return None

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.topk import (
        _RENORMALIZE_SUM_EPSILON,
        build_precomputed_topk_output,
    )
    from sglang.srt.runtime_context import get_exec

    if get_exec().deterministic.enable_deterministic_inference:
        return None
    if getattr(topk, "enable_waterfill", False) or (
        getattr(topk, "waterfill_balancer", None) is not None
    ):
        return None
    if (
        envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        or envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
        or envs.SGLANG_TPU_SIMULATE_PERFECT_BALANCED_EXPERTS.get()
    ):
        return None

    cfg = topk.topk_config
    correction_bias = cfg.correction_bias
    if (
        cfg.scoring_func != "sigmoid"
        or cfg.custom_routing_function is not None
        or cfg.num_shared_topk_slots != 0
        or cfg.sqrtsoftplus_log1p
        or (
            cfg.use_grouped_topk
            and (
                cfg.num_expert_group not in (None, 1)
                or cfg.topk_group not in (None, 1)
            )
        )
        or correction_bias is None
        or correction_bias.dim() != 1
        or correction_bias.dtype != torch.float32
        or cfg.top_k > 128
    ):
        return None
    num_experts = int(correction_bias.shape[0])
    if (
        num_experts not in VALIDATED_NUM_EXPERTS
        or gate.weight.shape[0] != num_experts
        or w_k.shape[1] < num_experts
        or cfg.top_k > num_experts
    ):
        return None
    if (
        not cfg.renormalize
        and cfg.apply_routed_scaling_factor_on_output
        and cfg.routed_scaling_factor not in (None, 1.0)
    ):
        return None

    num_token_non_padded, expert_location_dispatch_info = (
        topk._resolve_routing_inputs(None, None)
    )
    if expert_location_dispatch_info is not None:
        return None

    bias_buf = getattr(gate, "_tpu_router_bias", None)
    if (
        correction_bias is getattr(gate, "e_score_correction_bias", None)
        and bias_buf is not None
        and bias_buf.dim() == 1
        and bias_buf.dtype == torch.float32
        and bias_buf.shape[0] == w_k.shape[1]
    ):
        bias = bias_buf
    else:
        bias = correction_bias

    scale = (
        float(cfg.routed_scaling_factor)
        if cfg.renormalize
        and cfg.apply_routed_scaling_factor_on_output
        and cfg.routed_scaling_factor is not None
        else 1.0
    )
    topk_weights, topk_ids = _FUSED_OP[0](
        hidden_states,
        w_k,
        bias,
        num_experts,
        cfg.top_k,
        bool(cfg.renormalize),
        float(_RENORMALIZE_SUM_EPSILON),
        scale,
    )
    return build_precomputed_topk_output(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        topk_config=cfg,
        layer_id=topk.layer_id,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=None,
    )
