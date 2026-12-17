# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas router top-k for small batches on TPU.

``biased_topk_impl`` (sigmoid scores + correction bias, then top-k) lowers on
TPU to an XLA sort over all experts plus a gather and reductions: 7 us per
MoE layer for Kimi-K3's top-16 of 896 at batch 1. This kernel does sigmoid,
the biased choice, k rounds of argmax-and-mask, the weight gather and the
renormalization in VMEM (sglang_tpu/kernels/router_topk.py); this module
registers it as an op and routes eligible ``biased_topk_impl`` calls to it.

Ties pick the lowest expert id, which ``torch.topk`` does not promise; the
selected set differs from the sort only on exactly tied scores.
"""

# PEP 563 must stay off so cpu_export_jax_op sees real jax.Array annotations.

import functools
from threading import Lock
from typing import Callable

import torch

# Batch sizes the kernel serves; larger batches keep the sort.
MAX_TOKENS = 64
# Expert counts validated against biased_topk_impl on TPU: Kimi-K3 (top-16 of
# 896) and GLM-5.3-Flash (top-8 of 288). Other sigmoid routers (e.g. Kimi-K2.x
# with 384) keep the sort until they are measured.
VALIDATED_NUM_EXPERTS = frozenset({288, 896})
# sqrtsoftplus routers (prescored kernel input): DeepSeek-V4.1's 384 experts,
# behind SGLANG_TPU_DSV41_ROUTER_TOPK_384.
SQRTSOFTPLUS_NUM_EXPERTS = frozenset({384})

_OP: list = []
# SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE: the kernel ranking a caller's [T, E] choice
# and returning the scores at the picked ids (vision_topk_around).
_CHOICE_OP: list = []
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
        prescored: bool,
    ) -> tuple[jax.Array, jax.Array]:
        return router_topk_jax(
            logits, bias, k, renormalize, eps, scale, prescored=prescored
        )

    def _fake(logits, bias, k, renormalize, eps, scale, prescored):
        t = logits.shape[0]
        return (
            logits.new_empty((t, k), dtype=torch.float32),
            logits.new_empty((t, k), dtype=torch.int32),
        )

    op = cpu_export_jax_op("sglang_tpu_pallas::router_topk", _wrapped)
    op.register_fake(_fake)
    return op


def _build_choice_op() -> Callable:
    import jax

    from sglang_tpu.kernels.router_topk import router_topk_jax
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _wrapped(
        scores: jax.Array, choice: jax.Array, k: int
    ) -> tuple[jax.Array, jax.Array]:
        bias = jax.numpy.zeros((scores.shape[1],), jax.numpy.float32)
        return router_topk_jax(
            scores, bias, k, False, 0.0, 1.0, prescored=True, choice=choice
        )

    def _fake(scores, choice, k):
        t = scores.shape[0]
        return (
            scores.new_empty((t, k), dtype=torch.float32),
            scores.new_empty((t, k), dtype=torch.int32),
        )

    op = cpu_export_jax_op("sglang_tpu_pallas::router_topk_choice", _wrapped)
    op.register_fake(_fake)
    return op


def choice_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(
        tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.get()
        and tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE.get()
    )


def register_router_topk_op() -> None:
    """Register the op when enabled; must run before torch.compile traces the
    model. Left unregistered, every call keeps the generic top-k."""
    global _OP_READY
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_ENABLE_ROUTER_TOPK_KERNEL.get():
        return
    with _OP_LOCK:
        if not _OP:
            _OP.append(_build_op())
        if choice_enabled() and not _CHOICE_OP:
            _CHOICE_OP.append(_build_choice_op())
        _OP_READY = True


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
        and 0 < gating_output.shape[0] <= MAX_TOKENS
        and gating_output.shape[1] in VALIDATED_NUM_EXPERTS
        and topk <= 128
    )


def _sqrtsoftplus_eligible(
    gating_output, correction_bias, topk, num_fused_shared_experts
) -> bool:
    """SGLANG_TPU_DSV41_ROUTER_TOPK_384: a decode-sized sqrtsoftplus router of 384
    experts. torch computes the scores (the same ops biased_topk_impl runs), so the
    biased choice is exact when torch's scores + bias promotes to f32: an f32 bias,
    or f32 scores (DeepSeek-V4.1 keeps its bias in bf16 next to f32 logits)."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(
        tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.get()
        and _OP_READY
        and num_fused_shared_experts == 0
        and correction_bias is not None
        and correction_bias.dim() == 1
        and gating_output.dim() == 2
        and correction_bias.numel() == gating_output.shape[1]
        and correction_bias.device == gating_output.device
        and gating_output.dtype in (torch.float32, torch.bfloat16)
        and correction_bias.dtype in (torch.float32, torch.bfloat16)
        and (
            correction_bias.dtype == torch.float32
            or gating_output.dtype == torch.float32
        )
        and 0 < gating_output.shape[0] <= MAX_TOKENS
        and gating_output.shape[1] in SQRTSOFTPLUS_NUM_EXPERTS
        and 0 < topk <= 128
    )


def _run(
    gating_output,
    correction_bias,
    topk,
    renormalize,
    routed_scaling_factor,
    apply_routed_scaling_factor_on_output,
    prescored=False,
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
        bool(prescored),
    )


def _large_batch_eligible(
    gating_output, correction_bias, topk, num_fused_shared_experts
):
    """Batches past the kernel's MAX_TOKENS (prefill) with one expert group.
    Gated like the kernel (SGLANG_TPU_ENABLE_ROUTER_TOPK_KERNEL via _OP_READY,
    validated expert counts), though this path does not run the op."""
    return (
        _OP_READY
        and num_fused_shared_experts == 0
        and correction_bias is not None
        and correction_bias.dim() == 1
        and gating_output.dim() == 2
        and gating_output.shape[0] > MAX_TOKENS
        and gating_output.shape[1] in VALIDATED_NUM_EXPERTS
        and topk <= 8
    )


def _no_gather_min_rows() -> int:
    """Minimum row count at which the bit-exact no-gather argmax router engages,
    or 0 when disabled.

    ``SGLANG_TPU_DSV41_ROUTER_TOPK_NO_GATHER_MIN_ROWS`` (> 0) sets an explicit
    inclusive row threshold covering both verify (e.g. >= 96) and extend
    (1024/2048). Otherwise ``SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER=1``
    enables it for rows > ``MAX_TOKENS`` (threshold ``MAX_TOKENS + 1`` = 65).
    """
    from sglang_tpu.envs import envs as tpu_envs

    min_rows = int(tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_NO_GATHER_MIN_ROWS.get() or 0)
    if min_rows > 0:
        return min_rows
    if tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER.get():
        return MAX_TOKENS + 1
    return 0


def _no_gather_sqrtsoftplus_eligible(
    gating_output, correction_bias, topk, num_fused_shared_experts
) -> bool:
    """Whether ``biased_topk_impl`` should run the bit-exact no-gather argmax
    router on a 384-expert sqrtsoftplus forward."""
    min_rows = _no_gather_min_rows()
    return bool(
        min_rows > 0
        and num_fused_shared_experts == 0
        and correction_bias is not None
        and correction_bias.dim() == 1
        and gating_output.dim() == 2
        and correction_bias.numel() == gating_output.shape[1]
        and correction_bias.device == gating_output.device
        and gating_output.dtype in (torch.float32, torch.bfloat16)
        and correction_bias.dtype in (torch.float32, torch.bfloat16)
        and (
            correction_bias.dtype == torch.float32
            or gating_output.dtype == torch.float32
        )
        and gating_output.shape[0] >= min_rows
        and gating_output.shape[1] in SQRTSOFTPLUS_NUM_EXPERTS
        and 0 < topk <= 8
    )


_prefill_sqrtsoftplus_eligible = _no_gather_sqrtsoftplus_eligible


# Non-finite clamp strictly above f32::min (-3.4e38) so XLA argmax on TPU7x
# advances past masked (-inf) lanes and still returns topk distinct expert ids
# on all-NaN / all--inf padding rows.
_NON_FINITE_FLOOR = -1e30


def _large_batch_pick_bit_exact(
    scores: torch.Tensor, choice: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prefill-sized (rows > MAX_TOKENS) top-k over ``choice`` returning the
    scores at the picked ids without XLA's sort (``topk``) or 2D row gather
    (``gather_fusion f32[T*k]``).

    Runs ``topk`` argmax-and-mask rounds over ``choice`` (finite-clamped so
    non-finite padding rows still yield ``topk`` distinct valid ids) and
    selects each pick's score via a one-hot int32 bit-pattern reduce, keeping
    every IEEE-754 bit (-0.0, subnormals and NaN payloads). Matches
    ``choice.topk(k)`` + ``scores.gather(-1, ids)`` bit for bit on finite
    distinct choices; exact ties pick the lowest expert id."""
    remaining = torch.nan_to_num(
        choice.float(),
        nan=_NON_FINITE_FLOOR,
        posinf=torch.finfo(torch.float32).max,
        neginf=_NON_FINITE_FLOOR,
    )
    score_bits = scores.float().contiguous().view(torch.int32)
    experts = torch.arange(scores.shape[1], device=scores.device, dtype=torch.int64)
    picks, weights = [], []
    for _ in range(topk):
        pick = remaining.argmax(dim=-1, keepdim=True)
        hit = experts == pick
        picks.append(pick)
        # Exactly one lane is True per row, so int32 sum recovers the exact bits.
        picked_bits = torch.where(hit, score_bits, 0).sum(
            dim=-1, keepdim=True, dtype=torch.int32
        )
        weights.append(picked_bits.view(torch.float32))
        remaining = remaining.masked_fill(hit, float("-inf"))
    return torch.cat(weights, dim=-1), torch.cat(picks, dim=-1)


def _large_batch_topk(
    gating_output,
    correction_bias,
    topk,
    renormalize,
    routed_scaling_factor,
    apply_routed_scaling_factor_on_output,
):
    """``biased_topk_impl`` for prefill-sized batches without XLA's TopK and
    the row gather it lowers to a general gather: k argmax-and-mask rounds,
    each pick's weight by a one-hot reduce
    (one nonzero term, so exact). Same picks as the sort; exact score ties go
    to the lowest expert id."""
    from sglang.srt.layers.moe.topk import _RENORMALIZE_SUM_EPSILON

    scores = gating_output.sigmoid()
    remaining = scores + correction_bias.view(1, -1)
    experts = torch.arange(scores.shape[1], device=scores.device)
    picks, weights = [], []
    for _ in range(topk):
        pick = remaining.argmax(dim=-1, keepdim=True)
        hit = experts == pick
        picks.append(pick)
        weights.append(torch.where(hit, scores, 0).sum(dim=-1, keepdim=True))
        remaining = remaining.masked_fill(hit, float("-inf"))
    topk_ids = torch.cat(picks, dim=-1)
    topk_weights = torch.cat(weights, dim=-1)
    if renormalize:
        topk_weights_sum = topk_weights.sum(dim=-1, keepdim=True, dtype=torch.float32)
        topk_weights = topk_weights / (topk_weights_sum + _RENORMALIZE_SUM_EPSILON)
        if apply_routed_scaling_factor_on_output:
            topk_weights *= routed_scaling_factor
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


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
    if (
        scoring_func == "sqrtsoftplus"
        and expert_location_dispatch_info is None
        and _no_gather_sqrtsoftplus_eligible(
            gating_output, correction_bias, topk, num_fused_shared_experts
        )
    ):
        from sglang.srt.layers.moe.topk import _RENORMALIZE_SUM_EPSILON

        scores = torch.nn.functional.softplus(gating_output).sqrt()
        choice = scores.view(scores.shape[0], -1) + correction_bias.view(
            -1, scores.shape[1]
        )
        if choice.dtype == torch.float32:
            topk_weights, topk_ids = _large_batch_pick_bit_exact(scores, choice, topk)
            if renormalize:
                topk_weights_sum = topk_weights.sum(
                    dim=-1, keepdim=True, dtype=torch.float32
                )
                topk_weights = topk_weights / (
                    topk_weights_sum + _RENORMALIZE_SUM_EPSILON
                )
            if apply_routed_scaling_factor_on_output:
                topk_weights = topk_weights * routed_scaling_factor
            return topk_weights.to(torch.float32), topk_ids.to(torch.int32)
    if (
        scoring_func == "sqrtsoftplus"
        and expert_location_dispatch_info is None
        # The kernel scales only inside its renormalization: an unnormalized
        # router that scales its output keeps the sort.
        and (renormalize or not apply_routed_scaling_factor_on_output)
        and _sqrtsoftplus_eligible(
            gating_output, correction_bias, topk, num_fused_shared_experts
        )
    ):
        # The scores exactly as biased_topk_impl computes them; the kernel takes
        # the biased choice, k argmax rounds, the gather and the renorm.
        scores = torch.nn.functional.softplus(gating_output).sqrt()
        return _run(
            scores,
            correction_bias,
            topk,
            renormalize,
            routed_scaling_factor,
            apply_routed_scaling_factor_on_output,
            prescored=True,
        )
    if (
        scoring_func == "sigmoid"
        and expert_location_dispatch_info is None
        and _large_batch_eligible(
            gating_output, correction_bias, topk, num_fused_shared_experts
        )
    ):
        return _large_batch_topk(
            gating_output,
            correction_bias,
            topk,
            renormalize,
            routed_scaling_factor,
            apply_routed_scaling_factor_on_output,
        )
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
    if (
        num_expert_group in (None, 1)
        and topk_group in (None, 1)
        and _large_batch_eligible(
            gating_output, correction_bias, topk, num_fused_shared_experts
        )
    ):
        return _large_batch_topk(
            gating_output,
            correction_bias,
            topk,
            renormalize,
            routed_scaling_factor,
            apply_routed_scaling_factor_on_output,
        )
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


@functools.cache
def _log_vision_site(used: bool, why: str, rows: int) -> None:
    """Trace-time engagement of SGLANG_TPU_DSV41_ROUTER_TOPK_384 on vision_topk, once
    per (used, why, rows): every boot with the env proves whether it engaged."""
    import logging

    logging.getLogger(__name__).info(
        "[dsv41] site=router_topk_384 used=%s why=%s rows=%d", used, why, rows
    )


def _vision_refusal(logits, topk_routed) -> str | None:
    """Why a decode-sized 384-expert vision router cannot take the kernel, or None
    (its scores are f32, so the choice is too; checked again after the add)."""
    if not _OP_READY:
        return "op_unregistered"
    if logits.dim() != 2 or logits.shape[1] not in SQRTSOFTPLUS_NUM_EXPERTS:
        return "experts"
    if not 0 < logits.shape[0] <= MAX_TOKENS:
        return f"rows_over_{MAX_TOKENS}"
    if not 0 < topk_routed <= 128:
        return "topk"
    return None


def vision_topk_around(
    original,
    moe,
    logits,
    input_ids,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
):
    """AROUND hook for ``vl_routing.vision_topk``, DeepSeek-V4.1's router for every
    non-hash MoE layer (its gate carries ``e_score_correction_bias_vl``).

    Its non-CUDA path ranks ``scores + bias`` (bias picked per row: text or image
    token) with torch.topk, which lowers to XLA's sort. Under the env, the same f32
    choice, computed by the same torch ops, goes to the kernel as prescored scores
    with a zero bias (adding +0.0 changes no f32 value's order); only the ids are
    taken from the kernel, and every later step (weight gather, shared slots,
    renormalization, padding) runs the original's code on them. Same picks as
    torch.topk except on exactly tied choices (the kernel takes the lowest id) and
    on non-finite choices (ranked lowest here, so ids stay valid and distinct)."""
    from sglang.srt.eplb.expert_location_dispatch import (
        transform_select_experts_inputs,
    )
    from sglang.srt.layers.moe.topk import (
        _RENORMALIZE_SUM_EPSILON,
        StandardTopKOutput,
        routing_simulation_enabled,
    )
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.multimodal.dsv41 import vl_routing
    from sglang.srt.utils import is_cuda
    from sglang_tpu.envs import envs as tpu_envs

    def keep(why=None):
        if why is not None:
            # Prefill-sized calls log one line for all their row counts.
            rows = -1 if why.startswith("rows_over") else int(logits.shape[0])
            _log_vision_site(False, why, rows)
        return original(
            moe, logits, input_ids, num_token_non_padded, expert_location_dispatch_info
        )

    use_decode_kernel = bool(tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.get())
    no_gather_min_rows = _no_gather_min_rows()
    if not use_decode_kernel and no_gather_min_rows <= 0:
        return keep()
    bound, dispatch_info = moe.topk.routing_inputs()
    non_padded = bound if num_token_non_padded is None else num_token_non_padded
    dispatch = (
        dispatch_info
        if expert_location_dispatch_info is None
        else expert_location_dispatch_info
    )
    config = moe.topk.topk_config
    topk_routed = config.top_k - config.num_shared_topk_slots
    if is_cuda():
        return keep("cuda")
    if dispatch is not None:
        return keep("expert_location_dispatch")
    if get_moe_a2a_backend().is_megamoe():
        return keep("mega_moe")
    if routing_simulation_enabled():
        return keep("routing_simulation")
    use_no_gather = (
        no_gather_min_rows > 0
        and logits.dim() == 2
        and logits.shape[0] >= no_gather_min_rows
    )
    if use_no_gather:
        if not (
            logits.shape[1] in SQRTSOFTPLUS_NUM_EXPERTS and 0 < topk_routed <= 8
        ):
            return keep(
                "experts"
                if logits.shape[1] not in SQRTSOFTPLUS_NUM_EXPERTS
                else "topk"
            )
    else:
        if not use_decode_kernel:
            return keep()
        refusal = _vision_refusal(logits, topk_routed)
        if refusal is not None:
            return keep(refusal)
    logits, correction_bias = transform_select_experts_inputs(
        logits, moe.gate.e_score_correction_bias, dispatch
    )
    scores = torch.nn.functional.softplus(logits.float()).sqrt()
    if input_ids is None:
        bias = correction_bias
    else:
        bias = torch.where(
            (input_ids == moe.config.image_token_id)[:, None],
            moe.gate.e_score_correction_bias_vl,
            correction_bias,
        )
    choice = scores + bias
    if choice.dtype != torch.float32:
        # An f64 bias would rank in f64; the kernel and no-gather path rank f32.
        return keep(f"choice_{str(choice.dtype).removeprefix('torch.')}")
    if use_no_gather:
        _log_vision_site(True, "no_gather_argmax", int(choice.shape[0]))
        weights, indices = _large_batch_pick_bit_exact(scores, choice, topk_routed)
    else:
        # The kernel needs finite choices (a NaN matches no maximum, a -inf one ties
        # the picked mask): non-finite entries rank as the lowest finite value, so every
        # row still gets distinct valid ids (padded rows are masked later). Identity on
        # finite rows; fuses into the kernel's input.
        floor = torch.finfo(torch.float32).min
        choice = torch.nan_to_num(choice, nan=floor, posinf=-floor, neginf=floor)
        if _CHOICE_OP:
            # The kernel ranks the choice and returns the scores at the picked ids:
            # what scores.gather(-1, ids) gives, bit for bit.
            _log_vision_site(True, "kernel_choice", int(choice.shape[0]))
            weights, ids = _CHOICE_OP[0](scores.contiguous(), choice, topk_routed)
            indices = ids.long()
        else:
            _log_vision_site(True, "kernel", int(choice.shape[0]))
            zero = torch.zeros(choice.shape[1], dtype=torch.float32, device=choice.device)
            _, ids = _OP[0](choice, zero, topk_routed, False, 0.0, 1.0, True)
            indices = ids.long()
            # From here on, vision_topk's own torch path on the kernel's ids.
            weights = scores.gather(-1, indices)
    routed_sum = weights.sum(-1, keepdim=True, dtype=torch.float32)
    if config.num_shared_topk_slots:
        shared_ids = logits.shape[-1] + torch.arange(
            config.num_shared_topk_slots, device=indices.device, dtype=indices.dtype
        )
        indices = torch.cat([indices, shared_ids.expand(indices.shape[0], -1)], dim=-1)
        weights = torch.nn.functional.pad(weights, (0, config.num_shared_topk_slots))
        weights[:, topk_routed:] = routed_sum / config.routed_scaling_factor
    if config.renormalize and config.top_k > 1:
        weights = weights / (routed_sum + _RENORMALIZE_SUM_EPSILON)
    if config.apply_routed_scaling_factor_on_output:
        weights = weights * config.routed_scaling_factor
    weights, indices = weights.float(), indices.int()
    weights, indices = vl_routing._finish_vision_topk(
        moe, logits, weights, indices, non_padded, dispatch
    )
    return StandardTopKOutput(weights, indices, logits)
