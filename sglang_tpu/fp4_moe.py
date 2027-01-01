# SPDX-License-Identifier: Apache-2.0
"""TPU NVFP4 (``modelopt_fp4``) MoE helpers.

Serves block-16/32/64/128/256/512 NVFP4 MoE weights via the packed-FP4 path of
Pallas ``gmm_v2`` and fused-RS kernels. Checkpoint global scales are folded into
the per-block scales. No native fp4 MXU on TPU. Block-512 and block-256 weights
use W4A8; blocks 16/32/64/128 use W4A16. The static ``input_scale`` is unused.
"""

from __future__ import annotations

import contextlib
import functools

import torch

from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang_tpu._logging import get_logger
from sglang_tpu.expert_loading import _wait_for
from sglang_tpu.fp8_moe import (
    _clear_replaced_param,
    _free_replaced_storage,
    _own_storage,
)
from sglang_tpu.fused_rs_sequence_parallel import (
    get_tpu_fused_rs_post_expert_norm_weight,
    has_tpu_fused_rs_post_expert_norm,
    prepare_fused_moe_sequence_parallel_input,
    prepare_tpu_fused_rs_post_expert_norm,
)
from sglang_tpu.moe.activation import pallas_moe_activation
from sglang_tpu.moe.mxfp4_tpu_util import (
    _pad_gate_up_halves_axis1,
    _pad_last_axis,
)
from sglang_tpu.moe.nvfp4_requant import (
    fold_checkpoint_global_scale,
    requant_nvfp4_checkpoint_blocks,
    resolve_nvfp4_requant_block_size,
)
from sglang_tpu.moe.pallas.fused_moe_op import fused_moe_call

logger = get_logger(__name__)

# Block-512 matches the original FP8 activation quantization block. Both stock
# Pallas gmm_v2 and fused-RS additionally support block-256 with W4A8 and blocks
# 16-128 with W4A16. Keep the singular constant as the default/alignment
# contract for compatibility.
TPU_NVFP4_GROUP_SIZE = 512
TPU_NVFP4_SUPPORTED_GROUP_SIZES = (16, 32, 64, 128, 256, TPU_NVFP4_GROUP_SIZE)
PACKING = 2  # two FP4 codes per uint8 byte
# Expert IDs cross the f32 routing psum in fused_rs/fused_moe.py exactly up to 2**24.
_FUSED_RS_MAX_EXPERTS = 1 << 24
# Caps per-chunk f32 dequant transient peak memory during load-time requant (~256 MiB).
_REQUANT_CHUNK_TARGET_BYTES = 256 << 20

# Keep a bounded fallback above the largest configured serving bucket. The 8K
# bucket uses one fused-RS invocation; smaller 1K invocations reload expert
# weights and repeat kernel setup inside the same compiled graph. Calls above
# 8K remain deterministically chunked.
_FUSED_RS_MAX_TOKENS_PER_CALL = 8192


def mark_qblock_layout(layer: torch.nn.Module, block: int) -> None:
    layer.__dict__["_tpu_nvfp4_qblock"] = block


def qblock_layout(layer: torch.nn.Module) -> int:
    """K rows per bf16 scale of experts requantized after load (0: as loaded)."""
    return layer.__dict__.get("_tpu_nvfp4_qblock", 0)


def _transpose_packed_fp4(matrix: torch.Tensor) -> torch.Tensor:
    """Transpose ``(E, M, K/2)`` packed FP4 into ``(E, K, M/2)`` bytes."""
    if matrix.dtype != torch.uint8 or matrix.ndim != 3:
        raise ValueError("packed FP4 matrix must be a rank-3 uint8 tensor")
    if matrix.shape[1] % PACKING:
        raise ValueError("packed FP4 transpose requires an even row dimension")

    even_rows = matrix[:, 0::2, :]
    odd_rows = matrix[:, 1::2, :]
    even_columns = (even_rows & 0x0F) | ((odd_rows & 0x0F) << 4)
    odd_columns = ((even_rows >> 4) & 0x0F) | (odd_rows & 0xF0)
    return (
        torch.stack((even_columns, odd_columns), dim=3)
        .permute(0, 2, 3, 1)
        .reshape(
            matrix.shape[0],
            matrix.shape[2] * PACKING,
            matrix.shape[1] // PACKING,
        )
        .contiguous()
    )


def _materialize_packed_fp4(packed: torch.Tensor) -> torch.Tensor:
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_dtype is None:
        raise RuntimeError(
            "SGLang fused-RS requires TorchTPU native torch.float4_e2m1fn_x2 support"
        )
    output = torch.empty_like(packed, dtype=fp4_dtype)
    output.copy_(packed.view(fp4_dtype))
    return output


# NVFP4 create_weights params the TPU gmm_v2 path doesn't consume after global
# scales are folded into the block scales (input scales and CUDA layouts unused).
_UNUSED_NVFP4_MOE_PARAMS = (
    "w13_weight_scale_2",
    "w2_weight_scale_2",
    "w13_input_scale",
    "w2_input_scale",
    "w13_blockscale_swizzled",
    "w2_blockscale_swizzled",
    "w13_blockscale_mma",
    "w2_blockscale_mma",
    "g1_alphas",
    "g2_alphas",
    "w13_input_scale_quant",
    "w2_input_scale_quant",
)


def _to_gmm_v2_scale_layout(
    scale: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """``(E, OUT, num_blocks_K)`` -> gmm_v2 ``(E, num_blocks_K, 1, OUT)``.

    The stored scale ``dtype`` defaults to fp32. Passing ``torch.float8_e4m3fn``
    (or ``torch.bfloat16``) re-quantizes the scale to a narrower type,
    cutting the per-block scale stream 4x (fp8) / 2x (bf16) — gmm_v2 sizes its
    scale traffic from the tensor's own dtype, so no kernel change is needed
    beyond honoring ``scale.dtype``.

    Materialize the declared rank-4 layout in its own buffer. Adding a size-1
    dimension to a contiguous rank-3 tensor produces a contiguous view, so a
    later ``contiguous()`` call alone cannot guarantee independent storage.
    """
    return _own_storage(scale.to(dtype).unsqueeze(-1).permute(0, 2, 3, 1).contiguous())


def unmet_tpu_nvfp4_fused_rs_requirements(
    layer: torch.nn.Module,
    *,
    group_size: int,
    no_combine: bool,
) -> list[str]:
    """Return the fused-RS contract requirements this layer does not meet."""
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_parallel
    from sglang_tpu.moe.expert_tp import is_fused_moe_rs_expert_tp

    parallel = get_parallel()
    runner_config = layer.moe_runner_config
    requirements = (
        (
            f"group_size in {TPU_NVFP4_SUPPORTED_GROUP_SIZES}",
            group_size in TPU_NVFP4_SUPPORTED_GROUP_SIZES,
        ),
        (
            f"at most {_FUSED_RS_MAX_EXPERTS} experts",
            layer.num_experts <= _FUSED_RS_MAX_EXPERTS,
        ),
        (
            "moe_ep_size == tp_size == world_size > 1, or expert TP "
            "(moe_ep_size == 1, moe_tp_size == tp_size == world_size > 1)",
            parallel.tp_group.world_size == parallel.world_group.world_size
            and (
                layer.moe_ep_size == parallel.tp_group.world_size > 1
                or is_fused_moe_rs_expert_tp(
                    layer.moe_ep_size,
                    getattr(parallel, "moe_tp_size", 1),
                    parallel.tp_group.world_size,
                )
            ),
        ),
        ("layer allows backend reduction", layer.allow_backend_reduction),
        (
            "attn_dp_size == 1 (or a layer that gathers the DP groups' rows itself)",
            parallel.attn_dp_size == 1 or getattr(layer, "_dp_attention_ep", False),
        ),
        ("gated MoE", runner_config.is_gated),
        (
            "silu or clamped SwiGLU activation",
            # The fused GMM also implements canonical clamped SwiGLU
            # (swigluoai, as in GPT-OSS) and SiTU, so such layers can use fused-RS.
            runner_config.activation
            in ("silu", "silu_and_mul_clamp", "swigluoai", "situ"),
        ),
        (
            "router weight not applied on input",
            not runner_config.apply_router_weight_on_input,
        ),
        # Same contract as the shared FP8 fused-RS path: the standard path is
        # already combined, while a model that declares a compatible
        # post-expert norm asks for per-expert output so the norm can run
        # before the weighted combination.
        (
            "no_combine matches the model's post-expert-norm contract",
            no_combine == has_tpu_fused_rs_post_expert_norm(layer),
        ),
        ("no fused shared experts", not layer.num_fused_shared_experts),
        ("standard token dispatcher", get_moe_a2a_backend().is_none()),
        (
            "dp attention disabled",
            not parallel.attn_dp_enabled or getattr(layer, "_dp_attention_ep", False),
        ),
        (
            "fused MoE sum all-reduce disabled",
            not get_exec().moe.enable_fused_moe_sum_all_reduce,
        ),
    )
    return [name for name, met in requirements if not met]


def can_use_tpu_nvfp4_fused_rs(
    layer: torch.nn.Module,
    *,
    group_size: int,
    no_combine: bool,
) -> bool:
    """Return whether fused-RS can honor this layer's MoE contract."""
    return not unmet_tpu_nvfp4_fused_rs_requirements(
        layer, group_size=group_size, no_combine=no_combine
    )


def _requant_chunk_for_layout(
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor | None,
    *,
    target_block: int,
    scale_dtype: torch.dtype,
    use_fused_rs: bool,
    pad_gate_up: tuple[int, int] | None = None,
    pad_k: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pad_k is not None:
        pad_k_packed, pad_k_blocks = pad_k
        packed = _pad_last_axis(packed, pad_k_packed)
        scale = _pad_last_axis(scale.float(), pad_k_blocks)
    c, sb = requant_nvfp4_checkpoint_blocks(
        packed,
        scale,
        target_block,
        scale_dtype=scale_dtype,
        global_scale=global_scale,
    )
    if pad_gate_up is not None:
        intermediate, pad_n = pad_gate_up
        c = _pad_gate_up_halves_axis1(c, intermediate, pad_n)
        if sb.dtype == torch.float8_e4m3fn:
            sb = _pad_gate_up_halves_axis1(
                sb.view(torch.uint8), intermediate, pad_n
            ).view(torch.float8_e4m3fn)
        else:
            sb = _pad_gate_up_halves_axis1(sb, intermediate, pad_n)
    if use_fused_rs:
        return _transpose_packed_fp4(c), sb.permute(0, 2, 1).contiguous()
    return (
        c.permute(0, 2, 1).contiguous(),
        sb.unsqueeze(-1).permute(0, 2, 3, 1).contiguous(),
    )


@functools.cache
def _compiled_requant_chunk():
    return torch.compile(
        _requant_chunk_for_layout,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )


@functools.cache
def _log_requant_once(
    src_group: int, dst_group: int, scale_dtype: torch.dtype, use_fused_rs: bool
) -> None:
    logger.info(
        "NVFP4 MoE requantizing block-%d -> block-%d (%s scales, %s)",
        src_group,
        dst_group,
        scale_dtype,
        "fused_rs" if use_fused_rs else "gmm_v2",
    )


def _requant_and_prepare_projection(
    layer: torch.nn.Module,
    *,
    weight_name: str,
    scale_name: str,
    global_scale_name: str,
    target_block: int,
    scale_dtype: torch.dtype,
    use_fused_rs: bool,
    pad_gate_up: tuple[int, int] | None = None,
    pad_k: tuple[int, int] | None = None,
) -> None:
    weight_param = getattr(layer, weight_name)
    scale_param = getattr(layer, scale_name)
    w_src = weight_param.data
    s_src = scale_param.data
    gs_param = getattr(layer, global_scale_name, None)
    gs_src = gs_param.data if gs_param is not None else None

    num_experts, out_dim, half_k = w_src.shape
    k_padded = half_k * PACKING + (pad_k[0] * PACKING if pad_k else 0)
    per_expert_f32_bytes = max(1, out_dim * k_padded * 4)
    chunk = max(
        1, min(num_experts, _REQUANT_CHUNK_TARGET_BYTES // per_expert_f32_bytes)
    )

    on_tpu = w_src.device.type == "tpu"
    requant_fn = _compiled_requant_chunk() if on_tpu else _requant_chunk_for_layout
    # Raised from Dynamo's default 8 to cache W13, W2, and tail-chunk variants.
    compile_ctx = (
        torch._dynamo.config.patch(recompile_limit=64)
        if on_tpu
        else contextlib.nullcontext()
    )

    codes: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    with compile_ctx:
        for e0 in range(0, num_experts, chunk):
            e1 = min(e0 + chunk, num_experts)
            w_c = w_src[e0:e1]
            s_c = s_src[e0:e1]
            gs_c = gs_src[e0:e1] if gs_src is not None else None
            if on_tpu:
                # Clone slices so storage_offset == 0 avoids per-chunk recompilation.
                w_c = w_c.clone()
                s_c = s_c.clone()
                if gs_c is not None:
                    gs_c = gs_c.clone()
            c_c, sb_c = requant_fn(
                w_c,
                s_c,
                gs_c,
                target_block=target_block,
                scale_dtype=scale_dtype,
                use_fused_rs=use_fused_rs,
                pad_gate_up=pad_gate_up,
                pad_k=pad_k,
            )
            del w_c, s_c, gs_c
            _wait_for(c_c, sb_c)
            codes.append(c_c)
            scales.append(sb_c)

    empty_w = torch.empty(0, dtype=w_src.dtype, device=w_src.device)
    empty_s = torch.empty(0, dtype=s_src.dtype, device=s_src.device)
    weight_param.data = empty_w
    scale_param.data = empty_s
    _free_replaced_storage(w_src, empty_w)
    _free_replaced_storage(s_src, empty_s)
    del w_src, s_src

    w_cat = torch.cat(codes, dim=0) if len(codes) > 1 else codes[0]
    codes.clear()
    w_out = _materialize_packed_fp4(w_cat) if use_fused_rs else w_cat
    del w_cat

    if len(scales) > 1:
        if scale_dtype == torch.float8_e4m3fn:
            s_cat = torch.cat([s.view(torch.uint8) for s in scales], dim=0).view(
                scale_dtype
            )
        else:
            s_cat = torch.cat(scales, dim=0)
    else:
        s_cat = scales[0]
    scales.clear()
    s_out = _own_storage(s_cat)
    del s_cat
    _wait_for(w_out, s_out)
    copy_or_rebind_param(layer, weight_name, w_out)
    copy_or_rebind_param(layer, scale_name, s_out)
    del w_out, s_out


def _prepare_unrequantized_nvfp4_moe_weights(
    layer: torch.nn.Module,
    *,
    group_size: int,
    intermediate: int,
    pad_n: int,
    scale_dtype: torch.dtype,
    use_fused_rs: bool,
) -> None:
    # W13: fold global scale, pad gate/up halves, and rebind before touching W2
    # so single-device PP stages do not hold both layers' temporaries at once.
    w13 = layer.w13_weight.data  # (E, 2I, H/2) uint8
    w13_global_scale = getattr(layer, "w13_weight_scale_2", None)
    w13_s = fold_checkpoint_global_scale(
        layer.w13_weight_scale.data,
        w13_global_scale.data if w13_global_scale is not None else None,
    )
    w13_w = _pad_gate_up_halves_axis1(w13, intermediate, pad_n)
    w13_s = _pad_gate_up_halves_axis1(w13_s, intermediate, pad_n)
    del w13
    if use_fused_rs:
        w13_w = _materialize_packed_fp4(_transpose_packed_fp4(w13_w))
        # Fused-RS reads [E, K_blocks, N]. The unit dim of the gmm_v2 layout is
        # stored major-most on TPU while the kernel needs it tiled, so XLA would
        # relayout both scale tensors before every call. Transpose directly: a
        # clone of a squeezed view is rebuilt from its base on every compiled
        # call (torch-tpu 0.2).
        w13_scale = _own_storage(w13_s.to(scale_dtype).permute(0, 2, 1).contiguous())
    else:
        w13_w = w13_w.permute(0, 2, 1).contiguous()
        w13_scale = _to_gmm_v2_scale_layout(w13_s, scale_dtype)  # (E, H/G, 1, 2*I_pad)
    del w13_s
    _wait_for(w13_w, w13_scale)
    old_w13 = layer.w13_weight.data
    old_w13_scale = layer.w13_weight_scale.data
    copy_or_rebind_param(layer, "w13_weight", w13_w)
    copy_or_rebind_param(layer, "w13_weight_scale", w13_scale)
    _free_replaced_storage(old_w13, layer.w13_weight.data)
    _free_replaced_storage(old_w13_scale, layer.w13_weight_scale.data)
    del old_w13, old_w13_scale, w13_w, w13_scale

    # W2: pad packed-K and scale blocks to match, then transpose so N = hidden.
    w2 = layer.w2_weight.data  # (E, H, I/2) uint8
    w2_global_scale = getattr(layer, "w2_weight_scale_2", None)
    w2_s = fold_checkpoint_global_scale(
        layer.w2_weight_scale.data,
        w2_global_scale.data if w2_global_scale is not None else None,
    )
    pad_k_packed = pad_n // PACKING
    pad_k_blocks = pad_n // group_size
    w2_w = _pad_last_axis(w2, pad_k_packed)
    w2_s = _pad_last_axis(w2_s, pad_k_blocks)  # (E, H, I_pad/G)
    del w2
    if use_fused_rs:
        w2_w = _materialize_packed_fp4(_transpose_packed_fp4(w2_w))
        w2_scale = _own_storage(w2_s.to(scale_dtype).permute(0, 2, 1).contiguous())
    else:
        w2_w = w2_w.permute(0, 2, 1).contiguous()
        w2_scale = _to_gmm_v2_scale_layout(w2_s, scale_dtype)  # (E, I_pad/G, 1, H)
    del w2_s
    _wait_for(w2_w, w2_scale)
    old_w2 = layer.w2_weight.data
    old_w2_scale = layer.w2_weight_scale.data
    copy_or_rebind_param(layer, "w2_weight", w2_w)
    copy_or_rebind_param(layer, "w2_weight_scale", w2_scale)
    _free_replaced_storage(old_w2, layer.w2_weight.data)
    _free_replaced_storage(old_w2_scale, layer.w2_weight_scale.data)
    del old_w2, old_w2_scale, w2_w, w2_scale


def prepare_tpu_nvfp4_moe_weights(
    layer: torch.nn.Module,
    *,
    group_size: int = TPU_NVFP4_GROUP_SIZE,
    align_to: int = TPU_NVFP4_GROUP_SIZE,
    scale_dtype: torch.dtype = torch.float32,
    use_fused_rs: bool = False,
    auto_requant: bool = False,
) -> None:
    """Format NVFP4 MoE weights/scales for the TPU gmm_v2 backend.

    Keeps weights packed (uint8), stores the checkpoint's effective per-block
    scale as ``scale_dtype``, transposes to gmm_v2 layout, and pads the
    intermediate to ``align_to``.

    ``group_size`` is the checkpoint scale granularity along the contracting dim.
    TPU serving folds any checkpoint global scale into each per-block scale.
    When ``auto_requant`` selects a wider W4A8 block (512 or 256), weights and
    scales are requantized in expert chunks before layout conversion.

    Layout in (checkpoint, ``G_in = group_size``) -> out (gmm_v2, ``G_out = effective_group_size``):
      * ``w13_weight``       (E, 2I, H/2) u8     -> (E, H/2, 2*I_pad) u8
      * ``w13_weight_scale`` (E, 2I, H/G_in) f8  -> (E, H/G_out, 1, 2*I_pad) scale_dtype
      * ``w2_weight``        (E, H, I/2) u8      -> (E, I_pad/2, H) u8
      * ``w2_weight_scale``  (E, H, I/G_in) f8   -> (E, I_pad/G_out, 1, H) scale_dtype

    The fused-RS kernel takes the scales without the unit dim, (E, K/G_out, N).
    """
    if group_size not in TPU_NVFP4_SUPPORTED_GROUP_SIZES:
        raise NotImplementedError(
            "TPU NVFP4 MoE requires group_size in "
            f"{TPU_NVFP4_SUPPORTED_GROUP_SIZES}, "
            f"got {group_size}."
        )

    if not layer.moe_runner_config.is_gated:
        # GMM1 always splits its output in half for the gated SwiGLU, so a
        # non-gated expert would be mis-activated. Reject rather than miscompute.
        raise NotImplementedError("TPU NVFP4 MoE only supports gated (SwiGLU) experts.")

    _E, two_I, hidden_packed = layer.w13_weight.shape
    intermediate = two_I // 2
    hidden = hidden_packed * PACKING

    # Pad intermediate to align_to; pad_n must stay a multiple of group_size and
    # PACKING to keep scale blocks and packed bytes whole (enforced below).
    pad_n = (align_to - intermediate % align_to) % align_to
    if pad_n % group_size != 0 or pad_n % PACKING != 0:
        raise ValueError(
            f"align_to={align_to} incompatible with group_size={group_size}: "
            f"pad_n={pad_n} must be a multiple of both {group_size} and {PACKING}."
        )

    effective_group_size = resolve_nvfp4_requant_block_size(
        hidden_size=hidden,
        intermediate_size=intermediate + pad_n,
        source_group_size=group_size,
        auto_requant=auto_requant,
    )

    if use_fused_rs:
        from sglang_tpu.moe.pallas.fused_moe_rs_op import (
            prepare_fused_moe_rs,
        )

        prepare_tpu_fused_rs_post_expert_norm(layer)
        prepare_fused_moe_rs(layer)
    else:
        from sglang_tpu.envs import envs as tpu_envs

        if tpu_envs.SGLANG_TPU_NVFP4_MOE_FP32_SCALES.get():
            scale_dtype = torch.float32

    if effective_group_size != group_size:
        _log_requant_once(group_size, effective_group_size, scale_dtype, use_fused_rs)
        _requant_and_prepare_projection(
            layer,
            weight_name="w13_weight",
            scale_name="w13_weight_scale",
            global_scale_name="w13_weight_scale_2",
            target_block=effective_group_size,
            scale_dtype=scale_dtype,
            use_fused_rs=use_fused_rs,
            pad_gate_up=(intermediate, pad_n) if pad_n else None,
        )
        _requant_and_prepare_projection(
            layer,
            weight_name="w2_weight",
            scale_name="w2_weight_scale",
            global_scale_name="w2_weight_scale_2",
            target_block=effective_group_size,
            scale_dtype=scale_dtype,
            use_fused_rs=use_fused_rs,
            pad_k=(pad_n // PACKING, pad_n // group_size) if pad_n else None,
        )
    else:
        _prepare_unrequantized_nvfp4_moe_weights(
            layer,
            group_size=group_size,
            intermediate=intermediate,
            pad_n=pad_n,
            scale_dtype=scale_dtype,
            use_fused_rs=use_fused_rs,
        )

    for name in _UNUSED_NVFP4_MOE_PARAMS:
        _clear_replaced_param(layer, name)


def apply_tpu_nvfp4_moe(
    *,
    layer: torch.nn.Module,
    dispatch_output,
    activation: str,
    apply_router_weight_on_input: bool,
    no_combine: bool = False,
    use_fused_rs: bool = False,
    swiglu_limit: float | None = None,
):
    """Run TPU NVFP4 MoE through the Pallas grouped-GEMM backend.

    With ``no_combine=True`` returns raw per-slot outputs ``[num_tokens, topk,
    hidden]`` (non-local EP slots zeroed) for a caller doing its own post-expert
    norm + combine.
    """
    if apply_router_weight_on_input:
        raise NotImplementedError(
            "apply_router_weight_on_input is not supported on TPU yet."
        )

    if swiglu_limit is not None:
        if activation != "silu":
            raise ValueError("TPU clamped MoE requires silu activation")
        activation = f"silu_and_mul_clamp:{float(swiglu_limit)}"
    activation = pallas_moe_activation(activation, layer)

    qblock = qblock_layout(layer)
    if qblock and not use_fused_rs:
        raise RuntimeError(
            f"NVFP4 experts requantized to block {qblock} run only on the fused-RS MoE"
        )

    if use_fused_rs:
        from sglang_tpu.moe.pallas.fused_moe_rs_op import (
            fused_moe_rs_gather,
        )

        prepared_input = prepare_fused_moe_sequence_parallel_input(
            layer, dispatch_output
        )
        dispatch_output = prepared_input.dispatch_output
        keep_output_shard = prepared_input.plan.keep_output_shard
        hidden_states = dispatch_output.hidden_states
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        topk_weights = topk_weights.to(hidden_states.dtype)
        topk_ids = topk_ids.to(torch.int32)
        valid = topk_ids >= 0
        topk_ids = torch.where(valid, topk_ids, torch.zeros_like(topk_ids))
        topk_weights = topk_weights * valid.to(topk_weights.dtype)

        post_expert_norm_weight = get_tpu_fused_rs_post_expert_norm_weight(layer)
        has_post_expert_norm = post_expert_norm_weight is not None
        if post_expert_norm_weight is None:
            post_expert_norm_weight = hidden_states.new_zeros((1,))

        expert_tp = layer.__dict__.get("_tpu_fused_rs_expert_tp", False)
        # Expert TP runs with moe_ep_size == 1 and shards over the MoE TP ranks.
        tp_world_size = layer.moe_tp_size if expert_tp else layer.moe_ep_size
        if keep_output_shard:
            expected_global_rows = prepared_input.output_token_count * tp_world_size
            if hidden_states.shape[0] != expected_global_rows:
                raise RuntimeError(
                    "TPU fused-RS sequence-parallel input has an unexpected "
                    f"token count: got {hidden_states.shape[0]}, expected "
                    f"{expected_global_rows}"
                )
            partition_count = tp_world_size
            rows_per_partition = prepared_input.output_token_count
        else:
            partition_count = 1
            rows_per_partition = hidden_states.shape[0]

        rows_per_call = _FUSED_RS_MAX_TOKENS_PER_CALL // partition_count
        if rows_per_call == 0:
            raise RuntimeError(
                "TPU fused-RS world size exceeds the NVFP4 token limit: "
                f"TP={tp_world_size}, limit={_FUSED_RS_MAX_TOKENS_PER_CALL}"
            )

        hidden_by_partition = hidden_states.reshape(
            partition_count, rows_per_partition, hidden_states.shape[-1]
        )
        weights_by_partition = topk_weights.reshape(
            partition_count, rows_per_partition, topk_weights.shape[-1]
        )
        ids_by_partition = topk_ids.reshape(
            partition_count, rows_per_partition, topk_ids.shape[-1]
        )

        # Stacked expert slabs of the Muse megakernel (SGLANG_TPU_MUSE_MK_EXPERT_GROUP).
        buffers = layer._buffers
        stacked = "_stacked_w13_weight" in buffers
        w1 = buffers["_stacked_w13_weight"] if stacked else layer.w13_weight
        w2 = buffers["_stacked_w2_weight"] if stacked else layer.w2_weight
        w1_scale = (
            buffers["_stacked_w13_weight_scale"] if stacked else layer.w13_weight_scale
        )
        w2_scale = (
            buffers["_stacked_w2_weight_scale"] if stacked else layer.w2_weight_scale
        )
        outputs = []
        for token_start in range(0, rows_per_partition, rows_per_call):
            token_end = min(token_start + rows_per_call, rows_per_partition)
            output_rows = token_end - token_start
            chunk_hidden = hidden_by_partition[:, token_start:token_end].flatten(0, 1)
            chunk_weights = weights_by_partition[:, token_start:token_end].flatten(0, 1)
            chunk_ids = ids_by_partition[:, token_start:token_end].flatten(0, 1)

            output = fused_moe_rs_gather(
                hidden_states=chunk_hidden,
                w1=w1,
                w2=w2,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                topk_weights=chunk_weights,
                topk_ids=chunk_ids,
                post_expert_norm_weight=post_expert_norm_weight,
                group_offset=layer._tpu_fused_rs_group_offset,
                topk=int(topk_ids.shape[-1]),
                activation=activation,
                has_post_expert_norm=has_post_expert_norm,
                # Blocks 16-128 use W4A16; block-256/512 already quantize the
                # GMM activation. A direct FP8 write would add another loss.
                fp8_direct_write=False,
                world_size=tp_world_size,
                keep_token_shard=keep_output_shard,
                expert_tp=expert_tp,
                oneshot_rank=getattr(layer, "_tpu_oneshot_rank", None),
                fp4_w4a16=bool(qblock),
            )
            outputs.append(output[:output_rows])
        return StandardCombineInput(hidden_states=torch.cat(outputs, dim=0))

    x = dispatch_output.hidden_states
    topk_weights, topk_ids, _ = dispatch_output.topk_output
    topk_weights = topk_weights.to(x.dtype)
    # Padded rows carry expert id -1, which the kernel drops.
    topk_ids = topk_ids.to(torch.int32)

    from sglang.srt.runtime_context import get_parallel

    # Pass global expert ids and this rank's local window (matching the FP8 and
    # W4A16 paths) so fused_moe_call enables local-only EP counting routing and
    # ragged SparseCore combine while _resolve_expert_group_offset lifts the
    # traced EP rank automatically.
    global_num_experts = 0
    expert_group_offset = 0
    parallel = get_parallel()
    ep_size = parallel.moe_ep_size
    if ep_size > 1:
        global_num_experts = layer.num_local_experts * ep_size
        expert_group_offset = parallel.moe_ep_rank * layer.num_local_experts

    output = fused_moe_call(
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        topk=int(topk_ids.shape[-1]),
        activation=activation,
        w1_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        no_combine=no_combine,
        global_num_experts=global_num_experts,
        expert_group_offset=expert_group_offset,
    )
    if no_combine and ep_size > 1:
        # The EP kernel masks by ownership only; keep zero-weight slots zero
        # for callers doing per-expert normalization with original weights.
        output = torch.where(topk_weights.unsqueeze(-1) != 0, output, 0)
    return StandardCombineInput(hidden_states=output)
