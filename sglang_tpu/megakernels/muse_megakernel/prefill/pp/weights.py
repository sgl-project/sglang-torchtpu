# SPDX-License-Identifier: Apache-2.0
"""One PP prefill stage's weights in the stage program's layouts, converted once at load.

Dense: fp8 e4m3 K-major copies with per-output-channel scales (as MuseMegakernel.from_model),
wqkvg columns q | gate | k | v. Experts from the stock gmm_v2 layout, rebound in place on the
FusedMoE params (the native MoE can no longer run these layers):
  fp4 w13 int32 [E, H_e/8, 2I] ([gate | up] columns), s13 bf16 [E, H_e/256, 2I],
      w2 int32 [E, I/8, H_e], s2 bf16 [E, I/256, H_e]; K row 8r + p at bits 4p of word r,
      block-16 NVFP4 requantized to one bf16 amax / 6 scale per 256 K rows;
  fp8 w13 int32 [E, H_e/4, 2I], s13 bf16 [E, 2, 1, 2I], w2 int32 [E, I/4, H_e],
      s2 bf16 [E, 2, 1, H_e]; K row 4r + b at byte b of word r, channel scales twice.
The words are the stock u8 / e4m3 [E, K, N] arrays bitcast along K, as gmm_v2 does in-kernel.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TypeVar

import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang_tpu.expert_loading import _wait_for
from sglang_tpu.fp4_moe import qblock_layout
from sglang_tpu.fp8_moe import _free_replaced_storage, _own_storage
from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    LANE,
    NEG,
    SMALL,
    SMALL_ROWS,
)
from sglang_tpu.megakernels.muse_megakernel.ops import _fp8_channelwise, _k_major
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.kernels import (
    EXPERT_HIDDEN,
    HEAD_DIM,
    HIDDEN,
    INTER,
    KV_HEADS,
    KVD,
    N_EXPERTS,
    POST_EPS,
    Q_HEADS,
    QBLOCK,
    QD,
    QKVG,
    RMS_EPS,
    ROUTER_EPS,
    ROUTER_MULT,
    SCALE_Q,
    TOP_K,
    WINDOW,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.op import PPStageWeights
from sglang_tpu.models.muse_spark import (
    MuseSparkDecoderLayer,
    MuseSparkForConditionalGeneration,
)
from sglang_tpu.moe.nvfp4_requant import _e2m1_values, _quantize_e2m1_blocks

# Checkpoint block-16, or already requantized to block-256 by the load-time auto requant.
_FP4_GROUPS = (16, QBLOCK)
# Whole experts per compiled requant call: w13's f32 dequant is 128 MiB per expert.
_REQUANT_CHUNK = 4
_PACK_CHUNK = 16
_PP_LAYOUT_KEY = "_tpu_muse_pp_stage_layout"
_Fn = TypeVar("_Fn", bound=Callable[..., object])


# ===== Pure conversions (any device) =====


def fp4_bytes_to_words(packed: torch.Tensor) -> torch.Tensor:
    """Stock u8 [e, K/2, N] (low nibble = even K row) -> int32 [e, K/8, N], rows 4r..4r+3 as
    the little-endian bytes of word r."""
    e, half_k, n = packed.shape
    b = packed.to(torch.int32).reshape(e, half_k // 4, 4, n)
    return b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16) | (b[:, :, 3] << 24)


def fp8_bytes_to_words(codes: torch.Tensor) -> torch.Tensor:
    """e4m3 bytes as u8 [e, K, N] -> int32 [e, K/4, N], K row 4r + b at byte b of word r."""
    return fp4_bytes_to_words(codes)


def _codes_to_words(codes: torch.Tensor) -> torch.Tensor:
    """e2m1 codes [e, K, N] (0..15) -> int32 [e, K/8, N], K row 8r + p at bits 4p of word r."""
    e, k, n = codes.shape
    c = codes.to(torch.int32).reshape(e, k // 8, 8, n)
    out = c[:, :, 0]
    for p in range(1, 8):
        out = out | (c[:, :, p] << (4 * p))
    return out


def requant_stock_fp4(
    packed: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stock u8 [e, K/2, N] + scales [e, K/G, N] -> int32 words [e, K/8, N] re-rounded to one
    bf16 scale (amax / 6) per 256 K rows, and those scales [e, K/256, N]; the math of
    requant_nvfp4_blocks."""
    e, half_k, n = packed.shape
    k = 2 * half_k
    codes = torch.stack((packed & 0xF, packed >> 4), dim=2).reshape(e, k, n)
    w = _e2m1_values(codes) * scale.float().repeat_interleave(
        k // scale.shape[1], dim=1
    )
    out_codes, sb = _quantize_e2m1_blocks(
        w.reshape(e, k // QBLOCK, QBLOCK, n), block_dim=2, scale_dtype=torch.bfloat16
    )
    return _codes_to_words(out_codes.reshape(e, k, n)), sb


def qkvg_k_major(
    qkv_weight: torch.Tensor, gate_weight: torch.Tensor, kv_dim: int
) -> torch.Tensor:
    """qkv_proj [q | k | v, H] and gate_proj [q, H] -> K-major [H, q | gate | k | v]."""
    q_dim = qkv_weight.shape[0] - 2 * kv_dim
    q, kv = qkv_weight.detach().split([q_dim, 2 * kv_dim], dim=0)
    return _k_major(torch.cat([q, gate_weight.detach(), kv], dim=0))


def rope_table(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """cos / sin [P, 32] -> f32 [P, 128]: cos | sin | zeros."""
    return torch.cat(
        [cos, sin, torch.zeros_like(cos), torch.zeros_like(sin)], dim=1
    ).float()


def fp8_channel_scales(scale: torch.Tensor) -> torch.Tensor:
    """gmm_v2 (E, 1, 1, N) or fused-RS (E, 1 | 2, N) channel scales -> bf16 (E, 2, 1, N)."""
    if scale.dim() == 4 and scale.shape[1:3] == (1, 1):
        row = scale[:, 0, 0]
    elif scale.dim() == 3 and scale.shape[1] in (1, 2):
        row = scale[:, 0]
    else:
        raise NotImplementedError(
            f"fp8 expert channel scales {tuple(scale.shape)}: expected (E, 1, 1, N)"
        )
    s = row.to(torch.bfloat16)[:, None, None, :].expand(-1, 2, 1, -1).contiguous()
    return _own_storage(s)


# ===== Expert conversion =====


def _maybe_compiled(fn: _Fn, compiled: _Fn, t: torch.Tensor) -> _Fn:
    # Eager, the per-chunk ops add minutes to startup on TPU (as common/expert_requant.py).
    return compiled if t.device.type == "tpu" else fn


@functools.cache
def _compiled_requant() -> Callable[
    [torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
]:
    return torch.compile(requant_stock_fp4, fullgraph=True, dynamic=False)  # type: ignore[return-value]


@functools.cache
def _compiled_pack() -> Callable[[torch.Tensor], torch.Tensor]:
    return torch.compile(fp4_bytes_to_words, fullgraph=True, dynamic=False)  # type: ignore[return-value]


def fp4_stock_chunks(
    packed: torch.Tensor, scale: torch.Tensor, chunk: int = _REQUANT_CHUNK
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """One stock fp4 projection (u8 [E, K/2, N], scales [E, K/G, 1, N]) -> per-expert-chunk
    int32 words and bf16 block-256 scales [e, K/256, N]."""
    k = 2 * packed.shape[1]
    group = k // scale.shape[1]
    if group not in _FP4_GROUPS or scale.shape[2] != 1:
        raise NotImplementedError(
            f"fp4 expert scales {tuple(scale.shape)} for K={k}: groups {_FP4_GROUPS}"
        )
    words: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    if group == QBLOCK:
        pack = _maybe_compiled(fp4_bytes_to_words, _compiled_pack(), packed)
        for e0 in range(0, packed.shape[0], _PACK_CHUNK):
            words.append(pack(packed[e0 : e0 + _PACK_CHUNK].clone()))
            scales.append(
                scale[e0 : e0 + _PACK_CHUNK, :, 0].to(torch.bfloat16, copy=True)
            )
            _wait_for(words[-1], scales[-1])
        return words, scales
    requant = _maybe_compiled(requant_stock_fp4, _compiled_requant(), packed)
    for e0 in range(0, packed.shape[0], chunk):
        # clones: a slice's storage offset is a guard, recompiling per chunk
        w, s = requant(
            packed[e0 : e0 + chunk].clone(), scale[e0 : e0 + chunk, :, 0].clone()
        )
        _wait_for(w, s)
        words.append(w)
        scales.append(s)
    return words, scales


def fp8_stock_chunks(codes: torch.Tensor) -> list[torch.Tensor]:
    """One fp8 projection e4m3 [E, K, N] -> per-expert-chunk int32 words [e, K/4, N]."""
    u = codes.view(torch.uint8)
    pack = _maybe_compiled(fp8_bytes_to_words, _compiled_pack(), u)
    words: list[torch.Tensor] = []
    for e0 in range(0, u.shape[0], _PACK_CHUNK):
        words.append(pack(u[e0 : e0 + _PACK_CHUNK].clone()))
        _wait_for(words[-1])
    return words


def _cat(chunks: list[torch.Tensor]) -> torch.Tensor:
    out = torch.cat(chunks) if len(chunks) > 1 else chunks[0]
    chunks.clear()
    _wait_for(out)
    return out


def _rebind(param: torch.nn.Parameter, chunks: list[torch.Tensor]) -> torch.Tensor:
    # Old storage freed before the cat: one stock and one converted copy at most.
    old = param.data
    param.data = torch.empty(0, dtype=old.dtype, device=old.device)
    _free_replaced_storage(old, param.data)
    del old
    param.data = _cat(chunks)
    return param.data


def _convert_projection(
    experts: FusedMoE, w_name: str, s_name: str, kind: str
) -> tuple[torch.Tensor, torch.Tensor]:
    w_param = experts.get_parameter(w_name)
    s_param = experts.get_parameter(s_name)
    if kind == "fp4":
        words, scales = fp4_stock_chunks(w_param.data, s_param.data)
    else:
        words = fp8_stock_chunks(w_param.data)
        scales = [fp8_channel_scales(s_param.data)]
    return _rebind(w_param, words), _rebind(s_param, scales)


def _check_experts(experts: FusedMoE, kind: str) -> None:
    if experts.__dict__.get(_PP_LAYOUT_KEY, False) or qblock_layout(experts):
        raise NotImplementedError("experts already converted from the stock layout")
    w13, w2 = experts.get_parameter("w13_weight"), experts.get_parameter("w2_weight")
    s13 = experts.get_parameter("w13_weight_scale")
    s2 = experts.get_parameter("w2_weight_scale")
    pack = 2 if kind == "fp4" else 1
    want_dtype = torch.uint8 if kind == "fp4" else torch.float8_e4m3fn
    shapes = (
        (tuple(w13.shape), (N_EXPERTS, EXPERT_HIDDEN // pack, 2 * INTER)),
        (tuple(w2.shape), (N_EXPERTS, INTER // pack, EXPERT_HIDDEN)),
    )
    if (
        w13.dtype != want_dtype
        or w2.dtype != want_dtype
        or any(a != b for a, b in shapes)
    ):
        raise NotImplementedError(
            f"{kind} experts: expected the stock gmm_v2 layout, got w13 {w13.dtype} "
            f"{tuple(w13.shape)}, w2 {w2.dtype} {tuple(w2.shape)}"
        )
    for s in (s13, s2):
        if not s.dtype.is_floating_point or s.shape[0] != N_EXPERTS:
            raise NotImplementedError(
                f"{kind} expert scales {s.dtype} {tuple(s.shape)}"
            )


def convert_stage_experts(experts: FusedMoE, kind: str) -> list[torch.Tensor]:
    """Rewrite one layer's stock experts in place -> [w13, s13, w2, s2] (the rebound data)."""
    _check_experts(experts, kind)
    # w13 rebound before w2 is touched: one projection's temporaries at a time
    w13, s13 = _convert_projection(experts, "w13_weight", "w13_weight_scale", kind)
    w2, s2 = _convert_projection(experts, "w2_weight", "w2_weight_scale", kind)
    experts.__dict__[_PP_LAYOUT_KEY] = True
    return [w13, s13, w2, s2]


# ===== The stage =====


def _check_geometry(model: MuseSparkForConditionalGeneration) -> None:
    cfg = model.text_config
    got = {
        "hidden": cfg.hidden_size,
        "head_dim": cfg.head_dim,
        "q_heads": cfg.num_attention_heads,
        "kv_heads": cfg.num_key_value_heads,
        "experts": cfg.num_local_experts,
        "top_k": cfg.num_experts_per_tok,
        "expert_hidden": cfg.moe_hidden_size,
        "intermediate": cfg.moe_intermediate_size,
    }
    want = {
        "hidden": HIDDEN,
        "head_dim": HEAD_DIM,
        "q_heads": Q_HEADS,
        "kv_heads": KV_HEADS,
        "experts": N_EXPERTS,
        "top_k": TOP_K,
        "expert_hidden": EXPERT_HIDDEN,
        "intermediate": INTER,
    }
    if got != want:
        raise NotImplementedError(f"Muse PP stage weights: geometry {got}, need {want}")
    moe = next(
        layer.mlp
        for layer in model.model.layers
        if isinstance(layer, MuseSparkDecoderLayer)
    )
    # constants the stage kernels bake in
    consts = {
        "qk_scale_factor": (cfg.qk_scale_factor, SCALE_Q),
        "output_multiplier": (moe.router_multiplier, ROUTER_MULT),
        "routed_scaling_factor": (moe.route_scale, 1.0),
        "route_eps": (moe.route_eps, ROUTER_EPS),
        "rms_norm_eps": (cfg.rms_norm_eps, RMS_EPS),
        "post_norm_eps": (cfg.post_norm_eps, POST_EPS),
        "sliding_window": (cfg.sliding_window, WINDOW),
    }
    bad = {k: v for k, v in consts.items() if v[0] != v[1]}
    if bad:
        raise NotImplementedError(f"Muse PP stage: config (got, kernel) {bad}")
    glob = {i for i, t in enumerate(cfg.layer_types) if t == "full_attention"}
    rope = {i for i, theta in enumerate(cfg.layer_rope_theta) if theta > 0}
    if rope != set(range(cfg.num_hidden_layers)) - glob:
        raise NotImplementedError("RoPE must be exactly the sliding-window layers")


def _check_layer(layer: MuseSparkDecoderLayer) -> None:
    attn, moe = layer.self_attn, layer.mlp
    # whole heads and whole experts per stage (tp 1, ep 1)
    local = (
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        moe.num_experts,
        moe.top_k,
    )
    if local != (Q_HEADS, KV_HEADS, HEAD_DIM, N_EXPERTS, TOP_K):
        raise NotImplementedError(f"Muse PP stage: sharded layer {local}")
    if layer.post_attention_layernorm.weight is not None:
        raise NotImplementedError("affine post-attention norm")
    shapes = {
        "qkv_proj": (tuple(attn.qkv_proj.weight.shape), (QD + 2 * KVD, HIDDEN)),
        "gate_proj": (tuple(attn.gate_proj.weight.shape), (QD, HIDDEN)),
        "o_proj": (tuple(attn.o_proj.weight.shape), (HIDDEN, QD)),
        "pre_expert_proj": (
            tuple(moe.pre_expert_proj.weight.shape),
            (EXPERT_HIDDEN, HIDDEN),
        ),
        "post_expert_proj": (
            tuple(moe.post_expert_proj.weight.shape),
            (HIDDEN, EXPERT_HIDDEN),
        ),
    }
    bad = {k: v for k, v in shapes.items() if v[0] != v[1]}
    if bad:
        raise NotImplementedError(f"Muse PP stage: dense shapes (got, want) {bad}")


def _smalls(
    layer: MuseSparkDecoderLayer, scales: dict[str, torch.Tensor]
) -> torch.Tensor:
    moe = layer.mlp
    sm = torch.zeros(
        SMALL_ROWS, QKVG, dtype=torch.float32, device=moe.e_score_correction_bias.device
    )
    sm[SMALL["pre_attn_w"], :HIDDEN] = layer.input_layernorm.gain()
    sm[SMALL["attn_alpha"], :HIDDEN] = layer.post_attention_residual_gate.alpha.float()
    sm[SMALL["attn_beta"], :HIDDEN] = layer.post_attention_residual_gate.beta.float()
    sm[SMALL["pre_ffn_w"], :HIDDEN] = layer.pre_feedforward_layernorm.gain()
    sm[SMALL["post_ffn_w"], :HIDDEN] = layer.post_feedforward_layernorm.gain()
    sm[SMALL["ffn_alpha"], :HIDDEN] = layer.post_feedforward_residual_gate.alpha.float()
    sm[SMALL["ffn_beta"], :HIDDEN] = layer.post_feedforward_residual_gate.beta.float()
    sm[SMALL["pre_expert_w"], :EXPERT_HIDDEN] = moe.pre_expert_norm.gain()
    ep = -(-N_EXPERTS // LANE) * LANE
    sm[SMALL["expert_bias"], :ep] = NEG
    sm[SMALL["expert_bias"], :N_EXPERTS] = moe.e_score_correction_bias.float()
    sm[SMALL["post_expert_w"], :EXPERT_HIDDEN] = moe.post_expert_norm.gain()
    for name, scale in scales.items():
        sm[SMALL[name + "_s"], : scale.numel()] = scale
    return sm


def convert_stage_weights(model: MuseSparkForConditionalGeneration) -> PPStageWeights:
    """This stage's layers (start_layer..end_layer) in the stage program's layouts; the
    experts are rewritten in place, one layer at a time."""
    _check_geometry(model)
    decoder = model.model
    rope = decoder.rotary_emb
    if tuple(rope.cos.shape[1:]) != (HEAD_DIM // 2,):
        raise NotImplementedError(f"rope table {tuple(rope.cos.shape)}")
    names = ("smalls", "wqkvg", "wo", "wpool", "wrouter", "wunpool")
    per_layer: dict[str, list[torch.Tensor]] = {n: [] for n in names}
    experts: list[torch.Tensor] = []
    kinds: list[str] = []
    layers = tuple(range(model.start_layer, model.end_layer))
    for idx in layers:
        layer = decoder.layers[idx]
        if not isinstance(layer, MuseSparkDecoderLayer):
            raise NotImplementedError(f"stage layer {idx} is {type(layer).__name__}")
        _check_layer(layer)
        attn, moe = layer.self_attn, layer.mlp
        dense = {
            "wqkvg": qkvg_k_major(attn.qkv_proj.weight, attn.gate_proj.weight, KVD),
            "wo": _k_major(attn.o_proj.weight),
            "wpool": _k_major(moe.pre_expert_proj.weight),
            "wunpool": _k_major(moe.post_expert_proj.weight),
        }
        scales: dict[str, torch.Tensor] = {}
        for name in tuple(dense):
            q, scales[name] = _fp8_channelwise(dense.pop(name))
            per_layer[name].append(q)
        rw = moe.gate.weight.detach()
        rw = rw if rw.shape == (HIDDEN, N_EXPERTS) else rw.t()
        per_layer["wrouter"].append(rw.to(torch.bfloat16).contiguous())
        per_layer["smalls"].append(_smalls(layer, scales))
        experts_mod = moe.experts
        if not isinstance(experts_mod, FusedMoE):
            raise NotImplementedError(
                f"layer {idx} experts {type(experts_mod).__name__}"
            )
        kind = "fp4" if moe.quantized_experts else "fp8"
        experts.extend(convert_stage_experts(experts_mod, kind))
        kinds.append(kind)
    if not layers:
        raise NotImplementedError("Muse PP stage with no layers")
    stacked = {n: torch.stack(ts) for n, ts in per_layer.items()}
    per_layer.clear()
    _wait_for(*stacked.values())
    return PPStageWeights(
        rope=rope_table(rope.cos, rope.sin),
        smalls=stacked["smalls"],
        wqkvg=stacked["wqkvg"],
        wo=stacked["wo"],
        wpool=stacked["wpool"],
        wrouter=stacked["wrouter"],
        wunpool=stacked["wunpool"],
        experts=tuple(experts),
        kinds=tuple(kinds),
        layers=layers,
    )
