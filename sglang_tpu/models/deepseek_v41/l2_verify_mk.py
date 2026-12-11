# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout 2: a verify's plain layers through the segment
megakernel (SGLANG_TPU_DSV41_L2_VERIFY_MK = off | layer | segment).

A plain layer is neither a kv_source nor an index_source layer; the runs of them
between index layers are the segments (l2_mk_program.plain_segments). Index
layers stay unfused. With the flag on, the decoder's
``forward_hc_pre_from_prev`` of a segment's first layer runs the whole segment:

- entry: the incoming state is materialized (residual, pre); the call starts
  with the identity seam (y = 0, post = 0, comb = I);
- calls: one op per segment ("segment") or per layer ("layer"), each one
  program (l2_mk_program: the kernel, then the local writer of the new SWA rows
  into the donated pools); the caller copies the new pools back, as the unfused
  SWA publish does;
- the layers after the first return a stand-in state (no residual, so a reader
  fails loudly); the last one closes the pending (y, post, comb, pre) with the
  serving MoE post (``deepseek_v4_mhc.run_moe_post`` with its next boundary),
  exactly as the unfused layer ends.

Engages only with attention TP 8, attention DP 1, the local EP4 expert loop,
TPU7x and verify rows 6/12/18/24 (boot: ``site=l2_verify_mk used=...``); per
call it also needs a target-verify forward, one gathered main-KV group per
segment, no SWA window plan, and no DSpark capture, Engram, decoder stop or loop
end inside the segment (logged once per segment, rows and reason). Everything
else keeps the original path. Kernel env flags are read through ``envs`` in
sglang_tpu, so compile_cache keys them (F-0086).
"""

import logging
import weakref
from threading import Lock
from typing import NamedTuple, Optional

import msgspec
import torch

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog

logger = logging.getLogger(__name__)

SITE = "l2_verify_mk"
OP_NAME = "sglang_tpu_pallas::dsv41_l2_verify_mk"
_KERNEL = "l2_mk_segment"
_STUB = "stub"

_PLAN: list = []  # [Plan] once the boot gate passed
_MODEL: list = []  # [weakref to the target DeepseekV4Model]
_OP: list = []
_OP_LOCK = Lock()
_PROGRAMS: dict = {}
_STATICS: dict = {}  # layer ids of one call -> SegmentStatic
_SEGMENT_REASON: dict = {}  # segment -> structural reason or None (cached)
# id(stand-in HcState) -> (the stand-in, _Pending). HcState takes no weak
# reference; a new segment drops what an aborted forward left behind.
_STAND_INS: dict = {}
_LOGGED: set = set()


class Plan(msgspec.Struct, frozen=True):
    mode: str
    kernel: str
    writer: str
    segments: tuple
    # Segment filter (first, last) pairs; None = every segment.
    allowed: Optional[frozenset]
    loop_max_rows: int
    topk: int
    moe_tp: int


class _Pending(NamedTuple):
    """The kernel's shifted outputs, carried across the segment's later layers."""

    next_layer: int
    last_layer: int
    y: torch.Tensor
    residual: torch.Tensor  # [T, 4, H]
    post: torch.Tensor
    comb: torch.Tensor
    pre: torch.Tensor


# --------------------------------------------------------------------------- #
# Boot.
# --------------------------------------------------------------------------- #
def mode() -> str:
    return prog.parse_mode(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.get())


def index_layers(config) -> tuple:
    """Layers that publish main KV or select (they stay unfused)."""
    return tuple(
        sorted(set(config.kv_source_layer_ids) | set(config.index_source_layer_ids))
    )


def _kernel_choice() -> Optional[str]:
    if tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB.get():
        return _STUB
    return _KERNEL if prog.kernel_available() else None


def _boot_reason(current_mode: str) -> Optional[str]:
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled
    from sglang_tpu.models.deepseek_v41 import fused_ep_op, local_expert_moe
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    parallel = get_parallel()
    why = prog.boot_reason(
        mode=current_mode,
        attn_tp=parallel.attn_tp_size,
        attn_dp=parallel.attn_dp_size,
        tp=parallel.tp_size,
        pp=parallel.pp_size,
        ep=parallel.moe_ep_size,
        local_expert_moe=local_expert_moe.is_enabled(),
        loop_max_rows=local_expert_moe._loop_max_rows(),
        fused_ep=fused_ep_op.is_dsv41_fused_ep_enabled(),
        tp8_layout=dsv41_tp8_layout_enabled(),
        device_kind=get_pallas_tpu_device_kind(),
    )
    if why is not None:
        return why
    moe_tp = parallel.tp_size // parallel.moe_ep_size
    if parallel.moe_ep_rank != parallel.attn_tp_rank // moe_tp:
        # The kernel's EP rank is its mesh rank // moe-TP (EP groups by parity).
        return f"moe_ep_rank={parallel.moe_ep_rank}@tp_rank={parallel.attn_tp_rank}"
    if _kernel_choice() is None:
        return "no_kernel"
    return None


def build_plan(config, *, current_mode: str) -> Plan:
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    parallel = get_parallel()
    return Plan(
        mode=current_mode,
        kernel=_kernel_choice(),
        writer=prog.parse_writer(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER.get()),
        segments=prog.plain_segments(config.num_hidden_layers, index_layers(config)),
        allowed=prog.parse_segment_filter(
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS.get()
        ),
        loop_max_rows=local_expert_moe._loop_max_rows(),
        topk=int(config.num_experts_per_tok),
        moe_tp=parallel.tp_size // parallel.moe_ep_size,
    )


def prepare(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: the boot gate, the plan, the
    op registration (before any trace) and the boot log line."""
    if target_device.type != "tpu" or type(model).__name__ != "DeepseekV4ForCausalLM":
        return result
    current_mode = mode()
    why = _boot_reason(current_mode)
    if why is not None:
        logger.info(
            "[dsv41] site=%s used=False mode=%s why=%s", SITE, current_mode, why
        )
        return result
    plan = build_plan(model.model.config, current_mode=current_mode)
    from sglang_tpu import twoshot_all_reduce

    twoshot_all_reduce._mesh_rank(prog.WORLD)
    twoshot_all_reduce._ensure_rank_tensors()
    _register_op()
    _PLAN[:] = [plan]
    _MODEL[:] = [weakref.ref(model.model)]
    logger.info(
        "[dsv41] site=%s used=True mode=%s kernel=%s writer=%s segments=%s",
        SITE,
        plan.mode,
        plan.kernel,
        plan.writer,
        ",".join(prog.segment_name(s) for s in plan.segments if _allowed(plan, s)),
    )
    return result


def _allowed(plan: Plan, segment: tuple) -> bool:
    return plan.allowed is None or (segment[0], segment[-1]) in plan.allowed


# --------------------------------------------------------------------------- #
# The forward hook.
# --------------------------------------------------------------------------- #
_ARGS = ("positions", "state", "input_ids", "forward_batch", "input_ids_global")


def forward_layer(original, layer, *args, **kwargs):
    """AROUND NonCudaDecoderMixin.forward_hc_pre_from_prev."""
    bound = dict(zip(_ARGS, args))
    bound.update(kwargs)
    state = bound["state"]
    pending = _take_stand_in(state)
    if pending is not None:
        return _continue(layer, pending)
    if _PLAN:
        out = _try_segment(_PLAN[0], layer, state, bound["forward_batch"])
        if out is not None:
            return out
    return original(layer, *args, **kwargs)


def _segment_of(plan: Plan, layer) -> Optional[tuple]:
    model = _MODEL[0]() if _MODEL else None
    if model is None:
        return None
    # Only the target decoder's own layers (the mixin also runs NextN layers).
    layer_id = layer.layer_id
    if not 0 <= layer_id < len(model.layers) or model.layers[layer_id] is not layer:
        return None
    for segment in plan.segments:
        if segment[0] == layer_id and _allowed(plan, segment):
            return segment
    return None


def _try_segment(plan: Plan, layer, state, forward_batch):
    segment = _segment_of(plan, layer)
    if segment is None:
        return None
    rows = (
        int(state.residual.shape[0]) if isinstance(state.streams, torch.Tensor) else 0
    )
    why = _call_reason(plan, segment, state, forward_batch, rows)
    _log(segment, rows, why)
    if why is not None:
        return None
    return _run(plan, segment, state, forward_batch)


def _log(segment: tuple, rows: int, why: Optional[str]) -> None:
    key = (segment, rows, why)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[dsv41] site=%s segment=%s rows=%d used=%s%s",
            SITE,
            prog.segment_name(segment),
            rows,
            why is None,
            "" if why is None else f" why={why}",
        )


def _call_reason(plan: Plan, segment, state, forward_batch, rows: int):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if not forward_batch.forward_mode.is_target_verify():
        return "not_verify"
    if not isinstance(state.streams, torch.Tensor) or state.pre is None:
        return "state"
    residual = state.residual
    if residual.device.type != "tpu" or residual.dtype != torch.bfloat16:
        return "residual"
    why = prog.rows_reason(rows, plan.loop_max_rows)
    if why is not None:
        return why
    if is_batch_invariant_mode_enabled():
        return "batch_invariant"
    model = _MODEL[0]()
    why = segment_reason(model, segment)
    if why is not None:
        return why
    return _forward_reason(model, segment, forward_batch, rows)


def _forward_reason(model, segment, forward_batch, rows: int) -> Optional[str]:
    """Conditions of this forward (backend metadata, loop bounds, captures)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    first, last = segment[0], segment[-1]
    inner = set(segment[1:])
    if last >= model.end_layer:
        return "loop_end"
    captured = model.dspark_layers_to_capture
    if captured is not None and inner & set(captured):
        return "dspark_capture"
    backend = get_attn_backend()
    if backend.decoder_stop_layer is not None and backend.decoder_stop_layer in inner:
        return "decoder_stop"
    groups = {backend.gather_groups.get(i, (i, i))[0] for i in segment}
    if len(groups) != 1 or min(groups) >= first:
        return f"gather_groups={sorted(groups)}"
    md = backend.get_or_create_metadata(forward_batch)
    if md.swa_window_plan is not None:
        return "swa_window_plan"
    if md.positions.shape[0] != rows:
        return f"metadata_rows={md.positions.shape[0]}"
    if md.gathered_main.get(min(groups)) is None:
        return "no_gathered_main"
    return None


# --------------------------------------------------------------------------- #
# Segment structure and weights (checked once per segment).
# --------------------------------------------------------------------------- #
def segment_reason(model, segment: tuple) -> Optional[str]:
    if segment not in _SEGMENT_REASON:
        _SEGMENT_REASON[segment] = _structural_reason(model, segment)
    return _SEGMENT_REASON[segment]


def _structural_reason(model, segment: tuple) -> Optional[str]:
    layers = [model.layers[i] for i in segment]
    for position, layer in enumerate(layers):
        why = _layer_reason(layer)
        if why is None and position and layer.engram is not None:
            why = "engram"
        if why is not None:
            return f"{why}@{layer.layer_id}"
    kinds = {layer.self_attn.compress_ratio for layer in layers}
    if len(kinds) != 1:
        return f"ratios={sorted(kinds)}"
    constants = {_constants(layer) for layer in layers}
    if len(constants) != 1:
        return "constants"
    tables = {id(_rope_table(layer)) for layer in layers}
    if len(tables) != 1:
        return "rope_tables"
    return None


def _layer_reason(layer) -> Optional[str]:
    from sglang_tpu.models.deepseek_v41 import local_expert_moe, tp8_wo_a

    attn, cfg = layer.self_attn, layer.hc_cfg
    if attn.compress_ratio not in (1, 2):
        return f"ratio={attn.compress_ratio}"
    if attn.compressor is not None or attn.indexer is not None:
        return "index_layer"
    if not cfg.pre_from_prev or (cfg.mult, cfg.hidden) != (prog.MULT, prog.HIDDEN):
        return "mhc"
    if attn.use_mega_attention or not attn.fuse_wqa_wkv:
        return "attention_path"
    if not getattr(attn, tp8_wo_a._ATTR, False):
        return "wo_a_not_fp8"
    if not getattr(layer.mlp.experts, local_expert_moe.READY_ATTR, False):
        return "local_experts"
    if layer.mlp.gate.e_score_correction_bias is None:
        return "router"
    try:
        weights = layer_weights(layer)
    except AttributeError as error:
        return f"missing:{error}"
    return _forms_reason(dict(zip(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES, weights)))


_BF16, _F32 = torch.bfloat16, torch.float32
_FP8, _FP4 = torch.float8_e4m3fn, torch.float4_e2m1fn_x2
# name -> (dtype, rank); None rank: a per-channel scale, [N] or [N, 1].
_FORMS = {
    "attn_mix": (_BF16, 2),
    "attn_scale": (_F32, 1),
    "attn_base": (_F32, 1),
    "attn_norm": (_BF16, 1),
    "qa_w": (_FP8, 2),
    "qa_s": (_F32, None),
    "q_norm": (_BF16, 1),
    "kv_norm": (_BF16, 1),
    "wq_b": (_FP8, 2),
    "wq_b_s": (_F32, None),
    "sink": (_F32, 2),
    "wo_a": (_FP8, 2),
    "wo_a_s": (_F32, None),
    "wo_b": (_FP8, 2),
    "wo_b_s": (_F32, None),
    "ffn_mix": (_BF16, 2),
    "ffn_scale": (_F32, 1),
    "ffn_base": (_F32, 1),
    "ffn_norm": (_BF16, 1),
    "gate_w": (_BF16, 2),
    "gate_bias": (_F32, 1),
    "sh_w13": (_FP8, 2),
    "sh_s13": (_F32, None),
    "sh_w2": (_FP8, 2),
    "sh_s2": (_F32, None),
    "w1": (_FP4, 3),
    "w2": (_FP4, 3),
    "s1": (_F32, 2),
    "s2": (_F32, 2),
}
# Per-channel scale -> the FP8 weight whose output columns it scales.
_SCALE_OF = {
    "qa_s": "qa_w",
    "wq_b_s": "wq_b",
    "wo_a_s": "wo_a",
    "wo_b_s": "wo_b",
    "sh_s13": "sh_w13",
    "sh_s2": "sh_w2",
}


def _forms_reason(weights: dict) -> Optional[str]:
    for name, (dtype, rank) in _FORMS.items():
        t = weights[name]
        if t is None:
            return f"missing:{name}"
        if t.dtype != dtype:
            return f"dtype:{name}={t.dtype}"
        if rank is None:
            columns = weights[_SCALE_OF[name]].shape[1]
            if t.numel() != columns or t.dim() not in (1, 2) or t.shape[0] != columns:
                return f"shape:{name}={tuple(t.shape)}"
        elif t.dim() != rank:
            return f"shape:{name}={tuple(t.shape)}"
    hidden = weights["attn_norm"].shape[0]
    heads = weights["wq_b"].shape[1] // prog.HEAD_DIM
    if hidden != prog.HIDDEN or weights["sink"].shape != (1, heads):
        return f"shape:hidden={hidden},sink={tuple(weights['sink'].shape)}"
    return None


def layer_weights(layer) -> list:
    """The layer's live tensors in LAYER_WEIGHTS + EXPERT_TABLES order. Read per
    call from the modules (never cached), so the direct tracer sees the lifted
    parameters and buffers."""
    from sglang_tpu.models.deepseek_v41.attention_tp import SINK_ROW
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

    attn, mlp = layer.self_attn, layer.mlp
    shared, experts = mlp.shared_experts, mlp.experts
    return [
        getattr(layer.input_layernorm, _PACKED, None),
        layer.hc_attn_scale,
        layer.hc_attn_base,
        layer.input_layernorm.weight,
        attn.wqkv_a.weight,
        attn.wqkv_a.weight_scale,
        attn.q_norm.weight,
        attn.kv_norm.weight,
        attn.wq_b.weight,
        attn.wq_b.weight_scale,
        getattr(attn.attn_mqa, SINK_ROW, None),
        attn.dsv41_tp8_wa,
        attn.dsv41_tp8_sa,
        attn.wo_b.weight,
        attn.wo_b.weight_scale,
        getattr(layer.post_attention_layernorm, _PACKED, None),
        layer.hc_ffn_scale,
        layer.hc_ffn_base,
        layer.post_attention_layernorm.weight,
        mlp.gate.weight,
        mlp.gate.e_score_correction_bias,
        shared.gate_up_proj.weight,
        shared.gate_up_proj.weight_scale,
        shared.down_proj.weight,
        shared.down_proj.weight_scale,
        experts._local_expert_w1,
        experts._local_expert_w2,
        experts._local_expert_w1_scale,
        experts._local_expert_w2_scale,
    ]


def _constants(layer) -> tuple:
    """(sm_scale, rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps, logical_inter)."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    cfg = layer.hc_cfg
    _, logical = getattr(layer.mlp.experts, local_expert_moe._KEY_ATTR)
    return (
        float(layer.self_attn.attn_mqa.scaling),
        float(cfg.rms_eps),
        float(cfg.eps),
        int(cfg.sinkhorn_iters),
        float(layer.input_layernorm.variance_epsilon),
        float(layer.self_attn.eps),
        int(logical),
    )


def _rope_table(layer) -> torch.Tensor:
    from sglang_tpu.models.deepseek_v41.attention_backend import rope_table

    return rope_table(layer.self_attn.freqs_cis)


def _static(plan: Plan, model, layer_ids: tuple) -> prog.SegmentStatic:
    static = _STATICS.get(layer_ids)
    if static is None:
        layer = model.layers[layer_ids[0]]
        sm_scale, rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps, logical = _constants(
            layer
        )
        static = prog.SegmentStatic(
            layers=layer_ids,
            kinds=tuple(model.layers[i].self_attn.compress_ratio for i in layer_ids),
            sm_scale=sm_scale,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            sinkhorn=sinkhorn,
            norm_eps=norm_eps,
            qa_eps=qa_eps,
            logical_inter=logical,
            topk=plan.topk,
            routed_scale=float(layer.mlp.routed_scaling_factor),
            moe_tp=plan.moe_tp,
            kernel=plan.kernel,
            writer=plan.writer,
        )
        _STATICS[layer_ids] = static
    return static


# --------------------------------------------------------------------------- #
# Running a segment.
# --------------------------------------------------------------------------- #
def _identity_seam(residual: torch.Tensor):
    """prog.identity_seam in torch: (y, post, comb) that fold nothing."""
    rows = residual.shape[0]
    eye = torch.eye(prog.MULT, dtype=torch.float32, device=residual.device)
    return (
        residual.new_zeros((rows, prog.HIDDEN)),
        torch.zeros((rows, prog.MULT), dtype=torch.float32, device=residual.device),
        eye.expand(rows, prog.MULT, prog.MULT).contiguous(),
    )


def _step_inputs(model, segment: tuple, forward_batch):
    """The forward's operands every call of the segment shares, and the gathered
    group it consumes (released after its last reader, as _attend_main does)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu import twoshot_all_reduce

    backend = get_attn_backend()
    md = backend.get_or_create_metadata(forward_batch)
    backend._swa_metadata(md)
    first, last = backend.gather_groups[segment[0]]
    words, scales, counts = md.gathered_main[first]
    if segment[-1] >= last:
        md.gathered_main.pop(first)
    table = _rope_table(model.layers[segment[0]])
    i32 = torch.int32
    step = {
        "rank": twoshot_all_reduce._rank_tensor(words.device),
        "positions": md.positions.to(i32),
        "rope_table": table,
        "inv_rope": backend._attention_cos_sin(table, md),
        "starts": md.query_start_loc.to(i32),
        "swa_meta": md.swa_meta.to(i32),
        "main_words": words,
        "main_scales": scales,
        "main_counts": counts.to(i32),
        "swa_records": md.swa_write_records.to(i32),
    }
    return step, backend.token_to_kv_pool


def _run(plan: Plan, segment: tuple, state, forward_batch):
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang_tpu.models.deepseek_v41.qa_chain_op import take_precomputed

    model = _MODEL[0]()
    _STAND_INS.clear()
    residual, pre = state.residual, state.pre
    if isinstance(state.input, mhc.HcNormed):
        # The boundary's qa epilogue ran for this layer; the kernel redoes it.
        take_precomputed(state.input.rows)
    state.release()
    shared, pool = _step_inputs(model, segment, forward_batch)
    rows = residual.shape[0]
    y, post, comb = _identity_seam(residual)
    flat = residual.flatten(1)
    for layer_ids in prog.calls(segment, plan.mode):
        y, flat, post, comb, pre = _call(
            plan, model, layer_ids, shared, pool, (y, flat, post, comb, pre)
        )
    pending = _Pending(
        next_layer=segment[0] + 1,
        last_layer=segment[-1],
        y=y,
        residual=flat.view(rows, prog.MULT, prog.HIDDEN),
        post=post,
        comb=comb,
        pre=pre,
    )
    if len(segment) == 1:
        return _close(model.layers[segment[0]], pending)
    return _stand_in(pending)


def _call(plan: Plan, model, layer_ids: tuple, shared: dict, pool, seam: tuple):
    """One op call over ``layer_ids``; writes the new SWA pages back."""
    static = _static(plan, model, layer_ids)
    y, residual, post, comb, pre = seam
    by_name = dict(shared, y=y, residual=residual, post=post, comb=comb, pre=pre)
    step = [by_name[name] for name in prog.STEP_OPERANDS]
    weights = [t for i in layer_ids for t in layer_weights(model.layers[i])]
    pages = [pool.get_swa_pages(i) for i in layer_ids]
    outs = _op()(step, weights, pages, list(layer_ids))
    for page, new in zip(pages, outs[len(prog.OUTPUTS) :], strict=True):
        page.copy_(new)
    return tuple(outs[: len(prog.OUTPUTS)])


def _stand_in(pending: _Pending):
    """A state with no residual for the segment's later layers to pass on."""
    from sglang.srt.models.deepseek_v4_mhc import HcState

    stand_in = HcState(None)
    _STAND_INS[id(stand_in)] = (stand_in, pending)
    return stand_in


def _take_stand_in(state) -> Optional[_Pending]:
    entry = _STAND_INS.get(id(state))
    if entry is None or entry[0] is not state:
        return None
    del _STAND_INS[id(state)]
    return entry[1]


def _continue(layer, pending: _Pending):
    if layer.layer_id != pending.next_layer:
        raise RuntimeError(
            f"L2 verify megakernel: layer {layer.layer_id} got the stand-in state "
            f"meant for layer {pending.next_layer}"
        )
    if layer.layer_id == pending.last_layer:
        return _close(layer, pending)
    return _stand_in(pending._replace(next_layer=pending.next_layer + 1))


def _close(layer, pending: _Pending):
    """The segment's last MoE post, as the unfused layer ends: the serving
    boundary into the next layer (or the plain post before an Engram layer and
    at the model's end)."""
    from sglang.srt.models import deepseek_v4_mhc as mhc

    layer._init_boundaries()
    return mhc.run_moe_post(
        layer.ffn_hc,
        pending.y,
        pending.residual,
        stats_stream=None,
        next=layer.next_boundary,
        world_size=layer.mlp.tp_size,
        precomputed=(pending.pre, pending.post, pending.comb),
    )


# --------------------------------------------------------------------------- #
# The op and its programs.
# --------------------------------------------------------------------------- #
def _fake_outputs(step: list, pools: list) -> list:
    by_name = dict(zip(prog.STEP_OPERANDS, step))
    residual, post, comb, pre = (
        by_name[n] for n in ("residual", "post", "comb", "pre")
    )
    return [
        torch.empty_like(by_name["y"]),
        torch.empty_like(residual),
        torch.empty_like(post),
        torch.empty_like(comb),
        torch.empty_like(pre),
        *(torch.empty_like(p) for p in pools),
    ]


def _register_op() -> None:
    """One generic op: the layer ids select the static config, the operand
    shapes (rows bucket, requests, pages) the compiled variant."""
    if _OP:
        return
    with _OP_LOCK:
        if _OP:
            return

        @torch.library.custom_op(OP_NAME, mutates_args=())
        def op(
            step: list[torch.Tensor],
            weights: list[torch.Tensor],
            pools: list[torch.Tensor],
            layers: list[int],
        ) -> list[torch.Tensor]:
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            program = _program(_STATICS[tuple(layers)])
            with tpu_info_for_cpu_export():
                outs = program(*step, *weights, *pools)
            return list(outs)

        @op.register_fake
        def _(step, weights, pools, layers):
            return _fake_outputs(step, pools)

        _OP.append(op)


def _op():
    _register_op()
    return _OP[0]


def _program(static: prog.SegmentStatic):
    """The exported program of ``static``: the jitted shard_map with the pools
    donated (functional: the caller copies the new pools back)."""
    program = _PROGRAMS.get(static)
    if program is not None:
        return program
    with _OP_LOCK:
        program = _PROGRAMS.get(static)
        if program is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal.pallas import pallas as pallas_impl

            from sglang_tpu.pallas_jax_op import _CpuExportJaxCallable
            from sglang_tpu.twoshot_all_reduce import _get_mesh

            mesh = _get_mesh(prog.WORLD)
            jit_fn, n_args, donate, out_shardings = prog.build_program(static, mesh)
            name = f"dsv41_l2_verify_mk_{static.tag}"
            program = _CpuExportJaxCallable(
                name=f"jax_{name}",
                jit_fn=jit_fn,
                trace_key=pallas_impl._get_kernel_invocation_key(
                    name, [], {"donate": donate}
                ),
                mesh=mesh,
                input_partition_specs=(P("model"),) * n_args,
                static_argnums=(),
                donate_argnums=donate,
            )
            program.sglang_output_shardings = out_shardings
            _PROGRAMS[static] = program
            logger.info(
                "[dsv41] site=%s built program=%s layers=%d",
                SITE,
                name,
                len(static.layers),
            )
    return program


# --------------------------------------------------------------------------- #
# Hook registration.
# --------------------------------------------------------------------------- #
def hook_specs() -> list:
    """Only with SGLANG_TPU_DSV41_L2_VERIFY_MK != off; otherwise nothing is
    registered and the server boots unchanged."""
    from sglang.srt.plugins.hook_registry import HookType

    if mode() == "off":
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.deepseek_v4_platform_stage.NonCudaDecoderMixin"
            ".forward_hc_pre_from_prev",
            forward_layer,
            HookType.AROUND,
        ),
    ]
