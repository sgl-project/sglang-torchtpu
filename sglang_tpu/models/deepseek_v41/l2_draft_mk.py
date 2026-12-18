# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout 2: whole-draft megakernel serving integration
(SGLANG_TPU_DSV41_L2_DRAFT_MK, default off).

Replaces the entire DSpark 5-token draft body (embedding expand, 3 MoE stages
with ratio-0 non-causal SWA-128 attention and BF16 wo_a, final mHC exit + norm,
FP8 LM head, and 5-step greedy Markov walk) with ONE remote-DMA Pallas call plus
one local SWA pool writer (``kernels/l2_mk_writer.py``, avoiding F-0134 pool
copies) inside the single direct-compiled Draft PJRT program.

``draft_step_start.py`` runs before the model call and ``draft_verify_tokens.py``
attaches after it in ``dspark.dspark_forward``.

Load time (``prepare``, registered LAST on ``DefaultModelLoader.postprocess_weights``
so it sees the converted local expert tables and any weight-rewriting hooks):
  - binds per-rank attention sinks (``SINK_ROW`` on ``stage.self_attn.attn``);
  - packs Stage 0's ``attn_hc`` mix weight (``prepare_shifted_mhc(draft=True)``
    skips Stage 0's ``attn_hc``) and ensures all 3 stages' mix weights are packed;
  - builds the ``[4, SMALL_LANES]`` f32 slab (rows 0..2 = stages, row 3 = final norm);
  - zero-pads ``sh_w13`` ``[5120, 576]`` -> ``[5120, 640]`` FP8 (eliminating XLA
    relayout copies, F-0330);
  - stacks the 3 stages' expert tables into a single HBM copy via
    ``local_expert_moe.stack_layers`` (zero extra HBM vs flag off).

Warmup gate (``after_warmup``, on ``TpuGraphRunner._finish_warmup``): logs
engaged buckets and raises loudly if ``SGLANG_TPU_DSV41_L2_DRAFT_MK`` is on and
no draft bucket engaged.
"""

import logging
import weakref
from threading import Lock
from typing import NamedTuple, Optional

import torch

from sglang_tpu.compilation import trace_notes
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import l2_draft_mk_program as prog

logger = logging.getLogger(__name__)

SITE = "l2_draft_mk"
OP_NAME = "sglang_tpu_pallas::dsv41_l2_draft_mk"
SH13_COLS = 640

_SLAB_ATTR = "_tpu_dsv41_l2_draft_mk_slab"
_SH13_ATTR = "_tpu_dsv41_l2_draft_mk_sh13"
_ATTN_MIX0_ATTR = "_tpu_dsv41_l2_draft_mk_attn_mix"

_PLAN: list = []  # [Plan] once prepare succeeds
_MODEL: list = []  # [weakref to DeepseekV4ForCausalLMDSpark]
_OP: list = []
_OP_LOCK = Lock()
_PROGRAMS: dict = {}
_STATIC: list = []  # [DraftStatic]
_LOGGED: set = set()
_ENGAGED: dict = {}  # bs -> None (engaged) or why str

_ENGAGED_NOTE = "dsv41.l2_draft_mk.engaged"


class Plan(NamedTuple):
    writer: str
    moe_tp: int
    n_stages: int
    head_dtype: str = "bf16"


def is_enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.get())


def head_dtype() -> str:
    """Draft LM-head dtype inside l2_draft_mk: ``"bf16"`` whenever
    ``SGLANG_TPU_DSV41_L2_DRAFT_MK_BF16_HEAD=1`` or ``SGLANG_TPU_DSV41_MARKOV_FP8_HEAD=0``,
    else ``"fp8"``."""
    if (
        tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK_BF16_HEAD.get()
        or not tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.get()
    ):
        return "bf16"
    return "fp8"


def _not_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    dynamo = getattr(compiler, "is_dynamo_compiling", None)
    return dynamo is None or not dynamo()


def _boot_reason() -> Optional[str]:
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled
    from sglang_tpu.models.deepseek_v41 import fused_ep_op, local_expert_moe
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    parallel = get_parallel()
    why = prog.boot_reason(
        enabled=is_enabled(),
        attn_tp=parallel.attn_tp_size,
        attn_dp=parallel.attn_dp_size,
        tp=parallel.tp_size,
        pp=parallel.pp_size,
        ep=parallel.moe_ep_size,
        local_expert_moe=local_expert_moe.is_enabled(),
        fused_ep=fused_ep_op.is_dsv41_fused_ep_enabled(),
        tp8_layout=dsv41_tp8_layout_enabled(),
        device_kind=get_pallas_tpu_device_kind(),
    )
    if why is not None:
        return why
    moe_tp = parallel.tp_size // parallel.moe_ep_size
    if parallel.moe_ep_rank != parallel.attn_tp_rank // moe_tp:
        return f"moe_ep_rank={parallel.moe_ep_rank}@tp_rank={parallel.attn_tp_rank}"
    return None


def _upload(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = host.to(device)
    if device.type != "cpu":
        torch.accelerator.synchronize()
    return out


def sh13_padded(w13: torch.Tensor) -> torch.Tensor:
    """Host copy of shared w13 [K, 576] zero-padded to SH13_COLS (640)."""
    w13 = w13.detach()
    host = w13 if w13.device.type == "meta" else w13.cpu()
    out = host.new_zeros((host.shape[0], SH13_COLS))
    out[:, : host.shape[1]] = host
    return out


def _attn_mix(stage) -> Optional[torch.Tensor]:
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

    packed = getattr(stage.input_layernorm, _PACKED, None)
    if packed is not None:
        return packed
    return getattr(stage.input_layernorm, _ATTN_MIX0_ATTR, None)


def _ffn_mix(stage) -> Optional[torch.Tensor]:
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

    return getattr(stage.post_attention_layernorm, _PACKED, None)


def _sink_row(attn) -> Optional[torch.Tensor]:
    from sglang_tpu.models.deepseek_v41.attention_tp import SINK_ROW

    radix = getattr(attn, "attn", None)
    if radix is None:
        return None
    return getattr(radix, SINK_ROW, None)


def stage_weights(stage) -> list:
    """Live stage tensors in STAGE_WEIGHTS + EXPERT_TABLES order (never cached)."""
    attn, mlp = stage.self_attn, stage.mlp
    shared, experts = mlp.shared_experts, mlp.experts
    return [
        _attn_mix(stage),
        stage.hc_attn_scale,
        stage.hc_attn_base,
        stage.input_layernorm.weight,
        attn.wq_a.weight,
        attn.wq_a.weight_scale,
        attn.wkv.weight,
        attn.wkv.weight_scale,
        attn.q_norm.weight,
        attn.kv_norm.weight,
        attn.wq_b.weight,
        attn.wq_b.weight_scale,
        _sink_row(attn),
        attn.wo_a.weight,
        attn.wo_b.weight,
        attn.wo_b.weight_scale,
        _ffn_mix(stage),
        stage.hc_ffn_scale,
        stage.hc_ffn_base,
        stage.post_attention_layernorm.weight,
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


def big_weights(stage) -> list:
    """Stage large weights in prog.BIG_WEIGHTS order (sh_w13 uses padded buffer)."""
    named = dict(zip(prog.STAGE_WEIGHTS + prog.EXPERT_TABLES, stage_weights(stage)))
    padded = getattr(stage, _SH13_ATTR, None)
    if padded is not None:
        named["sh_w13"] = padded
    return [named[name] for name in prog.BIG_WEIGHTS]


_BF16, _F32 = torch.bfloat16, torch.float32
_FP8, _FP4 = torch.float8_e4m3fn, torch.float4_e2m1fn_x2
_FORMS = {
    "attn_mix": (_BF16, (20480, 128)),
    "attn_scale": (_F32, (3,)),
    "attn_base": (_F32, (24,)),
    "attn_norm": (_BF16, (5120,)),
    "wq_a": (_FP8, (5120, 1280)),
    "wq_a_s": (_F32, None),
    "wkv": (_FP8, (5120, 512)),
    "wkv_s": (_F32, None),
    "q_norm": (_BF16, (1280,)),
    "kv_norm": (_BF16, (512,)),
    "wq_b": (_FP8, (1280, 4096)),
    "wq_b_s": (_F32, None),
    "sink": (_F32, (1, 8)),
    "wo_a": (_BF16, (1024, 4096)),
    "wo_b": (_FP8, (1024, 5120)),
    "wo_b_s": (_F32, None),
    "ffn_mix": (_BF16, (20480, 128)),
    "ffn_scale": (_F32, (3,)),
    "ffn_base": (_F32, (24,)),
    "ffn_norm": (_BF16, (5120,)),
    "gate_w": (_BF16, (128, 5120)),
    "gate_bias": (_F32, (128,)),
    "sh_w13": (_FP8, (5120, 576)),
    "sh_s13": (_F32, None),
    "sh_w2": (_FP8, (288, 5120)),
    "sh_s2": (_F32, None),
    "w1": (_FP4, 3),
    "w2": (_FP4, 3),
    "s1": (_F32, 2),
    "s2": (_F32, 2),
}
_SCALE_OF = {
    "wq_a_s": "wq_a",
    "wkv_s": "wkv",
    "wq_b_s": "wq_b",
    "wo_b_s": "wo_b",
    "sh_s13": "sh_w13",
    "sh_s2": "sh_w2",
}


def _stage_reason(stage) -> Optional[str]:
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    attn, cfg = stage.self_attn, stage.hc_cfg
    if attn.compress_ratio != 0:
        return f"ratio={attn.compress_ratio}"
    if not cfg.pre_from_prev or (cfg.mult, cfg.hidden) != (prog.MULT, prog.HIDDEN):
        return "mhc"
    if not getattr(stage.mlp.experts, local_expert_moe.READY_ATTR, False):
        return "local_experts"
    if stage.mlp.gate.e_score_correction_bias is None:
        return "router"
    try:
        weights = dict(zip(prog.STAGE_WEIGHTS + prog.EXPERT_TABLES, stage_weights(stage)))
    except AttributeError as err:
        return f"missing:{err}"
    for name, (dtype, spec) in _FORMS.items():
        t = weights[name]
        if t is None:
            return f"missing:{name}"
        if t.dtype != dtype:
            return f"dtype:{name}={t.dtype}"
        if spec is None:
            cols = weights[_SCALE_OF[name]].shape[1]
            if t.numel() != cols or t.dim() not in (1, 2) or t.shape[0] != cols:
                return f"shape:{name}={tuple(t.shape)}"
        elif isinstance(spec, int):
            if t.dim() != spec:
                return f"shape:{name}={tuple(t.shape)}"
        elif tuple(t.shape) != spec:
            return f"shape:{name}={tuple(t.shape)}"
    return None


def _model_reason(model) -> Optional[str]:
    if len(model.stages) != prog.N_STAGES:
        return f"n_stages={len(model.stages)}"
    if int(model.gamma) != prog.GAMMA:
        return f"gamma={model.gamma}"
    if not getattr(model, "sample_from_anchor", False):
        return "sample_from_anchor_off"
    if not getattr(model, "hc_pre_from_prev_sublayer", False):
        return "hc_pre_from_prev_off"
    if getattr(model, "_use_fp32_lm_head", False):
        return "fp32_lm_head"
    if getattr(model, "enable_confidence_head", False):
        return "confidence_head"
    for i, stage in enumerate(model.stages):
        why = _stage_reason(stage)
        if why is not None:
            return f"{why}@s{i}"
    if len({id(_rope_table(s)) for s in model.stages}) != 1:
        return "rope_tables"
    head = getattr(model, "markov_head", None)
    if head is None:
        return "no_markov_head"
    if getattr(head, "_tpu_markov_w2_slice", None) is None:
        return "markov_not_sharded"
    if not getattr(head, "_tpu_markov_fewer", False):
        return "markov_not_fewer"
    w2 = head._tpu_markov_w2_slice
    w1 = head.markov_w1.weight
    if w2.dtype != _BF16 or w1.dtype != _BF16:
        return f"markov_dtype={w1.dtype},{w2.dtype}"
    if int(w2.shape[1]) != prog.mk.MARKOV_RANK or int(w1.shape[1]) != prog.mk.MARKOV_RANK:
        return f"markov_rank={w2.shape[1]}"
    return None


def _rope_table(stage) -> torch.Tensor:
    from sglang_tpu.models.deepseek_v41.attention_backend import rope_table

    return rope_table(stage.self_attn.freqs_cis)


def _pack_missing_mix_weights(model) -> None:
    """Pack Stage 0's attn_mix (skipped by prepare_shifted_mhc(draft=True)) and
    any unpacked stage mix weights into non-persistent module buffers."""
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED, pack_mix_weight

    for idx, stage in enumerate(model.stages):
        if _attn_mix(stage) is None:
            packed = pack_mix_weight(stage.hc_attn_fn)
            attr = _ATTN_MIX0_ATTR if idx == 0 else _PACKED
            stage.input_layernorm.register_buffer(attr, packed, persistent=False)
        if _ffn_mix(stage) is None:
            packed = pack_mix_weight(stage.hc_ffn_fn)
            stage.post_attention_layernorm.register_buffer(_PACKED, packed, persistent=False)


def slab_rows(model) -> torch.Tensor:
    """[N_STAGES + 1, SMALL_LANES] f32 on host (row N_STAGES holds stages[-1].norm)."""
    stages = model.stages
    out = torch.zeros((len(stages) + 1, prog.SMALL_LANES), dtype=torch.float32)
    for row, stage in enumerate(stages):
        named = dict(zip(prog.STAGE_WEIGHTS + prog.EXPERT_TABLES, stage_weights(stage)))
        for name, (offset, n) in prog.SMALL_LAYOUT.items():
            value = named[name].detach().to("cpu").reshape(-1).to(torch.float32)
            if value.numel() != n:
                raise ValueError(
                    f"L2 draft MK slab: {name} of stage {row} has {value.numel()}, expected {n}"
                )
            out[row, offset : offset + n] = value
    off, n = prog.SMALL_LAYOUT["attn_norm"]
    fn = stages[-1].norm.weight.detach().to("cpu").reshape(-1).to(torch.float32)
    if fn.numel() != n:
        raise ValueError(f"L2 draft MK slab: final norm has {fn.numel()}, expected {n}")
    out[len(stages), off : off + n] = fn
    return out


def build_buffers(model) -> int:
    """Build load-time buffers on the draft model: slab on stages[0], padded sh_w13
    per stage, and single-copy stacked expert tables across the 3 stages."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    stages = list(model.stages)
    first = stages[0]
    device = first.input_layernorm.weight.device
    slab = slab_rows(model)
    setattr(first, _SLAB_ATTR, _upload(slab, device))
    for stage in stages:
        w13 = stage.mlp.shared_experts.gate_up_proj.weight
        to = w13.device if w13.device.type == "meta" else device
        setattr(stage, _SH13_ATTR, _upload(sh13_padded(w13), to))
    experts = [s.mlp.experts for s in stages]
    if lem.stacked_together(experts):
        tables = [getattr(experts[0], n) for n in lem.TABLES]
    else:
        tables = lem.stack_layers(experts)
    return sum(t.numel() * t.element_size() for t in tables)


def refresh_buffers(*_args, **_kwargs) -> None:
    """Rewrite load-time slab, Stage-0 attn_mix, and padded sh_w13 in place after
    weight updates or resets."""
    from sglang_tpu.models.deepseek_v41.ops.mhc import pack_mix_weight

    model = _MODEL[0]() if _MODEL else None
    if model is None:
        return
    mix0 = getattr(model.stages[0].input_layernorm, _ATTN_MIX0_ATTR, None)
    if mix0 is not None:
        mix0.copy_(pack_mix_weight(model.stages[0].hc_attn_fn).to(mix0.device))
    slab = getattr(model.stages[0], _SLAB_ATTR, None)
    if slab is not None:
        slab.copy_(slab_rows(model).to(slab.device))
    for stage in model.stages:
        padded = getattr(stage, _SH13_ATTR, None)
        if padded is not None:
            w13 = stage.mlp.shared_experts.gate_up_proj.weight
            padded.copy_(sh13_padded(w13).to(padded.device))


def prepare(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: validate boot preconditions,
    bind sinks, pack mix weights, build slab & stacked expert tables, register op."""
    if target_device.type != "tpu" or type(model).__name__ != "DeepseekV4ForCausalLMDSpark":
        return result
    if not is_enabled():
        return result
    why = _boot_reason()
    if why is not None:
        logger.info("[dsv41] site=%s used=False why=%s", SITE, why)
        raise RuntimeError(
            f"SGLANG_TPU_DSV41_L2_DRAFT_MK=1 enabled but boot preconditions failed: why={why}"
        )
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu import twoshot_all_reduce
    from sglang_tpu.models.deepseek_v41.attention_tp import bind_local_attn_sinks

    twoshot_all_reduce._mesh_rank(prog.WORLD)
    twoshot_all_reduce._ensure_rank_tensors()
    _register_op()
    bind_local_attn_sinks(model)
    _pack_missing_mix_weights(model)
    mwhy = _model_reason(model)
    if mwhy is not None:
        logger.info("[dsv41] site=%s used=False why=%s", SITE, mwhy)
        raise RuntimeError(
            f"SGLANG_TPU_DSV41_L2_DRAFT_MK=1 enabled but draft model check failed: why={mwhy}"
        )
    stacked_bytes = build_buffers(model)
    parallel = get_parallel()
    writer = prog.parse_writer(tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK_WRITER.get())
    hd = head_dtype()
    plan = Plan(
        writer=writer,
        moe_tp=parallel.tp_size // parallel.moe_ep_size,
        n_stages=len(model.stages),
        head_dtype=hd,
    )
    _PLAN[:] = [plan]
    _MODEL[:] = [weakref.ref(model)]
    _STATIC[:] = [_build_static(model, plan)]
    logger.info(
        "[dsv41] site=%s used=True stages=%d writer=%s head_dtype=%s stacked_experts_gib=%.3f",
        SITE,
        plan.n_stages,
        plan.writer,
        plan.head_dtype,
        stacked_bytes / 2**30,
    )
    return result


def _build_static(model, plan: Plan) -> prog.DraftStatic:
    s0 = model.stages[0]
    cfg = s0.hc_cfg
    return prog.DraftStatic(
        n_stages=plan.n_stages,
        sm_scale=float(s0.self_attn.attn.scaling),
        routed_scale=float(s0.mlp.routed_scaling_factor),
        rms_eps=float(cfg.rms_eps),
        hc_eps=float(cfg.eps),
        sinkhorn=int(cfg.sinkhorn_iters),
        norm_eps=float(s0.input_layernorm.variance_epsilon),
        qa_eps=float(s0.self_attn.eps),
        final_norm_eps=float(model.stages[-1].norm.variance_epsilon),
        writer=plan.writer,
        stacked=True,
        strided=True,
        head_dtype=plan.head_dtype,
    )


# --------------------------------------------------------------------------- #
# Engagement tracking & fail-fast warmup gate.
# --------------------------------------------------------------------------- #
def _note_engagement(bs: int, rows: int, why: Optional[str]) -> None:
    _apply_engagement(bs, why)
    trace_notes.record(_ENGAGED_NOTE, [int(bs), why])
    key = (int(bs), int(rows), why)
    if _not_compiling() and key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[dsv41] site=%s bs=%d rows=%d used=%s why=%s",
            SITE,
            bs,
            rows,
            why is None,
            "on" if why is None else why,
        )


def _apply_engagement(bs: int, why: Optional[str]) -> None:
    if _ENGAGED.get(bs) is None:
        _ENGAGED[bs] = why


trace_notes.register_replay(
    _ENGAGED_NOTE, lambda note: _apply_engagement(int(note[0]), note[1])
)


def check_engagement() -> None:
    """After warmup: fail loudly if flag is on and no draft bucket engaged."""
    if not is_enabled():
        return
    engaged = sorted(bs for bs, why in _ENGAGED.items() if why is None)
    missed = [(bs, why) for bs, why in sorted(_ENGAGED.items()) if why is not None]
    logger.info(
        "[dsv41] site=%s warmup_summary engaged_bs=%s missed=%s",
        SITE,
        ",".join(map(str, engaged)) or "none",
        ",".join(f"{bs}:{why}" for bs, why in missed) or "none",
    )
    if not _PLAN:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_L2_DRAFT_MK=1 enabled but prepare() never built a plan"
        )
    if not engaged:
        detail = "; ".join(f"bs={bs} why={why}" for bs, why in missed) or "no_draft_trace_reached"
        raise RuntimeError(
            f"SGLANG_TPU_DSV41_L2_DRAFT_MK=1 enabled but no draft bucket engaged during warmup: {detail}"
        )


def after_warmup(result, runner, *_args, **_kwargs):
    """AFTER TpuGraphRunner._finish_warmup on the draft runner."""
    if type(runner.model).__name__ != "DeepseekV4ForCausalLMDSpark":
        return result
    model = _MODEL[0]() if _MODEL else None
    if model is not None and runner.model is model:
        check_engagement()
    return result


# --------------------------------------------------------------------------- #
# Forward dispatch (called from dspark.dspark_forward when flag is on).
# --------------------------------------------------------------------------- #
def _forward_reason(model, input_ids, forward_batch, input_embeds, width: int, bs: int) -> Optional[str]:
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import VocabParallelLMHead

    if not _PLAN or not _STATIC:
        return "not_prepared"
    if not forward_batch.forward_mode.is_target_verify():
        return f"mode={forward_batch.forward_mode.name}"
    why = prog.bs_reason(bs, width)
    if why is not None:
        return why
    if input_embeds is not None and input_embeds.dim() != 2:
        return f"embeds_dim={input_embeds.dim()}"
    if not isinstance(model.lm_head, VocabParallelLMHead):
        return "no_vocab_parallel_head"
    hd = _STATIC[0].head_dtype
    if hd == "bf16":
        if getattr(model.lm_head, "head_op", True) is None:
            return "bf16_lm_head_dropped"
        w_lm = getattr(model.lm_head, "weight", None)
        if w_lm is None or w_lm.dtype != _BF16:
            return "no_bf16_lm_head"
    else:
        w_lm = getattr(model.lm_head, "weight_fp8", None)
        if w_lm is None or getattr(model.lm_head, "weight_fp8_scale", None) is None:
            return "no_fp8_lm_head"
    w2 = model.markov_head._tpu_markov_w2_slice
    w1 = model.markov_head.markov_w1.weight
    if (
        w_lm.dim() != 2
        or int(w_lm.shape[1]) != prog.HIDDEN
        or int(w_lm.shape[0]) != int(w2.shape[0])
        or int(w1.shape[0]) != prog.WORLD * int(w_lm.shape[0])
    ):
        return f"head_shape={tuple(w_lm.shape)},{tuple(w2.shape)},{tuple(w1.shape)}"
    first = model.stages[0]
    if getattr(first, _SLAB_ATTR, None) is None or not lem.stacked_together(
        [s.mlp.experts for s in model.stages]
    ):
        return "no_buffers"
    backend = get_attn_backend()
    md = backend.get_or_create_metadata(forward_batch)
    if getattr(md, "swa_window_plan", None) is not None:
        return "swa_window_plan"
    return None


def try_draft_forward(
    model,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    input_embeds: Optional[torch.Tensor] = None,
    **_kw,
):
    """Run the single-call whole-draft megakernel if eligible, else return None."""
    if not is_enabled():
        return None
    spec_info = getattr(forward_batch, "spec_info", None)
    if spec_info is None:
        return None
    width = int(spec_info.draft_token_num)
    rows = int(input_ids.shape[0])
    if width <= 0 or rows == 0 or rows % width != 0:
        return None
    bs = rows // width
    why = _forward_reason(model, input_ids, forward_batch, input_embeds, width, bs)
    _note_engagement(bs, rows, why)
    if why is not None:
        return None

    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu import twoshot_all_reduce
    from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    embeds = model.embed_tokens(input_ids) if input_embeds is None else input_embeds
    backend = get_attn_backend()
    md = backend.get_or_create_metadata(forward_batch)
    backend._swa_metadata(md)
    pool = backend.token_to_kv_pool
    table = _rope_table(model.stages[0])
    i32 = torch.int32
    live = lem._moe_row_bound()
    if live is None:
        live = md.query_start_loc[-1:]

    step = [
        twoshot_all_reduce._rank_tensor(embeds.device),
        embeds.to(torch.bfloat16),
        input_ids.reshape(bs, width)[:, 0].to(i32),
        md.positions.to(i32),
        table,
        backend._attention_cos_sin(table, md),
        md.query_start_loc.to(i32),
        md.swa_meta.to(i32),
        md.swa_bounds.to(i32),
        md.swa_write_records.to(i32),
        live.reshape(1).to(i32),
    ]
    first = model.stages[0]
    head = model.markov_head
    lm_head = model.lm_head
    weights = [t for s in model.stages for t in big_weights(s)]
    weights += [getattr(first, _SLAB_ATTR)]
    weights += [getattr(first.mlp.experts, n) for n in lem.TABLES]
    if _STATIC[0].head_dtype == "bf16":
        weights += [
            lm_head.weight,
            head._tpu_markov_w2_slice,
            head.markov_w1.weight,
        ]
    else:
        weights += [
            lm_head.weight_fp8,
            lm_head.weight_fp8_scale,
            head._tpu_markov_w2_slice,
            head.markov_w1.weight,
        ]
    pages = [pool.get_swa_pages(s.self_attn.layer_id) for s in model.stages]
    outs = _op()(step, weights, pages)
    drafts, new_pools = outs[0], outs[1:]
    for page, new in zip(pages, new_pools, strict=True):
        page.copy_(new)
    return LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=None,
        next_draft_tokens=drafts.to(spec_int_dtype()),
    )


# --------------------------------------------------------------------------- #
# Custom op & CPU-exported JAX program.
# --------------------------------------------------------------------------- #
def _register_op() -> None:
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
        ) -> list[torch.Tensor]:
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            program = _program(_STATIC[0])
            with tpu_info_for_cpu_export():
                outs = program(*step, *weights, *pools)
            return list(outs)

        @op.register_fake
        def _(step, weights, pools):
            prev = step[2]
            bs = prev.shape[0]
            drafts = prev.new_empty((bs, prog.GAMMA), dtype=torch.int32)
            return [drafts, *[torch.empty_like(p) for p in pools]]

        _OP.append(op)


def _op():
    _register_op()
    return _OP[0]


def _program(static: prog.DraftStatic):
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

            name = f"dsv41_l2_draft_mk_{static.tag}"
            mesh = _get_mesh(prog.WORLD)
            jit_fn, n_args, donate, out_shardings = prog.build_program(static, mesh)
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
            logger.info("[dsv41] site=%s built program=%s", SITE, name)
    return program


# --------------------------------------------------------------------------- #
# Hook registration (off by default -> returns []).
# --------------------------------------------------------------------------- #
REFRESH_TARGETS = (
    "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark.post_load_weights",
    "sglang.srt.model_executor.model_runner_components.weight_updater"
    "._model_load_weights_direct",
    "sglang.srt.model_executor.weight_checker.WeightChecker._reset_tensors",
)


def hook_specs() -> list:
    """Registered only when SGLANG_TPU_DSV41_L2_DRAFT_MK is on; flag-off is empty."""
    from sglang.srt.plugins.hook_registry import HookType

    if not is_enabled():
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare,
            HookType.AFTER,
        ),
        *((target, refresh_buffers, HookType.AFTER) for target in REFRESH_TARGETS),
        (
            "sglang_tpu.graph_runner.tpu_graph_runner.TpuGraphRunner._finish_warmup",
            after_warmup,
            HookType.AFTER,
        ),
    ]
