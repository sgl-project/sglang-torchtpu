# SPDX-License-Identifier: Apache-2.0
"""Fused EP MoE for GLM LoopLM's sequence-parallel prefill (experimental).

SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS runs a sparse slot's routed experts
through the fused EP MoE kernel (``sglang_tpu/moe/pallas/fused_moe_v2``) on the rank's
token shard: the kernel routes the shard, all-gathers its fp8 rows and routes, runs
the rank's own experts and returns the rank's rows of the routed sum. The slot then
needs no MoE-input all-gather and no output reduce-scatter for the routed part.

The shared expert (SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED) is either
- ``tp``: today's TP-sharded weights on the kernel's gathered fp8 rows; the partial is
  reduce-scattered onto the shard and added; or
- ``replicated``: a full copy of the shared expert on every rank, loaded from the same
  checkpoint tensors, run on the rank's own rows; no collective at all.

Requires EP over the whole TP group (EP rank = TP rank = mesh position), fp8 experts
with per-channel scales, sigmoid routing with a correction bias and no runtime expert
remap (no placement, or one folded into the router). Not bit-exact with the
all-gather + reduce-scatter route: the kernel ships fp8 result rows and quantizes
activations per row.
"""

# No `from __future__ import annotations`: cpu_export_jax_op checks that the op's
# parameters are annotated with jax.Array itself, not its string.
import functools
import hashlib
import logging
from typing import (
    TYPE_CHECKING,
    Callable,
    Iterable,
    Iterator,
    NamedTuple,
    Optional,
    Tuple,
)

import torch
from torch import nn

from sglang_tpu.envs import envs as tpu_envs

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

logger = logging.getLogger(__name__)

SHARED_TP = "tp"
SHARED_REPLICATED = "replicated"
_SHARED_PLANS = (SHARED_TP, SHARED_REPLICATED)
# The replicated shared expert's attribute on DeepseekV2MoE and its weight names.
REPLICATED_SHARED_ATTR = "shared_experts_replicated"
_SHARED_NAME = ".mlp.shared_experts."
_REPLICATED_NAME = f".mlp.{REPLICATED_SHARED_ATTR}."
# Kernel tile rows: vllm's default, measured at GLM EP16 shapes on tpu7x.
_CAPACITY = 128
# Kernel time measured -7% at 8192 tokens on GLM EP16 shapes (tpu7x).
_SHARDED_PLAN = True


# ===== JAX =====


def fused_moe_rows_jax(
    x,
    gating,
    w1,
    w2,
    w1_scale,
    w2_scale,
    score_bias,
    rank,
    shared_tp=None,
    shared_rows=None,
    x_scale=None,
    *,
    mesh,
    topk: int,
    routed_scaling_factor: float,
    combine_fuse_scales: bool = False,
    gather_device_order: bool = False,
):
    """One MoE slot on token-sharded rows; returns rank r's rows of the sum.

    Global views over the one-axis ``mesh``, every operand split on dim 0 except the
    replicated ``score_bias`` [E]: ``x`` [T, H] and ``gating`` [T, E] (rank r holds
    rows [r * T/W, (r + 1) * T/W)), ``w1`` [E, H, 2I] / ``w2`` [E, I, H] fp8 in
    physical expert order, their per-channel scales [E, 1, 1, 2I] / [E, 1, 1, H] f32,
    ``rank`` [W, 1] int32. ``shared_tp`` is None or the TP-sharded shared expert as
    each rank's [H, 2n] fp8 gate||up, [2n, 1] f32 scale, [n, H] fp8 down and [H, 1]
    f32 scale (split on dim 0); its partial on every gathered row is reduce-scattered
    and added to the routed rows. ``shared_rows`` [T, H] (split on dim 0) is the
    replicated shared expert's output, added inside the op while the rows are on
    the wire. ``gather_device_order`` gathers the rows in device-id order (fused
    route only). ``x_scale`` [T, 1] (fused route only): ``x`` is already per-row FP8.
    """
    import jax
    from jax import lax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.moe.pallas.fused_moe_v2 import WeightFormat, fused_ep_moe_v2
    from sglang_tpu.moe.pallas.fused_moe_v2.layer import _exchange_layout

    (ax,) = mesh.axis_names
    world = mesh.shape[ax]
    num_experts = w1.shape[0]
    weights = (
        w1,
        w2,
        w1_scale.reshape(num_experts, -1),
        w2_scale.reshape(num_experts, -1),
    )
    kw = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=_CAPACITY,
        weight_format=WeightFormat.FP8,
        act_fn="silu",
        rank=rank,
        sharded_plan=_SHARDED_PLAN,
        scoring_fn="sigmoid",
        score_bias=score_bias,
        routed_scaling_factor=routed_scaling_factor,
        combine_fuse_scales=combine_fuse_scales,
    )
    if shared_tp is None:
        return fused_ep_moe_v2(
            x,
            *weights,
            gating,
            shared_rows=shared_rows,
            gather_device_order=gather_device_order,
            x_scale=x_scale,
            **kw,
        )

    # Route and dispatch in two stages so the gathered fp8 rows also feed the shared
    # expert: [T/W, H/128, 128] fp8 per rank, its row scales in the routing payload.
    rows_q, topk_weights, payload = fused_ep_moe_v2(
        x, *weights, gating, stage="route", **kw
    )
    shard_rows = x.shape[0] // world
    scale_at = _exchange_layout(shard_rows, topk, num_experts, True)[0]

    def gather(rows_l, payload_l):
        scale_bits = payload_l[:, scale_at : scale_at + shard_rows]
        rows_g = lax.all_gather(rows_l, ax, axis=0, tiled=True)
        bits_g = lax.all_gather(scale_bits, ax, axis=0, tiled=True)
        return rows_g, lax.bitcast_convert_type(bits_g, jax.numpy.float32).reshape(-1)

    rows_g, row_scale_g = jax.shard_map(
        gather,
        mesh=mesh,
        in_specs=(P(ax), P(ax)),
        out_specs=(P(ax), P(ax)),
        check_vma=False,
    )(rows_q, payload)
    routed = fused_ep_moe_v2(
        x,
        *weights,
        gating,
        stage="compute",
        routed=(rows_g, topk_weights, payload),
        **kw,
    )
    return jax.shard_map(
        functools.partial(_add_shared_tp_rows, axis=ax),
        mesh=mesh,
        in_specs=(P(ax),) * 7,
        out_specs=P(ax),
        check_vma=False,
    )(rows_g, row_scale_g, *shared_tp, routed)


def _per_row_fp8(a):
    """sglang_tpu.fp8_linear._quantize_activation_per_row in JAX."""
    import jax.numpy as jnp

    fp8 = jnp.float8_e4m3fn
    scale = jnp.maximum(
        jnp.max(jnp.abs(a), axis=-1, keepdims=True).astype(jnp.float32)
        / float(jnp.finfo(fp8).max),
        1e-12,
    )
    return (a.astype(jnp.float32) / scale).astype(fp8), scale


def _add_shared_tp_rows(rows_g, row_scale_g, w13, s13, w2, s2, routed, *, axis):
    """This rank's TP slice of the shared expert on every gathered row, as
    DeepseekV2MLP runs it on TPU (fp8_linear: per-row activation quant, f32 dot,
    bf16 out), reduce-scattered onto this rank's rows and added to ``routed``."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    f32 = jnp.float32
    x_q = rows_g.reshape(rows_g.shape[0], -1)
    h = jnp.dot(x_q, w13, preferred_element_type=f32)
    h = (h * row_scale_g[:, None] * s13.reshape(1, -1)).astype(routed.dtype)
    inter = h.shape[-1] // 2
    act = jax.nn.silu(h[:, :inter]) * h[:, inter:]
    act_q, act_scale = _per_row_fp8(act)
    out = jnp.dot(act_q, w2, preferred_element_type=f32) * act_scale * s2.reshape(1, -1)
    partial = lax.psum_scatter(
        out.astype(routed.dtype), axis, scatter_dimension=0, tiled=True
    )
    return routed + partial


# ===== The torch op =====


@functools.cache
def _mesh(world: int):
    from torch_tpu._internal.pallas import get_pallas_mesh

    return get_pallas_mesh(("model",), (world,))


class _OpKey(NamedTuple):
    world: int
    topk: int
    routed_scaling_factor: float
    shared_tp: bool
    shared_rows: bool = False
    combine_fuse_scales: bool = False
    gather_device_order: bool = False
    # x arrives as per-row FP8 rows plus their [T, 1] scales (shared_rows only).
    prequant_rows: bool = False


def _build_op(key: _OpKey) -> Callable:
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = _mesh(key.world)
    run = functools.partial(
        fused_moe_rows_jax,
        mesh=mesh,
        topk=key.topk,
        routed_scaling_factor=key.routed_scaling_factor,
        combine_fuse_scales=key.combine_fuse_scales,
        gather_device_order=key.gather_device_order,
    )
    # Default-off fields stay out of the name, so existing ops keep theirs.
    named = tuple(key)[:4] + tuple(
        (field, True) for field in key._fields[4:] if getattr(key, field)
    )
    tag = hashlib.blake2b(repr(named).encode(), digest_size=6).hexdigest()
    name = f"sglang_tpu_pallas::glm_loop_fused_ep_moe_tp{key.world}_{tag}"
    sharded, replicated = P("model"), P()
    # x, gating, w1, w2, w1 scale, w2 scale, score bias, rank
    specs = (sharded,) * 6 + (replicated, sharded)
    if key.shared_tp:

        def op(
            x: jax.Array,
            gating: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            score_bias: jax.Array,
            rank: jax.Array,
            shared_w13: jax.Array,
            shared_w13_scale: jax.Array,
            shared_w2: jax.Array,
            shared_w2_scale: jax.Array,
        ) -> jax.Array:
            shared = (shared_w13, shared_w13_scale, shared_w2, shared_w2_scale)
            return run(x, gating, w1, w2, w1_scale, w2_scale, score_bias, rank, shared)

        specs += (sharded,) * 4
    elif key.shared_rows and key.prequant_rows:

        def op(
            x: jax.Array,
            gating: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            score_bias: jax.Array,
            rank: jax.Array,
            shared_rows: jax.Array,
            x_scale: jax.Array,
        ) -> jax.Array:
            return run(
                x,
                gating,
                w1,
                w2,
                w1_scale,
                w2_scale,
                score_bias,
                rank,
                None,
                shared_rows,
                x_scale,
            )

        specs += (sharded, sharded)
    elif key.shared_rows:

        def op(
            x: jax.Array,
            gating: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            score_bias: jax.Array,
            rank: jax.Array,
            shared_rows: jax.Array,
        ) -> jax.Array:
            return run(
                x,
                gating,
                w1,
                w2,
                w1_scale,
                w2_scale,
                score_bias,
                rank,
                None,
                shared_rows,
            )

        specs += (sharded,)
    else:

        def op(
            x: jax.Array,
            gating: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            score_bias: jax.Array,
            rank: jax.Array,
        ) -> jax.Array:
            return run(x, gating, w1, w2, w1_scale, w2_scale, score_bias, rank)

    return cpu_export_jax_op(
        name,
        op,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(sharded,),
    )


# ===== The model side =====


# The model-side helpers import sglang's model code lazily, so the JAX half above
# imports without the serving runtime (standalone kernel tests and benches).


def _moe_slots(model) -> Iterator[Tuple[int, nn.Module]]:
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    for layer in model.layers:
        if isinstance(layer.mlp, DeepseekV2MoE):
            yield layer.layer_id, layer


def _unsupported_reason(mlp: "DeepseekV2MoE") -> Optional[str]:
    """Why ``mlp`` cannot take the fused route (static per layer), or None."""
    cfg = mlp.topk.topk_config
    experts = mlp.experts
    if mlp.is_hash or mlp.gate.e_score_correction_bias_vl is not None:
        return "hash or vision routing"
    if mlp.gate.e_score_correction_bias is None or cfg.scoring_func != "sigmoid":
        return "not sigmoid routing with a correction bias"
    if not cfg.renormalize or cfg.custom_routing_function is not None:
        return "not renormalized top-k"
    if (cfg.num_expert_group or 1) != 1 or (cfg.topk_group or 1) != 1:
        return "grouped top-k"
    if mlp._expert_location_dispatch_info() is not None:
        return "a runtime logical -> physical expert remap"
    if mlp.num_fused_shared_experts:
        return "fused shared experts"
    runner = experts.moe_runner_config
    if runner.activation != "silu" or runner.swiglu_limit is not None:
        return f"activation {runner.activation} (limit {runner.swiglu_limit})"
    if experts.w13_weight.dtype != torch.float8_e4m3fn:
        return f"{experts.w13_weight.dtype} experts"
    if experts.weight_block_size is not None:
        return "block-scaled fp8 experts"
    scale = experts.w13_weight_scale
    if scale.dtype != torch.float32 or scale.dim() != 4:
        return "expert scales not f32 [E, 1, 1, N] (SGLANG_TPU_FP8_MOE_FP32_SCALES=1)"
    if getattr(experts, "w13_weight_bias", None) is not None:
        return "expert biases"
    if mlp._shared_expert_tp1 or not hasattr(mlp, "shared_experts"):
        return "no TP-sharded shared expert"
    return None


def _shared_tp_operands(mlp: "DeepseekV2MoE") -> tuple:
    gate_up, down = mlp.shared_experts.gate_up_proj, mlp.shared_experts.down_proj
    for proj in (gate_up, down):
        if proj.weight.dtype != torch.float8_e4m3fn or proj.weight_scale.dim() != 2:
            raise RuntimeError(
                "the fused MoE's TP shared expert needs channelwise fp8 linears "
                f"([K, N] fp8, [N, 1] f32); got {proj.weight.dtype} "
                f"{tuple(proj.weight_scale.shape)}"
            )
    return (
        gate_up.weight,
        gate_up.weight_scale.float(),
        down.weight,
        down.weight_scale.float(),
    )


class GlmLoopFusedMoe:
    """The fused EP MoE route of one GlmLoopModel's SP prefill; built with the model."""

    def __init__(
        self,
        *,
        min_tokens: int,
        shared: str,
        op: Callable,
        rank_axis: str = "attn_tp",
        shared_in_op: bool = False,
        op_prequant: Optional[Callable] = None,
    ):
        self.min_tokens = min_tokens
        self.shared = shared
        self._op = op
        # The op variant for rows the fused norm already quantized, or None.
        self._op_prequant = op_prequant
        # The replicated shared expert's output goes into the op (_OpKey.shared_rows).
        self.shared_in_op = shared_in_op
        # The rank axis that is this rank's mesh position: the attention-TP rank
        # under SP, the attention-DP rank under attention DP.
        self._rank_axis = rank_axis

    def applies(self, num_tokens: int) -> bool:
        return num_tokens >= self.min_tokens

    def forward(self, mlp: "DeepseekV2MoE", rows: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the slot's MoE output (routed + shared) for its normed
        token shard ``rows`` [T/W, H]."""
        reason = _unsupported_reason(mlp)
        if reason is not None:
            # Raised while the forward is traced: an opted-in route that silently
            # fell back would make an A/B measure the wrong graph.
            raise RuntimeError(
                f"SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS: MoE layer "
                f"{mlp.layer_id} cannot take the fused EP route: {reason}"
            )
        from sglang.srt.layers.dp_attention import _rank_tensor
        from sglang.srt.runtime_context import get_context, get_parallel

        use_hybrid_rank = False
        if get_context().is_config_namespace_published("parallel"):
            parallel = get_parallel()
            use_hybrid_rank = (
                getattr(parallel, "attn_dp_size", 1) > 1
                and getattr(parallel, "attn_tp_size", 1) > 1
            )
        if use_hybrid_rank:
            rank_t = (
                _rank_tensor("attn_dp", rows.device) * parallel.attn_tp_size
                + _rank_tensor("attn_tp", rows.device)
            )
        else:
            rank_t = _rank_tensor(self._rank_axis, rows.device)
        experts = mlp.experts
        operands = [
            rows,
            mlp.gate(rows),
            experts.w13_weight,
            experts.w2_weight,
            experts.w13_weight_scale,
            experts.w2_weight_scale,
            mlp.gate.e_score_correction_bias.float(),
            rank_t.to(torch.int32).reshape(1, 1),
        ]
        if self.shared == SHARED_TP:
            operands += _shared_tp_operands(mlp)
        if self.shared_in_op:
            operands.append(getattr(mlp, REPLICATED_SHARED_ATTR)(rows))
            stashed = None
            if self._op_prequant is not None:
                from sglang_tpu.fp8_linear import _stashed_quantized_input

                stashed = _stashed_quantized_input(rows, torch.float8_e4m3fn)
            if stashed is not None:
                operands[0] = stashed[0]
                return self._op_prequant(*operands, stashed[1])
            return self._op(*operands)
        out = self._op(*operands)
        if self.shared == SHARED_REPLICATED:
            out = out + getattr(mlp, REPLICATED_SHARED_ATTR)(rows)
        return out


def _ineligible_reason(model) -> Optional[str]:
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.moe_ep_size != parallel.tp_size or parallel.moe_tp_size != 1:
        return (
            f"EP {parallel.moe_ep_size} x expert-TP {parallel.moe_tp_size} is not "
            f"EP over the whole TP group of {parallel.tp_size}"
        )
    # The kernel addresses expert owners by mesh position (= TP rank under SP).
    if parallel.moe_ep_rank != parallel.tp_rank:
        return "EP rank differs from TP rank"
    if next(_moe_slots(model), None) is None:
        return "no MoE slots"
    return None


def attach_replicated_shared_experts(model) -> None:
    """Give every MoE slot a full (TP 1) copy of its shared expert.

    Loop slots that share a cycle-0 slot's parameters share its copy too, as a plain
    attribute, so only the slots whose weights the checkpoint supplies own one.
    ``with_replicated_shared_weights`` feeds the copies their checkpoint tensors.
    """
    from sglang.srt.models.deepseek_v2 import DeepseekV2MLP

    alias_of = dict(model.loop_layout.alias_pairs)
    copies: dict = {}
    for slot, layer in _moe_slots(model):
        mlp = layer.mlp
        source = alias_of.get(slot)
        if source is not None:
            continue
        shared = mlp.shared_experts
        copies[slot] = DeepseekV2MLP(
            hidden_size=shared.gate_up_proj.input_size,
            intermediate_size=shared.down_proj.input_size,
            hidden_act="silu",
            quant_config=shared.gate_up_proj.quant_method.quant_config,
            reduce_results=False,
            prefix=f"model.layers.{slot}.mlp.{REPLICATED_SHARED_ATTR}",
            tp_rank=0,
            tp_size=1,
        )
        setattr(mlp, REPLICATED_SHARED_ATTR, copies[slot])
    for slot, layer in _moe_slots(model):
        source = alias_of.get(slot)
        if source is not None:
            # Not registered: the alias slot's parameter tree stays the source's.
            object.__setattr__(layer.mlp, REPLICATED_SHARED_ATTR, copies[source])


def loads_replicated_shared_experts(model) -> bool:
    """Whether ``model`` (a GlmLoopModel, or None) carries replicated shared experts."""
    if model is None:
        return False
    sp = model.prefill_sp
    if sp is not None and (getattr(sp, "fp8_ffn_ag", False) or getattr(sp, "local_attn", False)):
        return True
    fused = model.token_local_moe if sp is None else sp.fused_moe
    return fused is not None and fused.shared == SHARED_REPLICATED


def with_replicated_shared_weights(
    weights: Iterable[Tuple[str, object]],
    include_shared: bool = True,
    include_local_attn: bool = False,
) -> Iterator[Tuple[str, object]]:
    """Repeat shared-expert and/or local-attn checkpoint tensors under their replicated names."""
    for name, tensor in weights:
        yield name, tensor
        if include_shared and _SHARED_NAME in name:
            yield name.replace(_SHARED_NAME, _REPLICATED_NAME), tensor
        if include_local_attn and ".self_attn.q_b_proj." in name:
            yield name.replace(".self_attn.q_b_proj.", ".self_attn.q_b_proj_replicated."), tensor
        elif include_local_attn and ".self_attn.o_proj." in name:
            yield name.replace(".self_attn.o_proj.", ".self_attn.o_proj_replicated."), tensor


def build_fused_moe(model, *, world: int) -> Optional[GlmLoopFusedMoe]:
    """The fused MoE route for ``model``'s SP prefill, or None when it is off."""
    min_tokens = tpu_envs.SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS.get()
    if min_tokens <= 0:
        return None
    shared = tpu_envs.SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED.get()
    if shared not in _SHARED_PLANS:
        raise ValueError(
            f"SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED={shared!r}: expected one "
            f"of {_SHARED_PLANS}"
        )
    reason = _ineligible_reason(model)
    if reason is not None:
        logger.warning(
            "SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS=%d ignored: %s",
            min_tokens,
            reason,
        )
        return None
    _, first = next(_moe_slots(model))
    if shared == SHARED_REPLICATED:
        attach_replicated_shared_experts(model)
    shared_in_op = (
        shared == SHARED_REPLICATED
        and tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_SHARED_IN_OP.get()
    )
    key = _OpKey(
        world=world,
        topk=first.mlp.topk.topk_config.top_k,
        routed_scaling_factor=float(first.mlp.routed_scaling_factor),
        shared_tp=shared == SHARED_TP,
        shared_rows=shared_in_op,
        combine_fuse_scales=(
            tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_COMBINE_SCALES.get()
        ),
        gather_device_order=(
            tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_GATHER_DEVICE_ORDER.get()
        ),
    )
    prequant = (
        shared_in_op
        and tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_PREQUANT_ROWS.get()
    )
    logger.info(
        "GLM LoopLM fused EP MoE on SP prefill batches of >= %d tokens, shared "
        "expert %s%s",
        min_tokens,
        shared,
        " (added in the op)" if shared_in_op else "",
    )
    # Built here: the op registry takes a lock, which traced code cannot.
    return GlmLoopFusedMoe(
        min_tokens=min_tokens,
        shared=shared,
        op=_build_op(key),
        shared_in_op=shared_in_op,
        op_prequant=_build_op(key._replace(prequant_rows=True)) if prequant else None,
    )


# ===== Attention DP =====


class GlmLoopDpFusedMoe(GlmLoopFusedMoe):
    """The fused EP MoE route on each rank's own tokens under attention DP
    (``Glm5NextDecoderLayer.token_local_moe``)."""

    def applies(self, forward_batch) -> bool:
        """Static per compiled graph: forward mode and padded token count."""
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.state_capturer.routed_experts import (
            get_global_experts_capturer,
        )

        from sglang.srt.runtime_context import get_context, get_parallel

        attn_tp = (
            get_parallel().attn_tp_size
            if get_context().is_config_namespace_published("parallel")
            else 1
        )
        n_tok = forward_batch.input_ids.shape[0]
        return (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and not forward_batch.can_run_tbo
            # A routed-experts capture would see only this rank's rows.
            and get_global_experts_capturer() is None
            and n_tok % attn_tp == 0
            and (n_tok // attn_tp) >= self.min_tokens
        )

    def forward(self, mlp: "DeepseekV2MoE", rows: torch.Tensor) -> torch.Tensor:
        import torch.distributed as dist
        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang_tpu.rank_local import rank_slice, traced_rank

        parallel = (
            get_parallel()
            if get_context().is_config_namespace_published("parallel")
            else None
        )
        attn_tp = getattr(parallel, "attn_tp_size", 1) if parallel is not None else 1
        if attn_tp == 1:
            return super().forward(mlp, rows)
        t, h = rows.shape
        chunk = t // attn_tp
        g_rank = traced_rank(dist.get_rank())
        if g_rank is None:
            from sglang.srt.layers.dp_attention import _rank_tensor
            tp_rank = _rank_tensor("attn_tp", rows.device)
            g_rank = _rank_tensor("attn_dp", rows.device) * attn_tp + tp_rank
            local_rows = torch.index_select(rows.view(attn_tp, chunk, h), 0, tp_rank.reshape(1)).squeeze(0)
        else:
            tp_rank = g_rank % attn_tp
            local_rows = rank_slice(rows, dim=0, parts=attn_tp, rank=parallel.attn_tp_rank)
        global_rank = g_rank.to(torch.int32).reshape(1, 1)
        reason = _unsupported_reason(mlp)
        if reason is not None:
            raise RuntimeError(f"GlmLoopDpFusedMoe(attn_tp={attn_tp}) layer {mlp.layer_id}: {reason}")
        experts = mlp.experts
        operands = [
            local_rows,
            mlp.gate(local_rows),
            experts.w13_weight,
            experts.w2_weight,
            experts.w13_weight_scale,
            experts.w2_weight_scale,
            mlp.gate.e_score_correction_bias.float(),
            global_rank,
        ]
        if self.shared == SHARED_TP:
            operands += _shared_tp_operands(mlp)
        if self.shared_in_op:
            operands.append(getattr(mlp, REPLICATED_SHARED_ATTR)(local_rows))
            local_out = self._op(*operands)
        else:
            local_out = self._op(*operands)
            if self.shared == SHARED_REPLICATED:
                local_out = local_out + getattr(mlp, REPLICATED_SHARED_ATTR)(local_rows)
        return parallel.attn_tp_group.all_gather(local_out, dim=0)

def _dp_ineligible_reason(model) -> Optional[str]:
    import torch.distributed as dist

    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_dp_size <= 1 or parallel.attn_dp_size * parallel.attn_tp_size != parallel.tp_size:
        return (
            f"attention DP {parallel.attn_dp_size} x TP {parallel.attn_tp_size} != "
            f"{parallel.tp_size}"
        )
    if parallel.pp_size != 1:
        return "pipeline parallelism"
    # The kernel addresses peers by mesh position, which is the global rank.
    attn_tp_rank = getattr(parallel, "attn_tp_rank", 0)
    expected_rank = parallel.attn_dp_rank * parallel.attn_tp_size + attn_tp_rank
    if parallel.tp_size != dist.get_world_size() or expected_rank != dist.get_rank():
        return "the DPxTP group is not the whole world in rank order"
    if not get_moe_a2a_backend().is_none():
        return "a MoE all-to-all backend"
    return _ineligible_reason(model)


def build_dp_fused_moe(model) -> Optional[GlmLoopDpFusedMoe]:
    """The fused MoE route for ``model``'s attention-DP prefill, or None when off."""
    min_tokens = tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS.get()
    if min_tokens <= 0:
        return None
    shared = tpu_envs.SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED.get()
    if shared not in _SHARED_PLANS:
        raise ValueError(
            f"SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED={shared!r}: expected one "
            f"of {_SHARED_PLANS}"
        )
    reason = _dp_ineligible_reason(model)
    if reason is not None:
        logger.warning(
            "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS=%d ignored: %s",
            min_tokens,
            reason,
        )
        return None
    from sglang.srt.runtime_context import get_parallel

    _, first = next(_moe_slots(model))
    if shared == SHARED_REPLICATED:
        attach_replicated_shared_experts(model)
    shared_in_op = (
        shared == SHARED_REPLICATED
        and tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_SHARED_IN_OP.get()
    )
    key = _OpKey(
        world=get_parallel().tp_size,
        topk=first.mlp.topk.topk_config.top_k,
        routed_scaling_factor=float(first.mlp.routed_scaling_factor),
        shared_tp=shared == SHARED_TP,
        shared_rows=shared_in_op,
        combine_fuse_scales=(
            tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_COMBINE_SCALES.get()
        ),
        gather_device_order=(
            tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_GATHER_DEVICE_ORDER.get()
        ),
    )
    logger.info(
        "GLM LoopLM fused EP MoE on attention-DP EXTEND batches of >= %d tokens "
        "per rank, shared expert %s%s",
        min_tokens,
        shared,
        " (added in the op)" if shared_in_op else "",
    )
    prequant = (
        shared_in_op
        and tpu_envs.SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_PREQUANT_ROWS.get()
    )
    # Built here: the op registry takes a lock, which traced code cannot.
    return GlmLoopDpFusedMoe(
        min_tokens=min_tokens,
        shared=shared,
        op=_build_op(key),
        rank_axis="attn_dp",
        shared_in_op=shared_in_op,
        op_prequant=_build_op(key._replace(prequant_rows=True)) if prequant else None,
    )
