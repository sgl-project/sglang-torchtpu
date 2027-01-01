# SPDX-License-Identifier: Apache-2.0
"""GLM LoopLM sequence-parallel prefill (SGLANG_TPU_GLM_LOOP_PREFILL_SP_MIN_TOKENS).

An eligible EXTEND forward keeps the residual stream token-sharded over the TP
group: rank r owns rows ``[r * rows, (r + 1) * rows)`` of the T padded tokens,
the same rows as its DSA token-split window. Each slot carries its residual
shard and the previous stage's unreduced ``[T, hidden]`` output; a
reduce-scatter completes that sum onto the shard, where the residual add, the
norms and glm_loop's region-entry blend run. The attention projects its q / kv
latent on the shard and all-gathers the latent (``ShardAttentionInputs``); the
DSA indexer projects its keys and head weights on the shard and gathers them
(``gather_shard_rows``). The FFN all-gathers its normed input and returns its
unreduced output. The model all-gathers the final norm's output, so the logits
processor and the MTP draft see the same rows as without SP.

Not bit-exact with the all-reduce path: the reduce-scatter sums in another order,
and the per-row norm / quantization fusions and the qkv_a dot run on 1/TP of the
rows.
"""

from __future__ import annotations

import logging
from typing import Callable, NamedTuple, Optional

import torch

from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.dp_attention import _rank_tensor
from sglang.srt.layers.layer_boundary.adapters.attention import (
    AttentionInputs,
    get_attn_tp_context,
)
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import post_experts_reduction_group
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils.common import BumpAllocator
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.oneshot_collectives import (
    get_xla_all_gather_op,
    get_xla_reduce_scatter_op,
)

logger = logging.getLogger(__name__)

# XLA lowers a reduce-scatter whose per-rank rows are not a multiple of 128 to an
# all-reduce on tpu7x (measured on libtpu 0.0.50).
_RS_ROWS_MULTIPLE = 128


class PrefillSpPlan(NamedTuple):
    """One SP forward's static layout: ``rows`` of ``world * rows`` tokens per rank,
    and the XLA collectives over the TP world (oneshot_collectives.get_xla_*)."""

    world: int
    rows: int
    all_gather: Callable
    reduce_scatter: Callable
    # The MoE slots' fused EP route (glm_loop_fused_ep_moe.py), or None.
    fused_moe: Optional[object] = None
    fp8_ffn_ag: bool = False
    local_attn: bool = False


class SpCarry(NamedTuple):
    """What a slot hands the next one under SP.

    ``residual`` [rows, hidden] is this rank's residual rows. ``pending`` is the
    last stage's unreduced [world * rows, hidden] output, or None once the
    residual already holds it (stack entry, region entry).
    """

    residual: torch.Tensor
    pending: Optional[torch.Tensor]
    # ``pending`` is already this rank's [rows, hidden] of the sum (a fused MoE's
    # output) rather than a full-row partial.
    pending_is_rows: bool = False


# ===== Collectives over the TP world, in this rank's row order =====
# XLA collectives emitted through JAX ops, as the DSA token split's all-to-all:
# GroupCoordinator's all_gather_into_tensor into a fresh buffer has returned wrong
# rows inside a compiled forward on this stack (attention_pallas_rpa_dcp.py).


def reduce_scatter_rows(partial: torch.Tensor, plan: PrefillSpPlan) -> torch.Tensor:
    """This rank's rows of the TP sum of ``partial`` [world * rows, ...]."""
    return plan.reduce_scatter(partial.contiguous())


def all_gather_rows(shard: torch.Tensor, plan: PrefillSpPlan) -> torch.Tensor:
    """Every rank's ``shard`` [rows, ...] in rank order: [world * rows, ...]."""
    return plan.all_gather(shard.contiguous())


def own_rows(full: torch.Tensor, plan: PrefillSpPlan) -> torch.Tensor:
    """This rank's rows of a replicated [world * rows, ...] tensor.

    The rank enters as a device tensor: --use-spmd-compile ships one rank's
    executable to every rank, so a Python-int rank would pick rank 0's rows.
    """
    rank = _rank_tensor("attn_tp", full.device).reshape(1)
    blocks = full.reshape(plan.world, plan.rows, *full.shape[1:])
    return blocks.index_select(0, rank).squeeze(0)


def gather_shard_rows(
    shard: torch.Tensor, *, num_tokens: int, others: tuple = ()
) -> tuple:
    """All-gather token shards of the same rows in one collective when they share
    a dtype (the indexer's keys and head weights): returns the gathered tensors."""
    parallel = get_parallel()
    world = getattr(parallel, "attn_tp_size", parallel.tp_size)
    if shard.shape[0] * world != num_tokens:
        raise RuntimeError(
            f"a sequence-parallel shard of {shard.shape[0]} rows does not tile "
            f"{num_tokens} tokens over {world} ranks"
        )
    all_gather = get_xla_all_gather_op(parallel.tp_size, world)
    tensors = (shard, *others)
    if all(t.dtype == shard.dtype for t in tensors):
        widths = [t.shape[-1] for t in tensors]
        packed = all_gather(torch.cat(tensors, dim=-1).contiguous())
        return tuple(packed.split(widths, dim=-1))
    return tuple(all_gather(t.contiguous()) for t in tensors)


# ===== Attention input =====


class ShardAttentionInputs(AttentionInputs):
    """An SP slot's attention input: this rank's normed rows. The q / kv latent
    is projected on them and all-gathered to every row; DSA's indexer reads the
    rows themselves (``gather_shard_rows``)."""

    def __init__(self, hidden_states, forward_batch, qkv_latent_func, plan):
        super().__init__(hidden_states, forward_batch, qkv_latent_func)
        self.plan = plan

    def fetch_qkv_latent(self):
        if self.qkv_latent_ is None:
            latent = self.qkv_latent_func(self.hidden_states_local, self.forward_batch)
            self.qkv_latent_ = all_gather_rows(latent, self.plan)
        return self.qkv_latent_

    def fetch_hidden_states(self):
        raise NotImplementedError(
            "sequence-parallel prefill keeps the attention input on the shard"
        )


# ===== One slot =====


def _pending_rows(carry: SpCarry, plan: PrefillSpPlan) -> torch.Tensor:
    """This rank's rows of the pending sum."""
    if carry.pending_is_rows:
        return carry.pending
    return reduce_scatter_rows(carry.pending, plan)


def _read_input(carry: SpCarry, norm, plan: PrefillSpPlan):
    """Complete the pending sum onto the shard, add it, and read with ``norm``."""
    if carry.pending is None:
        return norm(carry.residual), carry.residual
    return norm(_pending_rows(carry, plan), carry.residual)


def _fold(carry: SpCarry, plan: PrefillSpPlan) -> torch.Tensor:
    """The residual rows with the pending output added (residual_batch.fold)."""
    if carry.pending is None:
        return carry.residual
    return _pending_rows(carry, plan) + carry.residual


def _attention_local(
    layer,
    *,
    attn_input,
    plan,
    positions,
    forward_batch,
    prev_topk_indices,
):
    """Run MLA attention 100% locally on this rank's [rows, H] window using replicated
    q_b_proj, w_kc, w_vc, o_proj: ZERO pre/post all_to_all, ZERO o_proj reduce_scatter!"""
    attn = layer.self_attn
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    latent_local = attn.prepare_qkv_latent(attn_input, forward_batch)
    q_local, kv_local = latent_local.split(
        [attn.q_lora_rank, attn.kv_lora_rank + attn.qk_rope_head_dim], dim=-1
    )
    q_local = attn.q_a_layernorm(q_local)
    k_nope_local = attn.kv_a_layernorm(kv_local[..., : attn.kv_lora_rank])
    k_pe_local = kv_local[..., attn.kv_lora_rank :]

    pos_local = own_rows(positions, plan)
    cos_sin_local, rot = attn.rotary_emb.tpu_rope_tables(pos_local)
    cos_sin_local = cos_sin_local.to(q_local.dtype).contiguous()
    rot = rot.to(q_local.dtype).contiguous()
    rope_dim = attn.qk_rope_head_dim
    k_pe_local = (
        k_pe_local * cos_sin_local[:, :rope_dim]
        + torch.matmul(k_pe_local, rot) * cos_sin_local[:, rope_dim:]
    )

    run_indexer = attn.use_dsa and attn.should_run_indexer(prev_topk_indices)
    if run_indexer:
        packed = torch.cat([q_local, k_nope_local, k_pe_local], dim=-1)
        gathered = all_gather_rows(packed, plan)
        q_lora_all, k_nope_all, k_pe_all = gathered.split(
            [attn.q_lora_rank, attn.kv_lora_rank, rope_dim], dim=-1
        )
        topk_indices = attn.indexer(
            x=attn_input,
            q_lora=q_lora_all,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=attn.layer_id,
        )
    else:
        kv_all = all_gather_rows(torch.cat([k_nope_local, k_pe_local], dim=-1), plan)
        k_nope_all, k_pe_all = kv_all.split([attn.kv_lora_rank, rope_dim], dim=-1)
        topk_indices = prev_topk_indices

    # Local q_b_proj + absorbed w_kc + RoPE + pad->640 on [rows, 64, ...]
    q_b = attn.q_b_proj_replicated(q_local)[0]  # [rows, 64 * 192]
    q_window = backend._padded_query_op(
        q_b.contiguous(), attn.w_kc_rep.contiguous(), cos_sin_local, rot
    )  # [rows, 64, 640]

    window_out = backend.forward_mla_window_local(
        q_window=q_window,
        k_nope=k_nope_all.unsqueeze(1),
        k_rope=k_pe_all.unsqueeze(1),
        layer=attn.attn_mqa,
        forward_batch=forward_batch,
        topk_indices=topk_indices,
        rows=plan.rows,
    )  # [rows, 64, 512]

    # Local w_vc + o_proj -> [rows, 6144] directly on this rank's SP shard!
    v_out = (
        torch.bmm(window_out.transpose(0, 1), attn.w_vc_rep)
        .transpose(0, 1)
        .flatten(1, 2)
    )
    attn_out_local = attn.o_proj_replicated(v_out)[0]
    out_topk = topk_indices if (attn.loop_return_topk or attn.next_skip_topk) else None
    return attn_out_local, out_topk, True


def _attention(
    layer,
    *,
    attn_input,
    plan,
    positions,
    forward_batch,
    zero_allocator,
    prev_topk_indices,
):
    """Run the slot's attention on a shard input; returns (out, topk_indices, out_is_rows)."""
    attn = layer.self_attn
    if plan.local_attn:
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        if (
            hasattr(attn, "q_b_proj_replicated")
            and getattr(attn, "w_kc_rep", None) is not None
            and getattr(backend, "_window_op", None) is not None
            and getattr(backend, "_padded_query_op", None) is not None
            and getattr(backend, "mla_shards", 1) == 1
        ):
            return _attention_local(
                layer,
                attn_input=attn_input,
                plan=plan,
                positions=positions,
                forward_batch=forward_batch,
                prev_topk_indices=prev_topk_indices,
            )
    ctx = get_attn_tp_context()
    ctx.set_attn_inputs(
        ShardAttentionInputs(attn_input, forward_batch, attn.prepare_qkv_latent, plan)
    )
    out = attn(
        positions=positions,
        hidden_states=attn_input,
        forward_batch=forward_batch,
        zero_allocator=zero_allocator,
        prev_topk_indices=prev_topk_indices,
    )
    ctx.clear_attn_inputs()
    if isinstance(out, tuple):
        return out[0], out[1], False
    return out, None, False


def _route_shard(mlp, ffn_input: torch.Tensor, plan: PrefillSpPlan):
    """Route this rank's rows and all-gather the routes (ids and weights in one
    int32 gather), or None when routing reads token ids (hash or vision routing)
    and the MoE must route the gathered rows itself. TPU's prefill top-k is per
    row and ignores the padding count, so this equals routing every row."""
    if mlp.is_hash or mlp.gate.e_score_correction_bias_vl is not None:
        return None
    local = mlp.route(
        ffn_input,
        None,
        input_ids_global=None,
        num_token_non_padded=None,
        use_vision_topk=False,
        dispatch_info=mlp._expert_location_dispatch_info(),
    )
    top_k = local.topk_ids.shape[1]
    words = torch.cat(
        [local.topk_ids.to(torch.int32), local.topk_weights.float().view(torch.int32)],
        dim=-1,
    )
    routes = all_gather_rows(words, plan)
    return StandardTopKOutput(
        topk_weights=routes[:, top_k:]
        .contiguous()
        .view(torch.float32)
        .to(local.topk_weights.dtype),
        topk_ids=routes[:, :top_k].to(local.topk_ids.dtype),
        router_logits=None,
    )


def _ffn(layer, *, ffn_input, plan, forward_batch, gemm_output_zero_allocator):
    """The slot's MoE or dense MLP: returns (output, whether it is already this
    rank's rows of the sum). The fused MoE route returns the rows; otherwise the
    FFN runs on every row of the all-gathered normed shard and returns its unreduced
    [world * rows, hidden] output. A MoE takes the routes of every rank's own rows."""
    if not layer.is_layer_sparse:
        return layer.mlp(all_gather_rows(ffn_input, plan), forward_batch, None), False
    if plan.fused_moe is not None:
        return plan.fused_moe.forward(layer.mlp, ffn_input), True
    topk_output = _route_shard(layer.mlp, ffn_input, plan)
    if (
        plan.fp8_ffn_ag
        and topk_output is not None
        and hasattr(layer.mlp, "shared_experts_replicated")
    ):
        from sglang_tpu.moe.pallas.fused_moe_op import (
            build_prequant_lhs_fp8_packed_op,
            fused_moe_prequant_call,
        )

        mlp = layer.mlp
        experts = mlp.experts
        shared_out = mlp.shared_experts_replicated(ffn_input)
        pq_local = build_prequant_lhs_fp8_packed_op()(ffn_input.contiguous())
        pq_all = all_gather_rows(pq_local, plan)
        block_quant = getattr(experts, "weight_block_size", None) is not None
        w1_scale = (
            experts.w13_weight_scale_inv if block_quant else experts.w13_weight_scale
        )
        w2_scale = (
            experts.w2_weight_scale_inv if block_quant else experts.w2_weight_scale
        )
        parallel = get_parallel()
        ep_size = parallel.moe_ep_size
        ep_rank = parallel.moe_ep_rank
        global_num_experts = experts.num_local_experts * ep_size if ep_size > 1 else 0
        expert_group_offset = ep_rank * experts.num_local_experts if ep_size > 1 else 0
        routed_out = fused_moe_prequant_call(
            prequant_packed=pq_all,
            w1=experts.w13_weight,
            w2=experts.w2_weight,
            topk_weights=topk_output.topk_weights.to(ffn_input.dtype),
            topk_ids=topk_output.topk_ids.to(torch.int32),
            topk=int(topk_output.topk_ids.shape[-1]),
            activation="silu",
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            global_num_experts=global_num_experts,
            expert_group_offset=expert_group_offset,
        )
        rs_out = reduce_scatter_rows(routed_out, plan)
        if not experts.should_fuse_routed_scaling_factor_in_topk:
            rs_out = rs_out * mlp.routed_scaling_factor
        return rs_out + shared_out, True
    rows = all_gather_rows(ffn_input, plan)
    out = layer.mlp(
        rows, forward_batch, gemm_output_zero_allocator, topk_output=topk_output
    )
    return out, False


def forward_layer(
    layer,
    *,
    plan: PrefillSpPlan,
    positions: torch.Tensor,
    carry: SpCarry,
    forward_batch: ForwardBatch,
    zero_allocator,
    gemm_output_zero_allocator,
    prev_topk_indices: Optional[torch.Tensor],
):
    """One GlmLoopDecoderLayer slot under SP: returns (SpCarry, Top-K handoff)."""
    if layer.loop_region_entry:
        carry = SpCarry(layer.open_region(_fold(carry, plan)), None)
    attended_topk = layer.loop_slot.before(prev_topk_indices)
    attn_input, residual = _read_input(carry, layer.input_layernorm, plan)
    attn_out, topk_indices, attn_is_rows = _attention(
        layer,
        attn_input=attn_input,
        plan=plan,
        positions=positions,
        forward_batch=forward_batch,
        zero_allocator=zero_allocator,
        prev_topk_indices=attended_topk,
    )
    ffn_input, residual = layer.post_attention_layernorm(
        attn_out if attn_is_rows else reduce_scatter_rows(attn_out, plan), residual
    )
    ffn_out, ffn_out_is_rows = _ffn(
        layer,
        ffn_input=ffn_input,
        plan=plan,
        forward_batch=forward_batch,
        gemm_output_zero_allocator=gemm_output_zero_allocator,
    )
    return SpCarry(residual, ffn_out, ffn_out_is_rows), layer.loop_slot.after(
        topk_indices, forward_batch
    )


# ===== The model =====


def forward_model(
    model,
    *,
    plan: PrefillSpPlan,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    input_embeds: Optional[torch.Tensor],
) -> torch.Tensor:
    """GlmLoopModel's layer stack under SP; returns the final norm's output on
    every row, [world * rows, hidden], as the ordinary forward does."""
    hidden = model.embed_tokens(input_ids) if input_embeds is None else input_embeds
    carry = SpCarry(own_rows(hidden, plan), None)
    zero_allocator = BumpAllocator(
        buffer_size=(model.end_layer - model.start_layer) * 2,
        dtype=torch.float32,
        device=hidden.device,
    )
    recorder = get_global_expert_distribution_recorder()
    topk_indices = None
    for i in range(model.start_layer, model.end_layer):
        with recorder.with_current_layer(i):
            carry, topk_indices = forward_layer(
                model.layers[i],
                plan=plan,
                positions=positions,
                carry=carry,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                gemm_output_zero_allocator=None,
                prev_topk_indices=topk_indices,
            )
    hidden, _ = _read_input(carry, model.norm, plan)
    return all_gather_rows(hidden, plan)


# ===== Eligibility =====


class GlmLoopPrefillSp:
    """Which forwards of one GlmLoopModel run SP; built once with the model."""

    def __init__(
        self,
        *,
        min_tokens: int,
        world: int,
        all_gather: Callable,
        reduce_scatter: Callable,
        fused_moe=None,
        fp8_ffn_ag: bool = False,
        local_attn: bool = False,
    ):
        self.min_tokens = min_tokens
        self.world = world
        self._all_gather = all_gather
        self._reduce_scatter = reduce_scatter
        self.fused_moe = fused_moe
        self.fp8_ffn_ag = fp8_ffn_ag
        self.local_attn = local_attn

    def plan_for(
        self, forward_batch: ForwardBatch, *, num_tokens: int, captures_aux: bool
    ) -> Optional[PrefillSpPlan]:
        """The SP layout of this forward, or None to run the ordinary path. Static
        per compiled graph: forward mode, padded token count and capture."""
        if (
            forward_batch.forward_mode != ForwardMode.EXTEND
            or forward_batch.can_run_tbo
            or captures_aux
            # A routed-experts capture would see only this rank's rows.
            or get_global_experts_capturer() is not None
            or num_tokens < self.min_tokens
            or num_tokens % (self.world * _RS_ROWS_MULTIPLE)
        ):
            return None
        fused_moe = self.fused_moe
        if fused_moe is not None and not fused_moe.applies(num_tokens):
            fused_moe = None
        return PrefillSpPlan(
            self.world,
            num_tokens // self.world,
            self._all_gather,
            self._reduce_scatter,
            fused_moe,
            self.fp8_ffn_ag and fused_moe is None,
            self.local_attn,
        )

    def forward(self, model, **kwargs) -> torch.Tensor:
        return forward_model(model, **kwargs)


def _ineligible_reason(model) -> Optional[str]:
    parallel = get_parallel()
    if parallel.tp_size <= 1:
        return "TP size 1"
    if (
        parallel.attn_tp_size <= 1
        or parallel.attn_dp_size * parallel.attn_tp_size != parallel.tp_size
    ):
        return "attention DP x TP does not tile the TP group"
    if parallel.pp_size != 1:
        return "pipeline parallelism"
    import torch.distributed as dist

    expected_rank = (
        parallel.attn_dp_rank * parallel.attn_tp_size + parallel.attn_tp_rank
    )
    if parallel.tp_size != dist.get_world_size() or expected_rank != dist.get_rank():
        return "the DPxTP group is not the whole world in rank order"
    if not get_moe_a2a_backend().is_none():
        return "a MoE all-to-all backend"
    if (
        parallel.attn_dp_size == 1
        and post_experts_reduction_group() is not parallel.tp_group
    ):
        return "the MoE output is not summed over the TP group in one all-reduce"
    for layer in model.layers:
        if layer.is_linear_attn or layer.self_attn.q_lora_rank is None:
            return f"slot {layer.layer_id} is not MLA with a q latent"
    return None


def _prefill_sp_min_tokens(attn_tp: int) -> int:
    """Heuristic token threshold for sequence-parallel prefill (0 = off).

    SP pays at attn_tp >= 4 when SparseCore reduce-scatter offload is available;
    smaller attn_tp (e.g. DP8xTP2 or DP16xTP1) stays on the non-SP path.
    """
    import os

    if attn_tp < 4:
        return 0
    libtpu_args = os.environ.get("LIBTPU_INIT_ARGS", "").split()
    if (
        "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"
        in libtpu_args
    ):
        return 0
    return 2048 if attn_tp >= 16 else 1024


def build_prefill_sp(model) -> Optional[GlmLoopPrefillSp]:
    """The model's SP switch, or None when SP is off or cannot run here."""
    parallel = get_parallel()
    total_world = parallel.tp_size
    attn_tp = getattr(parallel, "attn_tp_size", total_world)
    min_tokens = _prefill_sp_min_tokens(attn_tp)
    if min_tokens <= 0:
        return None
    reason = _ineligible_reason(model)
    if reason is not None:
        logger.debug("GLM LoopLM sequence-parallel prefill skipped: %s", reason)
        return None
    logger.info(
        "GLM LoopLM sequence-parallel prefill on for EXTEND batches of >= %d tokens "
        "(multiples of %d) over attn_tp=%d (world=%d)",
        min_tokens,
        attn_tp * _RS_ROWS_MULTIPLE,
        attn_tp,
        total_world,
    )
    from sglang_tpu.glm_loop_fused_ep_moe import (
        attach_replicated_shared_experts,
        build_fused_moe,
    )

    fused_moe = build_fused_moe(model, world=total_world)
    fp8_ffn_ag = fused_moe is None and tpu_envs.SGLANG_TPU_PREFILL_SP_FP8_FFN_AG.get()
    if fp8_ffn_ag:
        from sglang_tpu.moe.pallas.fused_moe_op import (
            _build_fused_moe_prequant_op,
            build_prequant_lhs_fp8_packed_op,
        )

        attach_replicated_shared_experts(model)
        build_prequant_lhs_fp8_packed_op()
        _build_fused_moe_prequant_op()
        logger.info(
            "GLM LoopLM prefill SP: enabled SGLANG_TPU_PREFILL_SP_FP8_FFN_AG=1 "
            "(local FP8 prequant + packed all_gather + replicated shared experts)"
        )
    local_attn = (
        attn_tp == total_world and tpu_envs.SGLANG_TPU_PREFILL_SP_LOCAL_ATTN.get()
    )
    if local_attn:
        attach_replicated_attn_weights(model)
        logger.info(
            "GLM LoopLM prefill SP: enabled SGLANG_TPU_PREFILL_SP_LOCAL_ATTN=1 "
            "(replicated q_b_proj + o_proj + w_kc/w_vc -> ZERO attn all_to_all & o_proj RS!)"
        )
    # Built here: the op registry takes a lock, which traced code cannot.
    return GlmLoopPrefillSp(
        min_tokens=min_tokens,
        world=attn_tp,
        all_gather=get_xla_all_gather_op(total_world, attn_tp),
        reduce_scatter=get_xla_reduce_scatter_op(total_world, attn_tp),
        fused_moe=fused_moe,
        fp8_ffn_ag=fp8_ffn_ag,
        local_attn=local_attn,
    )


def attach_replicated_attn_weights(model) -> None:
    """Attach TP=1 copies of q_b_proj and o_proj on each unique physical layer."""
    from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear

    alias_of = dict(model.loop_layout.alias_pairs)
    qb_copies = {}
    o_copies = {}
    for slot, layer in enumerate(model.layers):
        if slot in alias_of:
            continue
        attn = layer.self_attn
        qc = attn.o_proj.quant_method.quant_config
        qb_copies[slot] = ColumnParallelLinear(
            attn.q_lora_rank,
            attn.num_heads * attn.qk_head_dim,
            bias=False,
            quant_config=attn._get_q_b_proj_quant_config(qc),
            prefix=f"model.layers.{slot}.self_attn.q_b_proj_replicated",
            tp_rank=0,
            tp_size=1,
        )
        o_copies[slot] = RowParallelLinear(
            attn.num_heads * attn.v_head_dim,
            attn.hidden_size,
            bias=False,
            quant_config=qc,
            reduce_results=False,
            prefix=f"model.layers.{slot}.self_attn.o_proj_replicated",
            tp_rank=0,
            tp_size=1,
        )
        setattr(attn, "q_b_proj_replicated", qb_copies[slot])
        setattr(attn, "o_proj_replicated", o_copies[slot])
    for dst_slot, src_slot in model.loop_layout.alias_pairs:
        attn = model.layers[dst_slot].self_attn
        object.__setattr__(attn, "q_b_proj_replicated", qb_copies[src_slot])
        object.__setattr__(attn, "o_proj_replicated", o_copies[src_slot])


def gather_replicated_mla_absorb(layers, alias_pairs) -> None:
    """All-gather sharded w_kc / w_vc across attn_tp ONCE after postprocess."""
    import torch.distributed as dist

    if not len(layers) or not hasattr(layers[0].self_attn, "q_b_proj_replicated"):
        return
    parallel = get_parallel()
    world = parallel.attn_tp_size
    pg = parallel.attn_tp_group.device_group
    alias_of = dict(alias_pairs)
    for slot, layer in enumerate(layers):
        if slot in alias_of:
            continue
        attn = layer.self_attn
        kc = attn.w_kc.contiguous()
        vc = attn.w_vc.contiguous()
        kc_list = [torch.empty_like(kc) for _ in range(world)]
        vc_list = [torch.empty_like(vc) for _ in range(world)]
        dist.all_gather(kc_list, kc, group=pg)
        dist.all_gather(vc_list, vc, group=pg)
        attn.w_kc_rep = torch.cat(kc_list, dim=0).contiguous()
        attn.w_vc_rep = torch.cat(vc_list, dim=0).contiguous()
    for dst_slot, src_slot in alias_pairs:
        dst_attn = layers[dst_slot].self_attn
        src_attn = layers[src_slot].self_attn
        dst_attn.w_kc_rep = src_attn.w_kc_rep
        dst_attn.w_vc_rep = src_attn.w_vc_rep
    torch.accelerator.synchronize()
    logger.info(
        "GLM LoopLM prefill SP: gathered w_kc_rep / w_vc_rep across attn_tp=%d", world
    )
