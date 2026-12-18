# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 DSpark draft on TPU: the model-side pieces the hooks install.

The draft is the checkpoint's three ``mtp.*`` MoE stages
(``DeepseekV4ForCausalLMDSpark``), every stage a ratio-0 CSA2 SWA layer, as in
vllm-torchtpu ``models/vllm/deepseek_v41/v2/dspark.py``:

- attention: the backend's ``prepare_mqa_qkv`` (q norm, RoPE, kv norm + RoPE)
  and its non-causal block attention; CSA2 already inverse-rotates the output,
  so only ``wo_a`` / ``wo_b`` remain.
- draft tokens: greedy Markov chain in the draft graph,
  ``z_j = lm_head(norm(h_j)) + markov_w2(markov_w1(d_{j-1}))``, ``d_0`` the anchor.
- base logits: this rank's full-vocab rows (no TP gather) at attention TP 1,
  through the vocab-parallel head when the target's head is split.
- context KV: ``main_norm(main_proj(target aux hidden))`` projected by each
  stage's ``wkv``, kv-normed, RoPE'd and published into the stage's SWA pages.
"""

from __future__ import annotations

import logging

import torch

from sglang_tpu.models.deepseek_v41.attention_backend import apply_rope

# Set on the draft model by TpuBlockSpecWorker under
# SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS (draft_verify_tokens.mark).
EMITS_VERIFY_TOKENS_ATTR = "_dsv41_draft_emits_verify_tokens"

logger = logging.getLogger(__name__)


def serves_dspark_draft() -> bool:
    """Whether the forward runs on the CSA2 backend these draft pieces call into."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

    return isinstance(get_attn_backend(), DSV41TPUAttnBackend)


def dspark_attention_forward(attn, positions, hidden_states, forward_batch):
    """``DSparkAttention.forward`` on the V4.1 TPU backend."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    q_lora, _ = attn.wq_a(hidden_states)
    _, q, kv = backend.prepare_mqa_qkv(attn, hidden_states, q_lora, None, positions)
    o = backend.forward(
        q,
        kv,
        kv,
        attn.attn,
        forward_batch,
        save_kv_cache=False,
        compress_ratio=0,
        attn_sink=attn._local_attn_sink(),
    )
    return project_draft_output(attn, o, forward_batch)


def project_draft_output(attn, o: torch.Tensor, forward_batch) -> torch.Tensor:
    """The draft attention's grouped o-projection (wo_a per local group, then
    wo_b, whose RowParallelLinear reduces the attention-TP partials)."""
    o = o[:, : attn.n_local_heads]
    from sglang_tpu.models.deepseek_v41 import output_projection

    if output_projection.is_prepared(attn):
        return output_projection.project_draft(attn, o, forward_batch)
    num_tokens = o.shape[0]
    groups = attn.n_local_groups
    o = o.reshape(num_tokens, groups, -1)
    wo_a = attn.wo_a.weight.view(groups, attn.o_lora_rank, -1)
    o = torch.einsum("tgd,grd->tgr", o, wo_a)
    out, _ = attn.wo_b(o.reshape(num_tokens, -1))
    return out


def tpu_compute_base_logits(
    model, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``compute_base_logits`` of a full-vocab head: this rank's rows, no gather.

    Under attention DP the target lm_head shards over the attention-TP group;
    at attention TP 1 every rank holds the full vocab for its own rows. Core's
    gather_and_crop_vocab gathers over the full TP group instead, so cropping
    keeps TP rank 0's logits on every rank.
    """
    from sglang.srt.models.dspark import project_through_lm_head
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import (
        VocabParallelLMHead,
        vocab_parallel_logits,
    )

    lm_head = model.lm_head
    x_post_hc = model.collapse_hc_head(x)
    x = model.stages[-1].norm(x_post_hc)
    if isinstance(lm_head, VocabParallelLMHead):
        if model._use_fp32_lm_head:
            raise ValueError(
                "SGLANG_DSPARK_FP32_LM_HEAD needs the whole LM head; unset "
                "SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD"
            )
        from sglang_tpu.envs import envs as tpu_envs

        bf16 = (
            not tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.get()
            or tpu_envs.SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS.get()
        )
        return vocab_parallel_logits(lm_head, x, bf16=bf16), x_post_hc
    weight = lm_head.weight
    # As core _logits_from_x_post_hc: SGLANG_DSPARK_FP32_LM_HEAD projects in fp32.
    if model._use_fp32_lm_head and weight.is_floating_point():
        logits = torch.nn.functional.linear(x.float(), weight.float())
    else:
        logits = project_through_lm_head(x, lm_head)
    return logits[..., : int(lm_head.org_vocab_size)], x_post_hc


def greedy_markov_drafts(
    model,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    width: int,
    live: torch.Tensor | None = None,
) -> torch.Tensor:
    """[bs, gamma] greedy drafts from the [bs * width, H] block hidden: int64,
    or int32 under SGLANG_TPU_DSV41_EAGER_INT32_INPUTS (the carried dtype).

    The Markov embedding is a one-hot matmul instead of a gather: an unsharded
    BF16 table gathered inside the TP1/DP8 compiled graph returns wrong rows,
    with int32 and int64 ids alike (DeepseekV4DecoderTpuCompilePolicy). With one
    1.0 per row it is exact.

    ``live`` ([bs] bool) reaches only the sharded drafts (MARKOV_LIVE_ROWS).
    """
    gamma = model.gamma
    hidden = hidden_states.view(-1, width, hidden_states.shape[-1])
    bs = hidden.shape[0]
    draft_hidden = hidden if model.sample_from_anchor else hidden[:, 1:]
    head = model.markov_head
    vocab = head.vocab_size
    prev = input_ids.view(bs, width)[:, 0].to(torch.int32)
    from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype
    from sglang_tpu.models.deepseek_v41 import markov_shard

    out_dtype = spec_int_dtype()

    rows = draft_hidden.reshape(bs * gamma, -1)
    if markov_shard.applies(model, bs):
        normed = model.stages[-1].norm(model.collapse_hc_head(rows))
        return markov_shard.sharded_drafts(
            model, normed, prev, out_dtype=out_dtype, live=live
        )
    base_logits, _ = model.compute_base_logits(rows)
    base_logits = base_logits[..., :vocab].float().view(bs, gamma, vocab)
    w1 = head.markov_w1.weight[:vocab]
    w2 = head.markov_w2.weight[:vocab]
    ids = torch.arange(vocab, device=hidden.device, dtype=torch.int32)
    drafts = []
    for step in range(gamma):
        one_hot = (prev.unsqueeze(-1) == ids).to(w1.dtype)
        latent = one_hot @ w1
        bias = (latent.to(w2.dtype) @ w2.T).float()
        prev = torch.argmax(base_logits[:, step] + bias, dim=-1).to(torch.int32)
        drafts.append(prev)
    return torch.stack(drafts, dim=1).to(out_dtype)


def shifted_draft_forward(model, input_ids, positions, forward_batch, input_embeds):
    """Run the eligible TPU draft path with mHC state shared between stages."""
    from sglang.kernels.ops.layernorm.mhc import mhc_combine
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang_tpu.models.deepseek_v41.ops.mhc import run_draft_stages

    if input_embeds is None:
        x = model.forward_embed(input_ids)
    elif input_embeds.dim() == 2:
        x = model._expand_hc(input_embeds)
    else:
        x = input_embeds

    with get_global_expert_distribution_recorder().disable_this_region():
        residual, pre = run_draft_stages(model.stages, positions, x, forward_batch)
    hidden = mhc_combine(residual.flatten(1), pre, model.hc_mult, residual.dtype)
    return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)


def _block_live_rows(forward_batch) -> torch.Tensor | None:
    """[bs] live rows of a block draft forward under MARKOV_LIVE_ROWS, else None:
    forward_draft_rows plans live rows as width-token extends and padded rows as
    zero-length ones (extend_seq_lens = live * width)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS.get():
        return None
    if not forward_batch.forward_mode.is_target_verify():
        return None
    lens = getattr(forward_batch, "extend_seq_lens", None)
    if not isinstance(lens, torch.Tensor) or lens.shape[0] != forward_batch.batch_size:
        return None
    return lens > 0


def dspark_forward(original, model, input_ids, positions, forward_batch, *args, **kw):
    """``DeepseekV4ForCausalLMDSpark.forward`` plus the in-graph greedy drafts
    TpuBlockSpecWorker reads from ``next_draft_tokens``; with
    SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS (the worker marks the model) a
    traced block draft also returns the verify tokens (draft_verify_tokens)."""
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.get():
        from sglang_tpu.models.deepseek_v41 import l2_draft_mk

        input_embeds = args[0] if args else kw.get("input_embeds")
        fused = l2_draft_mk.try_draft_forward(
            model,
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
        )
        if fused is not None:
            if getattr(model, EMITS_VERIFY_TOKENS_ATTR, False):
                from sglang_tpu.models.deepseek_v41 import draft_verify_tokens

                width = int(forward_batch.spec_info.draft_token_num)
                fused = draft_verify_tokens.attach(
                    fused,
                    input_ids,
                    fused.next_draft_tokens,
                    width=width,
                    forward_batch=forward_batch,
                )
            return fused
    out = original(model, input_ids, positions, forward_batch, *args, **kw)
    hidden = out.hidden_states
    if hidden is not None and hidden.numel():
        width = int(forward_batch.spec_info.draft_token_num)
        out.next_draft_tokens = greedy_markov_drafts(
            model, hidden, input_ids, width=width, live=_block_live_rows(forward_batch)
        )
        if getattr(model, EMITS_VERIFY_TOKENS_ATTR, False):
            from sglang_tpu.models.deepseek_v41 import draft_verify_tokens

            out = draft_verify_tokens.attach(
                out,
                input_ids,
                out.next_draft_tokens,
                width=width,
                forward_batch=forward_batch,
            )
    return out


def write_target_hidden_kv(
    model,
    *,
    main_hidden: torch.Tensor,
    swa_loc: torch.Tensor,
    positions: torch.Tensor,
    pool,
) -> None:
    """``write_target_hidden_kv`` into the CSA2 SWA pages; -1 in swa_loc skips a row."""
    from sglang_tpu.models.deepseek_v41.ops import csa2

    main_x = model.project_target_hidden(main_hidden)
    positions = positions.to(torch.int32)
    records = swa_loc.to(torch.int32)
    planned = _draft_kv_swa_plan(records)
    from sglang_tpu.models.deepseek_v41 import sc_wait_fills

    front = sc_wait_fills.active_commit_front()
    plans: dict = dict(front.swa_plans) if front is not None and front.swa_plans else {}
    for stage in model.stages:
        attn = stage.self_attn
        kv, _ = attn.wkv(main_x)
        kv = apply_rope(attn.kv_norm(kv), positions, attn.freqs_cis)
        pages = pool.get_swa_pages(attn.layer_id)
        if not planned:
            pages.copy_(csa2.publish_swa(pages, records, kv))
            continue
        # One plan per pages shape: every stage publishes the same records.
        shape = tuple(pages.shape)
        if shape not in plans:
            plans[shape] = csa2.swa_plan(pages, records)
        pages.copy_(csa2.publish_swa_planned(pages, plans[shape], kv))


_DRAFT_KV_PLAN_LOGGED: set = set()


def _draft_kv_swa_plan(records: torch.Tensor) -> bool:
    """SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN where it pays: with SWA_SC_PACK, for
    decode-sized publishes (<= paged_swa.SC_PACK_MAX_ROWS, outside the fused
    swa_pack buckets unless SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS sends them to the
    SC pack too). Flag off it reads nothing else."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN.get():
        return False
    from sglang_tpu.models.deepseek_v41.kernels.decode_preparation import (
        sc_pack_takes_bucket,
        swa_pack_tokens,
    )
    from sglang_tpu.models.deepseek_v41.kernels.paged_swa import SC_PACK_MAX_ROWS

    tokens = int(records.shape[0])
    sc_pack = bool(tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK.get())
    used = (
        sc_pack
        and tokens <= SC_PACK_MAX_ROWS
        and (tokens not in swa_pack_tokens() or sc_pack_takes_bucket(tokens))
    )
    # Logged where the direct tracer builds the program; skipped under Dynamo,
    # where a logger call would break the graph.
    is_dynamo_compiling = getattr(torch.compiler, "is_dynamo_compiling", None)
    if (
        not (is_dynamo_compiling is not None and is_dynamo_compiling())
        and (tokens, used) not in _DRAFT_KV_PLAN_LOGGED
    ):
        _DRAFT_KV_PLAN_LOGGED.add((tokens, used))
        logger.info(
            "[dsv41] site=draft_kv_swa_plan rows=%d sc_pack=%s used=%s",
            tokens,
            sc_pack,
            used,
        )
    return used
