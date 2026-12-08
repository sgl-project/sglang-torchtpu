# SPDX-License-Identifier: Apache-2.0
"""Inkling2's bundled MTP head as a TPU DSpark draft, on upstream's MTP model.

TPU changes: torch ops in place of upstream's Triton MTP ops, the lm_head fold
computed on the host (TPU has no f64), whole-vocab step logits (the TPU walk
samples full rows), context K/V through the TPU block-draft KV writer, and the
per-request f_rnn seed as one compiled op (SeededDsparkDraft).
"""

from __future__ import annotations

import torch

from sglang.srt.compilation.compiled_op import compiled_op
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.models import inkling2_mtp as upstream
from sglang.srt.models.dflash import DFlashAttention, DFlashDecoderLayer
from sglang_tpu.experimental.models.dspark import SeededDsparkDraft


def _mix_rmsnorm(targets, alpha, weight, eps):
    """RMSNorm(sum_t alpha[t] * targets[:, t]) in f32 for targets [rows, taps, hidden]."""
    mixed = (targets.float() * alpha.float()[None, :, None]).sum(1)
    inv_rms = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + eps)
    return (mixed * inv_rms * weight.float()).to(targets.dtype)


@compiled_op()
def _seed_f_rnn(
    f_rnn,
    fuse_alpha,
    norm_weight,
    target_hidden,
    last_rows,
    req_pool_indices,
    stride,
    *,
    eps,
):
    """f_rnn with request i's row set from target_hidden row i * stride + last_rows[i]."""
    num = req_pool_indices.shape[0]
    rows = torch.arange(num, device=last_rows.device) * stride + last_rows.clamp(min=0)
    targets = target_hidden.index_select(0, rows).view(num, fuse_alpha.shape[1], -1)
    features = _mix_rmsnorm(targets, fuse_alpha[-1].to(targets.dtype), norm_weight, eps)
    return f_rnn.index_copy(0, req_pool_indices.long(), features.to(f_rnn.dtype))


def _register_buffers(module: torch.nn.Module, *names: str) -> None:
    # Buffers, so direct_compile lifts them as graph inputs.
    for name in names:
        module.register_buffer(name, module.__dict__.pop(name), persistent=False)


class _TpuInkling2MTPHead(upstream.Inkling2MTPHead):
    def __init__(self, *args) -> None:
        super().__init__(*args)
        _register_buffers(self, "_fold_weight", "_fold_bias")

    @torch.no_grad()
    def refresh_fold(self, weight, multiplier):
        # Upstream's f64 fold, run on the host.
        projection = self.hidden_out.weight.cpu().double()
        bias = self.hidden_out.bias.cpu().double()
        for start in range(0, weight.shape[0], 4096):
            rows = slice(start, min(start + 4096, weight.shape[0]))
            head = weight[rows].cpu().double()
            folded_weight, folded_bias = head @ projection, head @ bias
            if multiplier:
                folded_weight /= multiplier
                folded_bias /= multiplier
            self._fold_weight[rows].copy_(folded_weight.to(self._fold_weight.dtype))
            self._fold_bias[rows].copy_(folded_bias.to(self._fold_bias.dtype))

    def _rnn_step(self, state, prev_tokens, hidden, f_rnn):
        # The eager torch ops upstream's rnn_inputs / rnn_gates kernels reproduce.
        prev = self.get_prev_embeddings(prev_tokens).to(state.dtype)
        inputs = torch.cat([state, prev, hidden, f_rnn], dim=-1)
        gate_raw, cand_raw, out_raw = self.rnn_proj(inputs).chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        state = gate * state + (1.0 - gate) * torch.tanh(cand_raw)
        return state, torch.tanh(out_raw)


class _TpuMtpAttention(DFlashAttention):
    """Context K/V through the context projections upstream attaches to each layer."""

    def kv_proj_only(self, hidden_states):
        kv, _ = self.kv_proj_ctx(hidden_states)
        return kv.split([self.kv_size, self.kv_size], dim=-1)

    def apply_k_norm(self, k):
        return self.k_norm_ctx(k.reshape(-1, self.head_dim)).view_as(k)


class _TpuMtpDecoderLayer(DFlashDecoderLayer):
    attention_cls = _TpuMtpAttention


# Named as upstream's: the model registry keys on the class name.
class Inkling2ForConditionalGenerationMTP(
    upstream.Inkling2ForConditionalGenerationMTP, SeededDsparkDraft
):
    decoder_layer_cls = _TpuMtpDecoderLayer

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        upstream_head = self.markov_head
        self.markov_head = _TpuInkling2MTPHead(
            config.padded_vocab_size,
            config.markov_rank,
            config.hidden_size,
            config.rms_norm_eps,
        )
        self.markov_head.step_softcap = upstream_head.step_softcap
        self.markov_head.step_vocab_limit = upstream_head.step_vocab_limit
        _register_buffers(self, "_fuse_alpha", "_f_rnn_buf")

    def attach_shared_modules(self, *, embed_tokens, lm_head):
        # Upstream's, without the vocab shard: the TPU walk samples whole-vocab rows.
        if should_apply_lm_head_quant_method(lm_head, lm_head.quant_method):
            raise ValueError("Inkling2 MTP requires an unquantized target LM head")
        self.embed_tokens, self.lm_head = embed_tokens, lm_head
        self.markov_head.attach_fold(lm_head.weight, self.logits_mup_width_multiplier)
        self.markov_head._gather_logits = self._gather_logits
        self.markov_head._get_staged_f = lambda: self._f_rnn_rows

    def _mix_norm(self, targets, row, norm):
        alpha = self._fuse_alpha[row].to(targets.dtype)
        return _mix_rmsnorm(targets, alpha, norm.weight, norm.variance_epsilon)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        try:
            return super().forward(
                input_ids, positions, forward_batch, input_embeds, **kwargs
            )
        finally:
            # A traced tensor left here would be lifted by a later direct compile.
            self._f_rnn_rows = None

    def project_target_hidden(self, target_hidden):
        # Each layer mixes the raw features itself (prepare_context_hidden_for_kv).
        return target_hidden

    def prepare_context_hidden_for_kv(self, layer, ctx_hidden):
        layer_id = next(i for i, other in enumerate(self.layers) if other is layer)
        targets = ctx_hidden.view(
            ctx_hidden.shape[0], self.num_context_features, self.config.hidden_size
        )
        return self._mix_norm(targets, layer_id, layer.dflare_norm)

    def seed_propose_state(self, *, target_hidden, last_rows, stride, req_pool_indices):
        norm = self.markov_head.dflare_norm
        self._f_rnn_buf.copy_(
            _seed_f_rnn(
                self._f_rnn_buf,
                self._fuse_alpha,
                norm.weight,
                target_hidden,
                last_rows,
                req_pool_indices,
                stride,
                eps=norm.variance_epsilon,
            )
        )

    def stage_propose_rows(self, req_pool_indices):
        self._f_rnn_rows = (
            None
            if req_pool_indices is None
            else self._f_rnn_buf.index_select(0, req_pool_indices.long())
        )


EntryClass = Inkling2ForConditionalGenerationMTP
