# SPDX-License-Identifier: Apache-2.0
"""Test support for test_dsv41_l2_sp_prefill.py: one Layout-2 prefill chunk through
a 6-layer stack on 8 CPU ranks (gloo), today's TP8 path against the
sequence-parallel path of models/deepseek_v41/sp_prefill.py.

``python dsv41_l2_sp_prefill_cpu.py '{"ring": "exact"}'`` prints ``RESULTS{json}``:
per compared tensor the max abs / rel L2 difference of SP against TP8 and whether
they are bitwise equal, and whether every rank's copy of each pool is identical.

What runs for real: sp_prefill's hooks (forward_layers, forward_layer,
attention_forward, moe_forward) around the stack, its narrowed metadata, state
narrowing / gathering, SWA publish, CSA2 call, o-proj group sum and MoE
reduce-scatter; DSV41TPUAttnBackend's own forward_low_ratio_sources,
_compress_and_publish (ratio 1), _select, _swa_metadata, _publish_swa,
_attention, _attend_main and _attention_cos_sin; the production
``prepare_swa_metadata`` (JAX, ops/csa2._swa_metadata_for) for every SWA window;
the load-time shard gather (build_layer_copies over gloo); deepseek_v4_mhc's
HcState. What is replaced: the TPU ops (csa2 attention / publish / main-KV
publish, the indexer's top-k and index-K write) by float64 reference ops that
read the pools through the same metadata (attention through ``swa_meta`` as
csa2 does: column = (key position - meta[b, 0]) // 64, page = meta[b, 2 + col]);
the FP8 linear by its per-row FP8 math in float64; the layers' mHC by a
row-local stand-in with the same state fields (residual, pre, normed input,
stats); the MoE by a 16-expert EP8 + TP8-shared MoE.

The stack (late_layer_start 4, DSpark captures 2 and 5, Engram before 3):
L0 ratio 1 kv/index source (compressor, indexer, gathers its group's records),
L1 ratio 1 plain (reads L0's gathered records), L2-L5 ratio 0 (SWA only). L4-L5
run at full rows on both paths. Requests straddle the 32-row rank blocks, one has
a 1000-token cached prefix and a folded-replay floor (swa_minimum 950), rows
230-255 are padding.

``ring``: "exact" sums the reduce-scatter in rank order in f32 (as the reference
all-reduce does: SP must then be bitwise equal to TP8); "bf16" rounds the running
sum to bf16 after each ring hop, as sp_collectives.ring_reduce_scatter does on TPU.
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_cpu_ci(*_args, **_kwargs):
        return None


# Every .py under test/registered/ must carry a registration; the test that runs
# this script (test_dsv41_l2_sp_prefill.py) registers the real row.
register_cpu_ci(est_time=0, suite="base-a-test-cpu", disabled="helper module, no tests")

W = 8
T = 256  # the chunk (sp_prefill.ROWS is patched to it): 32 rows per rank
HID, MULT, HEADS, D, QL, OL = 128, 4, 16, 128, 64, 32
NIDX, DK, TOPK = 4, 64, 16
EXPERTS, EINTER, SINTER = 16, 32, 64
LAYERS, STOP, CAPTURE, ENGRAM = 6, 4, (2, 5), (3,)
RATIOS = (1, 1, 0, 0, 0, 0)
# (cached prefix, extend rows, SWA floor) per request; rows 230-255 pad.
REQUESTS = ((300, 100, 0), (0, 90, 0), (1000, 40, 950))
VOCAB = 97
MAX_POS = 4096


def _f8(x):
    import torch

    return x.clamp(-448, 448).to(torch.float8_e4m3fn)


def fp8_linear(x, weight, weight_scale, bias=None):
    """apply_tpu_fp8_linear's math (per-row FP8 activations, f32 amax / 448 scale,
    per-channel weight scale) accumulated in float64, out in x's dtype.
    Also accepts pre-quantized ``(x_q, x_scale)`` tuples (bf16 out)."""
    import torch

    if isinstance(x, tuple):
        xq, xs = x
        out_shape = (*xq.shape[:-1], weight.shape[1])
        xq = xq.reshape(-1, xq.shape[-1])
        xs = xs.reshape(-1, 1).float()
        out_dtype = torch.bfloat16
    else:
        out_shape = (*x.shape[:-1], weight.shape[1])
        x2 = x.reshape(-1, x.shape[-1]).float()
        xs = torch.clamp(x2.abs().amax(1, keepdim=True) / 448.0, min=1e-12)
        xq = (x2 / xs).to(torch.float8_e4m3fn)
        out_dtype = x.dtype
    out = (xq.double() @ weight.double()) * xs.double()
    out = out * weight_scale.reshape(1, -1).double()
    out = out.to(out_dtype).reshape(out_shape)
    return out if bias is None else out + bias


def _rowquant_fp8_torch(x):
    """Exact match to sp_collectives.rowquant_fp8_local using JAX on CPU so
    CPU gloo tests match the TPU JAX op bit for bit."""
    import jax.numpy as jnp
    import numpy as np
    import torch

    from sglang_tpu.models.deepseek_v41 import sp_collectives as sc

    x_j = jnp.asarray(x.detach().to(torch.bfloat16).view(torch.uint16).numpy()).view(
        jnp.bfloat16
    )
    q_j, s_j = sc.rowquant_fp8_local(x_j)
    q_t = torch.from_numpy(np.asarray(q_j.view(jnp.uint8)).copy()).view(
        torch.float8_e4m3fn
    )
    s_t = torch.from_numpy(np.asarray(s_j).copy())
    return q_t, s_t


def build(rank, *, fp8_moe=False):
    """The stack, the backend, the batch: replicated tensors from one seed, each
    rank's TP shard sliced from the same full tensor."""
    import torch
    from torch import nn

    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    g = torch.Generator().manual_seed(1234)

    def rnd(*shape, std=1.0):
        return torch.randn(*shape, generator=g) * std

    class Linear64(nn.Module):
        """out = x @ w in float64, bf16 out; ``pair`` returns (out, None)."""

        def __init__(self, k, n, pair=True, std=None):
            super().__init__()
            self.weight = rnd(k, n, std=std or k**-0.5).to(torch.bfloat16)
            self.pair = pair

        def forward(self, x):
            out = (x.double() @ self.weight.double()).to(torch.bfloat16)
            return (out, None) if self.pair else out

    class RMSNorm64(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.weight = (1 + 0.1 * rnd(n)).to(torch.bfloat16)

        def forward(self, x):
            x64 = x.double()
            y = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + 1e-6)
            return (y * self.weight.double()).to(x.dtype if x.dtype != torch.float32 else torch.float32)

    class MQALayer(nn.Module):
        """Today's TP8 path for a DSv4.1 layer's attention, through the backend."""

        is_dsv41, use_mega_attention, fuse_wqa_wkv = True, False, True

        def __init__(self, layer_id, ratio):
            super().__init__()
            self.layer_id, self.compress_ratio = layer_id, ratio
            self.n_heads, self.n_local_heads, self.head_dim = HEADS, HEADS // W, D
            self.q_lora_rank, self.o_lora_rank, self.n_local_groups = QL, OL, 1
            self.wqkv_a = Linear64(HID, QL + D)
            self.q_norm, self.kv_norm = RMSNorm64(QL), RMSNorm64(D)
            local = slice(rank * HEADS // W * D, (rank + 1) * HEADS // W * D)
            wq_b, wq_b_s = _f8(rnd(QL, HEADS * D)), 0.02 + 0.01 * rnd(HEADS * D).abs()
            self.wq_b = SimpleNamespace(weight=wq_b[:, local].contiguous(), weight_scale=wq_b_s[local].contiguous())
            wa, sa = _f8(rnd(W, HEADS // W * D, OL)), 0.01 + 0.01 * rnd(W, OL).abs()
            self.dsv41_tp8_wa, self.dsv41_tp8_sa = wa[rank].contiguous(), sa[rank].contiguous()
            wb, sb = _f8(rnd(W, OL, HID)), 0.01 + 0.01 * rnd(W, HID).abs()
            self.wo_b = SimpleNamespace(weight=wb[rank].contiguous(), weight_scale=sb[rank].contiguous())
            self.attn_sink = rnd(HEADS).float()
            angles = torch.arange(MAX_POS)[:, None] * (10000.0 ** (-torch.arange(32) / 32))[None]
            self.freqs_cis = torch.polar(torch.ones(MAX_POS, 32), angles.float())
            self.attn_mqa = SimpleNamespace(layer_id=layer_id, scaling=D**-0.5, tp_q_head_num=HEADS // W, v_head_dim=D)
            self.compressor = self.indexer = None
            if layer_id == 0:
                self.compressor = SimpleNamespace(
                    wkv=SimpleNamespace(weight=rnd(D, HID, std=HID**-0.5).to(torch.bfloat16)),
                    norm=RMSNorm64(D),
                )
                self.indexer = SimpleNamespace(
                    owns_k=True, wk=Linear64(D, DK, pair=False), k_norm=RMSNorm64(DK),
                    wq_b=Linear64(QL, NIDX * DK), n_heads=NIDX, index_head_dim=DK,
                    head_weights_raw=Linear64(HID, NIDX, pair=False), head_weight_scale=0.5,
                    candidate_topk_blocks=0, candidate_block_size=0,
                    is_candidate_source=False, uses_candidates=False,
                )  # fmt: skip

        def forward(self, x, positions, forward_batch, x_quant=None, defer_all_reduce=False):
            backend = BACKEND[0]
            # prepare_mqa_qkv's registration; _attention reads the table through it.
            backend.rope_owners.setdefault(self.layer_id, self)
            rows = x.shape[0]
            qkv_a, _ = self.wqkv_a(x)
            q_lora = self.q_norm(qkv_a[..., :QL])
            kv = ab.apply_rope(self.kv_norm(qkv_a[..., QL:]), positions, self.freqs_cis)
            q = fp8_linear(q_lora, self.wq_b.weight, self.wq_b.weight_scale)
            q = ab.apply_rope(q.view(rows, self.n_local_heads, D), positions, self.freqs_cis)
            if self.compress_ratio in (1, 2) and (self.compressor or self.indexer):
                backend.forward_low_ratio_sources(
                    layer=self, x=x, q_lora=q_lora, positions=positions, forward_batch=forward_batch
                )
            local = slice(rank * self.n_local_heads, (rank + 1) * self.n_local_heads)
            o = backend._attention(
                q=q, k=kv, layer=self.attn_mqa, forward_batch=forward_batch,
                compress_ratio=self.compress_ratio, attn_sink=self.attn_sink[local],
            )  # fmt: skip
            a = fp8_linear(o.reshape(rows, -1), self.dsv41_tp8_wa, self.dsv41_tp8_sa)
            return all_reduce(fp8_linear(a, self.wo_b.weight, self.wo_b.weight_scale))

    class DeepseekV2MoE(nn.Module):
        """EP8 routed experts (rank r: experts r and r + 8) + TP8 shared expert.
        When ``fp8_moe=True``, models the real Layout-2 serving MoE: local
        router (gate + topk), FP8-quantized routed experts (rowquant_fp8) with
        ``local_expert_moe.READY_ATTR=True``, and FP8 shared expert
        ``gate_up_proj`` consuming ``pre_quant_input`` via ``forward_normal``."""

        reduce_results, _shared_expert_tp1, dp_local_forward = True, False, None
        routed_scaling_factor = 1.5
        num_fused_shared_experts = 0
        is_hash = False
        _fuse_shared_experts_inside_sbo = False

        def __init__(self):
            super().__init__()
            from sglang.srt.layers.moe.topk import StandardTopKOutput
            from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

            self.router = rnd(HID, EXPERTS, std=HID**-0.5).double()
            self.w1 = rnd(EXPERTS, HID, EINTER, std=HID**-0.5).double()
            self.w2 = rnd(EXPERTS, EINTER, HID, std=EINTER**-0.5).double()
            cols = slice(rank * SINTER // W, (rank + 1) * SINTER // W)
            self.s1 = rnd(HID, SINTER, std=HID**-0.5).double()[:, cols]
            self.s2 = rnd(SINTER, HID, std=SINTER**-0.5).double()[cols]
            self.fp8_moe = fp8_moe
            self.last_routed = None
            self.prequant_calls = 0
            if fp8_moe:
                s1_w = _f8(rnd(HID, SINTER))[:, cols].contiguous()
                s1_s = (0.01 + 0.01 * rnd(SINTER).abs())[cols].contiguous()
                self.gate_up_proj = SimpleNamespace(
                    weight=s1_w, weight_scale=s1_s, weight_block_size=None
                )
                self.shared_experts = SimpleNamespace(gate_up_proj=self.gate_up_proj)

                moe_self = self

                class _Gate:
                    e_score_correction_bias_vl = None

                    def __call__(self, x_in):
                        return (x_in.double() @ moe_self.router).float()

                class _TopK:
                    def routing_inputs(self):
                        return None, None

                    def __call__(self, x_in, logits, num_token_non_padded=None):
                        del x_in, num_token_non_padded
                        w_t, i_t = torch.softmax(logits.double(), -1).topk(2, -1)
                        return StandardTopKOutput(w_t.float(), i_t.int(), logits)

                class _Experts:
                    moe_runner_config = SimpleNamespace(inplace=False)
                    should_fuse_routed_scaling_factor_in_topk = False
                    quant_method = None

                    def __call__(self, hidden_states, topk_output, pre_quant_input=None):
                        if pre_quant_input is not None:
                            moe_self.prequant_calls += 1
                            xq, xs = pre_quant_input
                        else:
                            xq, xs = _rowquant_fp8_torch(hidden_states)
                        x_deq = xq.double() * xs.double()
                        w_bf16 = topk_output.topk_weights.to(torch.bfloat16).double()
                        ids_t = topk_output.topk_ids
                        out = torch.zeros_like(x_deq)
                        for e in (rank, rank + W):
                            w = (w_bf16 * (ids_t == e)).sum(-1, keepdim=True)
                            out += w * (
                                torch.nn.functional.silu(x_deq @ moe_self.w1[e])
                                @ moe_self.w2[e]
                            )
                        res = out.to(torch.bfloat16)
                        moe_self.last_routed = res
                        return res

                self.gate = _Gate()
                self.topk = _TopK()
                self.experts = _Experts()
                setattr(self.experts, lem.READY_ATTR, True)

        def _forward_shared_experts(
            self, hidden_states, gemm_alloc=None, pre_quant_input=None
        ):
            del gemm_alloc
            inp = pre_quant_input if pre_quant_input is not None else hidden_states
            gu = fp8_linear(inp, self.gate_up_proj.weight, self.gate_up_proj.weight_scale)
            return (torch.nn.functional.silu(gu.double()) @ self.s2).to(torch.bfloat16)

        def forward_normal(
            self,
            hidden_states,
            gemm_output_zero_allocator=None,
            input_ids=None,
            input_ids_global=None,
            skip_shared_experts=False,
            use_vision_topk=False,
            return_moe_output=False,
            leave_output_sum=False,
        ):
            del gemm_output_zero_allocator, input_ids, input_ids_global, use_vision_topk
            from sglang.srt.models.deepseek_v2 import MoEOutput

            logits = self.gate(hidden_states)
            topk_out = self.topk(hidden_states, logits)
            routed = self.experts(hidden_states, topk_out) * self.routed_scaling_factor
            shared = (
                None
                if skip_shared_experts
                else self._forward_shared_experts(hidden_states)
            )
            moe_out = MoEOutput(
                routed=routed,
                shared=shared,
                experts=self.experts,
                routed_scaling_factor=self.routed_scaling_factor,
                shared_is_replicated=False,
            )
            if return_moe_output or leave_output_sum:
                return moe_out
            return all_reduce(moe_out.get_merged())

        def forward(self, x, forward_batch, input_ids=None, input_ids_global=None, return_moe_output=False, **_):
            if self.fp8_moe:
                return self.forward_normal(
                    x,
                    input_ids=input_ids,
                    input_ids_global=input_ids_global,
                    return_moe_output=return_moe_output,
                )
            from sglang.srt.models.deepseek_v2 import MergedMoEOutput

            x64 = x.double()
            weights, ids = torch.softmax(x64 @ self.router, -1).topk(2, -1)
            out = torch.zeros_like(x64)
            for e in (rank, rank + W):
                w = (weights * (ids == e)).sum(-1, keepdim=True)
                out += w * (torch.nn.functional.silu(x64 @ self.w1[e]) @ self.w2[e])
            out += torch.nn.functional.silu(x64 @ self.s1) @ self.s2
            merged = out.to(torch.bfloat16)
            if return_moe_output:
                return MergedMoEOutput(merged, None, None, 1.0, False)
            return all_reduce(merged)

    class Engram(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = rnd(VOCAB, HID, std=0.1).double()
            self.seen_rows = []

        def forward(self, x, hash_ids, forward_batch=None, *, input_ids=None, cp_all_tokens=False):
            del forward_batch, cp_all_tokens
            self.seen_rows.append(int(x.shape[0]))
            ids = hash_ids if input_ids is None else input_ids
            assert x.shape[0] == ids.shape[0], (x.shape[0], ids.shape[0])
            return (x.double() + self.table[ids][:, None, :]).to(torch.bfloat16)

    class Layer(nn.Module):
        """A decoder layer with a row-local stand-in for its two hyper-connections."""

        def __init__(self, layer_id):
            super().__init__()
            self.layer_id = layer_id
            self.self_attn = MQALayer(layer_id, RATIOS[layer_id])
            self.mlp = DeepseekV2MoE()
            self.engram = Engram() if layer_id in ENGRAM else None
            self.norm = RMSNorm64(HID)
            self.post_a, self.post_m = 1 + 0.1 * rnd(MULT), 1 + 0.1 * rnd(MULT)
            self.gate = rnd(HID, MULT, std=HID**-0.5).double()

        def _combine(self, residual, pre):
            if pre is None:
                return residual.double().mean(1)
            return (residual.double() * pre.double()[:, :, None]).sum(1)

        def forward_hc_pre_from_prev(self, positions, state, input_ids, forward_batch, input_ids_global):
            from sglang.srt.models.deepseek_v4_mhc import HcNormed, HcState

            res = state.residual
            if isinstance(state.input, HcNormed):
                x = state.input.rows
            else:
                x = self.norm(self._combine(res, state.pre).to(torch.bfloat16))
            y = self.self_attn(x=x, positions=positions, forward_batch=forward_batch, x_quant=None, defer_all_reduce=False)
            res = (res.double() + y.double()[:, None, :] * self.post_a.double()[None, :, None]).to(torch.bfloat16)
            x2 = self.norm(res.double().mean(1).to(torch.bfloat16))
            y2 = self._run_moe_ffn_dp_sync(x2, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global)
            res = (res.double() + y2.double()[:, None, :] * self.post_m.double()[None, :, None]).to(torch.bfloat16)
            pre = torch.softmax(res.double().mean(1) @ self.gate, -1).float()
            stats = (pre, 0.5 * pre, pre[:, :, None] * pre[:, None, :])
            normed = self.norm(self._combine(res, pre).to(torch.bfloat16))
            return HcState(res, pre, HcNormed(normed), stats)

        def _run_moe_ffn_dp_sync(self, hidden_states, forward_batch, *, input_ids, input_ids_global, return_moe_output=False):
            return self.mlp(hidden_states, forward_batch, input_ids=input_ids, return_moe_output=return_moe_output)

    class Model(nn.Module):
        """DeepseekV4Model's hc_pre_from_prev layer loop, Engram and capture included."""

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(Layer(i) for i in range(LAYERS))
            self.start_layer, self.end_layer, self.late_layer_start = 0, LAYERS, STOP
            self.dspark_layers_to_capture, self.layer_split = list(CAPTURE), None

        def _forward_layers_hc_pre_from_prev(self, positions, hidden_states, forward_batch, input_ids, input_ids_global, capture_dspark, aux):
            from sglang.srt.models.deepseek_v4_mhc import HcState

            state = HcState(hidden_states)
            for i in range(self.start_layer, self.end_layer):
                if self.layers[i].engram is not None:
                    state = state.with_residual(
                        self.layers[i].engram(
                            state.residual, input_ids, forward_batch, input_ids=input_ids
                        )
                    )
                if capture_dspark and i in self.dspark_layers_to_capture:
                    assert state.residual.shape[0] == T, "capture reads full rows"
                    aux.append(state.residual.double().mean(1).to(torch.bfloat16))
                state = self.layers[i].forward_hc_pre_from_prev(
                    positions=positions, state=state, input_ids=input_ids,
                    forward_batch=forward_batch, input_ids_global=input_ids_global,
                )  # fmt: skip
            return state

    model = Model()
    head = rnd(HID, VOCAB, std=HID**-0.5).double()
    embed = rnd(VOCAB, MULT, HID, std=1.0).to(torch.bfloat16)
    return model, head, embed, g


def make_batch(g):
    """Host metadata of the chunk (DSV41TPUForwardMetadata fields) and its inputs."""
    import torch

    from sglang_tpu.models.deepseek_v41.attention_backend import (
        DSV41TPUForwardMetadata,
        LowRatioMetadata,
    )

    b = len(REQUESTS)
    ends = [p + n for p, n, _ in REQUESTS]
    full_cols = max((e + 255) // 256 for e in ends)
    full_pages = torch.zeros(b, full_cols, dtype=torch.int32)
    swa_pages = torch.zeros(b, 4 * full_cols, dtype=torch.int32)
    next_full, next_swa = 1, 1
    for i, e in enumerate(ends):
        for c in range((e + 255) // 256):
            full_pages[i, c] = next_full
            next_full += 1
        for c in range((e + 63) // 64):
            swa_pages[i, c] = next_swa
            next_swa += 1
    starts, positions, rows_req = [0], [], []
    for i, (p, n, _) in enumerate(REQUESTS):
        positions += list(range(p, p + n))
        rows_req += [i] * n
        starts.append(starts[-1] + n)
    real = len(positions)
    positions += [0] * (T - real)
    rows_req += [-1] * (T - real)
    pos = torch.tensor(positions, dtype=torch.int32)
    req = torch.tensor(rows_req, dtype=torch.int32)
    valid = req >= 0
    safe = req.clamp(min=0)
    full_loc = full_pages[safe, pos // 256] * 256 + pos % 256
    out_cache_loc = torch.where(valid, full_loc, torch.zeros_like(full_loc))
    index_pages = (
        full_pages.repeat_interleave(2, dim=1) * 2
        + torch.arange(2 * full_cols, dtype=torch.int32) % 2
    )
    low = LowRatioMetadata(
        out_loc=torch.where(valid, full_loc, torch.full_like(full_loc, -1)),
        lengths=torch.where(valid, pos + 1, torch.zeros_like(pos)),
        index_pages=index_pages.int(),
    )
    metadata = DSV41TPUForwardMetadata(
        positions=pos,
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        token_rows=req,
        token_req_pool=torch.where(valid, req + 1, torch.zeros_like(req)),
        valid=valid,
        compress_valid=valid,
        out_cache_loc=out_cache_loc,
        full_pages=full_pages,
        swa_pages=swa_pages,
        swa_minimum=torch.tensor([m for _, _, m in REQUESTS], dtype=torch.int32),
        low_ratio={1: low},
    )
    input_ids = torch.randint(0, VOCAB, (T,), generator=g)
    return metadata, input_ids, next_full, next_swa


class Pools:
    """Per-layer SWA pages, L0's main-KV records and index keys (bf16)."""

    def __init__(self, g, metadata, full_pages_n, swa_pages_n):
        import torch

        self.swa = [torch.zeros(swa_pages_n, 64, D, dtype=torch.bfloat16) for _ in range(LAYERS)]
        self.main = torch.zeros(full_pages_n * 256, D, dtype=torch.bfloat16)
        self.main_scales = torch.ones(full_pages_n * 256)
        self.index_k = torch.zeros(full_pages_n * 256, DK, dtype=torch.bfloat16)
        # The cached prefix of every request, as earlier chunks left it.
        for i, (p, _, _) in enumerate(REQUESTS):
            for t in range(p):
                page = int(metadata.swa_pages[i, t // 64])
                for layer in range(LAYERS):
                    self.swa[layer][page, t % 64] = torch.randn(D, generator=g).to(torch.bfloat16)
                rec = int(metadata.full_pages[i, t // 256]) * 256 + t % 256
                self.main[rec] = torch.randn(D, generator=g).to(torch.bfloat16)
                self.index_k[rec] = torch.randn(DK, generator=g).to(torch.bfloat16)

    def clone(self):
        out = object.__new__(Pools)
        out.swa = [t.clone() for t in self.swa]
        out.main, out.index_k = self.main.clone(), self.index_k.clone()
        out.main_scales = self.main_scales.clone()
        return out

    # The DSV41TPUTokenToKVPool methods the backend calls.
    def get_swa_pages(self, layer_id):
        return self.swa[layer_id]

    def get_main_kv(self, layer_id):
        assert layer_id == 0
        return self.main, self.main_scales

    def get_index_k(self, layer_id):
        assert layer_id == 0
        return self.index_k

    def index_k_layout(self, layer_id):
        return (0, 0, 0, 128)

    def index_source(self, layer_id):
        return (1, 0)

    def main_page_records(self, layer_id):
        return 256


def _request_of(starts, row):
    for b in range(len(starts) - 1):
        if starts[b] <= row < starts[b + 1]:
            return b
    return None


class Csa2Ops:
    """The csa2 ops the backend calls, float64 references; swa_metadata is the
    production JAX bridge."""

    def swa_metadata(self, swa_pages, query_start_loc, positions, minimum, non_causal):
        import jax.numpy as jnp
        import numpy as np
        import torch

        from sglang_tpu.models.deepseek_v41.ops.csa2 import _swa_metadata_for

        out = _swa_metadata_for(
            *(jnp.asarray(t.numpy()) for t in (swa_pages, query_start_loc, positions, minimum)),
            non_causal=non_causal,
        )  # fmt: skip
        return tuple(torch.from_numpy(np.array(t)) for t in out)

    def publish_swa(self, swa, records, kv):
        out = swa.clone().reshape(-1, D)
        keep = records >= 0
        out[records[keep].long()] = kv[keep].to(out.dtype)
        return out.reshape(swa.shape)

    def publish_main(self, words, scales, records, latent):
        out = words.clone()
        keep = records >= 0
        out[records[keep].long()] = latent[keep].to(out.dtype)
        return out, scales

    def inverse_rope(self, table, positions):
        import torch

        from sglang_tpu.dsv4.dsv4_memory_pool import lookup_cos_sin

        rows = lookup_cos_sin(table, positions).double()
        return torch.stack((rows[:, :32], rows[:, 32:]), 1)  # [T, 2, 32]

    def _swa_keys(self, swa, meta, row_req, pos):
        first, minimum = int(meta[row_req, 0]), int(meta[row_req, 1])
        keys = []
        for kp in range(max(pos - 127, minimum, 0), pos + 1):
            col = (kp - first) // 64
            assert 0 <= col < meta.shape[1] - 2, (kp, first, meta.shape)
            keys.append(swa[int(meta[row_req, 2 + col]), kp % 64])
        return keys

    def _attend(self, q, keys, sink, scale, cos_sin):
        import torch

        k = torch.stack(keys).double()  # [S, D]
        logits = q.double() @ k.T * scale  # [H, S]
        m = torch.maximum(logits.amax(1), sink.double())
        p = torch.exp(logits - m[:, None])
        o = (p @ k) / (torch.exp(sink.double() - m) + p.sum(1))[:, None]
        cos, sin = cos_sin[0], cos_sin[1]
        even, odd = o[:, -64::2], o[:, -63::2]
        rot = torch.stack((even * cos + odd * sin, odd * cos - even * sin), -1).flatten(1)
        return torch.cat((o[:, :-64], rot), 1)

    def _run(self, q, swa, meta, starts, positions, sink, cos_sin, scale, main_keys):
        import torch

        out = torch.zeros(q.shape, dtype=torch.float64)
        starts = [int(s) for s in starts]
        for r in range(q.shape[0]):
            b = _request_of(starts, r)
            if b is None:
                continue
            keys = (main_keys[r] if main_keys is not None else []) + self._swa_keys(
                swa, meta, b, int(positions[r])
            )
            out[r] = self._attend(q[r], keys, sink, scale, cos_sin[r])
        return out.to(torch.bfloat16)

    def _main_keys(self, words, selected, main_pages, records, starts):
        starts = [int(s) for s in starts]
        keys = []
        for r in range(selected.shape[0]):
            b = _request_of(starts, r)
            ids = [int(i) for i in selected[r] if i >= 0] if b is not None else []
            keys.append([words[int(main_pages[b, i // records]) * records + i % records] for i in ids])
        return keys

    def attention(self, q, swa, meta, bounds, query_start_loc, positions, sink, cos_sin, ratio, scale, main=None, keep_gathered=False, extend_tiling=False):
        assert bounds is None
        keys = None
        if main is not None:
            words, _, selected, main_pages, records = main
            keys = self._main_keys(words, selected, main_pages, records, query_start_loc)
        out = self._run(q, swa, meta, query_start_loc, positions, sink, cos_sin, scale, keys)
        return (out, keys) if keep_gathered else out

    def attention_gathered(self, q, gathered, *, swa_pages, swa_meta, query_start_loc, positions, sink, cos_sin, compress_ratio, scale):
        return self._run(q, swa_pages, swa_meta, query_start_loc, positions, sink, cos_sin, scale, gathered)


class IndexerOps:
    def write_index_k(self, index_k, records, keys, layout):
        out = index_k.clone()
        keep = records >= 0
        out[records[keep].long()] = keys[keep].to(out.dtype)
        return out

    def uses_prepared_candidates(self, **_):
        return False

    def select(self, q, weights, index_k, index_pages, token_rows, lengths, candidates, layout, *, topk, block_size, publish, consume):
        """Every visible compressed id of the row's request scored (sum over heads of
        weight * q . K), the top ``topk`` kept (valid prefix, -1 padded)."""
        import torch

        selected = torch.full((q.shape[0], topk), -1, dtype=torch.int32)
        for r in range(q.shape[0]):
            b, n = int(token_rows[r]), int(lengths[r])
            if b < 0 or n <= 0:
                continue
            ids = torch.arange(n)
            recs = index_pages[b, ids // 128].long() * 128 + ids % 128
            k = index_k[recs].double()  # [n, DK]
            score = (weights[r].double()[:, None] * (q[r].double() @ k.T)).sum(0)
            top = score.topk(min(topk, n)).indices
            selected[r, : top.numel()] = top.int()
        return selected, candidates


def make_backend(pools):
    from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

    backend = object.__new__(DSV41TPUAttnBackend)
    backend.csa2_ops, backend.indexer_ops = Csa2Ops(), IndexerOps()
    backend.token_to_kv_pool = pools
    backend.is_dspark_draft = False
    backend.index_topk = backend.selection_width = TOPK
    backend.gather_groups = backend.replay_gather_groups = {0: (0, 1), 1: (0, 1)}
    backend.rope_owners = {}
    return backend


BACKEND: list = []


def all_gather(t):
    """Every rank's rows of ``t`` in rank order (gloo has no bf16: through f32)."""
    import torch
    import torch.distributed as dist

    parts = [torch.empty_like(t, dtype=torch.float32) for _ in range(W)]
    dist.all_gather(parts, t.float().contiguous())
    return torch.cat(parts).to(t.dtype)


# "exact": the reference all-reduce sums in rank order in f32; "bf16_ring": a ring
# all-reduce rounding its running sum to bf16 after every hop (a model of today's
# bf16 all-reduce), block j's sum starting at rank j + 1 as in the SP ring.
AR_MODE = ["exact"]


def _ring_sum(blocks, j, dtype):
    acc = blocks[(j + 1) % W][j]
    for step in range(1, W):
        acc = (acc.float() + blocks[(j + 1 + step) % W][j].float()).to(dtype)
    return acc


def all_reduce(t):
    """The TP8 all-reduce (deterministic: AR_MODE's order and rounding)."""
    import torch
    import torch.distributed as dist

    parts = [torch.empty_like(t, dtype=torch.float32) for _ in range(W)]
    dist.all_gather(parts, t.float().contiguous())
    if AR_MODE[0] == "bf16_ring":
        rows = t.shape[0] // W
        blocks = [p.to(t.dtype).reshape(W, rows, *t.shape[1:]) for p in parts]
        return torch.cat([_ring_sum(blocks, j, t.dtype) for j in range(W)])
    total = parts[0]
    for p in parts[1:]:
        total = total + p
    return total.to(t.dtype)


def make_reduce_scatter(mode, rank):
    import torch
    import torch.distributed as dist

    from sglang_tpu.models.deepseek_v41 import sp_collectives as sc

    def exact(t, _rank):
        rows = t.shape[0] // W
        return all_reduce(t)[rank * rows : (rank + 1) * rows]

    def ring_bf16(t, _rank):
        """sp_collectives.ring_reduce_scatter's order and rounding: block r's sum
        starts at rank r + 1 and goes round the ring, f32 add, bf16 running sum."""
        rows = t.shape[0] // W
        parts = [torch.empty_like(t, dtype=torch.float32) for _ in range(W)]
        dist.all_gather(parts, t.float().contiguous())
        blocks = [p.to(t.dtype).reshape(W, rows, *t.shape[1:]) for p in parts]
        return _ring_sum(blocks, rank, t.dtype)

    def _gloo_ppermute(send_t, perm, out_dtype):
        parts = [torch.empty_like(send_t, dtype=torch.float32) for _ in range(W)]
        dist.all_gather(parts, send_t.float().contiguous())
        src_for = {dst: src for src, dst in perm}
        return parts[src_for[rank]].to(out_dtype)

    def two_level(t, _rank, *, round_each_stage: bool):
        """Exact 8-rank gloo execution of sp_collectives.two_level_reduce_scatter
        using its production permutation tables and contiguous axis-0 slicing."""
        rows = t.shape[0] // W
        rest = t.shape[1:]
        (
            pair_perm,
            step0_perm,
            step1_perm,
            flat_order,
            p_lut,
            d0_lut,
            d1_lut,
        ) = sc.two_level_tables(sc.DEFAULT_CHIP_GRID_2X2)
        p, d0, d1 = p_lut[rank], d0_lut[rank], d1_lut[rank]
        blocks = t.reshape(W, rows, *rest)
        ordered = torch.stack([blocks[i] for i in flat_order], dim=0).reshape(
            2, 2, 2, rows, *rest
        )
        stage_dtype = t.dtype if round_each_stage else torch.float32

        keep1, send1 = ordered[p], ordered[1 - p]
        recv1 = _gloo_ppermute(
            send1.reshape(4 * rows, *rest), pair_perm, stage_dtype
        ).reshape(2, 2, rows, *rest)
        s1 = (keep1.float() + recv1.float()).to(stage_dtype)

        keep2, send2 = s1[d0], s1[1 - d0]
        recv2 = _gloo_ppermute(
            send2.reshape(2 * rows, *rest), step0_perm, stage_dtype
        ).reshape(2, rows, *rest)
        s2 = (keep2.float() + recv2.float()).to(stage_dtype)

        keep3, send3 = s2[d1], s2[1 - d1]
        recv3 = _gloo_ppermute(send3, step1_perm, stage_dtype)
        return (keep3.float() + recv3.float()).to(t.dtype)

    if mode == "exact":
        return exact
    if mode == "two_level_bf16":
        return lambda t, rk: two_level(t, rk, round_each_stage=True)
    if mode == "two_level_f32":
        return lambda t, rk: two_level(t, rk, round_each_stage=False)
    return ring_bf16


def worker(rank, args, init, queue):
    """One rank; a rank that raises reports its traceback (the others then fail on
    the gloo timeout instead of hanging)."""
    import traceback

    try:
        _worker(rank, args, init, queue)
    except BaseException:
        queue.put((rank, {"error": traceback.format_exc()[-3000:]}))
        raise


def _worker(rank, args, init, queue):
    import datetime
    import hashlib

    import numpy as np
    import torch
    import torch.distributed as dist

    from sglang.srt.layers import dp_attention
    from sglang.srt.model_executor import forward_context
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu import fp8_linear as fp8_module
    from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

    dist.init_process_group(
        "gloo", init_method=init, rank=rank, world_size=W,
        timeout=datetime.timedelta(seconds=120),
    )
    torch.set_num_threads(1)
    fp8_moe_ag = bool(args.get("fp8_moe_ag", False))
    model, head, embed, g = build(rank, fp8_moe=fp8_moe_ag)
    metadata, input_ids, full_n, swa_n = make_batch(g)
    pools0 = Pools(g, metadata, full_n, swa_n)
    for i, layer in enumerate(model.layers):
        problems = sp.layer_problems(layer)
        assert not problems, (i, problems)

    def run(sp_on):
        pools = pools0.clone()
        backend = make_backend(pools)
        BACKEND[:] = [backend]
        md = sp_copy_metadata(metadata)
        backend.get_or_create_metadata = lambda fb: md
        fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, encoder_swa_replay=False)
        hidden = embed[input_ids]
        aux = []
        with mock.patch.object(forward_context, "get_attn_backend", lambda: backend):
            state = model._forward_layers_hc_pre_from_prev(
                metadata.positions, hidden, fb, input_ids, input_ids, True, aux
            )
        logits = state.residual.double().mean(1) @ head
        return dict(
            residual=state.residual, logits=logits, aux=aux,
            swa=pools.swa, main=pools.main, index_k=pools.index_k,
            moe_l0_routed=(
                None
                if model.layers[0].mlp.last_routed is None
                else model.layers[0].mlp.last_routed.clone()
            ),
        )  # fmt: skip

    patches = [mock.patch.object(fp8_module, "apply_tpu_fp8_linear", fp8_linear)]
    for p in patches:
        p.start()
    tp8 = run(False)
    # Today's path with a bf16 ring all-reduce: the drift SP's ring is judged against.
    AR_MODE[0] = "bf16_ring"
    tp8_ring = run(False)
    AR_MODE[0] = "exact"

    # SP: the load-time copies over gloo, the plan, the hooks around the stack.
    fused_oproj = bool(args.get("fused_oproj", False))
    group = dist.new_group(list(range(W)), backend="gloo")
    for i in range(STOP):
        sp.build_layer_copies(
            model.layers[i].self_attn,
            lambda t: sp._gather_shards(t, group),
            fused_oproj=fused_oproj,
        )
    import weakref

    def quant_all_gather_fp8(t):
        q_l, s_l = _rowquant_fp8_torch(t)
        return all_gather(q_l), all_gather(s_l)

    sp._PLAN[:] = [sp.Plan(weakref.ref(model), STOP, 0)]
    sp._COLLECTIVES[:] = [
        sp.Collectives(
            all_gather,
            make_reduce_scatter(args["ring"], rank),
            quant_all_gather_fp8 if fp8_moe_ag else None,
        )
    ]
    dp_attention._RANK_TENSORS[("attn_tp", torch.device("cpu"))] = torch.tensor(rank)

    def around(cls, name, hook):
        original = getattr(cls, name)

        def wrapped(self, *a, **k):
            return hook(original, self, *a, **k)

        setattr(cls, name, wrapped)

    model_cls, layer_cls = type(model), type(model.layers[0])
    around(model_cls, "_forward_layers_hc_pre_from_prev", sp.forward_layers)
    around(layer_cls, "forward_hc_pre_from_prev", sp.forward_layer)
    around(type(model.layers[0].self_attn), "forward", sp.attention_forward)
    around(layer_cls, "_run_moe_ffn_dp_sync", sp.moe_forward)
    if fp8_moe_ag:
        around(type(model.layers[0].mlp), "forward_normal", sp.moe_forward_normal)
    sp25 = bool(args.get("sp25", False))
    if sp25:
        around(type(model.layers[ENGRAM[0]].engram), "forward", sp.engram_forward)
    calls = {"narrow": 0, "gather": 0}
    narrow, gather = sp._Forward.narrow_state, sp._Forward.gather_state

    def count_narrow(self, state):
        calls["narrow"] += 1
        return narrow(self, state)

    def count_gather(self, state, **kw):
        calls["gather"] += 1
        return gather(self, state, **kw)

    from contextlib import ExitStack
    from sglang_tpu.envs import envs as tpu_envs

    fused_oproj_calls = [0]

    def cpu_fused_oproj(x, wa, sa, wb, sb, valid=None):
        from sglang_tpu.models.deepseek_v41 import output_projection as oproj

        fused_oproj_calls[0] += 1
        out = oproj.reference_output_projection(
            x.to(torch.bfloat16).contiguous(), wa, sa, wb, sb
        )
        if valid is not None:
            out = out.masked_fill(~valid[:, None], 0)
        return out

    model.layers[ENGRAM[0]].engram.seen_rows.clear()
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(sp, "ROWS", T))
        stack.enter_context(mock.patch.object(sp._Forward, "narrow_state", count_narrow))
        stack.enter_context(mock.patch.object(sp._Forward, "gather_state", count_gather))
        if fused_oproj:
            stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True))
            stack.enter_context(
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ.override(True)
            )
            stack.enter_context(mock.patch.object(sp, "_fused_oproj", cpu_fused_oproj))
        if sp25:
            stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True))
            stack.enter_context(
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_KV_COMP.override(True)
            )
            stack.enter_context(
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM.override(True)
            )
            stack.enter_context(
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_DEFER_OPROJ_MASK.override(True)
            )
        if args.get("rs_2level"):
            stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True))
            stack.enter_context(
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL.override(True)
            )
        if fp8_moe_ag:
            stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True))
            stack.enter_context(
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.override(True)
            )
            stack.enter_context(
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG.override(True)
            )
        spr = run(True)
    for p in patches:
        p.stop()

    def compare(a, b):
        a64, b64 = a.double(), b.double()
        diff = (a64 - b64).abs()
        denom = max(float(a64.norm() * b64.norm()), 1e-30)
        return dict(
            bitwise=bool(torch.equal(a, b)),
            max_abs=float(diff.max()),
            rel_l2=float(diff.norm() / max(b64.norm(), 1e-30)),
            cos_sim=float((a64 * b64).sum() / denom),
        )

    def digest(t):
        return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]

    report = {
        "tp8_bf16_ring_ar": {
            "residual": compare(tp8_ring["residual"], tp8["residual"]),
            "logits": compare(tp8_ring["logits"], tp8["logits"]),
            "top1_agree": float((tp8_ring["logits"].argmax(1) == tp8["logits"].argmax(1)).float().mean()),
            "swa_rel_l2": [compare(a, b)["rel_l2"] for a, b in zip(tp8_ring["swa"], tp8["swa"])],
        },
        "residual": compare(spr["residual"], tp8["residual"]),
        "logits": compare(spr["logits"], tp8["logits"]),
        "top1_agree": float((spr["logits"].argmax(1) == tp8["logits"].argmax(1)).float().mean()),
        "aux": [compare(a, b) for a, b in zip(spr["aux"], tp8["aux"])],
        "swa": [compare(a, b) for a, b in zip(spr["swa"], tp8["swa"])],
        "main": compare(spr["main"], tp8["main"]),
        "index_k": compare(spr["index_k"], tp8["index_k"]),
        "chunk_rows_written": int(
            sum(int((a != b).any(-1).sum()) for a, b in zip(tp8["swa"], pools0.swa))
        ),
        "calls": calls,
        "engram_seen_rows": list(model.layers[ENGRAM[0]].engram.seen_rows),
        "prequant_calls": [int(model.layers[i].mlp.prequant_calls) for i in range(LAYERS)],
        "fused_oproj_calls": int(fused_oproj_calls[0]),
        "moe_l0_routed": (
            None
            if spr["moe_l0_routed"] is None or tp8["moe_l0_routed"] is None
            else compare(spr["moe_l0_routed"], tp8["moe_l0_routed"])
        ),
        "pool_digests": [digest(t) for t in (*spr["swa"], spr["main"], spr["index_k"])],
        "log_keys": sorted(str(k) for k in sp._LOGGED),
    }
    queue.put((rank, report))
    dist.barrier()
    dist.destroy_process_group()


def sp_copy_metadata(metadata):
    """A fresh forward metadata (the lazy per-forward fields empty) per run."""
    import dataclasses

    fields = {
        f.name: getattr(metadata, f.name)
        for f in dataclasses.fields(metadata)
        if f.name in ("positions", "query_start_loc", "token_rows", "token_req_pool",
                      "valid", "compress_valid", "out_cache_loc", "full_pages",
                      "swa_pages", "swa_minimum", "low_ratio")
    }  # fmt: skip
    return type(metadata)(**fields)


def main():
    import torch.multiprocessing as mp

    args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"ring": "exact"}
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        init = f"file://{os.path.join(tmp, 'rdzv')}"
        procs = [ctx.Process(target=worker, args=(r, args, init, queue)) for r in range(W)]
        for p in procs:
            p.start()
        reports = {}
        try:
            while len(reports) < W:
                rank, report = queue.get(timeout=1800)
                reports[rank] = report
                if "error" in report:
                    break
        finally:
            for p in procs:
                p.join(timeout=5 if len(reports) < W else 600)
                if p.is_alive():
                    p.terminate()
    errors = {r: v["error"] for r, v in reports.items() if "error" in v}
    if errors or len(reports) < W:
        print("RESULTS" + json.dumps({"error": errors or "missing ranks"}))
        return
    r0 = reports[0]
    r0["ranks_identical_pools"] = all(
        reports[r]["pool_digests"] == r0["pool_digests"] for r in range(W)
    )
    r0["ranks_identical_logits"] = all(
        reports[r]["logits"] == r0["logits"] for r in range(W)
    )
    print("RESULTS" + json.dumps(r0))


if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    main()
