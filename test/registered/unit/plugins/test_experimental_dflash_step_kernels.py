# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Phase 2 DFlash2 step-kernel wiring and contracts."""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch._dynamo.config
from parameterized import parameterized

from benchmark.tpu.recipe.configs.muse_spark.agentx import (
    DRAFT_MK_ENV,
    config_for,
)
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models.dflash import (
    CandidateSelector,
    DFlash2DraftModel,
    DFlashAttention,
    DFlashDraftModel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.models.dflash2 import (
    build_lattice,
    draft_from_candidates,
    sample_drafts,
    score_lattice,
    walk_lattice,
)
from sglang_tpu.experimental.speculative import spec_ops
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.chain_verifier import ChainVerifier
from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
    TpuDflashDraftWorker,
    _step_kernel_flags,
)
from sglang_tpu.experimental.speculative.spec_ops import TARGET_CANDIDATES
from sglang_tpu.experimental.speculative.spec_types import (
    BucketState,
    DraftResult,
    SpecState,
    VerifyRows,
)
from sglang_tpu.megakernels.dflash_megakernel.config import DFlashMKConfig
from sglang_tpu.megakernels.dflash_megakernel.torch_ops import (
    check_draft_model,
    draft_config,
    draft_window_plan,
    pack_draft_smalls,
    window_plan_slack,
)
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    pack_dflash_smalls as pack_jax_dflash_smalls,
)
from sglang_tpu.twoshot_all_reduce import TwoShotAllReduceLinear

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_WINDOW = 2048
_PAGE_SIZE = 256
_PAGES_PER_REQ = 10
_NUM_POOL_PAGES = 32
_SELECTOR_BS = 3
_SELECTOR_GAMMA = 3
_SELECTOR_TOP_K = 5
_SELECTOR_HIDDEN = 8
_SELECTOR_VOCAB = 32
_SELECTOR_RANK = 6


def _window_plan_fixtures(
    host_len: int, lead: int
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Build host req_to_token and full_to_swa with unmapped -1 entries."""
    dev_ctx = host_len + lead
    # Keep req_to_token narrower than the 10-page table whenever dev_ctx < 2560.
    max_ctx = max(dev_ctx, 1)
    req_idx = 2
    req_to_token = torch.zeros((req_idx + 1, max_ctx), dtype=torch.int32)
    req_to_token[req_idx] = torch.arange(max_ctx, dtype=torch.int32) + 13

    full_to_swa = torch.full((max_ctx + 64,), -1, dtype=torch.int32)
    if dev_ctx > 0:
        live_start_page = max(0, dev_ctx - _WINDOW + 1) // _PAGE_SIZE
        live_pos = torch.arange(
            live_start_page * _PAGE_SIZE, dev_ctx, dtype=torch.int64
        )
        pg = live_pos // _PAGE_SIZE
        swa_pg = (pg * 5 + 3) % _NUM_POOL_PAGES
        full_to_swa[req_to_token[req_idx, live_pos].to(torch.int64)] = (
            swa_pg * _PAGE_SIZE + (live_pos % _PAGE_SIZE)
        ).to(torch.int32)
    return req_to_token, full_to_swa, req_idx, dev_ctx


def _make_smalls_pair(cfg: DFlashMKConfig):
    """Build a minimal SimpleNamespace draft and matching JAX-packer dict."""
    import jax.numpy as jnp

    torch.manual_seed(17)
    h = cfg.hidden
    hd = cfg.head_dim
    taps = cfg.conv_taps

    layers = []
    jnp_w: dict[str, object] = {
        "in_norm_w": [],
        "post_norm_w": [],
        "q_norm_w": [],
        "k_norm_w": [],
        "attn_conv_base0": [],
        "attn_conv_base1": [],
        "mlp_conv_base0": [],
        "mlp_conv_base1": [],
        "attn_conv_s": [],
        "qkv_s": [],
        "o_s": [],
        "mlp_conv_s": [],
        "gate_up_s": [],
        "down_s": [],
    }
    for _ in range(cfg.n_layers):
        in_norm = torch.randn(h, dtype=torch.bfloat16)
        post_norm = torch.randn(h, dtype=torch.bfloat16)
        q_norm = torch.randn(hd, dtype=torch.bfloat16)
        k_norm = torch.randn(hd, dtype=torch.bfloat16)
        ab = torch.randn(2, taps, h, dtype=torch.bfloat16)
        mb = torch.randn(2, taps, h, dtype=torch.bfloat16)
        as_ = torch.rand(1, cfg.conv_proj_out, dtype=torch.float32) + 0.1
        ms_ = torch.rand(1, cfg.conv_proj_out, dtype=torch.float32) + 0.1
        qkvs = torch.rand(1, cfg.qkv_dim, dtype=torch.float32) + 0.1
        os_ = torch.rand(1, h, dtype=torch.float32) + 0.1
        gus = torch.rand(1, cfg.gate_up_dim, dtype=torch.float32) + 0.1
        ds_ = torch.rand(1, h, dtype=torch.float32) + 0.1

        layers.append(
            SimpleNamespace(
                input_layernorm=SimpleNamespace(weight=in_norm),
                post_attention_layernorm=SimpleNamespace(weight=post_norm),
                self_attn=SimpleNamespace(
                    q_norm=SimpleNamespace(weight=q_norm),
                    k_norm=SimpleNamespace(weight=k_norm),
                    qkv_proj=SimpleNamespace(fp8_scale=qkvs),
                    o_proj=_two_shot(SimpleNamespace(fp8_scale=os_)),
                ),
                attention_conv=SimpleNamespace(
                    base_kernel=ab,
                    kernel_projection=SimpleNamespace(fp8_scale=as_),
                ),
                mlp_conv=SimpleNamespace(
                    base_kernel=mb,
                    kernel_projection=SimpleNamespace(fp8_scale=ms_),
                ),
                mlp=SimpleNamespace(
                    gate_up_proj=SimpleNamespace(fp8_scale=gus),
                    down_proj=_two_shot(SimpleNamespace(fp8_scale=ds_)),
                ),
            )
        )

        jnp_w["in_norm_w"].append(jnp.asarray(in_norm.float().numpy(), jnp.bfloat16))
        jnp_w["post_norm_w"].append(
            jnp.asarray(post_norm.float().numpy(), jnp.bfloat16)
        )
        jnp_w["q_norm_w"].append(jnp.asarray(q_norm.float().numpy(), jnp.bfloat16))
        jnp_w["k_norm_w"].append(jnp.asarray(k_norm.float().numpy(), jnp.bfloat16))
        jnp_w["attn_conv_base0"].append(
            jnp.asarray(ab[0].float().numpy(), jnp.bfloat16)
        )
        jnp_w["attn_conv_base1"].append(
            jnp.asarray(ab[1].float().numpy(), jnp.bfloat16)
        )
        jnp_w["mlp_conv_base0"].append(jnp.asarray(mb[0].float().numpy(), jnp.bfloat16))
        jnp_w["mlp_conv_base1"].append(jnp.asarray(mb[1].float().numpy(), jnp.bfloat16))
        jnp_w["attn_conv_s"].append(jnp.asarray(as_.numpy(), jnp.float32))
        jnp_w["mlp_conv_s"].append(jnp.asarray(ms_.numpy(), jnp.float32))
        jnp_w["qkv_s"].append(jnp.asarray(qkvs.numpy(), jnp.float32))
        jnp_w["o_s"].append(jnp.asarray(os_.numpy(), jnp.float32))
        jnp_w["gate_up_s"].append(jnp.asarray(gus.numpy(), jnp.float32))
        jnp_w["down_s"].append(jnp.asarray(ds_.numpy(), jnp.float32))

    final_norm = torch.randn(h, dtype=torch.bfloat16)
    jnp_w["final_norm_w"] = jnp.asarray(final_norm.float().numpy(), jnp.bfloat16)
    draft = SimpleNamespace(layers=layers, norm=SimpleNamespace(weight=final_norm))
    return draft, jnp_w


def _selector_model():
    torch.manual_seed(0)
    selector = CandidateSelector(
        hidden_size=_SELECTOR_HIDDEN,
        vocab_size=_SELECTOR_VOCAB,
        state_rank=_SELECTOR_RANK,
        top_k=_SELECTOR_TOP_K,
    )
    with torch.no_grad():
        for param in selector.parameters():
            param.normal_()
    head = torch.randn(_SELECTOR_VOCAB, _SELECTOR_HIDDEN)

    def compute_candidates(hidden):
        vals, ids = torch.topk(hidden @ head.T, _SELECTOR_TOP_K, dim=-1)
        return ids, vals

    return SimpleNamespace(
        candidate_selector=selector,
        compute_candidates=compute_candidates,
        block_size=_SELECTOR_GAMMA + 1,
    )


def _dummy_dflash2_model() -> DFlash2DraftModel:
    model = DFlash2DraftModel.__new__(DFlash2DraftModel)
    torch.nn.Module.__init__(model)
    return model


def _dummy_dflash_model() -> DFlashDraftModel:
    model = DFlashDraftModel.__new__(DFlashDraftModel)
    torch.nn.Module.__init__(model)
    return model


def _env_patches(
    *,
    megakernel: bool = True,
    kv_writer: bool = False,
    head_topk: bool = True,
    kv_ring: bool = False,
    fp8_draft: bool = True,
):
    return {
        "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL": megakernel,
        "SGLANG_TPU_DFLASH_FUSED_KV_WRITER": kv_writer,
        "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK": head_topk,
        "SGLANG_TPU_DFLASH_DRAFT_KV_RING": kv_ring,
        "SGLANG_TPU_DFLASH_FP8_DRAFT": fp8_draft,
    }


def _meta_fp8(shape: tuple[int, ...]) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.float8_e4m3fn, device="meta")


def _meta_fp8_module(shape: tuple[int, ...]) -> SimpleNamespace:
    return SimpleNamespace(_buffers={"fp8_w8k": _meta_fp8(shape)})


def _two_shot(linear: object) -> TwoShotAllReduceLinear:
    """linear under the wrapper the draft's two-shot all-reduce install puts on
    o_proj and down_proj; built without its TP group lookup."""
    wrapper = TwoShotAllReduceLinear.__new__(TwoShotAllReduceLinear)
    torch.nn.Module.__init__(wrapper)
    wrapper.linear = linear
    return wrapper


def _check_draft_model_stub(cfg: DFlashMKConfig) -> DFlash2DraftModel:
    fc = RowParallelLinear.__new__(RowParallelLinear)
    torch.nn.Module.__init__(fc)
    fc.tp_group = object()
    fc.input_size_per_partition = cfg.hidden // cfg.tp
    fc.register_buffer("fp8_w8k", _meta_fp8((fc.input_size_per_partition, cfg.hidden)))

    rotary = SimpleNamespace(
        is_neox_style=True,
        rotary_dim=cfg.head_dim,
        cos_sin_cache=torch.empty((1, cfg.head_dim), device="meta"),
    )
    layers = []
    for _ in range(cfg.n_layers):
        attn = DFlashAttention.__new__(DFlashAttention)
        torch.nn.Module.__init__(attn)
        attn.v_scale = None
        attn.attention_sink_bias = None
        attn.use_gemma_norm = False
        attn.rotary_emb = rotary
        attn.q_size = cfg.q_dim
        attn.kv_size = cfg.kv_dim
        attn.head_dim = cfg.head_dim
        attn.qkv_proj = _meta_fp8_module((cfg.hidden, cfg.qkv_dim))
        attn.o_proj = _two_shot(_meta_fp8_module((cfg.q_dim, cfg.hidden)))
        layers.append(
            SimpleNamespace(
                self_attn=attn,
                attention_conv=SimpleNamespace(
                    taps=cfg.conv_taps,
                    num_groups=cfg.conv_groups,
                    group_size=cfg.conv_group_size,
                    kernel_projection=_meta_fp8_module((cfg.hidden, cfg.conv_proj_out)),
                ),
                mlp_conv=SimpleNamespace(
                    taps=cfg.conv_taps,
                    num_groups=cfg.conv_groups,
                    group_size=cfg.conv_group_size,
                    kernel_projection=_meta_fp8_module((cfg.hidden, cfg.conv_proj_out)),
                ),
                mlp=SimpleNamespace(
                    gate_up_proj=_meta_fp8_module((cfg.hidden, cfg.gate_up_dim)),
                    down_proj=_two_shot(
                        _meta_fp8_module((cfg.inter_local, cfg.hidden))
                    ),
                ),
            )
        )

    draft = _dummy_dflash2_model()
    draft.fc = fc
    draft.embed_tokens = SimpleNamespace()
    draft.lm_head = SimpleNamespace(
        _buffers={"fp8_w8k": _meta_fp8((cfg.hidden, cfg.v_pad))},
        num_embeddings_per_partition=cfg.v_local,
    )
    # Core reports the keys left of the query: the HF window minus one.
    draft.get_attention_sliding_window_size = lambda: cfg.sliding_window - 1
    draft.config = SimpleNamespace(
        layer_types=["sliding_attention"] * cfg.n_layers,
        hidden_size=cfg.hidden,
    )
    draft.draft_config = SimpleNamespace(
        is_mla=False,
        output_multiplier=cfg.output_multiplier,
        final_logit_softcapping=cfg.final_logit_softcapping,
    )
    draft.block_size = cfg.block_size
    draft.rms_norm_eps = cfg.rms_eps
    draft.candidate_selector = SimpleNamespace(top_k=cfg.top_k)
    draft.__dict__["layers"] = layers
    return draft


_STEP_PBS = 3
_STEP_WIDTH = 4
_STEP_VOCAB = 128


def _commit_worker(*, simulate_acc_len: float, simulate_real_tokens: bool):
    """A TpuBlockSpecWorker stand-in holding what the fused commit reads, with the
    KV writer replaced by a recorder and the program left uncompiled."""
    writes: list[dict] = []

    def fused_write_draft_kv(**kwargs):
        writes.append(kwargs)
        return torch.full((1,), 7.0)

    worker = SimpleNamespace(
        _block_draft_worker=SimpleNamespace(
            fused_write_draft_kv=fused_write_draft_kv,
            compile_step_op=lambda fn: fn,
            draft_context=contextlib.nullcontext,
        ),
        verifier=ChainVerifier(),
        num_verify_rows=_STEP_WIDTH,
        _accept_threshold_single=1.0,
        _accept_threshold_acc=1.0,
        _block_verification=False,
        _simulate_acc_len=simulate_acc_len,
        _simulate_real_tokens=simulate_real_tokens,
        _rng_step=torch.zeros((1,), dtype=torch.int64),
        _step_kv_fence_tail=None,
    )
    cache_locs = torch.arange(_STEP_PBS * _STEP_WIDTH).view(_STEP_PBS, _STEP_WIDTH)
    worker._step_swa_rows = VerifyRows(
        positions=cache_locs + 100,
        cache_locs=cache_locs,
        flat_positions=(cache_locs + 100).reshape(-1),
        flat_cache_locs=cache_locs.reshape(-1),
        first_cache_locs=cache_locs[:, 0],
    )
    worker._commit_op = TpuBlockSpecWorker._build_commit_op(worker)
    return worker, writes


def _commit_inputs(*, sampled: bool):
    """A bucket, its drafts and distributed top-k verify outputs on the CPU."""
    torch.manual_seed(5)
    gamma = _STEP_WIDTH - 1
    rows = _STEP_PBS * _STEP_WIDTH
    top_logits, top_ids = torch.sort(
        torch.randn(rows, _STEP_VOCAB), dim=-1, descending=True
    )
    top_logits = top_logits[:, :TARGET_CANDIDATES]
    top_ids = top_ids[:, :TARGET_CANDIDATES].to(torch.int32)
    # Drafts agree with the target on the first slot of every request.
    draft_tokens = torch.randint(0, _STEP_VOCAB, (_STEP_PBS, gamma))
    draft_tokens[:, 0] = top_ids.view(_STEP_PBS, _STEP_WIDTH, -1)[:, 0, 0]
    candidates = None
    temperatures = top_ks = None
    if sampled:
        candidate_ids = torch.randint(0, _STEP_VOCAB, (_STEP_PBS, gamma, 5))
        candidate_ids[:, :, 0] = draft_tokens
        candidates = (candidate_ids, torch.randn(_STEP_PBS, gamma, 5))
        temperatures = torch.ones(_STEP_PBS)
        top_ks = torch.full((_STEP_PBS,), 8, dtype=torch.int32)
    bucket = BucketState(
        key=torch.zeros(_STEP_PBS, dtype=torch.int64),
        state=SpecState(
            bonus_tokens=torch.randint(0, _STEP_VOCAB, (_STEP_PBS,)),
            seq_lens=torch.tensor([10, 300, 0]),
            req_pool_indices=torch.tensor([1, 2, 0]),
        ),
        live_mask=torch.tensor([True, True, False]),
        temperatures=temperatures,
        top_ks=top_ks,
        target_candidates=sampled,
    )
    draft_result = DraftResult(
        draft_tokens=draft_tokens,
        draft_logits=None,
        num_verify_drafts=torch.full((_STEP_PBS,), gamma, dtype=torch.int32),
        draft_candidates=candidates,
    )
    logits_output = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=torch.randn(rows, 16),
        next_token_global_top_k_logits=top_logits,
        next_token_global_top_k_token_ids=top_ids,
    )
    return bucket, draft_result, logits_output


def _draft_step_worker():
    """A TpuDflashDraftWorker stand-in with its draft step built and left uncompiled;
    the caller patches torch_ops.draft_block around the build."""
    model = _selector_model()
    worker = SimpleNamespace(
        _dflash_model=model,
        draft_kv_pool=lambda: SimpleNamespace(kv_buffer=[]),
        mask_token_id=31,
        block_width=_STEP_WIDTH,
        compile_step_op=lambda fn: fn,
        _draft_step_op=None,
    )
    TpuDflashDraftWorker.build_draft_step(
        worker, plan_maps=2, num_verify_rows=_STEP_WIDTH
    )
    return worker, model


class TestExperimentalDflashStepKernels(CustomTestCase):
    def setUp(self):
        patcher = torch._dynamo.config.patch(disable=True)
        patcher.__enter__()
        self.addCleanup(patcher.__exit__, None, None, None)

    def test_window_plan_slack_muse_spark(self):
        self.assertEqual(
            window_plan_slack(
                window=_WINDOW, page_size=_PAGE_SIZE, pages_per_req=_PAGES_PER_REQ
            ),
            258,
        )

    @parameterized.expand(
        [
            (f"len_{host_len}_lead_{lead}", host_len, lead)
            for host_len in (0, 1, 255, 2047, 2048, 2049, 2303, 2304, 5000, 100000)
            for lead in (0, 4)
        ]
    )
    def test_draft_window_plan_matches_reference(
        self, _name: str, host_len: int, lead: int
    ):
        """Every context token live under kernel.py's SWA mask maps to its SWA page."""
        req_to_token, full_to_swa, req_idx, dev_ctx = _window_plan_fixtures(
            host_len, lead
        )
        plan = draft_window_plan(
            req_to_token=req_to_token,
            full_to_swa=full_to_swa,
            req_pool_indices=torch.tensor([req_idx], dtype=torch.int32),
            seq_lens=torch.tensor([host_len], dtype=torch.int32),
            window=_WINDOW,
            page_size=_PAGE_SIZE,
            pages_per_req=_PAGES_PER_REQ,
            num_pool_pages=_NUM_POOL_PAGES,
        )
        self.assertEqual(plan.shape, (1, _PAGES_PER_REQ + 1))
        self.assertEqual(plan.dtype, torch.int32)

        pages = plan[0, :-1]
        base_tok = int(plan[0, -1])
        self.assertTrue(bool(((pages >= 0) & (pages < _NUM_POOL_PAGES)).all()))
        self.assertLessEqual(dev_ctx + 4 - base_tok, _PAGES_PER_REQ * _PAGE_SIZE)

        # kernel.py::_swa_attention masks (k_pos < ctx_len) & (row_pos - k_pos < win)
        # with row_pos = ctx_len + 0..3, so the oldest reachable key has dev_ctx - p < win.
        lo = max(0, dev_ctx - _WINDOW + 1)
        pos = torch.arange(lo, dev_ctx, dtype=torch.int64)
        if pos.numel() > 0:
            page_idx = (pos - base_tok) // _PAGE_SIZE
            self.assertTrue(bool(((page_idx >= 0) & (page_idx < _PAGES_PER_REQ)).all()))
            got_pages = pages[page_idx].to(torch.int64)
            ref_pages = (
                full_to_swa[req_to_token[req_idx, pos].to(torch.int64)].to(torch.int64)
                // _PAGE_SIZE
            )
            torch.testing.assert_close(got_pages, ref_pages)

    def test_pack_draft_smalls_matches_jax_packer(self):
        """Torch slab layout matches Phase 1 weights.pack_dflash_smalls bit-for-bit."""
        cfg = DFlashMKConfig.for_muse_spark(b=1)
        draft, jnp_w = _make_smalls_pair(cfg)
        smalls_pt, final_norm_pt = pack_draft_smalls(draft, cfg)
        smalls_jax, final_norm_jax = pack_jax_dflash_smalls(jnp_w, cfg=cfg)

        self.assertEqual(smalls_pt.dtype, torch.float32)
        self.assertEqual(final_norm_pt.dtype, torch.float32)
        np.testing.assert_array_equal(smalls_pt.numpy(), np.asarray(smalls_jax))
        np.testing.assert_array_equal(final_norm_pt.numpy(), np.asarray(final_norm_jax))

    @parameterized.expand(
        [
            ("greedy_i64", True, torch.int64),
            ("greedy_i32", True, torch.int32),
            ("sampled_i64", False, torch.int64),
            ("sampled_i32", False, torch.int32),
        ]
    )
    def test_draft_from_candidates_matches_lattice_walk(
        self, _name: str, greedy: bool, anchor_dtype: torch.dtype
    ):
        """score_lattice + draft_from_candidates preserves walks and anchor dtype."""
        model = _selector_model()
        draft_hidden = torch.randn(_SELECTOR_BS * _SELECTOR_GAMMA, _SELECTOR_HIDDEN)
        with torch.no_grad():
            cand_ids, unary = model.compute_candidates(draft_hidden)
        cand_ids_i32 = cand_ids.to(torch.int32)
        bonus_tokens = torch.randint(
            0, _SELECTOR_VOCAB, (_SELECTOR_BS,), dtype=anchor_dtype
        )
        rng_step = torch.tensor([5], dtype=torch.int64)
        if greedy:
            temperatures = torch.ones((_SELECTOR_BS,), dtype=torch.float32)
            top_ks = torch.ones((_SELECTOR_BS,), dtype=torch.int32)
        else:
            temperatures = torch.tensor([0.7, 1.0, 1.3], dtype=torch.float32)
            top_ks = torch.tensor([64, 1, 64], dtype=torch.int32)

        with torch.no_grad():
            out = draft_from_candidates(
                model,
                candidate_ids=cand_ids_i32,
                unary_logits=unary,
                draft_hidden=draft_hidden,
                bonus_tokens=bonus_tokens,
                temperatures=temperatures,
                top_ks=top_ks,
                rng_step=rng_step,
            )
            cids_scored, scores = score_lattice(
                model.candidate_selector,
                draft_hidden=draft_hidden.view(_SELECTOR_BS, _SELECTOR_GAMMA, -1),
                candidate_ids=cand_ids_i32.view(_SELECTOR_BS, _SELECTOR_GAMMA, -1).to(
                    anchor_dtype
                ),
                unary_logits=unary,
                anchor_tokens=bonus_tokens,
            )

        self.assertEqual(out.candidate_ids.dtype, anchor_dtype)
        self.assertEqual(out.draft_tokens.dtype, anchor_dtype)
        self.assertEqual(out.verify_tokens.dtype, anchor_dtype)
        torch.testing.assert_close(
            out.verify_tokens.view(_SELECTOR_BS, _SELECTOR_GAMMA + 1),
            torch.cat([bonus_tokens[:, None], out.draft_tokens], dim=1),
        )
        if greedy:
            ref_tokens = walk_lattice(
                candidate_ids=cids_scored,
                scores=scores,
                choose=lambda row, _slot: torch.argmax(row, dim=-1),
            )
            torch.testing.assert_close(out.draft_tokens, ref_tokens)
        else:
            ref_tokens, ref_logits, ref_verify = sample_drafts(
                cids_scored,
                scores,
                bonus_tokens,
                temperatures,
                top_ks,
                rng_step,
                0,
                dense=False,
            )
            torch.testing.assert_close(out.draft_tokens, ref_tokens)
            torch.testing.assert_close(out.candidate_logits, ref_logits)
            torch.testing.assert_close(out.verify_tokens, ref_verify)

    def test_build_lattice_matches_core_with_score_lattice_split(self):
        model = _selector_model()
        hidden = torch.randn(_SELECTOR_BS, _SELECTOR_GAMMA, _SELECTOR_HIDDEN)
        anchors = torch.randint(0, _SELECTOR_VOCAB, (_SELECTOR_BS,))
        with torch.no_grad():
            ids, scores = build_lattice(model, hidden, anchors)
            cids_flat, unary = model.compute_candidates(
                hidden.reshape(_SELECTOR_BS * _SELECTOR_GAMMA, -1)
            )
            core_ids = cids_flat.view(_SELECTOR_BS, _SELECTOR_GAMMA, -1)
            core_scores = model.candidate_selector.build_lattice(
                candidate_ids=core_ids,
                unary_logits=unary.view(_SELECTOR_BS, _SELECTOR_GAMMA, -1),
                hidden_states=hidden,
                anchor_token_ids=anchors,
            )
        torch.testing.assert_close(ids, core_ids)
        torch.testing.assert_close(scores, core_scores)

    def test_dflash_step_kernel_envs_default_off(self):
        self.assertIs(tpu_envs.SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL.get(), False)
        self.assertIs(tpu_envs.SGLANG_TPU_DFLASH_FUSED_KV_WRITER.get(), False)
        self.assertIs(tpu_envs.SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK.get(), False)
        self.assertEqual(tpu_envs.SGLANG_TPU_DFLASH_DRAFT_PARITY_STEPS.get(), 0)

    def test_step_kernel_flags_off_skips_parallel_context(self):
        env_values = _env_patches(megakernel=False, kv_writer=False, head_topk=False)
        with (
            patch.multiple(
                tpu_envs,
                **{
                    name: SimpleNamespace(get=lambda v=val: v)
                    for name, val in env_values.items()
                },
            ),
            patch(
                "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.get_parallel",
                side_effect=AssertionError("get_parallel must not be called when off"),
            ),
            patch(
                "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.get_disagg",
                side_effect=AssertionError("get_disagg must not be called when off"),
            ),
        ):
            self.assertEqual(
                _step_kernel_flags(
                    draft_model=_dummy_dflash_model(),
                    draft_config=SimpleNamespace(is_mla=True),
                ),
                (False, False),
            )

    @parameterized.expand(
        [
            ("megakernel_only", True, True, False, (True, False)),
            ("kv_writer_only", False, False, True, (False, True)),
            ("both_enabled", True, True, True, (True, True)),
        ]
    )
    def test_step_kernel_flags_valid_combinations(
        self,
        _name: str,
        megakernel: bool,
        head_topk: bool,
        kv_writer: bool,
        expected: tuple[bool, bool],
    ):
        env_values = _env_patches(
            megakernel=megakernel, kv_writer=kv_writer, head_topk=head_topk
        )
        parallel = SimpleNamespace(
            tp_size=8, attn_dp_enabled=False, pp_size=1, attn_dcp_size=1
        )
        disagg = SimpleNamespace(disaggregation_mode="null")
        with (
            patch.multiple(
                tpu_envs,
                **{
                    name: SimpleNamespace(get=lambda v=val: v)
                    for name, val in env_values.items()
                },
            ),
            patch(
                "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.get_disagg",
                return_value=disagg,
            ),
        ):
            got = _step_kernel_flags(
                draft_model=_dummy_dflash2_model(),
                draft_config=SimpleNamespace(is_mla=False),
            )
            self.assertEqual(got, expected)

    @parameterized.expand(
        [
            (
                "head_topk_without_megakernel",
                {"megakernel": False, "head_topk": True},
                {},
                "null",
                False,
                True,
                "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK",
            ),
            (
                "megakernel_without_head_topk",
                {"megakernel": True, "head_topk": False},
                {},
                "null",
                False,
                True,
                "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK",
            ),
            (
                "tp_not_8",
                {},
                {"tp_size": 4},
                "null",
                False,
                True,
                "tensor-parallel size other than 8",
            ),
            (
                "dp_attention",
                {},
                {"attn_dp_enabled": True},
                "null",
                False,
                True,
                "DP attention",
            ),
            (
                "pipeline_parallel",
                {},
                {"pp_size": 2},
                "null",
                False,
                True,
                "pipeline parallelism",
            ),
            (
                "decode_context_parallel",
                {},
                {"attn_dcp_size": 2},
                "null",
                False,
                True,
                "decode context parallelism",
            ),
            (
                "pd_prefill",
                {},
                {},
                "prefill",
                False,
                True,
                "P/D disaggregation",
            ),
            (
                "pd_decode",
                {},
                {},
                "decode",
                False,
                True,
                "P/D disaggregation",
            ),
            (
                "draft_kv_ring",
                {"kv_ring": True},
                {},
                "null",
                False,
                True,
                "draft KV ring",
            ),
            (
                "non_fp8_draft",
                {"fp8_draft": False},
                {},
                "null",
                False,
                True,
                "fp8 weight-only linears",
            ),
            (
                "mla_draft",
                {},
                {},
                "null",
                True,
                True,
                "MLA draft",
            ),
            (
                "non_dflash2_draft",
                {},
                {},
                "null",
                False,
                False,
                "other than DFlash2",
            ),
        ]
    )
    def test_step_kernel_flags_rejects_unsupported(
        self,
        _name: str,
        env_overrides: dict,
        parallel_overrides: dict,
        disagg_mode: str,
        is_mla: bool,
        is_dflash2: bool,
        expected_msg: str,
    ):
        env_values = _env_patches(**env_overrides)
        parallel_cfg = {
            "tp_size": 8,
            "attn_dp_enabled": False,
            "pp_size": 1,
            "attn_dcp_size": 1,
            **parallel_overrides,
        }
        parallel = SimpleNamespace(**parallel_cfg)
        disagg = SimpleNamespace(disaggregation_mode=disagg_mode)
        draft_model = _dummy_dflash2_model() if is_dflash2 else _dummy_dflash_model()
        with (
            patch.multiple(
                tpu_envs,
                **{
                    name: SimpleNamespace(get=lambda v=val: v)
                    for name, val in env_values.items()
                },
            ),
            patch(
                "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.get_disagg",
                return_value=disagg,
            ),
        ):
            with self.assertRaisesRegex(NotImplementedError, expected_msg):
                _step_kernel_flags(
                    draft_model=draft_model,
                    draft_config=SimpleNamespace(is_mla=is_mla),
                )

    def test_agentx_draft_mk_flag_only_adds_draft_mk_env(self):
        default_cfg = config_for(8)
        off_cfg = config_for(8, draft_mk=False)
        on_cfg = config_for(8, draft_mk=True)

        self.assertEqual(default_cfg, off_cfg)
        self.assertEqual(on_cfg["server_args"], off_cfg["server_args"])
        self.assertTrue(set(off_cfg["runtime_env"]).isdisjoint(DRAFT_MK_ENV))
        self.assertEqual(
            on_cfg["runtime_env"],
            {**off_cfg["runtime_env"], **DRAFT_MK_ENV},
        )

    @parameterized.expand(
        [
            ("greedy", True, False, True),
            ("candidates_sampled", False, True, True),
            ("dense_sampled", False, False, False),
        ]
    )
    def test_step_kernels_serve_truth_table(
        self,
        _name: str,
        greedy: bool,
        target_candidates: bool,
        expected: bool,
    ):
        zeros = torch.zeros((4,), dtype=torch.int64)
        bucket = BucketState(
            key=zeros,
            state=SpecState(bonus_tokens=zeros, seq_lens=zeros, req_pool_indices=zeros),
            live_mask=torch.ones((4,), dtype=torch.bool),
            temperatures=None if greedy else torch.ones((4,), dtype=torch.float32),
            top_ks=None if greedy else torch.full((4,), 16, dtype=torch.int32),
            target_candidates=target_candidates,
        )
        self.assertIs(TpuBlockSpecWorker._step_kernels_serve(bucket), expected)

    @parameterized.expand(
        [
            ("n_req_0", 0, torch.float8_e4m3fn, None),
            ("n_req_17", 17, torch.float8_e4m3fn, None),
            ("fp8", 4, torch.float8_e4m3fn, "fp8_e4m3"),
            ("bf16", 4, torch.bfloat16, "bfloat16"),
        ]
    )
    def test_draft_config_bounds_and_kv_dtype(
        self, _name: str, n_req: int, kv_dtype: torch.dtype, expected_kv: str | None
    ):
        if expected_kv is None:
            with self.assertRaises(NotImplementedError):
                draft_config(n_req=n_req, tp=8, kv_dtype=kv_dtype)
        else:
            cfg = draft_config(n_req=n_req, tp=8, kv_dtype=kv_dtype)
            self.assertEqual(cfg.n_req, n_req)
            self.assertEqual(cfg.kv_dtype, expected_kv)

    def test_check_draft_model_rejects_packed_kv_and_excess_slack(self):
        """check_draft_model enforces unpacked fp8 KV and host_len_slack <= 258."""
        cfg = DFlashMKConfig.for_muse_spark(b=1)
        draft = _check_draft_model_stub(cfg)
        kv_pool_packed = SimpleNamespace(
            store_dtype=torch.float8_e4m3fn, kv_pack_heads=2, page_size=cfg.page_size
        )
        kv_pool_ok = SimpleNamespace(
            store_dtype=torch.float8_e4m3fn, kv_pack_heads=1, page_size=cfg.page_size
        )
        with patch(
            "sglang_tpu.megakernels.dflash_megakernel.torch_ops.get_group_rank_size",
            return_value=(3, 8),
        ):
            with self.assertRaisesRegex(NotImplementedError, "packed KV pool"):
                check_draft_model(draft, kv_pool=kv_pool_packed, host_len_slack=4)
            with self.assertRaisesRegex(NotImplementedError, "headroom"):
                check_draft_model(draft, kv_pool=kv_pool_ok, host_len_slack=259)
            geom = check_draft_model(draft, kv_pool=kv_pool_ok, host_len_slack=258)
            self.assertEqual(geom.aux_start, 3 * (cfg.hidden // cfg.tp))
            self.assertEqual(geom.aux_width, cfg.hidden // cfg.tp)
            self.assertEqual(geom.window, cfg.sliding_window)
            # An HF window one token wider than the kernel's is another model.
            draft.get_attention_sliding_window_size = lambda: cfg.sliding_window
            with self.assertRaisesRegex(NotImplementedError, "sliding-window"):
                check_draft_model(draft, kv_pool=kv_pool_ok, host_len_slack=4)

    @parameterized.expand(
        [
            ("real_greedy", 0.0, False, False),
            ("real_candidates", 0.0, False, True),
            ("simulated_real_tokens", 3.0, True, False),
            ("simulated", 3.0, False, False),
        ]
    )
    def test_fused_commit_matches_unfused_accept(
        self,
        _name: str,
        simulate_acc_len: float,
        simulate_real_tokens: bool,
        sampled: bool,
    ):
        """The commit program accepts as the unfused op of its mode does and hands
        the writer the rows and lengths that accept committed."""
        worker, writes = _commit_worker(
            simulate_acc_len=simulate_acc_len,
            simulate_real_tokens=simulate_real_tokens,
        )
        bucket, draft_result, logits_output = _commit_inputs(sampled=sampled)
        state = bucket.state
        forced = None
        if simulate_acc_len > 0:
            forced = (
                torch.full((_STEP_PBS,), 2, dtype=torch.int64),
                torch.full((_STEP_PBS,), 9, dtype=torch.int64),
                torch.full((_STEP_PBS, _STEP_WIDTH - 1), 9, dtype=torch.int64),
            )
        accept = TpuBlockSpecWorker._fused_commit(
            worker, bucket, draft_result, logits_output, forced
        )

        top_ids = logits_output.next_token_global_top_k_token_ids
        expected_rng_step = [0]
        if forced is not None and simulate_real_tokens:
            expected = spec_ops.accept_real_draft_top_k_step(
                top_ids,
                draft_result.draft_tokens,
                forced[0],
                draft_result.num_verify_drafts,
                state.seq_lens,
                bucket.live_mask,
            )
        elif forced is not None:
            expected = spec_ops.finalize_accept(
                forced[2], forced[0], forced[1], state.seq_lens, bucket.live_mask
            )
        elif sampled:
            expected, advanced = spec_ops.accept_top_k_candidates_step(
                logits_output.next_token_global_top_k_logits,
                top_ids,
                draft_result.draft_tokens,
                draft_result.num_verify_drafts,
                *draft_result.draft_candidates,
                bucket.temperatures,
                bucket.top_ks,
                state.seq_lens,
                bucket.live_mask,
                torch.zeros((1,), dtype=torch.int64),
                False,
            )
            expected_rng_step = advanced.tolist()
        else:
            expected = spec_ops.accept_greedy_top_k_step(
                top_ids,
                draft_result.draft_tokens,
                draft_result.num_verify_drafts,
                state.seq_lens,
                bucket.live_mask,
            )
        self.assertEqual(
            [field.tolist() for field in accept],
            [field.tolist() for field in expected],
        )
        self.assertEqual(worker._rng_step.tolist(), expected_rng_step)
        (write,) = writes
        self.assertIs(write["commit_lens"], accept.accept_lens)
        self.assertIs(write["cache_loc_2d"], worker._step_swa_rows.cache_locs)
        self.assertIs(write["positions"], worker._step_swa_rows.flat_positions)
        self.assertIs(write["target_hidden"], logits_output.hidden_states)
        self.assertEqual(worker._step_kv_fence_tail.tolist(), [7.0])

    def test_draft_step_feeds_megakernel_the_selected_block(self):
        """The draft step gives the megakernel select_block_step's block and returns
        that op's rows next to drafts built from the megakernel's candidates."""
        gamma = _STEP_WIDTH - 1
        calls: list[dict] = []

        def draft_block(
            model, *, input_ids, positions, post_block_lens, window_plan, kv_bufs
        ):
            calls.append(
                dict(
                    input_ids=input_ids,
                    positions=positions,
                    post_block_lens=post_block_lens,
                )
            )
            hidden = torch.randn(_STEP_PBS * gamma, _SELECTOR_HIDDEN)
            candidate_ids, unary_logits = model.compute_candidates(hidden)
            return candidate_ids.to(torch.int32), unary_logits, hidden

        with patch(
            "sglang_tpu.megakernels.dflash_megakernel.torch_ops.draft_block",
            draft_block,
        ):
            worker, _ = _draft_step_worker()
        seq_lens = torch.tensor([10, 300, 0])
        slots = torch.arange(_STEP_PBS * 2 * _STEP_WIDTH).view(_STEP_PBS, -1)
        # Two slot maps of 2 * capacity candidates each, then the committed base.
        verify_plan = torch.cat([slots, slots + 1000, seq_lens[:, None]], dim=1)
        bonus_tokens = torch.tensor([3, 4, 0])
        live_mask = torch.tensor([True, True, False])
        rng_step = torch.zeros((1,), dtype=torch.int64)
        step = worker._draft_step_op(
            verify_plan=verify_plan,
            seq_lens=seq_lens,
            bonus_tokens=bonus_tokens,
            live_mask=live_mask,
            rng_step=rng_step,
            window_plan=torch.zeros((_STEP_PBS, _PAGES_PER_REQ + 1), dtype=torch.int32),
            temperatures=torch.ones(_STEP_PBS),
            top_ks=torch.ones(_STEP_PBS, dtype=torch.int32),
        )
        reference = spec_ops.select_block_step(
            verify_plan,
            2,
            seq_lens,
            _STEP_WIDTH,
            bonus_tokens,
            live_mask,
            31,
            _STEP_WIDTH,
            rng_step,
        )
        (call,) = calls
        self.assertEqual(
            [
                call["input_ids"].tolist(),
                call["positions"].tolist(),
                call["post_block_lens"].tolist(),
            ],
            [
                reference.draft_inputs.input_ids.tolist(),
                reference.draft_inputs.positions.tolist(),
                reference.draft_inputs.seq_lens.tolist(),
            ],
        )
        self.assertEqual(
            [rows.cache_locs.tolist() for rows in step.rows],
            [rows.cache_locs.tolist() for rows in reference.rows],
        )
        self.assertEqual(step.next_rng_step.tolist(), [1])
        verify_tokens = step.verify_tokens.view(_STEP_PBS, _STEP_WIDTH)
        self.assertEqual(verify_tokens[:, 0].tolist(), bonus_tokens.tolist())
        self.assertEqual(verify_tokens[:, 1:].tolist(), step.draft_tokens.tolist())
        self.assertEqual(
            (tuple(step.candidate_ids.shape), step.candidate_ids.dtype),
            ((_STEP_PBS, gamma, _SELECTOR_TOP_K), bonus_tokens.dtype),
        )


if __name__ == "__main__":
    unittest.main()
