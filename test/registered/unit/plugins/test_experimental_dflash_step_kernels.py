# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Phase 2 DFlash2 step-kernel wiring and contracts."""

from __future__ import annotations

import contextlib
import importlib.util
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
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.managers.cache_controller import BatchDoneCounter
from sglang.srt.mem_cache.memory_pool import KVCache
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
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
from sglang_tpu.experimental.speculative.block_spec_worker import (
    TpuBlockSpecWorker,
    draft_parity_stats,
)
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
from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool, TpuSeqAlongLaneKVPool
from sglang_tpu.megakernels.dflash_megakernel import torch_ops
from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFLASH_SMALL_ROWS,
    DFlashMKConfig,
)
from sglang_tpu.megakernels.dflash_megakernel.torch_ops import (
    MAX_DRAFT_REQUESTS,
    _local_block_embedding,
    check_draft_model,
    draft_config,
    draft_window_plan,
    max_draft_requests,
    pack_draft_smalls,
    window_plan_slack,
)
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    LAYER_WEIGHT_NAMES,
)
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    pack_dflash_smalls as pack_jax_dflash_smalls,
)
from sglang_tpu.models.muse_spark import _rms_normalize
from sglang_tpu.models.muse_spark_omni import _NormalizedEmbedding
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


def _vocab_embedding() -> VocabParallelEmbedding:
    """A VocabParallelEmbedding shell: the type the step kernels embed through."""
    embedding = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(embedding)
    return embedding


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
    draft.embed_tokens = _NormalizedEmbedding(_vocab_embedding(), 1e-5)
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
_HAS_PALLAS_EXPORT = bool(
    importlib.util.find_spec("jax") and importlib.util.find_spec("torch_tpu")
)


def _meta(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="meta")


def _kv_pool_shape(cfg: DFlashMKConfig) -> tuple[int, ...]:
    """[pages, tokens per page, packed KV heads, K/V lanes per head, head_dim]."""
    return (64, cfg.page_size, cfg.kv_heads_packed, cfg.kv_packing, cfg.head_dim)


@contextlib.contextmanager
def _cpu_export():
    """Build a step-kernel program on the host: trace and export it over an 8-rank
    mesh, with the native kernel registry and its execution stubbed out."""
    from torch_tpu._internal.pallas import pallas

    from sglang.test.cpu_test_utils import get_cpu_export_mesh

    mesh = get_cpu_export_mesh(("model",), (8,), tuple(range(8)))

    def placeholder(aval, sharding, mesh):
        spec = None if sharding is None else sharding.spec
        return _meta(
            pallas.get_local_shape(aval.shape, mesh, spec),
            pallas.JAX_TO_TORCH_DTYPE_MAP[aval.dtype],
        )

    with (
        patch("sglang_tpu.oneshot_collectives._get_mesh", return_value=mesh),
        patch("sglang_tpu.pallas_jax_op._torch_placeholder", side_effect=placeholder),
        patch.object(pallas.tpu_torch_pallas, "register_custom_kernel"),
        patch.object(
            pallas.tpu_torch_pallas,
            "call_custom_kernel",
            side_effect=lambda *_, **kwargs: kwargs["output_shapes"],
        ),
    ):
        yield


def _writer_tail(
    *,
    target_hidden: torch.Tensor,
    positions: torch.Tensor,
    cache_loc_2d: torch.Tensor,
    commit_lens: torch.Tensor,
) -> torch.Tensor:
    """A stand-in for the fused writer: a tail that changes with each of its inputs."""
    return torch.stack(
        [
            commit_lens.sum().float(),
            cache_loc_2d.sum().float(),
            positions.sum().float(),
            target_hidden.float().sum(),
        ]
    )


def _step_op_compiler(traced: bool):
    """compile_step_op for a test worker: the function itself, or one traced graph
    of it, as the recipe's tracer builds on the TPU."""
    if not traced:
        return lambda fn: fn

    def _compile(fn):
        compiled_graphs = 0

        def _counting_eager(gm, example_inputs):
            del example_inputs
            nonlocal compiled_graphs
            compiled_graphs += 1
            return gm.forward

        compiled = torch.compile(
            torch.no_grad()(fn), backend=_counting_eager, fullgraph=True
        )

        def _run(*args, **kwargs):
            # TestExperimentalDflashStepKernels.setUp disables Dynamo for eager
            # @compiled_op reference calls; re-enable it so fullgraph=True traces.
            with torch._dynamo.config.patch(disable=False):
                out = compiled(*args, **kwargs)
            assert compiled_graphs >= 1, (
                "expected torch.compile(fullgraph=True) to compile at least one frame"
            )
            return out

        return _run

    return _compile


def _commit_worker(
    *, simulate_acc_len: float, simulate_real_tokens: bool, traced: bool
):
    """A TpuBlockSpecWorker stand-in holding what the fused commit reads, with the
    KV writer replaced by _writer_tail."""
    worker = SimpleNamespace(
        _block_draft_worker=SimpleNamespace(
            fused_write_draft_kv=_writer_tail,
            compile_step_op=_step_op_compiler(traced),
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
    return worker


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


def _draft_step_worker(*, traced: bool):
    """A TpuDflashDraftWorker stand-in with its draft step built; the caller patches
    torch_ops.draft_block around the build."""
    model = _selector_model()
    worker = SimpleNamespace(
        _dflash_model=model,
        draft_kv_pool=lambda: SimpleNamespace(kv_buffer=[]),
        mask_token_id=31,
        block_width=_STEP_WIDTH,
        compile_step_op=_step_op_compiler(traced),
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
            for lead in (0, 4, 8)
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
            ("megakernel_only", True, True, False, "null", (True, False)),
            ("kv_writer_only", False, False, True, "null", (False, True)),
            ("both_enabled", True, True, True, "null", (True, True)),
            ("pd_decode_both_enabled", True, True, True, "decode", (True, True)),
            ("pd_decode_kv_writer_only", False, False, True, "decode", (False, True)),
        ]
    )
    def test_step_kernel_flags_valid_combinations(
        self,
        _name: str,
        megakernel: bool,
        head_topk: bool,
        kv_writer: bool,
        disagg_mode: str,
        expected: tuple[bool, bool],
    ):
        env_values = _env_patches(
            megakernel=megakernel, kv_writer=kv_writer, head_topk=head_topk
        )
        parallel = SimpleNamespace(
            tp_size=8, attn_dp_enabled=False, pp_size=1, attn_dcp_size=1
        )
        disagg = SimpleNamespace(disaggregation_mode=disagg_mode)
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
            patch(
                "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.pd_decode_draft_prefill",
                return_value=False,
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
                False,
                True,
                "tensor-parallel size other than 8",
            ),
            (
                "pd_decode_tp_not_8",
                {},
                {"tp_size": 4},
                "decode",
                False,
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
                False,
                True,
                "P/D prefill",
            ),
            (
                "pd_decode_draft_prefill",
                {},
                {},
                "decode",
                True,
                False,
                True,
                "P/D decode-side draft prefill",
            ),
            (
                "draft_kv_ring",
                {"kv_ring": True},
                {},
                "null",
                False,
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
                False,
                True,
                "fp8 weight-only linears",
            ),
            (
                "mla_draft",
                {},
                {},
                "null",
                False,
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
        decode_draft_prefill: bool,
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
            patch(
                "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.pd_decode_draft_prefill",
                return_value=decode_draft_prefill,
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
            ("greedy", 4, True, False, True),
            ("candidates_sampled", 4, False, True, True),
            ("dense_sampled", 4, False, False, False),
            ("largest_kernel_bucket", 16, True, False, True),
            ("bucket_past_the_kernels", 17, True, False, False),
        ]
    )
    def test_step_kernels_serve_truth_table(
        self,
        _name: str,
        padded_bs: int,
        greedy: bool,
        target_candidates: bool,
        expected: bool,
    ):
        """The step kernels take greedy and candidate-sampled buckets up to their
        largest built variant; every other bucket keeps the unfused programs."""
        zeros = torch.zeros((padded_bs,), dtype=torch.int64)
        bucket = BucketState(
            key=zeros,
            state=SpecState(bonus_tokens=zeros, seq_lens=zeros, req_pool_indices=zeros),
            live_mask=torch.ones((padded_bs,), dtype=torch.bool),
            temperatures=(
                None if greedy else torch.ones((padded_bs,), dtype=torch.float32)
            ),
            top_ks=(
                None if greedy else torch.full((padded_bs,), 16, dtype=torch.int32)
            ),
            target_candidates=target_candidates,
        )
        worker = SimpleNamespace(_step_kernel_max_bs=MAX_DRAFT_REQUESTS)
        self.assertIs(TpuBlockSpecWorker._step_kernels_serve(worker, bucket), expected)

    @parameterized.expand(
        [
            ("n_req_0", 0, 4, torch.float8_e4m3fn, None),
            ("n_req_17", 17, 4, torch.float8_e4m3fn, None),
            ("bs8_n_req_9", 9, 8, torch.float8_e4m3fn, None),
            ("bad_bs_6", 1, 6, torch.float8_e4m3fn, None),
            ("fp8_bs4", 4, 4, torch.float8_e4m3fn, "fp8_e4m3"),
            ("bf16_bs4", 4, 4, torch.bfloat16, "bfloat16"),
            ("fp8_bs8_b1", 1, 8, torch.float8_e4m3fn, "fp8_e4m3"),
            ("fp8_bs8_b2", 2, 8, torch.float8_e4m3fn, "fp8_e4m3"),
            ("fp8_bs8_b8", 8, 8, torch.float8_e4m3fn, "fp8_e4m3"),
        ]
    )
    def test_draft_config_bounds_and_kv_dtype(
        self,
        _name: str,
        n_req: int,
        block_size: int,
        kv_dtype: torch.dtype,
        expected_kv: str | None,
    ):
        if expected_kv is None:
            with self.assertRaises(NotImplementedError):
                draft_config(
                    n_req=n_req, tp=8, kv_dtype=kv_dtype, block_size=block_size
                )
        else:
            cfg = draft_config(
                n_req=n_req, tp=8, kv_dtype=kv_dtype, block_size=block_size
            )
            self.assertEqual(cfg.n_req, n_req)
            self.assertEqual(cfg.block_size, block_size)
            self.assertEqual(cfg.kv_dtype, expected_kv)

    def test_max_draft_requests_and_check_draft_model_block_size_8(self):
        """block_size=8 caps step kernels at 8 requests (R<=64), passes check_draft_model
        with host_len_slack=8, and unsupported block sizes fail loudly."""
        self.assertEqual(max_draft_requests(4), 16)
        self.assertEqual(max_draft_requests(8), 8)
        for bad_bs in (2, 6, 16):
            with self.assertRaises(NotImplementedError):
                max_draft_requests(bad_bs)

        cfg = DFlashMKConfig.for_muse_spark(b=1, block_size=8)
        draft = _check_draft_model_stub(cfg)
        pages = torch.empty((3, cfg.page_size, 1, 4, cfg.head_dim), device="meta")
        kv_pool_ok = SimpleNamespace(
            store_dtype=torch.float8_e4m3fn,
            kv_pack_heads=1,
            page_size=cfg.page_size,
            kv_buffer=[pages],
        )
        with patch(
            "sglang_tpu.megakernels.dflash_megakernel.torch_ops.get_group_rank_size",
            return_value=(3, 8),
        ):
            geom = check_draft_model(draft, kv_pool=kv_pool_ok, host_len_slack=8)
            self.assertEqual(geom.block_size, 8)
            draft.block_size = 6
            with self.assertRaisesRegex(NotImplementedError, "block_size"):
                check_draft_model(draft, kv_pool=kv_pool_ok, host_len_slack=6)

    def test_check_draft_model_rejects_packed_kv_and_excess_slack(self):
        """check_draft_model enforces unpacked fp8 KV and host_len_slack <= 258."""
        cfg = DFlashMKConfig.for_muse_spark(b=1)
        draft = _check_draft_model_stub(cfg)
        # [pages, tokens per page, packed KV heads, K/V lanes per head, head_dim].
        pages = torch.empty((3, cfg.page_size, 1, 4, cfg.head_dim), device="meta")
        kv_pool_packed = SimpleNamespace(
            store_dtype=torch.float8_e4m3fn,
            kv_pack_heads=2,
            page_size=cfg.page_size,
            kv_buffer=[pages],
        )
        kv_pool_ok = SimpleNamespace(
            store_dtype=torch.float8_e4m3fn,
            kv_pack_heads=1,
            page_size=cfg.page_size,
            kv_buffer=[pages],
        )
        # A sequence-along-lane pool keeps the tokens of a page on the last axis.
        kv_pool_lane = SimpleNamespace(
            store_dtype=torch.float8_e4m3fn,
            kv_pack_heads=1,
            page_size=cfg.page_size,
            kv_buffer=[pages.permute(0, 2, 3, 4, 1)],
        )
        kv_pool_sal = object.__new__(TpuSeqAlongLaneKVPool)
        kv_pool_sal.store_dtype = torch.float8_e4m3fn
        kv_pool_sal.kv_pack_heads = 1
        kv_pool_sal.page_size = cfg.page_size
        kv_pool_sal.kv_buffer = [pages.permute(0, 2, 3, 4, 1)]
        with patch(
            "sglang_tpu.megakernels.dflash_megakernel.torch_ops.get_group_rank_size",
            return_value=(3, 8),
        ):
            with self.assertRaisesRegex(NotImplementedError, "packed KV pool"):
                check_draft_model(draft, kv_pool=kv_pool_packed, host_len_slack=4)
            with self.assertRaisesRegex(NotImplementedError, "headroom"):
                check_draft_model(draft, kv_pool=kv_pool_ok, host_len_slack=259)
            with self.assertRaisesRegex(NotImplementedError, "KV page layout"):
                check_draft_model(draft, kv_pool=kv_pool_lane, host_len_slack=4)
            with self.assertRaisesRegex(NotImplementedError, "SEQ_ALONG_LANE"):
                check_draft_model(draft, kv_pool=kv_pool_sal, host_len_slack=4)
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
            # name, megakernel first-slot token of row 1, greedy,
            # (slot0_matches, slot0_outside, slot0_gap_milli_max, token_matches)
            ("identical", 20, True, (2, 0, 0, 6)),
            ("near_tie_flip", 21, True, (1, 0, 4, 5)),
            ("clear_miss", 23, True, (1, 0, 900, 5)),
            ("outside_reference_candidates", 99, True, (1, 1, 0, 5)),
            ("sampled_bucket", 21, False, (-1, 0, 0, -1)),
        ]
    )
    def test_draft_parity_stats_separates_tie_flips_from_real_misses(
        self, _name: str, row1_token: int, greedy: bool, expected: tuple
    ):
        """The probe's first-slot fields tell a near-tie flip (small reference score
        gap) from a clear miss and from a token outside the reference candidates."""
        # Two live rows, gamma 3, K 4; row r's slot s candidates are 10r + 10 + s + k.
        reference_ids = (
            torch.arange(4).view(1, 1, 4)
            + torch.arange(3).view(1, 3, 1)
            + torch.tensor([10, 20]).view(2, 1, 1)
        )
        reference_scores = torch.zeros(2, 3, 4, 4)
        # Row 1's first slot: candidate 0 leads candidate 1 by 0.004 and candidate 3 by 0.9.
        reference_scores[1, 0] = torch.tensor([1.0, 0.996, 0.5, 0.1])
        reference_scores[0, 0] = torch.tensor([1.0, 0.2, 0.2, 0.2])
        reference_tokens = reference_ids[:, :, 0].clone()
        tokens = reference_tokens.clone()
        tokens[1, 0] = row1_token
        stats = draft_parity_stats(
            tokens=tokens,
            candidate_ids=reference_ids.to(torch.int32),
            reference_tokens=reference_tokens,
            reference_ids=reference_ids,
            reference_scores=reference_scores,
            greedy=greedy,
        )
        self.assertEqual(
            (
                stats.slot0_matches,
                stats.slot0_outside,
                stats.slot0_gap_milli_max,
                stats.token_matches,
            ),
            expected,
        )
        self.assertEqual(
            (stats.tokens, stats.candidates_shared, stats.candidates, stats.slot0),
            (6, 24, 24, 2),
        )

    @parameterized.expand([("normalized", 1e-5), ("plain", None)])
    def test_local_block_embedding_sums_to_the_draft_forward_embedding(
        self, _name: str, norm_eps: float | None
    ):
        """The ranks' shares the megakernel reduces sum to the embedding the draft
        forward takes, with Muse Spark's weightless input norm on top or without."""
        torch.manual_seed(11)
        ranks, vocab, hidden = 2, 12, 16
        table = torch.randn(vocab, hidden, dtype=torch.bfloat16)
        input_ids = torch.tensor([0, 5, 5, 11, 2])

        def rank_share(rank: int) -> torch.Tensor:
            # Each rank holds the rows of its own contiguous vocabulary shard.
            embedding = _vocab_embedding()
            owned = (input_ids * ranks // vocab) == rank
            embedding._embed_local_shard = lambda ids: torch.where(
                owned[:, None], table[ids], torch.zeros((), dtype=table.dtype)
            )
            draft = _dummy_dflash2_model()
            draft.embed_tokens = (
                embedding
                if norm_eps is None
                else _NormalizedEmbedding(embedding, norm_eps)
            )
            return _local_block_embedding(draft, input_ids)

        reduced = rank_share(0).float() + rank_share(1).float()
        expected = table[input_ids]
        if norm_eps is not None:
            expected = _rms_normalize(expected, norm_eps).to(table.dtype)
        self.assertEqual(reduced.tolist(), expected.float().tolist())

    @parameterized.expand(
        [
            ("untiled_b1_bs4", 1, 4),
            ("row_tiled_b8_bs4", 8, 4),
            ("bs8_b1", 1, 8),
            ("bs8_b2", 2, 8),
        ]
    )
    @unittest.skipUnless(_HAS_PALLAS_EXPORT, "requires JAX and TorchTPU")
    def test_draft_op_exports_from_serving_operands(
        self, _name: str, n_req: int, block_size: int
    ):
        """The draft megakernel program builds from per-rank operands shaped like the
        ones the draft step passes, and returns one row per draft slot."""
        cfg = draft_config(
            n_req=n_req, tp=8, kv_dtype=torch.float8_e4m3fn, block_size=block_size
        )
        rows = n_req * cfg.block_size
        fp8 = torch.float8_e4m3fn
        layer_shapes = {
            "aconv": (cfg.hidden, cfg.conv_proj_out),
            "mconv": (cfg.hidden, cfg.conv_proj_out),
            "qkv": (cfg.hidden, cfg.qkv_dim),
            "o": (cfg.q_dim, cfg.hidden),
            "gate_up": (cfg.hidden, cfg.gate_up_dim),
            "down": (cfg.inter_local, cfg.hidden),
        }
        operands = (
            _meta((n_req,), torch.int32),
            _meta((n_req * cfg.max_pages_per_req,), torch.int32),
            _meta((rows, cfg.hidden)),
            _meta((rows, cfg.head_dim // 2), torch.float32),
            _meta((rows, cfg.head_dim // 2), torch.float32),
            _meta((cfg.n_layers, DFLASH_SMALL_ROWS, cfg.hidden), torch.float32),
            _meta((8, cfg.hidden), torch.float32),
            _meta((cfg.hidden, cfg.v_pad), fp8),
            _meta((1, cfg.v_pad), torch.float32),
            *(
                _meta(layer_shapes[name], fp8)
                for name in LAYER_WEIGHT_NAMES
                for _ in range(cfg.n_layers)
            ),
            *(_meta(_kv_pool_shape(cfg), fp8) for _ in range(cfg.n_layers)),
        )
        with _cpu_export():
            torch_ops._draft_callable.cache_clear()
            candidate_ids, unary_logits, draft_hidden = torch_ops._draft_callable(cfg)(
                *operands
            )
            torch_ops._draft_callable.cache_clear()
        self.assertEqual(
            [
                (tuple(out.shape), out.dtype)
                for out in (candidate_ids, unary_logits, draft_hidden)
            ],
            [
                ((cfg.draft_rows, cfg.top_k), torch.int32),
                ((cfg.draft_rows, cfg.top_k), torch.float32),
                ((cfg.draft_rows, cfg.hidden), torch.bfloat16),
            ],
        )

    @unittest.skipUnless(_HAS_PALLAS_EXPORT, "requires JAX and TorchTPU")
    def test_writer_op_exports_from_serving_operands(self):
        """The fused writer program builds from the commit program's per-rank operands
        (two spans per request) and returns the fence tail before the aliased pools."""
        cfg = draft_config(n_req=3, tp=8, kv_dtype=torch.float8_e4m3fn)
        rows = cfg.n_req * cfg.block_size
        fp8 = torch.float8_e4m3fn
        aux_width = 5 * cfg.hidden // cfg.tp
        operands = (
            _meta((rows, aux_width)),
            *(_meta((2 * cfg.n_req,), torch.int32) for _ in range(3)),
            _meta((rows, cfg.head_dim // 2), torch.float32),
            _meta((rows, cfg.head_dim // 2), torch.float32),
            _meta((aux_width, cfg.hidden), fp8),
            _meta((1, cfg.hidden), torch.float32),
            _meta((cfg.hidden,)),
            *(_meta((cfg.hidden, cfg.qkv_dim), fp8) for _ in range(cfg.n_layers)),
            *(_meta((1, cfg.qkv_dim), torch.float32) for _ in range(cfg.n_layers)),
            *(_meta((cfg.head_dim,)) for _ in range(cfg.n_layers)),
            *(_meta(_kv_pool_shape(cfg), fp8) for _ in range(cfg.n_layers)),
        )
        with _cpu_export():
            torch_ops._writer_callable.cache_clear()
            outputs = torch_ops._writer_callable(
                rows=rows,
                num_layers=cfg.n_layers,
                max_span_len=cfg.block_size,
                q_size=cfg.q_dim,
                kv_size=cfg.kv_dim,
                head_dim=cfg.head_dim,
                rms_eps=cfg.rms_eps,
                tp=cfg.tp,
            )(*operands)
            torch_ops._writer_callable.cache_clear()
        self.assertEqual(
            [(tuple(out.shape), out.dtype) for out in outputs],
            [((1,), torch.float32)] + [(_kv_pool_shape(cfg), fp8)] * cfg.n_layers,
        )

    @parameterized.expand(
        [
            (f"{mode}_{'traced' if traced else 'eager'}", *params, traced)
            for mode, *params in (
                ("real_greedy", 0.0, False, False),
                ("real_candidates", 0.0, False, True),
                ("simulated_real_tokens", 3.0, True, False),
                ("simulated", 3.0, False, False),
            )
            for traced in (False, True)
        ]
    )
    def test_fused_commit_matches_unfused_accept(
        self,
        _name: str,
        simulate_acc_len: float,
        simulate_real_tokens: bool,
        sampled: bool,
        traced: bool,
    ):
        """The commit program accepts as the unfused op of its mode does and hands
        the writer the rows and lengths that accept committed; traced, it must
        also compile as one graph."""
        worker = _commit_worker(
            simulate_acc_len=simulate_acc_len,
            simulate_real_tokens=simulate_real_tokens,
            traced=traced,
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
        rows = worker._step_swa_rows
        self.assertEqual(
            worker._step_kv_fence_tail.tolist(),
            _writer_tail(
                target_hidden=logits_output.hidden_states,
                positions=rows.flat_positions,
                cache_loc_2d=rows.cache_locs,
                commit_lens=expected.accept_lens,
            ).tolist(),
        )

    @parameterized.expand([("eager", False), ("traced", True)])
    def test_draft_step_feeds_megakernel_the_selected_block(
        self, _name: str, traced: bool
    ):
        """The draft step gives the megakernel select_block_step's block and returns
        that op's rows next to drafts built from the megakernel's candidates;
        traced, it must also compile as one graph."""
        gamma = _STEP_WIDTH - 1

        def draft_block(
            model, *, input_ids, positions, post_block_lens, window_plan, kv_bufs
        ):
            # Deterministic in every block input, so a wrong block changes the drafts.
            seed = (input_ids.sum() + positions.sum() + post_block_lens.sum()).float()
            hidden = torch.cos(
                seed
                + torch.arange(_STEP_PBS * gamma * _SELECTOR_HIDDEN).view(
                    _STEP_PBS * gamma, _SELECTOR_HIDDEN
                )
            )
            candidate_ids, unary_logits = model.compute_candidates(hidden)
            return candidate_ids.to(torch.int32), unary_logits, hidden

        with patch(
            "sglang_tpu.megakernels.dflash_megakernel.torch_ops.draft_block",
            draft_block,
        ):
            worker, model = _draft_step_worker(traced=traced)
        seq_lens = torch.tensor([10, 300, 0])
        slots = torch.arange(_STEP_PBS * 2 * _STEP_WIDTH).view(_STEP_PBS, -1)
        # Two slot maps of 2 * capacity candidates each, then the committed base.
        verify_plan = torch.cat([slots, slots + 1000, seq_lens[:, None]], dim=1)
        bonus_tokens = torch.tensor([3, 4, 0])
        live_mask = torch.tensor([True, True, False])
        rng_step = torch.zeros((1,), dtype=torch.int64)
        temperatures = torch.ones(_STEP_PBS)
        top_ks = torch.tensor([1, 8, 1], dtype=torch.int32)
        step = worker._draft_step_op(
            verify_plan=verify_plan,
            seq_lens=seq_lens,
            bonus_tokens=bonus_tokens,
            live_mask=live_mask,
            rng_step=rng_step,
            window_plan=torch.zeros((_STEP_PBS, _PAGES_PER_REQ + 1), dtype=torch.int32),
            temperatures=temperatures,
            top_ks=top_ks,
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
        candidate_ids, unary_logits, draft_hidden = draft_block(
            model,
            input_ids=reference.draft_inputs.input_ids,
            positions=reference.draft_inputs.positions,
            post_block_lens=reference.draft_inputs.seq_lens,
            window_plan=None,
            kv_bufs=None,
        )
        expected = draft_from_candidates(
            model,
            candidate_ids=candidate_ids,
            unary_logits=unary_logits,
            draft_hidden=draft_hidden,
            bonus_tokens=bonus_tokens,
            temperatures=temperatures,
            top_ks=top_ks,
            rng_step=rng_step,
        )
        self.assertEqual(
            [
                step.draft_tokens.tolist(),
                step.candidate_ids.tolist(),
                step.verify_tokens.tolist(),
            ],
            [
                expected.draft_tokens.tolist(),
                expected.candidate_ids.tolist(),
                expected.verify_tokens.tolist(),
            ],
        )
        self.assertEqual(
            [rows.cache_locs.tolist() for rows in step.rows],
            [rows.cache_locs.tolist() for rows in reference.rows],
        )
        # Contiguous first_cache_locs prevents torch_tpu from emitting a separate
        # force_strides program at b >= 2.
        for rows, ref_rows in zip(step.rows, reference.rows):
            self.assertEqual(
                rows.first_cache_locs.tolist(), ref_rows.first_cache_locs.tolist()
            )
            self.assertTrue(rows.first_cache_locs.is_contiguous())
            self.assertEqual(rows.first_cache_locs.stride(), (1,))
        self.assertEqual(step.next_rng_step.tolist(), [1])
        verify_tokens = step.verify_tokens.view(_STEP_PBS, _STEP_WIDTH)
        self.assertEqual(verify_tokens[:, 0].tolist(), bonus_tokens.tolist())
        self.assertEqual(verify_tokens[:, 1:].tolist(), step.draft_tokens.tolist())
        self.assertEqual(
            (tuple(step.candidate_ids.shape), step.candidate_ids.dtype),
            ((_STEP_PBS, gamma, _SELECTOR_TOP_K), bonus_tokens.dtype),
        )

    @unittest.skipUnless(_HAS_PALLAS_EXPORT, "requires JAX and TorchTPU")
    def test_export_trace_keys_are_deterministic_and_cover_variant_params(self):
        """Exported program trace keys must stay identical across fresh builds
        (ranks/restarts) and differ whenever any static variant parameter changes."""
        base_cfg = draft_config(n_req=4, tp=8, kv_dtype=torch.float8_e4m3fn)
        base_writer = dict(
            rows=16,
            num_layers=5,
            max_span_len=4,
            q_size=1024,
            kv_size=128,
            head_dim=128,
            rms_eps=1e-5,
            tp=8,
        )
        with _cpu_export():
            torch_ops._draft_callable.cache_clear()
            draft_a = torch_ops._draft_callable(base_cfg)
            torch_ops._draft_callable.cache_clear()
            draft_b = torch_ops._draft_callable(base_cfg)
            self.assertEqual(draft_a.trace_key, draft_b.trace_key)
            self.assertEqual(draft_a.name, draft_b.name)

            draft_variants = (
                draft_config(n_req=8, tp=8, kv_dtype=torch.float8_e4m3fn),
                draft_config(n_req=4, tp=8, kv_dtype=torch.bfloat16),
                # Same total rows (R=16), different block_size (8 vs 4): must not collide.
                draft_config(n_req=2, tp=8, kv_dtype=torch.float8_e4m3fn, block_size=8),
                DFlashMKConfig.for_muse_spark(
                    b=4, conv_slice=True, tp=8, kv_dtype="fp8_e4m3"
                ),
            )
            for cfg in draft_variants:
                self.assertNotEqual(
                    torch_ops._draft_callable(cfg).trace_key, draft_a.trace_key
                )

            torch_ops._writer_callable.cache_clear()
            writer_a = torch_ops._writer_callable(**base_writer)
            torch_ops._writer_callable.cache_clear()
            writer_b = torch_ops._writer_callable(**base_writer)
            self.assertEqual(writer_a.trace_key, writer_b.trace_key)
            self.assertEqual(writer_a.name, writer_b.name)

            writer_diffs = (
                {"rows": 32},
                {"num_layers": 4},
                {"max_span_len": 8},
                {"q_size": 512},
                {"kv_size": 256},
                {"head_dim": 64},
                {"rms_eps": 1e-6},
                {"tp": 4},
            )
            for diff in writer_diffs:
                kw = dict(base_writer, **diff)
                self.assertNotEqual(
                    torch_ops._writer_callable(**kw).trace_key, writer_a.trace_key
                )
            torch_ops._draft_callable.cache_clear()
            torch_ops._writer_callable.cache_clear()

    @parameterized.expand(
        [
            ("flags_off", False, False, False),
            ("draft_mk", True, False, True),
            ("fused_writer", False, True, True),
            ("both_on", True, True, True),
        ]
    )
    def test_init_cuda_graphs_syncs_before_baseline_when_step_kernels_enabled(
        self, _name: str, draft_mk: bool, fused_writer: bool, expect_sync: bool
    ):
        """When step-kernel warmups run, init_cuda_graphs waits for their async
        compiles before snapshotting the recompilation baseline."""
        from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker

        calls: list[str] = []
        worker = object.__new__(TpuBlockSpecWorker)
        worker._sampled_drafts = False
        worker._draft_megakernel = draft_mk
        worker._fused_kv_writer = fused_writer
        worker._block_draft_worker = SimpleNamespace(seeds_draft_state=False)
        worker._warmup_draft_block_inputs = lambda: calls.append("block")
        worker._warmup_extend_draft_inputs = lambda: calls.append("extend")
        worker._warmup_step_kernels = lambda: calls.append("step_kernels")
        with (
            patch.object(
                TpuSpecWorker,
                "init_cuda_graphs",
                side_effect=lambda: calls.append("base"),
            ),
            patch(
                "sglang_tpu.experimental.speculative.block_spec_worker.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
            patch(
                "sglang_tpu.experimental.speculative.block_spec_worker.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "torch.accelerator.synchronize",
                side_effect=lambda: calls.append("sync"),
            ),
            patch(
                "sglang_tpu.experimental.speculative.block_spec_worker.snapshot_recompilation_baseline",
                side_effect=lambda: calls.append("snapshot"),
            ),
        ):
            worker.init_cuda_graphs()
        expected = ["base", "block", "extend"]
        if expect_sync:
            expected.extend(["step_kernels", "sync"])
        expected.append("snapshot")
        self.assertEqual(calls, expected)

    def test_stale_step_kernel_stashes_cleared_on_unfused_step(self):
        """A stale draft result or fence tail from an aborted fused step must be
        cleared before an unfused bucket runs select_step_rows or _accept."""
        from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker

        worker = object.__new__(TpuBlockSpecWorker)
        worker._draft_megakernel = True
        worker._fused_kv_writer = True
        worker._step_kernel_max_bs = 16
        worker._mask_token_id = 31
        worker._draft_block_width = 4
        worker.num_verify_rows = 4
        worker._rng_step = torch.zeros((1,), dtype=torch.int64)
        worker._block_draft_worker = SimpleNamespace(
            kv_ring=None, full_to_swa=object(), swa_ring_pool=None
        )
        worker._step_draft_result = object()
        worker._step_kv_fence_tail = torch.tensor([1.0])

        pbs = 20
        bucket = BucketState(
            key=torch.zeros(pbs, dtype=torch.int64),
            state=SpecState(
                bonus_tokens=torch.zeros(pbs, dtype=torch.int64),
                seq_lens=torch.zeros(pbs, dtype=torch.int64),
                req_pool_indices=torch.zeros(pbs, dtype=torch.int64),
            ),
            live_mask=torch.ones(pbs, dtype=torch.bool),
            temperatures=None,
            top_ks=None,
            target_candidates=False,
        )
        verify_input = SimpleNamespace(
            verify_plan=torch.zeros((pbs, 2 * 2 * 4 + 1), dtype=torch.int64),
            verify_plan_maps=2,
        )
        worker.select_step_rows(bucket, verify_input)
        self.assertIsNone(worker._step_draft_result)
        self.assertIsNone(worker._step_kv_fence_tail)

        worker._step_kv_fence_tail = torch.tensor([2.0])
        sentinel_accept = object()
        with patch.object(
            TpuSpecWorker, "_accept", return_value=sentinel_accept
        ) as super_accept:
            out = worker._accept(bucket, object(), object())
        self.assertIs(out, sentinel_accept)
        super_accept.assert_called_once()
        self.assertIsNone(worker._step_kv_fence_tail)

    def test_parity_steps_env_excluded_from_compile_cache_digest(self):
        """Toggling SGLANG_TPU_DFLASH_DRAFT_PARITY_STEPS must not invalidate the
        TPU compile cache digest."""
        from sglang_tpu import compile_cache

        self.assertIn(
            "SGLANG_TPU_DFLASH_DRAFT_PARITY_STEPS",
            compile_cache._ENV_FIELDS_NOT_KEYED,
        )
        with patch.dict("os.environ", {"SGLANG_TPU_DFLASH_DRAFT_PARITY_STEPS": "0"}):
            digest_off = compile_cache.tpu_kernel_inputs_digest()
        with patch.dict("os.environ", {"SGLANG_TPU_DFLASH_DRAFT_PARITY_STEPS": "1000"}):
            digest_on = compile_cache.tpu_kernel_inputs_digest()
        self.assertEqual(digest_off, digest_on)

    def test_tpu_parity_test_parses_and_checks_slot0_bars(self):
        """Gate 1 TPU parity parser and assertions enforce the 0.95 token / 0.98
        slot-0 / 0 outside-top-K bars on post-ready serving lines."""
        import tempfile
        from pathlib import Path
        from test.registered.tpu import test_dflash_pallas_parity as parity

        self.assertEqual(parity.GREEDY_TOKEN_MATCH_MIN, 0.95)
        self.assertEqual(parity.GREEDY_SLOT0_MATCH_MIN, 0.98)
        self.assertEqual(parity.CANDIDATES_SHARED_MIN, 0.95)

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            lines = []
            for step in range(parity.MIN_PROBED_STEPS):
                slot0_match = 0 if step < 3 else 1
                tok_match = 1 if step < 8 else 3
                for rank in range(parity.TP_WORLD_SIZE):
                    lines.append(
                        f"[TPU] [dflash draft parity] rank={rank} step={step} "
                        f"live_rows=1 greedy=1 token_matches={tok_match} tokens=3 "
                        f"candidates_shared=46 candidates=48 digest=12345 "
                        f"slot0_matches={slot0_match} slot0=1 slot0_outside=0 "
                        f"slot0_gap_milli_max={10 if slot0_match == 0 else 0} "
                        f"seq_len_min=200 seq_len_max=200\n"
                    )
            log.write_text("".join(lines), encoding="utf-8")
            parsed = parity._parse_parity_log(log, offset=0)
            case = parity.TestDflashPallasParity("test_gate1_parity")
            case._assert_parity(parsed, greedy=True)

            # A single slot-0 pick outside the reference top-K must fail the bar.
            bad = parsed[0][0]._replace(slot0_outside=1)
            parsed[0][0] = bad
            with self.assertRaisesRegex(AssertionError, "outside ref top-K"):
                case._assert_parity(parsed, greedy=True)

    def test_draft_from_candidates_block_size_8_gamma_7(self):
        """draft_from_candidates infers gamma=7 from [pbs*7, K] megakernel outputs
        and emits [pbs, 7] drafts plus [pbs*8] verify tokens."""
        bs, gamma = 2, 7
        model = _selector_model()
        model.block_size = 8
        torch.manual_seed(8)
        draft_hidden = torch.randn(bs * gamma, _SELECTOR_HIDDEN)
        candidate_ids, unary_logits = model.compute_candidates(draft_hidden)
        bonus = torch.tensor([3, 11], dtype=torch.int64)
        temps = torch.ones(bs, dtype=torch.float32)
        top_ks = torch.ones(bs, dtype=torch.int32)
        rng_step = torch.zeros(1, dtype=torch.int64)

        out = draft_from_candidates(
            model,
            candidate_ids=candidate_ids.to(torch.int32),
            unary_logits=unary_logits.float(),
            draft_hidden=draft_hidden,
            bonus_tokens=bonus,
            temperatures=temps,
            top_ks=top_ks,
            rng_step=rng_step,
        )
        self.assertEqual(tuple(out.draft_tokens.shape), (bs, gamma))
        self.assertEqual(tuple(out.candidate_ids.shape), (bs, gamma, _SELECTOR_TOP_K))
        self.assertEqual(
            tuple(out.candidate_logits.shape), (bs, gamma, _SELECTOR_TOP_K)
        )
        self.assertEqual(tuple(out.verify_tokens.shape), (bs * (gamma + 1),))
        verify_2d = out.verify_tokens.view(bs, gamma + 1)
        self.assertEqual(verify_2d[:, 0].tolist(), bonus.tolist())
        self.assertEqual(verify_2d[:, 1:].tolist(), out.draft_tokens.tolist())

    @parameterized.expand(
        [
            ("inner_swa_counter_only", False),
            ("shared_counter_deduped", True),
        ]
    )
    def test_draft_step_waits_and_drains_hicache_reload_counters(
        self, _name: str, share_counter: bool
    ):
        """draft_step must wait on BatchDoneCounter and drain deferred commits on
        the inner draft SWA pool (where hybrid HiCache registers its counter)
        before invoking the megakernel, without double-waiting shared counters."""
        events_log: list[str] = []

        class _RecordingEvent:
            def __init__(self, tag: str) -> None:
                self.tag = tag

            def synchronize(self) -> None:
                events_log.append(self.tag)

        counter = BatchDoneCounter(num_counters=2)
        slot = counter.update_producer()
        counter.set_event(slot, _RecordingEvent("wait"))
        counter.set_consumer(slot)
        counter.add_commit(
            _RecordingEvent("commit_sync"), lambda: events_log.append("commit")
        )

        inner_pool = object.__new__(TpuFusedMHATokenToKVPool)
        inner_pool.layer_transfer_counter = counter
        outer_pool = object.__new__(SWAKVPool)
        outer_pool.swa_kv_pool = inner_pool
        outer_pool.layer_transfer_counter = counter if share_counter else None
        self.assertIsInstance(inner_pool, KVCache)
        self.assertIsInstance(outer_pool, SWAKVPool)

        worker = object.__new__(TpuDflashDraftWorker)
        worker.model_runner = SimpleNamespace(
            token_to_kv_pool=outer_pool,
            attn_backend=SimpleNamespace(token_to_kv_pool=outer_pool),
        )
        sentinel = object()

        def _fake_draft_step_op(**kwargs):
            del kwargs
            events_log.append("draft_step_op")
            return sentinel

        worker._draft_step_op = _fake_draft_step_op
        out = worker.draft_step(
            verify_plan=torch.zeros((1, 1)),
            seq_lens=torch.zeros((1,)),
            bonus_tokens=torch.zeros((1,)),
            live_mask=torch.zeros((1,), dtype=torch.bool),
            rng_step=torch.zeros((1,), dtype=torch.int64),
            window_plan=torch.zeros((1, 1), dtype=torch.int32),
            temperatures=torch.ones((1,)),
            top_ks=torch.ones((1,), dtype=torch.int32),
        )
        self.assertIs(out, sentinel)
        self.assertEqual(events_log, ["wait", "commit_sync", "commit", "draft_step_op"])


if __name__ == "__main__":
    unittest.main()
