# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the DFlash2 Pallas TPU megakernel package and worker wiring."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang_tpu.compilation.spec_decode_compile_policy_dflash import (
    DFlashSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.compilation.block_compile_policy import (
    TpuBlockSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.sampling.sampling_batch_info import HostPaddedSamplingInfo
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.spec_types import (
    AcceptResult,
    BucketState,
    SpecState,
    VerifyRows,
)
from sglang_tpu.megakernels.dflash2_megakernel.config import (
    DECLARED_SCRATCH_BUDGET_BYTES,
    KERNEL_VMEM_LIMIT_BYTES,
    LM_TILE_COLS,
    NVFP4_QBLOCK,
    SIMULATE_OFF,
    DFlash2MKConfig,
    batch_tile_plan,
    scratch_vmem_bytes,
    weight_keys_for_config,
)
from sglang_tpu.megakernels.dflash2_megakernel.ops import (
    build_extend_ring_indices_cpu,
)
from sglang_tpu.megakernels.dflash2_megakernel.packing import (
    build_conv_expand_matrix,
    dequantize_nvfp4_block,
    pack_dflash2_weights,
    pack_embed_weights,
    pack_fc_weight_local,
    pack_grouped_conv_weights,
    pack_lm_head_weights,
    peer_order_host,
    quantize_fp8_channelwise,
    quantize_nvfp4_block,
    resolve_target_lm_dtype,
)
from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration


def _make_cfg(
    *,
    bs: int = 1,
    q: int = 8,
    weight_dtype: str = "fp8",
    target_lm_dtype: str = "fp8",
    sampled: bool = False,
    block_verification: bool = False,
    simulate_mode: int = SIMULATE_OFF,
    seed_only: bool = False,
    external_verify: bool = False,
    tp: int = 8,
    window: int = 2048,
) -> DFlash2MKConfig:
    return DFlash2MKConfig(
        n_layers=5,
        hidden=8192,
        inter=24576,
        q_heads=8,
        kv_heads=1,
        head_dim=128,
        n_caps=5,
        window=window,
        vocab_size=131072,
        vocab_pad=131072,
        embed_rows=16384,
        max_position=131072,
        mask_token_id=131071,
        conv_taps=2,
        conv_group_size=16,
        sel_rank=256,
        sel_topk=16,
        is_causal=False,
        rms_eps=1e-6,
        target_output_mult=1.0,
        target_softcap=0.0,
        draft_output_mult=1.0,
        draft_softcap=0.0,
        tp=tp,
        bs=bs,
        q=q,
        max_reqs=128,
        weight_dtype=weight_dtype,
        target_lm_dtype=target_lm_dtype,
        sampled=sampled,
        block_verification=block_verification,
        simulate_mode=simulate_mode,
        seed_only=seed_only,
        external_verify=external_verify,
    )


# ---------------------------------------------------------------------------
# 1. Config, tiling plan, and VMEM budget tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bs", [1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 24, 32, 64]
)
@pytest.mark.parametrize("q", [4, 6, 8])
def test_batch_tile_plan_invariants(bs: int, q: int) -> None:
    n_groups, b_tile, r_chunk = batch_tile_plan(bs, q)
    assert r_chunk % 8 == 0
    assert r_chunk >= b_tile * q
    assert n_groups * b_tile >= bs
    if n_groups > 1:
        assert (b_tile * q) % 8 == 0
    cfg = _make_cfg(bs=bs, q=q).validate()
    assert cfg.tile_plan == (n_groups, b_tile, r_chunk)
    assert cfg.req_meta_rows % 8 == 0
    assert cfg.req_meta_rows >= n_groups * b_tile
    assert cfg.kernel_rows == n_groups * r_chunk
    assert cfg.kernel_rows >= bs * q
    assert cfg.r_draft % 8 == 0
    assert cfg.r_draft >= b_tile * (q - 1)


@pytest.mark.parametrize(
    "bs", [1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32, 64]
)
@pytest.mark.parametrize("q", [4, 6, 8])
@pytest.mark.parametrize("weight_dtype", ["fp8", "nvfp4"])
@pytest.mark.parametrize("target_lm_dtype", ["fp8", "bf16"])
@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("seed_only", [False, True])
def test_scratch_vmem_within_budget(
    bs: int,
    q: int,
    weight_dtype: str,
    target_lm_dtype: str,
    sampled: bool,
    seed_only: bool,
) -> None:
    cfg = _make_cfg(
        bs=bs,
        q=q,
        weight_dtype=weight_dtype,
        target_lm_dtype=target_lm_dtype,
        sampled=sampled,
        seed_only=seed_only,
    ).validate()
    vmem = scratch_vmem_bytes(cfg)
    assert 0 < vmem <= DECLARED_SCRATCH_BUDGET_BYTES < KERNEL_VMEM_LIMIT_BYTES


@pytest.mark.parametrize("bs", [8, 9, 10, 11, 12, 13, 14, 15, 16, 32])
@pytest.mark.parametrize("draft_lm_dtype", ["fp8", "nvfp4"])
def test_wave2e_s2_kv_v_scratch_budget_and_odd_bs(bs: int, draft_lm_dtype: str) -> None:
    cfg_step = DFlash2MKConfig(
        n_layers=5,
        hidden=8192,
        inter=24576,
        q_heads=8,
        kv_heads=1,
        head_dim=128,
        n_caps=5,
        window=2048,
        vocab_size=131072,
        vocab_pad=131072,
        embed_rows=16384,
        max_position=131072,
        mask_token_id=131071,
        conv_taps=2,
        conv_group_size=16,
        sel_rank=256,
        sel_topk=16,
        is_causal=False,
        rms_eps=1e-6,
        target_output_mult=1.0,
        target_softcap=0.0,
        draft_output_mult=1.0,
        draft_softcap=0.0,
        tp=8,
        bs=bs,
        q=4,
        max_reqs=128,
        weight_dtype="fp8",
        target_lm_dtype="fp8",
        draft_lm_dtype=draft_lm_dtype,
        sampled=True,
        seed_only=False,
    ).validate()
    cfg_seed = DFlash2MKConfig(**{**cfg_step.__dict__, "seed_only": True}).validate()
    vmem_step = scratch_vmem_bytes(cfg_step)
    vmem_seed = scratch_vmem_bytes(cfg_seed)
    _, _, r_chunk = cfg_step.tile_plan
    r_chunk_pad16 = ((r_chunk + 15) // 16) * 16
    s2_kv_bytes = cfg_step.n_layers * r_chunk_pad16 * 2 * cfg_step.head_dim * 2
    assert vmem_step <= DECLARED_SCRATCH_BUDGET_BYTES
    assert vmem_seed <= DECLARED_SCRATCH_BUDGET_BYTES
    # Step mode includes s2_kv_v (plus Stage-1/2 buffers absent from seed_only).
    assert vmem_step - vmem_seed >= s2_kv_bytes


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"tp": 4}, NotImplementedError),
        ({"q": 1}, ValueError),
        ({"q": 9}, ValueError),
        ({"bs": 0}, ValueError),
        ({"window": 1000}, ValueError),
        ({"weight_dtype": "int4"}, ValueError),
        ({"target_lm_dtype": "fp16"}, ValueError),
        ({"simulate_mode": 99}, ValueError),
    ],
)
def test_config_rejects_invalid_params(kwargs: dict, exc_type: type[Exception]) -> None:
    with pytest.raises(exc_type):
        _make_cfg(**kwargs).validate()


# ---------------------------------------------------------------------------
# 2. Packing and quantization tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank", list(range(8)))
def test_peer_order_host_diagonal_first_xor(rank: int) -> None:
    peers = peer_order_host(rank, 8)
    assert len(peers) == 8
    assert peers[-1] == rank
    assert sorted(peers) == list(range(8))
    # 2x2x1 TP=8 diagonal-first schedule: 2-hop diagonals (XOR 6, 7) launch first.
    assert peers[0] == (rank ^ 6)
    assert peers[1] == (rank ^ 7)
    assert peers[6] == (rank ^ 1)


def test_quantize_fp8_channelwise_accuracy() -> None:
    torch.manual_seed(0)
    w = torch.randn(512, 256, dtype=torch.bfloat16) * 0.5
    q, s = quantize_fp8_channelwise(w)
    assert q.shape == w.shape
    assert q.dtype == torch.float8_e4m3fn
    assert s.shape == (256,)
    assert s.dtype == torch.float32
    recon = q.float() * s[None, :]
    rel_err = (recon - w.float()).abs().mean() / w.float().abs().mean()
    assert rel_err < 0.05


def test_quantize_nvfp4_block_exact_on_grid_and_bounded_on_gaussian() -> None:
    # Exact representable E2M1 grid values scaled by 1.0 (amax = 6.0 -> scale = 1.0).
    grid = torch.tensor(
        [
            -6.0,
            -4.0,
            -3.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
        ],
        dtype=torch.float32,
    )
    idx = torch.arange(NVFP4_QBLOCK * 2 * 16) % len(grid)
    w_exact = grid[idx].reshape(NVFP4_QBLOCK * 2, 16)
    packed, scales = quantize_nvfp4_block(w_exact)
    assert packed.dtype == torch.int32
    assert packed.shape == (NVFP4_QBLOCK * 2 // 8, 16)
    assert scales.dtype == torch.bfloat16
    assert scales.shape == (2, 16)
    recon = dequantize_nvfp4_block(packed, scales)
    assert torch.allclose(recon, w_exact, atol=1e-4, rtol=1e-4)

    # Gaussian round-trip bound.
    torch.manual_seed(1)
    w_rand = torch.randn(512, 64, dtype=torch.bfloat16) * 0.25
    p_rand, s_rand = quantize_nvfp4_block(w_rand)
    r_rand = dequantize_nvfp4_block(p_rand, s_rand)
    rel_err = (r_rand - w_rand.float()).abs().mean() / w_rand.float().abs().mean()
    assert rel_err < 0.16


def test_build_conv_expand_matrix_matches_repeat() -> None:
    expand = build_conv_expand_matrix(conv_group_size=16, device=torch.device("cpu"))
    assert expand.shape == (128, 2048)
    assert expand.dtype == torch.float8_e4m3fn
    torch.manual_seed(2)
    d = torch.randn(4, 128, dtype=torch.float32)
    out = d @ expand.float()
    expected = torch.cat(
        [
            d[:, :64].repeat_interleave(16, dim=1),
            d[:, 64:].repeat_interleave(16, dim=1),
        ],
        dim=1,
    )
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize(
    "layout",
    ["column_parallel", "fc_tp_columns", "row_parallel", "replicated"],
)
def test_pack_fc_weight_local_all_layouts(layout: str) -> None:
    from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear

    torch.manual_seed(3)
    tp = 8
    n_caps = 5
    h = 64
    hl = h // tp
    full_w = torch.randn(h, n_caps * h, dtype=torch.bfloat16)
    x = torch.randn(4, n_caps * h, dtype=torch.bfloat16)

    parts = []
    for rank in range(tp):
        fc_tp_cols = None
        all_gather_fn = None
        if layout == "column_parallel":
            fc = ColumnParallelLinear.__new__(ColumnParallelLinear)
            nn.Module.__init__(fc)
            fc.weight = nn.Parameter(full_w[rank * hl : (rank + 1) * hl, :].clone())
        elif layout == "fc_tp_columns":
            fc = nn.Linear(n_caps * h, hl, bias=False, dtype=torch.bfloat16)
            fc.weight.data.copy_(full_w[rank * hl : (rank + 1) * hl, :])
            fc_tp_cols = (rank * hl, (rank + 1) * hl)
        elif layout == "row_parallel":
            in_local = (n_caps * h) // tp
            fc = RowParallelLinear.__new__(RowParallelLinear)
            nn.Module.__init__(fc)
            fc.weight = nn.Parameter(
                full_w[:, rank * in_local : (rank + 1) * in_local].clone()
            )
            all_gather_fn = lambda _t, dim=1: full_w
        else:
            fc = nn.Linear(n_caps * h, h, bias=False, dtype=torch.bfloat16)
            fc.weight.data.copy_(full_w)

        draft_stub = SimpleNamespace(
            fc=fc,
            config=SimpleNamespace(hidden_size=h),
            num_context_features=n_caps,
            fc_tp_columns=fc_tp_cols,
        )
        w_local = pack_fc_weight_local(
            draft_stub, tp_rank=rank, tp_size=tp, all_gather_fn=all_gather_fn
        )
        assert w_local.shape == (n_caps, h, hl)
        y_local = sum(
            x[:, k * h : (k + 1) * h].float() @ w_local[k].float()
            for k in range(n_caps)
        )
        parts.append(y_local)

    y_packed = torch.cat(parts, dim=1)
    y_ref = x.float() @ full_w.float().t()
    assert torch.allclose(y_packed, y_ref, atol=1e-2, rtol=1e-2)


def test_pack_grouped_conv_weights_shapes_and_values() -> None:
    torch.manual_seed(4)
    h, tp, conv_taps, gs = 256, 8, 2, 2
    hl = h // tp  # 32
    num_groups = h // gs  # 128
    g_local = num_groups // tp  # 16
    conv = SimpleNamespace(
        taps=conv_taps,
        num_groups=num_groups,
        group_size=gs,
        kernel_projection=nn.Linear(
            h, 2 * conv_taps * num_groups, bias=False, dtype=torch.bfloat16
        ),
        base_kernel=nn.Parameter(torch.randn(2, conv_taps, h, dtype=torch.bfloat16)),
    )
    wkp_kn, base0, base1 = pack_grouped_conv_weights(conv, tp_rank=3, tp_size=tp)
    assert wkp_kn.shape == (h, 2 * conv_taps * g_local)
    assert base0.shape == (conv_taps, h)
    assert base1.shape == (conv_taps, hl)
    assert torch.equal(base0, conv.base_kernel[0])
    assert torch.equal(base1, conv.base_kernel[1, :, 3 * hl : 4 * hl])
    # Verify matmul output matches reshaping kernel_projection output to [T, 2, taps, num_groups].
    x = torch.randn(4, h, dtype=torch.bfloat16)
    ref_4d = (x.float() @ conv.kernel_projection.weight.float().t()).view(
        4, 2, conv_taps, num_groups
    )
    got = x.float() @ wkp_kn.float()
    g0, g1 = 3 * g_local, 4 * g_local
    exp_d0 = ref_4d[:, 0, :, g0:g1].reshape(4, conv_taps * g_local)
    exp_d1 = ref_4d[:, 1, :, g0:g1].reshape(4, conv_taps * g_local)
    assert torch.allclose(got[:, : conv_taps * g_local], exp_d0, atol=1e-2, rtol=1e-2)
    assert torch.allclose(got[:, conv_taps * g_local :], exp_d1, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("target_lm_dtype", ["fp8", "bf16"])
@pytest.mark.parametrize("reuse_fp8_method", [False, True])
def test_pack_lm_head_weights_fp8_bf16_and_reuse(
    target_lm_dtype: str, reuse_fp8_method: bool
) -> None:
    torch.manual_seed(5)
    h = 128
    # Unaligned shard width (1000 < 1024) tests padding to LM_TILE_COLS = 1024.
    shard_v = 1000
    w_bf16 = torch.randn(shard_v, h, dtype=torch.bfloat16)
    lm_head = SimpleNamespace(
        weight=nn.Parameter(w_bf16),
        shard_indices=SimpleNamespace(
            org_vocab_start_index=2000, num_org_elements=shard_v
        ),
        org_vocab_size=8000,
    )
    if reuse_fp8_method:
        fp8_w = torch.randn(h, shard_v).to(torch.float8_e4m3fn)
        fp8_s = torch.rand(1, shard_v, dtype=torch.float32) + 0.1
        lm_head.fp8_w8k = fp8_w
        lm_head.fp8_scale = fp8_s

    lm_fp8, lm_fp8_s, lm_bf16, vocab_start, num_org_vocab, vocab_pad = (
        pack_lm_head_weights(lm_head, target_lm_dtype=target_lm_dtype)
    )
    assert vocab_start == 2000
    assert num_org_vocab == shard_v
    assert vocab_pad == LM_TILE_COLS
    assert lm_fp8.shape == (1, h, LM_TILE_COLS)
    assert lm_fp8.dtype == torch.float8_e4m3fn
    assert lm_fp8_s.shape == (8, LM_TILE_COLS)
    # Padded tail columns [1000:1024] must be zero.
    assert lm_fp8[0, :, shard_v:].float().abs().sum().item() == 0.0
    assert lm_fp8_s[0, shard_v:].abs().sum().item() == 0.0
    if reuse_fp8_method:
        assert torch.equal(lm_fp8[0, :, :shard_v], fp8_w)
        assert torch.equal(lm_fp8_s[0, :shard_v], fp8_s[0])
    if target_lm_dtype == "bf16":
        assert lm_bf16 is not None
        assert lm_bf16.shape == (1, 2, h // 2, LM_TILE_COLS)
        assert lm_bf16.dtype == torch.bfloat16
        assert torch.equal(lm_bf16[0, 0, :, :shard_v], w_bf16.t()[: h // 2])
        assert torch.equal(lm_bf16[0, 1, :, :shard_v], w_bf16.t()[h // 2 :])
    else:
        assert lm_bf16 is None


@pytest.mark.parametrize(
    "has_fp8, requested, expected",
    [
        (False, "auto", "bf16"),
        (True, "auto", "fp8"),
        (False, "fp8", "fp8"),
        (True, "bf16", "bf16"),
    ],
)
def test_resolve_target_lm_dtype_follows_target_head(
    has_fp8: bool, requested: str, expected: str
) -> None:
    """Verify scores with the target's own head unless a precision is forced."""
    lm_head = SimpleNamespace(weight=nn.Parameter(torch.zeros(8, 4)))
    if has_fp8:
        lm_head.fp8_w8k = torch.zeros(4, 8).to(torch.float8_e4m3fn)
        lm_head.fp8_scale = torch.ones(1, 8)
    assert resolve_target_lm_dtype(lm_head, requested) == expected


@pytest.mark.parametrize("normalized", [False, True])
def test_pack_embed_weights_zero_copy_and_mask_row(normalized: bool) -> None:
    torch.manual_seed(6)
    emb_rows, h = 64, 32
    raw = nn.Embedding(emb_rows, h, dtype=torch.bfloat16)
    raw.shard_indices = SimpleNamespace(
        org_vocab_start_index=128, num_org_elements=emb_rows
    )
    mod = SimpleNamespace(_embedding=raw, eps=1e-6) if normalized else raw
    mask_id = 135
    embed_w, mask_emb, emb_start, emb_num, embed_norm_eps = pack_embed_weights(
        mod, mask_token_id=mask_id, tp_rank=2, tp_size=8, all_reduce_fn=lambda x: x
    )
    assert embed_w.data_ptr() == raw.weight.data_ptr()
    assert emb_start == 128
    assert emb_num == emb_rows
    assert mask_emb.shape == (8, h)
    ref = raw.weight[mask_id - 128].float()
    if normalized:
        assert embed_norm_eps == pytest.approx(1e-6)
        ref = ref * torch.rsqrt((ref * ref).mean() + 1e-6)
    else:
        assert embed_norm_eps == 0.0
    assert torch.allclose(mask_emb[0], ref.to(torch.bfloat16), atol=1e-2, rtol=1e-2)


@pytest.fixture(scope="module")
def _muse_shaped_models():
    """Minimal MuseSpark + DFlash2DraftModel pair with real geometry (H=8192, 5L, IL=512)."""
    from sglang.srt.layers.radix_attention import AttentionType

    torch.manual_seed(7)
    tp, n_layers, n_caps = 8, 5, 5
    h = 8192
    hl = h // tp  # 1024
    inter = 4096  # il = 512 (1 wgu chunk; divisible by 512 and 256)
    il = inter // tp
    q_heads, kv_heads, hd = 8, 1, 128
    q_dim, kv_dim = q_heads * hd, kv_heads * hd
    conv_taps, gs = 2, 16
    num_groups = h // gs  # 512
    sel_rank, sel_topk = 256, 16
    vocab_local = 1024
    vocab_size = vocab_local * tp

    def _lin(in_f, out_f):
        return nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)

    def _norm(dim):
        return SimpleNamespace(
            weight=nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        )

    def _conv():
        return SimpleNamespace(
            taps=conv_taps,
            num_groups=num_groups,
            group_size=gs,
            kernel_projection=_lin(h, 2 * conv_taps * num_groups),
            base_kernel=nn.Parameter(
                torch.zeros(2, conv_taps, h, dtype=torch.bfloat16)
            ),
        )

    rotary = SimpleNamespace(
        is_neox_style=True,
        rotary_dim=hd,
        cos_sin_cache=torch.randn(512, hd, dtype=torch.float32),
    )
    layers = []
    for _ in range(n_layers):
        attn = SimpleNamespace(
            qkv_proj=_lin(h, q_dim + 2 * kv_dim),
            o_proj=_lin(q_dim, h),
            q_norm=_norm(hd),
            k_norm=_norm(hd),
            num_heads=q_heads,
            num_kv_heads=kv_heads,
            head_dim=hd,
            q_size=q_dim,
            kv_size=kv_dim,
            v_scale=None,
            attention_sink_bias=None,
            sliding_window_size=2047,
            attn_type=AttentionType.ENCODER_ONLY,
            rotary_emb=rotary,
        )
        mlp = SimpleNamespace(
            gate_up_proj=_lin(h, 2 * il),
            down_proj=_lin(il, h),
        )
        layers.append(
            SimpleNamespace(
                input_layernorm=_norm(h),
                post_attention_layernorm=_norm(h),
                attention_conv=_conv(),
                mlp_conv=_conv(),
                self_attn=attn,
                mlp=mlp,
            )
        )

    fc = _lin(n_caps * h, hl)
    sel = SimpleNamespace(
        hidden_projection=_lin(h, sel_rank),
        predecessor_codebook=nn.Parameter(
            torch.randn(vocab_size, sel_rank, dtype=torch.bfloat16)
        ),
        successor_codebook=nn.Parameter(
            torch.randn(vocab_size, sel_rank, dtype=torch.bfloat16)
        ),
        top_k=sel_topk,
    )
    embed_raw = nn.Embedding(vocab_local, h, dtype=torch.bfloat16)
    embed_raw.shard_indices = SimpleNamespace(
        org_vocab_start_index=0, num_org_elements=vocab_local
    )
    embed_wrapped = SimpleNamespace(_embedding=embed_raw, eps=1e-5)

    draft_cfg = SimpleNamespace(
        hidden_size=h,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        sliding_window=2048,
        rms_norm_eps=1e-5,
        vocab_size=vocab_size,
        use_gemma_norm=False,
    )
    draft_model = SimpleNamespace(
        config=draft_cfg,
        draft_config=SimpleNamespace(
            output_multiplier=1.0, final_logit_softcapping=0.0
        ),
        num_context_features=n_caps,
        fc_tp_columns=(0, hl),
        fc=fc,
        hidden_norm=_norm(h),
        norm=_norm(h),
        layers=layers,
        candidate_selector=sel,
        embed_tokens=embed_wrapped,
    )
    lm_head_mod = SimpleNamespace(
        weight=nn.Parameter(torch.randn(vocab_local, h, dtype=torch.bfloat16)),
        shard_indices=SimpleNamespace(
            org_vocab_start_index=0, num_org_elements=vocab_local
        ),
        org_vocab_size=vocab_size,
    )
    target_model = SimpleNamespace(
        get_input_embeddings=lambda: embed_wrapped,
        lm_head=lm_head_mod,
        text_config=SimpleNamespace(
            output_multiplier=0.5, final_logit_softcapping=20.0
        ),
    )
    return draft_model, target_model


@pytest.mark.parametrize("prepacked_fp8", [False, True])
def test_pack_dflash2_weights_auto_target_lm_dtype(
    _muse_shaped_models, prepacked_fp8: bool
) -> None:
    """A BF16 target verifies in BF16; a prepacked FP8 target reuses its FP8 head."""
    draft_model, target_model = _muse_shaped_models
    lm_head = target_model.lm_head
    if prepacked_fp8:
        w = lm_head.weight.detach()
        lm_head.fp8_w8k = w.t().float().to(torch.float8_e4m3fn)
        lm_head.fp8_scale = torch.ones(1, w.shape[0], dtype=torch.float32)
    weights, meta = pack_dflash2_weights(
        draft_model,
        target_model,
        mask_token_id=7,
        target_lm_dtype="auto",
        tp_rank=0,
        tp_size=8,
        all_reduce_fn=lambda x: x,
    )
    assert meta["target_lm_dtype"] == ("fp8" if prepacked_fp8 else "bf16")
    assert ("lm_bf16" in weights) is not prepacked_fp8
    if prepacked_fp8:
        n = lm_head.fp8_w8k.shape[1]
        assert torch.equal(
            weights["lm_fp8"][0, :, : min(n, LM_TILE_COLS)],
            lm_head.fp8_w8k[:, : min(n, LM_TILE_COLS)],
        )


def test_dspark_draft_worker_rejects_dflash2_megakernel() -> None:
    from sglang_tpu.experimental.speculative.dspark.dspark_draft_worker import (
        TpuDsparkDraftWorker,
    )

    with patch.object(tpu_envs.SGLANG_TPU_DFLASH2_MEGAKERNEL, "get", return_value=True):
        with pytest.raises(NotImplementedError, match="DFlash2 drafts only"):
            TpuDsparkDraftWorker(MagicMock())


@pytest.mark.parametrize("weight_dtype", ["fp8", "nvfp4"])
@pytest.mark.parametrize("target_lm_dtype", ["fp8", "bf16"])
def test_pack_dflash2_weights_full_key_set(
    _muse_shaped_models, weight_dtype: str, target_lm_dtype: str
) -> None:
    """Pack a MuseSpark-geometry DFlash2DraftModel and validate keys, dtypes, and config."""
    draft_model, target_model = _muse_shaped_models
    weights, meta = pack_dflash2_weights(
        draft_model,
        target_model,
        mask_token_id=7,
        weight_dtype=weight_dtype,
        target_lm_dtype=target_lm_dtype,
        tp_rank=0,
        tp_size=8,
        all_reduce_fn=lambda x: x,
    )
    cfg_probe = DFlash2MKConfig(
        n_layers=meta["n_layers"],
        hidden=meta["hidden"],
        inter=meta["inter"],
        q_heads=meta["q_heads"],
        kv_heads=meta["kv_heads"],
        head_dim=meta["head_dim"],
        n_caps=meta["n_caps"],
        window=meta["window"],
        vocab_size=meta["vocab_size"],
        vocab_pad=meta["vocab_pad"],
        embed_rows=meta["embed_rows"],
        max_position=meta["max_position"],
        mask_token_id=meta["mask_token_id"],
        conv_taps=meta["conv_taps"],
        conv_group_size=meta["conv_group_size"],
        sel_rank=meta["sel_rank"],
        sel_topk=meta["sel_topk"],
        is_causal=meta["is_causal"],
        rms_eps=meta["rms_eps"],
        embed_norm_eps=meta["embed_norm_eps"],
        target_output_mult=meta["target_output_mult"],
        target_softcap=meta["target_softcap"],
        draft_output_mult=meta["draft_output_mult"],
        draft_softcap=meta["draft_softcap"],
        tp=8,
        bs=1,
        q=8,
        max_reqs=16,
        weight_dtype=weight_dtype,
        target_lm_dtype=target_lm_dtype,
    ).validate()
    expected_keys = set(weight_keys_for_config(cfg_probe))
    assert expected_keys == set(weights.keys())
    assert meta["embed_norm_eps"] == pytest.approx(1e-5)
    assert meta["target_output_mult"] == pytest.approx(0.5)
    assert meta["target_softcap"] == pytest.approx(20.0)
    assert meta["weight_dtype"] == weight_dtype
    assert meta["target_lm_dtype"] == target_lm_dtype
    if weight_dtype == "nvfp4":
        assert weights["wfc"].dtype == torch.int32
        assert weights["s_wfc"].dtype == torch.bfloat16
    else:
        assert weights["wfc"].dtype == torch.float8_e4m3fn
        assert weights["sc_fp8"].dtype == torch.float32


# ---------------------------------------------------------------------------
# 3. Extend ring index builder tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reqs,padded_rows",
    [
        ([], 64),
        ([(1, 0, 50, 0)], 64),
        ([(2, 3000, 40, 3000)], 64),
        ([(1, 0, 3500, 0)], 4096),
        ([(1, 0, 2500, 0), (3, 1000, 300, 1000), (5, 500, 2100, 0)], 5120),
    ],
)
def test_build_extend_ring_indices_cpu_unique_and_bounded(
    reqs: list[tuple[int, int, int, int]], padded_rows: int
) -> None:
    window = 2048
    req_ids = torch.tensor([r[0] for r in reqs], dtype=torch.int64)
    prefix_lens = [r[1] for r in reqs]
    extend_lens = [r[2] for r in reqs]
    floors = torch.tensor([r[3] for r in reqs], dtype=torch.int64)

    pos, req_slots, ring_slots = build_extend_ring_indices_cpu(
        req_pool_indices_cpu=req_ids,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
        floors_cpu=floors,
        window=window,
        padded_rows=padded_rows,
    )
    assert pos.shape == req_slots.shape == ring_slots.shape == (padded_rows,)
    assert pos.dtype == req_slots.dtype == ring_slots.dtype == torch.int32

    # Every non-zero (req_slot, ring_slot) pair must be strictly unique!
    live_mask = req_slots > 0
    pairs = list(zip(req_slots[live_mask].tolist(), ring_slots[live_mask].tolist()))
    assert len(pairs) == len(set(pairs))
    assert all(0 <= rs < window for _, rs in pairs)

    # Trailing padding rows must route to reserved slot (0, 0).
    total_live = sum(extend_lens)
    assert (req_slots[total_live:] == 0).all()
    assert (ring_slots[total_live:] == 0).all()

    # Exact count of kept tokens per request: min(extend_len, window).
    expected_kept = sum(min(el, window) for el in extend_lens)
    assert int(live_mask.sum()) == expected_kept


# ---------------------------------------------------------------------------
# 4. Integration wiring tests (MuseSpark, compile policies, TpuBlockSpecWorker)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "flag,pp,capture,mode,expected",
    [
        (True, 1, True, ForwardMode.TARGET_VERIFY, True),
        (False, 1, True, ForwardMode.TARGET_VERIFY, False),
        (True, 2, True, ForwardMode.TARGET_VERIFY, False),
        (True, 1, False, ForwardMode.TARGET_VERIFY, False),
        (True, 1, True, ForwardMode.EXTEND, False),
        (True, 1, True, ForwardMode.DECODE, False),
    ],
)
def test_muse_spark_skip_target_verify_lm_head(
    flag: bool, pp: int, capture: bool, mode: ForwardMode, expected: bool
) -> None:
    model = object.__new__(MuseSparkForConditionalGeneration)
    model.pp_group = SimpleNamespace(world_size=pp)
    model.capture_aux_hidden_states = capture
    fb = SimpleNamespace(forward_mode=mode)
    with patch.object(tpu_envs.SGLANG_TPU_DFLASH2_MEGAKERNEL, "get", return_value=flag):
        assert model.skip_target_verify_lm_head(fb) is expected


def test_compile_policies_honor_dflash2_megakernel_flag() -> None:
    block_policy = object.__new__(TpuBlockSpecDecodeCompilePolicyMixin)
    block_policy.is_draft_worker = False
    block_policy._distributed_top_k_width = lambda: 64
    with patch.object(tpu_envs.SGLANG_TPU_DFLASH2_MEGAKERNEL, "get", return_value=True):
        assert block_policy.target_verify_logits_output_modes() == (
            LogitsOutputMode.FULL_VOCAB,
        )
        block_policy.is_draft_worker = True
        # Must return early without touching b_bucketer or compiling draft blocks.
        block_policy.b_bucketer = None
        block_policy.precompile_draft(
            draft_attn_backend=None, kv_writer=lambda **kw: None, block_width=8
        )

    dflash_policy = object.__new__(DFlashSpecDecodeCompilePolicyMixin)
    with patch.object(tpu_envs.SGLANG_TPU_DFLASH2_MEGAKERNEL, "get", return_value=True):
        # Must skip layer rewriting without touching runtime context or model_runner.
        dflash_policy._rewrite_draft_layers()


@pytest.mark.parametrize(
    "top_ks,top_ps,min_ps,is_all_greedy,bsearch,should_raise",
    [
        ([1, 1], [1.0, 1.0], [0.0, 0.0], True, True, False),
        ([64, 32], [1.0, 1.0], [0.0, 0.0], False, True, False),
        ([1, 16], [0.8, 1.0], [0.2, 0.0], False, True, False),
        ([131072, 32], [0.95, 1.0], [0.0, 0.0], False, True, False),
        ([64, 32], [1.0, 1.0], [0.05, 0.0], False, True, False),
        ([128, 32], [1.0, 1.0], [0.0, 0.0], False, True, False),
        # Without sort-free bsearch filtering, filtered sampling is rejected by base worker.
        ([131072, 32], [0.95, 1.0], [0.0, 0.0], False, False, True),
    ],
)
def test_block_spec_worker_check_supported_sampling_filters(
    top_ks: list[int],
    top_ps: list[float],
    min_ps: list[float],
    is_all_greedy: bool,
    bsearch: bool,
    should_raise: bool,
) -> None:
    worker = object.__new__(TpuBlockSpecWorker)
    worker._bsearch_filtering = bsearch
    worker._block_draft_worker = SimpleNamespace(dflash2_megakernel=object())
    sampling_info = SimpleNamespace(
        is_all_greedy=is_all_greedy,
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
        top_ps=torch.tensor(top_ps, dtype=torch.float32),
        min_ps=torch.tensor(min_ps, dtype=torch.float32),
        vocab_size=131072,
        logit_bias=None,
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
        penalizer_orchestrator=None,
        has_custom_logit_processor=False,
        sampling_seed=None,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        is_extend_in_batch=False,
        has_grammar=False,
        return_logprob=False,
        sampling_info=sampling_info,
    )
    if should_raise:
        with pytest.raises(NotImplementedError):
            worker._check_supported(batch=batch, pp_proxy_tensors=None)
    else:
        worker._check_supported(batch=batch, pp_proxy_tensors=None)


def test_block_spec_worker_fused_step_and_slot_reordering() -> None:
    """Verify fused step calls build_verify_tokens -> target verify -> mk.step,
    clears last_hidden_states, and tracks req_pool_indices across batch reordering."""
    bs, q, gamma, h = 2, 4, 3, 16
    worker = object.__new__(TpuBlockSpecWorker)
    worker.device = "cpu"
    worker.num_drafts = gamma
    worker.num_verify_rows = q
    worker._simulate_acc_len = 0
    worker._sampled_drafts = True
    worker._target_has_linear_attn = False
    worker._rng_step = torch.tensor([5], dtype=torch.int64)
    worker._rank_check_interval = 0
    worker._tp_group = SimpleNamespace(world_size=1)
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            ngram_embedding_manager=SimpleNamespace(engram_hasher=None)
        )
    )

    dummy_accept = AcceptResult(
        num_correct_drafts=torch.tensor([2, 1], dtype=torch.int64),
        bonus_tokens=torch.tensor([42, 99], dtype=torch.int64),
        accept_tokens=torch.tensor(
            [[10, 11, 42, -1], [20, 99, -1, -1]], dtype=torch.int64
        ),
        accept_lens=torch.tensor([3, 2], dtype=torch.int32),
        next_seq_lens=torch.tensor([13, 22], dtype=torch.int64),
        window_tokens=torch.zeros(bs * q, dtype=torch.int64),
        window_seq_lens=torch.tensor([14, 24], dtype=torch.int64),
        live_mask=torch.tensor([True, True]),
        last_steps=torch.tensor([2, 1], dtype=torch.int64),
    )
    mk = MagicMock()
    mk.build_verify_tokens.return_value = torch.arange(bs * q, dtype=torch.int64)
    mk.step.return_value = (
        dummy_accept,
        torch.tensor([6], dtype=torch.int64),
        torch.tensor([3.0], dtype=torch.float32),
    )
    worker._block_draft_worker = SimpleNamespace(dflash2_megakernel=mk, kv_ring=None)

    rows = VerifyRows(
        positions=torch.zeros((bs, q), dtype=torch.int64),
        cache_locs=torch.zeros((bs, q), dtype=torch.int64),
        flat_positions=torch.zeros((bs * q,), dtype=torch.int64),
        flat_cache_locs=torch.zeros((bs * q,), dtype=torch.int64),
        first_cache_locs=torch.zeros((bs,), dtype=torch.int64),
    )
    logits_out = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=torch.zeros((bs * q, 5 * h), dtype=torch.bfloat16),
        last_hidden_states=torch.zeros((bs * q, h), dtype=torch.bfloat16),
    )
    worker.select_step_rows = MagicMock(return_value=rows)
    worker._forward_target_verify = MagicMock(return_value=logits_out)

    # Non-contiguous req_pool_indices simulating post filter_batch / merge_batch order.
    req_slots = torch.tensor([7, 3], dtype=torch.int64)
    state = SpecState(
        bonus_tokens=torch.tensor([5, 8], dtype=torch.int64),
        seq_lens=torch.tensor([10, 20], dtype=torch.int64),
        req_pool_indices=req_slots,
    )
    bucket = BucketState(
        key=req_slots,
        state=state,
        live_mask=torch.tensor([True, True]),
        temperatures=torch.tensor([0.6, 0.8], dtype=torch.float32),
        top_ks=torch.tensor([64, 32], dtype=torch.int32),
        target_candidates=True,
    )
    verify_input = SimpleNamespace(
        seq_lens_cpu=torch.tensor([10, 20], dtype=torch.int64),
        req_pool_indices_cpu=req_slots,
    )
    batch = SimpleNamespace(seq_lens_cpu=torch.tensor([10, 20], dtype=torch.int64))

    committed, returned_logits, returned_accept = worker.step(
        batch, bucket, verify_input
    )

    mk.build_verify_tokens.assert_called_once()
    assert torch.equal(
        mk.build_verify_tokens.call_args.kwargs["req_pool_indices"], req_slots
    )
    assert (
        worker._forward_target_verify.call_args.kwargs["logits_output_mode"]
        == LogitsOutputMode.FULL_VOCAB
    )
    mk.step.assert_called_once()
    assert torch.equal(mk.step.call_args.kwargs["req_pool_indices"], req_slots)
    assert mk.step.call_args.kwargs["external_verify"] is False
    assert mk.step.call_args.kwargs["top_ps"] is None
    assert mk.step.call_args.kwargs["min_ps"] is None
    assert returned_logits.last_hidden_states is None
    assert returned_accept is dummy_accept
    assert int(worker._rng_step.item()) == 6
    assert torch.equal(committed.state.req_pool_indices, req_slots)
    assert torch.equal(committed.state.bonus_tokens, dummy_accept.bonus_tokens)
    assert torch.equal(committed.state.seq_lens, dummy_accept.next_seq_lens)


def test_block_spec_worker_extend_writes_kv_and_seeds() -> None:
    """Verify extend() routes through mk.extend_write_kv + mk.seed and updates rng_step."""
    worker = object.__new__(TpuBlockSpecWorker)
    worker.device = "cpu"
    worker.num_drafts = 7
    worker.num_verify_rows = 8
    worker._sampled_drafts = True
    worker._rng_step = torch.tensor([0], dtype=torch.int64)
    worker._host_metadata_cache = SimpleNamespace(get_by_value=lambda _k, t, _dev: t)
    worker._pad_bs = lambda n: 2 if n <= 2 else 4
    worker.sync_target_tokens = lambda t: t
    worker._target_worker = SimpleNamespace(
        forward_batch_generation=MagicMock(
            return_value=SimpleNamespace(
                next_token_ids=torch.tensor([111, 222, 0, 0], dtype=torch.int64),
                logits_output=LogitsProcessorOutput(
                    next_token_logits=None,
                    hidden_states=torch.zeros((64, 80), dtype=torch.bfloat16),
                ),
            )
        ),
        model_runner=SimpleNamespace(
            req_to_token_pool=SimpleNamespace(
                req_generation=torch.tensor([0, 1, 1, 1], dtype=torch.int64)
            )
        ),
    )

    mk = MagicMock()
    mk.extend_write_kv.return_value = torch.tensor([1.0], dtype=torch.float32)
    mk.seed.return_value = (
        torch.tensor([2.0], dtype=torch.float32),
        torch.tensor([1], dtype=torch.int64),
    )
    worker._block_draft_worker = SimpleNamespace(dflash2_megakernel=mk, kv_ring=None)

    sampling_info = HostPaddedSamplingInfo(
        temperatures=torch.tensor([[0.6], [0.8]], dtype=torch.float32),
        top_ps=torch.tensor([1.0, 1.0], dtype=torch.float32),
        top_ks=torch.tensor([64, 32], dtype=torch.int32),
        min_ps=torch.tensor([0.0, 0.0], dtype=torch.float32),
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_p_sampling=False,
        need_top_k_sampling=True,
        need_min_p_sampling=False,
        vocab_size=131072,
        device="cpu",
        host_pad_bs=worker._pad_bs,
        real_batch_size=2,
    )
    batch = SimpleNamespace(
        reqs=[object(), object()],
        seq_lens=torch.tensor([10, 25], dtype=torch.int64),
        req_pool_indices=torch.tensor([3, 1], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([3, 1], dtype=torch.int32),
        prefix_lens=[0, 5],
        extend_lens=[10, 20],
        sampling_info=sampling_info,
    )

    res = worker.extend(batch, pp_proxy_tensors=None)
    mk.extend_write_kv.assert_called_once()
    mk.seed.assert_called_once()
    assert mk.seed.call_args.kwargs["req_pool_indices"].dtype == torch.int64
    assert int(worker._rng_step.item()) == 1
    assert res.logits_output.hidden_states is None
    assert torch.equal(res.next_draft_input.kv_fence_tail, torch.tensor([2.0]))
    assert torch.equal(res.next_draft_input.bonus_tokens, torch.tensor([111, 222]))


def test_dflash2_megakernel_warmup_uses_distinct_tensors_and_canonical_dtypes(
    _muse_shaped_models,
) -> None:
    """Guard against TorchDynamo aliasing and dtype-mismatch recompiles after warmup freeze."""
    from sglang_tpu.megakernels.dflash2_megakernel import ops as mk_ops

    draft, target = _muse_shaped_models
    weights, meta = pack_dflash2_weights(
        draft,
        target,
        mask_token_id=7,
        weight_dtype="fp8",
        target_lm_dtype="fp8",
        tp_rank=0,
        tp_size=8,
        all_reduce_fn=lambda x: x,
    )
    mk = mk_ops.DFlash2Megakernel(meta=meta, weights=weights, max_reqs=4)

    pack_calls: list[tuple[torch.Tensor, ...]] = []
    fv_pack_calls: list[tuple[torch.Tensor, ...]] = []
    ext_step_pack_calls: list[tuple[torch.Tensor, ...]] = []
    gather_calls: list[tuple[torch.Tensor, ...]] = []

    orig_pack = mk_ops._pack_step_meta_op
    orig_fv_pack = mk_ops._pack_filtered_verify_inputs_op
    orig_ext_step_pack = mk_ops._pack_external_step_inputs_op
    orig_gather = mk_ops._gather_verify_tokens_op

    def spy_pack(*args):
        pack_calls.append(args)
        return orig_pack(*args)

    def spy_fv_pack(*args):
        fv_pack_calls.append(args)
        return orig_fv_pack(*args)

    def spy_ext_step_pack(*args):
        ext_step_pack_calls.append(args)
        return orig_ext_step_pack(*args)

    def spy_gather(*args):
        gather_calls.append(args)
        return orig_gather(*args)

    def fake_step(rank_meta, req_meta, *rest):
        return torch.zeros((req_meta.shape[0], 16), dtype=torch.int32)

    def fake_fverify(rank_meta, req_slots, *rest):
        return torch.zeros((req_slots.shape[0], 2), dtype=torch.int32)

    def fake_ext(*args):
        return torch.zeros((1,), dtype=torch.float32)

    with (
        patch.object(mk_ops, "_pack_step_meta_op", side_effect=spy_pack),
        patch.object(
            mk_ops, "_pack_filtered_verify_inputs_op", side_effect=spy_fv_pack
        ),
        patch.object(
            mk_ops, "_pack_external_step_inputs_op", side_effect=spy_ext_step_pack
        ),
        patch.object(mk_ops, "_gather_verify_tokens_op", side_effect=spy_gather),
        patch.object(
            mk_ops,
            "warmup_compiled_op",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ),
        patch.object(
            torch.ops.sglang_tpu_pallas,
            "dflash2_step",
            side_effect=fake_step,
            create=True,
        ),
        patch.object(
            torch.ops.sglang_tpu_pallas,
            "dflash2_filtered_verify",
            side_effect=fake_fverify,
            create=True,
        ),
        patch.object(
            torch.ops.sglang_tpu_pallas,
            "dflash2_extend_kv_write",
            side_effect=fake_ext,
            create=True,
        ),
    ):
        mk.warmup(
            batch_buckets=(1, 2),
            verify_widths=(8,),
            token_buckets=(64,),
            rng_step=torch.zeros((1,), dtype=torch.int64),
        )

    assert len(gather_calls) == 2
    for _, bonus_t, req_t, _gamma in gather_calls:
        assert bonus_t is not req_t
        assert bonus_t.dtype == torch.int64
        assert req_t.dtype == torch.int64

    assert len(pack_calls) == 8  # 2 batch buckets x 2 sampled x (step + seed)
    expected_dtypes = (
        torch.int32,  # base_rank_meta
        torch.int64,  # rng_step
        torch.int64,  # req_pool_indices
        torch.int64,  # seq_lens
        torch.int32,  # row_floors
        torch.bool,  # live_mask
        torch.int32,  # top_ks
        torch.float32,  # temperatures
        torch.int64,  # seed_bonus
        torch.int32,  # sim_accept_len
    )
    for call in pack_calls:
        tensors = call[:10]
        assert len({id(t) for t in tensors}) == len(tensors)
        assert tuple(t.dtype for t in tensors) == expected_dtypes

    assert len(fv_pack_calls) == 2  # 2 batch buckets x external_verify
    expected_fv_dtypes = (
        torch.int32,  # base_rank_meta
        torch.int64,  # rng_step
        torch.int64,  # req_pool_indices
        torch.float32,  # temperatures
        torch.int32,  # top_ks
        torch.float32,  # top_ps
        torch.float32,  # min_ps
        torch.bool,  # live_mask
        torch.bfloat16,  # target_hidden
    )
    for call in fv_pack_calls:
        assert len({id(t) for t in call}) == len(call)
        assert tuple(t.dtype for t in call) == expected_fv_dtypes

    assert len(ext_step_pack_calls) == 2
    for call in ext_step_pack_calls:
        tensors = call[:8]
        assert len({id(t) for t in tensors}) == len(tensors)


# ---------------------------------------------------------------------------
# 6. PD decode draft KV ring ingest, FP8 overflow clamp, and HiCache reload tests
# ---------------------------------------------------------------------------


def test_clamp_fp8_saturates_overflow_without_nan() -> None:
    """|x| > 464 must saturate to +-448.0 instead of turning into FP8 e4m3fn NaN."""
    jnp = pytest.importorskip("jax.numpy")

    from sglang_tpu.megakernels.dflash2_megakernel.kernel import _clamp_fp8

    vals = jnp.array(
        [-1000.0, -500.0, -448.0, -1.5, 0.0, 1.5, 448.0, 500.0, 1000.0],
        dtype=jnp.bfloat16,
    )
    clamped = _clamp_fp8(vals)
    assert clamped.dtype == jnp.float8_e4m3fn
    as_f32 = clamped.astype(jnp.float32)
    assert not bool(jnp.any(jnp.isnan(as_f32)))
    expected = jnp.array(
        [-448.0, -448.0, -448.0, -1.5, 0.0, 1.5, 448.0, 448.0, 448.0], dtype=jnp.float32
    )
    assert bool(jnp.all(as_f32 == expected))
    # Existing FP8 inputs pass through unchanged.
    assert bool(jnp.all(_clamp_fp8(clamped) == clamped))


def test_build_pd_ingest_slots_cpu_short_and_wraparound() -> None:
    from sglang_tpu.megakernels.dflash2_megakernel.ops import (
        build_pd_ingest_slots_cpu,
    )

    window = 16
    req_to_token = torch.zeros((5, 40), dtype=torch.int32)
    # Req row 2: short prompt (seq_len=6 < window), full slots 100..105
    req_to_token[2, :6] = torch.arange(100, 106, dtype=torch.int32)
    # Req row 4: long prompt (seq_len=25 > window), full slots 200..224
    req_to_token[4, :25] = torch.arange(200, 225, dtype=torch.int32)
    # Map full slots -> distinct SWA slots (slot -> slot + 1000)
    full_to_swa = torch.arange(300, dtype=torch.int32) + 1000
    full_to_swa[0] = 0

    out = build_pd_ingest_slots_cpu(
        req_pool_indices_cpu=torch.tensor([2, 4], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([6, 25], dtype=torch.int64),
        req_to_token=req_to_token,
        full_to_swa=full_to_swa,
        window=window,
        padded_bs=4,
    )
    assert out.shape == (4, window)
    assert out.dtype == torch.int32
    # Req 0 (row 2): positions 0..5 land at ring slots 0..5, rest 0.
    assert out[0, :6].tolist() == [1100, 1101, 1102, 1103, 1104, 1105]
    assert out[0, 6:].tolist() == [0] * (window - 6)
    # Req 1 (row 4): positions 9..24 map bijectively to ring slots p & 15:
    # ring 0..8 hold positions 16..24 (slots 1216..1224);
    # ring 9..15 hold positions 9..15 (slots 1209..1215).
    assert out[1, :9].tolist() == list(range(1216, 1225))
    assert out[1, 9:].tolist() == list(range(1209, 1216))
    # Padded rows stay 0.
    assert torch.equal(out[2:], torch.zeros((2, window), dtype=torch.int32))


@pytest.mark.parametrize("is_sal", [False, True])
def test_build_dflash2_pd_ingest_kv_jax_numerical_parity(is_sal: bool) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from sglang_tpu.megakernels.dflash2_megakernel.kernel import (
        build_dflash2_pd_ingest_kv_jax,
    )

    page_size = 8
    window = 16
    n_layers = 5
    head_dim = 128
    num_blocks = 6
    max_reqs = 5
    bs = 2
    cfg = _make_cfg(bs=bs, q=4, window=window)
    body = build_dflash2_pd_ingest_kv_jax(cfg, is_sal=is_sal, page_size=page_size)

    key = jax.random.PRNGKey(42 if not is_sal else 99)
    draft_bufs = []
    expected_k_by_slot = []
    expected_v_by_slot = []
    for l_i in range(n_layers):
        k_key, v_key, key = jax.random.split(key, 3)
        k_flat = jax.random.normal(
            k_key, (num_blocks * page_size, head_dim), dtype=jnp.bfloat16
        )
        v_flat = jax.random.normal(
            v_key, (num_blocks * page_size, head_dim), dtype=jnp.bfloat16
        )
        # Zero dummy slot 0.
        k_flat = k_flat.at[0].set(0)
        v_flat = v_flat.at[0].set(0)
        expected_k_by_slot.append(k_flat.astype(jnp.float8_e4m3fn))
        expected_v_by_slot.append(v_flat.astype(jnp.float8_e4m3fn))
        if is_sal:
            # [num_blocks, 2, head_dim // 4, 4, page_size] fp8
            k_sal = (
                k_flat.astype(jnp.float8_e4m3fn)
                .reshape(num_blocks, page_size, head_dim // 4, 4)
                .transpose(0, 2, 3, 1)
            )
            v_sal = (
                v_flat.astype(jnp.float8_e4m3fn)
                .reshape(num_blocks, page_size, head_dim // 4, 4)
                .transpose(0, 2, 3, 1)
            )
            buf = jnp.stack([k_sal, v_sal], axis=1)
        else:
            # [num_blocks, page_size, 1, 2, head_dim] bf16
            buf = jnp.stack([k_flat, v_flat], axis=1).reshape(
                num_blocks, page_size, 1, 2, head_dim
            )
        draft_bufs.append(buf)

    req_slots = jnp.array([3, 0], dtype=jnp.int32)
    src_slots = jnp.array(
        [
            [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            [0] * window,
        ],
        dtype=jnp.int32,
    )
    kv_k = jnp.zeros((max_reqs, n_layers, head_dim, window), dtype=jnp.float8_e4m3fn)
    kv_v = jnp.zeros((max_reqs, n_layers, window, head_dim), dtype=jnp.float8_e4m3fn)
    # Sentinel on untouched row 1 must stay unmodified.
    kv_k = kv_k.at[1].set(jnp.float8_e4m3fn(1.5))

    fence, kv_k_new, kv_v_new = body(req_slots, src_slots, *draft_bufs, kv_k, kv_v)
    assert fence.shape == (1,)
    # Untouched row 1 preserved.
    assert bool(jnp.all(kv_k_new[1] == jnp.float8_e4m3fn(1.5)))
    # Live row 3 matches gathered K^T and V exactly.
    for l_i in range(n_layers):
        want_k = expected_k_by_slot[l_i][src_slots[0]].T  # [head_dim, window]
        want_v = expected_v_by_slot[l_i][src_slots[0]]  # [window, head_dim]
        assert bool(jnp.all(kv_k_new[3, l_i] == want_k)), l_i
        assert bool(jnp.all(kv_v_new[3, l_i] == want_v)), l_i


@pytest.mark.parametrize("is_sal", [False, True])
def test_build_dflash2_pd_ingest_kv_jax_clamps_fp8_overflow(is_sal: bool) -> None:
    """PD ingest must clamp bf16 K/V with |x| > 500 to +-448.0 without producing FP8 NaNs."""
    jnp = pytest.importorskip("jax.numpy")

    from sglang_tpu.megakernels.dflash2_megakernel.kernel import (
        build_dflash2_pd_ingest_kv_jax,
    )

    page_size = 8
    window = 16
    n_layers = 5
    head_dim = 128
    num_blocks = 4
    max_reqs = 4
    cfg = _make_cfg(bs=2, q=4, window=window)
    body = build_dflash2_pd_ingest_kv_jax(cfg, is_sal=is_sal, page_size=page_size)

    k_flat = jnp.full((num_blocks * page_size, head_dim), 600.0, dtype=jnp.bfloat16)
    v_flat = jnp.full((num_blocks * page_size, head_dim), -750.0, dtype=jnp.bfloat16)
    k_flat = k_flat.at[0].set(0.0)
    v_flat = v_flat.at[0].set(0.0)
    draft_bufs = []
    for _ in range(n_layers):
        if is_sal:
            # bf16 SAL buffer (kv_packing=2) exercising the is_sal clamp before FP8 cast.
            k_sal = k_flat.reshape(num_blocks, page_size, head_dim // 2, 2).transpose(
                0, 2, 3, 1
            )
            v_sal = v_flat.reshape(num_blocks, page_size, head_dim // 2, 2).transpose(
                0, 2, 3, 1
            )
            draft_bufs.append(jnp.stack([k_sal, v_sal], axis=1))
        else:
            draft_bufs.append(
                jnp.stack([k_flat, v_flat], axis=1).reshape(
                    num_blocks, page_size, 1, 2, head_dim
                )
            )

    req_slots = jnp.array([2, 0], dtype=jnp.int32)
    src_slots = jnp.array([list(range(1, 1 + window)), [0] * window], dtype=jnp.int32)
    kv_k = jnp.zeros((max_reqs, n_layers, head_dim, window), dtype=jnp.float8_e4m3fn)
    kv_v = jnp.zeros((max_reqs, n_layers, window, head_dim), dtype=jnp.float8_e4m3fn)

    _, kv_k_new, kv_v_new = body(req_slots, src_slots, *draft_bufs, kv_k, kv_v)
    k_out = kv_k_new[2].astype(jnp.float32)
    v_out = kv_v_new[2].astype(jnp.float32)
    assert not bool(jnp.any(jnp.isnan(k_out)))
    assert not bool(jnp.any(jnp.isnan(v_out)))
    assert bool(jnp.all(k_out == jnp.float32(448.0)))
    assert bool(jnp.all(v_out == jnp.float32(-448.0)))


def test_build_dflash2_extend_kv_write_clamps_fp8_overflow() -> None:
    """Extend KV writer must saturate |K|, |V| > 500 to +-448.0 with zero FP8 NaNs."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from sglang_tpu.megakernels.dflash2_megakernel.kernel import (
        build_dflash2_extend_kv_write_jax,
    )

    hidden = 1024
    n_caps = 2
    n_layers = 5
    head_dim = 128
    window = 16
    max_reqs = 4
    t_len = 4
    cfg = DFlash2MKConfig(
        n_layers=n_layers,
        hidden=hidden,
        inter=4096,
        q_heads=8,
        kv_heads=1,
        head_dim=head_dim,
        n_caps=n_caps,
        window=window,
        max_position=64,
        tp=1,
        bs=1,
        q=4,
        max_reqs=max_reqs,
        weight_dtype="fp8",
    )
    body = build_dflash2_extend_kv_write_jax(cfg)

    aux_hidden = jnp.ones((t_len, n_caps * hidden), dtype=jnp.bfloat16)
    positions = jnp.arange(t_len, dtype=jnp.int32)
    req_slots = jnp.full((t_len,), 2, dtype=jnp.int32)
    ring_slots = jnp.arange(t_len, dtype=jnp.int32)

    norms = jnp.ones((12, hidden), dtype=jnp.bfloat16)
    # Large qk_norm scale forces post-RoPE K > 600.
    qk_norms = jnp.full((10, head_dim), 800.0, dtype=jnp.bfloat16)
    # cos=1, sin=0 -> identity RoPE.
    rope = jnp.concatenate(
        [jnp.ones((64, 64), dtype=jnp.float32), jnp.zeros((64, 64), dtype=jnp.float32)],
        axis=-1,
    )
    wfc = jnp.ones((n_caps, hidden, hidden), dtype=jnp.float8_e4m3fn)
    # Positive K slices and negative V slices so V overflows below -448.
    wkv_q_cols = []
    for _ in range(4):
        wkv_q_cols.append(jnp.ones((hidden, 128), dtype=jnp.float8_e4m3fn))
        wkv_q_cols.append(jnp.full((hidden, 128), -1.0, dtype=jnp.float8_e4m3fn))
    wkv_ctx_q = jnp.concatenate(wkv_q_cols, axis=1)
    wkv_ctx_tail = jnp.concatenate(
        [
            jnp.ones((hidden, 128), dtype=jnp.float8_e4m3fn),
            jnp.full((hidden, 128), -1.0, dtype=jnp.float8_e4m3fn),
        ],
        axis=1,
    )
    # Large scales on wkv_ctx push raw V magnitude to -10 * hidden = -1280.
    sc_fp8 = jnp.ones((8, 1024), dtype=jnp.float32)
    sc_fp8 = sc_fp8.at[5].set(10.0)
    sc_fp8 = sc_fp8.at[6].set(10.0)
    kv_k = jnp.zeros((max_reqs, n_layers, head_dim, window), dtype=jnp.float8_e4m3fn)
    kv_v = jnp.zeros((max_reqs, n_layers, window, head_dim), dtype=jnp.float8_e4m3fn)

    mesh = jax.sharding.Mesh(jax.devices()[:1], ("model",))
    with jax.set_mesh(mesh):
        _, kv_k_new, kv_v_new = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(jax.sharding.PartitionSpec(),) * 13,
            out_specs=(jax.sharding.PartitionSpec(),) * 3,
            check_vma=False,
        )(
            aux_hidden,
            positions,
            req_slots,
            ring_slots,
            norms,
            qk_norms,
            rope,
            wfc,
            wkv_ctx_q,
            wkv_ctx_tail,
            sc_fp8,
            kv_k,
            kv_v,
        )

    k_written = kv_k_new[2, :, :, :t_len].astype(jnp.float32)
    v_written = kv_v_new[2, :, :t_len, :].astype(jnp.float32)
    assert not bool(jnp.any(jnp.isnan(k_written)))
    assert not bool(jnp.any(jnp.isnan(v_written)))
    assert bool(jnp.all(k_written == jnp.float32(448.0)))
    assert bool(jnp.all(v_written == jnp.float32(-448.0)))


def test_seed_dflash2_megakernel_from_pd_wiring_and_hook() -> None:
    from sglang_tpu.experimental import register_pd_dflash2_mk_seeder
    from sglang_tpu.hooks import experimental_spec as exp_hooks

    worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
    worker.device = "cpu"
    worker.num_verify_rows = 4
    worker._sampled_drafts = True
    worker._rng_step = torch.zeros((1,), dtype=torch.int64)
    worker._pad_bs = lambda n: 2 if n <= 2 else 4
    worker._host_metadata_cache = SimpleNamespace(
        get_by_value=lambda _name, tensor, _dev: tensor
    )

    mk = MagicMock()
    mk.n_layers = 5
    mk.window = 2048
    mk.ingest_pd_draft_kv.return_value = torch.tensor([1.0])
    mk.seed.return_value = (torch.tensor([3.0]), torch.tensor([1], dtype=torch.int64))

    fake_bufs = [torch.zeros((2, 8, 1, 2, 128), dtype=torch.bfloat16) for _ in range(5)]
    fake_pool = SimpleNamespace(
        page_size=8,
        get_fused_kv_buffer=lambda i: fake_bufs[i],
    )
    worker._draft_runner = SimpleNamespace(token_to_kv_pool=fake_pool)
    worker._block_draft_worker = SimpleNamespace(
        dflash2_megakernel=mk,
        full_to_swa=None,
    )
    req_pool = SimpleNamespace(
        req_to_token=torch.zeros((8, 64), dtype=torch.int32),
        req_generation=torch.zeros((8,), dtype=torch.int64),
    )
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(req_to_token_pool=req_pool)
    )

    batch = SimpleNamespace(
        reqs=[SimpleNamespace(output_ids=[42])],
        req_pool_indices_cpu=torch.tensor([3], dtype=torch.int64),
        req_pool_indices=torch.tensor([3], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([12], dtype=torch.int64),
        seq_lens=torch.tensor([12], dtype=torch.int64),
        sampling_info=SimpleNamespace(is_all_greedy=True),
        enable_overlap=True,
        host_pad_bs=worker._pad_bs,
        device="cpu",
    )
    last_tokens = torch.tensor([42], dtype=torch.int64)
    future_map = MagicMock()
    try:
        register_pd_dflash2_mk_seeder(worker.seed_dflash2_megakernel_from_pd)
        with (
            patch.object(exp_hooks, "_reset_pd_checkpoints"),
            patch(
                "sglang_tpu.experimental.pd_decode_draft_prefill", return_value=False
            ),
        ):
            draft_input = exp_hooks.build_disagg_block_input(
                MagicMock(), batch, last_tokens, future_map
            )
    finally:
        register_pd_dflash2_mk_seeder(None)

    mk.ingest_pd_draft_kv.assert_called_once()
    mk.seed.assert_called_once()
    assert mk.seed.call_args.kwargs["q"] == 4
    assert torch.equal(draft_input.kv_fence_tail, torch.tensor([3.0]))
    future_map.publish.assert_called_once()
    future_map.stash.assert_called_once()


def test_seed_dflash2_megakernel_from_pd_waits_for_hicache_reload_pools() -> None:
    """PD ingest must wait on distinct outer/inner SWA BatchDoneCounters and drain pending commits first."""
    from sglang.srt.managers.cache_controller import BatchDoneCounter
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
        TpuDflashDraftWorker,
    )

    events: list[str] = []

    class _RecordingCounter(BatchDoneCounter):
        def __init__(self, tag: str) -> None:
            super().__init__()
            self._tag = tag

        def wait(self) -> None:
            events.append(f"wait:{self._tag}")

    shared_counter = _RecordingCounter("shared")
    inner_counter = _RecordingCounter("inner_swa")

    class _FakeSubPool:
        def __init__(self, name: str, counter: BatchDoneCounter | None) -> None:
            self._name = name
            self.layer_num = 5
            self.page_size = 8
            self.layer_transfer_counter = counter

        def tpu_commit_pending_loads(self) -> None:
            events.append(f"commit:{self._name}")

    fake_bufs = [torch.zeros((2, 8, 1, 2, 128), dtype=torch.bfloat16) for _ in range(5)]
    outer_pool = object.__new__(SWAKVPool)
    outer_pool.layer_transfer_counter = shared_counter
    outer_pool.swa_kv_pool = _FakeSubPool("swa", inner_counter)
    outer_pool.full_kv_pool = _FakeSubPool("full", shared_counter)
    outer_pool.get_fused_kv_buffer = lambda i: fake_bufs[i]
    outer_pool.tpu_commit_pending_loads = lambda: events.append("commit:outer")

    mk = MagicMock()
    mk.n_layers = 5
    mk.window = 2048
    mk.ingest_pd_draft_kv.side_effect = lambda **_kw: (
        events.append("ingest_pd_draft_kv"),
        torch.tensor([1.0]),
    )[1]
    mk.seed.return_value = (torch.tensor([3.0]), torch.tensor([1], dtype=torch.int64))

    draft_worker = object.__new__(TpuDflashDraftWorker)
    draft_worker._reload_pools = None
    draft_worker.dflash2_megakernel = mk
    draft_worker.model_runner = SimpleNamespace(
        attn_backend=SimpleNamespace(token_to_kv_pool=outer_pool),
        token_to_kv_pool=outer_pool,
        token_to_kv_pool_allocator=None,
    )
    # Bypass full_to_swa allocator check via monkeypatch on the instance type's property.
    worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
    worker.device = "cpu"
    worker.num_verify_rows = 4
    worker._sampled_drafts = False
    worker._rng_step = torch.zeros((1,), dtype=torch.int64)
    worker._pad_bs = lambda n: 2 if n <= 2 else 4
    worker._host_metadata_cache = SimpleNamespace(
        get_by_value=lambda _name, tensor, _dev: tensor
    )
    worker._draft_runner = draft_worker.model_runner
    worker._block_draft_worker = draft_worker
    req_pool = SimpleNamespace(
        req_to_token=torch.zeros((8, 64), dtype=torch.int32),
        req_generation=torch.zeros((8,), dtype=torch.int64),
    )
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(req_to_token_pool=req_pool)
    )
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(output_ids=[42])],
        req_pool_indices_cpu=torch.tensor([3], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([12], dtype=torch.int64),
        sampling_info=SimpleNamespace(is_all_greedy=True),
    )

    with patch.object(
        TpuDflashDraftWorker,
        "full_to_swa",
        new_callable=lambda: property(lambda _s: None),
    ):
        worker.seed_dflash2_megakernel_from_pd(
            batch, torch.tensor([42], dtype=torch.int64)
        )

    # Distinct counters waited once each, all pools drained, strictly before ingest_pd_draft_kv.
    assert events == [
        "wait:shared",
        "commit:outer",
        "wait:inner_swa",
        "commit:swa",
        "commit:full",
        "ingest_pd_draft_kv",
    ]


@pytest.mark.parametrize(
    ("disagg_mode", "decode_draft_prefill", "match"),
    [
        ("prefill", False, "non-PD and PD decode"),
        ("decode", True, "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL"),
    ],
)
def test_dflash2_from_models_rejects_prefill_and_decode_draft_prefill(
    disagg_mode: str, decode_draft_prefill: bool, match: str
) -> None:
    """DFlash2Megakernel.from_models must reject PD prefill and PD decode draft-prefill."""
    from sglang_tpu.megakernels.dflash2_megakernel.ops import DFlash2Megakernel

    with (
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_size=8, pp_size=1, tp_rank=0),
        ),
        patch(
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled", return_value=False
        ),
        patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode=disagg_mode),
        ),
        patch(
            "sglang_tpu.experimental.pd_decode_draft_prefill",
            return_value=decode_draft_prefill,
        ),
    ):
        with pytest.raises(NotImplementedError, match=match):
            DFlash2Megakernel.from_models(
                draft_model=MagicMock(),
                target_model=MagicMock(),
                mask_token_id=200002,
                max_reqs=8,
            )


# ---------------------------------------------------------------------------
# 7. Filtered sampling (top_p / min_p / top_k > 64) external verify tests
# ---------------------------------------------------------------------------


def test_config_external_verify_and_vmem_budget() -> None:
    for bs in (1, 4, 8, 16, 20, 24, 32):
        for q in (4, 6, 8):
            cfg_std = _make_cfg(bs=bs, q=q, sampled=True, external_verify=False)
            cfg_ev = _make_cfg(bs=bs, q=q, sampled=True, external_verify=True)
            cfg_ev.validate()
            assert scratch_vmem_bytes(cfg_ev) < scratch_vmem_bytes(cfg_std)
            assert scratch_vmem_bytes(cfg_ev) <= DECLARED_SCRATCH_BUDGET_BYTES

    with pytest.raises(ValueError, match="seed_only and external_verify"):
        _make_cfg(bs=1, q=8, seed_only=True, external_verify=True).validate()


def test_block_spec_worker_step_routes_filtered_sampling_to_external_verify() -> None:
    """Batches with top_p < 1.0 / min_p > 0.0 / top_k > 64 route to external_verify=True."""
    bs, q, gamma, h = 2, 4, 3, 16
    worker = object.__new__(TpuBlockSpecWorker)
    worker.device = "cpu"
    worker.num_drafts = gamma
    worker.num_verify_rows = q
    worker._simulate_acc_len = 0
    worker._sampled_drafts = True
    worker._target_has_linear_attn = False
    worker._rng_step = torch.tensor([11], dtype=torch.int64)
    worker._rank_check_interval = 0
    worker._tp_group = SimpleNamespace(world_size=1)
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            ngram_embedding_manager=SimpleNamespace(engram_hasher=None)
        )
    )

    dummy_accept = AcceptResult(
        num_correct_drafts=torch.tensor([1, 0], dtype=torch.int64),
        bonus_tokens=torch.tensor([17, 23], dtype=torch.int64),
        accept_tokens=torch.tensor(
            [[10, 17, -1, -1], [23, -1, -1, -1]], dtype=torch.int64
        ),
        accept_lens=torch.tensor([2, 1], dtype=torch.int32),
        next_seq_lens=torch.tensor([12, 21], dtype=torch.int64),
        window_tokens=torch.zeros(bs * q, dtype=torch.int64),
        window_seq_lens=torch.tensor([14, 24], dtype=torch.int64),
        live_mask=torch.tensor([True, True]),
        last_steps=torch.tensor([1, 0], dtype=torch.int64),
    )
    mk = MagicMock()
    mk.build_verify_tokens.return_value = torch.arange(bs * q, dtype=torch.int64)
    mk.step.return_value = (
        dummy_accept,
        torch.tensor([12], dtype=torch.int64),
        torch.tensor([1.0], dtype=torch.float32),
    )
    worker._block_draft_worker = SimpleNamespace(dflash2_megakernel=mk, kv_ring=None)

    rows = VerifyRows(
        positions=torch.zeros((bs, q), dtype=torch.int64),
        cache_locs=torch.zeros((bs, q), dtype=torch.int64),
        flat_positions=torch.zeros((bs * q,), dtype=torch.int64),
        flat_cache_locs=torch.zeros((bs * q,), dtype=torch.int64),
        first_cache_locs=torch.zeros((bs,), dtype=torch.int64),
    )
    logits_out = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=torch.zeros((bs * q, 5 * h), dtype=torch.bfloat16),
        last_hidden_states=torch.zeros((bs * q, h), dtype=torch.bfloat16),
    )
    worker.select_step_rows = MagicMock(return_value=rows)
    worker._forward_target_verify = MagicMock(return_value=logits_out)

    req_slots = torch.tensor([2, 5], dtype=torch.int64)
    state = SpecState(
        bonus_tokens=torch.tensor([5, 8], dtype=torch.int64),
        seq_lens=torch.tensor([10, 20], dtype=torch.int64),
        req_pool_indices=req_slots,
    )
    top_ps = torch.tensor([0.95, 1.0], dtype=torch.float32)
    min_ps = torch.tensor([0.0, 0.05], dtype=torch.float32)
    bucket = BucketState(
        key=req_slots,
        state=state,
        live_mask=torch.tensor([True, True]),
        temperatures=torch.tensor([1.0, 0.8], dtype=torch.float32),
        top_ks=torch.tensor([202048, 128], dtype=torch.int32),
        top_ps=top_ps,
        min_ps=min_ps,
        target_candidates=False,
    )
    verify_input = SimpleNamespace(
        seq_lens_cpu=torch.tensor([10, 20], dtype=torch.int64),
        req_pool_indices_cpu=req_slots,
    )
    batch = SimpleNamespace(seq_lens_cpu=torch.tensor([10, 20], dtype=torch.int64))

    worker.step(batch, bucket, verify_input)

    mk.step.assert_called_once()
    assert mk.step.call_args.kwargs["external_verify"] is True
    assert mk.step.call_args.kwargs["top_ps"] is top_ps
    assert mk.step.call_args.kwargs["min_ps"] is min_ps


@pytest.mark.parametrize("target_lm_dtype", ["fp8", "bf16"])
@pytest.mark.parametrize("block_verification", [False, True])
def test_build_dflash2_filtered_verify_jax_top_p_min_p_top_k_parity(
    target_lm_dtype: str, block_verification: bool
) -> None:
    """Exact full-vocab filtered verification matches reference for top_p, min_p, top_k > 64, and mixed greedy."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import numpy as np

    from sglang_tpu.megakernels.dflash2_megakernel.kernel import (
        STREAM_ACCEPT,
        STREAM_BONUS,
        build_dflash2_filtered_verify_jax,
        hash_uniforms_u32,
    )

    bs = 4
    q = 4
    gamma = q - 1
    hidden = 64
    num_org_vocab = 1900
    vocab_pad = 2048  # 2 LM chunks of 1024
    lm_chunks = vocab_pad // 1024
    max_reqs = 8

    cfg = DFlash2MKConfig(
        n_layers=5,
        hidden=hidden,
        inter=256,
        q_heads=8,
        kv_heads=1,
        head_dim=128,
        n_caps=5,
        window=512,
        vocab_size=num_org_vocab,
        vocab_pad=vocab_pad,
        embed_rows=vocab_pad,
        max_position=64,
        tp=1,
        bs=bs,
        q=q,
        max_reqs=max_reqs,
        weight_dtype="fp8",
        target_lm_dtype=target_lm_dtype,
        sampled=True,
        block_verification=block_verification,
        external_verify=True,
    )
    body = build_dflash2_filtered_verify_jax(cfg)

    rng = np.random.default_rng(1234 if target_lm_dtype == "fp8" else 5678)
    target_hid_np = rng.standard_normal((bs * q, hidden)).astype(np.float32)
    target_hid = jnp.asarray(target_hid_np, dtype=jnp.bfloat16)

    if target_lm_dtype == "bf16":
        lm_w_np = (
            rng.standard_normal((lm_chunks, 2, hidden // 2, 1024)).astype(np.float32)
            * 0.25
        )
        lm_bf16 = jnp.asarray(lm_w_np, dtype=jnp.bfloat16)
        lm_weights = [lm_bf16]
        ref_logits = (
            np.einsum(
                "tih,cihv->tcv",
                np.asarray(target_hid.astype(jnp.float32)).reshape(
                    bs * q, 2, hidden // 2
                ),
                np.asarray(lm_bf16.astype(jnp.float32)),
            )
            .reshape(bs * q, vocab_pad)[:, :num_org_vocab]
            .astype(np.float32)
        )
    else:
        lm_fp8_raw = rng.standard_normal((lm_chunks, hidden, 1024)).astype(np.float32)
        lm_fp8 = jnp.asarray(np.clip(lm_fp8_raw, -4.0, 4.0), dtype=jnp.float8_e4m3fn)
        lm_fp8_s = jnp.asarray(
            rng.uniform(0.05, 0.3, size=(8, 1024)).astype(np.float32)
        )
        lm_weights = [lm_fp8, lm_fp8_s]
        ref_logits = (
            (
                np.einsum(
                    "th,chv->tcv",
                    np.asarray(target_hid.astype(jnp.float32)),
                    np.asarray(lm_fp8.astype(jnp.float32)),
                )
                * np.asarray(lm_fp8_s[:lm_chunks])[None, :, :]
            )
            .reshape(bs * q, vocab_pad)[:, :num_org_vocab]
            .astype(np.float32)
        )

    # Row 0: SPEED-Bench style temperature=1.0, top_p=0.95, top_k=vocab_size, min_p=0.0
    # Row 1: top_k=128 (> 64), min_p=0.05, top_p=1.0, temperature=0.8
    # Row 2: greedy (top_k=1) mixed into the same batch
    # Row 3: inactive padding row (live_mask=False)
    req_slots = jnp.array([2, 5, 3, 0], dtype=jnp.int32)
    temperatures = jnp.array([1.0, 0.8, 0.0, 1.0], dtype=jnp.float32)
    top_ks = jnp.array([num_org_vocab, 128, 1, 1], dtype=jnp.int32)
    top_ps = jnp.array([0.95, 1.0, 1.0, 1.0], dtype=jnp.float32)
    min_ps = jnp.array([0.0, 0.05, 0.0, 0.0], dtype=jnp.float32)
    live_mask_i32 = jnp.array([1, 1, 1, 0], dtype=jnp.int32)
    sim_accept_len = jnp.array([0], dtype=jnp.int32)
    rng_step_val = 42
    rank_meta = jnp.array(
        [0, 0, num_org_vocab, 0, num_org_vocab, rng_step_val, 0, 0], dtype=jnp.int32
    )

    pref_ids = np.zeros((max_reqs, 8, 128), dtype=np.int32)
    pref_ql = np.full((max_reqs, 8, 128), -1e30, dtype=np.float32)
    # Seed plausible draft candidates including target top tokens so acceptances occur.
    ref_logits_3d = ref_logits.reshape(bs, q, num_org_vocab)
    for b_i, slot in enumerate([2, 5, 3]):
        for r in range(gamma):
            top16 = np.argsort(-ref_logits_3d[b_i, r])[:16].astype(np.int32)
            pref_ids[slot, r, :16] = top16
            pref_ql[slot, r, :16] = ref_logits_3d[b_i, r, top16] + rng.normal(
                0.0, 0.2, size=16
            ).astype(np.float32)
            # Pick top-0 for greedy row 2 on slot 0 to verify partial/full greedy acceptance.
            pref_ids[slot, 7, r] = top16[0] if (b_i == 2 and r < 2) else top16[r % 3]

    mesh = jax.sharding.Mesh(jax.devices()[:1], ("model",))
    n_args = 9 + len(lm_weights) + 2
    with jax.set_mesh(mesh):
        (verified_pair,) = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(jax.sharding.PartitionSpec(),) * n_args,
            out_specs=(jax.sharding.PartitionSpec(),),
            check_vma=False,
        )(
            rank_meta,
            req_slots,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            live_mask_i32,
            sim_accept_len,
            target_hid,
            *lm_weights,
            jnp.asarray(pref_ids),
            jnp.asarray(pref_ql),
        )

    got = np.asarray(verified_pair)
    assert got.shape == (bs, 2)
    # Padded row 3 must have accept_len == 0.
    assert got[3, 1] == 0

    # Independent NumPy reference verification.
    temps_np = np.maximum(np.asarray(temperatures), 1e-5)
    top_ks_np = np.asarray(top_ks)
    top_ps_np = np.asarray(top_ps)
    min_ps_np = np.asarray(min_ps)
    tiny = np.float32(1.1754944e-38)

    for b_i in range(3):
        slot = int(req_slots[b_i])
        logits_b = ref_logits_3d[b_i]  # [q, V]
        argmax_b = np.argmax(logits_b, axis=1).astype(np.int32)
        dtoks = pref_ids[slot, 7, :gamma]
        if top_ks_np[b_i] <= 1:
            n_acc = 0
            for r in range(gamma):
                if dtoks[r] == argmax_b[r]:
                    n_acc += 1
                else:
                    break
            want_bonus = int(argmax_b[n_acc])
            want_len = n_acc + 1
        else:
            # Softmax + 30-bit float32 descent filter matching sampling_mask.py
            sc = logits_b / temps_np[b_i]
            sc -= np.max(sc, axis=1, keepdims=True)
            p_raw = np.exp(sc)
            p_raw /= np.sum(p_raw, axis=1, keepdims=True)
            p_b = np.zeros_like(p_raw, dtype=np.float32)
            for r in range(q):
                bits = np.int32(0)
                for bi in range(30):
                    cand = np.int32(bits | (1 << (29 - bi)))
                    thresh = cand.view(np.float32)
                    kept = p_raw[r] >= thresh
                    if int(kept.sum()) >= int(
                        min(top_ks_np[b_i], num_org_vocab)
                    ) or float(p_raw[r, kept].sum()) >= float(top_ps_np[b_i]):
                        bits = cand
                cutoff = max(
                    float(bits.view(np.float32)),
                    float(p_raw[r].max()) * float(min_ps_np[b_i]),
                )
                pf = np.where(p_raw[r] >= cutoff, p_raw[r], 0.0).astype(np.float32)
                p_b[r] = pf / np.maximum(pf.sum(), np.float32(1e-30))

            cids = pref_ids[slot, :gamma, :16]
            cql = pref_ql[slot, :gamma, :16] / temps_np[b_i]
            cql -= cql.max(axis=1, keepdims=True)
            q_prob = np.exp(cql)
            q_prob /= q_prob.sum(axis=1, keepdims=True)

            p_draft = np.array(
                [p_b[r, dtoks[r]] for r in range(gamma)], dtype=np.float32
            )
            q_draft = np.array(
                [q_prob[r, cids[r] == dtoks[r]].sum() for r in range(gamma)],
                dtype=np.float32,
            )
            u_acc = np.asarray(
                hash_uniforms_u32(
                    jnp.int32(rng_step_val),
                    STREAM_ACCEPT,
                    jnp.asarray(b_i * gamma + np.arange(gamma), dtype=jnp.uint32),
                )
            )

            if block_verification:
                r_col = np.zeros(gamma, dtype=np.float32)
                pref = np.float32(1.0)
                for r in range(gamma):
                    pref = np.minimum(
                        pref * (p_draft[r] / np.maximum(q_draft[r], tiny)),
                        np.float32(1.0),
                    )
                    r_col[r] = pref
                n_acc = 0
                for r in range(gamma):
                    length = r + 1
                    if length == gamma or r_col[r] <= 0.0 or r_col[r] >= 1.0:
                        h_p = r_col[r]
                    else:
                        q_full = np.zeros(num_org_vocab, dtype=np.float32)
                        np.add.at(q_full, cids[r + 1], q_prob[r + 1])
                        mass = float(
                            np.maximum(r_col[r] * p_b[r + 1] - q_full, 0.0).sum()
                        )
                        h_p = mass / max(mass + 1.0 - float(r_col[r]), float(tiny))
                    if u_acc[r] < h_p:
                        n_acc = length
                r_scale = float(r_col[n_acc - 1]) if n_acc > 0 else 1.0
            else:
                n_acc = 0
                for r in range(gamma):
                    if u_acc[r] * q_draft[r] < p_draft[r]:
                        n_acc += 1
                    else:
                        break
                r_scale = 1.0

            p_at = p_b[n_acc]
            if n_acc < gamma:
                q_full = np.zeros(num_org_vocab, dtype=np.float32)
                np.add.at(q_full, cids[n_acc], q_prob[n_acc])
                res = np.maximum(np.float32(r_scale) * p_at - q_full, 0.0)
                weights = res if res.sum() > 0.0 else p_at
            else:
                weights = p_at

            u_bon = np.asarray(
                hash_uniforms_u32(
                    jnp.int32(rng_step_val),
                    STREAM_BONUS,
                    jnp.asarray(
                        b_i * num_org_vocab + np.arange(num_org_vocab),
                        dtype=jnp.uint32,
                    ),
                )
            )
            noise = -np.log(np.maximum(u_bon, tiny))
            want_bonus = int(np.argmax(weights / noise))
            want_len = n_acc + 1

        assert int(got[b_i, 0]) == want_bonus, (
            f"row {b_i} bonus mismatch: got={got[b_i, 0]} want={want_bonus}"
        )
        assert int(got[b_i, 1]) == want_len, (
            f"row {b_i} accept_len mismatch: got={got[b_i, 1]} want={want_len}"
        )


@pytest.mark.parametrize("fp8_only", [False, True])
def test_pack_draft_lm_head_nvfp4_weight_and_fp8_only(fp8_only: bool) -> None:
    from sglang_tpu.megakernels.dflash2_megakernel.packing import (
        pack_draft_lm_head_nvfp4,
    )

    torch.manual_seed(17)
    h, shard_v = 256, 1000
    lm_head = SimpleNamespace(
        shard_indices=SimpleNamespace(
            org_vocab_start_index=1000, num_org_elements=shard_v
        ),
        org_vocab_size=8000,
    )
    if fp8_only:
        lm_head.fp8_w8k = torch.randn(h, shard_v).to(torch.float8_e4m3fn)
        lm_head.fp8_scale = torch.rand(1, shard_v, dtype=torch.float32) + 0.1
        with pytest.raises(ValueError, match="target_lm_dtype='bf16'"):
            pack_lm_head_weights(lm_head, target_lm_dtype="bf16")
    else:
        lm_head.weight = nn.Parameter(torch.randn(shard_v, h, dtype=torch.bfloat16))

    lm_fp4, lm_fp4_s = pack_draft_lm_head_nvfp4(lm_head)
    assert lm_fp4.shape == (1, h // 8, LM_TILE_COLS)
    assert lm_fp4.dtype == torch.int32
    assert lm_fp4_s.shape == (1, h // 256, LM_TILE_COLS)
    assert lm_fp4_s.dtype == torch.bfloat16
    assert int(lm_fp4[0, :, shard_v:].abs().sum()) == 0
    assert float(lm_fp4_s[0, :, shard_v:].float().abs().sum()) == 0.0


def test_row_floors_dev_rejects_duplicate_live_slots_and_preserves_sparse_rows() -> (
    None
):
    from sglang_tpu.experimental.speculative.dflash.draft_kv_ring import (
        DraftKvRingFloors,
    )
    from sglang_tpu.megakernels.dflash2_megakernel.ops import DFlash2Megakernel

    mk = DFlash2Megakernel.__new__(DFlash2Megakernel)
    nn.Module.__init__(mk)
    mk.register_buffer("rank_meta", torch.zeros((8,), dtype=torch.int32))
    mk.floors = DraftKvRingFloors(16)
    gen = torch.zeros((16,), dtype=torch.int64)
    mk.floors.record(
        req_rows=torch.tensor([3, 7], dtype=torch.int64),
        prefix_lens=[12, 24],
        req_generation=gen,
    )
    mk._zero_bs_i32 = {}

    sparse_rows = torch.tensor([0, 3, 0, 7], dtype=torch.int64)
    floors_dev = mk._row_floors_dev(sparse_rows, live_bs=2, padded_bs=4)
    assert floors_dev.tolist() == [0, 12, 0, 24]

    dup_rows = torch.tensor([3, 0, 3, 0], dtype=torch.int64)
    with pytest.raises(ValueError, match="Duplicate live request pool slots"):
        mk._row_floors_dev(dup_rows, live_bs=2, padded_bs=4)


def test_pad_guards_reject_excess_token_rows() -> None:
    from sglang_tpu.megakernels.dflash2_megakernel.ops import (
        _pack_external_step_inputs_op,
        _pad_token_tensors_op,
    )

    with pytest.raises(ValueError, match="exceeding kernel_rows=8"):
        _pad_token_tensors_op(
            torch.zeros((12, 16), dtype=torch.bfloat16),
            torch.zeros((12, 32), dtype=torch.bfloat16),
            kernel_rows=8,
        )

    with pytest.raises(ValueError, match="exceeding kernel_rows=8"):
        _pack_external_step_inputs_op(
            req_pool_indices=torch.ones((2,), dtype=torch.int64),
            seq_lens=torch.ones((2,), dtype=torch.int64),
            row_floors=torch.zeros((2,), dtype=torch.int32),
            live_mask=torch.ones((2,), dtype=torch.bool),
            top_ks=torch.ones((2,), dtype=torch.int32),
            temperatures=torch.ones((2,), dtype=torch.float32),
            verified=torch.ones((2, 2), dtype=torch.int32),
            aux=torch.zeros((12, 32), dtype=torch.bfloat16),
            req_meta_rows=8,
            kernel_rows=8,
        )


@pytest.mark.parametrize("external_verify", [False, True])
def test_direct_compile_state_pool_and_step_dispatch(external_verify: bool) -> None:
    from sglang_tpu.experimental.speculative.dflash.draft_kv_ring import (
        DraftKvRingFloors,
    )
    from sglang_tpu.megakernels.dflash2_megakernel.ops import (
        DFlash2Megakernel,
        _DFlash2StatePool,
        _make_direct_specialization_key,
    )

    bs, q, h = 2, 4, 8192
    mk = DFlash2Megakernel.__new__(DFlash2Megakernel)
    nn.Module.__init__(mk)
    mk.meta = {
        "n_layers": 5,
        "hidden": h,
        "inter": 24576,
        "q_heads": 8,
        "kv_heads": 1,
        "head_dim": 128,
        "n_caps": 5,
        "window": 2048,
        "vocab_size": 131072,
        "vocab_pad": 131072,
        "embed_rows": 16384,
        "max_position": 131072,
        "mask_token_id": 131071,
        "conv_taps": 2,
        "conv_group_size": 16,
        "sel_rank": 256,
        "sel_topk": 16,
        "is_causal": False,
        "rms_eps": 1e-6,
        "embed_norm_eps": 0.0,
        "target_output_mult": 1.0,
        "target_softcap": 0.0,
        "draft_output_mult": 1.0,
        "draft_softcap": 0.0,
    }
    mk.max_reqs = 8
    mk.tp_size = 8
    mk.block_verification = False
    mk.simulate_mode = SIMULATE_OFF
    mk.weight_dtype = "fp8"
    mk.target_lm_dtype = "fp8"
    mk.draft_lm_dtype = "nvfp4"
    mk.register_buffer("rank_meta", torch.zeros((8,), dtype=torch.int32))
    mk.register_buffer("kv_k", torch.zeros((4, 1, 8, 8), dtype=torch.float8_e4m3fn))
    mk.register_buffer("kv_v", torch.zeros((4, 1, 8, 8), dtype=torch.float8_e4m3fn))
    mk.register_buffer("prefetched_ids", torch.zeros((4, 8, 128), dtype=torch.int32))
    mk.register_buffer(
        "prefetched_q_logits", torch.zeros((4, 8, 128), dtype=torch.float32)
    )
    mk.register_buffer("dummy_thid", torch.zeros((8, 4), dtype=torch.bfloat16))
    mk.register_buffer("zero_i32_1", torch.zeros((1,), dtype=torch.int32))
    mk.floors = DraftKvRingFloors(8)
    mk._zero_bs_i32 = {}
    mk._zero_bs_i64 = {}
    mk._zero_bs_f32 = {}
    mk._one_bs_i32 = {}
    mk._one_bs_f32 = {}
    mk._sim_i32 = {}
    mk._state_pool = _DFlash2StatePool(mk)
    mk._weight_list = lambda: []
    mk._lm_weight_list = lambda: []
    mk._use_direct_compile = lambda: True

    key_fn = _make_direct_specialization_key(mk._state_pool)
    k1 = key_fn(torch.zeros((2, 4)), bs)
    k2 = key_fn(torch.ones((2, 4)), bs)
    assert k1 == k2
    assert len(mk._state_pool.get_state()) == 4

    called: list[str] = []

    def _fake_out(name: str):
        def _fn(*args):
            called.append(name)
            return (
                torch.zeros((bs,), dtype=torch.int64),
                torch.ones((bs,), dtype=torch.int64),
                torch.full((bs, q), -1, dtype=torch.int64),
                torch.ones((bs,), dtype=torch.int32),
                torch.ones((bs,), dtype=torch.int64),
                torch.zeros((bs * q,), dtype=torch.int64),
                torch.full((bs,), q, dtype=torch.int64),
                torch.zeros((bs,), dtype=torch.int64),
                torch.ones((1,), dtype=torch.float32),
                torch.tensor([1], dtype=torch.int32),
            )

        return _fn

    mk._get_direct_step_op = lambda: _fake_out("step")
    mk._get_direct_ext_step_op = lambda: _fake_out("ext_step")

    accept, next_rng, fence = mk.step(
        target_hidden=torch.zeros((bs * q, 4), dtype=torch.bfloat16),
        aux_hidden=torch.zeros((bs * q, 4), dtype=torch.bfloat16),
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([1, 2], dtype=torch.int64),
        live_bs=2,
        seq_lens=torch.tensor([4, 5], dtype=torch.int64),
        live_mask=torch.tensor([True, True], dtype=torch.bool),
        q=q,
        temperatures=torch.ones((bs,), dtype=torch.float32),
        top_ks=torch.full((bs,), 16, dtype=torch.int32),
        top_ps=torch.full((bs,), 0.9, dtype=torch.float32),
        min_ps=torch.zeros((bs,), dtype=torch.float32),
        external_verify=external_verify,
        rng_step=torch.zeros((1,), dtype=torch.int32),
    )
    assert called == ["ext_step" if external_verify else "step"]
    assert int(next_rng.item()) == 1
    assert accept.accept_lens.tolist() == [1, 1]
    assert fence.shape == (1,)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
