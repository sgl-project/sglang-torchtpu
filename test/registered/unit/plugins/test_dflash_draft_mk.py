# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the DFlash2 draft megakernel (K2): config, VMEM budget, packing, and math parity."""

from __future__ import annotations

import jax
import jax.experimental.pallas as pl
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch._dynamo.config

from sglang.srt.models.dflash import _grouped_conv
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFLASH_DRAFT_COLLECTIVE_ID,
    DFLASH_KV_WRITER_COLLECTIVE_ID,
    DFLASH_RING_SLOT_K_U32,
    DFLASH_RING_SLOT_N,
    DFLASH_SMALL,
    DFLASH_SMALL_ROWS,
    TPU_V7X_VMEM_CAPACITY_BYTES,
    VMEM_COMPILER_HEADROOM_BYTES,
    DFlashMKConfig,
    dflash_vmem_budget_bytes,
    pad_rows_to_sublane,
)
from sglang_tpu.megakernels.dflash_megakernel.kernel import (
    _qk_norm_and_neox_rope,
    dflash_scratch_vmem_bytes,
)
from sglang_tpu.megakernels.dflash_megakernel.ops import (
    DFlashDraftMegakernel,
    _ref_grouped_conv,
    _ref_neox_rope,
    _ref_swa_attention,
    dflash_draft_block_ref,
)
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    LAYER_WEIGHT_NAMES,
    dflash_layer_tiles,
    pack_dflash_smalls,
    pack_dflash_weights,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    ("block_size", "b"),
    [
        (4, 1),
        (4, 2),
        (4, 4),
        (4, 8),
        (4, 10),
        (4, 12),
        (4, 16),
        (8, 1),
        (8, 2),
        (8, 3),
        (8, 4),
        (8, 8),
    ],
)
@pytest.mark.parametrize("conv_slice", [False, True])
def test_muse_spark_config_vmem_budget_and_headroom(
    block_size: int, b: int, conv_slice: bool
) -> None:
    """Every Muse Spark bucket (bs=4 b=1..16, bs=8 b=1..8) fits inside 56 MiB declared VMEM."""
    cfg = DFlashMKConfig.for_muse_spark(
        b=b, block_size=block_size, conv_slice=conv_slice
    )
    assert cfg.block_size == block_size
    assert cfg.gamma == block_size - 1
    assert cfg.rows == pad_rows_to_sublane(b * block_size)
    assert cfg.rows % 8 == 0
    assert cfg.effective_row_tile % block_size == 0
    assert (
        cfg.use_gather_few is False
    )  # Calibrated to Stage 0 arm 110 (RS+AG wins at all R).
    assert cfg.stream_depth == 4  # Calibrated to Stage 0 arm 104 (4 DMAs = 3.18 TB/s).

    budget = dflash_vmem_budget_bytes(cfg)
    scratch_bytes = dflash_scratch_vmem_bytes(cfg)
    max_declared = TPU_V7X_VMEM_CAPACITY_BYTES - VMEM_COMPILER_HEADROOM_BYTES
    assert budget <= max_declared
    assert scratch_bytes <= budget
    # Scratch plan must stay within 56 MiB leaving >= 8 MiB for compiler temporaries.
    assert scratch_bytes <= max_declared


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"tp": 4},
        {"block_size": 6},
        {"block_size": 16},
        {"block_size": 8, "n_req": 9, "rows": 72},
        {"n_req": 0},
        {"n_req": 17},
        {"rows": 12, "n_req": 3},
        {"kv_heads": 2},
        {"head_dim": 64},
        {"conv_taps": 3},
        {"kv_dtype": "int8"},
        {"ring_slots": 4, "stream_depth": 4},
        {"ring_slots": 15, "stream_depth": 4},  # Exceeds 56 MiB declared VMEM budget.
    ],
)
def test_config_validation_rejects_unsupported_shapes(bad_kwargs: dict) -> None:
    """Unsupported configurations fail loudly at construction (no silent fallback)."""
    with pytest.raises(ValueError):
        DFlashMKConfig(**bad_kwargs).validate()


def test_collective_ids_are_distinct_from_coresident_kernels() -> None:
    """Phase 1 collective IDs do not collide with any existing TPU Pallas collective kernel."""
    existing_ids = {0, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 15, 17, 18}
    assert DFLASH_KV_WRITER_COLLECTIVE_ID not in existing_ids
    assert DFLASH_DRAFT_COLLECTIVE_ID not in existing_ids
    assert DFLASH_KV_WRITER_COLLECTIVE_ID != DFLASH_DRAFT_COLLECTIVE_ID


@pytest.mark.parametrize("conv_slice", [False, True])
def test_layer_tile_schedule_fits_ring_slot_and_covers_all_weights(
    conv_slice: bool,
) -> None:
    """Every tile fits in [2048, 512] u32 and covers each projection's exact column count."""
    cfg = DFlashMKConfig.for_muse_spark(b=4, conv_slice=conv_slice)
    tiles = dflash_layer_tiles(cfg)

    cols_by_name: dict[str, int] = {}
    for tile in tiles:
        assert tile.k_dim <= DFLASH_RING_SLOT_K_U32 * 4
        assert tile.k_dim % 32 == 0
        assert tile.tn <= DFLASH_RING_SLOT_N
        assert tile.tn % 128 == 0
        assert tile.n0 % 128 == 0
        cols_by_name[tile.name] = cols_by_name.get(tile.name, 0) + tile.tn

    expected_conv_n = cfg.conv_proj_local if conv_slice else cfg.conv_proj_out
    assert cols_by_name["aconv"] == expected_conv_n
    assert cols_by_name["mconv"] == expected_conv_n
    assert cols_by_name["qkv"] == cfg.qkv_dim
    assert cols_by_name["o"] == cfg.hidden
    assert cols_by_name["gate_up"] == cfg.gate_up_dim
    assert cols_by_name["down"] == cfg.hidden

    # Interleaved gate_up pairs: even index = gate (sub_idx=0), odd index = up (sub_idx=1).
    gu_tiles = [t for t in tiles if t.name == "gate_up"]
    assert len(gu_tiles) == 2 * (cfg.inter_local // DFLASH_RING_SLOT_N)
    for i in range(0, len(gu_tiles), 2):
        assert gu_tiles[i].sub_idx == 0
        assert gu_tiles[i + 1].sub_idx == 1
        assert gu_tiles[i].group_idx == gu_tiles[i + 1].group_idx
        assert gu_tiles[i + 1].n0 == gu_tiles[i].n0 + cfg.inter_local


@pytest.mark.parametrize("block_size", [4, 8])
def test_grouped_conv_matches_core_dflash_bit_for_bit(block_size: int) -> None:
    """JAX grouped conv math matches core python/sglang/srt/models/dflash.py::_grouped_conv."""
    rows = 16 if block_size == 8 else 8
    cfg = DFlashMKConfig(
        tp=1,
        n_layers=1,
        hidden=1024,
        q_heads=2,
        kv_heads=1,
        head_dim=128,
        inter_local=512,
        block_size=block_size,
        conv_taps=2,
        conv_groups=64,
        conv_group_size=16,
        vocab_size=512,
        v_local=512,
        v_pad=512,
        top_k=4,
        n_req=2,
        rows=rows,
        ring_slots=6,
        stream_depth=4,
    ).validate()

    rng = np.random.default_rng(42 + block_size)
    x_np = rng.standard_normal((rows, 1024)).astype(np.float32)
    delta_np = rng.standard_normal((rows, 2, 64)).astype(np.float32)
    base_np = rng.standard_normal((2, 64, 16)).astype(np.float32)

    # Core PyTorch reference (_grouped_conv expects flat base [taps, hidden] in f32).
    x_t = torch.from_numpy(x_np)
    delta_t = torch.from_numpy(delta_np)
    base_t = torch.from_numpy(base_np.reshape(2, 1024))
    with torch._dynamo.config.patch(disable=True):
        core_out = _grouped_conv(
            x_t,
            delta_t,
            base_t,
            block_size=block_size,
            num_groups=64,
            group_size=16,
            taps=2,
        )
    core_bf16 = core_out.to(torch.bfloat16).float().numpy()

    jax_out = _ref_grouped_conv(
        jnp.asarray(x_np, jnp.bfloat16),
        jnp.asarray(delta_np, jnp.float32),
        jnp.asarray(base_np, jnp.bfloat16),
        cfg=cfg,
    )
    np.testing.assert_allclose(
        np.asarray(jax_out, dtype=np.float32), core_bf16, rtol=2e-2, atol=2e-2
    )

    # Verify MXU 0/1 expand + sublane roll matches _ref_grouped_conv bit-for-bit on bf16 delta.
    delta_bf16 = jnp.asarray(delta_np, jnp.bfloat16)
    jax_out_bf16_delta = _ref_grouped_conv(
        jnp.asarray(x_np, jnp.bfloat16),
        delta_bf16,
        jnp.asarray(base_np, jnp.bfloat16),
        cfg=cfg,
    )
    expand = (np.arange(1024)[None, :] // 16 == np.arange(64)[:, None]).astype(
        np.float32
    )
    d0 = delta_bf16[:, 0, :] @ jnp.asarray(expand, jnp.bfloat16)
    d1 = delta_bf16[:, 1, :] @ jnp.asarray(expand, jnp.bfloat16)
    x_f = jnp.asarray(x_np, jnp.bfloat16).astype(jnp.float32)
    has_tap1 = (jnp.arange(rows)[:, None] % block_size) >= 1
    x_shift = jnp.where(has_tap1, jnp.roll(x_f, 1, axis=0), 0.0)
    b0 = jnp.asarray(base_np[0].reshape(1, 1024), jnp.bfloat16).astype(jnp.float32)
    b1 = jnp.asarray(base_np[1].reshape(1, 1024), jnp.bfloat16).astype(jnp.float32)
    rolled_out = ((b0 + d0) * x_f + (b1 + d1) * x_shift).astype(jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(rolled_out, dtype=np.float32),
        np.asarray(jax_out_bf16_delta, dtype=np.float32),
    )


def test_neox_rope_half_roll_matches_split_cat() -> None:
    """128-lane half-roll neox RoPE matches split/concat neox RoPE bit-for-bit."""
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((8, 128)).astype(np.float32))
    angles = rng.standard_normal((8, 64)).astype(np.float32)
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)

    ref = _ref_neox_rope(x[:, None, :], cos[:, None, :], sin[:, None, :])[:, 0, :]
    cos_full = jnp.concatenate([cos, cos], axis=-1)
    sin_signed = jnp.concatenate([-sin, sin], axis=-1)
    rolled = x * cos_full + jnp.roll(x, shift=64, axis=1) * sin_signed
    np.testing.assert_allclose(np.asarray(rolled), np.asarray(ref), rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("kv_dtype", ["fp8_e4m3", "bfloat16"])
@pytest.mark.parametrize("swa", [0, 32, 260])
def test_non_causal_swa_attention_boundary_and_window(kv_dtype: str, swa: int) -> None:
    """Non-causal SWA attention attends to full 4-token block and enforces sliding window."""
    cfg = DFlashMKConfig(
        tp=1,
        n_layers=1,
        hidden=1024,
        q_heads=2,
        kv_heads=1,
        head_dim=128,
        inter_local=512,
        block_size=4,
        conv_taps=2,
        conv_groups=64,
        conv_group_size=16,
        vocab_size=512,
        v_local=512,
        v_pad=512,
        top_k=4,
        page_size=64,
        sliding_window=128,
        max_pages_per_req=5,
        kv_dtype=kv_dtype,
        n_req=2,
        rows=8,
        ring_slots=6,
        stream_depth=4,
    ).validate()

    rng = np.random.default_rng(13 + swa)
    dt = jnp.float8_e4m3fn if kv_dtype == "fp8_e4m3" else jnp.bfloat16
    q = jnp.asarray(rng.standard_normal((8, 2, 128)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((8, 1, 128)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((8, 1, 128)) * 0.2, jnp.bfloat16)
    kv_buf = jnp.zeros(
        (12, cfg.page_size, cfg.kv_heads_packed, cfg.kv_packing, 128), dtype=dt
    )
    kv_buf = kv_buf.at[:, :, 0, 0, :].set(
        jnp.asarray(rng.standard_normal((12, cfg.page_size, 128)) * 0.2, dt)
    )
    kv_buf = kv_buf.at[:, :, 0, 1, :].set(
        jnp.asarray(rng.standard_normal((12, cfg.page_size, 128)) * 0.2, dt)
    )
    kv_lens = jnp.array([swa + 4, swa + 4], dtype=jnp.int32)
    page_indices = jnp.arange(10, dtype=jnp.int32)

    out = _ref_swa_attention(q, k, v, kv_buf, kv_lens, page_indices, cfg=cfg)
    assert out.shape == (8, 256)
    assert np.all(np.isfinite(np.asarray(out, dtype=np.float32)))

    # When swa == 0, mutating kv_buf must NOT change output (only own 4 block tokens live).
    if swa == 0:
        kv_buf_alt = kv_buf.at[:, :, 0, 1, :].set(jnp.asarray(1.0, dt))
        out_alt = _ref_swa_attention(
            q, k, v, kv_buf_alt, kv_lens, page_indices, cfg=cfg
        )
        np.testing.assert_array_equal(np.asarray(out), np.asarray(out_alt))

    # Non-causal check: mutating block token 3's V must change block token 0's output.
    v_pert = v.at[3].set(v[3] + jnp.asarray(5.0, jnp.bfloat16))
    out_pert = _ref_swa_attention(q, k, v_pert, kv_buf, kv_lens, page_indices, cfg=cfg)
    assert (
        float(
            jnp.max(
                jnp.abs(out_pert[0].astype(jnp.float32) - out[0].astype(jnp.float32))
            )
        )
        > 1e-3
    )


def test_non_causal_swa_unaligned_3chunk_and_no_oob_reads() -> None:
    """Unaligned ctx_len in (2047, 2306] spans 3 chunks safely without OOB page reads."""
    cfg = DFlashMKConfig(
        tp=1,
        n_layers=1,
        hidden=1024,
        q_heads=2,
        kv_heads=1,
        head_dim=128,
        inter_local=512,
        block_size=4,
        conv_taps=2,
        conv_groups=64,
        conv_group_size=16,
        vocab_size=512,
        v_local=500,
        v_pad=512,
        top_k=4,
        page_size=256,
        sliding_window=2048,
        max_pages_per_req=10,
        kv_dtype="fp8_e4m3",
        n_req=2,
        rows=8,
        emb_is_partial=False,
        ring_slots=6,
        stream_depth=4,
    ).validate()

    # Verify chunk bounds & clamped page offsets never exceed max_pages_per_req (10)
    # for 3-chunk unaligned contexts (ctx_len=2176 and ctx_len=2306).
    cpt = cfg.kv_chunk_pages * cfg.page_size
    for ctx_len, exp_chunks in [(2048, 2), (2176, 3), (2306, 3)]:
        first_tok = max(ctx_len - cfg.sliding_window + 1, 0)
        first_ch = first_tok // cpt
        n_ch = (ctx_len - 1) // cpt - first_ch + 1
        assert n_ch == exp_chunks
        for ci in range(first_ch, first_ch + n_ch):
            for pi in range(cfg.kv_chunk_pages):
                pg_no = min(ci * cfg.kv_chunk_pages + pi, cfg.max_pages_per_req - 1)
                assert 0 <= pg_no < cfg.max_pages_per_req

    rng = np.random.default_rng(2049)
    q = jnp.asarray(rng.standard_normal((8, 2, 128)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((8, 1, 128)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((8, 1, 128)) * 0.2, jnp.bfloat16)
    kv_buf = jnp.zeros((22, 256, 1, 4, 128), dtype=jnp.float8_e4m3fn)
    kv_buf = kv_buf.at[:, :, 0, 0, :].set(
        jnp.asarray(rng.standard_normal((22, 256, 128)) * 0.2, jnp.float8_e4m3fn)
    )
    kv_buf = kv_buf.at[:, :, 0, 1, :].set(
        jnp.asarray(rng.standard_normal((22, 256, 128)) * 0.2, jnp.float8_e4m3fn)
    )
    # Req 0 uses pages [0..9] (ctx_len=2176 -> 9 live pages [0..8], page 9 unused);
    # Req 1 uses distinct pages [10..19] (ctx_len=2306 -> page 10 outside SWA, pages 11..19 live).
    kv_lens = jnp.array([2176 + 4, 2306 + 4], dtype=jnp.int32)
    page_indices = jnp.arange(20, dtype=jnp.int32)

    out = _ref_swa_attention(q, k, v, kv_buf, kv_lens, page_indices, cfg=cfg)
    assert out.shape == (8, 256)
    assert np.all(np.isfinite(np.asarray(out, dtype=np.float32)))

    # Poison unused/out-of-window pages (req 0 page 9, req 1 page 10, extra pages 20..21)
    # with large finite fp8 values; outputs must stay bit-exact.
    poison = jnp.full((256, 128), 400.0, dtype=jnp.float8_e4m3fn)
    kv_poisoned = kv_buf.at[9, :, 0, :2, :].set(poison[:, None, :])
    kv_poisoned = kv_poisoned.at[10, :, 0, :2, :].set(poison[:, None, :])
    kv_poisoned = kv_poisoned.at[20:, :, 0, :2, :].set(poison[None, :, None, :])
    out_poisoned = _ref_swa_attention(
        q, k, v, kv_poisoned, kv_lens, page_indices, cfg=cfg
    )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(out_poisoned))

    # Verify req 1 page 19's first 2 tokens [2304, 2305] ARE live while token 2306+ is masked.
    kv_live_mut = kv_buf.at[19, 1, 0, 1, :].set(jnp.asarray(4.0, jnp.float8_e4m3fn))
    out_live_mut = _ref_swa_attention(
        q, k, v, kv_live_mut, kv_lens, page_indices, cfg=cfg
    )
    assert (
        float(
            jnp.max(
                jnp.abs(
                    out_live_mut[4:].astype(jnp.float32) - out[4:].astype(jnp.float32)
                )
            )
        )
        > 1e-3
    )
    np.testing.assert_array_equal(np.asarray(out[:4]), np.asarray(out_live_mut[:4]))


def test_swa_online_softmax_rel_ctx_2306_page0_nan_poison() -> None:
    """Fully-masked leading page 0 poisoned with NaN at rel_ctx_len=2306 must not poison output."""
    cfg = DFlashMKConfig(
        tp=1,
        n_layers=1,
        hidden=1024,
        q_heads=2,
        kv_heads=1,
        head_dim=128,
        inter_local=512,
        block_size=4,
        conv_taps=2,
        conv_groups=64,
        conv_group_size=16,
        vocab_size=512,
        v_local=500,
        v_pad=512,
        top_k=4,
        page_size=256,
        sliding_window=2048,
        max_pages_per_req=10,
        kv_dtype="fp8_e4m3",
        n_req=1,
        rows=8,
        emb_is_partial=False,
        ring_slots=6,
        stream_depth=4,
    ).validate()

    rng = np.random.default_rng(2306)
    q = jnp.asarray(rng.standard_normal((8, 2, 128)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((8, 1, 128)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((8, 1, 128)) * 0.2, jnp.bfloat16)
    kv_clean = jnp.zeros((10, 256, 1, 4, 128), dtype=jnp.float8_e4m3fn)
    kv_clean = kv_clean.at[:, :, 0, 0, :].set(
        jnp.asarray(rng.standard_normal((10, 256, 128)) * 0.2, jnp.float8_e4m3fn)
    )
    kv_clean = kv_clean.at[:, :, 0, 1, :].set(
        jnp.asarray(rng.standard_normal((10, 256, 128)) * 0.2, jnp.float8_e4m3fn)
    )
    kv_k_nan = kv_clean.at[0, :, 0, 0, :].set(jnp.asarray(jnp.nan, jnp.float8_e4m3fn))
    kv_kv_nan = kv_k_nan.at[0, :, 0, 1, :].set(jnp.asarray(jnp.nan, jnp.float8_e4m3fn))

    ctx_len = 2306
    kv_lens = jnp.array([ctx_len + 4], dtype=jnp.int32)
    page_indices = jnp.arange(10, dtype=jnp.int32)

    ref_clean = _ref_swa_attention(q, k, v, kv_clean, kv_lens, page_indices, cfg=cfg)[
        :4
    ]
    ref_k_nan = _ref_swa_attention(q, k, v, kv_k_nan, kv_lens, page_indices, cfg=cfg)[
        :4
    ]
    np.testing.assert_array_equal(np.asarray(ref_clean), np.asarray(ref_k_nan))

    def _run_kernel_online_softmax(
        kv_buf: jax.Array, *, mask_p_and_v: bool
    ) -> jax.Array:
        neg = jnp.float32(-1e30)
        sm_scale_log2 = jnp.float32((cfg.head_dim**-0.5) * float(np.log2(np.e)))
        q_scaled = (q[:4].reshape(8, 128).astype(jnp.float32) * sm_scale_log2).astype(
            jnp.bfloat16
        )
        ps = cfg.page_size
        cp = cfg.kv_chunk_pages
        q_tok_off = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 2)[:, None]
        row_win_min = ctx_len + q_tok_off - jnp.int32(cfg.sliding_window - 1)
        v_win_min = ctx_len - jnp.int32(cfg.sliding_window - 1)
        page_iota = jnp.arange(ps, dtype=jnp.int32)[None, :]
        v_page_iota = jnp.arange(ps, dtype=jnp.int32)[:, None]

        m = jnp.full((8, 1), neg, jnp.float32)
        lsum = jnp.zeros((8, 1), jnp.float32)
        acc = jnp.zeros((8, 128), jnp.float32)
        first_tok = max(ctx_len - cfg.sliding_window + 1, 0)
        cpt = cp * ps
        first_ch = first_tok // cpt
        n_ch = (ctx_len - 1) // cpt - first_ch + 1
        assert first_ch == 0 and n_ch == 3
        for ci in range(first_ch, first_ch + n_ch):
            for pi in range(cp):
                pg_no = min(ci * cp + pi, cfg.max_pages_per_req - 1)
                k_pg = kv_buf[pg_no, :, 0, 0, :]
                v_pg = kv_buf[pg_no, :, 0, 1, :]
                scores = jax.lax.dot_general(
                    q_scaled,
                    k_pg,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                k_base = (ci * cp + pi) * ps
                k_pos = k_base + page_iota
                live = (k_pos < ctx_len) & (k_pos >= row_win_min)
                scores = jnp.where(live, scores, neg)
                m_new = jnp.maximum(m, jnp.max(scores, axis=1, keepdims=True))
                corr = jnp.exp2(m - m_new)
                p = (
                    jnp.where(live, jnp.exp2(scores - m_new), jnp.float32(0.0))
                    if mask_p_and_v
                    else jnp.exp2(scores - m_new)
                )
                lsum = lsum * corr + jnp.sum(p, axis=1, keepdims=True)
                if mask_p_and_v:
                    v_pos = k_base + v_page_iota
                    v_live = (v_pos < ctx_len) & (v_pos >= v_win_min)
                    v_pg = jnp.where(
                        v_live, v_pg.astype(jnp.bfloat16), jnp.bfloat16(0.0)
                    )
                acc = acc * corr + jnp.dot(
                    p.astype(jnp.bfloat16), v_pg, preferred_element_type=jnp.float32
                )
                m = m_new

        k_4 = k[:4, 0, :].astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)
        v_4 = v[:4, 0, :].astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)
        s_own = jax.lax.dot_general(
            q_scaled, k_4, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        m_new = jnp.maximum(m, jnp.max(s_own, axis=1, keepdims=True))
        corr = jnp.exp2(m - m_new)
        p_own = jnp.exp2(s_own - m_new)
        lsum = lsum * corr + jnp.sum(p_own, axis=1, keepdims=True)
        acc = acc * corr + jnp.dot(
            p_own.astype(jnp.bfloat16), v_4, preferred_element_type=jnp.float32
        )
        out = acc / jnp.maximum(lsum, jnp.float32(1e-30))
        return out.reshape(4, 256).astype(jnp.bfloat16)

    out_unfixed = _run_kernel_online_softmax(kv_kv_nan, mask_p_and_v=False)
    assert np.all(np.isnan(np.asarray(out_unfixed, dtype=np.float32)))

    out_fixed_clean = _run_kernel_online_softmax(kv_clean, mask_p_and_v=True)
    out_fixed_nan = _run_kernel_online_softmax(kv_kv_nan, mask_p_and_v=True)
    assert np.all(np.isfinite(np.asarray(out_fixed_nan, dtype=np.float32)))
    np.testing.assert_array_equal(
        np.asarray(out_fixed_nan), np.asarray(out_fixed_clean)
    )
    np.testing.assert_allclose(
        np.asarray(out_fixed_nan, dtype=np.float32),
        np.asarray(ref_clean, dtype=np.float32),
        atol=2e-2,
        rtol=2e-2,
    )


def test_pack_smalls_and_ref_forward_smoke() -> None:
    """pack_dflash_weights preserves every smalls row and dflash_draft_block_ref produces valid top-k."""
    cfg = DFlashMKConfig(
        tp=1,
        n_layers=2,
        hidden=1024,
        q_heads=2,
        kv_heads=1,
        head_dim=128,
        inter_local=512,
        block_size=4,
        conv_taps=2,
        conv_groups=64,
        conv_group_size=16,
        vocab_size=512,
        v_local=500,
        v_pad=512,
        top_k=4,
        page_size=64,
        sliding_window=128,
        max_pages_per_req=4,
        kv_dtype="fp8_e4m3",
        n_req=2,
        rows=8,
        emb_is_partial=False,
        ring_slots=6,
        stream_depth=4,
    ).validate()

    rng = np.random.default_rng(123)
    L, H = cfg.n_layers, cfg.hidden

    def rand_fp8(shape):
        return jnp.asarray(rng.standard_normal(shape) * 16.0, jnp.float8_e4m3fn)

    def rand_s(n):
        return jnp.asarray(rng.uniform(1e-4, 2e-4, (1, n)), jnp.float32)

    w = {
        "qkv_w": [rand_fp8((H, cfg.qkv_dim)) for _ in range(L)],
        "qkv_s": [rand_s(cfg.qkv_dim) for _ in range(L)],
        "o_w": [rand_fp8((cfg.q_dim, H)) for _ in range(L)],
        "o_s": [rand_s(H) for _ in range(L)],
        "attn_conv_w": [rand_fp8((H, cfg.conv_proj_out)) for _ in range(L)],
        "attn_conv_s": [rand_s(cfg.conv_proj_out) for _ in range(L)],
        "attn_conv_base0": [
            jnp.asarray(rng.standard_normal((2, 64, 16)) * 0.2 + 0.5, jnp.bfloat16)
            for _ in range(L)
        ],
        "attn_conv_base1": [
            jnp.asarray(rng.standard_normal((2, 64, 16)) * 0.2 + 0.5, jnp.bfloat16)
            for _ in range(L)
        ],
        "mlp_conv_w": [rand_fp8((H, cfg.conv_proj_out)) for _ in range(L)],
        "mlp_conv_s": [rand_s(cfg.conv_proj_out) for _ in range(L)],
        "mlp_conv_base0": [
            jnp.asarray(rng.standard_normal((2, 64, 16)) * 0.2 + 0.5, jnp.bfloat16)
            for _ in range(L)
        ],
        "mlp_conv_base1": [
            jnp.asarray(rng.standard_normal((2, 64, 16)) * 0.2 + 0.5, jnp.bfloat16)
            for _ in range(L)
        ],
        "gate_up_w": [rand_fp8((H, cfg.gate_up_dim)) for _ in range(L)],
        "gate_up_s": [rand_s(cfg.gate_up_dim) for _ in range(L)],
        "down_w": [rand_fp8((cfg.inter_local, H)) for _ in range(L)],
        "down_s": [rand_s(H) for _ in range(L)],
        "in_norm_w": [jnp.ones((H,), jnp.bfloat16) for _ in range(L)],
        "post_norm_w": [jnp.ones((H,), jnp.bfloat16) for _ in range(L)],
        "q_norm_w": [jnp.ones((128,), jnp.bfloat16) for _ in range(L)],
        "k_norm_w": [jnp.ones((128,), jnp.bfloat16) for _ in range(L)],
        "final_norm_w": jnp.ones((H,), jnp.bfloat16),
        "head_w": rand_fp8((H, cfg.v_pad)),
        "head_s": jnp.where(
            jnp.arange(cfg.v_pad)[None, :] < cfg.v_local, rand_s(cfg.v_pad), 0.0
        ),
    }

    smalls, final_norm = pack_dflash_smalls(w, cfg=cfg)
    assert smalls.shape == (L, DFLASH_SMALL_ROWS, H)
    assert final_norm.shape == (8, H)
    np.testing.assert_allclose(
        np.asarray(smalls[0, DFLASH_SMALL["o_s"]]),
        np.asarray(w["o_s"][0][0]),
    )
    packed = pack_dflash_weights(w, cfg=cfg)
    assert len(packed.flat_layer_weights()) == len(LAYER_WEIGHT_NAMES) * L

    x = {
        "emb": jnp.asarray(rng.standard_normal((8, H)) * 0.25, jnp.bfloat16),
        "cos": jnp.ones((8, 1, 64), jnp.bfloat16),
        "sin": jnp.zeros((8, 1, 64), jnp.bfloat16),
        "kv_lens": jnp.array([36, 68], dtype=jnp.int32),
        "page_indices": jnp.arange(8, dtype=jnp.int32),
    }
    kv = [
        jnp.zeros((10, cfg.page_size, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(L)
    ]
    ids, vals, draft_h = dflash_draft_block_ref(w, x, kv, b=2, tp=1, cfg=cfg)
    assert ids.shape == (6, cfg.top_k)
    assert vals.shape == (6, cfg.top_k)
    assert draft_h.shape == (6, H)
    # Padded vocab tail (>= v_local=500) must never be selected.
    assert int(jnp.max(ids)) < cfg.v_local
    # Unary softcap bounds every candidate value strictly within (-20, 20).
    assert float(jnp.max(jnp.abs(vals))) < cfg.final_logit_softcapping


def test_swa_online_softmax_rel_ctx_2310_block_size_8_page0_nan_poison() -> None:
    """At block_size=8 and rel_ctx_len=2310 (8-token overlap lead), page 0 NaN must not poison
    output, and per-query SWA boundary must keep key 263 live for t=0 while masking 263..269 for t=7."""
    cfg = DFlashMKConfig(
        tp=1,
        n_layers=1,
        hidden=1024,
        q_heads=2,
        kv_heads=1,
        head_dim=128,
        inter_local=512,
        block_size=8,
        conv_taps=2,
        conv_groups=64,
        conv_group_size=16,
        vocab_size=512,
        v_local=500,
        v_pad=512,
        top_k=4,
        page_size=256,
        sliding_window=2048,
        max_pages_per_req=10,
        kv_dtype="fp8_e4m3",
        n_req=1,
        rows=8,
        emb_is_partial=False,
        ring_slots=6,
        stream_depth=4,
    ).validate()

    rng = np.random.default_rng(2310)
    q = jnp.asarray(rng.standard_normal((8, 2, 128)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((8, 1, 128)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((8, 1, 128)) * 0.2, jnp.bfloat16)
    kv_clean = jnp.zeros((10, 256, 1, 4, 128), dtype=jnp.float8_e4m3fn)
    kv_clean = kv_clean.at[:, :, 0, 0, :].set(
        jnp.asarray(rng.standard_normal((10, 256, 128)) * 0.2, jnp.float8_e4m3fn)
    )
    kv_clean = kv_clean.at[:, :, 0, 1, :].set(
        jnp.asarray(rng.standard_normal((10, 256, 128)) * 0.2, jnp.float8_e4m3fn)
    )
    kv_kv_nan = kv_clean.at[0, :, 0, :2, :].set(jnp.asarray(jnp.nan, jnp.float8_e4m3fn))

    ctx_len = 2310
    kv_lens = jnp.array([ctx_len + 8], dtype=jnp.int32)
    page_indices = jnp.arange(10, dtype=jnp.int32)
    ref_clean = _ref_swa_attention(q, k, v, kv_clean, kv_lens, page_indices, cfg=cfg)

    def _run_kernel_online_softmax_bs8(
        kv_buf: jax.Array, *, mask_p_and_v: bool
    ) -> jax.Array:
        neg = jnp.float32(-1e30)
        sm_scale_log2 = jnp.float32((cfg.head_dim**-0.5) * float(np.log2(np.e)))
        q_scaled = (q.reshape(16, 128).astype(jnp.float32) * sm_scale_log2).astype(
            jnp.bfloat16
        )
        ps = cfg.page_size
        cp = cfg.kv_chunk_pages
        q_tok_off = jnp.repeat(jnp.arange(8, dtype=jnp.int32), 2)[:, None]
        row_win_min = ctx_len + q_tok_off - jnp.int32(cfg.sliding_window - 1)
        v_win_min = ctx_len - jnp.int32(cfg.sliding_window - 1)
        page_iota = jnp.arange(ps, dtype=jnp.int32)[None, :]
        v_page_iota = jnp.arange(ps, dtype=jnp.int32)[:, None]

        m = jnp.full((16, 1), neg, jnp.float32)
        lsum = jnp.zeros((16, 1), jnp.float32)
        acc = jnp.zeros((16, 128), jnp.float32)
        first_tok = max(ctx_len - cfg.sliding_window + 1, 0)
        cpt = cp * ps
        first_ch = first_tok // cpt
        n_ch = (ctx_len - 1) // cpt - first_ch + 1
        assert first_ch == 0 and n_ch == 3
        for ci in range(first_ch, first_ch + n_ch):
            for pi in range(cp):
                pg_no = min(ci * cp + pi, cfg.max_pages_per_req - 1)
                k_pg = kv_buf[pg_no, :, 0, 0, :]
                v_pg = kv_buf[pg_no, :, 0, 1, :]
                scores = jax.lax.dot_general(
                    q_scaled,
                    k_pg,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                k_base = (ci * cp + pi) * ps
                k_pos = k_base + page_iota
                live = (k_pos < ctx_len) & (k_pos >= row_win_min)
                scores = jnp.where(live, scores, neg)
                m_new = jnp.maximum(m, jnp.max(scores, axis=1, keepdims=True))
                corr = jnp.exp2(m - m_new)
                p = (
                    jnp.where(live, jnp.exp2(scores - m_new), jnp.float32(0.0))
                    if mask_p_and_v
                    else jnp.exp2(scores - m_new)
                )
                lsum = lsum * corr + jnp.sum(p, axis=1, keepdims=True)
                if mask_p_and_v:
                    v_pos = k_base + v_page_iota
                    v_live = (v_pos < ctx_len) & (v_pos >= v_win_min)
                    v_pg = jnp.where(
                        v_live, v_pg.astype(jnp.bfloat16), jnp.bfloat16(0.0)
                    )
                acc = acc * corr + jnp.dot(
                    p.astype(jnp.bfloat16), v_pg, preferred_element_type=jnp.float32
                )
                m = m_new

        # Own 8 block tokens (all 8 live, zero padding at block_size=8).
        k_8 = k[:, 0, :].astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)
        v_8 = v[:, 0, :].astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)
        s_own = jax.lax.dot_general(
            q_scaled, k_8, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        m_new = jnp.maximum(m, jnp.max(s_own, axis=1, keepdims=True))
        corr = jnp.exp2(m - m_new)
        p_own = jnp.exp2(s_own - m_new)
        lsum = lsum * corr + jnp.sum(p_own, axis=1, keepdims=True)
        acc = acc * corr + jnp.dot(
            p_own.astype(jnp.bfloat16), v_8, preferred_element_type=jnp.float32
        )
        out = acc / jnp.maximum(lsum, jnp.float32(1e-30))
        return out.reshape(8, 256).astype(jnp.bfloat16)

    out_unfixed = _run_kernel_online_softmax_bs8(kv_kv_nan, mask_p_and_v=False)
    assert np.all(np.isnan(np.asarray(out_unfixed, dtype=np.float32)))

    out_clean = _run_kernel_online_softmax_bs8(kv_clean, mask_p_and_v=True)
    out_nan = _run_kernel_online_softmax_bs8(kv_kv_nan, mask_p_and_v=True)
    assert np.all(np.isfinite(np.asarray(out_nan, dtype=np.float32)))
    np.testing.assert_array_equal(np.asarray(out_nan), np.asarray(out_clean))
    np.testing.assert_allclose(
        np.asarray(out_nan, dtype=np.float32),
        np.asarray(ref_clean, dtype=np.float32),
        atol=2e-2,
        rtol=2e-2,
    )

    # Per-query SWA window boundary check at rel_ctx_len=2310:
    #   t=0 -> row_win_min = 2310 + 0 - 2047 = 263 (page 1, slot 7): key 263 is live.
    #   t=7 -> row_win_min = 2310 + 7 - 2047 = 270 (page 1, slot 14): keys 263..269 masked.
    kv_mut_263_269 = kv_clean.at[1, 7:14, 0, 1, :].set(
        jnp.asarray(4.0, jnp.float8_e4m3fn)
    )
    out_mut = _run_kernel_online_softmax_bs8(kv_mut_263_269, mask_p_and_v=True)
    assert (
        float(
            jnp.max(
                jnp.abs(
                    out_mut[0].astype(jnp.float32) - out_clean[0].astype(jnp.float32)
                )
            )
        )
        > 1e-3
    )
    np.testing.assert_array_equal(np.asarray(out_mut[7]), np.asarray(out_clean[7]))


def test_ref_forward_smoke_block_size_8() -> None:
    """dflash_draft_block_ref at block_size=8 returns [7*b, top_k] finite candidates."""
    cfg = DFlashMKConfig(
        tp=1,
        n_layers=2,
        hidden=1024,
        q_heads=2,
        kv_heads=1,
        head_dim=128,
        inter_local=512,
        block_size=8,
        conv_taps=2,
        conv_groups=64,
        conv_group_size=16,
        vocab_size=512,
        v_local=500,
        v_pad=512,
        top_k=4,
        page_size=64,
        sliding_window=128,
        max_pages_per_req=4,
        kv_dtype="fp8_e4m3",
        n_req=2,
        rows=16,
        emb_is_partial=False,
        ring_slots=6,
        stream_depth=4,
    ).validate()

    rng = np.random.default_rng(108)
    H = cfg.hidden
    L = cfg.n_layers

    def rand_fp8(shape):
        return jnp.clip(
            jnp.asarray(rng.standard_normal(shape) * 40.0, jnp.float32), -400.0, 400.0
        ).astype(jnp.float8_e4m3fn)

    def rand_s(n):
        return jnp.asarray(0.001 + 0.001 * rng.random((1, n)), jnp.float32)

    w = {
        "attn_conv_w": [rand_fp8((H, cfg.conv_proj_out)) for _ in range(L)],
        "attn_conv_s": [rand_s(cfg.conv_proj_out) for _ in range(L)],
        "attn_conv_base0": [
            jnp.asarray(rng.standard_normal((2, 64, 16)) * 0.2 + 0.5, jnp.bfloat16)
            for _ in range(L)
        ],
        "attn_conv_base1": [
            jnp.asarray(rng.standard_normal((2, 64, 16)) * 0.2 + 0.5, jnp.bfloat16)
            for _ in range(L)
        ],
        "qkv_w": [rand_fp8((H, cfg.qkv_dim)) for _ in range(L)],
        "qkv_s": [rand_s(cfg.qkv_dim) for _ in range(L)],
        "o_w": [rand_fp8((cfg.q_dim, H)) for _ in range(L)],
        "o_s": [rand_s(H) for _ in range(L)],
        "mlp_conv_w": [rand_fp8((H, cfg.conv_proj_out)) for _ in range(L)],
        "mlp_conv_s": [rand_s(cfg.conv_proj_out) for _ in range(L)],
        "mlp_conv_base0": [
            jnp.asarray(rng.standard_normal((2, 64, 16)) * 0.2 + 0.5, jnp.bfloat16)
            for _ in range(L)
        ],
        "mlp_conv_base1": [
            jnp.asarray(rng.standard_normal((2, 64, 16)) * 0.2 + 0.5, jnp.bfloat16)
            for _ in range(L)
        ],
        "gate_up_w": [rand_fp8((H, cfg.gate_up_dim)) for _ in range(L)],
        "gate_up_s": [rand_s(cfg.gate_up_dim) for _ in range(L)],
        "down_w": [rand_fp8((cfg.inter_local, H)) for _ in range(L)],
        "down_s": [rand_s(H) for _ in range(L)],
        "in_norm_w": [jnp.ones((H,), jnp.bfloat16) for _ in range(L)],
        "post_norm_w": [jnp.ones((H,), jnp.bfloat16) for _ in range(L)],
        "q_norm_w": [jnp.ones((128,), jnp.bfloat16) for _ in range(L)],
        "k_norm_w": [jnp.ones((128,), jnp.bfloat16) for _ in range(L)],
        "final_norm_w": jnp.ones((H,), jnp.bfloat16),
        "head_w": rand_fp8((H, cfg.v_pad)),
        "head_s": jnp.where(
            jnp.arange(cfg.v_pad)[None, :] < cfg.v_local, rand_s(cfg.v_pad), 0.0
        ),
    }
    x = {
        "emb": jnp.asarray(rng.standard_normal((16, H)) * 0.25, jnp.bfloat16),
        "cos": jnp.ones((16, 1, 64), jnp.bfloat16),
        "sin": jnp.zeros((16, 1, 64), jnp.bfloat16),
        "kv_lens": jnp.array([40, 72], dtype=jnp.int32),
        "page_indices": jnp.arange(8, dtype=jnp.int32),
    }
    kv = [
        jnp.zeros((10, cfg.page_size, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(L)
    ]
    ids, vals, draft_h = dflash_draft_block_ref(
        w, x, kv, b=2, block_size=8, tp=1, cfg=cfg
    )
    assert ids.shape == (14, cfg.top_k)
    assert vals.shape == (14, cfg.top_k)
    assert draft_h.shape == (14, H)
    assert np.all(np.isfinite(np.asarray(vals, dtype=np.float32)))
    assert int(jnp.max(ids)) < cfg.v_local
    assert float(jnp.max(jnp.abs(vals))) < cfg.final_logit_softcapping


@pytest.mark.parametrize("block_size", [4, 8])
def test_fp8_own_block_kv_overflow_clamps_without_nan(block_size: int) -> None:
    """|K|, |V| > 500 in K2 own-block fp8_e4m3fn cast clamp to +/-448 with 0 NaNs."""
    # Confirm raw unclamped bf16 -> float8_e4m3fn overflows to NaN (> 464).
    assert bool(jnp.isnan(jnp.bfloat16(600.0).astype(jnp.float8_e4m3fn)))

    cfg = DFlashMKConfig(
        tp=1,
        n_layers=1,
        hidden=1024,
        q_heads=2,
        kv_heads=1,
        head_dim=128,
        inter_local=512,
        block_size=block_size,
        conv_taps=2,
        conv_groups=64,
        conv_group_size=16,
        vocab_size=512,
        v_local=500,
        v_pad=512,
        top_k=4,
        page_size=64,
        sliding_window=128,
        max_pages_per_req=4,
        kv_dtype="fp8_e4m3",
        n_req=1,
        rows=8,
        emb_is_partial=False,
        ring_slots=6,
        stream_depth=4,
    ).validate()

    rng = np.random.default_rng(448 + block_size)
    rows = cfg.rows
    hd = cfg.head_dim
    q_in = jnp.asarray(rng.standard_normal((rows, cfg.q_dim)) * 0.5, jnp.float32)
    k_in = jnp.asarray(rng.standard_normal((rows, hd)) * 0.5, jnp.float32)
    # Drive both +600/-700 and in-range V values across rows and channels.
    v_np = rng.standard_normal((rows, hd)).astype(np.float32) * 10.0
    v_np[0, :32] = 600.0
    v_np[1, 32:64] = -700.0
    v_np[block_size - 1, 64:96] = 1000.0
    v_in = jnp.asarray(v_np, jnp.float32)

    angles = rng.uniform(-1.5, 1.5, (rows, hd // 2)).astype(np.float32)
    cos_h = jnp.asarray(np.cos(angles), jnp.bfloat16).astype(jnp.float32)
    sin_h = jnp.asarray(np.sin(angles), jnp.bfloat16).astype(jnp.float32)
    cos_full = jnp.concatenate([cos_h, cos_h], axis=-1)
    sin_signed = jnp.concatenate([-sin_h, sin_h], axis=-1)

    sm = jnp.zeros((DFLASH_SMALL_ROWS, cfg.hidden), jnp.float32)
    sm = sm.at[DFLASH_SMALL["q_norm_w"], :hd].set(jnp.ones((hd,), jnp.float32))
    # Large k_norm gain drives post-norm K well above 500 on selected channels.
    kw_np = np.ones((hd,), dtype=np.float32)
    kw_np[:16] = 750.0
    kw_np[64:80] = -750.0
    sm = sm.at[DFLASH_SMALL["k_norm_w"], :hd].set(jnp.asarray(kw_np, jnp.float32))

    def _run_qk_norm(q_r, k_r, v_r, cos_r, sin_r, sm_r, q_o, k_o, v_o):
        q_o[...] = q_r[...]
        k_o[...] = k_r[...]
        v_o[...] = v_r[...]
        _qk_norm_and_neox_rope(q_o, k_o, v_o, cos_r, sin_r, sm_r, cfg=cfg)

    _, k_out, v_out = pl.pallas_call(
        _run_qk_norm,
        out_shape=(
            jax.ShapeDtypeStruct(q_in.shape, jnp.float32),
            jax.ShapeDtypeStruct(k_in.shape, jnp.float32),
            jax.ShapeDtypeStruct(v_in.shape, jnp.float32),
        ),
        interpret=True,
    )(q_in, k_in, v_in, cos_full, sin_signed, sm)

    k_np = np.asarray(k_out, dtype=np.float32)
    v_out_np = np.asarray(v_out, dtype=np.float32)
    assert np.all(np.isfinite(k_np))
    assert np.all(np.isfinite(v_out_np))
    assert float(np.max(np.abs(k_np))) <= 448.0
    assert float(np.max(np.abs(v_out_np))) <= 448.0

    # Exact parity against clamped bf16 -> fp8_e4m3fn reference.
    k_inv = jax.lax.rsqrt(jnp.mean(k_in * k_in, axis=-1, keepdims=True) + cfg.rms_eps)
    kn_ref = (
        (k_in * k_inv * jnp.asarray(kw_np)[None, :])
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    kr_ref = kn_ref * cos_full + jnp.roll(kn_ref, shift=hd // 2, axis=1) * sin_signed
    assert float(jnp.max(jnp.abs(kr_ref))) > 500.0
    k_ref = (
        jnp.clip(kr_ref, -448.0, 448.0)
        .astype(jnp.bfloat16)
        .astype(jnp.float8_e4m3fn)
        .astype(jnp.float32)
    )
    v_ref = (
        jnp.clip(v_in, -448.0, 448.0)
        .astype(jnp.bfloat16)
        .astype(jnp.float8_e4m3fn)
        .astype(jnp.float32)
    )
    np.testing.assert_array_equal(k_np, np.asarray(k_ref, dtype=np.float32))
    np.testing.assert_array_equal(v_out_np, np.asarray(v_ref, dtype=np.float32))
    np.testing.assert_array_equal(
        v_out_np[0, :32], np.full((32,), 448.0, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        v_out_np[1, 32:64], np.full((32,), -448.0, dtype=np.float32)
    )

    # _ref_swa_attention must also clamp |K|, |V| > 500 identically to manual clip.
    q_3d = q_in.reshape(rows, cfg.q_heads, hd).astype(jnp.bfloat16)
    k_3d = kr_ref[:, None, :].astype(jnp.bfloat16)
    v_3d = v_in[:, None, :].astype(jnp.bfloat16)
    kv_buf = jnp.zeros((6, cfg.page_size, 1, 4, hd), dtype=jnp.float8_e4m3fn)
    kv_lens = jnp.array([block_size], dtype=jnp.int32)
    page_indices = jnp.arange(cfg.max_pages_per_req, dtype=jnp.int32)
    swa_out = _ref_swa_attention(
        q_3d, k_3d, v_3d, kv_buf, kv_lens, page_indices, cfg=cfg
    )
    swa_ref = _ref_swa_attention(
        q_3d,
        jnp.clip(k_3d.astype(jnp.float32), -448.0, 448.0).astype(jnp.bfloat16),
        jnp.clip(v_3d.astype(jnp.float32), -448.0, 448.0).astype(jnp.bfloat16),
        kv_buf,
        kv_lens,
        page_indices,
        cfg=cfg,
    )
    assert np.all(np.isfinite(np.asarray(swa_out, dtype=np.float32)))
    np.testing.assert_array_equal(np.asarray(swa_out), np.asarray(swa_ref))


def test_serving_wrapper_rejects_non_tp8() -> None:
    """DFlashDraftMegakernel fails loudly if constructed outside TP8."""
    with pytest.raises(NotImplementedError):
        DFlashDraftMegakernel(packed_weights=None, tp=4)  # type: ignore[arg-type]
