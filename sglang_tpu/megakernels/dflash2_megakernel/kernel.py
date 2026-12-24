# SPDX-License-Identifier: Apache-2.0
"""Fused single-program Pallas TPU megakernel for Muse Spark Open DFlash2.

Runs the entire speculative decode verify -> commit -> draft -> sample loop inside ONE
``pl.pallas_call`` per step (zero host sync, zero intermediate XLA kernel launches):

  Stage 1 (skipped when ``cfg.seed_only``):
    Target ``lm_head`` (FP8 or lossless BF16) + greedy argmax or exact zero-stall
    per-lane Top-5 -> 1-time Bitonic Top-64 + ``accept_drafts_candidates`` (MurmurHash3
    ``_fmix32`` ``hash_uniforms``, per-request temperature/``top_k``, token-wise or
    block verification, ``(r * p - q)+`` exponential-race bonus draw, and optional
    ``SGLANG_SIMULATE_ACC_LEN`` modes).
  Stage 2 (skipped when ``cfg.seed_only``):
    Context feature projection ``fc`` (``n_caps`` captured target layers streamed directly
    from ``[T, n_caps * H]`` without transpose) + ``hidden_norm`` + 5-layer ``wkv_ctx``
    + ``k_norm`` + absolute-position NeoX RoPE.
  Stage 3:
    Zero-copy vocab-sharded bonus embedding lookup + pre-gathered mask embedding +
    5-layer DFlash2 backbone (4-slot 32 MiB ``w_ring`` zero-exposed-ICI schedule,
    coalesced pre-permuted diagonal-first ``wo``/``wd`` reduce-scatter, per-request 2-tap
    grouped conv, exact SWA FlashAttention over the per-request FP8 KV ring with
    ``(pos - floor) & (WINDOW - 1)`` wraparound, SwiGLU MLP, and in-place KV writeback).
  Stage 4:
    ``final_norm`` + draft FP8 ``lm_head`` + exact zero-stall per-lane Top-3 -> Bitonic
    Top-16 + ``sel_proj`` + 16-way parallel ``CandidateSelector`` + ``walk_lattice_sampled``
    + in-place writeback to per-request ``prefetched_ids`` and ``prefetched_q_logits``.

Also provides ``build_dflash2_extend_kv_write_jax`` to project prompt ``aux_hidden`` into
the same per-request FP8 KV ring during ``extend()``.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.megakernels.dflash2_megakernel.config import (
    KERNEL_VMEM_LIMIT_BYTES,
    LM_TILE_COLS,
    NVFP4_PACK,
    NVFP4_QBLOCK,
    SIMULATE_FIXED,
    SIMULATE_REAL_DRAFT,
    TPU_LANES,
    TPU_SUBLANES,
    WEIGHT_RING_COLS_U32,
    WEIGHT_RING_ROWS_U32,
    WEIGHT_RING_SLOTS,
    WGU_HALF_COLS,
    DFlash2MKConfig,
    sc_layer_row,
)

FP8 = jnp.float8_e4m3fn
_FP8_MIN = float(jnp.finfo(FP8).min)
_FP8_MAX = float(jnp.finfo(FP8).max)
_MESH = pl.DeviceIdType.MESH


def _clamp_fp8(x: jax.Array) -> jax.Array:
    """Saturate finite values into float8_e4m3fn range [-448, +448] before casting.

    float8_e4m3fn has no Inf representation: |x| > 464 rounds to NaN and poisons
    the persistent FP8 KV ring.
    """
    if x.dtype == FP8:
        return x
    return (
        jnp.clip(
            x.astype(jnp.float32),
            jnp.float32(_FP8_MIN),
            jnp.float32(_FP8_MAX),
        )
        .astype(jnp.bfloat16)
        .astype(FP8)
    )


# Must match sglang_tpu.experimental.speculative.spec_ops stream IDs and simulated token.
STREAM_DRAFT = 0
STREAM_ACCEPT = 1
STREAM_BONUS = 2
SIMULATED_TOKEN = 100
_F32_TINY = 1.1754944e-38
_E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _peer_order(me: jax.Array) -> list[jax.Array]:
    """Diagonal-first XOR peer list on a 2x2x1 TP=8 mesh ending with ``me``.

    Must match ``packing.peer_order_host`` bit-for-bit so coalesced ``wo`` and ``wd``
    slabs route each partial output to its intended peer rank.
    """
    is_c1 = jnp.bitwise_and(me, 1) != 0
    m_a0 = jnp.where(is_c1, jnp.int32(2), jnp.int32(4))
    m_b0 = jnp.where(is_c1, jnp.int32(4), jnp.int32(2))
    m_a1 = jnp.where(is_c1, jnp.int32(3), jnp.int32(5))
    m_b1 = jnp.where(is_c1, jnp.int32(5), jnp.int32(3))
    return [
        jnp.bitwise_xor(me, d)
        for d in (jnp.int32(6), jnp.int32(7), m_a0, m_b0, m_a1, m_b1, jnp.int32(1))
    ] + [me]


def _fmix32_u32(x: jax.Array) -> jax.Array:
    """Bit-exact MurmurHash3 finalizer matching ``spec_ops._fmix32``."""
    x = x ^ (x >> jnp.uint32(16))
    x = x * jnp.uint32(0x85EBCA6B)
    x = x ^ (x >> jnp.uint32(13))
    x = x * jnp.uint32(0xC2B2AE35)
    return x ^ (x >> jnp.uint32(16))


def hash_uniforms_u32(
    rng_step_i32: jax.Array, stream: int, idx_u32: jax.Array
) -> jax.Array:
    """Bit-exact match to ``sglang_tpu.experimental.speculative.spec_ops.hash_uniforms``.

    Args:
      rng_step_i32: Scalar int32 step counter shared identically across TP ranks.
      stream: Independent stream ID (``STREAM_DRAFT``, ``STREAM_ACCEPT``, ``STREAM_BONUS``).
      idx_u32: Element flat indices as uint32.

    Returns:
      Uniform float32 draws in ``[0, 1)`` matching ``spec_ops.hash_uniforms``.
    """
    step_u32 = rng_step_i32.astype(jnp.uint32)
    key = _fmix32_u32(
        step_u32 * jnp.uint32(0x9E3779B1)
        + jnp.uint32((stream * 0x7F4A7C15) & 0xFFFFFFFF)
    )
    bits = _fmix32_u32(_fmix32_u32(idx_u32 * jnp.uint32(0x632BE5AB) + key) ^ key)
    return ((bits >> jnp.uint32(8)) & jnp.uint32(0xFFFFFF)).astype(
        jnp.float32
    ) * jnp.float32(1.0 / (1 << 24))


def _pack_bf16x2(x: jax.Array) -> jax.Array:
    """Pack ``[..., 2*N]`` bf16 into ``[..., N]`` uint32 (halves ICI remote-DMA traffic)."""
    xb = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    n = xb.shape[-1] // 2
    b = jax.lax.bitcast_convert_type(xb.astype(jnp.float32), jnp.uint32)
    return (b[..., :n] >> 16) | (b[..., n:] & jnp.uint32(0xFFFF0000))


def _unpack_bf16x2(w: jax.Array) -> jax.Array:
    """Unpack ``[..., N]`` uint32 back to ``[..., 2*N]`` float32."""
    lo = jax.lax.bitcast_convert_type(w << jnp.uint32(16), jnp.float32)
    hi = jax.lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), jnp.float32)
    return jnp.concatenate([lo, hi], axis=-1)


def _scale_logits(x: jax.Array, mult: float, softcap: float) -> jax.Array:
    """Apply strictly monotonic output multiplier and optional tanh softcapping."""
    if mult != 1.0:
        x = x * jnp.float32(mult)
    if softcap > 0.0:
        x = jnp.tanh(x * jnp.float32(1.0 / softcap)) * jnp.float32(softcap)
    return x


def build_dflash2_kernel(
    cfg: DFlash2MKConfig,
    w_keys: tuple[str, ...],
):
    """Build the compiled ``pl.pallas_call`` callable for one ``DFlash2MKConfig``.

    Args:
      cfg: Validated static megakernel configuration (batch size, block width,
        quantization modes, sampling/verification flags, and ``seed_only``).
      w_keys: Ordered tuple of weight buffer names matching ``config.weight_keys_for_config``.

    Returns:
      Callable taking ``(rank_meta, req_meta, target_hid, aux, kv_k, kv_v, prefetched_ids,
      prefetched_q_logits, *w_args)`` and returning ``(out_step, kv_k, kv_v,
      prefetched_ids, prefetched_q_logits)`` with the 4 state tensors aliased in place.
    """
    cfg.validate()

    TP = cfg.tp
    N_LAYERS = cfg.n_layers
    HIDDEN = cfg.hidden
    HL = cfg.hl
    IL = cfg.il
    N_WGU = cfg.n_wgu
    Q_HEADS = cfg.q_heads
    HEAD_DIM = cfg.head_dim
    Q_DIM = cfg.q_dim
    KV_DIM = cfg.kv_dim
    N_CAPS = cfg.n_caps
    WINDOW = cfg.window
    LM_CHUNKS = cfg.lm_chunks
    LM_S_ROWS = cfg.lm_s_rows
    SEL_RANK = cfg.sel_rank
    SEL_TOPK = cfg.sel_topk
    TARGET_CANDIDATES = cfg.target_candidates
    MAX_POS = cfg.max_position
    VOCAB_SIZE = cfg.vocab_size
    RMS_EPS = cfg.rms_eps
    IS_CAUSAL = cfg.is_causal

    BS = cfg.bs
    Q = cfg.q
    GAMMA = cfg.gamma
    N_GROUPS, B_TILE, R_CHUNK = cfg.tile_plan
    R_DRAFT = cfg.r_draft
    REQ_META_ROWS = cfg.req_meta_rows
    B_TILE_PAD8 = ((B_TILE + TPU_SUBLANES - 1) // TPU_SUBLANES) * TPU_SUBLANES

    use_fp4 = cfg.use_fp4
    bf16_tlm = cfg.bf16_tlm
    fp4_dlm = cfg.fp4_dlm
    sampled = cfg.sampled
    block_ver = cfg.block_verification
    sim_mode = cfg.simulate_mode
    seed_only = cfg.seed_only
    external_verify = cfg.external_verify
    trace_on = bool(tpu_envs.SGLANG_TPU_DFLASH2_MK_TRACE.get())

    def _scope(name: str):
        return jax.named_scope(name) if trace_on else contextlib.nullcontext()

    # Compact per-step outputs written by the collective megakernel; a trailing
    # non-collective state-write kernel scatters them into the aliased state pools
    # so XLA never copies the full-capacity HBM pools for collective memory.
    # out_step[gb]:
    #   col 0: n_acc, col 1: bonus, col 2: accept_len, col 3: next_pos,
    #   cols 8..8+Q-1: accept_tokens[0..Q-1] (-1 padded past n_acc).
    step_out_shapes = [
        jax.ShapeDtypeStruct((REQ_META_ROWS, 16), jnp.int32),
        jax.ShapeDtypeStruct((BS, TPU_SUBLANES, TPU_LANES), jnp.int32),
        jax.ShapeDtypeStruct((BS, TPU_SUBLANES, TPU_LANES), jnp.float32),
    ]
    if not seed_only:
        step_out_shapes.extend(
            [
                jax.ShapeDtypeStruct((BS, N_LAYERS, 2, HEAD_DIM, 128), FP8),
                jax.ShapeDtypeStruct((BS, N_LAYERS, 2, 32, HEAD_DIM), FP8),
            ]
        )

    # Declared VMEM/SMEM scratch matching config.scratch_vmem_bytes(cfg).
    ROPE_BATCH = 1 if BS == 1 else min(B_TILE, 16)
    B_PER_AR = 1 if BS == 1 else (R_CHUNK // TPU_SUBLANES)
    WALK_WAVE = 1 if BS == 1 else min(B_TILE, 8)
    R_CHUNK_PAD16 = ((R_CHUNK + 15) // 16) * 16
    scratch: list[tuple[str, Any]] = [
        (
            "w_ring",
            pltpu.VMEM(
                (WEIGHT_RING_SLOTS, WEIGHT_RING_ROWS_U32, WEIGHT_RING_COLS_U32),
                jnp.uint32,
            ),
        ),
        ("w_sems", pltpu.SemaphoreType.DMA((WEIGHT_RING_SLOTS,))),
        ("norms_v", pltpu.VMEM((16, HIDDEN), jnp.bfloat16)),
        ("qk_norms_v", pltpu.VMEM((16, HEAD_DIM), jnp.bfloat16)),
        ("base0_v", pltpu.VMEM((32, HIDDEN), jnp.bfloat16)),
        ("base1_v", pltpu.VMEM((32, HL), jnp.bfloat16)),
        ("expand_v", pltpu.VMEM((32, 128 * cfg.conv_group_size), jnp.uint32)),
        ("lm_s_v", pltpu.VMEM((LM_S_ROWS, LM_TILE_COLS), jnp.float32)),
        ("mask_emb_v", pltpu.VMEM((TPU_SUBLANES, HIDDEN), jnp.bfloat16)),
        (
            "bonus_emb_v",
            pltpu.VMEM(
                (TPU_SUBLANES, HIDDEN) if BS == 1 else (B_PER_AR, TPU_SUBLANES, HIDDEN),
                jnp.bfloat16,
            ),
        ),
        (
            "rope_b_v",
            pltpu.VMEM(
                (16, HEAD_DIM) if BS == 1 else (ROPE_BATCH, 16, HEAD_DIM),
                jnp.float32,
            ),
        ),
        (
            "prev_ids_v",
            pltpu.VMEM(
                (TPU_SUBLANES, TPU_LANES)
                if BS == 1
                else (B_TILE, TPU_SUBLANES, TPU_LANES),
                jnp.int32,
            ),
        ),
        (
            "prev_ql_v",
            pltpu.VMEM(
                (TPU_SUBLANES, TPU_LANES)
                if BS == 1
                else (B_TILE, TPU_SUBLANES, TPU_LANES),
                jnp.float32,
            ),
        ),
        ("kv_k_v", pltpu.VMEM((2, HEAD_DIM // 4, WINDOW), jnp.uint32)),
        ("kv_v_v", pltpu.VMEM((2, WINDOW // 4, HEAD_DIM), jnp.uint32)),
        ("kv_sems", pltpu.SemaphoreType.DMA((4,))),
        ("kv_wsems", pltpu.SemaphoreType.DMA((6,))),
        (
            "sel_pred_v",
            pltpu.VMEM(
                (16, SEL_RANK) if BS == 1 else (B_TILE, 8, SEL_RANK),
                jnp.bfloat16,
            ),
        ),
        (
            "sel_pred_sem" if BS == 1 else "sel_pred_sems",
            pltpu.SemaphoreType.DMA if BS == 1 else pltpu.SemaphoreType.DMA((B_TILE,)),
        ),
        (
            "sel_succ_v",
            pltpu.VMEM(
                (SEL_TOPK, 16, SEL_RANK)
                if BS == 1
                else (2 * WALK_WAVE, SEL_TOPK, 8, SEL_RANK),
                jnp.bfloat16,
            ),
        ),
        (
            "sel_succ_sems",
            pltpu.SemaphoreType.DMA((SEL_TOPK if BS == 1 else (2 * WALK_WAVE),)),
        ),
        ("topk_v", pltpu.VMEM((R_CHUNK + TPU_SUBLANES, TPU_LANES), jnp.float32)),
        ("topk_i", pltpu.VMEM((R_CHUNK + TPU_SUBLANES, TPU_LANES), jnp.int32)),
        ("pad_hid", pltpu.VMEM((2, TP, R_CHUNK, HL // 2), jnp.uint32)),
        ("send_hid", pltpu.VMEM((2, TP, R_CHUNK, HL // 2), jnp.uint32)),
        ("hid_ssems", pltpu.SemaphoreType.DMA((2, 2))),
        ("hid_rsems", pltpu.SemaphoreType.DMA((2, 2))),
        ("hid_ag_rsems", pltpu.SemaphoreType.DMA((2, 2, 3))),
        ("hid_pair_ssems", pltpu.SemaphoreType.DMA((2, 2))),
        ("hid_pair_rsems", pltpu.SemaphoreType.DMA((2, 2))),
        ("pad_d0", pltpu.VMEM((2, TP, R_CHUNK_PAD16, TPU_LANES), jnp.bfloat16)),
        ("send_d0", pltpu.VMEM((2, R_CHUNK_PAD16, TPU_LANES), jnp.bfloat16)),
        ("d0_ssems", pltpu.SemaphoreType.DMA((2,))),
        ("d0_rsems", pltpu.SemaphoreType.DMA((2,))),
        ("d0_ag_rsems", pltpu.SemaphoreType.DMA((2, 3))),
        ("d0_pair_ssems", pltpu.SemaphoreType.DMA((2,))),
        ("d0_pair_rsems", pltpu.SemaphoreType.DMA((2,))),
        ("pad_meta", pltpu.VMEM((2, TP, R_CHUNK, TPU_LANES), jnp.uint32)),
        ("send_meta", pltpu.VMEM((2, R_CHUNK, TPU_LANES), jnp.uint32)),
        ("meta_ssems", pltpu.SemaphoreType.DMA((2,))),
        ("meta_rsems", pltpu.SemaphoreType.DMA((2,))),
        ("meta_pair_ssems", pltpu.SemaphoreType.DMA((2,))),
        ("meta_pair_rsems", pltpu.SemaphoreType.DMA((2,))),
        ("misc_sems", pltpu.SemaphoreType.DMA((16,))),
        ("tmp_i32_v", pltpu.VMEM((TPU_SUBLANES, TPU_LANES), jnp.int32)),
        ("tmp_i32_s", pltpu.SMEM((TPU_SUBLANES, TPU_LANES), jnp.int32)),
        ("step_res_s", pltpu.SMEM((B_TILE_PAD8, 8), jnp.int32)),
    ]
    if not seed_only:
        if not external_verify:
            scratch.append(("thid_v", pltpu.VMEM((R_CHUNK, HIDDEN), jnp.bfloat16)))
        scratch.extend(
            [
                ("aux_v", pltpu.VMEM((2, R_CHUNK, HIDDEN), jnp.bfloat16)),
                ("aux_sems", pltpu.SemaphoreType.DMA((2,))),
            ]
        )
        if BS == 1:
            scratch.append(("rope_w_v", pltpu.VMEM((16, HEAD_DIM), jnp.float32)))
    if BS == 1:
        scratch.append(
            (
                "logits_v",
                pltpu.VMEM((LM_CHUNKS, TPU_SUBLANES, LM_TILE_COLS), jnp.float32),
            )
        )
    else:
        # 2-slot ping-pong semaphores for Stage-1 pref_ids/pref_ql reads & Stage-4 writebacks,
        # plus wave-batched semaphores for RoPE / vocab-sharded embed gathers.
        scratch.append(("pref_sems", pltpu.SemaphoreType.DMA((4,))))
        scratch.append(
            ("batch_sems", pltpu.SemaphoreType.DMA((max(ROPE_BATCH, B_PER_AR),)))
        )
        # TPU7x bf16 VMEM tiles are (16, 128), so dynamic slices must align to 16 rows.
        ao_win = 16 if (16 % Q == 0) else 32
        ao_rows = ((R_CHUNK - 1) // 16) * 16 + ao_win
        kv_in_cols = (2 if seed_only else 4) * HEAD_DIM
        scratch.append(("ao_v", pltpu.VMEM((ao_rows, Q_DIM), jnp.bfloat16)))
        scratch.append(("q_in_v", pltpu.VMEM((ao_rows, Q_DIM), jnp.bfloat16)))
        scratch.append(("kv_in_v", pltpu.VMEM((ao_rows, kv_in_cols), jnp.bfloat16)))
        if not seed_only:
            # Dedicated 2-slot KV writeback staging (32 KiB K + 8 KiB V) so HBM
            # writeback overlaps with next-request prefetch and SWA FlashAttention.
            scratch.append(("kv_wk_v", pltpu.VMEM((2, HEAD_DIM // 4, 128), jnp.uint32)))
            scratch.append(("kv_wv_v", pltpu.VMEM((2, 8, HEAD_DIM), jnp.uint32)))
            # Stage-2 context KV staging (enables rolled middle Stage-3 layers
            # and frees 10 cross-layer SSA tensors; 80-160 KiB).
            scratch.append(
                (
                    "s2_kv_v",
                    pltpu.VMEM((N_LAYERS, R_CHUNK_PAD16, 2 * HEAD_DIM), jnp.bfloat16),
                )
            )
        scratch.append(
            ("h_proj_v", pltpu.VMEM((R_DRAFT + TPU_SUBLANES, SEL_RANK), jnp.float32))
        )
        # Lockstep Stage-4 walk token bridge (VMEM -> SMEM once per draft slot j).
        scratch.append(("walk_tok_v", pltpu.VMEM((TPU_SUBLANES, TPU_LANES), jnp.int32)))
        scratch.append(("walk_tok_s", pltpu.SMEM((TPU_SUBLANES, TPU_LANES), jnp.int32)))
    if use_fp4 or fp4_dlm:
        scratch.append(
            ("s_ring", pltpu.VMEM((WEIGHT_RING_SLOTS, 32, 1024), jnp.bfloat16))
        )
        scratch.append(("s_sems", pltpu.SemaphoreType.DMA((WEIGHT_RING_SLOTS,))))
    if not use_fp4:
        scratch.append(("sc_v", pltpu.VMEM((cfg.sc_rows, HL), jnp.float32)))

    s_names = [n for n, _ in scratch]
    s_specs = [sp for _, sp in scratch]
    n_w = len(w_keys)

    def kernel(
        rank_meta_s,
        req_meta_s,
        thid_hbm,
        aux_hbm,
        kv_k_hbm,
        kv_v_hbm,
        pref_ids_hbm,
        pref_ql_hbm,
        *rest,
    ):
        w = {k: rest[i] for i, k in enumerate(w_keys)}
        outs = rest[n_w : n_w + len(step_out_shapes)]
        S = {n: rest[n_w + len(step_out_shapes) + i] for i, n in enumerate(s_names)}
        if seed_only:
            out_step, new_pref_ids_out, new_pref_ql_out = outs
            new_kv_k_out = new_kv_v_out = None
        else:
            (
                out_step,
                new_pref_ids_out,
                new_pref_ql_out,
                new_kv_k_out,
                new_kv_v_out,
            ) = outs

        # Per-rank SMEM metadata:
        #   [0]: tp_rank, [1]: vocab_start, [2]: num_org_vocab,
        #   [3]: emb_start, [4]: emb_num, [5]: rng_step.
        me = rank_meta_s[0]
        vocab_start = rank_meta_s[1]
        num_org_vocab = rank_meta_s[2]
        emb_start = rank_meta_s[3]
        emb_num = rank_meta_s[4]
        rng_step = rank_meta_s[5]

        peers_all = _peer_order(me)
        peers_remote = peers_all[:-1]

        def _peer_at(p_i: jax.Array) -> jax.Array:
            """Dynamic-index peer lookup matching ``peers_all[0..TP-2]`` in 6 SALU selects."""
            p = peers_all[0]
            for idx in range(1, TP - 1):
                p = jnp.where(p_i == jnp.int32(idx), peers_all[idx], p)
            return p

        # TP=8 2x2x1 chip/core pair topology: ranks 2c and 2c+1 share chip c.
        core = jnp.bitwise_and(me, jnp.int32(1))
        chip = jax.lax.shift_right_logical(me, jnp.int32(1))
        partner = jnp.bitwise_xor(me, jnp.int32(1))
        is_c1 = core != jnp.int32(0)
        d1_far = jnp.where(is_c1, jnp.int32(1), jnp.int32(2))
        d2_far = jnp.where(is_c1, jnp.int32(2), jnp.int32(1))
        far_order = [
            jnp.int32(2) * jnp.bitwise_xor(chip, d) + core
            for d in (jnp.int32(3), d1_far, d2_far)
        ]
        far_relay = [
            jnp.int32(2) * jnp.bitwise_xor(chip, jnp.int32(d)) + core for d in (1, 2, 3)
        ]

        w_ring = S["w_ring"]
        w_sems = S["w_sems"]
        msems = S["misc_sems"]

        iota_8_col = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
        iota_16 = jax.lax.broadcasted_iota(jnp.int32, (16, 1), 0)
        iota_32_col = jax.lax.broadcasted_iota(jnp.int32, (32, 1), 0)
        iota_128_col = jax.lax.broadcasted_iota(jnp.int32, (128, 1), 0)
        # Compact SWA attention rows: 4 rows/head (=32 total) when Q <= 4, else 8 (=64).
        Q_PER_HEAD = 4 if Q <= 4 else 8
        N_ATTN_Q = Q_HEADS * Q_PER_HEAD
        iota_attn_col = jax.lax.broadcasted_iota(jnp.int32, (N_ATTN_Q, 1), 0)
        q_off_attn = iota_attn_col & jnp.int32(Q_PER_HEAD - 1)
        iota_rc = jax.lax.broadcasted_iota(jnp.int32, (R_CHUNK, 1), 0)
        iota_rd = jax.lax.broadcasted_iota(jnp.int32, (R_DRAFT, 1), 0)
        iota_128 = jax.lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        iota_512 = jax.lax.broadcasted_iota(jnp.int32, (1, 512), 1)
        iota_1024 = jax.lax.broadcasted_iota(jnp.int32, (1, 1024), 1)
        not_blk_start_rc = (iota_rc % jnp.int32(Q)) != jnp.int32(0)

        # ---------- Low-level DMA & math helpers ----------
        def _align_down_pow2(x: jax.Array, align: int) -> jax.Array:
            """Align non-negative int32 ``x`` down to ``align`` (power of 2) in 1 SALU op."""
            return pl.multiple_of(jnp.bitwise_and(x, jnp.int32(-align)), align)

        def _entry_barrier():
            bar = pltpu.get_barrier_semaphore()
            for off in range(1, TP):
                pl.semaphore_signal(
                    bar,
                    device_id=(jnp.bitwise_xor(me, jnp.int32(off)),),
                    device_id_type=_MESH,
                )
            pl.semaphore_wait(bar, TP - 1)

        def _start_w(slot: int, src_u32):
            rr, cc = src_u32.shape
            cp = pltpu.make_async_copy(
                src_u32,
                w_ring.at[slot, pl.ds(0, rr), pl.ds(0, cc)],
                w_sems.at[slot],
            )
            cp.start()
            return cp

        def _start_fp4(slot: int, w_src, s_src_bf16):
            cpw = _start_w(slot, w_src.bitcast(jnp.uint32))
            sr, sc = s_src_bf16.shape
            cps = pltpu.make_async_copy(
                s_src_bf16,
                S["s_ring"].at[slot, pl.ds(0, sr), pl.ds(0, sc)],
                S["s_sems"].at[slot],
            )
            cps.start()
            return (cpw, cps)

        def _start_draft_w(slot, w_ref, s_ref=None):
            if use_fp4:
                return _start_fp4(slot, w_ref, s_ref)
            return _start_w(slot, w_ref.bitcast(jnp.uint32))

        def _wait_draft_w(slot, w_ref, s_ref=None):
            w_u32 = w_ref.bitcast(jnp.uint32)
            rr, cc = w_u32.shape
            pltpu.make_async_copy(
                w_u32,
                w_ring.at[slot, pl.ds(0, rr), pl.ds(0, cc)],
                w_sems.at[slot],
            ).wait()
            if use_fp4:
                sr, sc = s_ref.shape
                pltpu.make_async_copy(
                    s_ref,
                    S["s_ring"].at[slot, pl.ds(0, sr), pl.ds(0, sc)],
                    S["s_sems"].at[slot],
                ).wait()

        def _wait_w(handle):
            if isinstance(handle, tuple):
                handle[0].wait()
                handle[1].wait()
            else:
                handle.wait()

        def _sc_row(row_idx: int, ncols: int) -> jax.Array:
            blk = S["sc_v"][pl.ds((row_idx // 8) * 8, 8), pl.ds(0, ncols)]
            return blk[row_idx % 8 : row_idx % 8 + 1, :]

        def _sc_row_dyn(row_dyn, ncols: int) -> jax.Array:
            base = _align_down_pow2(row_dyn, 8)
            blk = S["sc_v"][pl.ds(base, 8), pl.ds(0, ncols)]
            return jnp.sum(
                jnp.where(iota_8_col == (row_dyn & 7), blk, jnp.float32(0.0)),
                axis=0,
                keepdims=True,
            )

        def _lm_sc_dyn(c_dyn) -> jax.Array:
            base = _align_down_pow2(c_dyn, 8)
            blk = S["lm_s_v"][pl.ds(base, 8), :]
            return jnp.sum(
                jnp.where(iota_8_col == (c_dyn & 7), blk, jnp.float32(0.0)),
                axis=0,
                keepdims=True,
            )

        def _dot_fp8(
            x_bf16: jax.Array,
            slot: int,
            K: int,
            N: int,
            sc: jax.Array,
            k_off: int = 0,
        ) -> jax.Array:
            w_f8 = w_ring.at[slot].bitcast(FP8)
            step = 1024 if K >= 1024 else K
            acc = None
            for k0 in range(0, K, step):
                bk = min(step, K - k0)
                wt = w_f8[pl.ds(k_off + k0, bk), pl.ds(0, N)]
                p = jnp.dot(
                    x_bf16[:, k0 : k0 + bk], wt, preferred_element_type=jnp.float32
                )
                acc = p if acc is None else (acc + p)
            return acc * sc

        def _dot_bf16_half(x_bf16: jax.Array, slot: int, K: int, N: int) -> jax.Array:
            w_bf = w_ring.at[slot].bitcast(jnp.bfloat16)
            acc = None
            for k0 in range(0, K, 1024):
                bk = min(1024, K - k0)
                wt = w_bf[pl.ds(k0, bk), pl.ds(0, N)]
                p = jnp.dot(
                    x_bf16[:, k0 : k0 + bk], wt, preferred_element_type=jnp.float32
                )
                acc = p if acc is None else (acc + p)
            return acc

        def _dot_fp4(
            x_bf16: jax.Array,
            slot: int,
            K: int,
            N: int,
            k_word_off: int = 0,
            s_row_off: int = 0,
        ) -> jax.Array:
            tn_step = min(1024, N)
            n_blocks = K // NVFP4_QBLOCK
            bw = NVFP4_QBLOCK // NVFP4_PACK
            cols = []
            for n0 in range(0, N, tn_step):
                tn = min(tn_step, N - n0)
                acc = None
                s_blk = None
                s_blk_base = -1
                for g_i in range(n_blocks):
                    sg = s_row_off + g_i
                    # 16-row bf16 dynamic slice aligns to TPU7x bf16 VMEM tiles
                    # and halves s_ring loads across K=8192 (32 blocks -> 2 loads).
                    bbase = (sg // 16) * 16
                    if bbase != s_blk_base or s_blk is None:
                        s_blk = S["s_ring"][
                            slot, pl.ds(bbase, 16), pl.ds(n0, tn)
                        ].astype(jnp.float32)
                        s_blk_base = bbase
                    s_row = s_blk[sg % 16 : sg % 16 + 1, :]
                    w_f8 = pltpu.bitcast(
                        w_ring[slot, pl.ds(k_word_off + g_i * bw, bw), pl.ds(n0, tn)],
                        jnp.float4_e2m1fn,
                    ).astype(FP8)
                    p = (
                        jnp.dot(
                            x_bf16[:, g_i * NVFP4_QBLOCK : (g_i + 1) * NVFP4_QBLOCK],
                            w_f8,
                            preferred_element_type=jnp.float32,
                        )
                        * s_row
                    )
                    acc = p if acc is None else (acc + p)
                cols.append(acc)
            return cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=1)

        def _dot_draft(
            x_bf16: jax.Array,
            slot: int,
            K: int,
            N: int,
            sc_row_idx: int,
            k_off: int = 0,
            s_row_off: int = 0,
        ) -> jax.Array:
            if use_fp4:
                return _dot_fp4(x_bf16, slot, K, N, k_off // NVFP4_PACK, s_row_off)
            return _dot_fp8(x_bf16, slot, K, N, _sc_row(sc_row_idx, N), k_off)

        def _dot_fp8_ref(
            x_ref,
            slot: int,
            K: int,
            N: int,
            sc: jax.Array,
            k_off: int | jax.Array = 0,
            x_col_off: int = 0,
            n_rows: int | None = None,
            roll_k: bool = False,
        ) -> jax.Array:
            w_f8 = w_ring.at[slot].bitcast(FP8)
            step = 1024 if K >= 1024 else K
            dyn_k = not isinstance(k_off, int)
            if roll_k and not dyn_k and step == 1024 and K % 1024 == 0:
                n_r = n_rows if n_rows is not None else x_ref.shape[0]
                acc0 = jnp.zeros((n_r, N), jnp.float32)

                def _k_step(ki, acc_c):
                    k0 = pl.multiple_of(ki * jnp.int32(1024), 128)
                    xt = x_ref[:, pl.ds(x_col_off + k0, 1024)]
                    if n_rows is not None and xt.shape[0] != n_rows:
                        xt = xt[:n_rows, :]
                    wt = w_f8[pl.ds(k_off + k0, 1024), pl.ds(0, N)]
                    return acc_c + jnp.dot(xt, wt, preferred_element_type=jnp.float32)

                return jax.lax.fori_loop(0, K // 1024, _k_step, acc0) * sc
            acc = None
            for k0 in range(0, K, step):
                bk = min(step, K - k0)
                xt = x_ref[:, pl.ds(x_col_off + k0, bk)]
                if n_rows is not None and xt.shape[0] != n_rows:
                    xt = xt[:n_rows, :]
                w_k0 = (
                    pl.multiple_of(k_off + jnp.int32(k0), 32) if dyn_k else (k_off + k0)
                )
                wt = w_f8[pl.ds(w_k0, bk), pl.ds(0, N)]
                p = jnp.dot(xt, wt, preferred_element_type=jnp.float32)
                acc = p if acc is None else (acc + p)
            return acc * sc

        def _dot_bf16_half_ref(
            x_ref,
            slot: int,
            K: int,
            N: int,
            x_col_off: int = 0,
            n_rows: int | None = None,
        ) -> jax.Array:
            w_bf = w_ring.at[slot].bitcast(jnp.bfloat16)
            acc = None
            for k0 in range(0, K, 1024):
                bk = min(1024, K - k0)
                xt = x_ref[:, pl.ds(x_col_off + k0, bk)]
                if n_rows is not None and xt.shape[0] != n_rows:
                    xt = xt[:n_rows, :]
                wt = w_bf[pl.ds(k0, bk), pl.ds(0, N)]
                p = jnp.dot(xt, wt, preferred_element_type=jnp.float32)
                acc = p if acc is None else (acc + p)
            return acc

        def _dot_fp4_ref(
            x_ref,
            slot: int,
            K: int,
            N: int,
            k_word_off: int | jax.Array = 0,
            s_row_off: int | jax.Array = 0,
            x_col_off: int = 0,
            n_rows: int | None = None,
        ) -> jax.Array:
            tn_step = min(1024, N)
            n_blocks = K // NVFP4_QBLOCK
            bw = NVFP4_QBLOCK // NVFP4_PACK
            dyn_off = not isinstance(k_word_off, int)
            cols = []
            for n0 in range(0, N, tn_step):
                tn = min(tn_step, N - n0)
                acc = None
                s_blk = None
                s_blk_base = -1
                if dyn_off and (
                    n_blocks == 16 or (n_blocks < 16 and 16 % n_blocks == 0)
                ):
                    # Dynamic rolled wo (n_blocks=4, s_row_off=j*4) and wd
                    # (n_blocks=16, s_row_off=j*16) never cross a 16-row s_ring tile.
                    s_bbase = _align_down_pow2(s_row_off, 16)
                    s_blk = S["s_ring"][slot, pl.ds(s_bbase, 16), pl.ds(n0, tn)].astype(
                        jnp.float32
                    )
                    s_rel = s_row_off & jnp.int32(15)
                for g_i in range(n_blocks):
                    if dyn_off:
                        if n_blocks == 16:
                            s_row = s_blk[g_i : g_i + 1, :]
                        elif n_blocks < 16 and 16 % n_blocks == 0:
                            s_row = jnp.sum(
                                jnp.where(
                                    iota_16 == (s_rel + jnp.int32(g_i)),
                                    s_blk,
                                    jnp.float32(0.0),
                                ),
                                axis=0,
                                keepdims=True,
                            )
                        else:
                            sg_d = s_row_off + jnp.int32(g_i)
                            sb_d = S["s_ring"][
                                slot,
                                pl.ds(_align_down_pow2(sg_d, 16), 16),
                                pl.ds(n0, tn),
                            ].astype(jnp.float32)
                            s_row = jnp.sum(
                                jnp.where(
                                    iota_16 == (sg_d & jnp.int32(15)),
                                    sb_d,
                                    jnp.float32(0.0),
                                ),
                                axis=0,
                                keepdims=True,
                            )
                        kw_i = pl.multiple_of(k_word_off + jnp.int32(g_i * bw), 32)
                    else:
                        sg = s_row_off + g_i
                        bbase = (sg // 16) * 16
                        if bbase != s_blk_base or s_blk is None:
                            s_blk = S["s_ring"][
                                slot, pl.ds(bbase, 16), pl.ds(n0, tn)
                            ].astype(jnp.float32)
                            s_blk_base = bbase
                        s_row = s_blk[sg % 16 : sg % 16 + 1, :]
                        kw_i = k_word_off + g_i * bw
                    w_f8 = pltpu.bitcast(
                        w_ring[slot, pl.ds(kw_i, bw), pl.ds(n0, tn)],
                        jnp.float4_e2m1fn,
                    ).astype(FP8)
                    xt = x_ref[:, pl.ds(x_col_off + g_i * NVFP4_QBLOCK, NVFP4_QBLOCK)]
                    if n_rows is not None and xt.shape[0] != n_rows:
                        xt = xt[:n_rows, :]
                    p = jnp.dot(xt, w_f8, preferred_element_type=jnp.float32) * s_row
                    acc = p if acc is None else (acc + p)
                cols.append(acc)
            return cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=1)

        def _dot_draft_ref(
            x_ref,
            slot,
            K: int,
            N: int,
            sc_row_idx: int | jax.Array,
            k_off: int | jax.Array = 0,
            s_row_off: int | jax.Array = 0,
            x_col_off: int = 0,
            n_rows: int | None = None,
        ) -> jax.Array:
            if use_fp4:
                k_word_off = (
                    k_off // NVFP4_PACK
                    if isinstance(k_off, int)
                    else jax.lax.shift_right_logical(k_off, jnp.int32(3))
                )
                return _dot_fp4_ref(
                    x_ref,
                    slot,
                    K,
                    N,
                    k_word_off,
                    s_row_off,
                    x_col_off=x_col_off,
                    n_rows=n_rows,
                )
            sc = (
                _sc_row(sc_row_idx, N)
                if isinstance(sc_row_idx, int)
                else _sc_row_dyn(sc_row_idx, N)
            )
            return _dot_fp8_ref(
                x_ref,
                slot,
                K,
                N,
                sc,
                k_off,
                x_col_off=x_col_off,
                n_rows=n_rows,
            )

        def _select_row_16(
            tile16: jax.Array,
            row_idx: int | jax.Array,
            row_mask: jax.Array | None = None,
        ) -> jax.Array:
            """Return ``[1, D]`` float32 row ``row_idx`` from a 16-row tile."""
            if isinstance(row_idx, int):
                row = tile16[row_idx : row_idx + 1, :]
                return row if row.dtype == jnp.float32 else row.astype(jnp.float32)
            t32 = tile16 if tile16.dtype == jnp.float32 else tile16.astype(jnp.float32)
            mask = (iota_16 == row_idx) if row_mask is None else row_mask
            return jnp.sum(
                jnp.where(mask, t32, jnp.float32(0.0)), axis=0, keepdims=True
            )

        def _rms(x: jax.Array, w_norm: jax.Array) -> jax.Array:
            xf = x.astype(jnp.float32)
            sq = jnp.mean(xf * xf, axis=-1, keepdims=True)
            inv = jax.lax.rsqrt(sq + jnp.float32(RMS_EPS))
            return (xf * inv * w_norm.astype(jnp.float32)).astype(jnp.bfloat16)

        def _rms_from_pad_hid(
            ag_slot: int,
            dst_aux: int,
            norm_row: int | jax.Array,
            row_start: int = 0,
            row_end: int | None = None,
        ) -> None:
            """Bit-exact low-spill RMSNorm from packed ``pad_hid[ag_slot]`` -> ``aux_v[dst_aux]``.

            Rolled across ``TP`` ranks via ``fori_loop`` to keep static IMEM footprint
            below TPU7x's overlay ceiling while preserving strict left-to-right
            ``r = 0..TP-1`` FP32 accumulation order and ``<= 34`` live VREGs.
            """
            r_end = R_CHUNK if row_end is None else row_end
            full_rows = row_start == 0 and r_end == R_CHUNK
            n_u32_tiles = (HL // 2) // TPU_LANES
            norm_mask = None if isinstance(norm_row, int) else (iota_16 == norm_row)
            inv_parts = []
            for r0 in range(row_start, r_end, 32):
                step = min(32, r_end - r0)

                def _acc_rank(r, acc_128, _r0=r0, _step=step):
                    w_u32 = S["pad_hid"][ag_slot, r, pl.ds(_r0, _step), :]
                    for t in range(n_u32_tiles):
                        wt = w_u32[:, t * TPU_LANES : (t + 1) * TPU_LANES]
                        lt = jax.lax.bitcast_convert_type(
                            wt << jnp.uint32(16), jnp.float32
                        )
                        acc_128 = acc_128 + lt * lt
                    for t in range(n_u32_tiles):
                        wt = w_u32[:, t * TPU_LANES : (t + 1) * TPU_LANES]
                        ht = jax.lax.bitcast_convert_type(
                            wt & jnp.uint32(0xFFFF0000), jnp.float32
                        )
                        acc_128 = acc_128 + ht * ht
                    return acc_128

                acc_128 = jax.lax.fori_loop(
                    0, TP, _acc_rank, jnp.zeros((step, TPU_LANES), jnp.float32)
                )
                sq_r0 = jnp.sum(acc_128, axis=-1, keepdims=True) * jnp.float32(
                    1.0 / HIDDEN
                )
                inv_parts.append(jax.lax.rsqrt(sq_r0 + jnp.float32(RMS_EPS)))
            inv = (
                inv_parts[0]
                if len(inv_parts) == 1
                else jnp.concatenate(inv_parts, axis=0)
            )
            half_hl = HL // 2
            row_slice = (
                slice(None) if full_rows else pl.ds(row_start, r_end - row_start)
            )

            def _norm_rank(r, _):
                r_base = r * jnp.int32(HL)
                for t in range(n_u32_tiles):
                    c0 = t * TPU_LANES
                    w_u32 = S["pad_hid"][ag_slot, r, row_slice, pl.ds(c0, TPU_LANES)]
                    lo = jax.lax.bitcast_convert_type(
                        w_u32 << jnp.uint32(16), jnp.float32
                    )
                    c_lo = pl.multiple_of(r_base + jnp.int32(c0), TPU_LANES)
                    w_lo = _select_row_16(
                        S["norms_v"][:, pl.ds(c_lo, TPU_LANES)], norm_row, norm_mask
                    )
                    S["aux_v"][dst_aux, row_slice, pl.ds(c_lo, TPU_LANES)] = (
                        lo * inv * w_lo
                    ).astype(jnp.bfloat16)
                    hi = jax.lax.bitcast_convert_type(
                        w_u32 & jnp.uint32(0xFFFF0000), jnp.float32
                    )
                    c_hi = pl.multiple_of(r_base + jnp.int32(half_hl + c0), TPU_LANES)
                    w_hi = _select_row_16(
                        S["norms_v"][:, pl.ds(c_hi, TPU_LANES)], norm_row, norm_mask
                    )
                    S["aux_v"][dst_aux, row_slice, pl.ds(c_hi, TPU_LANES)] = (
                        hi * inv * w_hi
                    ).astype(jnp.bfloat16)
                return None

            jax.lax.fori_loop(0, TP, _norm_rank, None)

        def _rms_from_aux(src_aux: int, dst_aux: int, norm_row: int) -> None:
            """Bit-exact low-spill RMSNorm from ``aux_v[src_aux]`` -> ``aux_v[dst_aux]`` (in-place safe)."""
            acc_128 = jnp.zeros((R_CHUNK, TPU_LANES), jnp.float32)
            for c0 in range(0, HIDDEN, 256):
                xf = S["aux_v"][src_aux, :, pl.ds(c0, 256)].astype(jnp.float32)
                t0 = xf[:, :TPU_LANES]
                t1 = xf[:, TPU_LANES:]
                acc_128 = (acc_128 + t0 * t0) + t1 * t1
            sq = jnp.sum(acc_128, axis=-1, keepdims=True) * jnp.float32(1.0 / HIDDEN)
            inv = jax.lax.rsqrt(sq + jnp.float32(RMS_EPS))
            for c0 in range(0, HIDDEN, 256):
                xf = S["aux_v"][src_aux, :, pl.ds(c0, 256)].astype(jnp.float32)
                wn = S["norms_v"][:, pl.ds(c0, 256)][norm_row : norm_row + 1, :].astype(
                    jnp.float32
                )
                S["aux_v"][dst_aux, :, pl.ds(c0, 256)] = (xf * inv * wn).astype(
                    jnp.bfloat16
                )

        def _grouped_conv_2tap(
            x, d_t0, d_t1, b_t0, b_t1, not_blk_mask: jax.Array | None = None
        ) -> jax.Array:
            xf = x.astype(jnp.float32)
            xs = jnp.concatenate(
                [jnp.zeros((1, xf.shape[1]), xf.dtype), xf[:-1]], axis=0
            )
            if BS > 1:
                # Prevent request b-1's last token from bleeding into request b's first token.
                mask = not_blk_start_rc if not_blk_mask is None else not_blk_mask
                xs = jnp.where(mask, xs, jnp.float32(0.0))
            return (
                (b_t0.astype(jnp.float32) + d_t0) * xf
                + (b_t1.astype(jnp.float32) + d_t1) * xs
            ).astype(jnp.bfloat16)

        def _extract_rows_from_16(tile16: jax.Array, off, n_valid: int) -> jax.Array:
            rows = []
            for r in range(8):
                if r < n_valid:
                    row = jnp.sum(
                        jnp.where(iota_16 == (off + r), tile16, jnp.zeros_like(tile16)),
                        axis=0,
                        keepdims=True,
                    )
                else:
                    row = jnp.zeros((1, tile16.shape[1]), tile16.dtype)
                rows.append(row)
            return jnp.concatenate(rows, axis=0)

        def _extract_from_win(win: jax.Array, off) -> jax.Array:
            """Extract ``[8, D]`` bf16 rows at offset ``off`` from an ``ao_win``-row VMEM window."""
            if Q == 8:
                return jnp.where(off == 0, win[0:8, :], win[8:16, :])
            if Q == 4:
                half = jnp.where(off < 8, win[0:8, :], win[8:16, :])
                rows4 = jnp.where((off & 4) != 0, half[4:8, :], half[0:4, :])
                return jnp.concatenate(
                    [rows4, jnp.zeros((4, win.shape[1]), win.dtype)], axis=0
                )
            w_rows = win.shape[0]
            iota_w = jax.lax.broadcasted_iota(jnp.int32, (w_rows, 1), 0)
            rows = []
            for r in range(8):
                if r < Q:
                    row = jnp.sum(
                        jnp.where(
                            iota_w == (off + r),
                            win.astype(jnp.float32),
                            jnp.float32(0.0),
                        ),
                        axis=0,
                        keepdims=True,
                    ).astype(win.dtype)
                else:
                    row = jnp.zeros((1, win.shape[1]), win.dtype)
                rows.append(row)
            return jnp.concatenate(rows, axis=0)

        def _apply_rope_1h(x_bf16: jax.Array, cs: jax.Array) -> jax.Array:
            x32 = x_bf16.astype(jnp.float32)
            cos, sin = cs[:, :64], cs[:, 64:]
            a, b = x32[:, :64], x32[:, 64:]
            return jnp.concatenate(
                [a * cos - b * sin, b * cos + a * sin], axis=-1
            ).astype(jnp.bfloat16)

        # ---------- Collectives (diagonal-first XOR / copy-only pair-route DMA) ----------
        def _ag_meta(slot: int, tile_u32: jax.Array, n_rows: int):
            S["pad_meta"][slot, me, pl.ds(0, n_rows)] = tile_u32
            if BS == 1:
                S["send_meta"][slot, pl.ds(0, n_rows)] = tile_u32
                cps = [
                    pltpu.make_async_remote_copy(
                        src_ref=S["send_meta"].at[slot, pl.ds(0, n_rows)],
                        dst_ref=S["pad_meta"].at[slot, me, pl.ds(0, n_rows)],
                        send_sem=S["meta_ssems"].at[slot],
                        recv_sem=S["meta_rsems"].at[slot],
                        device_id=(p,),
                        device_id_type=_MESH,
                    )
                    for p in peers_remote
                ]
                for cp in cps:
                    cp.start()
                for cp in cps:
                    cp.wait_recv()
                return cps
            # Copy-only pair route: 3 cross-chip same-core sends + 4 D2D partner relays.
            own_pair_cp = pltpu.make_async_remote_copy(
                src_ref=S["pad_meta"].at[slot, me, pl.ds(0, n_rows)],
                dst_ref=S["pad_meta"].at[slot, me, pl.ds(0, n_rows)],
                send_sem=S["meta_pair_ssems"].at[slot],
                recv_sem=S["meta_pair_rsems"].at[slot],
                device_id=(partner,),
                device_id_type=_MESH,
            )
            own_pair_cp.start()
            cross_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_meta"].at[slot, me, pl.ds(0, n_rows)],
                    dst_ref=S["pad_meta"].at[slot, me, pl.ds(0, n_rows)],
                    send_sem=S["meta_ssems"].at[slot],
                    recv_sem=S["meta_rsems"].at[slot],
                    device_id=(rk,),
                    device_id_type=_MESH,
                )
                for rk in far_order
            ]
            for cp in cross_cps:
                cp.start()
            for cp in cross_cps:
                cp.wait_recv()
            far_pair_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_meta"].at[slot, rk, pl.ds(0, n_rows)],
                    dst_ref=S["pad_meta"].at[slot, rk, pl.ds(0, n_rows)],
                    send_sem=S["meta_pair_ssems"].at[slot],
                    recv_sem=S["meta_pair_rsems"].at[slot],
                    device_id=(partner,),
                    device_id_type=_MESH,
                )
                for rk in far_relay
            ]
            for cp in far_pair_cps:
                cp.start()
            own_pair_cp.wait_recv()
            for cp in far_pair_cps:
                cp.wait_recv()
            return [*cross_cps, own_pair_cp, *far_pair_cps]

        def _ag_meta_pair(tile0_u32: jax.Array, tile1_u32: jax.Array, n_rows: int):
            """All-gather slots 0 and 1 of ``pad_meta`` concurrently."""
            S["pad_meta"][0, me, pl.ds(0, n_rows)] = tile0_u32
            S["pad_meta"][1, me, pl.ds(0, n_rows)] = tile1_u32
            if BS == 1:
                S["send_meta"][0, pl.ds(0, n_rows)] = tile0_u32
                S["send_meta"][1, pl.ds(0, n_rows)] = tile1_u32
                cps0 = [
                    pltpu.make_async_remote_copy(
                        src_ref=S["send_meta"].at[0, pl.ds(0, n_rows)],
                        dst_ref=S["pad_meta"].at[0, me, pl.ds(0, n_rows)],
                        send_sem=S["meta_ssems"].at[0],
                        recv_sem=S["meta_rsems"].at[0],
                        device_id=(p,),
                        device_id_type=_MESH,
                    )
                    for p in peers_remote
                ]
                cps1 = [
                    pltpu.make_async_remote_copy(
                        src_ref=S["send_meta"].at[1, pl.ds(0, n_rows)],
                        dst_ref=S["pad_meta"].at[1, me, pl.ds(0, n_rows)],
                        send_sem=S["meta_ssems"].at[1],
                        recv_sem=S["meta_rsems"].at[1],
                        device_id=(p,),
                        device_id_type=_MESH,
                    )
                    for p in peers_remote
                ]
                for cp in cps0:
                    cp.start()
                for cp in cps1:
                    cp.start()
                for cp in cps0:
                    cp.wait_recv()
                for cp in cps1:
                    cp.wait_recv()
                return [*cps0, *cps1]
            # Concurrent copy-only pair route across slots 0 & 1: launch all
            # cross-chip and own-partner sends before waiting, and start slot 0's
            # D2D relay as soon as slot 0's cross-chip receives finish.
            own0 = pltpu.make_async_remote_copy(
                src_ref=S["pad_meta"].at[0, me, pl.ds(0, n_rows)],
                dst_ref=S["pad_meta"].at[0, me, pl.ds(0, n_rows)],
                send_sem=S["meta_pair_ssems"].at[0],
                recv_sem=S["meta_pair_rsems"].at[0],
                device_id=(partner,),
                device_id_type=_MESH,
            )
            own1 = pltpu.make_async_remote_copy(
                src_ref=S["pad_meta"].at[1, me, pl.ds(0, n_rows)],
                dst_ref=S["pad_meta"].at[1, me, pl.ds(0, n_rows)],
                send_sem=S["meta_pair_ssems"].at[1],
                recv_sem=S["meta_pair_rsems"].at[1],
                device_id=(partner,),
                device_id_type=_MESH,
            )
            own0.start()
            own1.start()
            cross0 = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_meta"].at[0, me, pl.ds(0, n_rows)],
                    dst_ref=S["pad_meta"].at[0, me, pl.ds(0, n_rows)],
                    send_sem=S["meta_ssems"].at[0],
                    recv_sem=S["meta_rsems"].at[0],
                    device_id=(rk,),
                    device_id_type=_MESH,
                )
                for rk in far_order
            ]
            cross1 = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_meta"].at[1, me, pl.ds(0, n_rows)],
                    dst_ref=S["pad_meta"].at[1, me, pl.ds(0, n_rows)],
                    send_sem=S["meta_ssems"].at[1],
                    recv_sem=S["meta_rsems"].at[1],
                    device_id=(rk,),
                    device_id_type=_MESH,
                )
                for rk in far_order
            ]
            for cp in cross0:
                cp.start()
            for cp in cross1:
                cp.start()
            for cp in cross0:
                cp.wait_recv()
            far0 = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_meta"].at[0, rk, pl.ds(0, n_rows)],
                    dst_ref=S["pad_meta"].at[0, rk, pl.ds(0, n_rows)],
                    send_sem=S["meta_pair_ssems"].at[0],
                    recv_sem=S["meta_pair_rsems"].at[0],
                    device_id=(partner,),
                    device_id_type=_MESH,
                )
                for rk in far_relay
            ]
            for cp in far0:
                cp.start()
            for cp in cross1:
                cp.wait_recv()
            far1 = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_meta"].at[1, rk, pl.ds(0, n_rows)],
                    dst_ref=S["pad_meta"].at[1, rk, pl.ds(0, n_rows)],
                    send_sem=S["meta_pair_ssems"].at[1],
                    recv_sem=S["meta_pair_rsems"].at[1],
                    device_id=(partner,),
                    device_id_type=_MESH,
                )
                for rk in far_relay
            ]
            for cp in far1:
                cp.start()
            own0.wait_recv()
            for cp in far0:
                cp.wait_recv()
            own1.wait_recv()
            for cp in far1:
                cp.wait_recv()
            return [*cross0, own0, *far0, *cross1, own1, *far1]

        def _pad16_d0(d0_bf16: jax.Array) -> jax.Array:
            if R_CHUNK_PAD16 == R_CHUNK:
                return d0_bf16
            return jnp.concatenate(
                [
                    d0_bf16,
                    jnp.zeros((R_CHUNK_PAD16 - R_CHUNK, TPU_LANES), jnp.bfloat16),
                ],
                axis=0,
            )

        def _ag_d0(slot: int, d0_f32: jax.Array):
            # Transfer d0 in bf16 via uint32 bitcast ((R_CHUNK_PAD16 // 2, 128) u32):
            # every consumer casts d0 to bf16 before expand, cutting ICI bytes in half
            # with 100% bit-exact results.
            d0_pad = _pad16_d0(d0_f32.astype(jnp.bfloat16))
            S["pad_d0"][slot, me] = d0_pad
            if BS == 1:
                S["send_d0"][slot] = d0_pad
                cps = [
                    pltpu.make_async_remote_copy(
                        src_ref=S["send_d0"].at[slot].bitcast(jnp.uint32),
                        dst_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                        send_sem=S["d0_ssems"].at[slot],
                        recv_sem=S["d0_rsems"].at[slot],
                        device_id=(p,),
                        device_id_type=_MESH,
                    )
                    for p in peers_remote
                ]
                for cp in cps:
                    cp.start()
                for cp in cps:
                    cp.wait_recv()
                return cps
            # Copy-only pair route: 3 cross-chip same-core sends + 4 D2D partner relays
            # (cuts cross-chip ICI traffic in half, 100% bit-exact).
            own_pair_cp = pltpu.make_async_remote_copy(
                src_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                dst_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                send_sem=S["d0_pair_ssems"].at[slot],
                recv_sem=S["d0_pair_rsems"].at[slot],
                device_id=(partner,),
                device_id_type=_MESH,
            )
            own_pair_cp.start()
            cross_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                    dst_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                    send_sem=S["d0_ssems"].at[slot],
                    recv_sem=S["d0_rsems"].at[slot],
                    device_id=(rk,),
                    device_id_type=_MESH,
                )
                for rk in far_order
            ]
            for cp in cross_cps:
                cp.start()
            for cp in cross_cps:
                cp.wait_recv()
            far_pair_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_d0"].at[slot, rk].bitcast(jnp.uint32),
                    dst_ref=S["pad_d0"].at[slot, rk].bitcast(jnp.uint32),
                    send_sem=S["d0_pair_ssems"].at[slot],
                    recv_sem=S["d0_pair_rsems"].at[slot],
                    device_id=(partner,),
                    device_id_type=_MESH,
                )
                for rk in far_relay
            ]
            for cp in far_pair_cps:
                cp.start()
            own_pair_cp.wait_recv()
            for cp in far_pair_cps:
                cp.wait_recv()
            return [*cross_cps, own_pair_cp, *far_pair_cps]

        def _ag_d0_and_conv(
            slot: int,
            d0_f32: jax.Array,
            b0_row: int | jax.Array,
            overlap_fn=None,
        ):
            """Half-size bf16 ``_ag_d0`` with per-source early D2D relay + zero-spill grouped conv -> ``aux_v[1]``."""
            d0_bf = d0_f32.astype(jnp.bfloat16)
            S["pad_d0"][slot, me] = _pad16_d0(d0_bf)
            own_pair_cp = pltpu.make_async_remote_copy(
                src_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                dst_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                send_sem=S["d0_pair_ssems"].at[slot],
                recv_sem=S["d0_pair_rsems"].at[slot],
                device_id=(partner,),
                device_id_type=_MESH,
            )
            own_pair_cp.start()
            # Per-source recv semaphores match by index k across all same-core
            # ranks (XOR is self-inverse and far_order depends only on core),
            # letting 1-hop arrivals relay immediately while 2-hop diagonal flies.
            cross_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                    dst_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                    send_sem=S["d0_ssems"].at[slot],
                    recv_sem=S["d0_ag_rsems"].at[slot, k],
                    device_id=(rk,),
                    device_id_type=_MESH,
                )
                for k, rk in enumerate(far_order)
            ]
            for cp in cross_cps:
                cp.start()

            dyn_b0 = not isinstance(b0_row, int)
            b0_blk = 0 if dyn_b0 else (b0_row // 16) * 16
            b0_off = b0_row if dyn_b0 else (b0_row - b0_blk)
            b0_m0 = (iota_16 == b0_off) if dyn_b0 else None
            b0_m1 = (iota_16 == (b0_off + jnp.int32(1))) if dyn_b0 else None
            exp_f8_ref = S["expand_v"].bitcast(FP8)

            # Statically unrolled 256-col tiles and rank loops fit in <=48 VREGs
            # at all R_CHUNK (zero spills) while preserving full LLO VLOAD/MXU/VALU
            # pipelining across ranks (~30 us faster than nested fori_loop).
            def _conv_rank(r_dyn, d0_override: jax.Array | None = None):
                d0_r = (
                    d0_override
                    if d0_override is not None
                    else S["pad_d0"][slot, r_dyn][:R_CHUNK, :]
                )
                r_col_base = r_dyn * jnp.int32(HL)
                for c0 in range(0, HL, 256):
                    col_off = pl.multiple_of(r_col_base + jnp.int32(c0), 128)
                    xf = S["aux_v"][0, :, pl.ds(col_off, 256)].astype(jnp.float32)
                    bt = S["base0_v"][pl.ds(b0_blk, 16), pl.ds(col_off, 256)]
                    bt_src = bt.astype(jnp.float32) if dyn_b0 else bt
                    b_t0 = _select_row_16(bt_src, b0_off, b0_m0)
                    e_t0 = jnp.dot(
                        d0_r,
                        exp_f8_ref[:, pl.ds(c0, 256)],
                        preferred_element_type=jnp.float32,
                    )
                    term0 = (b_t0 + e_t0) * xf
                    xs = jnp.concatenate(
                        [jnp.zeros((1, 256), jnp.float32), xf[:-1]], axis=0
                    )
                    xs = jnp.where(not_blk_start_rc, xs, jnp.float32(0.0))
                    b_t1 = _select_row_16(bt_src, b0_off + 1, b0_m1)
                    e_t1 = jnp.dot(
                        d0_r,
                        exp_f8_ref[:, pl.ds(HL + c0, 256)],
                        preferred_element_type=jnp.float32,
                    )
                    S["aux_v"][1, :, pl.ds(col_off, 256)] = (
                        term0 + (b_t1 + e_t1) * xs
                    ).astype(jnp.bfloat16)

            # Overlap rank me's conv (1/8) and optional MXU work (e.g. e1_a
            # hoist into idle send_hid[ag_slot]) with the 3 cross-chip sends.
            _conv_rank(me, d0_bf)
            if overlap_fn is not None:
                overlap_fn()

            # Wait and launch partner D2D relay in arrival order: 1-hop (k=1, 2)
            # immediately overlap their D2D relay with the 2-hop diagonal (k=0).
            far_pair_cps = []
            for k in (1, 2, 0):
                cross_cps[k].wait_recv()
                cp_rel = pltpu.make_async_remote_copy(
                    src_ref=S["pad_d0"].at[slot, far_order[k]].bitcast(jnp.uint32),
                    dst_ref=S["pad_d0"].at[slot, far_order[k]].bitcast(jnp.uint32),
                    send_sem=S["d0_pair_ssems"].at[slot],
                    recv_sem=S["d0_pair_rsems"].at[slot],
                    device_id=(partner,),
                    device_id_type=_MESH,
                )
                cp_rel.start()
                far_pair_cps.append(cp_rel)

            # Overlap the 3 arrived same-core chips (3/8) with the partner D2D relays.
            for d in (1, 2, 3):
                _conv_rank(jnp.int32(2) * jnp.bitwise_xor(chip, jnp.int32(d)) + core)
            own_pair_cp.wait_recv()
            for cp in far_pair_cps:
                cp.wait_recv()

            # Compute the 4 partner-core ranks (d=0 is partner, d=1..3 are far partner cores).
            partner_core = jnp.int32(1) - core
            for d in (0, 1, 2, 3):
                _conv_rank(
                    jnp.int32(2) * jnp.bitwise_xor(chip, jnp.int32(d)) + partner_core
                )
            return [*cross_cps, own_pair_cp, *far_pair_cps]

        def _hid_row_ref(ref, r0: int, rn: int):
            if r0 == 0 and rn == R_CHUNK:
                return ref
            return ref.at[pl.ds(r0, rn), :]

        def _make_ag_cc_cps(
            slot: int,
            wave: int = 0,
            r0: int = 0,
            rn: int | None = None,
        ) -> tuple[Any, list[Any]]:
            """Build pair-route AG Phase 1 descriptors (without starting them)."""
            n_r = R_CHUNK if rn is None else rn
            src = _hid_row_ref(S["pad_hid"].at[slot, me], r0, n_r)
            own_pair_cp = pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=src,
                send_sem=S["hid_pair_ssems"].at[slot, wave],
                recv_sem=S["hid_pair_rsems"].at[slot, wave],
                device_id=(partner,),
                device_id_type=_MESH,
            )
            cross_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=src,
                    dst_ref=src,
                    send_sem=S["hid_ssems"].at[slot, wave],
                    recv_sem=S["hid_ag_rsems"].at[slot, wave, k],
                    device_id=(rk,),
                    device_id_type=_MESH,
                )
                for k, rk in enumerate(far_order)
            ]
            return own_pair_cp, cross_cps

        def _ag_hid_start_cc(
            slot: int,
            wave: int = 0,
            r0: int = 0,
            rn: int | None = None,
        ) -> tuple[Any, list[Any]]:
            """Start pair-route AG Phase 1: own-partner D2D + 3 cross-chip same-core sends."""
            own_pair_cp, cross_cps = _make_ag_cc_cps(slot, wave=wave, r0=r0, rn=rn)
            own_pair_cp.start()
            for cp in cross_cps:
                cp.start()
            return own_pair_cp, cross_cps

        def _ag_hid_finish_d2d(
            slot: int,
            own_pair_cp: Any,
            cross_cps: list[Any],
            wave: int = 0,
            r0: int = 0,
            rn: int | None = None,
        ) -> list[Any]:
            """Finish pair-route AG Phase 2: early 1-hop -> 2-hop D2D relays + wait."""
            n_r = R_CHUNK if rn is None else rn
            far_pair_cps = []
            for k in (1, 2, 0):
                cross_cps[k].wait_recv()
                rel_ref = _hid_row_ref(S["pad_hid"].at[slot, far_order[k]], r0, n_r)
                cp_rel = pltpu.make_async_remote_copy(
                    src_ref=rel_ref,
                    dst_ref=rel_ref,
                    send_sem=S["hid_pair_ssems"].at[slot, wave],
                    recv_sem=S["hid_pair_rsems"].at[slot, wave],
                    device_id=(partner,),
                    device_id_type=_MESH,
                )
                cp_rel.start()
                far_pair_cps.append(cp_rel)
            own_pair_cp.wait_recv()
            for cp in far_pair_cps:
                cp.wait_recv()
            return [*cross_cps, own_pair_cp, *far_pair_cps]

        def _ag_hid_no_unpack(
            slot: int,
            local_bf16: jax.Array | None = None,
            wave: int = 0,
            r0: int = 0,
            rn: int | None = None,
        ) -> list[Any]:
            """Copy-only pair-route AG with per-source early D2D relay (zero unpack spills)."""
            n_r = R_CHUNK if rn is None else rn
            if local_bf16 is not None:
                if r0 == 0 and n_r == R_CHUNK:
                    S["pad_hid"][slot, me] = _pack_bf16x2(local_bf16)
                else:
                    S["pad_hid"][slot, me, pl.ds(r0, n_r), :] = _pack_bf16x2(local_bf16)
            own_pair_cp, cross_cps = _ag_hid_start_cc(slot, wave=wave, r0=r0, rn=n_r)
            return _ag_hid_finish_d2d(
                slot, own_pair_cp, cross_cps, wave=wave, r0=r0, rn=n_r
            )

        def _hoist_e1_to_send_hid(ag_slot: int, d1_f32: jax.Array) -> None:
            """Compute ``d1 @ expand_128`` in 4 zero-spill 512-col tiles into idle ``send_hid[ag_slot, 0..3]``."""
            d1_bf = d1_f32.astype(jnp.bfloat16)
            exp_f8_ref = S["expand_v"].bitcast(FP8)

            def _e1_tile(t, _):
                col = pl.multiple_of(t * jnp.int32(512), 128)
                S["send_hid"].at[ag_slot, t].bitcast(jnp.float32)[...] = jnp.dot(
                    d1_bf,
                    exp_f8_ref[:, pl.ds(col, 512)],
                    preferred_element_type=jnp.float32,
                )
                return None

            jax.lax.fori_loop(0, 4, _e1_tile, None)

        def _rs_reduce_conv_resid(
            rs_slot: int,
            ag_slot: int,
            b0_blk: int,
            b0_off: int | jax.Array,
            r0: int = 0,
            rn: int | None = None,
        ) -> None:
            """Zero-spill bit-exact RS reduction + 2-tap conv + residual add on ``[r0, r0+rn)``."""
            # Process the 512 uint32 packed columns (= 1024 bf16 columns) in four
            # 128-word tiles via nested fori_loop (peak <= 48 VREGs at R_CHUNK=64
            # -> zero spills and ~25K fewer static LLO bundles across 10 sublayers).
            n_r = R_CHUNK if rn is None else rn
            full_rows = r0 == 0 and n_r == R_CHUNK
            row_sl = slice(None) if full_rows else pl.ds(r0, n_r)
            nb_mask = not_blk_start_rc if full_rows else not_blk_start_rc[r0 : r0 + n_r]
            dyn_b0 = not isinstance(b0_off, int)
            b0_m0 = (iota_16 == b0_off) if dyn_b0 else None
            b0_m1 = (iota_16 == (b0_off + jnp.int32(1))) if dyn_b0 else None
            e1_0 = S["send_hid"].at[ag_slot, 0].bitcast(jnp.float32)
            e1_1 = S["send_hid"].at[ag_slot, 1].bitcast(jnp.float32)
            e1_2 = S["send_hid"].at[ag_slot, 2].bitcast(jnp.float32)
            e1_3 = S["send_hid"].at[ag_slot, 3].bitcast(jnp.float32)
            half_hl = HL // 2

            def _rs_col_tile(ci, _):
                c0 = pl.multiple_of(ci * jnp.int32(128), 128)
                # Start from local partial (stored in pad_hid[rs_slot, me]), then add
                # r=0..TP-1 skipping me -> exact same FP32 add order as o_local + peers.
                w_me = S["pad_hid"][rs_slot, me, row_sl, pl.ds(c0, 128)]
                lo_sum = jax.lax.bitcast_convert_type(
                    w_me << jnp.uint32(16), jnp.float32
                )
                hi_sum = jax.lax.bitcast_convert_type(
                    w_me & jnp.uint32(0xFFFF0000), jnp.float32
                )

                def _acc_rs(r, carry):
                    lo_s, hi_s = carry
                    w_r = S["pad_hid"][rs_slot, r, row_sl, pl.ds(c0, 128)]
                    r_lo = jax.lax.bitcast_convert_type(
                        w_r << jnp.uint32(16), jnp.float32
                    )
                    r_hi = jax.lax.bitcast_convert_type(
                        w_r & jnp.uint32(0xFFFF0000), jnp.float32
                    )
                    is_me = me == r
                    return (
                        jnp.where(is_me, lo_s, lo_s + r_lo),
                        jnp.where(is_me, hi_s, hi_s + r_hi),
                    )

                lo_sum, hi_sum = jax.lax.fori_loop(0, TP, _acc_rs, (lo_sum, hi_sum))

                lo_bf = lo_sum.astype(jnp.bfloat16)
                hi_bf = hi_sum.astype(jnp.bfloat16)
                b1_lo = S["base1_v"][pl.ds(b0_blk, 16), pl.ds(c0, 128)]
                b1_lo_src = b1_lo.astype(jnp.float32) if dyn_b0 else b1_lo
                o_lo = _grouped_conv_2tap(
                    lo_bf,
                    e1_0[row_sl, pl.ds(c0, 128)],
                    e1_2[row_sl, pl.ds(c0, 128)],
                    _select_row_16(b1_lo_src, b0_off, b0_m0),
                    _select_row_16(b1_lo_src, b0_off + 1, b0_m1),
                    not_blk_mask=nb_mask,
                )
                b1_hi = S["base1_v"][
                    pl.ds(b0_blk, 16),
                    pl.ds(pl.multiple_of(jnp.int32(half_hl) + c0, 128), 128),
                ]
                b1_hi_src = b1_hi.astype(jnp.float32) if dyn_b0 else b1_hi
                o_hi = _grouped_conv_2tap(
                    hi_bf,
                    e1_1[row_sl, pl.ds(c0, 128)],
                    e1_3[row_sl, pl.ds(c0, 128)],
                    _select_row_16(b1_hi_src, b0_off, b0_m0),
                    _select_row_16(b1_hi_src, b0_off + 1, b0_m1),
                    not_blk_mask=nb_mask,
                )
                old_u32 = S["send_hid"][0, 7, row_sl, pl.ds(c0, 128)]
                old_lo = jax.lax.bitcast_convert_type(
                    old_u32 << jnp.uint32(16), jnp.float32
                )
                old_hi = jax.lax.bitcast_convert_type(
                    old_u32 & jnp.uint32(0xFFFF0000), jnp.float32
                )
                new_lo = (old_lo + o_lo.astype(jnp.float32)).astype(jnp.bfloat16)
                new_hi = (old_hi + o_hi.astype(jnp.float32)).astype(jnp.bfloat16)
                new_u32 = (
                    jax.lax.bitcast_convert_type(new_lo.astype(jnp.float32), jnp.uint32)
                    >> jnp.uint32(16)
                ) | (
                    jax.lax.bitcast_convert_type(new_hi.astype(jnp.float32), jnp.uint32)
                    & jnp.uint32(0xFFFF0000)
                )
                S["send_hid"][0, 7, row_sl, pl.ds(c0, 128)] = new_u32
                S["pad_hid"][ag_slot, me, row_sl, pl.ds(c0, 128)] = new_u32
                return None

            jax.lax.fori_loop(0, half_hl // 128, _rs_col_tile, None)

        def _finish_rs_conv_resid_and_ag(
            rs_slot: int, ag_slot: int, b0_blk: int, b0_off: int | jax.Array
        ) -> list[Any]:
            """Zero-spill bit-exact RS reduction + 2-tap conv + residual add + pair-route AG."""
            _rs_reduce_conv_resid(rs_slot, ag_slot, b0_blk, b0_off)
            return _ag_hid_no_unpack(ag_slot)

        def _ag_hid(slot: int, local_bf16: jax.Array) -> tuple[jax.Array, list[Any]]:
            packed = _pack_bf16x2(local_bf16)
            S["pad_hid"][slot, me] = packed
            if BS == 1:
                S["send_hid"][slot, 0] = packed
                cps = [
                    pltpu.make_async_remote_copy(
                        src_ref=S["send_hid"].at[slot, 0],
                        dst_ref=S["pad_hid"].at[slot, me],
                        send_sem=S["hid_ssems"].at[slot, 0],
                        recv_sem=S["hid_rsems"].at[slot, 0],
                        device_id=(p,),
                        device_id_type=_MESH,
                    )
                    for p in peers_remote
                ]
                for cp in cps:
                    cp.start()
                for cp in cps:
                    cp.wait_recv()
                parts = [
                    _unpack_bf16x2(S["pad_hid"][slot, r]).astype(jnp.bfloat16)
                    for r in range(TP)
                ]
                return jnp.concatenate(parts, axis=1), cps
            # Copy-only pair route: 3 cross-chip same-core sends + 4 D2D partner relays
            # (cuts cross-chip ICI traffic in half, 100% bit-exact).
            own_pair_cp = pltpu.make_async_remote_copy(
                src_ref=S["pad_hid"].at[slot, me],
                dst_ref=S["pad_hid"].at[slot, me],
                send_sem=S["hid_pair_ssems"].at[slot, 0],
                recv_sem=S["hid_pair_rsems"].at[slot, 0],
                device_id=(partner,),
                device_id_type=_MESH,
            )
            own_pair_cp.start()
            cross_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_hid"].at[slot, me],
                    dst_ref=S["pad_hid"].at[slot, me],
                    send_sem=S["hid_ssems"].at[slot, 0],
                    recv_sem=S["hid_rsems"].at[slot, 0],
                    device_id=(rk,),
                    device_id_type=_MESH,
                )
                for rk in far_order
            ]
            for cp in cross_cps:
                cp.start()
            for cp in cross_cps:
                cp.wait_recv()
            far_pair_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_hid"].at[slot, rk],
                    dst_ref=S["pad_hid"].at[slot, rk],
                    send_sem=S["hid_pair_ssems"].at[slot, 0],
                    recv_sem=S["hid_pair_rsems"].at[slot, 0],
                    device_id=(partner,),
                    device_id_type=_MESH,
                )
                for rk in far_relay
            ]
            for cp in far_pair_cps:
                cp.start()
            own_pair_cp.wait_recv()
            for cp in far_pair_cps:
                cp.wait_recv()
            parts = [
                _unpack_bf16x2(S["pad_hid"][slot, r]).astype(jnp.bfloat16)
                for r in range(TP)
            ]
            return jnp.concatenate(parts, axis=1), [
                *cross_cps,
                own_pair_cp,
                *far_pair_cps,
            ]

        def _ar_packed_rows_1hot(
            slot: int, packed_u32: jax.Array | None = None
        ) -> list[Any]:
            """1-hot pair-route ``uint32`` OR-reduce of ``[R_CHUNK, HL // 2]`` into ``pad_hid[slot, 0..3]``.

            Every vocab token is owned by at most one TP rank while the other 7 ranks
            contribute exact ``+0.0`` (``0x00000000``). Intra-chip D2D swap + bitwise OR
            followed by 3 cross-chip same-core sends cuts inter-chip ICI in half (6 -> 3)
            with zero FP32 unpack/add overhead and bit-exact results.
            """
            if packed_u32 is not None:
                S["send_hid"][slot, 0] = packed_u32
            cp_pair = pltpu.make_async_remote_copy(
                src_ref=S["send_hid"].at[slot, 0],
                dst_ref=S["pad_hid"].at[slot, 4],
                send_sem=S["hid_pair_ssems"].at[slot, 0],
                recv_sem=S["hid_pair_rsems"].at[slot, 0],
                device_id=(partner,),
                device_id_type=_MESH,
            )
            cp_pair.start()
            cp_pair.wait_recv()
            local_u32 = packed_u32 if packed_u32 is not None else S["send_hid"][slot, 0]
            chip_u32 = jnp.bitwise_or(local_u32, S["pad_hid"][slot, 4])
            S["send_hid"][slot, 1] = chip_u32
            S["pad_hid"][slot, chip] = chip_u32
            cross_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=S["send_hid"].at[slot, 1],
                    dst_ref=S["pad_hid"].at[slot, chip],
                    send_sem=S["hid_ssems"].at[slot, 0],
                    recv_sem=S["hid_rsems"].at[slot, 0],
                    device_id=(rk,),
                    device_id_type=_MESH,
                )
                for rk in far_order
            ]
            for cp in cross_cps:
                cp.start()
            for cp in cross_cps:
                cp.wait_recv()
            return [cp_pair, *cross_cps]

        def _lookup_local_embed(tok_i32) -> jax.Array:
            """Zero-copy vocab-sharded embed lookup returning ``[1, H]`` bf16 (0 if not owned)."""
            tok = jnp.clip(tok_i32, jnp.int32(0), jnp.int32(VOCAB_SIZE - 1))
            owned = (tok >= emb_start) & (tok < emb_start + emb_num)
            local_idx = jnp.where(owned, tok - emb_start, jnp.int32(0))
            ebase = _align_down_pow2(local_idx, 8)
            cp = pltpu.make_async_copy(
                w["embed"].at[pl.ds(ebase, 8), :], S["bonus_emb_v"], msems.at[10]
            )
            cp.start()
            cp.wait()
            row = jnp.sum(
                jnp.where(
                    iota_8_col == (local_idx & 7),
                    S["bonus_emb_v"][...].astype(jnp.float32),
                    jnp.float32(0.0),
                ),
                axis=0,
                keepdims=True,
            )
            if cfg.embed_norm_eps > 0.0:
                row = row * jax.lax.rsqrt(
                    jnp.mean(row * row, axis=-1, keepdims=True)
                    + jnp.float32(cfg.embed_norm_eps)
                )
            return jnp.where(owned, row, jnp.float32(0.0)).astype(jnp.bfloat16)

        def _local_slice_hid(full_bf16: jax.Array) -> jax.Array:
            """Extract rank ``me``'s ``[R_CHUNK, HL]`` slice from replicated ``[R_CHUNK, H]``."""
            out = jnp.zeros((R_CHUNK, HL), jnp.float32)
            for r in range(TP):
                out = jnp.where(
                    me == r,
                    full_bf16[:, r * HL : (r + 1) * HL].astype(jnp.float32),
                    out,
                )
            return out.astype(jnp.bfloat16)

        # ---------- Zero-stall Bitonic Top-K (100% lossless, tie-break smallest idx) ----------
        def _bitonic_cmp(v: jax.Array, i: jax.Array, d: int, asc_mask):
            is_lo = (iota_128 & d) == 0
            if d == 64:
                pv = pltpu.roll(v, 64, axis=1)
                pi = pltpu.roll(i, 64, axis=1)
            else:
                pv = jnp.where(
                    is_lo, pltpu.roll(v, 128 - d, axis=1), pltpu.roll(v, d, axis=1)
                )
                pi = jnp.where(
                    is_lo, pltpu.roll(i, 128 - d, axis=1), pltpu.roll(i, d, axis=1)
                )
            a_better = (v > pv) | ((v == pv) & (i < pi))
            if asc_mask is False:
                want_max = is_lo
            elif asc_mask is True:
                want_max = ~is_lo
            else:
                want_max = is_lo ^ asc_mask
            keep = want_max == a_better
            return jnp.where(keep, v, pv), jnp.where(keep, i, pi)

        def _bitonic_sort_128(v: jax.Array, i: jax.Array, ascending: bool = False):
            for k in (2, 4, 8, 16, 32, 64, 128):
                if k == 128:
                    asc_mask = True if ascending else False
                else:
                    asc_mask = (iota_128 & k) != 0
                d = k >> 1
                while d >= 1:
                    v, i = _bitonic_cmp(v, i, d, asc_mask)
                    d >>= 1
            return v, i

        def _bitonic_merge_top64(
            tv_desc: jax.Array,
            ti_desc: jax.Array,
            cv_asc: jax.Array,
            ci_asc: jax.Array,
            out_asc: bool = False,
        ):
            mv = jnp.where(iota_128 < 64, tv_desc, cv_asc)
            mi = jnp.where(iota_128 < 64, ti_desc, ci_asc)
            asc_mask = True if out_asc else False
            for d in (64, 32, 16, 8, 4, 2, 1):
                mv, mi = _bitonic_cmp(mv, mi, d, asc_mask)
            return mv, mi

        def _reverse_64_to_hi(v: jax.Array, i: jax.Array):
            for d in (1, 2, 4, 8, 16, 32):
                is_lo = (iota_128 & d) == 0
                v = jnp.where(
                    is_lo, pltpu.roll(v, 128 - d, axis=1), pltpu.roll(v, d, axis=1)
                )
                i = jnp.where(
                    is_lo, pltpu.roll(i, 128 - d, axis=1), pltpu.roll(i, d, axis=1)
                )
            return pltpu.roll(v, 64, axis=1), pltpu.roll(i, 64, axis=1)

        def _bitonic_merge_8tiles(
            logits: jax.Array, tv: jax.Array, ti: jax.Array, c_base, n_rows: int
        ):
            # Cold exact-fallback helper only: stage the 8 (n_rows, 128) tiles into
            # idle pad_hid[0] (drained before s1_fb/s4_fb) so a rolled fori_loop
            # shrinks cold s1_fb/s4_fb IMEM ~8x without needing float32 pad_d0.
            pad0_f32 = S["pad_hid"].at[0].bitcast(jnp.float32)
            for t in range(8):
                pad0_f32[t, pl.ds(0, n_rows), pl.ds(0, 128)] = logits[
                    :, t * 128 : (t + 1) * 128
                ]

            def _merge_one_tile(t, carry):
                tv_c, ti_c = carry
                lt = pad0_f32[t, pl.ds(0, n_rows), pl.ds(0, 128)]
                it = jnp.broadcast_to(c_base + t * 128 + iota_128, (n_rows, 128))
                la, ia = _bitonic_sort_128(lt, it, ascending=True)
                return _bitonic_merge_top64(tv_c, ti_c, la, ia, out_asc=False)

            return jax.lax.fori_loop(0, 8, _merge_one_tile, (tv, ti))

        def _lane_topm_init(n_rows: int, M: int):
            neg = jnp.full((n_rows, 128), jnp.float32(-1e30))
            z = jnp.zeros((n_rows, 128), jnp.int32)
            return (tuple(neg for _ in range(M)), tuple(z for _ in range(M)), neg)

        def _lane_topm_update(logits: jax.Array, state, c, c_base, n_rows: int, M: int):
            if BS == 1:
                S["logits_v"][c] = logits
            vs = list(state[0])
            is_ = list(state[1])
            v_next = state[2]
            for t in range(8):
                lt = logits[:, t * 128 : (t + 1) * 128]
                it = jnp.broadcast_to(c_base + t * 128 + iota_128, (n_rows, 128))
                sh = [lt > v for v in vs]
                v_next = jnp.where(sh[M - 1], vs[M - 1], jnp.maximum(v_next, lt))
                for k in range(M - 1, 0, -1):
                    vs[k] = jnp.where(sh[k - 1], vs[k - 1], jnp.where(sh[k], lt, vs[k]))
                    is_[k] = jnp.where(
                        sh[k - 1], is_[k - 1], jnp.where(sh[k], it, is_[k])
                    )
                vs[0] = jnp.where(sh[0], lt, vs[0])
                is_[0] = jnp.where(sh[0], it, is_[0])
            return (tuple(vs), tuple(is_), v_next)

        def _lane_topm_merge_local(state):
            """Bitonic merge of M per-lane arrays -> ``(tv, ti, v_next)``."""
            vs, is_, v_next = state
            tv, ti = _bitonic_sort_128(vs[0], is_[0], ascending=False)
            for k in range(1, len(vs)):
                ak, iak = _bitonic_sort_128(vs[k], is_[k], ascending=True)
                tv, ti = _bitonic_merge_top64(tv, ti, ak, iak, out_asc=False)
            return tv, ti, v_next

        def _exact_rescan_local(
            row_mask: jax.Array,
            n_rows: int,
            h_for_fallback,
            lm_dtype: str,
            is_ref: bool = False,
        ):
            """Exact local Top-64 rescan into ``topk_v/topk_i`` (cold overflow path)."""
            S["topk_v"][pl.ds(0, n_rows)] = jnp.full((n_rows, 128), jnp.float32(-1e30))
            S["topk_i"][pl.ds(0, n_rows)] = jnp.zeros((n_rows, 128), jnp.int32)
            if BS == 1:

                def _fb_cached(c, _):
                    nv, ni = _bitonic_merge_8tiles(
                        S["logits_v"][c],
                        S["topk_v"][pl.ds(0, n_rows)],
                        S["topk_i"][pl.ds(0, n_rows)],
                        c * LM_TILE_COLS,
                        n_rows,
                    )
                    S["topk_v"][pl.ds(0, n_rows)] = nv
                    S["topk_i"][pl.ds(0, n_rows)] = ni
                    return None

                jax.lax.fori_loop(0, LM_CHUNKS, _fb_cached, None)
            elif lm_dtype == "bf16":
                lm_bf32_fb = w["lm_bf16"].bitcast(jnp.uint32)

                def _fb_bf16(c, _):
                    _start_w(0, lm_bf32_fb.at[c, 0]).wait()
                    acc0 = (
                        _dot_bf16_half_ref(
                            h_for_fallback, 0, 4096, 1024, x_col_off=0, n_rows=n_rows
                        )
                        if is_ref
                        else _dot_bf16_half(h_for_fallback[:, :4096], 0, 4096, 1024)
                    )
                    _start_w(1, lm_bf32_fb.at[c, 1]).wait()
                    acc1 = (
                        _dot_bf16_half_ref(
                            h_for_fallback, 1, 4096, 1024, x_col_off=4096, n_rows=n_rows
                        )
                        if is_ref
                        else _dot_bf16_half(h_for_fallback[:, 4096:], 1, 4096, 1024)
                    )
                    lg = acc0 + acc1
                    valid = row_mask & ((c * LM_TILE_COLS + iota_1024) < num_org_vocab)
                    lg = jnp.where(valid, lg, jnp.float32(-1e30))
                    nv, ni = _bitonic_merge_8tiles(
                        lg,
                        S["topk_v"][pl.ds(0, n_rows)],
                        S["topk_i"][pl.ds(0, n_rows)],
                        c * LM_TILE_COLS,
                        n_rows,
                    )
                    S["topk_v"][pl.ds(0, n_rows)] = nv
                    S["topk_i"][pl.ds(0, n_rows)] = ni
                    return None

                jax.lax.fori_loop(0, LM_CHUNKS, _fb_bf16, None)
            elif lm_dtype == "nvfp4":
                lm_fp4_fb = w["lm_fp4"].bitcast(jnp.uint32)

                def _fb_fp4(c, _):
                    _wait_w(_start_fp4(0, lm_fp4_fb.at[c], w["lm_fp4_s"].at[c]))
                    lg = (
                        _dot_fp4_ref(
                            h_for_fallback, 0, HIDDEN, LM_TILE_COLS, n_rows=n_rows
                        )
                        if is_ref
                        else _dot_fp4(h_for_fallback, 0, HIDDEN, LM_TILE_COLS)
                    )
                    valid = row_mask & ((c * LM_TILE_COLS + iota_1024) < num_org_vocab)
                    lg = jnp.where(valid, lg, jnp.float32(-1e30))
                    nv, ni = _bitonic_merge_8tiles(
                        lg,
                        S["topk_v"][pl.ds(0, n_rows)],
                        S["topk_i"][pl.ds(0, n_rows)],
                        c * LM_TILE_COLS,
                        n_rows,
                    )
                    S["topk_v"][pl.ds(0, n_rows)] = nv
                    S["topk_i"][pl.ds(0, n_rows)] = ni
                    return None

                jax.lax.fori_loop(0, LM_CHUNKS, _fb_fp4, None)
            else:
                lm_f8_fb = w["lm_fp8"].bitcast(jnp.uint32)

                def _fb_fp8(c, _):
                    _start_w(0, lm_f8_fb.at[c]).wait()
                    lg = (
                        _dot_fp8_ref(
                            h_for_fallback,
                            0,
                            HIDDEN,
                            1024,
                            _lm_sc_dyn(c),
                            n_rows=n_rows,
                            roll_k=True,
                        )
                        if is_ref
                        else _dot_fp8(h_for_fallback, 0, HIDDEN, 1024, _lm_sc_dyn(c))
                    )
                    valid = row_mask & ((c * LM_TILE_COLS + iota_1024) < num_org_vocab)
                    lg = jnp.where(valid, lg, jnp.float32(-1e30))
                    nv, ni = _bitonic_merge_8tiles(
                        lg,
                        S["topk_v"][pl.ds(0, n_rows)],
                        S["topk_i"][pl.ds(0, n_rows)],
                        c * LM_TILE_COLS,
                        n_rows,
                    )
                    S["topk_v"][pl.ds(0, n_rows)] = nv
                    S["topk_i"][pl.ds(0, n_rows)] = ni
                    return None

                jax.lax.fori_loop(0, LM_CHUNKS, _fb_fp8, None)

        def _merge_8_top64(rv: list[jax.Array], ri: list[jax.Array]):
            """7-merge Bitonic tree across 8 sorted ``[n_rows, 64]`` shards -> exact Top-64."""
            r1v, r1i = _reverse_64_to_hi(rv[1], ri[1])
            v01, i01 = _bitonic_merge_top64(rv[0], ri[0], r1v, r1i, out_asc=False)
            r3v, r3i = _reverse_64_to_hi(rv[3], ri[3])
            v23, i23 = _bitonic_merge_top64(rv[2], ri[2], r3v, r3i, out_asc=True)
            r5v, r5i = _reverse_64_to_hi(rv[5], ri[5])
            v45, i45 = _bitonic_merge_top64(rv[4], ri[4], r5v, r5i, out_asc=False)
            r7v, r7i = _reverse_64_to_hi(rv[7], ri[7])
            v67, i67 = _bitonic_merge_top64(rv[6], ri[6], r7v, r7i, out_asc=True)
            v03, i03 = _bitonic_merge_top64(v01, i01, v23, i23, out_asc=False)
            v47, i47 = _bitonic_merge_top64(v45, i45, v67, i67, out_asc=True)
            return _bitonic_merge_top64(v03, i03, v47, i47, out_asc=False)

        # =====================================================================
        # Static Model Entry DMAs + Barrier
        # =====================================================================
        c_norms = pltpu.make_async_copy(w["norms"], S["norms_v"], msems.at[0])
        c_qkn = pltpu.make_async_copy(w["qk_norms"], S["qk_norms_v"], msems.at[1])
        c_b0 = pltpu.make_async_copy(w["base0"], S["base0_v"], msems.at[2])
        c_b1 = pltpu.make_async_copy(w["base1"], S["base1_v"], msems.at[3])
        c_exp = pltpu.make_async_copy(
            w["expand_128"].bitcast(jnp.uint32), S["expand_v"], msems.at[4]
        )
        c_lms = pltpu.make_async_copy(w["lm_fp8_s"], S["lm_s_v"], msems.at[5])
        c_mask = pltpu.make_async_copy(w["mask_emb"], S["mask_emb_v"], msems.at[7])
        entry_cps = [c_norms, c_qkn, c_b0, c_b1, c_exp, c_lms, c_mask]
        if not use_fp4:
            entry_cps.append(pltpu.make_async_copy(w["sc_fp8"], S["sc_v"], msems.at[9]))

        # Single-group fast-path prefetch overlapped with entry barrier.
        c_thid0 = None
        if N_GROUPS == 1 and not seed_only and not external_verify:
            c_thid0 = pltpu.make_async_copy(
                thid_hbm.at[pl.ds(0, R_CHUNK), :], S["thid_v"], msems.at[6]
            )
            entry_cps.append(c_thid0)
            if BS == 1:
                slot0 = req_meta_s[0, 0]
                pos0 = jnp.clip(req_meta_s[0, 1], jnp.int32(0), jnp.int32(MAX_POS - Q))
                p0_base = _align_down_pow2(pos0, 8)
                entry_cps.append(
                    pltpu.make_async_copy(
                        w["rope"].at[pl.ds(p0_base, 16), :], S["rope_w_v"], msems.at[8]
                    )
                )
                entry_cps.append(
                    pltpu.make_async_copy(
                        pref_ids_hbm.at[slot0], S["prev_ids_v"], msems.at[12]
                    )
                )
                entry_cps.append(
                    pltpu.make_async_copy(
                        pref_ql_hbm.at[slot0], S["prev_ql_v"], msems.at[13]
                    )
                )
        elif N_GROUPS == 1 and external_verify and BS == 1:
            slot0 = req_meta_s[0, 0]
            pos0 = jnp.clip(req_meta_s[0, 1], jnp.int32(0), jnp.int32(MAX_POS - Q))
            p0_base = _align_down_pow2(pos0, 8)
            entry_cps.append(
                pltpu.make_async_copy(
                    w["rope"].at[pl.ds(p0_base, 16), :], S["rope_w_v"], msems.at[8]
                )
            )
            entry_cps.append(
                pltpu.make_async_copy(
                    pref_ids_hbm.at[slot0], S["prev_ids_v"], msems.at[12]
                )
            )

        # Start compact static weights + thid_v BEFORE large LM-head chunks.
        for cp in entry_cps:
            cp.start()
        if N_GROUPS == 1 and not seed_only and not external_verify:
            if bf16_tlm:
                lm_bf32_e = w["lm_bf16"].bitcast(jnp.uint32)
                _start_w(0, lm_bf32_e.at[0, 0])
                _start_w(1, lm_bf32_e.at[0, 1])
            else:
                lm_f8_e = w["lm_fp8"].bitcast(jnp.uint32)
                _start_w(0, lm_f8_e.at[0])
                if LM_CHUNKS > 1:
                    _start_w(1, lm_f8_e.at[1])
        _entry_barrier()
        for cp in entry_cps:
            cp.wait()

        use_aux_vmem = (not seed_only) and (BS > 1) and (IL <= HIDDEN)
        norms_all = None if use_aux_vmem else S["norms_v"][...]
        qkn_all = S["qk_norms_v"][...]
        expand_f8 = None if use_aux_vmem else S["expand_v"].bitcast(FP8)[...]
        mask_row_full = None if use_aux_vmem else S["mask_emb_v"][0:1, :]
        attn_scale = jnp.float32(1.0 / math.sqrt(HEAD_DIM))

        # Helper for per-request KV ring writeback (used in Stage 3).
        def _kv_writeback(
            gb,
            layer_i: int,
            kv_s,
            kn_8: jax.Array,
            vn_8: jax.Array,
            t0_ring,
            accept_len,
            wait_now: bool,
            use_staging: bool = False,
        ):
            kk_f8 = S["kv_k_v"].at[kv_s].bitcast(FP8)
            vv_f8 = S["kv_v_v"].at[kv_s].bitcast(FP8)

            k_b0 = _align_down_pow2(t0_ring, 128)
            k_b1 = pl.multiple_of((k_b0 + 128) & (WINDOW - 1), 128)
            v_b0 = _align_down_pow2(t0_ring, 32)
            v_b1 = pl.multiple_of((v_b0 + 32) & (WINDOW - 1), 32)

            def _upd_k(blk_start, blk_idx: int, sem_idx, staged: bool):
                # Transpose [HEAD_DIM, 128] -> [128, HEAD_DIM] so each token update
                # is a single bf16 row select from kn_8[r:r+1, :] (native (16, 128)
                # tiles, zero spills); bitwise identical to column select.
                bk_T = jnp.transpose(
                    kk_f8[:, pl.ds(blk_start, 128)].astype(jnp.bfloat16)
                )
                for r in range(Q):
                    tp = (t0_ring + r) & (WINDOW - 1)
                    in_b = (r < accept_len) & (tp >= blk_start) & (tp < blk_start + 128)
                    bk_T = jnp.where(
                        in_b & (iota_128_col == (tp - blk_start)),
                        kn_8[r : r + 1, :],
                        bk_T,
                    )
                bk = jnp.transpose(bk_T)
                packed_k = pltpu.bitcast(_clamp_fp8(bk), jnp.uint32)
                if staged:
                    S["kv_wk_v"][kv_s] = packed_k
                    src_ref = S["kv_wk_v"].at[kv_s]
                else:
                    S["kv_k_v"][kv_s, :, pl.ds(blk_start, 128)] = packed_k
                    src_ref = S["kv_k_v"].at[kv_s, :, pl.ds(blk_start, 128)]
                cp = pltpu.make_async_copy(
                    src_ref,
                    new_kv_k_out.at[gb, layer_i, blk_idx].bitcast(jnp.uint32),
                    S["kv_wsems"].at[sem_idx],
                )
                cp.start()
                return cp

            def _upd_v(blk_start, blk_idx: int, sem_idx, staged: bool):
                bv = vv_f8[pl.ds(blk_start, 32), :].astype(jnp.bfloat16)
                for r in range(Q):
                    tp = (t0_ring + r) & (WINDOW - 1)
                    in_b = (r < accept_len) & (tp >= blk_start) & (tp < blk_start + 32)
                    bv = jnp.where(
                        in_b & (iota_32_col == (tp - blk_start)),
                        vn_8[r : r + 1, :],
                        bv,
                    )
                u0 = pl.multiple_of(
                    jax.lax.shift_right_logical(blk_start, jnp.int32(2)), 8
                )
                packed_v = pltpu.bitcast(_clamp_fp8(bv), jnp.uint32)
                if staged:
                    S["kv_wv_v"][kv_s] = packed_v
                    src_ref = S["kv_wv_v"].at[kv_s]
                else:
                    S["kv_v_v"][kv_s, pl.ds(u0, 8), :] = packed_v
                    src_ref = S["kv_v_v"].at[kv_s, pl.ds(u0, 8), :]
                cp = pltpu.make_async_copy(
                    src_ref,
                    new_kv_v_out.at[gb, layer_i, blk_idx].bitcast(jnp.uint32),
                    S["kv_wsems"].at[sem_idx],
                )
                cp.start()
                return cp

            cp_k0 = _upd_k(k_b0, 0, kv_s * 2, use_staging)
            cp_v0 = _upd_v(v_b0, 0, kv_s * 2 + 1, use_staging)

            @pl.when((t0_ring & 127) + Q > 128)
            def _():
                _upd_k(k_b1, 1, 4, False).wait()

            @pl.when((t0_ring & 31) + Q > 32)
            def _():
                _upd_v(v_b1, 1, 5, False).wait()

            if wait_now:
                cp_k0.wait()
                cp_v0.wait()
                return (None, None)
            return (cp_k0, cp_v0)

        def _drain_wb_state(wb_st, layer_i: int):
            """Drain pending ping-pong KV writeback slots for ``layer_i``."""
            p0, gb0, p1, gb1 = wb_st

            @pl.when(p0 != 0)
            def _():
                pltpu.make_async_copy(
                    S["kv_wk_v"].at[0],
                    new_kv_k_out.at[gb0, layer_i, 0].bitcast(jnp.uint32),
                    S["kv_wsems"].at[0],
                ).wait()
                pltpu.make_async_copy(
                    S["kv_wv_v"].at[0],
                    new_kv_v_out.at[gb0, layer_i, 0].bitcast(jnp.uint32),
                    S["kv_wsems"].at[1],
                ).wait()

            @pl.when(p1 != 0)
            def _():
                pltpu.make_async_copy(
                    S["kv_wk_v"].at[1],
                    new_kv_k_out.at[gb1, layer_i, 0].bitcast(jnp.uint32),
                    S["kv_wsems"].at[2],
                ).wait()
                pltpu.make_async_copy(
                    S["kv_wv_v"].at[1],
                    new_kv_v_out.at[gb1, layer_i, 0].bitcast(jnp.uint32),
                    S["kv_wsems"].at[3],
                ).wait()

        # Helper for per-request SWA FlashAttention over kv_k_v[kv_s] / kv_v_v[kv_s].
        def _swa_flash_attention(
            ql_attn: jax.Array,
            kv_s,
            kn_8: jax.Array | None,
            vn_8: jax.Array | None,
            k_blk_8: jax.Array,
            v_blk_8: jax.Array,
            pos_b,
            floor_b,
            accept_len_b,
        ) -> jax.Array:
            n_old = jnp.maximum(pos_b - floor_b, jnp.int32(0))
            old_cap = jnp.minimum(n_old, jnp.int32(WINDOW))
            t0_ring = n_old & (WINDOW - 1)
            # Exact algebraic simplification of sliding-window + non-overwrite mask:
            # fwd = (t_idx - t0_ring) & (WINDOW - 1) = (WINDOW - 1) - age_from_t0,
            # so age_from_t0 + accept_len_b + q_off + 1 < WINDOW implies fwd >= accept_len_b.
            max_age = jnp.int32(WINDOW - 1) - accept_len_b - q_off_attn

            kk_f8 = S["kv_k_v"].at[kv_s].bitcast(FP8)
            vv_f8 = S["kv_v_v"].at[kv_s].bitcast(FP8)
            m_acc = jnp.full((N_ATTN_Q, 1), jnp.float32(-1e30))
            l_acc = jnp.zeros((N_ATTN_Q, 1), jnp.float32)
            o_acc = jnp.zeros((N_ATTN_Q, HEAD_DIM), jnp.float32)

            for j in range(WINDOW // 512):

                def _chunk_body(st, j_idx=j):
                    m_c, l_c, o_c = st
                    kj = kk_f8[:, pl.ds(j_idx * 512, 512)]
                    vj = vv_f8[pl.ds(j_idx * 512, 512), :]
                    sc_j = (
                        jnp.dot(ql_attn, kj, preferred_element_type=jnp.float32)
                        * attn_scale
                    )
                    t_idx = j_idx * 512 + iota_512
                    age_from_t0 = (t0_ring - jnp.int32(1) - t_idx) & (WINDOW - 1)
                    old_valid = (t_idx < old_cap) & (age_from_t0 < max_age)
                    sc_j = jnp.where(old_valid, sc_j, jnp.float32(-1e30))
                    mj = jnp.max(sc_j, axis=1, keepdims=True)
                    m_new = jnp.maximum(m_c, mj)
                    alpha = jnp.exp(m_c - m_new)
                    pj = jnp.exp(sc_j - m_new)
                    l_new = l_c * alpha + jnp.sum(pj, axis=1, keepdims=True)
                    o_new = o_c * alpha + jnp.dot(
                        pj.astype(jnp.bfloat16), vj, preferred_element_type=jnp.float32
                    )
                    return (m_new, l_new, o_new)

                m_acc, l_acc, o_acc = jax.lax.cond(
                    old_cap > jnp.int32(j * 512),
                    _chunk_body,
                    lambda st: st,
                    (m_acc, l_acc, o_acc),
                )

            if kn_8 is None:
                kn_z = jnp.zeros((8, HEAD_DIM), jnp.bfloat16)
                vn_z = jnp.zeros((8, HEAD_DIM), jnp.bfloat16)
            else:
                kn_z = kn_8
                vn_z = vn_8
            k_nb_128 = jnp.concatenate(
                [kn_z, k_blk_8, jnp.zeros((112, HEAD_DIM), jnp.bfloat16)], axis=0
            )
            v_nb_128 = jnp.concatenate(
                [vn_z, v_blk_8, jnp.zeros((112, HEAD_DIM), jnp.bfloat16)], axis=0
            )
            if IS_CAUSAL:
                nb_valid = (iota_128 < accept_len_b) | (
                    (iota_128 >= 8)
                    & (iota_128 <= (8 + q_off_attn))
                    & (iota_128 < (8 + Q))
                )
            else:
                nb_valid = (iota_128 < accept_len_b) | (
                    (iota_128 >= 8) & (iota_128 < (8 + Q))
                )
            sc_nb = jnp.where(
                nb_valid,
                jnp.dot(
                    ql_attn, jnp.transpose(k_nb_128), preferred_element_type=jnp.float32
                )
                * attn_scale,
                jnp.float32(-1e30),
            )
            m_new = jnp.maximum(m_acc, jnp.max(sc_nb, axis=1, keepdims=True))
            alpha = jnp.exp(m_acc - m_new)
            p_nb = jnp.exp(sc_nb - m_new)
            l_acc = l_acc * alpha + jnp.sum(p_nb, axis=1, keepdims=True)
            o_acc = o_acc * alpha + jnp.dot(
                p_nb.astype(jnp.bfloat16), v_nb_128, preferred_element_type=jnp.float32
            )
            ao_q = (o_acc / jnp.maximum(l_acc, jnp.float32(1e-30))).astype(jnp.bfloat16)
            return jnp.concatenate(
                [
                    ao_q[h_i * Q_PER_HEAD : (h_i + 1) * Q_PER_HEAD, :]
                    for h_i in range(Q_HEADS)
                ],
                axis=1,
            )

        # =====================================================================
        # Per-Group Execution (runs once when N_GROUPS == 1, or via fori_loop)
        # =====================================================================
        def _run_group(g_idx):
            row_start = pl.multiple_of(g_idx * R_CHUNK, 8)
            req_start = g_idx * B_TILE
            # Build exact live-request row masks on device so inactive/padded
            # requests (whose zeroed hidden rows tie all logits at 0.0) never
            # trigger spurious Top-K overflow fallbacks in Stage 1 or Stage 4.
            if BS == 1:
                live_g0 = req_meta_s[req_start, 3] != 0
                q_row_mask = live_g0 & (iota_rc < Q)
                gamma_row_mask = live_g0 & (iota_rd < GAMMA)
            else:
                q_row_mask = jnp.zeros((R_CHUNK, 1), jnp.bool_)
                gamma_row_mask = jnp.zeros((R_DRAFT, 1), jnp.bool_)
                for bi in range(B_TILE):
                    live_bi = req_meta_s[req_start + bi, 3] != 0
                    q_row_mask = q_row_mask | (
                        live_bi & (iota_rc >= bi * Q) & (iota_rc < (bi + 1) * Q)
                    )
                    gamma_row_mask = gamma_row_mask | (
                        live_bi & (iota_rd >= bi * GAMMA) & (iota_rd < (bi + 1) * GAMMA)
                    )
            if BS > 1:
                # Zero-initialize ao_v once per group so padded (live_b == False)
                # request rows stay clean zeros across all 5 layers without NaN
                # leakage into wo / MLP / Stage-4 lm_head.
                S["ao_v"][...] = jnp.zeros((ao_rows, Q_DIM), jnp.bfloat16)

            # Deferred send-drain queues for alternating double-buffered collectives
            # (hid, d0, and s1->s4 meta): every slot reuse is separated by an 8-rank
            # collective barrier on the opposite slot (or Stage 2+3 for meta), so
            # draining prior sends right before slot reuse hides send-drain stalls.
            pending_hid_sends: list[Any] = [None, None]
            pending_d0_sends: list[Any] = [None, None]
            pending_s1_meta_cps: list[Any] | None = None

            def _drain_hid(slot: int):
                cps = pending_hid_sends[slot]
                if cps is not None:
                    for cp in cps:
                        cp.wait_send()
                    pending_hid_sends[slot] = None

            def _drain_d0(slot: int):
                cps = pending_d0_sends[slot]
                if cps is not None:
                    for cp in cps:
                        cp.wait_send()
                    pending_d0_sends[slot] = None

            def _wait_send_d0_pair_route(slot: int):
                """Drain pending ``_ag_d0_and_conv(slot, ...)`` sends inside a rolled loop."""
                for k, rk in enumerate(far_order):
                    pltpu.make_async_remote_copy(
                        src_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                        dst_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                        send_sem=S["d0_ssems"].at[slot],
                        recv_sem=S["d0_ag_rsems"].at[slot, k],
                        device_id=(rk,),
                        device_id_type=_MESH,
                    ).wait_send()
                pltpu.make_async_remote_copy(
                    src_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                    dst_ref=S["pad_d0"].at[slot, me].bitcast(jnp.uint32),
                    send_sem=S["d0_pair_ssems"].at[slot],
                    recv_sem=S["d0_pair_rsems"].at[slot],
                    device_id=(partner,),
                    device_id_type=_MESH,
                ).wait_send()
                for k in (1, 2, 0):
                    pltpu.make_async_remote_copy(
                        src_ref=S["pad_d0"].at[slot, far_order[k]].bitcast(jnp.uint32),
                        dst_ref=S["pad_d0"].at[slot, far_order[k]].bitcast(jnp.uint32),
                        send_sem=S["d0_pair_ssems"].at[slot],
                        recv_sem=S["d0_pair_rsems"].at[slot],
                        device_id=(partner,),
                        device_id_type=_MESH,
                    ).wait_send()

            def _wait_send_ag_hid(slot: int, wave: int, r0: int, rn: int):
                """Drain pending pair-route ``pad_hid`` AG sends inside a rolled loop."""
                own_cp, cross_cps = _make_ag_cc_cps(slot, wave=wave, r0=r0, rn=rn)
                for cp in cross_cps:
                    cp.wait_send()
                own_cp.wait_send()
                for k in (1, 2, 0):
                    rel_ref = _hid_row_ref(S["pad_hid"].at[slot, far_order[k]], r0, rn)
                    pltpu.make_async_remote_copy(
                        src_ref=rel_ref,
                        dst_ref=rel_ref,
                        send_sem=S["hid_pair_ssems"].at[slot, wave],
                        recv_sem=S["hid_pair_rsems"].at[slot, wave],
                        device_id=(partner,),
                        device_id_type=_MESH,
                    ).wait_send()

            def _wait_send_rs_hid(slot: int, wave: int, r0: int, rn: int):
                """Drain pending 7-peer ``send_hid`` RS sends inside a rolled loop."""
                wcp = pltpu.make_async_remote_copy(
                    src_ref=_hid_row_ref(S["send_hid"].at[slot, 0], r0, rn),
                    dst_ref=_hid_row_ref(S["pad_hid"].at[slot, me], r0, rn),
                    send_sem=S["hid_ssems"].at[slot, wave],
                    recv_sem=S["hid_rsems"].at[slot, wave],
                    device_id=(peers_all[0],),
                    device_id_type=_MESH,
                )
                for _ in range(TP - 1):
                    wcp.wait_send()

            def _start_pref_all(with_ql: bool):
                """Hoist all live pref_ids (/ pref_ql) HBM reads into prev_*_v[0..B_TILE-1]."""

                def _start_one(b_i, _):
                    gb = req_start + b_i

                    @pl.when(req_meta_s[gb, 3] != 0)
                    def _():
                        slot_b = req_meta_s[gb, 0]
                        pltpu.make_async_copy(
                            pref_ids_hbm.at[slot_b],
                            S["prev_ids_v"].at[b_i],
                            S["pref_sems"].at[0],
                        ).start()
                        if with_ql:
                            pltpu.make_async_copy(
                                pref_ql_hbm.at[slot_b],
                                S["prev_ql_v"].at[b_i],
                                S["pref_sems"].at[1],
                            ).start()

                    return None

                jax.lax.fori_loop(0, B_TILE, _start_one, None)

            def _wait_pref_all(with_ql: bool):
                """Drain hoisted pref_ids (/ pref_ql) DMAs with exact sparse-live parity."""

                def _wait_one(b_i, _):
                    gb = req_start + b_i

                    @pl.when(req_meta_s[gb, 3] != 0)
                    def _():
                        slot_b = req_meta_s[gb, 0]
                        pltpu.make_async_copy(
                            pref_ids_hbm.at[slot_b],
                            S["prev_ids_v"].at[b_i],
                            S["pref_sems"].at[0],
                        ).wait()
                        if with_ql:
                            pltpu.make_async_copy(
                                pref_ql_hbm.at[slot_b],
                                S["prev_ql_v"].at[b_i],
                                S["pref_sems"].at[1],
                            ).wait()

                    return None

                jax.lax.fori_loop(0, B_TILE, _wait_one, None)

            # -----------------------------------------------------------------
            # STAGE 1 & STAGE 2 (skipped when seed_only)
            # -----------------------------------------------------------------
            if not seed_only:
                if external_verify:
                    # External filtered verify already computed (bonus, accept_len)
                    # in req_meta_s[:, 6] and req_meta_s[:, 7]. Hoist live pref_ids
                    # reads ahead of Stage-2 weights and overlap Stage-2 DMAs.
                    if BS > 1:
                        _start_pref_all(with_ql=False)
                    pltpu.make_async_copy(
                        aux_hbm.at[pl.ds(row_start, R_CHUNK), pl.ds(0, HIDDEN)],
                        S["aux_v"].at[0],
                        S["aux_sems"].at[0],
                    ).start()
                    pltpu.make_async_copy(
                        aux_hbm.at[pl.ds(row_start, R_CHUNK), pl.ds(HIDDEN, HIDDEN)],
                        S["aux_v"].at[1],
                        S["aux_sems"].at[1],
                    ).start()
                    _start_draft_w(
                        0, w["wfc"].at[0], w["s_wfc"].at[0] if use_fp4 else None
                    )
                    _start_draft_w(
                        1, w["wfc"].at[1], w["s_wfc"].at[1] if use_fp4 else None
                    )
                    _start_draft_w(
                        2, w["wfc"].at[2], w["s_wfc"].at[2] if use_fp4 else None
                    )
                    if BS > 1:
                        _wait_pref_all(with_ql=False)

                    def _init_external_verify_req(b_i):
                        gb = req_start + b_i
                        slot_b = req_meta_s[gb, 0]
                        pos_b = req_meta_s[gb, 1]
                        live_b = req_meta_s[gb, 3] != 0
                        bon_b = jnp.clip(
                            req_meta_s[gb, 6], jnp.int32(0), jnp.int32(VOCAB_SIZE - 1)
                        )
                        accept_len = jnp.where(
                            live_b,
                            jnp.clip(req_meta_s[gb, 7], jnp.int32(1), jnp.int32(Q)),
                            jnp.int32(0),
                        )
                        n_acc = jnp.where(
                            live_b, accept_len - jnp.int32(1), jnp.int32(0)
                        )
                        prev_ids = (
                            S["prev_ids_v"][...] if BS == 1 else S["prev_ids_v"][b_i]
                        )
                        row7 = jnp.broadcast_to(
                            jnp.sum(
                                jnp.where(iota_8_col == 7, prev_ids, jnp.int32(0)),
                                axis=0,
                                keepdims=True,
                            ),
                            (8, 128),
                        )
                        dtok_col = jnp.zeros((8, 1), jnp.int32)
                        for r in range(GAMMA):
                            tk_r = jnp.sum(
                                jnp.where(iota_128 == r, row7, jnp.int32(0)),
                                axis=1,
                                keepdims=True,
                            )
                            dtok_col = jnp.where(iota_8_col == r, tk_r, dtok_col)
                        S["tmp_i32_v"][...] = jnp.broadcast_to(dtok_col, (8, 128))
                        cp_d = pltpu.make_async_copy(
                            S["tmp_i32_v"], S["tmp_i32_s"], msems.at[10]
                        )
                        cp_d.start()
                        cp_d.wait()

                        S["step_res_s"][b_i, 0] = n_acc
                        S["step_res_s"][b_i, 1] = bon_b
                        S["step_res_s"][b_i, 2] = accept_len
                        out_step[gb, 0] = n_acc
                        out_step[gb, 1] = bon_b
                        out_step[gb, 2] = accept_len
                        out_step[gb, 3] = pos_b + accept_len
                        for c_z in range(4, 8):
                            out_step[gb, c_z] = jnp.int32(0)
                        for r in range(Q):
                            if sim_mode == SIMULATE_FIXED:
                                tok_r = jnp.where(
                                    r <= n_acc,
                                    jnp.int32(SIMULATED_TOKEN),
                                    jnp.int32(-1),
                                )
                            else:
                                d_r = (
                                    S["tmp_i32_s"][r, 0] if r < GAMMA else jnp.int32(-1)
                                )
                                tok_r = jnp.where(
                                    r < n_acc,
                                    d_r,
                                    jnp.where(r == n_acc, bon_b, jnp.int32(-1)),
                                )
                            out_step[gb, 8 + r] = jnp.where(
                                live_b, tok_r, jnp.int32(-1)
                            )
                        for c_z in range(8 + Q, 16):
                            out_step[gb, c_z] = jnp.int32(0)

                    if B_TILE == 1:
                        _init_external_verify_req(jnp.int32(0))
                    else:
                        jax.lax.fori_loop(
                            0,
                            B_TILE,
                            lambda b_i, _: _init_external_verify_req(b_i),
                            None,
                        )
                else:
                    if N_GROUPS > 1:
                        c_th = pltpu.make_async_copy(
                            thid_hbm.at[pl.ds(row_start, R_CHUNK), :],
                            S["thid_v"],
                            msems.at[6],
                        )
                        c_th.start()
                        if bf16_tlm:
                            lm_bf32_g = w["lm_bf16"].bitcast(jnp.uint32)
                            _start_w(0, lm_bf32_g.at[0, 0])
                            _start_w(1, lm_bf32_g.at[0, 1])
                        else:
                            lm_f8_g = w["lm_fp8"].bitcast(jnp.uint32)
                            _start_w(0, lm_f8_g.at[0])
                            if LM_CHUNKS > 1:
                                _start_w(1, lm_f8_g.at[1])
                        c_th.wait()

                    if not sampled:
                        # --- Greedy Target LM Head ---
                        if bf16_tlm:
                            lm_bf32 = w["lm_bf16"].bitcast(jnp.uint32)

                            def _tlm_g_bf16(c, carry):
                                bv, bi = carry
                                b_s = jnp.bitwise_and(c, 1) * 2
                                nb_s = 2 - b_s
                                pltpu.make_async_copy(
                                    lm_bf32.at[c, 0], w_ring.at[b_s], w_sems.at[b_s]
                                ).wait()

                                @pl.when(c + 1 < LM_CHUNKS)
                                def _():
                                    _start_w(nb_s, lm_bf32.at[c + 1, 0])

                                acc0 = _dot_bf16_half_ref(
                                    S["thid_v"], b_s, 4096, 1024, x_col_off=0
                                )
                                pltpu.make_async_copy(
                                    lm_bf32.at[c, 1],
                                    w_ring.at[b_s + 1],
                                    w_sems.at[b_s + 1],
                                ).wait()

                                @pl.when(c + 1 < LM_CHUNKS)
                                def _():
                                    _start_w(nb_s + 1, lm_bf32.at[c + 1, 1])

                                logits = acc0 + _dot_bf16_half_ref(
                                    S["thid_v"], b_s + 1, 4096, 1024, x_col_off=4096
                                )
                                logits = jnp.where(
                                    (c * LM_TILE_COLS + iota_1024) < num_org_vocab,
                                    logits,
                                    jnp.float32(-1e30),
                                )
                                m = jnp.max(logits, axis=1, keepdims=True)
                                idx = (
                                    jnp.min(
                                        jnp.where(
                                            logits == m, iota_1024, jnp.int32(1024)
                                        ),
                                        axis=1,
                                        keepdims=True,
                                    )
                                    + c * LM_TILE_COLS
                                )
                                m_b = jnp.broadcast_to(m, (R_CHUNK, 128))
                                i_b = jnp.broadcast_to(idx, (R_CHUNK, 128))
                                take = (m_b > bv) | ((m_b == bv) & (i_b < bi))
                                return (
                                    jnp.where(take, m_b, bv),
                                    jnp.where(take, i_b, bi),
                                )

                            best_v, best_i = jax.lax.fori_loop(
                                0,
                                LM_CHUNKS,
                                _tlm_g_bf16,
                                (
                                    jnp.full((R_CHUNK, 128), jnp.float32(-1e30)),
                                    jnp.zeros((R_CHUNK, 128), jnp.int32),
                                ),
                            )
                        else:
                            lm_f8_32 = w["lm_fp8"].bitcast(jnp.uint32)

                            def _tlm_g_fp8(c, carry):
                                bv, bi = carry
                                s = jnp.bitwise_and(c, 3)
                                ns = jnp.bitwise_and(c + 2, 3)

                                @pl.when(c + 2 < LM_CHUNKS)
                                def _():
                                    _start_w(ns, lm_f8_32.at[c + 2])

                                pltpu.make_async_copy(
                                    lm_f8_32.at[c], w_ring.at[s], w_sems.at[s]
                                ).wait()
                                logits = _dot_fp8_ref(
                                    S["thid_v"], s, HIDDEN, 1024, _lm_sc_dyn(c)
                                )
                                logits = jnp.where(
                                    (c * LM_TILE_COLS + iota_1024) < num_org_vocab,
                                    logits,
                                    jnp.float32(-1e30),
                                )
                                m = jnp.max(logits, axis=1, keepdims=True)
                                idx = (
                                    jnp.min(
                                        jnp.where(
                                            logits == m, iota_1024, jnp.int32(1024)
                                        ),
                                        axis=1,
                                        keepdims=True,
                                    )
                                    + c * LM_TILE_COLS
                                )
                                m_b = jnp.broadcast_to(m, (R_CHUNK, 128))
                                i_b = jnp.broadcast_to(idx, (R_CHUNK, 128))
                                take = (m_b > bv) | ((m_b == bv) & (i_b < bi))
                                return (
                                    jnp.where(take, m_b, bv),
                                    jnp.where(take, i_b, bi),
                                )

                            best_v, best_i = jax.lax.fori_loop(
                                0,
                                LM_CHUNKS,
                                _tlm_g_fp8,
                                (
                                    jnp.full((R_CHUNK, 128), jnp.float32(-1e30)),
                                    jnp.zeros((R_CHUNK, 128), jnp.int32),
                                ),
                            )

                        # Queue all live pref_ids HBM reads AHEAD of Stage-2 weights, and
                        # launch compact aux_cp0..1 (2 MiB) ahead of fc_h0..2 (24 MiB) so
                        # s2_ctx_fc k=0 never stalls behind fc_h1..2 in the HBM FIFO.
                        if BS > 1:
                            _start_pref_all(with_ql=False)

                        pltpu.make_async_copy(
                            aux_hbm.at[pl.ds(row_start, R_CHUNK), pl.ds(0, HIDDEN)],
                            S["aux_v"].at[0],
                            S["aux_sems"].at[0],
                        ).start()
                        pltpu.make_async_copy(
                            aux_hbm.at[
                                pl.ds(row_start, R_CHUNK), pl.ds(HIDDEN, HIDDEN)
                            ],
                            S["aux_v"].at[1],
                            S["aux_sems"].at[1],
                        ).start()
                        _start_draft_w(
                            0, w["wfc"].at[0], w["s_wfc"].at[0] if use_fp4 else None
                        )
                        _start_draft_w(
                            1, w["wfc"].at[1], w["s_wfc"].at[1] if use_fp4 else None
                        )
                        _start_draft_w(
                            2, w["wfc"].at[2], w["s_wfc"].at[2] if use_fp4 else None
                        )

                        g_local_i = best_i + vocab_start
                        v_u32 = jax.lax.bitcast_convert_type(best_v, jnp.uint32)
                        i_u32 = jax.lax.bitcast_convert_type(g_local_i, jnp.uint32)
                        pack_tile = jnp.where(
                            iota_128 == 0,
                            v_u32,
                            jnp.where(iota_128 == 1, i_u32, jnp.uint32(0)),
                        )
                        meta_cps = _ag_meta(0, pack_tile, R_CHUNK)

                        g_v = jnp.full((R_CHUNK, 1), jnp.float32(-1e30))
                        g_i = jnp.zeros((R_CHUNK, 1), jnp.int32)
                        for r in range(TP):
                            tile = S["pad_meta"][0, r, pl.ds(0, R_CHUNK)]
                            rv = jnp.sum(
                                jnp.where(
                                    iota_128 == 0,
                                    jax.lax.bitcast_convert_type(tile, jnp.float32),
                                    jnp.float32(0.0),
                                ),
                                axis=1,
                                keepdims=True,
                            )
                            ri = jnp.sum(
                                jnp.where(
                                    iota_128 == 1,
                                    jax.lax.bitcast_convert_type(tile, jnp.int32),
                                    jnp.int32(0),
                                ),
                                axis=1,
                                keepdims=True,
                            )
                            take = (rv > g_v) | ((rv == g_v) & (ri < g_i))
                            g_v = jnp.where(take, rv, g_v)
                            g_i = jnp.where(take, ri, g_i)
                        # Defer outbound meta send drain until right before s4_ag (~500 us later).
                        pending_s1_meta_cps = meta_cps

                        S["topk_i"][pl.ds(0, R_CHUNK)] = jnp.broadcast_to(
                            g_i, (R_CHUNK, 128)
                        )
                        if BS > 1:
                            _wait_pref_all(with_ql=False)

                        def _verify_greedy_bs1():
                            gb = req_start
                            pos_b = req_meta_s[gb, 1]
                            live_b = req_meta_s[gb, 3] != 0
                            t_ids_b = S["topk_i"][pl.ds(0, 8), :]
                            prev_ids_b = S["prev_ids_v"][...]
                            row7_b = jnp.broadcast_to(
                                jnp.sum(
                                    jnp.where(
                                        iota_8_col == 7, prev_ids_b, jnp.int32(0)
                                    ),
                                    axis=0,
                                    keepdims=True,
                                ),
                                (8, 128),
                            )
                            dtok_col = jnp.zeros((8, 1), jnp.int32)
                            for r in range(GAMMA):
                                tk_r = jnp.sum(
                                    jnp.where(iota_128 == r, row7_b, jnp.int32(0)),
                                    axis=1,
                                    keepdims=True,
                                )
                                dtok_col = jnp.where(iota_8_col == r, tk_r, dtok_col)
                            S["tmp_i32_v"][...] = jnp.where(
                                iota_128 == 0,
                                t_ids_b,
                                jnp.where(iota_128 == 1, dtok_col, jnp.int32(0)),
                            )
                            cp_sm = pltpu.make_async_copy(
                                S["tmp_i32_v"], S["tmp_i32_s"], msems.at[10]
                            )
                            cp_sm.start()
                            cp_sm.wait()

                            n_acc = jnp.int32(0)
                            all_m = jnp.bool_(True)
                            for r in range(GAMMA):
                                m_r = all_m & (
                                    S["tmp_i32_s"][r, 1] == S["tmp_i32_s"][r, 0]
                                )
                                n_acc = jnp.where(m_r, n_acc + jnp.int32(1), n_acc)
                                all_m = m_r
                            bonus = S["tmp_i32_s"][n_acc, 0]

                            if sim_mode == SIMULATE_FIXED:
                                sim_n = jnp.clip(
                                    req_meta_s[gb, 7] - jnp.int32(1),
                                    jnp.int32(0),
                                    jnp.int32(GAMMA),
                                )
                                n_acc = jnp.where(live_b, sim_n, jnp.int32(0))
                                bonus = jnp.int32(SIMULATED_TOKEN)
                            elif sim_mode == SIMULATE_REAL_DRAFT:
                                sim_n = jnp.clip(
                                    req_meta_s[gb, 7] - jnp.int32(1),
                                    jnp.int32(0),
                                    jnp.int32(GAMMA),
                                )
                                n_acc = jnp.where(live_b, sim_n, jnp.int32(0))
                                bonus = S["tmp_i32_s"][n_acc, 0]

                            n_acc = jnp.where(live_b, n_acc, jnp.int32(0))
                            accept_len = jnp.where(
                                live_b, n_acc + jnp.int32(1), jnp.int32(0)
                            )
                            S["step_res_s"][0, 0] = n_acc
                            S["step_res_s"][0, 1] = bonus
                            S["step_res_s"][0, 2] = accept_len
                            out_step[gb, 0] = n_acc
                            out_step[gb, 1] = bonus
                            out_step[gb, 2] = accept_len
                            out_step[gb, 3] = pos_b + accept_len
                            for c_z in range(4, 8):
                                out_step[gb, c_z] = jnp.int32(0)
                            for r in range(Q):
                                if sim_mode == SIMULATE_FIXED:
                                    tok_r = jnp.where(
                                        r <= n_acc,
                                        jnp.int32(SIMULATED_TOKEN),
                                        jnp.int32(-1),
                                    )
                                else:
                                    d_r = (
                                        S["tmp_i32_s"][r, 1]
                                        if r < GAMMA
                                        else jnp.int32(-1)
                                    )
                                    tok_r = jnp.where(
                                        r < n_acc,
                                        d_r,
                                        jnp.where(r == n_acc, bonus, jnp.int32(-1)),
                                    )
                                out_step[gb, 8 + r] = jnp.where(
                                    live_b, tok_r, jnp.int32(-1)
                                )
                            for c_z in range(8 + Q, 16):
                                out_step[gb, c_z] = jnp.int32(0)

                        def _verify_greedy_batched():
                            # Pass 1 (VPU): compute (n_acc, bonus, dtok[0..GAMMA-1]) for all
                            # live requests into a single (8, 128) tile -> 1 VMEM->SMEM bridge.
                            def _vpu_step(b_i, pack):
                                gb = req_start + b_i
                                live_b = req_meta_s[gb, 3] != 0

                                def _do_vpu(p):
                                    r0 = b_i * Q
                                    base = _align_down_pow2(r0, 8)
                                    t_ids_b = _extract_rows_from_16(
                                        S["topk_i"][pl.ds(base, 16), :], r0 & 7, Q
                                    )
                                    prev_ids_b = S["prev_ids_v"][b_i]
                                    row7_b = jnp.broadcast_to(
                                        jnp.sum(
                                            jnp.where(
                                                iota_8_col == 7,
                                                prev_ids_b,
                                                jnp.int32(0),
                                            ),
                                            axis=0,
                                            keepdims=True,
                                        ),
                                        (8, 128),
                                    )
                                    dtok_col = jnp.zeros((8, 1), jnp.int32)
                                    for r in range(GAMMA):
                                        tk_r = jnp.sum(
                                            jnp.where(
                                                iota_128 == r, row7_b, jnp.int32(0)
                                            ),
                                            axis=1,
                                            keepdims=True,
                                        )
                                        dtok_col = jnp.where(
                                            iota_8_col == r, tk_r, dtok_col
                                        )
                                    target_argmax_col = jnp.sum(
                                        jnp.where(iota_128 == 0, t_ids_b, jnp.int32(0)),
                                        axis=1,
                                        keepdims=True,
                                    )
                                    verify_mask = iota_8_col < GAMMA
                                    greedy_ok = (
                                        dtok_col == target_argmax_col
                                    ) & verify_mask
                                    n_acc_v = jnp.min(
                                        jnp.where(
                                            verify_mask & (~greedy_ok),
                                            iota_8_col,
                                            jnp.int32(GAMMA),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    bonus_v = jnp.sum(
                                        jnp.where(
                                            iota_8_col == n_acc_v,
                                            target_argmax_col,
                                            jnp.int32(0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    if sim_mode == SIMULATE_FIXED:
                                        sim_n = jnp.clip(
                                            req_meta_s[gb, 7] - jnp.int32(1),
                                            jnp.int32(0),
                                            jnp.int32(GAMMA),
                                        )
                                        n_acc_v = jnp.broadcast_to(sim_n, (1, 1))
                                        bonus_v = jnp.broadcast_to(
                                            jnp.int32(SIMULATED_TOKEN), (1, 1)
                                        )
                                    elif sim_mode == SIMULATE_REAL_DRAFT:
                                        sim_n = jnp.clip(
                                            req_meta_s[gb, 7] - jnp.int32(1),
                                            jnp.int32(0),
                                            jnp.int32(GAMMA),
                                        )
                                        n_acc_v = jnp.broadcast_to(sim_n, (1, 1))
                                        bonus_v = jnp.sum(
                                            jnp.where(
                                                iota_8_col == sim_n,
                                                target_argmax_col,
                                                jnp.int32(0),
                                            ),
                                            axis=0,
                                            keepdims=True,
                                        )
                                    col_meta = jnp.where(
                                        iota_8_col == 0,
                                        jnp.broadcast_to(n_acc_v, (8, 128)),
                                        jnp.broadcast_to(bonus_v, (8, 128)),
                                    )
                                    c0 = b_i * jnp.int32(2)
                                    return jnp.where(
                                        iota_128 == c0,
                                        col_meta,
                                        jnp.where(
                                            iota_128 == (c0 + jnp.int32(1)), dtok_col, p
                                        ),
                                    )

                                return jax.lax.cond(live_b, _do_vpu, lambda p: p, pack)

                            verify_pack = jax.lax.fori_loop(
                                0, B_TILE, _vpu_step, jnp.zeros((8, 128), jnp.int32)
                            )
                            S["tmp_i32_v"][...] = verify_pack
                            cp_sm = pltpu.make_async_copy(
                                S["tmp_i32_v"], S["tmp_i32_s"], msems.at[10]
                            )
                            cp_sm.start()
                            cp_sm.wait()

                            # Pass 2 (SMEM): scatter step_res_s and out_step without stalls.
                            def _smem_step(b_i, _):
                                gb = req_start + b_i
                                pos_b = req_meta_s[gb, 1]
                                live_b = req_meta_s[gb, 3] != 0
                                c0 = b_i * jnp.int32(2)
                                n_acc = jnp.where(
                                    live_b, S["tmp_i32_s"][0, c0], jnp.int32(0)
                                )
                                bonus = jnp.where(
                                    live_b, S["tmp_i32_s"][1, c0], jnp.int32(0)
                                )
                                accept_len = jnp.where(
                                    live_b, n_acc + jnp.int32(1), jnp.int32(0)
                                )
                                S["step_res_s"][b_i, 0] = n_acc
                                S["step_res_s"][b_i, 1] = bonus
                                S["step_res_s"][b_i, 2] = accept_len
                                out_step[gb, 0] = n_acc
                                out_step[gb, 1] = bonus
                                out_step[gb, 2] = accept_len
                                out_step[gb, 3] = pos_b + accept_len
                                for c_z in range(4, 8):
                                    out_step[gb, c_z] = jnp.int32(0)
                                for r in range(Q):
                                    if sim_mode == SIMULATE_FIXED:
                                        tok_r = jnp.where(
                                            r <= n_acc,
                                            jnp.int32(SIMULATED_TOKEN),
                                            jnp.int32(-1),
                                        )
                                    else:
                                        d_r = (
                                            S["tmp_i32_s"][r, c0 + jnp.int32(1)]
                                            if r < GAMMA
                                            else jnp.int32(-1)
                                        )
                                        tok_r = jnp.where(
                                            r < n_acc,
                                            d_r,
                                            jnp.where(r == n_acc, bonus, jnp.int32(-1)),
                                        )
                                    out_step[gb, 8 + r] = jnp.where(
                                        live_b, tok_r, jnp.int32(-1)
                                    )
                                for c_z in range(8 + Q, 16):
                                    out_step[gb, c_z] = jnp.int32(0)
                                return None

                            jax.lax.fori_loop(0, B_TILE, _smem_step, None)

                        with _scope("s1_verify"):
                            if B_TILE == 1:
                                _verify_greedy_bs1()
                            else:
                                _verify_greedy_batched()

                    else:
                        # --- Stochastic Target LM Head + Exact Top-64 + Verify ---
                        if bf16_tlm:
                            lm_bf32 = w["lm_bf16"].bitcast(jnp.uint32)

                            def _tlm_s_bf16(c, state):
                                b_s = jnp.bitwise_and(c, 1) * 2
                                nb_s = 2 - b_s
                                pltpu.make_async_copy(
                                    lm_bf32.at[c, 0], w_ring.at[b_s], w_sems.at[b_s]
                                ).wait()

                                @pl.when(c + 1 < LM_CHUNKS)
                                def _():
                                    _start_w(nb_s, lm_bf32.at[c + 1, 0])

                                acc0 = _dot_bf16_half_ref(
                                    S["thid_v"], b_s, 4096, 1024, x_col_off=0
                                )
                                pltpu.make_async_copy(
                                    lm_bf32.at[c, 1],
                                    w_ring.at[b_s + 1],
                                    w_sems.at[b_s + 1],
                                ).wait()

                                @pl.when(c + 1 < LM_CHUNKS)
                                def _():
                                    _start_w(nb_s + 1, lm_bf32.at[c + 1, 1])

                                logits = acc0 + _dot_bf16_half_ref(
                                    S["thid_v"], b_s + 1, 4096, 1024, x_col_off=4096
                                )
                                valid = q_row_mask & (
                                    (c * LM_TILE_COLS + iota_1024) < num_org_vocab
                                )
                                logits = jnp.where(valid, logits, jnp.float32(-1e30))
                                return _lane_topm_update(
                                    logits, state, c, c * LM_TILE_COLS, R_CHUNK, 5
                                )

                            t64_state = jax.lax.fori_loop(
                                0, LM_CHUNKS, _tlm_s_bf16, _lane_topm_init(R_CHUNK, 5)
                            )
                        else:
                            lm_f8_32 = w["lm_fp8"].bitcast(jnp.uint32)

                            def _tlm_s_fp8(c, state):
                                s = jnp.bitwise_and(c, 3)
                                ns = jnp.bitwise_and(c + 2, 3)

                                @pl.when(c + 2 < LM_CHUNKS)
                                def _():
                                    _start_w(ns, lm_f8_32.at[c + 2])

                                pltpu.make_async_copy(
                                    lm_f8_32.at[c], w_ring.at[s], w_sems.at[s]
                                ).wait()
                                logits = _dot_fp8_ref(
                                    S["thid_v"], s, HIDDEN, 1024, _lm_sc_dyn(c)
                                )
                                valid = q_row_mask & (
                                    (c * LM_TILE_COLS + iota_1024) < num_org_vocab
                                )
                                logits = jnp.where(valid, logits, jnp.float32(-1e30))
                                return _lane_topm_update(
                                    logits, state, c, c * LM_TILE_COLS, R_CHUNK, 5
                                )

                            with _scope("s1_tlm"):
                                t64_state = jax.lax.fori_loop(
                                    0,
                                    LM_CHUNKS,
                                    _tlm_s_fp8,
                                    _lane_topm_init(R_CHUNK, 5),
                                )

                        # At bs == 1, logits_v backs any overflow rescan so w_ring is immediately
                        # free for Stage 2 prefetch; at bs > 1, certify globally first so w_ring
                        # stays free if the ~5e-6 global overflow re-stream triggers.
                        if BS == 1:
                            pltpu.make_async_copy(
                                aux_hbm.at[pl.ds(row_start, R_CHUNK), pl.ds(0, HIDDEN)],
                                S["aux_v"].at[0],
                                S["aux_sems"].at[0],
                            ).start()
                            pltpu.make_async_copy(
                                aux_hbm.at[
                                    pl.ds(row_start, R_CHUNK), pl.ds(HIDDEN, HIDDEN)
                                ],
                                S["aux_v"].at[1],
                                S["aux_sems"].at[1],
                            ).start()
                            _start_draft_w(
                                0, w["wfc"].at[0], w["s_wfc"].at[0] if use_fp4 else None
                            )
                            _start_draft_w(
                                1, w["wfc"].at[1], w["s_wfc"].at[1] if use_fp4 else None
                            )
                            _start_draft_w(
                                2, w["wfc"].at[2], w["s_wfc"].at[2] if use_fp4 else None
                            )

                        # Global-threshold Top-64 certificate (0 extra collective bytes / VMEM):
                        # Pack each rank's per-row max discarded logit (max_lane v_next) into
                        # unused column 64 of the sorted local Top-64 scores before _ag_meta.
                        # After the 7-merge global Bitonic tree, compare max_rank(v_next)
                        # against the global 64th raw score tau_g on live rows only. Every rank
                        # observes the identical rv/g_top_v_all and takes the ~5e-6 exact
                        # fallback branch in lockstep if any rank could have missed a global
                        # Top-64 entry (including ties via >=).
                        # Hoist all live pref_ids & pref_ql HBM reads into prev_*_v[0..B_TILE-1]
                        # during idle HBM across s1_fin + s1_ag + s1_bitonic (before wfc[0..2]).
                        if BS > 1:
                            _start_pref_all(with_ql=True)

                        with _scope("s1_fin"):
                            top64_v_l, top64_i_l, v_next_l = _lane_topm_merge_local(
                                t64_state
                            )
                            v_next_row_max = jnp.max(v_next_l, axis=1, keepdims=True)
                            top64_v_pack = jnp.where(
                                iota_128 == TARGET_CANDIDATES, v_next_row_max, top64_v_l
                            )
                            g64_i_l = top64_i_l + vocab_start

                        with _scope("s1_ag"):
                            s1_ag_cps = _ag_meta_pair(
                                jax.lax.bitcast_convert_type(top64_v_pack, jnp.uint32),
                                jax.lax.bitcast_convert_type(g64_i_l, jnp.uint32),
                                R_CHUNK,
                            )
                            rv = [
                                jax.lax.bitcast_convert_type(
                                    S["pad_meta"][0, r, pl.ds(0, R_CHUNK)], jnp.float32
                                )
                                for r in range(TP)
                            ]
                            ri = [
                                jax.lax.bitcast_convert_type(
                                    S["pad_meta"][1, r, pl.ds(0, R_CHUNK)], jnp.int32
                                )
                                for r in range(TP)
                            ]

                        with _scope("s1_bitonic"):
                            v_next_global = jnp.full((R_CHUNK, 1), jnp.float32(-1e30))
                            for r in range(TP):
                                vn_r = jnp.max(
                                    jnp.where(
                                        iota_128 == TARGET_CANDIDATES,
                                        rv[r],
                                        jnp.float32(-1e30),
                                    ),
                                    axis=1,
                                    keepdims=True,
                                )
                                v_next_global = jnp.maximum(v_next_global, vn_r)
                            g_top_v_raw, g_top_i_raw = _merge_8_top64(rv, ri)
                            tau_g = jnp.max(
                                jnp.where(
                                    iota_128 == (TARGET_CANDIDATES - 1),
                                    g_top_v_raw,
                                    jnp.float32(-1e30),
                                ),
                                axis=1,
                                keepdims=True,
                            )
                            ovf_global = jnp.max(
                                (
                                    q_row_mask
                                    & (v_next_global >= tau_g)
                                    & (v_next_global > jnp.float32(-1e29))
                                ).astype(jnp.int32)
                            )
                            S["topk_v"][pl.ds(0, R_CHUNK)] = g_top_v_raw
                            S["topk_i"][pl.ds(0, R_CHUNK)] = g_top_i_raw
                            S["tmp_i32_v"][...] = jnp.broadcast_to(ovf_global, (8, 128))
                            cp_ovf = pltpu.make_async_copy(
                                S["tmp_i32_v"], S["tmp_i32_s"], msems.at[10]
                            )
                            cp_ovf.start()
                            cp_ovf.wait()

                        # Defer s1_ag outbound send drain out of the hot path (~8-9 us saved):
                        # if cold s1_fb triggers, it drains s1_ag_cps before reusing pad_meta
                        # and leaves ex_cps (same semaphores & byte counts) pending so the
                        # single drain before s4_ag (~500 us later) is balanced on both arms.
                        pending_s1_meta_cps = s1_ag_cps

                        @pl.when(S["tmp_i32_s"][0, 0] != 0)
                        def _s1_global_exact_fallback():
                            with _scope("s1_fb"):
                                for cp in s1_ag_cps:
                                    cp.wait_send()
                                # Rendezvous before reusing pad_meta so no rank overwrites
                                # a slower peer's first-AG pad_meta read.
                                _entry_barrier()
                                _exact_rescan_local(
                                    q_row_mask,
                                    R_CHUNK,
                                    S["thid_v"],
                                    "bf16" if bf16_tlm else "fp8",
                                    is_ref=True,
                                )
                                ex_v_l = S["topk_v"][pl.ds(0, R_CHUNK)]
                                ex_i_l = S["topk_i"][pl.ds(0, R_CHUNK)] + vocab_start
                                _ag_meta_pair(
                                    jax.lax.bitcast_convert_type(ex_v_l, jnp.uint32),
                                    jax.lax.bitcast_convert_type(ex_i_l, jnp.uint32),
                                    R_CHUNK,
                                )
                                # Rolled 8-rank merge on the cold overflow path cuts
                                # ~4K static IMEM bundles with zero fast-path impact
                                # and exact same descending Top-64 (tie-break: min idx).
                                ex_gv0 = jax.lax.bitcast_convert_type(
                                    S["pad_meta"][0, 0, pl.ds(0, R_CHUNK)], jnp.float32
                                )
                                ex_gi0 = jax.lax.bitcast_convert_type(
                                    S["pad_meta"][1, 0, pl.ds(0, R_CHUNK)], jnp.int32
                                )

                                def _merge_r_fb(r, carry):
                                    gv_c, gi_c = carry
                                    rv_r = jax.lax.bitcast_convert_type(
                                        S["pad_meta"][0, r, pl.ds(0, R_CHUNK)],
                                        jnp.float32,
                                    )
                                    ri_r = jax.lax.bitcast_convert_type(
                                        S["pad_meta"][1, r, pl.ds(0, R_CHUNK)],
                                        jnp.int32,
                                    )
                                    rev_v, rev_i = _reverse_64_to_hi(rv_r, ri_r)
                                    return _bitonic_merge_top64(
                                        gv_c, gi_c, rev_v, rev_i, out_asc=False
                                    )

                                ex_gv, ex_gi = jax.lax.fori_loop(
                                    1, TP, _merge_r_fb, (ex_gv0, ex_gi0)
                                )
                                S["topk_v"][pl.ds(0, R_CHUNK)] = ex_gv
                                S["topk_i"][pl.ds(0, R_CHUNK)] = ex_gi

                        # Drain pref_ids/pref_ql (started before s1_fin) BEFORE queueing
                        # Stage-2 DMAs, and start compact aux_cp0..1 (2 MiB) ahead of
                        # fc_h0..2 (24 MiB) to avoid HBM HoL stalls.
                        if BS > 1:
                            _wait_pref_all(with_ql=True)
                            pltpu.make_async_copy(
                                aux_hbm.at[pl.ds(row_start, R_CHUNK), pl.ds(0, HIDDEN)],
                                S["aux_v"].at[0],
                                S["aux_sems"].at[0],
                            ).start()
                            pltpu.make_async_copy(
                                aux_hbm.at[
                                    pl.ds(row_start, R_CHUNK), pl.ds(HIDDEN, HIDDEN)
                                ],
                                S["aux_v"].at[1],
                                S["aux_sems"].at[1],
                            ).start()
                            _start_draft_w(
                                0, w["wfc"].at[0], w["s_wfc"].at[0] if use_fp4 else None
                            )
                            _start_draft_w(
                                1, w["wfc"].at[1], w["s_wfc"].at[1] if use_fp4 else None
                            )
                            _start_draft_w(
                                2, w["wfc"].at[2], w["s_wfc"].at[2] if use_fp4 else None
                            )

                        # Apply monotonic target scaling/softcap once to the surviving Top-64.
                        g_top_v_all = _scale_logits(
                            S["topk_v"][pl.ds(0, R_CHUNK)],
                            cfg.target_output_mult,
                            cfg.target_softcap,
                        )
                        g_top_i_all = S["topk_i"][pl.ds(0, R_CHUNK)]
                        S["topk_v"][pl.ds(0, R_CHUNK)] = g_top_v_all

                        def _verify_sampled_vpu_core(b_i):
                            gb = req_start + b_i
                            top_k_b = req_meta_s[gb, 4]
                            temp_b = jnp.maximum(
                                jax.lax.bitcast_convert_type(
                                    req_meta_s[gb, 5], jnp.float32
                                ),
                                jnp.float32(1e-5),
                            )
                            is_greedy_b = top_k_b <= jnp.int32(1)

                            if BS == 1:
                                g_top_v = g_top_v_all
                                g_top_i = g_top_i_all
                            else:
                                r0 = b_i * Q
                                base = _align_down_pow2(r0, 8)
                                off = r0 & 7
                                g_top_v = _extract_rows_from_16(
                                    S["topk_v"][pl.ds(base, 16), :], off, Q
                                )
                                g_top_i = _extract_rows_from_16(
                                    S["topk_i"][pl.ds(base, 16), :], off, Q
                                )

                            kept = iota_128 < jnp.minimum(
                                top_k_b, jnp.int32(TARGET_CANDIDATES)
                            )
                            p_raw = jnp.where(
                                kept, g_top_v / temp_b, jnp.float32(-1e30)
                            )
                            p_max = jnp.max(p_raw, axis=1, keepdims=True)
                            p_exp = jnp.where(
                                kept, jnp.exp(p_raw - p_max), jnp.float32(0.0)
                            )
                            p = p_exp / jnp.maximum(
                                jnp.sum(p_exp, axis=1, keepdims=True),
                                jnp.float32(1e-30),
                            )

                            q_kept = iota_128 < SEL_TOPK
                            prev_ids = (
                                S["prev_ids_v"][...]
                                if BS == 1
                                else S["prev_ids_v"][b_i]
                            )
                            prev_ql = (
                                S["prev_ql_v"][...] if BS == 1 else S["prev_ql_v"][b_i]
                            )
                            q_raw = jnp.where(
                                q_kept, prev_ql / temp_b, jnp.float32(-1e30)
                            )
                            q_max = jnp.max(q_raw, axis=1, keepdims=True)
                            q_exp = jnp.where(
                                q_kept, jnp.exp(q_raw - q_max), jnp.float32(0.0)
                            )
                            q_prob = q_exp / jnp.maximum(
                                jnp.sum(q_exp, axis=1, keepdims=True),
                                jnp.float32(1e-30),
                            )

                            row7 = jnp.broadcast_to(
                                jnp.sum(
                                    jnp.where(iota_8_col == 7, prev_ids, jnp.int32(0)),
                                    axis=0,
                                    keepdims=True,
                                ),
                                (8, 128),
                            )
                            dtok_col = jnp.zeros((8, 1), jnp.int32)
                            for r in range(GAMMA):
                                tk_r = jnp.sum(
                                    jnp.where(iota_128 == r, row7, jnp.int32(0)),
                                    axis=1,
                                    keepdims=True,
                                )
                                dtok_col = jnp.where(iota_8_col == r, tk_r, dtok_col)

                            target_argmax_col = jnp.sum(
                                jnp.where(iota_128 == 0, g_top_i, jnp.int32(0)),
                                axis=1,
                                keepdims=True,
                            )
                            p_draft = jnp.sum(
                                jnp.where(
                                    (g_top_i == dtok_col) & kept, p, jnp.float32(0.0)
                                ),
                                axis=1,
                                keepdims=True,
                            )
                            q_draft = jnp.sum(
                                jnp.where(
                                    (prev_ids == dtok_col) & q_kept,
                                    q_prob,
                                    jnp.float32(0.0),
                                ),
                                axis=1,
                                keepdims=True,
                            )
                            u_acc = hash_uniforms_u32(
                                rng_step,
                                STREAM_ACCEPT,
                                (gb * jnp.int32(GAMMA) + iota_8_col).astype(jnp.uint32),
                            )
                            verify_mask = iota_8_col < GAMMA
                            greedy_ok = (dtok_col == target_argmax_col) & verify_mask

                            if block_ver:
                                # Exact Sun et al. 2024 Algorithm 2 matching spec_ops._block_verify_candidates.
                                tiny = jnp.float32(_F32_TINY)
                                ratio = p_draft / jnp.maximum(q_draft, tiny)
                                prefix = jnp.ones((8, 1), jnp.float32)
                                r_col = jnp.zeros((8, 1), jnp.float32)
                                for slot in range(GAMMA):
                                    ratio_s = jnp.sum(
                                        jnp.where(
                                            iota_8_col == slot, ratio, jnp.float32(0.0)
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    prefix = jnp.minimum(
                                        prefix * ratio_s, jnp.float32(1.0)
                                    )
                                    r_col = jnp.where(iota_8_col == slot, prefix, r_col)

                                q_on_rows = jnp.zeros((8, 128), jnp.float32)
                                cand_mask = iota_128 < TARGET_CANDIDATES
                                for j in range(SEL_TOPK):
                                    qj_val = jnp.sum(
                                        jnp.where(
                                            iota_128 == j, q_prob, jnp.float32(0.0)
                                        ),
                                        axis=1,
                                        keepdims=True,
                                    )
                                    qj_id = jnp.sum(
                                        jnp.where(
                                            iota_128 == j, prev_ids, jnp.int32(0)
                                        ),
                                        axis=1,
                                        keepdims=True,
                                    )
                                    q_on_rows = q_on_rows + jnp.where(
                                        cand_mask & (g_top_i == qj_id),
                                        qj_val,
                                        jnp.float32(0.0),
                                    )
                                p_next = jnp.concatenate(
                                    [p[1:], jnp.zeros((1, 128), jnp.float32)], axis=0
                                )
                                q_next = jnp.concatenate(
                                    [q_on_rows[1:], jnp.zeros((1, 128), jnp.float32)],
                                    axis=0,
                                )
                                mass_raw = jnp.sum(
                                    jnp.where(
                                        cand_mask,
                                        jnp.maximum(
                                            r_col * p_next - q_next, jnp.float32(0.0)
                                        ),
                                        jnp.float32(0.0),
                                    ),
                                    axis=1,
                                    keepdims=True,
                                )
                                mass = jnp.where(
                                    iota_8_col < (GAMMA - 1), mass_raw, jnp.float32(0.0)
                                )
                                lengths = iota_8_col + jnp.int32(1)
                                h_prob = mass / jnp.maximum(
                                    mass + jnp.float32(1.0) - r_col, tiny
                                )
                                exact_h = (
                                    (lengths == GAMMA)
                                    | (r_col <= jnp.float32(0.0))
                                    | (r_col >= jnp.float32(1.0))
                                )
                                h_prob = jnp.where(exact_h, r_col, h_prob)
                                bv_ok = (u_acc < h_prob) & verify_mask
                                tau_v = jnp.max(
                                    jnp.where(bv_ok, lengths, jnp.int32(0)),
                                    axis=0,
                                    keepdims=True,
                                )
                                r_tau_v = jnp.where(
                                    tau_v > 0,
                                    jnp.sum(
                                        jnp.where(
                                            iota_8_col
                                            == jnp.maximum(
                                                tau_v - jnp.int32(1), jnp.int32(0)
                                            ),
                                            r_col,
                                            jnp.float32(0.0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    ),
                                    jnp.float32(1.0),
                                )
                                s_n_acc_v = tau_v
                                residual_scale = jnp.broadcast_to(r_tau_v, (8, 128))
                            else:
                                sample_ok = (u_acc * q_draft < p_draft) & verify_mask
                                s_n_acc_v = jnp.min(
                                    jnp.where(
                                        verify_mask & (~sample_ok),
                                        iota_8_col,
                                        jnp.int32(GAMMA),
                                    ),
                                    axis=0,
                                    keepdims=True,
                                )
                                residual_scale = jnp.ones((8, 128), jnp.float32)

                            g_n_acc_v = jnp.min(
                                jnp.where(
                                    verify_mask & (~greedy_ok),
                                    iota_8_col,
                                    jnp.int32(GAMMA),
                                ),
                                axis=0,
                                keepdims=True,
                            )

                            rej_slot_v = jnp.minimum(s_n_acc_v, jnp.int32(GAMMA - 1))
                            p_at = jnp.sum(
                                jnp.where(iota_8_col == s_n_acc_v, p, jnp.float32(0.0)),
                                axis=0,
                                keepdims=True,
                            )
                            ids_at = jnp.sum(
                                jnp.where(
                                    iota_8_col == s_n_acc_v, g_top_i, jnp.int32(0)
                                ),
                                axis=0,
                                keepdims=True,
                            )
                            q_at = jnp.sum(
                                jnp.where(
                                    iota_8_col == rej_slot_v, q_prob, jnp.float32(0.0)
                                ),
                                axis=0,
                                keepdims=True,
                            )
                            q_ids_at = jnp.sum(
                                jnp.where(
                                    iota_8_col == rej_slot_v, prev_ids, jnp.int32(0)
                                ),
                                axis=0,
                                keepdims=True,
                            )
                            p_at8 = jnp.broadcast_to(p_at, (8, 128))
                            ids_at8 = jnp.broadcast_to(ids_at, (8, 128))
                            q_at8 = jnp.broadcast_to(q_at, (8, 128))
                            q_ids8 = jnp.broadcast_to(q_ids_at, (8, 128))

                            q_on_p = jnp.zeros((8, 128), jnp.float32)
                            for j in range(SEL_TOPK):
                                qj_val = jnp.sum(
                                    jnp.where(iota_128 == j, q_at8, jnp.float32(0.0)),
                                    axis=1,
                                    keepdims=True,
                                )
                                qj_id = jnp.sum(
                                    jnp.where(iota_128 == j, q_ids8, jnp.int32(0)),
                                    axis=1,
                                    keepdims=True,
                                )
                                q_on_p = q_on_p + jnp.where(
                                    ids_at8 == qj_id, qj_val, jnp.float32(0.0)
                                )

                            residual = jnp.maximum(
                                residual_scale * p_at8 - q_on_p, jnp.float32(0.0)
                            )
                            res_pos = jnp.sum(
                                residual, axis=1, keepdims=True
                            ) > jnp.float32(0.0)
                            residual = jnp.where(res_pos, residual, p_at8)
                            weights = jnp.where(s_n_acc_v < GAMMA, residual, p_at8)

                            u_bon = hash_uniforms_u32(
                                rng_step,
                                STREAM_BONUS,
                                (gb * jnp.int32(TARGET_CANDIDATES) + iota_128).astype(
                                    jnp.uint32
                                ),
                            )
                            noise = -jnp.log(jnp.maximum(u_bon, jnp.float32(_F32_TINY)))
                            race = jnp.where(kept, weights / noise, jnp.float32(-1e30))
                            r_max = jnp.max(race, axis=1, keepdims=True)
                            chosen_c = jnp.min(
                                jnp.where(race == r_max, iota_128, jnp.int32(128)),
                                axis=1,
                                keepdims=True,
                            )
                            s_bonus_v = jnp.sum(
                                jnp.where(iota_128 == chosen_c, ids_at8, jnp.int32(0)),
                                axis=1,
                                keepdims=True,
                            )
                            g_bonus_v = jnp.sum(
                                jnp.where(
                                    iota_8_col == g_n_acc_v,
                                    target_argmax_col,
                                    jnp.int32(0),
                                ),
                                axis=0,
                                keepdims=True,
                            )
                            s_bonus_row0 = jnp.sum(
                                jnp.where(iota_8_col == 0, s_bonus_v, jnp.int32(0)),
                                axis=0,
                                keepdims=True,
                            )
                            n_acc_v = jnp.where(is_greedy_b, g_n_acc_v, s_n_acc_v)
                            bonus_v = jnp.where(is_greedy_b, g_bonus_v, s_bonus_row0)

                            if sim_mode == SIMULATE_FIXED:
                                sim_n = jnp.clip(
                                    req_meta_s[gb, 7] - jnp.int32(1),
                                    jnp.int32(0),
                                    jnp.int32(GAMMA),
                                )
                                n_acc_v = jnp.broadcast_to(sim_n, (1, 1))
                                bonus_v = jnp.broadcast_to(
                                    jnp.int32(SIMULATED_TOKEN), (1, 1)
                                )
                            elif sim_mode == SIMULATE_REAL_DRAFT:
                                sim_n = jnp.clip(
                                    req_meta_s[gb, 7] - jnp.int32(1),
                                    jnp.int32(0),
                                    jnp.int32(GAMMA),
                                )
                                n_acc_v = jnp.broadcast_to(sim_n, (1, 1))
                                bonus_v = jnp.sum(
                                    jnp.where(
                                        iota_8_col == sim_n,
                                        target_argmax_col,
                                        jnp.int32(0),
                                    ),
                                    axis=0,
                                    keepdims=True,
                                )
                            return n_acc_v, bonus_v, dtok_col

                        def _verify_sampled_batched():
                            # Single batched VMEM->SMEM bridge for all B_TILE requests:
                            # col 2*b_i holds [n_acc, bonus]; col 2*b_i+1 holds dtok[0..GAMMA-1].
                            def _vpu_step(b_i, pack):
                                gb = req_start + b_i
                                live_b = req_meta_s[gb, 3] != 0

                                def _do_vpu(p):
                                    n_acc_v, bonus_v, dtok_col = (
                                        _verify_sampled_vpu_core(b_i)
                                    )
                                    col_meta = jnp.where(
                                        iota_8_col == 0,
                                        jnp.broadcast_to(n_acc_v, (8, 128)),
                                        jnp.broadcast_to(bonus_v, (8, 128)),
                                    )
                                    c0 = b_i * jnp.int32(2)
                                    return jnp.where(
                                        iota_128 == c0,
                                        col_meta,
                                        jnp.where(
                                            iota_128 == (c0 + jnp.int32(1)), dtok_col, p
                                        ),
                                    )

                                if B_TILE == 1:
                                    return _do_vpu(pack)
                                return jax.lax.cond(live_b, _do_vpu, lambda p: p, pack)

                            if B_TILE == 1:
                                verify_pack = _vpu_step(
                                    jnp.int32(0), jnp.zeros((8, 128), jnp.int32)
                                )
                            else:
                                verify_pack = jax.lax.fori_loop(
                                    0, B_TILE, _vpu_step, jnp.zeros((8, 128), jnp.int32)
                                )

                            S["tmp_i32_v"][...] = verify_pack
                            cp_sb = pltpu.make_async_copy(
                                S["tmp_i32_v"], S["tmp_i32_s"], msems.at[10]
                            )
                            cp_sb.start()
                            cp_sb.wait()

                            def _smem_step(b_i, _):
                                gb = req_start + b_i
                                pos_b = req_meta_s[gb, 1]
                                live_b = req_meta_s[gb, 3] != 0
                                c0 = b_i * jnp.int32(2)
                                n_acc = jnp.where(
                                    live_b, S["tmp_i32_s"][0, c0], jnp.int32(0)
                                )
                                bonus = jnp.where(
                                    live_b, S["tmp_i32_s"][1, c0], jnp.int32(0)
                                )
                                accept_len = jnp.where(
                                    live_b, n_acc + jnp.int32(1), jnp.int32(0)
                                )
                                S["step_res_s"][b_i, 0] = n_acc
                                S["step_res_s"][b_i, 1] = bonus
                                S["step_res_s"][b_i, 2] = accept_len
                                out_step[gb, 0] = n_acc
                                out_step[gb, 1] = bonus
                                out_step[gb, 2] = accept_len
                                out_step[gb, 3] = pos_b + accept_len
                                for c_z in range(4, 8):
                                    out_step[gb, c_z] = jnp.int32(0)
                                for r in range(Q):
                                    if sim_mode == SIMULATE_FIXED:
                                        tok_r = jnp.where(
                                            r <= n_acc,
                                            jnp.int32(SIMULATED_TOKEN),
                                            jnp.int32(-1),
                                        )
                                    else:
                                        d_r = (
                                            S["tmp_i32_s"][r, c0 + jnp.int32(1)]
                                            if r < GAMMA
                                            else jnp.int32(-1)
                                        )
                                        tok_r = jnp.where(
                                            r < n_acc,
                                            d_r,
                                            jnp.where(r == n_acc, bonus, jnp.int32(-1)),
                                        )
                                    out_step[gb, 8 + r] = jnp.where(
                                        live_b, tok_r, jnp.int32(-1)
                                    )
                                for c_z in range(8 + Q, 16):
                                    out_step[gb, c_z] = jnp.int32(0)
                                return None

                            if B_TILE == 1:
                                _smem_step(jnp.int32(0), None)
                            else:
                                jax.lax.fori_loop(0, B_TILE, _smem_step, None)

                        with _scope("s1_verify"):
                            _verify_sampled_batched()

                # =============================================================
                # STAGE 2: fc + hidden_norm + 5L wkv_ctx + absolute-pos RoPE
                # =============================================================
                if BS == 1:
                    # Prefetch sel_pred[bonus] right now (0 us added latency at bs == 1).
                    bon0_c = jnp.clip(
                        S["step_res_s"][0, 1], jnp.int32(0), jnp.int32(VOCAB_SIZE - 1)
                    )
                    bon0_b = _align_down_pow2(bon0_c, 16)
                    c_sp_bon0 = pltpu.make_async_copy(
                        w["sel_pred"].at[pl.ds(bon0_b, 16), :],
                        S["sel_pred_v"],
                        S["sel_pred_sem"],
                    )
                    c_sp_bon0.start()
                    np0 = jnp.clip(
                        req_meta_s[0, 1] + S["step_res_s"][0, 2],
                        jnp.int32(0),
                        jnp.int32(MAX_POS - Q),
                    )
                    pb0_base = _align_down_pow2(np0, 8)
                    c_rb0 = pltpu.make_async_copy(
                        w["rope"].at[pl.ds(pb0_base, 16), :],
                        S["rope_b_v"],
                        msems.at[11],
                    )
                    c_rb0.start()
                else:
                    # Wave-batched RoPE helpers (1 wave for bs <= 16). Launching wave 0
                    # of cs_w BEFORE s2_ctx_fc hides the <=128 KiB RoPE gather behind fc
                    # and prevents XLA from hoisting h_kvq/h_kvt (10 MiB) ahead of cs_w.
                    def _start_rope_wave(w0: int, w_len: int, add_accept: bool):
                        def _start_one(k, _):
                            b_i = w0 + k
                            gb = req_start + b_i

                            @pl.when(req_meta_s[gb, 3] != 0)
                            def _():
                                raw_p = (
                                    req_meta_s[gb, 1] + S["step_res_s"][b_i, 2]
                                    if add_accept
                                    else req_meta_s[gb, 1]
                                )
                                pos_b = jnp.clip(
                                    raw_p, jnp.int32(0), jnp.int32(MAX_POS - Q)
                                )
                                pbase = _align_down_pow2(pos_b, 8)
                                pltpu.make_async_copy(
                                    w["rope"].at[pl.ds(pbase, 16), :],
                                    S["rope_b_v"].at[k],
                                    S["batch_sems"].at[k],
                                ).start()

                            return None

                        jax.lax.fori_loop(0, w_len, _start_one, None)

                    def _wait_rope_wave(w0: int, w_len: int, add_accept: bool, cs_acc):
                        def _wait_one(k, acc):
                            b_i = w0 + k
                            gb = req_start + b_i
                            live_b = req_meta_s[gb, 3] != 0

                            def _do_wait(cur):
                                raw_p = (
                                    req_meta_s[gb, 1] + S["step_res_s"][b_i, 2]
                                    if add_accept
                                    else req_meta_s[gb, 1]
                                )
                                pos_b = jnp.clip(
                                    raw_p, jnp.int32(0), jnp.int32(MAX_POS - Q)
                                )
                                pbase = _align_down_pow2(pos_b, 8)
                                pltpu.make_async_copy(
                                    w["rope"].at[pl.ds(pbase, 16), :],
                                    S["rope_b_v"].at[k],
                                    S["batch_sems"].at[k],
                                ).wait()
                                tile = S["rope_b_v"][k]
                                off = pos_b & 7
                                for r in range(Q):
                                    row_r = jnp.sum(
                                        jnp.where(
                                            iota_16 == (off + r),
                                            tile,
                                            jnp.float32(0.0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    cur = jnp.where(
                                        iota_rc == (b_i * Q + r), row_r, cur
                                    )
                                return cur

                            return jax.lax.cond(live_b, _do_wait, lambda cur: cur, acc)

                        return jax.lax.fori_loop(0, w_len, _wait_one, cs_acc)

                    _start_rope_wave(0, min(ROPE_BATCH, B_TILE), False)

                with _scope("s2_ctx_fc"):

                    def _fc_step(k, acc):
                        s = k & 3
                        a_s = k & 1

                        @pl.when(k + 3 < N_CAPS)
                        def _():
                            ns = (k + 3) & 3
                            _start_draft_w(
                                ns,
                                w["wfc"].at[k + 3],
                                w["s_wfc"].at[k + 3] if use_fp4 else None,
                            )

                        _wait_draft_w(
                            s,
                            w["wfc"].at[k],
                            w["s_wfc"].at[k] if use_fp4 else None,
                        )
                        k_col = pl.multiple_of(k * jnp.int32(HIDDEN), 128)
                        pltpu.make_async_copy(
                            aux_hbm.at[
                                pl.ds(row_start, R_CHUNK),
                                pl.ds(k_col, HIDDEN),
                            ],
                            S["aux_v"].at[a_s],
                            S["aux_sems"].at[a_s],
                        ).wait()
                        part = _dot_draft_ref(S["aux_v"].at[a_s], s, HIDDEN, HL, k)

                        @pl.when(k + 2 < N_CAPS)
                        def _():
                            na = (k + 2) & 1
                            nk_col = pl.multiple_of((k + 2) * jnp.int32(HIDDEN), 128)
                            pltpu.make_async_copy(
                                aux_hbm.at[
                                    pl.ds(row_start, R_CHUNK),
                                    pl.ds(nk_col, HIDDEN),
                                ],
                                S["aux_v"].at[na],
                                S["aux_sems"].at[na],
                            ).start()

                        return jnp.where(k == 0, part, acc + part)

                    c_part = jax.lax.fori_loop(
                        0,
                        N_CAPS,
                        _fc_step,
                        jnp.zeros((R_CHUNK, HL), jnp.float32),
                    )

                h_kvq = _start_draft_w(
                    2, w["wkv_ctx_q"], w["s_wkv_ctx_q"] if use_fp4 else None
                )
                h_kvt = _start_draft_w(
                    3, w["wkv_ctx_tail"], w["s_wkv_ctx_tail"] if use_fp4 else None
                )
                # Prefetch layer 0 (req 0) KV ring during AG(c_part)!
                slot_first = req_meta_s[req_start, 0]
                live_first = req_meta_s[req_start, 3] != 0
                if BS == 1:
                    c_kvk0 = pltpu.make_async_copy(
                        kv_k_hbm.at[slot_first, 0].bitcast(jnp.uint32),
                        S["kv_k_v"].at[0],
                        S["kv_sems"].at[0],
                    )
                    c_kvv0 = pltpu.make_async_copy(
                        kv_v_hbm.at[slot_first, 0].bitcast(jnp.uint32),
                        S["kv_v_v"].at[0],
                        S["kv_sems"].at[1],
                    )
                    c_kvk0.start()
                    c_kvv0.start()
                else:
                    c_kvk0 = c_kvv0 = None

                    @pl.when(live_first)
                    def _():
                        pltpu.make_async_copy(
                            kv_k_hbm.at[slot_first, 0].bitcast(jnp.uint32),
                            S["kv_k_v"].at[0],
                            S["kv_sems"].at[0],
                        ).start()
                        pltpu.make_async_copy(
                            kv_v_hbm.at[slot_first, 0].bitcast(jnp.uint32),
                            S["kv_v_v"].at[0],
                            S["kv_sems"].at[1],
                        ).start()

                _drain_hid(0)
                if use_aux_vmem:
                    pending_hid_sends[0] = _ag_hid_no_unpack(
                        0, c_part.astype(jnp.bfloat16)
                    )
                    _rms_from_pad_hid(0, 0, 11)
                    _wait_w(h_kvq)
                    kv_03 = _dot_draft_ref(S["aux_v"].at[0], 2, HIDDEN, 1024, 5).astype(
                        jnp.bfloat16
                    )
                    _wait_w(h_kvt)
                    kv_4 = _dot_draft_ref(S["aux_v"].at[0], 3, HIDDEN, 256, 6).astype(
                        jnp.bfloat16
                    )
                else:
                    c_full, pending_hid_sends[0] = _ag_hid(
                        0, c_part.astype(jnp.bfloat16)
                    )
                    c_norm = _rms(c_full, norms_all[11:12, :])

                    _wait_w(h_kvq)
                    kv_03 = _dot_draft(c_norm, 2, HIDDEN, 1024, 5).astype(jnp.bfloat16)
                    _wait_w(h_kvt)
                    kv_4 = _dot_draft(c_norm, 3, HIDDEN, 256, 6).astype(jnp.bfloat16)

                if BS == 1:
                    pos0_c = jnp.clip(
                        req_meta_s[0, 1], jnp.int32(0), jnp.int32(MAX_POS - Q)
                    )
                    cs_w = _extract_rows_from_16(S["rope_w_v"][...], pos0_c & 7, Q)
                else:
                    cs_w = jnp.zeros((R_CHUNK, HEAD_DIM), jnp.float32)
                    cs_w = _wait_rope_wave(0, min(ROPE_BATCH, B_TILE), False, cs_w)
                    for w0 in range(ROPE_BATCH, B_TILE, ROPE_BATCH):
                        w_len = min(ROPE_BATCH, B_TILE - w0)
                        _start_rope_wave(w0, w_len, False)
                        cs_w = _wait_rope_wave(w0, w_len, False, cs_w)
                    # Start Stage-3 cs_b wave 0 now so <=16 tiny 8 KiB RoPE reads
                    # overlap with the 5-layer RMSNorm+RoPE loop below with zero HoL wait.
                    _start_rope_wave(0, min(ROPE_BATCH, B_TILE), True)

                new_k_list, new_v_list = [], []
                for l_i in range(N_LAYERS):
                    if l_i < 4:
                        kl_raw = kv_03[:, l_i * 256 : l_i * 256 + 128]
                        vl_raw = kv_03[:, l_i * 256 + 128 : (l_i + 1) * 256]
                    else:
                        kl_raw = kv_4[:, :128]
                        vl_raw = kv_4[:, 128:]
                    nk_l = _apply_rope_1h(
                        _rms(kl_raw, qkn_all[5 + l_i : 6 + l_i, :]), cs_w
                    )
                    if BS > 1:
                        kv_s2_l = jnp.concatenate(
                            [
                                _clamp_fp8(nk_l).astype(jnp.bfloat16),
                                _clamp_fp8(vl_raw).astype(jnp.bfloat16),
                            ],
                            axis=1,
                        )
                        if R_CHUNK_PAD16 != R_CHUNK:
                            kv_s2_l = jnp.concatenate(
                                [
                                    kv_s2_l,
                                    jnp.zeros(
                                        (R_CHUNK_PAD16 - R_CHUNK, 2 * HEAD_DIM),
                                        jnp.bfloat16,
                                    ),
                                ],
                                axis=0,
                            )
                        S["s2_kv_v"][l_i] = kv_s2_l
                    else:
                        new_k_list.append(nk_l)
                        new_v_list.append(vl_raw)
                if BS > 1:
                    cs_b = jnp.zeros((R_CHUNK, HEAD_DIM), jnp.float32)
                    cs_b = _wait_rope_wave(0, min(ROPE_BATCH, B_TILE), True, cs_b)
                    for w0 in range(ROPE_BATCH, B_TILE, ROPE_BATCH):
                        w_len = min(ROPE_BATCH, B_TILE - w0)
                        _start_rope_wave(w0, w_len, True)
                        cs_b = _wait_rope_wave(w0, w_len, True, cs_b)
            else:
                # seed_only: skip Stages 1 & 2, read bonus from req_meta_s[:, 6], accept_len = 0.
                def _init_seed_res(b_i):
                    gb = req_start + b_i
                    bon_b = jnp.clip(
                        req_meta_s[gb, 6], jnp.int32(0), jnp.int32(VOCAB_SIZE - 1)
                    )
                    S["step_res_s"][b_i, 0] = jnp.int32(0)
                    S["step_res_s"][b_i, 1] = bon_b
                    S["step_res_s"][b_i, 2] = jnp.int32(0)
                    out_step[gb, 0] = jnp.int32(0)
                    out_step[gb, 1] = bon_b
                    out_step[gb, 2] = jnp.int32(0)
                    out_step[gb, 3] = req_meta_s[gb, 1]
                    for c_z in range(4, 8):
                        out_step[gb, c_z] = jnp.int32(0)
                    for r in range(Q):
                        out_step[gb, 8 + r] = jnp.int32(-1)
                    for c_z in range(8 + Q, 16):
                        out_step[gb, c_z] = jnp.int32(0)

                if B_TILE == 1:
                    _init_seed_res(jnp.int32(0))
                    bon0_c = S["step_res_s"][0, 1]
                    bon0_b = _align_down_pow2(bon0_c, 16)
                    c_sp_bon0 = pltpu.make_async_copy(
                        w["sel_pred"].at[pl.ds(bon0_b, 16), :],
                        S["sel_pred_v"],
                        S["sel_pred_sem"],
                    )
                    c_sp_bon0.start()
                    np0 = jnp.clip(
                        req_meta_s[0, 1], jnp.int32(0), jnp.int32(MAX_POS - Q)
                    )
                    pb0_base = _align_down_pow2(np0, 8)
                    c_rb0 = pltpu.make_async_copy(
                        w["rope"].at[pl.ds(pb0_base, 16), :],
                        S["rope_b_v"],
                        msems.at[11],
                    )
                    c_rb0.start()
                else:
                    jax.lax.fori_loop(
                        0, B_TILE, lambda b_i, _: _init_seed_res(b_i), None
                    )

                slot_first = req_meta_s[req_start, 0]
                live_first = req_meta_s[req_start, 3] != 0
                if BS == 1:
                    c_kvk0 = pltpu.make_async_copy(
                        kv_k_hbm.at[slot_first, 0].bitcast(jnp.uint32),
                        S["kv_k_v"].at[0],
                        S["kv_sems"].at[0],
                    )
                    c_kvv0 = pltpu.make_async_copy(
                        kv_v_hbm.at[slot_first, 0].bitcast(jnp.uint32),
                        S["kv_v_v"].at[0],
                        S["kv_sems"].at[1],
                    )
                    c_kvk0.start()
                    c_kvv0.start()
                else:
                    c_kvk0 = c_kvv0 = None

                    @pl.when(live_first)
                    def _():
                        pltpu.make_async_copy(
                            kv_k_hbm.at[slot_first, 0].bitcast(jnp.uint32),
                            S["kv_k_v"].at[0],
                            S["kv_sems"].at[0],
                        ).start()
                        pltpu.make_async_copy(
                            kv_v_hbm.at[slot_first, 0].bitcast(jnp.uint32),
                            S["kv_v_v"].at[0],
                            S["kv_sems"].at[1],
                        ).start()

                    # Wave-batched Stage-3 RoPE gather for seed_only (accept_len = 0).
                    cs_b = jnp.zeros((R_CHUNK, HEAD_DIM), jnp.float32)
                    for w0 in range(0, B_TILE, ROPE_BATCH):
                        w_len = min(ROPE_BATCH, B_TILE - w0)

                        def _start_seed_b(k, _, _w0=w0):
                            b_i = _w0 + k
                            gb = req_start + b_i

                            @pl.when(req_meta_s[gb, 3] != 0)
                            def _():
                                new_p = jnp.clip(
                                    req_meta_s[gb, 1],
                                    jnp.int32(0),
                                    jnp.int32(MAX_POS - Q),
                                )
                                pbase = _align_down_pow2(new_p, 8)
                                pltpu.make_async_copy(
                                    w["rope"].at[pl.ds(pbase, 16), :],
                                    S["rope_b_v"].at[k],
                                    S["batch_sems"].at[k],
                                ).start()

                            return None

                        def _wait_seed_b(k, cs_acc, _w0=w0):
                            b_i = _w0 + k
                            gb = req_start + b_i
                            live_b = req_meta_s[gb, 3] != 0

                            def _do_wait_sb(acc):
                                new_p = jnp.clip(
                                    req_meta_s[gb, 1],
                                    jnp.int32(0),
                                    jnp.int32(MAX_POS - Q),
                                )
                                pbase = _align_down_pow2(new_p, 8)
                                pltpu.make_async_copy(
                                    w["rope"].at[pl.ds(pbase, 16), :],
                                    S["rope_b_v"].at[k],
                                    S["batch_sems"].at[k],
                                ).wait()
                                tile = S["rope_b_v"][k]
                                off = new_p & 7
                                for r in range(Q):
                                    row_r = jnp.sum(
                                        jnp.where(
                                            iota_16 == (off + r),
                                            tile,
                                            jnp.float32(0.0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    acc = jnp.where(
                                        iota_rc == (b_i * Q + r), row_r, acc
                                    )
                                return acc

                            return jax.lax.cond(
                                live_b, _do_wait_sb, lambda acc: acc, cs_acc
                            )

                        jax.lax.fori_loop(0, w_len, _start_seed_b, None)
                        cs_b = jax.lax.fori_loop(0, w_len, _wait_seed_b, cs_b)

                new_k_list = [None] * N_LAYERS
                new_v_list = [None] * N_LAYERS

            # =================================================================
            # Zero-Copy Vocab-Sharded Bonus Embed + Mask Embed -> resid & resid_l
            # =================================================================
            if BS == 1:
                bon_local = _lookup_local_embed(S["step_res_s"][0, 1])  # [1, 8192]
                bon_packed = _pack_bf16x2(bon_local.reshape(8, HL))  # [8, 512] u32
                h_wkp0 = _start_draft_w(
                    0, w["wkp"].at[0, 0], w["s_wkp"].at[0, 0] if use_fp4 else None
                )
                h_wq = _start_draft_w(
                    1, w["wq"].at[0], w["s_wq"].at[0] if use_fp4 else None
                )
                _drain_hid(1)
                pending_hid_sends[1] = _ar_packed_rows_1hot(1, bon_packed)
                bon_u32 = jnp.bitwise_or(
                    jnp.bitwise_or(S["pad_hid"][1, 0], S["pad_hid"][1, 1]),
                    jnp.bitwise_or(S["pad_hid"][1, 2], S["pad_hid"][1, 3]),
                )
                bon_rows_f32 = _unpack_bf16x2(bon_u32)
                bon_full = bon_rows_f32.astype(jnp.bfloat16).reshape(1, HIDDEN)
                resid = jnp.concatenate(
                    [bon_full, jnp.broadcast_to(mask_row_full, (R_CHUNK - 1, HIDDEN))],
                    axis=0,
                )
                resid_l = _local_slice_hid(resid)
                c_rb0.wait()
                np0_c = jnp.clip(
                    req_meta_s[0, 1] + S["step_res_s"][0, 2],
                    jnp.int32(0),
                    jnp.int32(MAX_POS - Q),
                )
                cs_b = _extract_rows_from_16(S["rope_b_v"][...], np0_c & 7, Q)
            else:
                # Pack up to B_PER_AR = R_CHUNK // 8 requests' [1, H] embeddings into
                # [R_CHUNK, HL] per collective AR over pad_hid (1 round when
                # B_TILE <= R_CHUNK // 8, e.g. q=8 or q=4 & bs<=4; 2 rounds for q=4
                # & bs=5..16). Non-seed Stage 2 used pad_hid slot 0, so start Embed AR
                # on slot 1 (ar_slot = (ar_r + 1) & 1). Because Q >= 4 guarantees
                # n_ar_rounds <= 2, both rounds stay live in pad_hid[1] and pad_hid[0]
                # for direct per-chunk unpack into aux_v[0] with zero VREG spills.
                n_ar_rounds = (B_TILE + B_PER_AR - 1) // B_PER_AR
                assert n_ar_rounds <= 2, (
                    f"Expected <=2 embed AR rounds, got {n_ar_rounds}"
                )
                with _scope("s3_embed_ar"):

                    def _launch_emb_dmas(b_lo_i: int, b_cnt_i: int):
                        def _start_emb_dma(k, _, _b_lo=b_lo_i):
                            bi = _b_lo + k
                            live_bi = req_meta_s[req_start + bi, 3] != 0
                            tok_bi = jnp.clip(
                                S["step_res_s"][bi, 1],
                                jnp.int32(0),
                                jnp.int32(VOCAB_SIZE - 1),
                            )
                            owned_bi = (tok_bi >= emb_start) & (
                                tok_bi < emb_start + emb_num
                            )

                            @pl.when(live_bi & owned_bi)
                            def _():
                                ebase = _align_down_pow2(tok_bi - emb_start, 8)
                                pltpu.make_async_copy(
                                    w["embed"].at[pl.ds(ebase, 8), :],
                                    S["bonus_emb_v"].at[k],
                                    S["batch_sems"].at[k],
                                ).start()

                            return None

                        jax.lax.fori_loop(0, b_cnt_i, _start_emb_dma, None)

                    _launch_emb_dmas(0, min(B_PER_AR, B_TILE))
                    for ar_r in range(n_ar_rounds):
                        b_lo = ar_r * B_PER_AR
                        b_hi = min(b_lo + B_PER_AR, B_TILE)
                        b_cnt = b_hi - b_lo
                        ar_slot = (ar_r + 1) & 1

                        _drain_hid(ar_slot)

                        def _extract_emb_row(k, _, _b_lo=b_lo, _slot=ar_slot):
                            bi = _b_lo + k
                            live_bi = req_meta_s[req_start + bi, 3] != 0
                            tok_bi = jnp.clip(
                                S["step_res_s"][bi, 1],
                                jnp.int32(0),
                                jnp.int32(VOCAB_SIZE - 1),
                            )
                            owned_bi = (tok_bi >= emb_start) & (
                                tok_bi < emb_start + emb_num
                            )
                            do_dma = live_bi & owned_bi
                            local_idx = jnp.where(
                                owned_bi, tok_bi - emb_start, jnp.int32(0)
                            )
                            ebase = _align_down_pow2(local_idx, 8)
                            row_off = pl.multiple_of(k * jnp.int32(8), 8)

                            def _do_owned(_):
                                pltpu.make_async_copy(
                                    w["embed"].at[pl.ds(ebase, 8), :],
                                    S["bonus_emb_v"].at[k],
                                    S["batch_sems"].at[k],
                                ).wait()
                                # Extract [8, HL] in TP=8 chunks of HL=1024 (peak 24
                                # VREGs, 0 spills) directly into send_hid[slot, 0].
                                mat_f32 = jnp.zeros((8, HL), jnp.float32)
                                for r_h in range(TP):
                                    tile_h = S["bonus_emb_v"][
                                        k, :, pl.ds(r_h * HL, HL)
                                    ].astype(jnp.float32)
                                    row_h = jnp.sum(
                                        jnp.where(
                                            iota_8_col == (local_idx & 7),
                                            tile_h,
                                            jnp.float32(0.0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    mat_f32 = jnp.where(
                                        iota_8_col == r_h, row_h, mat_f32
                                    )
                                if cfg.embed_norm_eps > 0.0:
                                    sq = jnp.mean(
                                        jnp.mean(
                                            mat_f32 * mat_f32, axis=1, keepdims=True
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    mat_f32 = mat_f32 * jax.lax.rsqrt(
                                        sq + jnp.float32(cfg.embed_norm_eps)
                                    )
                                return _pack_bf16x2(mat_f32.astype(jnp.bfloat16))

                            packed_k = jax.lax.cond(
                                do_dma,
                                _do_owned,
                                lambda _: jnp.zeros((8, HL // 2), jnp.uint32),
                                None,
                            )
                            S["send_hid"][_slot, 0, pl.ds(row_off, 8), :] = packed_k
                            return None

                        jax.lax.fori_loop(0, b_cnt, _extract_emb_row, None)
                        if b_cnt * 8 < R_CHUNK:
                            S["send_hid"][
                                ar_slot, 0, pl.ds(b_cnt * 8, R_CHUNK - b_cnt * 8), :
                            ] = jnp.zeros((R_CHUNK - b_cnt * 8, HL // 2), jnp.uint32)
                        if ar_r + 1 < n_ar_rounds:
                            # bonus_emb_v and batch_sems are now idle after round ar_r
                            # waits; overlap round ar_r+1 HBM gathers with round ar_r ICI.
                            next_lo = (ar_r + 1) * B_PER_AR
                            next_cnt = min(B_PER_AR, B_TILE - next_lo)
                            _launch_emb_dmas(next_lo, next_cnt)
                        if ar_r == n_ar_rounds - 1:
                            # Launch Layer 0 wkp[0,0] (2 MiB) + wq[0] (8 MiB) ONLY
                            # after all cs_w/cs_b/embed HBM reads have drained so no
                            # tiny read blocks behind 10 MiB; final embed AR + unpack
                            # + Layer-0 RMSNorm (~10 us) hides both DMAs completely.
                            h_wkp0 = _start_draft_w(
                                0,
                                w["wkp"].at[0, 0],
                                w["s_wkp"].at[0, 0] if use_fp4 else None,
                            )
                            h_wq = _start_draft_w(
                                1,
                                w["wq"].at[0],
                                w["s_wq"].at[0] if use_fp4 else None,
                            )
                        pending_hid_sends[ar_slot] = _ar_packed_rows_1hot(ar_slot)

                    # Reduce the 4 chip partial ORs once per AR round into unused
                    # pad_hid[ar_slot, 5] (8 VREGs peak, 0 spills), then unpack
                    # per HL=1024 column chunk in packed uint32 directly into
                    # free aux_v[0] (when not seed_only) so no (R_CHUNK, 8192)
                    # SSA tensor or (8, 1024)->(1, 8192) reshape ever spills.
                    for ar_r in range(n_ar_rounds):
                        ar_slot = (ar_r + 1) & 1
                        b_cnt_r = min(B_PER_AR, B_TILE - ar_r * B_PER_AR)
                        for k_b in range(b_cnt_r):
                            k_off = k_b * 8
                            u01 = jnp.bitwise_or(
                                S["pad_hid"][ar_slot, 0, pl.ds(k_off, 8), :],
                                S["pad_hid"][ar_slot, 1, pl.ds(k_off, 8), :],
                            )
                            u23 = jnp.bitwise_or(
                                S["pad_hid"][ar_slot, 2, pl.ds(k_off, 8), :],
                                S["pad_hid"][ar_slot, 3, pl.ds(k_off, 8), :],
                            )
                            S["pad_hid"][ar_slot, 5, pl.ds(k_off, 8), :] = (
                                jnp.bitwise_or(u01, u23)
                            )

                    col_chunks = []
                    for r_h in range(TP):
                        mask_h = (
                            S["mask_emb_v"][:, pl.ds(r_h * HL, HL)][0:1, :]
                            if use_aux_vmem
                            else mask_row_full[:, r_h * HL : (r_h + 1) * HL]
                        )
                        mask_u32_h = _pack_bf16x2(mask_h)
                        col_blocks = []
                        for r0 in range(0, R_CHUNK, 16):
                            step = min(16, R_CHUNK - r0)
                            iota_blk = iota_16 if step == 16 else iota_8_col
                            blk_u32 = jnp.broadcast_to(mask_u32_h, (step, HL // 2))
                            for bi in range(B_TILE):
                                row_b = bi * Q
                                if r0 <= row_b < r0 + step:
                                    ar_r = bi // B_PER_AR
                                    ar_slot = (ar_r + 1) & 1
                                    k_off = (bi - ar_r * B_PER_AR) * 8
                                    u_bi = S["pad_hid"][ar_slot, 5, pl.ds(k_off, 8), :]
                                    blk_u32 = jnp.where(
                                        iota_blk == (row_b - r0),
                                        u_bi[r_h : r_h + 1, :],
                                        blk_u32,
                                    )
                            col_blocks.append(
                                _unpack_bf16x2(blk_u32).astype(jnp.bfloat16)
                            )
                        col_h = (
                            col_blocks[0]
                            if len(col_blocks) == 1
                            else jnp.concatenate(col_blocks, axis=0)
                        )
                        if not seed_only:
                            S["aux_v"][0, :, pl.ds(r_h * HL, HL)] = col_h
                        else:
                            col_chunks.append(col_h)
                    if use_aux_vmem:
                        resid = None
                    elif not seed_only:
                        resid = S["aux_v"][0, ...]
                    else:
                        resid = jnp.concatenate(col_chunks, axis=1)

                    # Build rank me's [R_CHUNK, HL] resid_l in packed uint32 (<=32 VREGs, 0 spills).
                    mask_row_l_f32 = jnp.zeros((1, HL), jnp.float32)
                    for r_m in range(TP):
                        mask_m = (
                            S["mask_emb_v"][:, pl.ds(r_m * HL, HL)][0:1, :]
                            if use_aux_vmem
                            else mask_row_full[:, r_m * HL : (r_m + 1) * HL]
                        )
                        mask_row_l_f32 = jnp.where(
                            me == r_m,
                            mask_m.astype(jnp.float32),
                            mask_row_l_f32,
                        )
                    mask_u32_l = _pack_bf16x2(mask_row_l_f32.astype(jnp.bfloat16))
                    resid_l_blocks = []
                    for r0 in range(0, R_CHUNK, 16):
                        step = min(16, R_CHUNK - r0)
                        iota_blk = iota_16 if step == 16 else iota_8_col
                        blk_l_u32 = jnp.broadcast_to(mask_u32_l, (step, HL // 2))
                        for bi in range(B_TILE):
                            row_b = bi * Q
                            if r0 <= row_b < r0 + step:
                                ar_r = bi // B_PER_AR
                                ar_slot = (ar_r + 1) & 1
                                k_off = (bi - ar_r * B_PER_AR) * 8
                                u_bi_i32 = jax.lax.bitcast_convert_type(
                                    S["pad_hid"][ar_slot, 5, pl.ds(k_off, 8), :],
                                    jnp.int32,
                                )
                                u_l = jax.lax.bitcast_convert_type(
                                    jnp.sum(
                                        jnp.where(
                                            iota_8_col == me,
                                            u_bi_i32,
                                            jnp.int32(0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    ),
                                    jnp.uint32,
                                )
                                blk_l_u32 = jnp.where(
                                    iota_blk == (row_b - r0), u_l, blk_l_u32
                                )
                        if use_aux_vmem:
                            # Keep packed resid_l in unused send_hid[0, 7] across all 5
                            # layers (RS only touches send_hid[rs_slot, 0..6]) -> 0 spills.
                            S["send_hid"][0, 7, pl.ds(r0, step), :] = blk_l_u32
                        else:
                            resid_l_blocks.append(
                                _unpack_bf16x2(blk_l_u32).astype(jnp.bfloat16)
                            )
                    resid_l = (
                        None
                        if use_aux_vmem
                        else (
                            resid_l_blocks[0]
                            if len(resid_l_blocks) == 1
                            else jnp.concatenate(resid_l_blocks, axis=0)
                        )
                    )

            kv_cps = [(c_kvk0, c_kvv0), (None, None)]
            kv_wcps = [(None, None), (None, None)]
            wb_init = (jnp.int32(0),) * 4
            prev_wb_state = wb_init
            # Advance past the last pad_hid slot used by Embed AR so Stage 3's
            # first RS never collides with slow peers still reading Embed AR's slot.
            hid_slot = 0 if BS == 1 else ((1 + n_ar_rounds) & 1)
            last_ag_slot = 0
            d0_slot = 0
            live_0 = req_meta_s[req_start, 3] != 0

            # =================================================================
            # STAGE 3: 5-Layer DFlash2 Backbone (4-slot w_ring, zero exposed ICI)
            # =================================================================
            roll_wgu = use_aux_vmem and N_WGU >= 4
            wkp1_slot = 1 if roll_wgu else 2
            wgu0_slot = 2 if roll_wgu else 1
            # 2-wave row-split s3_attn + s3_wo_rs overlap (100% bit-exact):
            # Keep wo_r0 = wo_b0 * Q a strict multiple of 16 (bf16 VMEM tile) and
            # ensure at least 3 (wo_r0=16) or 5 (wo_r0=32) Wave-1a attention blocks
            # follow wo0 so RS0 finishes before Wave-0 reduce + AG0 cross-chip.
            # Using wo_b0=4 for B_TILE<=11 (bs=8..11) eliminates the RS0 wait on
            # bs=11 AND balances s3_wd_ag (wo_r0=16 <= wo_r1=32); for B_TILE>=12
            # (bs=12..16), 4..5 Wave-1a blocks hide RS0(32) while wo_r1=16..32
            # minimizes Wave-1 wo1 + RMSNorm work.
            if use_aux_vmem and Q == 4 and B_TILE >= 8:
                wo_b0 = 4 if B_TILE <= 11 else 8
                wo_r0 = wo_b0 * Q
                wo_r1 = R_CHUNK - wo_r0
                wo_b_mid = min(wo_b0 + (3 if wo_r0 == 16 else 5), B_TILE)
                split_wo = True
            elif use_aux_vmem and Q == 8 and B_TILE >= 4:
                wo_b0 = ((B_TILE // 2) // 2) * 2
                wo_r0 = wo_b0 * Q
                wo_r1 = R_CHUNK - wo_r0
                wo_b_mid = min(wo_b0 + max(2, wo_b0 // 2), B_TILE)
                split_wo = 0 < wo_b0 < B_TILE and wo_r1 >= 16
            else:
                split_wo = False
                wo_b0 = wo_r0 = wo_r1 = wo_b_mid = 0
            # 2-wave wd AG + Wave-0 next-sublayer RMSNorm overlap pays off once
            # R_CHUNK >= 40 (bs >= 9); keep Wave-1 >= 20 rows (so Wave-1 reduce
            # hides AG0 cross-chip and Wave-0 RMSNorm fits inside AG1 cross-chip).
            wd_r0 = wo_r0 if wo_r1 >= 20 else ((R_CHUNK // 2) // 16) * 16
            wd_r1 = R_CHUNK - wd_r0
            split_wd_ag = split_wo and R_CHUNK >= 40 and wd_r0 >= 16 and wd_r1 >= 16

            # Roll the middle layers (l_i = 1..N_LAYERS-2) into a single
            # fori_loop when max rolled conv row (N_LAYERS - 2) * 4 + 3 < 16
            # fits in base*_v[0:16], saving ~30K IMEM bundles below the cliff.
            roll_mid_layers = (
                split_wo
                and roll_wgu
                and (not seed_only)
                and N_LAYERS >= 3
                and ((N_LAYERS - 2) * 4 + 3 < 16)
            )

            def _run_stage3_layer(
                l_i,
                is_first: bool,
                is_last: bool,
                rolled: bool,
                wb_in,
                hid_slot_fixed: int = 0,
            ):
                nonlocal resid, resid_l, h_wkp0, h_wq, hid_slot, last_ag_slot, d0_slot
                wb_out = wb_in
                cur_hid_slot = hid_slot_fixed if rolled else hid_slot
                cur_ag_slot = (hid_slot_fixed ^ 1) if rolled else last_ag_slot
                # ---------------- Attention sublayer ----------------
                if rolled:
                    b0_row = l_i * jnp.int32(4)
                    b0_blk = 0
                    b0_off = b0_row
                else:
                    b0_row = (l_i * 2 + 0) * 2
                    b0_blk = (b0_row // 16) * 16
                    b0_off = b0_row - b0_blk
                if use_aux_vmem:
                    if is_first:
                        _rms_from_aux(0, 0, 0)
                    elif split_wd_ag:
                        _rms_from_pad_hid(cur_ag_slot, 0, l_i, wd_r0, R_CHUNK)
                    else:
                        _rms_from_pad_hid(cur_ag_slot, 0, l_i)
                    if roll_wgu:
                        _wait_draft_w(
                            0,
                            w["wkp"].at[l_i, 0],
                            w["s_wkp"].at[l_i, 0] if use_fp4 else None,
                        )
                    else:
                        _wait_w(h_wkp0)
                    kp_a = _dot_draft_ref(
                        S["aux_v"].at[0],
                        0,
                        HIDDEN,
                        256,
                        sc_layer_row(l_i, 0, N_WGU, TP),
                    )
                    d0_a, d1_a = kp_a[:, :128], kp_a[:, 128:]

                    h_wkv = _start_draft_w(
                        2,
                        w["wkv"].at[l_i],
                        w["s_wkv"].at[l_i] if use_fp4 else None,
                    )
                    h_wo0 = _start_draft_w(
                        3,
                        w["wo"].at[l_i, 0],
                        w["s_wo"].at[l_i, 0] if use_fp4 else None,
                    )
                    h_wo1 = _start_draft_w(
                        0,
                        w["wo"].at[l_i, 1],
                        w["s_wo"].at[l_i, 1] if use_fp4 else None,
                    )

                    # When split_wo is active, overlap e1_a = d1_a @ expand_f8
                    # (4x512 MXU dots into idle send_hid[cur_hid_slot^1, 0..3])
                    # with d0_a cross-chip ICI flight and free d1_a VREGs before
                    # Q/KV projections and FlashAttention.
                    def _hoist_e1_a_overlap():
                        ag_sl_a = cur_hid_slot ^ 1
                        if rolled:
                            if split_wd_ag:
                                _wait_send_ag_hid(ag_sl_a, 0, 0, wd_r0)
                                _wait_send_ag_hid(ag_sl_a, 1, wd_r0, wd_r1)
                            else:
                                _wait_send_ag_hid(ag_sl_a, 0, 0, R_CHUNK)
                        else:
                            _drain_hid(ag_sl_a)
                        _hoist_e1_to_send_hid(ag_sl_a, d1_a)

                    e1_overlap = _hoist_e1_a_overlap if split_wo else None
                    if rolled:
                        _wait_send_d0_pair_route(0)
                        _ag_d0_and_conv(0, d0_a, b0_row, overlap_fn=e1_overlap)
                    else:
                        _drain_d0(d0_slot)
                        cps_d0_a = _ag_d0_and_conv(
                            d0_slot, d0_a, b0_row, overlap_fn=e1_overlap
                        )
                        pending_d0_sends[d0_slot] = cps_d0_a
                        d0_slot ^= 1

                    if roll_wgu:
                        _wait_draft_w(
                            1,
                            w["wq"].at[l_i],
                            w["s_wq"].at[l_i] if use_fp4 else None,
                        )
                    else:
                        _wait_w(h_wq)
                    q_raw = _dot_draft_ref(
                        S["aux_v"].at[1],
                        1,
                        HIDDEN,
                        Q_DIM,
                        sc_layer_row(l_i, 2, N_WGU, TP),
                    ).astype(jnp.bfloat16)

                    _wait_w(h_wkv)
                    kv_raw = _dot_draft_ref(
                        S["aux_v"].at[1],
                        2,
                        HIDDEN,
                        2 * KV_DIM,
                        sc_layer_row(l_i, 3, N_WGU, TP),
                    ).astype(jnp.bfloat16)
                else:
                    xn = _rms(resid, norms_all[l_i : l_i + 1, :])
                    _wait_w(h_wkp0)
                    kp_a = _dot_draft(
                        xn, 0, HIDDEN, 256, sc_layer_row(l_i, 0, N_WGU, TP)
                    )
                    d0_a, d1_a = kp_a[:, :128], kp_a[:, 128:]

                    h_wkv = _start_draft_w(
                        2, w["wkv"].at[l_i], w["s_wkv"].at[l_i] if use_fp4 else None
                    )
                    h_wo0 = _start_draft_w(
                        3,
                        w["wo"].at[l_i, 0],
                        w["s_wo"].at[l_i, 0] if use_fp4 else None,
                    )
                    h_wo1 = _start_draft_w(
                        0,
                        w["wo"].at[l_i, 1],
                        w["s_wo"].at[l_i, 1] if use_fp4 else None,
                    )
                    _drain_d0(d0_slot)
                    cps_d0_a = _ag_d0(d0_slot, d0_a)

                    xa_parts = []
                    for r in range(TP):
                        e = jnp.dot(
                            S["pad_d0"][d0_slot, r][:R_CHUNK, :],
                            expand_f8,
                            preferred_element_type=jnp.float32,
                        )
                        bt = S["base0_v"][pl.ds(b0_blk, 16), pl.ds(r * HL, HL)]
                        xa_parts.append(
                            _grouped_conv_2tap(
                                xn[:, r * HL : (r + 1) * HL],
                                e[:, :HL],
                                e[:, HL:],
                                bt[b0_off : b0_off + 1],
                                bt[b0_off + 1 : b0_off + 2],
                            )
                        )
                    pending_d0_sends[d0_slot] = cps_d0_a
                    d0_slot ^= 1
                    xa = jnp.concatenate(xa_parts, axis=1)

                    _wait_w(h_wq)
                    q_raw = _dot_draft(
                        xa, 1, HIDDEN, Q_DIM, sc_layer_row(l_i, 2, N_WGU, TP)
                    ).astype(jnp.bfloat16)
                    if BS == 1:
                        h_wgu0 = _start_draft_w(
                            1,
                            w["wgu"].at[l_i, 0],
                            w["s_wgu"].at[l_i, 0] if use_fp4 else None,
                        )

                    _wait_w(h_wkv)
                    kv_raw = _dot_draft(
                        xa, 2, HIDDEN, 2 * KV_DIM, sc_layer_row(l_i, 3, N_WGU, TP)
                    ).astype(jnp.bfloat16)
                    if BS == 1:
                        h_wkp1 = _start_draft_w(
                            2,
                            w["wkp"].at[l_i, 1],
                            w["s_wkp"].at[l_i, 1] if use_fp4 else None,
                        )

                k_blk = _apply_rope_1h(
                    _rms(kv_raw[:, :HEAD_DIM], _select_row_16(qkn_all, 5 + l_i)), cs_b
                )
                v_blk = kv_raw[:, HEAD_DIM:]
                qn_l = _select_row_16(qkn_all, l_i)

                if BS == 1:
                    ql_attn = jnp.concatenate(
                        [
                            _apply_rope_1h(
                                _rms(
                                    q_raw[
                                        :Q_PER_HEAD,
                                        h_i * HEAD_DIM : (h_i + 1) * HEAD_DIM,
                                    ],
                                    qn_l,
                                ),
                                cs_b[:Q_PER_HEAD],
                            )
                            for h_i in range(Q_HEADS)
                        ],
                        axis=0,
                    )
                    kv_s = l_i & 1
                    kv_cps[kv_s][0].wait()
                    kv_cps[kv_s][1].wait()
                    if l_i + 1 < N_LAYERS:
                        nkv_s = 1 - kv_s
                        if (not seed_only) and kv_wcps[nkv_s][0] is not None:

                            @pl.when(live_0)
                            def _():
                                kv_wcps[nkv_s][0].wait()
                                kv_wcps[nkv_s][1].wait()

                        c_nk = pltpu.make_async_copy(
                            kv_k_hbm.at[slot_first, l_i + 1].bitcast(jnp.uint32),
                            S["kv_k_v"].at[nkv_s],
                            S["kv_sems"].at[nkv_s * 2],
                        )
                        c_nv = pltpu.make_async_copy(
                            kv_v_hbm.at[slot_first, l_i + 1].bitcast(jnp.uint32),
                            S["kv_v_v"].at[nkv_s],
                            S["kv_sems"].at[nkv_s * 2 + 1],
                        )
                        c_nk.start()
                        c_nv.start()
                        kv_cps[nkv_s] = (c_nk, c_nv)

                    kn_l = (
                        None
                        if seed_only
                        else _clamp_fp8(new_k_list[l_i]).astype(jnp.bfloat16)
                    )
                    vn_l = (
                        None
                        if seed_only
                        else _clamp_fp8(new_v_list[l_i]).astype(jnp.bfloat16)
                    )
                    pos_0 = req_meta_s[0, 1]
                    floor_0 = req_meta_s[0, 2]
                    acc_len_0 = S["step_res_s"][0, 2]
                    ao = _swa_flash_attention(
                        ql_attn,
                        kv_s,
                        kn_l,
                        vn_l,
                        k_blk,
                        v_blk,
                        pos_0,
                        floor_0,
                        acc_len_0,
                    )
                    if Q_PER_HEAD < R_CHUNK:
                        ao = jnp.concatenate(
                            [
                                ao,
                                jnp.zeros((R_CHUNK - Q_PER_HEAD, Q_DIM), jnp.bfloat16),
                            ],
                            axis=0,
                        )
                    if not seed_only:
                        t0_r0 = jnp.maximum(pos_0 - floor_0, jnp.int32(0)) & (
                            WINDOW - 1
                        )

                        # Launch async writeback overlapped with wo + MLP when request is live.
                        @pl.when(live_0)
                        def _():
                            _kv_writeback(
                                jnp.int32(0),
                                l_i,
                                kv_s,
                                kn_l,
                                vn_l,
                                t0_r0,
                                acc_len_0,
                                wait_now=False,
                            )

                        # Create wait handles referencing the exact same semaphores.
                        k_b0_0 = _align_down_pow2(t0_r0, 128)
                        v_b0_0 = _align_down_pow2(t0_r0, 32)
                        u0_0 = pl.multiple_of(
                            jax.lax.shift_right_logical(v_b0_0, jnp.int32(2)), 8
                        )
                        kv_wcps[kv_s] = (
                            pltpu.make_async_copy(
                                S["kv_k_v"].at[kv_s, :, pl.ds(k_b0_0, 128)],
                                new_kv_k_out.at[0, l_i, 0].bitcast(jnp.uint32),
                                S["kv_wsems"].at[kv_s * 2],
                            ),
                            pltpu.make_async_copy(
                                S["kv_v_v"].at[kv_s, pl.ds(u0_0, 8), :],
                                new_kv_v_out.at[0, l_i, 0].bitcast(jnp.uint32),
                                S["kv_wsems"].at[kv_s * 2 + 1],
                            ),
                        )
                else:
                    # Multi-batch SWA FlashAttention with ping-pong across requests b=0..B_TILE-1.
                    # Stage Q and K/V into 16-row-aligned VMEM windows so each request
                    # extracts a 16-row (or 32-row) tile instead of reducing all R_CHUNK rows.
                    def _pad16(arr: jax.Array) -> jax.Array:
                        if R_CHUNK_PAD16 == R_CHUNK:
                            return arr
                        return jnp.concatenate(
                            [
                                arr,
                                jnp.zeros(
                                    (R_CHUNK_PAD16 - R_CHUNK, arr.shape[1]), arr.dtype
                                ),
                            ],
                            axis=0,
                        )

                    q_rope_all = jnp.concatenate(
                        [
                            _apply_rope_1h(
                                _rms(
                                    q_raw[:, h_i * HEAD_DIM : (h_i + 1) * HEAD_DIM],
                                    qn_l,
                                ),
                                cs_b,
                            )
                            for h_i in range(Q_HEADS)
                        ],
                        axis=1,
                    )
                    S["q_in_v"][pl.ds(0, R_CHUNK_PAD16), :] = _pad16(q_rope_all)
                    if seed_only:
                        S["kv_in_v"][pl.ds(0, R_CHUNK_PAD16), :] = _pad16(
                            jnp.concatenate([k_blk, v_blk], axis=1)
                        )
                    else:
                        S["kv_in_v"][
                            pl.ds(0, R_CHUNK_PAD16), pl.ds(0, 2 * HEAD_DIM)
                        ] = _pad16(jnp.concatenate([k_blk, v_blk], axis=1))
                        S["kv_in_v"][
                            pl.ds(0, R_CHUNK_PAD16), pl.ds(2 * HEAD_DIM, 2 * HEAD_DIM)
                        ] = S["s2_kv_v"][l_i]

                    # Drain prior layer's last 2 async KV writebacks (already overlapped
                    # with wo + MLP + this layer's QKV) before reusing kv_wk_v/kv_wv_v.
                    if (not is_first) and (not seed_only):
                        _drain_wb_state(wb_in, l_i - 1)

                    iota_ao = jax.lax.broadcasted_iota(jnp.int32, (ao_win, 1), 0)

                    def _attn_req_b(b_i, wb_state):
                        gb = req_start + b_i
                        slot_b = req_meta_s[gb, 0]
                        pos_b = req_meta_s[gb, 1]
                        floor_b = req_meta_s[gb, 2]
                        live_b = req_meta_s[gb, 3] != 0
                        acc_len_b = S["step_res_s"][b_i, 2]
                        kv_s = b_i & 1
                        nkv_s = 1 - kv_s

                        @pl.when(live_b)
                        def _():
                            pltpu.make_async_copy(
                                kv_k_hbm.at[slot_b, l_i].bitcast(jnp.uint32),
                                S["kv_k_v"].at[kv_s],
                                S["kv_sems"].at[kv_s * 2],
                            ).wait()
                            pltpu.make_async_copy(
                                kv_v_hbm.at[slot_b, l_i].bitcast(jnp.uint32),
                                S["kv_v_v"].at[kv_s],
                                S["kv_sems"].at[kv_s * 2 + 1],
                            ).wait()

                        # Kept outside @pl.when(live_b) for sparse live_mask semaphore
                        # parity, and nested under b_i + 1 < B_TILE to avoid SMEM OOB.
                        @pl.when(b_i + 1 < B_TILE)
                        def _():

                            @pl.when(req_meta_s[gb + 1, 3] != 0)
                            def _():
                                nslot = req_meta_s[gb + 1, 0]
                                pltpu.make_async_copy(
                                    kv_k_hbm.at[nslot, l_i].bitcast(jnp.uint32),
                                    S["kv_k_v"].at[nkv_s],
                                    S["kv_sems"].at[nkv_s * 2],
                                ).start()
                                pltpu.make_async_copy(
                                    kv_v_hbm.at[nslot, l_i].bitcast(jnp.uint32),
                                    S["kv_v_v"].at[nkv_s],
                                    S["kv_sems"].at[nkv_s * 2 + 1],
                                ).start()

                        @pl.when(live_b)
                        def _():
                            r0 = b_i * Q
                            base = _align_down_pow2(r0, 16)
                            off = r0 & 15
                            qb_8 = _extract_from_win(
                                S["q_in_v"][pl.ds(base, ao_win), :], off
                            )
                            ql_attn_b = jnp.concatenate(
                                [
                                    qb_8[
                                        :Q_PER_HEAD,
                                        h_i * HEAD_DIM : (h_i + 1) * HEAD_DIM,
                                    ]
                                    for h_i in range(Q_HEADS)
                                ],
                                axis=0,
                            )
                            kvb_8 = _extract_from_win(
                                S["kv_in_v"][pl.ds(base, ao_win), :], off
                            )
                            kb_8 = kvb_8[:, :HEAD_DIM]
                            vb_8 = kvb_8[:, HEAD_DIM : 2 * HEAD_DIM]
                            kn_8 = (
                                None
                                if seed_only
                                else kvb_8[:, 2 * HEAD_DIM : 3 * HEAD_DIM]
                            )
                            vn_8 = (
                                None
                                if seed_only
                                else kvb_8[:, 3 * HEAD_DIM : 4 * HEAD_DIM]
                            )
                            ao_b = _swa_flash_attention(
                                ql_attn_b,
                                kv_s,
                                kn_8,
                                vn_8,
                                kb_8,
                                vb_8,
                                pos_b,
                                floor_b,
                                acc_len_b,
                            )
                            cur_ao = S["ao_v"][pl.ds(base, ao_win), :]
                            if Q == 4 or Q == 8:
                                ao_rep = jnp.concatenate([ao_b] * (ao_win // Q), axis=0)
                                cur_ao = jnp.where(
                                    (iota_ao >= off) & (iota_ao < (off + Q)),
                                    ao_rep,
                                    cur_ao,
                                )
                            else:
                                for r in range(Q):
                                    cur_ao = jnp.where(
                                        iota_ao == (off + r),
                                        ao_b[r : r + 1, :],
                                        cur_ao,
                                    )
                            S["ao_v"][pl.ds(base, ao_win), :] = cur_ao

                            if not seed_only:
                                p0, gb0, p1, gb1 = wb_state
                                is_s0 = kv_s == jnp.int32(0)
                                p_cur = jnp.where(is_s0, p0, p1)
                                gb_cur = jnp.where(is_s0, gb0, gb1)

                                @pl.when(p_cur != 0)
                                def _():
                                    pltpu.make_async_copy(
                                        S["kv_wk_v"].at[kv_s],
                                        new_kv_k_out.at[gb_cur, l_i, 0].bitcast(
                                            jnp.uint32
                                        ),
                                        S["kv_wsems"].at[kv_s * 2],
                                    ).wait()
                                    pltpu.make_async_copy(
                                        S["kv_wv_v"].at[kv_s],
                                        new_kv_v_out.at[gb_cur, l_i, 0].bitcast(
                                            jnp.uint32
                                        ),
                                        S["kv_wsems"].at[kv_s * 2 + 1],
                                    ).wait()

                                t0_rb = jnp.maximum(pos_b - floor_b, jnp.int32(0)) & (
                                    WINDOW - 1
                                )
                                _kv_writeback(
                                    gb,
                                    l_i,
                                    kv_s,
                                    kn_8,
                                    vn_8,
                                    t0_rb,
                                    acc_len_b,
                                    wait_now=False,
                                    use_staging=True,
                                )

                        if seed_only:
                            return None
                        p0, gb0, p1, gb1 = wb_state
                        upd0 = live_b & (kv_s == jnp.int32(0))
                        upd1 = live_b & (kv_s != jnp.int32(0))
                        return (
                            jnp.where(upd0, jnp.int32(1), p0),
                            jnp.where(upd0, gb, gb0),
                            jnp.where(upd1, jnp.int32(1), p1),
                            jnp.where(upd1, gb, gb1),
                        )

                    if split_wo:

                        def _make_rs_wait_cp(
                            rs_sl: int, wave: int, r0_w: int, rn_w: int
                        ):
                            return pltpu.make_async_remote_copy(
                                src_ref=S["send_hid"].at[
                                    rs_sl, 0, pl.ds(r0_w, rn_w), :
                                ],
                                dst_ref=S["pad_hid"].at[
                                    rs_sl, me, pl.ds(r0_w, rn_w), :
                                ],
                                send_sem=S["hid_ssems"].at[rs_sl, wave],
                                recv_sem=S["hid_rsems"].at[rs_sl, wave],
                                device_id=(peers_all[0],),
                                device_id_type=_MESH,
                            )

                        def _launch_wo_wave(
                            rs_sl: int,
                            wave: int,
                            r0_w: int,
                            rn_w: int,
                            ao_pad_rn: int,
                            wait_wo: bool,
                            release_wgu: bool,
                        ):
                            ao_ref = S["ao_v"].at[pl.ds(r0_w, ao_pad_rn)]
                            sc_wo_base = sc_layer_row(l_i, 4, N_WGU, TP)
                            if wait_wo:
                                _wait_draft_w(
                                    3,
                                    w["wo"].at[l_i, 0],
                                    w["s_wo"].at[l_i, 0] if use_fp4 else None,
                                )
                            # Unroll 4 peers/half inside the 3 compiled layer
                            # instances (l_i=0, rolled 1..3, l_i=4): static
                            # k_off/peer avoids dynamic SMEM lookup and lets
                            # LLO overlap peer j remote RS start with peer j+1
                            # MXU dot.
                            for j in range(4):
                                o_p = _dot_draft_ref(
                                    ao_ref,
                                    3,
                                    Q_DIM,
                                    HL,
                                    sc_wo_base + j,
                                    k_off=j * Q_DIM,
                                    s_row_off=j * (Q_DIM // NVFP4_QBLOCK),
                                    n_rows=rn_w,
                                )
                                S["send_hid"][rs_sl, j, pl.ds(r0_w, rn_w), :] = (
                                    _pack_bf16x2(o_p)
                                )
                                pltpu.make_async_remote_copy(
                                    src_ref=S["send_hid"].at[
                                        rs_sl, j, pl.ds(r0_w, rn_w), :
                                    ],
                                    dst_ref=S["pad_hid"].at[
                                        rs_sl, me, pl.ds(r0_w, rn_w), :
                                    ],
                                    send_sem=S["hid_ssems"].at[rs_sl, wave],
                                    recv_sem=S["hid_rsems"].at[rs_sl, wave],
                                    device_id=(peers_all[j],),
                                    device_id_type=_MESH,
                                ).start()
                            h1 = (
                                _start_draft_w(
                                    3,
                                    w["wgu"].at[l_i, 1],
                                    w["s_wgu"].at[l_i, 1] if use_fp4 else None,
                                )
                                if release_wgu
                                else None
                            )
                            if wait_wo:
                                _wait_draft_w(
                                    0,
                                    w["wo"].at[l_i, 1],
                                    w["s_wo"].at[l_i, 1] if use_fp4 else None,
                                )
                            for j in range(4):
                                p_i = 4 + j
                                o_p = _dot_draft_ref(
                                    ao_ref,
                                    0,
                                    Q_DIM,
                                    HL,
                                    sc_wo_base + p_i,
                                    k_off=j * Q_DIM,
                                    s_row_off=j * (Q_DIM // NVFP4_QBLOCK),
                                    n_rows=rn_w,
                                )
                                packed = _pack_bf16x2(o_p)
                                if p_i < TP - 1:
                                    S["send_hid"][rs_sl, p_i, pl.ds(r0_w, rn_w), :] = (
                                        packed
                                    )
                                    pltpu.make_async_remote_copy(
                                        src_ref=S["send_hid"].at[
                                            rs_sl, p_i, pl.ds(r0_w, rn_w), :
                                        ],
                                        dst_ref=S["pad_hid"].at[
                                            rs_sl, me, pl.ds(r0_w, rn_w), :
                                        ],
                                        send_sem=S["hid_ssems"].at[rs_sl, wave],
                                        recv_sem=S["hid_rsems"].at[rs_sl, wave],
                                        device_id=(peers_all[p_i],),
                                        device_id_type=_MESH,
                                    ).start()
                                else:
                                    S["pad_hid"][rs_sl, me, pl.ds(r0_w, rn_w), :] = (
                                        packed
                                    )
                            h2 = (
                                _start_draft_w(
                                    0,
                                    w["wgu"].at[l_i, 2],
                                    w["s_wgu"].at[l_i, 2] if use_fp4 else None,
                                )
                                if release_wgu
                                else None
                            )
                            return h1, h2

                        rs_slot = cur_hid_slot
                        ag_slot = cur_hid_slot ^ 1
                        if rolled:
                            _wait_send_rs_hid(rs_slot, 0, 0, R_CHUNK)
                        else:
                            _drain_hid(rs_slot)

                        def _attn_and_wo_b(b_i, wb_state):
                            wb_next = _attn_req_b(b_i, wb_state)

                            @pl.when(b_i == jnp.int32(wo_b0 - 1))
                            def _():
                                _launch_wo_wave(
                                    rs_slot,
                                    0,
                                    0,
                                    wo_r0,
                                    wo_r0,
                                    wait_wo=True,
                                    release_wgu=False,
                                )

                            if wo_b_mid < B_TILE:

                                @pl.when(b_i == jnp.int32(wo_b_mid - 1))
                                def _():
                                    rs0_wcp = _make_rs_wait_cp(rs_slot, 0, 0, wo_r0)
                                    for _ in range(TP - 1):
                                        rs0_wcp.wait_recv()
                                    _rs_reduce_conv_resid(
                                        rs_slot, ag_slot, b0_blk, b0_off, 0, wo_r0
                                    )
                                    _ag_hid_start_cc(ag_slot, wave=0, r0=0, rn=wo_r0)

                            return wb_next

                        # Single unified s3_attn loop avoids 3x static IMEM
                        # duplication of _attn_req_b across Wave 0 / 1a / 1b.
                        with _scope("s3_attn_wo0"):
                            wb_out = jax.lax.fori_loop(
                                0, B_TILE, _attn_and_wo_b, wb_init
                            )

                        # Prefetch next layer's b_i=0 KV ring into kv_k_v[0]/kv_v_v[0]
                        # immediately so its HBM read overlaps wo1 + MLP + next QKV.
                        if not is_last:

                            @pl.when(live_0)
                            def _():
                                pltpu.make_async_copy(
                                    kv_k_hbm.at[slot_first, l_i + 1].bitcast(
                                        jnp.uint32
                                    ),
                                    S["kv_k_v"].at[0],
                                    S["kv_sems"].at[0],
                                ).start()
                                pltpu.make_async_copy(
                                    kv_v_hbm.at[slot_first, l_i + 1].bitcast(
                                        jnp.uint32
                                    ),
                                    S["kv_v_v"].at[0],
                                    S["kv_sems"].at[1],
                                ).start()

                        with _scope("s3_wo_w1"):
                            h_wkp1 = _start_draft_w(
                                wkp1_slot,
                                w["wkp"].at[l_i, 1],
                                w["s_wkp"].at[l_i, 1] if use_fp4 else None,
                            )
                            h_wgu0 = _start_draft_w(
                                wgu0_slot,
                                w["wgu"].at[l_i, 0],
                                w["s_wgu"].at[l_i, 0] if use_fp4 else None,
                            )
                            rs0_wait_cp = _make_rs_wait_cp(rs_slot, 0, 0, wo_r0)
                            rs1_wait_cp = _make_rs_wait_cp(rs_slot, 1, wo_r0, wo_r1)
                            if wo_b_mid == B_TILE:
                                # Zero-a1b boundary case (bs=12, 13: Wave-1a
                                # reaches B_TILE): finish Wave-0 reduce + start
                                # AG0 cross-chip before wo1 streams RS1.
                                for _ in range(TP - 1):
                                    rs0_wait_cp.wait_recv()
                                _rs_reduce_conv_resid(
                                    rs_slot, ag_slot, b0_blk, b0_off, 0, wo_r0
                                )
                                ag0_own_cp, ag0_cross_cps = _ag_hid_start_cc(
                                    ag_slot, wave=0, r0=0, rn=wo_r0
                                )
                            else:
                                ag0_own_cp, ag0_cross_cps = _make_ag_cc_cps(
                                    ag_slot, wave=0, r0=0, rn=wo_r0
                                )
                            h_wgu1, h_wgu2 = _launch_wo_wave(
                                rs_slot,
                                1,
                                wo_r0,
                                wo_r1,
                                R_CHUNK_PAD16 - wo_r0,
                                wait_wo=False,
                                release_wgu=True,
                            )
                            # Overlap AG0 intra-chip D2D relays + Wave-0 MLP
                            # RMSNorm completely inside RS1 remote ICI flight.
                            ag0_cps = _ag_hid_finish_d2d(
                                ag_slot,
                                ag0_own_cp,
                                ag0_cross_cps,
                                wave=0,
                                r0=0,
                                rn=wo_r0,
                            )
                            _rms_from_pad_hid(ag_slot, 0, 5 + l_i, 0, wo_r0)
                            for _ in range(TP - 1):
                                rs1_wait_cp.wait_recv()
                            _rs_reduce_conv_resid(
                                rs_slot, ag_slot, b0_blk, b0_off, wo_r0, wo_r1
                            )
                            ag1_cps = _ag_hid_no_unpack(
                                ag_slot, wave=1, r0=wo_r0, rn=wo_r1
                            )
                            if not rolled:
                                pending_hid_sends[rs_slot] = [
                                    *([rs0_wait_cp] * (TP - 1)),
                                    *([rs1_wait_cp] * (TP - 1)),
                                ]
                                pending_hid_sends[ag_slot] = [*ag0_cps, *ag1_cps]
                                last_ag_slot = ag_slot
                            cur_ag_slot = ag_slot
                    else:
                        with _scope("s3_attn"):
                            if seed_only:
                                jax.lax.fori_loop(0, B_TILE, _attn_req_b, None)
                            else:
                                wb_out = jax.lax.fori_loop(
                                    0, B_TILE, _attn_req_b, wb_init
                                )
                        # Prefetch next layer's b_i=0 KV ring into kv_k_v[0]/kv_v_v[0]
                        # immediately so its HBM read overlaps wo + MLP + next QKV.
                        if not is_last:

                            @pl.when(live_0)
                            def _():
                                pltpu.make_async_copy(
                                    kv_k_hbm.at[slot_first, l_i + 1].bitcast(
                                        jnp.uint32
                                    ),
                                    S["kv_k_v"].at[0],
                                    S["kv_sems"].at[0],
                                ).start()
                                pltpu.make_async_copy(
                                    kv_v_hbm.at[slot_first, l_i + 1].bitcast(
                                        jnp.uint32
                                    ),
                                    S["kv_v_v"].at[0],
                                    S["kv_sems"].at[1],
                                ).start()

                        if not use_aux_vmem:
                            ao = S["ao_v"][pl.ds(0, R_CHUNK_PAD16), :][:R_CHUNK, :]

                # Coalesced wo (2 halves x 4 peers in pre-permuted diagonal-first order) + overlapped RS.
                if not split_wo:
                    with _scope("s3_wo_rs"):
                        if BS > 1:
                            # Deferred past s3_attn so 10 MiB of wgu0+wkp1 never HoL-block
                            # per-request KV ring reads; launch compact wkp1 (2 MiB) first.
                            h_wkp1 = _start_draft_w(
                                wkp1_slot,
                                w["wkp"].at[l_i, 1],
                                w["s_wkp"].at[l_i, 1] if use_fp4 else None,
                            )
                            h_wgu0 = _start_draft_w(
                                wgu0_slot,
                                w["wgu"].at[l_i, 0],
                                w["s_wgu"].at[l_i, 0] if use_fp4 else None,
                            )
                        rs_slot = hid_slot
                        hid_slot ^= 1
                        _drain_hid(rs_slot)
                        rs_cps = []
                        _wait_w(h_wo0)
                        for j in range(4):
                            if use_aux_vmem:
                                o_p = _dot_draft_ref(
                                    S["ao_v"].at[pl.ds(0, R_CHUNK_PAD16)],
                                    3,
                                    Q_DIM,
                                    HL,
                                    sc_layer_row(l_i, 4 + j, N_WGU, TP),
                                    k_off=j * Q_DIM,
                                    s_row_off=j * (Q_DIM // NVFP4_QBLOCK),
                                    n_rows=R_CHUNK,
                                )
                            else:
                                o_p = _dot_draft(
                                    ao,
                                    3,
                                    Q_DIM,
                                    HL,
                                    sc_layer_row(l_i, 4 + j, N_WGU, TP),
                                    k_off=j * Q_DIM,
                                    s_row_off=j * (Q_DIM // NVFP4_QBLOCK),
                                )
                            S["send_hid"][rs_slot, j] = _pack_bf16x2(o_p)
                            cp = pltpu.make_async_remote_copy(
                                src_ref=S["send_hid"].at[rs_slot, j],
                                dst_ref=S["pad_hid"].at[rs_slot, me],
                                send_sem=S["hid_ssems"].at[rs_slot, 0],
                                recv_sem=S["hid_rsems"].at[rs_slot, 0],
                                device_id=(peers_all[j],),
                                device_id_type=_MESH,
                            )
                            cp.start()
                            rs_cps.append(cp)
                        h_wgu1 = _start_draft_w(
                            3,
                            w["wgu"].at[l_i, 1],
                            w["s_wgu"].at[l_i, 1] if use_fp4 else None,
                        )

                        _wait_w(h_wo1)
                        o_local_f32 = None
                        for j in range(4):
                            p_i = 4 + j
                            if use_aux_vmem:
                                o_p = _dot_draft_ref(
                                    S["ao_v"].at[pl.ds(0, R_CHUNK_PAD16)],
                                    0,
                                    Q_DIM,
                                    HL,
                                    sc_layer_row(l_i, 4 + p_i, N_WGU, TP),
                                    k_off=j * Q_DIM,
                                    s_row_off=j * (Q_DIM // NVFP4_QBLOCK),
                                    n_rows=R_CHUNK,
                                )
                            else:
                                o_p = _dot_draft(
                                    ao,
                                    0,
                                    Q_DIM,
                                    HL,
                                    sc_layer_row(l_i, 4 + p_i, N_WGU, TP),
                                    k_off=j * Q_DIM,
                                    s_row_off=j * (Q_DIM // NVFP4_QBLOCK),
                                )
                            if p_i < TP - 1:
                                S["send_hid"][rs_slot, p_i] = _pack_bf16x2(o_p)
                                cp = pltpu.make_async_remote_copy(
                                    src_ref=S["send_hid"].at[rs_slot, p_i],
                                    dst_ref=S["pad_hid"].at[rs_slot, me],
                                    send_sem=S["hid_ssems"].at[rs_slot, 0],
                                    recv_sem=S["hid_rsems"].at[rs_slot, 0],
                                    device_id=(peers_all[p_i],),
                                    device_id_type=_MESH,
                                )
                                cp.start()
                                rs_cps.append(cp)
                            elif use_aux_vmem:
                                S["pad_hid"][rs_slot, me] = _pack_bf16x2(o_p)
                            else:
                                o_local_f32 = o_p.astype(jnp.bfloat16).astype(
                                    jnp.float32
                                )
                        h_wgu2 = _start_draft_w(
                            0,
                            w["wgu"].at[l_i, 2],
                            w["s_wgu"].at[l_i, 2] if use_fp4 else None,
                        )

                        if use_aux_vmem:
                            ag_slot = hid_slot
                            _drain_hid(ag_slot)
                            # Overlap e1_a = d1_a @ expand_f8 (4x512 cols -> idle
                            # send_hid[ag_slot, 0..3]) with RS remote ICI flight.
                            _hoist_e1_to_send_hid(ag_slot, d1_a)
                            for cp in rs_cps:
                                cp.wait_recv()
                            pending_hid_sends[rs_slot] = rs_cps
                            pending_hid_sends[ag_slot] = _finish_rs_conv_resid_and_ag(
                                rs_slot, ag_slot, b0_blk, b0_off
                            )
                            last_ag_slot = ag_slot
                            cur_ag_slot = ag_slot
                            hid_slot ^= 1
                        else:
                            for cp in rs_cps:
                                cp.wait_recv()
                            o_sum = o_local_f32
                            for r in range(TP):
                                o_sum = jnp.where(
                                    me == r,
                                    o_sum,
                                    o_sum + _unpack_bf16x2(S["pad_hid"][rs_slot, r]),
                                )
                            pending_hid_sends[rs_slot] = rs_cps
                            o_l = o_sum.astype(jnp.bfloat16)

                            e1_a = jnp.dot(
                                d1_a.astype(jnp.bfloat16),
                                expand_f8,
                                preferred_element_type=jnp.float32,
                            )
                            b1_a = S["base1_v"][pl.ds(b0_blk, 16), :]
                            o_fin_l = _grouped_conv_2tap(
                                o_l,
                                e1_a[:, :HL],
                                e1_a[:, HL:],
                                b1_a[b0_off : b0_off + 1],
                                b1_a[b0_off + 1 : b0_off + 2],
                            )
                            resid_l = (
                                resid_l.astype(jnp.float32)
                                + o_fin_l.astype(jnp.float32)
                            ).astype(jnp.bfloat16)
                            _drain_hid(hid_slot)
                            resid, pending_hid_sends[hid_slot] = _ag_hid(
                                hid_slot, resid_l
                            )
                            hid_slot ^= 1

                # ---------------- MLP sublayer ----------------
                with _scope("s3_mlp_gu"):
                    if rolled:
                        b0_rm = l_i * jnp.int32(4) + jnp.int32(2)
                        b0_blkm = 0
                        b0_offm = b0_rm
                    else:
                        b0_rm = (l_i * 2 + 1) * 2
                        b0_blkm = (b0_rm // 16) * 16
                        b0_offm = b0_rm - b0_blkm
                    if use_aux_vmem:
                        if split_wo:
                            _rms_from_pad_hid(cur_ag_slot, 0, 5 + l_i, wo_r0, R_CHUNK)
                        else:
                            _rms_from_pad_hid(cur_ag_slot, 0, 5 + l_i)
                        _wait_w(h_wkp1)
                        kp_m = _dot_draft_ref(
                            S["aux_v"].at[0],
                            wkp1_slot,
                            HIDDEN,
                            256,
                            sc_layer_row(l_i, 1, N_WGU, TP),
                        )
                        d0_m, d1_m = kp_m[:, :128], kp_m[:, 128:]

                        h_wgu3 = _start_draft_w(
                            wkp1_slot,
                            w["wgu"].at[l_i, 3],
                            w["s_wgu"].at[l_i, 3] if use_fp4 else None,
                        )
                        if rolled:
                            _wait_send_d0_pair_route(1)
                            _ag_d0_and_conv(1, d0_m, b0_rm)
                        else:
                            _drain_d0(d0_slot)
                            cps_d0_m = _ag_d0_and_conv(d0_slot, d0_m, b0_rm)
                            pending_d0_sends[d0_slot] = cps_d0_m
                            d0_slot ^= 1
                    else:
                        xn2 = _rms(resid, norms_all[5 + l_i : 6 + l_i, :])
                        _wait_w(h_wkp1)
                        kp_m = _dot_draft(
                            xn2, 2, HIDDEN, 256, sc_layer_row(l_i, 1, N_WGU, TP)
                        )
                        d0_m, d1_m = kp_m[:, :128], kp_m[:, 128:]

                        h_wgu3 = _start_draft_w(
                            2,
                            w["wgu"].at[l_i, 3],
                            w["s_wgu"].at[l_i, 3] if use_fp4 else None,
                        )
                        _drain_d0(d0_slot)
                        cps_d0_m = _ag_d0(d0_slot, d0_m)

                        xm_parts = []
                        for r in range(TP):
                            e = jnp.dot(
                                S["pad_d0"][d0_slot, r][:R_CHUNK, :],
                                expand_f8,
                                preferred_element_type=jnp.float32,
                            )
                            bt = S["base0_v"][pl.ds(b0_blkm, 16), pl.ds(r * HL, HL)]
                            xm_parts.append(
                                _grouped_conv_2tap(
                                    xn2[:, r * HL : (r + 1) * HL],
                                    e[:, :HL],
                                    e[:, HL:],
                                    bt[b0_offm : b0_offm + 1],
                                    bt[b0_offm + 1 : b0_offm + 2],
                                )
                            )
                        pending_d0_sends[d0_slot] = cps_d0_m
                        d0_slot ^= 1
                        xm = jnp.concatenate(xm_parts, axis=1)

                    if roll_wgu:
                        # Single rolled fori_loop(0, N_WGU) with cyclic slot map
                        # s(c) = (c + 2) & 3 -> (2, 3, 0, 1) eliminates duplicate
                        # K=8192 matmul codegen across wgu/wd prefetch regimes.
                        gu_slots = (2, 3, 0, 1)
                        sc_gu_base = jnp.int32(sc_layer_row(l_i, 4 + TP, N_WGU, TP))

                        def _gu_body(c, _):
                            s = (c + jnp.int32(2)) & jnp.int32(3)
                            _wait_draft_w(
                                s,
                                w["wgu"].at[l_i, c],
                                w["s_wgu"].at[l_i, c] if use_fp4 else None,
                            )
                            gu_c = _dot_draft_ref(
                                S["aux_v"].at[1],
                                s,
                                HIDDEN,
                                1024,
                                sc_gu_base + c,
                            )
                            if N_WGU > 4:

                                @pl.when(c < jnp.int32(N_WGU - 4))
                                def _():
                                    _start_draft_w(
                                        s,
                                        w["wgu"].at[l_i, c + jnp.int32(4)],
                                        w["s_wgu"].at[l_i, c + jnp.int32(4)]
                                        if use_fp4
                                        else None,
                                    )

                            @pl.when(c >= jnp.int32(N_WGU - 4))
                            def _():
                                wi = c - jnp.int32(N_WGU - 4)
                                _start_draft_w(
                                    s,
                                    w["wd"].at[l_i, wi],
                                    w["s_wd"].at[l_i, wi] if use_fp4 else None,
                                )

                            g_c, u_c = (
                                gu_c[:, :WGU_HALF_COLS],
                                gu_c[:, WGU_HALF_COLS:],
                            )
                            act_c = (g_c * jax.nn.sigmoid(g_c) * u_c).astype(
                                jnp.bfloat16
                            )
                            col_c = pl.multiple_of(c * jnp.int32(WGU_HALF_COLS), 128)
                            S["aux_v"][0, :, pl.ds(col_c, WGU_HALF_COLS)] = act_c
                            return None

                        jax.lax.fori_loop(0, N_WGU, _gu_body, None)
                        wd_handles = None
                        act = None
                    else:
                        gu_slots = (1, 3, 0, 2)
                        gu_handles = [h_wgu0, h_wgu1, h_wgu2, h_wgu3] + [None] * (
                            N_WGU - 4
                        )
                        wd_handles = [None, None, None, None]
                        act_parts = []
                        for c in range(N_WGU):
                            s = gu_slots[c & 3]
                            _wait_w(gu_handles[c])
                            if use_aux_vmem:
                                gu_c = _dot_draft_ref(
                                    S["aux_v"].at[1],
                                    s,
                                    HIDDEN,
                                    1024,
                                    sc_layer_row(l_i, 4 + TP + c, N_WGU, TP),
                                )
                            else:
                                gu_c = _dot_draft(
                                    xm,
                                    s,
                                    HIDDEN,
                                    1024,
                                    sc_layer_row(l_i, 4 + TP + c, N_WGU, TP),
                                )
                            if c + 4 < N_WGU:
                                gu_handles[c + 4] = _start_draft_w(
                                    s,
                                    w["wgu"].at[l_i, c + 4],
                                    w["s_wgu"].at[l_i, c + 4] if use_fp4 else None,
                                )
                            else:
                                wi = c - (N_WGU - 4)
                                if wi < 4:
                                    wd_handles[wi] = _start_draft_w(
                                        s,
                                        w["wd"].at[l_i, wi],
                                        w["s_wd"].at[l_i, wi] if use_fp4 else None,
                                    )
                            g_c, u_c = (
                                gu_c[:, :WGU_HALF_COLS],
                                gu_c[:, WGU_HALF_COLS:],
                            )
                            act_c = (g_c * jax.nn.sigmoid(g_c) * u_c).astype(
                                jnp.bfloat16
                            )
                            if use_aux_vmem:
                                S["aux_v"][
                                    0, :, pl.ds(c * WGU_HALF_COLS, WGU_HALF_COLS)
                                ] = act_c
                            else:
                                act_parts.append(act_c)
                        act = (
                            None if use_aux_vmem else jnp.concatenate(act_parts, axis=1)
                        )

                with _scope("s3_mlp_wd_rs"):
                    wd_slots = tuple(gu_slots[(N_WGU - 4 + wi) & 3] for wi in range(4))
                    if rolled:
                        rs_slot = cur_hid_slot
                        _wait_send_rs_hid(rs_slot, 0, 0, wo_r0)
                        _wait_send_rs_hid(rs_slot, 1, wo_r0, wo_r1)
                    else:
                        rs_slot = hid_slot
                        hid_slot ^= 1
                        _drain_hid(rs_slot)
                    rs_cps = []
                    d_local_f32 = None
                    if roll_wgu:
                        sc_wd_base = jnp.int32(
                            sc_layer_row(l_i, 4 + TP + N_WGU, N_WGU, TP)
                        )

                        def _wd_pair_body(pair_i, _):
                            s = (jnp.int32(N_WGU - 2) + pair_i) & jnp.int32(3)
                            _wait_draft_w(
                                s,
                                w["wd"].at[l_i, pair_i],
                                w["s_wd"].at[l_i, pair_i] if use_fp4 else None,
                            )

                            # Unroll the 2-iteration peer pair (j=0, 1) inside
                            # the rolled 4-pair loop: static k_off=0 / k_off=IL,
                            # zero pl.when on j=0 (always p_i <= 6), and full
                            # VLIW overlap between j=0 RS send and j=1 MXU dot.
                            p0 = pair_i * jnp.int32(2)
                            d_p0 = _dot_draft_ref(
                                S["aux_v"].at[0],
                                s,
                                IL,
                                HL,
                                sc_wd_base + p0,
                                k_off=0,
                                s_row_off=0,
                            )
                            S["send_hid"][rs_slot, p0] = _pack_bf16x2(d_p0)
                            pltpu.make_async_remote_copy(
                                src_ref=S["send_hid"].at[rs_slot, p0],
                                dst_ref=S["pad_hid"].at[rs_slot, me],
                                send_sem=S["hid_ssems"].at[rs_slot, 0],
                                recv_sem=S["hid_rsems"].at[rs_slot, 0],
                                device_id=(_peer_at(p0),),
                                device_id_type=_MESH,
                            ).start()

                            p1 = p0 + jnp.int32(1)
                            d_p1 = _dot_draft_ref(
                                S["aux_v"].at[0],
                                s,
                                IL,
                                HL,
                                sc_wd_base + p1,
                                k_off=IL,
                                s_row_off=IL // NVFP4_QBLOCK,
                            )
                            packed1 = _pack_bf16x2(d_p1)

                            @pl.when(p1 < jnp.int32(TP - 1))
                            def _():
                                S["send_hid"][rs_slot, p1] = packed1
                                pltpu.make_async_remote_copy(
                                    src_ref=S["send_hid"].at[rs_slot, p1],
                                    dst_ref=S["pad_hid"].at[rs_slot, me],
                                    send_sem=S["hid_ssems"].at[rs_slot, 0],
                                    recv_sem=S["hid_rsems"].at[rs_slot, 0],
                                    device_id=(_peer_at(p1),),
                                    device_id_type=_MESH,
                                ).start()

                            @pl.when(p1 == jnp.int32(TP - 1))
                            def _():
                                S["pad_hid"][rs_slot, me] = packed1

                            @pl.when(s == jnp.int32(0))
                            def _():
                                if not is_last:
                                    _start_draft_w(
                                        0,
                                        w["wkp"].at[l_i + 1, 0],
                                        w["s_wkp"].at[l_i + 1, 0] if use_fp4 else None,
                                    )
                                elif fp4_dlm:
                                    lm_fp4_32 = w["lm_fp4"].bitcast(jnp.uint32)
                                    _start_fp4(0, lm_fp4_32.at[0], w["lm_fp4_s"].at[0])
                                else:
                                    lm_f8_32 = w["lm_fp8"].bitcast(jnp.uint32)
                                    _start_w(0, lm_f8_32.at[0])

                            @pl.when(s == jnp.int32(1))
                            def _():
                                if not is_last:
                                    _start_draft_w(
                                        1,
                                        w["wq"].at[l_i + 1],
                                        w["s_wq"].at[l_i + 1] if use_fp4 else None,
                                    )
                                elif LM_CHUNKS > 1:
                                    if fp4_dlm:
                                        lm_fp4_32 = w["lm_fp4"].bitcast(jnp.uint32)
                                        _start_fp4(
                                            1, lm_fp4_32.at[1], w["lm_fp4_s"].at[1]
                                        )
                                    else:
                                        lm_f8_32 = w["lm_fp8"].bitcast(jnp.uint32)
                                        _start_w(1, lm_f8_32.at[1])

                            return None

                        jax.lax.fori_loop(0, 4, _wd_pair_body, None)
                        wd_rs_wcp = pltpu.make_async_remote_copy(
                            src_ref=S["send_hid"].at[rs_slot, 0],
                            dst_ref=S["pad_hid"].at[rs_slot, me],
                            send_sem=S["hid_ssems"].at[rs_slot, 0],
                            recv_sem=S["hid_rsems"].at[rs_slot, 0],
                            device_id=(peers_all[0],),
                            device_id_type=_MESH,
                        )
                        rs_cps = [wd_rs_wcp] * (TP - 1)
                    else:
                        for pair_i in range(4):
                            s = wd_slots[pair_i]
                            _wait_w(wd_handles[pair_i])
                            for j in range(2):
                                p_i = pair_i * 2 + j
                                if use_aux_vmem:
                                    d_p = _dot_draft_ref(
                                        S["aux_v"].at[0],
                                        s,
                                        IL,
                                        HL,
                                        sc_layer_row(
                                            l_i, 4 + TP + N_WGU + p_i, N_WGU, TP
                                        ),
                                        k_off=j * IL,
                                        s_row_off=j * (IL // NVFP4_QBLOCK),
                                    )
                                else:
                                    d_p = _dot_draft(
                                        act,
                                        s,
                                        IL,
                                        HL,
                                        sc_layer_row(
                                            l_i, 4 + TP + N_WGU + p_i, N_WGU, TP
                                        ),
                                        k_off=j * IL,
                                        s_row_off=j * (IL // NVFP4_QBLOCK),
                                    )
                                if p_i < TP - 1:
                                    S["send_hid"][rs_slot, p_i] = _pack_bf16x2(d_p)
                                    cp = pltpu.make_async_remote_copy(
                                        src_ref=S["send_hid"].at[rs_slot, p_i],
                                        dst_ref=S["pad_hid"].at[rs_slot, me],
                                        send_sem=S["hid_ssems"].at[rs_slot, 0],
                                        recv_sem=S["hid_rsems"].at[rs_slot, 0],
                                        device_id=(peers_all[p_i],),
                                        device_id_type=_MESH,
                                    )
                                    cp.start()
                                    rs_cps.append(cp)
                                elif use_aux_vmem:
                                    S["pad_hid"][rs_slot, me] = _pack_bf16x2(d_p)
                                else:
                                    d_local_f32 = d_p.astype(jnp.bfloat16).astype(
                                        jnp.float32
                                    )
                            # Release w_ring slots 0 and 1 immediately after their 2 wd
                            # dots so next layer's wkp0/wq (or Stage-4 lm[0..1]) overlap
                            # wd RS + AG.
                            if s == 0:
                                if l_i + 1 < N_LAYERS:
                                    h_wkp0 = _start_draft_w(
                                        0,
                                        w["wkp"].at[l_i + 1, 0],
                                        w["s_wkp"].at[l_i + 1, 0] if use_fp4 else None,
                                    )
                                elif fp4_dlm:
                                    lm_fp4_32 = w["lm_fp4"].bitcast(jnp.uint32)
                                    _start_fp4(0, lm_fp4_32.at[0], w["lm_fp4_s"].at[0])
                                else:
                                    lm_f8_32 = w["lm_fp8"].bitcast(jnp.uint32)
                                    _start_w(0, lm_f8_32.at[0])
                            elif s == 1:
                                if l_i + 1 < N_LAYERS:
                                    h_wq = _start_draft_w(
                                        1,
                                        w["wq"].at[l_i + 1],
                                        w["s_wq"].at[l_i + 1] if use_fp4 else None,
                                    )
                                elif LM_CHUNKS > 1:
                                    if fp4_dlm:
                                        lm_fp4_32 = w["lm_fp4"].bitcast(jnp.uint32)
                                        _start_fp4(
                                            1, lm_fp4_32.at[1], w["lm_fp4_s"].at[1]
                                        )
                                    else:
                                        lm_f8_32 = w["lm_fp8"].bitcast(jnp.uint32)
                                        _start_w(1, lm_f8_32.at[1])

                    if use_aux_vmem:
                        if rolled:
                            ag_slot = cur_hid_slot ^ 1
                            _wait_send_ag_hid(ag_slot, 0, 0, wo_r0)
                            _wait_send_ag_hid(ag_slot, 1, wo_r0, wo_r1)
                        else:
                            ag_slot = hid_slot
                            _drain_hid(ag_slot)
                        # Overlap e1_m = d1_m @ expand_f8 with RS remote ICI flight.
                        _hoist_e1_to_send_hid(ag_slot, d1_m)
                        for cp in rs_cps:
                            cp.wait_recv()
                        if not rolled:
                            pending_hid_sends[rs_slot] = rs_cps
                        if split_wd_ag:
                            with _scope("s3_wd_ag"):
                                # 2-wave row-split post-RS reduce + AG:
                                # overlap Wave-1 reduce with AG0 cross-chip, and
                                # overlap AG0 D2D + next sublayer Wave-0 RMSNorm
                                # with AG1 cross-chip (zero extra MXU/VMEM).
                                _rs_reduce_conv_resid(
                                    rs_slot, ag_slot, b0_blkm, b0_offm, 0, wd_r0
                                )
                                ag0_own_cp, ag0_cc = _ag_hid_start_cc(
                                    ag_slot, wave=0, r0=0, rn=wd_r0
                                )
                                _rs_reduce_conv_resid(
                                    rs_slot, ag_slot, b0_blkm, b0_offm, wd_r0, wd_r1
                                )
                                ag1_own_cp, ag1_cc = _ag_hid_start_cc(
                                    ag_slot, wave=1, r0=wd_r0, rn=wd_r1
                                )
                                ag0_cps = _ag_hid_finish_d2d(
                                    ag_slot,
                                    ag0_own_cp,
                                    ag0_cc,
                                    wave=0,
                                    r0=0,
                                    rn=wd_r0,
                                )
                                next_norm_row = (l_i + 1) if (not is_last) else 10
                                _rms_from_pad_hid(ag_slot, 0, next_norm_row, 0, wd_r0)
                                ag1_cps = _ag_hid_finish_d2d(
                                    ag_slot,
                                    ag1_own_cp,
                                    ag1_cc,
                                    wave=1,
                                    r0=wd_r0,
                                    rn=wd_r1,
                                )
                                if not rolled:
                                    pending_hid_sends[ag_slot] = [*ag0_cps, *ag1_cps]
                        else:
                            ag_full_cps = _finish_rs_conv_resid_and_ag(
                                rs_slot, ag_slot, b0_blkm, b0_offm
                            )
                            if not rolled:
                                pending_hid_sends[ag_slot] = ag_full_cps
                        if not rolled:
                            last_ag_slot = ag_slot
                            hid_slot ^= 1
                    else:
                        for cp in rs_cps:
                            cp.wait_recv()
                        d_sum = d_local_f32
                        for r in range(TP):
                            d_sum = jnp.where(
                                me == r,
                                d_sum,
                                d_sum + _unpack_bf16x2(S["pad_hid"][rs_slot, r]),
                            )
                        pending_hid_sends[rs_slot] = rs_cps
                        d_l = d_sum.astype(jnp.bfloat16)

                        e1_m = jnp.dot(
                            d1_m.astype(jnp.bfloat16),
                            expand_f8,
                            preferred_element_type=jnp.float32,
                        )
                        b1_m = S["base1_v"][pl.ds(b0_blkm, 16), :]
                        d_fin_l = _grouped_conv_2tap(
                            d_l,
                            e1_m[:, :HL],
                            e1_m[:, HL:],
                            b1_m[b0_offm : b0_offm + 1],
                            b1_m[b0_offm + 1 : b0_offm + 2],
                        )
                        resid_l = (
                            resid_l.astype(jnp.float32) + d_fin_l.astype(jnp.float32)
                        ).astype(jnp.bfloat16)
                        _drain_hid(hid_slot)
                        resid, pending_hid_sends[hid_slot] = _ag_hid(hid_slot, resid_l)
                        hid_slot ^= 1

                return wb_out

            if roll_mid_layers:
                prev_wb_state = _run_stage3_layer(
                    0,
                    is_first=True,
                    is_last=False,
                    rolled=False,
                    wb_in=prev_wb_state,
                )
                if d0_slot != 0 or last_ag_slot != (hid_slot ^ 1):
                    raise RuntimeError(
                        "Rolled middle layers require invariant slot parity, got "
                        f"d0_slot={d0_slot}, hid_slot={hid_slot}, "
                        f"last_ag_slot={last_ag_slot}"
                    )
                hid_slot_mid = hid_slot
                prev_wb_state = jax.lax.fori_loop(
                    1,
                    N_LAYERS - 1,
                    lambda li, st: _run_stage3_layer(
                        li,
                        is_first=False,
                        is_last=False,
                        rolled=True,
                        wb_in=st,
                        hid_slot_fixed=hid_slot_mid,
                    ),
                    prev_wb_state,
                )
                prev_wb_state = _run_stage3_layer(
                    N_LAYERS - 1,
                    is_first=False,
                    is_last=True,
                    rolled=False,
                    wb_in=prev_wb_state,
                )
            else:
                for l_i in range(N_LAYERS):
                    prev_wb_state = _run_stage3_layer(
                        l_i,
                        is_first=(l_i == 0),
                        is_last=(l_i + 1 == N_LAYERS),
                        rolled=False,
                        wb_in=prev_wb_state,
                    )

            # Drain deferred Stage-3 d0 sends now so pad_d0[0] is idle if cold
            # s4_fb runs, and wait remaining overlapped KV writebacks.
            _drain_d0(0)
            _drain_d0(1)
            if not seed_only:
                if BS == 1:
                    for s_kv in range(2):
                        if kv_wcps[s_kv][0] is not None:

                            @pl.when(live_0)
                            def _():
                                kv_wcps[s_kv][0].wait()
                                kv_wcps[s_kv][1].wait()
                else:
                    _drain_wb_state(prev_wb_state, N_LAYERS - 1)

            # =================================================================
            # STAGE 4: final_norm + Draft FP8 lm_head + CandidateSelector + Prefetch
            # =================================================================
            if use_aux_vmem:
                if split_wd_ag:
                    _rms_from_pad_hid(last_ag_slot, 0, 10, wd_r0, R_CHUNK)
                else:
                    _rms_from_pad_hid(last_ag_slot, 0, 10)

                def _pack_s4_slots(ci, _):
                    c0 = pl.multiple_of(ci * jnp.int32(256), 128)
                    hd_c = S["aux_v"][0, :, pl.ds(c0, 256)]
                    slot_parts = [
                        hd_c[bi * Q + 1 : bi * Q + Q, :] for bi in range(B_TILE)
                    ]
                    if R_CHUNK > B_TILE * GAMMA:
                        slot_parts.append(
                            jnp.zeros((R_CHUNK - B_TILE * GAMMA, 256), jnp.bfloat16)
                        )
                    S["aux_v"][1, :, pl.ds(c0, 256)] = jnp.concatenate(
                        slot_parts, axis=0
                    )
                    return None

                jax.lax.fori_loop(0, HIDDEN // 256, _pack_s4_slots, None)
                h_slots = None
            else:
                h_draft = _rms(resid, norms_all[10:11, :])
                if BS == 1:
                    h_slots = jnp.concatenate(
                        [h_draft[1:], jnp.zeros((1, HIDDEN), jnp.bfloat16)], axis=0
                    )
                else:
                    slot_parts = [
                        h_draft[bi * Q + 1 : bi * Q + Q, :] for bi in range(B_TILE)
                    ]
                    if R_DRAFT > B_TILE * GAMMA:
                        slot_parts.append(
                            jnp.zeros((R_DRAFT - B_TILE * GAMMA, HIDDEN), jnp.bfloat16)
                        )
                    h_slots = jnp.concatenate(slot_parts, axis=0)

            # M=4 per-lane Top-M fits in 54 < 64 VREGs even at bs=16 (R_DRAFT=48)
            # with zero spills; global Top-16 certificate catches the ~4e-9/row
            # exact-overflow case in lockstep with zero hot-path SMEM bridges.
            if fp4_dlm:
                lm_fp4_32 = w["lm_fp4"].bitcast(jnp.uint32)
                lm_fp4_rows = HIDDEN // NVFP4_PACK
                lm_fp4_s_rows = HIDDEN // NVFP4_QBLOCK

                def _dlm_step(c, state):
                    s = jnp.bitwise_and(c, 3)
                    ns = jnp.bitwise_and(c + 2, 3)

                    @pl.when(c + 2 < LM_CHUNKS)
                    def _():
                        _start_fp4(ns, lm_fp4_32.at[c + 2], w["lm_fp4_s"].at[c + 2])

                    pltpu.make_async_copy(
                        lm_fp4_32.at[c],
                        w_ring.at[s, pl.ds(0, lm_fp4_rows), pl.ds(0, LM_TILE_COLS)],
                        w_sems.at[s],
                    ).wait()
                    pltpu.make_async_copy(
                        w["lm_fp4_s"].at[c],
                        S["s_ring"].at[
                            s, pl.ds(0, lm_fp4_s_rows), pl.ds(0, LM_TILE_COLS)
                        ],
                        S["s_sems"].at[s],
                    ).wait()
                    if use_aux_vmem:
                        logits = _dot_fp4_ref(
                            S["aux_v"].at[1], s, HIDDEN, LM_TILE_COLS, n_rows=R_DRAFT
                        )
                    else:
                        logits = _dot_fp4(h_slots, s, HIDDEN, LM_TILE_COLS)
                    valid = gamma_row_mask & (
                        (c * LM_TILE_COLS + iota_1024) < num_org_vocab
                    )
                    logits = jnp.where(valid, logits, jnp.float32(-1e30))
                    return _lane_topm_update(
                        logits, state, c, c * LM_TILE_COLS, R_DRAFT, 4
                    )

            else:
                lm_f8_32 = w["lm_fp8"].bitcast(jnp.uint32)

                def _dlm_step(c, state):
                    s = jnp.bitwise_and(c, 3)
                    ns = jnp.bitwise_and(c + 2, 3)

                    @pl.when(c + 2 < LM_CHUNKS)
                    def _():
                        _start_w(ns, lm_f8_32.at[c + 2])

                    pltpu.make_async_copy(
                        lm_f8_32.at[c], w_ring.at[s], w_sems.at[s]
                    ).wait()
                    if use_aux_vmem:
                        logits = _dot_fp8_ref(
                            S["aux_v"].at[1],
                            s,
                            HIDDEN,
                            1024,
                            _lm_sc_dyn(c),
                            n_rows=R_DRAFT,
                        )
                    else:
                        logits = _dot_fp8(h_slots, s, HIDDEN, 1024, _lm_sc_dyn(c))
                    valid = gamma_row_mask & (
                        (c * LM_TILE_COLS + iota_1024) < num_org_vocab
                    )
                    logits = jnp.where(valid, logits, jnp.float32(-1e30))
                    return _lane_topm_update(
                        logits, state, c, c * LM_TILE_COLS, R_DRAFT, 4
                    )

            with _scope("s4_dlm"):
                t16_state = jax.lax.fori_loop(
                    0, LM_CHUNKS, _dlm_step, _lane_topm_init(R_DRAFT, 4)
                )

            # Prefetch sel_proj halves before s4_fin + s4_ag so both 2 MiB reads
            # fully hide behind Top-16 merge and collective AG.
            sp_u32 = w["sel_proj"].bitcast(jnp.uint32)
            cp_sp0 = _start_w(0, sp_u32.at[0])
            cp_sp1 = _start_w(1, sp_u32.at[1])

            with _scope("s4_fin"):
                top_v_l, top_i_l, v_next_s4_l = _lane_topm_merge_local(t16_state)
                v_next_s4_max = jnp.max(v_next_s4_l, axis=1, keepdims=True)

            # Drain Stage-1 meta + Stage-3 hid send semaphores (all completed
            # >=45 us ago during s4_dlm) before s4_ag reuses pad_meta.
            if pending_s1_meta_cps is not None:
                for cp in pending_s1_meta_cps:
                    cp.wait_send()
                pending_s1_meta_cps = None
            _drain_hid(0)
            _drain_hid(1)

            with _scope("s4_ag"):
                g_top_i_l = top_i_l + vocab_start
                if 2 * SEL_TOPK <= TPU_LANES:
                    # Pack Top-16 scores (cols 0..15), global IDs (cols 16..31),
                    # and per-row max discarded logit v_next_s4_max (col 32) into
                    # a single [R_DRAFT, 128] u32 tile -> 1 pair-route AG, 0 extra bytes.
                    v_u32_s4 = jax.lax.bitcast_convert_type(top_v_l, jnp.uint32)
                    i_u32_s4 = jax.lax.bitcast_convert_type(g_top_i_l, jnp.uint32)
                    vn_u32_s4 = jax.lax.bitcast_convert_type(v_next_s4_max, jnp.uint32)
                    pack_s4 = jnp.where(
                        iota_128 < SEL_TOPK,
                        v_u32_s4,
                        jnp.where(
                            (iota_128 >= SEL_TOPK) & (iota_128 < 2 * SEL_TOPK),
                            pltpu.roll(i_u32_s4, SEL_TOPK, axis=1),
                            jnp.where(
                                iota_128 == 2 * SEL_TOPK,
                                vn_u32_s4,
                                jnp.uint32(0),
                            ),
                        ),
                    )
                    cps_s4_ag = _ag_meta(0, pack_s4, R_DRAFT)

                    all_v_128 = jnp.full((R_DRAFT, 128), jnp.float32(-1e30))
                    all_i_128 = jnp.zeros((R_DRAFT, 128), jnp.int32)
                    v_next_s4_global = jnp.full((R_DRAFT, 1), jnp.float32(-1e30))
                    for r in range(TP):
                        tile_r = S["pad_meta"][0, r, pl.ds(0, R_DRAFT)]
                        tv_r = jax.lax.bitcast_convert_type(tile_r, jnp.float32)
                        ti_r = jax.lax.bitcast_convert_type(tile_r, jnp.int32)
                        vn_r = jnp.max(
                            jnp.where(
                                iota_128 == 2 * SEL_TOPK,
                                tv_r,
                                jnp.float32(-1e30),
                            ),
                            axis=1,
                            keepdims=True,
                        )
                        v_next_s4_global = jnp.maximum(v_next_s4_global, vn_r)
                        in_r = (iota_128 >= r * SEL_TOPK) & (
                            iota_128 < (r + 1) * SEL_TOPK
                        )
                        v_sh = (r * SEL_TOPK) % TPU_LANES
                        i_sh = ((r - 1) * SEL_TOPK) % TPU_LANES
                        tv_s = tv_r if v_sh == 0 else pltpu.roll(tv_r, v_sh, axis=1)
                        ti_s = ti_r if i_sh == 0 else pltpu.roll(ti_r, i_sh, axis=1)
                        all_v_128 = jnp.where(in_r, tv_s, all_v_128)
                        all_i_128 = jnp.where(in_r, ti_s, all_i_128)
                else:
                    top_v_pack = jnp.where(iota_128 == SEL_TOPK, v_next_s4_max, top_v_l)
                    cps_s4_ag = _ag_meta_pair(
                        jax.lax.bitcast_convert_type(top_v_pack, jnp.uint32),
                        jax.lax.bitcast_convert_type(g_top_i_l, jnp.uint32),
                        R_DRAFT,
                    )
                    all_v_128 = jnp.full((R_DRAFT, 128), jnp.float32(-1e30))
                    all_i_128 = jnp.zeros((R_DRAFT, 128), jnp.int32)
                    v_next_s4_global = jnp.full((R_DRAFT, 1), jnp.float32(-1e30))
                    for r in range(TP):
                        tv_r = jax.lax.bitcast_convert_type(
                            S["pad_meta"][0, r, pl.ds(0, R_DRAFT)], jnp.float32
                        )
                        ti_r = jax.lax.bitcast_convert_type(
                            S["pad_meta"][1, r, pl.ds(0, R_DRAFT)], jnp.int32
                        )
                        vn_r = jnp.max(
                            jnp.where(iota_128 == SEL_TOPK, tv_r, jnp.float32(-1e30)),
                            axis=1,
                            keepdims=True,
                        )
                        v_next_s4_global = jnp.maximum(v_next_s4_global, vn_r)
                        in_r = (iota_128 >= r * SEL_TOPK) & (
                            iota_128 < (r + 1) * SEL_TOPK
                        )
                        all_v_128 = jnp.where(
                            in_r, pltpu.roll(tv_r, r * SEL_TOPK, axis=1), all_v_128
                        )
                        all_i_128 = jnp.where(
                            in_r, pltpu.roll(ti_r, r * SEL_TOPK, axis=1), all_i_128
                        )

                g_top_v, g_top_i_final = _bitonic_sort_128(
                    all_v_128, all_i_128, ascending=False
                )
                tau_g16 = jnp.max(
                    jnp.where(iota_128 == (SEL_TOPK - 1), g_top_v, jnp.float32(-1e30)),
                    axis=1,
                    keepdims=True,
                )
                ovf_s4 = jnp.max(
                    (
                        gamma_row_mask
                        & (v_next_s4_global >= tau_g16)
                        & (v_next_s4_global > jnp.float32(-1e29))
                    ).astype(jnp.int32)
                )
                unary_all = _scale_logits(
                    g_top_v, cfg.draft_output_mult, cfg.draft_softcap
                )

            def _start_succ16(slot_j: int):
                cps_j = []
                for c in range(SEL_TOPK):
                    tk = S["tmp_i32_s"][slot_j, c]
                    tb = _align_down_pow2(tk, 16)
                    cp = pltpu.make_async_copy(
                        w["sel_succ"].at[pl.ds(tb, 16), :],
                        S["sel_succ_v"].at[c],
                        S["sel_succ_sems"].at[c],
                    )
                    cp.start()
                    cps_j.append((cp, tk & 15))
                return cps_j

            def _start_succ_wave(w_i, bank, j_idx: int):
                def _start_one(k, _):
                    b_i = w_i * jnp.int32(WALK_WAVE) + k
                    valid_b = b_i < jnp.int32(B_TILE)
                    b_safe = jnp.minimum(b_i, jnp.int32(B_TILE - 1))
                    gb_safe = req_start + b_safe
                    live_b = valid_b & (req_meta_s[gb_safe, 3] != 0)
                    slot_idx = bank * jnp.int32(WALK_WAVE) + k
                    r_safe = b_safe * jnp.int32(GAMMA) + jnp.int32(j_idx)
                    r_row = r_safe & jnp.int32(7)
                    r_col0 = jax.lax.shift_right_logical(
                        r_safe, jnp.int32(3)
                    ) * jnp.int32(SEL_TOPK)

                    @pl.when(live_b)
                    def _():
                        for c in range(SEL_TOPK):
                            tk = S["tmp_i32_s"][r_row, r_col0 + c]
                            tb = _align_down_pow2(tk, 8)
                            pltpu.make_async_copy(
                                w["sel_succ"].at[pl.ds(tb, 8), :],
                                S["sel_succ_v"].at[slot_idx, c],
                                S["sel_succ_sems"].at[slot_idx],
                            ).start()

                    return None

                jax.lax.fori_loop(0, WALK_WAVE, _start_one, None)

            def _pack_s4_cids(cand_i: jax.Array, ovf_val) -> jax.Array:
                # Clip once in VPU so every SMEM reader (_start_succ16,
                # _start_succ_wave, _compute_one) skips 16x scalar clips.
                cand_c = jnp.clip(cand_i, jnp.int32(0), jnp.int32(VOCAB_SIZE - 1))
                if BS == 1:
                    return jnp.where(iota_128 == 127, ovf_val, cand_c)
                n_cid_blks = R_DRAFT // 8
                assert n_cid_blks * SEL_TOPK < TPU_LANES, (
                    f"Expected col 127 free in tmp_i32_s, got {n_cid_blks * SEL_TOPK}"
                )
                cid_pack = jnp.zeros((8, 128), jnp.int32)
                for blk_k in range(n_cid_blks):
                    blk_slice = cand_c[blk_k * 8 : (blk_k + 1) * 8, :]
                    shifted = pltpu.roll(blk_slice, blk_k * SEL_TOPK, axis=1)
                    in_blk = (iota_128 >= blk_k * SEL_TOPK) & (
                        iota_128 < (blk_k + 1) * SEL_TOPK
                    )
                    cid_pack = jnp.where(in_blk, shifted, cid_pack)
                return jnp.where(iota_128 == 127, ovf_val, cid_pack)

            with _scope("s4_sp"):
                S["topk_v"][pl.ds(0, R_DRAFT)] = unary_all
                S["topk_i"][pl.ds(0, R_DRAFT)] = g_top_i_final
                # Pack candidate IDs + global overflow flag (col 127) into one
                # (8, 128) SMEM bridge started before sel_proj so it hides completely.
                S["tmp_i32_v"][...] = _pack_s4_cids(g_top_i_final, ovf_s4)
                cp_cids = pltpu.make_async_copy(
                    S["tmp_i32_v"], S["tmp_i32_s"], msems.at[10]
                )
                cp_cids.start()

                if BS > 1:
                    # Launch all B_TILE j=0 sel_pred DMAs now so they hide behind sel_proj.
                    def _start_pred_j0(b_i, _):
                        gb = req_start + b_i

                        @pl.when(req_meta_s[gb, 3] != 0)
                        def _():
                            ptok = jnp.clip(
                                S["step_res_s"][b_i, 1],
                                jnp.int32(0),
                                jnp.int32(VOCAB_SIZE - 1),
                            )
                            pbase = _align_down_pow2(ptok, 8)
                            pltpu.make_async_copy(
                                w["sel_pred"].at[pl.ds(pbase, 8), :],
                                S["sel_pred_v"].at[b_i],
                                S["sel_pred_sems"].at[b_i],
                            ).start()

                        return None

                    jax.lax.fori_loop(0, B_TILE, _start_pred_j0, None)

                cp_sp0.wait()
                if use_aux_vmem:
                    hp0 = _dot_bf16_half_ref(
                        S["aux_v"].at[1], 0, 4096, SEL_RANK, x_col_off=0, n_rows=R_DRAFT
                    )
                    cp_sp1.wait()
                    h_proj_all = hp0 + _dot_bf16_half_ref(
                        S["aux_v"].at[1],
                        1,
                        4096,
                        SEL_RANK,
                        x_col_off=4096,
                        n_rows=R_DRAFT,
                    )
                else:
                    hp0 = _dot_bf16_half(h_slots[:, :4096], 0, 4096, SEL_RANK)
                    cp_sp1.wait()
                    h_proj_all = hp0 + _dot_bf16_half(
                        h_slots[:, 4096:], 1, 4096, SEL_RANK
                    )
                if BS > 1:
                    S["h_proj_v"][pl.ds(0, R_DRAFT)] = h_proj_all
                cp_cids.wait()

                @pl.when(S["tmp_i32_s"][0, 127] != 0)
                def _s4_global_exact_fallback():
                    with _scope("s4_fb"):
                        for cp in cps_s4_ag:
                            cp.wait_send()
                        _entry_barrier()
                        _exact_rescan_local(
                            gamma_row_mask,
                            R_DRAFT,
                            S["aux_v"].at[1] if use_aux_vmem else h_slots,
                            "nvfp4" if fp4_dlm else "fp8",
                            is_ref=use_aux_vmem,
                        )
                        ex_v_l = S["topk_v"][pl.ds(0, R_DRAFT)]
                        ex_i_l = S["topk_i"][pl.ds(0, R_DRAFT)] + vocab_start
                        if 2 * SEL_TOPK <= TPU_LANES:
                            v_u32_ex = jax.lax.bitcast_convert_type(ex_v_l, jnp.uint32)
                            i_u32_ex = jax.lax.bitcast_convert_type(ex_i_l, jnp.uint32)
                            pack_ex = jnp.where(
                                iota_128 < SEL_TOPK,
                                v_u32_ex,
                                jnp.where(
                                    (iota_128 >= SEL_TOPK) & (iota_128 < 2 * SEL_TOPK),
                                    pltpu.roll(i_u32_ex, SEL_TOPK, axis=1),
                                    jnp.uint32(0),
                                ),
                            )
                            _ag_meta(0, pack_ex, R_DRAFT)
                            ex_av = jnp.full((R_DRAFT, 128), jnp.float32(-1e30))
                            ex_ai = jnp.zeros((R_DRAFT, 128), jnp.int32)
                            for r in range(TP):
                                tile_r = S["pad_meta"][0, r, pl.ds(0, R_DRAFT)]
                                tv_r = jax.lax.bitcast_convert_type(tile_r, jnp.float32)
                                ti_r = jax.lax.bitcast_convert_type(tile_r, jnp.int32)
                                in_r = (iota_128 >= r * SEL_TOPK) & (
                                    iota_128 < (r + 1) * SEL_TOPK
                                )
                                v_sh = (r * SEL_TOPK) % TPU_LANES
                                i_sh = ((r - 1) * SEL_TOPK) % TPU_LANES
                                tv_s = (
                                    tv_r
                                    if v_sh == 0
                                    else pltpu.roll(tv_r, v_sh, axis=1)
                                )
                                ti_s = (
                                    ti_r
                                    if i_sh == 0
                                    else pltpu.roll(ti_r, i_sh, axis=1)
                                )
                                ex_av = jnp.where(in_r, tv_s, ex_av)
                                ex_ai = jnp.where(in_r, ti_s, ex_ai)
                        else:
                            _ag_meta_pair(
                                jax.lax.bitcast_convert_type(ex_v_l, jnp.uint32),
                                jax.lax.bitcast_convert_type(ex_i_l, jnp.uint32),
                                R_DRAFT,
                            )
                            ex_av = jnp.full((R_DRAFT, 128), jnp.float32(-1e30))
                            ex_ai = jnp.zeros((R_DRAFT, 128), jnp.int32)
                            for r in range(TP):
                                tv_r = jax.lax.bitcast_convert_type(
                                    S["pad_meta"][0, r, pl.ds(0, R_DRAFT)], jnp.float32
                                )
                                ti_r = jax.lax.bitcast_convert_type(
                                    S["pad_meta"][1, r, pl.ds(0, R_DRAFT)], jnp.int32
                                )
                                in_r = (iota_128 >= r * SEL_TOPK) & (
                                    iota_128 < (r + 1) * SEL_TOPK
                                )
                                ex_av = jnp.where(
                                    in_r, pltpu.roll(tv_r, r * SEL_TOPK, axis=1), ex_av
                                )
                                ex_ai = jnp.where(
                                    in_r, pltpu.roll(ti_r, r * SEL_TOPK, axis=1), ex_ai
                                )
                        ex_gv, ex_gi = _bitonic_sort_128(ex_av, ex_ai, ascending=False)
                        S["topk_v"][pl.ds(0, R_DRAFT)] = _scale_logits(
                            ex_gv, cfg.draft_output_mult, cfg.draft_softcap
                        )
                        S["topk_i"][pl.ds(0, R_DRAFT)] = ex_gi
                        S["tmp_i32_v"][...] = _pack_s4_cids(ex_gi, jnp.int32(0))
                        cp_ex_cids = pltpu.make_async_copy(
                            S["tmp_i32_v"], S["tmp_i32_s"], msems.at[10]
                        )
                        cp_ex_cids.start()
                        cp_ex_cids.wait()

                if BS == 1:
                    unary_all = S["topk_v"][pl.ds(0, R_DRAFT)]
                    g_top_i_final = S["topk_i"][pl.ds(0, R_DRAFT)]
                    succ_cps_0 = _start_succ16(0)
                else:
                    _start_succ_wave(jnp.int32(0), jnp.int32(0), 0)

            # Stage 4 uses rng_step + 1 after Stage 1 verified at rng_step (matching
            # SGLang where draft(t+1) follows verify(t)), and rng_step on seed_only.
            draft_rng_step = rng_step if seed_only else (rng_step + jnp.int32(1))

            if BS == 1:

                def _walk_and_store_bs1(pre_cp_p, pre_succ_cps):
                    gb = req_start
                    live_b = req_meta_s[gb, 3] != 0
                    top_k_b = req_meta_s[gb, 4]
                    temp_b = jnp.maximum(
                        jax.lax.bitcast_convert_type(req_meta_s[gb, 5], jnp.float32),
                        jnp.float32(1e-5),
                    )
                    is_greedy_b = top_k_b <= jnp.int32(1)
                    pred_tok = jnp.clip(
                        S["step_res_s"][0, 1],
                        jnp.int32(0),
                        jnp.int32(VOCAB_SIZE - 1),
                    )
                    unary_b = unary_all
                    cand_ids_b = g_top_i_final
                    h_proj_b = h_proj_all
                    cp_p = pre_cp_p
                    succ_cps = pre_succ_cps

                    draft_toks_row = jnp.zeros((8, 128), jnp.int32)
                    q_logits_out = jnp.full((8, 128), jnp.float32(-1e30))

                    for j in range(GAMMA):
                        cp_p.wait()
                        p_tile = S["sel_pred_v"][...].astype(jnp.float32)
                        p_row = jnp.sum(
                            jnp.where(
                                iota_16 == (pred_tok & 15), p_tile, jnp.float32(0.0)
                            ),
                            axis=0,
                            keepdims=True,
                        )
                        ph_j = p_row * h_proj_b[j : j + 1, :]

                        s_rows = []
                        for c in range(SEL_TOPK):
                            cp_c, off_c = succ_cps[c]
                            cp_c.wait()
                            s_tile = S["sel_succ_v"][c].astype(jnp.float32)
                            s_rows.append(
                                jnp.sum(
                                    jnp.where(
                                        iota_16 == off_c, s_tile, jnp.float32(0.0)
                                    ),
                                    axis=0,
                                    keepdims=True,
                                )
                            )
                        s_mat = jnp.concatenate(s_rows, axis=0)
                        dots_k = jnp.sum(s_mat * ph_j, axis=1, keepdims=True)
                        dots_128 = jnp.concatenate(
                            [
                                dots_k,
                                jnp.zeros((TPU_LANES - SEL_TOPK, 1), jnp.float32),
                            ],
                            axis=0,
                        )
                        edge_j = jnp.transpose(
                            jnp.broadcast_to(dots_128, (TPU_LANES, TPU_SUBLANES))
                        )

                        unary_j = jnp.broadcast_to(unary_b[j : j + 1, :], (8, 128))
                        cand_j = jnp.broadcast_to(cand_ids_b[j : j + 1, :], (8, 128))
                        scores_j = jnp.where(
                            iota_128 < SEL_TOPK, unary_j + edge_j, jnp.float32(-1e30)
                        )
                        q_logits_out = jnp.where(
                            iota_8_col == j, scores_j, q_logits_out
                        )

                        s_max = jnp.max(scores_j, axis=1, keepdims=True)
                        g_idx = jnp.min(
                            jnp.where(scores_j == s_max, iota_128, jnp.int32(128)),
                            axis=1,
                            keepdims=True,
                        )
                        if sampled:
                            sc_t = jnp.where(
                                iota_128 < SEL_TOPK,
                                scores_j / temp_b,
                                jnp.float32(-1e30),
                            )
                            sc_m = jnp.max(sc_t, axis=1, keepdims=True)
                            pr = jnp.where(
                                iota_128 < SEL_TOPK,
                                jnp.exp(sc_t - sc_m),
                                jnp.float32(0.0),
                            )
                            pr = pr / jnp.maximum(
                                jnp.sum(pr, axis=1, keepdims=True), jnp.float32(1e-30)
                            )
                            cdf = pr
                            for sh in (1, 2, 4, 8):
                                cdf = cdf + jnp.where(
                                    iota_128 >= sh,
                                    pltpu.roll(cdf, sh, axis=1),
                                    jnp.float32(0.0),
                                )
                            u_j = hash_uniforms_u32(
                                draft_rng_step,
                                STREAM_DRAFT,
                                jnp.full(
                                    (8, 1),
                                    (gb * jnp.int32(GAMMA) + jnp.int32(j)).astype(
                                        jnp.uint32
                                    ),
                                ),
                            )
                            s_idx = jnp.minimum(
                                jnp.sum(
                                    ((u_j >= cdf) & (iota_128 < SEL_TOPK)).astype(
                                        jnp.int32
                                    ),
                                    axis=1,
                                    keepdims=True,
                                ),
                                jnp.int32(SEL_TOPK - 1),
                            )
                            chosen_idx = jnp.where(is_greedy_b, g_idx, s_idx)
                        else:
                            chosen_idx = g_idx

                        tok_j_v = jnp.sum(
                            jnp.where(iota_128 == chosen_idx, cand_j, jnp.int32(0)),
                            axis=1,
                            keepdims=True,
                        )
                        draft_toks_row = jnp.where(
                            iota_128 == j,
                            jnp.broadcast_to(tok_j_v, (8, 128)),
                            draft_toks_row,
                        )

                        if j + 1 < GAMMA:
                            succ_cps = _start_succ16(j + 1)
                            S["tmp_i32_v"][...] = jnp.where(
                                iota_8_col == 7,
                                jnp.broadcast_to(tok_j_v, (8, 128)),
                                cand_ids_b,
                            )
                            cp_tk = pltpu.make_async_copy(
                                S["tmp_i32_v"], S["tmp_i32_s"], msems.at[10]
                            )
                            cp_tk.start()
                            cp_tk.wait()
                            pred_tok = jnp.clip(
                                S["tmp_i32_s"][7, 0],
                                jnp.int32(0),
                                jnp.int32(VOCAB_SIZE - 1),
                            )
                            pbase = _align_down_pow2(pred_tok, 16)
                            cp_p = pltpu.make_async_copy(
                                w["sel_pred"].at[pl.ds(pbase, 16), :],
                                S["sel_pred_v"],
                                S["sel_pred_sem"],
                            )
                            cp_p.start()

                    pref_ids_b = jnp.where(iota_8_col == 7, draft_toks_row, cand_ids_b)

                    @pl.when(live_b)
                    def _():
                        S["prev_ids_v"][...] = pref_ids_b
                        S["prev_ql_v"][...] = q_logits_out
                        cp_wi = pltpu.make_async_copy(
                            S["prev_ids_v"], new_pref_ids_out.at[0], msems.at[14]
                        )
                        cp_wq = pltpu.make_async_copy(
                            S["prev_ql_v"], new_pref_ql_out.at[0], msems.at[15]
                        )
                        cp_wi.start()
                        cp_wq.start()
                        cp_wi.wait()
                        cp_wq.wait()

                with _scope("s4_walk"):
                    _walk_and_store_bs1(c_sp_bon0, succ_cps_0)
            else:
                # Lockstep Stage-4 lattice walk across all B_TILE requests (D1):
                # Outer slot loop j = 0..GAMMA-1 reduces serial SMEM bridges from
                # B_TILE * GAMMA -> GAMMA (1 initial compact bridge + GAMMA - 1
                # token bridges) and pipelines sel_succ across 2 ping-pong banks of
                # WALK_WAVE requests even across j -> j + 1 boundaries.
                N_WAVES = (B_TILE + WALK_WAVE - 1) // WALK_WAVE
                S["walk_tok_v"][...] = jnp.zeros((8, 128), jnp.int32)

                with _scope("s4_walk"):
                    for j_idx in range(GAMMA):

                        def _wave_step(w_i, _, _j=j_idx):
                            bank = (jnp.int32(_j * N_WAVES) + w_i) & jnp.int32(1)
                            nbank = jnp.int32(1) - bank
                            if N_WAVES > 1:

                                @pl.when(w_i + 1 < N_WAVES)
                                def _():
                                    _start_succ_wave(w_i + 1, nbank, _j)

                            if _j + 1 < GAMMA:

                                @pl.when(w_i + 1 == N_WAVES)
                                def _():
                                    _start_succ_wave(jnp.int32(0), nbank, _j + 1)

                            def _compute_one(k, _):
                                b_i = w_i * jnp.int32(WALK_WAVE) + k
                                valid_b = b_i < jnp.int32(B_TILE)
                                b_safe = jnp.minimum(b_i, jnp.int32(B_TILE - 1))
                                gb_safe = req_start + b_safe
                                live_b = valid_b & (req_meta_s[gb_safe, 3] != 0)
                                slot_idx = bank * jnp.int32(WALK_WAVE) + k

                                @pl.when(live_b)
                                def _():
                                    r_safe = b_safe * jnp.int32(GAMMA) + jnp.int32(_j)
                                    r_row = r_safe & jnp.int32(7)
                                    r_col0 = jax.lax.shift_right_logical(
                                        r_safe, jnp.int32(3)
                                    ) * jnp.int32(SEL_TOPK)
                                    raw_pred = (
                                        S["step_res_s"][b_safe, 1]
                                        if _j == 0
                                        else S["walk_tok_s"][_j - 1, b_safe]
                                    )
                                    pred_tok = jnp.clip(
                                        raw_pred,
                                        jnp.int32(0),
                                        jnp.int32(VOCAB_SIZE - 1),
                                    )
                                    pbase = _align_down_pow2(pred_tok, 8)
                                    pltpu.make_async_copy(
                                        w["sel_pred"].at[pl.ds(pbase, 8), :],
                                        S["sel_pred_v"].at[b_safe],
                                        S["sel_pred_sems"].at[b_safe],
                                    ).wait()
                                    # Single byte-counted wait for all SEL_TOPK=16
                                    # (8, 256) sel_succ DMAs on slot_idx.
                                    wref = S["sel_succ_v"].at[slot_idx]
                                    pltpu.make_async_copy(
                                        wref, wref, S["sel_succ_sems"].at[slot_idx]
                                    ).wait()

                                    r_base = _align_down_pow2(r_safe, 8)
                                    r_off = r_safe & jnp.int32(7)
                                    unary_j_1 = jnp.sum(
                                        jnp.where(
                                            iota_8_col == r_off,
                                            S["topk_v"][pl.ds(r_base, 8), :],
                                            jnp.float32(0.0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    cand_j_1 = jnp.sum(
                                        jnp.where(
                                            iota_8_col == r_off,
                                            S["topk_i"][pl.ds(r_base, 8), :],
                                            jnp.int32(0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    h_proj_j_1 = jnp.sum(
                                        jnp.where(
                                            iota_8_col == r_off,
                                            S["h_proj_v"][pl.ds(r_base, 8), :],
                                            jnp.float32(0.0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )

                                    p_tile = S["sel_pred_v"][b_safe].astype(jnp.float32)
                                    p_row = jnp.sum(
                                        jnp.where(
                                            iota_8_col == (pred_tok & 7),
                                            p_tile,
                                            jnp.float32(0.0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    )
                                    ph_j = p_row * h_proj_j_1

                                    edge_j = jnp.zeros((8, 128), jnp.float32)
                                    for c in range(SEL_TOPK):
                                        tk_c = S["tmp_i32_s"][r_row, r_col0 + c]
                                        s_tile = S["sel_succ_v"][slot_idx, c].astype(
                                            jnp.float32
                                        )
                                        s_row = jnp.sum(
                                            jnp.where(
                                                iota_8_col == (tk_c & 7),
                                                s_tile,
                                                jnp.float32(0.0),
                                            ),
                                            axis=0,
                                            keepdims=True,
                                        )
                                        dot_c = jnp.sum(
                                            s_row * ph_j, axis=1, keepdims=True
                                        )
                                        edge_j = jnp.where(
                                            iota_128 == c,
                                            jnp.broadcast_to(dot_c, (8, 128)),
                                            edge_j,
                                        )

                                    unary_j = jnp.broadcast_to(unary_j_1, (8, 128))
                                    cand_j = jnp.broadcast_to(cand_j_1, (8, 128))
                                    scores_j = jnp.where(
                                        iota_128 < SEL_TOPK,
                                        unary_j + edge_j,
                                        jnp.float32(-1e30),
                                    )

                                    s_max = jnp.max(scores_j, axis=1, keepdims=True)
                                    g_idx = jnp.min(
                                        jnp.where(
                                            scores_j == s_max, iota_128, jnp.int32(128)
                                        ),
                                        axis=1,
                                        keepdims=True,
                                    )
                                    if sampled:
                                        top_k_b = req_meta_s[gb_safe, 4]
                                        temp_b = jnp.maximum(
                                            jax.lax.bitcast_convert_type(
                                                req_meta_s[gb_safe, 5], jnp.float32
                                            ),
                                            jnp.float32(1e-5),
                                        )
                                        is_greedy_b = top_k_b <= jnp.int32(1)
                                        sc_t = jnp.where(
                                            iota_128 < SEL_TOPK,
                                            scores_j / temp_b,
                                            jnp.float32(-1e30),
                                        )
                                        sc_m = jnp.max(sc_t, axis=1, keepdims=True)
                                        pr = jnp.where(
                                            iota_128 < SEL_TOPK,
                                            jnp.exp(sc_t - sc_m),
                                            jnp.float32(0.0),
                                        )
                                        pr = pr / jnp.maximum(
                                            jnp.sum(pr, axis=1, keepdims=True),
                                            jnp.float32(1e-30),
                                        )
                                        cdf = pr
                                        for sh in (1, 2, 4, 8):
                                            cdf = cdf + jnp.where(
                                                iota_128 >= sh,
                                                pltpu.roll(cdf, sh, axis=1),
                                                jnp.float32(0.0),
                                            )
                                        u_j = hash_uniforms_u32(
                                            draft_rng_step,
                                            STREAM_DRAFT,
                                            jnp.full(
                                                (8, 1),
                                                (
                                                    gb_safe * jnp.int32(GAMMA)
                                                    + jnp.int32(_j)
                                                ).astype(jnp.uint32),
                                            ),
                                        )
                                        s_idx = jnp.minimum(
                                            jnp.sum(
                                                (
                                                    (u_j >= cdf) & (iota_128 < SEL_TOPK)
                                                ).astype(jnp.int32),
                                                axis=1,
                                                keepdims=True,
                                            ),
                                            jnp.int32(SEL_TOPK - 1),
                                        )
                                        chosen_idx = jnp.where(
                                            is_greedy_b, g_idx, s_idx
                                        )
                                    else:
                                        chosen_idx = g_idx

                                    tok_j_v = jnp.sum(
                                        jnp.where(
                                            iota_128 == chosen_idx,
                                            cand_j,
                                            jnp.int32(0),
                                        ),
                                        axis=1,
                                        keepdims=True,
                                    )
                                    tok_j_tile = jnp.broadcast_to(tok_j_v, (8, 128))

                                    if _j == 0:
                                        prev_ids = jnp.where(
                                            iota_8_col == 0, cand_j, jnp.int32(0)
                                        )
                                        prev_ids = jnp.where(
                                            (iota_8_col == 7) & (iota_128 == 0),
                                            tok_j_tile,
                                            prev_ids,
                                        )
                                        S["prev_ids_v"][b_safe] = prev_ids
                                        S["prev_ql_v"][b_safe] = jnp.where(
                                            iota_8_col == 0,
                                            scores_j,
                                            jnp.float32(-1e30),
                                        )
                                    else:
                                        prev_ids = jnp.where(
                                            iota_8_col == _j,
                                            cand_j,
                                            S["prev_ids_v"][b_safe],
                                        )
                                        prev_ids = jnp.where(
                                            (iota_8_col == 7) & (iota_128 == _j),
                                            tok_j_tile,
                                            prev_ids,
                                        )
                                        S["prev_ids_v"][b_safe] = prev_ids
                                        S["prev_ql_v"][b_safe] = jnp.where(
                                            iota_8_col == _j,
                                            scores_j,
                                            S["prev_ql_v"][b_safe],
                                        )

                                    if _j + 1 < GAMMA:
                                        S["walk_tok_v"][...] = jnp.where(
                                            (iota_8_col == _j) & (iota_128 == b_safe),
                                            tok_j_tile,
                                            S["walk_tok_v"][...],
                                        )
                                    else:
                                        # sel_pred_sems[b_safe] is drained; reuse it for
                                        # parallel HBM writeback overlapped with later waves.
                                        pltpu.make_async_copy(
                                            S["prev_ids_v"].at[b_safe],
                                            new_pref_ids_out.at[gb_safe],
                                            S["sel_pred_sems"].at[b_safe],
                                        ).start()
                                        pltpu.make_async_copy(
                                            S["prev_ql_v"].at[b_safe],
                                            new_pref_ql_out.at[gb_safe],
                                            S["sel_pred_sems"].at[b_safe],
                                        ).start()

                                return None

                            jax.lax.fori_loop(0, WALK_WAVE, _compute_one, None)
                            return None

                        if N_WAVES == 1:
                            _wave_step(jnp.int32(0), None)
                        else:
                            jax.lax.fori_loop(0, N_WAVES, _wave_step, None)

                        if j_idx + 1 < GAMMA:
                            cp_wt = pltpu.make_async_copy(
                                S["walk_tok_v"], S["walk_tok_s"], msems.at[10]
                            )
                            cp_wt.start()
                            cp_wt.wait()

                            def _start_pred_next(b_i, _, _j=j_idx):
                                gb = req_start + b_i

                                @pl.when(req_meta_s[gb, 3] != 0)
                                def _():
                                    ptok = jnp.clip(
                                        S["walk_tok_s"][_j, b_i],
                                        jnp.int32(0),
                                        jnp.int32(VOCAB_SIZE - 1),
                                    )
                                    pbase = _align_down_pow2(ptok, 8)
                                    pltpu.make_async_copy(
                                        w["sel_pred"].at[pl.ds(pbase, 8), :],
                                        S["sel_pred_v"].at[b_i],
                                        S["sel_pred_sems"].at[b_i],
                                    ).start()

                                return None

                            jax.lax.fori_loop(0, B_TILE, _start_pred_next, None)

                    def _wait_pref_wb(b_i, _):
                        gb = req_start + b_i

                        @pl.when(req_meta_s[gb, 3] != 0)
                        def _():
                            pltpu.make_async_copy(
                                S["prev_ids_v"].at[b_i],
                                new_pref_ids_out.at[gb],
                                S["sel_pred_sems"].at[b_i],
                            ).wait()
                            pltpu.make_async_copy(
                                S["prev_ql_v"].at[b_i],
                                new_pref_ql_out.at[gb],
                                S["sel_pred_sems"].at[b_i],
                            ).wait()

                        return None

                    jax.lax.fori_loop(0, B_TILE, _wait_pref_wb, None)

            # Drain all remaining deferred outbound collective sends before group
            # exit so every DMA send semaphore returns to 0 cleanly.
            _drain_hid(0)
            _drain_hid(1)
            for cp in cps_s4_ag:
                cp.wait_send()

        if N_GROUPS == 1:
            _run_group(jnp.int32(0))
        else:
            jax.lax.fori_loop(0, N_GROUPS, lambda g_i, _: _run_group(g_i), None)
        for r_pad in range(BS, REQ_META_ROWS):
            for c_pad in range(16):
                out_step[r_pad, c_pad] = jnp.int32(0)

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)

    # Collective kernel inputs:
    #   0: rank_meta (SMEM), 1: req_meta (SMEM),
    #   2: target_hid (HBM), 3: aux (HBM),
    #   4: kv_k (HBM, read-only), 5: kv_v (HBM, read-only),
    #   6: pref_ids (HBM, read-only), 7: pref_ql (HBM, read-only),
    #   8..: weights (HBM).
    # Collective kernel outputs (compact per-step updates; no input_output_aliases
    # so XLA never copies the full-capacity HBM state pools for collective memory):
    #   0: out_step (SMEM), 1: new_pref_ids (HBM), 2: new_pref_ql (HBM),
    #   [if not seed_only] 3: new_kv_k (HBM), 4: new_kv_v (HBM).
    step_out_specs = [smem] + [hbm] * (len(step_out_shapes) - 1)
    tag = (
        f"dflash2_{'seed' if seed_only else 'step'}"
        f"_{cfg.weight_dtype}_{cfg.target_lm_dtype}_{cfg.draft_lm_dtype}"
        f"_{'s' if sampled else 'g'}{'_bv' if block_ver else ''}"
        f"{'_ev' if external_verify else ''}"
        f"_b{BS}_q{Q}"
    )

    def _build_state_write_call():
        """Scatter per-step KV ring and prefetch updates in place without collective_id."""
        chunk_bs = min(BS, 16)
        n_prim_per_req = 2 if seed_only else (2 + N_LAYERS * 2)
        n_wrap_sems = 0 if seed_only else (N_LAYERS * 2)
        n_sems = chunk_bs * n_prim_per_req + n_wrap_sems

        if seed_only:

            def _sw_kernel(
                req_meta_s,
                new_pi_hbm,
                new_pq_hbm,
                pi_in,
                pq_in,
                pi_out,
                pq_out,
                sems,
            ):
                del pi_in, pq_in
                for g0 in range(0, BS, chunk_bs):
                    g_end = min(g0 + chunk_bs, BS)
                    cps = []
                    for local_i, gb in enumerate(range(g0, g_end)):
                        live = req_meta_s[gb, 3] != 0
                        slot = jnp.where(live, req_meta_s[gb, 0], jnp.int32(0))
                        s0 = local_i * 2
                        cp_i = pltpu.make_async_copy(
                            new_pi_hbm.at[gb], pi_out.at[slot], sems.at[s0]
                        )
                        cp_q = pltpu.make_async_copy(
                            new_pq_hbm.at[gb], pq_out.at[slot], sems.at[s0 + 1]
                        )

                        @pl.when(live)
                        def _(ci=cp_i, cq=cp_q):
                            ci.start()
                            cq.start()

                        cps.append((live, cp_i, cp_q))
                    for live, cp_i, cp_q in cps:

                        @pl.when(live)
                        def _(ci=cp_i, cq=cp_q):
                            ci.wait()
                            cq.wait()

            def _sw_call(req_meta, new_pi, new_pq, pref_ids, pref_ql):
                return pl.pallas_call(
                    _sw_kernel,
                    out_shape=[
                        jax.ShapeDtypeStruct(pref_ids.shape, pref_ids.dtype),
                        jax.ShapeDtypeStruct(pref_ql.shape, pref_ql.dtype),
                    ],
                    in_specs=[smem, hbm, hbm, hbm, hbm],
                    out_specs=[hbm, hbm],
                    scratch_shapes=[pltpu.SemaphoreType.DMA((n_sems,))],
                    input_output_aliases={3: 0, 4: 1},
                    compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
                    name=f"{tag}_state_write",
                )(req_meta, new_pi, new_pq, pref_ids, pref_ql)

            return _sw_call

        def _sw_kernel(
            req_meta_s,
            new_pi_hbm,
            new_pq_hbm,
            new_kk_hbm,
            new_kv_hbm,
            kk_in,
            kv_in,
            pi_in,
            pq_in,
            kk_out,
            kv_out,
            pi_out,
            pq_out,
            sems,
        ):
            del kk_in, kv_in, pi_in, pq_in
            wrap_k_base = chunk_bs * n_prim_per_req
            wrap_v_base = wrap_k_base + N_LAYERS
            for g0 in range(0, BS, chunk_bs):
                g_end = min(g0 + chunk_bs, BS)
                prim_cps = []
                wrap_info = []
                for local_i, gb in enumerate(range(g0, g_end)):
                    live = req_meta_s[gb, 3] != 0
                    slot = jnp.where(live, req_meta_s[gb, 0], jnp.int32(0))
                    pos = req_meta_s[gb, 1]
                    floor = req_meta_s[gb, 2]
                    t0 = jnp.maximum(pos - floor, jnp.int32(0)) & (WINDOW - 1)
                    k_b0 = pl.multiple_of(jnp.bitwise_and(t0, jnp.int32(-128)), 128)
                    k_b1 = pl.multiple_of((k_b0 + 128) & (WINDOW - 1), 128)
                    v_b0 = jnp.bitwise_and(t0, jnp.int32(-32))
                    v_b1 = (v_b0 + 32) & (WINDOW - 1)
                    u0 = pl.multiple_of(
                        jax.lax.shift_right_logical(v_b0, jnp.int32(2)), 8
                    )
                    u1 = pl.multiple_of(
                        jax.lax.shift_right_logical(v_b1, jnp.int32(2)), 8
                    )

                    s_base = local_i * n_prim_per_req
                    req_cps = [
                        pltpu.make_async_copy(
                            new_pi_hbm.at[gb], pi_out.at[slot], sems.at[s_base]
                        ),
                        pltpu.make_async_copy(
                            new_pq_hbm.at[gb], pq_out.at[slot], sems.at[s_base + 1]
                        ),
                    ]
                    for l_i in range(N_LAYERS):
                        req_cps.append(
                            pltpu.make_async_copy(
                                new_kk_hbm.at[gb, l_i, 0].bitcast(jnp.uint32),
                                kk_out.at[slot, l_i]
                                .bitcast(jnp.uint32)
                                .at[:, pl.ds(k_b0, 128)],
                                sems.at[s_base + 2 + l_i * 2],
                            )
                        )
                        req_cps.append(
                            pltpu.make_async_copy(
                                new_kv_hbm.at[gb, l_i, 0].bitcast(jnp.uint32),
                                kv_out.at[slot, l_i]
                                .bitcast(jnp.uint32)
                                .at[pl.ds(u0, 8), :],
                                sems.at[s_base + 2 + l_i * 2 + 1],
                            )
                        )

                    @pl.when(live)
                    def _(cps=req_cps):
                        for cp in cps:
                            cp.start()

                    prim_cps.append((live, req_cps))
                    wrap_info.append((gb, slot, live, t0, k_b1, u1))

                for gb, slot, live, t0, k_b1, u1 in wrap_info:

                    @pl.when(live & ((t0 & 127) + Q > 128))
                    def _(gb=gb, slot=slot, k_b1=k_b1):
                        wk = [
                            pltpu.make_async_copy(
                                new_kk_hbm.at[gb, l_i, 1].bitcast(jnp.uint32),
                                kk_out.at[slot, l_i]
                                .bitcast(jnp.uint32)
                                .at[:, pl.ds(k_b1, 128)],
                                sems.at[wrap_k_base + l_i],
                            )
                            for l_i in range(N_LAYERS)
                        ]
                        for cp in wk:
                            cp.start()
                        for cp in wk:
                            cp.wait()

                    @pl.when(live & ((t0 & 31) + Q > 32))
                    def _(gb=gb, slot=slot, u1=u1):
                        wv = [
                            pltpu.make_async_copy(
                                new_kv_hbm.at[gb, l_i, 1].bitcast(jnp.uint32),
                                kv_out.at[slot, l_i]
                                .bitcast(jnp.uint32)
                                .at[pl.ds(u1, 8), :],
                                sems.at[wrap_v_base + l_i],
                            )
                            for l_i in range(N_LAYERS)
                        ]
                        for cp in wv:
                            cp.start()
                        for cp in wv:
                            cp.wait()

                for live, req_cps in prim_cps:

                    @pl.when(live)
                    def _(cps=req_cps):
                        for cp in cps:
                            cp.wait()

        def _sw_call(
            req_meta,
            new_pi,
            new_pq,
            new_kk,
            new_kv,
            kv_k,
            kv_v,
            pref_ids,
            pref_ql,
        ):
            return pl.pallas_call(
                _sw_kernel,
                out_shape=[
                    jax.ShapeDtypeStruct(kv_k.shape, kv_k.dtype),
                    jax.ShapeDtypeStruct(kv_v.shape, kv_v.dtype),
                    jax.ShapeDtypeStruct(pref_ids.shape, pref_ids.dtype),
                    jax.ShapeDtypeStruct(pref_ql.shape, pref_ql.dtype),
                ],
                in_specs=[smem] + [hbm] * 8,
                out_specs=[hbm] * 4,
                scratch_shapes=[pltpu.SemaphoreType.DMA((n_sems,))],
                input_output_aliases={5: 0, 6: 1, 7: 2, 8: 3},
                compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
                name=f"{tag}_state_write",
            )(req_meta, new_pi, new_pq, new_kk, new_kv, kv_k, kv_v, pref_ids, pref_ql)

        return _sw_call

    state_write_call = _build_state_write_call()

    def call(
        rank_meta,
        req_meta,
        target_hid,
        aux,
        kv_k,
        kv_v,
        pref_ids,
        pref_ql,
        *w_args,
    ):
        step_outs = pl.pallas_call(
            kernel,
            out_shape=step_out_shapes,
            in_specs=[smem, smem, hbm, hbm, hbm, hbm, hbm, hbm] + [hbm] * n_w,
            out_specs=step_out_specs,
            scratch_shapes=s_specs,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=KERNEL_VMEM_LIMIT_BYTES,
                collective_id=0,
                disable_bounds_checks=True,
            ),
            name=tag,
        )(
            rank_meta,
            req_meta,
            target_hid,
            aux,
            kv_k,
            kv_v,
            pref_ids,
            pref_ql,
            *w_args,
        )
        if seed_only:
            out_step, new_pref_ids, new_pref_ql = step_outs
            pref_ids_out, pref_ql_out = state_write_call(
                req_meta, new_pref_ids, new_pref_ql, pref_ids, pref_ql
            )
            return (out_step, kv_k, kv_v, pref_ids_out, pref_ql_out)
        out_step, new_pref_ids, new_pref_ql, new_kv_k, new_kv_v = step_outs
        kv_k_out, kv_v_out, pref_ids_out, pref_ql_out = state_write_call(
            req_meta,
            new_pref_ids,
            new_pref_ql,
            new_kv_k,
            new_kv_v,
            kv_k,
            kv_v,
            pref_ids,
            pref_ql,
        )
        return (out_step, kv_k_out, kv_v_out, pref_ids_out, pref_ql_out)

    return call


def _unpack_fp4_jax(
    words_i32: jax.Array, scales_bf16: jax.Array, k_rows: int
) -> jax.Array:
    """Dequantize packed NVFP4 ``[K // 8, N]`` (int32/uint32) + ``[K // 256, N]`` bf16."""
    words_u32 = jax.lax.bitcast_convert_type(words_i32, jnp.uint32)
    _, n_cols = words_u32.shape
    shifts = jnp.arange(0, 32, 4, dtype=jnp.uint32)[:, None]
    codes = ((words_u32[:, None, :] >> shifts) & jnp.uint32(0xF)).reshape(
        k_rows, n_cols
    )
    mags = jnp.asarray(_E2M1_MAGS, dtype=jnp.float32)
    vals = jnp.where(codes >= 8, -1.0, 1.0) * mags[codes & 7]
    n_blk = k_rows // NVFP4_QBLOCK
    sc = scales_bf16[:n_blk, :].astype(jnp.float32)
    return (vals * jnp.repeat(sc, NVFP4_QBLOCK, axis=0)).astype(jnp.bfloat16)


def build_dflash2_extend_kv_write_jax(cfg: DFlash2MKConfig):
    """Build the per-device ``shard_map`` body that projects prompt ``aux_hidden`` into the FP8 KV ring.

    Runs ``fc`` -> ``all_gather("model")`` -> ``hidden_norm`` -> 5-layer ``wkv_ctx`` ->
    ``k_norm`` -> absolute-position NeoX RoPE -> FP8 cast -> in-place scatter into
    ``(kv_k, kv_v)``. Padded/evicted tokens must be routed to ``(req_slot=0, ring_slot=0)``.

    Args:
      cfg: Static megakernel configuration (only model geometry and ``weight_dtype`` are used).

    Returns:
      Per-device function ``(aux_hidden, positions, req_slots, ring_slots, *ext_weights, kv_k, kv_v)
      -> (fence_tail, kv_k_new, kv_v_new)``.
    """
    HIDDEN = cfg.hidden
    N_CAPS = cfg.n_caps
    N_LAYERS = cfg.n_layers
    MAX_POS = cfg.max_position
    RMS_EPS = cfg.rms_eps
    use_fp4 = cfg.use_fp4

    def _rms(x: jax.Array, w_norm: jax.Array) -> jax.Array:
        xf = x.astype(jnp.float32)
        inv = jax.lax.rsqrt(
            jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(RMS_EPS)
        )
        return (xf * inv * w_norm.astype(jnp.float32)).astype(jnp.bfloat16)

    def _rope(x_bf16: jax.Array, cs: jax.Array) -> jax.Array:
        x32 = x_bf16.astype(jnp.float32)
        cos, sin = cs[:, :64], cs[:, 64:]
        a, b = x32[:, :64], x32[:, 64:]
        return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1).astype(
            jnp.bfloat16
        )

    def body(*xs: jax.Array):
        aux_hidden, positions, req_slots, ring_slots = xs[:4]
        kv_k, kv_v = xs[-2], xs[-1]
        if use_fp4:
            (
                norms,
                qk_norms,
                rope,
                wfc,
                s_wfc,
                wkv_ctx_q,
                s_wkv_ctx_q,
                wkv_ctx_tail,
                s_wkv_ctx_tail,
            ) = xs[4:-2]

            def _dot(x, w_arr, s_arr):
                wb = _unpack_fp4_jax(w_arr, s_arr, HIDDEN)
                return jnp.dot(x, wb, preferred_element_type=jnp.float32)

            c_part = None
            for k in range(N_CAPS):
                p_k = _dot(
                    aux_hidden[:, k * HIDDEN : (k + 1) * HIDDEN], wfc[k], s_wfc[k]
                )
                c_part = p_k if c_part is None else (c_part + p_k)
            c_full = jax.lax.all_gather(
                c_part.astype(jnp.bfloat16), "model", axis=1, tiled=True
            )
            c_norm = _rms(c_full, norms[11:12])
            kv_03 = _dot(c_norm, wkv_ctx_q, s_wkv_ctx_q).astype(jnp.bfloat16)
            kv_4 = _dot(c_norm, wkv_ctx_tail, s_wkv_ctx_tail).astype(jnp.bfloat16)
        else:
            norms, qk_norms, rope, wfc, wkv_ctx_q, wkv_ctx_tail, sc_fp8 = xs[4:-2]
            c_part = None
            for k in range(N_CAPS):
                p_k = (
                    jnp.dot(
                        aux_hidden[:, k * HIDDEN : (k + 1) * HIDDEN],
                        wfc[k],
                        preferred_element_type=jnp.float32,
                    )
                    * sc_fp8[k : k + 1, :]
                )
                c_part = p_k if c_part is None else (c_part + p_k)
            c_full = jax.lax.all_gather(
                c_part.astype(jnp.bfloat16), "model", axis=1, tiled=True
            )
            c_norm = _rms(c_full, norms[11:12])
            kv_03 = (
                jnp.dot(c_norm, wkv_ctx_q, preferred_element_type=jnp.float32)
                * sc_fp8[5:6, :]
            ).astype(jnp.bfloat16)
            kv_4 = (
                jnp.dot(c_norm, wkv_ctx_tail, preferred_element_type=jnp.float32)
                * sc_fp8[6:7, :256]
            ).astype(jnp.bfloat16)

        pos_clip = jnp.clip(positions, jnp.int32(0), jnp.int32(MAX_POS - 1))
        cs = rope[pos_clip]
        k_layers, v_layers = [], []
        for l_i in range(N_LAYERS):
            if l_i < 4:
                kl_raw = kv_03[:, l_i * 256 : l_i * 256 + 128]
                vl_raw = kv_03[:, l_i * 256 + 128 : (l_i + 1) * 256]
            else:
                kl_raw = kv_4[:, :128]
                vl_raw = kv_4[:, 128:]
            k_layers.append(
                _clamp_fp8(_rope(_rms(kl_raw, qk_norms[5 + l_i : 6 + l_i]), cs))
            )
            v_layers.append(_clamp_fp8(vl_raw))

        # Stack to [T, L, D] for one-shot in-place scatter on donated (kv_k, kv_v).
        all_k = jnp.stack(k_layers, axis=1)
        all_v = jnp.stack(v_layers, axis=1)
        kv_k_new = kv_k.at[req_slots, :, :, ring_slots].set(all_k)
        kv_v_new = kv_v.at[req_slots, :, ring_slots, :].set(all_v)
        # Small fence tensor depending on the completed KV write.
        fence = kv_k_new[0, 0, 0:1, 0].astype(jnp.float32)
        return (fence, kv_k_new, kv_v_new)

    return body


def build_dflash2_pd_ingest_kv_jax(
    cfg: DFlash2MKConfig,
    *,
    is_sal: bool = False,
    page_size: int = 256,
):
    """Build the per-device ``shard_map`` body that ingests PD-transferred draft KV into the FP8 ring.

    Reads each layer's local-head draft KV pool buffer (populated by Raiden on PD decode
    at the request's SWA/full slots) at CPU-precomputed ``src_slots_by_ring [bs, WINDOW]``,
    casts K/V to FP8 e4m3fn, lays out K as ``[bs, N_LAYERS, HEAD_DIM, WINDOW]`` and V as
    ``[bs, N_LAYERS, WINDOW, HEAD_DIM]``, and updates donated ``(kv_k, kv_v)`` in place at
    ``req_slots [bs]``. Padded batch rows must pass ``req_slot = 0`` and ``src_slots = 0``.

    Args:
      cfg: Static megakernel configuration (``n_layers``, ``head_dim``, ``window``).
      is_sal: True when the draft KV pool uses ``TpuSeqAlongLaneKVPool`` layout
        ``[num_blocks, 2, head_dim // kv_packing, kv_packing, page_size]``;
        False when it uses ``TpuFusedMHATokenToKVPool`` layout
        ``[num_blocks, page_size, 1, kv_packing, padded_head_dim]``.
      page_size: Tokens per KV pool page (used when ``is_sal=True``).

    Returns:
      Per-device function ``(req_slots, src_slots_by_ring, *draft_kv_bufs, kv_k, kv_v)
      -> (fence_tail, kv_k_new, kv_v_new)``.
    """
    N_LAYERS = cfg.n_layers
    HEAD_DIM = cfg.head_dim

    def body(*xs: jax.Array):
        req_slots, src_slots_by_ring = xs[0], xs[1]
        draft_kv_bufs = xs[2 : 2 + N_LAYERS]
        kv_k, kv_v = xs[-2], xs[-1]

        k_layers, v_layers = [], []
        if is_sal:
            page_ids = src_slots_by_ring // jnp.int32(page_size)
            offsets = src_slots_by_ring - page_ids * jnp.int32(page_size)
            for l_i in range(N_LAYERS):
                # buf: [num_blocks, 2, hd_words, kv_packing, page_size]
                buf = draft_kv_bufs[l_i]
                if buf.shape[1] != 2:
                    raise ValueError(
                        "dflash2_pd_ingest_kv requires 1 local KV head per rank "
                        f"(axis 1 == 2), got {buf.shape}"
                    )
                buf_4d = buf.reshape(buf.shape[0], 2, -1, page_size)
                # Advanced indexing with slice in the middle moves indexed axes
                # [bs, WINDOW] to the front -> [bs, WINDOW, HEAD_DIM].
                k_l = _clamp_fp8(buf_4d[:, 0, :HEAD_DIM, :][page_ids, :, offsets])
                v_l = _clamp_fp8(buf_4d[:, 1, :HEAD_DIM, :][page_ids, :, offsets])
                k_layers.append(jnp.swapaxes(k_l, 1, 2))
                v_layers.append(v_l)
        else:
            for l_i in range(N_LAYERS):
                # buf: [num_blocks, page_size, 1, kv_packing, padded_head_dim]
                buf = draft_kv_bufs[l_i]
                if buf.shape[2] != 1:
                    raise ValueError(
                        "dflash2_pd_ingest_kv requires 1 local KV head per rank "
                        f"(axis 2 == 1), got {buf.shape}"
                    )
                flat = buf.reshape(
                    buf.shape[0] * buf.shape[1], buf.shape[3], buf.shape[4]
                )
                # gathered: [bs, WINDOW, kv_packing, padded_head_dim]
                gathered = flat[src_slots_by_ring]
                k_l = _clamp_fp8(gathered[:, :, 0, :HEAD_DIM])
                v_l = _clamp_fp8(gathered[:, :, 1, :HEAD_DIM])
                k_layers.append(jnp.swapaxes(k_l, 1, 2))
                v_layers.append(v_l)

        all_k = jnp.stack(k_layers, axis=1)
        all_v = jnp.stack(v_layers, axis=1)
        kv_k_new = kv_k.at[req_slots].set(all_k)
        kv_v_new = kv_v.at[req_slots].set(all_v)
        fence = kv_k_new[0, 0, 0:1, 0].astype(jnp.float32)
        return (fence, kv_k_new, kv_v_new)

    return body


def build_dflash2_filtered_verify_jax(cfg: DFlash2MKConfig):
    """Build the per-device ``shard_map`` body for full-vocab filtered target verification.

    Supports arbitrary ``top_p``, ``min_p``, and ``top_k`` across a vocab-sharded TP
    mesh without gathering full-vocabulary logits:
      1. Computes local target logits from packed ``lm_bf16`` or ``(lm_fp8, lm_fp8_s)``.
      2. Computes exact distributed global argmax (for greedy rows & ``SIMULATE_REAL_DRAFT``).
      3. Runs exact distributed full-vocab softmax + 30-step float32 bit-descent
         ``top_k`` / ``top_p`` / ``min_p`` filtering (matching ``sglang_tpu.sampling_mask``).
      4. Runs lossless token-wise or block (Sun et al. 2024 Alg 2) verification against
         the prefetched ``CandidateSelector`` Top-16 ``q`` distribution and draws the
         residual bonus token via a distributed exponential race over the full vocab.

    Returns a 1-tuple containing ``verified_pair [bs, 2]`` int32 where column 0 is
    ``bonus`` and column 1 is ``accept_len`` (0 on padded rows, ``1..q`` on live rows).
    """
    BS = cfg.bs
    Q = cfg.q
    GAMMA = cfg.gamma
    T = BS * Q
    HIDDEN = cfg.hidden
    LM_CHUNKS = cfg.lm_chunks
    VOCAB_PAD = cfg.vocab_pad
    VOCAB_SIZE = cfg.vocab_size
    SEL_TOPK = cfg.sel_topk
    MAX_REQS = cfg.max_reqs
    bf16_tlm = cfg.bf16_tlm
    block_ver = cfg.block_verification
    sim_mode = cfg.simulate_mode

    def body(*xs: jax.Array):
        (
            rank_meta,
            req_slots,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            live_mask_i32,
            sim_accept_len,
            target_hid,
        ) = xs[:9]
        if bf16_tlm:
            lm_bf16 = xs[9]
            pref_ids, pref_ql = xs[10], xs[11]
        else:
            lm_fp8, lm_fp8_s = xs[9], xs[10]
            pref_ids, pref_ql = xs[11], xs[12]

        vocab_start = rank_meta[1]
        num_org_vocab = rank_meta[2]
        rng_step = rank_meta[5]

        # 1. Local target LM head logits [T, VOCAB_PAD] float32.
        if bf16_tlm:
            t_h = target_hid.astype(jnp.bfloat16).reshape(T, 2, HIDDEN // 2)
            logits_local = jax.lax.dot_general(
                t_h,
                lm_bf16,
                dimension_numbers=(((1, 2), (1, 2)), ((), ())),
                preferred_element_type=jnp.float32,
            ).reshape(T, VOCAB_PAD)
        else:
            logits_local = (
                jax.lax.dot_general(
                    target_hid.astype(jnp.bfloat16),
                    lm_fp8,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                * lm_fp8_s[:LM_CHUNKS][None, :, :]
            ).reshape(T, VOCAB_PAD)

        local_col = jnp.arange(VOCAB_PAD, dtype=jnp.int32)
        valid_col = local_col < num_org_vocab
        global_col = vocab_start + local_col
        logits_local = _scale_logits(
            logits_local, cfg.target_output_mult, cfg.target_softcap
        )
        logits_masked = jnp.where(valid_col[None, :], logits_local, jnp.float32(-1e30))

        # 2. Exact distributed global argmax (tie-break smallest global token id).
        loc_max_v = jnp.max(logits_masked, axis=1)
        loc_max_i = (
            jnp.min(
                jnp.where(
                    logits_masked == loc_max_v[:, None],
                    local_col[None, :],
                    jnp.int32(VOCAB_PAD),
                ),
                axis=1,
            )
            + vocab_start
        )
        all_max_v = jax.lax.all_gather(loc_max_v, "model", axis=0)
        all_max_i = jax.lax.all_gather(loc_max_i, "model", axis=0)
        glob_max_v = jnp.max(all_max_v, axis=0)
        target_argmax = jnp.min(
            jnp.where(
                all_max_v == glob_max_v[None, :], all_max_i, jnp.int32(VOCAB_SIZE)
            ),
            axis=0,
        ).reshape(BS, Q)

        # 3. Exact distributed full-vocab softmax + sort-free bit-descent filter.
        temps_b = jnp.maximum(temperatures.astype(jnp.float32), jnp.float32(1e-5))
        temps_row = jnp.repeat(temps_b, Q)
        scaled = jnp.where(
            valid_col[None, :],
            logits_local / temps_row[:, None],
            jnp.float32(-1e30),
        )
        glob_smax = jax.lax.pmax(jnp.max(scaled, axis=1, keepdims=True), "model")
        p_exp = jnp.where(
            valid_col[None, :], jnp.exp(scaled - glob_smax), jnp.float32(0.0)
        )
        glob_psum = jnp.maximum(
            jax.lax.psum(jnp.sum(p_exp, axis=1, keepdims=True), "model"),
            jnp.float32(1e-30),
        )
        p_raw = p_exp / glob_psum

        top_k_row_f32 = jnp.repeat(
            jnp.clip(top_ks.astype(jnp.int32), jnp.int32(1), jnp.int32(VOCAB_SIZE)), Q
        ).astype(jnp.float32)
        top_p_row = jnp.repeat(top_ps.astype(jnp.float32), Q)
        min_p_row = jnp.repeat(min_ps.astype(jnp.float32), Q)

        search_bits = 30

        def _bsearch_step(idx, bits):
            cand = bits | jnp.left_shift(jnp.int32(1), jnp.int32(search_bits - 1) - idx)
            thresh = jax.lax.bitcast_convert_type(cand, jnp.float32)
            kept = valid_col[None, :] & (p_raw >= thresh[:, None])
            # Pack count (exact in f32 up to 2^24 = 16.7M >> vocab_size) and mass
            # into a single psum per iteration to halve ICI collective latency.
            loc_cnt_f32 = jnp.sum(kept, axis=1, dtype=jnp.int32).astype(jnp.float32)
            loc_mass = jnp.sum(jnp.where(kept, p_raw, jnp.float32(0.0)), axis=1)
            glob_pair = jax.lax.psum(
                jnp.stack([loc_cnt_f32, loc_mass], axis=0), "model"
            )
            enough = (glob_pair[0] >= top_k_row_f32) | (glob_pair[1] >= top_p_row)
            return jnp.where(enough, cand, bits)

        cutoff_bits = jax.lax.fori_loop(
            0, search_bits, _bsearch_step, jnp.zeros((T,), dtype=jnp.int32)
        )
        cutoff = jax.lax.bitcast_convert_type(cutoff_bits, jnp.float32)
        glob_pmax = jax.lax.pmax(jnp.max(p_raw, axis=1), "model")
        cutoff = jnp.maximum(cutoff, glob_pmax * min_p_row)
        p_filt = jnp.where(
            valid_col[None, :] & (p_raw >= cutoff[:, None]), p_raw, jnp.float32(0.0)
        )
        p_filt_sum = jnp.maximum(
            jax.lax.psum(jnp.sum(p_filt, axis=1, keepdims=True), "model"),
            jnp.float32(1e-30),
        )
        p = (p_filt / p_filt_sum).reshape(BS, Q, VOCAB_PAD)

        # 4. Draft Top-16 q distribution & acceptance.
        slots = jnp.clip(
            req_slots.astype(jnp.int32), jnp.int32(0), jnp.int32(MAX_REQS - 1)
        )
        p_ids = pref_ids[slots]
        p_ql = pref_ql[slots]
        draft_tokens = p_ids[:, 7, :GAMMA]
        cand_ids = p_ids[:, :GAMMA, :SEL_TOPK]
        cand_ql = p_ql[:, :GAMMA, :SEL_TOPK]

        q_scaled = cand_ql / temps_b[:, None, None]
        q_max = jnp.max(q_scaled, axis=2, keepdims=True)
        q_exp = jnp.exp(q_scaled - q_max)
        q_prob = q_exp / jnp.maximum(
            jnp.sum(q_exp, axis=2, keepdims=True), jnp.float32(1e-30)
        )

        q_draft = jnp.sum(
            jnp.where(cand_ids == draft_tokens[:, :, None], q_prob, jnp.float32(0.0)),
            axis=2,
        )
        owned_dt = (draft_tokens >= vocab_start) & (
            draft_tokens < vocab_start + num_org_vocab
        )
        local_dt = jnp.where(owned_dt, draft_tokens - vocab_start, jnp.int32(0))
        b_ar = jnp.arange(BS, dtype=jnp.int32)
        r_ar = jnp.arange(GAMMA, dtype=jnp.int32)
        p_draft = jax.lax.psum(
            jnp.where(
                owned_dt, p[b_ar[:, None], r_ar[None, :], local_dt], jnp.float32(0.0)
            ),
            "model",
        )

        acc_idx = (b_ar[:, None] * jnp.int32(GAMMA) + r_ar[None, :]).astype(jnp.uint32)
        u_acc = hash_uniforms_u32(rng_step, STREAM_ACCEPT, acc_idx)

        greedy_ok = draft_tokens == target_argmax[:, :GAMMA]
        g_n_acc = jnp.sum(
            jnp.cumprod(greedy_ok.astype(jnp.int32), axis=1), axis=1, dtype=jnp.int32
        )
        greedy_bonus = target_argmax[b_ar, g_n_acc]

        if block_ver:
            tiny = jnp.float32(_F32_TINY)
            ratio = p_draft / jnp.maximum(q_draft, tiny)
            r_list = []
            prefix = jnp.ones((BS,), dtype=jnp.float32)
            for slot in range(GAMMA):
                prefix = jnp.minimum(prefix * ratio[:, slot], jnp.float32(1.0))
                r_list.append(prefix)
            r_col = jnp.stack(r_list, axis=1)

            if GAMMA > 1:
                cand_next = cand_ids[:, 1:GAMMA, :]
                owned_c = (cand_next >= vocab_start) & (
                    cand_next < vocab_start + num_org_vocab
                )
                local_c = jnp.where(owned_c, cand_next - vocab_start, jnp.int32(0))
                s_ar = jnp.arange(GAMMA - 1, dtype=jnp.int32)
                q_next = (
                    jnp.zeros((BS, GAMMA - 1, VOCAB_PAD), dtype=jnp.float32)
                    .at[b_ar[:, None, None], s_ar[None, :, None], local_c]
                    .add(jnp.where(owned_c, q_prob[:, 1:GAMMA, :], jnp.float32(0.0)))
                )
                mass_local = jnp.sum(
                    jnp.where(
                        valid_col[None, None, :],
                        jnp.maximum(
                            r_col[:, : GAMMA - 1, None] * p[:, 1:GAMMA, :] - q_next,
                            jnp.float32(0.0),
                        ),
                        jnp.float32(0.0),
                    ),
                    axis=2,
                )
                mass_raw = jax.lax.psum(mass_local, "model")
                mass = jnp.concatenate(
                    [mass_raw, jnp.zeros((BS, 1), dtype=jnp.float32)], axis=1
                )
            else:
                mass = jnp.zeros((BS, 1), dtype=jnp.float32)

            lengths = (r_ar + jnp.int32(1))[None, :]
            h_prob = mass / jnp.maximum(mass + jnp.float32(1.0) - r_col, tiny)
            exact_h = (
                (lengths == GAMMA)
                | (r_col <= jnp.float32(0.0))
                | (r_col >= jnp.float32(1.0))
            )
            h_prob = jnp.where(exact_h, r_col, h_prob)
            bv_ok = u_acc < h_prob
            s_n_acc = jnp.max(jnp.where(bv_ok, lengths, jnp.int32(0)), axis=1)
            residual_scale = jnp.where(
                s_n_acc > 0,
                r_col[b_ar, jnp.maximum(s_n_acc - jnp.int32(1), jnp.int32(0))],
                jnp.float32(1.0),
            )
        else:
            sample_ok = u_acc * q_draft < p_draft
            s_n_acc = jnp.sum(
                jnp.cumprod(sample_ok.astype(jnp.int32), axis=1),
                axis=1,
                dtype=jnp.int32,
            )
            residual_scale = jnp.ones((BS,), dtype=jnp.float32)

        # 5. Distributed residual bonus draw over full vocabulary.
        p_at = p[b_ar, s_n_acc, :]
        rej_slot = jnp.minimum(s_n_acc, jnp.int32(GAMMA - 1))
        q_ids_at = cand_ids[b_ar, rej_slot, :]
        q_prob_at = q_prob[b_ar, rej_slot, :]
        owned_q = (q_ids_at >= vocab_start) & (q_ids_at < vocab_start + num_org_vocab)
        local_q = jnp.where(owned_q, q_ids_at - vocab_start, jnp.int32(0))
        q_on_p = (
            jnp.zeros((BS, VOCAB_PAD), dtype=jnp.float32)
            .at[b_ar[:, None], local_q]
            .add(jnp.where(owned_q, q_prob_at, jnp.float32(0.0)))
        )

        residual = jnp.maximum(
            residual_scale[:, None] * p_at - q_on_p, jnp.float32(0.0)
        )
        res_sum = jax.lax.psum(jnp.sum(residual, axis=1, keepdims=True), "model")
        residual = jnp.where(res_sum > jnp.float32(0.0), residual, p_at)
        weights = jnp.where((s_n_acc < GAMMA)[:, None], residual, p_at)
        weights = jnp.where(valid_col[None, :], weights, jnp.float32(0.0))

        bon_idx = (b_ar[:, None] * jnp.int32(VOCAB_SIZE) + global_col[None, :]).astype(
            jnp.uint32
        )
        u_bon = hash_uniforms_u32(rng_step, STREAM_BONUS, bon_idx)
        noise = -jnp.log(jnp.maximum(u_bon, jnp.float32(_F32_TINY)))
        race = jnp.where(valid_col[None, :], weights / noise, jnp.float32(-1e30))

        loc_r_max = jnp.max(race, axis=1)
        loc_r_id = (
            jnp.min(
                jnp.where(
                    race == loc_r_max[:, None],
                    local_col[None, :],
                    jnp.int32(VOCAB_PAD),
                ),
                axis=1,
            )
            + vocab_start
        )
        all_r_max = jax.lax.all_gather(loc_r_max, "model", axis=0)
        all_r_id = jax.lax.all_gather(loc_r_id, "model", axis=0)
        glob_r_max = jnp.max(all_r_max, axis=0)
        sample_bonus = jnp.min(
            jnp.where(
                all_r_max == glob_r_max[None, :], all_r_id, jnp.int32(VOCAB_SIZE)
            ),
            axis=0,
        )

        is_greedy = top_ks <= jnp.int32(1)
        n_acc = jnp.where(is_greedy, g_n_acc, s_n_acc)
        bonus = jnp.where(is_greedy, greedy_bonus, sample_bonus)

        live = live_mask_i32 != jnp.int32(0)
        if sim_mode == SIMULATE_FIXED:
            sim_n = jnp.clip(
                sim_accept_len[0] - jnp.int32(1), jnp.int32(0), jnp.int32(GAMMA)
            )
            n_acc = jnp.where(live, sim_n, jnp.int32(0))
            bonus = jnp.full((BS,), jnp.int32(SIMULATED_TOKEN), dtype=jnp.int32)
        elif sim_mode == SIMULATE_REAL_DRAFT:
            sim_n = jnp.clip(
                sim_accept_len[0] - jnp.int32(1), jnp.int32(0), jnp.int32(GAMMA)
            )
            n_acc = jnp.where(live, sim_n, jnp.int32(0))
            bonus = target_argmax[b_ar, n_acc]

        n_acc = jnp.where(live, n_acc, jnp.int32(0))
        accept_len = jnp.where(live, n_acc + jnp.int32(1), jnp.int32(0))
        bonus = jnp.clip(bonus, jnp.int32(0), jnp.int32(VOCAB_SIZE - 1))
        verified_pair = jnp.stack(
            [bonus.astype(jnp.int32), accept_len.astype(jnp.int32)], axis=1
        )
        return (verified_pair,)

    return body
