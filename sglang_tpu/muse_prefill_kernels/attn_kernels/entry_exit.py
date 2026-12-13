"""Entry (`Kernel 0`) and Exit Stage Kernels for Muse Spark Prefill on TPU v7x.

Implements:
  1. `entry_unfused_ar`: Unfused VocabParallelEmbedding + full-T All-Reduce + embed_norm
     + Layer-0 input_layernorm + once-per-step RoPE table gather.
  2. `entry_v1_sp_rs_pallas`:
     - VocabParallel shard lookup + Reduce-Scatter (`[T, 8192] -> [T // TP, 8192]`)
     - Fused Pallas `pallas_entry_norms`: computes `embed_norm(eps=1e-5).to(bf16).float() -> stream_0_shard`
       AND Layer-0 `input_layernorm(eps=1e-5, gain=w+1)` in VMEM in a single pass (zero intermediate HBM round-trip),
       plus optional algebraic-cancel FP8 quantization of Layer-0 `attn_in_shard`!
     - Once-per-step `build_batch_cos_sin_128` gather.
  3. `exit_unfused_full_t`:
     - Full-T All-Gather + full-T `model.norm(gain_center=0.0, eps=1e-5)` + `last_indices` gather
       + XLA `lm_head * 0.17677669529663687` + `20.0 * tanh(x / 20.0)`.
  4. `exit_v1_owner_gather_pallas_fp8_lm_head`:
     - Owner-rank `last_indices` gather on `stream_final_shard [T // TP, 8192]` -> `[B, 8192]`
     - Tiny `lax.psum` (`<= 512 KiB`) BEFORE `model.norm`
     - `model.norm(gain_center=0.0, eps=1e-5)` on `[B, 8192]` only
     - Fused Pallas `pallas_fp8_lm_head_softcap` (`[B_pad, 8192] @ w_lm_fp8[8192, V_shard] * w_scale * 0.17677669529663687`
       + FP32 `20.0 * tanh(x / 20.0)` in VMEM).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .reference import (
    LM_HEAD_SCALE,
    LOGIT_CAP,
    build_batch_cos_sin_128,
    input_layernorm_ref,
    rms_normalize_fp32,
)


# -----------------------------------------------------------------------------
# 1. Kernel 0 (Entry): Vocab Lookup + Reduce-Scatter + Fused Embed & Layer-0 Norms
# -----------------------------------------------------------------------------
def pallas_entry_norms(
    embed_shard: jax.Array,
    layer0_norm_weight_2d: jax.Array,
    tm: int = 256,
    vmem_limit_mb: int = 62,
) -> tuple[jax.Array, jax.Array]:
    """Fuses `embed_norm(eps=1e-5).to(bf16).float()` and Layer-0 `input_layernorm(eps=1e-5, gain=w+1)` in VMEM.

    Args:
      embed_shard: bf16[T // TP, 8192] from Reduce-Scattered VocabParallelEmbedding
      layer0_norm_weight_2d: fp32[1, 8192] (raw weight; kernel adds +1.0 for gain_center=1.0)

    Returns:
      stream_0_shard: fp32[T // TP, 8192]
      attn_in_0_shard: bf16[T // TP, 8192]
    """
    t_shard, h_dim = embed_shard.shape
    tm_eff = next(
        (t for t in (tm, 256, 128, 64, 32, 16, 8) if t <= t_shard and t_shard % t == 0),
        min(tm, t_shard),
    )

    def _entry_kernel(emb_ref, w0_ref, stream_out_ref, attn_in_out_ref):
        xf = emb_ref[...].astype(jnp.float32)
        var0 = jnp.mean(xf * xf, axis=1, keepdims=True)
        # Match Muse Spark embed_norm: _rms_normalize(h, 1e-5).to(bf16).float()
        stream_0 = (
            (xf * lax.rsqrt(var0 + 1e-5)).astype(jnp.bfloat16).astype(jnp.float32)
        )
        stream_out_ref[...] = stream_0

        # Layer-0 input_layernorm(stream_0, eps=1e-5, gain = w0 + 1.0) in registers!
        var1 = jnp.mean(stream_0 * stream_0, axis=1, keepdims=True)
        gain0 = w0_ref[...] + 1.0
        attn_in_0 = (stream_0 * lax.rsqrt(var1 + 1e-5) * gain0).astype(jnp.bfloat16)
        attn_in_out_ref[...] = attn_in_0

    return pl.pallas_call(
        _entry_kernel,
        grid=(t_shard // tm_eff,),
        in_specs=[
            pl.BlockSpec((tm_eff, h_dim), lambda i: (i, 0)),
            pl.BlockSpec((1, h_dim), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tm_eff, h_dim), lambda i: (i, 0)),
            pl.BlockSpec((tm_eff, h_dim), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((t_shard, h_dim), jnp.float32),
            jax.ShapeDtypeStruct((t_shard, h_dim), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
            disable_bounds_checks=(h_dim >= 128 and tm_eff % 8 == 0),
        ),
        name=f"pallas_entry_norms_tm{tm_eff}",
    )(embed_shard, layer0_norm_weight_2d)


def vocab_parallel_lookup(
    input_ids: jax.Array,
    embed_weight_shard: jax.Array,
    tp_axis: str = "tp",
) -> jax.Array:
    """Vocab-parallel embedding lookup returning unreduced bf16[T, 8192]."""
    v_shard = embed_weight_shard.shape[0]
    rank = lax.axis_index(tp_axis)
    v_start = rank * v_shard
    v_end = v_start + v_shard
    in_mask = (input_ids >= v_start) & (input_ids < v_end)
    safe_ids = jnp.where(in_mask, input_ids - v_start, 0)
    looked_up = embed_weight_shard[safe_ids]
    return jnp.where(in_mask[:, None], looked_up, jnp.bfloat16(0.0))


def entry_unfused_ar(
    input_ids: jax.Array,
    positions: jax.Array,
    embed_weight_shard: jax.Array,
    layer0_norm_weight: jax.Array,
    cos_table: jax.Array,
    sin_table: jax.Array,
    tp_axis: str = "tp",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unfused baseline: VocabParallel lookup + full-T All-Reduce + XLA embed_norm + XLA layer0 norm."""
    partial_emb = vocab_parallel_lookup(input_ids, embed_weight_shard, tp_axis=tp_axis)
    full_emb = lax.psum(partial_emb, axis_name=tp_axis)
    stream_0_full = (
        rms_normalize_fp32(full_emb, eps=1e-5).astype(jnp.bfloat16).astype(jnp.float32)
    )
    attn_in_0_full = input_layernorm_ref(stream_0_full, layer0_norm_weight, eps=1e-5)
    _, cos_128, sin_signed_128 = build_batch_cos_sin_128(
        positions, cos_table, sin_table
    )
    return stream_0_full, attn_in_0_full, cos_128, sin_signed_128


def entry_v1_sp_rs_pallas(
    input_ids: jax.Array,
    positions: jax.Array,
    embed_weight_shard: jax.Array,
    layer0_norm_weight_2d: jax.Array,
    cos_table: jax.Array,
    sin_table: jax.Array,
    tp_axis: str = "tp",
    tm: int = 256,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused SP Entry (Kernel 0): Vocab lookup + Reduce-Scatter + Pallas fused embed_norm & layer0 norm."""
    partial_emb = vocab_parallel_lookup(input_ids, embed_weight_shard, tp_axis=tp_axis)
    embed_shard = lax.psum_scatter(
        partial_emb, axis_name=tp_axis, scatter_dimension=0, tiled=True
    )
    stream_0_shard, attn_in_0_shard = pallas_entry_norms(
        embed_shard, layer0_norm_weight_2d, tm=tm
    )
    _, cos_128, sin_signed_128 = build_batch_cos_sin_128(
        positions, cos_table, sin_table
    )
    return stream_0_shard, attn_in_0_shard, cos_128, sin_signed_128


def entry_v2_2half_overlap_rs_pallas(
    input_ids: jax.Array,
    positions: jax.Array,
    embed_weight_shard: jax.Array,
    layer0_norm_weight_2d: jax.Array,
    cos_table: jax.Array,
    sin_table: jax.Array,
    tp_axis: str = "tp",
    tp_size: int = 8,
    tm: int = 256,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """2-Half Overlapped SP Entry: overlaps Half-1 vocab gather with Half-0 Reduce-Scatter + Pallas norms."""
    t_total = input_ids.shape[0]
    t_shard = t_total // tp_size
    h_sub = t_shard // 2
    t_half = t_total // 2

    ids_r = input_ids.reshape(tp_size, 2, h_sub)
    ids0 = ids_r[:, 0, :].reshape(t_half)
    ids1 = ids_r[:, 1, :].reshape(t_half)

    p0 = vocab_parallel_lookup(ids0, embed_weight_shard, tp_axis=tp_axis)
    e0 = lax.psum_scatter(p0, axis_name=tp_axis, scatter_dimension=0, tiled=True)
    s0, a0 = pallas_entry_norms(e0, layer0_norm_weight_2d, tm=min(tm, h_sub))

    p1 = vocab_parallel_lookup(ids1, embed_weight_shard, tp_axis=tp_axis)
    e1 = lax.psum_scatter(p1, axis_name=tp_axis, scatter_dimension=0, tiled=True)
    s1, a1 = pallas_entry_norms(e1, layer0_norm_weight_2d, tm=min(tm, h_sub))

    stream_0_shard = jnp.concatenate([s0, s1], axis=0)
    attn_in_0_shard = jnp.concatenate([a0, a1], axis=0)
    _, cos_128, sin_signed_128 = build_batch_cos_sin_128(
        positions, cos_table, sin_table
    )
    return stream_0_shard, attn_in_0_shard, cos_128, sin_signed_128


def entry_v3_col_embed_a2a_pallas(
    input_ids: jax.Array,
    positions: jax.Array,
    embed_col_shard: jax.Array,
    layer0_norm_weight_2d: jax.Array,
    cos_table: jax.Array,
    sin_table: jax.Array,
    tp_axis: str = "tp",
    tm: int = 256,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Column-Parallel Vocab Gather + 14 MiB All-to-All + Fused Pallas Entry Norms.

    Sharding `embed_tokens` as `[V, 8192 // TP]` (same HBM footprint per rank as `[V // TP, 8192]`)
    cuts embedding HBM gather traffic by 8x (`16 MiB` vs `128 MiB` at T=8K TP8, zero masking)
    and replaces the `112 MiB` Reduce-Scatter with a `14 MiB` All-to-All!
    """
    emb_col = embed_col_shard[input_ids]  # bf16[T, 8192 // TP]
    embed_shard = lax.all_to_all(
        emb_col,
        axis_name=tp_axis,
        split_axis=0,
        concat_axis=1,
        tiled=True,
    )  # bf16[T // TP, 8192]
    stream_0_shard, attn_in_0_shard = pallas_entry_norms(
        embed_shard, layer0_norm_weight_2d, tm=min(tm, embed_shard.shape[0])
    )
    _, cos_128, sin_signed_128 = build_batch_cos_sin_128(
        positions, cos_table, sin_table
    )
    return stream_0_shard, attn_in_0_shard, cos_128, sin_signed_128


def pallas_async_all_to_all_entry(
    src_3d: jax.Array,
    tp_axis: str = "tp",
) -> jax.Array:
    """In-kernel Pallas async remote-DMA All-to-All on `[tp_deg, t_shard, k_local]`."""
    tp_deg, t_shard, k_local = src_3d.shape

    def _a2a_body(src_ref, dst_ref, sems):
        me = lax.axis_index(tp_axis)
        if tp_deg > 1:
            barrier = pltpu.get_barrier_semaphore()
            for d in range(1, tp_deg):
                pl.semaphore_signal(
                    barrier, device_id={tp_axis: lax.rem(me + d, tp_deg)}
                )
            pl.semaphore_wait(barrier, tp_deg - 1)
        recv, sent = sems.at[0], sems.at[1]
        pltpu.make_async_copy(
            src_ref.at[pl.ds(me, 1)],
            dst_ref.at[pl.ds(me, 1)],
            recv,
        ).start()
        for d in range(1, tp_deg):
            peer = lax.rem(me + d, tp_deg)
            pltpu.make_async_remote_copy(
                src_ref=src_ref.at[pl.ds(peer, 1)],
                dst_ref=dst_ref.at[pl.ds(me, 1)],
                send_sem=sent,
                recv_sem=recv,
                device_id={tp_axis: peer},
            ).start()
        tmpl_r = pltpu.make_async_copy(
            dst_ref.at[pl.ds(0, 1)], dst_ref.at[pl.ds(0, 1)], recv
        )
        for _ in range(tp_deg):
            tmpl_r.wait()
        tmpl_s = pltpu.make_async_copy(
            src_ref.at[pl.ds(0, 1)], src_ref.at[pl.ds(0, 1)], sent
        )
        for _ in range(tp_deg - 1):
            tmpl_s.wait()

    return pl.pallas_call(
        _a2a_body,
        grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))],
        out_specs=pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
        out_shape=jax.ShapeDtypeStruct((tp_deg, t_shard, k_local), src_3d.dtype),
        scratch_shapes=[pltpu.SemaphoreType.DMA((2,))],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=300 if tp_deg > 1 else None,
        ),
    )(src_3d)


def entry_v4_col_embed_async_a2a_pallas(
    input_ids: jax.Array,
    positions: jax.Array,
    embed_col_shard: jax.Array,
    layer0_norm_weight_2d: jax.Array,
    cos_table: jax.Array,
    sin_table: jax.Array,
    tp_axis: str = "tp",
    tm: int = 256,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Column-Parallel Vocab Gather + Pallas `make_async_remote_copy` All-to-All + Fused Pallas Entry Norms."""
    t_total = input_ids.shape[0]
    k_local = embed_col_shard.shape[1]
    tp_deg = 8192 // k_local
    t_shard = t_total // tp_deg

    emb_col_3d = embed_col_shard[input_ids].reshape(tp_deg, t_shard, k_local)
    recv_3d = pallas_async_all_to_all_entry(emb_col_3d, tp_axis=tp_axis)
    embed_shard = jnp.swapaxes(recv_3d, 0, 1).reshape(t_shard, 8192)
    stream_0_shard, attn_in_0_shard = pallas_entry_norms(
        embed_shard, layer0_norm_weight_2d, tm=min(tm, t_shard)
    )
    _, cos_128, sin_signed_128 = build_batch_cos_sin_128(
        positions, cos_table, sin_table
    )
    return stream_0_shard, attn_in_0_shard, cos_128, sin_signed_128


def entry_v5_replicated_embed_local_pallas(
    input_ids_shard: jax.Array,
    positions: jax.Array,
    embed_weight_replicated: jax.Array,
    layer0_norm_weight_2d: jax.Array,
    cos_table: jax.Array,
    sin_table: jax.Array,
    tm: int = 256,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-Collective Entry: token-owner gathers its own `T // TP` token IDs from replicated `embed_tokens` + Pallas Entry Norms."""
    embed_shard = embed_weight_replicated[input_ids_shard]  # bf16[T // TP, 8192]
    stream_0_shard, attn_in_0_shard = pallas_entry_norms(
        embed_shard, layer0_norm_weight_2d, tm=min(tm, embed_shard.shape[0])
    )
    _, cos_128, sin_signed_128 = build_batch_cos_sin_128(
        positions, cos_table, sin_table
    )
    return stream_0_shard, attn_in_0_shard, cos_128, sin_signed_128


# -----------------------------------------------------------------------------
# 2. Exit Stage: Owner-Rank Last-Token Gather + Final Norm + Fused FP8 LM Head + Softcap
# -----------------------------------------------------------------------------
def pallas_fp8_lm_head_softcap(
    x_bf16: jax.Array,
    w_lm_fp8: jax.Array,
    w_lm_scale_2d: jax.Array,
    tn: int | None = None,
    vmem_limit_mb: int = 32,
) -> jax.Array:
    """Fused Pallas FP8 LM Head + `* 0.17677669529663687` + FP32 `20.0 * tanh(x / 20.0)`.

    Pads `B` to a multiple of 8 rows (`m_pad >= 8`) for TPU MXU alignment. Uses 1D
    `v_shard // tn` grid for `m_pad <= 512` (or unaligned `m_pad < 960` not divisible
    by `384`), 2D `(m_pad // bm, v_shard // tn)` grid (`bm in (480, 448, 416, 384,
    352, 512, 320)`) with `tn=2048` when `bm <= 480` (for `m_pad >= 1280`, `768`,
    `960`, and `B >= 1088` with `pad <= 64`) to avoid VMEM OOMs and unaligned
    tail-split overhead, and splits remaining unaligned large batches into a 2D
    `bm=512` head plus a 1D tail.
    """
    b_orig, h_dim = x_bf16.shape
    _, v_shard = w_lm_fp8.shape
    m_pad = max(8, ((b_orig + 7) // 8) * 8)
    bm = None
    if not (m_pad <= 512 or (m_pad < 960 and m_pad % 384 != 0)):
        bm = next(
            (d for d in (480, 448, 416, 384, 352, 512, 320) if m_pad % d == 0),
            None,
        )
        if bm is None and b_orig >= 1000:
            max_pad = 32 if b_orig < 1088 else 64
            cands = [
                (((b_orig + d - 1) // d) * d - b_orig, d == 512, -d, d)
                for d in (480, 448, 416, 384, 352, 320, 512)
                if ((b_orig + d - 1) // d) * d - b_orig <= max_pad
            ]
            if cands:
                bm = min(cands)[3]
    if tn is None:
        if bm is not None and bm <= 480 and v_shard >= 2048 and v_shard % 2048 == 0:
            eff_tn = 2048
        elif (m_pad <= 384 or m_pad >= 512) and v_shard >= 1024 and v_shard % 1024 == 0:
            eff_tn = 1024
        elif v_shard >= 512 and v_shard % 512 == 0:
            eff_tn = 512
        else:
            eff_tn = v_shard
    else:
        eff_tn = tn

    combined_scale_const = LM_HEAD_SCALE / LOGIT_CAP

    def _lm_head_kernel(x_ref, w_ref, s_ref, o_ref):
        raw = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
        # raw * w_scale * (0.17677669529663687 / 20.0), then * 20.0 after tanh
        scaled = raw * (s_ref[...] * combined_scale_const)
        o_ref[...] = LOGIT_CAP * jnp.tanh(scaled)

    eff_vmem_mb = (
        max(vmem_limit_mb, 62)
        if (eff_tn >= 1024 and m_pad > 640)
        else (max(vmem_limit_mb, 48) if (eff_tn >= 1024 and m_pad >= 512) else vmem_limit_mb)
    )
    if m_pad <= 512 or (m_pad < 960 and m_pad % 384 != 0):
        x_in = jnp.pad(x_bf16, ((0, m_pad - b_orig), (0, 0))) if m_pad > b_orig else x_bf16
        out_padded = pl.pallas_call(
            _lm_head_kernel,
            grid=(v_shard // eff_tn,),
            in_specs=[
                pl.BlockSpec((m_pad, h_dim), lambda j: (0, 0)),
                pl.BlockSpec((h_dim, eff_tn), lambda j: (0, j)),
                pl.BlockSpec((1, eff_tn), lambda j: (0, j)),
            ],
            out_specs=pl.BlockSpec((m_pad, eff_tn), lambda j: (0, j)),
            out_shape=jax.ShapeDtypeStruct((m_pad, v_shard), jnp.float32),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=eff_vmem_mb * (1 << 20),
                disable_bounds_checks=True,
            ),
            name=f"pallas_fp8_lm_head_softcap_m{m_pad}_tn{eff_tn}",
        )(x_in, w_lm_fp8, w_lm_scale_2d)
        return out_padded[:b_orig]

    if bm is not None:
        m_pad_2d = ((b_orig + bm - 1) // bm) * bm
        x_in = (
            jnp.pad(x_bf16, ((0, m_pad_2d - b_orig), (0, 0)))
            if m_pad_2d > b_orig
            else x_bf16
        )
        out_padded = pl.pallas_call(
            _lm_head_kernel,
            grid=(m_pad_2d // bm, v_shard // eff_tn),
            in_specs=[
                pl.BlockSpec((bm, h_dim), lambda i, j: (i, 0)),
                pl.BlockSpec((h_dim, eff_tn), lambda i, j: (0, j)),
                pl.BlockSpec((1, eff_tn), lambda i, j: (0, j)),
            ],
            out_specs=pl.BlockSpec((bm, eff_tn), lambda i, j: (i, j)),
            out_shape=jax.ShapeDtypeStruct((m_pad_2d, v_shard), jnp.float32),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=eff_vmem_mb * (1 << 20),
                disable_bounds_checks=True,
            ),
            name=f"pallas_fp8_lm_head_softcap_bm{bm}_m{m_pad_2d}_tn{eff_tn}",
        )(x_in, w_lm_fp8, w_lm_scale_2d)
        return out_padded[:b_orig]

    n_full = 512 if 1024 < b_orig < 1088 else (b_orig // 512) * 512
    head_out = pallas_fp8_lm_head_softcap(
        x_bf16[:n_full], w_lm_fp8, w_lm_scale_2d, tn=eff_tn, vmem_limit_mb=eff_vmem_mb
    )
    tail_out = pallas_fp8_lm_head_softcap(
        x_bf16[n_full:], w_lm_fp8, w_lm_scale_2d, tn=eff_tn, vmem_limit_mb=eff_vmem_mb
    )
    return jnp.concatenate([head_out, tail_out], axis=0)


def exit_unfused_full_t(
    stream_final_shard: jax.Array,
    last_indices: jax.Array,
    final_norm_weight: jax.Array,
    w_lm_fp8: jax.Array,
    w_lm_scale_2d: jax.Array,
    tp_axis: str = "tp",
) -> jax.Array:
    """Unfused baseline: All-Gather full [T, 8192] -> full-T model.norm(gain_center=0.0) -> gather -> XLA lm_head."""
    stream_full = lax.all_gather(
        stream_final_shard, axis_name=tp_axis, axis=0, tiled=True
    )
    # Final model.norm has gain_center=0.0 (NO +1.0!)
    normed_full = (
        rms_normalize_fp32(stream_full, eps=1e-5)
        * final_norm_weight.astype(jnp.float32)[None, :]
    ).astype(jnp.bfloat16)
    h_last = normed_full[last_indices]
    logits = (
        jnp.dot(h_last, w_lm_fp8, preferred_element_type=jnp.float32)
        * w_lm_scale_2d
        * LM_HEAD_SCALE
    )
    return LOGIT_CAP * jnp.tanh(logits * (1.0 / LOGIT_CAP))


def exit_v1_owner_gather_pallas_fp8_lm_head(
    stream_final_shard: jax.Array,
    last_indices: jax.Array,
    final_norm_weight: jax.Array,
    w_lm_fp8: jax.Array,
    w_lm_scale_2d: jax.Array,
    tp_axis: str = "tp",
    tn: int | None = None,
) -> jax.Array:
    """Optimized SP Exit: Owner-rank `last_indices` gather -> tiny psum (<=512 KiB) -> B-row norm -> Pallas FP8 LM head."""
    t_shard = stream_final_shard.shape[0]
    rank = lax.axis_index(tp_axis)
    t_start = rank * t_shard
    t_end = t_start + t_shard

    in_range = (last_indices >= t_start) & (last_indices < t_end)
    local_idx = jnp.clip(last_indices - t_start, 0, t_shard - 1)
    gathered_local = jnp.where(
        in_range[:, None],
        stream_final_shard[local_idx],
        jnp.float32(0.0),
    )
    last_stream = lax.psum(gathered_local, axis_name=tp_axis)  # [B, 8192] in FP32

    # Final model.norm has gain_center = 0.0, eps = 1e-5
    h_last = (
        rms_normalize_fp32(last_stream, eps=1e-5)
        * final_norm_weight.astype(jnp.float32)[None, :]
    ).astype(jnp.bfloat16)

    return pallas_fp8_lm_head_softcap(h_last, w_lm_fp8, w_lm_scale_2d, tn=tn)


def pallas_embed_rmsnorm_bf16(
    embed_shard: jax.Array,
    tm: int = 256,
    vmem_limit_mb: int = 32,
) -> jax.Array:
    """Single-pass Pallas FP32 RMSNorm (`eps=1e-5`) -> `bf16[T // TP, 8192]`."""
    t_shard, h_dim = embed_shard.shape
    tm_eff = next(t for t in (256, 128, 64, 32, 8) if t <= t_shard and t_shard % t == 0)
    t_orig = t_shard
    if tm == 256 and vmem_limit_mb == 32 and t_shard >= 768 and tm_eff < 32:
        pad_len = (256 - (t_shard % 256)) % 256
        if pad_len > 0:
            embed_shard = jnp.pad(embed_shard, ((0, pad_len), (0, 0)))
            t_shard = t_orig + pad_len
            tm_eff = 256
    use_sub32 = t_shard >= 3072
    eff_vmem_mb = max(vmem_limit_mb, 48) if use_sub32 else vmem_limit_mb

    def _norm_kernel(emb_ref, out_ref):
        sub_r = min(32 if use_sub32 else 128, tm_eff)
        inv_h = jnp.float32(1.0 / float(h_dim))
        for r0 in range(0, tm_eff, sub_r):
            r1 = r0 + sub_r
            sq_128 = jnp.zeros((sub_r, 128), dtype=jnp.float32)
            for c0 in range(0, h_dim, 1024):
                xf = emb_ref[r0:r1, c0 : c0 + 1024].astype(jnp.float32)
                sq_128 = sq_128 + jnp.sum(
                    (xf * xf).reshape(sub_r, 8, 128), axis=1
                )
            inv_rms = lax.rsqrt(
                jnp.sum(sq_128, axis=1, keepdims=True) * inv_h + jnp.float32(1e-5)
            )
            for c0 in range(0, h_dim, 1024):
                xf = emb_ref[r0:r1, c0 : c0 + 1024].astype(jnp.float32)
                out_ref[r0:r1, c0 : c0 + 1024] = (xf * inv_rms).astype(jnp.bfloat16)

    out = pl.pallas_call(
        _norm_kernel,
        grid=(t_shard // tm_eff,),
        in_specs=[pl.BlockSpec((tm_eff, h_dim), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((tm_eff, h_dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((t_shard, h_dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=eff_vmem_mb * (1 << 20),
            disable_bounds_checks=(h_dim >= 128 and tm_eff % 8 == 0),
        ),
        name=f"pallas_embed_rmsnorm_bf16_tm{tm_eff}",
    )(embed_shard)
    return out[:t_orig] if t_shard != t_orig else out


def _barrier_1d(tp_axis: str, tp_deg: int, me: jax.Array) -> None:
    """Global barrier across all ranks on `tp_axis` using XOR peer signaling."""
    if tp_deg <= 1:
        return
    barrier = pltpu.get_barrier_semaphore()
    for d in range(1, tp_deg):
        pl.semaphore_signal(barrier, device_id={tp_axis: me ^ jnp.int32(d)})
    pl.semaphore_wait(barrier, tp_deg - 1)


def _rmsnorm_rv_slot_to_out(
    rv_buf,
    out_buf,
    sl: int,
    *,
    tm: int,
    tp_deg: int,
    h_col: int,
    inv_h: float,
    out_dtype,
    inv_mask_col: jax.Array | None = None,
) -> None:
    """Compute FP32 RMSNorm across `rv_buf[sl, :tp_deg]` and store bf16/f32 into `out_buf[sl]`."""
    sq_128 = jnp.zeros((tm, 128), dtype=jnp.float32)
    if h_col >= 1024:
        for p in range(tp_deg):
            xp = rv_buf[sl, p, :, :].astype(jnp.float32)
            for c0 in range(0, h_col, 1024):
                xs = xp[:, c0 : c0 + 1024]
                sq_128 = sq_128 + jnp.sum((xs * xs).reshape(tm, 8, 128), axis=1)
    else:
        p_grp = 1024 // h_col
        for p0 in range(0, tp_deg, p_grp):
            xs = jnp.concatenate(
                [rv_buf[sl, p0 + k, :, :].astype(jnp.float32) for k in range(p_grp)],
                axis=1,
            )
            sq_128 = sq_128 + jnp.sum((xs * xs).reshape(tm, 8, 128), axis=1)
    inv_r = lax.rsqrt(
        jnp.sum(sq_128, axis=1, keepdims=True) * jnp.float32(inv_h)
        + jnp.float32(1e-5)
    )
    inv_mask_nz = inv_mask_col != 0 if inv_mask_col is not None else None
    if inv_mask_nz is not None:
        inv_r = jnp.where(inv_mask_nz, inv_r, jnp.float32(0.0))
    for p in range(tp_deg):
        xp = rv_buf[sl, p, :, :].astype(jnp.float32)
        normed = (xp * inv_r).astype(jnp.bfloat16)
        if inv_mask_nz is not None:
            normed = jnp.where(inv_mask_nz, normed, jnp.bfloat16(0.0))
        out_buf[sl, :, p * h_col : (p + 1) * h_col] = (
            normed.astype(jnp.float32) if out_dtype == jnp.float32 else normed
        )


def _resolve_fused_gather_chunk_t(t_total: int, tp_deg: int) -> int | None:
    """Return largest per-call token chunk `<= 65536` whose per-rank shard is a multiple of 128."""
    if t_total <= 65536:
        t_shard = t_total // tp_deg
        return t_total if (t_shard >= 128 and t_shard % 128 == 0) else None
    max_chunks = t_total // (128 * tp_deg)
    min_chunks = (t_total + 65535) // 65536
    for n_chunks in range(min_chunks, max_chunks + 1):
        if t_total % n_chunks == 0:
            chunk_t = t_total // n_chunks
            c_shard = chunk_t // tp_deg
            if c_shard >= 128 and c_shard % 128 == 0:
                return chunk_t
    return None


def pallas_entry_fused_gather_a2a_norm(
    input_ids: jax.Array,
    embed_col_shard: jax.Array,
    *,
    org_vocab_size: int,
    tp_deg: int,
    tp_axis: str = "model",
    out_dtype=jnp.float32,
    g_batch: int | None = None,
) -> jax.Array:
    """Fused local 16-row HBM vocab gather + double-buffered VMEM A2A + FP32 RMSNorm.

    Eliminates external `embed_col_shard[safe_ids]` gather fusion and `emb_col` HBM roundtrip.
    Streams `input_ids` in double-buffered `(2, tp_deg, tm)` SMEM tiles (`<= 16 KiB` regardless
    of `T`) and restricts each `pallas_call` to `<= 65536` HBM DMAs per chip by construction
    (caller chunks `T > 65536` via `_resolve_fused_gather_chunk_t`).
    """
    t_total = input_ids.shape[0]
    v_rows, h_col = embed_col_shard.shape
    t_shard = t_total // tp_deg
    h_dim = tp_deg * h_col
    tm = 128 if (t_shard >= 256 and t_shard % 256 == 0) else 64
    dma_rows = 16
    if g_batch is None:
        g_batch = 64 if (tm >= 64 and h_col <= 512) else min(64, tm)
    if t_shard < 128 or t_shard % tm != 0 or tm % g_batch != 0:
        raise ValueError(f"Unsupported t_shard={t_shard} tm={tm} g_batch={g_batch}")
    if h_col % 128 != 0 or v_rows < dma_rows or v_rows % dma_rows != 0:
        raise ValueError(f"Unsupported embed shape {embed_col_shard.shape}")
    n_tiles = t_shard // tm
    if n_tiles < 2 or n_tiles % 2 != 0:
        raise ValueError(f"Expected even n_tiles >= 2, got {n_tiles}")

    hop_ds = tuple(range(tp_deg - 1, 0, -1))
    inv_h = 1.0 / float(h_dim)
    max_br = v_rows - dma_rows
    row_mask_bits = ~15
    n_cstrips = h_col // 128
    ids_in = input_ids.reshape(tp_deg, n_tiles, tm).swapaxes(0, 1)

    def _kernel(
        ids_ref,
        emb_hbm,
        o_ref,
        send_buf,
        rv_buf,
        out_buf,
        slot_buf,
        sems,
        ack_sems,
        row_sems,
        ids_smem_buf,
        ids_sems,
    ):
        me = lax.axis_index(tp_axis).astype(jnp.int32)
        _barrier_1d(tp_axis, tp_deg, me)
        recv0, recv1, sent_s, out_s0, out_s1 = (
            sems.at[0],
            sems.at[1],
            sems.at[2],
            sems.at[3],
            sems.at[4],
        )
        row_iota = lax.broadcasted_iota(jnp.int32, (dma_rows, 128), 0)
        row_iota_g = lax.broadcasted_iota(jnp.int32, (g_batch, 128), 0)

        def _start_ids_dma(ti, sl: int):
            pltpu.make_async_copy(
                ids_ref.at[pl.ds(ti, 1), :, :],
                ids_smem_buf.at[pl.ds(sl, 1), :, :],
                ids_sems.at[sl],
            ).start()

        def _wait_ids_dma(sl: int):
            pltpu.make_async_copy(
                ids_ref.at[pl.ds(0, 1), :, :],
                ids_smem_buf.at[pl.ds(sl, 1), :, :],
                ids_sems.at[sl],
            ).wait()

        def _gather_peer_rows(p_id, dst_buf, dst_sl: int):
            def _grp_body(g_idx, _):
                g0 = g_idx * g_batch
                in_rs, sub_rs = [], []
                for k in range(g_batch):
                    tid = ids_smem_buf[dst_sl, p_id, g0 + k]
                    in_r = (tid >= 0) & (tid < org_vocab_size)
                    safe_tid = jnp.where(in_r, tid, jnp.int32(0))
                    br = pl.multiple_of(
                        jnp.minimum(safe_tid & jnp.int32(row_mask_bits), jnp.int32(max_br)),
                        8,
                    )
                    pltpu.make_async_copy(
                        emb_hbm.at[pl.ds(br, dma_rows), :],
                        slot_buf.at[pl.ds(k * dma_rows, dma_rows), :],
                        row_sems.at[k],
                    ).start()
                    in_rs.append(in_r)
                    sub_rs.append(safe_tid - br)

                for k in range(g_batch):
                    pltpu.make_async_copy(
                        slot_buf.at[pl.ds(k * dma_rows, dma_rows), :],
                        slot_buf.at[pl.ds(k * dma_rows, dma_rows), :],
                        row_sems.at[k],
                    ).wait()

                for c_idx in range(n_cstrips):
                    c_sl = pl.ds(c_idx * 128, 128)
                    acc = jnp.zeros((g_batch, 128), dtype=jnp.float32)
                    for k in range(g_batch):
                        blk = slot_buf[pl.ds(k * dma_rows, dma_rows), c_sl].astype(
                            jnp.float32
                        )
                        row_b = jnp.broadcast_to(
                            jnp.sum(
                                jnp.where(row_iota == sub_rs[k], blk, jnp.float32(0.0)),
                                axis=0,
                                keepdims=True,
                            ),
                            (g_batch, 128),
                        )
                        acc = jnp.where((row_iota_g == k) & in_rs[k], row_b, acc)
                    dst_buf[dst_sl, pl.ds(p_id, 1), pl.ds(g0, g_batch), c_sl] = (
                        acc.astype(jnp.bfloat16)[None, :, :]
                    )
                return None

            lax.fori_loop(0, tm // g_batch, _grp_body, None)

        def _gather_and_send(sl: int):
            _wait_ids_dma(sl)
            rsem = recv0 if sl == 0 else recv1
            _gather_peer_rows(me, rv_buf, sl)
            if tp_deg > 1:

                def _peer_step(d_idx, _):
                    d = (tp_deg - 1) - d_idx
                    peer = me ^ jnp.int32(d)
                    _gather_peer_rows(peer, send_buf, sl)
                    pltpu.make_async_remote_copy(
                        src_ref=send_buf.at[sl, pl.ds(peer, 1), :, :],
                        dst_ref=rv_buf.at[sl, pl.ds(me, 1), :, :],
                        send_sem=sent_s,
                        recv_sem=rsem,
                        device_id={tp_axis: peer},
                    ).start()
                    return None

                lax.fori_loop(0, tp_deg - 1, _peer_step, None)

        def _wait_a2a(sl: int):
            rsem = recv0 if sl == 0 else recv1
            if tp_deg > 1:
                tmpl_r = pltpu.make_async_copy(
                    rv_buf.at[sl, pl.ds(0, 1)], rv_buf.at[sl, pl.ds(0, 1)], rsem
                )
                for _ in range(tp_deg - 1):
                    tmpl_r.wait()

        _start_ids_dma(0, 0)
        _start_ids_dma(1, 1)
        _gather_and_send(0)
        n_pairs = n_tiles // 2

        def _pair_step(p_idx, _):
            ti0 = p_idx * 2
            ti1 = ti0 + 1
            if tp_deg > 1:

                @pl.when(p_idx > 0)
                def _w_ack1():
                    pl.semaphore_wait(ack_sems.at[1], tp_deg - 1)

            _gather_and_send(1)
            _wait_a2a(0)

            @pl.when(p_idx > 0)
            def _w_out0():
                pltpu.make_async_copy(
                    out_buf.at[0], o_ref.at[pl.ds((ti0 - 2) * tm, tm)], out_s0
                ).wait()

            _rmsnorm_rv_slot_to_out(
                rv_buf,
                out_buf,
                0,
                tm=tm,
                tp_deg=tp_deg,
                h_col=h_col,
                inv_h=inv_h,
                out_dtype=out_dtype,
            )
            if tp_deg > 1:

                @pl.when(p_idx + 1 < n_pairs)
                def _s_ack0():
                    for d in hop_ds:
                        pl.semaphore_signal(
                            ack_sems.at[0], device_id={tp_axis: me ^ jnp.int32(d)}
                        )

            pltpu.make_async_copy(
                out_buf.at[0], o_ref.at[pl.ds(ti0 * tm, tm)], out_s0
            ).start()

            @pl.when(p_idx + 1 < n_pairs)
            def _pf0():
                _start_ids_dma(ti1 + 1, 0)
                if tp_deg > 1:
                    pl.semaphore_wait(ack_sems.at[0], tp_deg - 1)
                _gather_and_send(0)

            _wait_a2a(1)

            @pl.when(p_idx > 0)
            def _w_out1():
                pltpu.make_async_copy(
                    out_buf.at[1], o_ref.at[pl.ds((ti1 - 2) * tm, tm)], out_s1
                ).wait()

            _rmsnorm_rv_slot_to_out(
                rv_buf,
                out_buf,
                1,
                tm=tm,
                tp_deg=tp_deg,
                h_col=h_col,
                inv_h=inv_h,
                out_dtype=out_dtype,
            )
            if tp_deg > 1:

                @pl.when(p_idx + 1 < n_pairs)
                def _s_ack1():
                    for d in hop_ds:
                        pl.semaphore_signal(
                            ack_sems.at[1], device_id={tp_axis: me ^ jnp.int32(d)}
                        )

            pltpu.make_async_copy(
                out_buf.at[1], o_ref.at[pl.ds(ti1 * tm, tm)], out_s1
            ).start()

            @pl.when(ti1 + 2 < n_tiles)
            def _pf_ids1():
                _start_ids_dma(ti1 + 2, 1)

            return None

        lax.fori_loop(0, n_pairs, _pair_step, None)

        for rem_i in range(max(0, n_tiles - 2), n_tiles):
            rsl = rem_i % 2
            osem_w = out_s0 if rsl == 0 else out_s1
            pltpu.make_async_copy(
                out_buf.at[rsl], o_ref.at[pl.ds(rem_i * tm, tm)], osem_w
            ).wait()
        if tp_deg > 1:
            tmpl_s = pltpu.make_async_copy(
                send_buf.at[0, pl.ds(0, 1)], send_buf.at[0, pl.ds(0, 1)], sent_s
            )
            for _ in range(n_tiles * (tp_deg - 1)):
                tmpl_s.wait()

    return pl.pallas_call(
        _kernel,
        grid=(1,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((t_shard, h_dim), out_dtype),
        scratch_shapes=[
            pltpu.VMEM((2, tp_deg, tm, h_col), jnp.bfloat16),
            pltpu.VMEM((2, tp_deg, tm, h_col), jnp.bfloat16),
            pltpu.VMEM((2, tm, h_dim), out_dtype),
            pltpu.VMEM((g_batch * dma_rows, h_col), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((5,)),
            pltpu.SemaphoreType.REGULAR((2,)),
            pltpu.SemaphoreType.DMA((g_batch,)),
            pltpu.SMEM((2, tp_deg, tm), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=302 if tp_deg > 1 else None,
            vmem_limit_bytes=48 * (1 << 20),
            disable_bounds_checks=True,
        ),
        name=f"pallas_embed_rmsnorm_bf16_a2a_tm{tm}_gather",
    )(ids_in, embed_col_shard)


def pallas_entry_fused_a2a_norm(
    src_3d: jax.Array,
    tp_axis: str = "model",
    out_dtype=jnp.float32,
    valid_mask_2d: jax.Array | None = None,
) -> jax.Array:
    """Double-buffered VMEM async All-to-All overlapped with FP32 RMSNorm.

    Pushes `[tp_deg, tm, h_col]` tiles into VMEM `rv_buf` in descending XOR hop order,
    eliminating the `recv_3d` HBM write, `swapaxes` copy, and `bf16 -> f32` cast.
    When `valid_mask_2d` (`int32[t_shard, 128]`) is supplied, masks out-of-range
    tokens in registers before casting to avoid an external XLA `where`.
    """
    tp_deg, t_shard, h_col = src_3d.shape
    h_dim = tp_deg * h_col
    t_orig = t_shard

    def _pick_tm_cands(ts: int) -> tuple[int, ...]:
        if tp_deg == 8 and ts >= 16384 and out_dtype == jnp.bfloat16:
            return (256, 128, 64, 32, 8)
        if (tp_deg == 16 and ts <= 4096) or (
            tp_deg == 8 and (ts <= 512 or (ts == 1024 and out_dtype == jnp.bfloat16))
        ):
            return (64, 32, 8)
        return (128, 64, 32, 8)

    tm = next(t for t in _pick_tm_cands(t_shard) if t <= t_shard and t_shard % t == 0)
    if t_shard > 64 and tm < 32:
        pad_to = (
            64
            if (t_shard < 1024 or (tp_deg == 16 and t_shard <= 4096))
            else 128
        )
        pad_len = (pad_to - (t_shard % pad_to)) % pad_to
        if pad_len > 0:
            src_3d = jnp.pad(src_3d, ((0, 0), (0, pad_len), (0, 0)))
            if valid_mask_2d is not None:
                valid_mask_2d = jnp.pad(valid_mask_2d, ((0, pad_len), (0, 0)))
            t_shard = t_orig + pad_len
            tm = next(t for t in _pick_tm_cands(t_shard) if t <= t_shard and t_shard % t == 0)
    n_tiles = t_shard // tm
    hop_ds = (
        (1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14, 15)
        if tp_deg == 16
        else (
            (1, 2, 4, 3, 5, 6, 7)
            if tp_deg == 8
            else tuple(range(tp_deg - 1, 0, -1))
        )
    )
    inv_h = 1.0 / float(h_dim)
    has_mask = valid_mask_2d is not None
    use_fori2 = n_tiles >= 2 and n_tiles % 2 == 0

    def _fused_a2a_norm_kernel(*refs):
        if has_mask:
            s3_ref, vm_ref, o_ref, rv_buf, out_buf, sems, ack_sems = refs
        else:
            s3_ref, o_ref, rv_buf, out_buf, sems, ack_sems = refs
        me = lax.axis_index(tp_axis).astype(jnp.int32)
        _barrier_1d(tp_axis, tp_deg, me)
        recv0, recv1, sent_s, out_s0, out_s1 = (
            sems.at[0],
            sems.at[1],
            sems.at[2],
            sems.at[3],
            sems.at[4],
        )

        def _start_a2a(t_idx, sl: int):
            rsem = recv0 if sl == 0 else recv1
            t0 = t_idx * tm
            pltpu.make_async_copy(
                s3_ref.at[pl.ds(me, 1), pl.ds(t0, tm), :],
                rv_buf.at[sl, pl.ds(me, 1), :, :],
                rsem,
            ).start()
            for d in hop_ds:
                peer = me ^ jnp.int32(d)
                pltpu.make_async_remote_copy(
                    src_ref=s3_ref.at[pl.ds(peer, 1), pl.ds(t0, tm), :],
                    dst_ref=rv_buf.at[sl, pl.ds(me, 1), :, :],
                    send_sem=sent_s,
                    recv_sem=rsem,
                    device_id={tp_axis: peer},
                ).start()

        def _wait_a2a(sl: int):
            rsem = recv0 if sl == 0 else recv1
            tmpl_r = pltpu.make_async_copy(
                rv_buf.at[sl, pl.ds(0, 1)], rv_buf.at[sl, pl.ds(0, 1)], rsem
            )
            for _ in range(tp_deg):
                tmpl_r.wait()

        def _norm_tile(sl: int, ti):
            m_col = vm_ref[pl.ds(ti * tm, tm), 0:1] if has_mask else None
            _rmsnorm_rv_slot_to_out(
                rv_buf,
                out_buf,
                sl,
                tm=tm,
                tp_deg=tp_deg,
                h_col=h_col,
                inv_h=inv_h,
                out_dtype=out_dtype,
                inv_mask_col=m_col,
            )

        _start_a2a(0, 0)
        if use_fori2:
            n_pairs = n_tiles // 2

            def _pair_step(p_idx, _):
                ti0 = p_idx * 2
                ti1 = ti0 + 1
                if tp_deg > 1:

                    @pl.when(p_idx > 0)
                    def _w_ack1():
                        pl.semaphore_wait(ack_sems.at[1], tp_deg - 1)

                _start_a2a(ti0 + 1, 1)
                _wait_a2a(0)

                @pl.when(p_idx > 0)
                def _w_out0():
                    pltpu.make_async_copy(
                        out_buf.at[0], o_ref.at[pl.ds((ti0 - 2) * tm, tm)], out_s0
                    ).wait()

                _norm_tile(0, ti0)
                if tp_deg > 1:

                    @pl.when(p_idx + 1 < n_pairs)
                    def _s_ack0():
                        for d in hop_ds:
                            pl.semaphore_signal(
                                ack_sems.at[0], device_id={tp_axis: me ^ jnp.int32(d)}
                            )

                pltpu.make_async_copy(
                    out_buf.at[0], o_ref.at[pl.ds(ti0 * tm, tm)], out_s0
                ).start()

                @pl.when(p_idx + 1 < n_pairs)
                def _pf0():
                    if tp_deg > 1:
                        pl.semaphore_wait(ack_sems.at[0], tp_deg - 1)
                    _start_a2a(ti1 + 1, 0)

                _wait_a2a(1)

                @pl.when(p_idx > 0)
                def _w_out1():
                    pltpu.make_async_copy(
                        out_buf.at[1], o_ref.at[pl.ds((ti1 - 2) * tm, tm)], out_s1
                    ).wait()

                _norm_tile(1, ti1)
                if tp_deg > 1:

                    @pl.when(p_idx + 1 < n_pairs)
                    def _s_ack1():
                        for d in hop_ds:
                            pl.semaphore_signal(
                                ack_sems.at[1], device_id={tp_axis: me ^ jnp.int32(d)}
                            )

                pltpu.make_async_copy(
                    out_buf.at[1], o_ref.at[pl.ds(ti1 * tm, tm)], out_s1
                ).start()
                return None

            lax.fori_loop(0, n_pairs, _pair_step, None)
        else:
            for ti in range(n_tiles):
                sl = ti % 2
                if ti == 0 and n_tiles > 1:
                    _start_a2a(1, 1)
                elif ti + 1 < n_tiles:
                    if tp_deg > 1:
                        pl.semaphore_wait(ack_sems.at[1 - sl], tp_deg - 1)
                    _start_a2a(ti + 1, 1 - sl)
                _wait_a2a(sl)
                if ti >= 2:
                    osl_w = ti % 2
                    osem_w = out_s0 if osl_w == 0 else out_s1
                    pltpu.make_async_copy(
                        out_buf.at[osl_w], o_ref.at[pl.ds((ti - 2) * tm, tm)], osem_w
                    ).wait()
                _norm_tile(sl, ti)
                if ti + 2 < n_tiles and tp_deg > 1:
                    for d in hop_ds:
                        pl.semaphore_signal(
                            ack_sems.at[sl], device_id={tp_axis: me ^ jnp.int32(d)}
                        )
                osem = out_s0 if sl == 0 else out_s1
                pltpu.make_async_copy(
                    out_buf.at[sl], o_ref.at[pl.ds(ti * tm, tm)], osem
                ).start()
        for rem_i in range(max(0, n_tiles - 2), n_tiles):
            rsl = rem_i % 2
            osem_w = out_s0 if rsl == 0 else out_s1
            pltpu.make_async_copy(
                out_buf.at[rsl], o_ref.at[pl.ds(rem_i * tm, tm)], osem_w
            ).wait()
        tmpl_s = pltpu.make_async_copy(
            s3_ref.at[pl.ds(0, 1), pl.ds(0, tm), :],
            s3_ref.at[pl.ds(0, 1), pl.ds(0, tm), :],
            sent_s,
        )
        for _ in range(n_tiles * (tp_deg - 1)):
            tmpl_s.wait()

    in_specs = [pl.BlockSpec(memory_space=pltpu.HBM)]
    call_args = [src_3d]
    if has_mask:
        in_specs.append(pl.BlockSpec((t_shard, 128), lambda *_: (0, 0)))
        call_args.append(valid_mask_2d)

    out = pl.pallas_call(
        _fused_a2a_norm_kernel,
        grid=(1,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((t_shard, h_dim), out_dtype),
        scratch_shapes=[
            pltpu.VMEM((2, tp_deg, tm, h_col), jnp.bfloat16),
            pltpu.VMEM((2, tm, h_dim), out_dtype),
            pltpu.SemaphoreType.DMA((5,)),
            pltpu.SemaphoreType.REGULAR((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=301 if tp_deg > 1 else None,
            vmem_limit_bytes=(48 if out_dtype == jnp.float32 else 32) * (1 << 20),
            disable_bounds_checks=True,
        ),
        name=f"pallas_embed_rmsnorm_bf16_a2a_tm{tm}",
    )(*call_args)
    return out[:t_orig] if t_shard != t_orig else out


def _sc_gather_2d(
    table: jax.Array,
    indices: jax.Array,
    *,
    num_streams: int = 2,
    num_row_subchunks: int = 16,
    col_chunk_size: int = 512,
    unpack_col_chunk: int = 128,
) -> jax.Array:
    """SparseCore `pl.Indirect` 2D row gather supporting `bf16` (`packing=2`) and `f32` (`packing=1`)."""
    if table.ndim != 2 or indices.ndim != 1 or indices.size == 0:
        return table[indices]
    if table.dtype not in (jnp.bfloat16, jnp.float32):
        return table[indices]
    try:
        sc_info = pltpu.get_tpu_info().sparse_core
    except Exception:
        sc_info = None
    if sc_info is None:
        return table[indices]
    v_rows, h_col = table.shape
    col_size = min(col_chunk_size, h_col)
    if h_col % col_size != 0 or col_size % unpack_col_chunk != 0:
        return table[indices]

    from jax.experimental.pallas import tpu_sc as plsc
    from sglang_tpu.moe.pallas.sparse_core import core_map_helper

    out_size = indices.size
    packing = 32 // jax.dtypes.itemsize_bits(table.dtype)
    if v_rows % packing != 0:
        table = jnp.pad(table, ((0, packing - (v_rows % packing)), (0, 0)))

    num_lanes = sc_info.num_lanes
    num_cores = sc_info.num_cores * sc_info.num_subcores
    sc_unit = num_lanes * num_cores
    if out_size % sc_unit != 0:
        return table[indices]
    eff_streams = min(num_streams, max(1, out_size // sc_unit))
    eff_subchunks = num_row_subchunks
    while eff_subchunks > eff_streams and (sc_unit * eff_subchunks > out_size):
        eff_subchunks //= 2
    if eff_subchunks % eff_streams != 0:
        eff_subchunks = eff_streams
    if out_size % (sc_unit * eff_subchunks) != 0:
        exact_r = next(
            (
                r
                for r in (64, 32, 16, 8, 4, 2, 1)
                if r <= eff_subchunks and out_size % (sc_unit * r) == 0
            ),
            None,
        )
        if exact_r is not None:
            eff_subchunks = exact_r
            if eff_subchunks < eff_streams or (eff_subchunks % eff_streams != 0):
                eff_streams = (
                    1
                    if eff_subchunks == 1
                    else next(
                        s
                        for s in range(eff_streams, 0, -1)
                        if eff_subchunks % s == 0
                    )
                )

    row_subchunk_size = num_lanes
    row_chunk_size = row_subchunk_size * eff_subchunks
    block_size = row_chunk_size * num_cores
    out_pad_size = ((out_size + block_size - 1) // block_size) * block_size - out_size
    if out_pad_size:
        indices = jnp.pad(indices, ((0, out_pad_size)))
    num_blocks = (out_size + out_pad_size) // block_size
    num_cols = h_col // col_size
    n_steps = eff_subchunks // eff_streams

    def main_kernel(in_hbm_ref, idx_hbm_ref, out_hbm_ref):
        core_index = lax.axis_index(("core", "subcore"))
        in_hbm_i32 = in_hbm_ref.bitcast(jnp.int32)
        out_hbm_i32 = out_hbm_ref.bitcast(jnp.int32)

        def inner_pipeline(*refs):
            idx_ref = refs[-1]
            r = pl.program_id(0)
            g_refs = refs[:eff_streams]
            out_ref = refs[eff_streams]
            for s in range(eff_streams):
                out_row_off = s * (num_lanes // packing)
                if packing == 1:
                    def _col_loop_1(col_base, g_s=g_refs[s], o_off=out_row_off):
                        csl = pl.ds(col_base, unpack_col_chunk)
                        out_ref[pl.ds(o_off, num_lanes), csl] = g_s[:, csl]

                    plsc.parallel_loop(0, col_size, step=unpack_col_chunk)(_col_loop_1)
                else:
                    subchunk_idx = r * eff_streams + s
                    subchunk_ids = idx_ref[
                        pl.ds(subchunk_idx * row_subchunk_size, row_subchunk_size)
                    ]
                    idx_rem = jnp.bitwise_and(subchunk_ids, 1)
                    if packing == 2:
                        dshifts = jnp.left_shift(idx_rem, 4)

                        def _col_loop_2(
                            col_base, g_s=g_refs[s], ds_v=dshifts, o_off=out_row_off
                        ):
                            csl = pl.ds(col_base, unpack_col_chunk)
                            for i in range(num_lanes // 2):
                                k0 = i * 2
                                v0 = jnp.bitwise_and(
                                    jnp.bitwise_right_shift(
                                        g_s[pl.ds(k0, 1), csl], ds_v[k0]
                                    ),
                                    0xFFFF,
                                )
                                v1 = jnp.left_shift(
                                    jnp.bitwise_right_shift(
                                        g_s[pl.ds(k0 + 1, 1), csl], ds_v[k0 + 1]
                                    ),
                                    16,
                                )
                                out_ref[pl.ds(o_off + i, 1), csl] = jnp.bitwise_or(
                                    v0, v1
                                )
                    else:

                        def _col_loop_2(
                            col_base,
                            g_s=g_refs[s],
                            idx_r=idx_rem,
                            o_off=out_row_off,
                        ):
                            csl = pl.ds(col_base, unpack_col_chunk)
                            for i in range(num_lanes // packing):
                                packed = jnp.zeros(
                                    (1, unpack_col_chunk), dtype=jnp.int32
                                )
                                for j in range(packing):
                                    k = i * packing + j
                                    dshift = jnp.left_shift(idx_r[k], 4)
                                    val = jnp.bitwise_and(
                                        jnp.bitwise_right_shift(
                                            g_s[pl.ds(k, 1), csl], dshift
                                        ),
                                        0xFFFF,
                                    )
                                    packed = jnp.bitwise_or(
                                        packed, jnp.left_shift(val, j * 16)
                                    )
                                out_ref[pl.ds(o_off + i, 1), csl] = packed

                    plsc.parallel_loop(0, col_size, step=unpack_col_chunk)(_col_loop_2)

        def outer_pipeline(idx_ref):
            b = pl.program_id(0)
            base_step = (b * num_cores + core_index) * n_steps

            def _step_fn(*step_refs):
                return inner_pipeline(*step_refs, idx_ref)

            shift = 0 if packing == 1 else 1
            in_specs = tuple(
                pl.BlockSpec(
                    (pl.Indirect(row_subchunk_size), col_size),
                    lambda r, c, s=s: (
                        jnp.bitwise_right_shift(
                            idx_ref[
                                pl.ds(
                                    (r * eff_streams + s) * row_subchunk_size,
                                    row_subchunk_size,
                                )
                            ],
                            shift,
                        )
                        if shift
                        else idx_ref[
                            pl.ds(
                                (r * eff_streams + s) * row_subchunk_size,
                                row_subchunk_size,
                            )
                        ],
                        c,
                    ),
                )
                for s in range(eff_streams)
            )
            out_spec = pl.BlockSpec(
                (eff_streams * (num_lanes // packing), col_size),
                lambda r, c: (base_step + r, c),
            )
            pltpu.emit_pipeline(
                _step_fn,
                grid=(n_steps, num_cols),
                in_specs=in_specs,
                out_specs=out_spec,
            )(*[in_hbm_i32] * eff_streams, out_hbm_i32)

        pltpu.emit_pipeline(
            outer_pipeline,
            grid=(num_blocks,),
            in_specs=pl.BlockSpec(
                (row_chunk_size,),
                lambda b: (b * num_cores + core_index,),
            ),
        )(idx_hbm_ref)

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = core_map_helper.kernel(
        main_kernel,
        out_type=jax.ShapeDtypeStruct((out_size + out_pad_size, h_col), table.dtype),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        mesh=vector_mesh,
        name=f"sc_gather_p{packing}_s{eff_streams}_r{eff_subchunks}_c{col_size}",
    )(table, indices)
    return out[:out_size] if out_pad_size else out


def sp_entry_col_a2a(
    input_ids: jax.Array,
    embed_col_shard: jax.Array,
    *,
    org_vocab_size: int,
    start_is_zero: bool = True,
    tp_axis: str = "model",
    async_a2a: bool = False,
    stream_bf16: bool = False,
) -> jax.Array:
    """Column-sharded `[V, H / tp]` embedding lookup + `lax.all_to_all` + sharded `embed_norm`.

    Masks out-of-range (`< 0` or `>= org_vocab_size`) token IDs to `0.0` identically to
    `VocabParallelEmbedding`.
    - When `start_is_zero=True` (`start == 0`), returns `stream_0_shard` viewed as a
      contiguous `f32[T, H / tp]` tensor so `stream.shape[0] == T` for downstream checks
      while transferring zero extra bytes.
    - When `start_is_zero=False` (`start > 0`), SparseCore-all-gathers `bf16[T / tp, H]`
      and casts to `f32[T, H]`.
    """
    from sglang_tpu.envs import envs as _tpu_envs

    async_env = getattr(_tpu_envs, "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A", None)
    use_async_a2a = async_a2a or bool(async_env is not None and async_env.get())
    t_total = input_ids.shape[0]
    v_rows, h_col = embed_col_shard.shape
    if use_async_a2a:
        tp_deg = 8192 // h_col
        t_shard = t_total // tp_deg
        out_dt = (
            jnp.bfloat16
            if (stream_bf16 or not start_is_zero)
            else jnp.float32
        )
        # XLA gather + fused async A2A/RMSNorm (`pallas_entry_fused_a2a_norm`) outperforms
        # `pallas_entry_fused_gather_a2a_norm` on TP=16 across T=4K..128K (-11%..-21%, 0-ULP).
        valid = (input_ids >= 0) & (input_ids < org_vocab_size)
        safe_ids = jnp.where(valid, input_ids, 0)
        if (
            tp_deg > 1
            and t_shard >= 8
            and t_shard % 8 == 0
            and h_col % 128 == 0
        ):
            from .kernel_a1 import pallas_axis_index_1d

            if t_total >= 1024 and t_total % 2 == 0 and h_col % 128 == 0:
                emb_col = _sc_gather_2d(
                    embed_col_shard,
                    safe_ids,
                    num_streams=2,
                    num_row_subchunks=(
                        64
                        if t_total >= 32768
                        else (32 if t_total >= 2048 else (8 if h_col >= 1024 else 16))
                    ),
                    col_chunk_size=1024 if (h_col % 1024 == 0 and t_total >= 16384) else 512,
                    unpack_col_chunk=(
                        256
                        if (
                            t_total in (2048, 4096, 8192)
                            and h_col >= 256
                            and h_col % 256 == 0
                        )
                        else 128
                    ),
                )
            else:
                emb_col = embed_col_shard[safe_ids]
            me = pallas_axis_index_1d(tp_axis)[0]
            v_loc = lax.dynamic_slice_in_dim(
                valid.astype(jnp.int32), me * t_shard, t_shard, axis=0
            )
            valid_2d = jnp.broadcast_to(v_loc[:, None], (t_shard, 128))
            normed = pallas_entry_fused_a2a_norm(
                emb_col.reshape(tp_deg, t_shard, h_col),
                tp_axis=tp_axis,
                out_dtype=out_dt,
                valid_mask_2d=valid_2d,
            )
            if start_is_zero:
                return normed.reshape(t_total, h_col)
            return lax.all_gather(normed, axis_name=tp_axis, axis=0, tiled=True).astype(
                jnp.float32
            )
        emb_col = jnp.where(valid[:, None], embed_col_shard[safe_ids], jnp.bfloat16(0.0))
        recv_3d = pallas_async_all_to_all_entry(
            emb_col.reshape(tp_deg, t_shard, h_col), tp_axis=tp_axis
        )
        embed_shard = jnp.swapaxes(recv_3d, 0, 1).reshape(t_shard, 8192)
        if t_shard >= 8 and t_shard % 8 == 0 and embed_shard.shape[1] == 8192:
            normed_bf16 = pallas_embed_rmsnorm_bf16(embed_shard)
        else:
            normed_bf16 = rms_normalize_fp32(embed_shard, eps=1e-5).astype(jnp.bfloat16)
    else:
        valid = (input_ids >= 0) & (input_ids < org_vocab_size)
        safe_ids = jnp.where(valid, input_ids, 0)
        emb_col = jnp.where(valid[:, None], embed_col_shard[safe_ids], jnp.bfloat16(0.0))
        embed_shard = lax.all_to_all(
            emb_col,
            axis_name=tp_axis,
            split_axis=0,
            concat_axis=1,
            tiled=True,
        )
        normed_bf16 = rms_normalize_fp32(embed_shard, eps=1e-5).astype(jnp.bfloat16)
    if start_is_zero:
        return (
            normed_bf16 if stream_bf16 else normed_bf16.astype(jnp.float32)
        ).reshape(t_total, h_col)
    return lax.all_gather(normed_bf16, axis_name=tp_axis, axis=0, tiled=True).astype(
        jnp.float32
    )


def sharded_rope_gather_128(
    positions: jax.Array,
    cos_sin_128_table: jax.Array,
    *,
    tp_axis: str = "model",
    tp_size: int = 8,
    pos_pre_sliced: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Gathers `T / tp` positions per rank from `[max_pos, 128]` `[cos | signed_sin]` + SparseCore `all_gather`."""
    if pos_pre_sliced:
        pos_local = positions
    else:
        from .kernel_a1 import pallas_axis_index_1d

        t_shard = positions.shape[0] // tp_size
        me = pallas_axis_index_1d(tp_axis)[0]
        pos_local = lax.dynamic_slice_in_dim(positions, me * t_shard, t_shard, axis=0)
    pos_safe = jnp.clip(pos_local, 0, cos_sin_128_table.shape[0] - 1)
    try:
        sc_info = pltpu.get_tpu_info().sparse_core
    except Exception:
        sc_info = None
    if (
        sc_info is not None
        and pos_safe.shape[0] >= 1024
        and cos_sin_128_table.shape[1] == 128
    ):
        t_pos = pos_safe.shape[0]
        cs_local = _sc_gather_2d(
            cos_sin_128_table,
            pos_safe,
            num_streams=4 if t_pos >= 16384 else 2,
            num_row_subchunks=64 if (t_pos == 1024 or t_pos >= 32768) else (32 if t_pos >= 16384 else 16),
            col_chunk_size=128,
        )
    else:
        cs_local = cos_sin_128_table[pos_safe]
    if (
        sc_info is not None
        and tp_size in (8, 16)
        and cs_local.shape[0] >= 512
        and cs_local.shape[0] % 256 == 0
    ):
        from sglang_tpu.kernels.xor1_bridge_all_gather import (
            xor1_bridge_all_gather,
        )

        cs_full = xor1_bridge_all_gather(
            cs_local, axis_name=tp_axis, tiled=True, xy_torus=True
        )
    else:
        cs_full = lax.all_gather(cs_local, axis_name=tp_axis, axis=0, tiled=True)
    c64, s64 = cs_full[:, :64], cs_full[:, 64:]
    return (
        jnp.concatenate([c64, c64], axis=-1),
        jnp.concatenate([s64, s64], axis=-1),
    )


def pallas_ulysses_xor_a2a_gate_wo_1pass(
    q_3d: jax.Array,
    gate_2d: jax.Array,
    wo_fp8: jax.Array,
    wo_scale_2d: jax.Array,
    *,
    bm: int | None = None,
    out_bm: int | None = None,
    sub_n: int | None = None,
    tp_axis: str = "model",
    act_scale: float | None = None,
    collective_id: int = 305,
    vmem_limit_mb: int | None = None,
    interpret: bool | object = False,
) -> jax.Array:
    """Single-pass (`16 <= c_k <= 640, % 8 == 0`) fused XOR P2P A2A + sigmoid gate + Wo FP8 matmul."""
    from .kernel_a3 import STATIC_A3_ACT_SCALE, _init_xor_smem_tables

    if act_scale is None:
        act_scale = STATIC_A3_ACT_SCALE

    if q_3d.ndim != 3:
        raise ValueError(f"Expected 3D q_3d (tp_deg, c_k, q_local), got {q_3d.shape}")
    tp_deg, c_k, q_local = map(int, q_3d.shape)
    g_ck, k_dim = map(int, gate_2d.shape)
    w_k, n_dim = map(int, wo_fp8.shape)
    if (
        tp_deg not in (8, 16)
        or c_k < 16
        or c_k > 640
        or c_k % 8 != 0
        or q_local < 128
        or q_local % 128 != 0
        or q_local > 1024
        or k_dim != tp_deg * q_local
        or w_k != k_dim
        or n_dim < 512
        or n_dim % 512 != 0
        or n_dim > 8192
        or g_ck != c_k
        or tuple(map(int, wo_scale_2d.shape)) != (1, n_dim)
    ):
        raise ValueError(
            "Expected TP in (8, 16), 16 <= c_k <= 640 (% 8 == 0) Muse Ulysses shapes; got "
            f"q_3d={q_3d.shape}, gate_2d={gate_2d.shape}, wo_fp8={wo_fp8.shape}, wo_scale_2d={wo_scale_2d.shape}"
        )

    use_pair = tp_deg == 16 and q_local == 512
    use_tp8_ks1k = tp_deg == 8 and q_local == 1024 and c_k <= 480
    k_sub = 1024 if (use_pair or use_tp8_ks1k) else (512 if q_local > 512 else q_local)
    n_k_sub = 1 if (use_pair or use_tp8_ks1k) else (q_local // k_sub)
    bn = n_dim
    eff_bm = (
        (c_k // 2 if (c_k > 480 or (use_tp8_ks1k and c_k >= 352 and c_k % 16 == 0)) else c_k)
        if bm is None
        else bm
    )
    eff_out_bm = eff_bm if out_bm is None else out_bm
    if c_k % eff_bm != 0 or c_k % eff_out_bm != 0:
        raise ValueError(f"Expected c_k={c_k} divisible by bm={eff_bm} and out_bm={eff_out_bm}")
    n_out_chunks = c_k // eff_out_bm
    if sub_n is not None and bn >= sub_n and bn % sub_n == 0:
        eff_sub_n = sub_n
    elif use_pair and c_k >= 224 and bn >= 4096 and bn % 4096 == 0:
        eff_sub_n = 4096
    elif (use_pair or c_k >= 128) and bn >= 2048 and bn % 2048 == 0:
        eff_sub_n = 2048
    elif bn >= 1024 and bn % 1024 == 0:
        eff_sub_n = 1024
    else:
        eff_sub_n = 512
    eff_vmem_mb = (48 if c_k <= 64 else 62) if vmem_limit_mb is None else vmem_limit_mb
    fp8_max = 448.0
    n_k_steps = 8 if use_pair else tp_deg

    def _kern(
        src_hbm,
        g_hbm,
        w_hbm,
        w_sc_ref,
        out_hbm,
        recv_vmem,
        acc_vmem,
        w_buf,
        g_buf,
        out_buf,
        rsems,
        ssems,
        w_sems,
        g_sems,
        out_sems,
        peer_smem,
        ridx_smem,
        k0_smem,
        slo_smem,
        shi_smem,
    ):
        me = lax.axis_index(tp_axis).astype(jnp.int32)
        _init_xor_smem_tables(
            tp_deg,
            q_local,
            use_pair,
            n_k_steps,
            me,
            peer_smem,
            ridx_smem,
            k0_smem,
            slo_smem,
            shi_smem,
        )

        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, tp_deg):
            pl.semaphore_signal(
                barrier, device_id={tp_axis: lax.bitwise_xor(me, jnp.int32(off))}
            )
        k0_init = pl.multiple_of(k0_smem[0], k_sub)
        pltpu.make_async_copy(
            w_hbm.at[pl.ds(k0_init, k_sub), :], w_buf.at[0, :, :], w_sems.at[0]
        ).start()
        pltpu.make_async_copy(
            g_hbm.at[:, pl.ds(k0_init, k_sub)], g_buf.at[0, :, :], g_sems.at[0]
        ).start()
        pl.semaphore_wait(barrier, tp_deg - 1)

        pltpu.make_async_copy(
            src_hbm.at[pl.ds(me, 1), :, :], recv_vmem.at[pl.ds(0, 1), :, :], rsems.at[0]
        ).start()
        for slot in range(1, tp_deg):
            peer = peer_smem[slot]
            r_idx = ridx_smem[slot]
            pltpu.make_async_remote_copy(
                src_ref=src_hbm.at[pl.ds(peer, 1), :, :],
                dst_ref=recv_vmem.at[pl.ds(r_idx, 1), :, :],
                send_sem=ssems.at[0],
                recv_sem=rsems.at[r_idx],
                device_id={tp_axis: peer},
            ).start()

        z_tile = jnp.zeros((eff_bm, eff_sub_n), dtype=jnp.float32)
        act_sc_f32 = jnp.float32(act_scale)
        for m0 in range(0, c_k, eff_bm):
            for c0 in range(0, bn, eff_sub_n):
                acc_vmem[m0 : m0 + eff_bm, c0 : c0 + eff_sub_n] = z_tile

        def _k_body(slot, _):
            if use_pair:
                cur = slot & jnp.int32(1)
                nxt = (slot + jnp.int32(1)) & jnp.int32(1)
                s_lo = slo_smem[slot]
                s_hi = shi_smem[slot]

                @pl.when(slot + 1 < n_k_steps)
                def _prefetch_nxt():
                    nk0 = pl.multiple_of(k0_smem[slot + 1], k_sub)
                    pltpu.make_async_copy(
                        w_hbm.at[pl.ds(nk0, k_sub), :], w_buf.at[nxt, :, :], w_sems.at[nxt]
                    ).start()
                    pltpu.make_async_copy(
                        g_hbm.at[:, pl.ds(nk0, k_sub)], g_buf.at[nxt, :, :], g_sems.at[nxt]
                    ).start()

                pltpu.make_async_copy(
                    recv_vmem.at[pl.ds(0, 1), :, :],
                    recv_vmem.at[pl.ds(0, 1), :, :],
                    rsems.at[s_lo],
                ).wait()
                pltpu.make_async_copy(
                    recv_vmem.at[pl.ds(0, 1), :, :],
                    recv_vmem.at[pl.ds(0, 1), :, :],
                    rsems.at[s_hi],
                ).wait()
                pltpu.make_async_copy(
                    g_buf.at[cur, :, :], g_hbm.at[:, pl.ds(0, k_sub)], g_sems.at[cur]
                ).wait()
                pltpu.make_async_copy(
                    w_buf.at[cur, :, :], w_hbm.at[pl.ds(0, k_sub), :], w_sems.at[cur]
                ).wait()
                for m0 in range(0, c_k, eff_bm):
                    m1 = m0 + eff_bm
                    g_sig = jax.nn.sigmoid(g_buf[cur, m0:m1, :].astype(jnp.float32)).astype(
                        jnp.bfloat16
                    )
                    r_lo = recv_vmem[s_lo, m0:m1, :].astype(jnp.bfloat16)
                    q_lo = jnp.clip(
                        (g_sig[:, :512] * r_lo).astype(jnp.float32), -fp8_max, fp8_max
                    ).astype(jnp.float8_e4m3fn)
                    r_hi = recv_vmem[s_hi, m0:m1, :].astype(jnp.bfloat16)
                    q_hi = jnp.clip(
                        (g_sig[:, 512:] * r_hi).astype(jnp.float32), -fp8_max, fp8_max
                    ).astype(jnp.float8_e4m3fn)
                    q_fp8 = jnp.concatenate([q_lo, q_hi], axis=1)
                    for c0 in range(0, bn, eff_sub_n):
                        c1 = c0 + eff_sub_n
                        acc_vmem[m0:m1, c0:c1] = acc_vmem[m0:m1, c0:c1] + jnp.dot(
                            q_fp8, w_buf[cur, :, c0:c1], preferred_element_type=jnp.float32
                        )
            else:
                cur_k0 = pl.multiple_of(k0_smem[slot], k_sub)
                if n_k_sub == 2:
                    pltpu.make_async_copy(
                        recv_vmem.at[pl.ds(0, 1), :, :],
                        recv_vmem.at[pl.ds(0, 1), :, :],
                        rsems.at[slot],
                    ).wait()
                for sub in range(n_k_sub):
                    cur = sub if n_k_sub == 2 else (slot & jnp.int32(1))
                    nxt = (
                        ((sub + 1) % 2)
                        if n_k_sub == 2
                        else ((slot + jnp.int32(1)) & jnp.int32(1))
                    )
                    if n_k_sub == 2 and sub == 0:
                        nk0 = pl.multiple_of(cur_k0 + k_sub, k_sub)
                        pltpu.make_async_copy(
                            w_hbm.at[pl.ds(nk0, k_sub), :], w_buf.at[nxt, :, :], w_sems.at[nxt]
                        ).start()
                        pltpu.make_async_copy(
                            g_hbm.at[:, pl.ds(nk0, k_sub)], g_buf.at[nxt, :, :], g_sems.at[nxt]
                        ).start()
                    else:

                        @pl.when(slot + 1 < tp_deg)
                        def _prefetch_nxt():
                            nk0 = pl.multiple_of(k0_smem[slot + 1], k_sub)
                            pltpu.make_async_copy(
                                w_hbm.at[pl.ds(nk0, k_sub), :], w_buf.at[nxt, :, :], w_sems.at[nxt]
                            ).start()
                            pltpu.make_async_copy(
                                g_hbm.at[:, pl.ds(nk0, k_sub)], g_buf.at[nxt, :, :], g_sems.at[nxt]
                            ).start()

                    if n_k_sub == 1:
                        pltpu.make_async_copy(
                            recv_vmem.at[pl.ds(0, 1), :, :],
                            recv_vmem.at[pl.ds(0, 1), :, :],
                            rsems.at[slot],
                        ).wait()
                    pltpu.make_async_copy(
                        g_buf.at[cur, :, :], g_hbm.at[:, pl.ds(0, k_sub)], g_sems.at[cur]
                    ).wait()
                    pltpu.make_async_copy(
                        w_buf.at[cur, :, :], w_hbm.at[pl.ds(0, k_sub), :], w_sems.at[cur]
                    ).wait()
                    r_c0, r_c1 = sub * k_sub, (sub + 1) * k_sub
                    for m0 in range(0, c_k, eff_bm):
                        m1 = m0 + eff_bm
                        g_sig = jax.nn.sigmoid(g_buf[cur, m0:m1, :].astype(jnp.float32)).astype(
                            jnp.bfloat16
                        )
                        prod = (
                            g_sig * recv_vmem[slot, m0:m1, r_c0:r_c1].astype(jnp.bfloat16)
                        ).astype(jnp.float32)
                        q_fp8 = jnp.clip(prod, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
                        for c0 in range(0, bn, eff_sub_n):
                            c1 = c0 + eff_sub_n
                            acc_vmem[m0:m1, c0:c1] = acc_vmem[m0:m1, c0:c1] + jnp.dot(
                                q_fp8, w_buf[cur, :, c0:c1], preferred_element_type=jnp.float32
                            )
            return None

        lax.fori_loop(0, n_k_steps, _k_body, None)
        if n_out_chunks == 1:
            for c0 in range(0, bn, eff_sub_n):
                c1 = c0 + eff_sub_n
                sc_tile = w_sc_ref[:, c0:c1] * act_sc_f32
                out_buf[:, c0:c1] = (acc_vmem[:, c0:c1] * sc_tile).astype(jnp.bfloat16)
            pltpu.make_async_copy(out_buf, out_hbm, out_sems).start()
        else:
            for idx, m0 in enumerate(range(0, c_k, eff_out_bm)):
                ob_s = idx % 2
                if idx >= 2:
                    pltpu.make_async_copy(
                        out_buf.at[ob_s, :, :],
                        out_hbm.at[pl.ds(0, eff_out_bm), :],
                        out_sems.at[ob_s],
                    ).wait()
                for c0 in range(0, bn, eff_sub_n):
                    c1 = c0 + eff_sub_n
                    sc_tile = w_sc_ref[:, c0:c1] * act_sc_f32
                    out_buf[ob_s, :, c0:c1] = (
                        acc_vmem[m0 : m0 + eff_out_bm, c0:c1] * sc_tile
                    ).astype(jnp.bfloat16)
                pltpu.make_async_copy(
                    out_buf.at[ob_s, :, :],
                    out_hbm.at[pl.ds(m0, eff_out_bm), :],
                    out_sems.at[ob_s],
                ).start()
        s_wait = pltpu.make_async_copy(
            src_hbm.at[pl.ds(0, 1), :, :],
            src_hbm.at[pl.ds(0, 1), :, :],
            ssems.at[0],
        )
        for _ in range(tp_deg - 1):
            s_wait.wait()
        if n_out_chunks == 1:
            pltpu.make_async_copy(out_buf, out_hbm, out_sems).wait()
        else:
            for tail_idx in range(max(0, n_out_chunks - 2), n_out_chunks):
                ob_s = tail_idx % 2
                pltpu.make_async_copy(
                    out_buf.at[ob_s, :, :],
                    out_hbm.at[pl.ds(0, eff_out_bm), :],
                    out_sems.at[ob_s],
                ).wait()

    any_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
    out_buf_shape = (eff_out_bm, bn) if n_out_chunks == 1 else (2, eff_out_bm, bn)
    out_sem_type = pltpu.SemaphoreType.DMA if n_out_chunks == 1 else pltpu.SemaphoreType.DMA((2,))
    call_kw = dict(
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=[any_spec, any_spec, any_spec, pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=any_spec,
            scratch_shapes=[
                pltpu.VMEM((tp_deg, c_k, q_local), jnp.float8_e4m3fn),
                pltpu.VMEM((c_k, bn), jnp.float32),
                pltpu.VMEM((2, k_sub, bn), jnp.float8_e4m3fn),
                pltpu.VMEM((2, c_k, k_sub), jnp.bfloat16),
                pltpu.VMEM(out_buf_shape, jnp.bfloat16),
                pltpu.SemaphoreType.DMA((tp_deg,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                out_sem_type,
                pltpu.SMEM((tp_deg,), jnp.int32),
                pltpu.SMEM((tp_deg,), jnp.int32),
                pltpu.SMEM((n_k_steps,), jnp.int32),
                pltpu.SMEM((n_k_steps,), jnp.int32),
                pltpu.SMEM((n_k_steps,), jnp.int32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((c_k, n_dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=collective_id,
            vmem_limit_bytes=eff_vmem_mb * (1 << 20),
            disable_bounds_checks=True,
        ),
        name=f"pallas_ulysses_xor_a2a_gate_wo_ck{c_k}_bn{bn}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    return pl.pallas_call(_kern, **call_kw)(
        q_3d, gate_2d, wo_fp8, wo_scale_2d
    )


def pallas_ulysses_xor_a2a_gate_wo_ck64(
    q_3d: jax.Array,
    gate_2d: jax.Array,
    wo_fp8: jax.Array,
    wo_scale_2d: jax.Array,
    *,
    tp_axis: str = "model",
    act_scale: float | None = None,
    collective_id: int = 305,
    vmem_limit_mb: int = 48,
    interpret: bool | object = False,
) -> jax.Array:
    """Native `c_k=64` fused hop-ordered XOR P2P A2A + sigmoid gate + Wo FP8 matmul."""
    if q_3d.ndim != 3 or int(q_3d.shape[1]) != 64:
        raise ValueError(f"Expected 3D q_3d (tp_deg, 64, q_local), got {q_3d.shape}")
    return pallas_ulysses_xor_a2a_gate_wo_1pass(
        q_3d,
        gate_2d,
        wo_fp8,
        wo_scale_2d,
        bm=64,
        out_bm=64,
        tp_axis=tp_axis,
        act_scale=act_scale,
        collective_id=collective_id,
        vmem_limit_mb=vmem_limit_mb,
        interpret=interpret,
    )


def pallas_ulysses_xor_a2a_gate_wo_large(
    q_3d: jax.Array,
    gate_2d: jax.Array,
    wo_fp8: jax.Array,
    wo_scale_2d: jax.Array,
    *,
    m_chunk: int = 512,
    sub_n_override: int | None = None,
    tp_axis: str = "model",
    act_scale: float | None = None,
    collective_id: int = 306,
    vmem_limit_mb: int = 63,
    interpret: bool | object = False,
) -> jax.Array:
    """Multi-pass (`c_k >= 2 * m_chunk`, `% m_chunk == 0`) fused XOR A2A + gate + Wo matmul."""
    from .kernel_a3 import STATIC_A3_ACT_SCALE, _init_xor_smem_tables

    if act_scale is None:
        act_scale = STATIC_A3_ACT_SCALE

    if q_3d.ndim != 3:
        raise ValueError(f"Expected 3D q_3d (tp_deg, c_k, q_local), got {q_3d.shape}")
    tp_deg, c_k, q_local = map(int, q_3d.shape)
    g_ck, k_dim = map(int, gate_2d.shape)
    w_k, n_dim = map(int, wo_fp8.shape)
    use_tp8_ks1024 = tp_deg == 8 and q_local == 1024
    use_tp16_pair_ks1024 = tp_deg == 16 and q_local == 512
    if (
        not (use_tp8_ks1024 or use_tp16_pair_ks1024)
        or m_chunk < 256
        or m_chunk > 512
        or m_chunk % 8 != 0
        or c_k < 2 * m_chunk
        or c_k % m_chunk != 0
        or k_dim != tp_deg * q_local
        or w_k != k_dim
        or n_dim < 512
        or n_dim % 512 != 0
        or n_dim > 8192
        or g_ck != c_k
        or tuple(map(int, wo_scale_2d.shape)) != (1, n_dim)
    ):
        raise ValueError(
            f"Expected TP in (8, 16) Muse Ulysses c_k >= {2 * m_chunk} (% {m_chunk} == 0) shapes; got "
            f"q_3d={q_3d.shape}, gate_2d={gate_2d.shape}, wo_fp8={wo_fp8.shape}, wo_scale_2d={wo_scale_2d.shape}"
        )

    m_passes = c_k // m_chunk
    n_recv_slots = 2
    k_sub = 1024
    bn = n_dim
    if m_chunk == 512:
        use_large_tile = c_k >= 32768
        bm = 512 if use_large_tile else 128
        out_bm = 512 if use_large_tile else 256
    else:
        use_large_tile = False
        bm = m_chunk
        out_bm = m_chunk
    if sub_n_override is not None and bn >= sub_n_override and bn % sub_n_override == 0:
        sub_n = sub_n_override
    elif use_large_tile and bn >= 4096 and bn % 4096 == 0:
        sub_n = 4096
    elif use_large_tile and bn >= 2048 and bn % 2048 == 0:
        sub_n = 2048
    elif bn >= 1024 and bn % 1024 == 0:
        sub_n = 1024
    else:
        sub_n = 512
    n_out_chunks = m_chunk // out_bm
    fp8_max = 448.0
    n_k_steps = 8

    def _kern(
        src_hbm,
        g_hbm,
        w_hbm,
        w_sc_ref,
        out_hbm,
        recv_vmem,
        acc_vmem,
        w_buf,
        g_buf,
        out_buf,
        rsems,
        ssems,
        w_sems,
        g_sems,
        out_sems,
        ack_sems,
        peer_smem,
        ridx_smem,
        k0_smem,
        slo_smem,
        shi_smem,
    ):
        me = lax.axis_index(tp_axis).astype(jnp.int32)
        _init_xor_smem_tables(
            tp_deg,
            q_local,
            use_tp16_pair_ks1024,
            n_k_steps,
            me,
            peer_smem,
            ridx_smem,
            k0_smem,
            slo_smem,
            shi_smem,
        )

        def _start_pass_a2a(m_p):
            rbuf = m_p & jnp.int32(1)
            m_off = pl.multiple_of(m_p * m_chunk, m_chunk)
            sem_base = rbuf * tp_deg
            pltpu.make_async_copy(
                src_hbm.at[pl.ds(me, 1), pl.ds(m_off, m_chunk), :],
                recv_vmem.at[rbuf, pl.ds(0, 1), :, :],
                rsems.at[sem_base],
            ).start()
            for slot in range(1, tp_deg):
                peer = peer_smem[slot]
                r_idx = ridx_smem[slot]
                pltpu.make_async_remote_copy(
                    src_ref=src_hbm.at[pl.ds(peer, 1), pl.ds(m_off, m_chunk), :],
                    dst_ref=recv_vmem.at[rbuf, pl.ds(r_idx, 1), :, :],
                    send_sem=ssems.at[rbuf],
                    recv_sem=rsems.at[sem_base + r_idx],
                    device_id={tp_axis: peer},
                ).start()

        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, tp_deg):
            pl.semaphore_signal(
                barrier, device_id={tp_axis: lax.bitwise_xor(me, jnp.int32(off))}
            )
        k0_init = pl.multiple_of(k0_smem[0], k_sub)
        pltpu.make_async_copy(
            w_hbm.at[pl.ds(k0_init, k_sub), :],
            w_buf.at[0, :, :],
            w_sems.at[0],
        ).start()
        pltpu.make_async_copy(
            g_hbm.at[pl.ds(0, m_chunk), pl.ds(k0_init, k_sub)],
            g_buf.at[0, :, :],
            g_sems.at[0],
        ).start()
        pl.semaphore_wait(barrier, tp_deg - 1)

        if use_tp16_pair_ks1024:
            _start_pass_a2a(jnp.int32(0))
        else:
            for init_p in range(n_recv_slots):
                _start_pass_a2a(jnp.int32(init_p))

        z_tile = jnp.zeros((bm, sub_n), dtype=jnp.float32)
        act_sc_f32 = jnp.float32(act_scale)

        def _pass_body(m_p, _):
            m_off = pl.multiple_of(m_p * m_chunk, m_chunk)
            rbuf = m_p & jnp.int32(1)
            sem_base = rbuf * tp_deg

            for m0 in range(0, m_chunk, bm):
                for c0 in range(0, bn, sub_n):
                    acc_vmem[m0 : m0 + bm, c0 : c0 + sub_n] = z_tile

            def _k_body(step_idx, _):
                cur = step_idx & jnp.int32(1)
                nxt = (step_idx + jnp.int32(1)) & jnp.int32(1)
                s_lo = slo_smem[step_idx]
                s_hi = shi_smem[step_idx]

                @pl.when(step_idx + 1 < n_k_steps)
                def _pf_nxt():
                    nk0 = pl.multiple_of(k0_smem[step_idx + 1], k_sub)
                    pltpu.make_async_copy(
                        w_hbm.at[pl.ds(nk0, k_sub), :],
                        w_buf.at[nxt, :, :],
                        w_sems.at[nxt],
                    ).start()
                    pltpu.make_async_copy(
                        g_hbm.at[pl.ds(m_off, m_chunk), pl.ds(nk0, k_sub)],
                        g_buf.at[nxt, :, :],
                        g_sems.at[nxt],
                    ).start()

                if use_tp16_pair_ks1024:
                    pltpu.make_async_copy(
                        recv_vmem.at[0, pl.ds(0, 1), :, :],
                        recv_vmem.at[0, pl.ds(0, 1), :, :],
                        rsems.at[sem_base + s_lo],
                    ).wait()
                    pltpu.make_async_copy(
                        recv_vmem.at[0, pl.ds(0, 1), :, :],
                        recv_vmem.at[0, pl.ds(0, 1), :, :],
                        rsems.at[sem_base + s_hi],
                    ).wait()

                    @pl.when((m_p == 0) & (step_idx == 2))
                    def _start_p1_staged():
                        _start_pass_a2a(jnp.int32(1))
                else:
                    pltpu.make_async_copy(
                        recv_vmem.at[0, pl.ds(0, 1), :, :],
                        recv_vmem.at[0, pl.ds(0, 1), :, :],
                        rsems.at[sem_base + s_lo],
                    ).wait()

                pltpu.make_async_copy(
                    g_buf.at[cur, :, :],
                    g_hbm.at[pl.ds(0, m_chunk), pl.ds(0, k_sub)],
                    g_sems.at[cur],
                ).wait()
                pltpu.make_async_copy(
                    w_buf.at[cur, :, :],
                    w_hbm.at[pl.ds(0, k_sub), :],
                    w_sems.at[cur],
                ).wait()

                for m0 in range(0, m_chunk, bm):
                    m1 = m0 + bm
                    g_sig = jax.nn.sigmoid(
                        g_buf[cur, m0:m1, :].astype(jnp.float32)
                    ).astype(jnp.bfloat16)
                    if use_tp16_pair_ks1024:
                        r_lo = recv_vmem[rbuf, s_lo, m0:m1, :].astype(jnp.bfloat16)
                        q_lo = jnp.clip(
                            (g_sig[:, :512] * r_lo).astype(jnp.float32),
                            -fp8_max,
                            fp8_max,
                        ).astype(jnp.float8_e4m3fn)
                        r_hi = recv_vmem[rbuf, s_hi, m0:m1, :].astype(jnp.bfloat16)
                        q_hi = jnp.clip(
                            (g_sig[:, 512:] * r_hi).astype(jnp.float32),
                            -fp8_max,
                            fp8_max,
                        ).astype(jnp.float8_e4m3fn)
                        q_fp8 = jnp.concatenate([q_lo, q_hi], axis=1)
                    else:
                        prod = (
                            g_sig * recv_vmem[rbuf, s_lo, m0:m1, :].astype(jnp.bfloat16)
                        ).astype(jnp.float32)
                        q_fp8 = jnp.clip(prod, -fp8_max, fp8_max).astype(
                            jnp.float8_e4m3fn
                        )
                    for c0 in range(0, bn, sub_n):
                        c1 = c0 + sub_n
                        acc_vmem[m0:m1, c0:c1] = acc_vmem[m0:m1, c0:c1] + jnp.dot(
                            q_fp8,
                            w_buf[cur, :, c0:c1],
                            preferred_element_type=jnp.float32,
                        )
                return None

            lax.fori_loop(0, n_k_steps, _k_body, None)

            if m_passes > 2:

                @pl.when(m_p + 2 < m_passes)
                def _sig_ack():
                    for d in range(1, tp_deg):
                        pl.semaphore_signal(
                            ack_sems.at[rbuf],
                            device_id={tp_axis: lax.bitwise_xor(me, jnp.int32(d))},
                        )

            @pl.when(m_p + 1 < m_passes)
            def _pf_next_pass():
                k0_p = pl.multiple_of(k0_smem[0], k_sub)
                m_nxt = pl.multiple_of((m_p + 1) * m_chunk, m_chunk)
                pltpu.make_async_copy(
                    w_hbm.at[pl.ds(k0_p, k_sub), :],
                    w_buf.at[0, :, :],
                    w_sems.at[0],
                ).start()
                pltpu.make_async_copy(
                    g_hbm.at[pl.ds(m_nxt, m_chunk), pl.ds(k0_p, k_sub)],
                    g_buf.at[0, :, :],
                    g_sems.at[0],
                ).start()

            if n_out_chunks == 1:
                ob_s = m_p & jnp.int32(1)

                @pl.when(m_p >= 2)
                def _wait_prev_single_out():
                    pltpu.make_async_copy(
                        out_buf.at[ob_s, :, :],
                        out_hbm.at[pl.ds(0, out_bm), :],
                        out_sems.at[ob_s],
                    ).wait()

                for c0 in range(0, bn, sub_n):
                    c1 = c0 + sub_n
                    sc_tile = w_sc_ref[:, c0:c1] * act_sc_f32
                    out_buf[ob_s, :, c0:c1] = (
                        acc_vmem[:, c0:c1] * sc_tile
                    ).astype(jnp.bfloat16)
                pltpu.make_async_copy(
                    out_buf.at[ob_s, :, :],
                    out_hbm.at[pl.ds(m_off, out_bm), :],
                    out_sems.at[ob_s],
                ).start()
            else:
                for idx, m0 in enumerate(range(0, m_chunk, out_bm)):
                    ob_s = idx % 2
                    if idx >= 2:
                        pltpu.make_async_copy(
                            out_buf.at[ob_s, :, :],
                            out_hbm.at[pl.ds(0, out_bm), :],
                            out_sems.at[ob_s],
                        ).wait()
                    for c0 in range(0, bn, sub_n):
                        c1 = c0 + sub_n
                        sc_tile = w_sc_ref[:, c0:c1] * act_sc_f32
                        out_buf[ob_s, :, c0:c1] = (
                            acc_vmem[m0 : m0 + out_bm, c0:c1] * sc_tile
                        ).astype(jnp.bfloat16)
                    pltpu.make_async_copy(
                        out_buf.at[ob_s, :, :],
                        out_hbm.at[pl.ds(m_off + m0, out_bm), :],
                        out_sems.at[ob_s],
                    ).start()

            s_wait_tmpl = pltpu.make_async_copy(
                src_hbm.at[pl.ds(0, 1), pl.ds(0, m_chunk), :],
                src_hbm.at[pl.ds(0, 1), pl.ds(0, m_chunk), :],
                ssems.at[rbuf],
            )
            for _ in range(tp_deg - 1):
                s_wait_tmpl.wait()

            if m_passes > 2:

                @pl.when(m_p + 2 < m_passes)
                def _next_a2a():
                    pl.semaphore_wait(ack_sems.at[rbuf], tp_deg - 1)
                    _start_pass_a2a(m_p + 2)

            if n_out_chunks > 1:
                for tail_idx in range(max(0, n_out_chunks - 2), n_out_chunks):
                    ob_s = tail_idx % 2
                    pltpu.make_async_copy(
                        out_buf.at[ob_s, :, :],
                        out_hbm.at[pl.ds(0, out_bm), :],
                        out_sems.at[ob_s],
                    ).wait()
            return None

        lax.fori_loop(0, m_passes, _pass_body, None)
        if n_out_chunks == 1:
            for ob_s in range(min(2, m_passes)):
                pltpu.make_async_copy(
                    out_buf.at[ob_s, :, :],
                    out_hbm.at[pl.ds(0, out_bm), :],
                    out_sems.at[ob_s],
                ).wait()

    any_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
    call_kw = dict(
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=[
                any_spec,
                any_spec,
                any_spec,
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=any_spec,
            scratch_shapes=[
                pltpu.VMEM((n_recv_slots, tp_deg, m_chunk, q_local), jnp.float8_e4m3fn),
                pltpu.VMEM((m_chunk, bn), jnp.float32),
                pltpu.VMEM((2, k_sub, bn), jnp.float8_e4m3fn),
                pltpu.VMEM((2, m_chunk, k_sub), jnp.bfloat16),
                pltpu.VMEM((2, out_bm, bn), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((n_recv_slots * tp_deg,)),
                pltpu.SemaphoreType.DMA((n_recv_slots,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.REGULAR((2,)),
                pltpu.SMEM((tp_deg,), jnp.int32),
                pltpu.SMEM((tp_deg,), jnp.int32),
                pltpu.SMEM((n_k_steps,), jnp.int32),
                pltpu.SMEM((n_k_steps,), jnp.int32),
                pltpu.SMEM((n_k_steps,), jnp.int32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((c_k, n_dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=collective_id,
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
            disable_bounds_checks=True,
        ),
        name=f"pallas_ulysses_xor_a2a_gate_wo_mc{m_chunk}_ck{c_k}_bn{bn}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    return pl.pallas_call(_kern, **call_kw)(
        q_3d, gate_2d, wo_fp8, wo_scale_2d
    )
