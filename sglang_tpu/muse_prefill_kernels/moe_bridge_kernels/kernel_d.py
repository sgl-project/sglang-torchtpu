# SPDX-License-Identifier: Apache-2.0
"""Kernel D: Fused Top-8 Combine + wunpool (FP8xBF16) + Post-FFN Norm + Gated Residual + Next Input Norm."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.envs import envs

from .kernel_b1 import LANE, vpu_tree_max_128, vpu_tree_sum_128


def prepare_d_static_inputs(
    wunpool_scale: jax.Array,
    post_ffn_norm_w: jax.Array,
    alpha_ffn: jax.Array,
    beta_ffn: jax.Array,
    next_input_norm_w: jax.Array,
) -> jax.Array:
    """Pack 1D vectors for Kernel D into an (8, 8192) VMEM-aligned fp32 tensor."""
    if wunpool_scale.ndim == 2 and wunpool_scale.shape[0] == 8:
        return wunpool_scale
    h_dim = wunpool_scale.shape[-1]
    ws_1d = wunpool_scale.reshape(1, h_dim).astype(jnp.float32)
    pfg_1d = post_ffn_norm_w.reshape(1, h_dim).astype(jnp.float32) + jnp.float32(1.0)
    a_1d = alpha_ffn.reshape(1, h_dim).astype(jnp.float32)
    b_1d = beta_ffn.reshape(1, h_dim).astype(jnp.float32)
    nig_1d = next_input_norm_w.reshape(1, h_dim).astype(jnp.float32) + jnp.float32(1.0)
    z_1d = jnp.zeros((1, h_dim), dtype=jnp.float32)
    return jnp.concatenate(
        [ws_1d, pfg_1d, a_1d, b_1d, nig_1d, z_1d, z_1d, z_1d], axis=0
    )


class _Tree2048Acc:
    """Accumulates [rows, LANE] squared norms in exact 2048-col VPU binary-tree order."""

    def __init__(self, rows: int, col_step: int) -> None:
        self.sq = jnp.zeros((rows, LANE), dtype=jnp.float32)
        self.n_per = max(1, 2048 // col_step)
        self.stack: list[jax.Array | None] = []
        self.idx = 0

    def add(self, x_sq: jax.Array) -> None:
        cur = x_sq if x_sq.shape[1] == LANE else vpu_tree_sum_128(x_sq)
        pos = self.idx
        lvl = 0
        while (pos >> lvl) & 1:
            prev = self.stack[lvl]
            assert prev is not None
            cur = prev + cur
            self.stack[lvl] = None
            lvl += 1
        if lvl == len(self.stack):
            self.stack.append(cur)
        else:
            self.stack[lvl] = cur
        self.idx += 1
        if self.idx == self.n_per:
            root = self.stack[-1]
            assert root is not None
            self.sq = self.sq + root
            self.stack.clear()
            self.idx = 0

    def finish(self) -> jax.Array:
        rem: jax.Array | None = None
        for v in self.stack:
            if v is not None:
                rem = v if rem is None else (v + rem)
        return self.sq if rem is None else (self.sq + rem)


def pallas_combine_unpool_residual_nextnorm_4slab(
    out_buf_3d: jax.Array,
    inv_perm_c: jax.Array,
    local_topk_weights: jax.Array,
    stream_shard_mid: jax.Array,
    wunpool_fp8: jax.Array,
    wunpool_scale: jax.Array,
    post_ffn_norm_w: jax.Array,
    alpha_ffn: jax.Array,
    beta_ffn: jax.Array,
    next_input_norm_w: jax.Array,
    *,
    tok_tile: int = 64,
    zero_spill: bool = False,
    sub_n_dot: int = 512,
    kmajor_buf: bool = False,
    loop_slabs: bool = False,
    unroll_dma: bool = True,
    p34_col_step: int = 512,
    t64_c_step: int = 8,
    t64_sub_n: int = 512,
    fp8_unpool: bool = False,
    fp8_unpool_qbs: int = 0,
    emit_fp8_attn_in: bool = False,
    emit_static_fp8_attn_in: bool = False,
    post_norm_eps: float = 1e-8,
    rms_eps: float = 1e-5,
    row_start: int = 0,
    num_rows: int | None = None,
    stream_out: jax.Array | None = None,
    out_row_start: int | None = None,
    out_total_rows: int | None = None,
    next_in_out: jax.Array | None = None,
    salu_overlap: bool = False,
    scrub_mxu_nan: bool = True,
    stream_bf16: bool = False,
    wunpool_layer_idx: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Design D1 (4-Slab Pipelined VMEM Cache): Single-kernel fused combine + unpool + norms.

    Eliminates Stage 3 Output All-Gather and fuses Kernel 5 directly into _tc_combine.
    Loads wunpool_fp8 [4096, 8192] (32 MiB) once at step == 0 in 4 pipelined 8 MiB slabs
    overlapped with step 0's top-8 slot gathers, and reuses from VMEM on all step > 0.

    When `emit_fp8_attn_in=True`, uses algebraic cancellation in Phase 3/4 to emit
    `next_attn_in_packed_fp8: fp8_e4m3fn[chunk_size, 8192 + 128]` with Hi+Lo E4M3 scale
    packed in columns `[8192:8320]`, halving the HBM write of `next_attn_in` (`16 MiB -> 8 MiB`
    at 8K TP8) and eliminating `sp_input_layernorm_algebraic_fp8` + `ag_s` in `Kernel A1`!
    When `emit_static_fp8_attn_in=True`, skips `amax_next_128` and emits static `* 32.0`
    `fp8_e4m3fn[chunk_size, 8192]` directly matching `Kernel A1` (`a1_v6_prenormed` / `a1_v8_sp_prenormed`).

    ``row_start`` / ``num_rows`` (tok_tile multiples): run only tokens
    [row_start, row_start + num_rows). When ``out_row_start`` / ``out_total_rows`` are
    given, outputs are sized ``(out_total_rows, ...)`` and this call writes rows
    [out_row_start, out_row_start + num_rows), writing in-place into ``stream_out``
    and ``next_in_out`` when provided without intermediate concatenation copies.

    Returns:
        new_stream_shard: fp32[chunk_size, 8192]
        next_attn_in: bf16[chunk_size, 8192] (or fp8_e4m3fn[chunk_size, 8320 / 8192])
    """
    chunk_size, topk = inv_perm_c.shape
    n2_cols, lanes = out_buf_3d.shape[1], out_buf_3d.shape[2]
    he_dim = n2_cols * lanes
    w_k, h_dim = wunpool_fp8.shape[-2], wunpool_fp8.shape[-1]
    use_wu_stack = wunpool_fp8.ndim == 3
    if wunpool_fp8.ndim not in (2, 3) or (
        use_wu_stack != (wunpool_layer_idx is not None)
    ):
        raise ValueError(
            f"wunpool_fp8 shape {wunpool_fp8.shape} incompatible with wunpool_layer_idx={wunpool_layer_idx}"
        )
    wu_sp_args = (
        [jnp.asarray(wunpool_layer_idx, dtype=jnp.int32).reshape(1)]
        if use_wu_stack
        else []
    )
    assert he_dim == w_k == 4096 and h_dim == 8192
    stream_bf16_out = bool(stream_bf16)
    smid_in_dtype = jnp.dtype(stream_shard_mid.dtype)
    if smid_in_dtype not in (jnp.float32, jnp.bfloat16):
        raise ValueError(
            f"stream_shard_mid must be float32 or bfloat16, got {smid_in_dtype}"
        )
    if stream_bf16_out and smid_in_dtype != jnp.bfloat16:
        raise ValueError("stream_bf16=True requires stream_shard_mid.dtype == bfloat16")
    if not stream_bf16_out and smid_in_dtype != jnp.float32:
        raise ValueError("stream_bf16=False requires stream_shard_mid.dtype == float32")
    smid_is_bf16 = smid_in_dtype == jnp.bfloat16
    stream_out_dtype = jnp.bfloat16 if stream_bf16_out else jnp.float32
    if stream_out is not None and jnp.dtype(stream_out.dtype) != stream_out_dtype:
        raise ValueError(
            f"stream_out dtype {stream_out.dtype} must match {stream_out_dtype}"
        )
    in_buf_dtype = out_buf_3d.dtype
    in_buf_is_fp8 = jnp.dtype(in_buf_dtype) == jnp.float8_e4m3fn
    inv_abs_sfp8_py = 1.0
    if in_buf_is_fp8:
        from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
            resolve_static_fp8_rs_scale,
        )

        _abs_sfp8, _ = resolve_static_fp8_rs_scale(
            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS.get()
        )
        if _abs_sfp8 > 0.0:
            inv_abs_sfp8_py = 1.0 / float(_abs_sfp8)
    env_tok_tile = envs.SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE.get()
    d_t128_fast_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST", None)
    use_d_t128_fast = bool(d_t128_fast_env is not None and d_t128_fast_env.get())
    if env_tok_tile not in (0, 64) and tok_tile == 64:
        tok_tile = env_tok_tile
    elif (
        use_d_t128_fast
        and tok_tile == 64
        and row_start % 128 == 0
        and (num_rows is None or num_rows % 128 == 0)
        and chunk_size >= 128
        and chunk_size % 128 == 0
    ):
        tok_tile = 128
    tok_tile_eff = min(tok_tile, chunk_size)
    assert chunk_size % tok_tile_eff == 0
    env_fp8_qbs = envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL.get()
    eff_fp8_qbs = (
        fp8_unpool_qbs
        if fp8_unpool_qbs > 0
        else (env_fp8_qbs if env_fp8_qbs > 0 else (4096 if fp8_unpool else 0))
    )
    fp8_unpool = eff_fp8_qbs > 0
    use_blk_fp8_unpool = 0 < eff_fp8_qbs < he_dim
    num_fp8_kb = (he_dim // eff_fp8_qbs) if use_blk_fp8_unpool else 1
    use_salu_overlap = salu_overlap or envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP.get()
    num_rows = chunk_size - row_start if num_rows is None else num_rows
    d_opt_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_D_OPT", None)
    eff_d_opt = int(d_opt_env.get()) if d_opt_env is not None else 0
    d_fast_dma = (eff_d_opt & 1) != 0
    d_mxu_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE", None)
    d_mxu_ok = (
        bool(d_mxu_env is not None and d_mxu_env.get())
        and topk == 8
        and LANE == 16 * topk
        and chunk_size % 16 == 0
        and num_rows % 16 == 0
    )
    allow_bf16_w6_fast = bool(
        not stream_bf16_out
        and d_fast_dma
        and (not scrub_mxu_nan or d_mxu_ok)
    )
    allow_4slab_bf16_next = bool(
        not emit_fp8_attn_in
        and not use_blk_fp8_unpool
        and fp8_unpool
        and (in_buf_is_fp8 or allow_bf16_w6_fast)
    )
    use_zero_spill = (
        zero_spill
        or envs.SGLANG_TPU_MUSE_KERNEL_D_ZERO_SPILL.get()
        or (
            tok_tile_eff > 64
            and not (
                tok_tile_eff == 128
                and (emit_static_fp8_attn_in or allow_4slab_bf16_next)
                and fp8_unpool
                and (in_buf_is_fp8 or allow_bf16_w6_fast)
                and num_rows >= 128
            )
        )
        or (tok_tile_eff >= 32 and chunk_size <= 32)
    ) and not (emit_fp8_attn_in or use_blk_fp8_unpool)
    if not use_zero_spill:
        # _d_4slab_kernel with t128+fp8q512+c16h+bf16 next_in exceeds 63 MiB (63.51M>63.00M),
        # while emit_static_fp8_attn_in=True or fp8q4096 bf16 next_in (num_rows >= 128) fits cleanly at t128.
        if chunk_size <= 32 and chunk_size % 16 == 0:
            tok_tile_eff = min(tok_tile_eff, 16)
        elif not emit_static_fp8_attn_in and not (
            allow_4slab_bf16_next and num_rows >= 128
        ):
            tok_tile_eff = min(tok_tile_eff, 64)

    assert row_start % tok_tile_eff == 0 and num_rows % tok_tile_eff == 0, (
        row_start,
        num_rows,
    )
    eff_out_row_start = row_start if out_row_start is None else out_row_start
    eff_out_total_rows = chunk_size if out_total_rows is None else out_total_rows
    eff_next_out_rows = num_rows if out_total_rows is None else out_total_rows
    assert eff_out_row_start % tok_tile_eff == 0, (eff_out_row_start, tok_tile_eff)
    assert eff_out_row_start + num_rows <= eff_out_total_rows, (
        eff_out_row_start,
        num_rows,
        eff_out_total_rows,
    )
    assert eff_out_total_rows % tok_tile_eff == 0, (eff_out_total_rows, tok_tile_eff)
    partial_rows = (
        num_rows != chunk_size
        or stream_out is not None
        or next_in_out is not None
    )
    tile_off = row_start // tok_tile_eff
    out_tile_off = eff_out_row_start // tok_tile_eff
    # Token-indexed blocks of grid step i are tile i + tile_off (the default map traces unchanged).
    tok_map = (
        (lambda i, *_: (i, 0)) if tile_off == 0 else (lambda i, *_: (i + tile_off, 0))
    )
    out_tok_map = (
        (lambda i, *_: (i, 0))
        if out_tile_off == 0
        else (lambda i, *_: (i + out_tile_off, 0))
    )

    num_steps = num_rows // tok_tile_eff
    if (
        t64_sub_n == 512
        and not use_zero_spill
        and not loop_slabs
        and tok_tile_eff == 128
        and use_blk_fp8_unpool
        and emit_static_fp8_attn_in
        and use_salu_overlap
        and d_fast_dma
    ):
        t64_sub_n = 256
    d_fuse_p34 = (
        ((eff_d_opt & 2) != 0) and not emit_fp8_attn_in and tok_tile_eff <= 64
    )
    eff_mxu_combine = (
        d_mxu_ok
        and tok_tile_eff % 16 == 0
        and not (use_zero_spill and kmajor_buf)
    )
    fuse_mxu_blk512_q16 = bool(
        eff_mxu_combine
        and use_blk_fp8_unpool
        and eff_fp8_qbs == 512
        and tok_tile_eff % 32 == 0
        and n2_cols == 32
    )
    use_wpack = bool(
        eff_mxu_combine and not fuse_mxu_blk512_q16 and tok_tile_eff >= 128
    )
    if not use_wpack and inv_abs_sfp8_py != 1.0:
        local_topk_weights = (
            local_topk_weights.astype(jnp.float32) * jnp.float32(inv_abs_sfp8_py)
        ).astype(local_topk_weights.dtype)
    if use_wpack:
        # Pack 16 tokens x 8 weights into (chunk_size // 16, 128) f32 to fold
        # static-FP8 scaling and eye16 expansion inside VMEM, eliminating external
        # XLA mul+reshape+copy ops and cutting w_pad HBM bandwidth 8x.
        w_pad = local_topk_weights.astype(jnp.float32).reshape(
            chunk_size // 16, LANE
        )
    elif eff_mxu_combine:
        eye16 = jnp.eye(16, dtype=jnp.bfloat16)[None, :, :, None]
        w_pad = (
            local_topk_weights.astype(jnp.bfloat16).reshape(
                chunk_size // 16, 16, 1, topk
            )
            * eye16
        ).reshape(chunk_size, LANE)
    else:
        w_pad = jnp.pad(
            local_topk_weights.astype(jnp.bfloat16), ((0, 0), (0, LANE - topk))
        )
    vecs_8x8192 = prepare_d_static_inputs(
        wunpool_scale, post_ffn_norm_w, alpha_ffn, beta_ffn, next_input_norm_w
    )

    use_d_w6_fast = bool(
        tok_tile_eff == 128
        and d_fast_dma
        and not use_zero_spill
        and not d_fuse_p34
        and not use_blk_fp8_unpool
        and not emit_fp8_attn_in
        and h_dim % 2048 == 0
    )
    num_slabs = 1 if use_d_w6_fast else (h_dim // 2048)
    slab_w = h_dim // num_slabs
    use_smid_async = use_d_w6_fast
    use_out_async = use_d_w6_fast
    use_next_async = use_d_w6_fast
    next_tile_off = out_tile_off if (out_total_rows is not None or next_in_out is not None) else 0
    fuse_mxu_p1_q4k = bool(
        use_d_w6_fast
        and eff_mxu_combine
        and fp8_unpool
        and n2_cols == 32
    )
    use_u32_p1_relayout = bool(fuse_mxu_p1_q4k and in_buf_is_fp8)
    p_step_top = 256 if d_fast_dma else slab_w
    p34_r_blk_top = (
        64
        if (
            tok_tile_eff == 128
            and d_fast_dma
            and (use_blk_fp8_unpool or not emit_static_fp8_attn_in)
        )
        else tok_tile_eff
    )
    if use_d_w6_fast and h_dim % 1024 == 0:
        _p3_rb_top, _p3_step_top = 128, 256
    elif (
        tok_tile_eff == 128
        and d_fast_dma
        and not emit_fp8_attn_in
        and not use_blk_fp8_unpool
        and not emit_static_fp8_attn_in
    ):
        if chunk_size >= 2048 and h_dim % 1024 == 0:
            _p3_rb_top, _p3_step_top = 32, 1024
        elif h_dim % 512 == 0:
            _p3_rb_top, _p3_step_top = 128, 512
        else:
            _p3_rb_top, _p3_step_top = p34_r_blk_top, p_step_top
    else:
        _p3_rb_top, _p3_step_top = p34_r_blk_top, p_step_top
    if use_d_w6_fast and h_dim % 2048 == 0:
        p4_r_blk_top, _p4_step_override = 64, 2048
    else:
        p4_r_blk_top = 32 if (tok_tile_eff == 128 and d_fast_dma) else p34_r_blk_top
        _p4_step_override = None
    use_out_split_p3 = use_out_async and (tok_tile_eff > _p3_rb_top)
    out_n_sems = (tok_tile_eff // _p3_rb_top) if use_out_split_p3 else 1
    use_next_split_p4 = use_next_async and (tok_tile_eff > p4_r_blk_top)
    next_n_sems = (tok_tile_eff // p4_r_blk_top) if use_next_split_p4 else 1
    use_smid_split_p3 = use_smid_async and (tok_tile_eff > _p3_rb_top)
    smid_n_sems = (tok_tile_eff // _p3_rb_top) if use_smid_split_p3 else 1
    inv_h = 1.0 / float(h_dim)
    next_in_cols = (h_dim + LANE) if emit_fp8_attn_in else h_dim
    next_in_dtype = (
        jnp.float8_e4m3fn
        if (emit_fp8_attn_in or emit_static_fp8_attn_in)
        else jnp.bfloat16
    )
    if stream_out is not None and stream_out.shape != (eff_out_total_rows, h_dim):
        raise ValueError(
            f"stream_out shape {stream_out.shape} must match {(eff_out_total_rows, h_dim)}"
        )
    if next_in_out is not None:
        if jnp.dtype(next_in_out.dtype) != next_in_dtype:
            raise ValueError(
                f"next_in_out dtype {next_in_out.dtype} must match {next_in_dtype}"
            )
        if next_in_out.shape != (eff_next_out_rows, next_in_cols):
            raise ValueError(
                f"next_in_out shape {next_in_out.shape} must match {(eff_next_out_rows, next_in_cols)}"
            )
    fuse_fp8_p1_q4k = bool(
        in_buf_is_fp8
        and not eff_mxu_combine
        and fp8_unpool
        and not use_blk_fp8_unpool
        and not use_zero_spill
        and n2_cols == 32
        and tok_tile_eff % 8 == 0
    )
    fuse_fp8_p1_blk512 = bool(
        in_buf_is_fp8
        and not eff_mxu_combine
        and use_blk_fp8_unpool
        and eff_fp8_qbs == 512
        and not use_zero_spill
        and n2_cols == 32
        and tok_tile_eff >= 128
        and tok_tile_eff % 16 == 0
    )

    def _scrub_vals(val):
        if not scrub_mxu_nan:
            return val
        if in_buf_is_fp8:
            # float8_e4m3fn has no Inf (only 0x7F/0xFF NaN); bf16 self-compare avoids the f32 cast tax.
            return jnp.where(val == val, val, jnp.bfloat16(0.0))
        # Scrub NaN/Inf on bfloat16 inputs so 0.0 * NaN/Inf cannot propagate on padded rows.
        return jnp.where(
            jnp.isfinite(val.astype(jnp.float32)), val, jnp.bfloat16(0.0)
        )

    def _combine_fp8_quant_phase1(
        buf_2x_ref, slot, w_vmem_ref, u_fp8_scratch_ref
    ):
        """Combine top-k fp8 outputs + row-wise amax + FP8 quant in-VREG (0-ULP, -1 MiB VMEM)."""
        u_sc_parts = []
        for r0 in range(0, tok_tile_eff, 8):
            parts_lo = []
            parts_hi = []
            for ts in (0, 4):
                m0 = (r0 + ts) * topk
                m1 = (r0 + ts + 4) * topk
                w_sub = w_vmem_ref[r0 + ts : r0 + ts + 4, :topk].reshape(
                    4, topk, 1, 1
                )
                v_lo = _scrub_vals(
                    buf_2x_ref[slot, m0:m1, 0:16, :]
                    .astype(jnp.bfloat16)
                    .reshape(4, topk, 16, lanes)
                )
                parts_lo.append(jnp.sum(v_lo * w_sub, axis=1).reshape(4, 2048))
                v_hi = _scrub_vals(
                    buf_2x_ref[slot, m0:m1, 16:32, :]
                    .astype(jnp.bfloat16)
                    .reshape(4, topk, 16, lanes)
                )
                parts_hi.append(jnp.sum(v_hi * w_sub, axis=1).reshape(4, 2048))
            u_lo_f32 = jnp.concatenate(parts_lo, axis=0).astype(jnp.float32)
            u_hi_f32 = jnp.concatenate(parts_hi, axis=0).astype(jnp.float32)
            amax_r = jnp.maximum(
                vpu_tree_max_128(jnp.abs(u_lo_f32)),
                vpu_tree_max_128(jnp.abs(u_hi_f32)),
            )
            row_amax_r = jnp.max(amax_r, axis=1, keepdims=True)
            u_sc_r = jnp.where(
                row_amax_r == 0,
                jnp.zeros_like(row_amax_r),
                row_amax_r * jnp.float32(1.0 / 448.0),
            )
            inv_u_sc_r = jnp.where(
                row_amax_r == 0,
                jnp.zeros_like(row_amax_r),
                jnp.float32(448.0) / jnp.maximum(row_amax_r, jnp.float32(1e-30)),
            )
            u_fp8_scratch_ref[r0 : r0 + 8, 0:2048] = jnp.clip(
                u_lo_f32 * inv_u_sc_r, -448.0, 448.0
            ).astype(jnp.float8_e4m3fn)
            u_fp8_scratch_ref[r0 : r0 + 8, 2048:4096] = jnp.clip(
                u_hi_f32 * inv_u_sc_r, -448.0, 448.0
            ).astype(jnp.float8_e4m3fn)
            u_sc_parts.append(u_sc_r)
        return jnp.concatenate(u_sc_parts, axis=0)

    def _combine_fp8_phase1(
        buf_2x_ref, slot, w_vmem_ref, u_scratch_ref, *, track_amax: bool = False
    ):
        r_step = 16 if tok_tile_eff % 16 == 0 else 8
        c_step = (
            16
            if (r_step == 16 and n2_cols % 16 == 0)
            else (8 if (r_step == 16 and n2_cols % 8 == 0) else n2_cols)
        )
        ts_chunk = 4 if r_step == 16 else 2
        amax_rows = []
        for r0 in range(0, tok_tile_eff, r_step):
            amax_r = None
            for c0 in range(0, n2_cols, c_step):
                parts = []
                for ts in range(0, r_step, ts_chunk):
                    m0 = (r0 + ts) * topk
                    m1 = (r0 + ts + ts_chunk) * topk
                    w_sub = w_vmem_ref[r0 + ts : r0 + ts + ts_chunk, :topk].reshape(
                        ts_chunk, topk, 1, 1
                    )
                    vals_sub = _scrub_vals(
                        buf_2x_ref[slot, m0:m1, c0 : c0 + c_step, :]
                        .astype(jnp.bfloat16)
                        .reshape(ts_chunk, topk, c_step, lanes)
                    )
                    parts.append(
                        jnp.sum(vals_sub * w_sub, axis=1).reshape(
                            ts_chunk, c_step * lanes
                        )
                    )
                u_tile = jnp.concatenate(parts, axis=0)
                u_scratch_ref[r0 : r0 + r_step, c0 * lanes : (c0 + c_step) * lanes] = (
                    u_tile
                )
                if track_amax:
                    cur = vpu_tree_max_128(jnp.abs(u_tile.astype(jnp.float32)))
                    amax_r = cur if amax_r is None else jnp.maximum(amax_r, cur)
            if track_amax:
                amax_rows.append(amax_r)
        return jnp.concatenate(amax_rows, axis=0) if track_amax else None

    def _load_mxu_tile_128x1024(buf_2x_ref, slot, m0, m1, c0, c1, c_grp):
        vals_raw = buf_2x_ref[slot, m0:m1, c0:c1, :].reshape(
            16 * topk, c_grp * lanes
        )
        if in_buf_is_fp8:
            if not scrub_mxu_nan:
                return vals_raw
            vals_raw = vals_raw.astype(jnp.bfloat16)
        return _scrub_vals(vals_raw)

    def _combine_mxu_phase1(
        buf_2x_ref,
        slot,
        w_vmem_ref,
        u_scratch_ref,
        *,
        track_amax: bool,
        u_fp8_ref=None,
    ):
        """Combine top-k expert outputs via MXU dot at 4096-col strips (c_grp=32)."""
        c_grp = 32 if n2_cols % 32 == 0 else (16 if n2_cols % 16 == 0 else 8)
        direct_fp8 = u_fp8_ref is not None and c_grp == n2_cols
        amax_groups = []
        usc_groups = []
        if use_wpack:
            w_all_f32 = w_vmem_ref[...]
            if inv_abs_sfp8_py != 1.0:
                w_all_f32 = (
                    (w_all_f32 * jnp.float32(inv_abs_sfp8_py))
                    .astype(jnp.bfloat16)
                    .astype(jnp.float32)
                )
            else:
                w_all_f32 = w_all_f32.astype(jnp.bfloat16).astype(jnp.float32)
            eye_m16 = (
                jax.lax.broadcasted_iota(jnp.int32, (16, LANE), 1) >> jnp.int32(3)
            ) == jax.lax.broadcasted_iota(jnp.int32, (16, LANE), 0)
        for b_16 in range(tok_tile_eff // 16):
            r0, r1 = b_16 * 16, (b_16 + 1) * 16
            m0, m1 = r0 * topk, r1 * topk
            if use_wpack:
                w_row_1 = w_all_f32[b_16 : b_16 + 1, :].astype(jnp.bfloat16)
                w_16x128 = jnp.where(
                    eye_m16,
                    jnp.broadcast_to(w_row_1, (16, LANE)),
                    jnp.bfloat16(0.0),
                )
            else:
                w_16x128 = w_vmem_ref[r0:r1, :]
            amax_b = None
            for c_blk in range(n2_cols // c_grp):
                c0, c1 = c_blk * c_grp, (c_blk + 1) * c_grp
                u0, u1 = c0 * lanes, c1 * lanes
                vals_tile = _load_mxu_tile_128x1024(
                    buf_2x_ref, slot, m0, m1, c0, c1, c_grp
                )
                u_sub_bf16 = jnp.dot(
                    w_16x128,
                    vals_tile,
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
                if direct_fp8:
                    cur_amax = vpu_tree_max_128(
                        jnp.abs(u_sub_bf16.astype(jnp.float32))
                    )
                    row_amax_b = jnp.max(cur_amax, axis=1, keepdims=True)
                    u_sc_b = jnp.where(
                        row_amax_b == 0,
                        jnp.zeros_like(row_amax_b),
                        row_amax_b * jnp.float32(1.0 / 448.0),
                    )
                    inv_u_sc_b = jnp.where(
                        row_amax_b == 0,
                        jnp.zeros_like(row_amax_b),
                        jnp.float32(448.0) / jnp.maximum(row_amax_b, jnp.float32(1e-30)),
                    )
                    for _cb in range(4):
                        _u0, _u1 = _cb * 1024, (_cb + 1) * 1024
                        u_fp8_ref[r0:r1, _u0:_u1] = jnp.clip(
                            u_sub_bf16[:, _u0:_u1].astype(jnp.float32) * inv_u_sc_b,
                            -448.0,
                            448.0,
                        ).astype(jnp.float8_e4m3fn)
                    usc_groups.append(u_sc_b)
                else:
                    u_scratch_ref[r0:r1, u0:u1] = u_sub_bf16
                    if track_amax:
                        cur_amax = vpu_tree_max_128(
                            jnp.abs(u_sub_bf16.astype(jnp.float32))
                        )
                        amax_b = (
                            cur_amax
                            if amax_b is None
                            else jnp.maximum(amax_b, cur_amax)
                        )
            if track_amax and not direct_fp8:
                amax_groups.append(amax_b)
        if direct_fp8:
            return jnp.concatenate(usc_groups, axis=0)
        return jnp.concatenate(amax_groups, axis=0) if track_amax else None

    def _combine_mxu_quant_q4k_phase1(
        buf_2x_ref, slot, w_vmem_ref, u_fp8_scratch_ref, f8_scr_ref=None
    ):
        """Combine via 4096-col MXU dots + u32 byte-transpose relayout + per-row FP8 quant in-VREG."""
        u_sc_parts = []
        if use_wpack:
            w_all_raw = w_vmem_ref[...]
            w_all_bf16 = (
                (w_all_raw * jnp.float32(inv_abs_sfp8_py)).astype(jnp.bfloat16)
                if inv_abs_sfp8_py != 1.0
                else w_all_raw.astype(jnp.bfloat16)
            )
            eye_m16 = (
                jax.lax.broadcasted_iota(jnp.int32, (16, LANE), 1) >> jnp.int32(3)
            ) == jax.lax.broadcasted_iota(jnp.int32, (16, LANE), 0)
            zero_m16 = jnp.zeros((16, LANE), dtype=jnp.bfloat16)
        _m8 = jnp.uint32(0x00FF00FF)
        _m8_hi = jnp.uint32(0xFF00FF00)
        _m16 = jnp.uint32(0x0000FFFF)
        _m16_hi = jnp.uint32(0xFFFF0000)
        for b_16 in range(tok_tile_eff // 16):
            r0, r1 = b_16 * 16, (b_16 + 1) * 16
            m0, m1 = r0 * topk, r1 * topk
            if use_wpack:
                w_row_1 = w_all_bf16[b_16 : b_16 + 1, :]
                w_16x128 = jnp.where(
                    eye_m16,
                    jnp.broadcast_to(w_row_1, (16, LANE)),
                    zero_m16,
                )
            else:
                w_16x128 = w_vmem_ref[r0:r1, :]
            if f8_scr_ref is not None:
                # Manual 4x4 u32 byte transpose + (8, 8, 128) sublane-tile swap avoids
                # Mosaic's generic (128, 32, 128)->(128, 4096) f8 repack & VREG spills (0-ULP).
                for g in range(4):
                    m_g = m0 + g * 32
                    r_cols = ([], [], [], [])
                    for s_p in range(8):
                        ma, mb, mc, md = (
                            m_g + 4 * s_p,
                            m_g + 4 * s_p + 1,
                            m_g + 4 * s_p + 2,
                            m_g + 4 * s_p + 3,
                        )
                        x_a = pltpu.bitcast(buf_2x_ref[slot, ma, :, :], jnp.uint32)
                        x_b = pltpu.bitcast(buf_2x_ref[slot, mb, :, :], jnp.uint32)
                        x_c = pltpu.bitcast(buf_2x_ref[slot, mc, :, :], jnp.uint32)
                        x_d = pltpu.bitcast(buf_2x_ref[slot, md, :, :], jnp.uint32)
                        ab02 = (x_a & _m8) | ((x_b & _m8) << jnp.uint32(8))
                        ab13 = ((x_a >> jnp.uint32(8)) & _m8) | (x_b & _m8_hi)
                        cd02 = (x_c & _m8) | ((x_d & _m8) << jnp.uint32(8))
                        cd13 = ((x_c >> jnp.uint32(8)) & _m8) | (x_d & _m8_hi)
                        r_cols[0].append(
                            (ab02 & _m16) | ((cd02 & _m16) << jnp.uint32(16))
                        )
                        r_cols[1].append(
                            (ab13 & _m16) | ((cd13 & _m16) << jnp.uint32(16))
                        )
                        r_cols[2].append((ab02 >> jnp.uint32(16)) | (cd02 & _m16_hi))
                        r_cols[3].append((ab13 >> jnp.uint32(16)) | (cd13 & _m16_hi))
                    j_tiles_by_k = []
                    for k_b in range(4):
                        q_stack = jnp.stack(r_cols[k_b], axis=0).transpose(1, 0, 2)
                        j_tiles_by_k.append(
                            [
                                pltpu.bitcast(q_stack[q], jnp.float8_e4m3fn)
                                for q in range(8)
                            ]
                        )
                    f8_scr_ref[g * 32 : (g + 1) * 32, :] = jnp.concatenate(
                        [j_tiles_by_k[j % 4][j // 4] for j in range(32)], axis=1
                    )
                vals_tile = f8_scr_ref[...]
                if scrub_mxu_nan:
                    vals_tile = _scrub_vals(vals_tile.astype(jnp.bfloat16))
            else:
                vals_tile = _load_mxu_tile_128x1024(buf_2x_ref, slot, m0, m1, 0, 32, 32)
            u_4k_bf16 = jnp.dot(
                w_16x128,
                vals_tile,
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            amax_b = vpu_tree_max_128(jnp.abs(u_4k_bf16)).astype(jnp.float32)
            row_amax_b = jnp.max(amax_b, axis=1, keepdims=True)
            u_sc_b = row_amax_b * jnp.float32(1.0 / 448.0)
            inv_u_sc_b = jnp.where(
                row_amax_b == 0,
                jnp.zeros_like(row_amax_b),
                jnp.float32(448.0) / jnp.maximum(row_amax_b, jnp.float32(1e-30)),
            )
            for c_blk in range(4):
                u0, u1 = c_blk * 1024, (c_blk + 1) * 1024
                u_fp8_scratch_ref[r0:r1, u0:u1] = jnp.clip(
                    u_4k_bf16[:, u0:u1].astype(jnp.float32) * inv_u_sc_b,
                    -448.0,
                    448.0,
                ).astype(jnp.float8_e4m3fn)
            u_sc_parts.append(u_sc_b)
        return jnp.concatenate(u_sc_parts, axis=0)

    def _quantize_row_blk512_fp8(u_in):
        b_amax_128 = vpu_tree_max_128(jnp.abs(u_in))
        row_amax_b = jnp.max(b_amax_128, axis=1, keepdims=True).astype(jnp.float32)
        u_f32 = u_in.astype(jnp.float32)
        sc_b = jnp.where(
            row_amax_b == 0,
            jnp.zeros_like(row_amax_b),
            row_amax_b * jnp.float32(1.0 / 448.0),
        )
        inv_sc_b = jnp.where(
            row_amax_b == 0,
            jnp.zeros_like(row_amax_b),
            jnp.float32(448.0) / jnp.maximum(row_amax_b, jnp.float32(1e-30)),
        )
        u_q = jnp.clip(u_f32 * inv_sc_b, -448.0, 448.0).astype(jnp.float8_e4m3fn)
        return u_q, sc_b

    def _combine_fp8_quant_blk512_phase1(
        buf_2x_ref, slot, w_vmem_ref, u_fp8_scratch_ref
    ):
        """Combine top-k fp8 outputs & quantize 512-col FP8 blocks in-VREG (0-ULP, -1.5 MiB VMEM)."""
        sc_per_kb = [[] for _ in range(8)]
        for r0 in range(0, tok_tile_eff, 16):
            for half_i in range(2):
                c0, c1 = half_i * 16, (half_i + 1) * 16
                parts = []
                for ts in (0, 4, 8, 12):
                    m0 = (r0 + ts) * topk
                    m1 = (r0 + ts + 4) * topk
                    w_sub = w_vmem_ref[r0 + ts : r0 + ts + 4, :topk].reshape(
                        4, topk, 1, 1
                    )
                    vals_sub = _scrub_vals(
                        buf_2x_ref[slot, m0:m1, c0:c1, :]
                        .astype(jnp.bfloat16)
                        .reshape(4, topk, 16, lanes)
                    )
                    parts.append(jnp.sum(vals_sub * w_sub, axis=1).reshape(4, 2048))
                u_2k = jnp.concatenate(parts, axis=0)
                for sub_kb in range(4):
                    kb = half_i * 4 + sub_kb
                    u_q, sc_b = _quantize_row_blk512_fp8(
                        u_2k[:, sub_kb * 512 : (sub_kb + 1) * 512]
                    )
                    u_fp8_scratch_ref[r0 : r0 + 16, kb * 512 : (kb + 1) * 512] = u_q
                    sc_per_kb[kb].append(sc_b.astype(jnp.bfloat16))
        return [jnp.concatenate(sc_per_kb[kb], axis=0) for kb in range(8)]

    def _combine_mxu_blk512_fp8_phase1(
        buf_2x_ref, slot, w_vmem_ref, u_fp8_scratch_ref
    ):
        """Combine via 4096-col MXU dots, quantize 512-col FP8 blocks in-VREG, return bf16 scales."""
        sc_per_kb = [[] for _ in range(8)]
        for b_16 in range(tok_tile_eff // 16):
            r0, r1 = b_16 * 16, (b_16 + 1) * 16
            m0, m1 = r0 * topk, r1 * topk
            w_16 = w_vmem_ref[r0:r1, :]
            vals_t = _load_mxu_tile_128x1024(buf_2x_ref, slot, m0, m1, 0, 32, 32)
            u_4k_bf16 = jnp.dot(
                w_16, vals_t, preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            for kb in range(8):
                u_q, sc_b = _quantize_row_blk512_fp8(
                    u_4k_bf16[:, kb * 512 : (kb + 1) * 512]
                )
                u_fp8_scratch_ref[r0:r1, pl.ds(kb * 512, 512)] = u_q
                sc_per_kb[kb].append(sc_b.astype(jnp.bfloat16))
        return [jnp.concatenate(sc_per_kb[kb], axis=0) for kb in range(8)]

    if use_zero_spill:
        t_sub = min(32, tok_tile_eff)
        vecs_3d = vecs_8x8192.reshape(8, num_slabs, slab_w).swapaxes(0, 1)
        smid_slots = num_slabs
        if tok_tile_eff >= 128 and p34_col_step == 512:
            p34_col_step = 256

        def _d_4slab_zs_kernel(
            inv_perm_ref,
            src_hbm_ref,
            wunpool_hbm_ref,
            stream_mid_hbm_ref,
            w_vmem_ref,
            vecs_3d_ref,
            new_stream_hbm_ref,
            next_in_hbm_ref,
            buf_2x_ref,
            sem_2x_ref,
            u_scratch_ref,
            u_fp8_scratch_ref,
            w_cache_ref,
            w_sem_ref,
            fw_buf_ref,
            smid_2x_ref,
            smid_sem_ref,
            next_2x_ref,
            next_sem_ref,
            ns_sem_ref,
            *tail_zs_refs,
            wu_idx_ref=None,
        ):
            ns_2x_ref = tail_zs_refs[0] if stream_bf16_out else None
            step = pl.program_id(0)
            base_tok = (step + tile_off) * tok_tile_eff if tile_off else step * tok_tile_eff
            out_base_tok = (
                (step + out_tile_off) * tok_tile_eff if out_tile_off else step * tok_tile_eff
            )
            next_tok = (
                out_base_tok
                if (out_total_rows is not None or next_in_out is not None)
                else step * tok_tile_eff
            )
            slot = step % 2
            eff_salu_ovlp_zs = (
                use_d_t128_fast
                and use_salu_overlap
                and (tok_tile_eff % num_slabs == 0)
                and not loop_slabs
            )
            use_c16_zs = (
                use_d_t128_fast
                and n2_cols == 32
                and not kmajor_buf
            )
            c_step_zs = 16 if use_c16_zs else 4

            def _start_step_range(s, sl, t0, t1):
                b_tok = (s + tile_off) * tok_tile_eff if tile_off else s * tok_tile_eff

                def _dma_tok(t, _):
                    tok = b_tok + t
                    idx_base = tok * topk
                    for k in range(topk):
                        idx_k = inv_perm_ref[idx_base + k]
                        dst_slice = (
                            buf_2x_ref.at[sl, k, pl.ds(t, 1), :, :]
                            if kmajor_buf
                            else buf_2x_ref.at[sl, pl.ds(t * topk + k, 1), :, :]
                        )
                        pltpu.make_async_copy(
                            src_ref=src_hbm_ref.at[pl.ds(idx_k, 1), :, :],
                            dst_ref=dst_slice,
                            sem=sem_2x_ref.at[sl],
                        ).start()
                    return None

                if unroll_dma:
                    for t in range(t0, t1):
                        _dma_tok(t, None)
                else:
                    jax.lax.fori_loop(t0, t1, _dma_tok, None)

            def _start_step(s, sl):
                _start_step_range(s, sl, 0, tok_tile_eff)

            def _wait_step(sl):
                pltpu.make_async_copy(
                    src_ref=buf_2x_ref.at[sl],
                    dst_ref=buf_2x_ref.at[sl],
                    sem=sem_2x_ref.at[sl],
                ).wait()

            @pl.when(step == 0)
            def _init_step0():
                # Start step-0 token gather before the 32 MiB wunpool slabs so Phase 1
                # begins without waiting behind wunpool HBM->VMEM streaming (0-ULP).
                _start_step(0, 0)
                for s in range(num_slabs):
                    _wu_src = (
                        wunpool_hbm_ref.at[wu_idx_ref[0], :, pl.ds(s * slab_w, slab_w)]
                        if wu_idx_ref is not None
                        else wunpool_hbm_ref.at[:, pl.ds(s * slab_w, slab_w)]
                    )
                    pltpu.make_async_copy(
                        src_ref=_wu_src,
                        dst_ref=w_cache_ref.at[s],
                        sem=w_sem_ref if loop_slabs else w_sem_ref.at[s],
                    ).start()

            if not eff_salu_ovlp_zs:

                @pl.when(step + 1 < num_steps)
                def _prefetch_next():
                    _start_step(step + 1, 1 - slot)

            for s_pre in range(smid_slots):
                pltpu.make_async_copy(
                    src_ref=stream_mid_hbm_ref.at[
                        pl.ds(base_tok, tok_tile_eff), pl.ds(s_pre * slab_w, slab_w)
                    ],
                    dst_ref=smid_2x_ref.at[s_pre],
                    sem=smid_sem_ref.at[s_pre],
                ).start()

            _wait_step(slot)

            # Phase 1: Low-VREG top-8 combine into u_scratch_ref [tok_tile_eff, 4096]
            amax_u_128 = jnp.zeros((tok_tile_eff, LANE), dtype=jnp.float32)
            if in_buf_is_fp8 and not kmajor_buf and not eff_mxu_combine:
                amax_fp8 = _combine_fp8_phase1(
                    buf_2x_ref,
                    slot,
                    w_vmem_ref,
                    u_scratch_ref,
                    track_amax=fp8_unpool,
                )
                if fp8_unpool:
                    amax_u_128 = amax_fp8
            elif eff_mxu_combine:
                if direct_fp8_mxu_zs:
                    u_sc_direct = _combine_mxu_phase1(
                        buf_2x_ref,
                        slot,
                        w_vmem_ref,
                        u_scratch_ref,
                        track_amax=True,
                        u_fp8_ref=u_fp8_scratch_ref,
                    )
                else:
                    amax_mxu = _combine_mxu_phase1(
                        buf_2x_ref,
                        slot,
                        w_vmem_ref,
                        u_scratch_ref,
                        track_amax=fp8_unpool,
                    )
                    if fp8_unpool:
                        amax_u_128 = amax_mxu
            else:
                amax_parts_zs = []
                for tb in range(tok_tile_eff // t_sub):
                    t0, t1 = tb * t_sub, (tb + 1) * t_sub
                    amax_tb = None
                    for c_blk in range(n2_cols // c_step_zs):
                        c0, c1 = c_blk * c_step_zs, (c_blk + 1) * c_step_zs
                        if kmajor_buf:
                            w0 = w_vmem_ref[t0:t1, 0:1][:, :, None]
                            w1 = w_vmem_ref[t0:t1, 1:2][:, :, None]
                            s01 = (
                                _scrub_vals(buf_2x_ref[slot, 0, t0:t1, c0:c1, :].astype(jnp.bfloat16)) * w0
                                + _scrub_vals(buf_2x_ref[slot, 1, t0:t1, c0:c1, :].astype(jnp.bfloat16)) * w1
                            )
                            w2 = w_vmem_ref[t0:t1, 2:3][:, :, None]
                            w3 = w_vmem_ref[t0:t1, 3:4][:, :, None]
                            s23 = (
                                _scrub_vals(buf_2x_ref[slot, 2, t0:t1, c0:c1, :].astype(jnp.bfloat16)) * w2
                                + _scrub_vals(buf_2x_ref[slot, 3, t0:t1, c0:c1, :].astype(jnp.bfloat16)) * w3
                            )
                            s03 = s01 + s23
                            w4 = w_vmem_ref[t0:t1, 4:5][:, :, None]
                            w5 = w_vmem_ref[t0:t1, 5:6][:, :, None]
                            s45 = (
                                _scrub_vals(buf_2x_ref[slot, 4, t0:t1, c0:c1, :].astype(jnp.bfloat16)) * w4
                                + _scrub_vals(buf_2x_ref[slot, 5, t0:t1, c0:c1, :].astype(jnp.bfloat16)) * w5
                            )
                            w6 = w_vmem_ref[t0:t1, 6:7][:, :, None]
                            w7 = w_vmem_ref[t0:t1, 7:8][:, :, None]
                            s67 = (
                                _scrub_vals(buf_2x_ref[slot, 6, t0:t1, c0:c1, :].astype(jnp.bfloat16)) * w6
                                + _scrub_vals(buf_2x_ref[slot, 7, t0:t1, c0:c1, :].astype(jnp.bfloat16)) * w7
                            )
                            u_sub = (s03 + (s45 + s67)).reshape(
                                t_sub, c_step_zs * lanes
                            )
                        else:
                            b0, b1 = tb * (t_sub * topk), (tb + 1) * (t_sub * topk)
                            w_tok = w_vmem_ref[t0:t1, :topk].reshape(t_sub, topk, 1, 1)
                            vals_sub = _scrub_vals(
                                buf_2x_ref[slot, b0:b1, c0:c1, :].reshape(
                                    t_sub, topk, c_step_zs, lanes
                                )
                            )
                            u_sub = jnp.sum(vals_sub * w_tok, axis=1).reshape(
                                t_sub, c_step_zs * lanes
                            )
                        u_scratch_ref[t0:t1, c0 * lanes : c1 * lanes] = u_sub
                        if fp8_unpool:
                            cur_amax = vpu_tree_max_128(
                                jnp.abs(u_sub.astype(jnp.float32))
                            )
                            amax_tb = (
                                cur_amax
                                if c_blk == 0
                                else jnp.maximum(amax_tb, cur_amax)
                            )
                    if fp8_unpool:
                        amax_parts_zs.append(amax_tb)
                if fp8_unpool:
                    amax_u_128 = jnp.concatenate(amax_parts_zs, axis=0)

            if direct_fp8_mxu_zs:
                u_sc = u_sc_direct
            elif fp8_unpool:
                row_amax_u = jnp.max(amax_u_128, axis=1, keepdims=True)
                u_sc = jnp.where(
                    row_amax_u == 0,
                    jnp.zeros_like(row_amax_u),
                    row_amax_u * jnp.float32(1.0 / 448.0),
                )
                inv_u_sc = jnp.where(
                    row_amax_u == 0,
                    jnp.zeros_like(row_amax_u),
                    jnp.float32(448.0) / jnp.maximum(row_amax_u, jnp.float32(1e-30)),
                )
                for c_blk in range(4):
                    u0, u1 = c_blk * 1024, (c_blk + 1) * 1024
                    u_fp8_scratch_ref[:, u0:u1] = jnp.clip(
                        u_scratch_ref[:, u0:u1].astype(jnp.float32) * inv_u_sc,
                        -448.0,
                        448.0,
                    ).astype(jnp.float8_e4m3fn)
            else:
                u_sc = None

            if loop_slabs:

                @pl.when(step == 0)
                def _wait_w_all():
                    pltpu.make_async_copy(
                        src_ref=w_cache_ref,
                        dst_ref=w_cache_ref,
                        sem=w_sem_ref,
                    ).wait()

            if eff_salu_ovlp_zs and not d_fast_dma:

                @pl.when(step == 0)
                def _wait_w_all_zs():
                    for sw_i in range(num_slabs):
                        pltpu.make_async_copy(
                            src_ref=w_cache_ref.at[sw_i],
                            dst_ref=w_cache_ref.at[sw_i],
                            sem=w_sem_ref.at[sw_i],
                        ).wait()

            # Phase 2: 4-slab wunpool dot + post_feedforward_layernorm variance (no hoisted lhs_full!)
            prev_out_base = (
                ((jnp.maximum(step - 1, 0) + out_tile_off) * tok_tile_eff)
                if out_tile_off
                else (jnp.maximum(step - 1, 0) * tok_tile_eff)
            )
            prev_next_tok = (
                prev_out_base
                if (out_total_rows is not None or next_in_out is not None)
                else (jnp.maximum(step - 1, 0) * tok_tile_eff)
            )

            def _run_slab_p2(s, sq_acc):
                if not stream_bf16_out:

                    @pl.when(step > 0)
                    def _wait_prev_ns_p2(s=s):
                        pltpu.make_async_copy(
                            src_ref=fw_buf_ref.at[s],
                            dst_ref=new_stream_hbm_ref.at[
                                pl.ds(prev_out_base, tok_tile_eff),
                                pl.ds(s * slab_w, slab_w),
                            ],
                            sem=ns_sem_ref.at[s],
                        ).wait()
                if not loop_slabs and (not eff_salu_ovlp_zs or d_fast_dma):

                    @pl.when(step == 0)
                    def _wait_w_slab(s=s):
                        pltpu.make_async_copy(
                            src_ref=w_cache_ref.at[s],
                            dst_ref=w_cache_ref.at[s],
                            sem=w_sem_ref.at[s],
                        ).wait()

                for sub in range(slab_w // sub_n_dot):
                    cn0, cn1 = sub * sub_n_dot, (sub + 1) * sub_n_dot
                    lhs_ref = u_fp8_scratch_ref if fp8_unpool else u_scratch_ref
                    acc = jnp.dot(
                        lhs_ref[:, :],
                        w_cache_ref[s, :, cn0:cn1],
                        preferred_element_type=jnp.float32,
                    )
                    w_sc_sub = vecs_3d_ref[s, 0:1, cn0:cn1]
                    sc_prod = (u_sc * w_sc_sub) if fp8_unpool else w_sc_sub
                    y_sub = (acc * sc_prod).astype(jnp.bfloat16).astype(jnp.float32)
                    fw_sub = y_sub * vecs_3d_ref[s, 1:2, cn0:cn1]
                    fw_buf_ref[s, :, cn0:cn1] = fw_sub
                    sq_acc = sq_acc + vpu_tree_sum_128(fw_sub * fw_sub)
                if eff_salu_ovlp_zs:
                    t_per_slab_zs = tok_tile_eff // num_slabs

                    @pl.when(step + 1 < num_steps)
                    def _pf_zs(s=s):
                        _start_step_range(
                            step + 1,
                            1 - slot,
                            s * t_per_slab_zs,
                            (s + 1) * t_per_slab_zs,
                        )
                return sq_acc

            sq_ffn_init = jnp.zeros((tok_tile_eff, LANE), dtype=jnp.float32)
            if loop_slabs:
                sq_ffn_128 = jax.lax.fori_loop(0, num_slabs, _run_slab_p2, sq_ffn_init)
            else:
                sq_ffn_128 = sq_ffn_init
                for s in range(num_slabs):
                    sq_ffn_128 = _run_slab_p2(s, sq_ffn_128)

            inv_rms_ffn = jax.lax.rsqrt(
                jnp.sum(sq_ffn_128, axis=1, keepdims=True) * jnp.float32(inv_h)
                + jnp.float32(post_norm_eps)
            )

            # Phase 3: Prefetched 4-slab stream_mid gated residual + next_in variance (64x512 sub-blocks)
            p34_rb_zs = 64 if tok_tile_eff >= 128 else tok_tile_eff
            p34_cs_zs = 512 if tok_tile_eff >= 128 else p34_col_step
            sq_accs_p3 = [_Tree2048Acc(p34_rb_zs, p34_cs_zs) for _ in range(tok_tile_eff // p34_rb_zs)]
            for s in range(num_slabs):
                pltpu.make_async_copy(
                    src_ref=smid_2x_ref.at[s],
                    dst_ref=smid_2x_ref.at[s],
                    sem=smid_sem_ref.at[s],
                ).wait()
                if stream_bf16_out:
                    if s >= 2:
                        pltpu.make_async_copy(
                            src_ref=ns_2x_ref.at[s % 2],
                            dst_ref=new_stream_hbm_ref.at[
                                pl.ds(out_base_tok, tok_tile_eff),
                                pl.ds((s - 2) * slab_w, slab_w),
                            ],
                            sem=ns_sem_ref.at[s % 2],
                        ).wait()
                    else:

                        @pl.when(step > 0)
                        def _wait_prev_ns_sbf16(s=s):
                            pltpu.make_async_copy(
                                src_ref=ns_2x_ref.at[s % 2],
                                dst_ref=new_stream_hbm_ref.at[
                                    pl.ds(prev_out_base, tok_tile_eff),
                                    pl.ds((s + 2) * slab_w, slab_w),
                                ],
                                sem=ns_sem_ref.at[s % 2],
                            ).wait()

                for _rbi, _rb0 in enumerate(range(0, tok_tile_eff, p34_rb_zs)):
                    _rb1 = _rb0 + p34_rb_zs
                    _ir = inv_rms_ffn[_rb0:_rb1, :]
                    _acc = sq_accs_p3[_rbi]
                    for sub in range(slab_w // p34_cs_zs):
                        cn0, cn1 = sub * p34_cs_zs, (sub + 1) * p34_cs_zs
                        fw_s = fw_buf_ref[s, _rb0:_rb1, cn0:cn1]
                        branch_s = (
                            (fw_s * _ir).astype(jnp.bfloat16).astype(jnp.float32)
                        )
                        smid_s = smid_2x_ref[s, _rb0:_rb1, cn0:cn1]
                        if smid_is_bf16:
                            smid_s = smid_s.astype(jnp.float32)
                        new_s = (
                            vecs_3d_ref[s, 2:3, cn0:cn1] * smid_s
                            + vecs_3d_ref[s, 3:4, cn0:cn1] * branch_s
                        )
                        fw_buf_ref[s, _rb0:_rb1, cn0:cn1] = new_s
                        if stream_bf16_out:
                            ns_2x_ref[s % 2, _rb0:_rb1, cn0:cn1] = new_s.astype(jnp.bfloat16)
                        _acc.add(new_s * new_s)

                if stream_bf16_out:
                    pltpu.make_async_copy(
                        src_ref=ns_2x_ref.at[s % 2],
                        dst_ref=new_stream_hbm_ref.at[
                            pl.ds(out_base_tok, tok_tile_eff), pl.ds(s * slab_w, slab_w)
                        ],
                        sem=ns_sem_ref.at[s % 2],
                    ).start()
                else:
                    pltpu.make_async_copy(
                        src_ref=fw_buf_ref.at[s],
                        dst_ref=new_stream_hbm_ref.at[
                            pl.ds(out_base_tok, tok_tile_eff), pl.ds(s * slab_w, slab_w)
                        ],
                        sem=ns_sem_ref.at[s],
                    ).start()

            sq_next_128 = sq_accs_p3[0].finish() if len(sq_accs_p3) == 1 else jnp.concatenate([a.finish() for a in sq_accs_p3], axis=0)
            inv_rms_next = jax.lax.rsqrt(
                jnp.sum(sq_next_128, axis=1, keepdims=True) * jnp.float32(inv_h)
                + jnp.float32(rms_eps)
            )
            inv_rms_next_eff = (
                inv_rms_next * jnp.float32(32.0)
                if emit_static_fp8_attn_in
                else inv_rms_next
            )

            # Phase 4: Double-buffered next_in norm & HBM write
            for s in range(num_slabs):
                s_slot = s % 2
                if s >= 2:
                    pltpu.make_async_copy(
                        src_ref=next_2x_ref.at[s_slot],
                        dst_ref=next_in_hbm_ref.at[
                            pl.ds(next_tok, tok_tile_eff),
                            pl.ds((s - 2) * slab_w, slab_w),
                        ],
                        sem=next_sem_ref.at[s_slot],
                    ).wait()
                else:

                    @pl.when(step > 0)
                    def _wait_prev_next_srem(s_slot=s_slot, s=s):
                        pltpu.make_async_copy(
                            src_ref=next_2x_ref.at[s_slot],
                            dst_ref=next_in_hbm_ref.at[
                                pl.ds(prev_next_tok, tok_tile_eff),
                                pl.ds((s + 2) * slab_w, slab_w),
                            ],
                            sem=next_sem_ref.at[s_slot],
                        ).wait()
                for _rb0 in range(0, tok_tile_eff, p34_rb_zs):
                    _rb1 = _rb0 + p34_rb_zs
                    _irn = inv_rms_next_eff[_rb0:_rb1, :]
                    for sub in range(slab_w // p34_cs_zs):
                        cn0, cn1 = sub * p34_cs_zs, (sub + 1) * p34_cs_zs
                        new_s = fw_buf_ref[s, _rb0:_rb1, cn0:cn1]
                        scaled_next = new_s * _irn * vecs_3d_ref[s, 4:5, cn0:cn1]
                        if emit_static_fp8_attn_in:
                            scaled_next = jnp.clip(scaled_next, -448.0, 448.0)
                        next_2x_ref[s_slot, _rb0:_rb1, cn0:cn1] = scaled_next.astype(next_in_dtype)
                pltpu.make_async_copy(
                    src_ref=next_2x_ref.at[s_slot],
                    dst_ref=next_in_hbm_ref.at[
                        pl.ds(next_tok, tok_tile_eff), pl.ds(s * slab_w, slab_w)
                    ],
                    sem=next_sem_ref.at[s_slot],
                ).start()

            @pl.when(step == num_steps - 1)
            def _drain_last_zs_out():
                for s_rem in (num_slabs - 2, num_slabs - 1):
                    pltpu.make_async_copy(
                        src_ref=next_2x_ref.at[s_rem % 2],
                        dst_ref=next_in_hbm_ref.at[
                            pl.ds(next_tok, tok_tile_eff),
                            pl.ds(s_rem * slab_w, slab_w),
                        ],
                        sem=next_sem_ref.at[s_rem % 2],
                    ).wait()
                if stream_bf16_out:
                    for s_rem in (num_slabs - 2, num_slabs - 1):
                        pltpu.make_async_copy(
                            src_ref=ns_2x_ref.at[s_rem % 2],
                            dst_ref=new_stream_hbm_ref.at[
                                pl.ds(out_base_tok, tok_tile_eff),
                                pl.ds(s_rem * slab_w, slab_w),
                            ],
                            sem=ns_sem_ref.at[s_rem % 2],
                        ).wait()
                else:
                    for s in range(num_slabs):
                        pltpu.make_async_copy(
                            src_ref=fw_buf_ref.at[s],
                            dst_ref=new_stream_hbm_ref.at[
                                pl.ds(out_base_tok, tok_tile_eff),
                                pl.ds(s * slab_w, slab_w),
                            ],
                            sem=ns_sem_ref.at[s],
                        ).wait()

        direct_fp8_mxu_zs = bool(eff_mxu_combine and fp8_unpool and not use_blk_fp8_unpool and not in_buf_is_fp8 and n2_cols == 32)
        u_fp8_rows = tok_tile_eff if fp8_unpool else 8
        u_scr_rows = 8 if direct_fp8_mxu_zs else tok_tile_eff
        buf_2x_shape = (
            (2, topk, tok_tile_eff, n2_cols, lanes)
            if kmajor_buf
            else (2, tok_tile_eff * topk, n2_cols, lanes)
        )
        km_tag = "_km" if kmajor_buf else ""
        ls_tag = "_ls" if loop_slabs else ""
        ud_tag = "_ud" if unroll_dma else ""
        fp8_tag = "_fp8u" if fp8_unpool else ""
        fast_tag = "_c16so" if use_d_t128_fast else ""
        do_tag = f"_do{eff_d_opt}" if eff_d_opt else ""
        mxu_tag = (("_mxuc" if scrub_mxu_nan else "_mxuc_ns") if eff_mxu_combine else "")
        sfp8_tag = "_sfp8" if emit_static_fp8_attn_in else ""
        sbf16_tag = "_sbf16" if stream_bf16_out else ""
        zs_in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(
                (tok_tile_eff // 16 if use_wpack else tok_tile_eff, LANE), tok_map
            ),
            pl.BlockSpec((num_slabs, 8, slab_w), lambda i, *_: (0, 0, 0)),
        ]
        zs_call_args = [
            inv_perm_c.reshape(-1),
            *wu_sp_args,
            out_buf_3d,
            wunpool_fp8,
            stream_shard_mid,
            w_pad,
            vecs_3d,
        ]
        zs_base_n = len(zs_call_args)
        zs_aliases: dict[int, int] = {}
        if stream_out is not None:
            zs_aliases[len(zs_call_args)] = 0
            zs_in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
            zs_call_args.append(stream_out)
        if next_in_out is not None:
            zs_aliases[len(zs_call_args)] = 1
            zs_in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
            zs_call_args.append(next_in_out)
        n_extra_zs = len(zs_call_args) - zs_base_n
        if use_wu_stack:
            zs_kernel_fn = lambda inv_r, wu_ir, *r: _d_4slab_zs_kernel(  # noqa: E731
                inv_r, *r[:5], *r[5 + n_extra_zs :], wu_idx_ref=wu_ir
            )
        else:
            zs_kernel_fn = (
                (lambda *r: _d_4slab_zs_kernel(*r[:6], *r[6 + n_extra_zs :]))
                if n_extra_zs
                else _d_4slab_zs_kernel
            )
        return pl.pallas_call(
            zs_kernel_fn,
            out_shape=(
                jax.ShapeDtypeStruct((eff_out_total_rows, h_dim), stream_out_dtype),
                jax.ShapeDtypeStruct((eff_next_out_rows, next_in_cols), next_in_dtype),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1 + len(wu_sp_args),
                grid=(num_steps,),
                in_specs=zs_in_specs,
                out_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                scratch_shapes=[
                    pltpu.VMEM(buf_2x_shape, in_buf_dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.VMEM((u_scr_rows, he_dim), jnp.bfloat16),
                    pltpu.VMEM((u_fp8_rows, he_dim), jnp.float8_e4m3fn),
                    pltpu.VMEM((num_slabs, he_dim, slab_w), jnp.float8_e4m3fn),
                    pltpu.SemaphoreType.DMA(())
                    if loop_slabs
                    else pltpu.SemaphoreType.DMA((num_slabs,)),
                    pltpu.VMEM((num_slabs, tok_tile_eff, slab_w), jnp.float32),
                    pltpu.VMEM((smid_slots, tok_tile_eff, slab_w), smid_in_dtype),
                    pltpu.SemaphoreType.DMA((smid_slots,)),
                    pltpu.VMEM((2, tok_tile_eff, slab_w), next_in_dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2 if stream_bf16_out else num_slabs,)),
                    *(
                        [pltpu.VMEM((2, tok_tile_eff, slab_w), jnp.bfloat16)]
                        if stream_bf16_out
                        else []
                    ),
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                vmem_limit_bytes=62 * 1024 * 1024,
            ),
            input_output_aliases=zs_aliases,
            name=f"pallas_d_combine_4slab_v3_t{tok_tile_eff}_sn{sub_n_dot}_p{p34_col_step}{km_tag}{ls_tag}{ud_tag}{fp8_tag}{sfp8_tag}{fast_tag}{do_tag}{mxu_tag}{sbf16_tag}_sm4",
        )(*zs_call_args)

    def _d_4slab_kernel(
        inv_perm_ref,
        src_hbm_ref,
        wunpool_hbm_ref,
        w_vmem_ref,
        stream_mid_ref,
        vecs_ref,
        new_stream_out_ref,
        next_in_out_ref,
        buf_2x_ref,
        sem_2x_ref,
        u_scratch_ref,
        u_fp8_scratch_ref,
        *tail_refs,
        wu_idx_ref=None,
    ):
        f8_relayout_ref = None
        if use_u32_p1_relayout:
            f8_relayout_ref = tail_refs[-1]
            tail_refs = tail_refs[:-1]
        next_vmem_ref = next_dma_sem = None
        if use_next_async:
            next_vmem_ref, next_dma_sem = tail_refs[-2], tail_refs[-1]
            tail_refs = tail_refs[:-2]
        out_vmem_ref = out_dma_sem = None
        if use_out_async:
            out_vmem_ref, out_dma_sem = tail_refs[-2], tail_refs[-1]
            tail_refs = tail_refs[:-2]
        smid_vmem_ref = smid_dma_sem = None
        if use_smid_async:
            smid_vmem_ref, smid_dma_sem = tail_refs[-2], tail_refs[-1]
            tail_refs = tail_refs[:-2]
        if stream_bf16_out:
            fw_buf_ref = tail_refs[-1]
            tail_refs = tail_refs[:-1]
        elif use_out_async:
            fw_buf_ref = out_vmem_ref
        else:
            fw_buf_ref = new_stream_out_ref
        if use_blk_fp8_unpool:
            u_sc_blk_ref, w_cache_ref, w_sem_ref = tail_refs
        else:
            u_sc_blk_ref = None
            w_cache_ref, w_sem_ref = tail_refs
        step = pl.program_id(0)
        slot = step % 2
        eff_salu_ovlp = use_salu_overlap and (tok_tile_eff % num_slabs == 0)

        def _start_step_range(s, sl, t0, t1):
            base_tok = (s + tile_off) * tok_tile_eff if tile_off else s * tok_tile_eff
            for t in range(t0, t1):
                tok = base_tok + t
                dst_base = t * topk
                idx_base = tok * topk
                idx8 = [inv_perm_ref[idx_base + k] for k in range(topk)]
                for k in range(topk):
                    pltpu.make_async_copy(
                        src_ref=src_hbm_ref.at[pl.ds(idx8[k], 1), :, :],
                        dst_ref=buf_2x_ref.at[sl, pl.ds(dst_base + k, 1), :, :],
                        sem=sem_2x_ref.at[sl],
                    ).start()

        def _start_step(s, sl):
            _start_step_range(s, sl, 0, tok_tile_eff)

        def _wait_step(sl):
            pltpu.make_async_copy(
                src_ref=buf_2x_ref.at[sl],
                dst_ref=buf_2x_ref.at[sl],
                sem=sem_2x_ref.at[sl],
            ).wait()


        @pl.when(step == 0)
        def _init_step0():
            # Start step-0 token gather (4 MiB) before the 32 MiB wunpool slabs and
            # step-0 stream_mid DMA so step-0 transfers overlap Phase 1 (0-ULP).
            _start_step(0, 0)
            for s in range(num_slabs):
                _wu_src = (
                    wunpool_hbm_ref.at[wu_idx_ref[0], :, pl.ds(s * slab_w, slab_w)]
                    if wu_idx_ref is not None
                    else wunpool_hbm_ref.at[:, pl.ds(s * slab_w, slab_w)]
                )
                pltpu.make_async_copy(
                    src_ref=_wu_src,
                    dst_ref=w_cache_ref.at[s],
                    sem=w_sem_ref.at[s],
                ).start()
            if use_smid_async:
                _smid_r0 = tile_off * tok_tile_eff if tile_off else 0
                if use_smid_split_p3:
                    for _bi in range(smid_n_sems):
                        _rb0 = _bi * _p3_rb_top
                        pltpu.make_async_copy(
                            src_ref=stream_mid_ref.at[pl.ds(_smid_r0 + _rb0, _p3_rb_top), :],
                            dst_ref=smid_vmem_ref.at[pl.ds(_rb0, _p3_rb_top), :],
                            sem=smid_dma_sem.at[_bi],
                        ).start()
                else:
                    pltpu.make_async_copy(
                        src_ref=stream_mid_ref.at[pl.ds(_smid_r0, tok_tile_eff), :],
                        dst_ref=smid_vmem_ref,
                        sem=smid_dma_sem,
                    ).start()

        if not eff_salu_ovlp:
            @pl.when(step + 1 < num_steps)
            def _prefetch_next():
                _start_step(step + 1, 1 - slot)

        _wait_step(slot)

        # Phase 1: Zero-spill combine into u_scratch_ref [tok_tile_eff, 4096]
        amax_u_128 = jnp.zeros((tok_tile_eff, LANE), dtype=jnp.float32)
        use_c16_half = (
            envs.SGLANG_TPU_MUSE_KERNEL_D_T64_C16.get()
            and tok_tile_eff % 32 == 0
        )
        if fuse_fp8_p1_q4k:
            u_sc_fused = _combine_fp8_quant_phase1(
                buf_2x_ref,
                slot,
                w_vmem_ref,
                u_fp8_scratch_ref,
            )
        elif fuse_fp8_p1_blk512:
            u_sc_vreg_list = _combine_fp8_quant_blk512_phase1(
                buf_2x_ref,
                slot,
                w_vmem_ref,
                u_fp8_scratch_ref,
            )
        elif in_buf_is_fp8 and not eff_mxu_combine:
            track_fp8_amax = fp8_unpool and not use_blk_fp8_unpool
            amax_fp8 = _combine_fp8_phase1(
                buf_2x_ref,
                slot,
                w_vmem_ref,
                u_scratch_ref,
                track_amax=track_fp8_amax,
            )
            if track_fp8_amax:
                amax_u_128 = amax_fp8
        elif fuse_mxu_blk512_q16:
            u_sc_vreg_list = _combine_mxu_blk512_fp8_phase1(
                buf_2x_ref,
                slot,
                w_vmem_ref,
                u_fp8_scratch_ref,
            )
        elif fuse_mxu_p1_q4k:
            u_sc_fused = _combine_mxu_quant_q4k_phase1(
                buf_2x_ref,
                slot,
                w_vmem_ref,
                u_fp8_scratch_ref,
                f8_relayout_ref,
            )
        elif eff_mxu_combine:
            track_mxu_amax = fp8_unpool and not use_blk_fp8_unpool
            amax_mxu = _combine_mxu_phase1(
                buf_2x_ref,
                slot,
                w_vmem_ref,
                u_scratch_ref,
                track_amax=track_mxu_amax,
            )
            if track_mxu_amax:
                amax_u_128 = amax_mxu
        elif use_c16_half:
            w_tok = w_vmem_ref[:, :topk].reshape(tok_tile_eff, topk, 1, 1)
            for h_t in range(tok_tile_eff // 32):
                r0, r1 = h_t * 32, (h_t + 1) * 32
                m0, m1 = r0 * topk, r1 * topk
                w_h = w_tok[r0:r1]
                for c_blk in range(2):
                    c0, c1 = c_blk * 16, (c_blk + 1) * 16
                    vals_sub = _scrub_vals(
                        buf_2x_ref[slot, m0:m1, c0:c1, :].reshape(
                            32, topk, 16, lanes
                        )
                    )
                    u_sub = jnp.sum(vals_sub * w_h, axis=1).reshape(32, 16 * lanes)
                    u_scratch_ref[r0:r1, c0 * lanes : c1 * lanes] = u_sub
            if fp8_unpool and not use_blk_fp8_unpool:
                for c_blk in range(4):
                    u0, u1 = c_blk * 1024, (c_blk + 1) * 1024
                    amax_u_128 = jnp.maximum(
                        amax_u_128,
                        vpu_tree_max_128(
                            jnp.abs(u_scratch_ref[:, u0:u1].astype(jnp.float32))
                        ),
                    )
        else:
            w_tok = w_vmem_ref[:, :topk].reshape(tok_tile_eff, topk, 1, 1)
            for c_blk in range(n2_cols // t64_c_step):
                c0, c1 = c_blk * t64_c_step, (c_blk + 1) * t64_c_step
                vals_sub = _scrub_vals(
                    buf_2x_ref[slot, :, c0:c1, :].reshape(
                        tok_tile_eff, topk, t64_c_step, lanes
                    )
                )
                u_sub = jnp.sum(vals_sub * w_tok, axis=1).reshape(
                    tok_tile_eff, t64_c_step * lanes
                )
                u_scratch_ref[:, c0 * lanes : c1 * lanes] = u_sub
                if fp8_unpool:
                    amax_u_128 = jnp.maximum(
                        amax_u_128, vpu_tree_max_128(jnp.abs(u_sub.astype(jnp.float32)))
                    )

        if use_blk_fp8_unpool:
            if not (fuse_mxu_blk512_q16 or fuse_fp8_p1_blk512):
                for kb in range(num_fp8_kb):
                    k0, k1 = kb * eff_fp8_qbs, (kb + 1) * eff_fp8_qbs
                    u_q, sc_b = _quantize_row_blk512_fp8(
                        u_scratch_ref[:, k0:k1]
                    )
                    u_fp8_scratch_ref[:, k0:k1] = u_q
                    u_sc_blk_ref[kb, :, :] = jnp.broadcast_to(
                        sc_b, (tok_tile_eff, LANE)
                    )
            u_sc = None
        elif fuse_fp8_p1_q4k or fuse_mxu_p1_q4k:
            u_sc = u_sc_fused
        elif fp8_unpool:
            row_amax_u = jnp.max(amax_u_128, axis=1, keepdims=True)
            u_sc = row_amax_u * jnp.float32(1.0 / 448.0)
            u_sc = jnp.where(row_amax_u == 0, jnp.zeros_like(u_sc), u_sc)
            inv_u_sc = jnp.where(
                row_amax_u == 0,
                jnp.zeros_like(row_amax_u),
                jnp.float32(448.0) / jnp.maximum(row_amax_u, jnp.float32(1e-30)),
            )
            for c_blk in range(4):
                u0, u1 = c_blk * 1024, (c_blk + 1) * 1024
                u_fp8_scratch_ref[:, u0:u1] = jnp.clip(
                    u_scratch_ref[:, u0:u1].astype(jnp.float32) * inv_u_sc,
                    -448.0,
                    448.0,
                ).astype(jnp.float8_e4m3fn)
        else:
            u_sc = None

        # Phase 2: Pipelined 4-slab wunpool dot + post_feedforward_layernorm (scale_input=True) variance
        # Temporarily store fw_sub in new_stream_out_ref[:, gn0:gn1] to save 2-4 MiB VMEM!
        if eff_salu_ovlp and not d_fast_dma:
            @pl.when(step == 0)
            def _wait_w_all_k():
                for sw_i in range(num_slabs):
                    pltpu.make_async_copy(
                        src_ref=w_cache_ref.at[sw_i],
                        dst_ref=w_cache_ref.at[sw_i],
                        sem=w_sem_ref.at[sw_i],
                    ).wait()

        if use_out_async and not stream_bf16_out:
            @pl.when(step > 0)
            def _wait_prev_out_f32():
                _prev_or0 = (jnp.maximum(step - 1, 0) + out_tile_off) * tok_tile_eff if out_tile_off else jnp.maximum(step - 1, 0) * tok_tile_eff
                if use_out_split_p3:
                    for _bi in range(out_n_sems):
                        _rb0 = _bi * _p3_rb_top
                        pltpu.make_async_copy(
                            src_ref=out_vmem_ref.at[pl.ds(_rb0, _p3_rb_top), :],
                            dst_ref=new_stream_out_ref.at[pl.ds(_prev_or0 + _rb0, _p3_rb_top), :],
                            sem=out_dma_sem.at[_bi],
                        ).wait()
                else:
                    pltpu.make_async_copy(
                        src_ref=out_vmem_ref,
                        dst_ref=new_stream_out_ref.at[pl.ds(_prev_or0, tok_tile_eff), :],
                        sem=out_dma_sem,
                    ).wait()
        t_per_slab_k = tok_tile_eff // num_slabs
        p2_sub_n = (
            slab_w
            if use_d_w6_fast
            else (
                2048
                if (
                    t64_sub_n == 512
                    and not loop_slabs
                    and tok_tile_eff == 128
                    and not use_blk_fp8_unpool
                    and not emit_fp8_attn_in
                    and not emit_static_fp8_attn_in
                    and d_fast_dma
                    and slab_w >= 2048
                    and slab_w % 2048 == 0
                    and chunk_size >= 3072
                )
                else t64_sub_n
            )
        )
        if p2_sub_n > slab_w:
            p2_sub_n = slab_w
        subs_per_slab = slab_w // p2_sub_n
        sq_ffn_128 = jnp.zeros((tok_tile_eff, LANE), dtype=jnp.float32)
        if d_fuse_p34:
            s_aa_128 = jnp.zeros((tok_tile_eff, LANE), dtype=jnp.float32)
            s_ab_128 = jnp.zeros((tok_tile_eff, LANE), dtype=jnp.float32)
            s_bb_128 = jnp.zeros((tok_tile_eff, LANE), dtype=jnp.float32)
        u_sc_hoisted = (
            u_sc_vreg_list
            if (fuse_mxu_blk512_q16 or fuse_fp8_p1_blk512)
            else (
                [
                    u_sc_blk_ref[kb, :, 0:1].astype(jnp.bfloat16)
                    for kb in range(num_fp8_kb)
                ]
                if use_blk_fp8_unpool
                else None
            )
        )
        for s in range(num_slabs):
            if not eff_salu_ovlp or d_fast_dma:
                @pl.when(step == 0)
                def _wait_w_slab(s=s):
                    pltpu.make_async_copy(
                        src_ref=w_cache_ref.at[s],
                        dst_ref=w_cache_ref.at[s],
                        sem=w_sem_ref.at[s],
                    ).wait()

            s_col0 = s * slab_w
            for sub in range(subs_per_slab):
                cn0, cn1 = sub * p2_sub_n, (sub + 1) * p2_sub_n
                gn0, gn1 = s_col0 + cn0, s_col0 + cn1
                w_sc_sub = vecs_ref[0:1, gn0:gn1]
                if use_blk_fp8_unpool:
                    acc = None
                    for kb in range(num_fp8_kb):
                        k0, k1 = kb * eff_fp8_qbs, (kb + 1) * eff_fp8_qbs
                        _term = (
                            jnp.dot(
                                u_fp8_scratch_ref[:, k0:k1],
                                w_cache_ref[s, k0:k1, cn0:cn1],
                                preferred_element_type=jnp.float32,
                            ).astype(jnp.bfloat16)
                            * u_sc_hoisted[kb]
                        )
                        acc = _term if acc is None else acc + _term
                    # Exact Muse Spark rounding: ((u @ wunpool) * scale).to(bf16).to(f32)
                    y_sub = (acc * w_sc_sub.astype(jnp.bfloat16)).astype(jnp.float32)
                else:
                    acc = jnp.dot(
                        u_fp8_scratch_ref[:, :] if fp8_unpool else u_scratch_ref[:, :],
                        w_cache_ref[s, :, cn0:cn1],
                        preferred_element_type=jnp.float32,
                    )
                    sc_prod = (u_sc * w_sc_sub) if fp8_unpool else w_sc_sub
                    # Exact Muse Spark rounding: ((u @ wunpool) * scale).to(bf16).to(f32)
                    y_sub = (acc * sc_prod).astype(jnp.bfloat16).astype(jnp.float32)
                # post_feedforward_layernorm has scale_input=True: multiply by gain before variance!
                fw_sub = y_sub * vecs_ref[1:2, gn0:gn1]
                fw_buf_ref[:, gn0:gn1] = fw_sub
                if p2_sub_n > 512:
                    for k2 in range(0, p2_sub_n, 512):
                        fw_k = fw_sub[:, k2 : k2 + 512]
                        sq_ffn_128 = sq_ffn_128 + vpu_tree_sum_128(fw_k * fw_k)
                else:
                    sq_ffn_128 = sq_ffn_128 + vpu_tree_sum_128(fw_sub * fw_sub)
                if d_fuse_p34:
                    smid_sub = stream_mid_ref[:, gn0:gn1]
                    if smid_is_bf16:
                        smid_sub = smid_sub.astype(jnp.float32)
                    a_smid = vecs_ref[2:3, gn0:gn1] * smid_sub
                    b_fw = vecs_ref[3:4, gn0:gn1] * fw_sub
                    s_aa_128 = s_aa_128 + vpu_tree_sum_128(a_smid * a_smid)
                    s_ab_128 = s_ab_128 + vpu_tree_sum_128(a_smid * b_fw)
                    s_bb_128 = s_bb_128 + vpu_tree_sum_128(b_fw * b_fw)
                if eff_salu_ovlp and use_d_w6_fast and (tok_tile_eff % (num_slabs * subs_per_slab) == 0):
                    _tot_subs = num_slabs * subs_per_slab
                    _t_per_sub = tok_tile_eff // _tot_subs
                    _sub_idx = s * subs_per_slab + sub
                    @pl.when(step + 1 < num_steps)
                    def _prefetch_next_sub(_sub_idx=_sub_idx, _t_per_sub=_t_per_sub):
                        _start_step_range(
                            step + 1,
                            1 - slot,
                            _sub_idx * _t_per_sub,
                            (_sub_idx + 1) * _t_per_sub,
                        )
            if eff_salu_ovlp and not (use_d_w6_fast and (tok_tile_eff % (num_slabs * subs_per_slab) == 0)):
                @pl.when(step + 1 < num_steps)
                def _prefetch_next_slab(s=s):
                    _start_step_range(
                        step + 1,
                        1 - slot,
                        s * t_per_slab_k,
                        (s + 1) * t_per_slab_k,
                    )

        inv_rms_ffn = jax.lax.rsqrt(
            jnp.sum(sq_ffn_128, axis=1, keepdims=True) * jnp.float32(inv_h)
            + jnp.float32(post_norm_eps)
        )

        if d_fuse_p34:
            sum_aa = jnp.sum(s_aa_128, axis=1, keepdims=True)
            sum_ab = jnp.sum(s_ab_128, axis=1, keepdims=True)
            sum_bb = jnp.sum(s_bb_128, axis=1, keepdims=True)
            sq_next_row = jnp.maximum(
                jnp.float32(0.0),
                sum_aa
                + jnp.float32(2.0) * inv_rms_ffn * sum_ab
                + (inv_rms_ffn * inv_rms_ffn) * sum_bb,
            )
            inv_rms_next = jax.lax.rsqrt(
                sq_next_row * jnp.float32(inv_h) + jnp.float32(rms_eps)
            )
            inv_rms_next_eff = (
                inv_rms_next * jnp.float32(32.0)
                if emit_static_fp8_attn_in
                else inv_rms_next
            )
            out_dt = jnp.float8_e4m3fn if emit_static_fp8_attn_in else jnp.bfloat16
            p_step = 256
            for c0 in range(0, h_dim, p_step):
                c1 = c0 + p_step
                fw_s = fw_buf_ref[:, c0:c1]
                branch_s = (
                    (fw_s * inv_rms_ffn).astype(jnp.bfloat16).astype(jnp.float32)
                )
                smid_c = stream_mid_ref[:, c0:c1]
                if smid_is_bf16:
                    smid_c = smid_c.astype(jnp.float32)
                new_s = (
                    vecs_ref[2:3, c0:c1] * smid_c
                    + vecs_ref[3:4, c0:c1] * branch_s
                )
                new_stream_out_ref[:, c0:c1] = (
                    new_s.astype(jnp.bfloat16) if stream_bf16_out else new_s
                )
                scaled_next = new_s * inv_rms_next_eff * vecs_ref[4:5, c0:c1]
                if emit_static_fp8_attn_in:
                    scaled_next = jnp.clip(scaled_next, -448.0, 448.0)
                next_in_out_ref[:, c0:c1] = scaled_next.astype(out_dt)
        else:
            # Phase 3: Gated residual + next_layer.input_layernorm variance (+ algebraic amax) in a single sweep.
            # Sub-tile 128-row fast tiles into 64-row blocks to halve Phase 3/4 live VREG pressure (0-ULP).
            p_step = 256 if d_fast_dma else slab_w
            p34_r_blk = (
                64
                if (
                    tok_tile_eff == 128
                    and d_fast_dma
                    and (use_blk_fp8_unpool or not emit_static_fp8_attn_in)
                )
                else tok_tile_eff
            )
            p3_rb, p3_step = _p3_rb_top, _p3_step_top
            if use_smid_async and not use_smid_split_p3:
                _smid_r0 = (step + tile_off) * tok_tile_eff if tile_off else step * tok_tile_eff
                pltpu.make_async_copy(
                    src_ref=stream_mid_ref.at[pl.ds(_smid_r0, tok_tile_eff), :],
                    dst_ref=smid_vmem_ref,
                    sem=smid_dma_sem,
                ).wait()
            if use_out_async and stream_bf16_out and not use_out_split_p3:
                @pl.when(step > 0)
                def _wait_prev_out_bf16():
                    _prev_or0 = (jnp.maximum(step - 1, 0) + out_tile_off) * tok_tile_eff if out_tile_off else jnp.maximum(step - 1, 0) * tok_tile_eff
                    pltpu.make_async_copy(
                        src_ref=out_vmem_ref,
                        dst_ref=new_stream_out_ref.at[pl.ds(_prev_or0, tok_tile_eff), :],
                        sem=out_dma_sem,
                    ).wait()
            smid_eff_ref = smid_vmem_ref if use_smid_async else stream_mid_ref
            out_eff_ref = out_vmem_ref if use_out_async else new_stream_out_ref
            _out_r0_p3 = (step + out_tile_off) * tok_tile_eff if out_tile_off else step * tok_tile_eff
            sq_parts = []
            amax_parts = []
            for _p3_bi, rb0 in enumerate(range(0, tok_tile_eff, p3_rb)):
                rb1 = rb0 + p3_rb
                if use_smid_split_p3:
                    _smid_r0_p3 = (step + tile_off) * tok_tile_eff if tile_off else step * tok_tile_eff
                    pltpu.make_async_copy(
                        src_ref=stream_mid_ref.at[pl.ds(_smid_r0_p3 + rb0, p3_rb), :],
                        dst_ref=smid_vmem_ref.at[pl.ds(rb0, p3_rb), :],
                        sem=smid_dma_sem.at[_p3_bi],
                    ).wait()
                if use_out_split_p3 and stream_bf16_out:
                    @pl.when(step > 0)
                    def _wait_prev_out_bf16_blk(_p3_bi=_p3_bi, rb0=rb0):
                        _prev_or0 = (jnp.maximum(step - 1, 0) + out_tile_off) * tok_tile_eff if out_tile_off else jnp.maximum(step - 1, 0) * tok_tile_eff
                        pltpu.make_async_copy(
                            src_ref=out_vmem_ref.at[pl.ds(rb0, p3_rb), :],
                            dst_ref=new_stream_out_ref.at[pl.ds(_prev_or0 + rb0, p3_rb), :],
                            sem=out_dma_sem.at[_p3_bi],
                        ).wait()
                ir_r = inv_rms_ffn[rb0:rb1, :]
                sq_acc_r = _Tree2048Acc(p3_rb, min(p_step, p3_step))
                amax_r = (
                    jnp.zeros((p3_rb, LANE), dtype=jnp.float32)
                    if emit_fp8_attn_in
                    else None
                )
                for c0 in range(0, h_dim, p3_step):
                    c1 = c0 + p3_step
                    fw_s = fw_buf_ref[rb0:rb1, c0:c1]
                    branch_s = (
                        (fw_s * ir_r).astype(jnp.bfloat16).astype(jnp.float32)
                    )
                    smid_c = smid_eff_ref[rb0:rb1, c0:c1]
                    if smid_is_bf16:
                        smid_c = smid_c.astype(jnp.float32)
                    new_s = (
                        vecs_ref[2:3, c0:c1] * smid_c
                        + vecs_ref[3:4, c0:c1] * branch_s
                    )
                    if stream_bf16_out:
                        out_eff_ref[rb0:rb1, c0:c1] = new_s.astype(jnp.bfloat16)
                        fw_buf_ref[rb0:rb1, c0:c1] = new_s
                    else:
                        out_eff_ref[rb0:rb1, c0:c1] = new_s
                    if p3_step > p_step:
                        for k2 in range(0, p3_step, p_step):
                            ns_k = new_s[:, k2 : k2 + p_step]
                            sq_acc_r.add(ns_k * ns_k)
                    else:
                        sq_acc_r.add(new_s * new_s)
                    if emit_fp8_attn_in:
                        unscaled_next = new_s * vecs_ref[4:5, c0:c1]
                        amax_r = jnp.maximum(
                            amax_r, vpu_tree_max_128(jnp.abs(unscaled_next))
                        )
                if use_out_split_p3:
                    pltpu.make_async_copy(
                        src_ref=out_vmem_ref.at[pl.ds(rb0, p3_rb), :],
                        dst_ref=new_stream_out_ref.at[pl.ds(_out_r0_p3 + rb0, p3_rb), :],
                        sem=out_dma_sem.at[_p3_bi],
                    ).start()
                if use_smid_split_p3:
                    @pl.when(step + 1 < num_steps)
                    def _pf_next_smid_p3_blk(_p3_bi=_p3_bi, rb0=rb0):
                        _smid_nr0 = (step + 1 + tile_off) * tok_tile_eff if tile_off else (step + 1) * tok_tile_eff
                        pltpu.make_async_copy(
                            src_ref=stream_mid_ref.at[pl.ds(_smid_nr0 + rb0, p3_rb), :],
                            dst_ref=smid_vmem_ref.at[pl.ds(rb0, p3_rb), :],
                            sem=smid_dma_sem.at[_p3_bi],
                        ).start()
                sq_parts.append(sq_acc_r.finish())
                if emit_fp8_attn_in:
                    amax_parts.append(amax_r)

            sq_next_128 = (
                sq_parts[0]
                if len(sq_parts) == 1
                else jnp.concatenate(sq_parts, axis=0)
            )
            if emit_fp8_attn_in:
                amax_next_128 = (
                    amax_parts[0]
                    if len(amax_parts) == 1
                    else jnp.concatenate(amax_parts, axis=0)
                )

            if use_smid_async and not use_smid_split_p3:
                @pl.when(step + 1 < num_steps)
                def _pf_next_smid_post_p3():
                    _smid_nr0 = (step + 1 + tile_off) * tok_tile_eff if tile_off else (step + 1) * tok_tile_eff
                    pltpu.make_async_copy(
                        src_ref=stream_mid_ref.at[pl.ds(_smid_nr0, tok_tile_eff), :],
                        dst_ref=smid_vmem_ref,
                        sem=smid_dma_sem,
                    ).start()
            if use_out_async and not use_out_split_p3:
                _out_r0 = (step + out_tile_off) * tok_tile_eff if out_tile_off else step * tok_tile_eff
                pltpu.make_async_copy(
                    src_ref=out_vmem_ref,
                    dst_ref=new_stream_out_ref.at[pl.ds(_out_r0, tok_tile_eff), :],
                    sem=out_dma_sem,
                ).start()
            if use_next_async and not use_next_split_p4:
                @pl.when(step > 0)
                def _wait_prev_next():
                    _prev_nr0 = (jnp.maximum(step - 1, 0) + next_tile_off) * tok_tile_eff if next_tile_off else jnp.maximum(step - 1, 0) * tok_tile_eff
                    pltpu.make_async_copy(
                        src_ref=next_vmem_ref,
                        dst_ref=next_in_out_ref.at[pl.ds(_prev_nr0, tok_tile_eff), :],
                        sem=next_dma_sem,
                    ).wait()
            next_eff_ref = next_vmem_ref if use_next_async else next_in_out_ref
            inv_rms_next = jax.lax.rsqrt(
                jnp.sum(sq_next_128, axis=1, keepdims=True) * jnp.float32(inv_h)
                + jnp.float32(rms_eps)
            )

            if emit_fp8_attn_in:
                row_amax_unscaled = jnp.max(amax_next_128, axis=1, keepdims=True)
                inv_q_sc = jnp.where(
                    row_amax_unscaled == 0,
                    jnp.zeros_like(row_amax_unscaled),
                    jnp.float32(448.0)
                    / jnp.maximum(row_amax_unscaled, jnp.float32(1e-30)),
                )
                eff_row_sc = (row_amax_unscaled * inv_rms_next) * jnp.float32(
                    1.0 / 448.0
                )
                s_scaled = jnp.clip(eff_row_sc * jnp.float32(8.0), 0.0, 448.0)
                s_hi_f8 = s_scaled.astype(jnp.float8_e4m3fn)
                s_hi_f32 = s_hi_f8.astype(jnp.float32)
                s_lo_f8 = jnp.clip(
                    (s_scaled - s_hi_f32) * jnp.float32(16.0), -448.0, 448.0
                ).astype(jnp.float8_e4m3fn)
                lane = jax.lax.broadcasted_iota(jnp.int32, (tok_tile_eff, LANE), 1)
                next_in_out_ref[:, h_dim : h_dim + LANE] = jnp.where(
                    lane < 64,
                    jnp.broadcast_to(s_hi_f8, (tok_tile_eff, LANE)),
                    jnp.broadcast_to(s_lo_f8, (tok_tile_eff, LANE)),
                )
                for rb0 in range(0, tok_tile_eff, p34_r_blk):
                    rb1 = rb0 + p34_r_blk
                    iq_r = inv_q_sc[rb0:rb1, :]
                    for c0 in range(0, h_dim, p_step):
                        c1 = c0 + p_step
                        new_s = fw_buf_ref[rb0:rb1, c0:c1]
                        next_in_out_ref[rb0:rb1, c0:c1] = jnp.clip(
                            new_s * vecs_ref[4:5, c0:c1] * iq_r, -448.0, 448.0
                        ).astype(jnp.float8_e4m3fn)
            elif emit_static_fp8_attn_in:
                inv_rms_next_s32 = inv_rms_next * jnp.float32(32.0)
                p4_r_blk = p4_r_blk_top
                p4_step = _p4_step_override if _p4_step_override is not None else (1024 if (tok_tile_eff == 128 and d_fast_dma) else p_step)
                _next_r0_p4 = (step + next_tile_off) * tok_tile_eff if next_tile_off else step * tok_tile_eff
                for _p4_bi, rb0 in enumerate(range(0, tok_tile_eff, p4_r_blk)):
                    rb1 = rb0 + p4_r_blk
                    if use_next_split_p4:
                        @pl.when(step > 0)
                        def _wait_prev_next_sfp8(_p4_bi=_p4_bi, rb0=rb0):
                            _prev_nr0 = (jnp.maximum(step - 1, 0) + next_tile_off) * tok_tile_eff if next_tile_off else jnp.maximum(step - 1, 0) * tok_tile_eff
                            pltpu.make_async_copy(
                                src_ref=next_vmem_ref.at[pl.ds(rb0, p4_r_blk), :],
                                dst_ref=next_in_out_ref.at[pl.ds(_prev_nr0 + rb0, p4_r_blk), :],
                                sem=next_dma_sem.at[_p4_bi],
                            ).wait()
                    ir_n = inv_rms_next_s32[rb0:rb1, :]
                    for c0 in range(0, h_dim, p4_step):
                        c1 = c0 + p4_step
                        new_s = fw_buf_ref[rb0:rb1, c0:c1]
                        next_eff_ref[rb0:rb1, c0:c1] = jnp.clip(
                            new_s * ir_n * vecs_ref[4:5, c0:c1],
                            -448.0,
                            448.0,
                        ).astype(jnp.float8_e4m3fn)
                    if use_next_split_p4:
                        pltpu.make_async_copy(
                            src_ref=next_vmem_ref.at[pl.ds(rb0, p4_r_blk), :],
                            dst_ref=next_in_out_ref.at[pl.ds(_next_r0_p4 + rb0, p4_r_blk), :],
                            sem=next_dma_sem.at[_p4_bi],
                        ).start()
            else:
                p4_r_blk = p4_r_blk_top
                p4_step = _p4_step_override if _p4_step_override is not None else (1024 if (tok_tile_eff == 128 and d_fast_dma) else p_step)
                _next_r0_p4 = (step + next_tile_off) * tok_tile_eff if next_tile_off else step * tok_tile_eff
                for _p4_bi, rb0 in enumerate(range(0, tok_tile_eff, p4_r_blk)):
                    rb1 = rb0 + p4_r_blk
                    if use_next_split_p4:
                        @pl.when(step > 0)
                        def _wait_prev_next_bf16(_p4_bi=_p4_bi, rb0=rb0):
                            _prev_nr0 = (jnp.maximum(step - 1, 0) + next_tile_off) * tok_tile_eff if next_tile_off else jnp.maximum(step - 1, 0) * tok_tile_eff
                            pltpu.make_async_copy(
                                src_ref=next_vmem_ref.at[pl.ds(rb0, p4_r_blk), :],
                                dst_ref=next_in_out_ref.at[pl.ds(_prev_nr0 + rb0, p4_r_blk), :],
                                sem=next_dma_sem.at[_p4_bi],
                            ).wait()
                    ir_n = inv_rms_next[rb0:rb1, :]
                    for c0 in range(0, h_dim, p4_step):
                        c1 = c0 + p4_step
                        new_s = fw_buf_ref[rb0:rb1, c0:c1]
                        next_eff_ref[rb0:rb1, c0:c1] = (
                            new_s * ir_n * vecs_ref[4:5, c0:c1]
                        ).astype(jnp.bfloat16)
                    if use_next_split_p4:
                        pltpu.make_async_copy(
                            src_ref=next_vmem_ref.at[pl.ds(rb0, p4_r_blk), :],
                            dst_ref=next_in_out_ref.at[pl.ds(_next_r0_p4 + rb0, p4_r_blk), :],
                            sem=next_dma_sem.at[_p4_bi],
                        ).start()
            if use_next_async and not use_next_split_p4:
                _next_r0 = (step + next_tile_off) * tok_tile_eff if next_tile_off else step * tok_tile_eff
                pltpu.make_async_copy(
                    src_ref=next_vmem_ref,
                    dst_ref=next_in_out_ref.at[pl.ds(_next_r0, tok_tile_eff), :],
                    sem=next_dma_sem,
                ).start()
            if use_out_async or use_next_async:
                @pl.when(step == num_steps - 1)
                def _wait_last_async_outs():
                    if use_out_async:
                        _out_r0 = (step + out_tile_off) * tok_tile_eff if out_tile_off else step * tok_tile_eff
                        if use_out_split_p3:
                            for _bi in range(out_n_sems):
                                _rb0 = _bi * _p3_rb_top
                                pltpu.make_async_copy(
                                    src_ref=out_vmem_ref.at[pl.ds(_rb0, _p3_rb_top), :],
                                    dst_ref=new_stream_out_ref.at[pl.ds(_out_r0 + _rb0, _p3_rb_top), :],
                                    sem=out_dma_sem.at[_bi],
                                ).wait()
                        else:
                            pltpu.make_async_copy(
                                src_ref=out_vmem_ref,
                                dst_ref=new_stream_out_ref.at[pl.ds(_out_r0, tok_tile_eff), :],
                                sem=out_dma_sem,
                            ).wait()
                    if use_next_async:
                        _next_r0 = (step + next_tile_off) * tok_tile_eff if next_tile_off else step * tok_tile_eff
                        if use_next_split_p4:
                            for _bi in range(next_n_sems):
                                _rb0 = _bi * p4_r_blk_top
                                pltpu.make_async_copy(
                                    src_ref=next_vmem_ref.at[pl.ds(_rb0, p4_r_blk_top), :],
                                    dst_ref=next_in_out_ref.at[pl.ds(_next_r0 + _rb0, p4_r_blk_top), :],
                                    sem=next_dma_sem.at[_bi],
                                ).wait()
                        else:
                            pltpu.make_async_copy(
                                src_ref=next_vmem_ref,
                                dst_ref=next_in_out_ref.at[pl.ds(_next_r0, tok_tile_eff), :],
                                sem=next_dma_sem,
                            ).wait()

    u_fp8_rows = tok_tile_eff if fp8_unpool else 8
    base_n_4s = 6 + len(wu_sp_args)
    extra_in_list, extra_spec, aliases = [], [], {}
    if stream_out is not None:
        aliases[base_n_4s + len(extra_in_list)] = 0
        extra_in_list.append(stream_out)
        extra_spec.append(pl.BlockSpec(memory_space=pltpu.HBM))
    if next_in_out is not None:
        aliases[base_n_4s + len(extra_in_list)] = 1
        extra_in_list.append(next_in_out)
        extra_spec.append(pl.BlockSpec(memory_space=pltpu.HBM))
    n_extra_4s = len(extra_in_list)
    if use_wu_stack:
        kernel = lambda inv_r, wu_ir, *r: _d_4slab_kernel(  # noqa: E731
            inv_r, *r[:5], *r[5 + n_extra_4s :], wu_idx_ref=wu_ir
        )
    else:
        kernel = (
            (lambda *r: _d_4slab_kernel(*r[:6], *r[6 + n_extra_4s :]))
            if n_extra_4s
            else _d_4slab_kernel
        )
    extra_in = tuple(extra_in_list)
    next_out_map = (
        out_tok_map
        if (out_total_rows is not None or next_in_out is not None)
        else (lambda i, *_: (i, 0))
    )
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((eff_out_total_rows, h_dim), stream_out_dtype),
            jax.ShapeDtypeStruct((eff_next_out_rows, next_in_cols), next_in_dtype),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 + len(wu_sp_args),
            grid=(num_steps,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(
                    (tok_tile_eff // 16 if use_wpack else tok_tile_eff, LANE), tok_map
                ),
                (
                    pl.BlockSpec(memory_space=pltpu.HBM)
                    if use_smid_async
                    else pl.BlockSpec((tok_tile_eff, h_dim), tok_map)
                ),
                pl.BlockSpec((8, h_dim), lambda i, *_: (0, 0)),
                *extra_spec,
            ],
            out_specs=[
                (
                    pl.BlockSpec(memory_space=pltpu.HBM)
                    if use_out_async
                    else pl.BlockSpec((tok_tile_eff, h_dim), out_tok_map)
                ),
                (
                    pl.BlockSpec(memory_space=pltpu.HBM)
                    if use_next_async
                    else pl.BlockSpec((tok_tile_eff, next_in_cols), next_out_map)
                ),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, tok_tile_eff * topk, n2_cols, lanes), in_buf_dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM(
                    (8, LANE)
                    if (fuse_mxu_blk512_q16 or fuse_fp8_p1_q4k or fuse_fp8_p1_blk512 or fuse_mxu_p1_q4k)
                    else (tok_tile_eff, he_dim),
                    jnp.bfloat16,
                ),
                pltpu.VMEM((u_fp8_rows, he_dim), jnp.float8_e4m3fn),
                *(
                    [
                        pltpu.VMEM(
                            (8, LANE)
                            if (fuse_mxu_blk512_q16 or fuse_fp8_p1_blk512)
                            else (num_fp8_kb, tok_tile_eff, LANE),
                            jnp.float32,
                        )
                    ]
                    if use_blk_fp8_unpool
                    else []
                ),
                pltpu.VMEM((num_slabs, he_dim, slab_w), jnp.float8_e4m3fn),
                pltpu.SemaphoreType.DMA((num_slabs,)),
                *(
                    [pltpu.VMEM((tok_tile_eff, h_dim), jnp.float32)]
                    if stream_bf16_out
                    else []
                ),
                *(
                    [
                        pltpu.VMEM((tok_tile_eff, h_dim), stream_shard_mid.dtype),
                        pltpu.SemaphoreType.DMA((smid_n_sems,) if use_smid_split_p3 else ()),
                    ]
                    if use_smid_async
                    else []
                ),
                *(
                    [
                        pltpu.VMEM((tok_tile_eff, h_dim), stream_out_dtype),
                        pltpu.SemaphoreType.DMA((out_n_sems,) if use_out_split_p3 else ()),
                    ]
                    if use_out_async
                    else []
                ),
                *(
                    [
                        pltpu.VMEM((tok_tile_eff, next_in_cols), next_in_dtype),
                        pltpu.SemaphoreType.DMA((next_n_sems,) if use_next_split_p4 else ()),
                    ]
                    if use_next_async
                    else []
                ),
                *(
                    [pltpu.VMEM((128, 4096), jnp.float8_e4m3fn)]
                    if use_u32_p1_relayout
                    else []
                ),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=63 * 1024 * 1024,
        ),
        name=(
            f"pallas_d_combine_unpool_4slab_t{tok_tile_eff}"
            + (f"_c{t64_c_step}" if t64_c_step != 8 else "")
            + (
                "_c16h"
                if (
                    envs.SGLANG_TPU_MUSE_KERNEL_D_T64_C16.get()
                    and tok_tile_eff % 32 == 0
                )
                else ""
            )
            + ("_so" if (use_salu_overlap and tok_tile_eff % num_slabs == 0) else "")
            + (f"_sn{t64_sub_n}" if t64_sub_n != 512 else "")
            + (f"_fp8q{eff_fp8_qbs}" if eff_fp8_qbs > 0 else "")
            + (f"_do{eff_d_opt}" if eff_d_opt else "")
            + (("_mxuc" if scrub_mxu_nan else "_mxuc_ns") if eff_mxu_combine else "")
            + (
                "_fp1q4k"
                if fuse_fp8_p1_q4k
                else ("_fp1q512" if fuse_fp8_p1_blk512 else "")
            )
            + ("_sbf16" if stream_bf16_out else "")
        ),
        input_output_aliases=aliases,
    )(
        inv_perm_c.reshape(-1),
        *wu_sp_args,
        out_buf_3d,
        wunpool_fp8,
        w_pad,
        stream_shard_mid,
        vecs_8x8192,
        *extra_in,
    )


def _tc_combine_bf16_4chunk(
    out_buf_3d: jax.Array,
    inv_perm_c: jax.Array,
    local_topk_weights: jax.Array,
    *,
    tok_tile: int = 128,
) -> jax.Array:
    """Zero-spill 4-chunk _tc_combine_bf16 producing u_bf16 [chunk_size, 4096]."""
    chunk_size, topk = inv_perm_c.shape
    n2_cols, lanes = out_buf_3d.shape[1], out_buf_3d.shape[2]
    in_buf_dtype = out_buf_3d.dtype
    hidden_size = n2_cols * lanes
    tok_tile_eff = min(tok_tile, chunk_size)
    num_steps = chunk_size // tok_tile_eff
    w_pad = jnp.pad(local_topk_weights.astype(jnp.bfloat16), ((0, 0), (0, LANE - topk)))

    def _kernel(inv_perm_ref, src_hbm_ref, w_vmem_ref, out_ref, buf_2x_ref, sem_2x_ref):
        step = pl.program_id(0)

        def _start_step(s, slot):
            base_tok = s * tok_tile_eff
            for t in range(tok_tile_eff):
                tok = base_tok + t
                dst_base = t * topk
                idx_base = tok * topk
                idx8 = [inv_perm_ref[idx_base + k] for k in range(topk)]
                for k in range(topk):
                    pltpu.make_async_copy(
                        src_ref=src_hbm_ref.at[pl.ds(idx8[k], 1), :, :],
                        dst_ref=buf_2x_ref.at[slot, pl.ds(dst_base + k, 1), :, :],
                        sem=sem_2x_ref.at[slot],
                    ).start()

        def _wait_step(slot):
            pltpu.make_async_copy(
                src_ref=buf_2x_ref.at[slot],
                dst_ref=buf_2x_ref.at[slot],
                sem=sem_2x_ref.at[slot],
            ).wait()

        @pl.when(step == 0)
        def _():
            _start_step(0, 0)

        @pl.when(step + 1 < num_steps)
        def _():
            _start_step(step + 1, 1 - (step % 2))

        slot = step % 2
        _wait_step(slot)
        w_tok = w_vmem_ref[:, :topk].reshape(tok_tile_eff, topk, 1, 1)
        for c_blk in range(n2_cols // 8):
            c0, c1 = c_blk * 8, (c_blk + 1) * 8
            vals_sub = buf_2x_ref[slot, :, c0:c1, :].reshape(
                tok_tile_eff, topk, 8, lanes
            )
            if jnp.dtype(in_buf_dtype) != jnp.bfloat16:
                vals_sub = vals_sub.astype(jnp.bfloat16)
            out_ref[:, c0 * lanes : c1 * lanes] = jnp.sum(
                vals_sub * w_tok, axis=1
            ).reshape(tok_tile_eff, 8 * lanes)

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((chunk_size, hidden_size), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_steps,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((tok_tile_eff, LANE), lambda i, *_: (i, 0)),
            ],
            out_specs=pl.BlockSpec((tok_tile_eff, hidden_size), lambda i, *_: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, tok_tile_eff * topk, n2_cols, lanes), in_buf_dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        name=f"tc_combine_bf16_4chunk_t{tok_tile_eff}",
    )(inv_perm_c.reshape(-1), out_buf_3d, w_pad)


def pallas_combine_unpool_residual_nextnorm_nstream(
    out_buf_3d: jax.Array,
    inv_perm_c: jax.Array,
    local_topk_weights: jax.Array,
    stream_shard_mid: jax.Array,
    wunpool_fp8: jax.Array,
    wunpool_scale: jax.Array,
    post_ffn_norm_w: jax.Array,
    alpha_ffn: jax.Array,
    beta_ffn: jax.Array,
    next_input_norm_w: jax.Array,
    *,
    m_pass: int = 128,
    bn: int = 1024,
    fp8_unpool: bool = False,
    post_norm_eps: float = 1e-8,
    rms_eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """Design D2 (N-Streamed wunpool_fp8): 4-chunk combine -> LHS-resident N-streamed unpool+norms."""
    u_bf16 = _tc_combine_bf16_4chunk(out_buf_3d, inv_perm_c, local_topk_weights)
    t_rows, he_dim = u_bf16.shape
    w_k, h_dim = wunpool_fp8.shape
    assert he_dim == w_k == 4096 and h_dim == 8192
    in_buf_dtype = out_buf_3d.dtype
    in_buf_is_fp8 = jnp.dtype(in_buf_dtype) == jnp.float8_e4m3fn
    if in_buf_is_fp8:
        from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
            resolve_static_fp8_rs_scale,
        )

        _abs_sfp8, _ = resolve_static_fp8_rs_scale(
            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS.get()
        )
        if _abs_sfp8 > 0.0:
            local_topk_weights = (
                local_topk_weights.astype(jnp.float32) * jnp.float32(1.0 / _abs_sfp8)
            ).astype(local_topk_weights.dtype)
    m_tile = min(m_pass, t_rows)
    assert t_rows % m_tile == 0 and m_tile % LANE == 0

    vecs_8x8192 = prepare_d_static_inputs(
        wunpool_scale, post_ffn_norm_w, alpha_ffn, beta_ffn, next_input_norm_w
    )
    num_m = t_rows // m_tile
    num_n = h_dim // bn
    vecs_3d = vecs_8x8192.reshape(8, num_n, bn).swapaxes(0, 1)
    sub_m = LANE
    sub_n = 512
    inv_h = 1.0 / float(h_dim)

    def _unpool_nstream_kernel(
        u_in_ref,
        w_fp8_ref,
        stream_mid_ref,
        vecs_ref,
        new_stream_out_ref,
        next_in_out_ref,
        fw_scratch_ref,
        sq_scratch_ref,
        u_fp8_scratch_ref,
        u_sc_scratch_ref,
    ):
        n_idx = pl.program_id(1)

        @pl.when(n_idx == 0)
        def _init_sq():
            sq_scratch_ref[:, :] = jnp.zeros((m_tile, LANE), dtype=jnp.float32)
            if fp8_unpool:
                for rb in range(m_tile // sub_m):
                    r0, r1 = rb * sub_m, (rb + 1) * sub_m
                    amax_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
                    for c_blk in range(4):
                        u0, u1 = c_blk * 1024, (c_blk + 1) * 1024
                        amax_128 = jnp.maximum(
                            amax_128,
                            vpu_tree_max_128(
                                jnp.abs(u_in_ref[r0:r1, u0:u1].astype(jnp.float32))
                            ),
                        )
                    row_amax_u = jnp.max(amax_128, axis=1, keepdims=True)
                    u_sc = jnp.where(
                        row_amax_u == 0,
                        jnp.zeros_like(row_amax_u),
                        row_amax_u * jnp.float32(1.0 / 448.0),
                    )
                    inv_u_sc = jnp.where(
                        row_amax_u == 0,
                        jnp.zeros_like(row_amax_u),
                        jnp.float32(448.0)
                        / jnp.maximum(row_amax_u, jnp.float32(1e-30)),
                    )
                    u_sc_scratch_ref[r0:r1, :] = jnp.broadcast_to(u_sc, (sub_m, LANE))
                    for c_blk in range(4):
                        u0, u1 = c_blk * 1024, (c_blk + 1) * 1024
                        u_fp8_scratch_ref[r0:r1, u0:u1] = jnp.clip(
                            u_in_ref[r0:r1, u0:u1].astype(jnp.float32) * inv_u_sc,
                            -448.0,
                            448.0,
                        ).astype(jnp.float8_e4m3fn)

        for rb in range(m_tile // sub_m):
            r0, r1 = rb * sub_m, (rb + 1) * sub_m
            sq_acc = sq_scratch_ref[r0:r1, :]
            lhs_r = u_fp8_scratch_ref[r0:r1, :] if fp8_unpool else u_in_ref[r0:r1, :]
            u_sc_r = u_sc_scratch_ref[r0:r1, 0:1] if fp8_unpool else None
            for nb in range(bn // sub_n):
                cn0, cn1 = nb * sub_n, (nb + 1) * sub_n
                acc = jnp.dot(
                    lhs_r,
                    w_fp8_ref[:, cn0:cn1],
                    preferred_element_type=jnp.float32,
                )
                w_sc_sub = vecs_ref[n_idx, 0:1, cn0:cn1]
                sc_prod = (u_sc_r * w_sc_sub) if fp8_unpool else w_sc_sub
                y_sub = (acc * sc_prod).astype(jnp.bfloat16).astype(jnp.float32)
                fw_sub = y_sub * vecs_ref[n_idx, 1:2, cn0:cn1]
                fw_scratch_ref[n_idx, r0:r1, cn0:cn1] = fw_sub
                sq_acc = sq_acc + vpu_tree_sum_128(fw_sub * fw_sub)
            sq_scratch_ref[r0:r1, :] = sq_acc

        @pl.when(n_idx == num_n - 1)
        def _epilogue():
            for rb in range(m_tile // sub_m):
                r0, r1 = rb * sub_m, (rb + 1) * sub_m
                inv_rms_ffn = jax.lax.rsqrt(
                    jnp.sum(sq_scratch_ref[r0:r1, :], axis=1, keepdims=True)
                    * jnp.float32(inv_h)
                    + jnp.float32(post_norm_eps)
                )
                sq_next_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
                for s in range(num_n):
                    c0, c1 = s * bn, (s + 1) * bn
                    fw_s = fw_scratch_ref[s, r0:r1, :]
                    branch_s = (
                        (fw_s * inv_rms_ffn).astype(jnp.bfloat16).astype(jnp.float32)
                    )
                    new_s = (
                        vecs_ref[s, 2:3, :] * stream_mid_ref[r0:r1, c0:c1]
                        + vecs_ref[s, 3:4, :] * branch_s
                    )
                    new_stream_out_ref[r0:r1, c0:c1] = new_s
                    sq_next_128 = sq_next_128 + vpu_tree_sum_128(new_s * new_s)

                inv_rms_next = jax.lax.rsqrt(
                    jnp.sum(sq_next_128, axis=1, keepdims=True) * jnp.float32(inv_h)
                    + jnp.float32(rms_eps)
                )
                for s in range(num_n):
                    c0, c1 = s * bn, (s + 1) * bn
                    new_s = new_stream_out_ref[r0:r1, c0:c1]
                    next_in_out_ref[r0:r1, c0:c1] = (
                        new_s * inv_rms_next * vecs_ref[s, 4:5, :]
                    ).astype(jnp.bfloat16)

    u_fp8_rows = m_tile if fp8_unpool else 8
    return pl.pallas_call(
        _unpool_nstream_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((t_rows, h_dim), jnp.float32),
            jax.ShapeDtypeStruct((t_rows, h_dim), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_m, num_n),
            in_specs=[
                pl.BlockSpec((m_tile, he_dim), lambda m, n: (m, 0)),
                pl.BlockSpec((he_dim, bn), lambda m, n: (0, n)),
                pl.BlockSpec((m_tile, h_dim), lambda m, n: (m, 0)),
                pl.BlockSpec((num_n, 8, bn), lambda m, n: (0, 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((m_tile, h_dim), lambda m, n: (m, 0)),
                pl.BlockSpec((m_tile, h_dim), lambda m, n: (m, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((num_n, m_tile, bn), jnp.float32),
                pltpu.VMEM((m_tile, LANE), jnp.float32),
                pltpu.VMEM((u_fp8_rows, he_dim), jnp.float8_e4m3fn),
                pltpu.VMEM((u_fp8_rows, LANE), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            disable_bounds_checks=True,
            vmem_limit_bytes=62 * 1024 * 1024,
        ),
        name=f"pallas_d_unpool_nstream_m{m_tile}_bn{bn}",
    )(u_bf16, wunpool_fp8, stream_shard_mid, vecs_3d)
