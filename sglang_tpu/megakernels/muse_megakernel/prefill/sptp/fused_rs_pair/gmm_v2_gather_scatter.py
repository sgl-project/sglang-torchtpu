# SPDX-License-Identifier: Apache-2.0
"""The pair kernel's GMM tile body: fused_rs's inner_kernel plus row-scaled e4m3 LHS, e4m3 fp4
codes, and per-group staging stores of the scatter output."""

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.moe.pallas.fused_rs import gmm_v2_gather_scatter as _frs
from sglang_tpu.moe.pallas.fused_rs.gmm_v2_gather_scatter import (
    _LIBTPU_WORKAROUND_FOR_ONLINE_QUANT_SCALE,
    GmmConfigs,
    MetadataRef,
    WeightsRef,
    apply_act_fn,
)


@dataclasses.dataclass(frozen=True)
class InputConfigs(_frs.InputConfigs):
    # lhs only: one quant scale per row over the whole tile K (EP gmm_v2 style).
    row_scale: bool = False
    # rhs only, fp4 with the block scale applied after each block's dot: the fp4 codes go
    # to the MXU as e4m3 (exact) instead of bf16, half the weight pushes.
    e4m3_codes: bool = False


def _frs_scope(name: str):
    """Inner detail-trace span (MUSE_MK_TRACE >= 2, read at trace time); a no-op otherwise.

    The spans fence the schedule (dequant and matmul stop overlapping) and push the kernel
    past the instruction-memory cliff (37k -> 68k bundles, 7x slower), so level 1 leaves
    them out.
    """
    return contextlib.nullcontext()


def inner_kernel(
    # In
    tiled_lhs_ref: jax.Array,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_k]
    tiled_rhs_ref: WeightsRef,  # [tile_k, tile_n]
    # Out
    tiled_out_ref: jax.Array,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n] or [tile_m, tile_n] in scatter_mode
    # Scratch
    partial_out_ref: jax.Array,  # [size_lhs_sublane, partial_out_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
    gs_gate_ref=None,
    gs_up_ref=None,
    scatter_mode: bool = False,
    _k_id: int | None = None,
    _num_k: int | None = None,
    _gm_id: int | None = None,
    _n_id: int | None = None,
    skip_row_mask: bool = False,
    prequant_row_scale: jax.Array | None = None,
    stage_ref: jax.Ref | None = None,
):
    """Inner kernel invoked by emit_pipeline to perform matmul.

    tiled_lhs_ref and tiled_out_ref points to rows [m_start:m_end] of lhs and out.
    Additionally, m_start and m_end does not have to align with tile boundaries
    [m_offset:m_offset+tile_m]. Therefore, rows [m_offset:m_start] and
    [m_end:m_offset+tile_m] of tiled_lhs_ref and tiled_out_ref will contain
    invalid data and needs to be masked out.

    Args:
        tiled_lhs_ref: Contains value lhs[m_start:m_end, k_start:k_end]
        tiled_rhs_ref: Contains value rhs[g_id, k_start:k_end, n_start:n_end].
          where g_id is the group associated with lhs[m_start:m_end, :]
        tiled_out_ref: Contains value out[m_start:m_end, n_start:n_end]
        partial_out_ref: Contains last size_lhs_sublane rows of the previous
          output. Will be initialized to zero if this is first tile for grid[n_id,
          :, :].
        acc_ref: Reference to the accumulator.
        metadata_ref: Reference to the metadata.
        cfgs: GmmConfigs.
    """
    # Do not feed an unquantized LHS directly into MXU with a quantized RHS:
    # that mixed-dtype matmul has produced numerically wrong TPU results
    # (~70% cos-sim vs. truth). The quantized RHS path below avoids that in
    # both supported cases: W4A8/W8A8 online-quantizes LHS before matmul,
    # while W4A16 promotes/dequantizes RHS to bf16 before matmul.
    # Small FP4 RHS scale blocks are folded into RHS and requantized to the
    # LHS quant dtype before matmul so their per-block scales are not dropped.
    _resolved_gm_id = pl.program_id(0) if _gm_id is None else _gm_id

    def _to_bf16(w):
        return w.astype(jnp.bfloat16)

    def _matmul(is_first_k_step: bool, is_last_k_step: bool):
        mxu_size = pltpu.get_tpu_info().mxu_column_size
        num_lanes = pltpu.get_tpu_info().num_lanes
        valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
        packing = cfgs.rhs_cfgs.packing
        tiled_lhs = tiled_lhs_ref.reshape(-1, cfgs.tiles.tile_k)[...]
        tiled_rhs = tiled_rhs_ref.get_weight()
        if packing > 1:
            tiled_rhs = pltpu.bitcast(tiled_rhs, cfgs.rhs_cfgs.quant_dtype)
        rhs_tile_n = tiled_rhs.shape[-1]

        num_quant_blocks_per_tile_k = cfgs.num_quant_blocks_per_tile_k

        def _get_rhs_block(start_k, end_k, start_n, end_n):
            return tiled_rhs[start_k:end_k, start_n:end_n]

        def _load_scale_16(b0, start_n, end_n):
            rhs_scale = tiled_rhs_ref.get_scale()
            if rhs_scale.ndim == 2:
                scale = rhs_scale[b0 : b0 + 16, start_n:end_n]
            else:
                scale = rhs_scale[..., b0 : b0 + 16, 0, start_n:end_n]
            if scale.dtype == jnp.float8_e4m3fn:
                scale = scale.astype(jnp.float32)
            return scale

        def _valid_m_mask(shape):
            gm_id = _resolved_gm_id
            m_start = metadata_ref.gm_id_to_m_offset[gm_id]
            m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
            m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane
            m_start_local = m_start - m_offset
            m_end_local = m_end - m_offset
            iota = lax.broadcasted_iota(jnp.int32, shape, 0)
            return jnp.logical_and(m_start_local <= iota, iota < m_end_local)

        def _get_scale_slice(b_id, start_n, end_n):
            rhs_scale = tiled_rhs_ref.get_scale()
            if rhs_scale.ndim == 2:
                # Compact [num_quant_blocks, n] tile (fused-RS 3D scale layout).
                scale = rhs_scale[b_id : b_id + 1, start_n:end_n]
            else:
                scale = rhs_scale[..., b_id, :, start_n:end_n]
            # e4m3 block scales (NVFP4 with separate globals) widen on use.
            if scale.dtype == jnp.float8_e4m3fn:
                scale = scale.astype(jnp.float32)
            return scale

        def _online_quantize(block, axis, quant_dtype):
            if jnp.issubdtype(quant_dtype, jnp.floating):
                dtype_max = float(jnp.finfo(quant_dtype).max)
            else:
                dtype_max = float(jnp.iinfo(quant_dtype).max)

            block_f32 = block.astype(jnp.float32)
            amax = jnp.max(jnp.abs(block_f32), axis=axis, keepdims=True)
            amax_safe = jnp.where(amax == 0, jnp.ones_like(amax), amax)
            block_q = (block_f32 / amax_safe * dtype_max).astype(quant_dtype)
            block_scale = amax / dtype_max

            if _LIBTPU_WORKAROUND_FOR_ONLINE_QUANT_SCALE:
                # This is a noop to workaround libtpu bug in 0.0.46 and 0.0.47 that causes
                # "block_scale = amax / dtype_max" to be recomputed per use, which
                # leads to performance regression. The hack is to route the block scale
                # through a select, which breaks the pattern to prevent XLA from
                # rematerializing.
                # TODO: Remove once the issue gets resolved in libtpu version > 0.0.47
                # (likely 0.0.48).
                block_scale = jnp.where(
                    amax == 0, jnp.zeros_like(block_scale), block_scale
                )
            return block_q, block_scale

        if is_last_k_step and valid_k != 0:
            mask_rhs = lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, 0) < valid_k
            tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)
            mask_lhs = lax.broadcasted_iota(jnp.int32, tiled_lhs.shape, 1) < valid_k
            tiled_lhs = jnp.where(mask_lhs, tiled_lhs, 0)

        if cfgs.rhs_cfgs.quant_dtype is None:
            # Unquantized RHS matmul path.
            acc_list = []
            rhs_qbs = cfgs.rhs_cfgs.quant_block_size
            for start_n in range(0, rhs_tile_n, mxu_size):
                end_n = min(rhs_tile_n, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((cfgs.tiles.tile_m, col_size), dtype=acc_ref.dtype)
                for b_id in range(num_quant_blocks_per_tile_k):
                    k_start = b_id * rhs_qbs
                    k_end = (b_id + 1) * rhs_qbs
                    partial_result = jnp.matmul(
                        tiled_lhs[:, k_start:k_end],
                        tiled_rhs[k_start:k_end, start_n:end_n],
                        preferred_element_type=jnp.float32,
                    )
                    if cfgs.rhs_cfgs.has_scale:
                        rhs_scale_slice = _get_scale_slice(b_id, start_n, end_n)
                        partial_result *= rhs_scale_slice
                    acc_n = acc_n + partial_result
                acc_list.append(acc_n.astype(acc_ref.dtype))
            acc = jnp.concatenate(acc_list, axis=1)
        else:
            # Quantized RHS path. When one stored RHS scale covers a full LHS
            # quant block, apply it after matmul. Otherwise fold the per-slice
            # RHS scales into RHS before matmul so small scale blocks are not
            # dropped. Online quantization avoids reciprocal scales; zero
            # blocks use amax_safe=1 and scale=0.
            q_block_size: int | None = cfgs.lhs_cfgs.quant_block_size
            fp8_activation_quant = cfgs.lhs_cfgs.quant_dtype is not None
            rhs_qbs = cfgs.rhs_cfgs.quant_block_size
            rhs_scale_matches_lhs_block = (
                rhs_qbs >= q_block_size and rhs_qbs % q_block_size == 0
            )
            apply_rhs_scale_after_matmul = cfgs.rhs_cfgs.has_scale and (
                rhs_scale_matches_lhs_block
            )
            row_scale = cfgs.lhs_cfgs.row_scale
            if row_scale:
                if not (is_first_k_step and is_last_k_step):
                    raise ValueError("row-scaled lhs needs the whole K in one tile")
                if prequant_row_scale is not None:
                    # Caller supplied already-quantized FP8 LHS and its [tile_m, num_lanes]
                    # f32 per-row scale (all lanes identical); skip online quantization.
                    lhs_src = tiled_lhs
                    row_s = prequant_row_scale.astype(acc_ref.dtype)
                else:
                    # Quantize in f32 with 440.0 safe headroom (1.8% below e4m3fn max 448.0)
                    # and clamp to [-q_max, q_max] so e4m3fn never overflows to NaN.
                    # Computing abs/max in bf16 is exact and halves VREG pressure.
                    q_max = float(jnp.finfo(cfgs.lhs_cfgs.quant_dtype).max)
                    row_amax = jnp.max(
                        jnp.abs(tiled_lhs), axis=1, keepdims=True
                    ).astype(jnp.float32)
                    row_s = row_amax / q_max
                    row_s_inv = jnp.where(
                        row_amax == 0,
                        0.0,
                        q_max / jnp.where(row_amax == 0, 1.0, row_amax),
                    )
                    lhs_src = jnp.clip(
                        tiled_lhs.astype(jnp.float32) * row_s_inv, -q_max, q_max
                    ).astype(cfgs.lhs_cfgs.quant_dtype)
            else:
                lhs_src = tiled_lhs

            def _row_rescale(acc_n, r0: int = 0, r1: int | None = None):
                if not row_scale:
                    return acc_n
                rs = row_s if (r0 == 0 and r1 is None) else row_s[r0:r1]
                if rs.shape[1] == num_lanes and acc_n.shape[1] % num_lanes == 0:
                    reps = acc_n.shape[1] // num_lanes
                    scale = rs if reps == 1 else jnp.concatenate([rs] * reps, axis=1)
                elif rs.shape[1] == 1:
                    scale = rs
                else:
                    scale = rs[:, :1]
                return acc_n * scale.astype(acc_n.dtype)

            # Without n outer loop, result of quantized matmul becomes available only
            # at the last iteration of the loop. This means [tile_m, tile_n] value
            # needs to be stored until the last iteration. By adding n outer loop,
            # result of [tile_m, mxu_size] becomes available at the end of every k
            # inner loop which can be used to pipeline subsequent VPU or VST ops with
            # MXU ops for the next [tile_m, mxu_size].
            acc_list = []
            moe_kperm = False

            def _quant_col_step(block_lhs, start_k, end_k, start_n, end_n):
                # KPERM weights read through the 16-contiguous-K scale arms are silently wrong.
                if (
                    moe_kperm
                    and cfgs.rhs_cfgs.has_scale
                    and rhs_qbs == 16
                    and (apply_rhs_scale_after_matmul or (end_k - start_k) % 256)
                ):
                    raise NotImplementedError(
                        "MUSE_PF_MOE_KPERM (KPERM-layout NVFP4 experts) needs 256-multiple "
                        f"K steps with scales folded before the matmul; got K step "
                        f"{end_k - start_k}, tile_k {cfgs.tiles.tile_k}, lhs block "
                        f"{q_block_size}. Check MUSE_FUSED_RS_W4A16_KBLOCK or unset "
                        "SGLANG_TPU_MUSE_MK_KPERM."
                    )
                _w_scope = _frs_scope("frs_w_dequant")
                _w_scope.__enter__()
                block_rhs = _get_rhs_block(start_k, end_k, start_n, end_n)
                folded_fp4_to_fp8 = (
                    row_scale
                    and not moe_kperm
                    and cfgs.rhs_cfgs.has_scale
                    and not apply_rhs_scale_after_matmul
                    and block_rhs.dtype == jnp.float4_e2m1fn
                    and start_k % rhs_qbs == 0
                    and end_k % rhs_qbs == 0
                )
                lhs_scale = None
                rhs_online_scale = None
                if folded_fp4_to_fp8:
                    # Fold block-256 FP4 scales into per-column e4m3fn weights using
                    # only the tiny per-block (1, col_size) scale slices: since
                    # |fp4| <= 6.0, col_scale = max_b(|s_b|) * (6.0 / 440.0) bounds
                    # |w_fp4 * (s_b / col_scale)| strictly below 448.0 (zero overflow/NaN,
                    # zero clip, 1 FP8xFP8 dot over all of K instead of K/256 dots/VPOPs).
                    b_start = start_k // rhs_qbs
                    b_end = end_k // rhs_qbs
                    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
                    # 440.0 leaves ~1.8% headroom below e4m3fn max (448.0) for bf16 rounding.
                    e4m3_safe_target = 440.0
                    rhs_scale_ndim = tiled_rhs_ref.get_scale().ndim
                    if b_end - b_start == 16 and rhs_scale_ndim <= 3:
                        # Single vectorized [16, col_size] scale load & column-wise amax
                        # across the 16 K=256 blocks (K=4096) instead of 16 separate
                        # (1, col_size) slices and a manual reduction tree.
                        scales16 = _load_scale_16(b_start, start_n, end_n).astype(
                            jnp.float32
                        )
                        s_amax = jnp.max(jnp.abs(scales16), axis=0, keepdims=True)
                        rhs_online_scale = s_amax * (fp4_max / e4m3_safe_target)
                        safe_amax = jnp.where(s_amax == 0, 1.0, s_amax)
                        inv_col = jnp.where(
                            s_amax == 0,
                            0.0,
                            (e4m3_safe_target / fp4_max) / safe_amax,
                        )
                        scaled16 = (scales16 * inv_col).astype(jnp.bfloat16)
                        fp8_slices = [
                            (
                                _to_bf16(block_rhs[i * rhs_qbs : (i + 1) * rhs_qbs])
                                * scaled16[i : i + 1]
                            ).astype(cfgs.lhs_cfgs.quant_dtype)
                            for i in range(16)
                        ]
                    else:
                        scales_list = [
                            _get_scale_slice(b_id, start_n, end_n).astype(jnp.float32)
                            for b_id in range(b_start, b_end)
                        ]
                        # Balanced tree reduction keeps (1, col_size) slices legal in Mosaic
                        # even when n_blocks=2 (GMM2) and avoids sublane shuffles.
                        cur = [jnp.abs(s) for s in scales_list]
                        while len(cur) > 1:
                            nxt = [
                                jnp.maximum(cur[j], cur[j + 1])
                                for j in range(0, len(cur) - 1, 2)
                            ]
                            if len(cur) % 2:
                                nxt.append(cur[-1])
                            cur = nxt
                        s_amax = cur[0]
                        rhs_online_scale = s_amax * (fp4_max / e4m3_safe_target)
                        safe_amax = jnp.where(s_amax == 0, 1.0, s_amax)
                        inv_col = jnp.where(
                            s_amax == 0,
                            0.0,
                            (e4m3_safe_target / fp4_max) / safe_amax,
                        )
                        fp8_slices = [
                            (
                                _to_bf16(block_rhs[i * rhs_qbs : (i + 1) * rhs_qbs])
                                * (scales_list[i] * inv_col).astype(jnp.bfloat16)
                            ).astype(cfgs.lhs_cfgs.quant_dtype)
                            for i in range(b_end - b_start)
                        ]
                    block_rhs_for_matmul = (
                        fp8_slices[0]
                        if len(fp8_slices) == 1
                        else jnp.concatenate(fp8_slices, axis=0)
                    )
                    block_lhs_for_matmul = block_lhs
                else:
                    if cfgs.rhs_cfgs.has_scale and not apply_rhs_scale_after_matmul:
                        if moe_kperm and rhs_qbs == 16 and (end_k - start_k) % 256 == 0:
                            w_bf16 = _to_bf16(block_rhs)
                            parts = []
                            for kb in range((end_k - start_k) // 256):
                                b0 = (start_k + kb * 256) // 16
                                sb = _load_scale_16(b0, start_n, end_n).astype(
                                    jnp.bfloat16
                                )
                                base_r = kb * 256
                                parts.append(
                                    w_bf16[base_r : base_r + 256]
                                    * jnp.tile(sb, (16, 1))
                                )
                            block_rhs_for_quant = (
                                parts[0]
                                if len(parts) == 1
                                else jnp.concatenate(parts, axis=0)
                            )
                        else:
                            scaled_rhs_slices = []
                            rhs_k_start = start_k
                            while rhs_k_start < end_k:
                                b_id = rhs_k_start // rhs_qbs
                                rhs_k_end = min((b_id + 1) * rhs_qbs, end_k)
                                local_k_start = rhs_k_start - start_k
                                local_k_end = rhs_k_end - start_k
                                rhs_scale_slice = _get_scale_slice(b_id, start_n, end_n)
                                block_rhs_slice = block_rhs[local_k_start:local_k_end]
                                scaled_rhs_slice = _to_bf16(
                                    block_rhs_slice
                                ) * rhs_scale_slice.astype(jnp.bfloat16)
                                scaled_rhs_slices.append(scaled_rhs_slice)
                                rhs_k_start = rhs_k_end
                            block_rhs_for_quant = jnp.concatenate(
                                scaled_rhs_slices, axis=0
                            )
                    elif cfgs.rhs_cfgs.e4m3_codes:
                        if (
                            not apply_rhs_scale_after_matmul
                            or block_rhs.dtype != jnp.float4_e2m1fn
                        ):
                            raise ValueError(
                                "e4m3_codes needs fp4 weights with the scale applied after the dot"
                            )
                        block_rhs_for_quant = block_rhs.astype(jnp.float8_e4m3fn)
                    elif row_scale:
                        block_rhs_for_quant = block_rhs
                    else:
                        block_rhs_for_quant = _to_bf16(block_rhs)

                    if row_scale:
                        block_lhs_for_matmul = block_lhs
                        if cfgs.rhs_cfgs.has_scale and not apply_rhs_scale_after_matmul:
                            block_rhs_for_matmul, rhs_online_scale = _online_quantize(
                                block_rhs_for_quant,
                                axis=0,
                                quant_dtype=cfgs.lhs_cfgs.quant_dtype,
                            )
                        else:
                            block_rhs_for_matmul = (
                                block_rhs_for_quant
                                if cfgs.rhs_cfgs.e4m3_codes
                                else block_rhs
                            )
                            rhs_online_scale = None
                    elif fp8_activation_quant:
                        block_lhs_for_matmul, lhs_scale = _online_quantize(
                            block_lhs, axis=1, quant_dtype=cfgs.lhs_cfgs.quant_dtype
                        )
                        if cfgs.rhs_cfgs.has_scale and not apply_rhs_scale_after_matmul:
                            # Fold small RHS scale blocks into RHS first, then
                            # requantize to the activation quant dtype so
                            # matmul uses fp8 x fp8.
                            block_rhs_for_matmul, rhs_online_scale = _online_quantize(
                                block_rhs_for_quant,
                                axis=0,
                                quant_dtype=cfgs.lhs_cfgs.quant_dtype,
                            )
                        else:
                            block_rhs_for_matmul = block_rhs
                            rhs_online_scale = None
                    else:
                        block_lhs_for_matmul = block_lhs.astype(jnp.bfloat16)
                        block_rhs_for_matmul = block_rhs_for_quant

                _w_scope.__exit__(None, None, None)
                with _frs_scope("frs_mxu"):
                    block_acc = jnp.matmul(
                        block_lhs_for_matmul,
                        block_rhs_for_matmul,
                        preferred_element_type=jnp.float32,
                    ).astype(acc_ref.dtype)

                if fp8_activation_quant:
                    if lhs_scale is not None:
                        block_acc *= lhs_scale.astype(acc_ref.dtype)
                    if rhs_online_scale is not None:
                        block_acc *= rhs_online_scale.astype(acc_ref.dtype)

                if apply_rhs_scale_after_matmul:
                    b_id = start_k // rhs_qbs
                    rhs_scale_slice = _get_scale_slice(b_id, start_n, end_n)
                    block_acc *= rhs_scale_slice.astype(acc_ref.dtype)

                return block_acc

            if (
                scatter_mode
                and len(tiled_out_ref.shape) == 3
                and is_first_k_step
                and is_last_k_step
                and cfgs.fuse_act is None
                and not cfgs.rhs_cfgs.has_bias
            ):
                sls_out = pltpu.get_tpu_info().get_sublane_tiling(tiled_out_ref.dtype)
                cols_per_grp = sls_out * num_lanes
                if rhs_tile_n % cols_per_grp == 0 and cols_per_grp % mxu_size == 0:
                    mask_col = (
                        None
                        if skip_row_mask
                        else _valid_m_mask((cfgs.tiles.tile_m, mxu_size))
                    )
                    has_gs = cfgs.rhs_cfgs.has_scale and gs_gate_ref is not None
                    _gid = (
                        metadata_ref.gm_id_to_group_id[_resolved_gm_id] if has_gs else 0
                    )
                    gs_2 = gs_gate_ref[_gid].astype(acc_ref.dtype) if has_gs else None
                    # Sharing LHS across n_grp=8 accumulators overflows VREGs when
                    # e4m3_codes runs multiple K-steps per column block.
                    share_lhs = (
                        q_block_size < cfgs.tiles.tile_k
                        and not cfgs.rhs_cfgs.e4m3_codes
                    )
                    grp_cols = cols_per_grp
                    if cols_per_grp % grp_cols or grp_cols % mxu_size:
                        raise ValueError(
                            f"stage group of {grp_cols} columns must divide {cols_per_grp}"
                            f" and be a multiple of {mxu_size}"
                        )
                    grp_blks = grp_cols // num_lanes
                    # f32 rows relayout as (8, 128) tiles and pack after (same values)
                    grp_dtype = tiled_out_ref.dtype
                    n_grp = grp_cols // mxu_size
                    use_stage = stage_ref is not None and not share_lhs
                    if use_stage:
                        if stage_ref.dtype != grp_dtype:
                            raise ValueError(
                                f"stage_ref dtype {stage_ref.dtype} != {grp_dtype}"
                            )
                        if stage_ref.shape != (cfgs.tiles.tile_m, grp_cols):
                            raise ValueError(
                                f"stage_ref shape {stage_ref.shape} != "
                                f"{(cfgs.tiles.tile_m, grp_cols)}"
                            )
                    for g_col in range(0, rhs_tile_n, grp_cols):
                        if share_lhs:
                            assert not use_stage
                            accs = [
                                jnp.zeros(
                                    (cfgs.tiles.tile_m, mxu_size), dtype=acc_ref.dtype
                                )
                                for _ in range(n_grp)
                            ]
                            for start_k in range(0, cfgs.tiles.tile_k, q_block_size):
                                end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)
                                block_lhs = lhs_src[:, start_k:end_k]
                                for c in range(n_grp):
                                    sn = g_col + c * mxu_size
                                    accs[c] += _quant_col_step(
                                        block_lhs, start_k, end_k, sn, sn + mxu_size
                                    )
                            _e_scope = _frs_scope("frs_epilogue")
                            _e_scope.__enter__()
                            grp_outs = []
                            for acc_n in accs:
                                acc_n = _row_rescale(acc_n)
                                if gs_2 is not None:
                                    acc_n *= gs_2
                                grp_outs.append(
                                    (
                                        acc_n
                                        if mask_col is None
                                        else jnp.where(mask_col, acc_n, 0)
                                    ).astype(grp_dtype)
                                )
                        else:
                            grp_outs = []
                            for c_idx, start_n in enumerate(
                                range(g_col, g_col + grp_cols, mxu_size)
                            ):
                                if q_block_size >= cfgs.tiles.tile_k:
                                    acc_n = _quant_col_step(
                                        lhs_src[:, 0 : cfgs.tiles.tile_k],
                                        0,
                                        cfgs.tiles.tile_k,
                                        start_n,
                                        start_n + mxu_size,
                                    ).astype(acc_ref.dtype)
                                else:
                                    acc_n = None
                                    for start_k in range(
                                        0, cfgs.tiles.tile_k, q_block_size
                                    ):
                                        end_k = min(
                                            cfgs.tiles.tile_k, start_k + q_block_size
                                        )
                                        part = _quant_col_step(
                                            lhs_src[:, start_k:end_k],
                                            start_k,
                                            end_k,
                                            start_n,
                                            start_n + mxu_size,
                                        )
                                        acc_n = (
                                            part.astype(acc_ref.dtype)
                                            if acc_n is None
                                            else (acc_n + part)
                                        )
                                acc_n = _row_rescale(acc_n)
                                if gs_2 is not None:
                                    acc_n *= gs_2
                                out_blk = (
                                    acc_n
                                    if mask_col is None
                                    else jnp.where(mask_col, acc_n, 0)
                                ).astype(grp_dtype)
                                if use_stage:
                                    # Stage each mxu_size-wide block directly to 2D VMEM so
                                    # column outputs do not accumulate live in VREGs across
                                    # the 2048-column group.
                                    stage_ref[:, pl.ds(c_idx * mxu_size, mxu_size)] = (
                                        out_blk
                                    )
                                else:
                                    grp_outs.append(out_blk)
                        g_blk = g_col // num_lanes
                        if use_stage:
                            # Relayout 2D [tile_m, grp_cols] -> 3D [tile_m, grp_blks, 128]
                            # in 32-row strips so VREG pressure stays bounded during the
                            # epilogue without spilling.
                            row_strip = (
                                32
                                if cfgs.tiles.tile_m >= 32
                                and cfgs.tiles.tile_m % 32 == 0
                                else cfgs.tiles.tile_m
                            )
                            with _frs_scope("frs_epilogue"):
                                for r0 in range(0, cfgs.tiles.tile_m, row_strip):
                                    rs = pl.ds(r0, row_strip)
                                    tiled_out_ref[rs, pl.ds(g_blk, grp_blks), :] = (
                                        stage_ref[rs, :].reshape(
                                            row_strip, grp_blks, num_lanes
                                        )
                                    )
                        else:
                            with (
                                contextlib.nullcontext()
                                if share_lhs
                                else _frs_scope("frs_epilogue")
                            ):
                                grp_val = jnp.concatenate(grp_outs, axis=1).reshape(
                                    cfgs.tiles.tile_m, grp_blks, num_lanes
                                )
                                if grp_dtype != tiled_out_ref.dtype:
                                    grp_val = grp_val.astype(tiled_out_ref.dtype)
                                tiled_out_ref[:, pl.ds(g_blk, grp_blks), :] = grp_val
                        if share_lhs:
                            _e_scope.__exit__(None, None, None)
                    return

            if (
                scatter_mode
                and len(tiled_out_ref.shape) == 2
                and is_first_k_step
                and is_last_k_step
                and cfgs.fuse_act == "silu"
                and not cfgs.rhs_cfgs.has_bias
                and rhs_tile_n % (2 * mxu_size) == 0
            ):
                # Stream GMM1 in (gate, up) mxu_size-column pairs so only 2 accumulator
                # blocks are live instead of rhs_tile_n // mxu_size (halves peak VREG
                # pressure and shares each 256-K LHS block across gate and up).
                half_n = rhs_tile_n // 2
                mask_col = (
                    None
                    if skip_row_mask
                    else _valid_m_mask((cfgs.tiles.tile_m, mxu_size))
                )
                has_gs = cfgs.rhs_cfgs.has_scale and gs_gate_ref is not None
                _gid = metadata_ref.gm_id_to_group_id[_resolved_gm_id] if has_gs else 0
                gs_g = gs_gate_ref[_gid].astype(acc_ref.dtype) if has_gs else None
                gs_u = gs_up_ref[_gid].astype(acc_ref.dtype) if has_gs else None
                for start_n in range(0, half_n, mxu_size):
                    end_n = start_n + mxu_size
                    if q_block_size >= cfgs.tiles.tile_k:
                        # Single K-step covers all of K: finish gate_c before starting
                        # up_c so zero accumulators are live during gate_c and only 1
                        # during up_c (no K-loop accumulator carry spills).
                        lhs_full = lhs_src[:, 0 : cfgs.tiles.tile_k]
                        gate_c = _row_rescale(
                            _quant_col_step(
                                lhs_full, 0, cfgs.tiles.tile_k, start_n, end_n
                            )
                        )
                        up_c = _row_rescale(
                            _quant_col_step(
                                lhs_full,
                                0,
                                cfgs.tiles.tile_k,
                                half_n + start_n,
                                half_n + end_n,
                            )
                        )
                    else:
                        # Finish gate_c's K-loop before allocating up_c so only 1
                        # [tile_m, mxu_size] f32 accumulator is live during gate_c
                        # (avoids register spills on 128-row e4m3_codes tiles).
                        gate_c = jnp.zeros(
                            (cfgs.tiles.tile_m, mxu_size), dtype=acc_ref.dtype
                        )
                        for start_k in range(0, cfgs.tiles.tile_k, q_block_size):
                            end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)
                            gate_c += _quant_col_step(
                                lhs_src[:, start_k:end_k],
                                start_k,
                                end_k,
                                start_n,
                                end_n,
                            )
                        gate_c = _row_rescale(gate_c)
                        up_c = jnp.zeros(
                            (cfgs.tiles.tile_m, mxu_size), dtype=acc_ref.dtype
                        )
                        for start_k in range(0, cfgs.tiles.tile_k, q_block_size):
                            end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)
                            up_c += _quant_col_step(
                                lhs_src[:, start_k:end_k],
                                start_k,
                                end_k,
                                half_n + start_n,
                                half_n + end_n,
                            )
                        up_c = _row_rescale(up_c)
                    if has_gs:
                        gate_c *= gs_g
                        up_c *= gs_u
                    act_c = jax.nn.silu(gate_c) * up_c
                    if mask_col is not None:
                        act_c = jnp.where(mask_col, act_c, 0)
                    tiled_out_ref[:, pl.ds(start_n, mxu_size)] = act_c.astype(
                        tiled_out_ref.dtype
                    )
                return

            def _col_acc(start_n, end_n):
                acc_n = jnp.zeros(
                    (cfgs.tiles.tile_m, end_n - start_n), dtype=acc_ref.dtype
                )
                for start_k in range(0, cfgs.tiles.tile_k, q_block_size):
                    end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)
                    block_lhs = lhs_src[:, start_k:end_k]
                    acc_n += _quant_col_step(block_lhs, start_k, end_k, start_n, end_n)
                return _row_rescale(acc_n)

            for start_n in range(0, rhs_tile_n, mxu_size):
                end_n = min(rhs_tile_n, start_n + mxu_size)
                acc_list.append(_col_acc(start_n, end_n))
            acc = jnp.concatenate(acc_list, axis=1)

        if not is_first_k_step:
            acc += acc_ref[...]

        _e_scope = (
            _frs_scope("frs_epilogue") if is_last_k_step else contextlib.nullcontext()
        )
        _e_scope.__enter__()
        if is_last_k_step:
            if cfgs.rhs_cfgs.has_scale and gs_gate_ref is not None:
                _gid = metadata_ref.gm_id_to_group_id[_resolved_gm_id]
                if cfgs.fuse_act is not None:
                    n_iota = lax.broadcasted_iota(jnp.int32, acc.shape, 1)
                    global_scale = jnp.where(
                        n_iota >= acc.shape[1] // 2,
                        gs_up_ref[_gid],
                        gs_gate_ref[_gid],
                    )
                else:
                    global_scale = gs_gate_ref[_gid]
                acc *= global_scale.astype(acc.dtype)

            if cfgs.rhs_cfgs.has_bias:
                acc += tiled_rhs_ref.get_bias().astype(acc.dtype)

            acc = apply_act_fn(acc, cfgs.fuse_act)

            gm_id = _resolved_gm_id
            # Mask out rows that does not belong to the current group.
            m_start = metadata_ref.gm_id_to_m_offset[gm_id]
            m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
            m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane
            m_start_local = m_start - m_offset
            m_end_local = m_end - m_offset

            iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)

            if scatter_mode:
                # In scatter mode, write masked acc directly to 2D output.
                # No 3D reshape needed — avoids VMEM tiling mismatch with DMA.
                # No partial_out needed — each scatter tile is independent.
                acc_masked = acc if skip_row_mask else jnp.where(mask, acc, 0)
                tiled_out_ref[...] = acc_masked.astype(tiled_out_ref.dtype).reshape(
                    tiled_out_ref.shape
                )
            else:
                acc_masked = jnp.where(mask, acc, 0).reshape(tiled_out_ref.shape)

                # Write the final output to the output ref.
                tiled_out_ref[...] = acc_masked.astype(tiled_out_ref.dtype)

                # partial_out is n-aware: use n_id to index into the correct
                # n-tile slice of partial_out_ref (shape: sls × total_n).
                n_id = pl.program_id(1) if _n_id is None else _n_id
                n_offset = n_id * cfgs.tiles.tile_n
                tile_n = cfgs.tiles.tile_n
                sls = cfgs.dims.size_lhs_sublane
                partial_out_zeros = jnp.zeros(
                    (sls, tile_n), dtype=partial_out_ref.dtype
                )

                # Accumulate the partial output from the previous gm step
                # at the same n position.
                tiled_out_ref[0] += jnp.where(
                    gm_id == 0,
                    partial_out_zeros,
                    partial_out_ref[:, pl.ds(n_offset, tile_n)],
                )

                # Consider following case where size_lhs_sublane = 4, number denotes group
                # id and | denotes boundaries between sublanes:
                # | 0 0 1 2 | 2 2 2 2 | 3 3 4 4 |
                #
                # Assuming group id of current step is 1, current step will not completely
                # fill size_lhs_sublane rows and will be revisited at the next step. By
                # storing the partial rows into the partial_out_ref, the next step can
                # read them and accumulate to them.  Additionally, for group id of 2,
                # since it completely fills the size_lhs_sublane rows, we need to zero out
                # partial_out_ref to avoid numeric error for group 3.
                last_row = m_end_local // cfgs.dims.size_lhs_sublane
                partial_out_ref[:, pl.ds(n_offset, tile_n)] = jnp.where(
                    m_end_local % cfgs.dims.size_lhs_sublane == 0,
                    partial_out_zeros,
                    tiled_out_ref[last_row],
                )
        else:
            acc_ref[...] = acc
        _e_scope.__exit__(None, None, None)

    # Define matmul wrapper functions.
    @jax.named_scope("matmul_first_last")
    def matmul_first_last():
        _matmul(is_first_k_step=True, is_last_k_step=True)

    @jax.named_scope("matmul_first")
    def matmul_first():
        _matmul(is_first_k_step=True, is_last_k_step=False)

    @jax.named_scope("matmul")
    def matmul():
        _matmul(is_first_k_step=False, is_last_k_step=False)

    @jax.named_scope("matmul_last")
    def matmul_last():
        _matmul(is_first_k_step=False, is_last_k_step=True)

    # Select and execute matmul function based on the current step.
    num_k = pl.num_programs(2) if _num_k is None else _num_k
    k_id = pl.program_id(2) if _k_id is None else _k_id

    is_first_k_step = k_id == 0
    is_last_k_step = k_id == (num_k - 1)

    if isinstance(is_first_k_step, bool) and isinstance(is_last_k_step, bool):
        _matmul(is_first_k_step=is_first_k_step, is_last_k_step=is_last_k_step)
    else:
        lax.cond(
            is_first_k_step,
            lambda: lax.cond(
                is_last_k_step,
                matmul_first_last,
                matmul_first,
            ),
            lambda: lax.cond(
                is_last_k_step,
                matmul_last,
                matmul,
            ),
        )
