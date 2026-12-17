# SPDX-License-Identifier: Apache-2.0
"""Unified MoE Bridge + Fused GMM-RS + Combine/Unpool Pipeline & Reference for Muse Spark."""

from __future__ import annotations

import functools
import inspect

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from sglang_tpu.envs import envs
from sglang_tpu.moe.pallas.fused_rs_muse.fused_moe import (
    EXPERT,
    _dequant_into_half,
    _env_has_bounded_topk_prune,
    fully_fused_moe_func_rs,
    get_mesh_shape_product,
    get_moe_expert_axis,
    moe_gmm_local_rs_nodedup,
)
from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
    _select_fused_rs_block_sizes,
    fused_rs_smem_rows,
)
from sglang_tpu.moe.pallas.fused_rs_muse.v2_fused_rs_tuned_block_sizes import (
    FUSED_RS_TUNED_BLOCK_SIZES,
)
from sglang_tpu.moe.pallas.gmm_v2 import recover_quant_block_size
from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids

from .kernel_b1 import (
    pallas_postattn_res_prenorm_router_topk,
    pallas_postattn_res_prenorm_router_topk_fp8,
)
from .kernel_b2 import (
    dequant_both_halves_gmm_layout,
    dequant_chunk_gmm_layout,
    dequant_half0_new_buffer,
    dequant_half_gmm_layout,
    dequant_into_half_packed_1way,
    dequant_single_gmm_layout,
    pallas_fused_b1_b2_wpool_quant,
    prepare_b1_static_inputs,
    prepare_b2_static_inputs,
    pallas_wpool_prenorm_int8_quant_fp8_nstream,
    pallas_wpool_prenorm_int8_quant_fp8_rowtile,
    pallas_wpool_prenorm_int8_quant_nstream,
    pallas_wpool_prenorm_int8_quant_rowtile,
    resolve_b2_ag_wave_schedule,
)
from .kernel_d import (
    _tc_combine_bf16_4chunk,
    pallas_combine_unpool_residual_nextnorm_4slab,
    pallas_combine_unpool_residual_nextnorm_nstream,
)
from .routing_pallas import (
    pallas_compact_local_packed_keys,
    pallas_count_experts_256,
    pallas_count_ranks,
    pallas_global_local_pos,
    pallas_local_inv_perm_and_counts,
)


def register_ep16_tuned_block_sizes() -> None:
    """Ensure EP16 (g-16) and EP8 (g-32) for 8K & 16K have tuned block sizes that fit SMEM & VMEM.

    At M=131072 (T=16384, topk=8) with block_scatter=True, tile_m=128 creates max_num_gm_static=1055
    which pads secondary_idx_ref [1055, 26] to [1056, 128] = 528 KiB in SMEM + lhs_indices 512 KiB = 1040 KiB
    (> 1024 KiB SMEM limit). Using tile_m=256 at M=131072 halves max_num_gm_static to 543 (272 KiB SMEM,
    total 784 KiB < 1024 KiB SMEM) while keeping 50 MiB VMEM (< 60.8 MiB limit).
    """
    tpu_root = FUSED_RS_TUNED_BLOCK_SIZES.setdefault("TPU7x", {})
    tuned_128 = (128, 4096, 2048, 4096, 2048, 2, 2)
    tuned_256 = (256, 4096, 2048, 4096, 2048, 2, 2)
    tuned_ep_tp2_128 = (128, 4096, 2048, 2048, 4096, 2, 2)
    tuned_ep_tp2_256 = (256, 4096, 2048, 2048, 4096, 2, 2)
    tuned_fp8_256 = (256, 4096, 1024, 4096, 1024, 2, 2)
    finer_ms = (
        8192,
        16384,
        24576,
        32768,
        40960,
        49152,
        57344,
        65536,
        131072,
        163840,
        196608,
        229376,
        262144,
        327680,
        393216,
        524288,
    )
    all_fp4_bs = ("16", "256", "512", "1024", "2048", "4096")
    for dtype_key in ("lhs_bfloat16_rhs_float4_e2m1fn", "lhs_bfloat16_rhs_int32"):
        tpu_dict = tpu_root.setdefault(dtype_key, {})
        for g in (16, 32):
            for bs_sfx in all_fp4_bs:
                joint_key = (
                    f"k-4096_n-8192_g-{g}_lhs_quant_rhs_bs-{bs_sfx}+"
                    f"k-4096_n-4096_g-{g}_lhs_quant_rhs_bs-{bs_sfx}"
                )
                entry = tpu_dict.setdefault(joint_key, {})
                for m in finer_ms:
                    entry[f"{m}_silu"] = tuned_256 if m >= 131072 else tuned_128
        # Hybrid EP4xTP2 (g=64, I_half=2048) & EP8xTP2 (g=32, I_half=2048):
        # full W1 (4096x4096) + full W2 (2048x4096) fit in VMEM simultaneously!
        for g in (32, 64):
            for bs_sfx in all_fp4_bs:
                tp2_key = (
                    f"k-4096_n-4096_g-{g}_lhs_quant_rhs_bs-{bs_sfx}+"
                    f"k-2048_n-4096_g-{g}_lhs_quant_rhs_bs-{bs_sfx}"
                )
                tp2_entry = tpu_dict.setdefault(tp2_key, {})
                for m in (
                    8192,
                    16384,
                    32768,
                    49152,
                    65536,
                    81920,
                    98304,
                    114688,
                    131072,
                    262144,
                    393216,
                    524288,
                ):
                    tp2_entry[f"{m}_silu"] = (
                        tuned_ep_tp2_256 if m >= 131072 else tuned_ep_tp2_128
                    )
        for base_g, rng_g in ((16, range(17, 32)), (32, range(33, 49))):
            for g in rng_g:
                for bs_sfx in all_fp4_bs:
                    src_key = (
                        f"k-4096_n-8192_g-{base_g}_lhs_quant_rhs_bs-{bs_sfx}+"
                        f"k-4096_n-4096_g-{base_g}_lhs_quant_rhs_bs-{bs_sfx}"
                    )
                    if src_key in tpu_dict:
                        dst_key = src_key.replace(f"_g-{base_g}_", f"_g-{g}_")
                        tpu_dict[dst_key] = dict(tpu_dict[src_key])
                joint_key_16 = (
                    f"k-4096_n-8192_g-{g}_lhs_quant_rhs_bs-16+"
                    f"k-4096_n-4096_g-{g}_lhs_quant_rhs_bs-16"
                )
                entry_g = tpu_dict.setdefault(joint_key_16, {})
                for m in finer_ms:
                    entry_g[f"{m}_silu"] = tuned_256 if m >= 131072 else tuned_128
    fp8_dict = tpu_root.setdefault("lhs_bfloat16_rhs_float8_e4m3fn", {})
    for g in (16, 32):
        fp8_key = (
            f"k-4096_n-8192_g-{g}_lhs_quant_rhs_bs-4096+"
            f"k-4096_n-4096_g-{g}_lhs_quant_rhs_bs-4096"
        )
        fp8_entry = fp8_dict.setdefault(fp8_key, {})
        for m in finer_ms:
            fp8_entry[f"{m}_silu"] = tuned_fp8_256 if m >= 131072 else tuned_128
    for base_g, rng_g in ((16, range(17, 32)), (32, range(33, 49))):
        for g in rng_g:
            for bs_sfx in ("256", "512", "2048", "4096"):
                src_fp8_key = (
                    f"k-4096_n-8192_g-{base_g}_lhs_quant_rhs_bs-{bs_sfx}+"
                    f"k-4096_n-4096_g-{base_g}_lhs_quant_rhs_bs-{bs_sfx}"
                )
                dst_fp8_key = src_fp8_key.replace(f"_g-{base_g}_", f"_g-{g}_")
                if src_fp8_key in fp8_dict:
                    copied_fp8 = dict(fp8_dict[src_fp8_key])
                    for m in finer_ms:
                        if m >= 131072:
                            copied_fp8[f"{m}_silu"] = tuned_fp8_256
                    fp8_dict[dst_fp8_key] = copied_fp8
                elif bs_sfx == "4096":
                    fp8_entry_g = fp8_dict.setdefault(dst_fp8_key, {})
                    for m in finer_ms:
                        fp8_entry_g[f"{m}_silu"] = (
                            tuned_fp8_256 if m >= 131072 else tuned_128
                        )
            src_none_key = (
                f"k-4096_n-8192_g-{base_g}_lhs_quant+"
                f"k-4096_n-4096_g-{base_g}_lhs_quant"
            )
            if src_none_key in fp8_dict:
                dst_none_key = src_none_key.replace(f"_g-{base_g}_", f"_g-{g}_")
                fp8_dict[dst_none_key] = dict(fp8_dict[src_none_key])


register_ep16_tuned_block_sizes()


def _convert_both_halves_fp8_gmm_layout(
    ag_i8_0: jax.Array,
    ag_sc_0: jax.Array | None,
    ag_i8_1: jax.Array | None,
    ag_sc_1: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Row-pipelined Pallas VMEM i8 -> (fp8[T_global, H//128, 128], fp8_scale[T_global]) converter.

    Tiles over `grid=(ep_sz, half_tok // row_tile)` (`row_tile <= 256`, `<= 8.7 MiB` double-buffered
    VMEM, `< 1,500` static bundles, `0` inner branches) so HBM DMA overlaps VPU completely.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    ep_sz, half_tok, raw_cols = ag_i8_0.shape
    n_halves = 1 if ag_i8_1 is None else 2
    packed_sc = ag_sc_0 is None
    lane_w = 128
    hidden_sz = (raw_cols - lane_w) if packed_sc else raw_cols
    row_tile = 256 if (half_tok >= 512 and half_tok % 256 == 0) else 128
    num_rt = half_tok // row_tile

    def _k_fp8(*refs):
        if packed_sc:
            if n_halves == 1:
                i8_0_ref, fp8_out_ref, sc_out_ref = refs
                pairs = ((i8_0_ref, None),)
            else:
                i8_0_ref, i8_1_ref, fp8_out_ref, sc_out_ref = refs
                pairs = ((i8_0_ref, None), (i8_1_ref, None))
            mask_r = None
        else:
            r = pl.program_id(0)
            mask_r = jax.lax.broadcasted_iota(jnp.int32, (ep_sz, lane_w), 0) == r
            if n_halves == 1:
                i8_0_ref, sc_0_ref, fp8_out_ref, sc_out_ref = refs
                pairs = ((i8_0_ref, sc_0_ref),)
            else:
                i8_0_ref, sc_0_ref, i8_1_ref, sc_1_ref, fp8_out_ref, sc_out_ref = refs
                pairs = ((i8_0_ref, sc_0_ref), (i8_1_ref, sc_1_ref))
        for half_idx, (i8_ref, sc_ref) in enumerate(pairs):
            for t_blk in range(row_tile // lane_w):
                r0, r1 = t_blk * lane_w, (t_blk + 1) * lane_w
                if packed_sc:
                    ps = i8_ref[0, r0:r1, hidden_sz : hidden_sz + lane_w]
                    lo_u16 = ps[:, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
                    hi_u16 = (ps[:, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
                    sc_128x1 = jax.lax.bitcast_convert_type(
                        (lo_u16 | hi_u16).astype(jnp.uint16), jnp.bfloat16
                    )
                else:
                    sc_1x128 = jnp.sum(
                        jnp.where(mask_r, sc_ref[:, r0:r1].astype(jnp.float32), 0.0),
                        axis=0,
                        keepdims=True,
                    ).astype(jnp.bfloat16)
                    sc_128x1 = jnp.swapaxes(
                        jnp.broadcast_to(sc_1x128, (lane_w, lane_w)), 0, 1
                    )[:, :1]
                lmax_bf16 = None
                for c_blk in range(hidden_sz // 256):
                    c0, c1 = c_blk * 256, (c_blk + 1) * 256
                    val = i8_ref[0, r0:r1, c0:c1].astype(jnp.bfloat16) * sc_128x1
                    m128 = jnp.maximum(jnp.abs(val[:, :128]), jnp.abs(val[:, 128:]))
                    lmax_bf16 = (
                        m128 if lmax_bf16 is None else jnp.maximum(lmax_bf16, m128)
                    )
                amax_f32 = jnp.max(lmax_bf16, axis=1, keepdims=True).astype(
                    jnp.float32
                )
                inv_fp8 = jnp.where(
                    amax_f32 == 0.0,
                    jnp.zeros_like(amax_f32),
                    jnp.float32(448.0) / jnp.maximum(amax_f32, jnp.float32(1e-30)),
                ).astype(jnp.bfloat16)
                row_sc = jnp.where(
                    amax_f32 == 0.0,
                    jnp.zeros_like(amax_f32),
                    amax_f32 * jnp.float32(1.0 / 448.0),
                )
                sc_out_ref[0, half_idx, r0:r1, :] = jnp.broadcast_to(
                    row_sc, (lane_w, lane_w)
                )
                for c_blk in range(hidden_sz // 256):
                    c0, c1 = c_blk * 256, (c_blk + 1) * 256
                    val = i8_ref[0, r0:r1, c0:c1].astype(jnp.bfloat16) * sc_128x1
                    q_fp8 = jnp.clip(val * inv_fp8, -448.0, 448.0).astype(
                        jnp.float8_e4m3fn
                    )
                    fp8_out_ref[0, half_idx, r0:r1, c0 // lane_w : c1 // lane_w, :] = (
                        q_fp8.reshape(lane_w, 2, lane_w)
                    )

    if packed_sc:
        in_specs = [
            pl.BlockSpec((1, row_tile, raw_cols), lambda r, rt: (r, rt, 0))
        ] * n_halves
        args: tuple[jax.Array, ...] = (
            (ag_i8_0,) if n_halves == 1 else (ag_i8_0, ag_i8_1)
        )
    else:
        assert ag_sc_0 is not None
        if n_halves == 1:
            in_specs = [
                pl.BlockSpec((1, row_tile, raw_cols), lambda r, rt: (r, rt, 0)),
                pl.BlockSpec((ep_sz, row_tile), lambda r, rt: (0, rt)),
            ]
            args = (ag_i8_0, ag_sc_0)
        else:
            assert ag_sc_1 is not None
            in_specs = [
                pl.BlockSpec((1, row_tile, raw_cols), lambda r, rt: (r, rt, 0)),
                pl.BlockSpec((ep_sz, row_tile), lambda r, rt: (0, rt)),
                pl.BlockSpec((1, row_tile, raw_cols), lambda r, rt: (r, rt, 0)),
                pl.BlockSpec((ep_sz, row_tile), lambda r, rt: (0, rt)),
            ]
            args = (ag_i8_0, ag_sc_0, ag_i8_1, ag_sc_1)

    fp8_5d, sc_4d = pl.pallas_call(
        _k_fp8,
        out_shape=(
            jax.ShapeDtypeStruct(
                (ep_sz, n_halves, half_tok, hidden_sz // lane_w, lane_w),
                jnp.float8_e4m3fn,
            ),
            jax.ShapeDtypeStruct((ep_sz, n_halves, half_tok, lane_w), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(ep_sz, num_rt),
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec(
                    (1, n_halves, row_tile, hidden_sz // lane_w, lane_w),
                    lambda r, rt: (r, 0, rt, 0, 0),
                ),
                pl.BlockSpec(
                    (1, n_halves, row_tile, lane_w),
                    lambda r, rt: (r, 0, rt, 0),
                ),
            ],
            scratch_shapes=[],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            disable_bounds_checks=True,
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
        name=f"pallas_deq_{'single' if n_halves == 1 else 'both'}_fp8_gmm_ep{ep_sz}_ht{half_tok}_rt{row_tile}",
    )(*args)
    return (
        fp8_5d.reshape(ep_sz * n_halves * half_tok, hidden_sz // lane_w, lane_w),
        sc_4d[:, :, :, 0].reshape(-1),
    )


def _packed_sort_low(high: jax.Array, high_bound: int) -> jax.Array:
    """Low part of ``sort(high * n + iota)``: argsort by ``high``, ties by index, as one s32 sort."""
    n = high.shape[0]
    assert high_bound * n <= 2**31, (high_bound, n)
    if (n & (n - 1)) == 0 and envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get():
        shift = n.bit_length() - 1
        packed = (high.astype(jnp.int32) << shift) | jnp.arange(n, dtype=jnp.int32)
        return jnp.sort(packed) & jnp.int32(n - 1)
    packed = high.astype(jnp.int32) * n + jnp.arange(n, dtype=jnp.int32)
    return jax.lax.rem(jnp.sort(packed), jnp.int32(n))


def _stable_argsort_expert_ids(
    expert_ids: jax.Array, num_experts: int = 256
) -> jax.Array:
    """``jnp.argsort(expert_ids, stable=True)`` for ids in ``[0, num_experts)``."""
    if (
        envs.SGLANG_TPU_MUSE_KERNEL_PACKED_SORTS.get()
        or envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get()
    ):
        return _packed_sort_low(expert_ids, num_experts)
    return jnp.argsort(expert_ids, stable=True)


def _inverse_permutation(perm: jax.Array) -> jax.Array:
    """``jnp.argsort(perm)`` for a permutation of ``range(len(perm))``."""
    if (
        envs.SGLANG_TPU_MUSE_KERNEL_PACKED_SORTS.get()
        or envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get()
    ) and perm.shape[0] ** 2 <= 2**31:
        return _packed_sort_low(perm, perm.shape[0])
    return jnp.argsort(perm)


def _bucket_ranks(ids_2d: jax.Array, num_buckets: int) -> jax.Array:
    """``[T, topk]`` ids -> ``[T, num_buckets]``: start of bucket b plus count of b in rows before t.

    VALU one-hot (8-sum) + MXU strictly-lower L_256 prefix; needs ``T % 256 == 0``.
    """
    t_len, topk = ids_2d.shape
    iota_b = jnp.arange(num_buckets, dtype=jnp.int32)[None, :]
    tok_oh = (ids_2d[:, 0:1] == iota_b).astype(jnp.bfloat16)
    for k in range(1, topk):
        tok_oh = tok_oh + (ids_2d[:, k : k + 1] == iota_b).astype(jnp.bfloat16)
    oh_3d = tok_oh.reshape(t_len // 256, 256, num_buckets)
    l_256 = jnp.tril(jnp.ones((256, 256), dtype=jnp.bfloat16), k=-1)
    intra = jnp.matmul(l_256, oh_3d, preferred_element_type=jnp.float32)
    blk_sums = jnp.sum(oh_3d.astype(jnp.float32), axis=1)
    blk_excl = jnp.cumsum(blk_sums, axis=0) - blk_sums
    counts = jnp.sum(blk_sums, axis=0)
    starts = jnp.cumsum(counts) - counts
    return (
        (intra + blk_excl[:, None, :] + starts[None, None, :])
        .reshape(t_len, num_buckets)
        .astype(jnp.int32)
    )


def _compute_local_inv_perm(local_topk_ids: jax.Array, num_experts: int) -> jax.Array:
    """Compute ``argsort(argsort(local_topk_ids.reshape(-1), stable=True)).reshape(t_local, topk)``."""
    t_local, topk = local_topk_ids.shape
    zsr_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_ZERO_SORT_ROUTING", None)
    use_zsr = bool(zsr_env is not None and zsr_env.get())
    if (
        envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get() or use_zsr
    ) and t_local % 256 == 0:
        sf_mode = envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_MODE.get()
        if sf_mode == 0 and use_zsr:
            sf_mode = 3
        if sf_mode == 2:
            # Lane-local vst.iar mark + idle-MXU U_256 prefix sum + lane-local vld.iar lookup.
            ids_t = local_topk_ids.T
            tok_oh_t = (
                jnp.zeros((num_experts, t_local), dtype=jnp.bfloat16)
                .at[ids_t, jnp.arange(t_local, dtype=jnp.int32)[None, :]]
                .set(jnp.bfloat16(1.0))
            )
            n_blk = t_local // 256
            oh_3d = tok_oh_t.reshape(num_experts, n_blk, 256)
            u_256 = jnp.triu(jnp.ones((256, 256), dtype=jnp.bfloat16), k=1)
            intra = jnp.matmul(oh_3d, u_256, preferred_element_type=jnp.float32)
            blk_sums = jnp.sum(oh_3d.astype(jnp.float32), axis=2)
            blk_excl = jnp.cumsum(blk_sums, axis=1) - blk_sums
            counts = jnp.sum(blk_sums, axis=1)
            starts = jnp.cumsum(counts) - counts
            rank_t = (
                (intra + blk_excl[:, :, None] + starts[:, None, None])
                .reshape(num_experts, t_local)
                .astype(jnp.int32)
            )
            return jnp.take_along_axis(rank_t, ids_t, axis=0).T
        if sf_mode == 3:
            rank_2d = _bucket_ranks(local_topk_ids, num_experts)
            return jnp.take_along_axis(rank_2d.T, local_topk_ids.T, axis=0).T
    perm_c = _stable_argsort_expert_ids(local_topk_ids.reshape(-1), num_experts)
    return _inverse_permutation(perm_c).reshape(t_local, topk).astype(jnp.int32)


def _sort_local_packed_lhs_indices(
    *,
    global_topk_ids: jax.Array,
    topk_indices_flat: jax.Array,
    tok_ids_flat: jax.Array,
    go_val: jax.Array,
    my_id: jax.Array,
    num_tokens: int,
    chunk_size: int,
    ep_size: int,
    num_local_experts: int,
    topk: int,
    rotate_rs: bool,
    compact_mode: int,
    precomputed_compact_keys: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    allow_hbm_stream: bool = True,
    allow_ovz_ep8: bool = True,
) -> jax.Array:
    """Sort local-expert `(bucket, token)` keys with optional VMEM/chunked compaction."""
    n_flat = topk_indices_flat.shape[0]
    tok_bits = max(1, (num_tokens - 1).bit_length())
    tok_mask = jnp.int32((1 << tok_bits) - 1)
    sentinel_key = jnp.int32(int(num_local_experts) << tok_bits)

    def _build_full_packed() -> jax.Array:
        rel_flat = topk_indices_flat.astype(jnp.int32) - go_val
        bucket_flat = jnp.where(
            (rel_flat >= 0) & (rel_flat < num_local_experts),
            rel_flat,
            jnp.int32(num_local_experts),
        )
        if rotate_rs:
            chip_r = jnp.mod(
                tok_ids_flat // chunk_size + ep_size - 1 - my_id, ep_size
            )
            sort_tok = chip_r * chunk_size + (tok_ids_flat % chunk_size)
        else:
            sort_tok = tok_ids_flat
        return (bucket_flat << tok_bits) | sort_tok

    def _decode_sorted(sorted_keys: jax.Array) -> jax.Array:
        if rotate_rs:
            is_valid = sorted_keys < sentinel_key
            rot_tok = sorted_keys & tok_mask
            orig_c = jnp.mod(rot_tok // chunk_size + my_id + 1, ep_size)
            raw_tok = jnp.where(
                is_valid,
                orig_c * chunk_size + (rot_tok % chunk_size),
                jnp.int32(0),
            )
        else:
            raw_tok = sorted_keys & tok_mask
        if sorted_keys.shape[0] < n_flat:
            return jnp.pad(raw_tok, (0, n_flat - sorted_keys.shape[0]))
        return raw_tok

    if (
        compact_mode == 1
        and topk == 8
        and 65536 <= n_flat <= 1048576
        and n_flat % (128 * 128) == 0
        and 0 < num_local_experts <= 120
    ):
        if precomputed_compact_keys is not None:
            o32, o_mid, tier = precomputed_compact_keys
        else:
            o32, o_mid, tier = pallas_compact_local_packed_keys(
                global_topk_ids,
                go_val,
                my_id,
                num_local_experts=num_local_experts,
                ep_size=ep_size,
                rotate_rs=rotate_rs,
            )

        def _sort_o32(_):
            if int(o32.shape[0]) in (65536, 131072):
                from .routing_pallas import pallas_bitonic_sort_decode_large_keys

                raw_tok = pallas_bitonic_sort_decode_large_keys(
                    o32,
                    my_id,
                    num_tokens=num_tokens,
                    chunk_size=chunk_size,
                    ep_size=ep_size,
                    num_local_experts=num_local_experts,
                    rotate_rs=rotate_rs,
                    pad_out_len=(n_flat if (n_flat % 16384 == 0) else 0),
                )
                if raw_tok.shape[0] < n_flat:
                    return jnp.pad(raw_tok, (0, n_flat - raw_tok.shape[0]))
                return raw_tok
            if int(o32.shape[0]) not in (16384, 32768):
                return _decode_sorted(jnp.sort(o32))
            from sglang_tpu.kernels.xor1_bridge_all_gather import (
                pallas_bitonic_sort_decode_compact_keys,
            )

            raw_tok = pallas_bitonic_sort_decode_compact_keys(
                o32,
                my_id,
                num_tokens=num_tokens,
                chunk_size=chunk_size,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                rotate_rs=rotate_rs,
                pad_out_len=(n_flat if (n_flat % 16384 == 0) else 0),
                lowreg=((ep_size == 8 and chunk_size == 2048) or (ep_size == 16 and chunk_size == 4096)),
                hbm_stream=allow_hbm_stream,
                allow_ovz_ep8=allow_ovz_ep8,
            )
            if raw_tok.shape[0] < n_flat:
                return jnp.pad(raw_tok, (0, n_flat - raw_tok.shape[0]))
            return raw_tok

        def _sort_o_mid(_):
            if int(o_mid.shape[0]) not in (65536, 131072, 262144):
                return _decode_sorted(jnp.sort(o_mid))
            from .routing_pallas import pallas_bitonic_sort_decode_large_keys

            raw_tok = pallas_bitonic_sort_decode_large_keys(
                o_mid,
                my_id,
                num_tokens=num_tokens,
                chunk_size=chunk_size,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                rotate_rs=rotate_rs,
                pad_out_len=n_flat,
            )
            if raw_tok.shape[0] < n_flat:
                return jnp.pad(raw_tok, (0, n_flat - raw_tok.shape[0]))
            return raw_tok

        return jax.lax.switch(
            tier,
            (
                _sort_o32,
                _sort_o_mid,
                lambda _: _decode_sorted(jnp.sort(_build_full_packed())),
            ),
            operand=None,
        )

    if compact_mode == 2 and n_flat >= 65536 and n_flat % 4096 == 0:
        packed_full = _build_full_packed()
        n_chunks = n_flat // 4096
        cap_c = min(2048, 32768 // n_chunks)
        s_chunk = jnp.sort(packed_full.reshape(n_chunks, 4096), axis=1)
        no_ovf = jnp.min(s_chunk[:, cap_c]) >= sentinel_key

        def _fast_32k(_):
            cand = s_chunk[:, :cap_c].reshape(-1)
            if cand.shape[0] < 32768:
                cand = jnp.pad(
                    cand,
                    (0, 32768 - cand.shape[0]),
                    constant_values=sentinel_key,
                )
            return _decode_sorted(jnp.sort(cand))

        return jax.lax.cond(
            no_ovf,
            _fast_32k,
            lambda _: _decode_sorted(jnp.sort(packed_full)),
            operand=None,
        )

    if (
        topk == 8
        and n_flat in (8192, 16384, 32768)
        and chunk_size > 0
        and chunk_size * ep_size == num_tokens
        and 0 < num_local_experts < (1 << (30 - tok_bits))
    ):
        from sglang_tpu.pallas_export import get_tpu_info_or_none

        if get_tpu_info_or_none() is not None:
            from sglang_tpu.kernels.xor1_bridge_all_gather import (
                pallas_pack_bitonic_sort_decode,
            )

            return pallas_pack_bitonic_sort_decode(
                global_topk_ids,
                go_val,
                my_id,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                rotate_rs=rotate_rs,
            )

    return _decode_sorted(jnp.sort(_build_full_packed()))


def compute_block_scatter_routing(
    global_topk_ids: jax.Array,
    go_val: jax.Array,
    my_id: jax.Array,
    *,
    ep_size: int,
    num_local_experts: int,
    topk: int = 8,
    stable_sort: bool = False,
    has_pad_sentinel: bool = False,
    precomputed_counts: tuple | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute block-scatter routing metadata (lhs_indices, group_sizes, group_start_arg, local_t_recv)."""
    num_experts = ep_size * num_local_experts
    num_tokens = global_topk_ids.shape[0]
    chunk_size = num_tokens // ep_size
    topk_indices_flat = global_topk_ids.reshape(-1)
    pallas_sf_mode = int(
        envs.SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING.get() or 0
    )
    zsr_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_ZERO_SORT_ROUTING", None)
    use_zero_sort_rt = bool(zsr_env is not None and zsr_env.get())

    def _mxu_bucket_scatter_lhs_indices(bucket_2d: jax.Array, tok_ids_1d: jax.Array) -> jax.Array:
        n_flat = tok_ids_1d.shape[0]
        rank_2d = _bucket_ranks(bucket_2d, num_local_experts + 1)
        k_iota = jnp.arange(topk, dtype=jnp.int32)
        lt_mask = k_iota[None, :, None] > k_iota[None, None, :]
        intra_row = jnp.sum(
            ((bucket_2d[:, :, None] == bucket_2d[:, None, :]) & lt_mask).astype(
                jnp.int32
            ),
            axis=2,
        )
        pos = jnp.where(
            bucket_2d < num_local_experts,
            jnp.take_along_axis(rank_2d, bucket_2d, axis=1) + intra_row,
            jnp.int32(n_flat),
        )
        return (
            jnp.zeros((n_flat,), dtype=jnp.int32)
            .at[pos.reshape(-1)]
            .set(tok_ids_1d, mode="drop", unique_indices=True)
        )

    rotate_rs = (
        int(envs.SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS.get() or 0) >= 2
        and num_tokens > (4096 // max(1, topk))
    )
    if (
        precomputed_counts is not None
        and (envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get() or use_zero_sort_rt)
        and (topk & (topk - 1)) == 0
        and num_tokens >= 256
    ):
        topk_bits = topk.bit_length() - 1
        tok_ids_flat = (
            jnp.arange(topk_indices_flat.shape[0], dtype=jnp.int32) >> topk_bits
        )
        sf_scatter = envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER.get()
        if pallas_sf_mode >= 2 and num_tokens % 128 == 0 and num_local_experts < 128:
            n_flat = topk_indices_flat.shape[0]
            pos_2d = pallas_global_local_pos(
                global_topk_ids,
                go_val,
                num_local_experts=num_local_experts,
                ep_size=ep_size,
                rotate_rs=rotate_rs,
            )
            lhs_indices = (
                jnp.zeros((n_flat,), dtype=jnp.int32)
                .at[pos_2d.reshape(-1)]
                .set(tok_ids_flat, mode="drop", unique_indices=True)
            )
        elif (sf_scatter == 2 or use_zero_sort_rt) and num_tokens % 256 == 0 and not rotate_rs:
            rel_flat = topk_indices_flat.astype(jnp.int32) - go_val
            bucket_2d = jnp.where(
                (rel_flat >= 0) & (rel_flat < num_local_experts),
                rel_flat,
                jnp.int32(num_local_experts),
            ).reshape(num_tokens, topk)
            lhs_indices = _mxu_bucket_scatter_lhs_indices(bucket_2d, tok_ids_flat)
        else:
            compact_mode = int(
                envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT.get() or 0
            )
            lhs_indices = _sort_local_packed_lhs_indices(
                global_topk_ids=global_topk_ids,
                topk_indices_flat=topk_indices_flat,
                tok_ids_flat=tok_ids_flat,
                go_val=go_val,
                my_id=my_id,
                num_tokens=num_tokens,
                chunk_size=chunk_size,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                topk=topk,
                rotate_rs=rotate_rs,
                compact_mode=compact_mode,
                precomputed_compact_keys=(
                    precomputed_counts[3] if len(precomputed_counts) >= 4 else None
                ),
            )
        return (lhs_indices, *precomputed_counts[:3])
    if (
        (envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get() or use_zero_sort_rt)
        and (topk & (topk - 1)) == 0
        and num_tokens >= 256
    ):
        # Map non-local experts (including sentinel == num_experts) to bin `num_local_experts`
        # and local experts to 0..num_local_experts-1 so local_start = 0 and all local experts
        # sit contiguously at lhs_indices[0:local_total].
        tok_bits = max(1, (num_tokens - 1).bit_length())
        tok_mask = jnp.int32((1 << tok_bits) - 1)
        topk_bits = topk.bit_length() - 1
        rel_flat = topk_indices_flat.astype(jnp.int32) - go_val
        bucket_flat = jnp.where(
            (rel_flat >= 0) & (rel_flat < num_local_experts),
            rel_flat,
            jnp.int32(num_local_experts),
        )
        tok_ids_flat = (
            jnp.arange(topk_indices_flat.shape[0], dtype=jnp.int32) >> topk_bits
        )
        packed = (bucket_flat << tok_bits) | tok_ids_flat
        topk_by_chip = global_topk_ids.reshape(ep_size, -1)
        chip_before_local = jnp.sum((topk_by_chip < go_val).astype(jnp.int32), axis=1)
        local_start = jnp.int32(0)
        local_expert_ids = go_val + jnp.arange(num_local_experts, dtype=jnp.int32)
        local_chip_counts = jnp.sum(
            (topk_by_chip[:, :, None] == local_expert_ids[None, None, :]).astype(
                jnp.int32
            ),
            axis=1,
        )
        sf_scatter = envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER.get()
        if (
            (sf_scatter == 2 or use_zero_sort_rt)
            and num_tokens % 256 == 0
            and not rotate_rs
        ):
            # Local entries land at [0, local_total) in (bucket, token, slot) order; the rest stay 0,
            # as the fast merge leaves them.
            bucket_2d = bucket_flat.reshape(num_tokens, topk)
            lhs_indices = _mxu_bucket_scatter_lhs_indices(bucket_2d, tok_ids_flat)
        elif (
            rotate_rs
            or int(envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT.get() or 0) >= 1
        ):
            lhs_indices = _sort_local_packed_lhs_indices(
                global_topk_ids=global_topk_ids,
                topk_indices_flat=topk_indices_flat,
                tok_ids_flat=tok_ids_flat,
                go_val=go_val,
                my_id=my_id,
                num_tokens=num_tokens,
                chunk_size=chunk_size,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                topk=topk,
                rotate_rs=rotate_rs,
                compact_mode=int(
                    envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT.get() or 0
                ),
            )
        elif sf_scatter == 1:
            # One flat sort measured cheaper than per-rank sort + merge (qp xprof: 30 vs 35 us).
            lhs_indices = jnp.sort(packed) & tok_mask
        else:
            # 2-stage pre-compacted sort: sort each rank's chunk along axis=1, then merge only the
            # leading `cap = (chunk_size * topk) // 4` entries (2x expected local count) when safe.
            s_chunk = jnp.sort(packed.reshape(ep_size, -1), axis=1)
            cap = max(256, (chunk_size * topk) // 4)
            max_c = jnp.max(jnp.sum(local_chip_counts, axis=1))

            def _fast_merge(_):
                merged = jnp.sort(s_chunk[:, :cap].reshape(-1)) & tok_mask
                return jnp.pad(merged, (0, packed.shape[0] - merged.shape[0]))

            def _full_merge(_):
                return jnp.sort(packed) & tok_mask

            lhs_indices = jax.lax.cond(
                max_c <= cap, _fast_merge, _full_merge, operand=None
            )
    else:
        use_stable = (
            stable_sort
            or has_pad_sentinel
            or envs.SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META.get()
        )
        if rotate_rs:
            _flat_iota = jnp.arange(topk_indices_flat.shape[0], dtype=jnp.int32)
            _tok_f = _flat_iota // topk
            _chip_rot = jnp.mod(_tok_f // chunk_size + ep_size - 1 - my_id, ep_size)
            _rot_key = topk_indices_flat.astype(jnp.int32) * ep_size + _chip_rot
            topk_argsort_indices = jnp.argsort(_rot_key, stable=True)
        elif envs.SGLANG_TPU_MUSE_KERNEL_PACKED_SORTS.get():
            topk_argsort_indices = _packed_sort_low(
                topk_indices_flat, num_experts + (1 if has_pad_sentinel else 0)
            )
        elif use_stable:
            topk_argsort_indices = jnp.argsort(topk_indices_flat, stable=True)
        else:
            topk_argsort_indices = jnp.argsort(topk_indices_flat)
        lhs_indices = topk_argsort_indices // topk
        topk_by_chip = global_topk_ids.reshape(ep_size, -1)
        chip_before_local = jnp.sum((topk_by_chip < go_val).astype(jnp.int32), axis=1)
        local_start = jnp.sum(chip_before_local)
        local_expert_ids = go_val + jnp.arange(num_local_experts, dtype=jnp.int32)
        local_chip_counts = jnp.sum(
            (topk_by_chip[:, :, None] == local_expert_ids[None, None, :]).astype(
                jnp.int32
            ),
            axis=1,
        )
    local_group_sizes = jnp.sum(local_chip_counts, axis=0)
    group_sizes = jax.lax.dynamic_update_slice(
        jnp.zeros((num_experts,), dtype=jnp.int32), local_group_sizes, (go_val,)
    )
    if has_pad_sentinel:
        my_chip_ids = jax.lax.dynamic_index_in_dim(
            topk_by_chip, my_id, axis=0, keepdims=False
        )
        active_slots_my_id = jnp.sum((my_chip_ids < num_experts).astype(jnp.int32))
        my_local_hits = jnp.sum(
            jax.lax.dynamic_index_in_dim(
                local_chip_counts, my_id, axis=0, keepdims=False
            )
        )
        t_recv_val = active_slots_my_id - my_local_hits
    else:
        t_recv_val = jnp.int32(chunk_size * topk) - jnp.sum(local_chip_counts[my_id])
    group_start_arg = jnp.concatenate(
        [
            jnp.stack([local_start, t_recv_val]),
            chip_before_local,
            local_chip_counts.T.reshape(-1),
        ]
    ).astype(jnp.int32)
    return lhs_indices, group_sizes, group_start_arg, t_recv_val


def reference_moe_bridge_and_ffn(
    attn_out_sharded: jax.Array,
    stream_sharded: jax.Array,
    alpha_attn: jax.Array,
    beta_attn: jax.Array,
    pre_ffn_norm_w: jax.Array,
    wrouter: jax.Array,
    e_score_bias: jax.Array,
    wpool_fp8: jax.Array,
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    post_expert_norm_w: jax.Array,
    group_offset: jax.Array,
    wunpool_fp8: jax.Array,
    wunpool_scale: jax.Array,
    post_ffn_norm_w: jax.Array,
    alpha_ffn: jax.Array,
    beta_ffn: jax.Array,
    next_input_norm_w: jax.Array,
    *,
    mesh: Mesh,
    topk: int = 8,
    router_multiplier: float = 0.17677669529663687,
    route_scale: float = 1.0,
    route_eps: float = 1e-15,
    post_norm_eps: float = 1e-8,
    rms_eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX Muse Spark reference (exact FP32/BF16 rounding match).

    Returns:
        new_stream_sharded: fp32[T, 8192] (token-sharded)
        next_attn_in_sharded: bf16[T, 8192] (token-sharded)
        router_in_sharded: bf16[T, 8192] (token-sharded)
        stream_mid_sharded: fp32[T, 8192] (token-sharded)
        local_topk_ids: int32[T, topk] (token-sharded)
        local_topk_weights: bf16[T, topk] (token-sharded)
    """
    expert_axis = get_moe_expert_axis(mesh, EXPERT)
    ep_size = get_mesh_shape_product(mesh, expert_axis)

    def _ref_body(
        attn_s,
        stream_s,
        a_attn,
        b_attn,
        pffn_w,
        w_r,
        bias,
        wp_fp8,
        wp_sc,
        pe_w,
        w1_l,
        w2_l,
        w1s_l,
        w2s_l,
        pnw_l,
        go_l,
        wu_fp8,
        wu_sc,
        post_ffn_w,
        a_ffn,
        b_ffn,
        next_in_w,
    ):
        # 1. post_attention_layernorm (weightless, eps=1e-8) + gated residual
        # Use optimization_barrier before .astype(bf16) so XLA Bfloat16Propagation does not
        # demote the FP32 multiply (a_f32 * s_a) to bf16 (attn_s * s_a.astype(bf16))
        a_f32 = attn_s.astype(jnp.float32)
        s_a = jax.lax.rsqrt(
            jnp.mean(a_f32 * a_f32, axis=-1, keepdims=True) + post_norm_eps
        )
        branch_attn = (
            jax.lax.optimization_barrier(a_f32 * s_a)
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        stream_mid = a_attn[None, :] * stream_s + b_attn[None, :] * branch_attn

        # 2. pre_feedforward_layernorm (gain_center=1.0, eps=1e-5)
        s_m = jax.lax.rsqrt(
            jnp.mean(stream_mid * stream_mid, axis=-1, keepdims=True) + rms_eps
        )
        router_in_f32 = stream_mid * s_m * (pffn_w.astype(jnp.float32) + 1.0)[None, :]
        router_in_bf16 = router_in_f32.astype(jnp.bfloat16)

        # 3. FP32 Router gate + sigmoid + biased top-8 + unbiased renormalize
        logits = jnp.dot(
            router_in_f32,
            w_r.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        scores = jax.nn.sigmoid(logits * router_multiplier)
        _, local_topk_ids = jax.lax.top_k(
            scores + bias.astype(jnp.float32)[None, :], topk
        )
        local_topk_ids = local_topk_ids.astype(jnp.int32)
        selected_unbiased = jnp.take_along_axis(scores, local_topk_ids, axis=-1)
        local_topk_weights = (
            selected_unbiased
            / (jnp.sum(selected_unbiased, axis=-1, keepdims=True) + route_eps)
            * route_scale
        ).astype(jnp.bfloat16)

        # 4. Option 3A wpool + pre_expert_norm + All-Gather
        u_pool = (
            (
                jnp.dot(router_in_bf16, wp_fp8, preferred_element_type=jnp.float32)
                * wp_sc.astype(jnp.float32)[None, :]
            )
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        s_pe = jax.lax.rsqrt(
            jnp.mean(u_pool * u_pool, axis=-1, keepdims=True) + rms_eps
        )
        x_moe_local = (
            u_pool * s_pe * (pe_w.astype(jnp.float32) + 1.0)[None, :]
        ).astype(jnp.bfloat16)

        hidden_states = jax.lax.all_gather(
            x_moe_local, axis_name=expert_axis, axis=0, tiled=True
        )
        global_topk_ids = jax.lax.all_gather(
            local_topk_ids, axis_name=expert_axis, axis=0, tiled=True
        )

        # 5. Expert MoE (gmm_v2_fused_rs_nodedup + _tc_combine_bf16)
        go_l_ref = go_l.reshape(-1) if w1_l.ndim == 4 else go_l
        moe_out_shard = moe_gmm_local_rs_nodedup(
            hidden_states,
            w1_l,
            w1s_l,
            None,
            w2_l,
            w2s_l,
            None,
            None,
            None,
            go_l_ref,
            local_topk_weights,
            global_topk_ids,
            pnw_l,
            activation="silu",
            topk=topk,
            ep_size=ep_size,
            ep_axis_name=expert_axis,
            has_post_norm=True,
            sp_enabled=True,
            fp8_direct_write=False,
            expert_tp=False,
            fp4_w4a16=False,
            block_scatter=True,
            smem_window_strag_pruned=False,
        )

        # 6. Option 3A wunpool + post_feedforward_layernorm (scale_input=True) + residual + next norm
        y_unpool = (
            (
                jnp.dot(moe_out_shard, wu_fp8, preferred_element_type=jnp.float32)
                * wu_sc.astype(jnp.float32)[None, :]
            )
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        fw = y_unpool * (post_ffn_w.astype(jnp.float32) + 1.0)[None, :]
        s_ffn = jax.lax.rsqrt(jnp.mean(fw * fw, axis=-1, keepdims=True) + post_norm_eps)
        branch_ffn = (fw * s_ffn).astype(jnp.bfloat16).astype(jnp.float32)
        new_stream = a_ffn[None, :] * stream_mid + b_ffn[None, :] * branch_ffn

        s_next = jax.lax.rsqrt(
            jnp.mean(new_stream * new_stream, axis=-1, keepdims=True) + rms_eps
        )
        next_attn_in = (
            new_stream * s_next * (next_in_w.astype(jnp.float32) + 1.0)[None, :]
        ).astype(jnp.bfloat16)

        return (
            new_stream,
            next_attn_in,
            router_in_bf16,
            stream_mid,
            local_topk_ids,
            local_topk_weights,
        )

    return jax.shard_map(
        _ref_body,
        mesh=mesh,
        in_specs=(
            P(expert_axis, None),  # attn_out_sharded
            P(expert_axis, None),  # stream_sharded
            P(),  # alpha_attn
            P(),  # beta_attn
            P(),  # pre_ffn_norm_w
            P(),  # wrouter
            P(),  # e_score_bias
            P(),  # wpool_fp8
            P(),  # wpool_scale
            P(),  # pre_expert_norm_w
            P(None, expert_axis) if w1.ndim == 4 else P(expert_axis),  # w1
            P(None, expert_axis) if w2.ndim == 4 else P(expert_axis),  # w2
            P(None, expert_axis) if w1_scale.ndim == 4 else P(expert_axis),  # w1_scale
            P(None, expert_axis) if w2_scale.ndim == 4 else P(expert_axis),  # w2_scale
            P(),  # post_expert_norm_w
            P(expert_axis),  # group_offset
            P(),  # wunpool_fp8
            P(),  # wunpool_scale
            P(),  # post_ffn_norm_w
            P(),  # alpha_ffn
            P(),  # beta_ffn
            P(),  # next_input_norm_w
        ),
        out_specs=(
            P(expert_axis, None),
            P(expert_axis, None),
            P(expert_axis, None),
            P(expert_axis, None),
            P(expert_axis, None),
            P(expert_axis, None),
        ),
        check_vma=False,
    )(
        attn_out_sharded,
        stream_sharded,
        alpha_attn,
        beta_attn,
        pre_ffn_norm_w,
        wrouter,
        e_score_bias,
        wpool_fp8,
        wpool_scale,
        pre_expert_norm_w,
        w1,
        w2,
        w1_scale,
        w2_scale,
        post_expert_norm_w,
        group_offset,
        wunpool_fp8,
        wunpool_scale,
        post_ffn_norm_w,
        alpha_ffn,
        beta_ffn,
        next_input_norm_w,
    )


def baseline_unfused_sp_moe_layer(
    attn_out_sharded: jax.Array,
    stream_sharded: jax.Array,
    alpha_attn: jax.Array,
    beta_attn: jax.Array,
    pre_ffn_norm_w: jax.Array,
    wrouter: jax.Array,
    e_score_bias: jax.Array,
    wpool_col_sharded: jax.Array,
    wpool_scale_col_sharded: jax.Array,
    pre_expert_norm_w: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    post_expert_norm_w: jax.Array,
    group_offset: jax.Array,
    wunpool_row_sharded: jax.Array,
    wunpool_scale: jax.Array,
    post_ffn_norm_w: jax.Array,
    alpha_ffn: jax.Array,
    beta_ffn: jax.Array,
    next_input_norm_w: jax.Array,
    *,
    mesh: Mesh,
    topk: int = 8,
    router_multiplier: float = 0.17677669529663687,
    route_scale: float = 1.0,
    route_eps: float = 1e-15,
    post_norm_eps: float = 1e-8,
    rms_eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """Unfused SP Baseline before Kernel B1 / B2 / Option 3A / Kernel D fusions.

    Runs XLA norms + wrouter, AG(router_in) + column-sharded wpool -> fully_fused_moe_func_rs
    (including Stage 1 psum/pmax + Stage 2 AG + GMM-RS + Stage 3 Output AG) -> row-sharded
    wunpool + ReduceScatter + XLA post-FFN norm & residual.
    """
    expert_axis = get_moe_expert_axis(mesh, EXPERT)

    def _pre_moe(attn_s, stream_s, a_attn, b_attn, pffn_w, w_r, wp_col, wp_sc_col):
        a_f32 = attn_s.astype(jnp.float32)
        s_a = jax.lax.rsqrt(
            jnp.mean(a_f32 * a_f32, axis=-1, keepdims=True) + post_norm_eps
        )
        branch_attn = (a_f32 * s_a).astype(jnp.bfloat16).astype(jnp.float32)
        stream_mid = a_attn[None, :] * stream_s + b_attn[None, :] * branch_attn

        s_m = jax.lax.rsqrt(
            jnp.mean(stream_mid * stream_mid, axis=-1, keepdims=True) + rms_eps
        )
        router_in_f32 = stream_mid * s_m * (pffn_w.astype(jnp.float32) + 1.0)[None, :]
        router_in_bf16 = router_in_f32.astype(jnp.bfloat16)
        router_logits = jnp.dot(
            router_in_bf16,
            w_r.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
        router_in_full = jax.lax.all_gather(
            router_in_bf16, axis_name=expert_axis, axis=0, tiled=True
        )
        proj_col = (
            jnp.dot(router_in_full, wp_col, preferred_element_type=jnp.float32)
            * wp_sc_col.astype(jnp.float32)[None, :]
        ).astype(jnp.bfloat16)
        return stream_mid, proj_col, router_logits

    stream_mid_sharded, pre_proj_col_sharded, router_logits_tok_sharded = jax.shard_map(
        _pre_moe,
        mesh=mesh,
        in_specs=(
            P(expert_axis, None),
            P(expert_axis, None),
            P(),
            P(),
            P(),
            P(),
            P(None, expert_axis),
            P(expert_axis),
        ),
        out_specs=(
            P(expert_axis, None),
            P(None, expert_axis),
            P(expert_axis, None),
        ),
        check_vma=False,
    )(
        attn_out_sharded,
        stream_sharded,
        alpha_attn,
        beta_attn,
        pre_ffn_norm_w,
        wrouter,
        wpool_col_sharded,
        wpool_scale_col_sharded,
    )

    moe_out_replicated = fully_fused_moe_func_rs(
        pre_proj_col_sharded,
        pre_expert_norm_w,
        router_logits_tok_sharded,
        e_score_bias,
        w1,
        w2,
        w1_scale,
        w2_scale,
        post_expert_norm_w,
        group_offset,
        mesh=mesh,
        topk=topk,
        activation="silu",
        router_multiplier=router_multiplier,
        route_scale=route_scale,
        route_eps=route_eps,
        rms_eps=rms_eps,
    )

    def _post_moe(
        moe_rep, stream_mid, wu_row, wu_sc, post_ffn_w, a_ffn, b_ffn, next_in_w
    ):
        ep_sz = jax.lax.psum(jnp.int32(1), axis_name=expert_axis)
        my_id = jax.lax.axis_index(expert_axis)
        he_chunk = wu_row.shape[0]
        moe_slice = jax.lax.dynamic_slice_in_dim(
            moe_rep, my_id * he_chunk, he_chunk, axis=1
        )
        partial_y = jnp.dot(moe_slice, wu_row, preferred_element_type=jnp.float32)
        y_shard = jax.lax.psum_scatter(
            partial_y, axis_name=expert_axis, scatter_dimension=0, tiled=True
        )
        y_unpool = (
            (y_shard * wu_sc.astype(jnp.float32)[None, :])
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        fw = y_unpool * (post_ffn_w.astype(jnp.float32) + 1.0)[None, :]
        s_ffn = jax.lax.rsqrt(jnp.mean(fw * fw, axis=-1, keepdims=True) + post_norm_eps)
        branch_ffn = (fw * s_ffn).astype(jnp.bfloat16).astype(jnp.float32)
        new_stream = a_ffn[None, :] * stream_mid + b_ffn[None, :] * branch_ffn
        s_next = jax.lax.rsqrt(
            jnp.mean(new_stream * new_stream, axis=-1, keepdims=True) + rms_eps
        )
        next_attn_in = (
            new_stream * s_next * (next_in_w.astype(jnp.float32) + 1.0)[None, :]
        ).astype(jnp.bfloat16)
        del ep_sz
        return new_stream, next_attn_in

    return jax.shard_map(
        _post_moe,
        mesh=mesh,
        in_specs=(
            P(),
            P(expert_axis, None),
            P(expert_axis, None),
            P(),
            P(),
            P(),
            P(),
            P(),
        ),
        out_specs=(P(expert_axis, None), P(expert_axis, None)),
        check_vma=False,
    )(
        moe_out_replicated,
        stream_mid_sharded,
        wunpool_row_sharded,
        wunpool_scale,
        post_ffn_norm_w,
        alpha_ffn,
        beta_ffn,
        next_input_norm_w,
    )


def _unpack_ag_i8_and_scale(
    ag_i8: jax.Array,
    sc_1d: jax.Array | None,
    *,
    expert_axis: str,
    b2_i8pack: bool,
    he_dim: int,
) -> tuple[jax.Array, jax.Array]:
    """Return `(ag_i8_data, ag_sc)` for 1-way B2 gather whether scales are separate or packed."""
    del b2_i8pack
    if sc_1d is not None:
        ag_sc = jax.lax.all_gather(sc_1d[:, None], axis_name=expert_axis, axis=0, tiled=True)
        return ag_i8, ag_sc
    ps = ag_i8[:, he_dim : he_dim + 128]
    lo_u16 = ps[:, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
    hi_u16 = (ps[:, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
    ag_sc = jax.lax.bitcast_convert_type(
        (lo_u16 | hi_u16).astype(jnp.uint16), jnp.bfloat16
    )
    return ag_i8[:, :he_dim], ag_sc


def fused_bridge_b1_b2_ag_routing(
    attn_out_sharded: jax.Array,
    stream_sharded: jax.Array,
    alpha_attn: jax.Array,
    beta_attn: jax.Array,
    pre_ffn_norm_w: jax.Array,
    wrouter: jax.Array,
    e_score_bias: jax.Array,
    wpool_fp8: jax.Array,
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
    group_offset: jax.Array,
    *,
    mesh: Mesh,
    num_local_experts: int,
    topk: int = 8,
    router_mode: str = "bf16_hilo",
    b1_two_half: bool = False,
    b2_layout: str = "nstream",
    b2_fp8_lhs: bool = False,
    b2_two_half: bool = True,
    b2_pack_sc: bool = False,
    b2_i8pack: bool = False,
    b2_deq0_first: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Standalone benchmark for Kernel B1 + Overlapped Routing & Kernel B2 + 2-Half Input AG."""
    expert_axis = get_moe_expert_axis(mesh, EXPERT)
    ep_size = get_mesh_shape_product(mesh, expert_axis)

    def _bridge_body(
        attn_s, stream_s, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w, go_l
    ):
        t_local = attn_s.shape[0]
        he_dim = wp_fp8.shape[1]
        go_val = go_l[0]
        my_id = go_val // num_local_experts
        rank_mask_2d = jnp.arange(ep_size, dtype=jnp.int32)[:, None] == my_id

        def _call_b1(a_slice, s_slice):
            if b2_fp8_lhs:
                r_fp8, r_sc, smid, tk_u8, tk_w = (
                    pallas_postattn_res_prenorm_router_topk_fp8(
                        a_slice,
                        s_slice,
                        a_attn,
                        b_attn,
                        pffn_w,
                        w_r,
                        bias,
                        router_mode=router_mode,
                        topk=topk,
                    )
                )
                return None, r_fp8, r_sc, smid, tk_u8, tk_w
            r_bf16, smid, tk_u8, tk_w = pallas_postattn_res_prenorm_router_topk(
                a_slice,
                s_slice,
                a_attn,
                b_attn,
                pffn_w,
                w_r,
                bias,
                router_mode=router_mode,
                topk=topk,
            )
            return r_bf16, None, None, smid, tk_u8, tk_w

        def _call_b2(r_bf16_in, r_fp8_in, sc_in, half_idx: int | None = None):
            if b2_fp8_lhs:
                if b2_layout == "rowtile":
                    if half_idx is not None:
                        ht = r_fp8_in.shape[0] // 2
                        sl = slice(0, ht) if half_idx == 0 else slice(ht, 2 * ht)
                        r_fp8_in, sc_in = r_fp8_in[sl], sc_in[sl]
                    return pallas_wpool_prenorm_int8_quant_fp8_rowtile(
                        r_fp8_in, sc_in, wp_fp8, wp_sc, pe_w
                    )
                return pallas_wpool_prenorm_int8_quant_fp8_nstream(
                    r_fp8_in,
                    sc_in,
                    wp_fp8,
                    wp_sc,
                    pe_w,
                    pack_sc_in_i8=b2_i8pack,
                    half_idx=half_idx,
                )
            if b2_layout == "rowtile":
                if half_idx is not None:
                    ht = r_bf16_in.shape[0] // 2
                    sl = slice(0, ht) if half_idx == 0 else slice(ht, 2 * ht)
                    r_bf16_in = r_bf16_in[sl]
                return pallas_wpool_prenorm_int8_quant_rowtile(
                    r_bf16_in, wp_fp8, wp_sc, pe_w
                )
            return pallas_wpool_prenorm_int8_quant_nstream(
                r_bf16_in, wp_fp8, wp_sc, pe_w, half_idx=half_idx
            )

        if b2_two_half:
            half_tok = t_local // 2
            if b1_two_half:
                r_bf16_0, r_fp8_0, r_sc_0, smid_0, tk_u8_0, tk_w_0 = _call_b1(
                    attn_s[:half_tok], stream_s[:half_tok]
                )
                i8_0, sc0_1d = _call_b2(r_bf16_0, r_fp8_0, r_sc_0, half_idx=None)
                if b2_i8pack:
                    i8_0, smid_0, tk_u8_0, tk_w_0 = jax.lax.optimization_barrier(
                        (i8_0, smid_0, tk_u8_0, tk_w_0)
                    )
                else:
                    i8_0, sc0_1d, smid_0, tk_u8_0, tk_w_0 = (
                        jax.lax.optimization_barrier(
                            (i8_0, sc0_1d, smid_0, tk_u8_0, tk_w_0)
                        )
                    )
                ag_i8_0 = jax.lax.all_gather(
                    i8_0[None, ...], axis_name=expert_axis, axis=0, tiled=True
                )
                if not b2_pack_sc and not b2_i8pack:
                    ag_sc_0 = jax.lax.psum(
                        jnp.where(rank_mask_2d, sc0_1d[None, :], jnp.bfloat16(0.0)),
                        axis_name=expert_axis,
                    )
                a_1, s_1, _ = jax.lax.optimization_barrier(
                    (attn_s[half_tok:], stream_s[half_tok:], i8_0)
                )
                r_bf16_1, r_fp8_1, r_sc_1, smid_1, tk_u8_1, tk_w_1 = _call_b1(a_1, s_1)
                stream_shard_mid = jnp.concatenate([smid_0, smid_1], axis=0)
                local_topk_ids_u8 = jnp.concatenate([tk_u8_0, tk_u8_1], axis=0)
                local_topk_weights = jnp.concatenate([tk_w_0, tk_w_1], axis=0)
                global_topk_u8 = jax.lax.all_gather(
                    local_topk_ids_u8, axis_name=expert_axis, axis=0, tiled=True
                )
                if b2_fp8_lhs:
                    r_fp8_1, r_sc_1, _ = jax.lax.optimization_barrier(
                        (r_fp8_1, r_sc_1, global_topk_u8)
                    )
                    i8_1, sc1_1d = _call_b2(None, r_fp8_1, r_sc_1, half_idx=None)
                else:
                    r_bf16_1, _ = jax.lax.optimization_barrier(
                        (r_bf16_1, global_topk_u8)
                    )
                    i8_1, sc1_1d = _call_b2(r_bf16_1, None, None, half_idx=None)
            else:
                (
                    router_in_bf16,
                    router_in_fp8,
                    router_in_sc_pad,
                    stream_shard_mid,
                    local_topk_ids_u8,
                    local_topk_weights,
                ) = _call_b1(attn_s, stream_s)
                global_topk_u8 = jax.lax.all_gather(
                    local_topk_ids_u8, axis_name=expert_axis, axis=0, tiled=True
                )
                if b2_fp8_lhs:
                    r_fp8_0, r_sc_0, _ = jax.lax.optimization_barrier(
                        (router_in_fp8, router_in_sc_pad, global_topk_u8)
                    )
                    i8_0, sc0_1d = _call_b2(None, r_fp8_0, r_sc_0, half_idx=0)
                else:
                    r_bf16_0, _ = jax.lax.optimization_barrier(
                        (router_in_bf16, global_topk_u8)
                    )
                    i8_0, sc0_1d = _call_b2(r_bf16_0, None, None, half_idx=0)

                if b2_i8pack:
                    i8_0 = jax.lax.optimization_barrier(i8_0)
                else:
                    i8_0, sc0_1d = jax.lax.optimization_barrier((i8_0, sc0_1d))
                ag_i8_0 = jax.lax.all_gather(
                    i8_0[None, ...], axis_name=expert_axis, axis=0, tiled=True
                )
                if not b2_pack_sc and not b2_i8pack:
                    ag_sc_0 = jax.lax.psum(
                        jnp.where(rank_mask_2d, sc0_1d[None, :], jnp.bfloat16(0.0)),
                        axis_name=expert_axis,
                    )

                if b2_fp8_lhs:
                    if b2_i8pack:
                        r_fp8_1, r_sc_1, _ = jax.lax.optimization_barrier(
                            (router_in_fp8, router_in_sc_pad, i8_0)
                        )
                        i8_1, _ = _call_b2(None, r_fp8_1, r_sc_1, half_idx=1)
                        sc1_1d = None
                    else:
                        r_fp8_1, r_sc_1, _, _ = jax.lax.optimization_barrier(
                            (router_in_fp8, router_in_sc_pad, i8_0, sc0_1d)
                        )
                        i8_1, sc1_1d = _call_b2(None, r_fp8_1, r_sc_1, half_idx=1)
                else:
                    r_bf16_1, _, _ = jax.lax.optimization_barrier(
                        (router_in_bf16, i8_0, sc0_1d)
                    )
                    i8_1, sc1_1d = _call_b2(r_bf16_1, None, None, half_idx=1)

            if b2_i8pack:
                i8_1 = jax.lax.optimization_barrier(i8_1)
            else:
                i8_1, sc1_1d = jax.lax.optimization_barrier((i8_1, sc1_1d))

            ag_i8_1 = jax.lax.all_gather(
                i8_1[None, ...], axis_name=expert_axis, axis=0, tiled=True
            )
            if not b2_i8pack:
                if b2_pack_sc:
                    sc01_1d = jnp.concatenate([sc0_1d, sc1_1d], axis=0)
                    ag_sc_01 = jax.lax.psum(
                        jnp.where(rank_mask_2d, sc01_1d[None, :], jnp.bfloat16(0.0)),
                        axis_name=expert_axis,
                    )
                    ag_sc_0 = ag_sc_01[:, :half_tok]
                    ag_sc_1 = ag_sc_01[:, half_tok:]
                else:
                    ag_sc_1 = jax.lax.psum(
                        jnp.where(rank_mask_2d, sc1_1d[None, :], jnp.bfloat16(0.0)),
                        axis_name=expert_axis,
                    )

            hs_4d = jnp.empty((ep_size, 2, half_tok, he_dim), dtype=jnp.bfloat16)
            local_topk_ids_u8_b, global_topk_u8_b, hs_4d, _ = (
                jax.lax.optimization_barrier(
                    (local_topk_ids_u8, global_topk_u8, hs_4d, i8_1)
                )
            )
            if b2_deq0_first:
                if b2_i8pack:
                    hs_4d = dequant_into_half_packed_1way(hs_4d, ag_i8_0, half_idx=0)
                else:
                    hs_4d = _dequant_into_half(hs_4d, ag_i8_0, ag_sc_0, half_idx=0)
                local_topk_ids = local_topk_ids_u8_b.astype(jnp.int32)
                perm_c = _stable_argsort_expert_ids(local_topk_ids.reshape(-1))
                inv_perm_c = (
                    _inverse_permutation(perm_c)
                    .reshape(t_local, topk)
                    .astype(jnp.int32)
                )
                global_topk_ids = global_topk_u8_b.astype(jnp.int32)
                lhs_indices, group_sizes, group_start_arg, _ = (
                    compute_block_scatter_routing(
                        global_topk_ids,
                        go_val,
                        my_id,
                        ep_size=ep_size,
                        num_local_experts=num_local_experts,
                        topk=topk,
                    )
                )
                hs_4d, inv_perm_c, lhs_indices, group_sizes, group_start_arg = (
                    jax.lax.optimization_barrier(
                        (hs_4d, inv_perm_c, lhs_indices, group_sizes, group_start_arg)
                    )
                )
            else:
                local_topk_ids = local_topk_ids_u8_b.astype(jnp.int32)
                perm_c = _stable_argsort_expert_ids(local_topk_ids.reshape(-1))
                inv_perm_c = (
                    _inverse_permutation(perm_c)
                    .reshape(t_local, topk)
                    .astype(jnp.int32)
                )
                global_topk_ids = global_topk_u8_b.astype(jnp.int32)
                lhs_indices, group_sizes, group_start_arg, _ = (
                    compute_block_scatter_routing(
                        global_topk_ids,
                        go_val,
                        my_id,
                        ep_size=ep_size,
                        num_local_experts=num_local_experts,
                        topk=topk,
                    )
                )
                hs_4d, inv_perm_c, lhs_indices, group_sizes, group_start_arg = (
                    jax.lax.optimization_barrier(
                        (hs_4d, inv_perm_c, lhs_indices, group_sizes, group_start_arg)
                    )
                )
                if b2_i8pack:
                    hs_4d = dequant_into_half_packed_1way(hs_4d, ag_i8_0, half_idx=0)
                else:
                    hs_4d = _dequant_into_half(hs_4d, ag_i8_0, ag_sc_0, half_idx=0)

            if b2_i8pack:
                hs_4d = dequant_into_half_packed_1way(hs_4d, ag_i8_1, half_idx=1)
            else:
                hs_4d = _dequant_into_half(hs_4d, ag_i8_1, ag_sc_1, half_idx=1)
            hidden_states_3d = hs_4d.reshape(ep_size * t_local, he_dim // 128, 128)
        else:
            (
                router_in_bf16,
                router_in_fp8,
                router_in_sc_pad,
                stream_shard_mid,
                local_topk_ids_u8,
                local_topk_weights,
            ) = _call_b1(attn_s, stream_s)
            global_topk_u8 = jax.lax.all_gather(
                local_topk_ids_u8, axis_name=expert_axis, axis=0, tiled=True
            )
            i8_all, sc_1d = _call_b2(
                router_in_bf16, router_in_fp8, router_in_sc_pad, half_idx=None
            )
            ag_i8 = jax.lax.all_gather(
                i8_all, axis_name=expert_axis, axis=0, tiled=True
            )
            ag_i8_data, ag_sc = _unpack_ag_i8_and_scale(
                ag_i8, sc_1d, expert_axis=expert_axis, b2_i8pack=b2_i8pack, he_dim=he_dim
            )
            local_topk_ids = local_topk_ids_u8.astype(jnp.int32)
            perm_c = _stable_argsort_expert_ids(local_topk_ids.reshape(-1))
            inv_perm_c = (
                _inverse_permutation(perm_c).reshape(t_local, topk).astype(jnp.int32)
            )
            global_topk_ids = global_topk_u8.astype(jnp.int32)
            lhs_indices, group_sizes, group_start_arg, _ = (
                compute_block_scatter_routing(
                    global_topk_ids,
                    go_val,
                    my_id,
                    ep_size=ep_size,
                    num_local_experts=num_local_experts,
                    topk=topk,
                )
            )
            hidden_states_3d = (ag_i8_data.astype(jnp.bfloat16) * ag_sc).reshape(
                ep_size * t_local, he_dim // 128, 128
            )

        return (
            hidden_states_3d,
            stream_shard_mid,
            local_topk_weights,
            inv_perm_c,
            lhs_indices,
            group_sizes,
            group_start_arg,
        )

    return jax.shard_map(
        _bridge_body,
        mesh=mesh,
        in_specs=(
            P(expert_axis, None),
            P(expert_axis, None),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(expert_axis),
        ),
        out_specs=(
            P(),
            P(expert_axis, None),
            P(expert_axis, None),
            P(expert_axis, None),
            P(),
            P(),
            P(),
        ),
        check_vma=False,
    )(
        attn_out_sharded,
        stream_sharded,
        alpha_attn,
        beta_attn,
        pre_ffn_norm_w,
        wrouter,
        e_score_bias,
        wpool_fp8,
        wpool_scale,
        pre_expert_norm_w,
        group_offset,
    )


def _should_unsplit_d_with_next_in_gather(
    *,
    ep_size: int,
    d_layout: str,
    d_tok_tile: int,
    d_fp8_unpool: bool,
    d_coal: bool,
    d_ik_ag: bool,
    has_w4_wu: bool,
    t_local: int,
    next_in_gather_rows: int,
) -> bool:
    """Return True when unsplit D + xor1_xytorus_ag_tp8 beats split D + SparseCore AG."""
    return (
        ep_size == 8
        and d_layout == "4slab"
        and d_tok_tile == 128
        and d_fp8_unpool
        and not d_coal
        and not d_ik_ag
        and not has_w4_wu
        and t_local == 1024
        and next_in_gather_rows in (256, 384)
    )


def _d_with_next_in_gather(
    *,
    d_fn,
    d_args,
    rows0: int,
    split: bool,
    axis_name,
    gather_static_fp8: bool = False,
    prefer_unsplit_xor1: bool = False,
):
    """Kernel D with the first ``rows0`` rows of next_attn_in all-gathered: (new_stream, rest, gathered)."""
    from sglang_tpu.kernels.xor1_bridge_all_gather import xor1_bridge_all_gather

    # Split _d_with_next_in_gather overlaps AG with Kernel D Part 2 only when AG runs on
    # SparseCore (jax.lax.all_gather); XOR1_BRIDGE_AG=4 is MoE-only and keeps D on SparseCore.
    # For TP=8 t_local==1024 with rows0 in (256, 384), Part 2 (<=768 rows) fails to amortize
    # reloading 32 MiB wunpool_fp8, so unsplit D + xor1_xytorus_ag_tp8 wins (-21..-38 us/L).
    bridge_ag_mode = envs.SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG.get()
    under_d_mode = envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_UNDER_D.get()
    moe_ag_mode = envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE.get()
    if (
        prefer_unsplit_xor1
        and bridge_ag_mode in (0, 3)
        and moe_ag_mode <= 0
        and not under_d_mode
    ):
        split = False
        use_xor1 = True
        xor1_xy_torus = True
    else:
        use_xor1 = bool(under_d_mode) if split else (bridge_ag_mode in (1, 2, 3))
        xor1_xy_torus = (bridge_ag_mode >= 3) or (
            bool(under_d_mode) and bridge_ag_mode == 0
        )

    def _prep_part0(x_part):
        if gather_static_fp8 and x_part.dtype != jnp.float8_e4m3fn:
            return jnp.clip(
                x_part.astype(jnp.float32) * jnp.float32(32.0), -448.0, 448.0
            ).astype(jnp.float8_e4m3fn)
        return x_part

    def _ag_d(x_part):
        x_ag = _prep_part0(x_part)
        if use_xor1:
            return xor1_bridge_all_gather(
                x_ag, axis_name=axis_name, tiled=False, xy_torus=xor1_xy_torus
            )
        return jax.lax.all_gather(x_ag, axis_name, axis=0, tiled=False)


    if not split:  # rows0 not on a D tile boundary: same outputs, no overlap
        new_stream, next_in = d_fn(*d_args)
        gathered = _ag_d(next_in[:rows0])
        return new_stream, next_in[rows0:], gathered
    stream_0, next_in_0 = d_fn(*d_args, num_rows=rows0)
    # Issued before the second D call so the SparseCore all-gather runs under it.
    gathered = _ag_d(next_in_0)
    new_stream, next_in_rest = d_fn(*d_args, row_start=rows0, stream_out=stream_0)
    return new_stream, next_in_rest, gathered


def _resolve_b2_pipe_chunks(
    spec: str, t_local: int, ep_size: int = 8
) -> tuple[int, ...] | None:
    """Resolve opt-in B2 multi-chunk pipelining schedule for ``t_local``, or None for fallback."""
    clean = spec.strip()
    clean_l = clean.lower()
    if not clean or clean_l == "fused":
        return None
    if clean_l in ("auto", "legacy", "pow2"):
        if t_local == 256:
            return (128, 128)
        if t_local == 512:
            return (256, 256) if ep_size >= 16 else None
        if t_local == 1024:
            return (512, 512)
        if t_local == 1536:
            return (256, 512, 512, 256) if ep_size >= 16 else (512, 512, 512)
        if t_local == 2048:
            return (512, 1024, 512) if (clean_l == "pow2" or ep_size >= 16) else (512, 512, 512, 512)
        if t_local == 4096 and clean_l == "pow2":
            return (512, 1024, 2048, 512)
        if t_local == 4096 and clean_l == "auto":
            return (512, 1536, 1536, 512)
        if t_local == 8192 and clean_l == "pow2":
            return (
                (1024, 2048, 2048, 2048, 1024)
                if ep_size <= 8
                else (512, 1024, 2048, 2048, 2048, 512)
            )
        if t_local == 8192 and clean_l == "auto":
            return (
                (1024, 2048, 2048, 2048, 1024)
                if ep_size <= 8
                else (512, 1536, 3072, 2560, 512)
            )
        if t_local >= 2560 and t_local % 512 == 0:
            rem = t_local - 1024
            mid = (1024,) * (rem // 1024) + ((512,) if (rem % 1024) else ())
            return (512, *mid, 512)
        return None
    clauses = [c.strip() for c in clean.split(";") if c.strip()]
    matched: tuple[int, ...] | None = None
    for clause in clauses:
        target_t: int | None = None
        sched = clause
        if ":" in clause:
            lhs, sched = clause.split(":", 1)
            target_t = int(lhs.strip())
            if target_t <= 0 or target_t % 128 != 0:
                raise ValueError(
                    f"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS={spec!r} target_t={target_t} must be a positive multiple of 128"
                )
        parts = [p.strip() for p in sched.split(",") if p.strip()]
        if len(parts) < 2:
            raise ValueError(
                f"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS={spec!r} must be 'auto', 'legacy', or >=2 comma-separated ints"
            )
        chunks = tuple(int(p) for p in parts)
        if any(c <= 0 or c % 128 != 0 for c in chunks):
            raise ValueError(
                f"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS={spec!r} chunks must be positive multiples of 128"
            )
        if target_t is not None and sum(chunks) != target_t:
            raise ValueError(
                f"SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS={spec!r} clause {clause!r} sum {sum(chunks)} != {target_t}"
            )
        if matched is None and sum(chunks) == t_local:
            matched = chunks
    return matched


_MOE_MICRO_CHUNK_MAX_SAFE_M = 524_288


def _resolve_moe_micro_chunks(
    t_local: int,
    ep_size: int,
    topk: int,
    *,
    max_safe_m: int | None = None,
) -> tuple[int, int]:
    """Return ``(n_chunks, chunk_t_local)`` keeping each MoE call ``<= max_safe_m`` routed rows."""
    eff_max_m = _MOE_MICRO_CHUNK_MAX_SAFE_M if max_safe_m is None else max_safe_m
    size_m_full = ep_size * t_local * topk
    if size_m_full <= eff_max_m:
        return 1, t_local
    min_chunks = (size_m_full + eff_max_m - 1) // eff_max_m
    for align in (256, 128):
        if t_local % align != 0:
            continue
        for n_c in range(min_chunks, t_local // 128 + 1):
            if t_local % n_c == 0:
                c_tok = t_local // n_c
                if c_tok % align == 0 and ep_size * c_tok * topk <= eff_max_m:
                    return n_c, c_tok
    return 1, t_local


_DEFAULT_TOPK_PRUNE_CFG: tuple[float, float, float, float, float] = (
    1.0,
    0.0,
    8.0,
    8.0,
    1.0,
)


def parse_prefill_topk_prune_spec(
    spec: str,
    num_layers: int = 62,
) -> list[tuple[float, float, float, float, float]]:
    """Parse ``SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE`` into per-layer ``f32[5]`` tuples.

    Format: semicolon-separated clauses of ``<layers>=<cum_mass>:<min_p>:<min_k>:<max_k>[:<renorm>]``
    or a single bare ``<cum_mass>:<min_p>:<min_k>:<max_k>[:<renorm>]`` applied to all layers.
    """
    import math

    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    out: list[tuple[float, float, float, float, float]] = [
        _DEFAULT_TOPK_PRUNE_CFG
    ] * num_layers
    clean = (spec or "").strip()
    if not clean:
        return out

    def _parse_cfg(raw_cfg: str) -> tuple[float, float, float, float, float]:
        fields = [f.strip() for f in raw_cfg.split(":")]
        if len(fields) not in (4, 5):
            raise ValueError(
                f"Invalid PREFILL_TOPK_PRUNE config {raw_cfg!r}: "
                "expected cum_mass:min_p:min_k:max_k[:renorm]"
            )
        cum_mass = float(fields[0])
        min_p = float(fields[1])
        min_k_i = int(fields[2])
        max_k_i = int(fields[3])
        renorm_val = float(fields[4]) if len(fields) == 5 else 1.0
        if not (math.isfinite(cum_mass) and 0.0 < cum_mass <= 1.0):
            raise ValueError(
                f"PREFILL_TOPK_PRUNE cum_mass={cum_mass!r} must be in (0, 1]"
            )
        if not (math.isfinite(min_p) and 0.0 <= min_p <= 1.0):
            raise ValueError(f"PREFILL_TOPK_PRUNE min_p={min_p!r} must be in [0, 1]")
        if not (1 <= min_k_i <= max_k_i <= 8):
            raise ValueError(
                f"PREFILL_TOPK_PRUNE min_k={min_k_i}, max_k={max_k_i} must satisfy 1 <= min_k <= max_k <= 8"
            )
        if renorm_val not in (0.0, 1.0):
            raise ValueError(
                f"PREFILL_TOPK_PRUNE renorm={fields[4]!r} must be 0 or 1"
            )
        return (cum_mass, min_p, float(min_k_i), float(max_k_i), renorm_val)

    def _parse_layers(raw_sel: str) -> list[int]:
        sel = raw_sel.strip().lower()
        if sel in ("all", "*", "default"):
            return list(range(num_layers))
        if not sel:
            raise ValueError(f"Empty layer selector in PREFILL_TOPK_PRUNE={spec!r}")
        indices: list[int] = []
        for item in sel.split(","):
            tok = item.strip()
            if not tok:
                raise ValueError(f"Empty item in layer selector {raw_sel!r}")
            if "-" in tok:
                bounds = tok.split("-")
                if len(bounds) != 2:
                    raise ValueError(f"Invalid layer range {tok!r} in {spec!r}")
                lo, hi = int(bounds[0]), int(bounds[1])
                if lo < 0 or hi < lo or hi >= num_layers:
                    raise ValueError(
                        f"Layer range {tok!r} out of [0, {num_layers - 1}] in {spec!r}"
                    )
                indices.extend(range(lo, hi + 1))
            else:
                idx = int(tok)
                if idx < 0 or idx >= num_layers:
                    raise ValueError(
                        f"Layer index {idx} out of [0, {num_layers - 1}] in {spec!r}"
                    )
                indices.append(idx)
        return indices

    clauses = [c.strip() for c in clean.split(";") if c.strip()]
    if not clauses:
        return out
    if len(clauses) == 1 and "=" not in clauses[0]:
        cfg = _parse_cfg(clauses[0])
        return [cfg] * num_layers
    for clause in clauses:
        if "=" not in clause:
            raise ValueError(
                f"PREFILL_TOPK_PRUNE clause {clause!r} in {spec!r} must use <layers>=<cfg>"
            )
        sel_str, cfg_str = clause.split("=", 1)
        cfg = _parse_cfg(cfg_str)
        for l_idx in _parse_layers(sel_str):
            out[l_idx] = cfg
    return out


def parse_prefill_topk_prune_strag_spec(
    spec: str,
    num_layers: int = 62,
) -> list[tuple[float, float, float, float, float, float, float, float, float, float]]:
    """Parse ``PREFILL_TOPK_PRUNE`` with optional ``@strag:`` or ``@snap:`` suffixes.

    Formats:
      - ``@strag:<ep_thresh>:<cum>:<min_p>:<min_k>:<max_k>`` (``cfg[5] = +ep_thresh > 0``)
      - ``@snap:<ep_thresh>:<snap_max>:<cum>:<min_p>:<min_k>:<max_k>`` (post-base-pruning
        256-expert 128-boundary tile-snap; ``cfg[5] = -(snap_max * 64 + ep_thresh) < 0``,
        with ``1 <= snap_max <= 128`` and ``0 < ep_thresh < 64``; ``snap_max=128`` snaps all
        experts on overloaded tile-cost ranks, ``1..127`` snaps only ``0 < (cnt & 127) <= snap_max``).

    Returns per-layer 10-tuples ``(cum, min_p, min_k, max_k, renorm, mode_thresh, s_cum, s_min_p, s_min_k, s_max_k)``.
    When omitted on a clause, ``mode_thresh=0.0`` disables straggler/snap tightening.
    """
    import math

    clean = (spec or "").strip()
    base_only_clauses: list[str] = []
    strag_by_clause: list[tuple[float, float, float, float, float]] = []
    for clause in [c.strip() for c in clean.split(";") if c.strip()]:
        if "@strag:" in clause and "@snap:" in clause:
            raise ValueError(
                f"PREFILL_TOPK_PRUNE clause {clause!r} cannot combine @strag: and @snap:"
            )
        if "@snap:" in clause:
            base_part, snap_part = clause.split("@snap:", 1)
            fields = [f.strip() for f in snap_part.split(":")]
            if len(fields) != 6:
                raise ValueError(
                    f"Invalid @snap config {snap_part!r}: "
                    "expected ep_thresh:snap_max:cum_mass:min_p:min_k:max_k"
                )
            ep_th = float(fields[0])
            snap_max = int(fields[1])
            s_cum = float(fields[2])
            s_min_p = float(fields[3])
            s_min_k = int(fields[4])
            s_max_k = int(fields[5])
            if not (math.isfinite(ep_th) and 0.0 < ep_th <= 32.0):
                raise ValueError(f"@snap ep_thresh={ep_th!r} must be in (0, 32]")
            if not (1 <= snap_max <= 128):
                raise ValueError(f"@snap snap_max={snap_max!r} must be in [1, 128]")
            if not (math.isfinite(s_cum) and 0.0 < s_cum <= 1.0):
                raise ValueError(f"@snap cum_mass={s_cum!r} must be in (0, 1]")
            if not (math.isfinite(s_min_p) and 0.0 <= s_min_p <= 1.0):
                raise ValueError(f"@snap min_p={s_min_p!r} must be in [0, 1]")
            if not (1 <= s_min_k <= s_max_k <= 8):
                raise ValueError(
                    f"@snap min_k={s_min_k}, max_k={s_max_k} must satisfy 1 <= min_k <= max_k <= 8"
                )
            encoded_thresh = -(float(snap_max) * 64.0 + ep_th)
            base_only_clauses.append(base_part.strip())
            strag_by_clause.append(
                (encoded_thresh, s_cum, s_min_p, float(s_min_k), float(s_max_k))
            )
        elif "@strag:" in clause:
            base_part, strag_part = clause.split("@strag:", 1)
            fields = [f.strip() for f in strag_part.split(":")]
            if len(fields) != 5:
                raise ValueError(
                    f"Invalid @strag config {strag_part!r}: expected ep_thresh:cum_mass:min_p:min_k:max_k"
                )
            ep_th = float(fields[0])
            s_cum = float(fields[1])
            s_min_p = float(fields[2])
            s_min_k = int(fields[3])
            s_max_k = int(fields[4])
            if not (math.isfinite(ep_th) and ep_th > 0.0):
                raise ValueError(f"@strag ep_thresh={ep_th!r} must be > 0")
            if not (math.isfinite(s_cum) and 0.0 < s_cum <= 1.0):
                raise ValueError(f"@strag cum_mass={s_cum!r} must be in (0, 1]")
            if not (math.isfinite(s_min_p) and 0.0 <= s_min_p <= 1.0):
                raise ValueError(f"@strag min_p={s_min_p!r} must be in [0, 1]")
            if not (1 <= s_min_k <= s_max_k <= 8):
                raise ValueError(
                    f"@strag min_k={s_min_k}, max_k={s_max_k} must satisfy 1 <= min_k <= max_k <= 8"
                )
            base_only_clauses.append(base_part.strip())
            strag_by_clause.append(
                (ep_th, s_cum, s_min_p, float(s_min_k), float(s_max_k))
            )
        else:
            base_only_clauses.append(clause)
            strag_by_clause.append((0.0, 1.0, 0.0, 8.0, 8.0))

    base_cfgs = parse_prefill_topk_prune_spec(";".join(base_only_clauses), num_layers=num_layers)
    out = [(*b, 0.0, 1.0, 0.0, 8.0, 8.0) for b in base_cfgs]
    if not base_only_clauses:
        return out
    if len(base_only_clauses) == 1 and "=" not in base_only_clauses[0]:
        return [(*base_cfgs[0], *strag_by_clause[0])] * num_layers
    for clause, s_cfg in zip(base_only_clauses, strag_by_clause):
        sel_str, _ = clause.split("=", 1)
        for item in sel_str.strip().lower().split(","):
            tok = item.strip()
            if tok in ("all", "*", "default"):
                for l_idx in range(num_layers):
                    out[l_idx] = (*base_cfgs[l_idx], *s_cfg)
            elif "-" in tok:
                lo, hi = (int(x) for x in tok.split("-", 1))
                for l_idx in range(lo, hi + 1):
                    out[l_idx] = (*base_cfgs[l_idx], *s_cfg)
            else:
                l_idx = int(tok)
                out[l_idx] = (*base_cfgs[l_idx], *s_cfg)
    return out


def _apply_prefill_topk_prune_chunk(
    tk_u8: jax.Array,
    tk_w: jax.Array,
    cfg_5: jax.Array,
    *,
    topk: int,
    overloaded_ep: jax.Array | None = None,
    strag_cfg_4: jax.Array | None = None,
    num_local_experts: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Prune ``[n_tok, topk]`` routing slots using traced ``f32[5]`` dynamic-K thresholds."""
    if topk > 8:
        raise ValueError(f"PREFILL_TOPK_PRUNE requires topk <= 8, got {topk}")
    cum_mass = cfg_5[0]
    min_p = cfg_5[1]
    min_k = cfg_5[2]
    max_k = cfg_5[3]
    renorm = cfg_5[4]

    w_f32 = tk_w.astype(jnp.float32)
    slot_iota = jnp.arange(topk, dtype=jnp.int32)
    idx_bcast = jnp.broadcast_to(slot_iota[None, :], w_f32.shape)
    if overloaded_ep is not None and strag_cfg_4 is not None:
        ep_ids = tk_u8.astype(jnp.int32) // num_local_experts
        if int(overloaded_ep.shape[0]) <= 30:
            ep_bits = jnp.int32(1) << jnp.arange(
                int(overloaded_ep.shape[0]), dtype=jnp.int32
            )
            strag_mask = jnp.sum(
                jnp.where(overloaded_ep, ep_bits, jnp.int32(0)), dtype=jnp.int32
            )
            is_strag_u = (
                jax.lax.shift_right_logical(strag_mask, ep_ids) & jnp.int32(1)
            )
        else:
            is_strag_u = overloaded_ep[ep_ids].astype(jnp.int32)
        packed_in = jax.lax.shift_left(idx_bcast, jnp.int32(1)) | is_strag_u
        neg_w_sorted, packed_out = jax.lax.sort(
            (-w_f32, packed_in), dimension=-1, num_keys=1
        )
        order = jax.lax.shift_right_logical(packed_out, jnp.int32(1))
        is_strag = (packed_out & jnp.int32(1)) != 0
        eff_cum = jnp.where(is_strag, strag_cfg_4[0], cum_mass)
        eff_min_p = jnp.where(is_strag, strag_cfg_4[1], min_p)
        eff_min_k = jnp.where(is_strag, strag_cfg_4[2], min_k)
        eff_max_k = jnp.where(is_strag, strag_cfg_4[3], max_k)
    else:
        neg_w_sorted, order = jax.lax.sort(
            (-w_f32, idx_bcast), dimension=-1, num_keys=1
        )
        eff_cum, eff_min_p, eff_min_k, eff_max_k = cum_mass, min_p, min_k, max_k
    w_sorted = -neg_w_sorted
    total_w = jnp.maximum(jnp.sum(w_sorted, axis=-1, keepdims=True), jnp.float32(1e-20))
    rel_w = w_sorted / total_w
    cum_before = jnp.cumsum(rel_w, axis=-1) - rel_w
    ranks = slot_iota.astype(jnp.float32)[None, :]
    keep_sorted = (ranks < eff_max_k) & (
        (ranks < eff_min_k) | ((cum_before < eff_cum) & (rel_w >= eff_min_p))
    )
    bit_weights = (jnp.int32(1) << slot_iota)[None, :]
    mask_i32 = jnp.sum(
        jnp.where(keep_sorted, jax.lax.shift_left(jnp.int32(1), order), jnp.int32(0)),
        axis=-1,
        dtype=jnp.int32,
    )
    keep = (mask_i32[:, None] & bit_weights) != jnp.int32(0)

    w_kept = jnp.where(keep, w_f32, jnp.float32(0.0))
    kept_sum = jnp.sum(w_kept, axis=-1, keepdims=True)
    all_kept = jnp.all(keep, axis=-1, keepdims=True)
    scale = total_w / jnp.maximum(kept_sum, jnp.float32(1e-20))
    w_norm = (w_kept * scale).astype(tk_w.dtype)
    do_renorm = (~all_kept) & (renorm >= jnp.float32(0.5))
    tk_w_out = jnp.where(
        do_renorm, w_norm, jnp.where(all_kept, tk_w, w_kept.astype(tk_w.dtype))
    )
    mask_bytes = mask_i32.astype(jnp.uint8)
    return tk_u8, tk_w_out, mask_bytes


def _apply_prefill_topk_prune_strag(
    tk_u8_all: jax.Array,
    tk_w_all: jax.Array,
    cfg_10: jax.Array,
    *,
    topk: int,
    ep_size: int,
    num_local_experts: int,
    axis_name: str,
    eplb_replicas: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Branchless EP-straggler (``@strag:``) or 128-boundary tile-snap (``@snap:``) Dynamic-K pruning.

    Emits a single ``stablehlo.sort``, a single ``lax.psum`` (``int32[num_exp]``), zero
    ``stablehlo.case``/``if``, and zero ``stablehlo.gather``/``dynamic_slice`` ops.
    """
    if topk > 8:
        raise ValueError(f"PREFILL_TOPK_PRUNE requires topk <= 8, got {topk}")
    num_exp = ep_size * num_local_experts
    if num_exp <= 0 or num_exp > 65536:
        raise ValueError(f"PREFILL_TOPK_PRUNE requires 0 < num_experts <= 65536, got {num_exp}")
    pack_shift = 8 if num_exp <= 256 else 16
    exp_mask = (1 << pack_shift) - 1

    cum_mass, min_p, min_k, max_k, renorm = (
        cfg_10[0],
        cfg_10[1],
        cfg_10[2],
        cfg_10[3],
        cfg_10[4],
    )
    mode_th = cfg_10[5]
    is_snap_mode = mode_th < jnp.float32(0.0)
    abs_v = jnp.maximum(-mode_th, jnp.float32(0.0))
    snap_max = jnp.floor(abs_v * jnp.float32(1.0 / 64.0)).astype(jnp.int32)
    snap_ep_th = abs_v - snap_max.astype(jnp.float32) * jnp.float32(64.0)

    w_f32 = tk_w_all.astype(jnp.float32)
    slot_iota = jnp.arange(topk, dtype=jnp.int32)
    idx_bcast = jnp.broadcast_to(slot_iota[None, :], w_f32.shape)
    exp_ids = tk_u8_all.astype(jnp.int32)
    packed_in = jax.lax.shift_left(idx_bcast, jnp.int32(pack_shift)) | exp_ids
    neg_w_sorted, packed_out = jax.lax.sort(
        (-w_f32, packed_in), dimension=-1, num_keys=1
    )
    order = jax.lax.shift_right_logical(packed_out, jnp.int32(pack_shift))
    exp_sorted = packed_out & jnp.int32(exp_mask)
    w_sorted = -neg_w_sorted
    total_w = jnp.maximum(jnp.sum(w_sorted, axis=-1, keepdims=True), jnp.float32(1e-20))
    rel_w = w_sorted / total_w
    cum_before = jnp.cumsum(rel_w, axis=-1) - rel_w
    ranks = slot_iota.astype(jnp.float32)[None, :]

    base_keep_sorted = (ranks < max_k) & (
        (ranks < min_k) | ((cum_before < cum_mass) & (rel_w >= min_p))
    )
    non_rep = (
        jnp.arange(num_exp, dtype=jnp.int32) >= jnp.int32(eplb_replicas)
        if eplb_replicas > 0
        else None
    )
    use_post_base_cnt = is_snap_mode | jnp.bool_(eplb_replicas > 0)
    count_w = jnp.where(use_post_base_cnt, base_keep_sorted, jnp.bool_(True))
    _t_tok = int(tk_u8_all.shape[0])
    if num_exp == 256 and _t_tok >= 512 and (_t_tok * topk) % 128 == 0:
        loc_exp = pallas_count_experts_256(
            jnp.where(count_w, exp_sorted, jnp.int32(num_exp)),
            num_experts=num_exp,
        )
    else:
        loc_exp = jnp.sum(
            jax.nn.one_hot(exp_sorted, num_exp, dtype=jnp.int32)
            * count_w.astype(jnp.int32)[:, :, None],
            axis=(0, 1),
        )
    glb_exp = jax.lax.psum(loc_exp, axis_name=axis_name)

    # @strag: path (EPLB water-fill aware when eplb_replicas > 0; bit-exact with pre-gmm-w64 when 0)
    if non_rep is not None:
        nr_ep = jnp.sum(
            jnp.where(non_rep, glb_exp, jnp.int32(0)).reshape(
                ep_size, num_local_experts
            ),
            axis=1,
        ).astype(jnp.float32)
        rep_tot = jnp.sum(jnp.where(non_rep, jnp.int32(0), glb_exp)).astype(jnp.float32)
        r_iota = jnp.arange(ep_size, dtype=jnp.int32)
        ord_r = jnp.sum(
            (
                (nr_ep[None, :] < nr_ep[:, None])
                | (
                    (nr_ep[None, :] == nr_ep[:, None])
                    & (r_iota[None, :] < r_iota[:, None])
                )
            ).astype(jnp.int32),
            axis=1,
        )
        s_nr = jnp.sum(
            jnp.where(
                ord_r[:, None] == r_iota[None, :], nr_ep[:, None], jnp.float32(0.0)
            ),
            axis=0,
        )
        cs_nr = jnp.cumsum(s_nr)
        m_1d = r_iota + jnp.int32(1)
        k_act = jnp.maximum(
            jnp.sum(
                (m_1d.astype(jnp.float32) * s_nr - cs_nr <= rep_tot).astype(jnp.int32)
            ),
            jnp.int32(1),
        )
        sub_s = jnp.sum(jnp.where(m_1d == k_act, cs_nr, jnp.float32(0.0)))
        wl = (sub_s + rep_tot) / k_act.astype(jnp.float32)
        glb_ep = jnp.maximum(nr_ep, wl)
        mean_ep = jnp.mean(glb_ep)
        ov_ep_strag = (mode_th > jnp.float32(0.0)) & (glb_ep > (mode_th * mean_ep))
        is_exp_strag = jnp.repeat(ov_ep_strag, num_local_experts) & non_rep
    else:
        glb_ep = jnp.sum(
            glb_exp.reshape(ep_size, num_local_experts), axis=1
        ).astype(jnp.float32)
        mean_ep = jnp.mean(glb_ep)
        ov_ep_strag = (mode_th > jnp.float32(0.0)) & (glb_ep > (mode_th * mean_ep))
        is_exp_strag = jnp.repeat(ov_ep_strag, num_local_experts)

    # @snap: path (post-base-pruning 128-row half-tile units, EPLB water-level aware)
    exp_tiles = (glb_exp + jnp.int32(127)) // jnp.int32(128)
    if non_rep is not None:
        non_rep_tiles = jnp.where(non_rep, exp_tiles, jnp.int32(0))
        rank_tiles = jnp.sum(
            non_rep_tiles.reshape(ep_size, num_local_experts), axis=1
        ).astype(jnp.float32)
        mean_rt = jnp.sum(exp_tiles).astype(jnp.float32) * jnp.float32(1.0 / ep_size)
    else:
        rank_tiles = jnp.sum(
            exp_tiles.reshape(ep_size, num_local_experts), axis=1
        ).astype(jnp.float32)
        mean_rt = jnp.mean(rank_tiles)
    ov_rank = rank_tiles > (snap_ep_th * mean_rt)
    rem128 = glb_exp & jnp.int32(127)
    in_snap = (snap_max >= jnp.int32(128)) | (
        (rem128 > jnp.int32(0)) & (rem128 <= snap_max)
    )
    is_exp_snap = jnp.repeat(ov_rank, num_local_experts) & in_snap
    if non_rep is not None:
        is_exp_snap = is_exp_snap & non_rep

    is_exp_flag = jnp.where(is_snap_mode, is_exp_snap, is_exp_strag)

    n_words = (num_exp + 31) // 32
    pad_w = n_words * 32 - num_exp
    flag_pad = (
        jnp.pad(is_exp_flag, (0, pad_w), constant_values=False)
        if pad_w > 0
        else is_exp_flag
    )
    bits32 = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
    words = jnp.sum(
        jnp.where(flag_pad.reshape(n_words, 32), bits32[None, :], jnp.uint32(0)),
        axis=1,
        dtype=jnp.uint32,
    )
    e_hi = jax.lax.shift_right_logical(exp_sorted, jnp.int32(5))
    e_lo = (exp_sorted & jnp.int32(31)).astype(jnp.uint32)
    w_sel = jnp.zeros_like(exp_sorted, dtype=jnp.uint32)
    for wi in range(n_words):
        w_sel = jnp.where(e_hi == jnp.int32(wi), words[wi], w_sel)
    is_strag = (jax.lax.shift_right_logical(w_sel, e_lo) & jnp.uint32(1)) != jnp.uint32(0)

    eff_cum = jnp.where(is_strag, cfg_10[6], cum_mass)
    eff_min_p = jnp.where(is_strag, cfg_10[7], min_p)
    eff_min_k = jnp.where(is_strag, cfg_10[8], min_k)
    eff_max_k = jnp.where(is_strag, cfg_10[9], max_k)
    keep_sorted = (ranks < eff_max_k) & (
        (ranks < eff_min_k) | ((cum_before < eff_cum) & (rel_w >= eff_min_p))
    )
    bit_weights = (jnp.int32(1) << slot_iota)[None, :]
    mask_i32 = jnp.sum(
        jnp.where(keep_sorted, jax.lax.shift_left(jnp.int32(1), order), jnp.int32(0)),
        axis=-1,
        dtype=jnp.int32,
    )
    keep = (mask_i32[:, None] & bit_weights) != jnp.int32(0)
    w_kept = jnp.where(keep, w_f32, jnp.float32(0.0))
    kept_sum = jnp.sum(w_kept, axis=-1, keepdims=True)
    all_kept = jnp.all(keep, axis=-1, keepdims=True)
    scale = total_w / jnp.maximum(kept_sum, jnp.float32(1e-20))
    w_norm = (w_kept * scale).astype(tk_w_all.dtype)
    do_renorm = (~all_kept) & (renorm >= jnp.float32(0.5))
    tk_w_out = jnp.where(
        do_renorm, w_norm, jnp.where(all_kept, tk_w_all, w_kept.astype(tk_w_all.dtype))
    )
    mask_bytes = mask_i32.astype(jnp.uint8)
    return tk_u8_all, tk_w_out, mask_bytes


def _pack_topk_keep_for_ag(
    tk_u8_all: jax.Array,
    mask_bytes_all: jax.Array,
    *,
    t_local: int,
    topk: int,
) -> jax.Array:
    """Pack ``uint8[t_local, topk]`` + ``uint8[t_local]`` lane-128 aligned when possible."""
    mask_u8 = mask_bytes_all.astype(jnp.uint8)
    if topk == 8 and (t_local % 128 == 0):
        ids_128 = tk_u8_all.astype(jnp.uint8).reshape((t_local * 8) // 128, 128)
        mb_128 = mask_u8.reshape(t_local // 128, 128)
        return jnp.concatenate([ids_128, mb_128], axis=0)
    mask_rows = (t_local + topk - 1) // topk
    pad_len = mask_rows * topk - t_local
    mask_flat = (
        jnp.pad(mask_u8, (0, pad_len), constant_values=jnp.uint8(0))
        if pad_len > 0
        else mask_u8
    )
    return jnp.concatenate(
        [tk_u8_all.astype(jnp.uint8), mask_flat.reshape(mask_rows, topk)], axis=0
    )


def _finalize_topk_prune_and_ag(
    tk_u8_all: jax.Array,
    tk_w_all: jax.Array,
    cfg_5: jax.Array | None,
    *,
    axis_name: str,
    t_local: int,
    topk: int,
    num_experts: int = 256,
    eplb_replicas: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Optionally apply Dynamic-K pruning + bitmask packing before ``all_gather``."""
    if cfg_5 is None:
        ep_sz_ag = int(jax.lax.axis_size(axis_name))
        if topk == 8 and (t_local * topk) % 128 == 0:
            tk_p = tk_u8_all.reshape(-1, 128)
            rows_p = int(tk_p.shape[0])
            if (ep_sz_ag in (8, 16) and rows_p >= 32 and rows_p % 32 == 0) or (
                ep_sz_ag == 8 and rows_p == 16
            ):
                from sglang_tpu.kernels.xor1_bridge_all_gather import (
                    xor1_bridge_all_gather,
                )

                if rows_p == 16:
                    tk_pad = jnp.pad(tk_p, ((0, 16), (0, 0)))
                    global_topk_u8 = xor1_bridge_all_gather(
                        tk_pad,
                        axis_name=axis_name,
                        tiled=False,
                        xy_torus=False,
                        collective_id=29,
                    )[:, :16, :].reshape(ep_sz_ag * t_local, topk)
                else:
                    global_topk_u8 = xor1_bridge_all_gather(
                        tk_p,
                        axis_name=axis_name,
                        tiled=False,
                        xy_torus=(ep_sz_ag != 16),
                        collective_id=29,
                    ).reshape(ep_sz_ag * t_local, topk)
            else:
                global_topk_u8 = jax.lax.all_gather(
                    tk_p, axis_name=axis_name, axis=0, tiled=True
                ).reshape(ep_sz_ag * t_local, topk)
        else:
            global_topk_u8 = jax.lax.all_gather(
                tk_u8_all, axis_name=axis_name, axis=0, tiled=True
            )
        return tk_u8_all, global_topk_u8, tk_w_all
    if int(cfg_5.shape[0]) == 10:
        ep_sz = int(jax.lax.axis_size(axis_name))
        tk_u8_all, tk_w_out, mask_bytes = _apply_prefill_topk_prune_strag(
            tk_u8_all,
            tk_w_all,
            cfg_5,
            topk=topk,
            ep_size=ep_sz,
            num_local_experts=num_experts // ep_sz,
            axis_name=axis_name,
            eplb_replicas=eplb_replicas,
        )
    else:
        tk_u8_all, tk_w_out, mask_bytes = _apply_prefill_topk_prune_chunk(
            tk_u8_all, tk_w_all, cfg_5, topk=topk
        )
    packed_local = _pack_topk_keep_for_ag(
        tk_u8_all, mask_bytes, t_local=t_local, topk=topk
    )
    global_packed = jax.lax.all_gather(
        packed_local, axis_name=axis_name, axis=0, tiled=True
    )
    return packed_local, global_packed, tk_w_out


def _moe_b2_all_gather(arr, *, axis_name: str, allow_auto: bool = True):
    """MoE-internal B2 ag_i8 all-gather controlled by XOR1_AG_MOE (-1=auto) or XOR1_BRIDGE_AG >= 2."""
    bridge_mode = envs.SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG.get()
    moe_mode = envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE.get()
    eff_mode = moe_mode if moe_mode > 0 else (bridge_mode if bridge_mode >= 2 else 0)
    use_xor = (moe_mode >= 1) or (eff_mode >= 2)
    xy_torus = eff_mode >= 3
    if not use_xor and moe_mode < 0 and allow_auto:
        ep_sz = int(jax.lax.axis_size(axis_name))
        nbytes = int(arr.size) * (jax.dtypes.itemsize_bits(arr.dtype) // 8)
        if (ep_sz == 8 and nbytes <= 1024 * 4352) or (
            ep_sz == 16 and nbytes <= 512 * 4352
        ):
            use_xor = True
            xy_torus = True
    if use_xor:
        from sglang_tpu.kernels.xor1_bridge_all_gather import xor1_bridge_all_gather

        arr_2d = arr.reshape(-1, arr.shape[-1]) if arr.ndim > 2 else arr
        return xor1_bridge_all_gather(
            arr_2d, axis_name=axis_name, tiled=False, xy_torus=xy_torus
        )
    if arr.ndim == 3:
        return jax.lax.all_gather(
            arr, axis_name=axis_name, axis=0, tiled=True
        )
    return jax.lax.all_gather(
        arr[None, ...], axis_name=axis_name, axis=0, tiled=True
    )


def _allow_pallas_sortfree_routing(
    pallas_sf_rt: int,
    *,
    sortfree_prefill: bool,
    topk: int,
    ep_size: int,
    t_local: int,
    n_loc_eff: int,
    has_pad_sentinel: bool,
    eff_hoist_routing: bool,
    eff_cm_pipe: bool,
) -> bool:
    """Gate PALLAS_SORTFREE_ROUTING across EP topologies (including ep_size==16)."""
    return (
        pallas_sf_rt >= 1
        and sortfree_prefill
        and (topk & (topk - 1)) == 0
        and (ep_size * t_local) >= 256
        and (t_local >= 128)
        and (t_local % 128 == 0)
        and ((t_local * topk) % 128 == 0)
        and (n_loc_eff <= 120)
        and (eff_hoist_routing or has_pad_sentinel or eff_cm_pipe)
    )


def _allow_fused_qblock_sortfree_route(
    pallas_sf_rt: int,
    *,
    sortfree_prefill: bool,
    compact_local_sort: int,
    has_topk_prune: bool,
    needs_moe_micro_chunk: bool,
    eff_cm_pipe: bool,
    ccs_ok: bool,
    eplb_mode: str,
    num_local_experts: int,
    num_base_local: int,
    ep_size: int,
    t_tok: int,
    topk: int,
    quantum: int,
    eff_hoist_routing: bool,
    check_smem_fb_rep_cap: bool = False,
    allow_t1024: bool = False,
    allow_ep8_t1024: bool = False,
) -> bool:
    """Gate `pallas_fused_qblock_sortfree_route` on macro alignment, topk/EP, and sortfree flags."""
    if (
        has_topk_prune
        or needs_moe_micro_chunk
        or eff_cm_pipe
        or not ccs_ok
        or eplb_mode not in ("q_block", "zg_q_block", "zg_qblock")
        or num_local_experts <= num_base_local
        or pallas_sf_rt < 1
        or not sortfree_prefill
        or compact_local_sort != 1
        or (ep_size != 16 and not (allow_ep8_t1024 and ep_size == 8 and t_tok in (1024, 2048, 4096)))
        or topk != 8
        or (t_tok == 1024 and not allow_t1024)
        or num_base_local not in (16, 32)
        or not (1 <= (num_local_experts - num_base_local) <= 16)
        or (ep_size * t_tok * topk) < 65536
        or (ep_size * t_tok * topk) % 16384 != 0
        or (t_tok * topk) % 1024 != 0
        or not eff_hoist_routing
    ):
        return False
    from .routing_pallas import resolve_qblock_params

    total_elems = ep_size * t_tok * topk
    n_macro = total_elems // 16384
    n_blocks, _ = resolve_qblock_params(total_elems, ep_size, quantum)
    if not (
        n_blocks <= 256
        and n_blocks % n_macro == 0
        and (n_blocks // n_macro) in (1, 2, 4, 8, 16)
    ):
        return False
    if (
        check_smem_fb_rep_cap
        and n_blocks > 128
        and (num_local_experts - num_base_local) > 12
    ):
        return False
    return True


def fused_moe_full_bridge_and_ffn(
    attn_out_sharded: jax.Array,
    stream_sharded: jax.Array,
    alpha_attn: jax.Array,
    beta_attn: jax.Array,
    pre_ffn_norm_w: jax.Array,
    wrouter: jax.Array,
    e_score_bias: jax.Array,
    wpool_fp8: jax.Array,
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    post_expert_norm_w: jax.Array,
    group_offset: jax.Array,
    wunpool_fp8: jax.Array,
    wunpool_scale: jax.Array,
    post_ffn_norm_w: jax.Array,
    alpha_ffn: jax.Array,
    beta_ffn: jax.Array,
    next_input_norm_w: jax.Array,
    *,
    mesh: Mesh,
    topk: int = 8,
    router_mode: str = "bf16_hilo",
    b1_two_half: bool = False,
    b2_layout: str = "nstream",
    b2_fp8_lhs: bool = False,
    b2_two_half: bool = True,
    b2_pack_sc: bool = False,
    b2_i8pack: bool = False,
    b2_deq0_first: bool = False,
    hoist_routing: bool = True,
    d_layout: str = "4slab",
    d_tok_tile: int = 64,
    d_fp8_unpool: bool = False,
    d_emit_fp8_attn_in: bool = False,
    d_emit_static_fp8_attn_in: bool = False,
    d_two_half: bool = False,
    in_shard_map: bool = False,
    b2_deq0_new_buffer: bool = False,
    eplb_mode: str = "",
    valid_tokens: jax.Array | None = None,
    next_in_gather_rows: int = 0,
    next_in_gather_static_fp8: bool = False,
    ep_tp2_mode: bool = False,
    causal_chunk_stream: bool = False,
    causal_chunk_spec: str = "",
    stream_bf16: bool = False,
    topk_prune_cfg: jax.Array | None = None,
    ag_fp4_scale: float = 0.0,
    extra_ag_inputs: tuple[jax.Array, ...] = (),
    wgate_ag_overlap_mode: int | None = None,
) -> tuple[jax.Array, ...]:
    """End-to-end unified shard_map: Kernel B1 + Overlapped B2/AG/Routing + Kernel C + Kernel D.

    ``in_shard_map``: the caller already runs inside a shard_map over ``mesh`` and passes
    every argument as this device's local block (the serving path's per-rank tensors).
    ``b2_deq0_new_buffer`` (with ``b2_deq0_first``, not ``b2_i8pack``): half 0's dequant
    allocates the AG buffer, instead of aliasing a copied ``jnp.empty``.
    ``next_in_gather_rows`` (in_shard_map, 4slab D; SGLANG_TPU_MUSE_KERNEL_A1_AG_UNDER_D): D runs
    its first that many tokens, then the rest, and the first rows' next_attn_in are all-gathered
    (tiled=False, ``[ep, rows, H]``) under the second part as the next layer's first A1 chunk.
    next_attn_in then holds the remaining rows only, and the gather is appended to the outputs.

    Returns:
        new_stream_sharded: fp32[T, 8192]
        next_attn_in_sharded: bf16[T, 8192] (or fp8_e4m3fn[T, 8320/8192])
        local_topk_ids_sharded: int32[T, topk]
        local_topk_weights_sharded: bf16[T, topk]
    """
    expert_axis = get_moe_expert_axis(mesh, EXPERT)
    ep_size = get_mesh_shape_product(mesh, expert_axis)
    b2_fp8_lhs = b2_fp8_lhs or envs.SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS.get()

    def _full_body(
        attn_s,
        stream_s,
        a_attn,
        b_attn,
        pffn_w,
        w_r,
        bias,
        wp_fp8,
        wp_sc,
        pe_w,
        w1_l,
        w2_l,
        w1s_l,
        w2s_l,
        pnw_l,
        go_l,
        wu_fp8,
        wu_sc,
        post_ffn_w,
        a_ffn,
        b_ffn,
        next_in_w,
        *extra_args,
    ):
        _extra_idx = 0
        if not in_shard_map and valid_tokens is not None:
            vt_arg = extra_args[_extra_idx]
            _extra_idx += 1
        else:
            vt_arg = valid_tokens
        if not in_shard_map and topk_prune_cfg is not None:
            tkp_cfg = extra_args[_extra_idx]
            _extra_idx += 1
        else:
            tkp_cfg = topk_prune_cfg
        eff_extra_ag_n = len(extra_ag_inputs)
        extra_ag_xs = (
            extra_args[_extra_idx : _extra_idx + eff_extra_ag_n]
            if eff_extra_ag_n
            else ()
        )
        if len(extra_ag_xs) != eff_extra_ag_n:
            raise ValueError(
                f"Expected {eff_extra_ag_n} extra_ag inputs, got {len(extra_ag_xs)}"
            )
        _has_topk_prune = tkp_cfg is not None
        if _has_topk_prune and topk > 8:
            raise ValueError(f"PREFILL_TOPK_PRUNE requires topk <= 8, got {topk}")
        _has_sentinel = (vt_arg is not None) or _has_topk_prune
        gmm_layout_deq = (
            b2_deq0_new_buffer and envs.SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT.get()
        )
        dequant_1pass = (
            gmm_layout_deq and envs.SGLANG_TPU_MUSE_KERNEL_DEQUANT_1PASS.get()
        )
        b12_fast_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST", None)
        use_b12_fast = bool(b12_fast_env is not None and b12_fast_env.get())
        b2_pack_bf16_sc = (
            gmm_layout_deq
            and (not b2_fp8_lhs or use_b12_fast)
            and not b2_i8pack
            and b2_layout == "nstream"
            and envs.SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE.get()
        )
        fused_b1_b2_mode = envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2.get()
        t_local = attn_s.shape[0]
        he_dim = wp_fp8.shape[-1]
        num_base_local = max(1, int(bias.shape[0]) // ep_size)
        num_local_experts = w1_l.shape[1] if w1_l.ndim == 4 else w1_l.shape[0]
        _eplb_rep_prune = (
            num_local_experts - num_base_local
            if (
                eplb_mode
                and eplb_mode not in ("off", "perm", "zg_perm")
                and num_local_experts > num_base_local
            )
            else 0
        )
        go_l_flat = go_l.reshape(-1)
        go_val = go_l_flat[0]
        wp_layer_idx = (
            go_l_flat[1] if (wp_fp8.ndim == 3 and go_l_flat.shape[0] >= 2) else None
        )
        wu_layer_idx = (
            go_l_flat[1] if (wu_fp8.ndim == 3 and go_l_flat.shape[0] >= 2) else None
        )
        if (wp_fp8.ndim == 3 and wp_layer_idx is None) or (
            wu_fp8.ndim == 3 and wu_layer_idx is None
        ):
            raise ValueError(
                "3D wpool/wunpool stack requires 2-element group_offset [go, layer_idx]"
            )
        my_id = go_val // num_local_experts
        rank_mask_2d = jnp.arange(ep_size, dtype=jnp.int32)[:, None] == my_id
        eff_b2_two_half = b2_two_half and (t_local % 256 == 0)
        eff_hoist_routing = hoist_routing and not ep_tp2_mode

        eff_hi_pipe = (
            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_HOT_INTERLEAVE.get()
            and w1_l.ndim == 3
        )
        eff_cm_pipe = (
            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE.get()
            and (ep_size % 2 == 0)
            and w1_l.ndim == 3
            and (
                not eplb_mode
                or eplb_mode == "off"
                or num_local_experts <= num_base_local
            )
        )
        _req_cm_slots_pipe = (
            int(envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_SLOTS.get() or 1)
            if eff_cm_pipe
            else 0
        )
        eff_cm_slots_pipe = (
            1
            if (eff_cm_pipe and ep_size >= 16 and t_local > 2048)
            else (
                3
                if (
                    _req_cm_slots_pipe >= 3
                    and ep_size >= 8
                    and (ep_size & (ep_size - 1)) == 0
                )
                else (
                    2
                    if _req_cm_slots_pipe >= 2
                    else (1 if _req_cm_slots_pipe >= 1 else 0)
                )
            )
        )
        _req_cm_mode_pipe = envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_MODE.get()
        eff_cm_mode_pipe = (
            "whole"
            if (eff_cm_pipe and ep_size >= 16 and t_local > 2048)
            else _req_cm_mode_pipe
        )

        _smem_strag_pruned = bool(
            tkp_cfg is not None
            and int(tkp_cfg.shape[0]) == 10
            and _env_has_bounded_topk_prune()
        )
        from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
            resolve_static_fp8_lhs_scale,
        )

        _stream_bf16_env = getattr(
            envs, "SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16", None
        )
        eff_stream_bf16 = bool(
            stream_bf16
            or (_stream_bf16_env is not None and _stream_bf16_env.get())
        )
        stream_s_b2 = (
            stream_s.astype(jnp.bfloat16) if eff_stream_bf16 else stream_s
        )
        hidden_states_scale = None
        _pq_lhs_raw = int(
            envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8.get() or 0
        )
        _static_fp8_lhs_scale = resolve_static_fp8_lhs_scale(
            _pq_lhs_raw,
            envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS.get(),
        )
        _pq_lhs_mode = (
            (_pq_lhs_raw if _pq_lhs_raw > 0 else 6)
            if _static_fp8_lhs_scale > 0.0
            else _pq_lhs_raw
        )
        _min_pq_m = 8192 if _pq_lhs_mode >= 7 else 16384
        _use_pq_lhs_fp8 = (
            _pq_lhs_mode >= 1
            and not ep_tp2_mode
            and (ep_size * t_local * topk) >= _min_pq_m
            and (
                (
                    jnp.dtype(w1_l.dtype) == jnp.float4_e2m1fn
                    and int(envs.SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS.get() or 0)
                    >= he_dim
                )
                or (
                    jnp.dtype(w1_l.dtype) == jnp.float8_e4m3fn
                    and int(envs.SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS.get() or 0)
                    >= he_dim
                )
            )
        )
        _eff_ag_fp4_scale = float(ag_fp4_scale)
        if _eff_ag_fp4_scale == 0.0:
            _raw_ag_fp4 = float(
                envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_AG_FP4.get() or 0.0
            )
            if _raw_ag_fp4 != 0.0:
                _eff_ag_fp4_scale = _raw_ag_fp4
        if _eff_ag_fp4_scale < 0.0:
            raise ValueError(
                f"ag_fp4_scale must be >= 0.0, got {_eff_ag_fp4_scale}"
            )
        _b2_fp4_kw = {}
        if _eff_ag_fp4_scale > 0.0:
            if (
                "emit_nvfp4_static_scale"
                not in inspect.signature(pallas_fused_b1_b2_wpool_quant).parameters
            ):
                raise ValueError(
                    "ag_fp4_scale requires kernel_b2.pallas_fused_b1_b2_wpool_quant "
                    "to accept emit_nvfp4_static_scale"
                )
            _b2_fp4_kw = {"emit_nvfp4_static_scale": _eff_ag_fp4_scale}
            _use_pq_lhs_fp8 = not ep_tp2_mode
            if _pq_lhs_mode < 5:
                _pq_lhs_mode = _pq_lhs_raw if _pq_lhs_raw >= 5 else 6
            if _static_fp8_lhs_scale <= 0.0:
                _static_fp8_lhs_scale = resolve_static_fp8_lhs_scale(6, None)
        _use_static_fp8_lhs = _use_pq_lhs_fp8 and _static_fp8_lhs_scale > 0.0
        _b2_direct_fp8_1pass = _use_pq_lhs_fp8 and (
            _pq_lhs_mode == 4
            or (
                _use_static_fp8_lhs
                and (
                    fused_b1_b2_mode in (1, 2)
                    or (t_local % 256 != 0)
                    or (t_local == 256)
                    or (t_local == 512 and ep_size >= 16)
                )
            )
        )
        _b2_direct_fp8_2half = (
            _use_pq_lhs_fp8
            and not _b2_direct_fp8_1pass
            and _pq_lhs_mode >= 5
        )
        _b2_pow2_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS", None)
        _use_b2_pow2 = bool(
            _b2_direct_fp8_2half and _b2_pow2_env is not None and _b2_pow2_env.get()
        )
        _pipe_chunks_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS", None)
        _pipe_chunks_raw = (
            str(_pipe_chunks_env.get() or "").strip()
            if _pipe_chunks_env is not None
            else ""
        )
        _pipe_chunks_spec = _pipe_chunks_raw.lower()
        _use_fused_b2_ag = bool(
            fused_b1_b2_mode in (3, 4)
            and not _b2_direct_fp8_1pass
            and (t_local % 128 == 0)
            and (
                (
                    _use_static_fp8_lhs
                    and (
                        _pipe_chunks_spec == "fused"
                        or (
                            ep_size == 16
                            and (
                                (
                                    _pipe_chunks_spec == "auto"
                                    and t_local < 4096
                                    and not (
                                        t_local in (2048, 3072)
                                        and next_in_gather_rows == 0
                                        and not _has_topk_prune
                                        and not ep_tp2_mode
                                    )
                                )
                                or (
                                    not _pipe_chunks_spec
                                    and envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE.get()
                                    >= 2
                                )
                            )
                        )
                    )
                )
                or (
                    _use_pq_lhs_fp8
                    and _pq_lhs_mode >= 5
                    and _pipe_chunks_spec == "fused"
                )
            )
            and len(resolve_b2_ag_wave_schedule(t_local // 128, ep_size)) > 0
        )
        _eff_pipe_spec = (
            "pow2"
            if (
                _use_b2_pow2
                and ep_size <= 8
                and _pipe_chunks_spec == "auto"
                and t_local in (2048, 4096)
            )
            else _pipe_chunks_raw
        )
        _b2_deq_pipe_base = bool(
            not _use_pq_lhs_fp8
            and not _b2_direct_fp8_1pass
            and not ep_tp2_mode
            and b2_pack_bf16_sc
            and not dequant_1pass
            and eff_b2_two_half
            and fused_b1_b2_mode in (3, 4)
            and _pipe_chunks_env is not None
        )
        _b2_deq_pipe_ok = bool(
            _b2_deq_pipe_base
            and _pipe_chunks_spec not in ("", "auto", "legacy", "pow2", "fused")
        )
        _b2_deq_auto_768 = (
            (768, 768, 768, 768)
            if (
                _b2_deq_pipe_base
                and _pipe_chunks_spec == ""
                and ep_size == 8
                and t_local == 3072
            )
            else None
        )
        _pipe_chunks = (
            None
            if _use_fused_b2_ag
            else (
                _b2_deq_auto_768
                if _b2_deq_auto_768 is not None
                else (
                    _resolve_b2_pipe_chunks(_eff_pipe_spec, t_local, ep_size=ep_size)
                    if (
                        (
                            _b2_deq_pipe_ok
                            or (
                                _use_pq_lhs_fp8
                                and _pq_lhs_mode >= 5
                                and not _b2_direct_fp8_1pass
                                and fused_b1_b2_mode in (3, 4)
                                and _pipe_chunks_env is not None
                            )
                        )
                    )
                    else None
                )
            )
        )
        _overlap_eligible_common = bool(
            _pipe_chunks is not None
            and not _has_topk_prune
            and not ep_tp2_mode
            and not _b2_direct_fp8_1pass
            and _use_static_fp8_lhs
        )
        _overlap_chunks: tuple[int, ...] = ()
        if _overlap_eligible_common and next_in_gather_rows == 0:
            if ep_size >= 16 and t_local == 8192:
                _overlap_chunks = (2048, 3072, 3072)
            elif ep_size >= 16 and t_local == 4096:
                _overlap_chunks = (2048, 2048)
            elif ep_size >= 16 and t_local == 3072:
                _overlap_chunks = (1024, 2048)
            elif ep_size >= 16 and t_local == 2048:
                _overlap_chunks = (512, 1536)
            elif ep_size == 8 and t_local >= 8192 and (t_local % 256) == 0:
                _overlap_chunks = (t_local // 2, t_local // 2)
            else:
                _fb_n, _fb_tok = _resolve_moe_micro_chunks(t_local, ep_size, topk)
                if _fb_n == 2 and (_fb_tok * 2 == t_local) and t_local >= 8192:
                    _overlap_chunks = (_fb_tok, _fb_tok)
        _size_m_p = ep_size * t_local * topk
        _mc_n_chunks, _mc_c_tok = (
            (len(_overlap_chunks), _overlap_chunks[0])
            if _overlap_chunks
            else (
                _resolve_moe_micro_chunks(t_local, ep_size, topk)
                if (
                    not ep_tp2_mode
                    and _size_m_p > _MOE_MICRO_CHUNK_MAX_SAFE_M
                    and (ep_size < 16 or not _has_topk_prune)
                )
                else (1, t_local)
            )
        )
        _needs_moe_micro_chunk = _mc_n_chunks > 1
        _use_2x_ag_overlap = bool(_overlap_chunks)

        def _query_kernel_tile_m(
            n_groups_q: int, size_m_override: int | None = None
        ) -> int:
            w1_shape = w1_l.shape[1:] if w1_l.ndim == 4 else w1_l.shape
            w2_shape = w2_l.shape[1:] if w2_l.ndim == 4 else w2_l.shape
            eff_m_q = (
                ep_size * t_local * topk if size_m_override is None else size_m_override
            )
            return _select_fused_rs_block_sizes(
                size_m=eff_m_q,
                size_k1=w1_shape[1],
                size_n1=w1_shape[2],
                size_k2=w2_shape[1],
                size_n2=w2_shape[2],
                size_group=n_groups_q,
                size_lhs_group=ep_size * n_groups_q,
                ep_size=ep_size,
                out_dtype=jnp.bfloat16,
                w1_dtype=w1_l.dtype,
                w2_dtype=w2_l.dtype,
                is_quantized=w1s_l is not None,
                quant_block_size=(
                    recover_quant_block_size(w1_shape[1], w1s_l.shape[w1_l.ndim - 2])
                    if w1s_l is not None
                    else None
                ),
                act_fn="silu",
                fp8_direct_write=False,
                hot_interleave=eff_hi_pipe,
            ).tile_m

        def _maybe_remap_eplb(raw_global_ids, raw_local_ids):
            if not eplb_mode or eplb_mode == "off" or num_local_experts <= num_base_local:
                return raw_global_ids, raw_local_ids
            kernel_tile_m = _query_kernel_tile_m(
                num_local_experts + eff_cm_slots_pipe,
                size_m_override=(
                    ep_size * _mc_c_tok * topk if _needs_moe_micro_chunk else None
                ),
            )
            return remap_zeroglue_virtual_ids(
                raw_global_ids,
                my_id,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                num_base_local=num_base_local,
                mode=eplb_mode,
                quantum=kernel_tile_m,
            )

        pallas_sf_rt = int(
            envs.SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING.get() or 0
        )
        _pallas_counts_slot: list[tuple | None] = [None]

        def _can_use_pallas_sf(n_loc_eff: int, t_local_in: int = t_local) -> bool:
            return _allow_pallas_sortfree_routing(
                pallas_sf_rt,
                sortfree_prefill=bool(envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get()),
                topk=topk,
                ep_size=ep_size,
                t_local=t_local_in,
                n_loc_eff=n_loc_eff,
                has_pad_sentinel=_has_sentinel,
                eff_hoist_routing=eff_hoist_routing,
                eff_cm_pipe=eff_cm_pipe,
            )

        def _run_pallas_local_inv_perm(
            l_ids: jax.Array,
            g_ids: jax.Array,
            eff_go_here: jax.Array,
            eff_n_loc: int,
            *,
            total_id_buckets: int,
            has_pad_sentinel_in: bool,
            t_local_in: int = t_local,
        ) -> jax.Array:
            _rot_ck = bool(
                int(envs.SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS.get() or 0) >= 2
                and (ep_size * t_local_in) > (4096 // max(1, topk))
            )
            _sf_scat = envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER.get()
            _emit_ck = bool(
                pallas_sf_rt == 1
                and int(envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT.get() or 0) == 1
                and topk == 8
                and 65536 <= (ep_size * t_local_in * topk) <= 1048576
                and (ep_size * t_local_in * topk) % (128 * 128) == 0
                and not (
                    _sf_scat == 2
                    and (ep_size * t_local_in) % 256 == 0
                    and not _rot_ck
                )
            )
            _rt_out = pallas_local_inv_perm_and_counts(
                l_ids,
                g_ids,
                eff_go_here,
                my_id,
                ep_size=ep_size,
                num_local_experts=eff_n_loc,
                total_id_buckets=total_id_buckets,
                has_pad_sentinel=has_pad_sentinel_in,
                zero_local_start=True,
                emit_compact_keys=_emit_ck,
                compact_rotate_rs=_rot_ck,
                skip_sentinel_bucket=has_pad_sentinel_in,
            )
            if _emit_ck:
                inv_p_out, _gs_p, _gstart_p, _trecv_p, _ck_t = _rt_out
                _pallas_counts_slot[0] = (_gs_p, _gstart_p, _trecv_p, _ck_t)
            else:
                inv_p_out, _gs_p, _gstart_p, _trecv_p = _rt_out
                _pallas_counts_slot[0] = (_gs_p, _gstart_p, _trecv_p)
            return inv_p_out

        def _route_ids(u8_local, u8_global, tw_local):
            cm_plan_local = None
            eff_n_loc = num_local_experts + eff_cm_slots_pipe
            eff_go_here = my_id * eff_n_loc if eff_cm_pipe else go_val
            _pallas_counts_slot[0] = None
            if not _has_sentinel:
                if eplb_mode and eplb_mode != "off" and num_local_experts > num_base_local:
                    raw_local = u8_local.astype(jnp.int32)
                    raw_global = u8_global.astype(jnp.int32)
                    g_ids, l_ids = _maybe_remap_eplb(raw_global, raw_local)
                else:
                    raw_local = l_ids = u8_local.astype(jnp.int32)
                    g_ids = u8_global.astype(jnp.int32)
                if eff_cm_pipe and not _needs_moe_micro_chunk:
                    if eff_cm_slots_pipe >= 2:
                        from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
                            plan_prefill_chipmate_2slot_jax,
                        )

                        _slot_xors_p = (1, 2, 4) if eff_cm_slots_pipe == 3 else (1, 1)
                        g_ids, _cm_all = plan_prefill_chipmate_2slot_jax(
                            g_ids,
                            ep_size=ep_size,
                            num_local_experts=num_local_experts,
                            tile_m=_query_kernel_tile_m(eff_n_loc),
                            chipmate_xor=1,
                            mode=eff_cm_mode_pipe,
                            slot_xors=_slot_xors_p,
                        )
                        _cm_entries_p = []
                        for _ci in range(eff_cm_slots_pipe):
                            _cm_entries_p.extend([_cm_all[my_id, 3 * _ci + 0], _cm_all[my_id, 3 * _ci + 1]])
                        cm_plan_local = jnp.stack(_cm_entries_p)
                    else:
                        from sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner import (
                            plan_prefill_chipmate_jax,
                        )

                        g_ids, _cm_all = plan_prefill_chipmate_jax(
                            g_ids,
                            ep_size=ep_size,
                            num_local_experts=num_local_experts,
                            tile_m=_query_kernel_tile_m(eff_n_loc),
                            chipmate_xor=1,
                            mode=eff_cm_mode_pipe,
                        )
                        cm_plan_local = _cm_all[my_id, :2]
                    l_ids = jax.lax.dynamic_slice_in_dim(
                        g_ids, my_id * t_local, t_local, axis=0
                    )
                if _needs_moe_micro_chunk:
                    inv_p = None
                elif _can_use_pallas_sf(eff_n_loc):
                    inv_p = _run_pallas_local_inv_perm(
                        l_ids,
                        g_ids,
                        eff_go_here,
                        eff_n_loc,
                        total_id_buckets=ep_size * eff_n_loc,
                        has_pad_sentinel_in=False,
                    )
                else:
                    inv_p = _compute_local_inv_perm(l_ids, ep_size * eff_n_loc)
                return raw_local, l_ids, g_ids, inv_p, tw_local, None, cm_plan_local

            _u8_g_ids_raw = None
            _g_mb_raw = None
            if _has_topk_prune:
                _bits = (jnp.uint8(1) << jnp.arange(topk, dtype=jnp.uint8))[None, :]
                if topk == 8 and (t_local % 128 == 0) and u8_local.shape[-1] == 128:
                    _id_r128 = (t_local * 8) // 128
                    _mb_r128 = t_local // 128
                    _u8_l_ids = u8_local[:_id_r128].reshape(t_local, topk)
                    _l_mb = u8_local[_id_r128:].reshape(t_local)
                    _l_slot_keep = (_l_mb[:, None] & _bits) != 0
                    _u8_g_ranks = u8_global.reshape(ep_size, _id_r128 + _mb_r128, 128)
                    _u8_g_ids_raw = _u8_g_ranks[:, :_id_r128, :].reshape(
                        ep_size * t_local, topk
                    )
                    _g_mb_raw = _u8_g_ranks[:, _id_r128:, :].reshape(ep_size * t_local)
                    raw_local = _u8_l_ids.astype(jnp.int32)
                    raw_global = None
                else:
                    _mask_rows = (t_local + topk - 1) // topk
                    _u8_l_ids = u8_local[:t_local]
                    _l_mb = u8_local[t_local:].reshape(-1)[:t_local]
                    _l_slot_keep = (_l_mb[:, None] & _bits) != 0
                    _u8_g_ranks = u8_global.reshape(ep_size, t_local + _mask_rows, topk)
                    _u8_g_ids = _u8_g_ranks[:, :t_local, :].reshape(ep_size * t_local, topk)
                    _g_mb_raw = (
                        _u8_g_ranks[:, t_local:, :].reshape(ep_size, -1)[:, :t_local].reshape(-1)
                    )
                    _g_slot_keep = (_g_mb_raw[:, None] & _bits) != 0
                    raw_local = _u8_l_ids.astype(jnp.int32)
                    raw_global = _u8_g_ids.astype(jnp.int32)
            else:
                raw_local = u8_local.astype(jnp.int32)
                raw_global = u8_global.astype(jnp.int32)

            if vt_arg is not None:
                vt = vt_arg.reshape(-1)[0].astype(jnp.int32)
                _ccs_1_chk = True
                if causal_chunk_stream:
                    from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import (
                        chunk_major_global_token_ids_jax,
                        resolve_causal_chunks,
                    )

                    _ccs_chunks = resolve_causal_chunks(t_local, causal_chunk_spec)
                    _ccs_1_chk = len(_ccs_chunks) == 1
                if causal_chunk_stream and not _ccs_1_chk:
                    _tok_ids_2d = chunk_major_global_token_ids_jax(ep_size, _ccs_chunks)
                    g_tok_active = _tok_ids_2d.reshape(-1, 1) < vt
                    l_tok_active = (
                        jax.lax.dynamic_slice_in_dim(
                            _tok_ids_2d, my_id, 1, axis=0
                        ).reshape(t_local, 1)
                        < vt
                    )
                else:
                    g_tok_active = (
                        jnp.arange(ep_size * t_local, dtype=jnp.int32)[:, None] < vt
                    )
                    l_tok_active = (
                        my_id * t_local + jnp.arange(t_local, dtype=jnp.int32)
                    )[:, None] < vt
            else:
                _ccs_1_chk = True
                if causal_chunk_stream:
                    from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import (
                        resolve_causal_chunks,
                    )

                    _ccs_1_chk = (
                        len(resolve_causal_chunks(t_local, causal_chunk_spec)) == 1
                    )
                g_tok_active = None
                l_tok_active = None

            if _has_topk_prune:
                l_active = (
                    (_l_slot_keep & l_tok_active)
                    if l_tok_active is not None
                    else _l_slot_keep
                )
                raw_local = jnp.where(
                    l_active, raw_local, jnp.int32(ep_size * num_local_experts)
                )
            else:
                l_active = l_tok_active
            _ccs_ok_rt = (not causal_chunk_stream) or _ccs_1_chk
            _rt_quantum = _query_kernel_tile_m(num_local_experts + eff_cm_slots_pipe)
            _use_fused_qbsf_rt = _allow_fused_qblock_sortfree_route(
                pallas_sf_rt,
                sortfree_prefill=bool(envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get()),
                compact_local_sort=int(
                    envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT.get() or 0
                ),
                has_topk_prune=_has_topk_prune,
                needs_moe_micro_chunk=_needs_moe_micro_chunk,
                eff_cm_pipe=eff_cm_pipe,
                ccs_ok=_ccs_ok_rt,
                eplb_mode=eplb_mode,
                num_local_experts=num_local_experts,
                num_base_local=num_base_local,
                ep_size=ep_size,
                t_tok=t_local,
                topk=topk,
                quantum=_rt_quantum,
                eff_hoist_routing=eff_hoist_routing,
                allow_t1024=True,
                allow_ep8_t1024=True,
            )
            if _use_fused_qbsf_rt:
                from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
                    pallas_fused_qblock_sortfree_route,
                )

                _rot_rt = bool(
                    int(envs.SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS.get() or 0) >= 2
                    and (ep_size * t_local) > (4096 // max(1, topk))
                )
                _ep8_8k_rt = (
                    (ep_size == 8 and t_local in (1024, 2048, 4096))
                    or (ep_size == 16 and t_local in (3072, 4096))
                )
                inv_p, _gs_rt, _gst_rt, _trecv_rt, _rc_rt, _ck_rt = (
                    pallas_fused_qblock_sortfree_route(
                        u8_global,
                        u8_local,
                        eff_go_here,
                        my_id,
                        vt_arg,
                        ep_size=ep_size,
                        num_local_experts=num_local_experts,
                        num_base_local=num_base_local,
                        topk=topk,
                        quantum=_query_kernel_tile_m(
                            num_local_experts + eff_cm_slots_pipe
                        ),
                        has_pad_sentinel=_has_sentinel,
                        zero_local_start=True,
                        native_pack=True,
                        compact_rotate_rs=_rot_rt,
                        skip_sentinel_bucket=True,
                        return_rank_cnts=False,
                        bitonic_stage_a=_ep8_8k_rt,
                        fast_stage_b=(
                            (ep_size == 8 and t_local in (1024, 2048))
                            or (ep_size == 16 and t_local in (1024, 2048, 3072, 4096))
                        ),
                        omit_omid_on_tier0=True,
                    )
                )
                _pallas_counts_slot[0] = (_gs_rt, _gst_rt, _trecv_rt, _ck_rt)
                active_cnt_local = (
                    jnp.sum(
                        jnp.broadcast_to(l_active, (t_local, topk)).astype(jnp.int32)
                    )
                    if l_active is not None
                    else None
                )
                if l_active is not None:
                    safe_rows = jnp.int32(min(1024, t_local * topk))
                    safe_mask = (
                        jax.lax.shift_left(
                            jnp.int32(1), jnp.int32(31) - jax.lax.clz(safe_rows)
                        )
                        - jnp.int32(1)
                    )
                    pad_spread = (
                        jnp.arange(t_local * topk, dtype=jnp.int32) & safe_mask
                    ).reshape(t_local, topk)
                    inv_p = jnp.where(l_active, inv_p, pad_spread)
                    tw_masked = jnp.where(l_active, tw_local, jnp.bfloat16(0.0))
                else:
                    tw_masked = tw_local
                return (
                    raw_local,
                    u8_local,
                    u8_global,
                    inv_p,
                    tw_masked,
                    active_cnt_local,
                    None,
                )
            _u8_qb_src = _u8_g_ids_raw if _has_topk_prune else u8_global
            _is_ep16_1k = ep_size == 16 and t_local == 128
            _use_fused_u8_qb = bool(
                (_has_topk_prune or (ep_size == 8 and t_local in (1024, 2048, 4096, 8192)) or _is_ep16_1k)
                and topk == 8
                and _u8_qb_src is not None
                and _ccs_ok_rt
                and eplb_mode in ("q_block", "zg_q_block", "zg_qblock")
                and num_local_experts > num_base_local
                and int(envs.SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING.get() or 0) >= 1
                and ep_size in (8, 16)
                and num_base_local in (16, 32)
                and 1 <= (num_local_experts - num_base_local) <= 16
                and (
                    (
                        (ep_size * t_local * topk) >= 32768
                        and (ep_size * t_local * topk) % (64 * 512) == 0
                        and ((t_local * topk) // 128) % 8 == 0
                    )
                    or _is_ep16_1k
                )
            )
            if _use_fused_u8_qb:
                from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
                    pallas_qblock_remap_virtual_ids,
                )

                g_ids, l_ids = pallas_qblock_remap_virtual_ids(
                    _u8_qb_src,
                    my_id,
                    ep_size=ep_size,
                    num_local_experts=num_local_experts,
                    num_base_local=num_base_local,
                    topk=topk,
                    quantum=_query_kernel_tile_m(num_local_experts + eff_cm_slots_pipe),
                    global_mask_bytes=_g_mb_raw,
                    valid_tokens=vt_arg,
                )
            else:
                if raw_global is None:
                    raw_global = _u8_g_ids_raw.astype(jnp.int32)
                    _g_slot_keep = (_g_mb_raw[:, None] & _bits) != 0
                g_active = (
                    (
                        (_g_slot_keep & g_tok_active)
                        if g_tok_active is not None
                        else _g_slot_keep
                    )
                    if _has_topk_prune
                    else g_tok_active
                )
                if eplb_mode and eplb_mode != "off" and num_local_experts > num_base_local:
                    sentinel_base = jnp.int32(ep_size * num_base_local)
                    masked_global = jnp.where(g_active, raw_global, sentinel_base)
                    masked_local = jnp.where(l_active, raw_local, sentinel_base)
                    g_ids, l_ids = _maybe_remap_eplb(masked_global, masked_local)
                else:
                    sentinel = jnp.int32(ep_size * num_local_experts)
                    g_ids = jnp.where(g_active, raw_global, sentinel)
                    l_ids = jnp.where(l_active, raw_local, sentinel)
            if eff_cm_pipe and not _needs_moe_micro_chunk:
                if eff_cm_slots_pipe >= 2:
                    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
                        plan_prefill_chipmate_2slot_jax,
                    )

                    _slot_xors_p = (1, 2, 4) if eff_cm_slots_pipe == 3 else (1, 1)
                    g_ids, _cm_all = plan_prefill_chipmate_2slot_jax(
                        g_ids,
                        ep_size=ep_size,
                        num_local_experts=num_local_experts,
                        tile_m=_query_kernel_tile_m(eff_n_loc),
                        chipmate_xor=1,
                        mode=eff_cm_mode_pipe,
                        slot_xors=_slot_xors_p,
                    )
                    _cm_entries_p = []
                    for _ci in range(eff_cm_slots_pipe):
                        _cm_entries_p.extend([_cm_all[my_id, 3 * _ci + 0], _cm_all[my_id, 3 * _ci + 1]])
                    cm_plan_local = jnp.stack(_cm_entries_p)
                else:
                    from sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner import (
                        plan_prefill_chipmate_jax,
                    )

                    g_ids, _cm_all = plan_prefill_chipmate_jax(
                        g_ids,
                        ep_size=ep_size,
                        num_local_experts=num_local_experts,
                        tile_m=_query_kernel_tile_m(eff_n_loc),
                        chipmate_xor=1,
                        mode=eff_cm_mode_pipe,
                    )
                    cm_plan_local = _cm_all[my_id, :2]
                l_ids = jax.lax.dynamic_slice_in_dim(
                    g_ids, my_id * t_local, t_local, axis=0
                )
            if _needs_moe_micro_chunk:
                inv_p = None
                active_cnt_local = None
            else:
                if _can_use_pallas_sf(eff_n_loc):
                    inv_p = _run_pallas_local_inv_perm(
                        l_ids,
                        g_ids,
                        eff_go_here,
                        eff_n_loc,
                        total_id_buckets=ep_size * eff_n_loc + 1,
                        has_pad_sentinel_in=True,
                    )
                else:
                    inv_p = _compute_local_inv_perm(l_ids, ep_size * eff_n_loc + 1)
                active_cnt_local = jnp.sum(
                    jnp.broadcast_to(l_active, (t_local, topk)).astype(jnp.int32)
                )
                safe_rows = jnp.int32(min(1024, t_local * topk))
                safe_mask = jax.lax.shift_left(
                    jnp.int32(1), jnp.int32(31) - jax.lax.clz(safe_rows)
                ) - jnp.int32(1)
                pad_spread = (
                    jnp.arange(t_local * topk, dtype=jnp.int32) & safe_mask
                ).reshape(t_local, topk)
                inv_p = jnp.where(l_active, inv_p, pad_spread)
            tw_masked = jnp.where(l_active, tw_local, jnp.bfloat16(0.0))
            return (
                raw_local,
                l_ids,
                g_ids,
                inv_p,
                tw_masked,
                active_cnt_local,
                cm_plan_local,
            )

        def _call_b1(a_slice, s_slice):
            if b2_fp8_lhs:
                r_fp8, r_sc, smid, tk_u8, tk_w = (
                    pallas_postattn_res_prenorm_router_topk_fp8(
                        a_slice,
                        s_slice,
                        a_attn,
                        b_attn,
                        pffn_w,
                        w_r,
                        bias,
                        router_mode=router_mode,
                        topk=topk,
                    )
                )
                return None, r_fp8, r_sc, smid, tk_u8, tk_w
            r_bf16, smid, tk_u8, tk_w = pallas_postattn_res_prenorm_router_topk(
                a_slice,
                s_slice,
                a_attn,
                b_attn,
                pffn_w,
                w_r,
                bias,
                router_mode=router_mode,
                topk=topk,
            )
            return r_bf16, None, None, smid, tk_u8, tk_w

        def _call_b2(r_bf16_in, r_fp8_in, sc_in, half_idx: int | None = None):
            wp_2d = (
                jax.lax.dynamic_index_in_dim(wp_fp8, wp_layer_idx, axis=0, keepdims=False)
                if wp_layer_idx is not None
                else wp_fp8
            )
            if b2_fp8_lhs:
                if b2_layout == "rowtile":
                    if half_idx is not None:
                        ht = r_fp8_in.shape[0] // 2
                        sl = slice(0, ht) if half_idx == 0 else slice(ht, 2 * ht)
                        r_fp8_in, sc_in = r_fp8_in[sl], sc_in[sl]
                    return pallas_wpool_prenorm_int8_quant_fp8_rowtile(
                        r_fp8_in, sc_in, wp_2d, wp_sc, pe_w
                    )
                return pallas_wpool_prenorm_int8_quant_fp8_nstream(
                    r_fp8_in,
                    sc_in,
                    wp_2d,
                    wp_sc,
                    pe_w,
                    pack_sc_in_i8=b2_i8pack or b2_pack_bf16_sc,
                    half_idx=half_idx,
                )
            if b2_layout == "rowtile":
                if half_idx is not None:
                    ht = r_bf16_in.shape[0] // 2
                    sl = slice(0, ht) if half_idx == 0 else slice(ht, 2 * ht)
                    r_bf16_in = r_bf16_in[sl]
                return pallas_wpool_prenorm_int8_quant_rowtile(
                    r_bf16_in, wp_2d, wp_sc, pe_w
                )
            return pallas_wpool_prenorm_int8_quant_nstream(
                r_bf16_in,
                wp_2d,
                wp_sc,
                pe_w,
                pack_bf16_sc=b2_pack_bf16_sc,
                half_idx=half_idx,
            )

        def _moe_b2_all_gather_local(arr):
            return _moe_b2_all_gather(
                arr, axis_name=expert_axis, allow_auto=(not ep_tp2_mode)
            )

        def _finish_stage2_routing(tk_u8_loc, tk_u8_glob, tk_w_loc, hs_4d_in=None):
            eff_n_loc_rt = num_local_experts + eff_cm_slots_pipe
            eff_go_rt = my_id * eff_n_loc_rt if eff_cm_pipe else go_val
            (
                raw_local_tk,
                local_tk,
                global_tk,
                inv_p,
                local_tk_w,
                active_cnt,
                cm_plan,
            ) = _route_ids(tk_u8_loc, tk_u8_glob, tk_w_loc)
            if _needs_moe_micro_chunk:
                if hs_4d_in is not None:
                    hs_4d_in = jax.lax.optimization_barrier(hs_4d_in)
                t_recv = None
                precomp_rt = None
            elif eff_hoist_routing or _has_sentinel or eff_cm_pipe:
                lhs_idx, gs, gstart, t_recv = compute_block_scatter_routing(
                    global_tk,
                    eff_go_rt,
                    my_id,
                    ep_size=ep_size,
                    num_local_experts=eff_n_loc_rt,
                    topk=topk,
                    stable_sort=bool(
                        (eplb_mode and eplb_mode != "off") or eff_cm_pipe
                    ),
                    has_pad_sentinel=_has_sentinel,
                    precomputed_counts=_pallas_counts_slot[0],
                )
                if hs_4d_in is None:
                    inv_p, lhs_idx, gs, gstart, t_recv = jax.lax.optimization_barrier(
                        (inv_p, lhs_idx, gs, gstart, t_recv)
                    )
                else:
                    hs_4d_in, inv_p, lhs_idx, gs, gstart, t_recv = (
                        jax.lax.optimization_barrier(
                            (hs_4d_in, inv_p, lhs_idx, gs, gstart, t_recv)
                        )
                    )
                precomp_rt = (lhs_idx, gs, gstart)
            else:
                t_recv = jnp.sum(
                    (
                        (local_tk < go_val)
                        | (local_tk >= go_val + num_local_experts)
                    ).astype(jnp.int32)
                )
                precomp_rt = None
            return (
                raw_local_tk,
                local_tk,
                global_tk,
                inv_p,
                local_tk_w,
                active_cnt,
                cm_plan,
                t_recv,
                precomp_rt,
                hs_4d_in,
            )

        _w82_half_payload = None
        _w82_half_outs = None
        with jax.named_scope("stage1_2_kernel_b1_b2_and_overlapped_ag_routing"):
            if _use_fused_b2_ag:
                fp8_wp = fused_b1_b2_mode == 4
                (
                    hidden_states,
                    sc_local_1d,
                    stream_shard_mid,
                    local_topk_ids_u8,
                    local_topk_weights,
                ) = pallas_fused_b1_b2_wpool_quant(
                    attn_s,
                    stream_s_b2,
                    a_attn,
                    b_attn,
                    pffn_w,
                    w_r,
                    bias,
                    wp_fp8,
                    wp_sc,
                    pe_w,
                    router_mode=router_mode,
                    fp8_wpool=fp8_wp,
                    half_idx=None,
                    topk=topk,
                    stream_bf16=eff_stream_bf16,
                    emit_fp8_gmm=True,
                    static_fp8_scale=(
                        _static_fp8_lhs_scale if _use_static_fp8_lhs else 0.0
                    ),
                    ag_axis_name=expert_axis,
                    wpool_layer_idx=wp_layer_idx,
                    **_b2_fp4_kw,
                )
                local_topk_ids_u8, global_topk_u8, local_topk_weights = (
                    _finalize_topk_prune_and_ag(
                        local_topk_ids_u8,
                        local_topk_weights,
                        tkp_cfg,
                        axis_name=expert_axis,
                        t_local=t_local,
                        topk=topk,
                        eplb_replicas=_eplb_rep_prune,
                    )
                )
                if sc_local_1d is not None:
                    hidden_states_scale = jax.lax.all_gather(
                        sc_local_1d, axis_name=expert_axis, axis=0, tiled=True
                    ).reshape(-1)
                local_topk_ids_u8_b, global_topk_u8_b, _ = jax.lax.optimization_barrier(
                    (local_topk_ids_u8, global_topk_u8, hidden_states)
                )
                (
                    raw_local_topk_ids,
                    local_topk_ids,
                    global_topk_ids,
                    inv_perm_c,
                    local_topk_weights,
                    active_cnt_local,
                    pipe_cm_plan,
                    local_t_recv,
                    precomputed_routing,
                    hs_4d,
                ) = _finish_stage2_routing(
                    local_topk_ids_u8_b, global_topk_u8_b, local_topk_weights, None
                )
            elif _pipe_chunks is not None:
                _prep_rm = (
                    "bf16_hilo_pre"
                    if router_mode in ("bf16_hilo_pre", "bf16_pre", "bf16_hilo")
                    else router_mode
                )
                _b1_vecs_p, _bias_p, _w_hi_p, _ = prepare_b1_static_inputs(
                    a_attn, b_attn, pffn_w, bias, w_r, router_mode=_prep_rm
                )
                _b2_vecs_p = (
                    wp_sc.swapaxes(0, 1).reshape(8, he_dim)
                    if wp_sc.ndim == 3
                    else prepare_b2_static_inputs(wp_sc, pe_w)
                )
                _b2_prescaled_p = False
                if (
                    _b2_direct_fp8_2half
                    and _static_fp8_lhs_scale > 0.0
                    and _eff_ag_fp4_scale <= 0.0
                ):
                    _b2_vecs_p = _b2_vecs_p.at[1].set(
                        (
                            _b2_vecs_p[1].astype(jnp.float32)
                            * jnp.float32(_static_fp8_lhs_scale)
                        ).astype(_b2_vecs_p.dtype)
                    )
                    _b2_prescaled_p = True
                k_grp = he_dim // (256 if _eff_ag_fp4_scale > 0.0 else 128)
                fp8_wp = fused_b1_b2_mode == 4
                if _use_2x_ag_overlap:
                    # Unrolled chunked pipeline: emit local (c_tok, H) stream_mid directly,
                    # launch SparseCore AG(i8) before XOR1 xy_torus uint8 AG, and pipeline
                    # AG_2 inside GMM_1 for 3-chunk c128k (2048, 3072, 3072).
                    def _ag_tk_u8(tk_u8_arr, *, cid: int):
                        _c_rows = int(tk_u8_arr.shape[0])
                        if (
                            topk == 8
                            and tk_u8_arr.dtype == jnp.uint8
                            and (_c_rows % 512) == 0
                            and ep_size in (8, 16)
                        ):
                            from sglang_tpu.kernels.xor1_bridge_all_gather import (
                                xor1_bridge_all_gather,
                            )

                            return xor1_bridge_all_gather(
                                tk_u8_arr.reshape(_c_rows // 16, 128),
                                axis_name=expert_axis,
                                tiled=False,
                                xy_torus=(ep_size != 16),
                                collective_id=cid,
                            ).reshape(ep_size * _c_rows, topk)
                        return jax.lax.all_gather(
                            tk_u8_arr, axis_name=expert_axis, axis=0, tiled=True
                        )

                    def _b2_and_ag_half(
                        att_h, st_h, off_st, off_en, *, launch_ag: bool, cid: int
                    ):
                        fp8_h, _, smid_h, tk_u8_h, tk_w_h = pallas_fused_b1_b2_wpool_quant(
                            att_h,
                            st_h,
                            _b1_vecs_p,
                            b_attn,
                            pffn_w,
                            _w_hi_p,
                            _bias_p,
                            wp_fp8,
                            _b2_vecs_p,
                            pe_w,
                            router_mode=router_mode,
                            fp8_wpool=fp8_wp,
                            half_idx=None,
                            row_range=(off_st, off_en),
                            full_stream_mid=False,
                            stream_mid_prev=None,
                            topk=topk,
                            stream_bf16=eff_stream_bf16,
                            emit_fp8_gmm=True,
                            static_fp8_scale=_static_fp8_lhs_scale,
                            b2_vecs_prescaled=_b2_prescaled_p,
                            wpool_layer_idx=wp_layer_idx,
                            **_b2_fp4_kw,
                        )
                        i8_h = fp8_h if fp8_h.ndim == 3 else fp8_h.reshape((off_en - off_st) * k_grp, 128)
                        i8_h, smid_h, tk_u8_h, tk_w_h = jax.lax.optimization_barrier(
                            (i8_h, smid_h, tk_u8_h, tk_w_h)
                        )
                        ag_h = _moe_b2_all_gather_local(i8_h) if launch_ag else None
                        g_u8_h = _ag_tk_u8(tk_u8_h, cid=cid)
                        return i8_h, (ag_h, tk_u8_h, g_u8_h, tk_w_h, i8_h, smid_h, off_st, off_en - off_st)

                    _pkts_w85 = []
                    _cur_att, _cur_st = attn_s, stream_s_b2
                    _off_acc = 0
                    _n_ov_c = len(_overlap_chunks)
                    _pipe_ag_ov = _n_ov_c >= 3
                    for _ci, _sz_c in enumerate(_overlap_chunks):
                        _i8_c, _pkt_c = _b2_and_ag_half(
                            _cur_att,
                            _cur_st,
                            _off_acc,
                            _off_acc + _sz_c,
                            launch_ag=not (_pipe_ag_ov and _ci >= 2),
                            cid=30 + _ci,
                        )
                        _pkts_w85.append(_pkt_c)
                        _off_acc += _sz_c
                        if _ci + 1 < _n_ov_c:
                            _cur_att, _cur_st, _ = jax.lax.optimization_barrier(
                                (_cur_att, _cur_st, _i8_c)
                            )
                    stream_shard_mid = None
                    _w82_half_payload = tuple(_pkts_w85)
                    hidden_states = None
                    hidden_states_scale = None
                    local_topk_ids = global_topk_ids = inv_perm_c = None
                    local_topk_weights = active_cnt_local = pipe_cm_plan = None
                    local_t_recv = precomputed_routing = None
                else:
                    ag_chunks = []
                    tk_u8_list = []
                    tk_w_list = []
                    mb_list = []
                    smid = None
                    prev_i8 = None
                    off = 0
                    for idx, ck in enumerate(_pipe_chunks):
                        if idx == 0:
                            att_in, st_in = attn_s, stream_s_b2
                        else:
                            att_in, st_in, smid, _ = jax.lax.optimization_barrier(
                                (attn_s, stream_s_b2, smid, prev_i8)
                            )
                        if _b2_direct_fp8_2half:
                            fp8_c, sc_c, smid_out, tk_u8_c, tk_w_c = (
                                pallas_fused_b1_b2_wpool_quant(
                                    att_in,
                                    st_in,
                                    _b1_vecs_p,
                                    b_attn,
                                    pffn_w,
                                    _w_hi_p,
                                    _bias_p,
                                    wp_fp8,
                                    _b2_vecs_p,
                                    pe_w,
                                    router_mode=router_mode,
                                    fp8_wpool=fp8_wp,
                                    half_idx=None,
                                    row_range=(off, off + ck),
                                    full_stream_mid=(idx == 0),
                                    stream_mid_prev=smid,
                                    topk=topk,
                                    stream_bf16=eff_stream_bf16,
                                    emit_fp8_gmm=True,
                                    static_fp8_scale=(
                                        _static_fp8_lhs_scale if _use_static_fp8_lhs else 0.0
                                    ),
                                    b2_vecs_prescaled=_b2_prescaled_p,
                                    wpool_layer_idx=wp_layer_idx,
                                    **_b2_fp4_kw,
                                )
                            )
                            i8_c = (
                                fp8_c
                                if (sc_c is None and fp8_c.ndim == 3)
                                else fp8_c.reshape(ck * k_grp, 128)
                            )
                        else:
                            sc_c = None
                            i8_c, smid_out, tk_u8_c, tk_w_c = (
                                pallas_fused_b1_b2_wpool_quant(
                                    att_in,
                                    st_in,
                                    _b1_vecs_p,
                                    b_attn,
                                    pffn_w,
                                    _w_hi_p,
                                    _bias_p,
                                    wp_fp8,
                                    _b2_vecs_p,
                                    pe_w,
                                    router_mode=router_mode,
                                    fp8_wpool=fp8_wp,
                                    half_idx=None,
                                    row_range=(off, off + ck),
                                    full_stream_mid=(idx == 0),
                                    stream_mid_prev=smid,
                                    topk=topk,
                                    stream_bf16=eff_stream_bf16,
                                    wpool_layer_idx=wp_layer_idx,
                                )
                            )
                        smid = smid_out
                        if sc_c is not None:
                            i8_c, smid, tk_u8_c, tk_w_c, sc_c = jax.lax.optimization_barrier(
                                (i8_c, smid, tk_u8_c, tk_w_c, sc_c)
                            )
                        else:
                            i8_c, smid, tk_u8_c, tk_w_c = jax.lax.optimization_barrier(
                                (i8_c, smid, tk_u8_c, tk_w_c)
                            )
                        prev_i8 = i8_c
                        if tkp_cfg is not None and int(tkp_cfg.shape[0]) != 10:
                            tk_u8_c, tk_w_c, mb_c = _apply_prefill_topk_prune_chunk(
                                tk_u8_c, tk_w_c, tkp_cfg, topk=topk
                            )
                            mb_list.append(mb_c)
                        tk_u8_list.append(tk_u8_c)
                        tk_w_list.append(tk_w_c)
                        if idx == len(_pipe_chunks) - 1:
                            # Queue tiny global_topk_u8 AllGather ahead of final B2 data AG so
                            # _finish_stage2_routing overlaps behind ag_last instead of stalling on FIFO.
                            local_topk_ids_u8 = jnp.concatenate(tk_u8_list, axis=0)
                            local_topk_weights = jnp.concatenate(tk_w_list, axis=0)
                            if tkp_cfg is not None:
                                if int(tkp_cfg.shape[0]) == 10:
                                    (
                                        local_topk_ids_u8,
                                        local_topk_weights,
                                        mb_all,
                                    ) = _apply_prefill_topk_prune_strag(
                                        local_topk_ids_u8,
                                        local_topk_weights,
                                        tkp_cfg,
                                        topk=topk,
                                        ep_size=ep_size,
                                        num_local_experts=num_base_local,
                                        axis_name=expert_axis,
                                        eplb_replicas=_eplb_rep_prune,
                                    )
                                else:
                                    mb_all = jnp.concatenate(mb_list, axis=0)
                                local_topk_ids_u8 = _pack_topk_keep_for_ag(
                                    local_topk_ids_u8,
                                    mb_all,
                                    t_local=t_local,
                                    topk=topk,
                                )
                            if (
                                tkp_cfg is None
                                and topk == 8
                                and (t_local * topk) % 128 == 0
                                and (
                                    (ep_size == 8 and t_local in (512, 1024, 2048, 4096))
                                    or (
                                        ep_size == 16
                                        and t_local in (512, 1024, 2048, 3072, 4096)
                                    )
                                )
                            ):
                                from sglang_tpu.kernels.xor1_bridge_all_gather import (
                                    xor1_bridge_all_gather,
                                )

                                global_topk_u8 = xor1_bridge_all_gather(
                                    local_topk_ids_u8.reshape(-1, 128),
                                    axis_name=expert_axis,
                                    tiled=False,
                                    xy_torus=(ep_size == 8 and t_local != 2048),
                                    collective_id=29,
                                ).reshape(ep_size * t_local, topk)
                            else:
                                global_topk_u8 = jax.lax.all_gather(
                                    local_topk_ids_u8,
                                    axis_name=expert_axis,
                                    axis=0,
                                    tiled=True,
                                )
                        ag_c = _moe_b2_all_gather_local(i8_c)
                        ag_chunks.append((off, ck, ag_c, sc_c))
                        off += ck
                    stream_shard_mid = smid
                    if ag_chunks[0][3] is not None:
                        sc_local = (
                            ag_chunks[0][3]
                            if len(ag_chunks) == 1
                            else jnp.concatenate(
                                [sc_v for _, _, _, sc_v in ag_chunks], axis=0
                            )
                        )
                        hidden_states_scale = jax.lax.all_gather(
                            sc_local, axis_name=expert_axis, axis=0, tiled=True
                        ).reshape(-1)
                    else:
                        hidden_states_scale = None
                    if _b2_direct_fp8_2half:
                        local_topk_ids_u8_b, global_topk_u8_b, _ = jax.lax.optimization_barrier(
                            (local_topk_ids_u8, global_topk_u8, prev_i8)
                        )
                        (
                            raw_local_topk_ids,
                            local_topk_ids,
                            global_topk_ids,
                            inv_perm_c,
                            local_topk_weights,
                            active_cnt_local,
                            pipe_cm_plan,
                            local_t_recv,
                            precomputed_routing,
                            hs_4d,
                        ) = _finish_stage2_routing(
                            local_topk_ids_u8_b, global_topk_u8_b, local_topk_weights, None
                        )
                        if len(ag_chunks) == 1:
                            hidden_states = ag_chunks[0][2].reshape(
                                ep_size * t_local, k_grp, 128
                            )
                        else:
                            hidden_states = jnp.concatenate(
                                [
                                    ag_c.reshape(ep_size, ck_c * k_grp, 128)
                                    for _, ck_c, ag_c, _ in ag_chunks
                                ],
                                axis=1,
                            ).reshape(ep_size * t_local, k_grp, 128)
                    else:
                        hs_4d = None
                        for _off_c, _ck_c, _ag_c, _ in ag_chunks[:-1]:
                            hs_4d = dequant_chunk_gmm_layout(
                                _ag_c,
                                hs_4d,
                                row_offset=_off_c,
                                total_tok=t_local,
                            )
                        local_topk_ids_u8_b, global_topk_u8_b, hs_4d, _ = jax.lax.optimization_barrier(
                            (local_topk_ids_u8, global_topk_u8, hs_4d, prev_i8)
                        )
                        (
                            raw_local_topk_ids,
                            local_topk_ids,
                            global_topk_ids,
                            inv_perm_c,
                            local_topk_weights,
                            active_cnt_local,
                            pipe_cm_plan,
                            local_t_recv,
                            precomputed_routing,
                            hs_4d,
                        ) = _finish_stage2_routing(
                            local_topk_ids_u8_b, global_topk_u8_b, local_topk_weights, hs_4d
                        )
                        _off_last, _ck_last, _ag_last, _ = ag_chunks[-1]
                        hs_4d = dequant_chunk_gmm_layout(
                            _ag_last,
                            hs_4d,
                            row_offset=_off_last,
                            total_tok=t_local,
                        )
                        hidden_states = hs_4d.reshape(ep_size * t_local, he_dim // 128, 128)
            elif (
                (fused_b1_b2_mode in (1, 2) and (t_local % 128 == 0))
                or (
                    fused_b1_b2_mode in (3, 4)
                    and (t_local % 128 == 0)
                    and (t_local % 256 != 0)
                )
                or (
                    _b2_direct_fp8_1pass
                    and fused_b1_b2_mode in (1, 2, 3, 4)
                    and (t_local % 128 == 0)
                )
            ):
                if _b2_direct_fp8_1pass:
                    (
                        fp8_all,
                        sc_local_1d,
                        stream_shard_mid,
                        local_topk_ids_u8,
                        local_topk_weights,
                    ) = pallas_fused_b1_b2_wpool_quant(
                        attn_s,
                        stream_s_b2,
                        a_attn,
                        b_attn,
                        pffn_w,
                        w_r,
                        bias,
                        wp_fp8,
                        wp_sc,
                        pe_w,
                        router_mode=router_mode,
                        fp8_wpool=(fused_b1_b2_mode in (2, 4)),
                        half_idx=None,
                        topk=topk,
                        stream_bf16=eff_stream_bf16,
                        emit_fp8_gmm=True,
                        static_fp8_scale=(
                            _static_fp8_lhs_scale if _use_static_fp8_lhs else 0.0
                        ),
                        wpool_layer_idx=wp_layer_idx,
                        **_b2_fp4_kw,
                    )
                    i8_all = fp8_all.reshape(
                        t_local * (he_dim // (256 if _eff_ag_fp4_scale > 0.0 else 128)),
                        128,
                    )
                else:
                    sc_local_1d = None
                    (
                        i8_all,
                        stream_shard_mid,
                        local_topk_ids_u8,
                        local_topk_weights,
                    ) = pallas_fused_b1_b2_wpool_quant(
                        attn_s,
                        stream_s_b2,
                        a_attn,
                        b_attn,
                        pffn_w,
                        w_r,
                        bias,
                        wp_fp8,
                        wp_sc,
                        pe_w,
                        router_mode=router_mode,
                        fp8_wpool=(fused_b1_b2_mode in (2, 4)),
                        half_idx=None,
                        topk=topk,
                        stream_bf16=eff_stream_bf16,
                        wpool_layer_idx=wp_layer_idx,
                    )
                i8_all, local_topk_ids_u8 = jax.lax.optimization_barrier(
                    (i8_all, local_topk_ids_u8)
                )
                if ep_size == 16 and t_local == 128 and not _has_topk_prune:
                    local_topk_ids_u8, global_topk_u8, local_topk_weights = (
                        _finalize_topk_prune_and_ag(
                            local_topk_ids_u8,
                            local_topk_weights,
                            tkp_cfg,
                            axis_name=expert_axis,
                            t_local=t_local,
                            topk=topk,
                            eplb_replicas=_eplb_rep_prune,
                        )
                    )
                    ag_i8 = _moe_b2_all_gather_local(i8_all)
                else:
                    ag_i8 = _moe_b2_all_gather_local(i8_all)
                    local_topk_ids_u8, global_topk_u8, local_topk_weights = (
                        _finalize_topk_prune_and_ag(
                            local_topk_ids_u8,
                            local_topk_weights,
                            tkp_cfg,
                            axis_name=expert_axis,
                            t_local=t_local,
                            topk=topk,
                            eplb_replicas=_eplb_rep_prune,
                        )
                    )
                if _b2_direct_fp8_1pass and sc_local_1d is not None:
                    hidden_states_scale = jax.lax.all_gather(
                        sc_local_1d, axis_name=expert_axis, axis=0, tiled=True
                    ).reshape(-1)
                local_topk_ids_u8_b, global_topk_u8_b, _ = (
                    jax.lax.optimization_barrier(
                        (local_topk_ids_u8, global_topk_u8, i8_all)
                    )
                )
                eff_n_loc_rt = num_local_experts + eff_cm_slots_pipe
                eff_go_rt = my_id * eff_n_loc_rt if eff_cm_pipe else go_val
                (
                    raw_local_topk_ids,
                    local_topk_ids,
                    global_topk_ids,
                    inv_perm_c,
                    local_topk_weights,
                    active_cnt_local,
                    pipe_cm_plan,
                ) = _route_ids(
                    local_topk_ids_u8_b, global_topk_u8_b, local_topk_weights
                )
                if _needs_moe_micro_chunk:
                    local_t_recv = None
                    precomputed_routing = None
                elif eff_hoist_routing or _has_sentinel or eff_cm_pipe:
                    lhs_indices, group_sizes, group_start_arg, local_t_recv = (
                        compute_block_scatter_routing(
                            global_topk_ids,
                            eff_go_rt,
                            my_id,
                            ep_size=ep_size,
                            num_local_experts=eff_n_loc_rt,
                            topk=topk,
                            stable_sort=bool(
                                (eplb_mode and eplb_mode != "off") or eff_cm_pipe
                            ),
                            has_pad_sentinel=_has_sentinel,
                            precomputed_counts=_pallas_counts_slot[0],
                        )
                    )
                    (
                        inv_perm_c,
                        lhs_indices,
                        group_sizes,
                        group_start_arg,
                        local_t_recv,
                    ) = jax.lax.optimization_barrier(
                        (
                            inv_perm_c,
                            lhs_indices,
                            group_sizes,
                            group_start_arg,
                            local_t_recv,
                        )
                    )
                    precomputed_routing = (lhs_indices, group_sizes, group_start_arg)
                else:
                    local_t_recv = jnp.sum(
                        (
                            (local_topk_ids < go_val)
                            | (local_topk_ids >= go_val + num_local_experts)
                        ).astype(jnp.int32)
                    )
                    inv_perm_c, local_t_recv = jax.lax.optimization_barrier(
                        (inv_perm_c, local_t_recv)
                    )
                    precomputed_routing = None
                if _b2_direct_fp8_1pass:
                    hidden_states = ag_i8.reshape(
                        ep_size * t_local,
                        he_dim // (256 if _eff_ag_fp4_scale > 0.0 else 128),
                        128,
                    )
                elif _use_pq_lhs_fp8:
                    hidden_states, hidden_states_scale = (
                        _convert_both_halves_fp8_gmm_layout(ag_i8, None, None, None)
                    )
                else:
                    hs_4d = dequant_single_gmm_layout(ag_i8)
                    hidden_states = hs_4d.reshape(ep_size * t_local, he_dim // 128, 128)
            elif fused_b1_b2_mode in (3, 4) and (t_local % 256 == 0):
                if _use_b2_pow2 and (t_local & (t_local - 1)) != 0 and t_local >= 384:
                    if t_local % 384 == 0 and ((t_local // 3) & (t_local // 3 - 1)) == 0:
                        c0_tok = t_local - (t_local // 3)
                    else:
                        pow2_c0 = 1 << ((t_local // 2).bit_length() - 1)
                        c0_tok = (
                            t_local - pow2_c0
                            if (pow2_c0 % 128 == 0 and (t_local - pow2_c0) >= 128)
                            else (t_local // 2)
                        )
                else:
                    c0_tok = t_local // 2
                c1_tok = t_local - c0_tok
                half_tok = c0_tok
                fp8_wp = fused_b1_b2_mode == 4
                _use_row_range = _use_b2_pow2 and (c0_tok != c1_tok)
                if _b2_direct_fp8_2half:
                    fp8_0, sc_0, smid_0, tk_u8_0, tk_w_0 = (
                        pallas_fused_b1_b2_wpool_quant(
                            attn_s,
                            stream_s_b2,
                            a_attn,
                            b_attn,
                            pffn_w,
                            w_r,
                            bias,
                            wp_fp8,
                            wp_sc,
                            pe_w,
                            router_mode=router_mode,
                            fp8_wpool=fp8_wp,
                            half_idx=None if _use_row_range else 0,
                            row_range=(0, c0_tok) if _use_row_range else None,
                            full_stream_mid=True,
                            topk=topk,
                            stream_bf16=eff_stream_bf16,
                            emit_fp8_gmm=True,
                            static_fp8_scale=(
                                _static_fp8_lhs_scale if _use_static_fp8_lhs else 0.0
                            ),
                            wpool_layer_idx=wp_layer_idx,
                            **_b2_fp4_kw,
                        )
                    )
                    i8_0 = fp8_0.reshape(
                        c0_tok * (he_dim // (256 if _eff_ag_fp4_scale > 0.0 else 128)),
                        128,
                    )
                else:
                    sc_0 = None
                    i8_0, smid_0, tk_u8_0, tk_w_0 = pallas_fused_b1_b2_wpool_quant(
                        attn_s,
                        stream_s_b2,
                        a_attn,
                        b_attn,
                        pffn_w,
                        w_r,
                        bias,
                        wp_fp8,
                        wp_sc,
                        pe_w,
                        router_mode=router_mode,
                        fp8_wpool=fp8_wp,
                        half_idx=0,
                        full_stream_mid=True,
                        topk=topk,
                        stream_bf16=eff_stream_bf16,
                        wpool_layer_idx=wp_layer_idx,
                    )
                i8_0, smid_0, tk_u8_0, tk_w_0 = jax.lax.optimization_barrier(
                    (i8_0, smid_0, tk_u8_0, tk_w_0)
                )
                ag_i8_0 = _moe_b2_all_gather_local(i8_0)
                attn_s_1, stream_s_1, smid_0_1, _ = jax.lax.optimization_barrier(
                    (attn_s, stream_s_b2, smid_0, i8_0)
                )
                if _b2_direct_fp8_2half:
                    fp8_1, sc_1, stream_shard_mid, tk_u8_1, tk_w_1 = (
                        pallas_fused_b1_b2_wpool_quant(
                            attn_s_1,
                            stream_s_1,
                            a_attn,
                            b_attn,
                            pffn_w,
                            w_r,
                            bias,
                            wp_fp8,
                            wp_sc,
                            pe_w,
                            router_mode=router_mode,
                            fp8_wpool=fp8_wp,
                            half_idx=None if _use_row_range else 1,
                            row_range=(c0_tok, t_local) if _use_row_range else None,
                            stream_mid_prev=smid_0_1,
                            topk=topk,
                            stream_bf16=eff_stream_bf16,
                            emit_fp8_gmm=True,
                            static_fp8_scale=(
                                _static_fp8_lhs_scale if _use_static_fp8_lhs else 0.0
                            ),
                            wpool_layer_idx=wp_layer_idx,
                            **_b2_fp4_kw,
                        )
                    )
                    i8_1 = fp8_1.reshape(
                        c1_tok * (he_dim // (256 if _eff_ag_fp4_scale > 0.0 else 128)),
                        128,
                    )
                else:
                    sc_1 = None
                    i8_1, stream_shard_mid, tk_u8_1, tk_w_1 = (
                        pallas_fused_b1_b2_wpool_quant(
                            attn_s_1,
                            stream_s_1,
                            a_attn,
                            b_attn,
                            pffn_w,
                            w_r,
                            bias,
                            wp_fp8,
                            wp_sc,
                            pe_w,
                            router_mode=router_mode,
                            fp8_wpool=fp8_wp,
                            half_idx=1,
                            stream_mid_prev=smid_0_1,
                            topk=topk,
                            stream_bf16=eff_stream_bf16,
                            wpool_layer_idx=wp_layer_idx,
                        )
                    )
                local_topk_ids_u8 = jnp.concatenate([tk_u8_0, tk_u8_1], axis=0)
                local_topk_weights = jnp.concatenate([tk_w_0, tk_w_1], axis=0)
                i8_1 = jax.lax.optimization_barrier(i8_1)
                ag_i8_1 = _moe_b2_all_gather_local(i8_1)
                local_topk_ids_u8, global_topk_u8, local_topk_weights = (
                    _finalize_topk_prune_and_ag(
                        local_topk_ids_u8,
                        local_topk_weights,
                        tkp_cfg,
                        axis_name=expert_axis,
                        t_local=t_local,
                        topk=topk,
                        eplb_replicas=_eplb_rep_prune,
                    )
                )
                if _b2_direct_fp8_2half and sc_0 is not None:
                    if c0_tok != c1_tok:
                        ag_sc_0 = jax.lax.all_gather(
                            sc_0, axis_name=expert_axis, axis=0, tiled=True
                        ).reshape(ep_size, c0_tok)
                        ag_sc_1 = jax.lax.all_gather(
                            sc_1, axis_name=expert_axis, axis=0, tiled=True
                        ).reshape(ep_size, c1_tok)
                        hidden_states_scale = jnp.concatenate(
                            [ag_sc_0, ag_sc_1], axis=1
                        ).reshape(-1)
                    else:
                        sc_01_local = jnp.concatenate([sc_0, sc_1], axis=0)
                        hidden_states_scale = jax.lax.all_gather(
                            sc_01_local, axis_name=expert_axis, axis=0, tiled=True
                        ).reshape(-1)
                ovl_deq0_env = getattr(
                    envs, "SGLANG_TPU_MUSE_KERNEL_OVERLAP_DEQ0_ROUTING_AG", None
                )
                use_ovl_deq0 = bool(ovl_deq0_env is not None and ovl_deq0_env.get())
                if use_ovl_deq0 and not (dequant_1pass or _use_pq_lhs_fp8):
                    ag_i8_0_b, _ = jax.lax.optimization_barrier((ag_i8_0, i8_1))
                    hs_4d = dequant_half_gmm_layout(ag_i8_0_b, None)
                    hs_4d, local_topk_ids_u8_b, global_topk_u8_b = (
                        jax.lax.optimization_barrier(
                            (hs_4d, local_topk_ids_u8, global_topk_u8)
                        )
                    )
                else:
                    local_topk_ids_u8_b, global_topk_u8_b, _ = (
                        jax.lax.optimization_barrier(
                            (local_topk_ids_u8, global_topk_u8, i8_1)
                        )
                    )
                    hs_4d = (
                        None
                        if (dequant_1pass or _use_pq_lhs_fp8)
                        else dequant_half_gmm_layout(ag_i8_0, None)
                    )
                (
                    raw_local_topk_ids,
                    local_topk_ids,
                    global_topk_ids,
                    inv_perm_c,
                    local_topk_weights,
                    active_cnt_local,
                    pipe_cm_plan,
                    local_t_recv,
                    precomputed_routing,
                    hs_4d,
                ) = _finish_stage2_routing(
                    local_topk_ids_u8_b, global_topk_u8_b, local_topk_weights, hs_4d
                )
                if _b2_direct_fp8_2half:
                    # Use 3D DUS even when c0_tok == c1_tok: XLA lowers FP8 jnp.concatenate
                    # on axis=1 to pad_maximum_fusion (pad(-448)->f32->max->fp8).
                    k_grp = he_dim // (256 if _eff_ag_fp4_scale > 0.0 else 128)
                    hs_buf = jnp.empty(
                        (ep_size, t_local * k_grp, 128),
                        dtype=ag_i8_0.dtype,
                    )
                    hs_buf = jax.lax.dynamic_update_slice(
                        hs_buf,
                        ag_i8_0.reshape(ep_size, c0_tok * k_grp, 128),
                        (0, 0, 0),
                    )
                    hs_buf = jax.lax.dynamic_update_slice(
                        hs_buf,
                        ag_i8_1.reshape(ep_size, c1_tok * k_grp, 128),
                        (0, c0_tok * k_grp, 0),
                    )
                    hidden_states = hs_buf.reshape(ep_size * t_local, k_grp, 128)
                elif _use_pq_lhs_fp8:
                    hidden_states, hidden_states_scale = (
                        _convert_both_halves_fp8_gmm_layout(
                            ag_i8_0, None, ag_i8_1, None
                        )
                    )
                elif dequant_1pass:
                    hs_4d = dequant_both_halves_gmm_layout(
                        ag_i8_0, None, ag_i8_1, None
                    )
                    hidden_states = hs_4d.reshape(ep_size * t_local, he_dim // 128, 128)
                else:
                    hs_4d = dequant_half_gmm_layout(ag_i8_1, None, hs_4d)
                    hidden_states = hs_4d.reshape(ep_size * t_local, he_dim // 128, 128)
            elif eff_b2_two_half:
                half_tok = t_local // 2
                if b1_two_half:
                    r_bf16_0, r_fp8_0, r_sc_0, smid_0, tk_u8_0, tk_w_0 = _call_b1(
                        attn_s[:half_tok], stream_s[:half_tok]
                    )
                    i8_0, sc0_1d = _call_b2(r_bf16_0, r_fp8_0, r_sc_0, half_idx=None)
                    if b2_i8pack:
                        i8_0, smid_0, tk_u8_0, tk_w_0 = jax.lax.optimization_barrier(
                            (i8_0, smid_0, tk_u8_0, tk_w_0)
                        )
                    else:
                        i8_0, sc0_1d, smid_0, tk_u8_0, tk_w_0 = (
                            jax.lax.optimization_barrier(
                                (i8_0, sc0_1d, smid_0, tk_u8_0, tk_w_0)
                            )
                        )
                    ag_i8_0 = _moe_b2_all_gather_local(i8_0)
                    if not b2_pack_sc and not b2_i8pack:
                        ag_sc_0 = jax.lax.psum(
                            jnp.where(rank_mask_2d, sc0_1d[None, :], jnp.bfloat16(0.0)),
                            axis_name=expert_axis,
                        )
                    a_1, s_1, _ = jax.lax.optimization_barrier(
                        (attn_s[half_tok:], stream_s[half_tok:], i8_0)
                    )
                    r_bf16_1, r_fp8_1, r_sc_1, smid_1, tk_u8_1, tk_w_1 = _call_b1(
                        a_1, s_1
                    )
                    stream_shard_mid = jnp.concatenate([smid_0, smid_1], axis=0)
                    local_topk_ids_u8 = jnp.concatenate([tk_u8_0, tk_u8_1], axis=0)
                    local_topk_weights = jnp.concatenate([tk_w_0, tk_w_1], axis=0)
                    local_topk_ids_u8, global_topk_u8, local_topk_weights = (
                        _finalize_topk_prune_and_ag(
                            local_topk_ids_u8,
                            local_topk_weights,
                            tkp_cfg,
                            axis_name=expert_axis,
                            t_local=t_local,
                            topk=topk,
                            eplb_replicas=_eplb_rep_prune,
                        )
                    )
                    if b2_fp8_lhs:
                        r_fp8_1, r_sc_1, _ = jax.lax.optimization_barrier(
                            (r_fp8_1, r_sc_1, global_topk_u8)
                        )
                        i8_1, sc1_1d = _call_b2(None, r_fp8_1, r_sc_1, half_idx=None)
                    else:
                        r_bf16_1, _ = jax.lax.optimization_barrier(
                            (r_bf16_1, global_topk_u8)
                        )
                        i8_1, sc1_1d = _call_b2(r_bf16_1, None, None, half_idx=None)
                else:
                    (
                        router_in_bf16,
                        router_in_fp8,
                        router_in_sc_pad,
                        stream_shard_mid,
                        local_topk_ids_u8,
                        local_topk_weights,
                    ) = _call_b1(attn_s, stream_s)
                    local_topk_ids_u8, global_topk_u8, local_topk_weights = (
                        _finalize_topk_prune_and_ag(
                            local_topk_ids_u8,
                            local_topk_weights,
                            tkp_cfg,
                            axis_name=expert_axis,
                            t_local=t_local,
                            topk=topk,
                            eplb_replicas=_eplb_rep_prune,
                        )
                    )
                    if b2_fp8_lhs:
                        r_fp8_0, r_sc_0, _ = jax.lax.optimization_barrier(
                            (router_in_fp8, router_in_sc_pad, global_topk_u8)
                        )
                        i8_0, sc0_1d = _call_b2(None, r_fp8_0, r_sc_0, half_idx=0)
                    else:
                        r_bf16_0, _ = jax.lax.optimization_barrier(
                            (router_in_bf16, global_topk_u8)
                        )
                        i8_0, sc0_1d = _call_b2(r_bf16_0, None, None, half_idx=0)

                    if b2_i8pack or b2_pack_bf16_sc:
                        i8_0 = jax.lax.optimization_barrier(i8_0)
                    else:
                        i8_0, sc0_1d = jax.lax.optimization_barrier((i8_0, sc0_1d))
                    ag_i8_0 = _moe_b2_all_gather_local(i8_0)
                    if b2_pack_bf16_sc:
                        ag_sc_0 = None
                    elif not b2_pack_sc and not b2_i8pack:
                        ag_sc_0 = jax.lax.psum(
                            jnp.where(rank_mask_2d, sc0_1d[None, :], jnp.bfloat16(0.0)),
                            axis_name=expert_axis,
                        )

                    if b2_fp8_lhs:
                        if b2_i8pack or b2_pack_bf16_sc:
                            r_fp8_1, r_sc_1, _ = jax.lax.optimization_barrier(
                                (router_in_fp8, router_in_sc_pad, i8_0)
                            )
                            i8_1, _ = _call_b2(None, r_fp8_1, r_sc_1, half_idx=1)
                            sc1_1d = None
                        else:
                            r_fp8_1, r_sc_1, _, _ = jax.lax.optimization_barrier(
                                (router_in_fp8, router_in_sc_pad, i8_0, sc0_1d)
                            )
                            i8_1, sc1_1d = _call_b2(None, r_fp8_1, r_sc_1, half_idx=1)
                    elif b2_pack_bf16_sc:
                        r_bf16_1, _ = jax.lax.optimization_barrier(
                            (router_in_bf16, i8_0)
                        )
                        i8_1, sc1_1d = _call_b2(r_bf16_1, None, None, half_idx=1)
                    else:
                        r_bf16_1, _, _ = jax.lax.optimization_barrier(
                            (router_in_bf16, i8_0, sc0_1d)
                        )
                        i8_1, sc1_1d = _call_b2(r_bf16_1, None, None, half_idx=1)

                if b2_deq0_first:
                    if b2_i8pack or b2_pack_bf16_sc:
                        i8_1 = jax.lax.optimization_barrier(i8_1)
                    else:
                        i8_1, sc1_1d = jax.lax.optimization_barrier((i8_1, sc1_1d))
                    ag_i8_1 = _moe_b2_all_gather_local(i8_1)
                    if b2_pack_bf16_sc:
                        ag_sc_1 = None
                    elif not b2_i8pack:
                        if b2_pack_sc:
                            sc01_1d = jnp.concatenate([sc0_1d, sc1_1d], axis=0)
                            ag_sc_01 = jax.lax.psum(
                                jnp.where(
                                    rank_mask_2d, sc01_1d[None, :], jnp.bfloat16(0.0)
                                ),
                                axis_name=expert_axis,
                            )
                            ag_sc_0 = ag_sc_01[:, :half_tok]
                            ag_sc_1 = ag_sc_01[:, half_tok:]
                        else:
                            ag_sc_1 = jax.lax.psum(
                                jnp.where(
                                    rank_mask_2d, sc1_1d[None, :], jnp.bfloat16(0.0)
                                ),
                                axis_name=expert_axis,
                            )
                    if b2_deq0_new_buffer:
                        assert not b2_i8pack
                        local_topk_ids_u8_b, global_topk_u8_b, _ = (
                            jax.lax.optimization_barrier(
                                (local_topk_ids_u8, global_topk_u8, i8_1)
                            )
                        )
                        if dequant_1pass:
                            hs_4d = None
                        elif gmm_layout_deq:
                            hs_4d = dequant_half_gmm_layout(ag_i8_0, ag_sc_0)
                        else:
                            hs_4d = dequant_half0_new_buffer(ag_i8_0, ag_sc_0)
                        if (
                            hs_4d is not None
                            and envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_MODE.get() == 3
                        ):
                            # Order local_topk_ids_u8_b after hs_4d so MXU-based sort-free inv_perm_c
                            # cannot be hoisted ahead of SparseCore async all-gather start!
                            hs_4d, local_topk_ids_u8_b = jax.lax.optimization_barrier(
                                (hs_4d, local_topk_ids_u8_b)
                            )
                    else:
                        hs_4d = jnp.empty(
                            (ep_size, 2, half_tok, he_dim), dtype=jnp.bfloat16
                        )
                        local_topk_ids_u8_b, global_topk_u8_b, hs_4d, _ = (
                            jax.lax.optimization_barrier(
                                (local_topk_ids_u8, global_topk_u8, hs_4d, i8_1)
                            )
                        )
                        if b2_i8pack:
                            hs_4d = dequant_into_half_packed_1way(
                                hs_4d, ag_i8_0, half_idx=0
                            )
                        else:
                            hs_4d = _dequant_into_half(
                                hs_4d, ag_i8_0, ag_sc_0, half_idx=0
                            )
                    eff_n_loc_rt = num_local_experts + eff_cm_slots_pipe
                    eff_go_rt = my_id * eff_n_loc_rt if eff_cm_pipe else go_val
                    (
                        raw_local_topk_ids,
                        local_topk_ids,
                        global_topk_ids,
                        inv_perm_c,
                        local_topk_weights,
                        active_cnt_local,
                        pipe_cm_plan,
                    ) = _route_ids(
                        local_topk_ids_u8_b, global_topk_u8_b, local_topk_weights
                    )
                    if _needs_moe_micro_chunk:
                        if not dequant_1pass:
                            hs_4d = jax.lax.optimization_barrier(hs_4d)
                        local_t_recv = None
                        precomputed_routing = None
                    elif eff_hoist_routing or _has_sentinel or eff_cm_pipe:
                        lhs_indices, group_sizes, group_start_arg, local_t_recv = (
                            compute_block_scatter_routing(
                                global_topk_ids,
                                eff_go_rt,
                                my_id,
                                ep_size=ep_size,
                                num_local_experts=eff_n_loc_rt,
                                topk=topk,
                                stable_sort=bool(
                                    (eplb_mode and eplb_mode != "off") or eff_cm_pipe
                                ),
                                has_pad_sentinel=_has_sentinel,
                                precomputed_counts=_pallas_counts_slot[0],
                            )
                        )
                        if dequant_1pass:
                            (
                                inv_perm_c,
                                lhs_indices,
                                group_sizes,
                                group_start_arg,
                                local_t_recv,
                            ) = jax.lax.optimization_barrier(
                                (
                                    inv_perm_c,
                                    lhs_indices,
                                    group_sizes,
                                    group_start_arg,
                                    local_t_recv,
                                )
                            )
                        else:
                            (
                                hs_4d,
                                inv_perm_c,
                                lhs_indices,
                                group_sizes,
                                group_start_arg,
                                local_t_recv,
                            ) = jax.lax.optimization_barrier(
                                (
                                    hs_4d,
                                    inv_perm_c,
                                    lhs_indices,
                                    group_sizes,
                                    group_start_arg,
                                    local_t_recv,
                                )
                            )
                        precomputed_routing = (
                            lhs_indices,
                            group_sizes,
                            group_start_arg,
                        )
                    else:
                        local_t_recv = jnp.sum(
                            (
                                (local_topk_ids < go_val)
                                | (local_topk_ids >= go_val + num_local_experts)
                            ).astype(jnp.int32)
                        )
                        if dequant_1pass:
                            inv_perm_c, local_t_recv = jax.lax.optimization_barrier(
                                (inv_perm_c, local_t_recv)
                            )
                        else:
                            hs_4d, inv_perm_c, local_t_recv = (
                                jax.lax.optimization_barrier(
                                    (hs_4d, inv_perm_c, local_t_recv)
                                )
                            )
                        precomputed_routing = None
                    if b2_i8pack:
                        hs_4d = dequant_into_half_packed_1way(
                            hs_4d, ag_i8_1, half_idx=1
                        )
                    elif dequant_1pass:
                        hs_4d = dequant_both_halves_gmm_layout(
                            ag_i8_0, ag_sc_0, ag_i8_1, ag_sc_1
                        )
                    elif gmm_layout_deq:
                        hs_4d = dequant_half_gmm_layout(ag_i8_1, ag_sc_1, hs_4d)
                    else:
                        hs_4d = _dequant_into_half(hs_4d, ag_i8_1, ag_sc_1, half_idx=1)
                    hidden_states = hs_4d.reshape(ep_size * t_local, he_dim // 128, 128)
                else:
                    if b2_i8pack:
                        i8_1 = jax.lax.optimization_barrier(i8_1)
                    else:
                        i8_1, sc1_1d = jax.lax.optimization_barrier((i8_1, sc1_1d))
                    eff_n_loc_rt = num_local_experts + eff_cm_slots_pipe
                    eff_go_rt = my_id * eff_n_loc_rt if eff_cm_pipe else go_val
                    (
                        raw_local_topk_ids,
                        local_topk_ids,
                        global_topk_ids,
                        inv_perm_c,
                        local_topk_weights,
                        active_cnt_local,
                        pipe_cm_plan,
                    ) = _route_ids(
                        local_topk_ids_u8, global_topk_u8, local_topk_weights
                    )

                    if _needs_moe_micro_chunk:
                        local_t_recv = None
                        precomputed_routing = None
                    elif eff_hoist_routing or _has_sentinel or eff_cm_pipe:
                        lhs_indices, group_sizes, group_start_arg, local_t_recv = (
                            compute_block_scatter_routing(
                                global_topk_ids,
                                eff_go_rt,
                                my_id,
                                ep_size=ep_size,
                                num_local_experts=eff_n_loc_rt,
                                topk=topk,
                                stable_sort=bool(
                                    (eplb_mode and eplb_mode != "off") or eff_cm_pipe
                                ),
                                has_pad_sentinel=_has_sentinel,
                                precomputed_counts=_pallas_counts_slot[0],
                            )
                        )
                        precomputed_routing = (
                            lhs_indices,
                            group_sizes,
                            group_start_arg,
                        )
                    else:
                        local_t_recv = jnp.sum(
                            (
                                (local_topk_ids < go_val)
                                | (local_topk_ids >= go_val + num_local_experts)
                            ).astype(jnp.int32)
                        )
                        precomputed_routing = None

                    ag_i8_1 = _moe_b2_all_gather_local(i8_1)
                    hs_4d = jnp.empty(
                        (ep_size, 2, half_tok, he_dim), dtype=jnp.bfloat16
                    )
                    if b2_i8pack:
                        hs_4d = dequant_into_half_packed_1way(
                            hs_4d, ag_i8_0, half_idx=0
                        )
                        hs_4d = dequant_into_half_packed_1way(
                            hs_4d, ag_i8_1, half_idx=1
                        )
                    else:
                        if b2_pack_sc:
                            sc01_1d = jnp.concatenate([sc0_1d, sc1_1d], axis=0)
                            ag_sc_01 = jax.lax.psum(
                                jnp.where(
                                    rank_mask_2d, sc01_1d[None, :], jnp.bfloat16(0.0)
                                ),
                                axis_name=expert_axis,
                            )
                            ag_sc_0 = ag_sc_01[:, :half_tok]
                            ag_sc_1 = ag_sc_01[:, half_tok:]
                        else:
                            ag_sc_1 = jax.lax.psum(
                                jnp.where(
                                    rank_mask_2d, sc1_1d[None, :], jnp.bfloat16(0.0)
                                ),
                                axis_name=expert_axis,
                            )
                        hs_4d = _dequant_into_half(hs_4d, ag_i8_0, ag_sc_0, half_idx=0)
                        hs_4d = _dequant_into_half(hs_4d, ag_i8_1, ag_sc_1, half_idx=1)
                    hidden_states = hs_4d.reshape(ep_size * t_local, he_dim // 128, 128)
            else:
                (
                    router_in_bf16,
                    router_in_fp8,
                    router_in_sc_pad,
                    stream_shard_mid,
                    local_topk_ids_u8,
                    local_topk_weights,
                ) = _call_b1(attn_s, stream_s)
                local_topk_ids_u8, global_topk_u8, local_topk_weights = (
                    _finalize_topk_prune_and_ag(
                        local_topk_ids_u8,
                        local_topk_weights,
                        tkp_cfg,
                        axis_name=expert_axis,
                        t_local=t_local,
                        topk=topk,
                        eplb_replicas=_eplb_rep_prune,
                    )
                )
                i8_all, sc_1d = _call_b2(
                    router_in_bf16, router_in_fp8, router_in_sc_pad, half_idx=None
                )
                ag_i8 = jax.lax.all_gather(
                    i8_all, axis_name=expert_axis, axis=0, tiled=True
                )
                ag_i8_data, ag_sc = _unpack_ag_i8_and_scale(
                    ag_i8,
                    sc_1d,
                    expert_axis=expert_axis,
                    b2_i8pack=b2_i8pack,
                    he_dim=he_dim,
                )
                eff_n_loc_rt = num_local_experts + eff_cm_slots_pipe
                eff_go_rt = my_id * eff_n_loc_rt if eff_cm_pipe else go_val
                (
                    raw_local_topk_ids,
                    local_topk_ids,
                    global_topk_ids,
                    inv_perm_c,
                    local_topk_weights,
                    active_cnt_local,
                    pipe_cm_plan,
                ) = _route_ids(local_topk_ids_u8, global_topk_u8, local_topk_weights)
                if _needs_moe_micro_chunk:
                    local_t_recv = None
                    precomputed_routing = None
                elif _has_sentinel or eff_cm_pipe:
                    lhs_indices, group_sizes, group_start_arg, local_t_recv = (
                        compute_block_scatter_routing(
                            global_topk_ids,
                            eff_go_rt,
                            my_id,
                            ep_size=ep_size,
                            num_local_experts=eff_n_loc_rt,
                            topk=topk,
                            stable_sort=bool(
                                (eplb_mode and eplb_mode != "off") or eff_cm_pipe
                            ),
                            has_pad_sentinel=_has_sentinel,
                        )
                    )
                    precomputed_routing = (lhs_indices, group_sizes, group_start_arg)
                else:
                    local_t_recv = jnp.sum(
                        (
                            (local_topk_ids < go_val)
                            | (local_topk_ids >= go_val + num_local_experts)
                        ).astype(jnp.int32)
                    )
                    precomputed_routing = None
                hidden_states = (ag_i8_data.astype(jnp.bfloat16) * ag_sc).reshape(
                    ep_size * t_local, he_dim // 128, 128
                )

        d_coal = bool(envs.SGLANG_TPU_MUSE_KERNEL_D_COAL_GATHER.get())
        d_ik_ag = bool(envs.SGLANG_TPU_MUSE_KERNEL_D_IN_KERNEL_AG.get())
        w4_wu_qbs = int(envs.SGLANG_TPU_MUSE_KERNEL_W4_WUNPOOL.get() or 0)
        has_w4_wu = (
            w4_wu_qbs > 0 and jnp.dtype(wu_fp8.dtype) == jnp.float4_e2m1fn
        )
        eff_w4_wu_qbs = w4_wu_qbs if has_w4_wu else 0
        uses_4slab_scrub = (
            d_layout == "4slab"
            and not (d_coal or d_ik_ag or has_w4_wu)
            and t_local < 256
        )

        if wgate_ag_overlap_mode is None:
            _wgate_ovl_env = getattr(
                envs, "SGLANG_TPU_MUSE_KERNEL_MOE_OVERLAP_WGATE_AG", None
            )
            _wgate_ovl_mode = (
                int(_wgate_ovl_env.get() or 0) if _wgate_ovl_env is not None else 0
            )
        else:
            _wgate_ovl_mode = int(wgate_ag_overlap_mode)
        extra_ag_outs: tuple[jax.Array, ...] = ()
        if extra_ag_xs and _wgate_ovl_mode != 2:
            # Gate post-B2 AG so extra static weight AGs overlap GMM_1+GMM_2 without B2 AG contention.
            if hidden_states is not None:
                _ag_locked = jax.lax.optimization_barrier((*extra_ag_xs, hidden_states))
                _ag_ins, hidden_states = _ag_locked[:-1], _ag_locked[-1]
            elif _w82_half_payload is not None:
                _ag0_locked = jax.lax.optimization_barrier((*extra_ag_xs, _w82_half_payload[0][0]))
                _ag_ins = _ag0_locked[:-1]
                _w82_half_payload = (
                    (_ag0_locked[-1], *_w82_half_payload[0][1:]),
                    *_w82_half_payload[1:],
                )
            else:
                _ag_locked = jax.lax.optimization_barrier((*extra_ag_xs, attn_s))
                _ag_ins, attn_s = _ag_locked[:-1], _ag_locked[-1]
            extra_ag_outs = tuple(
                jax.lax.all_gather(x, axis_name=expert_axis, axis=0, tiled=False)
                for x in _ag_ins
            )

        with jax.named_scope("stage3_kernel_c_gmm_fused_rs"):
            if ep_tp2_mode:
                from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op import (
                    _ep_tp2_virtual_ids,
                )

                hs_by_rank = hidden_states.reshape(ep_size, t_local, he_dim)
                gids_by_rank = global_topk_ids.reshape(ep_size, t_local, topk)
                pnw_1d = pnw_l.reshape((he_dim,)).astype(jnp.float32) + 1.0
                max_c_local = max(128, 4096 // ep_size)
                v_parts = []
                for r_st in range(0, t_local, max_c_local):
                    c_loc = min(max_c_local, t_local - r_st)
                    hs_c = hs_by_rank[:, r_st : r_st + c_loc, :].reshape(
                        ep_size * c_loc, he_dim
                    )
                    gids_c = gids_by_rank[:, r_st : r_st + c_loc, :].reshape(
                        ep_size * c_loc, topk
                    )
                    virt_ids_c = _ep_tp2_virtual_ids(
                        gids_c, e_chip=num_local_experts, chipmate_xor=1
                    )
                    virt_w_c = jnp.ones(
                        (c_loc, topk * 2), dtype=hidden_states.dtype
                    )
                    raw_c = moe_gmm_local_rs_nodedup(
                        hs_c,
                        w1_l,
                        w1s_l,
                        None,
                        w2_l,
                        w2s_l,
                        None,
                        None,
                        None,
                        go_l_flat,
                        virt_w_c,
                        virt_ids_c,
                        None,
                        activation="silu",
                        topk=topk * 2,
                        ep_size=ep_size,
                        ep_axis_name=expert_axis,
                        has_post_norm=False,
                        sp_enabled=True,
                        fp8_direct_write=False,
                        expert_tp=False,
                        fp4_w4a16=False,
                        block_scatter=False,
                        return_raw_out_buf=True,
                    )
                    out_4d = raw_c.reshape(2, topk, c_loc, -1)[:, :, :, :he_dim]
                    z_f32 = out_4d[0].astype(jnp.float32) + out_4d[1].astype(
                        jnp.float32
                    )
                    u_f32 = z_f32 * pnw_1d[None, None, :]
                    v_bf16 = (
                        u_f32
                        * jax.lax.rsqrt(
                            jnp.mean(u_f32 * u_f32, axis=-1, keepdims=True)
                            + jnp.float32(1e-8)
                        )
                    ).astype(jnp.bfloat16)
                    v_parts.append(jnp.swapaxes(v_bf16, 0, 1))
                v_all = (
                    v_parts[0]
                    if len(v_parts) == 1
                    else jnp.concatenate(v_parts, axis=0)
                )
                out_buf_3d = v_all.reshape(t_local * topk, he_dim // 128, 128)
                inv_perm_c = jnp.arange(t_local * topk, dtype=jnp.int32).reshape(
                    t_local, topk
                )
            else:
                go_l_eff = (
                    go_l_flat.at[0].set(my_id * (num_local_experts + eff_cm_slots_pipe))
                    if eff_cm_pipe
                    else go_l_flat
                )
                _eff_static_lhs = (
                    _static_fp8_lhs_scale
                    if (_b2_direct_fp8_1pass or _b2_direct_fp8_2half or _use_fused_b2_ag)
                    else 0.0
                )
                _hs_dt_chk = (
                    _w82_half_payload[0][0].dtype
                    if _w82_half_payload is not None
                    else hidden_states.dtype
                )
                _hs_is_fp4_lhs = (
                    jnp.dtype(_hs_dt_chk) == jnp.int8
                    and _eff_ag_fp4_scale > 0.0
                )
                _eff_lhs_fp4_scale = _eff_ag_fp4_scale if _hs_is_fp4_lhs else 0.0
                _eff_lhs_fp4_pew = pe_w if _hs_is_fp4_lhs else None
                _eff_n_loc_p = num_local_experts + eff_cm_slots_pipe
                _eff_go_p = my_id * _eff_n_loc_p if eff_cm_pipe else go_val

                def _call_moe_gmm(
                    hs_in,
                    tw_in,
                    gids_in,
                    trecv_in,
                    precomp_rt_in,
                    cm_plan_in,
                    hs_sc_in,
                    act_cnt_in,
                    inv_in,
                    *,
                    strag_pruned_in: bool,
                ):
                    ob = moe_gmm_local_rs_nodedup(
                        hs_in,
                        w1_l,
                        w1s_l,
                        None,
                        w2_l,
                        w2s_l,
                        None,
                        None,
                        None,
                        go_l_eff,
                        tw_in,
                        gids_in,
                        pnw_l,
                        activation="silu",
                        topk=topk,
                        ep_size=ep_size,
                        ep_axis_name=expert_axis,
                        has_post_norm=True,
                        sp_enabled=True,
                        fp8_direct_write=False,
                        expert_tp=False,
                        fp4_w4a16=False,
                        local_t_recv=trecv_in,
                        return_tiled=True,
                        block_scatter=True,
                        return_raw_out_buf=True,
                        precomputed_routing=precomp_rt_in,
                        precomputed_chipmate_plan=cm_plan_in,
                        hidden_states_scale=hs_sc_in,
                        static_fp8_lhs_scale=_eff_static_lhs,
                        smem_window_strag_pruned=strag_pruned_in,
                        lhs_fp4_scale=_eff_lhs_fp4_scale,
                        lhs_fp4_pew=_eff_lhs_fp4_pew,
                    )
                    _ob_size_m = ep_size * ob.shape[0]
                    _u16_env_g = int(
                        envs.SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS.get() or 0
                    )
                    _i32_env_g = int(
                        envs.SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS.get() or 0
                    )
                    _rot_env_g = int(
                        envs.SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS.get() or 0
                    )
                    _eo_env_g = int(
                        envs.SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8.get() or 0
                    )
                    _smem_cap_g = (
                        (73_728 if ep_size >= 16 else 98_304)
                        if hs_sc_in is not None
                        else (98_304 if ep_size >= 16 else 131_072)
                    )
                    _cf_bs_no_inter32 = (
                        _i32_env_g <= 0
                        or _rot_env_g < 2
                        or _eo_env_g > 0
                        or (
                            _u16_env_g < 0
                            and (
                                hs_sc_in is not None
                                or hs_in.shape[0] > 65_536
                                or fused_rs_smem_rows(_ob_size_m, ep_size, False)
                                <= _smem_cap_g
                            )
                        )
                    )
                    _cf_bs_scrubbed = bool(
                        _ob_size_m >= 262_144
                        and precomp_rt_in is not None
                        and len(precomp_rt_in) >= 3
                        and precomp_rt_in[2].shape[0]
                        >= 2 + ep_size + _eff_n_loc_p * ep_size
                        and _cf_bs_no_inter32
                    )
                    _gmm_scrubbed_head = bool(
                        (
                            envs.SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA.get()
                            and (_ob_size_m < 262_144)
                            and (
                                envs.SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META.get()
                                or envs.SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS.get()
                                or envs.SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS.get()
                                or bool(
                                    envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_FP8_GMM_TILES.get()
                                )
                            )
                        )
                        or _cf_bs_scrubbed
                    )
                    if act_cnt_in is not None and (
                        ((not uses_4slab_scrub) and not _gmm_scrubbed_head)
                        or _has_topk_prune
                        or (_needs_moe_micro_chunk and _has_sentinel and not _gmm_scrubbed_head)
                    ):
                        safe_rows = min(1024, ob.shape[0])

                        def _zero_unwritten_head(b):
                            row_iota = jnp.arange(safe_rows, dtype=jnp.int32)[:, None, None]
                            return b.at[:safe_rows].set(
                                jnp.where(
                                    row_iota >= act_cnt_in,
                                    jnp.zeros((), dtype=b.dtype),
                                    b[:safe_rows],
                                )
                            )

                        ob = jax.lax.cond(
                            act_cnt_in < safe_rows,
                            _zero_unwritten_head,
                            lambda b: b,
                            ob,
                        )
                    return ob, inv_in

                def _check_smem_window_ovf(
                    gids_in,
                    precomp_rt_in,
                    size_m_in: int,
                    smem_rows_in: int,
                    precomp_rank_cnts=None,
                ):
                    if isinstance(precomp_rank_cnts, tuple) and precomp_rank_cnts[0] == "psum":
                        _gs_ovf = precomp_rank_cnts[1]
                        _loc_cnt_ovf = jnp.sum(
                            jax.lax.dynamic_slice_in_dim(
                                _gs_ovf, _eff_go_p, _eff_n_loc_p
                            )
                        )
                        return (
                            jax.lax.psum(
                                (_loc_cnt_ovf > jnp.int32(smem_rows_in)).astype(
                                    jnp.int32
                                ),
                                axis_name=expert_axis,
                            )
                            > jnp.int32(0)
                        )
                    if ep_size in (8, 16) and _eff_n_loc_p > 0:
                        _rank_cnts_p = (
                            precomp_rank_cnts
                            if precomp_rank_cnts is not None
                            else pallas_count_ranks(
                                gids_in,
                                ep_size=ep_size,
                                num_local_experts=_eff_n_loc_p,
                            )
                        )
                        _zsr_env_p = getattr(
                            envs, "SGLANG_TPU_MUSE_KERNEL_ZERO_SORT_ROUTING", None
                        )
                        _zero_lst_p = (
                            bool(envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get())
                            or bool(_zsr_env_p is not None and _zsr_env_p.get())
                        ) and (topk & (topk - 1)) == 0
                        if _zero_lst_p:
                            _span_all_p = _rank_cnts_p
                        else:
                            _gst_all_p = jnp.cumsum(_rank_cnts_p) - _rank_cnts_p
                            _base_all_p = jnp.minimum(
                                (_gst_all_p // 128) * 128,
                                jnp.int32(size_m_in - smem_rows_in),
                            )
                            _span_all_p = (_gst_all_p + _rank_cnts_p) - _base_all_p
                        return jnp.any(_span_all_p > jnp.int32(smem_rows_in))
                    _, _gsz_p, _gst_p = precomp_rt_in
                    _loc_cnt_p = jnp.sum(
                        jax.lax.dynamic_slice_in_dim(
                            _gsz_p, _eff_go_p, _eff_n_loc_p
                        )
                    )
                    _base_w_p = jnp.minimum(
                        (_gst_p[0] // 128) * 128,
                        jnp.int32(size_m_in - smem_rows_in),
                    )
                    _span_p = (_gst_p[0] + _loc_cnt_p) - _base_w_p
                    return (
                        jax.lax.psum(
                            (_span_p > jnp.int32(smem_rows_in)).astype(jnp.int32),
                            axis_name=expert_axis,
                        )
                        > jnp.int32(0)
                    )

                def _run_chunked_safe_moe_on(
                    hs_in,
                    gids_in,
                    lids_in,
                    tw_in,
                    hs_sc_in,
                    cm_plan_in,
                    t_loc_in: int,
                    out_dtype_k,
                    out_tail_shape: tuple[int, ...] | None = None,
                ):
                    c_sub = 256
                    n_sub = t_loc_in // c_sub
                    _hs_sub_k = int(hs_in.shape[-2])
                    hs_5d = hs_in.reshape(ep_size, n_sub, c_sub, _hs_sub_k, 128)
                    gids_4d = gids_in.reshape(ep_size, n_sub, c_sub, topk)
                    lids_3d = lids_in.reshape(n_sub, c_sub, topk)
                    tw_3d = tw_in.reshape(n_sub, c_sub, topk)
                    hs_sc_3d = (
                        hs_sc_in.reshape(ep_size, n_sub, c_sub)
                        if hs_sc_in is not None
                        else None
                    )
                    tail_sh = (he_dim // 128, 128) if out_tail_shape is None else out_tail_shape
                    out_init = jnp.zeros(
                        (n_sub, c_sub * topk, *tail_sh),
                        dtype=out_dtype_k,
                    )
                    inv_init = jnp.zeros((n_sub, c_sub, topk), dtype=jnp.int32)

                    def _sub_body(k, carry):
                        out_acc, inv_acc = carry
                        hs_k = hs_5d[:, k].reshape(ep_size * c_sub, _hs_sub_k, 128)
                        gids_k = gids_4d[:, k].reshape(ep_size * c_sub, topk)
                        lids_k = lids_3d[k]
                        tw_k = tw_3d[k]
                        hs_sc_k = (
                            hs_sc_3d[:, k].reshape(ep_size * c_sub)
                            if hs_sc_3d is not None
                            else None
                        )
                        lhs_k, gsz_k, gst_k, trecv_k = compute_block_scatter_routing(
                            gids_k,
                            _eff_go_p,
                            my_id,
                            ep_size=ep_size,
                            num_local_experts=_eff_n_loc_p,
                            topk=topk,
                            stable_sort=bool(
                                (eplb_mode and eplb_mode != "off") or eff_cm_pipe
                            ),
                            has_pad_sentinel=_has_sentinel,
                        )
                        inv_k = _compute_local_inv_perm(
                            lids_k,
                            ep_size * _eff_n_loc_p + (1 if _has_sentinel else 0),
                        )
                        l_k_active = lids_k < (ep_size * _eff_n_loc_p)
                        safe_k = min(1024, c_sub * topk)
                        if _has_sentinel:
                            safe_mask_k = (
                                jax.lax.shift_left(
                                    jnp.int32(1),
                                    jnp.int32(31) - jax.lax.clz(jnp.int32(safe_k)),
                                )
                                - jnp.int32(1)
                            )
                            pad_spread_k = (
                                jnp.arange(c_sub * topk, dtype=jnp.int32)
                                & safe_mask_k
                            ).reshape(c_sub, topk)
                            inv_k = jnp.where(l_k_active, inv_k, pad_spread_k)
                        raw_k = moe_gmm_local_rs_nodedup(
                            hs_k,
                            w1_l,
                            w1s_l,
                            None,
                            w2_l,
                            w2s_l,
                            None,
                            None,
                            None,
                            go_l_eff,
                            tw_k,
                            gids_k,
                            pnw_l,
                            activation="silu",
                            topk=topk,
                            ep_size=ep_size,
                            ep_axis_name=expert_axis,
                            has_post_norm=True,
                            sp_enabled=True,
                            fp8_direct_write=False,
                            expert_tp=False,
                            fp4_w4a16=False,
                            local_t_recv=trecv_k,
                            return_tiled=True,
                            block_scatter=True,
                            return_raw_out_buf=True,
                            precomputed_routing=(lhs_k, gsz_k, gst_k),
                            precomputed_chipmate_plan=cm_plan_in,
                            hidden_states_scale=hs_sc_k,
                            static_fp8_lhs_scale=_eff_static_lhs,
                            smem_window_strag_pruned=_smem_strag_pruned,
                            lhs_fp4_scale=_eff_lhs_fp4_scale,
                            lhs_fp4_pew=_eff_lhs_fp4_pew,
                        )
                        act_k = jnp.sum(l_k_active.astype(jnp.int32))
                        _gmm_scrubbed_head_mc = bool(
                            envs.SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA.get()
                            and (ep_size * c_sub * topk < 262_144)
                            and (
                                envs.SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META.get()
                                or envs.SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS.get()
                                or envs.SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS.get()
                                or bool(envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_FP8_GMM_TILES.get())
                            )
                        )
                        if (
                            ((not uses_4slab_scrub) and not _gmm_scrubbed_head_mc)
                            or _has_topk_prune
                            or (_has_sentinel and not _gmm_scrubbed_head_mc)
                        ):
                            raw_k = jax.lax.cond(
                                act_k < safe_k,
                                lambda b: b.at[:safe_k].set(
                                    jnp.where(
                                        jnp.arange(safe_k, dtype=jnp.int32)[:, None, None]
                                        >= act_k,
                                        jnp.zeros((), dtype=b.dtype),
                                        b[:safe_k],
                                    )
                                ),
                                lambda b: b,
                                raw_k,
                            )
                        out_acc = out_acc.at[k].set(raw_k)
                        inv_acc = inv_acc.at[k].set(
                            inv_k + k * jnp.int32(c_sub * topk)
                        )
                        return out_acc, inv_acc

                    out_f, inv_f = jax.lax.fori_loop(
                        0, n_sub, _sub_body, (out_init, inv_init)
                    )
                    return (
                        out_f.reshape(t_loc_in * topk, *tail_sh),
                        inv_f.reshape(t_loc_in, topk),
                    )

                if _needs_moe_micro_chunk:
                    _size_m_mc = ep_size * _mc_c_tok * topk
                    _smem_rows_mc = fused_rs_smem_rows(_size_m_mc, ep_size, False)

                    def _build_mc_routing(gids_k, lids_k, c_tok_k):
                        cm_plan_k = None
                        if eff_cm_pipe:
                            _tile_m_mc = _query_kernel_tile_m(
                                _eff_n_loc_p, ep_size * c_tok_k * topk
                            )
                            if eff_cm_slots_pipe >= 2:
                                from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
                                    plan_prefill_chipmate_2slot_jax,
                                )

                                _slot_xors_mc = (1, 2, 4) if eff_cm_slots_pipe == 3 else (1, 1)
                                gids_k, _cm_all_k = plan_prefill_chipmate_2slot_jax(
                                    gids_k,
                                    ep_size=ep_size,
                                    num_local_experts=num_local_experts,
                                    tile_m=_tile_m_mc,
                                    chipmate_xor=1,
                                    mode=eff_cm_mode_pipe,
                                    slot_xors=_slot_xors_mc,
                                )
                                _cm_entries_k = []
                                for _ci in range(eff_cm_slots_pipe):
                                    _cm_entries_k.extend(
                                        [_cm_all_k[my_id, 3 * _ci + 0], _cm_all_k[my_id, 3 * _ci + 1]]
                                    )
                                cm_plan_k = jnp.stack(_cm_entries_k)
                            else:
                                from sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner import (
                                    plan_prefill_chipmate_jax,
                                )

                                gids_k, _cm_all_k = plan_prefill_chipmate_jax(
                                    gids_k,
                                    ep_size=ep_size,
                                    num_local_experts=num_local_experts,
                                    tile_m=_tile_m_mc,
                                    chipmate_xor=1,
                                    mode=eff_cm_mode_pipe,
                                )
                                cm_plan_k = _cm_all_k[my_id, :2]
                            lids_k = jax.lax.dynamic_slice_in_dim(
                                gids_k, my_id * c_tok_k, c_tok_k, axis=0
                            )
                        _pallas_counts_slot[0] = None
                        _n_buckets_k = ep_size * _eff_n_loc_p + (1 if _has_sentinel else 0)
                        if _can_use_pallas_sf(_eff_n_loc_p, t_local_in=c_tok_k):
                            inv_k = _run_pallas_local_inv_perm(
                                lids_k,
                                gids_k,
                                _eff_go_p,
                                _eff_n_loc_p,
                                total_id_buckets=_n_buckets_k,
                                has_pad_sentinel_in=_has_sentinel,
                                t_local_in=c_tok_k,
                            )
                        else:
                            inv_k = _compute_local_inv_perm(lids_k, _n_buckets_k)
                        _pre_cnts_k = _pallas_counts_slot[0]
                        _pallas_counts_slot[0] = None
                        if eff_hoist_routing or _has_sentinel or eff_cm_pipe:
                            lhs_k, gsz_k, gst_k, trecv_k = compute_block_scatter_routing(
                                gids_k,
                                _eff_go_p,
                                my_id,
                                ep_size=ep_size,
                                num_local_experts=_eff_n_loc_p,
                                topk=topk,
                                stable_sort=bool(
                                    (eplb_mode and eplb_mode != "off") or eff_cm_pipe
                                ),
                                has_pad_sentinel=_has_sentinel,
                                precomputed_counts=_pre_cnts_k,
                            )
                            precomp_k = (lhs_k, gsz_k, gst_k)
                        else:
                            trecv_k = jnp.sum(
                                (
                                    (lids_k < go_val)
                                    | (lids_k >= go_val + num_local_experts)
                                ).astype(jnp.int32)
                            )
                            precomp_k = None
                        act_k = None
                        if _has_sentinel:
                            l_k_active = lids_k < (ep_size * _eff_n_loc_p)
                            act_k = jnp.sum(l_k_active.astype(jnp.int32))
                            safe_mc = min(1024, c_tok_k * topk)
                            safe_mask_mc = (
                                jax.lax.shift_left(
                                    jnp.int32(1),
                                    jnp.int32(31) - jax.lax.clz(jnp.int32(safe_mc)),
                                )
                                - jnp.int32(1)
                            )
                            pad_spread_mc = (
                                jnp.arange(c_tok_k * topk, dtype=jnp.int32)
                                & safe_mask_mc
                            ).reshape(c_tok_k, topk)
                            inv_k = jnp.where(l_k_active, inv_k, pad_spread_mc)
                        return gids_k, lids_k, trecv_k, precomp_k, cm_plan_k, act_k, inv_k

                    def _exec_mc_chunk(
                        hs_k,
                        tw_k,
                        gids_k,
                        lids_k,
                        trecv_k,
                        precomp_k,
                        cm_plan_k,
                        hs_sc_k,
                        act_k,
                        inv_k,
                        c_tok_k: int,
                        out_dtype_k,
                        tail_shape_k: tuple[int, ...],
                    ):
                        def _run_mc_1pass():
                            return _call_moe_gmm(
                                hs_k,
                                tw_k,
                                gids_k,
                                trecv_k,
                                precomp_k,
                                cm_plan_k,
                                hs_sc_k,
                                act_k,
                                inv_k,
                                strag_pruned_in=False,
                            )

                        _rk_cnts_here = None
                        if isinstance(inv_k, tuple):
                            inv_k, _rk_cnts_here, _off_k_fb, _h_tm_fb = inv_k
                        else:
                            _off_k_fb, _h_tm_fb = 0, 128
                        _sz_m_exec = ep_size * c_tok_k * topk
                        _smem_rows_exec = fused_rs_smem_rows(_sz_m_exec, ep_size, False)
                        if (
                            precomp_k is not None
                            and c_tok_k >= 256
                            and c_tok_k % 256 == 0
                            and _smem_rows_exec < _sz_m_exec
                            and (_smem_rows_exec < 131_072 or _sz_m_exec > 524_288)
                        ):
                            _any_ovf_k = _check_smem_window_ovf(
                                gids_k,
                                precomp_k,
                                _sz_m_exec,
                                _smem_rows_exec,
                                _rk_cnts_here,
                            )

                            def _fb_chunked():
                                _g_fb, _l_fb = gids_k, lids_k
                                if _g_fb.dtype == jnp.uint8:
                                    from .routing_pallas import (
                                        pallas_qblock_remap_virtual_ids,
                                    )

                                    _g_fb, _l_fb = pallas_qblock_remap_virtual_ids(
                                        _g_fb,
                                        my_id,
                                        ep_size=ep_size,
                                        num_local_experts=num_local_experts,
                                        num_base_local=num_base_local,
                                        topk=topk,
                                        quantum=_h_tm_fb,
                                        valid_tokens=vt_arg,
                                        tok_stride=t_local,
                                        tok_chunk=c_tok_k,
                                        tok_off=_off_k_fb,
                                    )
                                return _run_chunked_safe_moe_on(
                                    hs_k,
                                    _g_fb,
                                    _l_fb,
                                    tw_k,
                                    hs_sc_k,
                                    cm_plan_k,
                                    c_tok_k,
                                    out_dtype_k,
                                    tail_shape_k,
                                )

                            return jax.lax.cond(_any_ovf_k, _fb_chunked, _run_mc_1pass)
                        return _run_mc_1pass()

                    if _w82_half_payload is not None:
                        if vt_arg is not None and causal_chunk_stream:
                            from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import (
                                chunk_major_global_token_ids_jax,
                                resolve_causal_chunks,
                            )

                            _ccs_chunks_w83 = resolve_causal_chunks(
                                t_local, causal_chunk_spec
                            )
                            _ccs_tok_ids_2d = (
                                None
                                if len(_ccs_chunks_w83) == 1
                                else chunk_major_global_token_ids_jax(
                                    ep_size, _ccs_chunks_w83
                                )
                            )
                        else:
                            _ccs_tok_ids_2d = None

                        def _prep_route_chunk(u8_lk, u8_gk, tw_lk, off_k, c_tok_k):
                            _h_tile_m = _query_kernel_tile_m(
                                _eff_n_loc_p, size_m_override=ep_size * c_tok_k * topk
                            )
                            if _allow_fused_qblock_sortfree_route(
                                pallas_sf_rt,
                                sortfree_prefill=bool(
                                    envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL.get()
                                ),
                                compact_local_sort=int(
                                    envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT.get()
                                    or 0
                                ),
                                has_topk_prune=_has_topk_prune,
                                needs_moe_micro_chunk=False,
                                eff_cm_pipe=eff_cm_pipe,
                                ccs_ok=(_ccs_tok_ids_2d is None),
                                eplb_mode=eplb_mode,
                                num_local_experts=num_local_experts,
                                num_base_local=num_base_local,
                                ep_size=ep_size,
                                t_tok=c_tok_k,
                                topk=topk,
                                quantum=_h_tile_m,
                                eff_hoist_routing=eff_hoist_routing,
                                check_smem_fb_rep_cap=True,
                                allow_t1024=True,
                                allow_ep8_t1024=True,
                            ):
                                from .routing_pallas import (
                                    pallas_fused_qblock_sortfree_route,
                                )

                                _rot_ck = bool(
                                    int(
                                        envs.SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS.get()
                                        or 0
                                    )
                                    >= 2
                                    and (ep_size * c_tok_k) > (4096 // max(1, topk))
                                )
                                if vt_arg is not None:
                                    _vt = vt_arg.reshape(-1)[0].astype(jnp.int32)
                                    _l_tok_ids = (
                                        my_id * t_local
                                        + off_k
                                        + jnp.arange(c_tok_k, dtype=jnp.int32)
                                    )[:, None]
                                    l_act_k = _l_tok_ids < _vt
                                    tw_k = jnp.where(
                                        l_act_k, tw_lk, jnp.bfloat16(0.0)
                                    )
                                    act_k = jnp.sum(
                                        jnp.broadcast_to(
                                            l_act_k, (c_tok_k, topk)
                                        ).astype(jnp.int32)
                                    )
                                else:
                                    l_act_k = None
                                    tw_k = tw_lk
                                    act_k = None
                                inv_k, gs_k, gst_k, trecv_k, rk_k, ck_k = (
                                    pallas_fused_qblock_sortfree_route(
                                        u8_gk,
                                        u8_lk,
                                        _eff_go_p,
                                        my_id,
                                        vt_arg,
                                        ep_size=ep_size,
                                        num_local_experts=num_local_experts,
                                        num_base_local=num_base_local,
                                        topk=topk,
                                        quantum=_h_tile_m,
                                        tok_stride=t_local,
                                        tok_chunk=c_tok_k,
                                        tok_off=off_k,
                                        has_pad_sentinel=_has_sentinel,
                                        zero_local_start=True,
                                        native_pack=True,
                                        compact_rotate_rs=_rot_ck,
                                        skip_sentinel_bucket=True,
                                        return_rank_cnts=True,
                                        bitonic_stage_a=(
                                            (ep_size == 8 and c_tok_k in (2048, 4096))
                                            or (ep_size == 16 and c_tok_k in (3072, 4096))
                                        ),
                                        fast_stage_b=(
                                            (ep_size == 8 and c_tok_k in (1024, 2048))
                                            or (ep_size == 16 and c_tok_k in (2048, 3072, 4096))
                                        ),
                                        omit_omid_on_tier0=True,
                                    )
                                )
                                _tok_ids_f = jnp.arange(
                                    ep_size * c_tok_k * topk, dtype=jnp.int32
                                ) >> (topk.bit_length() - 1)
                                lhs_k = _sort_local_packed_lhs_indices(
                                    global_topk_ids=u8_gk,
                                    topk_indices_flat=u8_gk.reshape(-1),
                                    tok_ids_flat=_tok_ids_f,
                                    go_val=_eff_go_p,
                                    my_id=my_id,
                                    num_tokens=ep_size * c_tok_k,
                                    chunk_size=c_tok_k,
                                    ep_size=ep_size,
                                    num_local_experts=num_local_experts,
                                    topk=topk,
                                    rotate_rs=_rot_ck,
                                    compact_mode=1,
                                    precomputed_compact_keys=ck_k,
                                    allow_hbm_stream=(
                                        c_tok_k >= 8192
                                        or (ep_size == 8 and t_local >= 8192)
                                        or (ep_size >= 16 and c_tok_k >= 3072)
                                    ),
                                    allow_ovz_ep8=(ep_size != 8 or c_tok_k >= 8192 or t_local >= 8192),
                                )
                                if _has_sentinel and l_act_k is not None:
                                    safe_mc = min(1024, c_tok_k * topk)
                                    safe_mask_mc = (
                                        jax.lax.shift_left(
                                            jnp.int32(1),
                                            jnp.int32(31)
                                            - jax.lax.clz(jnp.int32(safe_mc)),
                                        )
                                        - jnp.int32(1)
                                    )
                                    pad_spread_mc = (
                                        jnp.arange(
                                            c_tok_k * topk, dtype=jnp.int32
                                        )
                                        & safe_mask_mc
                                    ).reshape(c_tok_k, topk)
                                    inv_k = jnp.where(l_act_k, inv_k, pad_spread_mc)
                                return (
                                    tw_k,
                                    u8_gk,
                                    u8_lk,
                                    trecv_k,
                                    (lhs_k, gs_k, gst_k),
                                    None,
                                    act_k,
                                    (inv_k, rk_k, off_k, _h_tile_m),
                                )
                            raw_lk = u8_lk.astype(jnp.int32)
                            raw_gk = u8_gk.astype(jnp.int32)
                            if vt_arg is not None:
                                _vt = vt_arg.reshape(-1)[0].astype(jnp.int32)
                                if _ccs_tok_ids_2d is not None:
                                    _h_ids_2d = _ccs_tok_ids_2d[
                                        :, off_k : off_k + c_tok_k
                                    ]
                                    _g_tok_ids = _h_ids_2d.reshape(-1, 1)
                                    _l_tok_ids = jax.lax.dynamic_slice_in_dim(
                                        _h_ids_2d, my_id, 1, axis=0
                                    ).reshape(c_tok_k, 1)
                                else:
                                    _g_tok_ids = (
                                        jnp.arange(ep_size, dtype=jnp.int32)[:, None] * t_local
                                        + off_k
                                        + jnp.arange(c_tok_k, dtype=jnp.int32)[None, :]
                                    ).reshape(-1, 1)
                                    _l_tok_ids = (
                                        my_id * t_local
                                        + off_k
                                        + jnp.arange(c_tok_k, dtype=jnp.int32)
                                    )[:, None]
                                g_act_k = _g_tok_ids < _vt
                                l_act_k = _l_tok_ids < _vt
                            else:
                                g_act_k = None
                                l_act_k = None
                            if eplb_mode and eplb_mode != "off" and num_local_experts > num_base_local:
                                _sent_b = jnp.int32(ep_size * num_base_local)
                                _mg = jnp.where(g_act_k, raw_gk, _sent_b) if g_act_k is not None else raw_gk
                                _ml = jnp.where(l_act_k, raw_lk, _sent_b) if l_act_k is not None else raw_lk
                                g_ids_k, l_ids_k = remap_zeroglue_virtual_ids(
                                    _mg,
                                    my_id,
                                    ep_size=ep_size,
                                    num_local_experts=num_local_experts,
                                    num_base_local=num_base_local,
                                    mode=eplb_mode,
                                    quantum=_h_tile_m,
                                )
                            else:
                                _sent = jnp.int32(ep_size * num_local_experts)
                                g_ids_k = jnp.where(g_act_k, raw_gk, _sent) if g_act_k is not None else raw_gk
                                l_ids_k = jnp.where(l_act_k, raw_lk, _sent) if l_act_k is not None else raw_lk
                            if _has_sentinel:
                                _sent_eff = jnp.int32(ep_size * _eff_n_loc_p)
                                g_ids_k = jnp.where(g_act_k, g_ids_k, _sent_eff)
                                l_ids_k = jnp.where(l_act_k, l_ids_k, _sent_eff)
                                tw_k = jnp.where(l_act_k, tw_lk, jnp.bfloat16(0.0))
                            else:
                                tw_k = tw_lk
                            g_ids_k, l_ids_k, trecv_k, precomp_k, cm_plan_k, act_k, inv_k = (
                                _build_mc_routing(g_ids_k, l_ids_k, c_tok_k)
                            )
                            return tw_k, g_ids_k, l_ids_k, trecv_k, precomp_k, cm_plan_k, act_k, inv_k

                        def _ov_1pass_shape():
                            _p0 = _w82_half_payload[0]
                            hs_0 = _p0[0].reshape(ep_size * _p0[7], k_grp, 128)
                            tw_0, gids_0, _, trecv_0, precomp_0, cm_0, act_0, inv_0 = (
                                _prep_route_chunk(_p0[1], _p0[2], _p0[3], _p0[6], _p0[7])
                            )
                            if isinstance(inv_0, tuple):
                                inv_0 = inv_0[0]
                            return _call_moe_gmm(
                                hs_0,
                                tw_0,
                                gids_0,
                                trecv_0,
                                precomp_0,
                                cm_0,
                                None,
                                act_0,
                                inv_0,
                                strag_pruned_in=False,
                            )

                        _ov_shape_s = jax.eval_shape(_ov_1pass_shape)[0]
                        _ov_out_dt = _ov_shape_s.dtype
                        _ov_tail_sh = _ov_shape_s.shape[1:]

                        _w85_gmm_outs = []
                        _n_pkts = len(_w82_half_payload)
                        _lazy_rt = bool((_n_pkts == 2 and ((ep_size >= 16 and t_local in (2048, 4096)) or (ep_size == 8 and t_local in (8192,)))) or (_n_pkts == 3 and ep_size >= 16 and t_local == 8192))
                        _lazy_last = bool(ep_size >= 16 and _n_pkts == 3 and t_local == 8192)
                        if _lazy_rt:
                            # Compute chunk 0 routing under AG_0's wait; defer chunk 1 until after GMM_0.
                            _p0_rt = _w82_half_payload[0]
                            _rt_cur = _prep_route_chunk(
                                _p0_rt[1], _p0_rt[2], _p0_rt[3], _p0_rt[6], _p0_rt[7]
                            )
                            _pre_routes = None
                        elif _lazy_last:
                            # Pre-compute chunks 0..N-2 under AG_0's wait; defer final chunk until after GMM_{N-2}.
                            _pre_routes = [
                                _prep_route_chunk(_pc[1], _pc[2], _pc[3], _pc[6], _pc[7])
                                for _pc in _w82_half_payload[:-1]
                            ]
                            _rt_cur = None
                        else:
                            # Pre-compute chunk routing under AG_0's wait before GMM_0.
                            _pre_routes = [
                                _prep_route_chunk(_pc[1], _pc[2], _pc[3], _pc[6], _pc[7])
                                for _pc in _w82_half_payload
                            ]
                            _rt_cur = None
                        _ag_cur = _w82_half_payload[0][0]
                        for _ci in range(_n_pkts):
                            _pc = _w82_half_payload[_ci]
                            _tw_m, _gids, _lids, _trecv, _precomp, _cm, _act, _inv = (
                                _rt_cur
                                if (_lazy_rt or (_lazy_last and _ci == _n_pkts - 1))
                                else _pre_routes[_ci]
                            )
                            _hs_c = _ag_cur.reshape(ep_size * _pc[7], k_grp, 128)
                            _out_c, _inv_c = _exec_mc_chunk(
                                _hs_c, _tw_m, _gids, _lids, _trecv, _precomp, _cm, None, _act, _inv,
                                _pc[7], _ov_out_dt, _ov_tail_sh,
                            )
                            _w85_gmm_outs.append((_out_c, _inv_c, _tw_m, _pc[5], _pc[6], _pc[7]))
                            if _ci + 1 < _n_pkts:
                                _np = _w82_half_payload[_ci + 1]
                                if _ci + 2 < _n_pkts and _w82_half_payload[_ci + 2][0] is None:
                                    _np_ag = _w82_half_payload[_ci + 2]
                                    _out_c, _inv_c, _tw_m, _ag_cur, _i8_ag_n = jax.lax.optimization_barrier(
                                        (_out_c, _inv_c, _tw_m, _np[0], _np_ag[4])
                                    )
                                    _ag_pipe_async = _moe_b2_all_gather_local(_i8_ag_n)
                                    _w82_half_payload = (
                                        *_w82_half_payload[: _ci + 2],
                                        (_ag_pipe_async, *_np_ag[1:]),
                                        *_w82_half_payload[_ci + 3 :],
                                    )
                                else:
                                    _out_c, _inv_c, _tw_m, _ag_cur = jax.lax.optimization_barrier(
                                        (_out_c, _inv_c, _tw_m, _np[0])
                                    )
                                _w85_gmm_outs[-1] = (_out_c, _inv_c, _tw_m, _pc[5], _pc[6], _pc[7])
                                if _lazy_rt or (_lazy_last and _ci + 1 == _n_pkts - 1):
                                    _rt_cur = _prep_route_chunk(
                                        _np[1], _np[2], _np[3], _np[6], _np[7]
                                    )

                        local_topk_weights = jnp.concatenate([x[2] for x in _w85_gmm_outs], axis=0)
                        raw_local_topk_ids = jnp.concatenate(
                            [p[1].astype(jnp.int32) for p in _w82_half_payload], axis=0
                        )
                        if next_in_gather_rows == 0:
                            _w82_half_outs = tuple(_w85_gmm_outs)
                            out_buf_3d = None
                            inv_perm_c = None
                        else:
                            out_buf_3d = jnp.concatenate([x[0] for x in _w85_gmm_outs], axis=0)
                            inv_perm_c = jnp.concatenate(
                                [x[1] + jnp.int32(x[4] * topk) for x in _w85_gmm_outs], axis=0
                            )
                    else:
                        _hs_mc_k = int(hidden_states.shape[-2])
                        hs_mc_5d = hidden_states.reshape(
                            ep_size, _mc_n_chunks, _mc_c_tok, _hs_mc_k, 128
                        )
                        gids_mc_4d = global_topk_ids.reshape(
                            ep_size, _mc_n_chunks, _mc_c_tok, topk
                        )
                        lids_mc_3d = local_topk_ids.reshape(
                            _mc_n_chunks, _mc_c_tok, topk
                        )
                        tw_mc_3d = local_topk_weights.reshape(
                            _mc_n_chunks, _mc_c_tok, topk
                        )
                        hs_sc_mc_3d = (
                            hidden_states_scale.reshape(ep_size, _mc_n_chunks, _mc_c_tok)
                            if hidden_states_scale is not None
                            else None
                        )

                        def _prepare_mc_chunk(k):
                            hs_k = hs_mc_5d[:, k].reshape(
                                ep_size * _mc_c_tok, _hs_mc_k, 128
                            )
                            gids_k = gids_mc_4d[:, k].reshape(ep_size * _mc_c_tok, topk)
                            lids_k = lids_mc_3d[k]
                            tw_k = tw_mc_3d[k]
                            hs_sc_k = (
                                hs_sc_mc_3d[:, k].reshape(ep_size * _mc_c_tok)
                                if hs_sc_mc_3d is not None
                                else None
                            )
                            gids_k, lids_k, trecv_k, precomp_k, cm_plan_k, act_k, inv_k = (
                                _build_mc_routing(gids_k, lids_k, _mc_c_tok)
                            )
                            return hs_k, tw_k, gids_k, lids_k, trecv_k, precomp_k, cm_plan_k, hs_sc_k, act_k, inv_k

                        def _mc_1pass_shape():
                            (
                                hs_0,
                                tw_0,
                                gids_0,
                                _lids_0,
                                trecv_0,
                                precomp_0,
                                cm_plan_0,
                                hs_sc_0,
                                act_0,
                                inv_0,
                            ) = _prepare_mc_chunk(jnp.int32(0))
                            return _call_moe_gmm(
                                hs_0,
                                tw_0,
                                gids_0,
                                trecv_0,
                                precomp_0,
                                cm_plan_0,
                                hs_sc_0,
                                act_0,
                                inv_0,
                                strag_pruned_in=False,
                            )

                        _mc_shape_struct = jax.eval_shape(_mc_1pass_shape)[0]
                        _out_dtype_mc = _mc_shape_struct.dtype
                        _mc_tail_shape = _mc_shape_struct.shape[1:]
                        out_mc_init = jnp.zeros(
                            (_mc_n_chunks, _mc_c_tok * topk, *_mc_tail_shape),
                            dtype=_out_dtype_mc,
                        )
                        inv_mc_init = jnp.zeros(
                            (_mc_n_chunks, _mc_c_tok, topk), dtype=jnp.int32
                        )

                        def _mc_body(k, carry):
                            out_acc, inv_acc = carry
                            (
                                hs_k,
                                tw_k,
                                gids_k,
                                lids_k,
                                trecv_k,
                                precomp_k,
                                cm_plan_k,
                                hs_sc_k,
                                act_k,
                                inv_k,
                            ) = _prepare_mc_chunk(k)
                            raw_k, inv_k_out = _exec_mc_chunk(
                                hs_k,
                                tw_k,
                                gids_k,
                                lids_k,
                                trecv_k,
                                precomp_k,
                                cm_plan_k,
                                hs_sc_k,
                                act_k,
                                inv_k,
                                _mc_c_tok,
                                _out_dtype_mc,
                                _mc_tail_shape,
                            )
                            out_acc = out_acc.at[k].set(raw_k)
                            inv_acc = inv_acc.at[k].set(
                                inv_k_out + k * jnp.int32(_mc_c_tok * topk)
                            )
                            return out_acc, inv_acc

                        out_mc_f, inv_mc_f = jax.lax.fori_loop(
                            0, _mc_n_chunks, _mc_body, (out_mc_init, inv_mc_init)
                        )
                        out_buf_3d = out_mc_f.reshape(
                            t_local * topk, *_mc_tail_shape
                        )
                        inv_perm_c = inv_mc_f.reshape(t_local, topk)
                else:

                    def _run_1pass_moe():
                        return _call_moe_gmm(
                            hidden_states,
                            local_topk_weights,
                            global_topk_ids,
                            local_t_recv,
                            precomputed_routing,
                            pipe_cm_plan,
                            hidden_states_scale,
                            active_cnt_local,
                            inv_perm_c,
                            strag_pruned_in=_smem_strag_pruned,
                        )

                    _smem_rows_p = (
                        fused_rs_smem_rows(_size_m_p, ep_size, False)
                        if (
                            precomputed_routing is not None
                            and _size_m_p >= 524_288
                            and t_local >= 256
                            and t_local % 256 == 0
                        )
                        else _size_m_p
                    )
                    if _smem_rows_p < _size_m_p and (
                        _smem_rows_p < 131_072 or _size_m_p > 524_288
                    ):
                        _any_ovf_p = _check_smem_window_ovf(
                            global_topk_ids,
                            precomputed_routing,
                            _size_m_p,
                            _smem_rows_p,
                        )
                        _1p_shape_struct = jax.eval_shape(_run_1pass_moe)[0]
                        _out_dtype_k = _1p_shape_struct.dtype
                        _1p_tail_shape = _1p_shape_struct.shape[1:]
                        out_buf_3d, inv_perm_c = jax.lax.cond(
                            _any_ovf_p,
                            lambda: _run_chunked_safe_moe_on(
                                hidden_states,
                                global_topk_ids,
                                local_topk_ids,
                                local_topk_weights,
                                hidden_states_scale,
                                pipe_cm_plan,
                                t_local,
                                _out_dtype_k,
                                _1p_tail_shape,
                            ),
                            _run_1pass_moe,
                        )
                    else:
                        out_buf_3d, inv_perm_c = _run_1pass_moe()

        with jax.named_scope("stage4_kernel_d_combine_unpool_norms"):
            if extra_ag_xs and _wgate_ovl_mode == 2:
                # Gate extra static weight AGs behind GMM_1+GMM_2 so they overlap Kernel D without MoE RS contention.
                if _w82_half_outs is not None:
                    _ag_locked = jax.lax.optimization_barrier(
                        (*extra_ag_xs, _w82_half_outs[-1][0])
                    )
                    _ag_ins = _ag_locked[:-1]
                    _w82_half_outs = (
                        *_w82_half_outs[:-1],
                        (_ag_locked[-1], *_w82_half_outs[-1][1:]),
                    )
                else:
                    _ag_locked = jax.lax.optimization_barrier(
                        (*extra_ag_xs, out_buf_3d)
                    )
                    _ag_ins, out_buf_3d = _ag_locked[:-1], _ag_locked[-1]
                extra_ag_outs = tuple(
                    jax.lax.all_gather(
                        x, axis_name=expert_axis, axis=0, tiled=False
                    )
                    for x in _ag_ins
                )
            d_opt_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_D_OPT", None)
            d_opt_val = int(d_opt_env.get()) if d_opt_env is not None else 0
            eff_emit_static_fp8 = d_emit_static_fp8_attn_in or (
                next_in_gather_static_fp8
                and (d_opt_val > 0 or (causal_chunk_stream and d_layout == "4slab"))
            )
            uses_native_4slab_d = (d_layout == "4slab") and not (
                d_coal or d_ik_ag or has_w4_wu
            )
            if wu_layer_idx is not None and not uses_native_4slab_d:
                wu_fp8 = jax.lax.dynamic_index_in_dim(
                    wu_fp8, wu_layer_idx, axis=0, keepdims=False
                )
            if eff_stream_bf16 and stream_shard_mid is not None:
                if uses_native_4slab_d:
                    if jnp.dtype(stream_shard_mid.dtype) != jnp.bfloat16:
                        stream_shard_mid = stream_shard_mid.astype(jnp.bfloat16)
                elif jnp.dtype(stream_shard_mid.dtype) != jnp.float32:
                    stream_shard_mid = stream_shard_mid.astype(jnp.float32)
            d_fn = (
                functools.partial(
                    pallas_combine_unpool_residual_nextnorm_4slab,
                    tok_tile=d_tok_tile,
                    fp8_unpool=d_fp8_unpool,
                    emit_fp8_attn_in=d_emit_fp8_attn_in,
                    emit_static_fp8_attn_in=eff_emit_static_fp8,
                    scrub_mxu_nan=(t_local < 256),
                    stream_bf16=eff_stream_bf16,
                    wunpool_layer_idx=wu_layer_idx,
                )
                if d_layout == "4slab"
                else functools.partial(
                    pallas_combine_unpool_residual_nextnorm_nstream,
                    fp8_unpool=d_fp8_unpool,
                )
            )
            if d_layout == "4slab" and (d_coal or d_ik_ag or has_w4_wu):
                from sglang_tpu.muse_prefill_kernels.prefill_w8_radicals import (
                    pallas_d_radical_4slab,
                )

                d_fn = functools.partial(
                    pallas_d_radical_4slab,
                    tok_tile=d_tok_tile,
                    fp8_unpool=d_fp8_unpool,
                    emit_fp8_attn_in=d_emit_fp8_attn_in,
                    emit_static_fp8_attn_in=eff_emit_static_fp8,
                    coal_gather=d_coal,
                    w4_unpool_qbs=eff_w4_wu_qbs,
                    wunpool_w4_scale=(wu_sc if has_w4_wu else None),
                )
            if (
                next_in_gather_rows
                and d_layout == "4slab"
                and d_ik_ag
                and 0 < next_in_gather_rows < t_local
                and next_in_gather_rows % d_tok_tile == 0
            ):
                new_stream, next_attn_in, next_in_gathered = d_fn(
                    out_buf_3d,
                    inv_perm_c,
                    local_topk_weights,
                    stream_shard_mid,
                    wu_fp8,
                    wu_sc,
                    post_ffn_w,
                    a_ffn,
                    b_ffn,
                    next_in_w,
                    emit_static_fp8_attn_in=(
                        d_emit_static_fp8_attn_in
                        or (next_in_gather_static_fp8 and causal_chunk_stream)
                    ),
                    in_kernel_ag_rows=next_in_gather_rows,
                    ag_axis_name=expert_axis,
                    ag_tp_deg=ep_size,
                    ag_part0_static_fp8=next_in_gather_static_fp8,
                )
            elif next_in_gather_rows:
                prefer_unsplit_xor1 = _should_unsplit_d_with_next_in_gather(
                    ep_size=ep_size,
                    d_layout=d_layout,
                    d_tok_tile=d_tok_tile,
                    d_fp8_unpool=d_fp8_unpool,
                    d_coal=d_coal,
                    d_ik_ag=d_ik_ag,
                    has_w4_wu=has_w4_wu,
                    t_local=t_local,
                    next_in_gather_rows=next_in_gather_rows,
                )
                new_stream, next_attn_in, next_in_gathered = _d_with_next_in_gather(
                    d_fn=d_fn,
                    d_args=(
                        out_buf_3d,
                        inv_perm_c,
                        local_topk_weights,
                        stream_shard_mid,
                        wu_fp8,
                        wu_sc,
                        post_ffn_w,
                        a_ffn,
                        b_ffn,
                        next_in_w,
                    ),
                    rows0=next_in_gather_rows,
                    split=d_layout == "4slab" and next_in_gather_rows % d_tok_tile == 0,
                    axis_name=expert_axis,
                    gather_static_fp8=next_in_gather_static_fp8,
                    prefer_unsplit_xor1=prefer_unsplit_xor1,
                )
            elif _w82_half_outs is not None:
                _n_wo = len(_w82_half_outs)
                if uses_native_4slab_d:
                    _ns_acc, _ni_acc = None, None
                    for _ci, (_oc, _invc, _twc, _smid_c, _offc, _szc) in enumerate(_w82_half_outs):
                        if eff_stream_bf16 and jnp.dtype(_smid_c.dtype) != jnp.bfloat16:
                            _smid_c = _smid_c.astype(jnp.bfloat16)
                        _ns_acc, _ni_acc = d_fn(
                            _oc,
                            _invc,
                            _twc,
                            _smid_c,
                            wu_fp8,
                            wu_sc,
                            post_ffn_w,
                            a_ffn,
                            b_ffn,
                            next_in_w,
                            out_row_start=_offc,
                            out_total_rows=t_local,
                            stream_out=_ns_acc,
                            next_in_out=_ni_acc,
                        )
                        if _ci + 1 < _n_wo:
                            _ns_acc, _ni_acc = jax.lax.optimization_barrier((_ns_acc, _ni_acc))
                    new_stream, next_attn_in = _ns_acc, _ni_acc
                else:
                    _ns_parts, _ni_parts = [], []
                    for _ci, (_oc, _invc, _twc, _smid_c, _offc, _szc) in enumerate(_w82_half_outs):
                        if eff_stream_bf16 and jnp.dtype(_smid_c.dtype) != jnp.float32:
                            _smid_c = _smid_c.astype(jnp.float32)
                        _nsc, _nic = d_fn(
                            _oc,
                            _invc,
                            _twc,
                            _smid_c,
                            wu_fp8,
                            wu_sc,
                            post_ffn_w,
                            a_ffn,
                            b_ffn,
                            next_in_w,
                        )
                        if _ci + 1 < _n_wo:
                            _nsc, _nic = jax.lax.optimization_barrier((_nsc, _nic))
                        _ns_parts.append(_nsc)
                        _ni_parts.append(_nic)
                    new_stream = jnp.concatenate(_ns_parts, axis=0)
                    next_attn_in = jnp.concatenate(_ni_parts, axis=0)
            elif d_two_half:
                half_tok = t_local // 2
                ns_0, ni_0 = d_fn(
                    out_buf_3d,
                    inv_perm_c[:half_tok],
                    local_topk_weights[:half_tok],
                    stream_shard_mid[:half_tok],
                    wu_fp8,
                    wu_sc,
                    post_ffn_w,
                    a_ffn,
                    b_ffn,
                    next_in_w,
                )
                ns_0, ni_0 = jax.lax.optimization_barrier((ns_0, ni_0))
                ns_1, ni_1 = d_fn(
                    out_buf_3d,
                    inv_perm_c[half_tok:],
                    local_topk_weights[half_tok:],
                    stream_shard_mid[half_tok:],
                    wu_fp8,
                    wu_sc,
                    post_ffn_w,
                    a_ffn,
                    b_ffn,
                    next_in_w,
                )
                new_stream = jnp.concatenate([ns_0, ns_1], axis=0)
                next_attn_in = jnp.concatenate([ni_0, ni_1], axis=0)
            else:
                new_stream, next_attn_in = d_fn(
                    out_buf_3d,
                    inv_perm_c,
                    local_topk_weights,
                    stream_shard_mid,
                    wu_fp8,
                    wu_sc,
                    post_ffn_w,
                    a_ffn,
                    b_ffn,
                    next_in_w,
                )
            if eff_stream_bf16 and not uses_native_4slab_d:
                new_stream = new_stream.astype(jnp.bfloat16)

        base_ret = (
            (
                new_stream,
                next_attn_in,
                raw_local_topk_ids,
                local_topk_weights,
                next_in_gathered,
            )
            if next_in_gather_rows
            else (new_stream, next_attn_in, raw_local_topk_ids, local_topk_weights)
        )
        return (*base_ret, *extra_ag_outs)

    args = (
        attn_out_sharded,
        stream_sharded,
        alpha_attn,
        beta_attn,
        pre_ffn_norm_w,
        wrouter,
        e_score_bias,
        wpool_fp8,
        wpool_scale,
        pre_expert_norm_w,
        w1,
        w2,
        w1_scale,
        w2_scale,
        post_expert_norm_w,
        group_offset,
        wunpool_fp8,
        wunpool_scale,
        post_ffn_norm_w,
        alpha_ffn,
        beta_ffn,
        next_input_norm_w,
    )
    if in_shard_map:
        return _full_body(*args, *extra_ag_inputs)
    assert not next_in_gather_rows, "next_in_gather_rows needs in_shard_map"
    base_in_specs = (
        P(expert_axis, None),  # attn_out_sharded
        P(expert_axis, None),  # stream_sharded
        P(),  # alpha_attn
        P(),  # beta_attn
        P(),  # pre_ffn_norm_w
        P(),  # wrouter
        P(),  # e_score_bias
        P(),  # wpool_fp8
        P(),  # wpool_scale
        P(),  # pre_expert_norm_w
        P(None, expert_axis) if w1.ndim == 4 else P(expert_axis),  # w1
        P(None, expert_axis) if w2.ndim == 4 else P(expert_axis),  # w2
        P(None, expert_axis) if w1_scale.ndim == 4 else P(expert_axis),  # w1_scale
        P(None, expert_axis) if w2_scale.ndim == 4 else P(expert_axis),  # w2_scale
        P(),  # post_expert_norm_w
        P(expert_axis),  # group_offset
        P(),  # wunpool_fp8
        P(),  # wunpool_scale
        P(),  # post_ffn_norm_w
        P(),  # alpha_ffn
        P(),  # beta_ffn
        P(),  # next_input_norm_w
    )
    if valid_tokens is not None:
        base_in_specs = base_in_specs + (P(),)
        args = args + (valid_tokens,)
    if topk_prune_cfg is not None:
        base_in_specs = base_in_specs + (P(),)
        args = args + (topk_prune_cfg,)
    if extra_ag_inputs:
        base_in_specs = base_in_specs + (P(expert_axis),) * len(extra_ag_inputs)
        args = args + tuple(extra_ag_inputs)
    out_specs = (
        P(expert_axis, None),
        P(expert_axis, None),
        P(expert_axis, None),
        P(expert_axis, None),
    ) + (P(expert_axis),) * len(extra_ag_inputs)
    return jax.shard_map(
        _full_body,
        mesh=mesh,
        in_specs=base_in_specs,
        out_specs=out_specs,
        check_vma=False,
    )(*args)


def default_b1_b2_replicated_bf16(
    attn_out_sharded: jax.Array,
    stream_sharded: jax.Array,
    alpha_attn: jax.Array,
    beta_attn: jax.Array,
    pre_ffn_norm_w: jax.Array,
    wrouter: jax.Array,
    e_score_bias: jax.Array,
    wpool_col_sharded: jax.Array,
    wpool_scale_col_sharded: jax.Array,
    pre_expert_norm_w: jax.Array,
    group_offset: jax.Array,
    *,
    mesh: Mesh,
    num_local_experts: int,
    topk: int = 8,
    replicated_inputs: bool = False,
    post_norm_eps: float = 1e-8,
    rms_eps: float = 1e-5,
    router_multiplier: float = 0.17677669529663687,
    route_scale: float = 1.0,
    route_eps: float = 1e-15,
):
    """True Default Replicated Muse Spark B1 + B2 + Stage 1 + Stage 2 Baseline (#50).

    Full-[T, 8192] replicated post_attention_layernorm + post_attention_residual_gate +
    full-[T, 8192] pre_feedforward_layernorm + full-[T, 8192] @ [8192, 256] wrouter +
    full-[T, 256] lax.top_k(8) + ColumnParallel pre_expert_proj ([T, 4096 // TP]) +
    Stage 1 (psum(local_sq) + pmax(local_max_w)) + Stage 2 (3D axis=1 column-sharded
    all_gather [T, 4096 // TP] -> [T, 4096] + dequant + global argsort).
    """
    expert_axis = get_moe_expert_axis(mesh, EXPERT)
    ep_size = get_mesh_shape_product(mesh, expert_axis)

    def _body(
        attn_s,
        stream_s,
        a_attn,
        b_attn,
        pffn_w,
        w_r,
        bias,
        wp_col,
        wp_sc_col,
        pe_w,
        go_l,
    ):
        if replicated_inputs:
            attn_rep = attn_s
            stream_rep = stream_s
        else:
            attn_rep = jax.lax.all_gather(
                attn_s, axis_name=expert_axis, axis=0, tiled=True
            )
            stream_rep = jax.lax.all_gather(
                stream_s, axis_name=expert_axis, axis=0, tiled=True
            )

        a_f32 = attn_rep.astype(jnp.float32)
        s_a = jax.lax.rsqrt(
            jnp.mean(a_f32 * a_f32, axis=-1, keepdims=True) + post_norm_eps
        )
        branch_attn = (a_f32 * s_a).astype(jnp.bfloat16).astype(jnp.float32)
        stream_mid_rep = a_attn[None, :] * stream_rep + b_attn[None, :] * branch_attn

        s_m = jax.lax.rsqrt(
            jnp.mean(stream_mid_rep * stream_mid_rep, axis=-1, keepdims=True) + rms_eps
        )
        router_in_rep = (
            stream_mid_rep * s_m * (pffn_w.astype(jnp.float32) + 1.0)[None, :]
        ).astype(jnp.bfloat16)

        logits_rep = jnp.dot(router_in_rep.astype(jnp.float32), w_r.astype(jnp.float32))
        sc_rep = jax.nn.sigmoid(logits_rep * router_multiplier)
        biased_rep = sc_rep + bias[None, :]
        _, topk_ids_rep = jax.lax.top_k(biased_rep, topk)
        topk_w_rep = jnp.take_along_axis(sc_rep, topk_ids_rep, axis=-1)
        topk_w_rep = (
            topk_w_rep
            / (jnp.sum(topk_w_rep, axis=-1, keepdims=True) + route_eps)
            * route_scale
        ).astype(jnp.bfloat16)

        # ColumnParallel pre_expert_proj [T, 4096 // TP]
        pre_proj_col = (
            jnp.dot(router_in_rep, wp_col, preferred_element_type=jnp.float32)
            * wp_sc_col.astype(jnp.float32)[None, :]
        ).astype(jnp.bfloat16)

        # Stage 1: Distributed pre_expert_norm via psum(local_sq) + pmax(local_max_w)
        he_local = pre_proj_col.shape[1]
        he_full = he_local * ep_size
        my_id = go_l[0] // num_local_experts
        pe_w_local = jax.lax.dynamic_slice_in_dim(
            pe_w, my_id * he_local, he_local, axis=0
        )
        x_f32 = pre_proj_col.astype(jnp.float32)
        local_sq = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True)
        global_sq = jax.lax.psum(local_sq, axis_name=expert_axis)
        inv_rms = jax.lax.rsqrt(global_sq * (1.0 / he_full) + rms_eps)
        x_norm_col = (
            x_f32 * inv_rms * (pe_w_local.astype(jnp.float32) + 1.0)[None, :]
        ).astype(jnp.bfloat16)

        local_amax = jnp.max(
            jnp.abs(x_norm_col.astype(jnp.float32)), axis=-1, keepdims=True
        )
        global_amax = jax.lax.pmax(local_amax, axis_name=expert_axis)
        row_sc = (global_amax * (1.0 / 127.0)).astype(jnp.bfloat16)
        inv_sc = jnp.where(
            global_amax == 0, 0.0, 127.0 / jnp.maximum(global_amax, 1e-12)
        ).astype(jnp.bfloat16)
        x_i8_col = jnp.rint(x_norm_col * inv_sc).astype(jnp.int8)

        # Stage 2: 3D axis=1 column-sharded all_gather [T, 4096 // TP] -> [T, 4096] + dequant + global argsort
        x_i8_full = jax.lax.all_gather(
            x_i8_col, axis_name=expert_axis, axis=1, tiled=True
        )
        hidden_states_3d = (x_i8_full.astype(jnp.bfloat16) * row_sc).reshape(
            router_in_rep.shape[0], he_full // 128, 128
        )
        t_local = router_in_rep.shape[0] // ep_size
        local_topk_ids = jax.lax.dynamic_slice_in_dim(
            topk_ids_rep, my_id * t_local, t_local, axis=0
        )
        perm_c = jnp.argsort(local_topk_ids.reshape(-1), stable=True)
        inv_perm_c = jnp.argsort(perm_c).reshape(t_local, topk).astype(jnp.int32)
        lhs_indices, group_sizes, group_start_arg, _ = compute_block_scatter_routing(
            topk_ids_rep.astype(jnp.int32),
            go_l[0],
            my_id,
            ep_size=ep_size,
            num_local_experts=num_local_experts,
            topk=topk,
        )
        stream_mid_local = jax.lax.dynamic_slice_in_dim(
            stream_mid_rep, my_id * t_local, t_local, axis=0
        )
        local_topk_w = jax.lax.dynamic_slice_in_dim(
            topk_w_rep, my_id * t_local, t_local, axis=0
        )
        return (
            hidden_states_3d,
            stream_mid_local,
            local_topk_w,
            inv_perm_c,
            lhs_indices,
            group_sizes,
            group_start_arg,
        )

    in_spec_tok = P() if replicated_inputs else P(expert_axis, None)
    return jax.shard_map(
        _body,
        mesh=mesh,
        in_specs=(
            in_spec_tok,
            in_spec_tok,
            P(),
            P(),
            P(),
            P(),
            P(),
            P(None, expert_axis),
            P(expert_axis),
            P(),
            P(expert_axis),
        ),
        out_specs=(
            P(),
            P(expert_axis, None),
            P(expert_axis, None),
            P(expert_axis, None),
            P(),
            P(),
            P(),
        ),
        check_vma=False,
    )(
        attn_out_sharded,
        stream_sharded,
        alpha_attn,
        beta_attn,
        pre_ffn_norm_w,
        wrouter,
        e_score_bias,
        wpool_col_sharded,
        wpool_scale_col_sharded,
        pre_expert_norm_w,
        group_offset,
    )


def default_d_replicated_bf16(
    out_buf_3d_sharded: jax.Array,
    inv_perm_c_sharded: jax.Array,
    topk_weights_sharded: jax.Array,
    stream_mid_sharded: jax.Array,
    wunpool_col_sharded: jax.Array,
    wunpool_scale_col_sharded: jax.Array,
    post_ffn_norm_w: jax.Array,
    alpha_ffn: jax.Array,
    beta_ffn: jax.Array,
    next_input_norm_w: jax.Array,
    *,
    mesh: Mesh,
    replicated_stream_mid: bool = False,
    post_norm_eps: float = 1e-8,
    rms_eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """True Default Replicated Muse Spark D Baseline (#50).

    Stage 3 (_tc_combine_bf16 + INT8 quant + 2-half Output All-Gather [T // TP, 4096] -> [T, 4096] + dequant) +
    ColumnParallel post_expert_proj ([T, 8192 // TP]) + full [T, 8192] All-Gather (128 MiB at 8K, 256 MiB at 16K) +
    full-[T, 8192] replicated post_feedforward_layernorm (scale_input=True) +
    full-[T, 8192] post_feedforward_residual_gate + next layer's full-[T, 8192] input_layernorm.
    """
    expert_axis = get_moe_expert_axis(mesh, EXPERT)

    def _body(
        out_3d,
        inv_p,
        tw,
        stream_mid,
        wu_col,
        wu_sc_col,
        post_ffn_w,
        a_ffn,
        b_ffn,
        next_in_w,
    ):
        # Stage 3: _tc_combine + INT8 Output All-Gather [T // TP, 4096] -> [T, 4096]
        u_local = _tc_combine_bf16_4chunk(out_3d, inv_p, tw)
        u_amax = jnp.max(jnp.abs(u_local.astype(jnp.float32)), axis=-1, keepdims=True)
        u_sc = (u_amax * (1.0 / 127.0)).astype(jnp.bfloat16)
        u_inv_sc = jnp.where(
            u_amax == 0, 0.0, 127.0 / jnp.maximum(u_amax, 1e-12)
        ).astype(jnp.bfloat16)
        u_i8 = jnp.rint(u_local * u_inv_sc).astype(jnp.int8)
        u_i8_rep = jax.lax.all_gather(u_i8, axis_name=expert_axis, axis=0, tiled=True)
        u_sc_rep = jax.lax.all_gather(u_sc, axis_name=expert_axis, axis=0, tiled=True)
        u_rep = u_i8_rep.astype(jnp.bfloat16) * u_sc_rep

        # ColumnParallel post_expert_proj [T, 8192 // TP] + full [T, 8192] All-Gather (128/256 MiB)
        y_col = (
            jnp.dot(u_rep, wu_col, preferred_element_type=jnp.float32)
            * wu_sc_col.astype(jnp.float32)[None, :]
        ).astype(jnp.bfloat16)
        y_rep = jax.lax.all_gather(
            y_col, axis_name=expert_axis, axis=1, tiled=True
        ).astype(jnp.float32)

        # Full-[T, 8192] replicated post_feedforward_layernorm + residual + next input_layernorm
        stream_mid_rep = (
            stream_mid
            if replicated_stream_mid
            else jax.lax.all_gather(
                stream_mid, axis_name=expert_axis, axis=0, tiled=True
            )
        )
        fw_rep = y_rep * (post_ffn_w.astype(jnp.float32) + 1.0)[None, :]
        s_ffn = jax.lax.rsqrt(
            jnp.mean(fw_rep * fw_rep, axis=-1, keepdims=True) + post_norm_eps
        )
        branch_ffn = (fw_rep * s_ffn).astype(jnp.bfloat16).astype(jnp.float32)
        new_stream_rep = a_ffn[None, :] * stream_mid_rep + b_ffn[None, :] * branch_ffn
        s_next = jax.lax.rsqrt(
            jnp.mean(new_stream_rep * new_stream_rep, axis=-1, keepdims=True) + rms_eps
        )
        next_in_rep = (
            new_stream_rep * s_next * (next_in_w.astype(jnp.float32) + 1.0)[None, :]
        ).astype(jnp.bfloat16)

        my_id = jax.lax.axis_index(expert_axis)
        t_local = inv_p.shape[0]
        new_stream_loc = jax.lax.dynamic_slice_in_dim(
            new_stream_rep, my_id * t_local, t_local, axis=0
        )
        next_in_loc = jax.lax.dynamic_slice_in_dim(
            next_in_rep, my_id * t_local, t_local, axis=0
        )
        return new_stream_loc, next_in_loc

    smid_spec = P() if replicated_stream_mid else P(expert_axis, None)
    return jax.shard_map(
        _body,
        mesh=mesh,
        in_specs=(
            P(expert_axis, None, None),
            P(expert_axis, None),
            P(expert_axis, None),
            smid_spec,
            P(None, expert_axis),
            P(expert_axis),
            P(),
            P(),
            P(),
            P(),
        ),
        out_specs=(P(expert_axis, None), P(expert_axis, None)),
        check_vma=False,
    )(
        out_buf_3d_sharded,
        inv_perm_c_sharded,
        topk_weights_sharded,
        stream_mid_sharded,
        wunpool_col_sharded,
        wunpool_scale_col_sharded,
        post_ffn_norm_w,
        alpha_ffn,
        beta_ffn,
        next_input_norm_w,
    )


def fused_d_standalone(
    out_buf_3d_sharded: jax.Array,
    inv_perm_c_sharded: jax.Array,
    topk_weights_sharded: jax.Array,
    stream_mid_sharded: jax.Array,
    wunpool_fp8: jax.Array,
    wunpool_scale: jax.Array,
    post_ffn_norm_w: jax.Array,
    alpha_ffn: jax.Array,
    beta_ffn: jax.Array,
    next_input_norm_w: jax.Array,
    *,
    mesh: Mesh,
    d_layout: str = "4slab",
    d_tok_tile: int = 64,
    d_fp8_unpool: bool = False,
    d_emit_fp8_attn_in: bool = False,
    d_emit_static_fp8_attn_in: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Standalone benchmark for fused Kernel D (Zero Stage 3 Output All-Gather!)."""
    expert_axis = get_moe_expert_axis(mesh, EXPERT)

    def _body(
        out_3d,
        inv_p,
        tw,
        stream_mid,
        wu_fp8,
        wu_sc,
        post_ffn_w,
        a_ffn,
        b_ffn,
        next_in_w,
    ):
        if d_layout == "4slab":
            return pallas_combine_unpool_residual_nextnorm_4slab(
                out_3d,
                inv_p,
                tw,
                stream_mid,
                wu_fp8,
                wu_sc,
                post_ffn_w,
                a_ffn,
                b_ffn,
                next_in_w,
                tok_tile=d_tok_tile,
                fp8_unpool=d_fp8_unpool,
                emit_fp8_attn_in=d_emit_fp8_attn_in,
                emit_static_fp8_attn_in=d_emit_static_fp8_attn_in,
            )
        return pallas_combine_unpool_residual_nextnorm_nstream(
            out_3d,
            inv_p,
            tw,
            stream_mid,
            wu_fp8,
            wu_sc,
            post_ffn_w,
            a_ffn,
            b_ffn,
            next_in_w,
            fp8_unpool=d_fp8_unpool,
        )

    return jax.shard_map(
        _body,
        mesh=mesh,
        in_specs=(
            P(expert_axis, None, None),
            P(expert_axis, None),
            P(expert_axis, None),
            P(expert_axis, None),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(),
        ),
        out_specs=(P(expert_axis, None), P(expert_axis, None)),
        check_vma=False,
    )(
        out_buf_3d_sharded,
        inv_perm_c_sharded,
        topk_weights_sharded,
        stream_mid_sharded,
        wunpool_fp8,
        wunpool_scale,
        post_ffn_norm_w,
        alpha_ffn,
        beta_ffn,
        next_input_norm_w,
    )
