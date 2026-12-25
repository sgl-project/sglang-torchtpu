# SPDX-License-Identifier: Apache-2.0

"""prefill/sptp's per-chip expert-TP MoE on the pair-exchange kernel: fused_rs's routing and
tile selection, gather + GMM1 + act + GMM2 + pair-exchange reduce-scatter in one kernel, then
the post-expert norm and top-k sum into this rank's token block as e4m3 rows."""

import jax
from jax import numpy as jnp

from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.fused_rs_pair.gmm_fused_rs_nodedup import (
    PairFp8Out,
    gmm_v2_fused_rs,
    select_block_sizes,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.fused_rs_pair.post_combine import (
    pair_post_combine_scatter,
)
from sglang_tpu.moe.pallas.fused_rs.fused_moe import (
    EXPERT,
    _assert_fused_rs_smem_safe,
    _compute_expert_tp_routing,
)
from sglang_tpu.moe.pallas.gmm_v2 import recover_quant_block_size


def _pair_post_combine(
    recv: PairFp8Out,  # [blocks * chunk * topk, ...] receive blocks, owned-row rank order
    topk_indices: jax.Array,  # [num_tokens, topk], replicated
    topk_weights: jax.Array,  # [chunk, topk], this rank's tokens
    post_expert_norm_weight: jax.Array,
    *,
    my_id: jax.Array,
    chunk_size: int,
    topk: int,
) -> tuple[jax.Array, jax.Array]:
    """This rank's [chunk, hidden] block as e4m3 rows and their f32 row scales: sum the source
    blocks, post-expert norm, top-k weighted sum.

    Rank r is the r-th row owned by this rank in the kernel's row order (expert-sorted, then
    token-sorted).
    """
    rows = chunk_size * topk
    local_topk = jax.lax.dynamic_slice_in_dim(
        topk_indices, my_id * chunk_size, chunk_size, axis=0
    )
    local_flat = jnp.argsort(local_topk.reshape(-1))
    token = local_flat // topk
    weight = topk_weights.astype(jnp.float32)[token, local_flat % topk]
    bf16 = recv.bf16_blocks
    if not (
        bf16.ndim == 3
        and rows % 8 == 0
        and chunk_size >= 8
        and chunk_size % 8 == 0
        and chunk_size <= 1024
    ):
        raise ValueError(
            f"the pair combine needs the tiled output and 8-row token blocks of at most 1024 "
            f"(chunk {chunk_size}, out {bf16.shape})"
        )
    return pair_post_combine_scatter(
        bf16,
        post_expert_norm_weight,
        weight,
        token,
        rows=rows,
        chunk_size=chunk_size,
        eps=1e-8,
        out_dtype=jnp.result_type(bf16.dtype, topk_weights.dtype),
        recv_q8=recv.q8_blocks,
        recv_q8_scale=recv.q8_scales,
        out_q8=2,
    )


def moe_gmm_local_rs_pair_q8(
    hidden_states_local: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    w2_bias: jax.Array | None,
    w1_global_scale: jax.Array | None,
    w2_global_scale: jax.Array | None,
    group_offset: jax.Array,
    topk_weights: jax.Array,
    topk_indices: jax.Array,
    post_expert_norm_weight_input: jax.Array,
    *,
    activation: str,
    topk: int,
    ep_size: int,
    ep_axis_name=EXPERT,
    fp4_w4a16: bool = False,
    group_sizes: jax.Array,
    hidden_row_scales: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Expert-TP fused-RS MoE with the on-chip pair exchange, for callers whose routing is
    identical on every rank (the caller's per-expert counts in group_sizes): returns this
    rank's token block as e4m3 rows and their f32 row scales (post-expert norm and top-k
    sum applied)."""

    num_tokens = hidden_states_local.shape[0]
    w1_shape = w1.shape[1:] if w1.ndim == 4 else w1.shape
    w2_shape = w2.shape[1:] if w2.ndim == 4 else w2.shape
    w1s_shape = (
        (w1_scale.shape[1:] if w1.ndim == 4 else w1_scale.shape)
        if w1_scale is not None
        else None
    )
    chunk_size = num_tokens // ep_size
    num_experts = w1_shape[0] * ep_size  # global num_experts
    num_local_experts = w1_shape[0]
    # Experts are assigned in contiguous, equal-sized blocks by logical rank.
    my_id = group_offset[0] // num_local_experts

    # Route ids outside [0, E) (the megakernel router's NaN rows) to expert 0 with weight 0:
    # one-hot counts drop them while the argsort keeps them, desynchronizing the ranks'
    # tiles and the pair-exchange receive counts (a nonzero recv_sem at kernel exit).
    routed_ok = jnp.logical_and(topk_indices >= 0, topk_indices < num_local_experts)
    topk_indices = jnp.where(routed_ok, topk_indices, 0)
    if topk_weights.shape == topk_indices.shape:
        topk_weights = jnp.where(routed_ok, topk_weights, jnp.zeros_like(topk_weights))

    # Expert TP: each (token, slot) goes to all ep_size slices of its expert as kernel slot
    # slot * ep_size + shard; the partials are summed in the pair exchange and the combine.
    kernel_topk = topk * ep_size
    if num_tokens < 2048 or ep_size % 2 or ep_size < 4:
        raise ValueError(
            f"the pair exchange needs >= 2048 tokens (got {num_tokens}) and an even EP of 4 "
            f"or more (got {ep_size})"
        )
    # Within an expert, the rows of even owner ranks before odd ones (the sibling ring's
    # order): sort by expert * 2 + the token owner's parity. Keyed flat: a [T, 1] parity
    # broadcast instead made the pair GMM 0.6 ms slower per 8k chunk (anvil).
    flat = topk_indices.flatten()
    owner_parity = (
        jnp.arange(flat.shape[0], dtype=jnp.int32) // topk // chunk_size
    ) % 2
    keyed = (flat.astype(jnp.int32) * 2 + owner_parity).reshape(topk_indices.shape)
    lhs_indices, group_sizes, output_indices, topk_slot_indices = (
        _compute_expert_tp_routing(
            keyed,
            num_experts=2 * num_local_experts,
            topk=topk,
            ep_size=ep_size,
            # the caller's per-expert counts of topk_indices (sequence-parallel callers
            # count their own rows and all-gather the counts)
            group_sizes=group_sizes,
        )
    )
    size_m = lhs_indices.shape[0]
    _assert_fused_rs_smem_safe(size_m // ep_size)

    # Local row range start without per-row source materialization.
    expert_idx = jnp.arange(num_experts, dtype=jnp.int32)
    local_start = jnp.sum(jnp.where(expert_idx < group_offset[0], group_sizes, 0))
    # tile_m must match the kernel's own pick, or max_num_gm undercounts its loop and leaks
    # the final gather semaphore.
    out_dtype = (
        jnp.bfloat16
        if jnp.dtype(hidden_states_local.dtype) == jnp.float8_e4m3fn
        else hidden_states_local.dtype
    )
    block_sizes = select_block_sizes(
        size_m=size_m,
        size_k1=w1_shape[1],
        size_n1=w1_shape[2],
        size_k2=w2_shape[1],
        size_n2=w2_shape[2],
        size_group=num_local_experts,
        size_lhs_group=group_sizes.shape[0],
        ep_size=ep_size,
        out_dtype=out_dtype,
        w1_dtype=w1.dtype,
        w2_dtype=w2.dtype,
        is_quantized=w1_scale is not None,
        quant_block_size=(
            recover_quant_block_size(w1_shape[1], w1s_shape[1])
            if w1s_shape is not None
            else None
        ),
        act_fn=activation,
        lhs_is_fp8=hidden_row_scales is not None,
    )
    tile_m = block_sizes.tile_m
    max_rows = size_m // ep_size
    max_groups = min(num_local_experts, max_rows)
    max_num_gm = jnp.array(
        max_groups + (max_rows + tile_m - 1) // tile_m - 1,
        dtype=jnp.int32,
    )
    out_buf = gmm_v2_fused_rs(
        hidden_states_local,
        w1,
        w2,
        group_sizes,
        lhs_indices,
        output_indices,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_global_scale=w1_global_scale,
        w2_global_scale=w2_global_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        act_fn=activation,
        output_size=num_tokens,
        group_offset=group_offset,
        group_start=jnp.array([local_start], dtype=jnp.int32),
        topk_indices=topk_slot_indices,
        ep_size=ep_size,
        ep_axis_name=ep_axis_name,
        max_num_gm=max_num_gm,
        caller_tile_m=tile_m,
        top_k=kernel_topk,
        fp4_w4a16=fp4_w4a16,
        gmm2_dequant_weights=fp4_w4a16,
        gmm1_dequant_weights=fp4_w4a16,
        q8_in_gmm1=6 if num_tokens >= 8192 else 3,
        q8_tree=True,
        pair_mask_offsets=True,
        pair_send_bucket=True,
        pair_src_table=True,
        pair_parity=True,
        hidden_row_scales=hidden_row_scales,
    )

    # topk_weights is replicated: this rank's [chunk_size] block.
    local_topk_weights = jax.lax.dynamic_slice_in_dim(
        topk_weights, my_id * chunk_size, chunk_size, axis=0
    )
    return _pair_post_combine(
        out_buf,
        topk_indices,
        local_topk_weights,
        post_expert_norm_weight_input,
        my_id=my_id,
        chunk_size=chunk_size,
        topk=topk,
    )
